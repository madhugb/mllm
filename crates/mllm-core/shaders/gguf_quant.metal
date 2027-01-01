#include "common.h"

// ============================================================================
// Zero-Copy GGUF Quantized Kernels: Q8_0, Q4_K, Q6_K (exact GGML block layouts)
//
// Each kernel supports arbitrary seq_len >= 1 via tgid.y (0..seq_len-1),
// reading directly from mmap-backed GGUF buffers with zero weight copies.
// ============================================================================

struct GgufLinearParams {
    uint seq_len;
    uint out_features;
    uint in_features;
    uint has_linear_bias;
};

struct GgufEmbedParams {
    uint seq_len;
    uint hidden_size;
    uint vocab_size;
};

inline half read_f16_unaligned(const device uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
    return as_type<half>(bits);
}

inline void gguf_get_scale_min_k4(uint j, const device uchar* q, thread uchar& d, thread uchar& m) {
    if (j < 4u) {
        d = q[j] & 63u;
        m = q[j + 4u] & 63u;
    } else {
        d = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6u) << 4u);
        m = (q[j + 4u] >> 4u) | ((q[j] >> 6u) << 4u);
    }
}

// ----------------------------------------------------------------------------
// 1. Q8_0: 32 weights per 34-byte block (f16 d + int8[32] qs)
//    2 rows per simdgroup (8 rows per 128-thread TG) with shared x register reuse!
// Grid: (ceil(out_features / 8), seq_len, 1), Threads: (128, 1, 1)
// ----------------------------------------------------------------------------
template <typename OutT>
inline void gguf_q8_0_matvec_impl(
    const device half* x,
    const device uchar* w,
    const device float* bias,
    device OutT* out,
    constant GgufLinearParams& p,
    uint2 tgid,
    uint simd_lane,
    uint simd_id
) {
    uint row0 = tgid.x * 8u + simd_id * 2u;
    uint row1 = row0 + 1u;
    uint tok = tgid.y;
    if (row0 >= p.out_features || tok >= p.seq_len) return;
    bool has_r1 = (row1 < p.out_features);

    uint n_blocks = p.in_features >> 5u;
    uint row_bytes = n_blocks * 34u;
    const device uchar* rp0 = w + row0 * row_bytes;
    const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
    const device half* x_tok = x + tok * p.in_features;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < n_blocks; b++) {
        float xv = float(x_tok[(b << 5u) + simd_lane]);
        uint boff = b * 34u;

        const device uchar* b0 = rp0 + boff;
        float d0 = float(read_f16_unaligned(b0));
        acc0 += (d0 * float(as_type<char>(b0[2u + simd_lane]))) * xv;

        if (has_r1) {
            const device uchar* b1 = rp1 + boff;
            float d1 = float(read_f16_unaligned(b1));
            acc1 += (d1 * float(as_type<char>(b1[2u + simd_lane]))) * xv;
        }
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        if (p.has_linear_bias != 0u) s0 += bias[row0];
        out[tok * p.out_features + row0] = OutT(s0);
        if (has_r1) {
            if (p.has_linear_bias != 0u) s1 += bias[row1];
            out[tok * p.out_features + row1] = OutT(s1);
        }
    }
}

kernel void qmv_gguf_q8_0(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device half* out              [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]
) {
    gguf_q8_0_matvec_impl<half>(x, w, bias, out, p, tgid, simd_lane, simd_id);
}

kernel void qmv_gguf_q8_0_f32out(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]
) {
    gguf_q8_0_matvec_impl<float>(x, w, bias, out, p, tgid, simd_lane, simd_id);
}

// ----------------------------------------------------------------------------
// 2. Q4_K: 256 weights per 144-byte super-block (f16 d, f16 dmin, u8[12] scales, u8[128] qs)
//    Coalesced 128-byte uchar4 qs load (32 lanes x 4 bytes = full qs in 1 cache line!),
//    half4 activation loads reused across 2 rows per simdgroup (8 rows/TG), factored dmin.
// Grid: (ceil(out_features / 8), seq_len, 1), Threads: (128, 1, 1)
// ----------------------------------------------------------------------------
inline float gguf_q4_k_block_dot(
    const device uchar* blk,
    uint chunk,
    uint lane_qs_off,
    float4 xlo,
    float4 xhi,
    float sum_xlo,
    float sum_xhi
) {
    half2 dm = *(const device half2*)(blk);
    const device uchar* scales = blk + 4u;

    uchar sc0, m0, sc1, m1;
    gguf_get_scale_min_k4(chunk * 2u, scales, sc0, m0);
    gguf_get_scale_min_k4(chunk * 2u + 1u, scales, sc1, m1);

    uchar4 qb = *(const device uchar4*)(blk + 16u + lane_qs_off);
    float4 qlo = float4(float(qb.x & 0xFu), float(qb.y & 0xFu), float(qb.z & 0xFu), float(qb.w & 0xFu));
    float4 qhi = float4(float(qb.x >> 4u),  float(qb.y >> 4u),  float(qb.z >> 4u),  float(qb.w >> 4u));

    return float(dm.x) * (float(sc0) * dot(qlo, xlo) + float(sc1) * dot(qhi, xhi))
         - float(dm.y) * (float(m0) * sum_xlo + float(m1) * sum_xhi);
}

template <typename OutT>
inline void gguf_q4_k_matvec_impl(
    const device half* x,
    const device uchar* w,
    const device float* bias,
    device OutT* out,
    constant GgufLinearParams& p,
    uint2 tgid,
    uint simd_lane,
    uint simd_id
) {
    uint row0 = tgid.x * 4u + simd_id * 2u;
    uint row1 = row0 + 1u;
    uint tok = tgid.y;
    if (row0 >= p.out_features || tok >= p.seq_len) return;
    bool has_r1 = (row1 < p.out_features);

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 144u;
    const device uchar* rp0 = w + row0 * row_bytes;
    const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
    const device half* x_tok = x + tok * p.in_features;

    uint chunk = simd_lane >> 3u;       // 0..3
    uint sub = simd_lane & 7u;          // 0..7
    uint lane_qs_off = simd_lane << 2u; // 0, 4, 8, ..., 124
    uint lane_x_off = (chunk << 6u) + (sub << 2u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < n_blocks; b++) {
        uint k_base = (b << 8u) + lane_x_off;
        float4 xlo = float4(*(const device half4*)(x_tok + k_base));
        float4 xhi = float4(*(const device half4*)(x_tok + k_base + 32u));
        float sum_xlo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
        float sum_xhi = (xhi.x + xhi.y) + (xhi.z + xhi.w);

        uint boff = b * 144u;
        acc0 += gguf_q4_k_block_dot(rp0 + boff, chunk, lane_qs_off, xlo, xhi, sum_xlo, sum_xhi);
        if (has_r1) {
            acc1 += gguf_q4_k_block_dot(rp1 + boff, chunk, lane_qs_off, xlo, xhi, sum_xlo, sum_xhi);
        }
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        if (p.has_linear_bias != 0u) s0 += bias[row0];
        out[tok * p.out_features + row0] = OutT(s0);
        if (has_r1) {
            if (p.has_linear_bias != 0u) s1 += bias[row1];
            out[tok * p.out_features + row1] = OutT(s1);
        }
    }
}

kernel void qmv_gguf_q4_k(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device half* out              [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]
) {
    gguf_q4_k_matvec_impl<half>(x, w, bias, out, p, tgid, simd_lane, simd_id);
}

kernel void qmv_gguf_q4_k_f32out(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]
) {
    gguf_q4_k_matvec_impl<float>(x, w, bias, out, p, tgid, simd_lane, simd_id);
}

// ----------------------------------------------------------------------------
// 3. Q6_K: 256 weights per 210-byte super-block (u8[128] ql, u8[64] qh, i8[16] scales, f16 d)
//    Coalesced ushort ql/qh loads (32 lanes = full 256 weights in 1 pass!),
//    half2 activation loads reused across 2 rows per simdgroup (8 rows/TG).
// Grid: (ceil(out_features / 8), seq_len, 1), Threads: (128, 1, 1)
// ----------------------------------------------------------------------------
inline float gguf_q6_k_block_dot(
    const device uchar* blk,
    uint ql_off,
    uint qh_off,
    uint sc_idx,
    float2 x1,
    float2 x2,
    float2 x3,
    float2 x4
) {
    ushort ql0_u = *(const device ushort*)(blk + ql_off);
    ushort ql1_u = *(const device ushort*)(blk + ql_off + 32u);
    ushort qhb_u = *(const device ushort*)(blk + 128u + qh_off);
    const device char* sc = (const device char*)(blk + 192u + sc_idx);
    float d = float(*(const device half*)(blk + 208u));

    uchar ql0_a = uchar(ql0_u & 0xFFu), ql0_b = uchar(ql0_u >> 8u);
    uchar ql1_a = uchar(ql1_u & 0xFFu), ql1_b = uchar(ql1_u >> 8u);
    uchar qh_a  = uchar(qhb_u & 0xFFu), qh_b  = uchar(qhb_u >> 8u);

    float2 q1 = float2(
        float(int((ql0_a & 0xFu) | (((qh_a >> 0u) & 3u) << 4u)) - 32),
        float(int((ql0_b & 0xFu) | (((qh_b >> 0u) & 3u) << 4u)) - 32)
    );
    float2 q2 = float2(
        float(int((ql1_a & 0xFu) | (((qh_a >> 2u) & 3u) << 4u)) - 32),
        float(int((ql1_b & 0xFu) | (((qh_b >> 2u) & 3u) << 4u)) - 32)
    );
    float2 q3 = float2(
        float(int((ql0_a >> 4u) | (((qh_a >> 4u) & 3u) << 4u)) - 32),
        float(int((ql0_b >> 4u) | (((qh_b >> 4u) & 3u) << 4u)) - 32)
    );
    float2 q4 = float2(
        float(int((ql1_a >> 4u) | (((qh_a >> 6u) & 3u) << 4u)) - 32),
        float(int((ql1_b >> 4u) | (((qh_b >> 6u) & 3u) << 4u)) - 32)
    );

    return d * (
        float(sc[0]) * dot(q1, x1)
      + float(sc[2]) * dot(q2, x2)
      + float(sc[4]) * dot(q3, x3)
      + float(sc[6]) * dot(q4, x4)
    );
}

template <typename OutT>
inline void gguf_q6_k_matvec_impl(
    const device half* x,
    const device uchar* w,
    const device float* bias,
    device OutT* out,
    constant GgufLinearParams& p,
    uint2 tgid,
    uint simd_lane,
    uint simd_id
) {
    uint row0 = tgid.x * 4u + simd_id * 2u;
    uint row1 = row0 + 1u;
    uint tok = tgid.y;
    if (row0 >= p.out_features || tok >= p.seq_len) return;
    bool has_r1 = (row1 < p.out_features);

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 210u;
    const device uchar* rp0 = w + row0 * row_bytes;
    const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
    const device half* x_tok = x + tok * p.in_features;

    uint half_idx = simd_lane >> 4u; // 0 or 1
    uint sub = simd_lane & 15u;      // 0..15
    uint l0 = sub << 1u;             // 0, 2, ..., 30
    uint is = sub >> 3u;             // 0 or 1
    uint ql_off = half_idx * 64u + l0;
    uint qh_off = half_idx * 32u + l0;
    uint sc_idx = half_idx * 8u + is;
    uint x_lane_off = half_idx * 128u + l0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < n_blocks; b++) {
        uint k_off = (b << 8u) + x_lane_off;
        float2 x1 = float2(*(const device half2*)(x_tok + k_off + 0u));
        float2 x2 = float2(*(const device half2*)(x_tok + k_off + 32u));
        float2 x3 = float2(*(const device half2*)(x_tok + k_off + 64u));
        float2 x4 = float2(*(const device half2*)(x_tok + k_off + 96u));

        uint boff = b * 210u;
        acc0 += gguf_q6_k_block_dot(rp0 + boff, ql_off, qh_off, sc_idx, x1, x2, x3, x4);
        if (has_r1) {
            acc1 += gguf_q6_k_block_dot(rp1 + boff, ql_off, qh_off, sc_idx, x1, x2, x3, x4);
        }
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        if (p.has_linear_bias != 0u) s0 += bias[row0];
        out[tok * p.out_features + row0] = OutT(s0);
        if (has_r1) {
            if (p.has_linear_bias != 0u) s1 += bias[row1];
            out[tok * p.out_features + row1] = OutT(s1);
        }
    }
}

kernel void qmv_gguf_q6_k(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device half* out              [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]
) {
    gguf_q6_k_matvec_impl<half>(x, w, bias, out, p, tgid, simd_lane, simd_id);
}

kernel void qmv_gguf_q6_k_f32out(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]
) {
    gguf_q6_k_matvec_impl<float>(x, w, bias, out, p, tgid, simd_lane, simd_id);
}

// ----------------------------------------------------------------------------
// 4. Quantized GGUF Embedding Gather (Q8_0, Q4_K, Q6_K) -> F16 hidden buffer
// ----------------------------------------------------------------------------
kernel void embedding_gguf_q8_0(
    const device uint* token_ids [[buffer(0)]],
    const device uchar* w        [[buffer(1)]],
    device half* out             [[buffer(2)]],
    constant GgufEmbedParams& p  [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint blk_idx = tgid.x;
    uint tok = tgid.y;
    if (tok >= p.seq_len) return;
    uint tid = token_ids[tok];
    if (tid >= p.vocab_size) return;

    uint n_blocks = p.hidden_size >> 5u;
    if (blk_idx >= n_blocks) return;
    const device uchar* blk = w + (tid * n_blocks + blk_idx) * 34u;
    float d = float(read_f16_unaligned(blk));
    char q = as_type<char>(blk[2u + lane]);
    out[tok * p.hidden_size + (blk_idx << 5u) + lane] = half(d * float(q));
}

kernel void embedding_gguf_q4_k(
    const device uint* token_ids [[buffer(0)]],
    const device uchar* w        [[buffer(1)]],
    device half* out             [[buffer(2)]],
    constant GgufEmbedParams& p  [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint blk_idx = tgid.x;
    uint tok = tgid.y;
    if (tok >= p.seq_len) return;
    uint tid = token_ids[tok];
    if (tid >= p.vocab_size) return;

    uint n_blocks = p.hidden_size >> 8u;
    if (blk_idx >= n_blocks) return;
    const device uchar* blk = w + (tid * n_blocks + blk_idx) * 144u;
    float d = float(read_f16_unaligned(blk));
    float dmin = float(read_f16_unaligned(blk + 2u));
    const device uchar* scales = blk + 4u;
    const device uchar* qs = blk + 16u;
    uint base_k = tok * p.hidden_size + (blk_idx << 8u);

    for (uint chunk = 0u; chunk < 4u; chunk++) {
        uchar sc0, m0, sc1, m1;
        gguf_get_scale_min_k4(chunk * 2u, scales, sc0, m0);
        gguf_get_scale_min_k4(chunk * 2u + 1u, scales, sc1, m1);
        uchar qb = qs[chunk * 32u + lane];
        out[base_k + chunk * 64u + lane]       = half(d * float(sc0) * float(qb & 0xFu) - dmin * float(m0));
        out[base_k + chunk * 64u + lane + 32u] = half(d * float(sc1) * float(qb >> 4u)  - dmin * float(m1));
    }
}

kernel void embedding_gguf_q6_k(
    const device uint* token_ids [[buffer(0)]],
    const device uchar* w        [[buffer(1)]],
    device half* out             [[buffer(2)]],
    constant GgufEmbedParams& p  [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint blk_idx = tgid.x;
    uint tok = tgid.y;
    if (tok >= p.seq_len) return;
    uint tid = token_ids[tok];
    if (tid >= p.vocab_size) return;

    uint n_blocks = p.hidden_size >> 8u;
    if (blk_idx >= n_blocks) return;
    const device uchar* blk = w + (tid * n_blocks + blk_idx) * 210u;
    const device uchar* ql = blk;
    const device uchar* qh = blk + 128u;
    const device char* sc = (const device char*)(blk + 192u);
    float d = float(read_f16_unaligned(blk + 208u));
    uint base_k = tok * p.hidden_size + (blk_idx << 8u);
    uint is = lane >> 4u;

    for (uint half_idx = 0u; half_idx < 2u; half_idx++) {
        uint ql_off = half_idx * 64u;
        uint qh_off = half_idx * 32u;
        uint sc_off = half_idx * 8u;
        uint k_off = base_k + half_idx * 128u;

        uchar ql0 = ql[ql_off + lane];
        uchar ql1 = ql[ql_off + lane + 32u];
        uchar qhb = qh[qh_off + lane];

        int q1 = int((ql0 & 0xFu) | (((qhb >> 0u) & 3u) << 4u)) - 32;
        int q2 = int((ql1 & 0xFu) | (((qhb >> 2u) & 3u) << 4u)) - 32;
        int q3 = int((ql0 >> 4u)  | (((qhb >> 4u) & 3u) << 4u)) - 32;
        int q4 = int((ql1 >> 4u)  | (((qhb >> 6u) & 3u) << 4u)) - 32;

        out[k_off + lane + 0u]  = half(d * float(sc[sc_off + is + 0u]) * float(q1));
        out[k_off + lane + 32u] = half(d * float(sc[sc_off + is + 2u]) * float(q2));
        out[k_off + lane + 64u] = half(d * float(sc[sc_off + is + 4u]) * float(q3));
        out[k_off + lane + 96u] = half(d * float(sc[sc_off + is + 6u]) * float(q4));
    }
}

// ----------------------------------------------------------------------------
// 5. Metal 4 Prefill Stage-1 Dequantization: GGUF (Q8_0, Q4_K, Q6_K) -> F16 strip
//    Feeds directly into `gemm_f16_m4` / `gemm_f16_m4_64x128` Neural Accelerator!
//    Grid: (blocks_per_row, n_len, 1), Threads: (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void dequant_gguf_q8_0_to_f16(
    const device uchar* w          [[buffer(0)]],
    device half* dst_f16           [[buffer(1)]],
    constant GgufLinearParams& p   [[buffer(2)]],
    constant DequantChunkParams& c [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint blk_idx = tgid.x;
    uint local_row = tgid.y;
    if (local_row >= c.n_len) return;
    uint row = c.n_offset + local_row;
    if (row >= p.out_features) return;

    uint n_blocks = p.in_features >> 5u;
    if (blk_idx >= n_blocks) return;
    const device uchar* blk = w + (row * n_blocks + blk_idx) * 34u;
    float d = float(read_f16_unaligned(blk));
    char q = as_type<char>(blk[2u + lane]);
    dst_f16[local_row * p.in_features + (blk_idx << 5u) + lane] = half(d * float(q));
}

kernel void dequant_gguf_q4_k_to_f16(
    const device uchar* w          [[buffer(0)]],
    device half* dst_f16           [[buffer(1)]],
    constant GgufLinearParams& p   [[buffer(2)]],
    constant DequantChunkParams& c [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint blk_idx = tgid.x;
    uint local_row = tgid.y;
    if (local_row >= c.n_len) return;
    uint row = c.n_offset + local_row;
    if (row >= p.out_features) return;

    uint n_blocks = p.in_features >> 8u;
    if (blk_idx >= n_blocks) return;
    const device uchar* blk = w + (row * n_blocks + blk_idx) * 144u;
    float d = float(read_f16_unaligned(blk));
    float dmin = float(read_f16_unaligned(blk + 2u));
    const device uchar* scales = blk + 4u;
    const device uchar* qs = blk + 16u;
    uint base_k = local_row * p.in_features + (blk_idx << 8u);

    for (uint chunk = 0u; chunk < 4u; chunk++) {
        uchar sc0, m0, sc1, m1;
        gguf_get_scale_min_k4(chunk * 2u, scales, sc0, m0);
        gguf_get_scale_min_k4(chunk * 2u + 1u, scales, sc1, m1);
        uchar qb = qs[chunk * 32u + lane];
        dst_f16[base_k + chunk * 64u + lane]       = half(d * float(sc0) * float(qb & 0xFu) - dmin * float(m0));
        dst_f16[base_k + chunk * 64u + lane + 32u] = half(d * float(sc1) * float(qb >> 4u)  - dmin * float(m1));
    }
}

kernel void dequant_gguf_q6_k_to_f16(
    const device uchar* w          [[buffer(0)]],
    device half* dst_f16           [[buffer(1)]],
    constant GgufLinearParams& p   [[buffer(2)]],
    constant DequantChunkParams& c [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint blk_idx = tgid.x;
    uint local_row = tgid.y;
    if (local_row >= c.n_len) return;
    uint row = c.n_offset + local_row;
    if (row >= p.out_features) return;

    uint n_blocks = p.in_features >> 8u;
    if (blk_idx >= n_blocks) return;
    const device uchar* blk = w + (row * n_blocks + blk_idx) * 210u;
    const device uchar* ql = blk;
    const device uchar* qh = blk + 128u;
    const device char* sc = (const device char*)(blk + 192u);
    float d = float(read_f16_unaligned(blk + 208u));
    uint base_k = local_row * p.in_features + (blk_idx << 8u);
    uint is = lane >> 4u;

    for (uint half_idx = 0u; half_idx < 2u; half_idx++) {
        uint ql_off = half_idx * 64u;
        uint qh_off = half_idx * 32u;
        uint sc_off = half_idx * 8u;
        uint k_off = base_k + half_idx * 128u;

        uchar ql0 = ql[ql_off + lane];
        uchar ql1 = ql[ql_off + lane + 32u];
        uchar qhb = qh[qh_off + lane];

        int q1 = int((ql0 & 0xFu) | (((qhb >> 0u) & 3u) << 4u)) - 32;
        int q2 = int((ql1 & 0xFu) | (((qhb >> 2u) & 3u) << 4u)) - 32;
        int q3 = int((ql0 >> 4u)  | (((qhb >> 4u) & 3u) << 4u)) - 32;
        int q4 = int((ql1 >> 4u)  | (((qhb >> 6u) & 3u) << 4u)) - 32;

        dst_f16[k_off + lane + 0u]  = half(d * float(sc[sc_off + is + 0u]) * float(q1));
        dst_f16[k_off + lane + 32u] = half(d * float(sc[sc_off + is + 2u]) * float(q2));
        dst_f16[k_off + lane + 64u] = half(d * float(sc[sc_off + is + 4u]) * float(q3));
        dst_f16[k_off + lane + 96u] = half(d * float(sc[sc_off + is + 6u]) * float(q4));
    }
}
