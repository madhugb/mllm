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
// Grid: (ceil(out_features / 4), seq_len, 1), Threads: (128, 1, 1) -> 4 simdgroups = 4 rows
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
    uint row = tgid.x * 4u + simd_id;
    uint tok = tgid.y;
    if (row >= p.out_features || tok >= p.seq_len) return;

    uint n_blocks = p.in_features >> 5u;
    uint row_bytes = n_blocks * 34u;
    const device uchar* row_ptr = w + row * row_bytes;
    const device half* x_tok = x + tok * p.in_features;

    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; b++) {
        const device uchar* blk = row_ptr + b * 34u;
        float d = float(read_f16_unaligned(blk));
        char q = as_type<char>(blk[2u + simd_lane]);
        acc += (d * float(q)) * float(x_tok[(b << 5u) + simd_lane]);
    }
    float sum = simd_sum(acc);
    if (simd_lane == 0u) {
        if (p.has_linear_bias != 0u) sum += bias[row];
        out[tok * p.out_features + row] = OutT(sum);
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
// Grid: (ceil(out_features / 4), seq_len, 1), Threads: (128, 1, 1) -> 4 simdgroups = 4 rows
// ----------------------------------------------------------------------------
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
    uint row = tgid.x * 4u + simd_id;
    uint tok = tgid.y;
    if (row >= p.out_features || tok >= p.seq_len) return;

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 144u;
    const device uchar* row_ptr = w + row * row_bytes;
    const device half* x_tok = x + tok * p.in_features;

    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; b++) {
        const device uchar* blk = row_ptr + b * 144u;
        float d = float(read_f16_unaligned(blk));
        float dmin = float(read_f16_unaligned(blk + 2u));
        const device uchar* scales = blk + 4u;
        const device uchar* qs = blk + 16u;
        uint base_k = b << 8u;

        // 4 chunks of 64 weights; each lane handles 1 low-nibble + 1 high-nibble per chunk.
        for (uint chunk = 0u; chunk < 4u; chunk++) {
            uchar sc0, m0, sc1, m1;
            gguf_get_scale_min_k4(chunk * 2u, scales, sc0, m0);
            gguf_get_scale_min_k4(chunk * 2u + 1u, scales, sc1, m1);

            uchar qb = qs[chunk * 32u + simd_lane];
            float w0 = d * float(sc0) * float(qb & 0xFu) - dmin * float(m0);
            float w1 = d * float(sc1) * float(qb >> 4u) - dmin * float(m1);

            uint k0 = base_k + chunk * 64u + simd_lane;
            acc += w0 * float(x_tok[k0]) + w1 * float(x_tok[k0 + 32u]);
        }
    }
    float sum = simd_sum(acc);
    if (simd_lane == 0u) {
        if (p.has_linear_bias != 0u) sum += bias[row];
        out[tok * p.out_features + row] = OutT(sum);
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
// Grid: (ceil(out_features / 4), seq_len, 1), Threads: (128, 1, 1) -> 4 simdgroups = 4 rows
// ----------------------------------------------------------------------------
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
    uint row = tgid.x * 4u + simd_id;
    uint tok = tgid.y;
    if (row >= p.out_features || tok >= p.seq_len) return;

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 210u;
    const device uchar* row_ptr = w + row * row_bytes;
    const device half* x_tok = x + tok * p.in_features;

    uint is = simd_lane >> 4u; // 0 or 1
    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; b++) {
        const device uchar* blk = row_ptr + b * 210u;
        const device uchar* ql = blk;
        const device uchar* qh = blk + 128u;
        const device char* sc = (const device char*)(blk + 192u);
        float d = float(read_f16_unaligned(blk + 208u));
        uint base_k = b << 8u;

        for (uint half_idx = 0u; half_idx < 2u; half_idx++) {
            uint ql_off = half_idx * 64u;
            uint qh_off = half_idx * 32u;
            uint sc_off = half_idx * 8u;
            uint k_off = base_k + half_idx * 128u;

            uchar ql0 = ql[ql_off + simd_lane];
            uchar ql1 = ql[ql_off + simd_lane + 32u];
            uchar qhb = qh[qh_off + simd_lane];

            int q1 = int((ql0 & 0xFu) | (((qhb >> 0u) & 3u) << 4u)) - 32;
            int q2 = int((ql1 & 0xFu) | (((qhb >> 2u) & 3u) << 4u)) - 32;
            int q3 = int((ql0 >> 4u)  | (((qhb >> 4u) & 3u) << 4u)) - 32;
            int q4 = int((ql1 >> 4u)  | (((qhb >> 6u) & 3u) << 4u)) - 32;

            float w1 = d * float(sc[sc_off + is + 0u]) * float(q1);
            float w2 = d * float(sc[sc_off + is + 2u]) * float(q2);
            float w3 = d * float(sc[sc_off + is + 4u]) * float(q3);
            float w4 = d * float(sc[sc_off + is + 6u]) * float(q4);

            acc += w1 * float(x_tok[k_off + simd_lane + 0u])
                 + w2 * float(x_tok[k_off + simd_lane + 32u])
                 + w3 * float(x_tok[k_off + simd_lane + 64u])
                 + w4 * float(x_tok[k_off + simd_lane + 96u]);
        }
    }
    float sum = simd_sum(acc);
    if (simd_lane == 0u) {
        if (p.has_linear_bias != 0u) sum += bias[row];
        out[tok * p.out_features + row] = OutT(sum);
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
