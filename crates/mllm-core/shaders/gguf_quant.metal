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
        bool has_bias = (p.has_linear_bias & 1u) != 0u;
        bool add_res  = (p.has_linear_bias & 2u) != 0u;
        if (has_bias) s0 += bias[row0];
        uint o0 = tok * p.out_features + row0;
        out[o0] = add_res ? OutT(float(out[o0]) + s0) : OutT(s0);
        if (has_r1) {
            if (has_bias) s1 += bias[row1];
            uint o1 = tok * p.out_features + row1;
            out[o1] = add_res ? OutT(float(out[o1]) + s1) : OutT(s1);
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
//    4 lanes per super-block (1 full 64-weight chunk/lane via two 16-byte uint4 loads!)
//    => 8 super-blocks (2,048 weights) in parallel per simdgroup!
//    2 rows per simdgroup, dynamic simds_per_tg (4 for square/tall, 8 for wide-K).
// ----------------------------------------------------------------------------
inline float gguf_q4_k_chunk64_dot(
    const device uchar* blk,
    uint chunk,
    half4 xl0, half4 xl1, half4 xl2, half4 xl3,
    half4 xl4, half4 xl5, half4 xl6, half4 xl7,
    half4 xh0, half4 xh1, half4 xh2, half4 xh3,
    half4 xh4, half4 xh5, half4 xh6, half4 xh7,
    float sum_xlo,
    float sum_xhi
) {
    half2 dm = *(const device half2*)(blk);
    uint sc0, m0, sc1, m1;
    if (chunk < 2u) {
        ushort sc_p = *(const device ushort*)(blk + 4u + (chunk << 1u));
        ushort mn_p = *(const device ushort*)(blk + 8u + (chunk << 1u));
        sc0 = sc_p & 63u;
        sc1 = (sc_p >> 8u) & 63u;
        m0  = mn_p & 63u;
        m1  = (mn_p >> 8u) & 63u;
    } else {
        uint off2 = (chunk - 2u) << 1u;
        ushort hi_sc = *(const device ushort*)(blk + 4u + off2);
        ushort hi_mn = *(const device ushort*)(blk + 8u + off2);
        ushort lo_sm = *(const device ushort*)(blk + 12u + off2);
        sc0 = (lo_sm & 0xFu) | ((hi_sc & 0xC0u) >> 2u);
        m0  = ((lo_sm >> 4u) & 0xFu) | ((hi_mn & 0xC0u) >> 2u);
        sc1 = ((lo_sm >> 8u) & 0xFu) | (((hi_sc >> 8u) & 0xC0u) >> 2u);
        m1  = ((lo_sm >> 12u) & 0xFu) | (((hi_mn >> 8u) & 0xC0u) >> 2u);
    }

    const device uint4* qp = (const device uint4*)(blk + 16u + (chunk << 5u));
    uint4 qa = qp[0];
    uint4 qb = qp[1];

    float dlo = 0.0f;
    float dhi = 0.0f;

    #define GGUF_Q4K_ACC4(W, XL, XH) \
        dlo += dot(float4(float((W) & 0xFu), float(((W) >> 8u) & 0xFu), float(((W) >> 16u) & 0xFu), float(((W) >> 24u) & 0xFu)), float4(XL)); \
        dhi += dot(float4(float(((W) >> 4u) & 0xFu), float(((W) >> 12u) & 0xFu), float(((W) >> 20u) & 0xFu), float(((W) >> 28u) & 0xFu)), float4(XH));

    GGUF_Q4K_ACC4(qa.x, xl0, xh0)
    GGUF_Q4K_ACC4(qa.y, xl1, xh1)
    GGUF_Q4K_ACC4(qa.z, xl2, xh2)
    GGUF_Q4K_ACC4(qa.w, xl3, xh3)
    GGUF_Q4K_ACC4(qb.x, xl4, xh4)
    GGUF_Q4K_ACC4(qb.y, xl5, xh5)
    GGUF_Q4K_ACC4(qb.z, xl6, xh6)
    GGUF_Q4K_ACC4(qb.w, xl7, xh7)
    #undef GGUF_Q4K_ACC4

    return float(dm.x) * (float(sc0) * dlo + float(sc1) * dhi)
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
    uint simd_id,
    uint simds_per_tg
) {
    uint row0 = (tgid.x * simds_per_tg + simd_id) * 2u;
    uint tok = tgid.y;
    if (row0 >= p.out_features || tok >= p.seq_len) return;
    bool has_r1 = (row0 + 1u < p.out_features);

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 144u;
    const device uchar* rp0 = w + row0 * row_bytes;
    const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
    const device half* x_tok = x + tok * p.in_features;

    uint blk_in_sg = simd_lane >> 2u; // 0..7
    uint chunk = simd_lane & 3u;      // 0..3
    uint chunk_x_off = chunk << 6u;   // 0, 64, 128, 192

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = blk_in_sg; b < n_blocks; b += 8u) {
        const device half4* xp = (const device half4*)(x_tok + (b << 8u) + chunk_x_off);
        half4 xl0 = xp[0], xl1 = xp[1], xl2 = xp[2], xl3 = xp[3];
        half4 xl4 = xp[4], xl5 = xp[5], xl6 = xp[6], xl7 = xp[7];
        half4 xh0 = xp[8], xh1 = xp[9], xh2 = xp[10], xh3 = xp[11];
        half4 xh4 = xp[12], xh5 = xp[13], xh6 = xp[14], xh7 = xp[15];

        float4 slo = ((float4(xl0) + float4(xl1)) + (float4(xl2) + float4(xl3)))
                   + ((float4(xl4) + float4(xl5)) + (float4(xl6) + float4(xl7)));
        float4 shi = ((float4(xh0) + float4(xh1)) + (float4(xh2) + float4(xh3)))
                   + ((float4(xh4) + float4(xh5)) + (float4(xh6) + float4(xh7)));
        float sum_xlo = (slo.x + slo.y) + (slo.z + slo.w);
        float sum_xhi = (shi.x + shi.y) + (shi.z + shi.w);

        uint boff = b * 144u;
        acc0 += gguf_q4_k_chunk64_dot(
            rp0 + boff, chunk,
            xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7,
            xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7,
            sum_xlo, sum_xhi
        );
        if (has_r1) {
            acc1 += gguf_q4_k_chunk64_dot(
                rp1 + boff, chunk,
                xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7,
                xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7,
                sum_xlo, sum_xhi
            );
        }
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        bool has_bias = (p.has_linear_bias & 1u) != 0u;
        bool add_res  = (p.has_linear_bias & 2u) != 0u;
        uint base = tok * p.out_features + row0;
        if (has_bias) s0 += bias[row0];
        out[base] = add_res ? OutT(float(out[base]) + s0) : OutT(s0);
        if (has_r1) {
            if (has_bias) s1 += bias[row0 + 1u];
            out[base + 1u] = add_res ? OutT(float(out[base + 1u]) + s1) : OutT(s1);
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
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]
) {
    gguf_q4_k_matvec_impl<half>(x, w, bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_gguf_q4_k_f32out(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]
) {
    gguf_q4_k_matvec_impl<float>(x, w, bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

// ----------------------------------------------------------------------------
// 3. Q6_K: 256 weights per 210-byte super-block (u8[128] ql, u8[64] qh, i8[16] scales, f16 d)
//    8 lanes per super-block (32 weights/lane sharing 1 set of 4 scales & 1 d!)
//    => 4 super-blocks (1,024 weights) in parallel per simdgroup!
//    2 rows per simdgroup, dynamic simds_per_tg (4 for square/tall, 8 for wide-K).
// ----------------------------------------------------------------------------
inline float gguf_q6_k_chunk32_dot(
    const device uchar* blk,
    uint ql_off,
    uint qh_off,
    uint sc_idx,
    half4 x1a, half4 x1b,
    half4 x2a, half4 x2b,
    half4 x3a, half4 x3b,
    half4 x4a, half4 x4b,
    float4 sum_x1234
) {
    ushort4 ql0 = *(const device ushort4*)(blk + ql_off);
    ushort4 ql1 = *(const device ushort4*)(blk + ql_off + 32u);
    ushort4 qhb = *(const device ushort4*)(blk + 128u + qh_off);
    const device char* sc = (const device char*)(blk + 192u + sc_idx);
    float d = float(*(const device half*)(blk + 208u));

    float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f;

    #define GGUF_Q6K_PAIR(QL0_A, QL0_B, QL1_A, QL1_B, QH_A, QH_B, X1, X2, X3, X4) { \
        uint a0 = (QL0_A) & 0xFFu, b0 = (QL0_A) >> 8u, c0 = (QL0_B) & 0xFFu, e0 = (QL0_B) >> 8u; \
        uint a1 = (QL1_A) & 0xFFu, b1 = (QL1_A) >> 8u, c1 = (QL1_B) & 0xFFu, e1 = (QL1_B) >> 8u; \
        uint ha = (QH_A)  & 0xFFu, hb = (QH_A)  >> 8u, hc = (QH_B)  & 0xFFu, he = (QH_B)  >> 8u; \
        d1 += dot(float4(float((a0 & 0xFu) | ((ha & 3u) << 4u)), float((b0 & 0xFu) | ((hb & 3u) << 4u)), float((c0 & 0xFu) | ((hc & 3u) << 4u)), float((e0 & 0xFu) | ((he & 3u) << 4u))), float4(X1)); \
        d2 += dot(float4(float((a1 & 0xFu) | (((ha >> 2u) & 3u) << 4u)), float((b1 & 0xFu) | (((hb >> 2u) & 3u) << 4u)), float((c1 & 0xFu) | (((hc >> 2u) & 3u) << 4u)), float((e1 & 0xFu) | (((he >> 2u) & 3u) << 4u))), float4(X2)); \
        d3 += dot(float4(float((a0 >> 4u) | (((ha >> 4u) & 3u) << 4u)), float((b0 >> 4u) | (((hb >> 4u) & 3u) << 4u)), float((c0 >> 4u) | (((hc >> 4u) & 3u) << 4u)), float((e0 >> 4u) | (((he >> 4u) & 3u) << 4u))), float4(X3)); \
        d4 += dot(float4(float((a1 >> 4u) | (((ha >> 6u) & 3u) << 4u)), float((b1 >> 4u) | (((hb >> 6u) & 3u) << 4u)), float((c1 >> 4u) | (((hc >> 6u) & 3u) << 4u)), float((e1 >> 4u) | (((he >> 6u) & 3u) << 4u))), float4(X4)); \
    }

    GGUF_Q6K_PAIR(ql0.x, ql0.y, ql1.x, ql1.y, qhb.x, qhb.y, x1a, x2a, x3a, x4a)
    GGUF_Q6K_PAIR(ql0.z, ql0.w, ql1.z, ql1.w, qhb.z, qhb.w, x1b, x2b, x3b, x4b)
    #undef GGUF_Q6K_PAIR

    float4 dots = float4(d1, d2, d3, d4) - 32.0f * sum_x1234;
    float4 scv = float4(float(sc[0]), float(sc[2]), float(sc[4]), float(sc[6]));
    return d * dot(scv, dots);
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
    uint simd_id,
    uint simds_per_tg
) {
    uint row0 = (tgid.x * simds_per_tg + simd_id) * 2u;
    uint tok = tgid.y;
    if (row0 >= p.out_features || tok >= p.seq_len) return;
    bool has_r1 = (row0 + 1u < p.out_features);

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 210u;
    const device uchar* rp0 = w + row0 * row_bytes;
    const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
    const device half* x_tok = x + tok * p.in_features;

    uint blk_in_sg = simd_lane >> 3u;   // 0..3
    uint lane_in_blk = simd_lane & 7u;  // 0..7
    uint half_idx = lane_in_blk >> 2u;  // 0 or 1
    uint sub = lane_in_blk & 3u;        // 0..3
    uint l_base = sub << 3u;            // 0, 8, 16, 24
    uint is = sub >> 1u;                // 0 or 1
    uint ql_off = half_idx * 64u + l_base;
    uint qh_off = half_idx * 32u + l_base;
    uint sc_idx = half_idx * 8u + is;
    uint x_lane_off = half_idx * 128u + l_base;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = blk_in_sg; b < n_blocks; b += 4u) {
        uint k_off = (b << 8u) + x_lane_off;
        half4 x1a = *(const device half4*)(x_tok + k_off + 0u);
        half4 x1b = *(const device half4*)(x_tok + k_off + 4u);
        half4 x2a = *(const device half4*)(x_tok + k_off + 32u);
        half4 x2b = *(const device half4*)(x_tok + k_off + 36u);
        half4 x3a = *(const device half4*)(x_tok + k_off + 64u);
        half4 x3b = *(const device half4*)(x_tok + k_off + 68u);
        half4 x4a = *(const device half4*)(x_tok + k_off + 96u);
        half4 x4b = *(const device half4*)(x_tok + k_off + 100u);

        float4 s1 = float4(x1a) + float4(x1b);
        float4 s2 = float4(x2a) + float4(x2b);
        float4 s3 = float4(x3a) + float4(x3b);
        float4 s4 = float4(x4a) + float4(x4b);
        float4 sum_x1234 = float4(
            (s1.x + s1.y) + (s1.z + s1.w),
            (s2.x + s2.y) + (s2.z + s2.w),
            (s3.x + s3.y) + (s3.z + s3.w),
            (s4.x + s4.y) + (s4.z + s4.w)
        );

        uint boff = b * 210u;
        acc0 += gguf_q6_k_chunk32_dot(rp0 + boff, ql_off, qh_off, sc_idx, x1a, x1b, x2a, x2b, x3a, x3b, x4a, x4b, sum_x1234);
        if (has_r1) {
            acc1 += gguf_q6_k_chunk32_dot(rp1 + boff, ql_off, qh_off, sc_idx, x1a, x1b, x2a, x2b, x3a, x3b, x4a, x4b, sum_x1234);
        }
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        bool has_bias = (p.has_linear_bias & 1u) != 0u;
        bool add_res  = (p.has_linear_bias & 2u) != 0u;
        uint base = tok * p.out_features + row0;
        if (has_bias) s0 += bias[row0];
        out[base] = add_res ? OutT(float(out[base]) + s0) : OutT(s0);
        if (has_r1) {
            if (has_bias) s1 += bias[row0 + 1u];
            out[base + 1u] = add_res ? OutT(float(out[base + 1u]) + s1) : OutT(s1);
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
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]
) {
    gguf_q6_k_matvec_impl<half>(x, w, bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_gguf_q6_k_f32out(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]
) {
    gguf_q6_k_matvec_impl<float>(x, w, bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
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

// ----------------------------------------------------------------------------
// 6. Fused Decode Kernels (seq_len == 1):
//    - Mixed-quant Q+K+V in 1 dispatch (`qmv_gguf_qkv`)
//    - Fused Gate+Up+SwiGLU in 1 dispatch (`qmv_gguf_{q4_k,q6_k,q8_0}_swiglu`)
//    - Persistent Fused LM-Head + Argmax (`qmv_gguf_{q4_k,q6_k,q8_0}_argmax`)
// ----------------------------------------------------------------------------

struct GgufQkvParams {
    uint q_out;
    uint k_out;
    uint v_out;
    uint in_features;
    uint q_type;    // 0 = Q8_0, 1 = Q4K, 2 = Q6K
    uint k_type;
    uint v_type;
    uint bias_mask; // bit 0 = q, bit 1 = k, bit 2 = v
};

inline void gguf_eval_2rows_fast(
    const device half* x,
    const device uchar* w,
    uint row0,
    bool has_r1,
    uint in_features,
    uint qtype,
    uint simd_lane,
    thread float& s0,
    thread float& s1
) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (qtype == 1u) {
        // Q4_K: 4 lanes/block => 8 blocks/iter!
        uint n_blocks = in_features >> 8u;
        uint row_bytes = n_blocks * 144u;
        const device uchar* rp0 = w + row0 * row_bytes;
        const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
        uint blk_in_sg = simd_lane >> 2u;
        uint chunk = simd_lane & 3u;
        uint chunk_x_off = chunk << 6u;
        for (uint b = blk_in_sg; b < n_blocks; b += 8u) {
            const device half4* xp = (const device half4*)(x + (b << 8u) + chunk_x_off);
            half4 xl0 = xp[0], xl1 = xp[1], xl2 = xp[2], xl3 = xp[3];
            half4 xl4 = xp[4], xl5 = xp[5], xl6 = xp[6], xl7 = xp[7];
            half4 xh0 = xp[8], xh1 = xp[9], xh2 = xp[10], xh3 = xp[11];
            half4 xh4 = xp[12], xh5 = xp[13], xh6 = xp[14], xh7 = xp[15];
            float4 slo = ((float4(xl0) + float4(xl1)) + (float4(xl2) + float4(xl3)))
                       + ((float4(xl4) + float4(xl5)) + (float4(xl6) + float4(xl7)));
            float4 shi = ((float4(xh0) + float4(xh1)) + (float4(xh2) + float4(xh3)))
                       + ((float4(xh4) + float4(xh5)) + (float4(xh6) + float4(xh7)));
            float sum_xlo = (slo.x + slo.y) + (slo.z + slo.w);
            float sum_xhi = (shi.x + shi.y) + (shi.z + shi.w);
            uint boff = b * 144u;
            acc0 += gguf_q4_k_chunk64_dot(rp0 + boff, chunk, xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7, sum_xlo, sum_xhi);
            if (has_r1) acc1 += gguf_q4_k_chunk64_dot(rp1 + boff, chunk, xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7, sum_xlo, sum_xhi);
        }
    } else if (qtype == 2u) {
        // Q6_K: 8 lanes/block => 4 blocks/iter!
        uint n_blocks = in_features >> 8u;
        uint row_bytes = n_blocks * 210u;
        const device uchar* rp0 = w + row0 * row_bytes;
        const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
        uint blk_in_sg = simd_lane >> 3u;
        uint lane_in_blk = simd_lane & 7u;
        uint half_idx = lane_in_blk >> 2u;
        uint sub = lane_in_blk & 3u;
        uint l_base = sub << 3u;
        uint is = sub >> 1u;
        uint ql_off = half_idx * 64u + l_base;
        uint qh_off = half_idx * 32u + l_base;
        uint sc_idx = half_idx * 8u + is;
        uint x_lane_off = half_idx * 128u + l_base;
        for (uint b = blk_in_sg; b < n_blocks; b += 4u) {
            uint k_off = (b << 8u) + x_lane_off;
            half4 x1a = *(const device half4*)(x + k_off + 0u);
            half4 x1b = *(const device half4*)(x + k_off + 4u);
            half4 x2a = *(const device half4*)(x + k_off + 32u);
            half4 x2b = *(const device half4*)(x + k_off + 36u);
            half4 x3a = *(const device half4*)(x + k_off + 64u);
            half4 x3b = *(const device half4*)(x + k_off + 68u);
            half4 x4a = *(const device half4*)(x + k_off + 96u);
            half4 x4b = *(const device half4*)(x + k_off + 100u);
            float4 s1 = float4(x1a) + float4(x1b);
            float4 s2 = float4(x2a) + float4(x2b);
            float4 s3 = float4(x3a) + float4(x3b);
            float4 s4 = float4(x4a) + float4(x4b);
            float4 sum_x1234 = float4(
                (s1.x + s1.y) + (s1.z + s1.w),
                (s2.x + s2.y) + (s2.z + s2.w),
                (s3.x + s3.y) + (s3.z + s3.w),
                (s4.x + s4.y) + (s4.z + s4.w)
            );
            uint boff = b * 210u;
            acc0 += gguf_q6_k_chunk32_dot(rp0 + boff, ql_off, qh_off, sc_idx, x1a, x1b, x2a, x2b, x3a, x3b, x4a, x4b, sum_x1234);
            if (has_r1) acc1 += gguf_q6_k_chunk32_dot(rp1 + boff, ql_off, qh_off, sc_idx, x1a, x1b, x2a, x2b, x3a, x3b, x4a, x4b, sum_x1234);
        }
    } else {
        // Q8_0
        uint n_blocks = in_features >> 5u;
        uint row_bytes = n_blocks * 34u;
        const device uchar* rp0 = w + row0 * row_bytes;
        const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
        for (uint b = 0u; b < n_blocks; b++) {
            float xv = float(x[(b << 5u) + simd_lane]);
            uint boff = b * 34u;
            const device uchar* b0 = rp0 + boff;
            acc0 += (float(read_f16_unaligned(b0)) * float(as_type<char>(b0[2u + simd_lane]))) * xv;
            if (has_r1) {
                const device uchar* b1 = rp1 + boff;
                acc1 += (float(read_f16_unaligned(b1)) * float(as_type<char>(b1[2u + simd_lane]))) * xv;
            }
        }
    }
    s0 = simd_sum(acc0);
    s1 = simd_sum(acc1);
}

// Grid: (ceil((q_out + k_out + v_out) / 8), 1, 1), Threads: (128, 1, 1) (4 sg/TG x 2 rows/sg)
kernel void qmv_gguf_qkv(
    const device half* x          [[buffer(0)]],
    const device uchar* wq        [[buffer(1)]],
    const device float* bq        [[buffer(2)]],
    const device uchar* wk        [[buffer(3)]],
    const device float* bk        [[buffer(4)]],
    const device uchar* wv        [[buffer(5)]],
    const device float* bv        [[buffer(6)]],
    device half* out_q            [[buffer(7)]],
    device half* out_k            [[buffer(8)]],
    device half* out_v            [[buffer(9)]],
    constant GgufQkvParams& p     [[buffer(10)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]
) {
    uint grow = tgid * 8u + simd_id * 2u;
    uint qk = p.q_out + p.k_out;
    uint total = qk + p.v_out;
    if (grow >= total) return;

    const device uchar* w;
    const device float* bias;
    device half* dst;
    uint local_row;
    uint local_out;
    uint qtype;
    bool has_bias;

    if (grow < p.q_out) {
        w = wq; bias = bq; dst = out_q;
        local_row = grow; local_out = p.q_out; qtype = p.q_type;
        has_bias = (p.bias_mask & 1u) != 0u;
    } else if (grow < qk) {
        w = wk; bias = bk; dst = out_k;
        local_row = grow - p.q_out; local_out = p.k_out; qtype = p.k_type;
        has_bias = (p.bias_mask & 2u) != 0u;
    } else {
        w = wv; bias = bv; dst = out_v;
        local_row = grow - qk; local_out = p.v_out; qtype = p.v_type;
        has_bias = (p.bias_mask & 4u) != 0u;
    }

    bool has_r1 = (local_row + 1u < local_out);
    float s0, s1;
    gguf_eval_2rows_fast(x, w, local_row, has_r1, p.in_features, qtype, simd_lane, s0, s1);

    if (simd_lane == 0u) {
        if (has_bias) s0 += bias[local_row];
        dst[local_row] = half(s0);
        if (has_r1) {
            if (has_bias) s1 += bias[local_row + 1u];
            dst[local_row + 1u] = half(s1);
        }
    }
}

// Fused Gate + Up + SwiGLU: 1 row (gate + up = 2 weight streams) per simdgroup,
// dynamic simds_per_tg (8 sg/TG = 256 threads = 8 rows/TG) with 8-block Q4_K / 4-block Q6_K loads!
kernel void qmv_gguf_q4_k_swiglu(
    const device half* x          [[buffer(0)]],
    const device uchar* wg        [[buffer(1)]],
    const device uchar* wu        [[buffer(2)]],
    device half* out              [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 144u;
    const device uchar* rpg = wg + row * row_bytes;
    const device uchar* rpu = wu + row * row_bytes;

    uint blk_in_sg = simd_lane >> 2u;
    uint chunk = simd_lane & 3u;
    uint chunk_x_off = chunk << 6u;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint b = blk_in_sg; b < n_blocks; b += 8u) {
        const device half4* xp = (const device half4*)(x + (b << 8u) + chunk_x_off);
        half4 xl0 = xp[0], xl1 = xp[1], xl2 = xp[2], xl3 = xp[3];
        half4 xl4 = xp[4], xl5 = xp[5], xl6 = xp[6], xl7 = xp[7];
        half4 xh0 = xp[8], xh1 = xp[9], xh2 = xp[10], xh3 = xp[11];
        half4 xh4 = xp[12], xh5 = xp[13], xh6 = xp[14], xh7 = xp[15];
        float4 slo = ((float4(xl0) + float4(xl1)) + (float4(xl2) + float4(xl3)))
                   + ((float4(xl4) + float4(xl5)) + (float4(xl6) + float4(xl7)));
        float4 shi = ((float4(xh0) + float4(xh1)) + (float4(xh2) + float4(xh3)))
                   + ((float4(xh4) + float4(xh5)) + (float4(xh6) + float4(xh7)));
        float sum_xlo = (slo.x + slo.y) + (slo.z + slo.w);
        float sum_xhi = (shi.x + shi.y) + (shi.z + shi.w);
        uint boff = b * 144u;
        acc_g += gguf_q4_k_chunk64_dot(rpg + boff, chunk, xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7, sum_xlo, sum_xhi);
        acc_u += gguf_q4_k_chunk64_dot(rpu + boff, chunk, xl0, xl1, xl2, xl3, xl4, xl5, xl6, xl7, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7, sum_xlo, sum_xhi);
    }
    float g = simd_sum(acc_g), u = simd_sum(acc_u);
    if (simd_lane == 0u) {
        out[row] = half((g / (1.0f + exp(-g))) * u);
    }
}

kernel void qmv_gguf_q6_k_swiglu(
    const device half* x          [[buffer(0)]],
    const device uchar* wg        [[buffer(1)]],
    const device uchar* wu        [[buffer(2)]],
    device half* out              [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 210u;
    const device uchar* rpg = wg + row * row_bytes;
    const device uchar* rpu = wu + row * row_bytes;

    uint blk_in_sg = simd_lane >> 3u;
    uint lane_in_blk = simd_lane & 7u;
    uint half_idx = lane_in_blk >> 2u;
    uint sub = lane_in_blk & 3u;
    uint l_base = sub << 3u;
    uint is = sub >> 1u;
    uint ql_off = half_idx * 64u + l_base;
    uint qh_off = half_idx * 32u + l_base;
    uint sc_idx = half_idx * 8u + is;
    uint x_lane_off = half_idx * 128u + l_base;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint b = blk_in_sg; b < n_blocks; b += 4u) {
        uint k_off = (b << 8u) + x_lane_off;
        half4 x1a = *(const device half4*)(x + k_off + 0u);
        half4 x1b = *(const device half4*)(x + k_off + 4u);
        half4 x2a = *(const device half4*)(x + k_off + 32u);
        half4 x2b = *(const device half4*)(x + k_off + 36u);
        half4 x3a = *(const device half4*)(x + k_off + 64u);
        half4 x3b = *(const device half4*)(x + k_off + 68u);
        half4 x4a = *(const device half4*)(x + k_off + 96u);
        half4 x4b = *(const device half4*)(x + k_off + 100u);
        float4 s1 = float4(x1a) + float4(x1b);
        float4 s2 = float4(x2a) + float4(x2b);
        float4 s3 = float4(x3a) + float4(x3b);
        float4 s4 = float4(x4a) + float4(x4b);
        float4 sum_x1234 = float4(
            (s1.x + s1.y) + (s1.z + s1.w),
            (s2.x + s2.y) + (s2.z + s2.w),
            (s3.x + s3.y) + (s3.z + s3.w),
            (s4.x + s4.y) + (s4.z + s4.w)
        );
        uint boff = b * 210u;
        acc_g += gguf_q6_k_chunk32_dot(rpg + boff, ql_off, qh_off, sc_idx, x1a, x1b, x2a, x2b, x3a, x3b, x4a, x4b, sum_x1234);
        acc_u += gguf_q6_k_chunk32_dot(rpu + boff, ql_off, qh_off, sc_idx, x1a, x1b, x2a, x2b, x3a, x3b, x4a, x4b, sum_x1234);
    }
    float g = simd_sum(acc_g), u = simd_sum(acc_u);
    if (simd_lane == 0u) {
        out[row] = half((g / (1.0f + exp(-g))) * u);
    }
}

kernel void qmv_gguf_q8_0_swiglu(
    const device half* x          [[buffer(0)]],
    const device uchar* wg        [[buffer(1)]],
    const device uchar* wu        [[buffer(2)]],
    device half* out              [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;

    uint n_blocks = p.in_features >> 5u;
    uint row_bytes = n_blocks * 34u;
    const device uchar* rpg = wg + row * row_bytes;
    const device uchar* rpu = wu + row * row_bytes;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint b = 0u; b < n_blocks; b++) {
        float xv = float(x[(b << 5u) + simd_lane]);
        uint boff = b * 34u;
        const device uchar* bg = rpg + boff;
        const device uchar* bu = rpu + boff;
        acc_g += (float(read_f16_unaligned(bg)) * float(as_type<char>(bg[2u + simd_lane]))) * xv;
        acc_u += (float(read_f16_unaligned(bu)) * float(as_type<char>(bu[2u + simd_lane]))) * xv;
    }
    float g = simd_sum(acc_g), u = simd_sum(acc_u);
    if (simd_lane == 0u) {
        out[row] = half((g / (1.0f + exp(-g))) * u);
    }
}

// Persistent Fused LM-Head + Argmax Stage 1 (256 TGs x 256 threads, 8 sg/TG, 2 rows/sg = 16 rows/TG)
inline void gguf_lm_head_argmax_impl(
    const device half* x,
    const device uchar* w,
    device float* partial_vals,
    device uint* partial_idxs,
    threadgroup float* sg_vals,
    threadgroup uint* sg_idxs,
    constant GgufLinearParams& p,
    uint qtype,
    uint tgid,
    uint num_tgs,
    uint simd_lane,
    uint simd_id
) {
    float best_val = -INFINITY;
    uint best_idx = 0u;
    uint stride = num_tgs * 16u;

    for (uint row0 = tgid * 16u + simd_id * 2u; row0 < p.out_features; row0 += stride) {
        bool has_r1 = (row0 + 1u < p.out_features);
        float s0, s1;
        gguf_eval_2rows_fast(x, w, row0, has_r1, p.in_features, qtype, simd_lane, s0, s1);
        if (simd_lane == 0u) {
            if (s0 > best_val) { best_val = s0; best_idx = row0; }
            if (has_r1 && s1 > best_val) { best_val = s1; best_idx = row0 + 1u; }
        }
    }

    if (simd_lane == 0u) {
        sg_vals[simd_id] = best_val;
        sg_idxs[simd_id] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float tv = sg_vals[0];
        uint ti = sg_idxs[0];
        for (uint i = 1u; i < 8u; i++) {
            if (sg_vals[i] > tv) {
                tv = sg_vals[i];
                ti = sg_idxs[i];
            }
        }
        partial_vals[tgid] = tv;
        partial_idxs[tgid] = ti;
    }
}

kernel void qmv_gguf_q8_0_argmax(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    device float* partial_vals    [[buffer(2)]],
    device uint* partial_idxs     [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint num_tgs                  [[threadgroups_per_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_vals[8];
    threadgroup uint sg_idxs[8];
    gguf_lm_head_argmax_impl(x, w, partial_vals, partial_idxs, sg_vals, sg_idxs, p, 0u, tgid, num_tgs, simd_lane, simd_id);
}

kernel void qmv_gguf_q4_k_argmax(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    device float* partial_vals    [[buffer(2)]],
    device uint* partial_idxs     [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint num_tgs                  [[threadgroups_per_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_vals[8];
    threadgroup uint sg_idxs[8];
    gguf_lm_head_argmax_impl(x, w, partial_vals, partial_idxs, sg_vals, sg_idxs, p, 1u, tgid, num_tgs, simd_lane, simd_id);
}

kernel void qmv_gguf_q6_k_argmax(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    device float* partial_vals    [[buffer(2)]],
    device uint* partial_idxs     [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint num_tgs                  [[threadgroups_per_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_vals[8];
    threadgroup uint sg_idxs[8];
    gguf_lm_head_argmax_impl(x, w, partial_vals, partial_idxs, sg_vals, sg_idxs, p, 2u, tgid, num_tgs, simd_lane, simd_id);
}

// ----------------------------------------------------------------------------
// 7. Weight-Sharing Batched GGUF Decode (seq_len = 2..=4) for Continuous Batching:
//    Reads each Q4_K / Q6_K weight super-block ONCE across all M active sequences!
//    1 row/simdgroup x 8 simdgroups/TG (256 threads = 8 rows/TG).
// ----------------------------------------------------------------------------
template <typename OutT>
inline void gguf_q4_k_batched_impl(
    const device half* x,
    const device uchar* w,
    const device float* bias,
    device OutT* out,
    constant GgufLinearParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;
    uint M = p.seq_len; // 2..=4

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 144u;
    const device uchar* rp = w + row * row_bytes;

    uint blk_in_sg = simd_lane >> 2u; // 0..7
    uint chunk = simd_lane & 3u;      // 0..3
    uint chunk_x_off = chunk << 6u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = blk_in_sg; b < n_blocks; b += 8u) {
        const device uchar* blk = rp + b * 144u;
        half2 dm = *(const device half2*)(blk);
        uint sc0, m0, sc1, m1;
        if (chunk < 2u) {
            ushort sc_p = *(const device ushort*)(blk + 4u + (chunk << 1u));
            ushort mn_p = *(const device ushort*)(blk + 8u + (chunk << 1u));
            sc0 = sc_p & 63u; sc1 = (sc_p >> 8u) & 63u;
            m0  = mn_p & 63u; m1  = (mn_p >> 8u) & 63u;
        } else {
            uint off2 = (chunk - 2u) << 1u;
            ushort hi_sc = *(const device ushort*)(blk + 4u + off2);
            ushort hi_mn = *(const device ushort*)(blk + 8u + off2);
            ushort lo_sm = *(const device ushort*)(blk + 12u + off2);
            sc0 = (lo_sm & 0xFu) | ((hi_sc & 0xC0u) >> 2u);
            m0  = ((lo_sm >> 4u) & 0xFu) | ((hi_mn & 0xC0u) >> 2u);
            sc1 = ((lo_sm >> 8u) & 0xFu) | (((hi_sc >> 8u) & 0xC0u) >> 2u);
            m1  = ((lo_sm >> 12u) & 0xFu) | (((hi_mn >> 8u) & 0xC0u) >> 2u);
        }
        const device uint4* qp = (const device uint4*)(blk + 16u + (chunk << 5u));
        uint4 qa = qp[0];
        uint4 qb = qp[1];
        float d_sc0 = float(dm.x) * float(sc0);
        float d_sc1 = float(dm.x) * float(sc1);
        float dm_m0 = float(dm.y) * float(m0);
        float dm_m1 = float(dm.y) * float(m1);
        uint x_base = (b << 8u) + chunk_x_off;

        #define GGUF_Q4K_BATCH_TOK(T, ACC) { \
            const device half4* xp = (const device half4*)(x + (T) * p.in_features + x_base); \
            float dlo = 0.0f, dhi = 0.0f; \
            float4 slo = float4(0.0f), shi = float4(0.0f); \
            uint ws[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w }; \
            for (uint i = 0u; i < 8u; i++) { \
                float4 xl = float4(xp[i]); \
                float4 xh = float4(xp[i + 8u]); \
                slo += xl; shi += xh; \
                uint W = ws[i]; \
                dlo += dot(float4(float(W & 0xFu), float((W >> 8u) & 0xFu), float((W >> 16u) & 0xFu), float((W >> 24u) & 0xFu)), xl); \
                dhi += dot(float4(float((W >> 4u) & 0xFu), float((W >> 12u) & 0xFu), float((W >> 20u) & 0xFu), float((W >> 28u) & 0xFu)), xh); \
            } \
            float sum_lo = (slo.x + slo.y) + (slo.z + slo.w); \
            float sum_hi = (shi.x + shi.y) + (shi.z + shi.w); \
            ACC += (d_sc0 * dlo + d_sc1 * dhi) - (dm_m0 * sum_lo + dm_m1 * sum_hi); \
        }
        GGUF_Q4K_BATCH_TOK(0u, a0)
        if (M > 1u) GGUF_Q4K_BATCH_TOK(1u, a1)
        if (M > 2u) GGUF_Q4K_BATCH_TOK(2u, a2)
        if (M > 3u) GGUF_Q4K_BATCH_TOK(3u, a3)
        #undef GGUF_Q4K_BATCH_TOK
    }

    float s0 = simd_sum(a0);
    float s1 = (M > 1u) ? simd_sum(a1) : 0.0f;
    float s2 = (M > 2u) ? simd_sum(a2) : 0.0f;
    float s3 = (M > 3u) ? simd_sum(a3) : 0.0f;
    if (simd_lane == 0u) {
        float lb = (p.has_linear_bias & 1u) ? bias[row] : 0.0f;
        out[row] = OutT(s0 + lb);
        if (M > 1u) out[p.out_features + row] = OutT(s1 + lb);
        if (M > 2u) out[2u * p.out_features + row] = OutT(s2 + lb);
        if (M > 3u) out[3u * p.out_features + row] = OutT(s3 + lb);
    }
}

kernel void qmv_gguf_q4_k_batched(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device half* out              [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]
) {
    gguf_q4_k_batched_impl<half>(x, w, bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_gguf_q4_k_batched_f32out(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]
) {
    gguf_q4_k_batched_impl<float>(x, w, bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

template <typename OutT>
inline void gguf_q6_k_batched_impl(
    const device half* x,
    const device uchar* w,
    const device float* bias,
    device OutT* out,
    constant GgufLinearParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;
    uint M = p.seq_len; // 2..=4

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 210u;
    const device uchar* rp = w + row * row_bytes;

    uint blk_in_sg = simd_lane >> 3u;
    uint lane_in_blk = simd_lane & 7u;
    uint half_idx = lane_in_blk >> 2u;
    uint sub = lane_in_blk & 3u;
    uint l_base = sub << 3u;
    uint is = sub >> 1u;
    uint ql_off = half_idx * 64u + l_base;
    uint qh_off = half_idx * 32u + l_base;
    uint sc_idx = half_idx * 8u + is;
    uint x_lane_off = half_idx * 128u + l_base;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = blk_in_sg; b < n_blocks; b += 4u) {
        const device uchar* blk = rp + b * 210u;
        ushort4 ql0 = *(const device ushort4*)(blk + ql_off);
        ushort4 ql1 = *(const device ushort4*)(blk + ql_off + 32u);
        ushort4 qhb = *(const device ushort4*)(blk + 128u + qh_off);
        const device char* sc = (const device char*)(blk + 192u + sc_idx);
        float d = float(*(const device half*)(blk + 208u));
        float4 scv = float4(float(sc[0]), float(sc[2]), float(sc[4]), float(sc[6]));

        uint a0_x = ql0.x & 0xFFu, b0_x = ql0.x >> 8u, c0_x = ql0.y & 0xFFu, e0_x = ql0.y >> 8u;
        uint a1_x = ql1.x & 0xFFu, b1_x = ql1.x >> 8u, c1_x = ql1.y & 0xFFu, e1_x = ql1.y >> 8u;
        uint ha_x = qhb.x & 0xFFu, hb_x = qhb.x >> 8u, hc_x = qhb.y & 0xFFu, he_x = qhb.y >> 8u;

        float4 q1a = float4(float((a0_x & 0xFu) | ((ha_x & 3u) << 4u)), float((b0_x & 0xFu) | ((hb_x & 3u) << 4u)), float((c0_x & 0xFu) | ((hc_x & 3u) << 4u)), float((e0_x & 0xFu) | ((he_x & 3u) << 4u)));
        float4 q2a = float4(float((a1_x & 0xFu) | (((ha_x >> 2u) & 3u) << 4u)), float((b1_x & 0xFu) | (((hb_x >> 2u) & 3u) << 4u)), float((c1_x & 0xFu) | (((hc_x >> 2u) & 3u) << 4u)), float((e1_x & 0xFu) | (((he_x >> 2u) & 3u) << 4u)));
        float4 q3a = float4(float((a0_x >> 4u) | (((ha_x >> 4u) & 3u) << 4u)), float((b0_x >> 4u) | (((hb_x >> 4u) & 3u) << 4u)), float((c0_x >> 4u) | (((hc_x >> 4u) & 3u) << 4u)), float((e0_x >> 4u) | (((he_x >> 4u) & 3u) << 4u)));
        float4 q4a = float4(float((a1_x >> 4u) | (((ha_x >> 6u) & 3u) << 4u)), float((b1_x >> 4u) | (((hb_x >> 6u) & 3u) << 4u)), float((c1_x >> 4u) | (((hc_x >> 6u) & 3u) << 4u)), float((e1_x >> 4u) | (((he_x >> 6u) & 3u) << 4u)));

        uint a0_z = ql0.z & 0xFFu, b0_z = ql0.z >> 8u, c0_z = ql0.w & 0xFFu, e0_z = ql0.w >> 8u;
        uint a1_z = ql1.z & 0xFFu, b1_z = ql1.z >> 8u, c1_z = ql1.w & 0xFFu, e1_z = ql1.w >> 8u;
        uint ha_z = qhb.z & 0xFFu, hb_z = qhb.z >> 8u, hc_z = qhb.w & 0xFFu, he_z = qhb.w >> 8u;

        float4 q1b = float4(float((a0_z & 0xFu) | ((ha_z & 3u) << 4u)), float((b0_z & 0xFu) | ((hb_z & 3u) << 4u)), float((c0_z & 0xFu) | ((hc_z & 3u) << 4u)), float((e0_z & 0xFu) | ((he_z & 3u) << 4u)));
        float4 q2b = float4(float((a1_z & 0xFu) | (((ha_z >> 2u) & 3u) << 4u)), float((b1_z & 0xFu) | (((hb_z >> 2u) & 3u) << 4u)), float((c1_z & 0xFu) | (((hc_z >> 2u) & 3u) << 4u)), float((e1_z & 0xFu) | (((he_z >> 2u) & 3u) << 4u)));
        float4 q3b = float4(float((a0_z >> 4u) | (((ha_z >> 4u) & 3u) << 4u)), float((b0_z >> 4u) | (((hb_z >> 4u) & 3u) << 4u)), float((c0_z >> 4u) | (((hc_z >> 4u) & 3u) << 4u)), float((e0_z >> 4u) | (((he_z >> 4u) & 3u) << 4u)));
        float4 q4b = float4(float((a1_z >> 4u) | (((ha_z >> 6u) & 3u) << 4u)), float((b1_z >> 4u) | (((hb_z >> 6u) & 3u) << 4u)), float((c1_z >> 4u) | (((hc_z >> 6u) & 3u) << 4u)), float((e1_z >> 4u) | (((he_z >> 6u) & 3u) << 4u)));

        uint k_off = (b << 8u) + x_lane_off;

        #define GGUF_Q6K_BATCH_TOK(T, ACC) { \
            const device half* xt = x + (T) * p.in_features + k_off; \
            float4 x1a = float4(*(const device half4*)(xt + 0u)),  x1b = float4(*(const device half4*)(xt + 4u)); \
            float4 x2a = float4(*(const device half4*)(xt + 32u)), x2b = float4(*(const device half4*)(xt + 36u)); \
            float4 x3a = float4(*(const device half4*)(xt + 64u)), x3b = float4(*(const device half4*)(xt + 68u)); \
            float4 x4a = float4(*(const device half4*)(xt + 96u)), x4b = float4(*(const device half4*)(xt + 100u)); \
            float4 s1 = x1a + x1b, s2 = x2a + x2b, s3 = x3a + x3b, s4 = x4a + x4b; \
            float4 sum1234 = float4((s1.x+s1.y)+(s1.z+s1.w), (s2.x+s2.y)+(s2.z+s2.w), (s3.x+s3.y)+(s3.z+s3.w), (s4.x+s4.y)+(s4.z+s4.w)); \
            float4 dots = float4(dot(q1a, x1a) + dot(q1b, x1b), dot(q2a, x2a) + dot(q2b, x2b), dot(q3a, x3a) + dot(q3b, x3b), dot(q4a, x4a) + dot(q4b, x4b)) - 32.0f * sum1234; \
            ACC += d * dot(scv, dots); \
        }
        GGUF_Q6K_BATCH_TOK(0u, a0)
        if (M > 1u) GGUF_Q6K_BATCH_TOK(1u, a1)
        if (M > 2u) GGUF_Q6K_BATCH_TOK(2u, a2)
        if (M > 3u) GGUF_Q6K_BATCH_TOK(3u, a3)
        #undef GGUF_Q6K_BATCH_TOK
    }

    float s0 = simd_sum(a0);
    float s1 = (M > 1u) ? simd_sum(a1) : 0.0f;
    float s2 = (M > 2u) ? simd_sum(a2) : 0.0f;
    float s3 = (M > 3u) ? simd_sum(a3) : 0.0f;
    if (simd_lane == 0u) {
        float lb = (p.has_linear_bias & 1u) ? bias[row] : 0.0f;
        out[row] = OutT(s0 + lb);
        if (M > 1u) out[p.out_features + row] = OutT(s1 + lb);
        if (M > 2u) out[2u * p.out_features + row] = OutT(s2 + lb);
        if (M > 3u) out[3u * p.out_features + row] = OutT(s3 + lb);
    }
}

kernel void qmv_gguf_q6_k_batched(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device half* out              [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]
) {
    gguf_q6_k_batched_impl<half>(x, w, bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_gguf_q6_k_batched_f32out(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant GgufLinearParams& p  [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]
) {
    gguf_q6_k_batched_impl<float>(x, w, bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

// ============================================================================
// Extended GGUF Quantized Kernels: Q4_0, IQ4_NL, Q5_K, Q3_K, Q2_K, IQ4_XS
// ============================================================================

constant char KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline float gguf_q3_k_scale(const device uchar* sc_bytes, uint idx) {
    uint lo4, hi2;
    if (idx < 4u) {
        lo4 = sc_bytes[idx] & 0xFu;
        hi2 = (sc_bytes[8u + idx] >> 0u) & 3u;
    } else if (idx < 8u) {
        lo4 = sc_bytes[idx] & 0xFu;
        hi2 = (sc_bytes[4u + idx] >> 2u) & 3u;
    } else if (idx < 12u) {
        lo4 = sc_bytes[idx - 8u] >> 4u;
        hi2 = (sc_bytes[idx] >> 4u) & 3u;
    } else {
        lo4 = sc_bytes[idx - 8u] >> 4u;
        hi2 = (sc_bytes[idx - 4u] >> 6u) & 3u;
    }
    return float(int(lo4 | (hi2 << 4u)) - 32);
}

// ----------------------------------------------------------------------------
// 4. Q4_0 (32 weights / 18 bytes) & IQ4_NL (32 weights / 18 bytes)
//    2 rows per simdgroup (8 rows per 128-thread TG).
// ----------------------------------------------------------------------------
template <typename OutT, bool IS_IQ4_NL>
inline void gguf_q4_0_or_iq4nl_matvec_impl(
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
    uint row_bytes = n_blocks * 18u;
    const device uchar* rp0 = w + row0 * row_bytes;
    const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
    const device half* x_tok = x + tok * p.in_features;

    // 16 lanes cover 1 block (each lane handles j and j+16); 2 blocks in parallel per simdgroup
    uint blk_in_sg = simd_lane >> 4u;
    uint j = simd_lane & 15u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = blk_in_sg; b < n_blocks; b += 2u) {
        uint k_base = b << 5u;
        float xlo = float(x_tok[k_base + j]);
        float xhi = float(x_tok[k_base + j + 16u]);
        uint boff = b * 18u;

        const device uchar* b0 = rp0 + boff;
        float d0 = float(read_f16_unaligned(b0));
        uchar q0 = b0[2u + j];
        if (IS_IQ4_NL) {
            acc0 += d0 * (float(KVALUES_IQ4NL[q0 & 0xFu]) * xlo + float(KVALUES_IQ4NL[q0 >> 4u]) * xhi);
        } else {
            acc0 += d0 * ((float(q0 & 0xFu) - 8.0f) * xlo + (float(q0 >> 4u) - 8.0f) * xhi);
        }

        if (has_r1) {
            const device uchar* b1 = rp1 + boff;
            float d1 = float(read_f16_unaligned(b1));
            uchar q1 = b1[2u + j];
            if (IS_IQ4_NL) {
                acc1 += d1 * (float(KVALUES_IQ4NL[q1 & 0xFu]) * xlo + float(KVALUES_IQ4NL[q1 >> 4u]) * xhi);
            } else {
                acc1 += d1 * ((float(q1 & 0xFu) - 8.0f) * xlo + (float(q1 >> 4u) - 8.0f) * xhi);
            }
        }
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        bool has_bias = (p.has_linear_bias & 1u) != 0u;
        bool add_res  = (p.has_linear_bias & 2u) != 0u;
        if (has_bias) s0 += bias[row0];
        uint o0 = tok * p.out_features + row0;
        out[o0] = add_res ? OutT(float(out[o0]) + s0) : OutT(s0);
        if (has_r1) {
            if (has_bias) s1 += bias[row1];
            uint o1 = tok * p.out_features + row1;
            out[o1] = add_res ? OutT(float(out[o1]) + s1) : OutT(s1);
        }
    }
}

kernel void qmv_gguf_q4_0(
    const device half* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device half* out [[buffer(3)]],
    constant GgufLinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) { gguf_q4_0_or_iq4nl_matvec_impl<half, false>(x, w, bias, out, p, tgid, simd_lane, simd_id); }

kernel void qmv_gguf_q4_0_f32out(
    const device half* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device float* out [[buffer(3)]],
    constant GgufLinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) { gguf_q4_0_or_iq4nl_matvec_impl<float, false>(x, w, bias, out, p, tgid, simd_lane, simd_id); }

kernel void qmv_gguf_iq4_nl(
    const device half* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device half* out [[buffer(3)]],
    constant GgufLinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) { gguf_q4_0_or_iq4nl_matvec_impl<half, true>(x, w, bias, out, p, tgid, simd_lane, simd_id); }

kernel void qmv_gguf_iq4_nl_f32out(
    const device half* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device float* out [[buffer(3)]],
    constant GgufLinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) { gguf_q4_0_or_iq4nl_matvec_impl<float, true>(x, w, bias, out, p, tgid, simd_lane, simd_id); }

kernel void dequant_gguf_q4_0_to_f16(
    const device uchar* w [[buffer(0)]], device half* out [[buffer(1)]],
    constant GgufLinearParams& p [[buffer(2)]], constant DequantChunkParams& cp [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]
) {
    uint row_local = tgid.y;
    uint row = cp.n_offset + row_local;
    uint b = tgid.x;
    uint n_blocks = p.in_features >> 5u;
    if (row_local >= cp.n_len || row >= p.out_features || b >= n_blocks || lid >= 16u) return;
    const device uchar* blk = w + (row * n_blocks + b) * 18u;
    float d = float(read_f16_unaligned(blk));
    uchar q = blk[2u + lid];
    uint dst = row_local * p.in_features + (b << 5u);
    out[dst + lid]       = half(d * (float(q & 0xFu) - 8.0f));
    out[dst + lid + 16u] = half(d * (float(q >> 4u)  - 8.0f));
}

kernel void dequant_gguf_iq4_nl_to_f16(
    const device uchar* w [[buffer(0)]], device half* out [[buffer(1)]],
    constant GgufLinearParams& p [[buffer(2)]], constant DequantChunkParams& cp [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]
) {
    uint row_local = tgid.y;
    uint row = cp.n_offset + row_local;
    uint b = tgid.x;
    uint n_blocks = p.in_features >> 5u;
    if (row_local >= cp.n_len || row >= p.out_features || b >= n_blocks || lid >= 16u) return;
    const device uchar* blk = w + (row * n_blocks + b) * 18u;
    float d = float(read_f16_unaligned(blk));
    uchar q = blk[2u + lid];
    uint dst = row_local * p.in_features + (b << 5u);
    out[dst + lid]       = half(d * float(KVALUES_IQ4NL[q & 0xFu]));
    out[dst + lid + 16u] = half(d * float(KVALUES_IQ4NL[q >> 4u]));
}

kernel void embedding_gguf_q4_0(
    const device uint* token_ids [[buffer(0)]], const device uchar* w [[buffer(1)]],
    device half* out [[buffer(2)]], constant GgufEmbedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]
) {
    uint tok_idx = tgid.y;
    uint b = tgid.x;
    uint n_blocks = p.hidden_size >> 5u;
    if (tok_idx >= p.seq_len || b >= n_blocks || lid >= 16u) return;
    uint tid = token_ids[tok_idx];
    if (tid >= p.vocab_size) return;
    const device uchar* blk = w + (tid * n_blocks + b) * 18u;
    float d = float(read_f16_unaligned(blk));
    uchar q = blk[2u + lid];
    uint dst = tok_idx * p.hidden_size + (b << 5u);
    out[dst + lid]       = half(d * (float(q & 0xFu) - 8.0f));
    out[dst + lid + 16u] = half(d * (float(q >> 4u)  - 8.0f));
}

kernel void embedding_gguf_iq4_nl(
    const device uint* token_ids [[buffer(0)]], const device uchar* w [[buffer(1)]],
    device half* out [[buffer(2)]], constant GgufEmbedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]
) {
    uint tok_idx = tgid.y;
    uint b = tgid.x;
    uint n_blocks = p.hidden_size >> 5u;
    if (tok_idx >= p.seq_len || b >= n_blocks || lid >= 16u) return;
    uint tid = token_ids[tok_idx];
    if (tid >= p.vocab_size) return;
    const device uchar* blk = w + (tid * n_blocks + b) * 18u;
    float d = float(read_f16_unaligned(blk));
    uchar q = blk[2u + lid];
    uint dst = tok_idx * p.hidden_size + (b << 5u);
    out[dst + lid]       = half(d * float(KVALUES_IQ4NL[q & 0xFu]));
    out[dst + lid + 16u] = half(d * float(KVALUES_IQ4NL[q >> 4u]));
}

// ----------------------------------------------------------------------------
// 5. Q5_K: 256 weights per 176-byte super-block
//    Layout: f16 d [0..2], f16 dmin [2..4], u8 scales[12] [4..16],
//            u8 qh[32] [16..48], u8 qs[128] [48..176].
// ----------------------------------------------------------------------------
template <typename OutT>
inline void gguf_q5_k_matvec_impl(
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

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 176u;
    const device uchar* rp0 = w + row0 * row_bytes;
    const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
    const device half* x_tok = x + tok * p.in_features;

    // 32 lanes cover l = 0..31 across all 4 chunks of each 256-weight super-block
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < n_blocks; b++) {
        uint boff = b * 176u;
        const device uchar* b0 = rp0 + boff;
        float d0 = float(read_f16_unaligned(b0));
        float dm0 = float(read_f16_unaligned(b0 + 2u));
        uchar h0 = b0[16u + simd_lane];

        const device uchar* b1 = rp1 + boff;
        float d1 = has_r1 ? float(read_f16_unaligned(b1)) : 0.0f;
        float dm1 = has_r1 ? float(read_f16_unaligned(b1 + 2u)) : 0.0f;
        uchar h1 = has_r1 ? b1[16u + simd_lane] : 0u;

        uint k_blk = b << 8u;
        for (uint chunk = 0u; chunk < 4u; chunk++) {
            float xlo = float(x_tok[k_blk + (chunk << 6u) + simd_lane]);
            float xhi = float(x_tok[k_blk + (chunk << 6u) + 32u + simd_lane]);
            uint u1 = 1u << (chunk * 2u);
            uint u2 = 1u << (chunk * 2u + 1u);

            uchar sc0, m0, sc1, m1;
            gguf_get_scale_min_k4(chunk * 2u, b0 + 4u, sc0, m0);
            gguf_get_scale_min_k4(chunk * 2u + 1u, b0 + 4u, sc1, m1);
            uchar q0 = b0[48u + chunk * 32u + simd_lane];
            float w0_lo = d0 * float(sc0) * float((q0 & 0xFu) + ((h0 & u1) ? 16u : 0u)) - dm0 * float(m0);
            float w0_hi = d0 * float(sc1) * float((q0 >> 4u)  + ((h0 & u2) ? 16u : 0u)) - dm0 * float(m1);
            acc0 += w0_lo * xlo + w0_hi * xhi;

            if (has_r1) {
                gguf_get_scale_min_k4(chunk * 2u, b1 + 4u, sc0, m0);
                gguf_get_scale_min_k4(chunk * 2u + 1u, b1 + 4u, sc1, m1);
                uchar q1 = b1[48u + chunk * 32u + simd_lane];
                float w1_lo = d1 * float(sc0) * float((q1 & 0xFu) + ((h1 & u1) ? 16u : 0u)) - dm1 * float(m0);
                float w1_hi = d1 * float(sc1) * float((q1 >> 4u)  + ((h1 & u2) ? 16u : 0u)) - dm1 * float(m1);
                acc1 += w1_lo * xlo + w1_hi * xhi;
            }
        }
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        bool has_bias = (p.has_linear_bias & 1u) != 0u;
        bool add_res  = (p.has_linear_bias & 2u) != 0u;
        if (has_bias) s0 += bias[row0];
        uint o0 = tok * p.out_features + row0;
        out[o0] = add_res ? OutT(float(out[o0]) + s0) : OutT(s0);
        if (has_r1) {
            if (has_bias) s1 += bias[row1];
            uint o1 = tok * p.out_features + row1;
            out[o1] = add_res ? OutT(float(out[o1]) + s1) : OutT(s1);
        }
    }
}

kernel void qmv_gguf_q5_k(
    const device half* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device half* out [[buffer(3)]],
    constant GgufLinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) { gguf_q5_k_matvec_impl<half>(x, w, bias, out, p, tgid, simd_lane, simd_id); }

kernel void qmv_gguf_q5_k_f32out(
    const device half* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device float* out [[buffer(3)]],
    constant GgufLinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) { gguf_q5_k_matvec_impl<float>(x, w, bias, out, p, tgid, simd_lane, simd_id); }

kernel void dequant_gguf_q5_k_to_f16(
    const device uchar* w [[buffer(0)]], device half* out [[buffer(1)]],
    constant GgufLinearParams& p [[buffer(2)]], constant DequantChunkParams& cp [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]
) {
    uint row_local = tgid.y;
    uint row = cp.n_offset + row_local;
    uint b = tgid.x;
    uint n_blocks = p.in_features >> 8u;
    if (row_local >= cp.n_len || row >= p.out_features || b >= n_blocks || lid >= 32u) return;
    const device uchar* blk = w + (row * n_blocks + b) * 176u;
    float d = float(read_f16_unaligned(blk));
    float dmin = float(read_f16_unaligned(blk + 2u));
    uchar h = blk[16u + lid];
    uint dst = row_local * p.in_features + (b << 8u);
    for (uint chunk = 0u; chunk < 4u; chunk++) {
        uchar sc0, m0, sc1, m1;
        gguf_get_scale_min_k4(chunk * 2u, blk + 4u, sc0, m0);
        gguf_get_scale_min_k4(chunk * 2u + 1u, blk + 4u, sc1, m1);
        uchar q = blk[48u + chunk * 32u + lid];
        uint u1 = 1u << (chunk * 2u);
        uint u2 = 1u << (chunk * 2u + 1u);
        out[dst + (chunk << 6u) + lid]       = half(d * float(sc0) * float((q & 0xFu) + ((h & u1) ? 16u : 0u)) - dmin * float(m0));
        out[dst + (chunk << 6u) + 32u + lid] = half(d * float(sc1) * float((q >> 4u)  + ((h & u2) ? 16u : 0u)) - dmin * float(m1));
    }
}

kernel void embedding_gguf_q5_k(
    const device uint* token_ids [[buffer(0)]], const device uchar* w [[buffer(1)]],
    device half* out [[buffer(2)]], constant GgufEmbedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]
) {
    uint tok_idx = tgid.y;
    uint b = tgid.x;
    uint n_blocks = p.hidden_size >> 8u;
    if (tok_idx >= p.seq_len || b >= n_blocks || lid >= 32u) return;
    uint tid = token_ids[tok_idx];
    if (tid >= p.vocab_size) return;
    const device uchar* blk = w + (tid * n_blocks + b) * 176u;
    float d = float(read_f16_unaligned(blk));
    float dmin = float(read_f16_unaligned(blk + 2u));
    uchar h = blk[16u + lid];
    uint dst = tok_idx * p.hidden_size + (b << 8u);
    for (uint chunk = 0u; chunk < 4u; chunk++) {
        uchar sc0, m0, sc1, m1;
        gguf_get_scale_min_k4(chunk * 2u, blk + 4u, sc0, m0);
        gguf_get_scale_min_k4(chunk * 2u + 1u, blk + 4u, sc1, m1);
        uchar q = blk[48u + chunk * 32u + lid];
        uint u1 = 1u << (chunk * 2u);
        uint u2 = 1u << (chunk * 2u + 1u);
        out[dst + (chunk << 6u) + lid]       = half(d * float(sc0) * float((q & 0xFu) + ((h & u1) ? 16u : 0u)) - dmin * float(m0));
        out[dst + (chunk << 6u) + 32u + lid] = half(d * float(sc1) * float((q >> 4u)  + ((h & u2) ? 16u : 0u)) - dmin * float(m1));
    }
}

// ----------------------------------------------------------------------------
// 6. Q3_K: 256 weights per 110-byte super-block
//    Layout: u8 hmask[32] [0..32], u8 qs[64] [32..96], u8 scales[12] [96..108], f16 d [108..110].
// ----------------------------------------------------------------------------
template <typename OutT>
inline void gguf_q3_k_matvec_impl(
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

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 110u;
    const device uchar* rp0 = w + row0 * row_bytes;
    const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
    const device half* x_tok = x + tok * p.in_features;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint sub_half = simd_lane >> 4u; // 0 for 0..15, 1 for 16..31
    for (uint b = 0u; b < n_blocks; b++) {
        uint boff = b * 110u;
        const device uchar* b0 = rp0 + boff;
        float d0 = float(read_f16_unaligned(b0 + 108u));
        uchar hm0 = b0[simd_lane];

        const device uchar* b1 = rp1 + boff;
        float d1 = has_r1 ? float(read_f16_unaligned(b1 + 108u)) : 0.0f;
        uchar hm1 = has_r1 ? b1[simd_lane] : 0u;

        uint k_blk = b << 8u;
        for (uint n = 0u; n < 2u; n++) {
            uchar q0 = b0[32u + n * 32u + simd_lane];
            uchar q1 = has_r1 ? b1[32u + n * 32u + simd_lane] : 0u;
            for (uint j = 0u; j < 4u; j++) {
                float xv = float(x_tok[k_blk + n * 128u + j * 32u + simd_lane]);
                uint is = n * 8u + j * 2u + sub_half;
                uint m = 1u << (n * 4u + j);
                uint sh = j * 2u;

                float sc0 = gguf_q3_k_scale(b0 + 96u, is);
                int qv0 = int((q0 >> sh) & 3u) - ((hm0 & m) ? 0 : 4);
                acc0 += (d0 * sc0 * float(qv0)) * xv;

                if (has_r1) {
                    float sc1 = gguf_q3_k_scale(b1 + 96u, is);
                    int qv1 = int((q1 >> sh) & 3u) - ((hm1 & m) ? 0 : 4);
                    acc1 += (d1 * sc1 * float(qv1)) * xv;
                }
            }
        }
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        bool has_bias = (p.has_linear_bias & 1u) != 0u;
        bool add_res  = (p.has_linear_bias & 2u) != 0u;
        if (has_bias) s0 += bias[row0];
        uint o0 = tok * p.out_features + row0;
        out[o0] = add_res ? OutT(float(out[o0]) + s0) : OutT(s0);
        if (has_r1) {
            if (has_bias) s1 += bias[row1];
            uint o1 = tok * p.out_features + row1;
            out[o1] = add_res ? OutT(float(out[o1]) + s1) : OutT(s1);
        }
    }
}

kernel void qmv_gguf_q3_k(
    const device half* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device half* out [[buffer(3)]],
    constant GgufLinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) { gguf_q3_k_matvec_impl<half>(x, w, bias, out, p, tgid, simd_lane, simd_id); }

kernel void qmv_gguf_q3_k_f32out(
    const device half* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device float* out [[buffer(3)]],
    constant GgufLinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) { gguf_q3_k_matvec_impl<float>(x, w, bias, out, p, tgid, simd_lane, simd_id); }

kernel void dequant_gguf_q3_k_to_f16(
    const device uchar* w [[buffer(0)]], device half* out [[buffer(1)]],
    constant GgufLinearParams& p [[buffer(2)]], constant DequantChunkParams& cp [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]
) {
    uint row_local = tgid.y;
    uint row = cp.n_offset + row_local;
    uint b = tgid.x;
    uint n_blocks = p.in_features >> 8u;
    if (row_local >= cp.n_len || row >= p.out_features || b >= n_blocks || lid >= 32u) return;
    const device uchar* blk = w + (row * n_blocks + b) * 110u;
    float d = float(read_f16_unaligned(blk + 108u));
    uchar hm = blk[lid];
    uint sub_half = lid >> 4u;
    uint dst = row_local * p.in_features + (b << 8u);
    for (uint n = 0u; n < 2u; n++) {
        uchar q = blk[32u + n * 32u + lid];
        for (uint j = 0u; j < 4u; j++) {
            uint is = n * 8u + j * 2u + sub_half;
            uint m = 1u << (n * 4u + j);
            int qv = int((q >> (j * 2u)) & 3u) - ((hm & m) ? 0 : 4);
            out[dst + n * 128u + j * 32u + lid] = half(d * gguf_q3_k_scale(blk + 96u, is) * float(qv));
        }
    }
}

kernel void embedding_gguf_q3_k(
    const device uint* token_ids [[buffer(0)]], const device uchar* w [[buffer(1)]],
    device half* out [[buffer(2)]], constant GgufEmbedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]
) {
    uint tok_idx = tgid.y;
    uint b = tgid.x;
    uint n_blocks = p.hidden_size >> 8u;
    if (tok_idx >= p.seq_len || b >= n_blocks || lid >= 32u) return;
    uint tid = token_ids[tok_idx];
    if (tid >= p.vocab_size) return;
    const device uchar* blk = w + (tid * n_blocks + b) * 110u;
    float d = float(read_f16_unaligned(blk + 108u));
    uchar hm = blk[lid];
    uint sub_half = lid >> 4u;
    uint dst = tok_idx * p.hidden_size + (b << 8u);
    for (uint n = 0u; n < 2u; n++) {
        uchar q = blk[32u + n * 32u + lid];
        for (uint j = 0u; j < 4u; j++) {
            uint is = n * 8u + j * 2u + sub_half;
            uint m = 1u << (n * 4u + j);
            int qv = int((q >> (j * 2u)) & 3u) - ((hm & m) ? 0 : 4);
            out[dst + n * 128u + j * 32u + lid] = half(d * gguf_q3_k_scale(blk + 96u, is) * float(qv));
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Q2_K: 256 weights per 84-byte super-block
//    Layout: u8 scales[16] [0..16], u8 qs[64] [16..80], f16 d [80..82], f16 dmin [82..84].
// ----------------------------------------------------------------------------
template <typename OutT>
inline void gguf_q2_k_matvec_impl(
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

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 84u;
    const device uchar* rp0 = w + row0 * row_bytes;
    const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
    const device half* x_tok = x + tok * p.in_features;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint sub_half = simd_lane >> 4u;
    for (uint b = 0u; b < n_blocks; b++) {
        uint boff = b * 84u;
        const device uchar* b0 = rp0 + boff;
        float d0 = float(read_f16_unaligned(b0 + 80u));
        float dm0 = float(read_f16_unaligned(b0 + 82u));

        const device uchar* b1 = rp1 + boff;
        float d1 = has_r1 ? float(read_f16_unaligned(b1 + 80u)) : 0.0f;
        float dm1 = has_r1 ? float(read_f16_unaligned(b1 + 82u)) : 0.0f;

        uint k_blk = b << 8u;
        for (uint n = 0u; n < 2u; n++) {
            uchar q0 = b0[16u + n * 32u + simd_lane];
            uchar q1 = has_r1 ? b1[16u + n * 32u + simd_lane] : 0u;
            for (uint j = 0u; j < 4u; j++) {
                float xv = float(x_tok[k_blk + n * 128u + j * 32u + simd_lane]);
                uint is = n * 8u + j * 2u + sub_half;
                uint sh = j * 2u;

                uchar sc0 = b0[is];
                float w0 = d0 * float(sc0 & 0xFu) * float((q0 >> sh) & 3u) - dm0 * float(sc0 >> 4u);
                acc0 += w0 * xv;

                if (has_r1) {
                    uchar sc1 = b1[is];
                    float w1 = d1 * float(sc1 & 0xFu) * float((q1 >> sh) & 3u) - dm1 * float(sc1 >> 4u);
                    acc1 += w1 * xv;
                }
            }
        }
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        bool has_bias = (p.has_linear_bias & 1u) != 0u;
        bool add_res  = (p.has_linear_bias & 2u) != 0u;
        if (has_bias) s0 += bias[row0];
        uint o0 = tok * p.out_features + row0;
        out[o0] = add_res ? OutT(float(out[o0]) + s0) : OutT(s0);
        if (has_r1) {
            if (has_bias) s1 += bias[row1];
            uint o1 = tok * p.out_features + row1;
            out[o1] = add_res ? OutT(float(out[o1]) + s1) : OutT(s1);
        }
    }
}

kernel void qmv_gguf_q2_k(
    const device half* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device half* out [[buffer(3)]],
    constant GgufLinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) { gguf_q2_k_matvec_impl<half>(x, w, bias, out, p, tgid, simd_lane, simd_id); }

kernel void qmv_gguf_q2_k_f32out(
    const device half* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device float* out [[buffer(3)]],
    constant GgufLinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) { gguf_q2_k_matvec_impl<float>(x, w, bias, out, p, tgid, simd_lane, simd_id); }

kernel void dequant_gguf_q2_k_to_f16(
    const device uchar* w [[buffer(0)]], device half* out [[buffer(1)]],
    constant GgufLinearParams& p [[buffer(2)]], constant DequantChunkParams& cp [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]
) {
    uint row_local = tgid.y;
    uint row = cp.n_offset + row_local;
    uint b = tgid.x;
    uint n_blocks = p.in_features >> 8u;
    if (row_local >= cp.n_len || row >= p.out_features || b >= n_blocks || lid >= 32u) return;
    const device uchar* blk = w + (row * n_blocks + b) * 84u;
    float d = float(read_f16_unaligned(blk + 80u));
    float dmin = float(read_f16_unaligned(blk + 82u));
    uint sub_half = lid >> 4u;
    uint dst = row_local * p.in_features + (b << 8u);
    for (uint n = 0u; n < 2u; n++) {
        uchar q = blk[16u + n * 32u + lid];
        for (uint j = 0u; j < 4u; j++) {
            uint is = n * 8u + j * 2u + sub_half;
            uchar sc = blk[is];
            out[dst + n * 128u + j * 32u + lid] =
                half(d * float(sc & 0xFu) * float((q >> (j * 2u)) & 3u) - dmin * float(sc >> 4u));
        }
    }
}

kernel void embedding_gguf_q2_k(
    const device uint* token_ids [[buffer(0)]], const device uchar* w [[buffer(1)]],
    device half* out [[buffer(2)]], constant GgufEmbedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]
) {
    uint tok_idx = tgid.y;
    uint b = tgid.x;
    uint n_blocks = p.hidden_size >> 8u;
    if (tok_idx >= p.seq_len || b >= n_blocks || lid >= 32u) return;
    uint tid = token_ids[tok_idx];
    if (tid >= p.vocab_size) return;
    const device uchar* blk = w + (tid * n_blocks + b) * 84u;
    float d = float(read_f16_unaligned(blk + 80u));
    float dmin = float(read_f16_unaligned(blk + 82u));
    uint sub_half = lid >> 4u;
    uint dst = tok_idx * p.hidden_size + (b << 8u);
    for (uint n = 0u; n < 2u; n++) {
        uchar q = blk[16u + n * 32u + lid];
        for (uint j = 0u; j < 4u; j++) {
            uint is = n * 8u + j * 2u + sub_half;
            uchar sc = blk[is];
            out[dst + n * 128u + j * 32u + lid] =
                half(d * float(sc & 0xFu) * float((q >> (j * 2u)) & 3u) - dmin * float(sc >> 4u));
        }
    }
}

// ----------------------------------------------------------------------------
// 8. IQ4_XS: 256 weights per 136-byte super-block
//    Layout: f16 d [0..2], u16 scales_h [2..4], u8 scales_l[4] [4..8], u8 qs[128] [8..136].
// ----------------------------------------------------------------------------
template <typename OutT>
inline void gguf_iq4_xs_matvec_impl(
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

    uint n_blocks = p.in_features >> 8u;
    uint row_bytes = n_blocks * 136u;
    const device uchar* rp0 = w + row0 * row_bytes;
    const device uchar* rp1 = has_r1 ? (rp0 + row_bytes) : rp0;
    const device half* x_tok = x + tok * p.in_features;

    // 16 lanes per 32-weight sub-block => 2 sub-blocks in parallel per simdgroup (4 iterations for 8 sub-blocks)
    uint sb_off = simd_lane >> 4u; // 0 or 1
    uint j = simd_lane & 15u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < n_blocks; b++) {
        uint boff = b * 136u;
        const device uchar* b0 = rp0 + boff;
        float d0 = float(read_f16_unaligned(b0));
        ushort sh0 = ushort(b0[2u]) | (ushort(b0[3u]) << 8u);

        const device uchar* b1 = rp1 + boff;
        float d1 = has_r1 ? float(read_f16_unaligned(b1)) : 0.0f;
        ushort sh1 = has_r1 ? (ushort(b1[2u]) | (ushort(b1[3u]) << 8u)) : 0u;

        uint k_blk = b << 8u;
        for (uint ib = sb_off; ib < 8u; ib += 2u) {
            float xlo = float(x_tok[k_blk + (ib << 5u) + j]);
            float xhi = float(x_tok[k_blk + (ib << 5u) + j + 16u]);

            uint ls0 = ((b0[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0xFu)
                     | (((sh0 >> (2u * ib)) & 3u) << 4u);
            float dl0 = d0 * float(int(ls0) - 32);
            uchar q0 = b0[8u + ib * 16u + j];
            acc0 += dl0 * (float(KVALUES_IQ4NL[q0 & 0xFu]) * xlo + float(KVALUES_IQ4NL[q0 >> 4u]) * xhi);

            if (has_r1) {
                uint ls1 = ((b1[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0xFu)
                         | (((sh1 >> (2u * ib)) & 3u) << 4u);
                float dl1 = d1 * float(int(ls1) - 32);
                uchar q1 = b1[8u + ib * 16u + j];
                acc1 += dl1 * (float(KVALUES_IQ4NL[q1 & 0xFu]) * xlo + float(KVALUES_IQ4NL[q1 >> 4u]) * xhi);
            }
        }
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        bool has_bias = (p.has_linear_bias & 1u) != 0u;
        bool add_res  = (p.has_linear_bias & 2u) != 0u;
        if (has_bias) s0 += bias[row0];
        uint o0 = tok * p.out_features + row0;
        out[o0] = add_res ? OutT(float(out[o0]) + s0) : OutT(s0);
        if (has_r1) {
            if (has_bias) s1 += bias[row1];
            uint o1 = tok * p.out_features + row1;
            out[o1] = add_res ? OutT(float(out[o1]) + s1) : OutT(s1);
        }
    }
}

kernel void qmv_gguf_iq4_xs(
    const device half* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device half* out [[buffer(3)]],
    constant GgufLinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) { gguf_iq4_xs_matvec_impl<half>(x, w, bias, out, p, tgid, simd_lane, simd_id); }

kernel void qmv_gguf_iq4_xs_f32out(
    const device half* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device float* out [[buffer(3)]],
    constant GgufLinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) { gguf_iq4_xs_matvec_impl<float>(x, w, bias, out, p, tgid, simd_lane, simd_id); }

kernel void dequant_gguf_iq4_xs_to_f16(
    const device uchar* w [[buffer(0)]], device half* out [[buffer(1)]],
    constant GgufLinearParams& p [[buffer(2)]], constant DequantChunkParams& cp [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]
) {
    uint row_local = tgid.y;
    uint row = cp.n_offset + row_local;
    uint b = tgid.x;
    uint n_blocks = p.in_features >> 8u;
    if (row_local >= cp.n_len || row >= p.out_features || b >= n_blocks || lid >= 32u) return;
    const device uchar* blk = w + (row * n_blocks + b) * 136u;
    float d = float(read_f16_unaligned(blk));
    ushort sh = ushort(blk[2u]) | (ushort(blk[3u]) << 8u);
    uint sb_off = lid >> 4u;
    uint j = lid & 15u;
    uint dst = row_local * p.in_features + (b << 8u);
    for (uint ib = sb_off; ib < 8u; ib += 2u) {
        uint ls = ((blk[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0xFu)
                | (((sh >> (2u * ib)) & 3u) << 4u);
        float dl = d * float(int(ls) - 32);
        uchar q = blk[8u + ib * 16u + j];
        out[dst + (ib << 5u) + j]       = half(dl * float(KVALUES_IQ4NL[q & 0xFu]));
        out[dst + (ib << 5u) + j + 16u] = half(dl * float(KVALUES_IQ4NL[q >> 4u]));
    }
}

kernel void embedding_gguf_iq4_xs(
    const device uint* token_ids [[buffer(0)]], const device uchar* w [[buffer(1)]],
    device half* out [[buffer(2)]], constant GgufEmbedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]
) {
    uint tok_idx = tgid.y;
    uint b = tgid.x;
    uint n_blocks = p.hidden_size >> 8u;
    if (tok_idx >= p.seq_len || b >= n_blocks || lid >= 32u) return;
    uint tid = token_ids[tok_idx];
    if (tid >= p.vocab_size) return;
    const device uchar* blk = w + (tid * n_blocks + b) * 136u;
    float d = float(read_f16_unaligned(blk));
    ushort sh = ushort(blk[2u]) | (ushort(blk[3u]) << 8u);
    uint sb_off = lid >> 4u;
    uint j = lid & 15u;
    uint dst = tok_idx * p.hidden_size + (b << 8u);
    for (uint ib = sb_off; ib < 8u; ib += 2u) {
        uint ls = ((blk[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0xFu)
                | (((sh >> (2u * ib)) & 3u) << 4u);
        float dl = d * float(int(ls) - 32);
        uchar q = blk[8u + ib * 16u + j];
        out[dst + (ib << 5u) + j]       = half(dl * float(KVALUES_IQ4NL[q & 0xFu]));
        out[dst + (ib << 5u) + j + 16u] = half(dl * float(KVALUES_IQ4NL[q >> 4u]));
    }
}
