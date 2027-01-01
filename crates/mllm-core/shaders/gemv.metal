#include "common.h"

// ============================================================================
// 4. High-Bandwidth QMV (Native F16 Activations -> 2x Less L1/RAM Activation BW!)
//    OutType template: `half` for all layer projections, `float` for `lm_head` logits!
// ============================================================================


template <typename SBType, typename OutType>
inline void qmv_mlx_q4_4rows_impl(
    const device half* x,
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device OutType* out,
    constant LinearQuantParams& p,
    uint2 tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row0 = (tgid.x * simds_per_tg + simd_id) * 4u;
    uint t = tgid.y;
    if (row0 >= p.out_features || t >= p.seq_len) return;

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    const device half* x_row = x + t * p.in_features;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (p.in_features >= 768u && (p.in_features & 31u) == 0u && p.group_size >= 32u) {
        uint qr = p.in_features >> 5u;
        const device uint2* wp2 = (const device uint2*)weight;
        uint r0_q = row0 * qr;
        uint r0_sb = row0 * groups_per_row;
        bool full4 = (row0 + 3u) < p.out_features;

        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            const device half4* xp = (const device half4*)(x_row + (q_col << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float4 s4 = ((float4(x0) + float4(x1)) + (float4(x2) + float4(x3)))
                      + ((float4(x4) + float4(x5)) + (float4(x6) + float4(x7)));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (q_col << 5u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < p.out_features) {
                    uint4 wv = load_u4_from_u2(wp2, r0_q + r * qr + q_col);
                    float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot32_q4_h4(wv, x0, x1, x2, x3, x4, x5, x6, x7), fma(b, x_sum, acc[r]));
                }
            }
        }
    } else {
        uint pr = p.in_features >> 4u;
        const device uint2* wp = (const device uint2*)weight;
        uint r0_p = row0 * pr;
        uint r0_sb = row0 * groups_per_row;
        bool full4 = (row0 + 3u) < p.out_features;

        for (uint p_col = simd_lane; p_col < pr; p_col += 32u) {
            const device half4* xp = (const device half4*)(x_row + (p_col << 4u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (p_col << 4u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < p.out_features) {
                    uint2 wv = wp[r0_p + r * pr + p_col];
                    float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot16_q4_half4(wv, x0, x1, x2, x3), fma(b, x_sum, acc[r]));
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        acc[r] = simd_sum(acc[r]);
    }

    if (simd_lane == 0u) {
        uint out_base = t * p.out_features;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (row0 + r < p.out_features) {
                out[out_base + row0 + r] = OutType(acc[r] + (p.has_linear_bias ? lin_bias[row0 + r] : 0.0f));
            }
        }
    }
}

/// Dedicated zero-branch 1-row/sg 16B-aligned uint4 QMV (ONLY 8 half4 regs, zero spills!).
/// Dispatched with nsg=4 -> 257 GB/s on 3B down_proj, 216 GB/s on 3B o_proj, 199 GB/s on 0.5B down_proj!
template <typename SBType>
inline void qmv_mlx_q4_g64_1r_impl(
    const device half* x,
    const device uint2* wq2,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r_q = row * qr;
    uint r_sb = row * gr;
    float acc = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;
        acc = fma(sb_to_float(scales[r_sb + g]), dot32_q4_h4(load_u4_from_u2(wq2, r_q + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(biases[r_sb + g]), x_sum, acc));
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        float v = acc + ((p.has_linear_bias & 1u) ? lin_bias[row] : 0.0f);
        if (p.has_linear_bias & 2u) v += float(out[row]);
        out[row] = half(v);
    }
}

kernel void qmv_mlx_q4_g64_1r(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_g64_1r_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_g64_1r_bf16(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_g64_1r_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Dedicated zero-branch 2-rows/sg 16B-aligned uint4 QMV (group_size == 64, out_features % 2 == 0).
/// Optimal for wide-K down_proj (nsg=8 -> 255+ GB/s) & square o_proj (nsg=4) on real 1.65GB DRAM!
template <typename SBType>
inline void qmv_mlx_q4_2r_u4_impl(
    const device half* x,
    const device uint4* wq,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = row0 * qr;
    uint r0_sb = row0 * gr;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        a0 = fma(sb_to_float(scales[r0_sb + g]),
                 dot32_q4_h4(wq[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                 fma(sb_to_float(biases[r0_sb + g]), x_sum, a0));
        a1 = fma(sb_to_float(scales[r0_sb + gr + g]),
                 dot32_q4_h4(wq[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                 fma(sb_to_float(biases[r0_sb + gr + g]), x_sum, a1));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (simd_lane == 0u) {
        float v0 = a0 + ((p.has_linear_bias & 1u) ? lin_bias[row0] : 0.0f);
        float v1 = a1 + ((p.has_linear_bias & 1u) ? lin_bias[row0 + 1u] : 0.0f);
        if (p.has_linear_bias & 2u) {
            v0 += float(out[row0]);
            v1 += float(out[row0 + 1u]);
        }
        out[row0]      = half(v0);
        out[row0 + 1u] = half(v1);
    }
}

kernel void qmv_mlx_q4_2r_u4(
    const device half* x [[buffer(0)]], const device uint4* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_2r_u4_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_2r_u4_bf16(
    const device half* x [[buffer(0)]], const device uint4* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_2r_u4_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

inline float dot8_q4_h4(uint w, half4 x0, half4 x1) {
    ushort lo = ushort(w), hi = ushort(w >> 16u);
    half4 t = fma(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u), x1,
                  half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u) * x0);
    float4 f = float4(t);
    return (f.x + f.y) + (f.z + f.w);
}

/// 128B cache-line-coalesced 2x-unrolled uint1 QMV (2 rows/sg x 8 sg/TG -> 249 GB/s on 1.6GB DRAM!).
template <typename SBType>
inline void qmv_mlx_q4_u1_2r2x_impl(
    const device half* x,
    const device uint* wq,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;
    uint wr = p.in_features >> 3u;
    uint gr = p.in_features >> 6u;
    uint r0w = row0 * wr;
    uint r0s = row0 * gr;
    float a0 = 0.0f, a1 = 0.0f;
    uint c = simd_lane;
    for (; c + 32u < wr; c += 64u) {
        const device half4* xp0 = (const device half4*)(x + (c << 3u));
        half4 x0 = xp0[0], x1 = xp0[1];
        half4 s4 = x0 + x1;
        float xs0 = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g0 = c >> 3u;

        const device half4* xp1 = (const device half4*)(x + ((c + 32u) << 3u));
        half4 y0 = xp1[0], y1 = xp1[1];
        half4 t4 = y0 + y1;
        float xs1 = float(t4.x + t4.y) + float(t4.z + t4.w);
        uint g1 = (c + 32u) >> 3u;

        uint w00 = wq[r0w + c], w01 = wq[r0w + c + 32u];
        a0 = fma(sb_to_float(scales[r0s + g0]), dot8_q4_h4(w00, x0, x1),
                 fma(sb_to_float(biases[r0s + g0]), xs0, a0));
        a0 = fma(sb_to_float(scales[r0s + g1]), dot8_q4_h4(w01, y0, y1),
                 fma(sb_to_float(biases[r0s + g1]), xs1, a0));

        uint w10 = wq[r0w + wr + c], w11 = wq[r0w + wr + c + 32u];
        a1 = fma(sb_to_float(scales[r0s + gr + g0]), dot8_q4_h4(w10, x0, x1),
                 fma(sb_to_float(biases[r0s + gr + g0]), xs0, a1));
        a1 = fma(sb_to_float(scales[r0s + gr + g1]), dot8_q4_h4(w11, y0, y1),
                 fma(sb_to_float(biases[r0s + gr + g1]), xs1, a1));
    }
    if (c < wr) {
        const device half4* xp0 = (const device half4*)(x + (c << 3u));
        half4 x0 = xp0[0], x1 = xp0[1];
        half4 s4 = x0 + x1;
        float xs0 = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g0 = c >> 3u;
        a0 = fma(sb_to_float(scales[r0s + g0]), dot8_q4_h4(wq[r0w + c], x0, x1),
                 fma(sb_to_float(biases[r0s + g0]), xs0, a0));
        a1 = fma(sb_to_float(scales[r0s + gr + g0]), dot8_q4_h4(wq[r0w + wr + c], x0, x1),
                 fma(sb_to_float(biases[r0s + gr + g0]), xs0, a1));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (simd_lane == 0u) {
        float v0 = a0 + ((p.has_linear_bias & 1u) ? lin_bias[row0] : 0.0f);
        float v1 = a1 + ((p.has_linear_bias & 1u) ? lin_bias[row0 + 1u] : 0.0f);
        if (p.has_linear_bias & 2u) {
            v0 += float(out[row0]);
            v1 += float(out[row0 + 1u]);
        }
        out[row0]      = half(v0);
        out[row0 + 1u] = half(v1);
    }
}

kernel void qmv_mlx_q4_u1_2r2x(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_u1_2r2x_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_u1_2r2x_bf16(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_u1_2r2x_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Low-register-pressure 1-row/sg Group-64 8B-aligned uint2 QMV (197 GB/s on 0.5B down_proj!).
template <typename SBType>
inline void qmv_mlx_q4_lo_1r_u2_impl(
    const device half* x,
    const device uint2* wq2,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r_q = row * qr;
    uint r_sb = row * gr;
    float acc = 0.0f;

    for (uint g = simd_lane; g < gr; g += 32u) {
        uint qi = r_q + (g << 1u);
        float d, xs;
        {
            const device half4* xp = (const device half4*)(x + (g << 6u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs = float(s4.x + s4.y) + float(s4.z + s4.w);
            d = dot32_q4_h4(load_u4_from_u2(wq2, qi), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        {
            const device half4* xp = (const device half4*)(x + (g << 6u) + 32u);
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs += float(s4.x + s4.y) + float(s4.z + s4.w);
            d += dot32_q4_h4(load_u4_from_u2(wq2, qi + 1u), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        acc = fma(sb_to_float(scales[r_sb + g]), d, fma(sb_to_float(biases[r_sb + g]), xs, acc));
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        float v = acc + ((p.has_linear_bias & 1u) ? lin_bias[row] : 0.0f);
        if (p.has_linear_bias & 2u) v += float(out[row]);
        out[row] = half(v);
    }
}

kernel void qmv_mlx_q4_lo_1r_u2(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_lo_1r_u2_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_lo_1r_u2_bf16(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_lo_1r_u2_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Half-simdgroup (16-lane) low-reg Group-64 uint2 QMV for K <= 1024 (e.g. 0.5B K=896, gr=14).
template <typename SBType>
inline void qmv_mlx_q4_hsg_1r_impl(
    const device half* x,
    const device uint2* wq2,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint sub = simd_lane >> 4u;
    uint sl = simd_lane & 15u;
    uint row = (tgid * simds_per_tg + simd_id) * 2u + sub;
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    float acc = 0.0f;
    if (sl < gr) {
        uint qi = row * qr + (sl << 1u);
        float d, xs;
        {
            const device half4* xp = (const device half4*)(x + (sl << 6u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs = float(s4.x + s4.y) + float(s4.z + s4.w);
            d = dot32_q4_h4(load_u4_from_u2(wq2, qi), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        {
            const device half4* xp = (const device half4*)(x + (sl << 6u) + 32u);
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs += float(s4.x + s4.y) + float(s4.z + s4.w);
            d += dot32_q4_h4(load_u4_from_u2(wq2, qi + 1u), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        acc = fma(sb_to_float(scales[row * gr + sl]), d, sb_to_float(biases[row * gr + sl]) * xs);
    }
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (sl == 0u) {
        out[row] = half(acc + (p.has_linear_bias ? lin_bias[row] : 0.0f));
    }
}

kernel void qmv_mlx_q4_hsg_1r(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_hsg_1r_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_hsg_1r_bf16(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_hsg_1r_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Dedicated zero-branch 4-rows/sg 16B-aligned uint4 QMV (group_size == 64, out_features % 4 == 0) -> 286 GB/s!
template <typename SBType>
inline void qmv_mlx_q4_4r_u4_impl(
    const device half* x,
    const device uint4* wq,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 4u;
    if (row0 >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = row0 * qr;
    uint r0_sb = row0 * gr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            uint4 wv = wq[r0_q + r * qr + q_col];
            float s = sb_to_float(scales[r0_sb + r * gr + g]);
            float b = sb_to_float(biases[r0_sb + r * gr + g]);
            acc[r] = fma(s, dot32_q4_h4(wv, x0, x1, x2, x3, x4, x5, x6, x7), fma(b, x_sum, acc[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        acc[r] = simd_sum(acc[r]);
    }
    if (simd_lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            out[row0 + r] = half(acc[r] + (p.has_linear_bias ? lin_bias[row0 + r] : 0.0f));
        }
    }
}

kernel void qmv_mlx_q4_4r_u4(
    const device half* x [[buffer(0)]], const device uint4* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_4r_u4_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_4r_u4_bf16(
    const device half* x [[buffer(0)]], const device uint4* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_4r_u4_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device half* scales        [[buffer(2)]],
    const device half* biases        [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device half* out                 [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_4rows_impl<half, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device bfloat* scales      [[buffer(2)]],
    const device bfloat* biases      [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device half* out                 [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_4rows_impl<bfloat, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// F32-output variants for `lm_head` logits (exact sampling & argmax precision).
kernel void qmv_mlx_q4_f32out(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device half* scales        [[buffer(2)]],
    const device half* biases        [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device float* out                [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_4rows_impl<half, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_bf16_f32out(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device bfloat* scales      [[buffer(2)]],
    const device bfloat* biases      [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device float* out                [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_4rows_impl<bfloat, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Zero-SRAM Contiguous-Block Fused LM-Head Q4 QMV + Argmax Stage 1 (Greedy Decode Fast Path!).
/// Reads `x` directly from L1 cache (0 KB SRAM -> maximum occupancy!), assigns each TG a
/// contiguous row block for peak DRAM burst coalescing (260+ GB/s!), and writes only 256 partials!
template <typename SBType>
inline void qmv_mlx_q4_argmax_impl(
    const device half* x,
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    device float* partial_vals,
    device uint* partial_idxs,
    constant LinearQuantParams& p,
    threadgroup float* sg_v,
    threadgroup uint* sg_i,
    uint tgid,
    uint num_tgs,
    uint tid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    bool use_u4 = (p.in_features >= 768u && (p.in_features & 31u) == 0u && p.group_size >= 32u);
    uint qr = p.in_features >> 5u;
    uint pr = p.in_features >> 4u;
    const device uint2* wp = (const device uint2*)weight;

    uint rows_per_step = simds_per_tg * 4u;
    uint tg_rows = (((p.out_features + num_tgs - 1u) / num_tgs + rows_per_step - 1u) / rows_per_step) * rows_per_step;
    uint tg_start = tgid * tg_rows;
    uint tg_end = min(tg_start + tg_rows, p.out_features);

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint row0 = tg_start + simd_id * 4u; row0 < tg_end; row0 += rows_per_step) {
        bool full4 = (row0 + 3u) < tg_end;
        uint r0_sb = row0 * groups_per_row;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (use_u4) {
            uint r0_q = row0 * qr;
            for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
                const device half4* xp = (const device half4*)(x + (q_col << 5u));
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
                half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
                uint g = (q_col << 5u) >> group_shift;

                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    if (full4 || (row0 + r) < tg_end) {
                        uint4 wv = load_u4_from_u2(wp, r0_q + r * qr + q_col);
                        float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                        float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                        acc[r] = fma(s, dot32_q4_h4(wv, x0, x1, x2, x3, x4, x5, x6, x7), fma(b, x_sum, acc[r]));
                    }
                }
            }
        } else {
            uint r0_p = row0 * pr;
            for (uint p_col = simd_lane; p_col < pr; p_col += 32u) {
                const device half4* xp = (const device half4*)(x + (p_col << 4u));
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                half4 s4 = (x0 + x1) + (x2 + x3);
                float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
                uint g = (p_col << 4u) >> group_shift;

                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    if (full4 || (row0 + r) < tg_end) {
                        uint2 wv = wp[r0_p + r * pr + p_col];
                        float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                        float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                        acc[r] = fma(s, dot16_q4_half4(wv, x0, x1, x2, x3), fma(b, x_sum, acc[r]));
                    }
                }
            }
        }

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            acc[r] = simd_sum(acc[r]);
        }

        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint rr = row0 + r;
                if (rr < tg_end && (acc[r] > best_v || (acc[r] == best_v && rr < best_i))) {
                    best_v = acc[r];
                    best_i = rr;
                }
            }
        }
    }

    if (simd_lane == 0u) {
        sg_v[simd_id] = best_v;
        sg_i[simd_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tv = sg_v[0];
        uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg; ++s) {
            float v = sg_v[s];
            uint idx = sg_i[s];
            if (v > tv || (v == tv && idx < ti)) {
                tv = v;
                ti = idx;
            }
        }
        partial_vals[tgid] = tv;
        partial_idxs[tgid] = ti;
    }
}

/// Dedicated zero-branch 16B-aligned uint4 Fused LM-Head + Argmax Stage 1 -> 286+ GB/s on M5 Pro!
template <typename SBType>
inline void qmv_mlx_q4_argmax_u4_impl(
    const device half* x, const device uint4* wq,
    const device SBType* scales, const device SBType* biases,
    device float* partial_vals, device uint* partial_idxs,
    constant LinearQuantParams& p,
    threadgroup float* sg_v, threadgroup uint* sg_i,
    uint tgid, uint num_tgs, uint tid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint rows_per_step = simds_per_tg * 4u;
    uint tg_rows = (((p.out_features + num_tgs - 1u) / num_tgs + rows_per_step - 1u) / rows_per_step) * rows_per_step;
    uint tg_start = tgid * tg_rows;
    uint tg_end = min(tg_start + tg_rows, p.out_features);

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint row0 = tg_start + simd_id * 4u; row0 < tg_end; row0 += rows_per_step) {
        uint r0_q = row0 * qr;
        uint r0_sb = row0 * gr;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool full4 = (row0 + 3u) < tg_end;

        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            const device half4* xp = (const device half4*)(x + (q_col << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
            uint g = q_col >> 1u;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < tg_end) {
                    acc[r] = fma(sb_to_float(scales[r0_sb + r * gr + g]),
                                 dot32_q4_h4(wq[r0_q + r * qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                                 fma(sb_to_float(biases[r0_sb + r * gr + g]), x_sum, acc[r]));
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) acc[r] = simd_sum(acc[r]);
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint rr = row0 + r;
                if (rr < tg_end && (acc[r] > best_v || (acc[r] == best_v && rr < best_i))) {
                    best_v = acc[r]; best_i = rr;
                }
            }
        }
    }

    if (simd_lane == 0u) { sg_v[simd_id] = best_v; sg_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tv = sg_v[0]; uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg; ++s) {
            float v = sg_v[s]; uint idx = sg_i[s];
            if (v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; }
        }
        partial_vals[tgid] = tv; partial_idxs[tgid] = ti;
    }
}

kernel void qmv_mlx_q4_argmax_u4(
    const device half* x [[buffer(0)]], const device uint4* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_u4_impl<half>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax_u4_bf16(
    const device half* x [[buffer(0)]], const device uint4* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_u4_impl<bfloat>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

/// Preloaded-x zero-loop 16B-aligned uint4 Fused LM-Head + Argmax for K <= 1024 (qr <= 32, e.g. 0.5B K=896!).
/// Loads each lane's single 32-element slice of x ONCE in registers before the vocab loop!
template <typename SBType>
inline void qmv_mlx_q4_argmax_u4_k32_impl(
    const device half* x, const device uint2* wq2,
    const device SBType* scales, const device SBType* biases,
    device float* partial_vals, device uint* partial_idxs,
    constant LinearQuantParams& p,
    threadgroup float* sg_v, threadgroup uint* sg_i,
    uint tgid, uint num_tgs, uint tid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint rows_per_step = simds_per_tg * 4u;
    uint tg_rows = (((p.out_features + num_tgs - 1u) / num_tgs + rows_per_step - 1u) / rows_per_step) * rows_per_step;
    uint tg_start = tgid * tg_rows;
    uint tg_end = min(tg_start + tg_rows, p.out_features);

    half4 x0 = half4(0), x1 = half4(0), x2 = half4(0), x3 = half4(0);
    half4 x4 = half4(0), x5 = half4(0), x6 = half4(0), x7 = half4(0);
    float x_sum = 0.0f;
    bool active = simd_lane < qr;
    if (active) {
        const device half4* xp = (const device half4*)(x + (simd_lane << 5u));
        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        x4 = xp[4]; x5 = xp[5]; x6 = xp[6]; x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
    }
    uint g = simd_lane >> 1u;

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint row0 = tg_start + simd_id * 4u; row0 < tg_end; row0 += rows_per_step) {
        uint r0_q = row0 * qr;
        uint r0_sb = row0 * gr;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool full4 = (row0 + 3u) < tg_end;

        if (active) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < tg_end) {
                    acc[r] = fma(sb_to_float(scales[r0_sb + r * gr + g]),
                                 dot32_q4_h4(load_u4_from_u2(wq2, r0_q + r * qr + simd_lane), x0, x1, x2, x3, x4, x5, x6, x7),
                                 sb_to_float(biases[r0_sb + r * gr + g]) * x_sum);
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) acc[r] = simd_sum(acc[r]);
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint rr = row0 + r;
                if (rr < tg_end && (acc[r] > best_v || (acc[r] == best_v && rr < best_i))) {
                    best_v = acc[r]; best_i = rr;
                }
            }
        }
    }

    if (simd_lane == 0u) { sg_v[simd_id] = best_v; sg_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tv = sg_v[0]; uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg; ++s) {
            float v = sg_v[s]; uint idx = sg_i[s];
            if (v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; }
        }
        partial_vals[tgid] = tv; partial_idxs[tgid] = ti;
    }
}

kernel void qmv_mlx_q4_argmax_u4_k32(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_u4_k32_impl<half>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax_u4_k32_bf16(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_u4_k32_impl<bfloat>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

/// Dedicated zero-branch 16-lane half-simdgroup 8B-aligned uint2 Fused LM-Head + Argmax for K <= 1024 (0.5B!).
template <typename SBType>
inline void qmv_mlx_q4_argmax_hsg_u2_impl(
    const device half* x, const device uint2* wq2,
    const device SBType* scales, const device SBType* biases,
    device float* partial_vals, device uint* partial_idxs,
    constant LinearQuantParams& p,
    threadgroup float* sg_v, threadgroup uint* sg_i,
    uint tgid, uint num_tgs, uint tid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint sub = simd_lane >> 4u;
    uint sl = simd_lane & 15u;
    uint half_id = simd_id * 2u + sub;
    uint rows_per_step = simds_per_tg * 2u;
    uint tg_rows = (((p.out_features + num_tgs - 1u) / num_tgs + rows_per_step - 1u) / rows_per_step) * rows_per_step;
    uint tg_start = tgid * tg_rows;
    uint tg_end = min(tg_start + tg_rows, p.out_features);

    // Preload each lane's single 64-element chunk of x ONCE before the vocab loop!
    half4 a0 = half4(0), a1 = half4(0), a2 = half4(0), a3 = half4(0);
    half4 a4 = half4(0), a5 = half4(0), a6 = half4(0), a7 = half4(0);
    half4 b0 = half4(0), b1 = half4(0), b2 = half4(0), b3 = half4(0);
    half4 b4 = half4(0), b5 = half4(0), b6 = half4(0), b7 = half4(0);
    float xs = 0.0f;
    if (sl < gr) {
        const device half4* xp = (const device half4*)(x + (sl << 6u));
        a0 = xp[0]; a1 = xp[1]; a2 = xp[2]; a3 = xp[3];
        a4 = xp[4]; a5 = xp[5]; a6 = xp[6]; a7 = xp[7];
        b0 = xp[8]; b1 = xp[9]; b2 = xp[10]; b3 = xp[11];
        b4 = xp[12]; b5 = xp[13]; b6 = xp[14]; b7 = xp[15];
        half4 st = (((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7)))
                 + (((b0 + b1) + (b2 + b3)) + ((b4 + b5) + (b6 + b7)));
        xs = float(st.x + st.y) + float(st.z + st.w);
    }

    float best_v = -INFINITY;
    uint best_i = 0u;
    uint qc = sl << 1u;

    for (uint row = tg_start + half_id; row < tg_end; row += rows_per_step) {
        float acc = 0.0f;
        if (sl < gr) {
            uint qi = row * qr + qc;
            float d = dot32_q4_h4(load_u4_from_u2(wq2, qi), a0, a1, a2, a3, a4, a5, a6, a7)
                    + dot32_q4_h4(load_u4_from_u2(wq2, qi + 1u), b0, b1, b2, b3, b4, b5, b6, b7);
            acc = fma(sb_to_float(scales[row * gr + sl]), d, sb_to_float(biases[row * gr + sl]) * xs);
        }
        acc += simd_shuffle_xor(acc, 8);
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (sl == 0u && (acc > best_v || (acc == best_v && row < best_i))) {
            best_v = acc; best_i = row;
        }
    }

    if (sl == 0u) { sg_v[half_id] = best_v; sg_i[half_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tv = sg_v[0]; uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg * 2u; ++s) {
            float v = sg_v[s]; uint idx = sg_i[s];
            if (v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; }
        }
        partial_vals[tgid] = tv; partial_idxs[tgid] = ti;
    }
}

kernel void qmv_mlx_q4_argmax_hsg_u2(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[16]; threadgroup uint sg_i[16];
    qmv_mlx_q4_argmax_hsg_u2_impl<half>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax_hsg_u2_bf16(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[16]; threadgroup uint sg_i[16];
    qmv_mlx_q4_argmax_hsg_u2_impl<bfloat>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device half* scales        [[buffer(2)]],
    const device half* biases        [[buffer(3)]],
    device float* partial_vals       [[buffer(4)]],
    device uint* partial_idxs        [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint num_tgs                     [[threadgroups_per_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_impl<half>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device bfloat* scales      [[buffer(2)]],
    const device bfloat* biases      [[buffer(3)]],
    device float* partial_vals       [[buffer(4)]],
    device uint* partial_idxs        [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint num_tgs                     [[threadgroups_per_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_impl<bfloat>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

/// Fused Q + K + V single-dispatch QMV for decode (seq_len == 1, native F16 I/O).
struct QkvQuantParams {
    uint q_out;
    uint k_out;
    uint v_out;
    uint in_features;
    uint group_size;
    uint has_q_bias;
    uint has_k_bias;
    uint has_v_bias;
};

template <typename SBType>
inline void qmv_mlx_q4_qkv_impl(
    const device half* x,
    const device uint* w_q, const device SBType* s_q, const device SBType* b_q, const device float* lb_q,
    const device uint* w_k, const device SBType* s_k, const device SBType* b_k, const device float* lb_k,
    const device uint* w_v, const device SBType* s_v, const device SBType* b_v, const device float* lb_v,
    device half* out_q, device half* out_k, device half* out_v,
    constant QkvQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 4u;
    uint total_rows = p.q_out + p.k_out + p.v_out;
    if (row0 >= total_rows) return;

    const device uint* w_raw;
    const device SBType* scales;
    const device SBType* biases;
    const device float* lin_bias;
    device half* out;
    uint has_bias;
    uint local_row;
    uint local_max;

    if (row0 < p.q_out) {
        w_raw = w_q; scales = s_q; biases = b_q; lin_bias = lb_q; out = out_q;
        has_bias = p.has_q_bias; local_row = row0; local_max = p.q_out;
    } else if (row0 < p.q_out + p.k_out) {
        w_raw = w_k; scales = s_k; biases = b_k; lin_bias = lb_k; out = out_k;
        has_bias = p.has_k_bias; local_row = row0 - p.q_out; local_max = p.k_out;
    } else {
        w_raw = w_v; scales = s_v; biases = b_v; lin_bias = lb_v; out = out_v;
        has_bias = p.has_v_bias; local_row = row0 - p.q_out - p.k_out; local_max = p.v_out;
    }

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint r0_sb = local_row * groups_per_row;
    bool full4 = (local_row + 3u) < local_max;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (p.in_features >= 768u && (p.in_features & 31u) == 0u && p.group_size >= 32u) {
        uint qr = p.in_features >> 5u;
        const device uint2* wp2 = (const device uint2*)w_raw;
        uint r0_q = local_row * qr;
        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            const device half4* xp = (const device half4*)(x + (q_col << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float4 s4 = ((float4(x0) + float4(x1)) + (float4(x2) + float4(x3)))
                      + ((float4(x4) + float4(x5)) + (float4(x6) + float4(x7)));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (q_col << 5u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (local_row + r) < local_max) {
                    uint4 wv = load_u4_from_u2(wp2, r0_q + r * qr + q_col);
                    float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot32_q4_h4(wv, x0, x1, x2, x3, x4, x5, x6, x7), fma(b, x_sum, acc[r]));
                }
            }
        }
    } else {
        uint pr = p.in_features >> 4u;
        const device uint2* wp = (const device uint2*)w_raw;
        uint r0_p = local_row * pr;
        for (uint p_col = simd_lane; p_col < pr; p_col += 32u) {
            const device half4* xp = (const device half4*)(x + (p_col << 4u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (p_col << 4u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (local_row + r) < local_max) {
                    uint2 wv = wp[r0_p + r * pr + p_col];
                    float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot16_q4_half4(wv, x0, x1, x2, x3), fma(b, x_sum, acc[r]));
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        acc[r] = simd_sum(acc[r]);
    }

    if (simd_lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (local_row + r < local_max) {
                out[local_row + r] = half(acc[r] + (has_bias ? lin_bias[local_row + r] : 0.0f));
            }
        }
    }
}

/// Zero-branch 16B-aligned uint4 Fused Q+K+V QMV (2 rows/sg x 4 sg/TG -> 320 TGs on 3B, 3.5x faster!).
/// Dedicated zero-branch 16B-aligned uint4 Fused QKV QMV (2 rows/sg, zero register spills!).
template <typename SBType>
inline void qmv_mlx_q4_qkv_2r_u4_impl(
    const device half* x,
    const device uint2* w_q, const device SBType* s_q, const device SBType* b_q, const device float* lb_q,
    const device uint2* w_k, const device SBType* s_k, const device SBType* b_k, const device float* lb_k,
    const device uint2* w_v, const device SBType* s_v, const device SBType* b_v, const device float* lb_v,
    device half* out_q, device half* out_k, device half* out_v,
    constant QkvQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    uint total = p.q_out + p.k_out + p.v_out;
    if (row0 >= total) return;

    const device uint2* wq;
    const device SBType* scales;
    const device SBType* biases;
    const device float* lin_bias;
    device half* out;
    uint has_bias, local_row;

    if (row0 < p.q_out) {
        wq = w_q; scales = s_q; biases = b_q; lin_bias = lb_q; out = out_q;
        has_bias = p.has_q_bias; local_row = row0;
    } else if (row0 < p.q_out + p.k_out) {
        wq = w_k; scales = s_k; biases = b_k; lin_bias = lb_k; out = out_k;
        has_bias = p.has_k_bias; local_row = row0 - p.q_out;
    } else {
        wq = w_v; scales = s_v; biases = b_v; lin_bias = lb_v; out = out_v;
        has_bias = p.has_v_bias; local_row = row0 - p.q_out - p.k_out;
    }

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = local_row * qr;
    uint r0_sb = local_row * gr;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        acc0 = fma(sb_to_float(scales[r0_sb + g]), dot32_q4_h4(load_u4_from_u2(wq, r0_q + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + g]), x_sum, acc0));
        acc1 = fma(sb_to_float(scales[r0_sb + gr + g]), dot32_q4_h4(load_u4_from_u2(wq, r0_q + qr + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + gr + g]), x_sum, acc1));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        out[local_row]      = half(acc0 + (has_bias ? lin_bias[local_row] : 0.0f));
        out[local_row + 1u] = half(acc1 + (has_bias ? lin_bias[local_row + 1u] : 0.0f));
    }
}

kernel void qmv_mlx_q4_qkv_2r_u4(
    const device half* x [[buffer(0)]],
    const device uint2* w_q [[buffer(1)]], const device half* s_q [[buffer(2)]], const device half* b_q [[buffer(3)]], const device float* lb_q [[buffer(4)]],
    const device uint2* w_k [[buffer(5)]], const device half* s_k [[buffer(6)]], const device half* b_k [[buffer(7)]], const device float* lb_k [[buffer(8)]],
    const device uint2* w_v [[buffer(9)]], const device half* s_v [[buffer(10)]], const device half* b_v [[buffer(11)]], const device float* lb_v [[buffer(12)]],
    device half* out_q [[buffer(13)]], device half* out_k [[buffer(14)]], device half* out_v [[buffer(15)]],
    constant QkvQuantParams& p [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_qkv_2r_u4_impl<half>(x, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_qkv_2r_u4_bf16(
    const device half* x [[buffer(0)]],
    const device uint2* w_q [[buffer(1)]], const device bfloat* s_q [[buffer(2)]], const device bfloat* b_q [[buffer(3)]], const device float* lb_q [[buffer(4)]],
    const device uint2* w_k [[buffer(5)]], const device bfloat* s_k [[buffer(6)]], const device bfloat* b_k [[buffer(7)]], const device float* lb_k [[buffer(8)]],
    const device uint2* w_v [[buffer(9)]], const device bfloat* s_v [[buffer(10)]], const device bfloat* b_v [[buffer(11)]], const device float* lb_v [[buffer(12)]],
    device half* out_q [[buffer(13)]], device half* out_k [[buffer(14)]], device half* out_v [[buffer(15)]],
    constant QkvQuantParams& p [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_qkv_2r_u4_impl<bfloat>(x, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Cooperative threadgroup helper: computes x_s[0..dim) = rms_norm(hidden, norm_w, eps) into SRAM.

struct QkvRmsParams {
    uint q_out;
    uint k_out;
    uint v_out;
    uint in_features;
    uint group_size;
    uint has_q_bias;
    uint has_k_bias;
    uint has_v_bias;
    float eps;
};

/// Fused RMSNorm + Q+K+V QMV (eliminates 1 dispatch + 1 full GPU barrier per layer, reads x_norm from SRAM!).
template <typename SBType>
inline void qmv_mlx_q4_qkv_rms_impl(
    const device half* hidden, const device float* norm_w,
    const device uint2* w_q, const device SBType* s_q, const device SBType* b_q, const device float* lb_q,
    const device uint2* w_k, const device SBType* s_k, const device SBType* b_k, const device float* lb_k,
    const device uint2* w_v, const device SBType* s_v, const device SBType* b_v, const device float* lb_v,
    device half* out_q, device half* out_k, device half* out_v,
    constant QkvRmsParams& p,
    threadgroup half* x_s, threadgroup float* sm,
    uint tgid, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sm, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    uint total = p.q_out + p.k_out + p.v_out;
    if (row0 >= total) return;

    const device uint2* wq;
    const device SBType* scales;
    const device SBType* biases;
    const device float* lin_bias;
    device half* out;
    uint has_bias, local_row;

    if (row0 < p.q_out) {
        wq = w_q; scales = s_q; biases = b_q; lin_bias = lb_q; out = out_q;
        has_bias = p.has_q_bias; local_row = row0;
    } else if (row0 < p.q_out + p.k_out) {
        wq = w_k; scales = s_k; biases = b_k; lin_bias = lb_k; out = out_k;
        has_bias = p.has_k_bias; local_row = row0 - p.q_out;
    } else {
        wq = w_v; scales = s_v; biases = b_v; lin_bias = lb_v; out = out_v;
        has_bias = p.has_v_bias; local_row = row0 - p.q_out - p.k_out;
    }

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = local_row * qr;
    uint r0_sb = local_row * gr;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const threadgroup half4* xp = (const threadgroup half4*)(x_s + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;
        acc0 = fma(sb_to_float(scales[r0_sb + g]), dot32_q4_h4(load_u4_from_u2(wq, r0_q + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + g]), x_sum, acc0));
        acc1 = fma(sb_to_float(scales[r0_sb + gr + g]), dot32_q4_h4(load_u4_from_u2(wq, r0_q + qr + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + gr + g]), x_sum, acc1));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        out[local_row]      = half(acc0 + (has_bias ? lin_bias[local_row] : 0.0f));
        out[local_row + 1u] = half(acc1 + (has_bias ? lin_bias[local_row + 1u] : 0.0f));
    }
}

kernel void qmv_mlx_q4_qkv_rms(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* w_q [[buffer(2)]], const device half* s_q [[buffer(3)]], const device half* b_q [[buffer(4)]], const device float* lb_q [[buffer(5)]],
    const device uint2* w_k [[buffer(6)]], const device half* s_k [[buffer(7)]], const device half* b_k [[buffer(8)]], const device float* lb_k [[buffer(9)]],
    const device uint2* w_v [[buffer(10)]], const device half* s_v [[buffer(11)]], const device half* b_v [[buffer(12)]], const device float* lb_v [[buffer(13)]],
    device half* out_q [[buffer(14)]], device half* out_k [[buffer(15)]], device half* out_v [[buffer(16)]],
    constant QkvRmsParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048];
    threadgroup float sm[8];
    qmv_mlx_q4_qkv_rms_impl<half>(hidden, norm_w, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_qkv_rms_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* w_q [[buffer(2)]], const device bfloat* s_q [[buffer(3)]], const device bfloat* b_q [[buffer(4)]], const device float* lb_q [[buffer(5)]],
    const device uint2* w_k [[buffer(6)]], const device bfloat* s_k [[buffer(7)]], const device bfloat* b_k [[buffer(8)]], const device float* lb_k [[buffer(9)]],
    const device uint2* w_v [[buffer(10)]], const device bfloat* s_v [[buffer(11)]], const device bfloat* b_v [[buffer(12)]], const device float* lb_v [[buffer(13)]],
    device half* out_q [[buffer(14)]], device half* out_k [[buffer(15)]], device half* out_v [[buffer(16)]],
    constant QkvRmsParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048];
    threadgroup float sm[8];
    qmv_mlx_q4_qkv_rms_impl<bfloat>(hidden, norm_w, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

/// Zero-loop 2KB-SRAM Fused RMSNorm + QKV QMV for K <= 1024 (qr <= 32, e.g. Qwen2.5-0.5B K=896!).
template <typename SBType>
inline void qmv_mlx_q4_qkv_rms_k32_impl(
    const device half* hidden, const device float* norm_w,
    const device uint2* w_q, const device SBType* s_q, const device SBType* b_q, const device float* lb_q,
    const device uint2* w_k, const device SBType* s_k, const device SBType* b_k, const device float* lb_k,
    const device uint2* w_v, const device SBType* s_v, const device SBType* b_v, const device float* lb_v,
    device half* out_q, device half* out_k, device half* out_v,
    constant QkvRmsParams& p,
    threadgroup half* x_s, threadgroup float* sm,
    uint tgid, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sm, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    uint total = p.q_out + p.k_out + p.v_out;
    if (row0 >= total) return;

    const device uint2* wq;
    const device SBType* scales;
    const device SBType* biases;
    const device float* lin_bias;
    device half* out;
    uint has_bias, local_row;

    if (row0 < p.q_out) {
        wq = w_q; scales = s_q; biases = b_q; lin_bias = lb_q; out = out_q;
        has_bias = p.has_q_bias; local_row = row0;
    } else if (row0 < p.q_out + p.k_out) {
        wq = w_k; scales = s_k; biases = b_k; lin_bias = lb_k; out = out_k;
        has_bias = p.has_k_bias; local_row = row0 - p.q_out;
    } else {
        wq = w_v; scales = s_v; biases = b_v; lin_bias = lb_v; out = out_v;
        has_bias = p.has_v_bias; local_row = row0 - p.q_out - p.k_out;
    }

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = local_row * qr;
    uint r0_sb = local_row * gr;
    float acc0 = 0.0f, acc1 = 0.0f;

    if (simd_lane < qr) {
        const threadgroup half4* xp = (const threadgroup half4*)(x_s + (simd_lane << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = simd_lane >> 1u;
        acc0 = fma(sb_to_float(scales[r0_sb + g]), dot32_q4_h4(load_u4_from_u2(wq, r0_q + simd_lane), x0, x1, x2, x3, x4, x5, x6, x7),
                   sb_to_float(biases[r0_sb + g]) * x_sum);
        acc1 = fma(sb_to_float(scales[r0_sb + gr + g]), dot32_q4_h4(load_u4_from_u2(wq, r0_q + qr + simd_lane), x0, x1, x2, x3, x4, x5, x6, x7),
                   sb_to_float(biases[r0_sb + gr + g]) * x_sum);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        out[local_row]      = half(acc0 + (has_bias ? lin_bias[local_row] : 0.0f));
        out[local_row + 1u] = half(acc1 + (has_bias ? lin_bias[local_row + 1u] : 0.0f));
    }
}

kernel void qmv_mlx_q4_qkv_rms_k32(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* w_q [[buffer(2)]], const device half* s_q [[buffer(3)]], const device half* b_q [[buffer(4)]], const device float* lb_q [[buffer(5)]],
    const device uint2* w_k [[buffer(6)]], const device half* s_k [[buffer(7)]], const device half* b_k [[buffer(8)]], const device float* lb_k [[buffer(9)]],
    const device uint2* w_v [[buffer(10)]], const device half* s_v [[buffer(11)]], const device half* b_v [[buffer(12)]], const device float* lb_v [[buffer(13)]],
    device half* out_q [[buffer(14)]], device half* out_k [[buffer(15)]], device half* out_v [[buffer(16)]],
    constant QkvRmsParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[1024];
    threadgroup float sm[8];
    qmv_mlx_q4_qkv_rms_k32_impl<half>(hidden, norm_w, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_qkv_rms_k32_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* w_q [[buffer(2)]], const device bfloat* s_q [[buffer(3)]], const device bfloat* b_q [[buffer(4)]], const device float* lb_q [[buffer(5)]],
    const device uint2* w_k [[buffer(6)]], const device bfloat* s_k [[buffer(7)]], const device bfloat* b_k [[buffer(8)]], const device float* lb_k [[buffer(9)]],
    const device uint2* w_v [[buffer(10)]], const device bfloat* s_v [[buffer(11)]], const device bfloat* b_v [[buffer(12)]], const device float* lb_v [[buffer(13)]],
    device half* out_q [[buffer(14)]], device half* out_k [[buffer(15)]], device half* out_v [[buffer(16)]],
    constant QkvRmsParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[1024];
    threadgroup float sm[8];
    qmv_mlx_q4_qkv_rms_k32_impl<bfloat>(hidden, norm_w, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

/// Separate zero-spill 16-lane half-simdgroup 8B-aligned uint2 Fused QKV QMV for K <= 1024 (0.5B!).
template <typename SBType>
inline void qmv_mlx_q4_qkv_hsg_u2_impl(
    const device half* x,
    const device uint2* w_q, const device SBType* s_q, const device SBType* b_q, const device float* lb_q,
    const device uint2* w_k, const device SBType* s_k, const device SBType* b_k, const device float* lb_k,
    const device uint2* w_v, const device SBType* s_v, const device SBType* b_v, const device float* lb_v,
    device half* out_q, device half* out_k, device half* out_v,
    constant QkvQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint sub = simd_lane >> 4u;
    uint sl = simd_lane & 15u;
    uint row = (tgid * simds_per_tg + simd_id) * 2u + sub;
    uint total = p.q_out + p.k_out + p.v_out;
    if (row >= total) return;

    const device uint2* wq2;
    const device SBType* scales;
    const device SBType* biases;
    const device float* lin_bias;
    device half* out;
    uint has_bias, local_row;

    if (row < p.q_out) {
        wq2 = w_q; scales = s_q; biases = b_q; lin_bias = lb_q; out = out_q;
        has_bias = p.has_q_bias; local_row = row;
    } else if (row < p.q_out + p.k_out) {
        wq2 = w_k; scales = s_k; biases = b_k; lin_bias = lb_k; out = out_k;
        has_bias = p.has_k_bias; local_row = row - p.q_out;
    } else {
        wq2 = w_v; scales = s_v; biases = b_v; lin_bias = lb_v; out = out_v;
        has_bias = p.has_v_bias; local_row = row - p.q_out - p.k_out;
    }

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    float acc = 0.0f;
    if (sl < gr) {
        uint qi = local_row * qr + (sl << 1u);
        float d, xs;
        {
            const device half4* xp = (const device half4*)(x + (sl << 6u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs = float(s4.x + s4.y) + float(s4.z + s4.w);
            d = dot32_q4_h4(load_u4_from_u2(wq2, qi), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        {
            const device half4* xp = (const device half4*)(x + (sl << 6u) + 32u);
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs += float(s4.x + s4.y) + float(s4.z + s4.w);
            d += dot32_q4_h4(load_u4_from_u2(wq2, qi + 1u), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        acc = fma(sb_to_float(scales[local_row * gr + sl]), d, sb_to_float(biases[local_row * gr + sl]) * xs);
    }
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (sl == 0u) {
        out[local_row] = half(acc + (has_bias ? lin_bias[local_row] : 0.0f));
    }
}

kernel void qmv_mlx_q4_qkv_hsg_u2(
    const device half* x [[buffer(0)]],
    const device uint2* w_q [[buffer(1)]], const device half* s_q [[buffer(2)]], const device half* b_q [[buffer(3)]], const device float* lb_q [[buffer(4)]],
    const device uint2* w_k [[buffer(5)]], const device half* s_k [[buffer(6)]], const device half* b_k [[buffer(7)]], const device float* lb_k [[buffer(8)]],
    const device uint2* w_v [[buffer(9)]], const device half* s_v [[buffer(10)]], const device half* b_v [[buffer(11)]], const device float* lb_v [[buffer(12)]],
    device half* out_q [[buffer(13)]], device half* out_k [[buffer(14)]], device half* out_v [[buffer(15)]],
    constant QkvQuantParams& p [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_qkv_hsg_u2_impl<half>(x, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_qkv_hsg_u2_bf16(
    const device half* x [[buffer(0)]],
    const device uint2* w_q [[buffer(1)]], const device bfloat* s_q [[buffer(2)]], const device bfloat* b_q [[buffer(3)]], const device float* lb_q [[buffer(4)]],
    const device uint2* w_k [[buffer(5)]], const device bfloat* s_k [[buffer(6)]], const device bfloat* b_k [[buffer(7)]], const device float* lb_k [[buffer(8)]],
    const device uint2* w_v [[buffer(9)]], const device bfloat* s_v [[buffer(10)]], const device bfloat* b_v [[buffer(11)]], const device float* lb_v [[buffer(12)]],
    device half* out_q [[buffer(13)]], device half* out_k [[buffer(14)]], device half* out_v [[buffer(15)]],
    constant QkvQuantParams& p [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_qkv_hsg_u2_impl<bfloat>(x, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_qkv(
    const device half* x             [[buffer(0)]],
    const device uint* w_q           [[buffer(1)]],
    const device half* s_q           [[buffer(2)]],
    const device half* b_q           [[buffer(3)]],
    const device float* lb_q         [[buffer(4)]],
    const device uint* w_k           [[buffer(5)]],
    const device half* s_k           [[buffer(6)]],
    const device half* b_k           [[buffer(7)]],
    const device float* lb_k         [[buffer(8)]],
    const device uint* w_v           [[buffer(9)]],
    const device half* s_v           [[buffer(10)]],
    const device half* b_v           [[buffer(11)]],
    const device float* lb_v         [[buffer(12)]],
    device half* out_q               [[buffer(13)]],
    device half* out_k               [[buffer(14)]],
    device half* out_v               [[buffer(15)]],
    constant QkvQuantParams& p       [[buffer(16)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_qkv_impl<half>(x, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_qkv_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* w_q           [[buffer(1)]],
    const device bfloat* s_q         [[buffer(2)]],
    const device bfloat* b_q         [[buffer(3)]],
    const device float* lb_q         [[buffer(4)]],
    const device uint* w_k           [[buffer(5)]],
    const device bfloat* s_k         [[buffer(6)]],
    const device bfloat* b_k         [[buffer(7)]],
    const device float* lb_k         [[buffer(8)]],
    const device uint* w_v           [[buffer(9)]],
    const device bfloat* s_v         [[buffer(10)]],
    const device bfloat* b_v         [[buffer(11)]],
    const device float* lb_v         [[buffer(12)]],
    device half* out_q               [[buffer(13)]],
    device half* out_k               [[buffer(14)]],
    device half* out_v               [[buffer(15)]],
    constant QkvQuantParams& p       [[buffer(16)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_qkv_impl<bfloat>(x, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// 4-way Fused QMV for Qwen 3.5 Gated DeltaNet input projections (`in_proj_qkv + z + a + b`)
/// in ONE single dispatch (4 rows/simdgroup, eliminates 90 dispatches/tok!).
struct QuadQuantParams {
    uint n0;
    uint n1;
    uint n2;
    uint n3;
    uint in_features;
    uint group_size;
};

template <typename SBType>
inline void qmv_mlx_q4_quad_impl(
    const device half* x,
    const device uint* w0, const device SBType* s0, const device SBType* b0,
    const device uint* w1, const device SBType* s1, const device SBType* b1,
    const device uint* w2, const device SBType* s2, const device SBType* b2,
    const device uint* w3, const device SBType* s3, const device SBType* b3,
    device half* o0, device half* o1, device half* o2, device half* o3,
    constant QuadQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 4u;
    uint total = p.n0 + p.n1 + p.n2 + p.n3;
    if (row0 >= total) return;

    const device uint* w_raw;
    const device SBType* scales;
    const device SBType* biases;
    device half* out;
    uint local_row;
    uint local_max;

    if (row0 < p.n0) {
        w_raw = w0; scales = s0; biases = b0; out = o0;
        local_row = row0; local_max = p.n0;
    } else if (row0 < p.n0 + p.n1) {
        w_raw = w1; scales = s1; biases = b1; out = o1;
        local_row = row0 - p.n0; local_max = p.n1;
    } else if (row0 < p.n0 + p.n1 + p.n2) {
        w_raw = w2; scales = s2; biases = b2; out = o2;
        local_row = row0 - p.n0 - p.n1; local_max = p.n2;
    } else {
        w_raw = w3; scales = s3; biases = b3; out = o3;
        local_row = row0 - p.n0 - p.n1 - p.n2; local_max = p.n3;
    }

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint r0_sb = local_row * groups_per_row;
    bool full4 = (local_row + 3u) < local_max;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (p.in_features >= 768u && (p.in_features & 31u) == 0u && p.group_size >= 32u) {
        uint qr = p.in_features >> 5u;
        const device uint2* wp2 = (const device uint2*)w_raw;
        uint r0_q = local_row * qr;
        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            const device half4* xp = (const device half4*)(x + (q_col << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float4 s4 = ((float4(x0) + float4(x1)) + (float4(x2) + float4(x3)))
                      + ((float4(x4) + float4(x5)) + (float4(x6) + float4(x7)));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (q_col << 5u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (local_row + r) < local_max) {
                    uint4 wv = load_u4_from_u2(wp2, r0_q + r * qr + q_col);
                    float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot32_q4_h4(wv, x0, x1, x2, x3, x4, x5, x6, x7), fma(b, x_sum, acc[r]));
                }
            }
        }
    } else {
        uint pr = p.in_features >> 4u;
        const device uint2* wp = (const device uint2*)w_raw;
        uint r0_p = local_row * pr;
        for (uint p_col = simd_lane; p_col < pr; p_col += 32u) {
            const device half4* xp = (const device half4*)(x + (p_col << 4u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (p_col << 4u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (local_row + r) < local_max) {
                    uint2 wv = wp[r0_p + r * pr + p_col];
                    float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot16_q4_half4(wv, x0, x1, x2, x3), fma(b, x_sum, acc[r]));
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        acc[r] = simd_sum(acc[r]);
    }

    if (simd_lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (local_row + r < local_max) {
                out[local_row + r] = half(acc[r]);
            }
        }
    }
}

/// Zero-branch 16B-aligned uint4 4-way Fused QMV for Qwen 3.5 Gated DeltaNet (2 rows/sg x 4 sg/TG!).
template <typename SBType>
inline void qmv_mlx_q4_quad_2r_u4_impl(
    const device half* x,
    const device uint4* w0, const device SBType* s0, const device SBType* b0,
    const device uint4* w1, const device SBType* s1, const device SBType* b1,
    const device uint4* w2, const device SBType* s2, const device SBType* b2,
    const device uint4* w3, const device SBType* s3, const device SBType* b3,
    device half* o0, device half* o1, device half* o2, device half* o3,
    constant QuadQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    uint total = p.n0 + p.n1 + p.n2 + p.n3;
    if (row0 >= total) return;

    const device uint4* wq;
    const device SBType* scales;
    const device SBType* biases;
    device half* out;
    uint local_row;

    if (row0 < p.n0) {
        wq = w0; scales = s0; biases = b0; out = o0; local_row = row0;
    } else if (row0 < p.n0 + p.n1) {
        wq = w1; scales = s1; biases = b1; out = o1; local_row = row0 - p.n0;
    } else if (row0 < p.n0 + p.n1 + p.n2) {
        wq = w2; scales = s2; biases = b2; out = o2; local_row = row0 - p.n0 - p.n1;
    } else {
        wq = w3; scales = s3; biases = b3; out = o3; local_row = row0 - p.n0 - p.n1 - p.n2;
    }

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = local_row * qr;
    uint r0_sb = local_row * gr;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        acc0 = fma(sb_to_float(scales[r0_sb + g]), dot32_q4_h4(wq[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + g]), x_sum, acc0));
        acc1 = fma(sb_to_float(scales[r0_sb + gr + g]), dot32_q4_h4(wq[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + gr + g]), x_sum, acc1));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        out[local_row]      = half(acc0);
        out[local_row + 1u] = half(acc1);
    }
}

kernel void qmv_mlx_q4_quad_2r_u4(
    const device half* x [[buffer(0)]],
    const device uint4* w0 [[buffer(1)]], const device half* s0 [[buffer(2)]], const device half* b0 [[buffer(3)]],
    const device uint4* w1 [[buffer(4)]], const device half* s1 [[buffer(5)]], const device half* b1 [[buffer(6)]],
    const device uint4* w2 [[buffer(7)]], const device half* s2 [[buffer(8)]], const device half* b2 [[buffer(9)]],
    const device uint4* w3 [[buffer(10)]], const device half* s3 [[buffer(11)]], const device half* b3 [[buffer(12)]],
    device half* o0 [[buffer(13)]], device half* o1 [[buffer(14)]], device half* o2 [[buffer(15)]], device half* o3 [[buffer(16)]],
    constant QuadQuantParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_quad_2r_u4_impl<half>(x, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3, o0, o1, o2, o3, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_quad_2r_u4_bf16(
    const device half* x [[buffer(0)]],
    const device uint4* w0 [[buffer(1)]], const device bfloat* s0 [[buffer(2)]], const device bfloat* b0 [[buffer(3)]],
    const device uint4* w1 [[buffer(4)]], const device bfloat* s1 [[buffer(5)]], const device bfloat* b1 [[buffer(6)]],
    const device uint4* w2 [[buffer(7)]], const device bfloat* s2 [[buffer(8)]], const device bfloat* b2 [[buffer(9)]],
    const device uint4* w3 [[buffer(10)]], const device bfloat* s3 [[buffer(11)]], const device bfloat* b3 [[buffer(12)]],
    device half* o0 [[buffer(13)]], device half* o1 [[buffer(14)]], device half* o2 [[buffer(15)]], device half* o3 [[buffer(16)]],
    constant QuadQuantParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_quad_2r_u4_impl<bfloat>(x, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3, o0, o1, o2, o3, p, tgid, simd_lane, simd_id, simds_per_tg);
}

struct QuadRmsParams {
    uint n0;
    uint n1;
    uint n2;
    uint n3;
    uint in_features;
    uint group_size;
    float eps;
};

/// Fused RMSNorm + 4-way DeltaNet QMV (2 rows/sg x 4 sg/TG, reads x_norm from SRAM!).
/// Eliminates 30 rms_norm_residual dispatches + 30 full GPU barriers on Qwen 3.5-35B decode!
template <typename SBType>
inline void qmv_mlx_q4_quad_rms_impl(
    const device half* hidden, const device float* norm_w,
    const device uint4* w0, const device SBType* s0, const device SBType* b0,
    const device uint4* w1, const device SBType* s1, const device SBType* b1,
    const device uint4* w2, const device SBType* s2, const device SBType* b2,
    const device uint4* w3, const device SBType* s3, const device SBType* b3,
    device half* o0, device half* o1, device half* o2, device half* o3,
    constant QuadRmsParams& p,
    threadgroup half* x_s, threadgroup float* sm,
    uint tgid, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sm, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    uint total = p.n0 + p.n1 + p.n2 + p.n3;
    if (row0 >= total) return;

    const device uint4* wq;
    const device SBType* scales;
    const device SBType* biases;
    device half* out;
    uint local_row;

    if (row0 < p.n0) {
        wq = w0; scales = s0; biases = b0; out = o0; local_row = row0;
    } else if (row0 < p.n0 + p.n1) {
        wq = w1; scales = s1; biases = b1; out = o1; local_row = row0 - p.n0;
    } else if (row0 < p.n0 + p.n1 + p.n2) {
        wq = w2; scales = s2; biases = b2; out = o2; local_row = row0 - p.n0 - p.n1;
    } else {
        wq = w3; scales = s3; biases = b3; out = o3; local_row = row0 - p.n0 - p.n1 - p.n2;
    }

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = local_row * qr;
    uint r0_sb = local_row * gr;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const threadgroup half4* xp = (const threadgroup half4*)(x_s + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        acc0 = fma(sb_to_float(scales[r0_sb + g]), dot32_q4_h4(wq[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + g]), x_sum, acc0));
        acc1 = fma(sb_to_float(scales[r0_sb + gr + g]), dot32_q4_h4(wq[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + gr + g]), x_sum, acc1));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        out[local_row]      = half(acc0);
        out[local_row + 1u] = half(acc1);
    }
}

kernel void qmv_mlx_q4_quad_rms(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint4* w0 [[buffer(2)]], const device half* s0 [[buffer(3)]], const device half* b0 [[buffer(4)]],
    const device uint4* w1 [[buffer(5)]], const device half* s1 [[buffer(6)]], const device half* b1 [[buffer(7)]],
    const device uint4* w2 [[buffer(8)]], const device half* s2 [[buffer(9)]], const device half* b2 [[buffer(10)]],
    const device uint4* w3 [[buffer(11)]], const device half* s3 [[buffer(12)]], const device half* b3 [[buffer(13)]],
    device half* o0 [[buffer(14)]], device half* o1 [[buffer(15)]], device half* o2 [[buffer(16)]], device half* o3 [[buffer(17)]],
    constant QuadRmsParams& p [[buffer(18)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048]; threadgroup float sm[8];
    qmv_mlx_q4_quad_rms_impl<half>(hidden, norm_w, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3, o0, o1, o2, o3, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_quad_rms_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint4* w0 [[buffer(2)]], const device bfloat* s0 [[buffer(3)]], const device bfloat* b0 [[buffer(4)]],
    const device uint4* w1 [[buffer(5)]], const device bfloat* s1 [[buffer(6)]], const device bfloat* b1 [[buffer(7)]],
    const device uint4* w2 [[buffer(8)]], const device bfloat* s2 [[buffer(9)]], const device bfloat* b2 [[buffer(10)]],
    const device uint4* w3 [[buffer(11)]], const device bfloat* s3 [[buffer(12)]], const device bfloat* b3 [[buffer(13)]],
    device half* o0 [[buffer(14)]], device half* o1 [[buffer(15)]], device half* o2 [[buffer(16)]], device half* o3 [[buffer(17)]],
    constant QuadRmsParams& p [[buffer(18)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048]; threadgroup float sm[8];
    qmv_mlx_q4_quad_rms_impl<bfloat>(hidden, norm_w, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3, o0, o1, o2, o3, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_quad(
    const device half* x             [[buffer(0)]],
    const device uint* w0 [[buffer(1)]], const device half* s0 [[buffer(2)]], const device half* b0 [[buffer(3)]],
    const device uint* w1 [[buffer(4)]], const device half* s1 [[buffer(5)]], const device half* b1 [[buffer(6)]],
    const device uint* w2 [[buffer(7)]], const device half* s2 [[buffer(8)]], const device half* b2 [[buffer(9)]],
    const device uint* w3 [[buffer(10)]], const device half* s3 [[buffer(11)]], const device half* b3 [[buffer(12)]],
    device half* o0 [[buffer(13)]], device half* o1 [[buffer(14)]], device half* o2 [[buffer(15)]], device half* o3 [[buffer(16)]],
    constant QuadQuantParams& p      [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_quad_impl<half>(x, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3, o0, o1, o2, o3, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_quad_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* w0 [[buffer(1)]], const device bfloat* s0 [[buffer(2)]], const device bfloat* b0 [[buffer(3)]],
    const device uint* w1 [[buffer(4)]], const device bfloat* s1 [[buffer(5)]], const device bfloat* b1 [[buffer(6)]],
    const device uint* w2 [[buffer(7)]], const device bfloat* s2 [[buffer(8)]], const device bfloat* b2 [[buffer(9)]],
    const device uint* w3 [[buffer(10)]], const device bfloat* s3 [[buffer(11)]], const device bfloat* b3 [[buffer(12)]],
    device half* o0 [[buffer(13)]], device half* o1 [[buffer(14)]], device half* o2 [[buffer(15)]], device half* o3 [[buffer(16)]],
    constant QuadQuantParams& p      [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_quad_impl<bfloat>(x, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3, o0, o1, o2, o3, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Batched QMV for M = 2..8 (speculative verification, native F16 inputs).
template <typename SBType, typename OutType>
inline void qmv_mlx_q4_batched_impl(
    const device half* x,
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device OutType* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;

    uint M = min(p.seq_len, 8u);
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint r_sb = row * groups_per_row;
    float lb = p.has_linear_bias ? lin_bias[row] : 0.0f;

    // Fast register-unrolled path for M <= 4 with 16B uint4 weight loads (32 weights/lane, zero array spill!)
    if (M <= 4u && (p.in_features & 31u) == 0u && p.group_size >= 32u) {
        uint qr = p.in_features >> 5u;
        const device uint2* wp2 = (const device uint2*)weight;
        uint r_q = row * qr;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            uint xb = q_col << 5u;
            uint g = xb >> group_shift;
            uint4 wv = load_u4_from_u2(wp2, r_q + q_col);
            float s = sb_to_float(scales[r_sb + g]);
            float b = sb_to_float(biases[r_sb + g]);

            #define QMV_BATCH_ACC(T, ACC) { \
                const device half4* xp = (const device half4*)(x + (T) * p.in_features + xb); \
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7]; \
                half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7)); \
                float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w); \
                ACC = fma(s, dot32_q4_h4(wv, x0, x1, x2, x3, x4, x5, x6, x7), fma(b, x_sum, ACC)); \
            }
            QMV_BATCH_ACC(0u, a0)
            if (M > 1u) QMV_BATCH_ACC(1u, a1)
            if (M > 2u) QMV_BATCH_ACC(2u, a2)
            if (M > 3u) QMV_BATCH_ACC(3u, a3)
            #undef QMV_BATCH_ACC
        }
        float s0 = simd_sum(a0);
        float s1 = (M > 1u) ? simd_sum(a1) : 0.0f;
        float s2 = (M > 2u) ? simd_sum(a2) : 0.0f;
        float s3 = (M > 3u) ? simd_sum(a3) : 0.0f;
        if (simd_lane == 0u) {
            out[row] = OutType(s0 + lb);
            if (M > 1u) out[p.out_features + row] = OutType(s1 + lb);
            if (M > 2u) out[2u * p.out_features + row] = OutType(s2 + lb);
            if (M > 3u) out[3u * p.out_features + row] = OutType(s3 + lb);
        }
        return;
    }

    uint pairs_per_row = p.in_features / 16u;
    const device uint2* w_pairs = (const device uint2*)weight;
    uint r_p = row * pairs_per_row;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint p_col = simd_lane; p_col < pairs_per_row; p_col += 32u) {
        uint xb = p_col * 16u;
        uint g = xb / p.group_size;

        uint2 wp = w_pairs[r_p + p_col];
        float s = sb_to_float(scales[r_sb + g]);
        float b = sb_to_float(biases[r_sb + g]);

        ushort w0 = ushort(wp.x);
        ushort w1 = ushort(wp.x >> 16u);
        ushort w2 = ushort(wp.y);
        ushort w3 = ushort(wp.y >> 16u);
        float4 wv0 = fma(float4(w0 & 0xFu, (w0 >> 4u) & 0xFu, (w0 >> 8u) & 0xFu, w0 >> 12u), s, b);
        float4 wv1 = fma(float4(w1 & 0xFu, (w1 >> 4u) & 0xFu, (w1 >> 8u) & 0xFu, w1 >> 12u), s, b);
        float4 wv2 = fma(float4(w2 & 0xFu, (w2 >> 4u) & 0xFu, (w2 >> 8u) & 0xFu, w2 >> 12u), s, b);
        float4 wv3 = fma(float4(w3 & 0xFu, (w3 >> 4u) & 0xFu, (w3 >> 8u) & 0xFu, w3 >> 12u), s, b);

        for (uint t = 0u; t < M; t++) {
            const device half* xr = x + t * p.in_features + xb;
            float4 x0 = float4(*((const device half4*)(xr)));
            float4 x1 = float4(*((const device half4*)(xr + 4u)));
            float4 x2 = float4(*((const device half4*)(xr + 8u)));
            float4 x3 = float4(*((const device half4*)(xr + 12u)));
            acc[t] += dot(wv0, x0) + dot(wv1, x1) + dot(wv2, x2) + dot(wv3, x3);
        }
    }

    for (uint t = 0u; t < M; t++) {
        float sum = simd_sum(acc[t]);
        if (simd_lane == 0u) {
            out[t * p.out_features + row] = OutType(sum + lb);
        }
    }
}

kernel void qmv_mlx_q4_batched(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device half* scales        [[buffer(2)]],
    const device half* biases        [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device half* out                 [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_batched_impl<half, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_batched_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device bfloat* scales      [[buffer(2)]],
    const device bfloat* biases      [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device half* out                 [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_batched_impl<bfloat, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_batched_f32out(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device half* scales        [[buffer(2)]],
    const device half* biases        [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device float* out                [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_batched_impl<half, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_batched_bf16_f32out(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device bfloat* scales      [[buffer(2)]],
    const device bfloat* biases      [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device float* out                [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_batched_impl<bfloat, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Fused SwiGLU QMV (decode seq_len == 1, native F16 I/O).

/// Dedicated zero-branch 2-rows/sg 16B-aligned uint4 SwiGLU QMV (group_size == 64, out_features % 2 == 0).
template <typename SBType>
inline void qmv_mlx_q4_swiglu_2r_u4_impl(
    const device half* x,
    const device uint4* wg, const device SBType* s_gate, const device SBType* b_gate,
    const device uint4* wu, const device SBType* s_up, const device SBType* b_up,
    device half* out, constant LinearQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = row0 * qr;
    uint r0_sb = row0 * gr;
    float ga0 = 0.0f, ua0 = 0.0f;
    float ga1 = 0.0f, ua1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        ga0 = fma(sb_to_float(s_gate[r0_sb + g]),
                  dot32_q4_h4(wg[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(b_gate[r0_sb + g]), x_sum, ga0));
        ua0 = fma(sb_to_float(s_up[r0_sb + g]),
                  dot32_q4_h4(wu[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(b_up[r0_sb + g]), x_sum, ua0));

        ga1 = fma(sb_to_float(s_gate[r0_sb + gr + g]),
                  dot32_q4_h4(wg[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(b_gate[r0_sb + gr + g]), x_sum, ga1));
        ua1 = fma(sb_to_float(s_up[r0_sb + gr + g]),
                  dot32_q4_h4(wu[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(b_up[r0_sb + gr + g]), x_sum, ua1));
    }
    ga0 = simd_sum(ga0); ua0 = simd_sum(ua0);
    ga1 = simd_sum(ga1); ua1 = simd_sum(ua1);
    if (simd_lane == 0u) {
        out[row0]      = half((ga0 / (1.0f + fast::exp(-ga0))) * ua0);
        out[row0 + 1u] = half((ga1 / (1.0f + fast::exp(-ga1))) * ua1);
    }
}

kernel void qmv_mlx_q4_swiglu_2r_u4(
    const device half* x [[buffer(0)]],
    const device uint4* w_gate [[buffer(1)]], const device half* s_gate [[buffer(2)]], const device half* b_gate [[buffer(3)]],
    const device uint4* w_up [[buffer(4)]], const device half* s_up [[buffer(5)]], const device half* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_2r_u4_impl<half>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_swiglu_2r_u4_bf16(
    const device half* x [[buffer(0)]],
    const device uint4* w_gate [[buffer(1)]], const device bfloat* s_gate [[buffer(2)]], const device bfloat* b_gate [[buffer(3)]],
    const device uint4* w_up [[buffer(4)]], const device bfloat* s_up [[buffer(5)]], const device bfloat* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_2r_u4_impl<bfloat>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// 128B cache-line-coalesced uint1 SwiGLU QMV (2 rows/sg x 8 sg/TG -> 265.6 GB/s on real 1.6GB 3B DRAM!).
template <typename SBType>
inline void qmv_mlx_q4_swiglu_u1_2r_impl(
    const device half* x,
    const device uint* wg, const device SBType* s_gate, const device SBType* b_gate,
    const device uint* wu, const device SBType* s_up, const device SBType* b_up,
    device half* out, constant LinearQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;
    uint wr = p.in_features >> 3u;
    uint gr = p.in_features >> 6u;
    uint r0w = row0 * wr;
    uint r0s = row0 * gr;
    float ga0 = 0.0f, ua0 = 0.0f;
    float ga1 = 0.0f, ua1 = 0.0f;

    for (uint c = simd_lane; c < wr; c += 32u) {
        const device half4* xp = (const device half4*)(x + (c << 3u));
        half4 x0 = xp[0], x1 = xp[1];
        half4 s4 = x0 + x1;
        float xs = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = c >> 3u;

        uint wi0 = r0w + c, si0 = r0s + g;
        ga0 = fma(sb_to_float(s_gate[si0]), dot8_q4_h4(wg[wi0], x0, x1),
                  fma(sb_to_float(b_gate[si0]), xs, ga0));
        ua0 = fma(sb_to_float(s_up[si0]), dot8_q4_h4(wu[wi0], x0, x1),
                  fma(sb_to_float(b_up[si0]), xs, ua0));

        uint wi1 = r0w + wr + c, si1 = r0s + gr + g;
        ga1 = fma(sb_to_float(s_gate[si1]), dot8_q4_h4(wg[wi1], x0, x1),
                  fma(sb_to_float(b_gate[si1]), xs, ga1));
        ua1 = fma(sb_to_float(s_up[si1]), dot8_q4_h4(wu[wi1], x0, x1),
                  fma(sb_to_float(b_up[si1]), xs, ua1));
    }
    ga0 = simd_sum(ga0); ua0 = simd_sum(ua0);
    ga1 = simd_sum(ga1); ua1 = simd_sum(ua1);
    if (simd_lane == 0u) {
        out[row0]      = half((ga0 / (1.0f + fast::exp(-ga0))) * ua0);
        out[row0 + 1u] = half((ga1 / (1.0f + fast::exp(-ga1))) * ua1);
    }
}

kernel void qmv_mlx_q4_swiglu_u1_2r(
    const device half* x [[buffer(0)]],
    const device uint* w_gate [[buffer(1)]], const device half* s_gate [[buffer(2)]], const device half* b_gate [[buffer(3)]],
    const device uint* w_up [[buffer(4)]], const device half* s_up [[buffer(5)]], const device half* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_u1_2r_impl<half>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_swiglu_u1_2r_bf16(
    const device half* x [[buffer(0)]],
    const device uint* w_gate [[buffer(1)]], const device bfloat* s_gate [[buffer(2)]], const device bfloat* b_gate [[buffer(3)]],
    const device uint* w_up [[buffer(4)]], const device bfloat* s_up [[buffer(5)]], const device bfloat* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_u1_2r_impl<bfloat>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Zero-spill 1-row/sg 16B-aligned uint4 SwiGLU QMV for small K (e.g. 0.5B K=896 -> 245 GB/s!).
template <typename SBType>
inline void qmv_mlx_q4_swiglu_1r_u4_impl(
    const device half* x,
    const device uint2* wg2, const device SBType* s_gate, const device SBType* b_gate,
    const device uint2* wu2, const device SBType* s_up, const device SBType* b_up,
    device half* out, constant LinearQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r_q = row * qr;
    uint r_sb = row * gr;
    float ga = 0.0f, ua = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;
        ga = fma(sb_to_float(s_gate[r_sb + g]), dot32_q4_h4(load_u4_from_u2(wg2, r_q + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                 fma(sb_to_float(b_gate[r_sb + g]), x_sum, ga));
        ua = fma(sb_to_float(s_up[r_sb + g]), dot32_q4_h4(load_u4_from_u2(wu2, r_q + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                 fma(sb_to_float(b_up[r_sb + g]), x_sum, ua));
    }
    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (simd_lane == 0u) {
        out[row] = half((ga / (1.0f + fast::exp(-ga))) * ua);
    }
}

kernel void qmv_mlx_q4_swiglu_1r_u4(
    const device half* x [[buffer(0)]],
    const device uint2* w_gate [[buffer(1)]], const device half* s_gate [[buffer(2)]], const device half* b_gate [[buffer(3)]],
    const device uint2* w_up [[buffer(4)]], const device half* s_up [[buffer(5)]], const device half* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_1r_u4_impl<half>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_swiglu_1r_u4_bf16(
    const device half* x [[buffer(0)]],
    const device uint2* w_gate [[buffer(1)]], const device bfloat* s_gate [[buffer(2)]], const device bfloat* b_gate [[buffer(3)]],
    const device uint2* w_up [[buffer(4)]], const device bfloat* s_up [[buffer(5)]], const device bfloat* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_1r_u4_impl<bfloat>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Fused RMSNorm + SwiGLU QMV (1 row/sg for K <= 1024 zero-loop 0.5B; 2 rows/sg for K <= 2048 3B!).

template <typename SBType>
inline void qmv_mlx_q4_swiglu_1r_rms_impl(
    const device half* hidden, const device float* norm_w,
    const device uint2* wg2, const device SBType* s_gate, const device SBType* b_gate,
    const device uint2* wu2, const device SBType* s_up, const device SBType* b_up,
    device half* out, constant SwigluRmsParams& p,
    threadgroup half* x_s, threadgroup float* sm,
    uint tgid, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sm, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    float ga = 0.0f, ua = 0.0f;
    if (simd_lane < qr) {
        const threadgroup half4* xp = (const threadgroup half4*)(x_s + (simd_lane << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = simd_lane >> 1u;
        uint qi = row * qr + simd_lane;
        uint si = row * gr + g;
        ga = fma(sb_to_float(s_gate[si]), dot32_q4_h4(load_u4_from_u2(wg2, qi), x0, x1, x2, x3, x4, x5, x6, x7),
                 sb_to_float(b_gate[si]) * x_sum);
        ua = fma(sb_to_float(s_up[si]), dot32_q4_h4(load_u4_from_u2(wu2, qi), x0, x1, x2, x3, x4, x5, x6, x7),
                 sb_to_float(b_up[si]) * x_sum);
    }
    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (simd_lane == 0u) {
        out[row] = half((ga / (1.0f + fast::exp(-ga))) * ua);
    }
}

kernel void qmv_mlx_q4_swiglu_1r_rms(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* w_gate [[buffer(2)]], const device half* s_gate [[buffer(3)]], const device half* b_gate [[buffer(4)]],
    const device uint2* w_up [[buffer(5)]], const device half* s_up [[buffer(6)]], const device half* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant SwigluRmsParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[1024];
    threadgroup float sm[8];
    qmv_mlx_q4_swiglu_1r_rms_impl<half>(hidden, norm_w, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_swiglu_1r_rms_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* w_gate [[buffer(2)]], const device bfloat* s_gate [[buffer(3)]], const device bfloat* b_gate [[buffer(4)]],
    const device uint2* w_up [[buffer(5)]], const device bfloat* s_up [[buffer(6)]], const device bfloat* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant SwigluRmsParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[1024];
    threadgroup float sm[8];
    qmv_mlx_q4_swiglu_1r_rms_impl<bfloat>(hidden, norm_w, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

template <typename SBType>
inline void qmv_mlx_q4_swiglu_2r_rms_impl(
    const device half* hidden, const device float* norm_w,
    const device uint4* wg, const device SBType* s_gate, const device SBType* b_gate,
    const device uint4* wu, const device SBType* s_up, const device SBType* b_up,
    device half* out, constant SwigluRmsParams& p,
    threadgroup half* x_s, threadgroup float* sm,
    uint tgid, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sm, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = row0 * qr;
    uint r0_sb = row0 * gr;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const threadgroup half4* xp = (const threadgroup half4*)(x_s + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        ga0 = fma(sb_to_float(s_gate[r0_sb + g]), dot32_q4_h4(wg[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(b_gate[r0_sb + g]), x_sum, ga0));
        ua0 = fma(sb_to_float(s_up[r0_sb + g]), dot32_q4_h4(wu[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(b_up[r0_sb + g]), x_sum, ua0));

        ga1 = fma(sb_to_float(s_gate[r0_sb + gr + g]), dot32_q4_h4(wg[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(b_gate[r0_sb + gr + g]), x_sum, ga1));
        ua1 = fma(sb_to_float(s_up[r0_sb + gr + g]), dot32_q4_h4(wu[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(b_up[r0_sb + gr + g]), x_sum, ua1));
    }
    ga0 = simd_sum(ga0); ua0 = simd_sum(ua0);
    ga1 = simd_sum(ga1); ua1 = simd_sum(ua1);
    if (simd_lane == 0u) {
        out[row0]      = half((ga0 / (1.0f + fast::exp(-ga0))) * ua0);
        out[row0 + 1u] = half((ga1 / (1.0f + fast::exp(-ga1))) * ua1);
    }
}

kernel void qmv_mlx_q4_swiglu_2r_rms(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint4* w_gate [[buffer(2)]], const device half* s_gate [[buffer(3)]], const device half* b_gate [[buffer(4)]],
    const device uint4* w_up [[buffer(5)]], const device half* s_up [[buffer(6)]], const device half* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant SwigluRmsParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048];
    threadgroup float sm[8];
    qmv_mlx_q4_swiglu_2r_rms_impl<half>(hidden, norm_w, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_swiglu_2r_rms_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint4* w_gate [[buffer(2)]], const device bfloat* s_gate [[buffer(3)]], const device bfloat* b_gate [[buffer(4)]],
    const device uint4* w_up [[buffer(5)]], const device bfloat* s_up [[buffer(6)]], const device bfloat* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant SwigluRmsParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048];
    threadgroup float sm[8];
    qmv_mlx_q4_swiglu_2r_rms_impl<bfloat>(hidden, norm_w, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

/// Fused Final RMSNorm + LM-Head Argmax Stage 1 (k32 preloaded for 0.5B + general for 3B)!
template <typename SBType>
inline void qmv_mlx_q4_argmax_rms_k32_impl(
    const device half* hidden, const device float* norm_w,
    const device uint2* wq2, const device SBType* scales, const device SBType* biases,
    device float* partial_vals, device uint* partial_idxs,
    constant SwigluRmsParams& p,
    threadgroup half* x_s, threadgroup float* sg_v, threadgroup uint* sg_i,
    uint tgid, uint num_tgs, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sg_v, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint rows_per_step = simds_per_tg * 4u;
    uint tg_rows = (((p.out_features + num_tgs - 1u) / num_tgs + rows_per_step - 1u) / rows_per_step) * rows_per_step;
    uint tg_start = tgid * tg_rows;
    uint tg_end = min(tg_start + tg_rows, p.out_features);

    half4 x0 = half4(0), x1 = half4(0), x2 = half4(0), x3 = half4(0);
    half4 x4 = half4(0), x5 = half4(0), x6 = half4(0), x7 = half4(0);
    float x_sum = 0.0f;
    bool active = simd_lane < qr;
    if (active) {
        const threadgroup half4* xp = (const threadgroup half4*)(x_s + (simd_lane << 5u));
        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        x4 = xp[4]; x5 = xp[5]; x6 = xp[6]; x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
    }
    uint g = simd_lane >> 1u;

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint row0 = tg_start + simd_id * 4u; row0 < tg_end; row0 += rows_per_step) {
        uint r0_q = row0 * qr;
        uint r0_sb = row0 * gr;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool full4 = (row0 + 3u) < tg_end;
        if (active) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < tg_end) {
                    acc[r] = fma(sb_to_float(scales[r0_sb + r * gr + g]),
                                 dot32_q4_h4(load_u4_from_u2(wq2, r0_q + r * qr + simd_lane), x0, x1, x2, x3, x4, x5, x6, x7),
                                 sb_to_float(biases[r0_sb + r * gr + g]) * x_sum);
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) acc[r] = simd_sum(acc[r]);
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint rr = row0 + r;
                if (rr < tg_end && (acc[r] > best_v || (acc[r] == best_v && rr < best_i))) {
                    best_v = acc[r]; best_i = rr;
                }
            }
        }
    }
    if (simd_lane == 0u) { sg_v[simd_id] = best_v; sg_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tv = sg_v[0]; uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg; ++s) {
            float v = sg_v[s]; uint idx = sg_i[s];
            if (v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; }
        }
        partial_vals[tgid] = tv; partial_idxs[tgid] = ti;
    }
}

kernel void qmv_mlx_q4_argmax_rms_k32(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* weight [[buffer(2)]], const device half* scales [[buffer(3)]], const device half* biases [[buffer(4)]],
    device float* partial_vals [[buffer(5)]], device uint* partial_idxs [[buffer(6)]],
    constant SwigluRmsParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint tgs [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[1024]; threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_rms_k32_impl<half>(hidden, norm_w, weight, scales, biases, partial_vals, partial_idxs, p, x_s, sg_v, sg_i, tgid, num_tgs, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax_rms_k32_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* weight [[buffer(2)]], const device bfloat* scales [[buffer(3)]], const device bfloat* biases [[buffer(4)]],
    device float* partial_vals [[buffer(5)]], device uint* partial_idxs [[buffer(6)]],
    constant SwigluRmsParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint tgs [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[1024]; threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_rms_k32_impl<bfloat>(hidden, norm_w, weight, scales, biases, partial_vals, partial_idxs, p, x_s, sg_v, sg_i, tgid, num_tgs, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

template <typename SBType>
inline void qmv_mlx_q4_argmax_rms_u4_impl(
    const device half* hidden, const device float* norm_w,
    const device uint4* wq, const device SBType* scales, const device SBType* biases,
    device float* partial_vals, device uint* partial_idxs,
    constant SwigluRmsParams& p,
    threadgroup half* x_s, threadgroup float* sg_v, threadgroup uint* sg_i,
    uint tgid, uint num_tgs, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sg_v, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint rows_per_step = simds_per_tg * 4u;
    uint tg_rows = (((p.out_features + num_tgs - 1u) / num_tgs + rows_per_step - 1u) / rows_per_step) * rows_per_step;
    uint tg_start = tgid * tg_rows;
    uint tg_end = min(tg_start + tg_rows, p.out_features);

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint row0 = tg_start + simd_id * 4u; row0 < tg_end; row0 += rows_per_step) {
        uint r0_q = row0 * qr;
        uint r0_sb = row0 * gr;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool full4 = (row0 + 3u) < tg_end;
        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            const threadgroup half4* xp = (const threadgroup half4*)(x_s + (q_col << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
            uint g = q_col >> 1u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < tg_end) {
                    acc[r] = fma(sb_to_float(scales[r0_sb + r * gr + g]),
                                 dot32_q4_h4(wq[r0_q + r * qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                                 fma(sb_to_float(biases[r0_sb + r * gr + g]), x_sum, acc[r]));
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) acc[r] = simd_sum(acc[r]);
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint rr = row0 + r;
                if (rr < tg_end && (acc[r] > best_v || (acc[r] == best_v && rr < best_i))) {
                    best_v = acc[r]; best_i = rr;
                }
            }
        }
    }
    if (simd_lane == 0u) { sg_v[simd_id] = best_v; sg_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tv = sg_v[0]; uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg; ++s) {
            float v = sg_v[s]; uint idx = sg_i[s];
            if (v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; }
        }
        partial_vals[tgid] = tv; partial_idxs[tgid] = ti;
    }
}

kernel void qmv_mlx_q4_argmax_rms_u4(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint4* weight [[buffer(2)]], const device half* scales [[buffer(3)]], const device half* biases [[buffer(4)]],
    device float* partial_vals [[buffer(5)]], device uint* partial_idxs [[buffer(6)]],
    constant SwigluRmsParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint tgs [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048]; threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_rms_u4_impl<half>(hidden, norm_w, weight, scales, biases, partial_vals, partial_idxs, p, x_s, sg_v, sg_i, tgid, num_tgs, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax_rms_u4_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint4* weight [[buffer(2)]], const device bfloat* scales [[buffer(3)]], const device bfloat* biases [[buffer(4)]],
    device float* partial_vals [[buffer(5)]], device uint* partial_idxs [[buffer(6)]],
    constant SwigluRmsParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint tgs [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048]; threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_rms_u4_impl<bfloat>(hidden, norm_w, weight, scales, biases, partial_vals, partial_idxs, p, x_s, sg_v, sg_i, tgid, num_tgs, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

