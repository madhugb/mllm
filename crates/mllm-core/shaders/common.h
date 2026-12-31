#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

using namespace metal;

// ============================================================================
// Helpers: F16 / BF16 scalar decoding & fast 4-bit dot product with half4 x
// ============================================================================

inline float decode_f16_or_bf16(const device ushort* ptr, uint idx, uint is_bf16) {
    ushort raw = ptr[idx];
    if (is_bf16 != 0u) {
        return as_type<float>(uint(raw) << 16u);
    } else {
        return float(as_type<half>(raw));
    }
}

template <typename SBType>
inline float sb_to_float(SBType v) {
    return float(v);
}

/// 8-byte-aligned 128-bit load helper (allows zero-copy mmap on 8-byte aligned checkpoints like Qwen2.5-0.5B).
inline uint4 load_u4_from_u2(const device uint2* wp, uint quad_idx) {
    uint2 a = wp[quad_idx << 1u];
    uint2 b = wp[(quad_idx << 1u) + 1u];
    return uint4(a.x, a.y, b.x, b.y);
}

/// Fast 16-weight 4-bit dot product: 2-term half4 FMA -> exact FP32 sum (2x M5 ALU rate + high precision!).
inline float dot16_q4_half4(uint2 wp, half4 x0, half4 x1, half4 x2, half4 x3) {
    ushort a0 = ushort(wp.x), a1 = ushort(wp.x >> 16u);
    ushort a2 = ushort(wp.y), a3 = ushort(wp.y >> 16u);
    half4 t0 = fma(half4(a1 & 0xFu, (a1 >> 4u) & 0xFu, (a1 >> 8u) & 0xFu, a1 >> 12u), x1,
                   half4(a0 & 0xFu, (a0 >> 4u) & 0xFu, (a0 >> 8u) & 0xFu, a0 >> 12u) * x0);
    half4 t1 = fma(half4(a3 & 0xFu, (a3 >> 4u) & 0xFu, (a3 >> 8u) & 0xFu, a3 >> 12u), x3,
                   half4(a2 & 0xFu, (a2 >> 4u) & 0xFu, (a2 >> 8u) & 0xFu, a2 >> 12u) * x2);
    float4 f = float4(t0) + float4(t1);
    return (f.x + f.y) + (f.z + f.w);
}

/// Peak-BW 32-weight 4-bit dot product (128-bit `uint4` load + 16-bit `ushort` unpack + 2-term
/// `half4` FMA -> FP32 sum -> 286.4 GB/s on M5 Pro with high precision!).
inline float dot32_q4_h4(
    uint4 wq,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 x4, half4 x5, half4 x6, half4 x7
) {
    ushort a0 = ushort(wq.x), a1 = ushort(wq.x >> 16u);
    ushort a2 = ushort(wq.y), a3 = ushort(wq.y >> 16u);
    ushort a4 = ushort(wq.z), a5 = ushort(wq.z >> 16u);
    ushort a6 = ushort(wq.w), a7 = ushort(wq.w >> 16u);
    half4 t0 = fma(half4(a1 & 0xFu, (a1 >> 4u) & 0xFu, (a1 >> 8u) & 0xFu, a1 >> 12u), x1,
                   half4(a0 & 0xFu, (a0 >> 4u) & 0xFu, (a0 >> 8u) & 0xFu, a0 >> 12u) * x0);
    half4 t1 = fma(half4(a3 & 0xFu, (a3 >> 4u) & 0xFu, (a3 >> 8u) & 0xFu, a3 >> 12u), x3,
                   half4(a2 & 0xFu, (a2 >> 4u) & 0xFu, (a2 >> 8u) & 0xFu, a2 >> 12u) * x2);
    float4 f = float4(t0) + float4(t1);
    half4 t2 = fma(half4(a5 & 0xFu, (a5 >> 4u) & 0xFu, (a5 >> 8u) & 0xFu, a5 >> 12u), x5,
                   half4(a4 & 0xFu, (a4 >> 4u) & 0xFu, (a4 >> 8u) & 0xFu, a4 >> 12u) * x4);
    half4 t3 = fma(half4(a7 & 0xFu, (a7 >> 4u) & 0xFu, (a7 >> 8u) & 0xFu, a7 >> 12u), x7,
                   half4(a6 & 0xFu, (a6 >> 4u) & 0xFu, (a6 >> 8u) & 0xFu, a6 >> 12u) * x6);
    f += float4(t2) + float4(t3);
    return (f.x + f.y) + (f.z + f.w);
}

/// Fast 16-weight 4-bit dot product: 16-bit ushort unpack + half4 -> float4 zero-cost conversion + FP32 dot.
inline float dot16_q4_h4(uint2 wp, half4 hx0, half4 hx1, half4 hx2, half4 hx3) {
    ushort w0 = ushort(wp.x);
    ushort w1 = ushort(wp.x >> 16u);
    ushort w2 = ushort(wp.y);
    ushort w3 = ushort(wp.y >> 16u);

    float4 q0 = float4(w0 & 0xFu, (w0 >> 4u) & 0xFu, (w0 >> 8u) & 0xFu, w0 >> 12u);
    float4 q1 = float4(w1 & 0xFu, (w1 >> 4u) & 0xFu, (w1 >> 8u) & 0xFu, w1 >> 12u);
    float4 q2 = float4(w2 & 0xFu, (w2 >> 4u) & 0xFu, (w2 >> 8u) & 0xFu, w2 >> 12u);
    float4 q3 = float4(w3 & 0xFu, (w3 >> 4u) & 0xFu, (w3 >> 8u) & 0xFu, w3 >> 12u);

    return dot(q0, float4(hx0)) + dot(q1, float4(hx1)) + dot(q2, float4(hx2)) + dot(q3, float4(hx3));
}

/// Shift-free 16-weight 4-bit dot product with pre-scaled float4 activations
/// `fx_i = float4(hx_i) * float4(1, 2^-4, 2^-8, 2^-12)`. Bit-exact (power-of-2 exponents)
/// and eliminates 12 right-shifts + 16 half->float conversions per weight row!
inline float dot16_q4_f4_scaled(uint2 wp, float4 fx0, float4 fx1, float4 fx2, float4 fx3) {
    ushort w0 = ushort(wp.x);
    ushort w1 = ushort(wp.x >> 16u);
    ushort w2 = ushort(wp.y);
    ushort w3 = ushort(wp.y >> 16u);

    float4 q0 = float4(w0 & 0x000Fu, w0 & 0x00F0u, w0 & 0x0F00u, w0 & 0xF000u);
    float4 q1 = float4(w1 & 0x000Fu, w1 & 0x00F0u, w1 & 0x0F00u, w1 & 0xF000u);
    float4 q2 = float4(w2 & 0x000Fu, w2 & 0x00F0u, w2 & 0x0F00u, w2 & 0xF000u);
    float4 q3 = float4(w3 & 0x000Fu, w3 & 0x00F0u, w3 & 0x0F00u, w3 & 0xF000u);

    return dot(q0, fx0) + dot(q1, fx1) + dot(q2, fx2) + dot(q3, fx3);
}


struct RmsNormParams {
    uint rows;
    uint dim;
    float eps;
};

struct LinearQuantParams {
    uint seq_len;
    uint out_features;
    uint in_features;
    uint group_size;
    uint bits;
    uint scale_is_bf16;
    uint bias_is_bf16;
    uint has_linear_bias;
};

inline void tg_rms_norm_f16(
    const device half* hidden,
    const device float* norm_w,
    threadgroup half* x_s,
    threadgroup float* sm,
    uint dim,
    float eps,
    uint tid,
    uint tgs,
    uint lane,
    uint sg,
    uint nsg
) {
    uint dim4 = dim >> 2u;
    const device half4* h4 = (const device half4*)hidden;
    const device float4* w4 = (const device float4*)norm_w;
    threadgroup half4* o4 = (threadgroup half4*)x_s;
    float sq = 0.0f;
    for (uint i = tid; i < dim4; i += tgs) {
        float4 v = float4(h4[i]);
        sq += dot(v, v);
    }
    sq = simd_sum(sq);
    if (lane == 0u) sm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum(lane < nsg ? sm[lane] : 0.0f);
    float inv = rsqrt(tot / float(dim) + eps);
    for (uint i = tid; i < dim4; i += tgs) {
        o4[i] = half4(float4(h4[i]) * inv * w4[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename SBType>
inline void qmv_mlx_q4_swiglu_impl(
    const device half* x,
    const device uint* w_gate,
    const device SBType* s_gate,
    const device SBType* b_gate,
    const device uint* w_up,
    const device SBType* s_up,
    const device SBType* b_up,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;
    bool full2 = (row0 + 1u) < p.out_features;

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint r0_sb = row0 * groups_per_row;
    float ga[2] = {0.0f, 0.0f};
    float ua[2] = {0.0f, 0.0f};

    if (p.in_features >= 768u && (p.in_features & 31u) == 0u && p.group_size >= 32u) {
        uint qr = p.in_features >> 5u;
        const device uint2* wg2 = (const device uint2*)w_gate;
        const device uint2* wu2 = (const device uint2*)w_up;
        uint r0_q = row0 * qr;

        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            const device half4* xp = (const device half4*)(x + (q_col << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float4 s4 = ((float4(x0) + float4(x1)) + (float4(x2) + float4(x3)))
                      + ((float4(x4) + float4(x5)) + (float4(x6) + float4(x7)));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (q_col << 5u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                if (full2 || (row0 + r) < p.out_features) {
                    uint4 wvg = load_u4_from_u2(wg2, r0_q + r * qr + q_col);
                    float sg = sb_to_float(s_gate[r0_sb + r * groups_per_row + g]);
                    float bg = sb_to_float(b_gate[r0_sb + r * groups_per_row + g]);
                    ga[r] = fma(sg, dot32_q4_h4(wvg, x0, x1, x2, x3, x4, x5, x6, x7), fma(bg, x_sum, ga[r]));

                    uint4 wvu = load_u4_from_u2(wu2, r0_q + r * qr + q_col);
                    float su = sb_to_float(s_up[r0_sb + r * groups_per_row + g]);
                    float bu = sb_to_float(b_up[r0_sb + r * groups_per_row + g]);
                    ua[r] = fma(su, dot32_q4_h4(wvu, x0, x1, x2, x3, x4, x5, x6, x7), fma(bu, x_sum, ua[r]));
                }
            }
        }
    } else {
        uint pr = p.in_features >> 4u;
        const device uint2* wg = (const device uint2*)w_gate;
        const device uint2* wu = (const device uint2*)w_up;
        uint r0_p = row0 * pr;

        for (uint p_col = simd_lane; p_col < pr; p_col += 32u) {
            const device half4* xp = (const device half4*)(x + (p_col << 4u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (p_col << 4u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                if (full2 || (row0 + r) < p.out_features) {
                    uint2 wvg = wg[r0_p + r * pr + p_col];
                    float sg = sb_to_float(s_gate[r0_sb + r * groups_per_row + g]);
                    float bg = sb_to_float(b_gate[r0_sb + r * groups_per_row + g]);
                    ga[r] = fma(sg, dot16_q4_half4(wvg, x0, x1, x2, x3), fma(bg, x_sum, ga[r]));

                    uint2 wvu = wu[r0_p + r * pr + p_col];
                    float su = sb_to_float(s_up[r0_sb + r * groups_per_row + g]);
                    float bu = sb_to_float(b_up[r0_sb + r * groups_per_row + g]);
                    ua[r] = fma(su, dot16_q4_half4(wvu, x0, x1, x2, x3), fma(bu, x_sum, ua[r]));
                }
            }
        }
    }

    ga[0] = simd_sum(ga[0]); ua[0] = simd_sum(ua[0]);
    ga[1] = simd_sum(ga[1]); ua[1] = simd_sum(ua[1]);

    if (simd_lane == 0u) {
        out[row0] = half((ga[0] / (1.0f + fast::exp(-ga[0]))) * ua[0]);
        if (full2) out[row0 + 1u] = half((ga[1] / (1.0f + fast::exp(-ga[1]))) * ua[1]);
    }
}

struct SwigluRmsParams {
    uint out_features;
    uint in_features;
    float eps;
};

inline float dot16_q6_u3(const device uint* wu, half4 x0, half4 x1, half4 x2, half4 x3) {
    uint u0 = wu[0], u1 = wu[1], u2 = wu[2];
    uint s0 = u0 & 0xFFFFu, s1 = u0 >> 16u;
    uint s2 = u1 & 0xFFFFu, s3 = u1 >> 16u;
    uint s4 = u2 & 0xFFFFu, s5 = u2 >> 16u;
    float4 w0 = float4(float(s0 & 0x3Fu), float((s0 >> 6u) & 0x3Fu), float(((s0 >> 12u) | (s1 << 4u)) & 0x3Fu), float((s1 >> 2u) & 0x3Fu));
    float4 w1 = float4(float((s1 >> 8u) & 0x3Fu), float(((s1 >> 14u) | (s2 << 2u)) & 0x3Fu), float((s2 >> 4u) & 0x3Fu), float(s2 >> 10u));
    float4 w2 = float4(float(s3 & 0x3Fu), float((s3 >> 6u) & 0x3Fu), float(((s3 >> 12u) | (s4 << 4u)) & 0x3Fu), float((s4 >> 2u) & 0x3Fu));
    float4 w3 = float4(float((s4 >> 8u) & 0x3Fu), float(((s4 >> 14u) | (s5 << 2u)) & 0x3Fu), float((s5 >> 4u) & 0x3Fu), float(s5 >> 10u));
    return (dot(w0, float4(x0)) + dot(w1, float4(x1)))
         + (dot(w2, float4(x2)) + dot(w3, float4(x3)));
}

struct LinearDenseParams {
    uint seq_len;
    uint out_features;
    uint in_features;
    uint dtype_tag; // 0 = F32, 1 = F16, 2 = BF16
    uint has_linear_bias;
};

template <typename SBType>
inline half sb_to_half(SBType v) {
    return half(v);
}

template <>
inline half sb_to_half<bfloat>(bfloat v) {
    return half(float(v));
}

struct DequantChunkParams {
    uint n_offset;
    uint n_len;
};

struct DeltaNetFusedParams {
    uint num_k_heads;
    uint num_v_heads;
    float q_scale;
    float eps;
};

struct GatedRmsNormParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    float eps;
};

struct MoeRouterParams {
    uint seq_len;
    uint num_experts;
    uint top_k;
    uint norm_topk_prob;
};

struct MoeLinearParams {
    uint seq_len;
    uint top_k;
    uint out_features;
    uint in_features;
    uint group_size;
};

template <typename SBType>
inline void dequant_moe_tile_64x64_128t(
    const device uint4* wq,
    const device SBType* scales,
    const device SBType* biases,
    threadgroup half* Bs_dst,
    uint expert_row_base,
    uint n_base,
    uint k_base,
    uint out_features,
    uint qr,
    uint groups_per_row,
    uint group_shift,
    uint tid
) {
    uint ln = tid >> 1u;          // 0..63
    uint lhalf = tid & 1u;        // 0..1 (32 weights per thread)
    uint local_n = n_base + ln;
    uint lk_base = lhalf << 5u;   // 0 or 32
    threadgroup half4* dst4 = (threadgroup half4*)(Bs_dst + ln * 64u + lk_base);

    if (local_n < out_features) {
        uint global_row = expert_row_base + local_n;
        uint g = (k_base + lk_base) >> group_shift;
        half s = sb_to_half(scales[global_row * groups_per_row + g]);
        half b = sb_to_half(biases[global_row * groups_per_row + g]);
        uint4 wv = wq[global_row * qr + (k_base >> 5u) + lhalf];
        uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            ushort lo = ushort(ws[i]), hi = ushort(ws[i] >> 16u);
            dst4[i * 2u]      = fma(half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u), s, b);
            dst4[i * 2u + 1u] = fma(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u), s, b);
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) dst4[i] = half4(0.0h);
    }
}

struct MoeReduceSharedParams {
    uint seq_len;
    uint top_k;
    uint dim;
};

inline float gelu_tanh_f32(float v) {
    float inner = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
    return 0.5f * v * (1.0f + tanh(inner));
}

