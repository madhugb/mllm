#include "common.h"

// ============================================================================
// 10. Qwen 3.5 Vision Tower Kernels (LayerNorm, BF16 M5 GEMM, 2D RoPE Attn, GELU)
// ============================================================================

struct LayerNormParams {
    uint rows;
    uint dim;
    float eps;
};

kernel void layer_norm(
    const device half* x             [[buffer(0)]],
    const device float* weight       [[buffer(1)]],
    const device float* bias         [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant LayerNormParams& p      [[buffer(4)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float s_sum[8];
    threadgroup float s_sq[8];

    uint base = row * p.dim;
    float sum = 0.0f;
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = float(x[base + i]);
        sum += v;
        sq = fma(v, v, sq);
    }
    sum = simd_sum(sum);
    sq = simd_sum(sq);
    if (simd_lane == 0u) {
        s_sum[simd_id] = sum;
        s_sq[simd_id] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31u) / 32u;
    float t_sum = simd_sum((tid < num_sg) ? s_sum[tid] : 0.0f);
    float t_sq  = simd_sum((tid < num_sg) ? s_sq[tid] : 0.0f);
    if (tid == 0u) {
        float mean = t_sum / float(p.dim);
        float var = max(t_sq / float(p.dim) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sq[0] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_sum[0];
    float inv_std = s_sq[0];
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = (float(x[base + i]) - mean) * inv_std;
        out[base + i] = half(fma(v, weight[i], bias[i]));
    }
}

/// Fused `hidden += residual; out = layer_norm(hidden, weight, bias, eps)` for Vision Tower.
kernel void layer_norm_residual(
    device half* hidden              [[buffer(0)]],
    const device half* residual      [[buffer(1)]],
    const device float* weight       [[buffer(2)]],
    const device float* bias         [[buffer(3)]],
    device half* out                 [[buffer(4)]],
    constant LayerNormParams& p      [[buffer(5)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float s_sum[8];
    threadgroup float s_sq[8];

    uint base = row * p.dim;
    float sum = 0.0f;
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = float(hidden[base + i]) + float(residual[base + i]);
        hidden[base + i] = half(v);
        sum += v;
        sq = fma(v, v, sq);
    }
    sum = simd_sum(sum);
    sq = simd_sum(sq);
    if (simd_lane == 0u) {
        s_sum[simd_id] = sum;
        s_sq[simd_id] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31u) / 32u;
    float t_sum = simd_sum((tid < num_sg) ? s_sum[tid] : 0.0f);
    float t_sq  = simd_sum((tid < num_sg) ? s_sq[tid] : 0.0f);
    if (tid == 0u) {
        float mean = t_sum / float(p.dim);
        float var = max(t_sq / float(p.dim) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sq[0] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_sum[0];
    float inv_std = s_sq[0];
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = (float(hidden[base + i]) - mean) * inv_std;
        out[base + i] = half(fma(v, weight[i], bias[i]));
    }
}

#if __METAL_VERSION__ >= 400
/// Metal 4 native half x bfloat -> float GEMM + bias for Vision Tower (BM=64, BN=128, 4sg!).
kernel void gemm_f16_bf16_m4(
    const device half* x             [[buffer(0)]],
    const device bfloat* w           [[buffer(1)]],
    const device float* lin_bias     [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant LinearDenseParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    uint m_base = tgid.y * uint(BM);
    uint n_base = tgid.x * uint(BN);
    if (m_base >= p.seq_len || n_base >= p.out_features) return;

    device half* xd = const_cast<device half*>(x);
    device bfloat* wd = const_cast<device bfloat*>(w);
    int K = int(p.in_features);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    bool interior = (m_base + uint(BM) <= p.seq_len) && (n_base + uint(BN) <= p.out_features);
    using StaticTA = tensor<device half, extents<int, dynamic_extent, BM>, tensor_inline>;
    using StaticTB = tensor<device bfloat, extents<int, dynamic_extent, BN>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();

    if (interior) {
        StaticTA tA(xd + m_base * p.in_features,
                    extents<int, dynamic_extent, BM>(K), array<int, 2>{1, K});
        StaticTB tB(wd + n_base * p.in_features,
                    extents<int, dynamic_extent, BN>(K), array<int, 2>{1, K});
        op.run(tA, tB, cT);
    } else {
        int m_rem = int(min(uint(BM), p.seq_len - m_base));
        int n_rem = int(min(uint(BN), p.out_features - n_base));
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            xd + m_base * p.in_features, dextents<int, 2>(K, m_rem), array<int, 2>{1, K});
        auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            wd + n_base * p.in_features, dextents<int, 2>(K, n_rem), array<int, 2>{1, K});
        op.run(tA, tB, cT);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = n_base + uint(idx[0]);
            uint gm = m_base + uint(idx[1]);
            if (gm < p.seq_len && gn < p.out_features) {
                float val = cT[i] + (p.has_linear_bias ? lin_bias[gn] : 0.0f);
                out[gm * p.out_features + gn] = half(val);
            }
        }
    }
}
#endif

struct VisionAttnParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    float scale;
};

/// Applies 2D Vision RoPE in-place to Q and K inside fused QKV [seq_len, 3, num_heads, head_dim].
/// Grid: (head_dim/2, num_heads, seq_len).
kernel void vision_qkv_rope_inplace(
    device half* qkv                 [[buffer(0)]],
    const device float* cos_tbl      [[buffer(1)]],
    const device float* sin_tbl      [[buffer(2)]],
    constant VisionAttnParams& p     [[buffer(3)]],
    uint3 gid                        [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim / 2u;
    uint i = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (i >= half_d || h >= p.num_heads || t >= p.seq_len) return;

    float c = cos_tbl[t * half_d + i];
    float s = sin_tbl[t * half_d + i];
    uint dim = p.num_heads * p.head_dim;

    for (uint qk = 0u; qk < 2u; ++qk) {
        uint base = t * (3u * dim) + qk * dim + h * p.head_dim;
        float x0 = float(qkv[base + i]);
        float x1 = float(qkv[base + i + half_d]);
        qkv[base + i]          = half(x0 * c - x1 * s);
        qkv[base + i + half_d] = half(x1 * c + x0 * s);
    }
}

/// Bidirectional multi-head self-attention for Vision Tower over fused QKV [S, 3, H, D].
/// Grid: (num_heads, seq_len, 1), TG: (32, 1, 1) -> 1 simdgroup per (head, query_pos).
kernel void vision_sdpa_bidirectional(
    const device half* qkv           [[buffer(0)]],
    device half* out                 [[buffer(1)]],
    constant VisionAttnParams& p     [[buffer(2)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint tq = tgid.y;
    if (h >= p.num_heads || tq >= p.seq_len) return;

    uint dim = p.num_heads * p.head_dim;
    uint stride = 3u * dim;
    const device half* q_ptr = qkv + tq * stride + h * p.head_dim;

    // head_dim = 72 -> 3 elements per lane (32 * 3 = 96 >= 72)
    float q_reg[4];
    float o_reg[4];
    uint n_iters = (p.head_dim + 31u) / 32u;
    for (uint i = 0u; i < n_iters; ++i) {
        uint d = lane + i * 32u;
        q_reg[i] = (d < p.head_dim) ? float(q_ptr[d]) : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint tk = 0u; tk < p.seq_len; ++tk) {
        const device half* k_ptr = qkv + tk * stride + dim + h * p.head_dim;
        const device half* v_ptr = qkv + tk * stride + 2u * dim + h * p.head_dim;

        float dot_v = 0.0f;
        for (uint i = 0u; i < n_iters; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) {
                dot_v = fma(q_reg[i], float(k_ptr[d]), dot_v);
            }
        }
        float score = simd_sum(dot_v) * p.scale;

        float m_new = max(m_i, score);
        float alpha = fast::exp(m_i - m_new);
        float beta  = fast::exp(score - m_new);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;

        for (uint i = 0u; i < n_iters; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) {
                o_reg[i] = fma(o_reg[i], alpha, beta * float(v_ptr[d]));
            }
        }
    }

    float inv_l = 1.0f / l_i;
    device half* o_ptr = out + tq * dim + h * p.head_dim;
    for (uint i = 0u; i < n_iters; ++i) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) {
            o_ptr[d] = half(o_reg[i] * inv_l);
        }
    }
}

#if __METAL_VERSION__ >= 400
/// Metal 4 Zero-Staging Bidirectional FlashAttention-2 for Vision Tower (head_dim <= 80, e.g. 72).
/// Grid: (num_heads, seq_len.div_ceil(32), 1), TG: (128, 1, 1) -> 4 simdgroups, only 6.4 KB SRAM!
kernel void vision_flash_attn_m4(
    const device half* qkv           [[buffer(0)]],
    device half* out                 [[buffer(1)]],
    constant VisionAttnParams& p     [[buffer(2)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]]
) {
    constexpr int BQ = 32;
    constexpr int BKV = 32;
    constexpr int D_PAD = 80;

    uint h = tgid.x;
    uint q_base = tgid.y * uint(BQ);
    if (h >= p.num_heads || q_base >= p.seq_len) return;

    threadgroup float Ss[BQ * BKV];
    threadgroup half Ps[BQ * BKV];
    threadgroup float row_m[BQ];
    threadgroup float row_l[BQ];
    threadgroup float row_alpha[BQ];

    if (tid < uint(BQ)) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
        row_alpha[tid] = 0.0f;
    }

    uint dim = p.num_heads * p.head_dim;
    int qkv_stride = int(3u * dim);
    int D = int(p.head_dim);
    int q_rem = int(min(uint(BQ), p.seq_len - q_base));

    device half* qd = const_cast<device half*>(qkv + q_base * uint(qkv_stride) + h * p.head_dim);
    device half* k_head = const_cast<device half*>(qkv + dim + h * p.head_dim);
    device half* v_head = const_cast<device half*>(qkv + 2u * dim + h * p.head_dim);

    constexpr auto qk_desc = matmul2d_descriptor(
        BQ, BKV, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;

    constexpr auto pv_desc = matmul2d_descriptor(
        BQ, D_PAD, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    using DynT = tensor<device half, dextents<int, 2>, tensor_inline>;
    using Static72T = tensor<device half, extents<int, 72, 32>, tensor_inline>;
    auto tP = tensor<threadgroup half, extents<int, BKV, BQ>, tensor_inline>(
        Ps, extents<int, BKV, BQ>());
    auto sT = qk_op.template get_destination_cooperative_tensor<DynT, DynT, float>();
    auto oT = pv_op.template get_destination_cooperative_tensor<decltype(tP), DynT, float>();

    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool static72_q = (p.head_dim == 72u) && (q_base + uint(BQ) <= p.seq_len);
    DynT tQ_dyn(qd, dextents<int, 2>(D, q_rem), array<int, 2>{1, qkv_stride});
    Static72T tQ_72(qd, extents<int, 72, 32>(), array<int, 2>{1, qkv_stride});

    for (uint kv_base = 0u; kv_base < p.seq_len; kv_base += uint(BKV)) {
        int kv_rem = int(min(uint(BKV), p.seq_len - kv_base));
        bool full_kv = (kv_base + uint(BKV) <= p.seq_len);

        if (static72_q && full_kv) {
            Static72T tK_72(k_head + kv_base * uint(qkv_stride),
                            extents<int, 72, 32>(), array<int, 2>{1, qkv_stride});
            qk_op.run(tQ_72, tK_72, sT);
        } else {
            DynT tK(k_head + kv_base * uint(qkv_stride),
                    dextents<int, 2>(D, kv_rem), array<int, 2>{1, qkv_stride});
            qk_op.run(tQ_dyn, tK, sT);
        }

        #pragma unroll
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto idx = sT.get_multidimensional_index(i);
                Ss[uint(idx[1]) * uint(BKV) + uint(idx[0])] = sT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg_id; r < uint(BQ); r += 4u) {
            float s = (full_kv || (kv_base + lane < p.seq_len))
                ? Ss[r * uint(BKV) + lane] * p.scale
                : -INFINITY;
            float rmax = simd_max(s);
            float m_old = row_m[r];
            float m_new = max(m_old, rmax);
            float alpha = (m_new > -INFINITY && m_old > -INFINITY) ? fast::exp(m_old - m_new) : 0.0f;
            float pv = (s > -INFINITY) ? fast::exp(s - m_new) : 0.0f;
            float rsum = simd_sum(pv);

            Ps[r * uint(BKV) + lane] = half(pv);
            if (lane == 0u) {
                row_m[r] = m_new;
                row_l[r] = fma(row_l[r], alpha, rsum);
                row_alpha[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
            if (oT.is_valid_element(i)) {
                auto idx = oT.get_multidimensional_index(i);
                oT[i] *= row_alpha[uint(idx[1])];
            }
        }
        DynT tV(v_head + kv_base * uint(qkv_stride),
                dextents<int, 2>(D, kv_rem), array<int, 2>{1, qkv_stride});
        pv_op.run(tP, tV, oT);
    }

    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            uint d = uint(idx[0]);
            uint r = uint(idx[1]);
            uint gt = q_base + r;
            if (gt < p.seq_len && d < p.head_dim) {
                out[gt * dim + h * p.head_dim + d] = half(oT[i] / row_l[r]);
            }
        }
    }
}
#endif

/// GELU(approx="tanh") in-place (ViT MLP). Clamps tanh argument to avoid fast-math inf/inf NaN!
kernel void gelu_tanh_inplace(
    device half* x                   [[buffer(0)]],
    constant uint& count             [[buffer(1)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid < count) {
        float v = float(x[gid]);
        float inner = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
        x[gid] = half(0.5f * v * (1.0f + tanh(inner)));
    }
}

/// Exact GELU in-place (Vision PatchMerger, Abramowitz & Stegun 7.1.26 erf accurate to 1.5e-7).
kernel void gelu_exact_inplace(
    device half* x                   [[buffer(0)]],
    constant uint& count             [[buffer(1)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid < count) {
        float v = float(x[gid]);
        float ax = abs(v) * 0.7071067811865475f;
        float t = 1.0f / (1.0f + 0.3275911f * ax);
        float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
        float erf_v = (v >= 0.0f) ? (1.0f - poly * exp(-ax * ax)) : -(1.0f - poly * exp(-ax * ax));
        x[gid] = half(0.5f * v * (1.0f + erf_v));
    }
}

struct SpliceVisionParams {
    uint num_vis_tokens;
    uint hidden_size;
};

/// Copies `vis_embeds[i, :]` into `hidden[dst_positions[i], :]`.
kernel void splice_vision_embeds(
    device half* hidden              [[buffer(0)]],
    const device half* vis_embeds    [[buffer(1)]],
    const device uint* dst_positions [[buffer(2)]],
    constant SpliceVisionParams& p   [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint idx = gid.y;
    if (d >= p.hidden_size || idx >= p.num_vis_tokens) return;
    uint dst_pos = dst_positions[idx];
    hidden[dst_pos * p.hidden_size + d] = vis_embeds[idx * p.hidden_size + d];
}

// ============================================================================
// 11. Gemma 4 Kernels (GeGLU, Softcap, Proportional RoPE, Sliding/D=512 SDPA,
//     Gemma 4 Sparse MoE, and Gemma 4 Vision Tower)
// ============================================================================


kernel void scale_f16_inplace(
    device half* x                   [[buffer(0)]],
    constant uint& count             [[buffer(1)]],
    constant float& scale            [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid < count) {
        x[gid] = half(float(x[gid]) * scale);
    }
}

kernel void geglu_f16_inplace(
    device half* gate                [[buffer(0)]],
    const device half* up            [[buffer(1)]],
    constant uint& count             [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid < count) {
        gate[gid] = half(gelu_tanh_f32(float(gate[gid])) * float(up[gid]));
    }
}

kernel void logit_softcap_f32_inplace(
    device float* logits             [[buffer(0)]],
    constant uint& count             [[buffer(1)]],
    constant float& cap              [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid < count) {
        float v = clamp(logits[gid] / cap, -15.0f, 15.0f);
        logits[gid] = cap * tanh(v);
    }
}

/// RMSNorm without learned scale: out[r, d] = x[r, d] * rsqrt(mean(x[r]^2) + eps).
/// Grid: (rows, 1, 1), TG: (256, 1, 1).
kernel void rms_norm_no_scale_f16(
    const device half* x             [[buffer(0)]],
    device half* out                 [[buffer(1)]],
    constant RmsNormParams& p        [[buffer(2)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint nsg                         [[simdgroups_per_threadgroup]]
) {
    if (row >= p.rows) return;
    const device half* xr = x + row * p.dim;
    device half* orow = out + row * p.dim;

    float sq = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float v = float(xr[d]);
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sg_sq[8];
    if (lane == 0u) sg_sq[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg_id == 0u) {
        total = (lane < nsg) ? sg_sq[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) sg_sq[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sq[0];
    for (uint d = tid; d < p.dim; d += 256u) {
        orow[d] = half(float(xr[d]) * inv_rms);
    }
}

struct Gemma4PostNormParams {
    uint rows;
    uint dim;
    float eps;
    float layer_scalar;
};

/// Fused: residual[r, d] = (residual[r, d] + rms_norm(x[r], w, eps)[d]) * layer_scalar.
/// Grid: (rows, 1, 1), TG: (256, 1, 1).
kernel void gemma4_post_norm_add_scale_f16(
    const device half* x             [[buffer(0)]],
    const device float* w            [[buffer(1)]],
    device half* residual            [[buffer(2)]],
    constant Gemma4PostNormParams& p [[buffer(3)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint nsg                         [[simdgroups_per_threadgroup]]
) {
    if (row >= p.rows) return;
    const device half* xr = x + row * p.dim;
    device half* rr = residual + row * p.dim;

    float sq = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float v = float(xr[d]);
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sg_sq[8];
    if (lane == 0u) sg_sq[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float total = (lane < nsg) ? sg_sq[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) sg_sq[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sq[0];
    float sc = p.layer_scalar;
    for (uint d = tid; d < p.dim; d += 256u) {
        float normed = float(xr[d]) * inv_rms * w[d];
        rr[d] = half((float(rr[d]) + normed) * sc);
    }
}

/// Fused Gemma 4 MoE post-FFN combine (6 ops in 1 kernel!):
///   s = rms_norm(h1, w1) + rms_norm(h2, w2)
///   residual = (residual + rms_norm(s, w_post)) * layer_scalar
/// Grid: (rows, 1, 1), TG: (256, 1, 1).
kernel void gemma4_moe_post_combine_f16(
    const device half* h1            [[buffer(0)]],
    const device half* h2            [[buffer(1)]],
    const device float* w1           [[buffer(2)]],
    const device float* w2           [[buffer(3)]],
    const device float* w_post       [[buffer(4)]],
    device half* residual            [[buffer(5)]],
    constant Gemma4PostNormParams& p [[buffer(6)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint nsg                         [[simdgroups_per_threadgroup]]
) {
    if (row >= p.rows) return;
    const device half* p1 = h1 + row * p.dim;
    const device half* p2 = h2 + row * p.dim;
    device half* rr = residual + row * p.dim;

    float sq1 = 0.0f, sq2 = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float v1 = float(p1[d]);
        float v2 = float(p2[d]);
        sq1 = fma(v1, v1, sq1);
        sq2 = fma(v2, v2, sq2);
    }
    sq1 = simd_sum(sq1);
    sq2 = simd_sum(sq2);
    threadgroup float sg_s1[8];
    threadgroup float sg_s2[8];
    if (lane == 0u) {
        sg_s1[sg_id] = sq1;
        sg_s2[sg_id] = sq2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float t1 = simd_sum((lane < nsg) ? sg_s1[lane] : 0.0f);
        float t2 = simd_sum((lane < nsg) ? sg_s2[lane] : 0.0f);
        if (lane == 0u) {
            sg_s1[0] = rsqrt(t1 / float(p.dim) + p.eps);
            sg_s2[0] = rsqrt(t2 / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = sg_s1[0];
    float inv2 = sg_s2[0];

    // Second pass: sum normed h1 + normed h2 into registers (up to 32 elems/thread -> dim <= 8192)
    float s_reg[32];
    float sq_s = 0.0f;
    uint idx = 0u;
    for (uint d = tid; d < p.dim; d += 256u) {
        float sv = float(p1[d]) * inv1 * w1[d] + float(p2[d]) * inv2 * w2[d];
        s_reg[idx++] = sv;
        sq_s = fma(sv, sv, sq_s);
    }
    sq_s = simd_sum(sq_s);
    if (lane == 0u) sg_s1[sg_id] = sq_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float ts = simd_sum((lane < nsg) ? sg_s1[lane] : 0.0f);
        if (lane == 0u) sg_s1[0] = rsqrt(ts / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_s = sg_s1[0];
    float sc = p.layer_scalar;

    idx = 0u;
    for (uint d = tid; d < p.dim; d += 256u) {
        float normed = s_reg[idx++] * inv_s * w_post[d];
        rr[d] = half((float(rr[d]) + normed) * sc);
    }
}

struct Gemma4QkvNormRopeParams {
    uint seq_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint max_seq_len;
    uint has_kv;       // 0 if KV-shared layer (only norm+RoPE Q)
    uint k_eq_v;       // 1 if V is read from raw K before k_norm (full attention on 26B/31B)
    float eps;
};

/// Fused Gemma 4 Q-norm + Proportional/Standard RoPE + K-norm + RoPE + K/V cache write + V-norm(no scale).
/// `inv_freq` has length `head_dim / 2`; entries with `inv_freq == 0.0` preserve unrotated dims!
/// Grid: (n_heads + (has_kv ? n_kv_heads : 0), seq_len, 1), TG: (256, 1, 1).
kernel void gemma4_qkv_norm_rope_kv_write(
    device half* q                   [[buffer(0)]],
    const device half* k_in          [[buffer(1)]],
    const device half* v_in          [[buffer(2)]],
    const device float* q_norm_w     [[buffer(3)]],
    const device float* k_norm_w     [[buffer(4)]],
    const device float* inv_freq     [[buffer(5)]],
    device half* k_cache             [[buffer(6)]],
    device half* v_cache             [[buffer(7)]],
    constant Gemma4QkvNormRopeParams& p [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint nsg                         [[simdgroups_per_threadgroup]]
) {
    uint t = tgid.y;
    if (t >= p.seq_len) return;
    uint pos = p.start_pos + t;
    uint D = p.head_dim;
    uint half_d = D >> 1u;

    threadgroup float sg_sq[8];
    threadgroup float buf_a[512];

    if (tgid.x < p.n_heads) {
        // Q head: RMSNorm(q_norm_w) -> split-half RoPE -> write back in-place
        uint h = tgid.x;
        device half* qp = q + (t * p.n_heads + h) * D;
        float sq = 0.0f;
        for (uint d = tid; d < D; d += 256u) {
            float v = float(qp[d]);
            buf_a[d] = v;
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) sg_sq[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float tot = simd_sum((lane < nsg) ? sg_sq[lane] : 0.0f);
            if (lane == 0u) sg_sq[0] = rsqrt(tot / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = sg_sq[0];
        for (uint d = tid; d < D; d += 256u) {
            buf_a[d] = buf_a[d] * inv_rms * q_norm_w[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < half_d; i += 256u) {
            float freq = inv_freq[i];
            float x0 = buf_a[i];
            float x1 = buf_a[i + half_d];
            if (freq == 0.0f) {
                qp[i]          = half(x0);
                qp[i + half_d] = half(x1);
            } else {
                float angle = float(pos) * freq;
                float s, c;
                s = sincos(angle, c);
                qp[i]          = half(fma(x0, c, -x1 * s));
                qp[i + half_d] = half(fma(x1, c,  x0 * s));
            }
        }
        return;
    }

    if (p.has_kv == 0u) return;
    uint kh = tgid.x - p.n_heads;
    if (kh >= p.n_kv_heads) return;

    const device half* kp = k_in + (t * p.n_kv_heads + kh) * D;
    const device half* vp = (p.k_eq_v != 0u) ? kp : (v_in + (t * p.n_kv_heads + kh) * D);
    uint kv_dst = (kh * p.max_seq_len + pos) * D;
    device half* kc = k_cache + kv_dst;
    device half* vc = v_cache + kv_dst;

    // 1. V: RMSNormNoScale -> v_cache
    float sq_v = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float v = float(vp[d]);
        buf_a[d] = v;
        sq_v = fma(v, v, sq_v);
    }
    sq_v = simd_sum(sq_v);
    if (lane == 0u) sg_sq[sg_id] = sq_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum((lane < nsg) ? sg_sq[lane] : 0.0f);
        if (lane == 0u) sg_sq[0] = rsqrt(tot / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_v = sg_sq[0];
    for (uint d = tid; d < D; d += 256u) {
        vc[d] = half(buf_a[d] * inv_v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. K: RMSNorm(k_norm_w) -> Proportional/Standard RoPE -> k_cache
    float inv_k = inv_v;
    if (p.k_eq_v == 0u) {
        float sq_k = 0.0f;
        for (uint d = tid; d < D; d += 256u) {
            float v = float(kp[d]);
            buf_a[d] = v;
            sq_k = fma(v, v, sq_k);
        }
        sq_k = simd_sum(sq_k);
        if (lane == 0u) sg_sq[sg_id] = sq_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float tot = simd_sum((lane < nsg) ? sg_sq[lane] : 0.0f);
            if (lane == 0u) sg_sq[0] = rsqrt(tot / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_k = sg_sq[0];
    }
    for (uint d = tid; d < D; d += 256u) {
        buf_a[d] = buf_a[d] * inv_k * k_norm_w[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < half_d; i += 256u) {
        float freq = inv_freq[i];
        float x0 = buf_a[i];
        float x1 = buf_a[i + half_d];
        if (freq == 0.0f) {
            kc[i]          = half(x0);
            kc[i + half_d] = half(x1);
        } else {
            float angle = float(pos) * freq;
            float s, c;
            s = sincos(angle, c);
            kc[i]          = half(fma(x0, c, -x1 * s));
            kc[i + half_d] = half(fma(x1, c,  x0 * s));
        }
    }
}

struct Gemma4SdpaParams {
    uint seq_len;
    uint start_pos;
    uint max_seq_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
    uint num_splits;
    uint sliding_window;   // 0 = full causal; >0 = sliding window size (e.g. 1024)
    uint has_vis_mask;     // 1 if vis_block_ids buffer provides bidirectional vision spans
};

#if __METAL_VERSION__ >= 400
/// Metal 4 FlashAttention-2 Prefill for Gemma 4 (supports D=256/512, sliding_window, and
/// bidirectional vision block overlay).
template <int BQ, int D>
inline void gemma4_flash_attn_prefill_m4_impl(
    const device half* q,
    const device half* k_cache,
    const device half* v_cache,
    const device int* vis_block_ids,
    device half* out,
    constant Gemma4SdpaParams& p,
    threadgroup float* Ss,
    threadgroup half* Ps,
    threadgroup float* row_m,
    threadgroup float* row_l,
    threadgroup float* row_alpha,
    uint2 tgid,
    uint tid,
    uint lane,
    uint sg_id
) {
    constexpr int BKV = 32;

    uint h = tgid.x;
    uint q_block = tgid.y;
    uint q_base = q_block * uint(BQ);
    if (h >= p.n_heads || q_base >= p.seq_len) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint kv_head_base = kv_h * p.max_seq_len * uint(D);
    uint total_kv = p.start_pos + p.seq_len;
    uint q_block_end_pos = min(p.start_pos + q_base + uint(BQ), total_kv);

    // If bidirectional vision overlay is active, a vision token may attend past q_block_end_pos
    // within the same contiguous image block.
    uint max_attend = q_block_end_pos;
    if (p.has_vis_mask != 0u) {
        max_attend = total_kv;
    }

    uint min_k_start = 0u;
    if (p.sliding_window > 0u && p.has_vis_mask == 0u) {
        uint first_q_pos = p.start_pos + q_base;
        if (first_q_pos + 1u > p.sliding_window) {
            min_k_start = ((first_q_pos + 1u - p.sliding_window) / uint(BKV)) * uint(BKV);
        }
    }

    if (tid < uint(BQ)) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
    }

    device half* qd = const_cast<device half*>(q) + (q_base * p.n_heads + h) * uint(D);
    device half* kd = const_cast<device half*>(k_cache) + kv_head_base;
    device half* vd = const_cast<device half*>(v_cache) + kv_head_base;
    int q_stride = int(p.n_heads * uint(D));
    int q_rem = int(min(uint(BQ), p.seq_len - q_base));
    bool full_q = (q_base + uint(BQ) <= p.seq_len);

    constexpr auto qk_desc = matmul2d_descriptor(
        BQ, BKV, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;

    constexpr auto pv_desc = matmul2d_descriptor(
        BQ, D, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    using StaticTQ  = tensor<device half, extents<int, D, BQ>, tensor_inline>;
    using StaticTKV = tensor<device half, extents<int, D, BKV>, tensor_inline>;
    auto tP = tensor<threadgroup half, extents<int, BKV, BQ>, tensor_inline>(Ps, extents<int, BKV, BQ>());

    auto sT = qk_op.template get_destination_cooperative_tensor<StaticTQ, StaticTKV, float>();
    auto oT = pv_op.template get_destination_cooperative_tensor<decltype(tP), StaticTKV, float>();

    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kv_base = min_k_start; kv_base < max_attend; kv_base += uint(BKV)) {
        bool full_kv = (kv_base + uint(BKV) <= max_attend);
        int kv_rem = int(min(uint(BKV), max_attend - kv_base));

        if (full_q && full_kv) {
            StaticTQ  tQ(qd, extents<int, D, BQ>(), array<int, 2>{1, q_stride});
            StaticTKV tK(kd + kv_base * uint(D), extents<int, D, BKV>(), array<int, 2>{1, D});
            qk_op.run(tQ, tK, sT);
        } else {
            auto tQ = tensor<device half, dextents<int, 2>, tensor_inline>(
                qd, dextents<int, 2>(D, q_rem), array<int, 2>{1, q_stride});
            auto tK = tensor<device half, dextents<int, 2>, tensor_inline>(
                kd + kv_base * uint(D), dextents<int, 2>(D, kv_rem), array<int, 2>{1, D});
            qk_op.run(tQ, tK, sT);
        }

        #pragma unroll
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto idx = sT.get_multidimensional_index(i);
                Ss[uint(idx[1]) * uint(BKV) + uint(idx[0])] = sT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool fully_open = (p.has_vis_mask == 0u) && full_q && full_kv
            && (kv_base + uint(BKV) - 1u <= p.start_pos + q_base)
            && (p.sliding_window == 0u || (p.start_pos + q_base + uint(BQ) - 1u < kv_base + p.sliding_window));

        for (uint r = sg_id; r < uint(BQ); r += 4u) {
            float s;
            if (fully_open) {
                s = Ss[r * uint(BKV) + lane] * p.scale;
            } else {
                uint q_pos = p.start_pos + q_base + r;
                uint k_pos = kv_base + lane;
                bool valid_q = (q_base + r) < p.seq_len;
                bool valid_k = k_pos < max_attend;
                bool allowed = false;
                if (valid_q && valid_k) {
                    bool causal_ok = (k_pos <= q_pos);
                    if (causal_ok && p.sliding_window > 0u) {
                        causal_ok = (q_pos - k_pos < p.sliding_window);
                    }
                    allowed = causal_ok;
                    if (!allowed && p.has_vis_mask != 0u && q_pos < total_kv && k_pos < total_kv) {
                        int qb = vis_block_ids[q_pos];
                        int kb = vis_block_ids[k_pos];
                        allowed = (qb >= 0 && qb == kb);
                    }
                }
                s = allowed ? (Ss[r * uint(BKV) + lane] * p.scale) : -INFINITY;
            }

            float rmax = simd_max(s);
            float m_old = row_m[r];
            float m_new = max(m_old, rmax);
            float alpha = (m_new > -INFINITY && m_old > -INFINITY) ? fast::exp(m_old - m_new) : 0.0f;
            float pv = (s > -INFINITY) ? fast::exp(s - m_new) : 0.0f;
            float rsum = simd_sum(pv);

            Ps[r * uint(BKV) + lane] = half(pv);
            if (lane == 0u) {
                row_m[r] = m_new;
                row_l[r] = fma(row_l[r], alpha, rsum);
                row_alpha[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
            if (oT.is_valid_element(i)) {
                auto idx = oT.get_multidimensional_index(i);
                oT[i] *= row_alpha[uint(idx[1])];
            }
        }
        if (full_kv) {
            StaticTKV tV(vd + kv_base * uint(D), extents<int, D, BKV>(), array<int, 2>{1, D});
            pv_op.run(tP, tV, oT);
        } else {
            auto tV = tensor<device half, dextents<int, 2>, tensor_inline>(
                vd + kv_base * uint(D), dextents<int, 2>(D, kv_rem), array<int, 2>{1, D});
            pv_op.run(tP, tV, oT);
        }
    }

    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            uint d = uint(idx[0]);
            uint r = uint(idx[1]);
            uint gt = q_base + r;
            if (gt < p.seq_len && d < uint(D)) {
                out[(gt * p.n_heads + h) * uint(D) + d] = half(oT[i] / row_l[r]);
            }
        }
    }
}

kernel void gemma4_flash_attn_prefill_m4_d256(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    const device int* vis_block_ids  [[buffer(3)]],
    device half* out                 [[buffer(4)]],
    constant Gemma4SdpaParams& p     [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ss[32 * 32];
    threadgroup half Ps[32 * 32];
    threadgroup float row_m[32];
    threadgroup float row_l[32];
    threadgroup float row_alpha[32];
    gemma4_flash_attn_prefill_m4_impl<32, 256>(
        q, k_cache, v_cache, vis_block_ids, out, p, Ss, Ps, row_m, row_l, row_alpha, tgid, tid, lane, sg_id);
}

kernel void gemma4_flash_attn_prefill_m4_d512(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    const device int* vis_block_ids  [[buffer(3)]],
    device half* out                 [[buffer(4)]],
    constant Gemma4SdpaParams& p     [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ss[16 * 32];
    threadgroup half Ps[16 * 32];
    threadgroup float row_m[16];
    threadgroup float row_l[16];
    threadgroup float row_alpha[16];
    gemma4_flash_attn_prefill_m4_impl<16, 512>(
        q, k_cache, v_cache, vis_block_ids, out, p, Ss, Ps, row_m, row_l, row_alpha, tgid, tid, lane, sg_id);
}
#endif

/// Gemma 4 GQA Split-KV FlashDecoding (supports D=256 AND D=512 + sliding_window!).
/// Grid: (n_kv_heads, num_splits, 1), TG: (gqa * 32, 1, 1).
kernel void gemma4_sdpa_decode_splitkv(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    device float* partial_m          [[buffer(3)]],
    device float* partial_l          [[buffer(4)]],
    device float* partial_o          [[buffer(5)]],
    constant Gemma4SdpaParams& p     [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]]
) {
    uint kv_h = tgid.x;
    uint split = tgid.y;
    uint gqa = p.n_heads / p.n_kv_heads;
    if (kv_h >= p.n_kv_heads || split >= p.num_splits || sg_id >= gqa) return;

    uint h = kv_h * gqa + sg_id;
    uint attend_end = p.start_pos + 1u;
    uint attend_begin = (p.sliding_window > 0u && attend_end > p.sliding_window)
        ? (attend_end - p.sliding_window)
        : 0u;
    uint span = attend_end - attend_begin;
    uint chunk = (span + p.num_splits - 1u) / p.num_splits;
    uint pos_start = attend_begin + split * chunk;
    uint pos_end = min(pos_start + chunk, attend_end);

    uint out_idx = h * p.num_splits + split;
    if (pos_start >= pos_end) {
        if (lane == 0u) {
            partial_m[out_idx] = -INFINITY;
            partial_l[out_idx] = 0.0f;
        }
        return;
    }

    uint d4 = p.head_dim >> 2u; // 64 (D=256) or 128 (D=512)
    float scale_log2 = p.scale * 1.4426950408889634f;

    const device half4* q4 = (const device half4*)(q + h * p.head_dim);
    uint kv_head_base = kv_h * p.max_seq_len * p.head_dim;
    const device half4* kc4 = (const device half4*)(k_cache + kv_head_base);
    const device half4* vc4 = (const device half4*)(v_cache + kv_head_base);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    device float4* po4 = (device float4*)(partial_o + out_idx * p.head_dim);

    if (d4 == 64u) {
        // Fast 4x-unrolled D=256 path (25 of 30 layers in Gemma 4 26B!)
        float4 qr0 = float4(q4[lane]) * scale_log2;
        float4 qr1 = float4(q4[lane + 32u]) * scale_log2;
        float4 or0 = float4(0.0f);
        float4 or1 = float4(0.0f);

        uint pos = pos_start;
        for (; pos + 3u < pos_end; pos += 4u) {
            uint o0 = pos * 64u;
            uint o1 = o0 + 64u;
            uint o2 = o0 + 128u;
            uint o3 = o0 + 192u;
            float s0 = simd_sum(dot(qr0, float4(kc4[o0 + lane])) + dot(qr1, float4(kc4[o0 + lane + 32u])));
            float s1 = simd_sum(dot(qr0, float4(kc4[o1 + lane])) + dot(qr1, float4(kc4[o1 + lane + 32u])));
            float s2 = simd_sum(dot(qr0, float4(kc4[o2 + lane])) + dot(qr1, float4(kc4[o2 + lane + 32u])));
            float s3 = simd_sum(dot(qr0, float4(kc4[o3 + lane])) + dot(qr1, float4(kc4[o3 + lane + 32u])));

            float m_new = max(m_i, max(max(s0, s1), max(s2, s3)));
            float alpha = (m_i > -INFINITY) ? fast::exp2(m_i - m_new) : 0.0f;
            float b0 = fast::exp2(s0 - m_new);
            float b1 = fast::exp2(s1 - m_new);
            float b2 = fast::exp2(s2 - m_new);
            float b3 = fast::exp2(s3 - m_new);
            l_i = fma(l_i, alpha, (b0 + b1) + (b2 + b3));
            m_i = m_new;

            float4 va0 = fma(float4(b0), float4(vc4[o0 + lane]), float4(b1) * float4(vc4[o1 + lane]));
            va0 = fma(float4(b2), float4(vc4[o2 + lane]), va0);
            va0 = fma(float4(b3), float4(vc4[o3 + lane]), va0);
            or0 = fma(or0, float4(alpha), va0);

            float4 va1 = fma(float4(b0), float4(vc4[o0 + lane + 32u]), float4(b1) * float4(vc4[o1 + lane + 32u]));
            va1 = fma(float4(b2), float4(vc4[o2 + lane + 32u]), va1);
            va1 = fma(float4(b3), float4(vc4[o3 + lane + 32u]), va1);
            or1 = fma(or1, float4(alpha), va1);
        }
        for (; pos < pos_end; ++pos) {
            uint o0 = pos * 64u;
            float s = simd_sum(dot(qr0, float4(kc4[o0 + lane])) + dot(qr1, float4(kc4[o0 + lane + 32u])));
            float m_new = max(m_i, s);
            float alpha = (m_i > -INFINITY) ? fast::exp2(m_i - m_new) : 0.0f;
            float b = fast::exp2(s - m_new);
            l_i = fma(l_i, alpha, b);
            m_i = m_new;
            or0 = fma(or0, float4(alpha), float4(b) * float4(vc4[o0 + lane]));
            or1 = fma(or1, float4(alpha), float4(b) * float4(vc4[o0 + lane + 32u]));
        }
        if (lane == 0u) {
            partial_m[out_idx] = m_i;
            partial_l[out_idx] = l_i;
        }
        po4[lane] = or0;
        po4[lane + 32u] = or1;
    } else {
        // Fast 2x-unrolled D=512 path (full attention layers!)
        float4 qr0 = float4(q4[lane]) * scale_log2;
        float4 qr1 = float4(q4[lane + 32u]) * scale_log2;
        float4 qr2 = float4(q4[lane + 64u]) * scale_log2;
        float4 qr3 = float4(q4[lane + 96u]) * scale_log2;
        float4 or0 = float4(0.0f), or1 = float4(0.0f), or2 = float4(0.0f), or3 = float4(0.0f);

        uint pos = pos_start;
        for (; pos + 1u < pos_end; pos += 2u) {
            uint o0 = pos * 128u;
            uint o1 = o0 + 128u;
            float s0 = simd_sum(
                (dot(qr0, float4(kc4[o0 + lane])) + dot(qr1, float4(kc4[o0 + lane + 32u]))) +
                (dot(qr2, float4(kc4[o0 + lane + 64u])) + dot(qr3, float4(kc4[o0 + lane + 96u]))));
            float s1 = simd_sum(
                (dot(qr0, float4(kc4[o1 + lane])) + dot(qr1, float4(kc4[o1 + lane + 32u]))) +
                (dot(qr2, float4(kc4[o1 + lane + 64u])) + dot(qr3, float4(kc4[o1 + lane + 96u]))));

            float m_new = max(m_i, max(s0, s1));
            float alpha = (m_i > -INFINITY) ? fast::exp2(m_i - m_new) : 0.0f;
            float b0 = fast::exp2(s0 - m_new);
            float b1 = fast::exp2(s1 - m_new);
            l_i = fma(l_i, alpha, b0 + b1);
            m_i = m_new;

            or0 = fma(or0, float4(alpha), fma(float4(b0), float4(vc4[o0 + lane]), float4(b1) * float4(vc4[o1 + lane])));
            or1 = fma(or1, float4(alpha), fma(float4(b0), float4(vc4[o0 + lane + 32u]), float4(b1) * float4(vc4[o1 + lane + 32u])));
            or2 = fma(or2, float4(alpha), fma(float4(b0), float4(vc4[o0 + lane + 64u]), float4(b1) * float4(vc4[o1 + lane + 64u])));
            or3 = fma(or3, float4(alpha), fma(float4(b0), float4(vc4[o0 + lane + 96u]), float4(b1) * float4(vc4[o1 + lane + 96u])));
        }
        for (; pos < pos_end; ++pos) {
            uint o0 = pos * 128u;
            float s = simd_sum(
                (dot(qr0, float4(kc4[o0 + lane])) + dot(qr1, float4(kc4[o0 + lane + 32u]))) +
                (dot(qr2, float4(kc4[o0 + lane + 64u])) + dot(qr3, float4(kc4[o0 + lane + 96u]))));
            float m_new = max(m_i, s);
            float alpha = (m_i > -INFINITY) ? fast::exp2(m_i - m_new) : 0.0f;
            float b = fast::exp2(s - m_new);
            l_i = fma(l_i, alpha, b);
            m_i = m_new;
            or0 = fma(or0, float4(alpha), float4(b) * float4(vc4[o0 + lane]));
            or1 = fma(or1, float4(alpha), float4(b) * float4(vc4[o0 + lane + 32u]));
            or2 = fma(or2, float4(alpha), float4(b) * float4(vc4[o0 + lane + 64u]));
            or3 = fma(or3, float4(alpha), float4(b) * float4(vc4[o0 + lane + 96u]));
        }
        if (lane == 0u) {
            partial_m[out_idx] = m_i;
            partial_l[out_idx] = l_i;
        }
        po4[lane] = or0;
        po4[lane + 32u] = or1;
        po4[lane + 64u] = or2;
        po4[lane + 96u] = or3;
    }
}

/// Gemma 4 Split-KV Reduce (supports D=256 AND D=512).
/// Grid: (n_heads, 1, 1), TG: (32, 1, 1).
kernel void gemma4_sdpa_decode_reduce(
    const device float* partial_m    [[buffer(0)]],
    const device float* partial_l    [[buffer(1)]],
    const device float* partial_o    [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant Gemma4SdpaParams& p     [[buffer(4)]],
    uint h                           [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (h >= p.n_heads) return;
    uint base_s = h * p.num_splits;
    float m_global = -INFINITY;
    for (uint s = 0u; s < p.num_splits; ++s) {
        m_global = max(m_global, partial_m[base_s + s]);
    }

    uint d4 = p.head_dim >> 2u;
    uint n_chunks = (d4 + 31u) >> 5u;
    float l_total = 0.0f;
    float4 acc[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    for (uint s = 0u; s < p.num_splits; ++s) {
        float lv = partial_l[base_s + s];
        if (lv > 0.0f) {
            float w = fast::exp2(partial_m[base_s + s] - m_global);
            l_total = fma(lv, w, l_total);
            const device float4* po4 = (const device float4*)(partial_o + (base_s + s) * p.head_dim);
            for (uint c = 0u; c < n_chunks; ++c) {
                uint idx = lane + (c << 5u);
                if (idx < d4) acc[c] = fma(po4[idx], float4(w), acc[c]);
            }
        }
    }

    float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
    device half4* out4 = (device half4*)(out + h * p.head_dim);
    for (uint c = 0u; c < n_chunks; ++c) {
        uint idx = lane + (c << 5u);
        if (idx < d4) out4[idx] = half4(acc[c] * inv_l);
    }
}

/// Gemma 4 Router Top-K: picks top_k raw logits -> softmax ONLY over top_k -> * per_expert_scale[e].
/// Grid: (seq_len, 1, 1), TG: (32, 1, 1).
kernel void gemma4_moe_router_topk(
    const device float* logits       [[buffer(0)]],
    const device float* expert_scale [[buffer(1)]],
    device uint* topk_ids            [[buffer(2)]],
    device float* topk_weights       [[buffer(3)]],
    constant MoeRouterParams& p      [[buffer(4)]],
    uint t                           [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (t >= p.seq_len) return;
    threadgroup float scores[512];
    threadgroup uint sel_ids[32];
    threadgroup float sel_vals[32];

    const device float* row = logits + t * p.num_experts;
    for (uint e = lane; e < p.num_experts; e += 32u) {
        scores[e] = row[e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Select top_k raw logits
    for (uint k = 0u; k < p.top_k; ++k) {
        float best_v = -INFINITY;
        uint best_e = 0u;
        for (uint e = lane; e < p.num_experts; e += 32u) {
            float v = scores[e];
            if (v > best_v) {
                best_v = v;
                best_e = e;
            }
        }
        float g_max = simd_max(best_v);
        uint cand = (best_v == g_max) ? best_e : 0xFFFFFFFFu;
        uint win_e = simd_min(cand);
        if (lane == 0u) {
            sel_ids[k] = win_e;
            sel_vals[k] = g_max;
            scores[win_e] = -INFINITY;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Softmax over ONLY the top_k selected logits, then multiply by per_expert_scale[e]
    float v_lane = (lane < p.top_k) ? sel_vals[lane] : -INFINITY;
    float max_k = simd_max(v_lane);
    float ev = (lane < p.top_k) ? exp(v_lane - max_k) : 0.0f;
    float sum_k = simd_sum(ev);
    if (lane < p.top_k) {
        uint e = sel_ids[lane];
        topk_ids[t * p.top_k + lane] = e;
        topk_weights[t * p.top_k + lane] = (ev / sum_k) * expert_scale[e];
    }
}

/// Gemma 4 Stacked 3D MoE 4-bit Fused Gate+Up+GeGLU (decode u4 fast path, group_size==64, K>=768).
template <typename SBType>
inline void moe_q4_gate_up_geglu_u4_impl(
    const device half* x,
    const device uint* topk_ids,
    const device uint4* wg, const device SBType* s_gate, const device SBType* b_gate,
    const device uint4* wu, const device SBType* s_up, const device SBType* b_up,
    device half* out,
    constant MoeLinearParams& p,
    uint3 tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid.x * simds_per_tg + simd_id) * 2u;
    uint slot = tgid.y;
    uint t = tgid.z;
    if (row0 >= p.out_features || slot >= p.top_k || t >= p.seq_len) return;

    uint e = topk_ids[t * p.top_k + slot];
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    const device half* xr = x + t * p.in_features;

    uint g_row0 = e * p.out_features + row0;
    uint r0_q = g_row0 * qr;
    uint r0_sb = g_row0 * gr;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(xr + (q_col << 5u));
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
        uint out_base = (t * p.top_k + slot) * p.out_features;
        out[out_base + row0]      = half(gelu_tanh_f32(ga0) * ua0);
        out[out_base + row0 + 1u] = half(gelu_tanh_f32(ga1) * ua1);
    }
}

kernel void moe_q4_gate_up_geglu_u4_bf16(
    const device half* x [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device uint4* w_gate [[buffer(2)]], const device bfloat* s_gate [[buffer(3)]], const device bfloat* b_gate [[buffer(4)]],
    const device uint4* w_up [[buffer(5)]], const device bfloat* s_up [[buffer(6)]], const device bfloat* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q4_gate_up_geglu_u4_impl<bfloat>(x, topk_ids, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q4_gate_up_geglu_u4(
    const device half* x [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device uint4* w_gate [[buffer(2)]], const device half* s_gate [[buffer(3)]], const device half* b_gate [[buffer(4)]],
    const device uint4* w_up [[buffer(5)]], const device half* s_up [[buffer(6)]], const device half* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q4_gate_up_geglu_u4_impl<half>(x, topk_ids, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

#if __METAL_VERSION__ >= 400
/// Metal 4 Expert-Bucketed Gate+Up+GeGLU Gather-QMM for Gemma 4 MoE Prefill!
template <typename SBType>
inline void moe_gather_qmm_gate_up_geglu_impl(
    const device half* x,
    const device uint* sorted_pair_ids,
    const device uint* tile_expert_len,
    const device uint* tile_start,
    const device uint* total_tiles,
    const device uint* w_gate,
    const device SBType* s_gate,
    const device SBType* b_gate,
    const device uint* w_up,
    const device SBType* s_up,
    const device SBType* b_up,
    device half* out,
    constant MoeLinearParams& p,
    threadgroup half* As,
    threadgroup half* Bs,
    threadgroup uint* pair_ids,
    uint2 tgid,
    uint tid
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= total_tiles[0]) return;
    uint n_base = tgid.x * 64u;
    if (n_base >= p.out_features) return;

    uint meta = tile_expert_len[tile_idx];
    uint e = meta & 0xFFFFu;
    uint tile_len = meta >> 16u;
    uint start = tile_start[tile_idx];
    if (tid < tile_len) {
        pair_ids[tid] = sorted_pair_ids[start + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint qr = p.in_features >> 5u;
    const device uint4* wqg = (const device uint4*)w_gate;
    const device uint4* wqu = (const device uint4*)w_up;
    uint expert_row_base = e * p.out_features;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using StaticTA = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>;
    using StaticTB = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;

    auto cGate = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();
    auto cUp   = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            cGate[i] = 0.0f;
            cUp[i] = 0.0f;
        }
    }

    uint lm = tid >> 3u;
    uint lk = (tid & 7u) << 3u;
    uint tok = (lm < tile_len) ? (pair_ids[lm] / p.top_k) : 0u;
    StaticTA tA(As, extents<int, 64, 16>());
    StaticTB tB(Bs, extents<int, 64, 64>());

    for (uint k_base = 0u; k_base < p.in_features; k_base += 64u) {
        threadgroup half4* a_dst4 = (threadgroup half4*)(As + lm * 64u + lk);
        if (lm < tile_len) {
            const device half4* a_src4 = (const device half4*)(x + tok * p.in_features + k_base + lk);
            a_dst4[0] = a_src4[0];
            a_dst4[1] = a_src4[1];
        } else {
            a_dst4[0] = half4(0.0h);
            a_dst4[1] = half4(0.0h);
        }
        dequant_moe_tile_64x64_128t<SBType>(
            wqg, s_gate, b_gate, Bs, expert_row_base, n_base, k_base,
            p.out_features, qr, groups_per_row, group_shift, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dequant_moe_tile_64x64_128t<SBType>(
            wqu, s_up, b_up, Bs, expert_row_base, n_base, k_base,
            p.out_features, qr, groups_per_row, group_shift, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cUp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            auto idx = cGate.get_multidimensional_index(i);
            uint gn = n_base + uint(idx[0]);
            uint row_m = uint(idx[1]);
            if (row_m < tile_len && gn < p.out_features) {
                uint pid = pair_ids[row_m];
                out[pid * p.out_features + gn] = half(gelu_tanh_f32(float(cGate[i])) * float(cUp[i]));
            }
        }
    }
}

kernel void moe_gather_qmm_gate_up_geglu_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* sorted_pairs  [[buffer(1)]],
    const device uint* tile_exp_len  [[buffer(2)]],
    const device uint* tile_start    [[buffer(3)]],
    const device uint* total_tiles   [[buffer(4)]],
    const device uint* w_gate        [[buffer(5)]],
    const device bfloat* s_gate      [[buffer(6)]],
    const device bfloat* b_gate      [[buffer(7)]],
    const device uint* w_up          [[buffer(8)]],
    const device bfloat* s_up        [[buffer(9)]],
    const device bfloat* b_up        [[buffer(10)]],
    device half* out                 [[buffer(11)]],
    constant MoeLinearParams& p      [[buffer(12)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half As[16 * 64];
    threadgroup half Bs[64 * 64];
    threadgroup uint pair_ids[16];
    moe_gather_qmm_gate_up_geglu_impl<bfloat>(
        x, sorted_pairs, tile_exp_len, tile_start, total_tiles,
        w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, As, Bs, pair_ids, tgid, tid);
}

kernel void moe_gather_qmm_gate_up_geglu(
    const device half* x             [[buffer(0)]],
    const device uint* sorted_pairs  [[buffer(1)]],
    const device uint* tile_exp_len  [[buffer(2)]],
    const device uint* tile_start    [[buffer(3)]],
    const device uint* total_tiles   [[buffer(4)]],
    const device uint* w_gate        [[buffer(5)]],
    const device half* s_gate        [[buffer(6)]],
    const device half* b_gate        [[buffer(7)]],
    const device uint* w_up          [[buffer(8)]],
    const device half* s_up          [[buffer(9)]],
    const device half* b_up          [[buffer(10)]],
    device half* out                 [[buffer(11)]],
    constant MoeLinearParams& p      [[buffer(12)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half As[16 * 64];
    threadgroup half Bs[64 * 64];
    threadgroup uint pair_ids[16];
    moe_gather_qmm_gate_up_geglu_impl<half>(
        x, sorted_pairs, tile_exp_len, tile_start, total_tiles,
        w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, As, Bs, pair_ids, tgid, tid);
}
#endif

/// Weighted MoE slot reduction (without Qwen 3.5 shared gate):
/// `out[t, d] = sum_k topk_weights[t, k] * down_slots[(t*top_k + k), d]`.
kernel void moe_reduce_weighted_f16(
    const device half* down_slots    [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    device half* out                 [[buffer(2)]],
    constant MoeReduceSharedParams& p [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.dim || t >= p.seq_len) return;

    float acc = 0.0f;
    uint slot_base = t * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        acc = fma(topk_weights[slot_base + k], float(down_slots[(slot_base + k) * p.dim + d]), acc);
    }
    out[t * p.dim + d] = half(acc);
}

// ---- Gemma 4 Vision Kernels ----

struct Gemma4VisPosParams {
    uint num_patches;
    uint hidden_size;
    uint pos_table_len;
};

/// Adds 2D factorized learned position embeddings from BF16 table [2, pos_table_len, hidden_size].
kernel void gemma4_vision_add_pos_embed(
    device half* hidden              [[buffer(0)]],
    const device bfloat* pos_table   [[buffer(1)]],
    const device int* positions      [[buffer(2)]], // [num_patches, 2] = (x, y)
    constant Gemma4VisPosParams& p   [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint idx = gid.y;
    if (d >= p.hidden_size || idx >= p.num_patches) return;
    int px = positions[idx * 2u];
    int py = positions[idx * 2u + 1u];
    if (px < 0 || py < 0) return;
    uint stride_axis = p.pos_table_len * p.hidden_size;
    float ex = float(pos_table[uint(px) * p.hidden_size + d]);
    float ey = float(pos_table[stride_axis + uint(py) * p.hidden_size + d]);
    hidden[idx * p.hidden_size + d] = half(float(hidden[idx * p.hidden_size + d]) + ex + ey);
}

struct Gemma4VisQkvParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    float eps;
    float rope_theta;
};

/// Fused Gemma 4 Vision Q/K/V RMSNorm + 2D partitioned RoPE + pack into [S, 3, H, D].
/// Grid: (num_heads, seq_len, 1), TG: (32, 1, 1) (supports head_dim <= 128, e.g. 72).
kernel void gemma4_vision_qkv_norm_rope_pack(
    const device half* q_in          [[buffer(0)]],
    const device half* k_in          [[buffer(1)]],
    const device half* v_in          [[buffer(2)]],
    const device float* q_norm_w     [[buffer(3)]],
    const device float* k_norm_w     [[buffer(4)]],
    const device int* positions      [[buffer(5)]], // [seq_len, 2] = (x, y)
    device half* qkv_out             [[buffer(6)]], // [seq_len, 3, num_heads, head_dim]
    constant Gemma4VisQkvParams& p   [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.num_heads || t >= p.seq_len) return;

    uint D = p.head_dim;
    uint dim = p.num_heads * D;
    const device half* qp = q_in + t * dim + h * D;
    const device half* kp = k_in + t * dim + h * D;
    const device half* vp = v_in + t * dim + h * D;

    device half* dst_q = qkv_out + (t * 3u + 0u) * dim + h * D;
    device half* dst_k = qkv_out + (t * 3u + 1u) * dim + h * D;
    device half* dst_v = qkv_out + (t * 3u + 2u) * dim + h * D;

    // 1. Compute RMS for Q, K, V
    float sq_q = 0.0f, sq_k = 0.0f, sq_v = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
        float qv = float(qp[d]);
        float kv = float(kp[d]);
        float vv = float(vp[d]);
        sq_q = fma(qv, qv, sq_q);
        sq_k = fma(kv, kv, sq_k);
        sq_v = fma(vv, vv, sq_v);
    }
    float inv_q = rsqrt(simd_sum(sq_q) / float(D) + p.eps);
    float inv_k = rsqrt(simd_sum(sq_k) / float(D) + p.eps);
    float inv_v = rsqrt(simd_sum(sq_v) / float(D) + p.eps);

    // Write V immediately (RMSNormNoScale, no RoPE)
    for (uint d = lane; d < D; d += 32u) {
        dst_v[d] = half(float(vp[d]) * inv_v);
    }

    // Apply q_norm/k_norm + 2D partitioned RoPE (ndim = 2: [0..ch) for x, [ch..2*ch) for y)
    uint ch = 2u * (D / 4u);       // 36 for D=72
    uint half_ch = ch >> 1u;       // 18 for D=72
    float pos_xy[2] = { float(positions[t * 2u]), float(positions[t * 2u + 1u]) };

    for (uint axis = 0u; axis < 2u; ++axis) {
        uint base = axis * ch;
        float pos_a = pos_xy[axis];
        for (uint i = lane; i < half_ch; i += 32u) {
            float exp_i = (2.0f / float(ch)) * float(i);
            float angle = pos_a / pow(p.rope_theta, exp_i);
            float s, c;
            s = sincos(angle, c);

            uint d0 = base + i;
            uint d1 = base + i + half_ch;

            float q0 = float(qp[d0]) * inv_q * q_norm_w[d0];
            float q1 = float(qp[d1]) * inv_q * q_norm_w[d1];
            dst_q[d0] = half(fma(q0, c, -q1 * s));
            dst_q[d1] = half(fma(q1, c,  q0 * s));

            float k0 = float(kp[d0]) * inv_k * k_norm_w[d0];
            float k1 = float(kp[d1]) * inv_k * k_norm_w[d1];
            dst_k[d0] = half(fma(k0, c, -k1 * s));
            dst_k[d1] = half(fma(k1, c,  k0 * s));
        }
    }
}

struct Gemma4VisPoolParams {
    uint patch_h;
    uint patch_w;
    uint pool_k;
    uint hidden_size;
    uint standardize;
    float root_hidden;
    float eps;
};

/// Fused Gemma 4 Vision Pooler + Standardize + Pre-Projection RMSNormNoScale!
/// Grid: (out_h * out_w, 1, 1), TG: (256, 1, 1).
kernel void gemma4_vision_pool_std_norm(
    const device half* hidden        [[buffer(0)]], // [patch_h * patch_w, hidden_size]
    const device float* std_bias     [[buffer(1)]], // [hidden_size]
    const device float* std_scale    [[buffer(2)]], // [hidden_size]
    device half* out                 [[buffer(3)]], // [(patch_h/k)*(patch_w/k), hidden_size]
    constant Gemma4VisPoolParams& p  [[buffer(4)]],
    uint out_idx                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint nsg                         [[simdgroups_per_threadgroup]]
) {
    uint out_w = p.patch_w / p.pool_k;
    uint out_h = p.patch_h / p.pool_k;
    if (out_idx >= out_h * out_w) return;

    uint oy = out_idx / out_w;
    uint ox = out_idx % out_w;
    uint k = p.pool_k;
    float inv_k2 = 1.0f / float(k * k);

    float vals[8]; // up to 256 * 8 = 2048 hidden_size (1152 -> 5 elems/thread)
    float sq = 0.0f;
    uint vi = 0u;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float acc = 0.0f;
        for (uint dy = 0u; dy < k; ++dy) {
            uint py = oy * k + dy;
            for (uint dx = 0u; dx < k; ++dx) {
                uint px = ox * k + dx;
                acc += float(hidden[(py * p.patch_w + px) * p.hidden_size + d]);
            }
        }
        float v = acc * inv_k2 * p.root_hidden;
        if (p.standardize != 0u) {
            v = (v - std_bias[d]) * std_scale[d];
        }
        vals[vi++] = v;
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sg_sq[8];
    if (lane == 0u) sg_sq[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum((lane < nsg) ? sg_sq[lane] : 0.0f);
        if (lane == 0u) sg_sq[0] = rsqrt(tot / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sq[0];

    device half* orow = out + out_idx * p.hidden_size;
    vi = 0u;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        orow[d] = half(vals[vi++] * inv_rms);
    }
}

/// Fused Q4 Gate+Up+GeGLU QMV for Gemma 4 dense MLP decode (group_size == 64, K % 32 == 0, 2 rows/sg x 4 sg).
/// Reads `x` ONCE and writes `half(gelu_tanh(gate) * up)` directly!
template <typename SBType>
inline void qmv_mlx_q4_geglu_2r_u4_impl(
    const device half* x,
    const device uint4* wg, const device SBType* sg, const device SBType* bg,
    const device uint4* wu, const device SBType* su, const device SBType* bu,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = row0 * qr;
    uint r0_sb = row0 * gr;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float xs = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        ga0 = fma(sb_to_float(sg[r0_sb + g]), dot32_q4_h4(wg[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(bg[r0_sb + g]), xs, ga0));
        ua0 = fma(sb_to_float(su[r0_sb + g]), dot32_q4_h4(wu[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(bu[r0_sb + g]), xs, ua0));

        ga1 = fma(sb_to_float(sg[r0_sb + gr + g]), dot32_q4_h4(wg[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(bg[r0_sb + gr + g]), xs, ga1));
        ua1 = fma(sb_to_float(su[r0_sb + gr + g]), dot32_q4_h4(wu[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(bu[r0_sb + gr + g]), xs, ua1));
    }
    ga0 = simd_sum(ga0); ua0 = simd_sum(ua0);
    ga1 = simd_sum(ga1); ua1 = simd_sum(ua1);
    if (simd_lane == 0u) {
        out[row0]      = half(gelu_tanh_f32(ga0) * ua0);
        out[row0 + 1u] = half(gelu_tanh_f32(ga1) * ua1);
    }
}

kernel void qmv_mlx_q4_geglu_2r_u4_bf16(
    const device half* x [[buffer(0)]],
    const device uint4* wg [[buffer(1)]], const device bfloat* sg [[buffer(2)]], const device bfloat* bg [[buffer(3)]],
    const device uint4* wu [[buffer(4)]], const device bfloat* su [[buffer(5)]], const device bfloat* bu [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_geglu_2r_u4_impl<bfloat>(x, wg, sg, bg, wu, su, bu, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_geglu_2r_u4(
    const device half* x [[buffer(0)]],
    const device uint4* wg [[buffer(1)]], const device half* sg [[buffer(2)]], const device half* bg [[buffer(3)]],
    const device uint4* wu [[buffer(4)]], const device half* su [[buffer(5)]], const device half* bu [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_geglu_2r_u4_impl<half>(x, wg, sg, bg, wu, su, bu, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Dedicated zero-loop zero-branch MoE Down+Weighted for K == 704, group_size == 64 (Gemma 4 26B-A4B!).
/// 2 rows/sg x 4 sg/TG = 352 TGs (2x parallelism), 22 active lanes load 1 uint4 each (zero loop!).
template <typename SBType>
inline void moe_q4_down_weighted_k704_impl(
    const device half* x_slots,
    const device uint* topk_ids,
    const device float* topk_weights,
    const device uint4* wdq,
    const device SBType* s_down,
    const device SBType* b_down,
    device half* out,
    constant MoeLinearParams& p,
    uint2 tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid.x * simds_per_tg + simd_id) * 2u;
    uint t = tgid.y;
    if (row0 >= p.out_features || t >= p.seq_len) return;

    bool active = (simd_lane < 22u);
    uint g = simd_lane >> 1u; // 704 / 64 = 11 groups, 2 lanes (uint4 = 32 weights) per group
    float tot0 = 0.0f, tot1 = 0.0f;

    for (uint slot = 0u; slot < p.top_k; ++slot) {
        uint e = topk_ids[t * p.top_k + slot];
        float wt = topk_weights[t * p.top_k + slot];
        if (active) {
            const device half4* xp = (const device half4*)(x_slots + (t * p.top_k + slot) * 704u + (simd_lane << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            float xs = float(s4.x + s4.y) + float(s4.z + s4.w);

            uint g_row0 = e * p.out_features + row0;
            uint r0_q = g_row0 * 22u + simd_lane;
            uint r0_s = g_row0 * 11u + g;

            float a0 = fma(sb_to_float(s_down[r0_s]), dot32_q4_h4(wdq[r0_q], x0, x1, x2, x3, x4, x5, x6, x7),
                           sb_to_float(b_down[r0_s]) * xs);
            float a1 = fma(sb_to_float(s_down[r0_s + 11u]), dot32_q4_h4(wdq[r0_q + 22u], x0, x1, x2, x3, x4, x5, x6, x7),
                           sb_to_float(b_down[r0_s + 11u]) * xs);
            tot0 = fma(wt, a0, tot0);
            tot1 = fma(wt, a1, tot1);
        }
    }
    tot0 = simd_sum(tot0);
    tot1 = simd_sum(tot1);
    if (simd_lane == 0u) {
        uint out_base = t * p.out_features;
        out[out_base + row0]      = half(tot0);
        out[out_base + row0 + 1u] = half(tot1);
    }
}

kernel void moe_q4_down_weighted_k704_bf16(
    const device half* x_slots [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device uint4* w_down [[buffer(3)]], const device bfloat* s_down [[buffer(4)]], const device bfloat* b_down [[buffer(5)]],
    device half* out [[buffer(6)]], constant MoeLinearParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q4_down_weighted_k704_impl<bfloat>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q4_down_weighted_k704(
    const device half* x_slots [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device uint4* w_down [[buffer(3)]], const device half* s_down [[buffer(4)]], const device half* b_down [[buffer(5)]],
    device half* out [[buffer(6)]], constant MoeLinearParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q4_down_weighted_k704_impl<half>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

#if __METAL_VERSION__ >= 400
/// Metal 4 BM=32 Expert-Bucketed Gate+Up+GeGLU Gather-QMM for Gemma 4 128-expert long prefill!
/// Halves expert weight dequantization vs BM=16 when ~32 tokens/expert hit (512 tok * 8 / 128 = 32)!
template <typename SBType>
inline void moe_gather_qmm_gate_up_geglu_bm32_impl(
    const device half* x,
    const device uint* sorted_pair_ids,
    const device uint* tile_expert_len,
    const device uint* tile_start,
    const device uint* total_tiles,
    const device uint* w_gate, const device SBType* s_gate, const device SBType* b_gate,
    const device uint* w_up, const device SBType* s_up, const device SBType* b_up,
    device half* out,
    constant MoeLinearParams& p,
    threadgroup half* As,
    threadgroup half* Bs,
    threadgroup uint* pair_ids,
    uint2 tgid, uint tid
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= total_tiles[0]) return;
    uint n_base = tgid.x * 64u;
    if (n_base >= p.out_features) return;

    uint meta = tile_expert_len[tile_idx];
    uint e = meta & 0xFFFFu;
    uint tile_len = meta >> 16u;
    uint start = tile_start[tile_idx];
    if (tid < tile_len) pair_ids[tid] = sorted_pair_ids[start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint qr = p.in_features >> 5u;
    const device uint4* wqg = (const device uint4*)w_gate;
    const device uint4* wqu = (const device uint4*)w_up;
    uint expert_row_base = e * p.out_features;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using StaticTA = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>;
    using StaticTB = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;

    auto cGate = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();
    auto cUp   = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    uint lm0 = tid >> 3u;           // 0..15
    uint lm1 = lm0 + 16u;           // 16..31
    uint lk  = (tid & 7u) << 3u;    // 0, 8, ..., 56
    uint tok0 = (lm0 < tile_len) ? (pair_ids[lm0] / p.top_k) : 0u;
    uint tok1 = (lm1 < tile_len) ? (pair_ids[lm1] / p.top_k) : 0u;
    threadgroup half* Bs0 = Bs;
    threadgroup half* Bs1 = Bs + 64u * 64u;
    StaticTA tA(As, extents<int, 64, 32>());
    StaticTB tB0(Bs0, extents<int, 64, 64>());
    StaticTB tB1(Bs1, extents<int, 64, 64>());

    for (uint k_base = 0u; k_base < p.in_features; k_base += 64u) {
        threadgroup half4* d0 = (threadgroup half4*)(As + lm0 * 64u + lk);
        if (lm0 < tile_len) {
            const device half4* s0 = (const device half4*)(x + tok0 * p.in_features + k_base + lk);
            d0[0] = s0[0]; d0[1] = s0[1];
        } else { d0[0] = half4(0.0h); d0[1] = half4(0.0h); }

        threadgroup half4* d1 = (threadgroup half4*)(As + lm1 * 64u + lk);
        if (lm1 < tile_len) {
            const device half4* s1 = (const device half4*)(x + tok1 * p.in_features + k_base + lk);
            d1[0] = s1[0]; d1[1] = s1[1];
        } else { d1[0] = half4(0.0h); d1[1] = half4(0.0h); }

        dequant_moe_tile_64x64_128t<SBType>(
            wqg, s_gate, b_gate, Bs0, expert_row_base, n_base, k_base,
            p.out_features, qr, groups_per_row, group_shift, tid);
        dequant_moe_tile_64x64_128t<SBType>(
            wqu, s_up, b_up, Bs1, expert_row_base, n_base, k_base,
            p.out_features, qr, groups_per_row, group_shift, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB0, cGate);
        op.run(tA, tB1, cUp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            auto idx = cGate.get_multidimensional_index(i);
            uint gn = n_base + uint(idx[0]);
            uint row_m = uint(idx[1]);
            if (row_m < tile_len && gn < p.out_features) {
                uint pid = pair_ids[row_m];
                out[pid * p.out_features + gn] = half(gelu_tanh_f32(float(cGate[i])) * float(cUp[i]));
            }
        }
    }
}

kernel void moe_gather_qmm_gate_up_geglu_bm32_bf16(
    const device half* x [[buffer(0)]], const device uint* sorted_pairs [[buffer(1)]],
    const device uint* tile_exp_len [[buffer(2)]], const device uint* tile_start [[buffer(3)]],
    const device uint* total_tiles [[buffer(4)]],
    const device uint* w_gate [[buffer(5)]], const device bfloat* s_gate [[buffer(6)]], const device bfloat* b_gate [[buffer(7)]],
    const device uint* w_up [[buffer(8)]], const device bfloat* s_up [[buffer(9)]], const device bfloat* b_up [[buffer(10)]],
    device half* out [[buffer(11)]], constant MoeLinearParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half As[32 * 64];
    threadgroup half Bs[2 * 64 * 64];
    threadgroup uint pair_ids[32];
    moe_gather_qmm_gate_up_geglu_bm32_impl<bfloat>(
        x, sorted_pairs, tile_exp_len, tile_start, total_tiles,
        w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, As, Bs, pair_ids, tgid, tid);
}

/// Metal 4 BM=32 Expert-Bucketed Down Gather-QMM for Gemma 4 128-expert long prefill!
template <typename SBType>
inline void moe_gather_qmm_down_bm32_impl(
    const device half* x_slots,
    const device uint* sorted_pair_ids,
    const device uint* tile_expert_len,
    const device uint* tile_start,
    const device uint* total_tiles,
    const device uint* w_down, const device SBType* s_down, const device SBType* b_down,
    device half* out_slots,
    constant MoeLinearParams& p,
    threadgroup half* As,
    threadgroup half* Bs,
    threadgroup uint* pair_ids,
    uint2 tgid, uint tid
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= total_tiles[0]) return;
    uint n_base = tgid.x * 64u;
    if (n_base >= p.out_features) return;

    uint meta = tile_expert_len[tile_idx];
    uint e = meta & 0xFFFFu;
    uint tile_len = meta >> 16u;
    uint start = tile_start[tile_idx];
    if (tid < tile_len) pair_ids[tid] = sorted_pair_ids[start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint qr = p.in_features >> 5u;
    const device uint4* wqd = (const device uint4*)w_down;
    uint expert_row_base = e * p.out_features;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using StaticTA = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>;
    using StaticTB = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;

    auto cT = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint lm0 = tid >> 3u;
    uint lm1 = lm0 + 16u;
    uint lk  = (tid & 7u) << 3u;
    uint pid0 = (lm0 < tile_len) ? pair_ids[lm0] : 0u;
    uint pid1 = (lm1 < tile_len) ? pair_ids[lm1] : 0u;
    StaticTA tA(As, extents<int, 64, 32>());
    StaticTB tB(Bs, extents<int, 64, 64>());

    for (uint k_base = 0u; k_base < p.in_features; k_base += 64u) {
        threadgroup half4* d0 = (threadgroup half4*)(As + lm0 * 64u + lk);
        if (lm0 < tile_len) {
            const device half4* s0 = (const device half4*)(x_slots + pid0 * p.in_features + k_base + lk);
            d0[0] = s0[0]; d0[1] = s0[1];
        } else { d0[0] = half4(0.0h); d0[1] = half4(0.0h); }

        threadgroup half4* d1 = (threadgroup half4*)(As + lm1 * 64u + lk);
        if (lm1 < tile_len) {
            const device half4* s1 = (const device half4*)(x_slots + pid1 * p.in_features + k_base + lk);
            d1[0] = s1[0]; d1[1] = s1[1];
        } else { d1[0] = half4(0.0h); d1[1] = half4(0.0h); }

        dequant_moe_tile_64x64_128t<SBType>(
            wqd, s_down, b_down, Bs, expert_row_base, n_base, k_base,
            p.out_features, qr, groups_per_row, group_shift, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = n_base + uint(idx[0]);
            uint row_m = uint(idx[1]);
            if (row_m < tile_len && gn < p.out_features) {
                uint pid = pair_ids[row_m];
                out_slots[pid * p.out_features + gn] = half(cT[i]);
            }
        }
    }
}

kernel void moe_gather_qmm_down_bm32_bf16(
    const device half* x_slots [[buffer(0)]], const device uint* sorted_pairs [[buffer(1)]],
    const device uint* tile_exp_len [[buffer(2)]], const device uint* tile_start [[buffer(3)]],
    const device uint* total_tiles [[buffer(4)]],
    const device uint* w_down [[buffer(5)]], const device bfloat* s_down [[buffer(6)]], const device bfloat* b_down [[buffer(7)]],
    device half* out_slots [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half As[32 * 64];
    threadgroup half Bs[64 * 64];
    threadgroup uint pair_ids[32];
    moe_gather_qmm_down_bm32_impl<bfloat>(
        x_slots, sorted_pairs, tile_exp_len, tile_start, total_tiles,
        w_down, s_down, b_down, out_slots, p, As, Bs, pair_ids, tgid, tid);
}
#endif

