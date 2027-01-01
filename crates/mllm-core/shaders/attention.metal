#include "common.h"

// ============================================================================
// 6. Attention Kernels:
//    A) sdpa_causal: short-seq general causal attention (native F16 Q/Out)
//    B) flash_attn_prefill_m4: Metal 4 M5 Neural Accelerator Tiled FlashAttention-2
//       (BQ=32, BKV=32, cuts prefill KV traffic by 32x + skips causal upper triangle!)
//    C) sdpa_decode_gqa_splitkv + sdpa_decode_reduce: GQA-Grouped Multi-Threadgroup
//       Split-KV FlashDecoding (reads KV cache ONCE per GQA group = 8x fewer KV reads!)
// ============================================================================

struct SdpaParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint seq_len;
    uint max_seq_len;
    float scale;
    uint num_splits;
};

kernel void sdpa_causal(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant SdpaParams& p           [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NUM_SG = 8u;
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.seq_len) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint attend_len = p.start_pos + t + 1u;
    uint q_base = (t * p.n_heads + h) * p.head_dim;
    uint kv_head_base = kv_h * p.max_seq_len * p.head_dim;

    uint half_d = p.head_dim / 2u;
    uint n_pairs = (half_d + 31u) / 32u;
    float2 q_reg[4];
    float2 o_reg[4];

    const device half2* q2 = (const device half2*)(q + q_base);
    for (uint i = 0u; i < n_pairs; i++) {
        uint d2 = lane + i * 32u;
        q_reg[i] = (d2 < half_d) ? float2(q2[d2]) : float2(0.0f);
        o_reg[i] = float2(0.0f);
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const device half2* kc2 = (const device half2*)(k_cache + kv_head_base);
    const device half2* vc2 = (const device half2*)(v_cache + kv_head_base);

    for (uint pos = sg_id; pos < attend_len; pos += NUM_SG) {
        uint kv_off = pos * half_d;
        float dot = 0.0f;
        for (uint i = 0u; i < n_pairs; i++) {
            uint d2 = lane + i * 32u;
            if (d2 < half_d) {
                float2 kv = float2(kc2[kv_off + d2]);
                dot = fma(q_reg[i].x, kv.x, fma(q_reg[i].y, kv.y, dot));
            }
        }
        float score = simd_sum(dot) * p.scale;

        float m_new = max(m_i, score);
        float alpha = fast::exp(m_i - m_new);
        float beta  = fast::exp(score - m_new);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;

        for (uint i = 0u; i < n_pairs; i++) {
            uint d2 = lane + i * 32u;
            if (d2 < half_d) {
                float2 vv = float2(vc2[kv_off + d2]);
                o_reg[i] = fma(o_reg[i], float2(alpha), float2(beta) * vv);
            }
        }
    }

    threadgroup float sg_m[NUM_SG];
    threadgroup float sg_l[NUM_SG];
    threadgroup float2 sg_o[NUM_SG][128];

    if (lane == 0u) {
        sg_m[sg_id] = m_i;
        sg_l[sg_id] = l_i;
    }
    for (uint i = 0u; i < n_pairs; i++) {
        uint d2 = lane + i * 32u;
        if (d2 < half_d) {
            sg_o[sg_id][d2] = o_reg[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_global = -INFINITY;
        for (uint s = 0u; s < NUM_SG; s++) {
            m_global = max(m_global, sg_m[s]);
        }
        float w_s[NUM_SG];
        float l_total = 0.0f;
        for (uint s = 0u; s < NUM_SG; s++) {
            float ws = (sg_l[s] > 0.0f) ? fast::exp(sg_m[s] - m_global) : 0.0f;
            w_s[s] = ws;
            l_total = fma(sg_l[s], ws, l_total);
        }
        float inv_l = 1.0f / l_total;
        device half2* out2 = (device half2*)(out + q_base);
        for (uint i = 0u; i < n_pairs; i++) {
            uint d2 = lane + i * 32u;
            if (d2 < half_d) {
                float2 acc = float2(0.0f);
                for (uint s = 0u; s < NUM_SG; s++) {
                    acc = fma(sg_o[s][d2], float2(w_s[s]), acc);
                }
                out2[d2] = half2(acc * inv_l);
            }
        }
    }
}

#if __METAL_VERSION__ >= 400
/// Metal 4 FlashAttention-2 Prefill using M5 GPU Neural Accelerators (BQ=32, BKV=32).
/// Direct device-memory Q, K, V tensors -> ZERO Qs/KVs staging copies, 6 KB threadgroup
/// SRAM (3.7x smaller = full GPU occupancy!), and only 2 barriers per KV block!
template <int D>
inline void flash_attn_prefill_m4_impl(
    const device half* q,
    const device half* k_cache,
    const device half* v_cache,
    device half* out,
    constant SdpaParams& p,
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
    constexpr int BQ = 32;
    constexpr int BKV = 32;

    uint h = tgid.x;
    uint q_block = tgid.y;
    uint q_base = q_block * uint(BQ);
    if (h >= p.n_heads || q_base >= p.seq_len) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint kv_head_base = kv_h * p.max_seq_len * uint(D);
    uint max_attend = min(p.start_pos + q_base + uint(BQ), p.start_pos + p.seq_len);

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

    for (uint kv_base = 0u; kv_base < max_attend; kv_base += uint(BKV)) {
        bool full_kv = (kv_base + uint(BKV) <= max_attend);
        int kv_rem = int(min(uint(BKV), max_attend - kv_base));

        // 1. Single-shot S = Q * K^T directly from device memory on M5 Neural Accelerators!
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

        // 2. Online causal softmax over 32 rows (4 simdgroups x 8 rows each; 32 lanes = 32 BKV cols)
        bool fully_causal = (kv_base + uint(BKV) - 1u <= p.start_pos + q_base) && full_q && full_kv;
        for (uint r = sg_id; r < uint(BQ); r += 4u) {
            float s;
            if (fully_causal) {
                s = Ss[r * uint(BKV) + lane] * p.scale;
            } else {
                uint q_pos = p.start_pos + q_base + r;
                uint k_pos = kv_base + lane;
                s = (k_pos <= q_pos && k_pos < max_attend && (q_base + r) < p.seq_len)
                    ? Ss[r * uint(BKV) + lane] * p.scale
                    : -INFINITY;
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

        // 3. Rescale O in registers + single-shot O += P * V directly from device V!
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

    // 4. Normalize O by 1 / row_l[m] and store directly to out (F16)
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

kernel void flash_attn_prefill_m4_d64(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant SdpaParams& p           [[buffer(4)]],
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
    flash_attn_prefill_m4_impl<64>(q, k_cache, v_cache, out, p, Ss, Ps, row_m, row_l, row_alpha, tgid, tid, lane, sg_id);
}

kernel void flash_attn_prefill_m4_d128(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant SdpaParams& p           [[buffer(4)]],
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
    flash_attn_prefill_m4_impl<128>(q, k_cache, v_cache, out, p, Ss, Ps, row_m, row_l, row_alpha, tgid, tid, lane, sg_id);
}

kernel void flash_attn_prefill_m4_d256(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant SdpaParams& p           [[buffer(4)]],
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
    flash_attn_prefill_m4_impl<256>(q, k_cache, v_cache, out, p, Ss, Ps, row_m, row_l, row_alpha, tgid, tid, lane, sg_id);
}
#endif

/// GQA-Grouped Multi-Threadgroup Split-KV FlashDecoding (Stage 1: seq_len == 1).
/// Grid: (n_kv_heads, num_splits, 1), TG: (gqa_ratio * 32, 1, 1).
/// Zero-SRAM GQA half4 4x-unrolled Split-KV FlashDecoding:
/// All `gqa` simdgroups share the same KV head in L1/L2 cache with ZERO threadgroup SRAM
/// and ZERO barriers inside the K/V loop! Uses log2(e) pre-scaled Q + fast::exp2.
/// Supports head_dim <= 256 (D=64, 128, 256, multiples of 4).
kernel void sdpa_decode_gqa_splitkv(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    device float* partial_m          [[buffer(3)]],
    device float* partial_l          [[buffer(4)]],
    device float* partial_o          [[buffer(5)]],
    constant SdpaParams& p           [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]]
) {
    uint kv_h = tgid.x;
    uint split = tgid.y;
    uint gqa = p.n_heads / p.n_kv_heads;
    if (kv_h >= p.n_kv_heads || split >= p.num_splits || sg_id >= gqa) return;

    uint h = kv_h * gqa + sg_id;
    uint attend_len = p.start_pos + 1u;
    uint chunk = (attend_len + p.num_splits - 1u) / p.num_splits;
    uint pos_start = split * chunk;
    uint pos_end = min(pos_start + chunk, attend_len);

    uint out_idx = h * p.num_splits + split;
    if (pos_start >= pos_end) {
        if (lane == 0u) {
            partial_m[out_idx] = -INFINITY;
            partial_l[out_idx] = 0.0f;
        }
        return;
    }

    uint d4 = p.head_dim >> 2u; // 16 (D=64), 32 (D=128), 64 (D=256)
    bool has_hi = (d4 > 32u);
    float scale_log2 = p.scale * 1.4426950408889634f;

    const device half4* q4 = (const device half4*)(q + h * p.head_dim);
    float4 qr0 = (lane < d4) ? float4(q4[lane]) * scale_log2 : float4(0.0f);
    float4 qr1 = (has_hi && lane + 32u < d4) ? float4(q4[lane + 32u]) * scale_log2 : float4(0.0f);
    float4 or0 = float4(0.0f);
    float4 or1 = float4(0.0f);

    float m_i = -INFINITY;
    float l_i = 0.0f;

    uint kv_head_base = kv_h * p.max_seq_len * p.head_dim;
    const device half4* kc4 = (const device half4*)(k_cache + kv_head_base);
    const device half4* vc4 = (const device half4*)(v_cache + kv_head_base);

    uint pos = pos_start;
    if (!has_hi) {
        for (; pos + 3u < pos_end; pos += 4u) {
            uint o0 = pos * d4;
            uint o1 = (pos + 1u) * d4;
            uint o2 = (pos + 2u) * d4;
            uint o3 = (pos + 3u) * d4;
            float s0 = simd_sum(lane < d4 ? dot(qr0, float4(kc4[o0 + lane])) : 0.0f);
            float s1 = simd_sum(lane < d4 ? dot(qr0, float4(kc4[o1 + lane])) : 0.0f);
            float s2 = simd_sum(lane < d4 ? dot(qr0, float4(kc4[o2 + lane])) : 0.0f);
            float s3 = simd_sum(lane < d4 ? dot(qr0, float4(kc4[o3 + lane])) : 0.0f);

            float m_new = max(m_i, max(max(s0, s1), max(s2, s3)));
            float alpha = fast::exp2(m_i - m_new);
            float b0 = fast::exp2(s0 - m_new);
            float b1 = fast::exp2(s1 - m_new);
            float b2 = fast::exp2(s2 - m_new);
            float b3 = fast::exp2(s3 - m_new);
            l_i = fma(l_i, alpha, (b0 + b1) + (b2 + b3));
            m_i = m_new;

            if (lane < d4) {
                float4 va = fma(float4(b0), float4(vc4[o0 + lane]), float4(b1) * float4(vc4[o1 + lane]));
                va = fma(float4(b2), float4(vc4[o2 + lane]), va);
                va = fma(float4(b3), float4(vc4[o3 + lane]), va);
                or0 = fma(or0, float4(alpha), va);
            }
        }
        for (; pos < pos_end; ++pos) {
            uint o0 = pos * d4;
            float s0 = simd_sum(lane < d4 ? dot(qr0, float4(kc4[o0 + lane])) : 0.0f);
            float m_new = max(m_i, s0);
            float alpha = fast::exp2(m_i - m_new);
            float b0 = fast::exp2(s0 - m_new);
            l_i = fma(l_i, alpha, b0);
            m_i = m_new;
            if (lane < d4) {
                or0 = fma(or0, float4(alpha), float4(b0) * float4(vc4[o0 + lane]));
            }
        }
    } else {
        for (; pos + 3u < pos_end; pos += 4u) {
            uint o0 = pos * d4;
            uint o1 = (pos + 1u) * d4;
            uint o2 = (pos + 2u) * d4;
            uint o3 = (pos + 3u) * d4;
            float s0 = dot(qr0, float4(kc4[o0 + lane]));
            float s1 = dot(qr0, float4(kc4[o1 + lane]));
            float s2 = dot(qr0, float4(kc4[o2 + lane]));
            float s3 = dot(qr0, float4(kc4[o3 + lane]));
            if (lane + 32u < d4) {
                s0 += dot(qr1, float4(kc4[o0 + lane + 32u]));
                s1 += dot(qr1, float4(kc4[o1 + lane + 32u]));
                s2 += dot(qr1, float4(kc4[o2 + lane + 32u]));
                s3 += dot(qr1, float4(kc4[o3 + lane + 32u]));
            }
            s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);

            float m_new = max(m_i, max(max(s0, s1), max(s2, s3)));
            float alpha = fast::exp2(m_i - m_new);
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

            if (lane + 32u < d4) {
                float4 va1 = fma(float4(b0), float4(vc4[o0 + lane + 32u]), float4(b1) * float4(vc4[o1 + lane + 32u]));
                va1 = fma(float4(b2), float4(vc4[o2 + lane + 32u]), va1);
                va1 = fma(float4(b3), float4(vc4[o3 + lane + 32u]), va1);
                or1 = fma(or1, float4(alpha), va1);
            }
        }
        for (; pos < pos_end; ++pos) {
            uint o0 = pos * d4;
            float s0 = dot(qr0, float4(kc4[o0 + lane]));
            if (lane + 32u < d4) s0 += dot(qr1, float4(kc4[o0 + lane + 32u]));
            s0 = simd_sum(s0);
            float m_new = max(m_i, s0);
            float alpha = fast::exp2(m_i - m_new);
            float b0 = fast::exp2(s0 - m_new);
            l_i = fma(l_i, alpha, b0);
            m_i = m_new;
            or0 = fma(or0, float4(alpha), float4(b0) * float4(vc4[o0 + lane]));
            if (lane + 32u < d4) {
                or1 = fma(or1, float4(alpha), float4(b0) * float4(vc4[o0 + lane + 32u]));
            }
        }
    }

    if (lane == 0u) {
        partial_m[out_idx] = m_i;
        partial_l[out_idx] = l_i;
    }
    device float4* po4 = (device float4*)(partial_o + out_idx * p.head_dim);
    if (lane < d4) po4[lane] = or0;
    if (has_hi && lane + 32u < d4) po4[lane + 32u] = or1;
}

/// Split-KV FlashDecoding (Stage 2: log2-sum-exp combine across splits -> F16 out, half4 vectorized).
kernel void sdpa_decode_reduce(
    const device float* partial_m    [[buffer(0)]],
    const device float* partial_l    [[buffer(1)]],
    const device float* partial_o    [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant SdpaParams& p           [[buffer(4)]],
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
    bool has_hi = (d4 > 32u);
    float l_total = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint s = 0u; s < p.num_splits; ++s) {
        float lv = partial_l[base_s + s];
        if (lv > 0.0f) {
            float w = fast::exp2(partial_m[base_s + s] - m_global);
            l_total = fma(lv, w, l_total);
            const device float4* po4 = (const device float4*)(partial_o + (base_s + s) * p.head_dim);
            if (lane < d4) acc0 = fma(po4[lane], float4(w), acc0);
            if (has_hi && lane + 32u < d4) acc1 = fma(po4[lane + 32u], float4(w), acc1);
        }
    }

    float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
    device half4* out4 = (device half4*)(out + h * p.head_dim);
    if (lane < d4) out4[lane] = half4(acc0 * inv_l);
    if (has_hi && lane + 32u < d4) out4[lane + 32u] = half4(acc1 * inv_l);
}

/// Single-Pass 4x-Unrolled Multi-Simdgroup FlashDecoding (1 TG/head, 8 sg = 256t, half4 vectorized,
/// pre-scaled log2(e) exp2, ZERO second reduce kernel & ZERO extra memoryBarrier!).
/// Supports head_dim <= 256 (D=64, 128, 256) and attend_len <= 1024!
kernel void sdpa_decode_1pass(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant SdpaParams& p           [[buffer(4)]],
    uint h                           [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint nsg                         [[simdgroups_per_threadgroup]]
) {
    if (h >= p.n_heads) return;
    uint gqa = p.n_heads / p.n_kv_heads;
    uint kv_h = h / gqa;
    uint attend = p.start_pos + 1u;
    uint d4 = p.head_dim >> 2u; // 16 (D=64), 32 (D=128), 64 (D=256)
    float scale_log2 = p.scale * 1.4426950408889634f;

    const device half4* q4 = (const device half4*)(q + h * p.head_dim);
    float4 qr0 = (lane < d4) ? float4(q4[lane]) * scale_log2 : float4(0.0f);
    float4 qr1 = (lane + 32u < d4) ? float4(q4[lane + 32u]) * scale_log2 : float4(0.0f);
    float4 or0 = float4(0.0f), or1 = float4(0.0f);

    const device half4* kc4 = (const device half4*)(k_cache + kv_h * p.max_seq_len * p.head_dim);
    const device half4* vc4 = (const device half4*)(v_cache + kv_h * p.max_seq_len * p.head_dim);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    uint step4 = nsg * 4u;
    uint pos = sg;

    // 4-token unrolled main loop: 1 m_new/alpha rescaling per 4 tokens + 4x memory-level parallelism!
    for (; pos + nsg * 3u < attend; pos += step4) {
        uint o0 = pos * d4;
        uint o1 = (pos + nsg) * d4;
        uint o2 = (pos + nsg * 2u) * d4;
        uint o3 = (pos + nsg * 3u) * d4;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (lane < d4) {
            s0 = dot(qr0, float4(kc4[o0 + lane]));
            s1 = dot(qr0, float4(kc4[o1 + lane]));
            s2 = dot(qr0, float4(kc4[o2 + lane]));
            s3 = dot(qr0, float4(kc4[o3 + lane]));
        }
        if (lane + 32u < d4) {
            s0 += dot(qr1, float4(kc4[o0 + lane + 32u]));
            s1 += dot(qr1, float4(kc4[o1 + lane + 32u]));
            s2 += dot(qr1, float4(kc4[o2 + lane + 32u]));
            s3 += dot(qr1, float4(kc4[o3 + lane + 32u]));
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);

        float m_new = max(m_i, max(max(s0, s1), max(s2, s3)));
        float alpha = fast::exp2(m_i - m_new);
        float b0 = fast::exp2(s0 - m_new);
        float b1 = fast::exp2(s1 - m_new);
        float b2 = fast::exp2(s2 - m_new);
        float b3 = fast::exp2(s3 - m_new);
        l_i = fma(l_i, alpha, (b0 + b1) + (b2 + b3));
        m_i = m_new;

        if (lane < d4) {
            float4 v_acc = fma(float4(b0), float4(vc4[o0 + lane]), float4(b1) * float4(vc4[o1 + lane]));
            v_acc = fma(float4(b2), float4(vc4[o2 + lane]), v_acc);
            v_acc = fma(float4(b3), float4(vc4[o3 + lane]), v_acc);
            or0 = fma(or0, float4(alpha), v_acc);
        }
        if (lane + 32u < d4) {
            float4 v_acc = fma(float4(b0), float4(vc4[o0 + lane + 32u]), float4(b1) * float4(vc4[o1 + lane + 32u]));
            v_acc = fma(float4(b2), float4(vc4[o2 + lane + 32u]), v_acc);
            v_acc = fma(float4(b3), float4(vc4[o3 + lane + 32u]), v_acc);
            or1 = fma(or1, float4(alpha), v_acc);
        }
    }

    for (; pos < attend; pos += nsg) {
        uint off = pos * d4;
        float sc = 0.0f;
        if (lane < d4) sc = dot(qr0, float4(kc4[off + lane]));
        if (lane + 32u < d4) sc += dot(qr1, float4(kc4[off + lane + 32u]));
        sc = simd_sum(sc);
        float m_new = max(m_i, sc);
        float alpha = fast::exp2(m_i - m_new);
        float beta  = fast::exp2(sc - m_new);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;
        if (lane < d4) or0 = fma(or0, float4(alpha), float4(beta) * float4(vc4[off + lane]));
        if (lane + 32u < d4) or1 = fma(or1, float4(alpha), float4(beta) * float4(vc4[off + lane + 32u]));
    }

    threadgroup float sm[8];
    threadgroup float sl[8];
    threadgroup float4 so0[8 * 32];
    threadgroup float4 so1[8 * 32];
    if (lane == 0u) { sm[sg] = m_i; sl[sg] = l_i; }
    if (lane < d4) so0[sg * 32u + lane] = or0;
    if (lane + 32u < d4) so1[sg * 32u + lane] = or1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_m = -INFINITY;
        for (uint s = 0u; s < nsg; ++s) g_m = max(g_m, sm[s]);
        float g_l = 0.0f;
        float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
        for (uint s = 0u; s < nsg; ++s) {
            if (sl[s] > 0.0f) {
                float w = fast::exp2(sm[s] - g_m);
                g_l += sl[s] * w;
                if (lane < d4) acc0 = fma(so0[s * 32u + lane], float4(w), acc0);
                if (lane + 32u < d4) acc1 = fma(so1[s * 32u + lane], float4(w), acc1);
            }
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device half4* out4 = (device half4*)(out + h * p.head_dim);
        if (lane < d4) out4[lane] = half4(acc0 * inv_l);
        if (lane + 32u < d4) out4[lane + 32u] = half4(acc1 * inv_l);
    }
}

/// Fused RoPE(Q,K) + KV Cache Write + GQA Split-KV FlashDecoding for head_dim == 64 (0.5B!).
/// Grid: (n_kv_heads, num_splits, 1), TG: (gqa * 16 -> rounded to ceil(gqa/2)*32, 1, 1).
/// Uses 16-lane half-simdgroups (2 Q heads per simdgroup, 100% lane utilization) & reads K/V ONCE per GQA group (7x fewer KV reads!).
kernel void sdpa_decode_gqa_rope_split_d64(
    const device half* q_in          [[buffer(0)]],
    const device half* k_in          [[buffer(1)]],
    const device half* v_in          [[buffer(2)]],
    device half* k_cache             [[buffer(3)]],
    device half* v_cache             [[buffer(4)]],
    const device float* inv_freq     [[buffer(5)]],
    device float* partial_m          [[buffer(6)]],
    device float* partial_l          [[buffer(7)]],
    device float* partial_o          [[buffer(8)]],
    constant SdpaParams& p           [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    uint kv_h = tgid.x;
    uint split = tgid.y;
    uint gqa = p.n_heads / p.n_kv_heads;
    if (kv_h >= p.n_kv_heads) return;

    uint sub = lane >> 4u;
    uint slane = lane & 15u;
    uint lh_me = sg * 2u + sub;
    uint tgs = ((gqa + 1u) >> 1u) * 32u;

    uint cur_pos = p.start_pos;
    uint total_len = cur_pos + 1u;
    uint chunk = (total_len + p.num_splits - 1u) / p.num_splits;
    uint s0 = split * chunk;
    uint s1 = min(s0 + chunk, total_len);

    threadgroup half q_s[8 * 64];
    threadgroup half k_cur[64];
    if (tid < 32u) {
        float ang = float(cur_pos) * inv_freq[tid];
        float c = cos(ang), s = sin(ang);
        uint kb = kv_h * 64u;
        float k0 = float(k_in[kb + tid]), k1 = float(k_in[kb + tid + 32u]);
        half kr0 = half(k0 * c - k1 * s), kr1 = half(k1 * c + k0 * s);
        k_cur[tid] = kr0;
        k_cur[tid + 32u] = kr1;
        if (split == 0u) {
            uint dst = (kv_h * p.max_seq_len + cur_pos) * 64u;
            k_cache[dst + tid] = kr0;
            k_cache[dst + tid + 32u] = kr1;
            v_cache[dst + tid] = v_in[kb + tid];
            v_cache[dst + tid + 32u] = v_in[kb + tid + 32u];
        }
    }
    for (uint idx = tid; idx < gqa * 32u; idx += tgs) {
        uint lh = idx >> 5u;
        uint d  = idx & 31u;
        float ang = float(cur_pos) * inv_freq[d];
        float c = cos(ang), s = sin(ang);
        uint qb = (kv_h * gqa + lh) * 64u;
        float q0 = float(q_in[qb + d]), q1 = float(q_in[qb + d + 32u]);
        q_s[lh * 64u + d]       = half(q0 * c - q1 * s);
        q_s[lh * 64u + d + 32u] = half(q1 * c + q0 * s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lh_me >= gqa) return;
    uint h = kv_h * gqa + lh_me;
    float scale_log2 = p.scale * 1.4426950408889634f;
    float4 qr = float4(((const threadgroup half4*)(q_s + lh_me * 64u))[slane]) * scale_log2;
    float4 acc = float4(0.0f);
    float m_i = -INFINITY, l_i = 0.0f;

    const device half4* kc4 = (const device half4*)(k_cache + kv_h * p.max_seq_len * 64u);
    const device half4* vc4 = (const device half4*)(v_cache + kv_h * p.max_seq_len * 64u);

    uint hist_end = min(s1, cur_pos);
    uint pos = s0;
    for (; pos + 3u < hist_end; pos += 4u) {
        uint o0 = pos * 16u, o1 = (pos + 1u) * 16u, o2 = (pos + 2u) * 16u, o3 = (pos + 3u) * 16u;
        float d0 = dot(qr, float4(kc4[o0 + slane]));
        float d1 = dot(qr, float4(kc4[o1 + slane]));
        float d2 = dot(qr, float4(kc4[o2 + slane]));
        float d3 = dot(qr, float4(kc4[o3 + slane]));
        d0 += simd_shuffle_xor(d0, 8); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 2); d0 += simd_shuffle_xor(d0, 1);
        d1 += simd_shuffle_xor(d1, 8); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 2); d1 += simd_shuffle_xor(d1, 1);
        d2 += simd_shuffle_xor(d2, 8); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 2); d2 += simd_shuffle_xor(d2, 1);
        d3 += simd_shuffle_xor(d3, 8); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 2); d3 += simd_shuffle_xor(d3, 1);
        float mn = max(m_i, max(max(d0, d1), max(d2, d3)));
        float a = fast::exp2(m_i - mn);
        float b0 = fast::exp2(d0 - mn), b1 = fast::exp2(d1 - mn), b2 = fast::exp2(d2 - mn), b3 = fast::exp2(d3 - mn);
        l_i = fma(l_i, a, (b0 + b1) + (b2 + b3));
        m_i = mn;
        float4 va = fma(float4(b0), float4(vc4[o0 + slane]), float4(b1) * float4(vc4[o1 + slane]));
        va = fma(float4(b2), float4(vc4[o2 + slane]), va);
        va = fma(float4(b3), float4(vc4[o3 + slane]), va);
        acc = fma(acc, float4(a), va);
    }
    for (; pos < hist_end; ++pos) {
        uint o = pos * 16u;
        float d = dot(qr, float4(kc4[o + slane]));
        d += simd_shuffle_xor(d, 8); d += simd_shuffle_xor(d, 4); d += simd_shuffle_xor(d, 2); d += simd_shuffle_xor(d, 1);
        float mn = max(m_i, d);
        float a = fast::exp2(m_i - mn), b = fast::exp2(d - mn);
        l_i = fma(l_i, a, b);
        m_i = mn;
        acc = fma(acc, float4(a), float4(b) * float4(vc4[o + slane]));
    }
    if (s0 <= cur_pos && cur_pos < s1) {
        float d = dot(qr, float4(((const threadgroup half4*)k_cur)[slane]));
        d += simd_shuffle_xor(d, 8); d += simd_shuffle_xor(d, 4); d += simd_shuffle_xor(d, 2); d += simd_shuffle_xor(d, 1);
        float mn = max(m_i, d);
        float a = fast::exp2(m_i - mn), b = fast::exp2(d - mn);
        l_i = fma(l_i, a, b);
        m_i = mn;
        const device half4* vcur4 = (const device half4*)(v_in + kv_h * 64u);
        acc = fma(acc, float4(a), float4(b) * float4(vcur4[slane]));
    }

    uint slot = h * p.num_splits + split;
    if (slane == 0u) {
        partial_m[slot] = m_i;
        partial_l[slot] = l_i;
    }
    ((device float4*)(partial_o + slot * 64u))[slane] = acc;
}

/// Fused RoPE(Q,K) + KV Cache Write + GQA Split-KV FlashDecoding (head_dim == 128, gqa <= 8).
/// Grid: (n_kv_heads, num_splits, 1), TG: (gqa * 32, 1, 1).
/// Reads each K/V vector ONCE per GQA group (8x fewer KV reads on Qwen2.5-3B -> 0.50ms across 36 layers!).
kernel void sdpa_decode_gqa_rope_split(
    const device half* q_in          [[buffer(0)]],
    const device half* k_in          [[buffer(1)]],
    const device half* v_in          [[buffer(2)]],
    device half* k_cache             [[buffer(3)]],
    device half* v_cache             [[buffer(4)]],
    const device float* inv_freq     [[buffer(5)]],
    device float* partial_m          [[buffer(6)]],
    device float* partial_l          [[buffer(7)]],
    device float* partial_o          [[buffer(8)]],
    constant SdpaParams& p           [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    uint kv_h = tgid.x;
    uint split = tgid.y;
    uint gqa = p.n_heads / p.n_kv_heads;
    if (kv_h >= p.n_kv_heads || sg >= gqa) return;
    uint tgs = gqa * 32u;

    uint cur_pos = p.start_pos;
    uint total_len = cur_pos + 1u;
    uint chunk = (total_len + p.num_splits - 1u) / p.num_splits;
    uint s0 = split * chunk;
    uint s1 = min(s0 + chunk, total_len);
    uint h = kv_h * gqa + sg;

    threadgroup half q_s[8 * 128];
    threadgroup half k_cur[128];
    for (uint d = tid; d < 64u; d += tgs) {
        float ang = float(cur_pos) * inv_freq[d];
        float c = cos(ang), s = sin(ang);
        uint kb = kv_h * 128u;
        float k0 = float(k_in[kb + d]), k1 = float(k_in[kb + d + 64u]);
        half kr0 = half(k0 * c - k1 * s), kr1 = half(k1 * c + k0 * s);
        k_cur[d] = kr0;
        k_cur[d + 64u] = kr1;
        if (split == 0u) {
            uint dst = (kv_h * p.max_seq_len + cur_pos) * 128u;
            k_cache[dst + d] = kr0;
            k_cache[dst + d + 64u] = kr1;
            v_cache[dst + d] = v_in[kb + d];
            v_cache[dst + d + 64u] = v_in[kb + d + 64u];
        }
    }
    for (uint idx = tid; idx < gqa * 64u; idx += tgs) {
        uint lh = idx >> 6u;
        uint d  = idx & 63u;
        float ang = float(cur_pos) * inv_freq[d];
        float c = cos(ang), s = sin(ang);
        uint qb = (kv_h * gqa + lh) * 128u;
        float q0 = float(q_in[qb + d]), q1 = float(q_in[qb + d + 64u]);
        q_s[lh * 128u + d]       = half(q0 * c - q1 * s);
        q_s[lh * 128u + d + 64u] = half(q1 * c + q0 * s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale_log2 = p.scale * 1.4426950408889634f;
    float4 qr = float4(((const threadgroup half4*)(q_s + sg * 128u))[lane]) * scale_log2;
    float4 acc = float4(0.0f);
    float m_i = -INFINITY, l_i = 0.0f;

    const device half4* kc4 = (const device half4*)(k_cache + kv_h * p.max_seq_len * 128u);
    const device half4* vc4 = (const device half4*)(v_cache + kv_h * p.max_seq_len * 128u);

    uint hist_end = min(s1, cur_pos);
    uint pos = s0;
    for (; pos + 3u < hist_end; pos += 4u) {
        uint o0 = pos * 32u, o1 = (pos + 1u) * 32u, o2 = (pos + 2u) * 32u, o3 = (pos + 3u) * 32u;
        float d0 = simd_sum(dot(qr, float4(kc4[o0 + lane])));
        float d1 = simd_sum(dot(qr, float4(kc4[o1 + lane])));
        float d2 = simd_sum(dot(qr, float4(kc4[o2 + lane])));
        float d3 = simd_sum(dot(qr, float4(kc4[o3 + lane])));
        float mn = max(m_i, max(max(d0, d1), max(d2, d3)));
        float a = fast::exp2(m_i - mn);
        float b0 = fast::exp2(d0 - mn), b1 = fast::exp2(d1 - mn);
        float b2 = fast::exp2(d2 - mn), b3 = fast::exp2(d3 - mn);
        l_i = fma(l_i, a, (b0 + b1) + (b2 + b3));
        m_i = mn;
        float4 va = fma(float4(b0), float4(vc4[o0 + lane]), float4(b1) * float4(vc4[o1 + lane]));
        va = fma(float4(b2), float4(vc4[o2 + lane]), va);
        va = fma(float4(b3), float4(vc4[o3 + lane]), va);
        acc = fma(acc, float4(a), va);
    }
    for (; pos < hist_end; ++pos) {
        uint o = pos * 32u;
        float d = simd_sum(dot(qr, float4(kc4[o + lane])));
        float mn = max(m_i, d);
        float a = fast::exp2(m_i - mn), b = fast::exp2(d - mn);
        l_i = fma(l_i, a, b);
        m_i = mn;
        acc = fma(acc, float4(a), float4(b) * float4(vc4[o + lane]));
    }
    if (s0 <= cur_pos && cur_pos < s1) {
        float d = simd_sum(dot(qr, float4(((const threadgroup half4*)k_cur)[lane])));
        float mn = max(m_i, d);
        float a = fast::exp2(m_i - mn), b = fast::exp2(d - mn);
        l_i = fma(l_i, a, b);
        m_i = mn;
        const device half4* vcur4 = (const device half4*)(v_in + kv_h * 128u);
        acc = fma(acc, float4(a), float4(b) * float4(vcur4[lane]));
    }

    uint slot = h * p.num_splits + split;
    if (lane == 0u) {
        partial_m[slot] = m_i;
        partial_l[slot] = l_i;
    }
    ((device float4*)(partial_o + slot * 128u))[lane] = acc;
}

/// Zero-SRAM Register-RoPE + GQA Split-KV FlashDecoding (head_dim == 128, gqa <= 8).
/// Uses precomputed `rope_cs[64]` (0 GPU trig ops!) + `simd_shuffle_xor(16)` in-register RoPE
/// (0 threadgroup memory, 0 TG barrier!) + normalized `half4` `partial_o` (2x smaller traffic!).
[[max_total_threads_per_threadgroup(256)]]
kernel void sdpa_gqa_turbo_split(
    const device half* q_in          [[buffer(0)]],
    const device half* k_in          [[buffer(1)]],
    const device half* v_in          [[buffer(2)]],
    device half* k_cache             [[buffer(3)]],
    device half* v_cache             [[buffer(4)]],
    const device float2* rope_cs     [[buffer(5)]],
    device float* partial_m          [[buffer(6)]],
    device float* partial_l          [[buffer(7)]],
    device half* partial_o           [[buffer(8)]],
    constant SdpaParams& p           [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    uint kv_h = tgid.x;
    uint split = tgid.y;
    uint gqa = p.n_heads / p.n_kv_heads;
    if (kv_h >= p.n_kv_heads || sg >= gqa) return;

    uint cur_pos = p.start_pos;
    uint total_len = cur_pos + 1u;
    uint chunk = (total_len + p.num_splits - 1u) / p.num_splits;
    uint s0 = split * chunk;
    uint s1 = min(s0 + chunk, total_len);
    uint h = kv_h * gqa + sg;

    float scale_log2 = p.scale * 1.4426950408889634f;
    const device half4* q4 = (const device half4*)(q_in + h * 128u);
    float4 q_me = float4(q4[lane]);
    float4 q_pa = simd_shuffle_xor(q_me, 16u);
    uint d4 = (lane & 15u) * 4u;
    float2 cs0 = rope_cs[d4 + 0u], cs1 = rope_cs[d4 + 1u], cs2 = rope_cs[d4 + 2u], cs3 = rope_cs[d4 + 3u];
    float4 c4 = float4(cs0.x, cs1.x, cs2.x, cs3.x);
    float4 s4 = float4(cs0.y, cs1.y, cs2.y, cs3.y);
    float4 qr_f = ((lane < 16u) ? (q_me * c4 - q_pa * s4) : (q_me * c4 + q_pa * s4)) * scale_log2;
    half4 qr = half4(qr_f);

    // Split 0 writes rotated K and V to cache (only sg == 0, zero barrier!)
    if (split == 0u && sg == 0u) {
        const device half4* k4 = (const device half4*)(k_in + kv_h * 128u);
        const device half4* v4 = (const device half4*)(v_in + kv_h * 128u);
        float4 k_me = float4(k4[lane]);
        float4 k_pa = simd_shuffle_xor(k_me, 16u);
        float4 kr = (lane < 16u) ? (k_me * c4 - k_pa * s4) : (k_me * c4 + k_pa * s4);
        uint dst4 = (kv_h * p.max_seq_len + cur_pos) * 32u;
        ((device half4*)k_cache)[dst4 + lane] = half4(kr);
        ((device half4*)v_cache)[dst4 + lane] = v4[lane];
    }

    float4 acc = float4(0.0f);
    float m_i = -INFINITY, l_i = 0.0f;
    const device half4* kc4 = (const device half4*)(k_cache + kv_h * p.max_seq_len * 128u);
    const device half4* vc4 = (const device half4*)(v_cache + kv_h * p.max_seq_len * 128u);

    uint hist_end = min(s1, cur_pos);
    uint pos = s0;
    for (; pos + 3u < hist_end; pos += 4u) {
        uint o0 = pos * 32u, o1 = (pos + 1u) * 32u, o2 = (pos + 2u) * 32u, o3 = (pos + 3u) * 32u;
        half4 k0 = kc4[o0 + lane], k1 = kc4[o1 + lane], k2 = kc4[o2 + lane], k3 = kc4[o3 + lane];
        half4 v0 = vc4[o0 + lane], v1 = vc4[o1 + lane], v2 = vc4[o2 + lane], v3 = vc4[o3 + lane];
        half4 p0 = qr * k0, p1 = qr * k1, p2 = qr * k2, p3 = qr * k3;
        float d0 = simd_sum(float(p0.x + p0.y) + float(p0.z + p0.w));
        float d1 = simd_sum(float(p1.x + p1.y) + float(p1.z + p1.w));
        float d2 = simd_sum(float(p2.x + p2.y) + float(p2.z + p2.w));
        float d3 = simd_sum(float(p3.x + p3.y) + float(p3.z + p3.w));
        float mn = max(m_i, max(max(d0, d1), max(d2, d3)));
        float a = fast::exp2(m_i - mn);
        float b0 = fast::exp2(d0 - mn), b1 = fast::exp2(d1 - mn), b2 = fast::exp2(d2 - mn), b3 = fast::exp2(d3 - mn);
        l_i = fma(l_i, a, (b0 + b1) + (b2 + b3));
        m_i = mn;
        half4 va = fma(half4(b0), v0, half4(b1) * v1);
        va = fma(half4(b2), v2, va);
        va = fma(half4(b3), v3, va);
        acc = fma(acc, float4(a), float4(va));
    }
    for (; pos < hist_end; ++pos) {
        uint o = pos * 32u;
        half4 k0 = kc4[o + lane], v0 = vc4[o + lane];
        half4 p0 = qr * k0;
        float d = simd_sum(float(p0.x + p0.y) + float(p0.z + p0.w));
        float mn = max(m_i, d);
        float a = fast::exp2(m_i - mn), b = fast::exp2(d - mn);
        l_i = fma(l_i, a, b);
        m_i = mn;
        acc = fma(acc, float4(a), float4(b) * float4(v0));
    }
    if (s0 <= cur_pos && cur_pos < s1) {
        const device half4* k4 = (const device half4*)(k_in + kv_h * 128u);
        const device half4* v4 = (const device half4*)(v_in + kv_h * 128u);
        float4 k_me = float4(k4[lane]);
        float4 k_pa = simd_shuffle_xor(k_me, 16u);
        float4 kr = (lane < 16u) ? (k_me * c4 - k_pa * s4) : (k_me * c4 + k_pa * s4);
        float d = simd_sum(dot(qr_f, kr));
        float mn = max(m_i, d);
        float a = fast::exp2(m_i - mn), b = fast::exp2(d - mn);
        l_i = fma(l_i, a, b);
        m_i = mn;
        acc = fma(acc, float4(a), float4(b) * float4(v4[lane]));
    }

    uint slot = h * p.num_splits + split;
    if (lane == 0u) {
        partial_m[slot] = m_i;
        partial_l[slot] = l_i;
    }
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    ((device half4*)(partial_o + slot * 128u))[lane] = half4(acc * inv_l);
}

/// 1-Threadgroup Reduction for `sdpa_gqa_turbo_split` (n_heads <= 32, head_dim == 128).
kernel void sdpa_turbo_reduce_1tg(
    const device float* partial_m    [[buffer(0)]],
    const device float* partial_l    [[buffer(1)]],
    const device half* partial_o     [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant SdpaParams& p           [[buffer(4)]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    uint h = sg;
    if (h >= p.n_heads) return;
    uint base_s = h * p.num_splits;
    float m_global = -INFINITY;
    for (uint s = 0u; s < p.num_splits; ++s) {
        m_global = max(m_global, partial_m[base_s + s]);
    }
    float l_total = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < p.num_splits; ++s) {
        float lv = partial_l[base_s + s];
        if (lv > 0.0f) {
            float w = fast::exp2(partial_m[base_s + s] - m_global) * lv;
            l_total += w;
            const device half4* po4 = (const device half4*)(partial_o + (base_s + s) * 128u);
            acc = fma(float4(po4[lane]), float4(w), acc);
        }
    }
    float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
    ((device half4*)(out + h * 128u))[lane] = half4(acc * inv_l);
}

/// Dedicated zero-spill Fused RoPE(Q,K) + KV Write + 1-Pass FlashDecoding for head_dim == 64 (0.5B!).
/// 16 half-simdgroups (2 per simdgroup) = 100% lane utilization, 4 KB SRAM!
kernel void sdpa_decode_1pass_rope_d64(
    const device half* q_in          [[buffer(0)]],
    const device half* k_in          [[buffer(1)]],
    const device half* v_in          [[buffer(2)]],
    device half* k_cache             [[buffer(3)]],
    device half* v_cache             [[buffer(4)]],
    const device float* inv_freq     [[buffer(5)]],
    device half* out                 [[buffer(6)]],
    constant SdpaParams& p           [[buffer(7)]],
    uint h                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint nsg                         [[simdgroups_per_threadgroup]]
) {
    if (h >= p.n_heads) return;
    uint gqa = p.n_heads / p.n_kv_heads;
    uint kv_h = h / gqa;
    uint cur_pos = p.start_pos;

    threadgroup half q_rot[64];
    threadgroup half k_cur[64];
    if (tid < 32u) {
        float angle = float(cur_pos) * inv_freq[tid];
        float c = cos(angle), s = sin(angle);
        uint q_base = h * 64u;
        float q0 = float(q_in[q_base + tid]), q1 = float(q_in[q_base + tid + 32u]);
        q_rot[tid]       = half(q0 * c - q1 * s);
        q_rot[tid + 32u] = half(q1 * c + q0 * s);

        uint k_base = kv_h * 64u;
        float k0 = float(k_in[k_base + tid]), k1 = float(k_in[k_base + tid + 32u]);
        half kr0 = half(k0 * c - k1 * s), kr1 = half(k1 * c + k0 * s);
        k_cur[tid]       = kr0;
        k_cur[tid + 32u] = kr1;

        if ((h % gqa) == 0u) {
            uint dst_base = (kv_h * p.max_seq_len + cur_pos) * 64u;
            k_cache[dst_base + tid]       = kr0;
            k_cache[dst_base + tid + 32u] = kr1;
            v_cache[dst_base + tid]       = v_in[k_base + tid];
            v_cache[dst_base + tid + 32u] = v_in[k_base + tid + 32u];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale_log2 = p.scale * 1.4426950408889634f;
    const threadgroup half4* q4 = (const threadgroup half4*)q_rot;
    const device half4* kc4 = (const device half4*)(k_cache + kv_h * p.max_seq_len * 64u);
    const device half4* vc4 = (const device half4*)(v_cache + kv_h * p.max_seq_len * 64u);

    uint sub = lane >> 4u;
    uint slane = lane & 15u;
    uint wid = sg * 2u + sub;
    uint nworkers = nsg * 2u;
    float4 qr0 = float4(q4[slane]) * scale_log2;
    float4 or0 = float4(0.0f);
    float m_i = -INFINITY, l_i = 0.0f;

    uint step4 = nworkers * 4u;
    uint pos = wid;
    for (; pos + nworkers * 3u < cur_pos; pos += step4) {
        uint o0 = pos * 16u;
        uint o1 = (pos + nworkers) * 16u;
        uint o2 = (pos + nworkers * 2u) * 16u;
        uint o3 = (pos + nworkers * 3u) * 16u;
        float s0 = dot(qr0, float4(kc4[o0 + slane]));
        float s1 = dot(qr0, float4(kc4[o1 + slane]));
        float s2 = dot(qr0, float4(kc4[o2 + slane]));
        float s3 = dot(qr0, float4(kc4[o3 + slane]));
        s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 4); s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 1);
        s1 += simd_shuffle_xor(s1, 8); s1 += simd_shuffle_xor(s1, 4); s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 1);
        s2 += simd_shuffle_xor(s2, 8); s2 += simd_shuffle_xor(s2, 4); s2 += simd_shuffle_xor(s2, 2); s2 += simd_shuffle_xor(s2, 1);
        s3 += simd_shuffle_xor(s3, 8); s3 += simd_shuffle_xor(s3, 4); s3 += simd_shuffle_xor(s3, 2); s3 += simd_shuffle_xor(s3, 1);
        float m_new = max(m_i, max(max(s0, s1), max(s2, s3)));
        float alpha = fast::exp2(m_i - m_new);
        float b0 = fast::exp2(s0 - m_new), b1 = fast::exp2(s1 - m_new);
        float b2 = fast::exp2(s2 - m_new), b3 = fast::exp2(s3 - m_new);
        l_i = fma(l_i, alpha, (b0 + b1) + (b2 + b3));
        m_i = m_new;
        float4 va = fma(float4(b0), float4(vc4[o0 + slane]), float4(b1) * float4(vc4[o1 + slane]));
        va = fma(float4(b2), float4(vc4[o2 + slane]), va);
        va = fma(float4(b3), float4(vc4[o3 + slane]), va);
        or0 = fma(or0, float4(alpha), va);
    }
    for (; pos < cur_pos; pos += nworkers) {
        uint off = pos * 16u;
        float sc = dot(qr0, float4(kc4[off + slane]));
        sc += simd_shuffle_xor(sc, 8); sc += simd_shuffle_xor(sc, 4); sc += simd_shuffle_xor(sc, 2); sc += simd_shuffle_xor(sc, 1);
        float m_new = max(m_i, sc);
        float alpha = fast::exp2(m_i - m_new), beta = fast::exp2(sc - m_new);
        l_i = fma(l_i, alpha, beta); m_i = m_new;
        or0 = fma(or0, float4(alpha), float4(beta) * float4(vc4[off + slane]));
    }
    if (wid == 0u) {
        const threadgroup half4* kcur4 = (const threadgroup half4*)k_cur;
        const device half4* vcur4 = (const device half4*)(v_in + kv_h * 64u);
        float sc = dot(qr0, float4(kcur4[slane]));
        sc += simd_shuffle_xor(sc, 8); sc += simd_shuffle_xor(sc, 4); sc += simd_shuffle_xor(sc, 2); sc += simd_shuffle_xor(sc, 1);
        float m_new = max(m_i, sc);
        float alpha = fast::exp2(m_i - m_new), beta = fast::exp2(sc - m_new);
        l_i = fma(l_i, alpha, beta); m_i = m_new;
        or0 = fma(or0, float4(alpha), float4(beta) * float4(vcur4[slane]));
    }
    threadgroup float sm[16], sl[16];
    threadgroup float4 so0[16 * 16];
    if (slane == 0u) { sm[wid] = m_i; sl[wid] = l_i; }
    so0[wid * 16u + slane] = or0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float g_m = -INFINITY;
        for (uint s = 0u; s < nworkers; ++s) g_m = max(g_m, sm[s]);
        float g_l = 0.0f; float4 acc0 = float4(0.0f);
        for (uint s = 0u; s < nworkers; ++s) {
            if (sl[s] > 0.0f) {
                float w = fast::exp2(sm[s] - g_m);
                g_l = fma(sl[s], w, g_l);
                acc0 = fma(so0[s * 16u + slane], float4(w), acc0);
            }
        }
        ((device half4*)(out + h * 64u))[slane] = half4(acc0 / g_l);
    }
}

/// Dedicated zero-spill Fused RoPE(Q,K) + KV Write + 1-Pass FlashDecoding for head_dim <= 128 (3B!).
/// ZERO D64 branch and ZERO so1 SRAM (4 KB total) -> 0.58 ms across 36 layers on 3B!
kernel void sdpa_decode_1pass_rope(
    const device half* q_in          [[buffer(0)]],
    const device half* k_in          [[buffer(1)]],
    const device half* v_in          [[buffer(2)]],
    device half* k_cache             [[buffer(3)]],
    device half* v_cache             [[buffer(4)]],
    const device float* inv_freq     [[buffer(5)]],
    device half* out                 [[buffer(6)]],
    constant SdpaParams& p           [[buffer(7)]],
    uint h                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint nsg                         [[simdgroups_per_threadgroup]]
) {
    if (h >= p.n_heads) return;
    uint gqa = p.n_heads / p.n_kv_heads;
    uint kv_h = h / gqa;
    uint cur_pos = p.start_pos;
    uint half_dim = p.head_dim >> 1u;
    uint d4 = p.head_dim >> 2u;

    threadgroup half q_rot[128];
    threadgroup half k_cur[128];
    if (tid < half_dim) {
        float angle = float(cur_pos) * inv_freq[tid];
        float c = cos(angle), s = sin(angle);

        uint q_base = h * p.head_dim;
        float q0 = float(q_in[q_base + tid]), q1 = float(q_in[q_base + tid + half_dim]);
        q_rot[tid]            = half(q0 * c - q1 * s);
        q_rot[tid + half_dim] = half(q1 * c + q0 * s);

        uint k_base = kv_h * p.head_dim;
        float k0 = float(k_in[k_base + tid]), k1 = float(k_in[k_base + tid + half_dim]);
        half kr0 = half(k0 * c - k1 * s), kr1 = half(k1 * c + k0 * s);
        k_cur[tid]            = kr0;
        k_cur[tid + half_dim] = kr1;

        if ((h % gqa) == 0u) {
            uint dst_base = (kv_h * p.max_seq_len + cur_pos) * p.head_dim;
            k_cache[dst_base + tid]            = kr0;
            k_cache[dst_base + tid + half_dim] = kr1;
            v_cache[dst_base + tid]            = v_in[k_base + tid];
            v_cache[dst_base + tid + half_dim] = v_in[k_base + tid + half_dim];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale_log2 = p.scale * 1.4426950408889634f;
    const threadgroup half4* q4 = (const threadgroup half4*)q_rot;
    const device half4* kc4 = (const device half4*)(k_cache + kv_h * p.max_seq_len * p.head_dim);
    const device half4* vc4 = (const device half4*)(v_cache + kv_h * p.max_seq_len * p.head_dim);

    float4 qr0 = (lane < d4) ? float4(q4[lane]) * scale_log2 : float4(0.0f);
    float4 or0 = float4(0.0f);
    float m_i = -INFINITY, l_i = 0.0f;

    uint step4 = nsg * 4u;
    uint pos = sg;
    for (; pos + nsg * 3u < cur_pos; pos += step4) {
        uint o0 = pos * d4;
        uint o1 = (pos + nsg) * d4;
        uint o2 = (pos + nsg * 2u) * d4;
        uint o3 = (pos + nsg * 3u) * d4;
        float s0 = simd_sum(lane < d4 ? dot(qr0, float4(kc4[o0 + lane])) : 0.0f);
        float s1 = simd_sum(lane < d4 ? dot(qr0, float4(kc4[o1 + lane])) : 0.0f);
        float s2 = simd_sum(lane < d4 ? dot(qr0, float4(kc4[o2 + lane])) : 0.0f);
        float s3 = simd_sum(lane < d4 ? dot(qr0, float4(kc4[o3 + lane])) : 0.0f);

        float m_new = max(m_i, max(max(s0, s1), max(s2, s3)));
        float alpha = fast::exp2(m_i - m_new);
        float b0 = fast::exp2(s0 - m_new), b1 = fast::exp2(s1 - m_new);
        float b2 = fast::exp2(s2 - m_new), b3 = fast::exp2(s3 - m_new);
        l_i = fma(l_i, alpha, (b0 + b1) + (b2 + b3));
        m_i = m_new;

        if (lane < d4) {
            float4 v_acc = fma(float4(b0), float4(vc4[o0 + lane]), float4(b1) * float4(vc4[o1 + lane]));
            v_acc = fma(float4(b2), float4(vc4[o2 + lane]), v_acc);
            v_acc = fma(float4(b3), float4(vc4[o3 + lane]), v_acc);
            or0 = fma(or0, float4(alpha), v_acc);
        }
    }
    for (; pos < cur_pos; pos += nsg) {
        uint off = pos * d4;
        float sc = simd_sum(lane < d4 ? dot(qr0, float4(kc4[off + lane])) : 0.0f);
        float m_new = max(m_i, sc);
        float alpha = fast::exp2(m_i - m_new), beta = fast::exp2(sc - m_new);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;
        if (lane < d4) or0 = fma(or0, float4(alpha), float4(beta) * float4(vc4[off + lane]));
    }
    if (sg == 0u) {
        const threadgroup half4* kcur4 = (const threadgroup half4*)k_cur;
        const device half4* vcur4 = (const device half4*)(v_in + kv_h * p.head_dim);
        float sc = simd_sum(lane < d4 ? dot(qr0, float4(kcur4[lane])) : 0.0f);
        float m_new = max(m_i, sc);
        float alpha = fast::exp2(m_i - m_new), beta = fast::exp2(sc - m_new);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;
        if (lane < d4) or0 = fma(or0, float4(alpha), float4(beta) * float4(vcur4[lane]));
    }

    threadgroup float sm[8], sl[8];
    threadgroup float4 so0[8 * 32];
    if (lane == 0u) { sm[sg] = m_i; sl[sg] = l_i; }
    if (lane < d4) so0[sg * 32u + lane] = or0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_m = -INFINITY;
        for (uint s = 0u; s < nsg; ++s) g_m = max(g_m, sm[s]);
        float g_l = 0.0f;
        float4 acc0 = float4(0.0f);
        for (uint s = 0u; s < nsg; ++s) {
            if (sl[s] > 0.0f) {
                float w = fast::exp2(sm[s] - g_m);
                g_l = fma(sl[s], w, g_l);
                if (lane < d4) acc0 = fma(so0[s * 32u + lane], float4(w), acc0);
            }
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device half4* out4 = (device half4*)(out + h * p.head_dim);
        if (lane < d4) out4[lane] = half4(acc0 * inv_l);
    }
}

// Fused Per-Head QK-RMSNorm + RoPE + KV Cache Write + Single-Pass Decode SDPA (head_dim == 128, ctx <= 1024).
// Collapses Q-norm, K-norm, RoPE, KV write, and SDPA into ONE single Metal dispatch!
kernel void sdpa_decode_1pass_qk_norm_rope_d128(
    const device half* q_in          [[buffer(0)]],
    const device half* k_in          [[buffer(1)]],
    const device half* v_in          [[buffer(2)]],
    const device float* q_norm_w     [[buffer(3)]],
    const device float* k_norm_w     [[buffer(4)]],
    device half* k_cache             [[buffer(5)]],
    device half* v_cache             [[buffer(6)]],
    const device float* inv_freq     [[buffer(7)]],
    device half* out                 [[buffer(8)]],
    constant SdpaParams& p           [[buffer(9)]],
    constant float& eps              [[buffer(10)]],
    uint h                           [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint nsg                         [[simdgroups_per_threadgroup]]
) {
    if (h >= p.n_heads) return;
    uint gqa = p.n_heads / p.n_kv_heads;
    uint kv_h = h / gqa;
    uint cur_pos = p.start_pos;

    threadgroup half q_rot[128];
    threadgroup half k_cur[128];

    if (sg == 0u) {
        uint i0 = lane;
        uint i1 = lane + 32u;
        float ang0 = float(cur_pos) * inv_freq[i0];
        float ang1 = float(cur_pos) * inv_freq[i1];
        float c0 = cos(ang0), s0 = sin(ang0);
        float c1 = cos(ang1), s1 = sin(ang1);

        uint q_base = h * 128u;
        float q0a = float(q_in[q_base + i0]);
        float q1a = float(q_in[q_base + i0 + 64u]);
        float q0b = float(q_in[q_base + i1]);
        float q1b = float(q_in[q_base + i1 + 64u]);
        float ss = simd_sum(fma(q0a, q0a, fma(q1a, q1a, fma(q0b, q0b, q1b * q1b))));
        float inv_rms = rsqrt(ss * (1.0f / 128.0f) + eps);

        q0a *= inv_rms * q_norm_w[i0];
        q1a *= inv_rms * q_norm_w[i0 + 64u];
        q0b *= inv_rms * q_norm_w[i1];
        q1b *= inv_rms * q_norm_w[i1 + 64u];

        q_rot[i0]       = half(q0a * c0 - q1a * s0);
        q_rot[i0 + 64u] = half(q1a * c0 + q0a * s0);
        q_rot[i1]       = half(q0b * c1 - q1b * s1);
        q_rot[i1 + 64u] = half(q1b * c1 + q0b * s1);
    } else if (sg == 1u) {
        uint i0 = lane;
        uint i1 = lane + 32u;
        float ang0 = float(cur_pos) * inv_freq[i0];
        float ang1 = float(cur_pos) * inv_freq[i1];
        float c0 = cos(ang0), s0 = sin(ang0);
        float c1 = cos(ang1), s1 = sin(ang1);

        uint k_base = kv_h * 128u;
        float k0a = float(k_in[k_base + i0]);
        float k1a = float(k_in[k_base + i0 + 64u]);
        float k0b = float(k_in[k_base + i1]);
        float k1b = float(k_in[k_base + i1 + 64u]);
        float ss = simd_sum(fma(k0a, k0a, fma(k1a, k1a, fma(k0b, k0b, k1b * k1b))));
        float inv_rms = rsqrt(ss * (1.0f / 128.0f) + eps);

        k0a *= inv_rms * k_norm_w[i0];
        k1a *= inv_rms * k_norm_w[i0 + 64u];
        k0b *= inv_rms * k_norm_w[i1];
        k1b *= inv_rms * k_norm_w[i1 + 64u];

        half kr0a = half(k0a * c0 - k1a * s0);
        half kr1a = half(k1a * c0 + k0a * s0);
        half kr0b = half(k0b * c1 - k1b * s1);
        half kr1b = half(k1b * c1 + k0b * s1);
        k_cur[i0]       = kr0a;
        k_cur[i0 + 64u] = kr1a;
        k_cur[i1]       = kr0b;
        k_cur[i1 + 64u] = kr1b;

        if ((h % gqa) == 0u) {
            uint dst_base = (kv_h * p.max_seq_len + cur_pos) * 128u;
            k_cache[dst_base + i0]       = kr0a;
            k_cache[dst_base + i0 + 64u] = kr1a;
            k_cache[dst_base + i1]       = kr0b;
            k_cache[dst_base + i1 + 64u] = kr1b;
            v_cache[dst_base + i0]       = v_in[k_base + i0];
            v_cache[dst_base + i0 + 64u] = v_in[k_base + i0 + 64u];
            v_cache[dst_base + i1]       = v_in[k_base + i1];
            v_cache[dst_base + i1 + 64u] = v_in[k_base + i1 + 64u];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale_log2 = p.scale * 1.4426950408889634f;
    const threadgroup half4* q4 = (const threadgroup half4*)q_rot;
    const device half4* kc4 = (const device half4*)(k_cache + kv_h * p.max_seq_len * 128u);
    const device half4* vc4 = (const device half4*)(v_cache + kv_h * p.max_seq_len * 128u);

    float4 qr0 = float4(q4[lane]) * scale_log2;
    float4 or0 = float4(0.0f);
    float m_i = -INFINITY, l_i = 0.0f;

    uint step4 = nsg * 4u;
    uint pos = sg;
    for (; pos + nsg * 3u < cur_pos; pos += step4) {
        uint o0 = pos * 32u;
        uint o1 = (pos + nsg) * 32u;
        uint o2 = (pos + nsg * 2u) * 32u;
        uint o3 = (pos + nsg * 3u) * 32u;
        float s0 = simd_sum(dot(qr0, float4(kc4[o0 + lane])));
        float s1 = simd_sum(dot(qr0, float4(kc4[o1 + lane])));
        float s2 = simd_sum(dot(qr0, float4(kc4[o2 + lane])));
        float s3 = simd_sum(dot(qr0, float4(kc4[o3 + lane])));

        float m_new = max(m_i, max(max(s0, s1), max(s2, s3)));
        float alpha = fast::exp2(m_i - m_new);
        float b0 = fast::exp2(s0 - m_new), b1 = fast::exp2(s1 - m_new);
        float b2 = fast::exp2(s2 - m_new), b3 = fast::exp2(s3 - m_new);
        l_i = fma(l_i, alpha, (b0 + b1) + (b2 + b3));
        m_i = m_new;

        float4 v_acc = fma(float4(b0), float4(vc4[o0 + lane]), float4(b1) * float4(vc4[o1 + lane]));
        v_acc = fma(float4(b2), float4(vc4[o2 + lane]), v_acc);
        v_acc = fma(float4(b3), float4(vc4[o3 + lane]), v_acc);
        or0 = fma(or0, float4(alpha), v_acc);
    }
    for (; pos < cur_pos; pos += nsg) {
        uint off = pos * 32u;
        float sc = simd_sum(dot(qr0, float4(kc4[off + lane])));
        float m_new = max(m_i, sc);
        float alpha = fast::exp2(m_i - m_new), beta = fast::exp2(sc - m_new);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;
        or0 = fma(or0, float4(alpha), float4(beta) * float4(vc4[off + lane]));
    }
    if (sg == 0u) {
        const threadgroup half4* kcur4 = (const threadgroup half4*)k_cur;
        const device half4* vcur4 = (const device half4*)(v_in + kv_h * 128u);
        float sc = simd_sum(dot(qr0, float4(kcur4[lane])));
        float m_new = max(m_i, sc);
        float alpha = fast::exp2(m_i - m_new), beta = fast::exp2(sc - m_new);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;
        or0 = fma(or0, float4(alpha), float4(beta) * float4(vcur4[lane]));
    }

    threadgroup float sm[8], sl[8];
    threadgroup float4 so0[8 * 32];
    if (lane == 0u) { sm[sg] = m_i; sl[sg] = l_i; }
    so0[sg * 32u + lane] = or0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_m = -INFINITY;
        for (uint s = 0u; s < nsg; ++s) g_m = max(g_m, sm[s]);
        float g_l = 0.0f;
        float4 acc0 = float4(0.0f);
        for (uint s = 0u; s < nsg; ++s) {
            if (sl[s] > 0.0f) {
                float w = fast::exp2(sm[s] - g_m);
                g_l = fma(sl[s], w, g_l);
                acc0 = fma(so0[s * 32u + lane], float4(w), acc0);
            }
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device half4* out4 = (device half4*)(out + h * 128u);
        out4[lane] = half4(acc0 * inv_l);
    }
}

// ============================================================================
// Paged KV Cache & Continuous Batching Kernels (KV_BLOCK_SIZE = 16)
// Pool layout: [num_blocks, n_kv_heads, 16, head_dim] (F16)
// ============================================================================

struct PagedRopeWriteParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint n_tokens;
    uint has_qk_norm;
    float eps;
};

// Grid: (n_heads + n_kv_heads, n_tokens, 1), Threads: (32, 1, 1)
kernel void paged_rope_qk_and_kv_write(
    device half* q_io                 [[buffer(0)]],
    const device half* k_in           [[buffer(1)]],
    const device half* v_in           [[buffer(2)]],
    const device float* q_norm_w      [[buffer(3)]],
    const device float* k_norm_w      [[buffer(4)]],
    device half* k_pool               [[buffer(5)]],
    device half* v_pool               [[buffer(6)]],
    const device float* inv_freq      [[buffer(7)]],
    const device uint* positions      [[buffer(8)]],
    const device uint* slot_mapping   [[buffer(9)]],
    constant PagedRopeWriteParams& p  [[buffer(10)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= (p.n_heads + p.n_kv_heads) || t >= p.n_tokens) return;

    uint pos = positions[t];
    uint half_dim = p.head_dim >> 1u;

    if (h < p.n_heads) {
        uint base = (t * p.n_heads + h) * p.head_dim;
        float inv_rms = 1.0f;
        if (p.has_qk_norm != 0u) {
            float ss = 0.0f;
            for (uint i = lane; i < half_dim; i += 32u) {
                float a = float(q_io[base + i]);
                float b = float(q_io[base + i + half_dim]);
                ss = fma(a, a, fma(b, b, ss));
            }
            inv_rms = rsqrt(simd_sum(ss) / float(p.head_dim) + p.eps);
        }
        for (uint i = lane; i < half_dim; i += 32u) {
            float x0 = float(q_io[base + i]);
            float x1 = float(q_io[base + i + half_dim]);
            if (p.has_qk_norm != 0u) {
                x0 *= inv_rms * q_norm_w[i];
                x1 *= inv_rms * q_norm_w[i + half_dim];
            }
            float ang = float(pos) * inv_freq[i];
            float c = cos(ang), s = sin(ang);
            q_io[base + i]            = half(x0 * c - x1 * s);
            q_io[base + i + half_dim] = half(x1 * c + x0 * s);
        }
    } else {
        uint kh = h - p.n_heads;
        uint src_base = (t * p.n_kv_heads + kh) * p.head_dim;
        uint slot = slot_mapping[t];
        uint blk = slot >> 4u;
        uint blk_off = slot & 15u;
        uint dst_base = ((blk * p.n_kv_heads + kh) * 16u + blk_off) * p.head_dim;

        float inv_rms = 1.0f;
        if (p.has_qk_norm != 0u) {
            float ss = 0.0f;
            for (uint i = lane; i < half_dim; i += 32u) {
                float a = float(k_in[src_base + i]);
                float b = float(k_in[src_base + i + half_dim]);
                ss = fma(a, a, fma(b, b, ss));
            }
            inv_rms = rsqrt(simd_sum(ss) / float(p.head_dim) + p.eps);
        }
        for (uint i = lane; i < half_dim; i += 32u) {
            float k0 = float(k_in[src_base + i]);
            float k1 = float(k_in[src_base + i + half_dim]);
            if (p.has_qk_norm != 0u) {
                k0 *= inv_rms * k_norm_w[i];
                k1 *= inv_rms * k_norm_w[i + half_dim];
            }
            float ang = float(pos) * inv_freq[i];
            float c = cos(ang), s = sin(ang);
            k_pool[dst_base + i]            = half(k0 * c - k1 * s);
            k_pool[dst_base + i + half_dim] = half(k1 * c + k0 * s);
            v_pool[dst_base + i]            = v_in[src_base + i];
            v_pool[dst_base + i + half_dim] = v_in[src_base + i + half_dim];
        }
    }
}

struct PagedSdpaParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint batch_or_seq;
    uint max_blocks_per_seq;
    uint start_pos; // used only by prefill
    float scale;
};

inline void sdpa_paged_single_query(
    const device half* q_vec,
    const device half* k_pool,
    const device half* v_pool,
    const device uint* block_table,
    uint ctx_len,
    uint kv_h,
    uint n_kv_heads,
    uint head_dim,
    float scale,
    device half* out_vec,
    threadgroup float* sm,
    threadgroup float* sl,
    threadgroup float4* so0,
    uint lane,
    uint sg,
    uint nsg
) {
    uint d4 = head_dim >> 2u;
    float scale_log2 = scale * 1.4426950408889634f;
    const device half4* q4 = (const device half4*)q_vec;
    const device half4* kp4 = (const device half4*)k_pool;
    const device half4* vp4 = (const device half4*)v_pool;

    float4 qr0 = (lane < d4) ? float4(q4[lane]) * scale_log2 : float4(0.0f);
    float4 or0 = float4(0.0f);
    float m_i = -INFINITY, l_i = 0.0f;

    uint block_stride_d4 = n_kv_heads * 16u * d4;
    uint head_stride_d4 = 16u * d4;

    for (uint pos = sg; pos < ctx_len; pos += nsg) {
        uint blk = block_table[pos >> 4u];
        uint slot = pos & 15u;
        uint off = blk * block_stride_d4 + kv_h * head_stride_d4 + slot * d4;
        float sc = simd_sum(lane < d4 ? dot(qr0, float4(kp4[off + lane])) : 0.0f);
        float m_new = max(m_i, sc);
        float alpha = fast::exp2(m_i - m_new);
        float beta = fast::exp2(sc - m_new);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;
        if (lane < d4) {
            or0 = fma(or0, float4(alpha), float4(beta) * float4(vp4[off + lane]));
        }
    }

    if (lane == 0u) {
        sm[sg] = m_i;
        sl[sg] = l_i;
    }
    if (lane < d4) {
        so0[sg * 32u + lane] = or0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_m = -INFINITY;
        for (uint s = 0u; s < nsg; ++s) g_m = max(g_m, sm[s]);
        float g_l = 0.0f;
        float4 acc0 = float4(0.0f);
        for (uint s = 0u; s < nsg; ++s) {
            if (sl[s] > 0.0f) {
                float w = fast::exp2(sm[s] - g_m);
                g_l = fma(sl[s], w, g_l);
                if (lane < d4) acc0 = fma(so0[s * 32u + lane], float4(w), acc0);
            }
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device half4* out4 = (device half4*)out_vec;
        if (lane < d4) out4[lane] = half4(acc0 * inv_l);
    }
}

// Batched Paged Decode SDPA: Grid = (n_heads, B, 1), Threads = (256, 1, 1)
kernel void sdpa_decode_paged_batch(
    const device half* q              [[buffer(0)]],
    const device half* k_pool         [[buffer(1)]],
    const device half* v_pool         [[buffer(2)]],
    const device uint* block_tables   [[buffer(3)]],
    const device uint* context_lens   [[buffer(4)]],
    device half* out                  [[buffer(5)]],
    constant PagedSdpaParams& p       [[buffer(6)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint nsg                          [[simdgroups_per_threadgroup]]
) {
    uint h = tgid.x;
    uint b = tgid.y;
    if (h >= p.n_heads || b >= p.batch_or_seq) return;
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint ctx_len = context_lens[b];

    threadgroup float sm[8], sl[8];
    threadgroup float4 so0[8 * 32];
    sdpa_paged_single_query(
        q + (b * p.n_heads + h) * p.head_dim,
        k_pool,
        v_pool,
        block_tables + b * p.max_blocks_per_seq,
        ctx_len,
        kv_h,
        p.n_kv_heads,
        p.head_dim,
        p.scale,
        out + (b * p.n_heads + h) * p.head_dim,
        sm, sl, so0, lane, sg, nsg
    );
}

// Paged Causal Prefill SDPA (1 sequence of seq_len tokens): Grid = (n_heads, seq_len, 1), Threads = (256, 1, 1)
kernel void sdpa_prefill_paged_causal(
    const device half* q              [[buffer(0)]],
    const device half* k_pool         [[buffer(1)]],
    const device half* v_pool         [[buffer(2)]],
    const device uint* block_table    [[buffer(3)]],
    device half* out                  [[buffer(4)]],
    constant PagedSdpaParams& p       [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint nsg                          [[simdgroups_per_threadgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.batch_or_seq) return;
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint ctx_len = p.start_pos + t + 1u;

    threadgroup float sm[8], sl[8];
    threadgroup float4 so0[8 * 32];
    sdpa_paged_single_query(
        q + (t * p.n_heads + h) * p.head_dim,
        k_pool,
        v_pool,
        block_table,
        ctx_len,
        kv_h,
        p.n_kv_heads,
        p.head_dim,
        p.scale,
        out + (t * p.n_heads + h) * p.head_dim,
        sm, sl, so0, lane, sg, nsg
    );
}

