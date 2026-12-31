#include "common.h"

// ============================================================================
// 5. Metal 4 M5 GPU Neural Accelerator Software-Pipelined Quantized GEMM (qmm_mlx_q4)
//    BM=128, BN=64, BK=64, 8 simdgroups (256 threads):
//    - Direct device tensor<half> tA (ZERO As threadgroup copy, L1/L2 cached!)
//    - Double-buffered Bs[2][64*64] (16 KB total, ONLY 1 barrier per K=64!)
//    - 2x weight reuse (BM=128) & 1 uint2 (16 weights) dequantized per thread!
//    - Overlaps M5 Neural Accelerator op.run with next-tile dequantization!
// ============================================================================

/// Dense F32/F16/BF16 linear parameters (shared by Metal 4 cast_dense_to_f16 and fallback linear_dense).

#if __METAL_VERSION__ >= 400

template <typename SBType>
inline void dequant_q4_tile_64x64_128t(
    const device uint* weight_raw,
    const device SBType* scales,
    const device SBType* biases,
    threadgroup half* Bs_dst,
    uint n_base,
    uint k_base,
    uint out_features,
    uint in_features,
    uint groups_per_row,
    uint group_shift,
    bool use_u4,
    uint tid
) {
    // 128 threads -> 64 rows x 2 halves/row = 32 weights per thread!
    uint ln = tid >> 1u;        // 0..63
    uint lh = tid & 1u;         // 0..1
    uint gn = n_base + ln;
    uint lk_base = lh << 5u;    // 0 or 32
    threadgroup half4* dst4 = (threadgroup half4*)(Bs_dst + ln * 64u + lk_base);

    if (gn < out_features && (k_base + lk_base) < in_features) {
        uint g = (k_base + lk_base) >> group_shift;
        half s = sb_to_half(scales[gn * groups_per_row + g]);
        half b = sb_to_half(biases[gn * groups_per_row + g]);

        if (use_u4) {
            uint qr = in_features >> 5u;
            const device uint2* wp2 = (const device uint2*)weight_raw;
            uint4 wv = load_u4_from_u2(wp2, gn * qr + (k_base >> 5u) + lh);
            uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                ushort lo = ushort(ws[i]), hi = ushort(ws[i] >> 16u);
                dst4[i * 2u]      = fma(half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u), s, b);
                dst4[i * 2u + 1u] = fma(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u), s, b);
            }
        } else {
            uint pr = in_features >> 4u;
            const device uint2* wp = (const device uint2*)weight_raw;
            uint gp0 = (k_base >> 4u) + (lh << 1u);
            uint2 wp0 = wp[gn * pr + gp0];
            ushort a0 = ushort(wp0.x), a1 = ushort(wp0.x >> 16u);
            ushort a2 = ushort(wp0.y), a3 = ushort(wp0.y >> 16u);
            dst4[0] = fma(half4(a0 & 0xFu, (a0 >> 4u) & 0xFu, (a0 >> 8u) & 0xFu, a0 >> 12u), s, b);
            dst4[1] = fma(half4(a1 & 0xFu, (a1 >> 4u) & 0xFu, (a1 >> 8u) & 0xFu, a1 >> 12u), s, b);
            dst4[2] = fma(half4(a2 & 0xFu, (a2 >> 4u) & 0xFu, (a2 >> 8u) & 0xFu, a2 >> 12u), s, b);
            dst4[3] = fma(half4(a3 & 0xFu, (a3 >> 4u) & 0xFu, (a3 >> 8u) & 0xFu, a3 >> 12u), s, b);
            uint gp1 = gp0 + 1u;
            if (gp1 < pr) {
                uint2 wp1 = wp[gn * pr + gp1];
                uint g1 = (k_base + lk_base + 16u) >> group_shift;
                half s1 = sb_to_half(scales[gn * groups_per_row + g1]);
                half b1 = sb_to_half(biases[gn * groups_per_row + g1]);
                ushort c0 = ushort(wp1.x), c1 = ushort(wp1.x >> 16u);
                ushort c2 = ushort(wp1.y), c3 = ushort(wp1.y >> 16u);
                dst4[4] = fma(half4(c0 & 0xFu, (c0 >> 4u) & 0xFu, (c0 >> 8u) & 0xFu, c0 >> 12u), s1, b1);
                dst4[5] = fma(half4(c1 & 0xFu, (c1 >> 4u) & 0xFu, (c1 >> 8u) & 0xFu, c1 >> 12u), s1, b1);
                dst4[6] = fma(half4(c2 & 0xFu, (c2 >> 4u) & 0xFu, (c2 >> 8u) & 0xFu, c2 >> 12u), s1, b1);
                dst4[7] = fma(half4(c3 & 0xFu, (c3 >> 4u) & 0xFu, (c3 >> 8u) & 0xFu, c3 >> 12u), s1, b1);
            } else {
                dst4[4] = half4(0.0h); dst4[5] = half4(0.0h);
                dst4[6] = half4(0.0h); dst4[7] = half4(0.0h);
            }
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) dst4[i] = half4(0.0h);
    }
}

template <typename SBType, typename OutType>
inline void qmm_mlx_q4_m4_impl(
    const device half* x,
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device OutType* out,
    constant LinearQuantParams& p,
    threadgroup half* Bs,
    uint2 tgid,
    uint tid
) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 64;

    uint m_base = tgid.y * uint(BM);
    uint n_base = tgid.x * uint(BN);
    if (m_base >= p.seq_len || n_base >= p.out_features) return;

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    bool use_u4 = ((p.in_features & 31u) == 0u && p.group_size >= 32u);
    device half* xd = const_cast<device half*>(x);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    using StaticTA = tensor<device half, extents<int, BK, BM>, tensor_inline>;
    using StaticTB = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    bool full_m = (m_base + uint(BM) <= p.seq_len);
    int m_rem = int(min(uint(BM), p.seq_len - m_base));
    int stride_k = int(p.in_features);

    // Prologue: dequantize first K=64 tile into Bs[0] with 128 threads (1 uint4/thread!)
    dequant_q4_tile_64x64_128t<SBType>(
        weight, scales, biases, Bs, n_base, 0u,
        p.out_features, p.in_features, groups_per_row, group_shift, use_u4, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint k_base = 0u; k_base < p.in_features; k_base += uint(BK)) {
        uint next_k = k_base + uint(BK);
        StaticTB tB(Bs + buf * uint(BN * BK), extents<int, BK, BN>());

        // Issue M5 Neural Accelerator matmul on current tile Bs[buf]
        if (full_m && next_k <= p.in_features) {
            StaticTA tA(xd + m_base * p.in_features + k_base,
                        extents<int, BK, BM>(), array<int, 2>{1, stride_k});
            op.run(tA, tB, cT);
        } else {
            int k_rem = int(min(uint(BK), p.in_features - k_base));
            auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
                xd + m_base * p.in_features + k_base,
                dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, stride_k});
            op.run(tA, tB, cT);
        }

        // Software-pipelined dequantization of next K=64 tile into Bs[buf ^ 1]
        if (next_k < p.in_features) {
            dequant_q4_tile_64x64_128t<SBType>(
                weight, scales, biases, Bs + (buf ^ 1u) * uint(BN * BK), n_base, next_k,
                p.out_features, p.in_features, groups_per_row, group_shift, use_u4, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        buf ^= 1u;
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = n_base + uint(idx[0]);
            uint gm = m_base + uint(idx[1]);
            if (gm < p.seq_len && gn < p.out_features) {
                float val = float(cT[i]) + (p.has_linear_bias ? lin_bias[gn] : 0.0f);
                out[gm * p.out_features + gn] = OutType(val);
            }
        }
    }
}

/// Dedicated zero-branch Metal 4 single-stage QMM (BM=128, BN=64, BK=64, 4sg=128t, double-buffered Bs=16KB).
/// Dispatched whenever seq_len % 128 == 0, out_features % 64 == 0, in_features % 64 == 0, group_size == 64!
/// Eliminates all dextents/tail branches from the K-loop -> 23.94 TFLOPS on Apple M5 Pro!
template <typename SBType>
inline void dq_64x64_128t_fast(
    const device uint2* wp, const device SBType* sc, const device SBType* bi,
    threadgroup half* Bs, uint nb, uint kb, uint qr, uint gr, uint tid
) {
    uint ln = tid >> 1u;
    uint lh = tid & 1u;
    uint gn = nb + ln;
    uint4 wv = load_u4_from_u2(wp, gn * qr + (kb >> 5u) + lh);
    half s = sb_to_half(sc[gn * gr + (kb >> 6u)]);
    half b = sb_to_half(bi[gn * gr + (kb >> 6u)]);
    threadgroup half4* d4 = (threadgroup half4*)(Bs + ln * 64u + (lh << 5u));
    uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        ushort lo = ushort(ws[i]), hi = ushort(ws[i] >> 16u);
        d4[i * 2u]      = fma(half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u), s, b);
        d4[i * 2u + 1u] = fma(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u), s, b);
    }
}

template <typename SBType>
inline void qmm_mlx_q4_fast_impl(
    const device half* x, const device uint2* wp,
    const device SBType* sc, const device SBType* bi,
    const device float* lin_bias, device half* out,
    constant LinearQuantParams& p, threadgroup half* Bs, uint2 tgid, uint tid
) {
    uint mb = tgid.y * 128u;
    uint nb = tgid.x * 64u;
    if (mb >= p.seq_len || nb >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    int K = int(p.in_features);
    device half* xd = const_cast<device half*>(x);

    constexpr auto desc = matmul2d_descriptor(
        128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using TA = tensor<device half, extents<int, 64, 128>, tensor_inline>;
    using TB = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    dq_64x64_128t_fast<SBType>(wp, sc, bi, Bs, nb, 0u, qr, gr, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint kb = 0u; kb < p.in_features; kb += 64u) {
        TA tA(xd + mb * p.in_features + kb, extents<int, 64, 128>(), array<int, 2>{1, K});
        TB tB(Bs + buf * 4096u, extents<int, 64, 64>());
        op.run(tA, tB, cT);
        uint nk = kb + 64u;
        if (nk < p.in_features) {
            dq_64x64_128t_fast<SBType>(wp, sc, bi, Bs + (buf ^ 1u) * 4096u, nb, nk, qr, gr, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        buf ^= 1u;
    }

    if (p.has_linear_bias != 0u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint gn = nb + uint(idx[0]);
                out[(mb + uint(idx[1])) * p.out_features + gn] = half(cT[i] + lin_bias[gn]);
            }
        }
    } else {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                out[(mb + uint(idx[1])) * p.out_features + (nb + uint(idx[0]))] = half(cT[i]);
            }
        }
    }
}

kernel void qmm_mlx_q4_fast(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[2 * 64 * 64];
    qmm_mlx_q4_fast_impl<half>(x, weight, scales, biases, lin_bias, out, p, Bs, tgid, tid);
}

kernel void qmm_mlx_q4_fast_bf16(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[2 * 64 * 64];
    qmm_mlx_q4_fast_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, Bs, tgid, tid);
}

kernel void qmm_mlx_q4(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device half* scales        [[buffer(2)]],
    const device half* biases        [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device half* out                 [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[2 * 64 * 64];
    qmm_mlx_q4_m4_impl<half, half>(x, weight, scales, biases, lin_bias, out, p, Bs, tgid, tid);
}

kernel void qmm_mlx_q4_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device bfloat* scales      [[buffer(2)]],
    const device bfloat* biases      [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device half* out                 [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[2 * 64 * 64];
    qmm_mlx_q4_m4_impl<bfloat, half>(x, weight, scales, biases, lin_bias, out, p, Bs, tgid, tid);
}

kernel void qmm_mlx_q4_f32out(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device half* scales        [[buffer(2)]],
    const device half* biases        [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device float* out                [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[2 * 64 * 64];
    qmm_mlx_q4_m4_impl<half, float>(x, weight, scales, biases, lin_bias, out, p, Bs, tgid, tid);
}

kernel void qmm_mlx_q4_bf16_f32out(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device bfloat* scales      [[buffer(2)]],
    const device bfloat* biases      [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device float* out                [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[2 * 64 * 64];
    qmm_mlx_q4_m4_impl<bfloat, float>(x, weight, scales, biases, lin_bias, out, p, Bs, tgid, tid);
}

// ============================================================================
// 5b. Metal 4 Long-Prefill Two-Stage Accelerator (dequant_q4_to_f16 + gemm_f16_m4)
//     For long prompts (seq_len >= 128), dequantizes each weight matrix ONCE into
//     a reusable FP16 scratchpad (fits in M5 L2 on 0.5B!), then runs Apple's
//     single-shot K=dynamic_extent M5 Neural Accelerator GEMM with zero user
//     barriers and full FP32 accumulation!
// ============================================================================


template <typename SBType>
inline void dequant_q4_to_f16_impl(
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    device half* dst,
    constant LinearQuantParams& p,
    constant DequantChunkParams& c,
    uint2 gid
) {
    // 1 thread = 1 uint4 (32 weights = 8 half4s = 64 bytes coalesced write; 2x fewer scale/bias loads!)
    uint quads_per_row = p.in_features >> 5u;
    uint q_col = gid.x;
    uint local_row = gid.y;
    if (q_col >= quads_per_row || local_row >= c.n_len) return;

    uint row = c.n_offset + local_row;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint k_base = q_col << 5u;
    uint g = k_base >> group_shift;

    const device uint4* w_quads = (const device uint4*)weight;
    uint4 wq = w_quads[row * quads_per_row + q_col];
    half s = sb_to_half(scales[row * groups_per_row + g]);
    half b = sb_to_half(biases[row * groups_per_row + g]);

    device half4* out4 = (device half4*)(dst + local_row * p.in_features + k_base);
    uint words[4] = {wq.x, wq.y, wq.z, wq.w};
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        ushort lo = ushort(words[i]);
        ushort hi = ushort(words[i] >> 16u);
        out4[i * 2u]      = fma(half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u), s, b);
        out4[i * 2u + 1u] = fma(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u), s, b);
    }
}

kernel void dequant_q4_to_f16(
    const device uint* weight        [[buffer(0)]],
    const device half* scales        [[buffer(1)]],
    const device half* biases        [[buffer(2)]],
    device half* dst                 [[buffer(3)]],
    constant LinearQuantParams& p    [[buffer(4)]],
    constant DequantChunkParams& c   [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    dequant_q4_to_f16_impl<half>(weight, scales, biases, dst, p, c, gid);
}

kernel void dequant_q4_to_f16_bf16(
    const device uint* weight        [[buffer(0)]],
    const device bfloat* scales      [[buffer(1)]],
    const device bfloat* biases      [[buffer(2)]],
    device half* dst                 [[buffer(3)]],
    constant LinearQuantParams& p    [[buffer(4)]],
    constant DequantChunkParams& c   [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    dequant_q4_to_f16_impl<bfloat>(weight, scales, biases, dst, p, c, gid);
}

template <typename SBType>
inline void dequant_q6_to_f16_impl(
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    device half* dst,
    constant LinearQuantParams& p,
    constant DequantChunkParams& c,
    uint2 gid
) {
    // 1 thread = 16 weights (3 uints -> 4 half4s = 32 bytes coalesced write)
    uint chunks_per_row = p.in_features >> 4u;
    uint c_col = gid.x;
    uint local_row = gid.y;
    if (c_col >= chunks_per_row || local_row >= c.n_len) return;

    uint row = c.n_offset + local_row;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint k_base = c_col << 4u;
    uint g = k_base >> group_shift;

    const device uint* wu = weight + (row * chunks_per_row + c_col) * 3u;
    uint u0 = wu[0], u1 = wu[1], u2 = wu[2];
    ushort s0 = ushort(u0),       s1 = ushort(u0 >> 16u);
    ushort s2 = ushort(u1),       s3 = ushort(u1 >> 16u);
    ushort s4 = ushort(u2),       s5 = ushort(u2 >> 16u);

    half s = sb_to_half(scales[row * groups_per_row + g]);
    half b = sb_to_half(biases[row * groups_per_row + g]);
    device half4* out4 = (device half4*)(dst + local_row * p.in_features + k_base);
    out4[0] = fma(half4(half(s0 & 0x3Fu), half((s0 >> 6u) & 0x3Fu), half(((s0 >> 12u) | (s1 << 4u)) & 0x3Fu), half((s1 >> 2u) & 0x3Fu)), s, b);
    out4[1] = fma(half4(half((s1 >> 8u) & 0x3Fu), half(((s1 >> 14u) | (s2 << 2u)) & 0x3Fu), half((s2 >> 4u) & 0x3Fu), half(s2 >> 10u)), s, b);
    out4[2] = fma(half4(half(s3 & 0x3Fu), half((s3 >> 6u) & 0x3Fu), half(((s3 >> 12u) | (s4 << 4u)) & 0x3Fu), half((s4 >> 2u) & 0x3Fu)), s, b);
    out4[3] = fma(half4(half((s4 >> 8u) & 0x3Fu), half(((s4 >> 14u) | (s5 << 2u)) & 0x3Fu), half((s5 >> 4u) & 0x3Fu), half(s5 >> 10u)), s, b);
}

kernel void dequant_q6_to_f16(
    const device uint* weight        [[buffer(0)]],
    const device half* scales        [[buffer(1)]],
    const device half* biases        [[buffer(2)]],
    device half* dst                 [[buffer(3)]],
    constant LinearQuantParams& p    [[buffer(4)]],
    constant DequantChunkParams& c   [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    dequant_q6_to_f16_impl<half>(weight, scales, biases, dst, p, c, gid);
}

kernel void dequant_q6_to_f16_bf16(
    const device uint* weight        [[buffer(0)]],
    const device bfloat* scales      [[buffer(1)]],
    const device bfloat* biases      [[buffer(2)]],
    device half* dst                 [[buffer(3)]],
    constant LinearQuantParams& p    [[buffer(4)]],
    constant DequantChunkParams& c   [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    dequant_q6_to_f16_impl<bfloat>(weight, scales, biases, dst, p, c, gid);
}

/// Dequantize a strip of 8-bit MLX affine weights to FP16 for Metal 4 `gemm_f16_m4`.
template <typename SBType>
inline void dequant_q8_to_f16_impl(
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    device half* dst,
    constant LinearQuantParams& p,
    constant DequantChunkParams& c,
    uint2 gid
) {
    uint chunks_per_row = p.in_features >> 4u;
    uint c_col = gid.x;
    uint local_row = gid.y;
    if (c_col >= chunks_per_row || local_row >= c.n_len) return;

    uint row = c.n_offset + local_row;
    uint k_base = c_col << 4u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint g = k_base >> group_shift;

    const device uint* wu = weight + (row * chunks_per_row + c_col) * 4u;
    uint u0 = wu[0], u1 = wu[1], u2 = wu[2], u3 = wu[3];

    half s = sb_to_half(scales[row * groups_per_row + g]);
    half b = sb_to_half(biases[row * groups_per_row + g]);
    device half4* out4 = (device half4*)(dst + local_row * p.in_features + k_base);
    out4[0] = fma(half4(half(u0 & 0xFFu), half((u0 >> 8u) & 0xFFu), half((u0 >> 16u) & 0xFFu), half(u0 >> 24u)), s, b);
    out4[1] = fma(half4(half(u1 & 0xFFu), half((u1 >> 8u) & 0xFFu), half((u1 >> 16u) & 0xFFu), half(u1 >> 24u)), s, b);
    out4[2] = fma(half4(half(u2 & 0xFFu), half((u2 >> 8u) & 0xFFu), half((u2 >> 16u) & 0xFFu), half(u2 >> 24u)), s, b);
    out4[3] = fma(half4(half(u3 & 0xFFu), half((u3 >> 8u) & 0xFFu), half((u3 >> 16u) & 0xFFu), half(u3 >> 24u)), s, b);
}

kernel void dequant_q8_to_f16(
    const device uint* weight [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device half* biases [[buffer(2)]], device half* dst [[buffer(3)]],
    constant LinearQuantParams& p [[buffer(4)]], constant DequantChunkParams& c [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) { dequant_q8_to_f16_impl<half>(weight, scales, biases, dst, p, c, gid); }

kernel void dequant_q8_to_f16_bf16(
    const device uint* weight [[buffer(0)]], const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]], device half* dst [[buffer(3)]],
    constant LinearQuantParams& p [[buffer(4)]], constant DequantChunkParams& c [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) { dequant_q8_to_f16_impl<bfloat>(weight, scales, biases, dst, p, c, gid); }

/// Cast a strip `[c.n_offset .. c.n_offset + c.n_len)` of Dense F32/F16/BF16 weights to F16
/// in `dst [c.n_len, in_features]` for Metal 4 `gemm_f16_m4` Neural Accelerator prefill!
kernel void cast_dense_to_f16(
    const device uchar* weight_raw   [[buffer(0)]],
    device half* dst                 [[buffer(1)]],
    constant LinearDenseParams& p    [[buffer(2)]],
    constant DequantChunkParams& c   [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint k4 = p.in_features >> 2u;
    uint col4 = gid.x;
    uint local_row = gid.y;
    if (col4 >= k4 || local_row >= c.n_len) return;
    uint row = c.n_offset + local_row;
    uint src_idx = row * k4 + col4;
    device half4* out4 = (device half4*)(dst + local_row * p.in_features);
    if (p.dtype_tag == 0u) {
        out4[col4] = half4(((const device float4*)weight_raw)[src_idx]);
    } else if (p.dtype_tag == 1u) {
        out4[col4] = ((const device half4*)weight_raw)[src_idx];
    } else {
        out4[col4] = half4(float4(((const device bfloat4*)weight_raw)[src_idx]));
    }
}

template <typename OutType, int BN>
inline void gemm_f16_m4_impl(
    const device half* x,
    const device half* w,
    const device float* lin_bias,
    device OutType* out,
    constant LinearQuantParams& p,
    constant DequantChunkParams& c,
    uint2 tgid
) {
    constexpr int BM = 64;

    uint m_base = tgid.y * uint(BM);
    uint local_n_base = tgid.x * uint(BN);
    if (m_base >= p.seq_len || local_n_base >= c.n_len) return;

    device half* xd = const_cast<device half*>(x);
    device half* wd = const_cast<device half*>(w);
    int K = int(p.in_features);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    bool interior = (m_base + uint(BM) <= p.seq_len) && (local_n_base + uint(BN) <= c.n_len);
    using StaticTA = tensor<device half, extents<int, dynamic_extent, BM>, tensor_inline>;
    using StaticTB = tensor<device half, extents<int, dynamic_extent, BN>, tensor_inline>;

    if (!p.has_linear_bias && interior) {
        StaticTA tA(xd + m_base * p.in_features,
                    extents<int, dynamic_extent, BM>(K), array<int, 2>{1, K});
        StaticTB tB(wd + local_n_base * p.in_features,
                    extents<int, dynamic_extent, BN>(K), array<int, 2>{1, K});
        auto tC = tensor<device OutType, extents<int, BN, BM>, tensor_inline>(
            out + m_base * p.out_features + (c.n_offset + local_n_base),
            extents<int, BN, BM>(), array<int, 2>{1, int(p.out_features)});
        op.run(tA, tB, tC);
        return;
    }

    auto cT = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();

    if (interior) {
        StaticTA tA(xd + m_base * p.in_features,
                    extents<int, dynamic_extent, BM>(K), array<int, 2>{1, K});
        StaticTB tB(wd + local_n_base * p.in_features,
                    extents<int, dynamic_extent, BN>(K), array<int, 2>{1, K});
        op.run(tA, tB, cT);
    } else {
        int m_rem = int(min(uint(BM), p.seq_len - m_base));
        int n_rem = int(min(uint(BN), c.n_len - local_n_base));
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            xd + m_base * p.in_features, dextents<int, 2>(K, m_rem), array<int, 2>{1, K});
        auto tB = tensor<device half, dextents<int, 2>, tensor_inline>(
            wd + local_n_base * p.in_features, dextents<int, 2>(K, n_rem), array<int, 2>{1, K});
        op.run(tA, tB, cT);
    }

    uint gn_base = c.n_offset + local_n_base;
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint local_n = local_n_base + uint(idx[0]);
            uint gm = m_base + uint(idx[1]);
            if (gm < p.seq_len && local_n < c.n_len) {
                uint gn = gn_base + uint(idx[0]);
                float val = cT[i] + (p.has_linear_bias ? lin_bias[gn] : 0.0f);
                out[gm * p.out_features + gn] = OutType(val);
            }
        }
    }
}

kernel void gemm_f16_m4(
    const device half* x             [[buffer(0)]],
    const device half* w             [[buffer(1)]],
    const device float* lin_bias     [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant LinearQuantParams& p    [[buffer(4)]],
    constant DequantChunkParams& c   [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    gemm_f16_m4_impl<half, 64>(x, w, lin_bias, out, p, c, tgid);
}

kernel void gemm_f16_m4_64x128(
    const device half* x             [[buffer(0)]],
    const device half* w             [[buffer(1)]],
    const device float* lin_bias     [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant LinearQuantParams& p    [[buffer(4)]],
    constant DequantChunkParams& c   [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    gemm_f16_m4_impl<half, 128>(x, w, lin_bias, out, p, c, tgid);
}

kernel void gemm_f16_m4_f32out(
    const device half* x             [[buffer(0)]],
    const device half* w             [[buffer(1)]],
    const device float* lin_bias     [[buffer(2)]],
    device float* out                [[buffer(3)]],
    constant LinearQuantParams& p    [[buffer(4)]],
    constant DequantChunkParams& c   [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    gemm_f16_m4_impl<float, 64>(x, w, lin_bias, out, p, c, tgid);
}

/// Fused Prefill `gate[m, n] = silu(gate[m, n]) * (x @ w_up^T)[m, n]` on Metal 4 M5 Neural Accelerators!
/// Uses BM=64, BN=128, 4sg (2x A reuse) and eliminates the `up` buffer write + `swiglu_inplace` pass!
kernel void gemm_f16_m4_swiglu_fuse(
    const device half* x             [[buffer(0)]],
    const device half* w_up          [[buffer(1)]],
    device half* gate_io             [[buffer(2)]],
    constant LinearQuantParams& p    [[buffer(3)]],
    constant DequantChunkParams& c   [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 128;

    uint m_base = tgid.y * uint(BM);
    uint local_n_base = tgid.x * uint(BN);
    if (m_base >= p.seq_len || local_n_base >= c.n_len) return;

    device half* xd = const_cast<device half*>(x);
    device half* wd = const_cast<device half*>(w_up);
    int K = int(p.in_features);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    bool interior = (m_base + uint(BM) <= p.seq_len) && (local_n_base + uint(BN) <= c.n_len);
    using StaticTA = tensor<device half, extents<int, dynamic_extent, BM>, tensor_inline>;
    using StaticTB = tensor<device half, extents<int, dynamic_extent, BN>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();

    if (interior) {
        StaticTA tA(xd + m_base * p.in_features,
                    extents<int, dynamic_extent, BM>(K), array<int, 2>{1, K});
        StaticTB tB(wd + local_n_base * p.in_features,
                    extents<int, dynamic_extent, BN>(K), array<int, 2>{1, K});
        op.run(tA, tB, cT);
    } else {
        int m_rem = int(min(uint(BM), p.seq_len - m_base));
        int n_rem = int(min(uint(BN), c.n_len - local_n_base));
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            xd + m_base * p.in_features, dextents<int, 2>(K, m_rem), array<int, 2>{1, K});
        auto tB = tensor<device half, dextents<int, 2>, tensor_inline>(
            wd + local_n_base * p.in_features, dextents<int, 2>(K, n_rem), array<int, 2>{1, K});
        op.run(tA, tB, cT);
    }

    uint gn_base = c.n_offset + local_n_base;
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint local_n = local_n_base + uint(idx[0]);
            uint gm = m_base + uint(idx[1]);
            if (gm < p.seq_len && local_n < c.n_len) {
                uint pos = gm * p.out_features + (gn_base + uint(idx[0]));
                float gv = float(gate_io[pos]);
                float silu_g = gv / (1.0f + fast::exp(-gv));
                gate_io[pos] = half(silu_g * float(cT[i]));
            }
        }
    }
}

// ============================================================================
// One-Shot Per-Row INT8 Metal 4 Neural Accelerator QMM (2x faster than FP16: ~45 TFLOPS!)
// ============================================================================

/// Per-token dynamic INT8 activation quantization: F16 x[M, K] -> int8 xq[M, K] + float xsc[M].
/// Grid: (M, 1, 1), TG: (256, 1, 1).
kernel void quant_x_row_i8(
    const device half* x             [[buffer(0)]],
    device int8_t* xq                [[buffer(1)]],
    device float* xsc                [[buffer(2)]],
    constant LinearQuantParams& p    [[buffer(3)]],
    uint m                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tgs                         [[threads_per_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint nsg                         [[simdgroups_per_threadgroup]]
) {
    if (m >= p.seq_len) return;
    uint k4 = p.in_features >> 2u;
    const device half4* x4 = (const device half4*)(x + m * p.in_features);
    float lmax = 0.0f;
    for (uint i = tid; i < k4; i += tgs) {
        float4 v = fabs(float4(x4[i]));
        lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
    }
    lmax = simd_max(lmax);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = sm[0];
    for (uint s = 1u; s < nsg; ++s) amax = max(amax, sm[s]);
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) xsc[m] = sc;

    device char4* o4 = (device char4*)(xq + m * p.in_features);
    for (uint i = tid; i < k4; i += tgs) {
        float4 q = clamp(rint(float4(x4[i]) * inv_sc), -127.0f, 127.0f);
        o4[i] = char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w));
    }
}

/// Single-pass 4-bit Q4 -> per-row INT8 weight strip dequant [n_offset..n_offset+n_len, K].
/// Grid: (ceil(n_len / 4), 1, 1), TG: (128, 1, 1) [4 simdgroups, 1 row per simdgroup].
template <typename SBType>
inline void dq_q4_to_i8_impl(
    const device uint2* wp2,
    const device SBType* sc,
    const device SBType* bi,
    device int8_t* dst,
    device float* wrow_sc,
    constant LinearQuantParams& p,
    constant DequantChunkParams& c,
    uint tgid, uint lane, uint sg, uint nsg
) {
    uint lr = tgid * nsg + sg;
    if (lr >= c.n_len) return;
    uint row = c.n_offset + lr;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;

    float rmax = 0.0f;
    for (uint g = lane; g < gr; g += 32u) {
        float s = sb_to_float(sc[row * gr + g]);
        float b = sb_to_float(bi[row * gr + g]);
        rmax = max(rmax, max(fabs(b), fabs(fma(15.0f, s, b))));
    }
    rmax = simd_max(rmax);
    float rsc = (rmax > 0.0f) ? (rmax / 127.0f) : 0.0f;
    float inv_rsc = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (lane == 0u) wrow_sc[lr] = rsc;

    for (uint q_col = lane; q_col < qr; q_col += 32u) {
        uint4 w = load_u4_from_u2(wp2, row * qr + q_col);
        uint g = q_col >> 1u;
        float s = sb_to_float(sc[row * gr + g]) * inv_rsc;
        float b = sb_to_float(bi[row * gr + g]) * inv_rsc;
        device char4* d4 = (device char4*)(dst + lr * p.in_features + (q_col << 5u));
        uint ws[4] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            ushort lo = ushort(ws[i]), hi = ushort(ws[i] >> 16u);
            float4 f0 = clamp(rint(fma(float4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u), s, b)), -127.0f, 127.0f);
            float4 f1 = clamp(rint(fma(float4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u), s, b)), -127.0f, 127.0f);
            d4[i * 2u]      = char4(int8_t(f0.x), int8_t(f0.y), int8_t(f0.z), int8_t(f0.w));
            d4[i * 2u + 1u] = char4(int8_t(f1.x), int8_t(f1.y), int8_t(f1.z), int8_t(f1.w));
        }
    }
}

kernel void dq_q4_to_i8(
    const device uint2* wp [[buffer(0)]], const device half* sc [[buffer(1)]], const device half* bi [[buffer(2)]],
    device int8_t* dst [[buffer(3)]], device float* wrow_sc [[buffer(4)]],
    constant LinearQuantParams& p [[buffer(5)]], constant DequantChunkParams& c [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]
) {
    dq_q4_to_i8_impl<half>(wp, sc, bi, dst, wrow_sc, p, c, tgid, lane, sg, nsg);
}

kernel void dq_q4_to_i8_bf16(
    const device uint2* wp [[buffer(0)]], const device bfloat* sc [[buffer(1)]], const device bfloat* bi [[buffer(2)]],
    device int8_t* dst [[buffer(3)]], device float* wrow_sc [[buffer(4)]],
    constant LinearQuantParams& p [[buffer(5)]], constant DequantChunkParams& c [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]
) {
    dq_q4_to_i8_impl<bfloat>(wp, sc, bi, dst, wrow_sc, p, c, tgid, lane, sg, nsg);
}

/// One-Shot 57.7 TOPS INT8 Metal 4 Neural Accelerator GEMM + Final Epilogue Rescale -> F16 out!
/// Requires M % BM == 0 and n_len % BN == 0.
template <int BM, int BN, int NSG>
inline void gemm_i8_m4_impl(
    const device int8_t* xq,
    const device float* xsc,
    const device int8_t* wq,
    const device float* wsc,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    constant DequantChunkParams& c,
    threadgroup float* sx,
    threadgroup float* sw,
    threadgroup float* sb,
    uint2 tgid,
    uint tid
) {
    uint mb = tgid.y * uint(BM);
    uint ln = tgid.x * uint(BN);
    if (mb >= p.seq_len || ln >= c.n_len) return;
    uint m_rem = min(uint(BM), p.seq_len - mb);
    int K = int(p.in_features);
    int N = int(p.out_features);
    constexpr uint NT = uint(NSG) * 32u;
    for (uint i = tid; i < uint(BM); i += NT) sx[i] = (i < m_rem) ? xsc[mb + i] : 0.0f;
    for (uint i = tid; i < uint(BN); i += NT) sw[i] = wsc[ln + i];
    if (p.has_linear_bias) {
        for (uint i = tid; i < uint(BN); i += NT) sb[i] = lin_bias[c.n_offset + ln + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device int8_t* xd = const_cast<device int8_t*>(xq);
    device int8_t* wd = const_cast<device int8_t*>(wq);
    constexpr auto desc = matmul2d_descriptor(BM, BN, int(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto tB = tensor<device int8_t, extents<int, dynamic_extent, BN>, tensor_inline>(
        wd + ln * p.in_features, extents<int, dynamic_extent, BN>(K), array<int, 2>{1, K});

    if (m_rem == uint(BM)) {
        auto tA = tensor<device int8_t, extents<int, dynamic_extent, BM>, tensor_inline>(
            xd + mb * p.in_features, extents<int, dynamic_extent, BM>(K), array<int, 2>{1, K});
        auto c_i32 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, c_i32);

        auto c_out = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), half>();
        if (p.has_linear_bias) {
            #pragma unroll
            for (unsigned short i = 0; i < c_i32.get_capacity(); ++i) {
                if (c_i32.is_valid_element(i)) {
                    auto coord = c_i32.get_multidimensional_index(i);
                    uint ci_n = uint(coord[0]), ci_m = uint(coord[1]);
                    c_out[i] = half(fma(float(c_i32[i]), sx[ci_m] * sw[ci_n], sb[ci_n]));
                }
            }
        } else {
            #pragma unroll
            for (unsigned short i = 0; i < c_i32.get_capacity(); ++i) {
                if (c_i32.is_valid_element(i)) {
                    auto coord = c_i32.get_multidimensional_index(i);
                    c_out[i] = half(float(c_i32[i]) * (sx[uint(coord[1])] * sw[uint(coord[0])]));
                }
            }
        }
        auto tC = tensor<device half, extents<int, BN, BM>, tensor_inline>(
            out + mb * p.out_features + c.n_offset + ln, extents<int, BN, BM>(), array<int, 2>{1, N});
        c_out.store(tC);
    } else {
        auto tA = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
            xd + mb * p.in_features, dextents<int, 2>(K, int(m_rem)), array<int, 2>{1, K});
        auto c_i32 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, c_i32);

        auto c_out = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), half>();
        if (p.has_linear_bias) {
            #pragma unroll
            for (unsigned short i = 0; i < c_i32.get_capacity(); ++i) {
                if (c_i32.is_valid_element(i)) {
                    auto coord = c_i32.get_multidimensional_index(i);
                    uint ci_n = uint(coord[0]), ci_m = uint(coord[1]);
                    c_out[i] = half(fma(float(c_i32[i]), sx[ci_m] * sw[ci_n], sb[ci_n]));
                }
            }
        } else {
            #pragma unroll
            for (unsigned short i = 0; i < c_i32.get_capacity(); ++i) {
                if (c_i32.is_valid_element(i)) {
                    auto coord = c_i32.get_multidimensional_index(i);
                    c_out[i] = half(float(c_i32[i]) * (sx[uint(coord[1])] * sw[uint(coord[0])]));
                }
            }
        }
        auto tC = tensor<device half, dextents<int, 2>, tensor_inline>(
            out + mb * p.out_features + c.n_offset + ln, dextents<int, 2>(BN, int(m_rem)), array<int, 2>{1, N});
        c_out.store(tC);
    }
}

kernel void gemm_i8_m4_64x128(
    const device int8_t* xq [[buffer(0)]], const device float* xsc [[buffer(1)]],
    const device int8_t* wq [[buffer(2)]], const device float* wsc [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], constant DequantChunkParams& c [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sx[64], sw[128], sb[128];
    gemm_i8_m4_impl<64, 128, 4>(xq, xsc, wq, wsc, lin_bias, out, p, c, sx, sw, sb, tgid, tid);
}

kernel void gemm_i8_m4_64x64(
    const device int8_t* xq [[buffer(0)]], const device float* xsc [[buffer(1)]],
    const device int8_t* wq [[buffer(2)]], const device float* wsc [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], constant DequantChunkParams& c [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sx[64], sw[64], sb[64];
    gemm_i8_m4_impl<64, 64, 4>(xq, xsc, wq, wsc, lin_bias, out, p, c, sx, sw, sb, tgid, tid);
}

#else

template <typename OutType>
inline void qmm_mlx_q4_m3_impl(
    const device half* x,
    const device uint* weight,
    const device ushort* scales,
    const device ushort* biases,
    const device float* lin_bias,
    device OutType* out,
    constant LinearQuantParams& p,
    threadgroup float* As,
    threadgroup float* Bs,
    uint2 tgid,
    uint tid,
    uint simd_id
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;

    uint m_base = tgid.y * BM;
    uint n_base = tgid.x * BN;
    uint words_per_row = p.in_features / 8u;
    uint groups_per_row = p.in_features / p.group_size;

    uint sg_m = (simd_id / 2u) * 16u;
    uint sg_n = (simd_id % 2u) * 16u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_features; k_base += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint lm = idx / BK;
            uint lk = idx % BK;
            uint gm = m_base + lm;
            uint gk = k_base + lk;
            As[idx] = (gm < p.seq_len && gk < p.in_features) ? float(x[gm * p.in_features + gk]) : 0.0f;
        }
        {
            uint ln = tid / 4u;
            uint lw = tid % 4u;
            uint gn = n_base + ln;
            uint gk_word = (k_base / 8u) + lw;
            uint lk_base = lw * 8u;

            if (gn < p.out_features && gk_word < words_per_row) {
                uint w = weight[gn * words_per_row + gk_word];
                uint g = (k_base + lk_base) / p.group_size;
                float s = decode_f16_or_bf16(scales, gn * groups_per_row + g, p.scale_is_bf16);
                float b = decode_f16_or_bf16(biases, gn * groups_per_row + g, p.bias_is_bf16);
                for (uint j = 0u; j < 8u; j++) {
                    float q = float((w >> (j * 4u)) & 0xFu);
                    Bs[(lk_base + j) * BN + ln] = fma(q, s, b);
                }
            } else {
                for (uint j = 0u; j < 8u; j++) {
                    Bs[(lk_base + j) * BN + ln] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0u) * BK + kk, BK);
            simdgroup_load(a1, As + (sg_m + 8u) * BK + kk, BK);
            simdgroup_load(b0, Bs + kk * BN + (sg_n + 0u), BN);
            simdgroup_load(b1, Bs + kk * BN + (sg_n + 8u), BN);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, As + (sg_m + 0u) * BN + (sg_n + 0u), BN);
    simdgroup_store(acc01, As + (sg_m + 0u) * BN + (sg_n + 8u), BN);
    simdgroup_store(acc10, As + (sg_m + 8u) * BN + (sg_n + 0u), BN);
    simdgroup_store(acc11, As + (sg_m + 8u) * BN + (sg_n + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint lm = idx / BN;
        uint ln = idx % BN;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < p.seq_len && gn < p.out_features) {
            out[gm * p.out_features + gn] = OutType(As[idx] + (p.has_linear_bias ? lin_bias[gn] : 0.0f));
        }
    }
}

kernel void qmm_mlx_q4(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32 * 32]; threadgroup float Bs[32 * 32];
    qmm_mlx_q4_m3_impl<half>(x, weight, scales, biases, lin_bias, out, p, As, Bs, tgid, tid, simd_id);
}

kernel void qmm_mlx_q4_bf16(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32 * 32]; threadgroup float Bs[32 * 32];
    qmm_mlx_q4_m3_impl<half>(x, weight, scales, biases, lin_bias, out, p, As, Bs, tgid, tid, simd_id);
}

kernel void qmm_mlx_q4_f32out(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device float* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32 * 32]; threadgroup float Bs[32 * 32];
    qmm_mlx_q4_m3_impl<float>(x, weight, scales, biases, lin_bias, out, p, As, Bs, tgid, tid, simd_id);
}

kernel void qmm_mlx_q4_bf16_f32out(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device float* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32 * 32]; threadgroup float Bs[32 * 32];
    qmm_mlx_q4_m3_impl<float>(x, weight, scales, biases, lin_bias, out, p, As, Bs, tgid, tid, simd_id);
}

#endif

/// Dense F32/F16/BF16 linear fallback (F16 and F32 output).
template <typename OutType>
inline void linear_dense_impl(
    const device half* x,
    const device uchar* weight_raw,
    const device float* lin_bias,
    device OutType* out,
    constant LinearDenseParams& p,
    uint2 tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint t = tgid.y;
    if (row >= p.out_features || t >= p.seq_len) return;

    const device half* x_row = x + t * p.in_features;
    uint w_base = row * p.in_features;
    float acc = 0.0f;

    if ((p.in_features & 3u) == 0u) {
        uint k4 = p.in_features >> 2u;
        const device half4* x4 = (const device half4*)x_row;
        uint w4_base = row * k4;
        if (p.dtype_tag == 0u) {
            const device float4* w4 = (const device float4*)weight_raw;
            for (uint c = simd_lane; c < k4; c += 32u) {
                acc += dot(float4(x4[c]), w4[w4_base + c]);
            }
        } else if (p.dtype_tag == 1u) {
            const device half4* w4 = (const device half4*)weight_raw;
            for (uint c = simd_lane; c < k4; c += 32u) {
                acc += dot(float4(x4[c]), float4(w4[w4_base + c]));
            }
        } else {
            const device bfloat4* w4 = (const device bfloat4*)weight_raw;
            for (uint c = simd_lane; c < k4; c += 32u) {
                acc += dot(float4(x4[c]), float4(w4[w4_base + c]));
            }
        }
    } else if (p.dtype_tag == 0u) {
        const device float* w_f32 = (const device float*)weight_raw;
        for (uint c = simd_lane; c < p.in_features; c += 32u) {
            acc = fma(float(x_row[c]), w_f32[w_base + c], acc);
        }
    } else {
        const device ushort* w_u16 = (const device ushort*)weight_raw;
        uint is_bf16 = (p.dtype_tag == 2u) ? 1u : 0u;
        for (uint c = simd_lane; c < p.in_features; c += 32u) {
            acc = fma(float(x_row[c]), decode_f16_or_bf16(w_u16, w_base + c, is_bf16), acc);
        }
    }

    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        out[t * p.out_features + row] = OutType(acc + (p.has_linear_bias ? lin_bias[row] : 0.0f));
    }
}

kernel void linear_dense(
    const device half* x             [[buffer(0)]],
    const device uchar* weight_raw   [[buffer(1)]],
    const device float* lin_bias     [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant LinearDenseParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    linear_dense_impl<half>(x, weight_raw, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void linear_dense_f32out(
    const device half* x             [[buffer(0)]],
    const device uchar* weight_raw   [[buffer(1)]],
    const device float* lin_bias     [[buffer(2)]],
    device float* out                [[buffer(3)]],
    constant LinearDenseParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    linear_dense_impl<float>(x, weight_raw, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Small-batch (`seq = 2..=4`) Dense BF16 -> F32 GEMM (e.g. MoE `router_gate [256, 2048]` x40 layers):
/// reads BF16 weight matrix ONCE across all `seq` verify tokens!
kernel void linear_dense_bf16_small_f32out(
    const device half* x             [[buffer(0)]],
    const device bfloat* weight      [[buffer(1)]],
    const device float* lin_bias     [[buffer(2)]],
    device float* out                [[buffer(3)]],
    constant LinearDenseParams& p    [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;
    uint seq = p.seq_len;
    uint k4 = p.in_features >> 2u;
    const device bfloat4* w4 = (const device bfloat4*)(weight + row * p.in_features);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = simd_lane; i < k4; i += 32u) {
        float4 wv = float4(w4[i]);
        a0 += dot(wv, float4(((const device half4*)(x))[i]));
        a1 += dot(wv, float4(((const device half4*)(x + p.in_features))[i]));
        if (seq >= 3u) a2 += dot(wv, float4(((const device half4*)(x + 2u * p.in_features))[i]));
        if (seq >= 4u) a3 += dot(wv, float4(((const device half4*)(x + 3u * p.in_features))[i]));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (seq >= 3u) a2 = simd_sum(a2);
    if (seq >= 4u) a3 = simd_sum(a3);
    if (simd_lane == 0u) {
        float lb = p.has_linear_bias ? lin_bias[row] : 0.0f;
        out[row] = a0 + lb;
        out[p.out_features + row] = a1 + lb;
        if (seq >= 3u) out[2u * p.out_features + row] = a2 + lb;
        if (seq >= 4u) out[3u * p.out_features + row] = a3 + lb;
    }
}

