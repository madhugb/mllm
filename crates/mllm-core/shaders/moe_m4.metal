#include "common.h"

// ============================================================================
// 9b. Expert-Bucketed Metal 4 MoE Prefill (Zero-CPU-Sync GPU Tile Sort + gather_qmm)
//     Buckets `seq_len * top_k` assignments by expert, then loads & dequantizes each
//     active expert's 4-bit weights ONCE per BM=32 token tile via M5 Neural Accelerators!
// ============================================================================

struct MoeTileBuildParams {
    uint total_pairs;
    uint num_experts;
    uint bm;
};

/// Single-threadgroup (256 threads) GPU counting sort + tile table builder for MoE prefill.
/// Supports up to 512 experts with zero CPU synchronization!
kernel void moe_build_expert_tiles(
    const device uint* topk_ids      [[buffer(0)]],
    device uint* sorted_pair_ids     [[buffer(1)]],
    device uint* tile_expert_len     [[buffer(2)]],
    device uint* tile_start          [[buffer(3)]],
    device uint* total_tiles         [[buffer(4)]],
    constant MoeTileBuildParams& p   [[buffer(5)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint write_pos[512];
    threadgroup uint c_arr[512];
    threadgroup uint offsets[512];
    threadgroup uint tile_offsets[512];
    threadgroup uint sg_c[8];
    threadgroup uint sg_t[8];
    threadgroup uint sg_c_off[8];
    threadgroup uint sg_t_off[8];

    // 1. Zero histogram bins
    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    if (p.num_experts > 256u) {
        atomic_store_explicit(&counts[tid + 256u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Count tokens per expert across all seq_len * top_k pairs
    for (uint i = tid; i < p.total_pairs; i += 256u) {
        uint e = topk_ids[i];
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Exclusive prefix sum for pass 0 (experts 0..255)
    uint cnt0 = (tid < p.num_experts) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0u;
    uint nt0  = (cnt0 + p.bm - 1u) / p.bm;
    c_arr[tid] = cnt0;

    uint ex_c0 = simd_prefix_exclusive_sum(cnt0);
    uint ex_t0 = simd_prefix_exclusive_sum(nt0);
    if (simd_lane == 31u) {
        sg_c[simd_id] = ex_c0 + cnt0;
        sg_t[simd_id] = ex_t0 + nt0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        uint vc = (simd_lane < 8u) ? sg_c[simd_lane] : 0u;
        uint vt = (simd_lane < 8u) ? sg_t[simd_lane] : 0u;
        uint sc = simd_prefix_exclusive_sum(vc);
        uint st = simd_prefix_exclusive_sum(vt);
        if (simd_lane < 8u) {
            sg_c_off[simd_lane] = sc;
            sg_t_off[simd_lane] = st;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off0  = ex_c0 + sg_c_off[simd_id];
    uint toff0 = ex_t0 + sg_t_off[simd_id];
    offsets[tid] = off0;
    tile_offsets[tid] = toff0;
    atomic_store_explicit(&write_pos[tid], off0, memory_order_relaxed);

    uint base_c = sg_c_off[7] + sg_c[7];
    uint base_t = sg_t_off[7] + sg_t[7];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Optional pass 1 (experts 256..511)
    if (p.num_experts > 256u) {
        uint e1 = tid + 256u;
        uint cnt1 = (e1 < p.num_experts) ? atomic_load_explicit(&counts[e1], memory_order_relaxed) : 0u;
        uint nt1  = (cnt1 + p.bm - 1u) / p.bm;
        c_arr[e1] = cnt1;

        uint ex_c1 = simd_prefix_exclusive_sum(cnt1);
        uint ex_t1 = simd_prefix_exclusive_sum(nt1);
        if (simd_lane == 31u) {
            sg_c[simd_id] = ex_c1 + cnt1;
            sg_t[simd_id] = ex_t1 + nt1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            uint vc = (simd_lane < 8u) ? sg_c[simd_lane] : 0u;
            uint vt = (simd_lane < 8u) ? sg_t[simd_lane] : 0u;
            uint sc = simd_prefix_exclusive_sum(vc);
            uint st = simd_prefix_exclusive_sum(vt);
            if (simd_lane < 8u) {
                sg_c_off[simd_lane] = sc;
                sg_t_off[simd_lane] = st;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint off1  = base_c + ex_c1 + sg_c_off[simd_id];
        uint toff1 = base_t + ex_t1 + sg_t_off[simd_id];
        offsets[e1] = off1;
        tile_offsets[e1] = toff1;
        atomic_store_explicit(&write_pos[e1], off1, memory_order_relaxed);
        base_t += sg_t_off[7] + sg_t[7];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        total_tiles[0] = base_t;
    }

    // 4. Scatter pair_ids into expert-contiguous order
    for (uint i = tid; i < p.total_pairs; i += 256u) {
        uint e = topk_ids[i];
        uint dst = atomic_fetch_add_explicit(&write_pos[e], 1u, memory_order_relaxed);
        sorted_pair_ids[dst] = i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Emit flat tile descriptors (expert_id | (tile_len << 16), tile_start)
    for (uint e = tid; e < p.num_experts; e += 256u) {
        uint cnt = c_arr[e];
        uint t_off = tile_offsets[e];
        uint p_off = offsets[e];
        for (uint s = 0u; s < cnt; s += p.bm) {
            uint len = min(p.bm, cnt - s);
            uint idx = t_off + (s / p.bm);
            tile_expert_len[idx] = e | (len << 16u);
            tile_start[idx] = p_off + s;
        }
    }
}

#if __METAL_VERSION__ >= 400
/// Cooperative 128-thread branch-free 4-bit dequant of one 64x64 tile of expert `e` into `Bs[64 * 64]`
/// using 128-bit `uint4` loads (32 weights/thread, 1 load/thread!).

/// Metal 4 Expert-Bucketed Fused Gate+Up+SwiGLU Gather-QMM (BM=16, BN=64, BK=64, 4sg=128t, 10KB SRAM!).
/// BM=16 matches Qwen3.5's 16 avg tokens/expert with 3x GPU core occupancy and 16 FP32 regs/thread!
template <typename SBType>
inline void moe_gather_qmm_gate_up_swiglu_impl(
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

    // 128 threads load As[16 x 64]: 8 halfs = 2x half4 per thread!
    uint lm = tid >> 3u;          // 0..15
    uint lk = (tid & 7u) << 3u;   // 0, 8, 16, ..., 56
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

    // Fused SwiGLU in registers -> scatter to moe_hidden[pair_id, gn]
    #pragma unroll
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            auto idx = cGate.get_multidimensional_index(i);
            uint gn = n_base + uint(idx[0]);
            uint row_m = uint(idx[1]);
            if (row_m < tile_len && gn < p.out_features) {
                float gv = float(cGate[i]);
                float uv = float(cUp[i]);
                uint pid = pair_ids[row_m];
                out[pid * p.out_features + gn] = half((gv / (1.0f + fast::exp(-gv))) * uv);
            }
        }
    }
}

kernel void moe_gather_qmm_gate_up_swiglu(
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
    moe_gather_qmm_gate_up_swiglu_impl<half>(
        x, sorted_pairs, tile_exp_len, tile_start, total_tiles,
        w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, As, Bs, pair_ids, tgid, tid);
}

kernel void moe_gather_qmm_gate_up_swiglu_bf16(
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
    moe_gather_qmm_gate_up_swiglu_impl<bfloat>(
        x, sorted_pairs, tile_exp_len, tile_start, total_tiles,
        w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, As, Bs, pair_ids, tgid, tid);
}

/// Metal 4 Expert-Bucketed Down-Projection Gather-QMM (BM=16, BN=64, BK=64, 4sg=128t, 10KB SRAM!).
/// Writes per-slot outputs `out_slots[pair_id, gn]` for deterministic lock-free weighted reduction!
template <typename SBType>
inline void moe_gather_qmm_down_impl(
    const device half* x_slots,
    const device uint* sorted_pair_ids,
    const device uint* tile_expert_len,
    const device uint* tile_start,
    const device uint* total_tiles,
    const device uint* w_down,
    const device SBType* s_down,
    const device SBType* b_down,
    device half* out_slots,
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
    const device uint4* wqd = (const device uint4*)w_down;
    uint expert_row_base = e * p.out_features;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using StaticTA = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>;
    using StaticTB = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;

    auto cT = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint lm = tid >> 3u;          // 0..15
    uint lk = (tid & 7u) << 3u;   // 0, 8, ..., 56
    uint pid_m = (lm < tile_len) ? pair_ids[lm] : 0u;
    StaticTA tA(As, extents<int, 64, 16>());
    StaticTB tB(Bs, extents<int, 64, 64>());

    for (uint k_base = 0u; k_base < p.in_features; k_base += 64u) {
        threadgroup half4* a_dst4 = (threadgroup half4*)(As + lm * 64u + lk);
        if (lm < tile_len) {
            const device half4* a_src4 = (const device half4*)(x_slots + pid_m * p.in_features + k_base + lk);
            a_dst4[0] = a_src4[0];
            a_dst4[1] = a_src4[1];
        } else {
            a_dst4[0] = half4(0.0h);
            a_dst4[1] = half4(0.0h);
        }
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

kernel void moe_gather_qmm_down(
    const device half* x_slots       [[buffer(0)]],
    const device uint* sorted_pairs  [[buffer(1)]],
    const device uint* tile_exp_len  [[buffer(2)]],
    const device uint* tile_start    [[buffer(3)]],
    const device uint* total_tiles   [[buffer(4)]],
    const device uint* w_down        [[buffer(5)]],
    const device half* s_down        [[buffer(6)]],
    const device half* b_down        [[buffer(7)]],
    device half* out_slots           [[buffer(8)]],
    constant MoeLinearParams& p      [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half As[16 * 64];
    threadgroup half Bs[64 * 64];
    threadgroup uint pair_ids[16];
    moe_gather_qmm_down_impl<half>(
        x_slots, sorted_pairs, tile_exp_len, tile_start, total_tiles,
        w_down, s_down, b_down, out_slots, p, As, Bs, pair_ids, tgid, tid);
}

kernel void moe_gather_qmm_down_bf16(
    const device half* x_slots       [[buffer(0)]],
    const device uint* sorted_pairs  [[buffer(1)]],
    const device uint* tile_exp_len  [[buffer(2)]],
    const device uint* tile_start    [[buffer(3)]],
    const device uint* total_tiles   [[buffer(4)]],
    const device uint* w_down        [[buffer(5)]],
    const device bfloat* s_down      [[buffer(6)]],
    const device bfloat* b_down      [[buffer(7)]],
    device half* out_slots           [[buffer(8)]],
    constant MoeLinearParams& p      [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup half As[16 * 64];
    threadgroup half Bs[64 * 64];
    threadgroup uint pair_ids[16];
    moe_gather_qmm_down_impl<bfloat>(
        x_slots, sorted_pairs, tile_exp_len, tile_start, total_tiles,
        w_down, s_down, b_down, out_slots, p, As, Bs, pair_ids, tgid, tid);
}

/// 6-bit MoE 64x64 tile dequantizer (128 threads = 32 weights / 6 uints per thread).
template <typename SBType>
inline void dequant_moe_tile_q6_64x64_128t(
    const device uint* w_raw,
    const device SBType* scales,
    const device SBType* biases,
    threadgroup half* Bs_dst,
    uint expert_row_base,
    uint n_base,
    uint k_base,
    uint out_features,
    uint words_per_row,
    uint groups_per_row,
    uint group_shift,
    uint tid
) {
    uint ln = tid >> 1u;          // 0..63
    uint lhalf = tid & 1u;        // 0..1 (32 weights = 2x16 weights = 6 uints)
    uint local_n = n_base + ln;
    uint lk_base = lhalf << 5u;   // 0 or 32
    threadgroup half4* dst4 = (threadgroup half4*)(Bs_dst + ln * 64u + lk_base);

    if (local_n < out_features) {
        uint global_row = expert_row_base + local_n;
        uint g = (k_base + lk_base) >> group_shift;
        half s = sb_to_half(scales[global_row * groups_per_row + g]);
        half b = sb_to_half(biases[global_row * groups_per_row + g]);
        uint c_base = (k_base + lk_base) >> 4u;
        const device uint* wu = w_raw + global_row * words_per_row + c_base * 3u;
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            uint u0 = wu[h * 3u], u1 = wu[h * 3u + 1u], u2 = wu[h * 3u + 2u];
            ushort s0 = ushort(u0),       s1 = ushort(u0 >> 16u);
            ushort s2 = ushort(u1),       s3 = ushort(u1 >> 16u);
            ushort s4 = ushort(u2),       s5 = ushort(u2 >> 16u);
            dst4[h * 4u + 0u] = fma(half4(half(s0 & 0x3Fu), half((s0 >> 6u) & 0x3Fu), half(((s0 >> 12u) | (s1 << 4u)) & 0x3Fu), half((s1 >> 2u) & 0x3Fu)), s, b);
            dst4[h * 4u + 1u] = fma(half4(half((s1 >> 8u) & 0x3Fu), half(((s1 >> 14u) | (s2 << 2u)) & 0x3Fu), half((s2 >> 4u) & 0x3Fu), half(s2 >> 10u)), s, b);
            dst4[h * 4u + 2u] = fma(half4(half(s3 & 0x3Fu), half((s3 >> 6u) & 0x3Fu), half(((s3 >> 12u) | (s4 << 4u)) & 0x3Fu), half((s4 >> 2u) & 0x3Fu)), s, b);
            dst4[h * 4u + 3u] = fma(half4(half((s4 >> 8u) & 0x3Fu), half(((s4 >> 14u) | (s5 << 2u)) & 0x3Fu), half((s5 >> 4u) & 0x3Fu), half(s5 >> 10u)), s, b);
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) dst4[i] = half4(0.0h);
    }
}

template <typename SBType, int BM>
inline void moe_gather_qmm_q6_gate_up_swiglu_impl(
    const device half* x,
    const device uint* sorted_pair_ids,
    const device uint* tile_expert_len,
    const device uint* tile_start,
    const device uint* total_tiles,
    const device uint* w_gate, const device SBType* s_gate, const device SBType* b_gate,
    const device uint* w_up,   const device SBType* s_up,   const device SBType* b_up,
    device half* out,
    constant MoeLinearParams& p,
    threadgroup half* As, threadgroup half* Bs, threadgroup uint* pair_ids,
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
    uint words_per_row = (p.in_features >> 4u) * 3u;
    uint expert_row_base = e * p.out_features;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using StaticTA = tensor<threadgroup half, extents<int, 64, BM>, tensor_inline>;
    using StaticTB = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;

    auto cGate = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();
    auto cUp   = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    uint lm0 = tid >> 3u;
    uint lm1 = lm0 + 16u;
    uint lk = (tid & 7u) << 3u;
    uint tok0 = (lm0 < tile_len) ? (pair_ids[lm0] / p.top_k) : 0u;
    uint tok1 = (BM == 32 && lm1 < tile_len) ? (pair_ids[lm1] / p.top_k) : 0u;
    StaticTA tA(As, extents<int, 64, BM>());
    StaticTB tB(Bs, extents<int, 64, 64>());

    for (uint k_base = 0u; k_base < p.in_features; k_base += 64u) {
        threadgroup half4* d0 = (threadgroup half4*)(As + lm0 * 64u + lk);
        if (lm0 < tile_len) {
            const device half4* s0 = (const device half4*)(x + tok0 * p.in_features + k_base + lk);
            d0[0] = s0[0]; d0[1] = s0[1];
        } else { d0[0] = half4(0.0h); d0[1] = half4(0.0h); }
        if (BM == 32) {
            threadgroup half4* d1 = (threadgroup half4*)(As + lm1 * 64u + lk);
            if (lm1 < tile_len) {
                const device half4* s1 = (const device half4*)(x + tok1 * p.in_features + k_base + lk);
                d1[0] = s1[0]; d1[1] = s1[1];
            } else { d1[0] = half4(0.0h); d1[1] = half4(0.0h); }
        }
        dequant_moe_tile_q6_64x64_128t<SBType>(
            w_gate, s_gate, b_gate, Bs, expert_row_base, n_base, k_base,
            p.out_features, words_per_row, groups_per_row, group_shift, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dequant_moe_tile_q6_64x64_128t<SBType>(
            w_up, s_up, b_up, Bs, expert_row_base, n_base, k_base,
            p.out_features, words_per_row, groups_per_row, group_shift, tid);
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
                float gv = float(cGate[i]);
                float uv = float(cUp[i]);
                uint pid = pair_ids[row_m];
                out[pid * p.out_features + gn] = half((gv / (1.0f + fast::exp(-gv))) * uv);
            }
        }
    }
}

kernel void moe_gather_qmm_q6_gate_up_swiglu(
    const device half* x [[buffer(0)]], const device uint* sorted_pairs [[buffer(1)]],
    const device uint* tile_exp_len [[buffer(2)]], const device uint* tile_start [[buffer(3)]],
    const device uint* total_tiles [[buffer(4)]],
    const device uint* w_gate [[buffer(5)]], const device half* s_gate [[buffer(6)]], const device half* b_gate [[buffer(7)]],
    const device uint* w_up [[buffer(8)]], const device half* s_up [[buffer(9)]], const device half* b_up [[buffer(10)]],
    device half* out [[buffer(11)]], constant MoeLinearParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half As[16 * 64]; threadgroup half Bs[64 * 64]; threadgroup uint pair_ids[16];
    moe_gather_qmm_q6_gate_up_swiglu_impl<half, 16>(x, sorted_pairs, tile_exp_len, tile_start, total_tiles, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, As, Bs, pair_ids, tgid, tid);
}

kernel void moe_gather_qmm_q6_gate_up_swiglu_bf16(
    const device half* x [[buffer(0)]], const device uint* sorted_pairs [[buffer(1)]],
    const device uint* tile_exp_len [[buffer(2)]], const device uint* tile_start [[buffer(3)]],
    const device uint* total_tiles [[buffer(4)]],
    const device uint* w_gate [[buffer(5)]], const device bfloat* s_gate [[buffer(6)]], const device bfloat* b_gate [[buffer(7)]],
    const device uint* w_up [[buffer(8)]], const device bfloat* s_up [[buffer(9)]], const device bfloat* b_up [[buffer(10)]],
    device half* out [[buffer(11)]], constant MoeLinearParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half As[16 * 64]; threadgroup half Bs[64 * 64]; threadgroup uint pair_ids[16];
    moe_gather_qmm_q6_gate_up_swiglu_impl<bfloat, 16>(x, sorted_pairs, tile_exp_len, tile_start, total_tiles, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, As, Bs, pair_ids, tgid, tid);
}

kernel void moe_gather_qmm_q6_gate_up_swiglu_bm32(
    const device half* x [[buffer(0)]], const device uint* sorted_pairs [[buffer(1)]],
    const device uint* tile_exp_len [[buffer(2)]], const device uint* tile_start [[buffer(3)]],
    const device uint* total_tiles [[buffer(4)]],
    const device uint* w_gate [[buffer(5)]], const device half* s_gate [[buffer(6)]], const device half* b_gate [[buffer(7)]],
    const device uint* w_up [[buffer(8)]], const device half* s_up [[buffer(9)]], const device half* b_up [[buffer(10)]],
    device half* out [[buffer(11)]], constant MoeLinearParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half As[32 * 64]; threadgroup half Bs[64 * 64]; threadgroup uint pair_ids[32];
    moe_gather_qmm_q6_gate_up_swiglu_impl<half, 32>(x, sorted_pairs, tile_exp_len, tile_start, total_tiles, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, As, Bs, pair_ids, tgid, tid);
}

kernel void moe_gather_qmm_q6_gate_up_swiglu_bm32_bf16(
    const device half* x [[buffer(0)]], const device uint* sorted_pairs [[buffer(1)]],
    const device uint* tile_exp_len [[buffer(2)]], const device uint* tile_start [[buffer(3)]],
    const device uint* total_tiles [[buffer(4)]],
    const device uint* w_gate [[buffer(5)]], const device bfloat* s_gate [[buffer(6)]], const device bfloat* b_gate [[buffer(7)]],
    const device uint* w_up [[buffer(8)]], const device bfloat* s_up [[buffer(9)]], const device bfloat* b_up [[buffer(10)]],
    device half* out [[buffer(11)]], constant MoeLinearParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half As[32 * 64]; threadgroup half Bs[64 * 64]; threadgroup uint pair_ids[32];
    moe_gather_qmm_q6_gate_up_swiglu_impl<bfloat, 32>(x, sorted_pairs, tile_exp_len, tile_start, total_tiles, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, As, Bs, pair_ids, tgid, tid);
}

template <typename SBType, int BM>
inline void moe_gather_qmm_q6_down_impl(
    const device half* x_slots,
    const device uint* sorted_pair_ids,
    const device uint* tile_expert_len,
    const device uint* tile_start,
    const device uint* total_tiles,
    const device uint* w_down, const device SBType* s_down, const device SBType* b_down,
    device half* out_slots,
    constant MoeLinearParams& p,
    threadgroup half* As, threadgroup half* Bs, threadgroup uint* pair_ids,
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
    uint words_per_row = (p.in_features >> 4u) * 3u;
    uint expert_row_base = e * p.out_features;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using StaticTA = tensor<threadgroup half, extents<int, 64, BM>, tensor_inline>;
    using StaticTB = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;

    auto cT = op.template get_destination_cooperative_tensor<StaticTA, StaticTB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint lm0 = tid >> 3u;
    uint lm1 = lm0 + 16u;
    uint lk = (tid & 7u) << 3u;
    uint pid0 = (lm0 < tile_len) ? pair_ids[lm0] : 0u;
    uint pid1 = (BM == 32 && lm1 < tile_len) ? pair_ids[lm1] : 0u;
    StaticTA tA(As, extents<int, 64, BM>());
    StaticTB tB(Bs, extents<int, 64, 64>());

    for (uint k_base = 0u; k_base < p.in_features; k_base += 64u) {
        threadgroup half4* d0 = (threadgroup half4*)(As + lm0 * 64u + lk);
        if (lm0 < tile_len) {
            const device half4* s0 = (const device half4*)(x_slots + pid0 * p.in_features + k_base + lk);
            d0[0] = s0[0]; d0[1] = s0[1];
        } else { d0[0] = half4(0.0h); d0[1] = half4(0.0h); }
        if (BM == 32) {
            threadgroup half4* d1 = (threadgroup half4*)(As + lm1 * 64u + lk);
            if (lm1 < tile_len) {
                const device half4* s1 = (const device half4*)(x_slots + pid1 * p.in_features + k_base + lk);
                d1[0] = s1[0]; d1[1] = s1[1];
            } else { d1[0] = half4(0.0h); d1[1] = half4(0.0h); }
        }
        dequant_moe_tile_q6_64x64_128t<SBType>(
            w_down, s_down, b_down, Bs, expert_row_base, n_base, k_base,
            p.out_features, words_per_row, groups_per_row, group_shift, tid);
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

kernel void moe_gather_qmm_q6_down(
    const device half* x_slots [[buffer(0)]], const device uint* sorted_pairs [[buffer(1)]],
    const device uint* tile_exp_len [[buffer(2)]], const device uint* tile_start [[buffer(3)]],
    const device uint* total_tiles [[buffer(4)]],
    const device uint* w_down [[buffer(5)]], const device half* s_down [[buffer(6)]], const device half* b_down [[buffer(7)]],
    device half* out_slots [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half As[16 * 64]; threadgroup half Bs[64 * 64]; threadgroup uint pair_ids[16];
    moe_gather_qmm_q6_down_impl<half, 16>(x_slots, sorted_pairs, tile_exp_len, tile_start, total_tiles, w_down, s_down, b_down, out_slots, p, As, Bs, pair_ids, tgid, tid);
}

kernel void moe_gather_qmm_q6_down_bf16(
    const device half* x_slots [[buffer(0)]], const device uint* sorted_pairs [[buffer(1)]],
    const device uint* tile_exp_len [[buffer(2)]], const device uint* tile_start [[buffer(3)]],
    const device uint* total_tiles [[buffer(4)]],
    const device uint* w_down [[buffer(5)]], const device bfloat* s_down [[buffer(6)]], const device bfloat* b_down [[buffer(7)]],
    device half* out_slots [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half As[16 * 64]; threadgroup half Bs[64 * 64]; threadgroup uint pair_ids[16];
    moe_gather_qmm_q6_down_impl<bfloat, 16>(x_slots, sorted_pairs, tile_exp_len, tile_start, total_tiles, w_down, s_down, b_down, out_slots, p, As, Bs, pair_ids, tgid, tid);
}

kernel void moe_gather_qmm_q6_down_bm32(
    const device half* x_slots [[buffer(0)]], const device uint* sorted_pairs [[buffer(1)]],
    const device uint* tile_exp_len [[buffer(2)]], const device uint* tile_start [[buffer(3)]],
    const device uint* total_tiles [[buffer(4)]],
    const device uint* w_down [[buffer(5)]], const device half* s_down [[buffer(6)]], const device half* b_down [[buffer(7)]],
    device half* out_slots [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half As[32 * 64]; threadgroup half Bs[64 * 64]; threadgroup uint pair_ids[32];
    moe_gather_qmm_q6_down_impl<half, 32>(x_slots, sorted_pairs, tile_exp_len, tile_start, total_tiles, w_down, s_down, b_down, out_slots, p, As, Bs, pair_ids, tgid, tid);
}

kernel void moe_gather_qmm_q6_down_bm32_bf16(
    const device half* x_slots [[buffer(0)]], const device uint* sorted_pairs [[buffer(1)]],
    const device uint* tile_exp_len [[buffer(2)]], const device uint* tile_start [[buffer(3)]],
    const device uint* total_tiles [[buffer(4)]],
    const device uint* w_down [[buffer(5)]], const device bfloat* s_down [[buffer(6)]], const device bfloat* b_down [[buffer(7)]],
    device half* out_slots [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half As[32 * 64]; threadgroup half Bs[64 * 64]; threadgroup uint pair_ids[32];
    moe_gather_qmm_q6_down_impl<bfloat, 32>(x_slots, sorted_pairs, tile_exp_len, tile_start, total_tiles, w_down, s_down, b_down, out_slots, p, As, Bs, pair_ids, tgid, tid);
}
#endif


/// Fused weighted MoE slot reduction + sigmoid-gated shared expert addition!
/// `out[t, d] = sum_k(topk_weights[t, k] * down_slots[(t*top_k + k), d]) + sigmoid(shared_gate[t]) * shared_out[t, d]`
/// Grid: (dim.div_ceil(256), seq_len, 1), TG: (256, 1, 1).
kernel void moe_reduce_add_shared(
    const device half* down_slots    [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device half* shared_out    [[buffer(2)]],
    const device float* shared_gate  [[buffer(3)]],
    device half* out                 [[buffer(4)]],
    constant MoeReduceSharedParams& p [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.dim || t >= p.seq_len) return;

    float sg = 1.0f / (1.0f + fast::exp(-shared_gate[t]));
    float acc = sg * float(shared_out[t * p.dim + d]);
    uint slot_base = t * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        acc = fma(topk_weights[slot_base + k], float(down_slots[(slot_base + k) * p.dim + d]), acc);
    }
    out[t * p.dim + d] = half(acc);
}

