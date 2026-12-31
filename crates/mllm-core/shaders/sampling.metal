#include "common.h"

// ============================================================================
// 8. On-GPU Greedy Argmax (Batched 2-Stage Reduction over F32 Logits)
// ============================================================================

kernel void argmax_stage1(
    const device float* logits       [[buffer(0)]],
    device float* partial_vals       [[buffer(1)]],
    device uint* partial_idxs        [[buffer(2)]],
    constant uint& vocab_size        [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint2 tg_size_v                  [[threads_per_threadgroup]],
    uint2 num_tgs                    [[threadgroups_per_grid]]
) {
    threadgroup float s_vals[256];
    threadgroup uint  s_idxs[256];

    uint tg_size = tg_size_v.x;
    uint row = tgid.y;
    const device float* row_logits = logits + row * vocab_size;

    float best_v = -INFINITY;
    uint  best_i = 0u;
    uint stride = tg_size * num_tgs.x;
    for (uint i = tgid.x * tg_size + tid; i < vocab_size; i += stride) {
        float v = row_logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_vals[tid] = best_v;
    s_idxs[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = tg_size / 2u; offset > 0u; offset >>= 1u) {
        if (tid < offset) {
            float rv = s_vals[tid + offset];
            uint ri = s_idxs[tid + offset];
            if (rv > s_vals[tid] || (rv == s_vals[tid] && ri < s_idxs[tid])) {
                s_vals[tid] = rv;
                s_idxs[tid] = ri;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint p_off = row * num_tgs.x + tgid.x;
        partial_vals[p_off] = s_vals[0];
        partial_idxs[p_off] = s_idxs[0];
    }
}

kernel void argmax_stage2(
    const device float* partial_vals [[buffer(0)]],
    const device uint* partial_idxs  [[buffer(1)]],
    device uint* out_tokens          [[buffer(2)]],
    constant uint& num_partials      [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint2 tg_size_v                  [[threads_per_threadgroup]]
) {
    threadgroup float s_vals[256];
    threadgroup uint  s_idxs[256];

    uint tg_size = tg_size_v.x;
    uint row = tgid.y;
    uint p_base = row * num_partials;

    float best_v = (tid < num_partials) ? partial_vals[p_base + tid] : -INFINITY;
    uint  best_i = (tid < num_partials) ? partial_idxs[p_base + tid] : 0u;
    s_vals[tid] = best_v;
    s_idxs[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = tg_size / 2u; offset > 0u; offset >>= 1u) {
        if (tid < offset) {
            float rv = s_vals[tid + offset];
            uint ri = s_idxs[tid + offset];
            if (rv > s_vals[tid] || (rv == s_vals[tid] && ri < s_idxs[tid])) {
                s_vals[tid] = rv;
                s_idxs[tid] = ri;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_tokens[row] = s_idxs[0];
    }
}

