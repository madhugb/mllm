#include "common.h"

// ============================================================================
// 9. Qwen 3.5 Hybrid Kernels: Gated Attention, Interleaved M-RoPE,
//    Gated DeltaNet (Causal Conv1d + L2-Norm + State Recurrence + Gated RMSNorm),
//    Sparse 256-Expert MoE (Router Top-K + Stacked Q4 SwiGLU + Weighted Down),
//    and Multimodal Vision Tower (LayerNorm + BF16 M5 GEMM + 2D RoPE Attn + GELU)
// ============================================================================

struct SplitQGateParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
};

/// Splits interleaved q_proj output [S, H, 2*D] into q [S, H, D] and gate [S, H, D].
kernel void split_q_and_gate(
    const device half* q_and_gate    [[buffer(0)]],
    device half* q_out               [[buffer(1)]],
    device half* gate_out            [[buffer(2)]],
    constant SplitQGateParams& p     [[buffer(3)]],
    uint3 gid                        [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (d >= p.head_dim || h >= p.n_heads || t >= p.seq_len) return;
    uint src_head_base = (t * p.n_heads + h) * (p.head_dim * 2u);
    uint dst_idx = (t * p.n_heads + h) * p.head_dim + d;
    q_out[dst_idx] = q_and_gate[src_head_base + d];
    gate_out[dst_idx] = q_and_gate[src_head_base + p.head_dim + d];
}

/// Elementwise `x[i] *= sigmoid(gate[i])` in FP32, storing F16.
kernel void mul_sigmoid_inplace(
    device half* x                   [[buffer(0)]],
    const device half* gate          [[buffer(1)]],
    constant uint& count             [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid < count) {
        float g = float(gate[gid]);
        float s = 1.0f / (1.0f + fast::exp(-g));
        x[gid] = half(float(x[gid]) * s);
    }
}

struct MRopeParams {
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint start_pos;
    uint seq_len;
    uint max_seq_len;
};

/// Partial interleaved M-RoPE on Q [S, n_heads, head_dim] in-place.
/// `position_ids` has shape [3, seq_len] (t, h, w axes); `selector` has length rotary_dim/2 (values 0,1,2).
kernel void mrope_partial_inplace(
    device half* x                   [[buffer(0)]],
    const device int* position_ids   [[buffer(1)]],
    const device uint* selector      [[buffer(2)]],
    const device float* inv_freq     [[buffer(3)]],
    constant MRopeParams& p          [[buffer(4)]],
    uint3 gid                        [[thread_position_in_grid]]
) {
    uint half_rot = p.rotary_dim / 2u;
    uint i = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (i >= half_rot || h >= p.n_heads || t >= p.seq_len) return;

    uint axis = selector[i];
    float pos = float(position_ids[axis * p.seq_len + t]);
    float angle = pos * inv_freq[i];
    float c = cos(angle);
    float s = sin(angle);

    uint base = (t * p.n_heads + h) * p.head_dim;
    float x0 = float(x[base + i]);
    float x1 = float(x[base + i + half_rot]);
    x[base + i]            = half(x0 * c - x1 * s);
    x[base + i + half_rot] = half(x1 * c + x0 * s);
}

/// Fused Partial Interleaved M-RoPE on K + F16 KV Cache Write (handles rotary_dim <= head_dim).
/// Grid: (head_dim, n_kv_heads, seq_len).
kernel void mrope_k_and_kv_write(
    const device half* k_in          [[buffer(0)]],
    const device half* v_in          [[buffer(1)]],
    device half* k_cache             [[buffer(2)]],
    device half* v_cache             [[buffer(3)]],
    const device int* position_ids   [[buffer(4)]],
    const device uint* selector      [[buffer(5)]],
    const device float* inv_freq     [[buffer(6)]],
    constant MRopeParams& p          [[buffer(7)]],
    uint3 gid                        [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (d >= p.head_dim || h >= p.n_heads || t >= p.seq_len) return;

    uint pos_cache = p.start_pos + t;
    uint src_base = (t * p.n_heads + h) * p.head_dim;
    uint dst_base = (h * p.max_seq_len + pos_cache) * p.head_dim;

    v_cache[dst_base + d] = v_in[src_base + d];

    uint half_rot = p.rotary_dim / 2u;
    if (d < half_rot) {
        uint axis = selector[d];
        float pos = float(position_ids[axis * p.seq_len + t]);
        float angle = pos * inv_freq[d];
        float c = cos(angle);
        float s = sin(angle);
        float k0 = float(k_in[src_base + d]);
        float k1 = float(k_in[src_base + d + half_rot]);
        k_cache[dst_base + d]            = half(k0 * c - k1 * s);
        k_cache[dst_base + d + half_rot] = half(k1 * c + k0 * s);
    } else if (d >= p.rotary_dim) {
        k_cache[dst_base + d] = k_in[src_base + d];
    }
}

struct FusedMRopeNormParams {
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint start_pos;
    uint seq_len;
    uint max_seq_len;
    float eps;
};

/// Fused Split(Q, Gate) + Per-Head RMSNorm(Q) + Partial Interleaved M-RoPE(Q) in ONE dispatch!
/// Grid: (n_heads, seq_len, 1), TG: (32, 1, 1) (supports head_dim <= 256).
kernel void q_split_norm_mrope(
    const device half* q_and_gate    [[buffer(0)]],
    const device float* q_norm       [[buffer(1)]],
    const device int* position_ids   [[buffer(2)]],
    const device uint* selector      [[buffer(3)]],
    const device float* inv_freq     [[buffer(4)]],
    device half* q_out               [[buffer(5)]],
    device half* gate_out            [[buffer(6)]],
    constant FusedMRopeNormParams& p [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.seq_len) return;

    threadgroup float q_sh[256];
    uint src_base = (t * p.n_heads + h) * (p.head_dim * 2u);
    uint dst_base = (t * p.n_heads + h) * p.head_dim;

    float sum_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float qv = float(q_and_gate[src_base + d]);
        gate_out[dst_base + d] = q_and_gate[src_base + p.head_dim + d];
        q_sh[d] = qv;
        sum_sq = fma(qv, qv, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(sum_sq / float(p.head_dim) + p.eps);
    for (uint d = lane; d < p.head_dim; d += 32u) {
        q_sh[d] = q_sh[d] * inv_rms * q_norm[d];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = p.rotary_dim >> 1u;
    for (uint i = lane; i < half_rot; i += 32u) {
        uint axis = selector[i];
        float pos = float(position_ids[axis * p.seq_len + t]);
        float angle = pos * inv_freq[i];
        float c = cos(angle);
        float s = sin(angle);
        float x0 = q_sh[i];
        float x1 = q_sh[i + half_rot];
        q_out[dst_base + i]            = half(x0 * c - x1 * s);
        q_out[dst_base + i + half_rot] = half(x1 * c + x0 * s);
    }
    for (uint d = p.rotary_dim + lane; d < p.head_dim; d += 32u) {
        q_out[dst_base + d] = half(q_sh[d]);
    }
}

/// Fused Per-Head RMSNorm(K) + Partial Interleaved M-RoPE(K) + F16 KV Cache Write in ONE dispatch!
/// Grid: (n_kv_heads, seq_len, 1), TG: (32, 1, 1) (supports head_dim <= 256).
kernel void k_norm_mrope_kv_write(
    const device half* k_in          [[buffer(0)]],
    const device half* v_in          [[buffer(1)]],
    const device float* k_norm       [[buffer(2)]],
    const device int* position_ids   [[buffer(3)]],
    const device uint* selector      [[buffer(4)]],
    const device float* inv_freq     [[buffer(5)]],
    device half* k_cache             [[buffer(6)]],
    device half* v_cache             [[buffer(7)]],
    constant FusedMRopeNormParams& p [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.seq_len) return;

    threadgroup float k_sh[256];
    uint src_base = (t * p.n_heads + h) * p.head_dim;
    uint dst_base = (h * p.max_seq_len + (p.start_pos + t)) * p.head_dim;

    float sum_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float kv = float(k_in[src_base + d]);
        v_cache[dst_base + d] = v_in[src_base + d];
        k_sh[d] = kv;
        sum_sq = fma(kv, kv, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(sum_sq / float(p.head_dim) + p.eps);
    for (uint d = lane; d < p.head_dim; d += 32u) {
        k_sh[d] = k_sh[d] * inv_rms * k_norm[d];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = p.rotary_dim >> 1u;
    for (uint i = lane; i < half_rot; i += 32u) {
        uint axis = selector[i];
        float pos = float(position_ids[axis * p.seq_len + t]);
        float angle = pos * inv_freq[i];
        float c = cos(angle);
        float s = sin(angle);
        float x0 = k_sh[i];
        float x1 = k_sh[i + half_rot];
        k_cache[dst_base + i]            = half(x0 * c - x1 * s);
        k_cache[dst_base + i + half_rot] = half(x1 * c + x0 * s);
    }
    for (uint d = p.rotary_dim + lane; d < p.head_dim; d += 32u) {
        k_cache[dst_base + d] = half(k_sh[d]);
    }
}

struct Conv1dSplitParams {
    uint seq_len;
    uint conv_dim;
    uint key_dim;
    uint value_dim;
    uint kernel_size;
};

/// Causal depthwise Conv1d (kernel_size=4) + SiLU + Split into Q, K, V, updating conv_state [3, conv_dim] in-place.
/// 1 thread per channel `ch in 0..conv_dim`.
kernel void causal_conv1d_silu_split(
    const device half* qkv_in        [[buffer(0)]],
    device half* conv_state          [[buffer(1)]],
    const device float* conv_weight  [[buffer(2)]],
    device half* q_out               [[buffer(3)]],
    device half* k_out               [[buffer(4)]],
    device half* v_out               [[buffer(5)]],
    constant Conv1dSplitParams& p    [[buffer(6)]],
    uint ch                          [[thread_position_in_grid]]
) {
    if (ch >= p.conv_dim) return;

    float s0 = float(conv_state[0u * p.conv_dim + ch]);
    float s1 = float(conv_state[1u * p.conv_dim + ch]);
    float s2 = float(conv_state[2u * p.conv_dim + ch]);

    uint wb = ch * 4u;
    float w0 = conv_weight[wb + 0u];
    float w1 = conv_weight[wb + 1u];
    float w2 = conv_weight[wb + 2u];
    float w3 = conv_weight[wb + 3u];

    for (uint t = 0u; t < p.seq_len; ++t) {
        float x_cur = float(qkv_in[t * p.conv_dim + ch]);
        float val = fma(s0, w0, fma(s1, w1, fma(s2, w2, x_cur * w3)));
        val = val / (1.0f + fast::exp(-val));
        half hval = half(val);

        if (ch < p.key_dim) {
            q_out[t * p.key_dim + ch] = hval;
        } else if (ch < p.key_dim * 2u) {
            k_out[t * p.key_dim + (ch - p.key_dim)] = hval;
        } else {
            v_out[t * p.value_dim + (ch - p.key_dim * 2u)] = hval;
        }

        s0 = s1;
        s1 = s2;
        s2 = x_cur;
    }

    conv_state[0u * p.conv_dim + ch] = half(s0);
    conv_state[1u * p.conv_dim + ch] = half(s1);
    conv_state[2u * p.conv_dim + ch] = half(s2);
}

/// Snapshot-recording variant of `causal_conv1d_silu_split` for zero-replay speculative verification:
/// saves `conv_state` after each token `t` into `snap_out [seq_len, 3, conv_dim]`.
kernel void causal_conv1d_silu_split_snap(
    const device half* qkv_in        [[buffer(0)]],
    device half* conv_state          [[buffer(1)]],
    const device float* conv_weight  [[buffer(2)]],
    device half* q_out               [[buffer(3)]],
    device half* k_out               [[buffer(4)]],
    device half* v_out               [[buffer(5)]],
    device half* snap_out            [[buffer(6)]],
    constant Conv1dSplitParams& p    [[buffer(7)]],
    uint ch                          [[thread_position_in_grid]]
) {
    if (ch >= p.conv_dim) return;

    float s0 = float(conv_state[0u * p.conv_dim + ch]);
    float s1 = float(conv_state[1u * p.conv_dim + ch]);
    float s2 = float(conv_state[2u * p.conv_dim + ch]);

    uint wb = ch * 4u;
    float w0 = conv_weight[wb + 0u];
    float w1 = conv_weight[wb + 1u];
    float w2 = conv_weight[wb + 2u];
    float w3 = conv_weight[wb + 3u];
    uint state_stride = 3u * p.conv_dim;

    for (uint t = 0u; t < p.seq_len; ++t) {
        float x_cur = float(qkv_in[t * p.conv_dim + ch]);
        float val = fma(s0, w0, fma(s1, w1, fma(s2, w2, x_cur * w3)));
        val = val / (1.0f + fast::exp(-val));
        half hval = half(val);

        if (ch < p.key_dim) {
            q_out[t * p.key_dim + ch] = hval;
        } else if (ch < p.key_dim * 2u) {
            k_out[t * p.key_dim + (ch - p.key_dim)] = hval;
        } else {
            v_out[t * p.value_dim + (ch - p.key_dim * 2u)] = hval;
        }

        s0 = s1;
        s1 = s2;
        s2 = x_cur;
        if (t + 1u < p.seq_len) {
            device half* sn = snap_out + t * state_stride;
            sn[0u * p.conv_dim + ch] = half(s0);
            sn[1u * p.conv_dim + ch] = half(s1);
            sn[2u * p.conv_dim + ch] = half(s2);
        }
    }

    conv_state[0u * p.conv_dim + ch] = half(s0);
    conv_state[1u * p.conv_dim + ch] = half(s1);
    conv_state[2u * p.conv_dim + ch] = half(s2);
}

struct L2NormQkParams {
    uint seq_len;
    uint num_k_heads;
    uint head_k_dim;
    float q_scale;
};

/// L2-normalizes DeltaNet Q (with 1/sqrt(Dk) scale) and K (unit norm) per head.
/// Grid: (num_k_heads, seq_len, 2), TG: (32, 1, 1).
kernel void l2_norm_qk_deltanet(
    device half* q                   [[buffer(0)]],
    device half* k                   [[buffer(1)]],
    constant L2NormQkParams& p       [[buffer(2)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint hk = tgid.x;
    uint t = tgid.y;
    uint is_k = tgid.z;
    if (hk >= p.num_k_heads || t >= p.seq_len) return;

    device half* buf = (is_k == 0u) ? q : k;
    float mult = (is_k == 0u) ? p.q_scale : 1.0f;
    uint base = (t * p.num_k_heads + hk) * p.head_k_dim;

    float sum_sq = 0.0f;
    for (uint i = lane; i < p.head_k_dim; i += 32u) {
        float v = float(buf[base + i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    float inv = rsqrt(sum_sq + 1e-6f) * mult;
    for (uint i = lane; i < p.head_k_dim; i += 32u) {
        buf[base + i] = half(float(buf[base + i]) * inv);
    }
}

struct DeltaNetParams {
    uint seq_len;
    uint num_k_heads;
    uint num_v_heads;
    uint head_k_dim;
    uint head_v_dim;
};

/// Fused Decode-Only (`seq_len == 1`, `Dk == 128`, `Dv == 128`) Qwen 3.5 Gated DeltaNet:
/// L2Norm(Q,K) + float4-Vectorized State Recurrence + RMSNorm(Y)*SiLU(Z) in ONE dispatch!
/// Eliminates 60 dispatches + 60 full GPU barriers + 4x uncoalesced scalar state traffic!
/// Grid: (Hv, 1, 1), TG: (256, 1, 1) [8 simdgroups, 16 Dv rows/sg, 128-bit float4 state I/O].

kernel void gated_delta_decode_fused(
    const device half* q_in          [[buffer(0)]],
    const device half* k_in          [[buffer(1)]],
    const device half* v_in          [[buffer(2)]],
    const device half* z_in          [[buffer(3)]],
    const device half* a_in          [[buffer(4)]],
    const device half* b_in          [[buffer(5)]],
    const device float* a_log        [[buffer(6)]],
    const device float* dt_bias      [[buffer(7)]],
    const device float* norm_w       [[buffer(8)]],
    device float* state_io           [[buffer(9)]],
    device half* out                 [[buffer(10)]],
    constant DeltaNetFusedParams& p  [[buffer(11)]],
    uint hv                          [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    if (hv >= p.num_v_heads) return;
    uint hk = hv / (p.num_v_heads / p.num_k_heads);

    threadgroup float q_s[128];
    threadgroup float k_s[128];
    threadgroup float y_s[128];

    // 1. L2-normalize Q[hk] (* q_scale) on sg 0 and K[hk] on sg 1 in parallel!
    if (sg == 0u) {
        const device half4* q4 = (const device half4*)(q_in + hk * 128u);
        float4 qv = float4(q4[lane]);
        float sq = simd_sum(dot(qv, qv));
        float inv = rsqrt(sq + 1e-6f) * p.q_scale;
        ((threadgroup float4*)q_s)[lane] = qv * inv;
    } else if (sg == 1u) {
        const device half4* k4 = (const device half4*)(k_in + hk * 128u);
        float4 kv = float4(k4[lane]);
        float sq = simd_sum(dot(kv, kv));
        float inv = rsqrt(sq + 1e-6f);
        ((threadgroup float4*)k_s)[lane] = kv * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = ((const threadgroup float4*)q_s)[lane];
    float4 kv = ((const threadgroup float4*)k_s)[lane];

    float av = float(a_in[hv]) + dt_bias[hv];
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float g = exp(-exp(a_log[hv]) * sp);
    float beta = 1.0f / (1.0f + exp(-float(b_in[hv])));

    const device half* v_ptr = v_in + hv * 128u;
    device float4* s_head = (device float4*)(state_io + hv * 128u * 128u);

    // 2. Vectorized float4 state update (8 simdgroups x 16 rows = 128 Dv rows, 100% coalesced!)
    for (uint dv = sg; dv < 128u; dv += 8u) {
        device float4* s_row = s_head + dv * 32u;
        float4 st = s_row[lane] * g;
        float kv_mem = simd_sum(dot(st, kv));
        float delta = (float(v_ptr[dv]) - kv_mem) * beta;
        st = fma(kv, float4(delta), st);
        s_row[lane] = st;
        float out_v = simd_sum(dot(st, qv));
        if (lane == 0u) y_s[dv] = out_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Per-head RMSNorm(y_s, norm_w, eps) * silu(z[hv]) -> out[hv]!
    if (sg == 0u) {
        float4 yv = ((const threadgroup float4*)y_s)[lane];
        float sq = simd_sum(dot(yv, yv));
        float inv_rms = rsqrt(sq / 128.0f + p.eps);
        float4 nw = ((const device float4*)norm_w)[lane];
        float4 zv = float4(((const device half4*)(z_in + hv * 128u))[lane]);
        float4 silu_z = zv / (float4(1.0f) + fast::exp(-zv));
        ((device half4*)(out + hv * 128u))[lane] = half4(yv * inv_rms * nw * silu_z);
    }
}

/// Exact Qwen 3.5 Gated DeltaNet state recurrence (prefill & decode, FP32 state in registers).
/// Grid: (1, Dv/4, Hv), TG: (32, 4, 1) -> 1 simdgroup per (hv, dv) state row (Dk=128 -> 4 floats/lane).
kernel void gated_delta_recurrence(
    const device half* q             [[buffer(0)]],
    const device half* k             [[buffer(1)]],
    const device half* v             [[buffer(2)]],
    const device half* a_in          [[buffer(3)]],
    const device half* b_in          [[buffer(4)]],
    const device float* a_log        [[buffer(5)]],
    const device float* dt_bias      [[buffer(6)]],
    device float* state_io           [[buffer(7)]],
    device half* y_out               [[buffer(8)]],
    constant DeltaNetParams& p       [[buffer(9)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint3 tid_v                      [[thread_position_in_threadgroup]]
) {
    uint lane = tid_v.x;              // 0..31
    uint dv = tgid.y * 4u + tid_v.y;  // 0..Dv-1
    uint hv = tgid.z;                 // 0..Hv-1
    if (dv >= p.head_v_dim || hv >= p.num_v_heads) return;

    uint hk = hv / (p.num_v_heads / p.num_k_heads);
    uint dk = p.head_k_dim;
    uint n_per_t = dk / 32u;          // 4 for Dk=128

    device float* s_row = state_io + (hv * p.head_v_dim + dv) * dk;
    float st[8];
    for (uint i = 0u; i < n_per_t; ++i) {
        st[i] = s_row[lane * n_per_t + i];
    }

    float neg_exp_a = -exp(a_log[hv]);
    float dt_b = dt_bias[hv];

    const device half* q_ptr = q + hk * dk;
    const device half* k_ptr = k + hk * dk;
    const device half* v_ptr = v + hv * p.head_v_dim;
    device half* y_ptr = y_out + hv * p.head_v_dim;
    const device half* a_ptr = a_in + hv;
    const device half* b_ptr = b_in + hv;

    uint qk_stride = p.num_k_heads * dk;
    uint v_stride  = p.num_v_heads * p.head_v_dim;

    for (uint t = 0u; t < p.seq_len; ++t) {
        float av = float(a_ptr[0]) + dt_b;
        float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
        float g = exp(neg_exp_a * sp);
        float beta = 1.0f / (1.0f + exp(-float(b_ptr[0])));

        float kv_mem = 0.0f;
        for (uint i = 0u; i < n_per_t; ++i) {
            uint s_idx = lane * n_per_t + i;
            st[i] *= g;
            kv_mem = fma(st[i], float(k_ptr[s_idx]), kv_mem);
        }
        kv_mem = simd_sum(kv_mem);

        float delta = (float(v_ptr[dv]) - kv_mem) * beta;

        float out_v = 0.0f;
        for (uint i = 0u; i < n_per_t; ++i) {
            uint s_idx = lane * n_per_t + i;
            st[i] = fma(float(k_ptr[s_idx]), delta, st[i]);
            out_v = fma(st[i], float(q_ptr[s_idx]), out_v);
        }
        out_v = simd_sum(out_v);
        if (lane == 0u) {
            y_ptr[dv] = half(out_v);
        }

        q_ptr += qk_stride;
        k_ptr += qk_stride;
        v_ptr += v_stride;
        y_ptr += v_stride;
        a_ptr += p.num_v_heads;
        b_ptr += p.num_v_heads;
    }

    for (uint i = 0u; i < n_per_t; ++i) {
        s_row[lane * n_per_t + i] = st[i];
    }
}

/// Packed Multi-Row Gated DeltaNet Prefill Kernel for Dk == 128 (seq_len > 1).
/// Packs 8 Dv rows per 32-lane simdgroup (4 lanes/row, 32 FP32 state elements/lane),
/// reducing simdgroup count 8x, shuffle depth from 5 -> 2 (xor 1, 2), and Q/K/a/b reads 8x!
/// Grid: (1, Dv.div_ceil(32), Hv), TG: (32, 4, 1).
kernel void gated_delta_recurrence_packed(
    const device half* q             [[buffer(0)]],
    const device half* k             [[buffer(1)]],
    const device half* v             [[buffer(2)]],
    const device half* a_in          [[buffer(3)]],
    const device half* b_in          [[buffer(4)]],
    const device float* a_log        [[buffer(5)]],
    const device float* dt_bias      [[buffer(6)]],
    device float* state_io           [[buffer(7)]],
    device half* y_out               [[buffer(8)]],
    constant DeltaNetParams& p       [[buffer(9)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint3 tid_v                      [[thread_position_in_threadgroup]]
) {
    constexpr uint ROWS_PER_SG = 8u;
    constexpr uint VALS_PER_LANE = 32u; // Dk=128 / 4

    uint lane = tid_v.x;                // 0..31
    uint sg_id = tid_v.y;               // 0..3
    uint row_in_sg = lane >> 2u;        // 0..7
    uint lane_in_row = lane & 3u;       // 0..3
    uint dv = (tgid.y * 4u + sg_id) * ROWS_PER_SG + row_in_sg;
    uint hv = tgid.z;
    if (dv >= p.head_v_dim || hv >= p.num_v_heads) return;

    uint hk = hv / (p.num_v_heads / p.num_k_heads);
    uint k_off = lane_in_row * VALS_PER_LANE;

    device float4* s_row4 = (device float4*)(state_io + (hv * p.head_v_dim + dv) * 128u + k_off);
    float4 st[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        st[i] = s_row4[i];
    }

    float neg_exp_a = -exp(a_log[hv]);
    float dt_b = dt_bias[hv];

    const device half* q_ptr = q + hk * 128u + k_off;
    const device half* k_ptr = k + hk * 128u + k_off;
    const device half* v_ptr = v + hv * p.head_v_dim;
    device half* y_ptr = y_out + hv * p.head_v_dim;
    const device half* a_ptr = a_in + hv;
    const device half* b_ptr = b_in + hv;

    uint qk_stride = p.num_k_heads * 128u;
    uint v_stride  = p.num_v_heads * p.head_v_dim;

    for (uint t = 0u; t < p.seq_len; ++t) {
        float g = 0.0f;
        float beta = 0.0f;
        if (lane == 0u) {
            float av = float(a_ptr[0]) + dt_b;
            float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
            g = exp(neg_exp_a * sp);
            beta = 1.0f / (1.0f + exp(-float(b_ptr[0])));
        }
        g = simd_broadcast(g, 0);
        beta = simd_broadcast(beta, 0);

        const device half4* k4 = (const device half4*)k_ptr;
        half4 kh[8];
        float kv_mem = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            kh[i] = k4[i];
            st[i] *= g;
            kv_mem += dot(st[i], float4(kh[i]));
        }
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        float delta = (float(v_ptr[dv]) - kv_mem) * beta;

        const device half4* q4 = (const device half4*)q_ptr;
        float out_v = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            st[i] = fma(float4(kh[i]), float4(delta), st[i]);
            out_v += dot(st[i], float4(q4[i]));
        }
        out_v += simd_shuffle_xor(out_v, 1);
        out_v += simd_shuffle_xor(out_v, 2);
        if (lane_in_row == 0u) {
            y_ptr[dv] = half(out_v);
        }

        q_ptr += qk_stride;
        k_ptr += qk_stride;
        v_ptr += v_stride;
        y_ptr += v_stride;
        a_ptr += p.num_v_heads;
        b_ptr += p.num_v_heads;
    }

    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        s_row4[i] = st[i];
    }
}

/// Snapshot-recording variant of `gated_delta_recurrence_packed` for zero-replay speculative verification:
/// writes `st` after each `t < seq_len - 1` into `snap_out [seq_len - 1, Hv, Dv, 128]`.
kernel void gated_delta_recurrence_packed_snap(
    const device half* q             [[buffer(0)]],
    const device half* k             [[buffer(1)]],
    const device half* v             [[buffer(2)]],
    const device half* a_in          [[buffer(3)]],
    const device half* b_in          [[buffer(4)]],
    const device float* a_log        [[buffer(5)]],
    const device float* dt_bias      [[buffer(6)]],
    device float* state_io           [[buffer(7)]],
    device half* y_out               [[buffer(8)]],
    device float* snap_out           [[buffer(9)]],
    constant DeltaNetParams& p       [[buffer(10)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint3 tid_v                      [[thread_position_in_threadgroup]]
) {
    constexpr uint ROWS_PER_SG = 8u;
    constexpr uint VALS_PER_LANE = 32u;

    uint lane = tid_v.x;
    uint sg_id = tid_v.y;
    uint row_in_sg = lane >> 2u;
    uint lane_in_row = lane & 3u;
    uint dv = (tgid.y * 4u + sg_id) * ROWS_PER_SG + row_in_sg;
    uint hv = tgid.z;
    if (dv >= p.head_v_dim || hv >= p.num_v_heads) return;

    uint hk = hv / (p.num_v_heads / p.num_k_heads);
    uint k_off = lane_in_row * VALS_PER_LANE;
    uint state_elems = p.num_v_heads * p.head_v_dim * 128u;
    uint row_off = (hv * p.head_v_dim + dv) * 128u + k_off;

    device float4* s_row4 = (device float4*)(state_io + row_off);
    float4 st[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) st[i] = s_row4[i];

    float neg_exp_a = -exp(a_log[hv]);
    float dt_b = dt_bias[hv];
    const device half* q_ptr = q + hk * 128u + k_off;
    const device half* k_ptr = k + hk * 128u + k_off;
    const device half* v_ptr = v + hv * p.head_v_dim;
    device half* y_ptr = y_out + hv * p.head_v_dim;
    const device half* a_ptr = a_in + hv;
    const device half* b_ptr = b_in + hv;

    uint qk_stride = p.num_k_heads * 128u;
    uint v_stride  = p.num_v_heads * p.head_v_dim;

    for (uint t = 0u; t < p.seq_len; ++t) {
        float g = 0.0f;
        float beta = 0.0f;
        if (lane == 0u) {
            float av = float(a_ptr[0]) + dt_b;
            float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
            g = exp(neg_exp_a * sp);
            beta = 1.0f / (1.0f + exp(-float(b_ptr[0])));
        }
        g = simd_broadcast(g, 0);
        beta = simd_broadcast(beta, 0);

        const device half4* k4 = (const device half4*)k_ptr;
        half4 kh[8];
        float kv_mem = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            kh[i] = k4[i];
            st[i] *= g;
            kv_mem += dot(st[i], float4(kh[i]));
        }
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        float delta = (float(v_ptr[dv]) - kv_mem) * beta;

        const device half4* q4 = (const device half4*)q_ptr;
        float out_v = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            st[i] = fma(float4(kh[i]), float4(delta), st[i]);
            out_v += dot(st[i], float4(q4[i]));
        }
        out_v += simd_shuffle_xor(out_v, 1);
        out_v += simd_shuffle_xor(out_v, 2);
        if (lane_in_row == 0u) y_ptr[dv] = half(out_v);

        if (t + 1u < p.seq_len) {
            device float4* sn4 = (device float4*)(snap_out + t * state_elems + row_off);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sn4[i] = st[i];
        }

        q_ptr += qk_stride;
        k_ptr += qk_stride;
        v_ptr += v_stride;
        y_ptr += v_stride;
        a_ptr += p.num_v_heads;
        b_ptr += p.num_v_heads;
    }

    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) s_row4[i] = st[i];
}

#if __METAL_VERSION__ >= 400
/// Stage 1 of 3-Stage Metal 4 Chunked WY Gated DeltaNet Prefill (`C = 32`, `Dk = 128`, `Dv = 128`).
/// 100% parallel across ALL `(N_chunks, Hv)` threadgroups (ZERO inter-chunk dependency, ZERO redundant K@K^T!).
/// Computes per-chunk cumulative decay `g_cum`, `T = (I + tril(beta * exp(g_i-g_j) * K@K^T))^{-1}`,
/// `wy_u = T @ (beta * V)`, and `wy_w = T @ (beta * exp(g_cum) * K)`.
/// Grid: (ceil(seq_len / 32), Hv, 1), TG: (128, 1, 1) (14.25 KB TG mem -> 2 TGs/core!).
kernel void gated_delta_wy_prep_m4(
    const device half* k             [[buffer(0)]],
    const device half* v             [[buffer(1)]],
    const device half* a_in          [[buffer(2)]],
    const device half* b_in          [[buffer(3)]],
    const device float* a_log        [[buffer(4)]],
    const device float* dt_bias      [[buffer(5)]],
    device half* wy_u                [[buffer(6)]],
    device half* wy_w                [[buffer(7)]],
    device float* wy_g               [[buffer(8)]],
    constant DeltaNetParams& p       [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    constexpr int C = 32;
    constexpr int D = 128;

    uint t0 = tgid.x * uint(C);
    uint hv = tgid.y;
    if (t0 >= p.seq_len || hv >= p.num_v_heads) return;
    uint L = min(uint(C), p.seq_len - t0);
    bool full_c = (L == uint(C));
    uint hk = hv / (p.num_v_heads / p.num_k_heads);
    uint qk_stride = p.num_k_heads * uint(D);
    uint v_stride = p.num_v_heads * p.head_v_dim;

    threadgroup float A_s[C * C];  // 4 KB
    threadgroup half  T_h[C * C];  // 2 KB
    threadgroup half  B_s[C * D];  // 8 KB (reused for B_V then B_K)
    threadgroup float g_cum[C];    // 128 B
    threadgroup float beta_s[C];   // 128 B

    float neg_exp_a = -exp(a_log[hv]);
    float dt_b = dt_bias[hv];

    if (sg == 0u) {
        float gl = 0.0f;
        float bt = 0.0f;
        if (lane < L) {
            float av = float(a_in[(t0 + lane) * p.num_v_heads + hv]) + dt_b;
            float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
            gl = neg_exp_a * sp;
            bt = 1.0f / (1.0f + exp(-float(b_in[(t0 + lane) * p.num_v_heads + hv])));
        }
        float up1 = simd_shuffle_up(gl, 1u);  if (lane >= 1u)  gl += up1;
        float up2 = simd_shuffle_up(gl, 2u);  if (lane >= 2u)  gl += up2;
        float up4 = simd_shuffle_up(gl, 4u);  if (lane >= 4u)  gl += up4;
        float up8 = simd_shuffle_up(gl, 8u);  if (lane >= 8u)  gl += up8;
        float up16 = simd_shuffle_up(gl, 16u); if (lane >= 16u) gl += up16;
        g_cum[lane] = gl;
        beta_s[lane] = bt;
        if (lane < L) {
            wy_g[hv * p.seq_len + t0 + lane] = gl;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. K @ K^T directly from device memory (32x32x128)
    constexpr auto kk_desc = matmul2d_descriptor(C, C, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<kk_desc, execution_simdgroups<4>> kk_op;
    using StaticTK = tensor<device half, extents<int, D, C>, tensor_inline>;
    auto kkT = kk_op.template get_destination_cooperative_tensor<StaticTK, StaticTK, float>();

    device half* kd = const_cast<device half*>(k) + t0 * qk_stride + hk * uint(D);
    if (full_c) {
        StaticTK tK(kd, extents<int, D, C>(), array<int, 2>{1, int(qk_stride)});
        kk_op.run(tK, tK, kkT);
    } else {
        auto tK = tensor<device half, dextents<int, 2>, tensor_inline>(
            kd, dextents<int, 2>(D, int(L)), array<int, 2>{1, int(qk_stride)});
        kk_op.run(tK, tK, kkT);
    }

    #pragma unroll
    for (uint16_t i = 0; i < kkT.get_capacity(); ++i) {
        if (kkT.is_valid_element(i)) {
            auto idx = kkT.get_multidimensional_index(i);
            uint row = uint(idx[1]);
            uint col = uint(idx[0]);
            A_s[row * uint(C) + col] = (col < row && row < L)
                ? (beta_s[row] * fast::exp(g_cum[row] - g_cum[col]) * kkT[i])
                : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Unit lower-triangular inversion T = (I + A)^{-1} in-place in A_s (sg 0)
    if (sg == 0u) {
        A_s[0] = 1.0f;
        for (uint r = 1u; r < L; ++r) {
            float a_rc = (lane < r) ? A_s[r * uint(C) + lane] : 0.0f;
            float val = -a_rc;
            for (uint m = 1u; m < r; ++m) {
                float a_rm = simd_shuffle(a_rc, m);
                if (lane < m) {
                    val = fma(-a_rm, A_s[m * uint(C) + lane], val);
                }
            }
            if (lane < r) {
                A_s[r * uint(C) + lane] = val;
            } else if (lane == r) {
                A_s[r * uint(C) + r] = 1.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < uint(C * C); idx += 128u) {
        uint row = idx >> 5u;
        uint col = idx & 31u;
        T_h[idx] = (col <= row && row < L) ? half(A_s[idx]) : half(0.0h);
    }

    // 3. Load B_V = beta * V into B_s [32, 128] -> U = T_h @ B_s -> store to wy_u
    for (uint idx4 = tid; idx4 < uint(C * D / 4); idx4 += 128u) {
        uint r = idx4 >> 5u;
        uint c4 = idx4 & 31u;
        threadgroup half4* dst4 = (threadgroup half4*)(B_s + r * uint(D));
        if (r < L) {
            const device half4* src4 = (const device half4*)(v + (t0 + r) * v_stride + hv * uint(D));
            dst4[c4] = half4(float4(src4[c4]) * beta_s[r]);
        } else {
            dst4[c4] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto tb_desc = matmul2d_descriptor(C, D, C, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<tb_desc, execution_simdgroups<4>> tb_op;
    auto tTh = tensor<threadgroup half, extents<int, C, C>, tensor_inline>(T_h, extents<int, C, C>());
    auto tBs = tensor<threadgroup half, extents<int, D, C>, tensor_inline>(B_s, extents<int, D, C>());
    auto outT = tb_op.template get_destination_cooperative_tensor<decltype(tTh), decltype(tBs), float>();

    tb_op.run(tTh, tBs, outT);
    device half* u_head = wy_u + hv * p.seq_len * uint(D);
    #pragma unroll
    for (uint16_t i = 0; i < outT.get_capacity(); ++i) {
        if (outT.is_valid_element(i)) {
            auto idx = outT.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < L) {
                u_head[(t0 + r) * uint(D) + d] = half(outT[i]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Load B_K = beta * exp(g_cum) * K into B_s [32, 128] -> W = T_h @ B_s -> store to wy_w (head-major)
    for (uint idx4 = tid; idx4 < uint(C * D / 4); idx4 += 128u) {
        uint r = idx4 >> 5u;
        uint c4 = idx4 & 31u;
        threadgroup half4* dst4 = (threadgroup half4*)(B_s + r * uint(D));
        if (r < L) {
            const device half4* src4 = (const device half4*)(k + (t0 + r) * qk_stride + hk * uint(D));
            float sc = beta_s[r] * fast::exp(g_cum[r]);
            dst4[c4] = half4(float4(src4[c4]) * sc);
        } else {
            dst4[c4] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tb_op.run(tTh, tBs, outT);
    device half* w_head = wy_w + hv * p.seq_len * uint(D);
    #pragma unroll
    for (uint16_t i = 0; i < outT.get_capacity(); ++i) {
        if (outT.is_valid_element(i)) {
            auto idx = outT.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < L) {
                w_head[(t0 + r) * uint(D) + d] = half(outT[i]);
            }
        }
    }
}

/// Stage 2 of 3-Stage Metal 4 Chunked WY Gated DeltaNet Prefill (`C = 32`, `Dv_tile = 32`, `Dk = 128`).
/// Pure inter-chunk recurrence over ONLY `ceil(seq_len / 32)` chunks (32x fewer sequential steps!).
/// Keeps FP32 state `S_tile` in REGISTERS and reuses 8 KB `S_h` for `K_decay` -> ONLY 10.1 KB TG mem!
/// Grid: (Dv / 32, Hv, 1), TG: (128, 1, 1).
kernel void gated_delta_wy_state_m4(
    const device half* q             [[buffer(0)]],
    const device half* k             [[buffer(1)]],
    device half* wy_u                [[buffer(2)]], // head-major [Hv, seq, 128]: in U, out v_new
    const device half* wy_w          [[buffer(3)]], // head-major [Hv, seq, 128]: in W
    const device float* wy_g         [[buffer(4)]], // head-major [Hv, seq]: in g_cum
    device float* state_io           [[buffer(5)]],
    device half* y_out               [[buffer(6)]], // out: O_inter
    constant DeltaNetParams& p       [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    constexpr int C = 32;
    constexpr int DV_T = 32;
    constexpr int DK = 128;

    uint dv_base = tgid.x * uint(DV_T);
    uint hv = tgid.y;
    if (dv_base >= p.head_v_dim || hv >= p.num_v_heads) return;
    uint hk = hv / (p.num_v_heads / p.num_k_heads);
    uint qk_stride = p.num_k_heads * uint(DK);
    uint v_stride = p.num_v_heads * p.head_v_dim;
    device half* u_head = wy_u + hv * p.seq_len * uint(DK);
    device half* w_head = const_cast<device half*>(wy_w) + hv * p.seq_len * uint(DK);
    const device float* g_head = wy_g + hv * p.seq_len;

    threadgroup half  S_h[DV_T * DK]; // 8 KB (FP16 shadow of S_tile, reused for K_decay!)
    threadgroup half  V_s[C * DV_T];  // 2 KB (v_new)
    threadgroup float g_s[C];         // 128 B
    // Total TG memory = 10.1 KB -> 3 TGs resident per core!

    constexpr auto ws_desc = matmul2d_descriptor(C, DV_T, DK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<ws_desc, execution_simdgroups<4>> ws_op;
    constexpr auto ds_desc = matmul2d_descriptor(DV_T, DK, C, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<ds_desc, execution_simdgroups<4>> ds_op;

    using StaticTD = tensor<device half, extents<int, DK, C>, tensor_inline>;
    auto tSh = tensor<threadgroup half, extents<int, DK, DV_T>, tensor_inline>(S_h, extents<int, DK, DV_T>());
    auto tKd = tensor<threadgroup half, extents<int, DK, C>, tensor_inline>(S_h, extents<int, DK, C>());
    auto tVs = tensor<threadgroup half, extents<int, DV_T, C>, tensor_inline>(V_s, extents<int, DV_T, C>());

    auto wsT = ws_op.template get_destination_cooperative_tensor<StaticTD, decltype(tSh), float>();
    auto oT  = ws_op.template get_destination_cooperative_tensor<StaticTD, decltype(tSh), float>();
    auto sT  = ds_op.template get_destination_cooperative_tensor<decltype(tVs), decltype(tKd), float>();

    device float* st_base = state_io + (hv * p.head_v_dim + dv_base) * uint(DK);
    #pragma unroll
    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
        if (sT.is_valid_element(i)) {
            auto idx = sT.get_multidimensional_index(i);
            sT[i] = st_base[uint(idx[1]) * uint(DK) + uint(idx[0])];
        }
    }

    for (uint t0 = 0u; t0 < p.seq_len; t0 += uint(C)) {
        uint L = min(uint(C), p.seq_len - t0);
        bool full_c = (L == uint(C));

        if (tid < uint(C)) {
            g_s[tid] = (tid < L) ? g_head[t0 + tid] : 0.0f;
        }
        #pragma unroll
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto idx = sT.get_multidimensional_index(i);
                S_h[uint(idx[1]) * uint(DK) + uint(idx[0])] = half(sT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. wsT = W @ S_h^T (contiguous head-major!) and oT = Q @ S_h^T
        device half* wd = w_head + t0 * uint(DK);
        device half* qd = const_cast<device half*>(q) + t0 * qk_stride + hk * uint(DK);
        if (full_c) {
            StaticTD tW(wd, extents<int, DK, C>(), array<int, 2>{1, DK});
            StaticTD tQ(qd, extents<int, DK, C>(), array<int, 2>{1, int(qk_stride)});
            ws_op.run(tW, tSh, wsT);
            ws_op.run(tQ, tSh, oT);
        } else {
            auto tW = tensor<device half, dextents<int, 2>, tensor_inline>(
                wd, dextents<int, 2>(DK, int(L)), array<int, 2>{1, DK});
            auto tQ = tensor<device half, dextents<int, 2>, tensor_inline>(
                qd, dextents<int, 2>(DK, int(L)), array<int, 2>{1, int(qk_stride)});
            ws_op.run(tW, tSh, wsT);
            ws_op.run(tQ, tSh, oT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // ensure all threads finished reading S_h before K_decay overwrite

        #pragma unroll
        for (uint16_t i = 0; i < wsT.get_capacity(); ++i) {
            if (wsT.is_valid_element(i)) {
                auto idx = wsT.get_multidimensional_index(i);
                uint r = uint(idx[1]);
                uint c = uint(idx[0]);
                if (r < L) {
                    uint u_off = (t0 + r) * uint(DK) + dv_base + c;
                    half vn = half(float(u_head[u_off]) - wsT[i]);
                    V_s[r * uint(DV_T) + c] = vn;
                    u_head[u_off] = vn;
                } else {
                    V_s[r * uint(DV_T) + c] = half(0.0h);
                }
            }
        }
        #pragma unroll
        for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
            if (oT.is_valid_element(i)) {
                auto idx = oT.get_multidimensional_index(i);
                uint r = uint(idx[1]);
                uint c = uint(idx[0]);
                if (r < L) {
                    uint off = (t0 + r) * v_stride + hv * p.head_v_dim + dv_base + c;
                    y_out[off] = half(fast::exp(g_s[r]) * oT[i]);
                }
            }
        }

        // 2. Load K_decay = exp(g_last - g_cum) * K into S_h [32, 128] & decay sT in registers!
        float g_last = g_s[L - 1u];
        float g_last_exp = fast::exp(g_last);
        for (uint idx4 = tid; idx4 < uint(C * DK / 4); idx4 += 128u) {
            uint r = idx4 >> 5u;
            uint c4 = idx4 & 31u;
            threadgroup half4* dst4 = (threadgroup half4*)(S_h + r * uint(DK));
            if (r < L) {
                const device half4* src4 = (const device half4*)(k + (t0 + r) * qk_stride + hk * uint(DK));
                half sc = half(fast::exp(g_last - g_s[r]));
                dst4[c4] = src4[c4] * sc;
            } else {
                dst4[c4] = half4(0.0h);
            }
        }
        #pragma unroll
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) sT[i] *= g_last_exp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. sT += V_s^T @ K_d (32x128x32 multiply_accumulate directly in FP32 registers!)
        ds_op.run(tVs, tKd, sT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
        if (sT.is_valid_element(i)) {
            auto idx = sT.get_multidimensional_index(i);
            st_base[uint(idx[1]) * uint(DK) + uint(idx[0])] = sT[i];
        }
    }
}

/// Stage 3 of 3-Stage Metal 4 Chunked WY Gated DeltaNet Prefill (`C = 32`, `Dk = 128`, `Dv = 128`).
/// 100% parallel across ALL `(N_chunks, Hv)` threadgroups!
/// Computes `O_intra = tril(exp(g_i - g_j) * (Q @ K^T)) @ v_new` and adds to `y_out` (`O_inter`).
/// Grid: (ceil(seq_len / 32), Hv, 1), TG: (128, 1, 1) (only 2.1 KB TG mem!).
kernel void gated_delta_wy_intra_m4(
    const device half* q             [[buffer(0)]],
    const device half* k             [[buffer(1)]],
    const device half* wy_v_new      [[buffer(2)]], // head-major [Hv, seq, 128]
    const device float* wy_g         [[buffer(3)]], // head-major [Hv, seq]
    device half* y_out               [[buffer(4)]],
    constant DeltaNetParams& p       [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    constexpr int C = 32;
    constexpr int D = 128;

    uint t0 = tgid.x * uint(C);
    uint hv = tgid.y;
    if (t0 >= p.seq_len || hv >= p.num_v_heads) return;
    uint L = min(uint(C), p.seq_len - t0);
    bool full_c = (L == uint(C));
    uint hk = hv / (p.num_v_heads / p.num_k_heads);
    uint qk_stride = p.num_k_heads * uint(D);
    uint v_stride = p.num_v_heads * p.head_v_dim;
    const device float* g_head = wy_g + hv * p.seq_len;

    threadgroup half  P_h[C * C]; // 2 KB
    threadgroup float g_s[C];     // 128 B
    if (tid < uint(C)) {
        g_s[tid] = (tid < L) ? g_head[t0 + tid] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(C, C, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(C, D, C, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    using StaticTD = tensor<device half, extents<int, D, C>, tensor_inline>;
    auto tP = tensor<threadgroup half, extents<int, C, C>, tensor_inline>(P_h, extents<int, C, C>());
    auto qkT = qk_op.template get_destination_cooperative_tensor<StaticTD, StaticTD, float>();
    auto oT  = pv_op.template get_destination_cooperative_tensor<decltype(tP), StaticTD, float>();

    device half* qd = const_cast<device half*>(q) + t0 * qk_stride + hk * uint(D);
    device half* kd = const_cast<device half*>(k) + t0 * qk_stride + hk * uint(D);
    device half* vd = const_cast<device half*>(wy_v_new) + (hv * p.seq_len + t0) * uint(D);

    if (full_c) {
        StaticTD tQ(qd, extents<int, D, C>(), array<int, 2>{1, int(qk_stride)});
        StaticTD tK(kd, extents<int, D, C>(), array<int, 2>{1, int(qk_stride)});
        qk_op.run(tQ, tK, qkT);
    } else {
        auto tQ = tensor<device half, dextents<int, 2>, tensor_inline>(
            qd, dextents<int, 2>(D, int(L)), array<int, 2>{1, int(qk_stride)});
        auto tK = tensor<device half, dextents<int, 2>, tensor_inline>(
            kd, dextents<int, 2>(D, int(L)), array<int, 2>{1, int(qk_stride)});
        qk_op.run(tQ, tK, qkT);
    }

    #pragma unroll
    for (uint16_t i = 0; i < qkT.get_capacity(); ++i) {
        if (qkT.is_valid_element(i)) {
            auto idx = qkT.get_multidimensional_index(i);
            uint row = uint(idx[1]);
            uint col = uint(idx[0]);
            P_h[row * uint(C) + col] = (col <= row && row < L)
                ? half(fast::exp(g_s[row] - g_s[col]) * qkT[i])
                : half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (full_c) {
        StaticTD tV(vd, extents<int, D, C>(), array<int, 2>{1, D});
        pv_op.run(tP, tV, oT);
    } else {
        auto tV = tensor<device half, dextents<int, 2>, tensor_inline>(
            vd, dextents<int, 2>(D, int(L)), array<int, 2>{1, D});
        pv_op.run(tP, tV, oT);
    }

    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < L) {
                uint off = (t0 + r) * v_stride + hv * uint(D) + d;
                y_out[off] = half(float(y_out[off]) + oT[i]);
            }
        }
    }
}
#endif


/// Qwen3_5RMSNormGated: per-head RMSNorm(x, weight, eps) * silu(z) in FP32 -> F16.
/// Grid: (num_heads, seq_len, 1), TG: (32, 1, 1).
kernel void rms_norm_gated_silu(
    const device half* x             [[buffer(0)]],
    const device half* z             [[buffer(1)]],
    const device float* weight       [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant GatedRmsNormParams& p   [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.num_heads || t >= p.seq_len) return;

    uint base = (t * p.num_heads + h) * p.head_dim;
    float sum_sq = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) {
        float v = float(x[base + i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(sum_sq / float(p.head_dim) + p.eps);

    for (uint i = lane; i < p.head_dim; i += 32u) {
        float xn = float(x[base + i]) * inv_rms * weight[i];
        float zg = float(z[base + i]);
        float silu_z = zg / (1.0f + fast::exp(-zg));
        out[base + i] = half(xn * silu_z);
    }
}


/// Softmax + Top-K router selection (1 simdgroup per token, supports up to 512 experts).
kernel void moe_router_topk(
    const device float* logits       [[buffer(0)]],
    device uint* topk_ids            [[buffer(1)]],
    device float* topk_weights       [[buffer(2)]],
    constant MoeRouterParams& p      [[buffer(3)]],
    uint t                           [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (t >= p.seq_len) return;
    threadgroup float probs[512];

    const device float* row = logits + t * p.num_experts;
    float max_v = -INFINITY;
    for (uint e = lane; e < p.num_experts; e += 32u) {
        max_v = max(max_v, row[e]);
    }
    max_v = simd_max(max_v);

    float sum_e = 0.0f;
    for (uint e = lane; e < p.num_experts; e += 32u) {
        float ev = exp(row[e] - max_v);
        probs[e] = ev;
        sum_e += ev;
    }
    sum_e = simd_sum(sum_e);
    float inv_sum = 1.0f / sum_e;
    for (uint e = lane; e < p.num_experts; e += 32u) {
        probs[e] *= inv_sum;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float top_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        float best_p = -1.0f;
        uint best_e = 0u;
        for (uint e = lane; e < p.num_experts; e += 32u) {
            float pv = probs[e];
            if (pv > best_p) {
                best_p = pv;
                best_e = e;
            }
        }
        float g_max = simd_max(best_p);
        uint cand = (best_p == g_max) ? best_e : 0xFFFFFFFFu;
        uint win_e = simd_min(cand);
        if (lane == 0u) {
            topk_ids[t * p.top_k + k] = win_e;
            topk_weights[t * p.top_k + k] = g_max;
            top_sum += g_max;
            probs[win_e] = -2.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.norm_topk_prob != 0u && lane < p.top_k) {
        float s = simd_broadcast(top_sum, 0);
        if (s > 0.0f) {
            topk_weights[t * p.top_k + lane] /= s;
        }
    }
}


/// Stacked 3D MoE 4-bit Fused Gate+Up+SwiGLU (BF16 scales/biases).
/// Grid: (out_features.div_ceil(4), top_k, seq_len), TG: (128, 1, 1).
template <typename SBType>
inline void moe_q4_gate_up_swiglu_impl(
    const device half* x,
    const device uint* topk_ids,
    const device uint* w_gate,
    const device SBType* s_gate,
    const device SBType* b_gate,
    const device uint* w_up,
    const device SBType* s_up,
    const device SBType* b_up,
    device half* out,
    constant MoeLinearParams& p,
    uint3 tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row0 = (tgid.x * simds_per_tg + simd_id) * 2u;
    uint slot = tgid.y;
    uint t = tgid.z;
    if (row0 >= p.out_features || slot >= p.top_k || t >= p.seq_len) return;
    bool full2 = (row0 + 1u) < p.out_features;

    uint e = topk_ids[t * p.top_k + slot];
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    const device half* xr = x + t * p.in_features;

    uint g_row0 = e * p.out_features + row0;
    uint r0_sb = g_row0 * groups_per_row;
    float ga[2] = {0.0f, 0.0f};
    float ua[2] = {0.0f, 0.0f};

    if (p.in_features >= 768u && (p.in_features & 31u) == 0u && p.group_size >= 32u) {
        uint qr = p.in_features >> 5u;
        const device uint4* wg = (const device uint4*)w_gate;
        const device uint4* wu = (const device uint4*)w_up;
        uint r0_q = g_row0 * qr;

        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            const device half4* xp = (const device half4*)(xr + (q_col << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float4 s4 = ((float4(x0) + float4(x1)) + (float4(x2) + float4(x3)))
                      + ((float4(x4) + float4(x5)) + (float4(x6) + float4(x7)));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (q_col << 5u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                if (full2 || (row0 + r) < p.out_features) {
                    uint4 wvg = wg[r0_q + r * qr + q_col];
                    float sg = sb_to_float(s_gate[r0_sb + r * groups_per_row + g]);
                    float bg = sb_to_float(b_gate[r0_sb + r * groups_per_row + g]);
                    ga[r] = fma(sg, dot32_q4_h4(wvg, x0, x1, x2, x3, x4, x5, x6, x7), fma(bg, x_sum, ga[r]));

                    uint4 wvu = wu[r0_q + r * qr + q_col];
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
        uint r0_p = g_row0 * pr;

        for (uint p_col = simd_lane; p_col < pr; p_col += 32u) {
            const device half4* xp = (const device half4*)(xr + (p_col << 4u));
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
        uint out_base = (t * p.top_k + slot) * p.out_features;
        out[out_base + row0] = half((ga[0] / (1.0f + fast::exp(-ga[0]))) * ua[0]);
        if (full2) out[out_base + row0 + 1u] = half((ga[1] / (1.0f + fast::exp(-ga[1]))) * ua[1]);
    }
}

kernel void moe_q4_gate_up_swiglu(
    const device half* x             [[buffer(0)]],
    const device uint* topk_ids      [[buffer(1)]],
    const device uint* w_gate        [[buffer(2)]],
    const device half* s_gate        [[buffer(3)]],
    const device half* b_gate        [[buffer(4)]],
    const device uint* w_up          [[buffer(5)]],
    const device half* s_up          [[buffer(6)]],
    const device half* b_up          [[buffer(7)]],
    device half* out                 [[buffer(8)]],
    constant MoeLinearParams& p      [[buffer(9)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    moe_q4_gate_up_swiglu_impl<half>(x, topk_ids, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q4_gate_up_swiglu_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* topk_ids      [[buffer(1)]],
    const device uint* w_gate        [[buffer(2)]],
    const device bfloat* s_gate      [[buffer(3)]],
    const device bfloat* b_gate      [[buffer(4)]],
    const device uint* w_up          [[buffer(5)]],
    const device bfloat* s_up        [[buffer(6)]],
    const device bfloat* b_up        [[buffer(7)]],
    device half* out                 [[buffer(8)]],
    constant MoeLinearParams& p      [[buffer(9)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    moe_q4_gate_up_swiglu_impl<bfloat>(x, topk_ids, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Dedicated zero-branch 16B-aligned uint4 MoE Gate+Up+SwiGLU (group_size == 64, K >= 768, out % 2 == 0).
/// Eliminates dual-branch register spills on Qwen 3.5-35B MoE decode!
template <typename SBType>
inline void moe_q4_gate_up_swiglu_u4_impl(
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
        out[out_base + row0]      = half((ga0 / (1.0f + fast::exp(-ga0))) * ua0);
        out[out_base + row0 + 1u] = half((ga1 / (1.0f + fast::exp(-ga1))) * ua1);
    }
}

kernel void moe_q4_gate_up_swiglu_u4(
    const device half* x [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device uint4* w_gate [[buffer(2)]], const device half* s_gate [[buffer(3)]], const device half* b_gate [[buffer(4)]],
    const device uint4* w_up [[buffer(5)]], const device half* s_up [[buffer(6)]], const device half* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q4_gate_up_swiglu_u4_impl<half>(x, topk_ids, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q4_gate_up_swiglu_u4_bf16(
    const device half* x [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device uint4* w_gate [[buffer(2)]], const device bfloat* s_gate [[buffer(3)]], const device bfloat* b_gate [[buffer(4)]],
    const device uint4* w_up [[buffer(5)]], const device bfloat* s_up [[buffer(6)]], const device bfloat* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q4_gate_up_swiglu_u4_impl<bfloat>(x, topk_ids, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Dedicated zero-branch zero-loop MoE Down+Weighted+Shared for K == 512, group_size == 64 (Qwen 3.5-35B!).
/// 2 rows/sg x 4 sg/TG = 256 TGs (2x parallelism), zero inner loop (32 lanes x 16 weights = 512), zero spills!
template <typename SBType, bool ADD_RESIDUAL>
inline void moe_q4_down_weighted_k512_add_shared_impl(
    const device half* x_slots,
    const device uint* topk_ids,
    const device float* topk_weights,
    const device uint2* wdp,
    const device SBType* s_down,
    const device SBType* b_down,
    const device half* shared_out,
    const device float* shared_gate,
    device half* out,
    constant MoeLinearParams& p,
    uint2 tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid.x * simds_per_tg + simd_id) * 2u;
    uint t = tgid.y;
    if (row0 >= p.out_features || t >= p.seq_len) return;

    uint g = simd_lane >> 2u; // 512 / 64 = 8 groups, 4 lanes per group
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        uint e = topk_ids[t * p.top_k + slot];
        float wt = topk_weights[t * p.top_k + slot];
        const device half4* xp = (const device half4*)(x_slots + (t * p.top_k + slot) * 512u + (simd_lane << 4u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 s4 = (x0 + x1) + (x2 + x3);
        float xs = float(s4.x + s4.y) + float(s4.z + s4.w);

        uint g_row0 = e * p.out_features + row0;
        uint r0_p = g_row0 * 32u + simd_lane;
        uint r0_s = g_row0 * 8u + g;

        float a0 = fma(sb_to_float(s_down[r0_s]), dot16_q4_h4(wdp[r0_p], x0, x1, x2, x3),
                       sb_to_float(b_down[r0_s]) * xs);
        float a1 = fma(sb_to_float(s_down[r0_s + 8u]), dot16_q4_h4(wdp[r0_p + 32u], x0, x1, x2, x3),
                       sb_to_float(b_down[r0_s + 8u]) * xs);
        tot0 = fma(wt, a0, tot0);
        tot1 = fma(wt, a1, tot1);
    }
    tot0 = simd_sum(tot0);
    tot1 = simd_sum(tot1);
    if (simd_lane == 0u) {
        uint out_base = t * p.out_features;
        float sg = 1.0f / (1.0f + fast::exp(-shared_gate[t]));
        float v0 = fma(sg, float(shared_out[out_base + row0]), tot0);
        float v1 = fma(sg, float(shared_out[out_base + row0 + 1u]), tot1);
        if (ADD_RESIDUAL) {
            v0 += float(out[out_base + row0]);
            v1 += float(out[out_base + row0 + 1u]);
        }
        out[out_base + row0]      = half(v0);
        out[out_base + row0 + 1u] = half(v1);
    }
}

kernel void moe_q4_down_weighted_k512_add_shared(
    const device half* x_slots [[buffer(0)]], const device uint* topk_ids [[buffer(1)]], const device float* topk_weights [[buffer(2)]],
    const device uint2* w_down [[buffer(3)]], const device half* s_down [[buffer(4)]], const device half* b_down [[buffer(5)]],
    const device half* shared_out [[buffer(6)]], const device float* shared_gate [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q4_down_weighted_k512_add_shared_impl<half, false>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, shared_out, shared_gate, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q4_down_weighted_k512_add_shared_bf16(
    const device half* x_slots [[buffer(0)]], const device uint* topk_ids [[buffer(1)]], const device float* topk_weights [[buffer(2)]],
    const device uint2* w_down [[buffer(3)]], const device bfloat* s_down [[buffer(4)]], const device bfloat* b_down [[buffer(5)]],
    const device half* shared_out [[buffer(6)]], const device float* shared_gate [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q4_down_weighted_k512_add_shared_impl<bfloat, false>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, shared_out, shared_gate, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q4_down_weighted_k512_add_shared_res(
    const device half* x_slots [[buffer(0)]], const device uint* topk_ids [[buffer(1)]], const device float* topk_weights [[buffer(2)]],
    const device uint2* w_down [[buffer(3)]], const device half* s_down [[buffer(4)]], const device half* b_down [[buffer(5)]],
    const device half* shared_out [[buffer(6)]], const device float* shared_gate [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q4_down_weighted_k512_add_shared_impl<half, true>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, shared_out, shared_gate, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q4_down_weighted_k512_add_shared_res_bf16(
    const device half* x_slots [[buffer(0)]], const device uint* topk_ids [[buffer(1)]], const device float* topk_weights [[buffer(2)]],
    const device uint2* w_down [[buffer(3)]], const device bfloat* s_down [[buffer(4)]], const device bfloat* b_down [[buffer(5)]],
    const device half* shared_out [[buffer(6)]], const device float* shared_gate [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q4_down_weighted_k512_add_shared_impl<bfloat, true>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, shared_out, shared_gate, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Stacked 3D MoE 4-bit Down Projection + Weighted Sum across all top_k experts (4 rows/sg)
/// + optional fused `+ sigmoid(shared_gate[t]) * shared_out[t, row]` in ONE dispatch!
template <typename SBType, bool FUSE_SHARED>
inline void moe_q4_down_weighted_impl(
    const device half* x_slots,
    const device uint* topk_ids,
    const device float* topk_weights,
    const device uint* w_down,
    const device SBType* s_down,
    const device SBType* b_down,
    const device half* shared_out,
    const device float* shared_gate,
    device half* out,
    constant MoeLinearParams& p,
    uint2 tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row0 = (tgid.x * simds_per_tg + simd_id) * 4u;
    uint t = tgid.y;
    if (row0 >= p.out_features || t >= p.seq_len) return;
    bool full4 = (row0 + 3u) < p.out_features;

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    bool use_u4 = (p.in_features >= 768u && (p.in_features & 31u) == 0u && p.group_size >= 32u);
    uint qr = p.in_features >> 5u;
    uint pr = p.in_features >> 4u;
    const device uint4* wdq = (const device uint4*)w_down;
    const device uint2* wdp = (const device uint2*)w_down;

    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        uint e = topk_ids[t * p.top_k + slot];
        float wt = topk_weights[t * p.top_k + slot];
        const device half* xr = x_slots + (t * p.top_k + slot) * p.in_features;

        uint g_row0 = e * p.out_features + row0;
        uint r0_sb = g_row0 * groups_per_row;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (use_u4) {
            uint r0_q = g_row0 * qr;
            for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
                const device half4* xp = (const device half4*)(xr + (q_col << 5u));
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
                half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
                uint g = (q_col << 5u) >> group_shift;

                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    if (full4 || (row0 + r) < p.out_features) {
                        uint4 wv = wdq[r0_q + r * qr + q_col];
                        float s = sb_to_float(s_down[r0_sb + r * groups_per_row + g]);
                        float b = sb_to_float(b_down[r0_sb + r * groups_per_row + g]);
                        acc[r] = fma(s, dot32_q4_h4(wv, x0, x1, x2, x3, x4, x5, x6, x7), fma(b, x_sum, acc[r]));
                    }
                }
            }
        } else {
            uint r0_p = g_row0 * pr;
            for (uint p_col = simd_lane; p_col < pr; p_col += 32u) {
                const device half4* xp = (const device half4*)(xr + (p_col << 4u));
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                half4 s4 = (x0 + x1) + (x2 + x3);
                float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
                uint g = (p_col << 4u) >> group_shift;

                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    if (full4 || (row0 + r) < p.out_features) {
                        uint2 wv = wdp[r0_p + r * pr + p_col];
                        float s = sb_to_float(s_down[r0_sb + r * groups_per_row + g]);
                        float b = sb_to_float(b_down[r0_sb + r * groups_per_row + g]);
                        acc[r] = fma(s, dot16_q4_half4(wv, x0, x1, x2, x3), fma(b, x_sum, acc[r]));
                    }
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            total[r] = fma(wt, acc[r], total[r]);
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        total[r] = simd_sum(total[r]);
    }
    if (simd_lane == 0u) {
        uint out_base = t * p.out_features;
        float sg = FUSE_SHARED ? (1.0f / (1.0f + fast::exp(-shared_gate[t]))) : 0.0f;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (row0 + r < p.out_features) {
                float v = FUSE_SHARED ? fma(sg, float(shared_out[out_base + row0 + r]), total[r]) : total[r];
                out[out_base + row0 + r] = half(v);
            }
        }
    }
}

kernel void moe_q4_down_weighted(
    const device half* x_slots       [[buffer(0)]],
    const device uint* topk_ids      [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device uint* w_down        [[buffer(3)]],
    const device half* s_down        [[buffer(4)]],
    const device half* b_down        [[buffer(5)]],
    device half* out                 [[buffer(6)]],
    constant MoeLinearParams& p      [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    moe_q4_down_weighted_impl<half, false>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, nullptr, nullptr, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q4_down_weighted_bf16(
    const device half* x_slots       [[buffer(0)]],
    const device uint* topk_ids      [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device uint* w_down        [[buffer(3)]],
    const device bfloat* s_down      [[buffer(4)]],
    const device bfloat* b_down      [[buffer(5)]],
    device half* out                 [[buffer(6)]],
    constant MoeLinearParams& p      [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    moe_q4_down_weighted_impl<bfloat, false>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, nullptr, nullptr, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q4_down_weighted_add_shared(
    const device half* x_slots       [[buffer(0)]],
    const device uint* topk_ids      [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device uint* w_down        [[buffer(3)]],
    const device half* s_down        [[buffer(4)]],
    const device half* b_down        [[buffer(5)]],
    const device half* shared_out    [[buffer(6)]],
    const device float* shared_gate  [[buffer(7)]],
    device half* out                 [[buffer(8)]],
    constant MoeLinearParams& p      [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    moe_q4_down_weighted_impl<half, true>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, shared_out, shared_gate, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q4_down_weighted_add_shared_bf16(
    const device half* x_slots       [[buffer(0)]],
    const device uint* topk_ids      [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device uint* w_down        [[buffer(3)]],
    const device bfloat* s_down      [[buffer(4)]],
    const device bfloat* b_down      [[buffer(5)]],
    const device half* shared_out    [[buffer(6)]],
    const device float* shared_gate  [[buffer(7)]],
    device half* out                 [[buffer(8)]],
    constant MoeLinearParams& p      [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    moe_q4_down_weighted_impl<bfloat, true>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, shared_out, shared_gate, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// 6-bit MoE Fused Gate+Up+SwiGLU decode kernel (2 rows/sg, 4 sg/TG = 8 rows/TG).
template <typename SBType>
inline void moe_q6_gate_up_swiglu_impl(
    const device half* x,
    const device uint* topk_ids,
    const device uint* w_gate, const device SBType* s_gate, const device SBType* b_gate,
    const device uint* w_up,   const device SBType* s_up,   const device SBType* b_up,
    device half* out,
    constant MoeLinearParams& p,
    uint3 tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid.x * simds_per_tg + simd_id) * 2u;
    uint slot = tgid.y;
    uint t = tgid.z;
    if (row0 >= p.out_features || slot >= p.top_k || t >= p.seq_len) return;
    bool full2 = (row0 + 1u) < p.out_features;

    uint e = topk_ids[t * p.top_k + slot];
    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    const device half* xr = x + t * p.in_features;

    uint g_row0 = e * p.out_features + row0;
    uint r0_w = g_row0 * words_per_row;
    uint r0_sb = g_row0 * groups_per_row;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;

    for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
        const device half4* xp = (const device half4*)(xr + (c << 4u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 s4 = (x0 + x1) + (x2 + x3);
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = (c << 4u) >> group_shift;
        uint w_off = c * 3u;

        ga0 = fma(sb_to_float(s_gate[r0_sb + g]), dot16_q6_u3(w_gate + r0_w + w_off, x0, x1, x2, x3),
                  fma(sb_to_float(b_gate[r0_sb + g]), x_sum, ga0));
        ua0 = fma(sb_to_float(s_up[r0_sb + g]), dot16_q6_u3(w_up + r0_w + w_off, x0, x1, x2, x3),
                  fma(sb_to_float(b_up[r0_sb + g]), x_sum, ua0));
        if (full2) {
            ga1 = fma(sb_to_float(s_gate[r0_sb + groups_per_row + g]), dot16_q6_u3(w_gate + r0_w + words_per_row + w_off, x0, x1, x2, x3),
                      fma(sb_to_float(b_gate[r0_sb + groups_per_row + g]), x_sum, ga1));
            ua1 = fma(sb_to_float(s_up[r0_sb + groups_per_row + g]), dot16_q6_u3(w_up + r0_w + words_per_row + w_off, x0, x1, x2, x3),
                      fma(sb_to_float(b_up[r0_sb + groups_per_row + g]), x_sum, ua1));
        }
    }
    ga0 = simd_sum(ga0); ua0 = simd_sum(ua0);
    ga1 = simd_sum(ga1); ua1 = simd_sum(ua1);
    if (simd_lane == 0u) {
        uint out_base = (t * p.top_k + slot) * p.out_features;
        out[out_base + row0] = half((ga0 / (1.0f + fast::exp(-ga0))) * ua0);
        if (full2) out[out_base + row0 + 1u] = half((ga1 / (1.0f + fast::exp(-ga1))) * ua1);
    }
}

kernel void moe_q6_gate_up_swiglu(
    const device half* x [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device uint* w_gate [[buffer(2)]], const device half* s_gate [[buffer(3)]], const device half* b_gate [[buffer(4)]],
    const device uint* w_up [[buffer(5)]], const device half* s_up [[buffer(6)]], const device half* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q6_gate_up_swiglu_impl<half>(x, topk_ids, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q6_gate_up_swiglu_bf16(
    const device half* x [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device uint* w_gate [[buffer(2)]], const device bfloat* s_gate [[buffer(3)]], const device bfloat* b_gate [[buffer(4)]],
    const device uint* w_up [[buffer(5)]], const device bfloat* s_up [[buffer(6)]], const device bfloat* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q6_gate_up_swiglu_impl<bfloat>(x, topk_ids, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Small-batch (`seq = 2..=8`) Expert Coalescer for speculative verify:
/// Deduplicates `seq * top_k` routed pairs into unique active experts so each unique expert's
/// 2.56 MB Q6 weights are read EXACTLY ONCE from DRAM across all tokens that selected it!
/// Layout of `coalesce_buf` (u32):
///   [0] = n_uniq
///   [1 .. 65) = uniq_exp[u]
///   [65 .. 129) = uniq_cnt[u]
///   [129 .. 641) = uniq_pairs[u * 8 + i] = (tok << 8) | slot (where slot = tok * top_k + k)
/// Grid: (1, 1, 1), TG: (1, 1, 1) (at most 64 pairs -> finishes in < 1 us!).
kernel void moe_small_coalesce(
    const device uint* topk_ids      [[buffer(0)]],
    device uint* coalesce_buf        [[buffer(1)]],
    constant MoeLinearParams& p      [[buffer(2)]]
) {
    uint total = min(p.seq_len * p.top_k, 64u);
    uint n_uniq = 0u;
    for (uint s = 0u; s < total; ++s) {
        uint exp = topk_ids[s];
        uint tok = s / p.top_k;
        uint found = n_uniq;
        for (uint u = 0u; u < n_uniq; ++u) {
            if (coalesce_buf[1u + u] == exp) {
                found = u;
                break;
            }
        }
        if (found == n_uniq) {
            coalesce_buf[1u + n_uniq] = exp;
            coalesce_buf[65u + n_uniq] = 1u;
            coalesce_buf[129u + n_uniq * 8u] = (tok << 8u) | s;
            n_uniq++;
        } else {
            uint c = coalesce_buf[65u + found];
            if (c < 8u) {
                coalesce_buf[129u + found * 8u + c] = (tok << 8u) | s;
                coalesce_buf[65u + found] = c + 1u;
            }
        }
    }
    coalesce_buf[0] = n_uniq;
}

/// Expert-coalesced small-batch 6-bit MoE Gate+Up+SwiGLU (`seq = 2..=8`).
/// Grid: (ceil(inter / 4), seq * top_k, 1), TG: (128, 1, 1).
template <typename SBType>
inline void moe_q6_small_gate_up_swiglu_impl(
    const device half* x,
    const device uint* coalesce_buf,
    const device uint* w_gate,
    const device SBType* s_gate,
    const device SBType* b_gate,
    const device uint* w_up,
    const device SBType* s_up,
    const device SBType* b_up,
    device half* out,
    constant MoeLinearParams& p,
    uint2 tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint u = tgid.y;
    if (u >= coalesce_buf[0]) return;
    uint row = tgid.x * simds_per_tg + simd_id;
    if (row >= p.out_features) return;

    uint exp = coalesce_buf[1u + u];
    uint cnt = coalesce_buf[65u + u];
    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;

    uint rw = (exp * p.out_features + row) * words_per_row;
    uint rsb = (exp * p.out_features + row) * groups_per_row;

    if (cnt == 1u) {
        uint pair0 = coalesce_buf[129u + u * 8u];
        uint tok0 = pair0 >> 8u;
        uint slot0 = pair0 & 0xFFu;
        const device half* x0p = x + tok0 * p.in_features;
        float ga = 0.0f, ua = 0.0f;
        for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
            const device half4* xp = (const device half4*)(x0p + (c << 4u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            float xs = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (c << 4u) >> group_shift;
            uint w_off = c * 3u;
            ga = fma(float(s_gate[rsb + g]), dot16_q6_u3(w_gate + rw + w_off, x0, x1, x2, x3), fma(float(b_gate[rsb + g]), xs, ga));
            ua = fma(float(s_up[rsb + g]),   dot16_q6_u3(w_up   + rw + w_off, x0, x1, x2, x3), fma(float(b_up[rsb + g]),   xs, ua));
        }
        ga = simd_sum(ga); ua = simd_sum(ua);
        if (simd_lane == 0u) out[slot0 * p.out_features + row] = half((ga / (1.0f + fast::exp(-ga))) * ua);
        return;
    }

    if (cnt == 2u) {
        uint p0 = coalesce_buf[129u + u * 8u];
        uint p1 = coalesce_buf[129u + u * 8u + 1u];
        const device half* xp0 = x + (p0 >> 8u) * p.in_features;
        const device half* xp1 = x + (p1 >> 8u) * p.in_features;
        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
            uint g = (c << 4u) >> group_shift;
            uint w_off = c * 3u;
            float sg = float(s_gate[rsb + g]), bg = float(b_gate[rsb + g]);
            float su = float(s_up[rsb + g]),   bu = float(b_up[rsb + g]);
            const device uint* wg = w_gate + rw + w_off;
            const device uint* wu = w_up   + rw + w_off;
            uint xc = c << 4u;
            const device half4* a = (const device half4*)(xp0 + xc);
            half4 x0 = a[0], x1 = a[1], x2 = a[2], x3 = a[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            float xs = (s4.x + s4.y) + (s4.z + s4.w);
            g0 = fma(sg, dot16_q6_u3(wg, x0, x1, x2, x3), fma(bg, xs, g0));
            u0 = fma(su, dot16_q6_u3(wu, x0, x1, x2, x3), fma(bu, xs, u0));

            a = (const device half4*)(xp1 + xc);
            x0 = a[0]; x1 = a[1]; x2 = a[2]; x3 = a[3];
            s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            xs = (s4.x + s4.y) + (s4.z + s4.w);
            g1 = fma(sg, dot16_q6_u3(wg, x0, x1, x2, x3), fma(bg, xs, g1));
            u1 = fma(su, dot16_q6_u3(wu, x0, x1, x2, x3), fma(bu, xs, u1));
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0);
        g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (simd_lane == 0u) {
            out[(p0 & 0xFFu) * p.out_features + row] = half((g0 / (1.0f + fast::exp(-g0))) * u0);
            out[(p1 & 0xFFu) * p.out_features + row] = half((g1 / (1.0f + fast::exp(-g1))) * u1);
        }
        return;
    }

    // cnt = 3..=8
    float ga[8] = {0,0,0,0,0,0,0,0};
    float ua[8] = {0,0,0,0,0,0,0,0};
    uint toks[8];
    uint slots[8];
    for (uint i = 0u; i < cnt; ++i) {
        uint pr = coalesce_buf[129u + u * 8u + i];
        toks[i] = pr >> 8u;
        slots[i] = pr & 0xFFu;
    }
    for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
        uint g = (c << 4u) >> group_shift;
        uint w_off = c * 3u;
        float sg = float(s_gate[rsb + g]), bg = float(b_gate[rsb + g]);
        float su = float(s_up[rsb + g]),   bu = float(b_up[rsb + g]);
        const device uint* wg = w_gate + rw + w_off;
        const device uint* wu = w_up   + rw + w_off;
        uint xc = c << 4u;
        for (uint i = 0u; i < cnt; ++i) {
            const device half4* a = (const device half4*)(x + toks[i] * p.in_features + xc);
            half4 x0 = a[0], x1 = a[1], x2 = a[2], x3 = a[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            float xs = (s4.x + s4.y) + (s4.z + s4.w);
            ga[i] = fma(sg, dot16_q6_u3(wg, x0, x1, x2, x3), fma(bg, xs, ga[i]));
            ua[i] = fma(su, dot16_q6_u3(wu, x0, x1, x2, x3), fma(bu, xs, ua[i]));
        }
    }
    for (uint i = 0u; i < cnt; ++i) {
        float gv = simd_sum(ga[i]);
        float uv = simd_sum(ua[i]);
        if (simd_lane == 0u) out[slots[i] * p.out_features + row] = half((gv / (1.0f + fast::exp(-gv))) * uv);
    }
}

kernel void moe_q6_small_gate_up_swiglu(
    const device half* x [[buffer(0)]], const device uint* coalesce_buf [[buffer(1)]],
    const device uint* w_gate [[buffer(2)]], const device half* s_gate [[buffer(3)]], const device half* b_gate [[buffer(4)]],
    const device uint* w_up [[buffer(5)]], const device half* s_up [[buffer(6)]], const device half* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) { moe_q6_small_gate_up_swiglu_impl<half>(x, coalesce_buf, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

kernel void moe_q6_small_gate_up_swiglu_bf16(
    const device half* x [[buffer(0)]], const device uint* coalesce_buf [[buffer(1)]],
    const device uint* w_gate [[buffer(2)]], const device bfloat* s_gate [[buffer(3)]], const device bfloat* b_gate [[buffer(4)]],
    const device uint* w_up [[buffer(5)]], const device bfloat* s_up [[buffer(6)]], const device bfloat* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) { moe_q6_small_gate_up_swiglu_impl<bfloat>(x, coalesce_buf, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

/// Expert-coalesced small-batch 6-bit MoE Down-projection into `down_slots [seq*top_k, hidden]`.
/// Grid: (ceil(hidden / 4), seq * top_k, 1), TG: (128, 1, 1).
template <typename SBType>
inline void moe_q6_small_down_impl(
    const device half* x_slots,
    const device uint* coalesce_buf,
    const device uint* w_down,
    const device SBType* s_down,
    const device SBType* b_down,
    device half* down_slots,
    constant MoeLinearParams& p,
    uint2 tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint u = tgid.y;
    if (u >= coalesce_buf[0]) return;
    uint row = tgid.x * simds_per_tg + simd_id;
    if (row >= p.out_features) return;

    uint exp = coalesce_buf[1u + u];
    uint cnt = coalesce_buf[65u + u];
    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;

    uint rw = (exp * p.out_features + row) * words_per_row;
    uint rsb = (exp * p.out_features + row) * groups_per_row;

    if (cnt == 1u) {
        uint slot0 = coalesce_buf[129u + u * 8u] & 0xFFu;
        const device half* x0p = x_slots + slot0 * p.in_features;
        float acc = 0.0f;
        for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
            const device half4* xp = (const device half4*)(x0p + (c << 4u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            float xs = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (c << 4u) >> group_shift;
            acc = fma(float(s_down[rsb + g]), dot16_q6_u3(w_down + rw + c * 3u, x0, x1, x2, x3), fma(float(b_down[rsb + g]), xs, acc));
        }
        acc = simd_sum(acc);
        if (simd_lane == 0u) down_slots[slot0 * p.out_features + row] = half(acc);
        return;
    }

    if (cnt == 2u) {
        uint slot0 = coalesce_buf[129u + u * 8u] & 0xFFu;
        uint slot1 = coalesce_buf[129u + u * 8u + 1u] & 0xFFu;
        const device half* xp0 = x_slots + slot0 * p.in_features;
        const device half* xp1 = x_slots + slot1 * p.in_features;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
            uint g = (c << 4u) >> group_shift;
            float sc = float(s_down[rsb + g]), bi = float(b_down[rsb + g]);
            const device uint* wd = w_down + rw + c * 3u;
            uint xc = c << 4u;
            const device half4* a = (const device half4*)(xp0 + xc);
            half4 x0 = a[0], x1 = a[1], x2 = a[2], x3 = a[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            a0 = fma(sc, dot16_q6_u3(wd, x0, x1, x2, x3), fma(bi, (s4.x + s4.y) + (s4.z + s4.w), a0));

            a = (const device half4*)(xp1 + xc);
            x0 = a[0]; x1 = a[1]; x2 = a[2]; x3 = a[3];
            s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            a1 = fma(sc, dot16_q6_u3(wd, x0, x1, x2, x3), fma(bi, (s4.x + s4.y) + (s4.z + s4.w), a1));
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (simd_lane == 0u) {
            down_slots[slot0 * p.out_features + row] = half(a0);
            down_slots[slot1 * p.out_features + row] = half(a1);
        }
        return;
    }

    float acc[8] = {0,0,0,0,0,0,0,0};
    uint slots[8];
    for (uint i = 0u; i < cnt; ++i) slots[i] = coalesce_buf[129u + u * 8u + i] & 0xFFu;
    for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
        uint g = (c << 4u) >> group_shift;
        float sc = float(s_down[rsb + g]), bi = float(b_down[rsb + g]);
        const device uint* wd = w_down + rw + c * 3u;
        uint xc = c << 4u;
        for (uint i = 0u; i < cnt; ++i) {
            const device half4* a = (const device half4*)(x_slots + slots[i] * p.in_features + xc);
            half4 x0 = a[0], x1 = a[1], x2 = a[2], x3 = a[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            acc[i] = fma(sc, dot16_q6_u3(wd, x0, x1, x2, x3), fma(bi, (s4.x + s4.y) + (s4.z + s4.w), acc[i]));
        }
    }
    for (uint i = 0u; i < cnt; ++i) {
        float v = simd_sum(acc[i]);
        if (simd_lane == 0u) down_slots[slots[i] * p.out_features + row] = half(v);
    }
}

kernel void moe_q6_small_down(
    const device half* x_slots [[buffer(0)]], const device uint* coalesce_buf [[buffer(1)]],
    const device uint* w_down [[buffer(2)]], const device half* s_down [[buffer(3)]], const device half* b_down [[buffer(4)]],
    device half* down_slots [[buffer(5)]], constant MoeLinearParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) { moe_q6_small_down_impl<half>(x_slots, coalesce_buf, w_down, s_down, b_down, down_slots, p, tgid, simd_lane, simd_id, simds_per_tg); }

kernel void moe_q6_small_down_bf16(
    const device half* x_slots [[buffer(0)]], const device uint* coalesce_buf [[buffer(1)]],
    const device uint* w_down [[buffer(2)]], const device bfloat* s_down [[buffer(3)]], const device bfloat* b_down [[buffer(4)]],
    device half* down_slots [[buffer(5)]], constant MoeLinearParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) { moe_q6_small_down_impl<bfloat>(x_slots, coalesce_buf, w_down, s_down, b_down, down_slots, p, tgid, simd_lane, simd_id, simds_per_tg); }

/// 6-bit MoE Down-projection + weighted top-k sum (+ optional fused shared expert add).
template <typename SBType, bool FUSE_SHARED>
inline void moe_q6_down_weighted_impl(
    const device half* x_slots,
    const device uint* topk_ids,
    const device float* topk_weights,
    const device uint* w_down,
    const device SBType* s_down,
    const device SBType* b_down,
    const device half* shared_out,
    const device float* shared_gate,
    device half* out,
    constant MoeLinearParams& p,
    uint2 tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid.x * simds_per_tg + simd_id) * 4u;
    uint t = tgid.y;
    if (row0 >= p.out_features || t >= p.seq_len) return;
    bool full4 = (row0 + 3u) < p.out_features;

    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;

    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        uint e = topk_ids[t * p.top_k + slot];
        float wt = topk_weights[t * p.top_k + slot];
        const device half* xr = x_slots + (t * p.top_k + slot) * p.in_features;

        uint g_row0 = e * p.out_features + row0;
        uint r0_w = g_row0 * words_per_row;
        uint r0_sb = g_row0 * groups_per_row;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
            const device half4* xp = (const device half4*)(xr + (c << 4u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 s4 = (x0 + x1) + (x2 + x3);
            float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
            uint g = (c << 4u) >> group_shift;
            uint w_off = c * 3u;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < p.out_features) {
                    float s = sb_to_float(s_down[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(b_down[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot16_q6_u3(w_down + r0_w + r * words_per_row + w_off, x0, x1, x2, x3), fma(b, x_sum, acc[r]));
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            total[r] = fma(wt, acc[r], total[r]);
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        total[r] = simd_sum(total[r]);
    }
    if (simd_lane == 0u) {
        uint out_base = t * p.out_features;
        float sg = FUSE_SHARED ? (1.0f / (1.0f + fast::exp(-shared_gate[t]))) : 0.0f;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (row0 + r < p.out_features) {
                float v = FUSE_SHARED ? fma(sg, float(shared_out[out_base + row0 + r]), total[r]) : total[r];
                out[out_base + row0 + r] = half(v);
            }
        }
    }
}

kernel void moe_q6_down_weighted(
    const device half* x_slots [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]], const device uint* w_down [[buffer(3)]],
    const device half* s_down [[buffer(4)]], const device half* b_down [[buffer(5)]],
    device half* out [[buffer(6)]], constant MoeLinearParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q6_down_weighted_impl<half, false>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, nullptr, nullptr, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q6_down_weighted_bf16(
    const device half* x_slots [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]], const device uint* w_down [[buffer(3)]],
    const device bfloat* s_down [[buffer(4)]], const device bfloat* b_down [[buffer(5)]],
    device half* out [[buffer(6)]], constant MoeLinearParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q6_down_weighted_impl<bfloat, false>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, nullptr, nullptr, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q6_down_weighted_add_shared(
    const device half* x_slots [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]], const device uint* w_down [[buffer(3)]],
    const device half* s_down [[buffer(4)]], const device half* b_down [[buffer(5)]],
    const device half* shared_out [[buffer(6)]], const device float* shared_gate [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q6_down_weighted_impl<half, true>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, shared_out, shared_gate, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void moe_q6_down_weighted_add_shared_bf16(
    const device half* x_slots [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]], const device uint* w_down [[buffer(3)]],
    const device bfloat* s_down [[buffer(4)]], const device bfloat* b_down [[buffer(5)]],
    const device half* shared_out [[buffer(6)]], const device float* shared_gate [[buffer(7)]],
    device half* out [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    moe_q6_down_weighted_impl<bfloat, true>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, shared_out, shared_gate, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

struct AddGatedParams {
    uint seq_len;
    uint dim;
};

/// `dst[t, d] += sigmoid(gate_scalar[t]) * src[t, d]` (shared expert gate).
kernel void add_sigmoid_gated_inplace(
    device half* dst                 [[buffer(0)]],
    const device half* src           [[buffer(1)]],
    const device float* gate_scalar  [[buffer(2)]],
    constant AddGatedParams& p       [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.dim || t >= p.seq_len) return;
    float s = 1.0f / (1.0f + fast::exp(-gate_scalar[t]));
    uint idx = t * p.dim + d;
    dst[idx] = half(fma(s, float(src[idx]), float(dst[idx])));
}

