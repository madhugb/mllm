#include "common.h"

// ============================================================================
// Qwen 4 (qwen4_moe): Sigmoid DeltaNet Gate, 4-Stream Hyper-Connections,
// Layer-1 N-gram PLE Gating + Dilated Conv1d, and QSA Sparse Attention Indexer
// ============================================================================

/// Qwen4 Gated DeltaNet fused decode (Dk=128, Dv=128) with SIGMOID output gate.
kernel void gated_delta_decode_fused_sigmoid(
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

    if (sg == 0u) {
        float4 yv = ((const threadgroup float4*)y_s)[lane];
        float sq = simd_sum(dot(yv, yv));
        float inv_rms = rsqrt(sq / 128.0f + p.eps);
        float4 nw = ((const device float4*)norm_w)[lane];
        float4 zv = float4(((const device half4*)(z_in + hv * 128u))[lane]);
        float4 sig_z = float4(1.0f) / (float4(1.0f) + fast::exp(-zv));
        ((device half4*)(out + hv * 128u))[lane] = half4(yv * inv_rms * nw * sig_z);
    }
}

/// Qwen4 RMSNormGated with SIGMOID activation: RMSNorm(x, weight, eps) * sigmoid(z).
kernel void rms_norm_gated_sigmoid(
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
        float sig_z = 1.0f / (1.0f + fast::exp(-zg));
        out[base + i] = half(xn * sig_z);
    }
}

struct Q4StreamParams {
    uint seq_len;
    uint hc;
    uint d;
    float eps;
};

/// Tile `hidden [seq, d]` into `hyper [seq, hc * d]` by repeating each token `hc` times.
kernel void q4_tile_streams(
    const device half* x             [[buffer(0)]],
    device half* out                 [[buffer(1)]],
    constant Q4StreamParams& p       [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint idx = gid.x;
    uint t = gid.y;
    uint hc_dim = p.hc * p.d;
    if (idx >= hc_dim || t >= p.seq_len) return;
    out[t * hc_dim + idx] = x[t * p.d + (idx % p.d)];
}

/// Group RMSNorm over `hc` streams of size `d`: RMSNorm each `[d]` slice then multiply by `weight[c*d + j]`.
/// Grid: (hc, seq_len, 1), TG: (256, 1, 1).
kernel void q4_group_rms_norm(
    const device half* x             [[buffer(0)]],
    const device float* weight       [[buffer(1)]],
    device half* out                 [[buffer(2)]],
    constant Q4StreamParams& p       [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    uint c = tgid.x;
    uint t = tgid.y;
    if (c >= p.hc || t >= p.seq_len) return;

    uint base = (t * p.hc + c) * p.d;
    uint w_base = c * p.d;
    float sum_sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = float(x[base + i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
    total_sq = simd_sum(total_sq);
    if (tid == 0u) sg_sums[0] = rsqrt(total_sq / float(p.d) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint i = tid; i < p.d; i += 256u) {
        out[base + i] = half(float(x[base + i]) * inv_rms * weight[w_base + i]);
    }
}

/// Fused Qwen4 Hyper-Connection Residual Inject + Group RMSNorm:
///   `hyper[t, c*d + i] += x[t, i] * inject[t, c]`
///   `out[t, c*d + i] = rms_norm(hyper[t, c, :]) * weight[c*d + i]`
/// Eliminates an intermediate DRAM round-trip of `hyper` and 1 GPU barrier per call (79/tok!).
/// Grid: (hc, seq_len, 1), TG: (256, 1, 1).
kernel void q4_hc_inject_and_group_rms_norm(
    device half* hyper               [[buffer(0)]],
    const device half* x             [[buffer(1)]],
    const device float* inject       [[buffer(2)]],
    const device float* weight       [[buffer(3)]],
    device half* out                 [[buffer(4)]],
    constant Q4StreamParams& p       [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    uint c = tgid.x;
    uint t = tgid.y;
    if (c >= p.hc || t >= p.seq_len) return;

    uint base = (t * p.hc + c) * p.d;
    uint x_base = t * p.d;
    uint w_base = c * p.d;
    float inj = inject[t * p.hc + c];

    float sum_sq = 0.0f;
    if ((p.d & 3u) == 0u) {
        uint d4 = p.d >> 2u;
        device half4* h4 = (device half4*)(hyper + base);
        const device half4* x4 = (const device half4*)(x + x_base);
        for (uint i = tid; i < d4; i += 256u) {
            float4 v = fma(float4(x4[i]), float4(inj), float4(h4[i]));
            h4[i] = half4(v);
            sum_sq += dot(v, v);
        }
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            float v = fma(float(x[x_base + i]), inj, float(hyper[base + i]));
            hyper[base + i] = half(v);
            sum_sq = fma(v, v, sum_sq);
        }
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
    total_sq = simd_sum(total_sq);
    if (tid == 0u) sg_sums[0] = rsqrt(total_sq / float(p.d) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    if ((p.d & 3u) == 0u) {
        uint d4 = p.d >> 2u;
        const device half4* h4 = (const device half4*)(hyper + base);
        const device float4* w4 = (const device float4*)(weight + w_base);
        device half4* o4 = (device half4*)(out + base);
        for (uint i = tid; i < d4; i += 256u) {
            o4[i] = half4(float4(h4[i]) * inv_rms * w4[i]);
        }
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            out[base + i] = half(float(hyper[base + i]) * inv_rms * weight[w_base + i]);
        }
    }
}

struct Q4HcDownFusedParams {
    uint out_features;
    uint in_features;
    uint group_size;
    uint lowrank;
    uint hc;
    uint has_combine;
};

/// High-occupancy Split-K fused Qwen4 `hcw.down [260, 8192]` Q6 QMV + `silu(v/hc)` / `2*sigmoid(v/hc)`.
/// Launches 1 row per TG (260 TGs instead of 33 TGs -> 8x GPU occupancy, 36 GB/s -> ~260+ GB/s!)
/// with 4 simdgroups splitting `in_features` across 128 threads, eliminating `hc_down` + 1 barrier!
/// Grid: (out_features, 1, 1), TG: (128, 1, 1).
template <typename SBType>
inline void q4_hc_down_silu_div_q6_impl(
    const device half* x,
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    device half* w_mid,
    device float* inject,
    constant Q4HcDownFusedParams& p,
    threadgroup float* sg_acc,
    uint row,
    uint tid,
    uint lane,
    uint sg
) {
    if (row >= p.out_features) return;

    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;

    uint rw = row * words_per_row;
    uint rsb = row * groups_per_row;
    float acc = 0.0f;

    for (uint c = tid; c < chunks_per_row; c += 128u) {
        const device half4* xp = (const device half4*)(x + (c << 4u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 s4 = (x0 + x1) + (x2 + x3);
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = (c << 4u) >> group_shift;
        uint w_off = c * 3u;

        acc = fma(sb_to_float(scales[rsb + g]), dot16_q6_u3(weight + rw + w_off, x0, x1, x2, x3),
                  fma(sb_to_float(biases[rsb + g]), x_sum, acc));
    }

    acc = simd_sum(acc);
    if (lane == 0u) sg_acc[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = (sg_acc[0] + sg_acc[1]) + (sg_acc[2] + sg_acc[3]);
        float v = total / float(p.hc);
        if (row < p.lowrank) {
            w_mid[row] = half(v / (1.0f + fast::exp(-v)));
        } else if (p.has_combine != 0u && row < p.lowrank + p.hc) {
            inject[row - p.lowrank] = 2.0f / (1.0f + fast::exp(-v));
        }
    }
}

kernel void q4_hc_down_silu_div_q6(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device half* scales        [[buffer(2)]],
    const device half* biases        [[buffer(3)]],
    device half* w_mid               [[buffer(4)]],
    device float* inject             [[buffer(5)]],
    constant Q4HcDownFusedParams& p  [[buffer(6)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_acc[4];
    q4_hc_down_silu_div_q6_impl<half>(x, weight, scales, biases, w_mid, inject, p, sg_acc, row, tid, lane, sg);
}

kernel void q4_hc_down_silu_div_q6_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device bfloat* scales      [[buffer(2)]],
    const device bfloat* biases      [[buffer(3)]],
    device half* w_mid               [[buffer(4)]],
    device float* inject             [[buffer(5)]],
    constant Q4HcDownFusedParams& p  [[buffer(6)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_acc[4];
    q4_hc_down_silu_div_q6_impl<bfloat>(x, weight, scales, biases, w_mid, inject, p, sg_acc, row, tid, lane, sg);
}

struct Q4HcSplitParams {
    uint seq_len;
    uint lowrank;
    uint hc;
    uint has_combine;
};

/// Split `down [seq, lowrank (+ hc)]` into `w_mid = silu(down[:lowrank] / hc)`
/// and optional `inject = 2 * sigmoid(down[lowrank:] / hc)`.
/// Grid: (seq_len, 1, 1), TG: (256, 1, 1).
kernel void q4_hc_silu_div_and_inject(
    const device half* down          [[buffer(0)]],
    device half* w_mid               [[buffer(1)]],
    device float* inject             [[buffer(2)]],
    constant Q4HcSplitParams& p      [[buffer(3)]],
    uint t                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    if (t >= p.seq_len) return;
    uint down_dim = p.lowrank + (p.has_combine != 0u ? p.hc : 0u);
    float inv_hc = 1.0f / float(p.hc);
    const device half* d_row = down + t * down_dim;
    device half* m_row = w_mid + t * p.lowrank;

    for (uint i = tid; i < p.lowrank; i += 256u) {
        float v = float(d_row[i]) * inv_hc;
        m_row[i] = half(v / (1.0f + fast::exp(-v)));
    }
    if (p.has_combine != 0u && tid < p.hc) {
        float v = float(d_row[p.lowrank + tid]) * inv_hc;
        inject[t * p.hc + tid] = 2.0f / (1.0f + fast::exp(-v));
    }
}

/// `mixed[t, j] = mean_{c=0..hc-1}( sigmoid(w_up[t, c*d+j]) * normed[t, c*d+j] )`.
/// Grid: (ceil(d/256), seq_len, 1), TG: (256, 1, 1).
kernel void q4_hc_sigmoid_mix_mean(
    const device half* w_up          [[buffer(0)]],
    const device half* normed        [[buffer(1)]],
    device half* mixed               [[buffer(2)]],
    constant Q4StreamParams& p       [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.d || t >= p.seq_len) return;

    float acc = 0.0f;
    uint t_base = t * p.hc * p.d + j;
    for (uint c = 0u; c < p.hc; ++c) {
        uint idx = t_base + c * p.d;
        float w = 1.0f / (1.0f + fast::exp(-float(w_up[idx])));
        acc = fma(w, float(normed[idx]), acc);
    }
    mixed[t * p.d + j] = half(acc / float(p.hc));
}

struct Q4HcUpMixParams {
    uint d;
    uint hc;
    uint lowrank;
    uint group_size;
};

/// Fused Qwen4 decode (`seq_len == 1`, `lowrank == 256`, `bits == 6`):
/// `mixed[j] = (1/hc) * sum_{c=0..hc-1} sigmoid((w_mid @ up_w[c*d+j]^T)) * normed[c*d+j]`.
/// Uses 16-lane half-simdgroups (16 lanes x 16 weights = 256 = zero loop!) -> 8 output cols/TG!
template <typename SBType>
inline void q4_hc_up_sigmoid_mix_q6_impl(
    const device half* w_mid,
    const device half* normed,
    const device uint* up_w,
    const device SBType* up_s,
    const device SBType* up_b,
    device half* mixed,
    constant Q4HcUpMixParams& p,
    uint tgid, uint lane, uint sg
) {
    uint half_sg = lane >> 4u;    // 0 or 1
    uint hl = lane & 15u;         // 0..15 (covers 16 * 16 = 256 elements)
    uint j = tgid * 8u + sg * 2u + half_sg;
    if (j >= p.d) return;

    const device half4* xp = (const device half4*)(w_mid + (hl << 4u));
    half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    half4 s4 = (x0 + x1) + (x2 + x3);
    float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.lowrank >> group_shift;
    uint words_per_row = (p.lowrank >> 4u) * 3u;
    uint g = (hl << 4u) >> group_shift;
    uint w_off = hl * 3u;

    float mix_acc = 0.0f;
    for (uint c = 0u; c < p.hc; ++c) {
        uint row = c * p.d + j;
        float sc = sb_to_float(up_s[row * groups_per_row + g]);
        float bi = sb_to_float(up_b[row * groups_per_row + g]);
        float v = fma(sc, dot16_q6_u3(up_w + row * words_per_row + w_off, x0, x1, x2, x3), bi * x_sum);
        // 16-lane half-simdgroup reduction
        v += simd_shuffle_xor(v, 8u);
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        if (hl == 0u) {
            float sig = 1.0f / (1.0f + fast::exp(-v));
            mix_acc = fma(sig, float(normed[row]), mix_acc);
        }
    }
    if (hl == 0u) {
        mixed[j] = half(mix_acc / float(p.hc));
    }
}

kernel void q4_hc_up_sigmoid_mix_q6(
    const device half* w_mid         [[buffer(0)]],
    const device half* normed        [[buffer(1)]],
    const device uint* up_w          [[buffer(2)]],
    const device half* up_s          [[buffer(3)]],
    const device half* up_b          [[buffer(4)]],
    device half* mixed               [[buffer(5)]],
    constant Q4HcUpMixParams& p      [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    q4_hc_up_sigmoid_mix_q6_impl<half>(w_mid, normed, up_w, up_s, up_b, mixed, p, tgid, lane, sg);
}

kernel void q4_hc_up_sigmoid_mix_q6_bf16(
    const device half* w_mid         [[buffer(0)]],
    const device half* normed        [[buffer(1)]],
    const device uint* up_w          [[buffer(2)]],
    const device bfloat* up_s        [[buffer(3)]],
    const device bfloat* up_b        [[buffer(4)]],
    device half* mixed               [[buffer(5)]],
    constant Q4HcUpMixParams& p      [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    q4_hc_up_sigmoid_mix_q6_impl<bfloat>(w_mid, normed, up_w, up_s, up_b, mixed, p, tgid, lane, sg);
}

struct Q4HcDownSmallParams {
    uint seq_len;
    uint out_features;
    uint in_features;
    uint group_size;
    uint lowrank;
    uint hc;
    uint has_combine;
};

/// Fused small-batch (`seq = 2..=4`) Split-K `hc_down` + `/ hc` + `SiLU` + `2*sigmoid(inject)`:
/// 100% GPU occupancy (`Grid: (out_features, 1, 1), TG: (128, 1, 1)`), reads `[260, 8192]` Q6 ONCE!
template <typename SBType>
inline void q4_hc_down_silu_div_q6_small_impl(
    const device half* x,
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    device half* w_mid,
    device float* inject,
    constant Q4HcDownSmallParams& p,
    threadgroup float* sg_acc,
    uint row,
    uint tid,
    uint lane,
    uint sg
) {
    if (row >= p.out_features) return;
    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint rw = row * words_per_row;
    uint rsb = row * groups_per_row;
    uint seq = p.seq_len;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint c = tid; c < chunks_per_row; c += 128u) {
        const device uint* wu = weight + rw + c * 3u;
        uint u0 = wu[0], u1 = wu[1], u2 = wu[2];
        uint s0 = u0 & 0xFFFFu, s1 = u0 >> 16u;
        uint s2 = u1 & 0xFFFFu, s3 = u1 >> 16u;
        uint s4 = u2 & 0xFFFFu, s5 = u2 >> 16u;
        float4 w0 = float4(float(s0 & 0x3Fu), float((s0 >> 6u) & 0x3Fu), float(((s0 >> 12u) | (s1 << 4u)) & 0x3Fu), float((s1 >> 2u) & 0x3Fu));
        float4 w1 = float4(float((s1 >> 8u) & 0x3Fu), float(((s1 >> 14u) | (s2 << 2u)) & 0x3Fu), float((s2 >> 4u) & 0x3Fu), float(s2 >> 10u));
        float4 w2 = float4(float(s3 & 0x3Fu), float((s3 >> 6u) & 0x3Fu), float(((s3 >> 12u) | (s4 << 4u)) & 0x3Fu), float((s4 >> 2u) & 0x3Fu));
        float4 w3 = float4(float((s4 >> 8u) & 0x3Fu), float(((s4 >> 14u) | (s5 << 2u)) & 0x3Fu), float((s5 >> 4u) & 0x3Fu), float(s5 >> 10u));
        uint g = (c << 4u) >> group_shift;
        float sc = sb_to_float(scales[rsb + g]);
        float bi = sb_to_float(biases[rsb + g]);
        uint xc = c << 4u;

        const device half4* xp = (const device half4*)(x + xc);
        float4 f0 = float4(xp[0]), f1 = float4(xp[1]), f2 = float4(xp[2]), f3 = float4(xp[3]);
        float4 s4x = (f0 + f1) + (f2 + f3);
        a0 = fma(sc, (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3)), fma(bi, (s4x.x + s4x.y) + (s4x.z + s4x.w), a0));

        xp = (const device half4*)(x + p.in_features + xc);
        f0 = float4(xp[0]); f1 = float4(xp[1]); f2 = float4(xp[2]); f3 = float4(xp[3]);
        s4x = (f0 + f1) + (f2 + f3);
        a1 = fma(sc, (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3)), fma(bi, (s4x.x + s4x.y) + (s4x.z + s4x.w), a1));

        if (seq >= 3u) {
            xp = (const device half4*)(x + 2u * p.in_features + xc);
            f0 = float4(xp[0]); f1 = float4(xp[1]); f2 = float4(xp[2]); f3 = float4(xp[3]);
            s4x = (f0 + f1) + (f2 + f3);
            a2 = fma(sc, (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3)), fma(bi, (s4x.x + s4x.y) + (s4x.z + s4x.w), a2));
        }
        if (seq >= 4u) {
            xp = (const device half4*)(x + 3u * p.in_features + xc);
            f0 = float4(xp[0]); f1 = float4(xp[1]); f2 = float4(xp[2]); f3 = float4(xp[3]);
            s4x = (f0 + f1) + (f2 + f3);
            a3 = fma(sc, (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3)), fma(bi, (s4x.x + s4x.y) + (s4x.z + s4x.w), a3));
        }
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (seq >= 3u) a2 = simd_sum(a2);
    if (seq >= 4u) a3 = simd_sum(a3);
    if (lane == 0u) {
        sg_acc[0u * 4u + sg] = a0;
        sg_acc[1u * 4u + sg] = a1;
        if (seq >= 3u) sg_acc[2u * 4u + sg] = a2;
        if (seq >= 4u) sg_acc[3u * 4u + sg] = a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < seq) {
        uint base = tid * 4u;
        float total = (sg_acc[base + 0u] + sg_acc[base + 1u]) + (sg_acc[base + 2u] + sg_acc[base + 3u]);
        float v = total / float(p.hc);
        if (row < p.lowrank) {
            w_mid[tid * p.lowrank + row] = half(v / (1.0f + fast::exp(-v)));
        } else if (p.has_combine != 0u && row < p.lowrank + p.hc) {
            inject[tid * p.hc + (row - p.lowrank)] = 2.0f / (1.0f + fast::exp(-v));
        }
    }
}

kernel void q4_hc_down_silu_div_q6_small(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    device half* w_mid [[buffer(4)]], device float* inject [[buffer(5)]],
    constant Q4HcDownSmallParams& p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_acc[16];
    q4_hc_down_silu_div_q6_small_impl<half>(x, weight, scales, biases, w_mid, inject, p, sg_acc, row, tid, lane, sg);
}

kernel void q4_hc_down_silu_div_q6_small_bf16(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device half* w_mid [[buffer(4)]], device float* inject [[buffer(5)]],
    constant Q4HcDownSmallParams& p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_acc[16];
    q4_hc_down_silu_div_q6_small_impl<bfloat>(x, weight, scales, biases, w_mid, inject, p, sg_acc, row, tid, lane, sg);
}

struct Q4HcUpMixSmallParams {
    uint seq_len;
    uint d;
    uint hc;
    uint lowrank;
    uint group_size;
};

/// Fused small-batch (`seq = 2..=4`, `lowrank == 256`, `bits == 6`) `hc_up` + `sigmoid_mix_mean`:
/// Reads `[8192, 256]` Q6 weights ONCE across all `seq` tokens!
/// Grid: (ceil(d / 8), 1, 1), TG: (128, 1, 1).
template <typename SBType>
inline void q4_hc_up_sigmoid_mix_q6_small_impl(
    const device half* w_mid,
    const device half* normed,
    const device uint* up_w,
    const device SBType* up_s,
    const device SBType* up_b,
    device half* mixed,
    constant Q4HcUpMixSmallParams& p,
    uint tgid, uint lane, uint sg
) {
    uint half_sg = lane >> 4u;
    uint hl = lane & 15u;
    uint j = tgid * 8u + sg * 2u + half_sg;
    if (j >= p.d) return;

    uint seq = p.seq_len;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.lowrank >> group_shift;
    uint words_per_row = (p.lowrank >> 4u) * 3u;
    uint g = (hl << 4u) >> group_shift;
    uint w_off = hl * 3u;
    uint x_off = hl << 4u;
    uint hc_dim = p.hc * p.d;

    const device half4* xp0 = (const device half4*)(w_mid + x_off);
    float4 f00 = float4(xp0[0]), f01 = float4(xp0[1]), f02 = float4(xp0[2]), f03 = float4(xp0[3]);
    float4 s40 = (f00 + f01) + (f02 + f03);
    float xs0 = (s40.x + s40.y) + (s40.z + s40.w);

    const device half4* xp1 = (const device half4*)(w_mid + p.lowrank + x_off);
    float4 f10 = float4(xp1[0]), f11 = float4(xp1[1]), f12 = float4(xp1[2]), f13 = float4(xp1[3]);
    float4 s41 = (f10 + f11) + (f12 + f13);
    float xs1 = (s41.x + s41.y) + (s41.z + s41.w);

    float4 f20 = 0, f21 = 0, f22 = 0, f23 = 0; float xs2 = 0.0f;
    if (seq >= 3u) {
        const device half4* xp2 = (const device half4*)(w_mid + 2u * p.lowrank + x_off);
        f20 = float4(xp2[0]); f21 = float4(xp2[1]); f22 = float4(xp2[2]); f23 = float4(xp2[3]);
        float4 s42 = (f20 + f21) + (f22 + f23);
        xs2 = (s42.x + s42.y) + (s42.z + s42.w);
    }
    float4 f30 = 0, f31 = 0, f32 = 0, f33 = 0; float xs3 = 0.0f;
    if (seq >= 4u) {
        const device half4* xp3 = (const device half4*)(w_mid + 3u * p.lowrank + x_off);
        f30 = float4(xp3[0]); f31 = float4(xp3[1]); f32 = float4(xp3[2]); f33 = float4(xp3[3]);
        float4 s43 = (f30 + f31) + (f32 + f33);
        xs3 = (s43.x + s43.y) + (s43.z + s43.w);
    }

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    for (uint c = 0u; c < p.hc; ++c) {
        uint row = c * p.d + j;
        const device uint* wu = up_w + row * words_per_row + w_off;
        uint u0 = wu[0], u1 = wu[1], u2 = wu[2];
        uint s0 = u0 & 0xFFFFu, s1 = u0 >> 16u;
        uint s2 = u1 & 0xFFFFu, s3 = u1 >> 16u;
        uint s4 = u2 & 0xFFFFu, s5 = u2 >> 16u;
        float4 w0 = float4(float(s0 & 0x3Fu), float((s0 >> 6u) & 0x3Fu), float(((s0 >> 12u) | (s1 << 4u)) & 0x3Fu), float((s1 >> 2u) & 0x3Fu));
        float4 w1 = float4(float((s1 >> 8u) & 0x3Fu), float(((s1 >> 14u) | (s2 << 2u)) & 0x3Fu), float((s2 >> 4u) & 0x3Fu), float(s2 >> 10u));
        float4 w2 = float4(float(s3 & 0x3Fu), float((s3 >> 6u) & 0x3Fu), float(((s3 >> 12u) | (s4 << 4u)) & 0x3Fu), float((s4 >> 2u) & 0x3Fu));
        float4 w3 = float4(float((s4 >> 8u) & 0x3Fu), float(((s4 >> 14u) | (s5 << 2u)) & 0x3Fu), float((s5 >> 4u) & 0x3Fu), float(s5 >> 10u));
        float sc = sb_to_float(up_s[row * groups_per_row + g]);
        float bi = sb_to_float(up_b[row * groups_per_row + g]);

        float v0 = fma(sc, (dot(w0, f00) + dot(w1, f01)) + (dot(w2, f02) + dot(w3, f03)), bi * xs0);
        v0 += simd_shuffle_xor(v0, 8u); v0 += simd_shuffle_xor(v0, 4u); v0 += simd_shuffle_xor(v0, 2u); v0 += simd_shuffle_xor(v0, 1u);
        if (hl == 0u) m0 = fma(1.0f / (1.0f + fast::exp(-v0)), float(normed[row]), m0);

        float v1 = fma(sc, (dot(w0, f10) + dot(w1, f11)) + (dot(w2, f12) + dot(w3, f13)), bi * xs1);
        v1 += simd_shuffle_xor(v1, 8u); v1 += simd_shuffle_xor(v1, 4u); v1 += simd_shuffle_xor(v1, 2u); v1 += simd_shuffle_xor(v1, 1u);
        if (hl == 0u) m1 = fma(1.0f / (1.0f + fast::exp(-v1)), float(normed[hc_dim + row]), m1);

        if (seq >= 3u) {
            float v2 = fma(sc, (dot(w0, f20) + dot(w1, f21)) + (dot(w2, f22) + dot(w3, f23)), bi * xs2);
            v2 += simd_shuffle_xor(v2, 8u); v2 += simd_shuffle_xor(v2, 4u); v2 += simd_shuffle_xor(v2, 2u); v2 += simd_shuffle_xor(v2, 1u);
            if (hl == 0u) m2 = fma(1.0f / (1.0f + fast::exp(-v2)), float(normed[2u * hc_dim + row]), m2);
        }
        if (seq >= 4u) {
            float v3 = fma(sc, (dot(w0, f30) + dot(w1, f31)) + (dot(w2, f32) + dot(w3, f33)), bi * xs3);
            v3 += simd_shuffle_xor(v3, 8u); v3 += simd_shuffle_xor(v3, 4u); v3 += simd_shuffle_xor(v3, 2u); v3 += simd_shuffle_xor(v3, 1u);
            if (hl == 0u) m3 = fma(1.0f / (1.0f + fast::exp(-v3)), float(normed[3u * hc_dim + row]), m3);
        }
    }
    if (hl == 0u) {
        float inv_hc = 1.0f / float(p.hc);
        mixed[j] = half(m0 * inv_hc);
        mixed[p.d + j] = half(m1 * inv_hc);
        if (seq >= 3u) mixed[2u * p.d + j] = half(m2 * inv_hc);
        if (seq >= 4u) mixed[3u * p.d + j] = half(m3 * inv_hc);
    }
}

kernel void q4_hc_up_sigmoid_mix_q6_small(
    const device half* w_mid [[buffer(0)]], const device half* normed [[buffer(1)]],
    const device uint* up_w [[buffer(2)]], const device half* up_s [[buffer(3)]], const device half* up_b [[buffer(4)]],
    device half* mixed [[buffer(5)]], constant Q4HcUpMixSmallParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) { q4_hc_up_sigmoid_mix_q6_small_impl<half>(w_mid, normed, up_w, up_s, up_b, mixed, p, tgid, lane, sg); }

kernel void q4_hc_up_sigmoid_mix_q6_small_bf16(
    const device half* w_mid [[buffer(0)]], const device half* normed [[buffer(1)]],
    const device uint* up_w [[buffer(2)]], const device bfloat* up_s [[buffer(3)]], const device bfloat* up_b [[buffer(4)]],
    device half* mixed [[buffer(5)]], constant Q4HcUpMixSmallParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) { q4_hc_up_sigmoid_mix_q6_small_impl<bfloat>(w_mid, normed, up_w, up_s, up_b, mixed, p, tgid, lane, sg); }

/// `hyper[t, c*d + j] += x[t, j] * inject[t, c]`.
/// Grid: (ceil(d/256), hc, seq_len), TG: (256, 1, 1).
kernel void q4_hc_inject_add(
    device half* hyper               [[buffer(0)]],
    const device half* x             [[buffer(1)]],
    const device float* inject       [[buffer(2)]],
    constant Q4StreamParams& p       [[buffer(3)]],
    uint3 gid                        [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint c = gid.y;
    uint t = gid.z;
    if (j >= p.d || c >= p.hc || t >= p.seq_len) return;

    uint h_idx = (t * p.hc + c) * p.d + j;
    float inj = inject[t * p.hc + c];
    hyper[h_idx] = half(fma(float(x[t * p.d + j]), inj, float(hyper[h_idx])));
}

/// Qwen4 PLE Gating:
/// `dot = sum_j(key[t,c,j] * query[t,c,j]) / sqrt(d)`
/// `g = sqrt(max(|dot|, 1e-6)) * sign(dot)`
/// `gated[t,c,j] = sigmoid(g) * value[t,j]`.
/// Grid: (hc, seq_len, 1), TG: (256, 1, 1).
kernel void q4_ple_gate(
    const device half* key           [[buffer(0)]],
    const device half* query         [[buffer(1)]],
    const device half* value         [[buffer(2)]],
    device half* gated               [[buffer(3)]],
    constant Q4StreamParams& p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    uint c = tgid.x;
    uint t = tgid.y;
    if (c >= p.hc || t >= p.seq_len) return;

    uint base = (t * p.hc + c) * p.d;
    float acc = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        acc = fma(float(key[base + i]), float(query[base + i]), acc);
    }
    acc = simd_sum(acc);
    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (lane < 8u) ? sg_sums[lane] : 0.0f;
    total = simd_sum(total);
    if (tid == 0u) {
        float g_raw = total * rsqrt(float(p.d));
        float sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
        float g_signed = sqrt(max(fabs(g_raw), 1e-6f)) * sgn;
        sg_sums[0] = 1.0f / (1.0f + fast::exp(-g_signed));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate_s = sg_sums[0];

    const device half* v_row = value + t * p.d;
    for (uint i = tid; i < p.d; i += 256u) {
        gated[base + i] = half(gate_s * float(v_row[i]));
    }
}

struct Q4PleConvParams {
    uint seq_len;
    uint hc_dim;
    uint k;
    uint dilation;
};

/// Qwen4 PLE causal dilated depthwise Conv1d + SiLU + residual add into `hyper`:
/// `hyper[t, ch] += gated[t, ch] + silu(conv1d(concat(conv_state, norm_g))[t, ch])`
/// and updates `conv_state` in-place to the last `(k - 1) * dilation` rows.
/// Grid: (ceil(hc_dim/256), 1, 1), TG: (256, 1, 1).
kernel void q4_ple_dilated_conv_silu_add(
    const device half* gated         [[buffer(0)]],
    const device half* norm_g        [[buffer(1)]],
    device half* conv_state          [[buffer(2)]],
    const device float* conv_w       [[buffer(3)]],
    device half* hyper               [[buffer(4)]],
    constant Q4PleConvParams& p      [[buffer(5)]],
    uint ch                          [[thread_position_in_grid]]
) {
    if (ch >= p.hc_dim) return;
    uint state_len = (p.k - 1u) * p.dilation; // 9 for k=4, dilation=3
    float w[8];
    for (uint j = 0u; j < p.k; ++j) {
        w[j] = conv_w[ch * p.k + j];
    }
    float win[16];
    for (uint s = 0u; s < state_len; ++s) {
        win[s] = float(conv_state[s * p.hc_dim + ch]);
    }

    for (uint t = 0u; t < p.seq_len; ++t) {
        uint idx = t * p.hc_dim + ch;
        float xt = float(norm_g[idx]);
        float acc = xt * w[p.k - 1u];
        for (uint j = 0u; j + 1u < p.k; ++j) {
            acc = fma(win[j * p.dilation], w[j], acc);
        }
        float silu_y = acc / (1.0f + fast::exp(-acc));
        hyper[idx] = half(float(hyper[idx]) + float(gated[idx]) + silu_y);

        for (uint s = 0u; s + 1u < state_len; ++s) {
            win[s] = win[s + 1u];
        }
        if (state_len > 0u) {
            win[state_len - 1u] = xt;
        }
    }

    for (uint s = 0u; s < state_len; ++s) {
        conv_state[s * p.hc_dim + ch] = half(win[s]);
    }
}

/// Snapshot-recording variant of `q4_ple_dilated_conv_silu_add` for zero-replay speculative verification:
/// writes updated `conv_state` after each `t < seq_len - 1` into `snap_out [seq_len - 1, state_len, hc_dim]`.
kernel void q4_ple_dilated_conv_silu_add_snap(
    const device half* gated         [[buffer(0)]],
    const device half* norm_g        [[buffer(1)]],
    device half* conv_state          [[buffer(2)]],
    const device float* conv_w       [[buffer(3)]],
    device half* hyper               [[buffer(4)]],
    device half* snap_out            [[buffer(5)]],
    constant Q4PleConvParams& p      [[buffer(6)]],
    uint ch                          [[thread_position_in_grid]]
) {
    if (ch >= p.hc_dim) return;
    uint state_len = (p.k - 1u) * p.dilation;
    float w[8];
    for (uint j = 0u; j < p.k; ++j) w[j] = conv_w[ch * p.k + j];
    float win[16];
    for (uint s = 0u; s < state_len; ++s) win[s] = float(conv_state[s * p.hc_dim + ch]);
    uint state_stride = state_len * p.hc_dim;

    for (uint t = 0u; t < p.seq_len; ++t) {
        uint idx = t * p.hc_dim + ch;
        float xt = float(norm_g[idx]);
        float acc = xt * w[p.k - 1u];
        for (uint j = 0u; j + 1u < p.k; ++j) acc = fma(win[j * p.dilation], w[j], acc);
        float silu_y = acc / (1.0f + fast::exp(-acc));
        hyper[idx] = half(float(hyper[idx]) + float(gated[idx]) + silu_y);

        for (uint s = 0u; s + 1u < state_len; ++s) win[s] = win[s + 1u];
        if (state_len > 0u) win[state_len - 1u] = xt;
        if (t + 1u < p.seq_len) {
            device half* sn = snap_out + t * state_stride;
            for (uint s = 0u; s < state_len; ++s) sn[s * p.hc_dim + ch] = half(win[s]);
        }
    }

    for (uint s = 0u; s < state_len; ++s) conv_state[s * p.hc_dim + ch] = half(win[s]);
}

/// Qwen4 MTP input combine: `res_hc[t, c, j] = e_proj[t, j] + h_proj[t, c, j]`.
/// Grid: (ceil(hc*d / 256), seq_len, 1), TG: (256, 1, 1).
kernel void q4_mtp_combine_eh(
    const device half* e_proj        [[buffer(0)]],
    const device half* h_proj        [[buffer(1)]],
    device half* out_hyper           [[buffer(2)]],
    constant Q4StreamParams& p       [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint idx = gid.x;
    uint t = gid.y;
    uint hc_dim = p.hc * p.d;
    if (idx >= hc_dim || t >= p.seq_len) return;
    uint j = idx % p.d;
    out_hyper[t * hc_dim + idx] = half(float(e_proj[t * p.d + j]) + float(h_proj[t * hc_dim + idx]));
}

struct Q4QsaCacheParams {
    uint seq_len;
    uint start_pos;
    uint n_heads;        // 4
    uint head_dim;       // 128
    uint rotary_dim;     // 64
    uint compress_ratio; // 4
    uint max_seq_len;
    float eps;
};

/// Step 1 of QSA Indexer cache update:
/// - Writes `raw_k` from `qk_proj` into `idx_raw_k[start_pos + t]`
/// - Normalizes (`q_layernorm`) + applies partial RoPE (offset `start_pos + t`) to Q heads -> `q_idx_f32 [seq, n_heads, head_dim]`.
/// Grid: (n_heads + 1, seq_len, 1), TG: (128, 1, 1) (head_dim <= 128).
kernel void q4_qsa_prep_q_and_raw_k(
    const device half* qk_proj       [[buffer(0)]],
    const device float* q_norm_w     [[buffer(1)]],
    const device float* inv_freq     [[buffer(2)]],
    device half* idx_raw_k           [[buffer(3)]],
    device float* q_idx_f32          [[buffer(4)]],
    constant Q4QsaCacheParams& p     [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h > p.n_heads || t >= p.seq_len) return;
    uint stride = (p.n_heads + 1u) * p.head_dim;
    const device half* src = qk_proj + t * stride + h * p.head_dim;

    if (h == p.n_heads) {
        // Store raw_k into idx_raw_k[start_pos + t]
        uint dst_pos = p.start_pos + t;
        if (dst_pos < p.max_seq_len && tid < p.head_dim) {
            idx_raw_k[dst_pos * p.head_dim + tid] = src[tid];
        }
        return;
    }

    // Q head: RMSNorm(head_dim) + partial NeoX RoPE(rotary_dim) at position `start_pos + t`
    threadgroup float buf[128];
    threadgroup float sg_sums[4];
    float v = (tid < p.head_dim) ? float(src[tid]) : 0.0f;
    float ssq = simd_sum(v * v);
    if (lane == 0u) sg_sums[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = (lane < 4u) ? sg_sums[lane] : 0.0f;
    total_sq = simd_sum(total_sq);
    if (tid == 0u) sg_sums[0] = rsqrt(total_sq / float(p.head_dim) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.head_dim) {
        buf[tid] = v * sg_sums[0] * q_norm_w[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = p.rotary_dim >> 1u;
    device float* dst = q_idx_f32 + (t * p.n_heads + h) * p.head_dim;
    if (tid < p.head_dim) {
        if (tid < half_rot) {
            float pos = float(p.start_pos + t);
            float ang = pos * inv_freq[tid];
            float c = cos(ang), s = sin(ang);
            float x0 = buf[tid], x1 = buf[tid + half_rot];
            dst[tid] = fma(x0, c, -x1 * s);
            dst[tid + half_rot] = fma(x1, c, x0 * s);
        } else if (tid >= p.rotary_dim) {
            dst[tid] = buf[tid];
        }
    }
}

/// Step 2 of QSA Indexer cache update:
/// For each new token `t` (`pos = start_pos + t`), pool `compress_ratio` raw_k rows ending at `pos`,
/// apply `k_layernorm` + partial NeoX RoPE at offset `pos - (r - 1)`, store into `idx_block_k[pos]`.
/// Grid: (seq_len, 1, 1), TG: (128, 1, 1).
kernel void q4_qsa_pool_block_k(
    const device half* idx_raw_k     [[buffer(0)]],
    const device float* k_norm_w     [[buffer(1)]],
    const device float* inv_freq     [[buffer(2)]],
    device half* idx_block_k         [[buffer(3)]],
    constant Q4QsaCacheParams& p     [[buffer(4)]],
    uint t                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    if (t >= p.seq_len) return;
    int pos = int(p.start_pos + t);
    int r = int(p.compress_ratio);
    int block_start = pos - (r - 1);

    threadgroup float buf[128];
    threadgroup float sg_sums[4];

    float mean_v = 0.0f;
    if (tid < p.head_dim) {
        float acc = 0.0f;
        for (int j = 0; j < r; ++j) {
            int row = block_start + j;
            if (row >= 0) {
                acc += float(idx_raw_k[uint(row) * p.head_dim + tid]);
            }
        }
        // Match MLX: cast pooled mean to half before k_layernorm
        mean_v = float(half(acc / float(r)));
    }

    float ssq = simd_sum(mean_v * mean_v);
    if (lane == 0u) sg_sums[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = (lane < 4u) ? sg_sums[lane] : 0.0f;
    total_sq = simd_sum(total_sq);
    if (tid == 0u) sg_sums[0] = rsqrt(total_sq / float(p.head_dim) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.head_dim) {
        buf[tid] = mean_v * sg_sums[0] * k_norm_w[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = p.rotary_dim >> 1u;
    device half* dst = idx_block_k + uint(pos) * p.head_dim;
    if (tid < p.head_dim) {
        if (tid < half_rot) {
            float ang = float(block_start) * inv_freq[tid];
            float c = cos(ang), s = sin(ang);
            float x0 = buf[tid], x1 = buf[tid + half_rot];
            dst[tid] = half(fma(x0, c, -x1 * s));
            dst[tid + half_rot] = half(fma(x1, c, x0 * s));
        } else if (tid >= p.rotary_dim) {
            dst[tid] = half(buf[tid]);
        }
    }
}

struct Q4QsaSelectParams {
    uint seq_len;
    uint start_pos;
    uint n_heads;        // 4
    uint head_dim;       // 128
    uint compress_ratio; // 4
    uint n_blocks;       // kv_len / compress_ratio
    uint block_topk;     // 512
};

/// Score 4x4 tile of (blocks x queries): 4 simdgroups each handle 1 block across 4 queries,
/// sharing `kv` in registers (16x fewer TGs + 4x less `idx_block_k` DRAM traffic!).
/// Grid: (ceil(n_blocks/4), ceil(seq_len/4), 1), TG: (128, 1, 1).
kernel void q4_qsa_score_blocks(
    const device float* q_idx_f32    [[buffer(0)]],
    const device half* idx_block_k   [[buffer(1)]],
    device float* scores_out         [[buffer(2)]],
    constant Q4QsaSelectParams& p    [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    uint b = tgid.x * 4u + sg;
    uint t_base = tgid.y * 4u;
    if (b >= p.n_blocks || t_base >= p.seq_len) return;

    uint kb_row = b * p.compress_ratio + (p.compress_ratio - 1u);
    const device half4* k4 = (const device half4*)(idx_block_k + kb_row * p.head_dim);
    float4 kv = float4(k4[lane]); // head_dim = 128 -> 32 lanes * 4 = 128!
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    for (uint dt = 0u; dt < 4u; ++dt) {
        uint t = t_base + dt;
        if (t >= p.seq_len) break;
        uint q_pos = p.start_pos + t;
        uint n_complete = (q_pos + 1u) / p.compress_ratio;
        if (b >= n_complete) {
            if (lane == 0u) scores_out[t * p.n_blocks + b] = -INFINITY;
            continue;
        }
        float total = 0.0f;
        for (uint h = 0u; h < p.n_heads; ++h) {
            const device float4* q4 = (const device float4*)(q_idx_f32 + (t * p.n_heads + h) * p.head_dim);
            float d = simd_sum(dot(q4[lane], kv));
            total += max(d, 0.0f);
        }
        if (lane == 0u) {
            scores_out[t * p.n_blocks + b] = total * inv_sqrt_d;
        }
    }
}

/// Select top `k = min(block_topk, n_blocks)` blocks per query `t` via exact parallel threshold binary search,
/// plus append query `t`'s own partial tail block `n_complete` at index `k`.
/// Output: `selected_blocks [seq_len, k + 1]` (`0xFFFFFFFFu` for invalid slots).
/// Grid: (seq_len, 1, 1), TG: (256, 1, 1).
kernel void q4_qsa_topk_blocks(
    const device float* scores       [[buffer(0)]],
    device uint* selected_blocks     [[buffer(1)]],
    constant Q4QsaSelectParams& p    [[buffer(2)]],
    uint t                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]]
) {
    if (t >= p.seq_len) return;
    uint k = min(p.block_topk, p.n_blocks);
    uint q_pos = p.start_pos + t;
    uint n_complete = (q_pos + 1u) / p.compress_ratio;
    const device float* s_row = scores + t * p.n_blocks;
    device uint* dst = selected_blocks + t * (k + 1u);

    // Fast path: all complete blocks fit within k
    if (n_complete <= k) {
        for (uint i = tid; i < k; i += 256u) {
            dst[i] = (i < n_complete) ? i : 0xFFFFFFFFu;
        }
        if (tid == 0u) dst[k] = n_complete;
        return;
    }

    // 1. Find [lo, hi] range across valid scores [0, n_complete)
    float lmin = INFINITY;
    float lmax = -INFINITY;
    for (uint b = tid; b < n_complete; b += 256u) {
        float s = s_row[b];
        lmin = min(lmin, s);
        lmax = max(lmax, s);
    }
    lmin = simd_min(lmin);
    lmax = simd_max(lmax);
    threadgroup float tg_min[8];
    threadgroup float tg_max[8];
    threadgroup uint tg_cnt[8];
    threadgroup atomic_uint out_cursor;
    if (lane == 0u) { tg_min[sg] = lmin; tg_max[sg] = lmax; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lo = simd_min((lane < 8u) ? tg_min[lane] : INFINITY);
    float hi = simd_max((lane < 8u) ? tg_max[lane] : -INFINITY);
    if (tid == 0u) { tg_min[0] = lo; tg_max[0] = hi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lo = tg_min[0];
    hi = tg_max[0];

    // 2. 28 iterations of binary search for the exact k-th largest threshold
    for (uint iter = 0u; iter < 28u; ++iter) {
        float mid = 0.5f * (lo + hi);
        uint c = 0u;
        for (uint b = tid; b < n_complete; b += 256u) {
            if (s_row[b] > mid) c += 1u;
        }
        c = simd_sum(c);
        if (lane == 0u) tg_cnt[sg] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total = simd_sum((lane < 8u) ? tg_cnt[lane] : 0u);
        if (tid == 0u) tg_cnt[0] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_cnt[0] >= k) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    // 3. Emit strictly-greater-than-hi blocks first (< k guaranteed), then tie blocks [lo, hi] up to k
    if (tid == 0u) atomic_store_explicit(&out_cursor, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < n_complete; b += 256u) {
        if (s_row[b] > hi) {
            uint pos = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);
            if (pos < k) dst[pos] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < n_complete; b += 256u) {
        if (s_row[b] <= hi && s_row[b] >= lo) {
            uint pos = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);
            if (pos < k) dst[pos] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint filled = atomic_load_explicit(&out_cursor, memory_order_relaxed);
    for (uint i = filled + tid; i < k; i += 256u) {
        dst[i] = 0xFFFFFFFFu;
    }
    if (tid == 0u) dst[k] = n_complete;
}

struct Q4SparseSdpaParams {
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint start_pos;
    uint seq_len;
    uint max_seq_len;
    uint num_sel_blocks; // k + 1
    uint compress_ratio; // 4
    float scale;
};

/// GQA-grouped, 4-token-unrolled half4 Sparse SDPA over QSA-selected key blocks `selected_blocks [seq_len, num_sel_blocks]`.
/// Grid: (num_kv_heads, seq_len, 1), TG: (gqa * 32, 1, 1) (shares K/V reads across all `gqa` heads!).
kernel void q4_sdpa_sparse_indexed_gqa(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    const device uint* sel_blocks    [[buffer(3)]],
    device half* out                 [[buffer(4)]],
    constant Q4SparseSdpaParams& p   [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]]
) {
    uint kv_h = tgid.x;
    uint t = tgid.y;
    uint gqa = p.num_heads / p.num_kv_heads;
    if (kv_h >= p.num_kv_heads || t >= p.seq_len || sg_id >= gqa) return;

    uint h = kv_h * gqa + sg_id;
    uint q_pos = p.start_pos + t;
    uint d4 = p.head_dim >> 2u;
    bool has_hi = (d4 > 32u);
    float scale_log2 = p.scale * 1.4426950408889634f;

    const device half4* q4 = (const device half4*)(q + (t * p.num_heads + h) * p.head_dim);
    float4 qr0 = (lane < d4) ? float4(q4[lane]) * scale_log2 : float4(0.0f);
    float4 qr1 = (has_hi && lane + 32u < d4) ? float4(q4[lane + 32u]) * scale_log2 : float4(0.0f);
    float4 or0 = float4(0.0f);
    float4 or1 = float4(0.0f);

    const device half4* kc4 = (const device half4*)(k_cache + kv_h * p.max_seq_len * p.head_dim);
    const device half4* vc4 = (const device half4*)(v_cache + kv_h * p.max_seq_len * p.head_dim);
    const device uint* blk_row = sel_blocks + t * p.num_sel_blocks;

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint bi = 0u; bi < p.num_sel_blocks; ++bi) {
        uint blk = blk_row[bi];
        if (blk == 0xFFFFFFFFu) continue;
        uint tok_base = blk * p.compress_ratio;
        if (p.compress_ratio == 4u && tok_base + 3u <= q_pos) {
            uint o0 = tok_base * d4;
            uint o1 = (tok_base + 1u) * d4;
            uint o2 = (tok_base + 2u) * d4;
            uint o3 = (tok_base + 3u) * d4;
            float s0 = (lane < d4) ? dot(qr0, float4(kc4[o0 + lane])) : 0.0f;
            float s1 = (lane < d4) ? dot(qr0, float4(kc4[o1 + lane])) : 0.0f;
            float s2 = (lane < d4) ? dot(qr0, float4(kc4[o2 + lane])) : 0.0f;
            float s3 = (lane < d4) ? dot(qr0, float4(kc4[o3 + lane])) : 0.0f;
            if (has_hi && lane + 32u < d4) {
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
                float4 va0 = fma(float4(b0), float4(vc4[o0 + lane]), float4(b1) * float4(vc4[o1 + lane]));
                va0 = fma(float4(b2), float4(vc4[o2 + lane]), va0);
                va0 = fma(float4(b3), float4(vc4[o3 + lane]), va0);
                or0 = fma(or0, float4(alpha), va0);
            }
            if (has_hi && lane + 32u < d4) {
                float4 va1 = fma(float4(b0), float4(vc4[o0 + lane + 32u]), float4(b1) * float4(vc4[o1 + lane + 32u]));
                va1 = fma(float4(b2), float4(vc4[o2 + lane + 32u]), va1);
                va1 = fma(float4(b3), float4(vc4[o3 + lane + 32u]), va1);
                or1 = fma(or1, float4(alpha), va1);
            }
        } else {
            for (uint j = 0u; j < p.compress_ratio; ++j) {
                uint tok = tok_base + j;
                if (tok > q_pos) continue;
                uint o0 = tok * d4;
                float s0 = (lane < d4) ? dot(qr0, float4(kc4[o0 + lane])) : 0.0f;
                if (has_hi && lane + 32u < d4) s0 += dot(qr1, float4(kc4[o0 + lane + 32u]));
                s0 = simd_sum(s0);
                float m_new = max(m_i, s0);
                float alpha = fast::exp2(m_i - m_new);
                float b0 = fast::exp2(s0 - m_new);
                l_i = fma(l_i, alpha, b0);
                m_i = m_new;
                if (lane < d4) or0 = fma(or0, float4(alpha), float4(b0) * float4(vc4[o0 + lane]));
                if (has_hi && lane + 32u < d4) {
                    or1 = fma(or1, float4(alpha), float4(b0) * float4(vc4[o0 + lane + 32u]));
                }
            }
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device half4* o4 = (device half4*)(out + (t * p.num_heads + h) * p.head_dim);
    if (lane < d4) o4[lane] = half4(or0 * inv_l);
    if (has_hi && lane + 32u < d4) o4[lane + 32u] = half4(or1 * inv_l);
}

/// Online-softmax GQA SDPA over QSA-selected key blocks `selected_blocks [seq_len, num_sel_blocks]`.
/// Grid: (num_heads, seq_len, 1), TG: (32, 1, 1) (1 simdgroup per (head, query), head_dim <= 256).
kernel void q4_sdpa_sparse_indexed(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    const device uint* sel_blocks    [[buffer(3)]],
    device half* out                 [[buffer(4)]],
    constant Q4SparseSdpaParams& p   [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.num_heads || t >= p.seq_len) return;

    uint kv_h = h / (p.num_heads / p.num_kv_heads);
    uint q_pos = p.start_pos + t;
    uint hd = p.head_dim;
    uint n_per_lane = hd / 32u; // 8 for head_dim=256

    const device half* q_ptr = q + (t * p.num_heads + h) * hd;
    float q_reg[8];
    float o_reg[8];
    for (uint i = 0u; i < n_per_lane; ++i) {
        q_reg[i] = float(q_ptr[lane * n_per_lane + i]);
        o_reg[i] = 0.0f;
    }

    const device half* k_head = k_cache + kv_h * p.max_seq_len * hd;
    const device half* v_head = v_cache + kv_h * p.max_seq_len * hd;
    const device uint* blk_row = sel_blocks + t * p.num_sel_blocks;

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint bi = 0u; bi < p.num_sel_blocks; ++bi) {
        uint blk = blk_row[bi];
        if (blk == 0xFFFFFFFFu) continue;
        uint tok_base = blk * p.compress_ratio;
        for (uint j = 0u; j < p.compress_ratio; ++j) {
            uint tok = tok_base + j;
            if (tok > q_pos) continue;
            const device half* k_ptr = k_head + tok * hd;
            const device half* v_ptr = v_head + tok * hd;
            float dot_qk = 0.0f;
            for (uint i = 0u; i < n_per_lane; ++i) {
                dot_qk = fma(q_reg[i], float(k_ptr[lane * n_per_lane + i]), dot_qk);
            }
            float score = simd_sum(dot_qk) * p.scale;
            float new_m = max(m_i, score);
            float alpha = exp(m_i - new_m);
            float w = exp(score - new_m);
            l_i = fma(l_i, alpha, w);
            for (uint i = 0u; i < n_per_lane; ++i) {
                o_reg[i] = fma(o_reg[i], alpha, w * float(v_ptr[lane * n_per_lane + i]));
            }
            m_i = new_m;
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device half* o_ptr = out + (t * p.num_heads + h) * hd;
    for (uint i = 0u; i < n_per_lane; ++i) {
        o_ptr[lane * n_per_lane + i] = half(o_reg[i] * inv_l);
    }
}

struct Q4SparseSplitParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint max_seq_len;
    uint num_sel_blocks;
    uint compress_ratio;
    uint num_splits;
    float scale;
};

/// GQA-grouped Split-KV Sparse FlashDecoding for Qwen 4 decode (`seq_len == 1`, `head_dim <= 256`, `head_dim % 4 == 0`).
/// Grid: (n_kv_heads, num_splits, 1), TG: (gqa * 32, 1, 1).
/// Outputs log2-domain `(partial_m, partial_l, partial_o)` compatible with `sdpa_decode_reduce`!
kernel void q4_sdpa_sparse_gqa_splitkv(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    const device uint* sel_blocks    [[buffer(3)]],
    device float* partial_m          [[buffer(4)]],
    device float* partial_l          [[buffer(5)]],
    device float* partial_o          [[buffer(6)]],
    constant Q4SparseSplitParams& p  [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]]
) {
    uint kv_h = tgid.x;
    uint split = tgid.y;
    uint gqa = p.n_heads / p.n_kv_heads;
    if (kv_h >= p.n_kv_heads || split >= p.num_splits || sg_id >= gqa) return;

    uint h = kv_h * gqa + sg_id;
    uint chunk = (p.num_sel_blocks + p.num_splits - 1u) / p.num_splits;
    uint b_start = split * chunk;
    uint b_end = min(b_start + chunk, p.num_sel_blocks);
    uint out_idx = h * p.num_splits + split;

    if (b_start >= b_end) {
        if (lane == 0u) {
            partial_m[out_idx] = -INFINITY;
            partial_l[out_idx] = 0.0f;
        }
        return;
    }

    uint d4 = p.head_dim >> 2u;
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

    for (uint bi = b_start; bi < b_end; ++bi) {
        uint blk = sel_blocks[bi];
        if (blk == 0xFFFFFFFFu) continue;
        uint tok_base = blk * p.compress_ratio;
        if (p.compress_ratio == 4u && tok_base + 3u <= p.start_pos) {
            // Fast 4-token unrolled path (all 512 complete blocks!)
            uint o0 = tok_base * d4;
            uint o1 = (tok_base + 1u) * d4;
            uint o2 = (tok_base + 2u) * d4;
            uint o3 = (tok_base + 3u) * d4;
            float s0 = (lane < d4) ? dot(qr0, float4(kc4[o0 + lane])) : 0.0f;
            float s1 = (lane < d4) ? dot(qr0, float4(kc4[o1 + lane])) : 0.0f;
            float s2 = (lane < d4) ? dot(qr0, float4(kc4[o2 + lane])) : 0.0f;
            float s3 = (lane < d4) ? dot(qr0, float4(kc4[o3 + lane])) : 0.0f;
            if (has_hi && lane + 32u < d4) {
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
                float4 va0 = fma(float4(b0), float4(vc4[o0 + lane]), float4(b1) * float4(vc4[o1 + lane]));
                va0 = fma(float4(b2), float4(vc4[o2 + lane]), va0);
                va0 = fma(float4(b3), float4(vc4[o3 + lane]), va0);
                or0 = fma(or0, float4(alpha), va0);
            }
            if (has_hi && lane + 32u < d4) {
                float4 va1 = fma(float4(b0), float4(vc4[o0 + lane + 32u]), float4(b1) * float4(vc4[o1 + lane + 32u]));
                va1 = fma(float4(b2), float4(vc4[o2 + lane + 32u]), va1);
                va1 = fma(float4(b3), float4(vc4[o3 + lane + 32u]), va1);
                or1 = fma(or1, float4(alpha), va1);
            }
        } else {
            for (uint j = 0u; j < p.compress_ratio; ++j) {
                uint tok = tok_base + j;
                if (tok > p.start_pos) continue;
                uint o0 = tok * d4;
                float s0 = (lane < d4) ? dot(qr0, float4(kc4[o0 + lane])) : 0.0f;
                if (has_hi && lane + 32u < d4) s0 += dot(qr1, float4(kc4[o0 + lane + 32u]));
                s0 = simd_sum(s0);
                float m_new = max(m_i, s0);
                float alpha = fast::exp2(m_i - m_new);
                float b0 = fast::exp2(s0 - m_new);
                l_i = fma(l_i, alpha, b0);
                m_i = m_new;
                if (lane < d4) or0 = fma(or0, float4(alpha), float4(b0) * float4(vc4[o0 + lane]));
                if (has_hi && lane + 32u < d4) {
                    or1 = fma(or1, float4(alpha), float4(b0) * float4(vc4[o0 + lane + 32u]));
                }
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
