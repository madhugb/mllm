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

// ============================================================================
// 1. Embedding Lookup -> F16 hidden buffer (`device half* out`)
// ============================================================================

struct EmbedQuantParams {
    uint seq_len;
    uint hidden_size;
    uint group_size;
    uint bits;
    uint scale_is_bf16;
    uint bias_is_bf16;
};

kernel void embedding_mlx_quant(
    const device uint* token_ids     [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device ushort* scales      [[buffer(2)]],
    const device ushort* biases      [[buffer(3)]],
    device half* out                 [[buffer(4)]],
    constant EmbedQuantParams& p     [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint pack_factor = 32u / p.bits;
    uint words_per_row = p.hidden_size / pack_factor;
    uint w_col = gid.x;
    uint t = gid.y;
    if (w_col >= words_per_row || t >= p.seq_len) return;

    uint row = token_ids[t];
    uint groups_per_row = p.hidden_size / p.group_size;
    uint elem_base = w_col * pack_factor;
    uint g = elem_base / p.group_size;

    uint word = weight[row * words_per_row + w_col];
    float scale = decode_f16_or_bf16(scales, row * groups_per_row + g, p.scale_is_bf16);
    float qbias = decode_f16_or_bf16(biases, row * groups_per_row + g, p.bias_is_bf16);

    uint mask = (1u << p.bits) - 1u;
    uint out_base = t * p.hidden_size + elem_base;
    for (uint k = 0; k < pack_factor; k++) {
        float q = float((word >> (k * p.bits)) & mask);
        out[out_base + k] = half(fma(q, scale, qbias));
    }
}

struct EmbedDenseParams {
    uint seq_len;
    uint hidden_size;
    uint dtype_tag; // 0 = F32, 1 = F16, 2 = BF16
};

kernel void embedding_dense(
    const device uint* token_ids     [[buffer(0)]],
    const device uchar* weight_raw   [[buffer(1)]],
    device half* out                 [[buffer(2)]],
    constant EmbedDenseParams& p     [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint t = gid.y;
    if (col >= p.hidden_size || t >= p.seq_len) return;

    uint row = token_ids[t];
    uint idx = row * p.hidden_size + col;
    float val;
    if (p.dtype_tag == 0u) {
        val = ((const device float*)weight_raw)[idx];
    } else {
        val = decode_f16_or_bf16((const device ushort*)weight_raw, idx, p.dtype_tag == 2u ? 1u : 0u);
    }
    out[t * p.hidden_size + col] = half(val);
}

// ============================================================================
// 2. RMSNorm (F16 I/O, F32 Internal Accumulation for Exact Precision)
// ============================================================================

struct RmsNormParams {
    uint rows;
    uint dim;
    float eps;
};

kernel void rms_norm(
    const device half* x             [[buffer(0)]],
    const device float* weight       [[buffer(1)]],
    device half* out                 [[buffer(2)]],
    constant RmsNormParams& p        [[buffer(3)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float shared[8];

    uint base = row * p.dim;
    float sum_sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = float(x[base + i]);
        sum_sq = fma(v, v, sum_sq);
    }

    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0u) {
        shared[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31u) / 32u;
    float total = (tid < num_sg) ? shared[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0u) {
        shared[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared[0];
    for (uint i = tid; i < p.dim; i += tg_size) {
        out[base + i] = half(float(x[base + i]) * inv_rms * weight[i]);
    }
}

kernel void rms_norm_residual(
    device half* hidden              [[buffer(0)]],
    const device half* residual      [[buffer(1)]],
    const device float* weight       [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant RmsNormParams& p        [[buffer(4)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float shared[8];

    uint base = row * p.dim;
    float sum_sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = float(hidden[base + i]) + float(residual[base + i]);
        hidden[base + i] = half(v);
        sum_sq = fma(v, v, sum_sq);
    }

    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0u) {
        shared[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31u) / 32u;
    float total = (tid < num_sg) ? shared[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0u) {
        shared[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared[0];
    for (uint i = tid; i < p.dim; i += tg_size) {
        out[base + i] = half(float(hidden[base + i]) * inv_rms * weight[i]);
    }
}

kernel void rms_norm_inplace(
    device half* x                   [[buffer(0)]],
    const device float* weight       [[buffer(1)]],
    constant RmsNormParams& p        [[buffer(2)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint base = row * p.dim;
    float sum_sq = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) {
        float v = float(x[base + i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(sum_sq / float(p.dim) + p.eps);
    for (uint i = lane; i < p.dim; i += 32u) {
        x[base + i] = half(float(x[base + i]) * inv_rms * weight[i]);
    }
}

kernel void add_inplace(
    device half* dst                 [[buffer(0)]],
    const device half* src           [[buffer(1)]],
    constant uint& count             [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid < count) {
        dst[gid] = half(float(dst[gid]) + float(src[gid]));
    }
}

// ============================================================================
// 3. RoPE & Fused K-RoPE + KV Cache Write (Native F16 Q/K/V & F16 KV Cache)
// ============================================================================

struct RopeParams {
    uint n_heads;
    uint head_dim;
    uint start_pos;
    uint seq_len;
    uint max_seq_len;
};

kernel void rope_inplace(
    device half* x                   [[buffer(0)]],
    const device float* inv_freq     [[buffer(1)]],
    constant RopeParams& p           [[buffer(2)]],
    uint3 gid                        [[thread_position_in_grid]]
) {
    uint half_dim = p.head_dim / 2u;
    uint i = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (i >= half_dim || h >= p.n_heads || t >= p.seq_len) return;

    float angle = float(p.start_pos + t) * inv_freq[i];
    float c = cos(angle);
    float s = sin(angle);

    uint base = (t * p.n_heads + h) * p.head_dim;
    float x0 = float(x[base + i]);
    float x1 = float(x[base + i + half_dim]);
    x[base + i]            = half(x0 * c - x1 * s);
    x[base + i + half_dim] = half(x1 * c + x0 * s);
}

kernel void rope_k_and_kv_write(
    const device half* k_in          [[buffer(0)]],
    const device half* v_in          [[buffer(1)]],
    device half* k_cache             [[buffer(2)]],
    device half* v_cache             [[buffer(3)]],
    const device float* inv_freq     [[buffer(4)]],
    constant RopeParams& p           [[buffer(5)]],
    uint3 gid                        [[thread_position_in_grid]]
) {
    uint half_dim = p.head_dim / 2u;
    uint i = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (i >= half_dim || h >= p.n_heads || t >= p.seq_len) return;

    uint pos = p.start_pos + t;
    float angle = float(pos) * inv_freq[i];
    float c = cos(angle);
    float s = sin(angle);

    uint src_base = (t * p.n_heads + h) * p.head_dim;
    float k0 = float(k_in[src_base + i]);
    float k1 = float(k_in[src_base + i + half_dim]);

    uint dst_base = (h * p.max_seq_len + pos) * p.head_dim;
    k_cache[dst_base + i]            = half(k0 * c - k1 * s);
    k_cache[dst_base + i + half_dim] = half(k1 * c + k0 * s);
    v_cache[dst_base + i]            = v_in[src_base + i];
    v_cache[dst_base + i + half_dim] = v_in[src_base + i + half_dim];
}

// ============================================================================
// 4. High-Bandwidth QMV (Native F16 Activations -> 2x Less L1/RAM Activation BW!)
//    OutType template: `half` for all layer projections, `float` for `lm_head` logits!
// ============================================================================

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

template <typename SBType, typename OutType>
inline void qmv_mlx_q4_2rows_impl(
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
    uint row0 = (tgid.x * simds_per_tg + simd_id) * 2u;
    uint t = tgid.y;
    if (row0 >= p.out_features || t >= p.seq_len) return;
    bool valid1 = (row0 + 1u) < p.out_features;

    uint pairs_per_row = p.in_features / 16u;
    uint groups_per_row = p.in_features / p.group_size;
    const device half* x_row = x + t * p.in_features;

    const device uint2* w_pairs = (const device uint2*)weight;
    uint r0_p = row0 * pairs_per_row;
    uint r1_p = valid1 ? (row0 + 1u) * pairs_per_row : r0_p;
    uint r0_sb = row0 * groups_per_row;
    uint r1_sb = valid1 ? (row0 + 1u) * groups_per_row : r0_sb;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint p_col = simd_lane; p_col < pairs_per_row; p_col += 32u) {
        uint xb = p_col * 16u;
        half4 hx0 = *((const device half4*)(x_row + xb));
        half4 hx1 = *((const device half4*)(x_row + xb + 4u));
        half4 hx2 = *((const device half4*)(x_row + xb + 8u));
        half4 hx3 = *((const device half4*)(x_row + xb + 12u));
        float4 s4 = (float4(hx0) + float4(hx1)) + (float4(hx2) + float4(hx3));
        float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
        uint g = xb / p.group_size;

        {
            uint2 wp = w_pairs[r0_p + p_col];
            float s = sb_to_float(scales[r0_sb + g]);
            float b = sb_to_float(biases[r0_sb + g]);
            acc0 = fma(s, dot16_q4_h4(wp, hx0, hx1, hx2, hx3), fma(b, x_sum, acc0));
        }
        if (valid1) {
            uint2 wp = w_pairs[r1_p + p_col];
            float s = sb_to_float(scales[r1_sb + g]);
            float b = sb_to_float(biases[r1_sb + g]);
            acc1 = fma(s, dot16_q4_h4(wp, hx0, hx1, hx2, hx3), fma(b, x_sum, acc1));
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);

    if (simd_lane == 0u) {
        uint out_base = t * p.out_features;
        out[out_base + row0] = OutType(acc0 + (p.has_linear_bias ? lin_bias[row0] : 0.0f));
        if (valid1) {
            out[out_base + row0 + 1u] = OutType(acc1 + (p.has_linear_bias ? lin_bias[row0 + 1u] : 0.0f));
        }
    }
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
    qmv_mlx_q4_2rows_impl<half, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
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
    qmv_mlx_q4_2rows_impl<bfloat, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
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
    qmv_mlx_q4_2rows_impl<half, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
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
    qmv_mlx_q4_2rows_impl<bfloat, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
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
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    uint total_rows = p.q_out + p.k_out + p.v_out;
    if (row0 >= total_rows) return;

    const device uint2* w_pairs;
    const device SBType* scales;
    const device SBType* biases;
    const device float* lin_bias;
    device half* out;
    uint has_bias;
    uint local_row;
    uint local_max;

    if (row0 < p.q_out) {
        w_pairs = (const device uint2*)w_q;
        scales = s_q; biases = b_q; lin_bias = lb_q; out = out_q;
        has_bias = p.has_q_bias; local_row = row0; local_max = p.q_out;
    } else if (row0 < p.q_out + p.k_out) {
        w_pairs = (const device uint2*)w_k;
        scales = s_k; biases = b_k; lin_bias = lb_k; out = out_k;
        has_bias = p.has_k_bias; local_row = row0 - p.q_out; local_max = p.k_out;
    } else {
        w_pairs = (const device uint2*)w_v;
        scales = s_v; biases = b_v; lin_bias = lb_v; out = out_v;
        has_bias = p.has_v_bias; local_row = row0 - p.q_out - p.k_out; local_max = p.v_out;
    }

    bool valid1 = (local_row + 1u) < local_max;
    uint pairs_per_row = p.in_features / 16u;
    uint groups_per_row = p.in_features / p.group_size;

    uint r0_p = local_row * pairs_per_row;
    uint r1_p = valid1 ? (local_row + 1u) * pairs_per_row : r0_p;
    uint r0_sb = local_row * groups_per_row;
    uint r1_sb = valid1 ? (local_row + 1u) * groups_per_row : r0_sb;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint p_col = simd_lane; p_col < pairs_per_row; p_col += 32u) {
        uint xb = p_col * 16u;
        half4 hx0 = *((const device half4*)(x + xb));
        half4 hx1 = *((const device half4*)(x + xb + 4u));
        half4 hx2 = *((const device half4*)(x + xb + 8u));
        half4 hx3 = *((const device half4*)(x + xb + 12u));
        float4 s4 = (float4(hx0) + float4(hx1)) + (float4(hx2) + float4(hx3));
        float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
        uint g = xb / p.group_size;

        {
            uint2 wp = w_pairs[r0_p + p_col];
            float s = sb_to_float(scales[r0_sb + g]);
            float b = sb_to_float(biases[r0_sb + g]);
            acc0 = fma(s, dot16_q4_h4(wp, hx0, hx1, hx2, hx3), fma(b, x_sum, acc0));
        }
        if (valid1) {
            uint2 wp = w_pairs[r1_p + p_col];
            float s = sb_to_float(scales[r1_sb + g]);
            float b = sb_to_float(biases[r1_sb + g]);
            acc1 = fma(s, dot16_q4_h4(wp, hx0, hx1, hx2, hx3), fma(b, x_sum, acc1));
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);

    if (simd_lane == 0u) {
        out[local_row] = half(acc0 + (has_bias ? lin_bias[local_row] : 0.0f));
        if (valid1) {
            out[local_row + 1u] = half(acc1 + (has_bias ? lin_bias[local_row + 1u] : 0.0f));
        }
    }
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

    uint pairs_per_row = p.in_features / 16u;
    uint groups_per_row = p.in_features / p.group_size;
    const device uint2* w_pairs = (const device uint2*)weight;
    uint r_p = row * pairs_per_row;
    uint r_sb = row * groups_per_row;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint M = min(p.seq_len, 8u);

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

    float lb = p.has_linear_bias ? lin_bias[row] : 0.0f;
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
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;

    uint pairs_per_row = p.in_features / 16u;
    uint groups_per_row = p.in_features / p.group_size;

    const device uint2* wg = (const device uint2*)w_gate;
    const device uint2* wu = (const device uint2*)w_up;

    uint r_p = row * pairs_per_row;
    uint r_sb = row * groups_per_row;

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (uint p_col = simd_lane; p_col < pairs_per_row; p_col += 32u) {
        uint xb = p_col * 16u;
        half4 hx0 = *((const device half4*)(x + xb));
        half4 hx1 = *((const device half4*)(x + xb + 4u));
        half4 hx2 = *((const device half4*)(x + xb + 8u));
        half4 hx3 = *((const device half4*)(x + xb + 12u));
        float4 s4 = (float4(hx0) + float4(hx1)) + (float4(hx2) + float4(hx3));
        float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
        uint g = xb / p.group_size;

        {
            uint2 wp = wg[r_p + p_col];
            float s = sb_to_float(s_gate[r_sb + g]);
            float b = sb_to_float(b_gate[r_sb + g]);
            g_acc = fma(s, dot16_q4_h4(wp, hx0, hx1, hx2, hx3), fma(b, x_sum, g_acc));
        }
        {
            uint2 wp = wu[r_p + p_col];
            float s = sb_to_float(s_up[r_sb + g]);
            float b = sb_to_float(b_up[r_sb + g]);
            u_acc = fma(s, dot16_q4_h4(wp, hx0, hx1, hx2, hx3), fma(b, x_sum, u_acc));
        }
    }

    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);

    if (simd_lane == 0u) {
        out[row] = half((g_acc / (1.0f + fast::exp(-g_acc))) * u_acc);
    }
}

kernel void qmv_mlx_q4_swiglu(
    const device half* x             [[buffer(0)]],
    const device uint* w_gate        [[buffer(1)]],
    const device half* s_gate        [[buffer(2)]],
    const device half* b_gate        [[buffer(3)]],
    const device uint* w_up          [[buffer(4)]],
    const device half* s_up          [[buffer(5)]],
    const device half* b_up          [[buffer(6)]],
    device half* out                 [[buffer(7)]],
    constant LinearQuantParams& p    [[buffer(8)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_impl<half>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_swiglu_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* w_gate        [[buffer(1)]],
    const device bfloat* s_gate      [[buffer(2)]],
    const device bfloat* b_gate      [[buffer(3)]],
    const device uint* w_up          [[buffer(4)]],
    const device bfloat* s_up        [[buffer(5)]],
    const device bfloat* b_up        [[buffer(6)]],
    device half* out                 [[buffer(7)]],
    constant LinearQuantParams& p    [[buffer(8)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_impl<bfloat>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// 8-bit MLX affine QMV fallback (F16 and F32 output).
template <typename OutType>
inline void qmv_mlx_q8_impl(
    const device half* x,
    const device uint* weight,
    const device ushort* scales,
    const device ushort* biases,
    const device float* lin_bias,
    device OutType* out,
    constant LinearQuantParams& p,
    uint2 tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint t = tgid.y;
    if (row >= p.out_features || t >= p.seq_len) return;

    uint words_per_row = p.in_features / 4u;
    uint groups_per_row = p.in_features / p.group_size;
    const device half* x_row = x + t * p.in_features;

    float acc = 0.0f;
    uint r_w = row * words_per_row;
    uint r_sb = row * groups_per_row;

    for (uint w_col = simd_lane; w_col < words_per_row; w_col += 32u) {
        uint xb = w_col * 4u;
        float4 xv = float4(*((const device half4*)(x_row + xb)));
        float x_sum = (xv.x + xv.y) + (xv.z + xv.w);
        uint g = xb / p.group_size;

        uint w = weight[r_w + w_col];
        float s = decode_f16_or_bf16(scales, r_sb + g, p.scale_is_bf16);
        float b = decode_f16_or_bf16(biases, r_sb + g, p.bias_is_bf16);

        float qd = float(w & 0xFFu) * xv.x;
        qd = fma(float((w >> 8u)  & 0xFFu), xv.y, qd);
        qd = fma(float((w >> 16u) & 0xFFu), xv.z, qd);
        qd = fma(float((w >> 24u) & 0xFFu), xv.w, qd);
        acc = fma(s, qd, fma(b, x_sum, acc));
    }

    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        out[t * p.out_features + row] = OutType(acc + (p.has_linear_bias ? lin_bias[row] : 0.0f));
    }
}

kernel void qmv_mlx_q8(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device ushort* scales      [[buffer(2)]],
    const device ushort* biases      [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device half* out                 [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q8_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q8_f32out(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device ushort* scales      [[buffer(2)]],
    const device ushort* biases      [[buffer(3)]],
    const device float* lin_bias     [[buffer(4)]],
    device float* out                [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q8_impl<float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

// ============================================================================
// 5. Metal 4 M5 GPU Neural Accelerator Quantized GEMM (qmm_mlx_q4)
//    BM=64, BN=64, BK=64 (1 FULL quantization group per K step = 2x fewer barriers,
//    1 scale+bias load per 64 weights, native half4 input loads, M5 Neural Accel!)
// ============================================================================

#if __METAL_VERSION__ >= 400

template <typename SBType, typename OutType>
inline void qmm_mlx_q4_m4_impl(
    const device half* x,
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device OutType* out,
    constant LinearQuantParams& p,
    threadgroup half* As,
    threadgroup half* Bs,
    uint2 tgid,
    uint tid
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;

    uint m_base = tgid.y * uint(BM);
    uint n_base = tgid.x * uint(BN);
    uint pairs_per_row = p.in_features / 16u;
    uint groups_per_row = p.in_features / p.group_size;
    const device uint2* w_pairs = (const device uint2*)weight;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(As, extents<int, BK, BM>());
    auto tB = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(Bs, extents<int, BK, BN>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k_base = 0u; k_base < p.in_features; k_base += uint(BK)) {
        // 1. Load As[64, 64] = 1024 half4s across 128 threads (8 half4s/thread, zero float->half conv!)
        for (uint v = tid; v < (uint(BM) * uint(BK)) / 4u; v += 128u) {
            uint lm = v / 16u;
            uint lk = (v % 16u) * 4u;
            uint gm = m_base + lm;
            uint gk = k_base + lk;
            half4 hv = (gm < p.seq_len && gk < p.in_features)
                ? *((const device half4*)(x + gm * p.in_features + gk))
                : half4(0.0h);
            *((threadgroup half4*)(As + lm * uint(BK) + lk)) = hv;
        }

        // 2. Dequantize Bs[64, 64] = 64 rows x 4 uint2s = 256 uint2s (2 uint2s/thread!)
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint ln = idx / 4u;    // 0..63
            uint lp = idx % 4u;    // 0..3 (each uint2 = 16 weights)
            uint gn = n_base + ln;
            uint gp = (k_base / 16u) + lp;
            uint lk_base = lp * 16u;
            threadgroup half4* dst4 = (threadgroup half4*)(Bs + ln * uint(BK) + lk_base);

            if (gn < p.out_features && gp < pairs_per_row) {
                uint2 wp = w_pairs[gn * pairs_per_row + gp];
                uint g = (k_base + lk_base) / p.group_size;
                half s = half(sb_to_float(scales[gn * groups_per_row + g]));
                half b = half(sb_to_float(biases[gn * groups_per_row + g]));

                ushort w0 = ushort(wp.x);
                ushort w1 = ushort(wp.x >> 16u);
                ushort w2 = ushort(wp.y);
                ushort w3 = ushort(wp.y >> 16u);
                dst4[0] = fma(half4(w0 & 0xFu, (w0 >> 4u) & 0xFu, (w0 >> 8u) & 0xFu, w0 >> 12u), s, b);
                dst4[1] = fma(half4(w1 & 0xFu, (w1 >> 4u) & 0xFu, (w1 >> 8u) & 0xFu, w1 >> 12u), s, b);
                dst4[2] = fma(half4(w2 & 0xFu, (w2 >> 4u) & 0xFu, (w2 >> 8u) & 0xFu, w2 >> 12u), s, b);
                dst4[3] = fma(half4(w3 & 0xFu, (w3 >> 4u) & 0xFu, (w3 >> 8u) & 0xFu, w3 >> 12u), s, b);
            } else {
                dst4[0] = half4(0.0h);
                dst4[1] = half4(0.0h);
                dst4[2] = half4(0.0h);
                dst4[3] = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = n_base + uint(idx[0]);
            uint gm = m_base + uint(idx[1]);
            if (gm < p.seq_len && gn < p.out_features) {
                float val = cT[i] + (p.has_linear_bias ? lin_bias[gn] : 0.0f);
                out[gm * p.out_features + gn] = OutType(val);
            }
        }
    }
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
    threadgroup half As[64 * 64];
    threadgroup half Bs[64 * 64];
    qmm_mlx_q4_m4_impl<half, half>(x, weight, scales, biases, lin_bias, out, p, As, Bs, tgid, tid);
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
    threadgroup half As[64 * 64];
    threadgroup half Bs[64 * 64];
    qmm_mlx_q4_m4_impl<bfloat, half>(x, weight, scales, biases, lin_bias, out, p, As, Bs, tgid, tid);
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
    threadgroup half As[64 * 64];
    threadgroup half Bs[64 * 64];
    qmm_mlx_q4_m4_impl<half, float>(x, weight, scales, biases, lin_bias, out, p, As, Bs, tgid, tid);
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
    threadgroup half As[64 * 64];
    threadgroup half Bs[64 * 64];
    qmm_mlx_q4_m4_impl<bfloat, float>(x, weight, scales, biases, lin_bias, out, p, As, Bs, tgid, tid);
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
struct LinearDenseParams {
    uint seq_len;
    uint out_features;
    uint in_features;
    uint dtype_tag; // 0 = F32, 1 = F16, 2 = BF16
    uint has_linear_bias;
};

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

    if (p.dtype_tag == 0u) {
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
/// Templated over head_dim D (64 or 128) so both Q*K^T and P*V execute in ONE single
/// mpp::tensor_ops::matmul2d call per KV block with zero slicing!
template <int D>
inline void flash_attn_prefill_m4_impl(
    const device half* q,
    const device half* k_cache,
    const device half* v_cache,
    device half* out,
    constant SdpaParams& p,
    threadgroup half* Qs,
    threadgroup half* KVs,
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

    // 1. Load Qs[32, D] once for the entire KV loop
    for (uint idx = tid; idx < uint(BQ * D); idx += 128u) {
        uint lr = idx / uint(D);
        uint ld = idx % uint(D);
        uint gt = q_base + lr;
        Qs[idx] = (gt < p.seq_len) ? q[(gt * p.n_heads + h) * uint(D) + ld] : half(0.0h);
    }
    if (tid < uint(BQ)) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
    }

    constexpr auto qk_desc = matmul2d_descriptor(
        BQ, BKV, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;

    constexpr auto pv_desc = matmul2d_descriptor(
        BQ, D, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    auto tQ = tensor<threadgroup half, extents<int, D, BQ>, tensor_inline>(Qs, extents<int, D, BQ>());
    auto tKV = tensor<threadgroup half, extents<int, D, BKV>, tensor_inline>(KVs, extents<int, D, BKV>());
    auto tP = tensor<threadgroup half, extents<int, BKV, BQ>, tensor_inline>(Ps, extents<int, BKV, BQ>());

    auto sT = qk_op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
    auto oT = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();

    #pragma unroll
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kv_base = 0u; kv_base < max_attend; kv_base += uint(BKV)) {
        // 2. Load K block [32, D] into KVs
        for (uint idx = tid; idx < uint(BKV * D); idx += 128u) {
            uint lr = idx / uint(D);
            uint ld = idx % uint(D);
            uint pos = kv_base + lr;
            KVs[idx] = (pos < max_attend) ? k_cache[kv_head_base + pos * uint(D) + ld] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Single-shot S = Q * K^T on M5 GPU Neural Accelerators!
        qk_op.run(tQ, tKV, sT);

        #pragma unroll
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto idx = sT.get_multidimensional_index(i);
                Ss[uint(idx[1]) * uint(BKV) + uint(idx[0])] = sT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Online causal softmax over 32 rows (4 simdgroups x 8 rows each; 32 lanes = 32 BKV cols)
        for (uint r = sg_id; r < uint(BQ); r += 4u) {
            uint q_pos = p.start_pos + q_base + r;
            uint k_pos = kv_base + lane;
            float s = (k_pos <= q_pos && k_pos < max_attend && (q_base + r) < p.seq_len)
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

        // 5. Load V block [32, D] into KVs
        for (uint idx = tid; idx < uint(BKV * D); idx += 128u) {
            uint lr = idx / uint(D);
            uint ld = idx % uint(D);
            uint pos = kv_base + lr;
            KVs[idx] = (pos < max_attend) ? v_cache[kv_head_base + pos * uint(D) + ld] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Rescale O in registers + single-shot O += P * V on M5 GPU Neural Accelerators!
        #pragma unroll
        for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
            if (oT.is_valid_element(i)) {
                auto idx = oT.get_multidimensional_index(i);
                oT[i] *= row_alpha[uint(idx[1])];
            }
        }
        pv_op.run(tP, tKV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7. Normalize O by 1 / row_l[m] and store directly to out (F16)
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
    threadgroup half Qs[32 * 64];
    threadgroup half KVs[32 * 64];
    threadgroup float Ss[32 * 32];
    threadgroup half Ps[32 * 32];
    threadgroup float row_m[32];
    threadgroup float row_l[32];
    threadgroup float row_alpha[32];
    flash_attn_prefill_m4_impl<64>(q, k_cache, v_cache, out, p, Qs, KVs, Ss, Ps, row_m, row_l, row_alpha, tgid, tid, lane, sg_id);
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
    threadgroup half Qs[32 * 128];
    threadgroup half KVs[32 * 128];
    threadgroup float Ss[32 * 32];
    threadgroup half Ps[32 * 32];
    threadgroup float row_m[32];
    threadgroup float row_l[32];
    threadgroup float row_alpha[32];
    flash_attn_prefill_m4_impl<128>(q, k_cache, v_cache, out, p, Qs, KVs, Ss, Ps, row_m, row_l, row_alpha, tgid, tid, lane, sg_id);
}
#endif

/// GQA-Grouped Multi-Threadgroup Split-KV FlashDecoding (Stage 1: seq_len == 1).
/// Grid: (n_kv_heads, num_splits, 1), TG: (gqa_ratio * 32, 1, 1).
/// Loads each K/V vector ONCE into threadgroup memory and shares it across all `gqa_ratio`
/// query heads (8x less KV memory bandwidth on Qwen2.5-3B, 7x less on 0.5B!).
kernel void sdpa_decode_gqa_splitkv(
    const device half* q             [[buffer(0)]],
    const device half* k_cache       [[buffer(1)]],
    const device half* v_cache       [[buffer(2)]],
    device float* partial_m          [[buffer(3)]],
    device float* partial_l          [[buffer(4)]],
    device float* partial_o          [[buffer(5)]],
    constant SdpaParams& p           [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint2 tg_size_v                  [[threads_per_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TILE_KV = 8u;
    uint tg_size = tg_size_v.x;
    uint kv_h = tgid.x;
    uint split = tgid.y;
    uint gqa = p.n_heads / p.n_kv_heads;
    if (kv_h >= p.n_kv_heads || split >= p.num_splits) return;

    uint h = kv_h * gqa + sg_id;
    uint attend_len = p.start_pos + 1u;
    uint chunk = (attend_len + p.num_splits - 1u) / p.num_splits;
    uint pos_start = split * chunk;
    uint pos_end = min(pos_start + chunk, attend_len);

    uint out_idx = h * p.num_splits + split;
    if (pos_start >= pos_end) {
        if (sg_id < gqa && lane == 0u) {
            partial_m[out_idx] = -INFINITY;
            partial_l[out_idx] = 0.0f;
        }
        return;
    }

    uint half_d = p.head_dim / 2u;
    uint n_pairs = (half_d + 31u) / 32u;
    float2 q_reg[4];
    float2 o_reg[4];

    if (sg_id < gqa) {
        const device half2* q2 = (const device half2*)(q + h * p.head_dim);
        for (uint i = 0u; i < n_pairs; i++) {
            uint d2 = lane + i * 32u;
            q_reg[i] = (d2 < half_d) ? float2(q2[d2]) : float2(0.0f);
            o_reg[i] = float2(0.0f);
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    uint kv_head_base = kv_h * p.max_seq_len * p.head_dim;
    const device half2* kc2 = (const device half2*)(k_cache + kv_head_base);
    const device half2* vc2 = (const device half2*)(v_cache + kv_head_base);

    // 4 KB shared tile for 8 K + 8 V vectors (shared by all `gqa` query heads!)
    threadgroup half2 tk[TILE_KV * 128];
    threadgroup half2 tv[TILE_KV * 128];

    for (uint base_pos = pos_start; base_pos < pos_end; base_pos += TILE_KV) {
        uint tile_n = min(TILE_KV, pos_end - base_pos);
        uint total_h2 = tile_n * half_d;

        // Cooperative coalesced load of K & V tile ONCE for all query heads in this GQA group
        for (uint idx = tid; idx < total_h2; idx += tg_size) {
            uint lp = idx / half_d;
            uint d2 = idx % half_d;
            uint kv_off = (base_pos + lp) * half_d + d2;
            tk[lp * half_d + d2] = kc2[kv_off];
            tv[lp * half_d + d2] = vc2[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id < gqa) {
            for (uint lp = 0u; lp < tile_n; lp++) {
                uint t_off = lp * half_d;
                float dot = 0.0f;
                for (uint i = 0u; i < n_pairs; i++) {
                    uint d2 = lane + i * 32u;
                    if (d2 < half_d) {
                        float2 kv = float2(tk[t_off + d2]);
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
                        float2 vv = float2(tv[t_off + d2]);
                        o_reg[i] = fma(o_reg[i], float2(alpha), float2(beta) * vv);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_id < gqa) {
        if (lane == 0u) {
            partial_m[out_idx] = m_i;
            partial_l[out_idx] = l_i;
        }
        device float2* po2 = (device float2*)(partial_o + out_idx * p.head_dim);
        for (uint i = 0u; i < n_pairs; i++) {
            uint d2 = lane + i * 32u;
            if (d2 < half_d) {
                po2[d2] = o_reg[i];
            }
        }
    }
}

/// Split-KV FlashDecoding (Stage 2: reduce `num_splits` partial states per head -> F16 out).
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
    for (uint s = 0u; s < p.num_splits; s++) {
        m_global = max(m_global, partial_m[base_s + s]);
    }

    float w_s[32];
    float l_total = 0.0f;
    for (uint s = 0u; s < p.num_splits; s++) {
        float l_val = partial_l[base_s + s];
        float ws = (l_val > 0.0f) ? fast::exp(partial_m[base_s + s] - m_global) : 0.0f;
        w_s[s] = ws;
        l_total = fma(l_val, ws, l_total);
    }
    float inv_l = 1.0f / l_total;

    uint half_d = p.head_dim / 2u;
    uint n_pairs = (half_d + 31u) / 32u;
    device half2* out2 = (device half2*)(out + h * p.head_dim);

    for (uint i = 0u; i < n_pairs; i++) {
        uint d2 = lane + i * 32u;
        if (d2 < half_d) {
            float2 acc = float2(0.0f);
            for (uint s = 0u; s < p.num_splits; s++) {
                if (w_s[s] > 0.0f) {
                    const device float2* po2 = (const device float2*)(partial_o + (base_s + s) * p.head_dim);
                    acc = fma(po2[d2], float2(w_s[s]), acc);
                }
            }
            out2[d2] = half2(acc * inv_l);
        }
    }
}

// ============================================================================
// 7. SwiGLU (Native F16): gate[i] = silu(gate[i]) * up[i]
// ============================================================================

kernel void swiglu_inplace(
    device half* gate                [[buffer(0)]],
    const device half* up            [[buffer(1)]],
    constant uint& count             [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid < count) {
        float g = float(gate[gid]);
        float silu = g / (1.0f + fast::exp(-g));
        gate[gid] = half(silu * float(up[gid]));
    }
}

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
            if (s_vals[tid + offset] > s_vals[tid]) {
                s_vals[tid] = s_vals[tid + offset];
                s_idxs[tid] = s_idxs[tid + offset];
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
            if (s_vals[tid + offset] > s_vals[tid]) {
                s_vals[tid] = s_vals[tid + offset];
                s_idxs[tid] = s_idxs[tid + offset];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_tokens[row] = s_idxs[0];
    }
}
