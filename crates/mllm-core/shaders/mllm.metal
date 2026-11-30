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
// 5. Metal 4 M5 GPU Neural Accelerator Software-Pipelined Quantized GEMM (qmm_mlx_q4)
//    BM=128, BN=64, BK=64, 8 simdgroups (256 threads):
//    - Direct device tensor<half> tA (ZERO As threadgroup copy, L1/L2 cached!)
//    - Double-buffered Bs[2][64*64] (16 KB total, ONLY 1 barrier per K=64!)
//    - 2x weight reuse (BM=128) & 1 uint2 (16 weights) dequantized per thread!
//    - Overlaps M5 Neural Accelerator op.run with next-tile dequantization!
// ============================================================================

#if __METAL_VERSION__ >= 400

template <typename SBType>
inline half sb_to_half(SBType v) {
    return half(v);
}

template <>
inline half sb_to_half<bfloat>(bfloat v) {
    return half(float(v));
}

template <typename SBType>
inline void dequant_q4_tile_64x64(
    const device uint2* w_pairs,
    const device SBType* scales,
    const device SBType* biases,
    threadgroup half* Bs_dst,
    uint n_base,
    uint k_base,
    uint out_features,
    uint pairs_per_row,
    uint groups_per_row,
    uint group_shift,
    uint tid
) {
    // 256 threads -> EXACTLY 1 uint2 (16 weights) per thread for 64 rows x 4 uint2s (BK=64)!
    uint ln = tid >> 2u;      // 0..63
    uint lp = tid & 3u;       // 0..3
    uint gn = n_base + ln;
    uint gp = (k_base >> 4u) + lp;
    uint lk_base = lp << 4u;
    threadgroup half4* dst4 = (threadgroup half4*)(Bs_dst + ln * 64u + lk_base);

    if (gn < out_features && gp < pairs_per_row) {
        uint2 wp = w_pairs[gn * pairs_per_row + gp];
        uint g = (k_base + lk_base) >> group_shift;
        half s = sb_to_half(scales[gn * groups_per_row + g]);
        half b = sb_to_half(biases[gn * groups_per_row + g]);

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

    uint pairs_per_row = p.in_features >> 4u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    const device uint2* w_pairs = (const device uint2*)weight;
    device half* xd = const_cast<device half*>(x);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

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

    // Prologue: dequantize first K=64 tile into Bs[0]
    dequant_q4_tile_64x64<SBType>(
        w_pairs, scales, biases, Bs, n_base, 0u,
        p.out_features, pairs_per_row, groups_per_row, group_shift, tid);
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
            dequant_q4_tile_64x64<SBType>(
                w_pairs, scales, biases, Bs + (buf ^ 1u) * uint(BN * BK), n_base, next_k,
                p.out_features, pairs_per_row, groups_per_row, group_shift, tid);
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

struct DequantChunkParams {
    uint n_offset;
    uint n_len;
};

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

template <typename OutType>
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
    constexpr int BN = 64;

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
    gemm_f16_m4_impl<half>(x, w, lin_bias, out, p, c, tgid);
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
    gemm_f16_m4_impl<float>(x, w, lin_bias, out, p, c, tgid);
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

struct GatedRmsNormParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    float eps;
};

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

struct MoeRouterParams {
    uint seq_len;
    uint num_experts;
    uint top_k;
    uint norm_topk_prob;
};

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

struct MoeLinearParams {
    uint seq_len;
    uint top_k;
    uint out_features;
    uint in_features;
    uint group_size;
};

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
    uint row = tgid.x * simds_per_tg + simd_id;
    uint slot = tgid.y;
    uint t = tgid.z;
    if (row >= p.out_features || slot >= p.top_k || t >= p.seq_len) return;

    uint e = topk_ids[t * p.top_k + slot];
    uint pairs_per_row = p.in_features >> 4u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;

    const device half* xr = x + t * p.in_features;
    const device uint2* wg = (const device uint2*)w_gate;
    const device uint2* wu = (const device uint2*)w_up;

    uint global_row = e * p.out_features + row;
    uint r_p = global_row * pairs_per_row;
    uint r_sb = global_row * groups_per_row;

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (uint p_col = simd_lane; p_col < pairs_per_row; p_col += 32u) {
        uint xb = p_col << 4u;
        half4 hx0 = *((const device half4*)(xr + xb));
        half4 hx1 = *((const device half4*)(xr + xb + 4u));
        half4 hx2 = *((const device half4*)(xr + xb + 8u));
        half4 hx3 = *((const device half4*)(xr + xb + 12u));
        float4 s4 = (float4(hx0) + float4(hx1)) + (float4(hx2) + float4(hx3));
        float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
        uint g = xb >> group_shift;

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
        out[(t * p.top_k + slot) * p.out_features + row] = half((g_acc / (1.0f + fast::exp(-g_acc))) * u_acc);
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

/// Stacked 3D MoE 4-bit Down Projection + Weighted Sum across all top_k experts in ONE dispatch!
/// Grid: (out_features.div_ceil(4), seq_len, 1), TG: (128, 1, 1).
template <typename SBType>
inline void moe_q4_down_weighted_impl(
    const device half* x_slots,
    const device uint* topk_ids,
    const device float* topk_weights,
    const device uint* w_down,
    const device SBType* s_down,
    const device SBType* b_down,
    device half* out,
    constant MoeLinearParams& p,
    uint2 tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row = tgid.x * simds_per_tg + simd_id;
    uint t = tgid.y;
    if (row >= p.out_features || t >= p.seq_len) return;

    uint pairs_per_row = p.in_features >> 4u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    const device uint2* wd = (const device uint2*)w_down;

    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        uint e = topk_ids[t * p.top_k + slot];
        float wt = topk_weights[t * p.top_k + slot];
        const device half* xr = x_slots + (t * p.top_k + slot) * p.in_features;

        uint global_row = e * p.out_features + row;
        uint r_p = global_row * pairs_per_row;
        uint r_sb = global_row * groups_per_row;

        float acc = 0.0f;
        for (uint p_col = simd_lane; p_col < pairs_per_row; p_col += 32u) {
            uint xb = p_col << 4u;
            half4 hx0 = *((const device half4*)(xr + xb));
            half4 hx1 = *((const device half4*)(xr + xb + 4u));
            half4 hx2 = *((const device half4*)(xr + xb + 8u));
            half4 hx3 = *((const device half4*)(xr + xb + 12u));
            float4 s4 = (float4(hx0) + float4(hx1)) + (float4(hx2) + float4(hx3));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = xb >> group_shift;
            uint2 wp = wd[r_p + p_col];
            float s = sb_to_float(s_down[r_sb + g]);
            float b = sb_to_float(b_down[r_sb + g]);
            acc = fma(s, dot16_q4_h4(wp, hx0, hx1, hx2, hx3), fma(b, x_sum, acc));
        }
        total = fma(wt, acc, total);
    }

    total = simd_sum(total);
    if (simd_lane == 0u) {
        out[t * p.out_features + row] = half(total);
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
    moe_q4_down_weighted_impl<half>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, out, p, tgid, simd_lane, simd_id, simds_per_tg);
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
    moe_q4_down_weighted_impl<bfloat>(x_slots, topk_ids, topk_weights, w_down, s_down, b_down, out, p, tgid, simd_lane, simd_id, simds_per_tg);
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

#if __METAL_VERSION__ >= 400
/// Metal 4 native half x bfloat -> float GEMM + bias for Vision Tower (zero-copy mmap BF16 weights!).
kernel void gemm_f16_bf16_m4(
    const device half* x             [[buffer(0)]],
    const device bfloat* w           [[buffer(1)]],
    const device float* lin_bias     [[buffer(2)]],
    device half* out                 [[buffer(3)]],
    constant LinearDenseParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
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
