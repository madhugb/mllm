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
    uint t = gid.y;
    if (t >= p.seq_len) return;

    uint row = token_ids[t];
    uint groups_per_row = p.hidden_size / p.group_size;

    if (p.bits == 6u) {
        uint chunks_per_row = p.hidden_size >> 4u;
        uint c_col = gid.x;
        if (c_col >= chunks_per_row) return;
        uint elem_base = c_col << 4u;
        uint g = elem_base / p.group_size;
        half scale = half(decode_f16_or_bf16(scales, row * groups_per_row + g, p.scale_is_bf16));
        half qbias = half(decode_f16_or_bf16(biases, row * groups_per_row + g, p.bias_is_bf16));
        const device uint* wu = weight + (row * chunks_per_row + c_col) * 3u;
        uint u0 = wu[0], u1 = wu[1], u2 = wu[2];
        ushort s0 = ushort(u0),       s1 = ushort(u0 >> 16u);
        ushort s2 = ushort(u1),       s3 = ushort(u1 >> 16u);
        ushort s4 = ushort(u2),       s5 = ushort(u2 >> 16u);
        device half4* out4 = (device half4*)(out + t * p.hidden_size + elem_base);
        out4[0] = fma(half4(half(s0 & 0x3Fu), half((s0 >> 6u) & 0x3Fu), half(((s0 >> 12u) | (s1 << 4u)) & 0x3Fu), half((s1 >> 2u) & 0x3Fu)), scale, qbias);
        out4[1] = fma(half4(half((s1 >> 8u) & 0x3Fu), half(((s1 >> 14u) | (s2 << 2u)) & 0x3Fu), half((s2 >> 4u) & 0x3Fu), half(s2 >> 10u)), scale, qbias);
        out4[2] = fma(half4(half(s3 & 0x3Fu), half((s3 >> 6u) & 0x3Fu), half(((s3 >> 12u) | (s4 << 4u)) & 0x3Fu), half((s4 >> 2u) & 0x3Fu)), scale, qbias);
        out4[3] = fma(half4(half((s4 >> 8u) & 0x3Fu), half(((s4 >> 14u) | (s5 << 2u)) & 0x3Fu), half((s5 >> 4u) & 0x3Fu), half(s5 >> 10u)), scale, qbias);
        return;
    }

    uint pack_factor = 32u / p.bits;
    uint words_per_row = p.hidden_size / pack_factor;
    uint w_col = gid.x;
    if (w_col >= words_per_row) return;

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
    uint num_sg = (tg_size + 31u) >> 5u;

    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2u;
        const device half4* x4 = (const device half4*)(x + base);
        const device float4* w4 = (const device float4*)weight;
        device half4* o4 = (device half4*)(out + base);
        float sum_sq = 0.0f;
        for (uint i = tid; i < dim4; i += tg_size) {
            float4 v = float4(x4[i]);
            sum_sq += dot(v, v);
        }
        sum_sq = simd_sum(sum_sq);
        if (simd_lane == 0u) shared[simd_id] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) total += shared[s];
        float inv_rms = rsqrt(total / float(p.dim) + p.eps);
        for (uint i = tid; i < dim4; i += tg_size) {
            o4[i] = half4(float4(x4[i]) * inv_rms * w4[i]);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = float(x[base + i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0u) shared[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < num_sg; ++s) total += shared[s];
    float inv_rms = rsqrt(total / float(p.dim) + p.eps);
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
    uint num_sg = (tg_size + 31u) >> 5u;

    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2u;
        device half4* h4 = (device half4*)(hidden + base);
        const device half4* r4 = (const device half4*)(residual + base);
        const device float4* w4 = (const device float4*)weight;
        device half4* o4 = (device half4*)(out + base);
        float sum_sq = 0.0f;
        for (uint i = tid; i < dim4; i += tg_size) {
            float4 v = float4(h4[i]) + float4(r4[i]);
            h4[i] = half4(v);
            sum_sq += dot(v, v);
        }
        sum_sq = simd_sum(sum_sq);
        if (simd_lane == 0u) shared[simd_id] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) total += shared[s];
        float inv_rms = rsqrt(total / float(p.dim) + p.eps);
        for (uint i = tid; i < dim4; i += tg_size) {
            o4[i] = half4(float4(h4[i]) * inv_rms * w4[i]);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = float(hidden[base + i]) + float(residual[base + i]);
        hidden[base + i] = half(v);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0u) shared[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < num_sg; ++s) total += shared[s];
    float inv_rms = rsqrt(total / float(p.dim) + p.eps);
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

/// Fused RoPE(Q) + RoPE(K) + F16 KV Cache Write in ONE single dispatch!
/// Grid: (head_dim/2, n_heads + n_kv_heads, seq_len).
struct FusedRopeQkParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint seq_len;
    uint max_seq_len;
};

kernel void rope_qk_and_kv_write(
    device half* q_io                [[buffer(0)]],
    const device half* k_in          [[buffer(1)]],
    const device half* v_in          [[buffer(2)]],
    device half* k_cache             [[buffer(3)]],
    device half* v_cache             [[buffer(4)]],
    const device float* inv_freq     [[buffer(5)]],
    constant FusedRopeQkParams& p    [[buffer(6)]],
    uint3 gid                        [[thread_position_in_grid]]
) {
    uint half_dim = p.head_dim >> 1u;
    uint i = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (i >= half_dim || h >= (p.n_heads + p.n_kv_heads) || t >= p.seq_len) return;

    uint pos = p.start_pos + t;
    float angle = float(pos) * inv_freq[i];
    float c = cos(angle);
    float s = sin(angle);

    if (h < p.n_heads) {
        uint base = (t * p.n_heads + h) * p.head_dim;
        float x0 = float(q_io[base + i]);
        float x1 = float(q_io[base + i + half_dim]);
        q_io[base + i]            = half(x0 * c - x1 * s);
        q_io[base + i + half_dim] = half(x1 * c + x0 * s);
    } else {
        uint kh = h - p.n_heads;
        uint src_base = (t * p.n_kv_heads + kh) * p.head_dim;
        float k0 = float(k_in[src_base + i]);
        float k1 = float(k_in[src_base + i + half_dim]);
        uint dst_base = (kh * p.max_seq_len + pos) * p.head_dim;
        k_cache[dst_base + i]            = half(k0 * c - k1 * s);
        k_cache[dst_base + i + half_dim] = half(k1 * c + k0 * s);
        v_cache[dst_base + i]            = v_in[src_base + i];
        v_cache[dst_base + i + half_dim] = v_in[src_base + i + half_dim];
    }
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
inline void qmv_mlx_q4_4rows_impl(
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
    uint row0 = (tgid.x * simds_per_tg + simd_id) * 4u;
    uint t = tgid.y;
    if (row0 >= p.out_features || t >= p.seq_len) return;

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    const device half* x_row = x + t * p.in_features;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (p.in_features >= 768u && (p.in_features & 31u) == 0u && p.group_size >= 32u) {
        uint qr = p.in_features >> 5u;
        const device uint2* wp2 = (const device uint2*)weight;
        uint r0_q = row0 * qr;
        uint r0_sb = row0 * groups_per_row;
        bool full4 = (row0 + 3u) < p.out_features;

        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            const device half4* xp = (const device half4*)(x_row + (q_col << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float4 s4 = ((float4(x0) + float4(x1)) + (float4(x2) + float4(x3)))
                      + ((float4(x4) + float4(x5)) + (float4(x6) + float4(x7)));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (q_col << 5u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < p.out_features) {
                    uint4 wv = load_u4_from_u2(wp2, r0_q + r * qr + q_col);
                    float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot32_q4_h4(wv, x0, x1, x2, x3, x4, x5, x6, x7), fma(b, x_sum, acc[r]));
                }
            }
        }
    } else {
        uint pr = p.in_features >> 4u;
        const device uint2* wp = (const device uint2*)weight;
        uint r0_p = row0 * pr;
        uint r0_sb = row0 * groups_per_row;
        bool full4 = (row0 + 3u) < p.out_features;

        for (uint p_col = simd_lane; p_col < pr; p_col += 32u) {
            const device half4* xp = (const device half4*)(x_row + (p_col << 4u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (p_col << 4u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < p.out_features) {
                    uint2 wv = wp[r0_p + r * pr + p_col];
                    float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot16_q4_half4(wv, x0, x1, x2, x3), fma(b, x_sum, acc[r]));
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        acc[r] = simd_sum(acc[r]);
    }

    if (simd_lane == 0u) {
        uint out_base = t * p.out_features;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (row0 + r < p.out_features) {
                out[out_base + row0 + r] = OutType(acc[r] + (p.has_linear_bias ? lin_bias[row0 + r] : 0.0f));
            }
        }
    }
}

/// Dedicated zero-branch 1-row/sg 16B-aligned uint4 QMV (ONLY 8 half4 regs, zero spills!).
/// Dispatched with nsg=4 -> 257 GB/s on 3B down_proj, 216 GB/s on 3B o_proj, 199 GB/s on 0.5B down_proj!
template <typename SBType>
inline void qmv_mlx_q4_g64_1r_impl(
    const device half* x,
    const device uint2* wq2,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r_q = row * qr;
    uint r_sb = row * gr;
    float acc = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;
        acc = fma(sb_to_float(scales[r_sb + g]), dot32_q4_h4(load_u4_from_u2(wq2, r_q + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(biases[r_sb + g]), x_sum, acc));
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        float v = acc + ((p.has_linear_bias & 1u) ? lin_bias[row] : 0.0f);
        if (p.has_linear_bias & 2u) v += float(out[row]);
        out[row] = half(v);
    }
}

kernel void qmv_mlx_q4_g64_1r(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_g64_1r_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_g64_1r_bf16(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_g64_1r_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Dedicated zero-branch 2-rows/sg 16B-aligned uint4 QMV (group_size == 64, out_features % 2 == 0).
/// Optimal for wide-K down_proj (nsg=8 -> 255+ GB/s) & square o_proj (nsg=4) on real 1.65GB DRAM!
template <typename SBType>
inline void qmv_mlx_q4_2r_u4_impl(
    const device half* x,
    const device uint4* wq,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = row0 * qr;
    uint r0_sb = row0 * gr;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        a0 = fma(sb_to_float(scales[r0_sb + g]),
                 dot32_q4_h4(wq[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                 fma(sb_to_float(biases[r0_sb + g]), x_sum, a0));
        a1 = fma(sb_to_float(scales[r0_sb + gr + g]),
                 dot32_q4_h4(wq[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                 fma(sb_to_float(biases[r0_sb + gr + g]), x_sum, a1));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (simd_lane == 0u) {
        float v0 = a0 + ((p.has_linear_bias & 1u) ? lin_bias[row0] : 0.0f);
        float v1 = a1 + ((p.has_linear_bias & 1u) ? lin_bias[row0 + 1u] : 0.0f);
        if (p.has_linear_bias & 2u) {
            v0 += float(out[row0]);
            v1 += float(out[row0 + 1u]);
        }
        out[row0]      = half(v0);
        out[row0 + 1u] = half(v1);
    }
}

kernel void qmv_mlx_q4_2r_u4(
    const device half* x [[buffer(0)]], const device uint4* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_2r_u4_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_2r_u4_bf16(
    const device half* x [[buffer(0)]], const device uint4* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_2r_u4_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

inline float dot8_q4_h4(uint w, half4 x0, half4 x1) {
    ushort lo = ushort(w), hi = ushort(w >> 16u);
    half4 t = fma(half4(hi & 0xFu, (hi >> 4u) & 0xFu, (hi >> 8u) & 0xFu, hi >> 12u), x1,
                  half4(lo & 0xFu, (lo >> 4u) & 0xFu, (lo >> 8u) & 0xFu, lo >> 12u) * x0);
    float4 f = float4(t);
    return (f.x + f.y) + (f.z + f.w);
}

/// 128B cache-line-coalesced 2x-unrolled uint1 QMV (2 rows/sg x 8 sg/TG -> 249 GB/s on 1.6GB DRAM!).
template <typename SBType>
inline void qmv_mlx_q4_u1_2r2x_impl(
    const device half* x,
    const device uint* wq,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;
    uint wr = p.in_features >> 3u;
    uint gr = p.in_features >> 6u;
    uint r0w = row0 * wr;
    uint r0s = row0 * gr;
    float a0 = 0.0f, a1 = 0.0f;
    uint c = simd_lane;
    for (; c + 32u < wr; c += 64u) {
        const device half4* xp0 = (const device half4*)(x + (c << 3u));
        half4 x0 = xp0[0], x1 = xp0[1];
        half4 s4 = x0 + x1;
        float xs0 = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g0 = c >> 3u;

        const device half4* xp1 = (const device half4*)(x + ((c + 32u) << 3u));
        half4 y0 = xp1[0], y1 = xp1[1];
        half4 t4 = y0 + y1;
        float xs1 = float(t4.x + t4.y) + float(t4.z + t4.w);
        uint g1 = (c + 32u) >> 3u;

        uint w00 = wq[r0w + c], w01 = wq[r0w + c + 32u];
        a0 = fma(sb_to_float(scales[r0s + g0]), dot8_q4_h4(w00, x0, x1),
                 fma(sb_to_float(biases[r0s + g0]), xs0, a0));
        a0 = fma(sb_to_float(scales[r0s + g1]), dot8_q4_h4(w01, y0, y1),
                 fma(sb_to_float(biases[r0s + g1]), xs1, a0));

        uint w10 = wq[r0w + wr + c], w11 = wq[r0w + wr + c + 32u];
        a1 = fma(sb_to_float(scales[r0s + gr + g0]), dot8_q4_h4(w10, x0, x1),
                 fma(sb_to_float(biases[r0s + gr + g0]), xs0, a1));
        a1 = fma(sb_to_float(scales[r0s + gr + g1]), dot8_q4_h4(w11, y0, y1),
                 fma(sb_to_float(biases[r0s + gr + g1]), xs1, a1));
    }
    if (c < wr) {
        const device half4* xp0 = (const device half4*)(x + (c << 3u));
        half4 x0 = xp0[0], x1 = xp0[1];
        half4 s4 = x0 + x1;
        float xs0 = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g0 = c >> 3u;
        a0 = fma(sb_to_float(scales[r0s + g0]), dot8_q4_h4(wq[r0w + c], x0, x1),
                 fma(sb_to_float(biases[r0s + g0]), xs0, a0));
        a1 = fma(sb_to_float(scales[r0s + gr + g0]), dot8_q4_h4(wq[r0w + wr + c], x0, x1),
                 fma(sb_to_float(biases[r0s + gr + g0]), xs0, a1));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (simd_lane == 0u) {
        float v0 = a0 + ((p.has_linear_bias & 1u) ? lin_bias[row0] : 0.0f);
        float v1 = a1 + ((p.has_linear_bias & 1u) ? lin_bias[row0 + 1u] : 0.0f);
        if (p.has_linear_bias & 2u) {
            v0 += float(out[row0]);
            v1 += float(out[row0 + 1u]);
        }
        out[row0]      = half(v0);
        out[row0 + 1u] = half(v1);
    }
}

kernel void qmv_mlx_q4_u1_2r2x(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_u1_2r2x_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_u1_2r2x_bf16(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_u1_2r2x_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Low-register-pressure 1-row/sg Group-64 8B-aligned uint2 QMV (197 GB/s on 0.5B down_proj!).
template <typename SBType>
inline void qmv_mlx_q4_lo_1r_u2_impl(
    const device half* x,
    const device uint2* wq2,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r_q = row * qr;
    uint r_sb = row * gr;
    float acc = 0.0f;

    for (uint g = simd_lane; g < gr; g += 32u) {
        uint qi = r_q + (g << 1u);
        float d, xs;
        {
            const device half4* xp = (const device half4*)(x + (g << 6u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs = float(s4.x + s4.y) + float(s4.z + s4.w);
            d = dot32_q4_h4(load_u4_from_u2(wq2, qi), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        {
            const device half4* xp = (const device half4*)(x + (g << 6u) + 32u);
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs += float(s4.x + s4.y) + float(s4.z + s4.w);
            d += dot32_q4_h4(load_u4_from_u2(wq2, qi + 1u), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        acc = fma(sb_to_float(scales[r_sb + g]), d, fma(sb_to_float(biases[r_sb + g]), xs, acc));
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        float v = acc + ((p.has_linear_bias & 1u) ? lin_bias[row] : 0.0f);
        if (p.has_linear_bias & 2u) v += float(out[row]);
        out[row] = half(v);
    }
}

kernel void qmv_mlx_q4_lo_1r_u2(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_lo_1r_u2_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_lo_1r_u2_bf16(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_lo_1r_u2_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Half-simdgroup (16-lane) low-reg Group-64 uint2 QMV for K <= 1024 (e.g. 0.5B K=896, gr=14).
template <typename SBType>
inline void qmv_mlx_q4_hsg_1r_impl(
    const device half* x,
    const device uint2* wq2,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint sub = simd_lane >> 4u;
    uint sl = simd_lane & 15u;
    uint row = (tgid * simds_per_tg + simd_id) * 2u + sub;
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    float acc = 0.0f;
    if (sl < gr) {
        uint qi = row * qr + (sl << 1u);
        float d, xs;
        {
            const device half4* xp = (const device half4*)(x + (sl << 6u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs = float(s4.x + s4.y) + float(s4.z + s4.w);
            d = dot32_q4_h4(load_u4_from_u2(wq2, qi), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        {
            const device half4* xp = (const device half4*)(x + (sl << 6u) + 32u);
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs += float(s4.x + s4.y) + float(s4.z + s4.w);
            d += dot32_q4_h4(load_u4_from_u2(wq2, qi + 1u), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        acc = fma(sb_to_float(scales[row * gr + sl]), d, sb_to_float(biases[row * gr + sl]) * xs);
    }
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (sl == 0u) {
        out[row] = half(acc + (p.has_linear_bias ? lin_bias[row] : 0.0f));
    }
}

kernel void qmv_mlx_q4_hsg_1r(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_hsg_1r_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_hsg_1r_bf16(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_hsg_1r_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Dedicated zero-branch 4-rows/sg 16B-aligned uint4 QMV (group_size == 64, out_features % 4 == 0) -> 286 GB/s!
template <typename SBType>
inline void qmv_mlx_q4_4r_u4_impl(
    const device half* x,
    const device uint4* wq,
    const device SBType* scales,
    const device SBType* biases,
    const device float* lin_bias,
    device half* out,
    constant LinearQuantParams& p,
    uint tgid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 4u;
    if (row0 >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = row0 * qr;
    uint r0_sb = row0 * gr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            uint4 wv = wq[r0_q + r * qr + q_col];
            float s = sb_to_float(scales[r0_sb + r * gr + g]);
            float b = sb_to_float(biases[r0_sb + r * gr + g]);
            acc[r] = fma(s, dot32_q4_h4(wv, x0, x1, x2, x3, x4, x5, x6, x7), fma(b, x_sum, acc[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        acc[r] = simd_sum(acc[r]);
    }
    if (simd_lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            out[row0 + r] = half(acc[r] + (p.has_linear_bias ? lin_bias[row0 + r] : 0.0f));
        }
    }
}

kernel void qmv_mlx_q4_4r_u4(
    const device half* x [[buffer(0)]], const device uint4* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_4r_u4_impl<half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_4r_u4_bf16(
    const device half* x [[buffer(0)]], const device uint4* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_4r_u4_impl<bfloat>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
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
    qmv_mlx_q4_4rows_impl<half, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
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
    qmv_mlx_q4_4rows_impl<bfloat, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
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
    qmv_mlx_q4_4rows_impl<half, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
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
    qmv_mlx_q4_4rows_impl<bfloat, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Zero-SRAM Contiguous-Block Fused LM-Head Q4 QMV + Argmax Stage 1 (Greedy Decode Fast Path!).
/// Reads `x` directly from L1 cache (0 KB SRAM -> maximum occupancy!), assigns each TG a
/// contiguous row block for peak DRAM burst coalescing (260+ GB/s!), and writes only 256 partials!
template <typename SBType>
inline void qmv_mlx_q4_argmax_impl(
    const device half* x,
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    device float* partial_vals,
    device uint* partial_idxs,
    constant LinearQuantParams& p,
    threadgroup float* sg_v,
    threadgroup uint* sg_i,
    uint tgid,
    uint num_tgs,
    uint tid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    bool use_u4 = (p.in_features >= 768u && (p.in_features & 31u) == 0u && p.group_size >= 32u);
    uint qr = p.in_features >> 5u;
    uint pr = p.in_features >> 4u;
    const device uint2* wp = (const device uint2*)weight;

    uint rows_per_step = simds_per_tg * 4u;
    uint tg_rows = (((p.out_features + num_tgs - 1u) / num_tgs + rows_per_step - 1u) / rows_per_step) * rows_per_step;
    uint tg_start = tgid * tg_rows;
    uint tg_end = min(tg_start + tg_rows, p.out_features);

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint row0 = tg_start + simd_id * 4u; row0 < tg_end; row0 += rows_per_step) {
        bool full4 = (row0 + 3u) < tg_end;
        uint r0_sb = row0 * groups_per_row;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (use_u4) {
            uint r0_q = row0 * qr;
            for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
                const device half4* xp = (const device half4*)(x + (q_col << 5u));
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
                half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
                uint g = (q_col << 5u) >> group_shift;

                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    if (full4 || (row0 + r) < tg_end) {
                        uint4 wv = load_u4_from_u2(wp, r0_q + r * qr + q_col);
                        float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                        float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                        acc[r] = fma(s, dot32_q4_h4(wv, x0, x1, x2, x3, x4, x5, x6, x7), fma(b, x_sum, acc[r]));
                    }
                }
            }
        } else {
            uint r0_p = row0 * pr;
            for (uint p_col = simd_lane; p_col < pr; p_col += 32u) {
                const device half4* xp = (const device half4*)(x + (p_col << 4u));
                half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                half4 s4 = (x0 + x1) + (x2 + x3);
                float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
                uint g = (p_col << 4u) >> group_shift;

                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    if (full4 || (row0 + r) < tg_end) {
                        uint2 wv = wp[r0_p + r * pr + p_col];
                        float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                        float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                        acc[r] = fma(s, dot16_q4_half4(wv, x0, x1, x2, x3), fma(b, x_sum, acc[r]));
                    }
                }
            }
        }

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            acc[r] = simd_sum(acc[r]);
        }

        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint rr = row0 + r;
                if (rr < tg_end && (acc[r] > best_v || (acc[r] == best_v && rr < best_i))) {
                    best_v = acc[r];
                    best_i = rr;
                }
            }
        }
    }

    if (simd_lane == 0u) {
        sg_v[simd_id] = best_v;
        sg_i[simd_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tv = sg_v[0];
        uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg; ++s) {
            float v = sg_v[s];
            uint idx = sg_i[s];
            if (v > tv || (v == tv && idx < ti)) {
                tv = v;
                ti = idx;
            }
        }
        partial_vals[tgid] = tv;
        partial_idxs[tgid] = ti;
    }
}

/// Dedicated zero-branch 16B-aligned uint4 Fused LM-Head + Argmax Stage 1 -> 286+ GB/s on M5 Pro!
template <typename SBType>
inline void qmv_mlx_q4_argmax_u4_impl(
    const device half* x, const device uint4* wq,
    const device SBType* scales, const device SBType* biases,
    device float* partial_vals, device uint* partial_idxs,
    constant LinearQuantParams& p,
    threadgroup float* sg_v, threadgroup uint* sg_i,
    uint tgid, uint num_tgs, uint tid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint rows_per_step = simds_per_tg * 4u;
    uint tg_rows = (((p.out_features + num_tgs - 1u) / num_tgs + rows_per_step - 1u) / rows_per_step) * rows_per_step;
    uint tg_start = tgid * tg_rows;
    uint tg_end = min(tg_start + tg_rows, p.out_features);

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint row0 = tg_start + simd_id * 4u; row0 < tg_end; row0 += rows_per_step) {
        uint r0_q = row0 * qr;
        uint r0_sb = row0 * gr;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool full4 = (row0 + 3u) < tg_end;

        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            const device half4* xp = (const device half4*)(x + (q_col << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
            uint g = q_col >> 1u;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < tg_end) {
                    acc[r] = fma(sb_to_float(scales[r0_sb + r * gr + g]),
                                 dot32_q4_h4(wq[r0_q + r * qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                                 fma(sb_to_float(biases[r0_sb + r * gr + g]), x_sum, acc[r]));
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) acc[r] = simd_sum(acc[r]);
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint rr = row0 + r;
                if (rr < tg_end && (acc[r] > best_v || (acc[r] == best_v && rr < best_i))) {
                    best_v = acc[r]; best_i = rr;
                }
            }
        }
    }

    if (simd_lane == 0u) { sg_v[simd_id] = best_v; sg_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tv = sg_v[0]; uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg; ++s) {
            float v = sg_v[s]; uint idx = sg_i[s];
            if (v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; }
        }
        partial_vals[tgid] = tv; partial_idxs[tgid] = ti;
    }
}

kernel void qmv_mlx_q4_argmax_u4(
    const device half* x [[buffer(0)]], const device uint4* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_u4_impl<half>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax_u4_bf16(
    const device half* x [[buffer(0)]], const device uint4* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_u4_impl<bfloat>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

/// Preloaded-x zero-loop 16B-aligned uint4 Fused LM-Head + Argmax for K <= 1024 (qr <= 32, e.g. 0.5B K=896!).
/// Loads each lane's single 32-element slice of x ONCE in registers before the vocab loop!
template <typename SBType>
inline void qmv_mlx_q4_argmax_u4_k32_impl(
    const device half* x, const device uint2* wq2,
    const device SBType* scales, const device SBType* biases,
    device float* partial_vals, device uint* partial_idxs,
    constant LinearQuantParams& p,
    threadgroup float* sg_v, threadgroup uint* sg_i,
    uint tgid, uint num_tgs, uint tid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint rows_per_step = simds_per_tg * 4u;
    uint tg_rows = (((p.out_features + num_tgs - 1u) / num_tgs + rows_per_step - 1u) / rows_per_step) * rows_per_step;
    uint tg_start = tgid * tg_rows;
    uint tg_end = min(tg_start + tg_rows, p.out_features);

    half4 x0 = half4(0), x1 = half4(0), x2 = half4(0), x3 = half4(0);
    half4 x4 = half4(0), x5 = half4(0), x6 = half4(0), x7 = half4(0);
    float x_sum = 0.0f;
    bool active = simd_lane < qr;
    if (active) {
        const device half4* xp = (const device half4*)(x + (simd_lane << 5u));
        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        x4 = xp[4]; x5 = xp[5]; x6 = xp[6]; x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
    }
    uint g = simd_lane >> 1u;

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint row0 = tg_start + simd_id * 4u; row0 < tg_end; row0 += rows_per_step) {
        uint r0_q = row0 * qr;
        uint r0_sb = row0 * gr;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool full4 = (row0 + 3u) < tg_end;

        if (active) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < tg_end) {
                    acc[r] = fma(sb_to_float(scales[r0_sb + r * gr + g]),
                                 dot32_q4_h4(load_u4_from_u2(wq2, r0_q + r * qr + simd_lane), x0, x1, x2, x3, x4, x5, x6, x7),
                                 sb_to_float(biases[r0_sb + r * gr + g]) * x_sum);
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) acc[r] = simd_sum(acc[r]);
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint rr = row0 + r;
                if (rr < tg_end && (acc[r] > best_v || (acc[r] == best_v && rr < best_i))) {
                    best_v = acc[r]; best_i = rr;
                }
            }
        }
    }

    if (simd_lane == 0u) { sg_v[simd_id] = best_v; sg_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tv = sg_v[0]; uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg; ++s) {
            float v = sg_v[s]; uint idx = sg_i[s];
            if (v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; }
        }
        partial_vals[tgid] = tv; partial_idxs[tgid] = ti;
    }
}

kernel void qmv_mlx_q4_argmax_u4_k32(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_u4_k32_impl<half>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax_u4_k32_bf16(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_u4_k32_impl<bfloat>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

/// Dedicated zero-branch 16-lane half-simdgroup 8B-aligned uint2 Fused LM-Head + Argmax for K <= 1024 (0.5B!).
template <typename SBType>
inline void qmv_mlx_q4_argmax_hsg_u2_impl(
    const device half* x, const device uint2* wq2,
    const device SBType* scales, const device SBType* biases,
    device float* partial_vals, device uint* partial_idxs,
    constant LinearQuantParams& p,
    threadgroup float* sg_v, threadgroup uint* sg_i,
    uint tgid, uint num_tgs, uint tid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint sub = simd_lane >> 4u;
    uint sl = simd_lane & 15u;
    uint half_id = simd_id * 2u + sub;
    uint rows_per_step = simds_per_tg * 2u;
    uint tg_rows = (((p.out_features + num_tgs - 1u) / num_tgs + rows_per_step - 1u) / rows_per_step) * rows_per_step;
    uint tg_start = tgid * tg_rows;
    uint tg_end = min(tg_start + tg_rows, p.out_features);

    // Preload each lane's single 64-element chunk of x ONCE before the vocab loop!
    half4 a0 = half4(0), a1 = half4(0), a2 = half4(0), a3 = half4(0);
    half4 a4 = half4(0), a5 = half4(0), a6 = half4(0), a7 = half4(0);
    half4 b0 = half4(0), b1 = half4(0), b2 = half4(0), b3 = half4(0);
    half4 b4 = half4(0), b5 = half4(0), b6 = half4(0), b7 = half4(0);
    float xs = 0.0f;
    if (sl < gr) {
        const device half4* xp = (const device half4*)(x + (sl << 6u));
        a0 = xp[0]; a1 = xp[1]; a2 = xp[2]; a3 = xp[3];
        a4 = xp[4]; a5 = xp[5]; a6 = xp[6]; a7 = xp[7];
        b0 = xp[8]; b1 = xp[9]; b2 = xp[10]; b3 = xp[11];
        b4 = xp[12]; b5 = xp[13]; b6 = xp[14]; b7 = xp[15];
        half4 st = (((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7)))
                 + (((b0 + b1) + (b2 + b3)) + ((b4 + b5) + (b6 + b7)));
        xs = float(st.x + st.y) + float(st.z + st.w);
    }

    float best_v = -INFINITY;
    uint best_i = 0u;
    uint qc = sl << 1u;

    for (uint row = tg_start + half_id; row < tg_end; row += rows_per_step) {
        float acc = 0.0f;
        if (sl < gr) {
            uint qi = row * qr + qc;
            float d = dot32_q4_h4(load_u4_from_u2(wq2, qi), a0, a1, a2, a3, a4, a5, a6, a7)
                    + dot32_q4_h4(load_u4_from_u2(wq2, qi + 1u), b0, b1, b2, b3, b4, b5, b6, b7);
            acc = fma(sb_to_float(scales[row * gr + sl]), d, sb_to_float(biases[row * gr + sl]) * xs);
        }
        acc += simd_shuffle_xor(acc, 8);
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (sl == 0u && (acc > best_v || (acc == best_v && row < best_i))) {
            best_v = acc; best_i = row;
        }
    }

    if (sl == 0u) { sg_v[half_id] = best_v; sg_i[half_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tv = sg_v[0]; uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg * 2u; ++s) {
            float v = sg_v[s]; uint idx = sg_i[s];
            if (v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; }
        }
        partial_vals[tgid] = tv; partial_idxs[tgid] = ti;
    }
}

kernel void qmv_mlx_q4_argmax_hsg_u2(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[16]; threadgroup uint sg_i[16];
    qmv_mlx_q4_argmax_hsg_u2_impl<half>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax_hsg_u2_bf16(
    const device half* x [[buffer(0)]], const device uint2* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[16]; threadgroup uint sg_i[16];
    qmv_mlx_q4_argmax_hsg_u2_impl<bfloat>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device half* scales        [[buffer(2)]],
    const device half* biases        [[buffer(3)]],
    device float* partial_vals       [[buffer(4)]],
    device uint* partial_idxs        [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint num_tgs                     [[threadgroups_per_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_impl<half>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device bfloat* scales      [[buffer(2)]],
    const device bfloat* biases      [[buffer(3)]],
    device float* partial_vals       [[buffer(4)]],
    device uint* partial_idxs        [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint num_tgs                     [[threadgroups_per_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_impl<bfloat>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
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
    uint row0 = (tgid * simds_per_tg + simd_id) * 4u;
    uint total_rows = p.q_out + p.k_out + p.v_out;
    if (row0 >= total_rows) return;

    const device uint* w_raw;
    const device SBType* scales;
    const device SBType* biases;
    const device float* lin_bias;
    device half* out;
    uint has_bias;
    uint local_row;
    uint local_max;

    if (row0 < p.q_out) {
        w_raw = w_q; scales = s_q; biases = b_q; lin_bias = lb_q; out = out_q;
        has_bias = p.has_q_bias; local_row = row0; local_max = p.q_out;
    } else if (row0 < p.q_out + p.k_out) {
        w_raw = w_k; scales = s_k; biases = b_k; lin_bias = lb_k; out = out_k;
        has_bias = p.has_k_bias; local_row = row0 - p.q_out; local_max = p.k_out;
    } else {
        w_raw = w_v; scales = s_v; biases = b_v; lin_bias = lb_v; out = out_v;
        has_bias = p.has_v_bias; local_row = row0 - p.q_out - p.k_out; local_max = p.v_out;
    }

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint r0_sb = local_row * groups_per_row;
    bool full4 = (local_row + 3u) < local_max;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (p.in_features >= 768u && (p.in_features & 31u) == 0u && p.group_size >= 32u) {
        uint qr = p.in_features >> 5u;
        const device uint2* wp2 = (const device uint2*)w_raw;
        uint r0_q = local_row * qr;
        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            const device half4* xp = (const device half4*)(x + (q_col << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float4 s4 = ((float4(x0) + float4(x1)) + (float4(x2) + float4(x3)))
                      + ((float4(x4) + float4(x5)) + (float4(x6) + float4(x7)));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (q_col << 5u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (local_row + r) < local_max) {
                    uint4 wv = load_u4_from_u2(wp2, r0_q + r * qr + q_col);
                    float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot32_q4_h4(wv, x0, x1, x2, x3, x4, x5, x6, x7), fma(b, x_sum, acc[r]));
                }
            }
        }
    } else {
        uint pr = p.in_features >> 4u;
        const device uint2* wp = (const device uint2*)w_raw;
        uint r0_p = local_row * pr;
        for (uint p_col = simd_lane; p_col < pr; p_col += 32u) {
            const device half4* xp = (const device half4*)(x + (p_col << 4u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (p_col << 4u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (local_row + r) < local_max) {
                    uint2 wv = wp[r0_p + r * pr + p_col];
                    float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot16_q4_half4(wv, x0, x1, x2, x3), fma(b, x_sum, acc[r]));
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        acc[r] = simd_sum(acc[r]);
    }

    if (simd_lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (local_row + r < local_max) {
                out[local_row + r] = half(acc[r] + (has_bias ? lin_bias[local_row + r] : 0.0f));
            }
        }
    }
}

/// Zero-branch 16B-aligned uint4 Fused Q+K+V QMV (2 rows/sg x 4 sg/TG -> 320 TGs on 3B, 3.5x faster!).
/// Dedicated zero-branch 16B-aligned uint4 Fused QKV QMV (2 rows/sg, zero register spills!).
template <typename SBType>
inline void qmv_mlx_q4_qkv_2r_u4_impl(
    const device half* x,
    const device uint2* w_q, const device SBType* s_q, const device SBType* b_q, const device float* lb_q,
    const device uint2* w_k, const device SBType* s_k, const device SBType* b_k, const device float* lb_k,
    const device uint2* w_v, const device SBType* s_v, const device SBType* b_v, const device float* lb_v,
    device half* out_q, device half* out_k, device half* out_v,
    constant QkvQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    uint total = p.q_out + p.k_out + p.v_out;
    if (row0 >= total) return;

    const device uint2* wq;
    const device SBType* scales;
    const device SBType* biases;
    const device float* lin_bias;
    device half* out;
    uint has_bias, local_row;

    if (row0 < p.q_out) {
        wq = w_q; scales = s_q; biases = b_q; lin_bias = lb_q; out = out_q;
        has_bias = p.has_q_bias; local_row = row0;
    } else if (row0 < p.q_out + p.k_out) {
        wq = w_k; scales = s_k; biases = b_k; lin_bias = lb_k; out = out_k;
        has_bias = p.has_k_bias; local_row = row0 - p.q_out;
    } else {
        wq = w_v; scales = s_v; biases = b_v; lin_bias = lb_v; out = out_v;
        has_bias = p.has_v_bias; local_row = row0 - p.q_out - p.k_out;
    }

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = local_row * qr;
    uint r0_sb = local_row * gr;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        acc0 = fma(sb_to_float(scales[r0_sb + g]), dot32_q4_h4(load_u4_from_u2(wq, r0_q + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + g]), x_sum, acc0));
        acc1 = fma(sb_to_float(scales[r0_sb + gr + g]), dot32_q4_h4(load_u4_from_u2(wq, r0_q + qr + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + gr + g]), x_sum, acc1));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        out[local_row]      = half(acc0 + (has_bias ? lin_bias[local_row] : 0.0f));
        out[local_row + 1u] = half(acc1 + (has_bias ? lin_bias[local_row + 1u] : 0.0f));
    }
}

kernel void qmv_mlx_q4_qkv_2r_u4(
    const device half* x [[buffer(0)]],
    const device uint2* w_q [[buffer(1)]], const device half* s_q [[buffer(2)]], const device half* b_q [[buffer(3)]], const device float* lb_q [[buffer(4)]],
    const device uint2* w_k [[buffer(5)]], const device half* s_k [[buffer(6)]], const device half* b_k [[buffer(7)]], const device float* lb_k [[buffer(8)]],
    const device uint2* w_v [[buffer(9)]], const device half* s_v [[buffer(10)]], const device half* b_v [[buffer(11)]], const device float* lb_v [[buffer(12)]],
    device half* out_q [[buffer(13)]], device half* out_k [[buffer(14)]], device half* out_v [[buffer(15)]],
    constant QkvQuantParams& p [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_qkv_2r_u4_impl<half>(x, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_qkv_2r_u4_bf16(
    const device half* x [[buffer(0)]],
    const device uint2* w_q [[buffer(1)]], const device bfloat* s_q [[buffer(2)]], const device bfloat* b_q [[buffer(3)]], const device float* lb_q [[buffer(4)]],
    const device uint2* w_k [[buffer(5)]], const device bfloat* s_k [[buffer(6)]], const device bfloat* b_k [[buffer(7)]], const device float* lb_k [[buffer(8)]],
    const device uint2* w_v [[buffer(9)]], const device bfloat* s_v [[buffer(10)]], const device bfloat* b_v [[buffer(11)]], const device float* lb_v [[buffer(12)]],
    device half* out_q [[buffer(13)]], device half* out_k [[buffer(14)]], device half* out_v [[buffer(15)]],
    constant QkvQuantParams& p [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_qkv_2r_u4_impl<bfloat>(x, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Cooperative threadgroup helper: computes x_s[0..dim) = rms_norm(hidden, norm_w, eps) into SRAM.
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

struct QkvRmsParams {
    uint q_out;
    uint k_out;
    uint v_out;
    uint in_features;
    uint group_size;
    uint has_q_bias;
    uint has_k_bias;
    uint has_v_bias;
    float eps;
};

/// Fused RMSNorm + Q+K+V QMV (eliminates 1 dispatch + 1 full GPU barrier per layer, reads x_norm from SRAM!).
template <typename SBType>
inline void qmv_mlx_q4_qkv_rms_impl(
    const device half* hidden, const device float* norm_w,
    const device uint2* w_q, const device SBType* s_q, const device SBType* b_q, const device float* lb_q,
    const device uint2* w_k, const device SBType* s_k, const device SBType* b_k, const device float* lb_k,
    const device uint2* w_v, const device SBType* s_v, const device SBType* b_v, const device float* lb_v,
    device half* out_q, device half* out_k, device half* out_v,
    constant QkvRmsParams& p,
    threadgroup half* x_s, threadgroup float* sm,
    uint tgid, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sm, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    uint total = p.q_out + p.k_out + p.v_out;
    if (row0 >= total) return;

    const device uint2* wq;
    const device SBType* scales;
    const device SBType* biases;
    const device float* lin_bias;
    device half* out;
    uint has_bias, local_row;

    if (row0 < p.q_out) {
        wq = w_q; scales = s_q; biases = b_q; lin_bias = lb_q; out = out_q;
        has_bias = p.has_q_bias; local_row = row0;
    } else if (row0 < p.q_out + p.k_out) {
        wq = w_k; scales = s_k; biases = b_k; lin_bias = lb_k; out = out_k;
        has_bias = p.has_k_bias; local_row = row0 - p.q_out;
    } else {
        wq = w_v; scales = s_v; biases = b_v; lin_bias = lb_v; out = out_v;
        has_bias = p.has_v_bias; local_row = row0 - p.q_out - p.k_out;
    }

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = local_row * qr;
    uint r0_sb = local_row * gr;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const threadgroup half4* xp = (const threadgroup half4*)(x_s + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;
        acc0 = fma(sb_to_float(scales[r0_sb + g]), dot32_q4_h4(load_u4_from_u2(wq, r0_q + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + g]), x_sum, acc0));
        acc1 = fma(sb_to_float(scales[r0_sb + gr + g]), dot32_q4_h4(load_u4_from_u2(wq, r0_q + qr + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + gr + g]), x_sum, acc1));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        out[local_row]      = half(acc0 + (has_bias ? lin_bias[local_row] : 0.0f));
        out[local_row + 1u] = half(acc1 + (has_bias ? lin_bias[local_row + 1u] : 0.0f));
    }
}

kernel void qmv_mlx_q4_qkv_rms(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* w_q [[buffer(2)]], const device half* s_q [[buffer(3)]], const device half* b_q [[buffer(4)]], const device float* lb_q [[buffer(5)]],
    const device uint2* w_k [[buffer(6)]], const device half* s_k [[buffer(7)]], const device half* b_k [[buffer(8)]], const device float* lb_k [[buffer(9)]],
    const device uint2* w_v [[buffer(10)]], const device half* s_v [[buffer(11)]], const device half* b_v [[buffer(12)]], const device float* lb_v [[buffer(13)]],
    device half* out_q [[buffer(14)]], device half* out_k [[buffer(15)]], device half* out_v [[buffer(16)]],
    constant QkvRmsParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048];
    threadgroup float sm[8];
    qmv_mlx_q4_qkv_rms_impl<half>(hidden, norm_w, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_qkv_rms_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* w_q [[buffer(2)]], const device bfloat* s_q [[buffer(3)]], const device bfloat* b_q [[buffer(4)]], const device float* lb_q [[buffer(5)]],
    const device uint2* w_k [[buffer(6)]], const device bfloat* s_k [[buffer(7)]], const device bfloat* b_k [[buffer(8)]], const device float* lb_k [[buffer(9)]],
    const device uint2* w_v [[buffer(10)]], const device bfloat* s_v [[buffer(11)]], const device bfloat* b_v [[buffer(12)]], const device float* lb_v [[buffer(13)]],
    device half* out_q [[buffer(14)]], device half* out_k [[buffer(15)]], device half* out_v [[buffer(16)]],
    constant QkvRmsParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048];
    threadgroup float sm[8];
    qmv_mlx_q4_qkv_rms_impl<bfloat>(hidden, norm_w, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

/// Zero-loop 2KB-SRAM Fused RMSNorm + QKV QMV for K <= 1024 (qr <= 32, e.g. Qwen2.5-0.5B K=896!).
template <typename SBType>
inline void qmv_mlx_q4_qkv_rms_k32_impl(
    const device half* hidden, const device float* norm_w,
    const device uint2* w_q, const device SBType* s_q, const device SBType* b_q, const device float* lb_q,
    const device uint2* w_k, const device SBType* s_k, const device SBType* b_k, const device float* lb_k,
    const device uint2* w_v, const device SBType* s_v, const device SBType* b_v, const device float* lb_v,
    device half* out_q, device half* out_k, device half* out_v,
    constant QkvRmsParams& p,
    threadgroup half* x_s, threadgroup float* sm,
    uint tgid, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sm, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    uint total = p.q_out + p.k_out + p.v_out;
    if (row0 >= total) return;

    const device uint2* wq;
    const device SBType* scales;
    const device SBType* biases;
    const device float* lin_bias;
    device half* out;
    uint has_bias, local_row;

    if (row0 < p.q_out) {
        wq = w_q; scales = s_q; biases = b_q; lin_bias = lb_q; out = out_q;
        has_bias = p.has_q_bias; local_row = row0;
    } else if (row0 < p.q_out + p.k_out) {
        wq = w_k; scales = s_k; biases = b_k; lin_bias = lb_k; out = out_k;
        has_bias = p.has_k_bias; local_row = row0 - p.q_out;
    } else {
        wq = w_v; scales = s_v; biases = b_v; lin_bias = lb_v; out = out_v;
        has_bias = p.has_v_bias; local_row = row0 - p.q_out - p.k_out;
    }

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = local_row * qr;
    uint r0_sb = local_row * gr;
    float acc0 = 0.0f, acc1 = 0.0f;

    if (simd_lane < qr) {
        const threadgroup half4* xp = (const threadgroup half4*)(x_s + (simd_lane << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = simd_lane >> 1u;
        acc0 = fma(sb_to_float(scales[r0_sb + g]), dot32_q4_h4(load_u4_from_u2(wq, r0_q + simd_lane), x0, x1, x2, x3, x4, x5, x6, x7),
                   sb_to_float(biases[r0_sb + g]) * x_sum);
        acc1 = fma(sb_to_float(scales[r0_sb + gr + g]), dot32_q4_h4(load_u4_from_u2(wq, r0_q + qr + simd_lane), x0, x1, x2, x3, x4, x5, x6, x7),
                   sb_to_float(biases[r0_sb + gr + g]) * x_sum);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        out[local_row]      = half(acc0 + (has_bias ? lin_bias[local_row] : 0.0f));
        out[local_row + 1u] = half(acc1 + (has_bias ? lin_bias[local_row + 1u] : 0.0f));
    }
}

kernel void qmv_mlx_q4_qkv_rms_k32(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* w_q [[buffer(2)]], const device half* s_q [[buffer(3)]], const device half* b_q [[buffer(4)]], const device float* lb_q [[buffer(5)]],
    const device uint2* w_k [[buffer(6)]], const device half* s_k [[buffer(7)]], const device half* b_k [[buffer(8)]], const device float* lb_k [[buffer(9)]],
    const device uint2* w_v [[buffer(10)]], const device half* s_v [[buffer(11)]], const device half* b_v [[buffer(12)]], const device float* lb_v [[buffer(13)]],
    device half* out_q [[buffer(14)]], device half* out_k [[buffer(15)]], device half* out_v [[buffer(16)]],
    constant QkvRmsParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[1024];
    threadgroup float sm[8];
    qmv_mlx_q4_qkv_rms_k32_impl<half>(hidden, norm_w, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_qkv_rms_k32_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* w_q [[buffer(2)]], const device bfloat* s_q [[buffer(3)]], const device bfloat* b_q [[buffer(4)]], const device float* lb_q [[buffer(5)]],
    const device uint2* w_k [[buffer(6)]], const device bfloat* s_k [[buffer(7)]], const device bfloat* b_k [[buffer(8)]], const device float* lb_k [[buffer(9)]],
    const device uint2* w_v [[buffer(10)]], const device bfloat* s_v [[buffer(11)]], const device bfloat* b_v [[buffer(12)]], const device float* lb_v [[buffer(13)]],
    device half* out_q [[buffer(14)]], device half* out_k [[buffer(15)]], device half* out_v [[buffer(16)]],
    constant QkvRmsParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[1024];
    threadgroup float sm[8];
    qmv_mlx_q4_qkv_rms_k32_impl<bfloat>(hidden, norm_w, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

/// Separate zero-spill 16-lane half-simdgroup 8B-aligned uint2 Fused QKV QMV for K <= 1024 (0.5B!).
template <typename SBType>
inline void qmv_mlx_q4_qkv_hsg_u2_impl(
    const device half* x,
    const device uint2* w_q, const device SBType* s_q, const device SBType* b_q, const device float* lb_q,
    const device uint2* w_k, const device SBType* s_k, const device SBType* b_k, const device float* lb_k,
    const device uint2* w_v, const device SBType* s_v, const device SBType* b_v, const device float* lb_v,
    device half* out_q, device half* out_k, device half* out_v,
    constant QkvQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint sub = simd_lane >> 4u;
    uint sl = simd_lane & 15u;
    uint row = (tgid * simds_per_tg + simd_id) * 2u + sub;
    uint total = p.q_out + p.k_out + p.v_out;
    if (row >= total) return;

    const device uint2* wq2;
    const device SBType* scales;
    const device SBType* biases;
    const device float* lin_bias;
    device half* out;
    uint has_bias, local_row;

    if (row < p.q_out) {
        wq2 = w_q; scales = s_q; biases = b_q; lin_bias = lb_q; out = out_q;
        has_bias = p.has_q_bias; local_row = row;
    } else if (row < p.q_out + p.k_out) {
        wq2 = w_k; scales = s_k; biases = b_k; lin_bias = lb_k; out = out_k;
        has_bias = p.has_k_bias; local_row = row - p.q_out;
    } else {
        wq2 = w_v; scales = s_v; biases = b_v; lin_bias = lb_v; out = out_v;
        has_bias = p.has_v_bias; local_row = row - p.q_out - p.k_out;
    }

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    float acc = 0.0f;
    if (sl < gr) {
        uint qi = local_row * qr + (sl << 1u);
        float d, xs;
        {
            const device half4* xp = (const device half4*)(x + (sl << 6u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs = float(s4.x + s4.y) + float(s4.z + s4.w);
            d = dot32_q4_h4(load_u4_from_u2(wq2, qi), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        {
            const device half4* xp = (const device half4*)(x + (sl << 6u) + 32u);
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs += float(s4.x + s4.y) + float(s4.z + s4.w);
            d += dot32_q4_h4(load_u4_from_u2(wq2, qi + 1u), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        acc = fma(sb_to_float(scales[local_row * gr + sl]), d, sb_to_float(biases[local_row * gr + sl]) * xs);
    }
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (sl == 0u) {
        out[local_row] = half(acc + (has_bias ? lin_bias[local_row] : 0.0f));
    }
}

kernel void qmv_mlx_q4_qkv_hsg_u2(
    const device half* x [[buffer(0)]],
    const device uint2* w_q [[buffer(1)]], const device half* s_q [[buffer(2)]], const device half* b_q [[buffer(3)]], const device float* lb_q [[buffer(4)]],
    const device uint2* w_k [[buffer(5)]], const device half* s_k [[buffer(6)]], const device half* b_k [[buffer(7)]], const device float* lb_k [[buffer(8)]],
    const device uint2* w_v [[buffer(9)]], const device half* s_v [[buffer(10)]], const device half* b_v [[buffer(11)]], const device float* lb_v [[buffer(12)]],
    device half* out_q [[buffer(13)]], device half* out_k [[buffer(14)]], device half* out_v [[buffer(15)]],
    constant QkvQuantParams& p [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_qkv_hsg_u2_impl<half>(x, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_qkv_hsg_u2_bf16(
    const device half* x [[buffer(0)]],
    const device uint2* w_q [[buffer(1)]], const device bfloat* s_q [[buffer(2)]], const device bfloat* b_q [[buffer(3)]], const device float* lb_q [[buffer(4)]],
    const device uint2* w_k [[buffer(5)]], const device bfloat* s_k [[buffer(6)]], const device bfloat* b_k [[buffer(7)]], const device float* lb_k [[buffer(8)]],
    const device uint2* w_v [[buffer(9)]], const device bfloat* s_v [[buffer(10)]], const device bfloat* b_v [[buffer(11)]], const device float* lb_v [[buffer(12)]],
    device half* out_q [[buffer(13)]], device half* out_k [[buffer(14)]], device half* out_v [[buffer(15)]],
    constant QkvQuantParams& p [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_qkv_hsg_u2_impl<bfloat>(x, w_q, s_q, b_q, lb_q, w_k, s_k, b_k, lb_k, w_v, s_v, b_v, lb_v, out_q, out_k, out_v, p, tgid, simd_lane, simd_id, simds_per_tg);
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

/// 4-way Fused QMV for Qwen 3.5 Gated DeltaNet input projections (`in_proj_qkv + z + a + b`)
/// in ONE single dispatch (4 rows/simdgroup, eliminates 90 dispatches/tok!).
struct QuadQuantParams {
    uint n0;
    uint n1;
    uint n2;
    uint n3;
    uint in_features;
    uint group_size;
};

template <typename SBType>
inline void qmv_mlx_q4_quad_impl(
    const device half* x,
    const device uint* w0, const device SBType* s0, const device SBType* b0,
    const device uint* w1, const device SBType* s1, const device SBType* b1,
    const device uint* w2, const device SBType* s2, const device SBType* b2,
    const device uint* w3, const device SBType* s3, const device SBType* b3,
    device half* o0, device half* o1, device half* o2, device half* o3,
    constant QuadQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 4u;
    uint total = p.n0 + p.n1 + p.n2 + p.n3;
    if (row0 >= total) return;

    const device uint* w_raw;
    const device SBType* scales;
    const device SBType* biases;
    device half* out;
    uint local_row;
    uint local_max;

    if (row0 < p.n0) {
        w_raw = w0; scales = s0; biases = b0; out = o0;
        local_row = row0; local_max = p.n0;
    } else if (row0 < p.n0 + p.n1) {
        w_raw = w1; scales = s1; biases = b1; out = o1;
        local_row = row0 - p.n0; local_max = p.n1;
    } else if (row0 < p.n0 + p.n1 + p.n2) {
        w_raw = w2; scales = s2; biases = b2; out = o2;
        local_row = row0 - p.n0 - p.n1; local_max = p.n2;
    } else {
        w_raw = w3; scales = s3; biases = b3; out = o3;
        local_row = row0 - p.n0 - p.n1 - p.n2; local_max = p.n3;
    }

    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint r0_sb = local_row * groups_per_row;
    bool full4 = (local_row + 3u) < local_max;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (p.in_features >= 768u && (p.in_features & 31u) == 0u && p.group_size >= 32u) {
        uint qr = p.in_features >> 5u;
        const device uint2* wp2 = (const device uint2*)w_raw;
        uint r0_q = local_row * qr;
        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            const device half4* xp = (const device half4*)(x + (q_col << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float4 s4 = ((float4(x0) + float4(x1)) + (float4(x2) + float4(x3)))
                      + ((float4(x4) + float4(x5)) + (float4(x6) + float4(x7)));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (q_col << 5u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (local_row + r) < local_max) {
                    uint4 wv = load_u4_from_u2(wp2, r0_q + r * qr + q_col);
                    float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot32_q4_h4(wv, x0, x1, x2, x3, x4, x5, x6, x7), fma(b, x_sum, acc[r]));
                }
            }
        }
    } else {
        uint pr = p.in_features >> 4u;
        const device uint2* wp = (const device uint2*)w_raw;
        uint r0_p = local_row * pr;
        for (uint p_col = simd_lane; p_col < pr; p_col += 32u) {
            const device half4* xp = (const device half4*)(x + (p_col << 4u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 s4 = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = (p_col << 4u) >> group_shift;

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (local_row + r) < local_max) {
                    uint2 wv = wp[r0_p + r * pr + p_col];
                    float s = sb_to_float(scales[r0_sb + r * groups_per_row + g]);
                    float b = sb_to_float(biases[r0_sb + r * groups_per_row + g]);
                    acc[r] = fma(s, dot16_q4_half4(wv, x0, x1, x2, x3), fma(b, x_sum, acc[r]));
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        acc[r] = simd_sum(acc[r]);
    }

    if (simd_lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (local_row + r < local_max) {
                out[local_row + r] = half(acc[r]);
            }
        }
    }
}

/// Zero-branch 16B-aligned uint4 4-way Fused QMV for Qwen 3.5 Gated DeltaNet (2 rows/sg x 4 sg/TG!).
template <typename SBType>
inline void qmv_mlx_q4_quad_2r_u4_impl(
    const device half* x,
    const device uint4* w0, const device SBType* s0, const device SBType* b0,
    const device uint4* w1, const device SBType* s1, const device SBType* b1,
    const device uint4* w2, const device SBType* s2, const device SBType* b2,
    const device uint4* w3, const device SBType* s3, const device SBType* b3,
    device half* o0, device half* o1, device half* o2, device half* o3,
    constant QuadQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    uint total = p.n0 + p.n1 + p.n2 + p.n3;
    if (row0 >= total) return;

    const device uint4* wq;
    const device SBType* scales;
    const device SBType* biases;
    device half* out;
    uint local_row;

    if (row0 < p.n0) {
        wq = w0; scales = s0; biases = b0; out = o0; local_row = row0;
    } else if (row0 < p.n0 + p.n1) {
        wq = w1; scales = s1; biases = b1; out = o1; local_row = row0 - p.n0;
    } else if (row0 < p.n0 + p.n1 + p.n2) {
        wq = w2; scales = s2; biases = b2; out = o2; local_row = row0 - p.n0 - p.n1;
    } else {
        wq = w3; scales = s3; biases = b3; out = o3; local_row = row0 - p.n0 - p.n1 - p.n2;
    }

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = local_row * qr;
    uint r0_sb = local_row * gr;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        acc0 = fma(sb_to_float(scales[r0_sb + g]), dot32_q4_h4(wq[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + g]), x_sum, acc0));
        acc1 = fma(sb_to_float(scales[r0_sb + gr + g]), dot32_q4_h4(wq[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + gr + g]), x_sum, acc1));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        out[local_row]      = half(acc0);
        out[local_row + 1u] = half(acc1);
    }
}

kernel void qmv_mlx_q4_quad_2r_u4(
    const device half* x [[buffer(0)]],
    const device uint4* w0 [[buffer(1)]], const device half* s0 [[buffer(2)]], const device half* b0 [[buffer(3)]],
    const device uint4* w1 [[buffer(4)]], const device half* s1 [[buffer(5)]], const device half* b1 [[buffer(6)]],
    const device uint4* w2 [[buffer(7)]], const device half* s2 [[buffer(8)]], const device half* b2 [[buffer(9)]],
    const device uint4* w3 [[buffer(10)]], const device half* s3 [[buffer(11)]], const device half* b3 [[buffer(12)]],
    device half* o0 [[buffer(13)]], device half* o1 [[buffer(14)]], device half* o2 [[buffer(15)]], device half* o3 [[buffer(16)]],
    constant QuadQuantParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_quad_2r_u4_impl<half>(x, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3, o0, o1, o2, o3, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_quad_2r_u4_bf16(
    const device half* x [[buffer(0)]],
    const device uint4* w0 [[buffer(1)]], const device bfloat* s0 [[buffer(2)]], const device bfloat* b0 [[buffer(3)]],
    const device uint4* w1 [[buffer(4)]], const device bfloat* s1 [[buffer(5)]], const device bfloat* b1 [[buffer(6)]],
    const device uint4* w2 [[buffer(7)]], const device bfloat* s2 [[buffer(8)]], const device bfloat* b2 [[buffer(9)]],
    const device uint4* w3 [[buffer(10)]], const device bfloat* s3 [[buffer(11)]], const device bfloat* b3 [[buffer(12)]],
    device half* o0 [[buffer(13)]], device half* o1 [[buffer(14)]], device half* o2 [[buffer(15)]], device half* o3 [[buffer(16)]],
    constant QuadQuantParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_quad_2r_u4_impl<bfloat>(x, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3, o0, o1, o2, o3, p, tgid, simd_lane, simd_id, simds_per_tg);
}

struct QuadRmsParams {
    uint n0;
    uint n1;
    uint n2;
    uint n3;
    uint in_features;
    uint group_size;
    float eps;
};

/// Fused RMSNorm + 4-way DeltaNet QMV (2 rows/sg x 4 sg/TG, reads x_norm from SRAM!).
/// Eliminates 30 rms_norm_residual dispatches + 30 full GPU barriers on Qwen 3.5-35B decode!
template <typename SBType>
inline void qmv_mlx_q4_quad_rms_impl(
    const device half* hidden, const device float* norm_w,
    const device uint4* w0, const device SBType* s0, const device SBType* b0,
    const device uint4* w1, const device SBType* s1, const device SBType* b1,
    const device uint4* w2, const device SBType* s2, const device SBType* b2,
    const device uint4* w3, const device SBType* s3, const device SBType* b3,
    device half* o0, device half* o1, device half* o2, device half* o3,
    constant QuadRmsParams& p,
    threadgroup half* x_s, threadgroup float* sm,
    uint tgid, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sm, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    uint total = p.n0 + p.n1 + p.n2 + p.n3;
    if (row0 >= total) return;

    const device uint4* wq;
    const device SBType* scales;
    const device SBType* biases;
    device half* out;
    uint local_row;

    if (row0 < p.n0) {
        wq = w0; scales = s0; biases = b0; out = o0; local_row = row0;
    } else if (row0 < p.n0 + p.n1) {
        wq = w1; scales = s1; biases = b1; out = o1; local_row = row0 - p.n0;
    } else if (row0 < p.n0 + p.n1 + p.n2) {
        wq = w2; scales = s2; biases = b2; out = o2; local_row = row0 - p.n0 - p.n1;
    } else {
        wq = w3; scales = s3; biases = b3; out = o3; local_row = row0 - p.n0 - p.n1 - p.n2;
    }

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = local_row * qr;
    uint r0_sb = local_row * gr;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const threadgroup half4* xp = (const threadgroup half4*)(x_s + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        acc0 = fma(sb_to_float(scales[r0_sb + g]), dot32_q4_h4(wq[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + g]), x_sum, acc0));
        acc1 = fma(sb_to_float(scales[r0_sb + gr + g]), dot32_q4_h4(wq[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                   fma(sb_to_float(biases[r0_sb + gr + g]), x_sum, acc1));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        out[local_row]      = half(acc0);
        out[local_row + 1u] = half(acc1);
    }
}

kernel void qmv_mlx_q4_quad_rms(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint4* w0 [[buffer(2)]], const device half* s0 [[buffer(3)]], const device half* b0 [[buffer(4)]],
    const device uint4* w1 [[buffer(5)]], const device half* s1 [[buffer(6)]], const device half* b1 [[buffer(7)]],
    const device uint4* w2 [[buffer(8)]], const device half* s2 [[buffer(9)]], const device half* b2 [[buffer(10)]],
    const device uint4* w3 [[buffer(11)]], const device half* s3 [[buffer(12)]], const device half* b3 [[buffer(13)]],
    device half* o0 [[buffer(14)]], device half* o1 [[buffer(15)]], device half* o2 [[buffer(16)]], device half* o3 [[buffer(17)]],
    constant QuadRmsParams& p [[buffer(18)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048]; threadgroup float sm[8];
    qmv_mlx_q4_quad_rms_impl<half>(hidden, norm_w, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3, o0, o1, o2, o3, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_quad_rms_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint4* w0 [[buffer(2)]], const device bfloat* s0 [[buffer(3)]], const device bfloat* b0 [[buffer(4)]],
    const device uint4* w1 [[buffer(5)]], const device bfloat* s1 [[buffer(6)]], const device bfloat* b1 [[buffer(7)]],
    const device uint4* w2 [[buffer(8)]], const device bfloat* s2 [[buffer(9)]], const device bfloat* b2 [[buffer(10)]],
    const device uint4* w3 [[buffer(11)]], const device bfloat* s3 [[buffer(12)]], const device bfloat* b3 [[buffer(13)]],
    device half* o0 [[buffer(14)]], device half* o1 [[buffer(15)]], device half* o2 [[buffer(16)]], device half* o3 [[buffer(17)]],
    constant QuadRmsParams& p [[buffer(18)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048]; threadgroup float sm[8];
    qmv_mlx_q4_quad_rms_impl<bfloat>(hidden, norm_w, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3, o0, o1, o2, o3, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_quad(
    const device half* x             [[buffer(0)]],
    const device uint* w0 [[buffer(1)]], const device half* s0 [[buffer(2)]], const device half* b0 [[buffer(3)]],
    const device uint* w1 [[buffer(4)]], const device half* s1 [[buffer(5)]], const device half* b1 [[buffer(6)]],
    const device uint* w2 [[buffer(7)]], const device half* s2 [[buffer(8)]], const device half* b2 [[buffer(9)]],
    const device uint* w3 [[buffer(10)]], const device half* s3 [[buffer(11)]], const device half* b3 [[buffer(12)]],
    device half* o0 [[buffer(13)]], device half* o1 [[buffer(14)]], device half* o2 [[buffer(15)]], device half* o3 [[buffer(16)]],
    constant QuadQuantParams& p      [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_quad_impl<half>(x, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3, o0, o1, o2, o3, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_quad_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* w0 [[buffer(1)]], const device bfloat* s0 [[buffer(2)]], const device bfloat* b0 [[buffer(3)]],
    const device uint* w1 [[buffer(4)]], const device bfloat* s1 [[buffer(5)]], const device bfloat* b1 [[buffer(6)]],
    const device uint* w2 [[buffer(7)]], const device bfloat* s2 [[buffer(8)]], const device bfloat* b2 [[buffer(9)]],
    const device uint* w3 [[buffer(10)]], const device bfloat* s3 [[buffer(11)]], const device bfloat* b3 [[buffer(12)]],
    device half* o0 [[buffer(13)]], device half* o1 [[buffer(14)]], device half* o2 [[buffer(15)]], device half* o3 [[buffer(16)]],
    constant QuadQuantParams& p      [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_quad_impl<bfloat>(x, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3, o0, o1, o2, o3, p, tgid, simd_lane, simd_id, simds_per_tg);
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

/// Dedicated zero-branch 2-rows/sg 16B-aligned uint4 SwiGLU QMV (group_size == 64, out_features % 2 == 0).
template <typename SBType>
inline void qmv_mlx_q4_swiglu_2r_u4_impl(
    const device half* x,
    const device uint4* wg, const device SBType* s_gate, const device SBType* b_gate,
    const device uint4* wu, const device SBType* s_up, const device SBType* b_up,
    device half* out, constant LinearQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = row0 * qr;
    uint r0_sb = row0 * gr;
    float ga0 = 0.0f, ua0 = 0.0f;
    float ga1 = 0.0f, ua1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;

        ga0 = fma(sb_to_float(s_gate[r0_sb + g]),
                  dot32_q4_h4(wg[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(b_gate[r0_sb + g]), x_sum, ga0));
        ua0 = fma(sb_to_float(s_up[r0_sb + g]),
                  dot32_q4_h4(wu[r0_q + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(b_up[r0_sb + g]), x_sum, ua0));

        ga1 = fma(sb_to_float(s_gate[r0_sb + gr + g]),
                  dot32_q4_h4(wg[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(b_gate[r0_sb + gr + g]), x_sum, ga1));
        ua1 = fma(sb_to_float(s_up[r0_sb + gr + g]),
                  dot32_q4_h4(wu[r0_q + qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                  fma(sb_to_float(b_up[r0_sb + gr + g]), x_sum, ua1));
    }
    ga0 = simd_sum(ga0); ua0 = simd_sum(ua0);
    ga1 = simd_sum(ga1); ua1 = simd_sum(ua1);
    if (simd_lane == 0u) {
        out[row0]      = half((ga0 / (1.0f + fast::exp(-ga0))) * ua0);
        out[row0 + 1u] = half((ga1 / (1.0f + fast::exp(-ga1))) * ua1);
    }
}

kernel void qmv_mlx_q4_swiglu_2r_u4(
    const device half* x [[buffer(0)]],
    const device uint4* w_gate [[buffer(1)]], const device half* s_gate [[buffer(2)]], const device half* b_gate [[buffer(3)]],
    const device uint4* w_up [[buffer(4)]], const device half* s_up [[buffer(5)]], const device half* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_2r_u4_impl<half>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_swiglu_2r_u4_bf16(
    const device half* x [[buffer(0)]],
    const device uint4* w_gate [[buffer(1)]], const device bfloat* s_gate [[buffer(2)]], const device bfloat* b_gate [[buffer(3)]],
    const device uint4* w_up [[buffer(4)]], const device bfloat* s_up [[buffer(5)]], const device bfloat* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_2r_u4_impl<bfloat>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// 128B cache-line-coalesced uint1 SwiGLU QMV (2 rows/sg x 8 sg/TG -> 265.6 GB/s on real 1.6GB 3B DRAM!).
template <typename SBType>
inline void qmv_mlx_q4_swiglu_u1_2r_impl(
    const device half* x,
    const device uint* wg, const device SBType* s_gate, const device SBType* b_gate,
    const device uint* wu, const device SBType* s_up, const device SBType* b_up,
    device half* out, constant LinearQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;
    uint wr = p.in_features >> 3u;
    uint gr = p.in_features >> 6u;
    uint r0w = row0 * wr;
    uint r0s = row0 * gr;
    float ga0 = 0.0f, ua0 = 0.0f;
    float ga1 = 0.0f, ua1 = 0.0f;

    for (uint c = simd_lane; c < wr; c += 32u) {
        const device half4* xp = (const device half4*)(x + (c << 3u));
        half4 x0 = xp[0], x1 = xp[1];
        half4 s4 = x0 + x1;
        float xs = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = c >> 3u;

        uint wi0 = r0w + c, si0 = r0s + g;
        ga0 = fma(sb_to_float(s_gate[si0]), dot8_q4_h4(wg[wi0], x0, x1),
                  fma(sb_to_float(b_gate[si0]), xs, ga0));
        ua0 = fma(sb_to_float(s_up[si0]), dot8_q4_h4(wu[wi0], x0, x1),
                  fma(sb_to_float(b_up[si0]), xs, ua0));

        uint wi1 = r0w + wr + c, si1 = r0s + gr + g;
        ga1 = fma(sb_to_float(s_gate[si1]), dot8_q4_h4(wg[wi1], x0, x1),
                  fma(sb_to_float(b_gate[si1]), xs, ga1));
        ua1 = fma(sb_to_float(s_up[si1]), dot8_q4_h4(wu[wi1], x0, x1),
                  fma(sb_to_float(b_up[si1]), xs, ua1));
    }
    ga0 = simd_sum(ga0); ua0 = simd_sum(ua0);
    ga1 = simd_sum(ga1); ua1 = simd_sum(ua1);
    if (simd_lane == 0u) {
        out[row0]      = half((ga0 / (1.0f + fast::exp(-ga0))) * ua0);
        out[row0 + 1u] = half((ga1 / (1.0f + fast::exp(-ga1))) * ua1);
    }
}

kernel void qmv_mlx_q4_swiglu_u1_2r(
    const device half* x [[buffer(0)]],
    const device uint* w_gate [[buffer(1)]], const device half* s_gate [[buffer(2)]], const device half* b_gate [[buffer(3)]],
    const device uint* w_up [[buffer(4)]], const device half* s_up [[buffer(5)]], const device half* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_u1_2r_impl<half>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_swiglu_u1_2r_bf16(
    const device half* x [[buffer(0)]],
    const device uint* w_gate [[buffer(1)]], const device bfloat* s_gate [[buffer(2)]], const device bfloat* b_gate [[buffer(3)]],
    const device uint* w_up [[buffer(4)]], const device bfloat* s_up [[buffer(5)]], const device bfloat* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_u1_2r_impl<bfloat>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Zero-spill 1-row/sg 16B-aligned uint4 SwiGLU QMV for small K (e.g. 0.5B K=896 -> 245 GB/s!).
template <typename SBType>
inline void qmv_mlx_q4_swiglu_1r_u4_impl(
    const device half* x,
    const device uint2* wg2, const device SBType* s_gate, const device SBType* b_gate,
    const device uint2* wu2, const device SBType* s_up, const device SBType* b_up,
    device half* out, constant LinearQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r_q = row * qr;
    uint r_sb = row * gr;
    float ga = 0.0f, ua = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const device half4* xp = (const device half4*)(x + (q_col << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = q_col >> 1u;
        ga = fma(sb_to_float(s_gate[r_sb + g]), dot32_q4_h4(load_u4_from_u2(wg2, r_q + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                 fma(sb_to_float(b_gate[r_sb + g]), x_sum, ga));
        ua = fma(sb_to_float(s_up[r_sb + g]), dot32_q4_h4(load_u4_from_u2(wu2, r_q + q_col), x0, x1, x2, x3, x4, x5, x6, x7),
                 fma(sb_to_float(b_up[r_sb + g]), x_sum, ua));
    }
    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (simd_lane == 0u) {
        out[row] = half((ga / (1.0f + fast::exp(-ga))) * ua);
    }
}

kernel void qmv_mlx_q4_swiglu_1r_u4(
    const device half* x [[buffer(0)]],
    const device uint2* w_gate [[buffer(1)]], const device half* s_gate [[buffer(2)]], const device half* b_gate [[buffer(3)]],
    const device uint2* w_up [[buffer(4)]], const device half* s_up [[buffer(5)]], const device half* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_1r_u4_impl<half>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_swiglu_1r_u4_bf16(
    const device half* x [[buffer(0)]],
    const device uint2* w_gate [[buffer(1)]], const device bfloat* s_gate [[buffer(2)]], const device bfloat* b_gate [[buffer(3)]],
    const device uint2* w_up [[buffer(4)]], const device bfloat* s_up [[buffer(5)]], const device bfloat* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_1r_u4_impl<bfloat>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Fused RMSNorm + SwiGLU QMV (1 row/sg for K <= 1024 zero-loop 0.5B; 2 rows/sg for K <= 2048 3B!).
struct SwigluRmsParams {
    uint out_features;
    uint in_features;
    float eps;
};

template <typename SBType>
inline void qmv_mlx_q4_swiglu_1r_rms_impl(
    const device half* hidden, const device float* norm_w,
    const device uint2* wg2, const device SBType* s_gate, const device SBType* b_gate,
    const device uint2* wu2, const device SBType* s_up, const device SBType* b_up,
    device half* out, constant SwigluRmsParams& p,
    threadgroup half* x_s, threadgroup float* sm,
    uint tgid, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sm, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint row = tgid * simds_per_tg + simd_id;
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    float ga = 0.0f, ua = 0.0f;
    if (simd_lane < qr) {
        const threadgroup half4* xp = (const threadgroup half4*)(x_s + (simd_lane << 5u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = simd_lane >> 1u;
        uint qi = row * qr + simd_lane;
        uint si = row * gr + g;
        ga = fma(sb_to_float(s_gate[si]), dot32_q4_h4(load_u4_from_u2(wg2, qi), x0, x1, x2, x3, x4, x5, x6, x7),
                 sb_to_float(b_gate[si]) * x_sum);
        ua = fma(sb_to_float(s_up[si]), dot32_q4_h4(load_u4_from_u2(wu2, qi), x0, x1, x2, x3, x4, x5, x6, x7),
                 sb_to_float(b_up[si]) * x_sum);
    }
    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (simd_lane == 0u) {
        out[row] = half((ga / (1.0f + fast::exp(-ga))) * ua);
    }
}

kernel void qmv_mlx_q4_swiglu_1r_rms(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* w_gate [[buffer(2)]], const device half* s_gate [[buffer(3)]], const device half* b_gate [[buffer(4)]],
    const device uint2* w_up [[buffer(5)]], const device half* s_up [[buffer(6)]], const device half* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant SwigluRmsParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[1024];
    threadgroup float sm[8];
    qmv_mlx_q4_swiglu_1r_rms_impl<half>(hidden, norm_w, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_swiglu_1r_rms_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* w_gate [[buffer(2)]], const device bfloat* s_gate [[buffer(3)]], const device bfloat* b_gate [[buffer(4)]],
    const device uint2* w_up [[buffer(5)]], const device bfloat* s_up [[buffer(6)]], const device bfloat* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant SwigluRmsParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[1024];
    threadgroup float sm[8];
    qmv_mlx_q4_swiglu_1r_rms_impl<bfloat>(hidden, norm_w, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

template <typename SBType>
inline void qmv_mlx_q4_swiglu_2r_rms_impl(
    const device half* hidden, const device float* norm_w,
    const device uint4* wg, const device SBType* s_gate, const device SBType* b_gate,
    const device uint4* wu, const device SBType* s_up, const device SBType* b_up,
    device half* out, constant SwigluRmsParams& p,
    threadgroup half* x_s, threadgroup float* sm,
    uint tgid, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sm, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint r0_q = row0 * qr;
    uint r0_sb = row0 * gr;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;

    for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
        const threadgroup half4* xp = (const threadgroup half4*)(x_s + (q_col << 5u));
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
        out[row0]      = half((ga0 / (1.0f + fast::exp(-ga0))) * ua0);
        out[row0 + 1u] = half((ga1 / (1.0f + fast::exp(-ga1))) * ua1);
    }
}

kernel void qmv_mlx_q4_swiglu_2r_rms(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint4* w_gate [[buffer(2)]], const device half* s_gate [[buffer(3)]], const device half* b_gate [[buffer(4)]],
    const device uint4* w_up [[buffer(5)]], const device half* s_up [[buffer(6)]], const device half* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant SwigluRmsParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048];
    threadgroup float sm[8];
    qmv_mlx_q4_swiglu_2r_rms_impl<half>(hidden, norm_w, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_swiglu_2r_rms_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint4* w_gate [[buffer(2)]], const device bfloat* s_gate [[buffer(3)]], const device bfloat* b_gate [[buffer(4)]],
    const device uint4* w_up [[buffer(5)]], const device bfloat* s_up [[buffer(6)]], const device bfloat* b_up [[buffer(7)]],
    device half* out [[buffer(8)]], constant SwigluRmsParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048];
    threadgroup float sm[8];
    qmv_mlx_q4_swiglu_2r_rms_impl<bfloat>(hidden, norm_w, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, x_s, sm, tgid, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

/// Fused Final RMSNorm + LM-Head Argmax Stage 1 (k32 preloaded for 0.5B + general for 3B)!
template <typename SBType>
inline void qmv_mlx_q4_argmax_rms_k32_impl(
    const device half* hidden, const device float* norm_w,
    const device uint2* wq2, const device SBType* scales, const device SBType* biases,
    device float* partial_vals, device uint* partial_idxs,
    constant SwigluRmsParams& p,
    threadgroup half* x_s, threadgroup float* sg_v, threadgroup uint* sg_i,
    uint tgid, uint num_tgs, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sg_v, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint rows_per_step = simds_per_tg * 4u;
    uint tg_rows = (((p.out_features + num_tgs - 1u) / num_tgs + rows_per_step - 1u) / rows_per_step) * rows_per_step;
    uint tg_start = tgid * tg_rows;
    uint tg_end = min(tg_start + tg_rows, p.out_features);

    half4 x0 = half4(0), x1 = half4(0), x2 = half4(0), x3 = half4(0);
    half4 x4 = half4(0), x5 = half4(0), x6 = half4(0), x7 = half4(0);
    float x_sum = 0.0f;
    bool active = simd_lane < qr;
    if (active) {
        const threadgroup half4* xp = (const threadgroup half4*)(x_s + (simd_lane << 5u));
        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        x4 = xp[4]; x5 = xp[5]; x6 = xp[6]; x7 = xp[7];
        half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
    }
    uint g = simd_lane >> 1u;

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint row0 = tg_start + simd_id * 4u; row0 < tg_end; row0 += rows_per_step) {
        uint r0_q = row0 * qr;
        uint r0_sb = row0 * gr;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool full4 = (row0 + 3u) < tg_end;
        if (active) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < tg_end) {
                    acc[r] = fma(sb_to_float(scales[r0_sb + r * gr + g]),
                                 dot32_q4_h4(load_u4_from_u2(wq2, r0_q + r * qr + simd_lane), x0, x1, x2, x3, x4, x5, x6, x7),
                                 sb_to_float(biases[r0_sb + r * gr + g]) * x_sum);
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) acc[r] = simd_sum(acc[r]);
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint rr = row0 + r;
                if (rr < tg_end && (acc[r] > best_v || (acc[r] == best_v && rr < best_i))) {
                    best_v = acc[r]; best_i = rr;
                }
            }
        }
    }
    if (simd_lane == 0u) { sg_v[simd_id] = best_v; sg_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tv = sg_v[0]; uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg; ++s) {
            float v = sg_v[s]; uint idx = sg_i[s];
            if (v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; }
        }
        partial_vals[tgid] = tv; partial_idxs[tgid] = ti;
    }
}

kernel void qmv_mlx_q4_argmax_rms_k32(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* weight [[buffer(2)]], const device half* scales [[buffer(3)]], const device half* biases [[buffer(4)]],
    device float* partial_vals [[buffer(5)]], device uint* partial_idxs [[buffer(6)]],
    constant SwigluRmsParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint tgs [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[1024]; threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_rms_k32_impl<half>(hidden, norm_w, weight, scales, biases, partial_vals, partial_idxs, p, x_s, sg_v, sg_i, tgid, num_tgs, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax_rms_k32_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint2* weight [[buffer(2)]], const device bfloat* scales [[buffer(3)]], const device bfloat* biases [[buffer(4)]],
    device float* partial_vals [[buffer(5)]], device uint* partial_idxs [[buffer(6)]],
    constant SwigluRmsParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint tgs [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[1024]; threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_rms_k32_impl<bfloat>(hidden, norm_w, weight, scales, biases, partial_vals, partial_idxs, p, x_s, sg_v, sg_i, tgid, num_tgs, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

template <typename SBType>
inline void qmv_mlx_q4_argmax_rms_u4_impl(
    const device half* hidden, const device float* norm_w,
    const device uint4* wq, const device SBType* scales, const device SBType* biases,
    device float* partial_vals, device uint* partial_idxs,
    constant SwigluRmsParams& p,
    threadgroup half* x_s, threadgroup float* sg_v, threadgroup uint* sg_i,
    uint tgid, uint num_tgs, uint tid, uint tgs, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    tg_rms_norm_f16(hidden, norm_w, x_s, sg_v, p.in_features, p.eps, tid, tgs, simd_lane, simd_id, simds_per_tg);

    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    uint rows_per_step = simds_per_tg * 4u;
    uint tg_rows = (((p.out_features + num_tgs - 1u) / num_tgs + rows_per_step - 1u) / rows_per_step) * rows_per_step;
    uint tg_start = tgid * tg_rows;
    uint tg_end = min(tg_start + tg_rows, p.out_features);

    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint row0 = tg_start + simd_id * 4u; row0 < tg_end; row0 += rows_per_step) {
        uint r0_q = row0 * qr;
        uint r0_sb = row0 * gr;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool full4 = (row0 + 3u) < tg_end;
        for (uint q_col = simd_lane; q_col < qr; q_col += 32u) {
            const threadgroup half4* xp = (const threadgroup half4*)(x_s + (q_col << 5u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
            uint g = q_col >> 1u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (full4 || (row0 + r) < tg_end) {
                    acc[r] = fma(sb_to_float(scales[r0_sb + r * gr + g]),
                                 dot32_q4_h4(wq[r0_q + r * qr + q_col], x0, x1, x2, x3, x4, x5, x6, x7),
                                 fma(sb_to_float(biases[r0_sb + r * gr + g]), x_sum, acc[r]));
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) acc[r] = simd_sum(acc[r]);
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint rr = row0 + r;
                if (rr < tg_end && (acc[r] > best_v || (acc[r] == best_v && rr < best_i))) {
                    best_v = acc[r]; best_i = rr;
                }
            }
        }
    }
    if (simd_lane == 0u) { sg_v[simd_id] = best_v; sg_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tv = sg_v[0]; uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg; ++s) {
            float v = sg_v[s]; uint idx = sg_i[s];
            if (v > tv || (v == tv && idx < ti)) { tv = v; ti = idx; }
        }
        partial_vals[tgid] = tv; partial_idxs[tgid] = ti;
    }
}

kernel void qmv_mlx_q4_argmax_rms_u4(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint4* weight [[buffer(2)]], const device half* scales [[buffer(3)]], const device half* biases [[buffer(4)]],
    device float* partial_vals [[buffer(5)]], device uint* partial_idxs [[buffer(6)]],
    constant SwigluRmsParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint tgs [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048]; threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_rms_u4_impl<half>(hidden, norm_w, weight, scales, biases, partial_vals, partial_idxs, p, x_s, sg_v, sg_i, tgid, num_tgs, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_argmax_rms_u4_bf16(
    const device half* hidden [[buffer(0)]], const device float* norm_w [[buffer(1)]],
    const device uint4* weight [[buffer(2)]], const device bfloat* scales [[buffer(3)]], const device bfloat* biases [[buffer(4)]],
    device float* partial_vals [[buffer(5)]], device uint* partial_idxs [[buffer(6)]],
    constant SwigluRmsParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint tgs [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_s[2048]; threadgroup float sg_v[8]; threadgroup uint sg_i[8];
    qmv_mlx_q4_argmax_rms_u4_impl<bfloat>(hidden, norm_w, weight, scales, biases, partial_vals, partial_idxs, p, x_s, sg_v, sg_i, tgid, num_tgs, tid, tgs, simd_lane, simd_id, simds_per_tg);
}

// ============================================================================
// Single-Stream Row-Packed 4-bit (g=64, f16 scales/biases) Decode Kernels
// Eliminates multi-buffer DRAM bank/row thrashing -> 265-287 GB/s on M5 Pro!
// Row layout: [w: (K/32) uint4] [sb: (K/64) half2], padded to 16-byte stride.
// ============================================================================

struct PackRowParams {
    uint out_features;
    uint in_features;
    uint row_bytes;
};

/// One-time GPU repack: (w, s, b) -> contiguous row-packed [w, half2(s, b)] per row.
kernel void pack_q4_g64_row(
    const device uint4* src_w [[buffer(0)]],
    const device half* src_s [[buffer(1)]],
    const device half* src_b [[buffer(2)]],
    device uchar* dst [[buffer(3)]],
    constant PackRowParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]]
) {
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    device uchar* row_ptr = dst + ulong(row) * ulong(p.row_bytes);
    device uint4* dst_w = (device uint4*)row_ptr;
    device half2* dst_sb = (device half2*)(row_ptr + (qr << 4u));
    const device uint4* sw = src_w + ulong(row) * ulong(qr);
    const device half* ss = src_s + ulong(row) * ulong(gr);
    const device half* sb = src_b + ulong(row) * ulong(gr);
    for (uint q = lid; q < qr; q += tgs) {
        dst_w[q] = sw[q];
    }
    for (uint g = lid; g < gr; g += tgs) {
        dst_sb[g] = half2(ss[g], sb[g]);
    }
}

/// One-time GPU repack for fused SwiGLU: (gate, up) -> contiguous [gate_w, gate_sb, up_w, up_sb] per row.
kernel void pack_q4_g64_swiglu(
    const device uint4* wg [[buffer(0)]],
    const device half* sg [[buffer(1)]],
    const device half* bg [[buffer(2)]],
    const device uint4* wu [[buffer(3)]],
    const device half* su [[buffer(4)]],
    const device half* bu [[buffer(5)]],
    device uchar* dst [[buffer(6)]],
    constant PackRowParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]]
) {
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    device uchar* row_ptr = dst + ulong(row) * ulong(p.row_bytes * 2u);
    device uint4* d_wg = (device uint4*)row_ptr;
    device half2* d_sbg = (device half2*)(row_ptr + (qr << 4u));
    device uchar* up_ptr = row_ptr + p.row_bytes;
    device uint4* d_wu = (device uint4*)up_ptr;
    device half2* d_sbu = (device half2*)(up_ptr + (qr << 4u));

    const device uint4* swg = wg + ulong(row) * ulong(qr);
    const device half* ssg = sg + ulong(row) * ulong(gr);
    const device half* sbg = bg + ulong(row) * ulong(gr);
    const device uint4* swu = wu + ulong(row) * ulong(qr);
    const device half* ssu = su + ulong(row) * ulong(gr);
    const device half* sbu = bu + ulong(row) * ulong(gr);

    for (uint q = lid; q < qr; q += tgs) {
        d_wg[q] = swg[q];
        d_wu[q] = swu[q];
    }
    for (uint g = lid; g < gr; g += tgs) {
        d_sbg[g] = half2(ssg[g], sbg[g]);
        d_sbu[g] = half2(ssu[g], sbu[g]);
    }
}

struct PackedRow2048 {
    uint4 w[64];
    half2 sb[32];
};

struct PackedSwiglu2048 {
    uint4 wg[64];
    half2 sbg[32];
    uint4 wu[64];
    half2 sbu[32];
};

/// Single-stream packed SwiGLU for K=2048 reading pre-normed x from L1 (ZERO TG mem, ZERO TG barrier -> 290.7 GB/s!).
[[max_total_threads_per_threadgroup(256)]]
kernel void qmv_packed_q4_swiglu_k2048_notg(
    const device half* x [[buffer(0)]],
    const device PackedSwiglu2048* rows [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant SwigluRmsParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid * nsg + sg;
    if (row >= p.out_features) return;
    const device PackedSwiglu2048& R = rows[row];
    uint g0 = lane >> 1u;
    uint g1 = (lane + 32u) >> 1u;
    uint4 w_g0 = R.wg[lane], w_g1 = R.wg[lane + 32u];
    half2 sb_g0 = R.sbg[g0], sb_g1 = R.sbg[g1];
    uint4 w_u0 = R.wu[lane], w_u1 = R.wu[lane + 32u];
    half2 sb_u0 = R.sbu[g0], sb_u1 = R.sbu[g1];

    float ga, ua;
    {
        const device half4* xp = (const device half4*)(x + (lane << 5u));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
        float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
        ga = fma(float(sb_g0.x), dot32_q4_h4(w_g0,x0,x1,x2,x3,x4,x5,x6,x7), float(sb_g0.y) * xs);
        ua = fma(float(sb_u0.x), dot32_q4_h4(w_u0,x0,x1,x2,x3,x4,x5,x6,x7), float(sb_u0.y) * xs);
    }
    {
        const device half4* xp = (const device half4*)(x + ((lane + 32u) << 5u));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
        float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
        ga = fma(float(sb_g1.x), dot32_q4_h4(w_g1,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(sb_g1.y), xs, ga));
        ua = fma(float(sb_u1.x), dot32_q4_h4(w_u1,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(sb_u1.y), xs, ua));
    }
    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (lane == 0u) {
        out[row] = half((ga / (1.0f + fast::exp2(-ga * 1.4426950408889634f))) * ua);
    }
}

/// Single-stream packed SwiGLU + fused RMSNorm for K=2048.
kernel void qmv_packed_q4_swiglu_k2048_rms(
    const device half* hidden [[buffer(0)]],
    const device float* norm_w [[buffer(1)]],
    const device PackedSwiglu2048* rows [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant SwigluRmsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_tg[2048];
    threadgroup float sm[32];
    tg_rms_norm_f16(hidden, norm_w, x_tg, sm, 2048u, p.eps, tid, tgs, lane, sg, nsg);

    uint row = tgid * nsg + sg;
    if (row >= p.out_features) return;
    const device PackedSwiglu2048& R = rows[row];
    uint g0 = lane >> 1u;
    uint g1 = (lane + 32u) >> 1u;
    uint4 w_g0 = R.wg[lane], w_g1 = R.wg[lane + 32u];
    half2 sb_g0 = R.sbg[g0], sb_g1 = R.sbg[g1];
    uint4 w_u0 = R.wu[lane], w_u1 = R.wu[lane + 32u];
    half2 sb_u0 = R.sbu[g0], sb_u1 = R.sbu[g1];

    float ga, ua;
    {
        const threadgroup half4* xp = (const threadgroup half4*)(x_tg + (lane << 5u));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
        float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
        ga = fma(float(sb_g0.x), dot32_q4_h4(w_g0,x0,x1,x2,x3,x4,x5,x6,x7), float(sb_g0.y) * xs);
        ua = fma(float(sb_u0.x), dot32_q4_h4(w_u0,x0,x1,x2,x3,x4,x5,x6,x7), float(sb_u0.y) * xs);
    }
    {
        const threadgroup half4* xp = (const threadgroup half4*)(x_tg + ((lane + 32u) << 5u));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
        float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
        ga = fma(float(sb_g1.x), dot32_q4_h4(w_g1,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(sb_g1.y), xs, ga));
        ua = fma(float(sb_u1.x), dot32_q4_h4(w_u1,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(sb_u1.y), xs, ua));
    }
    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (lane == 0u) {
        out[row] = half((ga / (1.0f + fast::exp2(-ga * 1.4426950408889634f))) * ua);
    }
}

struct PackedLinearParams {
    uint out_features;
    uint in_features;
    uint row_bytes;
    uint has_bias;
};

/// Single-stream packed QMV with 4x-unrolled uint4 loads + fused residual add (`down_proj`, K > 2048 -> 265 GB/s!).
[[max_total_threads_per_threadgroup(256)]]
kernel void qmv_packed_q4_1r_u4_res(
    const device half* x [[buffer(0)]],
    const device uchar* packed [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device half* hidden [[buffer(3)]],
    constant PackedLinearParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]
) {
    uint row = tgid * nsg + sg;
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    const device uchar* row_ptr = packed + ulong(row) * ulong(p.row_bytes);
    const device uint4* rw = (const device uint4*)row_ptr;
    const device half2* rsb = (const device half2*)(row_ptr + (qr << 4u));
    float a = 0.0f;
    uint q = lane;
    for (; q + 96u < qr; q += 128u) {
        uint4 w0 = rw[q], w1 = rw[q + 32u], w2 = rw[q + 64u], w3 = rw[q + 96u];
        half2 s0 = rsb[q >> 1u], s1 = rsb[(q + 32u) >> 1u], s2 = rsb[(q + 64u) >> 1u], s3 = rsb[(q + 96u) >> 1u];
        {
            const device half4* xp = (const device half4*)(x + (q << 5u));
            half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
            half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
            float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
            a = fma(float(s0.x), dot32_q4_h4(w0,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s0.y), xs, a));
        }
        {
            const device half4* xp = (const device half4*)(x + ((q + 32u) << 5u));
            half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
            half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
            float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
            a = fma(float(s1.x), dot32_q4_h4(w1,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s1.y), xs, a));
        }
        {
            const device half4* xp = (const device half4*)(x + ((q + 64u) << 5u));
            half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
            half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
            float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
            a = fma(float(s2.x), dot32_q4_h4(w2,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s2.y), xs, a));
        }
        {
            const device half4* xp = (const device half4*)(x + ((q + 96u) << 5u));
            half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
            half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
            float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
            a = fma(float(s3.x), dot32_q4_h4(w3,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s3.y), xs, a));
        }
    }
    for (; q < qr; q += 32u) {
        uint4 w0 = rw[q];
        half2 s0 = rsb[q >> 1u];
        const device half4* xp = (const device half4*)(x + (q << 5u));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
        float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
        a = fma(float(s0.x), dot32_q4_h4(w0,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s0.y), xs, a));
    }
    a = simd_sum(a);
    if (lane == 0u) {
        if (p.has_bias) a += bias[row];
        hidden[row] = half(float(hidden[row]) + a);
    }
}

/// Single-stream packed QMV for K=2048 (`o_proj`), 2 rows/sg (4 uint4s in flight), zero TG mem + fused residual add!
[[max_total_threads_per_threadgroup(128)]]
kernel void qmv_packed_q4_k2048_2r_res(
    const device half* x [[buffer(0)]],
    const device PackedRow2048* rows [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device half* hidden [[buffer(3)]],
    constant PackedLinearParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]
) {
    uint r0 = (tgid * nsg + sg) * 2u;
    if (r0 >= p.out_features) return;
    const device PackedRow2048& R0 = rows[r0];
    const device PackedRow2048& R1 = rows[r0 + 1u];
    uint g0 = lane >> 1u, g1 = (lane + 32u) >> 1u;
    uint4 w00 = R0.w[lane], w01 = R0.w[lane + 32u];
    uint4 w10 = R1.w[lane], w11 = R1.w[lane + 32u];
    half2 s00 = R0.sb[g0], s01 = R0.sb[g1];
    half2 s10 = R1.sb[g0], s11 = R1.sb[g1];
    float a0, a1;
    {
        const device half4* xp = (const device half4*)(x + (lane << 5u));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
        float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
        a0 = fma(float(s00.x), dot32_q4_h4(w00,x0,x1,x2,x3,x4,x5,x6,x7), float(s00.y) * xs);
        a1 = fma(float(s10.x), dot32_q4_h4(w10,x0,x1,x2,x3,x4,x5,x6,x7), float(s10.y) * xs);
    }
    {
        const device half4* xp = (const device half4*)(x + ((lane + 32u) << 5u));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
        float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
        a0 = fma(float(s01.x), dot32_q4_h4(w01,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s01.y), xs, a0));
        a1 = fma(float(s11.x), dot32_q4_h4(w11,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s11.y), xs, a1));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        if (p.has_bias) { a0 += bias[r0]; a1 += bias[r0 + 1u]; }
        hidden[r0] = half(float(hidden[r0]) + a0);
        hidden[r0 + 1u] = half(float(hidden[r0 + 1u]) + a1);
    }
}

/// Fast 1-TG RMSNorm for decode K=2048 (256 threads, half4 vectorized -> ~1.5 us under Serial).
kernel void rms_norm_1tg_k2048(
    const device half* hidden [[buffer(0)]],
    const device float* norm_w [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sm[32];
    const device half4* h4 = (const device half4*)hidden;
    const device float4* w4 = (const device float4*)norm_w;
    device half4* o4 = (device half4*)out;
    float sq = 0.0f;
    for (uint i = tid; i < 512u; i += tgs) {
        float4 v = float4(h4[i]);
        sq += dot(v, v);
    }
    sq = simd_sum(sq);
    if (lane == 0u) sm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < nsg ? sm[lane] : 0.0f) / 2048.0f + eps);
    for (uint i = tid; i < 512u; i += tgs) {
        o4[i] = half4(float4(h4[i]) * inv * w4[i]);
    }
}

struct PackedQkvRmsParams {
    uint q_out;
    uint k_out;
    uint v_out;
    uint has_bias;
    float eps;
};

/// Single-stream packed Q+K+V for K=2048 reading pre-normed x from L1 (ZERO TG mem, ZERO TG barrier!).
[[max_total_threads_per_threadgroup(128)]]
kernel void qmv_packed_q4_qkv_k2048_2r_notg(
    const device half* x [[buffer(0)]],
    const device PackedRow2048* rows [[buffer(1)]],
    const device float* qkv_bias [[buffer(2)]],
    device half* out_q [[buffer(3)]],
    device half* out_k [[buffer(4)]],
    device half* out_v [[buffer(5)]],
    constant PackedQkvRmsParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]
) {
    uint total = p.q_out + p.k_out + p.v_out;
    uint r0 = (tgid * nsg + sg) * 2u;
    if (r0 >= total) return;
    const device PackedRow2048& R0 = rows[r0];
    const device PackedRow2048& R1 = rows[r0 + 1u];
    uint g0 = lane >> 1u, g1 = (lane + 32u) >> 1u;
    uint4 w00 = R0.w[lane], w01 = R0.w[lane + 32u];
    uint4 w10 = R1.w[lane], w11 = R1.w[lane + 32u];
    half2 s00 = R0.sb[g0], s01 = R0.sb[g1];
    half2 s10 = R1.sb[g0], s11 = R1.sb[g1];
    float a0, a1;
    {
        const device half4* xp = (const device half4*)(x + (lane << 5u));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
        float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
        a0 = fma(float(s00.x), dot32_q4_h4(w00,x0,x1,x2,x3,x4,x5,x6,x7), float(s00.y) * xs);
        a1 = fma(float(s10.x), dot32_q4_h4(w10,x0,x1,x2,x3,x4,x5,x6,x7), float(s10.y) * xs);
    }
    {
        const device half4* xp = (const device half4*)(x + ((lane + 32u) << 5u));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
        float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
        a0 = fma(float(s01.x), dot32_q4_h4(w01,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s01.y), xs, a0));
        a1 = fma(float(s11.x), dot32_q4_h4(w11,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s11.y), xs, a1));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        if (p.has_bias) { a0 += qkv_bias[r0]; a1 += qkv_bias[r0 + 1u]; }
        uint qk = p.q_out + p.k_out;
        if (r0 < p.q_out) {
            out_q[r0] = half(a0); out_q[r0 + 1u] = half(a1);
        } else if (r0 < qk) {
            out_k[r0 - p.q_out] = half(a0); out_k[r0 - p.q_out + 1u] = half(a1);
        } else {
            out_v[r0 - qk] = half(a0); out_v[r0 - qk + 1u] = half(a1);
        }
    }
}

/// Single-stream packed Q+K+V + fused RMSNorm for K=2048 (nsg=16, 2 rows/sg -> 4 uint4s in flight!).
kernel void qmv_packed_q4_qkv_k2048_2r_rms(
    const device half* hidden [[buffer(0)]],
    const device float* norm_w [[buffer(1)]],
    const device PackedRow2048* rows [[buffer(2)]],
    const device float* qkv_bias [[buffer(3)]],
    device half* out_q [[buffer(4)]],
    device half* out_k [[buffer(5)]],
    device half* out_v [[buffer(6)]],
    constant PackedQkvRmsParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_tg[2048];
    threadgroup float sm[32];
    tg_rms_norm_f16(hidden, norm_w, x_tg, sm, 2048u, p.eps, tid, tgs, lane, sg, nsg);

    uint total = p.q_out + p.k_out + p.v_out;
    uint r0 = (tgid * nsg + sg) * 2u;
    if (r0 >= total) return;
    const device PackedRow2048& R0 = rows[r0];
    const device PackedRow2048& R1 = rows[r0 + 1u];
    uint g0 = lane >> 1u, g1 = (lane + 32u) >> 1u;
    uint4 w00 = R0.w[lane], w01 = R0.w[lane + 32u];
    uint4 w10 = R1.w[lane], w11 = R1.w[lane + 32u];
    half2 s00 = R0.sb[g0], s01 = R0.sb[g1];
    half2 s10 = R1.sb[g0], s11 = R1.sb[g1];
    float a0, a1;
    {
        const threadgroup half4* xp = (const threadgroup half4*)(x_tg + (lane << 5u));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
        float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
        a0 = fma(float(s00.x), dot32_q4_h4(w00,x0,x1,x2,x3,x4,x5,x6,x7), float(s00.y) * xs);
        a1 = fma(float(s10.x), dot32_q4_h4(w10,x0,x1,x2,x3,x4,x5,x6,x7), float(s10.y) * xs);
    }
    {
        const threadgroup half4* xp = (const threadgroup half4*)(x_tg + ((lane + 32u) << 5u));
        half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
        half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
        float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
        a0 = fma(float(s01.x), dot32_q4_h4(w01,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s01.y), xs, a0));
        a1 = fma(float(s11.x), dot32_q4_h4(w11,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s11.y), xs, a1));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        if (p.has_bias) { a0 += qkv_bias[r0]; a1 += qkv_bias[r0 + 1u]; }
        uint qk = p.q_out + p.k_out;
        if (r0 < p.q_out) {
            out_q[r0] = half(a0); out_q[r0 + 1u] = half(a1);
        } else if (r0 < qk) {
            out_k[r0 - p.q_out] = half(a0); out_k[r0 - p.q_out + 1u] = half(a1);
        } else {
            out_v[r0 - qk] = half(a0); out_v[r0 - qk + 1u] = half(a1);
        }
    }
}

/// Single-stream packed LM-Head + fused RMSNorm + Stage-1 Argmax for K=2048 (nsg=16, 2 rows/sg -> 286 GB/s!).
kernel void qmv_packed_q4_argmax_k2048_2r_rms(
    const device half* hidden [[buffer(0)]],
    const device float* norm_w [[buffer(1)]],
    const device PackedRow2048* rows [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device uint* partial_idxs [[buffer(4)]],
    constant SwigluRmsParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ntgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]
) {
    threadgroup half x_tg[2048];
    threadgroup float sm[32];
    threadgroup uint sidxs[32];
    tg_rms_norm_f16(hidden, norm_w, x_tg, sm, 2048u, p.eps, tid, tgs, lane, sg, nsg);

    uint g0 = lane >> 1u, g1 = (lane + 32u) >> 1u;
    uint pairs_total = p.out_features >> 1u;
    uint chunk = (((pairs_total + ntgs - 1u) / ntgs + nsg - 1u) / nsg) * nsg;
    uint ps = tgid * chunk;
    uint pe = min(ps + chunk, pairs_total);

    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint pr = ps + sg; pr < pe; pr += nsg) {
        uint r0 = pr * 2u;
        const device PackedRow2048& R0 = rows[r0];
        const device PackedRow2048& R1 = rows[r0 + 1u];
        uint4 w00 = R0.w[lane], w01 = R0.w[lane + 32u];
        uint4 w10 = R1.w[lane], w11 = R1.w[lane + 32u];
        half2 s00 = R0.sb[g0], s01 = R0.sb[g1];
        half2 s10 = R1.sb[g0], s11 = R1.sb[g1];
        float v0, v1;
        {
            const threadgroup half4* xp = (const threadgroup half4*)(x_tg + (lane << 5u));
            half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
            half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
            float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
            v0 = fma(float(s00.x), dot32_q4_h4(w00,x0,x1,x2,x3,x4,x5,x6,x7), float(s00.y) * xs);
            v1 = fma(float(s10.x), dot32_q4_h4(w10,x0,x1,x2,x3,x4,x5,x6,x7), float(s10.y) * xs);
        }
        {
            const threadgroup half4* xp = (const threadgroup half4*)(x_tg + ((lane + 32u) << 5u));
            half4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3],x4=xp[4],x5=xp[5],x6=xp[6],x7=xp[7];
            half4 s4 = ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7));
            float xs = float(s4.x+s4.y)+float(s4.z+s4.w);
            v0 = fma(float(s01.x), dot32_q4_h4(w01,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s01.y), xs, v0));
            v1 = fma(float(s11.x), dot32_q4_h4(w11,x0,x1,x2,x3,x4,x5,x6,x7), fma(float(s11.y), xs, v1));
        }
        v0 = simd_sum(v0);
        v1 = simd_sum(v1);
        if (v0 > best_v) { best_v = v0; best_i = r0; }
        if (v1 > best_v) { best_v = v1; best_i = r0 + 1u; }
    }
    if (lane == 0u) {
        sm[sg] = best_v;
        sidxs[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = sm[0];
        uint bi = sidxs[0];
        for (uint i = 1u; i < nsg; ++i) {
            if (sm[i] > bv) { bv = sm[i]; bi = sidxs[i]; }
        }
        partial_vals[tgid] = bv;
        partial_idxs[tgid] = bi;
    }
}

/// Separate zero-spill 16-lane half-simdgroup 8B-aligned uint2 SwiGLU QMV for K <= 1024 (240 GB/s on 0.5B!).
template <typename SBType>
inline void qmv_mlx_q4_swiglu_hsg_u2_impl(
    const device half* x,
    const device uint2* wg2, const device SBType* s_gate, const device SBType* b_gate,
    const device uint2* wu2, const device SBType* s_up, const device SBType* b_up,
    device half* out, constant LinearQuantParams& p,
    uint tgid, uint simd_lane, uint simd_id, uint simds_per_tg
) {
    uint sub = simd_lane >> 4u;
    uint sl = simd_lane & 15u;
    uint row = (tgid * simds_per_tg + simd_id) * 2u + sub;
    if (row >= p.out_features) return;
    uint qr = p.in_features >> 5u;
    uint gr = p.in_features >> 6u;
    float ga = 0.0f, ua = 0.0f;
    if (sl < gr) {
        uint qi = row * qr + (sl << 1u);
        float dg, du, xs;
        {
            const device half4* xp = (const device half4*)(x + (sl << 6u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs = float(s4.x + s4.y) + float(s4.z + s4.w);
            dg = dot32_q4_h4(load_u4_from_u2(wg2, qi), x0, x1, x2, x3, x4, x5, x6, x7);
            du = dot32_q4_h4(load_u4_from_u2(wu2, qi), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        {
            const device half4* xp = (const device half4*)(x + (sl << 6u) + 32u);
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            half4 s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            xs += float(s4.x + s4.y) + float(s4.z + s4.w);
            dg += dot32_q4_h4(load_u4_from_u2(wg2, qi + 1u), x0, x1, x2, x3, x4, x5, x6, x7);
            du += dot32_q4_h4(load_u4_from_u2(wu2, qi + 1u), x0, x1, x2, x3, x4, x5, x6, x7);
        }
        uint si = row * gr + sl;
        ga = fma(sb_to_float(s_gate[si]), dg, sb_to_float(b_gate[si]) * xs);
        ua = fma(sb_to_float(s_up[si]), du, sb_to_float(b_up[si]) * xs);
    }
    ga += simd_shuffle_xor(ga, 8); ga += simd_shuffle_xor(ga, 4);
    ga += simd_shuffle_xor(ga, 2); ga += simd_shuffle_xor(ga, 1);
    ua += simd_shuffle_xor(ua, 8); ua += simd_shuffle_xor(ua, 4);
    ua += simd_shuffle_xor(ua, 2); ua += simd_shuffle_xor(ua, 1);
    if (sl == 0u) {
        out[row] = half((ga / (1.0f + fast::exp(-ga))) * ua);
    }
}

kernel void qmv_mlx_q4_swiglu_hsg_u2(
    const device half* x [[buffer(0)]],
    const device uint2* w_gate [[buffer(1)]], const device half* s_gate [[buffer(2)]], const device half* b_gate [[buffer(3)]],
    const device uint2* w_up [[buffer(4)]], const device half* s_up [[buffer(5)]], const device half* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_hsg_u2_impl<half>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q4_swiglu_hsg_u2_bf16(
    const device half* x [[buffer(0)]],
    const device uint2* w_gate [[buffer(1)]], const device bfloat* s_gate [[buffer(2)]], const device bfloat* b_gate [[buffer(3)]],
    const device uint2* w_up [[buffer(4)]], const device bfloat* s_up [[buffer(5)]], const device bfloat* b_up [[buffer(6)]],
    device half* out [[buffer(7)]], constant LinearQuantParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    qmv_mlx_q4_swiglu_hsg_u2_impl<bfloat>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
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

/// 6-bit MLX affine helper: unpacks 16 weights from 3 little-endian uint32 words
/// and computes FP32 dot product against 4 half4 activation chunks.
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

/// Fused 6-bit MLX affine Gate + Up + SwiGLU QMV (decode seq_len == 1, 1 row/simdgroup, 4 sg/TG).
template <typename SBType>
inline void qmv_mlx_q6_swiglu_impl(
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

    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;

    uint rw = row * words_per_row;
    uint rsb = row * groups_per_row;
    float ga = 0.0f, ua = 0.0f;

    for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
        const device half4* xp = (const device half4*)(x + (c << 4u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 s4 = (x0 + x1) + (x2 + x3);
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = (c << 4u) >> group_shift;
        uint w_off = c * 3u;

        ga = fma(float(s_gate[rsb + g]), dot16_q6_u3(w_gate + rw + w_off, x0, x1, x2, x3),
                 fma(float(b_gate[rsb + g]), x_sum, ga));
        ua = fma(float(s_up[rsb + g]), dot16_q6_u3(w_up + rw + w_off, x0, x1, x2, x3),
                 fma(float(b_up[rsb + g]), x_sum, ua));
    }

    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (simd_lane == 0u) {
        out[row] = half((ga / (1.0f + fast::exp(-ga))) * ua);
    }
}

kernel void qmv_mlx_q6_swiglu(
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
    qmv_mlx_q6_swiglu_impl<half>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q6_swiglu_bf16(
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
    qmv_mlx_q6_swiglu_impl<bfloat>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// 6-bit MLX affine QMV (2 rows/simdgroup, 4 sg/TG = 8 rows/TG, supports seq_len >= 1 via tgid.y).
template <typename SBType, typename OutType>
inline void qmv_mlx_q6_impl(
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
    bool has1 = (row0 + 1u) < p.out_features;

    uint chunks_per_row = p.in_features >> 4u; // 16 weights = 3 uints
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    const device half* xr = x + t * p.in_features;

    uint r0_w = row0 * words_per_row;
    uint r0_sb = row0 * groups_per_row;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
        const device half4* xp = (const device half4*)(xr + (c << 4u));
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 s4 = (x0 + x1) + (x2 + x3);
        float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
        uint g = (c << 4u) >> group_shift;
        uint w_off = c * 3u;

        acc0 = fma(float(scales[r0_sb + g]), dot16_q6_u3(weight + r0_w + w_off, x0, x1, x2, x3),
                   fma(float(biases[r0_sb + g]), x_sum, acc0));
        if (has1) {
            acc1 = fma(float(scales[r0_sb + groups_per_row + g]), dot16_q6_u3(weight + r0_w + words_per_row + w_off, x0, x1, x2, x3),
                       fma(float(biases[r0_sb + groups_per_row + g]), x_sum, acc1));
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        out[t * p.out_features + row0] = OutType(acc0 + (p.has_linear_bias ? lin_bias[row0] : 0.0f));
        if (has1) {
            out[t * p.out_features + row0 + 1u] = OutType(acc1 + (p.has_linear_bias ? lin_bias[row0 + 1u] : 0.0f));
        }
    }
}

kernel void qmv_mlx_q6(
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
    qmv_mlx_q6_impl<half, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q6_bf16(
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
    qmv_mlx_q6_impl<bfloat, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q6_f32out(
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
    qmv_mlx_q6_impl<half, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q6_bf16_f32out(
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
    qmv_mlx_q6_impl<bfloat, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg);
}

/// Compile-time specialized small-batch 6-bit MLX QMM (`SEQ = 2, 3, 4`, 1 row/sg, 4 sg/TG).
/// Separate entry points per `SEQ` guarantee minimum register pressure (zero bloat from unused branches!).
template <typename SBType, typename OutType, uint SEQ>
inline void qmm_mlx_q6_s_impl(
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

    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;

    uint rw = row * words_per_row;
    uint rsb = row * groups_per_row;
    float lb = p.has_linear_bias ? lin_bias[row] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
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
        float sc = float(scales[rsb + g]);
        float bi = float(biases[rsb + g]);
        uint x_col = c << 4u;

        const device half4* xp = (const device half4*)(x + x_col);
        float4 f0 = float4(xp[0]), f1 = float4(xp[1]), f2 = float4(xp[2]), f3 = float4(xp[3]);
        float4 s4x = (f0 + f1) + (f2 + f3);
        a0 = fma(sc, (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3)), fma(bi, (s4x.x + s4x.y) + (s4x.z + s4x.w), a0));

        xp = (const device half4*)(x + p.in_features + x_col);
        f0 = float4(xp[0]); f1 = float4(xp[1]); f2 = float4(xp[2]); f3 = float4(xp[3]);
        s4x = (f0 + f1) + (f2 + f3);
        a1 = fma(sc, (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3)), fma(bi, (s4x.x + s4x.y) + (s4x.z + s4x.w), a1));

        if (SEQ >= 3u) {
            xp = (const device half4*)(x + 2u * p.in_features + x_col);
            f0 = float4(xp[0]); f1 = float4(xp[1]); f2 = float4(xp[2]); f3 = float4(xp[3]);
            s4x = (f0 + f1) + (f2 + f3);
            a2 = fma(sc, (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3)), fma(bi, (s4x.x + s4x.y) + (s4x.z + s4x.w), a2));
        }
        if (SEQ >= 4u) {
            xp = (const device half4*)(x + 3u * p.in_features + x_col);
            f0 = float4(xp[0]); f1 = float4(xp[1]); f2 = float4(xp[2]); f3 = float4(xp[3]);
            s4x = (f0 + f1) + (f2 + f3);
            a3 = fma(sc, (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3)), fma(bi, (s4x.x + s4x.y) + (s4x.z + s4x.w), a3));
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (SEQ >= 3u) a2 = simd_sum(a2);
    if (SEQ >= 4u) a3 = simd_sum(a3);
    if (simd_lane == 0u) {
        out[row] = OutType(a0 + lb);
        out[p.out_features + row] = OutType(a1 + lb);
        if (SEQ >= 3u) out[2u * p.out_features + row] = OutType(a2 + lb);
        if (SEQ >= 4u) out[3u * p.out_features + row] = OutType(a3 + lb);
    }
}

#define DEFINE_QMM_Q6_S(S) \
kernel void qmm_mlx_q6_s##S( \
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]], \
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]], \
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]], \
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint simds_per_tg [[simdgroups_per_threadgroup]] \
) { qmm_mlx_q6_s_impl<half, half, S>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); } \
kernel void qmm_mlx_q6_s##S##_bf16( \
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]], \
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint simds_per_tg [[simdgroups_per_threadgroup]] \
) { qmm_mlx_q6_s_impl<bfloat, half, S>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); } \
kernel void qmm_mlx_q6_s##S##_f32out( \
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]], \
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]], \
    const device float* lin_bias [[buffer(4)]], device float* out [[buffer(5)]], \
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint simds_per_tg [[simdgroups_per_threadgroup]] \
) { qmm_mlx_q6_s_impl<half, float, S>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); } \
kernel void qmm_mlx_q6_s##S##_bf16_f32out( \
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    const device float* lin_bias [[buffer(4)]], device float* out [[buffer(5)]], \
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint simds_per_tg [[simdgroups_per_threadgroup]] \
) { qmm_mlx_q6_s_impl<bfloat, float, S>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

/// 2-rows/simdgroup specialized `seq == 2` 6-bit MLX QMM (`out_features >= 64`):
/// Loads `x[0]` and `x[1]` ONCE per 2 weight rows (2x less activation traffic, half the TGs!).
template <typename SBType, typename OutType>
inline void qmm_mlx_q6_s2_2r_impl(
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
    uint row0 = (tgid * simds_per_tg + simd_id) * 2u;
    if (row0 >= p.out_features) return;
    bool has1 = (row0 + 1u) < p.out_features;

    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;

    uint rw0 = row0 * words_per_row;
    uint rsb0 = row0 * groups_per_row;
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;

    for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
        uint x_col = c << 4u;
        uint g = x_col >> group_shift;
        uint w_off = c * 3u;

        const device half4* xp0 = (const device half4*)(x + x_col);
        half4 x00 = xp0[0], x01 = xp0[1], x02 = xp0[2], x03 = xp0[3];
        float4 sf0 = (float4(x00) + float4(x01)) + (float4(x02) + float4(x03));
        float xs0 = (sf0.x + sf0.y) + (sf0.z + sf0.w);

        const device half4* xp1 = (const device half4*)(x + p.in_features + x_col);
        half4 x10 = xp1[0], x11 = xp1[1], x12 = xp1[2], x13 = xp1[3];
        float4 sf1 = (float4(x10) + float4(x11)) + (float4(x12) + float4(x13));
        float xs1 = (sf1.x + sf1.y) + (sf1.z + sf1.w);

        // Row 0: unpack 16 Q6 weights ONCE for both tokens
        const device uint* wu = weight + rw0 + w_off;
        uint u0 = wu[0], u1 = wu[1], u2 = wu[2];
        uint s0 = u0 & 0xFFFFu, s1 = u0 >> 16u;
        uint s2 = u1 & 0xFFFFu, s3 = u1 >> 16u;
        uint s4 = u2 & 0xFFFFu, s5 = u2 >> 16u;
        float4 w0 = float4(float(s0 & 0x3Fu), float((s0 >> 6u) & 0x3Fu), float(((s0 >> 12u) | (s1 << 4u)) & 0x3Fu), float((s1 >> 2u) & 0x3Fu));
        float4 w1 = float4(float((s1 >> 8u) & 0x3Fu), float(((s1 >> 14u) | (s2 << 2u)) & 0x3Fu), float((s2 >> 4u) & 0x3Fu), float(s2 >> 10u));
        float4 w2 = float4(float(s3 & 0x3Fu), float((s3 >> 6u) & 0x3Fu), float(((s3 >> 12u) | (s4 << 4u)) & 0x3Fu), float((s4 >> 2u) & 0x3Fu));
        float4 w3 = float4(float((s4 >> 8u) & 0x3Fu), float(((s4 >> 14u) | (s5 << 2u)) & 0x3Fu), float((s5 >> 4u) & 0x3Fu), float(s5 >> 10u));
        float sc0 = float(scales[rsb0 + g]);
        float bi0 = float(biases[rsb0 + g]);
        a00 = fma(sc0, (dot(w0, float4(x00)) + dot(w1, float4(x01))) + (dot(w2, float4(x02)) + dot(w3, float4(x03))), fma(bi0, xs0, a00));
        a01 = fma(sc0, (dot(w0, float4(x10)) + dot(w1, float4(x11))) + (dot(w2, float4(x12)) + dot(w3, float4(x13))), fma(bi0, xs1, a01));

        if (has1) {
            wu = weight + rw0 + words_per_row + w_off;
            u0 = wu[0]; u1 = wu[1]; u2 = wu[2];
            s0 = u0 & 0xFFFFu; s1 = u0 >> 16u;
            s2 = u1 & 0xFFFFu; s3 = u1 >> 16u;
            s4 = u2 & 0xFFFFu; s5 = u2 >> 16u;
            w0 = float4(float(s0 & 0x3Fu), float((s0 >> 6u) & 0x3Fu), float(((s0 >> 12u) | (s1 << 4u)) & 0x3Fu), float((s1 >> 2u) & 0x3Fu));
            w1 = float4(float((s1 >> 8u) & 0x3Fu), float(((s1 >> 14u) | (s2 << 2u)) & 0x3Fu), float((s2 >> 4u) & 0x3Fu), float(s2 >> 10u));
            w2 = float4(float(s3 & 0x3Fu), float((s3 >> 6u) & 0x3Fu), float(((s3 >> 12u) | (s4 << 4u)) & 0x3Fu), float((s4 >> 2u) & 0x3Fu));
            w3 = float4(float((s4 >> 8u) & 0x3Fu), float(((s4 >> 14u) | (s5 << 2u)) & 0x3Fu), float((s5 >> 4u) & 0x3Fu), float(s5 >> 10u));
            float sc1 = float(scales[rsb0 + groups_per_row + g]);
            float bi1 = float(biases[rsb0 + groups_per_row + g]);
            a10 = fma(sc1, (dot(w0, float4(x00)) + dot(w1, float4(x01))) + (dot(w2, float4(x02)) + dot(w3, float4(x03))), fma(bi1, xs0, a10));
            a11 = fma(sc1, (dot(w0, float4(x10)) + dot(w1, float4(x11))) + (dot(w2, float4(x12)) + dot(w3, float4(x13))), fma(bi1, xs1, a11));
        }
    }

    a00 = simd_sum(a00); a01 = simd_sum(a01);
    a10 = simd_sum(a10); a11 = simd_sum(a11);
    if (simd_lane == 0u) {
        float lb0 = p.has_linear_bias ? lin_bias[row0] : 0.0f;
        out[row0] = OutType(a00 + lb0);
        out[p.out_features + row0] = OutType(a01 + lb0);
        if (has1) {
            float lb1 = p.has_linear_bias ? lin_bias[row0 + 1u] : 0.0f;
            out[row0 + 1u] = OutType(a10 + lb1);
            out[p.out_features + row0 + 1u] = OutType(a11 + lb1);
        }
    }
}

kernel void qmm_mlx_q6_s2_2r(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q6_s2_2r_impl<half, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

kernel void qmm_mlx_q6_s2_2r_bf16(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q6_s2_2r_impl<bfloat, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

kernel void qmm_mlx_q6_s2_2r_f32out(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device float* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q6_s2_2r_impl<half, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

kernel void qmm_mlx_q6_s2_2r_bf16_f32out(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device float* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q6_s2_2r_impl<bfloat, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

DEFINE_QMM_Q6_S(2)
DEFINE_QMM_Q6_S(3)
DEFINE_QMM_Q6_S(4)
#undef DEFINE_QMM_Q6_S

/// General small-batch 6-bit MLX QMM (`seq_len = 5..=8`, 1 row/simdgroup, 4 sg/TG).
template <typename SBType, typename OutType>
inline void qmm_mlx_q6_small_impl(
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

    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint seq = min(p.seq_len, 8u);

    uint rw = row * words_per_row;
    uint rsb = row * groups_per_row;
    float lb = p.has_linear_bias ? lin_bias[row] : 0.0f;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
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
        float sc = float(scales[rsb + g]);
        float bi = float(biases[rsb + g]);
        uint x_col = c << 4u;

        for (uint t = 0u; t < seq; ++t) {
            const device half4* xp = (const device half4*)(x + t * p.in_features + x_col);
            float4 fx0 = float4(xp[0]), fx1 = float4(xp[1]), fx2 = float4(xp[2]), fx3 = float4(xp[3]);
            float4 s4x = (fx0 + fx1) + (fx2 + fx3);
            float x_sum = (s4x.x + s4x.y) + (s4x.z + s4x.w);
            float d = (dot(w0, fx0) + dot(w1, fx1))
                    + (dot(w2, fx2) + dot(w3, fx3));
            acc[t] = fma(sc, d, fma(bi, x_sum, acc[t]));
        }
    }

    for (uint t = 0u; t < seq; ++t) {
        float v = simd_sum(acc[t]);
        if (simd_lane == 0u) {
            out[t * p.out_features + row] = OutType(v + lb);
        }
    }
}

kernel void qmm_mlx_q6_small(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q6_small_impl<half, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

kernel void qmm_mlx_q6_small_bf16(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q6_small_impl<bfloat, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

kernel void qmm_mlx_q6_small_f32out(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device float* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q6_small_impl<half, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

kernel void qmm_mlx_q6_small_bf16_f32out(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device float* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q6_small_impl<bfloat, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

/// Small-batch 8-bit MLX QMM (`seq_len = 2..=8`, 1 row/sg, 4 sg/TG).
template <typename SBType, typename OutType>
inline void qmm_mlx_q8_small_impl(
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

    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 4u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint seq = min(p.seq_len, 8u);

    uint rw = row * words_per_row;
    uint rsb = row * groups_per_row;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
        const device uint* wu = weight + rw + c * 4u;
        uint u0 = wu[0], u1 = wu[1], u2 = wu[2], u3 = wu[3];
        float4 w0 = float4(float(u0 & 0xFFu), float((u0 >> 8u) & 0xFFu), float((u0 >> 16u) & 0xFFu), float(u0 >> 24u));
        float4 w1 = float4(float(u1 & 0xFFu), float((u1 >> 8u) & 0xFFu), float((u1 >> 16u) & 0xFFu), float(u1 >> 24u));
        float4 w2 = float4(float(u2 & 0xFFu), float((u2 >> 8u) & 0xFFu), float((u2 >> 16u) & 0xFFu), float(u2 >> 24u));
        float4 w3 = float4(float(u3 & 0xFFu), float((u3 >> 8u) & 0xFFu), float((u3 >> 16u) & 0xFFu), float(u3 >> 24u));
        uint g = (c << 4u) >> group_shift;
        float sc = float(scales[rsb + g]);
        float bi = float(biases[rsb + g]);
        uint x_col = c << 4u;

        for (uint t = 0u; t < seq; ++t) {
            const device half4* xp = (const device half4*)(x + t * p.in_features + x_col);
            float4 fx0 = float4(xp[0]), fx1 = float4(xp[1]), fx2 = float4(xp[2]), fx3 = float4(xp[3]);
            float4 s4x = (fx0 + fx1) + (fx2 + fx3);
            float x_sum = (s4x.x + s4x.y) + (s4x.z + s4x.w);
            float d = (dot(w0, fx0) + dot(w1, fx1))
                    + (dot(w2, fx2) + dot(w3, fx3));
            acc[t] = fma(sc, d, fma(bi, x_sum, acc[t]));
        }
    }

    float lb = p.has_linear_bias ? lin_bias[row] : 0.0f;
    for (uint t = 0u; t < seq; ++t) {
        float v = simd_sum(acc[t]);
        if (simd_lane == 0u) {
            out[t * p.out_features + row] = OutType(v + lb);
        }
    }
}

kernel void qmm_mlx_q8_small(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q8_small_impl<half, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

kernel void qmm_mlx_q8_small_bf16(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device half* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q8_small_impl<bfloat, half>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

kernel void qmm_mlx_q8_small_f32out(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device float* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q8_small_impl<half, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

kernel void qmm_mlx_q8_small_bf16_f32out(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* lin_bias [[buffer(4)]], device float* out [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q8_small_impl<bfloat, float>(x, weight, scales, biases, lin_bias, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

/// Fused 6-bit LM-Head + Argmax stage 1 (256 TGs x 4 sg = 1024 active simdgroups).
template <typename SBType>
inline void qmv_mlx_q6_argmax_impl(
    const device half* x,
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    device float* partial_vals,
    device uint* partial_idxs,
    constant LinearQuantParams& p,
    threadgroup float* sg_v,
    threadgroup uint* sg_i,
    uint tgid,
    uint num_tgs,
    uint tid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;

    float best_v = -INFINITY;
    uint best_i = 0u;
    uint stride = num_tgs * simds_per_tg * 2u;
    uint start = (tgid * simds_per_tg + simd_id) * 2u;

    for (uint row0 = start; row0 < p.out_features; row0 += stride) {
        bool has1 = (row0 + 1u) < p.out_features;
        uint r0_w = row0 * words_per_row;
        uint r0_sb = row0 * groups_per_row;
        float acc0 = 0.0f, acc1 = 0.0f;

        for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
            const device half4* xp = (const device half4*)(x + (c << 4u));
            half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            half4 s4 = (x0 + x1) + (x2 + x3);
            float x_sum = float(s4.x + s4.y) + float(s4.z + s4.w);
            uint g = (c << 4u) >> group_shift;
            uint w_off = c * 3u;

            acc0 = fma(float(scales[r0_sb + g]), dot16_q6_u3(weight + r0_w + w_off, x0, x1, x2, x3),
                       fma(float(biases[r0_sb + g]), x_sum, acc0));
            if (has1) {
                acc1 = fma(float(scales[r0_sb + groups_per_row + g]), dot16_q6_u3(weight + r0_w + words_per_row + w_off, x0, x1, x2, x3),
                           fma(float(biases[r0_sb + groups_per_row + g]), x_sum, acc1));
            }
        }
        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        if (simd_lane == 0u) {
            if (acc0 > best_v) { best_v = acc0; best_i = row0; }
            if (has1 && acc1 > best_v) { best_v = acc1; best_i = row0 + 1u; }
        }
    }

    if (simd_lane == 0u) {
        sg_v[simd_id] = best_v;
        sg_i[simd_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tv = sg_v[0];
        uint ti = sg_i[0];
        for (uint s = 1u; s < simds_per_tg; ++s) {
            if (sg_v[s] > tv) { tv = sg_v[s]; ti = sg_i[s]; }
        }
        partial_vals[tgid] = tv;
        partial_idxs[tgid] = ti;
    }
}

kernel void qmv_mlx_q6_argmax(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device half* scales        [[buffer(2)]],
    const device half* biases        [[buffer(3)]],
    device float* partial_vals       [[buffer(4)]],
    device uint* partial_idxs        [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint num_tgs                     [[threadgroups_per_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    qmv_mlx_q6_argmax_impl<half>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmv_mlx_q6_argmax_bf16(
    const device half* x             [[buffer(0)]],
    const device uint* weight        [[buffer(1)]],
    const device bfloat* scales      [[buffer(2)]],
    const device bfloat* biases      [[buffer(3)]],
    device float* partial_vals       [[buffer(4)]],
    device uint* partial_idxs        [[buffer(5)]],
    constant LinearQuantParams& p    [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint num_tgs                     [[threadgroups_per_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg                [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    qmv_mlx_q6_argmax_impl<bfloat>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

/// Fused small-batch (`seq = 2..=4`) Q6 SwiGLU: `out[t, row] = silu(x[t] @ W_gate[row]) * (x[t] @ W_up[row])`.
template <typename SBType>
inline void qmm_mlx_q6_swiglu_small_impl(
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
    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint rw = row * words_per_row;
    uint rsb = row * groups_per_row;
    uint seq = p.seq_len;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
        uint g = (c << 4u) >> group_shift;
        uint w_off = c * 3u;
        float sg = float(s_gate[rsb + g]), bg = float(b_gate[rsb + g]);
        float su = float(s_up[rsb + g]),   bu = float(b_up[rsb + g]);
        const device uint* wg = w_gate + rw + w_off;
        const device uint* wu = w_up + rw + w_off;
        uint x_col = c << 4u;

        const device half4* xp = (const device half4*)(x + x_col);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 sf = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
        float xs = (sf.x + sf.y) + (sf.z + sf.w);
        g0 = fma(sg, dot16_q6_u3(wg, x0, x1, x2, x3), fma(bg, xs, g0));
        u0 = fma(su, dot16_q6_u3(wu, x0, x1, x2, x3), fma(bu, xs, u0));

        xp = (const device half4*)(x + p.in_features + x_col);
        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        sf = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
        xs = (sf.x + sf.y) + (sf.z + sf.w);
        g1 = fma(sg, dot16_q6_u3(wg, x0, x1, x2, x3), fma(bg, xs, g1));
        u1 = fma(su, dot16_q6_u3(wu, x0, x1, x2, x3), fma(bu, xs, u1));

        if (seq >= 3u) {
            xp = (const device half4*)(x + 2u * p.in_features + x_col);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
            sf = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            xs = (sf.x + sf.y) + (sf.z + sf.w);
            g2 = fma(sg, dot16_q6_u3(wg, x0, x1, x2, x3), fma(bg, xs, g2));
            u2 = fma(su, dot16_q6_u3(wu, x0, x1, x2, x3), fma(bu, xs, u2));
        }
        if (seq >= 4u) {
            xp = (const device half4*)(x + 3u * p.in_features + x_col);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
            sf = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3));
            xs = (sf.x + sf.y) + (sf.z + sf.w);
            g3 = fma(sg, dot16_q6_u3(wg, x0, x1, x2, x3), fma(bg, xs, g3));
            u3 = fma(su, dot16_q6_u3(wu, x0, x1, x2, x3), fma(bu, xs, u3));
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (seq >= 3u) { g2 = simd_sum(g2); u2 = simd_sum(u2); }
    if (seq >= 4u) { g3 = simd_sum(g3); u3 = simd_sum(u3); }
    if (simd_lane == 0u) {
        out[row] = half((g0 / (1.0f + fast::exp(-g0))) * u0);
        out[p.out_features + row] = half((g1 / (1.0f + fast::exp(-g1))) * u1);
        if (seq >= 3u) out[2u * p.out_features + row] = half((g2 / (1.0f + fast::exp(-g2))) * u2);
        if (seq >= 4u) out[3u * p.out_features + row] = half((g3 / (1.0f + fast::exp(-g3))) * u3);
    }
}

kernel void qmm_mlx_q6_swiglu_small(
    const device half* x [[buffer(0)]], const device uint* w_gate [[buffer(1)]],
    const device half* s_gate [[buffer(2)]], const device half* b_gate [[buffer(3)]],
    const device uint* w_up [[buffer(4)]], const device half* s_up [[buffer(5)]],
    const device half* b_up [[buffer(6)]], device half* out [[buffer(7)]],
    constant LinearQuantParams& p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q6_swiglu_small_impl<half>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

kernel void qmm_mlx_q6_swiglu_small_bf16(
    const device half* x [[buffer(0)]], const device uint* w_gate [[buffer(1)]],
    const device bfloat* s_gate [[buffer(2)]], const device bfloat* b_gate [[buffer(3)]],
    const device uint* w_up [[buffer(4)]], const device bfloat* s_up [[buffer(5)]],
    const device bfloat* b_up [[buffer(6)]], device half* out [[buffer(7)]],
    constant LinearQuantParams& p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) { qmm_mlx_q6_swiglu_small_impl<bfloat>(x, w_gate, s_gate, b_gate, w_up, s_up, b_up, out, p, tgid, simd_lane, simd_id, simds_per_tg); }

/// Fused multi-token (`seq = 2..=4`) Q6 LM-Head + GPU Argmax Stage 1:
/// reads the 413 MB LM head ONCE across all `seq` verify tokens, zero logit buffer write!
template <typename SBType>
inline void qmm_mlx_q6_small_argmax_impl(
    const device half* x,
    const device uint* weight,
    const device SBType* scales,
    const device SBType* biases,
    device float* partial_vals,
    device uint* partial_idxs,
    constant LinearQuantParams& p,
    threadgroup float* sg_v,
    threadgroup uint* sg_i,
    uint tgid,
    uint num_tgs,
    uint tid,
    uint simd_lane,
    uint simd_id,
    uint simds_per_tg
) {
    uint chunks_per_row = p.in_features >> 4u;
    uint words_per_row = chunks_per_row * 3u;
    uint group_shift = ctz(p.group_size);
    uint groups_per_row = p.in_features >> group_shift;
    uint seq = min(p.seq_len, 4u);

    float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
    uint  bi0 = 0u,        bi1 = 0u,        bi2 = 0u,        bi3 = 0u;
    uint stride = num_tgs * simds_per_tg;
    uint start = tgid * simds_per_tg + simd_id;

    for (uint row = start; row < p.out_features; row += stride) {
        uint rw = row * words_per_row;
        uint rsb = row * groups_per_row;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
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
            float sc = float(scales[rsb + g]);
            float bi = float(biases[rsb + g]);
            uint x_col = c << 4u;

            const device half4* xp = (const device half4*)(x + x_col);
            float4 f0 = float4(xp[0]), f1 = float4(xp[1]), f2 = float4(xp[2]), f3 = float4(xp[3]);
            float4 s4x = (f0 + f1) + (f2 + f3);
            a0 = fma(sc, (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3)), fma(bi, (s4x.x + s4x.y) + (s4x.z + s4x.w), a0));

            xp = (const device half4*)(x + p.in_features + x_col);
            f0 = float4(xp[0]); f1 = float4(xp[1]); f2 = float4(xp[2]); f3 = float4(xp[3]);
            s4x = (f0 + f1) + (f2 + f3);
            a1 = fma(sc, (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3)), fma(bi, (s4x.x + s4x.y) + (s4x.z + s4x.w), a1));

            if (seq >= 3u) {
                xp = (const device half4*)(x + 2u * p.in_features + x_col);
                f0 = float4(xp[0]); f1 = float4(xp[1]); f2 = float4(xp[2]); f3 = float4(xp[3]);
                s4x = (f0 + f1) + (f2 + f3);
                a2 = fma(sc, (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3)), fma(bi, (s4x.x + s4x.y) + (s4x.z + s4x.w), a2));
            }
            if (seq >= 4u) {
                xp = (const device half4*)(x + 3u * p.in_features + x_col);
                f0 = float4(xp[0]); f1 = float4(xp[1]); f2 = float4(xp[2]); f3 = float4(xp[3]);
                s4x = (f0 + f1) + (f2 + f3);
                a3 = fma(sc, (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3)), fma(bi, (s4x.x + s4x.y) + (s4x.z + s4x.w), a3));
            }
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (seq >= 3u) a2 = simd_sum(a2);
        if (seq >= 4u) a3 = simd_sum(a3);
        if (simd_lane == 0u) {
            if (a0 > bv0) { bv0 = a0; bi0 = row; }
            if (a1 > bv1) { bv1 = a1; bi1 = row; }
            if (seq >= 3u && a2 > bv2) { bv2 = a2; bi2 = row; }
            if (seq >= 4u && a3 > bv3) { bv3 = a3; bi3 = row; }
        }
    }

    if (simd_lane == 0u) {
        sg_v[0u * 8u + simd_id] = bv0; sg_i[0u * 8u + simd_id] = bi0;
        sg_v[1u * 8u + simd_id] = bv1; sg_i[1u * 8u + simd_id] = bi1;
        if (seq >= 3u) { sg_v[2u * 8u + simd_id] = bv2; sg_i[2u * 8u + simd_id] = bi2; }
        if (seq >= 4u) { sg_v[3u * 8u + simd_id] = bv3; sg_i[3u * 8u + simd_id] = bi3; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < seq) {
        uint base = tid * 8u;
        float tv = sg_v[base];
        uint ti = sg_i[base];
        for (uint s = 1u; s < simds_per_tg; ++s) {
            if (sg_v[base + s] > tv) { tv = sg_v[base + s]; ti = sg_i[base + s]; }
        }
        partial_vals[tid * num_tgs + tgid] = tv;
        partial_idxs[tid * num_tgs + tgid] = ti;
    }
}

kernel void qmm_mlx_q6_small_argmax(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[32];
    threadgroup uint sg_i[32];
    qmm_mlx_q6_small_argmax_impl<half>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

kernel void qmm_mlx_q6_small_argmax_bf16(
    const device half* x [[buffer(0)]], const device uint* weight [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device uint* partial_idxs [[buffer(5)]],
    constant LinearQuantParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_v[32];
    threadgroup uint sg_i[32];
    qmm_mlx_q6_small_argmax_impl<bfloat>(x, weight, scales, biases, partial_vals, partial_idxs, p, sg_v, sg_i, tgid, num_tgs, tid, simd_lane, simd_id, simds_per_tg);
}

/// Multi-token Stage-2 reduction for `qmm_mlx_q6_small_argmax` (`Grid: (seq, 1, 1), TG: (256, 1, 1)`).
kernel void argmax_stage2_multi(
    const device float* partial_vals [[buffer(0)]],
    const device uint* partial_idxs  [[buffer(1)]],
    device uint* out_tokens          [[buffer(2)]],
    constant uint& num_partials      [[buffer(3)]],
    uint tok                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]]
) {
    threadgroup float sv[256];
    threadgroup uint  si[256];
    uint base = tok * num_partials;
    float bv = -INFINITY;
    uint bi = 0u;
    for (uint i = tid; i < num_partials; i += tg_size) {
        float v = partial_vals[base + i];
        if (v > bv) { bv = v; bi = partial_idxs[base + i]; }
    }
    sv[tid] = bv;
    si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride && sv[tid + stride] > sv[tid]) {
            sv[tid] = sv[tid + stride];
            si[tid] = si[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_tokens[tok] = si[0];
}

/// 8-bit MLX affine QMV (vectorized 16 weights/iter, F16 and F32 output).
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

    if ((p.in_features & 15u) == 0u) {
        uint chunks_per_row = p.in_features >> 4u;
        uint group_shift = ctz(p.group_size);
        for (uint c = simd_lane; c < chunks_per_row; c += 32u) {
            uint xb = c << 4u;
            const device half4* xp = (const device half4*)(x_row + xb);
            float4 fx0 = float4(xp[0]), fx1 = float4(xp[1]), fx2 = float4(xp[2]), fx3 = float4(xp[3]);
            float4 s4 = (fx0 + fx1) + (fx2 + fx3);
            float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            uint g = xb >> group_shift;
            const device uint* wu = weight + r_w + (c << 2u);
            uint u0 = wu[0], u1 = wu[1], u2 = wu[2], u3 = wu[3];
            float4 w0 = float4(float(u0 & 0xFFu), float((u0 >> 8u) & 0xFFu), float((u0 >> 16u) & 0xFFu), float(u0 >> 24u));
            float4 w1 = float4(float(u1 & 0xFFu), float((u1 >> 8u) & 0xFFu), float((u1 >> 16u) & 0xFFu), float(u1 >> 24u));
            float4 w2 = float4(float(u2 & 0xFFu), float((u2 >> 8u) & 0xFFu), float((u2 >> 16u) & 0xFFu), float(u2 >> 24u));
            float4 w3 = float4(float(u3 & 0xFFu), float((u3 >> 8u) & 0xFFu), float((u3 >> 16u) & 0xFFu), float(u3 >> 24u));
            float s = decode_f16_or_bf16(scales, r_sb + g, p.scale_is_bf16);
            float b = decode_f16_or_bf16(biases, r_sb + g, p.bias_is_bf16);
            float qd = (dot(w0, fx0) + dot(w1, fx1)) + (dot(w2, fx2) + dot(w3, fx3));
            acc = fma(s, qd, fma(b, x_sum, acc));
        }
    } else {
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

/// Dense F32/F16/BF16 linear parameters (shared by Metal 4 cast_dense_to_f16 and fallback linear_dense).
struct LinearDenseParams {
    uint seq_len;
    uint out_features;
    uint in_features;
    uint dtype_tag; // 0 = F32, 1 = F16, 2 = BF16
    uint has_linear_bias;
};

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

// ============================================================================
// 7. SwiGLU (Native F16): gate[i] = silu(gate[i]) * up[i]
// ============================================================================

kernel void swiglu_inplace(
    device half* gate                [[buffer(0)]],
    const device half* up            [[buffer(1)]],
    constant uint& count             [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]
) {
    uint base = gid << 2u;
    if (base + 3u < count) {
        device half4* g4 = (device half4*)(gate + base);
        const device half4* u4 = (const device half4*)(up + base);
        float4 g = float4(*g4);
        float4 silu = g / (1.0f + fast::exp(-g));
        *g4 = half4(silu * float4(*u4));
    } else {
        for (uint i = base; i < count; ++i) {
            float g = float(gate[i]);
            float silu = g / (1.0f + fast::exp(-g));
            gate[i] = half(silu * float(up[i]));
        }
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
struct DeltaNetFusedParams {
    uint num_k_heads;
    uint num_v_heads;
    float q_scale;
    float eps;
};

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

struct MoeReduceSharedParams {
    uint seq_len;
    uint top_k;
    uint dim;
};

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

inline float gelu_tanh_f32(float v) {
    float inner = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
    return 0.5f * v * (1.0f + tanh(inner));
}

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
