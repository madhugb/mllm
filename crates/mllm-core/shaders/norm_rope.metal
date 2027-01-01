#include "common.h"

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

struct FusedQkNormRopeParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint seq_len;
    uint max_seq_len;
    float eps;
};

// Fused Per-Head QK-RMSNorm + RoPE + KV Cache Write (1 simdgroup per (head, token), head_dim == 128).
// Cuts 3 serial dispatches + 2 barriers (q_norm, k_norm, rope_qk_and_kv_write) -> 1 dispatch!
kernel void qk_norm_rope_kv_write_d128(
    device half* q_io                 [[buffer(0)]],
    const device half* k_in           [[buffer(1)]],
    const device half* v_in           [[buffer(2)]],
    const device float* q_norm_w      [[buffer(3)]],
    const device float* k_norm_w      [[buffer(4)]],
    device half* k_cache              [[buffer(5)]],
    device half* v_cache              [[buffer(6)]],
    const device float* inv_freq      [[buffer(7)]],
    constant FusedQkNormRopeParams& p [[buffer(8)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= (p.n_heads + p.n_kv_heads) || t >= p.seq_len) return;

    uint pos = p.start_pos + t;
    uint i0 = lane;
    uint i1 = lane + 32u;

    float ang0 = float(pos) * inv_freq[i0];
    float ang1 = float(pos) * inv_freq[i1];
    float c0 = cos(ang0), s0 = sin(ang0);
    float c1 = cos(ang1), s1 = sin(ang1);

    if (h < p.n_heads) {
        uint base = (t * p.n_heads + h) * 128u;
        float x0a = float(q_io[base + i0]);
        float x1a = float(q_io[base + i0 + 64u]);
        float x0b = float(q_io[base + i1]);
        float x1b = float(q_io[base + i1 + 64u]);
        float ss = simd_sum(fma(x0a, x0a, fma(x1a, x1a, fma(x0b, x0b, x1b * x1b))));
        float inv_rms = rsqrt(ss * (1.0f / 128.0f) + p.eps);

        x0a *= inv_rms * q_norm_w[i0];
        x1a *= inv_rms * q_norm_w[i0 + 64u];
        x0b *= inv_rms * q_norm_w[i1];
        x1b *= inv_rms * q_norm_w[i1 + 64u];

        q_io[base + i0]        = half(x0a * c0 - x1a * s0);
        q_io[base + i0 + 64u]  = half(x1a * c0 + x0a * s0);
        q_io[base + i1]        = half(x0b * c1 - x1b * s1);
        q_io[base + i1 + 64u]  = half(x1b * c1 + x0b * s1);
    } else {
        uint kh = h - p.n_heads;
        uint src_base = (t * p.n_kv_heads + kh) * 128u;
        float k0a = float(k_in[src_base + i0]);
        float k1a = float(k_in[src_base + i0 + 64u]);
        float k0b = float(k_in[src_base + i1]);
        float k1b = float(k_in[src_base + i1 + 64u]);
        float ss = simd_sum(fma(k0a, k0a, fma(k1a, k1a, fma(k0b, k0b, k1b * k1b))));
        float inv_rms = rsqrt(ss * (1.0f / 128.0f) + p.eps);

        k0a *= inv_rms * k_norm_w[i0];
        k1a *= inv_rms * k_norm_w[i0 + 64u];
        k0b *= inv_rms * k_norm_w[i1];
        k1b *= inv_rms * k_norm_w[i1 + 64u];

        uint dst_base = (kh * p.max_seq_len + pos) * 128u;
        k_cache[dst_base + i0]       = half(k0a * c0 - k1a * s0);
        k_cache[dst_base + i0 + 64u] = half(k1a * c0 + k0a * s0);
        k_cache[dst_base + i1]       = half(k0b * c1 - k1b * s1);
        k_cache[dst_base + i1 + 64u] = half(k1b * c1 + k0b * s1);

        v_cache[dst_base + i0]       = v_in[src_base + i0];
        v_cache[dst_base + i0 + 64u] = v_in[src_base + i0 + 64u];
        v_cache[dst_base + i1]       = v_in[src_base + i1];
        v_cache[dst_base + i1 + 64u] = v_in[src_base + i1 + 64u];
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

