#include "common.h"

// ============================================================================
// Quantized KV Cache Kernels: Q8_0 (group=32, 1.88x) & Q4_0 (group=32, 3.20x)
//
// Layout for [n_kv_heads, max_seq_len, head_dim] where head_dim % 32 == 0:
//   - groups_per_vec = head_dim / 32
//   - Q8_0:
//       data   : int8_t[n_kv_heads * max_seq_len * head_dim]
//       scales : half  [n_kv_heads * max_seq_len * groups_per_vec]
//       dequant(x) = float(data[i]) * float(scales[g])
//   - Q4_0 (affine per group=32):
//       data   : uint8_t[n_kv_heads * max_seq_len * (head_dim / 2)]  (lo nibble = even, hi = odd)
//       scales : half   [n_kv_heads * max_seq_len * groups_per_vec]
//       biases : half   [n_kv_heads * max_seq_len * groups_per_vec]
//       dequant(x) = float(q4) * float(scales[g]) + float(biases[g])
// ============================================================================

struct KvQuantParams {
    uint n_kv_heads;
    uint max_seq_len;
    uint head_dim;
    uint start_pos;
    uint seq_len;
};

struct SdpaKvQuantParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint max_seq_len;
    float scale;
};

// One simdgroup (32 threads) per 32-element group!
// Grid: (groups_per_vec, seq_len, n_kv_heads), Threads: (32, 1, 1)
kernel void kv_quantize_q8_0(
    const device half* src        [[buffer(0)]],
    device char* dst_q            [[buffer(1)]],
    device half* dst_scales       [[buffer(2)]],
    constant KvQuantParams& p     [[buffer(3)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint g = tgid.x;
    uint s = tgid.y;
    uint kh = tgid.z;
    if (s >= p.seq_len || kh >= p.n_kv_heads) return;

    uint pos = p.start_pos + s;
    uint groups_per_vec = p.head_dim >> 5u;
    uint vec_base = (kh * p.max_seq_len + pos) * p.head_dim;
    uint idx = vec_base + (g << 5u) + lane;

    float v = float(src[idx]);
    float max_abs = simd_max(fabs(v));
    float scale = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
    float inv_scale = (max_abs > 1e-8f) ? (127.0f / max_abs) : 0.0f;

    int q = int(rint(clamp(v * inv_scale, -127.0f, 127.0f)));
    dst_q[idx] = char(q);
    if (lane == 0u) {
        dst_scales[(kh * p.max_seq_len + pos) * groups_per_vec + g] = half(scale);
    }
}

kernel void kv_dequantize_q8_0(
    const device char* src_q      [[buffer(0)]],
    const device half* src_scales [[buffer(1)]],
    device half* dst              [[buffer(2)]],
    constant KvQuantParams& p     [[buffer(3)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint g = tgid.x;
    uint s = tgid.y;
    uint kh = tgid.z;
    if (s >= p.seq_len || kh >= p.n_kv_heads) return;

    uint pos = p.start_pos + s;
    uint groups_per_vec = p.head_dim >> 5u;
    uint vec_base = (kh * p.max_seq_len + pos) * p.head_dim;
    uint idx = vec_base + (g << 5u) + lane;

    float sc = float(src_scales[(kh * p.max_seq_len + pos) * groups_per_vec + g]);
    dst[idx] = half(float(src_q[idx]) * sc);
}

// One simdgroup (32 threads) per 32-element group!
// Grid: (groups_per_vec, seq_len, n_kv_heads), Threads: (32, 1, 1)
kernel void kv_quantize_q4_0(
    const device half* src        [[buffer(0)]],
    device uchar* dst_q           [[buffer(1)]],
    device half* dst_scales       [[buffer(2)]],
    device half* dst_biases       [[buffer(3)]],
    constant KvQuantParams& p     [[buffer(4)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint g = tgid.x;
    uint s = tgid.y;
    uint kh = tgid.z;
    if (s >= p.seq_len || kh >= p.n_kv_heads) return;

    uint pos = p.start_pos + s;
    uint groups_per_vec = p.head_dim >> 5u;
    uint vec_base = (kh * p.max_seq_len + pos) * p.head_dim;
    uint idx = vec_base + (g << 5u) + lane;

    float v = float(src[idx]);
    float vmin = simd_min(v);
    float vmax = simd_max(v);
    float span = vmax - vmin;
    float scale = (span > 1e-8f) ? (span / 15.0f) : 1.0f;
    float inv_scale = (span > 1e-8f) ? (15.0f / span) : 0.0f;

    uint q = uint(rint(clamp((v - vmin) * inv_scale, 0.0f, 15.0f)));
    uint q_partner = simd_shuffle_xor(q, 1u);

    if ((lane & 1u) == 0u) {
        uint packed_base = (kh * p.max_seq_len + pos) * (p.head_dim >> 1u);
        uint byte_idx = packed_base + (g << 4u) + (lane >> 1u);
        dst_q[byte_idx] = uchar((q & 0xFu) | ((q_partner & 0xFu) << 4u));
    }
    if (lane == 0u) {
        uint sb_idx = (kh * p.max_seq_len + pos) * groups_per_vec + g;
        dst_scales[sb_idx] = half(scale);
        dst_biases[sb_idx] = half(vmin);
    }
}

kernel void kv_dequantize_q4_0(
    const device uchar* src_q     [[buffer(0)]],
    const device half* src_scales [[buffer(1)]],
    const device half* src_biases [[buffer(2)]],
    device half* dst              [[buffer(3)]],
    constant KvQuantParams& p     [[buffer(4)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint g = tgid.x;
    uint s = tgid.y;
    uint kh = tgid.z;
    if (s >= p.seq_len || kh >= p.n_kv_heads) return;

    uint pos = p.start_pos + s;
    uint groups_per_vec = p.head_dim >> 5u;
    uint packed_base = (kh * p.max_seq_len + pos) * (p.head_dim >> 1u);
    uint sb_idx = (kh * p.max_seq_len + pos) * groups_per_vec + g;

    uchar packed = src_q[packed_base + (g << 4u) + (lane >> 1u)];
    uint q = ((lane & 1u) == 0u) ? (packed & 0xFu) : ((packed >> 4u) & 0xFu);

    float sc = float(src_scales[sb_idx]);
    float bi = float(src_biases[sb_idx]);
    uint vec_base = (kh * p.max_seq_len + pos) * p.head_dim;
    dst[vec_base + (g << 5u) + lane] = half(float(q) * sc + bi);
}

// ============================================================================
// Fused Direct Decode SDPA over Q8_0 KV Cache (1 threadgroup = 1 query head, 256 threads)
// Online softmax in FP32 with on-the-fly Q8_0 dequantization (no F16 KV materialization).
// ============================================================================
kernel void sdpa_decode_kv_q8_0(
    const device half* q           [[buffer(0)]],
    const device char* k_q         [[buffer(1)]],
    const device half* k_scales    [[buffer(2)]],
    const device char* v_q         [[buffer(3)]],
    const device half* v_scales    [[buffer(4)]],
    device half* out               [[buffer(5)]],
    constant SdpaKvQuantParams& p  [[buffer(6)]],
    uint head                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]]
) {
    if (head >= p.n_heads) return;
    uint gqa = p.n_heads / p.n_kv_heads;
    uint kh = head / gqa;
    uint kv_len = p.start_pos + 1u;
    uint hd = p.head_dim;
    uint groups_per_vec = hd >> 5u;

    const device half* q_ptr = q + head * hd;
    uint kv_head_base = kh * p.max_seq_len;

    // Load Q into threadgroup memory (up to head_dim=512).
    threadgroup float q_sh[512];
    for (uint d = tid; d < hd; d += 256u) {
        q_sh[d] = float(q_ptr[d]) * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 simdgroups (256 threads): each simdgroup processes a strided subset of KV positions.
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_acc[16]; // supports head_dim up to 512 (16 * 32 = 512)
    uint elems_per_lane = hd >> 5u;
    for (uint e = 0u; e < elems_per_lane; e++) {
        o_acc[e] = 0.0f;
    }

    for (uint t = simd_id; t < kv_len; t += 8u) {
        uint vec_off = (kv_head_base + t) * hd;
        uint sb_off = (kv_head_base + t) * groups_per_vec;

        float dot_val = 0.0f;
        for (uint g = 0u; g < groups_per_vec; g++) {
            float ks = float(k_scales[sb_off + g]);
            uint d = (g << 5u) + simd_lane;
            float kv = float(k_q[vec_off + d]) * ks;
            dot_val += q_sh[d] * kv;
        }
        float score = simd_sum(dot_val);

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float beta = exp(score - m_new);
        l_i = l_i * alpha + beta;

        for (uint g = 0u; g < groups_per_vec; g++) {
            float vs = float(v_scales[sb_off + g]);
            uint d = (g << 5u) + simd_lane;
            float vv = float(v_q[vec_off + d]) * vs;
            o_acc[g] = o_acc[g] * alpha + beta * vv;
        }
        m_i = m_new;
    }

    // Reduce across 8 simdgroups via threadgroup memory.
    threadgroup float m_sh[8];
    threadgroup float l_sh[8];
    threadgroup float o_sh[8 * 512];
    if (simd_lane == 0u) {
        m_sh[simd_id] = m_i;
        l_sh[simd_id] = l_i;
    }
    for (uint g = 0u; g < elems_per_lane; g++) {
        o_sh[simd_id * hd + (g << 5u) + simd_lane] = o_acc[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = tid; d < hd; d += 256u) {
        float m_max = -INFINITY;
        for (uint sg = 0u; sg < 8u; sg++) {
            m_max = max(m_max, m_sh[sg]);
        }
        float l_tot = 0.0f;
        float o_tot = 0.0f;
        for (uint sg = 0u; sg < 8u; sg++) {
            if (l_sh[sg] > 0.0f) {
                float w = exp(m_sh[sg] - m_max);
                l_tot += l_sh[sg] * w;
                o_tot += o_sh[sg * hd + d] * w;
            }
        }
        out[head * hd + d] = half((l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f);
    }
}

// ============================================================================
// Fused Direct Decode SDPA over Q4_0 KV Cache (1 threadgroup = 1 query head, 256 threads)
// ============================================================================
kernel void sdpa_decode_kv_q4_0(
    const device half* q           [[buffer(0)]],
    const device uchar* k_q        [[buffer(1)]],
    const device half* k_scales    [[buffer(2)]],
    const device half* k_biases    [[buffer(3)]],
    const device uchar* v_q        [[buffer(4)]],
    const device half* v_scales    [[buffer(5)]],
    const device half* v_biases    [[buffer(6)]],
    device half* out               [[buffer(7)]],
    constant SdpaKvQuantParams& p  [[buffer(8)]],
    uint head                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]]
) {
    if (head >= p.n_heads) return;
    uint gqa = p.n_heads / p.n_kv_heads;
    uint kh = head / gqa;
    uint kv_len = p.start_pos + 1u;
    uint hd = p.head_dim;
    uint groups_per_vec = hd >> 5u;
    uint packed_hd = hd >> 1u;

    const device half* q_ptr = q + head * hd;
    uint kv_head_base = kh * p.max_seq_len;

    threadgroup float q_sh[512];
    for (uint d = tid; d < hd; d += 256u) {
        q_sh[d] = float(q_ptr[d]) * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_acc[16];
    uint elems_per_lane = hd >> 5u;
    for (uint e = 0u; e < elems_per_lane; e++) {
        o_acc[e] = 0.0f;
    }

    for (uint t = simd_id; t < kv_len; t += 8u) {
        uint packed_off = (kv_head_base + t) * packed_hd;
        uint sb_off = (kv_head_base + t) * groups_per_vec;

        float dot_val = 0.0f;
        for (uint g = 0u; g < groups_per_vec; g++) {
            float ks = float(k_scales[sb_off + g]);
            float kb = float(k_biases[sb_off + g]);
            uchar pk = k_q[packed_off + (g << 4u) + (simd_lane >> 1u)];
            uint qk = ((simd_lane & 1u) == 0u) ? (pk & 0xFu) : ((pk >> 4u) & 0xFu);
            uint d = (g << 5u) + simd_lane;
            float kv = float(qk) * ks + kb;
            dot_val += q_sh[d] * kv;
        }
        float score = simd_sum(dot_val);

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float beta = exp(score - m_new);
        l_i = l_i * alpha + beta;

        for (uint g = 0u; g < groups_per_vec; g++) {
            float vs = float(v_scales[sb_off + g]);
            float vb = float(v_biases[sb_off + g]);
            uchar pv = v_q[packed_off + (g << 4u) + (simd_lane >> 1u)];
            uint qv = ((simd_lane & 1u) == 0u) ? (pv & 0xFu) : ((pv >> 4u) & 0xFu);
            float vv = float(qv) * vs + vb;
            o_acc[g] = o_acc[g] * alpha + beta * vv;
        }
        m_i = m_new;
    }

    threadgroup float m_sh[8];
    threadgroup float l_sh[8];
    threadgroup float o_sh[8 * 512];
    if (simd_lane == 0u) {
        m_sh[simd_id] = m_i;
        l_sh[simd_id] = l_i;
    }
    for (uint g = 0u; g < elems_per_lane; g++) {
        o_sh[simd_id * hd + (g << 5u) + simd_lane] = o_acc[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = tid; d < hd; d += 256u) {
        float m_max = -INFINITY;
        for (uint sg = 0u; sg < 8u; sg++) {
            m_max = max(m_max, m_sh[sg]);
        }
        float l_tot = 0.0f;
        float o_tot = 0.0f;
        for (uint sg = 0u; sg < 8u; sg++) {
            if (l_sh[sg] > 0.0f) {
                float w = exp(m_sh[sg] - m_max);
                l_tot += l_sh[sg] * w;
                o_tot += o_sh[sg * hd + d] * w;
            }
        }
        out[head * hd + d] = half((l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f);
    }
}
