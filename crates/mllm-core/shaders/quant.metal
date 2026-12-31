#include "common.h"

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

