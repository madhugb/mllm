use std::collections::HashMap;

use super::*;
use crate::cpu_ops;
use crate::dtype::DType;
use crate::tensor::{QuantizedTensor, Tensor, WeightMatrix};
use half::f16;
use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

fn make_q4_weight(out_features: usize, in_features: usize, group_size: usize) -> WeightMatrix {
    let words_per_row = in_features / 8;
    let groups_per_row = in_features / group_size;
    let mut packed = Vec::with_capacity(out_features * words_per_row);
    for r in 0..out_features {
        for w in 0..words_per_row {
            let mut word = 0u32;
            for k in 0..8 {
                let q = ((r * 13 + w * 7 + k * 5) % 16) as u32;
                word |= q << (k * 4);
            }
            packed.push(word);
        }
    }
    let weight = Tensor::from_u32(&packed, vec![out_features, words_per_row]).unwrap();
    let mut s_bytes = Vec::with_capacity(out_features * groups_per_row * 2);
    let mut b_bytes = Vec::with_capacity(out_features * groups_per_row * 2);
    for i in 0..out_features * groups_per_row {
        let s = 0.05 + ((i % 7) as f32) * 0.03;
        let b = -0.25 + ((i % 5) as f32) * 0.1;
        s_bytes.extend_from_slice(&f16::from_f32(s).to_le_bytes());
        b_bytes.extend_from_slice(&f16::from_f32(b).to_le_bytes());
    }
    let scales = Tensor::from_bytes(s_bytes, vec![out_features, groups_per_row], DType::F16).unwrap();
    let biases = Tensor::from_bytes(b_bytes, vec![out_features, groups_per_row], DType::F16).unwrap();
    WeightMatrix::Quantized(QuantizedTensor::new(weight, scales, biases, 4, group_size).unwrap())
}

#[test]
fn test_metal_vs_cpu_qmv_and_qmm_parity() {
    let ctx = MetalContext::new().unwrap();
    let out_features = 73; // intentionally non-multiple of 32
    let in_features = 256;
    let group_size = 64;
    let wm = make_q4_weight(out_features, in_features, group_size);
    let mut cache = HashMap::new();
    let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();

    let bias: Vec<f32> = (0..out_features).map(|i| (i as f32) * 0.01 - 0.3).collect();
    let m_bias = ctx.from_f32_slice(&bias).unwrap();

    // Test decode (seq_len=1 -> qmv_mlx_q4), speculative verify (seq_len=6 -> qmv_mlx_q4_batched),
    // edge prefill (seq_len=19), and multi-tile prefill (seq_len=133 -> full 128-row + edge tile)
    for seq_len in [1usize, 6usize, 19usize, 133usize] {
        let x: Vec<f32> = (0..seq_len * in_features)
            .map(|i| ((i as f32) * 0.073).sin() * 0.5)
            .collect();
        let mut y_cpu = vec![0.0f32; seq_len * out_features];
        cpu_ops::linear(&x, seq_len, &wm, Some(&bias), &mut y_cpu).unwrap();

        let m_x = ctx.from_f16_of_f32_slice(&x).unwrap();
        let m_y = ctx.alloc_f16(seq_len * out_features).unwrap();
        let batch = ctx.begin_batch().unwrap();
        batch.encode_linear(&m_x, seq_len, &m_wm, Some(&m_bias), &m_y);
        batch.commit_and_wait();

        let y_gpu = m_y.to_f32_vec_from_f16();
        let max_err = y_cpu
            .iter()
            .zip(y_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 2e-2,
            "seq_len={seq_len} q4 linear parity failed: max_err={max_err}"
        );

        if seq_len >= 128 {
            // Test chunked two-stage dequant+gemm_f16_m4 BOTH with bias (cT path)
            // and without bias (direct op.run(tA, tB, tC) fast path), with multi-chunk N!
            let dq_buf = ctx.alloc_f16(64 * in_features).unwrap();
            let m_y2 = ctx.alloc_f16(seq_len * out_features).unwrap();
            let batch2 = ctx.begin_batch().unwrap();
            batch2.encode_linear_with_scratch(&m_x, seq_len, &m_wm, Some(&m_bias), &m_y2, Some(&dq_buf));
            batch2.commit_and_wait();
            let y_gpu2 = m_y2.to_f32_vec_from_f16();
            let max_err2 = y_cpu
                .iter()
                .zip(y_gpu2.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err2 < 2e-2,
                "seq_len={seq_len} two-stage (with bias) parity failed: max_err={max_err2}"
            );

            let mut y_cpu_nb = vec![0.0f32; seq_len * out_features];
            cpu_ops::linear(&x, seq_len, &wm, None, &mut y_cpu_nb).unwrap();
            let m_y3 = ctx.alloc_f16(seq_len * out_features).unwrap();
            let batch3 = ctx.begin_batch().unwrap();
            batch3.encode_linear_with_scratch(&m_x, seq_len, &m_wm, None, &m_y3, Some(&dq_buf));
            batch3.commit_and_wait();
            let y_gpu3 = m_y3.to_f32_vec_from_f16();
            let max_err3 = y_cpu_nb
                .iter()
                .zip(y_gpu3.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err3 < 2.5e-2,
                "seq_len={seq_len} two-stage (no-bias direct tC) parity failed: max_err={max_err3}"
            );
        }
    }

    // Test GQA-Grouped Split-KV FlashDecoding parity vs CPU at long context (140 tokens, head_dim=128)
    let n_heads = 8;
    let n_kv_heads = 2;
    let head_dim = 128;
    let ctx_len = 140;
    let max_seq = 256;
    let q_vec: Vec<f32> = (0..n_heads * head_dim).map(|i| ((i as f32) * 0.04).sin()).collect();
    let kc_cpu: Vec<f32> = (0..n_kv_heads * max_seq * head_dim).map(|i| ((i as f32) * 0.017).cos() * 0.5).collect();
    let vc_cpu: Vec<f32> = (0..n_kv_heads * max_seq * head_dim).map(|i| ((i as f32) * 0.023).sin() * 0.5).collect();
    let mut out_cpu = vec![0.0f32; n_heads * head_dim];
    cpu_ops::sdpa_causal(&q_vec, &kc_cpu, &vc_cpu, n_heads, n_kv_heads, head_dim, ctx_len - 1, 1, max_seq, &mut out_cpu).unwrap();

    let kc_f16: Vec<u8> = kc_cpu.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
    let vc_f16: Vec<u8> = vc_cpu.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
    let m_q = ctx.from_f16_of_f32_slice(&q_vec).unwrap();
    let m_kc = ctx.bind_tensor(&Tensor::from_bytes(kc_f16, vec![n_kv_heads, max_seq, head_dim], DType::F16).unwrap(), &mut cache).unwrap();
    let m_vc = ctx.bind_tensor(&Tensor::from_bytes(vc_f16, vec![n_kv_heads, max_seq, head_dim], DType::F16).unwrap(), &mut cache).unwrap();
    let m_pm = ctx.alloc_f32(n_heads * 32).unwrap();
    let m_pl = ctx.alloc_f32(n_heads * 32).unwrap();
    let m_po = ctx.alloc_f32(n_heads * 32 * head_dim).unwrap();
    let m_out = ctx.alloc_f16(n_heads * head_dim).unwrap();

    let batch = ctx.begin_batch().unwrap();
    batch.encode_sdpa_decode_splitkv(&m_q, &m_kc, &m_vc, &m_pm, &m_pl, &m_po, &m_out, n_heads, n_kv_heads, head_dim, ctx_len - 1, max_seq);
    batch.commit_and_wait();

    let split_err = out_cpu.iter().zip(m_out.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(split_err < 3e-3, "gqa splitkv flashdecoding parity failed: max_err={split_err}");

    // Test Metal 4 FlashAttention-2 Prefill parity vs CPU (seq_len=45 non-multiple of 32, head_dim=128)
    let p_seq = 45;
    let q_pre: Vec<f32> = (0..p_seq * n_heads * head_dim).map(|i| ((i as f32) * 0.031).sin() * 0.6).collect();
    let mut out_pre_cpu = vec![0.0f32; p_seq * n_heads * head_dim];
    cpu_ops::sdpa_causal(&q_pre, &kc_cpu, &vc_cpu, n_heads, n_kv_heads, head_dim, 0, p_seq, max_seq, &mut out_pre_cpu).unwrap();

    let m_qpre = ctx.from_f16_of_f32_slice(&q_pre).unwrap();
    let m_opre = ctx.alloc_f16(p_seq * n_heads * head_dim).unwrap();
    let batch = ctx.begin_batch().unwrap();
    batch.encode_sdpa_causal(&m_qpre, &m_kc, &m_vc, &m_opre, n_heads, n_kv_heads, head_dim, 0, p_seq, max_seq);
    batch.commit_and_wait();

    let fa_err = out_pre_cpu.iter().zip(m_opre.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(fa_err < 3e-3, "flash_attn_prefill_m4 parity failed: max_err={fa_err}");
}

#[test]
fn test_metal_vs_cpu_rms_rope_sdpa_swiglu_argmax() {
    let ctx = MetalContext::new().unwrap();

    // 1. RMSNorm + residual (F16 I/O)
    let mut hidden_cpu = vec![0.5f32, -1.2, 2.3, 0.7, -0.4, 1.1, 0.2, -0.8];
    let residual = vec![0.1f32, 0.3, -0.5, 0.2, 0.6, -0.1, 0.4, 0.2];
    let w = vec![1.0f32, 0.9, 1.1, 1.2, 0.8, 1.0, 1.05, 0.95];
    let m_hidden = ctx.from_f16_of_f32_slice(&hidden_cpu).unwrap();
    let m_res = ctx.from_f16_of_f32_slice(&residual).unwrap();
    let m_w = ctx.from_f32_slice(&w).unwrap();
    let m_out = ctx.alloc_f16(8).unwrap();

    cpu_ops::add_inplace(&mut hidden_cpu, &residual).unwrap();
    let mut out_cpu = vec![0.0f32; 8];
    cpu_ops::rms_norm(&hidden_cpu, &w, 1e-6, &mut out_cpu).unwrap();

    let batch = ctx.begin_batch().unwrap();
    batch.encode_rms_norm_residual(&m_hidden, &m_res, &m_w, &m_out, 1, 8, 1e-6);
    batch.commit_and_wait();
    for (a, b) in out_cpu.iter().zip(m_out.to_f32_vec_from_f16().iter()) {
        assert!((a - b).abs() < 3e-3, "rms_norm_residual mismatch: {a} vs {b}");
    }

    // 2. RoPE + KV write + Causal GQA SDPA (head_dim=64, n_heads=4, n_kv_heads=2, seq_len=3)
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 64;
    let seq_len = 3;
    let max_seq_len = 8;
    let inv_freq = cpu_ops::compute_rope_inv_freq(head_dim, 10000.0, None);

    let mut q_cpu: Vec<f32> = (0..seq_len * n_heads * head_dim)
        .map(|i| ((i as f32) * 0.05).sin())
        .collect();
    let mut k_cpu: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();
    let v_cpu: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| ((i as f32) * 0.03).sin())
        .collect();

    let m_q = ctx.from_f16_of_f32_slice(&q_cpu).unwrap();
    let m_k = ctx.from_f16_of_f32_slice(&k_cpu).unwrap();
    let m_v = ctx.from_f16_of_f32_slice(&v_cpu).unwrap();
    let m_inv = ctx.from_f32_slice(&inv_freq).unwrap();
    let m_kc = ctx.alloc_f16(n_kv_heads * max_seq_len * head_dim).unwrap();
    let m_vc = ctx.alloc_f16(n_kv_heads * max_seq_len * head_dim).unwrap();
    let m_attn = ctx.alloc_f16(seq_len * n_heads * head_dim).unwrap();

    cpu_ops::rope_inplace(&mut q_cpu, n_heads, head_dim, 0, seq_len, &inv_freq).unwrap();
    cpu_ops::rope_inplace(&mut k_cpu, n_kv_heads, head_dim, 0, seq_len, &inv_freq).unwrap();
    let mut kc_cpu = vec![0.0f32; n_kv_heads * max_seq_len * head_dim];
    let mut vc_cpu = vec![0.0f32; n_kv_heads * max_seq_len * head_dim];
    for t in 0..seq_len {
        for h in 0..n_kv_heads {
            let s = (t * n_kv_heads + h) * head_dim;
            let d = (h * max_seq_len + t) * head_dim;
            kc_cpu[d..d + head_dim].copy_from_slice(&k_cpu[s..s + head_dim]);
            vc_cpu[d..d + head_dim].copy_from_slice(&v_cpu[s..s + head_dim]);
        }
    }
    let mut attn_cpu = vec![0.0f32; seq_len * n_heads * head_dim];
    cpu_ops::sdpa_causal(
        &q_cpu,
        &kc_cpu,
        &vc_cpu,
        n_heads,
        n_kv_heads,
        head_dim,
        0,
        seq_len,
        max_seq_len,
        &mut attn_cpu,
    )
    .unwrap();

    let batch = ctx.begin_batch().unwrap();
    batch.encode_rope_inplace(&m_q, &m_inv, n_heads, head_dim, 0, seq_len);
    batch.encode_rope_k_and_kv_write(
        &m_k,
        &m_v,
        &m_kc,
        &m_vc,
        &m_inv,
        n_kv_heads,
        head_dim,
        0,
        seq_len,
        max_seq_len,
    );
    batch.barrier();
    batch.encode_sdpa_causal(
        &m_q,
        &m_kc,
        &m_vc,
        &m_attn,
        n_heads,
        n_kv_heads,
        head_dim,
        0,
        seq_len,
        max_seq_len,
    );
    batch.commit_and_wait();

    let max_attn_err = attn_cpu
        .iter()
        .zip(m_attn.to_f32_vec_from_f16().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_attn_err < 3e-3, "sdpa parity failed: max_err={max_attn_err}");

    // 3. Fused qmv_mlx_q4_swiglu parity
    let wg = make_q4_weight(64, 128, 64);
    let wu = make_q4_weight(64, 128, 64);
    let mut cache = HashMap::new();
    let m_wg = ctx.bind_weight_matrix(&wg, &mut cache).unwrap();
    let m_wu = ctx.bind_weight_matrix(&wu, &mut cache).unwrap();
    let x_mlp: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect();
    let mut g_cpu = vec![0.0f32; 64];
    let mut u_cpu = vec![0.0f32; 64];
    cpu_ops::linear(&x_mlp, 1, &wg, None, &mut g_cpu).unwrap();
    cpu_ops::linear(&x_mlp, 1, &wu, None, &mut u_cpu).unwrap();
    cpu_ops::swiglu_inplace(&mut g_cpu, &u_cpu).unwrap();

    let m_xmlp = ctx.from_f16_of_f32_slice(&x_mlp).unwrap();
    let m_swiglu_out = ctx.alloc_f16(64).unwrap();
    let batch = ctx.begin_batch().unwrap();
    assert!(batch.try_encode_qmv_swiglu(&m_xmlp, &m_wg, &m_wu, &m_swiglu_out));
    batch.commit_and_wait();
    let max_swiglu_err = g_cpu
        .iter()
        .zip(m_swiglu_out.to_f32_vec_from_f16().iter())
        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(max_swiglu_err < 5e-3, "qmv_swiglu parity failed: max_rel_err={max_swiglu_err}");

    // 4. Argmax
    let mut logits = vec![-2.0f32; 10000];
    logits[7321] = 12.5;
    let m_logits = ctx.from_f32_slice(&logits).unwrap();
    let m_pvals = ctx.alloc_f32(256).unwrap();
    let m_pidxs = ctx.alloc_u32(256).unwrap();
    let m_tok = ctx.alloc_u32(1).unwrap();
    let batch = ctx.begin_batch().unwrap();
    batch.encode_argmax(&m_logits, &m_pvals, &m_pidxs, &m_tok, logits.len());
    batch.commit_and_wait();
    assert_eq!(m_tok.as_u32_slice()[0], 7321);
}

#[test]
fn test_metal_qwen35_packed_deltanet_moe_gather_and_vision_flash_attn() {
    let ctx = MetalContext::new().unwrap();
    let mut cache = HashMap::new();

    // 1. Packed DeltaNet vs generic DeltaNet parity (seq_len=37, Hk=4, Hv=8, Dk=128, Dv=64)
    {
        let seq = 37usize;
        let hk = 4usize;
        let hv = 8usize;
        let dk = 128usize;
        let dv = 64usize;
        let q: Vec<f32> = (0..seq * hk * dk).map(|i| ((i as f32) * 0.031).sin() * 0.25).collect();
        let k: Vec<f32> = (0..seq * hk * dk).map(|i| ((i as f32) * 0.043).cos() * 0.25).collect();
        let v: Vec<f32> = (0..seq * hv * dv).map(|i| ((i as f32) * 0.029).sin() * 0.3).collect();
        let a_in: Vec<f32> = (0..seq * hv).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
        let b_in: Vec<f32> = (0..seq * hv).map(|i| ((i as f32) * 0.23).cos() * 0.5).collect();
        let a_log: Vec<f32> = (0..hv).map(|i| -1.5 + (i as f32) * 0.1).collect();
        let dt_bias: Vec<f32> = (0..hv).map(|i| 0.2 - (i as f32) * 0.05).collect();

        let mq = ctx.from_f16_of_f32_slice(&q).unwrap();
        let mk = ctx.from_f16_of_f32_slice(&k).unwrap();
        let mv = ctx.from_f16_of_f32_slice(&v).unwrap();
        let ma = ctx.from_f16_of_f32_slice(&a_in).unwrap();
        let mb = ctx.from_f16_of_f32_slice(&b_in).unwrap();
        let mal = ctx.from_f32_slice(&a_log).unwrap();
        let mdt = ctx.from_f32_slice(&dt_bias).unwrap();

        // Run packed kernel (seq=37 > 1)
        let mut st_packed = ctx.alloc_f32(hv * dv * dk).unwrap();
        st_packed.zero_fill();
        let y_packed = ctx.alloc_f16(seq * hv * dv).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_gated_delta_recurrence(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &st_packed, &y_packed, seq, hk, hv, dk, dv);
        b.commit_and_wait();

        // Reference: step token-by-token through generic kernel (seq=1)
        let mut st_ref = ctx.alloc_f32(hv * dv * dk).unwrap();
        st_ref.zero_fill();
        let mut y_ref_all = Vec::with_capacity(seq * hv * dv);
        for t in 0..seq {
            let qt = ctx.from_f16_of_f32_slice(&q[t * hk * dk..(t + 1) * hk * dk]).unwrap();
            let kt = ctx.from_f16_of_f32_slice(&k[t * hk * dk..(t + 1) * hk * dk]).unwrap();
            let vt = ctx.from_f16_of_f32_slice(&v[t * hv * dv..(t + 1) * hv * dv]).unwrap();
            let at = ctx.from_f16_of_f32_slice(&a_in[t * hv..(t + 1) * hv]).unwrap();
            let bt = ctx.from_f16_of_f32_slice(&b_in[t * hv..(t + 1) * hv]).unwrap();
            let yt = ctx.alloc_f16(hv * dv).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_gated_delta_recurrence(&qt, &kt, &vt, &at, &bt, &mal, &mdt, &st_ref, &yt, 1, hk, hv, dk, dv);
            b.commit_and_wait();
            y_ref_all.extend(yt.to_f32_vec_from_f16());
        }

        let y_err = y_ref_all
            .iter()
            .zip(y_packed.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let st_err = st_ref
            .as_f32_slice()
            .iter()
            .zip(st_packed.as_f32_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(y_err < 2e-3, "packed deltanet y mismatch: max_err={y_err}");
        assert!(st_err < 2e-4, "packed deltanet state mismatch: max_err={st_err}");
    }

    // 2. Expert-Bucketed Metal 4 MoE Gather-QMM vs per-token MoE QMV parity
    //    (seq=73 -> skewed routing so some experts have >32 tokens, some have 0, some partial!)
    {
        let seq = 73usize;
        let num_experts = 16usize;
        let top_k = 4usize;
        let h = 256usize;
        let inter = 128usize;
        let gs = 64usize;

        let mut make_stacked = |out_f: usize, in_f: usize| -> MetalStackedMoeWeights {
            let wm = make_q4_weight(num_experts * out_f, in_f, gs);
            let m = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            match m {
                MetalWeightMatrix::Quantized { weight, scales, biases, byte_len, .. } => {
                    MetalStackedMoeWeights {
                        weight, scales, biases, num_experts, out_features: out_f, in_features: in_f,
                        group_size: gs, bits: 4, scale_is_bf16: false, byte_len,
                    }
                }
                _ => unreachable!(),
            }
        };
        let w_gate = make_stacked(inter, h);
        let w_up = make_stacked(inter, h);
        let w_down = make_stacked(h, inter);

        let x: Vec<f32> = (0..seq * h).map(|i| ((i as f32) * 0.051).sin() * 0.35).collect();
        let shared_out: Vec<f32> = (0..seq * h).map(|i| ((i as f32) * 0.023).cos() * 0.25).collect();
        let shared_gate: Vec<f32> = (0..seq).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut topk_ids = Vec::with_capacity(seq * top_k);
        let mut topk_wts = Vec::with_capacity(seq * top_k);
        for t in 0..seq {
            // Skewed: expert 0 gets EVERY token (73 > 32 -> 3 tiles!), expert 15 gets 0!
            topk_ids.push(0u32);
            topk_ids.push(((t % 5) + 1) as u32);
            topk_ids.push(((t % 7) + 6) as u32);
            topk_ids.push(((t % 2) + 13) as u32);
            topk_wts.extend_from_slice(&[0.4f32, 0.3, 0.2, 0.1]);
        }

        let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
        let mids = ctx.from_u32_slice(&topk_ids).unwrap();
        let mwts = ctx.from_f32_slice(&topk_wts).unwrap();
        let msh_out = ctx.from_f16_of_f32_slice(&shared_out).unwrap();
        let msh_gate = ctx.from_f32_slice(&shared_gate).unwrap();

        // Reference per-token MoE QMV
        let ref_hid = ctx.alloc_f16(seq * top_k * inter).unwrap();
        let ref_out = ctx.alloc_f16(seq * h).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &w_gate, &w_up, &ref_hid, seq, top_k);
        b.barrier();
        b.encode_moe_q4_down_weighted(&ref_hid, &mids, &mwts, &w_down, &ref_out, seq, top_k);
        b.barrier();
        b.encode_add_sigmoid_gated_inplace(&ref_out, &msh_out, &msh_gate, seq, h);
        b.commit_and_wait();

        // Gather-QMM MoE Prefill
        let sorted_pairs = ctx.alloc_u32(seq * top_k).unwrap();
        let tile_exp_len = ctx.alloc_u32(num_experts + (seq * top_k).div_ceil(16) + 16).unwrap();
        let tile_start = ctx.alloc_u32(num_experts + (seq * top_k).div_ceil(16) + 16).unwrap();
        let total_tiles = ctx.alloc_u32(4).unwrap();
        let gat_hid = ctx.alloc_f16(seq * top_k * inter).unwrap();
        let gat_slots = ctx.alloc_f16(seq * top_k * h).unwrap();
        let gat_out = ctx.alloc_f16(seq * h).unwrap();
        let b2 = ctx.begin_batch().unwrap();
        let ran = b2.try_encode_moe_prefill_gather(
            &mx, &mids, &mwts, &sorted_pairs, &tile_exp_len, &tile_start, &total_tiles,
            &w_gate, &w_up, &w_down, &gat_hid, &gat_slots, &msh_out, &msh_gate, &gat_out,
            seq, num_experts, top_k,
        );
        b2.commit_and_wait();
        assert!(ran, "expected Metal 4 gather MoE to execute");

        let max_rel_err = ref_out
            .to_f32_vec_from_f16()
            .iter()
            .zip(gat_out.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(
            max_rel_err < 5e-3,
            "moe_gather_qmm parity failed: max_rel_err={max_rel_err}"
        );
    }

    // 3. Vision Metal 4 FlashAttention-2 vs CPU bidirectional attention (seq=45, H=4, D=72)
    {
        let seq = 45usize;
        let nh = 4usize;
        let hd = 72usize;
        let dim = nh * hd;
        let qkv: Vec<f32> = (0..seq * 3 * dim).map(|i| ((i as f32) * 0.037).sin() * 0.4).collect();
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut out_cpu = vec![0.0f32; seq * dim];
        for h in 0..nh {
            for tq in 0..seq {
                let qb = tq * 3 * dim + h * hd;
                let mut scores = vec![0.0f32; seq];
                let mut mx = f32::NEG_INFINITY;
                for tk in 0..seq {
                    let kb = tk * 3 * dim + dim + h * hd;
                    let mut d = 0.0f32;
                    for i in 0..hd {
                        d += qkv[qb + i] * qkv[kb + i];
                    }
                    scores[tk] = d * scale;
                    mx = mx.max(scores[tk]);
                }
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let ob = tq * dim + h * hd;
                for tk in 0..seq {
                    let w = scores[tk] / sum;
                    let vb = tk * 3 * dim + 2 * dim + h * hd;
                    for i in 0..hd {
                        out_cpu[ob + i] += w * qkv[vb + i];
                    }
                }
            }
        }
        let mqkv = ctx.from_f16_of_f32_slice(&qkv).unwrap();
        let mout = ctx.alloc_f16(seq * dim).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_vision_sdpa_bidirectional(&mqkv, &mout, seq, nh, hd);
        b.commit_and_wait();
        let max_err = out_cpu
            .iter()
            .zip(mout.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 3e-3, "vision_flash_attn_m4 parity failed: max_err={max_err}");
    }

    // 4. Fused LM-Head Q4 Argmax vs separate linear_f32out + argmax parity
    {
        let vocab = 1031usize; // non-multiple of 256 & 4
        let h = 256usize;
        let wm = make_q4_weight(vocab, h, 64);
        let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
        let x: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.19).sin() * 0.4).collect();
        let m_x = ctx.from_f16_of_f32_slice(&x).unwrap();
        let m_logits = ctx.alloc_f32(vocab).unwrap();
        let m_pv = ctx.alloc_f32(256).unwrap();
        let m_pi = ctx.alloc_u32(256).unwrap();
        let m_tok_ref = ctx.alloc_u32(4).unwrap();
        let m_tok_fused = ctx.alloc_u32(4).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.encode_linear_f32out(&m_x, 1, &m_wm, None, &m_logits);
        b.barrier();
        b.encode_argmax(&m_logits, &m_pv, &m_pi, &m_tok_ref, vocab);
        b.barrier();
        assert!(b.try_encode_qmv_lm_head_argmax(&m_x, &m_wm, &m_pv, &m_pi, &m_tok_fused, 4));
        b.commit_and_wait();
        assert_eq!(m_tok_ref.as_u32_slice()[0], m_tok_fused.as_u32_slice()[1]);
    }

    // 5. Metal 4 single-stage QMM (BM=128, BN=64, 4sg, uint4) & uint4/half4 QMV parity (K=1024, odd M=133)
    {
        let seq = 133usize;
        let h = 1024usize;
        let inter = 192usize;
        let wg = make_q4_weight(inter, h, 64);
        let wu = make_q4_weight(inter, h, 64);
        let m_wg = ctx.bind_weight_matrix(&wg, &mut cache).unwrap();
        let m_wu = ctx.bind_weight_matrix(&wu, &mut cache).unwrap();
        let x: Vec<f32> = (0..seq * h).map(|i| ((i as f32) * 0.047).sin() * 0.3).collect();
        let m_x = ctx.from_f16_of_f32_slice(&x).unwrap();
        let dq = ctx.alloc_f16(1024 * h).unwrap();

        let g_ref = ctx.alloc_f16(seq * inter).unwrap();
        let u_ref = ctx.alloc_f16(seq * inter).unwrap();
        let g_fused = ctx.alloc_f16(seq * inter).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear_with_scratch(&m_x, seq, &m_wg, None, &g_ref, Some(&dq));
        b.encode_linear_with_scratch(&m_x, seq, &m_wu, None, &u_ref, Some(&dq));
        b.barrier();
        b.encode_swiglu_inplace(&g_ref, &u_ref, seq * inter);
        b.barrier();
        b.encode_linear_with_scratch(&m_x, seq, &m_wg, None, &g_fused, Some(&dq));
        b.barrier();
        assert!(b.try_encode_prefill_up_swiglu_fuse(&m_x, seq, &m_wu, &g_fused, Some(&dq)));
        b.commit_and_wait();

        let err = g_ref
            .to_f32_vec_from_f16()
            .iter()
            .zip(g_fused.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(err < 5e-3, "qmm_mlx_q4 parity failed: max_rel_err={err}");

        // Also verify uint4/FP32 QMV SwiGLU (seq=1, K=1024) vs exact FP32 CPU reference!
        let m_x0 = ctx.from_f16_of_f32_slice(&x[..h]).unwrap();
        let g0_qmv = ctx.alloc_f16(inter).unwrap();
        let b2 = ctx.begin_batch().unwrap();
        assert!(b2.try_encode_qmv_swiglu(&m_x0, &m_wg, &m_wu, &g0_qmv));
        b2.commit_and_wait();
        let x0_f16: Vec<f32> = x[..h].iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let mut g_cpu = vec![0.0f32; inter];
        let mut u_cpu = vec![0.0f32; inter];
        cpu_ops::linear(&x0_f16, 1, &wg, None, &mut g_cpu).unwrap();
        cpu_ops::linear(&x0_f16, 1, &wu, None, &mut u_cpu).unwrap();
        let swiglu_cpu: Vec<f32> = g_cpu
            .iter()
            .zip(u_cpu.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let qmv_err = swiglu_cpu
            .iter()
            .zip(g0_qmv.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(qmv_err < 1e-2, "qmv_mlx_q4_swiglu uint4 vs CPU parity failed: max_rel_err={qmv_err}");
    }
}

fn make_q6_weight(
    out_features: usize,
    in_features: usize,
    group_size: usize,
    use_bf16: bool,
) -> WeightMatrix {
    assert_eq!((in_features * 6) % 32, 0);
    let words_per_row = (in_features * 6) / 32;
    let groups_per_row = in_features / group_size;
    let mut packed = vec![0u32; out_features * words_per_row];
    for r in 0..out_features {
        let row = &mut packed[r * words_per_row..(r + 1) * words_per_row];
        for k in 0..in_features {
            let q = ((r * 17 + k * 11 + (k / 7) * 3) % 64) as u32;
            let bit_off = k * 6;
            let w = bit_off / 32;
            let sh = bit_off % 32;
            row[w] |= q << sh;
            if sh > 26 {
                row[w + 1] |= q >> (32 - sh);
            }
        }
    }
    let weight = Tensor::from_u32(&packed, vec![out_features, words_per_row]).unwrap();
    let mut s_bytes = Vec::with_capacity(out_features * groups_per_row * 2);
    let mut b_bytes = Vec::with_capacity(out_features * groups_per_row * 2);
    for i in 0..out_features * groups_per_row {
        let s = 0.008 + ((i % 7) as f32) * 0.004;
        let b = -0.25 + ((i % 5) as f32) * 0.1;
        if use_bf16 {
            s_bytes.extend_from_slice(&half::bf16::from_f32(s).to_le_bytes());
            b_bytes.extend_from_slice(&half::bf16::from_f32(b).to_le_bytes());
        } else {
            s_bytes.extend_from_slice(&f16::from_f32(s).to_le_bytes());
            b_bytes.extend_from_slice(&f16::from_f32(b).to_le_bytes());
        }
    }
    let dt = if use_bf16 { DType::BF16 } else { DType::F16 };
    let scales = Tensor::from_bytes(s_bytes, vec![out_features, groups_per_row], dt).unwrap();
    let biases = Tensor::from_bytes(b_bytes, vec![out_features, groups_per_row], dt).unwrap();
    WeightMatrix::Quantized(QuantizedTensor::new(weight, scales, biases, 6, group_size).unwrap())
}

#[test]
fn test_metal_vs_cpu_q6_embed_qmv_qmm_argmax_and_moe() {
    let ctx = MetalContext::new().unwrap();
    let mut cache = HashMap::new();

    for use_bf16 in [false, true] {
        // 1. 6-bit Embedding parity
        {
            let vocab = 37usize;
            let h = 256usize;
            let wm = make_q6_weight(vocab, h, 64, use_bf16);
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let ids = vec![0u32, 7, 19, 36];
            let m_ids = ctx.from_u32_slice(&ids).unwrap();
            let m_out = ctx.alloc_f16(ids.len() * h).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_embedding(&m_wm, &m_ids, ids.len(), &m_out);
            b.commit_and_wait();
            let gpu = m_out.to_f32_vec_from_f16();
            let qt = match &wm {
                WeightMatrix::Quantized(q) => q,
                _ => unreachable!(),
            };
            for (i, &tok) in ids.iter().enumerate() {
                let mut cpu_row = vec![0.0f32; h];
                qt.dequantize_row(tok as usize, &mut cpu_row).unwrap();
                let err = cpu_row
                    .iter()
                    .zip(&gpu[i * h..(i + 1) * h])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 3e-3, "q6 embedding mismatch (bf16={use_bf16}): err={err}");
            }
        }

        // 2. 6-bit QMV (seq=1, seq=5, F16 & F32 out) and Metal 4 Prefill (seq=73) parity
        {
            let out_f = 128usize;
            let in_f = 256usize;
            let wm = make_q6_weight(out_f, in_f, 64, use_bf16);
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let bias: Vec<f32> = (0..out_f).map(|i| (i as f32) * 0.01 - 0.5).collect();
            let m_bias = ctx.from_f32_slice(&bias).unwrap();
            let dq = ctx.alloc_f16(10 * 1024 * 1024).unwrap(); // 20 MB >= 16 MB

            for &seq_len in &[1usize, 5, 73] {
                let x: Vec<f32> = (0..seq_len * in_f)
                    .map(|i| f16::from_f32(((i as f32) * 0.037).sin() * 0.4).to_f32())
                    .collect();
                let mut cpu_out = vec![0.0f32; seq_len * out_f];
                cpu_ops::linear(&x, seq_len, &wm, Some(&bias), &mut cpu_out).unwrap();

                let m_x = ctx.from_f16_of_f32_slice(&x).unwrap();
                let m_out16 = ctx.alloc_f16(seq_len * out_f).unwrap();
                let m_out32 = ctx.alloc_f32(seq_len * out_f).unwrap();
                let b = ctx.begin_batch().unwrap();
                b.encode_linear_with_scratch(&m_x, seq_len, &m_wm, Some(&m_bias), &m_out16, Some(&dq));
                b.encode_linear_f32out(&m_x, seq_len, &m_wm, Some(&m_bias), &m_out32);
                b.commit_and_wait();

                let err16 = cpu_out
                    .iter()
                    .zip(m_out16.to_f32_vec_from_f16().iter())
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                let err32 = cpu_out
                    .iter()
                    .zip(m_out32.as_f32_slice().iter())
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                assert!(
                    err16 < 1e-2,
                    "q6 linear f16 mismatch (bf16={use_bf16}, seq={seq_len}): err={err16}"
                );
                assert!(
                    err32 < 1e-2,
                    "q6 linear f32 mismatch (bf16={use_bf16}, seq={seq_len}): err={err32}"
                );
            }
        }

        // 3. 6-bit Fused LM-Head Argmax parity
        {
            let vocab = 1031usize;
            let h = 256usize;
            let wm = make_q6_weight(vocab, h, 64, use_bf16);
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let x: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.19).sin() * 0.4).collect();
            let m_x = ctx.from_f16_of_f32_slice(&x).unwrap();
            let m_logits = ctx.alloc_f32(vocab).unwrap();
            let m_pv = ctx.alloc_f32(256).unwrap();
            let m_pi = ctx.alloc_u32(256).unwrap();
            let m_tok_ref = ctx.alloc_u32(4).unwrap();
            let m_tok_fused = ctx.alloc_u32(4).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear_f32out(&m_x, 1, &m_wm, None, &m_logits);
            b.barrier();
            b.encode_argmax(&m_logits, &m_pv, &m_pi, &m_tok_ref, vocab);
            b.barrier();
            assert!(b.try_encode_qmv_lm_head_argmax(&m_x, &m_wm, &m_pv, &m_pi, &m_tok_fused, 4));
            b.commit_and_wait();
            assert_eq!(
                m_tok_ref.as_u32_slice()[0],
                m_tok_fused.as_u32_slice()[1],
                "q6 fused argmax mismatch (bf16={use_bf16})"
            );
        }

        // 4. 6-bit MoE Decode vs CPU & vs Metal 4 Gather-QMM Prefill parity
        {
            let seq = 73usize;
            let num_experts = 16usize;
            let top_k = 4usize;
            let h = 256usize;
            let inter = 128usize;
            let gs = 64usize;

            let mut make_stacked = |out_f: usize, in_f: usize| -> (WeightMatrix, MetalStackedMoeWeights) {
                let wm = make_q6_weight(num_experts * out_f, in_f, gs, use_bf16);
                let m = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
                let stacked = match m {
                    MetalWeightMatrix::Quantized { weight, scales, biases, byte_len, .. } => {
                        MetalStackedMoeWeights {
                            weight, scales, biases, num_experts, out_features: out_f, in_features: in_f,
                            group_size: gs, bits: 6, scale_is_bf16: use_bf16, byte_len,
                        }
                    }
                    _ => unreachable!(),
                };
                (wm, stacked)
            };
            let (wg_cpu, w_gate) = make_stacked(inter, h);
            let (wu_cpu, w_up) = make_stacked(inter, h);
            let (wd_cpu, w_down) = make_stacked(h, inter);

            let x: Vec<f32> = (0..seq * h)
                .map(|i| f16::from_f32(((i as f32) * 0.051).sin() * 0.35).to_f32())
                .collect();
            let shared_out: Vec<f32> = (0..seq * h)
                .map(|i| f16::from_f32(((i as f32) * 0.023).cos() * 0.25).to_f32())
                .collect();
            let shared_gate: Vec<f32> = (0..seq).map(|i| ((i as f32) * 0.13).sin()).collect();
            let mut topk_ids = Vec::with_capacity(seq * top_k);
            let mut topk_wts = Vec::with_capacity(seq * top_k);
            for t in 0..seq {
                topk_ids.push(0u32);
                topk_ids.push(((t % 5) + 1) as u32);
                topk_ids.push(((t % 7) + 6) as u32);
                topk_ids.push(((t % 2) + 13) as u32);
                topk_wts.extend_from_slice(&[0.4f32, 0.3, 0.2, 0.1]);
            }

            // CPU reference for token 0
            let mut cpu_t0 = vec![0.0f32; h];
            let mut row_buf = vec![0.0f32; h.max(inter)];
            let qt_g = match &wg_cpu { WeightMatrix::Quantized(q) => q, _ => unreachable!() };
            let qt_u = match &wu_cpu { WeightMatrix::Quantized(q) => q, _ => unreachable!() };
            let qt_d = match &wd_cpu { WeightMatrix::Quantized(q) => q, _ => unreachable!() };
            for slot in 0..top_k {
                let e = topk_ids[slot] as usize;
                let wt = topk_wts[slot];
                let mut hid = vec![0.0f32; inter];
                for r in 0..inter {
                    qt_g.dequantize_row(e * inter + r, &mut row_buf[..h]).unwrap();
                    let g: f32 = row_buf[..h].iter().zip(&x[..h]).map(|(a, b)| a * b).sum();
                    qt_u.dequantize_row(e * inter + r, &mut row_buf[..h]).unwrap();
                    let u: f32 = row_buf[..h].iter().zip(&x[..h]).map(|(a, b)| a * b).sum();
                    hid[r] = (g / (1.0 + (-g).exp())) * u;
                }
                for r in 0..h {
                    qt_d.dequantize_row(e * h + r, &mut row_buf[..inter]).unwrap();
                    let d: f32 = row_buf[..inter].iter().zip(&hid).map(|(a, b)| a * b).sum();
                    cpu_t0[r] += wt * d;
                }
            }
            let sg0 = 1.0f32 / (1.0 + (-shared_gate[0]).exp());
            for r in 0..h {
                cpu_t0[r] += sg0 * shared_out[r];
            }

            let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
            let mids = ctx.from_u32_slice(&topk_ids).unwrap();
            let mwts = ctx.from_f32_slice(&topk_wts).unwrap();
            let msh_out = ctx.from_f16_of_f32_slice(&shared_out).unwrap();
            let msh_gate = ctx.from_f32_slice(&shared_gate).unwrap();

            // MoE Q6 decode path (gate_up_swiglu + down_weighted_add_shared)
            let ref_hid = ctx.alloc_f16(seq * top_k * inter).unwrap();
            let ref_out = ctx.alloc_f16(seq * h).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &w_gate, &w_up, &ref_hid, seq, top_k);
            b.barrier();
            b.encode_moe_q4_down_weighted_add_shared(
                &ref_hid, &mids, &mwts, &w_down, &msh_out, &msh_gate, &ref_out, seq, top_k,
            );
            b.commit_and_wait();

            let ref_vec = ref_out.to_f32_vec_from_f16();
            let cpu_err = cpu_t0
                .iter()
                .zip(&ref_vec[..h])
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(cpu_err < 1e-2, "q6 MoE decode vs CPU failed (bf16={use_bf16}): err={cpu_err}");

            // Metal 4 Gather-QMM Q6 prefill path vs MoE Q6 decode path
            let sorted_pairs = ctx.alloc_u32(seq * top_k).unwrap();
            let tile_exp_len = ctx.alloc_u32(num_experts + (seq * top_k).div_ceil(16) + 16).unwrap();
            let tile_start = ctx.alloc_u32(num_experts + (seq * top_k).div_ceil(16) + 16).unwrap();
            let total_tiles = ctx.alloc_u32(4).unwrap();
            let g_hid = ctx.alloc_f16(seq * top_k * inter).unwrap();
            let g_down_slots = ctx.alloc_f16(seq * top_k * h).unwrap();
            let g_out = ctx.alloc_f16(seq * h).unwrap();

            let b2 = ctx.begin_batch().unwrap();
            let used = b2.try_encode_moe_prefill_gather(
                &mx, &mids, &mwts, &sorted_pairs, &tile_exp_len, &tile_start, &total_tiles,
                &w_gate, &w_up, &w_down, &g_hid, &g_down_slots, &msh_out, &msh_gate, &g_out,
                seq, num_experts, top_k,
            );
            b2.commit_and_wait();
            if used {
                let g_vec = g_out.to_f32_vec_from_f16();
                let gather_err = ref_vec
                    .iter()
                    .zip(&g_vec)
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                assert!(
                    gather_err < 1e-2,
                    "q6 MoE gather-QMM vs decode failed (bf16={use_bf16}): err={gather_err}"
                );
            }
        }
    }
}

#[test]
fn test_metal_vs_cpu_qwen4_hc_ple_qsa_and_sigmoid_deltanet() {
    let ctx = MetalContext::new().unwrap();

    // 1. Qwen4 4-stream Hyper-Connection kernels vs FP32 CPU reference
    {
        let seq = 5usize;
        let hc = 4usize;
        let d = 256usize;
        let lowrank = 64usize;
        let eps = 1e-6f32;

        let x_in: Vec<f32> = (0..seq * d)
            .map(|i| f16::from_f32(((i as f32) * 0.031).sin() * 0.5).to_f32())
            .collect();
        let norm_w: Vec<f32> = (0..hc * d).map(|i| 0.8 + ((i % 13) as f32) * 0.04).collect();
        let down: Vec<f32> = (0..seq * (lowrank + hc))
            .map(|i| f16::from_f32(((i as f32) * 0.07).cos() * 1.2).to_f32())
            .collect();
        let w_up: Vec<f32> = (0..seq * hc * d)
            .map(|i| f16::from_f32(((i as f32) * 0.023).sin() * 0.9).to_f32())
            .collect();
        let sub_out: Vec<f32> = (0..seq * d)
            .map(|i| f16::from_f32(((i as f32) * 0.053).cos() * 0.4).to_f32())
            .collect();

        let mx = ctx.from_f16_of_f32_slice(&x_in).unwrap();
        let mnw = ctx.from_f32_slice(&norm_w).unwrap();
        let mdown = ctx.from_f16_of_f32_slice(&down).unwrap();
        let mwup = ctx.from_f16_of_f32_slice(&w_up).unwrap();
        let msub = ctx.from_f16_of_f32_slice(&sub_out).unwrap();

        let m_hyper = ctx.alloc_f16(seq * hc * d).unwrap();
        let m_normed = ctx.alloc_f16(seq * hc * d).unwrap();
        let m_mid = ctx.alloc_f16(seq * lowrank).unwrap();
        let m_inj = ctx.alloc_f32(seq * hc).unwrap();
        let m_mixed = ctx.alloc_f16(seq * d).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.encode_q4_tile_streams(&mx, &m_hyper, seq, hc, d);
        b.barrier();
        b.encode_q4_group_rms_norm(&m_hyper, &mnw, &m_normed, seq, hc, d, eps);
        b.encode_q4_hc_silu_div_and_inject(&mdown, &m_mid, &m_inj, seq, lowrank, hc, true);
        b.barrier();
        b.encode_q4_hc_sigmoid_mix_mean(&mwup, &m_normed, &m_mixed, seq, hc, d);
        b.encode_q4_hc_inject_add(&m_hyper, &msub, &m_inj, seq, hc, d);
        b.commit_and_wait();

        let mut cpu_normed = vec![0.0f32; seq * hc * d];
        let mut cpu_mixed = vec![0.0f32; seq * d];
        let mut cpu_hyper = vec![0.0f32; seq * hc * d];
        for t in 0..seq {
            let mut inj = vec![0.0f32; hc];
            for c in 0..hc {
                let v = down[t * (lowrank + hc) + lowrank + c] / (hc as f32);
                inj[c] = 2.0 / (1.0 + (-v).exp());
                let sq: f32 = x_in[t * d..(t + 1) * d].iter().map(|v| v * v).sum();
                let inv = (sq / (d as f32) + eps).sqrt().recip();
                for j in 0..d {
                    let idx = (t * hc + c) * d + j;
                    cpu_normed[idx] = x_in[t * d + j] * inv * norm_w[c * d + j];
                    cpu_hyper[idx] = x_in[t * d + j] + sub_out[t * d + j] * inj[c];
                }
            }
            for j in 0..d {
                let mut acc = 0.0f32;
                for c in 0..hc {
                    let idx = (t * hc + c) * d + j;
                    let sig = 1.0 / (1.0 + (-w_up[idx]).exp());
                    acc += sig * cpu_normed[idx];
                }
                cpu_mixed[t * d + j] = acc / (hc as f32);
            }
        }
        let err_mix = cpu_mixed
            .iter()
            .zip(m_mixed.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let err_hyp = cpu_hyper
            .iter()
            .zip(m_hyper.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_mix < 3e-3, "q4 hc mixed mismatch: {err_mix}");
        assert!(err_hyp < 3e-3, "q4 hc inject mismatch: {err_hyp}");
    }

    // 2. Qwen4 PLE gate + causal dilated conv1d (prefill seq=7 vs incremental decode 1x7)
    {
        let seq = 7usize;
        let hc = 4usize;
        let d = 64usize;
        let hc_dim = hc * d;
        let k = 4usize;
        let dilation = 3usize;
        let state_len = (k - 1) * dilation;

        let key: Vec<f32> = (0..seq * hc_dim).map(|i| f16::from_f32(((i as f32) * 0.07).sin() * 0.5).to_f32()).collect();
        let query: Vec<f32> = (0..seq * hc_dim).map(|i| f16::from_f32(((i as f32) * 0.09).cos() * 0.5).to_f32()).collect();
        let val: Vec<f32> = (0..seq * d).map(|i| f16::from_f32(((i as f32) * 0.05).sin() * 0.6).to_f32()).collect();
        let conv_w: Vec<f32> = (0..hc_dim * k).map(|i| ((i as f32) * 0.13).cos() * 0.3).collect();
        let hyper0: Vec<f32> = (0..seq * hc_dim).map(|i| f16::from_f32(((i as f32) * 0.02).sin() * 0.2).to_f32()).collect();

        let m_cw = ctx.from_f32_slice(&conv_w).unwrap();
        let m_k = ctx.from_f16_of_f32_slice(&key).unwrap();
        let m_q = ctx.from_f16_of_f32_slice(&query).unwrap();
        let m_v = ctx.from_f16_of_f32_slice(&val).unwrap();
        let m_g = ctx.alloc_f16(seq * hc_dim).unwrap();
        let m_h_pf = ctx.from_f16_of_f32_slice(&hyper0).unwrap();
        let mut m_st_pf = ctx.alloc_f16(state_len * hc_dim).unwrap();
        m_st_pf.zero_fill();

        let b = ctx.begin_batch().unwrap();
        b.encode_q4_ple_gate(&m_k, &m_q, &m_v, &m_g, seq, hc, d);
        b.barrier();
        b.encode_q4_ple_dilated_conv_silu_add(&m_g, &m_g, &m_st_pf, &m_cw, &m_h_pf, seq, hc_dim, k, dilation);
        b.commit_and_wait();

        // Incremental 1-token-at-a-time must match prefill identically!
        let mut m_st_inc = ctx.alloc_f16(state_len * hc_dim).unwrap();
        m_st_inc.zero_fill();
        let mut inc_out = Vec::with_capacity(seq * hc_dim);
        for t in 0..seq {
            let tk = ctx.from_f16_of_f32_slice(&key[t * hc_dim..(t + 1) * hc_dim]).unwrap();
            let tq = ctx.from_f16_of_f32_slice(&query[t * hc_dim..(t + 1) * hc_dim]).unwrap();
            let tv = ctx.from_f16_of_f32_slice(&val[t * d..(t + 1) * d]).unwrap();
            let tg = ctx.alloc_f16(hc_dim).unwrap();
            let th = ctx.from_f16_of_f32_slice(&hyper0[t * hc_dim..(t + 1) * hc_dim]).unwrap();
            let b2 = ctx.begin_batch().unwrap();
            b2.encode_q4_ple_gate(&tk, &tq, &tv, &tg, 1, hc, d);
            b2.barrier();
            b2.encode_q4_ple_dilated_conv_silu_add(&tg, &tg, &m_st_inc, &m_cw, &th, 1, hc_dim, k, dilation);
            b2.commit_and_wait();
            inc_out.extend(th.to_f32_vec_from_f16());
        }
        let err_ple = m_h_pf
            .to_f32_vec_from_f16()
            .iter()
            .zip(inc_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_ple < 1e-3, "q4 PLE prefill vs incremental mismatch: {err_ple}");
    }

    // 3. Qwen4 QSA Indexer + Sparse SDPA parity (when block_topk covers all blocks, must match dense SDPA!)
    {
        let seq = 20usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let hd = 64usize;
        let idx_nh = 4usize;
        let idx_hd = 128usize;
        let r = 4usize;
        let rotary_dim = 64usize;
        let eps = 1e-6f32;

        let qk_proj: Vec<f32> = (0..seq * (idx_nh + 1) * idx_hd)
            .map(|i| f16::from_f32(((i as f32) * 0.041).sin() * 0.5).to_f32())
            .collect();
        let qnw = vec![1.0f32; idx_hd];
        let knw = vec![1.0f32; idx_hd];
        let inv_f = cpu_ops::compute_rope_inv_freq(rotary_dim, 10_000_000.0, None);

        let mqk = ctx.from_f16_of_f32_slice(&qk_proj).unwrap();
        let mqnw = ctx.from_f32_slice(&qnw).unwrap();
        let mknw = ctx.from_f32_slice(&knw).unwrap();
        let minvf = ctx.from_f32_slice(&inv_f).unwrap();
        let mut m_rk = ctx.alloc_f16(seq * idx_hd).unwrap();
        let mut m_bk = ctx.alloc_f16(seq * idx_hd).unwrap();
        m_rk.zero_fill();
        m_bk.zero_fill();
        let m_qf = ctx.alloc_f32(seq * idx_nh * idx_hd).unwrap();
        let n_blocks = seq / r;
        let block_topk = n_blocks; // select ALL blocks -> sparse SDPA must equal dense causal SDPA!
        let m_scores = ctx.alloc_f32(seq * n_blocks).unwrap();
        let m_sel = ctx.alloc_u32(seq * (block_topk + 1)).unwrap();

        let q_full: Vec<f32> = (0..seq * n_heads * hd).map(|i| ((i as f32) * 0.07).sin() * 0.3).collect();
        let kv_k: Vec<f32> = (0..n_kv * seq * hd).map(|i| ((i as f32) * 0.05).cos() * 0.3).collect();
        let kv_v: Vec<f32> = (0..n_kv * seq * hd).map(|i| ((i as f32) * 0.09).sin() * 0.3).collect();
        let mqf = ctx.from_f16_of_f32_slice(&q_full).unwrap();
        let mkk = ctx.from_f16_of_f32_slice(&kv_k).unwrap();
        let mkv = ctx.from_f16_of_f32_slice(&kv_v).unwrap();
        let out_dense = ctx.alloc_f16(seq * n_heads * hd).unwrap();
        let out_sparse = ctx.alloc_f16(seq * n_heads * hd).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.encode_q4_qsa_update_cache(&mqk, &mqnw, &mknw, &minvf, &m_rk, &m_bk, &m_qf, seq, 0, idx_nh, idx_hd, rotary_dim, r, seq, eps);
        b.barrier();
        b.encode_q4_qsa_select_topk(&m_qf, &m_bk, &m_scores, &m_sel, seq, 0, idx_nh, idx_hd, r, n_blocks, block_topk);
        b.barrier();
        b.encode_q4_sdpa_sparse_indexed(&mqf, &mkk, &mkv, &m_sel, &out_sparse, n_heads, n_kv, hd, 0, seq, seq, block_topk + 1, r);
        b.encode_sdpa_causal(&mqf, &mkk, &mkv, &out_dense, n_heads, n_kv, hd, 0, seq, seq);
        b.commit_and_wait();

        let err_qsa = out_dense
            .to_f32_vec_from_f16()
            .iter()
            .zip(out_sparse.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_qsa < 2e-3, "q4 QSA sparse SDPA vs dense SDPA mismatch: {err_qsa}");
    }

    // 4. Qwen4 Sigmoid-Gated DeltaNet fused decode vs recurrence + rms_norm_gated_sigmoid
    {
        let hk = 2usize;
        let hv = 4usize;
        let dk = 128usize;
        let dv = 128usize;
        let eps = 1e-6f32;
        let q: Vec<f32> = (0..hk * dk).map(|i| ((i as f32) * 0.05).sin() * 0.4).collect();
        let k: Vec<f32> = (0..hk * dk).map(|i| ((i as f32) * 0.07).cos() * 0.4).collect();
        let v: Vec<f32> = (0..hv * dv).map(|i| ((i as f32) * 0.03).sin() * 0.4).collect();
        let z: Vec<f32> = (0..hv * dv).map(|i| ((i as f32) * 0.11).cos() * 1.2).collect();
        let a_in: Vec<f32> = (0..hv).map(|i| (i as f32) * 0.2 - 0.3).collect();
        let b_in: Vec<f32> = (0..hv).map(|i| (i as f32) * 0.15 + 0.1).collect();
        let a_log = vec![-1.5f32; hv];
        let dt_bias = vec![0.1f32; hv];
        let nw = vec![1.0f32; dv];

        let mq = ctx.from_f16_of_f32_slice(&q).unwrap();
        let mk = ctx.from_f16_of_f32_slice(&k).unwrap();
        let mq2 = ctx.from_f16_of_f32_slice(&q).unwrap();
        let mk2 = ctx.from_f16_of_f32_slice(&k).unwrap();
        let mv = ctx.from_f16_of_f32_slice(&v).unwrap();
        let mz = ctx.from_f16_of_f32_slice(&z).unwrap();
        let ma = ctx.from_f16_of_f32_slice(&a_in).unwrap();
        let mb = ctx.from_f16_of_f32_slice(&b_in).unwrap();
        let mal = ctx.from_f32_slice(&a_log).unwrap();
        let mdt = ctx.from_f32_slice(&dt_bias).unwrap();
        let mnw = ctx.from_f32_slice(&nw).unwrap();
        let mut st1 = ctx.alloc_f32(hv * dv * dk).unwrap();
        let mut st2 = ctx.alloc_f32(hv * dv * dk).unwrap();
        st1.zero_fill();
        st2.zero_fill();
        let out_fused = ctx.alloc_f16(hv * dv).unwrap();
        let y_tmp = ctx.alloc_f16(hv * dv).unwrap();
        let out_ref = ctx.alloc_f16(hv * dv).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.encode_gated_delta_decode_fused_sigmoid(&mq, &mk, &mv, &mz, &ma, &mb, &mal, &mdt, &mnw, &st1, &out_fused, hk, hv, dk, eps);
        b.encode_l2_norm_qk_deltanet(&mq2, &mk2, 1, hk, dk);
        b.barrier();
        b.encode_gated_delta_recurrence(&mq2, &mk2, &mv, &ma, &mb, &mal, &mdt, &st2, &y_tmp, 1, hk, hv, dk, dv);
        b.barrier();
        b.encode_rms_norm_gated_sigmoid(&y_tmp, &mz, &mnw, &out_ref, 1, hv, dv, eps);
        b.commit_and_wait();

        let err_dn = out_fused
            .to_f32_vec_from_f16()
            .iter()
            .zip(out_ref.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_dn < 2e-3, "q4 sigmoid deltanet fused vs ref mismatch: {err_dn}");
    }

    // 5. Fused q4_hc_up_sigmoid_mix_q6 (half-simdgroup 16-lane, lowrank=256) vs separate linear + mix
    {
        let mut cache = HashMap::new();
        let hc = 4usize;
        let d = 128usize;
        let lowrank = 256usize;
        for use_bf16 in [false, true] {
            let wm = make_q6_weight(hc * d, lowrank, 64, use_bf16);
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let w_mid: Vec<f32> = (0..lowrank).map(|i| ((i as f32) * 0.05).sin() * 0.4).collect();
            let normed: Vec<f32> = (0..hc * d).map(|i| ((i as f32) * 0.03).cos() * 0.6).collect();
            let m_mid = ctx.from_f16_of_f32_slice(&w_mid).unwrap();
            let m_norm = ctx.from_f16_of_f32_slice(&normed).unwrap();
            let m_up = ctx.alloc_f16(hc * d).unwrap();
            let m_ref = ctx.alloc_f16(d).unwrap();
            let m_fused = ctx.alloc_f16(d).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear(&m_mid, 1, &m_wm, None, &m_up);
            b.barrier();
            b.encode_q4_hc_sigmoid_mix_mean(&m_up, &m_norm, &m_ref, 1, hc, d);
            assert!(b.try_encode_q4_hc_up_sigmoid_mix_q6(&m_mid, &m_norm, &m_wm, &m_fused, hc, d, lowrank));
            b.commit_and_wait();
            let err = m_ref
                .to_f32_vec_from_f16()
                .iter()
                .zip(m_fused.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 3e-3, "q4_hc_up_sigmoid_mix_q6 mismatch (bf16={use_bf16}): {err}");
        }
    }

    // 6. Split-KV GQA Sparse SDPA decode (head_dim=256, n_heads=16, n_kv=2, 513 blocks) vs reference
    {
        let n_heads = 16usize;
        let n_kv = 2usize;
        let hd = 256usize;
        let max_seq = 2400usize;
        let start_pos = 2398usize; // partial tail block of 3 tokens
        let r = 4usize;
        let num_sel = 513usize;

        let q: Vec<f32> = (0..n_heads * hd).map(|i| ((i as f32) * 0.031).sin() * 0.35).collect();
        let k: Vec<f32> = (0..n_kv * max_seq * hd).map(|i| ((i as f32) * 0.017).cos() * 0.35).collect();
        let v: Vec<f32> = (0..n_kv * max_seq * hd).map(|i| ((i as f32) * 0.023).sin() * 0.35).collect();
        let mut sel = Vec::with_capacity(num_sel);
        for i in 0..512u32 {
            sel.push((i * 7) % 599);
        }
        sel.push((start_pos / r) as u32); // tail partial block

        let mq = ctx.from_f16_of_f32_slice(&q).unwrap();
        let mk = ctx.from_f16_of_f32_slice(&k).unwrap();
        let mv = ctx.from_f16_of_f32_slice(&v).unwrap();
        let msel = ctx.from_u32_slice(&sel).unwrap();
        let pm = ctx.alloc_f32(n_heads * 32).unwrap();
        let pl = ctx.alloc_f32(n_heads * 32).unwrap();
        let po = ctx.alloc_f32(n_heads * 32 * hd).unwrap();
        let out_ref = ctx.alloc_f16(n_heads * hd).unwrap();
        let out_split = ctx.alloc_f16(n_heads * hd).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.encode_q4_sdpa_sparse_indexed(&mq, &mk, &mv, &msel, &out_ref, n_heads, n_kv, hd, start_pos, 1, max_seq, num_sel, r);
        b.encode_q4_sdpa_sparse_decode_splitkv(&mq, &mk, &mv, &msel, &pm, &pl, &po, &out_split, n_heads, n_kv, hd, start_pos, max_seq, num_sel, r);
        b.commit_and_wait();

        let err = out_ref
            .to_f32_vec_from_f16()
            .iter()
            .zip(out_split.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 2e-3, "q4_sdpa_sparse_gqa_splitkv mismatch: {err}");
    }
}

#[test]
fn test_metal4_qwen4_prefill_optimizations() {
    let ctx = MetalContext::new().unwrap();
    let mut cache = HashMap::new();
    let dq_scratch = ctx.alloc_f16(1024 * 256).unwrap();

    // 1. Non-64-aligned Q6 Metal 4 prefill (out=260, in=256, seq=73, F16 & BF16 scales, F16 & F32 out)
    //    Matches Qwen 4 hcw.down [260, 8192] and shared_expert_gate [1, 2048].
    for (out_f, in_f, seq) in [(260usize, 256usize, 73usize), (32, 256, 73), (1, 256, 73)] {
        for use_bf16 in [false, true] {
            let wm = make_q6_weight(out_f, in_f, 64, use_bf16);
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let x: Vec<f32> = (0..seq * in_f)
                .map(|i| f16::from_f32(((i as f32) * 0.037).sin() * 0.35).to_f32())
                .collect();
            let mut cpu_out = vec![0.0f32; seq * out_f];
            crate::cpu_ops::linear(&x, seq, &wm, None, &mut cpu_out).unwrap();

            let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
            let mo_f16 = ctx.alloc_f16(seq * out_f).unwrap();
            let mo_f32 = ctx.alloc_f32(seq * out_f).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear_with_scratch(&mx, seq, &m_wm, None, &mo_f16, Some(&dq_scratch));
            b.encode_linear_f32out_with_scratch(&mx, seq, &m_wm, None, &mo_f32, Some(&dq_scratch));
            b.commit_and_wait();

            let err_f16 = cpu_out
                .iter()
                .zip(mo_f16.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            let err_f32 = cpu_out
                .iter()
                .zip(mo_f32.as_f32_slice().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(
                err_f16 < 5e-3 && err_f32 < 5e-3,
                "unaligned Q6 Metal 4 prefill mismatch (out={out_f}, bf16={use_bf16}): f16={err_f16}, f32={err_f32}"
            );
        }
    }

    // 2. Dense BF16 Metal 4 prefill (out=256 and out=37, in=256, seq=73, F16 & F32 out)
    //    Matches Qwen 4 router_gate [256, 2048] BF16.
    for out_f in [256usize, 37usize] {
        let in_f = 256usize;
        let seq = 73usize;
        let w_bf16: Vec<half::bf16> = (0..out_f * in_f)
            .map(|i| half::bf16::from_f32(((i as f32) * 0.019).cos() * 0.25))
            .collect();
        let raw: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let wm = WeightMatrix::Dense(
            crate::tensor::Tensor::from_bytes(raw, vec![out_f, in_f], DType::BF16).unwrap(),
        );
        let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
        let x: Vec<f32> = (0..seq * in_f)
            .map(|i| f16::from_f32(((i as f32) * 0.029).sin() * 0.4).to_f32())
            .collect();
        let mut cpu_out = vec![0.0f32; seq * out_f];
        crate::cpu_ops::linear(&x, seq, &wm, None, &mut cpu_out).unwrap();

        let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
        let mo_f16 = ctx.alloc_f16(seq * out_f).unwrap();
        let mo_f32 = ctx.alloc_f32(seq * out_f).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear_with_scratch(&mx, seq, &m_wm, None, &mo_f16, Some(&dq_scratch));
        b.encode_linear_f32out_with_scratch(&mx, seq, &m_wm, None, &mo_f32, Some(&dq_scratch));
        b.commit_and_wait();

        let err_f16 = cpu_out
            .iter()
            .zip(mo_f16.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        let err_f32 = cpu_out
            .iter()
            .zip(mo_f32.as_f32_slice().iter())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(
            err_f16 < 5e-3 && err_f32 < 5e-3,
            "Dense BF16 Metal 4 prefill mismatch (out={out_f}): f16={err_f16}, f32={err_f32}"
        );
    }

    // 3. Q6 MoE Gather-QMM BM=32 (seq=160 >= 128, F16 & BF16 scales) vs per-token Q6 MoE decode
    {
        let seq = 160usize;
        let num_experts = 16usize;
        let top_k = 4usize;
        let h = 128usize;
        let inter = 128usize;
        let gs = 64usize;
        for use_bf16 in [false, true] {
            let mut make_stacked = |out_f: usize, in_f: usize| -> MetalStackedMoeWeights {
                let wm = make_q6_weight(num_experts * out_f, in_f, gs, use_bf16);
                match ctx.bind_weight_matrix(&wm, &mut cache).unwrap() {
                    MetalWeightMatrix::Quantized { weight, scales, biases, byte_len, .. } => {
                        MetalStackedMoeWeights {
                            weight, scales, biases, num_experts, out_features: out_f,
                            in_features: in_f, group_size: gs, bits: 6, scale_is_bf16: use_bf16, byte_len,
                        }
                    }
                    _ => unreachable!(),
                }
            };
            let w_gate = make_stacked(inter, h);
            let w_up = make_stacked(inter, h);
            let w_down = make_stacked(h, inter);

            let x: Vec<f32> = (0..seq * h)
                .map(|i| f16::from_f32(((i as f32) * 0.043).sin() * 0.3).to_f32())
                .collect();
            let shared_out: Vec<f32> = (0..seq * h)
                .map(|i| f16::from_f32(((i as f32) * 0.021).cos() * 0.25).to_f32())
                .collect();
            let shared_gate: Vec<f32> = (0..seq).map(|i| ((i as f32) * 0.11).sin()).collect();
            let mut topk_ids = Vec::with_capacity(seq * top_k);
            let mut topk_wts = Vec::with_capacity(seq * top_k);
            for t in 0..seq {
                // Skewed: expert 0 gets all 160 tokens (5 full BM=32 tiles!), expert 15 gets 0!
                topk_ids.push(0u32);
                topk_ids.push(((t % 5) + 1) as u32);
                topk_ids.push(((t % 7) + 6) as u32);
                topk_ids.push(((t % 2) + 13) as u32);
                topk_wts.extend_from_slice(&[0.4f32, 0.3, 0.2, 0.1]);
            }

            let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
            let mids = ctx.from_u32_slice(&topk_ids).unwrap();
            let mwts = ctx.from_f32_slice(&topk_wts).unwrap();
            let msh_out = ctx.from_f16_of_f32_slice(&shared_out).unwrap();
            let msh_gate = ctx.from_f32_slice(&shared_gate).unwrap();

            let ref_hid = ctx.alloc_f16(seq * top_k * inter).unwrap();
            let ref_out = ctx.alloc_f16(seq * h).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &w_gate, &w_up, &ref_hid, seq, top_k);
            b.barrier();
            b.encode_moe_q4_down_weighted_add_shared(
                &ref_hid, &mids, &mwts, &w_down, &msh_out, &msh_gate, &ref_out, seq, top_k,
            );
            b.commit_and_wait();

            let sorted_pairs = ctx.alloc_u32(seq * top_k).unwrap();
            let tile_exp_len = ctx.alloc_u32(num_experts + (seq * top_k).div_ceil(16) + 16).unwrap();
            let tile_start = ctx.alloc_u32(num_experts + (seq * top_k).div_ceil(16) + 16).unwrap();
            let total_tiles = ctx.alloc_u32(4).unwrap();
            let g_hid = ctx.alloc_f16(seq * top_k * inter).unwrap();
            let g_down_slots = ctx.alloc_f16(seq * top_k * h).unwrap();
            let g_out = ctx.alloc_f16(seq * h).unwrap();

            let b2 = ctx.begin_batch().unwrap();
            let used = b2.try_encode_moe_prefill_gather(
                &mx, &mids, &mwts, &sorted_pairs, &tile_exp_len, &tile_start, &total_tiles,
                &w_gate, &w_up, &w_down, &g_hid, &g_down_slots, &msh_out, &msh_gate, &g_out,
                seq, num_experts, top_k,
            );
            b2.commit_and_wait();
            assert!(used, "expected Metal 4 Q6 MoE BM=32 gather to run");

            let err = ref_out
                .to_f32_vec_from_f16()
                .iter()
                .zip(g_out.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(err < 1e-2, "Q6 MoE gather BM=32 mismatch (bf16={use_bf16}): err={err}");
        }
    }

    // 4. 4x4 tiled QSA block scoring + GQA sparse SDPA prefill (seq=37, n_heads=16, n_kv=2, hd=128, n_blocks=25)
    {
        let seq = 37usize;
        let start_pos = 62usize; // total_len = 99, n_blocks = 24 complete + 1 partial -> test n_blocks=25
        let max_seq = 128usize;
        let n_heads = 16usize;
        let n_kv = 2usize;
        let hd = 128usize;
        let r = 4usize;
        let idx_heads = 4usize;
        let idx_dim = 128usize;
        let topk_blocks = 12usize;
        let n_blocks = (start_pos + seq) / r; // 24 complete blocks
        let num_sel = topk_blocks + 1;

        let q_idx: Vec<f32> = (0..seq * idx_heads * idx_dim).map(|i| ((i as f32) * 0.031).sin() * 0.4).collect();
        let block_k: Vec<f32> = (0..max_seq * idx_dim).map(|i| f16::from_f32(((i as f32) * 0.017).cos() * 0.4).to_f32()).collect();
        let q: Vec<f32> = (0..seq * n_heads * hd).map(|i| f16::from_f32(((i as f32) * 0.027).sin() * 0.35).to_f32()).collect();
        let k: Vec<f32> = (0..n_kv * max_seq * hd).map(|i| f16::from_f32(((i as f32) * 0.019).cos() * 0.35).to_f32()).collect();
        let v: Vec<f32> = (0..n_kv * max_seq * hd).map(|i| f16::from_f32(((i as f32) * 0.023).sin() * 0.35).to_f32()).collect();

        let mq_idx = ctx.from_f32_slice(&q_idx).unwrap();
        let mblock_k = ctx.from_f16_of_f32_slice(&block_k).unwrap();
        let mscores = ctx.alloc_f32(seq * n_blocks).unwrap();
        let msel = ctx.alloc_u32(seq * num_sel).unwrap();
        let mq = ctx.from_f16_of_f32_slice(&q).unwrap();
        let mk = ctx.from_f16_of_f32_slice(&k).unwrap();
        let mv = ctx.from_f16_of_f32_slice(&v).unwrap();
        let mout = ctx.alloc_f16(seq * n_heads * hd).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.encode_q4_qsa_select_topk(
            &mq_idx, &mblock_k, &mscores, &msel,
            seq, start_pos, idx_heads, idx_dim, r, n_blocks, topk_blocks,
        );
        b.barrier();
        b.encode_q4_sdpa_sparse_indexed(
            &mq, &mk, &mv, &msel, &mout,
            n_heads, n_kv, hd, start_pos, seq, max_seq, num_sel, r,
        );
        b.commit_and_wait();

        // Verify 4x4 tiled QSA scores against CPU reference
        let scores_gpu = mscores.as_f32_slice();
        let inv_sqrt_idx = 1.0f32 / (idx_dim as f32).sqrt();
        let mut max_score_err = 0.0f32;
        for t in 0..seq {
            let n_complete = (start_pos + t + 1) / r;
            for blk in 0..n_blocks {
                let gpu_s = scores_gpu[t * n_blocks + blk];
                if blk >= n_complete {
                    assert!(gpu_s < -1e20, "expected masked score at t={t}, blk={blk}, got {gpu_s}");
                } else {
                    let kb_row = blk * r + (r - 1);
                    let mut cpu_s = 0.0f32;
                    for ih in 0..idx_heads {
                        let qb = (t * idx_heads + ih) * idx_dim;
                        let kb = kb_row * idx_dim;
                        let mut dot = 0.0f32;
                        for d in 0..idx_dim {
                            dot += q_idx[qb + d] * block_k[kb + d];
                        }
                        if dot > 0.0 {
                            cpu_s += dot;
                        }
                    }
                    cpu_s *= inv_sqrt_idx;
                    max_score_err = max_score_err.max((cpu_s - gpu_s).abs());
                }
            }
        }
        assert!(max_score_err < 2e-3, "q4_qsa_score_blocks 4x4 tiled mismatch: {max_score_err}");

        // Verify GQA sparse SDPA prefill output against CPU reference
        let sel_gpu = msel.as_u32_slice();
        let out_gpu = mout.to_f32_vec_from_f16();
        let scale = 1.0f32 / (hd as f32).sqrt();
        let gqa = n_heads / n_kv;
        let mut max_sdpa_err = 0.0f32;
        for t in 0..seq {
            let abs_pos = start_pos + t;
            for h in 0..n_heads {
                let kvh = h / gqa;
                let qb = (t * n_heads + h) * hd;
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; hd];
                for bi in 0..num_sel {
                    let blk = sel_gpu[t * num_sel + bi];
                    if blk == u32::MAX {
                        continue;
                    }
                    let pos0 = (blk as usize) * r;
                    for off in 0..r {
                        let pos = pos0 + off;
                        if pos > abs_pos {
                            break;
                        }
                        let kb = (kvh * max_seq + pos) * hd;
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q[qb + d] * k[kb + d];
                        }
                        let s = dot * scale;
                        let mn = m.max(s);
                        let alpha = if m.is_finite() { (m - mn).exp() } else { 0.0 };
                        let beta = (s - mn).exp();
                        l = l * alpha + beta;
                        for d in 0..hd {
                            acc[d] = acc[d] * alpha + beta * v[kb + d];
                        }
                        m = mn;
                    }
                }
                let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                for d in 0..hd {
                    let diff = (acc[d] * inv_l - out_gpu[qb + d]).abs();
                    if diff > max_sdpa_err {
                        max_sdpa_err = diff;
                    }
                }
            }
        }
        assert!(
            max_sdpa_err < 3e-3,
            "q4_sdpa_sparse_indexed_gqa prefill mismatch: {max_sdpa_err}"
        );
    }
}

#[test]
fn test_qwen4_decode_fusion_and_wy_deltanet() {
    let ctx = MetalContext::new().unwrap();
    let mut cache = HashMap::new();

    // 1. Fused qmv_mlx_q6_swiglu (F16 & BF16 scales) vs separate linear + swiglu
    for use_bf16 in [false, true] {
        let out_f = 512usize;
        let in_f = 256usize;
        let wg = make_q6_weight(out_f, in_f, 64, use_bf16);
        let wu = make_q6_weight(out_f, in_f, 64, use_bf16);
        let m_wg = ctx.bind_weight_matrix(&wg, &mut cache).unwrap();
        let m_wu = ctx.bind_weight_matrix(&wu, &mut cache).unwrap();
        let x: Vec<f32> = (0..in_f).map(|i| f16::from_f32(((i as f32) * 0.037).sin() * 0.4).to_f32()).collect();
        let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
        let mg = ctx.alloc_f16(out_f).unwrap();
        let mu = ctx.alloc_f16(out_f).unwrap();
        let m_fused = ctx.alloc_f16(out_f).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear(&mx, 1, &m_wg, None, &mg);
        b.encode_linear(&mx, 1, &m_wu, None, &mu);
        b.barrier();
        b.encode_swiglu_inplace(&mg, &mu, out_f);
        assert!(b.try_encode_qmv_swiglu(&mx, &m_wg, &m_wu, &m_fused));
        b.commit_and_wait();
        let err = mg
            .to_f32_vec_from_f16()
            .iter()
            .zip(m_fused.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(err < 3e-3, "qmv_mlx_q6_swiglu mismatch (bf16={use_bf16}): {err}");
    }

    // 2. High-occupancy Split-K q4_hc_down_silu_div_q6 (F16 & BF16) vs linear + silu_div_and_inject
    for use_bf16 in [false, true] {
        let hc = 4usize;
        let d = 512usize;
        let lowrank = 256usize;
        let out_f = lowrank + hc;
        let wd = make_q6_weight(out_f, hc * d, 64, use_bf16);
        let m_wd = ctx.bind_weight_matrix(&wd, &mut cache).unwrap();
        let x: Vec<f32> = (0..hc * d).map(|i| f16::from_f32(((i as f32) * 0.023).sin() * 0.35).to_f32()).collect();
        let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
        let m_down = ctx.alloc_f16(out_f).unwrap();
        let m_mid_ref = ctx.alloc_f16(lowrank).unwrap();
        let m_inj_ref = ctx.alloc_f32(hc).unwrap();
        let m_mid_f = ctx.alloc_f16(lowrank).unwrap();
        let m_inj_f = ctx.alloc_f32(hc).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear(&mx, 1, &m_wd, None, &m_down);
        b.barrier();
        b.encode_q4_hc_silu_div_and_inject(&m_down, &m_mid_ref, &m_inj_ref, 1, lowrank, hc, true);
        assert!(b.try_encode_q4_hc_down_silu_div_q6(&mx, &m_wd, &m_mid_f, &m_inj_f, lowrank, hc, true));
        b.commit_and_wait();
        let err_m = m_mid_ref
            .to_f32_vec_from_f16()
            .iter()
            .zip(m_mid_f.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        let err_i = m_inj_ref
            .as_f32_slice()
            .iter()
            .zip(m_inj_f.as_f32_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_m < 3e-3 && err_i < 3e-3, "q4_hc_down_silu_div_q6 mismatch (bf16={use_bf16}): mid={err_m}, inj={err_i}");
    }

    // 3. Fused q4_hc_inject_and_group_rms_norm_at_offset vs separate inject_add + group_rms_norm
    {
        let seq = 5usize;
        let hc = 4usize;
        let d = 512usize;
        let eps = 1e-6f32;
        let hyper: Vec<f32> = (0..seq * hc * d).map(|i| f16::from_f32(((i as f32) * 0.019).sin() * 0.5).to_f32()).collect();
        let x: Vec<f32> = (0..seq * d).map(|i| f16::from_f32(((i as f32) * 0.031).cos() * 0.4).to_f32()).collect();
        let inj: Vec<f32> = (0..seq * hc).map(|i| 0.5 + 0.3 * ((i as f32) * 0.17).sin()).collect();
        let w: Vec<f32> = (0..hc * d).map(|i| 0.8 + 0.4 * ((i as f32) * 0.013).cos()).collect();

        let m_h_ref = ctx.from_f16_of_f32_slice(&hyper).unwrap();
        let m_h_fus = ctx.from_f16_of_f32_slice(&hyper).unwrap();
        let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
        let minj = ctx.from_f32_slice(&inj).unwrap();
        let mw = ctx.from_f32_slice(&w).unwrap();
        let mo_ref = ctx.alloc_f16(seq * hc * d).unwrap();
        let mo_fus = ctx.alloc_f16(seq * hc * d).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.encode_q4_hc_inject_add(&m_h_ref, &mx, &minj, seq, hc, d);
        b.barrier();
        b.encode_q4_group_rms_norm_at_offset(&m_h_ref, 0, &mw, &mo_ref, seq, hc, d, eps);
        b.encode_q4_hc_inject_and_group_rms_norm_at_offset(&m_h_fus, 0, &mx, 0, &minj, 0, &mw, &mo_fus, seq, hc, d, eps);
        b.commit_and_wait();

        let err_h = m_h_ref.to_f32_vec_from_f16().iter().zip(m_h_fus.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_o = mo_ref.to_f32_vec_from_f16().iter().zip(mo_fus.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_h < 1e-3 && err_o < 2e-3, "q4_hc_inject_and_group_rms_norm mismatch: h={err_h}, o={err_o}");
    }

    // 4. 3-Stage Metal 4 Chunked WY DeltaNet Prefill (seq=137, 4 full chunks + 9-tok tail, non-zero init state!)
    //    vs gated_delta_recurrence_packed (checks BOTH y_out AND final state_io!)
    {
        let seq = 137usize;
        let hk = 4usize;
        let hv = 8usize;
        let dk = 128usize;
        let dv = 128usize;
        // L2-normalized q & k (matches real DeltaNet after encode_l2_norm_qk_deltanet!)
        let mut q: Vec<f32> = (0..seq * hk * dk).map(|i| ((i as f32) * 0.031).sin()).collect();
        let mut k: Vec<f32> = (0..seq * hk * dk).map(|i| ((i as f32) * 0.023).cos()).collect();
        for t in 0..seq * hk {
            let qn = q[t * dk..(t + 1) * dk].iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            let kn = k[t * dk..(t + 1) * dk].iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            for d in 0..dk {
                q[t * dk + d] = f16::from_f32(q[t * dk + d] / qn).to_f32();
                k[t * dk + d] = f16::from_f32(k[t * dk + d] / kn).to_f32();
            }
        }
        let v: Vec<f32> = (0..seq * hv * dv).map(|i| f16::from_f32(((i as f32) * 0.017).sin() * 0.35).to_f32()).collect();
        let a_in: Vec<f32> = (0..seq * hv).map(|i| f16::from_f32(((i as f32) * 0.07).sin() * 0.5 - 0.5).to_f32()).collect();
        let b_in: Vec<f32> = (0..seq * hv).map(|i| f16::from_f32(((i as f32) * 0.09).cos() * 0.8 - 1.0).to_f32()).collect();
        let a_log: Vec<f32> = (0..hv).map(|i| -2.5 - 0.2 * (i as f32)).collect();
        let dt_bias: Vec<f32> = (0..hv).map(|i| -0.3 + 0.1 * (i as f32)).collect();
        let init_st: Vec<f32> = (0..hv * dv * dk).map(|i| ((i as f32) * 0.011).sin() * 0.15).collect();

        let mq = ctx.from_f16_of_f32_slice(&q).unwrap();
        let mk = ctx.from_f16_of_f32_slice(&k).unwrap();
        let mv = ctx.from_f16_of_f32_slice(&v).unwrap();
        let ma = ctx.from_f16_of_f32_slice(&a_in).unwrap();
        let mb = ctx.from_f16_of_f32_slice(&b_in).unwrap();
        let mal = ctx.from_f32_slice(&a_log).unwrap();
        let mdt = ctx.from_f32_slice(&dt_bias).unwrap();
        let mst_ref = ctx.from_f32_slice(&init_st).unwrap();
        let mst_wy = ctx.from_f32_slice(&init_st).unwrap();
        let my_ref = ctx.alloc_f16(seq * hv * dv).unwrap();
        let my_wy = ctx.alloc_f16(seq * hv * dv).unwrap();
        let mwy_u = ctx.alloc_f16(seq * hv * dv).unwrap();
        let mwy_w = ctx.alloc_f16(seq * hv * dk).unwrap();
        let mwy_g = ctx.alloc_f32(seq * hv).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.encode_gated_delta_recurrence(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst_ref, &my_ref, seq, hk, hv, dk, dv);
        let used = b.try_encode_gated_delta_recurrence_wy(
            &mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst_wy, &my_wy, &mwy_u, &mwy_w, &mwy_g, seq, hk, hv, dk, dv,
        );
        b.commit_and_wait();
        assert!(used, "expected Metal 4 3-stage WY DeltaNet to run");

        let err_y = my_ref
            .to_f32_vec_from_f16()
            .iter()
            .zip(my_wy.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let err_st = mst_ref
            .as_f32_slice()
            .iter()
            .zip(mst_wy.as_f32_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_y < 5e-3 && err_st < 5e-3,
            "3-stage WY DeltaNet vs packed recurrence mismatch: y={err_y}, state={err_st}"
        );
    }
}

#[test]
#[ignore]
fn bench_qwen4_hotspots() {
    use std::time::Instant;
    let ctx = MetalContext::new().unwrap();
    let mut cache = HashMap::new();

    // 1. Q6 QMV throughput on Qwen4 decode shapes:
    //    - hcw.down [260, 8192] (x80/tok)
    //    - in_proj_qkv [8192, 2048] (x30/tok)
    //    - lm_head [248320, 2048] (x1/tok, argmax)
    for (name, out_f, in_f, reps_per_tok) in [
        ("hcw.down [260,8192]", 260usize, 8192usize, 80usize),
        ("in_proj_qkv [8192,2048]", 8192, 2048, 30),
        ("out_proj [2048,4096]", 2048, 4096, 40),
        ("lm_head [248320,2048]", 248320, 2048, 1),
    ] {
        let wm = make_q6_weight(out_f, in_f, 64, true);
        let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
        let mx = ctx.alloc_f16(in_f).unwrap();
        let mo = ctx.alloc_f16(out_f).unwrap();
        // warmup
        let b = ctx.begin_batch().unwrap();
        b.encode_linear(&mx, 1, &m_wm, None, &mo);
        b.commit_and_wait();

        let iters = if out_f > 50_000 { 20 } else { 200 };
        let t0 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..iters {
            b.encode_linear(&mx, 1, &m_wm, None, &mo);
            b.barrier();
        }
        b.commit_and_wait();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes = (out_f * in_f) as f64 * (6.0 / 8.0 + 4.0 / 64.0);
        let gbs = bytes / (us * 1e3);
        let tok_ms = us * reps_per_tok as f64 / 1000.0;
        println!("{name:26}: {us:7.1} us | {gbs:6.1} GB/s | x{reps_per_tok:2} = {tok_ms:5.2} ms/tok");
    }

    // 2. Q6 MoE decode (256 experts -> simulate 16 distinct experts, top_k=8, h=2048, inter=512)
    {
        let ne = 16usize;
        let top_k = 8usize;
        let h = 2048usize;
        let inter = 512usize;
        let mut make_st = |o: usize, i: usize| -> MetalStackedMoeWeights {
            let wm = make_q6_weight(ne * o, i, 64, true);
            match ctx.bind_weight_matrix(&wm, &mut cache).unwrap() {
                MetalWeightMatrix::Quantized { weight, scales, biases, byte_len, .. } => {
                    MetalStackedMoeWeights {
                        weight, scales, biases, num_experts: ne, out_features: o, in_features: i,
                        group_size: 64, bits: 6, scale_is_bf16: true, byte_len,
                    }
                }
                _ => unreachable!(),
            }
        };
        let wg = make_st(inter, h);
        let wu = make_st(inter, h);
        let wd = make_st(h, inter);
        let mx = ctx.alloc_f16(h).unwrap();
        let mids = ctx.from_u32_slice(&[0, 2, 4, 6, 8, 10, 12, 14]).unwrap();
        let mwts = ctx.from_f32_slice(&[0.125; 8]).unwrap();
        let mhid = ctx.alloc_f16(top_k * inter).unwrap();
        let msh = ctx.alloc_f16(h).unwrap();
        let mshg = ctx.from_f32_slice(&[0.5]).unwrap();
        let mout = ctx.alloc_f16(h).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &wg, &wu, &mhid, 1, top_k);
        b.barrier();
        b.encode_moe_q4_down_weighted_add_shared(&mhid, &mids, &mwts, &wd, &msh, &mshg, &mout, 1, top_k);
        b.commit_and_wait();

        let iters = 200;
        let t0 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..iters {
            b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &wg, &wu, &mhid, 1, top_k);
            b.barrier();
        }
        b.commit_and_wait();
        let us_gu = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes_gu = (2 * top_k * inter * h) as f64 * (6.0 / 8.0 + 4.0 / 64.0);
        println!("moe_q6_gate_up_swiglu     : {us_gu:7.1} us | {:6.1} GB/s | x40 = {:5.2} ms/tok", bytes_gu / (us_gu * 1e3), us_gu * 40.0 / 1000.0);

        let t1 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..iters {
            b.encode_moe_q4_down_weighted_add_shared(&mhid, &mids, &mwts, &wd, &msh, &mshg, &mout, 1, top_k);
            b.barrier();
        }
        b.commit_and_wait();
        let us_dn = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes_dn = (top_k * h * inter) as f64 * (6.0 / 8.0 + 4.0 / 64.0);
        println!("moe_q6_down_add_shared    : {us_dn:7.1} us | {:6.1} GB/s | x40 = {:5.2} ms/tok", bytes_dn / (us_dn * 1e3), us_dn * 40.0 / 1000.0);
    }

    // 3. DeltaNet prefill packed recurrence (seq=5000, hk=16, hv=32, dk=128, dv=128, x30 layers)
    {
        let seq = 5000usize;
        let hk = 16usize;
        let hv = 32usize;
        let dk = 128usize;
        let dv = 128usize;
        let mq = ctx.alloc_f16(seq * hk * dk).unwrap();
        let mk = ctx.alloc_f16(seq * hk * dk).unwrap();
        let mv = ctx.alloc_f16(seq * hv * dv).unwrap();
        let ma = ctx.alloc_f16(seq * hv).unwrap();
        let mb = ctx.alloc_f16(seq * hv).unwrap();
        let mal = ctx.alloc_f32(hv).unwrap();
        let mdt = ctx.alloc_f32(hv).unwrap();
        let mut mst = ctx.alloc_f32(hv * dv * dk).unwrap();
        mst.zero_fill();
        let my = ctx.alloc_f16(seq * hv * dv).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.encode_gated_delta_recurrence(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst, &my, seq, hk, hv, dk, dv);
        b.commit_and_wait();

        let iters = 10;
        let t0 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..iters {
            b.encode_gated_delta_recurrence(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst, &my, seq, hk, hv, dk, dv);
            b.barrier();
        }
        b.commit_and_wait();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!("deltanet_packed (seq=5000): {ms:7.2} ms/layer | x30 = {:6.1} ms total!", ms * 30.0);

        // Compare 3-Stage Metal 4 Chunked WY DeltaNet (seq=5000)
        let mwy_u = ctx.alloc_f16(seq * hv * dv).unwrap();
        let mwy_w = ctx.alloc_f16(seq * hv * dk).unwrap();
        let mwy_g = ctx.alloc_f32(seq * hv).unwrap();
        let b = ctx.begin_batch().unwrap();
        assert!(b.try_encode_gated_delta_recurrence_wy(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst, &my, &mwy_u, &mwy_w, &mwy_g, seq, hk, hv, dk, dv));
        b.commit_and_wait();
        let t1 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..iters {
            b.try_encode_gated_delta_recurrence_wy(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst, &my, &mwy_u, &mwy_w, &mwy_g, seq, hk, hv, dk, dv);
            b.barrier();
        }
        b.commit_and_wait();
        let ms_wy = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!("NEW deltanet_wy_m4 (5000) : {ms_wy:7.2} ms/layer | x30 = {:6.1} ms total!", ms_wy * 30.0);

        // Stage-by-stage breakdown of deltanet_wy_m4 (seq=5000)
        #[repr(C)] #[derive(Clone, Copy)]
        struct DP { seq_len: u32, num_k_heads: u32, num_v_heads: u32, head_k_dim: u32, head_v_dim: u32 }
        let dp = DP { seq_len: seq as u32, num_k_heads: hk as u32, num_v_heads: hv as u32, head_k_dim: dk as u32, head_v_dim: dv as u32 };
        let nc = seq.div_ceil(32);
        for (sname, pso, gx, gy) in [
            ("  WY stage1 prep ", "gated_delta_wy_prep_m4", nc, hv),
            ("  WY stage2 state", "gated_delta_wy_state_m4", dv / 32, hv),
            ("  WY stage3 intra", "gated_delta_wy_intra_m4", nc, hv),
        ] {
            let t = Instant::now();
            let b = ctx.begin_batch().unwrap();
            let pipe = ctx.lazy_pso(pso);
            for _ in 0..iters {
                b.encoder.setComputePipelineState(&pipe);
                if sname.contains("stage1") {
                    b.set_buf(&mk, 0); b.set_buf(&mv, 1); b.set_buf(&ma, 2); b.set_buf(&mb, 3);
                    b.set_buf(&mal, 4); b.set_buf(&mdt, 5); b.set_buf(&mwy_u, 6); b.set_buf(&mwy_w, 7); b.set_buf(&mwy_g, 8); b.set_bytes(&dp, 9);
                } else if sname.contains("stage2") {
                    b.set_buf(&mq, 0); b.set_buf(&mk, 1); b.set_buf(&mwy_u, 2); b.set_buf(&mwy_w, 3);
                    b.set_buf(&mwy_g, 4); b.set_buf(&mst, 5); b.set_buf(&my, 6); b.set_bytes(&dp, 7);
                } else {
                    b.set_buf(&mq, 0); b.set_buf(&mk, 1); b.set_buf(&mwy_u, 2); b.set_buf(&mwy_g, 3); b.set_buf(&my, 4); b.set_bytes(&dp, 5);
                }
                b.encoder.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: gx, height: gy, depth: 1 }, MTLSize { width: 128, height: 1, depth: 1 });
                b.barrier();
            }
            b.commit_and_wait();
            println!("{sname}: {:6.2} ms/layer", t.elapsed().as_secs_f64() * 1e3 / iters as f64);
        }
    }

    // 4. Remaining Qwen4 decode hotspots: router_gate [256,2048] BF16, q4_hc_up_sigmoid_mix_q6, q4_hc_inject+norm+silu, shared_gate+up
    {
        // router_gate [256, 2048] BF16
        let w_bf16: Vec<half::bf16> = vec![half::bf16::from_f32(0.01); 256 * 2048];
        let raw: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let wm_rg = WeightMatrix::Dense(crate::tensor::Tensor::from_bytes(raw, vec![256, 2048], DType::BF16).unwrap());
        let m_rg = ctx.bind_weight_matrix(&wm_rg, &mut cache).unwrap();
        let mx = ctx.alloc_f16(2048).unwrap();
        let mo_f32 = ctx.alloc_f32(256).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear_f32out(&mx, 1, &m_rg, None, &mo_f32);
        b.commit_and_wait();
        let t0 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..200 {
            b.encode_linear_f32out(&mx, 1, &m_rg, None, &mo_f32);
            b.barrier();
        }
        b.commit_and_wait();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
        println!("router_gate [256,2048]BF16: {us:7.1} us | {:6.1} GB/s | x40 = {:5.2} ms/tok", (256.0 * 2048.0 * 2.0) / (us * 1e3), us * 40.0 / 1000.0);

        // q4_hc_up_sigmoid_mix_q6 [8192, 256] x80
        let wm_up = make_q6_weight(8192, 256, 64, true);
        let m_up = ctx.bind_weight_matrix(&wm_up, &mut cache).unwrap();
        let mmid = ctx.alloc_f16(256).unwrap();
        let mnorm = ctx.alloc_f16(8192).unwrap();
        let mmix = ctx.alloc_f16(2048).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.try_encode_q4_hc_up_sigmoid_mix_q6(&mmid, &mnorm, &m_up, &mmix, 4, 2048, 256);
        b.commit_and_wait();
        let t0 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..200 {
            b.try_encode_q4_hc_up_sigmoid_mix_q6(&mmid, &mnorm, &m_up, &mmix, 4, 2048, 256);
            b.barrier();
        }
        b.commit_and_wait();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
        let bytes = (8192.0 * 256.0) * (6.0 / 8.0 + 4.0 / 64.0);
        println!("q4_hc_up_sigmoid_mix_q6   : {us:7.1} us | {:6.1} GB/s | x80 = {:5.2} ms/tok", bytes / (us * 1e3), us * 80.0 / 1000.0);

        // q4_hc_inject_add + q4_group_rms_norm + q4_hc_silu_div_and_inject (the 3 glue kernels x80)
        let mhyp = ctx.alloc_f16(8192).unwrap();
        let mproj = ctx.alloc_f16(2048).unwrap();
        let minj = ctx.alloc_f32(4).unwrap();
        let mhcw = ctx.alloc_f32(2048).unwrap();
        let mdown = ctx.alloc_f16(260).unwrap();
        let t0 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..200 {
            b.encode_q4_hc_inject_add(&mhyp, &mproj, &minj, 1, 4, 2048);
            b.barrier();
            b.encode_q4_group_rms_norm_at_offset(&mhyp, 0, &mhcw, &mnorm, 1, 4, 2048, 1e-6);
            b.barrier();
            b.encode_q4_hc_silu_div_and_inject(&mdown, &mmid, &minj, 1, 256, 4, true);
            b.barrier();
        }
        b.commit_and_wait();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
        println!("hc glue (3 kerns+3 barr)  : {us:7.1} us | x80 = {:5.2} ms/tok", us * 80.0 / 1000.0);

        // NEW fused q4_hc_down_silu_div_q6 [260, 8192] x80
        let wm_dn = make_q6_weight(260, 8192, 64, true);
        let m_dn = ctx.bind_weight_matrix(&wm_dn, &mut cache).unwrap();
        let b = ctx.begin_batch().unwrap();
        assert!(b.try_encode_q4_hc_down_silu_div_q6(&mnorm, &m_dn, &mmid, &minj, 256, 4, true));
        b.commit_and_wait();
        let t0 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..200 {
            b.try_encode_q4_hc_down_silu_div_q6(&mnorm, &m_dn, &mmid, &minj, 256, 4, true);
            b.barrier();
        }
        b.commit_and_wait();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
        let bytes = (260.0 * 8192.0) * (6.0 / 8.0 + 4.0 / 64.0);
        println!("NEW q4_hc_down_silu_div_q6: {us:7.1} us | {:6.1} GB/s | x80 = {:5.2} ms/tok", bytes / (us * 1e3), us * 80.0 / 1000.0);

        // NEW fused q4_hc_inject_and_group_rms_norm x80
        let mhcw4 = ctx.alloc_f32(8192).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_q4_hc_inject_and_group_rms_norm_at_offset(&mhyp, 0, &mproj, 0, &minj, 0, &mhcw4, &mnorm, 1, 4, 2048, 1e-6);
        b.commit_and_wait();
        let t0 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..200 {
            b.encode_q4_hc_inject_and_group_rms_norm_at_offset(&mhyp, 0, &mproj, 0, &minj, 0, &mhcw4, &mnorm, 1, 4, 2048, 1e-6);
            b.barrier();
        }
        b.commit_and_wait();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
        println!("NEW q4_hc_inject+rms_norm : {us:7.1} us | x80 = {:5.2} ms/tok", us * 80.0 / 1000.0);

        // small projections: in_proj_a/b [32,2048] x60, shared_expert_gate [1,2048] x40
        let wm_32 = make_q6_weight(32, 2048, 64, true);
        let m_32 = ctx.bind_weight_matrix(&wm_32, &mut cache).unwrap();
        let mo_32 = ctx.alloc_f16(32).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear(&mx, 1, &m_32, None, &mo_32);
        b.commit_and_wait();
        let t0 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..200 {
            b.encode_linear(&mx, 1, &m_32, None, &mo_32);
            b.barrier();
        }
        b.commit_and_wait();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
        println!("in_proj_a/b [32,2048] Q6  : {us:7.1} us | x60 = {:5.2} ms/tok", us * 60.0 / 1000.0);
    }

    // 5. Prefill seq=4976 breakdown: dense Q6 M4 GEMM, MoE gather Q6 BM=32, QSA topk + sparse SDPA
    {
        let seq = 4976usize;
        let dq = ctx.alloc_f16(4096 * 8192).unwrap();
        // Dense M4 GEMM representative: [8192, 2048] Q6 (x30 in_proj_qkv) + [260, 8192] (x80 hcw.down)
        for (name, out_f, in_f, reps) in [
            ("PF in_proj_qkv [8192,2048]", 8192usize, 2048usize, 30usize),
            ("PF hcw.down [260,8192]", 260, 8192, 80),
            ("PF hcw.up [8192,256]", 8192, 256, 80),
        ] {
            let wm = make_q6_weight(out_f, in_f, 64, true);
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let mx = ctx.alloc_f16(seq * in_f).unwrap();
            let mo = ctx.alloc_f16(seq * out_f).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear_with_scratch(&mx, seq, &m_wm, None, &mo, Some(&dq));
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..5 {
                b.encode_linear_with_scratch(&mx, seq, &m_wm, None, &mo, Some(&dq));
                b.barrier();
            }
            b.commit_and_wait();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
            println!("{name:26}: {ms:7.2} ms | x{reps:2} = {:6.1} ms", ms * reps as f64);
        }

        // QSA select_topk + sparse SDPA (seq=4976, 10 attention layers, n_blocks=1244, topk=512)
        let n_blocks = seq / 4;
        let topk = 512usize;
        let mq_idx = ctx.alloc_f32(seq * 4 * 128).unwrap();
        let mbk = ctx.alloc_f16(seq * 128).unwrap();
        let msc = ctx.alloc_f32(seq * n_blocks).unwrap();
        let msel = ctx.alloc_u32(seq * (topk + 1)).unwrap();
        let mq = ctx.alloc_f16(seq * 16 * 256).unwrap();
        let mk = ctx.alloc_f16(2 * seq * 256).unwrap();
        let mv = ctx.alloc_f16(2 * seq * 256).unwrap();
        let mout = ctx.alloc_f16(seq * 16 * 256).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_q4_qsa_select_topk(&mq_idx, &mbk, &msc, &msel, seq, 0, 4, 128, 4, n_blocks, topk);
        b.barrier();
        b.encode_q4_sdpa_sparse_indexed(&mq, &mk, &mv, &msel, &mout, 16, 2, 256, 0, seq, seq, topk + 1, 4);
        b.commit_and_wait();

        let t0 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..5 {
            b.encode_q4_qsa_select_topk(&mq_idx, &mbk, &msc, &msel, seq, 0, 4, 128, 4, n_blocks, topk);
            b.barrier();
        }
        b.commit_and_wait();
        let ms_sel = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
        println!("PF qsa_select_topk (5K)   : {ms_sel:7.2} ms | x10 = {:6.1} ms", ms_sel * 10.0);

        let t1 = Instant::now();
        let b = ctx.begin_batch().unwrap();
        for _ in 0..5 {
            b.encode_q4_sdpa_sparse_indexed(&mq, &mk, &mv, &msel, &mout, 16, 2, 256, 0, seq, seq, topk + 1, 4);
            b.barrier();
        }
        b.commit_and_wait();
        let ms_sdpa = t1.elapsed().as_secs_f64() * 1e3 / 5.0;
        println!("PF sparse_sdpa_gqa (5K)   : {ms_sdpa:7.2} ms | x10 = {:6.1} ms", ms_sdpa * 10.0);
    }
}

fn make_q8_weight(out_f: usize, in_f: usize, group_size: usize, bf16_sb: bool) -> WeightMatrix {
    let mut raw_w = Vec::with_capacity(out_f * in_f);
    let mut scales = Vec::with_capacity(out_f * (in_f / group_size));
    let mut biases = Vec::with_capacity(out_f * (in_f / group_size));
    for r in 0..out_f {
        for g in 0..(in_f / group_size) {
            scales.push(0.004 + 0.002 * (((r * 11 + g * 7) % 13) as f32 / 13.0));
            biases.push(-0.5 + 0.1 * (((r * 5 + g * 3) % 9) as f32 / 9.0));
        }
        for c in 0..in_f {
            raw_w.push(((r * 37 + c * 19 + 5) & 0xFF) as u8);
        }
    }
    let w_t = Tensor::from_bytes(raw_w, vec![out_f, in_f / 4], DType::U32).unwrap();
    let (s_t, b_t) = if bf16_sb {
        let sb: Vec<u8> = scales.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
        let bb: Vec<u8> = biases.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
        (
            Tensor::from_bytes(sb, vec![out_f, in_f / group_size], DType::BF16).unwrap(),
            Tensor::from_bytes(bb, vec![out_f, in_f / group_size], DType::BF16).unwrap(),
        )
    } else {
        let sb: Vec<u8> = scales.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
        let bb: Vec<u8> = biases.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
        (
            Tensor::from_bytes(sb, vec![out_f, in_f / group_size], DType::F16).unwrap(),
            Tensor::from_bytes(bb, vec![out_f, in_f / group_size], DType::F16).unwrap(),
        )
    };
    WeightMatrix::Quantized(QuantizedTensor::new(w_t, s_t, b_t, 8, group_size).unwrap())
}

#[test]
fn test_qwen4_mtp_and_verify_kernels() {
    let ctx = MetalContext::new().unwrap();
    let mut cache = HashMap::new();

    // 1. Small-batch Q6 and Q8 verification GEMM (`seq_len = 2, 4`, F16 & BF16 scales, F16 & F32 out)
    for seq in [2usize, 4usize] {
    for (bits, use_bf16) in [(6u32, false), (6, true), (8, false), (8, true)] {
        let out_f = 132usize;
        let in_f = 256usize;
        let wm = if bits == 6 {
            make_q6_weight(out_f, in_f, 64, use_bf16)
        } else {
            make_q8_weight(out_f, in_f, 64, use_bf16)
        };
        let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
        let x: Vec<f32> = (0..seq * in_f)
            .map(|i| f16::from_f32(((i as f32) * 0.029).sin() * 0.45).to_f32())
            .collect();
        let mut ref_out = vec![0.0f32; seq * out_f];
        crate::cpu_ops::linear(&x, seq, &wm, None, &mut ref_out).unwrap();

        let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
        let mo16 = ctx.alloc_f16(seq * out_f).unwrap();
        let mo32 = ctx.alloc_f32(seq * out_f).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear(&mx, seq, &m_wm, None, &mo16);
        b.encode_linear_f32out(&mx, seq, &m_wm, None, &mo32);
        b.commit_and_wait();

        let err16 = ref_out
            .iter()
            .zip(mo16.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        let err32 = ref_out
            .iter()
            .zip(mo32.as_f32_slice().iter())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(
            err16 < 3e-3 && err32 < 2e-3,
            "qmm_mlx_q{bits}_small mismatch (seq={seq}, bf16={use_bf16}): err16={err16}, err32={err32}"
        );
    }
    }
    // 1b. Small-batch Dense BF16 -> F32 (`linear_dense_bf16_small_f32out`)
    {
        let seq = 3usize;
        let out_f = 256usize;
        let in_f = 256usize;
        let w_bf16: Vec<half::bf16> = (0..out_f * in_f)
            .map(|i| half::bf16::from_f32(((i as f32) * 0.013).sin() * 0.3))
            .collect();
        let raw: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let wm = WeightMatrix::Dense(Tensor::from_bytes(raw, vec![out_f, in_f], DType::BF16).unwrap());
        let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
        let x: Vec<f32> = (0..seq * in_f).map(|i| f16::from_f32(((i as f32) * 0.021).cos() * 0.4).to_f32()).collect();
        let mut ref_out = vec![0.0f32; seq * out_f];
        crate::cpu_ops::linear(&x, seq, &wm, None, &mut ref_out).unwrap();
        let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
        let mo = ctx.alloc_f32(seq * out_f).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear_f32out(&mx, seq, &m_wm, None, &mo);
        b.commit_and_wait();
        let err = ref_out.iter().zip(mo.as_f32_slice().iter()).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f32, f32::max);
        assert!(err < 2e-3, "linear_dense_bf16_small_f32out mismatch: {err}");
    }

    // 2. Metal 4 Q8 prefill (`dequant_q8_to_f16` + M4 tensorop GEMM, `seq_len = 73`, BF16 scales)
    {
        let seq = 73usize;
        let out_f = 192usize;
        let in_f = 256usize;
        let wm = make_q8_weight(out_f, in_f, 64, true);
        let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
        let x: Vec<f32> = (0..seq * in_f)
            .map(|i| f16::from_f32(((i as f32) * 0.017).cos() * 0.4).to_f32())
            .collect();
        let mut ref_out = vec![0.0f32; seq * out_f];
        crate::cpu_ops::linear(&x, seq, &wm, None, &mut ref_out).unwrap();

        let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
        let mo = ctx.alloc_f16(seq * out_f).unwrap();
        let dq = ctx.alloc_f16(8 * 1024 * 1024).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear_with_scratch(&mx, seq, &m_wm, None, &mo, Some(&dq));
        b.commit_and_wait();
        let err = ref_out
            .iter()
            .zip(mo.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(err < 4e-3, "dequant_q8_to_f16 prefill GEMM mismatch: {err}");
    }

    // 3. Per-token snapshot verify kernels (conv1d + gated delta recurrence + PLE conv1d)
    // Verify that snapshot[t] from a 4-token batched call matches running (t+1) single-token steps!
    {
        let seq = 4usize;
        let qk_dim = 256usize;
        let v_dim = 512usize;
        let conv_dim = 2 * qk_dim + v_dim;
        let k_conv = 4usize;

        let qkv_in: Vec<f32> = (0..seq * conv_dim)
            .map(|i| f16::from_f32(((i as f32) * 0.031).sin() * 0.5).to_f32())
            .collect();
        let cw: Vec<f32> = (0..conv_dim * k_conv)
            .map(|i| 0.25 * ((i as f32) * 0.07).cos())
            .collect();
        let init_cs: Vec<f32> = (0..conv_dim * (k_conv - 1))
            .map(|i| 0.1 * ((i as f32) * 0.05).sin())
            .collect();

        let m_qkv = ctx.from_f16_of_f32_slice(&qkv_in).unwrap();
        let m_cw = ctx.from_f32_slice(&cw).unwrap();
        let m_cs_batch = ctx.from_f16_of_f32_slice(&init_cs).unwrap();
        let m_cs_snaps = ctx.alloc_f16(seq * conv_dim * (k_conv - 1)).unwrap();
        let mq = ctx.alloc_f16(seq * qk_dim).unwrap();
        let mk = ctx.alloc_f16(seq * qk_dim).unwrap();
        let mv = ctx.alloc_f16(seq * v_dim).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_causal_conv1d_silu_split_snap(
            &m_qkv, &m_cs_batch, &m_cw, &mq, &mk, &mv, &m_cs_snaps,
            seq, conv_dim, qk_dim, v_dim, k_conv,
        );
        b.commit_and_wait();

        let m_cs_step = ctx.from_f16_of_f32_slice(&init_cs).unwrap();
        let mq1 = ctx.alloc_f16(qk_dim).unwrap();
        let mk1 = ctx.alloc_f16(qk_dim).unwrap();
        let mv1 = ctx.alloc_f16(v_dim).unwrap();
        let cs_stride = conv_dim * (k_conv - 1);
        let cs_snaps_vec = m_cs_snaps.to_f32_vec_from_f16();
        let cs_final_vec = m_cs_batch.to_f32_vec_from_f16();
        for t in 0..seq {
            let m_in1 = ctx.from_f16_of_f32_slice(&qkv_in[t * conv_dim..(t + 1) * conv_dim]).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_causal_conv1d_silu_split(&m_in1, &m_cs_step, &m_cw, &mq1, &mk1, &mv1, 1, conv_dim, qk_dim, v_dim, k_conv);
            b.commit_and_wait();
            let snap_t = if t + 1 < seq {
                &cs_snaps_vec[t * cs_stride..(t + 1) * cs_stride]
            } else {
                &cs_final_vec[..]
            };
            let step_t = m_cs_step.to_f32_vec_from_f16();
            let err = snap_t.iter().zip(step_t.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-3, "causal_conv1d_silu_split_snap mismatch at t={t}: {err}");
        }

        // Gated DeltaNet packed recurrence snapshot parity (head_k=128, head_v=128)
        let num_k_heads = 2usize;
        let num_v_heads = 4usize;
        let head_k = 128usize;
        let head_v = 128usize;
        let ssm_elems = num_v_heads * head_k * head_v;
        let a_in: Vec<f32> = (0..seq * num_v_heads).map(|i| -0.5 + 0.1 * ((i as f32) * 0.2).sin()).collect();
        let b_in: Vec<f32> = (0..seq * num_v_heads).map(|i| 0.3 * ((i as f32) * 0.3).cos()).collect();
        let a_log: Vec<f32> = (0..num_v_heads).map(|i| -1.0 - 0.2 * i as f32).collect();
        let dt_b: Vec<f32> = (0..num_v_heads).map(|i| 0.1 * i as f32).collect();
        let init_ssm: Vec<f32> = (0..ssm_elems).map(|i| 0.05 * ((i as f32) * 0.013).sin()).collect();

        let ma = ctx.from_f16_of_f32_slice(&a_in).unwrap();
        let mb = ctx.from_f16_of_f32_slice(&b_in).unwrap();
        let mal = ctx.from_f32_slice(&a_log).unwrap();
        let mdt = ctx.from_f32_slice(&dt_b).unwrap();
        let m_ssm_batch = ctx.from_f32_slice(&init_ssm).unwrap();
        let m_ssm_snaps = ctx.alloc_f32(seq * ssm_elems).unwrap();
        let my_batch = ctx.alloc_f16(seq * num_v_heads * head_v).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.encode_gated_delta_recurrence_snap(
            &mq, &mk, &mv, &ma, &mb, &mal, &mdt, &m_ssm_batch, &my_batch, &m_ssm_snaps,
            seq, num_k_heads, num_v_heads, head_k, head_v,
        );
        b.commit_and_wait();

        let m_ssm_step = ctx.from_f32_slice(&init_ssm).unwrap();
        let my1 = ctx.alloc_f16(num_v_heads * head_v).unwrap();
        let q_vec = mq.to_f32_vec_from_f16();
        let k_vec = mk.to_f32_vec_from_f16();
        let v_vec = mv.to_f32_vec_from_f16();
        for t in 0..seq {
            let mq_t = ctx.from_f16_of_f32_slice(&q_vec[t * qk_dim..(t + 1) * qk_dim]).unwrap();
            let mk_t = ctx.from_f16_of_f32_slice(&k_vec[t * qk_dim..(t + 1) * qk_dim]).unwrap();
            let mv_t = ctx.from_f16_of_f32_slice(&v_vec[t * v_dim..(t + 1) * v_dim]).unwrap();
            let ma_t = ctx.from_f16_of_f32_slice(&a_in[t * num_v_heads..(t + 1) * num_v_heads]).unwrap();
            let mb_t = ctx.from_f16_of_f32_slice(&b_in[t * num_v_heads..(t + 1) * num_v_heads]).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_gated_delta_recurrence(
                &mq_t, &mk_t, &mv_t, &ma_t, &mb_t, &mal, &mdt, &m_ssm_step, &my1,
                1, num_k_heads, num_v_heads, head_k, head_v,
            );
            b.commit_and_wait();
            let snap_t = if t + 1 < seq {
                &m_ssm_snaps.as_f32_slice()[t * ssm_elems..(t + 1) * ssm_elems]
            } else {
                m_ssm_batch.as_f32_slice()
            };
            let err_s = snap_t.iter().zip(m_ssm_step.as_f32_slice().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let yb_t = &my_batch.to_f32_vec_from_f16()[t * v_dim..(t + 1) * v_dim];
            let err_y = yb_t.iter().zip(my1.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err_s < 1e-4 && err_y < 2e-3, "gated_delta_recurrence_snap mismatch at t={t}: s={err_s}, y={err_y}");
        }

        // PLE dilated conv1d snapshot parity
        let d_ple = 128usize;
        let k_ple = 3usize;
        let dil = 2usize;
        let hist = (k_ple - 1) * dil;
        let ple_in: Vec<f32> = (0..seq * d_ple).map(|i| f16::from_f32(((i as f32) * 0.041).sin() * 0.4).to_f32()).collect();
        let ple_ng: Vec<f32> = (0..seq * d_ple).map(|i| f16::from_f32(((i as f32) * 0.027).cos() * 0.35).to_f32()).collect();
        let ple_w: Vec<f32> = (0..d_ple * k_ple).map(|i| 0.3 * ((i as f32) * 0.09).cos()).collect();
        let ple_st: Vec<f32> = (0..d_ple * hist).map(|i| 0.1 * ((i as f32) * 0.03).sin()).collect();
        let base_out: Vec<f32> = (0..seq * d_ple).map(|i| f16::from_f32(((i as f32) * 0.02).cos() * 0.2).to_f32()).collect();

        let m_pin = ctx.from_f16_of_f32_slice(&ple_in).unwrap();
        let m_png = ctx.from_f16_of_f32_slice(&ple_ng).unwrap();
        let m_pw = ctx.from_f32_slice(&ple_w).unwrap();
        let m_pst_b = ctx.from_f16_of_f32_slice(&ple_st).unwrap();
        let m_pst_snaps = ctx.alloc_f16(seq * d_ple * hist).unwrap();
        let m_pout_b = ctx.from_f16_of_f32_slice(&base_out).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_q4_ple_dilated_conv_silu_add_snap(&m_pin, &m_png, &m_pst_b, &m_pw, &m_pout_b, &m_pst_snaps, seq, d_ple, k_ple, dil);
        b.commit_and_wait();

        let m_pst_s = ctx.from_f16_of_f32_slice(&ple_st).unwrap();
        let ple_snaps_vec = m_pst_snaps.to_f32_vec_from_f16();
        let ple_final_vec = m_pst_b.to_f32_vec_from_f16();
        for t in 0..seq {
            let m_in1 = ctx.from_f16_of_f32_slice(&ple_in[t * d_ple..(t + 1) * d_ple]).unwrap();
            let m_ng1 = ctx.from_f16_of_f32_slice(&ple_ng[t * d_ple..(t + 1) * d_ple]).unwrap();
            let m_out1 = ctx.from_f16_of_f32_slice(&base_out[t * d_ple..(t + 1) * d_ple]).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_q4_ple_dilated_conv_silu_add(&m_in1, &m_ng1, &m_pst_s, &m_pw, &m_out1, 1, d_ple, k_ple, dil);
            b.commit_and_wait();
            let snap_t = if t + 1 < seq {
                &ple_snaps_vec[t * d_ple * hist..(t + 1) * d_ple * hist]
            } else {
                &ple_final_vec[..]
            };
            let step_t = m_pst_s.to_f32_vec_from_f16();
            let err_st = snap_t.iter().zip(step_t.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let out_b = &m_pout_b.to_f32_vec_from_f16()[t * d_ple..(t + 1) * d_ple];
            let err_o = out_b.iter().zip(m_out1.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err_st < 1e-3 && err_o < 2e-3, "q4_ple_dilated_conv_snap mismatch at t={t}: st={err_st}, out={err_o}");
        }
    }

    // 4. q4_mtp_combine_eh parity
    {
        let seq = 3usize;
        let hc = 4usize;
        let h = 128usize;
        let e: Vec<f32> = (0..seq * h).map(|i| f16::from_f32(((i as f32) * 0.03).sin()).to_f32()).collect();
        let hp: Vec<f32> = (0..seq * hc * h).map(|i| f16::from_f32(((i as f32) * 0.05).cos()).to_f32()).collect();
        let me = ctx.from_f16_of_f32_slice(&e).unwrap();
        let mhp = ctx.from_f16_of_f32_slice(&hp).unwrap();
        let mout = ctx.alloc_f16(seq * hc * h).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_q4_mtp_combine_eh(&me, &mhp, &mout, seq, hc, h);
        b.commit_and_wait();
        let got = mout.to_f32_vec_from_f16();
        let mut max_err = 0.0f32;
        for t in 0..seq {
            for c in 0..hc {
                for j in 0..h {
                    let exp = e[t * h + j] + hp[(t * hc + c) * h + j];
                    let g = got[(t * hc + c) * h + j];
                    max_err = max_err.max((exp - g).abs());
                }
            }
        }
        assert!(max_err < 2e-3, "q4_mtp_combine_eh mismatch: {max_err}");
    }

    // 5. Fused small-batch (seq=2..=4) verify kernels: HC down, HC up, SwiGLU, LM-head argmax, Coalesced MoE Q6
    for seq in 2..=4usize {
        // 5a. q4_hc_down_silu_div_q6_small
        let hc = 4usize;
        let d = 256usize;
        let lr = 256usize;
        let wd = make_q6_weight(lr + hc, hc * d, 64, true);
        let m_wd = ctx.bind_weight_matrix(&wd, &mut cache).unwrap();
        let x: Vec<f32> = (0..seq * hc * d).map(|i| f16::from_f32(((i as f32) * 0.017).sin() * 0.4).to_f32()).collect();
        let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
        let m_dn = ctx.alloc_f16(seq * (lr + hc)).unwrap();
        let m_mid_ref = ctx.alloc_f16(seq * lr).unwrap();
        let m_inj_ref = ctx.alloc_f32(seq * hc).unwrap();
        let m_mid_f = ctx.alloc_f16(seq * lr).unwrap();
        let m_inj_f = ctx.alloc_f32(seq * hc).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear(&mx, seq, &m_wd, None, &m_dn);
        b.barrier();
        b.encode_q4_hc_silu_div_and_inject(&m_dn, &m_mid_ref, &m_inj_ref, seq, lr, hc, true);
        assert!(b.try_encode_q4_hc_down_silu_div_q6_small(&mx, &m_wd, &m_mid_f, &m_inj_f, seq, lr, hc, true));
        b.commit_and_wait();
        let em = m_mid_ref.to_f32_vec_from_f16().iter().zip(m_mid_f.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f32, f32::max);
        let ei = m_inj_ref.as_f32_slice().iter().zip(m_inj_f.as_f32_slice().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(em < 3e-3 && ei < 3e-3, "q4_hc_down_silu_div_q6_small mismatch (seq={seq}): mid={em} inj={ei}");

        // 5b. q4_hc_up_sigmoid_mix_q6_small
        let wu = make_q6_weight(hc * d, lr, 64, true);
        let m_wu = ctx.bind_weight_matrix(&wu, &mut cache).unwrap();
        let m_up_ref = ctx.alloc_f16(seq * hc * d).unwrap();
        let m_mix_ref = ctx.alloc_f16(seq * d).unwrap();
        let m_mix_f = ctx.alloc_f16(seq * d).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear(&m_mid_f, seq, &m_wu, None, &m_up_ref);
        b.barrier();
        b.encode_q4_hc_sigmoid_mix_mean(&m_up_ref, &mx, &m_mix_ref, seq, hc, d);
        assert!(b.try_encode_q4_hc_up_sigmoid_mix_q6_small(&m_mid_f, &mx, &m_wu, &m_mix_f, seq, hc, d, lr));
        b.commit_and_wait();
        let eu = m_mix_ref.to_f32_vec_from_f16().iter().zip(m_mix_f.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f32, f32::max);
        assert!(eu < 3e-3, "q4_hc_up_sigmoid_mix_q6_small mismatch (seq={seq}): {eu}");

        // 5c. qmm_mlx_q6_swiglu_small
        let wg = make_q6_weight(128, 256, 64, true);
        let wup = make_q6_weight(128, 256, 64, true);
        let m_wg = ctx.bind_weight_matrix(&wg, &mut cache).unwrap();
        let m_wup = ctx.bind_weight_matrix(&wup, &mut cache).unwrap();
        let mxs = ctx.from_f16_of_f32_slice(&x[..seq * 256]).unwrap();
        let mg = ctx.alloc_f16(seq * 128).unwrap();
        let mu = ctx.alloc_f16(seq * 128).unwrap();
        let mf = ctx.alloc_f16(seq * 128).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear(&mxs, seq, &m_wg, None, &mg);
        b.encode_linear(&mxs, seq, &m_wup, None, &mu);
        b.barrier();
        b.encode_swiglu_inplace(&mg, &mu, seq * 128);
        assert!(b.try_encode_qmm_swiglu_small(&mxs, seq, &m_wg, &m_wup, &mf));
        b.commit_and_wait();
        let es = mg.to_f32_vec_from_f16().iter().zip(mf.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f32, f32::max);
        assert!(es < 3e-3, "qmm_mlx_q6_swiglu_small mismatch (seq={seq}): {es}");

        // 5d. qmm_mlx_q6_small_argmax
        let wlm = make_q6_weight(1024, 256, 64, true);
        let m_wlm = ctx.bind_weight_matrix(&wlm, &mut cache).unwrap();
        let m_logits = ctx.alloc_f32(seq * 1024).unwrap();
        let m_pv = ctx.alloc_f32(seq * 256).unwrap();
        let m_pi = ctx.alloc_u32(seq * 256).unwrap();
        let m_ao = ctx.alloc_u32(seq).unwrap();
        let b = ctx.begin_batch().unwrap();
        b.encode_linear_f32out(&mxs, seq, &m_wlm, None, &m_logits);
        assert!(b.try_encode_qmm_lm_head_argmax_small(&mxs, seq, &m_wlm, &m_pv, &m_pi, &m_ao));
        b.commit_and_wait();
        let l_all = m_logits.as_f32_slice();
        let ao = m_ao.as_u32_slice();
        for t in 0..seq {
            let row = &l_all[t * 1024..(t + 1) * 1024];
            let exp_i = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            assert_eq!(ao[t], exp_i, "qmm_mlx_q6_small_argmax mismatch (seq={seq}, t={t})");
        }

        // 5e. moe_q6_small_coalesced (with realistic shared + unique experts!)
        let ne = 16usize;
        let inter = 128usize;
        let h = 256usize;
        let top_k = 4usize;
        let mut make_moe = |out_f: usize, in_f: usize| {
            let mut raw_w = Vec::with_capacity(ne * out_f * (in_f * 6 / 8));
            let mut sc = Vec::with_capacity(ne * out_f * (in_f / 64));
            let mut bi = Vec::with_capacity(ne * out_f * (in_f / 64));
            for e in 0..ne {
                for r in 0..out_f {
                    for g in 0..(in_f / 64) {
                        sc.push(half::bf16::from_f32(0.01 + 0.005 * (((e * 7 + r + g) % 5) as f32)));
                        bi.push(half::bf16::from_f32(-0.3 + 0.05 * (((e + r * 3 + g) % 7) as f32)));
                    }
                    for c in 0..(in_f * 6 / 8) {
                        raw_w.push(((e * 17 + r * 11 + c * 5) & 0xFF) as u8);
                    }
                }
            }
            let wt = Tensor::from_bytes(raw_w, vec![ne, out_f, in_f * 6 / 32], DType::U32).unwrap();
            let st = Tensor::from_bytes(sc.iter().flat_map(|v| v.to_le_bytes()).collect(), vec![ne, out_f, in_f / 64], DType::BF16).unwrap();
            let bt = Tensor::from_bytes(bi.iter().flat_map(|v| v.to_le_bytes()).collect(), vec![ne, out_f, in_f / 64], DType::BF16).unwrap();
            ctx.bind_stacked_q4_weights(&wt, &st, &bt, ne, out_f, in_f, 64, &mut cache).unwrap()
        };
        let sw_g = make_moe(inter, h);
        let sw_u = make_moe(inter, h);
        let sw_d = make_moe(h, inter);
        let ids: Vec<u32> = (0..seq as u32).flat_map(|t| [1u32, 3u32, (t * 2 + 5) % 16, (t * 3 + 7) % 16]).collect();
        let wts: Vec<f32> = (0..seq * top_k).map(|i| 0.1 + 0.05 * (i % 4) as f32).collect();
        let sh_out: Vec<f32> = (0..seq * h).map(|i| f16::from_f32(((i as f32) * 0.02).cos() * 0.3).to_f32()).collect();
        let sh_g: Vec<f32> = (0..seq).map(|t| 0.4 - 0.1 * t as f32).collect();

        let mids = ctx.from_u32_slice(&ids).unwrap();
        let mwts = ctx.from_f32_slice(&wts).unwrap();
        let msh = ctx.from_f16_of_f32_slice(&sh_out).unwrap();
        let msg = ctx.from_f32_slice(&sh_g).unwrap();
        let mhid_ref = ctx.alloc_f16(seq * top_k * inter).unwrap();
        let mout_ref = ctx.alloc_f16(seq * h).unwrap();
        let mhid_c = ctx.alloc_f16(seq * top_k * inter).unwrap();
        let mslots_c = ctx.alloc_f16(seq * top_k * h).unwrap();
        let mcoal = ctx.alloc_u32(641).unwrap();
        let mout_c = ctx.alloc_f16(seq * h).unwrap();

        let b = ctx.begin_batch().unwrap();
        b.encode_moe_q4_gate_up_swiglu(&mxs, &mids, &sw_g, &sw_u, &mhid_ref, seq, top_k);
        b.barrier();
        b.encode_moe_q4_down_weighted_add_shared(&mhid_ref, &mids, &mwts, &sw_d, &msh, &msg, &mout_ref, seq, top_k);
        assert!(b.try_encode_moe_q6_small_coalesced(&mxs, &mids, &mwts, &mcoal, &sw_g, &sw_u, &sw_d, &mhid_c, &mslots_c, &msh, &msg, &mout_c, seq, top_k));
        b.commit_and_wait();
        let emoe = mout_ref.to_f32_vec_from_f16().iter().zip(mout_c.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f32, f32::max);
        assert!(emoe < 4e-3, "moe_q6_small_coalesced mismatch (seq={seq}): {emoe}");
    }
}

#[test]
#[ignore]
fn bench_mtp_verify_breakdown() {
    use std::time::Instant;
    let ctx = MetalContext::new().unwrap();
    let mut cache = HashMap::new();
    println!("\n=== MTP VERIFY BREAKDOWN (seq = 1, 2, 3, 4) ===");

    // 1. Dense Q6 projections across seq=1..4
    for (name, out_f, in_f, reps, f32out) in [
        ("in_proj_qkv [8192,2048]", 8192usize, 2048usize, 30usize, false),
        ("hc_down     [260,8192] ", 260, 8192, 80, false),
        ("hc_up       [8192,256] ", 8192, 256, 80, false),
        ("lm_head  [248320,2048] ", 248320, 2048, 1, true),
    ] {
        let wm = make_q6_weight(out_f, in_f, 64, true);
        let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
        let mx = ctx.alloc_f16(4 * in_f).unwrap();
        let mo16 = ctx.alloc_f16(4 * out_f).unwrap();
        let mo32 = ctx.alloc_f32(4 * out_f).unwrap();
        print!("{name}:");
        for seq in 1..=4 {
            let iters = if out_f > 100_000 { 10 } else { 40 };
            let b = ctx.begin_batch().unwrap();
            if f32out { b.encode_linear_f32out(&mx, seq, &m_wm, None, &mo32); } else { b.encode_linear(&mx, seq, &m_wm, None, &mo16); }
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..iters {
                if f32out { b.encode_linear_f32out(&mx, seq, &m_wm, None, &mo32); } else { b.encode_linear(&mx, seq, &m_wm, None, &mo16); }
                b.barrier();
            }
            b.commit_and_wait();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            print!("  s{seq}={:5.2}ms(x{reps}={:5.2}ms)", ms, ms * reps as f64);
        }
        println!();
    }

    // 1b. NEW fused HC down / HC up / lm_head argmax at seq=2..4
    {
        let wd = make_q6_weight(260, 8192, 64, true);
        let m_wd = ctx.bind_weight_matrix(&wd, &mut cache).unwrap();
        let mx = ctx.alloc_f16(4 * 8192).unwrap();
        let mmid = ctx.alloc_f16(4 * 256).unwrap();
        let minj = ctx.alloc_f32(4 * 4).unwrap();
        print!("NEW hc_down_small (x80):");
        for seq in 2..=4 {
            let b = ctx.begin_batch().unwrap();
            assert!(b.try_encode_q4_hc_down_silu_div_q6_small(&mx, &m_wd, &mmid, &minj, seq, 256, 4, true));
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..40 {
                b.try_encode_q4_hc_down_silu_div_q6_small(&mx, &m_wd, &mmid, &minj, seq, 256, 4, true);
                b.barrier();
            }
            b.commit_and_wait();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 40.0;
            print!("  s{seq}={:5.2}ms(x80={:5.2}ms)", ms, ms * 80.0);
        }
        println!();

        let wu = make_q6_weight(8192, 256, 64, true);
        let m_wu = ctx.bind_weight_matrix(&wu, &mut cache).unwrap();
        let mmix = ctx.alloc_f16(4 * 2048).unwrap();
        print!("NEW hc_up_small   (x80):");
        for seq in 2..=4 {
            let b = ctx.begin_batch().unwrap();
            assert!(b.try_encode_q4_hc_up_sigmoid_mix_q6_small(&mmid, &mx, &m_wu, &mmix, seq, 4, 2048, 256));
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..40 {
                b.try_encode_q4_hc_up_sigmoid_mix_q6_small(&mmid, &mx, &m_wu, &mmix, seq, 4, 2048, 256);
                b.barrier();
            }
            b.commit_and_wait();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 40.0;
            print!("  s{seq}={:5.2}ms(x80={:5.2}ms)", ms, ms * 80.0);
        }
        println!();

        let wlm = make_q6_weight(248320, 2048, 64, true);
        let m_wlm = ctx.bind_weight_matrix(&wlm, &mut cache).unwrap();
        let mxl = ctx.alloc_f16(4 * 2048).unwrap();
        let mpv = ctx.alloc_f32(4 * 256).unwrap();
        let mpi = ctx.alloc_u32(4 * 256).unwrap();
        let mao = ctx.alloc_u32(4).unwrap();
        print!("NEW lm_head argmax (x1):");
        for seq in 2..=4 {
            let b = ctx.begin_batch().unwrap();
            assert!(b.try_encode_qmm_lm_head_argmax_small(&mxl, seq, &m_wlm, &mpv, &mpi, &mao));
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..10 {
                b.try_encode_qmm_lm_head_argmax_small(&mxl, seq, &m_wlm, &mpv, &mpi, &mao);
                b.barrier();
            }
            b.commit_and_wait();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
            print!("  s{seq}={:5.2}ms", ms);
        }
        println!();
    }

    // 2. MoE Q6 routed experts (256 experts, top_k=8, inter=512, hidden=2048) x40
    {
        let ne = 256usize;
        let inter = 512usize;
        let h = 2048usize;
        let mut make_moe_q6 = |out_f: usize, in_f: usize| {
            let raw_w = vec![0x55u8; ne * out_f * (in_f * 6 / 8)];
            let sb = vec![0x3Cu8; ne * out_f * (in_f / 64) * 2];
            let wt = Tensor::from_bytes(raw_w, vec![ne, out_f, in_f * 6 / 32], DType::U32).unwrap();
            let st = Tensor::from_bytes(sb.clone(), vec![ne, out_f, in_f / 64], DType::BF16).unwrap();
            let bt = Tensor::from_bytes(sb, vec![ne, out_f, in_f / 64], DType::BF16).unwrap();
            ctx.bind_stacked_q4_weights(&wt, &st, &bt, ne, out_f, in_f, 64, &mut cache).unwrap()
        };
        let sw_g = make_moe_q6(inter, h);
        let sw_u = make_moe_q6(inter, h);
        let sw_d = make_moe_q6(h, inter);
        let mx = ctx.alloc_f16(4 * h).unwrap();
        let mhid = ctx.alloc_f16(4 * 8 * inter).unwrap();
        let msh = ctx.alloc_f16(4 * h).unwrap();
        let msg = ctx.alloc_f32(4).unwrap();
        let mout = ctx.alloc_f16(4 * h).unwrap();
        // Realistic: ~50% overlap across consecutive tokens (e.g. 4 shared + 4 fresh per tok)
        let ids_vec: Vec<u32> = (0..4u32).flat_map(|t| (0..8u32).map(move |k| if k < 4 { k * 7 } else { (t * 4 + k) * 9 % 256 })).collect();
        let wts_vec = vec![0.125f32; 4 * 8];
        let mids = ctx.from_u32_slice(&ids_vec).unwrap();
        let mwts = ctx.from_f32_slice(&wts_vec).unwrap();
        print!("MoE Q6 (g+u+d, x40)    :");
        for seq in 1..=4 {
            let b = ctx.begin_batch().unwrap();
            b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &sw_g, &sw_u, &mhid, seq, 8);
            b.barrier();
            b.encode_moe_q4_down_weighted_add_shared(&mhid, &mids, &mwts, &sw_d, &msh, &msg, &mout, seq, 8);
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..20 {
                b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &sw_g, &sw_u, &mhid, seq, 8);
                b.barrier();
                b.encode_moe_q4_down_weighted_add_shared(&mhid, &mids, &mwts, &sw_d, &msh, &msg, &mout, seq, 8);
                b.barrier();
            }
            b.commit_and_wait();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
            print!("  s{seq}={:5.2}ms(x40={:5.2}ms)", ms, ms * 40.0);
        }
        println!();

        let mcoal = ctx.alloc_u32(641).unwrap();
        let mslots = ctx.alloc_f16(4 * 8 * h).unwrap();
        print!("NEW MoE coalesced (x40):");
        for seq in 2..=4 {
            let b = ctx.begin_batch().unwrap();
            assert!(b.try_encode_moe_q6_small_coalesced(&mx, &mids, &mwts, &mcoal, &sw_g, &sw_u, &sw_d, &mhid, &mslots, &msh, &msg, &mout, seq, 8));
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..20 {
                b.try_encode_moe_q6_small_coalesced(&mx, &mids, &mwts, &mcoal, &sw_g, &sw_u, &sw_d, &mhid, &mslots, &msh, &msg, &mout, seq, 8);
                b.barrier();
            }
            b.commit_and_wait();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
            print!("  s{seq}={:5.2}ms(x40={:5.2}ms)", ms, ms * 40.0);
        }
        println!();
    }

    // 3. DeltaNet packed_snap (Hv=32, Hk=16, Dk=128, Dv=128) x30
    {
        let mq = ctx.alloc_f16(4 * 16 * 128).unwrap();
        let mk = ctx.alloc_f16(4 * 16 * 128).unwrap();
        let mv = ctx.alloc_f16(4 * 32 * 128).unwrap();
        let ma = ctx.alloc_f16(4 * 32).unwrap();
        let mb = ctx.alloc_f16(4 * 32).unwrap();
        let mal = ctx.alloc_f32(32).unwrap();
        let mdt = ctx.alloc_f32(32).unwrap();
        let mst = ctx.alloc_f32(32 * 128 * 128).unwrap();
        let msn = ctx.alloc_f32(4 * 32 * 128 * 128).unwrap();
        let my = ctx.alloc_f16(4 * 32 * 128).unwrap();
        print!("DeltaNet snap (x30)    :");
        for seq in 1..=4 {
            let b = ctx.begin_batch().unwrap();
            b.encode_gated_delta_recurrence_snap(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst, &my, &msn, seq, 16, 32, 128, 128);
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..30 {
                b.encode_gated_delta_recurrence_snap(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst, &my, &msn, seq, 16, 32, 128, 128);
                b.barrier();
            }
            b.commit_and_wait();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 30.0;
            print!("  s{seq}={:5.2}ms(x30={:5.2}ms)", ms, ms * 30.0);
        }
        println!();
    }
}

#[test]
fn test_metal_vs_cpu_kv_quant_q8_and_q4_sdpa_parity() {
    let ctx = MetalContext::new().expect("MetalContext::new");

    let n_heads = 8usize;
    let n_kv_heads = 2usize;
    let head_dim = 128usize;
    let max_seq_len = 64usize;
    let seq_len = 41usize;
    let groups_per_vec = head_dim / 32;

    // Deterministic smooth K, V, and Q tensors.
    let kv_elems = n_kv_heads * max_seq_len * head_dim;
    let mut k_f32 = vec![0.0f32; kv_elems];
    let mut v_f32 = vec![0.0f32; kv_elems];
    for kh in 0..n_kv_heads {
        for t in 0..seq_len {
            for d in 0..head_dim {
                let idx = (kh * max_seq_len + t) * head_dim + d;
                k_f32[idx] = ((kh * 31 + t * 17 + d * 7) as f32 * 0.13).sin() * 0.75;
                v_f32[idx] = ((kh * 19 + t * 23 + d * 11) as f32 * 0.11).cos() * 0.65;
            }
        }
    }
    let q_f32: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| (i as f32 * 0.19).sin() * 0.5)
        .collect();

    let k_buf = ctx.from_f16_of_f32_slice(&k_f32).unwrap();
    let v_buf = ctx.from_f16_of_f32_slice(&v_f32).unwrap();
    let q_buf = ctx.from_f16_of_f32_slice(&q_f32).unwrap();

    // --- 1. Q8_0 quantize -> dequantize + fused sdpa_decode_kv_q8_0 ---
    let k_q8 = ctx.alloc_tracked_bytes(kv_elems).unwrap();
    let k_q8_s = ctx.alloc_f16(n_kv_heads * max_seq_len * groups_per_vec).unwrap();
    let v_q8 = ctx.alloc_tracked_bytes(kv_elems).unwrap();
    let v_q8_s = ctx.alloc_f16(n_kv_heads * max_seq_len * groups_per_vec).unwrap();
    let k_dq8 = ctx.alloc_f16(kv_elems).unwrap();
    let v_dq8 = ctx.alloc_f16(kv_elems).unwrap();
    let out_q8 = ctx.alloc_f16(n_heads * head_dim).unwrap();

    let batch = ctx.begin_batch().unwrap();
    batch.encode_kv_quantize_q8(&k_buf, &k_q8, &k_q8_s, n_kv_heads, max_seq_len, head_dim, 0, seq_len);
    batch.encode_kv_quantize_q8(&v_buf, &v_q8, &v_q8_s, n_kv_heads, max_seq_len, head_dim, 0, seq_len);
    batch.barrier();
    batch.encode_kv_dequantize_q8(&k_q8, &k_q8_s, &k_dq8, n_kv_heads, max_seq_len, head_dim, 0, seq_len);
    batch.encode_kv_dequantize_q8(&v_q8, &v_q8_s, &v_dq8, n_kv_heads, max_seq_len, head_dim, 0, seq_len);
    batch.encode_sdpa_decode_kv_q8(
        &q_buf, &k_q8, &k_q8_s, &v_q8, &v_q8_s, &out_q8,
        n_heads, n_kv_heads, head_dim, seq_len - 1, max_seq_len,
    );
    batch.commit_and_wait();

    let k_dq8_f32: Vec<f32> = k_dq8.as_u16_slice().iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let v_dq8_f32: Vec<f32> = v_dq8.as_u16_slice().iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let mut max_q8_rt_err = 0.0f32;
    for kh in 0..n_kv_heads {
        for t in 0..seq_len {
            for d in 0..head_dim {
                let idx = (kh * max_seq_len + t) * head_dim + d;
                max_q8_rt_err = max_q8_rt_err.max((k_dq8_f32[idx] - k_f32[idx]).abs());
            }
        }
    }
    assert!(max_q8_rt_err < 1e-2, "Q8 KV roundtrip error too high: {max_q8_rt_err}");

    let mut cpu_q8_out = vec![0.0f32; n_heads * head_dim];
    cpu_ops::sdpa_causal(
        &q_f32, &k_dq8_f32, &v_dq8_f32,
        n_heads, n_kv_heads, head_dim, seq_len - 1, 1, max_seq_len, &mut cpu_q8_out,
    )
    .unwrap();
    let gpu_q8_out: Vec<f32> = out_q8.as_u16_slice().iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let max_q8_sdpa_err = gpu_q8_out
        .iter()
        .zip(&cpu_q8_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_q8_sdpa_err < 1e-3,
        "Q8 fused SDPA vs CPU dequant SDPA parity failed: {max_q8_sdpa_err}"
    );

    // --- 2. Q4_0 quantize -> dequantize + fused sdpa_decode_kv_q4_0 ---
    let k_q4 = ctx.alloc_tracked_bytes(kv_elems / 2).unwrap();
    let k_q4_s = ctx.alloc_f16(n_kv_heads * max_seq_len * groups_per_vec).unwrap();
    let k_q4_b = ctx.alloc_f16(n_kv_heads * max_seq_len * groups_per_vec).unwrap();
    let v_q4 = ctx.alloc_tracked_bytes(kv_elems / 2).unwrap();
    let v_q4_s = ctx.alloc_f16(n_kv_heads * max_seq_len * groups_per_vec).unwrap();
    let v_q4_b = ctx.alloc_f16(n_kv_heads * max_seq_len * groups_per_vec).unwrap();
    let k_dq4 = ctx.alloc_f16(kv_elems).unwrap();
    let v_dq4 = ctx.alloc_f16(kv_elems).unwrap();
    let out_q4 = ctx.alloc_f16(n_heads * head_dim).unwrap();

    let batch = ctx.begin_batch().unwrap();
    batch.encode_kv_quantize_q4(&k_buf, &k_q4, &k_q4_s, &k_q4_b, n_kv_heads, max_seq_len, head_dim, 0, seq_len);
    batch.encode_kv_quantize_q4(&v_buf, &v_q4, &v_q4_s, &v_q4_b, n_kv_heads, max_seq_len, head_dim, 0, seq_len);
    batch.barrier();
    batch.encode_kv_dequantize_q4(&k_q4, &k_q4_s, &k_q4_b, &k_dq4, n_kv_heads, max_seq_len, head_dim, 0, seq_len);
    batch.encode_kv_dequantize_q4(&v_q4, &v_q4_s, &v_q4_b, &v_dq4, n_kv_heads, max_seq_len, head_dim, 0, seq_len);
    batch.encode_sdpa_decode_kv_q4(
        &q_buf, &k_q4, &k_q4_s, &k_q4_b, &v_q4, &v_q4_s, &v_q4_b, &out_q4,
        n_heads, n_kv_heads, head_dim, seq_len - 1, max_seq_len,
    );
    batch.commit_and_wait();

    let k_dq4_f32: Vec<f32> = k_dq4.as_u16_slice().iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let v_dq4_f32: Vec<f32> = v_dq4.as_u16_slice().iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let mut cpu_q4_out = vec![0.0f32; n_heads * head_dim];
    cpu_ops::sdpa_causal(
        &q_f32, &k_dq4_f32, &v_dq4_f32,
        n_heads, n_kv_heads, head_dim, seq_len - 1, 1, max_seq_len, &mut cpu_q4_out,
    )
    .unwrap();
    let gpu_q4_out: Vec<f32> = out_q4.as_u16_slice().iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let max_q4_sdpa_err = gpu_q4_out
        .iter()
        .zip(&cpu_q4_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_q4_sdpa_err < 1e-3,
        "Q4 fused SDPA vs CPU dequant SDPA parity failed: {max_q4_sdpa_err}"
    );
}

#[test]
fn test_metal_vs_cpu_gguf_q8_0_q4_k_q6_k_parity() {
    let ctx = MetalContext::new().expect("MetalContext::new");

    let out_f = 16usize;
    let in_f = 512usize; // 2 super-blocks of 256, 16 blocks of 32
    let seq_len = 3usize;

    let x_f32: Vec<f32> = (0..seq_len * in_f)
        .map(|i| ((i as f32 * 0.13).sin()) * 0.5)
        .collect();
    let x_buf = ctx.from_f16_of_f32_slice(&x_f32).unwrap();
    // Quantize x through F16 so CPU reference matches GPU F16 inputs cleanly.
    let x_f16_f32: Vec<f32> = x_f32.iter().map(|&v| f16::from_f32(v).to_f32()).collect();

    // --- 1. Q8_0 (32 weights / 34 bytes) ---
    let n_blk_q8 = in_f / 32;
    let mut raw_q8 = vec![0u8; out_f * n_blk_q8 * 34];
    let mut ref_w_q8 = vec![0.0f32; out_f * in_f];
    for r in 0..out_f {
        for b in 0..n_blk_q8 {
            let off = (r * n_blk_q8 + b) * 34;
            let d = f16::from_f32(0.015 + ((r + b) % 5) as f32 * 0.004);
            raw_q8[off..off + 2].copy_from_slice(&d.to_le_bytes());
            for l in 0..32 {
                let q = (((r * 13 + b * 7 + l * 5) % 200) as i32 - 100) as i8;
                raw_q8[off + 2 + l] = q as u8;
                ref_w_q8[r * in_f + b * 32 + l] = d.to_f32() * (q as f32);
            }
        }
    }
    let mut w_q8_buf = ctx.alloc_tracked_bytes(raw_q8.len()).unwrap();
    w_q8_buf.as_bytes_mut().copy_from_slice(&raw_q8);
    let w_q8 = MetalWeightMatrix::Gguf {
        weight: w_q8_buf,
        quant_type: GgmlQuantType::Q8_0,
        out_features: out_f,
        in_features: in_f,
        byte_len: raw_q8.len(),
    };
    let out_q8 = ctx.alloc_f32(seq_len * out_f).unwrap();
    let batch = ctx.begin_batch().unwrap();
    batch.encode_linear_f32out(&x_buf, seq_len, &w_q8, None, &out_q8);
    batch.commit_and_wait();

    let mut max_err_q8 = 0.0f32;
    for t in 0..seq_len {
        for r in 0..out_f {
            let mut acc = 0.0f32;
            for k in 0..in_f {
                acc += x_f16_f32[t * in_f + k] * ref_w_q8[r * in_f + k];
            }
            max_err_q8 = max_err_q8.max((out_q8.as_f32_slice()[t * out_f + r] - acc).abs());
        }
    }
    assert!(max_err_q8 < 1e-3, "GGUF Q8_0 parity failed: {max_err_q8}");

    // --- 2. Q4_K (256 weights / 144 bytes) ---
    let n_blk_k = in_f / 256;
    let mut raw_q4k = vec![0u8; out_f * n_blk_k * 144];
    let mut ref_w_q4k = vec![0.0f32; out_f * in_f];
    let get_sm = |j: usize, sc: &[u8]| -> (u8, u8) {
        if j < 4 {
            (sc[j] & 63, sc[j + 4] & 63)
        } else {
            (
                (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4),
                (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
            )
        }
    };
    for r in 0..out_f {
        for b in 0..n_blk_k {
            let off = (r * n_blk_k + b) * 144;
            let d = f16::from_f32(0.012 + ((r + b) % 3) as f32 * 0.005);
            let dmin = f16::from_f32(0.009 + (r % 4) as f32 * 0.003);
            raw_q4k[off..off + 2].copy_from_slice(&d.to_le_bytes());
            raw_q4k[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
            for i in 0..12 {
                raw_q4k[off + 4 + i] = ((r * 17 + b * 11 + i * 29) & 0xFF) as u8;
            }
            for i in 0..128 {
                raw_q4k[off + 16 + i] = ((r * 31 + b * 13 + i * 19) & 0xFF) as u8;
            }
            let sc_bytes = &raw_q4k[off + 4..off + 16];
            let qs_bytes = &raw_q4k[off + 16..off + 144];
            for chunk in 0..4 {
                let (sc0, m0) = get_sm(chunk * 2, sc_bytes);
                let (sc1, m1) = get_sm(chunk * 2 + 1, sc_bytes);
                for l in 0..32 {
                    let qb = qs_bytes[chunk * 32 + l];
                    let k0 = b * 256 + chunk * 64 + l;
                    ref_w_q4k[r * in_f + k0] = d.to_f32() * (sc0 as f32) * ((qb & 0xF) as f32) - dmin.to_f32() * (m0 as f32);
                    ref_w_q4k[r * in_f + k0 + 32] = d.to_f32() * (sc1 as f32) * ((qb >> 4) as f32) - dmin.to_f32() * (m1 as f32);
                }
            }
        }
    }
    let mut w_q4k_buf = ctx.alloc_tracked_bytes(raw_q4k.len()).unwrap();
    w_q4k_buf.as_bytes_mut().copy_from_slice(&raw_q4k);
    let w_q4k = MetalWeightMatrix::Gguf {
        weight: w_q4k_buf,
        quant_type: GgmlQuantType::Q4K,
        out_features: out_f,
        in_features: in_f,
        byte_len: raw_q4k.len(),
    };
    let out_q4k = ctx.alloc_f32(seq_len * out_f).unwrap();
    let batch = ctx.begin_batch().unwrap();
    batch.encode_linear_f32out(&x_buf, seq_len, &w_q4k, None, &out_q4k);
    batch.commit_and_wait();

    let mut max_err_q4k = 0.0f32;
    for t in 0..seq_len {
        for r in 0..out_f {
            let mut acc = 0.0f32;
            for k in 0..in_f {
                acc += x_f16_f32[t * in_f + k] * ref_w_q4k[r * in_f + k];
            }
            max_err_q4k = max_err_q4k.max((out_q4k.as_f32_slice()[t * out_f + r] - acc).abs());
        }
    }
    assert!(max_err_q4k < 1e-3, "GGUF Q4_K parity failed: {max_err_q4k}");

    // --- 3. Q6_K (256 weights / 210 bytes) ---
    let mut raw_q6k = vec![0u8; out_f * n_blk_k * 210];
    let mut ref_w_q6k = vec![0.0f32; out_f * in_f];
    for r in 0..out_f {
        for b in 0..n_blk_k {
            let off = (r * n_blk_k + b) * 210;
            for i in 0..128 {
                raw_q6k[off + i] = ((r * 23 + b * 7 + i * 11) & 0xFF) as u8;
            }
            for i in 0..64 {
                raw_q6k[off + 128 + i] = ((r * 19 + b * 5 + i * 29) & 0xFF) as u8;
            }
            for i in 0..16 {
                raw_q6k[off + 192 + i] = (((r * 7 + b * 3 + i * 13) % 60) as i32 - 30) as i8 as u8;
            }
            let d = f16::from_f32(0.008 + ((r + b) % 4) as f32 * 0.002);
            raw_q6k[off + 208..off + 210].copy_from_slice(&d.to_le_bytes());

            let ql = &raw_q6k[off..off + 128];
            let qh = &raw_q6k[off + 128..off + 192];
            let sc = &raw_q6k[off + 192..off + 208];
            for half_idx in 0..2 {
                let ql_off = half_idx * 64;
                let qh_off = half_idx * 32;
                let sc_off = half_idx * 8;
                let k_off = b * 256 + half_idx * 128;
                for l in 0..32 {
                    let is = l / 16;
                    let ql0 = ql[ql_off + l];
                    let ql1 = ql[ql_off + l + 32];
                    let qhb = qh[qh_off + l];
                    let q1 = ((ql0 & 0xF) | ((qhb & 3) << 4)) as i32 - 32;
                    let q2 = ((ql1 & 0xF) | (((qhb >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql0 >> 4)  | (((qhb >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql1 >> 4)  | (((qhb >> 6) & 3) << 4)) as i32 - 32;
                    ref_w_q6k[r * in_f + k_off + l]      = d.to_f32() * (sc[sc_off + is] as i8 as f32) * (q1 as f32);
                    ref_w_q6k[r * in_f + k_off + l + 32] = d.to_f32() * (sc[sc_off + is + 2] as i8 as f32) * (q2 as f32);
                    ref_w_q6k[r * in_f + k_off + l + 64] = d.to_f32() * (sc[sc_off + is + 4] as i8 as f32) * (q3 as f32);
                    ref_w_q6k[r * in_f + k_off + l + 96] = d.to_f32() * (sc[sc_off + is + 6] as i8 as f32) * (q4 as f32);
                }
            }
        }
    }
    let mut w_q6k_buf = ctx.alloc_tracked_bytes(raw_q6k.len()).unwrap();
    w_q6k_buf.as_bytes_mut().copy_from_slice(&raw_q6k);
    let w_q6k = MetalWeightMatrix::Gguf {
        weight: w_q6k_buf,
        quant_type: GgmlQuantType::Q6K,
        out_features: out_f,
        in_features: in_f,
        byte_len: raw_q6k.len(),
    };
    let out_q6k = ctx.alloc_f32(seq_len * out_f).unwrap();
    let batch = ctx.begin_batch().unwrap();
    batch.encode_linear_f32out(&x_buf, seq_len, &w_q6k, None, &out_q6k);
    batch.commit_and_wait();

    let mut max_err_q6k = 0.0f32;
    for t in 0..seq_len {
        for r in 0..out_f {
            let mut acc = 0.0f32;
            for k in 0..in_f {
                acc += x_f16_f32[t * in_f + k] * ref_w_q6k[r * in_f + k];
            }
            max_err_q6k = max_err_q6k.max((out_q6k.as_f32_slice()[t * out_f + r] - acc).abs());
        }
    }
    assert!(max_err_q6k < 1e-3, "GGUF Q6_K parity failed: {max_err_q6k}");

    // --- 4. Metal 4 Neural Accelerator two-stage GGUF prefill (seq_len=32 with dequant_scratch) ---
    let prefill_seq = 32usize;
    let xp_f32: Vec<f32> = (0..prefill_seq * in_f)
        .map(|i| ((i as f32 * 0.09).cos()) * 0.4)
        .collect();
    let xp_buf = ctx.from_f16_of_f32_slice(&xp_f32).unwrap();
    let xp_f16_f32: Vec<f32> = xp_f32.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    let scratch = ctx.alloc_f16(10 * 1024 * 1024).unwrap(); // 20 MB (>= 16 MB triggers M4 path)

    for (label, w_mat, ref_w) in [
        ("Q8_0 M4 prefill", &w_q8, &ref_w_q8),
        ("Q4_K M4 prefill", &w_q4k, &ref_w_q4k),
        ("Q6_K M4 prefill", &w_q6k, &ref_w_q6k),
    ] {
        let out_p = ctx.alloc_f32(prefill_seq * out_f).unwrap();
        let batch = ctx.begin_batch().unwrap();
        batch.encode_linear_f32out_with_scratch(&xp_buf, prefill_seq, w_mat, None, &out_p, Some(&scratch));
        batch.commit_and_wait();

        let mut max_err = 0.0f32;
        for t in 0..prefill_seq {
            for r in 0..out_f {
                let mut acc = 0.0f32;
                for k in 0..in_f {
                    acc += xp_f16_f32[t * in_f + k] * ref_w[r * in_f + k];
                }
                max_err = max_err.max((out_p.as_f32_slice()[t * out_f + r] - acc).abs());
            }
        }
        assert!(max_err < 2e-2, "GGUF {label} parity failed: {max_err}");
    }

    // --- 5. Fused GGUF decode ops (residual add, mixed-quant QKV, SwiGLU, LM-head argmax) ---
    let x1_f32: Vec<f32> = x_f32[..in_f].to_vec();
    let x1_f16: Vec<f32> = x1_f32.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    let x1_buf = ctx.from_f16_of_f32_slice(&x1_f32).unwrap();

    // 5a. Residual add for Q8_0, Q4_K, Q6_K
    let init_hidden: Vec<f32> = (0..out_f)
        .map(|i| f16::from_f32(((i as f32) * 0.21).sin() * 0.7).to_f32())
        .collect();
    for (label, w_mat, ref_w) in [
        ("Q8_0 res", &w_q8, &ref_w_q8),
        ("Q4_K res", &w_q4k, &ref_w_q4k),
        ("Q6_K res", &w_q6k, &ref_w_q6k),
    ] {
        let hidden_buf = ctx.from_f16_of_f32_slice(&init_hidden).unwrap();
        let batch = ctx.begin_batch().unwrap();
        assert!(batch.try_encode_linear_residual_add(&x1_buf, w_mat, None, &hidden_buf));
        batch.commit_and_wait();
        let got = hidden_buf.to_f32_vec_from_f16();
        let mut max_err = 0.0f32;
        for r in 0..out_f {
            let dot: f32 = (0..in_f).map(|k| x1_f16[k] * ref_w[r * in_f + k]).sum();
            let expected = f16::from_f32(init_hidden[r] + dot).to_f32();
            max_err = max_err.max((got[r] - expected).abs());
        }
        assert!(max_err < 2e-2, "GGUF {label} parity failed: {max_err}");
    }

    // 5b. Fused mixed-quant QKV (Q=Q4_K, K=Q8_0, V=Q6_K)
    {
        let out_q = ctx.alloc_f16(out_f).unwrap();
        let out_k = ctx.alloc_f16(out_f).unwrap();
        let out_v = ctx.alloc_f16(out_f).unwrap();
        let batch = ctx.begin_batch().unwrap();
        assert!(batch.try_encode_qmv_qkv(
            &x1_buf, &w_q4k, None, &w_q8, None, &w_q6k, None, &out_q, &out_k, &out_v
        ));
        batch.commit_and_wait();
        for (label, buf, ref_w) in [
            ("QKV Q(Q4_K)", &out_q, &ref_w_q4k),
            ("QKV K(Q8_0)", &out_k, &ref_w_q8),
            ("QKV V(Q6_K)", &out_v, &ref_w_q6k),
        ] {
            let got = buf.to_f32_vec_from_f16();
            let mut max_err = 0.0f32;
            for r in 0..out_f {
                let dot: f32 = (0..in_f).map(|k| x1_f16[k] * ref_w[r * in_f + k]).sum();
                let expected = f16::from_f32(dot).to_f32();
                max_err = max_err.max((got[r] - expected).abs());
            }
            assert!(max_err < 2e-2, "GGUF {label} parity failed: {max_err}");
        }
    }

    // 5c. Fused SwiGLU for Q8_0, Q4_K, Q6_K
    for (label, w_mat, ref_w) in [
        ("Q8_0 SwiGLU", &w_q8, &ref_w_q8),
        ("Q4_K SwiGLU", &w_q4k, &ref_w_q4k),
        ("Q6_K SwiGLU", &w_q6k, &ref_w_q6k),
    ] {
        let out_s = ctx.alloc_f16(out_f).unwrap();
        let batch = ctx.begin_batch().unwrap();
        assert!(batch.try_encode_qmv_swiglu(&x1_buf, w_mat, w_mat, &out_s));
        batch.commit_and_wait();
        let got = out_s.to_f32_vec_from_f16();
        let mut max_err = 0.0f32;
        for r in 0..out_f {
            let dot: f32 = (0..in_f).map(|k| x1_f16[k] * ref_w[r * in_f + k]).sum();
            let expected = f16::from_f32((dot / (1.0 + (-dot).exp())) * dot).to_f32();
            max_err = max_err.max((got[r] - expected).abs());
        }
        assert!(max_err < 2e-2, "GGUF {label} parity failed: {max_err}");
    }

    // 5d. Fused LM-Head + Argmax for Q8_0, Q4_K, Q6_K
    let pv = ctx.alloc_f32(256).unwrap();
    let pi = ctx.alloc_u32(256).unwrap();
    let tok_out = ctx.alloc_u32(4).unwrap();
    for (label, w_mat, ref_w) in [
        ("Q8_0 argmax", &w_q8, &ref_w_q8),
        ("Q4_K argmax", &w_q4k, &ref_w_q4k),
        ("Q6_K argmax", &w_q6k, &ref_w_q6k),
    ] {
        let batch = ctx.begin_batch().unwrap();
        assert!(batch.try_encode_qmv_lm_head_argmax(&x1_buf, w_mat, &pv, &pi, &tok_out, 4));
        batch.commit_and_wait();
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = 0u32;
        for r in 0..out_f {
            let dot: f32 = (0..in_f).map(|k| x1_f16[k] * ref_w[r * in_f + k]).sum();
            if dot > best_v {
                best_v = dot;
                best_i = r as u32;
            }
        }
        assert_eq!(
            tok_out.as_u32_slice()[1],
            best_i,
            "GGUF {label} argmax mismatch"
        );
    }

    // 5e. Weight-sharing batched GGUF decode (seq_len = 4) for Q4_K and Q6_K
    let x4_f32: Vec<f32> = (0..4 * in_f)
        .map(|i| f16::from_f32(((i as f32) * 0.071).sin() * 0.45).to_f32())
        .collect();
    let x4_buf = ctx.from_f16_of_f32_slice(&x4_f32).unwrap();
    for (label, w_mat, ref_w) in [
        ("Q4_K batched(4)", &w_q4k, &ref_w_q4k),
        ("Q6_K batched(4)", &w_q6k, &ref_w_q6k),
    ] {
        let out4 = ctx.alloc_f32(4 * out_f).unwrap();
        let batch = ctx.begin_batch().unwrap();
        batch.encode_linear_f32out(&x4_buf, 4, w_mat, None, &out4);
        batch.commit_and_wait();
        let mut max_err = 0.0f32;
        for t in 0..4 {
            for r in 0..out_f {
                let acc: f32 = (0..in_f).map(|k| x4_f32[t * in_f + k] * ref_w[r * in_f + k]).sum();
                max_err = max_err.max((out4.as_f32_slice()[t * out_f + r] - acc).abs());
            }
        }
        assert!(max_err < 1e-3, "GGUF {label} parity failed: {max_err}");
    }
}

#[test]
fn test_metal_vs_cpu_paged_kv_batch_sdpa_parity() {
    let ctx = MetalContext::new().unwrap();
    let n_heads = 8usize;
    let n_kv_heads = 2usize;
    let head_dim = 128usize;
    let block_size = 16usize;
    let num_blocks = 12usize;
    let eps = 1e-6f32;

    // 2 sequences sharing prefix block 3 (16 tokens), then diverging onto private blocks:
    // seq 0: ctx_len = 22 -> blocks [3, 7]
    // seq 1: ctx_len = 19 -> blocks [3, 10]
    let inv_freq_cpu: Vec<f32> = (0..head_dim / 2)
        .map(|i| 1.0f32 / (10000.0f32).powf(2.0 * (i as f32) / (head_dim as f32)))
        .collect();
    let inv_freq = ctx.from_f32_slice(&inv_freq_cpu).unwrap();
    let q_norm_cpu: Vec<f32> = (0..head_dim).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    let k_norm_cpu: Vec<f32> = (0..head_dim).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect();
    let q_norm = ctx.from_f32_slice(&q_norm_cpu).unwrap();
    let k_norm = ctx.from_f32_slice(&k_norm_cpu).unwrap();

    let pool_elems = num_blocks * n_kv_heads * block_size * head_dim;
    let k_pool = ctx.alloc_f16(pool_elems).unwrap();
    let v_pool = ctx.alloc_f16(pool_elems).unwrap();

    // Prefill shared 16-token prefix into block 3
    let prefix_len = 16usize;
    let q_pre: Vec<f32> = (0..prefix_len * n_heads * head_dim)
        .map(|i| f16::from_f32(((i as f32) * 0.031).sin() * 0.5).to_f32())
        .collect();
    let k_pre: Vec<f32> = (0..prefix_len * n_kv_heads * head_dim)
        .map(|i| f16::from_f32(((i as f32) * 0.023).cos() * 0.5).to_f32())
        .collect();
    let v_pre: Vec<f32> = (0..prefix_len * n_kv_heads * head_dim)
        .map(|i| f16::from_f32(((i as f32) * 0.017).sin() * 0.6).to_f32())
        .collect();
    let q_pre_buf = ctx.from_f16_of_f32_slice(&q_pre).unwrap();
    let k_pre_buf = ctx.from_f16_of_f32_slice(&k_pre).unwrap();
    let v_pre_buf = ctx.from_f16_of_f32_slice(&v_pre).unwrap();
    let pos_pre = ctx.from_u32_slice(&(0..prefix_len as u32).collect::<Vec<_>>()).unwrap();
    let slots_pre = ctx
        .from_u32_slice(&(0..prefix_len as u32).map(|i| 3 * 16 + i).collect::<Vec<_>>())
        .unwrap();

    // Reference contiguous KV caches for seq 0 and seq 1
    let max_seq = 32usize;
    let k_ref0 = ctx.alloc_f16(n_kv_heads * max_seq * head_dim).unwrap();
    let v_ref0 = ctx.alloc_f16(n_kv_heads * max_seq * head_dim).unwrap();
    let k_ref1 = ctx.alloc_f16(n_kv_heads * max_seq * head_dim).unwrap();
    let v_ref1 = ctx.alloc_f16(n_kv_heads * max_seq * head_dim).unwrap();

    let batch = ctx.begin_batch().unwrap();
    batch.encode_paged_rope_qk_and_kv_write(
        &q_pre_buf,
        &k_pre_buf,
        &v_pre_buf,
        Some(&q_norm),
        Some(&k_norm),
        &k_pool,
        &v_pool,
        &inv_freq,
        &pos_pre,
        &slots_pre,
        n_heads,
        n_kv_heads,
        head_dim,
        prefix_len,
        eps,
    );
    // Reference prefix write into both contiguous caches
    let q_ref_tmp = ctx.from_f16_of_f32_slice(&q_pre).unwrap();
    batch.encode_qk_norm_rope_kv_write_d128(
        &q_ref_tmp, &k_pre_buf, &v_pre_buf, &q_norm, &k_norm, &k_ref0, &v_ref0, &inv_freq,
        n_heads, n_kv_heads, 0, prefix_len, max_seq, eps,
    );
    let q_ref_tmp1 = ctx.from_f16_of_f32_slice(&q_pre).unwrap();
    batch.encode_qk_norm_rope_kv_write_d128(
        &q_ref_tmp1, &k_pre_buf, &v_pre_buf, &q_norm, &k_norm, &k_ref1, &v_ref1, &inv_freq,
        n_heads, n_kv_heads, 0, prefix_len, max_seq, eps,
    );
    batch.commit_and_wait();

    // Now run 1 batched decode step for B = 2 at pos 16 (seq 0 -> block 7 slot 0, seq 1 -> block 10 slot 0)
    let q_dec: Vec<f32> = (0..2 * n_heads * head_dim)
        .map(|i| f16::from_f32(((i as f32) * 0.041).cos() * 0.4).to_f32())
        .collect();
    let k_dec: Vec<f32> = (0..2 * n_kv_heads * head_dim)
        .map(|i| f16::from_f32(((i as f32) * 0.037).sin() * 0.4).to_f32())
        .collect();
    let v_dec: Vec<f32> = (0..2 * n_kv_heads * head_dim)
        .map(|i| f16::from_f32(((i as f32) * 0.029).cos() * 0.5).to_f32())
        .collect();

    let q_dec_buf = ctx.from_f16_of_f32_slice(&q_dec).unwrap();
    let k_dec_buf = ctx.from_f16_of_f32_slice(&k_dec).unwrap();
    let v_dec_buf = ctx.from_f16_of_f32_slice(&v_dec).unwrap();
    let pos_dec = ctx.from_u32_slice(&[16u32, 16u32]).unwrap();
    let slots_dec = ctx.from_u32_slice(&[7 * 16, 10 * 16]).unwrap();
    let block_tables = ctx.from_u32_slice(&[3u32, 7u32, 3u32, 10u32]).unwrap();
    let ctx_lens = ctx.from_u32_slice(&[17u32, 17u32]).unwrap();
    let out_paged = ctx.alloc_f16(2 * n_heads * head_dim).unwrap();

    // Reference single-sequence outputs
    let q0_ref = ctx.from_f16_of_f32_slice(&q_dec[..n_heads * head_dim]).unwrap();
    let k0_ref = ctx.from_f16_of_f32_slice(&k_dec[..n_kv_heads * head_dim]).unwrap();
    let v0_ref = ctx.from_f16_of_f32_slice(&v_dec[..n_kv_heads * head_dim]).unwrap();
    let out_ref0 = ctx.alloc_f16(n_heads * head_dim).unwrap();

    let q1_ref = ctx.from_f16_of_f32_slice(&q_dec[n_heads * head_dim..]).unwrap();
    let k1_ref = ctx.from_f16_of_f32_slice(&k_dec[n_kv_heads * head_dim..]).unwrap();
    let v1_ref = ctx.from_f16_of_f32_slice(&v_dec[n_kv_heads * head_dim..]).unwrap();
    let out_ref1 = ctx.alloc_f16(n_heads * head_dim).unwrap();

    let b2 = ctx.begin_batch().unwrap();
    b2.encode_paged_rope_qk_and_kv_write(
        &q_dec_buf, &k_dec_buf, &v_dec_buf, Some(&q_norm), Some(&k_norm),
        &k_pool, &v_pool, &inv_freq, &pos_dec, &slots_dec, n_heads, n_kv_heads, head_dim, 2, eps,
    );
    b2.barrier();
    b2.encode_sdpa_decode_paged_batch(
        &q_dec_buf, &k_pool, &v_pool, &block_tables, &ctx_lens, &out_paged,
        n_heads, n_kv_heads, head_dim, 2, 2,
    );
    // Reference 1-pass QK-norm + RoPE + SDPA for seq 0 and seq 1
    b2.encode_sdpa_decode_1pass_qk_norm_rope_d128(
        &q0_ref, &k0_ref, &v0_ref, &q_norm, &k_norm, &k_ref0, &v_ref0, &inv_freq, &out_ref0,
        n_heads, n_kv_heads, 16, max_seq, eps,
    );
    b2.encode_sdpa_decode_1pass_qk_norm_rope_d128(
        &q1_ref, &k1_ref, &v1_ref, &q_norm, &k_norm, &k_ref1, &v_ref1, &inv_freq, &out_ref1,
        n_heads, n_kv_heads, 16, max_seq, eps,
    );
    b2.commit_and_wait();

    let got = out_paged.to_f32_vec_from_f16();
    let r0 = out_ref0.to_f32_vec_from_f16();
    let r1 = out_ref1.to_f32_vec_from_f16();
    let stride = n_heads * head_dim;
    let err0 = got[..stride].iter().zip(&r0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let err1 = got[stride..].iter().zip(&r1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err0 < 1e-3, "Paged batch SDPA seq 0 parity failed: {err0}");
    assert!(err1 < 1e-3, "Paged batch SDPA seq 1 parity failed: {err1}");
}

#[test]
fn test_metal_vs_cpu_gguf_extended_quants_parity() {
    let ctx = MetalContext::new().expect("Metal device required");
    const KVALUES_IQ4NL: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let get_scale_min_k4 = |j: usize, q: &[u8]| -> (u8, u8) {
        if j < 4 {
            (q[j] & 63, q[j + 4] & 63)
        } else {
            (
                (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
                (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
            )
        }
    };
    let get_q3k_scale = |sc: &[u8], idx: usize| -> f32 {
        let (lo4, hi2) = if idx < 4 {
            (sc[idx] & 0xF, (sc[8 + idx]) & 3)
        } else if idx < 8 {
            (sc[idx] & 0xF, (sc[4 + idx] >> 2) & 3)
        } else if idx < 12 {
            (sc[idx - 8] >> 4, (sc[idx] >> 4) & 3)
        } else {
            (sc[idx - 8] >> 4, (sc[idx - 4] >> 6) & 3)
        };
        ((lo4 | (hi2 << 4)) as i32 - 32) as f32
    };

    let out_f = 16usize;
    let in_f = 512usize; // 2 super-blocks of 256 or 16 blocks of 32
    let seq_len = 2usize;
    let x_f32: Vec<f32> = (0..seq_len * in_f)
        .map(|i| ((i as f32 * 0.13).sin()) * 0.35)
        .collect();
    let x_buf = ctx.from_f16_of_f32_slice(&x_f32).unwrap();
    let x_f16_f32: Vec<f32> = x_f32.iter().map(|&v| f16::from_f32(v).to_f32()).collect();

    let prefill_seq = 16usize;
    let xp_f32: Vec<f32> = (0..prefill_seq * in_f)
        .map(|i| ((i as f32 * 0.07).cos()) * 0.3)
        .collect();
    let xp_buf = ctx.from_f16_of_f32_slice(&xp_f32).unwrap();
    let xp_f16_f32: Vec<f32> = xp_f32.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    let scratch = ctx.alloc_f16(10 * 1024 * 1024).unwrap();

    // Helper to verify decode qmv, M4 prefill, and embedding lookup for any GGUF quant
    let verify = |label: &str, qt: GgmlQuantType, raw: Vec<u8>, ref_w: Vec<f32>| {
        let mut w_buf = ctx.alloc_tracked_bytes(raw.len()).unwrap();
        w_buf.as_bytes_mut().copy_from_slice(&raw);
        let w_mat = MetalWeightMatrix::Gguf {
            weight: w_buf,
            quant_type: qt,
            out_features: out_f,
            in_features: in_f,
            byte_len: raw.len(),
        };

        // 1. Decode qmv (f32out)
        let out_dec = ctx.alloc_f32(seq_len * out_f).unwrap();
        let batch = ctx.begin_batch().unwrap();
        batch.encode_linear_f32out(&x_buf, seq_len, &w_mat, None, &out_dec);
        batch.commit_and_wait();
        let mut max_err = 0.0f32;
        for t in 0..seq_len {
            for r in 0..out_f {
                let acc: f32 = (0..in_f)
                    .map(|k| x_f16_f32[t * in_f + k] * ref_w[r * in_f + k])
                    .sum();
                max_err = max_err.max((out_dec.as_f32_slice()[t * out_f + r] - acc).abs());
            }
        }
        assert!(max_err < 1e-3, "GGUF {label} decode qmv parity failed: {max_err}");

        // 2. Metal 4 two-stage prefill (dequant_to_f16 -> gemm_f16_m4)
        let out_pre = ctx.alloc_f32(prefill_seq * out_f).unwrap();
        let batch = ctx.begin_batch().unwrap();
        batch.encode_linear_f32out_with_scratch(&xp_buf, prefill_seq, &w_mat, None, &out_pre, Some(&scratch));
        batch.commit_and_wait();
        let mut max_err_p = 0.0f32;
        for t in 0..prefill_seq {
            for r in 0..out_f {
                let acc: f32 = (0..in_f)
                    .map(|k| xp_f16_f32[t * in_f + k] * ref_w[r * in_f + k])
                    .sum();
                max_err_p = max_err_p.max((out_pre.as_f32_slice()[t * out_f + r] - acc).abs());
            }
        }
        assert!(max_err_p < 2e-2, "GGUF {label} M4 prefill parity failed: {max_err_p}");

        // 3. Embedding lookup (row 3 and row 11)
        let toks = ctx.from_u32_slice(&[3u32, 11u32]).unwrap();
        let out_emb = ctx.alloc_f16(2 * in_f).unwrap();
        let batch = ctx.begin_batch().unwrap();
        batch.encode_embedding(&w_mat, &toks, 2, &out_emb);
        batch.commit_and_wait();
        let got_emb = out_emb.to_f32_vec_from_f16();
        let mut max_err_e = 0.0f32;
        for (ti, &row) in [3usize, 11usize].iter().enumerate() {
            for k in 0..in_f {
                let expected = f16::from_f32(ref_w[row * in_f + k]).to_f32();
                max_err_e = max_err_e.max((got_emb[ti * in_f + k] - expected).abs());
            }
        }
        assert!(max_err_e < 1e-3, "GGUF {label} embedding parity failed: {max_err_e}");
    };

    // 1. Q4_0 (32 weights / 18 bytes)
    {
        let nb = in_f / 32;
        let mut raw = vec![0u8; out_f * nb * 18];
        let mut ref_w = vec![0.0f32; out_f * in_f];
        for r in 0..out_f {
            for b in 0..nb {
                let off = (r * nb + b) * 18;
                let d = f16::from_f32(0.02 + ((r + b) % 5) as f32 * 0.005);
                raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                for j in 0..16 {
                    let lo = ((r * 7 + b * 3 + j) & 0xF) as u8;
                    let hi = ((r * 5 + b * 11 + j + 3) & 0xF) as u8;
                    raw[off + 2 + j] = lo | (hi << 4);
                    ref_w[r * in_f + b * 32 + j] = d.to_f32() * (lo as f32 - 8.0);
                    ref_w[r * in_f + b * 32 + j + 16] = d.to_f32() * (hi as f32 - 8.0);
                }
            }
        }
        verify("Q4_0", GgmlQuantType::Q4_0, raw, ref_w);
    }

    // 2. IQ4_NL (32 weights / 18 bytes)
    {
        let nb = in_f / 32;
        let mut raw = vec![0u8; out_f * nb * 18];
        let mut ref_w = vec![0.0f32; out_f * in_f];
        for r in 0..out_f {
            for b in 0..nb {
                let off = (r * nb + b) * 18;
                let d = f16::from_f32(0.0015 + ((r + b) % 5) as f32 * 0.0004);
                raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                for j in 0..16 {
                    let lo = ((r * 3 + b * 5 + j) & 0xF) as u8;
                    let hi = ((r * 11 + b * 7 + j + 1) & 0xF) as u8;
                    raw[off + 2 + j] = lo | (hi << 4);
                    ref_w[r * in_f + b * 32 + j] = d.to_f32() * (KVALUES_IQ4NL[lo as usize] as f32);
                    ref_w[r * in_f + b * 32 + j + 16] = d.to_f32() * (KVALUES_IQ4NL[hi as usize] as f32);
                }
            }
        }
        verify("IQ4_NL", GgmlQuantType::IQ4NL, raw, ref_w);
    }

    // 3. Q5_K (256 weights / 176 bytes)
    {
        let nb = in_f / 256;
        let mut raw = vec![0u8; out_f * nb * 176];
        let mut ref_w = vec![0.0f32; out_f * in_f];
        for r in 0..out_f {
            for b in 0..nb {
                let off = (r * nb + b) * 176;
                let d = f16::from_f32(0.004 + (r % 4) as f32 * 0.001);
                let dmin = f16::from_f32(0.003 + (b % 3) as f32 * 0.001);
                raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                for i in 0..12 {
                    raw[off + 4 + i] = ((r * 13 + b * 17 + i * 29) & 0xFF) as u8;
                }
                for l in 0..32 {
                    raw[off + 16 + l] = ((r * 19 + b * 7 + l * 11) & 0xFF) as u8;
                }
                for i in 0..128 {
                    raw[off + 48 + i] = ((r * 23 + b * 31 + i * 5) & 0xFF) as u8;
                }
                let scales = &raw[off + 4..off + 16];
                for chunk in 0..4 {
                    let (sc0, m0) = get_scale_min_k4(chunk * 2, scales);
                    let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, scales);
                    let u1 = 1u8 << (chunk * 2);
                    let u2 = 1u8 << (chunk * 2 + 1);
                    for l in 0..32 {
                        let qb = raw[off + 48 + chunk * 32 + l];
                        let hb = raw[off + 16 + l];
                        let q0 = (qb & 0xF) + if (hb & u1) != 0 { 16 } else { 0 };
                        let q1 = (qb >> 4) + if (hb & u2) != 0 { 16 } else { 0 };
                        ref_w[r * in_f + b * 256 + chunk * 64 + l] =
                            d.to_f32() * sc0 as f32 * q0 as f32 - dmin.to_f32() * m0 as f32;
                        ref_w[r * in_f + b * 256 + chunk * 64 + 32 + l] =
                            d.to_f32() * sc1 as f32 * q1 as f32 - dmin.to_f32() * m1 as f32;
                    }
                }
            }
        }
        verify("Q5_K", GgmlQuantType::Q5K, raw, ref_w);
    }

    // 4. Q3_K (256 weights / 110 bytes)
    {
        let nb = in_f / 256;
        let mut raw = vec![0u8; out_f * nb * 110];
        let mut ref_w = vec![0.0f32; out_f * in_f];
        for r in 0..out_f {
            for b in 0..nb {
                let off = (r * nb + b) * 110;
                for l in 0..32 {
                    raw[off + l] = ((r * 17 + b * 13 + l * 7) & 0xFF) as u8;
                }
                for i in 0..64 {
                    raw[off + 32 + i] = ((r * 29 + b * 5 + i * 11) & 0xFF) as u8;
                }
                for i in 0..12 {
                    raw[off + 96 + i] = ((r * 7 + b * 23 + i * 37) & 0xFF) as u8;
                }
                let d = f16::from_f32(0.005 + (r % 5) as f32 * 0.001);
                raw[off + 108..off + 110].copy_from_slice(&d.to_le_bytes());
                let sc_bytes = &raw[off + 96..off + 108];
                for n in 0..2 {
                    for j in 0..4 {
                        let m = 1u8 << (n * 4 + j);
                        let sh = j * 2;
                        for l in 0..32 {
                            let is = n * 8 + j * 2 + (l >> 4);
                            let q = ((raw[off + 32 + n * 32 + l] >> sh) & 3) as i32
                                - if (raw[off + l] & m) != 0 { 0 } else { 4 };
                            ref_w[r * in_f + b * 256 + n * 128 + j * 32 + l] =
                                d.to_f32() * get_q3k_scale(sc_bytes, is) * q as f32;
                        }
                    }
                }
            }
        }
        verify("Q3_K", GgmlQuantType::Q3K, raw, ref_w);
    }

    // 5. Q2_K (256 weights / 84 bytes)
    {
        let nb = in_f / 256;
        let mut raw = vec![0u8; out_f * nb * 84];
        let mut ref_w = vec![0.0f32; out_f * in_f];
        for r in 0..out_f {
            for b in 0..nb {
                let off = (r * nb + b) * 84;
                for i in 0..16 {
                    raw[off + i] = ((r * 11 + b * 19 + i * 23) & 0xFF) as u8;
                }
                for i in 0..64 {
                    raw[off + 16 + i] = ((r * 31 + b * 7 + i * 13) & 0xFF) as u8;
                }
                let d = f16::from_f32(0.01 + (r % 4) as f32 * 0.002);
                let dmin = f16::from_f32(0.008 + (b % 3) as f32 * 0.002);
                raw[off + 80..off + 82].copy_from_slice(&d.to_le_bytes());
                raw[off + 82..off + 84].copy_from_slice(&dmin.to_le_bytes());
                for n in 0..2 {
                    for j in 0..4 {
                        let sh = j * 2;
                        for l in 0..32 {
                            let is = n * 8 + j * 2 + (l >> 4);
                            let sc = raw[off + is];
                            let q = (raw[off + 16 + n * 32 + l] >> sh) & 3;
                            ref_w[r * in_f + b * 256 + n * 128 + j * 32 + l] =
                                d.to_f32() * (sc & 0xF) as f32 * q as f32
                                    - dmin.to_f32() * (sc >> 4) as f32;
                        }
                    }
                }
            }
        }
        verify("Q2_K", GgmlQuantType::Q2K, raw, ref_w);
    }

    // 6. IQ4_XS (256 weights / 136 bytes)
    {
        let nb = in_f / 256;
        let mut raw = vec![0u8; out_f * nb * 136];
        let mut ref_w = vec![0.0f32; out_f * in_f];
        for r in 0..out_f {
            for b in 0..nb {
                let off = (r * nb + b) * 136;
                let d = f16::from_f32(0.0005 + (r % 4) as f32 * 0.0001);
                let sh: u16 = ((r * 3571 + b * 1237) & 0xFFFF) as u16;
                raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&sh.to_le_bytes());
                for i in 0..4 {
                    raw[off + 4 + i] = ((r * 13 + b * 29 + i * 41) & 0xFF) as u8;
                }
                for i in 0..128 {
                    raw[off + 8 + i] = ((r * 7 + b * 19 + i * 17) & 0xFF) as u8;
                }
                for ib in 0..8 {
                    let ls = ((raw[off + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) as i32
                        | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d.to_f32() * (ls - 32) as f32;
                    for j in 0..16 {
                        let qb = raw[off + 8 + ib * 16 + j];
                        ref_w[r * in_f + b * 256 + ib * 32 + j] =
                            dl * KVALUES_IQ4NL[(qb & 0xF) as usize] as f32;
                        ref_w[r * in_f + b * 256 + ib * 32 + j + 16] =
                            dl * KVALUES_IQ4NL[(qb >> 4) as usize] as f32;
                    }
                }
            }
        }
        verify("IQ4_XS", GgmlQuantType::IQ4XS, raw, ref_w);
    }
}
