use std::time::Instant;

use mllm_core::cpu_ops::sample_token;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::error::Result;
use crate::metal_transformer::MetalTransformerModel;
use crate::transformer::TimeInfo;

/// Searches backwards through `history` for the longest recent N-gram suffix match (`n` in `4, 3, 2`)
/// and returns up to `max_k` continuation tokens as zero-VRAM speculative draft candidates.
pub fn ngram_propose(history: &[u32], max_k: usize) -> Vec<u32> {
    if max_k == 0 || history.len() < 3 {
        return Vec::new();
    }
    let len = history.len();
    for n in [4usize, 3, 2] {
        if len <= n {
            continue;
        }
        let suffix = &history[len - n..len];
        // Search backwards so we prefer the most recent matching context
        let mut i = len - n;
        while i > 0 {
            i -= 1;
            if &history[i..i + n] == suffix {
                let start = i + n;
                let avail = (len - 1).saturating_sub(start).min(max_k);
                if avail > 0 {
                    return history[start..start + avail].to_vec();
                }
            }
        }
    }
    Vec::new()
}

/// Computes normalized probability distribution after temperature + Top-P filtering.
fn logits_to_filtered_probs(logits: &[f32], temperature: f32, top_p: f32) -> Vec<f32> {
    let n = logits.len();
    let inv_t = 1.0f32 / temperature;
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    let mut indexed: Vec<(usize, f32)> = Vec::with_capacity(n);
    let mut sum = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let p = ((v - max_l) * inv_t).exp();
        sum += p;
        indexed.push((i, p));
    }
    let inv_sum = 1.0f32 / sum;
    for (_, p) in &mut indexed {
        *p *= inv_sum;
    }

    let cutoff = top_p.clamp(1e-6, 1.0);
    if cutoff < 0.9999 {
        indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &indexed {
            cum += p;
            keep += 1;
            if cum >= cutoff {
                break;
            }
        }
        let mut probs = vec![0.0f32; n];
        let inv_cum = 1.0f32 / cum;
        for &(idx, p) in &indexed[..keep] {
            probs[idx] = p * inv_cum;
        }
        probs
    } else {
        let mut probs = vec![0.0f32; n];
        for (idx, p) in indexed {
            probs[idx] = p;
        }
        probs
    }
}

fn sample_from_probs(probs: &[f32], rng: &mut ChaCha8Rng) -> u32 {
    let r: f32 = rng.random::<f32>();
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return i as u32;
        }
    }
    // Fallback to argmax
    probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

/// Samples from normalized `max(0, p(x) - q(x))` for mathematically lossless speculative rejection sampling.
fn sample_residual(target_p: &[f32], draft_q: Option<&[f32]>, rejected_tok: u32, rng: &mut ChaCha8Rng) -> u32 {
    let mut residual = vec![0.0f32; target_p.len()];
    let mut sum = 0.0f32;
    if let Some(q) = draft_q {
        for i in 0..target_p.len() {
            let d = (target_p[i] - q[i]).max(0.0);
            residual[i] = d;
            sum += d;
        }
    } else {
        // Point-mass drafter (N-gram): q(rejected_tok) = 1.0, q(other) = 0.0
        for (i, &p) in target_p.iter().enumerate() {
            if i as u32 != rejected_tok {
                residual[i] = p;
                sum += p;
            }
        }
    }
    if sum <= 1e-12 {
        return sample_from_probs(target_p, rng);
    }
    let inv = 1.0f32 / sum;
    for v in &mut residual {
        *v *= inv;
    }
    sample_from_probs(&residual, rng)
}

/// Speculative decoding strategy for Metal inference.
pub enum SpeculativeStrategy<'a> {
    /// Zero-VRAM prompt/history N-gram lookup drafting.
    NGram { draft_k: usize },
    /// Small fast draft model verified in parallel by the target model.
    DraftModel {
        draft: &'a mut MetalTransformerModel,
        draft_k: usize,
    },
}

/// Runs mathematically lossless speculative decoding on Apple Silicon Metal.
/// - Greedy (`temperature <= 0.0`): uses on-GPU batched argmax and is **100% token-for-token identical**
///   to standard autoregressive decoding.
/// - Stochastic (`temperature > 0.0`): uses exact Leviathan et al. rejection sampling preserving the exact target distribution.
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative<F>(
    target: &mut MetalTransformerModel,
    mut strategy: SpeculativeStrategy<'_>,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    eos_ids: &[u32],
    mut on_token: F,
) -> Result<TimeInfo>
where
    F: FnMut(u32),
{
    let draft_k = match &strategy {
        SpeculativeStrategy::NGram { draft_k } => (*draft_k).clamp(1, 15),
        SpeculativeStrategy::DraftModel { draft_k, .. } => (*draft_k).clamp(1, 15),
    };

    let max_seq = (prompt_tokens.len() + max_new_tokens + draft_k + 16)
        .min(target.config.max_position_embeddings);
    let mut target_kv = target.create_kv_cache(max_seq)?;
    let mut draft_kv = match &strategy {
        SpeculativeStrategy::NGram { .. } => None,
        SpeculativeStrategy::DraftModel { draft, .. } => {
            let d_max = max_seq.min(draft.config.max_position_embeddings);
            Some(draft.create_kv_cache(d_max)?)
        }
    };

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let greedy = temperature <= 0.0;
    let vocab_size = target.config.vocab_size;

    // 1. Prefill target (and draft model if present)
    let t_prefill = Instant::now();
    let mut curr_tok = if greedy {
        target.forward_greedy(prompt_tokens, &mut target_kv)?
    } else {
        let logits = target.forward(prompt_tokens, &mut target_kv)?;
        sample_token(logits, temperature, top_p, &mut rng)
    };
    if let (SpeculativeStrategy::DraftModel { draft, .. }, Some(dkv)) = (&mut strategy, &mut draft_kv)
    {
        let _ = draft.forward_greedy(prompt_tokens, dkv)?;
    }
    let prompt_sec = t_prefill.elapsed().as_secs_f64();

    let mut history = Vec::with_capacity(prompt_tokens.len() + max_new_tokens + 4);
    history.extend_from_slice(prompt_tokens);

    let mut generated = 0usize;
    let mut proposed_total = 0usize;
    let mut accepted_total = 0usize;
    let mut total_decode_bytes = 0usize;
    let mut verify_buf: Vec<u32> = Vec::with_capacity(draft_k + 1);
    let mut draft_pending_prefix: Vec<u32> = Vec::new(); // tokens not yet ingested into draft_kv

    let t_decode = Instant::now();

    while generated < max_new_tokens {
        if eos_ids.contains(&curr_tok) {
            break;
        }
        on_token(curr_tok);
        history.push(curr_tok);
        generated += 1;

        let remaining = max_new_tokens - generated;
        if remaining == 0 || target_kv.seq_len() + 1 >= max_seq {
            break;
        }

        let k_budget = draft_k
            .min(remaining)
            .min(max_seq.saturating_sub(target_kv.seq_len() + 2));

        // 2. Propose up to `k_budget` candidate draft tokens
        let mut draft_tokens: Vec<u32> = Vec::with_capacity(k_budget);
        let mut draft_probs: Vec<Vec<f32>> = Vec::new();

        match &mut strategy {
            SpeculativeStrategy::NGram { .. } => {
                draft_tokens = ngram_propose(&history, k_budget);
            }
            SpeculativeStrategy::DraftModel { draft, .. } => {
                let dkv = draft_kv.as_mut().unwrap();
                // Feed any un-ingested accepted tail + `curr_tok` into draft model
                draft_pending_prefix.push(curr_tok);
                let mut d_next = if greedy {
                    draft.forward_greedy(&draft_pending_prefix, dkv)?
                } else {
                    let dl = draft.forward(&draft_pending_prefix, dkv)?;
                    let qp = logits_to_filtered_probs(dl, temperature, top_p);
                    let tok = sample_from_probs(&qp, &mut rng);
                    draft_probs.push(qp);
                    tok
                };
                draft_pending_prefix.clear();
                draft_tokens.push(d_next);

                for _ in 1..k_budget {
                    if eos_ids.contains(&d_next) || dkv.seq_len() + 1 >= dkv.max_seq_len() {
                        break;
                    }
                    d_next = if greedy {
                        draft.forward_greedy(&[d_next], dkv)?
                    } else {
                        let dl = draft.forward(&[d_next], dkv)?;
                        let qp = logits_to_filtered_probs(dl, temperature, top_p);
                        let tok = sample_from_probs(&qp, &mut rng);
                        draft_probs.push(qp);
                        tok
                    };
                    draft_tokens.push(d_next);
                }
            }
        }

        // Fast fallback when N-gram finds no match: single-token target decode
        if draft_tokens.is_empty() {
            total_decode_bytes += target.active_weight_bytes()
                + target_kv.bytes_per_decode_step(target_kv.seq_len());
            curr_tok = if greedy {
                target.forward_greedy(&[curr_tok], &mut target_kv)?
            } else {
                let logits = target.forward(&[curr_tok], &mut target_kv)?;
                sample_token(logits, temperature, top_p, &mut rng)
            };
            continue;
        }

        // 3. Target model verifies `[curr_tok, d_1, ..., d_k]` in ONE parallel Metal forward pass
        let start_pos = target_kv.seq_len();
        verify_buf.clear();
        verify_buf.push(curr_tok);
        verify_buf.extend_from_slice(&draft_tokens);
        let k = draft_tokens.len();
        proposed_total += k;

        total_decode_bytes += target.active_weight_bytes()
            + target_kv.bytes_per_decode_step(start_pos + k);

        let (n_accepted, next_tok) = if greedy {
            let target_argmax = target.forward_verify_greedy(&verify_buf, &mut target_kv)?;
            let mut acc = 0usize;
            let mut next = target_argmax[0];
            for i in 0..k {
                if target_argmax[i] == draft_tokens[i] {
                    acc += 1;
                    next = target_argmax[i + 1];
                } else {
                    next = target_argmax[i];
                    break;
                }
            }
            (acc, next)
        } else {
            let all_logits = target.forward_all_logits(&verify_buf, &mut target_kv)?;
            let mut acc = 0usize;
            let mut next = None;
            for i in 0..k {
                let row_logits = &all_logits[i * vocab_size..(i + 1) * vocab_size];
                let tp = logits_to_filtered_probs(row_logits, temperature, top_p);
                let d_tok = draft_tokens[i];
                let p_d = tp[d_tok as usize];
                let q_d = draft_probs
                    .get(i)
                    .map_or(1.0f32, |qp| qp[d_tok as usize].max(1e-12));
                let accept_prob = (p_d / q_d).min(1.0);
                if rng.random::<f32>() < accept_prob {
                    acc += 1;
                } else {
                    let q_slice = draft_probs.get(i).map(Vec::as_slice);
                    next = Some(sample_residual(&tp, q_slice, d_tok, &mut rng));
                    break;
                }
            }
            let final_next = match next {
                Some(tok) => tok,
                None => {
                    // All K draft tokens accepted -> sample bonus token from position K
                    let bonus_logits = &all_logits[k * vocab_size..(k + 1) * vocab_size];
                    sample_token(bonus_logits, temperature, top_p, &mut rng)
                }
            };
            (acc, final_next)
        };

        accepted_total += n_accepted;

        // 4. Emit accepted draft tokens and check for EOS
        let mut hit_eos = false;
        for &tok in &draft_tokens[..n_accepted] {
            if eos_ids.contains(&tok) {
                hit_eos = true;
                break;
            }
            on_token(tok);
            history.push(tok);
            generated += 1;
            if generated >= max_new_tokens {
                hit_eos = true;
                break;
            }
        }
        if hit_eos {
            break;
        }

        // 5. Rewind target & draft KV caches to exact committed prefix (`start_pos + 1 + n_accepted`)
        let committed_len = start_pos + 1 + n_accepted;
        target_kv.truncate(committed_len);

        if let Some(dkv) = draft_kv.as_mut() {
            if n_accepted == k {
                // Draft KV already has `start_pos + k` (up through d_{k-1}), missing only `d_k`
                dkv.truncate(start_pos + k);
                draft_pending_prefix.clear();
                draft_pending_prefix.push(draft_tokens[k - 1]);
            } else {
                // Draft KV already has `curr_tok, d_1..=d_{n_accepted}` (len = committed_len)
                dkv.truncate(committed_len);
                draft_pending_prefix.clear();
            }
        }

        curr_tok = next_tok;
    }

    let decode_sec = t_decode.elapsed().as_secs_f64();
    let decode_steps = generated.saturating_sub(1);
    let prefill_tok_per_sec = if prompt_sec > 0.0 {
        prompt_tokens.len() as f64 / prompt_sec
    } else {
        0.0
    };
    let decode_tok_per_sec = if decode_sec > 0.0 && decode_steps > 0 {
        decode_steps as f64 / decode_sec
    } else {
        0.0
    };
    let effective_bandwidth_gbps = if decode_sec > 0.0 && total_decode_bytes > 0 {
        (total_decode_bytes as f64 / 1e9) / decode_sec
    } else {
        0.0
    };
    let acceptance_rate = if proposed_total > 0 {
        Some(accepted_total as f64 / proposed_total as f64)
    } else {
        Some(0.0)
    };

    Ok(TimeInfo {
        prompt_tokens: prompt_tokens.len(),
        cached_tokens: 0,
        prompt_ms: prompt_sec * 1000.0,
        prefill_tok_per_sec,
        completion_tokens: generated,
        decode_ms: decode_sec * 1000.0,
        decode_tok_per_sec,
        effective_bandwidth_gbps,
        speculative_acceptance_rate: acceptance_rate,
        speculative_proposed: proposed_total,
        speculative_accepted: accepted_total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ngram_propose_finds_recent_match() {
        let hist = vec![10, 20, 30, 40, 50, 60, 70, 20, 30, 40];
        let draft = ngram_propose(&hist, 4);
        assert_eq!(draft, vec![50, 60, 70, 20]);
    }

    #[test]
    fn test_ngram_propose_no_match() {
        let hist = vec![1, 2, 3, 4, 5, 6];
        assert!(ngram_propose(&hist, 4).is_empty());
    }
}
