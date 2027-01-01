use std::collections::VecDeque;
use std::time::Instant;

use mllm_model::{
    BpeTokenizer, JsonGrammarState, KV_BLOCK_SIZE, MetalPagedKvPool, MetalTransformerModel,
    ResponseFormat, StreamDecoder, TimeInfo, find_stop_sequence, format_qwen_chat,
    pick_json_constrained_token,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tokio::sync::mpsc;

use crate::server::{EngineEvent, EngineJob, ToolChoice, floor_char_boundary, validate_output};

/// Reusable streaming stop-sequence & constrained-output buffer used by the continuous
/// batching scheduler so stop-window slicing and schema buffering live in one place.
pub(crate) struct StopWindowEmitter {
    raw_generated: String,
    emitted_len: usize,
    buffered: String,
    buffer_output: bool,
    max_stop_len: usize,
}

impl StopWindowEmitter {
    pub(crate) fn new(buffer_output: bool, stops: &[String]) -> Self {
        Self {
            raw_generated: String::new(),
            emitted_len: 0,
            buffered: String::new(),
            buffer_output,
            max_stop_len: stops.iter().map(String::len).max().unwrap_or(0),
        }
    }

    /// Pushes a newly decoded piece, returning `Some("stop")` if a stop sequence matched.
    pub(crate) fn push_piece(
        &mut self,
        piece: &str,
        stops: &[String],
        tx: &mpsc::UnboundedSender<EngineEvent>,
    ) -> Option<&'static str> {
        if piece.is_empty() {
            return None;
        }
        self.raw_generated.push_str(piece);
        if self.max_stop_len == 0 {
            self.emit_slice(piece, tx);
            self.emitted_len = self.raw_generated.len();
            return None;
        }
        if let Some(stop_idx) = find_stop_sequence(&self.raw_generated, stops) {
            if stop_idx > self.emitted_len {
                let tail = self.raw_generated[self.emitted_len..stop_idx].to_owned();
                self.emit_slice(&tail, tx);
                self.emitted_len = stop_idx;
            }
            return Some("stop");
        }
        let safe_end = floor_char_boundary(
            &self.raw_generated,
            self.raw_generated
                .len()
                .saturating_sub(self.max_stop_len.saturating_sub(1)),
        );
        if safe_end > self.emitted_len {
            let chunk = self.raw_generated[self.emitted_len..safe_end].to_owned();
            self.emit_slice(&chunk, tx);
            self.emitted_len = safe_end;
        }
        None
    }

    /// Flushes any held tail bytes (when not stopped by a stop sequence) plus final UTF-8 decoder flush.
    pub(crate) fn flush_remaining(
        &mut self,
        reason: &str,
        stops: &[String],
        decoder_flush: &str,
        tx: &mpsc::UnboundedSender<EngineEvent>,
    ) {
        if (reason != "stop" || find_stop_sequence(&self.raw_generated, stops).is_none())
            && self.raw_generated.len() > self.emitted_len
        {
            let tail = self.raw_generated[self.emitted_len..].to_owned();
            self.emit_slice(&tail, tx);
            self.emitted_len = self.raw_generated.len();
        }
        if !decoder_flush.is_empty() {
            self.emit_slice(decoder_flush, tx);
        }
    }

    pub(crate) fn into_buffered(self) -> (bool, String) {
        (self.buffer_output, self.buffered)
    }

    fn emit_slice(&mut self, text: &str, tx: &mpsc::UnboundedSender<EngineEvent>) {
        if self.buffer_output {
            self.buffered.push_str(text);
        } else {
            let _ = tx.send(EngineEvent::Delta(text.to_owned()));
        }
    }
}

struct ActiveSeq<'t> {
    job: EngineJob,
    decoder: StreamDecoder<'t>,
    emitter: StopWindowEmitter,
    json_grammar: Option<JsonGrammarState>,
    rng: ChaCha8Rng,
    block_table: Vec<u32>,
    all_tokens: Vec<u32>,
    pending_tok: u32,
    pos: usize,
    prompt_tokens: usize,
    cached_tokens: usize,
    prompt_ms: f64,
    decode_start: Instant,
    generated: usize,
}

fn sample_next(
    logits: &[f32],
    tokenizer: &BpeTokenizer,
    eos_ids: &[u32],
    temperature: f32,
    top_p: f32,
    rng: &mut ChaCha8Rng,
    grammar: &mut Option<JsonGrammarState>,
) -> Option<u32> {
    if let Some(g) = grammar.as_mut() {
        if g.is_done() {
            return None;
        }
        let tok = pick_json_constrained_token(logits, g, eos_ids, |id| {
            tokenizer.decode_token_bytes(id, true)
        })?;
        if eos_ids.contains(&tok) {
            return None;
        }
        let piece = tokenizer.decode_token_bytes(tok, true);
        g.feed_bytes(&piece);
        Some(tok)
    } else {
        Some(mllm_core::cpu_ops::sample_token(logits, temperature, top_p, rng))
    }
}

fn finish_seq(
    seq: ActiveSeq<'_>,
    pool: &mut MetalPagedKvPool,
    model_type: &str,
    finish_reason: &'static str,
) {
    pool.allocator
        .register_full_blocks(&seq.all_tokens, &seq.block_table);
    pool.allocator.release_sequence(&seq.block_table);

    let (buffer_output, buffered) = seq.emitter.into_buffered();
    if buffer_output {
        let json_output = seq
            .job
            .response_format
            .as_ref()
            .is_some_and(ResponseFormat::is_json);
        if let Err(err) = validate_output(&seq.job, &buffered, model_type, false, json_output) {
            let _ = seq.job.tx.send(EngineEvent::Error(err));
            return;
        }
        if !buffered.is_empty() {
            let _ = seq.job.tx.send(EngineEvent::Delta(buffered));
        }
    }
    let decode_sec = seq.decode_start.elapsed().as_secs_f64();
    let decode_steps = seq.generated.saturating_sub(1);
    let uncached = seq.prompt_tokens.saturating_sub(seq.cached_tokens);
    let info = TimeInfo {
        prompt_tokens: seq.prompt_tokens,
        cached_tokens: seq.cached_tokens,
        prompt_ms: seq.prompt_ms,
        prefill_tok_per_sec: if seq.prompt_ms > 0.0 {
            uncached as f64 / (seq.prompt_ms / 1000.0)
        } else {
            0.0
        },
        completion_tokens: seq.generated,
        decode_ms: decode_sec * 1000.0,
        decode_tok_per_sec: if decode_sec > 0.0 && decode_steps > 0 {
            decode_steps as f64 / decode_sec
        } else {
            0.0
        },
        effective_bandwidth_gbps: 0.0,
        speculative_acceptance_rate: None,
        speculative_proposed: 0,
        speculative_accepted: 0,
    };
    let _ = seq.job.tx.send(EngineEvent::Done {
        info,
        finish_reason,
    });
}

/// Iteration-level continuous batching scheduler for Dense Metal models with a shared
/// Paged / Radix KV pool (`KV_BLOCK_SIZE = 16`). Admits newly arriving requests between
/// decode steps, shares common prompt prefixes zero-copy across concurrent streams, uses
/// fused GPU-argmax decode when `B == 1` (greedy), and steps up to `MAX_BATCH = 8` active
/// sequences in a single GPU command buffer per token.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_continuous_batch_dense<'t>(
    model: &mut MetalTransformerModel,
    paged_pool_slot: &mut Option<MetalPagedKvPool>,
    tokenizer: &'t BpeTokenizer,
    model_type: &str,
    eos_ids: &[u32],
    active_model_id: &str,
    first_job: EngineJob,
    job_rx: &mut mpsc::UnboundedReceiver<EngineJob>,
    deferred_jobs: &mut VecDeque<EngineJob>,
) {
    const MAX_BATCH: usize = 8;

    if paged_pool_slot.is_none() {
        let budget_bytes = ((model.recommended_max_working_set_gb() * 1024.0 * 1024.0 * 1024.0)
            as usize
            / 8)
            .clamp(256 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
        match model.create_paged_kv_pool(budget_bytes) {
            Ok(pool) => {
                let st = pool.stats();
                eprintln!(
                    "[mllm-serve] continuous batching paged KV pool ready: {} blocks ({} tokens, {:.1} MB)",
                    st.num_blocks,
                    st.num_blocks * KV_BLOCK_SIZE,
                    st.total_bytes as f64 / (1024.0 * 1024.0),
                );
                *paged_pool_slot = Some(pool);
            }
            Err(e) => {
                let _ = first_job
                    .tx
                    .send(EngineEvent::Error(format!("failed to allocate paged KV pool: {e}")));
                return;
            }
        }
    }
    let pool = paged_pool_slot.as_mut().unwrap();

    let can_batch = |job: &EngineJob| -> bool {
        if !job.image_urls.is_empty() || job.embed.is_some() {
            return false;
        }
        if let Some(ref req_m) = job.requested_model
            && req_m != active_model_id
            && crate::registry::resolve_model_path(req_m, false).is_ok()
        {
            return false;
        }
        true
    };

    let admit_job = |job: EngineJob,
                     model: &mut MetalTransformerModel,
                     pool: &mut MetalPagedKvPool,
                     active: &mut Vec<ActiveSeq<'t>>| {
        let use_json_grammar = job
            .response_format
            .as_ref()
            .is_some_and(ResponseFormat::is_json);
        let effective_thinking = !use_json_grammar && job.enable_thinking;
        let prompt = if tokenizer.token_to_id("<|im_start|>").is_some() {
            let (s, _) = format_qwen_chat(
                &model.config.model_type,
                &job.messages,
                &job.tools,
                effective_thinking,
                job.response_format.as_ref(),
            );
            s
        } else {
            let msg_refs: Vec<(&str, &str)> = job
                .messages
                .iter()
                .map(|m| (m.role.as_str(), m.content.as_str()))
                .collect();
            tokenizer.format_messages(&model.config.model_type, &msg_refs)
        };
        let prompt_tokens = tokenizer.encode(&prompt);
        if prompt_tokens.is_empty() {
            let _ = job.tx.send(EngineEvent::Error("empty prompt".to_owned()));
            return;
        }

        let t_pre = Instant::now();
        let (mut block_table, matched_tokens) = pool.allocator.match_prefix(&prompt_tokens);
        if let Err(e) = pool
            .allocator
            .ensure_blocks_for_tokens(&mut block_table, prompt_tokens.len() + 1)
        {
            pool.allocator.release_sequence(&block_table);
            let _ = job.tx.send(EngineEvent::Error(format!("KV pool error: {e}")));
            return;
        }

        let logits = match model.forward_prefill_paged(
            &prompt_tokens[matched_tokens..],
            matched_tokens,
            &block_table,
            pool,
        ) {
            Ok(l) => l,
            Err(e) => {
                pool.allocator.release_sequence(&block_table);
                let _ = job.tx.send(EngineEvent::Error(format!("prefill error: {e}")));
                return;
            }
        };
        let prompt_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        pool.allocator
            .register_full_blocks(&prompt_tokens, &block_table);

        let mut rng = ChaCha8Rng::seed_from_u64(job.seed);
        let mut json_grammar = if use_json_grammar {
            Some(JsonGrammarState::new_object())
        } else {
            None
        };
        let first_tok_opt = sample_next(
            &logits,
            tokenizer,
            eos_ids,
            job.temperature,
            job.top_p,
            &mut rng,
            &mut json_grammar,
        );

        let buffer_output = job.schema.is_some() || !matches!(job.tool_choice, ToolChoice::Auto);
        let emitter = StopWindowEmitter::new(buffer_output, &job.stops);
        let mut seq = ActiveSeq {
            job,
            decoder: StreamDecoder::new_preserving_markers(tokenizer),
            emitter,
            json_grammar,
            rng,
            block_table,
            all_tokens: prompt_tokens.clone(),
            pending_tok: 0,
            pos: prompt_tokens.len(),
            prompt_tokens: prompt_tokens.len(),
            cached_tokens: matched_tokens,
            prompt_ms,
            decode_start: Instant::now(),
            generated: 0,
        };

        let Some(tok0) = first_tok_opt else {
            finish_seq(seq, pool, model_type, "stop");
            return;
        };
        if seq.job.max_tokens == 0 {
            finish_seq(seq, pool, model_type, "length");
            return;
        }
        if eos_ids.contains(&tok0) {
            finish_seq(seq, pool, model_type, "stop");
            return;
        }
        seq.generated = 1;
        let piece = seq.decoder.push(tok0);
        if let Some(reason) = seq.emitter.push_piece(&piece, &seq.job.stops, &seq.job.tx) {
            finish_seq(seq, pool, model_type, reason);
            return;
        }
        if seq.generated >= seq.job.max_tokens || seq.job.tx.is_closed() {
            let reason = if seq.generated >= seq.job.max_tokens {
                "length"
            } else {
                "stop"
            };
            let flush = seq.decoder.flush();
            seq.emitter
                .flush_remaining(reason, &seq.job.stops, &flush, &seq.job.tx);
            finish_seq(seq, pool, model_type, reason);
            return;
        }
        seq.pending_tok = tok0;
        active.push(seq);
    };

    let mut active: Vec<ActiveSeq<'t>> = Vec::with_capacity(MAX_BATCH);
    admit_job(first_job, model, pool, &mut active);
    while active.len() < MAX_BATCH {
        match job_rx.try_recv() {
            Ok(j) if can_batch(&j) => admit_job(j, model, pool, &mut active),
            Ok(j) => {
                deferred_jobs.push_back(j);
                break;
            }
            Err(_) => break,
        }
    }

    while !active.is_empty() {
        while active.len() < MAX_BATCH {
            match job_rx.try_recv() {
                Ok(j) if can_batch(&j) => admit_job(j, model, pool, &mut active),
                Ok(j) => {
                    deferred_jobs.push_back(j);
                    break;
                }
                Err(_) => break,
            }
        }
        if active.is_empty() {
            break;
        }

        let mut alloc_failed_idx = Vec::new();
        for (idx, seq) in active.iter_mut().enumerate() {
            if let Err(e) = pool
                .allocator
                .ensure_blocks_for_tokens(&mut seq.block_table, seq.pos + 1)
            {
                let _ = seq.job.tx.send(EngineEvent::Error(format!("KV pool error: {e}")));
                alloc_failed_idx.push(idx);
            }
        }
        for idx in alloc_failed_idx.into_iter().rev() {
            let seq = active.swap_remove(idx);
            pool.allocator.release_sequence(&seq.block_table);
        }
        if active.is_empty() {
            break;
        }

        let token_ids: Vec<u32> = active.iter().map(|s| s.pending_tok).collect();
        let positions: Vec<usize> = active.iter().map(|s| s.pos).collect();
        let bt_slices: Vec<&[u32]> = active.iter().map(|s| s.block_table.as_slice()).collect();

        let single_greedy = active.len() == 1
            && active[0].job.temperature == 0.0
            && active[0].json_grammar.is_none();

        let sampled_tokens: Vec<Option<u32>> = if single_greedy {
            match model.forward_decode_single_paged_argmax(
                token_ids[0],
                positions[0],
                bt_slices[0],
                pool,
            ) {
                Ok(tok) => vec![Some(tok)],
                Err(e) => {
                    for seq in active.drain(..) {
                        pool.allocator.release_sequence(&seq.block_table);
                        let _ = seq
                            .job
                            .tx
                            .send(EngineEvent::Error(format!("paged decode error: {e}")));
                    }
                    break;
                }
            }
        } else {
            let logits_batch = match model.forward_decode_batch_paged(
                &token_ids,
                &positions,
                &bt_slices,
                pool,
            ) {
                Ok(lb) => lb,
                Err(e) => {
                    for seq in active.drain(..) {
                        pool.allocator.release_sequence(&seq.block_table);
                        let _ = seq
                            .job
                            .tx
                            .send(EngineEvent::Error(format!("batched decode error: {e}")));
                    }
                    break;
                }
            };
            active
                .iter_mut()
                .enumerate()
                .map(|(idx, seq)| {
                    sample_next(
                        &logits_batch[idx],
                        tokenizer,
                        eos_ids,
                        seq.job.temperature,
                        seq.job.top_p,
                        &mut seq.rng,
                        &mut seq.json_grammar,
                    )
                })
                .collect()
        };

        let mut finished: Vec<(usize, &'static str)> = Vec::new();
        for (idx, seq) in active.iter_mut().enumerate() {
            seq.all_tokens.push(seq.pending_tok);
            seq.pos += 1;

            let Some(next_tok) = sampled_tokens[idx] else {
                finished.push((idx, "stop"));
                continue;
            };
            if eos_ids.contains(&next_tok) {
                finished.push((idx, "stop"));
                continue;
            }
            seq.generated += 1;
            let piece = seq.decoder.push(next_tok);
            if let Some(reason) = seq.emitter.push_piece(&piece, &seq.job.stops, &seq.job.tx) {
                finished.push((idx, reason));
                continue;
            }
            if seq.generated >= seq.job.max_tokens {
                finished.push((idx, "length"));
                continue;
            }
            if seq.job.tx.is_closed() {
                finished.push((idx, "stop"));
                continue;
            }
            seq.pending_tok = next_tok;
        }

        for (idx, reason) in finished.into_iter().rev() {
            let mut seq = active.swap_remove(idx);
            let flush = seq.decoder.flush();
            seq.emitter
                .flush_remaining(reason, &seq.job.stops, &flush, &seq.job.tx);
            finish_seq(seq, pool, model_type, reason);
        }
    }
}
