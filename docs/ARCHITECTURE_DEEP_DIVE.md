# `mllm` Architecture Deep Dive: Metal 4 Kernels, Memory Ceilings & Speculative Rollback

This document records the core engineering architecture and explicit performance/memory tradeoffs inside `mllm`.

---

## 1. Modular Metal 4 Runtime & Zero-Copy Unified Memory

`mllm-core` compiles 10 focused MSL shader modules ([`crates/mllm-core/shaders/`](../crates/mllm-core/shaders/)) in parallel at build time (`crates/mllm-core/build.rs`) and links them into a single embedded `mllm.metallib` (zero Xcode Command Line Tools required at runtime).

- **Zero-copy `mmap` weight binding:** Safetensors shards are memory-mapped with `memmap2` and bound directly into `MTLBuffer` with `StorageModeShared | HazardTrackingModeUntracked` (`crates/mllm-core/src/metal/context.rs`). There is no CPU→GPU weight copy on model load.
- **Explicit barriers + single-command-buffer batching:** Every transformer forward step is encoded into a single `MTLCommandBuffer` via `MetalBatch` (`crates/mllm-core/src/metal/batch/`) with explicit `memoryBarrierWithScope(MTLBarrierScope::Buffers)` between dependent dispatches.
- **Pipelined `MTLEvent` execution:** Decode steps commit asynchronously (`commit_pipelined`) with an `MTLEvent` signal so the CPU encodes step `t + 1` while the GPU finishes step `t`, eliminating inter-token CPU launch bubbles.

### Shader Module Breakdown

| Module | Responsibilities |
|---|---|
| `common.h` | Shared Metal 3.2/4.0 headers, F16/BF16 scalar decode, Q4/Q6 dot helpers, shared C-ABI parameter structs |
| `norm_rope.metal` | Quantized/dense embeddings, RMSNorm (+ fused residual), RoPE + fused KV write, SwiGLU |
| `gemv.metal` | Bandwidth-saturated Q4 QMV decode kernels, fused QKV/Quad/SwiGLU/RMS/Argmax decode |
| `quant.metal` | Row-packed Q4 (`g=64`) decode kernels + Q6/Q8 QMV and small-batch QMM |
| `gemm_m4.metal` | Metal 4 `mpp::tensor_ops` quantized GEMM, two-stage FP16 dequant+GEMM, per-row INT8 Metal 4 QMM, Metal 3.2 fallback |
| `attention.metal` | Causal SDPA, Metal 4 FlashAttention prefill, Split-KV & fused-RoPE GQA decode |
| `deltanet.metal` | Qwen 3.5 hybrid kernels: gated attention, interleaved M-RoPE, causal conv1d, 3-stage WY & fused Gated DeltaNet |
| `moe_m4.metal` | Zero-CPU-sync expert-bucketed Metal 4 MoE prefill (`moe_build_expert_tiles` + `moe_gather_qmm_*`) |
| `qwen4.metal` | Qwen 4 sigmoid DeltaNet, 4-stream Hyper-Connections, PLE dilated conv, QSA sparse attention, MTP combine |
| `vision_gemma4.metal` | Qwen 3.5 Vision Tower + Gemma 4 GeGLU, softcap, proportional RoPE, sliding/D=512 SDPA, and Gemma 4 MoE/Vision |
| `sampling.metal` | 2-stage on-GPU batched argmax over F32 logits (returns only a 4-byte `u32` token ID to CPU) |

---

## 2. Metal 4 Neural Accelerator Prefill & INT8 Two-Stage QMM

On Apple M5-class GPUs (`__METAL_VERSION__ >= 400`), `mllm` uses `MetalPerformancePrimitives` (`mpp::tensor_ops`) for prefill and batched verification:

1. **Direct-device `tensor<half>` A-matrix + double-buffered `Bs[2][64*64]`:** Avoids copying activations into threadgroup memory (relying on L1/L2 cache) while overlapping next-tile Q4 dequantization with Neural Accelerator matmul (`gemm_m4.metal`).
2. **One-Shot Per-Row INT8 Metal 4 QMM:** Uses a lazily allocated 40 MB FP16 scratchpad (`metal_common::DEQUANT_SCRATCH_F16_ELEMS`) partitioned into `[0..8MB) xq`, `[8..9MB) scales`, `[9..24MB) wi0`, `[24..39MB) wi1` to run double-buffered INT8 Neural Accelerator GEMM at ~2× FP16 compute throughput.
3. **Automatic Metal 3.2 fallback:** `build.rs` probes `-std=metal4.0` once and falls back cleanly to `-std=metal3.2` (`simdgroup_half8x8`) on older macOS SDKs or M1–M4 Macs.

---

## 3. Hard Tradeoff: Chunked Prefill vs. macOS Metal GPU Watchdog

Above 2,048 tokens, `mllm` automatically chunks prefill into **2,048-token Metal command buffers** (`qwen3_5_metal.rs::prefill_chunked`).

- **Cost:** Adds ~4–12% cold prefill wall time at 4K–32K context vs. an unchunked monolithic graph (because weights are re-read per 2K chunk).
- **Benefit:**
  1. Caps GPU activation scratchpad memory at **~250 MB** instead of scaling to 10+ GB at 48K–64K context—preventing macOS swap thrash on 16–64 GB Macs.
  2. Guarantees every submitted `MTLCommandBuffer` finishes well below the macOS Metal GPU watchdog timeout (~2–5 s per command buffer).

---

## 4. CPU `mmap`-Backed Qwen 4 PLE (Engram)

Qwen 4's sparse Per-Layer Embedding (PLE / Engram) tables account for ~20B parameters (>11–20 GB on disk), yet only a tiny handful of N-gram rows are touched per token.

- `crates/mllm-model/src/qwen4_ple.rs` keeps the PLE shards purely in CPU `mmap` address space rather than wiring them into Metal GPU buffers.
- Per token, the CPU computes the hashed N-gram indices, gathers only the active rows in microseconds, and writes the tiny per-token embedding vector into unified memory for the Metal `q4_ple_gate` and `q4_ple_dilated_conv_silu_add` kernels.
- **Result:** Saves >11–20 GB of Metal wired memory with negligible latency impact, allowing `Qwen4-35B-A3B-6bit` to run comfortably alongside IDE/browser workloads on a 64 GB Mac.

---

## 5. Native Qwen 4 MTP Speculative Decoding & Zero-Replay Blit Rollback

When `mtp.safetensors` is present, `mllm` runs native Multi-Token Prediction speculative decoding (`MLLM_MTP_K=1` by default, delivering ~91–92% acceptance on Apple Silicon):

1. **Snapshot before verify:** Before running the batched verification pass over `[accepted, draft_1, ..., draft_k]`, `mllm` records lightweight GPU-side snapshots of the recurrent states (DeltaNet SSM state, causal conv1d ring buffer, PLE dilated conv history) using `MetalContext::blit_copy_many` (`MTLBlitCommandEncoder`).
2. **Single batched verify + fused GPU argmax:** Verifies all `K + 1` tokens in one Metal 4 pass.
3. **Zero-replay rollback on rejection:** If draft token `j` is rejected, `rollback_verify_state` restores the exact recurrent DeltaNet/conv1d/PLE snapshot at step `j` via a single GPU blit copy—**zero** token replay and **100% bit-exact lossless greedy equivalence** with standard autoregressive decoding.

---

## 6. Hybrid Automatic Prefix Caching (APC) & Agentic API Parity

`PrefixCache<Snapshot>` (`crates/mllm-model/src/prefix_cache.rs`) stores LRU snapshots of full-attention KV caches alongside exact recurrent DeltaNet SSM/conv, QSA indexer keys, PLE history, and MTP state at system and per-turn boundaries.

All three HTTP APIs in `mllm serve` share the exact same GPU worker and APC:
- `POST /v1/chat/completions` (OpenAI Chat Completions + streaming SSE + `prompt_tokens_details.cached_tokens`)
- `POST /v1/messages` (Anthropic Messages API + streaming SSE + `thinking` + `tool_use` + `cache_read_input_tokens`)
- `POST /v1/responses` (OpenAI Responses API + streaming SSE + `input_tokens_details.cached_tokens`)

---

## 7. Reproducing Benchmarks & Quality Parity

Every claim can be independently reproduced in one command:

```bash
./benchmarks/run.sh qwen4:35b
```

See [`benchmarks/README.md`](../benchmarks/README.md) for single-engine isolation rules, optional `mlx-lm` / `llama.cpp` comparison flags, and JSON/Markdown report outputs.
