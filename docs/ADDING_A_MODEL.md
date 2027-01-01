# Adding a New Model Architecture to `mllm` (Day-0 Playbook)

This guide outlines the exact 5-step checklist for shipping Day-0 support for a new open-weight model family in `mllm` within 24–48 hours while preserving `< 1e-3` CPU-vs-Metal numerical parity and zero throughput regression.

---

## Step 1: Classify the Architecture (`crates/mllm-model/src/arch.rs`)

Most frontier open-weight releases map directly onto one of `mllm`'s three Metal execution families:

| `ArchFamily` | Examples | Already Supported Out of the Box |
|---|---|---|
| **`DenseTransformer`** | Llama 3, Mistral, Qwen 2.5, Qwen 3, Qwen3-Embedding | Fused QKV/SwiGLU/LM-Head, 1-pass QK-Norm + RoPE + SDPA, Continuous Batching + Radix KV Cache, `POST /v1/embeddings`, Zero-Copy GGUF (`Q4_K`, `Q6_K`, `Q8_0`) |
| **`HybridDeltaNetMoe`** | Qwen 3.5, Qwen 4 | Gated DeltaNet recurrence, Metal 4 Gather-QMM MoE, `mmap` PLE, QSA, MTP speculative decoding, hybrid prefix cache |
| **`Gemma4Multimodal`** | Gemma 4 (26B/31B) | Sliding-window + Global attention, GeGLU, logit softcap, native SigLIP vision tower |

Update `describe_architecture(cfg: &ModelConfig)` in `crates/mllm-model/src/arch.rs` to declare the new model's `ArchCapabilities` (chat, tools, embeddings, continuous batching, vision, MTP).

---

## Step 2: Config & Tokenizer (`config.rs`, `tokenizer.rs`, `gguf.rs`)

1. **Config (`crates/mllm-model/src/config.rs`):**
   - Add any new `config.json` fields with `#[serde(default)]` so existing configs never break.
   - Verify `head_dim()`, `num_kv_heads()`, `rope_scaling_spec()`, and `eos_token_ids()`.
2. **GGUF Metadata (optional, `crates/mllm-model/src/gguf.rs`):**
   - If the architecture uses non-standard GGUF metadata keys (`<arch>.attention.head_count`, etc.), map them in `GgufStore::to_model_config()`.
3. **Chat Template & Tool Parsing (`crates/mllm-model/src/tools.rs`):**
   - Reuse `format_qwen_chat` / `format_gemma4_chat` or add a dedicated formatter + unit test covering multi-turn tool calls and reasoning (`<think>`) tags.

---

## Step 3: Weight Loading & Forward Pass

- **If it fits `DenseTransformer`:**
  - Verify tensor names in `MetalTransformerModel::from_store_with_cache` (Safetensors) and `from_gguf` (GGUF).
  - You automatically inherit Metal 4 prefill, fused decode, continuous batching, Radix KV cache, and `/v1/embeddings` with **zero new shaders**.
- **If it introduces a new layer op (e.g., new norm, activation, or attention variant):**
  - Add a focused shader in `crates/mllm-core/shaders/<feature>.metal` and register it in `crates/mllm-core/build.rs`.
  - Add the Rust encoder method in `crates/mllm-core/src/metal/batch/` and cache hot pipelines via `OnceCell` in `crates/mllm-core/src/metal/context.rs` (avoid per-layer `lazy_pso` lookups in decode loops).

---

## Step 4: Mandatory CPU-vs-Metal Numerical Parity Test

Every new kernel or model path **must** have a deterministic parity test in `crates/mllm-core/src/metal/tests.rs`:

- Compare Metal output against an explicit FP32 CPU reference on synthetic weights & activations.
- Assert max absolute error `< 1e-3` (or `< 2e-2` for F16-accumulated Metal 4 prefill GEMMs).
- Run `cargo test --workspace` and verify 0 failures and 0 warnings.

---

## Step 5: Benchmark & Quality Exit Gate

Before opening a PR or cutting a release:

1. **Zero-regression check on existing models:**
   ```bash
   ./target/release/mllm bench <existing-model> --prompt-len 512 --gen-len 128
   ```
2. **New model verification:**
   - Run `mllm inspect <new-model>` to confirm tensor counts, active weights, and zero-copy load time.
   - Run `mllm run <new-model> -p "..." --temperature 0` on deterministic factual + reasoning prompts.
   - Run `benchmarks/run_benchmarks.py` across `PP512,PP2048,PP4096,PP8192` + `TG128` and record the hardware, model, and effective memory bandwidth (GB/s).
