# `mllm` — Minimal Technical Specification (v0.1)

> A minimal, blazing-fast local LLM inference engine written from scratch in Rust + Metal for **Apple Silicon** — zero ML frameworks, zero bloat, engineered to saturate unified memory bandwidth and unlock Cerebras-style local speeds via speculative decoding.

---

## 1. Goal & Philosophy

Build the **smallest possible pure-Rust + Apple Metal inference engine** that loads real open-weight 4-bit models directly from disk and runs them at hardware-roofline speed locally on Apple Silicon (targeting Apple M5 Pro with Metal 4, with seamless support for M1–M4).

### Ruthless Minimalism Rules (v0.1)
- **Zero ML Frameworks**: No `mlx`, `llama.cpp`, `candle`, `burn`, `tch`, or `tokenizers` crates. Every tensor op, Metal kernel, model layer, and BPE tokenizer is written from scratch.
- **One Model Format First**: **MLX-format Safetensors** (`mlx-community/*-4bit` + standard `F16`/`BF16` Safetensors). Safetensors takes ~60 lines of Rust to memory-map zero-copy, and MLX 4-bit affine quantization (`w = q * scale + bias`) is both the simplest and fastest format to dequantize in Metal shaders.
- **One Unified Transformer Architecture**: A single clean implementation supporting **Llama 3** and **Qwen 2.5 / Qwen 3** (they share 95% of the exact same math; differences are handled by 2 config flags: `attention_bias` and `qk_norm`).
- **Only 8 Core Metal Kernels**: No generic autograd graph or compiler—just 8 hand-tuned `.metal` shaders executing a full forward pass inside a single batched `MTLCommandBuffer`.
- **Single-Request Zero-Allocation Loop**: Pre-allocated static activation scratchpad + pre-allocated contiguous `F16` KV cache = **0 allocations per generated token**.

---

## 2. Minimal Workspace Layout (3 Crates)

```text
mllm/
├── Cargo.toml                  # Workspace manifest
├── SPEC.md                     # This specification
├── References.md               # Glossary of terms
└── crates/
    ├── mllm-core/              # Buffer, Tensor view, MLX_Q4/F16/BF16/F32, CPU ref + Metal backend, 8 .metal kernels
    │   ├── build.rs            # Compiles shaders/*.metal -> .metallib via xcrun
    │   └── shaders/            # Hand-tuned Apple Silicon MSL shaders
    ├── mllm-model/             # Zero-copy Safetensors loader, BPE tokenizer, Llama/Qwen forward pass, KV cache, Speculative engine
    └── mllm-cli/               # Single `mllm` binary: `run`, `serve`, `bench`
```

### Minimal Dependencies
| Purpose | Crate(s) |
| :--- | :--- |
| Apple Silicon Metal API | `objc2-metal`, `objc2-foundation` |
| Zero-copy Safetensors I/O | `memmap2` |
| JSON config / Safetensors / tokenizer / HTTP | `serde`, `serde_json` |
| Half-precision floats (`f16`, `bf16`) | `half` |
| Minimal CLI | `clap` |
| Minimal OpenAI SSE server (`mllm serve`) | `tokio`, `axum` |
| Sampling RNG | `rand`, `rand_chacha` |
| Error handling | `thiserror` |

---

## 3. Core Compute Engine (`mllm-core`)

### 3.1 Data Types
Only the 4 types needed for real MLX models and exact verification:
- `F32` — CPU reference backend, RMSNorm accumulators, logits/sampling.
- `F16` — Activations, KV cache, non-quantized weights (`scales`, `biases`, norms).
- `BF16` — Native weights/scales in Llama 3 / Qwen 3 Safetensors.
- `MLX_Q4` — Packed 4-bit unsigned weights (`uint32`, 8 weights per `u32`) paired with per-group `scales` and `biases` (`group_size` = 64 or 128), dequantized on the fly via $w = q \cdot s + b$.

### 3.2 Apple Silicon Execution Model
- **Zero-Copy Unified Memory**: Safetensors files are memory-mapped with `memmap2` and bound directly into `MTLBuffer` (`StorageModeShared | HazardTrackingModeUntracked`) — instant cold load (`< 200 ms`) and zero weight copies.
- **Static Activation Arena**: Pre-allocate all scratch buffers (`q`, `k`, `v`, `attn_out`, `gate`, `up`, `hidden`, `logits`) once when the model loads.
- **Single-Command-Buffer Batching**: Encode all $L$ Transformer layers for a step into a single `MTLCommandBuffer` (using explicit `memoryBarrierWithScope` between dependent dispatches), synchronizing with the CPU only once at the end of the step to read the 4-byte sampled token ID.
- **CPU Reference Backend**: Simple, exact `F32` Rust reference implementations for all 8 ops so every Metal shader is verified mathematically (`max_abs_err < 1e-3`).

### 3.3 The 8 Metal Kernels (`crates/mllm-core/shaders/`)

| # | Kernel | Purpose & Optimization |
| :-: | :--- | :--- |
| 1 | **`embedding`** | Gather token rows from `F16`/`BF16` or `MLX_Q4` embedding table into `hidden` |
| 2 | **`rms_norm`** | RMSNorm (with optional fused residual add `x += residual`) using `simd_sum` |
| 3 | **`rope_kv_write`** | Apply RoPE rotation to `Q` and `K` (plus optional QK-Norm for Qwen 3) and write `K`, `V` directly into the contiguous `F16` KV cache at `pos` |
| 4 | **`qmv_mlx_q4`** | **Decode hot path (`M = 1..4`)**: Coalesced `uint4` loads, branchless 4-bit unpack + `fma(q, scale, bias)` in registers, `simd_sum` reduction — engineered to hit `>= 80%` peak Apple Silicon bandwidth |
| 5 | **`qmm_mlx_q4`** | **Prefill & Speculative Verify (`M >= 8`)**: Tiled quantized GEMM using Metal 4 `mpp::tensor_ops` (M5 GPU Neural Accelerators) with `simdgroup_half8x8` fallback (M1–M4) |
| 6 | **`sdpa_causal`** | Fused causal Grouped-Query Attention (GQA) over the `F16` KV cache (online softmax, no $O(T^2)$ matrix materialization) |
| 7 | **`swiglu`** | Element-wise `silu(gate) * up` |
| 8 | **`sample_token`** | On-GPU greedy argmax or temperature + Top-P sampling returning only a `u32` token ID (4 bytes) to CPU |

*(Plus a tiny `mv_f16` / `mm_f16` fallback for unquantized `lm_head` or `F16` models.)*

---

## 4. Model, Tokenizer & Inference (`mllm-model`)

### 4.1 Zero-Copy Safetensors Loader
- Reads `config.json`, optional `model.safetensors.index.json`, and `*.safetensors` via `memmap2`.
- Automatically detects `quantization` metadata (`bits = 4`, `group_size = 64|128`) and pairs `*.weight`, `*.scales`, and `*.biases` tensors into `QuantizedLinear` layers with zero memory copies.

### 4.2 Unified Llama 3 / Qwen 2.5 / Qwen 3 Architecture
Single `Transformer` struct parameterized by `ModelConfig`:
- Token Embedding (`tie_word_embeddings` supported)
- $L$ Decoder Layers:
  - Pre-Norm `RMSNorm` -> `Q, K, V` projections (optional QKV bias for Qwen 2.5; optional `QK-Norm` for Qwen 3) -> `RoPE` (configurable `rope_theta` + Llama-3 scaling) -> GQA Causal Attention -> `O` projection + Residual
  - Pre-Norm `RMSNorm` -> `SwiGLU` (`W_gate`, `W_up`, `W_down`) + Residual
- Final `RMSNorm` -> `LM Head`
- **Contiguous Pre-Allocated KV Cache**: `[n_layers, n_kv_heads, max_seq_len, head_dim]` in `F16`.

### 4.3 Pure-Rust BPE Tokenizer & Chat Formatting
- Parses HuggingFace `tokenizer.json` (BPE vocab, merges, special tokens, byte-level pre-tokenizer).
- Streaming UTF-8 decoder (buffers split multi-byte characters cleanly).
- Minimal built-in prompt formatters for ChatML (Qwen) and Llama-3.

### 4.4 Minimal Speculative Decoding (The Local Speed Multiplier)
Because `qmm_mlx_q4` verifies $K$ tokens in parallel on M5 Neural Accelerators in nearly the same time as 1 token:
1. **N-Gram Prompt Lookup** (~100 lines, 0 extra RAM): Matches recent 3-token suffixes in the prompt/output to propose $K$ draft tokens for free.
2. **Draft-Model Speculative Decoding**: Loads a tiny second `Transformer` (e.g., `Qwen2.5-0.5B-4bit` alongside `Qwen2.5-7B-4bit`) sharing the same `MetalContext`, proposes $K = 4\text{–}8$ tokens, and verifies all $K+1$ in one `qmm_mlx_q4` pass with exact lossless rejection sampling.

---

## 5. Minimal CLI & OpenAI-Compatible Server (`mllm-cli`)

Just **3 subcommands**:

```bash
# 1. Local streaming generation (with optional --draft or --ngram speculative decoding)
mllm run ./models/Qwen2.5-7B-Instruct-4bit \
  --prompt "Explain Metal simdgroups in 3 bullets" \
  --draft ./models/Qwen2.5-0.5B-Instruct-4bit \
  --max-tokens 256

# 2. Minimal OpenAI & Cerebras-compatible HTTP/SSE server
#    Endpoints: POST /v1/chat/completions (streaming + non-streaming + time_info), GET /v1/models
mllm serve ./models/Qwen2.5-7B-Instruct-4bit \
  --draft ./models/Qwen2.5-0.5B-Instruct-4bit \
  --port 8000

# 3. Hardware roofline benchmark (prefill tok/s, decode tok/s, achieved GB/s & % peak bandwidth)
mllm bench ./models/Qwen2.5-7B-Instruct-4bit \
  --prompt-len 512 \
  --gen-len 128
```

### Minimal `time_info` Output (CLI & `/v1/chat/completions`)
Every run reports:
- `prompt_tokens`, `prompt_ms`, `prefill_tok_per_sec`
- `completion_tokens`, `decode_ms`, `decode_tok_per_sec`
- `effective_bandwidth_gbps` (bytes read / decode time)
- `speculative_acceptance_rate` (when `--draft` or `--ngram` is enabled)

---

## 6. Verification Strategy

1. **CPU Reference Correctness**: Run a real small local model (e.g., `Qwen2.5-0.5B-Instruct-4bit` or `Llama-3.2-1B-Instruct-4bit`) on `Device::Cpu` and verify coherent, reference-matching greedy text output.
2. **CPU vs. Metal Parity**: Every one of the 8 Metal kernels + full end-to-end model logits must match `Device::Cpu` within `< 1e-3`.
3. **Lossless Speculative Proof**: Greedy output with `--ngram` and `--draft` MUST be **100% token-for-token identical** to standard decoding.
4. **Bandwidth Roofline Gate**: `mllm bench` measures achieved `GB/s` on `qmv_mlx_q4` and verifies `>= 80%` of measured unified memory bandwidth.

---

## 7. Build Plan (4 Tight Milestones)

### Milestone 1 — Working End-to-End CPU Engine
- Set up the 3-crate Cargo workspace (`mllm-core`, `mllm-model`, `mllm-cli`).
- Implement zero-copy Safetensors `mmap` loader (including `MLX_Q4` unpack) and pure-Rust BPE `tokenizer.json` loader.
- Implement CPU reference ops and the unified Llama 3 / Qwen 2.5 / Qwen 3 forward pass + contiguous KV cache.
- **Done when**: `mllm run --device cpu` loads a real `mlx-community` 4-bit model and streams coherent, exact greedy text.

### Milestone 2 — Blazing-Fast Apple Silicon Metal Backend
- Wire `objc2-metal` + `build.rs` `.metallib` compiler + zero-copy `StorageModeShared | HazardTrackingModeUntracked` buffers + single-command-buffer batching.
- Implement and tune the **8 Metal kernels** (including bandwidth-saturated `qmv_mlx_q4` and M5 Metal 4 / `simdgroup` `qmm_mlx_q4`).
- **Done when**: All CPU-vs-Metal parity tests pass and `mllm bench` hits `>= 80%` unified memory bandwidth with zero per-token allocations.

### Milestone 3 — Minimal OpenAI/Cerebras Server (`mllm serve`)
- Add `axum` + `tokio` HTTP server with `POST /v1/chat/completions` (streaming SSE + `time_info`) and `GET /v1/models`.
- **Done when**: Standard OpenAI Python/curl clients stream blazing-fast local responses from `http://localhost:8000/v1`.

### Milestone 4 — Speculative Decoding (Cerebras-Style Burst Speed)
- Implement N-Gram prompt lookup (`--ngram`) and Draft-Model speculative decoding (`--draft`) using `qmm_mlx_q4` parallel verification + lossless rejection sampling.
- **Done when**: Greedy outputs match standard decoding bit-for-bit while delivering **2x–3.5x** higher effective `tok/s` in `mllm bench`.

---

## 8. Explicitly Deferred to v0.2+ (Not in v0.1 Scope)
- GGUF loader & K-quants (`Q4_K`, `Q6_K`, `Q8_0`)
- Paged KV Cache, Radix Prefix Caching & Continuous Batching
- Sparse Mixture-of-Experts (`Qwen3-MoE` / `DeepSeek`)
- Predicted Outputs (`prediction` API parameter) & JSON Schema Constrained Decoding
- Multi-Model Multiplexing (`/v1/embeddings`) & `mllm pull` / `mllm quantize`
- Multi-Mac Thunderbolt 5 Disaggregated Prefill/Decode workers
