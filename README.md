<div align="center">

# `mllm`

**Pure-Rust + Custom Apple Silicon Metal 4 LLM Inference Engine**

*Zero Python. Zero ML frameworks. One native binary.*

[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon%20(Metal%204)-0ea5e9?style=flat-square&logo=apple&logoColor=white)](#requirements)
[![Language](https://img.shields.io/badge/rust-edition%202024-f97316?style=flat-square&logo=rust&logoColor=white)](#workspace-architecture)
[![Models](https://img.shields.io/badge/models-Qwen4%20%7C%20Qwen3.5%20%7C%20Gemma4%20%7C%20Llama3-10b981?style=flat-square)](#supported-models)
[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-64748b?style=flat-square)](#license)

[Benchmarks](#benchmarks) • [Why `mllm`?](#why-mllm) • [Quick Start](#quick-start) • [OpenAI API & OpenCode](#openai-compatible-server--opencode) • [Architecture](#architecture)

</div>

---

`mllm` is a minimal, high-performance local LLM inference engine written from scratch in Rust and Metal Shading Language (MSL). It loads standard **MLX Safetensors** checkpoints directly onto Apple Silicon Unified Memory and runs hand-tuned Metal 4 compute kernels—achieving up to **+77.5% faster decode** than Apple's `mlx-lm` and **2.79× faster multi-turn agentic coding sessions** on **Qwen4-35B-A3B 6-bit**.

<p align="center">
  <img src="docs/mllm_vs_mlx_qwen4_benchmark.png" alt="mllm vs mlx-lm Qwen4-35B-A3B 6-bit Benchmark on Apple M5 Pro" width="100%" />
</p>

---

## Benchmarks

All numbers below were measured on an **Apple Mac mini M5 Pro (20-core GPU, 64 GB Unified Memory)** using the exact same `mlx-community/Qwen4-35B-A3B-6bit` snapshot (`temperature=0.0`, `enable_thinking=false`), with **strict full-RAM isolation** (only one engine loaded at a time), **`cached_tokens=0` verified** on every cold test, and **100.0% bit-exact tokenizer parity** with HuggingFace `tokenizers`.

### 1. Autoregressive Decode Across Context Lengths (`cached=0`)

| Workload | Prompt Tokens | `mlx-lm` 0.32.5 | `mllm` (Native MTP) | Speedup vs `mlx-lm` |
|---|---:|---:|---:|---:|
| Short coding (`256` gen) | `42` | `53.6 tok/s` | **`94.2 tok/s`** | **+75.7%** |
| 4K code review (`128` gen) | `3,974` | `49.7 tok/s` | **`88.2 tok/s`** | **+77.5%** |
| 16K codebase (`128` gen) | `17,020` | `49.3 tok/s` | **`83.5 tok/s`** | **+69.4%** |
| 32K codebase (`128` gen) | `34,087` | `48.1 tok/s` | **`79.2 tok/s`** | **+64.7%** |

### 2. Cold Prefill Scaling (`cached=0`, `max_tokens=1`)

| Case | Prompt Tokens | `mlx-lm` 0.32.5 | `mllm` | vs `mlx-lm` |
|---|---:|---:|---:|---:|
| `PP512` | `538` | `1,356.0 tok/s` (`397 ms`) | **`1,646.2 tok/s`** (`327 ms`) | **+21.4%** |
| `PP2048` | `1,910` | `1,878.0 tok/s` (`1.02 s`) | **`2,019.0 tok/s`** (`0.95 s`) | **+7.5%** |
| `PP4096` | `3,972` | **`1,881.5 tok/s`** (`2.11 s`) | `1,804.9 tok/s` (`2.20 s`) | `-4.1%` |
| `PP8192` | `8,458` | **`1,838.8 tok/s`** (`4.60 s`) | `1,687.6 tok/s` (`5.01 s`) | `-8.2%` |
| `PP16384` | `17,018` | **`1,813.5 tok/s`** (`9.38 s`) | `1,615.6 tok/s` (`10.53 s`) | `-10.9%` |
| `PP32768` | `34,087` | **`1,762.4 tok/s`** (`19.34 s`) | `1,552.6 tok/s` (`21.95 s`) | `-11.9%` |

> **Transparent tradeoff:** Above 2K tokens, `mllm` automatically chunks prefill into 2,048-token Metal command buffers. That trades ~4–12% cold prefill speed vs `mlx-lm` in exchange for keeping GPU scratch memory capped at **~250 MB** (instead of 10+ GB at 48K–64K context) and eliminating macOS Metal GPU watchdog timeouts.

### 3. 4-Turn Agentic Coding Session (~8.4K → 9.7K Context, 64 tok/turn)

| Engine | Turn 1 (Cold) | Turn 2 | Turn 3 | Turn 4 | **4-Turn Total** | **Warm Turn Avg** |
|---|---:|---:|---:|---:|---:|---:|
| `mlx-lm` (stateless re-prefill) | `5.95 s` | `6.19 s` | `6.38 s` | `6.58 s` | `25.09 s` | `6.38 s` |
| `mlx-lm` (manual `prompt_cache`) | `5.92 s` | `1.61 s` | `1.65 s` | `1.55 s` | `10.74 s` | `1.61 s` |
| **`mllm` (auto HTTP APC + MTP)** | **`5.85 s`** | **`1.13 s`** | **`1.10 s`** | **`0.92 s`** | **`9.00 s`** | **`1.05 s`** |

`mllm` achieves **96% automatic prefix cache hits** over standard stateless OpenAI HTTP requests—**2.79× faster** overall than stateless `mlx-lm` and **1.53× faster per warm turn** even against `mlx-lm` with manual `prompt_cache`.

---

## Why `mllm`?

| Engineering Feature | What It Does |
|---|---|
| **Native Qwen 4 MTP Speculative Decoding** | Auto-loads `mtp.safetensors`, drafts ahead on GPU, verifies in a single batched pass with fused GPU argmax, and rolls back rejected DeltaNet/conv1d/PLE states via zero-replay `MTLBlitCommandEncoder` copies (~91–92% acceptance). |
| **CPU `mmap`-Backed Qwen 4 PLE (Engram)** | Keeps the 20B-param sparse N-gram embedding tables out of Metal wired memory—reading only the active rows per token from `mmap` in microseconds and saving >11–20 GB of GPU memory. |
| **Hand-Tuned Metal 4 Compute Shaders** | Custom MSL kernels for Q4/Q6/Q8 affine quantized GEMV/GEMM, Metal 4 Neural Accelerator prefill, 3-stage WY Gated DeltaNet recurrence, Split-KV FlashDecoding & QSA sparse attention, and fused Hyper-Connection / SwiGLU decode. |
| **Hybrid Automatic Prefix Caching (APC)** | LRU snapshot cache (`--prefix-cache-mb`) that captures exact Full-Attention KV, QSA indexer keys, recurrent DeltaNet SSM/conv states, PLE history, and MTP KV state at system & per-turn boundaries. |
| **Zero-Dependency Single Binary + `stdio` Mode** | Ships as one native macOS binary. Embed it directly inside desktop apps or workers via zero-socket JSON-lines `mllm stdio`, or run `mllm serve` for any OpenAI-compatible coding agent. |
| **Exact Pure-Rust Tokenizers & Tool Parsers** | Bit-exact Qwen cl100k BPE and Gemma 4 SentencePiece/ByteFallback tokenizers, native streaming XML/JSON tool-call & `<think>` parsers (with zero silent token drops), and byte-level constrained JSON decoding. |

---

## Supported Models

`mllm` loads standard HuggingFace / MLX Safetensors directories (`config.json`, `tokenizer.json`, `*.safetensors`) in **4-bit, 6-bit, and 8-bit MLX affine quantization** (FP16 & BF16 scales/biases), dense **FP16/BF16**, and **zero-copy `mmap` GGUF v2/v3** checkpoints (`Q4_K_M`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`) directly with no conversion step.

| Family | `model_type` | MoE | Vision | Prefix Cache | Native Tools & Reasoning | Speculative Decoding |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **Qwen 4** | `qwen4_moe` | ✅ (256 experts) | ✅ | ✅ (KV + DeltaNet + QSA + MTP) | ✅ (XML + `<think>`) | ✅ **Native MTP** |
| **Qwen 3.5 / 3.6** | `qwen3_5`, `qwen3_5_moe` | ✅ | ✅ | ✅ (KV + DeltaNet) | ✅ (JSON + `<think>`) | — |
| **Gemma 4** | `gemma4` | ✅ | ✅ | ✅ (KV) | ✅ (`<\|tool_call>` + `<\|channel>`) | — |
| **Qwen 2.5 / Qwen 3 / Llama 3** | `qwen2`, `qwen3`, `llama` | — | — | ✅ (KV) | ✅ | ✅ Draft model & N-gram |

---

## Requirements

- **Apple Silicon Mac** (M1–M5; Metal 4 kernels are enabled automatically when built with the Metal 4 SDK, with standard Metal fallbacks for older chips/SDKs).
- **Rust 1.88+** (Edition 2024).
- **Xcode Command Line Tools** (`xcrun metal` / `xcrun metallib` to compile `mllm.metal` into an embedded `.metallib` at build time).

---

## Quick Start

### Build from Source

```bash
git clone https://github.com/madhugb/mllm.git
cd mllm
cargo build --release
```

This produces a single optimized binary at `target/release/mllm`.

### Pull & Run Models (`mllm pull` / `mllm run` / `mllm list`)

`mllm` includes a built-in resumable HuggingFace Hub downloader with SHA-256 verification, short model aliases (`qwen4:35b`, `qwen3:8b`, `gemma4:26b`, `llama3.1:8b`, ...), and automatic reuse of existing `~/.cache/huggingface/hub` snapshots:

```bash
# Download (resumable, SHA-256 verified) into $MLLM_HOME (~/.cache/mllm)
./target/release/mllm pull qwen4:35b

# List locally cached models & aliases
./target/release/mllm list

# Run directly by alias, HuggingFace org/repo, local directory, or .gguf file
./target/release/mllm run qwen4:35b \
  --prompt "Write a lock-free SPSC ring buffer in Rust." \
  --max-tokens 512

# Point directly at an existing Ollama / LM Studio / HuggingFace GGUF file (zero-copy mmap)
./target/release/mllm run /path/to/model-Q4_K_M.gguf \
  --prompt "Explain Metal simdgroups in 3 bullets."
```

With vision or reasoning enabled:

```bash
./target/release/mllm run /path/to/model \
  --prompt "What is wrong with this architecture diagram?" \
  --image ./arch.png \
  --think
```

### Benchmark & Inspect (`mllm bench` / `mllm inspect`)

```bash
# Measure synthetic prefill, decode tok/s, and achieved memory bandwidth (GB/s)
./target/release/mllm bench qwen4:35b --prompt-len 2048 --gen-len 128

# Reproduce full quality parity + roofline + 4-turn agentic benchmarks
./benchmarks/run.sh qwen4:35b

# Inspect config, quantization group sizes, and zero-copy Safetensors shard layout
./target/release/mllm inspect qwen4:35b
```

---

## OpenAI & Anthropic Server (Claude Code / OpenCode)

Start the local HTTP/SSE server:

```bash
./target/release/mllm serve qwen4:35b \
  --host 127.0.0.1 \
  --port 8000 \
  --prefix-cache-mb 2048 \
  --prefix-cache-dir ~/.cache/mllm/prefix_cache
```

Passing `--prefix-cache-dir` persists hybrid prefix cache snapshots (KV + DeltaNet SSM/conv + QSA + MTP) to SSD with content-addressed `mmap` reload so server restarts resume warm.

**Endpoints:**
- `POST /v1/chat/completions` — OpenAI Chat Completions (streaming SSE and non-streaming), supporting `tools`, `tool_choice`, `response_format` (`json_object` / `json_schema`), `stop`, `enable_thinking`, `reasoning_effort`, multimodal `image_url`, and `prompt_tokens_details.cached_tokens`.
- `POST /v1/messages` — Anthropic Messages API (streaming SSE and non-streaming), supporting `system` blocks, `tools`, `tool_choice`, `tool_use`/`tool_result`, `thinking` blocks, `image` blocks, and `usage.cache_read_input_tokens` for Claude Code and Anthropic SDKs.
- `POST /v1/responses` — OpenAI Responses API (streaming SSE and non-streaming) with `instructions`, `input` items, `function_call`/`function_call_output`, `reasoning`, and `input_tokens_details.cached_tokens`.
- `GET /v1/models` — active model plus locally cached models available for lazy hot-swap.
- `GET /health` — liveness & GPU worker health check (`503` if worker is unavailable).

For `json_schema`, the server validates the generated JSON against the supplied schema. For required or named tool choices, it checks that the model called an allowed tool. These requests buffer generation before sending SSE content and return an error if validation fails.

### Using with Claude Code

Point Claude Code directly at `mllm serve`:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=local claude
```

### Quick `curl` Test

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4:35b",
    "messages": [{"role": "user", "content": "Return a JSON object with 3 Rust crates for HTTP servers."}],
    "response_format": {"type": "json_object"},
    "temperature": 0.0,
    "max_tokens": 128
  }'
```

### Using with [OpenCode](https://opencode.ai)

Add a local provider to `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "mllm-local/qwen4:35b",
  "small_model": "mllm-local/qwen4:35b",
  "provider": {
    "mllm-local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Local mllm",
      "options": {
        "baseURL": "http://127.0.0.1:8000/v1",
        "apiKey": "local"
      },
      "models": {
        "qwen4:35b": {
          "name": "Qwen4 35B-A3B 6-bit (mllm)",
          "limit": {
            "context": 65536,
            "output": 16384
          }
        }
      }
    }
  }
}
```

### Zero-Socket Offline Mode (`mllm stdio`)

Need local inference inside a desktop app, CLI tool, or private worker without binding a TCP port? `mllm stdio` loads the model once onto Metal GPU and processes newline-delimited OpenAI `ChatCompletionRequest` JSON on `stdin`/`stdout` with persistent prefix caching:

```bash
echo '{"messages":[{"role":"user","content":"Summarize this diff in one sentence."}],"max_tokens":64}' \
  | ./target/release/mllm stdio /path/to/model --prefix-cache-mb 1024
```

---

## Qwen 4 Native MTP Setup

`mllm` automatically enables native Multi-Token Prediction speculative decoding whenever a `mtp.safetensors` sidecar file (holding the 1-layer Qwen 4 MTP weights) exists inside your model directory.

- Default draft depth is `1` (`MLLM_MTP_K=1`), which delivers ~91–92% acceptance and peak throughput on Apple Silicon.
- Override draft depth or print per-step MTP acceptance diagnostics via environment variables:

```bash
MLLM_MTP_K=1 MLLM_MTP_DIAG=1 ./target/release/mllm run /path/to/Qwen4-35B-A3B-6bit \
  --prompt "Implement quicksort in Rust" -n 256
```

---

## Architecture

```mermaid
flowchart LR
    Client["OpenCode / curl / App"] -->|"HTTP SSE or JSON-lines stdio"| CLI["mllm-cli<br/>Axum Server & CLI"]
    CLI -->|"OpenAI Chat / Tools / JSON Grammar"| Model["mllm-model<br/>Loaders • BPE Tokenizer • APC • MTP"]
    Model -->|"Zero-copy mmap weights"| Disk[("MLX Safetensors<br/>+ PLE N-gram Tables")]
    Model -->|"Command Buffers & Blit Rollback"| Core["mllm-core<br/>Metal 4 Runtime & MSL Shaders"]
    Core --> GPU["Apple Silicon GPU<br/>Unified Memory + Neural Accelerators"]
```

### Embedding in macOS / iOS / iPadOS Apps (`MLLMKit` SwiftPM SDK)

Build the `XCFramework` (`./scripts/build-xcframework.sh`) and embed `MLLMKit` (`sdk/swift/MLLMKit`) in any Swift or SwiftUI app with `< 10` lines of Swift and zero Python/C++ setup:

```swift
import MLLMKit

let engine = try MLLMEngine(modelPath: "/path/to/model")
for try await token in engine.stream("Explain Apple Silicon unified memory in one sentence.") {
    print(token, terminator: "")
}
```

Use `.mllmBackgroundLifecycle(engine)` on SwiftUI views to automatically pause Metal GPU submissions when an iOS/iPadOS app moves to the background.

### Workspace Layout

| Crate | Responsibilities |
|---|---|
| [`crates/mllm-core`](crates/mllm-core) | Modular Metal 4 runtime (`src/metal/`), parallel build-time `.metallib` compilation (`build.rs`), focused MSL shader modules (`shaders/*.metal`, including Q8/Q4 KV cache and GGUF `Q8_0`/`Q4_K`/`Q6_K`), Apple memory-pressure guards, and CPU reference parity ops |
| [`crates/mllm-model`](crates/mllm-model) | Model engines (`qwen3_5_metal`, `gemma4_metal`, `metal_transformer`) + shared plumbing (`metal_common`), zero-copy `mmap` Safetensors, GGUF v2/v3, and Qwen 4 PLE readers, pure-Rust BPE/SentencePiece tokenizer, streaming tool/reasoning parsers, constrained JSON automaton, speculative decoding, and RAM + SSD `mmap` prefix cache |
| [`crates/mllm-ffi`](crates/mllm-ffi) | Panic-safe, thread-safe C-ABI (`include/mllm.h`) powering the SwiftPM [`MLLMKit`](sdk/swift/MLLMKit) `XCFramework` for macOS, iOS, and iPadOS |
| [`crates/mllm-cli`](crates/mllm-cli) | `pull`, `list`, `rm`, `run`, `serve`, `stdio`, `bench`, and `inspect` commands plus the Axum OpenAI + Anthropic HTTP/SSE server |

For deep dives into kernel design, memory ceilings, and inference concepts, see [docs/ARCHITECTURE_DEEP_DIVE.md](docs/ARCHITECTURE_DEEP_DIVE.md), [SPEC.md](SPEC.md), and [References.md](References.md).

---

## Scope & Current Limitations

`mllm` is intentionally focused on **maximum single-user local speed on Apple Silicon** rather than trying to be a general datacenter server:

- **Apple Silicon / Metal only** for GPU acceleration (CPU backend exists primarily for small tests and parity checks).
- **Single-stream GPU worker** (optimized for low-latency personal coding agents & local apps; no multi-tenant continuous batching yet).

---

## Testing

The workspace includes GPU-vs-CPU numerical parity tests for quantized GEMV/GEMM, Metal 4 prefill, 3-stage WY DeltaNet, QSA sparse attention, MTP verification kernels, BPE tokenization, prefix caching, JSON grammar, and streaming tool parsers:

```bash
cargo test --workspace
```

---

## License

Dual-licensed under either of:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
