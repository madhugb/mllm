# `mllm` — Technical Terminology & Reference Guide

A comprehensive glossary of every hardware, architecture, quantization, kernel, inference engine, and serving concept used in [SPEC.md](SPEC.md).

---

## 1. LLM Inference Fundamentals & Performance Metrics

### Autoregressive Decoding
Autoregressive decoding is the step-by-step process by which a Large Language Model generates text one token at a time. At each step, the model consumes the sequence of all previously seen tokens, runs a full forward pass through every Transformer layer to produce a probability distribution over the vocabulary, selects the next token, appends it to the sequence, and repeats the process until an end-of-sequence (`<|eos|>`) token or length limit is reached. Because token $t+1$ strictly depends on token $t$, standard autoregressive generation is inherently sequential and cannot trivially parallelize across future tokens without techniques like speculative decoding.

### Prefill vs. Decode (Compute-Bound vs. Memory-Bandwidth-Bound)
LLM inference splits into two phases with opposite hardware bottlenecks. **Prefill** processes all tokens of the user's input prompt simultaneously in parallel; because a single read of model weights is multiplied against hundreds or thousands of input token vectors (large matrix-matrix multiplications), prefill is **compute-bound** and benefits massively from high TFLOPS matrix units like Apple M5's GPU Neural Accelerators. **Decode** generates one output token per step at small batch sizes (matrix-vector multiplications); the GPU finishes the arithmetic far faster than memory can deliver the weights, making decode overwhelmingly **memory-bandwidth-bound**.

### Memory-Bandwidth Wall
The memory-bandwidth wall refers to the physical hardware ceiling on how many gigabytes per second can be transferred from main memory (HBM on datacenter GPUs, or Unified Memory on Apple Silicon) into the processor's compute cores. During single-user decode, generating a single token requires reading every active weight of the model from memory once; if a 4-bit quantized 8B model occupies ~4.5 GB and a chip has 270 GB/s of memory bandwidth, physics caps naive decoding at roughly $270 / 4.5 \approx 60$ tokens/sec regardless of how fast the math units are. Breaking this wall requires moving fewer bytes per token (quantization, sparse MoE) and emitting more tokens per memory read (speculative decoding, predicted outputs).

### Time-to-First-Token (TTFT)
Time-to-First-Token measures the elapsed wall-clock latency from the moment a request arrives at the inference engine until the very first generated output token is emitted. TTFT is dominated by request queuing, prompt tokenization, and the compute-heavy prefill pass over the input prompt. Keeping TTFT low—ideally under a few tens of milliseconds for cached prompts—is essential for making interactive chat, autocomplete, and multi-step coding agents feel instantaneous.

### Inter-Token Latency (ITL / TPOT)
Inter-Token Latency—also called Time-Per-Output-Token (TPOT)—is the average time elapsed between emitting consecutive output tokens during the decode phase. It is the inverse of streaming generation speed (`tok/s = 1 / ITL`): an ITL of 2 milliseconds corresponds to 500 tokens/sec. While TTFT determines how fast a response *starts*, ITL determines how smoothly and rapidly the answer streams onto the screen or completes for downstream agent tool calls.

### Tokens per Second (tok/s) & Hardware Roofline
Tokens per second (`tok/s`) measures throughput, tracked separately for prompt ingestion (`prefill tok/s`) and output generation (`decode tok/s`). The **hardware roofline** is an analytical performance ceiling calculated directly from a device's peak compute throughput (TFLOPS) and peak memory bandwidth (GB/s). In `mllm`, benchmarking decode speed against the theoretical bandwidth ceiling ($\text{Bandwidth} / (\text{Active Weights} + \text{KV Read})$) reveals whether a kernel is genuinely saturating the Apple Silicon hardware or wasting time on memory stalls and driver overhead.

### KV Cache (Key-Value Cache)
In Transformer self-attention, each new token must attend to the Key ($K$) and Value ($V$) projection vectors of every preceding token in the conversation. Recomputing $K$ and $V$ for the entire history at every decode step would require quadratic $O(T^2)$ work per token. A KV cache stores the previously computed $K$ and $V$ tensors for every layer in memory so each decode step only projects the single newest token, appends its $K$ and $V$ to the cache, and attends over the stored history in linear $O(T)$ time.

### Context Window (Sequence Length)
The context window is the maximum total number of tokens (prompt tokens plus generated tokens) that a model can attend to simultaneously during a single forward pass—commonly 8K, 32K, or 128K tokens in modern open-weight models. Supporting very long context windows locally requires careful KV cache memory management (such as Paged KV caches and 8-bit KV quantization) and split-KV attention kernels so latency does not degrade sharply as the conversation grows.

### Logits & Sampling (Temperature, Top-K, Top-P, Repetition Penalty, Greedy)
At the end of a forward pass, the model's final linear layer outputs a vector of raw, unnormalized scores called **logits**—one scalar per token in the vocabulary (e.g., 128,256 values in Llama 3). **Sampling** converts these logits into a chosen next token: **Greedy decoding** simply picks the single highest-scoring token (`argmax`); **Temperature** divides logits by $T$ before softmax to make outputs sharper ($T < 1$) or more creative ($T > 1$); **Top-K** keeps only the $K$ highest-probability tokens; **Top-P (Nucleus)** keeps the smallest subset of top tokens whose cumulative probability reaches $P$; and **Repetition Penalty** down-weights tokens that have already appeared in the context to prevent loops.

---

## 2. Transformer Architecture & Model Components

### Decoder-Only Transformer
A Decoder-Only Transformer is the standard neural network architecture behind modern generative LLMs such as Llama, Qwen, Mistral, and DeepSeek. It consists of a token embedding table, a stack of $L$ identical Transformer blocks—each containing a **causally masked** self-attention sub-block (so token $t$ can only attend to tokens $\le t$) and a feed-forward MLP sub-block—followed by a final normalization layer and an output language-modeling head that projects hidden states back to vocabulary logits.

### Tokenization (BPE & Unigram / SentencePiece)
Tokenization converts raw UTF-8 text strings into sequences of integer token IDs that the neural network can process, and decodes output IDs back into readable text. **Byte-Pair Encoding (BPE)** iteratively merges the most frequently adjacent byte or character pairs into subword tokens (used by GPT, Llama 3, and Qwen), guaranteeing lossless handling of any Unicode text without unknown-token failures. **Unigram / SentencePiece** starts from a large candidate subword vocabulary and prunes tokens probabilistically to maximize corpus likelihood (used by older Llama/Mistral variants).

### Chat Template (ChatML, Llama-3, Mistral, DeepSeek)
Instruction-tuned models expect multi-turn conversations, system prompts, and tool-calling definitions to be wrapped in exact special delimiter tokens (such as `<|im_start|>user`, `<|eot_id|>`, or `[INST]`). A chat template is the formatting specification that transforms structured OpenAI-style message arrays (`system`, `user`, `assistant`, `tool`) into the exact raw prompt string the model was fine-tuned to understand, ensuring high answer quality and reliable stop-token detection.

### RMSNorm (Root Mean Square Layer Normalization)
RMSNorm is a streamlined normalization layer used throughout modern Transformers (Llama, Qwen, Mistral) in place of classic LayerNorm. Instead of subtracting the mean and dividing by the standard deviation, RMSNorm rescales an activation vector solely by its root-mean-square magnitude ($\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}$) and multiplies by a learned scale vector $\gamma$. Dropping the mean-centering and bias terms preserves training and inference stability while reducing memory passes and arithmetic overhead on GPU kernels.

### Residual Connection & Pre-Norm Architecture
A residual (skip) connection adds the input of a sub-layer directly to its output ($h' = h + f(h)$), creating an uninterrupted highway for information and gradients across dozens of Transformer layers. In a **Pre-Norm** architecture, RMSNorm is applied *before* the attention and MLP sub-blocks ($h' = h + \text{Attn}(\text{RMSNorm}(h))$) rather than after, which stabilizes deep networks and allows `mllm` to fuse the previous residual addition and the next RMSNorm into a single memory pass.

### RoPE (Rotary Position Embedding & NTK / YaRN Scaling)
Transformers have no built-in notion of token order, so positional information must be injected into attention. **RoPE** encodes each token's position $m$ by rotating pairs of dimensions in its Query ($Q$) and Key ($K$) vectors by position-dependent angles $m \theta_i$; mathematically, this ensures the dot product $Q_m \cdot K_n$ depends cleanly on the *relative distance* $m - n$ between tokens. **NTK** and **YaRN** are frequency-scaling extensions that smoothly stretch RoPE's rotation wavelengths so a model can extrapolate reliably to much longer context lengths (e.g., 128K tokens).

### Grouped-Query Attention (GQA) & Sliding-Window Attention
In traditional Multi-Head Attention (MHA), every query head has its own dedicated Key and Value head, making the KV cache huge during long-context decode. **Grouped-Query Attention (GQA)** shares a smaller number of KV heads across groups of query heads (for example, 32 query heads sharing 8 KV heads), slashing KV cache memory footprint and attention bandwidth by 4x–8x with virtually no quality loss. **Sliding-Window Attention** (used in some Mistral models) further bounds attention memory and compute by restricting each token to attend only to the most recent $W$ tokens (e.g., 4,096) in each layer.

### QK-Norm
QK-Norm (used in architectures like Qwen 3) applies RMSNorm independently to the Query ($Q$) and Key ($K$) projection vectors per head right before applying RoPE and computing attention dot products. Normalizing $Q$ and $K$ prevents attention logits from growing explosively in deep models or long contexts, keeping numerical precision healthy even under aggressive FP16 and 4-bit quantization.

### SwiGLU & SiLU
SwiGLU (Swish-Gated Linear Unit) is the modern feed-forward MLP block used in Llama, Qwen, Mistral, and DeepSeek. Rather than a single linear projection followed by ReLU/GELU, SwiGLU projects the input through two parallel linear layers (`W_gate` and `W_up`), applies the smooth **SiLU** (Sigmoid Linear Unit, $x \cdot \sigma(x)$) activation to the gate branch, multiplies the two branches element-wise, and projects back down via `W_down`. It delivers significantly better model quality per parameter than older MLPs and can be accelerated by fusing the gate/up projections and activation into one kernel.

### Mixture-of-Experts (MoE) & Top-K Sparse Routing
A Mixture-of-Experts layer replaces a single giant dense MLP with many smaller specialist "expert" MLPs (for example, 64 or 128 experts) paired with a lightweight learned **router**. For every token, the router computes probabilities over all experts and activates only the **Top-K** highest-scoring experts (e.g., 8 out of 128, plus optional always-on shared experts). Because a 30B-total-parameter MoE model like `Qwen3-30B-A3B` only has ~3B **active parameters** per token, a local Apple Silicon GPU only needs to stream ~1.6 GB of 4-bit weights per decode step instead of 15 GB—giving large-model intelligence at tiny-model speeds!

### Multi-Head Latent Attention (MLA)
Multi-Head Latent Attention (pioneered by DeepSeek-V2/V3) dramatically compresses the KV cache by projecting keys and values down into a single tiny low-rank latent vector before caching, rather than storing full multi-head $K$ and $V$ tensors. During attention, the compressed latent is mathematically absorbed into the query and output projection weights (or up-projected on the fly), reducing KV cache memory by over 90% and enabling massive context windows and concurrency on local memory.

---

## 3. Apple Silicon & Metal GPU Architecture

### Unified Memory Architecture (UMA) & Zero-Copy (`mmap` / `StorageModeShared`)
Unlike discrete PC GPUs that require copying model weights across a slow PCIe bus from CPU RAM into limited dedicated VRAM, Apple Silicon places CPU cores, GPU cores, and Neural Engines on a single shared high-bandwidth memory pool. By memory-mapping (`mmap`) model files from disk and wrapping those virtual pages directly into Metal buffers with `MTLResourceStorageModeShared` (`newBufferWithBytesNoCopy`), `mllm` lets the GPU read model weights directly without duplicating memory or performing CPU-to-GPU copies—enabling sub-200ms startup and allowing 64 GB Macs to run 30B–70B+ models locally.

### Metal & Metal Shading Language (MSL / `.metallib`)
Metal is Apple's low-level, low-overhead GPU compute and graphics framework for macOS and iOS. Compute kernels for `mllm` are written in **Metal Shading Language (MSL)**—a C++-based shader language in `.metal` files—and compiled ahead of time via Apple's `xcrun metal` toolchain into a binary `.metallib` archive embedded directly into the Rust executable. Precompiling `.metallib` eliminates runtime JIT shader compilation stutters and gives `mllm` full control over registers, SIMD instructions, and memory layouts.

### Metal 4 & Metal Performance Primitives (`mpp::tensor_ops`)
Metal 4 is Apple's next-generation GPU API and shader specification introducing first-class `tensor` resource types and **Metal Performance Primitives (`mpp::tensor_ops`)** directly inside MSL shaders. Rather than manually emulating matrix blocks out of scalar math or calling opaque black-box libraries, Metal 4 lets custom shaders invoke hardware-accelerated tensor matrix operations and fused epilogues inline—unlocking the full compute throughput of Apple's newest silicon inside hand-crafted inference kernels.

### M5 GPU Neural Accelerators & Cooperative Tensors
Starting with the Apple M5 generation, Apple embedded dedicated **GPU Neural Accelerators** (hardware matrix engines analogous to NVIDIA Tensor Cores) directly inside every GPU core, delivering up to 4x–6x higher matrix-multiplication throughput than prior M-series chips. **Cooperative tensors** in Metal 4 allow all threads across a simdgroup or threadgroup to collaboratively hold intermediate matrix tiles directly in fast on-chip registers rather than spilling to memory—supercharging both long-prompt prefill and parallel multi-token verification during speculative decoding.

### `simdgroup` Matrix Operations (`simdgroup_half8x8`, `simd_sum`)
On Apple Silicon GPUs, threads execute in lockstep groups of 32 threads called a **simdgroup** (Apple's equivalent of an NVIDIA warp). Hardware intrinsics like `simd_sum` reduce values across all 32 lanes in a single cycle without touching shared memory, while `simdgroup_half8x8` and `simdgroup_float8x8` provide dedicated 8×8 hardware matrix multiply-accumulate instructions across the simdgroup—forming the high-speed compute backbone for `mllm`'s Tier 2 (M1–M4) Metal 3 GEMM kernels.

### Threadgroup & Shared Threadgroup Memory
A **threadgroup** is a cooperative block of GPU threads (composed of multiple simdgroups) dispatched together onto a single GPU compute core. All threads in a threadgroup share a tiny, ultra-fast on-chip scratchpad called **threadgroup memory** (analogous to CUDA shared memory, offering multi-TB/s bandwidth and single-digit-cycle latency). Tiled GEMM and FlashAttention kernels load chunks of activations, weights, or KV blocks into threadgroup memory once and reuse them dozens of times across threads to minimize slow main-memory traffic.

### Command Buffer (`MTLCommandBuffer`), Batching & Double Buffering
A Metal Command Buffer records a sequence of GPU kernel dispatches to be submitted to the GPU hardware queue. Submitting and waiting on a command buffer after every single layer or operator incurs tens of microseconds of CPU-GPU synchronization overhead that ruins high-speed decoding. `mllm` encodes an entire multi-layer forward pass into a **single batched `MTLCommandBuffer`**, and uses **double buffering** to overlap CPU work for token $t$ (detokenizing, writing SSE bytes) with GPU execution for token $t+1$.

### Hazard Tracking (`MTLResourceHazardTrackingModeUntracked`) & Memory Barriers
By default, Metal's driver automatically tracks read/write dependencies on every buffer to insert synchronization barriers safely, which adds measurable CPU encoding overhead across hundreds of dispatches per token. Marking pre-allocated arena and weight buffers as `MTLResourceHazardTrackingModeUntracked` disables this automatic driver bookkeeping; instead, `mllm` inserts explicit lightweight `memoryBarrierWithScope` calls only where one kernel genuinely consumes another kernel's output, shaving precious microseconds off every decode step.

### Working Set Size (`recommendedMaxWorkingSetSize`) & Swap Thrashing
Although macOS exposes unified memory seamlessly, the OS reserves part of RAM for the kernel and apps and reports the safe wired GPU memory ceiling via `device.recommendedMaxWorkingSetSize()`. If an inference engine allocates weights plus KV cache exceeding this ceiling, macOS begins compressing pages and paging memory out to SSD (**swap thrashing**), which instantly collapses token generation speed from hundreds of tokens/sec down to <1 tok/s. `mllm` actively budgets weights and KV cache blocks within this limit to guarantee predictable blazing speed.

### Coalesced Memory Loads (`uint4`, `half4`) & Fused Multiply-Add (`fma`)
GPU memory controllers fetch unified memory in wide cache-line transactions (e.g., 128 bytes). **Coalesced loads** ensure adjacent threads in a simdgroup read contiguous, 128-bit-aligned vector types (`uint4`, `half4`) so every byte fetched from RAM is used without wasted bandwidth. Pairing coalesced loads with single-cycle hardware **Fused Multiply-Add (`fma(a, b, c)`)** instructions lets `mllm` unpack and dequantize 4-bit weights right inside registers while accumulating dot products at peak hardware efficiency.

---

## 4. Quantization & Model File Formats

### Floating-Point Formats (`F32`, `F16`, `BF16`)
Neural networks are trained and evaluated using floating-point formats that trade numerical range and precision against memory size. **`F32`** (IEEE 754 32-bit float) offers high precision and is used for critical accumulations, RMSNorm reductions, and CPU reference testing. **`F16`** (16-bit half precision) halves memory usage and doubles Apple GPU throughput, while **`BF16`** (Brain Float 16) keeps the same wide dynamic exponent range as `F32` (preventing overflow) with reduced mantissa precision, making it the preferred native weight format for modern models like Llama 3 and Qwen 3.

### Weight Quantization & On-the-Fly Dequantization
Weight quantization compresses 16-bit floating-point model weights down to 8, 4, 3, or 2 bits per parameter by grouping weights into small blocks (e.g., 32–256 values) and storing low-bit integers alongside lightweight per-block scale/zero-point factors. Because decoding is memory-bandwidth bound, **on-the-fly dequantization** keeps weights compressed in Unified Memory, streams them over the bus at 4x–8x smaller size, unpacks them back to `half`/`float` directly inside GPU registers, and multiplies them immediately—yielding massive speedups and allowing much larger models to fit in RAM.

### MLX Affine Quantization (`MLX_Q4`, `MLX_Q8`, `MLX_Q3`, `MLX_Q2`)
MLX affine quantization—popularized across thousands of ready-to-run `mlx-community` models on HuggingFace—packs $b$-bit unsigned integers tightly into aligned `uint32` words alongside per-group `f16`/`bf16` `scales` and `biases` tensors (typically group size 32, 64, or 128), reconstructing each weight via the simple affine formula $w = q \cdot \text{scale} + \text{bias}$. Because unpacking requires minimal bit-shifts and dequantization is a single hardware `fma` with perfectly aligned memory strides, MLX affine quantization is one of the fastest possible formats to execute on Apple Silicon Metal GPUs.

### GGUF & Block / K-Quantization (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`)
**GGUF** (GPT-Generated Unified Format) is a widely adopted, single-file binary format bundling model hyperparameters, embedded tokenizer tables, chat templates, and page-aligned quantized weight tensors for zero-copy `mmap` loading. Its quantization schemes span simple fixed blocks—**`Q8_0`** (32 weights + 1 `f16` scale, ~8.5 bits/weight) and **`Q4_0`** (32 weights + 1 `f16` scale, ~4.5 bits/weight)—as well as sophisticated **K-quants** like **`Q4_K`** and **`Q6_K`**, which pack 256-weight super-blocks with quantized sub-block scales and minimums to preserve higher accuracy at ~4.5–6.5 bits/weight.

### Safetensors
Safetensors is HuggingFace's safe, zero-copy tensor serialization format consisting of a compact JSON header (listing tensor names, data types, shapes, and byte offsets) followed directly by raw contiguous tensor buffers. Unlike Python's `pickle` files, Safetensors cannot execute arbitrary code on load, supports multi-file sharding (`model.safetensors.index.json`), and can be memory-mapped directly into Apple Silicon unified memory for instant startup.

### KV Cache Quantization (`Q8_0` KV Cache)
At long context lengths (32K–128K tokens) or high concurrent batch sizes, the KV cache itself grows to tens of gigabytes and becomes a significant memory-bandwidth consumer during attention decoding. **KV cache quantization** compresses stored Key and Value vectors on the fly from 16-bit `F16` down to 8-bit `Q8_0` (with negligible accuracy impact), doubling the maximum context length and concurrent requests that fit inside a Mac's unified memory while cutting attention memory reads in half.

---

## 5. High-Performance Kernels & Attention Algorithms

### GEMV vs. GEMM (`QMV` / `QMM`)
Linear projections in a Transformer take the form $Y = X W^T$, but require completely different GPU algorithms depending on the number of tokens $M$ being processed at once. When $M = 1\text{–}4$ (single-request decode), the operation is a **GEMV** (General Matrix-Vector multiply, or **`QMV`** when weights are quantized), which is purely memory-bandwidth bound and must maximize coalesced streaming reads and `simd_sum` reductions. When $M \ge 8$ (prompt prefill, batched decode, or speculative verification), the operation becomes a **GEMM** (General Matrix-Matrix multiply, or **`QMM`**), which becomes compute-bound and switches to tiled `threadgroup` execution on M5 GPU Neural Accelerators or `simdgroup` matrix units.

### Kernel Fusion (`fused_rms_norm_residual`, `fused_rope_kv_write`, `fused_swiglu`)
Every separate GPU kernel launch must read its inputs from Unified Memory and write its outputs back out to Unified Memory. **Kernel fusion** merges adjacent memory-bound element-wise operations into a single Metal shader so intermediate values stay inside ultra-fast GPU registers and never touch main memory. For instance, `fused_rms_norm_residual` performs residual addition and RMSNorm in one pass, `fused_rope_kv_write` rotates `Q`/`K` and scatters `K`/`V` directly into paged cache blocks, and `fused_swiglu` computes `silu(gate) * up` without materializing intermediate buffers.

### FlashAttention-2
Standard scaled dot-product attention explicitly materializes the full $T \times T$ attention score matrix in memory, which explodes quadratically with prompt length (a 32K prompt would require gigabytes per layer!) and wastes massive bandwidth. **FlashAttention-2** tiles `Q`, `K`, and `V` into small blocks that fit inside on-chip threadgroup memory and uses an online numerically stable softmax algorithm to compute exact attention outputs in a single pass—reducing memory usage from $O(T^2)$ to $O(T)$ and delivering huge prefill speedups.

### FlashDecoding (Split-KV Attention)
While FlashAttention-2 excels during prefill (many query tokens), single-token decode has only $T_q = 1$ query token per head—leaving most of the GPU's compute cores completely idle when attending over a long 32K–128K KV cache. **FlashDecoding** fixes this by splitting the KV sequence dimension into many parallel chunks across all GPU cores, computing partial attention outputs and log-sum-exp statistics concurrently for each split, and merging them in a tiny final reduction kernel to saturate GPU bandwidth even at batch size 1.

### PagedAttention & Paged KV Cache (`BLOCK_SIZE`)
Allocating a single contiguous KV buffer sized to `max_seq_len` for every incoming request wastes 60%–80% of memory on empty reserved space and causes severe fragmentation. Inspired by OS virtual memory paging, **PagedAttention** divides the KV cache into small fixed-size physical blocks (e.g., `BLOCK_SIZE = 16` tokens) mapped through a lightweight per-request block table. Blocks are allocated dynamically as tokens are generated, freed immediately when a request finishes, and even shared read-only across requests via copy-on-write for prefix caching.

### On-GPU Sampling (`gpu_sample`) & Static Activation Arena
At the end of each decode step, the LM head produces a logits vector of up to ~150,000 floats (~600 KB). Copying all those logits to the CPU and sorting them on the CPU adds unnecessary latency and memory traffic at every single token. **`gpu_sample`** executes temperature scaling, repetition penalty, Top-K/Top-P filtering, and multinomial sampling directly on the Metal GPU so only a single 4-byte `u32` token ID crosses back to the CPU. Combined with a **Static Activation Arena** that pre-allocates all intermediate scratchpad buffers once at startup, `mllm`'s decode loop performs **zero heap allocations and zero Metal buffer allocations per token**.

---

## 6. Cerebras-Style Latency Killers & Serving Engine Architecture

### Wafer-Scale Engine (WSE) & On-Chip SRAM
Cerebras's **Wafer-Scale Engine (WSE)** is a single monolithic processor fabricated from an entire silicon wafer containing hundreds of thousands of cores and tens of gigabytes of ultra-fast **on-chip SRAM** directly adjacent to compute, delivering petabytes per second of memory bandwidth and eliminating traditional off-chip HBM bottlenecks. While local Macs cannot swap out their physical silicon for a wafer-scale chip, `mllm` studies and adopts every software-level principle that amplifies Cerebras's speed—compressed weights, speculative parallel verification, predicted outputs, prefix reuse, and disaggregated scheduling—to squeeze maximum performance out of Apple Silicon.

### Speculative Decoding (Draft Model, Adaptive $K$, Lossless Rejection Sampling)
Speculative decoding exploits the asymmetry between memory-bound decode and compute-rich parallel verification. A tiny, blazing-fast **draft model** (or statistical drafter) quickly guesses the next $K$ tokens (with **adaptive $K$** growing when acceptance is high and shrinking when the text is unpredictable). The large **target model** then scores all $K+1$ positions simultaneously in a single parallel forward pass—which on Apple M5 GPU Neural Accelerators takes nearly the same wall-clock time as scoring 1 token! Using mathematically exact **lossless rejection sampling**, matching draft tokens are accepted in bulk and the first mismatch is resampled from the adjusted residual distribution, guaranteeing outputs are drawn from the *exact* target model probability distribution at **2x–3.5x** higher tokens/sec.

### N-Gram / Prompt-Lookup Speculative Decoding
N-Gram (Prompt-Lookup) Speculative Decoding achieves speculative speedups **without loading any draft model into RAM**. Before each decode step, it searches the user's prompt and recent generation history for occurrences of the most recent 2–5 token suffix; when a match is found, it immediately proposes the subsequent tokens as speculative candidates for parallel verification by the target model. In coding edits, RAG document quoting, summarization, and iterative agent workflows where text frequently repeats phrasing from context, this delivers **2x–4x** speedups essentially for free.

### Predicted Outputs (`prediction` API Parameter)
Popularized by Cerebras and OpenAI for low-latency coding and document editing, **Predicted Outputs** lets the client pass an expected output scaffold directly inside the `/v1/chat/completions` request (for example, the original 300-line source file before asking the LLM to refactor one function). `mllm` feeds large chunks of the predicted tokens ($K = 16\text{–}64$ tokens at a time) straight into the target model's parallel verification kernel, streaming unchanged code at **3x–6x** normal decode speed and automatically dropping down to standard or speculative generation only on the few lines that actually change.

### EAGLE & Medusa Speculative Heads
EAGLE and Medusa are lightweight learned prediction heads attached directly to a target model's final hidden states that predict multiple future tokens ($t+1, t+2, \dots, t+k$) in a tiny fraction of a millisecond without maintaining a separate full draft model or dual tokenizer. EAGLE (Extrapolation Algorithm for Greater Language-model Efficiency) conditions its lightweight draft head on both hidden features and sampled tokens, often achieving higher acceptance rates and lower memory overhead than standalone draft models.

### Radix Prefix Caching (Automatic Prompt Caching & Persistent Disk Cache)
In real-world chat apps and coding agents, consecutive requests almost always share long identical prefixes—such as a 4,000-token system prompt, tool definitions, repository context, or prior conversation turns. **Radix Prefix Caching** indexes all computed Paged KV cache blocks in a compressed prefix tree (radix trie) keyed by token IDs with Least-Recently-Used (LRU) eviction. When a new request matches an existing prefix in the tree, `mllm` reuses those KV blocks immediately and only prefills the tiny new suffix, cutting TTFT to milliseconds. An optional **Persistent Disk Prefix Cache** serializes warm KV prefixes to SSD so even restarting the CLI retains instant TTFT on huge static codebases.

### Continuous Batching (Iteration-Level Scheduling)
Traditional static batching waits for the longest response in a batch to finish before starting new queued requests, leaving GPU cores sitting idle on finished slots. **Continuous Batching** schedules requests at every single decode iteration: the instant one request hits `<|eos|>`, its KV blocks are freed and a waiting request is spliced into the active batch on the very next step, maximizing both throughput and responsiveness under concurrent local agent or server traffic.

### Chunked Prefill
When a user or background agent submits a massive 16,000-token prompt while another request is mid-stream, running the entire 16K prefill at once would freeze the streaming user's tokens for hundreds of milliseconds. **Chunked Prefill** slices long prompts into fixed-size chunks (e.g., 512 tokens) and interleaves each chunk smoothly alongside active decode tokens in the same forward pass, preserving rock-solid low Inter-Token Latency for every live stream.

### Disaggregated Prefill / Decode & Layer-Pipelined KV Transfer
Because prefill (compute-bound, high-batch) and decode (bandwidth-bound, latency-sensitive) want completely opposite scheduling policies and hardware profiles, Cerebras pioneered **Disaggregated Inference**: dedicating specialized **Prefill workers** solely to prompt ingestion and **Decode workers** solely to streaming token generation. In `mllm`, this architecture works both in-process and across multiple Macs; with **Layer-Pipelined KV Transfer**, as soon as a prefill worker finishes computing KV blocks for layer $l$, it begins streaming them over the network to the decode worker *while* simultaneously computing layer $l+1$, hiding network latency behind compute.

### Thunderbolt 5 & RDMA (Remote Direct Memory Access)
Thunderbolt 5 provides up to 80–120 Gbps of ultra-low-latency peer-to-peer interconnect directly between modern Apple Silicon Macs, and macOS supports **RDMA (Remote Direct Memory Access)** over Thunderbolt so one Mac can transfer memory buffers (like KV cache pages or tensor slices) directly into another Mac's unified memory without CPU copying or heavy TCP/IP stack overhead—turning a desk of 2–4 Macs into a cohesive, silent, high-speed local inference cluster.

### Constrained / Structured Decoding (JSON Schema, Regex & DFA Token Bitmasks)
Agentic workflows and APIs frequently require an LLM to output strictly valid JSON conforming to a schema (such as tool-call arguments) without syntax errors or markdown chatter. **Constrained Decoding** compiles a JSON Schema or regular expression into a **Deterministic Finite Automaton (DFA)** whose states map to precomputed bitmasks of valid vocabulary tokens. At each sampling step, invalid tokens are masked to $-\infty$ in microseconds inside the GPU sampler, guaranteeing 100% schema-compliant outputs—and even skipping unnecessary model steps when only a single literal token (like `"{\"name\": \"`) is valid.

---

## 7. Serving, API & Verification Terminology

### Server-Sent Events (SSE) & Streaming UTF-8 Decoding
**Server-Sent Events (SSE)** is a lightweight HTTP streaming protocol (`text/event-stream`) used by OpenAI and Cerebras APIs to push generated tokens from the server to the client one chunk at a time as `data: {...}\n\n` frames. Because byte-level BPE tokenizers sometimes split multi-byte Unicode characters (like emojis or CJK scripts) across two consecutive token IDs, a **Streaming UTF-8 Decoder** buffers incomplete trailing byte sequences until the completing token arrives so clients never see broken replacement characters (``).

### OpenAI-Compatible API & Cerebras `time_info` Telemetry
Exposing standard OpenAI endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) makes `mllm` an instant drop-in local replacement for virtually every modern AI SDK, IDE coding assistant, and agent framework simply by pointing `base_url` to `http://localhost:8000/v1`. Extending each response with Cerebras's **`time_info`** JSON block (`queue_time`, `prompt_time`, `completion_time`, `total_time`, `tokens_per_second`, plus `effective_bandwidth_gbps` and `speculative_acceptance_rate`) gives developers transparent, real-time visibility into engine speed on every single call.

### Prometheus Metrics (`/metrics`)
Prometheus is the industry-standard open-source monitoring and time-series format. Exposing a `/metrics` endpoint allows local dashboards (such as Grafana or `mllm`'s future speedometer UI) to continuously scrape live latency histograms (`mllm_ttft_seconds`, `mllm_itl_seconds`), throughput gauges (`tok/s`), KV cache utilization, prefix cache hit ratios, and speculative acceptance rates without perturbing serving latency.

### Kernel Parity Testing & Reference Cosine Similarity
Writing hand-tuned Metal GPU shaders and quantized math introduces subtle risks of off-by-one indexing, precision drift, or race conditions. **Kernel Parity Testing** executes every Metal 3 and Metal 4 kernel side-by-side against `mllm`'s simple, exact `Device::Cpu` reference implementation on randomized tensors and asserts that maximum element-wise error stays strictly within tight tolerances (`< 1e-3` for F16/Q4, `< 1e-5` for F32). End-to-end model outputs are further checked via **Cosine Similarity** (`> 0.9999`) against reference logits to verify zero silent accuracy regressions.

### RSS (Resident Set Size) & Memory Leak Verification
**Resident Set Size (RSS)** measures the exact amount of physical RAM currently held in memory by a running process (excluding swapped-out pages). Because a local inference server may run continuously for days generating millions of tokens, `mllm`'s verification suite tracks RSS and Metal allocated-buffer counts over 10,000+ continuous decode steps to mathematically guarantee flat memory usage and zero KV-block or command-buffer leaks.
