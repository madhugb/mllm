# `mllm` Reproducible Benchmark & Quality Harness

Run the full parity + roofline + 4-turn agentic benchmark suite with one command:

```bash
./benchmarks/run.sh qwen4:35b
```

Or target any local checkpoint or alias:

```bash
./benchmarks/run.sh /path/to/qwen3-8b-4bit --prompt-lens 512,2048,4096 --gen-len 128
```

## What It Measures

1. **Numerical & Quality Parity (`benchmarks/quality_parity.py`)**
   - CPU-vs-Metal kernel parity (`< 1e-3` max absolute error across Q4/Q6/Q8 QMV/QMM, Metal 4 prefill, 3-stage WY DeltaNet, QSA sparse attention, and MTP verification).
   - Cold vs. warm Automatic Prefix Cache bit-exact greedy parity (`temperature=0.0`) confirming 0% output drift with APC enabled.
2. **Roofline Throughput (`benchmarks/run_benchmarks.py`)**
   - Synthetic prefill (`tok/s`, `ms`), decode (`tok/s`), and achieved unified memory bandwidth (`GB/s`) via `mllm bench`.
3. **4-Turn Agentic Coding Session (`/v1/chat/completions`)**
   - Cold Turn 1 TTFT + wall time, warm Turns 2–4 average latency, prefix cache hit rate (`%`), and peak resident memory (`GB`), with strict single-engine RAM isolation.
   - Automatically compares against `mlx-lm` (when `mlx_lm.server` is installed) and `llama.cpp` (when `llama-server` is installed and `--gguf <path>` is provided).

## Output Artifacts

Every run writes timestamped JSON and Markdown reports to `benchmarks/results/` (gitignored) tagged with your Apple Silicon chip, GPU core count, and unified memory size.
