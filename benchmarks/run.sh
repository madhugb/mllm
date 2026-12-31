#!/usr/bin/env bash
set -euo pipefail

# One-command reproducible benchmark & quality parity suite for mllm.
# Usage:
#   ./benchmarks/run.sh qwen4:35b
#   ./benchmarks/run.sh /path/to/model --prompt-lens 512,2048 --gen-len 128

MODEL="${1:-qwen3:8b}"
shift || true

if [[ ! -x "./target/release/mllm" ]]; then
  echo "==> Building release binary..."
  cargo build --release
fi

echo "==> Step 1: Quality & Numerical Parity Gate"
python3 benchmarks/quality_parity.py --model "${MODEL}"

echo "==> Step 2: Roofline & 4-Turn Agentic Benchmarks"
python3 benchmarks/run_benchmarks.py --model "${MODEL}" "$@"
