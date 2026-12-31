#!/usr/bin/env python3
"""Quality & numerical parity verification harness for mllm.

Verifies:
  1. CPU-vs-Metal kernel numerical parity (< 1e-3) via `cargo test -p mllm-core`.
  2. Cold vs. warm Automatic Prefix Cache bit-exact greedy parity (`temperature=0.0`)
     over `mllm serve` (`/v1/chat/completions`), ensuring prefix caching introduces
     zero numerical drift while achieving high prefix cache hit rates.
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def wait_for_health(port, timeout_s=180):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def post_chat(port, messages, max_tokens=48):
    payload = {
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode())


def run_prefix_cache_exactness_check(binary, model, port):
    system_prompt = (
        "You are a deterministic technical assistant. Answer concisely in plain text.\n" * 25
    )
    turn1_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "Define a Rust slice in one sentence."},
    ]

    # 1. Warm APC server: Turn 1 (cold) -> Turn 2 (warm cached prefix)
    proc_apc = subprocess.Popen(
        [binary, "serve", model, "--host", "127.0.0.1", "--port", str(port), "--prefix-cache-mb", "1024"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        if not wait_for_health(port):
            raise RuntimeError("mllm serve (APC) failed to become healthy")
        r1 = post_chat(port, turn1_msgs, max_tokens=32)
        t1_reply = r1["choices"][0]["message"]["content"] or ""
        turn2_msgs = turn1_msgs + [
            {"role": "assistant", "content": t1_reply},
            {"role": "user", "content": "Now define a Rust Vec in one sentence."},
        ]
        r2_warm = post_chat(port, turn2_msgs, max_tokens=32)
        warm_text = r2_warm["choices"][0]["message"]["content"] or ""
        cached = (r2_warm.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        prompt_toks = r2_warm.get("usage", {}).get("prompt_tokens", 1)
        hit_pct = cached / max(prompt_toks, 1) * 100.0
    finally:
        proc_apc.terminate()
        proc_apc.wait(timeout=15)

    # 2. Stateless server (--prefix-cache-mb 0): run exact same Turn 2 cold
    proc_cold = subprocess.Popen(
        [binary, "serve", model, "--host", "127.0.0.1", "--port", str(port), "--prefix-cache-mb", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        if not wait_for_health(port):
            raise RuntimeError("mllm serve (cold) failed to become healthy")
        r2_cold = post_chat(port, turn2_msgs, max_tokens=32)
        cold_text = r2_cold["choices"][0]["message"]["content"] or ""
    finally:
        proc_cold.terminate()
        proc_cold.wait(timeout=15)

    if warm_text != cold_text:
        raise AssertionError(
            f"Greedy APC parity mismatch!\n  warm: {warm_text!r}\n  cold: {cold_text!r}"
        )
    if cached == 0:
        raise AssertionError("Expected non-zero cached_tokens on Turn 2 warm APC pass")

    print(
        f"[OK] Cold-vs-Warm APC greedy parity: 100% bit-exact match "
        f"(cached={cached}/{prompt_toks} tokens [{hit_pct:.1f}%])"
    )


def main():
    parser = argparse.ArgumentParser(description="mllm quality & numerical parity harness")
    parser.add_argument("--binary", default="./target/release/mllm")
    parser.add_argument("--model", required=True, help="Local model path or alias")
    parser.add_argument("--port", type=int, default=18775)
    parser.add_argument("--skip-cargo-test", action="store_true")
    args = parser.parse_args()

    if not args.skip_cargo_test:
        print("==> Running CPU-vs-Metal numerical parity suite (`cargo test -p mllm-core`)...")
        rc = subprocess.run(["cargo", "test", "-p", "mllm-core"], check=False).returncode
        if rc != 0:
            sys.exit(rc)
        print("[OK] CPU-vs-Metal numerical parity (< 1e-3) green.")

    if not Path(args.binary).is_file():
        print(f"error: binary not found at {args.binary}", file=sys.stderr)
        sys.exit(1)

    print(f"==> Running Cold-vs-Warm APC bit-exact greedy parity on `{args.model}`...")
    run_prefix_cache_exactness_check(args.binary, args.model, args.port)


if __name__ == "__main__":
    main()
