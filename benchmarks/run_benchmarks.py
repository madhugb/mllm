#!/usr/bin/env python3
"""Reproducible Apple Silicon benchmark harness for mllm vs mlx-lm vs llama.cpp.

Measures (with strict single-engine RAM isolation):
  1. Synthetic prefill & decode roofline (`mllm bench`) across prompt lengths.
  2. 4-turn agentic coding session over HTTP SSE (`/v1/chat/completions`):
     cold TTFT, warm turn latency, automatic prefix cache hit rate, decode tok/s,
     and peak resident memory (GB).
  3. Optional head-to-head comparison against `mlx-lm` and `llama.cpp` when installed.

Zero external Python dependencies (uses Python 3 stdlib only).
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def run_cmd(cmd, timeout=300):
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return res.returncode, res.stdout, res.stderr


def detect_hardware():
    info = {
        "os": platform.platform(),
        "arch": platform.machine(),
        "chip": "unknown",
        "ram_gb": 0.0,
        "gpu_cores": "unknown",
    }
    if sys.platform == "darwin":
        rc, out, _ = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if rc == 0 and out.strip():
            info["chip"] = out.strip()
        rc, out, _ = run_cmd(["sysctl", "-n", "hw.memsize"])
        if rc == 0 and out.strip().isdigit():
            info["ram_gb"] = round(int(out.strip()) / (1024**3), 1)
        rc, out, _ = run_cmd(["system_profiler", "SPDisplaysDataType"])
        if rc == 0:
            m = re.search(r"Total Number of Cores:\s*(\d+)", out)
            if m:
                info["gpu_cores"] = int(m.group(1))
    return info


def get_rss_gb(pid):
    rc, out, _ = run_cmd(["ps", "-o", "rss=", "-p", str(pid)])
    if rc == 0 and out.strip().isdigit():
        return round(int(out.strip()) / (1024 * 1024), 2)
    return 0.0


def parse_mllm_bench(output):
    data = {}
    for line in output.splitlines():
        if line.startswith("model_type"):
            data["model_type"] = line.split(":", 1)[1].strip()
        elif line.startswith("active_weights"):
            data["active_weights"] = line.split(":", 1)[1].strip()
        elif line.startswith("load_time"):
            m = re.search(r"([\d.]+)\s*ms", line)
            if m:
                data["load_ms"] = float(m.group(1))
        elif line.startswith("prefill"):
            m = re.search(r"(\d+)\s*tok in\s*([\d.]+)\s*ms\s*\(([\d.]+)\s*tok/s\)", line)
            if m:
                data["prompt_tokens"] = int(m.group(1))
                data["prefill_ms"] = float(m.group(2))
                data["prefill_tok_s"] = float(m.group(3))
        elif line.startswith("decode"):
            m = re.search(r"(\d+)\s*tok in\s*([\d.]+)\s*ms\s*\(([\d.]+)\s*tok/s\)", line)
            if m:
                data["gen_tokens"] = int(m.group(1))
                data["decode_ms"] = float(m.group(2))
                data["decode_tok_s"] = float(m.group(3))
        elif line.startswith("effective_bw"):
            m = re.search(r"([\d.]+)\s*GB/s", line)
            if m:
                data["effective_bw_gbps"] = float(m.group(1))
    return data


def run_mllm_roofline(binary, model, prompt_lens, gen_len):
    results = []
    for plen in prompt_lens:
        print(f"  [mllm bench] prompt_len={plen}, gen_len={gen_len}...", flush=True)
        rc, out, err = run_cmd(
            [binary, "bench", model, "--prompt-len", str(plen), "--gen-len", str(gen_len)],
            timeout=600,
        )
        if rc != 0:
            raise RuntimeError(f"mllm bench failed (plen={plen}): {err}")
        parsed = parse_mllm_bench(out)
        parsed["requested_prompt_len"] = plen
        results.append(parsed)
    return results


def stream_chat_turn(port, model_name, messages, max_tokens):
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    text_parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text_parts.append(piece)
            if chunk.get("usage"):
                usage = chunk["usage"]
    total_s = time.perf_counter() - t0
    if ttft is None:
        ttft = total_s
    return {
        "ttft_s": round(ttft, 3),
        "total_s": round(total_s, 3),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "text": "".join(text_parts),
    }


def wait_for_health(port, path="/health", timeout_s=180):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def build_agentic_system_prompt(repeat=40):
    block = (
        "You are an expert Apple Silicon systems engineer working on a Rust + Metal 4 "
        "inference engine. Keep responses concise, accurate, and directly actionable. "
        "Key subsystems: MetalContext, MetalBatch, SafetensorsStore, PrefixCache, "
        "DeltaNet 3-stage WY recurrence, QSA sparse attention, and MTP speculative verification.\n"
    )
    return block * repeat


def run_agentic_session(engine_name, cmd, port, model_name, gen_tokens=48, health_path="/health"):
    print(f"  [{engine_name}] starting server for 4-turn agentic session...", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak_rss_gb = 0.0
    try:
        if not wait_for_health(port, path=health_path):
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"{engine_name} server failed to start:\n{stderr[-1000:]}")
        peak_rss_gb = max(peak_rss_gb, get_rss_gb(proc.pid))

        messages = [{"role": "system", "content": build_agentic_system_prompt()}]
        prompts = [
            "List the 3 biggest bottlenecks in autoregressive LLM decode on Apple Silicon.",
            "How does single-command-buffer batching reduce CPU overhead on Metal?",
            "Why does chunked prefill cap scratch memory on long contexts?",
            "Summarize how automatic prefix caching speeds up multi-turn coding agents.",
        ]
        turns = []
        for idx, user_q in enumerate(prompts, 1):
            messages.append({"role": "user", "content": user_q})
            t = stream_chat_turn(port, model_name, messages, gen_tokens)
            peak_rss_gb = max(peak_rss_gb, get_rss_gb(proc.pid))
            messages.append({"role": "assistant", "content": t["text"]})
            hit_pct = (
                (t["cached_tokens"] / t["prompt_tokens"] * 100.0)
                if t["prompt_tokens"] > 0
                else 0.0
            )
            turns.append(
                {
                    "turn": idx,
                    "ttft_s": t["ttft_s"],
                    "total_s": t["total_s"],
                    "prompt_tokens": t["prompt_tokens"],
                    "cached_tokens": t["cached_tokens"],
                    "cache_hit_pct": round(hit_pct, 1),
                    "completion_tokens": t["completion_tokens"],
                }
            )
            print(
                f"    Turn {idx}: {t['total_s']:.2f}s (TTFT {t['ttft_s']:.2f}s, "
                f"prompt={t['prompt_tokens']}, cached={t['cached_tokens']} [{hit_pct:.1f}%])",
                flush=True,
            )

        warm_turns = turns[1:]
        warm_avg_s = round(sum(t["total_s"] for t in warm_turns) / len(warm_turns), 3)
        warm_hit_avg = round(sum(t["cache_hit_pct"] for t in warm_turns) / len(warm_turns), 1)
        total_4turn_s = round(sum(t["total_s"] for t in turns), 3)
        return {
            "engine": engine_name,
            "turns": turns,
            "total_4turn_s": total_4turn_s,
            "warm_avg_s": warm_avg_s,
            "warm_cache_hit_pct": warm_hit_avg,
            "peak_rss_gb": peak_rss_gb,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_llama_bench_roofline(gguf_path, prompt_lens, gen_len):
    llama_bench = shutil.which("llama-bench")
    if not llama_bench:
        return None
    p_arg = ",".join(str(p) for p in prompt_lens)
    print(f"  [llama-bench] -p {p_arg} -n {gen_len} on {gguf_path}...", flush=True)
    rc, out, err = run_cmd(
        [llama_bench, "-m", gguf_path, "-p", p_arg, "-n", str(gen_len), "-o", "json"],
        timeout=600,
    )
    if rc != 0:
        print(f"  [llama-bench] warning: failed ({err.strip()[:200]})", flush=True)
        return None
    try:
        rows = json.loads(out)
    except Exception:
        return None
    parsed = {"prefill": {}, "decode_tok_s": None}
    for row in rows:
        np = int(row.get("n_prompt", 0))
        ng = int(row.get("n_gen", 0))
        ts = float(row.get("avg_ts", 0.0))
        if np > 0 and ng == 0:
            parsed["prefill"][np] = round(ts, 1)
        elif ng > 0 and np == 0:
            parsed["decode_tok_s"] = round(ts, 1)
    return parsed


def render_markdown(report):
    hw = report["hardware"]
    lines = [
        f"## `mllm` Benchmark Report — {hw['chip']} ({hw['ram_gb']} GB Unified Memory, {hw['gpu_cores']}-core GPU)",
        "",
        f"- **Model:** `{report['model']}`",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        "",
        "### 1. Synthetic Roofline (`mllm bench` across short & long prefill)",
        "",
        "| Prompt Len | `mllm` Prefill (tok/s) | Prefill (ms) | `mllm` Decode (tok/s) | Effective BW (GB/s) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in report["roofline"]:
        lines.append(
            f"| `{r.get('prompt_tokens', r['requested_prompt_len'])}` "
            f"| `{r.get('prefill_tok_s', 0):.1f}` "
            f"| `{r.get('prefill_ms', 0):.1f}` "
            f"| **`{r.get('decode_tok_s', 0):.1f}`** "
            f"| `{r.get('effective_bw_gbps', 0):.1f}` |"
        )

    if report.get("llama_bench"):
        lb = report["llama_bench"]
        lines.extend(
            [
                "",
                "### 1b. Head-to-Head vs `llama.cpp` (`llama-bench` on same GGUF)",
                "",
                "| Metric | `mllm` (tok/s) | `llama-bench` (tok/s) | Delta |",
                "|---|---:|---:|---:|",
            ]
        )
        for r in report["roofline"]:
            plen = r["requested_prompt_len"]
            m_pp = r.get("prefill_tok_s", 0.0)
            l_pp = lb["prefill"].get(plen)
            if l_pp:
                delta = ((m_pp - l_pp) / l_pp) * 100.0
                lines.append(f"| `PP{plen}` | `{m_pp:.1f}` | `{l_pp:.1f}` | `{delta:+.1f}%` |")
        if lb.get("decode_tok_s") and report["roofline"]:
            m_tg = report["roofline"][0].get("decode_tok_s", 0.0)
            l_tg = lb["decode_tok_s"]
            delta = ((m_tg - l_tg) / l_tg) * 100.0
            lines.append(f"| `TG{report['roofline'][0].get('gen_tokens', 128)}` | **`{m_tg:.1f}`** | `{l_tg:.1f}` | **`{delta:+.1f}%`** |")

    if report["agentic"]:
        lines.extend(
            [
                "",
                "### 2. 4-Turn Agentic Coding Session (`/v1/chat/completions`)",
                "",
                "| Engine | Turn 1 Cold (s) | Warm Turn Avg (s) | 4-Turn Total (s) | Warm Cache Hit (%) | Peak RSS (GB) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for a in report["agentic"]:
            lines.append(
                f"| **`{a['engine']}`** "
                f"| `{a['turns'][0]['total_s']:.2f}` "
                f"| `{a['warm_avg_s']:.2f}` "
                f"| **`{a['total_4turn_s']:.2f}`** "
                f"| `{a['warm_cache_hit_pct']:.1f}%` "
                f"| `{a['peak_rss_gb']:.2f}` |"
            )

    if report["skipped_engines"]:
        lines.extend(["", "### Optional Engines Not Installed Locally", ""])
        for eng, hint in report["skipped_engines"].items():
            lines.append(f"- `{eng}` skipped ({hint})")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Reproducible mllm Apple Silicon benchmark suite")
    parser.add_argument("--binary", default="./target/release/mllm", help="Path to mllm binary")
    parser.add_argument("--model", required=True, help="Local model path or mllm alias (e.g. qwen4:35b)")
    parser.add_argument("--gguf", default=None, help="Optional GGUF model path for llama.cpp comparison")
    parser.add_argument("--prompt-lens", default="512,2048,4096,8192", help="Comma-separated prompt lengths for roofline")
    parser.add_argument("--gen-len", type=int, default=128, help="Decode tokens for roofline")
    parser.add_argument("--agentic-gen", type=int, default=48, help="Decode tokens per agentic turn")
    parser.add_argument("--engines", default="mllm,mlx-lm,llama.cpp", help="Comma-separated engines to evaluate")
    parser.add_argument("--port", type=int, default=18770, help="Local port for HTTP benchmarks")
    parser.add_argument("--out-dir", default="benchmarks/results", help="Output directory for JSON/MD reports")
    args = parser.parse_args()

    if not Path(args.binary).is_file():
        print(f"error: mllm binary not found at {args.binary}; run `cargo build --release` first", file=sys.stderr)
        sys.exit(1)

    hw = detect_hardware()
    prompt_lens = [int(x.strip()) for x in args.prompt_lens.split(",") if x.strip()]
    requested_engines = [e.strip() for e in args.engines.split(",") if e.strip()]

    print(f"Hardware: {hw['chip']} ({hw['ram_gb']} GB RAM, {hw['gpu_cores']}-core GPU)")
    roofline = run_mllm_roofline(args.binary, args.model, prompt_lens, args.gen_len)

    gguf_target = args.gguf or (args.model if args.model.lower().endswith(".gguf") else None)
    llama_bench_res = None
    if "llama.cpp" in requested_engines and gguf_target:
        llama_bench_res = run_llama_bench_roofline(gguf_target, prompt_lens, args.gen_len)

    agentic_results = []
    skipped = {}

    if "mllm" in requested_engines:
        agentic_results.append(
            run_agentic_session(
                "mllm",
                [
                    args.binary,
                    "serve",
                    args.model,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(args.port),
                    "--prefix-cache-mb",
                    "2048",
                ],
                args.port,
                args.model,
                gen_tokens=args.agentic_gen,
                health_path="/health",
            )
        )

    if "mlx-lm" in requested_engines:
        mlx_bin = shutil.which("mlx_lm.server")
        if mlx_bin:
            agentic_results.append(
                run_agentic_session(
                    "mlx-lm",
                    [mlx_bin, "--model", args.model, "--host", "127.0.0.1", "--port", str(args.port)],
                    args.port,
                    args.model,
                    gen_tokens=args.agentic_gen,
                    health_path="/v1/models",
                )
            )
        else:
            skipped["mlx-lm"] = "install via `pip install mlx-lm` to enable head-to-head comparison"

    if "llama.cpp" in requested_engines:
        llama_bin = shutil.which("llama-server")
        if llama_bin and args.gguf:
            agentic_results.append(
                run_agentic_session(
                    "llama.cpp",
                    [llama_bin, "-m", args.gguf, "--host", "127.0.0.1", "--port", str(args.port)],
                    args.port,
                    args.gguf,
                    gen_tokens=args.agentic_gen,
                    health_path="/health",
                )
            )
        elif not llama_bin:
            skipped["llama.cpp"] = "install via `brew install llama.cpp` and pass `--gguf <path>`"
        else:
            skipped["llama.cpp"] = "pass `--gguf <path>` to benchmark llama-server"

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "timestamp_utc": ts,
        "hardware": hw,
        "model": args.model,
        "roofline": roofline,
        "llama_bench": llama_bench_res,
        "agentic": agentic_results,
        "skipped_engines": skipped,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", hw["chip"]).strip("_").lower() or "apple_silicon"
    json_path = out_dir / f"{slug}_{ts}.json"
    md_path = out_dir / f"{slug}_{ts}.md"
    md = render_markdown(report)
    json_path.write_text(json.dumps(report, indent=2))
    md_path.write_text(md)

    print("\n" + md)
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")


if __name__ == "__main__":
    main()
