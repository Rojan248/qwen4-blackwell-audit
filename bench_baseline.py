#!/usr/bin/env python3
"""Repeatable prefill + decode benchmark against the local Basalt server."""

import json
import subprocess
import sys
import threading
import time
import urllib.request

URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "Qwen4-35B-A3B-STQ-2.500bpw-8GB"


def make_prompt(approx_tokens: int, tag: str) -> str:
    # ~4 chars/token; vary per run tag to avoid KV prefix cache hits
    unit = f"Benchmark segment {tag}: system telemetry audit for Blackwell sm_120 PCIe Gen5 x8 streaming. "
    reps = max(1, (approx_tokens * 4) // len(unit))
    return (unit * reps) + f"\n\n[{tag}] Summarize with exactly one word: READY."


def poll_gpu(stop_event: threading.Event, samples: list[str]) -> None:
    cmd = [
        "nvidia-smi",
        "--query-gpu=pcie.link.gen.current,pcie.link.width.current,clocks.gr,clocks.mem,power.draw,memory.used",
        "--format=csv,noheader",
    ]
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(cmd, text=True).strip()
            samples.append(out)
        except Exception:
            pass
        stop_event.wait(0.5)


def run_case(target_tokens: int, max_tokens: int = 64) -> dict:
    tag = f"ctx{target_tokens}_{int(time.time())}"
    prompt = make_prompt(target_tokens, tag)
    payload = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
    ).encode()
    req = urllib.request.Request(URL, data=payload, headers={"Content-Type": "application/json"})

    samples: list[str] = []
    stop_event = threading.Event()
    t = threading.Thread(target=poll_gpu, args=(stop_event, samples), daemon=True)
    t.start()
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = json.loads(resp.read().decode())
    finally:
        elapsed = time.perf_counter() - t0
        stop_event.set()
        t.join(timeout=2)

    usage = body.get("usage", {})
    timings = body.get("timings", {})
    return {
        "target_ctx": target_tokens,
        "elapsed_s": round(elapsed, 2),
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": usage.get("prompt_tokens_details", {}).get("cached_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_ms": timings.get("prompt_ms"),
        "prompt_tok_s": round(timings["prompt_n"] / (timings["prompt_ms"] / 1000.0), 2)
        if timings.get("prompt_ms")
        else None,
        "predicted_ms": timings.get("predicted_ms"),
        "decode_tok_s": round(timings["predicted_n"] / (timings["predicted_ms"] / 1000.0), 2)
        if timings.get("predicted_ms")
        else None,
        "gpu_samples": samples[-3:] if len(samples) >= 3 else samples,
    }


def main() -> None:
    results = []
    for ctx in (1024, 8192, 32768):
        res = run_case(ctx, max_tokens=64)
        print(json.dumps(res), flush=True)
        results.append(res)


if __name__ == "__main__":
    main()
