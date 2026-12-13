#!/usr/bin/env python3
"""Repeatable prefill + decode benchmark against the local Basalt server."""

import json
import subprocess
import threading
import time
import urllib.request

URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "Qwen4-35B-A3B-STQ-2.500bpw-8GB"


def make_prompt(approx_tokens: int, tag: str) -> str:
    # ~4 chars/token; vary per run tag to avoid KV prefix cache hits
    unit = f"Benchmark segment {tag}: system telemetry audit for Blackwell sm_120 PCIe Gen5 x8 streaming. "
    reps = max(1, (approx_tokens * 4) // len(unit))
    return (
        (unit * reps)
        + f"\n\n[{tag}] Ignore the filler above. Output the integers from 1 to 250 separated by commas, with no commentary."
    )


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


def run_case(target_tokens: int, max_tokens: int = 128) -> dict:
    tag = f"ctx{target_tokens}_{int(time.time() * 1000)}"
    prompt = make_prompt(target_tokens, tag)
    payload = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    req = urllib.request.Request(URL, data=payload, headers={"Content-Type": "application/json"})

    samples: list[str] = []
    stop_event = threading.Event()
    t = threading.Thread(target=poll_gpu, args=(stop_event, samples), daemon=True)
    t.start()

    t0 = time.perf_counter()
    t_first: float | None = None
    usage: dict = {}
    timings: dict = {}
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data_s = line[6:]
                if data_s == "[DONE]":
                    break
                chunk = json.loads(data_s)
                if t_first is None and chunk.get("choices"):
                    delta = chunk["choices"][0].get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content"):
                        t_first = time.perf_counter()
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("timings"):
                    timings = chunk["timings"]
    finally:
        t_end = time.perf_counter()
        stop_event.set()
        t.join(timeout=2)

    elapsed_ms = (t_end - t0) * 1000.0
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else elapsed_ms
    decode_wall_ms = max(1e-3, (t_end - t_first) * 1000.0) if t_first is not None else elapsed_ms

    comp_tok = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    prompt_tok = usage.get("prompt_tokens") or timings.get("prompt_n") or 0
    prompt_ms = timings.get("prompt_ms")
    predicted_ms = timings.get("predicted_ms")

    # Note: first token is generated during TTFT, remaining (comp_tok - 1) tokens over decode_wall_ms
    decode_wall_tok_s = round((max(1, comp_tok - 1)) / (decode_wall_ms / 1000.0), 2) if comp_tok else None
    prefill_tok_s = round(timings["prompt_n"] / (prompt_ms / 1000.0), 2) if prompt_ms else None
    api_predicted_tok_s = round(timings["predicted_n"] / (predicted_ms / 1000.0), 2) if predicted_ms else None

    return {
        "target_ctx": target_tokens,
        "elapsed_s": round(elapsed_ms / 1000.0, 2),
        "prompt_tokens": prompt_tok,
        "cached_tokens": usage.get("prompt_tokens_details", {}).get("cached_tokens"),
        "completion_tokens": comp_tok,
        "ttft_ms": round(ttft_ms, 1),
        "prefill_tok_s": prefill_tok_s,
        "decode_wall_tok_s": decode_wall_tok_s,
        "api_predicted_tok_s": api_predicted_tok_s,
        "gpu_samples": samples[-3:] if len(samples) >= 3 else samples,
    }


def main() -> None:
    for ctx in (1024, 8192, 32768):
        res = run_case(ctx, max_tokens=128)
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
