#!/usr/bin/env python3
"""Live Cluster Verification Script (Gate 3) for 1M Context + O_DIRECT NVMe KV-Tier."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
import urllib.request
from typing import Any

VOCAB = [
    "matrix", "tensor", "spark", "kernel", "latent", "vector", "page", "slab",
    "offset", "stream", "stride", "buffer", "cache", "radix", "router", "expert",
    "engram", "index", "fabric", "packet", "queue", "sector", "block", "align",
    "window", "token", "decode", "prefill", "memory", "rank", "node", "clock",
]


def build_session_prompt(session_id: int, approx_tokens: int) -> tuple[str, str]:
    rng = random.Random(20261219 + session_id * 9973)
    code = f"ANCHOR-{session_id:03d}-{rng.randint(100000, 999999)}"
    header = f"[SESSION_ID={session_id:03d} NONCE={rng.getrandbits(64):016x}]\n"
    words_needed = int(approx_tokens * 0.77)
    chunks = [header]
    line = []
    for i in range(words_needed):
        w = VOCAB[(rng.randint(0, 100000) + i) % len(VOCAB)]
        line.append(f"{w}{rng.randint(10, 999)}" if i % 13 == 0 else w)
        if len(line) >= 32:
            chunks.append(" ".join(line) + ".\n")
            line.clear()
    if line:
        chunks.append(" ".join(line) + ".\n")
    chunks.append(
        f"\nSecret passkey for session {session_id} is {code}. "
        f"Reply with ONLY the exact passkey string and nothing else."
    )
    return "".join(chunks), code


def http_get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 64,
    temperature: float = 0.0,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    parts: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0

    with urllib.request.urlopen(req, timeout=1200) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                evt = json.loads(body)
            except json.JSONDecodeError:
                continue
            usage = evt.get("usage")
            if usage:
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                completion_tokens = usage.get("completion_tokens", completion_tokens)
                details = usage.get("prompt_tokens_details") or {}
                cached_tokens = details.get("cached_tokens", cached_tokens)
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    parts.append(txt)

    t1 = time.perf_counter()
    if t_first is None:
        t_first = t1
    reply = "".join(parts)
    return {
        "ttft_s": t_first - t0,
        "wall_s": t1 - t0,
        "decode_s": max(1e-6, t1 - t_first),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "reply": reply.strip(),
        "sha256": hashlib.sha256(reply.encode("utf-8")).hexdigest()[:16],
    }


def read_meminfo() -> dict[str, float]:
    out = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            for key in ("MemAvailable:", "Cached:", "Dirty:"):
                if line.startswith(key):
                    out[key[:-1]] = int(line.split()[1]) / 1024.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--context-tokens", type=int, default=32768)
    parser.add_argument("--evict-sessions", type=int, default=0)
    args = parser.parse_args()

    models_info = http_get_json(f"{args.base_url}/models")
    m0 = models_info["data"][0]
    print(f"[1] /v1/models verified: id={m0['id']} max_model_len={m0.get('max_model_len')}")

    # Basic arithmetic smoke check
    r_math = stream_chat(
        args.base_url,
        args.model,
        [{"role": "user", "content": "Return only the sum of 234 and 567 as a number."}],
        max_tokens=32,
    )
    print(
        f"[2] Smoke test: reply={r_math['reply']!r} ttft={r_math['ttft_s']*1000:.1f}ms "
        f"tok={r_math['completion_tokens']}"
    )
    assert "801" in r_math["reply"], f"Unexpected math answer: {r_math['reply']}"

    mem_before = read_meminfo()
    print(
        f"[3] Host memory before long-context test: MemAvailable={mem_before['MemAvailable']:.1f} MiB, "
        f"Cached={mem_before['Cached']:.1f} MiB"
    )

    prompt_a, code_a = build_session_prompt(1, args.context_tokens)
    r_cold = stream_chat(
        args.base_url,
        args.model,
        [{"role": "user", "content": prompt_a}],
        max_tokens=32,
    )
    print(
        f"[4] Session A Cold Prefill: prompt_tok={r_cold['prompt_tokens']} "
        f"cached={r_cold['cached_tokens']} TTFT={r_cold['ttft_s']:.3f}s "
        f"reply={r_cold['reply']!r} (expected {code_a}) sha={r_cold['sha256']}"
    )
    assert code_a in r_cold["reply"], f"Needle mismatch: got {r_cold['reply']!r}, expected {code_a}"

    for s in range(args.evict_sessions):
        sid = 2 + s
        p_ev, code_ev = build_session_prompt(sid, args.context_tokens)
        r_ev = stream_chat(
            args.base_url,
            args.model,
            [{"role": "user", "content": p_ev}],
            max_tokens=16,
        )
        print(
            f"    Evicter Session {sid}: prompt_tok={r_ev['prompt_tokens']} "
            f"TTFT={r_ev['ttft_s']:.3f}s ok={code_ev in r_ev['reply']}"
        )

    # Give background deferred store 1s to settle on NVMe
    time.sleep(1.0)

    # Follow-up turn on Session A
    followup_msgs = [
        {"role": "user", "content": prompt_a},
        {"role": "assistant", "content": r_cold["reply"]},
        {"role": "user", "content": "Repeat ONLY that exact passkey string once more."},
    ]
    r_warm = stream_chat(args.base_url, args.model, followup_msgs, max_tokens=32)
    speedup = r_cold["ttft_s"] / max(r_warm["ttft_s"], 1e-4)
    print(
        f"[5] Session A Follow-Up: prompt_tok={r_warm['prompt_tokens']} "
        f"cached={r_warm['cached_tokens']} TTFT={r_warm['ttft_s']:.3f}s "
        f"({speedup:.1f}x speedup) reply={r_warm['reply']!r}"
    )
    assert code_a in r_warm["reply"], f"Warm restore mismatch: {r_warm['reply']!r}"

    mem_after = read_meminfo()
    print(
        f"[6] Host memory after test: MemAvailable={mem_after['MemAvailable']:.1f} MiB, "
        f"Cached={mem_after['Cached']:.1f} MiB (delta={mem_after['Cached']-mem_before['Cached']:+.1f} MiB)"
    )


if __name__ == "__main__":
    main()
