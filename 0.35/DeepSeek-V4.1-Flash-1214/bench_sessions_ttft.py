#!/usr/bin/env python3
"""Measure 4-session simultaneous TTFT (Cold Prefill vs Multi-Turn Agent Follow-Up) on live cluster."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import threading
import time
import urllib.request

VOCAB = [
    "matrix", "tensor", "spark", "kernel", "latent", "vector", "page", "slab",
    "offset", "stream", "stride", "buffer", "cache", "radix", "router", "expert",
    "engram", "index", "fabric", "packet", "queue", "sector", "block", "align",
    "window", "token", "decode", "prefill", "memory", "rank", "node", "clock",
]


def make_prompt(sid: int, approx_tok: int) -> tuple[str, str]:
    rng = random.Random(9000 + sid * 7919)
    code = f"AGT-{sid}-{rng.randint(100000, 999999)}"
    words = [f"[AGENT_SESSION={sid} NONCE={rng.getrandbits(64):016x}]"]
    for i in range(int(approx_tok * 0.77)):
        w = VOCAB[(rng.randint(0, 100000) + i) % len(VOCAB)]
        words.append(f"{w}{rng.randint(10, 999)}" if i % 13 == 0 else w)
    words.append(f"\nAgent checkpoint code is {code}. Reply ONLY with {code}.")
    return " ".join(words), code


def call_one(
    base_url: str,
    sid: int,
    messages: list[dict[str, str]],
    barrier: threading.Barrier,
    t_global_ref: list[float],
) -> dict:
    payload = {
        "model": "deepseek-v4.1-flash",
        "messages": messages,
        "max_tokens": 24,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }
    body = json.dumps(payload).encode("utf-8")
    barrier.wait()
    tf = None
    pt = ct = 0
    out: list[str] = []
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            s = raw.decode("utf-8", "replace").strip()
            if not s.startswith("data:") or s[5:].strip() == "[DONE]":
                continue
            evt = json.loads(s[5:])
            if evt.get("usage"):
                pt = evt["usage"].get("prompt_tokens", pt)
                ct = evt["usage"].get("completion_tokens", ct)
            ch = evt.get("choices") or []
            if ch:
                txt = (ch[0].get("delta") or {}).get("content") or ""
                if txt:
                    if tf is None:
                        tf = time.perf_counter()
                    out.append(txt)
    t1 = time.perf_counter()
    if tf is None:
        tf = t1
    return {
        "sid": sid,
        "ttft_s": tf - t_global_ref[0],
        "wall_s": t1 - t_global_ref[0],
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "reply": "".join(out).strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--context-tokens", type=int, default=32768)
    parser.add_argument("--num-sessions", type=int, default=8)
    parser.add_argument("--decode-tokens", type=int, default=128)
    args = parser.parse_args()

    n = args.num_sessions
    prompts = [make_prompt(i, args.context_tokens) for i in range(1, n + 1)]

    b1 = threading.Barrier(n + 1)
    t_ref1 = [0.0]
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [
            ex.submit(
                call_one,
                args.base_url,
                i + 1,
                [{"role": "user", "content": prompts[i][0]}],
                b1,
                t_ref1,
            )
            for i in range(n)
        ]
        time.sleep(0.2)
        t_ref1[0] = time.perf_counter()
        b1.wait()
        res1 = [f.result() for f in futs]

    print(f"=== [Phase 1] {n} Simultaneous Sessions: Cold Prefill (target ~{args.context_tokens} tok/session) ===")
    for rank_idx, r in enumerate(sorted(res1, key=lambda x: x["ttft_s"]), 1):
        sid = r["sid"]
        ok = prompts[sid - 1][1] in r["reply"]
        print(
            f"  #{rank_idx} (Session {sid}): prompt_tok={r['prompt_tokens']} "
            f"TTFT={r['ttft_s']:.3f}s total={r['wall_s']:.3f}s ok={ok} reply={r['reply']!r}"
        )

    b2 = threading.Barrier(n + 1)
    t_ref2 = [0.0]
    tool_delta = (
        " ".join(["tool_result_line_ok"] * 120)
        + "\nNow repeat ONLY the exact agent checkpoint code."
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs2 = []
        for i in range(n):
            msgs = [
                {"role": "user", "content": prompts[i][0]},
                {"role": "assistant", "content": res1[i]["reply"]},
                {"role": "user", "content": f"[TOOL_CALL_RESULT session={i+1}] {tool_delta}"},
            ]
            futs2.append(ex.submit(call_one, args.base_url, i + 1, msgs, b2, t_ref2))
        time.sleep(0.2)
        t_ref2[0] = time.perf_counter()
        b2.wait()
        res2 = [f.result() for f in futs2]

    print(f"=== [Phase 2] {n} Simultaneous Sessions: Multi-Turn Agent Follow-Up (+tool result) ===")
    for rank_idx, r in enumerate(sorted(res2, key=lambda x: x["ttft_s"]), 1):
        sid = r["sid"]
        ok = prompts[sid - 1][1] in r["reply"]
        print(
            f"  #{rank_idx} (Session {sid}): prompt_tok={r['prompt_tokens']} "
            f"TTFT={r['ttft_s']:.3f}s total={r['wall_s']:.3f}s ok={ok} reply={r['reply']!r}"
        )

    # Phase 3: 8-session simultaneous sustained generation throughput test
    b3 = threading.Barrier(n + 1)
    t_ref3 = [0.0]

    def call_decode(sid: int) -> dict:
        msgs = [
            {"role": "user", "content": prompts[sid - 1][0]},
            {"role": "assistant", "content": res1[sid - 1]["reply"]},
            {
                "role": "user",
                "content": f"[SESSION {sid}] Write a detailed 150-word technical summary of distributed KV-cache slab management and speculative decoding.",
            },
        ]
        payload = {
            "model": "deepseek-v4.1-flash",
            "messages": msgs,
            "max_tokens": args.decode_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": False},
        }
        body = json.dumps(payload).encode("utf-8")
        b3.wait()
        tf = None
        ct = 0
        req = urllib.request.Request(
            f"{args.base_url.rstrip('/')}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw in resp:
                s = raw.decode("utf-8", "replace").strip()
                if not s.startswith("data:") or s[5:].strip() == "[DONE]":
                    continue
                evt = json.loads(s[5:])
                if evt.get("usage"):
                    ct = evt["usage"].get("completion_tokens", ct)
                ch = evt.get("choices") or []
                if ch and (ch[0].get("delta") or {}).get("content"):
                    if tf is None:
                        tf = time.perf_counter()
        t1 = time.perf_counter()
        if tf is None:
            tf = t1
        dec_s = max(1e-6, t1 - tf)
        return {
            "sid": sid,
            "ttft_s": tf - t_ref3[0],
            "wall_s": t1 - t_ref3[0],
            "completion_tokens": ct,
            "session_tps": ct / dec_s,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs3 = [ex.submit(call_decode, i + 1) for i in range(n)]
        time.sleep(0.2)
        t_ref3[0] = time.perf_counter()
        b3.wait()
        res3 = [f.result() for f in futs3]

    total_wall = max(r["wall_s"] for r in res3)
    min_tf = min(r["ttft_s"] for r in res3)
    total_tok = sum(r["completion_tokens"] for r in res3)
    agg_tps = total_tok / max(1e-6, total_wall - min_tf)
    print(f"=== [Phase 3] {n} Simultaneous Sessions: Sustained Parallel Decode ({args.decode_tokens} tok/session) ===")
    for r in sorted(res3, key=lambda x: x["sid"]):
        print(
            f"  Session {r['sid']}: TTFT={r['ttft_s']:.3f}s wall={r['wall_s']:.3f}s "
            f"tok={r['completion_tokens']} per_session_tps={r['session_tps']:.2f} tok/s"
        )
    print(f"  -> Aggregate {n}-Session Decode Throughput: {agg_tps:.2f} tok/s ({total_tok} tokens)")


if __name__ == "__main__":
    main()
