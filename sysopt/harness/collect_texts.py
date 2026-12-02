#!/usr/bin/env python
"""Collect greedy chat outputs for an output-agreement check.

Usage:
  python harness/collect_texts.py --base-url http://127.0.0.1:8085/v1 \
      --workload workloads/wl_lmsys_m2.jsonl --sessions 20 --max-tokens 64 \
      --out results/raw/text_base.jsonl
"""
from __future__ import annotations

import argparse
import json
import time

import httpx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--model", default="Qwen2.5-7B-Instruct")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sess = []
    with open(args.workload, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                sess.append(json.loads(line))
    sess = sess[: args.sessions]

    out = []
    with httpx.Client(timeout=600) as client:
        for s in sess:
            first = s["turns"][0]["end"]
            payload = {
                "model": args.model,
                "messages": s["messages"][:first],
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "stream": False,
            }
            t0 = time.time()
            r = client.post(f"{args.base_url}/chat/completions", json=payload)
            r.raise_for_status()
            obj = r.json()
            text = obj["choices"][0]["message"].get("content") or ""
            out.append({
                "session_id": s["session_id"],
                "text": text,
                "completion_tokens": obj.get("usage", {}).get("completion_tokens"),
                "elapsed_s": round(time.time() - t0, 3),
            })

    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"-> {args.out} ({len(out)} samples)")


if __name__ == "__main__":
    main()
