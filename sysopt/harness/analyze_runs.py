#!/usr/bin/env python
"""Summarize replay JSONL (+ optional metrics CSV) into a markdown/CSV table.

Usage:
  python harness/analyze_runs.py \
    --run A1=results/raw/A1.jsonl \
    --run A2=results/raw/A2.jsonl \
    --metrics A1=results/raw/A1_metrics.csv \
    --out results/reports/step0_1.md
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    i = min(len(v) - 1, max(0, int(round((len(v) - 1) * p))))
    return v[i]


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_metrics(path):
    if not path or not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    if not rows:
        return out
    for key in ("vllm:num_preemptions_total", "vllm:kv_offload_cpu_cache_usage_perc"):
        vals = []
        for r in rows:
            try:
                vals.append(float(r.get(key, 0) or 0))
            except ValueError:
                pass
        if vals:
            out[key] = max(vals)
    return out


def summarize(path, metrics_path=None):
    rows = load_jsonl(path)
    ok = [r for r in rows if not r.get("error")]
    ttft = [r["ttft_ms"] for r in ok if isinstance(r.get("ttft_ms"), (int, float))]
    e2e = [r["e2e_ms"] for r in ok if isinstance(r.get("e2e_ms"), (int, float))]
    itl = [r["itl_mean_ms"] for r in ok if isinstance(r.get("itl_mean_ms"), (int, float))]
    prompt = sum(r.get("prompt_tokens", 0) for r in ok)
    cached = sum(r.get("cached_tokens", 0) for r in ok)
    comp = sum(r.get("completion_tokens", 0) for r in ok)
    t0 = min(r.get("t_start", 0) for r in ok)
    t1 = max(r.get("t_end", 0) for r in ok)
    wall = t1 - t0
    zero = sum(1 for r in ok if r.get("cached_tokens", 0) == 0)
    m = load_metrics(metrics_path)
    return {
        "n": len(rows),
        "ok": len(ok),
        "errors": len(rows) - len(ok),
        "hit_rate": cached / prompt if prompt else float("nan"),
        "zero_hit": zero,
        "ttft_p50": pct(ttft, 0.50),
        "ttft_p95": pct(ttft, 0.95),
        "ttft_p99": pct(ttft, 0.99),
        "ttft_mean": st.mean(ttft) if ttft else float("nan"),
        "e2e_p50": pct(e2e, 0.50),
        "itl_p50": pct(itl, 0.50),
        "throughput": comp / wall if wall > 0 else float("nan"),
        "wall_s": wall,
        "preemptions": m.get("vllm:num_preemptions_total", 0),
        "offload_usage": m.get("vllm:kv_offload_cpu_cache_usage_perc", 0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], help="name=path")
    ap.add_argument("--metrics", action="append", default=[], help="name=path")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    metrics = {}
    for item in args.metrics:
        name, path = item.split("=", 1)
        metrics[name] = path

    rows = []
    for item in args.run:
        name, path = item.split("=", 1)
        s = summarize(path, metrics.get(name))
        rows.append((name, s))

    header = [
        "run", "n", "ok", "err", "hit%", "0hit", "ttft_p50", "ttft_p95",
        "ttft_mean", "e2e_p50", "itl_p50", "tok/s", "wall_s", "preempt", "offload%",
    ]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for name, s in rows:
        vals = [
            name, s["n"], s["ok"], s["errors"], f"{s['hit_rate']*100:.2f}",
            s["zero_hit"], f"{s['ttft_p50']:.1f}", f"{s['ttft_p95']:.1f}",
            f"{s['ttft_mean']:.1f}", f"{s['e2e_p50']:.1f}", f"{s['itl_p50']:.1f}",
            f"{s['throughput']:.1f}", f"{s['wall_s']:.1f}",
            f"{s['preemptions']:.0f}", f"{s['offload_usage']*100:.1f}",
        ]
        lines.append("| " + " | ".join(str(v) for v in vals) + " |")

    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
