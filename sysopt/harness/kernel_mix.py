#!/usr/bin/env python
"""Classify nsys cuda_gpu_kern_sum CSV into GEMM / attention / KV / other.

Usage:
  python harness/kernel_mix.py \
    --run NSYS1=results/nsys/NSYS1_stats_cuda_gpu_kern_sum.csv \
    --run S1=results/nsys/S1_prefill_stats_cuda_gpu_kern_sum.csv \
    --out results/reports/kernel_mix.md
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def classify(name: str) -> str:
    n = name.lower()
    if "reshape_and_cache" in n or "kv_cache" in n or "cache_update" in n:
        return "kv"
    if "flash" in n or "attention" in n or "fmha" in n:
        return "attention"
    if "gemm" in n or "cutlass" in n or "cublas" in n or "splitkreduce" in n:
        return "gemm"
    return "other"


def load(path: Path):
    rows = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            try:
                pct = float(r["Time (%)"])
                total = float(r["Total Time (ns)"])
                inst = int(float(r["Instances"]))
            except (KeyError, ValueError, TypeError):
                continue
            rows.append({"name": r["Name"], "pct": pct, "ns": total, "inst": inst})
    return rows


def summarize(rows):
    total_ns = sum(r["ns"] for r in rows)
    buckets = {"gemm": 0.0, "attention": 0.0, "kv": 0.0, "other": 0.0}
    for r in rows:
        buckets[classify(r["name"])] += r["ns"]
    top = sorted(rows, key=lambda r: -r["ns"])[:5]
    return total_ns, {k: v / total_ns for k, v in buckets.items()}, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--out", default=str(ROOT / "results" / "reports" / "kernel_mix.md"))
    args = ap.parse_args()

    lines = [
        "# kernel 构成（按 nsys `cuda_gpu_kern_sum` 聚合）",
        "",
        "> 自动生成：`python harness/kernel_mix.py`",
        "",
        "| run | kernel 总时长 (s) | GEMM | attention | KV update | other | 最大单 kernel |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in args.run:
        name, path = item.split("=", 1)
        p = Path(path)
        if not p.exists():
            print(f"skip {name}: {p} missing")
            continue
        rows = load(p)
        if not rows:
            print(f"skip {name}: no rows")
            continue
        total_ns, mix, top = summarize(rows)
        lines.append(
            f"| `{name}` | {total_ns / 1e9:.1f} | {mix['gemm'] * 100:.1f}% | "
            f"{mix['attention'] * 100:.1f}% | {mix['kv'] * 100:.1f}% | {mix['other'] * 100:.1f}% | "
            f"{top[0]['name'][:60]} ({top[0]['pct']:.1f}%) |"
        )
        print(f"[{name}] total={total_ns/1e9:.1f}s "
              f"gemm={mix['gemm']*100:.1f}% attn={mix['attention']*100:.1f}% "
              f"kv={mix['kv']*100:.1f}% other={mix['other']*100:.1f}%")
        for t in top:
            print(f"    {t['pct']:5.1f}%  {t['inst']:>8}  {t['name'][:90]}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
