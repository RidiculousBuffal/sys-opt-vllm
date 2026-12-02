#!/usr/bin/env python
"""Generate report figures (PNG) into report/figures/.

Usage:
  PYTHONPATH=tools/pylibs python harness/make_figures.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

OUT = ROOT / "report" / "figures"
RAW = ROOT / "results" / "raw"
NSYS = ROOT / "results" / "nsys"

CJK = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
if Path(CJK).exists():
    font_manager.fontManager.addfont(CJK)
    # 拉丁字符优先 DejaVu，缺失的 CJK 字形回退到 Droid
    plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

COLORS = {"gemm": "#4C78A8", "attention": "#F58518", "kv": "#54A24B", "other": "#BAB0AC"}


def classify(name: str) -> str:
    n = name.lower()
    if "reshape_and_cache" in n or "kv_cache" in n or "cache_update" in n:
        return "kv"
    if "flash" in n or "attention" in n or "fmha" in n:
        return "attention"
    if "gemm" in n or "cutlass" in n or "cublas" in n or "splitkreduce" in n:
        return "gemm"
    return "other"


def kernel_mix(path: Path):
    buckets = {"gemm": 0.0, "attention": 0.0, "kv": 0.0, "other": 0.0}
    total = 0.0
    for r in csv.DictReader(open(path, encoding="utf-8", errors="ignore")):
        try:
            ns = float(r["Total Time (ns)"])
        except (KeyError, ValueError):
            continue
        buckets[classify(r["Name"])] += ns
        total += ns
    return {k: v / total * 100 for k, v in buckets.items()} if total else buckets


def fig_kernel_mix():
    runs = [
        ("M2 稳态\n(NSYS1)", NSYS / "NSYS1_stats_cuda_gpu_kern_sum.csv"),
        ("S1 prefill", NSYS / "S1_prefill_stats_cuda_gpu_kern_sum.csv"),
        ("S2 decode", NSYS / "S2_decode_stats_cuda_gpu_kern_sum.csv"),
        ("S4 drift", NSYS / "S4_drift_stats_cuda_gpu_kern_sum.csv"),
    ]
    labels, mixes = [], []
    for label, path in runs:
        if path.exists():
            labels.append(label)
            mixes.append(kernel_mix(path))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bottom = [0.0] * len(labels)
    for key in ("gemm", "attention", "kv", "other"):
        vals = [m[key] for m in mixes]
        ax.bar(labels, vals, bottom=bottom, color=COLORS[key], label=key.upper(),
               width=0.55, edgecolor="white", linewidth=0.6)
        for i, v in enumerate(vals):
            if v >= 4:
                ax.text(i, bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center",
                        fontsize=8, color="white")
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylim(0, 100)
    ax.set_ylabel("kernel 时间占比 (%)")
    ax.set_title("四个 nsys 窗口的 kernel 构成")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_kernel_mix.png", bbox_inches="tight")
    plt.close(fig)


def fig_s4_epoch():
    from s4_drift import per_epoch, load_epochs
    rows = [json.loads(l) for l in open(RAW / "S4_drift.jsonl", encoding="utf-8") if l.strip()]
    epoch_of = load_epochs(ROOT / "workloads" / "wl_wildchat_m3_drift.jsonl")
    eps = per_epoch(rows, epoch_of)
    xs = [e["epoch"] for e in eps]
    fig, ax1 = plt.subplots(figsize=(6.4, 3.3))
    ax1.bar([x + 0.0 for x in xs], [e["out_tok_s"] for e in eps], width=0.55,
            color="#C9D7E8", label="输出吞吐 (tok/s)")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("输出吞吐 (tok/s)")
    ax1.set_ylim(0, max(e["out_tok_s"] for e in eps) * 1.25)
    ax2 = ax1.twinx()
    ax2.plot(xs, [e["hit_rate"] * 100 for e in eps], "o-", color="#C44E52",
             linewidth=1.8, markersize=5, label="前缀命中率 (%)")
    ax2.set_ylabel("前缀命中率 (%)")
    lo = min(e["hit_rate"] for e in eps) * 100 - 4
    ax2.set_ylim(lo, 82)
    for x, e in zip(xs, eps):
        ax2.annotate(f"{e['hit_rate']*100:.1f}", (x, e["hit_rate"] * 100),
                     textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
    ax1.set_title("S4 drift：命中率随 epoch 波动，吞吐同步下降")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_s4_epoch.png", bbox_inches="tight")
    plt.close(fig)


def _summarize(name):
    rows = [json.loads(l) for l in open(RAW / f"{name}.jsonl", encoding="utf-8") if l.strip()]
    ok = [r for r in rows if not r.get("error")]
    ttft = sorted(r["ttft_ms"] for r in ok if isinstance(r.get("ttft_ms"), (int, float)))
    comp = sum(r.get("completion_tokens", 0) for r in ok)
    t0 = min(r["t_start"] for r in ok)
    t1 = max(r["t_end"] for r in ok)
    return {"ttft": ttft, "thr": comp / (t1 - t0)}


def fig_e3():
    arms = [("A1\nC2048\n无 offload", "A1"), ("E3\nC1024\n无 offload", "E3_no_offload"),
            ("E3\nC1024+4G", "E3_offload4g")]
    data = []
    for label, name in arms:
        if (RAW / f"{name}.jsonl").exists():
            s = _summarize(name)
            hit = None
            if name == "A1":
                rows = [json.loads(l) for l in open(RAW / "A1.jsonl", encoding="utf-8") if l.strip()]
            else:
                rows = [json.loads(l) for l in open(RAW / f"{name}.jsonl", encoding="utf-8") if l.strip()]
            ok = [r for r in rows if not r.get("error")]
            p = sum(r.get("prompt_tokens", 0) for r in ok)
            c = sum(r.get("cached_tokens", 0) for r in ok)
            hit = c / p * 100 if p else 0
            data.append((label, s, hit))
    if not data:
        return
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0))
    cols = ["#4C78A8", "#F58518", "#54A24B"]
    for ax, key, title, fmt in [
        (axes[0], "hit", "前缀命中率 (%)", "{:.1f}"),
        (axes[1], "p95", "TTFT p95 (ms)", "{:.0f}"),
        (axes[2], "thr", "吞吐 (tok/s)", "{:.0f}"),
    ]:
        vals = []
        for _label, s, hit in data:
            if key == "hit":
                vals.append(hit)
            elif key == "p95":
                v = s["ttft"]
                vals.append(v[min(len(v) - 1, int(round((len(v) - 1) * 0.95)))])
            else:
                vals.append(s["thr"])
        ax.bar([d[0] for d in data], vals, color=cols[:len(data)], width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.01, fmt.format(v), ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", labelsize=7, rotation=0)
        ax.set_ylim(0, max(vals) * 1.18)
    fig.suptitle("容量与层次对比：DRAM 层提升命中与尾延迟，吞吐需单独权衡", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e3.png", bbox_inches="tight")
    plt.close(fig)


def fig_ttft_cdf():
    arms = [("A1：C2048 无 offload", "A1", "#4C78A8"),
            ("C1024 无 offload", "E3_no_offload", "#F58518"),
            ("C1024+4G", "E3_offload4g", "#54A24B")]
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for label, name, color in arms:
        p = RAW / f"{name}.jsonl"
        if not p.exists():
            continue
        s = _summarize(name)
        v = s["ttft"]
        ys = [(i + 1) / len(v) * 100 for i in range(len(v))]
        ax.plot(v, ys, label=label, color=color, linewidth=1.6)
    ax.set_xlabel("TTFT (ms)")
    ax.set_ylabel("累计请求 (%)")
    ax.set_xlim(80, 650)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title("TTFT CDF：加 DRAM 层把长尾整体左移")
    fig.tight_layout()
    fig.savefig(OUT / "fig_ttft_cdf.png", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_kernel_mix()
    fig_s4_epoch()
    fig_e3()
    fig_ttft_cdf()
    print("figures ->", OUT)
    for p in sorted(OUT.glob("*.png")):
        print(" ", p.name, f"{p.stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    main()
