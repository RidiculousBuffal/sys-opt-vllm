#!/usr/bin/env python
"""Analyze dual-instance routing arms: global/per-instance metrics + prefix locality.

Usage:
  PYTHONPATH=tools/pylibs python harness/routing_analysis.py
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT_MD = ROOT / "results" / "reports" / "routing_analysis.md"
OUT_FIG = ROOT / "report" / "figures" / "fig_routing.png"

ARM_RE = re.compile(
    r"ARM (\S+) \| route=(\w+) \| C(\d+)\+(.+?)G \| GPU (\d+)/(\d+)"
)


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(round((len(v) - 1) * p)))]


def load_meta():
    meta = {}
    for log in sorted(RAW.glob("routing_*.log")):
        for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = ARM_RE.search(line)
            if m:
                arm, route, blocks, cpu, ga, gb = m.groups()
                meta[arm] = {
                    "route": route, "blocks": int(blocks), "cpu": cpu,
                    "gpu_a": int(ga), "gpu_b": int(gb),
                    "capacity": f"C{blocks}+{cpu}G",
                }
    return meta


def load_arm(name):
    path = RAW / f"{name}.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if not r.get("error") and r.get("prompt_tokens")]
    prompt = sum(r["prompt_tokens"] for r in ok)
    cached = sum(r.get("cached_tokens") or 0 for r in ok)
    comp = sum(r.get("completion_tokens") or 0 for r in ok)
    ttft = [r["ttft_ms"] for r in ok if isinstance(r.get("ttft_ms"), (int, float))]
    itl = [r["itl_mean_ms"] for r in ok if isinstance(r.get("itl_mean_ms"), (int, float))]
    t0 = min(r["t_start"] for r in ok)
    t1 = max(r["t_end"] for r in ok)

    by_inst = defaultdict(list)
    for r in ok:
        by_inst[r.get("instance")].append(r)

    # prefix locality
    pref = defaultdict(list)
    for r in ok:
        pref[r.get("shared_prefix_id")].append(r.get("instance"))
    single = 0
    modal_shares = []
    inst_counts = []
    for pid, insts in pref.items():
        uniq = set(insts)
        inst_counts.append(len(uniq))
        if len(uniq) == 1:
            single += 1
        modal = max(insts.count(i) for i in uniq)
        modal_shares.append(modal / len(insts))

    inst_stats = {}
    for inst, rs in by_inst.items():
        p = sum(r["prompt_tokens"] for r in rs)
        c = sum(r.get("cached_tokens") or 0 for r in rs)
        inst_stats[inst] = {
            "n": len(rs), "hit": c / p if p else float("nan"),
            "p50": pct([r["ttft_ms"] for r in rs], 0.5),
        }

    # per-instance metrics csv (if present)
    met = {}
    for i in sorted(by_inst):
        mp = RAW / f"{name}_metrics_p{i}.csv"
        if not mp.exists():
            continue
        mrows = list(csv.DictReader(open(mp, encoding="utf-8")))
        if not mrows:
            continue
        met[i] = {
            "kv_max": max(float(r["vllm:kv_cache_usage_perc"]) for r in mrows),
            "preempt": max(float(r["vllm:num_preemptions_total"]) for r in mrows),
            "offload_max": max(float(r["vllm:kv_offload_cpu_cache_usage_perc"]) for r in mrows),
        }

    return {
        "n": len(ok), "hit": cached / prompt if prompt else float("nan"),
        "zero": sum(1 for r in ok if (r.get("cached_tokens") or 0) == 0),
        "p50": pct(ttft, 0.5), "p95": pct(ttft, 0.95), "p99": pct(ttft, 0.99),
        "itl": pct(itl, 0.5), "thr": comp / (t1 - t0) if t1 > t0 else float("nan"),
        "inst": inst_stats, "met": met,
        "prefixes": len(pref), "single_prefix_pct": single / len(pref) if pref else float("nan"),
        "mean_inst_per_prefix": st.mean(inst_counts) if inst_counts else float("nan"),
        "mean_modal_share": st.mean(modal_shares) if modal_shares else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-md", default=str(OUT_MD))
    ap.add_argument("--out-fig", default=str(OUT_FIG))
    args = ap.parse_args()

    meta = load_meta()
    arms = [a for a in meta if (RAW / f"{a}.jsonl").exists()]
    order = {"rr": 0, "prefix": 1}
    arms.sort(key=lambda a: (meta[a]["capacity"] != "C768+1G", meta[a]["capacity"],
                             meta[a]["gpu_a"], order.get(meta[a]["route"], 9)))
    rows = {a: load_arm(a) for a in arms}

    lines = [
        "# 双实例前缀亲和路由",
        "",
        "> 自动生成：`PYTHONPATH=tools/pylibs python harness/routing_analysis.py`",
        "> 两个 TP=1 实例，M2 负载，客户端并发 8；每轮开始前重置 prefix cache。",
        "",
        "## 全局结果",
        "",
        "| 实验 | 容量 | 路由 | GPU | n | 命中 | zero-hit | p50 | p95 | 吞吐 | 单实例前缀占比 | 平均每前缀实例数 | 模态份额 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in arms:
        m, r = meta[a], rows[a]
        lines.append(
            f"| `{a}` | {m['capacity']} | {m['route']} | {m['gpu_a']}/{m['gpu_b']} | {r['n']} | "
            f"{r['hit'] * 100:.2f}% | {r['zero']} | {r['p50']:.1f} | {r['p95']:.1f} | "
            f"{r['thr']:.1f} | {r['single_prefix_pct'] * 100:.1f}% | "
            f"{r['mean_inst_per_prefix']:.2f} | {r['mean_modal_share'] * 100:.1f}% |"
        )

    lines += [
        "",
        "## 每实例分布",
        "",
        "| 实验 | 实例 | 请求数 | 占比 | 命中 | p50 | kv 峰值 | preempt | offload 峰值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in arms:
        r = rows[a]
        total = max(1, r["n"])
        for inst in sorted(r["inst"]):
            s = r["inst"][inst]
            mt = r["met"].get(inst, {})
            lines.append(
                f"| `{a}` | {inst} | {s['n']} | {s['n'] / total * 100:.1f}% | "
                f"{s['hit'] * 100:.2f}% | {s['p50']:.1f} | "
                f"{mt.get('kv_max', float('nan')) * 100:.1f}% | {mt.get('preempt', 0):.0f} | "
                f"{mt.get('offload_max', float('nan')) * 100:.1f}% |"
            )

    # paired comparison by capacity
    lines += ["", "## 路由对比（同容量）", ""]
    for cap in sorted({meta[a]["capacity"] for a in arms}):
        group = [a for a in arms if meta[a]["capacity"] == cap]
        rr = [a for a in group if meta[a]["route"] == "rr"]
        pf = [a for a in group if meta[a]["route"] == "prefix"]
        if not rr or not pf:
            continue
        rr_hit = st.mean(rows[a]["hit"] for a in rr)
        pf_hit = st.mean(rows[a]["hit"] for a in pf)
        rr_p95 = st.mean(rows[a]["p95"] for a in rr)
        pf_p95 = st.mean(rows[a]["p95"] for a in pf)
        rr_thr = st.mean(rows[a]["thr"] for a in rr)
        pf_thr = st.mean(rows[a]["thr"] for a in pf)
        rr_zero = st.mean(rows[a]["zero"] for a in rr)
        pf_zero = st.mean(rows[a]["zero"] for a in pf)
        lines.append(
            f"- **{cap}**：命中 {rr_hit * 100:.2f}% → {pf_hit * 100:.2f}%"
            f"（{(pf_hit - rr_hit) * 100:+.2f} pp）；p95 {rr_p95:.1f} → {pf_p95:.1f} ms"
            f"（{pf_p95 - rr_p95:+.1f}）；吞吐 {rr_thr:.1f} → {pf_thr:.1f}"
            f"（{pf_thr - rr_thr:+.1f}）；zero-hit {rr_zero:.1f} → {pf_zero:.1f}。"
        )

    lines += [
        "",
        "## 判读要点",
        "",
        "- 若 `prefix` 的命中率高于 `rr`，且 `单实例前缀占比` 接近 100%，说明亲和路由确实把前缀固定到了单一实例；",
        "- 若 `prefix` 的每实例请求占比明显偏离 50%，说明命中率收益可能伴随负载倾斜，需要同时报告 p95 与排队；",
        "- 若松容量下收益消失，支持“预算充足时路由不构成瓶颈”的边界结论。",
    ]

    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        CJK = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
        if Path(CJK).exists():
            font_manager.fontManager.addfont(CJK)
            plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
        plt.rcParams["axes.unicode_minus"] = False

        labels = [a.replace("R_", "") for a in arms]
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
        axes[0].bar(labels, [rows[a]["hit"] * 100 for a in arms],
                    color=["#4C78A8" if meta[a]["route"] == "rr" else "#54A24B" for a in arms])
        for i, a in enumerate(arms):
            axes[0].text(i, rows[a]["hit"] * 100 + 0.3, f"{rows[a]['hit'] * 100:.1f}",
                         ha="center", fontsize=7)
        axes[0].set_ylabel("全局命中率 (%)")
        axes[0].set_title("命中率", fontsize=9)
        axes[0].tick_params(axis="x", labelsize=6.5, rotation=30)

        axes[1].bar(labels, [rows[a]["mean_modal_share"] * 100 for a in arms],
                    color=["#4C78A8" if meta[a]["route"] == "rr" else "#54A24B" for a in arms])
        for i, a in enumerate(arms):
            axes[1].text(i, rows[a]["mean_modal_share"] * 100 + 0.3,
                         f"{rows[a]['mean_modal_share'] * 100:.1f}", ha="center", fontsize=7)
        axes[1].set_ylim(0, 105)
        axes[1].set_ylabel("同前缀请求落在主实例的比例 (%)")
        axes[1].set_title("前缀局部性", fontsize=9)
        axes[1].tick_params(axis="x", labelsize=6.5, rotation=30)

        fig.suptitle("双实例路由：命中率与前缀局部性", fontsize=10)
        fig.tight_layout()
        Path(args.out_fig).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out_fig, bbox_inches="tight")
        plt.close(fig)
        print(f"-> {args.out_fig}")
    except ImportError:
        print("matplotlib not available, skip figure")

    print(f"-> {args.out_md}")


if __name__ == "__main__":
    main()
