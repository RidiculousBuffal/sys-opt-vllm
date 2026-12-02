#!/usr/bin/env python
"""Summarize the P1 kernel-selection matrix (K_* runs).

Groups:
  attn_*_{m2,s2}      attention backend comparison
  split{N}_s2         FA2 decode split-KV cap
  graph_{on,off}_s2   CUDA graph vs eager

Outputs results/reports/kernel_matrix.md and report/figures/fig_kernel_matrix.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT_MD = ROOT / "results" / "reports" / "kernel_matrix.md"
OUT_FIG = ROOT / "report" / "figures" / "fig_kernel_matrix.png"

ATTN_RE = re.compile(r"^K_attn_(\w+)_(m2|s2)$")
SPLIT_RE = re.compile(r"^K_split(\d+)_s2$")
GRAPH_RE = re.compile(r"^K_graph_(on|off)_s2$")

LABEL = {
    "fa": "FLASH_ATTN", "fi": "FLASHINFER",
    "triton": "TRITON_ATTN", "flex": "FLEX_ATTENTION",
}


def pct(vals, q):
    vals = sorted(v for v in vals if isinstance(v, (int, float)))
    if not vals:
        return float("nan")
    return vals[min(len(vals) - 1, int(round((len(vals) - 1) * q)))]


def load_arm(path: Path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if not r.get("error") and r.get("prompt_tokens")]
    if not ok:
        return None
    prompt = sum(r["prompt_tokens"] for r in ok)
    cached = sum(r.get("cached_tokens") or 0 for r in ok)
    comp = sum(r.get("completion_tokens") or 0 for r in ok)
    t0 = min(r["t_start"] for r in ok)
    t1 = max(r["t_end"] for r in ok)
    wall = max(t1 - t0, 1e-9)
    return {
        "n": len(ok), "hit": cached / prompt if prompt else float("nan"),
        "tps": comp / wall, "its": len(ok) / wall,
        "p50": pct([r.get("ttft_ms") for r in ok], 0.50),
        "p95": pct([r.get("ttft_ms") for r in ok], 0.95),
        "itl": pct([r.get("itl_mean_ms") for r in ok], 0.50),
        "e2e": pct([r.get("e2e_ms") for r in ok], 0.50),
    }


def load_metrics(stem: str):
    path = RAW / f"{stem}_metrics.csv"
    if not path.exists():
        return {}
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        return {}
    def mx(k):
        try:
            return max(float(r[k]) for r in rows if r.get(k) not in (None, ""))
        except ValueError:
            return float("nan")
    return {"kv": mx("vllm:kv_cache_usage_perc"),
            "preempt": mx("vllm:num_preemptions_total"),
            "wait": mx("vllm:num_requests_waiting")}


def selected_backend(stem: str) -> str:
    log = RAW / f"{stem}_srv.log"
    if not log.exists():
        return ""
    for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.search(r"Using (?:AttentionBackendEnum\.)?(\w+) backend", line)
        if m:
            return m.group(1)
        if "Warming up FlashInfer attention" in line:
            return "FLASHINFER"
    return ""


def row(name, label, st, extra=""):
    if st is None:
        return f"| {label} | — | — | — | — | — | — | 失败 |"
    mt = load_metrics(name)
    return (f"| {label} | {st['n']} | {st['tps']:.1f} | {st['p50']:.0f} | {st['p95']:.0f} | "
            f"{st['itl']:.1f} | {mt.get('kv', float('nan')) * 100:.1f}% | "
            f"{mt.get('preempt', 0):.0f}{extra} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-md", default=str(OUT_MD))
    ap.add_argument("--out-fig", default=str(OUT_FIG))
    args = ap.parse_args()

    arms = sorted(p.stem for p in RAW.glob("K_*.jsonl"))
    attn = defaultdict(dict)
    split = {}
    graph = {}
    for a in arms:
        m = ATTN_RE.match(a)
        if m:
            attn[m.group(2)][m.group(1)] = a
        m = SPLIT_RE.match(a)
        if m:
            split[int(m.group(1))] = a
        m = GRAPH_RE.match(a)
        if m:
            graph[m.group(1)] = a

    if not attn and not split and not graph:
        raise SystemExit("no K_* arms found")

    lines = [
        "# P1 算子选核矩阵",
        "",
        "> 自动生成：`PYTHONPATH=tools/pylibs python harness/kernel_matrix_analysis.py`",
        "> 单实例 C1024、无 offload、并发 8；M2 取前 40 会话（138 轮），",
        "> S2 取 64 会话 × 512 token。吞吐按测量窗口计算，不含预热。",
        "",
    ]

    for wl in ("m2", "s2"):
        if not attn.get(wl):
            continue
        base = load_arm(RAW / f"{attn[wl].get('fa', '')}.jsonl") if attn[wl].get("fa") else None
        lines += [
            f"## attention backend（{wl.upper()}）",
            "",
            "| 后端 | n | 输出 tok/s | TTFT p50 | TTFT p95 | ITL p50 | KV 峰值 | preempt |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for key in ("fa", "fi", "triton", "flex"):
            a = attn[wl].get(key)
            if not a:
                continue
            st = load_arm(RAW / f"{a}.jsonl")
            label = LABEL.get(key, key)
            real = selected_backend(a)
            if real and real != label:
                label = f"{label}（实际 {real}）"
            extra = ""
            if st and base and key != "fa":
                extra = f" Δ{st['tps'] - base['tps']:+.1f}"
            lines.append(row(a, label, st, extra))
        lines.append("")

        # FA/FI 重复运行
        if wl == "m2":
            lines += [
                "### FA / FI 重复性（M2）",
                "",
                "| 后端 | run | 输出 tok/s | ITL p50 | TTFT p95 |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
            mean = {}
            for key in ("fa", "fi"):
                runs = sorted(RAW.glob(f"K_attn_{key}_m2*.jsonl"))
                vals = []
                for r in runs:
                    st = load_arm(r)
                    if not st:
                        continue
                    vals.append(st)
                    lines.append(f"| {LABEL[key]} | `{r.stem}` | {st['tps']:.1f} | "
                                 f"{st['itl']:.1f} | {st['p95']:.0f} |")
                if vals:
                    mean[key] = {k: sum(v[k] for v in vals) / len(vals)
                                 for k in ("tps", "itl", "p95")}
            if len(mean) == 2:
                lines.append(
                    f"| **均值** | FA {mean['fa']['tps']:.1f} / FI {mean['fi']['tps']:.1f} | "
                    f"{mean['fi']['tps'] - mean['fa']['tps']:+.1f} tok/s "
                    f"({(mean['fi']['tps'] / mean['fa']['tps'] - 1) * 100:+.1f}%) | "
                    f"{mean['fi']['itl']:.1f} vs {mean['fa']['itl']:.1f} | "
                    f"{mean['fi']['p95']:.0f} vs {mean['fa']['p95']:.0f} |"
                )
            lines.append("")

    if split:
        base = split.get(32)
        base_st = load_arm(RAW / f"{base}.jsonl") if base else None
        lines += [
            "## FA2 decode split-KV 上限（S2）",
            "",
            "| split 上限 | n | 输出 tok/s | TTFT p50 | TTFT p95 | ITL p50 | KV 峰值 | preempt |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for k in sorted(split):
            a = split[k]
            st = load_arm(RAW / f"{a}.jsonl")
            extra = ""
            if st and base_st and k != 32:
                extra = f" Δ{st['tps'] - base_st['tps']:+.1f}"
            lines.append(row(a, str(k), st, extra))
        lines.append("")

    if graph:
        lines += [
            "## CUDA Graph（S2）",
            "",
            "| 模式 | n | 输出 tok/s | TTFT p50 | TTFT p95 | ITL p50 | KV 峰值 | preempt |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for k, label in (("on", "graph on（默认）"), ("off", "eager（无 graph）")):
            a = graph.get(k)
            if not a:
                continue
            lines.append(row(a, label, load_arm(RAW / f"{a}.jsonl")))
        lines.append("")

    lines += [
        "## 判读要点",
        "",
        "1. attention 只占 kernel 时间的 3%~9%，后端差异的端到端收益上限由此决定；",
        "2. 若某后端 TTFT/ITL 明显更差，先看服务端日志是否真正切换（`Using ... backend`）；",
        "3. split-KV 上限只影响 decode 的 attention（S2 中约 3%），预期差异很小；",
        "4. graph on/off 用于量化启动开销，若 eager 明显更慢，说明 graph 仍有价值。",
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

        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
        if attn.get("m2"):
            keys = [k for k in ("fa", "fi", "triton", "flex") if k in attn["m2"]]
            vals = [load_arm(RAW / f"{attn['m2'][k]}.jsonl")["tps"] for k in keys]
            axes[0].bar([LABEL.get(k, k) for k in keys], vals, color="#4C78A8")
            for i, v in enumerate(vals):
                axes[0].text(i, v + 2, f"{v:.0f}", ha="center", fontsize=7)
            axes[0].set_ylabel("输出 tok/s（M2）")
            axes[0].set_title("attention 后端吞吐", fontsize=9)
            axes[0].tick_params(axis="x", labelsize=7, rotation=15)

        labels, vals, colors = [], [], []
        for k in sorted(split):
            st = load_arm(RAW / f"{split[k]}.jsonl")
            if st:
                labels.append(f"split{k}")
                vals.append(st["itl"])
                colors.append("#54A24B")
        if graph.get("on"):
            st = load_arm(RAW / f"{graph['on']}.jsonl")
            if st:
                labels.append("graph")
                vals.append(st["itl"])
                colors.append("#4C78A8")
        if graph.get("off"):
            st = load_arm(RAW / f"{graph['off']}.jsonl")
            if st:
                labels.append("eager")
                vals.append(st["itl"])
                colors.append("#E45756")
        if labels:
            axes[1].bar(labels, vals, color=colors)
            for i, v in enumerate(vals):
                axes[1].text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=7)
            axes[1].set_ylabel("ITL p50 (ms)")
            axes[1].set_title("split-KV / graph 的 decode 延迟", fontsize=9)
            axes[1].tick_params(axis="x", labelsize=7, rotation=20)

        fig.suptitle("P1 算子选核矩阵", fontsize=10)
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
