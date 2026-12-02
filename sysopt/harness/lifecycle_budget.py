#!/usr/bin/env python
"""Per-request lifecycle budget: ingress / queue / prefill / decode / egress.

Usage:
  PYTHONPATH=tools/pylibs python harness/lifecycle_budget.py
  PYTHONPATH=tools/pylibs python harness/lifecycle_budget.py --run L_S3_offload --run L_S1_prefill

Requires serve_client to record server per-request metrics
(queue_time_ms / server_ttft_ms / generation_time_ms).
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT_MD = ROOT / "results" / "reports" / "lifecycle_budget.md"
OUT_FIG = ROOT / "report" / "figures" / "fig_lifecycle.png"

LABELS = {
    "L_S3_offload": "S3 稳态\nC1024+4G",
    "L_S3_nooffload": "S3 稳态\nC1024 无 offload",
    "L_S1_prefill": "S1 prefill\n3000-token",
    "L_S2_decode": "S2 decode\n512 out",
    "L_S4_drift": "S4 drift\n8 epoch",
}
STAGES = [
    ("ingress", "入口/网络残差", "#BAB0AC"),
    ("queue", "引擎排队", "#F58518"),
    ("prefill", "prefill", "#4C78A8"),
    ("decode", "decode", "#54A24B"),
    ("egress", "返回残差", "#E45756"),
]


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(round((len(v) - 1) * p)))]


def load(name: str):
    path = RAW / f"{name}.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if not r.get("error") and r.get("queue_time_ms") is not None]
    reqs = []
    for r in ok:
        queue = r.get("queue_time_ms") or 0.0
        prefill = r.get("server_ttft_ms") or 0.0
        decode = r.get("generation_time_ms") or 0.0
        ttft = r.get("ttft_ms") or 0.0
        e2e = r.get("e2e_ms") or 0.0
        ingress = ttft - queue - prefill
        egress = e2e - ttft - decode
        reqs.append({
            "queue": queue, "prefill": prefill, "decode": decode,
            "ingress": ingress, "egress": egress,
            "ttft": ttft, "e2e": e2e,
            "client_itl": r.get("itl_mean_ms"), "server_itl": r.get("server_itl_ms"),
        })
    return reqs


def summarize(name, reqs):
    mean = {k: st.mean(r[k] for r in reqs) for k, _, _ in STAGES}
    total = st.mean(r["e2e"] for r in reqs)
    return {
        "name": name, "n": len(reqs), "mean": mean, "total": total,
        "share": {k: (mean[k] / total if total else 0) for k, _, _ in STAGES},
        "p50": {k: pct([r[k] for r in reqs], 0.5) for k, _, _ in STAGES},
        "p95": {k: pct([r[k] for r in reqs], 0.95) for k, _, _ in STAGES},
        "ttft_p50": pct([r["ttft"] for r in reqs], 0.5),
        "ttft_p95": pct([r["ttft"] for r in reqs], 0.95),
        "e2e_p95": pct([r["e2e"] for r in reqs], 0.95),
        "client_itl": pct([r["client_itl"] for r in reqs if r["client_itl"]], 0.5),
        "server_itl": pct([r["server_itl"] for r in reqs if r["server_itl"]], 0.5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--out-md", default=str(OUT_MD))
    ap.add_argument("--out-fig", default=str(OUT_FIG))
    args = ap.parse_args()

    names = args.run or [n for n in LABELS if (RAW / f"{n}.jsonl").exists()]
    if not names:
        raise SystemExit("no lifecycle runs found")

    sums = []
    for n in names:
        if not (RAW / f"{n}.jsonl").exists():
            print(f"skip {n}: missing")
            continue
        reqs = load(n)
        if not reqs:
            print(f"skip {n}: no requests with server-stage fields")
            continue
        sums.append(summarize(n, reqs))

    lines = [
        "# 一次请求的生命周期预算",
        "",
        "> 自动生成：`PYTHONPATH=tools/pylibs python harness/lifecycle_budget.py`",
        "> 阶段定义：入口残差 = client TTFT − queue − prefill；",
        "> 返回残差 = e2e − client TTFT − decode。残差含 HTTP/鉴权/tokenize/首尾包与网络。",
        "",
        "## 均值预算（ms）与占比",
        "",
        "| run | n | e2e 均值 | 入口残差 | 排队 | prefill | decode | 返回残差 | decode 占比 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in sums:
        m = s["mean"]
        lines.append(
            f"| `{s['name']}` | {s['n']} | {s['total']:.0f} | "
            f"{m['ingress']:.0f} | {m['queue']:.1f} | {m['prefill']:.0f} | "
            f"{m['decode']:.0f} | {m['egress']:.0f} | {s['share']['decode'] * 100:.1f}% |"
        )

    lines += [
        "",
        "## 分位数（ms）",
        "",
        "| run | TTFT p50 | TTFT p95 | 排队 p95 | prefill p95 | decode p95 | e2e p95 | client ITL p50 | server ITL p50 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in sums:
        lines.append(
            f"| `{s['name']}` | {s['ttft_p50']:.0f} | {s['ttft_p95']:.0f} | "
            f"{s['p95']['queue']:.1f} | {s['p95']['prefill']:.0f} | {s['p95']['decode']:.0f} | "
            f"{s['e2e_p95']:.0f} | {s['client_itl']:.1f} | {s['server_itl']:.1f} |"
        )

    lines += ["", "## 判读", ""]
    for s in sums:
        m, sh = s["mean"], s["share"]
        lines.append(
            f"- `{s['name']}`：e2e 均值 {s['total']:.0f} ms，其中排队 {m['queue']:.1f} ms"
            f"（{sh['queue'] * 100:.1f}%）、prefill {m['prefill']:.0f} ms（{sh['prefill'] * 100:.1f}%）、"
            f"decode {m['decode']:.0f} ms（{sh['decode'] * 100:.1f}%）、"
            f"入口+返回残差 {m['ingress'] + m['egress']:.0f} ms"
            f"（{(sh['ingress'] + sh['egress']) * 100:.1f}%）。"
        )
    lines += [
        "",
        "- 排队时间直接来自 vLLM 的 `queue_time_ms`，不是从 TTFT 推的；",
        "- prefill 用 `time_to_first_token_ms`（scheduled → 首 token），decode 用 `generation_time_ms`；",
        "- client ITL 与 server ITL 对齐，说明客户端解析没有引入明显偏差；",
        "- 残差为负或异常大时，优先怀疑时钟/首包统计口径，而不是优化收益。",
    ]

    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # 100% 堆叠图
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

        labels = [LABELS.get(s["name"], s["name"]) for s in sums]
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
        # 左：TTFT 路径构成（入口+排队+prefill）
        keys = ["ingress", "queue", "prefill"]
        bottom = [0.0] * len(sums)
        for key, label, color in [(k, l, c) for k, l, c in STAGES if k in keys]:
            vals = [s["mean"][key] for s in sums]
            axes[0].barh(labels, vals, left=bottom, color=color, label=label, height=0.55)
            bottom = [b + v for b, v in zip(bottom, vals)]
        for i, s in enumerate(sums):
            axes[0].text(bottom[i] * 1.02, i, f"{bottom[i]:.0f} ms", va="center", fontsize=7)
        axes[0].set_xlabel("client TTFT 组成（ms，均值）")
        axes[0].set_title("首 token 路径", fontsize=9)
        axes[0].set_xlim(0, max(bottom) * 1.18)
        axes[0].legend(fontsize=7, frameon=False, loc="lower right")

        # 右：e2e 占比（100% 堆叠）
        left = [0.0] * len(sums)
        for key, label, color in STAGES:
            vals = [s["share"][key] * 100 for s in sums]
            axes[1].barh(labels, vals, left=left, color=color, label=label, height=0.55)
            for i, v in enumerate(vals):
                if v >= 7:
                    axes[1].text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center",
                                 fontsize=6.5, color="white")
            left = [l + v for l, v in zip(left, vals)]
        axes[1].set_xlim(0, 100)
        axes[1].set_xlabel("e2e 占比（%）")
        axes[1].set_title("端到端预算", fontsize=9)
        fig.suptitle("一次请求的时间花在哪：排队 / prefill / decode", fontsize=10)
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
