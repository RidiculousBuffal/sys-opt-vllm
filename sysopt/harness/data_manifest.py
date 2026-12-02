#!/usr/bin/env python
"""Generate results/reports/data_manifest.md: every run, its config, key metrics, files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
NB = ROOT / "results" / "nsys"
NC = ROOT / "results" / "ncu"

CONFIG = {
    "A1": "M2 C2048 无 offload LRU W16, GPU6",
    "A2": "M2 C1024+4G t2 ARC W8, GPU7",
    "A3_bound": "A2 NUMA bound, GPU6（第一轮）",
    "A3_unbound": "A2 NUMA unbound, GPU7（第一轮）",
    "A3x_bound": "A2 NUMA bound, GPU7（交换）",
    "A3x_unbound": "A2 NUMA unbound, GPU6（交换）",
    "E1_local": "C1024+4G, 内存 node1, GPU6",
    "E1_remote": "C1024+4G, 内存 node0, GPU6",
    "E2_clean": "C1024+4G, 无噪声（旧版, 客户端未绑核）",
    "E2_contended": "C1024+4G, 噪声打服务核（旧版）",
    "E2_isolated": "C1024+4G, 噪声打不相交核（旧版, 已证伪）",
    "E2b_clean": "C1024+4G, 无噪声, 客户端绑核",
    "E2b_contended": "C1024+4G, 噪声打服务核, 客户端绑核",
    "E2b_isolated_unpinned": "C1024+4G, 不相交噪声, 客户端未绑核",
    "E2b_isolated_pinned": "C1024+4G, 不相交噪声, 客户端绑核",
    "E3_no_offload": "C1024 无 offload, GPU6",
    "E3_offload4g": "C1024+4G t2 ARC, GPU6",
    "NSYS1": "C1024+4G t2 ARC W8, nsys 窗口",
    "S1_prefill": "3000-token prompt, 32 out",
    "S2_decode": "77-token prompt, 512 out",
    "S4_drift": "wildchat drift, 8 epochs, 1582 轮",
    "L_S3_offload": "M2 C1024+4G, 生命周期采样",
    "L_S3_nooffload": "M2 C1024 无 offload, 生命周期采样",
    "L_S1_prefill": "3000-token prompt, 生命周期采样",
    "L_S2_decode": "512 out, 生命周期采样",
    "L_S4_drift": "wildchat drift, 生命周期采样",
    "R_tight_rr_67": "双实例 C768+1G, session_rr, GPU6/7",
    "R_tight_prefix_67": "双实例 C768+1G, prefix, GPU6/7",
    "R_tight_rr_76": "双实例 C768+1G, session_rr, GPU7/6",
    "R_tight_prefix_76": "双实例 C768+1G, prefix, GPU7/6",
    "R_loose_rr_67": "双实例 C1024+4G, session_rr, GPU6/7",
    "R_loose_prefix_67": "双实例 C1024+4G, prefix, GPU6/7",
    "P_tp2_c1": "Qwen3-14B TP=2, 并发1, GPU6/7",
    "P_tp2_c2": "Qwen3-14B TP=2, 并发2, GPU6/7",
    "P_tp2_c4": "Qwen3-14B TP=2, 并发4, GPU6/7",
    "P_tp2_c8": "Qwen3-14B TP=2, 并发8, GPU6/7",
    "P_tp2_c16": "Qwen3-14B TP=2, 并发16, GPU6/7",
    "P_pp2_c1": "Qwen3-14B PP=2, 并发1, GPU6/7",
    "P_pp2_c2": "Qwen3-14B PP=2, 并发2, GPU6/7",
    "P_pp2_c4": "Qwen3-14B PP=2, 并发4, GPU6/7",
    "P_pp2_c8": "Qwen3-14B PP=2, 并发8, GPU6/7",
    "P_pp2_c16": "Qwen3-14B PP=2, 并发16, GPU6/7",
}


def sha8(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(round((len(v) - 1) * p)))]


def summarize(path: Path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if not r.get("error")]
    ttft = [r["ttft_ms"] for r in ok if isinstance(r.get("ttft_ms"), (int, float))]
    prompt = sum(r.get("prompt_tokens", 0) for r in ok)
    cached = sum(r.get("cached_tokens", 0) for r in ok)
    comp = sum(r.get("completion_tokens", 0) for r in ok)
    t0 = min(r["t_start"] for r in ok)
    t1 = max(r["t_end"] for r in ok)
    return {
        "n": len(ok), "hit": cached / prompt if prompt else float("nan"),
        "p50": pct(ttft, 0.5), "p95": pct(ttft, 0.95),
        "thr": comp / (t1 - t0) if t1 > t0 else float("nan"),
    }


def main():
    lines = [
        "# 数据清单（data manifest）",
        "",
        "> 自动生成：`python harness/data_manifest.py`",
        "> 每个 run 的原始请求级数据在 `results/raw/`，sha256 取前 12 位。",
        "",
        "| run | 配置 | 请求 | hit | p50 | p95 | 吞吐 | 文件 | sha256 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for p in sorted(RAW.glob("*.jsonl")):
        name = p.stem
        if name == "E2_noise":
            continue
        s = summarize(p)
        lines.append(
            f"| `{name}` | {CONFIG.get(name, '')} | {s['n']} | {s['hit'] * 100:.2f}% | "
            f"{s['p50']:.1f} | {s['p95']:.1f} | {s['thr']:.1f} | "
            f"`raw/{p.name}` | `{sha8(p)}` |"
        )

    lines += ["", "## nsys / ncu 原始文件", ""]
    for p in sorted(NB.glob("*.nsys-rep")):
        lines.append(f"- `nsys/{p.name}` — {p.stat().st_size / 1e6:.0f} MB")
    for p in sorted(NC.glob("*.ncu-rep")):
        lines.append(f"- `ncu/{p.name}` — {p.stat().st_size / 1e6:.0f} MB")

    lines += ["", "## 汇总报告", ""]
    for p in sorted((ROOT / "results" / "reports").glob("*.md")):
        lines.append(f"- `reports/{p.name}`")
    for p in sorted((ROOT / "report").glob("*.md")):
        lines.append(f"- `report/{p.name}`")

    out = ROOT / "results" / "reports" / "data_manifest.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
