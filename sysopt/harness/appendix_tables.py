#!/usr/bin/env python
"""Generate appendix data tables (markdown) from raw runs / perf / nsys / bundles.

Usage:
  python harness/appendix_tables.py --out /data/zlc/tmp/appendix.md
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from analyze_runs import summarize
from e2b_summary import load_perf, fmt
from kernel_mix import classify

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
NSYS = ROOT / "results" / "nsys"
BUNDLES = ROOT / "results" / "bundles"
AI = ROOT / "results" / "ai"


def row(name, config, s, p=None):
    p = p or {}
    return (
        f"| `{name}` | {config} | {s['n']} | {s['hit_rate'] * 100:.2f}% | "
        f"{s['ttft_p50']:.1f} | {s['ttft_p95']:.1f} | {s['ttft_p99']:.1f} | "
        f"{s['itl_p50']:.1f} | {s['throughput']:.1f} | "
        f"{fmt(p.get('task_clock_s'))} | {fmt(p.get('page_faults'), 0)} | "
        f"{fmt(p.get('dtlb_misses'), 0)} | {fmt(p.get('cache_misses'), 0)} | "
        f"{s['preemptions']:.0f} | {s['offload_usage'] * 100:.1f}% |"
    )


def load_run(name):
    return summarize(RAW / f"{name}.jsonl", RAW / f"{name}_metrics.csv")



def mix_from_csv(prefix):
    path = NSYS / f"{prefix}_stats_cuda_gpu_kern_sum.csv"
    if not path.exists():
        return {}
    buckets = {"gemm": 0.0, "attention": 0.0, "kv": 0.0, "other": 0.0}
    total = 0.0
    for r in csv.DictReader(open(path, encoding="utf-8", errors="ignore")):
        try:
            ns = float(r["Total Time (ns)"])
        except (KeyError, ValueError):
            continue
        buckets[classify(r["Name"])] += ns
        total += ns
    return {k: v / total for k, v in buckets.items()} if total else {}


def nsys_from_bundle(name):
    path = BUNDLES / f"{name}.json"
    if not path.exists():
        return None
    return json.load(open(path, encoding="utf-8")).get("nsys")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/zlc/tmp/appendix.md")
    args = ap.parse_args()

    lines = ["## 附录 C 完整实验数据表", ""]
    lines += [
        "> 自动生成：`python harness/appendix_tables.py`。",
        "> 吞吐按请求窗口计算；`n` 为成功请求数；`n/a` 表示该运行未采集对应数据。",
        "",
        "### C.1 锚点与 GPU 交换实验",
        "",
        "| 运行 | 配置 | n | 命中 | TTFT p50 | p95 | p99 | ITL p50 | 吞吐 | EC CPU (s) | page-faults | dTLB | cache-misses | preempt | offload 峰值 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    anchors = [
        ("A1", "C2048 无 offload，GPU6，W16"),
        ("A2", "C1024+4G，GPU7，W8（锚点）"),
        ("A3_bound", "C1024+4G，GPU6，W8，NUMA bound"),
        ("A3_unbound", "C1024+4G，GPU7，W8，NUMA unbound"),
        ("A3x_bound", "C1024+4G，GPU7，W8，NUMA bound（交换）"),
        ("A3x_unbound", "C1024+4G，GPU6，W8，NUMA unbound（交换）"),
    ]
    for name, cfg in anchors:
        s = load_run(name)
        p = load_perf(RAW / f"{name}_perf.txt")
        lines.append(row(name, cfg, s, p))
    lines += [
        "",
        "> 注：A3 的 bound/unbound 两轮为双卡并行运行，perf 的 cache-misses 会受另一实例影响，",
        "> 不宜横向比较；时延结论以第二轮交换实验为准。",
    ]

    lines += [
        "",
        "### C.2 容量与存储层次（E3，固定 1024 个 GPU 块）",
        "",
        "| 运行 | CPU 层 | n | 命中 | p50 | p95 | p99 | ITL p50 | 吞吐 | EC CPU (s) | page-faults | dTLB | cache-misses | preempt | offload 峰值 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, cfg in [("E3_no_offload", "0 GiB"), ("E3_offload4g", "4 GiB（ARC, t=2）")]:
        s = load_run(name)
        p = load_perf(RAW / f"{name}_perf.txt")
        lines.append(row(name, cfg, s, p))

    lines += [
        "",
        "### C.3 主机与操作系统层（E1 / E2b）",
        "",
        "| 运行 | 配置 | n | 命中 | p50 | p95 | p99 | ITL p50 | 吞吐 | EC CPU (s) | page-faults | dTLB | cache-misses | preempt | offload 峰值 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    os_runs = [
        ("E1_local", "内存 node1（本地）"),
        ("E1_remote", "内存 node0（远端）"),
        ("E2b_clean", "无噪声，客户端绑核"),
        ("E2b_contended", "噪声打服务核，客户端绑核"),
        ("E2b_isolated_unpinned", "不相交噪声，客户端未绑核"),
        ("E2b_isolated_pinned", "不相交噪声，客户端绑核"),
    ]
    for name, cfg in os_runs:
        s = load_run(name)
        p = load_perf(RAW / f"{name}_perf.txt")
        lines.append(row(name, cfg, s, p))

    lines += [
        "",
        "### C.4 nsys 窗口汇总",
        "",
        "| 窗口 | 时长 (s) | kernel 数 | kernel 时间 (s) | GPU 利用率 | memcpy (ms) | memcpy 占比 | GEMM | attention | KV | other |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label in [("S3_NSYS1", "S3 稳态（NSYS1）"), ("S1_prefill", "S1 prefill"),
                        ("S2_decode", "S2 decode"), ("S4_drift", "S4 drift")]:
        ns = nsys_from_bundle(name)
        if not ns:
            continue
        mix = mix_from_csv(name.split("_", 1)[1] if name.startswith("S3_") else name) or (ns.get("kernel_mix") or {})
        lines.append(
            f"| {label} | {ns['window_s']:.1f} | {ns['kernel_count']:,} | {ns['kernel_time_s']:.1f} | "
            f"{ns['gpu_busy_ratio'] * 100:.1f}% | {ns['memcpy_time_s'] * 1000:.1f} | "
            f"{ns['memcpy_ratio'] * 100:.3f}% | {mix.get('gemm', 0) * 100:.1f}% | "
            f"{mix.get('attention', 0) * 100:.1f}% | {mix.get('kv', 0) * 100:.1f}% | "
            f"{mix.get('other', 0) * 100:.1f}% |"
        )

    ncu = json.load(open(BUNDLES / "S3_NSYS1.json", encoding="utf-8")).get("ncu") or {}
    if ncu:
        lines += [
            "",
            "### C.5 ncu kernel 微基准",
            "",
            "| kernel | 时长 | SM | DRAM | occupancy | 寄存器 | waves |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for key, label in [("gemm", "256x128 GEMM"), ("flash", "flash_fwd_splitkv"),
                           ("kv_write", "reshape_and_cache")]:
            k = ncu.get(key)
            if not k:
                continue
            dur = f"{k['duration_us'] / 1000:.2f} ms" if k["duration_us"] >= 1000 else f"{k['duration_us']:.2f} µs"
            lines.append(
                f"| {label} | {dur} | {k['sm_pct']:.1f}% | {k['dram_pct']:.1f}% | "
                f"{k['occ_pct']:.2f}% | {k['regs']} | {k['waves']:.2f} |"
            )

    lines += [
        "",
        "### C.6 场景与生命周期运行",
        "",
        "| 运行 | prompt 均值 | 输出均值 | n | 命中 | p50 | p95 | p99 | ITL p50 | 吞吐 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    scen = [
        ("S1_prefill", "3000-token prompt"), ("S2_decode", "512-token 输出"),
        ("S4_drift", "wildchat drift"), ("L_S3_offload", "M2, C1024+4G"),
        ("L_S3_nooffload", "M2, C1024 无 offload"), ("L_S1_prefill", "S1 生命周期"),
        ("L_S2_decode", "S2 生命周期"), ("L_S4_drift", "S4 生命周期"),
    ]
    for name, label in scen:
        if not (RAW / f"{name}.jsonl").exists():
            continue
        s = load_run(name)
        b = json.load(open(BUNDLES / f"{name}.json", encoding="utf-8")) if (BUNDLES / f"{name}.json").exists() else None
        if b:
            pm = f"{b['workload']['prompt_mean']:.0f}"
            cm = f"{b['workload']['completion_mean']:.1f}"
        else:
            rows = [json.loads(l) for l in open(RAW / f"{name}.jsonl", encoding="utf-8") if l.strip()]
            ok = [r for r in rows if not r.get("error")]
            pm = f"{sum(r.get('prompt_tokens', 0) for r in ok) / len(ok):.0f}"
            cm = f"{sum(r.get('completion_tokens', 0) for r in ok) / len(ok):.1f}"
        lines.append(
            f"| `{name}`（{label}） | {pm} | {cm} | {s['n']} | {s['hit_rate'] * 100:.2f}% | "
            f"{s['ttft_p50']:.1f} | {s['ttft_p95']:.1f} | {s['ttft_p99']:.1f} | "
            f"{s['itl_p50']:.1f} | {s['throughput']:.1f} |"
        )

    lines += [
        "",
        "### C.7 AI 诊断评估（10 个有效样例）",
        "",
        "| 样例 | ground truth | 规则 top-1 | 规则置信 | LLM top-1 | LLM 置信 | 规则正确 | LLM 正确 |",
        "| --- | --- | --- | ---: | --- | ---: | :---: | :---: |",
    ]
    for bp in sorted(BUNDLES.glob("*.json")):
        b = json.load(open(bp, encoding="utf-8"))
        name = b["run_id"]
        validity = b.get("validity", {})
        if validity.get("status") == "invalid":
            continue
        rp, lp = AI / f"{name}_rule.json", AI / f"{name}_llm.json"
        if not (rp.exists() and lp.exists()):
            continue
        r = json.load(open(rp, encoding="utf-8"))["top_bottlenecks"][0]
        l = json.load(open(lp, encoding="utf-8"))["top_bottlenecks"][0]
        gt = set(b.get("ground_truth", []))
        ok_r = "✓" if r["label"] in gt else "✗"
        ok_l = "✓" if l["label"] in gt else "✗"
        lines.append(
            f"| `{name}` | {', '.join(sorted(gt))} | {r['label']} | {r['confidence']:.2f} | "
            f"{l['label']} | {l.get('confidence', 0):.2f} | {ok_r} | {ok_l} |"
        )

    lines += [
        "",
        "完整文件清单与 sha256 见 `results/reports/data_manifest.md`；",
        "环境版本见 `results/env_manifest.json`。",
        "",
    ]

    out = Path(args.out)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
