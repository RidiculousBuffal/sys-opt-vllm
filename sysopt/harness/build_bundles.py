#!/usr/bin/env python
"""Build profile_bundle.json from replay JSONL + metrics CSV + perf/numastat/nsys.

Usage:
  python harness/build_bundles.py --out-dir results/bundles
"""
from __future__ import annotations

import csv
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    i = min(len(v) - 1, max(0, int(round((len(v) - 1) * p))))
    return v[i]


def load_run(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    ok = [r for r in rows if not r.get("error")]
    ttft = [r["ttft_ms"] for r in ok if isinstance(r.get("ttft_ms"), (int, float))]
    itl = [r["itl_mean_ms"] for r in ok if isinstance(r.get("itl_mean_ms"), (int, float))]
    comp = sum(r.get("completion_tokens", 0) for r in ok)
    prompt = sum(r.get("prompt_tokens", 0) for r in ok)
    cached = sum(r.get("cached_tokens", 0) for r in ok)
    t0 = min(r.get("t_start", 0) for r in ok)
    t1 = max(r.get("t_end", 0) for r in ok)
    wall = t1 - t0
    return {
        "requests": len(ok),
        "sessions": len({r.get("session_id") for r in ok}),
        "prompt_mean": st.mean([r.get("prompt_tokens", 0) for r in ok]) if ok else 0,
        "prompt_p90": pct([r.get("prompt_tokens", 0) for r in ok], 0.90),
        "completion_mean": st.mean([r.get("completion_tokens", 0) for r in ok]) if ok else 0,
        "hit_rate": cached / prompt if prompt else float("nan"),
        "zero_hit": sum(1 for r in ok if r.get("cached_tokens", 0) == 0),
        "zero_hit_ratio": (sum(1 for r in ok if r.get("cached_tokens", 0) == 0) / len(ok)) if ok else float("nan"),
        "ttft_p50": pct(ttft, 0.50),
        "ttft_p95": pct(ttft, 0.95),
        "ttft_p99": pct(ttft, 0.99),
        "ttft_mean": st.mean(ttft) if ttft else float("nan"),
        "itl_p50": pct(itl, 0.50),
        "throughput": comp / wall if wall > 0 else float("nan"),
        "wall_s": wall,
    }


def load_metrics(path):
    if not path or not Path(path).exists():
        return {}
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        return {}
    out = {}
    for key in ("vllm:num_preemptions_total", "vllm:kv_offload_cpu_cache_usage_perc"):
        vals = []
        for r in rows:
            try:
                vals.append(float(r.get(key, 0) or 0))
            except ValueError:
                pass
        if vals:
            out[key] = max(vals)
    return {
        "preemptions": out.get("vllm:num_preemptions_total", 0),
        "offload_usage": out.get("vllm:kv_offload_cpu_cache_usage_perc", 0),
    }


def load_perf(path):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    def grab(pat):
        m = re.search(pat, text)
        return float(m.group(1).replace(",", "")) if m else None
    task_ms = grab(r"([\d,.]+)\s+msec\s+task-clock")
    elapsed = grab(r"([\d,.]+)\s+seconds time elapsed")
    out = {
        "task_clock_s": task_ms / 1000 if task_ms else None,
        "cpu_util": (task_ms / 1000 / elapsed) if task_ms and elapsed else None,
        "cycles": grab(r"([\d,]+)\s+cycles"),
        "instructions": grab(r"([\d,]+)\s+instructions"),
        "ipc": grab(r"([\d.]+)\s+insn per cycle"),
        "cache_misses": grab(r"([\d,]+)\s+cache-misses"),
        "dtlb_misses": grab(r"([\d,]+)\s+dTLB-load-misses"),
        "page_faults": grab(r"([\d,]+)\s+page-faults"),
        "context_switches": grab(r"([\d,]+)\s+context-switches"),
        "cpu_migrations": grab(r"([\d,]+)\s+cpu-migrations"),
    }
    return {k: v for k, v in out.items() if v is not None}


def load_numastat(path, gpu_node=1):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"Total\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", text)
    if not m:
        return {}
    n0, n1, total = map(float, m.groups())
    remote = n0 if gpu_node == 1 else n1
    return {
        "node0_mb": n0, "node1_mb": n1, "total_mb": total,
        "remote_pct": remote / total if total else None,
    }


def _classify_kernel(name):
    n = name.lower()
    if "reshape_and_cache" in n or "kv_cache" in n or "cache_update" in n:
        return "kv"
    if "flash" in n or "attention" in n or "fmha" in n:
        return "attention"
    if "gemm" in n or "cutlass" in n or "cublas" in n or "splitkreduce" in n:
        return "gemm"
    return "other"


def _kernel_span_s(sqlite_path):
    """GPU 活动跨度 = 首 kernel start 到末 kernel end（比请求窗口更贴近 nsys 采集区间）。"""
    if not sqlite_path.exists():
        return None
    import sqlite3
    try:
        con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        row = con.execute(
            "SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchone()
        con.close()
        if row and row[0] is not None:
            return (row[1] - row[0]) / 1e9
    except Exception:
        return None
    return None


def load_nsys_csv(prefix, window_s):
    """Aggregate results/nsys/<prefix>_stats_*.csv into a bundle-friendly dict."""
    base = ROOT / "results" / "nsys"
    kern_path = base / f"{prefix}_stats_cuda_gpu_kern_sum.csv"
    mem_path = base / f"{prefix}_stats_cuda_gpu_mem_time_sum.csv"
    if not kern_path.exists():
        return None

    rows = []
    for r in csv.DictReader(open(kern_path, encoding="utf-8", errors="ignore")):
        try:
            rows.append({
                "name": r["Name"],
                "pct": float(r["Time (%)"]),
                "ns": float(r["Total Time (ns)"]),
                "inst": int(float(r["Instances"])),
            })
        except (KeyError, ValueError):
            continue
    if not rows:
        return None

    total_ns = sum(r["ns"] for r in rows)
    buckets = {"gemm": 0.0, "attention": 0.0, "kv": 0.0, "other": 0.0}
    for r in rows:
        buckets[_classify_kernel(r["name"])] += r["ns"]

    mem_ns = 0.0
    if mem_path.exists():
        for r in csv.DictReader(open(mem_path, encoding="utf-8", errors="ignore")):
            try:
                mem_ns += float(r["Total Time (ns)"])
            except (KeyError, ValueError):
                pass

    top = sorted(rows, key=lambda r: -r["ns"])[:5]
    span = _kernel_span_s(base / f"{prefix}.sqlite") or window_s
    return {
        "window_s": round(span, 2),
        "kernel_count": sum(r["inst"] for r in rows),
        "kernel_time_s": round(total_ns / 1e9, 3),
        "gpu_busy_ratio": round(min(1.0, total_ns / 1e9 / span), 4) if span else None,
        "memcpy_time_s": round(mem_ns / 1e9, 6),
        "memcpy_ratio": round(mem_ns / total_ns, 6) if total_ns else None,
        "kernel_mix": {k: round(v / total_ns, 4) for k, v in buckets.items()},
        "top_kernels": [
            {"name": r["name"][:80], "pct": r["pct"], "calls": r["inst"],
             "avg_us": round(r["ns"] / r["inst"] / 1e3, 1)}
            for r in top
        ],
    }


NSYS = {
    "window_s": 63.57,
    "kernel_count": 945723,
    "kernel_time_s": 62.59,
    "gpu_busy_ratio": 0.985,
    "memcpy_time_s": 0.0288,
    "memcpy_ratio": 0.00046,
    "top_kernels": [
        {"name": "cutlass bf16 256x64 GEMM", "pct": 35.8, "calls": 62440, "avg_us": 358.9},
        {"name": "ampere bf16 64x64 sliced1x2", "pct": 14.7, "calls": 52332, "avg_us": 175.4},
        {"name": "cutlass bf16 256x128 GEMM", "pct": 14.4, "calls": 4452, "avg_us": 2030.0},
        {"name": "flash_fwd_splitkv", "pct": 6.5, "calls": 66808, "avg_us": 48.0},
        {"name": "reshape_and_cache_flash", "pct": 0.3, "calls": 66808, "avg_us": 2.4},
    ],
    "cuda_api": {"cudaEventSynchronize_pct": 85.0, "cudaGraphLaunch_pct": 7.6},
    "osrt": {"epoll_wait_pct": 34.6, "pthread_cond_timedwait_pct": 31.4, "poll_pct": 13.2},
}

NCU = {
    "gemm": {"name": "ampere_bf16_s16816gemm_256x128", "duration_us": 5080,
             "sm_pct": 45.6, "mem_pct": 30.5, "dram_pct": 13.4,
             "l1_pct": 18.2, "l2_pct": 30.5, "occ_pct": 16.67,
             "regs": 222, "waves": 14.05},
    "flash": {"name": "flash_fwd_splitkv", "duration_us": 56.45,
              "sm_pct": 32.8, "mem_pct": 30.4, "dram_pct": 5.4,
              "l1_pct": 33.0, "l2_pct": 4.1, "occ_pct": 15.95,
              "regs": 178, "waves": 6.24},
    "kv_write": {"name": "reshape_and_cache_flash", "duration_us": 3.81,
                 "sm_pct": 6.4, "mem_pct": 3.7, "dram_pct": 0.9,
                 "occ_pct": 86.7, "regs": 40, "waves": 1.04},
}

RUNS = [
    dict(name="S2_A1", run="A1.jsonl", metrics="A1_metrics.csv",
         scenario="S2", ground_truth=["decode-memory-bandwidth", "gpu-compute"],
         config="M2 C2048 LRU W16, no offload", gpu=6),
    dict(name="S3_A2", run="A2.jsonl", metrics="A2_metrics.csv",
         scenario="S3", ground_truth=["kv-capacity/eviction", "gpu-compute"],
         config="M2 C1024+4G t2 ARC W8", gpu=7, nsys=NSYS),
    dict(name="S3_E1_local", run="E1_local.jsonl", metrics="E1_local_metrics.csv",
         perf="E1_local_perf.txt", numastat="E1_local_numastat.txt",
         scenario="S3", ground_truth=["kv-capacity/eviction", "gpu-compute"],
         config="M2 C1024+4G t2 ARC W8, mem local node1", gpu=6, nsys=NSYS),
    dict(name="S3_E1_remote", run="E1_remote.jsonl", metrics="E1_remote_metrics.csv",
         perf="E1_remote_perf.txt", numastat="E1_remote_numastat.txt",
         scenario="S3", ground_truth=["gpu-compute", "kv-capacity/eviction"],
         config="M2 C1024+4G t2 ARC W8, mem remote node0", gpu=6, nsys=NSYS),
    dict(name="S5_E2_clean", run="E2_clean.jsonl", metrics="E2_clean_metrics.csv",
         perf="E2_clean_perf.txt",
         scenario="S5", ground_truth=["gpu-compute"], config="8-core cpuset, no noise", gpu=6, nsys=NSYS),
    dict(name="S5_E2_contended", run="E2_contended.jsonl", metrics="E2_contended_metrics.csv",
         perf="E2_contended_perf.txt",
         scenario="S5", ground_truth=["gpu-compute"], config="8-core cpuset, 8 busy loops on same cores", gpu=6, nsys=NSYS),
    dict(name="S5_E2_isolated", run="E2_isolated.jsonl", metrics="E2_isolated_metrics.csv",
         perf="E2_isolated_perf.txt",
         scenario="S5", ground_truth=["gpu-compute"], config="8-core cpuset, 24 busy loops on disjoint cores", gpu=6, nsys=NSYS,
         validity={"status": "invalid",
                   "reason": "E2b 未能复现该臂的 80.5% 命中率/364.7s wall；未绑核对照仍为 84.87%/333.9s。",
                   "client_isolated": False,
                   "reproduced": False}),
    dict(name="S3_NSYS1", run="NSYS1.jsonl", metrics="NSYS1_metrics.csv",
         scenario="S3", ground_truth=["kv-capacity/eviction", "gpu-compute"],
         config="M2 C1024+4G t2 ARC W8, nsys window", gpu=6, nsys=NSYS, ncu=NCU),
    dict(name="S1_prefill", run="S1_prefill.jsonl", metrics="S1_prefill_metrics.csv",
         scenario="S1", ground_truth=["prefill-compute", "gpu-compute"],
         config="M2 C1024+4G t2 ARC W8, 3000-token prompts, 32 out", gpu=6,
         nsys_csv="S1_prefill"),
    dict(name="S2_decode", run="S2_decode.jsonl", metrics="S2_decode_metrics.csv",
         scenario="S2", ground_truth=["decode-memory-bandwidth", "gpu-compute"],
         config="M2 C1024+4G t2 ARC W8, 48-token prompts, 512 out", gpu=6,
         nsys_csv="S2_decode"),
    dict(name="S4_drift", run="S4_drift.jsonl", metrics="S4_drift_metrics.csv",
         scenario="S4", ground_truth=["kv-capacity/eviction", "gpu-compute"],
         config="M2 C1024+4G t2 ARC W8, wildchat drift 8 epochs", gpu=6,
         nsys_csv="S4_drift"),
]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "bundles"))
    args = ap.parse_args()
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    for spec in RUNS:
        m = load_run(RAW / spec["run"])
        extra_metrics = load_metrics(RAW / spec.get("metrics", ""))
        bundle = {
            "run_id": spec["name"],
            "scenario": spec["scenario"],
            "ground_truth": spec["ground_truth"],
            "config": spec["config"],
            "env": {"vllm": "0.34.1.dev0", "torch": "2.11.0+cu128", "gpu": "RTX3090", "gpu_index": spec["gpu"]},
            "workload": {k: m[k] for k in ("requests", "sessions", "prompt_mean", "prompt_p90", "completion_mean")},
            "metrics": {**{k: m[k] for k in ("hit_rate", "ttft_p50", "ttft_p95", "ttft_p99", "ttft_mean", "itl_p50", "throughput", "zero_hit", "zero_hit_ratio")},
                        **extra_metrics},
        }
        if spec.get("perf"):
            bundle["perf"] = load_perf(RAW / spec["perf"])
        if spec.get("numastat"):
            bundle["numa"] = load_numastat(RAW / spec["numastat"], spec.get("gpu_node", 1))
        if spec.get("nsys"):
            bundle["nsys"] = spec["nsys"]
        if spec.get("nsys_csv"):
            nsys = load_nsys_csv(spec["nsys_csv"], m["wall_s"])
            if nsys:
                bundle["nsys"] = nsys
        if spec.get("ncu"):
            bundle["ncu"] = spec["ncu"]
        bundle["validity"] = spec.get("validity", {"status": "valid"})

        ev = []
        for k, v in bundle["metrics"].items():
            ev.append({"id": f"metrics.{k}", "value": v, "source": "client.jsonl"})
        for k, v in bundle.get("perf", {}).items():
            ev.append({"id": f"perf.{k}", "value": v, "source": "perf stat"})
        for k, v in bundle.get("numa", {}).items():
            ev.append({"id": f"numa.{k}", "value": v, "source": "numastat"})
        if "nsys" in bundle:
            ev += [
                {"id": "nsys.gpu_busy_ratio", "value": bundle["nsys"]["gpu_busy_ratio"], "source": "nsys stats"},
                {"id": "nsys.memcpy_ratio", "value": bundle["nsys"]["memcpy_ratio"], "source": "nsys stats"},
            ]
            for k, v in (bundle["nsys"].get("kernel_mix") or {}).items():
                ev.append({"id": f"nsys.kernel_mix.{k}", "value": v, "source": "nsys stats"})
        bundle["evidence"] = ev
        path = outdir / f"{spec['name']}.json"
        path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
        print("->", path)


if __name__ == "__main__":
    main()
