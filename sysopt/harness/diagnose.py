#!/usr/bin/env python
"""Rule-based + optional DeepSeek diagnosis for profile_bundle.json.

Usage:
  python harness/diagnose.py --bundle results/bundles/S3_NSYS1.json --planner rule
  python harness/diagnose.py --bundle ... --planner llm
  python harness/diagnose.py --bundle ... --planner hybrid
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = [
    "prefill-compute", "decode-memory-bandwidth", "kv-capacity/eviction",
    "offload-pcie", "cpu-scheduling", "numa-remote", "kernel-launch-gap",
    "routing/imbalance", "cgroup-throttle", "gpu-compute",
]

SCHEMA = {
    "type": "object",
    "properties": {
        "top_bottlenecks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "enum": LABELS},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
                "required": ["label", "confidence", "evidence_ids", "reason"],
            },
        },
        "recommended_actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "params": {"type": "object"},
                    "expected_effect": {"type": "string"},
                    "verify": {"type": "string"},
                },
                "required": ["action", "expected_effect", "verify"],
            },
        },
        "uncertainties": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["top_bottlenecks", "recommended_actions", "uncertainties"],
}


def clamp(x):
    return max(0.0, min(1.0, x))


def rule_diagnose(b):
    m = b.get("metrics", {})
    p = b.get("perf", {})
    n = b.get("nsys", {})
    numa = b.get("numa", {})
    w = b.get("workload", {})

    hit = m.get("hit_rate", 1.0)
    zero = m.get("zero_hit_ratio", 0.0)
    offload = m.get("offload_usage", 0.0)
    gpu_busy = n.get("gpu_busy_ratio")
    memcpy_ratio = n.get("memcpy_ratio")
    cpu_util = p.get("cpu_util")
    remote = numa.get("remote_pct")
    pf = p.get("page_faults") or 0
    prompt_mean = w.get("prompt_mean") or 0
    completion_mean = w.get("completion_mean") or 0
    ttft50 = m.get("ttft_p50") or 0
    itl50 = m.get("itl_p50") or 0

    scores = {}
    ev = {}

    # GPU compute / steady-state GPU-bound
    if gpu_busy is not None and gpu_busy > 0.9:
        s = 0.95
        e = ["nsys.gpu_busy_ratio"]
    elif cpu_util is not None and cpu_util < 0.4 and ttft50 > 100:
        s = 0.6
        e = ["perf.cpu_util", "metrics.ttft_p50"]
    else:
        s = 0.3
        e = ["metrics.ttft_p50"]
    scores["gpu-compute"] = clamp(s)
    ev["gpu-compute"] = e

    # KV capacity / eviction
    # 只看命中率会误判：短 prompt 场景命中率低，但绝对重算量很小，不是杠杆。
    # 用“未命中 prompt token 总量”做materiality check（默认阈值 5 万 token）。
    s = 0.2
    e = ["metrics.hit_rate"]
    prompt_total = prompt_mean * (w.get("requests") or 0)
    miss_tokens = prompt_total * (1 - hit)
    material = miss_tokens >= 50_000
    if hit < 0.9 and material:
        s = 0.75 + min(0.2, (0.9 - hit) * 1.5)
    elif hit < 0.9:
        s = min(s, 0.35)
        e.append("workload.prompt_mean")
        e.append("workload.requests")
    if zero > 0.05:
        s += 0.05
        e.append("metrics.zero_hit_ratio")
    if offload > 0.5:
        s += 0.05
        e.append("metrics.offload_usage")
    scores["kv-capacity/eviction"] = clamp(s)
    ev["kv-capacity/eviction"] = e

    # Offload PCIe
    s = 0.05
    e = ["metrics.offload_usage"]
    if memcpy_ratio is not None and memcpy_ratio > 0.05:
        s = 0.85
        e = ["nsys.memcpy_ratio", "metrics.offload_usage"]
    elif offload > 0.8:
        s = 0.8
        e = ["metrics.offload_usage"]
    scores["offload-pcie"] = clamp(s)
    ev["offload-pcie"] = e

    # CPU scheduling
    s = 0.3
    e = ["perf.cpu_util"]
    if cpu_util is not None:
        if cpu_util > 0.5:
            s = 0.8
            e += ["perf.context_switches", "perf.cpu_migrations"]
        elif cpu_util < 0.4:
            s = 0.05
    scores["cpu-scheduling"] = clamp(s)
    ev["cpu-scheduling"] = e

    # NUMA remote
    s = 0.05
    e = ["numa.remote_pct"]
    if remote is not None and remote > 0.5:
        s = 0.65 if pf > 10000 else 0.35
        e.append("perf.page_faults")
    scores["numa-remote"] = clamp(s)
    ev["numa-remote"] = e

    # Prefill
    s = 0.7 if (prompt_mean > 1200 and ttft50 > 150) else 0.2
    scores["prefill-compute"] = clamp(s)
    ev["prefill-compute"] = ["workload.prompt_mean", "metrics.ttft_p50"]

    # Decode
    s = 0.6 if (completion_mean > 64 and itl50 > 20) else 0.2
    scores["decode-memory-bandwidth"] = clamp(s)
    ev["decode-memory-bandwidth"] = ["workload.completion_mean", "metrics.itl_p50"]

    # Kernel launch gap
    s = 0.7 if (gpu_busy is not None and gpu_busy < 0.9) else 0.05
    scores["kernel-launch-gap"] = clamp(s)
    ev["kernel-launch-gap"] = ["nsys.gpu_busy_ratio"]

    scores["routing/imbalance"] = 0.0
    ev["routing/imbalance"] = []
    scores["cgroup-throttle"] = 0.0
    ev["cgroup-throttle"] = []

    top = sorted(scores.items(), key=lambda kv: -kv[1])[:3]

    def pp(x):
        return f"{x:.1%}" if isinstance(x, (int, float)) and x == x else "n/a"

    def nn(x, d=0):
        return f"{x:.{d}f}" if isinstance(x, (int, float)) and x == x else "n/a"

    reasons = {
        "gpu-compute": f"GPU busy {pp(gpu_busy)}; the steady-state bottleneck is GPU kernels (GEMM/attention), not host memory or policy overhead.",
        "kv-capacity/eviction": f"Hit rate {pp(hit)}, zero-hit {pp(zero)}, missed prefill ≈ {nn(miss_tokens/1e6, 2)}M tokens; misses cause prefill recompute, so capacity/admission is the avoidable cost.",
        "offload-pcie": f"Offload/memcpy ratio {nn(memcpy_ratio, 4)}; data movement is on the critical path.",
        "cpu-scheduling": f"EngineCore CPU util {nn(cpu_util, 3)}; CPU scheduling/contention is plausible.",
        "numa-remote": f"Remote memory {pp(remote)}, page-faults {nn(pf)}; NUMA placement may matter.",
        "prefill-compute": f"Prompt mean {nn(prompt_mean)} tokens, TTFT p50 {nn(ttft50)} ms; prefill dominates.",
        "decode-memory-bandwidth": f"Completion mean {nn(completion_mean)}, ITL p50 {nn(itl50)} ms; decode dominates.",
        "kernel-launch-gap": f"GPU busy {pp(gpu_busy)}; gaps suggest launch/scheduling overhead.",
    }
    result = {
        "top_bottlenecks": [
            {"label": k, "confidence": round(v, 2), "evidence_ids": ev[k],
             "reason": reasons.get(k, "")}
            for k, v in top
        ],
        "recommended_actions": actions_for(top, b),
        "uncertainties": [
            "Rule-based diagnosis is a heuristic; confirm with paired A/B.",
        ],
    }
    return result, scores


def actions_for(top, b):
    labels = [k for k, _ in top]
    acts = []
    if "gpu-compute" in labels:
        acts.append({"action": "optimize_gpu_kernels", "params": {},
                     "expected_effect": "reduce kernel time / increase MFU",
                     "verify": "ncu SpeedOfLight + paired TTFT A/B"})
    if "kv-capacity/eviction" in labels:
        acts.append({"action": "add_cpu_offload_or_blocks",
                     "params": {"cpu_gib": 4, "store_threshold": 2},
                     "expected_effect": "hit rate +3~6pp, p95 -5~10%",
                     "verify": "same-GPU paired A/B; num_preemptions=0"})
    if "offload-pcie" in labels:
        acts.append({"action": "raise_store_threshold", "params": {"threshold": 2},
                     "expected_effect": "offload bandwidth -30%",
                     "verify": "kv_offload_cpu_cache_usage_perc + memcpy ratio"})
    if "cpu-scheduling" in labels:
        acts.append({"action": "cpuset_isolate", "params": {"cpuset": "16-19,48-51"},
                     "expected_effect": "p95/p99 tail -5~10%",
                     "verify": "perf migrations + p99"})
    if "numa-remote" in labels:
        acts.append({"action": "membind_local", "params": {"membind": 1},
                     "expected_effect": "remote memory -; only helps if TTFT moves",
                     "verify": "same-GPU local vs remote A/B"})
    return acts


def extract_json(text):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in response")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def llm_diagnose(b, rule_result, model):
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                    base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                    timeout=120.0)
    # never leak the label / scenario to the model
    clean = {k: v for k, v in b.items() if k not in ("ground_truth", "scenario", "validity")}
    payload = {
        "bundle": clean,
        "rule_scores": rule_result["top_bottlenecks"],
        "instruction": (
            "You are an LLM serving performance engineer. Diagnose the dominant avoidable TTFT bottleneck. "
            "Use only evidence present in the bundle. If nsys.gpu_busy_ratio>0.9 and nsys.memcpy_ratio<0.01, "
            "the steady state is GPU-bound; do not blame CPU/NUMA just because they differ. "
            "If hit_rate<0.9 and zero_hit_ratio>0.03, capacity/admission is a real avoidable cost. "
            "Return JSON with top-3 bottlenecks, evidence_ids, and verification steps."
        ),
    }
    kwargs = dict(
        model=model,
        input=json.dumps(payload, ensure_ascii=False),
        max_output_tokens=1600,
        reasoning={"effort": "none"},
        stream=False,
    )
    try:
        resp = client.responses.create(text={"format": {"type": "json_schema", "name": "diagnosis", "schema": SCHEMA}}, **kwargs)
    except Exception:
        resp = client.responses.create(text={"format": {"type": "json_object"}}, **kwargs)
    text = "".join(
        part.text for item in resp.output if item.type == "message"
        for part in item.content if part.type == "output_text"
    )
    return extract_json(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", action="append", required=True)
    ap.add_argument("--planner", choices=["rule", "llm", "hybrid"], default="rule")
    ap.add_argument("--model", default=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "ai"))
    ap.add_argument("--require-valid", action="store_true",
                    help="跳过 validity.status=invalid 的 bundle（测量无效，不进入评估）")
    args = ap.parse_args()
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    for path in args.bundle:
        b = json.load(open(path, encoding="utf-8"))
        name = b["run_id"]
        validity = b.get("validity", {})
        invalid = validity.get("status") == "invalid"
        if invalid:
            print(f"\n[{name}] INVALID bundle: {validity.get('reason', '')}")
            if args.require_valid:
                print("  skipped (--require-valid)")
                continue
            print("  WARN: diagnosing a bundle flagged as invalid measurement")
        rule, scores = rule_diagnose(b)
        (outdir / f"{name}_rule.json").write_text(json.dumps(rule, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[{name}] rule top3:")
        for x in rule["top_bottlenecks"]:
            print(f"  {x['label']:<28} {x['confidence']:.2f}  {x['reason'][:90]}")
        print(f"  gt={b.get('ground_truth')}")

        if args.planner in ("llm", "hybrid"):
            try:
                llm = llm_diagnose(b, rule, args.model)
                (outdir / f"{name}_llm.json").write_text(json.dumps(llm, ensure_ascii=False, indent=2), encoding="utf-8")
                print("  llm top3:")
                for x in llm.get("top_bottlenecks", []):
                    print(f"    {x['label']:<28} {x.get('confidence', 0):.2f}")
            except Exception as e:
                print(f"  llm failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
