#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多轮会话压测客户端：W 路并发 + 每请求命中归因 + 1Hz 指标采样。

与 `vllm bench serve` 的区别：这里**同一会话串行、逐轮发送完整历史**，
因此会产生真实的会话内前缀复用（bench serve 只发单轮）。

用法：
  python tools/serve_client.py --workload data/wl_lmsys_m1.jsonl \
      --base-url http://127.0.0.1:8000/v1 --concurrency 16 --sessions 300 \
      --out data/run_m1.jsonl --metrics-csv data/run_m1_metrics.csv
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import time

import httpx


# ---------------------------------------------------------------- metrics
METRIC_KEYS = (
    "vllm:kv_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
    "vllm:num_preemptions_total",
    "vllm:iteration_tokens_total",
    "vllm:kv_offload_cpu_cache_usage_perc",
    "vllm:kv_offload_stores_skipped_total",
)


async def metrics_scraper(client: httpx.AsyncClient, base: str, path: str, stop: asyncio.Event):
    root = base.rsplit("/v1", 1)[0]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts", "elapsed_s", *METRIC_KEYS])
        t0 = time.perf_counter()
        while not stop.is_set():
            try:
                r = await client.get(f"{root}/metrics", timeout=10)
                vals = {k: 0.0 for k in METRIC_KEYS}
                for line in r.text.splitlines():
                    if line.startswith("#") or not line.strip():
                        continue
                    name = line.split("{", 1)[0].split(" ", 1)[0]
                    if name in vals:
                        try:
                            vals[name] += float(line.rsplit(" ", 1)[1])
                        except ValueError:
                            pass
                w.writerow([time.time(), round(time.perf_counter() - t0, 3),
                            *[vals[k] for k in METRIC_KEYS]])
                f.flush()
            except Exception:
                pass
            await asyncio.sleep(1.0)


# ---------------------------------------------------------------- one request
async def one_request(client: httpx.AsyncClient, base: str, model: str,
                      messages: list[dict], max_tokens: int, timeout: float,
                      no_think: bool = False):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if no_think:
        # Qwen3 默认输出 reasoning；关闭后 completion_tokens 才与 M2 的 128 上限可比
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    t0 = time.perf_counter()
    ttft = None
    last = None
    itls = []
    usage = {}
    n_chunks = 0
    per_req = None
    async with client.stream("POST", f"{base}/chat/completions", json=payload,
                             timeout=timeout) as resp:
        if resp.status_code != 200:
            body = (await resp.aread())[:300]
            raise RuntimeError(f"HTTP {resp.status_code}: {body!r}")
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            # 最后一个 usage chunk 里带服务端 per-request 阶段时间
            # （--enable-per-request-metrics 时才有）
            if obj.get("metrics"):
                per_req = obj["metrics"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = (now - t0) * 1000.0
                    else:
                        itls.append((now - last) * 1000.0)
                    last = now
                    n_chunks += 1
    e2e = (time.perf_counter() - t0) * 1000.0
    ptd = usage.get("prompt_tokens_details") or {}
    m = per_req or {}
    return {
        "ttft_ms": ttft,
        "e2e_ms": e2e,
        "itl_mean_ms": statistics.mean(itls) if itls else None,
        "itl_p95_ms": sorted(itls)[int(len(itls) * 0.95)] if itls else None,
        "n_chunks": n_chunks,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": ptd.get("cached_tokens"),
        # 服务端分阶段时间（ms）：queued→scheduled / scheduled→首 token / 首→末 token
        "queue_time_ms": m.get("queue_time_ms"),
        "server_ttft_ms": m.get("time_to_first_token_ms"),
        "generation_time_ms": m.get("generation_time_ms"),
        "server_itl_ms": m.get("mean_itl_ms"),
        "server_tps": m.get("tokens_per_second"),
    }


# ---------------------------------------------------------------- one session
async def run_session(client, base, model, sess, args, sem, out, lock, stats,
                      record=True, inst=0):
    async with sem:
        for turn in sess["turns"]:
            msgs = sess["messages"][: turn["end"]]
            rec = {"session_id": sess["session_id"], "turn": turn["end"],
                   "shared_prefix_id": sess.get("shared_prefix_id"),
                   "instance": inst,
                   "max_tokens": min(turn["out_len"], args.max_tokens_cap)}
            t_start = time.time()
            err = None
            for attempt in range(3):
                try:
                    r = await one_request(client, base, model, msgs,
                                          rec["max_tokens"], args.timeout,
                                          getattr(args, "no_think", False))
                    rec.update(r)
                    err = None
                    break
                except Exception as e:      # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"
                    await asyncio.sleep(0.5 * (attempt + 1))
            rec["error"] = err
            rec["t_start"] = t_start
            rec["t_end"] = time.time()
            stats["n"] += 1
            if err:
                stats["errors"] += 1
            if record:
                async with lock:
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()


async def main_async(args):
    sessions = []
    with open(args.workload, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                sessions.append(json.loads(line))
    if args.sessions and args.sessions < len(sessions):
        sessions = sessions[: args.sessions]

    urls = ([u.strip() for u in args.base_urls.split(",") if u.strip()]
            if args.base_urls else [args.base_url])

    def url_for(idx: int, sess: dict):
        if len(urls) == 1:
            return urls[0], 0
        if args.route == "prefix":
            pid = sess.get("shared_prefix_id")
            k = (pid if pid is not None else 0) % len(urls)
            return urls[k], k
        k = idx % len(urls)
        return urls[k], k

    limits = httpx.Limits(max_connections=args.concurrency * 4 + 8,
                          max_keepalive_connections=args.concurrency * 2 + 8)
    client = httpx.AsyncClient(limits=limits, timeout=args.timeout)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = {"n": 0, "errors": 0}

    stop = asyncio.Event()
    if len(urls) == 1:
        metric_paths = [args.metrics_csv]
    else:
        stem = args.metrics_csv.rsplit(".", 1)[0]
        metric_paths = [f"{stem}_p{i}.csv" for i in range(len(urls))]
    scrapes = [asyncio.create_task(metrics_scraper(client, u, p, stop))
               for u, p in zip(urls, metric_paths)]
    t0 = time.perf_counter()

    warm = sessions[: args.warmup_sessions]
    if warm:
        print(f">>> warmup: {len(warm)} sessions (results discarded)")
        calls = []
        for i, s in enumerate(warm):
            u, inst = url_for(i, s)
            calls.append(run_session(client, u, args.model, s, args, sem, None,
                                     lock, stats, record=False, inst=inst))
        await asyncio.gather(*calls)
        stats["n"] = 0
        stats["errors"] = 0

    print(f">>> measured: {len(sessions)} sessions, concurrency={args.concurrency}, "
          f"urls={len(urls)}, route={args.route}")
    with open(args.out, "w", encoding="utf-8") as out:
        calls = []
        for i, s in enumerate(sessions):
            u, inst = url_for(i, s)
            calls.append(run_session(client, u, args.model, s, args, sem, out,
                                     lock, stats, inst=inst))
        await asyncio.gather(*calls)

    wall = time.perf_counter() - t0
    stop.set()
    await asyncio.gather(*scrapes)
    await client.aclose()

    # ---------------- summary
    recs = []
    with open(args.out, encoding="utf-8") as f:
        for line in f:
            recs.append(json.loads(line))
    ok = [r for r in recs if not r.get("error") and r.get("prompt_tokens")]
    if not ok:
        print("!! 没有成功的请求")
        return
    by_inst = {}
    for r in ok:
        k = r.get("instance")
        by_inst[k] = by_inst.get(k, 0) + 1
    if len(by_inst) > 1:
        print(f"per-instance requests: {dict(sorted(by_inst.items(), key=lambda kv: str(kv[0])))}")
    hit = sum(r.get("cached_tokens") or 0 for r in ok)
    q = sum(r["prompt_tokens"] for r in ok)
    out_toks = sum(r.get("completion_tokens") or 0 for r in ok)

    def p(vals, q_):
        vals = sorted(v for v in vals if v is not None)
        return vals[min(len(vals) - 1, int(len(vals) * q_))] if vals else None

    def show(tag, rs):
        if not rs:
            return
        print(f"  {tag:<18} n={len(rs):<5} "
              f"hit={sum(r.get('cached_tokens') or 0 for r in rs) / max(1, sum(r['prompt_tokens'] for r in rs)) * 100:6.2f}%  "
              f"TTFT p50={p([r['ttft_ms'] for r in rs], .5):7.1f} p95={p([r['ttft_ms'] for r in rs], .95):7.1f}  "
              f"ITL p50={p([r.get('itl_mean_ms') for r in rs], .5):6.1f}")

    print(f"\n{'='*78}\nrequests={len(recs)} ok={len(ok)} errors={stats['errors']} wall={wall:.1f}s")
    print(f"prefix cache hits: {hit:,} / {q:,} tokens = {hit/max(1,q)*100:.2f}%")
    print(f"throughput: {out_toks/max(wall,1e-9):.1f} output tok/s")
    print(f"preemptions(series): 见 {args.metrics_csv}")
    show("all", ok)
    show("miss(0%)", [r for r in ok if (r.get("cached_tokens") or 0) == 0])
    show("partial", [r for r in ok if 0 < (r.get("cached_tokens") or 0) < r["prompt_tokens"]])
    show("full hit", [r for r in ok if (r.get("cached_tokens") or 0) >= r["prompt_tokens"]])
    print(f"-> {args.out}\n-> {args.metrics_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--base-urls", default=None,
                    help="逗号分隔的多个服务地址（用于多实例路由实验，如 E5）")
    ap.add_argument("--route", default="rr", choices=["rr", "prefix"],
                    help="多实例路由：rr=按会话序号轮询（无亲和，近似无状态 LB）；"
                         "prefix=按 shared_prefix_id 取模（会话/前缀亲和）")
    ap.add_argument("--model", default="Qwen2.5-7B-Instruct")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--sessions", type=int, default=0, help="只用前 N 个会话（0=全部）")
    ap.add_argument("--warmup-sessions", type=int, default=0)
    ap.add_argument("--max-tokens-cap", type=int, default=128)
    ap.add_argument("--no-think", action="store_true",
                    help="给 chat_template_kwargs 传 enable_thinking=False（Qwen3）")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics-csv", default=None)
    args = ap.parse_args()
    if args.metrics_csv is None:
        args.metrics_csv = args.out.rsplit(".", 1)[0] + "_metrics.csv"
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
