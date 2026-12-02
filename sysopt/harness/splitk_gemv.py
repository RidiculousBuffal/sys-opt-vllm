#!/usr/bin/env python
"""P2.1 probe: Triton split-K GEMV/GEMM for skinny decode shapes.

Target: down_proj (N=3584, K=18944, M=8). cuBLASLt currently uses 56 CTAs
(82 SMs) and reaches ~600 GB/s (67% of peak). This probe sweeps
BLOCK_N / BLOCK_K / SPLIT_K and reports effective GB/s plus correctness.

Two kernels:
  1) split-K matmul -> fp32 partials [S, M, N]
  2) deterministic reduce over S -> bf16 output

Usage:
  CUDA_VISIBLE_DEVICES=6 python harness/splitk_gemv.py --shape down
  CUDA_VISIBLE_DEVICES=6 python harness/splitk_gemv.py --shape all --out results/reports/splitk_probe.md
"""
from __future__ import annotations

import argparse
import itertools
import statistics
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

SHAPES = {
    "down": ("down_proj", 3584, 18944),
    "o": ("o_proj", 3584, 3584),
    "qkv": ("qkv_proj", 4608, 3584),
    "gate_up": ("gate_up_proj", 18944, 3584),
    "gate_up_full": ("gate_up_proj_full", 37888, 3584),
}


@triton.jit
def _splitk_kernel(
    A, W, Part,
    M, N, K,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_ps, stride_pm, stride_pn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    k_per = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
    k_start = pid_s * k_per
    k_end = tl.minimum(k_start + k_per, K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        kmask = offs_k < k_end
        a = tl.load(
            A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=(offs_m[:, None] < M) & kmask[None, :],
            other=0.0,
        )
        w = tl.load(
            W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=(offs_n[:, None] < N) & kmask[None, :],
            other=0.0,
        )
        acc += tl.dot(a, tl.trans(w))

    tl.store(
        Part + pid_s * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit
def _reduce_kernel(
    Part, Out, M, N, SPLIT_K: tl.constexpr,
    stride_ps, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(SPLIT_K):
        acc += tl.load(Part + s * stride_ps + offs, mask=mask, other=0.0)
    tl.store(Out + offs, acc.to(tl.bfloat16), mask=mask)


def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    evs = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(iters)]
    for s, e in evs:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return min(s.elapsed_time(e) for s, e in evs)


def run_cfg(x, w, out, part, cfg):
    m, k = x.shape
    n = w.shape[0]
    bn, bk, sk, warps, stages = cfg
    bm = max(16, triton.next_power_of_2(m))
    grid = (triton.cdiv(n, bn), sk)
    _splitk_kernel[grid](
        x, w, part,
        m, n, k,
        x.stride(0), x.stride(1),
        w.stride(0), w.stride(1),
        part.stride(0), part.stride(1), part.stride(2),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk,
        num_warps=warps, num_stages=stages,
    )
    nelem = m * n
    _reduce_kernel[(triton.cdiv(nelem, 1024),)](
        part, out, m, n, sk,
        part.stride(0),
        BLOCK=1024, num_warps=4,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="down", choices=[*SHAPES, "all"])
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    names = list(SHAPES) if args.shape == "all" else [args.shape]

    # (BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages)
    configs = [
        # S=1：靠 BN 本身铺满 SM（N/BN >= 82）
        (32, 128, 1, 4, 3), (32, 256, 1, 4, 3), (32, 128, 2, 4, 3),
        (64, 64, 1, 4, 3), (64, 64, 2, 4, 3), (64, 64, 4, 4, 3), (64, 64, 8, 4, 3),
        (64, 128, 1, 4, 3), (64, 128, 2, 4, 3), (64, 128, 4, 4, 3), (64, 128, 8, 4, 3),
        (64, 256, 2, 4, 3), (64, 256, 4, 4, 2),
        (128, 64, 2, 8, 3), (128, 64, 4, 8, 3),
        (128, 128, 2, 8, 3), (128, 128, 4, 8, 3),
        (128, 256, 2, 8, 2), (128, 256, 4, 8, 2),
        (256, 128, 2, 8, 2),
    ]

    lines = []
    for key in names:
        name, n, k = SHAPES[key]
        x = torch.randn(args.m, k, device=dev, dtype=torch.bfloat16)
        w = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
        ref = F.linear(x, w)
        byts = (args.m * k + n * k + args.m * n) * 2
        base = bench(lambda: F.linear(x, w))
        base_gbs = byts / base / 1e6

        print(f"\n## {name}  M={args.m} N={n} K={k}")
        print(f"cuBLASLt: {base * 1000:.1f} us  {base_gbs:.0f} GB/s")

        results = []
        for cfg in configs:
            bn, bk, sk, _, _ = cfg
            part = torch.empty(sk, args.m, n, device=dev, dtype=torch.float32)
            out = torch.empty(args.m, n, device=dev, dtype=torch.bfloat16)
            if k % (sk * bk) != 0:
                pass  # masked kernel handles the tail
            try:
                run_cfg(x, w, out, part, cfg)
                torch.cuda.synchronize()
                err = (out.float() - ref.float()).abs().max().item()
                rel = err / max(1e-6, ref.float().abs().max().item())
                ms = bench(lambda: run_cfg(x, w, out, part, cfg), iters=40, warmup=8)
                results.append((ms, cfg, err, rel, byts / ms / 1e6))
            except Exception as e:  # noqa: BLE001
                print(f"  cfg {cfg}: ERR {type(e).__name__}: {str(e)[:80]}")
            del part, out
            torch.cuda.empty_cache()

        results.sort(key=lambda r: r[0])
        for ms, cfg, err, rel, gbs in results[:6]:
            print(f"  BN={cfg[0]:<3} BK={cfg[1]:<3} S={cfg[2]:<2} "
                  f"w={cfg[3]} st={cfg[4]} : {ms * 1000:7.1f} us  {gbs:6.0f} GB/s  "
                  f"maxerr={err:.2f} (rel {rel * 100:.2f}%)")
        best = results[0]
        lines.append(
            f"| {name} | {base * 1000:.1f} / {base_gbs:.0f} | "
            f"{best[0] * 1000:.1f} / {best[4]:.0f} | "
            f"BN={best[1][0]}, BK={best[1][1]}, S={best[1][2]}, w={best[1][3]}, st={best[1][4]} | "
            f"{best[4] / base_gbs:.2f}x |"
        )
        del x, w, ref
        torch.cuda.empty_cache()

    if args.out:
        md = [
            "# Triton split-K 探针（P2.1）",
            "",
            "> 自动生成：`CUDA_VISIBLE_DEVICES=6 python harness/splitk_gemv.py --shape all`",
            f"> M={args.m}，bf16，min of 40；GB/s 按 (M·K + K·N + M·N)·2 计算。",
            "",
            "| 形状 | cuBLASLt µs / GB/s | Triton µs / GB/s | 最优配置 | 加速比 |",
            "| --- | ---: | ---: | --- | ---: |",
            *lines,
        ]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
