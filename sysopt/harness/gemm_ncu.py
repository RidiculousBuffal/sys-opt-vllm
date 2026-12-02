#!/usr/bin/env python
"""Single-shape GEMM driver for NCU: warm up, then a fixed number of launches.

Used by scripts/ncu_gemm_probe.sh. Not a benchmark; timing is NCU's job.
"""
from __future__ import annotations

import argparse

import torch
from torch.nn import functional as F


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    x = torch.randn(args.m, args.k, device=dev, dtype=torch.bfloat16)
    w = torch.randn(args.n, args.k, device=dev, dtype=torch.bfloat16)
    for _ in range(args.warmup):
        F.linear(x, w)
    torch.cuda.synchronize()
    for _ in range(args.iters):
        F.linear(x, w)
    torch.cuda.synchronize()
    print("done", args.m, args.n, args.k)


if __name__ == "__main__":
    main()
