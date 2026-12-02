#!/usr/bin/env python
"""Compare two greedy output files: exact match and token-level agreement."""
from __future__ import annotations

import argparse
import json

from transformers import AutoTokenizer

MODEL = "/data/zlc/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"


def load(path):
    return {json.loads(l)["session_id"]: json.loads(l) for l in open(path, encoding="utf-8") if l.strip()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("other")
    ap.add_argument("--tokenizer", default=MODEL)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    a, b = load(args.base), load(args.other)
    ids = sorted(set(a) & set(b))
    exact = 0
    ratios = []
    same_first = 0
    for k in ids:
        ta, tb = a[k]["text"], b[k]["text"]
        if ta == tb:
            exact += 1
        xa = tok(ta, add_special_tokens=False).input_ids
        xb = tok(tb, add_special_tokens=False).input_ids
        n = max(1, max(len(xa), len(xb)))
        common = 0
        for u, v in zip(xa, xb):
            if u != v:
                break
            common += 1
        ratios.append(common / n)
        if xa[:16] == xb[:16]:
            same_first += 1

    print(f"samples: {len(ids)}")
    print(f"exact match: {exact}/{len(ids)} = {exact / max(1, len(ids)) * 100:.1f}%")
    print(f"first-16-token identical: {same_first}/{len(ids)} = {same_first / max(1, len(ids)) * 100:.1f}%")
    print(f"mean token-prefix agreement: {sum(ratios) / max(1, len(ratios)) * 100:.2f}%")


if __name__ == "__main__":
    main()
