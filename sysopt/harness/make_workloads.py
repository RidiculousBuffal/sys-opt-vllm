#!/usr/bin/env python
"""Build scenario-specific workloads for S1 (prefill-heavy) / S2 (decode-heavy).

Usage:
  python harness/make_workloads.py --out-dir workloads

S1: 96 个单轮会话，prompt ≈ 3000 token，输出 32 token，前缀互不共享（命中≈0）。
S2: 64 个单轮会话，prompt ≈ 60 token，输出 512 token（长解码）。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = os.environ.get(
    "MODEL_PTH",
    "/data/zlc/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28",
)

TOPICS = [
    "the history of the printing press", "how tides are formed", "the invention of the bicycle",
    "the structure of a beehive", "why leaves change color in autumn", "the origins of chess",
    "how a refrigerator works", "the life cycle of a star", "the history of paper money",
    "how vaccines train the immune system", "the geography of the Andes", "the invention of radio",
    "how bridges withstand earthquakes", "the chemistry of bread baking", "the migration of monarch butterflies",
    "the history of the alphabet", "how GPS determines position", "the ecology of coral reefs",
    "the development of photography", "how batteries store energy", "the architecture of Gothic cathedrals",
    "the physics of sound and music", "the history of tea trade", "how forests regulate climate",
    "the invention of the microscope", "the biology of sleep", "the design of efficient engines",
    "the history of mapmaking", "how the water cycle works", "the evolution of birds",
    "the mathematics of probability", "how fiber optics transmit data", "the history of astronomy",
    "the structure of DNA", "how cities manage waste water", "the chemistry of soap",
    "the invention of the telegraph", "how earthquakes are measured", "the behavior of ants",
    "the history of public libraries", "how solar panels generate electricity", "the geology of caves",
    "the invention of anesthesia", "how languages change over time", "the biology of viruses",
    "the history of the silk road", "how airplanes generate lift", "the ecology of wetlands",
    "the development of steel", "how clocks keep time", "the history of coffee",
    "the physics of rainbows", "how seeds germinate", "the invention of the telescope",
    "the structure of the atmosphere", "how rivers shape landscapes", "the history of medicine",
    "how magnets work", "the biology of coral", "the design of wind turbines",
    "the history of shipbuilding", "how volcanoes erupt", "the chemistry of fermentation",
    "the evolution of whales",
]


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(DEFAULT_MODEL, trust_remote_code=True, local_files_only=True)


def build_s1(tok, source_sessions, n=96, prompt_tokens=3000, out_len=32):
    sessions = []
    for i in range(n):
        # 单个 lmsys 会话可能不足 3000 token，按顺序拼接多个会话直到够长
        parts, j = [], i * 3
        ids = []
        while len(ids) < prompt_tokens:
            src = source_sessions[j % len(source_sessions)]
            parts.append("\n\n".join(m.get("content", "") for m in src["messages"]))
            ids = tok("\n\n".join(parts), add_special_tokens=False)["input_ids"]
            j += 1
        ids = ids[:prompt_tokens]
        body = tok.decode(ids, skip_special_tokens=True)
        sessions.append({
            "session_id": f"s1-prefill-{i:04d}",
            "shared_prefix_id": i,  # 每会话唯一：不做跨会话前缀复用
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                # 唯一首行打断源会话的公共前缀，保证 prefill 不被缓存命中
                {"role": "user", "content": f"[document {i:04d}]\n\n{body}"},
            ],
            "turns": [{"end": 2, "out_len": out_len, "prompt_tokens": len(ids)}],
        })
    return sessions


def build_s2(tok, n=64, out_len=512):
    sessions = []
    for i in range(n):
        topic = TOPICS[i % len(TOPICS)]
        # 唯一开头 + 无 system 消息：命中率≈0，避免 decode 场景被 prefill 缓存干扰
        prompt = (
            f"[request {i:04d}] Write a long, detailed essay of about 500 words "
            f"on the following topic: {topic}. "
            "Use several paragraphs and do not stop early; continue until the essay is complete."
        )
        ntok = len(tok(prompt, add_special_tokens=False)["input_ids"])
        sessions.append({
            "session_id": f"s2-decode-{i:04d}",
            "shared_prefix_id": i,
            "messages": [
                {"role": "user", "content": prompt},
            ],
            "turns": [{"end": 1, "out_len": out_len, "prompt_tokens": ntok}],
        })
    return sessions


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"-> {path} ({len(rows)} sessions)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "workloads"))
    ap.add_argument("--source", default=str(ROOT / "workloads" / "wl_lmsys_m2.jsonl"))
    args = ap.parse_args()

    tok = load_tokenizer()
    src = [json.loads(line) for line in open(args.source, encoding="utf-8") if line.strip()]
    out = Path(args.out_dir)
    write_jsonl(out / "wl_prefill_s1.jsonl", build_s1(tok, src))
    write_jsonl(out / "wl_decode_s2.jsonl", build_s2(tok))

    # 自检：打印实际 token 长度
    for name in ("wl_prefill_s1.jsonl", "wl_decode_s2.jsonl"):
        rows = [json.loads(line) for line in open(out / name, encoding="utf-8")]
        lens = [r["turns"][0]["prompt_tokens"] for r in rows]
        outs = [r["turns"][0]["out_len"] for r in rows]
        print(f"{name}: prompt_tokens min/mean/max = {min(lens)}/{sum(lens)/len(lens):.0f}/{max(lens)}, out_len={outs[0]}")


if __name__ == "__main__":
    main()
