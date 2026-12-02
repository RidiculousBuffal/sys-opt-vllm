#!/usr/bin/env python
"""Write results/env_manifest.json (versions, GPU, CPU, model, env)."""
from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sh(cmd: str) -> str:
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def main():
    import torch
    import vllm
    import transformers

    model = os.environ.get("MODEL_PTH", "")
    manifest = {
        "generated_at": sh("date -Iseconds"),
        "host": {
            "hostname": platform.node(),
            "kernel": platform.release(),
            "os": platform.platform(),
            "cpu_model": next((l.split(":", 1)[1].strip() for l in sh("lscpu").splitlines()
                               if l.startswith("Model name")), ""),
            "numa": sh("numactl -H | head -6"),
            "cpus": os.cpu_count(),
        },
        "gpu": {
            "nvidia_smi": sh("nvidia-smi --query-gpu=index,name,driver_version,memory.total "
                            "--format=csv,noheader"),
            "cuda_home": os.environ.get("CUDA_HOME", ""),
        },
        "software": {
            "python": platform.python_version(),
            "vllm": vllm.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "nsys": sh("nsys --version | head -1"),
            "ncu": sh("ncu --version | head -2 | tail -1"),
        },
        "model": {
            "path": model,
            "snapshot": Path(model).name if model else "",
        },
        "env": {
            "TMPDIR": os.environ.get("TMPDIR", ""),
            "VLLM_PY": os.environ.get("VLLM_PY", ""),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", ""),
        },
        "experiment_defaults": {
            "block_size": 16,
            "note": "vLLM 0.34 DEFAULT_BLOCK_SIZE=64；所有实验显式固定 16 以对齐旧 KV 语义",
            "port": 8085,
            "gpu_a": 6,
            "gpu_b": 7,
        },
    }
    out = ROOT / "results" / "env_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {out}")
    print(json.dumps(manifest["software"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
