#!/usr/bin/env bash
# 统一实验环境变量。所有实验脚本先 `source scripts/env.sh`。
# 注意：ncu/nsys 的中间文件默认写到 /tmp，本机统一放 ~/tmp。

export TMPDIR="$HOME/tmp"
mkdir -p "$TMPDIR"

export VLLM_PY="${VLLM_PY:-/data/zlc/miniconda3/envs/vllm/bin/python}"
export VLLM_BIN="${VLLM_BIN:-/data/zlc/miniconda3/envs/vllm/bin/vllm}"
export MODEL_PTH="${MODEL_PTH:-/data/zlc/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONHASHSEED=0

# 实验卡（GPU6/7 均在 NUMA node1）
export SYSOPT_GPU_A="${SYSOPT_GPU_A:-6}"
export SYSOPT_GPU_B="${SYSOPT_GPU_B:-7}"
export SYSOPT_CPUSET="${SYSOPT_CPUSET:-16-31,48-63}"
