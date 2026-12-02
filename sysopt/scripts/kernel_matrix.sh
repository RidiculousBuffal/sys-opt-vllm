#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# P1 算子选核矩阵：attention backend、FA split-KV 上限、graph 开关。
# 每组独立重启服务；C1024 无 offload，隔离 offload 变量。
#
#   bash scripts/kernel_matrix.sh --group attn
#   bash scripts/kernel_matrix.sh --group split
#   bash scripts/kernel_matrix.sh --group graph
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

GROUP=""
GPU=6
while [[ $# -gt 0 ]]; do
  case "$1" in
    --group) GROUP=$2; shift 2 ;;
    --gpu)   GPU=$2; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$GROUP" ]] || { echo "--group attn|split|graph is required" >&2; exit 2; }

M2=workloads/wl_lmsys_m2.jsonl
S2=workloads/wl_decode_s2.jsonl
COMMON=(--blocks 1024 --cpu-gib 0 --max-seqs 8 --gpu "$GPU")

run() { bash scripts/kernel_ab.sh "$@"; }

attn_one() {
  local arm=$1 wl=$2 sess=$3 toks=$4 be=$5
  run --arm "$arm" --workload "$wl" --sessions "$sess" --max-tokens "$toks" \
      --concurrency 8 "${COMMON[@]}" --attention-backend "$be"
}

case "$GROUP" in
  attn)
    attn_one K_attn_fa_m2      "$M2" 40 128 FLASH_ATTN
    attn_one K_attn_fi_m2      "$M2" 40 128 FLASHINFER
    attn_one K_attn_triton_m2  "$M2" 40 128 TRITON_ATTN
    attn_one K_attn_flex_m2    "$M2" 40 128 FLEX_ATTENTION
    attn_one K_attn_fa_s2      "$S2" 64 512 FLASH_ATTN
    attn_one K_attn_fi_s2      "$S2" 64 512 FLASHINFER
    attn_one K_attn_triton_s2  "$S2" 64 512 TRITON_ATTN
    attn_one K_attn_flex_s2    "$S2" 64 512 FLEX_ATTENTION
    ;;
  split)
    # 默认上限为 32；只测 FA2，工作负载为 decode-heavy
    run --arm K_split32_s2 --workload "$S2" --sessions 64 --max-tokens 512 \
        --concurrency 8 "${COMMON[@]}" --attention-config '{"flash_attn_max_num_splits_for_cuda_graph":32}'
    run --arm K_split8_s2  --workload "$S2" --sessions 64 --max-tokens 512 \
        --concurrency 8 "${COMMON[@]}" --attention-config '{"flash_attn_max_num_splits_for_cuda_graph":8}'
    run --arm K_split4_s2  --workload "$S2" --sessions 64 --max-tokens 512 \
        --concurrency 8 "${COMMON[@]}" --attention-config '{"flash_attn_max_num_splits_for_cuda_graph":4}'
    run --arm K_split1_s2  --workload "$S2" --sessions 64 --max-tokens 512 \
        --concurrency 8 "${COMMON[@]}" --attention-config '{"flash_attn_max_num_splits_for_cuda_graph":1}'
    ;;
  graph)
    run --arm K_graph_on_s2  --workload "$S2" --sessions 64 --max-tokens 512 \
        --concurrency 8 "${COMMON[@]}"
    run --arm K_graph_off_s2 --workload "$S2" --sessions 64 --max-tokens 512 \
        --concurrency 8 "${COMMON[@]}" --eager
    ;;
  *)
    echo "unknown group: $GROUP" >&2; exit 2 ;;
esac
echo "group $GROUP done"
