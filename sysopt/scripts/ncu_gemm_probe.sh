#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# NCU 采集 decode / prefill 的代表性 GEMM，补上既有 NCU1/2 缺失的 tensor-pipe 指标。
# 每个形状单独起一个进程，抓第 (warmup+1) 次启动的 kernel。
#
#   bash scripts/ncu_gemm_probe.sh            # 默认 GPU6
#   GPU=7 bash scripts/ncu_gemm_probe.sh
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

GPU=${GPU:-6}
OUT=results/ncu
mkdir -p "$OUT"
NCU_BIN=${NCU_BIN:-/usr/local/cuda-12.8/bin/ncu}

# 形状：decode 的 o_proj / gate_up，prefill 的 gate_up
run_one() {
  local tag=$1 m=$2 n=$3 k=$4 skip=$5
  local csv="$OUT/N2_${tag}.csv"
  local log="$OUT/N2_${tag}.log"
  echo "== $tag: M=$m N=$n K=$k =="
  CUDA_VISIBLE_DEVICES="$GPU" "$NCU_BIN" \
    --target-processes all \
    --kernel-name-base demangled \
    --kernel-name "regex:gemm" \
    --launch-skip "$skip" --launch-count 1 \
    --section SpeedOfLight \
    --section ComputeWorkloadAnalysis \
    --section MemoryWorkloadAnalysis \
    --section Occupancy \
    --section LaunchStats \
    --csv --page raw -f \
    -o "$csv" \
    "$VLLM_PY" harness/gemm_ncu.py --m "$m" --n "$n" --k "$k" --warmup 3 --iters 3 \
    >"$log" 2>&1
  local rc=$?
  echo "   exit=$rc -> $csv"
  if [[ $rc -ne 0 ]]; then tail -5 "$log"; fi
}

# launch-skip=3：前 3 次是 warmup
run_one decode_o_proj    8 3584 3584 3
run_one decode_down_proj 8 3584 18944 3
run_one decode_qkv       8 4608 3584 3
run_one decode_gate_up   8 18944 3584 3
run_one prefill_gate_up  3027 18944 3584 3

echo "done"
