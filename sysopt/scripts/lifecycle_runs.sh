#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# 生命周期分解 runs：每个请求同时记录客户端 TTFT/e2e 与服务端
# queue_time / prefill(server ttft) / decode(generation_time)。
#
#   L_S3_offload    M2, C1024+4G    （cache-thrashing 稳态）
#   L_S3_nooffload  M2, C1024       （固定容量，无 DRAM 层）
#   L_S1_prefill    3000-token prompt, 32 out
#   L_S2_decode     77-token prompt, 512 out
#   L_S4_drift      wildchat drift, 1582 轮
#
# 用法：
#   bash scripts/lifecycle_runs.sh
#   bash scripts/lifecycle_runs.sh --resume
set -uo pipefail

cd "$(dirname "$0")/.."
source scripts/env.sh

GPU=${SYSOPT_GPU_A:-6}
PORT=8085
SERVER_CPUSET="16-19,48-51"
CLIENT_CPUSET="20-23,52-55"
RAW=results/raw
mkdir -p "$RAW"
TS=$(date +%Y%m%d_%H%M%S)
SWEEP_LOG="$RAW/lifecycle_sweep_${TS}.log"
RESUME=0
[[ "${1:-}" == "--resume" ]] && RESUME=1

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$SWEEP_LOG"; }

owned_by_me() {
  [[ -n "${1:-}" ]] || return 1
  ps -o user= -p "$1" 2>/dev/null | tr -d '[:space:]' | grep -qx "$USER"
}

server_pid() { cat "/tmp/vllm_${PORT}.pid" 2>/dev/null || true; }
engine_pid() { grep -m1 -oP '\(EngineCore pid=\K[0-9]+' "/tmp/vllm_${PORT}.log" 2>/dev/null || true; }

wait_ready() {
  local t0=$SECONDS
  while (( SECONDS - t0 < 480 )); do
    curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && { log "server ready after $((SECONDS - t0))s"; return 0; }
    (( (SECONDS - t0) % 30 < 3 )) && log "waiting server ready... $((SECONDS - t0))s"
    sleep 3
  done
  return 1
}

stop_server() {
  local p ec used t0 i
  p=$(server_pid); ec=$(engine_pid)
  if owned_by_me "$p"; then kill -TERM "$p" 2>/dev/null || true; fi
  t0=$SECONDS
  while (( SECONDS - t0 < 60 )); do owned_by_me "$p" || break; sleep 1; done
  owned_by_me "$p" && kill -9 "$p" 2>/dev/null || true
  if owned_by_me "$ec"; then
    kill -TERM "$ec" 2>/dev/null || true
    for i in $(seq 1 10); do owned_by_me "$ec" || break; sleep 1; done
    owned_by_me "$ec" && kill -9 "$ec" 2>/dev/null || true
  fi
  log "waiting GPU$GPU release..."
  t0=$SECONDS
  while (( SECONDS - t0 < 90 )); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | tr -d ' ')
    used=${used:-0}
    (( used < 2000 )) && break
    sleep 2
  done
  log "GPU$GPU memory now ${used:-?} MiB"
  rm -f "/tmp/vllm_${PORT}.pid"
}

cleanup() { stop_server; }
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

arm_done() {
  [[ -s "$RAW/$1.jsonl" ]] && [[ $(wc -l < "$RAW/$1.jsonl") -ge 10 ]] \
    && grep -q '"queue_time_ms": [0-9]' "$RAW/$1.jsonl"
}

run_arm() { # name blocks cpu_gib workload max_tokens expect_min
  local name=$1 blocks=$2 cpu_gib=$3 wl=$4 max_tok=$5 expect=$6
  local out="$RAW/${name}.jsonl" arm_log="$RAW/${name}.log"
  log "==================== $name | blocks=$blocks cpu_gib=$cpu_gib wl=$wl max_tokens=$max_tok ===================="
  if [[ "$RESUME" == "1" ]] && arm_done "$name"; then
    log "resume: skip $name"; return 0
  fi
  stop_server
  bash scripts/launch_server.sh --gpu "$GPU" --port "$PORT" \
    --blocks "$blocks" --cpu-gib "$cpu_gib" --evict arc --threshold 2 \
    --policy lru --max-seqs 8 --cpuset "$SERVER_CPUSET" >>"$SWEEP_LOG" 2>&1
  wait_ready || { stop_server; return 1; }
  local bs; bs=$(curl -s "http://127.0.0.1:${PORT}/metrics" | grep -m1 -oP '[{,}]block_size="\K[0-9]+' | head -1 || true)
  [[ "$bs" == "16" ]] || { log "ERROR block_size=$bs"; stop_server; return 1; }

  bash scripts/replay.sh --workload "$wl" --port "$PORT" \
    --concurrency 8 --warmup 8 --max-tokens "$max_tok" \
    --cpuset "$CLIENT_CPUSET" --out "$out" >"$arm_log" 2>&1
  local rc=$?
  log "replay exit=$rc lines=$(wc -l < "$out" 2>/dev/null || echo 0)"
  local have; have=$(grep -c '"queue_time_ms": [0-9]' "$out" 2>/dev/null || true)
  log "server-stage fields present: ${have}/${expect}"
  { grep -E "requests=|prefix cache hits|throughput:|all  |miss\(0%\)|partial" "$arm_log" || true; }
  stop_server
  return "$rc"
}

run_arm L_S3_offload   1024 4 workloads/wl_lmsys_m2.jsonl          128 1476
run_arm L_S3_nooffload 1024 0 workloads/wl_lmsys_m2.jsonl          128 1476
run_arm L_S1_prefill   1024 4 workloads/wl_prefill_s1.jsonl         32   96
run_arm L_S2_decode    1024 4 workloads/wl_decode_s2.jsonl         512   64
run_arm L_S4_drift     1024 4 workloads/wl_wildchat_m3_drift.jsonl 128 1582

log "sweep done -> $SWEEP_LOG"
