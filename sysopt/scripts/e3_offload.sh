#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# E3：固定 GPU 容量（1024 blocks），对比 DRAM offload 开/关。
#   - E3_no_offload : 1024 blocks, 无 CPU 层
#   - E3_offload4g  : 1024 blocks + 4 GiB CPU 层（ARC, store_threshold=2）
#
# 目的：把“容量收益”与“换入成本”拆开——同样的 GPU blocks，
# 多一层 DRAM 能多救回多少命中，代价是多少 host 内存流量/缺页。
#
# 用法：
#   bash scripts/e3_offload.sh            # 两臂
#   bash scripts/e3_offload.sh --resume
set -uo pipefail

cd "$(dirname "$0")/.."
source scripts/env.sh

GPU=${SYSOPT_GPU_A:-6}
PORT=8085
WL=workloads/wl_lmsys_m2.jsonl
CONC=8
WARMUP=8
SERVER_CPUSET="16-19,48-51"
CLIENT_CPUSET="20-23,52-55"

RAW=results/raw
mkdir -p "$RAW"
TS=$(date +%Y%m%d_%H%M%S)
SWEEP_LOG="$RAW/E3_sweep_${TS}.log"
PERF_PID=""
PERF_FLAG=""
CLIENT_PID=""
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

stop_perf() {
  [[ -n "${PERF_PID:-}" ]] || return 0
  log "stopping perf pid=$PERF_PID (flag file)"
  [[ -n "${PERF_FLAG:-}" ]] && touch "$PERF_FLAG"
  local i
  for i in $(seq 1 30); do kill -0 "$PERF_PID" 2>/dev/null || break; sleep 0.5; done
  if kill -0 "$PERF_PID" 2>/dev/null; then
    kill -INT "$PERF_PID" 2>/dev/null || true; sleep 2
    kill -9 "$PERF_PID" 2>/dev/null || true
  fi
  wait "$PERF_PID" 2>/dev/null || true
  PERF_PID=""
}

stop_server() {
  local p ec used t0 i
  p=$(server_pid); ec=$(engine_pid)
  if owned_by_me "$p"; then kill -TERM "$p" 2>/dev/null || true; fi
  t0=$SECONDS
  while (( SECONDS - t0 < 60 )); do
    owned_by_me "$p" || break
    sleep 1
  done
  owned_by_me "$p" && { log "KILL APIServer $p"; kill -9 "$p" 2>/dev/null || true; }
  if owned_by_me "$ec"; then
    log "KILL leftover EngineCore $ec"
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

cleanup() {
  stop_perf
  if owned_by_me "$CLIENT_PID"; then
    kill -TERM "$CLIENT_PID" 2>/dev/null || true
    sleep 1
    owned_by_me "$CLIENT_PID" && kill -9 "$CLIENT_PID" 2>/dev/null || true
  fi
  stop_server
  [[ -n "${PERF_FLAG:-}" ]] && rm -f "$PERF_FLAG"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

arm_done() {
  local n=$1
  [[ -s "$RAW/${n}.jsonl" ]] && [[ $(wc -l < "$RAW/${n}.jsonl") -ge 1000 ]] \
    && [[ -s "$RAW/${n}_perf.txt" ]]
}

run_arm() { # name cpu_gib
  local name=$1 cpu_gib=$2
  local out="$RAW/${name}.jsonl" arm_log="$RAW/${name}.log" perf_out="$RAW/${name}_perf.txt"
  log "==================== ARM $name | cpu_gib=$cpu_gib ===================="
  if [[ "$RESUME" == "1" ]] && arm_done "$name"; then
    log "resume: skip $name"; return 0
  fi

  stop_server
  bash scripts/launch_server.sh --gpu "$GPU" --port "$PORT" \
    --blocks 1024 --cpu-gib "$cpu_gib" --evict arc --threshold 2 \
    --policy lru --max-seqs 8 --cpuset "$SERVER_CPUSET" >>"$SWEEP_LOG" 2>&1
  wait_ready || { stop_server; return 1; }

  local bs; bs=$(curl -s "http://127.0.0.1:${PORT}/metrics" | grep -m1 -oP '[{,}]block_size="\K[0-9]+' | head -1 || true)
  [[ "$bs" == "16" ]] || { log "ERROR block_size=$bs"; stop_server; return 1; }

  local ec; ec=$(engine_pid)
  log "EngineCore pid=$ec"
  rm -f "$perf_out"
  PERF_FLAG="$RAW/.e3_perf_stop.${name}.$$"; rm -f "$PERF_FLAG"; PERF_PID=""
  if owned_by_me "$ec"; then
    perf stat -p "$ec" \
      -e task-clock,cycles,instructions,cache-misses,dTLB-load-misses,page-faults,context-switches,cpu-migrations \
      -o "$perf_out" -- bash -c "while [[ ! -f '$PERF_FLAG' ]]; do sleep 1; done" \
      >/dev/null 2>&1 &
    PERF_PID=$!
    log "perf attached pid=$PERF_PID"
  fi

  bash scripts/replay.sh --workload "$WL" --port "$PORT" --concurrency "$CONC" \
    --warmup "$WARMUP" --out "$out" --cpuset "$CLIENT_CPUSET" >"$arm_log" 2>&1 &
  CLIENT_PID=$!
  wait "$CLIENT_PID"; local rc=$?
  CLIENT_PID=""
  log "replay exit=$rc"

  stop_perf
  [[ -n "$PERF_FLAG" ]] && rm -f "$PERF_FLAG"
  if [[ -s "$perf_out" ]]; then
    log "perf: $(grep -E 'task-clock|page-faults|dTLB|cache-misses' "$perf_out" | tr '\n' ' ')"
  else
    log "WARN: perf empty"
  fi
  { grep -E "requests=|prefix cache hits|throughput:|all  |miss\(0%\)|partial" "$arm_log" || true; } | tee -a "$SWEEP_LOG"
  stop_server
  return "$rc"
}

run_arm E3_no_offload 0
run_arm E3_offload4g 4
log "sweep done -> $SWEEP_LOG"
