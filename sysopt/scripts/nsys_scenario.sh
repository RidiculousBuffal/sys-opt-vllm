#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# 跑一个场景的 nsys 窗口：服务在 nsys 下启动，用 /start_profile /stop_profile
# 精确框定采集区间（cudaProfilerApi），随后导出 stats CSV。
#
# 用法：
#   bash scripts/nsys_scenario.sh --run S1_prefill --workload workloads/wl_prefill_s1.jsonl
#   bash scripts/nsys_scenario.sh --run S4_drift --workload workloads/wl_wildchat_m3_drift.jsonl \
#        --max-tokens 128 --reports cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,osrt_sum,cuda_gpu_trace
#
# 约定：只操作本用户进程；停服务先 TERM 再 KILL，并回收 EngineCore。
set -uo pipefail

cd "$(dirname "$0")/.."
source scripts/env.sh

GPU=${SYSOPT_GPU_A:-6}
PORT=8085
SERVER_CPUSET="16-19,48-51"
CLIENT_CPUSET="20-23,52-55"
RUN=""
WL=""
CONC=8
WARMUP=8
MAXTOK=128
REPORTS="cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,osrt_sum"
SESSIONS=0
CPU_GIB=4
ATTN=""
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run)           RUN=$2; shift 2 ;;
    --workload)      WL=$2; shift 2 ;;
    --concurrency)   CONC=$2; shift 2 ;;
    --warmup)        WARMUP=$2; shift 2 ;;
    --max-tokens)    MAXTOK=$2; shift 2 ;;
    --gpu)           GPU=$2; shift 2 ;;
    --port)          PORT=$2; shift 2 ;;
    --reports)       REPORTS=$2; shift 2 ;;
    --sessions)      SESSIONS=$2; shift 2 ;;
    --cpu-gib)       CPU_GIB=$2; shift 2 ;;
    --attention-backend) ATTN=$2; shift 2 ;;
    --dry-run)       DRY=1; shift ;;
    -h|--help)       sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$RUN" && -n "$WL" ]] || { echo "--run and --workload are required" >&2; exit 2; }
[[ -f "$WL" ]] || { echo "workload not found: $WL" >&2; exit 2; }

NSYS_OUT="results/nsys/${RUN}"
JSONL="results/raw/${RUN}.jsonl"
LOG="results/raw/${RUN}.log"
mkdir -p results/nsys results/raw

log() { echo "[$(date +%H:%M:%S)] $*"; }

owned_by_me() {
  [[ -n "${1:-}" ]] || return 1
  ps -o user= -p "$1" 2>/dev/null | tr -d '[:space:]' | grep -qx "$USER"
}

api_pid() { grep -m1 -oP '\(APIServer pid=\K[0-9]+' "/tmp/vllm_${PORT}.log" 2>/dev/null || true; }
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
  ec=$(engine_pid)
  p=$(api_pid)
  if owned_by_me "$p"; then
    log "phase: TERM APIServer pid=$p"
    kill -TERM "$p" 2>/dev/null || true
  fi
  t0=$SECONDS
  while (( SECONDS - t0 < 60 )); do
    owned_by_me "$p" || break
    sleep 1
  done
  if owned_by_me "$p"; then
    log "phase: APIServer still alive after 60s, KILL"
    kill -9 "$p" 2>/dev/null || true
  fi
  if owned_by_me "$ec"; then
    log "phase: EngineCore pid=$ec still alive, KILL"
    kill -TERM "$ec" 2>/dev/null || true
    for i in $(seq 1 10); do owned_by_me "$ec" || break; sleep 1; done
    owned_by_me "$ec" && kill -9 "$ec" 2>/dev/null || true
  fi
  # nsys 父进程：子进程退出后应自行收尾
  local np; np=$(cat "/tmp/vllm_${PORT}.pid" 2>/dev/null || true)
  if owned_by_me "$np"; then
    log "phase: waiting nsys pid=$np to flush report"
    for i in $(seq 1 60); do owned_by_me "$np" || break; sleep 1; done
    owned_by_me "$np" && { log "phase: nsys still alive, TERM"; kill -TERM "$np" 2>/dev/null || true; sleep 5; }
    owned_by_me "$np" && kill -9 "$np" 2>/dev/null || true
  fi
  log "phase: waiting GPU$GPU memory release..."
  t0=$SECONDS
  while (( SECONDS - t0 < 90 )); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | tr -d ' ')
    used=${used:-0}
    (( used < 2000 )) && break
    sleep 2
  done
  log "phase: GPU$GPU memory now ${used:-?} MiB"
  rm -f "/tmp/vllm_${PORT}.pid"
}

if [[ "$DRY" == "1" ]]; then
  bash scripts/launch_server.sh --gpu "$GPU" --port "$PORT" --blocks 1024 --cpu-gib 4 \
    --evict arc --threshold 2 --policy lru --max-seqs 8 --cpuset "$SERVER_CPUSET" \
    --profiler cuda --nsys "$NSYS_OUT" --dry-run
  echo "DRY: replay $WL conc=$CONC warmup=$WARMUP max_tokens=$MAXTOK -> $JSONL (client cpuset $CLIENT_CPUSET)"
  echo "DRY: POST /start_profile -> replay -> POST /stop_profile; stats reports=$REPORTS"
  exit 0
fi

stop_server  # 清掉上一轮残留

log "phase: launching server under nsys -> ${NSYS_OUT}.nsys-rep"
EXTRA=()
[[ -n "$ATTN" ]] && EXTRA+=(--attention-backend "$ATTN")
bash scripts/launch_server.sh --gpu "$GPU" --port "$PORT" --blocks 1024 --cpu-gib "$CPU_GIB" \
  --evict arc --threshold 2 --policy lru --max-seqs 8 --cpuset "$SERVER_CPUSET" \
  --profiler cuda --nsys "$NSYS_OUT" "${EXTRA[@]}"
wait_ready || { stop_server; echo "ERROR: server not ready" >&2; exit 1; }

bs=$(curl -s "http://127.0.0.1:${PORT}/metrics" | grep -m1 -oP '[{,}]block_size="\K[0-9]+' | head -1 || true)
log "block_size=${bs:-none}"
[[ "$bs" == "16" ]] || { log "ERROR: block_size != 16"; stop_server; exit 1; }

log "phase: POST /start_profile"
curl -sf -X POST "http://127.0.0.1:${PORT}/start_profile" >/dev/null || {
  log "ERROR: /start_profile failed"; stop_server; exit 1; }

log "phase: replay start (conc=$CONC warmup=$WARMUP max_tokens=$MAXTOK)"
REPLAY_EXTRA=()
[[ "$SESSIONS" -gt 0 ]] && REPLAY_EXTRA+=(--sessions "$SESSIONS")
bash scripts/replay.sh --workload "$WL" --port "$PORT" \
  --concurrency "$CONC" --warmup "$WARMUP" --max-tokens "$MAXTOK" \
  --cpuset "$CLIENT_CPUSET" --out "$JSONL" "${REPLAY_EXTRA[@]}" >"$LOG" 2>&1
RC=$?
log "replay exit=$RC"

log "phase: POST /stop_profile"
curl -sf -X POST "http://127.0.0.1:${PORT}/stop_profile" >/dev/null || log "WARN: /stop_profile failed"

{ grep -E "requests=|prefix cache hits|throughput:|all  |miss\(0%\)|partial" "$LOG" || true; }

stop_server

for i in $(seq 1 120); do
  [[ -s "${NSYS_OUT}.nsys-rep" ]] && break
  sleep 1
done
if [[ ! -s "${NSYS_OUT}.nsys-rep" ]]; then
  log "ERROR: no nsys report at ${NSYS_OUT}.nsys-rep"
  exit 1
fi
log "report: $(du -h "${NSYS_OUT}.nsys-rep" | cut -f1)"

log "phase: nsys stats -> ${NSYS_OUT}_stats_*.csv"
nsys stats --force-export=true --force-overwrite=true \
  --report "$REPORTS" --format csv -o "${NSYS_OUT}_stats" "${NSYS_OUT}.nsys-rep" \
  > "${NSYS_OUT}_stats.log" 2>&1 || { log "WARN: nsys stats failed, see ${NSYS_OUT}_stats.log"; }

log "done: $RUN"
