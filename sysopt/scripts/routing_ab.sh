#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# 双实例前缀亲和路由实验：启两个 TP=1 实例（GPU6/GPU7），客户端按
# session_rr 或 prefix 路由，跑一份负载后回收。
#
# 例：
#   bash scripts/routing_ab.sh --arm R_tight_rr_67 --blocks 512 --cpu-gib 1 \
#        --route rr --gpu-a 6 --gpu-b 7
#   bash scripts/routing_ab.sh --arm R_tight_prefix_76 --blocks 512 --cpu-gib 1 \
#        --route prefix --gpu-a 7 --gpu-b 6
set -uo pipefail

cd "$(dirname "$0")/.."
source scripts/env.sh

ARM=""
BLOCKS=768
CPU_GIB=1
EVICT=arc
THRESHOLD=2
MAX_SEQS=8
ROUTE=rr
WL=workloads/wl_lmsys_m2.jsonl
CONC=8
WARMUP=8
MAXTOK=128
GPU_A=6
GPU_B=7
PORT_A=8085
PORT_B=8086
SERVER_CPUSET_A="16-19,48-51"
SERVER_CPUSET_B="20-23,52-55"
CLIENT_CPUSET="24-27,56-59"
DRY=0
RAW=results/raw
mkdir -p "$RAW"
TS=$(date +%Y%m%d_%H%M%S)
LOG="$RAW/routing_${TS}.log"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm)        ARM=$2; shift 2 ;;
    --blocks)     BLOCKS=$2; shift 2 ;;
    --cpu-gib)    CPU_GIB=$2; shift 2 ;;
    --evict)      EVICT=$2; shift 2 ;;
    --threshold)  THRESHOLD=$2; shift 2 ;;
    --max-seqs)   MAX_SEQS=$2; shift 2 ;;
    --route)      ROUTE=$2; shift 2 ;;
    --workload)   WL=$2; shift 2 ;;
    --concurrency) CONC=$2; shift 2 ;;
    --warmup)     WARMUP=$2; shift 2 ;;
    --max-tokens) MAXTOK=$2; shift 2 ;;
    --gpu-a)      GPU_A=$2; shift 2 ;;
    --gpu-b)      GPU_B=$2; shift 2 ;;
    --dry-run)    DRY=1; shift ;;
    -h|--help)    sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$ARM" ]] || { echo "--arm is required" >&2; exit 2; }
[[ "$ROUTE" == "rr" || "$ROUTE" == "prefix" ]] || { echo "--route rr|prefix" >&2; exit 2; }

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

owned_by_me() {
  [[ -n "${1:-}" ]] || return 1
  ps -o user= -p "$1" 2>/dev/null | tr -d '[:space:]' | grep -qx "$USER"
}
pid_of() { cat "/tmp/vllm_$1.pid" 2>/dev/null || true; }
ec_of() { grep -m1 -oP '\(EngineCore pid=\K[0-9]+' "/tmp/vllm_$1.log" 2>/dev/null || true; }

stop_one() { # port
  local port=$1 p ec used t0 i
  p=$(pid_of "$port"); ec=$(ec_of "$port")
  if owned_by_me "$p"; then kill -TERM "$p" 2>/dev/null || true; fi
  t0=$SECONDS
  while (( SECONDS - t0 < 60 )); do owned_by_me "$p" || break; sleep 1; done
  owned_by_me "$p" && kill -9 "$p" 2>/dev/null || true
  if owned_by_me "$ec"; then
    kill -TERM "$ec" 2>/dev/null || true
    for i in $(seq 1 10); do owned_by_me "$ec" || break; sleep 1; done
    owned_by_me "$ec" && kill -9 "$ec" 2>/dev/null || true
  fi
  rm -f "/tmp/vllm_${port}.pid"
}

stop_all() {
  stop_one "$PORT_A"
  stop_one "$PORT_B"
  local g used t0
  for g in "$GPU_A" "$GPU_B"; do
    t0=$SECONDS
    while (( SECONDS - t0 < 60 )); do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null | tr -d ' ')
      used=${used:-0}
      (( used < 2000 )) && break
      sleep 2
    done
    log "GPU$g memory now ${used:-?} MiB"
  done
}
trap stop_all EXIT
trap 'stop_all; exit 130' INT TERM

wait_ready() {
  local t0=$SECONDS
  while (( SECONDS - t0 < 480 )); do
    if curl -sf "http://127.0.0.1:${PORT_A}/v1/models" >/dev/null 2>&1 \
       && curl -sf "http://127.0.0.1:${PORT_B}/v1/models" >/dev/null 2>&1; then
      log "both servers ready after $((SECONDS - t0))s"
      return 0
    fi
    (( (SECONDS - t0) % 30 < 3 )) && log "waiting servers... $((SECONDS - t0))s"
    sleep 3
  done
  return 1
}

check_bs() { # port
  local bs
  bs=$(curl -s "http://127.0.0.1:$1/metrics" | grep -m1 -oP '[{,}]block_size="\K[0-9]+' | head -1 || true)
  [[ "$bs" == "16" ]]
}

if [[ "$DRY" == "1" ]]; then
  bash scripts/launch_server.sh --gpu "$GPU_A" --port "$PORT_A" --blocks "$BLOCKS" \
    --cpu-gib "$CPU_GIB" --evict "$EVICT" --threshold "$THRESHOLD" \
    --policy lru --max-seqs "$MAX_SEQS" --cpuset "$SERVER_CPUSET_A" --dev-mode --dry-run
  bash scripts/launch_server.sh --gpu "$GPU_B" --port "$PORT_B" --blocks "$BLOCKS" \
    --cpu-gib "$CPU_GIB" --evict "$EVICT" --threshold "$THRESHOLD" \
    --policy lru --max-seqs "$MAX_SEQS" --cpuset "$SERVER_CPUSET_B" --dev-mode --dry-run
  echo "DRY: replay $WL route=$ROUTE conc=$CONC warmup=$WARMUP max_tokens=$MAXTOK"
  echo "DRY: base-urls http://127.0.0.1:$PORT_A/v1,http://127.0.0.1:$PORT_B/v1"
  exit 0
fi

log "==================== ARM $ARM | route=$ROUTE | C$BLOCKS+${CPU_GIB}G | GPU $GPU_A/$GPU_B ===================="
stop_all

log "phase: launching servers"
bash scripts/launch_server.sh --gpu "$GPU_A" --port "$PORT_A" --blocks "$BLOCKS" \
  --cpu-gib "$CPU_GIB" --evict "$EVICT" --threshold "$THRESHOLD" \
  --policy lru --max-seqs "$MAX_SEQS" --cpuset "$SERVER_CPUSET_A" --dev-mode >>"$LOG" 2>&1
bash scripts/launch_server.sh --gpu "$GPU_B" --port "$PORT_B" --blocks "$BLOCKS" \
  --cpu-gib "$CPU_GIB" --evict "$EVICT" --threshold "$THRESHOLD" \
  --policy lru --max-seqs "$MAX_SEQS" --cpuset "$SERVER_CPUSET_B" --dev-mode >>"$LOG" 2>&1
wait_ready || { log "ERROR: servers not ready"; exit 1; }
check_bs "$PORT_A" || { log "ERROR: block_size != 16 on $PORT_A"; exit 1; }
check_bs "$PORT_B" || { log "ERROR: block_size != 16 on $PORT_B"; exit 1; }
log "block_size=16 on both ports"

log "phase: reset prefix cache"
bash scripts/reset_cache.sh "$PORT_A" "$PORT_B" >>"$LOG" 2>&1 || { log "ERROR: reset cache failed"; exit 1; }

OUT="$RAW/${ARM}.jsonl"
REPLAY_LOG="$RAW/${ARM}.log"
log "phase: replay route=$ROUTE"
bash scripts/replay.sh --workload "$WL" --port "$PORT_A" \
  --base-urls "http://127.0.0.1:${PORT_A}/v1,http://127.0.0.1:${PORT_B}/v1" \
  --route "$ROUTE" --concurrency "$CONC" --warmup "$WARMUP" \
  --max-tokens "$MAXTOK" --cpuset "$CLIENT_CPUSET" --out "$OUT" >"$REPLAY_LOG" 2>&1
RC=$?
log "replay exit=$RC lines=$(wc -l < "$OUT" 2>/dev/null || echo 0)"

{ grep -E "per-instance|requests=|prefix cache hits|throughput:|all  |miss\(0%\)|partial" "$REPLAY_LOG" || true; }

cp -f "/tmp/vllm_${PORT_A}.log" "$RAW/${ARM}_srv${PORT_A}.log" 2>/dev/null || true
cp -f "/tmp/vllm_${PORT_B}.log" "$RAW/${ARM}_srv${PORT_B}.log" 2>/dev/null || true

log "phase: stopping servers"
stop_all
log "done: $ARM"
