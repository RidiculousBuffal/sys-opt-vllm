#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# 14B 模型的 TP / PP 对照：一张 24GB 卡放不下 Qwen3-14B，必须跨两张卡。
# 同一模型、同一负载、同一并发点，只改变并行方式，并按并发扫描观察
# “流水线填充（micro-batch）”对 PP 吞吐的影响。
#
# 例：
#   bash scripts/parallel_runs.sh --mode tp            # TP=2
#   bash scripts/parallel_runs.sh --mode pp            # PP=2
#   bash scripts/parallel_runs.sh --mode tp1-oom       # 单卡载入，预期 OOM
#
# 每轮开始前重置 prefix cache；客户端并发 1/2/4/8/16 依次扫描。
set -uo pipefail

cd "$(dirname "$0")/.."
source scripts/env.sh

MODE=""
CONCS="1 2 4 8 16"
SESSIONS=40
PORT=8085
GPU_LIST="6,7"
MODEL_ROOT=/data/zlc/huggingface/hub/models--Qwen--Qwen3-14B
SERVED=Qwen3-14B
MAXLEN=8192
MAXSEQS=32
UTIL=0.90
BLOCK_SIZE=16
WL=workloads/wl_lmsys_m2.jsonl
MAXTOK=128
RAW=results/raw
mkdir -p "$RAW"
TS=$(date +%Y%m%d_%H%M%S)
LOG="$RAW/parallel_${TS}.log"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)       MODE=$2; shift 2 ;;
    --concs)      CONCS=$2; shift 2 ;;
    --sessions)   SESSIONS=$2; shift 2 ;;
    --port)       PORT=$2; shift 2 ;;
    --gpus)       GPU_LIST=$2; shift 2 ;;
    --max-len)    MAXLEN=$2; shift 2 ;;
    --max-seqs)   MAXSEQS=$2; shift 2 ;;
    --util)       UTIL=$2; shift 2 ;;
    --workload)   WL=$2; shift 2 ;;
    -h|--help)    sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$MODE" ]] || { echo "--mode tp|pp|tp1-oom is required" >&2; exit 2; }

MODEL=$(ls -d "$MODEL_ROOT"/snapshots/*/ 2>/dev/null | head -1)
[[ -n "$MODEL" ]] || { echo "model snapshot not found under $MODEL_ROOT" >&2; exit 2; }

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

owned_by_me() {
  [[ -n "${1:-}" ]] || return 1
  ps -o user= -p "$1" 2>/dev/null | tr -d '[:space:]' | grep -qx "$USER"
}
pid_of() { cat "/tmp/vllm_$1.pid" 2>/dev/null || true; }
ec_of() { grep -m1 -oP '\(EngineCore pid=\K[0-9]+' "/tmp/vllm_$1.log" 2>/dev/null || true; }

stop_one() { # port
  local port=$1 p ec t0 i
  p=$(pid_of "$port"); ec=$(ec_of "$port")
  if owned_by_me "$p"; then kill -TERM "$p" 2>/dev/null || true; fi
  t0=$SECONDS
  while (( SECONDS - t0 < 60 )); do owned_by_me "$p" || break; sleep 1; done
  owned_by_me "$p" && kill -9 "$p" 2>/dev/null || true
  if owned_by_me "$ec"; then
    kill -TERM "$ec" 2>/dev/null || true
    for i in $(seq 1 15); do owned_by_me "$ec" || break; sleep 1; done
    owned_by_me "$ec" && kill -9 "$ec" 2>/dev/null || true
  fi
  rm -f "/tmp/vllm_${port}.pid"
}

wait_gpus_free() {
  local g used t0
  for g in ${GPU_LIST//,/ }; do
    t0=$SECONDS
    while (( SECONDS - t0 < 90 )); do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null | tr -d ' ')
      used=${used:-0}
      (( used < 2000 )) && break
      sleep 2
    done
    log "GPU$g memory now ${used:-?} MiB"
  done
}

stop_all() { stop_one "$PORT"; wait_gpus_free; }
trap stop_all EXIT
trap 'stop_all; exit 130' INT TERM

block_size_of() {
  curl -s "http://127.0.0.1:$1/metrics" | grep -m1 -oP '[{,}]block_size="\K[0-9]+' | head -1 || true
}

wait_ready() { # timeout_s
  local t0=$SECONDS lim=$1
  while (( SECONDS - t0 < lim )); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      log "server ready after $((SECONDS - t0))s"
      return 0
    fi
    (( (SECONDS - t0) % 30 < 3 )) && log "waiting server... $((SECONDS - t0))s"
    sleep 3
  done
  return 1
}

log "==================== MODE $MODE | model=$(basename "$MODEL") | GPUs $GPU_LIST ===================="
stop_all

# ---------------------------------------------------------------- single-card OOM
if [[ "$MODE" == "tp1-oom" ]]; then
  log "phase: single-card load (expect OOM)"
  bash scripts/launch_server.sh --gpu "$GPU_LIST" --port "$PORT" --model "$MODEL" \
    --served-name "$SERVED" --tp 1 --pp 1 --blocks 0 --max-model-len "$MAXLEN" \
    --max-seqs 8 --gpu-mem-util "$UTIL" --block-size "$BLOCK_SIZE" --policy lru \
    --cpuset 16-19,48-51 --dev-mode >>"$LOG" 2>&1
  p=$(pid_of "$PORT")
  t0=$SECONDS
  while (( SECONDS - t0 < 420 )); do
    curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && break
    owned_by_me "$p" || break
    (( (SECONDS - t0) % 30 < 3 )) && log "waiting single-card load... $((SECONDS - t0))s"
    sleep 3
  done
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    log "UNEXPECTED: single-card server started"
  else
    log "single-card failed as expected; last log lines:"
    grep -iE "out of memory|No available memory|CUDA out of memory|ValueError|RuntimeError|Error" \
      "/tmp/vllm_${PORT}.log" | tail -8 | tee -a "$LOG"
    cp -f "/tmp/vllm_${PORT}.log" "$RAW/P_tp1_oom_srv.log" 2>/dev/null || true
  fi
  stop_all
  log "done: tp1-oom"
  exit 0
fi

# ---------------------------------------------------------------- launch
case "$MODE" in
  tp) PAR=(--tp 2 --pp 1) ;;
  pp) PAR=(--tp 1 --pp 2) ;;
  *)  echo "--mode tp|pp|tp1-oom" >&2; exit 2 ;;
esac

log "phase: launching $MODE"
bash scripts/launch_server.sh --gpu "$GPU_LIST" --port "$PORT" --model "$MODEL" \
  --served-name "$SERVED" "${PAR[@]}" --blocks 0 --max-model-len "$MAXLEN" \
  --max-seqs "$MAXSEQS" --gpu-mem-util "$UTIL" --block-size "$BLOCK_SIZE" \
  --policy lru --cpuset 16-19,48-51 --dev-mode >>"$LOG" 2>&1
wait_ready 600 || { log "ERROR: server not ready"; tail -20 "/tmp/vllm_${PORT}.log" | tee -a "$LOG"; exit 1; }

bs=$(block_size_of "$PORT")
[[ "$bs" == "$BLOCK_SIZE" ]] || { log "ERROR: block_size=$bs"; exit 1; }
log "block_size=$BLOCK_SIZE | kv_blocks=$(curl -s "http://127.0.0.1:$PORT/metrics" | grep -m1 -oP 'vllm:cache_config_info\{[^}]*num_gpu_blocks="\K[0-9]+' || echo '?')"

# 记录启动日志里的显存/块数信息
grep -E "GPU KV cache size|Maximum concurrency|Memory profiling" "/tmp/vllm_${PORT}.log" | tail -4 | tee -a "$LOG"

# ---------------------------------------------------------------- sweep
for c in $CONCS; do
  ARM="P_${MODE}_c${c}"
  OUT="$RAW/${ARM}.jsonl"
  RLOG="$RAW/${ARM}.log"
  log "phase: $ARM"
  bash scripts/reset_cache.sh "$PORT" >>"$LOG" 2>&1 || { log "ERROR: reset cache failed"; exit 1; }
  bash scripts/replay.sh --workload "$WL" --port "$PORT" --concurrency "$c" \
    --warmup "$c" --sessions "$SESSIONS" --max-tokens "$MAXTOK" --no-think \
    --model "$SERVED" --cpuset 24-27,56-59 --out "$OUT" >"$RLOG" 2>&1
  log "replay exit=$? lines=$(wc -l < "$OUT" 2>/dev/null || echo 0)"
  grep -E "requests=|prefix cache hits|throughput:|  all|  miss\(" "$RLOG" | sed 's/^/    /' | tee -a "$LOG"
done

cp -f "/tmp/vllm_${PORT}.log" "$RAW/${MODE}_srv.log" 2>/dev/null || true
log "phase: stopping server"
stop_all
log "done: $MODE"
