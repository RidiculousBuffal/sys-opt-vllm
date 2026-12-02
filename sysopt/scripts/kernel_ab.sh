#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# 单实例算子选核 A/B：按给定注意力后端 / FA split 上限 / graph 开关启动服务，
# 回放一份负载，保存请求级数据与服务端日志。
#
# 例：
#   bash scripts/kernel_ab.sh --arm K_attn_fi_m2 --workload workloads/wl_lmsys_m2.jsonl \
#     --sessions 40 --concurrency 8 --attention-backend FLASHINFER
#   bash scripts/kernel_ab.sh --arm K_split8_s2 --workload workloads/wl_decode_s2.jsonl \
#     --sessions 64 --concurrency 8 --max-tokens 512 \
#     --attention-config '{"flash_attn_max_num_splits_for_cuda_graph":8}'
set -uo pipefail

cd "$(dirname "$0")/.."
source scripts/env.sh

ARM=""
WL=workloads/wl_lmsys_m2.jsonl
SESSIONS=40
CONC=8
MAXTOK=128
BLOCKS=1024
CPU_GIB=4
MAX_SEQS=8
GPU=6
PORT=8085
ATTN=""
ATTN_CFG=""
KVDTYPE=""
EAGER=0
QUANT=""
TEXT=0
CPUSET="16-19,48-51"
RAW=results/raw
mkdir -p "$RAW"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm)        ARM=$2; shift 2 ;;
    --workload)   WL=$2; shift 2 ;;
    --sessions)   SESSIONS=$2; shift 2 ;;
    --concurrency) CONC=$2; shift 2 ;;
    --max-tokens) MAXTOK=$2; shift 2 ;;
    --blocks)     BLOCKS=$2; shift 2 ;;
    --cpu-gib)    CPU_GIB=$2; shift 2 ;;
    --max-seqs)   MAX_SEQS=$2; shift 2 ;;
    --gpu)        GPU=$2; shift 2 ;;
    --port)       PORT=$2; shift 2 ;;
    --attention-backend) ATTN=$2; shift 2 ;;
    --attention-config)  ATTN_CFG=$2; shift 2 ;;
    --kv-cache-dtype)    KVDTYPE=$2; shift 2 ;;
    --quantization)      QUANT=$2; shift 2 ;;
    --eager)      EAGER=1; shift ;;
    --text)       TEXT=1; shift ;;
    -h|--help)    sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$ARM" ]] || { echo "--arm is required" >&2; exit 2; }

LOG="$RAW/${ARM}.log"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

owned_by_me() {
  [[ -n "${1:-}" ]] || return 1
  ps -o user= -p "$1" 2>/dev/null | tr -d '[:space:]' | grep -qx "$USER"
}
pid_of() { cat "/tmp/vllm_$1.pid" 2>/dev/null || true; }

stop_one() {
  local port=$1 p ec t0 i
  p=$(pid_of "$port")
  ec=$(grep -m1 -oP '\(EngineCore pid=\K[0-9]+' "/tmp/vllm_${port}.log" 2>/dev/null || true)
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

cleanup() {
  stop_one "$PORT"
  local t0 used
  t0=$SECONDS
  while (( SECONDS - t0 < 60 )); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')
    used=${used:-0}
    (( used < 2000 )) && break
    sleep 2
  done
  log "GPU$GPU memory now ${used:-?} MiB"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

log "==================== ARM $ARM | attn=${ATTN:-auto} cfg=${ATTN_CFG:-none} kv=${KVDTYPE:-auto} eager=$EAGER ===================="
cleanup

EXTRA=()
[[ -n "$ATTN" ]] && EXTRA+=(--attention-backend "$ATTN")
[[ -n "$ATTN_CFG" ]] && EXTRA+=(--attention-config "$ATTN_CFG")
[[ -n "$KVDTYPE" ]] && EXTRA+=(--kv-cache-dtype "$KVDTYPE")
[[ -n "$QUANT" ]] && EXTRA+=(--quantization "$QUANT")
[[ "$EAGER" == "1" ]] && EXTRA+=(--enforce-eager)

bash scripts/launch_server.sh --gpu "$GPU" --port "$PORT" --blocks "$BLOCKS" \
  --cpu-gib "$CPU_GIB" --evict arc --threshold 2 --policy lru --max-seqs "$MAX_SEQS" \
  --cpuset "$CPUSET" --dev-mode "${EXTRA[@]}" >>"$LOG" 2>&1

READY=0
T0=$SECONDS
while (( SECONDS - T0 < 480 )); do
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then READY=1; break; fi
  sleep 3
done
if [[ "$READY" != "1" ]]; then
  log "ERROR: server not ready after $((SECONDS - T0))s"
  # 失败时立刻固化现场，避免 /tmp 日志被后续运行覆盖
  cp -f "/tmp/vllm_${PORT}.log" "$RAW/${ARM}_srv_fail.log" 2>/dev/null || true
  { ss -ltnp 2>/dev/null | grep ":${PORT}" || echo "port ${PORT}: not listening"; } | tee -a "$LOG"
  tail -25 "/tmp/vllm_${PORT}.log" 2>/dev/null | sed 's/^/    /' | tee -a "$LOG"
  exit 1
fi
log "server ready after $((SECONDS - T0))s"

# 记录实际选中的后端与关键配置
grep -E "attention backend|Using .*attention backend|Cudagraph|torch.compile" "/tmp/vllm_${PORT}.log" \
  | tail -4 | tee -a "$LOG"

bash scripts/reset_cache.sh "$PORT" >>"$LOG" 2>&1 || { log "ERROR: reset cache failed"; exit 1; }

OUT="$RAW/${ARM}.jsonl"
RLOG="$RAW/${ARM}_replay.log"
if [[ "$TEXT" == "1" ]]; then
  $VLLM_PY harness/collect_texts.py --base-url "http://127.0.0.1:${PORT}/v1" \
    --workload "$WL" --sessions "$SESSIONS" --max-tokens "$MAXTOK" \
    --out "$RAW/${ARM}_text.jsonl" >"$RLOG" 2>&1
  RC=$?
  log "text collect exit=$RC lines=$(wc -l < "$RAW/${ARM}_text.jsonl" 2>/dev/null || echo 0)"
else
  bash scripts/replay.sh --workload "$WL" --port "$PORT" --concurrency "$CONC" \
    --warmup "$CONC" --sessions "$SESSIONS" --max-tokens "$MAXTOK" \
    --cpuset 24-27,56-59 --out "$OUT" >"$RLOG" 2>&1
  RC=$?
  log "replay exit=$RC lines=$(wc -l < "$OUT" 2>/dev/null || echo 0)"
  grep -E "requests=|prefix cache hits|throughput:|  all|  partial" "$RLOG" | sed 's/^/    /' | tee -a "$LOG"
fi

cp -f "/tmp/vllm_${PORT}.log" "$RAW/${ARM}_srv.log" 2>/dev/null || true
log "done: $ARM"
