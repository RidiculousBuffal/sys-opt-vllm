#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# E2b：CPU 噪声实验（修正版）——同时隔离客户端。
#
# 背景：E2-isolated 里噪声占了 24 个逻辑核，而客户端未绑核，被调度到噪声核上，
# 客户端被拖慢 → 请求到达节奏改变 → 命中率从 84.9% 掉到 80.5%，
# 测到的是“客户端 + 请求节奏”的混合效应，不是服务端变慢。
#
# 本脚本把 node1（GPU6 所在 NUMA 节点）的 16 个物理核切成三组互不相交的 cpuset：
#   server : 16-19,48-51   （4 物理核 / 8 逻辑核，vLLM 进程树）
#   client : 20-23,52-55   （4 物理核 / 8 逻辑核，replay 客户端）
#   noise  : 24-31,56-63   （8 物理核 / 16 逻辑核，只在 isolated 臂使用）
#
# 四个臂（每臂重启服务，保证 prefix cache 从零开始）：
#   E2b_clean             无噪声 + 客户端绑核
#   E2b_contended         噪声打服务同组核 + 客户端绑核
#   E2b_isolated_unpinned 噪声打不相交核 + 客户端不绑核（复现旧问题）
#   E2b_isolated_pinned   噪声打不相交核 + 客户端绑核（修正后）
#
# 健壮性约定（2026-11-28 复盘后加固）：
#   1) 只操作本用户进程（ps -o user= 校验）；
#   2) 停服务先 TERM 再 KILL，并显式回收 EngineCore，避免孤儿进程锁显存；
#   3) perf 用标志文件正常退出，不再依赖 SIGINT 刷盘，杜绝“等到 1500s”；
#   4) cleanup 钩子回收 perf / noise / server，Ctrl-C 也安全；
#   5) 每个阶段都有日志，组间切换不再看起来像卡死。
#
# 用法：
#   bash scripts/e2b_client_isolation.sh            # 全量 4 臂
#   bash scripts/e2b_client_isolation.sh --resume   # 跳过已完成的臂
#   bash scripts/e2b_client_isolation.sh --arm E2b_clean
#   bash scripts/e2b_client_isolation.sh --dry-run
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
NOISE_CPUSET="24-31,56-63"

ARM_FILTER=""
DRY=0
RESUME=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm)     ARM_FILTER=$2; shift 2 ;;
    --resume)  RESUME=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

RAW=results/raw
mkdir -p "$RAW"
TS=$(date +%Y%m%d_%H%M%S)
SWEEP_LOG="$RAW/E2b_sweep_${TS}.log"
NOISE_PIDS="$RAW/.e2b_noise_pids.$$"
PERF_PID=""
PERF_FLAG=""
CLIENT_PID=""

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$SWEEP_LOG"; }

# 只碰自己的进程：pid 存在且属主是 $USER
owned_by_me() {
  [[ -n "${1:-}" ]] || return 1
  ps -o user= -p "$1" 2>/dev/null | tr -d '[:space:]' | grep -qx "$USER"
}

expand_cpuset() { # "16-19,48-51" -> 16 17 18 19 48 49 50 51
  local part a b
  local IFS=,
  for part in $1; do
    if [[ "$part" == *-* ]]; then
      a=${part%-*}; b=${part#*-}
      seq "$a" "$b"
    else
      echo "$part"
    fi
  done
}

stop_noise() {
  [[ -f "$NOISE_PIDS" ]] || return 0
  local p
  while read -r p; do
    owned_by_me "$p" || continue
    kill -TERM "$p" 2>/dev/null || true
  done < "$NOISE_PIDS"
  sleep 1
  while read -r p; do
    owned_by_me "$p" || continue
    kill -9 "$p" 2>/dev/null || true
  done < "$NOISE_PIDS"
  rm -f "$NOISE_PIDS"
}

start_noise() { # $1=cpuset
  stop_noise
  : > "$NOISE_PIDS"
  local c n=0
  for c in $(expand_cpuset "$1"); do
    taskset -c "$c" "$VLLM_PY" -c "while True: pass" >/dev/null 2>&1 &
    echo $! >> "$NOISE_PIDS"
    n=$((n+1))
  done
  log "noise: $n busy loops on cpuset=$1"
}

server_pid() { cat "/tmp/vllm_${PORT}.pid" 2>/dev/null || true; }

engine_pid() {
  grep -m1 -oP '\(EngineCore pid=\K[0-9]+' "/tmp/vllm_${PORT}.log" 2>/dev/null || true
}

wait_ready() {
  local t0=$SECONDS
  while (( SECONDS - t0 < 480 )); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      log "server ready after $((SECONDS - t0))s"
      return 0
    fi
    (( (SECONDS - t0) % 30 < 3 )) && log "waiting server ready... $((SECONDS - t0))s"
    sleep 3
  done
  log "ERROR: server not ready in 480s"
  return 1
}

stop_perf() {
  [[ -n "${PERF_PID:-}" ]] || return 0
  log "stopping perf pid=$PERF_PID (flag file)"
  [[ -n "${PERF_FLAG:-}" ]] && touch "$PERF_FLAG"
  local i
  for i in $(seq 1 30); do
    kill -0 "$PERF_PID" 2>/dev/null || break
    sleep 0.5
  done
  if kill -0 "$PERF_PID" 2>/dev/null; then
    log "WARN: perf did not exit in 15s, INT then KILL"
    kill -INT "$PERF_PID" 2>/dev/null || true
    sleep 2
    kill -9 "$PERF_PID" 2>/dev/null || true
  fi
  wait "$PERF_PID" 2>/dev/null || true
  PERF_PID=""
}

stop_server() {
  local p ec used t0
  p=$(server_pid)
  ec=$(engine_pid)

  if owned_by_me "$p"; then
    log "phase: stopping APIServer pid=$p (TERM)"
    kill -TERM "$p" 2>/dev/null || true
  fi
  t0=$SECONDS
  while (( SECONDS - t0 < 40 )); do
    curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 || break
    sleep 1
  done
  if owned_by_me "$p"; then
    local i
    for i in $(seq 1 5); do
      owned_by_me "$p" || break
      sleep 1
    done
  fi
  if owned_by_me "$p"; then
    log "phase: APIServer pid=$p still alive after 5s grace, KILL"
    kill -9 "$p" 2>/dev/null || true
  fi

  if owned_by_me "$ec"; then
    log "phase: EngineCore pid=$ec still alive, TERM then KILL"
    kill -TERM "$ec" 2>/dev/null || true
    local j
    for j in $(seq 1 10); do
      owned_by_me "$ec" || break
      sleep 1
    done
    owned_by_me "$ec" && kill -9 "$ec" 2>/dev/null || true
  fi

  # 等显存释放，并显式报告进度，避免“看起来卡死”
  log "phase: waiting GPU$GPU memory release..."
  t0=$SECONDS
  while (( SECONDS - t0 < 90 )); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | tr -d ' ')
    used=${used:-0}
    (( used < 2000 )) && break
    (( (SECONDS - t0) % 10 < 2 )) && log "  GPU$GPU still ${used} MiB, ${SECONDS}-${t0}s"
    sleep 2
  done
  log "phase: GPU$GPU memory now ${used:-?} MiB"
  rm -f "/tmp/vllm_${PORT}.pid"
}

cleanup() {
  [[ "${DRY:-0}" == "1" ]] && return 0
  stop_perf
  stop_noise
  if owned_by_me "$CLIENT_PID"; then
    log "phase: stopping replay client pid=$CLIENT_PID"
    kill -TERM "$CLIENT_PID" 2>/dev/null || true
    sleep 1
    owned_by_me "$CLIENT_PID" && kill -9 "$CLIENT_PID" 2>/dev/null || true
  fi
  stop_server
  [[ -n "${PERF_FLAG:-}" ]] && rm -f "$PERF_FLAG"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

arm_done() { # 已完成的臂：jsonl 足够长且有非空 perf
  local name=$1
  [[ -s "$RAW/${name}.jsonl" ]] || return 1
  [[ $(wc -l < "$RAW/${name}.jsonl") -ge 1000 ]] || return 1
  [[ -s "$RAW/${name}_perf.txt" ]] || return 1
  return 0
}

run_arm() { # $1=name $2=noise_mode(none|same|disjoint) $3=client_cpuset("" = unpinned)
  local name=$1 noise_mode=$2 client_cpuset=$3
  local out="$RAW/${name}.jsonl"
  local arm_log="$RAW/${name}.log"
  local aff="$RAW/${name}_affinity.txt"

  log "==================== ARM $name | noise=$noise_mode | client_cpuset=${client_cpuset:-unpinned} ===================="
  if [[ "$DRY" == "1" ]]; then
    echo "DRY: launch_server --gpu $GPU --port $PORT --blocks 1024 --cpu-gib 4 --evict arc --threshold 2 --policy lru --max-seqs 8 --cpuset $SERVER_CPUSET"
    echo "DRY: replay --workload $WL --port $PORT --concurrency $CONC --warmup $WARMUP --out $out --cpuset ${client_cpuset:-<none>}"
    echo "DRY: noise=$noise_mode (same -> $SERVER_CPUSET, disjoint -> $NOISE_CPUSET)"
    return 0
  fi

  if [[ "$RESUME" == "1" ]] && arm_done "$name"; then
    log "resume: skip $name (jsonl + perf already present)"
    return 0
  fi

  stop_server
  log "phase: launching server"
  bash scripts/launch_server.sh --gpu "$GPU" --port "$PORT" \
    --blocks 1024 --cpu-gib 4 --evict arc --threshold 2 \
    --policy lru --max-seqs 8 --cpuset "$SERVER_CPUSET" >>"$SWEEP_LOG" 2>&1
  local sp; sp=$(server_pid)
  log "server pid=$sp gpu=$GPU port=$PORT cpuset=$SERVER_CPUSET"
  wait_ready || { stop_server; return 1; }

  # KV 语义自检：block_size 必须是 16
  # 注意：cache_config_info 同一行还有 hash_block_size="16"，
  # 必须用 [}{,] 锚定标签边界，否则 -oP 会把两个匹配都打出来。
  local bs
  bs=$(curl -s "http://127.0.0.1:${PORT}/metrics" | grep -m1 -oP '[{,}]block_size="\K[0-9]+' | head -1 || true)
  log "block_size=${bs:-none} num_gpu_blocks=$(curl -s http://127.0.0.1:${PORT}/metrics | grep -c num_gpu_blocks)"
  if [[ "$bs" != "16" ]]; then
    log "ERROR: block_size=${bs:-none} != 16, abort arm"
    stop_server
    return 1
  fi

  case "$noise_mode" in
    none)     : ;;
    same)     start_noise "$SERVER_CPUSET" ;;
    disjoint) start_noise "$NOISE_CPUSET" ;;
    *) log "ERROR: bad noise mode $noise_mode"; stop_server; return 1 ;;
  esac
  sleep 3

  local ec; ec=$(engine_pid)
  log "EngineCore pid=$ec"

  # perf：用标志文件让 `perf stat` 正常退出并刷盘（不依赖 SIGINT）
  local perf_out="$RAW/${name}_perf.txt"
  rm -f "$perf_out"
  PERF_FLAG="$RAW/.perf_stop.${name}.$$"
  rm -f "$PERF_FLAG"
  PERF_PID=""
  if [[ -n "$ec" ]] && owned_by_me "$ec"; then
    perf stat -p "$ec" \
      -e task-clock,cycles,instructions,cache-misses,dTLB-load-misses,page-faults,context-switches,cpu-migrations \
      -o "$perf_out" -- bash -c "while [[ ! -f '$PERF_FLAG' ]]; do sleep 1; done" \
      >/dev/null 2>&1 &
    PERF_PID=$!
    log "perf attached pid=$PERF_PID -> $perf_out"
  else
    log "WARN: no EngineCore pid, skip perf"
  fi

  log "phase: replay start"
  local replay_cmd=(bash scripts/replay.sh --workload "$WL" --port "$PORT" \
    --concurrency "$CONC" --warmup "$WARMUP" --out "$out")
  [[ -n "$client_cpuset" ]] && replay_cmd+=(--cpuset "$client_cpuset")
  "${replay_cmd[@]}" >"$arm_log" 2>&1 &
  local cpid=$!
  CLIENT_PID=$cpid
  sleep 6
  {
    echo "# arm=$name ts=$TS"
    echo "# server cpuset=$SERVER_CPUSET client_cpuset=${client_cpuset:-unpinned}"
    echo "# noise_mode=$noise_mode noise_cpuset=$([[ $noise_mode == same ]] && echo "$SERVER_CPUSET" || { [[ $noise_mode == disjoint ]] && echo "$NOISE_CPUSET" || echo none; })"
    echo "# loadavg=$(cat /proc/loadavg)"
    echo "## server($(server_pid)): $(taskset -pc "$(server_pid)" 2>&1)"
    echo "## client($cpid): $(taskset -pc "$cpid" 2>&1)"
    if [[ -f "$NOISE_PIDS" ]]; then
      echo "## noise pids=$(wc -l < "$NOISE_PIDS")"
      while read -r p; do
        ps -p "$p" -o pid=,cmd= 2>/dev/null | head -1
      done < "$NOISE_PIDS"
    fi
  } > "$aff"

  local rc=0
  wait "$cpid" || rc=$?
  CLIENT_PID=""
  log "replay exit=$rc lines=$(wc -l < "$out" 2>/dev/null || echo 0)"

  log "phase: stopping perf"
  stop_perf
  [[ -n "$PERF_FLAG" ]] && rm -f "$PERF_FLAG"

  stop_noise
  if [[ -s "$perf_out" ]]; then
    log "perf: $(grep -E 'task-clock|cycles|instructions|context-switches|cpu-migrations' "$perf_out" | tr '\n' ' ')"
  else
    log "WARN: perf output empty or missing: $perf_out"
  fi
  log "---- $name summary ----"
  { grep -E "requests=|prefix cache hits|throughput:|all  |miss\(0%\)|partial" "$arm_log" || true; } | tee -a "$SWEEP_LOG"
  log "phase: arm done, releasing server"
  stop_server
  return "$rc"
}

if [[ -n "$ARM_FILTER" ]]; then
  case "$ARM_FILTER" in
    E2b_clean)             run_arm E2b_clean none "$CLIENT_CPUSET" ;;
    E2b_contended)         run_arm E2b_contended same "$CLIENT_CPUSET" ;;
    E2b_isolated_unpinned) run_arm E2b_isolated_unpinned disjoint "" ;;
    E2b_isolated_pinned)   run_arm E2b_isolated_pinned disjoint "$CLIENT_CPUSET" ;;
    *) echo "unknown arm: $ARM_FILTER" >&2; exit 2 ;;
  esac
else
  run_arm E2b_clean none "$CLIENT_CPUSET"
  run_arm E2b_contended same "$CLIENT_CPUSET"
  run_arm E2b_isolated_unpinned disjoint ""
  run_arm E2b_isolated_pinned disjoint "$CLIENT_CPUSET"
fi

log "sweep done -> $SWEEP_LOG"
