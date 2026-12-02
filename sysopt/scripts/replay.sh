#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# 回放一个 workload 到指定服务，输出请求级 jsonl + 1 Hz metrics csv。
# 例：
#   scripts/replay.sh --workload data/wl_lmsys_m2.jsonl --port 8000 \
#       --concurrency 8 --warmup 8 --out data/run_m2_gpu6_c1024_w8_off4g_t2_lru.jsonl
#
# 客户端绑核（OS 噪声实验必用）：
#   scripts/replay.sh ... --cpuset 20-23,52-55
#
# 说明：--warmup 建议等于 --concurrency（每个 worker 先热一个会话），
# 否则第一个测量请求是冷启动，A/B 两臂的冷启动时机会不同。
set -euo pipefail

# 统一 TMPDIR / VLLM_PY / MODEL_PTH
source "$(dirname "$0")/env.sh" 2>/dev/null || true

WORKLOAD=""
PORT=8000
CONC=8
WARMUP=0
OUT=""
MAXTOK=128
HOST=127.0.0.1
BASE_URLS=""
ROUTE=""
CPUSET=""          # 非空则用 taskset 钉住客户端进程（含其线程）
SESSIONS=0
NOTHINK=0
MODEL_NAME=""
PY=${VLLM_PY:-/data/zlc/miniconda3/envs/vllm/bin/python}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workload)    WORKLOAD=$2; shift 2 ;;
    --port)        PORT=$2; shift 2 ;;
    --concurrency) CONC=$2; shift 2 ;;
    --warmup)      WARMUP=$2; shift 2 ;;
    --out)         OUT=$2; shift 2 ;;
    --max-tokens)  MAXTOK=$2; shift 2 ;;
    --sessions)    SESSIONS=$2; shift 2 ;;
    --no-think)    NOTHINK=1; shift ;;
    --model)       MODEL_NAME=$2; shift 2 ;;
    --base-urls)   BASE_URLS=$2; shift 2 ;;
    --route)       ROUTE=$2; shift 2 ;;
    --cpuset)      CPUSET=$2; shift 2 ;;
    --dry-run)     DRY=1; shift ;;
    -h|--help)     sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$WORKLOAD" && -n "$OUT" ]] || { echo "--workload and --out are required" >&2; exit 2; }
[[ "$WARMUP" == "0" ]] && WARMUP=$CONC

cmd=("$PY" tools/serve_client.py
  --workload "$WORKLOAD"
  --base-url "http://${HOST}:${PORT}/v1"
  --concurrency "$CONC"
  --warmup-sessions "$WARMUP"
  --max-tokens-cap "$MAXTOK"
  --out "$OUT")
[[ -n "$BASE_URLS" ]] && cmd+=(--base-urls "$BASE_URLS")
[[ -n "$ROUTE" ]] && cmd+=(--route "$ROUTE")
[[ "$SESSIONS" -gt 0 ]] && cmd+=(--sessions "$SESSIONS")
[[ "$NOTHINK" == "1" ]] && cmd+=(--no-think)
[[ -n "$MODEL_NAME" ]] && cmd+=(--model "$MODEL_NAME")

# 客户端绑核：OS 噪声实验里客户端也是系统的一部分，
# 不隔离客户端就会把“客户端被拖慢 → 请求节奏变化”混进服务端指标。
if [[ -n "$CPUSET" ]]; then
  cmd=(taskset -c "$CPUSET" "${cmd[@]}")
fi

if [[ "${DRY:-0}" == "1" ]]; then echo "${cmd[*]}"; exit 0; fi
exec "${cmd[@]}"
