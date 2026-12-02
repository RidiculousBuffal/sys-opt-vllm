#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# 参数化启动一个 vLLM 服务，用于复现 results/2026-11-16_anchor.md 里任意一轮实验。
# 只做"把参数拼成命令行"这件事，不隐藏任何 flag —— 加 --dry-run 会打印完整命令。
#
# 例（最优配置，GPU6 :8000）：
#   scripts/launch_server.sh --gpu 6 --port 8000 --blocks 1024 --cpu-gib 4 \
#       --evict arc --threshold 2 --policy lru --max-seqs 8
#
# 例（NUMA A/B 的 bound 臂）：
#   scripts/launch_server.sh --gpu 6 --port 8000 --blocks 1024 --cpu-gib 4 \
#       --evict arc --threshold 2 --policy lru --max-seqs 8 --numa 1
#
# 例（只把 API 父进程钉到 node0，EngineCore 仍由 --numa-bind 拉到 node1）：
#   scripts/launch_server.sh ... --numa 1 --cpuset 0-15,32-47
#
set -euo pipefail

# 统一 TMPDIR / VLLM_PY / MODEL_PTH
source "$(dirname "$0")/env.sh" 2>/dev/null || true

GPU=6
PORT=8085
BLOCKS=1024
BLOCK_SIZE=16        # vLLM 0.34 默认 64；固定 16 以对齐旧实验的 KV 语义
CPU_GIB=0            # 0 = 不开 offload
EVICT=lru            # CPU 层策略：lru | arc
THRESHOLD=1          # store_threshold：2 = "复用≥2 次才下沉"
POLICY=lru           # GPU 层插件策略：lru | clock | dupid | clock_dupid
HASH=sha256          # sha256 | xxhash | sha256_cbor | xxhash_cbor
NUMA=0               # 1 = 开 --numa-bind（vLLM 默认关闭）
CPUSET=""            # 非空则用 taskset -c 钉住整个进程树（子进程可被 numactl 再改）
NUMACTL=""           # 非空则用 numactl 包住整个命令，如 "--cpunodebind=1 --membind=1"
MAX_SEQS=8
LFU_SAMPLE=""       # EVICT_LAB_LFU_SAMPLE（0 = 全扫精确 LFU）
LFU_AGING=""        # EVICT_LAB_LFU_AGING（每 N 次淘汰折半；0 = 不老化）
DEV_MODE=0           # 1 = VLLM_SERVER_DEV_MODE（开启 /reset_prefix_cache 等调试端点）
PROFILE_CUDA=0       # 1 = 开启 vLLM CUDA profiler（配合 nsys capture-range）
NSYS_OUT=""          # 非空则用 nsys profile 包住整个命令，输出到该前缀
DRY=0
VLLM_BIN=${VLLM_BIN:-/data/zlc/miniconda3/envs/vllm/bin/vllm}
MODEL_PTH=${MODEL_PTH:-/data/zlc/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28}
SERVED_NAME=""
TP=1
PP=1
GPU_MEM_UTIL=""
MAX_MODEL_LEN=8192
EAGER=0
ATTN_BACKEND=""
ATTN_CONFIG=""
KV_DTYPE=""
QUANT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)        GPU=$2; shift 2 ;;
    --port)       PORT=$2; shift 2 ;;
    --model)      MODEL_PTH=$2; shift 2 ;;
    --served-name) SERVED_NAME=$2; shift 2 ;;
    --tp)         TP=$2; shift 2 ;;
    --pp)         PP=$2; shift 2 ;;
    --gpu-mem-util) GPU_MEM_UTIL=$2; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN=$2; shift 2 ;;
    --enforce-eager) EAGER=1; shift ;;
    --attention-backend) ATTN_BACKEND=$2; shift 2 ;;
    --attention-config)  ATTN_CONFIG=$2; shift 2 ;;
    --kv-cache-dtype)    KV_DTYPE=$2; shift 2 ;;
    --quantization)      QUANT=$2; shift 2 ;;
    --blocks)     BLOCKS=$2; shift 2 ;;
    --block-size) BLOCK_SIZE=$2; shift 2 ;;
    --cpu-gib)    CPU_GIB=$2; shift 2 ;;
    --evict)      EVICT=$2; shift 2 ;;
    --threshold)  THRESHOLD=$2; shift 2 ;;
    --policy)     POLICY=$2; shift 2 ;;
    --hash)       HASH=$2; shift 2 ;;
    --numa)       NUMA=$2; shift 2 ;;
    --cpuset)     CPUSET=$2; shift 2 ;;
    --numactl)    NUMACTL=$2; shift 2 ;;
    --max-seqs)   MAX_SEQS=$2; shift 2 ;;
    --lfu-sample) LFU_SAMPLE=$2; shift 2 ;;
    --lfu-aging)  LFU_AGING=$2; shift 2 ;;
    --dev-mode)   DEV_MODE=1; shift ;;
    --profiler)   [[ "$2" == "cuda" ]] && PROFILE_CUDA=1 || PROFILE_CUDA=0; shift 2 ;;
    --nsys)       NSYS_OUT=$2; shift 2 ;;
    --dry-run)    DRY=1; shift ;;
    -h|--help)    sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

# 兼容旧实验：默认服务名保持不变；换模型时用 --served-name 显式指定
[[ -n "$SERVED_NAME" ]] || SERVED_NAME=Qwen2.5-7B-Instruct

cmd=("$VLLM_BIN" serve "$MODEL_PTH"
  --served-model-name "$SERVED_NAME"
  --tensor-parallel-size "$TP"
  --pipeline-parallel-size "$PP"
  --enable-prefix-caching
  --block-size "$BLOCK_SIZE"
  --max-num-seqs "$MAX_SEQS"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-batched-tokens 8192
  --enable-prompt-tokens-details
  --enable-per-request-metrics
  --kv-cache-metrics --kv-cache-metrics-sample 0.05
  --prefix-caching-hash-algo "$HASH"
  --disable-log-requests
  --port "$PORT")

# BLOCKS=0 表示不覆盖，由 vLLM 按显存自动估算（14B TP/PP 实验用）
if [[ "$BLOCKS" -gt 0 ]]; then cmd+=(--num-gpu-blocks-override "$BLOCKS"); fi
if [[ -n "$GPU_MEM_UTIL" ]]; then cmd+=(--gpu-memory-utilization "$GPU_MEM_UTIL"); fi
if [[ "$EAGER" == "1" ]]; then cmd+=(--enforce-eager); fi
if [[ -n "$ATTN_BACKEND" ]]; then cmd+=(--attention-backend "$ATTN_BACKEND"); fi
if [[ -n "$ATTN_CONFIG" ]]; then cmd+=(--attention-config "$ATTN_CONFIG"); fi
if [[ -n "$KV_DTYPE" ]]; then cmd+=(--kv-cache-dtype "$KV_DTYPE"); fi
if [[ -n "$QUANT" ]]; then cmd+=(--quantization "$QUANT"); fi

if [[ "$CPU_GIB" -gt 0 ]]; then
  cmd+=(--kv-offloading-size "$CPU_GIB"
        --kv-offloading-backend native
        --kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"eviction_policy\":\"$EVICT\",\"store_threshold\":$THRESHOLD}}")
fi

if [[ "$NUMA" == "1" ]]; then cmd+=(--numa-bind); else cmd+=(--no-numa-bind); fi

if [[ "$PROFILE_CUDA" == "1" ]]; then
  cmd+=(--profiler-config '{"profiler":"cuda"}')
fi

if [[ -n "$NUMACTL" ]]; then
  # shellcheck disable=SC2206
  cmd=(numactl $NUMACTL "${cmd[@]}")
fi

if [[ -n "$CPUSET" ]]; then
  cmd=(taskset -c "$CPUSET" "${cmd[@]}")
fi

# nsys 放最外层：只采 /start_profile → /stop_profile 之间的窗口
if [[ -n "$NSYS_OUT" ]]; then
  cmd=(nsys profile
        --trace=cuda,nvtx,osrt
        --cuda-graph-trace=node
        --capture-range=cudaProfilerApi
        --capture-range-end=stop
        --sample=none
        --force-overwrite=true
        -o "$NSYS_OUT"
        "${cmd[@]}")
fi

# 扩展环境变量（策略参数）
extra_env=()
[[ -n "$LFU_SAMPLE" ]] && extra_env+=("EVICT_LAB_LFU_SAMPLE=$LFU_SAMPLE")
[[ -n "$LFU_AGING" ]] && extra_env+=("EVICT_LAB_LFU_AGING=$LFU_AGING")
[[ "$DEV_MODE" == "1" ]] && extra_env+=("VLLM_SERVER_DEV_MODE=1")

# 环境变量（与历史实验一致：固定 PYTHONHASHSEED 使 non-crypto hash 可复现）
envprefix="CUDA_VISIBLE_DEVICES=$GPU EVICT_LAB_POLICY=$POLICY PYTHONHASHSEED=0 ${extra_env[*]:-}"

if [[ "$DRY" == "1" ]]; then
  echo "# GPU=$GPU PORT=$PORT BLOCKS=$BLOCKS BLOCK_SIZE=$BLOCK_SIZE CPU_GIB=$CPU_GIB EVICT=$EVICT THRESHOLD=$THRESHOLD POLICY=$POLICY HASH=$HASH NUMA=$NUMA CPUSET=${CPUSET:-none} NUMACTL=${NUMACTL:-none} MAX_SEQS=$MAX_SEQS LFU_SAMPLE=${LFU_SAMPLE:-default} LFU_AGING=${LFU_AGING:-default} DEV_MODE=$DEV_MODE PROFILE_CUDA=$PROFILE_CUDA NSYS=${NSYS_OUT:-none} TP=$TP PP=$PP MODEL=$MODEL_PTH SERVED=$SERVED_NAME MAXLEN=$MAX_MODEL_LEN UTIL=${GPU_MEM_UTIL:-default} EAGER=$EAGER ATTN=${ATTN_BACKEND:-none} ATTN_CFG=${ATTN_CONFIG:-none} KVDTYPE=${KV_DTYPE:-auto} QUANT=${QUANT:-none}"
  printf '%s ' "$envprefix"
  for a in "${cmd[@]}"; do
    if [[ "$a" == *\"* || "$a" == *" "* ]]; then printf "'%s' " "$a"; else printf '%s ' "$a"; fi
  done
  echo
  exit 0
fi

nohup env CUDA_VISIBLE_DEVICES="$GPU" EVICT_LAB_POLICY="$POLICY" PYTHONHASHSEED=0 \
  ${extra_env[@]+"${extra_env[@]}"} "${cmd[@]}" > "/tmp/vllm_${PORT}.log" 2>&1 &
echo $! > "/tmp/vllm_${PORT}.pid"
echo "started pid=$(cat /tmp/vllm_${PORT}.pid) port=$PORT log=/tmp/vllm_${PORT}.log"
echo "wait for: curl -s http://127.0.0.1:${PORT}/metrics | grep -c num_gpu_blocks"
