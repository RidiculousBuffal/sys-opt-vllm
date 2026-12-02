#!/usr/bin/env bash
# 清空两个实例的 prefix cache（含 offload 外部缓存），用于同一批服务上连续跑多组冷启动实验。
# 需要服务用 --dev-mode 启动（VLLM_SERVER_DEV_MODE=1）。
set -euo pipefail
PORTS=${*:-"8000 8001"}
for p in $PORTS; do
  ok=0
  for i in $(seq 1 20); do
    r=$(curl -s -X POST --max-time 10 "http://127.0.0.1:${p}/reset_prefix_cache?reset_external=true" || true)
    if [[ "$r" == *'"success":true'* ]]; then ok=1; break; fi
    sleep 2
  done
  if [[ "$ok" == "1" ]]; then echo ":$p reset ok"; else echo ":$p reset FAILED ($r)"; exit 1; fi
done
