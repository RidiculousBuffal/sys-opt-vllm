# scripts（Step 0 从 ../scripts 复制并修改）

| 脚本 | 改动 |
| --- | --- |
| `launch_server.sh` | `PY`/`MODEL_PTH` 走环境变量；新增 `--profiler cuda` 透传 `--profiler-config` |
| `replay.sh` | `PY` 改为 `${VLLM_PY:-/data/zlc/miniconda3/envs/vllm/bin/python}` |
| `reset_cache.sh` | 保持不变（需要 `--dev-mode`） |
| `nsys_capture.sh` | 新增：包住 launch + start/stop profile + stats |
| `perf_capture.sh` | 新增：按 PID 采 `perf stat` + `numastat` |

硬编码旧路径 `/home/zlc/anaconda3/envs/vllm/bin/python` 必须删除。
