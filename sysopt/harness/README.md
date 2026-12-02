# harness

| 文件 | 职责 |
| --- | --- |
| `build_bundles.py` | 把 run 的 JSONL/metrics/perf/numastat/nsys 归一化成 `profile_bundle.json`（含 evidence 与 validity） |
| `diagnose.py` | 规则打分 + DeepSeek 解释；输出带证据 id 的 top-k，支持 `--require-valid` |
| `analyze_runs.py` | 请求级 JSONL 的通用汇总（hit/TTFT/ITL/吞吐） |
| `kernel_mix.py` | 从 nsys `cuda_gpu_kern_sum` 聚合 GEMM/attention/KV/other 占比 |
| `s4_drift.py` | S4 的 per-epoch 指标 + sqlite GPU 空洞分析 |
| `e2b_summary.py` | E2b 四组噪声配置的对比表 |
| `e3_summary.py` | E3 offload 开/关的对比表（含 perf 计数） |
| `lifecycle_budget.py` | 入口/排队/prefill/decode/返回五段预算 + 堆叠图 |
| `routing_analysis.py` | 双实例路由：全局/每实例命中、前缀局部性、负载倾斜 |
| `parallel_analysis.py` | 14B TP/PP 并发扫描：吞吐、TTFT/ITL、PP/TP 效率与气泡 |
| `gemm_roofline.py` | linear 形状的 GEMM roofline：TFLOPS、GB/s、TN/NT 布局对比 |
| `gemm_ncu.py` | 单形状 GEMM 驱动，配合 `scripts/ncu_gemm_probe.sh` 做 NCU 采样 |
| `kernel_matrix_analysis.py` | P1 选核矩阵：attention 后端、split-KV、graph 对比 |
| `splitk_gemv.py` | split-K Triton 微基准与配置扫描 |
| `splitk_ab_analysis.py` | split-K 端到端配对分析 |
| `collect_texts.py` / `compare_texts.py` | 输出一致性样本与对比 |
| `make_workloads.py` | 生成 S1（长 prompt）/S2（长输出）负载 |
| `make_figures.py` | 报告图表（kernel 构成、S4 epoch、E3、TTFT CDF） |
| `appendix_tables.py` | 生成附录 C 的完整数据表 |
| `env_manifest.py` | 写 `results/env_manifest.json` |
| `data_manifest.py` | 写 `results/reports/data_manifest.md`（含 sha256） |
| `parse_ncu.py` | 解析 ncu 明细 CSV |

约定：

- 所有 run 的原始数据落 `results/raw/`，nsys/ncu 落 `results/nsys/`、`results/ncu/`；
- 每个 bundle 带 `validity`；`invalid` 的 run 不进入诊断评估；
- profiling 中间文件统一写入 `~/tmp`，不使用 `/tmp`。
