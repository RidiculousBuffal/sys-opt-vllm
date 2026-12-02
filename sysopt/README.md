# sysopt

《系统优化》课程项目：**面向 LLM 推理 KV Cache 的分层系统性能优化案例**。

- 主文档：`docs/RUNBOOK.md`（环境、Nsight 用法、实验步骤、命令、AI 协议）
- 旧实验资产：`../data/`、`../tools/`、`../evict_lab/`、`../大规模数据处理系统课程报告.md`
- 目标：在 2026-12-14 前交付「报告 + 代码 + 环境清单 + 原始/中间/结果数据 + 一键复现」

## 快速开始（确认后）

```bash
cd sysopt
source scripts/env.sh       # 统一 TMPDIR=~/tmp、VLLM_PY、MODEL_PTH
cp .env.example .env        # 填入 DEEPSEEK_API_KEY
# Step 0: 复制并修脚本、复制 workload、跑 smoke test
# Step 1: 重锚 3 组
```

## 目录

```text
docs/RUNBOOK.md      # 详细手册（先读这个）
configs/env.yaml     # 环境路径与版本
configs/experiments.yaml
harness/             # 采集/归一化/诊断/优化/验证
scripts/             # launch/replay/nsys_capture/reset
workloads/           # wl_*.jsonl
results/             # raw/nsys/ncu/bundles/ai/reports
```
