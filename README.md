# 显存受限情况下 LLM 推理服务分层性能优化

## PDF 报告位置


- **[系统优化课程报告_512195903121_周立成.pdf](./系统优化课程报告_512195903121_周立成.pdf)**



## 1. 仓库目录结构

```text
.
├── README.md                 
├── 系统优化课程报告_512195903121_周立成.pdf  
├── sysopt/                    
│   ├── configs/
│   │   ├── env.yaml           
│   │   └── experiments.yaml  
│   ├── workloads/             # 负载
│   ├── scripts/               
│   ├── harness/               # AI诊断相关
│   ├── tools/
│   │   └── serve_client.py   
│   └── .env.example           
├── evict_lab/               
├── patches/                   
│   └── 0001-splitk-triton-gemm.patch
└── report_latex/              
    ├── main.tex
    ├── Makefile
    ├── sections/
    ├── figure/
   
```

> **原始实验数据获取**：
> - **网盘链接**：https://pan.baidu.com/s/1APkINeHuQMrhheC0NnZeog?pwd=vsft （提取码：`vsft`）
> - 下载解压后放置于 `sysopt/results/` 即可直接运行 `sysopt/harness/` 下的分析、画图与诊断脚本

## 2. 实验环境与依赖

### 2.1 硬件平台

| 组件 | 规格 |
| --- | --- |
| CPU | 双路 Intel Xeon Gold 6326（共 64 物理核 / 128 线程，双 NUMA 节点） |
| GPU | 2 × NVIDIA RTX 3090（24 GiB GDDR6X，位于 NUMA node1，PCIe 互联） |
| 主机内存 | DDR4（支持 `numactl` 本地/远端节点内存绑定测试） |

### 2.2 软件与工具依赖

| 组件 | 版本 / 说明 |
| --- | --- |
| 操作系统 | 24.04.2 LTS (GNU/Linux 6.8.0-78-generic x86_64) 支持 `perf stat`、`numactl`、`taskset` / `cpuset`） |
| Python | 3.10 |
| PyTorch / CUDA | `torch == 2.11.0+cu128`，CUDA `12.8` |
| 推理引擎 | `vllm == 0.34.1`（`0.34.1.dev0+g62d4bc3c7`） |
| GPU 剖析工具 | NVIDIA Nsight Systems (`nsys`) 与 Nsight Compute (`ncu`，CUDA 12.8 配套版本) |
| 算子与分析依赖 | `triton`、`numpy`、`pandas`、`matplotlib`、`pyyaml`、`openai` / `httpx` |
| 模型权重 | `Qwen2.5-7B-Instruct`（单卡主实验）、`Qwen3-14B`（多卡并行实验） |

## 3. 环境初始化与模型准备

### 3.1 下载模型与配置环境变量

请先使用 `hf download` 下载模型权重，并配置环境变量

```bash
# 1. 下载模型权重（需先安装 huggingface_hub：pip install -U huggingface_hub）
hf download Qwen/Qwen2.5-7B-Instruct --local-dir /path/to/models/Qwen2.5-7B-Instruct
# （可选）若复现第 3.6 节多卡并行实验，还需下载 14B 模型
hf download Qwen/Qwen3-14B --local-dir /path/to/models/Qwen3-14B

# 2. 进入 sysopt 并导出本机环境变量
cd sysopt
export MODEL_PTH=/path/to/models/Qwen2.5-7B-Instruct
export VLLM_PY=$(which python)
export VLLM_BIN=$(which vllm)
# 若本机 GPU 编号为 0/1，可覆盖默认卡号（默认 SYSOPT_GPU_A=6, SYSOPT_GPU_B=7）
export SYSOPT_GPU_A=0
export SYSOPT_GPU_B=1

source scripts/env.sh

# 3. 若需运行 LLM 辅助诊断（diagnose.py --planner llm），配置 DeepSeek API Key
cp .env.example .env
# 编辑 .env 填入 DEEPSEEK_API_KEY=<your_key>

# 4. （可选）安装 GPU 侧 KV 淘汰策略插件
pip install -e ../evict_lab

# 5. 创建临时目录（避免 nsys/ncu 写满系统 /tmp）
mkdir -p ~/tmp results/{raw,nsys,ncu,bundles,ai,reports}

# 6. 检查实验端口是否空闲（vllm serve 默认使用 8085，双实例路由使用 8085 与 8086）
ss -tlnp | grep -E '8085|8086' || echo "8085/8086 端口空闲"
```

### 3.2 vLLM 源码构建与 split-K 内核 Patch

我们的 vLLM 基于官方 **`releases/v0.34.0`** 分支构建（<https://github.com/vllm-project/vllm/tree/releases/v0.34.0>）。第 3.5 节的 Triton 两阶段 `split-K` 算子实验（分支 `opt/splitk`）需要在该分支上应用仓库内的补丁并可编辑重编译：

```bash
git clone -b releases/v0.34.0 https://github.com/vllm-project/vllm.git
cd vllm
git checkout -b opt/splitk

git am /path/to/repo/patches/0001-splitk-triton-gemm.patch
uv pip install -e . --torch-backend=auto
```

构建完成后，启动服务端时注入 `VLLM_SPLITK_GEMM=1` 即可开启算子替换（不设置则默认走原生 cuBLASLt）。



## 4. 实验复现步骤与命令

所有实验均在 `sysopt/` 目录下执行，建议固定 `--block-size 16` 与 `PYTHONHASHSEED=0`。

### 4.1 负载准备（Workloads）

仓库 `sysopt/workloads/` 已内置全部 4 份评测负载：
- `wl_prefill_s1.jsonl`（**S1** 长输入，平均约 3,000 token）
- `wl_decode_s2.jsonl`（**S2** 长输出，上限 512 token）
- `wl_lmsys_m2.jsonl`（**S3** 多轮前缀争抢，400 会话 / 1,476 轮，含 64 段 1,024-token Zipf 共享前缀）
- `wl_wildchat_m3_drift.jsonl`（**S4** 热点漂移，400 会话 / 1,582 轮）

如需重新生成合成负载 `S1` / `S2`：
```bash
python harness/make_workloads.py
```

### 4.2 生命周期拆解与硬件剖析（第 2 章）

```bash
# 1. S1~S4 全生命周期五阶段耗时拆解（入口 / 排队 / Prefill / Decode / 返回）
bash scripts/lifecycle_runs.sh
python harness/lifecycle_budget.py

# 2. Nsight Systems 运行轨迹采集（剔除模型加载与 CUDA Graph 捕获阶段）
bash scripts/nsys_scenario.sh
python harness/kernel_mix.py

# 3. Nsight Compute 算子微架构剖析（对应代表性 GEMM 形状）
bash scripts/ncu_gemm_probe.sh
python harness/parse_ncu.py

# 4. 主机层对照：NUMA 本地/远端绑定与 CPU 抢核隔离（S5）
bash scripts/e2b_client_isolation.sh
python harness/e2b_summary.py
```

### 4.3 分层优化实验（第 3 章）

```bash
# 1. CPU 内存扩展与准入控制（C1024 无扩展 vs C1024+4G，ARC + store_threshold=2）
bash scripts/e3_offload.sh
python harness/e3_summary.py

# 2. 双实例前缀亲和路由（C768+1G 与 C1024+4G 下的轮询 vs 前缀哈希路由）
bash scripts/routing_ab.sh
python harness/routing_analysis.py

# 3. 多卡并行切分（Qwen3-14B：TP=2 vs PP=2，并发 1~16 扫描）
bash scripts/parallel_runs.sh
python harness/parallel_analysis.py

# 4. 算子层 Roofline 基准与 Triton split-K 内核微基准 + 端到端 A/B 测试
python harness/gemm_roofline.py
python harness/splitk_gemv.py
bash scripts/kernel_ab.sh
python harness/splitk_ab_analysis.py
```


### 4.4 自动化归一化与混合诊断（第 4 章）

```bash
# 1. 将 raw JSONL / Prometheus CSV / perf / numastat / nsys 归一化为统一证据包
python harness/build_bundles.py

# 2. 规则层诊断与 DeepSeek LLM 归因（仅在有效样本上运行）
python harness/diagnose.py --planner rule --require-valid --bundle results/bundles/S4_drift.json
python harness/diagnose.py --planner llm  --require-valid --bundle results/bundles/S4_drift.json

```
