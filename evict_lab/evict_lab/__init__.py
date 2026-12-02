# SPDX-License-Identifier: Apache-2.0
"""evict_lab — vLLM 0.33 的 GPU 侧 prefix-KV 淘汰策略实验室（out-of-tree plugin）。

入口：`vllm.general_plugins`（所有进程都会加载）。
选择策略：环境变量 `EVICT_LAB_POLICY`（兼容 `VLLM_EVICT_POLICY`）
∈ {lru, clock, dupid, clock_dupid, lfu_aging, lfu, gdsf}。

* `lfu_aging`：LFU + 周期性 aging（`EVICT_LAB_LFU_SAMPLE=0` 表示全扫精确 LFU）
* `gdsf`：GreedyDual-Size-Frequency（价值密度）—— 每次淘汰 H 最小的块，L 抬到受害者的 H
* `lfu`：同上但**不老化**，用于复现"无 aging 的 LFU 灾难性退化"
* 参数：`EVICT_LAB_LFU_SAMPLE`（采样候选数，默认 16）、`EVICT_LAB_LFU_AGING`（每 N 次淘汰折半，默认 4096）

设计约束（按 vllm 0.33.0 代码核对）：
* `BlockPool.free_blocks(ordered_blocks)` 决定「块回收后进队头还是队尾」，
  队头 = 下一个被淘汰的块（`get_new_blocks` 用 `popleft_n`）。
* `BlockPool.touch(blocks)` 是唯一的命中入口。
* `KVCacheBlock` 是 `@dataclass(slots=True)`，不能挂动态属性 →
  状态放在 `bytearray`/`array` 里，按 `block_id` 索引。
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger("evict_lab")

_POLICIES = ("lru", "clock", "dupid", "clock_dupid", "lfu_aging", "lfu", "gdsf")


def _policy_from_env() -> str:
    # 用非 VLLM_ 前缀，避免 vLLM 的「未知环境变量」告警；仍兼容旧名。
    for key in ("EVICT_LAB_POLICY", "VLLM_EVICT_POLICY"):
        val = os.environ.get(key)
        if val:
            return val.strip().lower()
    return "lru"


def register() -> None:
    """entry point：必须可重入，延迟 import。"""
    policy = _policy_from_env()
    # vLLM 的 logger 层级可能不传播 INFO，这里用 print 保证一定能看到
    print(f"[evict_lab] register() policy={policy}", flush=True)
    if policy not in _POLICIES:
        raise ValueError(f"EVICT_LAB_POLICY={policy!r} 不支持，可选 {_POLICIES}")
    if policy == "lru":
        return
    from evict_lab.policy import install

    install(policy)
