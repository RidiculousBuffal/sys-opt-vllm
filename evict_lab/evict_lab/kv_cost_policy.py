# SPDX-License-Identifier: Apache-2.0
"""CPU offload 层的「成本感知」淘汰策略（E3）。

思路（对应选题方向②：重算成本感知）
------------------------------------
一个前缀块的"重算成本"并不相等：**块越浅（越靠近 prompt 开头），它被后续请求复用的概率越高**。
原因是多轮会话 + 共享前缀的结构：浅块是所有会话共用的系统提示/共享主题，深块是某个会话独有的尾巴。
一旦这两类块被淘汰，代价也不同：
  * 浅块被淘汰 → 未来几乎所有请求都要重算这一整段（3.8 ms/块）；
  * 深块被淘汰 → 只有该会话的后续轮次受影响，且很可能再也不来。

所以本策略用 **块在请求中的位置（前缀深度）** 作为"未来复用概率/重算成本"的在线代理：
**淘汰时优先踢深度最大的块**（同深度按 LRU），把浅块留在 CPU 池里。

实现说明
--------
* 通过 vLLM 官方扩展点挂载，不需要改源码：
  ``--kv-transfer-config ... "eviction_policy":"DepthCostPolicy",
  "cache_policy_module_path":"evict_lab.kv_cost_policy"``
* 复用 LRU 策略的"惰性堆"结构：块被 pin 期间也能更新排序，pop 时校验是否过期。
* 环境变量 ``EVICT_LAB_COST_MODE``：
    - ``depth``（默认）：优先级 = -深度，纯成本代理
    - ``depth_freq``：优先级 = -(深度 - 4×复用次数)，给"深但反复被用到"的块留活路
"""

from __future__ import annotations

import heapq
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    order_request_keys,
)

_Entry = tuple[tuple[int, int], OffloadKey]  # (eviction_priority, seq), key

_COST_MODE = os.environ.get("EVICT_LAB_COST_MODE", "depth")
_FREQ_WEIGHT = int(os.environ.get("EVICT_LAB_COST_FREQ_WEIGHT", "4"))


@dataclass(slots=True)
class _RequestRank:
    owner: object
    cache_generation: int
    rank: int


class DepthCostPolicy(CachePolicy):
    """按"前缀深度"作为重算成本代理的淘汰策略。"""

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        self._prio: dict[OffloadKey, tuple[int, int]] = {}
        self._depth: dict[OffloadKey, int] = {}
        self._freq: dict[OffloadKey, int] = {}
        self._evictable: set[OffloadKey] = set()
        self._heap: list[_Entry] = []
        self._next_rank = 0
        self._cache_generation = 0

    # ---------------------------------------------------------------- helpers
    def _get_request_rank(self, req_context: ReqContext) -> int:
        state = req_context.get_state(_RequestRank)
        if (
            state is None
            or state.owner is not self
            or state.cache_generation != self._cache_generation
        ):
            self._next_rank += 1
            state = _RequestRank(self, self._cache_generation, self._next_rank)
            req_context.set_state(state)
        return state.rank

    def _priority(self, depth: int, freq: int, seq: int) -> tuple[int, int]:
        if _COST_MODE == "depth_freq":
            return (-(depth - _FREQ_WEIGHT * freq), seq)
        return (-depth, seq)

    def _push(self, key: OffloadKey) -> None:
        if key in self._prio:
            heapq.heappush(self._heap, (self._prio[key], key))

    def _is_current(self, entry: _Entry) -> bool:
        prio, key = entry
        return key in self._evictable and self._prio.get(key) == prio

    def _maybe_compact(self) -> None:
        if len(self._heap) < max(64, 2 * len(self._evictable)):
            return
        self._heap = [(self._prio[k], k) for k in self._evictable]
        heapq.heapify(self._heap)

    def _refresh(self, keys: Iterable[OffloadKey]) -> None:
        updated = []
        for key in keys:
            if key not in self.chunks:
                continue
            self._freq[key] = self._freq.get(key, 0) + 1
            self._next_rank += 1
            self._prio[key] = self._priority(self._depth.get(key, 0), self._freq[key], self._next_rank)
            if key in self._evictable:
                updated.append(key)
        if not updated:
            return
        if len(updated) >= max(64, len(self._evictable) // 4):
            self._heap = [(self._prio[k], k) for k in self._evictable]
            heapq.heapify(self._heap)
        else:
            for k in updated:
                self._push(k)
            self._maybe_compact()

    # ------------------------------------------------------------------- API
    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        self.chunks[key] = chunk
        position = req_context.get_offload_key_position(key)
        depth = 0 if position is None else int(position)
        self._depth[key] = depth
        self._freq.setdefault(key, 0)
        self._next_rank += 1
        self._prio[key] = self._priority(depth, self._freq[key], self._next_rank)
        if chunk.ref_cnt == 0:
            self._evictable.add(key)
            self._push(key)

    @override
    def remove(self, key: OffloadKey) -> None:
        self.chunks.pop(key, None)
        self._prio.pop(key, None)
        self._depth.pop(key, None)
        self._freq.pop(key, None)
        self._evictable.discard(key)

    @override
    def touch(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        self._refresh(reversed(list(keys)))

    @override
    def on_request_access(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> None:
        # 首次访问只更新深度（可能在更靠前的批次里先看到这块），不计入复用次数
        updated = []
        for key in keys:
            if key not in self.chunks:
                continue
            position = req_context.get_offload_key_position(key)
            if position is None:
                continue
            depth = int(position)
            if depth < self._depth.get(key, 0):
                self._depth[key] = depth
                self._next_rank += 1
                self._prio[key] = self._priority(depth, self._freq.get(key, 0), self._next_rank)
                if key in self._evictable:
                    updated.append(key)
        if updated:
            for k in updated:
                self._push(k)
            self._maybe_compact()

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        # 只有"被真正复用"的块才算一次频率访问（写进 CPU 本身不算）
        del insertion_only_keys
        self._refresh(reversed([k for k in order_request_keys(key_groups, req_context) if k in reused_keys]))

    @override
    def clear(self) -> None:
        self.chunks.clear()
        self._prio.clear()
        self._depth.clear()
        self._freq.clear()
        self._evictable.clear()
        self._heap.clear()
        self._next_rank = 0
        self._cache_generation += 1

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n == 0:
            return []

        selected: list[tuple[_Entry, ChunkStatus]] = []
        selected_keys: set[OffloadKey] = set()
        deferred: list[_Entry] = []
        while self._heap and len(selected) < n:
            entry = heapq.heappop(self._heap)
            if not self._is_current(entry):
                continue
            key = entry[1]
            if key in selected_keys:
                continue
            if key in protected:
                deferred.append(entry)
                continue
            chunk = self.chunks[key]
            assert chunk.ref_cnt == 0
            selected.append((entry, chunk))
            selected_keys.add(key)

        if len(selected) < n:
            for entry, _ in selected:
                heapq.heappush(self._heap, entry)
            for entry in deferred:
                heapq.heappush(self._heap, entry)
            return None

        for entry in deferred:
            heapq.heappush(self._heap, entry)

        out: list[tuple[OffloadKey, ChunkStatus]] = []
        for entry, chunk in selected:
            key = entry[1]
            self._evictable.remove(key)
            self.chunks.pop(key, None)
            self._prio.pop(key, None)
            self._depth.pop(key, None)
            self._freq.pop(key, None)
            out.append((key, chunk))
        self._maybe_compact()
        return out

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        self._evictable.add(key)
        self._push(key)
        self._maybe_compact()

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        self._evictable.discard(key)
