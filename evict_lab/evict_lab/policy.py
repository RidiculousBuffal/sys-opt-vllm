# SPDX-License-Identifier: Apache-2.0
"""GPU 侧淘汰策略实现。

策略：
  lru          基线（不 patch）—— 用于等价性验证
  clock        CLOCK / second-chance：命中过的块有第二次机会（SIEVE 的变体）
  dupid        冗余块优先淘汰：同一 hash 还有副本的块立刻淘汰（缓存损失为 0）
  clock_dupid  两者结合：冗余块优先，其余用 CLOCK

实现要点：
* 只在 EngineCore（scheduler）进程生效；patch 的目标是 `BlockPool` 实例方法。
* `free_blocks` 覆盖：保持 vLLM 的引用计数/跨池语义，只改变「插队头还是队尾」。
* `clock` 需要「跳过带 visited 位的块」，因此覆盖 `get_new_blocks`（复制原逻辑 +
  二次机会循环），并保证终止（最多轮转一圈）。
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import time
from array import array

logger = logging.getLogger("evict_lab")


def _stats_path(policy: str) -> str:
    return f"/tmp/evict_lab_{policy}_{os.getpid()}.json"


def _dump_stats(st, policy: str) -> None:
    path = _stats_path(policy)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "policy": policy,
                    "pid": os.getpid(),
                    "ts": time.time(),
                    "num_blocks": st.n,
                    "evictions": st.evict,
                    "dup_evictions": st.dup_evict,
                    "rotations": st.rotate,
                    "agings": getattr(st, "aging", 0),
                    "sample_k": getattr(st, "sample_k", 0),
                    "aging_every": getattr(st, "aging_every", 0),
                },
                f,
            )
    except Exception:
        pass


def _pick_gdsf_victim(q, H):
    """GDSF：选 H 最小的块（全扫空闲队列；n=1024 时约 80 µs/次）。

    与 LFU 的采样不同，GDSF 的 H 随时间"通胀"（每次淘汰把 L 抬到受害者的 H），
    所以只看队头一段会系统性偏袒新块 —— 必须全扫才能体现"价值密度"。
    """
    tail = q.fake_free_list_tail
    best = None
    best_h = float("inf")
    b = q.fake_free_list_head.next_free_block
    while b is not None and b is not tail:
        h = H[b.block_id]
        if h < best_h:
            best, best_h = b, h
        b = b.next_free_block
    return best


def _pick_lfu_victim(q, freq, sample_k: int):
    """从空闲队列的头部开始采样 sample_k 个候选，返回要淘汰的块（或 None）。

    * 队头是 LRU 端 → 同频时天然按 LRU 兜底，不需要额外结构；
    * 非缓存块（block_hash is None，没有可复用内容）直接选中，不参与比较；
    * 返回的块可能不在队头，调用方必须用 `q.remove(victim)` 而不是 `popleft()`。
    """
    head = q.fake_free_list_head
    tail = q.fake_free_list_tail
    best = None
    best_f = 1 << 30
    b = head.next_free_block
    seen = 0
    while b is not None and b is not tail and seen < sample_k:
        if b.block_hash is None:
            return b
        f = freq[b.block_id]
        if f < best_f:
            best, best_f = b, f
        b = b.next_free_block
        seen += 1
    return best


class _State:
    """按 block_id 索引的策略元数据（无 Python 对象分配）。"""

    __slots__ = ("visited", "freq", "n", "evict", "dup_evict", "rotate", "last_log",
                 "aging", "sample_k", "aging_every", "H", "L")

    def __init__(self, n: int):
        self.n = n
        self.visited = bytearray(n)  # 命中过 = 1（CLOCK 的第二机会位）
        self.freq = array("H", [0]) * n  # 命中次数（饱和到 65535）
        self.evict = 0
        self.dup_evict = 0
        self.rotate = 0
        self.last_log = time.time()
        # ---- LFU + aging（E1）----
        self.aging = 0        # 已执行的 aging 轮数
        self.sample_k = 0     # 每次淘汰的候选采样数（0 = 未启用 lfu）
        self.aging_every = 0  # 每 N 次淘汰折半一次（0 = 不老化 = 复现灾难）
        # ---- GDSF（E3）----
        self.H = array("f", [0.0]) * n  # 每个块的价值水位 H = L + freq
        self.L = 0.0                    # 全局通胀水位：每次淘汰设为受害者的 H

    def hit(self, bid: int) -> None:
        self.visited[bid] = 1
        if self.freq[bid] < 65535:
            self.freq[bid] += 1

    def maybe_log(self, policy: str) -> None:
        now = time.time()
        if now - self.last_log >= 30.0:
            self.last_log = now
            _dump_stats(self, policy)  # 落盘，不依赖终端日志
            print(
                f"[evict_lab] policy={policy} evictions={self.evict} "
                f"dup_evictions={self.dup_evict} rotations={self.rotate} "
                f"agings={self.aging}",
                flush=True,
            )


def _age(st: _State) -> None:
    """aging：所有频率计数右移一位（周期性衰减）。

    没有 aging 的 LFU 会把"曾经热"的块永久钉死（仿真实测 −35pp）：
    热点前缀把 1024 块占满后，新会话内容一律进不来。
    折半让"近期不再被访问"的块自然降级，同时保留相对次序。
    """
    f = st.freq
    for i in range(st.n):
        if f[i]:
            f[i] >>= 1
    st.aging += 1


def install(policy: str) -> None:
    from vllm.v1.core.block_pool import BlockPool

    if getattr(BlockPool, "_evict_lab_installed", False):
        return
    BlockPool._evict_lab_installed = True
    print(f"[evict_lab] install(policy={policy}) pid={os.getpid()}", flush=True)

    use_dupid = policy in ("dupid", "clock_dupid")
    use_clock = policy in ("clock", "clock_dupid")
    use_lfu = policy in ("lfu_aging", "lfu")
    use_gdsf = policy == "gdsf"

    # LFU 参数（环境变量可覆盖，便于做 aging 周期消融）
    lfu_sample_k = int(os.environ.get("EVICT_LAB_LFU_SAMPLE", "16"))
    # aging_every=0 表示"不老化"，用于复现无 aging 的灾难性退化
    lfu_aging_every = int(os.environ.get("EVICT_LAB_LFU_AGING", "4096"))
    if policy == "lfu":
        lfu_aging_every = 0

    orig_free = BlockPool.free_blocks
    orig_touch = BlockPool.touch
    orig_get = BlockPool.get_new_blocks

    def _state(pool) -> _State:
        st = getattr(pool, "_evict_lab_state", None)
        if st is None:
            st = _State(pool.num_gpu_blocks)
            pool._evict_lab_state = st
            print(
                f"[evict_lab] init state: {pool.num_gpu_blocks} blocks, policy={policy}",
                flush=True,
            )
            atexit.register(_dump_stats, st, policy)
        return st

    # ------------------------------------------------------------ hit
    def touch(self, blocks):
        st = _state(self)
        for b in blocks:
            if not b.is_null:
                st.hit(b.block_id)
                if use_gdsf:
                    st.H[b.block_id] = st.L + st.freq[b.block_id]
        return orig_touch(self, blocks)

    # ------------------------------------------------------------ free / insert
    def _is_duplicate(self, block) -> bool:
        """同一 hash 还有其它副本 → 淘汰它不会让任何 hash 失效。"""
        h = block.block_hash
        if h is None:
            return False
        ent = self.cached_block_hash_to_block._cache.get(h)
        return isinstance(ent, dict) and len(ent) > 1

    def free_blocks(self, ordered_blocks):
        if not use_dupid:
            return orig_free(self, ordered_blocks)

        st = _state(self)
        evict_first: list = []
        evict_last: list = []
        other_pools: dict = {}
        dup_hashes: set = set()  # 同一批里每个 hash 最多牺牲 1 个副本
        for block in ordered_blocks:
            if block.is_null:
                continue
            if block.pool is not None and block.pool is not self:
                other_pools.setdefault(block.pool, []).append(block)
                continue
            block.ref_cnt -= 1
            if block.ref_cnt != 0:
                continue
            if block.block_hash is None or not self.enable_caching:
                evict_first.append(block)  # 非缓存块：LIFO 复用（vLLM 原语义）
            elif _is_duplicate(self, block) and block.block_hash not in dup_hashes:
                dup_hashes.add(block.block_hash)
                st.dup_evict += 1
                evict_first.append(block)  # 冗余副本：优先淘汰，零损失（只牺牲一份）
            else:
                evict_last.append(block)  # 正常：进队尾（LRU 语义）
        self.free_block_queue.prepend_n(evict_first)
        self.free_block_queue.append_n(evict_last)
        for pool, blocks in other_pools.items():
            pool.free_blocks(blocks)

    # ------------------------------------------------------------ allocate / evict
    def _get_new_blocks_lfu(pool, num_blocks: int):
        """LFU + aging：采样近似（Redis 式）——每次淘汰从队头取 k 个候选，选频率最低者。

        不做全表扫描：k=16 时单次淘汰是 O(k)，与 O(1024) 全扫相比既够准又便宜。
        队头是 LRU 端，所以"频率相同"时天然退化为 LRU（tie-break 不需要额外结构）。
        """
        if num_blocks > pool.get_num_free_blocks():
            raise ValueError("Cannot get %d free blocks from the pool" % num_blocks)

        st = _state(pool)
        st.sample_k = lfu_sample_k
        st.aging_every = lfu_aging_every
        q = pool.free_block_queue
        ret = []
        while len(ret) < num_blocks:
            best = _pick_lfu_victim(q, st.freq, lfu_sample_k)
            if best is None:
                best = q.popleft()  # 兜底：队列为空说明调用方判断有误
            else:
                q.remove(best)

            if pool.enable_caching:
                pool._maybe_evict_cached_block(best)
            assert best.ref_cnt == 0
            best.ref_cnt += 1
            if pool.metrics_collector:
                pool.metrics_collector.on_block_allocated(best)

            # 新内容不继承旧内容的频率/访问位，否则高频块会"传染"给新数据
            st.freq[best.block_id] = 0
            st.visited[best.block_id] = 0
            st.evict += 1
            ret.append(best)

            if lfu_aging_every > 0 and st.evict % lfu_aging_every == 0:
                _age(st)

        if pool._reuse_watchers:
            pool._notify_reuse(ret)
        st.maybe_log(policy)
        return ret

    def _get_new_blocks_gdsf(pool, num_blocks: int):
        """GDSF：每次淘汰 H 最小的块，并把 L 抬到它的 H（经典 GreedyDual-Size-Frequency）。"""
        if num_blocks > pool.get_num_free_blocks():
            raise ValueError("Cannot get %d free blocks from the pool" % num_blocks)

        st = _state(pool)
        q = pool.free_block_queue
        ret = []
        while len(ret) < num_blocks:
            best = _pick_gdsf_victim(q, st.H)
            if best is None:
                best = q.popleft()
            else:
                q.remove(best)

            if pool.enable_caching:
                pool._maybe_evict_cached_block(best)
            assert best.ref_cnt == 0
            best.ref_cnt += 1
            if pool.metrics_collector:
                pool.metrics_collector.on_block_allocated(best)

            # GDSF：L 抬到"刚被淘汰者"的价位；新内容拿到 H = L + 1（永远比死掉的那个高一档）
            if st.evict > 0:
                st.L = st.H[best.block_id]
            st.freq[best.block_id] = 1
            st.H[best.block_id] = st.L + 1.0
            st.visited[best.block_id] = 0
            st.evict += 1
            ret.append(best)

        if pool._reuse_watchers:
            pool._notify_reuse(ret)
        st.maybe_log(policy)
        return ret

    def get_new_blocks(self, num_blocks: int):
        if use_gdsf:
            return _get_new_blocks_gdsf(self, num_blocks)
        if use_lfu:
            return _get_new_blocks_lfu(self, num_blocks)
        if not use_clock:
            return orig_get(self, num_blocks)

        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        st = _state(self)
        q = self.free_block_queue
        ret: list = []
        budget = q.num_free_blocks  # 最多轮转一圈，保证终止
        while len(ret) < num_blocks:
            block = q.popleft()
            if (
                block.block_hash is not None
                and st.visited[block.block_id]
                and budget > 0
            ):
                st.visited[block.block_id] = 0
                st.rotate += 1
                budget -= 1
                q.append(block)  # 第二次机会：挪到队尾
                continue
            if self.enable_caching:
                self._maybe_evict_cached_block(block)
            # 内容被丢弃后，"第二次机会"也一并清零，否则新内容会白拿一次机会
            st.visited[block.block_id] = 0
            assert block.ref_cnt == 0
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_allocated(block)
            ret.append(block)
            st.evict += 1

        if self._reuse_watchers:
            self._notify_reuse(ret)
        st.maybe_log(policy)
        return ret

    BlockPool.touch = touch
    BlockPool.free_blocks = free_blocks
    BlockPool.get_new_blocks = get_new_blocks
