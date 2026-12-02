# SPDX-License-Identifier: Apache-2.0
"""evict_lab 策略单测（E0/E1/E3）。

覆盖：
* `_State` 的频率计数与 aging（折半）语义；
* `_pick_lfu_victim` 的采样行为（不修改队列、同频退化 LRU、非缓存块优先）；
* `DepthCostPolicy`（CPU 层成本感知策略）的淘汰顺序、protected、原子失败、pin/unpin。

运行: python -m pytest evict_lab/tests/test_policies.py -q
（无 pytest 时: python evict_lab/tests/test_policies.py）
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from evict_lab.policy import _age, _pick_lfu_victim, _State  # noqa: E402


# ------------------------------------------------------------------ fakes
class FakeBlock:
    __slots__ = ("block_id", "block_hash", "prev_free_block", "next_free_block", "ref_cnt")

    def __init__(self, block_id, hashed=True):
        self.block_id = block_id
        self.block_hash = f"h{block_id}" if hashed else None
        self.prev_free_block = None
        self.next_free_block = None
        self.ref_cnt = 0


class FakeQueue:
    """最小可用的双向链表 + remove/popleft，语义与 vLLM 的 FreeKVCacheBlockQueue 一致。"""

    def __init__(self, blocks):
        self.fake_free_list_head = FakeBlock(-1)
        self.fake_free_list_tail = FakeBlock(-2)
        self.blocks = list(blocks)
        self.num_free_blocks = len(self.blocks)
        head, tail = self.fake_free_list_head, self.fake_free_list_tail
        prev = head
        for b in self.blocks:
            prev.next_free_block = b
            b.prev_free_block = prev
            prev = b
        prev.next_free_block = tail
        tail.prev_free_block = prev

    def order(self):
        out, b = [], self.fake_free_list_head.next_free_block
        while b is not self.fake_free_list_tail:
            out.append(b.block_id)
            b = b.next_free_block
        return out

    def remove(self, block):
        block.prev_free_block.next_free_block = block.next_free_block
        block.next_free_block.prev_free_block = block.prev_free_block
        block.prev_free_block = block.next_free_block = None
        self.num_free_blocks -= 1

    def popleft(self):
        b = self.fake_free_list_head.next_free_block
        assert b is not self.fake_free_list_tail, "empty"
        self.remove(b)
        return b


class FakeCtx:
    def __init__(self, positions):
        self.positions = positions
        self.state = {}

    def get_offload_key_position(self, key):
        return self.positions.get(key)

    def get_state(self, cls):
        return self.state.get(cls)

    def set_state(self, cls, value):
        self.state[cls] = value


def fake_chunk(chunk_id=0, ref_cnt=0):
    from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus

    c = ChunkStatus(chunk_id)
    c.ref_cnt = ref_cnt
    return c


# ------------------------------------------------------------------ tests
def test_aging_halves():
    st = _State(8)
    vals = [0, 1, 2, 4, 8, 65535, 0, 3]
    for i, v in enumerate(vals):
        st.freq[i] = v
    _age(st)
    assert list(st.freq) == [0, 0, 1, 2, 4, 32767, 0, 1]
    assert st.aging == 1
    _age(st)
    assert list(st.freq) == [0, 0, 0, 1, 2, 16383, 0, 0]


def test_pick_lfu_victim_sampling():
    blocks = [FakeBlock(i) for i in range(8)]
    q = FakeQueue(blocks)
    st = _State(8)
    for i, f in enumerate([9, 7, 5, 3, 1, 8, 6, 4]):
        st.freq[i] = f
    # 采样 3 个：队头是 0,1,2 → 频率 9,7,5 → 选 2
    assert _pick_lfu_victim(q, st.freq, 3).block_id == 2
    # 采样 8 个：全局最小是 4（freq=1）
    assert _pick_lfu_victim(q, st.freq, 8).block_id == 4
    # 不能修改队列
    assert q.order() == list(range(8))
    assert q.num_free_blocks == 8


def test_pick_lfu_victim_prefers_noncached():
    blocks = [FakeBlock(i) for i in range(4)]
    blocks[2].block_hash = None  # 第 3 个是非缓存块
    q = FakeQueue(blocks)
    st = _State(4)
    for i in range(4):
        st.freq[i] = 0  # 全相同
    assert _pick_lfu_victim(q, st.freq, 4).block_id == 2


def test_pick_lfu_victim_tie_breaks_by_queue_order():
    blocks = [FakeBlock(i) for i in range(4)]
    q = FakeQueue(blocks)
    st = _State(4)  # 全部 freq=0 → 应选队头（最久未用）
    assert _pick_lfu_victim(q, st.freq, 4).block_id == 0


def test_depth_cost_evicts_deepest_first():
    from evict_lab.kv_cost_policy import DepthCostPolicy

    pol = DepthCostPolicy(cache_capacity=8)
    keys = [f"k{d}" for d in range(4)]
    ctx = FakeCtx({k: d for d, k in enumerate(keys)})
    for d, k in enumerate(keys):
        pol.insert(k, fake_chunk(chunk_id=d, ref_cnt=0), ctx)

    out = pol.evict(1, protected=set())
    assert [k for k, _ in out] == ["k3"], out           # 最深优先
    out = pol.evict(2, protected=set())
    assert [k for k, _ in out] == ["k2", "k1"], out      # 次深
    assert pol.get("k0") is not None


def test_depth_cost_respects_protected_and_is_atomic():
    from evict_lab.kv_cost_policy import DepthCostPolicy

    pol = DepthCostPolicy(cache_capacity=8)
    keys = [f"k{d}" for d in range(3)]
    ctx = FakeCtx({k: d for d, k in enumerate(keys)})
    for d, k in enumerate(keys):
        pol.insert(k, fake_chunk(chunk_id=d, ref_cnt=0), ctx)

    out = pol.evict(1, protected={"k2"})
    assert [k for k, _ in out] == ["k1"], out            # 跳过被保护的 k2

    pol2 = DepthCostPolicy(cache_capacity=8)
    ctx2 = FakeCtx({k: d for d, k in enumerate(keys)})
    for d, k in enumerate(keys):
        pol2.insert(k, fake_chunk(chunk_id=d, ref_cnt=0), ctx2)
    before = {k: pol2.get(k) for k in keys}
    assert pol2.evict(10, protected=set()) is None       # 请求超过可用数量
    assert {k: pol2.get(k) for k in keys} == before      # 原子：状态不变


def test_depth_cost_pin_blocks_eviction():
    from evict_lab.kv_cost_policy import DepthCostPolicy

    pol = DepthCostPolicy(cache_capacity=8)
    keys = ["a", "b"]
    ctx = FakeCtx({"a": 0, "b": 1})
    pol.insert("a", fake_chunk(0, ref_cnt=0), ctx)
    pol.insert("b", fake_chunk(1, ref_cnt=1), ctx)   # 被 pin，不可淘汰
    out = pol.evict(1, protected=set())
    assert [k for k, _ in out] == ["a"]
    # 真实的 vLLM 顺序：ref_cnt 先归零，再调 mark_evictable
    pol.get("b").ref_cnt = 0
    pol.mark_evictable("b")
    out = pol.evict(1, protected=set())
    assert [k for k, _ in out] == ["b"]


def test_depth_cost_reuse_protects_in_depth_freq_mode(monkeypatch=None):
    """depth_freq 模式下，深但被频繁复用的块应比"深且冷"的块活得久。"""
    import importlib

    import evict_lab.kv_cost_policy as mod

    mod._COST_MODE = "depth_freq"
    mod._FREQ_WEIGHT = 4
    try:
        pol = mod.DepthCostPolicy(cache_capacity=8)
        ctx = FakeCtx({"hot": 10, "cold": 10})
        pol.insert("hot", fake_chunk(0, 0), ctx)
        pol.insert("cold", fake_chunk(1, 0), ctx)
        for _ in range(5):
            pol.touch(["hot"], ctx)          # hot 复用 5 次 → 优先级高于 cold
        out = pol.evict(1, protected=set())
        assert [k for k, _ in out] == ["cold"], out
    finally:
        mod._COST_MODE = "depth"


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print("all passed" if not fails else f"{fails} failed")
    raise SystemExit(1 if fails else 0)


def test_pick_gdsf_victim_min_h():
    from evict_lab.policy import _pick_gdsf_victim

    blocks = [FakeBlock(i) for i in range(6)]
    q = FakeQueue(blocks)
    H = [5.0, 2.0, 9.0, 1.5, 7.0, 3.0]
    assert _pick_gdsf_victim(q, H).block_id == 3   # 最小 H
    H[3] = 99.0
    assert _pick_gdsf_victim(q, H).block_id == 1
    assert q.order() == list(range(6))             # 不修改队列
