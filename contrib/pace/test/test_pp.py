#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive test suite for PACE PPComm & RL Train-to-Infer Weight Resharding.

Runs in two modes:
  1. Host/CPU simulation mode (default on CPU-only machines or without --gpu):
       python3 contrib/pace/test/test_pp.py
     Verifies:
       - Bit-exact N-D RL weight resharding across disjoint/colocated/non-contiguous
         meshes, DP/PP/TP/EP/FSDP/CP, repeated Shard(d), 2D RowParallel, 3D MoE,
         uneven dimensions, fused multi-parameter plans, and UNIFORM vs NODE_AWARE
         load balancing (including exact inter-domain traffic reduction).
       - 0-SM P2P ring-buffer signal/ack schedule simulation (1F1B bidirectional &
         all-to-all deadlock-freedom when transfer_bytes > R * slot_bytes).
       - Python AST & C++20 syntax verification (clang++/g++) of ppcomm.cpp,
         pp_ib_backend.cpp, commoncomm.cpp, and bindings.cpp.

  2. Multi-GPU torchrun end-to-end mode:
       torchrun --nproc_per_node=8 contrib/pace/test/test_pp.py --gpu
     Verifies real CUDA/NVLink/NCCL PPComm send/recv/isend/irecv, bidirectional
     1F1B batch_isend_irecv deadlock stress, and GPU end-to-end resharding.
"""

from __future__ import annotations

import argparse
import ast
from collections import deque
import importlib.util
import itertools
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PACE_ROOT = Path(__file__).resolve().parents[1]
RESHARD_PATH = PACE_ROOT / "pace" / "pp" / "reshard.py"


def _load_reshard_module():
    spec = importlib.util.spec_from_file_location("pace_pp_reshard_standalone", RESHARD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


reshard = _load_reshard_module()
LoadBalanceMode = reshard.LoadBalanceMode
MeshSpec = reshard.MeshSpec
ParamReshardSpec = reshard.ParamReshardSpec
ParallelStrategy = reshard.ParallelStrategy
Replicate = reshard.Replicate
ReshardPlan = reshard.ReshardPlan
Shard = reshard.Shard
dtype_itemsize = reshard.dtype_itemsize
expected_local_shape = reshard.expected_local_shape
plan_reshard = reshard.plan_reshard


# ============================================================================
# Pure-Python N-D Byte-Exact Tensor Simulator (zero torch/numpy dependency)
# ============================================================================


def _prod(shape: Sequence[int]) -> int:
    out = 1
    for s in shape:
        out *= int(s)
    return out


def _strides(shape: Sequence[int]) -> Tuple[int, ...]:
    if not shape:
        return ()
    st = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        st[i] = st[i + 1] * shape[i + 1]
    return tuple(st)


class SimTensor:
    """Minimal row-major N-D byte buffer for exact CPU reshard verification."""

    def __init__(self, shape: Tuple[int, ...], itemsize: int, data: Optional[bytearray] = None):
        self.shape = tuple(int(s) for s in shape)
        self.itemsize = int(itemsize)
        self.numel = _prod(self.shape)
        self.nbytes = self.numel * self.itemsize
        if data is None:
            self.data = bytearray(self.nbytes)
        else:
            assert len(data) == self.nbytes, f"Expected {self.nbytes} bytes, got {len(data)}"
            self.data = bytearray(data)

    @classmethod
    def full_byte(cls, shape: Tuple[int, ...], itemsize: int, byte_val: int) -> "SimTensor":
        return cls(shape, itemsize, bytearray([byte_val]) * (_prod(shape) * itemsize))

    @classmethod
    def arange_fingerprint(cls, shape: Tuple[int, ...], itemsize: int, seed: int) -> "SimTensor":
        """Fill every element with a deterministic unique byte pattern."""
        numel = _prod(shape)
        buf = bytearray(numel * itemsize)
        for idx in range(numel):
            val = ((seed + 1) * 0x9E3779B1 + (idx + 1) * 0x85EBCA6B) & 0xFFFFFFFFFFFFFFFF
            raw = struct.pack("<Q", val)
            off = idx * itemsize
            buf[off : off + itemsize] = raw[:itemsize]
        return cls(shape, itemsize, buf)

    def extract_bytes(self, slices: Tuple[slice, ...]) -> bytes:
        """Pack elements from `slices` in C-contiguous row-major order."""
        assert len(slices) == len(self.shape)
        st = _strides(self.shape)
        # Collapse contiguous inner dims for speed
        ranges = [(s.start, s.stop) for s in slices]
        sub_shape = tuple(hi - lo for lo, hi in ranges)
        if _prod(sub_shape) == 0:
            return b""

        inner_elems = sub_shape[-1]
        outer_dim = len(self.shape) - 1
        while outer_dim > 0 and sub_shape[outer_dim] == self.shape[outer_dim]:
            outer_dim -= 1
            inner_elems *= sub_shape[outer_dim]

        inner_bytes = inner_elems * self.itemsize
        out = bytearray(_prod(sub_shape) * self.itemsize)
        out_pos = 0

        if outer_dim == 0:
            start_elem = ranges[0][0] * st[0]
            byte_off = start_elem * self.itemsize
            out[:] = self.data[byte_off : byte_off + inner_bytes]
            return bytes(out)

        outer_iters = [range(ranges[d][0], ranges[d][1]) for d in range(outer_dim)]
        base_tail = ranges[outer_dim][0] * st[outer_dim]
        for coords in itertools.product(*outer_iters):
            elem_off = base_tail
            for d, c in enumerate(coords):
                elem_off += c * st[d]
            byte_off = elem_off * self.itemsize
            out[out_pos : out_pos + inner_bytes] = self.data[byte_off : byte_off + inner_bytes]
            out_pos += inner_bytes
        return bytes(out)

    def write_bytes(self, slices: Tuple[slice, ...], payload: bytes) -> None:
        """Unpack C-contiguous row-major `payload` into `slices`."""
        assert len(slices) == len(self.shape)
        st = _strides(self.shape)
        ranges = [(s.start, s.stop) for s in slices]
        sub_shape = tuple(hi - lo for lo, hi in ranges)
        expected = _prod(sub_shape) * self.itemsize
        assert len(payload) == expected, f"Payload mismatch: {len(payload)} != {expected}"
        if expected == 0:
            return

        inner_elems = sub_shape[-1]
        outer_dim = len(self.shape) - 1
        while outer_dim > 0 and sub_shape[outer_dim] == self.shape[outer_dim]:
            outer_dim -= 1
            inner_elems *= sub_shape[outer_dim]

        inner_bytes = inner_elems * self.itemsize
        in_pos = 0

        if outer_dim == 0:
            start_elem = ranges[0][0] * st[0]
            byte_off = start_elem * self.itemsize
            self.data[byte_off : byte_off + inner_bytes] = payload
            return

        outer_iters = [range(ranges[d][0], ranges[d][1]) for d in range(outer_dim)]
        base_tail = ranges[outer_dim][0] * st[outer_dim]
        for coords in itertools.product(*outer_iters):
            elem_off = base_tail
            for d, c in enumerate(coords):
                elem_off += c * st[d]
            byte_off = elem_off * self.itemsize
            self.data[byte_off : byte_off + inner_bytes] = payload[in_pos : in_pos + inner_bytes]
            in_pos += inner_bytes


def _global_box_for_rank(
    rank: int, spec: ParamReshardSpec, strategy: Any, side: str
) -> Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    mesh = reshard.to_mesh_spec(strategy)
    placements = spec.src_placements if side == "src" else spec.dst_placements
    pp_stage = spec.src_pp_stage if side == "src" else spec.dst_pp_stage
    active_mesh, norm_p = reshard._normalize_side_mesh_and_placements(
        mesh, placements, pp_stage, len(spec.global_shape), spec.name, side
    )
    if not active_mesh.contains(rank):
        return None
    dec = reshard._DecomposedMesh.from_mesh(active_mesh, norm_p)
    shard_idx, _ = dec.split_rank(rank)
    return dec.box_of(spec.global_shape, shard_idx)


def simulate_world_reshard(
    world_size: int,
    specs: Sequence[ParamReshardSpec],
    src_strategy: Any,
    dst_strategy: Any,
    *,
    p2p_domain_size: int = 4,
    load_balance: LoadBalanceMode = LoadBalanceMode.NODE_AWARE,
) -> Dict[str, Any]:
    """Simulate a full N-rank RL reshard using exact byte-packed wire transfers."""
    # 1. Ground-truth global tensors
    globals_by_name: Dict[str, SimTensor] = {}
    for idx, sp in enumerate(specs):
        globals_by_name[sp.name] = SimTensor.arange_fingerprint(
            sp.global_shape, dtype_itemsize(sp.dtype), seed=100 + idx
        )

    # 2. Plan on every rank independently
    plans: List[ReshardPlan] = [
        plan_reshard(
            r,
            specs,
            src_strategy,
            dst_strategy,
            p2p_domain_size=p2p_domain_size,
            load_balance=load_balance,
        )
        for r in range(world_size)
    ]

    # 3. Verify strict sender/receiver symmetry and Stage-2 intra-domain invariant
    for u in range(world_size):
        for v, s_transfers in plans[u].stage1_sends.items():
            assert v in plans[v].stage1_recvs or u in plans[v].stage1_recvs
            r_transfers = plans[v].stage1_recvs.get(u, ())
            assert len(s_transfers) == len(r_transfers), (
                f"Stage1 count mismatch {u}->{v}: {len(s_transfers)} != {len(r_transfers)}"
            )
            for st, rt in zip(s_transfers, r_transfers):
                assert st.param_idx == rt.param_idx
                assert st.global_start == rt.global_start
                assert st.shape == rt.shape
                assert st.nbytes == rt.nbytes

        for v, s_transfers in plans[u].stage2_fanout_sends.items():
            assert (u // p2p_domain_size) == (v // p2p_domain_size), (
                f"Stage2 fanout {u}->{v} crossed P2P domain boundary (domain_size={p2p_domain_size})!"
            )
            r_transfers = plans[v].stage2_fanout_recvs.get(u, ())
            assert len(s_transfers) == len(r_transfers), (
                f"Stage2 count mismatch {u}->{v}: {len(s_transfers)} != {len(r_transfers)}"
            )
            for st, rt in zip(s_transfers, r_transfers):
                assert st.param_idx == rt.param_idx
                assert st.global_start == rt.global_start
                assert st.nbytes == rt.nbytes

    # 4. Initialize per-rank src shards (ground truth) and dst shards (poison 0xAA)
    src_shards: List[Dict[str, SimTensor]] = [{} for _ in range(world_size)]
    dst_shards: List[Dict[str, SimTensor]] = [{} for _ in range(world_size)]

    for r in range(world_size):
        for sp in specs:
            itemsize = dtype_itemsize(sp.dtype)
            s_box = _global_box_for_rank(r, sp, src_strategy, "src")
            exp_s = expected_local_shape(r, sp, src_strategy, side="src")
            assert exp_s == plans[r].expected_src_shape(sp.name)
            if s_box is not None:
                s_slices = tuple(slice(lo, hi) for lo, hi in zip(s_box[0], s_box[1]))
                s_shape = tuple(hi - lo for lo, hi in zip(s_box[0], s_box[1]))
                assert s_shape == exp_s
                raw = globals_by_name[sp.name].extract_bytes(s_slices)
                src_shards[r][sp.name] = SimTensor(s_shape, itemsize, bytearray(raw))

            d_box = _global_box_for_rank(r, sp, dst_strategy, "dst")
            exp_d = expected_local_shape(r, sp, dst_strategy, side="dst")
            assert exp_d == plans[r].expected_dst_shape(sp.name)
            if d_box is not None:
                d_shape = tuple(hi - lo for lo, hi in zip(d_box[0], d_box[1]))
                assert d_shape == exp_d
                dst_shards[r][sp.name] = SimTensor.full_byte(d_shape, itemsize, 0xAA)

    # 5. Execute Stage 1 wire transfers (packed byte stream per (src, dst) peer)
    wire_stage1: Dict[Tuple[int, int], bytes] = {}
    for u in range(world_size):
        for v, transfers in plans[u].stage1_sends.items():
            pkt = bytearray()
            for tr in transfers:
                chunk = src_shards[u][tr.param_name].extract_bytes(tr.src_slices)
                assert len(chunk) == tr.nbytes
                pkt.extend(chunk)
            wire_stage1[(u, v)] = bytes(pkt)

    # Self-copies
    for r in range(world_size):
        for tr in plans[r].self_copies:
            chunk = src_shards[r][tr.param_name].extract_bytes(tr.src_slices)
            dst_shards[r][tr.param_name].write_bytes(tr.dst_slices, chunk)

    # Stage 1 unpack
    for v in range(world_size):
        for u, transfers in plans[v].stage1_recvs.items():
            pkt = wire_stage1[(u, v)]
            off = 0
            for tr in transfers:
                dst_shards[v][tr.param_name].write_bytes(
                    tr.dst_slices, pkt[off : off + tr.nbytes]
                )
                off += tr.nbytes
            assert off == len(pkt)

    # 6. Execute Stage 2 intra-domain NVLink fanout
    wire_stage2: Dict[Tuple[int, int], bytes] = {}
    for u in range(world_size):
        for v, transfers in plans[u].stage2_fanout_sends.items():
            pkt = bytearray()
            for tr in transfers:
                chunk = dst_shards[u][tr.param_name].extract_bytes(tr.src_slices)
                assert len(chunk) == tr.nbytes
                pkt.extend(chunk)
            wire_stage2[(u, v)] = bytes(pkt)

    for v in range(world_size):
        for u, transfers in plans[v].stage2_fanout_recvs.items():
            pkt = wire_stage2[(u, v)]
            off = 0
            for tr in transfers:
                dst_shards[v][tr.param_name].write_bytes(
                    tr.dst_slices, pkt[off : off + tr.nbytes]
                )
                off += tr.nbytes
            assert off == len(pkt)

    # 7. Assert bit-exact reconstruction on EVERY destination rank for EVERY param!
    verified_dst_shards = 0
    for r in range(world_size):
        for sp in specs:
            d_box = _global_box_for_rank(r, sp, dst_strategy, "dst")
            if d_box is None:
                continue
            d_slices = tuple(slice(lo, hi) for lo, hi in zip(d_box[0], d_box[1]))
            expected_bytes = globals_by_name[sp.name].extract_bytes(d_slices)
            actual_bytes = bytes(dst_shards[r][sp.name].data)
            assert actual_bytes == expected_bytes, (
                f"BIT MISMATCH on rank {r}, param {sp.name!r}, box={d_box}"
            )
            verified_dst_shards += 1

    assert verified_dst_shards > 0
    return {
        "plans": plans,
        "verified_dst_shards": verified_dst_shards,
        "total_inter_send_bytes": sum(p.inter_domain_send_bytes for p in plans),
        "total_intra_send_bytes": sum(p.intra_domain_send_bytes for p in plans),
        "total_self_copy_bytes": sum(p.total_self_copy_bytes for p in plans),
    }


# ============================================================================
# Host/CPU Resharding Tests
# ============================================================================


def test_disjoint_repeated_shard_and_pp():
    src = ParallelStrategy(pp=2, fsdp=2, tp=2, dp=1, start_rank=0)  # ranks 0..7
    dst = ParallelStrategy(pp=1, tp=4, dp=2, start_rank=8)  # ranks 8..15
    specs = [
        ParamReshardSpec(
            name="layer0.qkv.weight",
            global_shape=(96, 32),
            dtype="bfloat16",
            src_placements={"fsdp": Shard(0), "tp": Shard(0)},
            dst_placements={"tp": Shard(0)},
            src_pp_stage=0,
            dst_pp_stage=0,
        ),
        ParamReshardSpec(
            name="layer1.qkv.weight",
            global_shape=(96, 32),
            dtype="bfloat16",
            src_placements={"fsdp": Shard(0), "tp": Shard(0)},
            dst_placements={"tp": Shard(0)},
            src_pp_stage=1,
            dst_pp_stage=0,
        ),
    ]
    for mode in (LoadBalanceMode.UNIFORM, LoadBalanceMode.NODE_AWARE):
        res = simulate_world_reshard(16, specs, src, dst, p2p_domain_size=8, load_balance=mode)
        assert res["verified_dst_shards"] == 16  # 8 dst ranks * 2 layers
    print("[PASS] Disjoint Train(PP=2,FSDP=2,TP=2) -> Infer(PP=1,TP=4,DP=2) repeated Shard(0) + PP")


def test_disjoint_multi_pp_stages():
    src = ParallelStrategy(pp=4, tp=2, dp=2, start_rank=0)  # ranks 0..15
    dst = ParallelStrategy(pp=2, tp=4, dp=1, start_rank=16)  # ranks 16..23
    specs = [
        ParamReshardSpec(
            name=f"layer{i}.proj.weight",
            global_shape=(64, 48),
            dtype="float16",
            src_placements={"tp": Shard(0)},
            dst_placements={"tp": Shard(0)},
            src_pp_stage=i,
            dst_pp_stage=i // 2,
        )
        for i in range(4)
    ]
    res = simulate_world_reshard(24, specs, src, dst, p2p_domain_size=8)
    assert res["verified_dst_shards"] == 16  # 4 layers * 4 dst ranks per PP stage
    print("[PASS] Disjoint Multi-PP Train(PP=4,TP=2,DP=2) -> Infer(PP=2,TP=4,DP=1)")


def test_3d_moe_expert_weights():
    src = ParallelStrategy(ep=4, tp=2, dp=2, start_rank=0)  # ranks 0..15
    dst_a = ParallelStrategy(ep=8, tp=1, dp=2, start_rank=16)  # ranks 16..31
    dst_b = ParallelStrategy(ep=2, tp=4, dp=2, start_rank=16)  # ranks 16..31

    spec_a = [
        ParamReshardSpec(
            name="moe.experts.w1",
            global_shape=(16, 32, 24),
            dtype="bfloat16",
            src_placements={"ep": Shard(0), "tp": Shard(1)},
            dst_placements={"ep": Shard(0)},
        )
    ]
    spec_b = [
        ParamReshardSpec(
            name="moe.experts.w1",
            global_shape=(16, 32, 24),
            dtype="bfloat16",
            src_placements={"ep": Shard(0), "tp": Shard(1)},
            dst_placements={"ep": Shard(0), "tp": Shard(1)},
        )
    ]
    for mode in (LoadBalanceMode.UNIFORM, LoadBalanceMode.NODE_AWARE):
        simulate_world_reshard(32, spec_a, src, dst_a, p2p_domain_size=8, load_balance=mode)
        simulate_world_reshard(32, spec_b, src, dst_b, p2p_domain_size=8, load_balance=mode)
    print("[PASS] 3D MoE Expert Weights Train(EP=4,TP=2,DP=2) -> Infer(EP=8,TP=1,DP=2) & Infer(EP=2,TP=4,DP=2)")


def test_2d_row_parallel():
    src = ParallelStrategy(fsdp=4, tp=2, start_rank=0)  # ranks 0..7
    dst = ParallelStrategy(tp=2, dp=4, start_rank=8)  # ranks 8..15
    specs = [
        ParamReshardSpec(
            name="attn.o_proj.weight",
            global_shape=(64, 48),
            dtype="float32",
            src_placements={"fsdp": Shard(0), "tp": Shard(1)},
            dst_placements={"tp": Shard(1)},
        )
    ]
    for mode in (LoadBalanceMode.UNIFORM, LoadBalanceMode.NODE_AWARE):
        res = simulate_world_reshard(16, specs, src, dst, p2p_domain_size=8, load_balance=mode)
        assert res["verified_dst_shards"] == 8
    print("[PASS] 2D RowParallel Train(FSDP=4,TP=2) -> Infer(TP=2,DP=4) strided slices")


def test_node_aware_rdma_reduction():
    # Case 1: 1 infer node of 4 GPUs (DP=4, TP=1), p2p_domain_size=4
    # UNIFORM sends 4x model bytes across domains; NODE_AWARE sends 1x (exact 4x = p2p_domain_size reduction!)
    src1 = ParallelStrategy(dp=2, tp=2, start_rank=0)  # node 0: ranks 0..3
    dst1 = ParallelStrategy(dp=4, tp=1, start_rank=4)  # node 1: ranks 4..7
    spec1 = [
        ParamReshardSpec(
            name="embed.weight",
            global_shape=(64, 32),
            dtype="float32",  # 8192 bytes
            src_placements={"tp": Shard(0)},
            dst_placements={},
        )
    ]
    u1 = simulate_world_reshard(8, spec1, src1, dst1, p2p_domain_size=4, load_balance=LoadBalanceMode.UNIFORM)
    n1 = simulate_world_reshard(8, spec1, src1, dst1, p2p_domain_size=4, load_balance=LoadBalanceMode.NODE_AWARE)
    model_bytes = 64 * 32 * 4
    assert u1["total_inter_send_bytes"] == 4 * model_bytes, f"Got {u1['total_inter_send_bytes']}"
    assert n1["total_inter_send_bytes"] == 1 * model_bytes, f"Got {n1['total_inter_send_bytes']}"
    assert n1["total_intra_send_bytes"] == 3 * model_bytes, f"Got {n1['total_intra_send_bytes']}"

    # Case 2: Train(DP=4, TP=2) -> Infer(DP=2, TP=4), p2p_domain_size=8 (both infer DP replicas on 1 node)
    src2 = ParallelStrategy(dp=4, tp=2, start_rank=0)  # node 0: ranks 0..7
    dst2 = ParallelStrategy(dp=2, tp=4, start_rank=8)  # node 1: ranks 8..15
    spec2 = [
        ParamReshardSpec(
            name="mlp.up.weight",
            global_shape=(128, 32),
            dtype="bfloat16",  # 8192 bytes
            src_placements={"tp": Shard(0)},
            dst_placements={"tp": Shard(0)},
        )
    ]
    u2 = simulate_world_reshard(16, spec2, src2, dst2, p2p_domain_size=8, load_balance=LoadBalanceMode.UNIFORM)
    n2 = simulate_world_reshard(16, spec2, src2, dst2, p2p_domain_size=8, load_balance=LoadBalanceMode.NODE_AWARE)
    model_bytes2 = 128 * 32 * 2
    assert u2["total_inter_send_bytes"] == 2 * model_bytes2
    assert n2["total_inter_send_bytes"] == 1 * model_bytes2
    assert n2["total_intra_send_bytes"] == 1 * model_bytes2

    # Case 3: 2 infer nodes of 4 GPUs each (DP=4, TP=2), 2 replicas per node -> 2x reduction
    src3 = ParallelStrategy(dp=2, tp=2, start_rank=0)  # node 0: ranks 0..3
    dst3 = ParallelStrategy(dp=4, tp=2, start_rank=4)  # nodes 1,2: ranks 4..11
    u3 = simulate_world_reshard(12, spec2, src3, dst3, p2p_domain_size=4, load_balance=LoadBalanceMode.UNIFORM)
    n3 = simulate_world_reshard(12, spec2, src3, dst3, p2p_domain_size=4, load_balance=LoadBalanceMode.NODE_AWARE)
    assert u3["total_inter_send_bytes"] == 4 * model_bytes2
    assert n3["total_inter_send_bytes"] == 2 * model_bytes2
    assert n3["total_intra_send_bytes"] == 2 * model_bytes2

    print("[PASS] UNIFORM vs NODE_AWARE load balancing (exact 4x & 2x inter-domain RDMA traffic reduction)")


def test_uneven_shapes():
    # Vocab-like large uneven dim: (151936, 4) -> test exact planner + (1519, 13) byte-exact simulation
    src_v = ParallelStrategy(tp=8, start_rank=0)
    dst_v = ParallelStrategy(tp=6, start_rank=8)
    vocab_plan_spec = ParamReshardSpec(
        name="lm_head.weight",
        global_shape=(151936, 128),
        dtype="bfloat16",
        src_placements={"tp": Shard(0)},
        dst_placements={"tp": Shard(0)},
    )
    # Check partition sums to exact 151936 with zero gaps/overlaps
    src_sum = sum(expected_local_shape(r, vocab_plan_spec, src_v, side="src")[0] for r in range(8))
    dst_sum = sum(expected_local_shape(r, vocab_plan_spec, dst_v, side="dst")[0] for r in range(8, 14))
    assert src_sum == 151936 and dst_sum == 151936

    # Bit-exact uneven vocab simulation (scaled height for fast CPU run, still indivisible by 6 & 8)
    spec_vocab = [
        ParamReshardSpec(
            name="lm_head.weight",
            global_shape=(1519, 13),
            dtype="bfloat16",
            src_placements={"tp": Shard(0)},
            dst_placements={"tp": Shard(0)},
        )
    ]
    simulate_world_reshard(14, spec_vocab, src_v, dst_v, p2p_domain_size=8)

    # Uneven 3D MoE (60, 32, 16) across EP=8, TP=4 -> EP=6, TP=2
    src_moe = ParallelStrategy(ep=8, tp=4, start_rank=0)  # 32 ranks
    dst_moe = ParallelStrategy(ep=6, tp=2, start_rank=32)  # 12 ranks
    spec_moe = [
        ParamReshardSpec(
            name="moe.w2",
            global_shape=(60, 32, 16),
            dtype="float8_e4m3fn",
            src_placements={"ep": Shard(0), "tp": Shard(1)},
            dst_placements={"ep": Shard(0), "tp": Shard(1)},
        )
    ]
    simulate_world_reshard(44, spec_moe, src_moe, dst_moe, p2p_domain_size=8)

    # Repeated uneven Shard(0) on (37, 19): FSDP=3, TP=2 -> FSDP=2, TP=4
    src_rep = ParallelStrategy(fsdp=3, tp=2, start_rank=0)
    dst_rep = ParallelStrategy(fsdp=2, tp=4, start_rank=6)
    spec_rep = [
        ParamReshardSpec(
            name="uneven_repeated",
            global_shape=(37, 19),
            dtype="float32",
            src_placements={"fsdp": Shard(0), "tp": Shard(0)},
            dst_placements={"fsdp": Shard(0), "tp": Shard(0)},
        )
    ]
    simulate_world_reshard(14, spec_rep, src_rep, dst_rep, p2p_domain_size=4)
    print("[PASS] Uneven shapes ((151936,128), (60,32,16) EP=8/TP=4, repeated uneven (37,19))")


def test_colocated_and_non_contiguous():
    # Colocated [0..7] -> [0..7] with different PP/TP/DP (exercises self-copies + bidirectional + Stage 2)
    src = ParallelStrategy(pp=2, tp=2, dp=2, start_rank=0)
    dst = ParallelStrategy(pp=1, tp=4, dp=2, start_rank=0)
    specs = [
        ParamReshardSpec(
            name="layer0.w",
            global_shape=(64, 16),
            dtype="bfloat16",
            src_placements={"tp": Shard(0)},
            dst_placements={"tp": Shard(0)},
            src_pp_stage=0,
            dst_pp_stage=0,
        ),
        ParamReshardSpec(
            name="layer1.w",
            global_shape=(64, 16),
            dtype="bfloat16",
            src_placements={"tp": Shard(1)},
            dst_placements={"tp": Shard(1)},
            src_pp_stage=1,
            dst_pp_stage=0,
        ),
    ]
    for mode in (LoadBalanceMode.UNIFORM, LoadBalanceMode.NODE_AWARE):
        res = simulate_world_reshard(8, specs, src, dst, p2p_domain_size=8, load_balance=mode)
        assert res["total_self_copy_bytes"] > 0, "Expected non-zero self-copies in colocated mode"

    # Non-contiguous interleaved ranks + partial overlap
    src_nc = MeshSpec(dims=(2, 2), axis_names=("dp", "tp"), ranks=(0, 2, 4, 6))
    dst_nc = MeshSpec(dims=(4,), axis_names=("tp",), ranks=(2, 3, 6, 7))
    spec_nc = [
        ParamReshardSpec(
            name="interleaved.w",
            global_shape=(40, 20),
            dtype="float32",
            src_placements=[Replicate(), Shard(-1)],  # sequence placements + negative dim!
            dst_placements=[Shard(1)],
        )
    ]
    simulate_world_reshard(8, spec_nc, src_nc, dst_nc, p2p_domain_size=4)
    print("[PASS] Colocated [0..7]->[0..7] (self-copies + bidirectional) & non-contiguous explicit ranks")


def test_fused_multi_param_plan():
    # Full realistic LLM + MoE fused ReshardPlan:
    # QKV ColParallel + O RowParallel + MoE 3D + LayerNorm Replicate + 1D FSDP
    src = ParallelStrategy(pp=2, fsdp=2, ep=2, tp=2, start_rank=0)  # 16 ranks (0..15)
    dst = ParallelStrategy(pp=1, dp=2, ep=2, tp=4, start_rank=16)  # 16 ranks (16..31)
    specs = [
        ParamReshardSpec(
            name="blk0.qkv.weight",
            global_shape=(48, 32),
            dtype="bfloat16",
            src_placements={"fsdp": Shard(0), "tp": Shard(0)},
            dst_placements={"tp": Shard(0)},
            src_pp_stage=0,
            dst_pp_stage=0,
        ),
        ParamReshardSpec(
            name="blk0.o_proj.weight",
            global_shape=(32, 48),
            dtype="bfloat16",
            src_placements={"fsdp": Shard(0), "tp": Shard(1)},
            dst_placements={"tp": Shard(1)},
            src_pp_stage=0,
            dst_pp_stage=0,
        ),
        ParamReshardSpec(
            name="blk0.ln.weight",
            global_shape=(32,),
            dtype="float32",
            src_placements={"fsdp": Shard(0)},
            dst_placements={},
            src_pp_stage=0,
            dst_pp_stage=0,
        ),
        ParamReshardSpec(
            name="blk1.moe.experts",
            global_shape=(8, 32, 16),
            dtype="float8_e4m3fn",
            src_placements={"ep": Shard(0), "tp": Shard(1)},
            dst_placements={"ep": Shard(0), "tp": Shard(1)},
            src_pp_stage=1,
            dst_pp_stage=0,
        ),
        ParamReshardSpec(
            name="blk1.odd_fp8_scale",
            global_shape=(13,),
            dtype="float8_e4m3fn",
            src_placements={"fsdp": Shard(0)},
            dst_placements={},
            src_pp_stage=1,
            dst_pp_stage=0,
        ),
        ParamReshardSpec(
            name="blk1.flat_zero3",
            global_shape=(256,),
            dtype="float64",
            src_placements={"fsdp": Shard(0)},
            dst_placements={"tp": Shard(0)},
            src_pp_stage=1,
            dst_pp_stage=0,
        ),
    ]
    res = simulate_world_reshard(32, specs, src, dst, p2p_domain_size=8, load_balance=LoadBalanceMode.NODE_AWARE)
    # Inspect ReshardPlan summary & introspection APIs
    s = res["plans"][0].summary()
    assert "ReshardPlan(rank=0" in s and "mode=node_aware" in s
    assert res["plans"][0].total_send_bytes > 0
    assert res["plans"][16].total_recv_bytes > 0
    print(f"[PASS] Fused multi-parameter RL plan (6 mixed-dtype/mixed-PP params): {s}")


def test_validation_errors():
    src_pp2 = ParallelStrategy(pp=2, tp=2, start_rank=0)
    dst_pp1 = ParallelStrategy(pp=1, tp=2, start_rank=4)

    # Missing src_pp_stage when pp > 1 must raise ValueError
    try:
        plan_reshard(
            0,
            ParamReshardSpec("w", (16, 16), "float32", {"tp": Shard(0)}, {"tp": Shard(0)}),
            src_pp2,
            dst_pp1,
        )
        raise AssertionError("Expected ValueError for missing src_pp_stage when pp > 1")
    except ValueError:
        pass

    # Conflicting src_pp_stage + Shard along 'pp' must raise ValueError
    try:
        plan_reshard(
            0,
            ParamReshardSpec(
                "w", (16, 16), "float32", {"pp": Shard(0), "tp": Shard(1)}, {"tp": Shard(1)},
                src_pp_stage=0,
            ),
            src_pp2,
            dst_pp1,
        )
        raise AssertionError("Expected ValueError for conflicting pp_stage and Shard on 'pp'")
    except ValueError:
        pass

    # Out-of-bounds Shard dim must raise ValueError
    try:
        Shard(3).normalize(2)
        raise AssertionError("Expected ValueError for Shard(3) on 2D tensor")
    except ValueError:
        pass

    print("[PASS] Validation error handling (missing pp_stage, conflicting pp shard, OOB Shard dim)")


# ============================================================================
# 0-SM P2P Ring-Buffer Deadlock-Freedom & Signal/Ack Schedule Simulation
# ============================================================================


def test_p2p_ring_buffer_deadlock_simulation():
    """Simulate the exact C++ PPComm round-robin ring-buffer protocol on separate send/recv streams.

    Tests:
      1. 8-rank bidirectional 1F1B ring with payload = 16 * slot_bytes (>> R * slot_bytes)
      2. 8-rank full all-to-all bidirectional heterogeneous sizes (multi-op per peer)
    Asserts ZERO deadlock and bit-exact payload delivery.
    """
    R = 4
    slot_bytes = 256

    def run_sim(num_ranks: int, rank_sends: Dict[int, List[Tuple[int, bytes]]]):
        # Build matching recvs from rank_sends
        rank_recvs: Dict[int, List[Tuple[int, int]]] = {r: [] for r in range(num_ranks)}
        for src, ops in rank_sends.items():
            for dst, data in ops:
                rank_recvs[dst].append((src, len(data)))

        # Per-rank ring buffer slots[dst][src][slot_idx] and signals data_ready[dst][src], slot_ack[src][dst]
        ring_buf = [[[b"" for _ in range(R)] for _ in range(num_ranks)] for _ in range(num_ranks)]
        data_ready = [[0 for _ in range(num_ranks)] for _ in range(num_ranks)]
        slot_ack = [[0 for _ in range(num_ranks)] for _ in range(num_ranks)]
        send_seq = [[0 for _ in range(num_ranks)] for _ in range(num_ranks)]
        recv_seq = [[0 for _ in range(num_ranks)] for _ in range(num_ranks)]

        # Build send_stream and recv_stream op lists mirroring PPComm::enqueue_intra_sends / recvs
        send_streams: List[deque] = [deque() for _ in range(num_ranks)]
        recv_streams: List[deque] = [deque() for _ in range(num_ranks)]
        recv_outputs: Dict[Tuple[int, int], List[bytearray]] = {}

        for r in range(num_ranks):
            s_queues: Dict[int, deque] = {}
            for dst, data in rank_sends[r]:
                if len(data) == 0:
                    continue
                s_queues.setdefault(dst, deque()).append([data, 0])
            active_s = sorted(s_queues.keys())
            while True:
                prog = False
                for dst in active_s:
                    q = s_queues[dst]
                    if not q:
                        continue
                    prog = True
                    cur = q[0]
                    chunk = min(len(cur[0]) - cur[1], slot_bytes)
                    send_seq[r][dst] += 1
                    seq = send_seq[r][dst]
                    send_streams[r].append((dst, seq, cur[0][cur[1] : cur[1] + chunk]))
                    cur[1] += chunk
                    if cur[1] == len(cur[0]):
                        q.popleft()
                if not prog:
                    break

            r_queues: Dict[int, deque] = {}
            for src, nbytes in rank_recvs[r]:
                if nbytes == 0:
                    continue
                buf = bytearray(nbytes)
                recv_outputs.setdefault((r, src), []).append(buf)
                r_queues.setdefault(src, deque()).append([buf, 0])
            active_r = sorted(r_queues.keys())
            while True:
                prog = False
                for src in active_r:
                    q = r_queues[src]
                    if not q:
                        continue
                    prog = True
                    cur = q[0]
                    chunk = min(len(cur[0]) - cur[1], slot_bytes)
                    recv_seq[r][src] += 1
                    seq = recv_seq[r][src]
                    recv_streams[r].append((src, seq, cur[0], cur[1], chunk))
                    cur[1] += chunk
                    if cur[1] == len(cur[0]):
                        q.popleft()
                if not prog:
                    break

        # Step simulator: each tick tries to advance head of every rank's send_stream & recv_stream
        while any(send_streams) or any(recv_streams):
            made_progress = False
            for r in range(num_ranks):
                if send_streams[r]:
                    dst, seq, chunk_bytes = send_streams[r][0]
                    if seq <= R or slot_ack[r][dst] >= seq - R:
                        ring_buf[dst][r][(seq - 1) % R] = chunk_bytes
                        data_ready[dst][r] = seq
                        send_streams[r].popleft()
                        made_progress = True
                if recv_streams[r]:
                    src, seq, dst_buf, off, chunk_len = recv_streams[r][0]
                    if data_ready[r][src] >= seq:
                        got = ring_buf[r][src][(seq - 1) % R]
                        assert len(got) == chunk_len
                        dst_buf[off : off + chunk_len] = got
                        slot_ack[src][r] = seq
                        recv_streams[r].popleft()
                        made_progress = True
            assert made_progress, "DEADLOCK DETECTED in ring-buffer P2P schedule!"

        # Verify bit-exact delivery
        for src, ops in rank_sends.items():
            idx_by_dst: Dict[int, int] = {}
            for dst, data in ops:
                if len(data) == 0:
                    continue
                k = idx_by_dst.get(dst, 0)
                idx_by_dst[dst] = k + 1
                assert bytes(recv_outputs[(dst, src)][k]) == data

    # Test 1: 8-rank bidirectional 1F1B ring with 4096 B = 16 * slot_bytes (> R * slot_bytes = 1024 B)
    ring_sends: Dict[int, List[Tuple[int, bytes]]] = {r: [] for r in range(8)}
    for r in range(8):
        nxt = (r + 1) % 8
        prv = (r - 1) % 8
        ring_sends[r].append((nxt, bytes([(r * 17 + i) & 0xFF for i in range(4096)])))
        ring_sends[r].append((prv, bytes([(r * 31 + i) & 0xFF for i in range(4096)])))
    run_sim(8, ring_sends)

    # Test 2: 8-rank all-to-all bidirectional with heterogeneous multi-op sizes (including odd sizes)
    a2a_sends: Dict[int, List[Tuple[int, bytes]]] = {r: [] for r in range(8)}
    for u in range(8):
        for v in range(8):
            if u == v:
                continue
            sz1 = 100 + ((u * 7 + v * 13) % 2500)
            sz2 = 1 + ((u * 19 + v * 5) % 1500)
            a2a_sends[u].append((v, bytes([(u * 23 + v * 11 + i) & 0xFF for i in range(sz1)])))
            a2a_sends[u].append((v, bytes([(u * 37 + v * 3 + i) & 0xFF for i in range(sz2)])))
    run_sim(8, a2a_sends)

    print("[PASS] 0-SM P2P ring-buffer schedule simulation (1F1B bidirectional & 8-rank all-to-all, zero deadlock)")


# ============================================================================
# Python AST & C++20 Syntax Verification (host-only)
# ============================================================================


def test_python_ast_and_cpp20_syntax():
    for rel in [
        "setup.py",
        "pace/__init__.py",
        "pace/pp/__init__.py",
        "pace/pp/reshard.py",
        "pace/pp/ppcomm.py",
    ]:
        p = PACE_ROOT / rel
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        print("[SKIP] No local C++ compiler found for C++20 syntax check")
        return

    with tempfile.TemporaryDirectory(prefix="pace_pp_cpp_stubs_") as tmp:
        stub = Path(tmp)
        for sub in ["ATen/cuda", "c10/cuda", "c10/core", "torch", "pybind11"]:
            (stub / sub).mkdir(parents=True, exist_ok=True)

        (stub / "vector_types.h").write_text(
            "#pragma once\n"
            "struct int4 { int x, y, z, w; };\n"
            "struct float4 { float x, y, z, w; };\n"
            "struct dim3 { unsigned int x, y, z; "
            "constexpr dim3(unsigned int vx=1, unsigned int vy=1, unsigned int vz=1) : x(vx), y(vy), z(vz) {} };\n"
        )
        (stub / "cuda_bf16.h").write_text("#pragma once\nstruct __nv_bfloat16 { unsigned short x; };\n")
        (stub / "cuda_fp8.h").write_text("#pragma once\n")
        (stub / "cuda.h").write_text(
            "#pragma once\n"
            "#include <cstdint>\n"
            "#define CUDA_VERSION 12080\n"
            "typedef int CUresult;\n"
            "enum { CUDA_SUCCESS = 0 };\n"
            "typedef uint64_t CUdeviceptr;\n"
            "typedef struct CUstream_st* CUstream;\n"
            "typedef struct CUctx_st* CUcontext;\n"
            "typedef struct CUlib_st* CUlibrary;\n"
            "typedef struct CUkern_st* CUkernel;\n"
            "typedef struct CUfunc_st* CUfunction;\n"
            "typedef int CUdevice;\n"
            "typedef int CUdevice_attribute;\n"
            "typedef int CUfunction_attribute;\n"
            "enum CUstreamBatchMemOpType {\n"
            "  CU_STREAM_MEM_OP_WAIT_VALUE_64 = 1,\n"
            "  CU_STREAM_MEM_OP_WRITE_VALUE_64 = 2,\n"
            "};\n"
            "enum { CU_STREAM_WAIT_VALUE_GEQ = 0, CU_STREAM_WRITE_VALUE_DEFAULT = 0 };\n"
            "struct CUstreamMemOpWaitValueParams {\n"
            "  CUstreamBatchMemOpType operation;\n"
            "  CUdeviceptr address;\n"
            "  uint64_t value64;\n"
            "  unsigned int flags;\n"
            "};\n"
            "struct CUstreamMemOpWriteValueParams {\n"
            "  CUstreamBatchMemOpType operation;\n"
            "  CUdeviceptr address;\n"
            "  uint64_t value64;\n"
            "  unsigned int flags;\n"
            "};\n"
            "union CUstreamBatchMemOpParams {\n"
            "  CUstreamBatchMemOpType operation;\n"
            "  CUstreamMemOpWaitValueParams waitValue;\n"
            "  CUstreamMemOpWriteValueParams writeValue;\n"
            "};\n"
            "CUresult cuGetErrorString(CUresult, const char**);\n"
            "CUresult cuStreamBatchMemOp(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int);\n"
        )
        (stub / "cuda_runtime_api.h").write_text(
            "#pragma once\n"
            "#include <cstddef>\n"
            "#include <cuda.h>\n"
            "#include <vector_types.h>\n"
            "#ifndef __host__\n#define __host__\n#endif\n"
            "#ifndef __device__\n#define __device__\n#endif\n"
            "typedef int cudaError_t;\n"
            "enum { cudaSuccess = 0 };\n"
            "enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };\n"
            "typedef CUstream cudaStream_t;\n"
            "struct cudaIpcMemHandle_t { char reserved[64]; };\n"
            "enum { cudaIpcMemLazyEnablePeerAccess = 1 };\n"
            "const char* cudaGetErrorString(cudaError_t);\n"
            "cudaError_t cudaGetLastError();\n"
            "cudaError_t cudaGetDevice(int*);\n"
            "cudaError_t cudaMalloc(void**, size_t);\n"
            "template <class T> inline cudaError_t cudaMalloc(T** p, size_t s) { return cudaMalloc(reinterpret_cast<void**>(p), s); }\n"
            "cudaError_t cudaFree(void*);\n"
            "cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t);\n"
            "cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);\n"
            "cudaError_t cudaStreamSynchronize(cudaStream_t);\n"
            "cudaError_t cudaDeviceSynchronize();\n"
            "cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t*, void*);\n"
            "cudaError_t cudaIpcOpenMemHandle(void**, cudaIpcMemHandle_t, unsigned int);\n"
            "cudaError_t cudaIpcCloseMemHandle(void*);\n"
        )
        (stub / "cuda_runtime.h").write_text("#pragma once\n#include <cuda_runtime_api.h>\n")
        (stub / "nccl.h").write_text(
            "#pragma once\n"
            "#include <cstddef>\n"
            "#include <cuda_runtime.h>\n"
            "#define NCCL_VERSION_CODE 23207\n"
            "typedef int ncclResult_t;\n"
            "enum { ncclSuccess = 0 };\n"
            "enum ncclDataType_t { ncclUint8 = 1, ncclInt = 2, ncclFloat = 7 };\n"
            "enum ncclRedOp_t { ncclSum = 0, ncclMin = 3 };\n"
            "typedef struct ncclComm* ncclComm_t;\n"
            "typedef struct ncclWindow* ncclWindow_t;\n"
            "struct ncclUniqueId { char internal[128]; };\n"
            "struct ncclConfig_t { int maxCTAs; int minCTAs; };\n"
            "#define NCCL_CONFIG_INITIALIZER {0, 0}\n"
            "struct ncclCommProperties_t { int nLsaTeams; };\n"
            "#define NCCL_COMM_PROPERTIES_INITIALIZER {1}\n"
            "enum { NCCL_WIN_COLL_SYMMETRIC = 1 };\n"
            "const char* ncclGetErrorString(ncclResult_t);\n"
            "ncclResult_t ncclGetUniqueId(ncclUniqueId*);\n"
            "ncclResult_t ncclCommInitRankConfig(ncclComm_t*, int, ncclUniqueId, int, ncclConfig_t*);\n"
            "ncclResult_t ncclCommQueryProperties(ncclComm_t, ncclCommProperties_t*);\n"
            "ncclResult_t ncclMemAlloc(void**, size_t);\n"
            "ncclResult_t ncclMemFree(void*);\n"
            "ncclResult_t ncclCommWindowRegister(ncclComm_t, void*, size_t, ncclWindow_t*, int);\n"
            "ncclResult_t ncclCommWindowDeregister(ncclComm_t, ncclWindow_t);\n"
            "ncclResult_t ncclGetLsaDevicePointer(ncclWindow_t, size_t, int, void**);\n"
            "ncclResult_t ncclAllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t);\n"
            "ncclResult_t ncclAllGather(const void*, void*, size_t, ncclDataType_t, ncclComm_t, cudaStream_t);\n"
        )
        (stub / "nccl_device.h").write_text(
            "#pragma once\n"
            "#include <cstdint>\n"
            "#include <nccl.h>\n"
            "enum { NCCL_GIN_CONNECTION_RAIL = 1 };\n"
            "struct ncclDevComm { int ginSignalCount; unsigned int ginContextCount; };\n"
            "struct ncclDevCommRequirements {\n"
            "  size_t ginSignalCount; int ginContextCount; bool ginExclusiveContexts;\n"
            "  int ginQueueDepth; int ginConnectionType;\n"
            "};\n"
            "#define NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER {0, 0, false, 0, 0}\n"
            "ncclResult_t ncclDevCommCreate(ncclComm_t, ncclDevCommRequirements*, ncclDevComm*);\n"
            "ncclResult_t ncclDevCommDestroy(ncclComm_t, ncclDevComm*);\n"
        )
        (stub / "ATen" / "cuda" / "CUDADataType.h").write_text("#pragma once\n")
        (stub / "ATen" / "cuda" / "CUDAContext.h").write_text(
            "#pragma once\n"
            "#include <cstdint>\n"
            "#include <cuda_runtime_api.h>\n"
            "namespace torch { struct Event; }\n"
            "namespace c10 {\n"
            "using DeviceIndex = signed char;\n"
            "struct Stream {\n"
            "  int64_t id() const { return 0; }\n"
            "  int64_t device_index() const { return 0; }\n"
            "  int64_t device_type() const { return 0; }\n"
            "  void wait(const torch::Event&) const {}\n"
            "};\n"
            "namespace cuda {\n"
            "struct CUDAStream {\n"
            "  cudaStream_t stream() const { return nullptr; }\n"
            "  operator cudaStream_t() const { return nullptr; }\n"
            "  int64_t id() const { return 0; }\n"
            "  c10::Stream unwrap() const { return {}; }\n"
            "  bool operator!=(const CUDAStream& o) const { return id() != o.id(); }\n"
            "};\n"
            "inline CUDAStream getStreamFromExternal(cudaStream_t, DeviceIndex) { return {}; }\n"
            "} }\n"
            "namespace at::cuda {\n"
            "using c10::cuda::CUDAStream;\n"
            "inline CUDAStream getCurrentCUDAStream(c10::DeviceIndex = -1) { return {}; }\n"
            "inline CUDAStream getStreamFromPool(bool = false, c10::DeviceIndex = -1) { return {}; }\n"
            "inline CUDAStream getStreamFromExternal(cudaStream_t s, c10::DeviceIndex d) { return c10::cuda::getStreamFromExternal(s, d); }\n"
            "inline int current_device() { return 0; }\n"
            "}\n"
        )
        (stub / "torch" / "types.h").write_text(
            "#pragma once\n"
            "#include <cstdint>\n"
            "#include <ATen/cuda/CUDAContext.h>\n"
            "namespace torch {\n"
            "enum DeviceType { kCUDA = 1 };\n"
            "struct Event {\n"
            "  explicit Event(DeviceType) {}\n"
            "  void record(const at::cuda::CUDAStream&) {}\n"
            "  void synchronize() const {}\n"
            "  bool query() const { return true; }\n"
            "};\n"
            "struct Tensor {\n"
            "  bool defined() const { return true; }\n"
            "  bool is_cuda() const { return true; }\n"
            "  bool is_contiguous() const { return true; }\n"
            "  int64_t numel() const { return 0; }\n"
            "  int64_t element_size() const { return 1; }\n"
            "  void* data_ptr() const { return nullptr; }\n"
            "};\n"
            "}\n"
        )
        (stub / "torch" / "python.h").write_text("#pragma once\n#include <torch/types.h>\n")
        (stub / "pybind11" / "pytypes.h").write_text(
            "#pragma once\n"
            "#include <string>\n"
            "namespace pybind11 {\n"
            "struct bytearray {\n"
            "  bytearray() = default;\n"
            "  bytearray(const char*, size_t) {}\n"
            "  explicit operator std::string() const { return {}; }\n"
            "};\n"
            "}\n"
        )
        (stub / "pybind11" / "functional.h").write_text("#pragma once\n")
        (stub / "pybind11" / "pybind11.h").write_text(
            "#pragma once\n"
            "#include <pybind11/pytypes.h>\n"
            "inline int Py_IsInitialized() { return 1; }\n"
            "inline int PyGILState_Check() { return 0; }\n"
            "namespace pybind11 {\n"
            "struct gil_scoped_release {};\n"
            "template <typename... Args> struct call_guard {};\n"
            "struct module_local {};\n"
            "struct arg {\n"
            "  explicit arg(const char*) {}\n"
            "  template <typename T> arg operator=(const T&) const { return *this; }\n"
            "};\n"
            "template <typename... Args> struct init {};\n"
            "struct arithmetic {};\n"
            "struct attr_proxy { template <typename T> attr_proxy& operator=(const T&) { return *this; } };\n"
            "struct module_ {\n"
            "  const char*& doc() { static const char* d = \"\"; return d; }\n"
            "  template <typename F, typename... Extra> module_& def(const char*, F&&, const Extra&...) { return *this; }\n"
            "  attr_proxy attr(const char*) { return {}; }\n"
            "};\n"
            "template <typename T, typename... Opts> struct class_ {\n"
            "  template <typename... Extra> class_(module_&, const char*, const Extra&...) {}\n"
            "  template <typename... Args> class_& def(Args&&...) { return *this; }\n"
            "  template <typename... Args> class_& def_property_readonly(Args&&...) { return *this; }\n"
            "  template <typename... Args> class_& def_readwrite(Args&&...) { return *this; }\n"
            "};\n"
            "template <typename E> struct enum_ {\n"
            "  template <typename... Extra> enum_(module_&, const char*, const Extra&...) {}\n"
            "  enum_& value(const char*, E) { return *this; }\n"
            "  enum_& export_values() { return *this; }\n"
            "};\n"
            "}\n"
            "namespace py = pybind11;\n"
            "#define PYBIND11_MODULE(name, var) void _pybind_init_##name(pybind11::module_& var)\n"
        )

        extra_args = []
        if sys.platform != "linux":
            shim_hdr = stub / "host_shim.h"
            shim_hdr.write_text('#pragma once\nextern "C" int pipe2(int pipefd[2], int flags);\n')
            extra_args = ["-include", str(shim_hdr)]

        # Also stub driver symbols needed by deep_jit headers included from bindings.cpp
        (stub / "cuda.h").write_text(
            (stub / "cuda.h").read_text()
            + "enum { CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8, "
            "CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 11 };\n"
            "enum { CU_LAUNCH_ATTRIBUTE_COOPERATIVE = 1, CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 2, "
            "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 3 };\n"
            "struct CUlaunchAttribute { int id; union { int cooperative; struct { unsigned int x, y, z; } clusterDim; "
            "int programmaticStreamSerializationAllowed; } value; };\n"
            "struct CUlaunchConfig { unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, "
            "sharedMemBytes; CUstream hStream; CUlaunchAttribute* attrs; unsigned int numAttrs; };\n"
            "CUresult cuGetErrorName(CUresult, const char**);\n"
            "CUresult cuDeviceGet(CUdevice*, int);\n"
            "CUresult cuDeviceGetAttribute(int*, CUdevice_attribute, CUdevice);\n"
            "CUresult cuFuncSetAttribute(CUfunction, CUfunction_attribute, int);\n"
            "CUresult cuLaunchKernelEx(const CUlaunchConfig*, CUfunction, void**, void**);\n"
            "struct CUtensorMap { unsigned long long opaque[16]; };\n"
            "CUresult cuTensorMapEncodeTiled(void*);\n"
            "CUresult cuLibraryLoadData(CUlibrary*, const void*, void*, void*, unsigned int, void*, void*, unsigned int);\n"
            "CUresult cuLibraryUnload(CUlibrary);\n"
            "CUresult cuLibraryGetKernelCount(unsigned int*, CUlibrary);\n"
            "CUresult cuLibraryEnumerateKernels(CUkernel*, unsigned int, CUlibrary);\n"
            "CUresult cuKernelGetFunction(CUfunction*, CUkernel);\n"
            "CUresult cuMemAddressFree(void*, unsigned long);\n"
            "CUresult cuMemAddressReserve(void**, unsigned long, unsigned long, void*, unsigned long long);\n"
            "CUresult cuMemCreate(void*, unsigned long, const void*, unsigned long long);\n"
            "CUresult cuMemExportToShareableHandle(void*, void*, int, unsigned long long);\n"
            "CUresult cuMemGetAccess(unsigned long long*, const void*, void*);\n"
            "CUresult cuMemGetAllocationGranularity(unsigned long*, const void*, int);\n"
            "CUresult cuMemGetAllocationPropertiesFromHandle(void*, void*);\n"
            "CUresult cuMemImportFromShareableHandle(void*, void*, int);\n"
            "CUresult cuMemMap(void*, unsigned long, unsigned long, void*, unsigned long long);\n"
            "CUresult cuMemMapArrayAsync(void*, unsigned int, CUstream);\n"
            "CUresult cuMemRelease(void*);\n"
            "CUresult cuMemRetainAllocationHandle(void*, void*);\n"
            "CUresult cuMemSetAccess(void*, unsigned long, const void*, unsigned long);\n"
            "CUresult cuMemUnmap(void*, unsigned long);\n"
        )
        (stub / "cuda_runtime_api.h").write_text(
            (stub / "cuda_runtime_api.h").read_text()
            + "enum { cudaDevAttrClockRate = 13, cudaStreamNonBlocking = 1, cudaHostAllocMapped = 2 };\n"
            + "cudaError_t cudaHostAlloc(void**, size_t, unsigned int);\n"
            + "cudaError_t cudaHostGetDevicePointer(void**, void*, unsigned int);\n"
            + "cudaError_t cudaFreeHost(void*);\n"
            + "cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);\n"
            + "cudaError_t cudaStreamDestroy(cudaStream_t);\n"
            "struct cudaDeviceProp { int multiProcessorCount; int l2CacheSize; unsigned long sharedMemPerBlockOptin; int major; int minor; };\n"
            "const char* cudaGetErrorName(cudaError_t);\n"
            "cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);\n"
            "cudaError_t cudaDeviceGetAttribute(int*, int, int);\n"
        )
        (stub / "c10" / "cuda" / "CUDAGuard.h").write_text(
            "#pragma once\n"
            "#include <ATen/cuda/CUDAContext.h>\n"
            "namespace c10::cuda { struct CUDAStreamGuard { explicit CUDAStreamGuard(CUDAStream) {} }; }\n"
        )

        for src_rel in [
            "csrc/collective/pp/ppcomm.cpp",
            "csrc/collective/pp/pp_ib_backend.cpp",
            "csrc/runtime/commoncomm.cpp",
            "csrc/bindings.cpp",
        ]:
            cmd = [
                cxx,
                "-std=c++20",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-Wno-sign-compare",
                "-DTORCH_EXTENSION_NAME=pace_cpp",
                f"-I{stub}",
                f"-I{PACE_ROOT / 'csrc'}",
                f"-I{PACE_ROOT / 'csrc' / 'third_party' / 'deep_jit' / 'include'}",
                *extra_args,
                str(PACE_ROOT / src_rel),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(
                    f"C++20 syntax check failed for {src_rel}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )
        print(
            f"[PASS] Python AST & C++20 syntax check ({Path(cxx).name}) passed for "
            "ppcomm.cpp, pp_ib_backend.cpp, commoncomm.cpp, bindings.cpp"
        )


# ============================================================================
# Multi-GPU torchrun End-to-End Tests (--gpu)
# ============================================================================


def run_gpu_tests():
    import torch
    import torch.distributed as dist
    from pace import (
        CommConfig,
        PPComm,
        P2POp,
        ParallelStrategy,
        ParamReshardSpec,
        Replicate,
        Shard,
    )
    import pace.pp.reshard as _live_reshard

    def _gpu_box_for_rank(rank, spec, strategy, side):
        mesh = _live_reshard.to_mesh_spec(strategy)
        placements = spec.src_placements if side == "src" else spec.dst_placements
        pp_stage = spec.src_pp_stage if side == "src" else spec.dst_pp_stage
        active_mesh, norm_p = _live_reshard._normalize_side_mesh_and_placements(
            mesh, placements, pp_stage, len(spec.global_shape), spec.name, side
        )
        if not active_mesh.contains(rank):
            return None
        dec = _live_reshard._DecomposedMesh.from_mesh(active_mesh, norm_p)
        shard_idx, _ = dec.split_rank(rank)
        return dec.box_of(spec.global_shape, shard_idx)

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    num_local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    torch.cuda.set_device(local_rank)
    group = dist.group.WORLD

    cfg = CommConfig(slot_unroll=64, nvl_ring_size=4, rdma_ring_size=4, num_sms=0)
    pp = PPComm(group, num_local_ranks, config=cfg)

    try:
        expected_backend = "ib_verbs_onesided" if pp.num_p2p_domains > 1 else "none"
        assert pp.inter_backend_name() == expected_backend, (
            f"Expected inter_backend={expected_backend!r}, got {pp.inter_backend_name()!r}"
        )

        # 0. True one-sided non-blocking pp.send() test (intra-domain AND inter-domain):
        #    Sender calls pp.send(), syncs GPU, ZEROES source tensor, and hits dist.barrier()
        #    BEFORE receiver ever posts pp.recv(). Receiver then calls pp.recv() and verifies
        #    bit-exact original payload!
        def _verify_onesided_pair(src_rank: int, dst_rank: int, nbytes: int, tag: str):
            expected_bytes = (torch.arange(nbytes, dtype=torch.int64, device="cuda") * 37 + 13).remainder(251).to(torch.uint8)
            if rank == src_rank:
                src_t = expected_bytes.clone()
                pp.send(src_t, dst=dst_rank)
                torch.cuda.synchronize()
                # Immediately overwrite source tensor before dst ever calls recv!
                src_t.zero_()
                torch.cuda.synchronize()
            dist.barrier()
            if rank == dst_rank:
                dst_t = torch.zeros((nbytes,), dtype=torch.uint8, device="cuda")
                pp.recv(dst_t, src=src_rank)
                torch.cuda.synchronize()
                assert torch.equal(dst_t, expected_bytes), (
                    f"One-sided {tag} pp.send({src_rank}->{dst_rank}, {nbytes}B) mismatch!"
                )
            dist.barrier()

        if world_size >= 2 and pp.p2p_domain_size >= 2:
            _verify_onesided_pair(0, 1, min(pp.intra_buffer_bytes, 4 << 20), "intra-domain")
        if pp.num_p2p_domains > 1:
            inter_dst = pp.p2p_domain_size
            assert not pp.is_p2p_peer(inter_dst) if rank == 0 else True
            _verify_onesided_pair(0, inter_dst, min(pp.inter_buffer_bytes, 4 << 20), "inter-domain")

        # 1. Basic send/recv & isend/irecv across sizes including odd/unaligned sizes
        if world_size >= 2:
            sizes_bytes = [1024, 131073, 1 << 20, 16 << 20, 64 << 20, 256 << 20]
            for nbytes in sizes_bytes:
                if rank == 0:
                    src_t = torch.randint(0, 251, (nbytes,), dtype=torch.uint8, device="cuda")
                    pp.send(src_t, dst=1)
                elif rank == 1:
                    dst_t = torch.zeros((nbytes,), dtype=torch.uint8, device="cuda")
                    pp.recv(dst_t, src=0)
                    torch.cuda.synchronize()
                    # Verify against broadcast checksum or direct check
                    ref = torch.empty_like(dst_t)
                else:
                    src_t = None
                    dst_t = None
                dist.barrier()
                if rank == 0:
                    dist.send(src_t, dst=1)
                elif rank == 1:
                    dist.recv(ref, src=0)
                    assert torch.equal(dst_t, ref), f"send/recv mismatch at {nbytes} bytes"
                dist.barrier()

        # 2. Bidirectional 1F1B ring stress test (transfer_bytes = 64 MiB > R * slot_bytes = 4 MiB)
        if world_size >= 2:
            stress_elems = (64 << 20) // 2  # 64 MiB in bfloat16
            nxt = (rank + 1) % world_size
            prv = (rank - 1) % world_size
            send_fwd = torch.full((stress_elems,), float(rank + 1), dtype=torch.bfloat16, device="cuda")
            send_bwd = torch.full((stress_elems,), float(-(rank + 1)), dtype=torch.bfloat16, device="cuda")
            recv_from_prv = torch.zeros_like(send_fwd)
            recv_from_nxt = torch.zeros_like(send_bwd)

            ops = [
                P2POp("send", send_fwd, nxt),
                P2POp("recv", recv_from_prv, prv),
                P2POp("send", send_bwd, prv),
                P2POp("recv", recv_from_nxt, nxt),
            ]
            evt = pp.batch_isend_irecv(ops, async_op=True)
            assert evt is not None
            evt.current_stream_wait()
            torch.cuda.synchronize()
            assert torch.all(recv_from_prv == float(prv + 1))
            assert torch.all(recv_from_nxt == float(-(nxt + 1)))
            dist.barrier()

        # 3. End-to-end GPU RL weight resharding (colocated + disaggregated when world_size >= 4)
        if world_size >= 4 and world_size % 2 == 0:
            half = world_size // 2
            # Colocated: Train(TP=2, DP=world_size//2) -> Infer(TP=world_size//2, DP=2)
            src_strat = ParallelStrategy(dp=half, tp=2, start_rank=0)
            dst_strat = ParallelStrategy(dp=2, tp=half, start_rank=0)
            spec = ParamReshardSpec(
                name="w_coloc",
                global_shape=(128 * world_size, 64),
                dtype=torch.bfloat16,
                src_placements={"tp": Shard(0)},
                dst_placements={"tp": Shard(0)},
            )
            plan = pp.plan_reshard(spec, src_strat, dst_strat, load_balance="node_aware")
            torch.manual_seed(42)
            full_w = torch.randn(spec.global_shape, dtype=torch.bfloat16, device="cuda")
            s_box = _gpu_box_for_rank(rank, spec, src_strat, "src")
            d_box = _gpu_box_for_rank(rank, spec, dst_strat, "dst")
            assert s_box is not None and d_box is not None
            src_local = full_w[s_box[0][0] : s_box[1][0], s_box[0][1] : s_box[1][1]].contiguous()
            dst_local = torch.zeros(plan.expected_dst_shape("w_coloc"), dtype=torch.bfloat16, device="cuda")
            pp.reshard(plan, send_tensors={"w_coloc": src_local}, recv_tensors={"w_coloc": dst_local})
            torch.cuda.synchronize()
            expected_dst = full_w[d_box[0][0] : d_box[1][0], d_box[0][1] : d_box[1][1]].contiguous()
            assert torch.equal(dst_local, expected_dst), f"[rank {rank}] colocated GPU reshard mismatch"

            # Disaggregated: Train on [0..half-1] -> Infer on [half..world_size-1]
            dis_src = ParallelStrategy(tp=half, start_rank=0)
            dis_dst = ParallelStrategy(dp=half, tp=1, start_rank=half)
            dis_spec = ParamReshardSpec(
                name="w_disagg",
                global_shape=(64 * half, 128),
                dtype=torch.bfloat16,
                src_placements={"tp": Shard(0)},
                dst_placements={},
            )
            dis_plan = pp.plan_reshard(dis_spec, dis_src, dis_dst, load_balance="node_aware")
            send_map = {}
            recv_map = {}
            s_box2 = _gpu_box_for_rank(rank, dis_spec, dis_src, "src")
            d_box2 = _gpu_box_for_rank(rank, dis_spec, dis_dst, "dst")
            full_w2 = torch.randn(dis_spec.global_shape, dtype=torch.bfloat16, device="cuda")
            if s_box2 is not None:
                send_map["w_disagg"] = full_w2[s_box2[0][0] : s_box2[1][0], :].contiguous()
            if d_box2 is not None:
                recv_map["w_disagg"] = torch.zeros(dis_plan.expected_dst_shape("w_disagg"), dtype=torch.bfloat16, device="cuda")
            pp.reshard(dis_plan, send_tensors=send_map, recv_tensors=recv_map)
            torch.cuda.synchronize()
            if d_box2 is not None:
                assert torch.equal(recv_map["w_disagg"], full_w2), f"[rank {rank}] disaggregated GPU reshard mismatch"
            dist.barrier()

        if rank == 0:
            print(f"[PASS] Multi-GPU PPComm tests passed on {world_size} ranks (backend={pp.inter_backend_name()})")
    finally:
        pp.destroy()
        dist.destroy_process_group()


def run_host_tests():
    test_disjoint_repeated_shard_and_pp()
    test_disjoint_multi_pp_stages()
    test_3d_moe_expert_weights()
    test_2d_row_parallel()
    test_node_aware_rdma_reduction()
    test_uneven_shapes()
    test_colocated_and_non_contiguous()
    test_fused_multi_param_plan()
    test_validation_errors()
    test_p2p_ring_buffer_deadlock_simulation()
    test_python_ast_and_cpp20_syntax()
    print("\nAll PPComm host-side verification tests PASSED.")


def main():
    parser = argparse.ArgumentParser(description="PACE PPComm & RL Resharding test suite")
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Run multi-GPU torchrun end-to-end tests instead of CPU host simulation",
    )
    args = parser.parse_args()
    if args.gpu or ("WORLD_SIZE" in os.environ and "LOCAL_RANK" in os.environ):
        run_gpu_tests()
    else:
        run_host_tests()


if __name__ == "__main__":
    main()
