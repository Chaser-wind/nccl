#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive GB300 Multi-GPU & Multi-Node Test + Benchmark Suite for Unified PaceComm.

Usage:
    torchrun --nproc_per_node=4 contrib/pace/test/test_pacecomm_gpu.py nvl4
    torchrun --nnodes=4 --nproc_per_node=4 ... contrib/pace/test/test_pacecomm_gpu.py nvl16
    torchrun --nnodes=2 --nproc_per_node=4 ... contrib/pace/test/test_pacecomm_gpu.py ib2x4
    torchrun --nnodes=2 --nproc_per_node=4 ... contrib/pace/test/test_pacecomm_gpu.py rdma2x4

Test groups (all correctness checks asserted on EVERY rank, summary tables printed on rank 0):
  1. Capability Subsets & Strict Gating (`("ag", "rs")` and `("sg", "pp")`)
  2. Unified `PaceCap.ALL` Buffer Reuse & HBM Memory Accounting
  3. Intense Interleaved Cross-Collective Correctness Stress Test (20 rounds across
     64 KiB / 4 MiB / 16 MiB / 64 MiB in sync + async modes, plus direct NO-EXPLICIT-BARRIER
     `AG -> RS -> SG -> AG` at 64 MiB & 256 MiB)
  4. Explicit `barrier()` Correctness, Zero-Double-Barrier State Machine & Latency Benchmark
  5. Zero-Regression Throughput Benchmark (`PaceComm(ALL)` vs Pure NCCL at 16 / 64 / 256 MiB BF16)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import inspect
import os
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from pace import EventOverlap, P2POp, PaceCap, PaceComm
from pace.ag import AGComm
from pace.pp import PPComm
from pace.rs import RSComm
from pace.sg import SGComm
from pace.utils import CommConfig


VALID_TOPOS = ("nvl4", "nvl16", "ib2x4", "rdma2x4")
STRESS_SIZES_BYTES: Tuple[Tuple[str, int], ...] = (
    ("64 KiB", 64 << 10),
    ("4 MiB", 4 << 20),
    ("16 MiB", 16 << 20),
    ("64 MiB", 64 << 20),
)
BENCH_SIZES_MIB: Tuple[int, ...] = (16, 64, 256)
SIGNAL_ARENA_PER_COMM_BYTES = 4 << 20  # 4 MiB per standalone comm


@dataclass(frozen=True)
class TopoBudget:
    name: str
    p2p_domain_size: int
    ag_sms: int
    rs_sms: int
    sg_sms: int
    pp_sms: int


# Aligned with bench_full_aligned.py SM budgets across all 4 GB300 topologies.
TOPO_BUDGETS: Dict[str, TopoBudget] = {
    "nvl4": TopoBudget("nvl4", p2p_domain_size=0, ag_sms=32, rs_sms=32, sg_sms=32, pp_sms=32),
    "nvl16": TopoBudget("nvl16", p2p_domain_size=0, ag_sms=32, rs_sms=32, sg_sms=32, pp_sms=32),
    "ib2x4": TopoBudget("ib2x4", p2p_domain_size=0, ag_sms=16, rs_sms=32, sg_sms=16, pp_sms=24),
    "rdma2x4": TopoBudget("rdma2x4", p2p_domain_size=1, ag_sms=16, rs_sms=16, sg_sms=16, pp_sms=24),
}


def _r0(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def _init_distributed() -> Tuple[int, int, int, int, dist.ProcessGroup]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank % max(1, torch.cuda.device_count()))))
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(torch.cuda.device_count())))
    elif "SLURM_PROCID" in os.environ:
        rank = int(os.environ["SLURM_PROCID"])
        world_size = int(os.environ["SLURM_NTASKS"])
        local_rank = int(os.environ.get("SLURM_LOCALID", str(rank % max(1, torch.cuda.device_count()))))
        local_world_size = int(os.environ.get("SLURM_NTASKS_PER_NODE", str(torch.cuda.device_count())))
        os.environ.setdefault("RANK", str(rank))
        os.environ.setdefault("WORLD_SIZE", str(world_size))
        os.environ.setdefault("LOCAL_RANK", str(local_rank))
    else:
        raise RuntimeError(
            "Launch via torchrun or srun (RANK/WORLD_SIZE or SLURM_PROCID environment variables required)."
        )

    torch.cuda.set_device(local_rank)
    init_kwargs: Dict[str, object] = {
        "backend": "nccl",
        "rank": rank,
        "world_size": world_size,
    }
    if "MASTER_ADDR" in os.environ and "MASTER_PORT" in os.environ:
        init_kwargs["init_method"] = f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}"
    if "device_id" in inspect.signature(dist.init_process_group).parameters:
        init_kwargs["device_id"] = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(**init_kwargs)
    return rank, world_size, local_rank, local_world_size, dist.group.WORLD


def _build_cap_configs(
    budget: TopoBudget,
    world_size: int,
    local_world_size: int,
) -> Tuple[CommConfig, CommConfig, CommConfig, CommConfig]:
    """Build per-capability CommConfig aligned with GB300 topology SM budgets."""
    if budget.name in ("nvl4", "nvl16"):
        eff_local = world_size
    elif budget.p2p_domain_size > 0:
        eff_local = budget.p2p_domain_size
    else:
        eff_local = local_world_size

    ag_cfg = AGComm.get_recommended_config(eff_local, world_size, num_sms=budget.ag_sms)
    rs_cfg = RSComm.get_recommended_config(eff_local, world_size, num_sms=budget.rs_sms)
    sg_cfg = SGComm.get_recommended_config(eff_local, world_size, num_sms=budget.sg_sms)
    pp_cfg = PPComm.get_recommended_config(
        eff_local,
        world_size,
        num_sms=budget.pp_sms,
        kernel_backend="tma" if budget.pp_sms > 0 else "auto",
    )
    for cfg in (ag_cfg, rs_cfg, sg_cfg, pp_cfg):
        cfg.p2p_domain_size = budget.p2p_domain_size
    return ag_cfg, rs_cfg, sg_cfg, pp_cfg


def _select_1f1b_peers(topo: str, rank: int, world_size: int, local_world_size: int) -> Tuple[int, int]:
    """Select bidirectional 1F1B (nxt, prv) peers; cross-node for ib2x4."""
    if topo == "ib2x4" and world_size > local_world_size:
        nxt = (rank + local_world_size) % world_size
        prv = (rank - local_world_size) % world_size
        return nxt, prv
    return (rank + 1) % world_size, (rank - 1) % world_size


def _aligned_shard_elems(total_bytes: int, elem_bytes: int, world_size: int, align: int = 4) -> int:
    raw = max(align, (total_bytes // elem_bytes) // world_size)
    return (raw // align) * align


def _make_sg_tensor_s0g1(
    target_bytes: int,
    world_size: int,
    rank: int,
    seed: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    esize = torch.tensor([], dtype=dtype).element_size()
    D = 128
    H = 4 if target_bytes <= (256 << 10) else 16
    S_chunk = max(1, (target_bytes // esize) // (world_size * H * D))
    S = S_chunk * world_size
    gen = torch.Generator(device="cuda").manual_seed(seed + rank)
    return torch.randn((S, H, D), dtype=dtype, device="cuda", generator=gen)


def _make_sg_tensor_s1g0(
    target_bytes: int,
    world_size: int,
    rank: int,
    seed: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    esize = torch.tensor([], dtype=dtype).element_size()
    D = 128
    H = max(16, world_size)
    if H % world_size != 0:
        H = ((H + world_size - 1) // world_size) * world_size
    S = max(1, (target_bytes // esize) // (H * D))
    gen = torch.Generator(device="cuda").manual_seed(seed + rank)
    return torch.randn((S, H, D), dtype=dtype, device="cuda", generator=gen)


def _nccl_sg_ref(x: torch.Tensor, scatter_dim: int, gather_dim: int, group: dist.ProcessGroup) -> torch.Tensor:
    world_size = dist.get_world_size(group)
    xc = x.contiguous()
    S, H, D = xc.shape
    if scatter_dim == 0 and gather_dim == 1:
        x_in = xc.view(world_size, S // world_size, H, D).contiguous()
        out = torch.empty_like(x_in)
        dist.all_to_all_single(out, x_in, group=group)
        return out.permute(1, 0, 2, 3).contiguous().view(S // world_size, H * world_size, D)
    if scatter_dim == 1 and gather_dim == 0:
        x_in = xc.view(S, world_size, H // world_size, D).transpose(0, 1).contiguous()
        out = torch.empty_like(x_in)
        dist.all_to_all_single(out, x_in, group=group)
        return out.reshape(S * world_size, H // world_size, D).contiguous()
    raise ValueError(f"Unsupported scatter/gather dims: ({scatter_dim}, {gather_dim})")


def _make_pp_1f1b_tensors(
    nbytes: int,
    rank: int,
    nxt: int,
    prv: int,
    tag: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nelems = max(8, nbytes // 2)
    idx = torch.arange(nelems, device="cuda", dtype=torch.int32)
    salt = (tag * 13) % 97
    s_fwd = (((idx + rank * 17 + salt + 1) % 251) - 125).to(torch.bfloat16)
    s_bwd = (((idx + rank * 31 + salt + 3) % 251) - 125).to(torch.bfloat16)
    exp_prv = (((idx + prv * 17 + salt + 1) % 251) - 125).to(torch.bfloat16)
    exp_nxt = (((idx + nxt * 31 + salt + 3) % 251) - 125).to(torch.bfloat16)
    r_prv = torch.empty_like(s_fwd)
    r_nxt = torch.empty_like(s_bwd)
    return s_fwd, s_bwd, r_prv, r_nxt, exp_prv, exp_nxt


def _assert_raises_runtime_error(fn: Callable[[], object], desc: str, rank: int) -> None:
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError(f"[rank {rank}] Expected RuntimeError for gated call: {desc}")


def _bench_max_ms(
    fn: Callable[[], None],
    group: dist.ProcessGroup,
    warmup: int,
    iters: int,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier(group=group)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()

    avg_ms = start.elapsed_time(end) / float(iters)
    t = torch.tensor([avg_ms], dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return float(t.item())


def _algbw_gbps(nbytes: int, ms: float) -> float:
    return (float(nbytes) / 1e9) / (ms / 1e3) if ms > 0.0 else 0.0


# ============================================================================
# Test 1 — Capability Subsets & Strict Gating
# ============================================================================


def run_test_1_capability_subsets_and_gating(
    budget: TopoBudget,
    group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    local_world_size: int,
) -> None:
    _r0(rank, "\n================ [Test 1] Capability Subsets & Strict Gating ================")
    ag_cfg, rs_cfg, sg_cfg, pp_cfg = _build_cap_configs(budget, world_size, local_world_size)
    nxt, prv = _select_1f1b_peers(budget.name, rank, world_size, local_world_size)
    rs_atol_bf16 = 1e-1 if world_size >= 8 else 2e-2

    # --- 1A: capabilities=("ag", "rs") ---
    comm_agrs = PaceComm(
        group,
        local_world_size,
        capabilities=("ag", "rs"),
        ag_config=ag_cfg,
        rs_config=rs_cfg,
        p2p_domain_size=budget.p2p_domain_size,
    )
    try:
        assert comm_agrs.has_capability(PaceCap.AG) is True
        assert comm_agrs.has_capability(PaceCap.RS) is True
        assert comm_agrs.has_capability(PaceCap.SG) is False
        assert comm_agrs.has_capability(PaceCap.PP) is False
        assert comm_agrs.capabilities == (PaceCap.AG | PaceCap.RS)
        if budget.p2p_domain_size > 0:
            assert comm_agrs.p2p_domain_size == budget.p2p_domain_size

        # AG exact check
        ag_bytes = 4 << 20
        ag_shard = (ag_bytes // 2) // world_size
        gen = torch.Generator(device="cuda").manual_seed(1100 + rank)
        ag_in = torch.randn(ag_shard, dtype=torch.bfloat16, device="cuda", generator=gen)
        ag_ref = torch.empty(ag_shard * world_size, dtype=torch.bfloat16, device="cuda")
        dist.all_gather_into_tensor(ag_ref, ag_in, group=group)
        ag_out, _ = comm_agrs.all_gather(ag_in)
        torch.cuda.synchronize()
        assert torch.equal(ag_out, ag_ref), f"[rank {rank}] Test 1A AG mismatch!"

        # RS exact reference check
        align = comm_agrs.out_numel_alignment()
        rs_shard = _aligned_shard_elems(4 << 20, 2, world_size, align)
        rs_in = torch.randn((world_size, rs_shard), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.1
        rs_ref = torch.empty(rs_shard, dtype=torch.bfloat16, device="cuda")
        dist.reduce_scatter_tensor(rs_ref, rs_in.view(-1), op=dist.ReduceOp.SUM, group=group)
        rs_out, _ = comm_agrs.reduce_scatter(rs_in, red_op=dist.ReduceOp.SUM, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        assert torch.allclose(rs_out, rs_ref, rtol=2e-2, atol=rs_atol_bf16), (
            f"[rank {rank}] Test 1A RS mismatch! max_err={(rs_out - rs_ref).abs().max().item()}"
        )

        # Strict gating: SG and PP calls must raise RuntimeError
        sg_dummy = _make_sg_tensor_s0g1(64 << 10, world_size, rank, seed=1200)
        pp_dummy = torch.zeros(1024, dtype=torch.bfloat16, device="cuda")
        _assert_raises_runtime_error(lambda: comm_agrs.scatter_gather(sg_dummy, 0, 1), "SG on (ag,rs)", rank)
        _assert_raises_runtime_error(lambda: comm_agrs.send(pp_dummy, nxt), "send on (ag,rs)", rank)
        _assert_raises_runtime_error(lambda: comm_agrs.recv(pp_dummy, prv), "recv on (ag,rs)", rank)
        _assert_raises_runtime_error(
            lambda: comm_agrs.batch_isend_irecv([P2POp("send", pp_dummy, nxt), P2POp("recv", pp_dummy, prv)]),
            "batch_isend_irecv on (ag,rs)",
            rank,
        )
    finally:
        comm_agrs.destroy()
        del comm_agrs
        gc.collect()
        torch.cuda.synchronize()
        dist.barrier(group=group)

    _r0(rank, "  PASS [1A]: capabilities=('ag', 'rs') -> AG/RS verified, SG/PP strictly gated (RuntimeError)")

    # --- 1B: capabilities=("sg", "pp") ---
    comm_sgpp = PaceComm(
        group,
        local_world_size,
        capabilities=("sg", "pp"),
        sg_config=sg_cfg,
        pp_config=pp_cfg,
        p2p_domain_size=budget.p2p_domain_size,
    )
    try:
        assert comm_sgpp.has_capability(PaceCap.AG) is False
        assert comm_sgpp.has_capability(PaceCap.RS) is False
        assert comm_sgpp.has_capability(PaceCap.SG) is True
        assert comm_sgpp.has_capability(PaceCap.PP) is True
        assert comm_sgpp.capabilities == (PaceCap.SG | PaceCap.PP)

        # SG exact checks (s0g1 and s1g0)
        x_s0g1 = _make_sg_tensor_s0g1(4 << 20, world_size, rank, seed=1300)
        ref_s0g1 = _nccl_sg_ref(x_s0g1, 0, 1, group)
        out_s0g1, _ = comm_sgpp.scatter_gather(x_s0g1, 0, 1)
        torch.cuda.synchronize()
        assert torch.equal(out_s0g1, ref_s0g1), f"[rank {rank}] Test 1B SG s0g1 mismatch!"

        x_s1g0 = _make_sg_tensor_s1g0(4 << 20, world_size, rank, seed=1400)
        ref_s1g0 = _nccl_sg_ref(x_s1g0, 1, 0, group)
        out_s1g0, _ = comm_sgpp.scatter_gather(x_s1g0, 1, 0)
        torch.cuda.synchronize()
        assert torch.equal(out_s1g0, ref_s1g0), f"[rank {rank}] Test 1B SG s1g0 mismatch!"

        # PP 1F1B bidirectional exact check
        s_fwd, s_bwd, r_prv, r_nxt, exp_prv, exp_nxt = _make_pp_1f1b_tensors(4 << 20, rank, nxt, prv, tag=1)
        comm_sgpp.batch_isend_irecv([
            P2POp("send", s_fwd, nxt),
            P2POp("recv", r_prv, prv),
            P2POp("send", s_bwd, prv),
            P2POp("recv", r_nxt, nxt),
        ])
        torch.cuda.synchronize()
        assert torch.equal(r_prv, exp_prv), f"[rank {rank}] Test 1B PP 1F1B r_prv mismatch!"
        assert torch.equal(r_nxt, exp_nxt), f"[rank {rank}] Test 1B PP 1F1B r_nxt mismatch!"

        # Strict gating: AG and RS calls must raise RuntimeError
        ag_dummy = torch.zeros(1024, dtype=torch.bfloat16, device="cuda")
        rs_dummy = torch.zeros((world_size, 1024), dtype=torch.bfloat16, device="cuda")
        _assert_raises_runtime_error(lambda: comm_sgpp.all_gather(ag_dummy), "AG on (sg,pp)", rank)
        _assert_raises_runtime_error(lambda: comm_sgpp.reduce_scatter(rs_dummy), "RS on (sg,pp)", rank)
    finally:
        comm_sgpp.destroy()
        del comm_sgpp
        gc.collect()
        torch.cuda.synchronize()
        dist.barrier(group=group)

    _r0(rank, "  PASS [1B]: capabilities=('sg', 'pp') -> SG/PP verified, AG/RS strictly gated (RuntimeError)")


# ============================================================================
# Test 2 — Unified PaceCap.ALL Buffer Reuse & Memory Accounting
# ============================================================================


def run_test_2_unified_memory_accounting(
    budget: TopoBudget,
    group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    local_world_size: int,
) -> PaceComm:
    _r0(rank, "\n================ [Test 2] Unified PaceCap.ALL Buffer Reuse & Memory Accounting ================")
    ag_cfg, rs_cfg, sg_cfg, pp_cfg = _build_cap_configs(budget, world_size, local_world_size)

    comm = PaceComm(
        group,
        local_world_size,
        capabilities=PaceCap.ALL,
        ag_config=ag_cfg,
        rs_config=rs_cfg,
        sg_config=sg_cfg,
        pp_config=pp_cfg,
        p2p_domain_size=budget.p2p_domain_size,
    )

    for cap in (PaceCap.AG, PaceCap.RS, PaceCap.SG, PaceCap.PP):
        assert comm.has_capability(cap), f"[rank {rank}] Missing capability {cap} on PaceCap.ALL comm!"
    assert comm.capabilities == PaceCap.ALL
    if budget.p2p_domain_size > 0:
        assert comm.p2p_domain_size == budget.p2p_domain_size

    ag_b = int(comm.cap_buffer_bytes(PaceCap.AG))
    rs_b = int(comm.cap_buffer_bytes(PaceCap.RS))
    sg_b = int(comm.cap_buffer_bytes(PaceCap.SG))
    pp_b = int(comm.cap_buffer_bytes(PaceCap.PP))
    sum_b = ag_b + rs_b + sg_b + pp_b
    max_b = max(ag_b, rs_b, sg_b, pp_b)
    shared_b = int(comm.shared_buffer_bytes)
    sig_b = int(comm.signal_arena_bytes)
    total_b = int(comm.total_shared_memory_bytes)

    assert ag_b > 0 and rs_b > 0 and sg_b > 0 and pp_b > 0, (
        f"[rank {rank}] Expected positive cap_buffer_bytes for all 4 caps: {(ag_b, rs_b, sg_b, pp_b)}"
    )
    assert shared_b == max_b, (
        f"[rank {rank}] shared_buffer_bytes={shared_b} != max(ag,rs,sg,pp)={max_b}"
    )
    assert shared_b < sum_b, (
        f"[rank {rank}] Expected strict buffer reuse savings: shared={shared_b} < sum={sum_b}"
    )
    assert sig_b > 0, f"[rank {rank}] Expected positive signal_arena_bytes, got {sig_b}"
    assert total_b >= shared_b + sig_b, (
        f"[rank {rank}] total_shared_memory_bytes={total_b} < shared+sig={shared_b + sig_b}"
    )

    mib = 1024.0 * 1024.0
    sep_total_b = sum_b + 4 * SIGNAL_ARENA_PER_COMM_BYTES
    data_saved_b = sum_b - shared_b
    data_saved_pct = 100.0 * data_saved_b / float(sum_b)
    total_saved_b = sep_total_b - total_b
    total_saved_pct = 100.0 * total_saved_b / float(sep_total_b)

    _r0(
        rank,
        f"  Topology={budget.name} | world={world_size} | p2p_domain_size={comm.p2p_domain_size} "
        f"(domains={comm.num_p2p_domains}, nccl_lsa={comm.nccl_lsa_team_size}, gin_ctx={comm.gin_ctx_count})",
    )
    _r0(
        rank,
        f"  SM budgets: AG={comm.ag_num_sms}, RS={comm.rs_num_sms}, SG={comm.sg_num_sms}, PP={comm.pp_num_sms} "
        f"| inter_backend={comm.inter_backend_name()}",
    )
    _r0(rank, "  +--------------------------------+---------------+---------------+")
    _r0(rank, f"  | {'Component':<30} | {'Bytes':>13} | {'Size (MiB)':>13} |")
    _r0(rank, "  +--------------------------------+---------------+---------------+")
    _r0(rank, f"  | {'cap_buffer_bytes(AG)':<30} | {ag_b:>13,d} | {ag_b / mib:>10.2f} MiB |")
    _r0(rank, f"  | {'cap_buffer_bytes(RS)':<30} | {rs_b:>13,d} | {rs_b / mib:>10.2f} MiB |")
    _r0(rank, f"  | {'cap_buffer_bytes(SG)':<30} | {sg_b:>13,d} | {sg_b / mib:>10.2f} MiB |")
    _r0(rank, f"  | {'cap_buffer_bytes(PP)':<30} | {pp_b:>13,d} | {pp_b / mib:>10.2f} MiB |")
    _r0(rank, "  +--------------------------------+---------------+---------------+")
    _r0(rank, f"  | {'4 Separate Comms Data Sum':<30} | {sum_b:>13,d} | {sum_b / mib:>10.2f} MiB |")
    _r0(rank, f"  | {'Unified shared_buffer_bytes':<30} | {shared_b:>13,d} | {shared_b / mib:>10.2f} MiB |")
    _r0(rank, f"  | {'Unified signal_arena_bytes':<30} | {sig_b:>13,d} | {sig_b / mib:>10.2f} MiB |")
    _r0(rank, f"  | {'Unified total_shared_memory':<30} | {total_b:>13,d} | {total_b / mib:>10.2f} MiB |")
    _r0(rank, "  +--------------------------------+---------------+---------------+")
    _r0(
        rank,
        f"  HBM Saved vs 4 Separate Comms: Data={data_saved_b / mib:.2f} MiB ({data_saved_pct:.1f}%), "
        f"Total(Data+Sig)={total_saved_b / mib:.2f} MiB ({total_saved_pct:.1f}%)",
    )
    _r0(rank, "  PASS [Test 2]: shared_buffer_bytes == max(AG,RS,SG,PP) < sum(AG,RS,SG,PP)")
    return comm


# ============================================================================
# Test 3 — Intense Interleaved Cross-Collective Correctness Stress Test
# ============================================================================


def _finish_event(evt: Optional[EventOverlap], async_mode: bool, label: str, rank: int) -> None:
    if async_mode:
        assert evt is not None and isinstance(evt, EventOverlap), (
            f"[rank {rank}] Expected EventOverlap in async mode for {label}, got {evt!r}"
        )
        evt.current_stream_wait()
    else:
        assert evt is None, f"[rank {rank}] Expected None event in sync mode for {label}, got {evt!r}"


def run_test_3_interleaved_stress(
    comm: PaceComm,
    budget: TopoBudget,
    group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    local_world_size: int,
    num_rounds: int,
) -> None:
    _r0(
        rank,
        f"\n================ [Test 3] Interleaved Cross-Collective Stress ({num_rounds} rounds) ================",
    )
    nxt, prv = _select_1f1b_peers(budget.name, rank, world_size, local_world_size)
    align = comm.out_numel_alignment()
    rs_bf16_atol = 1e-1 if world_size >= 8 else 2e-2

    # Part 3A: 20 interleaved rounds across 64 KiB, 4 MiB, 16 MiB, 64 MiB in BOTH sync and async modes.
    # Cycle async_mode by block of len(STRESS_SIZES_BYTES) so EVERY size is exercised in both sync & async!
    for r in range(num_rounds):
        size_label, nbytes = STRESS_SIZES_BYTES[r % len(STRESS_SIZES_BYTES)]
        async_mode = ((r // len(STRESS_SIZES_BYTES)) % 2) == 1
        mode_tag = "async" if async_mode else "sync"
        seed = 10000 + r * 97 + rank
        gen = torch.Generator(device="cuda").manual_seed(seed)

        # 1. AG (BF16)
        ag_shard = (nbytes // 2) // world_size
        ag_in = torch.randn(ag_shard, dtype=torch.bfloat16, device="cuda", generator=gen)
        ag_ref = torch.empty(ag_shard * world_size, dtype=torch.bfloat16, device="cuda")
        dist.all_gather_into_tensor(ag_ref, ag_in, group=group)
        ag_out, evt = comm.all_gather(ag_in, async_finish=async_mode)
        _finish_event(evt, async_mode, f"r{r}:AG", rank)
        torch.cuda.synchronize()
        assert torch.equal(ag_out, ag_ref), f"[rank {rank}] r={r} ({size_label},{mode_tag}) AG mismatch!"

        # 2. RS (SUM BF16)
        rs_bf16_shard = _aligned_shard_elems(nbytes, 2, world_size, align)
        rs_bf16_in = torch.randn((world_size, rs_bf16_shard), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.1
        rs_bf16_ref = torch.empty(rs_bf16_shard, dtype=torch.bfloat16, device="cuda")
        dist.reduce_scatter_tensor(rs_bf16_ref, rs_bf16_in.view(-1), op=dist.ReduceOp.SUM, group=group)
        rs_bf16_out, evt = comm.reduce_scatter(
            rs_bf16_in,
            red_op=dist.ReduceOp.SUM,
            out_dtype=torch.bfloat16,
            async_finish=async_mode,
        )
        _finish_event(evt, async_mode, f"r{r}:RS_SUM_BF16", rank)
        torch.cuda.synchronize()
        assert torch.allclose(rs_bf16_out, rs_bf16_ref, rtol=2e-2, atol=rs_bf16_atol), (
            f"[rank {rank}] r={r} ({size_label},{mode_tag}) RS(SUM BF16) mismatch! "
            f"max_err={(rs_bf16_out - rs_bf16_ref).abs().max().item()}"
        )

        # 3. SG (s0g1 BF16)
        sg0_in = _make_sg_tensor_s0g1(nbytes, world_size, rank, seed=20000 + r * 53)
        sg0_ref = _nccl_sg_ref(sg0_in, 0, 1, group)
        sg0_out, evt = comm.scatter_gather(sg0_in, 0, 1, async_finish=async_mode)
        _finish_event(evt, async_mode, f"r{r}:SG_s0g1", rank)
        torch.cuda.synchronize()
        assert torch.equal(sg0_out, sg0_ref), f"[rank {rank}] r={r} ({size_label},{mode_tag}) SG(s0g1) mismatch!"

        # 4. Explicit barrier()
        b_evt = comm.barrier(async_finish=async_mode)
        _finish_event(b_evt, async_mode, f"r{r}:barrier", rank)

        # 5. PP (1F1B bidirectional BF16)
        s_fwd, s_bwd, r_prv, r_nxt, exp_prv, exp_nxt = _make_pp_1f1b_tensors(nbytes, rank, nxt, prv, tag=r + 10)
        pp_evt = comm.batch_isend_irecv(
            [
                P2POp("send", s_fwd, nxt),
                P2POp("recv", r_prv, prv),
                P2POp("send", s_bwd, prv),
                P2POp("recv", r_nxt, nxt),
            ],
            async_op=async_mode,
        )
        _finish_event(pp_evt, async_mode, f"r{r}:PP_1F1B", rank)
        torch.cuda.synchronize()
        assert torch.equal(r_prv, exp_prv), f"[rank {rank}] r={r} ({size_label},{mode_tag}) PP r_prv mismatch!"
        assert torch.equal(r_nxt, exp_nxt), f"[rank {rank}] r={r} ({size_label},{mode_tag}) PP r_nxt mismatch!"

        # 6. AG (fp32 -> bf16 cast)
        ag_f32_in = torch.randn(ag_shard, dtype=torch.float32, device="cuda", generator=gen) * 0.5
        ag_cast_ref = torch.empty(ag_shard * world_size, dtype=torch.bfloat16, device="cuda")
        dist.all_gather_into_tensor(ag_cast_ref, ag_f32_in.to(torch.bfloat16), group=group)
        ag_cast_out, evt = comm.all_gather(
            ag_f32_in,
            input_dtype_mapping=(torch.float32, torch.bfloat16),
            async_finish=async_mode,
        )
        _finish_event(evt, async_mode, f"r{r}:AG_f32_to_bf16", rank)
        torch.cuda.synchronize()
        assert torch.equal(ag_cast_out, ag_cast_ref), (
            f"[rank {rank}] r={r} ({size_label},{mode_tag}) AG(fp32->bf16) mismatch!"
        )

        # 7. RS (AVG FP32)
        rs_f32_shard = _aligned_shard_elems(nbytes, 4, world_size, align)
        rs_f32_in = torch.randn((world_size, rs_f32_shard), dtype=torch.float32, device="cuda", generator=gen)
        rs_f32_ref = torch.empty(rs_f32_shard, dtype=torch.float32, device="cuda")
        # Compute SUM / world_size for reference (NCCL_P2P_DISABLE=1 + SHM_DISABLE=1 has a known
        # NCCL ReduceOp.AVG quirk on small FP32 tensors where NCCL returns unscaled SUM).
        dist.reduce_scatter_tensor(rs_f32_ref, rs_f32_in.view(-1), op=dist.ReduceOp.SUM, group=group)
        rs_f32_ref.div_(float(world_size))
        rs_f32_out, evt = comm.reduce_scatter(
            rs_f32_in,
            red_op=dist.ReduceOp.AVG,
            out_dtype=torch.float32,
            async_finish=async_mode,
        )
        _finish_event(evt, async_mode, f"r{r}:RS_AVG_FP32", rank)
        torch.cuda.synchronize()
        assert torch.allclose(rs_f32_out, rs_f32_ref, rtol=1e-3, atol=1e-3), (
            f"[rank {rank}] r={r} ({size_label},{mode_tag}) RS(AVG FP32) mismatch! "
            f"max_err={(rs_f32_out - rs_f32_ref).abs().max().item()}"
        )

        # 8. SG (s1g0 BF16)
        sg1_in = _make_sg_tensor_s1g0(nbytes, world_size, rank, seed=30000 + r * 59)
        sg1_ref = _nccl_sg_ref(sg1_in, 1, 0, group)
        sg1_out, evt = comm.scatter_gather(sg1_in, 1, 0, async_finish=async_mode)
        _finish_event(evt, async_mode, f"r{r}:SG_s1g0", rank)
        torch.cuda.synchronize()
        assert torch.equal(sg1_out, sg1_ref), f"[rank {rank}] r={r} ({size_label},{mode_tag}) SG(s1g0) mismatch!"

        if (r + 1) % 5 == 0 or r == num_rounds - 1:
            _r0(rank, f"  Round {r + 1:2d}/{num_rounds} ({size_label:>6}, {mode_tag:<5}): all 8 interleaved ops PASS")

    # Part 3B: Direct NO-EXPLICIT-BARRIER AG -> RS -> SG -> AG back-to-back on GPU stream
    # (ZERO host sync and ZERO explicit barrier() between collectives!) at 64 MiB and 256 MiB,
    # directly proving automatic transition barriers prevent buffer corruption even when
    # AG Simple-Ring uses no_exit_wait=1 and SG uses no_exit_ack=1 at 256 MiB.
    for mb in (64, 256):
        nbytes = mb << 20
        ag_shard = (nbytes // 2) // world_size
        rs_shard = _aligned_shard_elems(nbytes, 2, world_size, align)
        gen = torch.Generator(device="cuda").manual_seed(70000 + mb * 19 + rank)

        ag1_in = torch.randn(ag_shard, dtype=torch.bfloat16, device="cuda", generator=gen)
        ag2_in = torch.randn(ag_shard, dtype=torch.bfloat16, device="cuda", generator=gen)
        rs_in = torch.randn((world_size, rs_shard), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.1
        sg_in = _make_sg_tensor_s0g1(nbytes, world_size, rank, seed=80000 + mb * 23)

        # Compute NCCL references upfront BEFORE back-to-back PaceComm chain
        ag1_ref = torch.empty(ag_shard * world_size, dtype=torch.bfloat16, device="cuda")
        ag2_ref = torch.empty(ag_shard * world_size, dtype=torch.bfloat16, device="cuda")
        rs_ref = torch.empty(rs_shard, dtype=torch.bfloat16, device="cuda")
        dist.all_gather_into_tensor(ag1_ref, ag1_in, group=group)
        dist.all_gather_into_tensor(ag2_ref, ag2_in, group=group)
        dist.reduce_scatter_tensor(rs_ref, rs_in.view(-1), op=dist.ReduceOp.SUM, group=group)
        sg_ref = _nccl_sg_ref(sg_in, 0, 1, group)
        torch.cuda.synchronize()
        dist.barrier(group=group)

        for async_mode in (False, True):
            mode_tag = "async" if async_mode else "sync"
            out_ag1 = torch.empty_like(ag1_ref)
            out_rs = torch.empty_like(rs_ref)
            out_sg = torch.empty_like(sg_ref)
            out_ag2 = torch.empty_like(ag2_ref)

            # Enqueue AG -> RS -> SG -> AG back-to-back WITHOUT explicit barrier() or host sync!
            _, e1 = comm.all_gather(ag1_in, out=out_ag1, async_finish=async_mode)
            if e1 is not None:
                e1.current_stream_wait()
            _, e2 = comm.reduce_scatter(
                rs_in, red_op=dist.ReduceOp.SUM, out_dtype=torch.bfloat16, out=out_rs, async_finish=async_mode
            )
            if e2 is not None:
                e2.current_stream_wait()
            _, e3 = comm.scatter_gather(sg_in, 0, 1, out=out_sg, async_finish=async_mode)
            if e3 is not None:
                e3.current_stream_wait()
            _, e4 = comm.all_gather(ag2_in, out=out_ag2, async_finish=async_mode)
            if e4 is not None:
                e4.current_stream_wait()

            torch.cuda.synchronize()
            assert torch.equal(out_ag1, ag1_ref), f"[rank {rank}] No-barrier {mb}MiB ({mode_tag}) AG1 mismatch!"
            assert torch.allclose(out_rs, rs_ref, rtol=2e-2, atol=rs_bf16_atol), (
                f"[rank {rank}] No-barrier {mb}MiB ({mode_tag}) RS mismatch! "
                f"max_err={(out_rs - rs_ref).abs().max().item()}"
            )
            assert torch.equal(out_sg, sg_ref), f"[rank {rank}] No-barrier {mb}MiB ({mode_tag}) SG mismatch!"
            assert torch.equal(out_ag2, ag2_ref), f"[rank {rank}] No-barrier {mb}MiB ({mode_tag}) AG2 mismatch!"

            # Release large temporaries promptly before next iteration
            del out_ag1, out_rs, out_sg, out_ag2

        del ag1_in, ag2_in, rs_in, sg_in, ag1_ref, ag2_ref, rs_ref, sg_ref
        torch.cuda.empty_cache()
        _r0(rank, f"  PASS [No-Explicit-Barrier {mb:3d} MiB]: back-to-back AG -> RS -> SG -> AG (sync & async) exact")

    dist.barrier(group=group)
    _r0(rank, "  PASS [Test 3]: All interleaved stress rounds & 256 MiB no-barrier buffer-reuse transitions verified")


# ============================================================================
# Test 4 — Explicit barrier() Correctness, Zero-Double-Barrier & Latency Benchmark
# ============================================================================


def run_test_4_barrier_and_latency(
    comm: PaceComm,
    budget: TopoBudget,
    group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    local_world_size: int,
) -> None:
    _r0(rank, "\n================ [Test 4] Explicit barrier(), Zero-Double-Barrier & Latency ================")
    nxt, prv = _select_1f1b_peers(budget.name, rank, world_size, local_world_size)
    align = comm.out_numel_alignment()

    # Small tensors for deterministic state-machine verification
    ag_t = torch.ones(256, dtype=torch.bfloat16, device="cuda") * float(rank + 1)
    rs_t = torch.ones((world_size, max(256, align)), dtype=torch.bfloat16, device="cuda") * 0.1
    sg_t = _make_sg_tensor_s0g1(64 << 10, world_size, rank, seed=40000)
    s_fwd, s_bwd, r_prv, r_nxt, exp_prv, exp_nxt = _make_pp_1f1b_tensors(64 << 10, rank, nxt, prv, tag=42)

    # Reset into clean NONE state via explicit barrier
    comm.barrier()
    c0 = int(comm.barrier_count)

    # 1. Explicit barrier() increments barrier_count by exactly +1 and returns None when sync
    sync_ret = comm.barrier(async_finish=False)
    assert sync_ret is None, f"[rank {rank}] Expected None from sync barrier(), got {sync_ret!r}"
    assert int(comm.barrier_count) == c0 + 1, (
        f"[rank {rank}] Expected barrier_count={c0 + 1} after explicit barrier, got {comm.barrier_count}"
    )

    # 2. AG after barrier() emits 0 extra barriers; AG -> AG emits 0 barriers
    comm.all_gather(ag_t)
    assert int(comm.barrier_count) == c0 + 1, (
        f"[rank {rank}] Expected 0 extra barriers on barrier()->AG, got delta={int(comm.barrier_count) - (c0 + 1)}"
    )
    comm.all_gather(ag_t)
    assert int(comm.barrier_count) == c0 + 1, (
        f"[rank {rank}] Expected 0 barriers on AG->AG, got delta={int(comm.barrier_count) - (c0 + 1)}"
    )

    # 3. Cross-cap transition AG -> RS emits exactly +1 barrier; RS -> RS emits 0
    comm.reduce_scatter(rs_t, red_op=dist.ReduceOp.SUM, out_dtype=torch.bfloat16)
    assert int(comm.barrier_count) == c0 + 2, (
        f"[rank {rank}] Expected +1 barrier on AG->RS, got {comm.barrier_count} vs {c0 + 2}"
    )
    comm.reduce_scatter(rs_t, red_op=dist.ReduceOp.SUM, out_dtype=torch.bfloat16)
    assert int(comm.barrier_count) == c0 + 2, (
        f"[rank {rank}] Expected 0 barriers on RS->RS, got {comm.barrier_count} vs {c0 + 2}"
    )

    # 4. AG -> barrier() -> RS (and RS -> barrier() -> SG): ZERO double barrier!
    comm.barrier()
    assert int(comm.barrier_count) == c0 + 3
    comm.scatter_gather(sg_t, 0, 1)
    assert int(comm.barrier_count) == c0 + 3, (
        f"[rank {rank}] DOUBLE BARRIER detected on RS->barrier()->SG! count={comm.barrier_count} vs {c0 + 3}"
    )

    # Explicitly test AG -> barrier() -> RS as specified
    comm.all_gather(ag_t)  # SG -> AG (+1 => c0 + 4)
    assert int(comm.barrier_count) == c0 + 4
    comm.barrier()         # explicit (+1 => c0 + 5)
    assert int(comm.barrier_count) == c0 + 5
    comm.reduce_scatter(rs_t, red_op=dist.ReduceOp.SUM, out_dtype=torch.bfloat16)  # +0!
    assert int(comm.barrier_count) == c0 + 5, (
        f"[rank {rank}] DOUBLE BARRIER detected on AG->barrier()->RS! count={comm.barrier_count} vs {c0 + 5}"
    )

    # 5. Cross-cap RS -> barrier() -> PP (+1, zero auto-barrier on PP so subset-rank P2P cannot deadlock)
    #    and PP -> AG (+1 automatic barrier when returning to a full collective)
    comm.barrier()
    assert int(comm.barrier_count) == c0 + 6
    comm.batch_isend_irecv([
        P2POp("send", s_fwd, nxt),
        P2POp("recv", r_prv, prv),
        P2POp("send", s_bwd, prv),
        P2POp("recv", r_nxt, nxt),
    ])
    assert int(comm.barrier_count) == c0 + 6
    torch.cuda.synchronize()
    assert torch.equal(r_prv, exp_prv) and torch.equal(r_nxt, exp_nxt)

    comm.all_gather(ag_t)
    assert int(comm.barrier_count) == c0 + 7

    # 6. barrier(async_finish=True) returns EventOverlap whose .wait() works cleanly
    b_evt = comm.barrier(async_finish=True)
    assert isinstance(b_evt, EventOverlap), (
        f"[rank {rank}] Expected EventOverlap from barrier(async_finish=True), got {type(b_evt)}"
    )
    b_evt.wait()
    assert int(comm.barrier_count) == c0 + 8
    comm.scatter_gather(sg_t, 0, 1)  # +0 after async barrier!
    assert int(comm.barrier_count) == c0 + 8, (
        f"[rank {rank}] DOUBLE BARRIER after async barrier()! count={comm.barrier_count} vs {c0 + 8}"
    )
    torch.cuda.synchronize()
    _r0(rank, "  PASS [State Machine]: explicit +1, same-cap +0, cross-cap +1, AG->barrier()->RS +1 (zero double barrier), async EventOverlap.wait()")

    # 7. Latency benchmark: 50 warmup + 200 timed iterations
    warmup_iters = 50
    timed_iters = 200
    for _ in range(warmup_iters):
        comm.barrier()
    torch.cuda.synchronize()
    dist.barrier(group=group)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(timed_iters):
        comm.barrier()
    end.record()
    torch.cuda.synchronize()

    local_mean_us = (start.elapsed_time(end) * 1000.0) / float(timed_iters)
    t_max = torch.tensor([local_mean_us], dtype=torch.float64, device="cuda")
    dist.all_reduce(t_max, op=dist.ReduceOp.MAX, group=group)
    max_mean_us = float(t_max.item())
    _r0(
        rank,
        f"  PaceComm.barrier() Latency ({warmup_iters} warmup + {timed_iters} iters): "
        f"mean_us={max_mean_us:.2f} us (rank0={local_mean_us:.2f} us)",
    )
    _r0(rank, "  PASS [Test 4]: Explicit barrier() correctness, zero-double-barrier & latency benchmark complete")


# ============================================================================
# Test 5 — Zero-Regression Throughput Benchmark (PaceComm(ALL) vs Pure NCCL)
# ============================================================================


def run_test_5_throughput_benchmark(
    comm: PaceComm,
    budget: TopoBudget,
    group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    local_world_size: int,
    warmup: int,
    iters: int,
) -> None:
    _r0(
        rank,
        f"\n================ [Test 5] Throughput Benchmark: PaceComm(ALL) vs Pure NCCL ({budget.name}) ================",
    )
    nxt, prv = _select_1f1b_peers(budget.name, rank, world_size, local_world_size)
    align = comm.out_numel_alignment()
    rs_bf16_atol = 1e-1 if world_size >= 8 else 2e-2

    rows: List[Tuple[str, int, float, float, float, float, float]] = []

    # 1. All-Gather (AG)
    for mb in BENCH_SIZES_MIB:
        total_bytes = mb << 20
        shard_elems = (total_bytes // 2) // world_size
        gen = torch.Generator(device="cuda").manual_seed(51000 + mb + rank)
        inp = torch.randn(shard_elems, dtype=torch.bfloat16, device="cuda", generator=gen)
        out_nccl = torch.empty(shard_elems * world_size, dtype=torch.bfloat16, device="cuda")
        out_pace = torch.empty_like(out_nccl)

        # Verify exact match before timing
        dist.all_gather_into_tensor(out_nccl, inp, group=group)
        comm.all_gather(inp, out=out_pace)
        torch.cuda.synchronize()
        assert torch.equal(out_pace, out_nccl), f"[rank {rank}] Test 5 AG {mb}MiB mismatch!"

        nccl_ms = _bench_max_ms(lambda: dist.all_gather_into_tensor(out_nccl, inp, group=group), group, warmup, iters)
        pace_ms = _bench_max_ms(lambda: comm.all_gather(inp, out=out_pace), group, warmup, iters)
        nccl_bw = _algbw_gbps(total_bytes, nccl_ms)
        pace_bw = _algbw_gbps(total_bytes, pace_ms)
        pct = 100.0 * pace_bw / nccl_bw if nccl_bw > 0 else 0.0
        rows.append(("AG", mb, nccl_bw, pace_bw, pct, nccl_ms, pace_ms))
        del inp, out_nccl, out_pace

    # 2. Reduce-Scatter (RS SUM BF16)
    for mb in BENCH_SIZES_MIB:
        shard_elems = _aligned_shard_elems(mb << 20, 2, world_size, align)
        actual_bytes = world_size * shard_elems * 2
        gen = torch.Generator(device="cuda").manual_seed(52000 + mb + rank)
        x = torch.randn((world_size, shard_elems), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.1
        x_flat = x.view(-1)
        y_nccl = torch.empty(shard_elems, dtype=torch.bfloat16, device="cuda")
        y_pace = torch.empty_like(y_nccl)

        dist.reduce_scatter_tensor(y_nccl, x_flat, op=dist.ReduceOp.SUM, group=group)
        comm.reduce_scatter(x, red_op=dist.ReduceOp.SUM, out_dtype=torch.bfloat16, out=y_pace)
        torch.cuda.synchronize()
        assert torch.allclose(y_pace, y_nccl, rtol=2e-2, atol=rs_bf16_atol), (
            f"[rank {rank}] Test 5 RS {mb}MiB mismatch! max_err={(y_pace - y_nccl).abs().max().item()}"
        )

        nccl_ms = _bench_max_ms(
            lambda: dist.reduce_scatter_tensor(y_nccl, x_flat, op=dist.ReduceOp.SUM, group=group),
            group, warmup, iters,
        )
        pace_ms = _bench_max_ms(
            lambda: comm.reduce_scatter(x, red_op=dist.ReduceOp.SUM, out_dtype=torch.bfloat16, out=y_pace),
            group, warmup, iters,
        )
        nccl_bw = _algbw_gbps(actual_bytes, nccl_ms)
        pace_bw = _algbw_gbps(actual_bytes, pace_ms)
        pct = 100.0 * pace_bw / nccl_bw if nccl_bw > 0 else 0.0
        rows.append(("RS", mb, nccl_bw, pace_bw, pct, nccl_ms, pace_ms))
        del x, x_flat, y_nccl, y_pace

    # 3. Scatter-Gather (SG s0g1 BF16)
    for mb in BENCH_SIZES_MIB:
        x_sg = _make_sg_tensor_s0g1(mb << 20, world_size, rank, seed=53000 + mb)
        sg_bytes = x_sg.numel() * x_sg.element_size()
        S, H, D = x_sg.shape
        nccl_in = x_sg.view(world_size, S // world_size, H, D)
        nccl_out = torch.empty_like(nccl_in)
        out_sg = torch.empty((S // world_size, H * world_size, D), dtype=torch.bfloat16, device="cuda")

        ref_sg = _nccl_sg_ref(x_sg, 0, 1, group)
        comm.scatter_gather(x_sg, 0, 1, out=out_sg)
        torch.cuda.synchronize()
        assert torch.equal(out_sg, ref_sg), f"[rank {rank}] Test 5 SG(s0g1) {mb}MiB mismatch!"
        del ref_sg

        nccl_ms = _bench_max_ms(
            lambda: dist.all_to_all_single(nccl_out, nccl_in, group=group),
            group, warmup, iters,
        )
        pace_ms = _bench_max_ms(
            lambda: comm.scatter_gather(x_sg, 0, 1, out=out_sg),
            group, warmup, iters,
        )
        nccl_bw = _algbw_gbps(sg_bytes, nccl_ms)
        pace_bw = _algbw_gbps(sg_bytes, pace_ms)
        pct = 100.0 * pace_bw / nccl_bw if nccl_bw > 0 else 0.0
        rows.append(("SG (s0g1)", mb, nccl_bw, pace_bw, pct, nccl_ms, pace_ms))
        del x_sg, nccl_in, nccl_out, out_sg

    # 4. Pipeline Parallelism P2P (PP 1F1B bidirectional BF16)
    for mb in BENCH_SIZES_MIB:
        nbytes = mb << 20
        s_fwd, s_bwd, r_prv, r_nxt, exp_prv, exp_nxt = _make_pp_1f1b_tensors(nbytes, rank, nxt, prv, tag=mb)

        def _nccl_1f1b(sf=s_fwd, sb=s_bwd, rp=r_prv, rn=r_nxt):
            reqs = dist.batch_isend_irecv([
                dist.P2POp(dist.isend, sf, nxt, group=group),
                dist.P2POp(dist.irecv, rp, prv, group=group),
                dist.P2POp(dist.isend, sb, prv, group=group),
                dist.P2POp(dist.irecv, rn, nxt, group=group),
            ])
            for req in reqs:
                req.wait()

        def _pace_1f1b(sf=s_fwd, sb=s_bwd, rp=r_prv, rn=r_nxt):
            comm.batch_isend_irecv([
                P2POp("send", sf, nxt),
                P2POp("recv", rp, prv),
                P2POp("send", sb, prv),
                P2POp("recv", rn, nxt),
            ])

        r_prv.zero_()
        r_nxt.zero_()
        _nccl_1f1b()
        torch.cuda.synchronize()
        assert torch.equal(r_prv, exp_prv) and torch.equal(r_nxt, exp_nxt), (
            f"[rank {rank}] Test 5 NCCL PP {mb}MiB mismatch!"
        )

        r_prv.zero_()
        r_nxt.zero_()
        _pace_1f1b()
        torch.cuda.synchronize()
        assert torch.equal(r_prv, exp_prv) and torch.equal(r_nxt, exp_nxt), (
            f"[rank {rank}] Test 5 PaceComm PP {mb}MiB mismatch!"
        )

        nccl_ms = _bench_max_ms(_nccl_1f1b, group, warmup, iters)
        pace_ms = _bench_max_ms(_pace_1f1b, group, warmup, iters)
        nccl_bw = _algbw_gbps(2 * nbytes, nccl_ms)
        pace_bw = _algbw_gbps(2 * nbytes, pace_ms)
        pct = 100.0 * pace_bw / nccl_bw if nccl_bw > 0 else 0.0
        rows.append(("PP (1F1B)", mb, nccl_bw, pace_bw, pct, nccl_ms, pace_ms))
        del s_fwd, s_bwd, r_prv, r_nxt, exp_prv, exp_nxt

    torch.cuda.empty_cache()

    _r0(rank, "  +------------+----------+---------------+---------------+----------+------------+------------+")
    _r0(
        rank,
        f"  | {'Collective':<10} | {'Size':>8} | {'NCCL (GB/s)':>13} | {'Pace (GB/s)':>13} | "
        f"{'%NCCL':>8} | {'NCCL (ms)':>10} | {'Pace (ms)':>10} |",
    )
    _r0(rank, "  +------------+----------+---------------+---------------+----------+------------+------------+")
    for coll, mb, nbw, pbw, pct, nms, pms in rows:
        _r0(
            rank,
            f"  | {coll:<10} | {mb:>4d} MiB | {nbw:>13.2f} | {pbw:>13.2f} | "
            f"{pct:>7.1f}% | {nms:>10.3f} | {pms:>10.3f} |",
        )
    _r0(rank, "  +------------+----------+---------------+---------------+----------+------------+------------+")
    avg_pct = sum(r[4] for r in rows) / float(len(rows))
    _r0(rank, f"  Summary ({len(rows)} cells on single unified PaceComm(ALL)): mean %NCCL = {avg_pct:.1f}%")
    _r0(rank, "  PASS [Test 5]: All 12 throughput benchmark cells verified & measured")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified PaceComm GB300 Multi-GPU & Multi-Node Test Suite")
    parser.add_argument("topo", choices=VALID_TOPOS, help="Cluster topology: nvl4 | nvl16 | ib2x4 | rdma2x4")
    parser.add_argument("--rounds", type=int, default=20, help="Number of interleaved rounds in Test 3 (default: 20)")
    parser.add_argument("--warmup", type=int, default=10, help="Benchmark warmup iterations in Test 5 (default: 10)")
    parser.add_argument("--iters", type=int, default=30, help="Benchmark timed iterations in Test 5 (default: 30)")
    parser.add_argument("--skip-bench", action="store_true", help="Skip Test 5 throughput benchmark")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    budget = TOPO_BUDGETS[args.topo]
    rank, world_size, local_rank, local_world_size, group = _init_distributed()

    _r0(
        rank,
        f"==================================================================================\n"
        f" Unified PaceComm GB300 GPU Test & Benchmark Suite\n"
        f" topo={budget.name} | world_size={world_size} | local_world_size={local_world_size} "
        f"| p2p_domain_size={budget.p2p_domain_size}\n"
        f"==================================================================================",
    )

    unified_comm: Optional[PaceComm] = None
    try:
        run_test_1_capability_subsets_and_gating(budget, group, rank, world_size, local_world_size)
        unified_comm = run_test_2_unified_memory_accounting(budget, group, rank, world_size, local_world_size)
        run_test_3_interleaved_stress(
            unified_comm, budget, group, rank, world_size, local_world_size, num_rounds=args.rounds
        )
        run_test_4_barrier_and_latency(unified_comm, budget, group, rank, world_size, local_world_size)
        if not args.skip_bench:
            run_test_5_throughput_benchmark(
                unified_comm, budget, group, rank, world_size, local_world_size,
                warmup=args.warmup, iters=args.iters,
            )
    finally:
        if unified_comm is not None:
            unified_comm.destroy()
            unified_comm = None
        torch.cuda.synchronize()
        dist.barrier(group=group)
        dist.destroy_process_group()

    _r0(rank, f"\nALL UNIFIED PACECOMM GPU TESTS PASSED ({budget.name}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
