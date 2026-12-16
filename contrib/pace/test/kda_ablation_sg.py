#!/usr/bin/env python3
"""KDA Track C (SG / All-to-All) A/B ablation & correctness harness for GB300.

Usage:
    torchrun --nnodes=... --nproc_per_node=... contrib/pace/test/kda_ablation_sg.py <topo>
    srun ... python3 contrib/pace/test/kda_ablation_sg.py <topo>

Where <topo> is one of: nvl16, nvl4, ib2x4, rdma2x4.
Tests Pure NCCL, PACE baseline (PACE_SG_TMA_OPT=0), and all A/B candidates at
16 / 64 / 256 MiB BF16 for both:
  1. Contiguous s0g1 (scatter_dim=0, gather_dim=1)
  2. Ulysses-CP strided_H s1g0 (qkv[:, :, 0, :], scatter_dim=1, gather_dim=0)
plus a strided-layout & multi-tensor correctness suite (assert torch.equal).
"""

import argparse
import inspect
import json
import os
import sys
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from pace.sg import SGComm

ALL_PACE_SG_ENV_KEYS = (
    "PACE_SG_HOST_CACHE",
    "PACE_SG_TMA_OPT",
    "PACE_SG_TMA_2W",
    "PACE_SG_TMA_STAGES",
    "PACE_SG_TMA_CHUNK_KB",
    "PACE_SG_TMA_PIPE_SIG",
    "PACE_SG_IN_1D",
    "PACE_SG_SEND_CHUNK_KB",
    "PACE_SG_GIN_OPT",
    "PACE_SG_GIN_SPLIT_CTX",
    "PACE_SG_GIN_SKIP_CREDIT",
    "PACE_SG_GIN_POST_WARP",
    "PACE_SG_DEFER_SELF",
    "PACE_SG_OOO_RECV",
    "PACE_SG_SELF_WARP",
    "PACE_SG_V8_SELF",
    "PACE_SG_V8_SELF_DELAY",
    "PACE_SG_IB_V8_SELF_DELAY",
    "PACE_SG_IB_V8_LOCAL",
    "PACE_SG_NO_EXIT_ACK",
    "PACE_SG_SIMPLE_P2P",
    "PACE_SG_SP2P_SLICE_KB",
    "PACE_SG_SP2P_OUT_MODE",
    "PACE_SG_THREAD_RECV",
    "PACE_SG_HYBRID_NVL",
    "PACE_SG_DIRECT_THREAD",
    "PACE_SG_DT_THREADS",
    "PACE_SG_DT_POST_WARP",
    "PACE_SG_DT_SLOT_KB",
    "PACE_SG_DT_RING",
    "PACE_SG_RDMA_THR_STAGE",
    "PACE_SG_RDMA_LEAD_KB",
    "PACE_SG_RDMA_PIPE_STAGE",
    "PACE_SG_RDMA_UNSPLIT",
    "PACE_SG_RDMA_PUT_KB",
    "PACE_SG_RDMA_SUBSLOT_KB",
    "PACE_SG_RDMA_ACK_COALESCE",
    "PACE_SG_RDMA_FAST_FLUSH",
    "PACE_SG_RDMA_PEER_SHARD",
    "PACE_SG_RDMA_SHARD_SLOT_KB",
    "PACE_SG_RDMA_ADAPTIVE_UNROLL",
    "PACE_SG_RDMA_LARGE_UNROLL",
    "PACE_SG_L2_HOT",
    "PACE_SG_L2_STAGE_KEEP",
    "PACE_SG_XOR_ORDER",
    "PACE_SG_INTERLEAVE_PEERS",
    "PACE_SG_PEER_ORDER",
    "PACE_SG_SIGNAL_BATCH",
    "PACE_SG_MNNVL_SMS",
    "PACE_SG_MNNVL_UNROLL",
    "PACE_SG_MNNVL_RING",
    "PACE_SG_MNNVL_ADAPTIVE_UNROLL",
    "PACE_SG_MNNVL_WORK_UNROLL",
    "PACE_SG_IB_RING",
    "PACE_SG_IB_UNROLL",
    "PACE_SG_IB_LARGE_UNROLL",
    "PACE_SG_RDMA_SMS",
    "PACE_SG_RDMA_UNROLL",
    "PACE_SG_RDMA_RING",
)


def _rank0(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def _init_dist() -> Tuple[int, int, int, int, dist.ProcessGroup]:
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    world_size = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
    local_world_size = int(
        os.environ.get(
            "LOCAL_WORLD_SIZE",
            os.environ.get("SLURM_NTASKS_PER_NODE", str(torch.cuda.device_count())),
        )
    )

    torch.cuda.set_device(local_rank)
    init_kwargs = {
        "backend": "nccl",
        "rank": rank,
        "world_size": world_size,
    }
    if "MASTER_ADDR" in os.environ and "MASTER_PORT" in os.environ:
        init_kwargs["init_method"] = f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}"
    if "device_id" in inspect.signature(dist.init_process_group).parameters:
        init_kwargs["device_id"] = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(**init_kwargs)
    group = dist.new_group(list(range(world_size)))
    return rank, world_size, local_rank, local_world_size, group


@contextmanager
def _env_override(overrides: Dict[str, Optional[str]]):
    saved = {k: os.environ.get(k) for k in ALL_PACE_SG_ENV_KEYS}
    try:
        for k in ALL_PACE_SG_ENV_KEYS:
            os.environ.pop(k, None)
        for k, v in overrides.items():
            if v is not None:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _nccl_ref_s0g1(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    world_size = dist.get_world_size(group)
    s, h, d = x.shape
    x_in = x.contiguous().view(world_size, s // world_size, h, d)
    out = torch.empty_like(x_in)
    dist.all_to_all_single(out, x_in, group=group)
    return out.permute(1, 0, 2, 3).contiguous().view(s // world_size, h * world_size, d)


def _nccl_ref_s1g0(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    world_size = dist.get_world_size(group)
    s, h, d = x.shape
    x_in = x.contiguous().view(s, world_size, h // world_size, d).transpose(0, 1).contiguous()
    out = torch.empty_like(x_in)
    dist.all_to_all_single(out, x_in, group=group)
    return out.reshape(s * world_size, h // world_size, d).contiguous()


def _bench_ms(fn, group: dist.ProcessGroup, warmups: int, iters: int) -> float:
    torch.cuda.synchronize()
    dist.barrier(group=group)
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    dist.barrier(group=group)

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    for _ in range(iters):
        fn()
    end_ev.record()
    torch.cuda.synchronize()

    ms = start_ev.elapsed_time(end_ev) / float(iters)
    t = torch.tensor([ms], dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return float(t.item())


def _algbw_gbps(nbytes: int, ms: float) -> float:
    return float(nbytes) / (ms * 1e6)


def _make_tensors(
    mb: int, world_size: int, rank: int, dtype: torch.dtype = torch.bfloat16
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Build contiguous s0g1 (S, H, D) and Ulysses-CP strided_H s1g0 (S, H, D) tensors."""
    esize = torch.tensor([], dtype=dtype).element_size()
    target_bytes = mb << 20
    D = 128

    # s0g1: scatter_dim=0 (S divisible by world_size), gather_dim=1
    H_s0g1 = 16
    S_chunk = max(1, (target_bytes // esize) // (world_size * H_s0g1 * D))
    S_s0g1 = S_chunk * world_size
    gen = torch.Generator(device="cuda").manual_seed(1000 + mb * 31 + rank)
    x_s0g1 = torch.randn((S_s0g1, H_s0g1, D), dtype=dtype, device="cuda", generator=gen)
    bytes_s0g1 = x_s0g1.numel() * esize

    # Ulysses-CP strided_H s1g0: qkv = (S, H, 3, D), view q = qkv[:, :, 0, :]
    # H divisible by world_size; H = max(16, world_size)
    H_s1g0 = max(16, world_size)
    if H_s1g0 % world_size != 0:
        H_s1g0 = ((H_s1g0 + world_size - 1) // world_size) * world_size
    S_s1g0 = max(1, (target_bytes // esize) // (H_s1g0 * D))
    qkv = torch.randn((S_s1g0, H_s1g0, 3, D), dtype=dtype, device="cuda", generator=gen)
    x_s1g0 = qkv[:, :, 0, :]
    assert not x_s1g0.is_contiguous()
    assert x_s1g0.stride() == (H_s1g0 * 3 * D, 3 * D, 1)
    bytes_s1g0 = x_s1g0.numel() * esize

    return x_s0g1, x_s1g0, bytes_s0g1, bytes_s1g0


def _verify_strided_and_multitensor(
    comm: SGComm, group: dist.ProcessGroup, rank: int, world_size: int
) -> None:
    """Verify arbitrary 3-D strided views (strided_S, strided_H, strided_S+H, transposed) and list inputs."""
    dtype = torch.bfloat16
    H = max(16, world_size)
    if H % world_size != 0:
        H = ((H + world_size - 1) // world_size) * world_size
    S = world_size * 12
    D = 128
    gen = torch.Generator(device="cuda").manual_seed(4242 + rank)

    # 1. strided_S: (S, 3, H, D)[:, 0, :, :]
    x_ss = torch.randn((S, 3, H, D), dtype=dtype, device="cuda", generator=gen)[:, 0, :, :]
    # 2. strided_H: (S, H, 3, D)[:, :, 1, :]
    x_sh = torch.randn((S, H, 3, D), dtype=dtype, device="cuda", generator=gen)[:, :, 1, :]
    # 3. strided_S+H: (S, 2, H, 2, D)[:, 1, :, 0, :]
    x_ssh = torch.randn((S, 2, H, 2, D), dtype=dtype, device="cuda", generator=gen)[:, 1, :, 0, :]
    # 4. transposed: (H, S, D).transpose(0, 1)
    x_tr = torch.randn((H, S, D), dtype=dtype, device="cuda", generator=gen).transpose(0, 1)

    for name, x in (("strided_S", x_ss), ("strided_H", x_sh), ("strided_S+H", x_ssh), ("transposed", x_tr)):
        for sdim, gdim, ref_fn in ((0, 1, _nccl_ref_s0g1), (1, 0, _nccl_ref_s1g0)):
            ref = ref_fn(x, group)
            out = torch.empty_like(ref)
            comm.scatter_gather([x], sdim, gdim, out=[out])
            torch.cuda.synchronize()
            assert torch.equal(out, ref), f"[rank {rank}] strided mismatch on {name} s{sdim}g{gdim}"

    # 5. Multi-tensor mixed-layout list input
    ref_list = [_nccl_ref_s0g1(t, group) for t in (x_ss, x_sh, x_tr)]
    out_list = [torch.empty_like(r) for r in ref_list]
    comm.scatter_gather([x_ss, x_sh, x_tr], 0, 1, out=out_list)
    torch.cuda.synchronize()
    for idx, (o, r) in enumerate(zip(out_list, ref_list)):
        assert torch.equal(o, r), f"[rank {rank}] multi-tensor list mismatch at idx={idx}"

    # 6. Non-32B-aligned row widths & +16B offset base pointers (tests v8 -> uint4 fallback within 16B SG contract)
    # 6a. D=24 BF16 (48 B/row: 16B-aligned, NOT 32B-aligned)
    x_d48 = torch.randn((S, H, 24), dtype=dtype, device="cuda", generator=gen)
    # 6b. D=128 BF16 (256 B/row) contiguous tensor with +16B base pointer offset (16B-aligned, NOT 32B-aligned ptr)
    x_ptr16 = torch.randn((S * H * D + 8,), dtype=dtype, device="cuda", generator=gen)[8:].view(S, H, D)
    for name, x in (("non32b_48B", x_d48), ("ptr16_256B", x_ptr16)):
        for sdim, gdim, ref_fn in ((0, 1, _nccl_ref_s0g1), (1, 0, _nccl_ref_s1g0)):
            ref = ref_fn(x, group)
            out = torch.empty_like(ref)
            comm.scatter_gather([x], sdim, gdim, out=[out])
            torch.cuda.synchronize()
            assert torch.equal(out, ref), f"[rank {rank}] alignment mismatch on {name} s{sdim}g{gdim}"

    # 7. Repeated mixed-size ring-wraparound check (> R calls across s0g1 & s1g0)
    for rep in range(10):
        x_rep = x_sh if (rep % 2 == 0) else x_ss
        sdim, gdim, ref_fn = (1, 0, _nccl_ref_s1g0) if (rep % 2 == 0) else (0, 1, _nccl_ref_s0g1)
        ref = ref_fn(x_rep, group)
        out = torch.empty_like(ref)
        comm.scatter_gather([x_rep], sdim, gdim, out=[out])
        torch.cuda.synchronize()
        assert torch.equal(out, ref), f"[rank {rank}] ring-wraparound mismatch at rep={rep}"


def _verify_mode_switch_and_destroy_stress(
    group: dist.ProcessGroup,
    local_world_size: int,
    world_size: int,
    num_sms: int,
    p2p: int,
    bench_data: Dict[int, dict],
    sizes: List[int],
    rank: int,
    name: str,
) -> None:
    """Stress-test PACE_SG_NO_EXIT_ACK=1 across TMA<->DirectThread mode switch and immediate destroy()."""
    cfg_nlr = 1 if p2p == 1 else local_world_size
    cfg = SGComm.get_recommended_config(cfg_nlr, world_size, num_sms=num_sms)
    cfg.kernel_backend = "tma"
    if p2p > 0:
        cfg.p2p_domain_size = p2p
    stress_comm = SGComm(group, local_world_size, config=cfg)
    avail = [mb for mb in (256, 64, 16, 256, 16, 64, 256) if mb in bench_data]
    if not avail:
        avail = list(sizes)
    saved_dt = os.environ.get("PACE_SG_DIRECT_THREAD")
    saved_sp2p = os.environ.get("PACE_SG_SIMPLE_P2P")
    try:
        # 1. Back-to-back mixed-size auto calls (exercises SimpleP2P <-> TMA3D on nvl16) with NO intermediate sync
        os.environ["PACE_SG_DIRECT_THREAD"] = "0"
        outputs = []
        for mb in avail:
            d = bench_data[mb]
            o0 = torch.empty_like(d["ref_s0g1"])
            stress_comm.scatter_gather([d["x_s0g1"]], 0, 1, out=[o0])
            o1 = torch.empty_like(d["ref_s1g0"])
            stress_comm.scatter_gather([d["x_s1g0"]], 1, 0, out=[o1])
            outputs.append((mb, o0, d["ref_s0g1"], o1, d["ref_s1g0"]))

        # 2. Live kernel-mode switch TMA/SimpleP2P -> Direct-Thread -> TMA without host sync
        os.environ["PACE_SG_DIRECT_THREAD"] = "1"
        d0 = bench_data[avail[0]]
        o_dt0 = torch.empty_like(d0["ref_s0g1"])
        stress_comm.scatter_gather([d0["x_s0g1"]], 0, 1, out=[o_dt0])
        o_dt1 = torch.empty_like(d0["ref_s1g0"])
        stress_comm.scatter_gather([d0["x_s1g0"]], 1, 0, out=[o_dt1])

        os.environ["PACE_SG_DIRECT_THREAD"] = "0"
        os.environ["PACE_SG_SIMPLE_P2P"] = "0"
        o_back = torch.empty_like(d0["ref_s0g1"])
        stress_comm.scatter_gather([d0["x_s0g1"]], 0, 1, out=[o_back])

        # 3. Immediately destroy() while final no_exit_ack call may still have in-flight acks
        stress_comm.destroy()
        torch.cuda.synchronize()
        dist.barrier(group=group)

        for step, (mb, o0, r0, o1, r1) in enumerate(outputs):
            assert torch.equal(o0, r0), f"[rank {rank}] {name} destroy-stress step={step} ({mb}MiB) s0g1 mismatch"
            assert torch.equal(o1, r1), f"[rank {rank}] {name} destroy-stress step={step} ({mb}MiB) s1g0 mismatch"
        assert torch.equal(o_dt0, d0["ref_s0g1"]), f"[rank {rank}] {name} mode-switch DT s0g1 mismatch"
        assert torch.equal(o_dt1, d0["ref_s1g0"]), f"[rank {rank}] {name} mode-switch DT s1g0 mismatch"
        assert torch.equal(o_back, d0["ref_s0g1"]), f"[rank {rank}] {name} mode-switch back-to-TMA mismatch"
    finally:
        if saved_dt is None:
            os.environ.pop("PACE_SG_DIRECT_THREAD", None)
        else:
            os.environ["PACE_SG_DIRECT_THREAD"] = saved_dt
        if saved_sp2p is None:
            os.environ.pop("PACE_SG_SIMPLE_P2P", None)
        else:
            os.environ["PACE_SG_SIMPLE_P2P"] = saved_sp2p
        if stress_comm.runtime is not None:
            stress_comm.destroy()
            torch.cuda.synchronize()
            dist.barrier(group=group)


def _verify_mixed_size_sequence(
    comm: SGComm, bench_data: Dict[int, dict], sizes: List[int], rank: int, name: str
) -> None:
    """Verify consecutive mixed-size calls on the SAME SGComm (catches GIN ctx polarity & gstart bugs)."""
    avail = [mb for mb in (256, 64, 16, 256, 16, 64, 256, 16) if mb in bench_data]
    if len(avail) < 2:
        avail = list(sizes) + list(reversed(sizes))
    for step, mb in enumerate(avail):
        d = bench_data[mb]
        out_s0g1 = torch.empty_like(d["ref_s0g1"])
        comm.scatter_gather([d["x_s0g1"]], 0, 1, out=[out_s0g1])
        torch.cuda.synchronize()
        assert torch.equal(out_s0g1, d["ref_s0g1"]), (
            f"[rank {rank}] {name} mixed-size step={step} ({mb}MiB) s0g1 mismatch!"
        )
        out_s1g0 = torch.empty_like(d["ref_s1g0"])
        comm.scatter_gather([d["x_s1g0"]], 1, 0, out=[out_s1g0])
        torch.cuda.synchronize()
        assert torch.equal(out_s1g0, d["ref_s1g0"]), (
            f"[rank {rank}] {name} mixed-size step={step} ({mb}MiB) s1g0 mismatch!"
        )


def _build_candidates(topo: str, local_world_size: int, world_size: int) -> List[dict]:
    """Return list of Wave 14 candidate specs: {name, num_sms, p2p, env, auto_default?}."""
    if topo == "nvl16":
        nvl16_base = {
            "PACE_SG_TMA_OPT": "1",
            "PACE_SG_SIMPLE_P2P": "0",
            "PACE_SG_DIRECT_THREAD": "0",
            "PACE_SG_V8_SELF": "1",
            "PACE_SG_NO_EXIT_ACK": "1",
            "PACE_SG_OOO_RECV": "1",
            "PACE_SG_TMA_PIPE_SIG": "1",
            "PACE_SG_L2_HOT": "1",
        }
        return [
            {"name": "baseline_32sm", "num_sms": 32, "p2p": 0, "env": {"PACE_SG_TMA_OPT": "0"}},
            {
                "name": "w13_ref_in3d",
                "num_sms": 32,
                "p2p": 0,
                "env": {
                    **nvl16_base,
                    "PACE_SG_IN_1D": "0",
                    "PACE_SG_MNNVL_UNROLL": "32",
                    "PACE_SG_SIGNAL_BATCH": "4",
                },
            },
            {"name": "w14_auto", "num_sms": 32, "p2p": 0, "env": {"PACE_SG_TMA_OPT": "1"}, "auto_default": True},
            {
                "name": "w14_u32_sb4_sc16",
                "num_sms": 32,
                "p2p": 0,
                "env": {
                    **nvl16_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "16",
                    "PACE_SG_MNNVL_UNROLL": "32",
                    "PACE_SG_SIGNAL_BATCH": "4",
                },
            },
            {
                "name": "w14_u32_sb4_sc32",
                "num_sms": 32,
                "p2p": 0,
                "env": {
                    **nvl16_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_MNNVL_UNROLL": "32",
                    "PACE_SG_SIGNAL_BATCH": "4",
                },
            },
            {
                "name": "w14_u32_sb4_sc64",
                "num_sms": 32,
                "p2p": 0,
                "env": {
                    **nvl16_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_MNNVL_UNROLL": "32",
                    "PACE_SG_SIGNAL_BATCH": "4",
                },
            },
            {
                "name": "w14_u32_sb2_sc32",
                "num_sms": 32,
                "p2p": 0,
                "env": {
                    **nvl16_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_MNNVL_UNROLL": "32",
                    "PACE_SG_SIGNAL_BATCH": "2",
                },
            },
            {
                "name": "w14_u32_sb3_sc32",
                "num_sms": 32,
                "p2p": 0,
                "env": {
                    **nvl16_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_MNNVL_UNROLL": "32",
                    "PACE_SG_SIGNAL_BATCH": "3",
                },
            },
            {
                "name": "w15_u8_r2_sb4_sc32",
                "num_sms": 32,
                "p2p": 0,
                "env": {
                    **nvl16_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_MNNVL_UNROLL": "8",
                    "PACE_SG_MNNVL_RING": "2",
                    "PACE_SG_SIGNAL_BATCH": "4",
                },
            },
            {
                "name": "w15_u16_r2_sb4_sc32",
                "num_sms": 32,
                "p2p": 0,
                "env": {
                    **nvl16_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_MNNVL_UNROLL": "16",
                    "PACE_SG_MNNVL_RING": "2",
                    "PACE_SG_SIGNAL_BATCH": "4",
                },
            },
            {
                "name": "w15_u32_r2_sb4_sc32",
                "num_sms": 32,
                "p2p": 0,
                "env": {
                    **nvl16_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_MNNVL_UNROLL": "32",
                    "PACE_SG_MNNVL_RING": "2",
                    "PACE_SG_SIGNAL_BATCH": "4",
                },
            },
        ]
    if topo == "nvl4":
        return [
            {"name": "baseline_32sm", "num_sms": 32, "p2p": 0, "env": {"PACE_SG_TMA_OPT": "0"}},
            {
                "name": "w13_ref",
                "num_sms": 32,
                "p2p": 0,
                "env": {
                    "PACE_SG_TMA_OPT": "1",
                    "PACE_SG_SIMPLE_P2P": "0",
                    "PACE_SG_V8_SELF": "0",
                    "PACE_SG_NO_EXIT_ACK": "1",
                    "PACE_SG_IN_1D": "0",
                },
            },
            {"name": "w14_auto", "num_sms": 32, "p2p": 0, "env": {"PACE_SG_TMA_OPT": "1"}, "auto_default": True},
            {
                "name": "w14_in1d_sc32",
                "num_sms": 32,
                "p2p": 0,
                "env": {
                    "PACE_SG_TMA_OPT": "1",
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                },
            },
            {
                "name": "w14_in1d_sc64",
                "num_sms": 32,
                "p2p": 0,
                "env": {
                    "PACE_SG_TMA_OPT": "1",
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                },
            },
        ]
    if topo == "ib2x4":
        ib_base = {
            "PACE_SG_TMA_OPT": "1",
            "PACE_SG_DIRECT_THREAD": "0",
            "PACE_SG_TMA_2W": "0",
            "PACE_SG_GIN_POST_WARP": "1",
            "PACE_SG_GIN_SPLIT_CTX": "1",
            "PACE_SG_GIN_SKIP_CREDIT": "0",
            "PACE_SG_V8_SELF": "1",
            "PACE_SG_IB_V8_LOCAL": "0",
            "PACE_SG_NO_EXIT_ACK": "1",
            "PACE_SG_L2_HOT": "1",
            "PACE_SG_HOST_CACHE": "1",
        }
        return [
            {"name": "baseline_16sm", "num_sms": 16, "p2p": 0, "env": {"PACE_SG_TMA_OPT": "0"}},
            {
                "name": "w13_ref_in3d",
                "num_sms": 16,
                "p2p": 0,
                "env": {
                    **ib_base,
                    "PACE_SG_IN_1D": "0",
                    "PACE_SG_IB_UNROLL": "8",
                    "PACE_SG_IB_RING": "4",
                },
            },
            {"name": "w14_auto", "num_sms": 16, "p2p": 0, "env": {"PACE_SG_TMA_OPT": "1"}, "auto_default": True},
            {
                "name": "w14_u8_r4_sc16",
                "num_sms": 16,
                "p2p": 0,
                "env": {
                    **ib_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "16",
                    "PACE_SG_IB_UNROLL": "8",
                    "PACE_SG_IB_RING": "4",
                },
            },
            {
                "name": "w14_u8_r4_sc32",
                "num_sms": 16,
                "p2p": 0,
                "env": {
                    **ib_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_IB_UNROLL": "8",
                    "PACE_SG_IB_RING": "4",
                },
            },
            {
                "name": "w14_u8_r4_sc64",
                "num_sms": 16,
                "p2p": 0,
                "env": {
                    **ib_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_IB_UNROLL": "8",
                    "PACE_SG_IB_RING": "4",
                },
            },
            {
                "name": "w14_u8_r3_sc32",
                "num_sms": 16,
                "p2p": 0,
                "env": {
                    **ib_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_IB_UNROLL": "8",
                    "PACE_SG_IB_RING": "3",
                },
            },
            {
                "name": "w14_u8_r6_sc32",
                "num_sms": 16,
                "p2p": 0,
                "env": {
                    **ib_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_IB_UNROLL": "8",
                    "PACE_SG_IB_RING": "6",
                },
            },
            {
                "name": "w14_u6_r4_sc32",
                "num_sms": 16,
                "p2p": 0,
                "env": {
                    **ib_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_IB_UNROLL": "6",
                    "PACE_SG_IB_RING": "4",
                },
            },
            {
                "name": "w14_u10_r4_sc32",
                "num_sms": 16,
                "p2p": 0,
                "env": {
                    **ib_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_IB_UNROLL": "10",
                    "PACE_SG_IB_RING": "4",
                },
            },
            {
                "name": "w14_u8_r4_sc32_v8delay1",
                "num_sms": 16,
                "p2p": 0,
                "env": {
                    **ib_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_IB_UNROLL": "8",
                    "PACE_SG_IB_RING": "4",
                    "PACE_SG_IB_V8_SELF_DELAY": "1",
                },
            },
            {
                "name": "w14_u8_r4_sc32_v8off",
                "num_sms": 16,
                "p2p": 0,
                "env": {
                    **ib_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_IB_UNROLL": "8",
                    "PACE_SG_IB_RING": "4",
                    "PACE_SG_V8_SELF": "0",
                },
            },
        ]
    if topo == "rdma2x4":
        rdma_base = {
            "PACE_SG_TMA_OPT": "1",
            "PACE_SG_DIRECT_THREAD": "0",
            "PACE_SG_TMA_2W": "0",
            "PACE_SG_GIN_POST_WARP": "1",
            "PACE_SG_GIN_SPLIT_CTX": "1",
            "PACE_SG_GIN_SKIP_CREDIT": "0",
            "PACE_SG_RDMA_LEAD_KB": "0",
            "PACE_SG_RDMA_SUBSLOT_KB": "64",
            "PACE_SG_NO_EXIT_ACK": "1",
            "PACE_SG_INTERLEAVE_PEERS": "1",
            "PACE_SG_HOST_CACHE": "1",
            "PACE_SG_V8_SELF": "0",
        }
        return [
            {"name": "baseline_16sm", "num_sms": 16, "p2p": 1, "env": {"PACE_SG_TMA_OPT": "0"}},
            {
                "name": "w13_ref_in3d",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "0",
                    "PACE_SG_RDMA_RING": "8",
                },
            },
            {"name": "w14_auto", "num_sms": 16, "p2p": 1, "env": {"PACE_SG_TMA_OPT": "1"}, "auto_default": True},
            {
                "name": "w15_u4_r4_sc64_ps0",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_RDMA_UNROLL": "4",
                    "PACE_SG_RDMA_RING": "4",
                    "PACE_SG_RDMA_PIPE_STAGE": "0",
                },
            },
            {
                "name": "w15_u4_r6_sc64_ps0",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_RDMA_UNROLL": "4",
                    "PACE_SG_RDMA_RING": "6",
                    "PACE_SG_RDMA_PIPE_STAGE": "0",
                },
            },
            {
                "name": "w15_u6_r4_sc64_ps0",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_RDMA_UNROLL": "6",
                    "PACE_SG_RDMA_SUBSLOT_KB": "96",
                    "PACE_SG_RDMA_RING": "4",
                    "PACE_SG_RDMA_PIPE_STAGE": "0",
                },
            },
            {
                "name": "w16_u6_r4_ac2",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_RDMA_UNROLL": "6",
                    "PACE_SG_RDMA_SUBSLOT_KB": "96",
                    "PACE_SG_RDMA_RING": "4",
                    "PACE_SG_RDMA_PIPE_STAGE": "0",
                    "PACE_SG_RDMA_ACK_COALESCE": "2",
                },
            },
            {
                "name": "w16_u6_r4_thr_recv",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_RDMA_UNROLL": "6",
                    "PACE_SG_RDMA_SUBSLOT_KB": "96",
                    "PACE_SG_RDMA_RING": "4",
                    "PACE_SG_RDMA_PIPE_STAGE": "0",
                    "PACE_SG_THREAD_RECV": "1",
                },
            },
            {
                "name": "w16_u6_r4_v8self",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_RDMA_UNROLL": "6",
                    "PACE_SG_RDMA_SUBSLOT_KB": "96",
                    "PACE_SG_RDMA_RING": "4",
                    "PACE_SG_RDMA_PIPE_STAGE": "0",
                    "PACE_SG_V8_SELF": "1",
                },
            },
            {
                "name": "w16_u6_r4_ds2",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_RDMA_UNROLL": "6",
                    "PACE_SG_RDMA_SUBSLOT_KB": "96",
                    "PACE_SG_RDMA_RING": "4",
                    "PACE_SG_RDMA_PIPE_STAGE": "0",
                    "PACE_SG_DEFER_SELF": "2",
                },
            },
            {
                "name": "w16_u6_r4_ac2_tr",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_RDMA_UNROLL": "6",
                    "PACE_SG_RDMA_SUBSLOT_KB": "96",
                    "PACE_SG_RDMA_RING": "4",
                    "PACE_SG_RDMA_PIPE_STAGE": "0",
                    "PACE_SG_RDMA_ACK_COALESCE": "2",
                    "PACE_SG_THREAD_RECV": "1",
                },
            },
            {
                "name": "w15_u8_r4_sc64_ps0",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_RDMA_UNROLL": "8",
                    "PACE_SG_RDMA_SUBSLOT_KB": "128",
                    "PACE_SG_RDMA_RING": "4",
                    "PACE_SG_RDMA_PIPE_STAGE": "0",
                },
            },
            {
                "name": "w15_u4_r4_sc32_ps0",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "32",
                    "PACE_SG_RDMA_UNROLL": "4",
                    "PACE_SG_RDMA_RING": "4",
                    "PACE_SG_RDMA_PIPE_STAGE": "0",
                },
            },
            {
                "name": "w14_sc64_r4_ps0",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_RDMA_RING": "4",
                    "PACE_SG_RDMA_PIPE_STAGE": "0",
                },
            },
            {
                "name": "w14_sc64_r4_v8delay1",
                "num_sms": 16,
                "p2p": 1,
                "env": {
                    **rdma_base,
                    "PACE_SG_IN_1D": "1",
                    "PACE_SG_SEND_CHUNK_KB": "64",
                    "PACE_SG_RDMA_RING": "4",
                    "PACE_SG_V8_SELF": "1",
                    "PACE_SG_V8_SELF_DELAY": "1",
                },
            },
        ]
    raise ValueError(f"Unsupported topo: {topo!r} (expected one of nvl16, nvl4, ib2x4, rdma2x4)")


def main() -> None:
    parser = argparse.ArgumentParser(description="KDA Track C SG ablation benchmark")
    parser.add_argument("topo", choices=["nvl16", "nvl4", "ib2x4", "rdma2x4"])
    parser.add_argument("--sizes", type=int, nargs="+", default=[16, 64, 256], help="Sizes in MiB")
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--json", type=str, default="", help="Optional path to dump JSON results on rank 0")
    args = parser.parse_args()

    rank, world_size, local_rank, local_world_size, group = _init_dist()
    _rank0(
        rank,
        f"=== KDA Track C SG Ablation | topo={args.topo} | world={world_size} "
        f"| local={local_world_size} | sizes={args.sizes} MiB BF16 ===",
    )

    # Pre-build tensors and Pure NCCL baselines for every size
    bench_data = {}
    for mb in args.sizes:
        x_s0g1, x_s1g0, bytes_s0g1, bytes_s1g0 = _make_tensors(mb, world_size, rank)
        ref_s0g1 = _nccl_ref_s0g1(x_s0g1, group)
        ref_s1g0 = _nccl_ref_s1g0(x_s1g0, group)
        torch.cuda.synchronize()

        # Pure NCCL wire benchmark (contiguous all_to_all_single)
        s0, h0, d0 = x_s0g1.shape
        nccl_in_s0g1 = x_s0g1.view(world_size, s0 // world_size, h0, d0)
        nccl_out_s0g1 = torch.empty_like(nccl_in_s0g1)
        nccl_s0g1_ms = _bench_ms(
            lambda: dist.all_to_all_single(nccl_out_s0g1, nccl_in_s0g1, group=group),
            group,
            args.warmups,
            args.iters,
        )
        nccl_s0g1_gbps = _algbw_gbps(bytes_s0g1, nccl_s0g1_ms)

        # Pure NCCL end-to-end Ulysses-CP strided_H s1g0 (pack + all_to_all_single + reshape)
        nccl_s1g0_e2e_ms = _bench_ms(
            lambda: _nccl_ref_s1g0(x_s1g0, group),
            group,
            args.warmups,
            args.iters,
        )
        nccl_s1g0_e2e_gbps = _algbw_gbps(bytes_s1g0, nccl_s1g0_e2e_ms)

        # Pure NCCL wire-only for s1g0 size
        s1, h1, d1 = x_s1g0.shape
        nccl_in_s1g0 = x_s1g0.contiguous().view(s1, world_size, h1 // world_size, d1).transpose(0, 1).contiguous()
        nccl_out_s1g0 = torch.empty_like(nccl_in_s1g0)
        nccl_s1g0_wire_ms = _bench_ms(
            lambda: dist.all_to_all_single(nccl_out_s1g0, nccl_in_s1g0, group=group),
            group,
            args.warmups,
            args.iters,
        )
        nccl_s1g0_wire_gbps = _algbw_gbps(bytes_s1g0, nccl_s1g0_wire_ms)

        bench_data[mb] = {
            "x_s0g1": x_s0g1,
            "x_s1g0": x_s1g0,
            "ref_s0g1": ref_s0g1,
            "ref_s1g0": ref_s1g0,
            "bytes_s0g1": bytes_s0g1,
            "bytes_s1g0": bytes_s1g0,
            "nccl_s0g1_gbps": nccl_s0g1_gbps,
            "nccl_s1g0_wire_gbps": nccl_s1g0_wire_gbps,
            "nccl_s1g0_e2e_gbps": nccl_s1g0_e2e_gbps,
        }
        _rank0(
            rank,
            f"  [NCCL {mb:3d} MiB] s0g1_wire={nccl_s0g1_gbps:6.1f} GB/s | "
            f"s1g0_wire={nccl_s1g0_wire_gbps:6.1f} GB/s | "
            f"s1g0_ulysses_e2e={nccl_s1g0_e2e_gbps:6.1f} GB/s",
        )

    candidates = _build_candidates(args.topo, local_world_size, world_size)
    results = {
        "topo": args.topo,
        "world_size": world_size,
        "local_world_size": local_world_size,
        "nccl": {
            f"{mb}MiB": {
                "s0g1_wire_gbps": round(bench_data[mb]["nccl_s0g1_gbps"], 2),
                "s1g0_wire_gbps": round(bench_data[mb]["nccl_s1g0_wire_gbps"], 2),
                "s1g0_e2e_gbps": round(bench_data[mb]["nccl_s1g0_e2e_gbps"], 2),
            }
            for mb in args.sizes
        },
        "candidates": {},
    }

    for spec in candidates:
        name = spec["name"]
        num_sms = spec["num_sms"]
        p2p = spec["p2p"]
        env = spec["env"]

        _rank0(rank, f"\n--- Candidate: {name} (num_sms={num_sms}, p2p={p2p}, env={env}) ---")
        cand_res = {}
        with _env_override(env):
            if spec.get("auto_default", False):
                cfg_nlr = 1 if p2p == 1 else local_world_size
                rec_cfg = SGComm.get_recommended_config(cfg_nlr, world_size)
                if args.topo in ("nvl16", "ib2x4", "rdma2x4", "nvl4"):
                    assert rec_cfg.num_sms == num_sms, (
                        f"SG default sms={rec_cfg.num_sms} != {num_sms} for topo={args.topo}"
                    )
                if p2p > 0:
                    rec_cfg.p2p_domain_size = p2p
                    comm = SGComm(group, local_world_size, config=rec_cfg)
                else:
                    comm = SGComm(group, local_world_size)
                assert comm.config.num_sms == num_sms, (
                    f"SG connected default sms={comm.config.num_sms} != {num_sms} for topo={args.topo}"
                )
            else:
                cfg_nlr = 1 if p2p == 1 else local_world_size
                cfg = SGComm.get_recommended_config(cfg_nlr, world_size, num_sms=num_sms)
                cfg.kernel_backend = "tma"
                if p2p > 0:
                    cfg.p2p_domain_size = p2p
                comm = SGComm(group, local_world_size, config=cfg)
            try:
                _verify_strided_and_multitensor(comm, group, rank, world_size)
                _verify_mixed_size_sequence(comm, bench_data, args.sizes, rank, name)
                for mb in args.sizes:
                    d = bench_data[mb]
                    # 1. Contiguous s0g1 (10x consecutive strict torch.equal stress check)
                    out_s0g1 = torch.empty_like(d["ref_s0g1"])
                    for rep in range(10):
                        out_s0g1.zero_()
                        comm.scatter_gather([d["x_s0g1"]], 0, 1, out=[out_s0g1])
                        torch.cuda.synchronize()
                        assert torch.equal(out_s0g1, d["ref_s0g1"]), (
                            f"[rank {rank}] {name} {mb}MiB s0g1 mismatch at rep={rep}!"
                        )
                    ms_s0g1 = _bench_ms(
                        lambda c=comm, x=d["x_s0g1"], o=out_s0g1: c.scatter_gather([x], 0, 1, out=[o]),
                        group,
                        args.warmups,
                        args.iters,
                    )
                    bw_s0g1 = _algbw_gbps(d["bytes_s0g1"], ms_s0g1)
                    pct_s0g1 = 100.0 * bw_s0g1 / d["nccl_s0g1_gbps"]

                    # 2. Ulysses-CP strided_H s1g0 (10x consecutive strict torch.equal stress check)
                    out_s1g0 = torch.empty_like(d["ref_s1g0"])
                    for rep in range(10):
                        out_s1g0.zero_()
                        comm.scatter_gather([d["x_s1g0"]], 1, 0, out=[out_s1g0])
                        torch.cuda.synchronize()
                        assert torch.equal(out_s1g0, d["ref_s1g0"]), (
                            f"[rank {rank}] {name} {mb}MiB strided_H s1g0 mismatch at rep={rep}!"
                        )
                    ms_s1g0 = _bench_ms(
                        lambda c=comm, x=d["x_s1g0"], o=out_s1g0: c.scatter_gather([x], 1, 0, out=[o]),
                        group,
                        args.warmups,
                        args.iters,
                    )
                    bw_s1g0 = _algbw_gbps(d["bytes_s1g0"], ms_s1g0)
                    pct_s1g0_wire = 100.0 * bw_s1g0 / d["nccl_s1g0_wire_gbps"]
                    pct_s1g0_e2e = 100.0 * bw_s1g0 / d["nccl_s1g0_e2e_gbps"]

                    cand_res[f"{mb}MiB"] = {
                        "s0g1_gbps": round(bw_s0g1, 2),
                        "s0g1_pct_nccl": round(pct_s0g1, 1),
                        "s1g0_stridedH_gbps": round(bw_s1g0, 2),
                        "s1g0_pct_nccl_wire": round(pct_s1g0_wire, 1),
                        "s1g0_pct_nccl_e2e": round(pct_s1g0_e2e, 1),
                    }
                    _rank0(
                        rank,
                        f"  [{mb:3d} MiB] s0g1={bw_s0g1:6.1f} GB/s ({pct_s0g1:5.1f}% NCCL) | "
                        f"stridedH_s1g0={bw_s1g0:6.1f} GB/s ({pct_s1g0_wire:5.1f}% wire, {pct_s1g0_e2e:5.1f}% e2e)",
                    )
            finally:
                comm.destroy()
                torch.cuda.synchronize()
                dist.barrier(group=group)

            if spec.get("auto_default", False):
                _verify_mode_switch_and_destroy_stress(
                    group, local_world_size, world_size, num_sms, p2p, bench_data, args.sizes, rank, name
                )

        results["candidates"][name] = cand_res

    # Compact summary table on rank 0
    if rank == 0:
        print("\n" + "=" * 96)
        print(f"SUMMARY ({args.topo}) — algbw GB/s (% of Pure NCCL wire)")
        print("=" * 96)
        hdr = f"{'Candidate':<26}"
        for mb in args.sizes:
            hdr += f" | {mb:3d}M s0g1          | {mb:3d}M strH s1g0    "
        print(hdr)
        print("-" * len(hdr))
        row_nccl = f"{'Pure NCCL (wire)':<26}"
        for mb in args.sizes:
            row_nccl += (
                f" | {bench_data[mb]['nccl_s0g1_gbps']:6.1f} (100.0%)   "
                f"| {bench_data[mb]['nccl_s1g0_wire_gbps']:6.1f} (100.0%)   "
            )
        print(row_nccl)
        for spec in candidates:
            name = spec["name"]
            line = f"{name:<26}"
            for mb in args.sizes:
                r = results["candidates"][name][f"{mb}MiB"]
                line += (
                    f" | {r['s0g1_gbps']:6.1f} ({r['s0g1_pct_nccl']:5.1f}%)   "
                    f"| {r['s1g0_stridedH_gbps']:6.1f} ({r['s1g0_pct_nccl_wire']:5.1f}%)   "
                )
            print(line)
        print("=" * 96, flush=True)

        if args.json:
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            print(f"Wrote JSON summary to {args.json}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
