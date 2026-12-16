#!/usr/bin/env python3
"""Track B (Reduce-Scatter) Wave 7 KDA A/B Ablation & Correctness Suite.

Usage:
    torchrun ... contrib/pace/test/kda_ablation_rs.py <topo>
    where <topo> is one of: nvl4, nvl16, ib2x4, rdma2x4
"""

import os
import sys
from contextlib import contextmanager
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist

from pace.rs import RSComm


VALID_TOPOS = ("nvl4", "nvl16", "ib2x4", "rdma2x4")
SIZES_MIB = (16, 64, 256)

MANAGED_ENV_VARS = (
    "PACE_KERNEL_BACKEND",
    "PACE_RS_MULTIMEM",
    "PACE_RS_HYPERNODE_DIRECT",
    "PACE_RS_DIRECT_NLR4",
    "PACE_RS_DIRECT_NVL16",
    "PACE_RS_TMA_OPT",
    "PACE_RS_MM_OPT",
    "PACE_RS_MM_PER_SM_MB",
    "PACE_RS_MM_TMA_PRODS",
    "PACE_RS_MM_CONS_THREADS",
    "PACE_RS_MM_MIN_POLL",
    "PACE_RS_MM_SUB_KB",
    "PACE_RS_MM_RING",
    "PACE_RS_MM_L2_HOT",
    "PACE_RS_MM_SMS",
    "PACE_RS_MM_PER_SHARD",
    "PACE_RS_MM_SHARD_GROUP",
    "PACE_RS_IB_MM_AUTO",
    "PACE_RS_IB_RING_THRESH_MB",
    "PACE_RS_NVL16_RING_THRESH_MB",
    "PACE_RS_NVL4_MM_THRESH_MB",
    "PACE_RS_NLR4_MM_AUTO",
    "PACE_RS_PEER_PULL",
    "PACE_RS_PEER_PULL_SUB_KB",
    "PACE_RS_NLR4_THREAD_RING",
    "PACE_RS_RING_THREAD",
    "PACE_RS_NLR4_BIDIR",
    "PACE_RS_NLR4_SUB_KB",
    "PACE_RS_RDMA_OPT",
    "PACE_RS_RDMA_DIRECT_MAX_MB",
    "PACE_RS_RDMA_SUB_KB",
    "PACE_RS_RDMA_LEAD_KB",
    "PACE_RS_RDMA_OOO",
    "PACE_RS_RDMA_DIRECT_OOO",
    "PACE_RS_RDMA_DIRECT_THR",
    "PACE_RS_RDMA_DIRECT_THREADS",
    "PACE_RS_RDMA_DIRECT_PIPE",
    "PACE_RS_RDMA_DIRECT_SUB_KB",
    "PACE_RS_RDMA_RING_THR",
    "PACE_RS_RDMA_RING_LEAD64",
    "PACE_RS_RDMA_COMP_WARPS",
    "PACE_RS_GIN_OPT",
    "PACE_RS_GIN_SPLIT_CTX",
    "PACE_RS_RING_SUB_KB",
    "PACE_RS_RING_WIN",
    "PACE_RS_RING_BIDIR",
    "PACE_RS_SIMPLE_RING",
    "PACE_RS_SIMPLE_RING_MIN_MB",
    "PACE_RS_SIMPLE_RING_SLICE_KB",
    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK",
    "PACE_RS_SIMPLE_RING_BIDIR",
    "PACE_RS_SIMPLE_RING_THREADS",
    "PACE_RS_RDMA_AGG",
)


@contextmanager
def pace_env(overrides: Dict[str, str]):
    saved = {k: os.environ.get(k) for k in MANAGED_ENV_VARS}
    try:
        for k in MANAGED_ENV_VARS:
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


def get_comm_key(topo: str, env_cfg: Dict[str, str]) -> Tuple[str, str, str, str]:
    mm_env = str(env_cfg.get("PACE_RS_MULTIMEM", "auto")).lower()
    nlr4_auto = str(env_cfg.get("PACE_RS_NLR4_MM_AUTO", "auto")).lower()
    mm_per_sm_mb = str(env_cfg.get("PACE_RS_MM_PER_SM_MB", "auto")).lower()
    split_ctx = str(env_cfg.get("PACE_RS_GIN_SPLIT_CTX", "auto")).lower()
    if topo != "nvl4":
        nlr4_auto = "auto"
    return (mm_env, nlr4_auto, mm_per_sm_mb, split_ctx)


def get_topo_config(topo: str) -> Tuple[int, List[Tuple[str, Dict[str, str]]]]:
    if topo == "nvl4":
        return 32, [
            (
                "W7_auto",
                {},
            ),
            (
                "W7_sring_64k_uni",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "64",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "1",
                    "PACE_RS_SIMPLE_RING_BIDIR": "0",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
            (
                "W7_sring_128k_uni",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "128",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "1",
                    "PACE_RS_SIMPLE_RING_BIDIR": "0",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
            (
                "W7_sring_256k_uni",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "256",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "1",
                    "PACE_RS_SIMPLE_RING_BIDIR": "0",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
            (
                "W7_sring_64k_bidir",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "64",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "1",
                    "PACE_RS_SIMPLE_RING_BIDIR": "1",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
            (
                "W7_sring_128k_bidir",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "128",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "1",
                    "PACE_RS_SIMPLE_RING_BIDIR": "1",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
            (
                "W7_sring_256k_bidir",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "256",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "1",
                    "PACE_RS_SIMPLE_RING_BIDIR": "1",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
            (
                "W7_sring_128k_spc2_uni",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "128",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                    "PACE_RS_SIMPLE_RING_BIDIR": "0",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
        ]
    if topo == "nvl16":
        return 32, [
            (
                "W7_auto",
                {},
            ),
            (
                "W7_nvls_128m_2p_minpoll",
                {
                    "PACE_RS_SIMPLE_RING": "0",
                    "PACE_RS_MM_PER_SM_MB": "4",
                    "PACE_RS_MULTIMEM": "1",
                    "PACE_RS_MM_OPT": "4",
                    "PACE_RS_MM_TMA_PRODS": "2",
                    "PACE_RS_MM_CONS_THREADS": "448",
                    "PACE_RS_MM_MIN_POLL": "1",
                },
            ),
            (
                "W7_sring_64k_uni",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "64",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "1",
                    "PACE_RS_SIMPLE_RING_BIDIR": "0",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
            (
                "W7_sring_128k_uni",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "128",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "1",
                    "PACE_RS_SIMPLE_RING_BIDIR": "0",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
            (
                "W7_sring_256k_uni",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "256",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "1",
                    "PACE_RS_SIMPLE_RING_BIDIR": "0",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
            (
                "W7_sring_64k_bidir",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "64",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "1",
                    "PACE_RS_SIMPLE_RING_BIDIR": "1",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
            (
                "W7_sring_128k_bidir",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "128",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "1",
                    "PACE_RS_SIMPLE_RING_BIDIR": "1",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
            (
                "W7_sring_128k_spc2_uni",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "128",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                    "PACE_RS_SIMPLE_RING_BIDIR": "0",
                    "PACE_RS_SIMPLE_RING_THREADS": "512",
                },
            ),
            (
                "W7_sring_64k_640t",
                {
                    "PACE_RS_SIMPLE_RING": "1",
                    "PACE_RS_SIMPLE_RING_SLICE_KB": "64",
                    "PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK": "1",
                    "PACE_RS_SIMPLE_RING_BIDIR": "0",
                    "PACE_RS_SIMPLE_RING_THREADS": "640",
                },
            ),
        ]
    if topo == "ib2x4":
        return 32, [
            (
                "Baseline (Ring-TMA W1 GPU GIN)",
                {"PACE_RS_MULTIMEM": "0", "PACE_RS_TMA_OPT": "0", "PACE_RS_GIN_OPT": "0"},
            ),
            (
                "W6_auto (split0 locked)",
                {},
            ),
            (
                "W6_ib_mm1_split0",
                {"PACE_RS_MM_OPT": "1", "PACE_RS_GIN_OPT": "2", "PACE_RS_GIN_SPLIT_CTX": "0"},
            ),
            (
                "W6_ib_mm1_split1",
                {"PACE_RS_MM_OPT": "1", "PACE_RS_GIN_OPT": "2", "PACE_RS_GIN_SPLIT_CTX": "1"},
            ),
            (
                "W6_ib_ring_only",
                {
                    "PACE_RS_MULTIMEM": "0",
                    "PACE_RS_TMA_OPT": "1",
                    "PACE_RS_GIN_OPT": "2",
                    "PACE_RS_GIN_SPLIT_CTX": "0",
                },
            ),
        ]
    if topo == "rdma2x4":
        return 16, [
            (
                "W5_ref",
                {
                    "PACE_RS_RDMA_DIRECT_MAX_MB": "32",
                    "PACE_RS_RDMA_DIRECT_THR": "1",
                    "PACE_RS_RDMA_DIRECT_THREADS": "512",
                    "PACE_RS_RDMA_DIRECT_PIPE": "0",
                    "PACE_RS_RDMA_DIRECT_SUB_KB": "0",
                    "PACE_RS_RDMA_DIRECT_OOO": "0",
                    "PACE_RS_RDMA_LEAD_KB": "0",
                    "PACE_RS_RDMA_OPT": "1",
                    "PACE_RS_GIN_OPT": "2",
                    "PACE_RS_GIN_SPLIT_CTX": "1",
                },
            ),
            (
                "W6_auto",
                {},
            ),
            (
                "W6_dir_pipe_local_overlap",
                {
                    "PACE_RS_RDMA_DIRECT_MAX_MB": "32",
                    "PACE_RS_RDMA_DIRECT_THR": "1",
                    "PACE_RS_RDMA_DIRECT_THREADS": "512",
                    "PACE_RS_RDMA_DIRECT_PIPE": "1",
                    "PACE_RS_RDMA_DIRECT_SUB_KB": "0",
                    "PACE_RS_RDMA_DIRECT_OOO": "0",
                    "PACE_RS_RDMA_LEAD_KB": "0",
                },
            ),
            (
                "W6_dir_sub64",
                {
                    "PACE_RS_RDMA_DIRECT_MAX_MB": "32",
                    "PACE_RS_RDMA_DIRECT_THR": "1",
                    "PACE_RS_RDMA_DIRECT_THREADS": "512",
                    "PACE_RS_RDMA_DIRECT_PIPE": "1",
                    "PACE_RS_RDMA_DIRECT_SUB_KB": "64",
                    "PACE_RS_RDMA_DIRECT_OOO": "0",
                    "PACE_RS_RDMA_LEAD_KB": "0",
                },
            ),
            (
                "W6_ring_lead64",
                {
                    "PACE_RS_RDMA_DIRECT_MAX_MB": "0",
                    "PACE_RS_RDMA_LEAD_KB": "64",
                    "PACE_RS_RDMA_SUB_KB": "512",
                },
            ),
            (
                "W6_ring_sub256",
                {
                    "PACE_RS_RDMA_DIRECT_MAX_MB": "0",
                    "PACE_RS_RDMA_LEAD_KB": "64",
                    "PACE_RS_RDMA_SUB_KB": "256",
                },
            ),
        ]
    raise ValueError(f"Unknown topology: {topo}")


def aligned_shard_elems(total_bytes: int, elem_bytes: int, world_size: int, align: int) -> int:
    shard_elems = (total_bytes // elem_bytes) // world_size
    unit = max(align, 16)
    return max(unit, (shard_elems // unit) * unit)


def bench_fn(fn, warmup: int = 10, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()

    ms = start.elapsed_time(end) / iters
    t_ms = torch.tensor([ms], dtype=torch.float64, device="cuda")
    dist.all_reduce(t_ms, op=dist.ReduceOp.MAX)
    return float(t_ms.item())


def verify_fsdp2_and_bf16(
    comm: RSComm,
    group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    label: str,
    check_all_dtypes: bool = False,
) -> None:
    torch.manual_seed(1234 + rank)
    align = comm.out_numel_alignment()

    # 1. Pure BF16 SUM at 16 MiB and 64 MiB (2 consecutive calls per size to verify signal/step reuse)
    for check_mib in (16, 64):
        shard_chk = aligned_shard_elems(check_mib * 1024 * 1024, 2, world_size, align)
        for rep in range(2):
            x_bf16 = torch.randn(world_size, shard_chk, dtype=torch.bfloat16, device="cuda") * (0.1 * (rep + 1))
            ref_bf16 = torch.empty(shard_chk, dtype=torch.bfloat16, device="cuda")
            dist.reduce_scatter_tensor(ref_bf16, x_bf16.view(-1), op=dist.ReduceOp.SUM, group=group)
            out_bf16 = torch.empty(shard_chk, dtype=torch.bfloat16, device="cuda")
            comm.reduce_scatter(
                x_bf16,
                red_op=dist.ReduceOp.SUM,
                out_dtype=torch.bfloat16,
                out=out_bf16,
            )
            torch.cuda.synchronize()
            bf16_atol = 1e-1 if world_size >= 8 else 2e-2
            assert torch.allclose(out_bf16, ref_bf16, rtol=2e-2, atol=bf16_atol), (
                f"[{label}] BF16 SUM ({check_mib} MiB rep={rep}) mismatch: "
                f"max_diff={(out_bf16 - ref_bf16).abs().max().item():.6f}"
            )

    shard_16m = aligned_shard_elems(16 * 1024 * 1024, 2, world_size, align)

    # 2. FSDP2 fused bf16->fp32 AVG + post-scale (single tensor)
    post_scale = 0.5
    x_fsdp = torch.randn(world_size, shard_16m, dtype=torch.bfloat16, device="cuda") * 0.25
    ref_fsdp = torch.empty(shard_16m, dtype=torch.float32, device="cuda")
    dist.reduce_scatter_tensor(ref_fsdp, x_fsdp.float().view(-1), op=dist.ReduceOp.SUM, group=group)
    ref_fsdp = (ref_fsdp / float(world_size)) * post_scale

    out_fsdp = torch.empty(shard_16m, dtype=torch.float32, device="cuda")
    comm.reduce_scatter(
        x_fsdp,
        red_op=dist.ReduceOp.AVG,
        extra_mul=1.0,
        extra_post_mul=post_scale,
        out_dtype=torch.float32,
        out=out_fsdp,
    )
    torch.cuda.synchronize()
    assert torch.allclose(out_fsdp, ref_fsdp, rtol=2e-2, atol=2e-2), (
        f"[{label}] FSDP2 bf16->fp32 AVG+post_scale mismatch: "
        f"max_diff={(out_fsdp - ref_fsdp).abs().max().item():.6f}"
    )

    # 3. FSDP2 fused bf16->fp32 AVG + post-scale (multi-tensor list)
    shard_2m = aligned_shard_elems(2 * 1024 * 1024, 2, world_size, align)
    xs_list = [
        torch.randn(world_size, shard_2m, dtype=torch.bfloat16, device="cuda") * 0.2,
        torch.randn(world_size, shard_2m * 2, dtype=torch.bfloat16, device="cuda") * 0.2,
    ]
    ref_parts = []
    for t in xs_list:
        r_part = torch.empty(t.size(1), dtype=torch.float32, device="cuda")
        dist.reduce_scatter_tensor(r_part, t.float().view(-1), op=dist.ReduceOp.SUM, group=group)
        ref_parts.append((r_part / float(world_size)) * post_scale)

    out_multi, _ = comm.reduce_scatter(
        xs_list,
        red_op=dist.ReduceOp.AVG,
        extra_mul=1.0,
        extra_post_mul=post_scale,
        out_dtype=torch.float32,
    )
    torch.cuda.synchronize()
    split_outs = comm.get_split_tensors(xs_list, out_multi)
    for ti, (got, ref) in enumerate(zip(split_outs, ref_parts)):
        assert torch.allclose(got, ref, rtol=2e-2, atol=2e-2), (
            f"[{label}] FSDP2 multi-tensor[{ti}] bf16->fp32 AVG+post_scale mismatch: "
            f"max_diff={(got - ref).abs().max().item():.6f}"
        )

    if check_all_dtypes:
        shard_4m = aligned_shard_elems(4 * 1024 * 1024, 4, world_size, align)
        for in_dt, out_dt in (
            (torch.bfloat16, torch.bfloat16),
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.float32),
            (torch.float32, torch.bfloat16),
        ):
            xin = torch.randn(world_size, shard_4m, dtype=in_dt, device="cuda") * 0.2
            ref = torch.empty(shard_4m, dtype=torch.float32, device="cuda")
            dist.reduce_scatter_tensor(ref, xin.float().view(-1), op=dist.ReduceOp.SUM, group=group)
            ref = ((ref * 0.75) / float(world_size) * 1.25).to(out_dt)

            out = torch.empty(shard_4m, dtype=out_dt, device="cuda")
            comm.reduce_scatter(
                xin,
                red_op=dist.ReduceOp.AVG,
                extra_mul=0.75,
                extra_post_mul=1.25,
                out_dtype=out_dt,
                out=out,
            )
            torch.cuda.synchronize()
            assert torch.allclose(out.float(), ref.float(), rtol=2e-2, atol=2e-2), (
                f"[{label}] dtype combo {in_dt}->{out_dt} mismatch: "
                f"max_diff={(out.float() - ref.float()).abs().max().item():.6f}"
            )

    dist.barrier()


def build_comm(topo: str, group: dist.ProcessGroup, local_world_size: int, world_size: int, num_sms: int) -> RSComm:
    eff_local = 1 if topo == "rdma2x4" else local_world_size
    cfg = RSComm.get_recommended_config(eff_local, world_size, num_sms=num_sms)
    if topo == "rdma2x4":
        cfg.p2p_domain_size = 1
    return RSComm(group, local_world_size, config=cfg)


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in VALID_TOPOS:
        print(f"Usage: {sys.argv[0]} <{'|'.join(VALID_TOPOS)}>", file=sys.stderr)
        sys.exit(2)
    topo = sys.argv[1]

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))
    local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, local_world_size)))
    torch.cuda.set_device(local_rank)
    group = dist.group.WORLD

    num_sms, candidates = get_topo_config(topo)
    with pace_env({}):
        comm = build_comm(topo, group, local_world_size, world_size, num_sms)
    comm_key = get_comm_key(topo, {})
    align = comm.out_numel_alignment()

    # Pre-allocate benchmark buffers per size (BF16)
    bench_bufs = {}
    for mib in SIZES_MIB:
        shard_elems = aligned_shard_elems(mib * 1024 * 1024, 2, world_size, align)
        x = torch.randn(world_size, shard_elems, dtype=torch.bfloat16, device="cuda") * 0.1
        y = torch.empty(shard_elems, dtype=torch.bfloat16, device="cuda")
        bench_bufs[mib] = (x, y, world_size * shard_elems * 2)

    # 1. Benchmark Pure NCCL
    nccl_algbw: Dict[int, float] = {}
    for mib in SIZES_MIB:
        x, y, actual_bytes = bench_bufs[mib]
        x_flat = x.view(-1)
        ms = bench_fn(lambda: dist.reduce_scatter_tensor(y, x_flat, op=dist.ReduceOp.SUM, group=group))
        nccl_algbw[mib] = actual_bytes / (ms * 1e6)

    # 2. Correctness + Benchmark all PACE A/B candidates
    results: List[Tuple[str, Dict[int, float]]] = []
    for label, env_cfg in candidates:
        want_comm_key = get_comm_key(topo, env_cfg)
        if want_comm_key != comm_key:
            del comm
            torch.cuda.synchronize()
            dist.barrier()
            comm_env: Dict[str, str] = {}
            mm_env, nlr4_auto, mm_per_sm_mb, split_ctx = want_comm_key
            if mm_env != "auto":
                comm_env["PACE_RS_MULTIMEM"] = mm_env
            if nlr4_auto != "auto":
                comm_env["PACE_RS_NLR4_MM_AUTO"] = nlr4_auto
            if mm_per_sm_mb != "auto":
                comm_env["PACE_RS_MM_PER_SM_MB"] = mm_per_sm_mb
            if split_ctx != "auto":
                comm_env["PACE_RS_GIN_SPLIT_CTX"] = split_ctx
            with pace_env(comm_env):
                comm = build_comm(topo, group, local_world_size, world_size, num_sms)
            comm_key = want_comm_key

        with pace_env(env_cfg):
            check_all = (
                ("W7_auto" in label)
                or ("W6_auto" in label)
                or ("W7_nvls_128m_2p_minpoll" in label)
                or ("W7_sring_64k_uni" in label)
                or ("W7_sring_128k_bidir" in label)
                or ("W7_sring_128k_spc2_uni" in label)
                or ("W7_sring_64k_640t" in label)
                or ("W6_dir_sub64" in label)
                or ("W6_ring_lead64" in label)
            )
            verify_fsdp2_and_bf16(
                comm, group, rank, world_size, label, check_all_dtypes=check_all
            )
            algbw_map: Dict[int, float] = {}
            for mib in SIZES_MIB:
                x, y, actual_bytes = bench_bufs[mib]
                ms = bench_fn(
                    lambda: comm.reduce_scatter(
                        x, red_op=dist.ReduceOp.SUM, out_dtype=torch.bfloat16, out=y
                    )
                )
                algbw_map[mib] = actual_bytes / (ms * 1e6)
            results.append((label, algbw_map))
            torch.cuda.synchronize()
            dist.barrier()

    if rank == 0:
        print(f"\n=== Track B Wave 7 RS Ablation: {topo} (world_size={world_size}, num_sms={num_sms}) ===")
        print("| Candidate | 16 MiB (GB/s) | vs NCCL | 64 MiB (GB/s) | vs NCCL | 256 MiB (GB/s) | vs NCCL |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        print(
            f"| Pure NCCL | {nccl_algbw[16]:.1f} | 100.0% | "
            f"{nccl_algbw[64]:.1f} | 100.0% | {nccl_algbw[256]:.1f} | 100.0% |"
        )
        for label, m in results:
            p16 = 100.0 * m[16] / nccl_algbw[16]
            p64 = 100.0 * m[64] / nccl_algbw[64]
            p256 = 100.0 * m[256] / nccl_algbw[256]
            print(
                f"| {label} | {m[16]:.1f} | {p16:.1f}% | "
                f"{m[64]:.1f} | {p64:.1f}% | {m[256]:.1f} | {p256:.1f}% |"
            )
        print("All BF16 SUM + FSDP2 bf16->fp32 AVG/post_scale + 4-dtype checks PASSED.\n")

    del comm
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
