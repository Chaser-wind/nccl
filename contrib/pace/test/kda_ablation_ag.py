#!/usr/bin/env python3
"""KDA Track A (All-Gather) A/B Ablation & Correctness Suite for GB300.

Usage:
    torchrun --nproc_per_node=<N> contrib/pace/test/kda_ablation_ag.py <topo>
    # topo in {nvl16, nvl4, ib2x4, rdma2x4}
"""

import gc
import os
import sys
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from pace.ag import AGComm, CommConfig

SIZES_MIB = [16, 64, 256]

ALL_KDA_ENV_KEYS = [
    "PACE_AG_SIMPLE_RING",
    "PACE_AG_SIMPLE_RING_SLICE_KB",
    "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK",
    "PACE_AG_SIMPLE_RING_BIDIR",
    "PACE_AG_SIMPLE_RING_THREADS",
    "PACE_AG_SIMPLE_RING_POST_WARP",
    "PACE_AG_SIMPLE_RING_OUT_STORE",
    "PACE_AG_SIMPLE_RING_UNROLL",
    "PACE_AG_SIMPLE_RING_NO_EXIT_WAIT",
    "PACE_AG_SIMPLE_RING_DEFER_SELF",
    "PACE_AG_SIMPLE_RING_SLOTS",
    "PACE_AG_SRING_OUT_STORE",
    "PACE_AG_SRING_UNROLL",
    "PACE_AG_SRING_NO_EXIT_WAIT",
    "PACE_AG_SRING_DEFER_SELF",
    "PACE_AG_SRING_SLOTS",
    "PACE_AG_MULTIMEM",
    "PACE_AG_INTERNAL_MM_AUTO_ON",
    "PACE_AG_NLR4_MM_AUTO",
    "PACE_AG_MM_PER_SM_MB",
    "PACE_AG_MM_TMA",
    "PACE_AG_MM_CONS",
    "PACE_AG_MM_CONS_WARPS",
    "PACE_AG_MM_TMA_CHUNK",
    "PACE_AG_MM_CHUNK_KB",
    "PACE_AG_MM_SMS",
    "PACE_AG_MM_RING",
    "PACE_AG_MM_SUBSLOT",
    "PACE_AG_MM_SUB_KB",
    "PACE_AG_MM_GRAY",
    "PACE_AG_MM_PROD_OUT",
    "PACE_AG_MM_L2_HOT",
    "PACE_AG_MM_NO_BARRIER",
    "PACE_AG_MM_MIN_POLL",
    "PACE_AG_PEER_PULL",
    "PACE_AG_PEER_PULL_SUB_KB",
    "PACE_AG_PEER_PULL_CWG",
    "PACE_AG_NLR4_MODE",
    "PACE_AG_HYPERNODE_DIRECT",
    "PACE_AG_DIRECT_SLOT_KB",
    "PACE_AG_DIRECT_SUBSLOT",
    "PACE_AG_DIRECT_OPT",
    "PACE_AG_DIRECT_BATCH",
    "PACE_AG_TMA_CHUNK_KB",
    "PACE_AG_RING_SUBSLOT",
    "PACE_AG_RING_SUB_KB",
    "PACE_AG_RING_L2_HOT",
    "PACE_AG_RING_BIDIR",
    "PACE_AG_RING_WIN",
    "PACE_AG_RING_THREAD",
    "PACE_AG_THR_SUB_KB",
    "PACE_AG_THR_L2_HOT",
    "PACE_AG_THR_RING",
    "PACE_AG_NVL16_RING_THRESH_MB",
    "PACE_AG_NLR4_RING_THRESH_MB",
    "PACE_AG_IB_HYBRID_MB",
    "PACE_AG_RDMA_WG",
    "PACE_AG_RDMA_MIN_SUB_KB",
    "PACE_AG_RDMA_GIN_OPT",
    "PACE_AG_RDMA_16M_SMS",
    "PACE_AG_RDMA_DIRECT_MAX_MB",
    "PACE_AG_RDMA_DIRECT_SMS",
    "PACE_AG_RDMA_DIRECT_SUB_KB",
]


def init_distributed() -> Tuple[int, int, int, int, dist.ProcessGroup]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))
    elif "SLURM_PROCID" in os.environ:
        rank = int(os.environ["SLURM_PROCID"])
        world_size = int(os.environ["SLURM_NTASKS"])
        local_rank = int(os.environ.get("SLURM_LOCALID", rank % torch.cuda.device_count()))
        local_world_size = int(os.environ.get("SLURM_NTASKS_PER_NODE", torch.cuda.device_count()))
        os.environ.setdefault("RANK", str(rank))
        os.environ.setdefault("WORLD_SIZE", str(world_size))
        os.environ.setdefault("LOCAL_RANK", str(local_rank))
    else:
        raise RuntimeError("Launch with torchrun or srun (RANK/WORLD_SIZE or SLURM_PROCID required).")

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    return rank, world_size, local_rank, local_world_size, dist.group.WORLD


@contextmanager
def scoped_env(overrides: Dict[str, Optional[str]]):
    saved = {k: os.environ.get(k) for k in ALL_KDA_ENV_KEYS}
    try:
        for k in ALL_KDA_ENV_KEYS:
            os.environ.pop(k, None)
        for k, v in overrides.items():
            if v is not None:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def build_comm(
    topo: str,
    group: dist.ProcessGroup,
    world_size: int,
    local_world_size: int,
) -> Tuple[AGComm, int]:
    if topo == "nvl16":
        num_sms = 32
        cfg = AGComm.get_recommended_config(world_size, world_size, num_sms=num_sms)
        cfg.p2p_domain_size = 0
        return AGComm(group, local_world_size, cfg), num_sms
    if topo == "nvl4":
        num_sms = 32
        cfg = AGComm.get_recommended_config(world_size, world_size, num_sms=num_sms)
        cfg.p2p_domain_size = 0
        return AGComm(group, local_world_size, cfg), num_sms
    if topo == "ib2x4":
        num_sms = 16
        cfg = AGComm.get_recommended_config(local_world_size, world_size, num_sms=num_sms)
        cfg.p2p_domain_size = 0
        return AGComm(group, local_world_size, cfg), num_sms
    if topo == "rdma2x4":
        num_sms = 16
        cfg = AGComm.get_recommended_config(1, world_size, num_sms=num_sms)
        cfg.p2p_domain_size = 1
        return AGComm(group, local_world_size, cfg), num_sms
    raise ValueError(f"Unknown topo '{topo}'. Expected one of: nvl16, nvl4, ib2x4, rdma2x4")


def verify_correctness(
    comm: AGComm,
    group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    tag: str,
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(1234 + rank)

    # 1. Contiguous BF16 single tensor (16 / 64 / 256 MiB, plus odd 16B-aligned size)
    for total_bytes in (
        16 * 1024 * 1024,
        64 * 1024 * 1024,
        256 * 1024 * 1024,
        world_size * (192 * 1024 + 48),
    ):
        shard_elems = (total_bytes // world_size) // 2
        inp = torch.randn(shard_elems, dtype=torch.bfloat16, device=device)
        ref = torch.empty(shard_elems * world_size, dtype=torch.bfloat16, device=device)
        dist.all_gather_into_tensor(ref, inp, group=group)

        out = torch.zeros_like(ref)
        res, _ = comm.all_gather(inp, out=out)
        torch.cuda.synchronize()
        assert torch.equal(res, ref), f"[{tag}] rank={rank} BF16 contiguous ({total_bytes}B) mismatch"

    # 1b. In-place BF16 single tensor (64 MiB)
    inplace_bytes = 64 * 1024 * 1024
    inplace_shard = (inplace_bytes // world_size) // 2
    inp_ip = torch.randn(inplace_shard, dtype=torch.bfloat16, device=device)
    ref_ip = torch.empty(inplace_shard * world_size, dtype=torch.bfloat16, device=device)
    dist.all_gather_into_tensor(ref_ip, inp_ip, group=group)
    out_ip = torch.zeros_like(ref_ip)
    out_ip[rank * inplace_shard : (rank + 1) * inplace_shard].copy_(inp_ip)
    res_ip, _ = comm.all_gather(out_ip[rank * inplace_shard : (rank + 1) * inplace_shard], out=out_ip)
    torch.cuda.synchronize()
    assert torch.equal(res_ip, ref_ip), f"[{tag}] rank={rank} BF16 in-place (64 MiB) mismatch"

    # 2. Multi-tensor list BF16 (mixed 16B-aligned sizes, both flat and list out=)
    list_elems = [8192, 16384 + 8, 32768, 4096 + 16, 65536, 12288]
    inputs = [torch.randn(n, dtype=torch.bfloat16, device=device) for n in list_elems]
    refs = [torch.empty(n * world_size, dtype=torch.bfloat16, device=device) for n in list_elems]
    for inp, ref in zip(inputs, refs):
        dist.all_gather_into_tensor(ref, inp, group=group)

    flat_res, _ = comm.all_gather(inputs)
    torch.cuda.synchronize()
    gathered = comm.get_gathered_tensors(inputs, flat_res)
    for idx, (g, ref) in enumerate(zip(gathered, refs)):
        assert torch.equal(g, ref), f"[{tag}] rank={rank} BF16 multi-tensor flat idx={idx} mismatch"

    list_out = [torch.zeros_like(ref) for ref in refs]
    res_list, _ = comm.all_gather(inputs, out=list_out)
    torch.cuda.synchronize()
    for idx, (g, ref) in enumerate(zip(res_list, refs)):
        assert torch.equal(g, ref), f"[{tag}] rank={rank} BF16 multi-tensor out= idx={idx} mismatch"

    # 3. FSDP2 fp32 -> bf16 cast (single tensor and multi-tensor list)
    cast_elems = 256 * 1024
    inp_f32 = torch.randn(cast_elems, dtype=torch.float32, device=device)
    ref_bf16 = torch.empty(cast_elems * world_size, dtype=torch.bfloat16, device=device)
    dist.all_gather_into_tensor(ref_bf16, inp_f32.to(torch.bfloat16), group=group)
    out_bf16 = torch.zeros_like(ref_bf16)
    res_bf16, _ = comm.all_gather(
        inp_f32, out=out_bf16, input_dtype_mapping=(torch.float32, torch.bfloat16)
    )
    torch.cuda.synchronize()
    assert torch.equal(res_bf16, ref_bf16), f"[{tag}] rank={rank} fp32->bf16 single mismatch"

    list_f32 = [torch.randn(n, dtype=torch.float32, device=device) for n in (16384, 32768 + 8, 8192)]
    refs_cast = [torch.empty(t.numel() * world_size, dtype=torch.bfloat16, device=device) for t in list_f32]
    for t, r in zip(list_f32, refs_cast):
        dist.all_gather_into_tensor(r, t.to(torch.bfloat16), group=group)
    outs_cast = [torch.zeros_like(r) for r in refs_cast]
    res_cast, _ = comm.all_gather(
        list_f32, out=outs_cast, input_dtype_mapping=(torch.float32, torch.bfloat16)
    )
    torch.cuda.synchronize()
    for idx, (g, r) in enumerate(zip(res_cast, refs_cast)):
        assert torch.equal(g, r), f"[{tag}] rank={rank} fp32->bf16 multi-tensor idx={idx} mismatch"

    # 4. Consecutive back-to-back calls across mixed sizes (verifies hybrid dispatch
    #    transitions such as NVLS <-> Direct-TMA and 1-Hop Direct-Push RDMA <-> Ring-TMA,
    #    as well as monotonic signal counter wrap-safety across epochs).
    for rep, total_bytes in enumerate(
        (
            16 * 1024 * 1024,
            256 * 1024 * 1024,
            16 * 1024 * 1024,
            64 * 1024 * 1024,
            256 * 1024 * 1024,
            16 * 1024 * 1024,
        )
    ):
        shard_elems = (total_bytes // world_size) // 2
        inp = torch.randn(shard_elems, dtype=torch.bfloat16, device=device)
        ref = torch.empty(shard_elems * world_size, dtype=torch.bfloat16, device=device)
        dist.all_gather_into_tensor(ref, inp, group=group)
        out = torch.zeros_like(ref)
        res, _ = comm.all_gather(inp, out=out)
        torch.cuda.synchronize()
        assert torch.equal(res, ref), (
            f"[{tag}] rank={rank} consecutive call rep={rep} ({total_bytes}B) mismatch"
        )

    # 5. True back-to-back mixed-size calls on the SAME AGComm with NO host sync
    #    between launches (256M -> 64M -> 16M -> 256M -> 16M -> 64M -> 256M) to
    #    stress-test race-free transitions between Simple-Ring and NVLS / TMA.
    mixed_sizes = (
        256 * 1024 * 1024,
        64 * 1024 * 1024,
        16 * 1024 * 1024,
        256 * 1024 * 1024,
        16 * 1024 * 1024,
        64 * 1024 * 1024,
        256 * 1024 * 1024,
    )
    mixed_cases = []
    for total_bytes in mixed_sizes:
        shard_elems = (total_bytes // world_size) // 2
        inp = torch.randn(shard_elems, dtype=torch.bfloat16, device=device)
        ref = torch.empty(shard_elems * world_size, dtype=torch.bfloat16, device=device)
        dist.all_gather_into_tensor(ref, inp, group=group)
        out = torch.zeros_like(ref)
        mixed_cases.append((total_bytes, inp, out, ref))
    torch.cuda.synchronize()
    dist.barrier(group=group)

    mixed_results = []
    for total_bytes, inp, out, _ in mixed_cases:
        res, _ = comm.all_gather(inp, out=out)
        mixed_results.append((total_bytes, res))
    torch.cuda.synchronize()
    for rep, ((total_bytes, res), (_, _, _, ref)) in enumerate(zip(mixed_results, mixed_cases)):
        assert torch.equal(res, ref), (
            f"[{tag}] rank={rank} back-to-back mixed call rep={rep} ({total_bytes}B) mismatch"
        )

    dist.barrier(group=group)


def bench_algbw(
    fn,
    total_bytes: int,
    group: dist.ProcessGroup,
    warmup: int = 10,
    iters: int = 30,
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
    avg_ms = start.elapsed_time(end) / iters

    t_tensor = torch.tensor([avg_ms], dtype=torch.float64, device="cuda")
    dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX, group=group)
    max_s = t_tensor.item() * 1e-3
    return total_bytes / max_s / 1e9


def get_candidates(topo: str) -> List[Tuple[str, Dict[str, Optional[str]]]]:
    if topo == "nvl16":
        return [
            ("W10_auto", {}),
            ("W10_nvls_minpoll0_96k", {
                "PACE_AG_SIMPLE_RING": "0",
                "PACE_AG_MULTIMEM": "1",
                "PACE_AG_MM_PER_SM_MB": "4",
                "PACE_AG_MM_TMA": "1",
                "PACE_AG_MM_CONS": "1",
                "PACE_AG_MM_CONS_WARPS": "2",
                "PACE_AG_MM_RING": "2",
                "PACE_AG_MM_SUB_KB": "96",
                "PACE_AG_MM_CHUNK_KB": "16",
                "PACE_AG_MM_GRAY": "1",
                "PACE_AG_MM_PROD_OUT": "1",
                "PACE_AG_MM_L2_HOT": "1",
                "PACE_AG_MM_NO_BARRIER": "0",
                "PACE_AG_MM_MIN_POLL": "0",
            }),
            ("W10_sring_ds1_out1_u4_nxw0", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "1",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "0",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
            ("W10_sring_ds0_out1_u4_nxw0", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "1",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "0",
                "PACE_AG_SRING_DEFER_SELF": "0",
            }),
            ("W10_sring_ds1_out0_u4_nxw0", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "0",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "0",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
            ("W10_sring_ds1_out2_u4_nxw0", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "2",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "0",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
            ("W10_sring_ds1_out1_u8_nxw0", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "1",
                "PACE_AG_SRING_UNROLL": "8",
                "PACE_AG_SRING_NO_EXIT_WAIT": "0",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
            ("W10_sring_ds1_out0_u8_nxw0", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "0",
                "PACE_AG_SRING_UNROLL": "8",
                "PACE_AG_SRING_NO_EXIT_WAIT": "0",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
            ("W10_sring_ds1_out1_sk12_nxw0", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "12",
                "PACE_AG_SRING_OUT_STORE": "1",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "0",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
            ("W10_sring_ds1_out1_sk16_nxw0", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "16",
                "PACE_AG_SRING_OUT_STORE": "1",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "0",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
            ("W10_sring_ds1_out1_u4_nxw1", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "1",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "1",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
        ]
    if topo == "nvl4":
        return [
            ("W10_auto", {}),
            ("W10_sring_256k_ds1_out1_nxw1", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "1",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "1",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
            ("W10_sring_256k_ds0_out1_nxw1", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "1",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "1",
                "PACE_AG_SRING_DEFER_SELF": "0",
            }),
            ("W10_sring_256k_ds1_out1_nxw0", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "1",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "0",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
            ("W10_sring_256k_ds1_out0_nxw1", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "0",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "1",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
            ("W10_sring_256k_ds1_out2_nxw1", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "2",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "1",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
            ("W10_sring_256k_ds1_u8_nxw1", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "8",
                "PACE_AG_SRING_OUT_STORE": "1",
                "PACE_AG_SRING_UNROLL": "8",
                "PACE_AG_SRING_NO_EXIT_WAIT": "1",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
            ("W10_sring_256k_ds1_sk16_nxw1", {
                "PACE_AG_SIMPLE_RING": "1",
                "PACE_AG_SIMPLE_RING_SLICE_KB": "256",
                "PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK": "2",
                "PACE_AG_SIMPLE_RING_BIDIR": "0",
                "PACE_AG_SIMPLE_RING_THREADS": "512",
                "PACE_AG_SIMPLE_RING_POST_WARP": "1",
                "PACE_AG_SRING_SLOTS": "16",
                "PACE_AG_SRING_OUT_STORE": "1",
                "PACE_AG_SRING_UNROLL": "4",
                "PACE_AG_SRING_NO_EXIT_WAIT": "1",
                "PACE_AG_SRING_DEFER_SELF": "1",
            }),
        ]
    if topo == "rdma2x4":
        return [
            ("baseline_rdma", {
                "PACE_AG_RDMA_DIRECT_MAX_MB": "0",
                "PACE_AG_RDMA_WG": "2",
                "PACE_AG_RDMA_MIN_SUB_KB": "0",
                "PACE_AG_RDMA_GIN_OPT": "0",
                "PACE_AG_RDMA_16M_SMS": "0",
            }),
            ("W9_auto", {}),
            ("W9_rdma_direct64", {
                "PACE_AG_RDMA_DIRECT_MAX_MB": "64",
                "PACE_AG_RDMA_GIN_OPT": "2",
            }),
            ("W9_rdma_ring_only", {
                "PACE_AG_RDMA_DIRECT_MAX_MB": "0",
                "PACE_AG_RDMA_WG": "1",
                "PACE_AG_RDMA_MIN_SUB_KB": "64",
                "PACE_AG_RDMA_GIN_OPT": "2",
                "PACE_AG_RDMA_16M_SMS": "0",
            }),
        ]
    if topo == "ib2x4":
        return [
            ("baseline_direct", {
                "PACE_AG_MULTIMEM": "0",
                "PACE_AG_IB_HYBRID_MB": "0",
                "PACE_AG_HYPERNODE_DIRECT": "1",
                "PACE_AG_DIRECT_SLOT_KB": "0",
                "PACE_AG_DIRECT_SUBSLOT": "0",
                "PACE_AG_DIRECT_OPT": "0",
                "PACE_AG_RING_L2_HOT": "0",
                "PACE_AG_RDMA_GIN_OPT": "0",
            }),
            ("W9_auto", {}),
            ("W9_hybrid64", {
                "PACE_AG_IB_HYBRID_MB": "64",
            }),
            ("W9_direct_l2_128k_gin2", {
                "PACE_AG_MULTIMEM": "0",
                "PACE_AG_IB_HYBRID_MB": "0",
                "PACE_AG_HYPERNODE_DIRECT": "1",
                "PACE_AG_DIRECT_SLOT_KB": "128",
                "PACE_AG_DIRECT_SUBSLOT": "0",
                "PACE_AG_DIRECT_OPT": "1",
                "PACE_AG_RING_L2_HOT": "1",
                "PACE_AG_RDMA_GIN_OPT": "2",
            }),
        ]
    raise ValueError(f"Unknown topo '{topo}'. Expected one of: nvl16, nvl4, ib2x4, rdma2x4")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: kda_ablation_ag.py <nvl16|nvl4|ib2x4|rdma2x4>", file=sys.stderr)
        sys.exit(2)
    topo = sys.argv[1].strip().lower()
    rank, world_size, local_rank, local_world_size, group = init_distributed()
    device = torch.device("cuda")

    if rank == 0:
        print(f"=== KDA Track A All-Gather Ablation: topo={topo} world={world_size} local={local_world_size} ===",
              flush=True)

    # Pre-allocate benchmark buffers (BF16)
    bench_bufs = {}
    for mib in SIZES_MIB:
        total_bytes = mib * 1024 * 1024
        assert total_bytes % (world_size * 2) == 0, f"{mib} MiB not divisible by world_size={world_size}"
        shard_elems = (total_bytes // world_size) // 2
        inp = torch.randn(shard_elems, dtype=torch.bfloat16, device=device)
        out = torch.empty(shard_elems * world_size, dtype=torch.bfloat16, device=device)
        bench_bufs[mib] = (total_bytes, inp, out)

    # 1. Pure NCCL baseline
    nccl_bw: Dict[int, float] = {}
    for mib in SIZES_MIB:
        total_bytes, inp, out = bench_bufs[mib]
        nccl_bw[mib] = bench_algbw(
            lambda i=inp, o=out: dist.all_gather_into_tensor(o, i, group=group),
            total_bytes,
            group,
        )

    results: List[Tuple[str, Dict[int, float]]] = [("pure_nccl", nccl_bw)]

    # 2. PACE Baseline + A/B Candidates
    for name, env_map in get_candidates(topo):
        with scoped_env(env_map):
            comm, num_sms = build_comm(topo, group, world_size, local_world_size)
            verify_correctness(comm, group, rank, world_size, name)
            cand_bw: Dict[int, float] = {}
            for mib in SIZES_MIB:
                total_bytes, inp, out = bench_bufs[mib]
                cand_bw[mib] = bench_algbw(
                    lambda c=comm, i=inp, o=out: c.all_gather(i, out=o),
                    total_bytes,
                    group,
                )
            results.append((name, cand_bw))
            # Stress-test unsynced 256M Simple-Ring -> AGComm destructor/destroy() drain barrier.
            _, inp_256, out_256 = bench_bufs[256]
            comm.all_gather(inp_256, out=out_256)
            del comm
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            dist.barrier(group=group)

    if rank == 0:
        header = f"{'Candidate':<30} | {'16 MiB (GB/s / %NCCL)':>22} | {'64 MiB (GB/s / %NCCL)':>22} | {'256 MiB (GB/s / %NCCL)':>23}"
        print("\n" + header)
        print("-" * len(header))
        for name, bw_map in results:
            cols = []
            for mib in SIZES_MIB:
                bw = bw_map[mib]
                pct = 100.0 * bw / nccl_bw[mib] if nccl_bw[mib] > 0 else 0.0
                cols.append(f"{bw:7.1f} ({pct:5.1f}%)")
            print(f"{name:<30} | {cols[0]:>22} | {cols[1]:>22} | {cols[2]:>23}")
        print("\nALL CORRECTNESS CHECKS PASSED (BF16 contiguous, multi-tensor, fp32->bf16 cast, consecutive calls).", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
