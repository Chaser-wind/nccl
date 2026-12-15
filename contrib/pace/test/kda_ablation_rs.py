#!/usr/bin/env python3
"""Track B (Reduce-Scatter) Wave 3 KDA A/B Ablation & Correctness Suite.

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
    "PACE_RS_MM_SUB_KB",
    "PACE_RS_MM_SMS",
    "PACE_RS_IB_MM_AUTO",
    "PACE_RS_IB_RING_THRESH_MB",
    "PACE_RS_NVL16_RING_THRESH_MB",
    "PACE_RS_NVL4_MM_THRESH_MB",
    "PACE_RS_RDMA_OPT",
    "PACE_RS_RDMA_DIRECT_MAX_MB",
    "PACE_RS_RDMA_SUB_KB",
    "PACE_RS_GIN_OPT",
    "PACE_RS_RING_SUB_KB",
    "PACE_RS_RING_WIN",
    "PACE_RS_RING_BIDIR",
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


def needs_multimem_comm(topo: str, env_cfg: Dict[str, str]) -> bool:
    if topo != "nvl4":
        return False
    val = str(env_cfg.get("PACE_RS_MULTIMEM", "")).lower()
    return val in ("1", "true", "on")


def get_topo_config(topo: str) -> Tuple[int, List[Tuple[str, Dict[str, str]]]]:
    if topo == "nvl4":
        return 32, [
            (
                "Baseline (Ring-TMA W1 512K evict_first)",
                {
                    "PACE_RS_MULTIMEM": "0",
                    "PACE_RS_DIRECT_NLR4": "0",
                    "PACE_RS_TMA_OPT": "0",
                    "PACE_RS_RING_WIN": "0",
                },
            ),
            (
                "W3-1A Default (Windowed Ring-TMA W=4 L2-hot 4W)",
                {},
            ),
            (
                "W3-1B Windowed Ring-TMA W=4 sub=128K 4W",
                {
                    "PACE_RS_MULTIMEM": "0",
                    "PACE_RS_TMA_OPT": "1",
                    "PACE_RS_RING_WIN": "4",
                    "PACE_RS_RING_SUB_KB": "128",
                },
            ),
            (
                "W3-1C Windowed Ring-TMA W=4 sub=64K 4W",
                {
                    "PACE_RS_MULTIMEM": "0",
                    "PACE_RS_TMA_OPT": "1",
                    "PACE_RS_RING_WIN": "4",
                    "PACE_RS_RING_SUB_KB": "64",
                },
            ),
            (
                "W3-1D Windowed Ring-TMA W=2 sub=256K 4W",
                {
                    "PACE_RS_MULTIMEM": "0",
                    "PACE_RS_TMA_OPT": "1",
                    "PACE_RS_RING_WIN": "2",
                    "PACE_RS_RING_SUB_KB": "256",
                },
            ),
            (
                "W3-1E Windowed Ring-TMA W=4 sub=128K 8W",
                {
                    "PACE_RS_MULTIMEM": "0",
                    "PACE_RS_TMA_OPT": "2",
                    "PACE_RS_RING_WIN": "4",
                    "PACE_RS_RING_SUB_KB": "128",
                },
            ),
            (
                "W3-1F Ring-TMA W=0 full 512K L2-hot 4W (reverted)",
                {"PACE_RS_MULTIMEM": "0", "PACE_RS_TMA_OPT": "1", "PACE_RS_RING_WIN": "0"},
            ),
            (
                "W3-1G ThreadCopy Ring 256K 4WG",
                {"PACE_RS_MULTIMEM": "0", "PACE_KERNEL_BACKEND": "thread", "PACE_RS_TMA_OPT": "1"},
            ),
            (
                "W3-1H NVLS Opt4 (32P-TMA+480C 512T auto)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "4"},
            ),
            (
                "W3-1I NVLS Opt4 (32P-TMA+480C sub=128K)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "4", "PACE_RS_MM_SUB_KB": "128"},
            ),
            (
                "W3-1J NVLS Opt4 (32P-TMA+480C sub=256K)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "4", "PACE_RS_MM_SUB_KB": "256"},
            ),
            (
                "W3-1K NVLS Opt4 (32P-TMA+480C 24SM sub=256K)",
                {
                    "PACE_RS_MULTIMEM": "1",
                    "PACE_RS_MM_OPT": "4",
                    "PACE_RS_MM_SMS": "24",
                    "PACE_RS_MM_SUB_KB": "256",
                },
            ),
            (
                "W3-1L Hybrid NVLS<=16M Opt4 + Windowed Ring W=4",
                {
                    "PACE_RS_MULTIMEM": "1",
                    "PACE_RS_NVL4_MM_THRESH_MB": "16",
                    "PACE_RS_MM_OPT": "4",
                    "PACE_RS_TMA_OPT": "1",
                    "PACE_RS_RING_WIN": "4",
                },
            ),
            (
                "W3-1M Hybrid NVLS<=16M Opt4 + ThreadCopy",
                {
                    "PACE_RS_MULTIMEM": "1",
                    "PACE_RS_NVL4_MM_THRESH_MB": "16",
                    "PACE_RS_MM_OPT": "4",
                    "PACE_KERNEL_BACKEND": "thread",
                    "PACE_RS_TMA_OPT": "1",
                },
            ),
        ]
    if topo == "nvl16":
        return 32, [
            (
                "Baseline (NVLS 256P+256C u8 64K)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "0"},
            ),
            (
                "W2-2D Ref (NVLS Opt3 256P+256C 512T u16 128K)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "3"},
            ),
            (
                "W3-2A Default (NVLS Opt4 32P-TMA+480C 512T auto 96K)",
                {},
            ),
            (
                "W3-2B NVLS Opt4 32P-TMA+480C 32SM sub=64K",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "4", "PACE_RS_MM_SUB_KB": "64"},
            ),
            (
                "W3-2C NVLS Opt4 32P-TMA+480C 32SM sub=96K (96M L2)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "4", "PACE_RS_MM_SUB_KB": "96"},
            ),
            (
                "W3-2D NVLS Opt4 32P-TMA+480C 32SM sub=112K (112M L2)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "4", "PACE_RS_MM_SUB_KB": "112"},
            ),
            (
                "W3-2E NVLS Opt4 32P-TMA+480C 32SM sub=128K (128M L2)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "4", "PACE_RS_MM_SUB_KB": "128"},
            ),
            (
                "W3-2F NVLS Opt4 32P-TMA+480C 24SM sub=128K (96M L2)",
                {
                    "PACE_RS_MULTIMEM": "1",
                    "PACE_RS_MM_OPT": "4",
                    "PACE_RS_MM_SMS": "24",
                    "PACE_RS_MM_SUB_KB": "128",
                },
            ),
            (
                "W3-2G NVLS Opt4 32P-TMA+480C 28SM sub=112K (98M L2)",
                {
                    "PACE_RS_MULTIMEM": "1",
                    "PACE_RS_MM_OPT": "4",
                    "PACE_RS_MM_SMS": "28",
                    "PACE_RS_MM_SUB_KB": "112",
                },
            ),
            (
                "W3-2H NVLS Opt4 32P-TMA+480C 24SM sub=96K (72M L2)",
                {
                    "PACE_RS_MULTIMEM": "1",
                    "PACE_RS_MM_OPT": "4",
                    "PACE_RS_MM_SMS": "24",
                    "PACE_RS_MM_SUB_KB": "96",
                },
            ),
            (
                "W3-2I NVLS Opt3 256P+256C 32SM sub=96K (L2 fix)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "3", "PACE_RS_MM_SUB_KB": "96"},
            ),
            (
                "W3-2J NVLS Opt3 256P+256C 24SM sub=128K (L2 fix)",
                {
                    "PACE_RS_MULTIMEM": "1",
                    "PACE_RS_MM_OPT": "3",
                    "PACE_RS_MM_SMS": "24",
                    "PACE_RS_MM_SUB_KB": "128",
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
                "W3-3A Default (W2-3B Locked: Hybrid 128P+256C<=128M + Ring + THREAD GIN)",
                {},
            ),
            (
                "W3-3B Hybrid NVLS Opt4 (32P-TMA+384C) + Ring + THREAD GIN",
                {"PACE_RS_MM_OPT": "4", "PACE_RS_GIN_OPT": "2"},
            ),
            (
                "W3-3C Hybrid NVLS Opt4 (32P-TMA+384C sub=128K) + Ring + THREAD GIN",
                {"PACE_RS_MM_OPT": "4", "PACE_RS_MM_SUB_KB": "128", "PACE_RS_GIN_OPT": "2"},
            ),
            (
                "W3-3D Hybrid NVLS Opt3 (128P+384C) + Ring + THREAD GIN",
                {"PACE_RS_MM_OPT": "3", "PACE_RS_GIN_OPT": "2"},
            ),
            (
                "W3-3E Hybrid NVLS Opt1 (128P+256C sub=128K) + Ring + THREAD GIN",
                {"PACE_RS_MM_OPT": "1", "PACE_RS_MM_SUB_KB": "128", "PACE_RS_GIN_OPT": "2"},
            ),
            (
                "W3-3F NVLS-only Opt4 (32P-TMA+384C) + THREAD GIN",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "4", "PACE_RS_GIN_OPT": "2"},
            ),
            (
                "W3-3G Ring-TMA-only Opt1 + THREAD GIN",
                {"PACE_RS_MULTIMEM": "0", "PACE_RS_TMA_OPT": "1", "PACE_RS_GIN_OPT": "2"},
            ),
        ]
    if topo == "rdma2x4":
        return 16, [
            (
                "Baseline (16SM x 2WG 2W GPU GIN Ring-TMA)",
                {
                    "PACE_RS_RDMA_OPT": "0",
                    "PACE_RS_TMA_OPT": "0",
                    "PACE_RS_GIN_OPT": "0",
                    "PACE_RS_RDMA_DIRECT_MAX_MB": "0",
                },
            ),
            (
                "W2-4B Ref (Ring-TMA 16SM x 1WG 4W 256K + THREAD GIN)",
                {
                    "PACE_RS_RDMA_OPT": "1",
                    "PACE_RS_GIN_OPT": "2",
                    "PACE_RS_RDMA_DIRECT_MAX_MB": "0",
                    "PACE_RS_RDMA_SUB_KB": "256",
                },
            ),
            (
                "W3-4A Default (1-Hop Direct-Push<=32M + Ring-TMA 512K + THREAD GIN)",
                {},
            ),
            (
                "W3-4B 1-Hop Direct-Push<=32M 8W comp + Ring-TMA 512K",
                {
                    "PACE_RS_RDMA_DIRECT_MAX_MB": "32",
                    "PACE_RS_RDMA_OPT": "2",
                    "PACE_RS_GIN_OPT": "2",
                    "PACE_RS_RDMA_SUB_KB": "512",
                },
            ),
            (
                "W3-4C 1-Hop Direct-Push<=64M 4W comp + Ring-TMA 512K",
                {
                    "PACE_RS_RDMA_DIRECT_MAX_MB": "64",
                    "PACE_RS_RDMA_OPT": "1",
                    "PACE_RS_GIN_OPT": "2",
                    "PACE_RS_RDMA_SUB_KB": "512",
                },
            ),
            (
                "W3-4D Ring-TMA-only sub=128K + THREAD GIN",
                {
                    "PACE_RS_RDMA_DIRECT_MAX_MB": "0",
                    "PACE_RS_RDMA_OPT": "1",
                    "PACE_RS_GIN_OPT": "2",
                    "PACE_RS_RDMA_SUB_KB": "128",
                },
            ),
            (
                "W3-4E Ring-TMA-only sub=256K + THREAD GIN",
                {
                    "PACE_RS_RDMA_DIRECT_MAX_MB": "0",
                    "PACE_RS_RDMA_OPT": "1",
                    "PACE_RS_GIN_OPT": "2",
                    "PACE_RS_RDMA_SUB_KB": "256",
                },
            ),
            (
                "W3-4F Ring-TMA-only sub=512K + THREAD GIN",
                {
                    "PACE_RS_RDMA_DIRECT_MAX_MB": "0",
                    "PACE_RS_RDMA_OPT": "1",
                    "PACE_RS_GIN_OPT": "2",
                    "PACE_RS_RDMA_SUB_KB": "512",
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

    # 1. Pure BF16 SUM at 16 MiB and 64 MiB (covers both <=32M Direct-Push and >32M Ring/NVLS paths)
    for check_mib in (16, 64):
        shard_chk = aligned_shard_elems(check_mib * 1024 * 1024, 2, world_size, align)
        x_bf16 = torch.randn(world_size, shard_chk, dtype=torch.bfloat16, device="cuda") * 0.1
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
        assert torch.allclose(out_bf16, ref_bf16, rtol=2e-2, atol=2e-2), (
            f"[{label}] BF16 SUM ({check_mib} MiB) mismatch: "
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
    comm_is_mm = False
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
        want_mm_comm = needs_multimem_comm(topo, env_cfg)
        if want_mm_comm != comm_is_mm:
            del comm
            torch.cuda.synchronize()
            dist.barrier()
            with pace_env({"PACE_RS_MULTIMEM": "1"} if want_mm_comm else {}):
                comm = build_comm(topo, group, local_world_size, world_size, num_sms)
            comm_is_mm = want_mm_comm

        with pace_env(env_cfg):
            check_all = (
                ("Default" in label)
                or ("W3-1H" in label)
                or ("W3-2F" in label)
                or ("W3-3B" in label)
                or ("W3-4B" in label)
                or ("W3-4F" in label)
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
        print(f"\n=== Track B Wave 3 RS Ablation: {topo} (world_size={world_size}, num_sms={num_sms}) ===")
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
