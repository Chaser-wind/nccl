#!/usr/bin/env python3
"""Track B (Reduce-Scatter) KDA A/B Ablation & Correctness Suite.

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
    "PACE_RS_MULTIMEM",
    "PACE_RS_HYPERNODE_DIRECT",
    "PACE_RS_DIRECT_NLR4",
    "PACE_RS_TMA_OPT",
    "PACE_RS_MM_OPT",
    "PACE_RS_IB_MM_AUTO",
    "PACE_RS_RDMA_OPT",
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


def get_topo_config(topo: str) -> Tuple[int, List[Tuple[str, Dict[str, str]]]]:
    if topo == "nvl4":
        return 32, [
            (
                "Baseline (Ring-TMA)",
                {"PACE_RS_MULTIMEM": "0", "PACE_RS_DIRECT_NLR4": "0", "PACE_RS_TMA_OPT": "0"},
            ),
            (
                "B1-A Default: Direct-Push Opt1 (64K/128K 8W L2)",
                {"PACE_RS_MULTIMEM": "0", "PACE_RS_DIRECT_NLR4": "1", "PACE_RS_TMA_OPT": "1"},
            ),
            (
                "B1-B Direct-Push Opt2 (128K 8W L2)",
                {"PACE_RS_MULTIMEM": "0", "PACE_RS_DIRECT_NLR4": "1", "PACE_RS_TMA_OPT": "2"},
            ),
            (
                "B1-C Direct-Push Opt3 (64K 8W L2)",
                {"PACE_RS_MULTIMEM": "0", "PACE_RS_DIRECT_NLR4": "1", "PACE_RS_TMA_OPT": "3"},
            ),
            (
                "B1-D Ring-TMA Opt1 (dyn sub-slot 4W)",
                {"PACE_RS_MULTIMEM": "0", "PACE_RS_DIRECT_NLR4": "0", "PACE_RS_TMA_OPT": "1"},
            ),
            (
                "B1-E NVLS Opt1 (128P+256C u16 L2)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "1"},
            ),
            (
                "B1-F NVLS Opt2 (64P-TMA+256C u16 L2)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "2"},
            ),
        ]
    if topo == "nvl16":
        return 32, [
            (
                "Baseline (NVLS 256P+256C u8 64K)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "0"},
            ),
            (
                "B2-A Default: NVLS Opt1 (128P+384C u16/u8 L2)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "1"},
            ),
            (
                "B2-B NVLS Opt2 (64P-TMA+384C u16/u8 L2)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "2"},
            ),
            (
                "B2-C NVLS Opt3 (256P+256C u16 L2)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "3"},
            ),
        ]
    if topo == "ib2x4":
        return 32, [
            (
                "Baseline (Ring-TMA)",
                {"PACE_RS_IB_MM_AUTO": "0", "PACE_RS_MULTIMEM": "auto", "PACE_RS_TMA_OPT": "0"},
            ),
            (
                "Baseline NVLS (serial 256T u8)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "0"},
            ),
            (
                "B3-A Default: NVLS Opt1 (P/C 128P+128C u16 L2)",
                {"PACE_RS_IB_MM_AUTO": "1", "PACE_RS_MULTIMEM": "auto", "PACE_RS_MM_OPT": "1"},
            ),
            (
                "B3-B NVLS Opt2 (P/C 128P+256C u16 L2)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "2"},
            ),
            (
                "B3-C NVLS Opt3 (P/C 128P+128C u16 64K L2)",
                {"PACE_RS_MULTIMEM": "1", "PACE_RS_MM_OPT": "3"},
            ),
            (
                "B3-D Hybrid Auto (NVLS<=128M, Ring>128M)",
                {
                    "PACE_RS_IB_MM_AUTO": "2",
                    "PACE_RS_MULTIMEM": "auto",
                    "PACE_RS_MM_OPT": "1",
                    "PACE_RS_TMA_OPT": "1",
                },
            ),
            (
                "B3-E Ring-TMA Opt1 (dyn sub-slot 4W)",
                {"PACE_RS_IB_MM_AUTO": "0", "PACE_RS_MULTIMEM": "0", "PACE_RS_TMA_OPT": "1"},
            ),
        ]
    if topo == "rdma2x4":
        return 16, [
            (
                "Baseline (16SM x 2WG, 2W comp)",
                {"PACE_RS_RDMA_OPT": "0", "PACE_RS_TMA_OPT": "0"},
            ),
            (
                "B4-A Default: RDMA Opt1 (8SM x 1WG 4W t=4 bal)",
                {"PACE_RS_RDMA_OPT": "1", "PACE_RS_TMA_OPT": "0"},
            ),
            (
                "B4-B RDMA Opt2 (16SM x 1WG 4W t=4 bal)",
                {"PACE_RS_RDMA_OPT": "2", "PACE_RS_TMA_OPT": "0"},
            ),
            (
                "B4-C RDMA Opt3 (8SM x 1WG 4W t=8 bal)",
                {"PACE_RS_RDMA_OPT": "3", "PACE_RS_TMA_OPT": "0"},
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

    # 1. Pure BF16 SUM at 16 MiB
    shard_16m = aligned_shard_elems(16 * 1024 * 1024, 2, world_size, align)
    x_bf16 = torch.randn(world_size, shard_16m, dtype=torch.bfloat16, device="cuda") * 0.1
    ref_bf16 = torch.empty(shard_16m, dtype=torch.bfloat16, device="cuda")
    dist.reduce_scatter_tensor(ref_bf16, x_bf16.view(-1), op=dist.ReduceOp.SUM, group=group)
    out_bf16 = torch.empty(shard_16m, dtype=torch.bfloat16, device="cuda")
    comm.reduce_scatter(
        x_bf16,
        red_op=dist.ReduceOp.SUM,
        out_dtype=torch.bfloat16,
        out=out_bf16,
    )
    torch.cuda.synchronize()
    assert torch.allclose(out_bf16, ref_bf16, rtol=2e-2, atol=2e-2), (
        f"[{label}] BF16 SUM mismatch: max_diff={(out_bf16 - ref_bf16).abs().max().item():.6f}"
    )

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
    eff_local = 1 if topo == "rdma2x4" else local_world_size
    cfg = RSComm.get_recommended_config(eff_local, world_size, num_sms=num_sms)
    if topo == "rdma2x4":
        cfg.p2p_domain_size = 1
    comm = RSComm(group, local_world_size, config=cfg)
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
        with pace_env(env_cfg):
            is_default = "Default" in label
            verify_fsdp2_and_bf16(
                comm, group, rank, world_size, label, check_all_dtypes=is_default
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
        print(f"\n=== Track B RS Ablation: {topo} (world_size={world_size}, num_sms={num_sms}) ===")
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

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
