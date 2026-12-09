"""Multi-node 2x4 GPU verification & benchmark suite for Tasks 1, 2, and 3.

Run with torchrun across 2 nodes x 4 GPUs (NCCL_MNNVL_ENABLE=0 for IB RDMA):
  - Task 1: True 0-SM IB Verbs AG & SG:
      * Backend verification (ib_verbs auto-selected, zero GPU coordinator kernels via torch.profiler)
      * Bit-exact correctness vs NCCL (AG ring/bcast, SG s0g1/s1g0, BF16/FP32, multi-tensor, d2d_over_p2p)
      * Idle & 152-SM-loaded throughput benchmarks: pure NCCL vs 0SM gin_cord vs 0SM ib_verbs
  - Task 2: Multi-node p2p_domain_size override (1, 2, 4) across AG-0SM, SG-0SM, PPComm
  - Task 3: Multi-node PPComm + RL weight resharding:
      * 1F1B cross-node send/recv/batch_isend_irecv
      * Disjoint Train(node 0) -> Infer(node 1): PP+FSDP+TP, MoE EP+TP, NODE_AWARE vs UNIFORM throughput
      * Colocated 8-rank Train(PP=2,FSDP=2,TP=2) -> Infer(PP=1,TP=4,DP=2)
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.distributed as dist

import pace
from pace import (
    AGZeroSMConfig,
    CommConfig,
    P2POp,
    PPComm,
    ParallelStrategy,
    ParamReshardSpec,
    Replicate,
    SGZeroSMConfig,
    Shard,
)
from pace.ag import AGComm
from pace.sg import SGComm
import pace.pp.reshard as _reshard_mod


def _global_box_for_rank(rank: int, spec: ParamReshardSpec, strategy, side: str):
    mesh = _reshard_mod.to_mesh_spec(strategy)
    placements = spec.src_placements if side == "src" else spec.dst_placements
    pp_stage = spec.src_pp_stage if side == "src" else spec.dst_pp_stage
    active_mesh, norm_p = _reshard_mod._normalize_side_mesh_and_placements(
        mesh, placements, pp_stage, len(spec.global_shape), spec.name, side
    )
    if not active_mesh.contains(rank):
        return None
    dec = _reshard_mod._DecomposedMesh.from_mesh(active_mesh, norm_p)
    shard_idx, _ = dec.split_rank(rank)
    return dec.box_of(spec.global_shape, shard_idx)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "d2d_over_p2p"))
from sm_load import SMLoad  # noqa: E402


def _rank0_print(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def _time_ms(fn, warmup: int = 5, iters: int = 20) -> float:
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
    dist.barrier()
    return start.elapsed_time(end) / iters


def _count_gpu_kernels(fn) -> tuple[int, list[str]]:
    """Return (total_device_kernel_count, unique_kernel_names) launched by fn()."""
    fn()
    torch.cuda.synchronize()
    dist.barrier()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        fn()
        torch.cuda.synchronize()
    kernels = []
    for evt in prof.events():
        if evt.device_type == torch.autograd.DeviceType.CUDA:
            name = evt.name or ""
            low = name.lower()
            # Exclude memcpy/memset/stream memops/sync — only count SM kernel launches
            if any(k in low for k in ("memcpy", "memset", "memop", "waitvalue", "writevalue", "stream")):
                continue
            kernels.append(name)
    return len(kernels), sorted(set(kernels))


def run_task1_true_0sm(group, rank: int, world_size: int, local_world_size: int) -> dict:
    _rank0_print(rank, "\n================ TASK 1: TRUE 0-SM IB VERBS (AG & SG) ================")
    results = {"ag": {}, "sg": {}, "profiler": {}}

    # Build AG 0SM ib_verbs (ring & bcast) and gin_cord (ring)
    ag_cfg_ib_ring = AGComm.get_recommended_config(local_world_size, world_size, num_sms=0)
    ag_cfg_ib_ring.ag_zero_sm = AGZeroSMConfig(
        use_ring=True, use_graph=False, d2d_over_p2p=False, rdma_backend="ib_verbs"
    )
    ag_cfg_ib_bcast = AGComm.get_recommended_config(local_world_size, world_size, num_sms=0)
    ag_cfg_ib_bcast.ag_zero_sm = AGZeroSMConfig(
        use_ring=False, use_graph=False, d2d_over_p2p=False, rdma_backend="ib_verbs"
    )
    ag_cfg_ib_p2p = AGComm.get_recommended_config(local_world_size, world_size, num_sms=0)
    ag_cfg_ib_p2p.ag_zero_sm = AGZeroSMConfig(
        use_ring=True, use_graph=False, d2d_over_p2p=True, rdma_backend="ib_verbs"
    )
    ag_cfg_gin_ring = AGComm.get_recommended_config(local_world_size, world_size, num_sms=0)
    ag_cfg_gin_ring.ag_zero_sm = AGZeroSMConfig(
        use_ring=True, use_graph=True, d2d_over_p2p=False, rdma_backend="gin_cord"
    )
    ag_cfg_gin_p2p = AGComm.get_recommended_config(local_world_size, world_size, num_sms=0)
    ag_cfg_gin_p2p.ag_zero_sm = AGZeroSMConfig(
        use_ring=True, use_graph=True, d2d_over_p2p=True, rdma_backend="gin_cord"
    )

    ag_ib_ring = AGComm(group, local_world_size, config=ag_cfg_ib_ring)
    ag_ib_bcast = AGComm(group, local_world_size, config=ag_cfg_ib_bcast)
    ag_ib_p2p = AGComm(group, local_world_size, config=ag_cfg_ib_p2p)
    ag_gin_ring = AGComm(group, local_world_size, config=ag_cfg_gin_ring)
    ag_gin_p2p = AGComm(group, local_world_size, config=ag_cfg_gin_p2p)

    assert ag_ib_ring.zero_sm_rdma_backend == "ib_verbs", f"Expected ib_verbs, got {ag_ib_ring.zero_sm_rdma_backend}"
    assert ag_ib_bcast.zero_sm_rdma_backend == "ib_verbs"
    assert ag_ib_p2p.zero_sm_rdma_backend == "ib_verbs"
    assert ag_gin_ring.zero_sm_rdma_backend == "gin_cord", f"Expected gin_cord, got {ag_gin_ring.zero_sm_rdma_backend}"
    _rank0_print(
        rank,
        f"[PASS] AG backends: ib_ring={ag_ib_ring.zero_sm_rdma_backend}, ib_bcast={ag_ib_bcast.zero_sm_rdma_backend}, "
        f"gin_ring={ag_gin_ring.zero_sm_rdma_backend}",
    )

    # Correctness checks for AG (BF16, FP32, multi-tensor, ring, bcast, d2d_over_p2p)
    for label, comm in [
        ("ib_ring", ag_ib_ring),
        ("ib_bcast", ag_ib_bcast),
        ("ib_p2p", ag_ib_p2p),
        ("gin_ring", ag_gin_ring),
    ]:
        for dtype in (torch.bfloat16, torch.float32):
            for total_mib in (16, 64):
                esize = torch.tensor([], dtype=dtype).element_size()
                chunk_elems = (total_mib * (1 << 20)) // (world_size * esize)
                torch.manual_seed(100 + rank)
                x = torch.randn((chunk_elems,), dtype=dtype, device="cuda")
                ref = torch.empty((world_size * chunk_elems,), dtype=dtype, device="cuda")
                dist.all_gather_into_tensor(ref, x, group=group)
                out = torch.empty_like(ref)
                comm.all_gather([x], out=[out])
                torch.cuda.synchronize()
                assert torch.equal(out, ref), f"[rank {rank}] AG mismatch {label} {dtype} {total_mib}MiB"
        # Multi-tensor
        xs = [
            torch.full((1024 * 64,), float(rank + 1), dtype=torch.bfloat16, device="cuda"),
            torch.full((1024 * 128,), float(-(rank + 1)), dtype=torch.bfloat16, device="cuda"),
        ]
        outs_flat, _ = comm.all_gather(xs)
        torch.cuda.synchronize()
        outs = comm.get_gathered_tensors(xs, outs_flat)
        for t_idx, x in enumerate(xs):
            ref = torch.empty((world_size, x.numel()), dtype=x.dtype, device="cuda")
            dist.all_gather_into_tensor(ref, x, group=group)
            assert torch.equal(outs[t_idx].view(world_size, -1), ref), f"AG multi-tensor mismatch {label}"
        _rank0_print(rank, f"  [PASS] AG correctness: {label} (BF16/FP32 16/64MiB + multi-tensor)")

    # Profiler verification: ZERO GPU kernels on ib_verbs vs >=1 coordinator kernel on gin_cord
    x64 = torch.randn(((64 << 20) // (world_size * 2),), dtype=torch.bfloat16, device="cuda")
    o64 = torch.empty((world_size * x64.numel(),), dtype=torch.bfloat16, device="cuda")
    ag_ib_kcnt, ag_ib_knames = _count_gpu_kernels(lambda: ag_ib_ring.all_gather([x64], out=[o64]))
    ag_gin_kcnt, ag_gin_knames = _count_gpu_kernels(lambda: ag_gin_ring.all_gather([x64], out=[o64]))
    results["profiler"]["ag_ib_verbs_kernels"] = {"count": ag_ib_kcnt, "names": ag_ib_knames}
    results["profiler"]["ag_gin_cord_kernels"] = {"count": ag_gin_kcnt, "names": ag_gin_knames}
    _rank0_print(
        rank,
        f"  [PROFILE] AG 64MiB GPU kernel count: ib_verbs={ag_ib_kcnt} ({ag_ib_knames}), "
        f"gin_cord={ag_gin_kcnt} ({ag_gin_knames})",
    )
    assert ag_ib_kcnt == 0, f"Expected 0 GPU kernels for AG ib_verbs, saw {ag_ib_kcnt}: {ag_ib_knames}"

    # AG idle throughput benchmarks (BF16, 16 / 64 / 256 MiB)
    for mib in (16, 64, 256):
        total_bytes = mib << 20
        chunk_elems = total_bytes // (world_size * 2)
        x = torch.randn((chunk_elems,), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((world_size * chunk_elems,), dtype=torch.bfloat16, device="cuda")
        algbw_bytes = total_bytes * (world_size - 1) / world_size
        t_nccl = _time_ms(lambda: dist.all_gather_into_tensor(out, x, group=group))
        t_gin = _time_ms(lambda: ag_gin_ring.all_gather([x], out=[out]))
        t_ib_ring = _time_ms(lambda: ag_ib_ring.all_gather([x], out=[out]))
        t_ib_bcast = _time_ms(lambda: ag_ib_bcast.all_gather([x], out=[out]))
        bw = lambda ms: (algbw_bytes / (ms * 1e-3)) / 1e9
        results["ag"][f"{mib}MiB_idle"] = {
            "nccl_gbps": round(bw(t_nccl), 2),
            "gin_cord_gbps": round(bw(t_gin), 2),
            "ib_ring_gbps": round(bw(t_ib_ring), 2),
            "ib_bcast_gbps": round(bw(t_ib_bcast), 2),
            "ib_ring_vs_nccl_pct": round(100.0 * bw(t_ib_ring) / bw(t_nccl), 1),
            "ib_bcast_vs_nccl_pct": round(100.0 * bw(t_ib_bcast) / bw(t_nccl), 1),
        }
        _rank0_print(
            rank,
            f"  [BENCH AG {mib:3d}MiB IDLE] NCCL={bw(t_nccl):6.1f} GB/s | "
            f"gin_cord={bw(t_gin):6.1f} ({100*bw(t_gin)/bw(t_nccl):5.1f}%) | "
            f"ib_ring={bw(t_ib_ring):6.1f} ({100*bw(t_ib_ring)/bw(t_nccl):5.1f}%) | "
            f"ib_bcast={bw(t_ib_bcast):6.1f} ({100*bw(t_ib_bcast)/bw(t_nccl):5.1f}%)",
        )

    # AG under FULL SM contention (all SMs saturated!) — d2d_over_p2p=True eliminates DtoD too
    sm_load = SMLoad()
    load_stream = torch.cuda.Stream()
    origin_ev = torch.cuda.Event(enable_timing=True)
    chunk_elems = (64 << 20) // (world_size * 2)
    x = torch.randn((chunk_elems,), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((world_size * chunk_elems,), dtype=torch.bfloat16, device="cuda")

    def _bench_loaded(fn) -> float:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        times = []
        for _ in range(8):
            dist.barrier()
            sm_load.launch(load_stream, 20.0, origin_ev)
            origin_ev.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            load_stream.synchronize()
            times.append(start.elapsed_time(end))
        times.sort()
        return times[len(times) // 2]

    t_gin_loaded = _bench_loaded(lambda: ag_gin_p2p.all_gather([x], out=[out]))
    t_ib_loaded = _bench_loaded(lambda: ag_ib_p2p.all_gather([x], out=[out]))
    results["ag"]["64MiB_full_sm_load_ms"] = {
        "gin_cord_p2p_ms": round(t_gin_loaded, 3),
        "ib_verbs_p2p_ms": round(t_ib_loaded, 3),
        "speedup": round(t_gin_loaded / max(t_ib_loaded, 1e-6), 2),
    }
    _rank0_print(
        rank,
        f"  [BENCH AG 64MiB FULL-SM-LOAD] gin_cord(p2p)={t_gin_loaded:.3f} ms vs "
        f"ib_verbs(p2p)={t_ib_loaded:.3f} ms ({t_gin_loaded / max(t_ib_loaded, 1e-6):.2f}x faster under SM saturation!)",
    )

    ag_ib_ring.destroy()
    ag_ib_bcast.destroy()
    ag_ib_p2p.destroy()
    ag_gin_ring.destroy()
    ag_gin_p2p.destroy()
    del ag_ib_ring, ag_ib_bcast, ag_ib_p2p, ag_gin_ring, ag_gin_p2p
    torch.cuda.empty_cache()

    # Now SG 0SM ib_verbs vs gin_cord
    sg_cfg_ib = SGComm.get_recommended_config(local_world_size, world_size, num_sms=0)
    sg_cfg_ib.sg_zero_sm = SGZeroSMConfig(use_graph=True, d2d_over_p2p=False, rdma_backend="ib_verbs")
    sg_cfg_ib_p2p = SGComm.get_recommended_config(local_world_size, world_size, num_sms=0)
    sg_cfg_ib_p2p.sg_zero_sm = SGZeroSMConfig(use_graph=True, d2d_over_p2p=True, rdma_backend="ib_verbs")
    sg_cfg_gin = SGComm.get_recommended_config(local_world_size, world_size, num_sms=0)
    sg_cfg_gin.sg_zero_sm = SGZeroSMConfig(use_graph=True, d2d_over_p2p=False, rdma_backend="gin_cord")
    sg_cfg_gin_p2p = SGComm.get_recommended_config(local_world_size, world_size, num_sms=0)
    sg_cfg_gin_p2p.sg_zero_sm = SGZeroSMConfig(use_graph=True, d2d_over_p2p=True, rdma_backend="gin_cord")

    sg_ib = SGComm(group, local_world_size, config=sg_cfg_ib)
    sg_ib_p2p = SGComm(group, local_world_size, config=sg_cfg_ib_p2p)
    sg_gin = SGComm(group, local_world_size, config=sg_cfg_gin)
    sg_gin_p2p = SGComm(group, local_world_size, config=sg_cfg_gin_p2p)

    assert sg_ib.zero_sm_rdma_backend == "ib_verbs", f"Expected SG ib_verbs, got {sg_ib.zero_sm_rdma_backend}"
    assert sg_ib_p2p.zero_sm_rdma_backend == "ib_verbs"
    assert sg_gin.zero_sm_rdma_backend == "gin_cord"
    _rank0_print(rank, f"[PASS] SG backends: ib={sg_ib.zero_sm_rdma_backend}, gin={sg_gin.zero_sm_rdma_backend}")

    def _sg_ref(x: torch.Tensor, sdim: int, gdim: int) -> torch.Tensor:
        S, H, D = x.shape
        if sdim == 0 and gdim == 1:
            inp = x.contiguous().view(world_size, S // world_size, H, D)
            out = torch.empty_like(inp)
            dist.all_to_all_single(out, inp, group=group)
            return out.permute(1, 0, 2, 3).contiguous().view(S // world_size, H * world_size, D)
        else:
            inp = x.contiguous().view(S, world_size, H // world_size, D).permute(1, 0, 2, 3).contiguous()
            out = torch.empty_like(inp)
            dist.all_to_all_single(out, inp, group=group)
            return out.view(S * world_size, H // world_size, D)

    for label, comm in [("ib", sg_ib), ("ib_p2p", sg_ib_p2p), ("gin", sg_gin)]:
        for dtype in (torch.bfloat16, torch.float32):
            for sdim, gdim in ((0, 1), (1, 0)):
                S = 512 if sdim == 0 else 64
                H = 8 if sdim == 0 else 8 * world_size
                D = 128
                torch.manual_seed(200 + rank)
                x = torch.randn((S, H, D), dtype=dtype, device="cuda")
                ref = _sg_ref(x, sdim, gdim)
                outs, _ = comm.scatter_gather([x], scatter_dim=sdim, gather_dim=gdim)
                torch.cuda.synchronize()
                assert torch.equal(outs[0], ref), f"[rank {rank}] SG mismatch {label} {dtype} s{sdim}g{gdim}"
        _rank0_print(rank, f"  [PASS] SG correctness: {label} (BF16/FP32, s0g1 & s1g0)")

    # Profiler check on SG ib_verbs
    S64 = (64 << 20) // (2 * 8 * 128)
    x_sg = torch.randn((S64, 8, 128), dtype=torch.bfloat16, device="cuda")
    o_sg = torch.empty((S64 // world_size, 8 * world_size, 128), dtype=torch.bfloat16, device="cuda")
    sg_ib_kcnt, sg_ib_knames = _count_gpu_kernels(
        lambda: sg_ib.scatter_gather([x_sg], scatter_dim=0, gather_dim=1, out=[o_sg])
    )
    sg_gin_kcnt, sg_gin_knames = _count_gpu_kernels(
        lambda: sg_gin.scatter_gather([x_sg], scatter_dim=0, gather_dim=1, out=[o_sg])
    )
    results["profiler"]["sg_ib_verbs_kernels"] = {"count": sg_ib_kcnt, "names": sg_ib_knames}
    results["profiler"]["sg_gin_cord_kernels"] = {"count": sg_gin_kcnt, "names": sg_gin_knames}
    _rank0_print(
        rank,
        f"  [PROFILE] SG 64MiB GPU kernel count: ib_verbs={sg_ib_kcnt} ({sg_ib_knames}), "
        f"gin_cord={sg_gin_kcnt} ({sg_gin_knames})",
    )
    assert sg_ib_kcnt == 0, f"Expected 0 GPU kernels for SG ib_verbs, saw {sg_ib_kcnt}: {sg_ib_knames}"

    # SG idle benchmarks (16, 64, 256 MiB BF16, s0g1 and s1g0)
    for mib in (16, 64, 256):
        total_bytes = mib << 20
        D = 128
        H_small = 8
        S_big = total_bytes // (2 * H_small * D)
        S_big = (S_big // world_size) * world_size
        x_flat = torch.randn((S_big * H_small * D,), dtype=torch.bfloat16, device="cuda")
        o_flat = torch.empty_like(x_flat)
        actual_bytes = x_flat.numel() * 2
        algbw_bytes = actual_bytes * (world_size - 1) / world_size
        bw = lambda ms: (algbw_bytes / (ms * 1e-3)) / 1e9

        t_nccl = _time_ms(lambda: dist.all_to_all_single(o_flat, x_flat, group=group))
        x_s0g1 = x_flat.view(S_big, H_small, D)
        o_s0g1 = o_flat.view(S_big // world_size, H_small * world_size, D)
        t_gin_s0 = _time_ms(lambda: sg_gin.scatter_gather([x_s0g1], 0, 1, out=[o_s0g1]))
        t_ib_s0 = _time_ms(lambda: sg_ib.scatter_gather([x_s0g1], 0, 1, out=[o_s0g1]))

        x_s1g0 = x_flat.view(S_big // world_size, H_small * world_size, D)
        o_s1g0 = o_flat.view(S_big, H_small, D)
        t_gin_s1 = _time_ms(lambda: sg_gin.scatter_gather([x_s1g0], 1, 0, out=[o_s1g0]))
        t_ib_s1 = _time_ms(lambda: sg_ib.scatter_gather([x_s1g0], 1, 0, out=[o_s1g0]))

        results["sg"][f"{mib}MiB_idle"] = {
            "nccl_gbps": round(bw(t_nccl), 2),
            "gin_s0g1_gbps": round(bw(t_gin_s0), 2),
            "ib_s0g1_gbps": round(bw(t_ib_s0), 2),
            "ib_s0g1_vs_nccl_pct": round(100.0 * bw(t_ib_s0) / bw(t_nccl), 1),
            "gin_s1g0_gbps": round(bw(t_gin_s1), 2),
            "ib_s1g0_gbps": round(bw(t_ib_s1), 2),
            "ib_s1g0_vs_nccl_pct": round(100.0 * bw(t_ib_s1) / bw(t_nccl), 1),
        }
        _rank0_print(
            rank,
            f"  [BENCH SG {mib:3d}MiB IDLE] NCCL={bw(t_nccl):6.1f} GB/s | "
            f"s0g1: gin={bw(t_gin_s0):6.1f} ib={bw(t_ib_s0):6.1f} ({100*bw(t_ib_s0)/bw(t_nccl):5.1f}%) | "
            f"s1g0: gin={bw(t_gin_s1):6.1f} ib={bw(t_ib_s1):6.1f} ({100*bw(t_ib_s1)/bw(t_nccl):5.1f}%)",
        )

    # SG 64MiB under FULL SM saturation
    t_sg_gin_loaded = _bench_loaded(lambda: sg_gin_p2p.scatter_gather([x_sg], 0, 1, out=[o_sg]))
    t_sg_ib_loaded = _bench_loaded(lambda: sg_ib_p2p.scatter_gather([x_sg], 0, 1, out=[o_sg]))
    results["sg"]["64MiB_full_sm_load_ms"] = {
        "gin_cord_p2p_ms": round(t_sg_gin_loaded, 3),
        "ib_verbs_p2p_ms": round(t_sg_ib_loaded, 3),
        "speedup": round(t_sg_gin_loaded / max(t_sg_ib_loaded, 1e-6), 2),
    }
    _rank0_print(
        rank,
        f"  [BENCH SG 64MiB FULL-SM-LOAD] gin_cord(p2p)={t_sg_gin_loaded:.3f} ms vs "
        f"ib_verbs(p2p)={t_sg_ib_loaded:.3f} ms ({t_sg_gin_loaded / max(t_sg_ib_loaded, 1e-6):.2f}x faster under SM saturation!)",
    )

    sg_ib.destroy()
    sg_ib_p2p.destroy()
    sg_gin.destroy()
    sg_gin_p2p.destroy()
    del sg_ib, sg_ib_p2p, sg_gin, sg_gin_p2p
    torch.cuda.empty_cache()
    return results


def run_task2_multinode_p2p_override(group, rank: int, world_size: int, local_world_size: int) -> dict:
    _rank0_print(rank, "\n================ TASK 2: MULTI-NODE p2p_domain_size OVERRIDE ================")
    results = {}
    for p2p in (1, 2, 4):
        if local_world_size % p2p != 0:
            continue
        # Test AG-0SM ib_verbs & SG-0SM ib_verbs with overridden p2p_domain_size
        ag_cfg = AGComm.get_recommended_config(p2p, world_size, num_sms=0)
        ag_cfg.p2p_domain_size = p2p
        ag_cfg.ag_zero_sm = AGZeroSMConfig(use_ring=True, use_graph=False, rdma_backend="ib_verbs")
        ag = AGComm(group, local_world_size, config=ag_cfg)
        assert ag.p2p_domain_size == p2p
        assert ag.num_p2p_domains == world_size // p2p
        assert ag.zero_sm_rdma_backend == "ib_verbs"

        x = torch.full((1024 * 256,), float(rank + 1), dtype=torch.bfloat16, device="cuda")
        ref = torch.empty((world_size * x.numel(),), dtype=torch.bfloat16, device="cuda")
        dist.all_gather_into_tensor(ref, x, group=group)
        out = torch.empty_like(ref)
        ag.all_gather([x], out=[out])
        torch.cuda.synchronize()
        assert torch.equal(out, ref), f"Task2 multi-node AG-0SM-ib mismatch p2p={p2p}"
        ag.destroy()

        sg_cfg = SGComm.get_recommended_config(p2p, world_size, num_sms=0)
        sg_cfg.p2p_domain_size = p2p
        sg_cfg.sg_zero_sm = SGZeroSMConfig(use_graph=False, rdma_backend="ib_verbs")
        sg = SGComm(group, local_world_size, config=sg_cfg)
        assert sg.p2p_domain_size == p2p
        assert sg.num_p2p_domains == world_size // p2p
        assert sg.zero_sm_rdma_backend == "ib_verbs"
        S, H, D = 64 * world_size, 8, 64
        xs = torch.randn((S, H, D), dtype=torch.bfloat16, device="cuda")
        inp = xs.view(world_size, S // world_size, H, D)
        ref_sg = torch.empty_like(inp)
        dist.all_to_all_single(ref_sg, inp, group=group)
        ref_sg = ref_sg.permute(1, 0, 2, 3).contiguous().view(S // world_size, H * world_size, D)
        outs, _ = sg.scatter_gather([xs], 0, 1)
        torch.cuda.synchronize()
        assert torch.equal(outs[0], ref_sg), f"Task2 multi-node SG-0SM-ib mismatch p2p={p2p}"
        sg.destroy()

        pp_cfg = CommConfig(slot_unroll=64, nvl_ring_size=4, rdma_ring_size=4, num_sms=0, p2p_domain_size=p2p)
        pp = PPComm(group, local_world_size, config=pp_cfg)
        assert pp.p2p_domain_size == p2p
        assert pp.num_p2p_domains == world_size // p2p
        pp.destroy()

        results[f"p2p_{p2p}"] = {"domains": world_size // p2p, "status": "PASS"}
        _rank0_print(
            rank,
            f"  [PASS] Multi-node p2p_domain_size={p2p} (domains={world_size // p2p}): "
            f"AG-0SM(ib_verbs), SG-0SM(ib_verbs), PPComm",
        )
    return results


def run_task3_multinode_pp_rl(group, rank: int, world_size: int, local_world_size: int) -> dict:
    _rank0_print(rank, "\n================ TASK 3: MULTI-NODE PPComm & RL RESHARDING ================")
    assert world_size == 8 and local_world_size == 4
    results = {}

    cfg = CommConfig(slot_unroll=64, nvl_ring_size=4, rdma_ring_size=4, num_sms=0)
    pp = PPComm(group, local_world_size, config=cfg)
    _rank0_print(
        rank,
        f"  PPComm initialized: p2p_domain_size={pp.p2p_domain_size}, "
        f"num_p2p_domains={pp.num_p2p_domains}, inter_backend={pp.inter_backend_name()}",
    )

    try:
        # 1. Cross-node 1F1B ring across all 8 ranks (mixes intra-node 0SM CE P2P + inter-node RDMA)
        n_elems = (32 << 20) // 2
        nxt = (rank + 1) % world_size
        prv = (rank - 1) % world_size
        s_fwd = torch.full((n_elems,), float(rank + 1), dtype=torch.bfloat16, device="cuda")
        s_bwd = torch.full((n_elems,), float(-(rank + 1)), dtype=torch.bfloat16, device="cuda")
        r_prv = torch.zeros_like(s_fwd)
        r_nxt = torch.zeros_like(s_bwd)
        pp.batch_isend_irecv([
            P2POp("send", s_fwd, nxt),
            P2POp("recv", r_prv, prv),
            P2POp("send", s_bwd, prv),
            P2POp("recv", r_nxt, nxt),
        ])
        torch.cuda.synchronize()
        assert torch.all(r_prv == float(prv + 1)) and torch.all(r_nxt == float(-(nxt + 1)))
        _rank0_print(rank, "  [PASS] Multi-node 8-rank 1F1B bidirectional ring (32 MiB/dir, intra+inter)")

        # 1b. Explicit ONE-SIDED inter-node PP send test:
        #     Sender (node 0: ranks 0..3) sends a tensor that fits inside peer's
        #     rdma_ring * slot_bytes buffer to rank+4 on node 1, synchronizes GPU,
        #     overwrites its source buffer with zeros, and hits dist.barrier() BEFORE
        #     node 1 (ranks 4..7) has even called pp.recv()!
        onesided_bytes = 2 * 1024 * 1024  # 2 MiB <= 4 * 1 MiB (slot_unroll=64, rdma_ring=4)
        onesided_elems = onesided_bytes // 2
        if rank < 4:
            dst_peer = rank + 4
            torch.manual_seed(4242 + rank)
            src_os = torch.randn((onesided_elems,), dtype=torch.bfloat16, device="cuda")
            pp.send(src_os, dst_peer)
            torch.cuda.synchronize()
            # Mutate/destroy source buffer BEFORE receiver has even called pp.recv()!
            src_os.zero_()
            torch.cuda.synchronize()
        dist.barrier()
        if rank >= 4:
            src_peer = rank - 4
            torch.manual_seed(4242 + src_peer)
            exp_os = torch.randn((onesided_elems,), dtype=torch.bfloat16, device="cuda")
            recv_os = torch.zeros((onesided_elems,), dtype=torch.bfloat16, device="cuda")
            pp.recv(recv_os, src_peer)
            torch.cuda.synchronize()
            assert torch.equal(recv_os, exp_os), f"[rank {rank}] One-sided inter-node PP send/recv mismatch!"
        dist.barrier()
        _rank0_print(rank, "  [PASS] Multi-node ONE-SIDED inter-node PP send (sender synced & zeroed src before receiver called recv)")

        # 2. Disjoint Train(node 0: PP=2, FSDP=2) -> Infer(node 1: PP=1, TP=4)
        src_s1 = ParallelStrategy(pp=2, fsdp=2, tp=1, start_rank=0)
        dst_s1 = ParallelStrategy(pp=1, tp=4, start_rank=4)
        specs1 = [
            ParamReshardSpec(
                name="layer0.qkv",
                global_shape=(512, 256),
                dtype=torch.bfloat16,
                src_placements={"fsdp": Shard(0)},
                dst_placements={"tp": Shard(0)},
                src_pp_stage=0,
                dst_pp_stage=0,
            ),
            ParamReshardSpec(
                name="layer1.out_proj",
                global_shape=(256, 512),
                dtype=torch.bfloat16,
                src_placements={"fsdp": Shard(0)},
                dst_placements={"tp": Shard(1)},
                src_pp_stage=1,
                dst_pp_stage=0,
            ),
        ]
        plan1 = pp.plan_reshard(specs1, src_s1, dst_s1, load_balance="node_aware")
        torch.manual_seed(777)
        full_tensors = {sp.name: torch.randn(sp.global_shape, dtype=sp.dtype, device="cuda") for sp in specs1}
        s_map, r_map = {}, {}
        for sp in specs1:
            sb = _global_box_for_rank(rank, sp, src_s1, "src")
            db = _global_box_for_rank(rank, sp, dst_s1, "dst")
            if sb is not None:
                s_map[sp.name] = full_tensors[sp.name][sb[0][0]:sb[1][0], sb[0][1]:sb[1][1]].contiguous()
            if db is not None:
                r_map[sp.name] = torch.zeros(plan1.expected_dst_shape(sp.name), dtype=sp.dtype, device="cuda")
        pp.reshard(plan1, send_tensors=s_map, recv_tensors=r_map)
        torch.cuda.synchronize()
        for sp in specs1:
            db = _global_box_for_rank(rank, sp, dst_s1, "dst")
            if db is not None:
                exp = full_tensors[sp.name][db[0][0]:db[1][0], db[0][1]:db[1][1]].contiguous()
                assert torch.equal(r_map[sp.name], exp), f"[rank {rank}] Disjoint PP+FSDP->TP mismatch on {sp.name}"
        _rank0_print(rank, "  [PASS] Disjoint Train(PP=2,FSDP=2) -> Infer(PP=1,TP=4) fused multi-param reshard")

        # 3. Disjoint 3D MoE Expert weights: Train(EP=2, TP=2) -> Infer(EP=4, TP=1)
        src_moe = ParallelStrategy(ep=2, tp=2, start_rank=0)
        dst_moe = ParallelStrategy(ep=4, tp=1, start_rank=4)
        spec_moe = ParamReshardSpec(
            name="moe.experts.w1",
            global_shape=(16, 256, 128),
            dtype=torch.bfloat16,
            src_placements={"ep": Shard(0), "tp": Shard(1)},
            dst_placements={"ep": Shard(0)},
        )
        plan_moe = pp.plan_reshard(spec_moe, src_moe, dst_moe, load_balance="node_aware")
        torch.manual_seed(888)
        full_moe = torch.randn(spec_moe.global_shape, dtype=torch.bfloat16, device="cuda")
        sb = _global_box_for_rank(rank, spec_moe, src_moe, "src")
        db = _global_box_for_rank(rank, spec_moe, dst_moe, "dst")
        s_map = {"moe.experts.w1": full_moe[sb[0][0]:sb[1][0], sb[0][1]:sb[1][1], sb[0][2]:sb[1][2]].contiguous()} if sb else {}
        r_map = {"moe.experts.w1": torch.zeros(plan_moe.expected_dst_shape("moe.experts.w1"), dtype=torch.bfloat16, device="cuda")} if db else {}
        pp.reshard(plan_moe, send_tensors=s_map, recv_tensors=r_map)
        torch.cuda.synchronize()
        if db is not None:
            exp = full_moe[db[0][0]:db[1][0], db[0][1]:db[1][1], db[0][2]:db[1][2]].contiguous()
            assert torch.equal(r_map["moe.experts.w1"], exp), f"[rank {rank}] 3D MoE EP+TP reshard mismatch"
        _rank0_print(rank, "  [PASS] Disjoint 3D MoE Train(EP=2,TP=2) -> Infer(EP=4,TP=1) reshard")

        # 4. Colocated 8-rank: Train(PP=2, FSDP=2, TP=2) -> Infer(PP=1, TP=4, DP=2)
        src_col = ParallelStrategy(pp=2, fsdp=2, tp=2, start_rank=0)
        dst_col = ParallelStrategy(pp=1, dp=2, tp=4, start_rank=0)
        spec_col = ParamReshardSpec(
            name="coloc.w",
            global_shape=(512, 256),
            dtype=torch.bfloat16,
            src_placements={"fsdp": Shard(0), "tp": Shard(0)},
            dst_placements={"tp": Shard(0)},
            src_pp_stage=0,
            dst_pp_stage=0,
        )
        plan_col = pp.plan_reshard(spec_col, src_col, dst_col, load_balance="node_aware")
        torch.manual_seed(999)
        full_col = torch.randn(spec_col.global_shape, dtype=torch.bfloat16, device="cuda")
        sb = _global_box_for_rank(rank, spec_col, src_col, "src")
        db = _global_box_for_rank(rank, spec_col, dst_col, "dst")
        s_map = {"coloc.w": full_col[sb[0][0]:sb[1][0], sb[0][1]:sb[1][1]].contiguous()} if sb else {}
        r_map = {"coloc.w": torch.zeros(plan_col.expected_dst_shape("coloc.w"), dtype=torch.bfloat16, device="cuda")} if db else {}
        pp.reshard(plan_col, send_tensors=s_map, recv_tensors=r_map)
        torch.cuda.synchronize()
        if db is not None:
            exp = full_col[db[0][0]:db[1][0], db[0][1]:db[1][1]].contiguous()
            assert torch.equal(r_map["coloc.w"], exp), f"[rank {rank}] Colocated 8-rank reshard mismatch"
        _rank0_print(rank, "  [PASS] Colocated 8-rank Train(PP=2,FSDP=2,TP=2) -> Infer(PP=1,TP=4,DP=2) repeated Shard(0)")

        # 5. Benchmark NODE_AWARE vs UNIFORM on Disjoint Train(TP=2, DP=2, node 0) -> Infer(TP=1, DP=4, node 1)
        #    With NODE_AWARE, node 0 sends only 1 copy of the weight across IB (to leader on node 1),
        #    and node 1 broadcasts to the other 3 replicas over 900 GB/s NVLink (4x less IB RDMA traffic!).
        src_lb = ParallelStrategy(dp=2, tp=2, start_rank=0)
        dst_lb = ParallelStrategy(dp=4, tp=1, start_rank=4)
        for mib in (64, 256):
            rows = (mib << 20) // (2 * 4096)
            spec_lb = ParamReshardSpec(
                name="big_w",
                global_shape=(rows, 4096),
                dtype=torch.bfloat16,
                src_placements={"tp": Shard(0)},
                dst_placements={},
            )
            plan_unif = pp.plan_reshard(spec_lb, src_lb, dst_lb, load_balance="uniform")
            plan_node = pp.plan_reshard(spec_lb, src_lb, dst_lb, load_balance="node_aware")

            sb = _global_box_for_rank(rank, spec_lb, src_lb, "src")
            db = _global_box_for_rank(rank, spec_lb, dst_lb, "dst")
            # Build identical replica shards across dp=0 (ranks 0,1) and dp=1 (ranks 2,3)
            # from the same global tensor slice so UNIFORM and NODE_AWARE must be bit-exact.
            if sb is not None:
                torch.manual_seed(1234 + sb[0][0])
                s_t = torch.randn((rows // 2, 4096), dtype=torch.bfloat16, device="cuda")
            else:
                s_t = None
            r_u = torch.zeros((rows, 4096), dtype=torch.bfloat16, device="cuda") if db else None
            r_n = torch.zeros((rows, 4096), dtype=torch.bfloat16, device="cuda") if db else None
            s_map = {"big_w": s_t} if s_t is not None else {}

            # Verify identical outputs between UNIFORM and NODE_AWARE
            pp.reshard(plan_unif, send_tensors=s_map, recv_tensors={"big_w": r_u} if db else {})
            pp.reshard(plan_node, send_tensors=s_map, recv_tensors={"big_w": r_n} if db else {})
            torch.cuda.synchronize()
            if db is not None:
                assert torch.equal(r_u, r_n), f"[rank {rank}] NODE_AWARE != UNIFORM mismatch at {mib}MiB"

            t_unif = _time_ms(
                lambda: pp.reshard(plan_unif, send_tensors=s_map, recv_tensors={"big_w": r_u} if db else {}),
                warmup=3,
                iters=10,
            )
            t_node = _time_ms(
                lambda: pp.reshard(plan_node, send_tensors=s_map, recv_tensors={"big_w": r_n} if db else {}),
                warmup=3,
                iters=10,
            )
            # Effective aggregate weight delivery bandwidth (4 replicas * mib MiB delivered)
            total_delivered_bytes = 4 * (mib << 20)
            bw_u = (total_delivered_bytes / (t_unif * 1e-3)) / 1e9
            bw_n = (total_delivered_bytes / (t_node * 1e-3)) / 1e9
            results[f"rl_reshard_{mib}MiB"] = {
                "uniform_ms": round(t_unif, 3),
                "node_aware_ms": round(t_node, 3),
                "speedup": round(t_unif / max(t_node, 1e-6), 2),
                "uniform_agg_gbps": round(bw_u, 2),
                "node_aware_agg_gbps": round(bw_n, 2),
            }
            _rank0_print(
                rank,
                f"  [BENCH RL RESHARD {mib:3d}MiB x4 replicas] UNIFORM={t_unif:.2f}ms ({bw_u:.1f} GB/s agg) vs "
                f"NODE_AWARE={t_node:.2f}ms ({bw_n:.1f} GB/s agg) -> {t_unif / max(t_node, 1e-6):.2f}x speedup!",
            )
    finally:
        pp.destroy()
    return results


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank % 4))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 4))
    torch.cuda.set_device(local_rank)
    group = dist.group.WORLD

    _rank0_print(
        rank,
        f"Running Task 1/2/3 multi-node suite: world_size={world_size}, local_world_size={local_world_size}, "
        f"device={torch.cuda.get_device_name(local_rank)}, NCCL_MNNVL_ENABLE={os.environ.get('NCCL_MNNVL_ENABLE')}",
    )

    out = {
        "task1": run_task1_true_0sm(group, rank, world_size, local_world_size),
        "task2": run_task2_multinode_p2p_override(group, rank, world_size, local_world_size),
        "task3": run_task3_multinode_pp_rl(group, rank, world_size, local_world_size),
    }
    if rank == 0:
        out_path = os.environ.get("PACE_BENCH_OUT", "/tmp/pace_t123_multinode_results.json")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nALL_MULTINODE_TESTS_PASS (saved {out_path})", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
