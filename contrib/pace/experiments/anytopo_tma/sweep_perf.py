#!/usr/bin/env python3
"""Systematic parameter sweep for SM TMA collectives (AG, RS, SG, PP) vs pure NCCL."""
import argparse
import os
import torch
import torch.distributed as dist

import pace
from pace.ag import AGComm
from pace.rs import RSComm
from pace.sg import SGComm
from pace.pp import PPComm, P2POp
from pace.utils import CommConfig


def _r0(rank, msg):
    if rank == 0:
        print(msg, flush=True)


def _bench_ms(fn, warmup=5, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def _gbs(nbytes, ms):
    return (nbytes / 1e9) / (ms / 1e3)


def sweep_pp(group, rank, world_size, local_world_size, p2p_domain_size):
    _r0(rank, f"\n=== SWEEP PP 1F1B (world={world_size}, local={local_world_size}, p2p={p2p_domain_size}, QPs={os.environ.get('PACE_IB_QPS_PER_PEER','1')}, flush={os.environ.get('PACE_IB_GDR_FLUSH','1')}) ===")
    nxt = (rank + 1) % world_size
    prv = (rank - 1 + world_size) % world_size
    sizes = [16, 64, 256]
    nccl_bws = {}
    for mb in sizes:
        nb = mb * 1024 * 1024
        sf = torch.randn((nb // 2,), dtype=torch.bfloat16, device="cuda")
        sb = torch.randn((nb // 2,), dtype=torch.bfloat16, device="cuda")
        rp = torch.empty_like(sf)
        rn = torch.empty_like(sb)
        def _nccl():
            reqs = dist.batch_isend_irecv([
                dist.P2POp(dist.isend, sf, nxt, group=group),
                dist.P2POp(dist.irecv, rp, prv, group=group),
                dist.P2POp(dist.isend, sb, prv, group=group),
                dist.P2POp(dist.irecv, rn, nxt, group=group),
            ])
            for r in reqs:
                r.wait()
        nccl_bws[mb] = _gbs(2 * nb, _bench_ms(_nccl))
    _r0(rank, f"  NCCL baseline: " + " | ".join(f"{mb}M={nccl_bws[mb]:.1f}" for mb in sizes) + " GB/s")

    if world_size == local_world_size and p2p_domain_size == 0:
        configs = [
            (32, 256, 4, 4),
            (64, 256, 4, 4),
            (64, 512, 4, 4),
            (64, 512, 8, 4),
            (64, 1024, 4, 4),
            (96, 512, 4, 4),
            (128, 1024, 4, 4),
        ]
    else:
        configs = [
            (32, 64, 4, 4),
            (32, 128, 4, 4),
            (32, 128, 4, 8),
            (32, 256, 4, 4),
            (32, 256, 4, 8),
            (64, 128, 4, 8),
            (64, 256, 4, 8),
            (64, 512, 4, 4),
        ]
    for sms, unroll, nvl_r, rdma_r in configs:
        cfg = CommConfig(
            slot_unroll=unroll,
            nvl_ring_size=nvl_r,
            rdma_ring_size=rdma_r,
            num_sms=sms,
            kernel_backend="tma",
            p2p_domain_size=p2p_domain_size,
        )
        pp = PPComm(group, local_world_size, config=cfg)
        parts = []
        for mb in sizes:
            nb = mb * 1024 * 1024
            sf = torch.randn((nb // 2,), dtype=torch.bfloat16, device="cuda")
            sb = torch.randn((nb // 2,), dtype=torch.bfloat16, device="cuda")
            rp = torch.empty_like(sf)
            rn = torch.empty_like(sb)
            ms = _bench_ms(lambda: pp.batch_isend_irecv([
                P2POp("send", sf, nxt),
                P2POp("recv", rp, prv),
                P2POp("send", sb, prv),
                P2POp("recv", rn, nxt),
            ]))
            bw = _gbs(2 * nb, ms)
            parts.append(f"{mb}M={bw:5.1f}({100*bw/nccl_bws[mb]:5.1f}%)")
        _r0(rank, f"  sms={sms:3d} unroll={unroll:4d} nvl_r={nvl_r} rdma_r={rdma_r} | " + " | ".join(parts))
        pp.destroy()
        dist.barrier()


def sweep_sg(group, rank, world_size, local_world_size, p2p_domain_size):
    _r0(rank, f"\n=== SWEEP SG 3D-TMA (world={world_size}, local={local_world_size}, p2p={p2p_domain_size}) ===")
    sizes = [16, 64, 256]
    D = 128
    H = 8
    nccl_bws = {}
    for mb in sizes:
        S = (mb * 1024 * 1024 // 2) // (H * D)
        S = (S // world_size) * world_size
        x = torch.randn((S, H, D), dtype=torch.bfloat16, device="cuda")
        out_n = torch.empty_like(x)
        ms = _bench_ms(lambda: dist.all_to_all_single(out_n, x, group=group))
        nccl_bws[mb] = _gbs(x.numel() * 2, ms)
    _r0(rank, "  NCCL baseline: " + " | ".join(f"{mb}M={nccl_bws[mb]:.1f}" for mb in sizes) + " GB/s")

    configs = [
        (8, 4, 4, 4),
        (8, 8, 4, 4),
        (16, 4, 4, 4),
        (16, 8, 4, 4),
        (16, 16, 4, 4),
        (32, 4, 4, 4),
        (32, 8, 4, 4),
        (64, 4, 4, 4),
        (64, 8, 4, 4),
    ]
    for sms, unroll, nvl_r, rdma_r in configs:
        cfg = CommConfig(
            slot_unroll=unroll,
            nvl_ring_size=nvl_r,
            rdma_ring_size=rdma_r,
            num_sms=sms,
            kernel_backend="tma",
            p2p_domain_size=p2p_domain_size,
        )
        sg = SGComm(group, local_world_size, config=cfg)
        parts = []
        for mb in sizes:
            S = (mb * 1024 * 1024 // 2) // (H * D)
            S = (S // world_size) * world_size
            x = torch.randn((S, H, D), dtype=torch.bfloat16, device="cuda")
            out_s = torch.empty((S // world_size, H * world_size, D), dtype=torch.bfloat16, device="cuda")
            ms = _bench_ms(lambda: sg.scatter_gather([x], 0, 1, out=[out_s]))
            bw = _gbs(x.numel() * 2, ms)
            parts.append(f"{mb}M={bw:5.1f}({100*bw/nccl_bws[mb]:5.1f}%)")
        _r0(rank, f"  sms={sms:2d} unroll={unroll:2d} nvl_r={nvl_r} rdma_r={rdma_r} | " + " | ".join(parts))
        sg.destroy()
        dist.barrier()


def sweep_ag_rs(group, rank, world_size, local_world_size, p2p_domain_size):
    _r0(rank, f"\n=== SWEEP AG & RS TMA (world={world_size}, local={local_world_size}, p2p={p2p_domain_size}) ===")
    sizes = [16, 64, 256]
    ag_nccl, rs_nccl = {}, {}
    for mb in sizes:
        tot = mb * 1024 * 1024
        # AG
        a_in = torch.randn((tot // 2 // world_size,), dtype=torch.bfloat16, device="cuda")
        a_out = torch.empty((tot // 2,), dtype=torch.bfloat16, device="cuda")
        ag_nccl[mb] = _gbs(tot, _bench_ms(lambda: dist.all_gather_into_tensor(a_out, a_in, group=group)))
        # RS
        r_in = torch.randn((tot // 2,), dtype=torch.bfloat16, device="cuda")
        r_out = torch.empty((tot // 2 // world_size,), dtype=torch.bfloat16, device="cuda")
        rs_nccl[mb] = _gbs(tot, _bench_ms(lambda: dist.reduce_scatter_tensor(r_out, r_in, group=group)))
    _r0(rank, "  AG NCCL: " + " | ".join(f"{mb}M={ag_nccl[mb]:.1f}" for mb in sizes) + " GB/s")
    _r0(rank, "  RS NCCL: " + " | ".join(f"{mb}M={rs_nccl[mb]:.1f}" for mb in sizes) + " GB/s")

    # AG sweep
    ag_configs = [
        (8, 8, 4), (8, 16, 4), (16, 4, 4), (16, 8, 4), (16, 16, 4),
        (32, 4, 4), (32, 8, 4), (32, 16, 4),
        (64, 2, 4), (64, 2, 8), (64, 4, 4), (64, 4, 8), (64, 8, 4), (64, 16, 4),
    ]
    for sms, unroll, ring in ag_configs:
        cfg = CommConfig(
            slot_unroll=unroll, nvl_ring_size=ring, rdma_ring_size=ring,
            num_sms=sms, kernel_backend="tma", p2p_domain_size=p2p_domain_size,
        )
        ag = AGComm(group, local_world_size, config=cfg)
        parts = []
        for mb in sizes:
            tot = mb * 1024 * 1024
            a_in = torch.randn((tot // 2 // world_size,), dtype=torch.bfloat16, device="cuda")
            a_out = torch.empty((tot // 2,), dtype=torch.bfloat16, device="cuda")
            bw = _gbs(tot, _bench_ms(lambda: ag.all_gather(a_in, out=a_out)))
            parts.append(f"{mb}M={bw:5.1f}({100*bw/ag_nccl[mb]:5.1f}%)")
        _r0(rank, f"  AG sms={sms:2d} unroll={unroll:2d} ring={ring} | " + " | ".join(parts))
        ag.destroy()
        dist.barrier()

    # RS sweep
    rs_configs = [
        (8, 8, 4, 4, True),
        (8, 16, 4, 4, True),
        (16, 4, 4, 4, True),
        (16, 8, 4, 4, True),
        (16, 16, 4, 4, True),
        (32, 4, 4, 4, True),
        (32, 8, 4, 4, True),
        (64, 2, 4, 4, True),
        (64, 2, 8, 8, True),
        (64, 4, 4, 4, True),
        (64, 4, 8, 8, True),
        (64, 8, 4, 4, True),
    ]
    for sms, unroll, nvl_r, rdma_r, uwg in rs_configs:
        cfg = CommConfig(
            slot_unroll=unroll, nvl_ring_size=nvl_r, rdma_ring_size=rdma_r,
            num_sms=sms, use_wg=uwg, kernel_backend="tma", p2p_domain_size=p2p_domain_size,
        )
        rs = RSComm(group, local_world_size, config=cfg)
        parts = []
        for mb in sizes:
            tot = mb * 1024 * 1024
            r_in = torch.randn((tot // 2,), dtype=torch.bfloat16, device="cuda")
            r_out = torch.empty((tot // 2 // world_size,), dtype=torch.bfloat16, device="cuda")
            bw = _gbs(tot, _bench_ms(lambda: rs.reduce_scatter([r_in], out=r_out, out_dtype=torch.bfloat16)))
            parts.append(f"{mb}M={bw:5.1f}({100*bw/rs_nccl[mb]:5.1f}%)")
        _r0(rank, f"  RS sms={sms:2d} unroll={unroll:2d} r={nvl_r}/{rdma_r} wg={int(uwg)} | " + " | ".join(parts))
        rs.destroy()
        dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p2p-domain-size", type=int, default=0)
    parser.add_argument("--ops", type=str, default="pp,sg,ag_rs")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    group = dist.group.WORLD
    ops = set(args.ops.split(","))

    if "pp" in ops:
        sweep_pp(group, rank, world_size, local_world_size, args.p2p_domain_size)
    if "sg" in ops:
        sweep_sg(group, rank, world_size, local_world_size, args.p2p_domain_size)
    if "ag_rs" in ops:
        sweep_ag_rs(group, rank, world_size, local_world_size, args.p2p_domain_size)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
