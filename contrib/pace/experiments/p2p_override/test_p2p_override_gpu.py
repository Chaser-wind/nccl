#!/usr/bin/env python3
"""Multi-GPU functional verification for PACE p2p_domain_size override.

Run with torchrun on 2, 4, or 8 GPUs (single-node or multi-node):
    NCCL_CROSS_NIC=1 torchrun --nproc_per_node=8 \\
        contrib/pace/experiments/p2p_override/test_p2p_override_gpu.py

Or with NCCL_LSA_TEAM_SIZE matching the override:
    NCCL_LSA_TEAM_SIZE=1 torchrun --nproc_per_node=8 \\
        contrib/pace/experiments/p2p_override/test_p2p_override_gpu.py --domains 1

Tests AG (TMA, ThreadCopy, 0SM), RS (TMA, ThreadCopy, FP32/BF16, SUM/AVG), and
SG (SM, 0SM) under p2p_domain_size=1 and divisor overrides (e.g., 2) against
torch.distributed reference outputs.
"""

import argparse
import os
import sys
import torch
import torch.distributed as dist

import pace
from pace import CommConfig, AGZeroSMConfig, SGZeroSMConfig
from pace.ag import AGComm
from pace.rs import RSComm
from pace.sg import SGComm


def _rank0_print(rank: int, msg: str):
    if rank == 0:
        print(msg, flush=True)


def verify_ag(group, local_world_size: int, p2p_dom: int, rank: int, world_size: int):
    # Test TMA, ThreadCopy, and 0SM (ring + broadcast + d2d_over_p2p guard)
    configs = [
        ("AG-TMA", CommConfig(slot_unroll=16, nvl_ring_size=4, rdma_ring_size=4, num_sms=8,
                              kernel_backend="tma", p2p_domain_size=p2p_dom)),
        ("AG-Thread", CommConfig(slot_unroll=16, nvl_ring_size=4, rdma_ring_size=4, num_sms=8,
                                 kernel_backend="thread", p2p_domain_size=p2p_dom)),
        ("AG-0SM-ring", CommConfig(slot_unroll=64, nvl_ring_size=4, rdma_ring_size=4, num_sms=0,
                                   ag_zero_sm=AGZeroSMConfig(use_ring=True, d2d_over_p2p=True),
                                   p2p_domain_size=p2p_dom)),
        ("AG-0SM-bcast", CommConfig(slot_unroll=64, nvl_ring_size=4, rdma_ring_size=4, num_sms=0,
                                    ag_zero_sm=AGZeroSMConfig(use_ring=False, d2d_over_p2p=False),
                                    p2p_domain_size=p2p_dom)),
    ]

    for name, cfg in configs:
        comm = AGComm(group, local_world_size, config=cfg)
        try:
            expected_dom = p2p_dom if p2p_dom > 0 else comm.nccl_lsa_team_size
            assert comm.p2p_domain_size == expected_dom, f"{name}: got p2p_domain_size={comm.p2p_domain_size}"
            assert comm.num_p2p_domains == world_size // expected_dom

            # Single-tensor BF16 & FP32 + multi-tensor
            for dtype, numel in [(torch.bfloat16, 131072), (torch.float32, 65536)]:
                x = torch.arange(numel, device="cuda", dtype=torch.float32) * 0.001 + rank * 10.0
                x = x.to(dtype).contiguous()
                ref = torch.empty(world_size * numel, device="cuda", dtype=dtype)
                dist.all_gather_into_tensor(ref, x, group=group)

                out, _ = comm.all_gather(x)
                torch.cuda.synchronize()
                torch.testing.assert_close(out, ref, rtol=0, atol=0)

            # Multi-tensor test
            xs = [
                (torch.full((4096,), float(rank + 1), device="cuda", dtype=torch.bfloat16)),
                (torch.full((8192,), float(rank + 10), device="cuda", dtype=torch.bfloat16)),
            ]
            out_m, _ = comm.all_gather(xs)
            torch.cuda.synchronize()
            gathered = comm.get_gathered_tensors(xs, out_m)
            for idx, t in enumerate(xs):
                ref = torch.empty(world_size * t.numel(), device="cuda", dtype=t.dtype)
                dist.all_gather_into_tensor(ref, t, group=group)
                torch.testing.assert_close(gathered[idx], ref, rtol=0, atol=0)

            _rank0_print(rank, f"  [PASS] {name} (p2p_domain_size={comm.p2p_domain_size}, domains={comm.num_p2p_domains})")
        finally:
            comm.destroy()


def verify_rs(group, local_world_size: int, p2p_dom: int, rank: int, world_size: int):
    configs = [
        ("RS-TMA", CommConfig(slot_unroll=16, nvl_ring_size=4, rdma_ring_size=4, num_sms=8,
                              use_wg=True, kernel_backend="tma", p2p_domain_size=p2p_dom)),
        ("RS-Thread", CommConfig(slot_unroll=16, nvl_ring_size=4, rdma_ring_size=4, num_sms=8,
                                 use_wg=True, kernel_backend="thread", p2p_domain_size=p2p_dom)),
    ]

    for name, cfg in configs:
        comm = RSComm(group, local_world_size, config=cfg)
        try:
            expected_dom = p2p_dom if p2p_dom > 0 else comm.nccl_lsa_team_size
            assert comm.p2p_domain_size == expected_dom
            assert comm.num_p2p_domains == world_size // expected_dom

            chunk_elems = 32768
            for in_dtype, out_dtype in [(torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16)]:
                for red_op in (dist.ReduceOp.SUM, dist.ReduceOp.AVG):
                    # Shape: (world_size, chunk_elems)
                    x = torch.empty((world_size, chunk_elems), device="cuda", dtype=in_dtype)
                    for r in range(world_size):
                        x[r].fill_(float(rank + 1) * 0.25 + float(r) * 0.125)
                    ref = torch.empty(chunk_elems, device="cuda", dtype=in_dtype)
                    dist.reduce_scatter_tensor(ref, x.reshape(-1), op=red_op, group=group)

                    out, _ = comm.reduce_scatter(x, red_op=red_op, out_dtype=out_dtype)
                    torch.cuda.synchronize()
                    tol = 1e-2 if out_dtype == torch.bfloat16 else 1e-4
                    torch.testing.assert_close(out[:chunk_elems].float(), ref.float(), rtol=tol, atol=tol)

            _rank0_print(rank, f"  [PASS] {name} (p2p_domain_size={comm.p2p_domain_size}, domains={comm.num_p2p_domains})")
        finally:
            comm.destroy()


def verify_sg(group, local_world_size: int, p2p_dom: int, rank: int, world_size: int):
    configs = [
        ("SG-SM", CommConfig(slot_unroll=16, nvl_ring_size=4, rdma_ring_size=4, num_sms=8,
                             kernel_backend="auto", p2p_domain_size=p2p_dom)),
        ("SG-0SM", CommConfig(slot_unroll=64, nvl_ring_size=4, rdma_ring_size=4, num_sms=0,
                              sg_zero_sm=SGZeroSMConfig(d2d_over_p2p=True),
                              p2p_domain_size=p2p_dom)),
    ]

    for name, cfg in configs:
        comm = SGComm(group, local_world_size, config=cfg)
        try:
            expected_dom = p2p_dom if p2p_dom > 0 else comm.nccl_lsa_team_size
            assert comm.p2p_domain_size == expected_dom
            assert comm.num_p2p_domains == world_size // expected_dom

            S_per_rank = 16
            H_per_rank = 4
            D = 64
            for scatter_dim, gather_dim in [(0, 1), (1, 0)]:
                if scatter_dim == 0:
                    x = torch.empty((S_per_rank * world_size, H_per_rank, D), device="cuda", dtype=torch.bfloat16)
                else:
                    x = torch.empty((S_per_rank, H_per_rank * world_size, D), device="cuda", dtype=torch.bfloat16)
                for r in range(world_size):
                    val = float(rank * 10 + r) * 0.125
                    if scatter_dim == 0:
                        x[r * S_per_rank:(r + 1) * S_per_rank].fill_(val)
                    else:
                        x[:, r * H_per_rank:(r + 1) * H_per_rank].fill_(val)

                # Ground truth via all_to_all
                if scatter_dim == 0:
                    send_chunks = [c.contiguous() for c in x.chunk(world_size, dim=0)]
                    recv_chunks = [torch.empty_like(c) for c in send_chunks]
                    dist.all_to_all(recv_chunks, send_chunks, group=group)
                    ref = torch.cat(recv_chunks, dim=1)
                else:
                    send_chunks = [c.contiguous() for c in x.chunk(world_size, dim=1)]
                    recv_chunks = [torch.empty_like(c) for c in send_chunks]
                    dist.all_to_all(recv_chunks, send_chunks, group=group)
                    ref = torch.cat(recv_chunks, dim=0)

                out, _ = comm.scatter_gather(x, scatter_dim=scatter_dim, gather_dim=gather_dim)
                torch.cuda.synchronize()
                torch.testing.assert_close(out, ref, rtol=0, atol=0)

            _rank0_print(rank, f"  [PASS] {name} (p2p_domain_size={comm.p2p_domain_size}, domains={comm.num_p2p_domains})")
        finally:
            comm.destroy()


def verify_env_var(group, local_world_size: int, rank: int, world_size: int):
    old = os.environ.get("PACE_P2P_DOMAIN_SIZE")
    os.environ["PACE_P2P_DOMAIN_SIZE"] = "1"
    try:
        comm = AGComm(group, local_world_size, config=None)
        try:
            assert comm.p2p_domain_size == 1
            assert comm.num_p2p_domains == world_size
            x = torch.full((4096,), float(rank + 1), device="cuda", dtype=torch.bfloat16)
            ref = torch.empty(world_size * 4096, device="cuda", dtype=torch.bfloat16)
            dist.all_gather_into_tensor(ref, x, group=group)
            out, _ = comm.all_gather(x)
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            _rank0_print(rank, f"  [PASS] PACE_P2P_DOMAIN_SIZE=1 env var with config=None")
        finally:
            comm.destroy()
    finally:
        if old is None:
            os.environ.pop("PACE_P2P_DOMAIN_SIZE", None)
        else:
            os.environ["PACE_P2P_DOMAIN_SIZE"] = old


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", type=int, nargs="+", default=None,
                        help="List of p2p_domain_size values to test (default: [1, 2] filtered by world_size)")
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    torch.cuda.set_device(local_rank)

    if args.domains is not None:
        domains = args.domains
    else:
        domains = [d for d in (1, 2) if d <= local_world_size and world_size % d == 0 and local_world_size % d == 0]

    _rank0_print(rank, f"Testing p2p_domain_size overrides {domains} on world_size={world_size}, local_world_size={local_world_size}")

    for p2p_dom in domains:
        _rank0_print(rank, f"\n=== p2p_domain_size={p2p_dom} ===")
        verify_ag(dist.group.WORLD, local_world_size, p2p_dom, rank, world_size)
        verify_rs(dist.group.WORLD, local_world_size, p2p_dom, rank, world_size)
        verify_sg(dist.group.WORLD, local_world_size, p2p_dom, rank, world_size)

    if 1 in domains:
        _rank0_print(rank, "\n=== PACE_P2P_DOMAIN_SIZE=1 env var ===")
        verify_env_var(dist.group.WORLD, local_world_size, rank, world_size)

    dist.barrier()
    _rank0_print(rank, "\nAll GPU p2p_domain_size override tests PASSED.")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
