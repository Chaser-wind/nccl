#!/usr/bin/env python3
"""End-to-end GPU correctness & benchmark suite for:
  1. SG 3D TMA across ANY topology (single-node, multi-node, p2p_domain_size=1,
     contiguous + non-contiguous 3D inputs + multi-tensor).
  2. AG & RS TMA multi-tensor, Hypernode CTA-rotated Direct-Push
     (PACE_AG_HYPERNODE_DIRECT=1 / PACE_RS_HYPERNODE_DIRECT=1), and
     RS Mode 3 (p2p_domain_size=1) bidirectional pipelined TMA.
  3. SM-based PPComm (TMA & ThreadCopy) vs 0-SM PPComm vs NCCL batch_isend_irecv
     (1F1B ring, true one-sided send, unaligned sizes, and RL weight resharding).
"""

import json
import os
import sys
import time

import torch
import torch.distributed as dist

from pace.ag import AGComm
from pace.pp import P2POp, PPComm, ParallelStrategy, ParamReshardSpec, Shard
from pace.rs import RSComm
from pace.sg import SGComm
from pace.utils import CommConfig, SGZeroSMConfig


def _r0(rank: int, msg: str):
    if rank == 0:
        print(msg, flush=True)


def _bench_ms(fn, warmup: int = 5, iters: int = 20) -> float:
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
    return start.elapsed_time(end) / float(iters)


def _algbw_gbs(total_bytes: int, ms: float) -> float:
    if ms <= 0:
        return 0.0
    return (total_bytes / 1e9) / (ms / 1e3)


def _make_sg_inputs(world_size: int, S_per_rank: int, H_per_rank: int, D: int,
                    dtype: torch.dtype, layout: str, seed: int):
    torch.manual_seed(seed)
    S = S_per_rank * world_size
    H = H_per_rank
    if layout == "contiguous":
        t = torch.randn((S, H, D), dtype=dtype, device="cuda")
    elif layout == "strided_S":
        qkv = torch.randn((S, 3, H, D), dtype=dtype, device="cuda")
        t = qkv[:, 0, :, :]
    elif layout == "strided_H":
        qkv = torch.randn((S, H, 3, D), dtype=dtype, device="cuda")
        t = qkv[:, :, 0, :]
    elif layout == "transposed_HS":
        base = torch.randn((H, S, D), dtype=dtype, device="cuda")
        t = base.transpose(0, 1)
    else:
        raise ValueError(layout)
    return t


def _sg_reference(x: torch.Tensor, scatter_dim: int, gather_dim: int,
                  group, world_size: int) -> torch.Tensor:
    xc = x.contiguous()
    if scatter_dim == 0 and gather_dim == 1:
        S, H, D = xc.shape
        S_sub = S // world_size
        send = xc.view(world_size, S_sub, H, D).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=group)
        return recv.permute(1, 0, 2, 3).contiguous().view(S_sub, world_size * H, D)
    elif scatter_dim == 1 and gather_dim == 0:
        S, H, D = xc.shape
        H_sub = H // world_size
        send = xc.view(S, world_size, H_sub, D).permute(1, 0, 2, 3).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=group)
        return recv.contiguous().view(world_size * S, H_sub, D)
    raise ValueError((scatter_dim, gather_dim))


def test_sg_anytopo(group, rank: int, world_size: int, local_world_size: int,
                    p2p_domain_size: int, results: dict):
    tag = f"sg_p2p{p2p_domain_size}"
    _r0(rank, f"\n=== [SG Any-Topology 3D TMA] world={world_size} local={local_world_size} p2p_override={p2p_domain_size} ===")
    results[tag] = {}

    eff_local = p2p_domain_size if p2p_domain_size > 0 else local_world_size
    cfg_tma = SGComm.get_recommended_config(eff_local, world_size, num_sms=64)
    cfg_tma.kernel_backend = "tma"
    cfg_tma.p2p_domain_size = p2p_domain_size
    sg_tma = SGComm(group, local_world_size, config=cfg_tma)

    cfg_thr = SGComm.get_recommended_config(eff_local, world_size, num_sms=64)
    cfg_thr.kernel_backend = "thread"
    cfg_thr.p2p_domain_size = p2p_domain_size
    sg_thr = SGComm(group, local_world_size, config=cfg_thr)

    # 1. Correctness: s0g1 & s1g0 x 4 layouts (incl. non-contiguous) + multi-tensor
    for (sdim, gdim) in [(0, 1), (1, 0)]:
        for layout in ["contiguous", "strided_S", "strided_H", "transposed_HS"]:
            if sdim == 0:
                x = _make_sg_inputs(world_size, 37, 8, 128, torch.bfloat16, layout, 100 + rank)
            else:
                base_h = 8 * world_size
                torch.manual_seed(200 + rank)
                if layout == "contiguous":
                    x = torch.randn((37, base_h, 128), dtype=torch.bfloat16, device="cuda")
                elif layout == "strided_S":
                    x = torch.randn((37, 3, base_h, 128), dtype=torch.bfloat16, device="cuda")[:, 0, :, :]
                elif layout == "strided_H":
                    x = torch.randn((37, base_h, 3, 128), dtype=torch.bfloat16, device="cuda")[:, :, 0, :]
                else:
                    x = torch.randn((base_h, 37, 128), dtype=torch.bfloat16, device="cuda").transpose(0, 1)
            ref = _sg_reference(x, sdim, gdim, group, world_size)
            out_tma = sg_tma.scatter_gather([x], sdim, gdim)[0][0]
            out_thr = sg_thr.scatter_gather([x], sdim, gdim)[0][0]
            torch.cuda.synchronize()
            assert torch.equal(out_tma, ref), f"SG TMA mismatch s{sdim}g{gdim} {layout}"
            assert torch.equal(out_thr, ref), f"SG Thread mismatch s{sdim}g{gdim} {layout}"
        # Multi-tensor SG TMA (3 tensors)
        xs = [_make_sg_inputs(world_size, 32, 4, 128, torch.bfloat16, "contiguous", 300 + 10 * i + rank)
              if sdim == 0 else
              torch.randn((32, 4 * world_size, 128), dtype=torch.bfloat16, device="cuda")
              for i in range(3)]
        refs = [_sg_reference(t, sdim, gdim, group, world_size) for t in xs]
        outs, _ = sg_tma.scatter_gather(xs, sdim, gdim)
        torch.cuda.synchronize()
        for i in range(3):
            assert torch.equal(outs[i], refs[i]), f"SG multi-tensor TMA mismatch s{sdim}g{gdim} idx={i}"
    _r0(rank, "  [PASS] SG TMA & ThreadCopy correctness (s0g1/s1g0 x contiguous/strided_S/strided_H/transposed_HS + 3-tensor)")

    # 2. Performance benchmark (16 / 64 / 256 MiB, BF16, s0g1 & s1g0)
    for mb in [16, 64, 256]:
        total_bytes = mb * 1024 * 1024
        H = 16
        D = 128
        S_total = total_bytes // (2 * H * D)
        S_per_rank = S_total // world_size
        x_s0 = torch.randn((S_per_rank * world_size, H, D), dtype=torch.bfloat16, device="cuda")
        out_s0 = torch.empty((S_per_rank, H * world_size, D), dtype=torch.bfloat16, device="cuda")
        nccl_in = x_s0.contiguous()
        nccl_out = torch.empty_like(nccl_in)

        ms_nccl = _bench_ms(lambda: dist.all_to_all_single(nccl_out, nccl_in, group=group))
        ms_tma = _bench_ms(lambda: sg_tma.scatter_gather([x_s0], 0, 1, out=[out_s0]))
        ms_thr = _bench_ms(lambda: sg_thr.scatter_gather([x_s0], 0, 1, out=[out_s0]))

        # Non-contiguous strided_H 3D TMA benchmark
        x_sh = torch.randn((S_per_rank * world_size, H, 3, D), dtype=torch.bfloat16, device="cuda")[:, :, 0, :]
        ms_tma_sh = _bench_ms(lambda: sg_tma.scatter_gather([x_sh], 0, 1, out=[out_s0]))

        bw_nccl = _algbw_gbs(total_bytes, ms_nccl)
        bw_tma = _algbw_gbs(total_bytes, ms_tma)
        bw_thr = _algbw_gbs(total_bytes, ms_thr)
        bw_tma_sh = _algbw_gbs(total_bytes, ms_tma_sh)
        results[tag][f"{mb}MiB"] = {
            "nccl_gbs": round(bw_nccl, 2),
            "tma_gbs": round(bw_tma, 2),
            "tma_pct": round(100.0 * bw_tma / bw_nccl, 1),
            "tma_strided_h_gbs": round(bw_tma_sh, 2),
            "thread_gbs": round(bw_thr, 2),
            "thread_pct": round(100.0 * bw_thr / bw_nccl, 1),
        }
        _r0(rank, f"  SG s0g1 {mb:3d} MiB | NCCL={bw_nccl:6.1f} | 3D-TMA={bw_tma:6.1f} ({100*bw_tma/bw_nccl:5.1f}%) "
                  f"| 3D-TMA(strided_H)={bw_tma_sh:6.1f} | Thread={bw_thr:6.1f} ({100*bw_thr/bw_nccl:5.1f}%) GB/s")

    sg_tma.destroy()
    sg_thr.destroy()
    dist.barrier()


def test_ag_rs_anytopo(group, rank: int, world_size: int, local_world_size: int,
                       p2p_domain_size: int, results: dict):
    tag = f"ag_rs_p2p{p2p_domain_size}"
    _r0(rank, f"\n=== [AG & RS Any-Topology TMA] world={world_size} local={local_world_size} p2p_override={p2p_domain_size} ===")
    results[tag] = {}
    eff_local = p2p_domain_size if p2p_domain_size > 0 else local_world_size

    # --- AG TMA (Ring + multi-tensor + Hypernode Direct-Push when eff_local >= 2) ---
    ag_cfg = AGComm.get_recommended_config(eff_local, world_size, num_sms=64)
    ag_cfg.kernel_backend = "tma"
    ag_cfg.p2p_domain_size = p2p_domain_size
    ag = AGComm(group, local_world_size, config=ag_cfg)

    # Multi-tensor AG TMA correctness (4 tensors of distinct 16B-aligned sizes)
    mt_in = [torch.full((sz,), float(rank + 1 + 0.1 * i), dtype=torch.bfloat16, device="cuda")
             for i, sz in enumerate([4096, 8192, 16384, 32768])]
    mt_out = [torch.empty((world_size, sz), dtype=torch.bfloat16, device="cuda")
              for sz in [4096, 8192, 16384, 32768]]
    ag.all_gather(mt_in, mt_out)
    torch.cuda.synchronize()
    for i, sz in enumerate([4096, 8192, 16384, 32768]):
        for r in range(world_size):
            exp = torch.full((sz,), float(r + 1 + 0.1 * i), dtype=torch.bfloat16, device="cuda")
            assert torch.equal(mt_out[i][r], exp), f"AG multi-tensor TMA mismatch i={i} r={r}"
    _r0(rank, "  [PASS] AG multi-tensor TMA (4 tensors)")

    # AG Hypernode Direct-Push correctness & perf (separate comm so signal_buffer epoch starts at 0)
    if eff_local >= 2:
        os.environ["PACE_AG_HYPERNODE_DIRECT"] = "1"
        ag_dir = AGComm(group, local_world_size, config=ag_cfg)
        for call_idx in range(3):
            x = torch.full((65536,), float(rank * 3 + call_idx + 1), dtype=torch.bfloat16, device="cuda")
            y = torch.empty((world_size, 65536), dtype=torch.bfloat16, device="cuda")
            ag_dir.all_gather([x], [y])
            torch.cuda.synchronize()
            for r in range(world_size):
                exp = torch.full((65536,), float(r * 3 + call_idx + 1), dtype=torch.bfloat16, device="cuda")
                assert torch.equal(y[r], exp), f"AG hypernode direct mismatch call={call_idx} r={r}"
        # Multi-tensor AG Direct-Push TMA too!
        mt_out_dir = [torch.empty((world_size, sz), dtype=torch.bfloat16, device="cuda")
                      for sz in [4096, 8192, 16384, 32768]]
        ag_dir.all_gather(mt_in, mt_out_dir)
        torch.cuda.synchronize()
        for i, sz in enumerate([4096, 8192, 16384, 32768]):
            for r in range(world_size):
                exp = torch.full((sz,), float(r + 1 + 0.1 * i), dtype=torch.bfloat16, device="cuda")
                assert torch.equal(mt_out_dir[i][r], exp), f"AG multi-tensor Direct-Push mismatch i={i} r={r}"
        x256 = torch.randn((256 * 1024 * 1024 // (2 * world_size),), dtype=torch.bfloat16, device="cuda")
        y256 = torch.empty((world_size, x256.numel()), dtype=torch.bfloat16, device="cuda")
        ms_ag_dir = _bench_ms(lambda: ag_dir.all_gather([x256], [y256]))
        ag_dir.destroy()

        os.environ["PACE_AG_HYPERNODE_DIRECT"] = "0"
        ms_ag_ring = _bench_ms(lambda: ag.all_gather([x256], [y256]))
        ms_ag_nccl = _bench_ms(lambda: dist.all_gather_into_tensor(y256, x256, group=group))
        os.environ.pop("PACE_AG_HYPERNODE_DIRECT", None)
        bw_dir = _algbw_gbs(256 * 1024 * 1024, ms_ag_dir)
        bw_ring = _algbw_gbs(256 * 1024 * 1024, ms_ag_ring)
        bw_nccl = _algbw_gbs(256 * 1024 * 1024, ms_ag_nccl)
        results[tag]["ag_256MiB"] = {
            "nccl_gbs": round(bw_nccl, 2),
            "ring_tma_gbs": round(bw_ring, 2),
            "hypernode_direct_tma_gbs": round(bw_dir, 2),
        }
        _r0(rank, f"  [PASS] AG 256 MiB | NCCL={bw_nccl:6.1f} | Ring-TMA={bw_ring:6.1f} ({100*bw_ring/bw_nccl:5.1f}%) "
                  f"| HypernodeDirect-TMA={bw_dir:6.1f} ({100*bw_dir/bw_nccl:5.1f}%) GB/s")
    ag.destroy()

    # --- RS TMA (Mode 3 optimization + multi-tensor + Hypernode Direct-Push) ---
    rs_cfg = RSComm.get_recommended_config(eff_local, world_size, num_sms=64)
    rs_cfg.kernel_backend = "tma"
    rs_cfg.p2p_domain_size = p2p_domain_size
    rs = RSComm(group, local_world_size, config=rs_cfg)

    # Multi-tensor RS TMA correctness
    rs_mt_in = [torch.full((world_size * sz,), float(rank + 1), dtype=torch.bfloat16, device="cuda")
                for sz in [4096, 8192, 16384]]
    rs_mt_out, _ = rs.reduce_scatter(rs_mt_in, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    expected_sum = float(sum(range(1, world_size + 1)))
    assert torch.allclose(rs_mt_out, torch.full_like(rs_mt_out, expected_sum), rtol=1e-2, atol=1e-1), \
        "RS multi-tensor TMA mismatch"
    _r0(rank, "  [PASS] RS multi-tensor TMA (3 tensors)")

    # RS Hypernode Direct-Push correctness & perf (separate comm so signal_buffer epoch starts at 0)
    if eff_local >= 2:
        os.environ["PACE_RS_HYPERNODE_DIRECT"] = "1"
        rs_dir = RSComm(group, local_world_size, config=rs_cfg)
        for call_idx in range(3):
            rin = torch.full((world_size * 65536,), float(rank + 1 + call_idx), dtype=torch.bfloat16, device="cuda")
            rout, _ = rs_dir.reduce_scatter([rin], out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            exp_val = float(sum(r + 1 + call_idx for r in range(world_size)))
            assert torch.allclose(rout, torch.full_like(rout, exp_val), rtol=1e-2, atol=1e-1), \
                f"RS hypernode direct mismatch call={call_idx}"
        r256_in = torch.randn((256 * 1024 * 1024 // 2,), dtype=torch.bfloat16, device="cuda")
        r256_out = torch.empty((r256_in.numel() // world_size,), dtype=torch.bfloat16, device="cuda")
        ms_rs_dir = _bench_ms(lambda: rs_dir.reduce_scatter([r256_in], out=r256_out, out_dtype=torch.bfloat16))
        rs_dir.destroy()

        os.environ["PACE_RS_HYPERNODE_DIRECT"] = "0"
        ms_rs_ring = _bench_ms(lambda: rs.reduce_scatter([r256_in], out=r256_out, out_dtype=torch.bfloat16))
        ms_rs_nccl = _bench_ms(lambda: dist.reduce_scatter_tensor(r256_out, r256_in, group=group))
        os.environ.pop("PACE_RS_HYPERNODE_DIRECT", None)
        bw_dir = _algbw_gbs(256 * 1024 * 1024, ms_rs_dir)
        bw_ring = _algbw_gbs(256 * 1024 * 1024, ms_rs_ring)
        bw_nccl = _algbw_gbs(256 * 1024 * 1024, ms_rs_nccl)
        results[tag]["rs_256MiB"] = {
            "nccl_gbs": round(bw_nccl, 2),
            "ring_tma_gbs": round(bw_ring, 2),
            "hypernode_direct_tma_gbs": round(bw_dir, 2),
        }
        _r0(rank, f"  [PASS] RS 256 MiB | NCCL={bw_nccl:6.1f} | Ring-TMA={bw_ring:6.1f} ({100*bw_ring/bw_nccl:5.1f}%) "
                  f"| HypernodeDirect-TMA={bw_dir:6.1f} ({100*bw_dir/bw_nccl:5.1f}%) GB/s")

    # RS Mode 3 (p2p_domain_size=1) throughput benchmark
    if eff_local == 1:
        for mb in [16, 64, 256]:
            total_bytes = mb * 1024 * 1024
            r_in = torch.randn((total_bytes // 2,), dtype=torch.bfloat16, device="cuda")
            r_out = torch.empty((r_in.numel() // world_size,), dtype=torch.bfloat16, device="cuda")
            ms_nccl = _bench_ms(lambda: dist.reduce_scatter_tensor(r_out, r_in, group=group))
            ms_tma = _bench_ms(lambda: rs.reduce_scatter([r_in], out=r_out, out_dtype=torch.bfloat16))
            bw_nccl = _algbw_gbs(total_bytes, ms_nccl)
            bw_tma = _algbw_gbs(total_bytes, ms_tma)
            results[tag][f"rs_mode3_{mb}MiB"] = {
                "nccl_gbs": round(bw_nccl, 2),
                "tma_gbs": round(bw_tma, 2),
                "tma_pct": round(100.0 * bw_tma / bw_nccl, 1),
            }
            _r0(rank, f"  RS Mode3 {mb:3d} MiB | NCCL={bw_nccl:6.1f} | TMA={bw_tma:6.1f} ({100*bw_tma/bw_nccl:5.1f}%) GB/s")

    rs.destroy()
    dist.barrier()


def test_pp_sm(group, rank: int, world_size: int, local_world_size: int,
               p2p_domain_size: int, results: dict):
    tag = f"pp_sm_p2p{p2p_domain_size}"
    _r0(rank, f"\n=== [PPComm SM (TMA & ThreadCopy) vs 0-SM vs NCCL] world={world_size} local={local_world_size} p2p_override={p2p_domain_size} ===")
    results[tag] = {}
    eff_local = p2p_domain_size if p2p_domain_size > 0 else local_world_size

    modes = [
        ("0sm", 0, "auto"),
        ("sm_tma", 64, "tma"),
        ("sm_thread", 64, "thread"),
    ]
    comms = {}
    for name, num_sms, kb in modes:
        cfg = PPComm.get_recommended_config(eff_local, world_size, num_sms=num_sms, kernel_backend=kb)
        cfg.p2p_domain_size = p2p_domain_size
        comms[name] = PPComm(group, local_world_size, config=cfg)
        _r0(rank, f"  Created PPComm[{name}]: num_sms={comms[name].num_sms}, backend={comms[name].kernel_backend_name}, inter={comms[name].inter_backend_name()}")

    nxt = (rank + 1) % world_size
    prv = (rank - 1 + world_size) % world_size

    # 1. Correctness: 1F1B bidirectional + unaligned size + true one-sided send + RL reshard
    for name, pp in comms.items():
        # 1F1B bidirectional (32 MiB)
        s_fwd = torch.full((16 * 1024 * 1024,), float(rank + 1), dtype=torch.bfloat16, device="cuda")
        s_bwd = torch.full((16 * 1024 * 1024,), float(-(rank + 1)), dtype=torch.bfloat16, device="cuda")
        r_prv = torch.zeros_like(s_fwd)
        r_nxt = torch.zeros_like(s_bwd)
        pp.batch_isend_irecv([
            P2POp("send", s_fwd, nxt),
            P2POp("recv", r_prv, prv),
            P2POp("send", s_bwd, prv),
            P2POp("recv", r_nxt, nxt),
        ])
        torch.cuda.synchronize()
        assert torch.all(r_prv == float(prv + 1)) and torch.all(r_nxt == float(-(nxt + 1))), \
            f"PP[{name}] 1F1B mismatch"

        # Unaligned size (137 bytes -> uint8)
        u_s = torch.arange(137, dtype=torch.uint8, device="cuda") + rank
        u_r = torch.zeros(137, dtype=torch.uint8, device="cuda")
        pp.batch_isend_irecv([P2POp("send", u_s, nxt), P2POp("recv", u_r, prv)])
        torch.cuda.synchronize()
        assert torch.equal(u_r, torch.arange(137, dtype=torch.uint8, device="cuda") + prv), \
            f"PP[{name}] unaligned mismatch"

        # True one-sided send (sender finishes & zeroes src BEFORE receiver calls recv)
        half = world_size // 2
        os_elems = 512 * 1024  # 1 MiB bf16 (fits inside ring)
        if rank < half:
            torch.manual_seed(777 + rank)
            os_src = torch.randn((os_elems,), dtype=torch.bfloat16, device="cuda")
            pp.send(os_src, rank + half)
            torch.cuda.synchronize()
            os_src.zero_()
            torch.cuda.synchronize()
        dist.barrier()
        if rank >= half:
            torch.manual_seed(777 + (rank - half))
            os_exp = torch.randn((os_elems,), dtype=torch.bfloat16, device="cuda")
            os_dst = torch.zeros((os_elems,), dtype=torch.bfloat16, device="cuda")
            pp.recv(os_dst, rank - half)
            torch.cuda.synchronize()
            assert torch.equal(os_dst, os_exp), f"PP[{name}] one-sided send mismatch"
        dist.barrier()

        # RL resharding (TP=half -> Replicated on dst half)
        if world_size >= 4:
            src_strat = ParallelStrategy(tp=half, start_rank=0)
            dst_strat = ParallelStrategy(dp=half, tp=1, start_rank=half)
            spec = ParamReshardSpec("w_proj", (1024, 512), torch.bfloat16, {"tp": Shard(0)}, {})
            torch.manual_seed(999)
            full_w = torch.randn((1024, 512), dtype=torch.bfloat16, device="cuda")
            chunk = 1024 // half
            local_t = full_w[rank * chunk:(rank + 1) * chunk].contiguous() if rank < half else \
                      torch.zeros((1024, 512), dtype=torch.bfloat16, device="cuda")
            plan = pp.plan_reshard(spec, src_strat, dst_strat, load_balance="node_aware")
            out_w = torch.zeros((1024, 512), dtype=torch.bfloat16, device="cuda")
            pp.reshard(
                plan,
                send_tensors={"w_proj": local_t} if rank < half else None,
                recv_tensors={"w_proj": out_w} if rank >= half else None,
            )
            torch.cuda.synchronize()
            if rank >= half:
                assert torch.equal(out_w, full_w), f"PP[{name}] RL reshard mismatch"
        dist.barrier()
    _r0(rank, "  [PASS] PPComm 0-SM / SM-TMA / SM-ThreadCopy correctness (1F1B, unaligned, one-sided, RL reshard)")

    # 2. 1F1B Bidirectional Performance Benchmark (16 / 64 / 256 MiB per direction)
    for mb in [16, 64, 256]:
        nbytes = mb * 1024 * 1024
        elems = nbytes // 2
        s_fwd = torch.randn((elems,), dtype=torch.bfloat16, device="cuda")
        s_bwd = torch.randn((elems,), dtype=torch.bfloat16, device="cuda")
        r_prv = torch.empty_like(s_fwd)
        r_nxt = torch.empty_like(s_bwd)

        def _nccl_1f1b():
            reqs = dist.batch_isend_irecv([
                dist.P2POp(dist.isend, s_fwd, nxt, group=group),
                dist.P2POp(dist.irecv, r_prv, prv, group=group),
                dist.P2POp(dist.isend, s_bwd, prv, group=group),
                dist.P2POp(dist.irecv, r_nxt, nxt, group=group),
            ])
            for req in reqs:
                req.wait()

        ms_nccl = _bench_ms(_nccl_1f1b)
        bw_nccl = _algbw_gbs(2 * nbytes, ms_nccl)
        row = {"nccl_gbs": round(bw_nccl, 2)}
        msg = f"  PP 1F1B {mb:3d} MiB/dir | NCCL={bw_nccl:6.1f}"
        for name, pp in comms.items():
            ops = [
                P2POp("send", s_fwd, nxt),
                P2POp("recv", r_prv, prv),
                P2POp("send", s_bwd, prv),
                P2POp("recv", r_nxt, nxt),
            ]
            ms = _bench_ms(lambda pp=pp, ops=ops: pp.batch_isend_irecv(ops))
            bw = _algbw_gbs(2 * nbytes, ms)
            row[f"{name}_gbs"] = round(bw, 2)
            row[f"{name}_pct"] = round(100.0 * bw / bw_nccl, 1)
            msg += f" | {name}={bw:6.1f} ({100*bw/bw_nccl:5.1f}%)"
        results[tag][f"{mb}MiB"] = row
        _r0(rank, msg + " GB/s")

    for pp in comms.values():
        pp.destroy()
    dist.barrier()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--p2p-domain-size", type=int, default=int(os.environ.get("PACE_TEST_P2P_OVERRIDE", "0")))
    args, _ = parser.parse_known_args()
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    torch.cuda.set_device(local_rank)

    p2p_override = args.p2p_domain_size
    group = dist.group.WORLD
    results = {"world_size": world_size, "local_world_size": local_world_size, "p2p_override": p2p_override}

    test_sg_anytopo(group, rank, world_size, local_world_size, p2p_override, results)
    test_ag_rs_anytopo(group, rank, world_size, local_world_size, p2p_override, results)
    test_pp_sm(group, rank, world_size, local_world_size, p2p_override, results)

    if rank == 0:
        out_path = os.environ.get("PACE_BENCH_OUT", "/tmp/pace_anytopo_ppsm.json")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nALL_ANYTOPO_PPSM_PASS (saved {out_path})", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
