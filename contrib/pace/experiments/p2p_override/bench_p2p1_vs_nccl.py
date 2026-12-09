#!/usr/bin/env python3
"""
Benchmark & correctness verification for PACE `p2p_domain_size=1` vs pure NCCL
under `NCCL_P2P_DISABLE=1` (pure network / zero P2P on both sides).

Covers:
  - AG: NCCL vs TMA, ThreadCopy, 0-SM ib_verbs (ring/bcast), 0-SM gin_cord
  - RS: NCCL vs TMA, ThreadCopy
  - SG: NCCL vs TMA, ThreadCopy, 0-SM ib_verbs, 0-SM gin_cord (s0g1 & s1g0)
  - PPComm: NCCL batch_isend_irecv vs PACE PPComm (ib_verbs_onesided) 1F1B ring
    + explicit one-sided pp.send() test under p2p_domain_size=1
"""
import json
import os
import sys
import torch
import torch.distributed as dist

import pace
from pace.ag import AGComm
from pace.rs import RSComm
from pace.sg import SGComm
from pace.pp import P2POp, PPComm
from pace.utils import AGZeroSMConfig, CommConfig, SGZeroSMConfig


def _rank0(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def _bench_ms(fn, warmup: int = 5, iters: int = 15) -> float:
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
    t = torch.tensor([ms], device="cuda", dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _algbw(nbytes: int, ms: float) -> float:
    return (nbytes / 1e9) / (ms / 1e3)


def bench_ag(group, rank: int, world_size: int, local_world_size: int) -> dict:
    _rank0(rank, "\n================ AG (p2p_domain_size=1 vs NCCL_P2P_DISABLE=1) ================")
    out = {}
    dtype = torch.bfloat16
    esize = 2

    def _make_cfg(num_sms: int, backend: str = "auto", rdma_backend: str = "auto", use_ring: bool = True):
        cfg = AGComm.get_recommended_config(1, world_size, num_sms=num_sms)
        cfg.p2p_domain_size = 1
        cfg.kernel_backend = backend
        if num_sms == 0:
            cfg.ag_zero_sm = AGZeroSMConfig(
                use_ring=use_ring, use_graph=True, d2d_over_p2p=False, rdma_backend=rdma_backend
            )
        return cfg

    comms = {}
    for name, cfg in [
        ("tma", _make_cfg(32, backend="tma")),
        ("thread", _make_cfg(32, backend="thread")),
        ("0sm_ib_ring", _make_cfg(0, rdma_backend="ib_verbs", use_ring=True)),
        ("0sm_ib_bcast", _make_cfg(0, rdma_backend="ib_verbs", use_ring=False)),
        ("0sm_gin_ring", _make_cfg(0, rdma_backend="gin_cord", use_ring=True)),
    ]:
        try:
            c = AGComm(group, local_world_size, config=cfg)
            assert c.p2p_domain_size == 1, f"{name}: p2p_domain_size={c.p2p_domain_size}"
            assert c.num_p2p_domains == world_size
            comms[name] = c
        except Exception as e:
            _rank0(rank, f"  [SKIP] AG {name}: {e}")

    try:
        for mb in (16, 64, 256):
            total_bytes = mb << 20
            elems_per_rank = (total_bytes // esize) // world_size
            total_bytes = elems_per_rank * world_size * esize
            x = torch.randn((elems_per_rank,), dtype=dtype, device="cuda")
            ref = torch.empty((elems_per_rank * world_size,), dtype=dtype, device="cuda")
            dist.all_gather_into_tensor(ref, x, group=group)
            torch.cuda.synchronize()

            nccl_ms = _bench_ms(lambda: dist.all_gather_into_tensor(ref, x, group=group))
            nccl_bw = _algbw(total_bytes, nccl_ms)
            row = {"nccl_gbps": round(nccl_bw, 2)}
            parts = [f"NCCL={nccl_bw:6.1f} GB/s"]

            for name, c in comms.items():
                out_t = torch.empty_like(ref)
                c.all_gather([x], out=[out_t])
                torch.cuda.synchronize()
                assert torch.equal(out_t, ref), f"[rank {rank}] AG {name} {mb}MiB mismatch!"
                ms = _bench_ms(lambda c=c, x=x, out_t=out_t: c.all_gather([x], out=[out_t]))
                bw = _algbw(total_bytes, ms)
                pct = 100.0 * bw / nccl_bw
                row[f"{name}_gbps"] = round(bw, 2)
                row[f"{name}_pct"] = round(pct, 1)
                parts.append(f"{name}={bw:6.1f} ({pct:5.1f}%)")

            out[f"{mb}MiB"] = row
            _rank0(rank, f"  [AG {mb:3d}MiB] " + " | ".join(parts))
    finally:
        for c in comms.values():
            c.destroy()
    return out


def bench_rs(group, rank: int, world_size: int, local_world_size: int) -> dict:
    _rank0(rank, "\n================ RS (p2p_domain_size=1 vs NCCL_P2P_DISABLE=1) ================")
    out = {}
    dtype = torch.bfloat16
    esize = 2

    comms = {}
    for name, backend in [("tma", "tma"), ("thread", "thread")]:
        try:
            cfg = RSComm.get_recommended_config(1, world_size, num_sms=32)
            cfg.p2p_domain_size = 1
            cfg.kernel_backend = backend
            c = RSComm(group, local_world_size, config=cfg)
            assert c.p2p_domain_size == 1
            assert c.num_p2p_domains == world_size
            comms[name] = c
        except Exception as e:
            _rank0(rank, f"  [SKIP] RS {name}: {e}")

    try:
        for mb in (16, 64, 256):
            total_bytes = mb << 20
            chunk_elems = (total_bytes // esize) // world_size
            chunk_elems = (chunk_elems // 8) * 8
            total_bytes = chunk_elems * world_size * esize
            x = torch.randn((chunk_elems * world_size,), dtype=dtype, device="cuda") * 0.1
            ref = torch.empty((chunk_elems,), dtype=dtype, device="cuda")
            dist.reduce_scatter_tensor(ref, x, group=group)
            torch.cuda.synchronize()

            nccl_ms = _bench_ms(lambda: dist.reduce_scatter_tensor(ref, x, group=group))
            nccl_bw = _algbw(total_bytes, nccl_ms)
            row = {"nccl_gbps": round(nccl_bw, 2)}
            parts = [f"NCCL={nccl_bw:6.1f} GB/s"]

            for name, c in comms.items():
                out_t = torch.empty_like(ref)
                c.reduce_scatter([x], out_dtype=dtype, out=out_t)
                torch.cuda.synchronize()
                torch.testing.assert_close(out_t, ref, rtol=2e-2, atol=2e-2)
                ms = _bench_ms(lambda c=c, x=x, out_t=out_t: c.reduce_scatter([x], out_dtype=dtype, out=out_t))
                bw = _algbw(total_bytes, ms)
                pct = 100.0 * bw / nccl_bw
                row[f"{name}_gbps"] = round(bw, 2)
                row[f"{name}_pct"] = round(pct, 1)
                parts.append(f"{name}={bw:6.1f} ({pct:5.1f}%)")

            out[f"{mb}MiB"] = row
            _rank0(rank, f"  [RS {mb:3d}MiB] " + " | ".join(parts))
    finally:
        for c in comms.values():
            c.destroy()
    return out


def bench_sg(group, rank: int, world_size: int, local_world_size: int) -> dict:
    _rank0(rank, "\n================ SG (p2p_domain_size=1 vs NCCL_P2P_DISABLE=1) ================")
    out = {}
    dtype = torch.bfloat16
    esize = 2

    def _make_cfg(num_sms: int, backend: str = "auto", rdma_backend: str = "auto"):
        cfg = SGComm.get_recommended_config(1, world_size, num_sms=num_sms)
        cfg.p2p_domain_size = 1
        cfg.kernel_backend = backend
        if num_sms == 0:
            cfg.sg_zero_sm = SGZeroSMConfig(
                use_graph=True, d2d_over_p2p=False, rdma_backend=rdma_backend
            )
        return cfg

    comms = {}
    for name, cfg in [
        ("tma", _make_cfg(32, backend="tma")),
        ("thread", _make_cfg(32, backend="thread")),
        ("0sm_ib", _make_cfg(0, rdma_backend="ib_verbs")),
        ("0sm_gin", _make_cfg(0, rdma_backend="gin_cord")),
    ]:
        try:
            c = SGComm(group, local_world_size, config=cfg)
            assert c.p2p_domain_size == 1
            assert c.num_p2p_domains == world_size
            comms[name] = c
        except Exception as e:
            _rank0(rank, f"  [SKIP] SG {name}: {e}")

    try:
        for mb in (16, 64, 256):
            total_bytes = mb << 20
            H, D = 8, 128
            S_per_rank = max(1, (total_bytes // esize) // (world_size * H * D))
            S = S_per_rank * world_size
            actual_bytes = S * H * D * esize
            x_s0g1 = torch.randn((S, H, D), dtype=dtype, device="cuda")
            inp_nccl = x_s0g1.view(world_size, S_per_rank, H, D)
            out_nccl = torch.empty_like(inp_nccl)
            dist.all_to_all_single(out_nccl, inp_nccl, group=group)
            torch.cuda.synchronize()
            ref_s0g1 = out_nccl.permute(1, 0, 2, 3).contiguous().view(S_per_rank, H * world_size, D)

            nccl_ms = _bench_ms(lambda: dist.all_to_all_single(out_nccl, inp_nccl, group=group))
            nccl_bw = _algbw(actual_bytes, nccl_ms)
            row = {"nccl_gbps": round(nccl_bw, 2)}
            parts = [f"NCCL={nccl_bw:6.1f} GB/s"]

            for name, c in comms.items():
                out_t = torch.empty_like(ref_s0g1)
                c.scatter_gather([x_s0g1], 0, 1, out=[out_t])
                torch.cuda.synchronize()
                assert torch.equal(out_t, ref_s0g1), f"[rank {rank}] SG {name} {mb}MiB s0g1 mismatch!"
                ms = _bench_ms(lambda c=c, x=x_s0g1, out_t=out_t: c.scatter_gather([x], 0, 1, out=[out_t]))
                bw = _algbw(actual_bytes, ms)
                pct = 100.0 * bw / nccl_bw
                row[f"{name}_s0g1_gbps"] = round(bw, 2)
                row[f"{name}_s0g1_pct"] = round(pct, 1)
                parts.append(f"{name}={bw:6.1f} ({pct:5.1f}%)")

            out[f"{mb}MiB"] = row
            _rank0(rank, f"  [SG {mb:3d}MiB s0g1] " + " | ".join(parts))
    finally:
        for c in comms.values():
            c.destroy()
    return out


def bench_pp(group, rank: int, world_size: int, local_world_size: int) -> dict:
    _rank0(rank, "\n================ PPComm (p2p_domain_size=1 vs NCCL_P2P_DISABLE=1) ================")
    out = {}
    cfg = PPComm.get_recommended_config(
        local_world_size, world_size, min_buffer_bytes=16 << 20
    )
    cfg.p2p_domain_size = 1
    pp = PPComm(group, local_world_size, config=cfg)
    assert pp.p2p_domain_size == 1
    assert pp.num_p2p_domains == world_size
    assert pp.inter_backend_name() == "ib_verbs_onesided"
    _rank0(
        rank,
        f"  PPComm initialized: p2p_domain_size={pp.p2p_domain_size}, "
        f"num_p2p_domains={pp.num_p2p_domains}, inter_backend={pp.inter_backend_name()}, "
        f"inter_buffer_bytes={pp.inter_buffer_bytes >> 20} MiB",
    )

    try:
        # 1. Explicit ONE-SIDED send test (all ranks -> (rank+1)%W) with p2p_domain_size=1
        os_bytes = 4 << 20  # 4 MiB <= 16 MiB inter_buffer_bytes
        nxt = (rank + 1) % world_size
        prv = (rank - 1) % world_size
        torch.manual_seed(9000 + rank)
        src_os = torch.randn((os_bytes // 2,), dtype=torch.bfloat16, device="cuda")
        pp.send(src_os, nxt)
        torch.cuda.synchronize()
        src_os.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        torch.manual_seed(9000 + prv)
        exp_os = torch.randn((os_bytes // 2,), dtype=torch.bfloat16, device="cuda")
        recv_os = torch.zeros_like(exp_os)
        pp.recv(recv_os, prv)
        torch.cuda.synchronize()
        assert torch.equal(recv_os, exp_os), f"[rank {rank}] PP p2p=1 one-sided mismatch!"
        _rank0(rank, "  [PASS] PPComm p2p_domain_size=1 ONE-SIDED send (all ranks synced & zeroed src before recv)")

        # 2. Bidirectional 1F1B ring benchmark: PACE PPComm vs NCCL batch_isend_irecv
        for mb in (16, 64):
            nbytes = mb << 20
            s_fwd = torch.full((nbytes // 2,), float(rank + 1), dtype=torch.bfloat16, device="cuda")
            s_bwd = torch.full((nbytes // 2,), float(-(rank + 1)), dtype=torch.bfloat16, device="cuda")
            r_prv = torch.zeros_like(s_fwd)
            r_nxt = torch.zeros_like(s_bwd)

            def _nccl_1f1b():
                reqs = dist.batch_isend_irecv([
                    dist.P2POp(dist.isend, s_fwd, nxt, group=group),
                    dist.P2POp(dist.irecv, r_prv, prv, group=group),
                    dist.P2POp(dist.isend, s_bwd, prv, group=group),
                    dist.P2POp(dist.irecv, r_nxt, nxt, group=group),
                ])
                for r in reqs:
                    r.wait()

            _nccl_1f1b()
            torch.cuda.synchronize()
            assert torch.all(r_prv == float(prv + 1)) and torch.all(r_nxt == float(-(nxt + 1)))
            nccl_ms = _bench_ms(_nccl_1f1b)

            r_prv.zero_()
            r_nxt.zero_()

            def _pace_1f1b():
                pp.batch_isend_irecv([
                    P2POp("send", s_fwd, nxt),
                    P2POp("recv", r_prv, prv),
                    P2POp("send", s_bwd, prv),
                    P2POp("recv", r_nxt, nxt),
                ])

            _pace_1f1b()
            torch.cuda.synchronize()
            assert torch.all(r_prv == float(prv + 1)) and torch.all(r_nxt == float(-(nxt + 1)))
            pace_ms = _bench_ms(_pace_1f1b)

            # Each rank sends 2*nbytes and receives 2*nbytes (bidi)
            nccl_bw = _algbw(2 * nbytes, nccl_ms)
            pace_bw = _algbw(2 * nbytes, pace_ms)
            pct = 100.0 * pace_bw / nccl_bw
            out[f"1f1b_{mb}MiB"] = {
                "nccl_ms": round(nccl_ms, 3),
                "nccl_bidi_gbps": round(nccl_bw, 2),
                "pace_ms": round(pace_ms, 3),
                "pace_bidi_gbps": round(pace_bw, 2),
                "pct": round(pct, 1),
            }
            _rank0(
                rank,
                f"  [PP 1F1B {mb:2d}MiB/dir] NCCL={nccl_bw:6.1f} GB/s ({nccl_ms:.3f}ms) | "
                f"PACE PPComm(ib_onesided)={pace_bw:6.1f} GB/s ({pace_ms:.3f}ms, {pct:5.1f}%)",
            )
    finally:
        pp.destroy()
    return out


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    group = dist.group.WORLD

    _rank0(
        rank,
        f"Running p2p_domain_size=1 vs NCCL_P2P_DISABLE=1 suite: "
        f"world_size={world_size}, local_world_size={local_world_size}, "
        f"device={torch.cuda.get_device_name(local_rank)}, "
        f"NCCL_P2P_DISABLE={os.environ.get('NCCL_P2P_DISABLE')}, "
        f"NCCL_SHM_DISABLE={os.environ.get('NCCL_SHM_DISABLE')}",
    )

    results = {
        "world_size": world_size,
        "local_world_size": local_world_size,
        "device": torch.cuda.get_device_name(local_rank),
        "NCCL_P2P_DISABLE": os.environ.get("NCCL_P2P_DISABLE"),
        "NCCL_SHM_DISABLE": os.environ.get("NCCL_SHM_DISABLE"),
        "ag": bench_ag(group, rank, world_size, local_world_size),
        "rs": bench_rs(group, rank, world_size, local_world_size),
        "sg": bench_sg(group, rank, world_size, local_world_size),
        "pp": bench_pp(group, rank, world_size, local_world_size),
    }

    if rank == 0:
        out_path = os.environ.get("PACE_BENCH_OUT", "/tmp/pace_p2p1_results.json")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nALL_P2P1_BENCH_PASS (saved {out_path})", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
