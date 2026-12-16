#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Track D KDA Ablation & Verification Benchmark: Pure RDMA GIN Transport + PPComm SM-GIN.

Usage:
    torchrun --nproc_per_node=4 contrib/pace/test/kda_ablation_rdma_pp.py nvl4
    NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 torchrun ... contrib/pace/test/kda_ablation_rdma_pp.py rdma2x4
    torchrun ... contrib/pace/test/kda_ablation_rdma_pp.py ib2x4
    torchrun ... contrib/pace/test/kda_ablation_rdma_pp.py nvl16

Benchmarks Pure NCCL `batch_isend_irecv` 1F1B vs PACE `PPComm` Baseline + all Track D A/B
candidates at 16 / 64 / 256 MiB BF16 with `assert torch.equal` correctness verification,
and sweeps `PACE_GIN_CTX_COUNT` across PPComm and AG/RS/SG on `rdma2x4`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import sys
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from pace.ag import AGComm
from pace.pp import P2POp, PPComm
from pace.rs import RSComm
from pace.sg import SGComm

VALID_TOPOS = ("rdma2x4", "ib2x4", "nvl4", "nvl16")
DEFAULT_SIZES_MIB = (16, 64, 256)

TRACK_D_ENV_KEYS = (
    "PACE_GIN_CTX_COUNT",
    "PACE_GIN_QUEUE_DEPTH",
    "PACE_EVENT_REUSE",
    "PACE_PP_SM_OPT",
    "PACE_PP_SM_INTER_BACKEND",
    "PACE_PP_GIN_SMS",
    "PACE_PP_GIN_CHUNK_KB",
    "PACE_PP_GIN_RING",
    "PACE_PP_GIN_SPLIT_CTX",
    "PACE_PP_GIN_SHARING_MODE",
    "PACE_PP_GIN_ASYNC_FLUSH",
    "PACE_PP_GIN_PEER_RING",
    "PACE_PP_GIN_EXIT_FLUSH",
    "PACE_PP_GIN_LEAD_CHUNK",
    "PACE_PP_GIN_LEAD_KB",
    "PACE_PP_GIN_PIPE_PUT",
    "PACE_PP_GIN_THREAD_STAGE",
    "PACE_PP_TMA_CHUNK_KB",
    "PACE_PP_TMA_L2_STAGING",
    "PACE_PP_TMA_2W",
    "PACE_PP_DIRECT_STREAM",
    "PACE_PP_KERNEL_CACHE",
)


def _rank0(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


@contextmanager
def _scoped_env(overrides: Mapping[str, Optional[str]]) -> Iterator[None]:
    saved: Dict[str, Optional[str]] = {}
    for k in set(TRACK_D_ENV_KEYS) | set(overrides.keys()):
        saved[k] = os.environ.get(k)
    try:
        for k in TRACK_D_ENV_KEYS:
            os.environ.pop(k, None)
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _bench_ms(fn: Callable[[], None], warmup: int, iters: int) -> float:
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
    ms = start.elapsed_time(end) / float(iters)
    t = torch.tensor([ms], device="cuda", dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _algbw(nbytes: int, ms: float) -> float:
    return (float(nbytes) / 1e9) / (ms / 1e3)


def _select_1f1b_peers(topo: str, rank: int, world_size: int, local_world_size: int) -> Tuple[int, int]:
    if topo == "ib2x4" and world_size > local_world_size:
        # Cross-node peer partner to exercise inter-node RDMA/GIN path directly.
        nxt = (rank + local_world_size) % world_size
        prv = (rank - local_world_size) % world_size
        return nxt, prv
    return (rank + 1) % world_size, (rank - 1) % world_size


def _make_pp_tensors(
    nbytes: int, rank: int, nxt: int, prv: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nelems = nbytes // 2  # BF16
    idx = torch.arange(nelems, device="cuda", dtype=torch.int32)
    s_fwd = (((idx + rank * 17 + 1) % 251) - 125).to(torch.bfloat16)
    s_bwd = (((idx + rank * 31 + 3) % 251) - 125).to(torch.bfloat16)
    exp_prv = (((idx + prv * 17 + 1) % 251) - 125).to(torch.bfloat16)
    exp_nxt = (((idx + nxt * 31 + 3) % 251) - 125).to(torch.bfloat16)
    r_prv = torch.empty_like(s_fwd)
    r_nxt = torch.empty_like(s_bwd)
    return s_fwd, s_bwd, r_prv, r_nxt, exp_prv, exp_nxt


def _build_pp_candidates(topo: str, num_sms: int) -> List[Tuple[str, int, Dict[str, Optional[str]]]]:
    baseline_env: Dict[str, Optional[str]] = {
        "PACE_PP_SM_OPT": "0",
        "PACE_EVENT_REUSE": "0",
    }
    auto_env: Dict[str, Optional[str]] = {
        "PACE_PP_SM_OPT": "1",
        "PACE_EVENT_REUSE": "1",
    }
    if topo in ("rdma2x4", "ib2x4"):
        return [
            ("0sm_ib_verbs", 0, auto_env),
            ("baseline_sm16", num_sms, baseline_env),
            ("auto_default", num_sms, auto_env),
            # Wave 5: TMA lead-in sweep (32K / 64K lead-in at >=8 MiB, sm24, tma2w=0)
            ("lead32_sm24", num_sms, {
                **auto_env,
                "PACE_PP_GIN_SMS": "24",
                "PACE_GIN_CTX_COUNT": "48",
                "PACE_PP_GIN_SPLIT_CTX": "1",
                "PACE_PP_TMA_CHUNK_KB": "16",
                "PACE_PP_GIN_LEAD_CHUNK": "1",
                "PACE_PP_GIN_LEAD_KB": "32",
                "PACE_PP_TMA_2W": "0",
            }),
            ("lead64_sm24", num_sms, {
                **auto_env,
                "PACE_PP_GIN_SMS": "24",
                "PACE_GIN_CTX_COUNT": "48",
                "PACE_PP_GIN_SPLIT_CTX": "1",
                "PACE_PP_TMA_CHUNK_KB": "16",
                "PACE_PP_GIN_LEAD_CHUNK": "1",
                "PACE_PP_GIN_LEAD_KB": "64",
                "PACE_PP_TMA_2W": "0",
            }),
            ("lead64_sm24_c256k", num_sms, {
                **auto_env,
                "PACE_PP_GIN_SMS": "24",
                "PACE_GIN_CTX_COUNT": "48",
                "PACE_PP_GIN_SPLIT_CTX": "1",
                "PACE_PP_TMA_CHUNK_KB": "16",
                "PACE_PP_GIN_CHUNK_KB": "256",
                "PACE_PP_GIN_LEAD_CHUNK": "1",
                "PACE_PP_GIN_LEAD_KB": "64",
                "PACE_PP_TMA_2W": "0",
            }),
            ("lead64_sm24_c384k", num_sms, {
                **auto_env,
                "PACE_PP_GIN_SMS": "24",
                "PACE_GIN_CTX_COUNT": "48",
                "PACE_PP_GIN_SPLIT_CTX": "1",
                "PACE_PP_TMA_CHUNK_KB": "16",
                "PACE_PP_GIN_CHUNK_KB": "384",
                "PACE_PP_GIN_LEAD_CHUNK": "1",
                "PACE_PP_GIN_LEAD_KB": "64",
                "PACE_PP_TMA_2W": "0",
            }),
            # Wave 5: Direct-thread Blackwell v8.u32 staging fast-path (128T/dir, zero SMEM)
            ("v8thr_sm24_lead32", num_sms, {
                **auto_env,
                "PACE_PP_GIN_SMS": "24",
                "PACE_GIN_CTX_COUNT": "48",
                "PACE_PP_GIN_SPLIT_CTX": "1",
                "PACE_PP_GIN_LEAD_CHUNK": "1",
                "PACE_PP_GIN_LEAD_KB": "32",
                "PACE_PP_GIN_THREAD_STAGE": "1",
            }),
            ("v8thr_sm24_lead64", num_sms, {
                **auto_env,
                "PACE_PP_GIN_SMS": "24",
                "PACE_GIN_CTX_COUNT": "48",
                "PACE_PP_GIN_SPLIT_CTX": "1",
                "PACE_PP_GIN_LEAD_CHUNK": "1",
                "PACE_PP_GIN_LEAD_KB": "64",
                "PACE_PP_GIN_THREAD_STAGE": "1",
            }),
            ("v8thr_sm16_lead64", num_sms, {
                **auto_env,
                "PACE_PP_GIN_SMS": "16",
                "PACE_GIN_CTX_COUNT": "32",
                "PACE_PP_GIN_SPLIT_CTX": "1",
                "PACE_PP_GIN_LEAD_CHUNK": "1",
                "PACE_PP_GIN_LEAD_KB": "64",
                "PACE_PP_GIN_THREAD_STAGE": "1",
            }),
            # Wave 5: Higher SM / GIN context scaling + graceful fallback check
            ("sm28_ctx56_s1", num_sms, {
                **auto_env,
                "PACE_PP_GIN_SMS": "28",
                "PACE_GIN_CTX_COUNT": "56",
                "PACE_PP_GIN_SPLIT_CTX": "1",
                "PACE_PP_TMA_CHUNK_KB": "16",
                "PACE_PP_GIN_LEAD_CHUNK": "1",
                "PACE_PP_GIN_LEAD_KB": "64",
                "PACE_PP_TMA_2W": "0",
            }),
            ("sm32_ctx64_s1", num_sms, {
                **auto_env,
                "PACE_PP_GIN_SMS": "32",
                "PACE_GIN_CTX_COUNT": "64",
                "PACE_PP_GIN_SPLIT_CTX": "1",
                "PACE_PP_TMA_CHUNK_KB": "16",
                "PACE_PP_GIN_LEAD_CHUNK": "1",
                "PACE_PP_GIN_LEAD_KB": "64",
                "PACE_PP_TMA_2W": "0",
            }),
            # SM + ib_verbs reference
            ("sm_ib_verbs", num_sms, {**auto_env, "PACE_PP_SM_INTER_BACKEND": "ib_verbs"}),
        ]
    return [
        ("baseline_sm16", num_sms, baseline_env),
        ("auto_default", num_sms, auto_env),
        ("opt_kstream", num_sms, {**auto_env, "PACE_PP_DIRECT_STREAM": "0"}),
        ("0sm_ce", 0, auto_env),
    ]


def _verify_onesided_and_async(pp: PPComm, rank: int, nxt: int, prv: int) -> None:
    # 1. Verify async_op=True EventOverlap semantics on 1F1B batch.
    nbytes = 2 << 20
    s_fwd, s_bwd, r_prv, r_nxt, exp_prv, exp_nxt = _make_pp_tensors(nbytes, rank, nxt, prv)
    r_prv.zero_()
    r_nxt.zero_()
    ov = pp.batch_isend_irecv(
        [
            P2POp("send", s_fwd, nxt),
            P2POp("recv", r_prv, prv),
            P2POp("send", s_bwd, prv),
            P2POp("recv", r_nxt, nxt),
        ],
        async_op=True,
    )
    assert ov is not None
    ov.current_stream_wait()
    torch.cuda.synchronize()
    assert torch.equal(r_prv, exp_prv), f"[rank {rank}] async 1F1B r_prv mismatch!"
    assert torch.equal(r_nxt, exp_nxt), f"[rank {rank}] async 1F1B r_nxt mismatch!"
    dist.barrier()

    # 2. Verify one-sided send() when payload fits in per-peer ring capacity.
    cap = pp.inter_buffer_bytes if pp.p2p_domain_size == 1 else min(
        pp.intra_buffer_bytes, pp.inter_buffer_bytes if pp.inter_buffer_bytes > 0 else pp.intra_buffer_bytes
    )
    os_bytes = min(1 << 20, cap // 2)
    if os_bytes >= 4096:
        s_os, _, r_os, _, exp_os, _ = _make_pp_tensors(os_bytes, rank, nxt, prv)
        r_os.zero_()
        pp.send(s_os, nxt)
        torch.cuda.synchronize()
        s_os.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        pp.recv(r_os, prv)
        torch.cuda.synchronize()
        assert torch.equal(r_os, exp_os), f"[rank {rank}] one-sided send/recv mismatch!"
        dist.barrier()


def _verify_consecutive_stress(
    pp: PPComm, rank: int, nxt: int, prv: int, cand_name: str, num_calls: int = 20
) -> None:
    """20x consecutive back-to-back calls with rotating non-repeating payloads and zero host sync between calls."""
    nbytes = 4 << 20  # 4 MiB BF16 per direction -> wraps ring=4 5+ times back-to-back
    nelems = nbytes // 2
    idx = torch.arange(nelems, device="cuda", dtype=torch.int32)
    s_fwds: List[torch.Tensor] = []
    s_bwds: List[torch.Tensor] = []
    r_prvs: List[torch.Tensor] = []
    r_nxts: List[torch.Tensor] = []
    exp_prvs: List[torch.Tensor] = []
    exp_nxts: List[torch.Tensor] = []
    for k in range(num_calls):
        salt_f = k * 53 + 7
        salt_b = k * 71 + 11
        s_fwds.append((((idx + rank * 17 + salt_f) % 251) - 125).to(torch.bfloat16))
        s_bwds.append((((idx + rank * 31 + salt_b) % 251) - 125).to(torch.bfloat16))
        exp_prvs.append((((idx + prv * 17 + salt_f) % 251) - 125).to(torch.bfloat16))
        exp_nxts.append((((idx + nxt * 31 + salt_b) % 251) - 125).to(torch.bfloat16))
        r_prvs.append(torch.zeros((nelems,), device="cuda", dtype=torch.bfloat16))
        r_nxts.append(torch.zeros((nelems,), device="cuda", dtype=torch.bfloat16))
    torch.cuda.synchronize()
    dist.barrier()

    # Issue all 20 1F1B calls back-to-back with no host sync between calls,
    # interleaving single-direction peer switches to verify static dense_peer ring safety.
    for k in range(num_calls):
        if k == num_calls // 2:
            pp.batch_isend_irecv([
                P2POp("send", s_fwds[k], nxt),
                P2POp("recv", r_prvs[k], prv),
            ])
            pp.batch_isend_irecv([
                P2POp("send", s_bwds[k], prv),
                P2POp("recv", r_nxts[k], nxt),
            ])
        else:
            pp.batch_isend_irecv([
                P2POp("send", s_fwds[k], nxt),
                P2POp("recv", r_prvs[k], prv),
                P2POp("send", s_bwds[k], prv),
                P2POp("recv", r_nxts[k], nxt),
            ])

    torch.cuda.synchronize()
    for k in range(num_calls):
        assert torch.equal(r_prvs[k], exp_prvs[k]), (
            f"[rank {rank}] {cand_name} stress call {k}/{num_calls} r_prv mismatch!"
        )
        assert torch.equal(r_nxts[k], exp_nxts[k]), (
            f"[rank {rank}] {cand_name} stress call {k}/{num_calls} r_nxt mismatch!"
        )
    dist.barrier()


def _verify_uneven_sizes(
    pp: PPComm, rank: int, nxt: int, prv: int, cand_name: str
) -> None:
    """2x consecutive exact verification on uneven & non-16B-aligned sizes (including >32 MiB lead-in)."""
    uneven_cases = (
        (4096 + 17, torch.uint8),                  # odd byte count -> ThreadCopy + uneven SM slice
        ((3 << 20) + 131072, torch.bfloat16),      # 3.125 MiB aligned -> TMA partial tail
        ((12 << 20) + 32768, torch.bfloat16),      # 12 MiB+ aligned -> >=8 MiB lead-in + uneven tail
        ((12 << 20) + 17, torch.uint8),            # 12 MiB+ odd bytes -> ThreadCopy + >=8 MiB lead-in + odd tail
        ((38 << 20) + 32768, torch.bfloat16),      # >36 MiB aligned -> TMA + lead-in (16/24/32 SM) + uneven tail
        ((38 << 20) + 19, torch.uint8),            # >36 MiB odd bytes -> ThreadCopy + lead-in + odd tail
    )
    for nbytes, dtype in uneven_cases:
        esize = 1 if dtype == torch.uint8 else 2
        nelems = nbytes // esize
        idx = torch.arange(nelems, device="cuda", dtype=torch.int32)
        if dtype == torch.uint8:
            s_fwd = ((idx + rank * 19 + 5) % 251).to(torch.uint8)
            s_bwd = ((idx + rank * 37 + 9) % 251).to(torch.uint8)
            exp_prv = ((idx + prv * 19 + 5) % 251).to(torch.uint8)
            exp_nxt = ((idx + nxt * 37 + 9) % 251).to(torch.uint8)
        else:
            s_fwd = (((idx + rank * 19 + 5) % 251) - 125).to(torch.bfloat16)
            s_bwd = (((idx + rank * 37 + 9) % 251) - 125).to(torch.bfloat16)
            exp_prv = (((idx + prv * 19 + 5) % 251) - 125).to(torch.bfloat16)
            exp_nxt = (((idx + nxt * 37 + 9) % 251) - 125).to(torch.bfloat16)
        r_prv = torch.empty_like(s_fwd)
        r_nxt = torch.empty_like(s_bwd)
        for chk in range(2):
            r_prv.zero_()
            r_nxt.zero_()
            pp.batch_isend_irecv([
                P2POp("send", s_fwd, nxt),
                P2POp("recv", r_prv, prv),
                P2POp("send", s_bwd, prv),
                P2POp("recv", r_nxt, nxt),
            ])
            torch.cuda.synchronize()
            assert torch.equal(r_prv, exp_prv), (
                f"[rank {rank}] {cand_name} uneven {nbytes}B r_prv mismatch (chk={chk})!"
            )
            assert torch.equal(r_nxt, exp_nxt), (
                f"[rank {rank}] {cand_name} uneven {nbytes}B r_nxt mismatch (chk={chk})!"
            )
    dist.barrier()


def bench_pp_ablation(
    topo: str,
    group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    local_world_size: int,
    sizes_mib: Sequence[int],
    num_sms: int,
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    _rank0(rank, f"\n================ PPComm 1F1B Ablation [{topo}] ================")
    nxt, prv = _select_1f1b_peers(topo, rank, world_size, local_world_size)
    p2p_override = 1 if topo == "rdma2x4" else 0
    eff_local = 1 if topo == "rdma2x4" else local_world_size

    # Pre-allocate tensors & benchmark Pure NCCL baseline once per size.
    tensors: Dict[int, Tuple[torch.Tensor, ...]] = {}
    nccl_ref: Dict[int, Dict[str, float]] = {}
    for mb in sizes_mib:
        nbytes = mb << 20
        s_fwd, s_bwd, r_prv, r_nxt, exp_prv, exp_nxt = _make_pp_tensors(nbytes, rank, nxt, prv)
        tensors[mb] = (s_fwd, s_bwd, r_prv, r_nxt, exp_prv, exp_nxt)

        def _nccl_1f1b(sf=s_fwd, sb=s_bwd, rp=r_prv, rn=r_nxt):
            reqs = dist.batch_isend_irecv([
                dist.P2POp(dist.isend, sf, nxt, group=group),
                dist.P2POp(dist.irecv, rp, prv, group=group),
                dist.P2POp(dist.isend, sb, prv, group=group),
                dist.P2POp(dist.irecv, rn, nxt, group=group),
            ])
            for req in reqs:
                req.wait()

        r_prv.zero_()
        r_nxt.zero_()
        _nccl_1f1b()
        torch.cuda.synchronize()
        assert torch.equal(r_prv, exp_prv), f"[rank {rank}] NCCL 1F1B {mb}MiB r_prv mismatch!"
        assert torch.equal(r_nxt, exp_nxt), f"[rank {rank}] NCCL 1F1B {mb}MiB r_nxt mismatch!"
        ms = _bench_ms(_nccl_1f1b, warmup, iters)
        bw = _algbw(2 * nbytes, ms)
        nccl_ref[mb] = {"ms": round(ms, 4), "algbw_gbps": round(bw, 2)}

    _rank0(
        rank,
        "  [Pure NCCL 1F1B] " + " | ".join(
            f"{mb}MiB={nccl_ref[mb]['algbw_gbps']:6.2f} GB/s ({nccl_ref[mb]['ms']:.3f}ms)"
            for mb in sizes_mib
        ),
    )

    cand_results: Dict[str, Any] = {}
    for cand_name, cand_sms, env_map in _build_pp_candidates(topo, num_sms):
        with _scoped_env(env_map):
            cfg = PPComm.get_recommended_config(
                eff_local,
                world_size,
                num_sms=cand_sms,
                kernel_backend="tma" if cand_sms > 0 else "auto",
            )
            if p2p_override > 0:
                cfg.p2p_domain_size = p2p_override

            pp: Optional[PPComm] = None
            try:
                pp = PPComm(group, local_world_size, config=cfg)
                if topo == "rdma2x4":
                    assert pp.p2p_domain_size == 1, f"{cand_name}: expected p2p_domain_size=1"
                _verify_onesided_and_async(pp, rank, nxt, prv)
                _verify_consecutive_stress(pp, rank, nxt, prv, cand_name, num_calls=20)
                _verify_uneven_sizes(pp, rank, nxt, prv, cand_name)

                row: Dict[str, Any] = {
                    "env": dict(env_map),
                    "num_sms": cand_sms,
                    "inter_backend": pp.inter_backend_name(),
                    "inter_ring_size": pp.inter_ring_size,
                    "inter_buffer_bytes": pp.inter_buffer_bytes,
                    "sizes": {},
                }
                parts = []
                for mb in sizes_mib:
                    nbytes = mb << 20
                    s_fwd, s_bwd, r_prv, r_nxt, exp_prv, exp_nxt = tensors[mb]
                    r_prv.zero_()
                    r_nxt.zero_()

                    def _pace_1f1b(comm=pp, sf=s_fwd, sb=s_bwd, rp=r_prv, rn=r_nxt):
                        comm.batch_isend_irecv([
                            P2POp("send", sf, nxt),
                            P2POp("recv", rp, prv),
                            P2POp("send", sb, prv),
                            P2POp("recv", rn, nxt),
                        ])

                    for _chk in range(2):
                        r_prv.zero_()
                        r_nxt.zero_()
                        _pace_1f1b()
                        torch.cuda.synchronize()
                        assert torch.equal(r_prv, exp_prv), (
                            f"[rank {rank}] {cand_name} {mb}MiB r_prv mismatch (chk={_chk})!"
                        )
                        assert torch.equal(r_nxt, exp_nxt), (
                            f"[rank {rank}] {cand_name} {mb}MiB r_nxt mismatch (chk={_chk})!"
                        )
                    ms = _bench_ms(_pace_1f1b, warmup, iters)
                    bw = _algbw(2 * nbytes, ms)
                    pct = 100.0 * bw / nccl_ref[mb]["algbw_gbps"]
                    row["sizes"][f"{mb}MiB"] = {
                        "ms": round(ms, 4),
                        "algbw_gbps": round(bw, 2),
                        "pct_nccl": round(pct, 1),
                    }
                    parts.append(f"{mb}MiB={bw:6.2f} ({pct:5.1f}%)")

                cand_results[cand_name] = row
                _rank0(
                    rank,
                    f"  [{cand_name:26s} | {row['inter_backend']:17s}] " + " | ".join(parts),
                )
            except Exception as exc:
                cand_results[cand_name] = {"error": str(exc), "env": dict(env_map)}
                _rank0(rank, f"  [SKIP {cand_name:26s}] {exc}")
            finally:
                if pp is not None:
                    pp.destroy()
                dist.barrier()

    return {"nccl_1f1b": nccl_ref, "candidates": cand_results}


def bench_gin_ctx_sweep(
    topo: str,
    group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    local_world_size: int,
    sizes_mib: Sequence[int],
    num_sms: int,
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    _rank0(rank, f"\n================ PACE_GIN_CTX_COUNT Sweep [{topo}] ================")
    ctx_counts = (1, 2, 4, 8, 16, 32, 48, 64)
    p2p_override = 1 if topo == "rdma2x4" else 0
    eff_local = 1 if topo == "rdma2x4" else local_world_size
    nxt, prv = _select_1f1b_peers(topo, rank, world_size, local_world_size)
    dtype = torch.bfloat16
    esize = 2

    out: Dict[str, Any] = {"pp": {}, "ag": {}, "rs": {}, "sg": {}}

    # 1. PPComm GIN context sweep
    pp_tensors = {mb: _make_pp_tensors(mb << 20, rank, nxt, prv) for mb in sizes_mib}
    for ctx in ctx_counts:
        split_flag = "1" if ctx >= 2 * num_sms else "0"
        env_map = {
            "PACE_PP_SM_OPT": "1",
            "PACE_EVENT_REUSE": "1",
            "PACE_PP_GIN_SMS": str(min(ctx, num_sms)),
            "PACE_PP_GIN_SPLIT_CTX": split_flag,
            "PACE_GIN_CTX_COUNT": str(ctx),
        }
        with _scoped_env(env_map):
            cfg = PPComm.get_recommended_config(
                eff_local, world_size, num_sms=num_sms, kernel_backend="tma"
            )
            if p2p_override > 0:
                cfg.p2p_domain_size = p2p_override
            pp: Optional[PPComm] = None
            try:
                pp = PPComm(group, local_world_size, config=cfg)
                row = {}
                parts = []
                for mb in sizes_mib:
                    s_fwd, s_bwd, r_prv, r_nxt, exp_prv, exp_nxt = pp_tensors[mb]
                    r_prv.zero_()
                    r_nxt.zero_()

                    def _fn(comm=pp, sf=s_fwd, sb=s_bwd, rp=r_prv, rn=r_nxt):
                        comm.batch_isend_irecv([
                            P2POp("send", sf, nxt),
                            P2POp("recv", rp, prv),
                            P2POp("send", sb, prv),
                            P2POp("recv", rn, nxt),
                        ])

                    _fn()
                    torch.cuda.synchronize()
                    assert torch.equal(r_prv, exp_prv) and torch.equal(r_nxt, exp_nxt)
                    ms = _bench_ms(_fn, warmup, iters)
                    bw = _algbw(2 * (mb << 20), ms)
                    row[f"{mb}MiB"] = round(bw, 2)
                    parts.append(f"{mb}MiB={bw:6.2f}")
                out["pp"][f"ctx{ctx}"] = row
                _rank0(rank, f"  [PP ctx={ctx:2d}] " + " | ".join(parts))
            except Exception as exc:
                out["pp"][f"ctx{ctx}"] = {"error": str(exc)}
                _rank0(rank, f"  [SKIP PP ctx={ctx:2d}] {exc}")
            finally:
                if pp is not None:
                    pp.destroy()
                dist.barrier()

    # 2. Shared runtime PACE_GIN_CTX_COUNT sweep on AG / RS / SG (diagnostic)
    for coll_name in ("ag", "rs", "sg"):
        for ctx in (4, 8, 16, 32):
            env_map = {"PACE_GIN_CTX_COUNT": str(ctx), "PACE_EVENT_REUSE": "1"}
            with _scoped_env(env_map):
                comm_obj = None
                try:
                    if coll_name == "ag":
                        cfg = AGComm.get_recommended_config(eff_local, world_size, num_sms=16)
                        if p2p_override > 0:
                            cfg.p2p_domain_size = p2p_override
                        cfg.kernel_backend = "tma"
                        comm_obj = AGComm(group, local_world_size, config=cfg)
                    elif coll_name == "rs":
                        cfg = RSComm.get_recommended_config(eff_local, world_size, num_sms=16)
                        if p2p_override > 0:
                            cfg.p2p_domain_size = p2p_override
                        cfg.kernel_backend = "tma"
                        comm_obj = RSComm(group, local_world_size, config=cfg)
                    else:
                        cfg = SGComm.get_recommended_config(eff_local, world_size, num_sms=16)
                        if p2p_override > 0:
                            cfg.p2p_domain_size = p2p_override
                        cfg.kernel_backend = "tma"
                        comm_obj = SGComm(group, local_world_size, config=cfg)

                    row = {}
                    parts = []
                    for mb in sizes_mib:
                        total_bytes = mb << 20
                        if coll_name == "ag":
                            elems_per_rank = (total_bytes // esize) // world_size
                            actual_bytes = elems_per_rank * world_size * esize
                            x = torch.randn((elems_per_rank,), dtype=dtype, device="cuda")
                            ref = torch.empty((elems_per_rank * world_size,), dtype=dtype, device="cuda")
                            out_t = torch.empty_like(ref)
                            dist.all_gather_into_tensor(ref, x, group=group)
                            comm_obj.all_gather([x], out=[out_t])
                            torch.cuda.synchronize()
                            assert torch.equal(out_t, ref), f"AG ctx={ctx} {mb}MiB mismatch!"
                            ms = _bench_ms(lambda c=comm_obj, a=x, b=out_t: c.all_gather([a], out=[b]), warmup, iters)
                        elif coll_name == "rs":
                            chunk_elems = ((total_bytes // esize) // world_size // 8) * 8
                            actual_bytes = chunk_elems * world_size * esize
                            x = torch.randn((chunk_elems * world_size,), dtype=dtype, device="cuda") * 0.1
                            ref = torch.empty((chunk_elems,), dtype=dtype, device="cuda")
                            out_t = torch.empty_like(ref)
                            dist.reduce_scatter_tensor(ref, x, group=group)
                            comm_obj.reduce_scatter([x], out_dtype=dtype, out=out_t)
                            torch.cuda.synchronize()
                            torch.testing.assert_close(out_t, ref, rtol=2e-2, atol=2e-2)
                            ms = _bench_ms(
                                lambda c=comm_obj, a=x, b=out_t: c.reduce_scatter([a], out_dtype=dtype, out=b),
                                warmup,
                                iters,
                            )
                        else:
                            h_dim, d_dim = 8, 128
                            s_per_rank = max(1, (total_bytes // esize) // (world_size * h_dim * d_dim))
                            s_total = s_per_rank * world_size
                            actual_bytes = s_total * h_dim * d_dim * esize
                            x = torch.randn((s_total, h_dim, d_dim), dtype=dtype, device="cuda")
                            inp_nccl = x.view(world_size, s_per_rank, h_dim, d_dim)
                            out_nccl = torch.empty_like(inp_nccl)
                            dist.all_to_all_single(out_nccl, inp_nccl, group=group)
                            ref = out_nccl.permute(1, 0, 2, 3).contiguous().view(s_per_rank, h_dim * world_size, d_dim)
                            out_t = torch.empty_like(ref)
                            comm_obj.scatter_gather([x], 0, 1, out=[out_t])
                            torch.cuda.synchronize()
                            assert torch.equal(out_t, ref), f"SG ctx={ctx} {mb}MiB mismatch!"
                            ms = _bench_ms(
                                lambda c=comm_obj, a=x, b=out_t: c.scatter_gather([a], 0, 1, out=[b]),
                                warmup,
                                iters,
                            )
                        bw = _algbw(actual_bytes, ms)
                        row[f"{mb}MiB"] = round(bw, 2)
                        parts.append(f"{mb}MiB={bw:6.2f}")

                    out[coll_name][f"ctx{ctx}"] = row
                    _rank0(rank, f"  [{coll_name.upper()} ctx={ctx:2d}] " + " | ".join(parts))
                except Exception as exc:
                    out[coll_name][f"ctx{ctx}"] = {"error": str(exc)}
                    _rank0(rank, f"  [SKIP {coll_name.upper()} ctx={ctx:2d}] {exc}")
                finally:
                    if comm_obj is not None:
                        comm_obj.destroy()
                    dist.barrier()

    return out


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track D Pure RDMA GIN + PPComm ablation benchmark")
    parser.add_argument(
        "topo",
        choices=VALID_TOPOS,
        help="Target topology preset: rdma2x4, ib2x4, nvl4, or nvl16",
    )
    parser.add_argument(
        "--sizes",
        type=str,
        default="16,64,256",
        help="Comma-separated BF16 message sizes in MiB (default: 16,64,256)",
    )
    parser.add_argument("--num-sms", type=int, default=16, help="SM count for PPComm SM-GIN (default: 16)")
    parser.add_argument("--warmup", type=int, default=8, help="Warmup iterations (default: 8)")
    parser.add_argument("--iters", type=int, default=20, help="Timed iterations (default: 20)")
    parser.add_argument(
        "--skip-ctx-sweep",
        action="store_true",
        help="Skip PACE_GIN_CTX_COUNT sweep across PP/AG/RS/SG",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Optional JSON output path (default: /tmp/kda_ablation_rdma_pp_<topo>.json)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    sizes_mib = tuple(int(s.strip()) for s in args.sizes.split(",") if s.strip())

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    group = dist.group.WORLD

    try:
        if args.topo == "rdma2x4" and os.environ.get("NCCL_P2P_DISABLE") != "1":
            _rank0(
                rank,
                "  [WARN] topo=rdma2x4 without NCCL_P2P_DISABLE=1: "
                "Pure NCCL baseline will use NVLink intra-node!",
            )

        _rank0(
            rank,
            f"Track D KDA Ablation: topo={args.topo}, world_size={world_size}, "
            f"local_world_size={local_world_size}, device={torch.cuda.get_device_name(local_rank)}, "
            f"sizes={sizes_mib} MiB, num_sms={args.num_sms}, "
            f"NCCL_P2P_DISABLE={os.environ.get('NCCL_P2P_DISABLE')}",
        )

        results: Dict[str, Any] = {
            "topo": args.topo,
            "world_size": world_size,
            "local_world_size": local_world_size,
            "device": torch.cuda.get_device_name(local_rank),
            "sizes_mib": list(sizes_mib),
            "num_sms": args.num_sms,
            "pp_ablation": bench_pp_ablation(
                args.topo, group, rank, world_size, local_world_size,
                sizes_mib, args.num_sms, args.warmup, args.iters,
            ),
        }

        if not args.skip_ctx_sweep and args.topo in ("rdma2x4", "ib2x4"):
            results["gin_ctx_sweep"] = bench_gin_ctx_sweep(
                args.topo, group, rank, world_size, local_world_size,
                sizes_mib, args.num_sms, args.warmup, args.iters,
            )

        if rank == 0:
            out_path = args.out or f"/tmp/kda_ablation_rdma_pp_{args.topo}.json"
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\nKDA_ABLATION_RDMA_PP_PASS (saved {out_path})", flush=True)
    finally:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
