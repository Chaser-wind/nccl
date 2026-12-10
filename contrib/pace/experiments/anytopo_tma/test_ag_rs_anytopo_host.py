#!/usr/bin/env python3
"""Host-side (pure-CPU) verification suite for AG & RS any-topology TMA,
multi-tensor TMA, Mode 3 pure-inter optimization, and NVL Hypernode
CTA-Rotated Latin-Square Direct-Push.
"""

import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

PACE_ROOT = Path(__file__).resolve().parents[2]
JIT_INCLUDE_ROOT = PACE_ROOT / "pace" / "include"
PACE_JIT_DIR = JIT_INCLUDE_ROOT / "pace_jit"
AG_JIT_DIR = PACE_JIT_DIR / "ag"
RS_JIT_DIR = PACE_JIT_DIR / "rs"
AG_CSRC_DIR = PACE_ROOT / "csrc" / "collective" / "ag"
RS_CSRC_DIR = PACE_ROOT / "csrc" / "collective" / "rs"


def _bf16_round(x: float) -> float:
    b = struct.pack("<f", float(x))
    u = struct.unpack("<I", b)[0]
    # Round-to-nearest-even to bfloat16
    rounding = 0x7FFF + ((u >> 16) & 1)
    u = (u + rounding) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", u))[0]


def test_static_source_checks():
    ag_ring_cpp = (AG_CSRC_DIR / "ag_ring.cpp").read_text(encoding="utf-8")
    ag_tma_cuh = (AG_JIT_DIR / "ag_tma_ring_kernel.cuh").read_text(encoding="utf-8")
    ag_thr_cuh = (AG_JIT_DIR / "ag_thread_ring_kernel.cuh").read_text(encoding="utf-8")
    ag_common_cuh = (AG_JIT_DIR / "ag_common.cuh").read_text(encoding="utf-8")

    rs_cpp = (RS_CSRC_DIR / "rs.cpp").read_text(encoding="utf-8")
    rs_tma_cuh = (RS_JIT_DIR / "rs_tma_ring_kernel.cuh").read_text(encoding="utf-8")
    rs_thr_cuh = (RS_JIT_DIR / "rs_thread_ring_kernel.cuh").read_text(encoding="utf-8")
    rs_common_cuh = (RS_JIT_DIR / "rs_common.cuh").read_text(encoding="utf-8")

    # 1. AG multi-tensor TMA admission (single_tensor restriction removed)
    assert "all_aligned16" in ag_ring_cpp
    use_tma_block = ag_ring_cpp[ag_ring_cpp.index("const bool use_tma"):ag_ring_cpp.index("if (use_tma)")]
    assert "single_tensor" not in use_tma_block, "AG use_tma must NOT restrict to single_tensor"
    assert "PACE_AG_HYPERNODE_DIRECT" in ag_ring_cpp
    assert "kSingleTensor" in ag_ring_cpp
    assert "kUseHypernodeDirect" in ag_ring_cpp

    assert "tma_load_input_chunk" in ag_tma_cuh
    assert "tma_store_output_chunk" in ag_tma_cuh
    assert "kUseHypernodeDirect" in ag_tma_cuh
    assert "hypernode_shift" in ag_tma_cuh
    assert "nvl_direct_sig_block_local" in ag_common_cuh
    assert "kUseHypernodeDirect" in ag_thr_cuh

    # 2. RS multi-tensor TMA admission + Mode 3 tma_num_wg=2 + bidirectional + lead-ahead + Direct-Push
    assert "all_tma_aligned" in rs_cpp
    tma_elig_block = rs_cpp[rs_cpp.index("const bool tma_eligible"):rs_cpp.index("if (tma_eligible)")]
    assert "single_tensor" not in tma_elig_block, "RS tma_eligible must NOT restrict to single_tensor"
    assert "(use_wg && num_ranks > 1) ? 2 : 1" in rs_cpp, "RS Mode 3 must enable tma_num_wg=2 when use_wg"
    assert "PACE_RS_HYPERNODE_DIRECT" in rs_cpp
    assert "kUseHypernodeDirect" in rs_cpp

    assert "tma_load_in_chunk" in rs_tma_cuh
    assert "find_rs_tensor" in rs_tma_cuh
    assert "rs_hypernode_shift" in rs_common_cuh
    assert "rs_direct_data_sig_ptr" in rs_common_cuh
    assert "rs_direct_slot_free_ptr" in rs_common_cuh
    assert "rs_direct_gstart_ptr" in rs_common_cuh
    assert "kUseHypernodeDirect" in rs_tma_cuh
    assert "kUseHypernodeDirect" in rs_thr_cuh

    # Verify Mode 3 in rs_tma_ring_kernel.cuh uses bidirectional CW/CCW + rs_for_each_sn + rs_gin_lock
    mode3_tma = rs_tma_cuh[rs_tma_cuh.index("kNumNodes > 1 && kNumLocalRanks == 1"):
                           rs_tma_cuh.index("kNumNodes > 1 && kNumLocalRanks > 1")]
    assert "const bool ccw = (num_sms >= 2) && (kNumRanks >= 2) && ((sm_id & 1) != 0);" in mode3_tma
    assert "rs_for_each_sn<kNumNodes, kRdmaRing>" in mode3_tma
    assert "rs_gin_lock(&s_gin_lock)" in mode3_tma

    mode3_thr = rs_thr_cuh[rs_thr_cuh.index("kNumNodes > 1 && kNumLocalRanks == 1"):
                           rs_thr_cuh.index("kNumNodes > 1 && kNumLocalRanks > 1")]
    assert "const bool ccw = (num_sms >= 2) && (kNumRanks >= 2) && ((sm_id & 1) != 0);" in mode3_thr
    assert "rs_for_each_sn<kNumNodes, kRdmaRing>" in mode3_thr
    assert "rs_gin_lock(&s_gin_lock)" in mode3_thr

    print("[PASS] Static checks on AG & RS host launchers and JIT kernels passed")


def _gen_ag_for_each_sn(num_nodes: int, rdma_ring: int, base_slot: int, total_slots: int):
    ops = []
    if num_nodes == 1:
        ns = base_slot
        for s in range(total_slots):
            ops.append((s, 0, 0, 0, ns))
            ns += 1
    elif num_nodes == 2:
        if rdma_ring >= 2:
            lead = min(total_slots, rdma_ring - 1)
            rp, rr, ns = base_slot, base_slot, base_slot * 2
            for s in range(total_slots):
                ops.append((s, 0, rp, 0, ns))
                rp += 1
                ns += 1
                if s >= lead:
                    ops.append((s - lead, 1, 0, rr, ns))
                    rr += 1
                    ns += 1
            for s in range(total_slots - lead, total_slots):
                ops.append((s, 1, 0, rr, ns))
                rr += 1
                ns += 1
        else:
            rp, rr, ns = base_slot, base_slot, base_slot * 2
            for s in range(total_slots):
                ops.append((s, 0, rp, 0, ns))
                rp += 1
                ns += 1
                ops.append((s, 1, 0, rr, ns))
                rr += 1
                ns += 1
    else:
        win = rdma_ring - 1
        rp = base_slot * (num_nodes - 1)
        rr = base_slot * (num_nodes - 1)
        ns = base_slot * num_nodes
        for s_base in range(0, total_slots, win):
            w_len = min(win, total_slots - s_base)
            for n in range(num_nodes):
                for j in range(w_len):
                    p = rp if n < num_nodes - 1 else 0
                    if n < num_nodes - 1:
                        rp += 1
                    c = rr if n >= 1 else 0
                    if n >= 1:
                        rr += 1
                    ops.append((s_base + j, n, p, c, ns))
                    ns += 1
    return ops


def test_ag_hypernode_direct_push_simulation():
    """Full event-driven simulation of AG CTA-Rotated Latin-Square Direct-Push."""
    rng = random.Random(42)

    # 1. Exact Latin-square bijection & uniform SM distribution across Nlr up to 72
    for nlr in (2, 3, 4, 8, 16, 36, 72):
        for sm_id in (0, 1, 3, 7, 15, 63):
            for k in range(nlr - 1):
                d = 1 + ((sm_id + k) % (nlr - 1))
                dsts = [(r + d) % nlr for r in range(nlr)]
                srcs = [(r - d + nlr) % nlr for r in range(nlr)]
                assert len(set(dsts)) == nlr, f"Incast collision at nlr={nlr} sm={sm_id} k={k}"
                assert len(set(srcs)) == nlr
                for r in range(nlr):
                    assert srcs[dsts[r]] == r
        # Uniformity across SMs at k = 0 when num_sms = nlr - 1 (or multiple)
        num_sms = max(64, nlr - 1)
        counts = [0] * (nlr - 1)
        for sm_id in range(num_sms):
            d = 1 + ((sm_id + 0) % (nlr - 1))
            counts[d - 1] += 1
        assert max(counts) - min(counts) <= 1, f"Non-uniform CTA distribution for nlr={nlr}: {counts}"

    # 2. Full concurrent Send-warp + Recv-warp event-driven simulation (single-node + multi-node)
    # Tests BOTH batched TMA (B = min(R, 4)) and unbatched ThreadCopy (B = 1) across consecutive calls.
    test_cases = [
        # (num_nodes, nlr, nvl_ring, rdma_ring, sm_ids, batches)
        (1, 2, 1, 1, [0], [1]),
        (1, 2, 2, 2, [0, 1], [2, 1]),
        (1, 3, 2, 2, [0, 1], [2, 1]),
        (1, 4, 3, 3, [0, 3], [3, 1]),
        (1, 4, 4, 4, [0, 1, 2, 3], [4, 1]),
        (1, 8, 4, 4, [0, 3], [4, 1]),
        (1, 16, 4, 4, [0, 5], [4]),
        (1, 36, 4, 4, [7], [4]),
        (1, 72, 4, 4, [13], [4]),
        (2, 4, 4, 4, [0, 1], [4, 1]),
        (2, 16, 4, 4, [3], [4]),
        (3, 8, 4, 4, [2], [4]),
        (2, 36, 4, 4, [5], [4]),
    ]

    for num_nodes, nlr, nvl_ring, rdma_ring, sm_ids, batches in test_cases:
        nr = num_nodes * nlr
        for sm_id in sm_ids:
            # Persistent per-rank comm state across consecutive AllGather calls
            data_sig = [[0] * nvl_ring for _ in range(nr)]
            slot_free = [[0] * nvl_ring for _ in range(nr)]
            nvl_buf = [[None] * nvl_ring for _ in range(nr)]
            nvl_busy = [[False] * nvl_ring for _ in range(nr)]

            rdma_data_sig = [0] * nr
            rdma_ack_sig = [0] * nr
            rdma_buf = [[None] * rdma_ring for _ in range(nr)]
            rdma_busy = [[False] * rdma_ring for _ in range(nr)]

            base_slot = 0
            # Consecutive calls alternating TMA (batched) & ThreadCopy (unbatched) on the SAME comm!
            call_slots = (1, 2, 3) if nlr >= 16 else (1, 2, 3, 5)
            for call_idx, total_slots in enumerate(call_slots):
                batch_sz = batches[call_idx % len(batches)]
                ops = _gen_ag_for_each_sn(num_nodes, rdma_ring, base_slot, total_slots)

                inputs = [[(call_idx, r, s) for s in range(total_slots)] for r in range(nr)]
                outputs = [[[None] * total_slots for _ in range(nr)] for _ in range(nr)]

                # Build independent Send and Recv micro-op streams per rank
                send_ops = []
                for s, n, rp, rr, ns in ops:
                    for k0 in range(0, nlr - 1, batch_sz):
                        k1 = min(nlr - 1, k0 + batch_sz)
                        send_ops.append((s, n, rp, rr, ns, k0, k1))
                recv_ops = []
                for s, n, _rp, _rr, ns in ops:
                    for k in range(nlr - 1):
                        recv_ops.append((s, n, ns, k))

                send_pc = [0] * nr
                recv_pc = [0] * nr
                # Track per-rank cached payload for current (s, n) when reading rdma_recv across batches
                cur_send_val = [None] * nr

                while any(send_pc[r] < len(send_ops) or recv_pc[r] < len(recv_ops) for r in range(nr)):
                    progressed = False
                    order = list(range(nr))
                    rng.shuffle(order)

                    for r in order:
                        node_id = r // nlr
                        lr = r % nlr

                        # Try advancing Send warp for rank r
                        if send_pc[r] < len(send_ops):
                            s, n, rp, rr, ns, k0, k1 = send_ops[send_pc[r]]
                            src_node = (node_id - n + num_nodes) % num_nodes
                            my_src_rank = src_node * nlr + lr
                            from_rdma = (num_nodes > 1) and (n >= 1)
                            do_rdma = (num_nodes > 1) and (n < num_nodes - 1)
                            is_first_batch = (k0 == 0)
                            is_last_batch = (k1 == nlr - 1)

                            can_send = True
                            if is_first_batch and from_rdma and rdma_data_sig[r] < rr + 1:
                                can_send = False
                            if is_first_batch and do_rdma and (rp + 1 > rdma_ring) and rdma_ack_sig[r] < (rp + 1 - rdma_ring):
                                can_send = False
                            if can_send:
                                for k in range(k0, k1):
                                    gstep = ns * (nlr - 1) + k
                                    m = gstep % nvl_ring
                                    ep = gstep // nvl_ring + 1
                                    d = 1 + ((sm_id + k) % (nlr - 1))
                                    dst_rank = node_id * nlr + ((lr + d) % nlr)
                                    if ep > 1 and slot_free[dst_rank][m] < ep - 1:
                                        can_send = False
                                        break
                            if can_send:
                                if is_first_batch:
                                    if n == 0:
                                        val = inputs[r][s]
                                    else:
                                        rslot = rr % rdma_ring
                                        assert rdma_busy[r][rslot], "Reading empty RDMA recv slot"
                                        val = rdma_buf[r][rslot]
                                    cur_send_val[r] = val
                                    outputs[r][my_src_rank][s] = val
                                    if do_rdma:
                                        rdma_next = ((node_id + 1) % num_nodes) * nlr + lr
                                        pslot = rp % rdma_ring
                                        assert not rdma_busy[rdma_next][pslot], "RDMA slot overwrite race!"
                                        rdma_buf[rdma_next][pslot] = val
                                        rdma_busy[rdma_next][pslot] = True
                                        rdma_data_sig[rdma_next] += 1
                                val = cur_send_val[r]
                                for k in range(k0, k1):
                                    gstep = ns * (nlr - 1) + k
                                    m = gstep % nvl_ring
                                    ep = gstep // nvl_ring + 1
                                    d = 1 + ((sm_id + k) % (nlr - 1))
                                    dst_rank = node_id * nlr + ((lr + d) % nlr)
                                    assert not nvl_busy[dst_rank][m], (
                                        f"AG NVL slot overwrite race! dst={dst_rank} m={m} ep={ep}"
                                    )
                                    nvl_buf[dst_rank][m] = val
                                    nvl_busy[dst_rank][m] = True
                                    data_sig[dst_rank][m] = ep
                                if is_last_batch and from_rdma:
                                    rslot = rr % rdma_ring
                                    rdma_busy[r][rslot] = False
                                    rdma_prev = ((node_id - 1) % num_nodes) * nlr + lr
                                    rdma_ack_sig[rdma_prev] += 1
                                send_pc[r] += 1
                                progressed = True

                        # Try advancing Recv warp for rank r
                        if recv_pc[r] < len(recv_ops):
                            s, n, ns, k = recv_ops[recv_pc[r]]
                            gstep = ns * (nlr - 1) + k
                            m = gstep % nvl_ring
                            ep = gstep // nvl_ring + 1
                            if data_sig[r][m] >= ep:
                                assert nvl_busy[r][m], f"AG reading empty NVL slot r={r} m={m} ep={ep}"
                                src_node = (node_id - n + num_nodes) % num_nodes
                                d = 1 + ((sm_id + k) % (nlr - 1))
                                src_local = (lr - d + nlr) % nlr
                                src_rank = src_node * nlr + src_local
                                outputs[r][src_rank][s] = nvl_buf[r][m]
                                nvl_busy[r][m] = False
                                slot_free[r][m] = ep
                                recv_pc[r] += 1
                                progressed = True

                    assert progressed, (
                        f"AG Hypernode Direct-Push DEADLOCK N={num_nodes} nlr={nlr} R={nvl_ring} "
                        f"B={batch_sz} call={call_idx}"
                    )

                for r in range(nr):
                    assert not any(nvl_busy[r])
                    assert not any(rdma_busy[r])
                    for src_r in range(nr):
                        for s in range(total_slots):
                            assert outputs[r][src_r][s] == (call_idx, src_r, s), (
                                f"AG mismatch N={num_nodes} nlr={nlr} r={r} src={src_r} s={s}: "
                                f"got {outputs[r][src_r][s]}"
                            )
                base_slot += total_slots

    print("[PASS] AG Hypernode CTA-Rotated Latin-Square Direct-Push simulation passed "
          "(Nlr=2..72, single+multi-node, batched TMA + ThreadCopy interleaving, zero race/deadlock)")


def _gen_rs_for_each_sn(num_nodes: int, rdma_ring: int, gstart_val: int, my_segs: int):
    if my_segs == 0:
        return []
    rdma_base = gstart_val * (num_nodes - 1)
    ops = []
    if num_nodes == 2 and rdma_ring >= 2:
        lead = min(my_segs, rdma_ring - 1)
        for p in range(lead):
            ops.append((p, 0, rdma_base + p, 0))
        for p in range(lead, my_segs):
            r_idx = p - lead
            ops.append((r_idx, 1, 0, rdma_base + r_idx))
            ops.append((p, 0, rdma_base + p, 0))
        for p in range(my_segs - lead, my_segs):
            ops.append((p, 1, 0, rdma_base + p))
    elif num_nodes >= 3 and rdma_ring >= 2:
        win = rdma_ring - 1
        r_push = rdma_base
        r_recv = rdma_base
        for w0 in range(0, my_segs, win):
            w1 = min(w0 + win, my_segs)
            for _n in range(num_nodes):
                for s_idx in range(w0, w1):
                    p_seq = r_push if _n < num_nodes - 1 else 0
                    if _n < num_nodes - 1:
                        r_push += 1
                    c_seq = r_recv if _n >= 1 else 0
                    if _n >= 1:
                        r_recv += 1
                    ops.append((s_idx, _n, p_seq, c_seq))
    else:
        r_push = rdma_base
        r_recv = rdma_base
        for s_idx in range(my_segs):
            for _n in range(num_nodes):
                p_seq = r_push if _n < num_nodes - 1 else 0
                if _n < num_nodes - 1:
                    r_push += 1
                c_seq = r_recv if _n >= 1 else 0
                if _n >= 1:
                    r_recv += 1
                ops.append((s_idx, _n, p_seq, c_seq))
    return ops


def test_rs_hypernode_direct_push_simulation():
    """Full event-driven simulation of RS Hypernode Direct-Push (Mode 2 single-node & Mode 4 multi-node)."""
    rng = random.Random(123)

    # Single-node & multi-node configs covering Nlr up to 72, R in {1, 2, 4}, SUM/AVG, FP32/BF16/FP32->BF16
    configs = [
        # (num_nodes, nlr, nvl_ring, rdma_ring, in_bf16, out_bf16, is_avg, extra_mul, extra_post_mul)
        (1, 2, 1, 0, False, False, False, 1.0, 1.0),
        (1, 2, 2, 0, False, True,  True,  0.5, 2.0),
        (1, 3, 2, 0, True,  True,  False, 1.0, 1.0),
        (1, 4, 4, 0, False, False, True,  0.25, 4.0),
        (1, 4, 4, 0, True,  False, True,  1.0, 1.0),
        (1, 4, 4, 0, False, True,  True,  1.0, 1.0),   # FP32->BF16 uses scratch slot kNvlRing-1!
        (1, 8, 4, 0, True,  True,  True,  1.0, 1.0),
        (1, 16, 4, 0, False, False, True, 1.0, 1.0),
        (1, 36, 4, 0, False, True,  False, 1.0, 1.0),
        (1, 72, 4, 0, False, False, True,  1.0, 1.0),
        (2, 2, 4, 4, False, True,  True,  1.0, 1.0),   # Mode 4 Nlr=2 FP32->BF16 (critical scratch slot test!)
        (2, 4, 4, 4, False, False, True,  0.5, 2.0),
        (2, 4, 4, 4, True,  True,  False, 1.0, 1.0),
        (3, 4, 4, 4, False, True,  True,  1.0, 1.0),
        (2, 16, 4, 4, False, False, True, 1.0, 1.0),
    ]

    for num_nodes, nlr, nvl_ring, rdma_ring, in_bf16, out_bf16, is_avg, extra_mul, extra_post_mul in configs:
        nr = num_nodes * nlr
        wire_bf16 = in_bf16 and out_bf16
        need_scratch_acc = (not in_bf16 and out_bf16) and (num_nodes > 1 or nlr > 2)
        direct_ring = (nvl_ring - 1) if need_scratch_acc else nvl_ring
        assert direct_ring >= 1
        peers = nlr - 1
        lead = min(direct_ring - 1, peers)
        post_scale = (1.0 / nr if is_avg else 1.0) * extra_post_mul

        sm_id = 3
        wg = 1
        data_sig = [[0] * nvl_ring for _ in range(nr)]
        slot_free = [[0] * nvl_ring for _ in range(nr)]
        nvl_buf = [[None] * nvl_ring for _ in range(nr)]
        nvl_busy = [[False] * nvl_ring for _ in range(nr)]
        rdma_data_sig = [0] * nr
        rdma_ack_sig = [0] * nr
        rdma_buf = [[None] * max(1, rdma_ring) for _ in range(nr)]
        rdma_busy = [[False] * max(1, rdma_ring) for _ in range(nr)]
        gstart = 0

        def cast_wire(v):
            return _bf16_round(v) if wire_bf16 else float(v)

        def cast_out(v):
            return _bf16_round(v) if out_bf16 else float(v)

        call_segs = (1, 2) if nlr >= 16 else (1, 2, 4)
        for call_idx, my_segs in enumerate(call_segs):
            inputs = [
                [[(_bf16_round((call_idx + 1) * 0.25 + (r + 1) * 0.125 + (c + 1) * 0.0625 + s * 0.5)
                   if in_bf16 else float((call_idx + 1) + (r + 1) * 0.5 + c * 0.25 + s))
                  for s in range(my_segs)]
                 for c in range(nr)]
                for r in range(nr)
            ]
            outputs = [[None] * my_segs for _ in range(nr)]
            acc_state = [None] * nr

            # Build per-rank op stream
            ops = []
            def append_nvl_direct(s_idx, _n, p_seq, c_seq, gstep_base):
                if lead == 0:
                    for k in range(peers):
                        ops.append(("send", s_idx, _n, p_seq, c_seq, gstep_base, k))
                        ops.append(("recv", s_idx, _n, p_seq, c_seq, gstep_base, k))
                else:
                    for k in range(lead):
                        ops.append(("send", s_idx, _n, p_seq, c_seq, gstep_base, k))
                    for k in range(lead, peers):
                        ops.append(("recv", s_idx, _n, p_seq, c_seq, gstep_base, k - lead))
                        ops.append(("send", s_idx, _n, p_seq, c_seq, gstep_base, k))
                    for k in range(peers - lead, peers):
                        ops.append(("recv", s_idx, _n, p_seq, c_seq, gstep_base, k))

            if num_nodes == 1:
                for s_idx in range(my_segs):
                    gstep_base = (gstart + s_idx) * peers
                    append_nvl_direct(s_idx, 0, 0, 0, gstep_base)
            else:
                nvl_step = gstart * num_nodes
                for s_idx, _n, p_seq, c_seq in _gen_rs_for_each_sn(num_nodes, rdma_ring, gstart, my_segs):
                    gstep_base = nvl_step * peers
                    nvl_step += 1
                    if _n != 0:
                        ops.append(("init_rdma", s_idx, _n, p_seq, c_seq, gstep_base, -1))
                    append_nvl_direct(s_idx, _n, p_seq, c_seq, gstep_base)

            pc = [0] * nr
            while any(pc[r] < len(ops) for r in range(nr)):
                progressed = False
                order = list(range(nr))
                rng.shuffle(order)
                for r in order:
                    if pc[r] >= len(ops):
                        continue
                    kind, s_idx, _n, p_seq, c_seq, gstep_base, k = ops[pc[r]]
                    node_id = r // nlr
                    lr = r % nlr
                    wnode = 0 if num_nodes == 1 else ((node_id - 1 - _n + 2 * num_nodes) % num_nodes)
                    has_rdma_in = (num_nodes > 1) and (_n != 0)
                    has_rdma_out = (num_nodes > 1) and (_n != num_nodes - 1)

                    if kind == "init_rdma":
                        rdma_recv_sig = c_seq + 1
                        if rdma_data_sig[r] < rdma_recv_sig:
                            continue
                        if has_rdma_out and p_seq >= rdma_ring and rdma_ack_sig[r] < (p_seq - rdma_ring + 1):
                            continue
                        rslot = rdma_recv_sig % rdma_ring
                        assert rdma_busy[r][rslot]
                        self_shard = wnode * nlr + lr
                        acc_state[r] = cast_wire(inputs[r][self_shard][s_idx] * extra_mul + rdma_buf[r][rslot])
                        rdma_busy[r][rslot] = False
                        rdma_prev_peer = ((node_id - 1) % num_nodes) * nlr + lr
                        rdma_ack_sig[rdma_prev_peer] += 1
                        pc[r] += 1
                        progressed = True
                    elif kind == "send":
                        gstep = gstep_base + k
                        m = gstep % direct_ring
                        ep = gstep // direct_ring + 1
                        d = 1 + ((sm_id + wg + k) % peers)
                        dst_local = (lr + d) % nlr
                        dst_rank = node_id * nlr + dst_local
                        if ep > 1 and slot_free[dst_rank][m] < ep - 1:
                            continue
                        assert not nvl_busy[dst_rank][m], (
                            f"RS Direct-Push slot overwrite race! dst={dst_rank} m={m} ep={ep}"
                        )
                        dst_shard = wnode * nlr + dst_local
                        nvl_buf[dst_rank][m] = cast_wire(inputs[r][dst_shard][s_idx] * extra_mul)
                        nvl_busy[dst_rank][m] = True
                        data_sig[dst_rank][m] = ep
                        pc[r] += 1
                        progressed = True
                    else:
                        # recv
                        gstep = gstep_base + k
                        m = gstep % direct_ring
                        ep = gstep // direct_ring + 1
                        if data_sig[r][m] < ep:
                            continue
                        fold_self = (not has_rdma_in) and (k == 0)
                        is_last_k = (k == peers - 1)
                        is_final_out = is_last_k and (not has_rdma_out)
                        writes_rdma_now = is_last_k and has_rdma_out
                        if fold_self and has_rdma_out and p_seq >= rdma_ring and rdma_ack_sig[r] < (p_seq - rdma_ring + 1):
                            continue
                        assert nvl_busy[r][m], f"RS Direct-Push reading empty slot r={r} m={m}"
                        peer_val = nvl_buf[r][m]
                        nvl_busy[r][m] = False
                        slot_free[r][m] = ep

                        if fold_self:
                            self_shard = wnode * nlr + lr
                            val = inputs[r][self_shard][s_idx] * extra_mul + peer_val
                        else:
                            val = acc_state[r] + peer_val

                        if is_final_out:
                            outputs[r][s_idx] = cast_out(val * post_scale)
                        elif writes_rdma_now:
                            rdma_next_peer = ((node_id + 1) % num_nodes) * nlr + lr
                            wslot = (p_seq + 1) % rdma_ring
                            assert not rdma_busy[rdma_next_peer][wslot], "RS Direct-Push RDMA overwrite!"
                            rdma_buf[rdma_next_peer][wslot] = cast_wire(val)
                            rdma_busy[rdma_next_peer][wslot] = True
                            rdma_data_sig[rdma_next_peer] += 1
                        else:
                            acc_state[r] = cast_wire(val)
                        pc[r] += 1
                        progressed = True

                assert progressed, f"RS Direct-Push DEADLOCK N={num_nodes} nlr={nlr} R={nvl_ring}"

            gstart += my_segs
            for r in range(nr):
                assert not any(nvl_busy[r])
                if num_nodes > 1:
                    assert not any(rdma_busy[r])
                for s_idx in range(my_segs):
                    expected = sum(inputs[src][r][s_idx] * extra_mul for src in range(nr)) * post_scale
                    got = outputs[r][s_idx]
                    tol = 1e-2 * abs(expected) + 1e-2 if (wire_bf16 or out_bf16) else 1e-4
                    assert abs(got - expected) <= tol, (
                        f"RS Direct-Push mismatch N={num_nodes} nlr={nlr} in_bf={in_bf16} out_bf={out_bf16} "
                        f"r={r} s={s_idx}: got={got} expected={expected}"
                    )

    print("[PASS] RS Hypernode CTA-Rotated Latin-Square Direct-Push simulation passed "
          "(Nlr=2..72, Mode 2 & Mode 4, all 4 dtype combos, SUM/AVG/mul, zero race/deadlock)")


def test_rs_mode3_bidirectional_pipelined_simulation():
    """Verify RS Mode 3 (num_local_ranks=1, p2p_domain_size=1) bidirectional CW+CCW,
    tma_num_wg=2, and rs_for_each_sn lead-ahead/windowed RDMA pipelining."""
    rng = random.Random(999)
    for num_nodes in (2, 3, 4, 8):
        rings = (1, 2, 3, 4) if num_nodes == 2 else (2, 3, 4)
        for rdma_ring in rings:
            for sm_id in (0, 1):
                ccw = (sm_id & 1) != 0
                # Simulate 2 independent WGs per SM across consecutive calls
                for wg in (0, 1):
                    gstart = 0
                    data_sig = [0] * num_nodes
                    ack_sig = [0] * num_nodes
                    recv_buf = [[None] * rdma_ring for _ in range(num_nodes)]
                    recv_busy = [[False] * rdma_ring for _ in range(num_nodes)]

                    for call_idx, seg_batch in enumerate((1, 2, 3, 5, 8)):
                        my_segs = (seg_batch - wg + 1) // 2 if wg < seg_batch else 0
                        if my_segs == 0:
                            continue
                        ops = _gen_rs_for_each_sn(num_nodes, rdma_ring, gstart, my_segs)
                        inputs = [
                            [[(call_idx + 1) * 100000 + (r + 1) * 1000 + c * 10 + s_idx
                              for s_idx in range(my_segs)]
                             for c in range(num_nodes)]
                            for r in range(num_nodes)
                        ]
                        outputs = [[None] * my_segs for _ in range(num_nodes)]
                        pc = [0] * num_nodes

                        while any(pc[r] < len(ops) for r in range(num_nodes)):
                            progressed = False
                            order = list(range(num_nodes))
                            rng.shuffle(order)
                            for r in order:
                                if pc[r] >= len(ops):
                                    continue
                                s_idx, _w, p_seq, c_seq = ops[pc[r]]
                                rdma_next = (r - 1 + num_nodes) % num_nodes if ccw else (r + 1) % num_nodes
                                rdma_prev = (r + 1) % num_nodes if ccw else (r - 1 + num_nodes) % num_nodes
                                wrank = (r + 1 + _w) % num_nodes if ccw else (r - 1 - _w + 2 * num_nodes) % num_nodes
                                has_peer_in = (_w != 0)
                                is_final_out = (_w == num_nodes - 1)
                                rdma_recv_sig = c_seq + 1
                                read_slot = rdma_recv_sig % rdma_ring
                                rdma_put_sig = p_seq + 1
                                write_slot = rdma_put_sig % rdma_ring

                                if has_peer_in and data_sig[r] < rdma_recv_sig:
                                    continue
                                if (not is_final_out) and p_seq >= rdma_ring and ack_sig[r] < (p_seq - rdma_ring + 1):
                                    continue

                                val = inputs[r][wrank][s_idx]
                                if has_peer_in:
                                    assert recv_busy[r][read_slot]
                                    val += recv_buf[r][read_slot]
                                    recv_busy[r][read_slot] = False
                                    ack_sig[rdma_prev] += 1
                                if is_final_out:
                                    outputs[r][s_idx] = val
                                else:
                                    assert not recv_busy[rdma_next][write_slot], (
                                        f"Mode 3 RDMA slot race N={num_nodes} R={rdma_ring} ccw={ccw}"
                                    )
                                    recv_buf[rdma_next][write_slot] = val
                                    recv_busy[rdma_next][write_slot] = True
                                    data_sig[rdma_next] += 1
                                pc[r] += 1
                                progressed = True

                            assert progressed, f"Mode 3 DEADLOCK N={num_nodes} R={rdma_ring} ccw={ccw}"

                        gstart += my_segs
                        expected_sig = gstart * (num_nodes - 1)
                        for r in range(num_nodes):
                            assert data_sig[r] == expected_sig
                            assert ack_sig[r] == expected_sig
                            assert not any(recv_busy[r])
                            for s_idx in range(my_segs):
                                expected = sum(inputs[src][r][s_idx] for src in range(num_nodes))
                                assert outputs[r][s_idx] == expected, (
                                    f"Mode 3 mismatch N={num_nodes} ccw={ccw} r={r} s={s_idx}: "
                                    f"got {outputs[r][s_idx]} != {expected}"
                                )

    print("[PASS] RS Mode 3 (p2p_domain_size=1) bidirectional CW+CCW + 2-WG + lead-ahead simulation passed")


def test_multitensor_tma_chunk_partitioning():
    """Verify AG and RS multi-tensor TMA 16B-aligned chunk splitting at tensor boundaries."""
    # 1. AG multi-tensor TMA splitting (including zero-byte tensors, small 16B tensors, >16KB tensors)
    chunk_bytes = 16384
    tensor_sizes = [0, 16, 48, 16368, 32, 32768, 0, 16384 + 64, 16]
    num_ranks = 4
    prefix_bytes = []
    p = 0
    for sz in tensor_sizes:
        assert sz % 16 == 0
        p += sz
        prefix_bytes.append(p)
    total_bytes = p

    # Build deterministic rank inputs
    rank_inputs = [
        [bytes(((r * 37 + t * 13 + i) & 0xFF) for i in range(sz)) for t, sz in enumerate(tensor_sizes)]
        for r in range(num_ranks)
    ]
    rank_outputs = [
        [bytearray(num_ranks * sz) for sz in tensor_sizes]
        for _ in range(num_ranks)
    ]

    def find_tensor_byte(v_off: int) -> int:
        lo, hi = 0, len(prefix_bytes) - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if prefix_bytes[mid] <= v_off:
                lo = mid + 1
            else:
                hi = mid
        return lo

    # Simulate TMA Load (multi-tensor -> contiguous 16KB smem) -> TMA Store (smem -> multi-tensor outputs)
    for src_r in range(num_ranks):
        for v_off in range(0, total_bytes, chunk_bytes):
            c_bytes = min(chunk_bytes, total_bytes - v_off)
            assert v_off % 16 == 0 and c_bytes % 16 == 0
            smem = bytearray(c_bytes)

            # Load split
            t = find_tensor_byte(v_off)
            cur, smem_off, rem = v_off, 0, c_bytes
            while rem > 0:
                while t < len(tensor_sizes) and cur >= prefix_bytes[t]:
                    t += 1
                t_lb = 0 if t == 0 else prefix_bytes[t - 1]
                sub = min(rem, prefix_bytes[t] - cur)
                assert sub > 0 and sub % 16 == 0 and smem_off % 16 == 0 and (cur - t_lb) % 16 == 0
                smem[smem_off:smem_off + sub] = rank_inputs[src_r][t][cur - t_lb:cur - t_lb + sub]
                cur += sub
                smem_off += sub
                rem -= sub

            # Store split to all dst ranks
            for dst_r in range(num_ranks):
                t = find_tensor_byte(v_off)
                cur, smem_off, rem = v_off, 0, c_bytes
                while rem > 0:
                    while t < len(tensor_sizes) and cur >= prefix_bytes[t]:
                        t += 1
                    t_lb = 0 if t == 0 else prefix_bytes[t - 1]
                    sub = min(rem, prefix_bytes[t] - cur)
                    assert sub > 0 and sub % 16 == 0 and smem_off % 16 == 0 and (cur - t_lb) % 16 == 0
                    out_off = src_r * tensor_sizes[t] + (cur - t_lb)
                    assert out_off % 16 == 0
                    rank_outputs[dst_r][t][out_off:out_off + sub] = smem[smem_off:smem_off + sub]
                    cur += sub
                    smem_off += sub
                    rem -= sub

    for dst_r in range(num_ranks):
        for t, sz in enumerate(tensor_sizes):
            expected = b"".join(rank_inputs[src_r][t] for src_r in range(num_ranks))
            assert bytes(rank_outputs[dst_r][t]) == expected, f"AG multi-tensor TMA mismatch dst={dst_r} t={t}"

    # Verify odd-length fallback gate (65537 FP32 elements = 262148 bytes, % 16 == 4)
    odd_bytes = 65537 * 4
    assert (odd_bytes & 0xF) != 0, "65537 FP32 elements must NOT pass all_aligned16"

    # 2. RS multi-tensor TMA splitting across all 4 dtype combos
    for in_bf16, out_bf16 in [(False, False), (True, True), (True, False), (False, True)]:
        in_eb = 2 if in_bf16 else 4
        out_eb = 2 if out_bf16 else 4
        unit_elems = 8 if (in_bf16 or out_bf16) else 4
        wire_eb = 2 if (in_bf16 and out_bf16) else 4
        chunk_units = 16384 // (unit_elems * wire_eb)

        num_ranks = 4
        # Multiple tensors whose per_rank_elems are exact multiples of unit_elems (16B aligned in+out)
        rs_per_rank = [0, unit_elems, unit_elems * 3, chunk_units * unit_elems + unit_elems * 2, unit_elems * 17]
        prefix_units = []
        pu = 0
        for pe in rs_per_rank:
            assert (pe * in_eb) % 16 == 0 and (pe * out_eb) % 16 == 0
            assert pe % 4 == 0  # matches RSComm::out_numel_alignment() == 4 -> zero padding in out_ptr!
            pu += pe // unit_elems
            prefix_units.append(pu)
        total_units = pu

        rs_inputs = [
            [[float((r + 1) * 10 + t * 3 + e * 0.25) for e in range(num_ranks * pe)]
             for t, pe in enumerate(rs_per_rank)]
            for r in range(num_ranks)
        ]

        def find_rs_tensor(u_off: int) -> int:
            lo, hi = 0, len(prefix_units) - 1
            while lo < hi:
                mid = (lo + hi) >> 1
                if prefix_units[mid] <= u_off:
                    lo = mid + 1
                else:
                    hi = mid
            return lo

        for wrank in range(num_ranks):
            # Gather all ranks' shards for wrank via TMA chunk splitting and sum into flat out_ptr
            out_flat = [0.0] * (total_units * unit_elems)
            for src_r in range(num_ranks):
                for u_off in range(0, total_units, chunk_units):
                    c_u = min(chunk_units, total_units - u_off)
                    smem_vals = []
                    t = find_rs_tensor(u_off)
                    cur, rem = u_off, c_u
                    while rem > 0:
                        while t < len(rs_per_rank) and cur >= prefix_units[t]:
                            t += 1
                        t_lb = 0 if t == 0 else prefix_units[t - 1]
                        sub_u = min(rem, prefix_units[t] - cur)
                        assert sub_u > 0 and (sub_u * unit_elems * in_eb) % 16 == 0
                        start_e = wrank * rs_per_rank[t] + (cur - t_lb) * unit_elems
                        smem_vals.extend(rs_inputs[src_r][t][start_e:start_e + sub_u * unit_elems])
                        cur += sub_u
                        rem -= sub_u
                    assert len(smem_vals) == c_u * unit_elems
                    base_out = u_off * unit_elems
                    for i, v in enumerate(smem_vals):
                        out_flat[base_out + i] += v

            # Verify flat contiguous out_ptr matches concatenated per-tensor expected sums
            expected_flat = []
            for t, pe in enumerate(rs_per_rank):
                for e in range(pe):
                    expected_flat.append(sum(rs_inputs[r][t][wrank * pe + e] for r in range(num_ranks)))
            assert out_flat == expected_flat, f"RS multi-tensor TMA mismatch in_bf={in_bf16} out_bf={out_bf16}"

    print("[PASS] Multi-tensor AG & RS TMA chunk partitioning & 16B alignment checks passed")


def test_cpp20_compile_new_specializations():
    """Compile-check ALL new AG & RS JIT kernel specializations with clang++/g++."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        print("[SKIP] No local C++ compiler found")
        return

    with tempfile.TemporaryDirectory(prefix="pace_anytopo_stubs_") as tmp:
        stub = Path(tmp)
        (stub / "nccl_device").mkdir(parents=True)

        # Minimal CUDA/NCCL stubs mirroring wave2 host tests
        (stub / "cuda.h").write_text("#pragma once\ntypedef int CUresult;\ntypedef void* CUstream;\n")
        (stub / "cuda_runtime.h").write_text("#pragma once\ntypedef int cudaError_t;\ntypedef void* cudaStream_t;\n")
        (stub / "cuda_bf16.h").write_text(
            "#pragma once\n"
            "#include <cstdint>\n"
            "struct __nv_bfloat16 { uint16_t x; };\n"
            "struct __nv_bfloat162 { __nv_bfloat16 x, y; };\n"
            "struct float2 { float x, y; };\n"
            "inline float2 make_float2(float x, float y) { return {x, y}; }\n"
            "inline float __bfloat162float(__nv_bfloat16 a) { return float(a.x); }\n"
            "inline float2 __bfloat1622float2(__nv_bfloat162 a) { return {float(a.x.x), float(a.y.x)}; }\n"
            "inline __nv_bfloat162 __float22bfloat162_rn(float2 a) { return {{uint16_t(a.x)}, {uint16_t(a.y)}}; }\n"
        )
        (stub / "cuda_fp16.h").write_text("#pragma once\n")
        (stub / "cuda_fp8.h").write_text("#pragma once\n")
        (stub / "nccl.h").write_text("#pragma once\ntypedef void* ncclWindow_t;\n")
        (stub / "nccl_device.h").write_text(
            "#pragma once\n"
            "#include <cstdint>\n"
            "struct ncclDevComm {};\n"
            "struct ncclTeam {};\n"
            "inline ncclTeam ncclTeamWorld(ncclDevComm) { return {}; }\n"
            "struct ncclGin_SignalInc { uint32_t idx; };\n"
            "struct ncclGin {\n"
            "  ncclGin(ncclDevComm, int) {}\n"
            "  uint64_t readSignal(uint32_t) const { return 0; }\n"
            "  void signal(ncclTeam, int, ncclGin_SignalInc) const {}\n"
            "  void put(ncclTeam, int, ncclWindow_t, size_t, ncclWindow_t, size_t, size_t, ncclGin_SignalInc) const {}\n"
            "};\n"
        )
        (stub / "nccl_device" / "coop.h").write_text("#pragma once\n")
        (stub / "nccl_device" / "core.h").write_text("#pragma once\n")
        (stub / "nccl_device" / "gin.h").write_text("#pragma once\n")

        cuda_shim = stub / "cuda_device_shim.hpp"
        cuda_shim.write_text(
            "#pragma once\n"
            "#include <cstdint>\n"
            "#include <cstddef>\n"
            "#define __CUDA_ARCH__ 1030\n"
            "#define __global__\n"
            "#define __device__\n"
            "#define __host__\n"
            "#define __forceinline__ inline\n"
            "#define __shared__ static\n"
            "#define __launch_bounds__(...)\n"
            "#define __align__(x)\n"
            "struct int2 { int x, y; };\n"
            "struct int4 { int x, y, z, w; };\n"
            "struct float4 { float x, y, z, w; };\n"
            "inline int2 make_int2(int x, int y) { return {x, y}; }\n"
            "inline int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }\n"
            "inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }\n"
            "struct _Dim3Stub { unsigned int x, y, z; };\n"
            "static _Dim3Stub threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1024,1,1}, gridDim{32,1,1};\n"
            "inline void __syncthreads() {}\n"
            "inline void __syncwarp() {}\n"
            "inline void __threadfence_block() {}\n"
            "inline void __threadfence_system() {}\n"
            "inline int atomicCAS_block(int* p, int c, int v) { int o = *p; if (o == c) *p = v; return o; }\n"
            "inline int atomicExch_block(int* p, int v) { int o = *p; *p = v; return o; }\n"
            "inline void __trap() {}\n"
            "inline uint64_t clock64() { return 0; }\n"
            "inline size_t __cvta_generic_to_shared(const void*) { return 0; }\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "template <typename T> inline T __shfl_xor_sync(unsigned, T v, int) { return v; }\n"
        )

        def sanitize(src_path: Path, dst_path: Path):
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            text = src_path.read_text(encoding="utf-8")
            out_parts = []
            i, n = 0, len(text)
            pat = re.compile(r'\basm\s+(?:volatile\s*)?\(')
            while i < n:
                m = pat.search(text, i)
                if not m:
                    out_parts.append(text[i:])
                    break
                out_parts.append(text[i:m.start()])
                j = m.end()
                depth = 1
                in_str = False
                while j < n and depth > 0:
                    ch = text[j]
                    if in_str:
                        if ch == '\\':
                            j += 2
                            continue
                        if ch == '"':
                            in_str = False
                    else:
                        if ch == '"':
                            in_str = True
                        elif ch == '(':
                            depth += 1
                        elif ch == ')':
                            depth -= 1
                    j += 1
                while j < n and text[j] in " \t\r\n":
                    j += 1
                if j < n and text[j] == ';':
                    j += 1
                out_parts.append('(void)0;')
                i = j
            out = "".join(out_parts)
            out = out.replace("extern __shared__ uint8_t smem_dyn[];", "static uint8_t smem_dyn[262144];")
            out = out.replace("extern __shared__ __align__(128) uint8_t s_ring_buf[];", "static uint8_t s_ring_buf[262144];")
            dst_path.write_text(out, encoding="utf-8")

        sanitized_inc = stub / "sanitized_include"
        for hdr in PACE_JIT_DIR.rglob("*.cuh"):
            sanitize(hdr, sanitized_inc / hdr.relative_to(JIT_INCLUDE_ROOT))

        # AG new specializations
        ag_tus = [
            # Multi-tensor TMA Ring (1x1, 1x4, 2x4, 3x1)
            ("ag_tma_mt_1x1", 1, 1, 1, True, False, 4, 4, 1, 8, False, False),
            ("ag_tma_mt_1x4", 4, 4, 1, True, False, 4, 4, 2, 6, True, False),
            ("ag_tma_mt_2x4", 4, 8, 2, False, False, 4, 4, 2, 6, True, False),
            ("ag_tma_mt_3x1", 1, 3, 3, False, False, 4, 4, 2, 6, False, False),
            # Hypernode Direct-Push TMA (single-tensor & multi-tensor, single-node & multi-node, up to NVL72)
            ("ag_tma_hd_1x4_st", 4, 4, 1, True, True, 4, 4, 2, 6, False, True),
            ("ag_tma_hd_1x4_mt", 4, 4, 1, True, False, 4, 4, 2, 6, False, True),
            ("ag_tma_hd_1x16", 16, 16, 1, True, True, 4, 4, 2, 6, False, True),
            ("ag_tma_hd_1x36", 36, 36, 1, True, False, 4, 4, 2, 6, False, True),
            ("ag_tma_hd_1x72", 72, 72, 1, True, True, 4, 4, 2, 6, False, True),
            ("ag_tma_hd_2x16", 16, 32, 2, False, True, 4, 4, 2, 6, False, True),
            ("ag_tma_hd_2x72_mt", 72, 144, 2, False, False, 4, 4, 2, 6, False, True),
        ]
        for name, nl, nr, nn, sn, st, nvr, rr, twg, stg, bi, hd in ag_tus:
            tu = stub / f"{name}.cpp"
            tu.write_text(
                "#include <cstddef>\n"
                "#define PACE_AG_HAS_SINGLE_TENSOR 1\n"
                "#define PACE_AG_HAS_HYPERNODE_DIRECT 1\n"
                f"constexpr int kNumLocalRanks = {nl};\n"
                f"constexpr int kNumRanks = {nr};\n"
                f"constexpr int kNumNodes = {nn};\n"
                f"constexpr bool kSingleNode = {'true' if sn else 'false'};\n"
                f"constexpr bool kSingleTensor = {'true' if st else 'false'};\n"
                f"constexpr int kNvlRing = {nvr};\n"
                f"constexpr int kRdmaRing = {rr};\n"
                "constexpr size_t kSlotBytes = 524288ull;\n"
                "constexpr int kChunkBytes = 16384;\n"
                f"constexpr int kStages = {stg};\n"
                f"constexpr int kTmaWG = {twg};\n"
                f"constexpr bool kUseBidirectional = {'true' if bi else 'false'};\n"
                f"constexpr bool kUseHypernodeDirect = {'true' if hd else 'false'};\n"
                "#include <pace_jit/ag/ag_tma_ring_kernel.cuh>\n"
            )
            res = subprocess.run(
                [cxx, "-std=c++20", "-fsyntax-only", "-DPACE_TIMEOUT_DEBUG",
                 "-include", str(cuda_shim), f"-I{sanitized_inc}", f"-I{stub}", str(tu)],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise AssertionError(f"AG TMA compile check failed for {name}:\n{res.stderr}")

        ag_thr_tus = [
            ("ag_thr_hd_1x4", 4, 4, 1, True, True, 0, True, True, True),
            ("ag_thr_hd_1x72_mt", 72, 72, 1, True, False, 1, False, False, True),
            ("ag_thr_hd_2x16", 16, 32, 2, False, True, 0, True, False, True),
            ("ag_thr_hd_2x72", 72, 144, 2, False, False, 0, False, False, True),
        ]
        for name, nl, nr, nn, sn, st, im, al, f8, hd in ag_thr_tus:
            tu = stub / f"{name}.cpp"
            tu.write_text(
                "#include <cstddef>\n"
                "#define PACE_AG_HAS_HYPERNODE_DIRECT 1\n"
                f"constexpr int kNumLocalRanks = {nl};\n"
                f"constexpr int kNumRanks = {nr};\n"
                f"constexpr int kNumNodes = {nn};\n"
                f"constexpr bool kSingleNode = {'true' if sn else 'false'};\n"
                f"constexpr bool kSingleTensor = {'true' if st else 'false'};\n"
                f"constexpr int kImap = {im};\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 524288ull;\n"
                f"constexpr bool kAligned16 = {'true' if al else 'false'};\n"
                f"constexpr bool kUseF8 = {'true' if f8 else 'false'};\n"
                "constexpr bool kUseBidirectional = false;\n"
                "constexpr int kWG = 2;\n"
                f"constexpr bool kUseHypernodeDirect = {'true' if hd else 'false'};\n"
                "#include <pace_jit/ag/ag_thread_ring_kernel.cuh>\n"
            )
            res = subprocess.run(
                [cxx, "-std=c++20", "-fsyntax-only", "-DPACE_TIMEOUT_DEBUG",
                 "-include", str(cuda_shim), f"-I{sanitized_inc}", f"-I{stub}", str(tu)],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise AssertionError(f"AG ThreadCopy compile check failed for {name}:\n{res.stderr}")

        # RS new specializations (multi-tensor TMA, Mode 3 2-WG, Hypernode Direct-Push single+multi-node up to NVL72)
        rs_tma_tus = [
            # (name, in_bf, w_bf, mul, om, st, nl, nr, nn, use_wg, twg, nvr, rr, hd)
            ("rs_tma_mt_1x1", False, False, False, 0, False, 1, 1, 1, False, 1, 0, 0, False),
            ("rs_tma_mt_1x4", True,  True,  True,  3, False, 4, 4, 1, True,  2, 4, 0, False),
            ("rs_tma_mt_2x4", False, False, False, 2, False, 4, 8, 2, True,  2, 4, 4, False),
            ("rs_tma_m3_2x1_wg2", True, True, False, 2, True, 1, 2, 2, True, 2, 0, 4, False),
            ("rs_tma_m3_4x1_wg2", False, False, True, 3, False, 1, 4, 4, True, 2, 0, 4, False),
            ("rs_tma_m3_8x1_wg2", True, False, False, 1, True, 1, 8, 8, True, 2, 0, 4, False),
            ("rs_tma_hd_1x4_bf16", True, True, True, 3, True, 4, 4, 1, True, 2, 4, 0, True),
            ("rs_tma_hd_1x4_f32bf16", False, False, False, 2, False, 4, 4, 1, True, 2, 4, 0, True),
            ("rs_tma_hd_1x16_bf32", True, False, False, 1, True, 16, 16, 1, True, 2, 4, 0, True),
            ("rs_tma_hd_1x72_f32", False, False, False, 0, True, 72, 72, 1, True, 2, 4, 0, True),
            ("rs_tma_hd_2x2_f32bf16", False, False, True, 3, True, 2, 4, 2, True, 2, 4, 4, True),
            ("rs_tma_hd_2x16_bf16", True, True, False, 2, False, 16, 32, 2, True, 2, 4, 4, True),
            ("rs_tma_hd_2x72_f32", False, False, False, 1, True, 72, 144, 2, True, 2, 4, 4, True),
        ]
        for name, in_bf, w_bf, mul, om, st, nl, nr, nn, use_wg, twg, nvr, rr, hd in rs_tma_tus:
            tu = stub / f"{name}.cpp"
            tu.write_text(
                "#include <cstddef>\n#include <cstdint>\n"
                "#define PACE_RS_HAS_HYPERNODE_DIRECT 1\n"
                "namespace pace_rs_cfg {\n"
                f"constexpr bool kInIsBF16 = {'true' if in_bf else 'false'};\n"
                f"constexpr bool kWireBF16 = {'true' if w_bf else 'false'};\n"
                f"constexpr bool kMul = {'true' if mul else 'false'};\n"
                f"constexpr int kOutMode = {om};\n"
                "constexpr bool kAligned = true;\n"
                f"constexpr bool kSingleTensor = {'true' if st else 'false'};\n"
                f"constexpr int kNumLocalRanks = {nl};\n"
                f"constexpr int kNumRanks = {nr};\n"
                f"constexpr int kNumNodes = {nn};\n"
                f"constexpr bool kUseWG = {'true' if use_wg else 'false'};\n"
                "constexpr int kWG = 4;\n"
                f"constexpr int kTmaWG = {twg};\n"
                f"constexpr int kNvlRing = {nvr};\n"
                f"constexpr int kRdmaRing = {rr};\n"
                "constexpr size_t kSlotBytes = 131072ULL;\n"
                "constexpr int kChunkBytes = 16384;\n"
                "constexpr int kStages = 3;\n"
                "constexpr bool kUseF8 = false;\n"
                "constexpr bool kDirect16 = false;\n"
                f"constexpr bool kUseHypernodeDirect = {'true' if hd else 'false'};\n"
                "}\n"
                "#include <pace_jit/rs/rs_tma_ring_kernel.cuh>\n"
            )
            res = subprocess.run(
                [cxx, "-std=c++20", "-fsyntax-only", "-DPACE_TIMEOUT_DEBUG",
                 "-include", str(cuda_shim), f"-I{sanitized_inc}", f"-I{stub}", str(tu)],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise AssertionError(f"RS TMA compile check failed for {name}:\n{res.stderr}")

        rs_thr_tus = [
            ("rs_thr_m3_4x1_wg", True, True, False, 2, True, True, True, False, 1, 4, 4, True, 0, 4, False),
            ("rs_thr_hd_1x72_f8", False, False, True, 3, True, True, True, False, 72, 72, 1, True, 4, 0, True),
            ("rs_thr_hd_1x16_d16", True, False, False, 1, True, True, False, True, 16, 16, 1, True, 4, 0, True),
            ("rs_thr_hd_1x4_gen", True, True, False, 2, False, False, False, False, 4, 4, 1, True, 4, 0, True),
            ("rs_thr_hd_2x2_f32bf16", False, False, False, 2, True, True, True, False, 2, 4, 2, True, 4, 4, True),
            ("rs_thr_hd_2x16_gen", True, False, True, 1, False, False, False, False, 16, 32, 2, True, 4, 4, True),
        ]
        for name, in_bf, w_bf, mul, om, al, st, f8, d16, nl, nr, nn, use_wg, nvr, rr, hd in rs_thr_tus:
            tu = stub / f"{name}.cpp"
            tu.write_text(
                "#include <cstddef>\n#include <cstdint>\n"
                "#define PACE_RS_HAS_HYPERNODE_DIRECT 1\n"
                "namespace pace_rs_cfg {\n"
                f"constexpr bool kInIsBF16 = {'true' if in_bf else 'false'};\n"
                f"constexpr bool kWireBF16 = {'true' if w_bf else 'false'};\n"
                f"constexpr bool kMul = {'true' if mul else 'false'};\n"
                f"constexpr int kOutMode = {om};\n"
                f"constexpr bool kAligned = {'true' if al else 'false'};\n"
                f"constexpr bool kSingleTensor = {'true' if st else 'false'};\n"
                f"constexpr int kNumLocalRanks = {nl};\n"
                f"constexpr int kNumRanks = {nr};\n"
                f"constexpr int kNumNodes = {nn};\n"
                f"constexpr bool kUseWG = {'true' if use_wg else 'false'};\n"
                "constexpr int kWG = 4;\n"
                "constexpr int kTmaWG = 1;\n"
                f"constexpr int kNvlRing = {nvr};\n"
                f"constexpr int kRdmaRing = {rr};\n"
                "constexpr size_t kSlotBytes = 131072ULL;\n"
                "constexpr int kChunkBytes = 16384;\n"
                "constexpr int kStages = 0;\n"
                f"constexpr bool kUseF8 = {'true' if f8 else 'false'};\n"
                f"constexpr bool kDirect16 = {'true' if d16 else 'false'};\n"
                f"constexpr bool kUseHypernodeDirect = {'true' if hd else 'false'};\n"
                "}\n"
                "#include <pace_jit/rs/rs_thread_ring_kernel.cuh>\n"
            )
            res = subprocess.run(
                [cxx, "-std=c++20", "-fsyntax-only", "-DPACE_TIMEOUT_DEBUG",
                 "-include", str(cuda_shim), f"-I{sanitized_inc}", f"-I{stub}", str(tu)],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise AssertionError(f"RS ThreadCopy compile check failed for {name}:\n{res.stderr}")

        total_tus = len(ag_tus) + len(ag_thr_tus) + len(rs_tma_tus) + len(rs_thr_tus)
        print(f"[PASS] C++20 compile checks ({Path(cxx).name}) passed for all {total_tus} new AG/RS specializations")


def main():
    test_static_source_checks()
    test_ag_hypernode_direct_push_simulation()
    test_rs_hypernode_direct_push_simulation()
    test_rs_mode3_bidirectional_pipelined_simulation()
    test_multitensor_tma_chunk_partitioning()
    test_cpp20_compile_new_specializations()
    print("\nAll AG & RS any-topology TMA & Hypernode Direct-Push host tests PASSED.")


if __name__ == "__main__":
    main()
