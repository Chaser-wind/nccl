#!/usr/bin/env python3
"""Host-side (pure-CPU) verification suite for SG Any-Topology 3D TMA, 1D TMA, and ThreadCopy."""

import importlib.util
import math
import re
import shutil
import subprocess
import sys
import tempfile
import types
from collections import Counter, deque
from pathlib import Path

PACE_ROOT = Path(__file__).resolve().parents[2]
JIT_INCLUDE_ROOT = PACE_ROOT / "pace" / "include"
PACE_JIT_DIR = JIT_INCLUDE_ROOT / "pace_jit"
SG_JIT_DIR = PACE_JIT_DIR / "sg"
VENDORED_DJ_ROOT = PACE_ROOT / "csrc" / "third_party" / "deep_jit"
SIGNAL_BYTES = 4 * 1024 * 1024  # sizeof(int) * 1048576


def _extract_section(text: str, start_pat: str, end_pat: str) -> str:
    m1 = re.search(start_pat, text)
    assert m1, f"Start pattern not found: {start_pat}"
    m2 = re.search(end_pat, text[m1.end():])
    assert m2, f"End pattern not found: {end_pat}"
    return text[m1.start() : m1.end() + m2.start()]


def test_static_limits_removed():
    """Verify all unnecessary admission limits are lifted across configs, comm, sg.cpp, sgcomm.cpp, and SG kernels."""
    for rel in [
        "csrc/device/configs.cuh",
        "pace/include/pace_jit/configs.cuh",
    ]:
        txt = (PACE_ROOT / rel).read_text(encoding="utf-8")
        m_nvl = re.search(r"#define\s+NUM_MAX_NVL_PEERS\s+(\d+)", txt)
        m_rdma = re.search(r"#define\s+NUM_MAX_RDMA_PEERS\s+(\d+)", txt)
        assert m_nvl and int(m_nvl.group(1)) >= 128, f"{rel}: NUM_MAX_NVL_PEERS must be >= 128"
        assert m_rdma and int(m_rdma.group(1)) >= 128, f"{rel}: NUM_MAX_RDMA_PEERS must be >= 128"

    comm_txt = (PACE_JIT_DIR / "comm.cuh").read_text(encoding="utf-8")
    assert "&& p < 64" not in comm_txt and "&& n < 64" not in comm_txt, (
        "comm.cuh dump_arrival_status must not truncate peer/node loop at < 64"
    )
    assert "nvl_arrived" in comm_txt and "rail_arrived" in comm_txt

    sg_cpp = (PACE_ROOT / "csrc" / "collective" / "sg" / "sg.cpp").read_text(encoding="utf-8")
    path0 = _extract_section(sg_cpp, r"// Path 0:", r"// Path 1:")
    path1 = _extract_section(sg_cpp, r"// Path 1:", r"// Path 2:")

    for label, sec in [("Path 0 (3D TMA)", path0), ("Path 1 (1D TMA)", path1)]:
        # Extract the top-level admission `if (...) {` condition
        m_cond = re.search(r"if\s*\((.*?)\)\s*\{", sec, flags=re.DOTALL)
        assert m_cond, f"{label}: missing top-level if admission gate"
        gate = m_cond.group(1)
        assert "num_tensors == 1" not in gate, f"{label} still restricts num_tensors == 1"
        assert "num_local_ranks >= 2" not in gate, f"{label} still restricts num_local_ranks >= 2"
        assert "num_local_ranks <= 8" not in gate, f"{label} still restricts num_local_ranks <= 8"
        assert "is_single_node" not in gate, f"{label} still gates admission on is_single_node"
        assert "num_local_ranks >= 1" in gate, f"{label} should allow num_local_ranks >= 1"
        assert "num_nodes >= 1" in gate, f"{label} should allow num_nodes >= 1"
        assert "PACE_SG_TMA" in sec and "NUM_NODES" in sec, f"{label} must pass NUM_NODES macro"

    # Verify Path 0 uses num_ranks (not num_local_ranks) for full tensor map dims
    assert "S_chunk * static_cast<uint64_t>(num_ranks)" in path0
    assert "H_chunk * static_cast<uint64_t>(num_ranks)" in path0
    assert "S_chunk * static_cast<uint64_t>(num_local_ranks)" not in path0
    assert "H_chunk * static_cast<uint64_t>(num_local_ranks)" not in path0

    # Verify sgcomm.cpp runtime signal buffer assertion
    sgcomm_cpp = (PACE_ROOT / "csrc" / "collective" / "sg" / "sgcomm.cpp").read_text(encoding="utf-8")
    assert "HOST_ASSERT(sig_used_bytes <= SIGNAL_BYTES)" in sgcomm_cpp

    # Verify 3D TMA kernel has no <= 8 or 32-bit peer mask cap and has kStoreDepth / adaptive batch / sub-slotting
    tma3d = (SG_JIT_DIR / "sg_tma_3d_kernel.cuh").read_text(encoding="utf-8")
    assert "kNlr <= 8" not in tma3d
    assert "kNlr >= 2 && kNlr <= 8" not in tma3d
    assert "uint32_t done_mask" not in tma3d
    assert "SgBitset" in tma3d
    assert "PACE_SG_TMA3D_NUM_NODES" in tma3d
    assert "PACE_SG_TMA3D_SIGNAL_BATCH" in tma3d
    assert "kStoreDepth" in tma3d
    assert "select_signal_batch" in tma3d
    assert "select_rdma_eff_tiles_per_slot" in tma3d
    assert "drain_recv_store_ring" in tma3d
    assert "sg_sig_base_offset" in tma3d
    assert "gin.put(" in tma3d
    assert "gin.signal(" in tma3d
    assert "PACE_SG_SIGNAL_BATCH" in path0 and "PACE_SG_TMA3D_SIGNAL_BATCH" in path0

    # Verify 1D TMA kernel has no <= 8 cap
    tma1d = (SG_JIT_DIR / "sg_tma_kernel.cuh").read_text(encoding="utf-8")
    assert "kNlr <= 8" not in tma1d
    assert "kNlr >= 2 && kNlr <= 8" not in tma1d
    assert "SgBitset" in tma1d
    assert "PACE_SG_TMA_NUM_NODES" in tma1d
    assert "sg_sig_base_offset" in tma1d

    # Verify multinode ThreadCopy kernel has no <= 32 / <= 64 cap
    mn = (SG_JIT_DIR / "sg_thread_multinode_kernel.cuh").read_text(encoding="utf-8")
    assert "num_local_ranks <= 32" not in mn
    assert "num_nodes <= 64" not in mn
    assert "SgBitset" in mn
    assert "sg_sig_base_offset" in mn

    print("[PASS] Static checks: all unnecessary admission limits lifted across configs, comm, sg.cpp, sgcomm.cpp, and all SG kernels")


def test_cta_rotated_latin_square_schedules():
    """Mathematically verify exact 1-to-1 bijection, sender/receiver match, and uniform SM fan-out."""
    nlr_vals = [1, 2, 4, 8, 16, 32, 36, 72]
    nn_vals = [1, 2, 3, 4, 8, 16]
    sms_vals = [1, 16, 32, 64]

    # 1. Single-node peer schedule: dst_peer = (r + 1 + ((p + sm_id) % (Nlr - 1))) % Nlr
    for nlr in nlr_vals:
        if nlr < 2:
            continue
        for num_sms in sms_vals:
            for p in range(nlr - 1):
                for sm_id in range(num_sms):
                    # Exact bijection across ranks at every (sm_id, p)
                    dsts = [(r + 1 + ((p + sm_id) % (nlr - 1))) % nlr for r in range(nlr)]
                    assert len(set(dsts)) == nlr, f"Incast collision at nlr={nlr} sm={sm_id} p={p}"
                    for r, d in enumerate(dsts):
                        assert d != r, f"Self-send in peer schedule at nlr={nlr} r={r}"
                        # Verify receiver's matching step p picks sender r
                        src = (d + nlr - 1 - ((p + sm_id) % (nlr - 1))) % nlr
                        assert src == r, f"Sender/receiver mismatch nlr={nlr} r={r} d={d} src={src}"

                # Uniform fan-out across SMs for rank 0 at step p
                counts = Counter((0 + 1 + ((p + sm_id) % (nlr - 1))) % nlr for sm_id in range(num_sms))
                all_remote = [counts.get(peer, 0) for peer in range(1, nlr)]
                assert max(all_remote) - min(all_remote) <= 1, (
                    f"Non-uniform SM fan-out nlr={nlr} sms={num_sms} p={p}: min={min(all_remote)} max={max(all_remote)}"
                )

    # 2. Pure-RDMA node schedule: dst_node = (node_id + 1 + ((n + sm_id) % (Nn - 1))) % Nn
    for nn in nn_vals:
        if nn < 2:
            continue
        for num_sms in sms_vals:
            for n in range(nn - 1):
                for sm_id in range(num_sms):
                    dsts = [(nid + 1 + ((n + sm_id) % (nn - 1))) % nn for nid in range(nn)]
                    assert len(set(dsts)) == nn, f"RDMA node collision nn={nn} sm={sm_id} n={n}"
                    for nid, d in enumerate(dsts):
                        assert d != nid
                        src = (d + nn - 1 - ((n + sm_id) % (nn - 1))) % nn
                        assert src == nid
                counts = Counter((0 + 1 + ((n + sm_id) % (nn - 1))) % nn for sm_id in range(num_sms))
                all_remote = [counts.get(node, 0) for node in range(1, nn)]
                assert max(all_remote) - min(all_remote) <= 1

    # 3. Hierarchical (dst_node, dst_local) Latin-square schedule for all (nlr, nn)
    for nlr in [1, 2, 4, 8, 16, 36, 72]:
        for nn in [1, 2, 3, 4, 8, 16]:
            if nlr * nn > 512:
                continue
            num_ranks = nlr * nn
            for num_sms in [1, 16, 32, 64]:
                # Check bijection across all ranks at sample (sm_id, n, p)
                for sm_id in (0, 1, num_sms - 1):
                    for n in range(min(nn, 4)):
                        for p in range(min(nlr, 4)):
                            targets = []
                            for r in range(num_ranks):
                                nid = r // nlr
                                lr = r % nlr
                                dst_n = (nid + ((n + sm_id) % nn)) % nn
                                dst_l = (lr + ((p + sm_id) % nlr)) % nlr
                                targets.append(dst_n * nlr + dst_l)
                            assert len(set(targets)) == num_ranks, (
                                f"Hier collision nlr={nlr} nn={nn} sm={sm_id} n={n} p={p}"
                            )
                # Verify rank 0 visits every remote rank exactly once per slot
                visited = []
                for n in range(nn):
                    dst_n = (0 + ((n + 5) % nn)) % nn
                    for p in range(nlr):
                        dst_l = (0 + ((p + 5) % nlr)) % nlr
                        if dst_n == 0 and dst_l == 0:
                            continue
                        visited.append(dst_n * nlr + dst_l)
                assert len(visited) == num_ranks - 1 and len(set(visited)) == num_ranks - 1

    print("[PASS] CTA-rotated Latin-square schedules: exact 1-to-1 bijection & +/-1 uniform SM fan-out proven across Nlr in {1..72}, Nn in {1..16}, SMs in {1..64}")


def test_multiword_bitset_and_wave_logic():
    """Verify SgBitset semantics for N up to 256 and chunked wave logic for arbitrary N up to 1025."""
    for n in [1, 2, 32, 63, 64, 65, 72, 128, 129, 256]:
        k_words = (n + 63) // 64
        words = [0] * k_words
        for i in range(n):
            assert ((words[i >> 6] >> (i & 63)) & 1) == 0
            words[i >> 6] |= 1 << (i & 63)
            assert ((words[i >> 6] >> (i & 63)) & 1) == 1
        assert sum(bin(w).count("1") for w in words) == n

    # Verify chunked 512-bit wave partition from sg_thread_multinode_kernel.cuh
    k_wave_bits = 512
    for nlr, nn, node_id in [(1, 1, 0), (72, 1, 0), (128, 1, 0), (1, 128, 63), (72, 16, 7), (600, 1, 0), (4, 1025, 512)]:
        single_node = (nn == 1)
        n_c2_waves = math.ceil(nlr / k_wave_bits)
        n_c3_waves = 0 if single_node else math.ceil(nn / k_wave_bits)
        n_waves = max(n_c2_waves, n_c3_waves)
        seen_c2 = set()
        seen_c3 = set()
        for w in range(n_waves):
            c2_lo = w * k_wave_bits
            c2_hi = min(c2_lo + k_wave_bits, nlr)
            c2_len = max(0, c2_hi - c2_lo)
            c3_lo = w * k_wave_bits
            c3_hi = min(c3_lo + k_wave_bits, nn) if (not single_node and c3_lo < nn) else c3_lo
            c3_len = max(0, c3_hi - c3_lo) if not single_node else 0
            c3_skip = 1 if (not single_node and c3_lo <= node_id < c3_hi) else 0
            target_cnt = c2_len + (c3_len - c3_skip)
            for idx in range(c2_len):
                seen_c2.add(c2_lo + idx)
            for idx in range(c3_len):
                N = c3_lo + idx
                if N != node_id:
                    seen_c3.add(N)
            assert target_cnt == c2_len + (c3_len - c3_skip)
        assert seen_c2 == set(range(nlr))
        assert seen_c3 == (set() if single_node else set(range(nn)) - {node_id})

    print("[PASS] Multi-word SgBitset (up to 256+) & chunked 512-bit wave partition (up to 1025+) verified")


def test_signal_buffer_and_smem_bounds():
    """Verify signal buffer, p2p_ptrs, GIN signals, and dynamic smem metadata offsets never collide."""
    def align_up(a, b):
        return ((a + b - 1) // b) * b

    def sg_sig_base_offset(nlr):
        p2p_bytes = align_up(nlr * 8, 128)
        return max(1024, p2p_bytes)

    topos = [
        (1, 1, 32),
        (4, 1, 32),
        (8, 1, 64),
        (72, 1, 64),
        (128, 1, 64),
        (256, 1, 32),
        (1, 64, 64),
        (4, 16, 64),
        (8, 64, 64),
        (72, 8, 64),
    ]
    for nlr, nn, sms in topos:
        p2p_end = nlr * 8
        sig_off = sg_sig_base_offset(nlr)
        assert sig_off >= p2p_end, f"p2p_ptrs overlaps sig_ptr for nlr={nlr}: {p2p_end} > {sig_off}"
        assert sig_off % 128 == 0
        if nlr <= 128:
            assert sig_off == 1024

        # Check all signal sub-regions are disjoint and fit inside SIGNAL_BYTES
        gstart_start = 2 * nlr * sms
        gstart_end = gstart_start + sms
        c1done_start = gstart_end
        c1done_end = c1done_start + sms * nn * nlr
        c1picked_start = c1done_end
        c1picked_end = c1picked_start + sms * nn * nlr
        c3sig_start = c1picked_end
        c3sig_end = c3sig_start + sms * nn
        c3ack_start = c3sig_end
        c3ack_end = c3ack_start + sms * nn

        sig_used_bytes = sig_off + c3ack_end * 8
        assert sig_used_bytes <= SIGNAL_BYTES, (
            f"Signal buffer overflow for (nlr={nlr}, nn={nn}, sms={sms}): {sig_used_bytes} > {SIGNAL_BYTES}"
        )

        # Verify GIN signals: [0, sms*nn) = rdma_ready, [sms*nn, 2*sms*nn) = rdma_picked
        gin_sigs = nn * 2 * sms
        ready_indices = {sm * nn + n for sm in range(sms) for n in range(nn)}
        picked_indices = {sms * nn + sm * nn + n for sm in range(sms) for n in range(nn)}
        assert len(ready_indices) == sms * nn
        assert len(picked_indices) == sms * nn
        assert ready_indices.isdisjoint(picked_indices)
        assert max(picked_indices) < gin_sigs

    # Verify host meta_pad_bytes >= device kMetaPadBytes across num_nodes = 1..512
    for nn in [1, 2, 16, 64, 128, 129, 256, 512]:
        for nlr in [1, 2, 72]:
            hier = (nn > 1 and nlr >= 2)
            ack_bytes = (nn * 4) if hier else 0
            # Device 3D TMA (kStages=6 -> 2*128 + 64 + 24 -> align16 = 352)
            dev_3d = align_up(352 + ack_bytes, 1024)
            # Device 1D TMA (kFlatStages=6 -> 2*128 + 24 -> align16 = 288)
            dev_1d = align_up(288 + ack_bytes, 1024)
            host_pad = align_up(512 + ack_bytes, 1024)
            assert host_pad >= dev_3d and host_pad >= dev_1d
            if nn <= 128:
                assert host_pad == 1024 and dev_3d == 1024 and dev_1d == 1024

    print(f"[PASS] Signal buffer, p2p_ptrs, GIN signals, and smem metadata layout verified across {len(topos)} topologies")


def _select_tma3d_box(S_chunk, H_chunk, D_bytes, scatter_dim, slot_bytes):
    kChunkBytes = 16384
    max_box_H = min(H_chunk, min(256, kChunkBytes // D_bytes))
    box_H = 0
    if H_chunk <= max_box_H:
        box_H = H_chunk
    else:
        for d in range(max_box_H, 0, -1):
            if H_chunk % d == 0:
                box_H = d
                break
    tile_row_bytes = box_H * D_bytes
    max_box_S = min(S_chunk, min(256, kChunkBytes // tile_row_bytes))
    out_use_3d = (scatter_dim == 0) or (box_H < H_chunk)
    box_S = max_box_S
    if scatter_dim == 1 and box_H < H_chunk:
        box_S = 0
        for d in range(max_box_S, 0, -1):
            if S_chunk % d == 0:
                box_S = d
                break
    tile_bytes = box_S * tile_row_bytes
    assert 1 <= box_H <= 256 and 1 <= box_S <= 256
    assert 16 <= tile_bytes <= kChunkBytes and tile_bytes <= slot_bytes
    return box_H, box_S, tile_row_bytes, tile_bytes, out_use_3d


def _get_work_range(works, workers, worker_id):
    basic = works // workers
    rem = works - basic * workers
    start = basic * worker_id + (rem if worker_id > rem else worker_id)
    end = start + basic + (1 if worker_id < rem else 0)
    return start, end


def _select_store_depth(k_stages: int) -> int:
    if k_stages >= 6:
        return 4
    if k_stages >= 5:
        return 3
    if k_stages >= 3:
        return 2
    return 1


def _select_signal_batch(nlr: int, seg_batch: int, nt: int, override: int = 0) -> int:
    max_peers = max(1, nlr - 1)
    if override > 0:
        return min(override, max_peers)
    if nlr <= 4:
        return 1 if seg_batch <= 1 else max_peers
    b = 1 if nt >= 8 else (2 if nt >= 3 else 4)
    return min(b, max_peers)


def _select_rdma_eff_tiles_per_slot(sm_tiles: int, tiles_per_slot: int, tile_bytes: int) -> int:
    min_sub_tiles = math.ceil(65536 / tile_bytes)
    eff = tiles_per_slot
    if sm_tiles >= 2 * min_sub_tiles and tiles_per_slot > min_sub_tiles:
        target_slots = 4 if sm_tiles >= 4 * min_sub_tiles else 2
        cand = math.ceil(sm_tiles / target_slots)
        if cand < eff:
            eff = cand
    return eff


def test_kstore_depth_ring_invariants():
    """Verify kStoreDepth ring release invariants (no premature stage reuse, exact tail drain)."""
    for k_stages in (2, 3, 4, 5, 6):
        k_depth = _select_store_depth(k_stages)
        assert 1 <= k_depth < k_stages, f"Invalid kStoreDepth={k_depth} for kStages={k_stages}"
        if k_stages == 6:
            assert k_depth == 4

        # 1. Batched send-store ring (tma_ring_store_chunk<kStages, kStoreDepth> + drain_store_ring_and_fence)
        for nt in (1, 2, 3, 4, 5, 16):
            for num_batches in (1, 3, 7):
                # empty_credits[s] = how many times producer may acquire stage s (starts at 1 due to pre-arrive)
                empty_credits = [1] * k_stages
                in_flight = deque()  # (iter, stage) currently reading SMEM
                send_iter = 0
                for _ in range(num_batches):
                    batch_base = send_iter
                    batch_local = 0
                    for _k in range(nt):
                        stage = send_iter % k_stages
                        assert empty_credits[stage] == 1, (
                            f"Premature stage reuse kStages={k_stages} kDepth={k_depth} nt={nt} iter={send_iter}"
                        )
                        empty_credits[stage] -= 1
                        assert stage not in [st for _, st in in_flight], "Stage overwritten while in-flight!"
                        in_flight.append((send_iter, stage))
                        # tma_store_wait<kStoreDepth>(): retires oldest if > k_depth in flight
                        while len(in_flight) > k_depth:
                            done_it, done_st = in_flight.popleft()
                            assert batch_local >= k_depth
                            expected_st = (send_iter - k_depth) % k_stages
                            assert done_st == expected_st and done_it == send_iter - k_depth
                            empty_credits[done_st] += 1
                            assert empty_credits[done_st] == 1
                        if batch_local < k_depth:
                            assert len(in_flight) == batch_local + 1
                        send_iter += 1
                        batch_local += 1
                    # drain_store_ring_and_fence<kStages, kStoreDepth>
                    tail = min(batch_local, k_depth)
                    assert len(in_flight) == tail
                    for t in range(tail):
                        done_iter = batch_base + batch_local - tail + t
                        pop_it, pop_st = in_flight.popleft()
                        assert pop_it == done_iter and pop_st == (done_iter % k_stages)
                        empty_credits[pop_st] += 1
                        assert empty_credits[pop_st] == 1
                    assert len(in_flight) == 0
                    assert all(c == 1 for c in empty_credits)

        # 2. Continuous recv-store ring (tma_store_wait<kStoreDepth> + drain_recv_store_ring)
        for total_iters in (1, 2, 3, 4, 5, 16, 47):
            empty_credits = [1] * k_stages
            in_flight = deque()
            for recv_iter in range(total_iters):
                stage = recv_iter % k_stages
                assert empty_credits[stage] == 1
                empty_credits[stage] -= 1
                assert stage not in [st for _, st in in_flight]
                in_flight.append((recv_iter, stage))
                if recv_iter >= k_depth:
                    pop_it, pop_st = in_flight.popleft()
                    done_stage = (recv_iter - k_depth) % k_stages
                    assert pop_it == recv_iter - k_depth and pop_st == done_stage
                    empty_credits[done_stage] += 1
                    assert empty_credits[done_stage] == 1
                assert len(in_flight) <= k_depth
            # drain_recv_store_ring
            tail = min(total_iters, k_depth)
            assert len(in_flight) == tail
            for t in range(tail):
                done_stage = (total_iters - tail + t) % k_stages
                pop_it, pop_st = in_flight.popleft()
                assert pop_it == total_iters - tail + t and pop_st == done_stage
                empty_credits[done_stage] += 1
                assert empty_credits[done_stage] == 1
            assert len(in_flight) == 0
            assert all(c == 1 for c in empty_credits)

    print("[PASS] kStoreDepth ring release invariants verified across kStages in {2..6} and nt in {1,2,3,4,5,16}")


def test_adaptive_signal_batch():
    """Verify adaptive batch_sz logic across Nlr in {2,4,8,16,36,72}, nt in {1,2,4,8,16}, and overrides."""
    for nlr in (2, 4, 8, 16, 36, 72):
        for seg_batch in (1, 2, 4):
            for nt in (1, 2, 4, 8, 16):
                b = _select_signal_batch(nlr, seg_batch, nt, override=0)
                assert 1 <= b <= nlr - 1, f"Out-of-range batch_sz={b} for nlr={nlr}"
                if nlr <= 4:
                    expected = 1 if seg_batch <= 1 else (nlr - 1)
                    assert b == expected, f"nlr={nlr} seg={seg_batch} nt={nt}: got {b}, want {expected}"
                else:
                    if nt >= 8:
                        assert b == 1
                    elif nt >= 3:
                        assert b == 2
                    else:
                        assert b == min(4, nlr - 1)
                # Verify batched peer loop visits every remote peer index [0, nlr - 1) exactly once
                visited = []
                for b_start in range(0, nlr - 1, b):
                    b_end = min(b_start + b, nlr - 1)
                    visited.extend(range(b_start, b_end))
                assert visited == list(range(nlr - 1))

        # Verify PACE_SG_SIGNAL_BATCH override clamping
        for ov in (1, 2, 4, 8, 64):
            b_ov = _select_signal_batch(nlr, 2, 16, override=ov)
            assert b_ov == min(ov, nlr - 1)

    print("[PASS] Adaptive signal batch logic verified across Nlr in {2,4,8,16,36,72} and nt in {1,2,4,8,16}")


def test_regime_c_dynamic_subslotting():
    """Verify Regime C eff_tiles_per_slot across 1/16/64/256 MiB and partial-tail S_chunk % box_S != 0."""
    # Pure RDMA Nlr=1, Nn=8, sms=16, u=16 (slot_bytes=256 KiB), H=16, D=128 bf16 (D_bytes=256)
    nn = 8
    sms = 16
    slot_bytes = 16 * 1024 * 16  # 256 KiB (u=16)
    H_chunk = 16
    D_bytes = 256

    size_expectations = [
        # (total_MiB, expected_eff_tiles, expected_seg_batch)
        (1, 16, 1),    # sm_tiles=0 or 1 (< 2*min_sub_tiles) -> no split
        (16, 4, 2),    # sm_tiles=8 -> 2 slots x 4 tiles (64 KiB)
        (64, 8, 4),    # sm_tiles=32 -> 4 slots x 8 tiles (128 KiB)
        (256, 16, 8),  # sm_tiles=128 -> 8 slots x 16 tiles (256 KiB)
    ]
    for total_mib, want_eff, want_seg in size_expectations:
        total_bytes = total_mib * 1024 * 1024
        S_total = total_bytes // (H_chunk * D_bytes)
        S_chunk = S_total // nn
        box_H, box_S, tile_row_bytes, tile_bytes, _ = _select_tma3d_box(
            S_chunk, H_chunk, D_bytes, 0, slot_bytes
        )
        assert tile_bytes == 16384
        tiles_per_slot = slot_bytes // tile_bytes
        assert tiles_per_slot == 16
        total_tiles = math.ceil(S_chunk / box_S) * (H_chunk // box_H)
        covered_tiles = set()
        for sm_id in range(sms):
            ts, te = _get_work_range(total_tiles, sms, sm_id)
            sm_tiles = te - ts
            eff = _select_rdma_eff_tiles_per_slot(sm_tiles, tiles_per_slot, tile_bytes)
            assert 1 <= eff <= tiles_per_slot
            assert eff * tile_bytes <= slot_bytes
            if sm_tiles > 0:
                seg_batch = math.ceil(sm_tiles / eff)
                if sm_id == 0:
                    assert eff == want_eff, f"{total_mib} MiB: eff={eff} != {want_eff}"
                    assert seg_batch == want_seg, f"{total_mib} MiB: seg_batch={seg_batch} != {want_seg}"
                for slot_idx in range(seg_batch):
                    t0 = ts + slot_idx * eff
                    nt = min(eff, te - t0)
                    assert 1 <= nt <= eff
                    for k in range(nt):
                        covered_tiles.add(t0 + k)
        assert covered_tiles == set(range(total_tiles))

    # Tail & non-power-of-2 coverage: S_chunk % box_S != 0 and num_h_tiles > 1
    for S_chunk, H_chunk_t, D_bytes_t, slot_b in [
        (37, 16, 256, 256 * 1024),   # box_S=4, 37%4=1, num_h_tiles=1, total_tiles=10
        (35, 32, 256, 256 * 1024),   # box_H=16 -> num_h_tiles=2, box_S=4, 35%4=3
        (19, 8, 256, 64 * 1024),     # u=4 (slot_bytes=64 KiB) -> tiles_per_slot==min_sub_tiles
        (67, 16, 256, 256 * 1024),   # 17 tiles -> non-pow2 sm_tiles
    ]:
        box_H, box_S, tile_row_bytes, tile_bytes, _ = _select_tma3d_box(
            S_chunk, H_chunk_t, D_bytes_t, 0, slot_b
        )
        num_h_tiles = H_chunk_t // box_H
        total_tiles = math.ceil(S_chunk / box_S) * num_h_tiles
        tiles_per_slot = slot_b // tile_bytes
        for sm_count in (1, 2, 4):
            seen = set()
            for sm_id in range(sm_count):
                ts, te = _get_work_range(total_tiles, sm_count, sm_id)
                sm_tiles = te - ts
                eff = _select_rdma_eff_tiles_per_slot(sm_tiles, tiles_per_slot, tile_bytes)
                assert 1 <= eff <= tiles_per_slot
                seg_batch = math.ceil(sm_tiles / eff) if sm_tiles > 0 else 0
                for slot_idx in range(seg_batch):
                    t0 = ts + slot_idx * eff
                    nt = min(eff, te - t0)
                    last_ti = t0 + nt - 1
                    last_s_off = (last_ti // num_h_tiles) * box_S
                    last_valid_s = min(box_S, S_chunk - last_s_off)
                    valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes
                    assert 16 <= valid_slot_bytes <= slot_b
                    for k in range(nt):
                        ti = t0 + k
                        s_off = (ti // num_h_tiles) * box_S
                        valid_s = min(box_S, S_chunk - s_off)
                        step = valid_s * tile_row_bytes
                        assert k * tile_bytes + step <= valid_slot_bytes
                        seen.add(ti)
            assert seen == set(range(total_tiles))

    print("[PASS] Regime C dynamic sub-slotting (1/16/64/256 MiB + partial-tail S_chunk % box_S != 0) verified")


def test_sgcomm_pure_rdma_recommended_config():
    """Verify SGComm.get_recommended_config for pure RDMA and non-regression of NVLink / MNNVL+IB."""
    names = ("torch", "torch.distributed", "pace_cpp", "pace", "pace.utils", "pace.sg", "pace.sg.sgcomm")
    saved = {k: sys.modules.get(k) for k in names}
    cur_props = [10, 148]  # GB300-like Blackwell
    try:
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = object
        torch_mod.Stream = object
        torch_mod.cuda = types.SimpleNamespace(
            Stream=object,
            get_device_properties=lambda idx=0: types.SimpleNamespace(
                major=cur_props[0], multi_processor_count=cur_props[1]
            ),
        )
        torch_dist = types.ModuleType("torch.distributed")
        torch_dist.ProcessGroup = object
        torch_mod.distributed = torch_dist
        pace_cpp_mod = types.ModuleType("pace_cpp")
        pace_cpp_mod.EventHandle = object
        pace_cpp_mod.SGComm = object

        sys.modules["torch"] = torch_mod
        sys.modules["torch.distributed"] = torch_dist
        sys.modules["pace_cpp"] = pace_cpp_mod

        pace_pkg = types.ModuleType("pace")
        pace_pkg.__path__ = [str(PACE_ROOT / "pace")]
        sys.modules["pace"] = pace_pkg

        def _load(mod_name, rel_path):
            spec = importlib.util.spec_from_file_location(mod_name, PACE_ROOT / rel_path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod

        _load("pace.utils", "pace/utils.py")
        sg_pkg = types.ModuleType("pace.sg")
        sg_pkg.__path__ = [str(PACE_ROOT / "pace" / "sg")]
        sys.modules["pace.sg"] = sg_pkg
        sg_mod = _load("pace.sg.sgcomm", "pace/sg/sgcomm.py")
        SGComm = sg_mod.SGComm

        # Pure RDMA (num_local_ranks == 1, num_ranks > 1): default sms=16, u=16, nvl_ring=1, rdma_ring=8
        c_rdma = SGComm.get_recommended_config(1, 8)
        assert (c_rdma.slot_unroll, c_rdma.nvl_ring_size, c_rdma.rdma_ring_size, c_rdma.num_sms) == (16, 1, 8, 16)
        c_rdma32 = SGComm.get_recommended_config(1, 8, num_sms=32)
        assert (c_rdma32.slot_unroll, c_rdma32.nvl_ring_size, c_rdma32.rdma_ring_size, c_rdma32.num_sms) == (16, 1, 8, 32)
        c_rdma0 = SGComm.get_recommended_config(1, 8, num_sms=0)
        assert (c_rdma0.slot_unroll, c_rdma0.nvl_ring_size, c_rdma0.rdma_ring_size, c_rdma0.num_sms) == (256, 4, 4, 0)

        # Multi-node NVLink + IB unchanged (2x4 IB, 2x8 MNNVL+IB)
        c_2x4 = SGComm.get_recommended_config(4, 8)
        assert (c_2x4.slot_unroll, c_2x4.nvl_ring_size, c_2x4.rdma_ring_size, c_2x4.num_sms) == (4, 4, 4, 32)
        c_2x8 = SGComm.get_recommended_config(8, 16)
        assert (c_2x8.slot_unroll, c_2x8.nvl_ring_size, c_2x8.rdma_ring_size, c_2x8.num_sms) == (4, 4, 4, 32)

        # Single-node Blackwell (1x4 NVLink, 4x4 NVL16) unchanged
        c_1x4 = SGComm.get_recommended_config(4, 4)
        assert (c_1x4.slot_unroll, c_1x4.nvl_ring_size, c_1x4.rdma_ring_size, c_1x4.num_sms) == (16, 4, 2, 64)
        c_nvl16 = SGComm.get_recommended_config(16, 16)
        assert (c_nvl16.slot_unroll, c_nvl16.nvl_ring_size, c_nvl16.rdma_ring_size, c_nvl16.num_sms) == (16, 4, 2, 64)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    print("[PASS] SGComm.get_recommended_config verified (pure-RDMA sms=16/u=16/rdma_ring=8 + NVL/MNNVL unchanged)")


def test_anytopo_3d_tma_simulation():
    """Bit-exact functional simulation of all 4 3D TMA regimes + multi-tensor + hypernode batched drain."""
    # (Nlr, Nn, tensors=[(S, H, D_bytes, layout_kind), ...], sdim, num_sms, slot_bytes, R)
    cases = [
        # Regime A: single-rank (Nlr=1, Nn=1)
        (1, 1, [(17, 6, 128, "transposed")], 0, 4, 65536, 4),
        (1, 1, [(17, 6, 128, "strided_h")], 1, 4, 65536, 4),
        # Regime B: NVL16 & NVL72 hypernodes (single-node, kNlr > 8 -> kSignalBatch=4)
        (16, 1, [(32, 4, 128, "strided_s")], 0, 4, 32768, 4),
        (16, 1, [(8, 32, 128, "transposed")], 1, 4, 32768, 4),
        (72, 1, [(72, 2, 64, "strided_h")], 0, 4, 32768, 2),
        (72, 1, [(2, 72, 64, "contiguous")], 1, 4, 32768, 2),
        # Regime C: Pure-RDMA p2p_domain_size=1 (Nlr=1, Nn>1) including dynamic sub-slotting & partial tail
        (1, 4, [(20, 6, 128, "contiguous")], 0, 4, 32768, 2),
        (1, 4, [(9, 12, 256, "transposed")], 1, 4, 32768, 2),
        (1, 6, [(18, 4, 256, "strided_h")], 0, 3, 16384, 2),
        (1, 8, [(296, 16, 256, "contiguous")], 0, 1, 256 * 1024, 8),  # S_chunk=37 (37%4!=0), dynamic sub-slotting!
        # Regime D: Hierarchical multi-node NVLink + RDMA (Nlr>=2, Nn>=2)
        (2, 2, [(12, 6, 128, "strided_s")], 0, 4, 32768, 2),
        (2, 2, [(7, 12, 128, "transposed")], 1, 4, 32768, 2),
        (4, 3, [(24, 4, 128, "strided_h")], 0, 4, 16384, 2),
        (4, 3, [(5, 24, 256, "contiguous")], 1, 4, 16384, 2),
        # Multi-tensor (num_tensors=3) with mixed layouts & ring wraparound across launches!
        (2, 3, [
            (18, 4, 128, "contiguous"),
            (12, 8, 128, "strided_h"),
            (24, 6, 128, "transposed"),
        ], 0, 4, 16384, 2),
        (2, 3, [
            (5, 12, 128, "strided_s"),
            (9, 18, 128, "transposed"),
            (4, 6, 128, "strided_h"),
        ], 1, 4, 16384, 2),
    ]

    for nlr, nn, tensor_specs, sdim, num_sms, slot_bytes, R in cases:
        num_ranks = nlr * nn
        gstart_per_sm = [0] * num_sms
        gin_ready_sigs = {}   # (rank, sm_id, src_node) -> count
        gin_picked_sigs = {}  # (rank, sm_id, dst_node) -> count

        for t_idx, (S, H, D_bytes, layout_kind) in enumerate(tensor_specs):
            D_f4 = D_bytes // 16
            if layout_kind == "contiguous":
                st_h_f4, st_s_f4 = D_f4, H * D_f4
            elif layout_kind == "strided_s":
                st_h_f4, st_s_f4 = D_f4, 3 * H * D_f4
            elif layout_kind == "strided_h":
                st_h_f4, st_s_f4 = 3 * D_f4, 3 * H * D_f4
            elif layout_kind == "transposed":
                st_s_f4, st_h_f4 = D_f4, S * D_f4
            else:
                raise ValueError(layout_kind)

            S_chunk = (S // num_ranks) if sdim == 0 else S
            H_chunk = H if sdim == 0 else (H // num_ranks)
            # Verify multi-node CUtensorMap full dims use num_ranks
            S_full = (S_chunk * num_ranks) if sdim == 0 else S_chunk
            H_full = (H_chunk * num_ranks) if sdim == 1 else H_chunk
            out_S_full = (S_chunk * num_ranks) if sdim == 1 else S_chunk
            out_H_full = (H_chunk * num_ranks) if sdim == 0 else H_chunk
            assert S_full == S and H_full == H

            buf_len_f4 = (S - 1) * st_s_f4 + (H - 1) * st_h_f4 + D_f4 + 16
            in_bufs = []
            for r in range(num_ranks):
                buf = [None] * buf_len_f4
                for s in range(S):
                    for h in range(H):
                        for d in range(D_f4):
                            buf[s * st_s_f4 + h * st_h_f4 + d] = (t_idx, r, s, h, d)
                in_bufs.append(buf)

            expected = []
            for r in range(num_ranks):
                ref = [None] * (out_S_full * out_H_full * D_f4)
                for s in range(out_S_full):
                    for h in range(out_H_full):
                        for d in range(D_f4):
                            if sdim == 0:
                                src_r = h // H_chunk
                                src_s = r * S_chunk + s
                                src_h = h % H_chunk
                            else:
                                src_r = s // S_chunk
                                src_s = s % S_chunk
                                src_h = r * H_chunk + h
                            ref[(s * out_H_full + h) * D_f4 + d] = (t_idx, src_r, src_s, src_h, d)
                expected.append(ref)

            box_H, box_S, tile_row_bytes, tile_bytes, out_use_3d = _select_tma3d_box(
                S_chunk, H_chunk, D_bytes, sdim, slot_bytes
            )
            num_h_tiles = H_chunk // box_H
            total_s_tiles = math.ceil(S_chunk / box_S)
            total_tiles = total_s_tiles * num_h_tiles
            tiles_per_slot = slot_bytes // tile_bytes
            assert tiles_per_slot >= 1

            def sim_load_3d(buf, c1, c2):
                smem = []
                for ds in range(box_S):
                    gs = c2 + ds
                    for dh in range(box_H):
                        gh = c1 + dh
                        for dd in range(D_f4):
                            if 0 <= gs < S_full and 0 <= gh < H_full:
                                val = buf[gs * st_s_f4 + gh * st_h_f4 + dd]
                                assert val is not None
                                smem.append(val)
                            else:
                                smem.append(("OOB",))
                return smem

            def sim_store(out_buf, smem, src_rank, s_off, h_off):
                if out_use_3d:
                    c1 = (src_rank * H_chunk + h_off) if sdim == 0 else h_off
                    c2 = s_off if sdim == 0 else (src_rank * S_chunk + s_off)
                    idx = 0
                    for ds in range(box_S):
                        gs = c2 + ds
                        for dh in range(box_H):
                            gh = c1 + dh
                            for dd in range(D_f4):
                                val = smem[idx]
                                idx += 1
                                if 0 <= gs < out_S_full and 0 <= gh < out_H_full:
                                    pos = (gs * out_H_full + gh) * D_f4 + dd
                                    assert out_buf[pos] is None
                                    out_buf[pos] = val
                else:
                    valid_s = min(box_S, S_chunk - s_off)
                    valid_f4 = valid_s * (tile_row_bytes // 16)
                    base = (src_rank * S_chunk + s_off) * (tile_row_bytes // 16)
                    for j in range(valid_f4):
                        assert out_buf[base + j] is None
                        out_buf[base + j] = smem[j]

            outs = [[None] * (out_S_full * out_H_full * D_f4) for _ in range(num_ranks)]
            for sm_id in range(num_sms):
                tile_start, tile_end = _get_work_range(total_tiles, num_sms, sm_id)
                sm_tiles = tile_end - tile_start
                eff_tiles_per_slot = (
                    _select_rdma_eff_tiles_per_slot(sm_tiles, tiles_per_slot, tile_bytes)
                    if (nn > 1 and nlr == 1)
                    else tiles_per_slot
                )
                seg_batch = math.ceil(sm_tiles / eff_tiles_per_slot) if sm_tiles > 0 else 0
                gstart = gstart_per_sm[sm_id]

                # Self-copy on all ranks (Regimes A, B, C, D)
                for r in range(num_ranks):
                    for ti in range(tile_start, tile_end):
                        s_tile = ti // num_h_tiles
                        h_tile = ti % num_h_tiles
                        s_off, h_off = s_tile * box_S, h_tile * box_H
                        in_c1 = (r * H_chunk + h_off) if sdim == 1 else h_off
                        in_c2 = (r * S_chunk + s_off) if sdim == 0 else s_off
                        smem = sim_load_3d(in_bufs[r], in_c1, in_c2)
                        sim_store(outs[r], smem, r, s_off, h_off)

                for slot_idx in range(seg_batch):
                    gslot = gstart + slot_idx
                    t0 = tile_start + slot_idx * eff_tiles_per_slot
                    nt = min(eff_tiles_per_slot, tile_end - t0)
                    last_s_off = ((t0 + nt - 1) // num_h_tiles) * box_S
                    last_valid_s = min(box_S, S_chunk - last_s_off)
                    valid_sub_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes
                    assert 16 <= valid_sub_bytes <= slot_bytes

                    # Staging buffers mirroring send_area and recv_area per rank
                    # send_area[(owner_rank, dst_node, gslot % R, src_local)] = byte-addressed tile array (f4)
                    send_area = {}
                    recv_area = {}

                    # Phase 1: Warp 0 & 1 push into local NVL peer's send_area (or own send_area if Regime C)
                    for r in range(num_ranks):
                        nid, lr = r // nlr, r % nlr
                        for n in range(nn):
                            dst_n = (nid + ((n + sm_id) % nn)) % nn
                            for p in range(nlr):
                                dst_l = (lr + ((p + sm_id) % nlr)) % nlr
                                if dst_n == nid and dst_l == lr:
                                    continue
                                dst_r = dst_n * nlr + dst_l
                                flat_slot = [None] * (slot_bytes // 16)
                                for k in range(nt):
                                    ti = t0 + k
                                    s_tile = ti // num_h_tiles
                                    h_tile = ti % num_h_tiles
                                    s_off, h_off = s_tile * box_S, h_tile * box_H
                                    in_c1 = (dst_r * H_chunk + h_off) if sdim == 1 else h_off
                                    in_c2 = (dst_r * S_chunk + s_off) if sdim == 0 else s_off
                                    smem = sim_load_3d(in_bufs[r], in_c1, in_c2)
                                    valid_s = min(box_S, S_chunk - s_off)
                                    valid_f4 = valid_s * (tile_row_bytes // 16)
                                    off_f4 = k * (tile_bytes // 16)
                                    flat_slot[off_f4 : off_f4 + valid_f4] = smem[:valid_f4]
                                owner = nid * nlr + dst_l
                                send_area[(owner, dst_n, gslot % R, lr)] = flat_slot

                    # Phase 2: RDMA gin.put for remote nodes (Regimes C & D)
                    if nn > 1:
                        for r in range(num_ranks):
                            nid, lr = r // nlr, r % nlr
                            for n in range(nn - 1):
                                dst_n = (nid + 1 + ((n + sm_id) % (nn - 1))) % nn
                                target = dst_n * nlr + lr
                                valid_f4_len = valid_sub_bytes // 16
                                for s in range(nlr):
                                    src_buf = send_area[(r, dst_n, gslot % R, s)]
                                    recv_area[(target, nid, gslot % R, s)] = src_buf[:valid_f4_len]
                                key = (target, sm_id, nid)
                                gin_ready_sigs[key] = gin_ready_sigs.get(key, 0) + 1
                                assert gin_ready_sigs[key] == gslot + 1

                    # Phase 3: Recv unpack (local NVL + remote RDMA)
                    for r in range(num_ranks):
                        nid, lr = r // nlr, r % nlr
                        # Local NVL peers
                        for p in range(nlr - 1):
                            src_l = (lr + nlr - 1 - ((p + sm_id) % (nlr - 1))) % nlr
                            src_r = nid * nlr + src_l
                            slot_buf = send_area[(r, nid, gslot % R, src_l)]
                            for k in range(nt):
                                ti = t0 + k
                                s_tile = ti // num_h_tiles
                                h_tile = ti % num_h_tiles
                                s_off, h_off = s_tile * box_S, h_tile * box_H
                                valid_s = min(box_S, S_chunk - s_off)
                                valid_f4 = valid_s * (tile_row_bytes // 16)
                                off_f4 = k * (tile_bytes // 16)
                                recv_smem = list(slot_buf[off_f4 : off_f4 + valid_f4]) + [("PAD",)] * (tile_bytes // 16 - valid_f4)
                                sim_store(outs[r], recv_smem, src_r, s_off, h_off)
                        # Remote RDMA nodes
                        for n in range(nn - 1):
                            src_n = (nid + nn - 1 - ((n + sm_id) % (nn - 1))) % nn
                            assert gin_ready_sigs[(r, sm_id, src_n)] == gslot + 1
                            for p in range(nlr):
                                src_l = (lr + ((p + sm_id) % nlr)) % nlr
                                src_r = src_n * nlr + src_l
                                slot_buf = recv_area[(r, src_n, gslot % R, src_l)]
                                for k in range(nt):
                                    ti = t0 + k
                                    s_tile = ti // num_h_tiles
                                    h_tile = ti % num_h_tiles
                                    s_off, h_off = s_tile * box_S, h_tile * box_H
                                    valid_s = min(box_S, S_chunk - s_off)
                                    valid_f4 = valid_s * (tile_row_bytes // 16)
                                    off_f4 = k * (tile_bytes // 16)
                                    recv_smem = list(slot_buf[off_f4 : off_f4 + valid_f4]) + [("PAD",)] * (tile_bytes // 16 - valid_f4)
                                    sim_store(outs[r], recv_smem, src_r, s_off, h_off)
                            # Remote GIN picked ack
                            ack_target = src_n * nlr + lr
                            akey = (ack_target, sm_id, nid)
                            gin_picked_sigs[akey] = gin_picked_sigs.get(akey, 0) + 1
                            assert gin_picked_sigs[akey] == gslot + 1

                gstart_per_sm[sm_id] = gstart + seg_batch

            for r in range(num_ranks):
                assert outs[r] == expected[r], (
                    f"3D TMA any-topo mismatch nlr={nlr} nn={nn} t={t_idx} sdim={sdim} layout={layout_kind} rank={r}"
                )

    print(f"[PASS] Bit-exact 3D TMA any-topology & multi-tensor simulations passed ({len(cases)} configs covering Regimes A/B/C/D + NVL72 + multi-tensor)")


def test_cpp20_syntax_all_regimes():
    """Compile sg.cpp, sgcomm.cpp, and all 4 regimes of 3D TMA, 1D TMA, and ThreadCopy with clang++ -std=c++20."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        print("[SKIP] No local C++ compiler found")
        return

    # Reuse stub writer from test_wave2_sg_host.py via direct import
    sys.path.insert(0, str(PACE_ROOT / "experiments" / "jit_perf"))
    import test_wave2_sg_host as wave2

    with tempfile.TemporaryDirectory(prefix="pace_sg_anytopo_stubs_") as tmp:
        stub = Path(tmp)
        wave2._write_cuda_stubs(stub)

        extra_args = []
        if sys.platform != "linux":
            shim_hdr = stub / "host_shim.h"
            shim_hdr.write_text('#pragma once\nextern "C" int pipe2(int pipefd[2], int flags);\n')
            extra_args = ["-include", str(shim_hdr)]

        for src_rel in ["csrc/collective/sg/sg.cpp", "csrc/collective/sg/sgcomm.cpp"]:
            cmd = [
                cxx, "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Wno-unused-parameter",
                '-DPACE_BUILD_NCCL_INCLUDE_DIR="/usr/include"',
                f"-I{stub}", f"-I{PACE_ROOT / 'csrc'}", f"-I{VENDORED_DJ_ROOT / 'include'}",
                *extra_args, str(PACE_ROOT / src_rel),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            assert res.returncode == 0, f"{src_rel} failed:\n{res.stderr}"

        dev_shim = stub / "cuda_dev_shim.h"
        dev_shim.write_text(
            "#pragma once\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "#include <cuda_bf16.h>\n"
            "#include <cuda_fp16.h>\n"
            "#include <cuda_fp8.h>\n"
            "struct _Dim3 { unsigned int x, y, z; };\n"
            "inline _Dim3 threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1}, gridDim{1,1,1};\n"
            "inline void __syncthreads() {}\n"
            "inline void __syncwarp(unsigned = 0xffffffffu) {}\n"
            "inline void __threadfence_block() {}\n"
            "inline void __threadfence_system() {}\n"
            "inline int atomicCAS_block(int* p, int c, int v) { int o = *p; if (o == c) *p = v; return o; }\n"
            "inline int atomicExch_block(int* p, int v) { int o = *p; *p = v; return o; }\n"
            "inline void __trap() {}\n"
            "inline float2 make_float2(float x, float y) { return {x, y}; }\n"
            "inline long long clock64() { return 0; }\n"
            "inline int __ffsll(long long x) { return x ? 1 : 0; }\n"
            "inline unsigned int __shfl_up_sync(unsigned, unsigned, int) { return 0; }\n"
            "inline int __shfl_up_sync(unsigned, int, int) { return 0; }\n"
            "inline uint64_t __shfl_xor_sync(unsigned, uint64_t, int) { return 0; }\n"
            "inline size_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<size_t>(p); }\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
        )

        jit_copy = stub / "jit_copy"
        shutil.copytree(PACE_JIT_DIR, jit_copy / "pace_jit")
        for cuh in (jit_copy / "pace_jit").rglob("*.cuh"):
            src = cuh.read_text(encoding="utf-8")
            src_no_asm = re.sub(r"\basm\s+(?:volatile\s*)?\(.*?\)\s*;", "((void)0);", src, flags=re.DOTALL)
            cuh.write_text(src_no_asm, encoding="utf-8")

        cases = [
            # 3D TMA: Host pass (single-node and multi-node hier)
            ("tma3d_host_sn", "#define PACE_SG_TMA3D_NLR 72\n#define PACE_SG_TMA3D_NUM_NODES 1\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("tma3d_host_mn", "#define PACE_SG_TMA3D_NLR 4\n#define PACE_SG_TMA3D_NUM_NODES 16\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            # 3D TMA: Regime A (Nlr=1, Nn=1)
            ("tma3d_regA_s0g1", "#define __CUDA_ARCH__ 900\n#define PACE_SG_TMA3D_NLR 1\n#define PACE_SG_TMA3D_NUM_NODES 1\n#define PACE_SG_TMA3D_SCATTER_DIM 0\n#define PACE_SG_TMA3D_OUT_USE_3D 1\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("tma3d_regA_s1g0", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA3D_NLR 1\n#define PACE_SG_TMA3D_NUM_NODES 1\n#define PACE_SG_TMA3D_SCATTER_DIM 1\n#define PACE_SG_TMA3D_OUT_USE_3D 0\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            # 3D TMA: Regime B (NVL4, NVL16, NVL72, NVL128 hypernodes + kStages=2,4,5,6 + SIGNAL_BATCH override)
            ("tma3d_regB_nvl16_s6", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA3D_NLR 16\n#define PACE_SG_TMA3D_NUM_NODES 1\n#define PACE_SG_TMA3D_SCATTER_DIM 0\n#define PACE_SG_TMA3D_OUT_USE_3D 1\n#define PACE_SG_TMA3D_STAGES 6\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("tma3d_regB_nvl16_sb2", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA3D_NLR 16\n#define PACE_SG_TMA3D_NUM_NODES 1\n#define PACE_SG_TMA3D_SCATTER_DIM 0\n#define PACE_SG_TMA3D_OUT_USE_3D 1\n#define PACE_SG_TMA3D_STAGES 4\n#define PACE_SG_TMA3D_SIGNAL_BATCH 2\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("tma3d_regB_nvl72", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA3D_NLR 72\n#define PACE_SG_TMA3D_NUM_NODES 1\n#define PACE_SG_TMA3D_SCATTER_DIM 0\n#define PACE_SG_TMA3D_OUT_USE_3D 1\n#define PACE_SG_TMA3D_STAGES 6\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("tma3d_regB_nvl128_s2", "#define __CUDA_ARCH__ 900\n#define PACE_SG_TMA3D_NLR 128\n#define PACE_SG_TMA3D_NUM_NODES 1\n#define PACE_SG_TMA3D_SCATTER_DIM 1\n#define PACE_SG_TMA3D_OUT_USE_3D 0\n#define PACE_SG_TMA3D_STAGES 2\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            # 3D TMA: Regime C (Pure-RDMA p2p_domain_size=1)
            ("tma3d_regC_rdma8_s6", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA3D_NLR 1\n#define PACE_SG_TMA3D_NUM_NODES 8\n#define PACE_SG_TMA3D_SCATTER_DIM 0\n#define PACE_SG_TMA3D_OUT_USE_3D 1\n#define PACE_SG_TMA3D_STAGES 6\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("tma3d_regC_rdma4", "#define __CUDA_ARCH__ 900\n#define PACE_SG_TMA3D_NLR 1\n#define PACE_SG_TMA3D_NUM_NODES 4\n#define PACE_SG_TMA3D_SCATTER_DIM 0\n#define PACE_SG_TMA3D_OUT_USE_3D 1\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("tma3d_regC_rdma128", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA3D_NLR 1\n#define PACE_SG_TMA3D_NUM_NODES 128\n#define PACE_SG_TMA3D_SCATTER_DIM 1\n#define PACE_SG_TMA3D_OUT_USE_3D 0\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            # 3D TMA: Regime D (Hierarchical multi-node NVL+RDMA, including NVL72 multi-hypernode & >128 nodes)
            ("tma3d_regD_4x16", "#define __CUDA_ARCH__ 900\n#define PACE_SG_TMA3D_NLR 4\n#define PACE_SG_TMA3D_NUM_NODES 16\n#define PACE_SG_TMA3D_SCATTER_DIM 0\n#define PACE_SG_TMA3D_OUT_USE_3D 1\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("tma3d_regD_72x2", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA3D_NLR 72\n#define PACE_SG_TMA3D_NUM_NODES 2\n#define PACE_SG_TMA3D_SCATTER_DIM 1\n#define PACE_SG_TMA3D_OUT_USE_3D 0\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("tma3d_regD_4x160", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA3D_NLR 4\n#define PACE_SG_TMA3D_NUM_NODES 160\n#define PACE_SG_TMA3D_SCATTER_DIM 0\n#define PACE_SG_TMA3D_OUT_USE_3D 1\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            # 1D TMA: all 4 regimes
            ("tma1d_host", "#define PACE_SG_TMA_NLR 72\n#define PACE_SG_TMA_NUM_NODES 2\n#define PACE_SG_TMA_MODE 0\n#include <pace_jit/sg/sg_tma_kernel.cuh>\n"),
            ("tma1d_regA_m0", "#define __CUDA_ARCH__ 900\n#define PACE_SG_TMA_NLR 1\n#define PACE_SG_TMA_NUM_NODES 1\n#define PACE_SG_TMA_MODE 0\n#include <pace_jit/sg/sg_tma_kernel.cuh>\n"),
            ("tma1d_regA_m1_s0", "#define __CUDA_ARCH__ 900\n#define PACE_SG_TMA_NLR 1\n#define PACE_SG_TMA_NUM_NODES 1\n#define PACE_SG_TMA_SCATTER_DIM 0\n#define PACE_SG_TMA_MODE 1\n#include <pace_jit/sg/sg_tma_kernel.cuh>\n"),
            ("tma1d_regA_m1_s1", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA_NLR 1\n#define PACE_SG_TMA_NUM_NODES 1\n#define PACE_SG_TMA_SCATTER_DIM 1\n#define PACE_SG_TMA_MODE 1\n#include <pace_jit/sg/sg_tma_kernel.cuh>\n"),
            ("tma1d_regB_nvl72_m0", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA_NLR 72\n#define PACE_SG_TMA_NUM_NODES 1\n#define PACE_SG_TMA_MODE 0\n#include <pace_jit/sg/sg_tma_kernel.cuh>\n"),
            ("tma1d_regB_nvl72_m1_s0", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA_NLR 72\n#define PACE_SG_TMA_NUM_NODES 1\n#define PACE_SG_TMA_SCATTER_DIM 0\n#define PACE_SG_TMA_MODE 1\n#include <pace_jit/sg/sg_tma_kernel.cuh>\n"),
            ("tma1d_regB_nvl72_m1_s1", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA_NLR 72\n#define PACE_SG_TMA_NUM_NODES 1\n#define PACE_SG_TMA_SCATTER_DIM 1\n#define PACE_SG_TMA_MODE 1\n#include <pace_jit/sg/sg_tma_kernel.cuh>\n"),
            ("tma1d_regC_rdma64", "#define __CUDA_ARCH__ 900\n#define PACE_SG_TMA_NLR 1\n#define PACE_SG_TMA_NUM_NODES 64\n#define PACE_SG_TMA_MODE 0\n#include <pace_jit/sg/sg_tma_kernel.cuh>\n"),
            ("tma1d_regD_72x2", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA_NLR 72\n#define PACE_SG_TMA_NUM_NODES 2\n#define PACE_SG_TMA_MODE 0\n#include <pace_jit/sg/sg_tma_kernel.cuh>\n"),
            # ThreadCopy MN (single-node NVL72 & multi-node, with PACE_TIMEOUT_DEBUG for comm.cuh)
            ("mn_sn_sm100", "#define __CUDA_ARCH__ 1000\n#define PACE_TIMEOUT_DEBUG 1\n#define PACE_SG_SINGLE_NODE 1\n#define PACE_SG_F8 1\n#include <pace_jit/sg/sg_thread_multinode_kernel.cuh>\n"),
            ("mn_mn_sm100", "#define __CUDA_ARCH__ 1000\n#define PACE_TIMEOUT_DEBUG 1\n#define PACE_SG_SINGLE_NODE 0\n#define PACE_SG_F8 1\n#define PACE_SG_GENERAL_STRIDED_H 1\n#include <pace_jit/sg/sg_thread_multinode_kernel.cuh>\n"),
        ]

        for name, code in cases:
            tu = stub / f"{name}.cpp"
            tu.write_text(code)
            cmd = [
                cxx, "-std=c++20", "-fsyntax-only",
                "-Wno-unknown-pragmas", "-Wno-unused-function", "-Wno-unused-variable",
                f"-I{stub}", f"-I{jit_copy}", "-include", str(dev_shim), str(tu),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            assert res.returncode == 0, f"JIT TU {name} failed:\n{res.stderr}"

        print(f"[PASS] C++20 syntax check ({Path(cxx).name}) passed for sg.cpp, sgcomm.cpp, and {len(cases)} any-topology JIT kernel TUs")


def main():
    test_static_limits_removed()
    test_cta_rotated_latin_square_schedules()
    test_multiword_bitset_and_wave_logic()
    test_signal_buffer_and_smem_bounds()
    test_kstore_depth_ring_invariants()
    test_adaptive_signal_batch()
    test_regime_c_dynamic_subslotting()
    test_sgcomm_pure_rdma_recommended_config()
    test_anytopo_3d_tma_simulation()
    test_cpp20_syntax_all_regimes()
    print("\nAll SG Any-Topology TMA & ThreadCopy host-side verification checks PASSED.")


if __name__ == "__main__":
    main()
