#!/usr/bin/env python3
"""Host-side (pure-CPU) verification suite for PACE Wave 2 RS migration."""

import ast
import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

PACE_ROOT = Path(__file__).resolve().parents[2]
JIT_INCLUDE_ROOT = PACE_ROOT / "pace" / "include"
PACE_JIT_DIR = JIT_INCLUDE_ROOT / "pace_jit"
RS_JIT_DIR = PACE_JIT_DIR / "rs"
RS_CSRC_DIR = PACE_ROOT / "csrc" / "collective" / "rs"
VENDORED_DJ_ROOT = PACE_ROOT / "csrc" / "third_party" / "deep_jit"


def parse_deep_jit_include(line: str):
    """Mirror deep_jit::Parser::parse_include strictly."""
    s = line.lstrip(" \t\f\v")
    if not s.startswith("#"):
        return None
    s = s[1:].lstrip(" \t\f\v")
    if not s.startswith("include"):
        return None
    s = s[len("include"):].lstrip(" \t\f\v")
    if not s or s[0] not in ("<", '"'):
        return None
    closing = -1
    for i in range(1, len(s)):
        if s[i] in (">", '"'):
            closing = i
            break
    if closing == -1:
        return None
    include_token = s[: closing + 1]
    filename = s[1:closing]
    if (
        s[0] != "<"
        or s[closing] != ">"
        or not filename
        or filename[0] in " \t\f\v"
        or filename[-1] in " \t\f\v"
    ):
        raise AssertionError(f"DeepJIT parser rejects non-standard include: {include_token!r}")
    return filename


def test_file_migration():
    assert not (RS_CSRC_DIR / "rs.cu").exists(), "Legacy rs.cu must be deleted"
    assert not (RS_CSRC_DIR / "rs_kernels.cuh").exists(), "Legacy rs_kernels.cuh must be deleted"
    assert not (PACE_ROOT / "scripts" / "gen_rs_inst.py").exists(), "Legacy scripts/gen_rs_inst.py must be deleted"
    assert (RS_CSRC_DIR / "rs.cpp").is_file(), "Missing pure C++20 rs.cpp"
    assert (RS_CSRC_DIR / "rs.cuh").is_file(), "Missing rs.cuh"
    assert (RS_CSRC_DIR / "rscomm.cpp").is_file(), "Missing rscomm.cpp"

    expected_jit = {
        "rs_common.cuh",
        "rs_tma_ring_kernel.cuh",
        "rs_thread_ring_kernel.cuh",
    }
    assert RS_JIT_DIR.is_dir(), f"Missing {RS_JIT_DIR}"
    found = {p.name for p in RS_JIT_DIR.glob("*.cuh")}
    missing = expected_jit - found
    assert not missing, f"Missing expected RS JIT headers: {missing}"
    print("[PASS] File migration verified (rs.cu, rs_kernels.cuh, gen_rs_inst.py deleted; rs.cpp + JIT headers present)")


def test_jit_headers_and_single_kernel_rule():
    all_headers = sorted(PACE_JIT_DIR.rglob("*.cuh"))
    graph = {}
    for hdr in all_headers:
        rel = hdr.relative_to(JIT_INCLUDE_ROOT).as_posix()
        deps = []
        text = hdr.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            try:
                inc = parse_deep_jit_include(line)
            except AssertionError as exc:
                raise AssertionError(f"{rel}:{lineno}: {exc}") from exc
            if inc is not None and inc.startswith("pace_jit/"):
                target = JIT_INCLUDE_ROOT / inc
                assert target.is_file(), f"{rel}:{lineno}: missing tracked include <{inc}>"
                deps.append(inc)
        graph[rel] = deps

    # Acyclic include graph check
    visiting, visited = set(), set()

    def dfs(node):
        if node in visited:
            return
        assert node not in visiting, f"Circular include detected involving {node}"
        visiting.add(node)
        for dep in graph.get(node, []):
            dfs(dep)
        visiting.remove(node)
        visited.add(node)

    for node in graph:
        dfs(node)

    # Exactly one `extern "C" __global__ void` kernel per kernel header
    kernel_re = re.compile(r'extern\s+"C"\s+__global__\s+void\b')
    for fname, expected_sym in [
        ("rs_tma_ring_kernel.cuh", "pace_reduce_scatter_tma_ring"),
        ("rs_thread_ring_kernel.cuh", "pace_reduce_scatter_thread_ring"),
    ]:
        text = (RS_JIT_DIR / fname).read_text(encoding="utf-8")
        matches = kernel_re.findall(text)
        assert len(matches) == 1, f"{fname}: expected exactly 1 extern C __global__ kernel, found {len(matches)}"
        assert expected_sym in text, f"{fname}: missing expected kernel symbol {expected_sym}"
        assert "reduce_scatter" in expected_sym

    # rs_common.cuh must contain zero __global__ kernels
    common_text = (RS_JIT_DIR / "rs_common.cuh").read_text(encoding="utf-8")
    assert "__global__" not in common_text, "rs_common.cuh must not define __global__ kernels"

    # Portability & safety checks across all RS files
    rs_files = list(RS_JIT_DIR.rglob("*.cuh")) + list(RS_CSRC_DIR.rglob("*"))
    saw_read_signal = False
    for path in rs_files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        assert "ncclGinGdakiGPUContext" not in text, f"{path}: hardcoded GDAKI context breaks AWS EFA!"
        assert "gin_gdaki.h" not in text, f"{path}: must not include gdaki-specific header"
        assert "fence.proxy.async.release.global" not in text, f"{path}: invalid PTX fence.proxy.async.release.global"
        if "gin.readSignal(" in text:
            saw_read_signal = True
    assert saw_read_signal, "Expected portable gin.readSignal(...) in RS JIT headers"

    # Verify rs.cpp emits all required compile-time constexpr constants
    rs_cpp_text = (RS_CSRC_DIR / "rs.cpp").read_text(encoding="utf-8")
    required_constexprs = [
        "kInIsBF16", "kWireBF16", "kMul", "kOutMode", "kAligned", "kSingleTensor",
        "kNumLocalRanks", "kNumRanks", "kNumNodes", "kUseWG", "kWG", "kTmaWG",
        "kNvlRing", "kRdmaRing", "kSlotBytes", "kChunkBytes", "kStages", "kUseF8",
    ]
    for name in required_constexprs:
        assert name in rs_cpp_text, f"rs.cpp missing compile-time specialization constant {name}"
    assert "resolve_kernel_backend" in rs_cpp_text
    assert "<pace_jit/rs/rs_tma_ring_kernel.cuh>" in rs_cpp_text
    assert "<pace_jit/rs/rs_thread_ring_kernel.cuh>" in rs_cpp_text

    # Verify TMA Mode 2 avoids redundant sys fence, Mode 4 only fences before RDMA put,
    # and Mode 4 uses lead-ahead scheduler + CTA GIN spinlock
    tma_text = (RS_JIT_DIR / "rs_tma_ring_kernel.cuh").read_text(encoding="utf-8")
    assert "tma_store_step(dst_seg, seg_units, is_final_out, false);" in tma_text
    assert "tma_store_step(dst_seg, seg_units, is_final_out, writes_rdma);" in tma_text
    assert "rs_for_each_sn<kNumNodes, kRdmaRing>" in tma_text
    assert "rs_gin_lock(&s_gin_lock)" in tma_text
    assert "rs_gin_unlock(&s_gin_lock)" in tma_text

    print(f"[PASS] RS JIT headers: zero quoted includes, acyclic graph, single-kernel rule, gin.readSignal portability verified")


def test_ring_walk_math():
    """Verify ring-walk index math for CW/CCW single-node, pure-inter, and mixed multi-node."""
    # 1. Single-node CW & CCW rings
    for n in (2, 4, 8):
        for ccw in (False, True):
            # Initial input: rank r has chunks [0..n-1], chunk c has value (r + 1) * 100 + c
            inputs = [[(r + 1) * 100 + c for c in range(n)] for r in range(n)]
            wire = [None] * n
            out = [None] * n
            for w in range(n):
                next_wire = [None] * n
                for r in range(n):
                    nvl_next = (r - 1 + n) % n if ccw else (r + 1) % n
                    wrank = (r + 1 + w) % n if ccw else (r - 1 - w) % n
                    val = inputs[r][wrank] if w == 0 else inputs[r][wrank] + wire[r]
                    if w == n - 1:
                        out[r] = val
                    else:
                        next_wire[nvl_next] = val
                wire = next_wire
            for r in range(n):
                expected = sum(inputs[src][r] for src in range(n))
                assert out[r] == expected, f"Single-node n={n} ccw={ccw} rank={r}: got {out[r]} != {expected}"

    # 2. Mixed multi-node outer rail-aligned RDMA ring + inner NVL ring
    for num_nodes, nlr in [(2, 4), (4, 4), (3, 8), (4, 2), (2, 2)]:
        nr = num_nodes * nlr
        inputs = [[(r + 1) * 1000 + c for c in range(nr)] for r in range(nr)]
        rdma_wire = [None] * nr
        out = [None] * nr
        for _n in range(num_nodes):
            nvl_wire = [None] * nr
            next_rdma_wire = [None] * nr
            for _l in range(nlr):
                next_nvl_wire = [None] * nr
                for r in range(nr):
                    node_id = r // nlr
                    lr = r % nlr
                    wnode = (node_id - 1 - _n) % num_nodes
                    wlocal = (lr - num_nodes + _n + nr - _l) % nlr
                    curr = wnode * nlr + wlocal
                    if _n == 0 and _l == 0:
                        val = inputs[r][curr]
                    elif _l == 0:
                        val = inputs[r][curr] + rdma_wire[r]
                    else:
                        val = inputs[r][curr] + nvl_wire[r]

                    if _l < nlr - 1:
                        nvl_next = node_id * nlr + ((lr + 1) % nlr)
                        next_nvl_wire[nvl_next] = val
                    elif _n < num_nodes - 1:
                        rdma_next = ((node_id + 1) % num_nodes) * nlr + lr
                        next_rdma_wire[rdma_next] = val
                    else:
                        out[r] = val
                nvl_wire = next_nvl_wire
            rdma_wire = next_rdma_wire
        for r in range(nr):
            expected = sum(inputs[src][r] for src in range(nr))
            assert out[r] == expected, f"Mixed {num_nodes}x{nlr} rank={r}: got {out[r]} != {expected}"

    # 3. WG segment partitioning & gstart accounting across ThreadCopy (kWG=4) and TMA (kTmaWG=2)
    gstart = [0, 0, 0, 0]
    for seg_batch in (1, 2, 3, 4, 5, 8, 1, 2):
        # ThreadCopy dynamic wg_work (active when seg_batch >= 2)
        wg_work = seg_batch >= 2
        covered = set()
        for wg in range(4 if wg_work else 1):
            step = 4 if wg_work else 1
            segs = list(range(wg, seg_batch, step))
            my_segs = ((seg_batch - wg + 3) // 4) if (wg_work and wg < seg_batch) else (0 if wg_work else seg_batch)
            assert my_segs == len(segs), f"ThreadCopy my_segs mismatch seg_batch={seg_batch} wg={wg}"
            covered.update(segs)
            gstart[wg] += my_segs
        assert covered == set(range(seg_batch))

        # TMA 2-WG partitioning (subset wg in {0, 1} of kWG=4)
        tma_covered = set()
        for wg in range(2):
            segs = list(range(wg, seg_batch, 2))
            tma_covered.update(segs)
            gstart[wg] += len(segs)
        assert tma_covered == set(range(seg_batch))

    # 4. Full multi-rank event-driven simulation of rs_for_each_sn (liveness, slot non-aliasing,
    #    exact reduction values, and GIN/NVL counter matching across multi-call sequences)
    def gen_rs_for_each_sn(num_nodes, rdma_ring, gstart_val, my_segs):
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

    for num_nodes, nlr, rdma_ring, nvl_ring in [
        (2, 4, 4, 4),
        (2, 2, 2, 4),
        (3, 4, 4, 4),
        (3, 2, 2, 2),
        (4, 4, 4, 4),
        (2, 4, 1, 4),
    ]:
        nr = num_nodes * nlr
        # Persistent per-rank comm state across consecutive RS calls
        gstart_val = 0
        rdma_data_sig = [0] * nr
        rdma_ack_sig = [0] * nr
        nvl_data_sig = [0] * nr
        nvl_ack_sig = [0] * nr
        rdma_recv_buf = [[None] * rdma_ring for _ in range(nr)]
        rdma_recv_busy = [[False] * rdma_ring for _ in range(nr)]
        nvl_recv_buf = [[None] * nvl_ring for _ in range(nr)]
        nvl_recv_busy = [[False] * nvl_ring for _ in range(nr)]

        for call_idx, S in enumerate((1, 2, 3, 4, 5, 8)):
            ops = gen_rs_for_each_sn(num_nodes, rdma_ring, gstart_val, S)
            # Verify lead-ahead burst depth for 2-node
            if num_nodes == 2 and rdma_ring >= 2:
                lead = min(S, rdma_ring - 1)
                assert all(_n == 0 for (_, _n, _, _) in ops[:lead]), "Expected L consecutive _n=0 puts in warmup"

            # Flatten per-rank step list: (s_idx, _n, rdma_push_seq, rdma_recv_seq, _l)
            steps = [(s_idx, _n, p_seq, c_seq, _l)
                     for (s_idx, _n, p_seq, c_seq) in ops
                     for _l in range(nlr)]
            pc = [0] * nr
            nvl_prev_sig = [gstart_val * num_nodes * (nlr - 1)] * nr
            nvl_next_ack = [gstart_val * num_nodes * (nlr - 1)] * nr
            inputs = [[[(call_idx + 1) * 100000 + (r + 1) * 1000 + c * 10 + s_idx
                        for s_idx in range(S)] for c in range(nr)] for r in range(nr)]
            outputs = [[None] * S for _ in range(nr)]

            # Step ranks until all complete; deadlock fails immediately if no rank advances
            while any(pc[r] < len(steps) for r in range(nr)):
                progressed = False
                for r in range(nr):
                    if pc[r] >= len(steps):
                        continue
                    s_idx, _n, p_seq, c_seq, _l = steps[pc[r]]
                    node_id = r // nlr
                    lr = r % nlr
                    has_rdma_in = (_n != 0)
                    has_rdma_out = (_n != num_nodes - 1)
                    has_nvl_in = (_l != 0)
                    has_nvl_out = (_l != nlr - 1)
                    reads_rdma = (not has_nvl_in) and has_rdma_in
                    writes_rdma = (not has_nvl_out) and has_rdma_out
                    is_final_out = (not has_nvl_out) and (not has_rdma_out)

                    rdma_recv_sig = c_seq + 1
                    rdma_read_slot = rdma_recv_sig % rdma_ring
                    rdma_put_sig = p_seq + 1
                    rdma_write_slot = rdma_put_sig % rdma_ring
                    next_nvl_prev = nvl_prev_sig[r] + (1 if has_nvl_in else 0)
                    nvl_read_slot = next_nvl_prev % nvl_ring
                    nvl_ack_before = nvl_next_ack[r]
                    next_nvl_ack = nvl_next_ack[r] + (1 if has_nvl_out else 0)
                    nvl_write_slot = next_nvl_ack % nvl_ring

                    # Check all wait conditions before executing step
                    if reads_rdma and rdma_data_sig[r] < rdma_recv_sig:
                        continue
                    if has_nvl_in and nvl_data_sig[r] < next_nvl_prev:
                        continue
                    if has_nvl_out and nvl_ack_before >= nvl_ring and nvl_ack_sig[r] < (nvl_ack_before - nvl_ring + 1):
                        continue
                    if writes_rdma and p_seq >= rdma_ring and rdma_ack_sig[r] < (p_seq - rdma_ring + 1):
                        continue

                    # Execute step
                    wnode = (node_id - 1 - _n + 2 * num_nodes) % num_nodes
                    wlocal = (lr - num_nodes + _n + nr - _l) % nlr
                    curr_rank = wnode * nlr + wlocal
                    val = inputs[r][curr_rank][s_idx]
                    if reads_rdma:
                        assert rdma_recv_busy[r][rdma_read_slot], f"Reading empty RDMA slot {rdma_read_slot}"
                        val += rdma_recv_buf[r][rdma_read_slot]
                        rdma_recv_busy[r][rdma_read_slot] = False
                        rdma_prev_peer = ((node_id - 1) % num_nodes) * nlr + lr
                        rdma_ack_sig[rdma_prev_peer] += 1
                    elif has_nvl_in:
                        assert nvl_recv_busy[r][nvl_read_slot], f"Reading empty NVL slot {nvl_read_slot}"
                        val += nvl_recv_buf[r][nvl_read_slot]
                        nvl_recv_busy[r][nvl_read_slot] = False
                        nvl_prev_peer = node_id * nlr + ((lr - 1) % nlr)
                        nvl_ack_sig[nvl_prev_peer] = next_nvl_prev

                    if has_nvl_out:
                        nvl_next_peer = node_id * nlr + ((lr + 1) % nlr)
                        assert not nvl_recv_busy[nvl_next_peer][nvl_write_slot], (
                            f"NVL slot collision on peer {nvl_next_peer} slot {nvl_write_slot}"
                        )
                        nvl_recv_buf[nvl_next_peer][nvl_write_slot] = val
                        nvl_recv_busy[nvl_next_peer][nvl_write_slot] = True
                        nvl_data_sig[nvl_next_peer] = next_nvl_ack
                    elif writes_rdma:
                        rdma_next_peer = ((node_id + 1) % num_nodes) * nlr + lr
                        assert not rdma_recv_busy[rdma_next_peer][rdma_write_slot], (
                            f"RDMA slot collision on peer {rdma_next_peer} slot {rdma_write_slot} "
                            f"(N={num_nodes}, R={rdma_ring}, S={S}, p_seq={p_seq})"
                        )
                        rdma_recv_buf[rdma_next_peer][rdma_write_slot] = val
                        rdma_recv_busy[rdma_next_peer][rdma_write_slot] = True
                        rdma_data_sig[rdma_next_peer] += 1
                    else:
                        assert is_final_out
                        outputs[r][s_idx] = val

                    nvl_prev_sig[r] = next_nvl_prev
                    nvl_next_ack[r] = next_nvl_ack
                    pc[r] += 1
                    progressed = True

                assert progressed, (
                    f"Deadlock detected in rs_for_each_sn simulation: "
                    f"N={num_nodes}, nlr={nlr}, R={rdma_ring}, S={S}, gstart={gstart_val}, pc={pc}"
                )

            gstart_val += S
            expected_rdma_sig = gstart_val * (num_nodes - 1)
            expected_nvl_sig = gstart_val * num_nodes * (nlr - 1)
            for r in range(nr):
                assert rdma_data_sig[r] == expected_rdma_sig
                assert rdma_ack_sig[r] == expected_rdma_sig
                assert nvl_data_sig[r] == expected_nvl_sig
                assert nvl_ack_sig[r] == expected_nvl_sig
                assert not any(rdma_recv_busy[r])
                assert not any(nvl_recv_busy[r])
                for s_idx in range(S):
                    expected = sum(inputs[src][r][s_idx] for src in range(nr))
                    assert outputs[r][s_idx] == expected, (
                        f"Schedule output mismatch N={num_nodes} nlr={nlr} R={rdma_ring} S={S} "
                        f"r={r} s={s_idx}: {outputs[r][s_idx]} != {expected}"
                    )

    print("[PASS] Ring-walk & lead-ahead/windowed RDMA schedule simulation verified (liveness, slot safety, exact values)")


def test_python_rscomm():
    rscomm_py = PACE_ROOT / "pace" / "rs" / "rscomm.py"
    ast.parse(rscomm_py.read_text(encoding="utf-8"), filename=str(rscomm_py))

    saved = {k: sys.modules.get(k) for k in ("torch", "torch.distributed", "pace_cpp", "pace", "pace.utils", "pace.rs")}
    try:
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = object
        torch_mod.Stream = object
        torch_mod.dtype = object
        torch_mod.float32 = "float32"
        torch_mod.bfloat16 = "bfloat16"
        torch_dist = types.ModuleType("torch.distributed")
        torch_dist.ProcessGroup = object
        class _ReduceOpStub:
            RedOpType = object
            SUM = 1
            AVG = 2
            PREMUL_SUM = 3

        torch_dist.ReduceOp = _ReduceOpStub
        torch_mod.distributed = torch_dist
        torch_mod.cuda = types.SimpleNamespace(Stream=object)

        pace_cpp_mod = types.ModuleType("pace_cpp")
        pace_cpp_mod.EventHandle = object

        sys.modules["torch"] = torch_mod
        sys.modules["torch.distributed"] = torch_dist
        sys.modules["pace_cpp"] = pace_cpp_mod

        # Create lightweight package hierarchy for relative imports in rscomm.py
        pace_pkg = types.ModuleType("pace")
        pace_pkg.__path__ = [str(PACE_ROOT / "pace")]
        sys.modules["pace"] = pace_pkg

        utils_spec = importlib.util.spec_from_file_location("pace.utils", PACE_ROOT / "pace" / "utils.py")
        utils_mod = importlib.util.module_from_spec(utils_spec)
        sys.modules["pace.utils"] = utils_mod
        utils_spec.loader.exec_module(utils_mod)

        rs_pkg = types.ModuleType("pace.rs")
        rs_pkg.__path__ = [str(PACE_ROOT / "pace" / "rs")]
        sys.modules["pace.rs"] = rs_pkg

        rs_spec = importlib.util.spec_from_file_location("pace.rs.rscomm", rscomm_py)
        rs_mod = importlib.util.module_from_spec(rs_spec)
        sys.modules["pace.rs.rscomm"] = rs_mod
        rs_spec.loader.exec_module(rs_mod)

        RSComm = rs_mod.RSComm

        cfg_sn = RSComm.get_recommended_config(4, 4)
        assert (cfg_sn.slot_unroll, cfg_sn.nvl_ring_size, cfg_sn.rdma_ring_size, cfg_sn.num_sms, cfg_sn.use_wg) == (32, 4, 0, 32, True)
        assert cfg_sn.kernel_backend == "auto"

        cfg_mn = RSComm.get_recommended_config(8, 16)
        assert (cfg_mn.slot_unroll, cfg_mn.nvl_ring_size, cfg_mn.rdma_ring_size, cfg_mn.num_sms, cfg_mn.use_wg) == (16, 4, 4, 32, True)

        cfg_mn4 = RSComm.get_recommended_config(4, 8, num_sms=64)
        assert (cfg_mn4.slot_unroll, cfg_mn4.nvl_ring_size, cfg_mn4.rdma_ring_size, cfg_mn4.num_sms, cfg_mn4.use_wg) == (8, 4, 4, 64, True)

        cfg_pi = RSComm.get_recommended_config(1, 4)
        assert (cfg_pi.slot_unroll, cfg_pi.nvl_ring_size, cfg_pi.rdma_ring_size, cfg_pi.num_sms, cfg_pi.use_wg) == (32, 0, 4, 32, False)

        cfg_sr = RSComm.get_recommended_config(1, 1)
        assert (cfg_sr.slot_unroll, cfg_sr.num_sms) == (32, 32)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    print("[PASS] Python RSComm syntax & get_recommended_config() unit tests verified")


def test_cpp20_and_jit_headers_syntax_with_stubs():
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        print("[SKIP] No local C++ compiler found")
        return

    with tempfile.TemporaryDirectory(prefix="pace_wave2_rs_stubs_") as tmp:
        stub = Path(tmp)
        (stub / "ATen" / "cuda").mkdir(parents=True)
        (stub / "c10" / "cuda").mkdir(parents=True)
        (stub / "pybind11").mkdir(parents=True)
        (stub / "nccl_device").mkdir(parents=True)

        (stub / "pybind11" / "pybind11.h").write_text(
            "#pragma once\n"
            "inline int Py_IsInitialized() { return 1; }\n"
            "inline int PyGILState_Check() { return 0; }\n"
            "namespace pybind11 { struct gil_scoped_release {}; struct bytearray {}; }\n"
        )
        (stub / "pybind11" / "pytypes.h").write_text("#pragma once\n#include <pybind11/pybind11.h>\n")
        (stub / "pybind11" / "functional.h").write_text("#pragma once\n")

        (stub / "vector_types.h").write_text(
            "#pragma once\n"
            "struct dim3 { unsigned int x, y, z; "
            "constexpr dim3(unsigned int vx=1, unsigned int vy=1, unsigned int vz=1) : x(vx), y(vy), z(vz) {} };\n"
            "struct int2 { int x, y; };\n"
            "struct int4 { int x, y, z, w; };\n"
            "struct float2 { float x, y; };\n"
            "struct float4 { float x, y, z, w; };\n"
            "inline float2 make_float2(float x, float y) { return {x, y}; }\n"
            "inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }\n"
        )
        (stub / "cuda.h").write_text(
            "#pragma once\n"
            "#define CUDA_VERSION 12080\n"
            "typedef int CUresult;\n"
            "enum { CUDA_SUCCESS = 0 };\n"
            "typedef struct CUstream_st* CUstream;\n"
            "typedef struct CUlib_st* CUlibrary;\n"
            "typedef struct CUkern_st* CUkernel;\n"
            "typedef struct CUfunc_st* CUfunction;\n"
            "typedef int CUdevice;\n"
            "typedef int CUdevice_attribute;\n"
            "typedef int CUfunction_attribute;\n"
            "enum { CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8, "
            "CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 11 };\n"
            "enum { CU_LAUNCH_ATTRIBUTE_COOPERATIVE = 1, CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 2, "
            "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 3 };\n"
            "struct CUlaunchAttribute { int id; union { int cooperative; struct { unsigned int x, y, z; } clusterDim; "
            "int programmaticStreamSerializationAllowed; } value; };\n"
            "struct CUlaunchConfig { unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, "
            "sharedMemBytes; CUstream hStream; CUlaunchAttribute* attrs; unsigned int numAttrs; };\n"
            "struct CUstreamBatchMemOpParams {};\n"
            "CUresult cuGetErrorName(CUresult, const char**);\n"
            "CUresult cuGetErrorString(CUresult, const char**);\n"
            "CUresult cuDeviceGet(CUdevice*, int);\n"
            "CUresult cuDeviceGetAttribute(int*, CUdevice_attribute, CUdevice);\n"
            "CUresult cuFuncSetAttribute(CUfunction, CUfunction_attribute, int);\n"
            "CUresult cuLaunchKernelEx(const CUlaunchConfig*, CUfunction, void**, void**);\n"
            "CUresult cuStreamBatchMemOp(CUstream, unsigned int, void*, unsigned int);\n"
            "CUresult cuTensorMapEncodeTiled(void*);\n"
            "CUresult cuLibraryLoadData(CUlibrary*, const void*, void*, void*, unsigned int, void*, void*, unsigned int);\n"
            "CUresult cuLibraryUnload(CUlibrary);\n"
            "CUresult cuLibraryGetKernelCount(unsigned int*, CUlibrary);\n"
            "CUresult cuLibraryEnumerateKernels(CUkernel*, unsigned int, CUlibrary);\n"
            "CUresult cuKernelGetFunction(CUfunction*, CUkernel);\n"
            "CUresult cuMemAddressFree(void*, unsigned long);\n"
            "CUresult cuMemAddressReserve(void**, unsigned long, unsigned long, void*, unsigned long long);\n"
            "CUresult cuMemCreate(void*, unsigned long, const void*, unsigned long long);\n"
            "CUresult cuMemExportToShareableHandle(void*, void*, int, unsigned long long);\n"
            "CUresult cuMemGetAccess(unsigned long long*, const void*, void*);\n"
            "CUresult cuMemGetAllocationGranularity(unsigned long*, const void*, int);\n"
            "CUresult cuMemGetAllocationPropertiesFromHandle(void*, void*);\n"
            "CUresult cuMemImportFromShareableHandle(void*, void*, int);\n"
            "CUresult cuMemMap(void*, unsigned long, unsigned long, void*, unsigned long long);\n"
            "CUresult cuMemMapArrayAsync(void*, unsigned int, CUstream);\n"
            "CUresult cuMemRelease(void*);\n"
            "CUresult cuMemRetainAllocationHandle(void*, void*);\n"
            "CUresult cuMemSetAccess(void*, unsigned long, const void*, unsigned long);\n"
            "CUresult cuMemUnmap(void*, unsigned long);\n"
        )
        (stub / "cuda_runtime_api.h").write_text(
            "#pragma once\n"
            "#include <cuda.h>\n"
            "#include <vector_types.h>\n"
            "typedef int cudaError_t;\n"
            "enum { cudaSuccess = 0, cudaDevAttrClockRate = 13 };\n"
            "typedef CUstream cudaStream_t;\n"
            "struct cudaDeviceProp { int multiProcessorCount; int l2CacheSize; unsigned long sharedMemPerBlockOptin; int major; int minor; };\n"
            "const char* cudaGetErrorName(cudaError_t);\n"
            "const char* cudaGetErrorString(cudaError_t);\n"
            "cudaError_t cudaGetDevice(int*);\n"
            "cudaError_t cudaGetLastError();\n"
            "cudaError_t cudaFree(void*);\n"
            "cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);\n"
            "cudaError_t cudaDeviceGetAttribute(int*, int, int);\n"
        )
        (stub / "cuda_runtime.h").write_text("#pragma once\n#include <cuda_runtime_api.h>\n")
        (stub / "cuda_bf16.h").write_text(
            "#pragma once\n"
            "#include <cstdint>\n"
            "#include <vector_types.h>\n"
            "struct __nv_bfloat16 { uint16_t raw; };\n"
            "struct __nv_bfloat162 { uint32_t raw; };\n"
            "inline float __bfloat162float(__nv_bfloat16) { return 0.f; }\n"
            "inline float2 __bfloat1622float2(__nv_bfloat162) { return {0.f, 0.f}; }\n"
            "inline __nv_bfloat162 __float22bfloat162_rn(float2) { return {0u}; }\n"
        )
        (stub / "cuda_fp8.h").write_text("#pragma once\n")
        (stub / "nccl.h").write_text(
            "#pragma once\n"
            "#define NCCL_VERSION_CODE 23207\n"
            "struct ncclComm;\n"
            "typedef ncclComm* ncclComm_t;\n"
            "struct ncclWindow_vidmem;\n"
            "typedef ncclWindow_vidmem* ncclWindow_t;\n"
        )
        (stub / "nccl_device.h").write_text("#pragma once\n#include <nccl.h>\nstruct ncclDevComm { int dummy; };\n")
        (stub / "nccl_device" / "core.h").write_text(
            "#pragma once\n"
            "#include <nccl_device.h>\n"
            "struct ncclTeam {};\n"
            "inline ncclTeam ncclTeamWorld(const ncclDevComm&) { return {}; }\n"
        )
        (stub / "nccl_device" / "coop.h").write_text("#pragma once\n")
        (stub / "nccl_device" / "gin.h").write_text(
            "#pragma once\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "#include <nccl_device/core.h>\n"
            "struct ncclGin_SignalInc { uint32_t signal; };\n"
            "struct ncclGin {\n"
            "    ncclGin(const ncclDevComm&, int) {}\n"
            "    uint64_t readSignal(uint32_t) const { return 0; }\n"
            "    void signal(ncclTeam, int, ncclGin_SignalInc) const {}\n"
            "    void put(ncclTeam, int, ncclWindow_t, size_t, ncclWindow_t, size_t, size_t, ncclGin_SignalInc) const {}\n"
            "};\n"
        )
        (stub / "ATen" / "cuda" / "CUDAContext.h").write_text(
            "#pragma once\n"
            "#include <cuda_runtime_api.h>\n"
            "namespace c10 { using DeviceIndex = signed char; namespace cuda {\n"
            "struct CUDAStream { cudaStream_t stream() const { return nullptr; } };\n"
            "inline CUDAStream getStreamFromExternal(cudaStream_t, DeviceIndex) { return {}; }\n"
            "} }\n"
            "namespace at::cuda {\n"
            "inline c10::cuda::CUDAStream getCurrentCUDAStream(c10::DeviceIndex = -1) { return {}; }\n"
            "inline c10::cuda::CUDAStream getStreamFromPool(bool = false, c10::DeviceIndex = -1) { return {}; }\n"
            "}\n"
        )
        (stub / "c10" / "cuda" / "CUDAGuard.h").write_text(
            "#pragma once\n"
            "#include <ATen/cuda/CUDAContext.h>\n"
            "namespace c10::cuda {\n"
            "struct CUDAStreamGuard { explicit CUDAStreamGuard(CUDAStream) {} };\n"
            "}\n"
        )

        extra_args = []
        if sys.platform != "linux":
            shim_hdr = stub / "host_shim.h"
            shim_hdr.write_text('#pragma once\nextern "C" int pipe2(int pipefd[2], int flags);\n')
            extra_args = ["-include", str(shim_hdr)]

        # 1. Pure C++20 syntax check for rs.cpp (both with & without PACE_TIMEOUT_DEBUG)
        for dbg_flags in [[], ["-DPACE_TIMEOUT_DEBUG", "-DPACE_FAST_DEBUG"]]:
            cmd = [
                cxx, "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra",
                "-Wno-unused-parameter",
                *dbg_flags,
                f"-I{stub}",
                f"-I{PACE_ROOT / 'csrc'}",
                f"-I{VENDORED_DJ_ROOT / 'include'}",
                *extra_args,
                str(RS_CSRC_DIR / "rs.cpp"),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(f"C++20 syntax check failed for rs.cpp ({dbg_flags}):\n{res.stderr}")

        # 2. C++20 syntax & template instantiation check for both JIT CUDA kernel headers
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
            "struct _Dim3Stub { unsigned int x, y, z; };\n"
            "static _Dim3Stub threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1024,1,1}, gridDim{32,1,1};\n"
            "inline void __syncthreads() {}\n"
            "inline void __syncwarp() {}\n"
            "inline void __threadfence_block() {}\n"
            "inline int atomicCAS_block(int* p, int c, int v) { int o = *p; if (o == c) *p = v; return o; }\n"
            "inline int atomicExch_block(int* p, int v) { int o = *p; *p = v; return o; }\n"
            "inline void __trap() {}\n"
            "inline uint64_t clock64() { return 0; }\n"
            "inline size_t __cvta_generic_to_shared(const void*) { return 0; }\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "template <typename T> inline T __shfl_xor_sync(unsigned, T v, int) { return v; }\n"
        )

        def preprocess_strip_ptx_asm(src_path: Path, dst_path: Path):
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            text = src_path.read_text(encoding="utf-8")
            # Strip `asm [volatile] (...);` with proper paren/string matching for host C++20 typechecking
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
            dst_path.write_text(out, encoding="utf-8")

        sanitized_inc = stub / "sanitized_include"
        for hdr in PACE_JIT_DIR.rglob("*.cuh"):
            rel = hdr.relative_to(JIT_INCLUDE_ROOT)
            preprocess_strip_ptx_asm(hdr, sanitized_inc / rel)

        tma_configs = [
            # (in_bf16, wire_bf16, mul, out_mode, nl, nr, nn, use_wg, tma_wg, nvl_r, rdma_r, slot_b, stages)
            (False, False, False, 0, 4, 4, 1, True,  2, 4, 0, 524288, 3),  # FP32->FP32 single-node 2-WG
            (True,  True,  False, 2, 4, 4, 1, True,  2, 4, 0, 524288, 3),  # BF16->BF16 wire single-node 2-WG
            (True,  True,  True,  3, 4, 4, 1, True,  2, 4, 0, 524288, 3),  # BF16->BF16 wire avg+mul 2-WG
            (True,  False, False, 0, 4, 4, 1, True,  2, 4, 0, 524288, 4),  # BF16->FP32 wire single-node 2-WG
            (False, False, True,  3, 4, 4, 1, True,  2, 4, 0, 524288, 3),  # FP32->BF16 single-node 2-WG
            (True,  True,  False, 2, 4, 4, 1, False, 1, 4, 0, 524288, 6),  # Single-node 1-WG (use_wg=False)
            (True,  True,  False, 2, 1, 1, 1, False, 1, 0, 0, 524288, 6),  # Single rank BF16
            (True,  True,  False, 2, 1, 4, 4, False, 1, 0, 4, 524288, 6),  # Pure-inter RDMA ring
            (True,  True,  False, 2, 4, 8, 2, True,  2, 4, 4, 131072, 3),  # Mixed multi-node BF16 2-WG (128KB slot)
            (False, False, False, 1, 4, 8, 2, True,  2, 4, 4, 131072, 3),  # Mixed multi-node FP32 avg 2-WG (128KB slot)
            (True,  False, False, 1, 4, 8, 2, True,  2, 4, 4, 131072, 4),  # Mixed multi-node BF16->FP32 avg 2-WG
            (True,  True,  False, 2, 4, 12, 3, True, 2, 4, 4, 131072, 3),  # Mixed 3-node windowed BF16 2-WG
            (True,  True,  False, 2, 4, 16, 4, True, 2, 4, 4, 131072, 3),  # Mixed 4-node windowed BF16 2-WG
            (True,  True,  False, 2, 4, 8, 2, True,  2, 4, 1, 131072, 3),  # Mixed 2-node rdma_ring=1 serial fallback
        ]
        for idx, (in_bf, w_bf, mul, om, nl, nr, nn, use_wg, twg, nvr, rr, sb, st) in enumerate(tma_configs):
            tu = stub / f"tma_tu_{idx}.cpp"
            tu.write_text(
                "#include <cstddef>\n#include <cstdint>\n"
                "namespace pace_rs_cfg {\n"
                f"constexpr bool kInIsBF16 = {'true' if in_bf else 'false'};\n"
                f"constexpr bool kWireBF16 = {'true' if w_bf else 'false'};\n"
                f"constexpr bool kMul = {'true' if mul else 'false'};\n"
                f"constexpr int kOutMode = {om};\n"
                "constexpr bool kAligned = true;\n"
                "constexpr bool kSingleTensor = true;\n"
                f"constexpr int kNumLocalRanks = {nl};\n"
                f"constexpr int kNumRanks = {nr};\n"
                f"constexpr int kNumNodes = {nn};\n"
                f"constexpr bool kUseWG = {'true' if use_wg else 'false'};\n"
                "constexpr int kWG = 4;\n"
                f"constexpr int kTmaWG = {twg};\n"
                f"constexpr int kNvlRing = {nvr};\n"
                f"constexpr int kRdmaRing = {rr};\n"
                f"constexpr size_t kSlotBytes = {sb}ULL;\n"
                "constexpr int kChunkBytes = 16384;\n"
                f"constexpr int kStages = {st};\n"
                "constexpr bool kUseF8 = false;\n"
                "constexpr bool kDirect16 = false;\n"
                "}\n"
                "#include <pace_jit/rs/rs_tma_ring_kernel.cuh>\n"
            )
            cmd = [
                cxx, "-std=c++20", "-fsyntax-only", "-DPACE_TIMEOUT_DEBUG",
                "-include", str(cuda_shim),
                f"-I{sanitized_inc}", f"-I{stub}",
                str(tu),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(f"TMA kernel syntax check failed for config #{idx}:\n{res.stderr}")

        thr_configs = [
            # (in_bf16, wire_bf16, mul, out_mode, aligned, single, f8, d16, nl, nr, nn, wg, nvr, rr)
            (False, False, False, 0, True,  True,  True,  False, 4, 4, 1, True,  4, 0),  # FP32 F8 single-node
            (True,  True,  False, 2, True,  True,  True,  False, 4, 4, 1, True,  4, 0),  # BF16 wire F8 single-node
            (True,  False, True,  1, True,  True,  True,  False, 4, 4, 1, True,  4, 0),  # BF16->FP32 F8
            (False, False, True,  3, True,  True,  True,  False, 4, 4, 1, True,  4, 0),  # FP32->BF16 F8
            (True,  True,  False, 2, True,  True,  False, True,  4, 4, 1, False, 4, 0),  # BF16 direct16
            (True,  False, False, 0, True,  True,  False, True,  4, 4, 1, True,  4, 0),  # BF16->FP32 direct16
            (False, False, False, 2, True,  True,  False, True,  4, 4, 1, True,  4, 0),  # FP32->BF16 direct16
            (True,  True,  False, 2, False, False, False, False, 4, 4, 1, True,  4, 0),  # Multi-tensor unaligned BF16 wire
            (True,  False, True,  1, False, False, False, False, 4, 8, 2, True,  4, 4),  # Multi-tensor unaligned mixed
            (False, False, False, 0, True,  False, False, False, 1, 4, 4, False, 0, 4),  # Pure-inter multi-tensor
            (True,  True,  True,  3, True,  True,  True,  False, 1, 1, 1, False, 0, 0),  # Single-rank F8
            (True,  True,  False, 2, True,  True,  True,  False, 4, 8, 2, True,  4, 4),  # Mixed multi-node BF16 F8
        ]
        for idx, (in_bf, w_bf, mul, om, al, st, f8, d16, nl, nr, nn, wg, nvr, rr) in enumerate(thr_configs):
            tu = stub / f"thr_tu_{idx}.cpp"
            tu.write_text(
                "#include <cstddef>\n#include <cstdint>\n"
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
                f"constexpr bool kUseWG = {'true' if wg else 'false'};\n"
                "constexpr int kWG = 4;\n"
                "constexpr int kTmaWG = 1;\n"
                f"constexpr int kNvlRing = {nvr};\n"
                f"constexpr int kRdmaRing = {rr};\n"
                "constexpr size_t kSlotBytes = 524288ULL;\n"
                "constexpr int kChunkBytes = 16384;\n"
                "constexpr int kStages = 0;\n"
                f"constexpr bool kUseF8 = {'true' if f8 else 'false'};\n"
                f"constexpr bool kDirect16 = {'true' if d16 else 'false'};\n"
                "}\n"
                "#include <pace_jit/rs/rs_thread_ring_kernel.cuh>\n"
            )
            cmd = [
                cxx, "-std=c++20", "-fsyntax-only", "-DPACE_TIMEOUT_DEBUG",
                "-include", str(cuda_shim),
                f"-I{sanitized_inc}", f"-I{stub}",
                str(tu),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(f"ThreadCopy kernel syntax check failed for config #{idx}:\n{res.stderr}")

        print(
            f"[PASS] C++20 syntax checks ({Path(cxx).name}) passed for rs.cpp + "
            f"{len(tma_configs)} TMA configs + {len(thr_configs)} ThreadCopy configs"
        )


def main():
    test_file_migration()
    test_jit_headers_and_single_kernel_rule()
    test_ring_walk_math()
    test_python_rscomm()
    test_cpp20_and_jit_headers_syntax_with_stubs()
    print("\nAll Wave 2 RS host-side verification checks PASSED.")


if __name__ == "__main__":
    main()
