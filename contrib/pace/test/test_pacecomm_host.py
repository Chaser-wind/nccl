#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side unit test & static verification suite for Unified PaceComm.

Runs on any CPU host (macOS or Linux, no GPU / CUDA / PyTorch / pace_cpp required):
    python3 contrib/pace/test/test_pacecomm_host.py

Verifies:
  1. Capability bitmask (`PaceCap`) & parser (`parse_capabilities`) contract:
     - Loads live `pace` module when built, or source-loads `pace/pacecomm.py` via
       importlib with lightweight stubs when `pace_cpp`/`torch` is absent, or falls
       back cleanly to the contract reference when running standalone on Track 4
       before Track 3 merges.
     - Bitmask values (`NONE=0, AG=1, RS=2, SG=4, PP=8, ALL=15`), string forms,
       iterable forms, int forms, and invalid-input error rejection.
  2. Buffer reuse, signal arena & GIN signal range mathematical invariants across
     all 15 non-empty capability subsets x 5 cluster topologies (`1x4`, `4x4 NVL16`,
     `2x4 IB`, `2x4 Pure RDMA`, `8x8 IB`):
     - `shared_buffer_bytes == max(cap_bytes[c]) <= sum(cap_bytes[c])` (strictly `<`
       whenever >= 2 capabilities are enabled).
     - Signal arenas `[sig_off[c], sig_off[c] + 4 MiB)` and
       `[barrier_sig_off, barrier_sig_off + 64 KiB)` are strictly pairwise disjoint
       and contained within `[shared_buffer_bytes, shared_buffer_bytes + signal_arena_bytes)`.
     - GIN signal ranges `[gin_base[c], gin_base[c] + gin_sigs[c])` and
       `[barrier_gin_base, barrier_gin_base + 2)` are strictly pairwise disjoint
       and bounded by `< total_gin_sigs`.
  3. Cross-collective transition barrier state machine:
     - Same-cap consecutive (`AG -> AG`) emits 0 barriers.
     - Cross-cap transitions (`AG -> RS -> SG -> AG`, `PP -> AG`) emit 1 barrier per switch.
     - Explicit `barrier()` followed by cross-cap switch (`AG -> barrier() -> RS`)
       emits 1 barrier total (zero double-barrier).
     - Dirty no-exit-wait / no-exit-ack drain ordering before transition barriers.
     - Randomized 1,000-step invariant verification.
  4. Optional C++20 `-Wall -Wextra` syntax verification of `pacecomm.hpp` (and
     `pacecomm.cpp` when present), plus Python AST check of `test_pacecomm_gpu.py`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import IntFlag
import importlib.util
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import types
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

PACE_ROOT = Path(__file__).resolve().parents[1]
PACE_PKG_DIR = PACE_ROOT / "pace"
CSRC_DIR = PACE_ROOT / "csrc"
TEST_DIR = Path(__file__).resolve().parent

# Constants matching contrib/pace/csrc/runtime/gincomm.hpp, device/common.cuh,
# collective/ag/ag_ring.cuh, collective/rs/rs.cuh, collective/pp/pp_sm.cpp.
GIN_CTA_THREADS = 1024
UNIT_SLOT_BYTES = 16 * GIN_CTA_THREADS  # sizeof(int4) * 1024 = 16 KiB
SIGNAL_BYTES = 4 * 1024 * 1024          # 4 MiB per capability signal arena
BARRIER_SIGNAL_BYTES = 64 * 1024        # 64 KiB dedicated barrier signal slice
BARRIER_GIN_SIGS = 2                    # [barrier_gin_base, barrier_gin_base + 1]
BUFFER_ALIGN_BYTES = 128

AG_RING_MAX_WG = 4
AG_RING_GIN_SIGS_PER_ENGINE = 2 * AG_RING_MAX_WG  # 8
AG_RDMA_DIRECT_MAX_NODES = 16

RS_RING_WARP_GROUPS = 4

PP_MIN_SUB_SLOT_BYTES = 16 * 1024
PP_MAX_GIN_SMS = 32
PP_MAX_GIN_SIGNALS = 4096
PP_DEFAULT_MAX_INTER_BUF_BYTES = 1536 << 20


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def align_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


# ============================================================================
# 1. Capability Enum & Parser Discovery (Live -> Source-Stub -> Reference)
# ============================================================================


class _RefPaceCap(IntFlag):
    NONE = 0
    AG = 1 << 0
    RS = 1 << 1
    SG = 1 << 2
    PP = 1 << 3
    ALL = AG | RS | SG | PP


_REF_CAP_NAMES = {
    "ag": _RefPaceCap.AG,
    "all_gather": _RefPaceCap.AG,
    "allgather": _RefPaceCap.AG,
    "rs": _RefPaceCap.RS,
    "reduce_scatter": _RefPaceCap.RS,
    "reducescatter": _RefPaceCap.RS,
    "sg": _RefPaceCap.SG,
    "scatter_gather": _RefPaceCap.SG,
    "scattergather": _RefPaceCap.SG,
    "pp": _RefPaceCap.PP,
    "all": _RefPaceCap.ALL,
}


def _ref_parse_capabilities(capabilities: Any) -> _RefPaceCap:
    """Contract-reference capability parser matching pacecomm_contract.md Section 3."""
    if isinstance(capabilities, bool):
        raise ValueError(f"Invalid capabilities={capabilities!r}")
    if isinstance(capabilities, _RefPaceCap):
        val = int(capabilities)
        if val <= 0 or (val & ~int(_RefPaceCap.ALL)) != 0:
            raise ValueError(f"Invalid capabilities={capabilities!r}")
        return _RefPaceCap(val)
    if isinstance(capabilities, int):
        if capabilities <= 0 or (capabilities & ~int(_RefPaceCap.ALL)) != 0:
            raise ValueError(f"Invalid capabilities bitmask: {capabilities!r}")
        return _RefPaceCap(capabilities)
    if isinstance(capabilities, str):
        raw = capabilities.strip()
        if not raw:
            raise ValueError("Empty capabilities string")
        tokens = [tok.strip().lower() for tok in re.split(r"[,+|]", raw)]
        if any(not tok for tok in tokens):
            raise ValueError(f"Invalid capabilities string: {capabilities!r}")
        mask = _RefPaceCap.NONE
        for tok in tokens:
            if tok not in _REF_CAP_NAMES:
                raise ValueError(f"Unknown capability: {tok!r}")
            mask |= _REF_CAP_NAMES[tok]
        if mask == _RefPaceCap.NONE:
            raise ValueError("Empty capabilities")
        return mask
    if isinstance(capabilities, Iterable):
        items = list(capabilities)
        if not items:
            raise ValueError("Empty capabilities iterable")
        mask = _RefPaceCap.NONE
        for item in items:
            mask |= _ref_parse_capabilities(item)
        if mask == _RefPaceCap.NONE:
            raise ValueError("Empty capabilities")
        return mask
    raise ValueError(f"Unsupported capabilities type: {type(capabilities).__name__}")


def _find_pacecap_source_file() -> Optional[Path]:
    """Locate any Python module under contrib/pace/pace/ defining `class PaceCap`."""
    candidates = [
        PACE_PKG_DIR / "pacecomm.py",
        PACE_PKG_DIR / "comm.py",
        PACE_PKG_DIR / "capabilities.py",
    ]
    for path in candidates:
        if path.is_file() and "class PaceCap" in path.read_text(encoding="utf-8"):
            return path
    for path in sorted(PACE_PKG_DIR.rglob("*.py")):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if re.search(r"^\s*class\s+PaceCap\b", text, re.MULTILINE):
            return path
    return None


def _load_pacecap_from_source(src_path: Path) -> Tuple[Any, Callable[[Any], Any], str]:
    """Load `PaceCap` and `parse_capabilities` via importlib with lightweight stubs."""
    # Try loading a lightweight AST-extracted namespace first if full module has
    # heavy runtime imports, or stub pace_cpp/torch cleanly.
    saved_modules: Dict[str, Any] = {}
    stub_names = [
        "torch",
        "torch.distributed",
        "torch.cuda",
        "pace_cpp",
        "pace",
        "pace.utils",
        "pace.ag",
        "pace.ag.agcomm",
        "pace.rs",
        "pace.rs.rscomm",
        "pace.sg",
        "pace.sg.sgcomm",
        "pace.pp",
        "pace.pp.ppcomm",
        "pace.pp.reshard",
    ]
    for name in stub_names:
        if name in sys.modules:
            saved_modules[name] = sys.modules[name]

    class _FlexStubModule(types.ModuleType):
        def __getattr__(self, item: str) -> Any:
            if item.startswith("__") and item.endswith("__"):
                raise AttributeError(item)
            return type(item, (), {})

    try:
        # Minimal stubs so Track 3's pacecomm.py imports cleanly without GPU/pace_cpp.
        torch_mod = _FlexStubModule("torch")
        torch_mod.Tensor = type("Tensor", (), {})
        torch_mod.dtype = type("dtype", (), {})
        torch_mod.float32 = "float32"
        torch_mod.bfloat16 = "bfloat16"
        torch_mod.Stream = type("Stream", (), {})
        cuda_mod = _FlexStubModule("torch.cuda")
        cuda_mod.Stream = type("Stream", (), {})
        cuda_mod.synchronize = lambda: None
        cuda_mod.current_device = lambda: 0
        cuda_mod.current_stream = lambda: None
        torch_mod.cuda = cuda_mod

        dist_mod = _FlexStubModule("torch.distributed")
        dist_mod.ProcessGroup = type("ProcessGroup", (), {})

        class _RedOpType:
            pass

        class _ReduceOp:
            RedOpType = _RedOpType
            SUM = _RedOpType()
            AVG = _RedOpType()
            PREMUL_SUM = _RedOpType()

        dist_mod.ReduceOp = _ReduceOp
        torch_mod.distributed = dist_mod

        pace_cpp_mod = _FlexStubModule("pace_cpp")
        pace_cpp_mod.PACE_CAP_NONE = 0
        pace_cpp_mod.PACE_CAP_AG = 1
        pace_cpp_mod.PACE_CAP_RS = 2
        pace_cpp_mod.PACE_CAP_SG = 4
        pace_cpp_mod.PACE_CAP_PP = 8
        pace_cpp_mod.PACE_CAP_ALL = 15
        pace_cpp_mod.EventHandle = type("EventHandle", (), {})
        pace_cpp_mod.PaceComm = type("PaceComm", (), {})
        pace_cpp_mod.PaceAgConfig = type("PaceAgConfig", (), {})
        pace_cpp_mod.PaceRsConfig = type("PaceRsConfig", (), {})
        pace_cpp_mod.PaceSgConfig = type("PaceSgConfig", (), {})
        pace_cpp_mod.PacePpConfig = type("PacePpConfig", (), {})
        pace_cpp_mod.init_jit = lambda *a, **kw: None
        pace_cpp_mod.has_cached_comm = lambda *a, **kw: False

        pace_pkg = _FlexStubModule("pace")
        pace_pkg.__path__ = [str(PACE_PKG_DIR)]

        utils_mod = _FlexStubModule("pace.utils")
        utils_mod.BaseComm = type("BaseComm", (), {})
        utils_mod.CommConfig = type("CommConfig", (), {})
        utils_mod.AGZeroSMConfig = type("AGZeroSMConfig", (), {})
        utils_mod.SGZeroSMConfig = type("SGZeroSMConfig", (), {})
        utils_mod.EventOverlap = type("EventOverlap", (), {})
        utils_mod.compute_topo_key = lambda g: []
        utils_mod.bootstrap_runtime = lambda *a, **kw: None
        utils_mod.resolve_p2p_domain_size = lambda x=0: int(x)
        utils_mod.resolve_zero_sm_rdma_backend_code = lambda x="auto": 0

        ag_mod = _FlexStubModule("pace.ag")
        ag_mod.AGComm = type("AGComm", (), {})
        rs_mod = _FlexStubModule("pace.rs")
        rs_mod.RSComm = type("RSComm", (), {})
        sg_mod = _FlexStubModule("pace.sg")
        sg_mod.SGComm = type("SGComm", (), {"_STRIDE_ALIGN": 16})
        pp_mod = _FlexStubModule("pace.pp")
        pp_mod.PPComm = type("PPComm", (), {})
        pp_mod.P2POp = type("P2POp", (), {})
        pp_mod.ReshardPlan = type("ReshardPlan", (), {})
        pp_mod.LoadBalanceMode = type("LoadBalanceMode", (), {"NODE_AWARE": "node_aware", "UNIFORM": "uniform"})

        sys.modules["torch"] = torch_mod
        sys.modules["torch.cuda"] = cuda_mod
        sys.modules["torch.distributed"] = dist_mod
        sys.modules["pace_cpp"] = pace_cpp_mod
        sys.modules["pace"] = pace_pkg
        sys.modules["pace.utils"] = utils_mod
        sys.modules["pace.ag"] = ag_mod
        sys.modules["pace.ag.agcomm"] = ag_mod
        sys.modules["pace.rs"] = rs_mod
        sys.modules["pace.rs.rscomm"] = rs_mod
        sys.modules["pace.sg"] = sg_mod
        sys.modules["pace.sg.sgcomm"] = sg_mod
        sys.modules["pace.pp"] = pp_mod
        sys.modules["pace.pp.ppcomm"] = pp_mod
        sys.modules["pace.pp.reshard"] = pp_mod

        rel_mod_name = "pace." + ".".join(src_path.relative_to(PACE_PKG_DIR).with_suffix("").parts)
        spec = importlib.util.spec_from_file_location(rel_mod_name, src_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[rel_mod_name] = mod
        spec.loader.exec_module(mod)

        pace_cap = getattr(mod, "PaceCap")
        parser = getattr(mod, "parse_capabilities", None) or getattr(mod, "_parse_capabilities", None)
        if parser is None:
            raise AttributeError(f"{src_path} defines PaceCap but not parse_capabilities")
        return pace_cap, parser, f"importlib({src_path.relative_to(PACE_ROOT)})"
    finally:
        for name in stub_names:
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def load_pacecap_and_parser() -> Tuple[Any, Callable[[Any], Any], str]:
    """Load PaceCap and parse_capabilities from live module, source file, or reference."""
    # 1. Try live `pace` package (when pace_cpp + torch are installed & built).
    if str(PACE_ROOT) not in sys.path:
        sys.path.insert(0, str(PACE_ROOT))
    try:
        import pace  # type: ignore

        if hasattr(pace, "PaceCap"):
            pace_cap = pace.PaceCap
            parser = getattr(pace, "parse_capabilities", None)
            if parser is None and hasattr(pace, "pacecomm"):
                parser = getattr(pace.pacecomm, "parse_capabilities", None) or getattr(
                    pace.pacecomm, "_parse_capabilities", None
                )
            if parser is not None:
                return pace_cap, parser, "live(pace)"
    except Exception:
        pass

    # 2. Try source-level importlib load (works on CPU host before pace_cpp is built).
    src_file = _find_pacecap_source_file()
    if src_file is not None:
        return _load_pacecap_from_source(src_file)

    # 3. Standalone Track 4 fallback before Track 3 merges.
    return _RefPaceCap, _ref_parse_capabilities, "reference(standalone-t4-fallback)"


def test_capability_parser_and_bitmask() -> None:
    PaceCap, parse_capabilities, source_label = load_pacecap_and_parser()
    print(f"[Test 1] Capability parser & bitmask (source={source_label})")

    # Exact bitmask values per pacecomm_contract.md Section 2 & 3.
    assert issubclass(PaceCap, IntFlag), f"PaceCap must subclass IntFlag, got {PaceCap}"
    assert int(PaceCap.NONE) == 0
    assert int(PaceCap.AG) == 1
    assert int(PaceCap.RS) == 2
    assert int(PaceCap.SG) == 4
    assert int(PaceCap.PP) == 8
    assert int(PaceCap.ALL) == 15
    assert (PaceCap.AG | PaceCap.RS | PaceCap.SG | PaceCap.PP) == PaceCap.ALL
    assert (PaceCap.AG & PaceCap.RS) == PaceCap.NONE
    assert (PaceCap.SG & PaceCap.PP) == PaceCap.NONE
    assert PaceCap.AG in PaceCap.ALL
    assert PaceCap.RS in (PaceCap.AG | PaceCap.RS)
    assert PaceCap.SG not in (PaceCap.AG | PaceCap.RS)

    # String forms
    assert parse_capabilities("ag") == PaceCap.AG
    assert parse_capabilities("RS") == PaceCap.RS
    assert parse_capabilities("sg") == PaceCap.SG
    assert parse_capabilities("PP") == PaceCap.PP
    assert parse_capabilities("all") == PaceCap.ALL
    assert parse_capabilities("ALL") == PaceCap.ALL
    assert parse_capabilities("ag,rs") == (PaceCap.AG | PaceCap.RS)
    assert parse_capabilities("ag+rs+pp") == (PaceCap.AG | PaceCap.RS | PaceCap.PP)
    assert parse_capabilities(" AG , SG ") == (PaceCap.AG | PaceCap.SG)

    # Iterable forms
    assert parse_capabilities(("ag", "rs")) == (PaceCap.AG | PaceCap.RS)
    assert parse_capabilities(["ag", "rs", "sg", "pp"]) == PaceCap.ALL
    assert parse_capabilities({PaceCap.SG, PaceCap.PP}) == (PaceCap.SG | PaceCap.PP)
    assert parse_capabilities((PaceCap.AG, "pp")) == (PaceCap.AG | PaceCap.PP)
    assert parse_capabilities(PaceCap.AG | PaceCap.SG) == (PaceCap.AG | PaceCap.SG)
    assert parse_capabilities(PaceCap.ALL) == PaceCap.ALL

    # Integer bitmask forms (all 15 valid non-empty bitmasks + explicit 0b1011)
    assert parse_capabilities(0b1011) == (PaceCap.AG | PaceCap.RS | PaceCap.PP)
    for mask in range(1, 16):
        parsed = parse_capabilities(mask)
        assert int(parsed) == mask, f"Mask {mask:#b} parsed as {int(parsed):#b}"

    # Error rejection: empty, zero, unknown, out-of-range bits
    invalid_inputs = [
        "",
        "   ",
        [],
        (),
        set(),
        0,
        PaceCap.NONE,
        "unknown",
        "ag,unknown",
        "ag+",
        1 << 4,
        1 << 5,
        0xFF,
        -1,
        ("ag", "bogus"),
    ]
    for bad in invalid_inputs:
        raised = False
        try:
            parse_capabilities(bad)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid capabilities={bad!r}"

    print("  PASS: PaceCap bitmask (1/2/4/8/15), string/iterable/int parsing, and error rejection")


# ============================================================================
# 2. Buffer Reuse, Signal Arena & GIN Signal Range Mathematical Invariants
# ============================================================================


@dataclass(frozen=True)
class TopologySpec:
    name: str
    num_ranks: int
    num_local_ranks: int
    nvl_local_ranks: int
    ag_sms: int
    rs_sms: int
    sg_sms: int
    pp_sms: int

    @property
    def num_nodes(self) -> int:
        assert self.num_ranks % self.nvl_local_ranks == 0
        return self.num_ranks // self.nvl_local_ranks

    @property
    def num_inter_peers(self) -> int:
        return self.num_ranks - self.nvl_local_ranks


TOPOLOGIES: Tuple[TopologySpec, ...] = (
    TopologySpec("1x4 NVL4", num_ranks=4, num_local_ranks=4, nvl_local_ranks=4,
                 ag_sms=32, rs_sms=32, sg_sms=32, pp_sms=32),
    TopologySpec("4x4 NVL16", num_ranks=16, num_local_ranks=4, nvl_local_ranks=16,
                 ag_sms=32, rs_sms=32, sg_sms=32, pp_sms=32),
    TopologySpec("2x4 IB", num_ranks=8, num_local_ranks=4, nvl_local_ranks=4,
                 ag_sms=16, rs_sms=32, sg_sms=16, pp_sms=24),
    TopologySpec("2x4 Pure RDMA", num_ranks=8, num_local_ranks=4, nvl_local_ranks=1,
                 ag_sms=16, rs_sms=16, sg_sms=16, pp_sms=24),
    TopologySpec("8x8 IB", num_ranks=64, num_local_ranks=8, nvl_local_ranks=8,
                 ag_sms=16, rs_sms=32, sg_sms=16, pp_sms=24),
)


def _calc_ag_requirements(topo: TopologySpec) -> Tuple[int, int]:
    """Mirror agcomm.cpp post_connect_fn buffer_bytes and gin_sigs."""
    num_nodes = topo.num_nodes
    nvl = topo.nvl_local_ranks
    num_sms = topo.ag_sms
    eng = max(1, num_sms)

    # Recommended config from AGComm.get_recommended_config
    if num_nodes == 1:
        unroll, nvl_ring, rdma_ring = 64, 4, 4
    else:
        unroll = 64 if num_sms <= 16 else 32
        nvl_ring, rdma_ring = 4, 4

    R = max(2, max(nvl_ring, rdma_ring)) if num_sms > 0 else max(1, max(nvl_ring, rdma_ring))
    eff_unroll = unroll
    if num_sms > 0 and nvl >= 4:
        per_sm_mb = 4 if (num_nodes == 1 or nvl >= 8) else 0
        if per_sm_mb > 0:
            min_slot_bytes = ceil_div(per_sm_mb * 1024 * 1024, R)
            min_unroll = ceil_div(min_slot_bytes, UNIT_SLOT_BYTES)
            eff_unroll = max(eff_unroll, min_unroll)

    slot_bytes = UNIT_SLOT_BYTES * eff_unroll
    nvl_recv = slot_bytes * R if (num_nodes == 1 or nvl > 1) else 0
    rdma_send = 0 if num_nodes == 1 else slot_bytes * R
    rdma_recv = 0 if num_nodes == 1 else slot_bytes * R
    buf_bytes = (nvl_recv + rdma_send + rdma_recv) * eng

    if num_nodes == 1:
        gin_sigs = 0
    else:
        gin_sigs = AG_RING_GIN_SIGS_PER_ENGINE * eng
        if nvl == 1 and num_nodes <= AG_RDMA_DIRECT_MAX_NODES:
            gin_sigs += 2 * num_nodes * eng
    return buf_bytes, gin_sigs


def _calc_rs_requirements(topo: TopologySpec) -> Tuple[int, int]:
    """Mirror rscomm.cpp post_connect_fn buffer_bytes and gin_sigs."""
    num_ultra_nodes = topo.num_nodes
    nvl = topo.nvl_local_ranks
    num_sms = topo.rs_sms
    use_wg = True

    # Recommended config from RSComm.get_recommended_config
    if nvl == 1:
        unroll, nvl_ring, rdma_ring = (16, 0, 8) if num_ultra_nodes > 1 else (32, 4, 0)
    else:
        if num_ultra_nodes > 1:
            unroll = 16 if (nvl >= 8 or num_sms < 64) else 8
            nvl_ring, rdma_ring = 4, 4
        else:
            unroll = 32 if (nvl >= 8 or num_sms < 64) else 16
            nvl_ring, rdma_ring = 4, 0

    eff_nvl_ring = 0 if nvl == 1 else nvl_ring
    eff_rdma_ring = max(nvl_ring, 4) if (num_ultra_nodes > 1 and rdma_ring <= 0) else rdma_ring
    eff_unroll = unroll
    if num_sms > 0 and num_ultra_nodes == 1 and nvl >= 4 and eff_nvl_ring > 0:
        wg_stride = RS_RING_WARP_GROUPS if use_wg else 1
        denom = wg_stride * eff_nvl_ring * UNIT_SLOT_BYTES
        target_unroll = max(1, ceil_div(4 * 1024 * 1024, denom))
        eff_unroll = max(eff_unroll, target_unroll)

    slot_bytes = UNIT_SLOT_BYTES * eff_unroll * max(num_sms, 1)
    buf_bytes = (RS_RING_WARP_GROUPS if use_wg else 1) * slot_bytes * (
        (0 if nvl == 1 else eff_nvl_ring) + (0 if num_ultra_nodes == 1 else 2 * eff_rdma_ring)
    )

    if num_ultra_nodes == 1:
        gin_sigs = 0
    else:
        eff_sms = max(1, num_sms)
        base_gin_sigs = (RS_RING_WARP_GROUPS + 1) * 2 * eff_sms
        rdma_ooo_sigs = (num_ultra_nodes * eff_sms) if (nvl == 1 and num_ultra_nodes <= 16) else 0
        rdma_dir_pipe_sigs = (4 * eff_sms) if (nvl == 1 and num_ultra_nodes <= 16) else 0
        gin_sigs = base_gin_sigs + rdma_ooo_sigs + rdma_dir_pipe_sigs
    return buf_bytes, gin_sigs


def _calc_sg_requirements(topo: TopologySpec) -> Tuple[int, int]:
    """Mirror sgcomm.cpp post_connect_fn buffer_bytes and gin_sigs."""
    num_nodes = topo.num_nodes
    nvl = topo.nvl_local_ranks
    eff_num_sms = topo.sg_sms

    # Recommended config from SGComm.get_recommended_config (Blackwell sm_100)
    if num_nodes > 1 and nvl == 1:
        eff_unroll, eff_nvl_ring, eff_rdma_ring = 16, 1, 8
    elif num_nodes > 1:
        eff_unroll = 16 if eff_num_sms <= 32 else 4
        eff_nvl_ring, eff_rdma_ring = 4, 4
    else:
        eff_unroll = 32 if eff_num_sms <= 32 else 16
        eff_nvl_ring = 4
        eff_rdma_ring = 4 if nvl > topo.num_local_ranks else 2

    # Mirror sgcomm.cpp Blackwell auto-tuning rules
    if eff_num_sms > 0:
        if num_nodes > 1 and nvl >= 2 and topo.num_ranks <= 32:
            eff_nvl_ring = 4
            eff_rdma_ring = 4
            if eff_unroll in (16, 32):
                eff_unroll = 6
        elif num_nodes > 1 and nvl == 1 and topo.num_ranks <= 32 and eff_num_sms <= 32:
            eff_unroll = 8
            eff_rdma_ring = 8

    R = max(1, max(eff_nvl_ring, eff_rdma_ring))
    slot_bytes = UNIT_SLOT_BYTES * eff_unroll * max(eff_num_sms, 1)
    batch_slot_bytes = slot_bytes * nvl
    send_area = batch_slot_bytes * R * num_nodes
    recv_area = 0 if num_nodes == 1 else batch_slot_bytes * R * num_nodes
    buf_bytes = send_area + recv_area

    gin_sigs = 0 if num_nodes == 1 else (num_nodes * 2 * max(1, eff_num_sms))
    return buf_bytes, gin_sigs


def _calc_pp_requirements(topo: TopologySpec) -> Tuple[int, int]:
    """Mirror ppcomm.cpp post_connect_fn buffer_bytes and gin_sigs."""
    nvl = topo.nvl_local_ranks
    num_inter_peers = topo.num_inter_peers
    num_sms = topo.pp_sms

    # Recommended config from PPComm.get_recommended_config
    if num_inter_peers == 0:
        slot_unroll = 512 if nvl <= 16 else (256 if nvl <= 36 else 128)
        intra_ring, inter_ring = 4, 4
    else:
        slot_unroll = 128 if nvl == 1 else (256 if nvl <= 16 else 128)
        intra_ring, inter_ring = 4, 8

    slot_bytes = UNIT_SLOT_BYTES * slot_unroll
    if num_sms > 0 and num_inter_peers > 0:
        inter_ring = min(inter_ring, 4)

    send_ring_depth = 0
    if num_inter_peers > 0:
        send_ring_depth = max(inter_ring * 2, 16)
        static_slots = num_inter_peers * inter_ring
        if static_slots <= 64:
            send_ring_depth = max(send_ring_depth, static_slots)

    inter_gin_sms = 0
    inter_slot_bytes = slot_bytes
    gin_sigs = 0
    if num_sms > 0 and num_inter_peers > 0:
        # Mirror compute_pp_gin_layout(..., req_gin_sms=24, split_ctx=True)
        cap_sms = min(24, PP_MAX_GIN_SMS)
        max_by_slot = max(1, slot_bytes // PP_MIN_SUB_SLOT_BYTES)
        max_by_sig = PP_MAX_GIN_SIGNALS // num_inter_peers
        if max_by_sig > 0:
            inter_gin_sms = max(1, min(cap_sms, min(max_by_slot, max_by_sig)))
            target_sub = 384 << 10
            want_slot = max(slot_bytes, inter_gin_sms * target_sub)
            total_inter_slots = num_inter_peers * inter_ring + send_ring_depth
            max_slot_by_mem = (
                (PP_DEFAULT_MAX_INTER_BUF_BYTES // total_inter_slots) & ~(UNIT_SLOT_BYTES - 1)
                if total_inter_slots > 0
                else slot_bytes
            )
            inter_slot_bytes = max(slot_bytes, min(want_slot, max_slot_by_mem))
            shared_sigs = 2 * num_inter_peers * inter_gin_sms
            gin_sigs = shared_sigs if shared_sigs <= 4096 else (2 * num_inter_peers)

    intra_bytes = nvl * intra_ring * slot_bytes
    inter_recv_bytes = num_inter_peers * inter_ring * inter_slot_bytes
    inter_send_bytes = send_ring_depth * inter_slot_bytes
    buf_bytes = intra_bytes + inter_recv_bytes + inter_send_bytes
    return buf_bytes, gin_sigs


@dataclass(frozen=True)
class UnifiedLayoutPlan:
    caps_mask: int
    enabled_caps: Tuple[int, ...]
    cap_bytes: Dict[int, int]
    shared_buffer_bytes: int
    sig_offsets: Dict[int, int]
    barrier_sig_offset: int
    signal_arena_bytes: int
    total_shared_memory_bytes: int
    cap_gin_sigs: Dict[int, int]
    cap_gin_base: Dict[int, int]
    barrier_gin_base: int
    barrier_gin_sigs: int
    total_gin_sigs: int


def compute_unified_layout(
    topo: TopologySpec,
    caps_mask: int,
    min_buffer_bytes: int = 0,
) -> UnifiedLayoutPlan:
    """Compute Unified PaceComm buffer-reuse, signal-arena, and GIN signal layout."""
    assert 1 <= caps_mask <= 15
    cap_calcs = {
        int(_RefPaceCap.AG): _calc_ag_requirements,
        int(_RefPaceCap.RS): _calc_rs_requirements,
        int(_RefPaceCap.SG): _calc_sg_requirements,
        int(_RefPaceCap.PP): _calc_pp_requirements,
    }
    ordered_caps = (
        int(_RefPaceCap.AG),
        int(_RefPaceCap.RS),
        int(_RefPaceCap.SG),
        int(_RefPaceCap.PP),
    )

    enabled = tuple(c for c in ordered_caps if (caps_mask & c) != 0)
    cap_bytes: Dict[int, int] = {}
    cap_gin_sigs: Dict[int, int] = {}
    for c in ordered_caps:
        if c in enabled:
            b, g = cap_calcs[c](topo)
            cap_bytes[c] = b
            cap_gin_sigs[c] = g
        else:
            cap_bytes[c] = 0
            cap_gin_sigs[c] = 0

    raw_shared = max(cap_bytes[c] for c in enabled)
    if min_buffer_bytes > raw_shared:
        raw_shared = align_up(min_buffer_bytes, BUFFER_ALIGN_BYTES)
    shared_buffer_bytes = align_up(raw_shared, BUFFER_ALIGN_BYTES)

    # Disjoint per-capability 4 MiB signal arenas + 64 KiB barrier signal slice
    sig_offsets: Dict[int, int] = {}
    cursor = shared_buffer_bytes
    for c in enabled:
        sig_offsets[c] = cursor
        cursor += SIGNAL_BYTES
    barrier_sig_offset = cursor
    cursor += BARRIER_SIGNAL_BYTES
    signal_arena_bytes = cursor - shared_buffer_bytes
    total_shared_memory_bytes = shared_buffer_bytes + signal_arena_bytes

    # Disjoint GIN signal ranges (multi-node only; unused when n_lsa_teams == 1)
    cap_gin_base: Dict[int, int] = {}
    if topo.num_nodes > 1:
        gin_cursor = 0
        for c in enabled:
            cap_gin_base[c] = gin_cursor
            gin_cursor += cap_gin_sigs[c]
        barrier_gin_base = gin_cursor
        barrier_gin_sigs = BARRIER_GIN_SIGS
        total_gin_sigs = gin_cursor + barrier_gin_sigs
    else:
        for c in enabled:
            cap_gin_base[c] = 0
        barrier_gin_base = 0
        barrier_gin_sigs = 0
        total_gin_sigs = 0

    return UnifiedLayoutPlan(
        caps_mask=caps_mask,
        enabled_caps=enabled,
        cap_bytes=cap_bytes,
        shared_buffer_bytes=shared_buffer_bytes,
        sig_offsets=sig_offsets,
        barrier_sig_offset=barrier_sig_offset,
        signal_arena_bytes=signal_arena_bytes,
        total_shared_memory_bytes=total_shared_memory_bytes,
        cap_gin_sigs=cap_gin_sigs,
        cap_gin_base=cap_gin_base,
        barrier_gin_base=barrier_gin_base,
        barrier_gin_sigs=barrier_gin_sigs,
        total_gin_sigs=total_gin_sigs,
    )


def _assert_pairwise_disjoint(intervals: Sequence[Tuple[str, int, int]]) -> None:
    """Assert every [lo, hi) interval is well-formed and strictly pairwise disjoint."""
    for name, lo, hi in intervals:
        assert lo < hi, f"Empty/inverted interval for {name}: [{lo}, {hi})"
    ordered = sorted(intervals, key=lambda x: (x[1], x[2]))
    for (n1, lo1, hi1), (n2, lo2, hi2) in zip(ordered, ordered[1:]):
        assert hi1 <= lo2, f"Overlap between {n1}=[{lo1}, {hi1}) and {n2}=[{lo2}, {hi2})"


def test_buffer_signal_and_gin_invariants() -> None:
    print("\n[Test 2] Buffer reuse, signal arena & GIN signal range invariants (15 subsets x 5 topologies)")

    cases_checked = 0
    summary_rows: List[Tuple[str, float, float, float, float, float, int]] = []

    for topo in TOPOLOGIES:
        for mask in range(1, 16):
            plan = compute_unified_layout(topo, mask)
            enabled = plan.enabled_caps
            enabled_bytes = [plan.cap_bytes[c] for c in enabled]
            sum_bytes = sum(enabled_bytes)
            max_bytes = max(enabled_bytes)

            # Invariant 1: Exact buffer union reuse & strict savings for >= 2 caps
            assert all(b > 0 for b in enabled_bytes), f"{topo.name} mask={mask}: zero cap bytes"
            assert plan.shared_buffer_bytes == max_bytes, (
                f"{topo.name} mask={mask}: shared={plan.shared_buffer_bytes} != max={max_bytes}"
            )
            assert plan.shared_buffer_bytes <= sum_bytes
            if len(enabled) >= 2:
                assert plan.shared_buffer_bytes < sum_bytes, (
                    f"{topo.name} mask={mask}: expected strict buffer savings ({plan.shared_buffer_bytes} < {sum_bytes})"
                )

            # Invariant 2: Strictly pairwise disjoint signal arenas inside [shared, shared + sig_arena)
            arena_lo = plan.shared_buffer_bytes
            arena_hi = plan.shared_buffer_bytes + plan.signal_arena_bytes
            assert plan.total_shared_memory_bytes == arena_hi
            assert plan.signal_arena_bytes == len(enabled) * SIGNAL_BYTES + BARRIER_SIGNAL_BYTES

            sig_intervals: List[Tuple[str, int, int]] = []
            for c in enabled:
                off = plan.sig_offsets[c]
                assert off % BUFFER_ALIGN_BYTES == 0, f"Unaligned signal offset {off}"
                assert arena_lo <= off and off + SIGNAL_BYTES <= arena_hi
                sig_intervals.append((f"sig_{c}", off, off + SIGNAL_BYTES))
            assert plan.barrier_sig_offset % BUFFER_ALIGN_BYTES == 0
            assert arena_lo <= plan.barrier_sig_offset
            assert plan.barrier_sig_offset + BARRIER_SIGNAL_BYTES <= arena_hi
            sig_intervals.append(
                ("sig_barrier", plan.barrier_sig_offset, plan.barrier_sig_offset + BARRIER_SIGNAL_BYTES)
            )
            _assert_pairwise_disjoint(sig_intervals)
            # Disjoint from shared data buffer [0, shared_buffer_bytes)
            _assert_pairwise_disjoint([("data_buf", 0, plan.shared_buffer_bytes), *sig_intervals])

            # Invariant 3: Strictly pairwise disjoint GIN signal ranges < total_gin_sigs
            if topo.num_nodes > 1:
                gin_intervals: List[Tuple[str, int, int]] = []
                for c in enabled:
                    cnt = plan.cap_gin_sigs[c]
                    base = plan.cap_gin_base[c]
                    if cnt > 0:
                        assert 0 <= base and base + cnt <= plan.total_gin_sigs
                        assert (base + cnt - 1) < plan.total_gin_sigs
                        gin_intervals.append((f"gin_{c}", base, base + cnt))
                assert plan.barrier_gin_sigs == BARRIER_GIN_SIGS
                assert 0 <= plan.barrier_gin_base
                assert plan.barrier_gin_base + BARRIER_GIN_SIGS <= plan.total_gin_sigs
                assert (plan.barrier_gin_base + BARRIER_GIN_SIGS - 1) < plan.total_gin_sigs
                gin_intervals.append(
                    ("gin_barrier", plan.barrier_gin_base, plan.barrier_gin_base + BARRIER_GIN_SIGS)
                )
                _assert_pairwise_disjoint(gin_intervals)
            else:
                assert plan.total_gin_sigs == 0
                assert plan.barrier_gin_sigs == 0
                for c in enabled:
                    assert plan.cap_gin_sigs[c] == 0

            cases_checked += 1

            if mask == int(_RefPaceCap.ALL):
                saved_mib = (sum_bytes - plan.shared_buffer_bytes) / (1024.0 * 1024.0)
                saved_pct = 100.0 * (sum_bytes - plan.shared_buffer_bytes) / float(sum_bytes)
                summary_rows.append((
                    topo.name,
                    sum_bytes / (1024.0 * 1024.0),
                    plan.shared_buffer_bytes / (1024.0 * 1024.0),
                    saved_mib,
                    saved_pct,
                    plan.signal_arena_bytes / (1024.0 * 1024.0),
                    plan.total_gin_sigs,
                ))

        # Also verify min_buffer_bytes floor preserves all invariants
        floor_bytes = 512 << 20
        plan_floor = compute_unified_layout(topo, int(_RefPaceCap.ALL), min_buffer_bytes=floor_bytes)
        assert plan_floor.shared_buffer_bytes >= floor_bytes
        assert plan_floor.shared_buffer_bytes % BUFFER_ALIGN_BYTES == 0
        assert plan_floor.sig_offsets[int(_RefPaceCap.AG)] == plan_floor.shared_buffer_bytes

    assert cases_checked == 15 * len(TOPOLOGIES) == 75
    print(f"  {'Topology':<15} | {'4-Comm Sum':>11} | {'Shared Buf':>11} | {'HBM Saved':>18} | {'Sig Arena':>10} | {'GIN Sigs':>8}")
    print("  " + "-" * 86)
    for name, sum_m, sh_m, sav_m, sav_p, sig_m, g_sigs in summary_rows:
        print(
            f"  {name:<15} | {sum_m:8.1f} MiB | {sh_m:8.1f} MiB | "
            f"{sav_m:7.1f} MiB ({sav_p:4.1f}%) | {sig_m:7.2f} MiB | {g_sigs:8d}"
        )
    print(f"  PASS: All {cases_checked} (15 subsets x 5 topologies) mathematical invariants verified")


# ============================================================================
# 3. Transition Barrier State-Machine Model Verification
# ============================================================================


class TransitionBarrierModel:
    """Exact state-machine model of PaceComm's cross-collective transition barrier."""

    def __init__(self, capabilities: int) -> None:
        if capabilities <= 0 or (capabilities & ~int(_RefPaceCap.ALL)) != 0:
            raise ValueError(f"Invalid capabilities={capabilities!r}")
        self.capabilities = capabilities
        self.active_cap: int = int(_RefPaceCap.NONE)
        self.barrier_count: int = 0
        self.dirty: Dict[int, bool] = {
            int(_RefPaceCap.AG): False,
            int(_RefPaceCap.RS): False,
            int(_RefPaceCap.SG): False,
            int(_RefPaceCap.PP): False,
        }
        self.trace: List[str] = []

    def _drain_if_dirty(self, cap: int) -> None:
        if cap != int(_RefPaceCap.NONE) and self.dirty.get(cap, False):
            self.trace.append(f"drain:{_RefPaceCap(cap).name}")
            self.dirty[cap] = False

    def _emit_barrier(self, kind: str) -> None:
        self.barrier_count += 1
        self.trace.append(f"barrier:{kind}")

    def invoke(self, cap: int, *, leaves_dirty: bool = False) -> None:
        if (self.capabilities & cap) == 0:
            raise RuntimeError(f"Capability {_RefPaceCap(cap).name} not enabled")
        if self.active_cap != int(_RefPaceCap.NONE) and self.active_cap != cap:
            self._drain_if_dirty(self.active_cap)
            self._emit_barrier("transition")
        self.active_cap = cap
        self.trace.append(f"op:{_RefPaceCap(cap).name}")
        if leaves_dirty:
            self.dirty[cap] = True

    def barrier(self) -> None:
        self._drain_if_dirty(self.active_cap)
        self._emit_barrier("explicit")
        self.active_cap = int(_RefPaceCap.NONE)


def test_transition_barrier_state_machine() -> None:
    print("\n[Test 3] Transition barrier state-machine verification")
    AG = int(_RefPaceCap.AG)
    RS = int(_RefPaceCap.RS)
    SG = int(_RefPaceCap.SG)
    PP = int(_RefPaceCap.PP)
    ALL = int(_RefPaceCap.ALL)

    # 3.1 Same-cap consecutive: AG -> AG emits 0 barriers
    m = TransitionBarrierModel(ALL)
    m.invoke(AG)
    m.invoke(AG)
    m.invoke(AG)
    assert m.barrier_count == 0, f"Expected 0 barriers for AG->AG->AG, got {m.barrier_count}"
    assert m.active_cap == AG

    # 3.2 Cross-cap collective: AG -> RS -> SG -> AG emits 1 barrier per switch (3 total)
    m = TransitionBarrierModel(ALL)
    m.invoke(AG)
    assert m.barrier_count == 0
    m.invoke(RS)
    assert m.barrier_count == 1
    m.invoke(SG)
    assert m.barrier_count == 2
    m.invoke(AG)
    assert m.barrier_count == 3
    assert m.active_cap == AG

    # 3.3 Explicit barrier() followed by cross-cap switch: AG -> barrier() -> RS emits 1 barrier total (NO double barrier!)
    m = TransitionBarrierModel(ALL)
    m.invoke(AG)
    assert m.barrier_count == 0
    m.barrier()
    assert m.barrier_count == 1
    assert m.active_cap == int(_RefPaceCap.NONE)
    m.invoke(RS)
    assert m.barrier_count == 1, f"Double barrier detected! count={m.barrier_count}, trace={m.trace}"
    assert m.active_cap == RS

    # 3.4 PP -> AG emits 1 barrier, PP -> PP emits 0 barriers
    m = TransitionBarrierModel(ALL)
    m.invoke(PP)
    m.invoke(PP)
    assert m.barrier_count == 0
    m.invoke(AG)
    assert m.barrier_count == 1
    m.invoke(PP)
    assert m.barrier_count == 2

    # 3.5 Dirty-drain ordering before transition & explicit barriers
    m = TransitionBarrierModel(ALL)
    m.invoke(AG, leaves_dirty=True)
    m.invoke(RS, leaves_dirty=True)
    m.invoke(SG, leaves_dirty=True)
    m.barrier()
    m.invoke(PP)
    assert m.trace == [
        "op:AG",
        "drain:AG",
        "barrier:transition",
        "op:RS",
        "drain:RS",
        "barrier:transition",
        "op:SG",
        "drain:SG",
        "barrier:explicit",
        "op:PP",
    ], f"Unexpected drain/barrier ordering: {m.trace}"
    assert m.barrier_count == 3

    # 3.6 Disabled capability raises RuntimeError without mutating state
    m_sub = TransitionBarrierModel(AG | RS)
    m_sub.invoke(AG)
    raised = False
    try:
        m_sub.invoke(SG)
    except RuntimeError:
        raised = True
    assert raised, "Expected RuntimeError for disabled SG capability"
    assert m_sub.active_cap == AG and m_sub.barrier_count == 0

    # 3.7 Test 3 interleaved round sequence: AG -> RS -> SG -> barrier() -> PP -> AG -> RS -> SG
    m = TransitionBarrierModel(ALL)
    m.invoke(AG)
    m.invoke(RS)
    m.invoke(SG)
    m.barrier()
    m.invoke(PP)
    m.invoke(AG)
    m.invoke(RS)
    m.invoke(SG)
    assert m.barrier_count == 6, f"Expected 6 barriers for interleaved round, got {m.barrier_count}"

    # 3.8 Randomized 1,000-step invariant walk
    rng = random.Random(20261217)
    m = TransitionBarrierModel(ALL)
    ops = [AG, RS, SG, PP, 0]  # 0 denotes explicit barrier()
    prev_op: Optional[int] = None
    prev_was_explicit_barrier = False
    for _ in range(1000):
        choice = rng.choice(ops)
        before_cnt = m.barrier_count
        if choice == 0:
            m.barrier()
            assert m.barrier_count == before_cnt + 1
            prev_was_explicit_barrier = True
        else:
            m.invoke(choice, leaves_dirty=(rng.random() < 0.5))
            if prev_op is None or prev_was_explicit_barrier or prev_op == choice:
                assert m.barrier_count == before_cnt, (
                    f"Spurious barrier on prev={prev_op}, explicit={prev_was_explicit_barrier}, cur={choice}"
                )
            else:
                assert m.barrier_count == before_cnt + 1, (
                    f"Missing transition barrier on {prev_op} -> {choice}"
                )
            prev_op = choice
            prev_was_explicit_barrier = False

    # Verify in the full trace that no two collectives of different types ever appear
    # without an intervening barrier, and no transition barrier follows an explicit barrier.
    last_coll: Optional[str] = None
    last_event: Optional[str] = None
    for ev in m.trace:
        if ev.startswith("barrier:"):
            if ev == "barrier:transition":
                assert last_event != "barrier:explicit", "Double barrier: transition right after explicit!"
            last_coll = None
        elif ev.startswith("op:"):
            if last_coll is not None:
                assert last_coll == ev, f"Cross-cap op {last_coll} -> {ev} without barrier!"
            last_coll = ev
        last_event = ev

    print("  PASS: All transition barrier state-machine rules & 1,000-step random walk invariants verified")


# ============================================================================
# 4. Optional C++20 -Wall -Wextra Syntax Check & GPU Test Script AST Check
# ============================================================================


def _write_cpp_stub_headers(stub: Path) -> None:
    """Create minimal CUDA / NCCL / Torch / pybind11 stubs for host-only syntax checking."""
    for sub in ("ATen/cuda", "c10/cuda", "torch", "pybind11", "nccl_device"):
        (stub / sub).mkdir(parents=True, exist_ok=True)

    (stub / "vector_types.h").write_text(
        "#pragma once\n"
        "struct int4 { int x, y, z, w; };\n"
        "struct float2 { float x, y; };\n"
        "struct float4 { float x, y, z, w; };\n"
        "struct dim3 { unsigned int x, y, z; dim3(unsigned int x_=1, unsigned int y_=1, unsigned int z_=1) : x(x_), y(y_), z(z_) {} };\n"
    )
    (stub / "cuda_bf16.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "struct __nv_bfloat16 { uint16_t raw; };\n"
        "using nv_bfloat16 = __nv_bfloat16;\n"
    )
    (stub / "cuda_fp8.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "using __nv_fp8_storage_t = uint8_t;\n"
        "using __nv_fp8x4_e4m3 = uint32_t;\n"
        "using __nv_fp8_interpretation_t = int;\n"
    )
    (stub / "cuda.h").write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#define CUDA_VERSION 13050\n"
        "typedef int CUresult;\n"
        "enum { CUDA_SUCCESS = 0 };\n"
        "typedef uint64_t CUdeviceptr;\n"
        "typedef struct CUstream_st* CUstream;\n"
        "typedef struct CUfunc_st* CUfunction;\n"
        "typedef int CUdevice;\n"
        "typedef int CUdevice_attribute;\n"
        "enum { CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED = 132 };\n"
        "enum CUstreamBatchMemOpType {\n"
        "  CU_STREAM_MEM_OP_WAIT_VALUE_64 = 1,\n"
        "  CU_STREAM_MEM_OP_WRITE_VALUE_64 = 2,\n"
        "};\n"
        "enum { CU_STREAM_WAIT_VALUE_GEQ = 0, CU_STREAM_WRITE_VALUE_DEFAULT = 0 };\n"
        "struct CUstreamMemOpWaitValueParams {\n"
        "  CUstreamBatchMemOpType operation; CUdeviceptr address; uint64_t value64; unsigned int flags;\n"
        "};\n"
        "struct CUstreamMemOpWriteValueParams {\n"
        "  CUstreamBatchMemOpType operation; CUdeviceptr address; uint64_t value64; unsigned int flags;\n"
        "};\n"
        "union CUstreamBatchMemOpParams {\n"
        "  CUstreamBatchMemOpType operation;\n"
        "  CUstreamMemOpWaitValueParams waitValue;\n"
        "  CUstreamMemOpWriteValueParams writeValue;\n"
        "};\n"
        "CUresult cuGetErrorString(CUresult, const char**);\n"
        "CUresult cuGetErrorName(CUresult, const char**);\n"
        "CUresult cuDeviceGet(CUdevice*, int);\n"
        "CUresult cuDeviceGetAttribute(int*, CUdevice_attribute, CUdevice);\n"
        "struct CUtensorMap { unsigned long long opaque[16]; };\n"
        "CUresult cuStreamBatchMemOp(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int);\n"
    )
    (stub / "cuda_runtime_api.h").write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cuda.h>\n"
        "#include <vector_types.h>\n"
        "#ifndef __host__\n#define __host__\n#endif\n"
        "#ifndef __device__\n#define __device__\n#endif\n"
        "typedef int cudaError_t;\n"
        "enum { cudaSuccess = 0, cudaStreamNonBlocking = 1, cudaHostAllocMapped = 2, cudaIpcMemLazyEnablePeerAccess = 1 };\n"
        "enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };\n"
        "typedef CUstream cudaStream_t;\n"
        "struct cudaIpcMemHandle_t { char reserved[64]; };\n"
        "const char* cudaGetErrorString(cudaError_t);\n"
        "const char* cudaGetErrorName(cudaError_t);\n"
        "cudaError_t cudaGetLastError();\n"
        "cudaError_t cudaGetDevice(int*);\n"
        "cudaError_t cudaMalloc(void**, size_t);\n"
        "template <typename T> inline cudaError_t cudaMalloc(T** p, size_t s) { return cudaMalloc(reinterpret_cast<void**>(p), s); }\n"
        "cudaError_t cudaFree(void*);\n"
        "cudaError_t cudaHostAlloc(void**, size_t, unsigned int);\n"
        "cudaError_t cudaFreeHost(void*);\n"
        "cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t);\n"
        "cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);\n"
        "cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);\n"
        "cudaError_t cudaStreamDestroy(cudaStream_t);\n"
        "cudaError_t cudaStreamSynchronize(cudaStream_t);\n"
        "cudaError_t cudaDeviceSynchronize();\n"
    )
    (stub / "cuda_runtime.h").write_text("#pragma once\n#include <cuda_runtime_api.h>\n")
    (stub / "nccl.h").write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cuda_runtime_api.h>\n"
        "#define NCCL_VERSION(X, Y, Z) ((X) * 10000 + (Y) * 100 + (Z))\n"
        "#define NCCL_VERSION_CODE NCCL_VERSION(2, 32, 6)\n"
        "typedef int ncclResult_t;\n"
        "enum { ncclSuccess = 0 };\n"
        "enum ncclDataType_t { ncclUint8 = 1, ncclInt = 2, ncclFloat = 7 };\n"
        "enum ncclRedOp_t { ncclSum = 0, ncclMin = 3 };\n"
        "typedef struct ncclComm* ncclComm_t;\n"
        "typedef struct ncclWindow* ncclWindow_t;\n"
        "struct ncclUniqueId { char internal[128]; };\n"
        "struct ncclConfig_t { int maxCTAs; int minCTAs; };\n"
        "#define NCCL_CONFIG_INITIALIZER {0, 0}\n"
        "struct ncclCommProperties_t { int nLsaTeams; int ginMinStride; bool multimemSupport; };\n"
        "#define NCCL_COMM_PROPERTIES_INITIALIZER {1, 1, false}\n"
        "enum { NCCL_WIN_COLL_SYMMETRIC = 1 };\n"
        "const char* ncclGetErrorString(ncclResult_t);\n"
        "ncclResult_t ncclGetUniqueId(ncclUniqueId*);\n"
        "ncclResult_t ncclCommQueryProperties(ncclComm_t, ncclCommProperties_t*);\n"
        "ncclResult_t ncclMemAlloc(void**, size_t);\n"
        "ncclResult_t ncclMemFree(void*);\n"
        "ncclResult_t ncclCommWindowRegister(ncclComm_t, void*, size_t, ncclWindow_t*, int);\n"
        "ncclResult_t ncclCommWindowDeregister(ncclComm_t, ncclWindow_t);\n"
        "ncclResult_t ncclGetLsaDevicePointer(ncclWindow_t, size_t, int, void**);\n"
        "ncclResult_t ncclGetLsaMultimemDevicePointer(ncclWindow_t, size_t, void**);\n"
        "ncclResult_t ncclAllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t);\n"
    )
    (stub / "nccl_device.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#include <nccl.h>\n"
        "enum { NCCL_GIN_CONNECTION_RAIL = 1, NCCL_GIN_CONNECTION_FULL = 2, NCCL_GIN_CONNECTION_CUSTOM_STRIDE = 3 };\n"
        "struct ncclDevComm { int ginSignalCount; unsigned int ginContextCount; };\n"
        "struct ncclDevCommRequirements {\n"
        "  size_t ginSignalCount; int ginContextCount; bool ginExclusiveContexts;\n"
        "  int ginQueueDepth; int ginConnectionType; int ginCustomStride; bool lsaMultimem;\n"
        "};\n"
        "#define NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER {0, 0, false, 0, 0, 0, false}\n"
        "ncclResult_t ncclDevCommCreate(ncclComm_t, const ncclDevCommRequirements*, ncclDevComm*);\n"
        "ncclResult_t ncclDevCommDestroy(ncclComm_t, const ncclDevComm*);\n"
    )
    (stub / "ATen/cuda/CUDADataType.h").write_text("#pragma once\n")
    (stub / "ATen/cuda/CUDAContext.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#include <cuda_runtime_api.h>\n"
        "namespace torch { struct Event; }\n"
        "namespace c10 {\n"
        "using DeviceIndex = signed char;\n"
        "struct Stream {\n"
        "  int64_t id() const { return 0; }\n"
        "  int64_t device_index() const { return 0; }\n"
        "  int64_t device_type() const { return 0; }\n"
        "  void wait(const torch::Event&) const {}\n"
        "};\n"
        "namespace cuda {\n"
        "struct CUDAStream {\n"
        "  cudaStream_t stream() const { return nullptr; }\n"
        "  operator cudaStream_t() const { return nullptr; }\n"
        "  int64_t id() const { return 0; }\n"
        "  c10::Stream unwrap() const { return {}; }\n"
        "  bool operator!=(const CUDAStream& o) const { return id() != o.id(); }\n"
        "};\n"
        "inline CUDAStream getStreamFromExternal(cudaStream_t, DeviceIndex) { return {}; }\n"
        "} }\n"
        "namespace at::cuda {\n"
        "using c10::cuda::CUDAStream;\n"
        "inline CUDAStream getCurrentCUDAStream(c10::DeviceIndex = -1) { return {}; }\n"
        "inline CUDAStream getStreamFromPool(bool = false, c10::DeviceIndex = -1) { return {}; }\n"
        "inline CUDAStream getStreamFromExternal(cudaStream_t s, c10::DeviceIndex d) { return c10::cuda::getStreamFromExternal(s, d); }\n"
        "inline int current_device() { return 0; }\n"
        "}\n"
    )
    (stub / "c10/cuda/CUDAGuard.h").write_text(
        "#pragma once\n"
        "#include <ATen/cuda/CUDAContext.h>\n"
        "namespace c10::cuda { struct CUDAStreamGuard { explicit CUDAStreamGuard(at::cuda::CUDAStream) {} }; }\n"
    )
    (stub / "torch/types.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#include <initializer_list>\n"
        "#include <vector>\n"
        "#include <ATen/cuda/CUDAContext.h>\n"
        "namespace torch {\n"
        "enum DeviceType { kCUDA = 1 };\n"
        "enum ScalarType { kFloat32 = 1, kBFloat16 = 2, kUInt8 = 3 };\n"
        "struct Device { bool is_cuda() const { return true; } };\n"
        "struct IntArrayRef { IntArrayRef(std::initializer_list<int64_t>) {} bool operator==(const IntArrayRef&) const { return true; } };\n"
        "struct TensorOptions { TensorOptions& dtype(ScalarType) { return *this; } TensorOptions& device(DeviceType) { return *this; } };\n"
        "inline TensorOptions dtype(ScalarType s) { TensorOptions o; o.dtype(s); return o; }\n"
        "struct Event {\n"
        "  explicit Event(DeviceType) {}\n"
        "  void record(const at::cuda::CUDAStream&) {}\n"
        "  void synchronize() const {}\n"
        "  bool query() const { return true; }\n"
        "};\n"
        "struct Tensor {\n"
        "  bool defined() const { return true; }\n"
        "  bool is_cuda() const { return true; }\n"
        "  bool is_contiguous() const { return true; }\n"
        "  Device device() const { return {}; }\n"
        "  ScalarType scalar_type() const { return kBFloat16; }\n"
        "  int64_t dim() const { return 1; }\n"
        "  int64_t size(int64_t) const { return 1; }\n"
        "  int64_t stride(int64_t) const { return 1; }\n"
        "  IntArrayRef sizes() const { return {1}; }\n"
        "  int64_t numel() const { return 0; }\n"
        "  int64_t element_size() const { return 2; }\n"
        "  void* data_ptr() const { return nullptr; }\n"
        "};\n"
        "inline Tensor empty(std::initializer_list<int64_t>, TensorOptions = {}) { return {}; }\n"
        "}\n"
    )
    (stub / "torch/python.h").write_text("#pragma once\n#include <torch/types.h>\n")
    (stub / "pybind11/pytypes.h").write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <string>\n"
        "namespace pybind11 {\n"
        "struct bytearray {\n"
        "  bytearray() = default;\n"
        "  bytearray(const char*, size_t) {}\n"
        "  explicit operator std::string() const { return {}; }\n"
        "};\n"
        "}\n"
    )
    (stub / "pybind11/functional.h").write_text("#pragma once\n")
    (stub / "pybind11/pybind11.h").write_text(
        "#pragma once\n"
        "#include <pybind11/pytypes.h>\n"
        "namespace pybind11 { struct gil_scoped_release {}; }\n"
        "namespace py = pybind11;\n"
    )


def test_optional_cpp20_syntax_and_python_ast() -> None:
    print("\n[Test 4] Static Python AST & optional C++20 -Wall -Wextra syntax check")

    # Verify test_pacecomm_gpu.py parses cleanly if present
    gpu_test_path = TEST_DIR / "test_pacecomm_gpu.py"
    if gpu_test_path.is_file():
        ast.parse(gpu_test_path.read_text(encoding="utf-8"), filename=str(gpu_test_path))
        print(f"  PASS: AST parse succeeded for {gpu_test_path.name}")
    else:
        print(f"  SKIP: {gpu_test_path.name} not found yet")

    # Optional C++20 syntax check on pacecomm.hpp (and pacecomm.cpp if merged)
    pacecomm_hpp = CSRC_DIR / "collective" / "pacecomm.hpp"
    if not pacecomm_hpp.is_file():
        print("  SKIP: C++20 syntax check (pacecomm.hpp not present on standalone Track 4 branch)")
        return

    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        print("  SKIP: C++20 syntax check (no clang++/g++ found on PATH)")
        return

    with tempfile.TemporaryDirectory(prefix="pacecomm_cxx_check_") as tmpdir:
        tmp = Path(tmpdir)
        stub = tmp / "stubs"
        _write_cpp_stub_headers(stub)

        tu = tmp / "check_pacecomm_hpp.cpp"
        tu.write_text('#include "collective/pacecomm.hpp"\n', encoding="utf-8")

        targets = [tu]
        pacecomm_cpp = CSRC_DIR / "collective" / "pacecomm.cpp"
        if pacecomm_cpp.is_file():
            targets.append(pacecomm_cpp)

        for target in targets:
            cmd = [
                compiler,
                "-std=c++20",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                f"-I{stub}",
                f"-I{CSRC_DIR}",
                str(target),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise AssertionError(
                    f"C++20 syntax check failed for {target.name} ({compiler}):\n"
                    f"CMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr}"
                )
            print(f"  PASS: C++20 -Wall -Wextra syntax check succeeded for {target.name} ({Path(compiler).name})")


def main() -> int:
    print("==========================================================================")
    print(" Unified PaceComm Host-Side Unit Test & Static Verification Suite")
    print("==========================================================================")
    test_capability_parser_and_bitmask()
    test_buffer_signal_and_gin_invariants()
    test_transition_barrier_state_machine()
    test_optional_cpp20_syntax_and_python_ast()
    print("\nALL HOST TESTS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
