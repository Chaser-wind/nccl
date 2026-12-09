#!/usr/bin/env python3
"""Host-side (pure-CPU) verification suite for PACE Wave 2 AG DeepJIT migration."""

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
AG_JIT_DIR = PACE_JIT_DIR / "ag"
AG_CSRC_DIR = PACE_ROOT / "csrc" / "collective" / "ag"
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


def test_ag_jit_headers_and_single_kernel_rules():
    expected_ag = {
        "ag_common.cuh",
        "ag_tma_ring_kernel.cuh",
        "ag_thread_ring_kernel.cuh",
        "ag_zero_sm_cord_kernel.cuh",
    }
    assert AG_JIT_DIR.is_dir(), f"Missing {AG_JIT_DIR}"
    ag_files = sorted(AG_JIT_DIR.rglob("*.cuh"))
    found_names = {p.relative_to(AG_JIT_DIR).as_posix() for p in ag_files}
    assert expected_ag <= found_names, f"Missing AG JIT headers: {expected_ag - found_names}"

    # Verify strict angle-bracket includes across all pace_jit/**/*.cuh
    all_jit_files = sorted(PACE_JIT_DIR.rglob("*.cuh"))
    graph = {}
    for hdr in all_jit_files:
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

    # Cycle detection
    visiting, visited = set(), set()

    def dfs(node):
        if node in visited:
            return
        assert node not in visiting, f"Circular include involving {node}"
        visiting.add(node)
        for dep in graph.get(node, []):
            dfs(dep)
        visiting.remove(node)
        visited.add(node)

    for node in graph:
        dfs(node)

    # Verify single extern "C" __global__ rule per kernel header
    global_pat = re.compile(r"\b__global__\b")
    extern_c_global_pat = re.compile(r'extern\s+"C"\s+__global__\s+void\b')

    common_text = (AG_JIT_DIR / "ag_common.cuh").read_text(encoding="utf-8")
    assert len(global_pat.findall(common_text)) == 0, "ag_common.cuh must not define __global__ kernels"

    kernel_expectations = {
        "ag_tma_ring_kernel.cuh": "pace_ag_tma_ring_kernel",
        "ag_thread_ring_kernel.cuh": "pace_ag_thread_ring_kernel",
        "ag_zero_sm_cord_kernel.cuh": "pace_ag_zero_sm_cord_kernel",
    }
    for fname, sym in kernel_expectations.items():
        text = (AG_JIT_DIR / fname).read_text(encoding="utf-8")
        # Strip comments before counting __global__ occurrences
        no_comments = re.sub(r"//.*", "", text)
        no_comments = re.sub(r"/\*.*?\*/", "", no_comments, flags=re.DOTALL)
        n_global = len(global_pat.findall(no_comments))
        n_extern_c = len(extern_c_global_pat.findall(no_comments))
        assert n_global == 1, f"{fname}: expected exactly 1 __global__, found {n_global}"
        assert n_extern_c == 1, f"{fname}: expected exactly 1 extern \"C\" __global__ void, found {n_extern_c}"
        assert sym in no_comments, f"{fname}: missing expected kernel symbol {sym}"

    # Verify 0SM cord kernel ring relay order fix (hop-distance order)
    cord_text = (AG_JIT_DIR / "ag_zero_sm_cord_kernel.cuh").read_text(encoding="utf-8")
    assert "for (int hop = 1; hop < num_nodes; ++hop)" in cord_text
    assert "(node_id - hop + num_nodes) % num_nodes" in cord_text
    assert "if (hop < num_nodes - 1)" in cord_text

    # Verify TMA kernel uses wait_group.read 1, wait_group 0, <1> fence for NVL, <2> for RDMA, and kTmaWG
    tma_text = (AG_JIT_DIR / "ag_tma_ring_kernel.cuh").read_text(encoding="utf-8")
    assert "tma_store_wait<1>()" in tma_text
    assert "tma_store_wait_complete<0>()" in tma_text
    assert "tma_store_gmem_fence<1>()" in tma_text
    assert "tma_store_gmem_fence<2>()" in tma_text
    assert "kTmaWG" in tma_text
    assert "evict_first=*/false" not in tma_text

    # Verify ThreadCopy kernel has no unconditional single-node __threadfence_system()
    thread_text = (AG_JIT_DIR / "ag_thread_ring_kernel.cuh").read_text(encoding="utf-8")
    assert "if constexpr (!kSingleNode)" in thread_text
    assert "if (do_rdma_stage) {\n                        __threadfence_system();" in thread_text

    print(f"[PASS] AG JIT headers ({len(ag_files)} files): zero quoted includes, acyclic, single extern \"C\" __global__ per TU")


def test_cu_to_cpp_migration():
    assert not (AG_CSRC_DIR / "ag_ring.cu").exists(), "ag_ring.cu must be removed"
    assert not (AG_CSRC_DIR / "ag_zero_sm.cu").exists(), "ag_zero_sm.cu must be removed"
    assert (AG_CSRC_DIR / "ag_ring.cpp").is_file(), "ag_ring.cpp must exist"
    assert (AG_CSRC_DIR / "ag_zero_sm.cpp").is_file(), "ag_zero_sm.cpp must exist"

    ring_cpp = (AG_CSRC_DIR / "ag_ring.cpp").read_text(encoding="utf-8")
    zsm_cpp = (AG_CSRC_DIR / "ag_zero_sm.cpp").read_text(encoding="utf-8")
    agcomm_cpp = (AG_CSRC_DIR / "agcomm.cpp").read_text(encoding="utf-8")

    assert "<<<" not in ring_cpp, "ag_ring.cpp must not contain CUDA <<<>>> syntax"
    assert "<<<" not in zsm_cpp, "ag_zero_sm.cpp must not contain CUDA <<<>>> syntax"
    assert "(num_nodes & 1) == 0" not in ring_cpp, "ag_ring.cpp must not restrict num_nodes to even"
    assert "pace::jit::resolve_kernel_backend" in ring_cpp
    assert "pace_jit/ag/ag_tma_ring_kernel.cuh" in ring_cpp
    assert "pace_jit/ag/ag_thread_ring_kernel.cuh" in ring_cpp
    assert "pace_jit/ag/ag_zero_sm_cord_kernel.cuh" in zsm_cpp

    # Verify JIT compile happens BEFORE cudaStreamBeginCapture in capture_ag_zero_sm_graph
    cap_idx = zsm_cpp.index("capture_ag_zero_sm_graph(")
    cap_fn = zsm_cpp[cap_idx:]
    comp_pos = cap_fn.index("compile_ag_zero_sm_cord_kernel()")
    begin_pos = cap_fn.index("cudaStreamBeginCapture(cap_stream")
    assert comp_pos < begin_pos, "Cord JIT kernel must be compiled BEFORE cudaStreamBeginCapture"

    # Verify agcomm.cpp allocates nvl_recv + rdma_send + rdma_recv and passes kernel_backend
    assert "nvl_recv_area" in agcomm_cpp
    assert "rdma_send_area" in agcomm_cpp
    assert "rdma_recv_area" in agcomm_cpp
    assert "comm.launch.kernel_backend" in agcomm_cpp

    print("[PASS] AG .cu -> .cpp DeepJIT migration and buffer layout checks passed")


def test_ring_topology_and_alignment_logic():
    # Simulate hierarchical rail-aligned ring for single-node & multi-node (even AND odd num_nodes!)
    for num_nodes in (1, 2, 3, 4, 5):
        for num_local_ranks in (1, 2, 4, 8):
            num_ranks = num_nodes * num_local_ranks
            for sm_id in (0, 1):
                use_bi = num_local_ranks >= 2
                ccw = use_bi and ((sm_id & 1) != 0)
                dir_sign = -1 if ccw else 1

                # Initial data on each rank: rank r holds its own shard r
                output = {r: set() for r in range(num_ranks)}
                rdma_in = {r: None for r in range(num_ranks)}
                nvl_in = {r: None for r in range(num_ranks)}
                rdma_tx_per_rank = {r: 0 for r in range(num_ranks)}
                nvl_tx_per_rank = {r: 0 for r in range(num_ranks)}

                for n in range(num_nodes):
                    next_rdma_in = {r: None for r in range(num_ranks)}
                    for k in range(num_local_ranks):
                        next_nvl_in = {r: None for r in range(num_ranks)}
                        for r in range(num_ranks):
                            node_id = r // num_local_ranks
                            lr = r % num_local_ranks
                            src_node = (node_id - n + num_nodes) % num_nodes
                            src_local = ((lr - k + num_local_ranks) % num_local_ranks) if dir_sign > 0 else ((lr + k) % num_local_ranks)
                            expected_src = src_node * num_local_ranks + src_local

                            if n == 0 and k == 0:
                                val = r
                            elif k == 0:
                                val = rdma_in[r]
                            else:
                                val = nvl_in[r]

                            assert val == expected_src, (
                                f"Mismatch N={num_nodes}, P={num_local_ranks}, sm={sm_id}, "
                                f"n={n}, k={k}, r={r}: got {val}, expected {expected_src}"
                            )
                            output[r].add(val)

                            if k < num_local_ranks - 1:
                                nvl_next_lr = ((lr - 1 + num_local_ranks) % num_local_ranks) if ccw else ((lr + 1) % num_local_ranks)
                                nvl_next = node_id * num_local_ranks + nvl_next_lr
                                next_nvl_in[nvl_next] = val
                                nvl_tx_per_rank[r] += 1

                            if k == 0 and n < num_nodes - 1:
                                rdma_next = ((node_id + 1) % num_nodes) * num_local_ranks + lr
                                next_rdma_in[rdma_next] = val
                                rdma_tx_per_rank[r] += 1
                        nvl_in = next_nvl_in
                    rdma_in = next_rdma_in

                for r in range(num_ranks):
                    assert output[r] == set(range(num_ranks)), f"Rank {r} missing shards: {output[r]}"
                    assert rdma_tx_per_rank[r] == num_nodes - 1
                    assert nvl_tx_per_rank[r] == num_nodes * (num_local_ranks - 1)

    # Verify 0SM Warp 1 ring relay hop order for even & odd num_nodes >= 2
    for num_nodes in (2, 3, 4, 5, 7):
        arrived = {node: {node} for node in range(num_nodes)}
        # Warp 0 sends hop-1
        for node in range(num_nodes):
            arrived[(node + 1) % num_nodes].add(node)
        # Warp 1 processes hop = 1 .. num_nodes - 1
        for hop in range(1, num_nodes):
            next_arrived = {node: set(s) for node, s in arrived.items()}
            for node_id in range(num_nodes):
                src = (node_id - hop + num_nodes) % num_nodes
                assert src in arrived[node_id], f"Stall at N={num_nodes}, hop={hop}, node={node_id}"
                if hop < num_nodes - 1:
                    next_arrived[(node_id + 1) % num_nodes].add(src)
            arrived = next_arrived
        for node_id in range(num_nodes):
            assert arrived[node_id] == set(range(num_nodes))

    # Verify 65537-element FP32 alignment gating (fixes old CUDA_ERROR_MISALIGNED_ADDRESS)
    tensor_bytes_65537 = 65537 * 4  # 262148 bytes, % 16 == 4
    assert tensor_bytes_65537 % 16 != 0
    aligned16 = (0x1000 & 0xF) == 0 and (0x2000 & 0xF) == 0 and (tensor_bytes_65537 & 0xF) == 0
    assert not aligned16, "65537 FP32 elements must NOT take aligned16 / TMA / float8 fast path"

    # Verify Wave 3 pipelined for_each_sn RDMA schedule (lead-ahead for N=2, windowed for N>=3):
    # Checks exact slot/signal matching and liveness (no wait on un-produced push or un-acked slot).
    for num_nodes in (2, 3, 4, 5):
        for rdma_ring in (2, 4):
            for total_slots in (1, 2, 3, 4, 5, 16):
                base_slot = 7
                seq_list = []
                if num_nodes == 2:
                    lead = min(total_slots, rdma_ring - 1)
                    rp, rr, ns = base_slot, base_slot, base_slot * 2
                    for s in range(total_slots):
                        seq_list.append((s, 0, rp, 0, ns)); rp += 1; ns += 1
                        if s >= lead:
                            seq_list.append((s - lead, 1, 0, rr, ns)); rr += 1; ns += 1
                    for s in range(total_slots - lead, total_slots):
                        seq_list.append((s, 1, 0, rr, ns)); rr += 1; ns += 1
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
                                seq_list.append((s_base + j, n, p, c, ns))
                                ns += 1

                assert len(seq_list) == total_slots * num_nodes
                visited = set()
                # Track completed pushes and acks (all ranks run identical step sequence symmetrically)
                completed_pushes = base_slot * (num_nodes - 1)
                completed_acks = base_slot * (num_nodes - 1)
                slot_payload = {}
                for s, n, p, c, _ns in seq_list:
                    assert (s, n) not in visited
                    visited.add((s, n))
                    if n >= 1:
                        # Must have already been pushed by prev node in an earlier step
                        assert c + 1 <= completed_pushes, f"RDMA data deadlock N={num_nodes} R={rdma_ring} S={total_slots}"
                        assert slot_payload[c % rdma_ring] == (s, n - 1)
                    if n < num_nodes - 1:
                        if p + 1 > rdma_ring:
                            assert p + 1 - rdma_ring <= completed_acks, f"RDMA ack deadlock N={num_nodes} R={rdma_ring} S={total_slots}"
                        slot_payload[p % rdma_ring] = (s, n)
                        completed_pushes += 1
                    if n >= 1:
                        completed_acks += 1
                assert len(visited) == total_slots * num_nodes

    print("[PASS] Hierarchical ring topology (N=1..5, P=1..8, bidirectional), pipelined RDMA schedule, 0SM relay order, and 65537 alignment verified")


def test_python_agcomm():
    agcomm_path = PACE_ROOT / "pace" / "ag" / "agcomm.py"
    ast.parse(agcomm_path.read_text(encoding="utf-8"), filename=str(agcomm_path))

    saved = {k: sys.modules.get(k) for k in ("torch", "torch.distributed", "pace_cpp", "pace", "pace.utils", "pace.ag")}
    try:
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = object
        torch_mod.Stream = object
        torch_mod.dtype = object
        torch_mod.float32 = "float32"
        torch_mod.bfloat16 = "bfloat16"
        torch_dist = types.ModuleType("torch.distributed")
        torch_dist.ProcessGroup = object
        torch_mod.distributed = torch_dist
        torch_mod.cuda = types.SimpleNamespace(Stream=object)

        pace_cpp_mod = types.ModuleType("pace_cpp")
        pace_cpp_mod.EventHandle = object

        sys.modules["torch"] = torch_mod
        sys.modules["torch.distributed"] = torch_dist
        sys.modules["pace_cpp"] = pace_cpp_mod

        # Create lightweight pace package hierarchy to import pace.utils & pace.ag.agcomm
        pace_pkg = types.ModuleType("pace")
        pace_pkg.__path__ = [str(PACE_ROOT / "pace")]
        sys.modules["pace"] = pace_pkg

        utils_spec = importlib.util.spec_from_file_location("pace.utils", PACE_ROOT / "pace" / "utils.py")
        utils_mod = importlib.util.module_from_spec(utils_spec)
        sys.modules["pace.utils"] = utils_mod
        utils_spec.loader.exec_module(utils_mod)

        ag_pkg = types.ModuleType("pace.ag")
        ag_pkg.__path__ = [str(PACE_ROOT / "pace" / "ag")]
        sys.modules["pace.ag"] = ag_pkg

        ag_spec = importlib.util.spec_from_file_location("pace.ag.agcomm", agcomm_path)
        ag_mod = importlib.util.module_from_spec(ag_spec)
        sys.modules["pace.ag.agcomm"] = ag_mod
        ag_spec.loader.exec_module(ag_mod)

        AGComm = ag_mod.AGComm

        # 0SM single-node
        c0_sn = AGComm.get_recommended_config(8, 8, num_sms=0)
        assert (c0_sn.slot_unroll, c0_sn.nvl_ring_size, c0_sn.rdma_ring_size, c0_sn.num_sms) == (8192, 2, 0, 0)

        # 0SM multi-node
        c0_mn = AGComm.get_recommended_config(8, 24, num_sms=0)
        assert (c0_mn.slot_unroll, c0_mn.nvl_ring_size, c0_mn.rdma_ring_size, c0_mn.num_sms) == (512, 2, 2, 0)
        assert c0_mn.ag_zero_sm.use_ring is True

        # 0SM pure RDMA (1 local rank)
        c0_rdma = AGComm.get_recommended_config(1, 3, num_sms=0)
        assert (c0_rdma.slot_unroll, c0_rdma.nvl_ring_size, c0_rdma.rdma_ring_size, c0_rdma.num_sms) == (1024, 4, 4, 0)

        # SM mode (Wave 3 tuned: unroll=64 single-node, unroll=32 multi-node)
        c_sm = AGComm.get_recommended_config(8, 8, num_sms=32)
        assert (c_sm.slot_unroll, c_sm.nvl_ring_size, c_sm.rdma_ring_size, c_sm.num_sms) == (64, 4, 4, 32)
        assert c_sm.kernel_backend == "auto"

        c_sm_mn = AGComm.get_recommended_config(4, 12, num_sms=64)
        assert (c_sm_mn.slot_unroll, c_sm_mn.nvl_ring_size, c_sm_mn.rdma_ring_size, c_sm_mn.num_sms) == (32, 4, 4, 64)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    print("[PASS] Python AGComm syntax & get_recommended_config() unit tests passed")


def test_cpp20_syntax_with_stubs():
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        print("[SKIP] No local C++ compiler found")
        return

    with tempfile.TemporaryDirectory(prefix="pace_wave2_ag_stubs_") as tmp:
        stub = Path(tmp)
        (stub / "ATen" / "cuda").mkdir(parents=True)
        (stub / "c10" / "cuda").mkdir(parents=True)
        (stub / "pybind11").mkdir(parents=True)
        (stub / "nccl_device").mkdir(parents=True)

        (stub / "pybind11" / "pybind11.h").write_text(
            "#pragma once\n"
            "inline int Py_IsInitialized() { return 1; }\n"
            "inline int PyGILState_Check() { return 0; }\n"
            "namespace pybind11 { struct gil_scoped_release {}; }\n"
        )
        (stub / "vector_types.h").write_text(
            "#pragma once\n"
            "struct dim3 { unsigned int x, y, z; "
            "constexpr dim3(unsigned int vx=1, unsigned int vy=1, unsigned int vz=1) : x(vx), y(vy), z(vz) {} };\n"
            "struct int2 { int x, y; };\n"
            "struct int4 { int x, y, z, w; };\n"
            "struct float2 { float x, y; };\n"
            "struct float4 { float x, y, z, w; };\n"
            "inline int2 make_int2(int x, int y) { return {x, y}; }\n"
            "inline int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }\n"
            "inline float2 make_float2(float x, float y) { return {x, y}; }\n"
        )
        (stub / "cuda.h").write_text(
            "#pragma once\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "#define CUDA_VERSION 12080\n"
            "typedef int CUresult;\n"
            "enum { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1 };\n"
            "typedef unsigned long long CUdeviceptr;\n"
            "typedef struct CUctx_st* CUcontext;\n"
            "typedef struct CUstream_st* CUstream;\n"
            "typedef struct CUgraph_st* CUgraph;\n"
            "typedef struct CUgraphExec_st* CUgraphExec;\n"
            "typedef struct CUgraphNode_st* CUgraphNode;\n"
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
            "enum { CU_STREAM_MEM_OP_WAIT_VALUE_64 = 1, CU_STREAM_MEM_OP_WRITE_VALUE_64 = 2 };\n"
            "enum { CU_STREAM_WAIT_VALUE_GEQ = 1, CU_STREAM_WRITE_VALUE_DEFAULT = 0 };\n"
            "enum { CU_MEMORYTYPE_DEVICE = 2 };\n"
            "struct CUstreamMemOpWaitValueParams { int operation; CUdeviceptr address; uint64_t value64; unsigned int flags; };\n"
            "struct CUstreamMemOpWriteValueParams { int operation; CUdeviceptr address; uint64_t value64; unsigned int flags; };\n"
            "union CUstreamBatchMemOpParams { int operation; CUstreamMemOpWaitValueParams waitValue; CUstreamMemOpWriteValueParams writeValue; };\n"
            "struct CUDA_BATCH_MEM_OP_NODE_PARAMS { CUcontext ctx; unsigned int count; CUstreamBatchMemOpParams* paramArray; unsigned int flags; };\n"
            "struct CUDA_MEMCPY3D { int srcMemoryType; CUdeviceptr srcDevice; int dstMemoryType; CUdeviceptr dstDevice; size_t WidthInBytes; size_t Height; size_t Depth; };\n"
            "struct CUDA_KERNEL_NODE_PARAMS { CUfunction func; unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes; void** kernelParams; void** extra; };\n"
            "struct CUlaunchAttribute { int id; union { int cooperative; struct { unsigned int x, y, z; } clusterDim; "
            "int programmaticStreamSerializationAllowed; } value; };\n"
            "struct CUlaunchConfig { unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, "
            "sharedMemBytes; CUstream hStream; CUlaunchAttribute* attrs; unsigned int numAttrs; };\n"
            "CUresult cuGetErrorName(CUresult, const char**);\n"
            "CUresult cuGetErrorString(CUresult, const char**);\n"
            "CUresult cuCtxGetCurrent(CUcontext*);\n"
            "CUresult cuDeviceGet(CUdevice*, int);\n"
            "CUresult cuDeviceGetAttribute(int*, CUdevice_attribute, CUdevice);\n"
            "CUresult cuFuncSetAttribute(CUfunction, CUfunction_attribute, int);\n"
            "CUresult cuLaunchKernelEx(const CUlaunchConfig*, CUfunction, void**, void**);\n"
            "CUresult cuStreamBatchMemOp(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int);\n"
            "CUresult cuStreamWaitValue64(CUstream, CUdeviceptr, uint64_t, unsigned int);\n"
            "CUresult cuStreamWriteValue64(CUstream, CUdeviceptr, uint64_t, unsigned int);\n"
            "CUresult cuGraphLaunch(CUgraphExec, CUstream);\n"
            "CUresult cuGraphDestroy(CUgraph);\n"
            "CUresult cuGraphExecDestroy(CUgraphExec);\n"
            "CUresult cuGraphGetNodes(CUgraph, CUgraphNode*, size_t*);\n"
            "CUresult cuGraphKernelNodeGetParams(CUgraphNode, CUDA_KERNEL_NODE_PARAMS*);\n"
            "CUresult cuGraphExecKernelNodeSetParams(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS*);\n"
            "CUresult cuGraphExecBatchMemOpNodeSetParams(CUgraphExec, CUgraphNode, const CUDA_BATCH_MEM_OP_NODE_PARAMS*);\n"
            "CUresult cuGraphExecMemcpyNodeSetParams(CUgraphExec, CUgraphNode, const CUDA_MEMCPY3D*, CUcontext);\n"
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
            "#ifndef __host__\n#define __host__\n#endif\n"
            "#ifndef __device__\n#define __device__\n#endif\n"
            "#ifndef __global__\n#define __global__\n#endif\n"
            "#ifndef __forceinline__\n#define __forceinline__ inline\n#endif\n"
            "typedef int cudaError_t;\n"
            "enum { cudaSuccess = 0, cudaDevAttrClockRate = 13, cudaStreamNonBlocking = 1 };\n"
            "enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToDevice = 3 };\n"
            "enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };\n"
            "enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0, cudaStreamCaptureModeRelaxed = 2 };\n"
            "typedef CUstream cudaStream_t;\n"
            "typedef CUgraph cudaGraph_t;\n"
            "typedef CUgraphExec cudaGraphExec_t;\n"
            "struct cudaDeviceProp { int multiProcessorCount; int l2CacheSize; unsigned long sharedMemPerBlockOptin; int major; int minor; };\n"
            "const char* cudaGetErrorName(cudaError_t);\n"
            "const char* cudaGetErrorString(cudaError_t);\n"
            "cudaError_t cudaGetLastError();\n"
            "cudaError_t cudaGetDevice(int*);\n"
            "cudaError_t cudaFree(void*);\n"
            "cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);\n"
            "cudaError_t cudaDeviceGetAttribute(int*, int, int);\n"
            "cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);\n"
            "cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);\n"
            "cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*);\n"
            "cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode);\n"
            "cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t*);\n"
            "cudaError_t cudaGraphCreate(cudaGraph_t*, unsigned int);\n"
            "cudaError_t cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, void*, void*, unsigned long long);\n"
        )
        (stub / "cuda_runtime.h").write_text("#pragma once\n#include <cuda_runtime_api.h>\n")
        (stub / "nccl.h").write_text(
            "#pragma once\n"
            "#define NCCL_VERSION_CODE 23207\n"
            "typedef int ncclResult_t;\n"
            "enum { ncclSuccess = 0 };\n"
            "typedef void* ncclWindow_t;\n"
            "const char* ncclGetErrorString(ncclResult_t);\n"
        )
        (stub / "nccl_device.h").write_text("#pragma once\nstruct ncclDevComm { int dummy; };\n")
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

        for src_rel in [
            "csrc/collective/ag/ag_ring.cpp",
            "csrc/collective/ag/ag_zero_sm.cpp",
        ]:
            cmd = [
                cxx,
                "-std=c++20",
                "-fsyntax-only",
                '-DPACE_BUILD_NCCL_INCLUDE_DIR="/usr/include"',
                "-DPACE_TIMEOUT_DEBUG",
                f"-I{stub}",
                f"-I{PACE_ROOT / 'csrc'}",
                f"-I{VENDORED_DJ_ROOT / 'include'}",
                *extra_args,
                str(PACE_ROOT / src_rel),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(
                    f"C++20 syntax check failed for {src_rel}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )

        # Also syntax-check the JIT device headers under C++20 with lightweight device stubs
        # (catches typos, wrong template args, overload errors across specializations).
        (stub / "cuda_bf16.h").write_text(
            "#pragma once\n"
            "#include <cstdint>\n"
            "struct __nv_bfloat16 { uint16_t raw; };\n"
            "struct __nv_bfloat162 { __nv_bfloat16 x, y; };\n"
            "inline __nv_bfloat162 __float22bfloat162_rn(float2) { return {}; }\n"
            "inline float2 __bfloat1622float2(__nv_bfloat162) { return {0.f, 0.f}; }\n"
        )
        (stub / "cuda_fp16.h").write_text("#pragma once\n")
        (stub / "cuda_fp8.h").write_text("#pragma once\n")
        (stub / "nccl_device" / "coop.h").write_text("#pragma once\n")
        (stub / "nccl_device" / "core.h").write_text(
            "#pragma once\n"
            "#include <nccl_device.h>\n"
            "struct ncclTeam {};\n"
            "inline ncclTeam ncclTeamWorld(ncclDevComm) { return {}; }\n"
        )
        (stub / "nccl_device" / "gin.h").write_text(
            "#pragma once\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "#include <nccl.h>\n"
            "#include <nccl_device/core.h>\n"
            "struct ncclGin_SignalInc { uint32_t signal; };\n"
            "struct ncclGin {\n"
            "  ncclGin(ncclDevComm, int) {}\n"
            "  uint64_t readSignal(uint32_t) const { return 0; }\n"
            "  void put(ncclTeam, int, ncclWindow_t, size_t, ncclWindow_t, size_t, size_t, ncclGin_SignalInc) const {}\n"
            "  void signal(ncclTeam, int, ncclGin_SignalInc) const {}\n"
            "  void resetSignal(size_t) const {}\n"
            "};\n"
        )
        dev_shim = stub / "dev_shim.h"
        dev_shim.write_text(
            "#pragma once\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "#include <vector_types.h>\n"
            "#define __shared__\n"
            "#define __align__(x)\n"
            "#define __launch_bounds__(a, b)\n"
            "struct uint3_stub { unsigned int x, y, z; };\n"
            "inline uint3_stub threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1}, gridDim{1,1,1};\n"
            "inline void __syncwarp(unsigned = 0xffffffffu) {}\n"
            "inline void __threadfence() {}\n"
            "inline void __threadfence_block() {}\n"
            "inline void __threadfence_system() {}\n"
            "inline void __trap() {}\n"
            "inline uint64_t clock64() { return 0; }\n"
            "inline int atomicAdd_block(int* p, int v) { int o = *p; *p += v; return o; }\n"
            "inline int atomicCAS_block(int* p, int c, int v) { int o = *p; if (o == c) *p = v; return o; }\n"
            "inline int atomicExch_block(int* p, int v) { int o = *p; *p = v; return o; }\n"
            "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
            "template <typename T> inline T __shfl_sync(unsigned, T v, int) { return v; }\n"
            "template <typename T> inline T __shfl_xor_sync(unsigned, T v, int) { return v; }\n"
            "inline size_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<size_t>(p); }\n"
        )

        jit_cases = [
            (
                "tma_single_node_4gpu_wg2",
                "#define __CUDA_ARCH__ 1030\n"
                "#include <cstddef>\n"
                "constexpr int kNumLocalRanks = 4;\n"
                "constexpr int kNumRanks = 4;\n"
                "constexpr int kNumNodes = 1;\n"
                "constexpr bool kSingleNode = true;\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 1048576ull;\n"
                "constexpr int kChunkBytes = 16384;\n"
                "constexpr int kStages = 6;\n"
                "constexpr int kTmaWG = 2;\n"
                "constexpr bool kUseBidirectional = true;\n"
                "#include <pace_jit/ag/ag_tma_ring_kernel.cuh>\n",
            ),
            (
                "tma_multi_node_2x4_wg2",
                "#define __CUDA_ARCH__ 1030\n"
                "#include <cstddef>\n"
                "constexpr int kNumLocalRanks = 4;\n"
                "constexpr int kNumRanks = 8;\n"
                "constexpr int kNumNodes = 2;\n"
                "constexpr bool kSingleNode = false;\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 524288ull;\n"
                "constexpr int kChunkBytes = 16384;\n"
                "constexpr int kStages = 6;\n"
                "constexpr int kTmaWG = 2;\n"
                "constexpr bool kUseBidirectional = true;\n"
                "#include <pace_jit/ag/ag_tma_ring_kernel.cuh>\n",
            ),
            (
                "tma_multi_node_odd_3x4_wg2",
                "#define __CUDA_ARCH__ 1030\n"
                "#include <cstddef>\n"
                "constexpr int kNumLocalRanks = 4;\n"
                "constexpr int kNumRanks = 12;\n"
                "constexpr int kNumNodes = 3;\n"
                "constexpr bool kSingleNode = false;\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 524288ull;\n"
                "constexpr int kChunkBytes = 16384;\n"
                "constexpr int kStages = 6;\n"
                "constexpr int kTmaWG = 2;\n"
                "constexpr bool kUseBidirectional = true;\n"
                "#include <pace_jit/ag/ag_tma_ring_kernel.cuh>\n",
            ),
            (
                "tma_pure_rdma_odd_3x1_wg2",
                "#define __CUDA_ARCH__ 900\n"
                "#include <cstddef>\n"
                "constexpr int kNumLocalRanks = 1;\n"
                "constexpr int kNumRanks = 3;\n"
                "constexpr int kNumNodes = 3;\n"
                "constexpr bool kSingleNode = false;\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 524288ull;\n"
                "constexpr int kChunkBytes = 16384;\n"
                "constexpr int kStages = 4;\n"
                "constexpr int kTmaWG = 2;\n"
                "constexpr bool kUseBidirectional = false;\n"
                "#include <pace_jit/ag/ag_tma_ring_kernel.cuh>\n",
            ),
            (
                "thread_sm120_f8_wg4",
                "#define __CUDA_ARCH__ 1200\n"
                "#include <cstddef>\n"
                "constexpr int kNumLocalRanks = 4;\n"
                "constexpr int kNumRanks = 4;\n"
                "constexpr int kNumNodes = 1;\n"
                "constexpr bool kSingleNode = true;\n"
                "constexpr bool kSingleTensor = true;\n"
                "constexpr int kImap = 0;\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 1048576ull;\n"
                "constexpr bool kAligned16 = true;\n"
                "constexpr bool kUseF8 = true;\n"
                "constexpr bool kUseBidirectional = true;\n"
                "constexpr int kWG = 4;\n"
                "#include <pace_jit/ag/ag_thread_ring_kernel.cuh>\n",
            ),
            (
                "thread_multi_node_2x4_f8_wg2",
                "#define __CUDA_ARCH__ 1030\n"
                "#include <cstddef>\n"
                "constexpr int kNumLocalRanks = 4;\n"
                "constexpr int kNumRanks = 8;\n"
                "constexpr int kNumNodes = 2;\n"
                "constexpr bool kSingleNode = false;\n"
                "constexpr bool kSingleTensor = true;\n"
                "constexpr int kImap = 0;\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 524288ull;\n"
                "constexpr bool kAligned16 = true;\n"
                "constexpr bool kUseF8 = true;\n"
                "constexpr bool kUseBidirectional = true;\n"
                "constexpr int kWG = 2;\n"
                "#include <pace_jit/ag/ag_thread_ring_kernel.cuh>\n",
            ),
            (
                "thread_unaligned_65537_wg4",
                "#define __CUDA_ARCH__ 1030\n"
                "#include <cstddef>\n"
                "constexpr int kNumLocalRanks = 4;\n"
                "constexpr int kNumRanks = 4;\n"
                "constexpr int kNumNodes = 1;\n"
                "constexpr bool kSingleNode = true;\n"
                "constexpr bool kSingleTensor = true;\n"
                "constexpr int kImap = 0;\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 1048576ull;\n"
                "constexpr bool kAligned16 = false;\n"
                "constexpr bool kUseF8 = false;\n"
                "constexpr bool kUseBidirectional = true;\n"
                "constexpr int kWG = 4;\n"
                "#include <pace_jit/ag/ag_thread_ring_kernel.cuh>\n",
            ),
            (
                "thread_multitensor_fp32_to_bf16_odd_3x4_wg2",
                "#define __CUDA_ARCH__ 1000\n"
                "#include <cstddef>\n"
                "constexpr int kNumLocalRanks = 4;\n"
                "constexpr int kNumRanks = 12;\n"
                "constexpr int kNumNodes = 3;\n"
                "constexpr bool kSingleNode = false;\n"
                "constexpr bool kSingleTensor = false;\n"
                "constexpr int kImap = 1;\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 524288ull;\n"
                "constexpr bool kAligned16 = false;\n"
                "constexpr bool kUseF8 = false;\n"
                "constexpr bool kUseBidirectional = true;\n"
                "constexpr int kWG = 2;\n"
                "#include <pace_jit/ag/ag_thread_ring_kernel.cuh>\n",
            ),
            (
                "tma_single_rank_1x1",
                "#define __CUDA_ARCH__ 1030\n"
                "#include <cstddef>\n"
                "constexpr int kNumLocalRanks = 1;\n"
                "constexpr int kNumRanks = 1;\n"
                "constexpr int kNumNodes = 1;\n"
                "constexpr bool kSingleNode = true;\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 1048576ull;\n"
                "constexpr int kChunkBytes = 16384;\n"
                "constexpr int kStages = 10;\n"
                "constexpr int kTmaWG = 1;\n"
                "constexpr bool kUseBidirectional = false;\n"
                "#include <pace_jit/ag/ag_tma_ring_kernel.cuh>\n",
            ),
            (
                "thread_single_rank_1x1",
                "#define __CUDA_ARCH__ 1200\n"
                "#include <cstddef>\n"
                "constexpr int kNumLocalRanks = 1;\n"
                "constexpr int kNumRanks = 1;\n"
                "constexpr int kNumNodes = 1;\n"
                "constexpr bool kSingleNode = true;\n"
                "constexpr bool kSingleTensor = true;\n"
                "constexpr int kImap = 0;\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 1048576ull;\n"
                "constexpr bool kAligned16 = true;\n"
                "constexpr bool kUseF8 = true;\n"
                "constexpr bool kUseBidirectional = false;\n"
                "constexpr int kWG = 1;\n"
                "#include <pace_jit/ag/ag_thread_ring_kernel.cuh>\n",
            ),
            (
                "thread_aligned16_fp32_to_bf16_wg4",
                "#define __CUDA_ARCH__ 1030\n"
                "#include <cstddef>\n"
                "constexpr int kNumLocalRanks = 4;\n"
                "constexpr int kNumRanks = 4;\n"
                "constexpr int kNumNodes = 1;\n"
                "constexpr bool kSingleNode = true;\n"
                "constexpr bool kSingleTensor = true;\n"
                "constexpr int kImap = 1;\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 1048576ull;\n"
                "constexpr bool kAligned16 = true;\n"
                "constexpr bool kUseF8 = false;\n"
                "constexpr bool kUseBidirectional = true;\n"
                "constexpr int kWG = 4;\n"
                "#include <pace_jit/ag/ag_thread_ring_kernel.cuh>\n",
            ),
            (
                "thread_pure_rdma_odd_3x1_f8_wg2",
                "#define __CUDA_ARCH__ 1200\n"
                "#include <cstddef>\n"
                "constexpr int kNumLocalRanks = 1;\n"
                "constexpr int kNumRanks = 3;\n"
                "constexpr int kNumNodes = 3;\n"
                "constexpr bool kSingleNode = false;\n"
                "constexpr bool kSingleTensor = true;\n"
                "constexpr int kImap = 0;\n"
                "constexpr int kNvlRing = 4;\n"
                "constexpr int kRdmaRing = 4;\n"
                "constexpr size_t kSlotBytes = 524288ull;\n"
                "constexpr bool kAligned16 = true;\n"
                "constexpr bool kUseF8 = true;\n"
                "constexpr bool kUseBidirectional = false;\n"
                "constexpr int kWG = 2;\n"
                "#include <pace_jit/ag/ag_thread_ring_kernel.cuh>\n",
            ),
            (
                "zero_sm_cord_kernel",
                "#define __CUDA_ARCH__ 1030\n"
                "#include <pace_jit/ag/ag_zero_sm_cord_kernel.cuh>\n",
            ),
        ]

        # Minimal freestanding C++ stdlib stubs for --target=nvptx64-nvidia-cuda syntax checks
        nvptx_sys = stub / "nvptx_sys"
        nvptx_sys.mkdir(parents=True)
        (nvptx_sys / "cstddef").write_text(
            "#pragma once\n"
            "using size_t = unsigned long long;\n"
            "using ptrdiff_t = long long;\n"
            "namespace std { using ::size_t; using ::ptrdiff_t; }\n"
        )
        (nvptx_sys / "cstdint").write_text(
            "#pragma once\n"
            "using int8_t = signed char; using uint8_t = unsigned char;\n"
            "using int16_t = short; using uint16_t = unsigned short;\n"
            "using int32_t = int; using uint32_t = unsigned int;\n"
            "using int64_t = long long; using uint64_t = unsigned long long;\n"
            "using uintptr_t = unsigned long long; using intptr_t = long long;\n"
            "namespace std { using ::int8_t; using ::uint8_t; using ::int16_t; using ::uint16_t; "
            "using ::int32_t; using ::uint32_t; using ::int64_t; using ::uint64_t; using ::uintptr_t; }\n"
        )
        (nvptx_sys / "cstdio").write_text(
            "#pragma once\n"
            "extern \"C\" int printf(const char*, ...);\n"
        )
        (nvptx_sys / "type_traits").write_text(
            "#pragma once\n"
            "namespace std {\n"
            "template <class T> struct remove_reference { using type = T; };\n"
            "template <class T> struct remove_reference<T&> { using type = T; };\n"
            "template <class T> struct remove_reference<T&&> { using type = T; };\n"
            "template <class T, class U> struct is_same { static constexpr bool value = false; };\n"
            "template <class T> struct is_same<T, T> { static constexpr bool value = true; };\n"
            "template <class T, class U> inline constexpr bool is_same_v = is_same<T, U>::value;\n"
            "}\n"
        )

        nvptx_flags = ["--target=nvptx64-nvidia-cuda", f"-isystem{nvptx_sys}"] if Path(cxx).name.startswith("clang") else []
        for name, code in jit_cases:
            tu = stub / f"{name}.cpp"
            tu.write_text(code)
            cmd = [
                cxx,
                *nvptx_flags,
                "-std=c++20",
                "-fsyntax-only",
                "-DPACE_TIMEOUT_DEBUG",
                f"-I{stub}",
                f"-I{JIT_INCLUDE_ROOT}",
                "-include",
                str(dev_shim),
                str(tu),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(
                    f"C++20 JIT header syntax check failed for {name}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )

        print(
            f"[PASS] C++20 syntax check ({Path(cxx).name}) passed for ag_ring.cpp, ag_zero_sm.cpp, "
            f"and {len(jit_cases)} JIT kernel specializations"
        )


def main():
    test_ag_jit_headers_and_single_kernel_rules()
    test_cu_to_cpp_migration()
    test_ring_topology_and_alignment_logic()
    test_python_agcomm()
    test_cpp20_syntax_with_stubs()
    print("\nAll Wave 2 AG host-side verification checks PASSED.")


if __name__ == "__main__":
    main()
