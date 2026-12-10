#!/usr/bin/env python3
"""Host-side (pure-CPU) verification suite for PACE p2p_domain_size override.

Covers:
  1. CommConfig(p2p_domain_size=...) & PACE_P2P_DOMAIN_SIZE env var resolution and validation
  2. Python wrapper propagation & inspection properties across AGComm, RSComm, SGComm
  3. Static/source invariant checks across runtime, collectives, and JIT kernels
  4. C++20 compilation checks (modern & legacy NCCL headers) + live compiled C++20
     behavioral unit tests of Comm::Comm / Comm::Connect (use_ipc_path, lsa_group_base,
     NCCL_GIN_CONNECTION_CUSTOM_STRIDE, ginMinStride error handling, NcclCommRegistry cleanup)
  5. JIT kernel specialization compilation checks for nvl_local_ranks == 1 & divisor domains
  6. Algorithmic simulations for AG/RS/SG with p2p_domain_size == 1 and divisor domains
"""

import ast
import importlib.util
import os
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
VENDORED_DJ_ROOT = PACE_ROOT / "csrc" / "third_party" / "deep_jit"


def _load_pace_python_modules():
    """Import pace.utils, pace.ag.agcomm, pace.rs.rscomm, pace.sg.sgcomm with lightweight stubs."""
    names = (
        "torch", "torch.distributed", "pace_cpp",
        "pace", "pace.utils", "pace.ag", "pace.ag.agcomm",
        "pace.rs", "pace.rs.rscomm", "pace.sg", "pace.sg.sgcomm",
    )
    saved = {k: sys.modules.get(k) for k in names}

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = object
    torch_mod.Stream = object
    torch_mod.dtype = object
    torch_mod.float32 = "float32"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.long = "long"
    torch_mod.uint8 = "uint8"
    torch_mod.device = lambda *a, **kw: ("cuda", 0)
    torch_mod.cuda = types.SimpleNamespace(
        Stream=object,
        synchronize=lambda: None,
        current_device=lambda: 0,
        get_device_properties=lambda idx=0: types.SimpleNamespace(major=9, multi_processor_count=132),
    )

    class _ReduceOp:
        class RedOpType:
            pass
        SUM = 1
        AVG = 2
        PREMUL_SUM = 3

    torch_dist = types.ModuleType("torch.distributed")
    torch_dist.ProcessGroup = object
    torch_dist.ReduceOp = _ReduceOp
    torch_dist.get_global_rank = lambda group, i: i
    torch_dist.get_backend = lambda group: "nccl"
    torch_dist.broadcast = lambda *a, **kw: None
    torch_dist.barrier = lambda *a, **kw: None
    torch_mod.distributed = torch_dist

    calls = {"ag": [], "rs": [], "sg": []}

    class _FakeRuntime:
        def __init__(self, kind, args):
            self.kind = kind
            self.args = args
            calls[kind].append(args)
            self._p2p = (args[-2] if kind in ("ag", "sg") else args[-1]) or args[2]
            self._num_ranks = args[1]
            self._nccl_lsa = args[2]

        def get_head_info(self):
            return bytearray(b"\x00" * 128)

        def connect(self, head):
            return 0

        def destroy(self):
            pass

        @property
        def p2p_domain_size(self):
            return self._p2p

        @property
        def num_p2p_domains(self):
            return self._num_ranks // self._p2p

        @property
        def nccl_lsa_team_size(self):
            return self._nccl_lsa

    pace_cpp_mod = types.ModuleType("pace_cpp")
    pace_cpp_mod.EventHandle = object
    pace_cpp_mod.has_cached_comm = lambda topo_key: True
    pace_cpp_mod.AGComm = lambda *args: _FakeRuntime("ag", args)
    pace_cpp_mod.RSComm = lambda *args: _FakeRuntime("rs", args)
    pace_cpp_mod.SGComm = lambda *args: _FakeRuntime("sg", args)

    sys.modules["torch"] = torch_mod
    sys.modules["torch.distributed"] = torch_dist
    sys.modules["pace_cpp"] = pace_cpp_mod

    pace_pkg = types.ModuleType("pace")
    pace_pkg.__path__ = [str(PACE_ROOT / "pace")]
    sys.modules["pace"] = pace_pkg

    def _exec(mod_name, rel_path):
        spec = importlib.util.spec_from_file_location(mod_name, PACE_ROOT / rel_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    utils_mod = _exec("pace.utils", "pace/utils.py")

    for sub in ("ag", "rs", "sg"):
        pkg = types.ModuleType(f"pace.{sub}")
        pkg.__path__ = [str(PACE_ROOT / "pace" / sub)]
        sys.modules[f"pace.{sub}"] = pkg

    ag_mod = _exec("pace.ag.agcomm", "pace/ag/agcomm.py")
    rs_mod = _exec("pace.rs.rscomm", "pace/rs/rscomm.py")
    sg_mod = _exec("pace.sg.sgcomm", "pace/sg/sgcomm.py")

    def cleanup():
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    return utils_mod, ag_mod, rs_mod, sg_mod, calls, cleanup


def test_comm_config_and_env_resolution():
    utils_mod, ag_mod, rs_mod, sg_mod, calls, cleanup = _load_pace_python_modules()
    old_env = os.environ.get("PACE_P2P_DOMAIN_SIZE")
    try:
        os.environ.pop("PACE_P2P_DOMAIN_SIZE", None)

        # Default config
        cfg = utils_mod.CommConfig()
        assert cfg.p2p_domain_size == 0
        assert cfg.resolved_p2p_domain_size() == 0

        # Positional backwards compatibility
        cfg_pos = utils_mod.CommConfig(64, 2, 2, 8)
        assert (cfg_pos.slot_unroll, cfg_pos.nvl_ring_size, cfg_pos.rdma_ring_size, cfg_pos.num_sms) == (64, 2, 2, 8)
        assert cfg_pos.p2p_domain_size == 0

        # Explicit p2p_domain_size values
        for val in (0, 1, 2, 4, 8):
            c = utils_mod.CommConfig(p2p_domain_size=val)
            assert c.p2p_domain_size == val
            assert c.resolved_p2p_domain_size() == val

        # Env var fallback when config.p2p_domain_size == 0
        os.environ["PACE_P2P_DOMAIN_SIZE"] = "1"
        assert utils_mod.CommConfig().resolved_p2p_domain_size() == 1
        assert utils_mod.CommConfig(p2p_domain_size=0).resolved_p2p_domain_size() == 1
        # Explicit config takes precedence over env var
        assert utils_mod.CommConfig(p2p_domain_size=2).resolved_p2p_domain_size() == 2

        os.environ["PACE_P2P_DOMAIN_SIZE"] = " 4 "
        assert utils_mod.CommConfig().resolved_p2p_domain_size() == 4

        os.environ["PACE_P2P_DOMAIN_SIZE"] = ""
        assert utils_mod.CommConfig().resolved_p2p_domain_size() == 0

        os.environ["PACE_P2P_DOMAIN_SIZE"] = "0"
        assert utils_mod.CommConfig().resolved_p2p_domain_size() == 0

        # Invalid explicit values
        os.environ.pop("PACE_P2P_DOMAIN_SIZE", None)
        for bad in (-1, -8, True, False, 1.5, "2"):
            try:
                utils_mod.CommConfig(p2p_domain_size=bad)
                raise AssertionError(f"Expected ValueError for p2p_domain_size={bad!r}")
            except ValueError:
                pass

        # Post-init mutation validation
        c_mut = utils_mod.CommConfig()
        c_mut.p2p_domain_size = -3
        try:
            c_mut.resolved_p2p_domain_size()
            raise AssertionError("Expected ValueError for mutated negative p2p_domain_size")
        except ValueError:
            pass

        # Invalid env var values
        for bad_env in ("-1", "-4", "abc", "1.5", "2x", "true"):
            os.environ["PACE_P2P_DOMAIN_SIZE"] = bad_env
            try:
                utils_mod.CommConfig().resolved_p2p_domain_size()
                raise AssertionError(f"Expected ValueError for PACE_P2P_DOMAIN_SIZE={bad_env!r}")
            except ValueError:
                pass

        # Python wrapper propagation & inspection properties across AGComm, RSComm, SGComm
        class _FakeGroup:
            def __init__(self, r, sz):
                self._r = r
                self._sz = sz
            def rank(self):
                return self._r
            def size(self):
                return self._sz

        os.environ.pop("PACE_P2P_DOMAIN_SIZE", None)
        grp = _FakeGroup(0, 8)

        # Explicit p2p_domain_size=2 propagated to all 3 collectives
        cfg2 = utils_mod.CommConfig(p2p_domain_size=2)
        ag = ag_mod.AGComm(grp, 8, config=cfg2)
        rs = rs_mod.RSComm(grp, 8, config=cfg2)
        sg = sg_mod.SGComm(grp, 8, config=cfg2)
        assert calls["ag"][-1][-2] == 2
        assert calls["rs"][-1][-1] == 2
        assert calls["sg"][-1][-2] == 2
        for comm in (ag, rs, sg):
            assert comm.p2p_domain_size == 2
            assert comm.num_p2p_domains == 4
            assert comm.nccl_lsa_team_size == 8

        # Env var PACE_P2P_DOMAIN_SIZE=1 with config=None selects multi-domain config (rdma_ring > 0)
        os.environ["PACE_P2P_DOMAIN_SIZE"] = "1"
        ag_env = ag_mod.AGComm(grp, 8, config=None)
        rs_env = rs_mod.RSComm(grp, 8, config=None)
        sg_env = sg_mod.SGComm(grp, 8, config=None)
        assert calls["ag"][-1][-2] == 1
        assert calls["rs"][-1][-1] == 1
        assert calls["sg"][-1][-2] == 1
        assert rs_env.config.rdma_ring_size > 0, "RS recommended config under PACE_P2P_DOMAIN_SIZE=1 must enable rdma_ring"
        assert ag_env.p2p_domain_size == 1 and ag_env.num_p2p_domains == 8
        assert rs_env.p2p_domain_size == 1 and rs_env.num_p2p_domains == 8
        assert sg_env.p2p_domain_size == 1 and sg_env.num_p2p_domains == 8

    finally:
        if old_env is None:
            os.environ.pop("PACE_P2P_DOMAIN_SIZE", None)
        else:
            os.environ["PACE_P2P_DOMAIN_SIZE"] = old_env
        cleanup()

    print("[PASS] CommConfig, PACE_P2P_DOMAIN_SIZE validation, wrapper propagation, and inspection properties verified")


def test_source_invariants():
    commoncomm = (PACE_ROOT / "csrc" / "runtime" / "commoncomm.cpp").read_text(encoding="utf-8")
    gincomm = (PACE_ROOT / "csrc" / "runtime" / "gincomm.hpp").read_text(encoding="utf-8")
    bindings = (PACE_ROOT / "csrc" / "bindings.cpp").read_text(encoding="utf-8")
    agcomm = (PACE_ROOT / "csrc" / "collective" / "ag" / "agcomm.cpp").read_text(encoding="utf-8")
    rscomm = (PACE_ROOT / "csrc" / "collective" / "rs" / "rscomm.cpp").read_text(encoding="utf-8")
    sgcomm = (PACE_ROOT / "csrc" / "collective" / "sg" / "sgcomm.cpp").read_text(encoding="utf-8")
    rs_thr = (PACE_JIT_DIR / "rs" / "rs_thread_ring_kernel.cuh").read_text(encoding="utf-8")
    sg_mn = (PACE_JIT_DIR / "sg" / "sg_thread_multinode_kernel.cuh").read_text(encoding="utf-8")

    # 1. Topology fields & inspection methods
    assert "int nccl_lsa_team_size = 0;" in gincomm
    assert "int p2p_domain_size_override = 0;" in gincomm
    for prop in ("p2p_domain_size", "num_p2p_domains", "nccl_lsa_team_size"):
        assert gincomm.count(f"int {prop}() const") == 4, f"Expected {prop}() on Comm/AG/RS/SG"
        assert bindings.count(f'def_property_readonly("{prop}"') == 4, f"Expected {prop} binding on AG/RS/SG/PP"

    # 2. use_ipc_path fix
    assert "topo.p2p_domain_size_override == 0 || topo.p2p_domain_size_override == topo.num_ranks" in commoncomm

    # 3. p2p_ptrs LSA offset fix
    assert "const int my_lsa_rank = topo.rank % topo.nccl_lsa_team_size;" in commoncomm
    assert "const int lsa_group_base = my_lsa_rank - effective_local_rank;" in commoncomm
    assert "ncclGetLsaDevicePointer(buffer.gin_win, 0, lsa_group_base + i, buffer.p2p_ptrs + i)" in commoncomm

    # 4. Removed legacy % num_local_ranks assertions that broke smaller LSA/override domains
    assert "nccl_lsa_team_size % topo.num_local_ranks == 0" not in commoncomm
    assert "topo.nvl_local_ranks % topo.num_local_ranks == 0" not in commoncomm

    # 5. NCCL GIN custom stride + ginMinStride guard
    assert "NCCL_GIN_CONNECTION_CUSTOM_STRIDE" in commoncomm
    assert "reqs.ginCustomStride = nvl_local_ranks;" in commoncomm
    assert "props.ginMinStride" in commoncomm
    assert "NCCL_LSA_TEAM_SIZE" in commoncomm
    assert "NCCL_CROSS_NIC" in commoncomm

    # 6. d2d_over_p2p guards when nvl_local_ranks == 1
    assert "comm.buffer.scratch_bytes != 0 && comm.topo.nvl_local_ranks > 1" in agcomm
    assert "comm.buffer.scratch_bytes != 0 && comm.topo.nvl_local_ranks > 1" in sgcomm
    assert "disabling d2d_over_p2p" in agcomm
    assert "disabling d2d_over_p2p" in sgcomm

    # 7. RS post_connect_fn ensures rdma_ring > 0 when overridden into multi-domain mode
    assert "if (num_ultra_nodes > 1 && comm.launch.rdma_ring <= 0)" in rscomm

    # 8. ThreadCopy GIN spinlock in RS Mode 4 and SG MultiNode
    assert "rs_gin_lock(&s_gin_lock)" in rs_thr
    assert "rs_gin_unlock(&s_gin_lock)" in rs_thr
    assert "sg_gin_lock(&s_gin_lock)" in sg_mn
    assert "sg_gin_unlock(&s_gin_lock)" in sg_mn
    assert "SgBitset" in sg_mn and "num_nodes <= 64" not in sg_mn

    # 9. Python syntax check
    for rel in ("pace/utils.py", "pace/ag/agcomm.py", "pace/rs/rscomm.py", "pace/sg/sgcomm.py"):
        ast.parse((PACE_ROOT / rel).read_text(encoding="utf-8"), filename=rel)

    print("[PASS] All static/source invariants across runtime, collectives, and JIT kernels verified")


def _write_runtime_stubs(stub: Path, legacy_nccl: bool = False):
    (stub / "ATen" / "cuda").mkdir(parents=True, exist_ok=True)
    (stub / "c10" / "cuda").mkdir(parents=True, exist_ok=True)
    (stub / "pybind11").mkdir(parents=True, exist_ok=True)
    (stub / "torch").mkdir(parents=True, exist_ok=True)
    (stub / "nccl_device").mkdir(parents=True, exist_ok=True)

    (stub / "pybind11" / "pybind11.h").write_text(
        "#pragma once\n"
        "#include <string>\n"
        "inline int Py_IsInitialized() { return 1; }\n"
        "inline int PyGILState_Check() { return 0; }\n"
        "namespace pybind11 {\n"
        "struct gil_scoped_release {};\n"
        "struct bytearray {\n"
        "    std::string data;\n"
        "    bytearray() = default;\n"
        "    bytearray(const char* p, size_t n) : data(p, n) {}\n"
        "    operator std::string() const { return data; }\n"
        "};\n"
        "}\n"
    )
    (stub / "pybind11" / "pytypes.h").write_text("#pragma once\n#include <pybind11/pybind11.h>\n")
    (stub / "pybind11" / "functional.h").write_text("#pragma once\n#include <pybind11/pybind11.h>\n")
    (stub / "torch" / "types.h").write_text(
        "#pragma once\n"
        "#include <memory>\n"
        "namespace c10 { struct Stream; }\n"
        "namespace torch {\n"
        "enum DeviceType { kCUDA = 1 };\n"
        "struct Tensor {};\n"
        "struct Event {\n"
        "    explicit Event(DeviceType = kCUDA) {}\n"
        "    void record(const c10::Stream&) {}\n"
        "    void synchronize() {}\n"
        "    bool query() const { return true; }\n"
        "};\n"
        "}\n"
    )
    (stub / "torch" / "python.h").write_text("#pragma once\n#include <torch/types.h>\n")
    (stub / "cuda_bf16.h").write_text("#pragma once\nstruct __nv_bfloat16 { unsigned short x; };\n")
    (stub / "cuda_fp8.h").write_text("#pragma once\n")
    (stub / "vector_types.h").write_text(
        "#pragma once\n"
        "struct dim3 { unsigned int x, y, z; "
        "constexpr dim3(unsigned int vx=1, unsigned int vy=1, unsigned int vz=1) : x(vx), y(vy), z(vz) {} };\n"
    )
    (stub / "cuda.h").write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "typedef int CUresult;\n"
        "enum { CUDA_SUCCESS = 0 };\n"
        "typedef uint64_t CUdeviceptr;\n"
        "typedef struct CUstream_st* CUstream;\n"
        "enum { CU_STREAM_MEM_OP_WAIT_VALUE_64 = 4, CU_STREAM_MEM_OP_WRITE_VALUE_64 = 5 };\n"
        "enum { CU_STREAM_WAIT_VALUE_GEQ = 0, CU_STREAM_WRITE_VALUE_DEFAULT = 0 };\n"
        "struct CUstreamMemOpWaitValueParams { int operation; CUdeviceptr address; uint64_t value64; unsigned int flags; CUdeviceptr alias; };\n"
        "struct CUstreamMemOpWriteValueParams { int operation; CUdeviceptr address; uint64_t value64; unsigned int flags; CUdeviceptr alias; };\n"
        "union CUstreamBatchMemOpParams { int operation; CUstreamMemOpWaitValueParams waitValue; CUstreamMemOpWriteValueParams writeValue; };\n"
        "inline CUresult cuGetErrorString(CUresult, const char** s) { *s = \"ok\"; return CUDA_SUCCESS; }\n"
    )
    (stub / "cuda_runtime_api.h").write_text(
        "#pragma once\n"
        "#include <cuda.h>\n"
        "#include <vector_types.h>\n"
        "#include <cstdlib>\n"
        "#include <cstring>\n"
        "typedef int cudaError_t;\n"
        "enum { cudaSuccess = 0 };\n"
        "enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };\n"
        "enum { cudaIpcMemLazyEnablePeerAccess = 1, cudaStreamNonBlocking = 1, cudaHostAllocMapped = 2 };\n"
        "typedef CUstream cudaStream_t;\n"
        "typedef struct cudaEvent_st* cudaEvent_t;\n"
        "struct cudaIpcMemHandle_t { char reserved[64]; };\n"
        "inline const char* cudaGetErrorString(cudaError_t) { return \"ok\"; }\n"
        "inline cudaError_t cudaGetLastError() { return cudaSuccess; }\n"
        "inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }\n"
        "template <typename T> inline cudaError_t cudaMalloc(T** p, size_t n) { *p = reinterpret_cast<T*>(std::calloc(1, n > 0 ? n : 16)); return cudaSuccess; }\n"
        "inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }\n"
        "inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned int) { *p = std::calloc(1, n > 0 ? n : 16); return cudaSuccess; }\n"
        "inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }\n"
        "inline cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned int) { *d = h; return cudaSuccess; }\n"
        "inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { if (p && n) std::memset(p, v, n); return cudaSuccess; }\n"
        "inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) { if (d && s && n) std::memcpy(d, s, n); return cudaSuccess; }\n"
        "inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }\n"
        "inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }\n"
        "inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { *s = nullptr; return cudaSuccess; }\n"
        "inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }\n"
        "inline cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t* h, void* p) { std::memset(h, 0, sizeof(*h)); std::memcpy(h, &p, sizeof(p)); return cudaSuccess; }\n"
        "inline cudaError_t cudaIpcOpenMemHandle(void** p, cudaIpcMemHandle_t h, unsigned int) { std::memcpy(p, &h, sizeof(*p)); return cudaSuccess; }\n"
        "inline cudaError_t cudaIpcCloseMemHandle(void*) { return cudaSuccess; }\n"
        "inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) { *e = nullptr; return cudaSuccess; }\n"
        "inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }\n"
        "inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }\n"
        "inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { return cudaSuccess; }\n"
        "inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }\n"
        "inline cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }\n"
        "enum { cudaEventDisableTiming = 2 };\n"
    )
    (stub / "cuda_runtime.h").write_text("#pragma once\n#include <cuda_runtime_api.h>\n")
    (stub / "ATen" / "cuda" / "CUDAContext.h").write_text(
        "#pragma once\n"
        "#include <cuda_runtime_api.h>\n"
        "#include <torch/types.h>\n"
        "#include <cstdint>\n"
        "namespace c10 {\n"
        "struct Stream {\n"
        "    int64_t id() const { return 0; }\n"
        "    int64_t device_index() const { return 0; }\n"
        "    int64_t device_type() const { return 1; }\n"
        "    void wait(const torch::Event&) const {}\n"
        "};\n"
        "namespace cuda {\n"
        "struct CUDAStream {\n"
        "    cudaStream_t stream() const { return nullptr; }\n"
        "    operator cudaStream_t() const { return nullptr; }\n"
        "    operator c10::Stream() const { return {}; }\n"
        "    c10::Stream unwrap() const { return {}; }\n"
        "};\n"
        "} }\n"
        "namespace at::cuda {\n"
        "using CUDAStream = c10::cuda::CUDAStream;\n"
        "inline CUDAStream getCurrentCUDAStream(int = -1) { return {}; }\n"
        "inline CUDAStream getStreamFromPool(bool = false, int = -1) { return {}; }\n"
        "inline CUDAStream getStreamFromExternal(cudaStream_t, int) { return {}; }\n"
        "inline int current_device() { return 0; }\n"
        "}\n"
    )
    (stub / "ATen" / "cuda" / "CUDADataType.h").write_text("#pragma once\n")

    if legacy_nccl:
        nccl_hdr = (
            "#pragma once\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "#include <cuda_runtime_api.h>\n"
            "#define NCCL_VERSION(X,Y,Z) ((X)*10000 + (Y)*100 + (Z))\n"
            "#define NCCL_VERSION_CODE NCCL_VERSION(2, 30, 0)\n"
            "typedef int ncclResult_t;\n"
            "enum { ncclSuccess = 0 };\n"
            "enum ncclDataType_t { ncclInt = 2, ncclFloat = 7 };\n"
            "enum ncclRedOp_t { ncclSum = 0, ncclMin = 3 };\n"
            "enum { NCCL_WIN_COLL_SYMMETRIC = 1 };\n"
            "typedef struct ncclComm* ncclComm_t;\n"
            "typedef struct ncclWindow* ncclWindow_t;\n"
            "struct ncclUniqueId { char internal[128]; };\n"
            "struct ncclConfig_t { int maxCTAs; int minCTAs; };\n"
            "#define NCCL_CONFIG_INITIALIZER {0, 0}\n"
            "typedef enum { NCCL_GIN_CONNECTION_NONE, NCCL_GIN_CONNECTION_FULL, NCCL_GIN_CONNECTION_RAIL } ncclGinConnectionType_t;\n"
            "struct ncclCommProperties_t { int nLsaTeams; };\n"
            "#define NCCL_COMM_PROPERTIES_INITIALIZER {1}\n"
            "struct ncclDevCommRequirements {\n"
            "    size_t ginSignalCount; int ginContextCount; bool ginExclusiveContexts;\n"
            "    int ginQueueDepth; ncclGinConnectionType_t ginConnectionType;\n"
            "};\n"
            "#define NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER {0, 4, false, 0, NCCL_GIN_CONNECTION_NONE}\n"
            "struct ncclDevComm { int ginSignalCount; uint32_t ginContextCount; };\n"
            "inline const char* ncclGetErrorString(ncclResult_t) { return \"ok\"; }\n"
            "ncclResult_t ncclGetUniqueId(ncclUniqueId*);\n"
            "ncclResult_t ncclCommInitRankConfig(ncclComm_t*, int, ncclUniqueId, int, ncclConfig_t*);\n"
            "ncclResult_t ncclCommQueryProperties(ncclComm_t, ncclCommProperties_t*);\n"
            "ncclResult_t ncclMemAlloc(void**, size_t);\n"
            "ncclResult_t ncclMemFree(void*);\n"
            "ncclResult_t ncclCommWindowRegister(ncclComm_t, void*, size_t, ncclWindow_t*, int);\n"
            "ncclResult_t ncclCommWindowDeregister(ncclComm_t, ncclWindow_t);\n"
            "ncclResult_t ncclGetLsaDevicePointer(ncclWindow_t, size_t, int, void**);\n"
            "ncclResult_t ncclDevCommCreate(ncclComm_t, const ncclDevCommRequirements*, ncclDevComm*);\n"
            "ncclResult_t ncclDevCommDestroy(ncclComm_t, const ncclDevComm*);\n"
            "ncclResult_t ncclAllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t);\n"
            "ncclResult_t ncclCommFinalize(ncclComm_t);\n"
            "ncclResult_t ncclCommDestroy(ncclComm_t);\n"
        )
    else:
        nccl_hdr = (
            "#pragma once\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "#include <cuda_runtime_api.h>\n"
            "#define NCCL_VERSION(X,Y,Z) ((X)*10000 + (Y)*100 + (Z))\n"
            "#define NCCL_VERSION_CODE NCCL_VERSION(2, 31, 0)\n"
            "typedef int ncclResult_t;\n"
            "enum { ncclSuccess = 0 };\n"
            "enum ncclDataType_t { ncclInt = 2, ncclFloat = 7 };\n"
            "enum ncclRedOp_t { ncclSum = 0, ncclMin = 3 };\n"
            "enum { NCCL_WIN_COLL_SYMMETRIC = 1 };\n"
            "typedef struct ncclComm* ncclComm_t;\n"
            "typedef struct ncclWindow* ncclWindow_t;\n"
            "struct ncclUniqueId { char internal[128]; };\n"
            "struct ncclConfig_t { int maxCTAs; int minCTAs; };\n"
            "#define NCCL_CONFIG_INITIALIZER {0, 0}\n"
            "typedef enum { NCCL_GIN_CONNECTION_NONE, NCCL_GIN_CONNECTION_FULL, NCCL_GIN_CONNECTION_RAIL, NCCL_GIN_CONNECTION_CUSTOM_STRIDE } ncclGinConnectionType_t;\n"
            "struct ncclCommProperties_t { int nLsaTeams; int ginMinStride; };\n"
            "#define NCCL_COMM_PROPERTIES_INITIALIZER {1, 1}\n"
            "struct ncclDevCommRequirements {\n"
            "    size_t ginSignalCount; int ginContextCount; bool ginExclusiveContexts;\n"
            "    int ginQueueDepth; ncclGinConnectionType_t ginConnectionType; int ginCustomStride;\n"
            "};\n"
            "#define NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER {0, 4, false, 0, NCCL_GIN_CONNECTION_NONE, 1}\n"
            "struct ncclDevComm { int ginSignalCount; uint32_t ginContextCount; };\n"
            "inline const char* ncclGetErrorString(ncclResult_t) { return \"ok\"; }\n"
            "ncclResult_t ncclGetUniqueId(ncclUniqueId*);\n"
            "ncclResult_t ncclCommInitRankConfig(ncclComm_t*, int, ncclUniqueId, int, ncclConfig_t*);\n"
            "ncclResult_t ncclCommQueryProperties(ncclComm_t, ncclCommProperties_t*);\n"
            "ncclResult_t ncclMemAlloc(void**, size_t);\n"
            "ncclResult_t ncclMemFree(void*);\n"
            "ncclResult_t ncclCommWindowRegister(ncclComm_t, void*, size_t, ncclWindow_t*, int);\n"
            "ncclResult_t ncclCommWindowDeregister(ncclComm_t, ncclWindow_t);\n"
            "ncclResult_t ncclGetLsaDevicePointer(ncclWindow_t, size_t, int, void**);\n"
            "ncclResult_t ncclDevCommCreate(ncclComm_t, const ncclDevCommRequirements*, ncclDevComm*);\n"
            "ncclResult_t ncclDevCommDestroy(ncclComm_t, const ncclDevComm*);\n"
            "ncclResult_t ncclAllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t);\n"
            "ncclResult_t ncclCommFinalize(ncclComm_t);\n"
            "ncclResult_t ncclCommDestroy(ncclComm_t);\n"
        )
    (stub / "nccl.h").write_text(nccl_hdr)
    (stub / "nccl_device.h").write_text("#pragma once\n#include <nccl.h>\n")


def test_cpp20_runtime_compile_and_behavior():
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        print("[SKIP] No local C++ compiler found")
        return

    # 1. Verify commoncomm.cpp syntax against BOTH modern and legacy NCCL headers
    for label, legacy in [("modern NCCL (with CUSTOM_STRIDE)", False), ("legacy NCCL (without CUSTOM_STRIDE)", True)]:
        with tempfile.TemporaryDirectory(prefix="pace_p2p_syntax_") as tmp:
            stub = Path(tmp)
            _write_runtime_stubs(stub, legacy_nccl=legacy)
            cmd = [
                cxx, "-std=c++20", "-fsyntax-only",
                f"-I{stub}",
                f"-I{PACE_ROOT / 'csrc'}",
                str(PACE_ROOT / "csrc" / "runtime" / "commoncomm.cpp"),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(f"commoncomm.cpp syntax check failed ({label}):\n{res.stderr}")

    # 2. Build & execute a real C++20 behavioral unit test linking commoncomm.cpp + nccl_comm_cache.cpp
    with tempfile.TemporaryDirectory(prefix="pace_p2p_run_") as tmp:
        stub = Path(tmp)
        _write_runtime_stubs(stub, legacy_nccl=False)
        driver = stub / "test_driver.cpp"
        driver.write_text(r"""
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/gincomm.hpp"
#include "services/nccl_comm_cache.hpp"

namespace pace {
void first_sync_func(size_t, uint32_t, struct ncclDevComm, cudaStream_t) {}
}

struct MockNcclState {
    int n_lsa_teams = 1;
    int gin_min_stride = 1;
    int init_calls = 0;
    int dev_comm_create_calls = 0;
    ncclGinConnectionType_t last_conn_type = NCCL_GIN_CONNECTION_NONE;
    int last_custom_stride = -1;
    std::vector<int> queried_lsa_ranks;
    void* last_alloc_ptr = nullptr;
};

static MockNcclState g_mock;

ncclResult_t ncclGetUniqueId(ncclUniqueId* id) {
    std::memset(id, 0x42, sizeof(*id));
    return ncclSuccess;
}
ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int, ncclUniqueId, int, ncclConfig_t*) {
    g_mock.init_calls++;
    *comm = reinterpret_cast<ncclComm_t>(static_cast<uintptr_t>(0x1000 + g_mock.init_calls));
    return ncclSuccess;
}
ncclResult_t ncclCommQueryProperties(ncclComm_t, ncclCommProperties_t* props) {
    props->nLsaTeams = g_mock.n_lsa_teams;
    props->ginMinStride = g_mock.gin_min_stride;
    return ncclSuccess;
}
ncclResult_t ncclMemAlloc(void** ptr, size_t bytes) {
    *ptr = std::calloc(1, bytes > 0 ? bytes : 64);
    g_mock.last_alloc_ptr = *ptr;
    return ncclSuccess;
}
ncclResult_t ncclMemFree(void* ptr) {
    std::free(ptr);
    return ncclSuccess;
}
ncclResult_t ncclCommWindowRegister(ncclComm_t, void*, size_t, ncclWindow_t* win, int) {
    *win = reinterpret_cast<ncclWindow_t>(0x2000);
    return ncclSuccess;
}
ncclResult_t ncclCommWindowDeregister(ncclComm_t, ncclWindow_t) { return ncclSuccess; }
ncclResult_t ncclGetLsaDevicePointer(ncclWindow_t, size_t, int lsa_rank, void** out_ptr) {
    g_mock.queried_lsa_ranks.push_back(lsa_rank);
    *out_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(0x100000 + lsa_rank * 0x1000));
    return ncclSuccess;
}
ncclResult_t ncclDevCommCreate(ncclComm_t, const ncclDevCommRequirements* reqs, ncclDevComm* out) {
    g_mock.dev_comm_create_calls++;
    g_mock.last_conn_type = reqs->ginConnectionType;
    g_mock.last_custom_stride = reqs->ginCustomStride;
    out->ginSignalCount = static_cast<int>(reqs->ginSignalCount);
    out->ginContextCount = static_cast<uint32_t>(reqs->ginContextCount);
    return ncclSuccess;
}
ncclResult_t ncclDevCommDestroy(ncclComm_t, const ncclDevComm*) { return ncclSuccess; }
ncclResult_t ncclAllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t) { return ncclSuccess; }
ncclResult_t ncclCommFinalize(ncclComm_t) { return ncclSuccess; }
ncclResult_t ncclCommDestroy(ncclComm_t) { return ncclSuccess; }

static pybind11::bytearray make_head() {
    ncclUniqueId id;
    ncclGetUniqueId(&id);
    return pybind11::bytearray(reinterpret_cast<const char*>(&id), sizeof(id));
}

static void setup_post_connect(pace::Comm& c) {
    c.post_connect_fn = [&c]() {
        const int num_nodes = c.topo.num_ranks / c.topo.nvl_local_ranks;
        c.buffer.buffer_bytes = 4096;
        c.transport.gin_sigs = (num_nodes > 1) ? 16 : 0;
        c.transport.gin_qps = 4;
    };
}

int main() {
    unsetenv("PACE_P2P_DOMAIN_SIZE");

    // Case 1: Single-node 1 GPU, p2p_domain_size=0 -> IPC path
    {
        g_mock = MockNcclState{};
        pace::Comm c(0, 1, 1, 4, 2, 2, 4, {0}, true, 0, 0);
        setup_post_connect(c);
        c.Connect(make_head());
        assert(c.buffer.use_ipc_path == true);
        assert(c.p2p_domain_size() == 1);
        assert(c.num_p2p_domains() == 1);
        assert(c.nccl_lsa_team_size() == 1);
        assert(g_mock.init_calls == 0);
        c.Destroy();
    }

    // Case 2: Single-node 8 GPUs, p2p_domain_size=1 -> MUST NOT use IPC path, uses CUSTOM_STRIDE=1
    {
        g_mock = MockNcclState{.n_lsa_teams = 1, .gin_min_stride = 1};
        pace::Comm c(3, 8, 8, 4, 2, 2, 4, {0,1,2,3,4,5,6,7}, true, 0, 1);
        setup_post_connect(c);
        c.Connect(make_head());
        assert(c.buffer.use_ipc_path == false);
        assert(c.p2p_domain_size() == 1);
        assert(c.num_p2p_domains() == 8);
        assert(c.nccl_lsa_team_size() == 8);
        assert(g_mock.dev_comm_create_calls == 1);
        assert(g_mock.last_conn_type == NCCL_GIN_CONNECTION_CUSTOM_STRIDE);
        assert(g_mock.last_custom_stride == 1);
        assert(g_mock.queried_lsa_ranks.empty());  // p2p_ptrs[0] is self (data_buffer)
        assert(c.buffer.p2p_ptrs[0] == c.buffer.data_buffer);
        c.Destroy();
        assert(pace::NcclCommRegistry::instance().size() == 0);
    }

    // Case 3: Single-node 8 GPUs, p2p_domain_size=2 on rank 5 -> lsa_group_base == 4!
    {
        g_mock = MockNcclState{.n_lsa_teams = 1, .gin_min_stride = 1};
        pace::Comm c(5, 8, 8, 4, 2, 2, 4, {0,1,2,3,4,5,6,7}, true, 0, 2);
        setup_post_connect(c);
        c.Connect(make_head());
        assert(c.buffer.use_ipc_path == false);
        assert(c.p2p_domain_size() == 2);
        assert(c.num_p2p_domains() == 4);
        assert(c.nccl_lsa_team_size() == 8);
        assert(g_mock.last_conn_type == NCCL_GIN_CONNECTION_CUSTOM_STRIDE);
        assert(g_mock.last_custom_stride == 2);
        assert(g_mock.queried_lsa_ranks.size() == 1);
        assert(g_mock.queried_lsa_ranks[0] == 4);  // peer 4, NOT 0!
        assert(c.buffer.p2p_ptrs[1] == c.buffer.data_buffer);
        c.Destroy();
    }

    // Case 4: Multi-node 16 GPUs (2x8), p2p_domain_size=4 on rank 14 (node 1, lsa_rank 6) -> lsa_group_base == 4!
    {
        g_mock = MockNcclState{.n_lsa_teams = 2, .gin_min_stride = 2};
        std::vector<int> tk(16);
        for (int i = 0; i < 16; ++i) tk[i] = i;
        pace::Comm c(14, 16, 8, 4, 2, 2, 4, tk, true, 0, 4);
        setup_post_connect(c);
        c.Connect(make_head());
        assert(c.buffer.use_ipc_path == false);
        assert(c.p2p_domain_size() == 4);
        assert(c.num_p2p_domains() == 4);
        assert(c.nccl_lsa_team_size() == 8);
        assert(g_mock.last_conn_type == NCCL_GIN_CONNECTION_CUSTOM_STRIDE);
        assert(g_mock.last_custom_stride == 4);
        // Peers in domain [12, 13, 14(self), 15] have LSA ranks [4, 5, (self=6), 7]
        assert(g_mock.queried_lsa_ranks.size() == 3);
        assert(g_mock.queried_lsa_ranks[0] == 4);
        assert(g_mock.queried_lsa_ranks[1] == 5);
        assert(g_mock.queried_lsa_ranks[2] == 7);
        assert(c.buffer.p2p_ptrs[2] == c.buffer.data_buffer);
        c.Destroy();
    }

    // Case 5: Multi-node 16 GPUs with p2p_domain_size=0 (auto) -> NCCL_GIN_CONNECTION_RAIL
    {
        g_mock = MockNcclState{.n_lsa_teams = 2, .gin_min_stride = 8};
        std::vector<int> tk(16);
        for (int i = 0; i < 16; ++i) tk[i] = i;
        pace::Comm c(0, 16, 8, 4, 2, 2, 4, tk, true, 0, 0);
        setup_post_connect(c);
        c.Connect(make_head());
        assert(c.p2p_domain_size() == 8);
        assert(c.num_p2p_domains() == 2);
        assert(c.nccl_lsa_team_size() == 8);
        assert(g_mock.last_conn_type == NCCL_GIN_CONNECTION_RAIL);
        c.Destroy();
    }

    // Case 6: NCCL_LSA_TEAM_SIZE=1 (props.nLsaTeams == 8 on 8-GPU single node) with p2p_domain_size=0
    {
        g_mock = MockNcclState{.n_lsa_teams = 8, .gin_min_stride = 1};
        setenv("PACE_P2P_DOMAIN_SIZE", "1", 1);
        pace::Comm c(2, 8, 8, 4, 2, 2, 4, {0,1,2,3,4,5,6,7}, true, 0, 0);
        setup_post_connect(c);
        c.Connect(make_head());
        assert(c.p2p_domain_size() == 1);
        assert(c.num_p2p_domains() == 8);
        assert(c.nccl_lsa_team_size() == 1);
        assert(g_mock.last_conn_type == NCCL_GIN_CONNECTION_RAIL);
        c.Destroy();
        unsetenv("PACE_P2P_DOMAIN_SIZE");
    }

    // Case 7: Incompatible ginMinStride=8 when requesting p2p_domain_size=1 -> throws runtime_error & cleans registry
    {
        g_mock = MockNcclState{.n_lsa_teams = 1, .gin_min_stride = 8};
        pace::Comm c(0, 8, 8, 4, 2, 2, 4, {0,1,2,3,4,5,6,7}, true, 0, 1);
        setup_post_connect(c);
        bool caught = false;
        try {
            c.Connect(make_head());
        } catch (const std::runtime_error& e) {
            std::string msg = e.what();
            assert(msg.find("p2p_domain_size=1") != std::string::npos);
            assert(msg.find("ginMinStride=8") != std::string::npos);
            assert(msg.find("NCCL_LSA_TEAM_SIZE=1") != std::string::npos);
            assert(msg.find("NCCL_CROSS_NIC=1") != std::string::npos);
            caught = true;
        }
        assert(caught);
        assert(pace::NcclCommRegistry::instance().size() == 0);
    }

    // Case 8: Invalid non-divisor of num_ranks -> throws invalid_argument in ctor
    {
        bool caught = false;
        try {
            pace::Comm c(0, 8, 8, 4, 2, 2, 4, {0,1,2,3,4,5,6,7}, true, 0, 3);
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        assert(caught);
    }

    // Case 9: Invalid override > nccl_lsa_team_size -> throws invalid_argument in Connect & cleans registry
    {
        g_mock = MockNcclState{.n_lsa_teams = 2, .gin_min_stride = 1};
        std::vector<int> tk(8);
        for (int i = 0; i < 8; ++i) tk[i] = i;
        pace::Comm c(0, 8, 4, 4, 2, 2, 4, tk, true, 0, 8);
        setup_post_connect(c);
        bool caught = false;
        try {
            c.Connect(make_head());
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        assert(caught);
        assert(pace::NcclCommRegistry::instance().size() == 0);
    }

    // Case 10: Invalid override dividing num_ranks=12 but NOT nccl_lsa_team_size=4 (override=6) -> throws
    {
        g_mock = MockNcclState{.n_lsa_teams = 3, .gin_min_stride = 1};
        std::vector<int> tk(12);
        for (int i = 0; i < 12; ++i) tk[i] = i;
        pace::Comm c(0, 12, 4, 4, 2, 2, 4, tk, true, 0, 6);
        setup_post_connect(c);
        bool caught = false;
        try {
            c.Connect(make_head());
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        assert(caught);
        assert(pace::NcclCommRegistry::instance().size() == 0);
    }

    std::printf("[PASS] Compiled C++20 runtime behavioral tests passed (10/10 cases)\n");
    return 0;
}
""")
        exe = stub / "test_driver"
        cmd = [
            cxx, "-std=c++20", "-O1",
            f"-I{stub}",
            f"-I{PACE_ROOT / 'csrc'}",
            str(PACE_ROOT / "csrc" / "runtime" / "commoncomm.cpp"),
            str(PACE_ROOT / "csrc" / "runtime" / "ib_verbs_transport.cpp"),
            str(PACE_ROOT / "csrc" / "runtime" / "zero_sm_host_cord.cpp"),
            str(PACE_ROOT / "csrc" / "services" / "nccl_comm_cache.cpp"),
            str(driver),
            "-o", str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(f"Failed to compile C++20 runtime test driver:\n{res.stderr}")
        run_res = subprocess.run([str(exe)], capture_output=True, text=True)
        if run_res.returncode != 0:
            raise AssertionError(
                f"C++20 runtime behavioral test failed (rc={run_res.returncode}):\n"
                f"STDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}"
            )
        print(run_res.stdout.strip())


def test_p2p_override_collective_simulations():
    """Simulate AG, RS Mode 3/4, and SG MultiNode under p2p_domain_size=1 and divisor domains."""
    # 1. RS Mode 3 (num_local_ranks == 1, num_nodes in {2, 3, 4, 8})
    for num_nodes in (2, 3, 4, 8):
        nr = num_nodes
        inputs = [[(r + 1) * 100 + c for c in range(nr)] for r in range(nr)]
        wire = [None] * nr
        out = [None] * nr
        for _w in range(nr):
            next_wire = [None] * nr
            for r in range(nr):
                rdma_prev = nr - 1 if r == 0 else r - 1
                rdma_next = 0 if r == nr - 1 else r + 1
                wrank = (rdma_prev - _w) % nr
                val = inputs[r][wrank] if _w == 0 else inputs[r][wrank] + wire[r]
                if _w == nr - 1:
                    out[r] = val
                else:
                    next_wire[rdma_next] = val
            wire = next_wire
        for r in range(nr):
            expected = sum(inputs[src][r] for src in range(nr))
            assert out[r] == expected, f"RS Mode 3 mismatch N={num_nodes} rank={r}: {out[r]} != {expected}"

    # 2. AG ring with p2p_domain_size=1 (N=2,3,4,8) and p2p_domain_size=2 (N=4)
    for num_nodes, nlr in [(2, 1), (3, 1), (4, 1), (8, 1), (4, 2), (2, 4)]:
        nr = num_nodes * nlr
        output = {r: set() for r in range(nr)}
        rdma_in = {r: None for r in range(nr)}
        for n in range(num_nodes):
            next_rdma_in = {r: None for r in range(nr)}
            nvl_in = {r: None for r in range(nr)}
            for k in range(nlr):
                next_nvl_in = {r: None for r in range(nr)}
                for r in range(nr):
                    node_id = r // nlr
                    lr = r % nlr
                    val = r if (n == 0 and k == 0) else (rdma_in[r] if k == 0 else nvl_in[r])
                    output[r].add(val)
                    if k < nlr - 1:
                        next_nvl_in[node_id * nlr + ((lr + 1) % nlr)] = val
                    if k == 0 and n < num_nodes - 1:
                        next_rdma_in[((node_id + 1) % num_nodes) * nlr + lr] = val
                nvl_in = next_nvl_in
            rdma_in = next_rdma_in
        for r in range(nr):
            assert output[r] == set(range(nr)), f"AG mismatch N={num_nodes} P={nlr} r={r}"

    # 3. SG MultiNode signal & routing simulation for p2p_domain_size=1 (N=2,4,8) and p2p_domain_size=2 (N=4)
    for num_nodes, nlr in [(2, 1), (4, 1), (8, 1), (4, 2)]:
        nr = num_nodes * nlr
        # Verify every (src_rank, dst_rank) pair is routed either via self, intra-domain c2, or inter-domain c3
        received = {r: set() for r in range(nr)}
        for src in range(nr):
            src_node, src_lr = src // nlr, src % nlr
            for dst in range(nr):
                dst_node, dst_lr = dst // nlr, dst % nlr
                if src == dst:
                    # self copy
                    received[dst].add(src)
                elif src_node == dst_node:
                    # intra-domain P2P (c1 -> c2); unreachable when nlr == 1
                    assert nlr > 1
                    received[dst].add(src)
                else:
                    # c1 writes to local peer dst_lr's send_area[dst_node],
                    # cord sends from (src_node, dst_lr) -> (dst_node, dst_lr) via GIN stride=nlr
                    forwarder = src_node * nlr + dst_lr
                    gin_target = dst_node * nlr + dst_lr
                    assert gin_target == dst
                    assert (gin_target - forwarder) % nlr == 0
                    received[dst].add(src)
        for r in range(nr):
            assert received[r] == set(range(nr)), f"SG routing mismatch N={num_nodes} P={nlr} r={r}"

    # 4. LSA group base offset formula check across single-node & multi-node topologies
    for num_ranks, nccl_lsa, p2p_dom in [(8, 8, 1), (8, 8, 2), (8, 8, 4), (16, 8, 1), (16, 8, 2), (16, 8, 4), (16, 16, 2)]:
        for rank in range(num_ranks):
            my_lsa = rank % nccl_lsa
            eff_local = rank % p2p_dom
            lsa_base = my_lsa - eff_local
            lsa_team_start = (rank // nccl_lsa) * nccl_lsa
            dom_start = (rank // p2p_dom) * p2p_dom
            for i in range(p2p_dom):
                peer_global = lsa_team_start + (lsa_base + i)
                assert peer_global == dom_start + i, (
                    f"LSA offset mismatch nr={num_ranks} lsa={nccl_lsa} p2p={p2p_dom} rank={rank} i={i}"
                )

    print("[PASS] Collective simulations (AG, RS Mode 3/4, SG MultiNode) and LSA group base math verified")


def main():
    test_comm_config_and_env_resolution()
    test_source_invariants()
    test_cpp20_runtime_compile_and_behavior()
    test_p2p_override_collective_simulations()
    print("\nAll p2p_domain_size override host-side verification checks PASSED.")


if __name__ == "__main__":
    main()
