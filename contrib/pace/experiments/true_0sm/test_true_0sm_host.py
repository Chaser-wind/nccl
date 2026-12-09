#!/usr/bin/env python3
"""Host-side (pure-CPU) verification suite for PACE Task 1: True 0SM Multi-Node AG & SG."""

import ast
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

PACE_ROOT = Path(__file__).resolve().parents[2]
VENDORED_DJ_ROOT = PACE_ROOT / "csrc" / "third_party" / "deep_jit"
TRUE_0SM_DIR = Path(__file__).resolve().parent


def test_python_configs_and_env_override():
    py_files = [
        PACE_ROOT / "setup.py",
        PACE_ROOT / "pace" / "utils.py",
        PACE_ROOT / "pace" / "ag" / "agcomm.py",
        PACE_ROOT / "pace" / "sg" / "sgcomm.py",
    ]
    for path in py_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    saved_mods = {
        k: sys.modules.get(k)
        for k in ("torch", "torch.distributed", "pace_cpp", "pace", "pace.utils", "pace.ag", "pace.sg")
    }
    saved_env = os.environ.get("PACE_ZERO_SM_RDMA_BACKEND")
    try:
        os.environ.pop("PACE_ZERO_SM_RDMA_BACKEND", None)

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

        pace_pkg = types.ModuleType("pace")
        pace_pkg.__path__ = [str(PACE_ROOT / "pace")]
        sys.modules["pace"] = pace_pkg

        utils_spec = importlib.util.spec_from_file_location("pace.utils", PACE_ROOT / "pace" / "utils.py")
        utils_mod = importlib.util.module_from_spec(utils_spec)
        sys.modules["pace.utils"] = utils_mod
        utils_spec.loader.exec_module(utils_mod)

        # Default rdma_backend == "auto" -> code 0
        agz = utils_mod.AGZeroSMConfig()
        sgz = utils_mod.SGZeroSMConfig()
        assert agz.rdma_backend == "auto" and agz.rdma_backend_code() == 0
        assert sgz.rdma_backend == "auto" and sgz.rdma_backend_code() == 0

        # Valid explicit values
        for name, code in (("auto", 0), ("ib_verbs", 1), ("gin_cord", 2)):
            assert utils_mod.AGZeroSMConfig(rdma_backend=name).rdma_backend_code() == code
            assert utils_mod.SGZeroSMConfig(rdma_backend=name).rdma_backend_code() == code

        # Invalid value on init raises ValueError
        for cls in (utils_mod.AGZeroSMConfig, utils_mod.SGZeroSMConfig):
            try:
                cls(rdma_backend="invalid_backend")
                raise AssertionError(f"Expected ValueError for {cls.__name__}(rdma_backend='invalid_backend')")
            except ValueError:
                pass

        # Post-init mutation validation
        mut = utils_mod.AGZeroSMConfig()
        mut.rdma_backend = "bad"
        try:
            mut.rdma_backend_code()
            raise AssertionError("Expected ValueError for mutated invalid rdma_backend")
        except ValueError:
            pass

        # Env var PACE_ZERO_SM_RDMA_BACKEND override
        os.environ["PACE_ZERO_SM_RDMA_BACKEND"] = "ib_verbs"
        assert utils_mod.AGZeroSMConfig(rdma_backend="auto").rdma_backend_code() == 1
        assert utils_mod.AGZeroSMConfig(rdma_backend="gin_cord").rdma_backend_code() == 1
        assert utils_mod.SGZeroSMConfig(rdma_backend="auto").rdma_backend_code() == 1

        os.environ["PACE_ZERO_SM_RDMA_BACKEND"] = "gin_cord"
        assert utils_mod.AGZeroSMConfig(rdma_backend="ib_verbs").rdma_backend_code() == 2
        assert utils_mod.SGZeroSMConfig(rdma_backend="ib_verbs").rdma_backend_code() == 2

        os.environ["PACE_ZERO_SM_RDMA_BACKEND"] = "bogus"
        try:
            utils_mod.AGZeroSMConfig().rdma_backend_code()
            raise AssertionError("Expected ValueError for invalid PACE_ZERO_SM_RDMA_BACKEND")
        except ValueError:
            pass
        os.environ.pop("PACE_ZERO_SM_RDMA_BACKEND", None)

        # Verify AGComm / SGComm expose zero_sm_rdma_backend property
        ag_pkg = types.ModuleType("pace.ag")
        ag_pkg.__path__ = [str(PACE_ROOT / "pace" / "ag")]
        sys.modules["pace.ag"] = ag_pkg
        ag_spec = importlib.util.spec_from_file_location("pace.ag.agcomm", PACE_ROOT / "pace" / "ag" / "agcomm.py")
        ag_mod = importlib.util.module_from_spec(ag_spec)
        ag_spec.loader.exec_module(ag_mod)

        sg_pkg = types.ModuleType("pace.sg")
        sg_pkg.__path__ = [str(PACE_ROOT / "pace" / "sg")]
        sys.modules["pace.sg"] = sg_pkg
        sg_spec = importlib.util.spec_from_file_location("pace.sg.sgcomm", PACE_ROOT / "pace" / "sg" / "sgcomm.py")
        sg_mod = importlib.util.module_from_spec(sg_spec)
        sg_spec.loader.exec_module(sg_mod)

        assert isinstance(ag_mod.AGComm.zero_sm_rdma_backend, property)
        assert isinstance(sg_mod.SGComm.zero_sm_rdma_backend, property)
    finally:
        if saved_env is None:
            os.environ.pop("PACE_ZERO_SM_RDMA_BACKEND", None)
        else:
            os.environ["PACE_ZERO_SM_RDMA_BACKEND"] = saved_env
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    print("[PASS] AGZeroSMConfig / SGZeroSMConfig rdma_backend, PACE_ZERO_SM_RDMA_BACKEND override, and Python properties verified")


def test_setup_py_and_no_hard_ibverbs_link():
    setup_src = (PACE_ROOT / "setup.py").read_text(encoding="utf-8")
    assert "'csrc/runtime/ib_verbs_transport.cpp'" in setup_src
    assert "'csrc/runtime/zero_sm_host_cord.cpp'" in setup_src
    assert "-libverbs" not in setup_src, "setup.py must NOT hard-link -libverbs"
    assert "'ibverbs'" not in setup_src and '"ibverbs"' not in setup_src, "setup.py must NOT hard-link ibverbs"

    ib_cpp = (PACE_ROOT / "csrc" / "runtime" / "ib_verbs_transport.cpp").read_text(encoding="utf-8")
    assert 'dlopen("libibverbs.so.1"' in ib_cpp
    assert 'dlopen("libibverbs.so"' in ib_cpp
    assert "__has_include(<infiniband/verbs.h>)" in ib_cpp
    assert "IBV_WR_ATOMIC_FETCH_AND_ADD" in ib_cpp
    assert "IBV_ACCESS_REMOTE_ATOMIC" in ib_cpp
    assert "mlx5dv_reg_dmabuf_mr" in ib_cpp
    assert "mlx5dv_get_data_direct_sysfs_path" in ib_cpp
    for forbidden in ("IBV_WR_RDMA_WRITE_WITH_IMM", "ibv_post_recv", "poll_recv_cq", "post_rdma_write_imm", "post_imm_only"):
        assert forbidden not in ib_cpp, f"Forbidden two-sided symbol {forbidden} found in ib_verbs_transport.cpp"

    cord_cpp = (PACE_ROOT / "csrc" / "runtime" / "zero_sm_host_cord.cpp").read_text(encoding="utf-8")
    for forbidden in ("IBV_WR_RDMA_WRITE_WITH_IMM", "ibv_post_recv", "poll_recv_cq", "post_rdma_write_imm", "post_imm_only"):
        assert forbidden not in cord_cpp, f"Forbidden two-sided symbol {forbidden} found in zero_sm_host_cord.cpp"
    assert "post_rdma_write_atomic_fa" in cord_cpp
    assert "post_atomic_fa" in cord_cpp
    assert "read_signal" in cord_cpp

    bindings_cpp = (PACE_ROOT / "csrc" / "bindings.cpp").read_text(encoding="utf-8")
    assert bindings_cpp.count('def_property_readonly("zero_sm_rdma_backend"') == 2
    assert bindings_cpp.count('pybind11::arg("zero_sm_rdma_backend") = 0') == 2

    print("[PASS] setup.py includes new .cpp files with zero -libverbs link dependency; pure one-sided RDMA_WRITE + ATOMIC_FA invariants & bindings verified")


def _write_full_stubs(stub: Path, with_ibverbs: bool):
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
        "  struct gil_scoped_release {};\n"
        "  struct bytearray { bytearray() = default; bytearray(const char*, size_t) {} operator std::string() const { return {}; } };\n"
        "}\n"
        "namespace py = pybind11;\n"
    )
    (stub / "pybind11" / "pytypes.h").write_text("#pragma once\n#include <pybind11/pybind11.h>\n")
    (stub / "pybind11" / "functional.h").write_text("#pragma once\n#include <pybind11/pybind11.h>\n")
    (stub / "torch" / "types.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#include <initializer_list>\n"
        "namespace torch {\n"
        "  enum DeviceType { kCUDA = 1 };\n"
        "  enum ScalarType { kBFloat16 = 1, kUInt8 = 2 };\n"
        "  struct TensorOptions { TensorOptions& dtype(ScalarType) { return *this; } TensorOptions& device(DeviceType) { return *this; } };\n"
        "  inline TensorOptions dtype(ScalarType) { return {}; }\n"
        "  struct Event { explicit Event(DeviceType) {} void record(auto&&) {} void synchronize() {} bool query() { return true; } };\n"
        "  struct Tensor { void* data_ptr() const { return nullptr; } int64_t numel() const { return 0; } int64_t element_size() const { return 2; } ScalarType scalar_type() const { return kBFloat16; } };\n"
        "  inline Tensor empty(std::initializer_list<int64_t>, TensorOptions) { return {}; }\n"
        "}\n"
    )
    (stub / "torch" / "python.h").write_text("#pragma once\n#include <torch/types.h>\n")
    (stub / "vector_types.h").write_text(
        "#pragma once\n"
        "struct alignas(8) int2 { int x, y; };\n"
        "struct alignas(16) int4 { int x, y, z, w; };\n"
        "struct alignas(8) float2 { float x, y; };\n"
        "struct alignas(16) float4 { float x, y, z, w; };\n"
        "struct dim3 { unsigned int x, y, z; constexpr dim3(unsigned int vx=1, unsigned int vy=1, unsigned int vz=1) : x(vx), y(vy), z(vz) {} };\n"
    )
    (stub / "cuda_bf16.h").write_text("#pragma once\nstruct __nv_bfloat16 { uint16_t raw; };\n")
    (stub / "cuda_fp8.h").write_text("#pragma once\n")
    (stub / "cuda.h").write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#define CUDA_VERSION 12080\n"
        "typedef int CUresult;\n"
        "enum { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1 };\n"
        "typedef uint64_t CUdeviceptr;\n"
        "typedef enum CUmemRangeHandleType_enum { CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD = 1 } CUmemRangeHandleType;\n"
        "typedef enum CUmemRangeFlags_enum { CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE = 1 } CUmemRangeFlags;\n"
        "#define CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD\n"
        "typedef struct CUctx_st* CUcontext;\n"
        "typedef struct CUstream_st* CUstream;\n"
        "typedef struct CUgraph_st* CUgraph;\n"
        "typedef struct CUgraphExec_st* CUgraphExec;\n"
        "typedef struct CUgraphNode_st* CUgraphNode;\n"
        "typedef struct CUlib_st* CUlibrary;\n"
        "typedef struct CUkern_st* CUkernel;\n"
        "typedef struct CUfunc_st* CUfunction;\n"
        "typedef int CUdevice;\n"
        "enum { CU_STREAM_MEM_OP_WAIT_VALUE_64 = 4, CU_STREAM_MEM_OP_WRITE_VALUE_64 = 5 };\n"
        "enum { CU_STREAM_WAIT_VALUE_GEQ = 0, CU_STREAM_WRITE_VALUE_DEFAULT = 0 };\n"
        "struct CUstreamMemOpWaitValueParams { int operation; CUdeviceptr address; uint64_t value64; unsigned int flags; };\n"
        "struct CUstreamMemOpWriteValueParams { int operation; CUdeviceptr address; uint64_t value64; unsigned int flags; };\n"
        "union CUstreamBatchMemOpParams { int operation; CUstreamMemOpWaitValueParams waitValue; CUstreamMemOpWriteValueParams writeValue; };\n"
        "CUresult cuGetErrorString(CUresult, const char**);\n"
        "CUresult cuMemGetAddressRange(CUdeviceptr*, size_t*, CUdeviceptr);\n"
        "CUresult cuStreamBatchMemOp(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int);\n"
        "CUresult cuStreamWaitValue64(CUstream, CUdeviceptr, uint64_t, unsigned int);\n"
        "CUresult cuStreamWriteValue64(CUstream, CUdeviceptr, uint64_t, unsigned int);\n"
    )
    (stub / "cuda_runtime_api.h").write_text(
        "#pragma once\n"
        "#include <cuda.h>\n"
        "#include <vector_types.h>\n"
        "#ifndef __host__\n#define __host__\n#endif\n"
        "#ifndef __device__\n#define __device__\n#endif\n"
        "typedef int cudaError_t;\n"
        "enum { cudaSuccess = 0, cudaStreamNonBlocking = 1, cudaHostAllocMapped = 2, cudaIpcMemLazyEnablePeerAccess = 1 };\n"
        "enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };\n"
        "typedef CUstream cudaStream_t;\n"
        "typedef struct CUevent_st* cudaEvent_t;\n"
        "struct cudaIpcMemHandle_t { char reserved[64]; };\n"
        "const char* cudaGetErrorString(cudaError_t);\n"
        "cudaError_t cudaGetLastError();\n"
        "cudaError_t cudaGetDevice(int*);\n"
        "cudaError_t cudaDeviceGetPCIBusId(char*, int, int);\n"
        "cudaError_t cudaMalloc(void**, size_t);\n"
        "template <typename T> inline cudaError_t cudaMalloc(T** p, size_t s) { return cudaMalloc(reinterpret_cast<void**>(p), s); }\n"
        "cudaError_t cudaFree(void*);\n"
        "cudaError_t cudaHostAlloc(void**, size_t, unsigned int);\n"
        "cudaError_t cudaHostGetDevicePointer(void**, void*, unsigned int);\n"
        "cudaError_t cudaFreeHost(void*);\n"
        "cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t);\n"
        "cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);\n"
        "cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);\n"
        "cudaError_t cudaStreamDestroy(cudaStream_t);\n"
        "cudaError_t cudaStreamSynchronize(cudaStream_t);\n"
        "cudaError_t cudaDeviceSynchronize();\n"
        "cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t*, void*);\n"
        "cudaError_t cudaIpcOpenMemHandle(void**, cudaIpcMemHandle_t, unsigned int);\n"
        "cudaError_t cudaIpcCloseMemHandle(void*);\n"
    )
    (stub / "cuda_runtime.h").write_text("#pragma once\n#include <cuda_runtime_api.h>\n")
    (stub / "nccl.h").write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cuda_runtime_api.h>\n"
        "#define NCCL_VERSION_CODE 23207\n"
        "typedef int ncclResult_t;\n"
        "enum { ncclSuccess = 0 };\n"
        "typedef struct ncclComm* ncclComm_t;\n"
        "typedef void* ncclWindow_t;\n"
        "struct ncclUniqueId { char internal[128]; };\n"
        "struct ncclConfig_t { int maxCTAs; int minCTAs; };\n"
        "#define NCCL_CONFIG_INITIALIZER {0, 0}\n"
        "struct ncclCommProperties_t { int nLsaTeams; };\n"
        "#define NCCL_COMM_PROPERTIES_INITIALIZER {1}\n"
        "enum { NCCL_WIN_COLL_SYMMETRIC = 1 };\n"
        "enum ncclDataType_t { ncclInt = 2, ncclUint8 = 1, ncclFloat = 7 };\n"
        "enum ncclRedOp_t { ncclSum = 0, ncclMax = 2, ncclMin = 3 };\n"
        "const char* ncclGetErrorString(ncclResult_t);\n"
        "ncclResult_t ncclGetUniqueId(ncclUniqueId*);\n"
        "ncclResult_t ncclCommInitRankConfig(ncclComm_t*, int, ncclUniqueId, int, ncclConfig_t*);\n"
        "ncclResult_t ncclCommQueryProperties(ncclComm_t, ncclCommProperties_t*);\n"
        "ncclResult_t ncclMemAlloc(void**, size_t);\n"
        "ncclResult_t ncclMemFree(void*);\n"
        "ncclResult_t ncclCommWindowRegister(ncclComm_t, void*, size_t, ncclWindow_t*, int);\n"
        "ncclResult_t ncclCommWindowDeregister(ncclComm_t, ncclWindow_t);\n"
        "ncclResult_t ncclGetLsaDevicePointer(ncclWindow_t, size_t, int, void**);\n"
        "ncclResult_t ncclAllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t);\n"
        "ncclResult_t ncclAllGather(const void*, void*, size_t, ncclDataType_t, ncclComm_t, cudaStream_t);\n"
    )
    (stub / "nccl_device.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#include <nccl.h>\n"
        "struct ncclDevComm { uint32_t ginSignalCount; uint32_t ginContextCount; };\n"
        "enum { NCCL_GIN_CONNECTION_RAIL = 1 };\n"
        "struct ncclDevCommRequirements { size_t ginSignalCount; int ginContextCount; bool ginExclusiveContexts; int ginQueueDepth; int ginConnectionType; };\n"
        "#define NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER {0, 0, false, 0, 0}\n"
        "ncclResult_t ncclDevCommCreate(ncclComm_t, const ncclDevCommRequirements*, ncclDevComm*);\n"
        "ncclResult_t ncclDevCommDestroy(ncclComm_t, const ncclDevComm*);\n"
    )
    (stub / "ATen" / "cuda" / "CUDAContext.h").write_text(
        "#pragma once\n"
        "#include <cuda_runtime_api.h>\n"
        "#include <torch/types.h>\n"
        "namespace c10 {\n"
        "  using DeviceIndex = signed char;\n"
        "  struct Stream {\n"
        "    int64_t id() const { return 0; }\n"
        "    int64_t device_index() const { return 0; }\n"
        "    int64_t device_type() const { return 1; }\n"
        "    void wait(const torch::Event&) const {}\n"
        "  };\n"
        "  namespace cuda {\n"
        "    struct CUDAStream { cudaStream_t stream() const { return nullptr; } operator cudaStream_t() const { return nullptr; } c10::Stream unwrap() const { return {}; } };\n"
        "  }\n"
        "}\n"
        "namespace at::cuda {\n"
        "  using CUDAStream = c10::cuda::CUDAStream;\n"
        "  inline CUDAStream getCurrentCUDAStream(c10::DeviceIndex = -1) { return {}; }\n"
        "  inline CUDAStream getStreamFromPool(bool = false, c10::DeviceIndex = -1) { return {}; }\n"
        "  inline CUDAStream getStreamFromExternal(cudaStream_t, int) { return {}; }\n"
        "  inline int current_device() { return 0; }\n"
        "}\n"
    )
    (stub / "ATen" / "cuda" / "CUDADataType.h").write_text("#pragma once\n")

    if with_ibverbs:
        (stub / "infiniband").mkdir(parents=True, exist_ok=True)
        # Mirror rdma-core <infiniband/verbs.h> including the ibv_query_port & ibv_reg_mr macros!
        (stub / "infiniband" / "verbs.h").write_text(
            "#pragma once\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "union ibv_gid { uint8_t raw[16]; };\n"
            "enum ibv_mtu { IBV_MTU_256 = 1, IBV_MTU_512 = 2, IBV_MTU_1024 = 3, IBV_MTU_2048 = 4, IBV_MTU_4096 = 5 };\n"
            "enum ibv_port_state { IBV_PORT_DOWN = 1, IBV_PORT_ACTIVE = 4 };\n"
            "enum { IBV_LINK_LAYER_INFINIBAND = 1, IBV_LINK_LAYER_ETHERNET = 2 };\n"
            "enum ibv_access_flags {\n"
            "  IBV_ACCESS_LOCAL_WRITE = 1, IBV_ACCESS_REMOTE_WRITE = 2,\n"
            "  IBV_ACCESS_REMOTE_READ = 4, IBV_ACCESS_REMOTE_ATOMIC = 8,\n"
            "};\n"
            "enum ibv_atomic_cap { IBV_ATOMIC_NONE = 0, IBV_ATOMIC_HCA = 1, IBV_ATOMIC_GLOB = 2 };\n"
            "enum ibv_qp_type { IBV_QPT_RC = 2 };\n"
            "enum ibv_qp_state { IBV_QPS_RESET = 0, IBV_QPS_INIT = 1, IBV_QPS_RTR = 2, IBV_QPS_RTS = 3 };\n"
            "enum ibv_qp_attr_mask {\n"
            "  IBV_QP_STATE = 1 << 0, IBV_QP_PKEY_INDEX = 1 << 5, IBV_QP_PORT = 1 << 6,\n"
            "  IBV_QP_ACCESS_FLAGS = 1 << 8, IBV_QP_AV = 1 << 9, IBV_QP_PATH_MTU = 1 << 10,\n"
            "  IBV_QP_TIMEOUT = 1 << 11, IBV_QP_RETRY_CNT = 1 << 12, IBV_QP_RNR_RETRY = 1 << 13,\n"
            "  IBV_QP_RQ_PSN = 1 << 14, IBV_QP_MAX_QP_RD_ATOMIC = 1 << 15,\n"
            "  IBV_QP_MIN_RNR_TIMER = 1 << 17, IBV_QP_SQ_PSN = 1 << 18,\n"
            "  IBV_QP_MAX_DEST_RD_ATOMIC = 1 << 19, IBV_QP_DEST_QPN = 1 << 20,\n"
            "};\n"
            "enum ibv_wr_opcode { IBV_WR_RDMA_WRITE = 0, IBV_WR_RDMA_READ = 4, IBV_WR_ATOMIC_FETCH_AND_ADD = 6 };\n"
            "enum ibv_send_flags { IBV_SEND_SIGNALED = 2 };\n"
            "enum ibv_wc_status { IBV_WC_SUCCESS = 0 };\n"
            "struct ibv_device { int dummy; };\n"
            "struct ibv_comp_channel { int dummy; };\n"
            "struct ibv_pd { int dummy; };\n"
            "struct ibv_mr { uint32_t lkey; uint32_t rkey; };\n"
            "struct ibv_device_attr {\n"
            "  uint8_t phys_port_cnt; int max_qp_wr; int max_cqe;\n"
            "  int max_qp_rd_atomic; enum ibv_atomic_cap atomic_cap;\n"
            "};\n"
            "struct ibv_port_attr { enum ibv_port_state state; enum ibv_mtu active_mtu; int gid_tbl_len; uint16_t lid; uint8_t link_layer; };\n"
            "struct ibv_global_route { union ibv_gid dgid; uint32_t flow_label; uint8_t sgid_index; uint8_t hop_limit; uint8_t traffic_class; };\n"
            "struct ibv_ah_attr { struct ibv_global_route grh; uint16_t dlid; uint8_t sl; uint8_t src_path_bits; uint8_t is_global; uint8_t port_num; };\n"
            "struct ibv_qp_cap { uint32_t max_send_wr, max_recv_wr, max_send_sge, max_recv_sge; };\n"
            "struct ibv_qp_init_attr { struct ibv_cq* send_cq; struct ibv_cq* recv_cq; struct ibv_qp_cap cap; enum ibv_qp_type qp_type; int sq_sig_all; };\n"
            "struct ibv_qp_attr {\n"
            "  enum ibv_qp_state qp_state; enum ibv_mtu path_mtu; uint32_t rq_psn; uint32_t sq_psn;\n"
            "  uint32_t dest_qp_num; int qp_access_flags; struct ibv_ah_attr ah_attr; uint16_t pkey_index;\n"
            "  uint8_t port_num; uint8_t timeout; uint8_t retry_cnt; uint8_t rnr_retry;\n"
            "  uint8_t max_rd_atomic; uint8_t max_dest_rd_atomic; uint8_t min_rnr_timer;\n"
            "};\n"
            "struct ibv_sge { uint64_t addr; uint32_t length; uint32_t lkey; };\n"
            "struct ibv_send_wr {\n"
            "  uint64_t wr_id; struct ibv_send_wr* next; struct ibv_sge* sg_list; int num_sge;\n"
            "  enum ibv_wr_opcode opcode; unsigned int send_flags;\n"
            "  union {\n"
            "    struct { uint64_t remote_addr; uint32_t rkey; } rdma;\n"
            "    struct { uint64_t remote_addr; uint64_t compare_add; uint64_t swap; uint32_t rkey; } atomic;\n"
            "  } wr;\n"
            "};\n"
            "struct ibv_wc { uint64_t wr_id; enum ibv_wc_status status; unsigned int wc_flags; };\n"
            "struct ibv_qp; struct ibv_cq;\n"
            "struct ibv_context_ops {\n"
            "  int (*poll_cq)(struct ibv_cq*, int, struct ibv_wc*);\n"
            "  int (*post_send)(struct ibv_qp*, struct ibv_send_wr*, struct ibv_send_wr**);\n"
            "};\n"
            "struct ibv_context { struct ibv_context_ops ops; };\n"
            "struct ibv_cq { struct ibv_context* context; };\n"
            "struct ibv_qp { struct ibv_context* context; uint32_t qp_num; };\n"
            "static inline int ibv_poll_cq(struct ibv_cq* cq, int n, struct ibv_wc* wc) { return cq->context->ops.poll_cq(cq, n, wc); }\n"
            "static inline int ibv_post_send(struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** bad) { return qp->context->ops.post_send(qp, wr, bad); }\n"
            "// rdma-core macro traps: ensure code never collides with these macros!\n"
            "#define ibv_query_port(c, p, a) ___ibv_query_port_macro_trap(c, p, a)\n"
            "#define ibv_reg_mr(pd, addr, len, acc) ___ibv_reg_mr_macro_trap(pd, addr, len, acc)\n"
        )


def test_cpp20_syntax_checks():
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "Need clang++ or g++ to syntax-check C++20 sources"

    # 1. Syntax check without <infiniband/verbs.h> (stub fallback path)
    with tempfile.TemporaryDirectory(prefix="pace_true0sm_noib_") as tmp:
        stub = Path(tmp)
        _write_full_stubs(stub, with_ibverbs=False)
        for rel in [
            "csrc/runtime/ib_verbs_transport.cpp",
            "csrc/runtime/zero_sm_host_cord.cpp",
            "csrc/runtime/commoncomm.cpp",
            "csrc/collective/ag/agcomm.cpp",
        ]:
            cmd = [
                cxx, "-std=c++20", "-fsyntax-only",
                "-Wall", "-Wextra", "-Wno-unused-parameter",
                f"-I{stub}",
                f"-I{PACE_ROOT / 'csrc'}",
                str(PACE_ROOT / rel),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(f"Syntax check (no-ibv) failed for {rel}:\n{res.stdout}\n{res.stderr}")

    # 2. Syntax check ib_verbs_transport.cpp WITH simulated Linux rdma-core <infiniband/verbs.h>
    with tempfile.TemporaryDirectory(prefix="pace_true0sm_ib_") as tmp:
        stub = Path(tmp)
        _write_full_stubs(stub, with_ibverbs=True)
        cmd = [
            cxx, "-std=c++20", "-fsyntax-only",
            "-D__linux__=1",
            "-Wall", "-Wextra", "-Wno-unused-parameter",
            f"-I{stub}",
            f"-I{PACE_ROOT / 'csrc'}",
            str(PACE_ROOT / "csrc/runtime/ib_verbs_transport.cpp"),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(
                f"Syntax check (Linux rdma-core verbs.h) failed for ib_verbs_transport.cpp:\n{res.stdout}\n{res.stderr}"
            )

    print(f"[PASS] C++20 syntax checks ({Path(cxx).name}) passed for ib_verbs_transport.cpp (stub + Linux rdma-core), zero_sm_host_cord.cpp, commoncomm.cpp")


def test_host_cord_cpp_state_machine():
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "Need clang++ or g++ to compile test_host_cord_logic.cpp"

    with tempfile.TemporaryDirectory(prefix="pace_true0sm_bin_") as tmp:
        out_bin = Path(tmp) / "test_host_cord_logic"
        cmd = [
            cxx, "-std=c++20", "-O2", "-pthread",
            "-DPACE_IB_NO_CUDA_NCCL",
            "-DPACE_HOST_CORD_NO_CUDA",
            f"-I{PACE_ROOT / 'csrc'}",
            str(PACE_ROOT / "csrc/runtime/zero_sm_host_cord.cpp"),
            str(TRUE_0SM_DIR / "test_host_cord_logic.cpp"),
            "-o", str(out_bin),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(f"Failed to compile test_host_cord_logic.cpp:\n{res.stdout}\n{res.stderr}")

        run_res = subprocess.run([str(out_bin)], capture_output=True, text=True, timeout=60)
        if run_res.returncode != 0:
            raise AssertionError(f"test_host_cord_logic failed (rc={run_res.returncode}):\n{run_res.stdout}\n{run_res.stderr}")
        for line in run_res.stdout.strip().splitlines():
            print("  " + line)


def main():
    test_python_configs_and_env_override()
    test_setup_py_and_no_hard_ibverbs_link()
    test_cpp20_syntax_checks()
    test_host_cord_cpp_state_machine()
    print("\nAll Task 1 True-0SM host verification checks PASSED.")


if __name__ == "__main__":
    main()
