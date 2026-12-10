#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side (pure-CPU) verification suite for PACE One-Sided PPComm.

Verifies:
  1. Static checks: nccl_p2p_backend.cpp / pp_transport.cpp deleted, zero
     ncclSend/ncclRecv calls in csrc/collective/pp/ and pace/pp/, setup.py
     compiles pp_ib_backend.cpp, and bindings.cpp exposes new buffer properties.
  2. C++20 syntax checks (clang++/g++) of pp_ib_backend.cpp, ppcomm.cpp, and
     bindings.cpp against CUDA/NCCL/Torch stubs WITHOUT ncclSend/ncclRecv.
  3. Compiled C++20 multi-threaded behavioral simulation of
     PPInterDomainIbEngine using a mock RdmaTransportInterface:
       - Test 1: True one-sided 16 MiB send (4 slots) completing & freeing all
         local send slots BEFORE receiver ever calls recv (including sender
         poisoning its source and local send buffers before recv).
       - Test 2: Oversized streaming send (10 slots with inter_ring=4,
         send_ring_depth=8, partial tail) with backpressure & ACK flow.
       - Test 3: Bidirectional 1F1B & full all-to-all multi-peer (8 ranks,
         nvl=4 and nvl=1, multi-QP) plus stalled-peer head-of-line freedom.
       - Test 4: Exhaustive dense_inter_peer_idx / inter_peer_world_rank
         bijection and signal/offset non-collision checks.
  4. Python API checks: PPComm.get_recommended_config(..., min_buffer_bytes=...),
     buffer capacity properties, and reshard.py planning compatibility.
"""

from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import types

PACE_ROOT = Path(__file__).resolve().parents[2]
PP_CSRC_DIR = PACE_ROOT / "csrc" / "collective" / "pp"
PP_PY_DIR = PACE_ROOT / "pace" / "pp"


def test_static_no_nccl_p2p():
    assert not (PP_CSRC_DIR / "pp_transport.cpp").exists(), "pp_transport.cpp must be deleted"
    assert not (PP_CSRC_DIR / "nccl_p2p_backend.cpp").exists(), "nccl_p2p_backend.cpp must not exist"
    assert (PP_CSRC_DIR / "pp_ib_backend.hpp").exists(), "pp_ib_backend.hpp missing"
    assert (PP_CSRC_DIR / "pp_ib_backend.cpp").exists(), "pp_ib_backend.cpp missing"

    # Zero ncclSend / ncclRecv calls anywhere in csrc/collective/pp/ or pace/pp/
    call_pat = re.compile(r"\bnccl(?:Send|Recv)\s*\(")
    for root in (PP_CSRC_DIR, PP_PY_DIR):
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            src = p.read_text(encoding="utf-8")
            m = call_pat.search(src)
            assert m is None, f"Forbidden NCCL P2P call {m.group(0)!r} found in {p}"

    # Also verify no NcclP2PBackend class remains in csrc/collective/pp/
    for p in sorted(PP_CSRC_DIR.rglob("*")):
        if p.is_file():
            src = p.read_text(encoding="utf-8")
            assert "NcclP2PBackend" not in src, f"NcclP2PBackend found in {p}"
            assert "ncclSend" not in src, f"ncclSend reference found in {p}"
            assert "ncclRecv" not in src, f"ncclRecv reference found in {p}"

    setup_src = (PACE_ROOT / "setup.py").read_text(encoding="utf-8")
    assert "'csrc/collective/pp/pp_ib_backend.cpp'" in setup_src
    assert "pp_transport.cpp" not in setup_src
    assert "nccl_p2p_backend.cpp" not in setup_src

    bindings_src = (PACE_ROOT / "csrc" / "bindings.cpp").read_text(encoding="utf-8")
    for prop in ("inter_ring_size", "intra_buffer_bytes", "inter_buffer_bytes"):
        assert f'def_property_readonly("{prop}"' in bindings_src, f"Missing binding for {prop}"

    print("[PASS] Static checks: zero ncclSend/ncclRecv, pp_transport.cpp removed, setup.py & bindings verified")


def _write_cpp_stubs(stub: Path):
    for sub in ("ATen/cuda", "c10/cuda", "torch", "pybind11"):
        (stub / sub).mkdir(parents=True, exist_ok=True)

    (stub / "vector_types.h").write_text(
        "#pragma once\n"
        "struct int4 { int x, y, z, w; };\n"
        "struct float4 { float x, y, z, w; };\n"
        "struct dim3 { unsigned int x, y, z; "
        "constexpr dim3(unsigned int vx=1, unsigned int vy=1, unsigned int vz=1) : x(vx), y(vy), z(vz) {} };\n"
    )
    (stub / "cuda_bf16.h").write_text("#pragma once\nstruct __nv_bfloat16 { unsigned short x; };\n")
    (stub / "cuda_fp8.h").write_text("#pragma once\n")
    (stub / "cuda.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#define CUDA_VERSION 12080\n"
        "typedef int CUresult;\n"
        "enum { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1 };\n"
        "typedef uint64_t CUdeviceptr;\n"
        "typedef struct CUstream_st* CUstream;\n"
        "typedef struct CUctx_st* CUcontext;\n"
        "typedef struct CUlib_st* CUlibrary;\n"
        "typedef struct CUkern_st* CUkernel;\n"
        "typedef struct CUfunc_st* CUfunction;\n"
        "typedef int CUdevice;\n"
        "typedef int CUdevice_attribute;\n"
        "typedef int CUfunction_attribute;\n"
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
        "enum { CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8, "
        "CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 11 };\n"
        "enum { CU_LAUNCH_ATTRIBUTE_COOPERATIVE = 1, CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 2, "
        "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 3 };\n"
        "struct CUlaunchAttribute { int id; union { int cooperative; struct { unsigned int x, y, z; } clusterDim; "
        "int programmaticStreamSerializationAllowed; } value; };\n"
        "struct CUlaunchConfig { unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, "
        "sharedMemBytes; CUstream hStream; CUlaunchAttribute* attrs; unsigned int numAttrs; };\n"
        "CUresult cuGetErrorString(CUresult, const char**);\n"
        "CUresult cuGetErrorName(CUresult, const char**);\n"
        "CUresult cuDeviceGet(CUdevice*, int);\n"
        "CUresult cuDeviceGetAttribute(int*, CUdevice_attribute, CUdevice);\n"
        "CUresult cuFuncSetAttribute(CUfunction, CUfunction_attribute, int);\n"
        "CUresult cuLaunchKernelEx(const CUlaunchConfig*, CUfunction, void**, void**);\n"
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
        "CUresult cuStreamBatchMemOp(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int);\n"
        "CUresult cuStreamWaitValue64(CUstream, CUdeviceptr, uint64_t, unsigned int);\n"
        "CUresult cuStreamWriteValue64(CUstream, CUdeviceptr, uint64_t, unsigned int);\n"
    )
    (stub / "cuda_runtime_api.h").write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cuda.h>\n"
        "#include <vector_types.h>\n"
        "#ifndef __host__\n#define __host__\n#endif\n"
        "#ifndef __device__\n#define __device__\n#endif\n"
        "typedef int cudaError_t;\n"
        "enum { cudaSuccess = 0, cudaHostAllocDefault = 0, cudaStreamNonBlocking = 1, cudaHostAllocMapped = 2, "
        "cudaIpcMemLazyEnablePeerAccess = 1, cudaDevAttrClockRate = 13 };\n"
        "enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };\n"
        "typedef CUstream cudaStream_t;\n"
        "struct cudaIpcMemHandle_t { char reserved[64]; };\n"
        "struct cudaDeviceProp { int multiProcessorCount; int l2CacheSize; unsigned long sharedMemPerBlockOptin; int major; int minor; };\n"
        "const char* cudaGetErrorString(cudaError_t);\n"
        "const char* cudaGetErrorName(cudaError_t);\n"
        "cudaError_t cudaGetLastError();\n"
        "cudaError_t cudaGetDevice(int*);\n"
        "cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);\n"
        "cudaError_t cudaDeviceGetAttribute(int*, int, int);\n"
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
    # Deliberately omit ncclSend / ncclRecv from nccl.h stub!
    (stub / "nccl.h").write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cuda_runtime_api.h>\n"
        "#define NCCL_VERSION_CODE 23207\n"
        "typedef int ncclResult_t;\n"
        "enum { ncclSuccess = 0 };\n"
        "enum ncclDataType_t { ncclUint8 = 1, ncclInt = 2, ncclFloat = 7 };\n"
        "enum ncclRedOp_t { ncclSum = 0, ncclMin = 3 };\n"
        "typedef struct ncclComm* ncclComm_t;\n"
        "typedef struct ncclWindow* ncclWindow_t;\n"
        "struct ncclUniqueId { char internal[128]; };\n"
        "struct ncclConfig_t { int maxCTAs; int minCTAs; };\n"
        "#define NCCL_CONFIG_INITIALIZER {0, 0}\n"
        "struct ncclCommProperties_t { int nLsaTeams; };\n"
        "#define NCCL_COMM_PROPERTIES_INITIALIZER {1}\n"
        "enum { NCCL_WIN_COLL_SYMMETRIC = 1 };\n"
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
        "enum { NCCL_GIN_CONNECTION_RAIL = 1 };\n"
        "struct ncclDevComm { int ginSignalCount; unsigned int ginContextCount; };\n"
        "struct ncclDevCommRequirements {\n"
        "  size_t ginSignalCount; int ginContextCount; bool ginExclusiveContexts;\n"
        "  int ginQueueDepth; int ginConnectionType;\n"
        "};\n"
        "#define NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER {0, 0, false, 0, 0}\n"
        "ncclResult_t ncclDevCommCreate(ncclComm_t, const ncclDevCommRequirements*, ncclDevComm*);\n"
        "ncclResult_t ncclDevCommDestroy(ncclComm_t, const ncclDevComm*);\n"
    )
    (stub / "ATen" / "cuda" / "CUDADataType.h").write_text("#pragma once\n")
    (stub / "c10" / "cuda" / "CUDAGuard.h").write_text(
        "#pragma once\n"
        "#include <ATen/cuda/CUDAContext.h>\n"
        "namespace c10::cuda { struct CUDAStreamGuard { explicit CUDAStreamGuard(CUDAStream) {} }; }\n"
    )
    (stub / "ATen" / "cuda" / "CUDAContext.h").write_text(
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
    (stub / "torch" / "types.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#include <ATen/cuda/CUDAContext.h>\n"
        "namespace torch {\n"
        "enum DeviceType { kCUDA = 1 };\n"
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
        "  int64_t numel() const { return 0; }\n"
        "  int64_t element_size() const { return 1; }\n"
        "  void* data_ptr() const { return nullptr; }\n"
        "};\n"
        "}\n"
    )
    (stub / "torch" / "python.h").write_text("#pragma once\n#include <torch/types.h>\n")
    (stub / "pybind11" / "pytypes.h").write_text(
        "#pragma once\n"
        "#include <string>\n"
        "namespace pybind11 {\n"
        "struct bytearray {\n"
        "  bytearray() = default;\n"
        "  bytearray(const char*, size_t) {}\n"
        "  explicit operator std::string() const { return {}; }\n"
        "};\n"
        "}\n"
    )
    (stub / "pybind11" / "functional.h").write_text("#pragma once\n")
    (stub / "pybind11" / "pybind11.h").write_text(
        "#pragma once\n"
        "#include <pybind11/pytypes.h>\n"
        "inline int Py_IsInitialized() { return 1; }\n"
        "inline int PyGILState_Check() { return 0; }\n"
        "namespace pybind11 {\n"
        "struct gil_scoped_release {};\n"
        "template <typename... Args> struct call_guard {};\n"
        "struct module_local {};\n"
        "struct arg {\n"
        "  explicit arg(const char*) {}\n"
        "  template <typename T> arg operator=(const T&) const { return *this; }\n"
        "};\n"
        "template <typename... Args> struct init {};\n"
        "struct module_ {\n"
        "  const char*& doc() { static const char* d = \"\"; return d; }\n"
        "  template <typename F, typename... Extra> module_& def(const char*, F&&, const Extra&...) { return *this; }\n"
        "};\n"
        "template <typename T, typename... Opts> struct class_ {\n"
        "  template <typename... Extra> class_(module_&, const char*, const Extra&...) {}\n"
        "  template <typename... Args> class_& def(Args&&...) { return *this; }\n"
        "  template <typename... Args> class_& def_property_readonly(Args&&...) { return *this; }\n"
        "};\n"
        "}\n"
        "namespace py = pybind11;\n"
        "#define PYBIND11_MODULE(name, var) void _pybind_init_##name(pybind11::module_& var)\n"
    )


def test_cpp20_syntax():
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler (clang++ or g++) is required"

    with tempfile.TemporaryDirectory(prefix="pace_pp_onesided_syntax_") as tmp:
        stub = Path(tmp)
        _write_cpp_stubs(stub)

        extra_args = []
        if sys.platform != "linux":
            shim_hdr = stub / "host_shim.h"
            shim_hdr.write_text('#pragma once\nextern "C" int pipe2(int pipefd[2], int flags);\n')
            extra_args = ["-include", str(shim_hdr)]

        for src_rel in (
            "csrc/collective/pp/pp_ib_backend.cpp",
            "csrc/collective/pp/ppcomm.cpp",
            "csrc/bindings.cpp",
        ):
            cmd = [
                cxx,
                "-std=c++20",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-Wno-sign-compare",
                "-DTORCH_EXTENSION_NAME=pace_cpp",
                f"-I{stub}",
                f"-I{PACE_ROOT / 'csrc'}",
                f"-I{PACE_ROOT / 'csrc' / 'third_party' / 'deep_jit' / 'include'}",
                *extra_args,
                str(PACE_ROOT / src_rel),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(
                    f"C++20 syntax check failed for {src_rel}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )

    print(f"[PASS] C++20 syntax check ({Path(cxx).name}) passed for pp_ib_backend.cpp, ppcomm.cpp, bindings.cpp (no ncclSend/ncclRecv stubs)")


_SIM_HARNESS_CPP = r"""
#include "collective/pp/pp_ib_backend.hpp"
#include "runtime/ib_verbs_transport.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

using namespace pace;

namespace {

inline uint64_t load_acq(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void store_rel(uint64_t* p, uint64_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

void wait_u64_geq(const uint64_t* ptr, uint64_t target, const char* label) {
    const auto start = std::chrono::steady_clock::now();
    while (load_acq(ptr) < target) {
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(10)) {
            std::fprintf(stderr, "TIMEOUT waiting for %s >= %llu (actual=%llu)\n",
                         label,
                         static_cast<unsigned long long>(target),
                         static_cast<unsigned long long>(load_acq(ptr)));
            std::abort();
        }
        std::this_thread::yield();
    }
}

struct MockFabric {
    int num_ranks;
    int num_qps;
    size_t buf_bytes;
    size_t num_signals;
    std::vector<std::vector<uint8_t>> rank_bufs;

    struct RankState {
        std::mutex mu;
        std::deque<uint64_t> send_cqe;
        std::vector<std::unique_ptr<std::atomic<uint64_t>>> signals;
        std::atomic<uint64_t> flush_count{0};
        std::atomic<uint64_t> rdma_write_fa_count{0};
        std::atomic<uint64_t> atomic_fa_count{0};
        std::atomic<uint64_t> bytes_sent{0};

        explicit RankState(size_t n_sigs) {
            signals.reserve(n_sigs);
            for (size_t i = 0; i < n_sigs; ++i) {
                signals.push_back(std::make_unique<std::atomic<uint64_t>>(0));
            }
        }
    };

    std::vector<std::unique_ptr<RankState>> ranks;

    MockFabric(int nr, int qps, size_t bytes, size_t n_sigs)
        : num_ranks(nr), num_qps(qps), buf_bytes(bytes), num_signals(n_sigs), rank_bufs(static_cast<size_t>(nr)) {
        for (int r = 0; r < nr; ++r) {
            rank_bufs[static_cast<size_t>(r)].assign(bytes, 0xCC);
            ranks.push_back(std::make_unique<RankState>(n_sigs));
        }
    }
};

class MockRankTransport final : public RdmaTransportInterface {
    MockFabric* fab_;
    int my_rank_;
    int nvl_;
    bool ooo_cqe_;

public:
    MockRankTransport(MockFabric* fab, int my_rank, int nvl, bool ooo_cqe = false)
        : fab_(fab), my_rank_(my_rank), nvl_(nvl), ooo_cqe_(ooo_cqe) {}

    bool post_rdma_write(
        int peer_idx, size_t local_off, size_t remote_off, size_t bytes,
        uint64_t wr_id, bool signaled, int /*qp_hint*/) override {
        if (peer_idx < 0 || peer_idx >= fab_->num_ranks) return false;
        if ((peer_idx / nvl_) == (my_rank_ / nvl_)) return false;
        if (local_off + bytes > fab_->buf_bytes || remote_off + bytes > fab_->buf_bytes) return false;
        if (bytes > 0) {
            std::memcpy(
                fab_->rank_bufs[static_cast<size_t>(peer_idx)].data() + remote_off,
                fab_->rank_bufs[static_cast<size_t>(my_rank_)].data() + local_off,
                bytes);
        }
        auto& st = *fab_->ranks[static_cast<size_t>(my_rank_)];
        st.bytes_sent.fetch_add(bytes, std::memory_order_relaxed);
        if (signaled) {
            std::lock_guard<std::mutex> g(st.mu);
            st.send_cqe.push_back(wr_id);
        }
        return true;
    }

    bool post_rdma_write_atomic_fa(
        int peer_idx, size_t local_off, size_t remote_off, size_t bytes,
        size_t remote_sig_idx, uint64_t add_val, uint64_t wr_id,
        bool signaled, int qp_hint) override {
        if (peer_idx < 0 || peer_idx >= fab_->num_ranks) return false;
        if ((peer_idx / nvl_) == (my_rank_ / nvl_)) return false;
        if (local_off + bytes > fab_->buf_bytes || remote_off + bytes > fab_->buf_bytes) return false;
        if (remote_sig_idx >= fab_->num_signals) return false;
        if (bytes > 0) {
            std::memcpy(
                fab_->rank_bufs[static_cast<size_t>(peer_idx)].data() + remote_off,
                fab_->rank_bufs[static_cast<size_t>(my_rank_)].data() + local_off,
                bytes);
        }
        fab_->ranks[static_cast<size_t>(peer_idx)]->signals[remote_sig_idx]->fetch_add(
            add_val, std::memory_order_release);

        auto& st = *fab_->ranks[static_cast<size_t>(my_rank_)];
        st.rdma_write_fa_count.fetch_add(1, std::memory_order_relaxed);
        st.bytes_sent.fetch_add(bytes, std::memory_order_relaxed);
        if (signaled) {
            std::lock_guard<std::mutex> g(st.mu);
            if (ooo_cqe_ && (qp_hint & 1) && !st.send_cqe.empty()) {
                st.send_cqe.push_front(wr_id);
            } else {
                st.send_cqe.push_back(wr_id);
            }
        }
        return true;
    }

    bool post_atomic_fa(
        int peer_idx, size_t remote_sig_idx, uint64_t add_val,
        uint64_t wr_id, bool signaled, int /*qp_hint*/) override {
        if (peer_idx < 0 || peer_idx >= fab_->num_ranks) return false;
        if ((peer_idx / nvl_) == (my_rank_ / nvl_)) return false;
        if (remote_sig_idx >= fab_->num_signals) return false;
        fab_->ranks[static_cast<size_t>(peer_idx)]->signals[remote_sig_idx]->fetch_add(
            add_val, std::memory_order_release);
        auto& st = *fab_->ranks[static_cast<size_t>(my_rank_)];
        st.atomic_fa_count.fetch_add(1, std::memory_order_relaxed);
        if (signaled) {
            std::lock_guard<std::mutex> g(st.mu);
            st.send_cqe.push_back(wr_id);
        }
        return true;
    }

    uint64_t read_signal(size_t sig_idx) const override {
        assert(sig_idx < fab_->num_signals);
        return fab_->ranks[static_cast<size_t>(my_rank_)]->signals[sig_idx]->load(
            std::memory_order_acquire);
    }

    int poll_send_cq(uint64_t* out_wr_ids, int max_wc) override {
        auto& st = *fab_->ranks[static_cast<size_t>(my_rank_)];
        std::lock_guard<std::mutex> g(st.mu);
        int n = 0;
        while (n < max_wc && !st.send_cqe.empty()) {
            if (out_wr_ids) out_wr_ids[n] = st.send_cqe.front();
            st.send_cqe.pop_front();
            ++n;
        }
        return n;
    }

    void flush_gpu_recv(size_t /*gpu_off*/) override {
        fab_->ranks[static_cast<size_t>(my_rank_)]->flush_count.fetch_add(1, std::memory_order_relaxed);
    }

    int sq_available(int /*peer_idx*/, int /*qp_hint*/) const override { return 128; }
    int num_qps_per_peer() const override { return fab_->num_qps; }
};

struct WorldHarness {
    int num_ranks;
    int nvl;
    int inter_ring;
    int send_ring_depth;
    size_t slot_bytes;
    size_t inter_recv_base;
    size_t inter_send_base;
    MockFabric fab;
    std::vector<std::unique_ptr<PPInterDomainIbEngine>> engines;
    std::vector<std::vector<uint64_t>> send_seq;
    std::vector<std::vector<uint64_t>> recv_seq;
    std::vector<uint64_t> local_cursor;

    WorldHarness(int nr, int nvl_in, int ring, int send_depth, size_t slot_b, int qps, bool ooo = false)
        : num_ranks(nr),
          nvl(nvl_in),
          inter_ring(ring),
          send_ring_depth(send_depth),
          slot_bytes(slot_b),
          inter_recv_base(0),
          inter_send_base(static_cast<size_t>(nr - nvl_in) * static_cast<size_t>(ring) * slot_b),
          fab(nr, qps,
              inter_send_base + static_cast<size_t>(send_depth) * slot_b,
              2 * static_cast<size_t>(nr - nvl_in) * static_cast<size_t>(ring)),
          send_seq(static_cast<size_t>(nr), std::vector<uint64_t>(static_cast<size_t>(nr - nvl_in), 0)),
          recv_seq(static_cast<size_t>(nr), std::vector<uint64_t>(static_cast<size_t>(nr - nvl_in), 0)),
          local_cursor(static_cast<size_t>(nr), 0) {
        for (int r = 0; r < nr; ++r) {
            PPInterConfig cfg;
            cfg.my_rank = r;
            cfg.num_ranks = nr;
            cfg.nvl_local_ranks = nvl_in;
            cfg.inter_ring = ring;
            cfg.send_ring_depth = send_depth;
            cfg.slot_bytes = slot_b;
            cfg.inter_recv_base = inter_recv_base;
            cfg.inter_send_base = inter_send_base;
            auto tr = std::make_shared<MockRankTransport>(&fab, r, nvl_in, ooo);
            auto eng = std::make_unique<PPInterDomainIbEngine>(cfg, tr);
            assert(eng->start());
            engines.push_back(std::move(eng));
        }
    }

    ~WorldHarness() {
        for (auto& e : engines) {
            if (e) e->stop();
        }
    }

    // Mirrors PPComm::enqueue_inter_sends on a single rank's c3_stream.
    void gpu_send_chunks(int src_rank, const std::vector<std::pair<int, std::vector<uint8_t>>>& ops) {
        auto* eng = engines[static_cast<size_t>(src_rank)].get();
        const int num_inter = num_ranks - nvl;
        struct QItem { const uint8_t* ptr; size_t rem; };
        std::vector<std::deque<QItem>> queues(static_cast<size_t>(num_inter));
        std::vector<int> active;
        for (const auto& kv : ops) {
            const int dst = kv.first;
            const auto& buf = kv.second;
            if (buf.empty()) continue;
            const int dd = dense_inter_peer_idx(dst, src_rank, nvl);
            if (queues[static_cast<size_t>(dd)].empty()) active.push_back(dd);
            queues[static_cast<size_t>(dd)].push_back({buf.data(), buf.size()});
        }
        std::sort(active.begin(), active.end());

        bool progress = true;
        while (progress) {
            progress = false;
            for (int dd : active) {
                auto& q = queues[static_cast<size_t>(dd)];
                if (q.empty()) continue;
                progress = true;
                auto& cur = q.front();
                const size_t chunk = std::min(cur.rem, slot_bytes);
                const uint64_t seq = ++send_seq[static_cast<size_t>(src_rank)][static_cast<size_t>(dd)];
                const size_t remote_slot = static_cast<size_t>((seq - 1) % static_cast<uint64_t>(inter_ring));
                const uint64_t ticket = ++local_cursor[static_cast<size_t>(src_rank)];
                const size_t local_slot = static_cast<size_t>((ticket - 1) % static_cast<uint64_t>(send_ring_depth));
                const uint64_t stage_round = (ticket - 1) / static_cast<uint64_t>(send_ring_depth) + 1;
                const int dst_world = inter_peer_world_rank(dd, src_rank, nvl);

                // Submit TX descriptor (non-blocking) before/while GPU stages chunk.
                eng->enqueue_tx(PPInterTxDesc{
                    dst_world, dd, remote_slot, seq, local_slot, stage_round, chunk});

                // Simulate GPU c3_stream wait -> D2D copy -> write gpu_send_staged.
                if (stage_round > 1) {
                    wait_u64_geq(eng->host_host_send_freed(local_slot), stage_round - 1, "host_send_freed");
                }
                const size_t send_off = inter_send_base + local_slot * slot_bytes;
                std::memcpy(fab.rank_bufs[static_cast<size_t>(src_rank)].data() + send_off, cur.ptr, chunk);
                store_rel(eng->host_gpu_send_staged(local_slot), stage_round);

                cur.ptr += chunk;
                cur.rem -= chunk;
                if (cur.rem == 0) q.pop_front();
            }
        }
    }

    // Mirrors PPComm::enqueue_inter_recvs on a single rank's inter_recv_stream_.
    void gpu_recv_chunks(int dst_rank, const std::vector<std::pair<int, std::vector<uint8_t>*>>& ops) {
        auto* eng = engines[static_cast<size_t>(dst_rank)].get();
        const int num_inter = num_ranks - nvl;
        struct QItem { uint8_t* ptr; size_t rem; };
        std::vector<std::deque<QItem>> queues(static_cast<size_t>(num_inter));
        std::vector<int> active;
        for (const auto& kv : ops) {
            const int src = kv.first;
            auto* buf = kv.second;
            if (buf->empty()) continue;
            const int ds = dense_inter_peer_idx(src, dst_rank, nvl);
            if (queues[static_cast<size_t>(ds)].empty()) active.push_back(ds);
            queues[static_cast<size_t>(ds)].push_back({buf->data(), buf->size()});
        }
        std::sort(active.begin(), active.end());
        eng->notify_work();

        bool progress = true;
        while (progress) {
            progress = false;
            for (int ds : active) {
                auto& q = queues[static_cast<size_t>(ds)];
                if (q.empty()) continue;
                progress = true;
                auto& cur = q.front();
                const size_t chunk = std::min(cur.rem, slot_bytes);
                const uint64_t seq = ++recv_seq[static_cast<size_t>(dst_rank)][static_cast<size_t>(ds)];
                const size_t slot = static_cast<size_t>((seq - 1) % static_cast<uint64_t>(inter_ring));

                wait_u64_geq(eng->host_host_recv_ready(ds), seq, "host_recv_ready");
                const size_t recv_off =
                    inter_recv_base +
                    (static_cast<size_t>(ds) * static_cast<size_t>(inter_ring) + slot) * slot_bytes;
                std::memcpy(cur.ptr, fab.rank_bufs[static_cast<size_t>(dst_rank)].data() + recv_off, chunk);
                store_rel(eng->host_gpu_recv_acked(ds), seq);
                eng->notify_work();

                cur.ptr += chunk;
                cur.rem -= chunk;
                if (cur.rem == 0) q.pop_front();
            }
        }
    }
};

std::vector<uint8_t> make_payload(size_t nbytes, uint32_t seed) {
    std::vector<uint8_t> v(nbytes);
    uint64_t x = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) * 0xBF58476D1CE4E5B9ULL);
    for (size_t i = 0; i < nbytes; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        v[i] = static_cast<uint8_t>((x * 0x2545F4914F6CDD1DULL) >> 56);
    }
    return v;
}

void test_1_true_onesided_16mib_send() {
    // 8 ranks, nvl=4, inter_ring=4, slot_bytes=4 MiB -> 16 MiB per-peer capacity!
    constexpr size_t kSlotBytes = 4ULL * 1024 * 1024;
    constexpr size_t kTotalBytes = 4ULL * kSlotBytes;  // 16 MiB
    // Keep memory light for 8 ranks: only allocate 2 ranks with nvl=1 (1 inter peer each -> 20 slots = 80 MiB/rank)
    // Wait: let's test num_ranks=8, nvl=4 with 4 MiB slots? That's (4*4 + 16)*4 MiB = 128 MiB * 8 = 1 GiB —
    // let's use num_ranks=2, nvl=1 for the full 16 MiB (16 MiB payload, 4 slots x 4 MiB) AND
    // also test num_ranks=8, nvl=4 with 4 slots (1 MiB/slot = 4 MiB -> only 256 MiB total)!
    {
        WorldHarness w(/*nr=*/2, /*nvl=*/1, /*ring=*/4, /*send_depth=*/8, kSlotBytes, /*qps=*/2, /*ooo=*/true);
        std::vector<uint8_t> payload = make_payload(kTotalBytes, 101);
        const std::vector<uint8_t> expected = payload;

        // Rank 0 sends 16 MiB (4 slots) to Rank 1 while Rank 1 does NOT call recv!
        w.gpu_send_chunks(0, {{1, payload}});

        // Verify ALL 4 local send slots complete & are freed BEFORE Rank 1 calls recv!
        for (size_t s = 0; s < 4; ++s) {
            wait_u64_geq(w.engines[0]->host_host_send_freed(s), 1, "onesided host_send_freed");
        }
        // Verify Rank 1's engine proactively saw & flushed all 4 incoming slots even with zero recv() calls!
        const int ds = dense_inter_peer_idx(0, 1, 1);
        wait_u64_geq(w.engines[1]->host_host_recv_ready(ds), 4, "onesided host_recv_ready");
        assert(load_acq(w.engines[1]->host_gpu_recv_acked(ds)) == 0);
        assert(w.fab.ranks[1]->flush_count.load() == 4);

        // Poison Rank 0's source tensor AND Rank 0's local send staging ring BEFORE Rank 1 calls recv!
        std::fill(payload.begin(), payload.end(), 0xDE);
        std::memset(
            w.fab.rank_bufs[0].data() + w.inter_send_base,
            0xAD,
            4 * kSlotBytes);

        // ONLY NOW Rank 1 posts recv and verifies bit-exact 16 MiB payload!
        std::vector<uint8_t> out(kTotalBytes, 0x00);
        w.gpu_recv_chunks(1, {{0, &out}});
        assert(out == expected);

        w.engines[0]->drain();
        w.engines[1]->drain();
        assert(!w.engines[0]->has_error());
        assert(!w.engines[1]->has_error());
    }

    // Also test Rank 0 -> Rank 4 on num_ranks=8, nvl=4
    {
        constexpr size_t kSlot = 64 * 1024;
        WorldHarness w(/*nr=*/8, /*nvl=*/4, /*ring=*/4, /*send_depth=*/16, kSlot, /*qps=*/2);
        std::vector<uint8_t> payload = make_payload(4 * kSlot, 202);
        const std::vector<uint8_t> expected = payload;

        w.gpu_send_chunks(0, {{4, payload}});
        for (size_t s = 0; s < 4; ++s) {
            wait_u64_geq(w.engines[0]->host_host_send_freed(s), 1, "r0->r4 host_send_freed");
        }
        const int ds = dense_inter_peer_idx(0, 4, 4);
        wait_u64_geq(w.engines[4]->host_host_recv_ready(ds), 4, "r4 host_recv_ready");
        assert(load_acq(w.engines[4]->host_gpu_recv_acked(ds)) == 0);

        std::fill(payload.begin(), payload.end(), 0x55);
        std::vector<uint8_t> out(4 * kSlot, 0x00);
        w.gpu_recv_chunks(4, {{0, &out}});
        assert(out == expected);

        for (int r = 0; r < 8; ++r) {
            w.engines[static_cast<size_t>(r)]->drain();
            assert(!w.engines[static_cast<size_t>(r)]->has_error());
        }
    }
    std::printf("[PASS] Test 1: True one-sided 16 MiB send completes & frees local slots BEFORE peer calls recv\n");
}

void test_2_oversized_streaming_backpressure() {
    // 10 slots (9 full + 1 odd tail) with inter_ring=4 and send_ring_depth=8 (tests BOTH rings wrapping!)
    constexpr size_t kSlot = 4096;
    constexpr size_t kBytes = 9 * kSlot + 1337;  // 10 chunks
    WorldHarness w(/*nr=*/8, /*nvl=*/4, /*ring=*/4, /*send_depth=*/8, kSlot, /*qps=*/2, /*ooo=*/true);

    std::vector<uint8_t> payload = make_payload(kBytes, 303);
    std::vector<uint8_t> out(kBytes, 0x00);

    std::thread sender([&]() {
        w.gpu_send_chunks(0, {{4, payload}});
    });
    std::thread receiver([&]() {
        // Delay receiver so sender fills inter_ring + send_ring_depth and engages ACK backpressure!
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        w.gpu_recv_chunks(4, {{0, &out}});
    });

    sender.join();
    receiver.join();
    assert(out == payload);
    assert(w.fab.ranks[4]->flush_count.load() == 10);

    w.engines[0]->drain();
    w.engines[4]->drain();
    assert(!w.engines[0]->has_error());
    assert(!w.engines[4]->has_error());
    std::printf("[PASS] Test 2: Oversized streaming send (10 slots > inter_ring=4 & send_ring=8, odd tail) zero deadlock\n");
}

void test_3_bidirectional_alltoall_and_hol_freedom() {
    // 3a: num_ranks=8, nvl=4 full inter-domain all-to-all (multi-QP)
    auto run_all_to_all = [](int num_ranks, int nvl, int inter_ring, int num_qps) {
        constexpr size_t kSlot = 1024;
        const int send_depth = std::max(inter_ring * 2, 16);
        WorldHarness w(num_ranks, nvl, inter_ring, send_depth, kSlot, num_qps, num_qps > 1);

        // Pre-build deterministic payloads for every inter-domain pair (src -> dst).
        std::vector<std::vector<std::vector<uint8_t>>> sent(
            static_cast<size_t>(num_ranks), std::vector<std::vector<uint8_t>>(static_cast<size_t>(num_ranks)));
        std::vector<std::vector<std::vector<uint8_t>>> recvd(
            static_cast<size_t>(num_ranks), std::vector<std::vector<uint8_t>>(static_cast<size_t>(num_ranks)));

        for (int u = 0; u < num_ranks; ++u) {
            for (int v = 0; v < num_ranks; ++v) {
                if ((u / nvl) == (v / nvl)) continue;
                // Heterogeneous sizes spanning multiple ring wraps (5..9 slots + odd tail)
                const size_t nbytes = (5 + ((u * 3 + v * 5) % 4)) * kSlot + ((u * 17 + v * 13) % 700 + 1);
                sent[static_cast<size_t>(u)][static_cast<size_t>(v)] =
                    make_payload(nbytes, static_cast<uint32_t>(u * 100 + v + 1));
                recvd[static_cast<size_t>(v)][static_cast<size_t>(u)].assign(nbytes, 0x00);
            }
        }

        // Launch concurrent send & recv streams on every rank (mirrors c3_stream || inter_recv_stream_).
        std::vector<std::thread> threads;
        for (int r = 0; r < num_ranks; ++r) {
            threads.emplace_back([&, r]() {
                std::vector<std::pair<int, std::vector<uint8_t>>> s_ops;
                for (int dst = 0; dst < num_ranks; ++dst) {
                    if ((r / nvl) != (dst / nvl)) {
                        s_ops.emplace_back(dst, sent[static_cast<size_t>(r)][static_cast<size_t>(dst)]);
                    }
                }
                w.gpu_send_chunks(r, s_ops);
            });
            threads.emplace_back([&, r]() {
                std::vector<std::pair<int, std::vector<uint8_t>*>> r_ops;
                for (int src = 0; src < num_ranks; ++src) {
                    if ((r / nvl) != (src / nvl)) {
                        r_ops.emplace_back(src, &recvd[static_cast<size_t>(r)][static_cast<size_t>(src)]);
                    }
                }
                w.gpu_recv_chunks(r, r_ops);
            });
        }
        for (auto& t : threads) t.join();

        for (int r = 0; r < num_ranks; ++r) {
            w.engines[static_cast<size_t>(r)]->drain();
            assert(!w.engines[static_cast<size_t>(r)]->has_error());
        }
        for (int u = 0; u < num_ranks; ++u) {
            for (int v = 0; v < num_ranks; ++v) {
                if ((u / nvl) == (v / nvl)) continue;
                assert(recvd[static_cast<size_t>(v)][static_cast<size_t>(u)] ==
                       sent[static_cast<size_t>(u)][static_cast<size_t>(v)]);
            }
        }
    };

    run_all_to_all(/*num_ranks=*/8, /*nvl=*/4, /*inter_ring=*/4, /*num_qps=*/2);
    run_all_to_all(/*num_ranks=*/8, /*nvl=*/1, /*inter_ring=*/3, /*num_qps=*/2);

    // 3b: Stalled-peer head-of-line freedom:
    // Rank 0 queues 6 chunks to Peer A (rank 4, inter_ring=4 -> chunks 5 & 6 stall waiting on A's ack!)
    // AND queues 8 chunks to Peer B (rank 5, which actively receives).
    // Peer B MUST complete all 8 chunks while Peer A has not called recv at all!
    {
        constexpr size_t kSlot = 1024;
        WorldHarness w(/*nr=*/8, /*nvl=*/4, /*ring=*/4, /*send_depth=*/16, kSlot, /*qps=*/2);
        std::vector<uint8_t> to_a = make_payload(6 * kSlot, 401);
        std::vector<uint8_t> to_b = make_payload(8 * kSlot, 402);
        std::vector<uint8_t> from_a_recv(6 * kSlot, 0x00);
        std::vector<uint8_t> from_b_recv(8 * kSlot, 0x00);

        // Submit sends to stalled Peer A first, then Peer B (total 14 chunks < send_ring_depth=16).
        w.gpu_send_chunks(0, {{4, to_a}});
        w.gpu_send_chunks(0, {{5, to_b}});

        // Peer B receives ALL 8 chunks while Peer A is still 100% stalled (zero recv posted on rank 4)!
        w.gpu_recv_chunks(5, {{0, &from_b_recv}});
        assert(from_b_recv == to_b);
        const int ds_a = dense_inter_peer_idx(0, 4, 4);
        assert(load_acq(w.engines[4]->host_gpu_recv_acked(ds_a)) == 0);

        // Now un-stall Peer A and verify all 6 chunks arrive bit-exact!
        w.gpu_recv_chunks(4, {{0, &from_a_recv}});
        assert(from_a_recv == to_a);

        for (int r : {0, 4, 5}) {
            w.engines[static_cast<size_t>(r)]->drain();
            assert(!w.engines[static_cast<size_t>(r)]->has_error());
        }
    }

    std::printf("[PASS] Test 3: Bidirectional 1F1B / all-to-all (nvl=4 & nvl=1) & stalled-peer HoL freedom verified\n");
}

void test_4_dense_inter_peer_bijection() {
    for (int num_ranks : {2, 4, 8, 12, 16, 32}) {
        for (int nvl : {1, 2, 4, 8}) {
            if (nvl >= num_ranks || (num_ranks % nvl) != 0) continue;
            const int expected_inter = num_ranks - nvl;
            for (int target = 0; target < num_ranks; ++target) {
                std::set<int> seen;
                for (int peer = 0; peer < num_ranks; ++peer) {
                    if ((peer / nvl) == (target / nvl)) continue;
                    const int d = dense_inter_peer_idx(peer, target, nvl);
                    assert(d >= 0 && d < expected_inter);
                    assert(seen.insert(d).second);
                    assert(inter_peer_world_rank(d, target, nvl) == peer);
                }
                assert(static_cast<int>(seen.size()) == expected_inter);
            }
        }
    }
    std::printf("[PASS] Test 4: dense_inter_peer_idx / inter_peer_world_rank bijection verified for all (num_ranks, nvl)\n");
}

}  // namespace

int main() {
    test_4_dense_inter_peer_bijection();
    test_1_true_onesided_16mib_send();
    test_2_oversized_streaming_backpressure();
    test_3_bidirectional_alltoall_and_hol_freedom();
    return 0;
}
"""


def test_cpp20_onesided_ib_simulation():
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler (clang++ or g++) is required"

    with tempfile.TemporaryDirectory(prefix="pace_pp_onesided_sim_") as tmp:
        tmp_path = Path(tmp)
        harness = tmp_path / "sim_harness.cpp"
        harness.write_text(_SIM_HARNESS_CPP, encoding="utf-8")
        exe = tmp_path / "sim_pp_ib"

        cmd = [
            cxx,
            "-std=c++20",
            "-O2",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-DPACE_PP_IB_NO_CUDA",
            "-DPACE_IB_NO_CUDA_NCCL",
            f"-I{PACE_ROOT / 'csrc'}",
            str(PP_CSRC_DIR / "pp_ib_backend.cpp"),
            str(harness),
            "-o",
            str(exe),
        ]
        build = subprocess.run(cmd, capture_output=True, text=True)
        if build.returncode != 0:
            raise AssertionError(
                f"Failed to compile PPInterDomainIbEngine simulation:\nSTDOUT:\n{build.stdout}\nSTDERR:\n{build.stderr}"
            )

        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        if run.returncode != 0:
            raise AssertionError(
                f"PPInterDomainIbEngine simulation failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
            )
        for line in run.stdout.strip().splitlines():
            print(line)


def test_python_api():
    for rel in ("setup.py", "pace/pp/ppcomm.py", "pace/pp/reshard.py", "pace/pp/__init__.py"):
        p = PACE_ROOT / rel
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    saved_mods = {
        k: sys.modules.get(k)
        for k in (
            "torch",
            "torch.distributed",
            "pace_cpp",
            "pace",
            "pace.utils",
            "pace.pp",
            "pace.pp.reshard",
            "pace.pp.ppcomm",
        )
    }
    try:
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = object
        torch_mod.Stream = object
        torch_mod.dtype = object
        torch_mod.uint8 = "uint8"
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

        pp_pkg = types.ModuleType("pace.pp")
        pp_pkg.__path__ = [str(PP_PY_DIR)]
        sys.modules["pace.pp"] = pp_pkg

        reshard_spec = importlib.util.spec_from_file_location("pace.pp.reshard", PP_PY_DIR / "reshard.py")
        reshard_mod = importlib.util.module_from_spec(reshard_spec)
        sys.modules["pace.pp.reshard"] = reshard_mod
        reshard_spec.loader.exec_module(reshard_mod)

        ppcomm_spec = importlib.util.spec_from_file_location("pace.pp.ppcomm", PP_PY_DIR / "ppcomm.py")
        ppcomm_mod = importlib.util.module_from_spec(ppcomm_spec)
        sys.modules["pace.pp.ppcomm"] = ppcomm_mod
        ppcomm_spec.loader.exec_module(ppcomm_mod)

        PPComm = ppcomm_mod.PPComm

        # Default config unchanged
        cfg_default = PPComm.get_recommended_config(8, 16)
        assert cfg_default.slot_unroll == 128
        assert cfg_default.nvl_ring_size == 4
        assert cfg_default.rdma_ring_size == 4
        assert cfg_default.num_sms == 0

        cfg_large_nvl = PPComm.get_recommended_config(16, 32)
        assert cfg_large_nvl.slot_unroll == 64
        assert cfg_large_nvl.nvl_ring_size == 4
        assert cfg_large_nvl.rdma_ring_size == 4

        # min_buffer_bytes sizing
        slot_unit = 16 * 1024
        for nlr in (4, 8, 16):
            for req in (0, 1 << 20, 8 << 20, 16 << 20, 20 << 20, 32 << 20, 64 << 20, 100 << 20):
                cfg = PPComm.get_recommended_config(nlr, 32, min_buffer_bytes=req)
                cap_nvl = cfg.nvl_ring_size * cfg.slot_unroll * slot_unit
                cap_rdma = cfg.rdma_ring_size * cfg.slot_unroll * slot_unit
                assert cap_nvl >= req, f"nvl cap {cap_nvl} < {req}"
                assert cap_rdma >= req, f"rdma cap {cap_rdma} < {req}"
                assert cfg.num_sms == 0

        for bad in (-1, True, "32MB"):
            try:
                PPComm.get_recommended_config(8, 16, min_buffer_bytes=bad)
                raise AssertionError(f"Expected ValueError for min_buffer_bytes={bad!r}")
            except ValueError:
                pass

        # Properties and methods check
        for prop_name in (
            "p2p_domain_size",
            "num_p2p_domains",
            "nccl_lsa_team_size",
            "slot_bytes",
            "ring_size",
            "inter_ring_size",
            "intra_buffer_bytes",
            "inter_buffer_bytes",
        ):
            assert isinstance(getattr(PPComm, prop_name), property), f"Missing property {prop_name}"
        for method_name in (
            "send",
            "recv",
            "isend",
            "irecv",
            "send_recv",
            "batch_isend_irecv",
            "plan_reshard",
            "compile_reshard",
            "reshard",
            "inter_backend_name",
        ):
            assert callable(getattr(PPComm, method_name)), f"Missing method {method_name}"

        # Reshard planner compatibility check
        src = reshard_mod.ParallelStrategy(pp=2, tp=2, start_rank=0)
        dst = reshard_mod.ParallelStrategy(pp=1, tp=4, start_rank=4)
        spec = reshard_mod.ParamReshardSpec(
            name="layer0.weight",
            global_shape=(64, 32),
            dtype="bfloat16",
            src_placements={"tp": reshard_mod.Shard(0)},
            dst_placements={"tp": reshard_mod.Shard(0)},
            src_pp_stage=0,
            dst_pp_stage=0,
        )
        plan = reshard_mod.plan_reshard(0, spec, src, dst, p2p_domain_size=4)
        assert plan.inter_domain_send_bytes > 0
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    print("[PASS] Python API checks: get_recommended_config(min_buffer_bytes), properties, methods, and reshard.py verified")


def main():
    test_static_no_nccl_p2p()
    test_cpp20_syntax()
    test_cpp20_onesided_ib_simulation()
    test_python_api()
    print("\nALL ONE-SIDED PPCOMM HOST TESTS PASSED!")


if __name__ == "__main__":
    main()
