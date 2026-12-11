#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side (pure-CPU) verification suite for PACE PPComm SM Path (TMA & ThreadCopy).

Verifies:
  1. Static & DeepJIT compliance:
     - Strict angle-bracket #include <...> across pace/include/pace_jit/pp/*.cuh
     - Acyclic include graph, zero .cu files, single extern "C" __global__ per kernel TU
     - TMA & ThreadCopy kernel primitives, fence rules, and C++/Python API plumbing
  2. C++20 syntax checks (clang++/g++) of pp_sm.cpp, ppcomm.cpp, pp_ib_backend.cpp,
     bindings.cpp, plus host-stub syntax verification of pp_common.cuh,
     pp_tma_kernel.cuh, and pp_thread_kernel.cuh.
  3. Python API checks for PPComm.get_recommended_config(num_sms=..., kernel_backend=...)
     and PPComm properties / runtime argument plumbing.
  4. Multi-SM intra-domain sub-slot ring simulation:
     - num_sms in {1, 4, 16, 32}, intra_ring in {1, 2, 4}, nbytes from 1 B to 256 MiB
       (including non-16B, non-32B, and exact one-sided boundary sizes)
     - Small tensor followed by large tensor with intra_ring=1 (inactive SM continuity)
     - Seamless backend switching (aligned TMA -> unaligned ThreadCopy -> aligned TMA)
  5. Bidirectional 1F1B batch_isend_irecv (nbytes >> intra_ring * slot_bytes) zero deadlock.
  6. Adversarial cyclic multi-peer graph & NVL72 RL resharding fan-out:
     - CTA-rotated peer ordering gives uniform load distribution across all peers
     - Multiple ops targeting the same peer preserve exact submission order
  7. Compiled C++20 multi-threaded simulation of SM inter-domain staging handoff
     directly against the real PPInterDomainIbEngine implementation (including
     p2p_domain_size=1, oversized streaming, and bidirectional multi-peer).
  8. Layout & SIGNAL_BYTES bounds verification across NVL2..NVL128 x 1..160 SMs.
"""

from __future__ import annotations

import collections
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

PACE_ROOT = Path(__file__).resolve().parents[2]
JIT_INCLUDE_ROOT = PACE_ROOT / "pace" / "include"
PACE_JIT_DIR = JIT_INCLUDE_ROOT / "pace_jit"
PP_JIT_DIR = PACE_JIT_DIR / "pp"
PP_CSRC_DIR = PACE_ROOT / "csrc" / "collective" / "pp"
PP_PY_DIR = PACE_ROOT / "pace" / "pp"

SIGNAL_BYTES = 4 * 1024 * 1024  # 4 MiB (matches gincomm.hpp)


def parse_deep_jit_include(line: str):
    """Mirror deep_jit::Parser::parse_include strictly."""
    s = line.lstrip(" \t\f\v")
    if not s.startswith("#"):
        return None
    s = s[1:].lstrip(" \t\f\v")
    if not s.startswith("include"):
        return None
    s = s[len("include") :].lstrip(" \t\f\v")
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


def test_static_and_deepjit_rules():
    expected_jit = {"pp_common.cuh", "pp_tma_kernel.cuh", "pp_thread_kernel.cuh"}
    assert PP_JIT_DIR.is_dir(), f"Missing {PP_JIT_DIR}"
    found_jit = {p.name for p in PP_JIT_DIR.glob("*.cuh")}
    assert expected_jit <= found_jit, f"Missing PP JIT headers: {expected_jit - found_jit}"

    # Zero .cu files in csrc/collective/pp/
    cu_files = list(PP_CSRC_DIR.rglob("*.cu"))
    assert not cu_files, f"Unexpected AOT .cu files: {cu_files}"

    # Strict angle-bracket includes & acyclic include graph for pp/*.cuh + tracked deps
    graph = {}
    to_visit = [PP_JIT_DIR / f for f in sorted(expected_jit)]
    seen = set()
    while to_visit:
        hdr = to_visit.pop()
        rel = hdr.relative_to(JIT_INCLUDE_ROOT).as_posix()
        if rel in seen:
            continue
        seen.add(rel)
        deps = []
        for lineno, line in enumerate(hdr.read_text(encoding="utf-8").splitlines(), 1):
            try:
                inc = parse_deep_jit_include(line)
            except AssertionError as exc:
                raise AssertionError(f"{rel}:{lineno}: {exc}") from exc
            if inc is not None and inc.startswith("pace_jit/"):
                target = JIT_INCLUDE_ROOT / inc
                assert target.is_file(), f"{rel}:{lineno}: missing tracked include <{inc}>"
                deps.append(inc)
                to_visit.append(target)
        graph[rel] = deps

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

    # Single extern "C" __global__ rule per kernel header
    global_pat = re.compile(r"\b__global__\b")
    extern_c_global_pat = re.compile(r'extern\s+"C"\s+__global__\s+void\b')

    def strip_comments(txt: str) -> str:
        txt = re.sub(r"//.*", "", txt)
        return re.sub(r"/\*.*?\*/", "", txt, flags=re.DOTALL)

    common_src = strip_comments((PP_JIT_DIR / "pp_common.cuh").read_text(encoding="utf-8"))
    assert len(global_pat.findall(common_src)) == 0, "pp_common.cuh must not define __global__"

    for fname, sym in (
        ("pp_tma_kernel.cuh", "pace_pp_tma_kernel"),
        ("pp_thread_kernel.cuh", "pace_pp_thread_kernel"),
    ):
        src = strip_comments((PP_JIT_DIR / fname).read_text(encoding="utf-8"))
        assert len(global_pat.findall(src)) == 1, f"{fname}: expected 1 __global__"
        assert len(extern_c_global_pat.findall(src)) == 1, f"{fname}: expected 1 extern \"C\" __global__ void"
        assert sym in src, f"{fname}: missing kernel symbol {sym}"

    # Verify key TMA, ThreadCopy, and GIN RDMA invariants
    tma_raw = (PP_JIT_DIR / "pp_tma_kernel.cuh").read_text(encoding="utf-8")
    assert "tma_ring_load_chunk" in tma_raw
    assert "tma_ring_store_chunk" in tma_raw
    assert "tma_ring_drain_and_fence" in tma_raw
    assert "kStoreDepth" in tma_raw
    assert "evict_first=*/true" in tma_raw
    assert "evict_first=*/false" not in tma_raw
    assert "gin.put(" in tma_raw
    assert "gin.signal(" in tma_raw
    assert "gin.flush(" in tma_raw
    assert "pp_gin_lock" in tma_raw
    assert "pp_gin_unlock" in tma_raw
    common_raw = (PP_JIT_DIR / "pp_common.cuh").read_text(encoding="utf-8")
    assert "pp_signal_complete" in tma_raw
    assert "st_release_sys_global" in common_raw
    assert "compute_inter_sm_slice" in common_raw
    assert "gin.readSignal(" in common_raw
    assert "kTaskGinSend" in common_raw
    assert "kTaskGinRecv" in common_raw

    thread_raw = (PP_JIT_DIR / "pp_thread_kernel.cuh").read_text(encoding="utf-8")
    assert "bar.sync" in thread_raw
    assert "float8" in thread_raw
    assert "int4" in thread_raw
    assert "__threadfence_system();" in thread_raw
    assert "kTaskSysScope" in thread_raw
    assert "gin.put(" in thread_raw
    assert "gin.signal(" in thread_raw
    assert "gin.flush(" in thread_raw

    # Verify zero ncclSend / ncclRecv calls in pp/
    call_pat = re.compile(r"\bnccl(?:Send|Recv)\s*\(")
    for root in (PP_CSRC_DIR, PP_PY_DIR, PP_JIT_DIR):
        for p in sorted(root.rglob("*")):
            if p.is_file():
                assert call_pat.search(p.read_text(encoding="utf-8")) is None, f"Forbidden ncclSend/Recv in {p}"

    # Verify setup.py, bindings.cpp, ppcomm.hpp, ppcomm.cpp, ppcomm.py plumbing
    setup_src = (PACE_ROOT / "setup.py").read_text(encoding="utf-8")
    assert "'csrc/collective/pp/pp_sm.cpp'" in setup_src

    bindings_src = (PACE_ROOT / "csrc" / "bindings.cpp").read_text(encoding="utf-8")
    assert 'pybind11::arg("num_sms") = 0' in bindings_src
    assert 'pybind11::arg("kernel_backend") = 0' in bindings_src
    assert 'def_property_readonly("num_sms", &pace::PPComm::num_sms)' in bindings_src
    assert 'def_property_readonly("kernel_backend_name", &pace::PPComm::kernel_backend_name)' in bindings_src

    ppcomm_cpp = (PP_CSRC_DIR / "ppcomm.cpp").read_text(encoding="utf-8")
    assert "comm.transport.gin_sigs = 0;" in ppcomm_cpp
    assert "comm.transport.gin_qps = 0;" in ppcomm_cpp
    assert "PACE_PP_SM_INTER_BACKEND" in ppcomm_cpp
    assert "PACE_PP_GIN_SMS" in ppcomm_cpp
    assert "comm.transport.gin_connection_full = true;" in ppcomm_cpp
    assert "comm.transport.gin_optional" in ppcomm_cpp
    assert "comm.transport.gin_active" in ppcomm_cpp
    assert '"gin_onesided"' in ppcomm_cpp
    assert '"ib_verbs_onesided"' in ppcomm_cpp
    assert '"0sm"' in ppcomm_cpp
    assert "resolve_kernel_backend" in ppcomm_cpp

    print("[PASS] Static & DeepJIT rules: angle-bracket includes, single __global__ per TU, TMA/ThreadCopy/GIN & API plumbing verified")


def _write_cpp_stubs(stub: Path):
    for sub in ("ATen/cuda", "c10/cuda", "torch", "pybind11", "nccl_device"):
        (stub / sub).mkdir(parents=True, exist_ok=True)

    (stub / "vector_types.h").write_text(
        "#pragma once\n"
        "struct int2 { int x, y; };\n"
        "struct int4 { int x, y, z, w; };\n"
        "struct float2 { float x, y; };\n"
        "struct float4 { float x, y, z, w; };\n"
        "inline float2 make_float2(float x, float y) { return {x, y}; }\n"
        "struct dim3 { unsigned int x, y, z; "
        "constexpr dim3(unsigned int vx=1, unsigned int vy=1, unsigned int vz=1) : x(vx), y(vy), z(vz) {} };\n"
    )
    (stub / "cuda_bf16.h").write_text(
        "#pragma once\n"
        "#include <vector_types.h>\n"
        "struct __nv_bfloat16 { unsigned short x; };\n"
        "struct __nv_bfloat162 { unsigned short x, y; };\n"
        "inline float2 __bfloat1622float2(__nv_bfloat162) { return {0.f, 0.f}; }\n"
        "inline __nv_bfloat162 __float22bfloat162_rn(float2) { return {0, 0}; }\n"
    )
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
        "enum { NCCL_GIN_CONNECTION_RAIL = 1, NCCL_GIN_CONNECTION_FULL = 2 };\n"
        "struct ncclDevComm { int ginSignalCount; unsigned int ginContextCount; };\n"
        "struct ncclDevCommRequirements {\n"
        "  size_t ginSignalCount; int ginContextCount; bool ginExclusiveContexts;\n"
        "  int ginQueueDepth; int ginConnectionType;\n"
        "};\n"
        "#define NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER {0, 0, false, 0, 0}\n"
        "ncclResult_t ncclDevCommCreate(ncclComm_t, const ncclDevCommRequirements*, ncclDevComm*);\n"
        "ncclResult_t ncclDevCommDestroy(ncclComm_t, const ncclDevComm*);\n"
    )
    (stub / "nccl_device" / "coop.h").write_text(
        "#pragma once\n"
        "struct ncclCoopThread {};\n"
    )
    (stub / "nccl_device" / "core.h").write_text(
        "#pragma once\n"
        "#include <nccl_device.h>\n"
        "struct ncclTeam {};\n"
        "inline ncclTeam ncclTeamWorld(const ncclDevComm&) { return {}; }\n"
    )
    (stub / "nccl_device" / "gin.h").write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#include <nccl_device/coop.h>\n"
        "#include <nccl_device/core.h>\n"
        "typedef uint32_t ncclGinSignal_t;\n"
        "struct ncclGin_SignalInc { ncclGinSignal_t signal; };\n"
        "struct ncclGin {\n"
        "  ncclGin(const ncclDevComm&, int) {}\n"
        "  template <typename RemoteAction>\n"
        "  void put(ncclTeam, int, ncclWindow_t, size_t, ncclWindow_t, size_t, size_t, RemoteAction) const {}\n"
        "  template <typename RemoteAction>\n"
        "  void signal(ncclTeam, int, RemoteAction) const {}\n"
        "  template <typename Coop>\n"
        "  void flush(Coop) const {}\n"
        "  uint64_t readSignal(ncclGinSignal_t) const { return 0ull; }\n"
        "};\n"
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

    with tempfile.TemporaryDirectory(prefix="pace_pp_sm_syntax_") as tmp:
        stub = Path(tmp)
        _write_cpp_stubs(stub)

        extra_args = []
        if sys.platform != "linux":
            shim_hdr = stub / "host_shim.h"
            shim_hdr.write_text('#pragma once\nextern "C" int pipe2(int pipefd[2], int flags);\n')
            extra_args = ["-include", str(shim_hdr)]

        for src_rel in (
            "csrc/collective/pp/pp_sm.cpp",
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

        # Also syntax-check the CUDA kernel headers under minimal CUDA-keyword macros
        # (non-PTX host parse verifies all struct layouts, template instantiations, and types).
        cuda_stub_hdr = stub / "cuda_kw_stub.hpp"
        cuda_stub_hdr.write_text(
            "#pragma once\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "#include <vector_types.h>\n"
            "#define __global__\n"
            "#define __device__\n"
            "#define __host__\n"
            "#define __forceinline__ inline\n"
            "#define __shared__ static\n"
            "#define __align__(n) alignas(n)\n"
            "#define __launch_bounds__(a, b)\n"
            "inline dim3 blockIdx{0,0,0}, threadIdx{0,0,0}, blockDim{128,1,1}, gridDim{1,1,1};\n"
            "inline void __syncthreads() {}\n"
            "inline void __syncwarp() {}\n"
            "inline void __threadfence_block() {}\n"
            "inline void __threadfence_system() {}\n"
            "inline int atomicCAS_block(int* p, int cmp, int val) { int old = *p; if (old == cmp) *p = val; return old; }\n"
            "inline int atomicExch_block(int* p, int val) { int old = *p; *p = val; return old; }\n"
            "template <typename T> inline T __shfl_xor_sync(uint32_t, T v, int) { return v; }\n"
            "inline size_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<size_t>(p); }\n"
        )
        # Check host/device struct compatibility between pp_sm.hpp and pp_common.cuh
        # by compiling a small TU that includes both (using a clean mem.cuh stub without inline PTX).
        fake_jit = stub / "fake_jit" / "pace_jit"
        (fake_jit / "pp").mkdir(parents=True, exist_ok=True)
        (fake_jit / "configs.cuh").write_text("#pragma once\n#include <cstddef>\n#include <cstdint>\n")
        (fake_jit / "math.cuh").write_text((PACE_JIT_DIR / "math.cuh").read_text(encoding="utf-8"))
        (fake_jit / "mem.cuh").write_text(
            "#pragma once\n"
            "#include <cstdint>\n"
            "#include <vector_types.h>\n"
            "struct float8 { float4 low, high; };\n"
            "inline uint64_t ld_acquire_sys_global(const uint64_t* p) { return *p; }\n"
            "inline void st_release_sys_global(const uint64_t*, uint64_t) {}\n"
            "inline uint32_t ld_acquire_cta(const uint32_t* p) { return *p; }\n"
            "inline void st_release_cta(const uint32_t*, uint32_t) {}\n"
            "inline uint32_t elect_one_sync() { return 1u; }\n"
            "template <typename T> inline T ld_nc_global(const T* p) { return *p; }\n"
            "template <typename T> inline void st_na_global(T* p, const T& v) { *p = v; }\n"
            "template <int Scope> inline void tma_store_gmem_fence() {}\n"
    "namespace pace_jit {\n"
            "template <int kStages> struct TmaRingMeta { uint64_t full[kStages]; uint64_t empty[kStages]; };\n"
            "template <int kStages> inline void tma_ring_init(TmaRingMeta<kStages>&) {}\n"
            "template <int kStages> inline void tma_ring_load_chunk(TmaRingMeta<kStages>&, void*, size_t, const void*, int, uint32_t, bool=true) {}\n"
            "template <int kStages, int M=1> inline void tma_ring_store_chunk(TmaRingMeta<kStages>&, const void*, size_t, void*, int, uint32_t, uint32_t, bool=true) {}\n"
            "template <bool S, int kStages, int M=1> inline void tma_ring_drain_and_fence(TmaRingMeta<kStages>&, uint32_t, uint32_t) {}\n"
    "template <bool S> inline void tma_ring_drain_and_fence() {}\n"
            "}\n"
        )
        for name in ("pp_common.cuh", "pp_tma_kernel.cuh", "pp_thread_kernel.cuh"):
            (fake_jit / "pp" / name).write_text((PP_JIT_DIR / name).read_text(encoding="utf-8"))

        # Check pp_common.cuh + pp_tma_kernel.cuh (with __CUDA_ARCH__=900)
        tma_tu = stub / "check_tma.cpp"
        tma_tu.write_text(
            '#include "cuda_kw_stub.hpp"\n'
            '#define __CUDA_ARCH__ 900\n'
            'constexpr int kNumLocalRanks = 72;\n'
            'constexpr int kIntraRing = 4;\n'
            'constexpr int kChunkBytes = 16384;\n'
            'constexpr int kStages = 6;\n'
            'constexpr bool kHasSend = true;\n'
            'constexpr bool kHasRecv = true;\n'
            'static uint8_t s_ring_buf_storage[2 * 6 * 16384];\n'
            '#define extern\n'
            '#include <pace_jit/pp/pp_tma_kernel.cuh>\n'
        )
        # Better: compile pp_tma_kernel.cuh with extern __shared__ replaced via a thin regex only for host syntax check
        for kernel_name, defines in (
            (
                "pp_tma_kernel.cuh",
                "constexpr int kNumLocalRanks = 72;\n"
                "constexpr int kIntraRing = 4;\n"
                "constexpr int kChunkBytes = 16384;\n"
                "constexpr int kStages = 6;\n"
                "constexpr bool kHasSend = true;\n"
                "constexpr bool kHasRecv = true;\n"
                "constexpr bool kUseGinInter = false;\n",
            ),
            (
                "pp_tma_kernel.cuh",
                "constexpr int kNumLocalRanks = 1;\n"
                "constexpr int kIntraRing = 2;\n"
                "constexpr int kChunkBytes = 16384;\n"
                "constexpr int kStages = 10;\n"
                "constexpr bool kHasSend = true;\n"
                "constexpr bool kHasRecv = false;\n"
                "constexpr bool kUseGinInter = true;\n",
            ),
            (
                "pp_tma_kernel.cuh",
                "constexpr int kNumLocalRanks = 8;\n"
                "constexpr int kIntraRing = 4;\n"
                "constexpr int kChunkBytes = 16384;\n"
                "constexpr int kStages = 6;\n"
                "constexpr bool kHasSend = true;\n"
                "constexpr bool kHasRecv = true;\n"
                "constexpr bool kUseGinInter = true;\n",
            ),
            (
                "pp_thread_kernel.cuh",
                "constexpr int kNumLocalRanks = 72;\n"
                "constexpr int kIntraRing = 4;\n"
                "constexpr bool kHasSend = true;\n"
                "constexpr bool kHasRecv = true;\n"
                "constexpr bool kAligned16 = true;\n"
                "constexpr bool kUseF8 = true;\n"
                "constexpr bool kUseGinInter = false;\n",
            ),
            (
                "pp_thread_kernel.cuh",
                "constexpr int kNumLocalRanks = 8;\n"
                "constexpr int kIntraRing = 1;\n"
                "constexpr bool kHasSend = false;\n"
                "constexpr bool kHasRecv = true;\n"
                "constexpr bool kAligned16 = false;\n"
                "constexpr bool kUseF8 = false;\n"
                "constexpr bool kUseGinInter = true;\n",
            ),
            (
                "pp_thread_kernel.cuh",
                "constexpr int kNumLocalRanks = 1;\n"
                "constexpr int kIntraRing = 4;\n"
                "constexpr bool kHasSend = true;\n"
                "constexpr bool kHasRecv = true;\n"
                "constexpr bool kAligned16 = false;\n"
                "constexpr bool kUseF8 = false;\n"
                "constexpr bool kUseGinInter = true;\n",
            ),
        ):
            src_txt = (PP_JIT_DIR / kernel_name).read_text(encoding="utf-8")
            src_txt = src_txt.replace("extern __shared__ __align__(128) uint8_t s_ring_buf[];", "static uint8_t s_ring_buf[1];")
            src_txt = re.sub(r'asm volatile\("bar\.sync[^;]+;\s*', "(void)0; // ", src_txt)
            tu_path = stub / f"check_{kernel_name}_{abs(hash(defines))}.cpp"
            tu_path.write_text(
                '#include "cuda_kw_stub.hpp"\n'
                "#define __CUDA_ARCH__ 900\n"
                + defines
                + src_txt
            )
            cmd = [
                cxx,
                "-std=c++20",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-Wno-unused-variable",
                f"-I{stub}",
                f"-I{stub / 'fake_jit'}",
                str(tu_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(
                    f"Kernel header syntax check failed for {kernel_name}:\n{res.stderr}"
                )

        # Verify byte-for-byte ABI parity between host pp_sm.hpp and device pp_common.cuh
        abi_tu = stub / "check_abi_parity.cpp"
        abi_tu.write_text(
            '#include <cstddef>\n'
            '#include "cuda_kw_stub.hpp"\n'
            '#include "collective/pp/pp_sm.hpp"\n'
            '#include <pace_jit/pp/pp_common.cuh>\n'
            'static_assert(sizeof(pace::PPBucketState) == sizeof(pace_jit::pp::PPBucketState));\n'
            'static_assert(sizeof(pace::PPIntraOp) == sizeof(pace_jit::pp::PPIntraOp));\n'
            'static_assert(sizeof(pace::PPIntraPeerBucket) == sizeof(pace_jit::pp::PPIntraPeerBucket));\n'
            'static_assert(sizeof(pace::PPGinOp) == sizeof(pace_jit::pp::PPGinOp));\n'
            'static_assert(sizeof(pace::PPGinPeerBucket) == sizeof(pace_jit::pp::PPGinPeerBucket));\n'
            'static_assert(sizeof(pace::PPGinInlineOp) == sizeof(pace_jit::pp::PPGinInlineOp));\n'
            'static_assert(sizeof(pace::PPBatchParams) == sizeof(pace_jit::pp::PPBatchParams));\n'
            'static_assert(offsetof(pace::PPBatchParams, dev_comm) == offsetof(pace_jit::pp::PPBatchParams, dev_comm));\n'
            'static_assert(offsetof(pace::PPBatchParams, gin_win) == offsetof(pace_jit::pp::PPBatchParams, gin_win));\n'
            'static_assert(offsetof(pace::PPBatchParams, gin_seq_buf) == offsetof(pace_jit::pp::PPBatchParams, gin_seq_buf));\n'
            'static_assert(offsetof(pace::PPBatchParams, inter_gin_sms) == offsetof(pace_jit::pp::PPBatchParams, inter_gin_sms));\n'
            'static_assert(offsetof(pace::PPBatchParams, inline_gin_send) == offsetof(pace_jit::pp::PPBatchParams, inline_gin_send));\n'
            'static_assert(offsetof(pace::PPBatchParams, use_inline_gin_recv) == offsetof(pace_jit::pp::PPBatchParams, use_inline_gin_recv));\n'
        )
        abi_res = subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-fsyntax-only",
                f"-I{stub}",
                f"-I{stub / 'fake_jit'}",
                f"-I{PACE_ROOT / 'csrc'}",
                str(abi_tu),
            ],
            capture_output=True,
            text=True,
        )
        if abi_res.returncode != 0:
            raise AssertionError(f"Host/Device ABI parity check failed:\n{abi_res.stderr}")

    print(f"[PASS] C++20 syntax & ABI parity check ({Path(cxx).name}) passed for pp_sm.cpp, ppcomm.cpp, pp_ib_backend.cpp, bindings.cpp, and all PP .cuh kernels (GIN=0 & GIN=1)")


def test_python_api_and_configs():
    # Load pace.utils and pace.pp.ppcomm with lightweight stubbed torch & pace_cpp
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = type("Tensor", (), {})
    fake_torch.Stream = type("Stream", (), {})
    fake_torch.dtype = type("dtype", (), {})
    fake_torch.uint8 = "uint8"
    fake_torch.cuda = types.SimpleNamespace(
        Stream=type("Stream", (), {}),
        current_device=lambda: 0,
        current_stream=lambda: None,
        synchronize=lambda: None,
    )
    fake_torch.distributed = types.ModuleType("torch.distributed")
    fake_torch.distributed.ProcessGroup = type("ProcessGroup", (), {})

    recorded_init_args = []

    class FakeCppPPComm:
        def __init__(self, *args):
            recorded_init_args.append(args)
            self.num_sms = args[10]
            self.kernel_backend_name = "0sm" if args[10] == 0 else ("tma" if args[11] != 2 else "thread")

        def connect(self, _):
            return 0

    fake_pace_cpp = types.ModuleType("pace_cpp")
    fake_pace_cpp.EventHandle = type("EventHandle", (), {})
    fake_pace_cpp.PPComm = FakeCppPPComm
    fake_pace_cpp.has_cached_comm = lambda _: True

    saved = {}
    for k in ("torch", "torch.distributed", "pace_cpp", "pace", "pace.utils", "pace.pp", "pace.pp.reshard", "pace.pp.ppcomm"):
        if k in sys.modules:
            saved[k] = sys.modules[k]
    try:
        sys.modules["torch"] = fake_torch
        sys.modules["torch.distributed"] = fake_torch.distributed
        sys.modules["pace_cpp"] = fake_pace_cpp

        pace_pkg = types.ModuleType("pace")
        pace_pkg.__path__ = [str(PACE_ROOT / "pace")]
        sys.modules["pace"] = pace_pkg

        pp_pkg = types.ModuleType("pace.pp")
        pp_pkg.__path__ = [str(PP_PY_DIR)]
        sys.modules["pace.pp"] = pp_pkg

        for mod_name, path in (
            ("pace.utils", PACE_ROOT / "pace" / "utils.py"),
            ("pace.pp.reshard", PP_PY_DIR / "reshard.py"),
            ("pace.pp.ppcomm", PP_PY_DIR / "ppcomm.py"),
        ):
            spec = importlib.util.spec_from_file_location(mod_name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)

        ppmod = sys.modules["pace.pp.ppcomm"]
        PPComm = ppmod.PPComm

        # 0-SM defaults preserved
        c0_8 = PPComm.get_recommended_config(8, 16)
        assert c0_8.num_sms == 0 and c0_8.slot_unroll == 128 and c0_8.nvl_ring_size == 4 and c0_8.rdma_ring_size == 4 and c0_8.kernel_backend == "auto"

        c0_72 = PPComm.get_recommended_config(72, 144)
        assert c0_72.num_sms == 0 and c0_72.slot_unroll == 64 and c0_72.nvl_ring_size == 4 and c0_72.rdma_ring_size == 4

        # SM single-node defaults (NVL8, NVL16, NVL36, NVL72)
        c_sn8 = PPComm.get_recommended_config(8, 8, num_sms=64, kernel_backend="tma")
        assert (c_sn8.slot_unroll, c_sn8.nvl_ring_size, c_sn8.rdma_ring_size) == (512, 4, 4)

        c_sn16 = PPComm.get_recommended_config(16, 16, num_sms=64, kernel_backend="tma")
        assert (c_sn16.slot_unroll, c_sn16.nvl_ring_size, c_sn16.rdma_ring_size) == (512, 4, 4)

        c_sn36 = PPComm.get_recommended_config(36, 36, num_sms=64, kernel_backend="tma")
        assert (c_sn36.slot_unroll, c_sn36.nvl_ring_size, c_sn36.rdma_ring_size) == (256, 4, 4)

        c_sn72 = PPComm.get_recommended_config(72, 72, num_sms=64, kernel_backend="tma")
        assert (c_sn72.slot_unroll, c_sn72.nvl_ring_size, c_sn72.rdma_ring_size) == (128, 4, 4)

        # SM multi-node defaults (Pure RDMA, Hybrid 2x4, Hybrid 2x8, Hybrid NVL72)
        c_rdma = PPComm.get_recommended_config(1, 8, num_sms=64, kernel_backend="tma")
        assert (c_rdma.slot_unroll, c_rdma.nvl_ring_size, c_rdma.rdma_ring_size) == (128, 4, 8)

        c_sm16 = PPComm.get_recommended_config(8, 16, num_sms=16, kernel_backend="tma")
        assert c_sm16.num_sms == 16 and c_sm16.slot_unroll == 256 and c_sm16.nvl_ring_size == 4 and c_sm16.rdma_ring_size == 8 and c_sm16.kernel_backend == "tma"

        c_sm32_72 = PPComm.get_recommended_config(72, 144, num_sms=32, kernel_backend="auto")
        assert c_sm32_72.num_sms == 32 and c_sm32_72.slot_unroll == 128 and c_sm32_72.nvl_ring_size == 4 and c_sm32_72.rdma_ring_size == 8

        c_sm_th = PPComm.get_recommended_config(4, 8, num_sms=8, kernel_backend="thread")
        assert c_sm_th.num_sms == 8 and c_sm_th.slot_unroll == 256 and c_sm_th.rdma_ring_size == 8 and c_sm_th.kernel_backend == "thread" and c_sm_th.kernel_backend_code() == 2

        # min_buffer_bytes override with num_sms > 0
        slot_unit = 16 * 1024
        for nlr, nr in ((1, 8), (16, 16), (8, 16)):
            for req in (1 << 20, 16 << 20, 64 << 20):
                cfg_mb = PPComm.get_recommended_config(nlr, nr, min_buffer_bytes=req, num_sms=64)
                assert cfg_mb.nvl_ring_size * cfg_mb.slot_unroll * slot_unit >= req
                assert cfg_mb.rdma_ring_size * cfg_mb.slot_unroll * slot_unit >= req

        # Validation
        for bad in (-1, True, "4"):
            try:
                PPComm.get_recommended_config(8, 8, num_sms=bad)
                raise AssertionError(f"Expected ValueError for num_sms={bad!r}")
            except ValueError:
                pass

        # Verify _build_runtime passes num_sms and kernel_backend_code into pace_cpp.PPComm
        fake_group = types.SimpleNamespace(rank=lambda: 0, size=lambda: 8)
        fake_torch.distributed.get_global_rank = lambda _g, i: i

        comm_sm = PPComm(fake_group, 8, config=c_sm_th)
        assert comm_sm.num_sms == 8
        assert comm_sm.kernel_backend_name == "thread"
        assert recorded_init_args[-1][10] == 8
        assert recorded_init_args[-1][11] == 2

        comm_0sm = PPComm(fake_group, 8, config=c0_8)
        assert comm_0sm.num_sms == 0
        assert comm_0sm.kernel_backend_name == "0sm"
        assert recorded_init_args[-1][10] == 0
        assert recorded_init_args[-1][11] == 0
    finally:
        for k in ("torch", "torch.distributed", "pace_cpp", "pace", "pace.utils", "pace.pp", "pace.pp.reshard", "pace.pp.ppcomm"):
            if k in saved:
                sys.modules[k] = saved[k]
            else:
                sys.modules.pop(k, None)

    print("[PASS] Python API checks: get_recommended_config(num_sms, kernel_backend), properties & runtime plumbing verified")


# ---------------------------------------------------------------------------
# Pure-Python faithful model of the SM device protocol (pp_common.cuh)
# ---------------------------------------------------------------------------

def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def get_work_range(works: int, workers: int, worker_id: int) -> tuple[int, int]:
    basic = works // workers
    rem = works - basic * workers
    start = basic * worker_id + (rem if worker_id > rem else worker_id)
    end = start + basic + (1 if worker_id < rem else 0)
    return start, end


def compute_sm_byte_range(nbytes: int, intra_active_sms: int, sm_id: int) -> tuple[int, int]:
    if nbytes == 0 or sm_id >= intra_active_sms:
        return 0, 0
    total_u32 = ceil_div(nbytes, 32)
    u_start, u_end = get_work_range(total_u32, intra_active_sms, sm_id)
    b_start = min(u_start * 32, nbytes)
    b_end = min(u_end * 32, nbytes)
    return b_start, b_end - b_start


def compute_pp_sm_layout_py(num_sms: int, nvl: int, slot_bytes: int) -> tuple[int, int, int]:
    sig_base = ((nvl * 8 + 63) // 64) * 64
    max_by_slot = max(1, slot_bytes // 16384)
    max_by_sig = (SIGNAL_BYTES - sig_base) // (nvl * 64)
    assert max_by_sig >= 1
    intra_active_sms = max(1, min(num_sms, max_by_slot, max_by_sig))
    sub_slot_bytes = (slot_bytes // intra_active_sms) & ~31
    assert sub_slot_bytes >= 16384
    return intra_active_sms, sub_slot_bytes, sig_base


class SimIntraCluster:
    """Faithful step-level simulator of the multi-SM intra-domain sub-slot ring protocol."""

    def __init__(self, nvl: int, intra_ring: int, slot_bytes: int, num_sms: int):
        self.nvl = nvl
        self.intra_ring = intra_ring
        self.slot_bytes = slot_bytes
        self.num_sms = num_sms
        self.intra_active_sms, self.sub_slot_bytes, self.sig_base = compute_pp_sm_layout_py(
            num_sms, nvl, slot_bytes
        )
        # Per-rank symmetric ring buffers: ring[dst][src][slot][sm] = bytearray(sub_slot_bytes)
        self.ring = [
            [
                [[bytearray(self.sub_slot_bytes) for _ in range(self.intra_active_sms)]
                 for _ in range(intra_ring)]
                for _ in range(nvl)
            ]
            for _ in range(nvl)
        ]
        # Per-rank signals: [rank][peer][sm]
        self.data_ready = [[[0] * self.intra_active_sms for _ in range(nvl)] for _ in range(nvl)]
        self.slot_ack = [[[0] * self.intra_active_sms for _ in range(nvl)] for _ in range(nvl)]
        self.send_seq = [[[0] * self.intra_active_sms for _ in range(nvl)] for _ in range(nvl)]
        self.recv_seq = [[[0] * self.intra_active_sms for _ in range(nvl)] for _ in range(nvl)]
        self.first_send_peer_by_sm: dict[int, int] = {}

    def _group_ops(self, ops):
        by_peer = collections.defaultdict(list)
        for peer, buf in ops:
            if len(buf) > 0:
                by_peer[peer].append(buf)
        buckets = []
        for peer in sorted(by_peer):
            buckets.append((peer, by_peer[peer]))
        return buckets

    def _make_send_gen(self, rank: int, sm_id: int, send_ops):
        buckets = self._group_ops(send_ops)
        n_b = len(buckets)
        if n_b == 0 or sm_id >= self.intra_active_sms:
            return
        state = []
        active = 0
        for b_idx, (peer, op_list) in enumerate(buckets):
            first_op = 0
            while first_op < len(op_list):
                _, sb = compute_sm_byte_range(len(op_list[first_op]), self.intra_active_sms, sm_id)
                if sb > 0:
                    break
                first_op += 1
            state.append([self.send_seq[rank][peer][sm_id], first_op, 0])
            if first_op < len(op_list):
                active += 1

        cursor = sm_id % n_b
        recorded_first = False
        while active > 0:
            progressed = False
            for step in range(n_b):
                b = (cursor + step) % n_b
                peer, op_list = buckets[b]
                seq, op_idx, chunk_idx = state[b]
                if op_idx >= len(op_list):
                    continue
                next_seq = seq + 1
                if next_seq > self.intra_ring:
                    if self.slot_ack[rank][peer][sm_id] < next_seq - self.intra_ring:
                        continue
                buf = op_list[op_idx]
                b_start, sm_bytes = compute_sm_byte_range(len(buf), self.intra_active_sms, sm_id)
                c_off = chunk_idx * self.sub_slot_bytes
                c_bytes = min(self.sub_slot_bytes, sm_bytes - c_off)
                slot = (next_seq - 1) % self.intra_ring

                if not recorded_first:
                    self.first_send_peer_by_sm[sm_id] = peer
                    recorded_first = True

                # Copy slice into peer's sub-slot and signal data_ready
                self.ring[peer][rank][slot][sm_id][:c_bytes] = buf[b_start + c_off : b_start + c_off + c_bytes]
                self.data_ready[peer][rank][sm_id] = next_seq

                state[b][0] = next_seq
                if c_off + c_bytes < sm_bytes:
                    state[b][2] = chunk_idx + 1
                else:
                    nxt = op_idx + 1
                    while nxt < len(op_list):
                        _, sb = compute_sm_byte_range(len(op_list[nxt]), self.intra_active_sms, sm_id)
                        if sb > 0:
                            break
                        nxt += 1
                    state[b][1] = nxt
                    state[b][2] = 0
                    if nxt >= len(op_list):
                        self.send_seq[rank][peer][sm_id] = next_seq
                        active -= 1
                cursor = (b + 1) % n_b
                progressed = True
                break
            yield progressed

    def _make_recv_gen(self, rank: int, sm_id: int, recv_ops):
        buckets = self._group_ops(recv_ops)
        n_b = len(buckets)
        if n_b == 0 or sm_id >= self.intra_active_sms:
            return
        state = []
        active = 0
        for b_idx, (peer, op_list) in enumerate(buckets):
            first_op = 0
            while first_op < len(op_list):
                _, sb = compute_sm_byte_range(len(op_list[first_op]), self.intra_active_sms, sm_id)
                if sb > 0:
                    break
                first_op += 1
            state.append([self.recv_seq[rank][peer][sm_id], first_op, 0])
            if first_op < len(op_list):
                active += 1

        cursor = sm_id % n_b
        while active > 0:
            progressed = False
            for step in range(n_b):
                b = (cursor + step) % n_b
                peer, op_list = buckets[b]
                seq, op_idx, chunk_idx = state[b]
                if op_idx >= len(op_list):
                    continue
                next_seq = seq + 1
                if self.data_ready[rank][peer][sm_id] < next_seq:
                    continue
                buf = op_list[op_idx]
                b_start, sm_bytes = compute_sm_byte_range(len(buf), self.intra_active_sms, sm_id)
                c_off = chunk_idx * self.sub_slot_bytes
                c_bytes = min(self.sub_slot_bytes, sm_bytes - c_off)
                slot = (next_seq - 1) % self.intra_ring

                buf[b_start + c_off : b_start + c_off + c_bytes] = self.ring[rank][peer][slot][sm_id][:c_bytes]
                self.slot_ack[peer][rank][sm_id] = next_seq

                state[b][0] = next_seq
                if c_off + c_bytes < sm_bytes:
                    state[b][2] = chunk_idx + 1
                else:
                    nxt = op_idx + 1
                    while nxt < len(op_list):
                        _, sb = compute_sm_byte_range(len(op_list[nxt]), self.intra_active_sms, sm_id)
                        if sb > 0:
                            break
                        nxt += 1
                    state[b][1] = nxt
                    state[b][2] = 0
                    if nxt >= len(op_list):
                        self.recv_seq[rank][peer][sm_id] = next_seq
                        active -= 1
                cursor = (b + 1) % n_b
                progressed = True
                break
            yield progressed

    def run_concurrent(self, per_rank_sends, per_rank_recvs, max_idle_rounds=4):
        """Interleave independent Send warps and Recv warps across all ranks & SMs."""
        tasks = []
        for r in range(self.nvl):
            for sm in range(self.intra_active_sms):
                if per_rank_sends.get(r):
                    tasks.append(self._make_send_gen(r, sm, per_rank_sends[r]))
                if per_rank_recvs.get(r):
                    tasks.append(self._make_recv_gen(r, sm, per_rank_recvs[r]))

        rng = random.Random(42)
        idle_rounds = 0
        while tasks:
            rng.shuffle(tasks)
            any_progress = False
            remaining = []
            for gen in tasks:
                try:
                    progressed = next(gen)
                    if progressed:
                        any_progress = True
                    remaining.append(gen)
                except StopIteration:
                    any_progress = True
            tasks = remaining
            if tasks:
                if any_progress:
                    idle_rounds = 0
                else:
                    idle_rounds += 1
                    if idle_rounds > max_idle_rounds:
                        raise AssertionError("DEADLOCK DETECTED in multi-SM intra-domain protocol!")


def test_sim1_intra_subslot_ring():
    rng = random.Random(1234)
    for num_sms in (1, 4, 16, 32):
        for intra_ring in (1, 2, 4):
            slot_bytes = 512 * 1024 if num_sms <= 16 else 1024 * 1024
            sim = SimIntraCluster(nvl=2, intra_ring=intra_ring, slot_bytes=slot_bytes, num_sms=num_sms)
            one_sided_cap = intra_ring * sim.intra_active_sms * sim.sub_slot_bytes

            # Test sizes from 1 B up to > 2x one_sided_cap (including non-16B, non-32B, tiny -> large with R=1)
            sizes = [
                1, 3, 15, 16, 31, 32, 48, 64, 128, 1023, 16384,
                sim.sub_slot_bytes + 17,
                one_sided_cap,            # exact one-sided boundary
                one_sided_cap + 12345,    # streaming with backpressure
                one_sided_cap * 2 + 4096,
            ]
            for nbytes in sizes:
                payload = rng.randbytes(nbytes)
                recv_buf = bytearray(nbytes)

                # Verify true one-sided send when nbytes <= one_sided_cap:
                # run sender ALONE to completion BEFORE receiver starts!
                if nbytes <= one_sided_cap:
                    sim.run_concurrent({0: [(1, payload)]}, {})
                    sim.run_concurrent({}, {1: [(0, recv_buf)]})
                else:
                    sim.run_concurrent({0: [(1, payload)]}, {1: [(0, recv_buf)]})
                assert bytes(recv_buf) == payload, (
                    f"Payload mismatch: num_sms={num_sms}, ring={intra_ring}, nbytes={nbytes}"
                )

    # Also verify large 256 MiB logical partitioning (index/chunk math without allocating 256 MiB)
    for num_sms in (1, 4, 16, 32):
        intra_active, sub_slot, _ = compute_pp_sm_layout_py(num_sms, 8, 1024 * 1024)
        nbytes = 256 * 1024 * 1024
        covered = 0
        prev_end = 0
        for sm in range(intra_active):
            bs, sb = compute_sm_byte_range(nbytes, intra_active, sm)
            assert bs == prev_end
            assert (bs % 32) == 0 and (sb % 32) == 0
            covered += sb
            prev_end = bs + sb
        assert covered == nbytes

    print("[PASS] Sim 1: Multi-SM intra sub-slot ring (1..32 SMs, ring 1..4, 1 B..256 MiB, one-sided & tiny->large R=1) verified")


def test_sim2_bidirectional_1f1b():
    rng = random.Random(2026)
    for num_sms in (1, 4, 16):
        for intra_ring in (1, 2, 4):
            slot_bytes = 256 * 1024
            sim = SimIntraCluster(nvl=4, intra_ring=intra_ring, slot_bytes=slot_bytes, num_sms=num_sms)
            # nbytes >> intra_ring * slot_bytes (4x..16x ring capacity)
            nbytes = 4 * 1024 * 1024 + 777
            sends = {}
            recvs = {}
            expected = {}
            # Bidirectional pipeline ring: rank r sends to (r+1)%4 and (r-1)%4 simultaneously
            for r in range(4):
                nxt = (r + 1) % 4
                prv = (r - 1) % 4
                p_fwd = rng.randbytes(nbytes)
                p_bwd = rng.randbytes(nbytes)
                sends[r] = [(nxt, p_fwd), (prv, p_bwd)]
                expected[(r, nxt)] = p_fwd
                expected[(r, prv)] = p_bwd
            recv_store = {}
            for r in range(4):
                nxt = (r + 1) % 4
                prv = (r - 1) % 4
                buf_from_prv = bytearray(nbytes)
                buf_from_nxt = bytearray(nbytes)
                recvs[r] = [(prv, buf_from_prv), (nxt, buf_from_nxt)]
                recv_store[(prv, r)] = buf_from_prv
                recv_store[(nxt, r)] = buf_from_nxt

            sim.run_concurrent(sends, recvs)
            for key, exp in expected.items():
                assert bytes(recv_store[key]) == exp, f"1F1B mismatch for edge {key}"

    print("[PASS] Sim 2: Bidirectional 1F1B (nbytes >> intra_ring * slot_bytes, num_sms in {1,4,16}, ring in {1,2,4}) zero deadlock & bit-exact")


def test_sim3_adversarial_cycle_and_nvl72_reshard():
    rng = random.Random(9001)

    # (a) Adversarial 4-rank cyclic wait graph with num_sms=1, intra_ring=1, nbytes >> slot_bytes
    sim_cyc = SimIntraCluster(nvl=4, intra_ring=1, slot_bytes=64 * 1024, num_sms=1)
    nbytes = 512 * 1024
    p01, p02 = rng.randbytes(nbytes), rng.randbytes(nbytes)
    p32, p31 = rng.randbytes(nbytes), rng.randbytes(nbytes)
    r13, r10 = bytearray(nbytes), bytearray(nbytes)
    r20, r23 = bytearray(nbytes), bytearray(nbytes)
    sim_cyc.run_concurrent(
        per_rank_sends={0: [(1, p01), (2, p02)], 3: [(2, p32), (1, p31)]},
        per_rank_recvs={1: [(3, r13), (0, r10)], 2: [(0, r20), (3, r23)]},
    )
    assert bytes(r10) == p01 and bytes(r20) == p02 and bytes(r13) == p31 and bytes(r23) == p32

    # (b) NVL72 RL resharding fan-out to 16 distinct peers + multiple ops to the SAME peer!
    sim_72 = SimIntraCluster(nvl=72, intra_ring=2, slot_bytes=512 * 1024, num_sms=32)
    assert sim_72.intra_active_sms == 32
    assert sim_72.sub_slot_bytes == 16384

    target_peers = [4 + i * 4 for i in range(16)]  # 16 peers across NVL72
    sends_0 = []
    recvs_map = {}
    expected_multi = {}
    for idx, p in enumerate(target_peers):
        # First op to every peer
        d1 = rng.randbytes(24 * 1024 + idx * 16)
        r1 = bytearray(len(d1))
        sends_0.append((p, d1))
        recvs_map[p] = [(0, r1)]
        expected_multi[(p, 0)] = (d1, r1)
    # Append 2nd and 3rd ops targeting the SAME peers (0th and 5th targets) out-of-band in submission list
    for dup_peer in (target_peers[0], target_peers[5], target_peers[15]):
        d2 = rng.randbytes(40 * 1024 + 37)
        d3 = rng.randbytes(19 * 1024 + 11)
        r2 = bytearray(len(d2))
        r3 = bytearray(len(d3))
        sends_0.append((dup_peer, d2))
        sends_0.append((dup_peer, d3))
        recvs_map[dup_peer].append((0, r2))
        recvs_map[dup_peer].append((0, r3))
        expected_multi[(dup_peer, 1)] = (d2, r2)
        expected_multi[(dup_peer, 2)] = (d3, r3)

    sim_72.run_concurrent({0: sends_0}, recvs_map)

    # Verify exact per-peer ordering & byte equality
    for key, (exp, got) in expected_multi.items():
        assert bytes(got) == exp, f"NVL72 reshard mismatch for {key}"

    # Verify CTA-rotated uniform distribution: 32 SMs across 16 peers -> EVERY peer gets exactly 2 SMs in wave 0!
    counts = collections.Counter(sim_72.first_send_peer_by_sm.values())
    assert len(counts) == 16, f"Expected all 16 peers hit in wave 0, got {len(counts)}"
    assert min(counts.values()) == 2 and max(counts.values()) == 2, f"Non-uniform fan-out: {counts}"

    print("[PASS] Sim 3: Adversarial cyclic graph zero-deadlock + NVL72 16-peer RL resharding uniform fan-out & per-peer ordering verified")


def test_sim4_layout_and_signal_bounds():
    for nvl in (1, 2, 4, 8, 16, 32, 72, 128):
        for unroll in (1, 4, 16, 32, 64, 128):
            slot_bytes = unroll * 16384
            for num_sms in (1, 4, 16, 24, 32, 64, 132, 160):
                active_sms, sub_slot, sig_base = compute_pp_sm_layout_py(num_sms, nvl, slot_bytes)
                assert 1 <= active_sms <= num_sms
                assert sub_slot >= 16384
                assert (sub_slot % 32) == 0
                assert active_sms * sub_slot <= slot_bytes
                assert sig_base + nvl * active_sms * 64 <= SIGNAL_BYTES

    print("[PASS] Sim 4: compute_pp_sm_layout & SIGNAL_BYTES bounds verified across NVL1..NVL128 x 1..160 SMs")


# Compiled C++20 multi-threaded test driving the REAL PPInterDomainIbEngine
# with simulated SM CTA workers executing the exact PPInterSendSlotBucket /
# PPInterRecvPeerBucket protocol from pp_sm.cpp & pp_common.cuh!
_INTER_SM_SIM_CPP = r"""
#include "collective/pp/pp_ib_backend.hpp"
#include "runtime/ib_verbs_transport.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

using namespace pace;

namespace {

struct MockWorld {
    int num_ranks = 0;
    int nvl = 0;
    int inter_ring = 0;
    int send_ring_depth = 0;
    size_t slot_bytes = 0;
    size_t inter_recv_base = 0;
    size_t inter_send_base = 0;

    std::vector<std::vector<uint8_t>> gpu_mem;
    std::vector<std::vector<uint64_t>> signals;
    std::vector<std::mutex> sig_mu;
    std::vector<std::mutex> mem_mu;

    MockWorld(int nr, int nl, int ir, int srd, size_t sb)
        : num_ranks(nr), nvl(nl), inter_ring(ir), send_ring_depth(srd), slot_bytes(sb),
          gpu_mem(nr), signals(nr), sig_mu(nr), mem_mu(nr) {
        const int inter_peers = nr - nl;
        inter_recv_base = 0;
        inter_send_base = static_cast<size_t>(inter_peers) * static_cast<size_t>(ir) * sb;
        const size_t total_mem = inter_send_base + static_cast<size_t>(srd) * sb;
        const size_t total_sigs = 2 * static_cast<size_t>(inter_peers) * static_cast<size_t>(ir);
        for (int r = 0; r < nr; ++r) {
            gpu_mem[r].assign(total_mem, 0);
            signals[r].assign(total_sigs, 0);
        }
    }
};

class MockRdmaTransport : public RdmaTransportInterface {
public:
    MockRdmaTransport(MockWorld* w, int my_rank, int qps = 2)
        : world_(w), rank_(my_rank), qps_(qps) {}

    bool post_rdma_write(
        int peer_rank, size_t local_offset, size_t remote_offset, size_t length,
        uint64_t wr_id, bool signaled, int /*qp_idx*/) override {
        if (length > 0) {
            std::vector<uint8_t> tmp(length);
            {
                std::lock_guard<std::mutex> g(world_->mem_mu[rank_]);
                std::memcpy(tmp.data(), world_->gpu_mem[rank_].data() + local_offset, length);
            }
            {
                std::lock_guard<std::mutex> g(world_->mem_mu[peer_rank]);
                std::memcpy(world_->gpu_mem[peer_rank].data() + remote_offset, tmp.data(), length);
            }
        }
        if (signaled) {
            std::lock_guard<std::mutex> g(cq_mu_);
            send_cq_.push_back(wr_id);
        }
        return true;
    }

    bool post_rdma_write_atomic_fa(
        int peer_rank, size_t local_offset, size_t remote_offset, size_t length,
        size_t remote_sig_idx, uint64_t add_val, uint64_t wr_id, bool signaled, int /*qp_idx*/) override {
        if (length > 0) {
            std::vector<uint8_t> tmp(length);
            {
                std::lock_guard<std::mutex> g(world_->mem_mu[rank_]);
                std::memcpy(tmp.data(), world_->gpu_mem[rank_].data() + local_offset, length);
            }
            {
                std::lock_guard<std::mutex> g(world_->mem_mu[peer_rank]);
                std::memcpy(world_->gpu_mem[peer_rank].data() + remote_offset, tmp.data(), length);
            }
        }
        {
            std::lock_guard<std::mutex> g(world_->sig_mu[peer_rank]);
            world_->signals[peer_rank][remote_sig_idx] += add_val;
        }
        if (signaled) {
            std::lock_guard<std::mutex> g(cq_mu_);
            send_cq_.push_back(wr_id);
        }
        return true;
    }

    bool post_atomic_fa(
        int peer_rank, size_t remote_sig_idx, uint64_t add_val,
        uint64_t wr_id, bool signaled, int /*qp_idx*/) override {
        {
            std::lock_guard<std::mutex> g(world_->sig_mu[peer_rank]);
            world_->signals[peer_rank][remote_sig_idx] += add_val;
        }
        if (signaled) {
            std::lock_guard<std::mutex> g(cq_mu_);
            send_cq_.push_back(wr_id);
        }
        return true;
    }

    uint64_t read_signal(size_t sig_idx) const override {
        std::lock_guard<std::mutex> g(world_->sig_mu[rank_]);
        return world_->signals[rank_][sig_idx];
    }

    int poll_send_cq(uint64_t* wr_ids, int max_entries) override {
        std::lock_guard<std::mutex> g(cq_mu_);
        int n = 0;
        while (n < max_entries && !send_cq_.empty()) {
            wr_ids[n++] = send_cq_.front();
            send_cq_.pop_front();
        }
        return n;
    }

    int sq_available(int /*peer_rank*/, int /*qp_idx*/) const override { return 128; }
    int num_qps_per_peer() const override { return qps_; }
    void flush_gpu_recv(size_t /*offset*/) override {}
    std::string nic_local_cpulist() const override { return ""; }

private:
    MockWorld* world_;
    int rank_;
    int qps_;
    std::mutex cq_mu_;
    std::deque<uint64_t> send_cq_;
};

struct SimInterSendChunk {
    const uint8_t* user_src;
    size_t stage_off;
    uint64_t* freed_flag;
    uint64_t* staged_flag;
    uint64_t stage_round;
    size_t chunk_bytes;
    size_t local_slot;
};

struct SimInterRecvChunk {
    size_t stage_off;
    uint8_t* user_dst;
    uint64_t* ready_flag;
    uint64_t* acked_flag;
    uint64_t recv_seq;
    size_t chunk_bytes;
};

struct RankSmInterState {
    int rank;
    MockWorld* world;
    std::unique_ptr<PPInterDomainIbEngine> engine;
    std::vector<uint64_t> inter_send_seq;
    std::vector<uint64_t> inter_recv_seq;
    uint64_t local_send_cursor = 0;

    void run_sm_batch(
        const std::vector<std::pair<int, const std::vector<uint8_t>*>>& sends,
        const std::vector<std::pair<int, std::vector<uint8_t>*>>& recvs,
        int num_sms)
    {
        const int nvl = world->nvl;
        const int num_inter = world->num_ranks - nvl;

        // Build inter send chunks grouped per local_slot (owner_sm = local_slot % num_sms)
        std::vector<std::vector<SimInterSendChunk>> per_slot(world->send_ring_depth);
        std::vector<PPInterTxDesc> tx_batch;
        if (!sends.empty()) {
            std::vector<std::deque<std::pair<const uint8_t*, size_t>>> queues(num_inter);
            std::vector<int> active;
            for (const auto& [dst, vec] : sends) {
                if (vec->empty()) continue;
                int dense = dense_inter_peer_idx(dst, rank, nvl);
                if (queues[dense].empty()) active.push_back(dense);
                queues[dense].push_back({vec->data(), vec->size()});
            }
            std::sort(active.begin(), active.end());
            bool progress = true;
            while (progress) {
                progress = false;
                for (int dense : active) {
                    auto& q = queues[dense];
                    if (q.empty()) continue;
                    progress = true;
                    auto& cur = q.front();
                    size_t chunk = std::min(cur.second, world->slot_bytes);
                    uint64_t send_seq = ++inter_send_seq[dense];
                    size_t remote_slot = (send_seq - 1) % world->inter_ring;
                    uint64_t ticket = ++local_send_cursor;
                    size_t local_slot = (ticket - 1) % world->send_ring_depth;
                    uint64_t stage_round = (ticket - 1) / world->send_ring_depth + 1;

                    per_slot[local_slot].push_back(SimInterSendChunk{
                        cur.first,
                        world->inter_send_base + local_slot * world->slot_bytes,
                        engine->host_host_send_freed(local_slot),
                        engine->host_gpu_send_staged(local_slot),
                        stage_round,
                        chunk,
                        local_slot,
                    });
                    tx_batch.push_back(PPInterTxDesc{
                        inter_peer_world_rank(dense, rank, nvl),
                        dense, remote_slot, send_seq, local_slot, stage_round, chunk,
                    });
                    cur.first += chunk;
                    cur.second -= chunk;
                    if (cur.second == 0) q.pop_front();
                }
            }
        }

        // Build inter recv chunks grouped per dense_src (owner_sm = active_idx % num_sms)
        std::vector<std::vector<SimInterRecvChunk>> per_peer_recv;
        std::vector<int> recv_owner_sm;
        if (!recvs.empty()) {
            std::vector<std::vector<std::pair<uint8_t*, size_t>>> by_peer(num_inter);
            std::vector<int> active;
            for (const auto& [src, vec] : recvs) {
                if (vec->empty()) continue;
                int dense = dense_inter_peer_idx(src, rank, nvl);
                if (by_peer[dense].empty()) active.push_back(dense);
                by_peer[dense].push_back({vec->data(), vec->size()});
            }
            std::sort(active.begin(), active.end());
            for (size_t idx = 0; idx < active.size(); ++idx) {
                int dense = active[idx];
                std::vector<SimInterRecvChunk> chunks;
                for (auto cur : by_peer[dense]) {
                    while (cur.second > 0) {
                        size_t chunk = std::min(cur.second, world->slot_bytes);
                        uint64_t recv_seq = ++inter_recv_seq[dense];
                        size_t slot = (recv_seq - 1) % world->inter_ring;
                        chunks.push_back(SimInterRecvChunk{
                            world->inter_recv_base + (static_cast<size_t>(dense) * world->inter_ring + slot) * world->slot_bytes,
                            cur.first,
                            engine->host_host_recv_ready(dense),
                            engine->host_gpu_recv_acked(dense),
                            recv_seq,
                            chunk,
                        });
                        cur.first += chunk;
                        cur.second -= chunk;
                    }
                }
                per_peer_recv.push_back(std::move(chunks));
                recv_owner_sm.push_back(static_cast<int>(idx % num_sms));
            }
        }

        if (!tx_batch.empty()) {
            engine->enqueue_tx_batch(tx_batch);
        }
        if (!per_peer_recv.empty()) {
            engine->notify_work();
        }

        // Launch simulated SM CTA threads (each CTA runs independent Send warp & Recv warp!)
        std::vector<std::thread> cta_threads;
        for (int sm = 0; sm < num_sms; ++sm) {
            // Send warp thread for CTA sm
            cta_threads.emplace_back([&, sm]() {
                std::vector<size_t> owned_slots;
                std::vector<size_t> cursors;
                for (int s = 0; s < world->send_ring_depth; ++s) {
                    if ((s % num_sms) == sm && !per_slot[s].empty()) {
                        owned_slots.push_back(static_cast<size_t>(s));
                        cursors.push_back(0);
                    }
                }
                size_t rem = owned_slots.size();
                size_t rr = 0;
                while (rem > 0) {
                    bool did = false;
                    for (size_t k = 0; k < owned_slots.size(); ++k) {
                        size_t idx = (rr + k) % owned_slots.size();
                        size_t s = owned_slots[idx];
                        if (cursors[idx] >= per_slot[s].size()) continue;
                        const auto& c = per_slot[s][cursors[idx]];
                        if (c.stage_round > 1) {
                            if (__atomic_load_n(c.freed_flag, __ATOMIC_ACQUIRE) < c.stage_round - 1) {
                                continue;
                            }
                        }
                        {
                            std::lock_guard<std::mutex> g(world->mem_mu[rank]);
                            std::memcpy(world->gpu_mem[rank].data() + c.stage_off, c.user_src, c.chunk_bytes);
                        }
                        __atomic_store_n(c.staged_flag, c.stage_round, __ATOMIC_RELEASE);
                        cursors[idx]++;
                        if (cursors[idx] >= per_slot[s].size()) --rem;
                        rr = (idx + 1) % owned_slots.size();
                        did = true;
                        break;
                    }
                    if (!did) std::this_thread::yield();
                }
            });

            // Recv warp thread for CTA sm
            cta_threads.emplace_back([&, sm]() {
                std::vector<size_t> owned_peers;
                std::vector<size_t> cursors;
                for (size_t b = 0; b < per_peer_recv.size(); ++b) {
                    if (recv_owner_sm[b] == sm && !per_peer_recv[b].empty()) {
                        owned_peers.push_back(b);
                        cursors.push_back(0);
                    }
                }
                size_t rem = owned_peers.size();
                size_t rr = 0;
                while (rem > 0) {
                    bool did = false;
                    for (size_t k = 0; k < owned_peers.size(); ++k) {
                        size_t idx = (rr + k) % owned_peers.size();
                        size_t b = owned_peers[idx];
                        if (cursors[idx] >= per_peer_recv[b].size()) continue;
                        const auto& c = per_peer_recv[b][cursors[idx]];
                        if (__atomic_load_n(c.ready_flag, __ATOMIC_ACQUIRE) < c.recv_seq) {
                            continue;
                        }
                        {
                            std::lock_guard<std::mutex> g(world->mem_mu[rank]);
                            std::memcpy(c.user_dst, world->gpu_mem[rank].data() + c.stage_off, c.chunk_bytes);
                        }
                        __atomic_store_n(c.acked_flag, c.recv_seq, __ATOMIC_RELEASE);
                        cursors[idx]++;
                        if (cursors[idx] >= per_peer_recv[b].size()) --rem;
                        rr = (idx + 1) % owned_peers.size();
                        did = true;
                        break;
                    }
                    if (!did) std::this_thread::yield();
                }
            });
        }
        for (auto& t : cta_threads) t.join();
    }
};

void run_inter_sm_scenario(int num_ranks, int nvl, int inter_ring, int send_ring_depth, size_t slot_bytes, int num_sms) {
    MockWorld world(num_ranks, nvl, inter_ring, send_ring_depth, slot_bytes);
    std::vector<std::unique_ptr<RankSmInterState>> ranks(num_ranks);
    for (int r = 0; r < num_ranks; ++r) {
        PPInterConfig cfg;
        cfg.my_rank = r;
        cfg.num_ranks = num_ranks;
        cfg.nvl_local_ranks = nvl;
        cfg.inter_ring = inter_ring;
        cfg.send_ring_depth = send_ring_depth;
        cfg.slot_bytes = slot_bytes;
        cfg.inter_recv_base = world.inter_recv_base;
        cfg.inter_send_base = world.inter_send_base;
        auto tr = std::make_shared<MockRdmaTransport>(&world, r, 2);
        auto eng = std::make_unique<PPInterDomainIbEngine>(cfg, tr);
        assert(eng->start());
        auto st = std::make_unique<RankSmInterState>();
        st->rank = r;
        st->world = &world;
        st->engine = std::move(eng);
        st->inter_send_seq.assign(num_ranks - nvl, 0);
        st->inter_recv_seq.assign(num_ranks - nvl, 0);
        ranks[r] = std::move(st);
    }

    // 1. One-sided inter-domain send (fits in inter_ring * slot_bytes) completes BEFORE recv starts!
    const int peer0 = nvl;  // first rank in domain 1
    std::vector<uint8_t> one_sided_data(inter_ring * slot_bytes);
    for (size_t i = 0; i < one_sided_data.size(); ++i) one_sided_data[i] = static_cast<uint8_t>((i * 31 + 7) & 0xFF);
    ranks[0]->run_sm_batch({{peer0, &one_sided_data}}, {}, num_sms);
    ranks[0]->engine->drain();
    std::vector<uint8_t> one_sided_out(one_sided_data.size(), 0);
    ranks[peer0]->run_sm_batch({}, {{0, &one_sided_out}}, num_sms);
    assert(one_sided_out == one_sided_data);

    // 2. Full bidirectional all-to-all across ALL inter-domain peers with oversized streaming (10 slots > inter_ring & send_ring_depth!)
    const size_t stream_bytes = slot_bytes * 10 + 137;
    std::vector<std::vector<std::vector<uint8_t>>> tx_bufs(num_ranks, std::vector<std::vector<uint8_t>>(num_ranks));
    std::vector<std::vector<std::vector<uint8_t>>> rx_bufs(num_ranks, std::vector<std::vector<uint8_t>>(num_ranks));
    for (int s = 0; s < num_ranks; ++s) {
        for (int d = 0; d < num_ranks; ++d) {
            if ((s / nvl) == (d / nvl)) continue;
            tx_bufs[s][d].resize(stream_bytes);
            rx_bufs[d][s].assign(stream_bytes, 0);
            for (size_t i = 0; i < stream_bytes; ++i) {
                tx_bufs[s][d][i] = static_cast<uint8_t>((s * 53 + d * 17 + i * 13) & 0xFF);
            }
        }
    }

    std::vector<std::thread> rank_threads;
    for (int r = 0; r < num_ranks; ++r) {
        rank_threads.emplace_back([&, r]() {
            std::vector<std::pair<int, const std::vector<uint8_t>*>> s_ops;
            std::vector<std::pair<int, std::vector<uint8_t>*>> r_ops;
            for (int p = 0; p < num_ranks; ++p) {
                if ((p / nvl) == (r / nvl)) continue;
                s_ops.push_back({p, &tx_bufs[r][p]});
                r_ops.push_back({p, &rx_bufs[r][p]});
            }
            ranks[r]->run_sm_batch(s_ops, r_ops, num_sms);
        });
    }
    for (auto& t : rank_threads) t.join();
    for (int r = 0; r < num_ranks; ++r) {
        ranks[r]->engine->drain();
        assert(!ranks[r]->engine->has_error());
    }
    for (int s = 0; s < num_ranks; ++s) {
        for (int d = 0; d < num_ranks; ++d) {
            if ((s / nvl) == (d / nvl)) continue;
            assert(rx_bufs[d][s] == tx_bufs[s][d]);
        }
    }
    for (int r = 0; r < num_ranks; ++r) ranks[r]->engine->stop();
}

}  // namespace

int main() {
    // 2 domains x 2 ranks (nvl=2), 4 SMs
    run_inter_sm_scenario(/*num_ranks=*/4, /*nvl=*/2, /*inter_ring=*/4, /*send_ring_depth=*/6, /*slot_bytes=*/4096, /*num_sms=*/4);
    // p2p_domain_size=1 (all 4 ranks inter-domain), 8 SMs
    run_inter_sm_scenario(/*num_ranks=*/4, /*nvl=*/1, /*inter_ring=*/3, /*send_ring_depth=*/6, /*slot_bytes=*/4096, /*num_sms=*/8);
    // Single SM (num_sms=1) sharing multiple local_slots & multiple inter peers!
    run_inter_sm_scenario(/*num_ranks=*/4, /*nvl=*/1, /*inter_ring=*/2, /*send_ring_depth=*/4, /*slot_bytes=*/2048, /*num_sms=*/1);
    std::printf("[PASS] Sim 5: Compiled C++20 SM inter-domain staging handoff to real PPInterDomainIbEngine (nvl=2, nvl=1, num_sms in {1,4,8}) verified\n");
    return 0;
}
"""


def test_sim5_inter_sm_ib_handoff():
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler required"

    with tempfile.TemporaryDirectory(prefix="pace_pp_sm_inter_sim_") as tmp:
        tmp_path = Path(tmp)
        stub = tmp_path / "stubs"
        stub.mkdir()
        _write_cpp_stubs(stub)
        harness = tmp_path / "sim_inter_sm.cpp"
        exe = tmp_path / "sim_inter_sm"
        harness.write_text(_INTER_SM_SIM_CPP, encoding="utf-8")

        cmd = [
            cxx,
            "-std=c++20",
            "-O2",
            "-pthread",
            "-DPACE_PP_IB_NO_CUDA",
            f"-I{stub}",
            f"-I{PACE_ROOT / 'csrc'}",
            str(harness),
            str(PP_CSRC_DIR / "pp_ib_backend.cpp"),
            "-o",
            str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(f"Failed to compile SM inter-domain simulation:\n{res.stderr}")

        run_res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        if run_res.returncode != 0:
            raise AssertionError(
                f"SM inter-domain simulation failed (rc={run_res.returncode}):\nSTDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}"
            )
        print(run_res.stdout.strip())


def dense_inter_peer_idx_py(peer_rank: int, target_rank: int, nvl: int) -> int:
    target_dom = target_rank // nvl
    peer_dom = peer_rank // nvl
    return peer_rank if peer_dom < target_dom else (peer_rank - nvl)


def inter_peer_world_rank_py(dense_idx: int, target_rank: int, nvl: int) -> int:
    target_dom_base = (target_rank // nvl) * nvl
    return dense_idx if dense_idx < target_dom_base else (dense_idx + nvl)


def compute_inter_sm_slice_py(chunk_bytes: int, sm_id: int, inter_gin_sms: int) -> tuple[int, int]:
    if chunk_bytes == 0 or sm_id < 0 or sm_id >= inter_gin_sms or inter_gin_sms <= 0:
        return 0, 0
    if chunk_bytes <= 4096 or inter_gin_sms == 1:
        return (0, chunk_bytes) if sm_id == 0 else (0, 0)
    total_u32 = ceil_div(chunk_bytes, 32)
    u_start, u_end = get_work_range(total_u32, inter_gin_sms, sm_id)
    out_off = min(u_start * 32, chunk_bytes)
    byte_end = min(u_end * 32, chunk_bytes)
    return out_off, byte_end - out_off


def compute_pp_gin_layout_py(
    num_sms: int, requested_gin_sms: int, num_inter_peers: int, slot_bytes: int
) -> tuple[int, int]:
    if num_sms <= 0 or num_inter_peers <= 0 or slot_bytes < 16384:
        return 0, 0
    cap_sms = min(num_sms, requested_gin_sms, 16) if requested_gin_sms > 0 else min(num_sms, 16)
    max_by_slot = max(1, slot_bytes // 16384)
    max_by_sig = 4096 // (2 * num_inter_peers)
    if max_by_sig <= 0:
        return 0, 0
    inter_gin_sms = max(1, min(cap_sms, max_by_slot, max_by_sig))
    inter_sub_slot = (slot_bytes // inter_gin_sms) & ~31
    assert inter_sub_slot >= 16384
    return inter_gin_sms, inter_sub_slot


def test_sim6_gin_bijection_slices_and_layout():
    # 1. dense_inter_peer_idx symmetry & GIN signal index matching
    for world, nvl in ((4, 1), (8, 1), (8, 4), (16, 4), (16, 8)):
        num_inter = world - nvl
        for a in range(world):
            seen_dense = set()
            for b in range(world):
                if (a // nvl) == (b // nvl):
                    continue
                dense_b_at_a = dense_inter_peer_idx_py(b, a, nvl)
                my_dense_at_b = dense_inter_peer_idx_py(a, b, nvl)
                dense_a_at_b = dense_inter_peer_idx_py(a, b, nvl)
                my_dense_at_a = dense_inter_peer_idx_py(b, a, nvl)
                assert 0 <= dense_b_at_a < num_inter
                assert inter_peer_world_rank_py(dense_b_at_a, a, nvl) == b
                assert my_dense_at_b == dense_a_at_b
                assert dense_b_at_a == my_dense_at_a
                seen_dense.add(dense_b_at_a)
                for sm in range(16):
                    a_remote_data_sig = (sm * num_inter + my_dense_at_b) * 2 + 0
                    b_local_data_sig = (sm * num_inter + dense_a_at_b) * 2 + 0
                    a_local_ack_sig = (sm * num_inter + dense_b_at_a) * 2 + 1
                    b_remote_ack_sig = (sm * num_inter + my_dense_at_a) * 2 + 1
                    assert a_remote_data_sig == b_local_data_sig
                    assert a_local_ack_sig == b_remote_ack_sig
            assert seen_dense == set(range(num_inter))

    # 2. compute_inter_sm_slice exact byte coverage across tiny -> 256 MiB & inter_gin_sms in {1, 3, 4, 8, 16}
    sizes = [1, 137, 4096, 4097, 65536, 2 * 1024 * 1024, 16 * 1024 * 1024, 256 * 1024 * 1024]
    for inter_gin_sms in (1, 3, 4, 8, 16):
        slot_bytes = 2 * 1024 * 1024
        inter_sub_slot = (slot_bytes // inter_gin_sms) & ~31
        gin_slot_bytes = inter_gin_sms * inter_sub_slot
        for nbytes in sizes:
            covered_total = 0
            pos = 0
            while pos < nbytes:
                chunk = min(gin_slot_bytes, nbytes - pos)
                cursor = 0
                for sm in range(inter_gin_sms):
                    off, ln = compute_inter_sm_slice_py(chunk, sm, inter_gin_sms)
                    assert ln <= inter_sub_slot, f"slice {ln} > sub_slot {inter_sub_slot}"
                    if ln > 0:
                        assert off == cursor, f"gap/overlap at nbytes={nbytes}, sm={sm}: {off} != {cursor}"
                        if chunk > 4096:
                            assert (off % 32) == 0
                            if (chunk % 16) == 0:
                                assert (ln % 16) == 0
                        cursor += ln
                assert cursor == chunk
                covered_total += chunk
                pos += chunk
            assert covered_total == nbytes

    # 3. compute_pp_gin_layout bounds & signal-cap scaling / fallback
    assert compute_pp_gin_layout_py(64, 0, 7, 2 * 1024 * 1024) == (16, 131072)
    assert compute_pp_gin_layout_py(64, 8, 7, 2 * 1024 * 1024) == (8, 262144)
    assert compute_pp_gin_layout_py(64, 32, 8, 4 * 1024 * 1024) == (16, 262144)  # capped to 16
    assert compute_pp_gin_layout_py(64, 0, 56, 4 * 1024 * 1024) == (16, 262144)  # 1792 <= 4096
    # Large cluster signal budget scaling: num_inter_peers=256 -> max_by_sig=8
    g_sms, g_sub = compute_pp_gin_layout_py(64, 0, 256, 4 * 1024 * 1024)
    assert g_sms == 8 and 2 * 256 * g_sms <= 4096 and g_sub >= 16384 and (g_sub % 32) == 0
    # Huge cluster fallback: num_inter_peers=2049 -> max_by_sig=0 -> fallback to IB verbs
    assert compute_pp_gin_layout_py(64, 0, 2049, 4 * 1024 * 1024) == (0, 0)
    # Small slot_bytes capping SMs so sub_slot >= 16 KiB
    assert compute_pp_gin_layout_py(64, 0, 7, 64 * 1024) == (4, 16384)

    print("[PASS] Sim 6: GIN bijection symmetry, compute_inter_sm_slice coverage (1 B..256 MiB), and compute_pp_gin_layout bounds verified")


class SimGinHybridCluster:
    """Faithful step-level simulator of PPComm SM mixed Intra-NVLink + One-Sided GIN RDMA."""

    def __init__(
        self,
        num_ranks: int,
        nvl: int,
        intra_ring: int,
        inter_ring: int,
        slot_bytes: int,
        num_sms: int,
        requested_gin_sms: int = 0,
    ):
        self.num_ranks = num_ranks
        self.nvl = nvl
        self.num_inter = num_ranks - nvl
        self.intra_ring = intra_ring
        self.inter_ring = inter_ring
        self.send_ring_depth = max(inter_ring * 2, 16)
        self.slot_bytes = slot_bytes
        self.num_sms = num_sms
        self.intra_active_sms, self.sub_slot_bytes, _ = compute_pp_sm_layout_py(num_sms, nvl, slot_bytes)
        self.inter_gin_sms, self.inter_sub_slot_bytes = compute_pp_gin_layout_py(
            num_sms, requested_gin_sms, self.num_inter, slot_bytes
        )
        self.gin_slot_bytes = self.inter_gin_sms * self.inter_sub_slot_bytes

        # Intra rings & signals (per domain)
        self.intra_ring_buf = [
            [
                [[bytearray(self.sub_slot_bytes) for _ in range(self.intra_active_sms)]
                 for _ in range(intra_ring)]
                for _ in range(nvl)
            ]
            for _ in range(num_ranks)
        ]
        self.intra_data_ready = [[[0] * self.intra_active_sms for _ in range(nvl)] for _ in range(num_ranks)]
        self.intra_slot_ack = [[[0] * self.intra_active_sms for _ in range(nvl)] for _ in range(num_ranks)]
        self.intra_send_seq = [[[0] * self.intra_active_sms for _ in range(nvl)] for _ in range(num_ranks)]
        self.intra_recv_seq = [[[0] * self.intra_active_sms for _ in range(nvl)] for _ in range(num_ranks)]

        # GIN symmetric buffers & signals:
        #   inter_recv[rank][dense_src][slot][sm]
        #   inter_send[rank][local_slot][sm]
        self.inter_recv = [
            [
                [[bytearray(self.inter_sub_slot_bytes) for _ in range(self.inter_gin_sms)]
                 for _ in range(inter_ring)]
                for _ in range(self.num_inter)
            ]
            for _ in range(num_ranks)
        ]
        self.inter_send = [
            [[bytearray(self.inter_sub_slot_bytes) for _ in range(self.inter_gin_sms)]
             for _ in range(self.send_ring_depth)]
            for _ in range(num_ranks)
        ]
        # Track in-flight NIC reads per (rank, sm, local_slot) to verify flush safety!
        self.send_slot_in_flight = [
            [[False] * self.send_ring_depth for _ in range(self.inter_gin_sms)]
            for _ in range(num_ranks)
        ]
        self.flush_count = [[0] * self.inter_gin_sms for _ in range(num_ranks)]

        # GIN signals: gin_sigs[rank][sig_id]
        n_sigs = 2 * self.num_inter * self.inter_gin_sms
        self.gin_sigs = [[0] * n_sigs for _ in range(num_ranks)]
        # Persisted per-(sm, dense_peer) seqs in gin_seq_buf
        self.gin_send_seq = [[[0] * self.num_inter for _ in range(self.inter_gin_sms)] for _ in range(num_ranks)]
        self.gin_recv_seq = [[[0] * self.num_inter for _ in range(self.inter_gin_sms)] for _ in range(num_ranks)]

    def _is_p2p(self, a: int, b: int) -> bool:
        return (a // self.nvl) == (b // self.nvl)

    def _gin_data_sig(self, sm: int, dense_peer: int) -> int:
        return (sm * self.num_inter + dense_peer) * 2 + 0

    def _gin_ack_sig(self, sm: int, dense_peer: int) -> int:
        return (sm * self.num_inter + dense_peer) * 2 + 1

    def _find_next_gin_slot(self, op_list, start_op: int, start_slot: int, sm: int) -> tuple[int, int]:
        op_idx = start_op
        slot_idx = start_slot
        while op_idx < len(op_list):
            nbytes = len(op_list[op_idx])
            slot_off = slot_idx * self.gin_slot_bytes
            if slot_off >= nbytes:
                op_idx += 1
                slot_idx = 0
                continue
            chunk = min(self.gin_slot_bytes, nbytes - slot_off)
            _, ln = compute_inter_sm_slice_py(chunk, sm, self.inter_gin_sms)
            if ln > 0:
                return op_idx, slot_idx
            op_idx += 1
            slot_idx = 0
        return len(op_list), 0

    def _make_send_gen(self, rank: int, sm: int, send_ops):
        my_local = rank % self.nvl
        dom_base = (rank // self.nvl) * self.nvl

        intra_by_peer = collections.defaultdict(list)
        gin_by_peer = collections.defaultdict(list)
        for peer, buf in send_ops:
            if len(buf) == 0:
                continue
            if self._is_p2p(rank, peer):
                intra_by_peer[peer % self.nvl].append(buf)
            else:
                gin_by_peer[dense_inter_peer_idx_py(peer, rank, self.nvl)].append((peer, buf))

        intra_buckets = [(p, intra_by_peer[p]) for p in sorted(intra_by_peer)] if sm < self.intra_active_sms else []
        gin_buckets = [
            (dp, gin_by_peer[dp][0][0], [b for _, b in gin_by_peer[dp]])
            for dp in sorted(gin_by_peer)
        ] if sm < self.inter_gin_sms else []

        intra_state = []
        intra_active = 0
        for p, ops in intra_buckets:
            fo = 0
            while fo < len(ops) and compute_sm_byte_range(len(ops[fo]), self.intra_active_sms, sm)[1] == 0:
                fo += 1
            intra_state.append([self.intra_send_seq[rank][p][sm], fo, 0])
            if fo < len(ops):
                intra_active += 1

        gin_state = []
        gin_active = 0
        for dp, _pw, ops in gin_buckets:
            fo, fs = self._find_next_gin_slot(ops, 0, 0, sm)
            gin_state.append([self.gin_send_seq[rank][sm][dp], fo, fs])
            if fo < len(ops):
                gin_active += 1

        intra_cursor = sm % len(intra_buckets) if intra_buckets else 0
        gin_cursor = sm % len(gin_buckets) if gin_buckets else 0
        prefer_inter = gin_active > 0
        local_ticket = 0
        gin_unflushed = 0

        while intra_active > 0 or gin_active > 0:
            did = False
            if intra_active > 0 and (not prefer_inter or gin_active == 0):
                for step in range(len(intra_buckets)):
                    b = (intra_cursor + step) % len(intra_buckets)
                    p, ops = intra_buckets[b]
                    seq, oi, ci = intra_state[b]
                    if oi >= len(ops):
                        continue
                    nxt_seq = seq + 1
                    if nxt_seq > self.intra_ring and self.intra_slot_ack[rank][p][sm] < nxt_seq - self.intra_ring:
                        continue
                    buf = ops[oi]
                    bs, sb = compute_sm_byte_range(len(buf), self.intra_active_sms, sm)
                    coff = ci * self.sub_slot_bytes
                    clen = min(self.sub_slot_bytes, sb - coff)
                    slot = (nxt_seq - 1) % self.intra_ring
                    peer_world = dom_base + p
                    self.intra_ring_buf[peer_world][my_local][slot][sm][:clen] = buf[bs + coff : bs + coff + clen]
                    self.intra_data_ready[peer_world][my_local][sm] = nxt_seq
                    intra_state[b][0] = nxt_seq
                    if coff + clen < sb:
                        intra_state[b][2] = ci + 1
                    else:
                        no = oi + 1
                        while no < len(ops) and compute_sm_byte_range(len(ops[no]), self.intra_active_sms, sm)[1] == 0:
                            no += 1
                        intra_state[b][1] = no
                        intra_state[b][2] = 0
                        if no >= len(ops):
                            self.intra_send_seq[rank][p][sm] = nxt_seq
                            intra_active -= 1
                    intra_cursor = (b + 1) % len(intra_buckets)
                    prefer_inter = gin_active > 0
                    did = True
                    yield True
                    break

            if not did and gin_active > 0:
                for step in range(len(gin_buckets)):
                    b = (gin_cursor + step) % len(gin_buckets)
                    dp, peer_world, ops = gin_buckets[b]
                    seq, oi, si = gin_state[b]
                    if oi >= len(ops):
                        continue
                    nxt_seq = seq + 1
                    ack_sig = self._gin_ack_sig(sm, dp)
                    if nxt_seq > self.inter_ring and self.gin_sigs[rank][ack_sig] < nxt_seq - self.inter_ring:
                        continue
                    if gin_unflushed >= self.send_ring_depth:
                        for s_idx in range(self.send_ring_depth):
                            self.send_slot_in_flight[rank][sm][s_idx] = False
                        self.flush_count[rank][sm] += 1
                        gin_unflushed = 0
                    buf = ops[oi]
                    slot_off = si * self.gin_slot_bytes
                    chunk = min(self.gin_slot_bytes, len(buf) - slot_off)
                    s_off, s_len = compute_inter_sm_slice_py(chunk, sm, self.inter_gin_sms)
                    local_slot = local_ticket % self.send_ring_depth
                    local_ticket += 1
                    assert not self.send_slot_in_flight[rank][sm][local_slot], (
                        f"Overwriting unflushed local_slot={local_slot} on rank={rank} sm={sm}!"
                    )
                    # Stage into local inter_send, then gin.put into peer's inter_recv + inc remote data_sig
                    self.inter_send[rank][local_slot][sm][:s_len] = buf[slot_off + s_off : slot_off + s_off + s_len]
                    self.send_slot_in_flight[rank][sm][local_slot] = True
                    remote_slot = (nxt_seq - 1) % self.inter_ring
                    my_dense_at_peer = dense_inter_peer_idx_py(rank, peer_world, self.nvl)
                    self.inter_recv[peer_world][my_dense_at_peer][remote_slot][sm][:s_len] = (
                        self.inter_send[rank][local_slot][sm][:s_len]
                    )
                    data_sig = self._gin_data_sig(sm, my_dense_at_peer)
                    self.gin_sigs[peer_world][data_sig] += 1
                    gin_unflushed += 1

                    gin_state[b][0] = nxt_seq
                    no = oi
                    ns = si + 1
                    if slot_off + chunk >= len(buf):
                        no = oi + 1
                        ns = 0
                    no, ns = self._find_next_gin_slot(ops, no, ns, sm)
                    gin_state[b][1] = no
                    gin_state[b][2] = ns
                    if no >= len(ops):
                        self.gin_send_seq[rank][sm][dp] = nxt_seq
                        gin_active -= 1
                    gin_cursor = (b + 1) % len(gin_buckets)
                    prefer_inter = False
                    did = True
                    yield True
                    break

            if not did:
                prefer_inter = not prefer_inter
                yield False

        # Kernel exit flush
        if gin_unflushed > 0:
            for s_idx in range(self.send_ring_depth):
                self.send_slot_in_flight[rank][sm][s_idx] = False
            self.flush_count[rank][sm] += 1

    def _make_recv_gen(self, rank: int, sm: int, recv_ops):
        my_local = rank % self.nvl
        dom_base = (rank // self.nvl) * self.nvl

        intra_by_peer = collections.defaultdict(list)
        gin_by_peer = collections.defaultdict(list)
        for peer, buf in recv_ops:
            if len(buf) == 0:
                continue
            if self._is_p2p(rank, peer):
                intra_by_peer[peer % self.nvl].append(buf)
            else:
                gin_by_peer[dense_inter_peer_idx_py(peer, rank, self.nvl)].append((peer, buf))

        intra_buckets = [(p, intra_by_peer[p]) for p in sorted(intra_by_peer)] if sm < self.intra_active_sms else []
        gin_buckets = [
            (dp, gin_by_peer[dp][0][0], [b for _, b in gin_by_peer[dp]])
            for dp in sorted(gin_by_peer)
        ] if sm < self.inter_gin_sms else []

        intra_state = []
        intra_active = 0
        for p, ops in intra_buckets:
            fo = 0
            while fo < len(ops) and compute_sm_byte_range(len(ops[fo]), self.intra_active_sms, sm)[1] == 0:
                fo += 1
            intra_state.append([self.intra_recv_seq[rank][p][sm], fo, 0])
            if fo < len(ops):
                intra_active += 1

        gin_state = []
        gin_active = 0
        for dp, _pw, ops in gin_buckets:
            fo, fs = self._find_next_gin_slot(ops, 0, 0, sm)
            gin_state.append([self.gin_recv_seq[rank][sm][dp], fo, fs])
            if fo < len(ops):
                gin_active += 1

        intra_cursor = sm % len(intra_buckets) if intra_buckets else 0
        gin_cursor = sm % len(gin_buckets) if gin_buckets else 0
        prefer_inter = gin_active > 0

        while intra_active > 0 or gin_active > 0:
            did = False
            if intra_active > 0 and (not prefer_inter or gin_active == 0):
                for step in range(len(intra_buckets)):
                    b = (intra_cursor + step) % len(intra_buckets)
                    p, ops = intra_buckets[b]
                    seq, oi, ci = intra_state[b]
                    if oi >= len(ops):
                        continue
                    nxt_seq = seq + 1
                    if self.intra_data_ready[rank][p][sm] < nxt_seq:
                        continue
                    buf = ops[oi]
                    bs, sb = compute_sm_byte_range(len(buf), self.intra_active_sms, sm)
                    coff = ci * self.sub_slot_bytes
                    clen = min(self.sub_slot_bytes, sb - coff)
                    slot = (nxt_seq - 1) % self.intra_ring
                    buf[bs + coff : bs + coff + clen] = self.intra_ring_buf[rank][p][slot][sm][:clen]
                    peer_world = dom_base + p
                    self.intra_slot_ack[peer_world][my_local][sm] = nxt_seq
                    intra_state[b][0] = nxt_seq
                    if coff + clen < sb:
                        intra_state[b][2] = ci + 1
                    else:
                        no = oi + 1
                        while no < len(ops) and compute_sm_byte_range(len(ops[no]), self.intra_active_sms, sm)[1] == 0:
                            no += 1
                        intra_state[b][1] = no
                        intra_state[b][2] = 0
                        if no >= len(ops):
                            self.intra_recv_seq[rank][p][sm] = nxt_seq
                            intra_active -= 1
                    intra_cursor = (b + 1) % len(intra_buckets)
                    prefer_inter = gin_active > 0
                    did = True
                    yield True
                    break

            if not did and gin_active > 0:
                for step in range(len(gin_buckets)):
                    b = (gin_cursor + step) % len(gin_buckets)
                    dp, peer_world, ops = gin_buckets[b]
                    seq, oi, si = gin_state[b]
                    if oi >= len(ops):
                        continue
                    nxt_seq = seq + 1
                    data_sig = self._gin_data_sig(sm, dp)
                    if self.gin_sigs[rank][data_sig] < nxt_seq:
                        continue
                    buf = ops[oi]
                    slot_off = si * self.gin_slot_bytes
                    chunk = min(self.gin_slot_bytes, len(buf) - slot_off)
                    s_off, s_len = compute_inter_sm_slice_py(chunk, sm, self.inter_gin_sms)
                    remote_slot = (nxt_seq - 1) % self.inter_ring
                    buf[slot_off + s_off : slot_off + s_off + s_len] = (
                        self.inter_recv[rank][dp][remote_slot][sm][:s_len]
                    )
                    my_dense_at_peer = dense_inter_peer_idx_py(rank, peer_world, self.nvl)
                    ack_sig = self._gin_ack_sig(sm, my_dense_at_peer)
                    self.gin_sigs[peer_world][ack_sig] += 1

                    gin_state[b][0] = nxt_seq
                    no = oi
                    ns = si + 1
                    if slot_off + chunk >= len(buf):
                        no = oi + 1
                        ns = 0
                    no, ns = self._find_next_gin_slot(ops, no, ns, sm)
                    gin_state[b][1] = no
                    gin_state[b][2] = ns
                    if no >= len(ops):
                        self.gin_recv_seq[rank][sm][dp] = nxt_seq
                        gin_active -= 1
                    gin_cursor = (b + 1) % len(gin_buckets)
                    prefer_inter = False
                    did = True
                    yield True
                    break

            if not did:
                prefer_inter = not prefer_inter
                yield False

    def run_batch(self, per_rank_sends: dict[int, list], per_rank_recvs: dict[int, list], seed: int = 0):
        rng = random.Random(seed)
        gens = []
        active_ranks = sorted(set(per_rank_sends) | set(per_rank_recvs))
        for r in active_ranks:
            s_ops = per_rank_sends.get(r, [])
            r_ops = per_rank_recvs.get(r, [])
            grid_sms = max(self.intra_active_sms, self.inter_gin_sms)
            for sm in range(grid_sms):
                if s_ops:
                    gens.append(self._make_send_gen(r, sm, s_ops))
                if r_ops:
                    gens.append(self._make_recv_gen(r, sm, r_ops))
        stalled = 0
        while gens:
            rng.shuffle(gens)
            progressed_any = False
            next_gens = []
            for g in gens:
                try:
                    progressed = next(g)
                    if progressed:
                        progressed_any = True
                    next_gens.append(g)
                except StopIteration:
                    progressed_any = True
            gens = next_gens
            if gens and not progressed_any:
                stalled += 1
                if stalled > 8:
                    raise AssertionError("Deadlock detected in SimGinHybridCluster!")
            else:
                stalled = 0


def test_sim7_gin_onesided_seq_and_flush():
    for num_ranks, nvl, inter_ring, gin_sms in ((8, 1, 4, 8), (8, 4, 4, 4), (16, 8, 8, 16)):
        slot_bytes = 256 * 1024  # 256 KiB slot (>= 16 KiB * 16 SMs)
        sim = SimGinHybridCluster(
            num_ranks=num_ranks,
            nvl=nvl,
            intra_ring=4,
            inter_ring=inter_ring,
            slot_bytes=slot_bytes,
            num_sms=16,
            requested_gin_sms=gin_sms,
        )
        dst = nvl  # cross-domain peer of rank 0

        # 1. True one-sided send up to full inter_ring capacity completes & zeroes src BEFORE recv!
        os_bytes = inter_ring * sim.gin_slot_bytes
        os_src = bytearray((i * 37 + 11) & 0xFF for i in range(os_bytes))
        os_expected = bytes(os_src)
        sim.run_batch({0: [(dst, os_src)]}, {}, seed=10)
        # All local send slots must be flushed upon kernel exit
        for sm in range(sim.inter_gin_sms):
            assert not any(sim.send_slot_in_flight[0][sm])
            assert sim.flush_count[0][sm] >= 1
        # Zero src buffer before receiver starts
        for i in range(len(os_src)):
            os_src[i] = 0
        os_dst = bytearray(os_bytes)
        sim.run_batch({}, {dst: [(0, os_dst)]}, seed=11)
        assert bytes(os_dst) == os_expected

        # 2. Sequence continuity across mixed tiny (SM0-only) + large + oversized (> send_ring_depth) ops
        mixed_sizes = [
            1,
            137,
            4096,
            4097,
            sim.gin_slot_bytes * 2 + 137,  # all SMs on slots 0..1, SM0-only on 137 B tail!
            sim.gin_slot_bytes * (sim.send_ring_depth + 5) + 4112,  # forces mid-loop gin.flush()!
        ]
        for idx, sz in enumerate(mixed_sizes):
            src_buf = bytearray((i * 19 + idx * 7 + 3) & 0xFF for i in range(sz))
            dst_buf = bytearray(sz)
            flushes_before = sim.flush_count[0][0]
            sim.run_batch({0: [(dst, src_buf)]}, {dst: [(0, dst_buf)]}, seed=100 + idx)
            assert dst_buf == src_buf, f"Mismatch for sz={sz} on (nr={num_ranks}, nvl={nvl})"
            assert not any(sim.send_slot_in_flight[0][0])
            if sz > sim.send_ring_depth * sim.gin_slot_bytes:
                # Must have triggered at least 1 mid-loop flush + 1 exit flush
                assert sim.flush_count[0][0] - flushes_before >= 2

    print("[PASS] Sim 7: GIN one-sided send, mixed tiny/large sequence lockstep, and send_ring_depth flush cadence verified")


def test_sim8_gin_multipeer_mixed_deadlock_free():
    # 1. Pure RDMA (8 ranks, Nlr=1) bidirectional 1F1B oversized streaming (12 slots > inter_ring=4)
    sim_rdma = SimGinHybridCluster(
        num_ranks=8, nvl=1, intra_ring=4, inter_ring=4, slot_bytes=128 * 1024, num_sms=8, requested_gin_sms=8
    )
    nbytes = sim_rdma.gin_slot_bytes * 12 + 333
    sends, recvs, expected = {}, {}, {}
    for r in range(8):
        nxt = (r + 1) % 8
        prv = (r - 1) % 8
        sf = bytearray((r * 13 + i * 7 + 1) & 0xFF for i in range(nbytes))
        sb = bytearray((r * 29 + i * 5 + 3) & 0xFF for i in range(nbytes))
        rf = bytearray(nbytes)
        rb = bytearray(nbytes)
        sends[r] = [(nxt, sf), (prv, sb)]
        recvs[r] = [(prv, rf), (nxt, rb)]
        expected[(nxt, r, "f")] = (rf, sf)
        expected[(prv, r, "b")] = (rb, sb)
    sim_rdma.run_batch(sends, recvs, seed=2026)
    for r in range(8):
        nxt = (r + 1) % 8
        prv = (r - 1) % 8
        assert recvs[r][0][1] == sends[prv][0][1]
        assert recvs[r][1][1] == sends[nxt][1][1]

    # 2. Mixed Intra NVLink + Cross-Rail Inter GIN RDMA on 2x4 IB (world=8, Nlr=4)
    #    1F1B crosses domains at rank 3 <-> rank 4 and rank 7 <-> rank 0 while running intra NVLink!
    sim_2x4 = SimGinHybridCluster(
        num_ranks=8, nvl=4, intra_ring=2, inter_ring=3, slot_bytes=128 * 1024, num_sms=8, requested_gin_sms=4
    )
    nbytes_2x4 = sim_2x4.gin_slot_bytes * 7 + 137
    sends2, recvs2 = {}, {}
    for r in range(8):
        nxt = (r + 1) % 8
        prv = (r - 1) % 8
        sf = bytearray((r * 41 + i * 3 + 9) & 0xFF for i in range(nbytes_2x4))
        sb = bytearray((r * 59 + i * 11 + 2) & 0xFF for i in range(nbytes_2x4))
        rf = bytearray(nbytes_2x4)
        rb = bytearray(nbytes_2x4)
        sends2[r] = [(nxt, sf), (prv, sb)]
        recvs2[r] = [(prv, rf), (nxt, rb)]
    sim_2x4.run_batch(sends2, recvs2, seed=3033)
    for r in range(8):
        nxt = (r + 1) % 8
        prv = (r - 1) % 8
        assert recvs2[r][0][1] == sends2[prv][0][1]
        assert recvs2[r][1][1] == sends2[nxt][1][1]

    # 3. Full All-to-All mixed intra + inter (4x4 2x8 MNNVL+IB subset: world=8, Nlr=4 -> every rank sends & recvs all 7 peers!)
    sends3, recvs3 = {}, {}
    a2a_bytes = sim_2x4.gin_slot_bytes * 4 + 65
    for r in range(8):
        sends3[r] = []
        recvs3[r] = []
        for p in range(8):
            if p == r:
                continue
            sends3[r].append((p, bytearray((r * 73 + p * 17 + i) & 0xFF for i in range(a2a_bytes))))
            recvs3[r].append((p, bytearray(a2a_bytes)))
    sim_2x4.run_batch(sends3, recvs3, seed=4044)
    send_map = {(r, p): buf for r in range(8) for p, buf in sends3[r]}
    for r in range(8):
        for p, buf in recvs3[r]:
            assert buf == send_map[(p, r)]

    print("[PASS] Sim 8: Multi-peer GIN 1F1B (p2p=1), cross-rail mixed intra+inter (2x4), and full all-to-all deadlock-freedom verified")


def main():
    test_static_and_deepjit_rules()
    test_cpp20_syntax()
    test_python_api_and_configs()
    test_sim1_intra_subslot_ring()
    test_sim2_bidirectional_1f1b()
    test_sim3_adversarial_cycle_and_nvl72_reshard()
    test_sim4_layout_and_signal_bounds()
    test_sim5_inter_sm_ib_handoff()
    test_sim6_gin_bijection_slices_and_layout()
    test_sim7_gin_onesided_seq_and_flush()
    test_sim8_gin_multipeer_mixed_deadlock_free()
    print("\nALL PPCOMM SM (TMA, THREADCOPY & GIN RDMA) HOST TESTS PASSED!")


if __name__ == "__main__":
    main()
