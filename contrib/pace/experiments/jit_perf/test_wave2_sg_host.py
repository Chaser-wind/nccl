#!/usr/bin/env python3
"""Host-side (pure-CPU) verification suite for PACE Wave 2 SG migration + 3D TMA."""

import ast
import importlib.util
import math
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
SG_JIT_DIR = PACE_JIT_DIR / "sg"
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


def test_sg_jit_headers():
    expected_kernels = {
        "sg_tma_3d_kernel.cuh": "pace_sg_tma_3d_kernel",
        "sg_tma_kernel.cuh": "pace_sg_tma_kernel",
        "sg_thread_p2p_kernel.cuh": "pace_sg_thread_p2p_kernel",
        "sg_thread_multinode_kernel.cuh": "pace_sg_thread_multinode_kernel",
        "sg_zero_sm_cord_kernel.cuh": "pace_sg_zero_sm_cord_kernel",
    }
    expected_all = set(expected_kernels.keys()) | {"sg_common.cuh"}

    assert SG_JIT_DIR.is_dir(), f"Missing {SG_JIT_DIR}"
    found_files = sorted(SG_JIT_DIR.rglob("*.cuh"))
    found_names = {p.relative_to(SG_JIT_DIR).as_posix() for p in found_files}
    missing = expected_all - found_names
    assert not missing, f"Missing expected SG JIT headers: {missing}"

    # Check ALL pace_jit headers (including mem.cuh and sg/) for angle-bracket cleanliness & acyclicity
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

    # Verify each kernel TU header has exactly one `extern "C" __global__ void`
    global_pat = re.compile(r'extern\s+"C"\s+__global__\s+void\b')
    any_global_pat = re.compile(r"\b__global__\b")

    common_text = (SG_JIT_DIR / "sg_common.cuh").read_text(encoding="utf-8")
    assert not any_global_pat.search(common_text), "sg_common.cuh must not define __global__ kernels"
    assert "sg_general_3d_offset" in common_text
    assert "kGeneralStridedH" in common_text

    for fname, kname in expected_kernels.items():
        text = (SG_JIT_DIR / fname).read_text(encoding="utf-8")
        n_ext_c = len(global_pat.findall(text))
        n_any = len(any_global_pat.findall(text))
        assert n_ext_c == 1 and n_any == 1, (
            f"{fname}: expected exactly 1 extern \"C\" __global__ kernel, got ext_c={n_ext_c}, any={n_any}"
        )
        assert kname in text, f"{fname}: expected kernel symbol {kname}"

    # Verify 3D TMA helpers in mem.cuh
    mem_text = (PACE_JIT_DIR / "mem.cuh").read_text(encoding="utf-8")
    assert "#include <cuda.h>" in mem_text
    assert "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint" in mem_text
    assert "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint" in mem_text
    assert "tma_load_3d" in mem_text
    assert "tma_store_3d" in mem_text
    assert "tma_ring_load_3d" in mem_text
    assert "tma_ring_store_3d" in mem_text

    # Verify 3D TMA kernel PTX correctness & pure-hardware 6-warp architecture
    tma3d_text = (SG_JIT_DIR / "sg_tma_3d_kernel.cuh").read_text(encoding="utf-8")
    assert "fence.proxy.async.global;" in tma3d_text
    assert "fence.proxy.async.release.global;" not in tma3d_text
    assert "tma_store_wait_complete<0>()" in tma3d_text
    assert "tma_ring_load_3d" in tma3d_text
    assert "tma_ring_store_3d" in tma3d_text
    assert "const __grid_constant__ CUtensorMap in_tmap" in tma3d_text
    assert "const __grid_constant__ CUtensorMap out_tmap" in tma3d_text
    assert "kNumThreads = 192" in tma3d_text
    assert "alignas(128)" in tma3d_text

    # Verify 1D TMA kernel PTX correctness & Wave 3 hybrid N=6 architecture
    tma_text = (SG_JIT_DIR / "sg_tma_kernel.cuh").read_text(encoding="utf-8")
    assert "fence.proxy.async.global;" in tma_text
    assert "fence.proxy.async.release.global;" not in tma_text
    assert "tma_store_wait_complete<0>()" in tma_text
    assert "tma_ring_store_chunk<kFlatStages, 1>" in tma_text
    assert "self_copy_warp" in tma_text
    assert "unpack_smem_to_strided_out" in tma_text
    assert "pack_strided_in_to_smem" in tma_text

    # Verify ThreadCopy kernels support PACE_SG_GENERAL_STRIDED_H
    p2p_text = (SG_JIT_DIR / "sg_thread_p2p_kernel.cuh").read_text(encoding="utf-8")
    assert "PACE_SG_GENERAL_STRIDED_H" in p2p_text
    assert "kGeneralStridedH" in p2p_text

    mn_text = (SG_JIT_DIR / "sg_thread_multinode_kernel.cuh").read_text(encoding="utf-8")
    assert "PACE_SG_LOG_Z" in mn_text
    assert "constexpr bool kLogZ = (PACE_SG_LOG_Z != 0);" in mn_text
    assert "PACE_SG_GENERAL_STRIDED_H" in mn_text
    assert "kGeneralStridedH" in mn_text

    # Verify multi-node cord kernel partial-slot RDMA put fix
    cord_text = (SG_JIT_DIR / "sg_zero_sm_cord_kernel.cuh").read_text(encoding="utf-8")
    assert "last_slot_bytes" in cord_text
    assert "ncclGin_None{}" in cord_text

    print(
        f"[PASS] SG JIT headers ({len(found_files)} files): zero quoted includes, "
        f"all tracked includes resolve & acyclic, 3D TMA PTX + 6-warp arch verified"
    )


def test_legacy_files_removed_and_sg_cpp_clean():
    for old_rel in [
        "csrc/collective/sg/sg.cu",
        "csrc/collective/sg/sg_kernels.cuh",
        "scripts/gen_sg_inst.py",
    ]:
        assert not (PACE_ROOT / old_rel).exists(), f"Legacy file still exists: {old_rel}"

    sg_cpp = PACE_ROOT / "csrc" / "collective" / "sg" / "sg.cpp"
    assert sg_cpp.is_file(), "Missing csrc/collective/sg/sg.cpp"
    text = sg_cpp.read_text(encoding="utf-8")

    assert "<<<" not in text and ">>>(" not in text, "sg.cpp must not contain CUDA <<<>>> launch syntax"
    assert "__global__" not in text, "sg.cpp must not define __global__ kernels"

    # Every embedded #include <pace_jit/...> in sg.cpp must exist
    embedded = re.findall(r"#include\s*<(pace_jit/[^>]+)>", text)
    assert len(embedded) >= 5, f"Expected >= 5 JIT kernel includes in sg.cpp, found {embedded}"
    assert "pace_jit/sg/sg_tma_3d_kernel.cuh" in embedded
    for inc in embedded:
        assert (JIT_INCLUDE_ROOT / inc).is_file(), f"sg.cpp references missing JIT header <{inc}>"

    # Key features present in sg.cpp & sgcomm.cpp
    assert "resolve_kernel_backend" in text
    assert "lazy_cuTensorMapEncodeTiled" in text
    assert "CU_TENSOR_MAP_DATA_TYPE_UINT64" in text
    assert "PACE_SG_GENERAL_STRIDED_H" in text
    assert "peer_scratch" in text
    assert "clear_sg_zero_sm_graph_cache" in text
    assert "cuGraphExecMemcpyNodeSetParams" in text
    assert "cuGraphExecBatchMemOpNodeSetParams" in text
    assert "cuGraphExecKernelNodeSetParams" in text

    sgcomm_text = (PACE_ROOT / "csrc" / "collective" / "sg" / "sgcomm.cpp").read_text(encoding="utf-8")
    assert "clear_sg_zero_sm_graph_cache()" in sgcomm_text
    assert "peer_scratch" in sgcomm_text
    assert "comm.launch.c2_stream" in sgcomm_text
    assert "comm.launch.kernel_backend" in sgcomm_text
    assert "zero_sm_strided_s_ok" in sgcomm_text
    assert "HOST_ASSERT(zero_sm_strided_s_ok)" in sgcomm_text
    assert "src[i].contiguous()" not in sgcomm_text
    assert "src[i].stride(1)" in sgcomm_text

    print(f"[PASS] Legacy SG files removed; sg.cpp is pure C++20 and references {len(embedded)} valid JIT headers")


def _write_cuda_stubs(stub: Path):
    (stub / "ATen" / "cuda").mkdir(parents=True, exist_ok=True)
    (stub / "c10" / "cuda").mkdir(parents=True, exist_ok=True)
    (stub / "pybind11").mkdir(parents=True, exist_ok=True)
    (stub / "torch").mkdir(parents=True, exist_ok=True)
    (stub / "nccl_device").mkdir(parents=True, exist_ok=True)
    (stub / "nccl_device" / "coop.h").write_text("#pragma once\n")
    (stub / "nccl_device" / "core.h").write_text("#pragma once\n")
    (stub / "nccl_device" / "gin.h").write_text("#pragma once\n")

    (stub / "pybind11" / "pybind11.h").write_text(
        "#pragma once\n"
        "inline int Py_IsInitialized() { return 1; }\n"
        "inline int PyGILState_Check() { return 0; }\n"
        "namespace pybind11 { struct gil_scoped_release {}; struct bytearray {}; }\n"
    )
    (stub / "pybind11" / "pytypes.h").write_text("#pragma once\n#include <pybind11/pybind11.h>\n")
    (stub / "pybind11" / "functional.h").write_text("#pragma once\n#include <pybind11/pybind11.h>\n")
    (stub / "vector_types.h").write_text(
        "#pragma once\n"
        "struct alignas(8) int2 { int x, y; };\n"
        "struct alignas(16) int4 { int x, y, z, w; };\n"
        "struct alignas(8) float2 { float x, y; };\n"
        "struct alignas(16) float4 { float x, y, z, w; };\n"
        "struct alignas(16) uint4 { unsigned int x, y, z, w; };\n"
        "struct dim3 { unsigned int x, y, z; "
        "constexpr dim3(unsigned int vx=1, unsigned int vy=1, unsigned int vz=1) : x(vx), y(vy), z(vz) {} };\n"
    )
    (stub / "cuda.h").write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#define CUDA_VERSION 12080\n"
        "typedef int CUresult;\n"
        "enum { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1 };\n"
        "typedef uint64_t CUdeviceptr;\n"
        "typedef uint32_t cuuint32_t;\n"
        "typedef uint64_t cuuint64_t;\n"
        "typedef struct alignas(64) CUtensorMap_st { cuuint64_t opaque[16]; } CUtensorMap;\n"
        "typedef enum CUtensorMapDataType_enum { CU_TENSOR_MAP_DATA_TYPE_UINT64 = 5 } CUtensorMapDataType;\n"
        "typedef enum CUtensorMapInterleave_enum { CU_TENSOR_MAP_INTERLEAVE_NONE = 0 } CUtensorMapInterleave;\n"
        "typedef enum CUtensorMapSwizzle_enum { CU_TENSOR_MAP_SWIZZLE_NONE = 0 } CUtensorMapSwizzle;\n"
        "typedef enum CUtensorMapL2promotion_enum { CU_TENSOR_MAP_L2_PROMOTION_NONE = 0 } CUtensorMapL2promotion;\n"
        "typedef enum CUtensorMapFloatOOBfill_enum { CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0 } CUtensorMapFloatOOBfill;\n"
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
        "typedef int CUmemorytype;\n"
        "enum { CU_MEMORYTYPE_DEVICE = 2 };\n"
        "enum { CU_STREAM_MEM_OP_WAIT_VALUE_64 = 4, CU_STREAM_MEM_OP_WRITE_VALUE_64 = 5 };\n"
        "enum { CU_STREAM_WAIT_VALUE_GEQ = 0, CU_STREAM_WRITE_VALUE_DEFAULT = 0 };\n"
        "struct CUstreamMemOpWaitValueParams { int operation; CUdeviceptr address; uint64_t value64; unsigned int flags; CUdeviceptr alias; };\n"
        "struct CUstreamMemOpWriteValueParams { int operation; CUdeviceptr address; uint64_t value64; unsigned int flags; CUdeviceptr alias; };\n"
        "union CUstreamBatchMemOpParams { int operation; CUstreamMemOpWaitValueParams waitValue; CUstreamMemOpWriteValueParams writeValue; };\n"
        "struct CUDA_BATCH_MEM_OP_NODE_PARAMS { CUcontext ctx; unsigned int count; CUstreamBatchMemOpParams* paramArray; unsigned int flags; };\n"
        "struct CUDA_MEMCPY3D { size_t srcXInBytes, srcY, srcZ, srcLOD; CUmemorytype srcMemoryType; const void* srcHost; CUdeviceptr srcDevice; void* srcArray; void* reserved0; size_t srcPitch, srcHeight; "
        "size_t dstXInBytes, dstY, dstZ, dstLOD; CUmemorytype dstMemoryType; void* dstHost; CUdeviceptr dstDevice; void* dstArray; void* reserved1; size_t dstPitch, dstHeight; "
        "size_t WidthInBytes, Height, Depth; };\n"
        "struct CUDA_KERNEL_NODE_PARAMS { CUfunction func; unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes; void** kernelParams; void** extra; };\n"
        "enum { CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8, "
        "CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 11 };\n"
        "enum { CU_LAUNCH_ATTRIBUTE_COOPERATIVE = 1, CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 2, "
        "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 3 };\n"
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
        "CUresult cuGraphDestroy(CUgraph);\n"
        "CUresult cuGraphExecDestroy(CUgraphExec);\n"
        "CUresult cuGraphGetNodes(CUgraph, CUgraphNode*, size_t*);\n"
        "CUresult cuGraphKernelNodeGetParams(CUgraphNode, CUDA_KERNEL_NODE_PARAMS*);\n"
        "CUresult cuGraphExecKernelNodeSetParams(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS*);\n"
        "CUresult cuGraphExecMemcpyNodeSetParams(CUgraphExec, CUgraphNode, const CUDA_MEMCPY3D*, CUcontext);\n"
        "CUresult cuGraphExecBatchMemOpNodeSetParams(CUgraphExec, CUgraphNode, const CUDA_BATCH_MEM_OP_NODE_PARAMS*);\n"
        "CUresult cuGraphLaunch(CUgraphExec, CUstream);\n"
        "CUresult cuTensorMapEncodeTiled(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, "
        "const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, "
        "CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);\n"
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
        "#ifndef __launch_bounds__\n#define __launch_bounds__(...)\n#endif\n"
        "#ifndef __grid_constant__\n#define __grid_constant__\n#endif\n"
        "#ifndef __align__\n#define __align__(n) alignas(n)\n#endif\n"
        "#ifndef __shared__\n#define __shared__\n#endif\n"
        "typedef int cudaError_t;\n"
        "enum { cudaSuccess = 0, cudaDevAttrClockRate = 13 };\n"
        "enum cudaMemcpyKind { cudaMemcpyDeviceToDevice = 3 };\n"
        "enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0, cudaStreamCaptureModeRelaxed = 2 };\n"
        "enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };\n"
        "enum { cudaStreamNonBlocking = 1 };\n"
        "typedef CUstream cudaStream_t;\n"
        "typedef CUgraph cudaGraph_t;\n"
        "typedef CUgraphExec cudaGraphExec_t;\n"
        "typedef CUgraphNode cudaGraphNode_t;\n"
        "typedef struct CUevent_st* cudaEvent_t;\n"
        "struct cudaDeviceProp { int multiProcessorCount; int l2CacheSize; unsigned long sharedMemPerBlockOptin; int major; int minor; };\n"
        "const char* cudaGetErrorName(cudaError_t);\n"
        "const char* cudaGetErrorString(cudaError_t);\n"
        "cudaError_t cudaGetLastError();\n"
        "cudaError_t cudaGetDevice(int*);\n"
        "cudaError_t cudaFree(void*);\n"
        "cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);\n"
        "cudaError_t cudaDeviceGetAttribute(int*, int, int);\n"
        "cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);\n"
        "cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*);\n"
        "cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode);\n"
        "cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t*);\n"
        "cudaError_t cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, cudaGraphNode_t*, char*, size_t);\n"
        "cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);\n"
        "cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t);\n"
        "cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int);\n"
        "cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t);\n"
        "cudaError_t cudaEventDestroy(cudaEvent_t);\n"
        "cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int);\n"
    )
    (stub / "cuda_runtime.h").write_text("#pragma once\n#include <cuda_runtime_api.h>\n")
    (stub / "cuda_bf16.h").write_text(
        "#pragma once\n#include <vector_types.h>\n"
        "struct __nv_bfloat16 { unsigned short x; };\n"
        "struct __nv_bfloat162 { unsigned short x, y; };\n"
        "inline float2 __bfloat1622float2(__nv_bfloat162) { return {0.f, 0.f}; }\n"
        "inline __nv_bfloat162 __float22bfloat162_rn(float2) { return {0, 0}; }\n"
    )
    (stub / "cuda_fp16.h").write_text("#pragma once\nstruct __half { unsigned short x; };\nstruct __half2 { unsigned short x, y; };\n")
    (stub / "cuda_fp8.h").write_text("#pragma once\nstruct __nv_fp8_e4m3 { unsigned char x; };\n")
    (stub / "nccl.h").write_text(
        "#pragma once\n"
        "#define NCCL_VERSION_CODE 23207\n"
        "typedef int ncclResult_t;\n"
        "enum { ncclSuccess = 0 };\n"
        "typedef struct ncclComm* ncclComm_t;\n"
        "typedef struct ncclWindow* ncclWindow_t;\n"
        "const char* ncclGetErrorString(ncclResult_t);\n"
    )
    (stub / "nccl_device.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#include <nccl.h>\n"
        "struct ncclDevComm { int dummy; };\n"
        "struct ncclTeam { int dummy; };\n"
        "inline ncclTeam ncclTeamWorld(ncclDevComm) { return {}; }\n"
        "struct ncclGin_None {};\n"
        "struct ncclGin_SignalInc { uint32_t sig; };\n"
        "struct ncclGin {\n"
        "    ncclGin(ncclDevComm, int) {}\n"
        "    template <typename Sig>\n"
        "    void put(ncclTeam, int, ncclWindow_t, uint64_t, ncclWindow_t, uint64_t, size_t, Sig) {}\n"
        "    template <typename Sig>\n"
        "    void signal(ncclTeam, int, Sig) {}\n"
        "    uint64_t readSignal(uint32_t) { return 0; }\n"
        "};\n"
    )
    (stub / "ATen" / "cuda" / "CUDAContext.h").write_text(
        "#pragma once\n"
        "#include <cuda_runtime_api.h>\n"
        "namespace torch { struct Event; }\n"
        "namespace c10 { using DeviceIndex = signed char;\n"
        "struct Stream { void wait(const torch::Event&) const {} };\n"
        "namespace cuda {\n"
        "struct CUDAStream {\n"
        "    cudaStream_t stream() const { return nullptr; }\n"
        "    operator cudaStream_t() const { return nullptr; }\n"
        "    operator c10::Stream() const { return {}; }\n"
        "    c10::Stream unwrap() const { return {}; }\n"
        "};\n"
        "inline CUDAStream getStreamFromExternal(cudaStream_t, DeviceIndex) { return {}; }\n"
        "} }\n"
        "namespace at::cuda {\n"
        "using CUDAStream = c10::cuda::CUDAStream;\n"
        "inline c10::cuda::CUDAStream getCurrentCUDAStream(c10::DeviceIndex = -1) { return {}; }\n"
        "inline c10::cuda::CUDAStream getStreamFromPool(bool = false, c10::DeviceIndex = -1) { return {}; }\n"
        "inline c10::cuda::CUDAStream getStreamFromExternal(cudaStream_t s, int d) { return c10::cuda::getStreamFromExternal(s, static_cast<c10::DeviceIndex>(d)); }\n"
        "inline int current_device() { return 0; }\n"
        "}\n"
    )
    (stub / "ATen" / "cuda" / "CUDADataType.h").write_text("#pragma once\n")
    (stub / "c10" / "cuda" / "CUDAGuard.h").write_text(
        "#pragma once\n"
        "#include <ATen/cuda/CUDAContext.h>\n"
        "namespace c10::cuda {\n"
        "struct CUDAStreamGuard { explicit CUDAStreamGuard(CUDAStream) {} };\n"
        "}\n"
    )
    (stub / "torch" / "types.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#include <initializer_list>\n"
        "#include <ATen/cuda/CUDAContext.h>\n"
        "namespace torch {\n"
        "struct ScalarType { bool operator==(const ScalarType&) const { return true; } };\n"
        "struct Device { bool is_cuda() const { return true; } };\n"
        "constexpr Device kCUDA{};\n"
        "struct Event {\n"
        "    explicit Event(Device) {}\n"
        "    void record(c10::Stream) {}\n"
        "    void synchronize() {}\n"
        "    bool query() const { return true; }\n"
        "};\n"
        "struct TensorOptions { TensorOptions device(Device) const { return *this; } };\n"
        "inline TensorOptions dtype(ScalarType) { return {}; }\n"
        "struct IntArrayRef { IntArrayRef(std::initializer_list<int64_t>) {} bool operator==(const IntArrayRef&) const { return true; } };\n"
        "struct Tensor {\n"
        "    int64_t dim() const { return 3; }\n"
        "    int64_t size(int64_t) const { return 1; }\n"
        "    int64_t stride(int64_t) const { return 1; }\n"
        "    size_t element_size() const { return 2; }\n"
        "    void* data_ptr() const { return nullptr; }\n"
        "    Device device() const { return {}; }\n"
        "    bool is_contiguous() const { return true; }\n"
        "    ScalarType scalar_type() const { return {}; }\n"
        "    IntArrayRef sizes() const { return {}; }\n"
        "    Tensor contiguous() const { return *this; }\n"
        "    void record_stream(c10::Stream) const {}\n"
        "};\n"
        "inline Tensor empty(std::initializer_list<int64_t>, TensorOptions) { return {}; }\n"
        "}\n"
        "using torch::dtype;\n"
    )
    (stub / "torch" / "python.h").write_text("#pragma once\n#include <torch/types.h>\n#include <pybind11/pybind11.h>\n")


def test_cpp20_syntax_with_stubs():
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        print("[SKIP] No local C++ compiler found")
        return

    with tempfile.TemporaryDirectory(prefix="pace_wave2_sg_stubs_") as tmp:
        stub = Path(tmp)
        _write_cuda_stubs(stub)

        extra_args = []
        if sys.platform != "linux":
            shim_hdr = stub / "host_shim.h"
            shim_hdr.write_text('#pragma once\nextern "C" int pipe2(int pipefd[2], int flags);\n')
            extra_args = ["-include", str(shim_hdr)]

        # 1. Host C++20 syntax check for sg.cpp AND sgcomm.cpp
        for src_rel in ["csrc/collective/sg/sg.cpp", "csrc/collective/sg/sgcomm.cpp"]:
            cmd = [
                cxx,
                "-std=c++20",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                '-DPACE_BUILD_NCCL_INCLUDE_DIR="/usr/include"',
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

        # 2. Device JIT kernel syntax checks with minimal CUDA builtin stubs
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
        # Copy pace_jit headers and neutralize inline PTX asm volatile(...) statements so
        # host clang++ validates 100% of C++ template/type/signature logic across sm_90 & sm_100.
        jit_copy = stub / "jit_copy"
        shutil.copytree(PACE_JIT_DIR, jit_copy / "pace_jit")
        for cuh in (jit_copy / "pace_jit").rglob("*.cuh"):
            src = cuh.read_text(encoding="utf-8")
            src_no_asm = re.sub(r"\basm\s+(?:volatile\s*)?\(.*?\)\s*;", "((void)0);", src, flags=re.DOTALL)
            cuh.write_text(src_no_asm, encoding="utf-8")

        kernel_cases = [
            ("sg_tma_3d_host_pass", "#define PACE_SG_TMA3D_NLR 4\n#define PACE_SG_TMA3D_SCATTER_DIM 0\n#define PACE_SG_TMA3D_OUT_USE_3D 1\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("sg_tma_3d_sm90_s0g1", "#define __CUDA_ARCH__ 900\n#define PACE_SG_TMA3D_NLR 4\n#define PACE_SG_TMA3D_SCATTER_DIM 0\n#define PACE_SG_TMA3D_OUT_USE_3D 1\n#define PACE_SG_TMA3D_STAGES 5\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("sg_tma_3d_sm90_s1g0_flat", "#define __CUDA_ARCH__ 900\n#define PACE_SG_TMA3D_NLR 8\n#define PACE_SG_TMA3D_SCATTER_DIM 1\n#define PACE_SG_TMA3D_OUT_USE_3D 0\n#define PACE_SG_TMA3D_STAGES 6\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("sg_tma_3d_sm100_s1g0_3d", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_TMA3D_NLR 4\n#define PACE_SG_TMA3D_SCATTER_DIM 1\n#define PACE_SG_TMA3D_OUT_USE_3D 1\n#define PACE_SG_TMA3D_STAGES 5\n#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n"),
            ("sg_tma_1d_sm90", "#define __CUDA_ARCH__ 900\n#define PACE_SG_TMA_NLR 4\n#define PACE_SG_TMA_SCATTER_DIM 0\n#define PACE_SG_TMA_MODE 1\n#include <pace_jit/sg/sg_tma_kernel.cuh>\n"),
            ("sg_p2p_dense", "#define __CUDA_ARCH__ 900\n#define PACE_SG_NLR 4\n#define PACE_SG_GENERAL_STRIDED_H 0\n#include <pace_jit/sg/sg_thread_p2p_kernel.cuh>\n"),
            ("sg_p2p_gsh_s0g1", "#define __CUDA_ARCH__ 900\n#define PACE_SG_NLR 4\n#define PACE_SG_SCATTER_DIM 0\n#define PACE_SG_GENERAL_STRIDED_H 1\n#include <pace_jit/sg/sg_thread_p2p_kernel.cuh>\n"),
            ("sg_p2p_gsh_s1g0", "#define __CUDA_ARCH__ 1000\n#define PACE_SG_NLR 4\n#define PACE_SG_SCATTER_DIM 1\n#define PACE_SG_F8 0\n#define PACE_SG_UNIFIED_VIEW 0\n#define PACE_SG_GENERAL_STRIDED_H 1\n#include <pace_jit/sg/sg_thread_p2p_kernel.cuh>\n"),
            ("sg_mn_gsh", "#define __CUDA_ARCH__ 900\n#define PACE_SG_GENERAL_STRIDED_H 1\n#include <pace_jit/sg/sg_thread_multinode_kernel.cuh>\n"),
        ]
        for name, code in kernel_cases:
            tu = stub / f"{name}.cpp"
            tu.write_text(code)
            cmd = [
                cxx,
                "-std=c++20",
                "-fsyntax-only",
                "-Wno-unknown-pragmas",
                "-Wno-unused-function",
                "-Wno-unused-variable",
                f"-I{stub}",
                f"-I{jit_copy}",
                "-include",
                str(dev_shim),
                str(tu),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(
                    f"C++20 syntax check failed for JIT TU {name}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )

        print(
            f"[PASS] C++20 syntax check ({Path(cxx).name}) passed for sg.cpp, sgcomm.cpp, "
            f"and {len(kernel_cases)} JIT kernel TUs (3D TMA host+sm90+sm100, 1D TMA, ThreadCopy P2P/MN + general-3D)"
        )


def test_python_sgcomm_and_validator():
    sgcomm_py = PACE_ROOT / "pace" / "sg" / "sgcomm.py"
    ast.parse(sgcomm_py.read_text(encoding="utf-8"), filename=str(sgcomm_py))

    class FakeTensor:
        def __init__(self, shape, strides, esize=4, contiguous=None, ptr=0x10000):
            self._shape = tuple(shape)
            self._strides = tuple(strides)
            self._esize = esize
            self._ptr = ptr
            if contiguous is None:
                exp = []
                acc = 1
                for s in reversed(self._shape):
                    exp.append(acc)
                    acc *= s
                self._contig = self._strides == tuple(reversed(exp))
            else:
                self._contig = contiguous

        def is_contiguous(self):
            return self._contig

        def dim(self):
            return len(self._shape)

        def size(self, d):
            return self._shape[d]

        def stride(self):
            return self._strides

        def element_size(self):
            return self._esize

        def data_ptr(self):
            return self._ptr

    saved = {k: sys.modules.get(k) for k in ("torch", "torch.distributed", "pace_cpp", "pace", "pace.utils", "pace.sg")}
    try:
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = FakeTensor
        torch_mod.Stream = object
        torch_dist = types.ModuleType("torch.distributed")
        torch_dist.ProcessGroup = object
        torch_mod.distributed = torch_dist

        class _Props:
            def __init__(self, major):
                self.major = major

        cur_major = [10]
        torch_mod.cuda = types.SimpleNamespace(
            Stream=object,
            get_device_properties=lambda _idx: _Props(cur_major[0]),
        )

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

        sg_pkg = types.ModuleType("pace.sg")
        sg_pkg.__path__ = [str(PACE_ROOT / "pace" / "sg")]
        sys.modules["pace.sg"] = sg_pkg

        sgcomm_spec = importlib.util.spec_from_file_location("pace.sg.sgcomm", sgcomm_py)
        sgcomm_mod = importlib.util.module_from_spec(sgcomm_spec)
        sys.modules["pace.sg.sgcomm"] = sgcomm_mod
        sgcomm_spec.loader.exec_module(sgcomm_mod)

        SGComm = sgcomm_mod.SGComm
        SGZeroSMConfig = utils_mod.SGZeroSMConfig

        # 1. SGZeroSMConfig defaults
        z = SGZeroSMConfig()
        assert (z.use_graph, z.force_graph_capture, z.min_graph_nodes, z.d2d_over_p2p) == (False, False, 32, False)

        # 2. get_recommended_config with num_sms=0 (single-node & multi-node)
        c0_sn = SGComm.get_recommended_config(4, 4, num_sms=0)
        assert (c0_sn.slot_unroll, c0_sn.nvl_ring_size, c0_sn.rdma_ring_size, c0_sn.num_sms) == (1024, 2, 0, 0)

        c0_mn = SGComm.get_recommended_config(8, 16, num_sms=0)
        assert (c0_mn.slot_unroll, c0_mn.nvl_ring_size, c0_mn.rdma_ring_size, c0_mn.num_sms) == (256, 4, 4, 0)

        # 3. get_recommended_config with default num_sms=32 and custom num_sms
        cur_major[0] = 10  # Blackwell
        c_bw = SGComm.get_recommended_config(4, 4)
        assert (c_bw.slot_unroll, c_bw.nvl_ring_size, c_bw.rdma_ring_size, c_bw.num_sms) == (16, 4, 2, 32)
        c_bw16 = SGComm.get_recommended_config(4, 4, num_sms=16)
        assert (c_bw16.slot_unroll, c_bw16.nvl_ring_size, c_bw16.rdma_ring_size, c_bw16.num_sms) == (16, 4, 2, 16)

        cur_major[0] = 9  # Hopper
        c_h100 = SGComm.get_recommended_config(8, 8)
        assert (c_h100.slot_unroll, c_h100.nvl_ring_size, c_h100.rdma_ring_size, c_h100.num_sms) == (4, 4, 2, 32)

        c_mn = SGComm.get_recommended_config(8, 16)
        assert (c_mn.slot_unroll, c_mn.nvl_ring_size, c_mn.rdma_ring_size, c_mn.num_sms) == (16, 4, 4, 32)

        # 4. _validate_sg_input checks — general 3D non-contiguous contract
        v = SGComm.__new__(SGComm)
        # Valid layouts:
        v._validate_sg_input(FakeTensor((8, 16, 32), (512, 32, 1), esize=4), 0)          # contiguous
        v._validate_sg_input(FakeTensor((8, 16, 32), (3 * 16 * 32, 32, 1), esize=4), 0)  # strided-S qkv[:, 0, :, :] fp32
        v._validate_sg_input(FakeTensor((8, 16, 16), (3 * 16 * 16, 16, 1), esize=2), 0)  # strided-S qkv[:, 0, :, :] bf16
        v._validate_sg_input(FakeTensor((8, 16, 32), (3 * 16 * 32, 3 * 32, 1), esize=2), 0)  # strided-H qkv[:, :, 0, :] bf16
        v._validate_sg_input(FakeTensor((8, 16, 32), (6 * 16 * 32, 2 * 32, 1), esize=2), 0)  # strided-S+H bf16
        v._validate_sg_input(FakeTensor((8, 16, 32), (32, 8 * 32, 1), esize=2), 0)       # transposed (H, S, D).transpose(0, 1)
        v._validate_sg_input(FakeTensor((1, 16, 32), (0, 64, 1), esize=2), 0)            # size-1 dim0 with stride 0
        v._validate_sg_input(FakeTensor((8, 1, 32), (64, 0, 1), esize=2), 0)             # size-1 dim1 with stride 0

        def expect_err(t, idx, pat):
            try:
                v._validate_sg_input(t, idx)
            except ValueError as exc:
                assert re.search(pat, str(exc)), f"Error {exc!r} did not match {pat!r}"
                return
            raise AssertionError(f"Expected ValueError matching {pat!r}")

        # Invalid layouts:
        expect_err(FakeTensor((8, 16, 16), (512, 32, 2), esize=4), 0, "stride.2.")
        expect_err(FakeTensor((8, 8, 32), (512, 33, 1), esize=4), 0, "stride.1..element_size")
        expect_err(FakeTensor((8, 8, 32), (512, -32, 1), esize=4), 0, "stride.1.")
        expect_err(FakeTensor((8, 8, 32), (512, 0, 1), esize=4), 0, "stride.1.")
        expect_err(FakeTensor((4, 16, 32), (-512, 32, 1), esize=4), 0, "stride.0.")
        expect_err(FakeTensor((4, 16, 32), (0, 32, 1), esize=4), 0, "stride.0.")
        expect_err(FakeTensor((2, 16, 32), (16 * 32 + 1, 32, 1), esize=4), 0, "stride.0..element_size")
        expect_err(FakeTensor((2, 16, 6), (2 * 16 * 6, 6, 1), esize=4), 0, "size.2..element_size")
        expect_err(FakeTensor((8, 16, 32), (3 * 16 * 32, 32, 1), esize=4, ptr=0x10008), 0, "data_ptr")
        expect_err(FakeTensor((8, 16, 4, 2), (256, 16, 4, 2), esize=4), 0, "3-D")
        expect_err(FakeTensor((8, 16, 16), (512, 32, 2), esize=4), 2, "input 2")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    print("[PASS] Python SGComm syntax, get_recommended_config (SM & 0SM), SGZeroSMConfig, and general 3D _validate_sg_input verified")


def _select_tma3d_box(S_chunk, H_chunk, D_bytes, scatter_dim, slot_bytes):
    """Exact mirror of sg.cpp Path 0 box selection."""
    kChunkBytes = 16384
    assert D_bytes >= 16 and D_bytes % 16 == 0 and (D_bytes // 8) <= 256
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


def test_tma3d_tiling_and_threadcopy_math_simulation():
    """Bit-exact functional simulation of 3D TMA box/coordinate/OOB logic & ThreadCopy sg_general_3d_offset."""
    # Test matrix: (S, H, D_bytes, Nlr, scatter_dim, num_sms, slot_bytes, layout_kind)
    cases = [
        # Standard attention shapes (s0g1 and s1g0)
        (32, 8, 256, 4, 0, 4, 65536, "contiguous"),
        (32, 8, 256, 4, 1, 4, 65536, "contiguous"),
        # Strided-S (qkv[:, 0, :, :])
        (28, 8, 256, 4, 0, 6, 65536, "strided_s"),
        (28, 8, 256, 4, 1, 6, 65536, "strided_s"),
        # Strided-H (qkv[:, :, 0, :])
        (24, 8, 128, 4, 0, 4, 65536, "strided_h"),
        (24, 8, 128, 4, 1, 4, 65536, "strided_h"),
        # Transposed (H, S, D).transpose(0, 1) where stride_s < stride_h
        (20, 8, 128, 4, 0, 4, 65536, "transposed"),
        (20, 8, 128, 4, 1, 4, 65536, "transposed"),
        # Tail S_chunk % box_S != 0 (s0g1: S_sub = 25, box_S = 8; s1g0: S = 25, box_S = 16)
        (100, 8, 256, 4, 0, 8, 65536, "transposed"),
        (25, 8, 256, 4, 1, 8, 65536, "strided_h"),
        # Multi-H-tile: H_chunk * D_bytes > 16384 (box_H < H_chunk)
        (12, 96, 256, 2, 0, 4, 65536, "strided_h"),    # H_chunk=96, box_H=48 (2 h-tiles), box_S=1
        (12, 90, 512, 2, 1, 4, 65536, "strided_s"),    # H_chunk=45, box_H=15 (3 h-tiles), box_S=2 (divides 12)
        (7, 90, 512, 2, 1, 4, 65536, "transposed"),    # H_chunk=45, box_H=15, S=7 prime -> box_S=1
        # Fewer tiles than num_sms (idle SMs)
        (4, 4, 256, 4, 0, 16, 65536, "strided_h"),
        (4, 4, 256, 4, 1, 16, 65536, "transposed"),
    ]

    for S, H, D_bytes, Nlr, sdim, num_sms, slot_bytes, layout_kind in cases:
        D_f4 = D_bytes // 16
        assert D_f4 >= 1

        # Define strides in units of 16B float4s
        if layout_kind == "contiguous":
            st_h_f4 = D_f4
            st_s_f4 = H * D_f4
        elif layout_kind == "strided_s":
            st_h_f4 = D_f4
            st_s_f4 = 3 * H * D_f4
        elif layout_kind == "strided_h":
            st_h_f4 = 3 * D_f4
            st_s_f4 = 3 * H * D_f4
        elif layout_kind == "transposed":
            st_s_f4 = D_f4
            st_h_f4 = S * D_f4
        else:
            raise ValueError(layout_kind)

        # Build distinct synthetic buffers per rank
        buf_len_f4 = (S - 1) * st_s_f4 + (H - 1) * st_h_f4 + D_f4 + 64
        in_bufs = []
        for r in range(Nlr):
            buf = [None] * buf_len_f4
            for s in range(S):
                for h in range(H):
                    for d in range(D_f4):
                        buf[s * st_s_f4 + h * st_h_f4 + d] = (r, s, h, d)
            in_bufs.append(buf)

        S_chunk = (S // Nlr) if sdim == 0 else S
        H_chunk = H if sdim == 0 else (H // Nlr)
        out_S = S_chunk if sdim == 0 else (S_chunk * Nlr)
        out_H = (H_chunk * Nlr) if sdim == 0 else H_chunk

        # Reference output per rank (contiguous (out_S, out_H, D_f4))
        expected = []
        for r in range(Nlr):
            ref = [None] * (out_S * out_H * D_f4)
            for s in range(out_S):
                for h in range(out_H):
                    for d in range(D_f4):
                        if sdim == 0:
                            src_r = h // H_chunk
                            src_s = r * S_chunk + s
                            src_h = h % H_chunk
                        else:
                            src_r = s // S_chunk
                            src_s = s % S_chunk
                            src_h = r * H_chunk + h
                        ref[(s * out_H + h) * D_f4 + d] = (src_r, src_s, src_h, d)
            expected.append(ref)

        # ---- 1. Simulate 3D TMA kernel ----
        box_H, box_S, tile_row_bytes, tile_bytes, out_use_3d = _select_tma3d_box(
            S_chunk, H_chunk, D_bytes, sdim, slot_bytes
        )
        num_h_tiles = H_chunk // box_H
        total_s_tiles = math.ceil(S_chunk / box_S)
        total_tiles = total_s_tiles * num_h_tiles
        tiles_per_slot = slot_bytes // tile_bytes
        assert tiles_per_slot >= 1

        def sim_tma_load_3d(buf, c1, c2):
            # Loads full box (box_S, box_H, D_f4) with OOB zero-fill at [0, H) x [0, S)
            smem = []
            for ds in range(box_S):
                gs = c2 + ds
                for dh in range(box_H):
                    gh = c1 + dh
                    for dd in range(D_f4):
                        if 0 <= gs < S and 0 <= gh < H:
                            val = buf[gs * st_s_f4 + gh * st_h_f4 + dd]
                            assert val is not None, f"TMA load read uninitialized pad at ({gs},{gh},{dd})"
                            smem.append(val)
                        else:
                            smem.append(("OOB_ZERO",))
            return smem

        def sim_tma_store_3d(out_buf, smem, c1, c2):
            # Stores box (box_S, box_H, D_f4) with OOB drop outside [0, out_H) x [0, out_S)
            idx = 0
            for ds in range(box_S):
                gs = c2 + ds
                for dh in range(box_H):
                    gh = c1 + dh
                    for dd in range(D_f4):
                        val = smem[idx]
                        idx += 1
                        if 0 <= gs < out_S and 0 <= gh < out_H:
                            pos = (gs * out_H + gh) * D_f4 + dd
                            assert out_buf[pos] is None, f"Double-write/overwrite bug at out ({gs},{gh},{dd})"
                            out_buf[pos] = val

        tma_outs = [[None] * (out_S * out_H * D_f4) for _ in range(Nlr)]
        for sm_id in range(num_sms):
            tile_start, tile_end = _get_work_range(total_tiles, num_sms, sm_id)
            sm_tiles = tile_end - tile_start
            seg_batch = math.ceil(sm_tiles / tiles_per_slot) if sm_tiles > 0 else 0

            # Self-copy (Warps 4 & 5)
            for r in range(Nlr):
                for ti in range(tile_start, tile_end):
                    s_tile = ti // num_h_tiles
                    h_tile = ti % num_h_tiles
                    s_off = s_tile * box_S
                    h_off = h_tile * box_H
                    in_c1 = (r * H_chunk + h_off) if sdim == 1 else h_off
                    in_c2 = (r * S_chunk + s_off) if sdim == 0 else s_off
                    smem = sim_tma_load_3d(in_bufs[r], in_c1, in_c2)
                    if out_use_3d:
                        out_c1 = (r * H_chunk + h_off) if sdim == 0 else h_off
                        out_c2 = s_off if sdim == 0 else (r * S_chunk + s_off)
                        sim_tma_store_3d(tma_outs[r], smem, out_c1, out_c2)
                    else:
                        valid_s = min(box_S, S_chunk - s_off)
                        valid_f4 = valid_s * (tile_row_bytes // 16)
                        base = (r * S_chunk + s_off) * (tile_row_bytes // 16)
                        for j in range(valid_f4):
                            assert tma_outs[r][base + j] is None
                            tma_outs[r][base + j] = smem[j]

            # Peer Send (Warps 0 & 1) -> staging -> Recv (Warps 2 & 3)
            for slot_idx in range(seg_batch):
                t0 = tile_start + slot_idx * tiles_per_slot
                nt = min(tiles_per_slot, tile_end - t0)
                staging = {}  # (dst_peer, src_peer) -> dict[k -> list]
                for src_r in range(Nlr):
                    for p in range(Nlr - 1):
                        dst_r = (src_r + 1 + ((p + sm_id) % (Nlr - 1))) % Nlr
                        slot_buf = {}
                        for k in range(nt):
                            ti = t0 + k
                            s_tile = ti // num_h_tiles
                            h_tile = ti % num_h_tiles
                            s_off = s_tile * box_S
                            h_off = h_tile * box_H
                            in_c1 = (dst_r * H_chunk + h_off) if sdim == 1 else h_off
                            in_c2 = (dst_r * S_chunk + s_off) if sdim == 0 else s_off
                            smem = sim_tma_load_3d(in_bufs[src_r], in_c1, in_c2)
                            valid_s = min(box_S, S_chunk - s_off)
                            valid_f4 = valid_s * (tile_row_bytes // 16)
                            slot_buf[k] = smem[:valid_f4]
                        staging[(dst_r, src_r)] = slot_buf

                for dst_r in range(Nlr):
                    for p in range(Nlr - 1):
                        src_r = (dst_r + Nlr - 1 - ((p + sm_id) % (Nlr - 1))) % Nlr
                        slot_buf = staging[(dst_r, src_r)]
                        for k in range(nt):
                            ti = t0 + k
                            s_tile = ti // num_h_tiles
                            h_tile = ti % num_h_tiles
                            s_off = s_tile * box_S
                            h_off = h_tile * box_H
                            # Recv 1D load into recv_smem (full tile_bytes allocation; trailing bytes arbitrary)
                            recv_smem = list(slot_buf[k]) + [("GARBAGE",)] * (tile_bytes // 16 - len(slot_buf[k]))
                            if out_use_3d:
                                out_c1 = (src_r * H_chunk + h_off) if sdim == 0 else h_off
                                out_c2 = s_off if sdim == 0 else (src_r * S_chunk + s_off)
                                sim_tma_store_3d(tma_outs[dst_r], recv_smem, out_c1, out_c2)
                            else:
                                valid_s = min(box_S, S_chunk - s_off)
                                valid_f4 = valid_s * (tile_row_bytes // 16)
                                base = (src_r * S_chunk + s_off) * (tile_row_bytes // 16)
                                for j in range(valid_f4):
                                    assert tma_outs[dst_r][base + j] is None
                                    tma_outs[dst_r][base + j] = recv_smem[j]

        for r in range(Nlr):
            assert tma_outs[r] == expected[r], (
                f"3D TMA simulation mismatch for case {(S, H, D_bytes, Nlr, sdim, layout_kind)} rank={r}"
            )

        # ---- 2. Simulate ThreadCopy sg_general_3d_offset ----
        in_Z = (S_chunk * H_chunk * D_bytes) if sdim == 0 else (H_chunk * D_bytes)
        out_Z = (H_chunk * D_bytes) if sdim == 0 else (S_chunk * H_chunk * D_bytes)
        total_f4 = (S_chunk * H_chunk * D_bytes) // 16
        stride_s_bytes = st_s_f4 * 16
        stride_h_bytes = st_h_f4 * 16

        tc_outs = [[None] * (out_S * out_H * D_f4) for _ in range(Nlr)]
        for src_r in range(Nlr):
            for dst_r in range(Nlr):
                for local_f4 in range(total_f4):
                    local_byte = local_f4 * 16
                    if sdim == 0:
                        s_sub = in_Z // out_Z
                        s_local = local_byte // out_Z
                        rem_hd = local_byte - s_local * out_Z
                        s_idx = dst_r * s_sub + s_local
                        h_idx = rem_hd // D_bytes
                        d_byte = rem_hd - h_idx * D_bytes
                    else:
                        h_sub = in_Z // D_bytes
                        s_idx = local_byte // in_Z
                        rem_hd = local_byte - s_idx * in_Z
                        h_local = rem_hd // D_bytes
                        h_idx = dst_r * h_sub + h_local
                        d_byte = rem_hd - h_local * D_bytes
                    in_byte_off = s_idx * stride_s_bytes + h_idx * stride_h_bytes + d_byte
                    val = in_bufs[src_r][in_byte_off // 16]

                    # Store into dst_r's output (matching sg_unified_st)
                    if sdim == 1:  # dst flat
                        out_f4 = src_r * (out_Z // 16) + local_f4
                    else:  # dst strided
                        x_coord = local_byte // out_Z
                        z_byte = local_byte - x_coord * out_Z
                        out_f4 = (x_coord * Nlr * out_Z + src_r * out_Z + z_byte) // 16
                    assert tc_outs[dst_r][out_f4] is None
                    tc_outs[dst_r][out_f4] = val

        for r in range(Nlr):
            assert tc_outs[r] == expected[r], (
                f"ThreadCopy general-3D simulation mismatch for case {(S, H, D_bytes, Nlr, sdim, layout_kind)} rank={r}"
            )

    print(f"[PASS] Bit-exact 3D TMA tiling/OOB & ThreadCopy general-3D simulations passed ({len(cases)} cases)")


def main():
    test_sg_jit_headers()
    test_legacy_files_removed_and_sg_cpp_clean()
    test_cpp20_syntax_with_stubs()
    test_python_sgcomm_and_validator()
    test_tma3d_tiling_and_threadcopy_math_simulation()
    print("\nAll Wave 2 SG + 3D TMA host-side verification checks PASSED.")


if __name__ == "__main__":
    main()
