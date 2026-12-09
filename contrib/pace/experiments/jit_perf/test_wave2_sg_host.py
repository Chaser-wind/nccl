#!/usr/bin/env python3
"""Host-side (pure-CPU) verification suite for PACE Wave 2 SG migration."""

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

    # Check ALL pace_jit headers (including sg/) for angle-bracket cleanliness & acyclicity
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

    for fname, kname in expected_kernels.items():
        text = (SG_JIT_DIR / fname).read_text(encoding="utf-8")
        n_ext_c = len(global_pat.findall(text))
        n_any = len(any_global_pat.findall(text))
        assert n_ext_c == 1 and n_any == 1, (
            f"{fname}: expected exactly 1 extern \"C\" __global__ kernel, got ext_c={n_ext_c}, any={n_any}"
        )
        assert kname in text, f"{fname}: expected kernel symbol {kname}"

    # Verify TMA kernel PTX correctness & Wave 3 hybrid N=6 architecture
    tma_text = (SG_JIT_DIR / "sg_tma_kernel.cuh").read_text(encoding="utf-8")
    assert "fence.proxy.async.global;" in tma_text
    assert "fence.proxy.async.release.global;" not in tma_text
    assert "tma_store_wait_complete<0>()" in tma_text
    assert "tma_ring_store_chunk<kFlatStages, 1>" in tma_text
    assert "self_copy_warp" in tma_text
    assert "unpack_smem_to_strided_out" in tma_text
    assert "pack_strided_in_to_smem" in tma_text

    # Verify multi-node kernel kLogZ support
    mn_text = (SG_JIT_DIR / "sg_thread_multinode_kernel.cuh").read_text(encoding="utf-8")
    assert "PACE_SG_LOG_Z" in mn_text
    assert "constexpr bool kLogZ = (PACE_SG_LOG_Z != 0);" in mn_text

    # Verify multi-node cord kernel partial-slot RDMA put fix
    cord_text = (SG_JIT_DIR / "sg_zero_sm_cord_kernel.cuh").read_text(encoding="utf-8")
    assert "last_slot_bytes" in cord_text
    assert "ncclGin_None{}" in cord_text

    print(
        f"[PASS] SG JIT headers ({len(found_files)} files): zero quoted includes, "
        f"all tracked includes resolve & acyclic, exactly 1 extern \"C\" __global__ per kernel TU"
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
    assert len(embedded) >= 4, f"Expected >= 4 JIT kernel includes in sg.cpp, found {embedded}"
    for inc in embedded:
        assert (JIT_INCLUDE_ROOT / inc).is_file(), f"sg.cpp references missing JIT header <{inc}>"

    # Key Wave 2 features present in sg.cpp & sgcomm.cpp
    assert "resolve_kernel_backend" in text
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

    print(f"[PASS] Legacy SG files removed; sg.cpp is pure C++20 and references {len(embedded)} valid JIT headers")


def test_cpp20_syntax_with_stubs():
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        print("[SKIP] No local C++ compiler found")
        return

    with tempfile.TemporaryDirectory(prefix="pace_wave2_sg_stubs_") as tmp:
        stub = Path(tmp)
        (stub / "ATen" / "cuda").mkdir(parents=True)
        (stub / "c10" / "cuda").mkdir(parents=True)
        (stub / "pybind11").mkdir(parents=True)

        (stub / "pybind11" / "pybind11.h").write_text(
            "#pragma once\n"
            "inline int Py_IsInitialized() { return 1; }\n"
            "inline int PyGILState_Check() { return 0; }\n"
            "namespace pybind11 { struct gil_scoped_release {}; }\n"
        )
        (stub / "vector_types.h").write_text(
            "#pragma once\n"
            "struct alignas(16) int4 { int x, y, z, w; };\n"
            "struct alignas(16) float4 { float x, y, z, w; };\n"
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
        )
        (stub / "cuda_runtime.h").write_text("#pragma once\n#include <cuda_runtime_api.h>\n")
        (stub / "nccl.h").write_text(
            "#pragma once\n"
            "#define NCCL_VERSION_CODE 23207\n"
            "typedef int ncclResult_t;\n"
            "enum { ncclSuccess = 0 };\n"
            "typedef struct ncclWindow* ncclWindow_t;\n"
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
            str(PACE_ROOT / "csrc" / "collective" / "sg" / "sg.cpp"),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(
                f"C++20 syntax check failed for sg.cpp:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        print(f"[PASS] C++20 syntax check ({Path(cxx).name}) passed for csrc/collective/sg/sg.cpp")


def test_python_sgcomm_and_validator():
    sgcomm_py = PACE_ROOT / "pace" / "sg" / "sgcomm.py"
    ast.parse(sgcomm_py.read_text(encoding="utf-8"), filename=str(sgcomm_py))

    # Create lightweight fake tensor for pure-CPU validator tests if torch is absent,
    # or use real torch if available.
    class FakeTensor:
        def __init__(self, shape, strides, esize=4, contiguous=None):
            self._shape = tuple(shape)
            self._strides = tuple(strides)
            self._esize = esize
            if contiguous is None:
                # Row-major check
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

        # Create package hierarchy so relative import `from ..utils import ...` works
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

        # 4. _validate_sg_input checks
        v = SGComm.__new__(SGComm)
        v._validate_sg_input(FakeTensor((8, 16, 32), (512, 32, 1), esize=4), 0)  # contiguous
        v._validate_sg_input(FakeTensor((8, 16, 32), (3 * 16 * 32, 32, 1), esize=4), 0)  # valid strided QKV fp32
        v._validate_sg_input(FakeTensor((8, 16, 16), (3 * 16 * 16, 16, 1), esize=2), 0)  # valid strided QKV bf16

        def expect_err(t, idx, pat):
            try:
                v._validate_sg_input(t, idx)
            except ValueError as exc:
                assert re.search(pat, str(exc)), f"Error {exc!r} did not match {pat!r}"
                return
            raise AssertionError(f"Expected ValueError matching {pat!r}")

        expect_err(FakeTensor((8, 16, 16), (512, 32, 2), esize=4), 0, "stride.2.")
        expect_err(FakeTensor((8, 8, 32), (512, 64, 1), esize=4), 0, "stride.1.")
        expect_err(FakeTensor((4, 16, 32), (16 * 32 - 1, 32, 1), esize=4), 0, "stride.0.")
        expect_err(FakeTensor((2, 16, 32), (16 * 32 + 1, 32, 1), esize=4), 0, "stride.0..element_size")
        expect_err(FakeTensor((2, 16, 6), (2 * 16 * 6, 6, 1), esize=4), 0, "size.2..element_size")
        expect_err(FakeTensor((8, 16, 4, 2), (256, 16, 4, 2), esize=4), 0, "3-D")
        expect_err(FakeTensor((8, 16, 16), (512, 32, 2), esize=4), 2, "input 2")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    print("[PASS] Python SGComm syntax, get_recommended_config (SM & 0SM), SGZeroSMConfig, and _validate_sg_input verified")


def main():
    test_sg_jit_headers()
    test_legacy_files_removed_and_sg_cpp_clean()
    test_cpp20_syntax_with_stubs()
    test_python_sgcomm_and_validator()
    print("\nAll Wave 2 SG host-side verification checks PASSED.")


if __name__ == "__main__":
    main()
