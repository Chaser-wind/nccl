#!/usr/bin/env python3
"""Host-side (pure-CPU) verification suite for PACE Wave 1 DeepJIT infrastructure."""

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
JIT_INCLUDE_ROOT = PACE_ROOT / "pace" / "include"
PACE_JIT_DIR = JIT_INCLUDE_ROOT / "pace_jit"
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


def test_jit_headers_and_include_graph():
    expected = {
        "configs.cuh",
        "common.cuh",
        "math.cuh",
        "mem.cuh",
        "comm.cuh",
        "sync_kernel.cuh",
    }
    assert PACE_JIT_DIR.is_dir(), f"Missing {PACE_JIT_DIR}"
    found_files = sorted(PACE_JIT_DIR.rglob("*.cuh"))
    found_names = {p.relative_to(PACE_JIT_DIR).as_posix() for p in found_files}
    missing = expected - found_names
    assert not missing, f"Missing expected pace_jit headers: {missing}"

    graph = {}
    for hdr in found_files:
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

    # Cycle detection (DFS)
    visiting = set()
    visited = set()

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

    # Also verify sync.cpp's inline kernel source conforms to DeepJIT parser rules
    sync_cpp = PACE_ROOT / "csrc" / "device" / "sync.cpp"
    assert sync_cpp.is_file(), "Missing csrc/device/sync.cpp"
    assert not (PACE_ROOT / "csrc" / "device" / "sync.cu").exists(), "Old csrc/device/sync.cu still exists"
    sync_text = sync_cpp.read_text(encoding="utf-8")
    assert "#include <pace_jit/sync_kernel.cuh>" in sync_text
    assert parse_deep_jit_include("#include <pace_jit/sync_kernel.cuh>") == "pace_jit/sync_kernel.cuh"

    print(f"[PASS] JIT headers ({len(found_files)} files): zero quoted includes, all tracked includes resolve, acyclic")


def test_vendored_deep_jit():
    assert (VENDORED_DJ_ROOT / "LICENSE").is_file(), "Missing vendored DeepJIT LICENSE"
    dj_inc = VENDORED_DJ_ROOT / "include" / "deep_jit"
    assert not (dj_inc / "backend" / "ascend").exists(), "Ascend backend must not be vendored"

    for rel in [
        "python_api.hpp",
        "runtime/config.hpp",
        "runtime/precompiler.hpp",
        "runtime/runtime.hpp",
        "cache/disk.hpp",
        "cache/memory.hpp",
        "backend/cuda/backend.hpp",
        "backend/cuda/device.hpp",
        "backend/cuda/driver.hpp",
        "backend/cuda/kernel.hpp",
        "backend/cuda/options.hpp",
        "backend/cuda/stable_torch_utils.h",
        "utils/gil.hpp",
        "utils/parser.hpp",
        "utils/exception.hpp",
    ]:
        assert (dj_inc / rel).is_file(), f"Missing vendored DeepJIT header: {rel}"

    stable_hdr = (dj_inc / "backend" / "cuda" / "stable_torch_utils.h").read_text(encoding="utf-8")
    assert "defined(TORCH_TARGET_VERSION) && __has_include(<torch/csrc/stable/accelerator.h>)" in stable_hdr
    assert "ATen/cuda/CUDAContext.h" in stable_hdr
    assert "at::cuda::getCurrentCUDAStream().stream()" in stable_hdr

    backend_hdr = (dj_inc / "backend" / "cuda" / "backend.hpp").read_text(encoding="utf-8")
    assert "minor >= 4" in backend_hdr
    assert "12.9" not in backend_hdr.split("DJ_HOST_ASSERT(major > 12")[1].splitlines()[0]

    gil_hdr = (dj_inc / "utils" / "gil.hpp").read_text(encoding="utf-8")
    assert "Py_IsInitialized()" in gil_hdr and "PyGILState_Check()" in gil_hdr

    print("[PASS] Vendored DeepJIT layout and compatibility patches verified")


def test_python_configs_and_syntax():
    py_files = [
        PACE_ROOT / "setup.py",
        PACE_ROOT / "pace" / "__init__.py",
        PACE_ROOT / "pace" / "utils.py",
        PACE_ROOT / "pace" / "ag" / "agcomm.py",
        PACE_ROOT / "pace" / "rs" / "rscomm.py",
        PACE_ROOT / "pace" / "sg" / "sgcomm.py",
    ]
    for path in py_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    # AST & content checks on setup.py
    setup_src = (PACE_ROOT / "setup.py").read_text(encoding="utf-8")
    assert "'-std=c++20'" in setup_src
    assert "'csrc/jit/pace_jit.cpp'" in setup_src
    assert "'csrc/device/sync.cpp'" in setup_src
    assert "'csrc/device/sync.cu'" not in setup_src
    assert "csrc/third_party/deep_jit/include" in setup_src
    assert "PACE_BUILD_NCCL_INCLUDE_DIR" in setup_src
    assert "package_data" in setup_src
    assert "include/pace_jit/*.cuh" in setup_src

    # Verify pace/__init__.py invokes pace_cpp.init_jit
    init_src = (PACE_ROOT / "pace" / "__init__.py").read_text(encoding="utf-8")
    assert "pace_cpp.init_jit(" in init_src

    # Load pace/utils.py with lightweight stubs for torch & pace_cpp to run unit tests
    saved = {k: sys.modules.get(k) for k in ("torch", "torch.distributed", "pace_cpp")}
    try:
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = object
        torch_mod.Stream = object
        torch_dist = types.ModuleType("torch.distributed")
        torch_dist.ProcessGroup = object
        torch_mod.distributed = torch_dist
        torch_cuda = types.SimpleNamespace(Stream=object)
        torch_mod.cuda = torch_cuda

        pace_cpp_mod = types.ModuleType("pace_cpp")
        pace_cpp_mod.EventHandle = object

        sys.modules["torch"] = torch_mod
        sys.modules["torch.distributed"] = torch_dist
        sys.modules["pace_cpp"] = pace_cpp_mod

        spec = importlib.util.spec_from_file_location("pace_utils_test", PACE_ROOT / "pace" / "utils.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # SGZeroSMConfig defaults
        sgz = mod.SGZeroSMConfig()
        assert sgz.use_graph is False
        assert sgz.force_graph_capture is False
        assert sgz.min_graph_nodes == 32
        assert sgz.d2d_over_p2p is False

        # CommConfig defaults and positional backwards-compatibility
        c_def = mod.CommConfig()
        assert c_def.kernel_backend == "auto"
        assert c_def.kernel_backend_code() == 0
        assert isinstance(c_def.sg_zero_sm, mod.SGZeroSMConfig)

        c_pos = mod.CommConfig(64, 2, 2, 8)
        assert (c_pos.slot_unroll, c_pos.nvl_ring_size, c_pos.rdma_ring_size, c_pos.num_sms) == (64, 2, 2, 8)
        assert c_pos.kernel_backend_code() == 0

        assert mod.CommConfig(kernel_backend="auto").kernel_backend_code() == 0
        assert mod.CommConfig(kernel_backend="tma").kernel_backend_code() == 1
        assert mod.CommConfig(kernel_backend="thread").kernel_backend_code() == 2

        # Validation on init
        try:
            mod.CommConfig(kernel_backend="invalid")
            raise AssertionError("Expected ValueError for invalid kernel_backend")
        except ValueError:
            pass

        # Validation on post-init mutation
        c_mut = mod.CommConfig()
        c_mut.kernel_backend = "bogus"
        try:
            c_mut.kernel_backend_code()
            raise AssertionError("Expected ValueError for mutated invalid kernel_backend")
        except ValueError:
            pass
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    print("[PASS] Python syntax, setup.py AST, SGZeroSMConfig, CommConfig, and kernel_backend_code() verified")


def test_cpp20_syntax_with_stubs():
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        print("[SKIP] No local C++ compiler found")
        return

    with tempfile.TemporaryDirectory(prefix="pace_wave1_stubs_") as tmp:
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
            "struct dim3 { unsigned int x, y, z; "
            "constexpr dim3(unsigned int vx=1, unsigned int vy=1, unsigned int vz=1) : x(vx), y(vy), z(vz) {} };\n"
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
            "cudaError_t cudaFree(void*);\n"
            "cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);\n"
            "cudaError_t cudaDeviceGetAttribute(int*, int, int);\n"
        )
        (stub / "cuda_runtime.h").write_text("#pragma once\n#include <cuda_runtime_api.h>\n")
        (stub / "nccl.h").write_text("#pragma once\n#define NCCL_VERSION_CODE 23207\n")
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

        # Note: macOS libc lacks pipe2(), which DeepJIT's Linux-only utils/command.hpp calls.
        # Provide a declaration shim on non-Linux hosts solely for syntax checking.
        extra_args = []
        if sys.platform != "linux":
            shim_hdr = stub / "host_shim.h"
            shim_hdr.write_text("#pragma once\nextern \"C\" int pipe2(int pipefd[2], int flags);\n")
            extra_args = ["-include", str(shim_hdr)]

        for src_rel in ["csrc/jit/pace_jit.cpp", "csrc/device/sync.cpp"]:
            cmd = [
                cxx,
                "-std=c++20",
                "-fsyntax-only",
                '-DPACE_BUILD_NCCL_INCLUDE_DIR="/usr/include"',
                "-DPACE_TIMEOUT_DEBUG",
                "-DPACE_FAST_DEBUG",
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
        print(f"[PASS] C++20 syntax check ({Path(cxx).name}) passed for pace_jit.cpp & sync.cpp (with gil.hpp enabled)")


def main():
    test_jit_headers_and_include_graph()
    test_vendored_deep_jit()
    test_python_configs_and_syntax()
    test_cpp20_syntax_with_stubs()
    print("\nAll Wave 1 host-side verification checks PASSED.")


if __name__ == "__main__":
    main()
