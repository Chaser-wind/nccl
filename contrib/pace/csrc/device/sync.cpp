#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nccl.h>

#include "device/sync.cuh"
#include "jit/pace_jit.hpp"
#include "util/error.hpp"

namespace pace {

void first_sync_func(size_t counts, uint32_t nctxs, struct ncclDevComm devComm, cudaStream_t stream) {
    auto& rt = pace::jit::get_runtime();
    const auto kernel = rt.compile(
        "pace_first_sync",
        "#include <pace_jit/sync_kernel.cuh>\n");
    rt.launch(
        kernel,
        deep_jit::cuda::LaunchOptions{
            .stream = static_cast<CUstream>(stream),
            .grid_dim = dim3(1, 1, 1),
            .block_dim = dim3(256, 1, 1),
        },
        counts,
        nctxs,
        devComm);
}

void pace_barrier_func(
    void* data_buffer,
    void* barrier_signal_buffer,
    void* multimem_ptr,
    size_t barrier_sig_offset,
    uint64_t barrier_epoch,
    int rank,
    int num_local_ranks,
    int num_ranks,
    bool gin_active,
    uint32_t barrier_gin_sig_base,
    ncclDevComm dev_comm,
    ncclComm_t global_comm,
    int cuda_device_id,
    cudaStream_t stream) {
    if (num_ranks <= 1) {
        return;
    }

    HOST_ASSERT(num_local_ranks > 0 && (num_ranks % num_local_ranks) == 0);
    HOST_ASSERT(barrier_signal_buffer != nullptr);
    const int num_nodes = num_ranks / num_local_ranks;

    if (num_nodes > 1 && !gin_active) {
        HOST_ASSERT(global_comm != nullptr);
        void* scratch = static_cast<uint8_t*>(barrier_signal_buffer) + 4096;
        NCCLCHECK(ncclAllReduce(scratch, scratch, 1, ncclInt32, ncclSum, global_comm, stream));
        return;
    }

    int dev_id = cuda_device_id;
    if (dev_id < 0) {
        CUDACHECK(cudaGetDevice(&dev_id));
    }
    int arch_major = 0;
    CUDACHECK(cudaDeviceGetAttribute(&arch_major, cudaDevAttrComputeCapabilityMajor, dev_id));
    const bool use_multimem = (multimem_ptr != nullptr) && (num_local_ranks >= 2) && (arch_major >= 9);

    const int max_dim = std::max<int>(num_local_ranks, num_nodes);
    const int block_threads = std::max<int>(32, std::min<int>(256, ((max_dim + 31) / 32) * 32));

    std::string tag = std::format(
        "pace_barrier_nl{}_nn{}_mm{}",
        num_local_ranks,
        num_nodes,
        use_multimem ? 1 : 0);
    if (num_nodes > 1 && barrier_gin_sig_base > 0u) {
        tag += std::format("_gb{}", barrier_gin_sig_base);
    }

    const std::string source = std::format(
        "#define PACE_BARRIER_NUM_LOCAL_RANKS {}\n"
        "#define PACE_BARRIER_NUM_NODES {}\n"
        "#define PACE_BARRIER_USE_MULTIMEM {}\n"
        "#define PACE_BARRIER_GIN_SIG_BASE {}u\n"
        "#include <pace_jit/barrier_kernel.cuh>\n",
        num_local_ranks,
        num_nodes,
        use_multimem ? 1 : 0,
        barrier_gin_sig_base);

    auto& rt = pace::jit::get_runtime();
    const auto kernel = rt.compile(tag, source);
    rt.launch(
        kernel,
        deep_jit::cuda::LaunchOptions{
            .stream = static_cast<CUstream>(stream),
            .num_smem_bytes = 0,
            .grid_dim = dim3(1, 1, 1),
            .block_dim = dim3(static_cast<unsigned int>(block_threads), 1, 1),
        },
        data_buffer,
        barrier_signal_buffer,
        multimem_ptr,
        barrier_sig_offset,
        barrier_epoch,
        rank,
        dev_comm,
        dev_id);
}

}  // namespace pace
