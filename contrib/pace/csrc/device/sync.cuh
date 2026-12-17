#ifndef PACE_KERNELS_INCLUDE_SYNC_CUH
#define PACE_KERNELS_INCLUDE_SYNC_CUH

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <nccl.h>
#include "device/common.cuh"

namespace pace {

void first_sync_func(size_t counts, uint32_t nctxs, struct ncclDevComm devComm, cudaStream_t stream);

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
    cudaStream_t stream);

}

#endif
