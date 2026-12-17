#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <pace_jit/comm.cuh>
#include <pace_jit/configs.cuh>
#include <pace_jit/mem.cuh>

#ifndef PACE_BARRIER_NUM_LOCAL_RANKS
#define PACE_BARRIER_NUM_LOCAL_RANKS 1
#endif
#ifndef PACE_BARRIER_NUM_NODES
#define PACE_BARRIER_NUM_NODES 1
#endif
#ifndef PACE_BARRIER_USE_MULTIMEM
#define PACE_BARRIER_USE_MULTIMEM 0
#endif
#ifndef PACE_BARRIER_GIN_SIG_BASE
#define PACE_BARRIER_GIN_SIG_BASE 0u
#endif

namespace pace_barrier {

constexpr int kNumLocalRanks = PACE_BARRIER_NUM_LOCAL_RANKS;
constexpr int kNumNodes = PACE_BARRIER_NUM_NODES;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
constexpr bool kUseMultimem = (PACE_BARRIER_USE_MULTIMEM != 0) && (kNumLocalRanks >= 2);
#else
constexpr bool kUseMultimem = false;
#endif
constexpr uint32_t kBarrierGinSigBase = static_cast<uint32_t>(PACE_BARRIER_GIN_SIG_BASE);

constexpr size_t kMmSlotOffset = 1024ULL;
constexpr size_t kP2pSlotOffset = 2048ULL;

#ifdef PACE_TIMEOUT_DEBUG
constexpr uint64_t kTimeoutCycles = 20000000000ULL;
#else
constexpr uint64_t kTimeoutCycles = NUM_TIMEOUT_CYCLES;
#endif

__device__ __forceinline__ uint32_t ld_acquire_sys_global_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_relaxed_sys_global_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

template <int kSlotIdx>
__device__ __forceinline__ void intra_lsa_barrier(
    void* barrier_signal_buffer,
    void* multimem_ptr,
    size_t barrier_sig_offset,
    uint64_t barrier_epoch,
    int rank,
    int local_rank,
    int cuda_device_id,
    const char* phase_tag) {
    if constexpr (kNumLocalRanks <= 1) {
        (void)barrier_signal_buffer;
        (void)multimem_ptr;
        (void)barrier_sig_offset;
        (void)barrier_epoch;
        (void)rank;
        (void)local_rank;
        (void)cuda_device_id;
        (void)phase_tag;
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);

    if constexpr (kUseMultimem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (tid == 0) {
            constexpr size_t kOff = kMmSlotOffset + static_cast<size_t>(kSlotIdx) * sizeof(uint32_t);
            uint32_t* mm_slot = reinterpret_cast<uint32_t*>(
                reinterpret_cast<uint8_t*>(multimem_ptr) + barrier_sig_offset + kOff);
            const uint32_t* local_slot = reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint8_t*>(barrier_signal_buffer) + kOff);
            asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;"
                         :: "l"(mm_slot), "r"(1u) : "memory");
            const uint32_t expect = static_cast<uint32_t>(
                barrier_epoch * static_cast<uint64_t>(kNumLocalRanks));
            const uint64_t start_t = clock64();
            uint32_t val = 0u;
            while (static_cast<int32_t>((val = ld_acquire_sys_global_u32(local_slot)) - expect) < 0) {
                if (static_cast<uint64_t>(clock64() - start_t) > kTimeoutCycles) {
                    printf("[PACE-BARRIER-TIMEOUT] rank=%d dev=%d phase=%s epoch=%llu val=%u expect=%u\n",
                           rank, cuda_device_id, phase_tag,
                           static_cast<unsigned long long>(barrier_epoch), val, expect);
                    __trap();
                }
            }
        }
        __syncthreads();
#endif
    } else {
        (void)multimem_ptr;
        void* const* p2p_ptrs = reinterpret_cast<void* const*>(barrier_signal_buffer);
        constexpr size_t kSlotBase =
            kP2pSlotOffset + static_cast<size_t>(kSlotIdx) * static_cast<size_t>(kNumLocalRanks) * sizeof(uint64_t);

        if (tid < kNumLocalRanks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            asm volatile("fence.release.sys;" ::: "memory");
#else
            asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
        }
        for (int p = tid; p < kNumLocalRanks; p += static_cast<int>(blockDim.x)) {
            if (p == local_rank) continue;
            uint64_t* peer_slot = reinterpret_cast<uint64_t*>(
                reinterpret_cast<uint8_t*>(p2p_ptrs[p]) + barrier_sig_offset + kSlotBase +
                static_cast<size_t>(local_rank) * sizeof(uint64_t));
            st_relaxed_sys_global_u64(peer_slot, barrier_epoch);
        }
        for (int p = tid; p < kNumLocalRanks; p += static_cast<int>(blockDim.x)) {
            if (p == local_rank) continue;
            const uint64_t* local_slot = reinterpret_cast<const uint64_t*>(
                reinterpret_cast<const uint8_t*>(barrier_signal_buffer) + kSlotBase +
                static_cast<size_t>(p) * sizeof(uint64_t));
            const uint64_t start_t = clock64();
            uint64_t val = 0ULL;
            while ((val = ld_acquire_sys_global(local_slot)) < barrier_epoch) {
                if (static_cast<uint64_t>(clock64() - start_t) > kTimeoutCycles) {
                    printf("[PACE-BARRIER-TIMEOUT] rank=%d dev=%d phase=%s peer=%d epoch=%llu val=%llu expect=%llu\n",
                           rank, cuda_device_id, phase_tag, p,
                           static_cast<unsigned long long>(barrier_epoch),
                           static_cast<unsigned long long>(val),
                           static_cast<unsigned long long>(barrier_epoch));
                    __trap();
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace pace_barrier

extern "C" __global__ void __launch_bounds__(256, 1)
pace_barrier_kernel(
    void* data_buffer,
    void* barrier_signal_buffer,
    void* multimem_ptr,
    size_t barrier_sig_offset,
    uint64_t barrier_epoch,
    int rank,
    ncclDevComm dev_comm,
    int cuda_device_id) {
    using namespace pace_barrier;
    (void)data_buffer;

    const int local_rank = rank % kNumLocalRanks;
    const int node_id = rank / kNumLocalRanks;

    // Phase 1: Intra-LSA arrive
    if constexpr (kNumLocalRanks > 1) {
        intra_lsa_barrier<0>(
            barrier_signal_buffer, multimem_ptr, barrier_sig_offset,
            barrier_epoch, rank, local_rank, cuda_device_id, "p1_intra_arrive");
    }

    // Phase 2: Inter-LSA GIN arrive across rail-aligned peers
    if constexpr (kNumNodes > 1) {
        if (threadIdx.x == 0) {
            ncclGin gin(dev_comm, 0);
            ncclTeam world = ncclTeamWorld(dev_comm);
            asm volatile("fence.acq_rel.sys;" ::: "memory");
            for (int n = 0; n < kNumNodes; ++n) {
                if (n == node_id) continue;
                const int peer_rank = n * kNumLocalRanks + local_rank;
                gin.signal(world, peer_rank, ncclGin_SignalInc{kBarrierGinSigBase},
                           ncclCoopThread{}, ncclGin_None{},
                           cuda::thread_scope_system, cuda::thread_scope_device);
            }
            gin.flush(ncclCoopThread{});

            const uint64_t expect = barrier_epoch * static_cast<uint64_t>(kNumNodes - 1);
            const uint64_t start_t = clock64();
            uint64_t val = 0ULL;
            while ((val = gin.readSignal(kBarrierGinSigBase)) < expect) {
                if (static_cast<uint64_t>(clock64() - start_t) > kTimeoutCycles) {
                    printf("[PACE-BARRIER-TIMEOUT] rank=%d dev=%d phase=p2_inter_gin epoch=%llu sig=%u val=%llu expect=%llu\n",
                           rank, cuda_device_id,
                           static_cast<unsigned long long>(barrier_epoch),
                           kBarrierGinSigBase,
                           static_cast<unsigned long long>(val),
                           static_cast<unsigned long long>(expect));
                    __trap();
                }
            }
            asm volatile("fence.acq_rel.sys;" ::: "memory");
        }
        __syncthreads();
    } else {
        (void)dev_comm;
    }

    // Phase 3: Intra-LSA release (ensures global completion across all ranks in all nodes)
    if constexpr (kNumNodes > 1 && kNumLocalRanks > 1) {
        intra_lsa_barrier<1>(
            barrier_signal_buffer, multimem_ptr, barrier_sig_offset,
            barrier_epoch, rank, local_rank, cuda_device_id, "p3_intra_release");
    }
}
