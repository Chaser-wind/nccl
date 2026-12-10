// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <pace_jit/pp/pp_common.cuh>

// ==========================================================================
// DeepJIT TMA P2P / Resharding Kernel (Hopper sm_90+ / Blackwell sm_100+/sm_103+ / Rubin)
//
// Expects compile-time constexpr constants injected by pp_sm.cpp:
//   kNumLocalRanks, kIntraRing, kChunkBytes, kStages, kHasSend, kHasRecv
//
// Architecture:
//   - Independent Send TMA pipeline (Warp 0 = Load + Scheduler, Warp 1 = Store + Signal)
//     and Recv TMA pipeline (Warp 2 = Load + Scheduler, Warp 3 = Store + Signal).
//   - When both kHasSend && kHasRecv: 4 warps (128 threads), 2 independent kStages x 16 KB
//     smem rings -> full-duplex bidirectional execution with zero deadlock even when
//     nbytes >> intra_ring * slot_bytes.
//   - When only one direction is active: 2 warps (64 threads), 1 deeper kStages x 16 KB ring.
//   - Pipelined smem release via tma_store_wait<1>() (wait_group.read 1).
//   - Lightweight fence.proxy.async.global (<1>) on NVLink hops, full .sys fence (<2>)
//     before signaling mapped-host flags for PPInterDomainIbEngine.
//   - Streaming evict_first=true on all TMA loads/stores (zero L2 cache pollution).
//   - CTA-rotated non-blocking multi-peer polling for hotspot-free NVL72 RL resharding.
// ==========================================================================

namespace pace_jit::pp {

constexpr int kTmaTaskQueueSize = 8;
static_assert((kTmaTaskQueueSize & (kTmaTaskQueueSize - 1)) == 0, "kTmaTaskQueueSize must be power of 2");

struct alignas(16) PPTmaStoreTask {
    uint64_t dst_addr;
    uint64_t sig_addr;
    uint64_t sig_val;
    uint64_t done_counter_addr;
    uint32_t nbytes;
    uint32_t flags;
    uint32_t num_stripes;
    uint32_t _pad;
};

struct alignas(16) PPTmaTaskQueue {
    PPTmaStoreTask items[kTmaTaskQueueSize];
    uint32_t head;
    uint32_t tail;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

__device__ __forceinline__ void tma_queue_push(
    PPTmaTaskQueue& q, uint32_t& local_head, const PPTmaStoreTask& task)
{
    while ((local_head - ld_acquire_cta(&q.tail)) >= static_cast<uint32_t>(kTmaTaskQueueSize)) {}
    asm volatile("" ::: "memory");
    q.items[local_head & static_cast<uint32_t>(kTmaTaskQueueSize - 1)] = task;
    ++local_head;
    st_release_cta(&q.head, local_head);
}

__device__ __forceinline__ PPTmaStoreTask tma_queue_pop(
    PPTmaTaskQueue& q, uint32_t& local_tail)
{
    while (ld_acquire_cta(&q.head) == local_tail) {}
    asm volatile("" ::: "memory");
    const PPTmaStoreTask task = q.items[local_tail & static_cast<uint32_t>(kTmaTaskQueueSize - 1)];
    ++local_tail;
    st_release_cta(&q.tail, local_tail);
    return task;
}

template <int kStages, int kChunkBytes, bool kIsRecv>
__device__ __forceinline__ void run_tma_store_loop(
    PPTmaTaskQueue& q,
    pace_jit::TmaRingMeta<kStages>& meta,
    const uint8_t* ring_buf)
{
    uint32_t local_tail = 0u;
    uint32_t store_iter = 0u;
    while (true) {
        const PPTmaStoreTask task = tma_queue_pop(q, local_tail);
        if ((task.flags & kTaskSentinel) != 0u) {
            break;
        }
        uint8_t* dst_ptr = reinterpret_cast<uint8_t*>(task.dst_addr);
        const uint32_t num_chunks = ceil_div<uint32_t>(task.nbytes, static_cast<uint32_t>(kChunkBytes));
        if constexpr (kIsRecv) {
            // Recv early-ACK: once the last chunk's TMA Load finishes into SMEM
            // (inside tma_ring_store_chunk's mbarrier_wait_parity(&full)), the
            // staging slot is 100% free to reuse — no per-slot store drain needed!
            for (uint32_t c = 0u; c < num_chunks; ++c) {
                const uint32_t off = c * static_cast<uint32_t>(kChunkBytes);
                const int bytes = static_cast<int>(
                    pp_min<uint32_t>(static_cast<uint32_t>(kChunkBytes), task.nbytes - off));
                pace_jit::tma_ring_store_chunk<kStages, 1>(
                    meta, ring_buf, kChunkBytes, dst_ptr + off, bytes, store_iter, store_iter, /*evict_first=*/true);
                ++store_iter;
            }
            // Order async-proxy TMA Loads from staging slot before generic-proxy
            // ACK signal release so the peer / IB host thread cannot overwrite
            // the staging slot while TMA reads are still unordered in the proxy.
            if ((task.flags & kTaskSysScope) != 0u) {
                tma_store_gmem_fence<2>();
            } else {
                tma_store_gmem_fence<1>();
            }
            pp_signal_complete(task.sig_addr, task.sig_val, task.done_counter_addr, task.num_stripes);
        } else {
            const uint32_t base_iter = store_iter;
            for (uint32_t c = 0u; c < num_chunks; ++c) {
                const uint32_t off = c * static_cast<uint32_t>(kChunkBytes);
                const int bytes = static_cast<int>(
                    pp_min<uint32_t>(static_cast<uint32_t>(kChunkBytes), task.nbytes - off));
                pace_jit::tma_ring_store_chunk<kStages, 1>(
                    meta, ring_buf, kChunkBytes, dst_ptr + off, bytes, store_iter, c, /*evict_first=*/true);
                ++store_iter;
            }
            if ((task.flags & kTaskSysScope) != 0u) {
                pace_jit::tma_ring_drain_and_fence<true, kStages, 1>(meta, base_iter, num_chunks);
            } else {
                pace_jit::tma_ring_drain_and_fence<false, kStages, 1>(meta, base_iter, num_chunks);
            }
            pp_signal_complete(task.sig_addr, task.sig_val, task.done_counter_addr, task.num_stripes);
        }
    }
    if constexpr (kIsRecv) {
        if (store_iter > 0u) {
            pace_jit::tma_ring_drain_and_fence<false>();
        }
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

}  // namespace pace_jit::pp

extern "C" __global__ void __launch_bounds__((kHasSend + kHasRecv) * 64, 1)
pace_pp_tma_kernel(pace_jit::pp::PPBatchParams params)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_jit::pp;

    static_assert(kNumLocalRanks >= 1, "kNumLocalRanks must be >= 1");
    static_assert(kIntraRing >= 1, "kIntraRing must be >= 1");
    static_assert((kChunkBytes % 16) == 0 && kChunkBytes >= 16, "kChunkBytes must be 16B aligned");
    static_assert(kStages >= 2, "kStages must be >= 2");
    static_assert(kHasSend || kHasRecv, "At least one of kHasSend or kHasRecv must be enabled");

    constexpr int kNumDirs = (kHasSend ? 1 : 0) + (kHasRecv ? 1 : 0);
    constexpr int kSendDir = 0;
    constexpr int kRecvDir = kHasSend ? 1 : 0;

    const int sm_id = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int my_local = params.rank % kNumLocalRanks;

    extern __shared__ __align__(128) uint8_t s_ring_buf[];
    __shared__ pace_jit::TmaRingMeta<kStages> s_meta[kNumDirs];
    __shared__ PPTmaTaskQueue s_q[kNumDirs];
    __shared__ void* s_p2p[kNumLocalRanks];
    __shared__ IntraBucketState s_send_state[kHasSend ? kNumLocalRanks : 1];
    __shared__ IntraBucketState s_recv_state[kHasRecv ? kNumLocalRanks : 1];

    for (int i = static_cast<int>(threadIdx.x); i < kNumLocalRanks; i += static_cast<int>(blockDim.x)) {
        s_p2p[i] = reinterpret_cast<void**>(params.signal_buffer)[i];
    }
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int d = 0; d < kNumDirs; ++d) {
            pace_jit::tma_ring_init<kStages>(s_meta[d]);
            s_q[d].head = 0u;
            s_q[d].tail = 0u;
        }
    }
    __syncthreads();

    const int dir = warp_id >> 1;
    const bool is_store_warp = (warp_id & 1) != 0;
    uint8_t* dir_ring_buf = s_ring_buf +
        static_cast<size_t>(dir) * static_cast<size_t>(kStages) * static_cast<size_t>(kChunkBytes);

    if constexpr (kHasSend) {
        if (dir == kSendDir) {
            if (!is_store_warp) {
                if (elect_one_sync()) {
                    PPSendScheduler<kNumLocalRanks, kIntraRing> sched;
                    sched.init(params, s_p2p, s_send_state, my_local, sm_id);
                    uint32_t local_head = 0u;
                    uint32_t load_iter = 0u;
                    PPWorkItem item;
                    while (sched.next_task(item)) {
                        PPTmaStoreTask task{
                            item.dst_addr, item.sig_addr, item.sig_val, item.done_counter_addr,
                            item.nbytes, item.flags, item.num_stripes, 0u};
                        tma_queue_push(s_q[kSendDir], local_head, task);
                        const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(item.src_addr);
                        const uint32_t num_chunks =
                            ceil_div<uint32_t>(item.nbytes, static_cast<uint32_t>(kChunkBytes));
                        for (uint32_t c = 0u; c < num_chunks; ++c) {
                            const uint32_t off = c * static_cast<uint32_t>(kChunkBytes);
                            const int bytes = static_cast<int>(
                                pp_min<uint32_t>(static_cast<uint32_t>(kChunkBytes), item.nbytes - off));
                            pace_jit::tma_ring_load_chunk<kStages>(
                                s_meta[kSendDir], dir_ring_buf, kChunkBytes,
                                src_ptr + off, bytes, load_iter++, /*evict_first=*/true);
                        }
                    }
                    PPTmaStoreTask sentinel{0ull, 0ull, 0ull, 0ull, 0u, kTaskSentinel, 1u, 0u};
                    tma_queue_push(s_q[kSendDir], local_head, sentinel);
                }
            } else {
                if (elect_one_sync()) {
                    run_tma_store_loop<kStages, kChunkBytes, false>(s_q[kSendDir], s_meta[kSendDir], dir_ring_buf);
                }
            }
            return;
        }
    }

    if constexpr (kHasRecv) {
        if (dir == kRecvDir) {
            if (!is_store_warp) {
                if (elect_one_sync()) {
                    PPRecvScheduler<kNumLocalRanks, kIntraRing> sched;
                    sched.init(params, s_p2p, s_recv_state, my_local, sm_id);
                    uint32_t local_head = 0u;
                    uint32_t load_iter = 0u;
                    PPWorkItem item;
                    while (sched.next_task(item)) {
                        PPTmaStoreTask task{
                            item.dst_addr, item.sig_addr, item.sig_val, item.done_counter_addr,
                            item.nbytes, item.flags, item.num_stripes, 0u};
                        tma_queue_push(s_q[kRecvDir], local_head, task);
                        const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(item.src_addr);
                        const uint32_t num_chunks =
                            ceil_div<uint32_t>(item.nbytes, static_cast<uint32_t>(kChunkBytes));
                        for (uint32_t c = 0u; c < num_chunks; ++c) {
                            const uint32_t off = c * static_cast<uint32_t>(kChunkBytes);
                            const int bytes = static_cast<int>(
                                pp_min<uint32_t>(static_cast<uint32_t>(kChunkBytes), item.nbytes - off));
                            pace_jit::tma_ring_load_chunk<kStages>(
                                s_meta[kRecvDir], dir_ring_buf, kChunkBytes,
                                src_ptr + off, bytes, load_iter++, /*evict_first=*/true);
                        }
                    }
                    PPTmaStoreTask sentinel{0ull, 0ull, 0ull, 0ull, 0u, kTaskSentinel, 1u, 0u};
                    tma_queue_push(s_q[kRecvDir], local_head, sentinel);
                }
            } else {
                if (elect_one_sync()) {
                    run_tma_store_loop<kStages, kChunkBytes, true>(s_q[kRecvDir], s_meta[kRecvDir], dir_ring_buf);
                }
            }
            return;
        }
    }
#else
    (void)params;
#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
}
