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
    uint32_t gin_sig_idx;
};

struct alignas(16) PPTmaTaskQueue {
    PPTmaStoreTask items[kTmaTaskQueueSize];
    uint32_t head;
    uint32_t tail;
};

struct alignas(16) PPTmaGinTask {
    uint64_t remote_off;
    uint64_t local_off;
    uint32_t nbytes;
    uint32_t flags;
    uint32_t peer_world;
    uint32_t gin_sig_idx;
};

struct alignas(16) PPTmaGinQueue {
    PPTmaGinTask items[kTmaTaskQueueSize];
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

__device__ __forceinline__ void tma_gin_queue_push(
    PPTmaGinQueue& q, uint32_t& local_head, const PPTmaGinTask& task)
{
    while ((local_head - ld_acquire_cta(&q.tail)) >= static_cast<uint32_t>(kTmaTaskQueueSize)) {}
    asm volatile("" ::: "memory");
    q.items[local_head & static_cast<uint32_t>(kTmaTaskQueueSize - 1)] = task;
    ++local_head;
    st_release_cta(&q.head, local_head);
}

template <bool kIsRecv, bool kHasOtherDir, bool kGinSplitCtx, int kGinSharingMode,
          bool kGinAsyncFlush, bool kGinPeerRing, bool kGinExitFlush>
__device__ __forceinline__ void run_tma_gin_post_loop(
    PPTmaGinQueue& gq,
    const PPBatchParams& params,
    int sm_id,
    int* s_gin_lock)
{
    constexpr bool kNeedGinLock = kHasOtherDir && !kGinSplitCtx && (kGinSharingMode != 1);
    const int gin_ctx = (sm_id < params.inter_gin_sms)
        ? (kIsRecv
               ? pp_gin_ack_ctx<kGinSplitCtx>(params.dev_comm, sm_id, params.inter_gin_sms)
               : pp_gin_send_ctx<kGinSplitCtx>(params.dev_comm, sm_id))
        : 0;
    uint32_t local_tail = 0u;
    uint32_t gin_unflushed = 0u;
    while (true) {
        while (ld_acquire_cta(&gq.head) == local_tail) {}
        asm volatile("" ::: "memory");
        const PPTmaGinTask gt = gq.items[local_tail & static_cast<uint32_t>(kTmaTaskQueueSize - 1)];
        if ((gt.flags & kTaskSentinel) != 0u) {
            ++local_tail;
            st_release_cta(&gq.tail, local_tail);
            break;
        }
        if constexpr (!kIsRecv) {
            if ((gt.flags & kTaskGinFlushOnly) != 0u) {
                if constexpr (kGinAsyncFlush) {
                    if ((gt.flags & kTaskGinWaitSlot) != 0u) {
                        const uint32_t lslot = (gt.flags >> kTaskGinSlotShift) & kTaskGinSlotMask;
                        ncclGinRequest_t req = *pp_gin_req_ptr(
                            params.gin_req_buf, sm_id, params.send_ring_depth, lslot);
                        ncclGin gin{params.dev_comm, gin_ctx,
                                    pp_gin_sharing_mode_enum<kGinSharingMode>()};
                        if constexpr (kNeedGinLock) pp_gin_lock(s_gin_lock);
                        gin.wait(req, ncclCoopThread{}, ncclGin_None{}, cuda::memory_order_acquire);
                        if constexpr (kNeedGinLock) pp_gin_unlock(s_gin_lock);
                    }
                } else if ((gt.flags & kTaskGinFlushBefore) != 0u) {
                    ncclGin gin{params.dev_comm, gin_ctx,
                                pp_gin_sharing_mode_enum<kGinSharingMode>()};
                    if constexpr (kNeedGinLock) pp_gin_lock(s_gin_lock);
                    gin.flush(ncclCoopThread());
                    if constexpr (kNeedGinLock) pp_gin_unlock(s_gin_lock);
                    gin_unflushed = 0u;
                }
                ++local_tail;
                st_release_cta(&gq.tail, local_tail);
                continue;
            }
        }
        ++local_tail;
        st_release_cta(&gq.tail, local_tail);

        ncclGin gin{params.dev_comm, gin_ctx,
                    pp_gin_sharing_mode_enum<kGinSharingMode>()};
        ncclTeam world = ncclTeamWorld(params.dev_comm);
        if constexpr (kIsRecv) {
            if constexpr (kNeedGinLock) pp_gin_lock(s_gin_lock);
            gin.signal(world, static_cast<int>(gt.peer_world),
                       ncclGin_SignalInc{gt.gin_sig_idx});
            if constexpr (kNeedGinLock) pp_gin_unlock(s_gin_lock);
        } else {
            if constexpr (kNeedGinLock) pp_gin_lock(s_gin_lock);
            gin.put(world, static_cast<int>(gt.peer_world),
                    params.gin_win, static_cast<size_t>(gt.remote_off),
                    params.gin_win, static_cast<size_t>(gt.local_off),
                    static_cast<size_t>(gt.nbytes),
                    ncclGin_SignalInc{gt.gin_sig_idx});
            if constexpr (kGinAsyncFlush) {
                const uint32_t lslot = (gt.flags >> kTaskGinSlotShift) & kTaskGinSlotMask;
                ncclGinRequest_t req;
                gin.flushAsync(world, static_cast<int>(gt.peer_world), &req);
                *pp_gin_req_ptr(params.gin_req_buf, sm_id, params.send_ring_depth, lslot) = req;
            }
            if constexpr (kNeedGinLock) pp_gin_unlock(s_gin_lock);
            ++gin_unflushed;
        }
    }
    if constexpr (!kIsRecv && kGinPeerRing && !kGinAsyncFlush) {
        const bool need_exit_flush =
            kGinExitFlush ||
            (params.num_inter_peers * params.inter_ring > params.send_ring_depth);
        if (need_exit_flush && gin_unflushed > 0u) {
            ncclGin gin{params.dev_comm, gin_ctx,
                        pp_gin_sharing_mode_enum<kGinSharingMode>()};
            if constexpr (kNeedGinLock) pp_gin_lock(s_gin_lock);
            gin.flush(ncclCoopThread());
            if constexpr (kNeedGinLock) pp_gin_unlock(s_gin_lock);
        }
    }
    (void)gin_unflushed;
    (void)gin_ctx;
}

template <int kStages, int kChunkBytes, bool kIsRecv, bool kUseGinInter, bool kHasOtherDir,
          bool kGinSplitCtx = false, int kGinSharingMode = 0, bool kGinAsyncFlush = false,
          bool kGinPeerRing = false, bool kL2HotStaging = false, bool kGinExitFlush = false,
          bool kTma2W = false>
__device__ __forceinline__ void run_tma_store_loop(
    PPTmaTaskQueue& q,
    pace_jit::TmaRingMeta<kStages>& meta,
    const uint8_t* ring_buf,
    const PPBatchParams& params,
    int sm_id,
    int* s_gin_lock,
    PPTmaGinQueue* gin_q)
{
    constexpr bool kDecoupledGin = kTma2W && kUseGinInter;
    constexpr int kStoreDepth = kTma2W
        ? 1
        : ((kStages >= 3) ? ((kStages - 1 < 4) ? (kStages - 1) : 4) : 1);
    constexpr bool kNeedGinLock = kHasOtherDir && !kGinSplitCtx && (kGinSharingMode != 1);
    const int gin_ctx = (!kDecoupledGin && kUseGinInter && sm_id < params.inter_gin_sms)
        ? (kIsRecv
               ? pp_gin_ack_ctx<kGinSplitCtx>(params.dev_comm, sm_id, params.inter_gin_sms)
               : pp_gin_send_ctx<kGinSplitCtx>(params.dev_comm, sm_id))
        : 0;
    uint32_t local_tail = 0u;
    uint32_t local_gin_head = 0u;
    uint32_t store_iter = 0u;
    uint32_t gin_unflushed = 0u;
    while (true) {
        const PPTmaStoreTask task = tma_queue_pop(q, local_tail);
        if ((task.flags & kTaskSentinel) != 0u) {
            break;
        }
        if constexpr (!kIsRecv && kUseGinInter) {
            if constexpr (kDecoupledGin) {
                if ((task.flags & (kTaskGinFlushBefore | kTaskGinWaitSlot)) != 0u) {
                    PPTmaGinTask fl{0ull, 0ull, 0u, task.flags | kTaskGinFlushOnly, 0u, 0u};
                    tma_gin_queue_push(*gin_q, local_gin_head, fl);
                    while (ld_acquire_cta(&gin_q->tail) != local_gin_head) {}
                }
            } else if constexpr (kGinAsyncFlush) {
                if ((task.flags & kTaskGinWaitSlot) != 0u) {
                    const uint32_t lslot = (task.flags >> kTaskGinSlotShift) & kTaskGinSlotMask;
                    ncclGinRequest_t req = *pp_gin_req_ptr(
                        params.gin_req_buf, sm_id, params.send_ring_depth, lslot);
                    ncclGin gin{params.dev_comm, gin_ctx,
                                pp_gin_sharing_mode_enum<kGinSharingMode>()};
                    if constexpr (kNeedGinLock) pp_gin_lock(s_gin_lock);
                    gin.wait(req, ncclCoopThread{}, ncclGin_None{}, cuda::memory_order_acquire);
                    if constexpr (kNeedGinLock) pp_gin_unlock(s_gin_lock);
                }
            } else if ((task.flags & kTaskGinFlushBefore) != 0u) {
                ncclGin gin{params.dev_comm, gin_ctx,
                            pp_gin_sharing_mode_enum<kGinSharingMode>()};
                if constexpr (kNeedGinLock) pp_gin_lock(s_gin_lock);
                gin.flush(ncclCoopThread());
                if constexpr (kNeedGinLock) pp_gin_unlock(s_gin_lock);
                gin_unflushed = 0u;
            }
        }
        uint8_t* dst_ptr = reinterpret_cast<uint8_t*>(task.dst_addr);
        const uint32_t num_chunks = ceil_div<uint32_t>(task.nbytes, static_cast<uint32_t>(kChunkBytes));
        if constexpr (kIsRecv) {
            if constexpr (kDecoupledGin) {
                if ((task.flags & kTaskGinRecv) != 0u && num_chunks > 0u) {
                    for (uint32_t c = 0u; c + 1u < num_chunks; ++c) {
                        const uint32_t off = c * static_cast<uint32_t>(kChunkBytes);
                        const int bytes = static_cast<int>(
                            pp_min<uint32_t>(static_cast<uint32_t>(kChunkBytes), task.nbytes - off));
                        pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                            meta, ring_buf, kChunkBytes, dst_ptr + off, bytes, store_iter, store_iter, /*evict_first=*/true);
                        ++store_iter;
                    }
                    const uint32_t last_off = (num_chunks - 1u) * static_cast<uint32_t>(kChunkBytes);
                    const int last_bytes = static_cast<int>(
                        pp_min<uint32_t>(static_cast<uint32_t>(kChunkBytes), task.nbytes - last_off));
                    const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                    const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                    mbarrier_wait_parity(&meta.full[stage], phase);
                    const void* smem_slot = ring_buf +
                        static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes);
                    tma_store_1d<true>(smem_slot, dst_ptr + last_off, last_bytes, /*evict_first=*/true);
                    PPTmaGinTask gt{0ull, 0ull, 0u, task.flags, task.num_stripes, task.gin_sig_idx};
                    tma_gin_queue_push(*gin_q, local_gin_head, gt);
                    tma_store_wait<kStoreDepth>();
                    if (store_iter >= static_cast<uint32_t>(kStoreDepth)) {
                        const uint32_t done_stage =
                            (store_iter - static_cast<uint32_t>(kStoreDepth)) % static_cast<uint32_t>(kStages);
                        mbarrier_arrive(&meta.empty[done_stage]);
                    }
                    ++store_iter;
                    continue;
                }
            }
            // Recv early-ACK: once the last chunk's TMA Load finishes into SMEM
            // (inside tma_ring_store_chunk's mbarrier_wait_parity(&full)), the
            // staging slot is 100% free to reuse — no per-slot store drain needed!
            for (uint32_t c = 0u; c < num_chunks; ++c) {
                const uint32_t off = c * static_cast<uint32_t>(kChunkBytes);
                const int bytes = static_cast<int>(
                    pp_min<uint32_t>(static_cast<uint32_t>(kChunkBytes), task.nbytes - off));
                pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                    meta, ring_buf, kChunkBytes, dst_ptr + off, bytes, store_iter, store_iter, /*evict_first=*/true);
                ++store_iter;
            }
            if constexpr (kUseGinInter) {
                if ((task.flags & kTaskGinRecv) != 0u) {
                    if constexpr (kDecoupledGin) {
                        PPTmaGinTask gt{0ull, 0ull, 0u, task.flags, task.num_stripes, task.gin_sig_idx};
                        tma_gin_queue_push(*gin_q, local_gin_head, gt);
                    } else {
                        // TMA Load from inter_recv -> SMEM already completed via mbarrier_wait_parity(&full).
                        ncclGin gin{params.dev_comm, gin_ctx,
                                    pp_gin_sharing_mode_enum<kGinSharingMode>()};
                        ncclTeam world = ncclTeamWorld(params.dev_comm);
                        if constexpr (kNeedGinLock) pp_gin_lock(s_gin_lock);
                        gin.signal(world, static_cast<int>(task.num_stripes),
                                   ncclGin_SignalInc{task.gin_sig_idx});
                        if constexpr (kNeedGinLock) pp_gin_unlock(s_gin_lock);
                    }
                    continue;
                }
            }
            // Order async-proxy TMA Loads from staging slot before generic-proxy
            // ACK signal release for intra-NVLink / mapped-host IB flags.
            if ((task.flags & kTaskSysScope) != 0u) {
                tma_store_gmem_fence<2>();
            } else {
                tma_store_gmem_fence<1>();
            }
            pp_signal_complete(task.sig_addr, task.sig_val, task.done_counter_addr, task.num_stripes);
        } else {
            const uint32_t base_iter = store_iter;
            const bool store_evict_first =
                !(kL2HotStaging && kUseGinInter && ((task.flags & kTaskGinSend) != 0u));
            for (uint32_t c = 0u; c < num_chunks; ++c) {
                const uint32_t off = c * static_cast<uint32_t>(kChunkBytes);
                const int bytes = static_cast<int>(
                    pp_min<uint32_t>(static_cast<uint32_t>(kChunkBytes), task.nbytes - off));
                pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                    meta, ring_buf, kChunkBytes, dst_ptr + off, bytes, store_iter, c, store_evict_first);
                ++store_iter;
            }
            if ((task.flags & kTaskSysScope) != 0u) {
                pace_jit::tma_ring_drain_and_fence<true, kStages, kStoreDepth>(meta, base_iter, num_chunks);
            } else {
                pace_jit::tma_ring_drain_and_fence<false, kStages, kStoreDepth>(meta, base_iter, num_chunks);
            }
            if constexpr (kUseGinInter) {
                if ((task.flags & kTaskGinSend) != 0u) {
                    if constexpr (kDecoupledGin) {
                        PPTmaGinTask gt{
                            task.sig_addr, task.sig_val, task.nbytes,
                            task.flags, task.num_stripes, task.gin_sig_idx};
                        tma_gin_queue_push(*gin_q, local_gin_head, gt);
                    } else {
                        ncclGin gin{params.dev_comm, gin_ctx,
                                    pp_gin_sharing_mode_enum<kGinSharingMode>()};
                        ncclTeam world = ncclTeamWorld(params.dev_comm);
                        if constexpr (kNeedGinLock) pp_gin_lock(s_gin_lock);
                        gin.put(world, static_cast<int>(task.num_stripes),
                                params.gin_win, static_cast<size_t>(task.sig_addr),
                                params.gin_win, static_cast<size_t>(task.sig_val),
                                static_cast<size_t>(task.nbytes),
                                ncclGin_SignalInc{task.gin_sig_idx});
                        if constexpr (kGinAsyncFlush) {
                            const uint32_t lslot = (task.flags >> kTaskGinSlotShift) & kTaskGinSlotMask;
                            ncclGinRequest_t req;
                            gin.flushAsync(world, static_cast<int>(task.num_stripes), &req);
                            *pp_gin_req_ptr(params.gin_req_buf, sm_id, params.send_ring_depth, lslot) = req;
                        }
                        if constexpr (kNeedGinLock) pp_gin_unlock(s_gin_lock);
                        ++gin_unflushed;
                    }
                    continue;
                }
            }
            pp_signal_complete(task.sig_addr, task.sig_val, task.done_counter_addr, task.num_stripes);
        }
    }
    if constexpr (kDecoupledGin) {
        PPTmaGinTask sentinel{0ull, 0ull, 0u, kTaskSentinel, 0u, 0u};
        tma_gin_queue_push(*gin_q, local_gin_head, sentinel);
    } else if constexpr (!kIsRecv && kUseGinInter && kGinPeerRing && !kGinAsyncFlush) {
        const bool need_exit_flush =
            kGinExitFlush ||
            (params.num_inter_peers * params.inter_ring > params.send_ring_depth);
        if (need_exit_flush && gin_unflushed > 0u) {
            ncclGin gin{params.dev_comm, gin_ctx,
                        pp_gin_sharing_mode_enum<kGinSharingMode>()};
            if constexpr (kNeedGinLock) pp_gin_lock(s_gin_lock);
            gin.flush(ncclCoopThread());
            if constexpr (kNeedGinLock) pp_gin_unlock(s_gin_lock);
        }
    }
    (void)local_gin_head;
    (void)gin_unflushed;
    (void)gin_ctx;
    (void)gin_q;
    if constexpr (kIsRecv) {
        if (store_iter > 0u) {
            pace_jit::tma_ring_drain_and_fence<false>();
        }
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

}  // namespace pace_jit::pp

extern "C" __global__ void __launch_bounds__((kHasSend + kHasRecv) * ((kTma2W && kUseGinInter) ? 96 : 64), 1)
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
    constexpr bool kDecoupledGin = kTma2W && kUseGinInter;
    constexpr int kWarpsPerDir = kDecoupledGin ? 3 : 2;

    const int sm_id = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int my_local = params.rank % kNumLocalRanks;

    extern __shared__ __align__(128) uint8_t s_ring_buf[];
    __shared__ pace_jit::TmaRingMeta<kStages> s_meta[kNumDirs];
    __shared__ PPTmaTaskQueue s_q[kNumDirs];
    __shared__ PPTmaGinQueue s_gin_q[kDecoupledGin ? kNumDirs : 1];
    __shared__ void* s_p2p[kNumLocalRanks];
    __shared__ PPBucketState s_send_state[kHasSend ? kNumLocalRanks : 1];
    __shared__ PPBucketState s_recv_state[kHasRecv ? kNumLocalRanks : 1];
    __shared__ PPBucketState s_gin_send_state[(kUseGinInter && kHasSend) ? kMaxSmemGinBuckets : 1];
    __shared__ PPBucketState s_gin_recv_state[(kUseGinInter && kHasRecv) ? kMaxSmemGinBuckets : 1];
    __shared__ int s_gin_lock;

    for (int i = static_cast<int>(threadIdx.x); i < kNumLocalRanks; i += static_cast<int>(blockDim.x)) {
        s_p2p[i] = reinterpret_cast<void**>(params.signal_buffer)[i];
    }
    if (threadIdx.x == 0) {
        s_gin_lock = 0;
        #pragma unroll
        for (int d = 0; d < kNumDirs; ++d) {
            pace_jit::tma_ring_init<kStages>(s_meta[d]);
            s_q[d].head = 0u;
            s_q[d].tail = 0u;
            if constexpr (kDecoupledGin) {
                s_gin_q[d].head = 0u;
                s_gin_q[d].tail = 0u;
            }
        }
    }
    __syncthreads();

    const int dir = warp_id / kWarpsPerDir;
    const int role = warp_id % kWarpsPerDir;
    uint8_t* dir_ring_buf = s_ring_buf +
        static_cast<size_t>(dir) * static_cast<size_t>(kStages) * static_cast<size_t>(kChunkBytes);

    if constexpr (kHasSend) {
        if (dir == kSendDir) {
            if (role == 0) {
                if (elect_one_sync()) {
                    PPBucketState* gin_send_state = s_gin_send_state;
                    if constexpr (kUseGinInter) {
                        if (params.num_gin_send_buckets > kMaxSmemGinBuckets && sm_id < params.inter_gin_sms) {
                            gin_send_state = params.gin_send_state_gmem +
                                static_cast<size_t>(sm_id) * static_cast<size_t>(params.num_gin_send_buckets);
                        }
                    }
                    PPSendScheduler<kNumLocalRanks, kIntraRing, kUseGinInter, kGinSplitCtx, kGinAsyncFlush, kGinPeerRing, kGinLeadChunk, kGinLeadSubBytes> sched;
                    sched.init(params, s_p2p, s_send_state, gin_send_state, my_local, sm_id);
                    uint32_t local_head = 0u;
                    uint32_t load_iter = 0u;
                    PPWorkItem item;
                    while (sched.next_task(item)) {
                        PPTmaStoreTask task{
                            item.dst_addr, item.sig_addr, item.sig_val, item.done_counter_addr,
                            item.nbytes, item.flags, item.num_stripes, item.gin_sig_idx};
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
            } else if (role == 1) {
                if (elect_one_sync()) {
                    PPTmaGinQueue* gq = kDecoupledGin ? &s_gin_q[kSendDir] : nullptr;
                    run_tma_store_loop<kStages, kChunkBytes, false, kUseGinInter, kHasRecv,
                                       kGinSplitCtx, kGinSharingMode, kGinAsyncFlush,
                                       kGinPeerRing, kL2HotStaging, kGinExitFlush, kTma2W>(
                        s_q[kSendDir], s_meta[kSendDir], dir_ring_buf, params, sm_id, &s_gin_lock, gq);
                }
            } else if constexpr (kDecoupledGin) {
                if (elect_one_sync()) {
                    run_tma_gin_post_loop<false, kHasRecv, kGinSplitCtx, kGinSharingMode,
                                          kGinAsyncFlush, kGinPeerRing, kGinExitFlush>(
                        s_gin_q[kSendDir], params, sm_id, &s_gin_lock);
                }
            }
            return;
        }
    }

    if constexpr (kHasRecv) {
        if (dir == kRecvDir) {
            if (role == 0) {
                if (elect_one_sync()) {
                    PPBucketState* gin_recv_state = s_gin_recv_state;
                    if constexpr (kUseGinInter) {
                        if (params.num_gin_recv_buckets > kMaxSmemGinBuckets && sm_id < params.inter_gin_sms) {
                            gin_recv_state = params.gin_recv_state_gmem +
                                static_cast<size_t>(sm_id) * static_cast<size_t>(params.num_gin_recv_buckets);
                        }
                    }
                    PPRecvScheduler<kNumLocalRanks, kIntraRing, kUseGinInter, kGinSplitCtx, kGinLeadChunk, kGinLeadSubBytes> sched;
                    sched.init(params, s_p2p, s_recv_state, gin_recv_state, my_local, sm_id);
                    uint32_t local_head = 0u;
                    uint32_t load_iter = 0u;
                    PPWorkItem item;
                    while (sched.next_task(item)) {
                        PPTmaStoreTask task{
                            item.dst_addr, item.sig_addr, item.sig_val, item.done_counter_addr,
                            item.nbytes, item.flags, item.num_stripes, item.gin_sig_idx};
                        tma_queue_push(s_q[kRecvDir], local_head, task);
                        const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(item.src_addr);
                        const uint32_t num_chunks =
                            ceil_div<uint32_t>(item.nbytes, static_cast<uint32_t>(kChunkBytes));
                        const bool load_evict_first =
                            !(kL2HotStaging && kUseGinInter && ((item.flags & kTaskGinRecv) != 0u));
                        for (uint32_t c = 0u; c < num_chunks; ++c) {
                            const uint32_t off = c * static_cast<uint32_t>(kChunkBytes);
                            const int bytes = static_cast<int>(
                                pp_min<uint32_t>(static_cast<uint32_t>(kChunkBytes), item.nbytes - off));
                            pace_jit::tma_ring_load_chunk<kStages>(
                                s_meta[kRecvDir], dir_ring_buf, kChunkBytes,
                                src_ptr + off, bytes, load_iter++, load_evict_first);
                        }
                    }
                    PPTmaStoreTask sentinel{0ull, 0ull, 0ull, 0ull, 0u, kTaskSentinel, 1u, 0u};
                    tma_queue_push(s_q[kRecvDir], local_head, sentinel);
                }
            } else if (role == 1) {
                if (elect_one_sync()) {
                    PPTmaGinQueue* gq = kDecoupledGin ? &s_gin_q[kRecvDir] : nullptr;
                    run_tma_store_loop<kStages, kChunkBytes, true, kUseGinInter, kHasSend,
                                       kGinSplitCtx, kGinSharingMode, kGinAsyncFlush,
                                       kGinPeerRing, kL2HotStaging, kGinExitFlush, kTma2W>(
                        s_q[kRecvDir], s_meta[kRecvDir], dir_ring_buf, params, sm_id, &s_gin_lock, gq);
                }
            } else if constexpr (kDecoupledGin) {
                if (elect_one_sync()) {
                    run_tma_gin_post_loop<true, kHasSend, kGinSplitCtx, kGinSharingMode,
                                          kGinAsyncFlush, kGinPeerRing, kGinExitFlush>(
                        s_gin_q[kRecvDir], params, sm_id, &s_gin_lock);
                }
            }
            return;
        }
    }
#else
    (void)params;
#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
}
