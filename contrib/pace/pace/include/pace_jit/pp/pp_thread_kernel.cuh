// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <pace_jit/pp/pp_common.cuh>

// ==========================================================================
// DeepJIT ThreadCopy P2P / Resharding Kernel
//   - Primary SM path on sm_120 (RTX 5090 / RTX PRO 6000) and < sm_90
//   - Automatic fallback on sm_90+ for unaligned pointers or non-16B-multiple
//     byte lengths (handles arbitrary byte counts down to 1 byte safely).
//
// Expects compile-time constexpr constants injected by pp_sm.cpp:
//   kNumLocalRanks, kIntraRing, kHasSend, kHasRecv, kAligned16, kUseF8
//
// Architecture:
//   - When both kHasSend && kHasRecv: 512 threads = 2 independent warp-groups of
//     256 threads (WG 0 = Send, WG 1 = Recv), synchronized independently via
//     bar.sync 1 / bar.sync 2 -> zero deadlock in bidirectional 1F1B & resharding.
//   - When only one direction is active: 256 threads = 1 group.
//   - Vectorized 256-bit float8 on sm_100+ (32B aligned), 128-bit int4 (16B aligned),
//     or alignment-safe int4/int32/uint8 fallback for arbitrary sizes & offsets.
// ==========================================================================

namespace pace_jit::pp {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
struct alignas(32) pp_u32x8 {
    uint32_t a, b, c, d, e, f, g, h;
};

__device__ __forceinline__ pp_u32x8 pp_ld_nc_u8(const pp_u32x8* ptr) {
    pp_u32x8 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d),
          "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void pp_st_na_u8(pp_u32x8* ptr, const pp_u32x8& v) {
    asm volatile(
        ST_NA_FUNC ".v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "l"(ptr), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d),
           "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
}
#endif

template <bool kAligned16, bool kUseF8>
__device__ __forceinline__ void pp_group_copy(
    uint8_t* dst,
    const uint8_t* src,
    uint32_t nbytes,
    int tid,
    int gsize)
{
    if constexpr (kUseF8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        constexpr int kUnroll = 4;
        const int n_v8 = static_cast<int>(nbytes >> 5);
        const pp_u32x8* s8 = reinterpret_cast<const pp_u32x8*>(src);
        pp_u32x8* d8 = reinterpret_cast<pp_u32x8*>(dst);
        const int stride = gsize * kUnroll;
        const int main_end = (n_v8 / stride) * stride;
        pp_u32x8 vals[kUnroll];
        for (int i = tid; i < main_end; i += stride) {
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                vals[u] = pp_ld_nc_u8(s8 + i + u * gsize);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                pp_st_na_u8(d8 + i + u * gsize, vals[u]);
            }
        }
        for (int i = main_end + tid; i < n_v8; i += gsize) {
            pp_st_na_u8(d8 + i, pp_ld_nc_u8(s8 + i));
        }
#else
        constexpr int kUnroll = 4;
        const int n_f8 = static_cast<int>(nbytes >> 5);
        const float8* s8 = reinterpret_cast<const float8*>(src);
        float8* d8 = reinterpret_cast<float8*>(dst);
        const int stride = gsize * kUnroll;
        const int main_end = (n_f8 / stride) * stride;
        float8 vals[kUnroll];
        for (int i = tid; i < main_end; i += stride) {
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                vals[u] = ld_nc_global(s8 + i + u * gsize);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                st_na_global(d8 + i + u * gsize, vals[u]);
            }
        }
        for (int i = main_end + tid; i < n_f8; i += gsize) {
            st_na_global(d8 + i, ld_nc_global(s8 + i));
        }
#endif
    } else if constexpr (kAligned16) {
        constexpr int kUnroll = 8;
        const int n_i4 = static_cast<int>(nbytes >> 4);
        const int4* s4 = reinterpret_cast<const int4*>(src);
        int4* d4 = reinterpret_cast<int4*>(dst);
        const int stride = gsize * kUnroll;
        const int main_end = (n_i4 / stride) * stride;
        int4 vals[kUnroll];
        for (int i = tid; i < main_end; i += stride) {
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                vals[u] = ld_nc_global(s4 + i + u * gsize);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                st_na_global(d4 + i + u * gsize, vals[u]);
            }
        }
        for (int i = main_end + tid; i < n_i4; i += gsize) {
            st_na_global(d4 + i, ld_nc_global(s4 + i));
        }
    } else {
        const uintptr_t align_bits =
            reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
        if ((align_bits & 0xFu) == 0u) {
            const uint32_t n_i4 = nbytes >> 4;
            const int4* s4 = reinterpret_cast<const int4*>(src);
            int4* d4 = reinterpret_cast<int4*>(dst);
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_i4; i += static_cast<uint32_t>(gsize)) {
                st_na_global(d4 + i, ld_nc_global(s4 + i));
            }
            const uint32_t tail_off = n_i4 << 4;
            for (uint32_t i = tail_off + static_cast<uint32_t>(tid); i < nbytes; i += static_cast<uint32_t>(gsize)) {
                st_na_global(dst + i, ld_nc_global(src + i));
            }
        } else if ((align_bits & 0x3u) == 0u) {
            const uint32_t n_i32 = nbytes >> 2;
            const int* s32 = reinterpret_cast<const int*>(src);
            int* d32 = reinterpret_cast<int*>(dst);
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_i32; i += static_cast<uint32_t>(gsize)) {
                st_na_global(d32 + i, ld_nc_global(s32 + i));
            }
            const uint32_t tail_off = n_i32 << 2;
            for (uint32_t i = tail_off + static_cast<uint32_t>(tid); i < nbytes; i += static_cast<uint32_t>(gsize)) {
                st_na_global(dst + i, ld_nc_global(src + i));
            }
        } else {
            for (uint32_t i = static_cast<uint32_t>(tid); i < nbytes; i += static_cast<uint32_t>(gsize)) {
                st_na_global(dst + i, ld_nc_global(src + i));
            }
        }
    }
}

template <int kBarId, bool kSingleGroup, int kGroupSize>
__device__ __forceinline__ void pp_wg_sync() {
    if constexpr (kSingleGroup) {
        __syncthreads();
    } else {
        asm volatile("bar.sync %0, %1;" :: "n"(kBarId), "n"(kGroupSize) : "memory");
    }
}

}  // namespace pace_jit::pp

extern "C" __global__ void __launch_bounds__((kHasSend + kHasRecv) * ::kThreadGroupSize, 1)
pace_pp_thread_kernel(pace_jit::pp::PPBatchParams params)
{
    using namespace pace_jit::pp;

    constexpr int kGroupSize = ::kThreadGroupSize;
    static_assert(kGroupSize == 128 || kGroupSize == 256, "kThreadGroupSize must be 128 or 256");
    static_assert(kNumLocalRanks >= 1, "kNumLocalRanks must be >= 1");
    static_assert(kIntraRing >= 1, "kIntraRing must be >= 1");
    static_assert(kHasSend || kHasRecv, "At least one of kHasSend or kHasRecv must be enabled");

    constexpr int kNumDirs = (kHasSend ? 1 : 0) + (kHasRecv ? 1 : 0);
    constexpr bool kSingleGroup = (kNumDirs == 1);
    constexpr int kSendDir = 0;
    constexpr int kRecvDir = kHasSend ? 1 : 0;

    const int sm_id = static_cast<int>(blockIdx.x);
    const int my_local = params.rank % kNumLocalRanks;
    const int dir = kSingleGroup ? 0 : static_cast<int>(threadIdx.x / kGroupSize);
    const int wg_tid = kSingleGroup ? static_cast<int>(threadIdx.x)
                                    : static_cast<int>(threadIdx.x % kGroupSize);

    __shared__ void* s_p2p[kNumLocalRanks];
    __shared__ PPBucketState s_send_state[kHasSend ? kNumLocalRanks : 1];
    __shared__ PPBucketState s_recv_state[kHasRecv ? kNumLocalRanks : 1];
    __shared__ PPBucketState s_gin_send_state[(kUseGinInter && kHasSend) ? kMaxSmemGinBuckets : 1];
    __shared__ PPBucketState s_gin_recv_state[(kUseGinInter && kHasRecv) ? kMaxSmemGinBuckets : 1];
    __shared__ int s_gin_lock;
    __shared__ PPWorkItem s_cur[kNumDirs];

    for (int i = static_cast<int>(threadIdx.x); i < kNumLocalRanks; i += static_cast<int>(blockDim.x)) {
        s_p2p[i] = reinterpret_cast<void**>(params.signal_buffer)[i];
    }
    if (threadIdx.x == 0) {
        s_gin_lock = 0;
    }
    __syncthreads();

    if constexpr (kHasSend) {
        if (dir == kSendDir) {
            constexpr bool kNeedGinLock = kHasRecv && !kGinSplitCtx && (kGinSharingMode != 1);
            const int gin_send_ctx = (kUseGinInter && sm_id < params.inter_gin_sms)
                ? pp_gin_send_ctx<kGinSplitCtx>(params.dev_comm, sm_id)
                : 0;
            PPSendScheduler<kNumLocalRanks, kIntraRing, kUseGinInter, kGinSplitCtx, kGinAsyncFlush, kGinPeerRing, kGinLeadChunk, kGinLeadSubBytes> sched;
            uint32_t gin_unflushed = 0u;
            if (wg_tid == 0) {
                PPBucketState* gin_send_state = s_gin_send_state;
                if constexpr (kUseGinInter) {
                    if (params.num_gin_send_buckets > kMaxSmemGinBuckets && sm_id < params.inter_gin_sms) {
                        gin_send_state = params.gin_send_state_gmem +
                            static_cast<size_t>(sm_id) * static_cast<size_t>(params.num_gin_send_buckets);
                    }
                }
                sched.init(params, s_p2p, s_send_state, gin_send_state, my_local, sm_id);
            }
            while (true) {
                if (wg_tid == 0) {
                    PPWorkItem item;
                    if (!sched.next_task(item)) {
                        item.flags = kTaskSentinel;
                    }
                    if constexpr (kUseGinInter) {
                        if constexpr (kGinAsyncFlush) {
                            if ((item.flags & kTaskGinWaitSlot) != 0u) {
                                const uint32_t lslot = (item.flags >> kTaskGinSlotShift) & kTaskGinSlotMask;
                                ncclGinRequest_t req = *pp_gin_req_ptr(
                                    params.gin_req_buf, sm_id, params.send_ring_depth, lslot);
                                ncclGin gin{params.dev_comm, gin_send_ctx,
                                            pp_gin_sharing_mode_enum<kGinSharingMode>()};
                                if constexpr (kNeedGinLock) pp_gin_lock(&s_gin_lock);
                                gin.wait(req, ncclCoopThread{}, ncclGin_None{}, cuda::memory_order_acquire);
                                if constexpr (kNeedGinLock) pp_gin_unlock(&s_gin_lock);
                            }
                        } else if ((item.flags & kTaskGinFlushBefore) != 0u) {
                            ncclGin gin{params.dev_comm, gin_send_ctx,
                                        pp_gin_sharing_mode_enum<kGinSharingMode>()};
                            if constexpr (kNeedGinLock) pp_gin_lock(&s_gin_lock);
                            gin.flush(ncclCoopThread());
                            if constexpr (kNeedGinLock) pp_gin_unlock(&s_gin_lock);
                            gin_unflushed = 0u;
                        }
                    }
                    s_cur[kSendDir] = item;
                }
                pp_wg_sync<1, kSingleGroup, kGroupSize>();
                const PPWorkItem task = s_cur[kSendDir];
                if ((task.flags & kTaskSentinel) != 0u) {
                    if constexpr (kUseGinInter && kGinPeerRing && !kGinAsyncFlush) {
                        const bool need_exit_flush =
                            kGinExitFlush ||
                            (params.num_inter_peers * params.inter_ring > params.send_ring_depth);
                        if (wg_tid == 0 && need_exit_flush && gin_unflushed > 0u) {
                            ncclGin gin{params.dev_comm, gin_send_ctx,
                                        pp_gin_sharing_mode_enum<kGinSharingMode>()};
                            if constexpr (kNeedGinLock) pp_gin_lock(&s_gin_lock);
                            gin.flush(ncclCoopThread());
                            if constexpr (kNeedGinLock) pp_gin_unlock(&s_gin_lock);
                        }
                    }
                    (void)gin_unflushed;
                    (void)gin_send_ctx;
                    break;
                }
                pp_group_copy<kAligned16, kUseF8>(
                    reinterpret_cast<uint8_t*>(task.dst_addr),
                    reinterpret_cast<const uint8_t*>(task.src_addr),
                    task.nbytes, wg_tid, kGroupSize);
                // Always fence peer/HBM writes at system scope before wg_tid 0
                // signals data_ready (required for multi-tray MNNVL NVSwitch
                // ordering, GIN RDMA puts, and mapped-host IB flags).
                __threadfence_system();
                pp_wg_sync<1, kSingleGroup, kGroupSize>();
                if (wg_tid == 0) {
                    if constexpr (kUseGinInter) {
                        if ((task.flags & kTaskGinSend) != 0u) {
                            ncclGin gin{params.dev_comm, gin_send_ctx,
                                        pp_gin_sharing_mode_enum<kGinSharingMode>()};
                            ncclTeam world = ncclTeamWorld(params.dev_comm);
                            if constexpr (kNeedGinLock) pp_gin_lock(&s_gin_lock);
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
                            if constexpr (kNeedGinLock) pp_gin_unlock(&s_gin_lock);
                            ++gin_unflushed;
                        } else {
                            pp_signal_complete(task.sig_addr, task.sig_val, task.done_counter_addr, task.num_stripes);
                        }
                    } else {
                        pp_signal_complete(task.sig_addr, task.sig_val, task.done_counter_addr, task.num_stripes);
                    }
                }
            }
            return;
        }
    }

    if constexpr (kHasRecv) {
        if (dir == kRecvDir) {
            constexpr bool kNeedGinLock = kHasSend && !kGinSplitCtx && (kGinSharingMode != 1);
            const int gin_ack_ctx = (kUseGinInter && sm_id < params.inter_gin_sms)
                ? pp_gin_ack_ctx<kGinSplitCtx>(params.dev_comm, sm_id, params.inter_gin_sms)
                : 0;
            PPRecvScheduler<kNumLocalRanks, kIntraRing, kUseGinInter, kGinSplitCtx, kGinLeadChunk, kGinLeadSubBytes> sched;
            if (wg_tid == 0) {
                PPBucketState* gin_recv_state = s_gin_recv_state;
                if constexpr (kUseGinInter) {
                    if (params.num_gin_recv_buckets > kMaxSmemGinBuckets && sm_id < params.inter_gin_sms) {
                        gin_recv_state = params.gin_recv_state_gmem +
                            static_cast<size_t>(sm_id) * static_cast<size_t>(params.num_gin_recv_buckets);
                    }
                }
                sched.init(params, s_p2p, s_recv_state, gin_recv_state, my_local, sm_id);
            }
            while (true) {
                if (wg_tid == 0) {
                    PPWorkItem item;
                    if (!sched.next_task(item)) {
                        item.flags = kTaskSentinel;
                    }
                    s_cur[kRecvDir] = item;
                }
                pp_wg_sync<2, kSingleGroup, kGroupSize>();
                const PPWorkItem task = s_cur[kRecvDir];
                if ((task.flags & kTaskSentinel) != 0u) {
                    (void)gin_ack_ctx;
                    break;
                }
                pp_group_copy<kAligned16, kUseF8>(
                    reinterpret_cast<uint8_t*>(task.dst_addr),
                    reinterpret_cast<const uint8_t*>(task.src_addr),
                    task.nbytes, wg_tid, kGroupSize);
                if ((task.flags & kTaskSysScope) != 0u && (task.flags & kTaskGinRecv) == 0u) {
                    __threadfence_system();
                }
                pp_wg_sync<2, kSingleGroup, kGroupSize>();
                if (wg_tid == 0) {
                    if constexpr (kUseGinInter) {
                        if ((task.flags & kTaskGinRecv) != 0u) {
                            ncclGin gin{params.dev_comm, gin_ack_ctx,
                                        pp_gin_sharing_mode_enum<kGinSharingMode>()};
                            ncclTeam world = ncclTeamWorld(params.dev_comm);
                            if constexpr (kNeedGinLock) pp_gin_lock(&s_gin_lock);
                            gin.signal(world, static_cast<int>(task.num_stripes),
                                       ncclGin_SignalInc{task.gin_sig_idx});
                            if constexpr (kNeedGinLock) pp_gin_unlock(&s_gin_lock);
                        } else {
                            pp_signal_complete(task.sig_addr, task.sig_val, task.done_counter_addr, task.num_stripes);
                        }
                    } else {
                        pp_signal_complete(task.sig_addr, task.sig_val, task.done_counter_addr, task.num_stripes);
                    }
                }
            }
            return;
        }
    }
}
