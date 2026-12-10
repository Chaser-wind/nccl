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

constexpr int kThreadGroupSize = 256;

template <bool kAligned16, bool kUseF8>
__device__ __forceinline__ void pp_group_copy(
    uint8_t* dst,
    const uint8_t* src,
    uint32_t nbytes,
    int tid,
    int gsize)
{
    if constexpr (kUseF8) {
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

template <int kBarId, bool kSingleGroup>
__device__ __forceinline__ void pp_wg_sync() {
    if constexpr (kSingleGroup) {
        __syncthreads();
    } else {
        asm volatile("bar.sync %0, %1;" :: "n"(kBarId), "n"(kThreadGroupSize) : "memory");
    }
}

}  // namespace pace_jit::pp

extern "C" __global__ void __launch_bounds__((kHasSend + kHasRecv) * pace_jit::pp::kThreadGroupSize, 1)
pace_pp_thread_kernel(pace_jit::pp::PPBatchParams params)
{
    using namespace pace_jit::pp;

    static_assert(kNumLocalRanks >= 1, "kNumLocalRanks must be >= 1");
    static_assert(kIntraRing >= 1, "kIntraRing must be >= 1");
    static_assert(kHasSend || kHasRecv, "At least one of kHasSend or kHasRecv must be enabled");

    constexpr int kNumDirs = (kHasSend ? 1 : 0) + (kHasRecv ? 1 : 0);
    constexpr bool kSingleGroup = (kNumDirs == 1);
    constexpr int kSendDir = 0;
    constexpr int kRecvDir = kHasSend ? 1 : 0;

    const int sm_id = static_cast<int>(blockIdx.x);
    const int my_local = params.rank % kNumLocalRanks;
    const int dir = kSingleGroup ? 0 : static_cast<int>(threadIdx.x / kThreadGroupSize);
    const int wg_tid = kSingleGroup ? static_cast<int>(threadIdx.x)
                                    : static_cast<int>(threadIdx.x % kThreadGroupSize);

    __shared__ void* s_p2p[kNumLocalRanks];
    __shared__ IntraBucketState s_send_state[kHasSend ? kNumLocalRanks : 1];
    __shared__ IntraBucketState s_recv_state[kHasRecv ? kNumLocalRanks : 1];
    __shared__ PPWorkItem s_cur[kNumDirs];

    for (int i = static_cast<int>(threadIdx.x); i < kNumLocalRanks; i += static_cast<int>(blockDim.x)) {
        s_p2p[i] = reinterpret_cast<void**>(params.signal_buffer)[i];
    }
    __syncthreads();

    if constexpr (kHasSend) {
        if (dir == kSendDir) {
            PPSendScheduler<kNumLocalRanks, kIntraRing> sched;
            if (wg_tid == 0) {
                sched.init(params, s_p2p, s_send_state, my_local, sm_id);
            }
            while (true) {
                if (wg_tid == 0) {
                    PPWorkItem item;
                    if (!sched.next_task(item)) {
                        item.flags = kTaskSentinel;
                    }
                    s_cur[kSendDir] = item;
                }
                pp_wg_sync<1, kSingleGroup>();
                const PPWorkItem task = s_cur[kSendDir];
                if ((task.flags & kTaskSentinel) != 0u) {
                    break;
                }
                pp_group_copy<kAligned16, kUseF8>(
                    reinterpret_cast<uint8_t*>(task.dst_addr),
                    reinterpret_cast<const uint8_t*>(task.src_addr),
                    task.nbytes, wg_tid, kThreadGroupSize);
                // Always fence peer/HBM writes at system scope before wg_tid 0
                // signals data_ready (required for multi-tray MNNVL NVSwitch
                // ordering as well as mapped-host IB flags).
                __threadfence_system();
                pp_wg_sync<1, kSingleGroup>();
                if (wg_tid == 0) {
                    pp_signal_complete(task.sig_addr, task.sig_val, task.done_counter_addr, task.num_stripes);
                }
            }
            return;
        }
    }

    if constexpr (kHasRecv) {
        if (dir == kRecvDir) {
            PPRecvScheduler<kNumLocalRanks, kIntraRing> sched;
            if (wg_tid == 0) {
                sched.init(params, s_p2p, s_recv_state, my_local, sm_id);
            }
            while (true) {
                if (wg_tid == 0) {
                    PPWorkItem item;
                    if (!sched.next_task(item)) {
                        item.flags = kTaskSentinel;
                    }
                    s_cur[kRecvDir] = item;
                }
                pp_wg_sync<2, kSingleGroup>();
                const PPWorkItem task = s_cur[kRecvDir];
                if ((task.flags & kTaskSentinel) != 0u) {
                    break;
                }
                pp_group_copy<kAligned16, kUseF8>(
                    reinterpret_cast<uint8_t*>(task.dst_addr),
                    reinterpret_cast<const uint8_t*>(task.src_addr),
                    task.nbytes, wg_tid, kThreadGroupSize);
                if ((task.flags & kTaskSysScope) != 0u) {
                    __threadfence_system();
                }
                pp_wg_sync<2, kSingleGroup>();
                if (wg_tid == 0) {
                    pp_signal_complete(task.sig_addr, task.sig_val, task.done_counter_addr, task.num_stripes);
                }
            }
            return;
        }
    }
}
