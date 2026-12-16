#pragma once

#include <cstddef>
#include <cstdint>
#include <pace_jit/ag/ag_common.cuh>

// ==========================================================================
// DeepJIT NVLS Hardware Multicast (multimem.st) AllGather Kernel
// (Hopper sm_90+ / Blackwell sm_100+/sm_103+ NVSwitch)
//
// Expects compile-time constexpr constants injected by ag_ring.cpp:
//   kNumLocalRanks, kNumRanks, kNumNodes, kSingleNode, kSingleTensor,
//   kNvlRing, kRdmaRing, kSlotBytes
//
// Architecture:
//   - Single-node (N=1, Nlr>=2) AND Multi-node (N>1, Nlr>=2, outer rail-aligned
//     GIN RDMA ring + inner 1-hop hardware multicast broadcast).
//   - Single-tensor AND fused multi-tensor (16B-aligned).
//   - Divides each SM's nvl_recv ring slot (kSlotBytes) into kNumLocalRanks
//     equal sub-slots of kSubBytes = align_down(kSlotBytes / kNumLocalRanks, 16).
//   - Each step:
//       1. Wait NVL slot ack (if ep > 1) and RDMA prereqs (if multi-node).
//       2. 1-hop hardware multicast broadcast (`multimem.st.global.v4.f32`) of
//          this rank's slice to all local peers' HBM, while simultaneously
//          writing own output shard and (if multi-node) staging rdma_send_slot.
//       3. Post overlapped RDMA ack/put (if multi-node) + 1-instruction
//          hardware multicast barrier (`multimem.red.release.sys.add.u32`).
//       4. Local HBM fanout copy (8 TB/s) of the other Nlr-1 peers' slices
//          into output using 4x unrolled non-allocating loads + streaming stores.
//       5. Release slot via `multimem.red.release.sys.add.u32`.
//   - Uses a dedicated signal region at 2 MiB offset inside signal_buffer and
//     dedicated GIN signal pair (wg = 3) so consecutive calls can freely switch
//     between Multimem and Ring-TMA / ThreadCopy without counter collisions.
// ==========================================================================

#ifndef PACE_AG_MM_IMAP
#define PACE_AG_MM_IMAP 0
#endif
#ifndef PACE_AG_MM_TMA
#define PACE_AG_MM_TMA 0
#endif
#ifndef PACE_AG_MM_CONS_MODE
#define PACE_AG_MM_CONS_MODE 0
#endif
#ifndef PACE_AG_MM_TMA_CHUNK
#define PACE_AG_MM_TMA_CHUNK 16384
#endif
#ifndef PACE_AG_MM_PROD_STAGES
#define PACE_AG_MM_PROD_STAGES 4
#endif
#ifndef PACE_AG_MM_CONS_STAGES
#define PACE_AG_MM_CONS_STAGES 4
#endif
#ifndef PACE_AG_MM_RING
#define PACE_AG_MM_RING 0
#endif
#ifndef PACE_AG_MM_GRAY
#define PACE_AG_MM_GRAY 0
#endif
#ifndef PACE_AG_MM_PROD_OUT
#define PACE_AG_MM_PROD_OUT 1
#endif
#ifndef PACE_AG_MM_L2_HOT
#define PACE_AG_MM_L2_HOT 1
#endif
#ifndef PACE_AG_MM_GIN_OPT
#define PACE_AG_MM_GIN_OPT 0
#endif
#ifndef PACE_AG_MM_NO_BARRIER
#define PACE_AG_MM_NO_BARRIER 0
#endif
#ifndef PACE_AG_MM_MIN_POLL
#define PACE_AG_MM_MIN_POLL 0
#endif

namespace pace_jit::ag {

constexpr int kAgMmImap = PACE_AG_MM_IMAP;
constexpr int kAgMmTma = PACE_AG_MM_TMA;
constexpr int kAgMmConsModeCfg = PACE_AG_MM_CONS_MODE;
constexpr int kAgMmTmaChunk = PACE_AG_MM_TMA_CHUNK;
constexpr int kAgMmProdStages = PACE_AG_MM_PROD_STAGES;
constexpr int kAgMmConsStages = PACE_AG_MM_CONS_STAGES;
constexpr int kAgMmRingCfg = PACE_AG_MM_RING;
constexpr int kAgMmGray = PACE_AG_MM_GRAY;
constexpr int kAgMmProdOut = PACE_AG_MM_PROD_OUT;
constexpr int kAgMmL2Hot = PACE_AG_MM_L2_HOT;
constexpr int kAgMmGinOpt = PACE_AG_MM_GIN_OPT;
constexpr int kAgMmNoBarrierCfg = PACE_AG_MM_NO_BARRIER;
constexpr int kAgMmMinPollCfg = PACE_AG_MM_MIN_POLL;
constexpr size_t kAgMultimemSigOffset = 2ull * 1024ull * 1024ull;
constexpr int kAgMultimemWgThreads = 256;
constexpr int kAgMultimemProdThreads = 256;
constexpr int kAgMultimemConsThreads = 256;
constexpr int kAgMultimemThreads = 256;
constexpr int kAgMultimemUnroll = 4;

constexpr bool kAgMmUsePC = kSingleNode && (kNvlRing >= 2);
constexpr bool kAgMmUseTma = kAgMmUsePC && (kAgMmTma != 0) && (kAgMmImap == kAgImapNone);
constexpr bool kAgMmMinPoll = kAgMmUsePC && (kAgMmMinPollCfg != 0);
constexpr bool kAgMmNoBarrier = kAgMmUseTma && (!kAgMmMinPoll) && (kAgMmNoBarrierCfg != 0);
constexpr int kAgMmEffConsMode = kAgMmUseTma ? kAgMmConsModeCfg : 0;
constexpr bool kAgMmSingleWarpProd = kAgMmUseTma && (kAgMmEffConsMode == 3 || kAgMmEffConsMode == 4);
constexpr bool kAgMmDirectThreadCons = kAgMmUseTma
    && (kAgMmEffConsMode == 0 || kAgMmEffConsMode == 3 || kAgMmEffConsMode == 4);
constexpr int kAgMmProdT = kAgMmUseTma
    ? (kAgMmSingleWarpProd ? 32 : 64)
    : (kAgMmUsePC ? kAgMultimemProdThreads : kAgMultimemWgThreads);
constexpr int kAgMmConsT = kAgMmUseTma
    ? ((kAgMmEffConsMode == 3)
           ? 480
           : ((kAgMmEffConsMode == 4)
                  ? 384
                  : ((kAgMmEffConsMode == 2 || kAgMmEffConsMode == 5)
                         ? 128
                         : ((kAgMmEffConsMode == 1) ? 64 : 448))))
    : (kAgMmUsePC ? kAgMultimemConsThreads : kAgMultimemWgThreads);
constexpr int kAgMmLaunchThreads = kAgMmUsePC ? (kAgMmProdT + kAgMmConsT) : kAgMultimemWgThreads;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

template <bool kL2Hot = false>
__device__ __forceinline__ void ag_mm_tma_store_1d(
    const void* smem_ptr, void* mm_gmem_ptr, int num_bytes) {
    auto smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if constexpr (kL2Hot) {
        asm volatile(
            "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;\n"
            :: "l"(mm_gmem_ptr), "r"(smem_int_ptr), "r"(num_bytes), "l"(kEvictNormal)
            : "memory");
    } else {
        asm volatile(
            "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
            :: "l"(mm_gmem_ptr), "r"(smem_int_ptr), "r"(num_bytes)
            : "memory");
    }
}

template <int kThreads>
__device__ __forceinline__ void ag_mm_wg_sync(int bar_id) {
    asm volatile("bar.sync %0, %1;" :: "r"(bar_id), "n"(kThreads) : "memory");
}

__device__ __forceinline__ uint4 ag_mm_ld_nc_u4(const uint4* ptr) {
    uint4 v;
    asm volatile(
        LD_NC_FUNC ".v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ag_mm_st_cs_u4(uint4* ptr, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void ag_mm_st_v4(void* mm_ptr, uint4 v) {
    asm volatile(
        "multimem.st.global.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(mm_ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
struct alignas(32) ag_mm_u32x8 {
    uint32_t a, b, c, d, e, f, g, h;
};

__device__ __forceinline__ ag_mm_u32x8 ag_mm_ld_nc_u8(const ag_mm_u32x8* ptr) {
    ag_mm_u32x8 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d),
          "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ag_mm_st_cs_u8(ag_mm_u32x8* ptr, const ag_mm_u32x8& v) {
    asm volatile(
        "st.global.cs.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "l"(ptr), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d),
           "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
}
#endif

__device__ __forceinline__ void ag_mm_red_release_sys_add_u32(uint32_t* mm_sig_ptr) {
    asm volatile(
        "multimem.red.release.sys.add.u32 [%0], 1;"
        :: "l"(mm_sig_ptr)
        : "memory");
}

__device__ __forceinline__ uint32_t ag_mm_ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t ret = 0;
    asm volatile(
        "ld.acquire.sys.global.u32 %0, [%1];"
        : "=r"(ret)
        : "l"(ptr)
        : "memory");
    return ret;
}

__device__ __forceinline__ uint64_t ag_mm_ld_reduce_acquire_sys_min_u64(const uint64_t* mm_ptr) {
    uint64_t ret = 0;
    asm volatile(
        "multimem.ld_reduce.acquire.sys.global.min.u64 %0, [%1];"
        : "=l"(ret)
        : "l"(mm_ptr)
        : "memory");
    return ret;
}

template <bool kSingleNode, int kNumLocalRanks, int kNumNodes>
__device__ __forceinline__ uint64_t ag_mm_wait_min_u64_ge(
    const uint64_t* mm_ptr,
    uint64_t target,
    const char* tag,
    ncclDevComm dev_comm,
    int arrival_sig_base,
    int round_n,
    int rank,
    uint32_t sm_id,
    int cuda_device_id) {
    const auto start_t = clock64();
    uint64_t value = 0;
    while ((value = ag_mm_ld_reduce_acquire_sys_min_u64(mm_ptr)) < target) {
        if (clock64() - start_t > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %u] ag_multimem %s min_u64 wait timeout: %llu !>= %llu\n",
                   rank, cuda_device_id, sm_id, tag,
                   static_cast<unsigned long long>(value),
                   static_cast<unsigned long long>(target));
#ifdef PACE_ARRIVAL_DEBUG
            if constexpr (!kSingleNode) {
                ::dump_arrival_status(dev_comm, kNumLocalRanks, kNumNodes,
                                      rank % kNumLocalRanks, rank / kNumLocalRanks,
                                      arrival_sig_base, round_n, rank, static_cast<int>(sm_id),
                                      cuda_device_id);
            }
#else
            (void)dev_comm;
            (void)arrival_sig_base;
            (void)round_n;
#endif
            __trap();
        }
    }
    return value;
}

template <bool kSingleNode, int kNumLocalRanks, int kNumNodes>
__device__ __forceinline__ void ag_mm_wait_sig_ge(
    const uint32_t* sig_ptr,
    uint32_t target,
    const char* tag,
    ncclDevComm dev_comm,
    int arrival_sig_base,
    int round_n,
    int rank,
    uint32_t sm_id,
    int cuda_device_id) {
    const auto start_t = clock64();
    uint32_t value = 0;
    while (static_cast<uint32_t>((value = ag_mm_ld_acquire_sys_u32(sig_ptr)) - target) > 0x7FFFFFFFu) {
        if (clock64() - start_t > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %u] ag_multimem %s wait timeout: %u !>= %u\n",
                   rank, cuda_device_id, sm_id, tag, value, target);
#ifdef PACE_ARRIVAL_DEBUG
            if constexpr (!kSingleNode) {
                ::dump_arrival_status(dev_comm, kNumLocalRanks, kNumNodes,
                                      rank % kNumLocalRanks, rank / kNumLocalRanks,
                                      arrival_sig_base, round_n, rank, static_cast<int>(sm_id),
                                      cuda_device_id);
            }
#else
            (void)dev_comm;
            (void)arrival_sig_base;
            (void)round_n;
#endif
            __trap();
        }
    }
}

template <int kImap = 0>
__device__ __forceinline__ uint4 ag_mm_ld_src_u4(const uint4* src, size_t idx) {
    if constexpr (kImap == kAgImapFp32ToBf16) {
        const uint4 a = ag_mm_ld_nc_u4(src + (idx << 1));
        const uint4 b = ag_mm_ld_nc_u4(src + (idx << 1) + 1);
        const int4 lo = {static_cast<int>(a.x), static_cast<int>(a.y),
                         static_cast<int>(a.z), static_cast<int>(a.w)};
        const int4 hi = {static_cast<int>(b.x), static_cast<int>(b.y),
                         static_cast<int>(b.z), static_cast<int>(b.w)};
        const int4 c = fp32x8_to_bf16x8(lo, hi);
        return {static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y),
                static_cast<uint32_t>(c.z), static_cast<uint32_t>(c.w)};
    } else {
        return ag_mm_ld_nc_u4(src + idx);
    }
}

template <bool kWriteRdma, bool kWriteOut, int kGroupThreads = kAgMultimemWgThreads, int kImap = 0>
__device__ __forceinline__ void ag_mm_bcast_contiguous(
    const uint4* src,
    uint4* mm_dst,
    uint4* out_dst,
    uint4* rdma_dst,
    size_t n_v4,
    size_t wg_tid) {
    // Warp-contiguous coalesced unrolling (each warp streams kUnroll * 32 * 16B = 4 KiB
    // contiguously) so all kUnroll multimem.st instructions issue back-to-back to hide
    // NVSwitch latency.
    constexpr int kUnroll = 8;
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);  // 256 uint4 = 4 KiB
    constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
    const size_t warp_id = wg_tid >> 5;
    const size_t lane_id = wg_tid & 31u;
    const size_t main_n = (n_v4 / kGroupChunk) * kGroupChunk;
    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        uint4 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = ag_mm_ld_src_u4<kImap>(src, base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = base + static_cast<size_t>(u) * kWarp;
            ag_mm_st_v4(mm_dst + idx, v[u]);
        }
        if constexpr (kWriteOut) {
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                ag_mm_st_cs_u4(out_dst + idx, v[u]);
            }
        }
        if constexpr (kWriteRdma) {
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                ag_mm_st_cs_u4(rdma_dst + idx, v[u]);
            }
        }
    }
    #pragma unroll 4
    for (size_t idx = main_n + wg_tid; idx < n_v4; idx += static_cast<size_t>(kGroupThreads)) {
        const uint4 v = ag_mm_ld_src_u4<kImap>(src, idx);
        ag_mm_st_v4(mm_dst + idx, v);
        if constexpr (kWriteOut) {
            ag_mm_st_cs_u4(out_dst + idx, v);
        }
        if constexpr (kWriteRdma) {
            ag_mm_st_cs_u4(rdma_dst + idx, v);
        }
    }
}

template <int kGroupThreads = kAgMultimemWgThreads>
__device__ __forceinline__ void ag_mm_copy_local_contiguous(
    const uint4* src,
    uint4* dst,
    size_t n_v4,
    size_t wg_tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31u) == 0u) {
        const size_t n_v8 = n_v4 >> 1;
        const auto* s8 = reinterpret_cast<const ag_mm_u32x8*>(src);
        auto* d8 = reinterpret_cast<ag_mm_u32x8*>(dst);
        constexpr int kUnroll = (kGroupThreads > 256) ? 4 : 8;
        constexpr size_t kWarp = 32;
        constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
        constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
        const size_t warp_id = wg_tid >> 5;
        const size_t lane_id = wg_tid & 31u;
        const size_t main_n = (n_v8 / kGroupChunk) * kGroupChunk;
        for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
            ag_mm_u32x8 v[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                v[u] = ag_mm_ld_nc_u8(s8 + base + static_cast<size_t>(u) * kWarp);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                ag_mm_st_cs_u8(d8 + base + static_cast<size_t>(u) * kWarp, v[u]);
            }
        }
        const size_t tail_base = main_n + wg_tid;
        if (tail_base < n_v8) {
            ag_mm_u32x8 tv[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kGroupThreads);
                if (idx < n_v8) {
                    tv[u] = ag_mm_ld_nc_u8(s8 + idx);
                }
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kGroupThreads);
                if (idx < n_v8) {
                    ag_mm_st_cs_u8(d8 + idx, tv[u]);
                }
            }
        }
        if (((n_v4 & 1u) != 0u) && wg_tid == 0u) {
            ag_mm_st_cs_u4(dst + (n_v4 - 1u), ag_mm_ld_nc_u4(src + (n_v4 - 1u)));
        }
        return;
    }
#endif
    constexpr int kUnroll = (kGroupThreads > 256) ? 4 : 8;
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
    constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
    const size_t warp_id = wg_tid >> 5;
    const size_t lane_id = wg_tid & 31u;
    const size_t main_n = (n_v4 / kGroupChunk) * kGroupChunk;
    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        uint4 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = ag_mm_ld_nc_u4(src + base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            ag_mm_st_cs_u4(dst + base + static_cast<size_t>(u) * kWarp, v[u]);
        }
    }
    const size_t tail_base = main_n + wg_tid;
    if (tail_base < n_v4) {
        uint4 tv[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kGroupThreads);
            if (idx < n_v4) {
                tv[u] = ag_mm_ld_nc_u4(src + idx);
            }
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kGroupThreads);
            if (idx < n_v4) {
                ag_mm_st_cs_u4(dst + idx, tv[u]);
            }
        }
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

}  // namespace pace_jit::ag

extern "C" __global__ void __launch_bounds__(pace_jit::ag::kAgMmLaunchThreads, 1)
pace_ag_multimem_kernel(
    uint64_t input_ptr,
    uint64_t output_ptr,
    uint64_t tensor_bytes,
    uint64_t* args_gpu,
    int num_tensors,
    ncclWindow_t gin_win,
    void* gin_buffer,
    void* signal_buffer,
    void* multimem_ptr,
    size_t buffer_bytes,
    int rank,
    ncclDevComm dev_comm,
    int arrival_sig_base,
    int round_n,
    int cuda_device_id,
    uint64_t eff_sub_bytes)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_jit::ag;

    static_assert(kNumLocalRanks >= 2 && kNumNodes >= 1 && kNumRanks == kNumLocalRanks * kNumNodes,
                  "Invalid multimem topology constants");
    static_assert(kNvlRing >= 1, "kNvlRing must be >= 1");
    static_assert(kSingleNode || kRdmaRing >= 1, "kRdmaRing must be >= 1 for multi-node");

    constexpr bool kUseProducerConsumer = kAgMmUsePC;
    constexpr size_t kNvlRecvArea = static_cast<size_t>(kNvlRing) * kSlotBytes;
    constexpr int kMmRingMax = (kNvlRing > 8) ? kNvlRing : 8;
    constexpr size_t kMmRingDiv = (kAgMmRingCfg > 0) ? static_cast<size_t>(kAgMmRingCfg) : 1ull;
    constexpr bool kMmRingCfgValid =
        (kAgMmRingCfg >= 1 && kAgMmRingCfg <= kMmRingMax)
        && (((kNvlRecvArea / kMmRingDiv) & ~size_t(255))
            >= (256ull * static_cast<size_t>(kNumLocalRanks)));
    constexpr int kMmRing = (kUseProducerConsumer && kMmRingCfgValid)
        ? kAgMmRingCfg
        : kNvlRing;
    constexpr size_t kMmSlotBytes = (kNvlRecvArea / static_cast<size_t>(kMmRing)) & ~size_t(255);
    static_assert(kMmSlotBytes >= 256 && static_cast<size_t>(kMmRing) * kMmSlotBytes <= kNvlRecvArea,
                  "kMmSlotBytes must fit within nvl_recv area");
    constexpr size_t kRawSubBytes = (kMmSlotBytes / static_cast<size_t>(kNumLocalRanks)) & ~size_t(31);
    // Adaptive P/C sub-chunk cap (~1 MiB / Nlr: 256 KiB for Nlr<=4, 128 KiB for
    // Nlr<=8, 64 KiB for Nlr>8) so small Nlr avoids redundant multimem.red
    // barriers while larger Nlr keeps >=2 slots/SM P/C overlap at 64 MiB.
    constexpr size_t kSubCap = (kAgMmRingCfg > 0)
        ? kRawSubBytes
        : ((kNumLocalRanks <= 4)
               ? 262144ull
               : ((kNumLocalRanks <= 8) ? 131072ull : 65536ull));
    constexpr size_t kSubBytes = (kUseProducerConsumer && kRawSubBytes > kSubCap)
        ? kSubCap
        : kRawSubBytes;
    static_assert(kSubBytes >= 256 && (kSubBytes % 32) == 0, "kSubBytes must be >= 256 and 32B-aligned");
    static_assert(!kAgMmSingleWarpProd || (kAgMmProdT == 32 && (kAgMmConsT == 480 || kAgMmConsT == 384)),
                  "Single-warp TMA Producer requires 32P + 480C/384C");

    constexpr size_t kSigRingSlots = (kNvlRing > 8) ? static_cast<size_t>(kNvlRing) : 8ull;
    static_assert(static_cast<size_t>(kMmRing) <= kSigRingSlots,
                  "kMmRing must not exceed kSigRingSlots");
    constexpr size_t kLegacySigU32 = kSigRingSlots * 2ull;
    constexpr size_t kNoBarSigU32 = static_cast<size_t>(kNumLocalRanks) + kSigRingSlots;
    constexpr size_t kSigU32 = kAgMmNoBarrier ? kNoBarSigU32 : kLegacySigU32;
    constexpr size_t kBaseSlotFieldOff = kAgMmMinPoll
        ? 120ull
        : align_up<size_t>(kSigU32 * sizeof(uint32_t), 8ull);
    constexpr size_t kPerSmSigBytes = kAgMmMinPoll
        ? kAgMmMinPollSigPerSmBytes
        : align_up<size_t>(kBaseSlotFieldOff + sizeof(uint64_t), 128ull);
    constexpr size_t kSigRegionOffset = kAgMmMinPoll
        ? kAgMmMinPollSigOffset
        : (kAgMmNoBarrier ? kAgMultimemNoBarSigOffset : kAgMultimemSigOffset);

    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int node_id = rank / kNumLocalRanks;
    const int local_rank = rank % kNumLocalRanks;

    emit_arrival_beacon<kSingleNode, kNumLocalRanks, kNumNodes>(
        dev_comm, rank, sm_id, arrival_sig_base);

    extern __shared__ __align__(128) uint8_t s_mm_tma_buf[];
    constexpr int kProdStages = kAgMmUseTma ? kAgMmProdStages : 2;
    constexpr int kConsStages = kAgMmUseTma ? kAgMmConsStages : 2;
    constexpr int kConsTmaWGs = (kAgMmEffConsMode == 5)
        ? 4
        : ((kAgMmEffConsMode == 2) ? 2 : ((kAgMmEffConsMode == 1) ? 1 : 0));
    __shared__ pace_jit::TmaRingMeta<kProdStages> s_prod_meta;
    __shared__ pace_jit::TmaRingMeta<kConsStages> s_cons_meta[kConsTmaWGs > 0 ? kConsTmaWGs : 1];
    __shared__ volatile int s_cons_peer_ring[kConsTmaWGs > 0 ? kConsTmaWGs : 1][kConsStages];
    __shared__ int s_mm_ready_list[2][kNumLocalRanks];
    __shared__ int s_mm_ready_cnt[2];
    __shared__ uint64_t s_mm_min_prod;

    __shared__ uint64_t s_input_ptrs[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_output_ptrs[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_tensor_bytes[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_prefix_bytes[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_total_bytes;

    if constexpr (kAgMmUseTma) {
        if (threadIdx.x == 0) {
            pace_jit::tma_ring_init<kProdStages>(s_prod_meta);
            #pragma unroll
            for (int w = 0; w < kConsTmaWGs; ++w) {
                pace_jit::tma_ring_init<kConsStages>(s_cons_meta[w]);
            }
        }
    }
    if constexpr (!kSingleTensor) {
        for (int i = static_cast<int>(threadIdx.x); i < num_tensors; i += static_cast<int>(blockDim.x)) {
            s_input_ptrs[i] = __ldg(args_gpu + i * 4 + 0);
            s_tensor_bytes[i] = __ldg(args_gpu + i * 4 + 1);
            s_output_ptrs[i] = __ldg(args_gpu + i * 4 + 2);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint64_t prefix = 0;
            for (int i = 0; i < num_tensors; ++i) {
                prefix += s_tensor_bytes[i];
                s_prefix_bytes[i] = prefix;
            }
            s_total_bytes = prefix;
        }
        __syncthreads();
    } else if constexpr (kAgMmUseTma) {
        __syncthreads();
    }

    const uint64_t total_bytes = kSingleTensor ? tensor_bytes : s_total_bytes;
    const uint64_t total_f4 = total_bytes >> 4;
    if (total_f4 == 0) {
        return;
    }

    const uint64_t total_pairs = ceil_div<uint64_t>(total_f4, 2ull);
    uint64_t sm_pair_start = 0, sm_pair_end = 0;
    get_work_range<uint64_t>(total_pairs, static_cast<int>(num_sms),
                             static_cast<int>(sm_id), sm_pair_start, sm_pair_end);
    const uint64_t sm_f4_start = ag_min<uint64_t>(sm_pair_start * 2ull, total_f4);
    const uint64_t sm_f4_end = ag_min<uint64_t>(sm_pair_end * 2ull, total_f4);
    const uint64_t sm_byte_start = sm_f4_start << 4;
    const uint64_t sm_byte_end = sm_f4_end << 4;
    const uint64_t my_bytes = sm_byte_end - sm_byte_start;
    if (my_bytes == 0) {
        return;
    }

    const size_t sub_bytes = (kUseProducerConsumer && eff_sub_bytes >= 256ull
                              && eff_sub_bytes <= static_cast<uint64_t>(kSubBytes))
        ? static_cast<size_t>(eff_sub_bytes & ~uint64_t(31))
        : kSubBytes;
    const uint64_t sm_slots = ceil_div<uint64_t>(my_bytes, static_cast<uint64_t>(sub_bytes));

    using Layout = SmBufferLayout<kSingleNode, kNumLocalRanks, kNvlRing, kRdmaRing, kSlotBytes>;
    Layout buf(gin_buffer, sm_id);

    uint8_t* mm_data_base = reinterpret_cast<uint8_t*>(multimem_ptr);
    uint8_t* mm_nvl_recv = mm_data_base + static_cast<size_t>(sm_id) * Layout::kPerSmBytes;

    const size_t sm_sig_off = kSigRegionOffset + static_cast<size_t>(sm_id) * kPerSmSigBytes;
    uint8_t* local_sig_block = reinterpret_cast<uint8_t*>(signal_buffer) + sm_sig_off;
    uint8_t* mm_sig_block = mm_data_base + buffer_bytes + sm_sig_off;

    const uint32_t* local_data_sig = reinterpret_cast<const uint32_t*>(local_sig_block);
    const uint32_t* local_ack_sig = local_data_sig + (kAgMmNoBarrier ? static_cast<size_t>(kNumLocalRanks) : kSigRingSlots);
    uint32_t* mm_data_sig = reinterpret_cast<uint32_t*>(mm_sig_block);
    uint32_t* mm_ack_sig = mm_data_sig + (kAgMmNoBarrier ? static_cast<size_t>(kNumLocalRanks) : kSigRingSlots);
    const uint32_t* local_peer_ready = local_data_sig;
    uint32_t* mm_peer_ready = mm_data_sig;
    uint64_t* local_prod_step = reinterpret_cast<uint64_t*>(local_sig_block + 0ull);
    uint64_t* local_cons_step = reinterpret_cast<uint64_t*>(local_sig_block + 64ull);
    const uint64_t* mm_prod_step = reinterpret_cast<const uint64_t*>(mm_sig_block + 0ull);
    const uint64_t* mm_cons_step = reinterpret_cast<const uint64_t*>(mm_sig_block + 64ull);
    uint64_t* local_base_slot_ptr = reinterpret_cast<uint64_t*>(local_sig_block + kBaseSlotFieldOff);
    (void)local_peer_ready;
    (void)mm_peer_ready;
    (void)local_prod_step;
    (void)local_cons_step;
    (void)mm_prod_step;
    (void)mm_cons_step;

    const uint64_t mm_base_slot = __ldg(local_base_slot_ptr);

    const int rdma_next_node = (node_id + 1) % kNumNodes;
    const int rdma_prev_node = (node_id + kNumNodes - 1) % kNumNodes;
    const int rdma_next_rank = rdma_next_node * kNumLocalRanks + local_rank;
    const int rdma_prev_rank = rdma_prev_node * kNumLocalRanks + local_rank;
    // Dedicated GIN signal pair (wg = 3), disjoint from multi-node Ring/TMA/ThreadCopy (wg in {0, 1}).
    const uint32_t r_data_sig = rdma_data_sig_idx(sm_id, 3u);
    const uint32_t r_ack_sig = rdma_ack_sig_idx(sm_id, 3u);

    const uint8_t* input_u8 = reinterpret_cast<const uint8_t*>(input_ptr);
    uint8_t* output_u8 = reinterpret_cast<uint8_t*>(output_ptr);

    auto find_tensor_byte = [&](uint64_t v_off) -> int {
        int lo = 0;
        int hi = num_tensors - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_prefix_bytes[mid] <= v_off) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    };

    constexpr int kProdT = kAgMmProdT;
    constexpr int kConsT = kAgMmConsT;
    const bool is_prod = (!kUseProducerConsumer) || (static_cast<int>(threadIdx.x) < kProdT);
    const size_t prod_tid = static_cast<size_t>(threadIdx.x);
    const size_t cons_tid = kUseProducerConsumer
        ? static_cast<size_t>(static_cast<int>(threadIdx.x) - kProdT)
        : static_cast<size_t>(threadIdx.x);
    (void)is_prod;
    (void)prod_tid;
    (void)cons_tid;

    auto mm_tma_load_input_chunk = [&](pace_jit::TmaRingMeta<kProdStages>& meta,
                                       uint8_t* ring_buf,
                                       uint64_t v_byte_off,
                                       int bytes,
                                       uint32_t iter) {
        if constexpr (kSingleTensor) {
            pace_jit::tma_ring_load_chunk<kProdStages>(
                meta, ring_buf, static_cast<size_t>(kAgMmTmaChunk),
                input_u8 + v_byte_off, bytes, iter, /*evict_first=*/true);
        } else {
            const uint32_t stage = iter % static_cast<uint32_t>(kProdStages);
            const uint32_t phase = (iter / static_cast<uint32_t>(kProdStages)) & 1u;
            mbarrier_wait_parity(&meta.empty[stage], phase);
            uint8_t* smem_slot = ring_buf + static_cast<size_t>(stage) * static_cast<size_t>(kAgMmTmaChunk);
            mbarrier_arrive_and_expect_tx(&meta.full[stage], bytes);
            int t = find_tensor_byte(v_byte_off);
            uint64_t cur = v_byte_off;
            size_t smem_off = 0;
            size_t rem = static_cast<size_t>(bytes);
            while (rem > 0) {
                while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                    ++t;
                }
                const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                const uint8_t* in_p = reinterpret_cast<const uint8_t*>(s_input_ptrs[t]) + (cur - t_lb);
                tma_load_1d(smem_slot + smem_off, in_p, &meta.full[stage],
                            static_cast<int>(sub), /*evict_first=*/true);
                cur += sub;
                smem_off += sub;
                rem -= sub;
            }
        }
    };

    auto mm_tma_load_input_stage = [&](pace_jit::TmaRingMeta<kProdStages>& meta,
                                       uint8_t* ring_buf,
                                       uint32_t stage,
                                       uint64_t v_byte_off,
                                       int bytes) {
        uint8_t* smem_slot = ring_buf + static_cast<size_t>(stage) * static_cast<size_t>(kAgMmTmaChunk);
        mbarrier_arrive_and_expect_tx(&meta.full[stage], bytes);
        if constexpr (kSingleTensor) {
            tma_load_1d(smem_slot, input_u8 + v_byte_off, &meta.full[stage],
                        bytes, /*evict_first=*/true);
        } else {
            int t = find_tensor_byte(v_byte_off);
            uint64_t cur = v_byte_off;
            size_t smem_off = 0;
            size_t rem = static_cast<size_t>(bytes);
            while (rem > 0) {
                while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                    ++t;
                }
                const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                const uint8_t* in_p = reinterpret_cast<const uint8_t*>(s_input_ptrs[t]) + (cur - t_lb);
                tma_load_1d(smem_slot + smem_off, in_p, &meta.full[stage],
                            static_cast<int>(sub), /*evict_first=*/true);
                cur += sub;
                smem_off += sub;
                rem -= sub;
            }
        }
    };
    (void)mm_tma_load_input_stage;

    auto mm_tma_store_output_chunk = [&](const uint8_t* smem_slot,
                                         int src_rank,
                                         uint64_t v_byte_off,
                                         int bytes) {
        if constexpr (kSingleTensor) {
            uint8_t* out_p = output_u8
                + static_cast<uint64_t>(src_rank) * tensor_bytes
                + v_byte_off;
            tma_store_1d<false>(smem_slot, out_p, bytes, /*evict_first=*/true);
        } else {
            int t = find_tensor_byte(v_byte_off);
            uint64_t cur = v_byte_off;
            size_t smem_off = 0;
            size_t rem = static_cast<size_t>(bytes);
            while (rem > 0) {
                while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                    ++t;
                }
                const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                uint8_t* out_p = reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                    + static_cast<uint64_t>(src_rank) * s_tensor_bytes[t]
                    + (cur - t_lb);
                tma_store_1d<false>(smem_slot + smem_off, out_p,
                                    static_cast<int>(sub), /*evict_first=*/true);
                cur += sub;
                smem_off += sub;
                rem -= sub;
            }
        }
    };

    auto store_local_to_output = [&](const uint8_t* src_buf, int src_rank, uint64_t v_off, size_t nbytes, int t_hint) {
        if constexpr (kSingleTensor) {
            uint8_t* out_p = output_u8 + static_cast<uint64_t>(src_rank) * tensor_bytes + v_off;
            ag_mm_copy_local_contiguous<kConsT>(
                reinterpret_cast<const uint4*>(src_buf),
                reinterpret_cast<uint4*>(out_p),
                nbytes >> 4, cons_tid);
        } else {
            int t = t_hint;
            const uint64_t t_lb0 = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
            if (v_off + static_cast<uint64_t>(nbytes) <= s_prefix_bytes[t]) {
                uint8_t* out_p = reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                    + static_cast<uint64_t>(src_rank) * s_tensor_bytes[t]
                    + (v_off - t_lb0);
                ag_mm_copy_local_contiguous<kConsT>(
                    reinterpret_cast<const uint4*>(src_buf),
                    reinterpret_cast<uint4*>(out_p),
                    nbytes >> 4, cons_tid);
            } else {
                uint64_t cur = v_off;
                size_t buf_off = 0;
                size_t rem = nbytes;
                while (rem > 0) {
                    while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                        ++t;
                    }
                    const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                    const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                    uint8_t* out_p = reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                        + static_cast<uint64_t>(src_rank) * s_tensor_bytes[t]
                        + (cur - t_lb);
                    ag_mm_copy_local_contiguous<kConsT>(
                        reinterpret_cast<const uint4*>(src_buf + buf_off),
                        reinterpret_cast<uint4*>(out_p),
                        sub >> 4, cons_tid);
                    cur += sub;
                    buf_off += sub;
                    rem -= sub;
                }
            }
        }
    };

    auto emit_bcast_input = [&](uint8_t* mm_slot_dst, uint8_t* rdma_send_p, bool do_rdma,
                                int my_src_rank, uint64_t v_off, size_t bytes_local, int t_start) {
        const size_t n_v4 = bytes_local >> 4;
        constexpr uint64_t kInScale = (kAgMmImap == kAgImapFp32ToBf16) ? 2ull : 1ull;
        if constexpr (kSingleTensor) {
            const uint4* in_v4 = reinterpret_cast<const uint4*>(input_u8 + v_off * kInScale);
            uint4* out_v4 = reinterpret_cast<uint4*>(
                output_u8 + static_cast<uint64_t>(my_src_rank) * tensor_bytes + v_off);
            if (!kSingleNode && do_rdma) {
                ag_mm_bcast_contiguous<true, true, kProdT, kAgMmImap>(
                    in_v4, reinterpret_cast<uint4*>(mm_slot_dst),
                    out_v4, reinterpret_cast<uint4*>(rdma_send_p), n_v4, prod_tid);
            } else {
                ag_mm_bcast_contiguous<false, true, kProdT, kAgMmImap>(
                    in_v4, reinterpret_cast<uint4*>(mm_slot_dst),
                    out_v4, nullptr, n_v4, prod_tid);
            }
        } else {
            int t = t_start;
            const uint64_t t_lb0 = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
            if (v_off + static_cast<uint64_t>(bytes_local) <= s_prefix_bytes[t]) {
                const uint4* in_v4 = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint8_t*>(s_input_ptrs[t]) + (v_off - t_lb0) * kInScale);
                uint4* out_v4 = reinterpret_cast<uint4*>(
                    reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                    + static_cast<uint64_t>(my_src_rank) * s_tensor_bytes[t]
                    + (v_off - t_lb0));
                if (!kSingleNode && do_rdma) {
                    ag_mm_bcast_contiguous<true, true, kProdT, kAgMmImap>(
                        in_v4, reinterpret_cast<uint4*>(mm_slot_dst),
                        out_v4, reinterpret_cast<uint4*>(rdma_send_p), n_v4, prod_tid);
                } else {
                    ag_mm_bcast_contiguous<false, true, kProdT, kAgMmImap>(
                        in_v4, reinterpret_cast<uint4*>(mm_slot_dst),
                        out_v4, nullptr, n_v4, prod_tid);
                }
            } else {
                uint64_t cur = v_off;
                size_t buf_off = 0;
                size_t rem = bytes_local;
                while (rem > 0) {
                    while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                        ++t;
                    }
                    const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                    const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                    const uint4* in_v4 = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint8_t*>(s_input_ptrs[t]) + (cur - t_lb) * kInScale);
                    uint4* out_v4 = reinterpret_cast<uint4*>(
                        reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                        + static_cast<uint64_t>(my_src_rank) * s_tensor_bytes[t]
                        + (cur - t_lb));
                    if (!kSingleNode && do_rdma) {
                        ag_mm_bcast_contiguous<true, true, kProdT, kAgMmImap>(
                            in_v4, reinterpret_cast<uint4*>(mm_slot_dst + buf_off),
                            out_v4, reinterpret_cast<uint4*>(rdma_send_p + buf_off), sub >> 4, prod_tid);
                    } else {
                        ag_mm_bcast_contiguous<false, true, kProdT, kAgMmImap>(
                            in_v4, reinterpret_cast<uint4*>(mm_slot_dst + buf_off),
                            out_v4, nullptr, sub >> 4, prod_tid);
                    }
                    cur += sub;
                    buf_off += sub;
                    rem -= sub;
                }
            }
        }
    };

    (void)mm_tma_load_input_chunk;
    (void)mm_tma_store_output_chunk;
    (void)store_local_to_output;
    (void)emit_bcast_input;

    if constexpr (kUseProducerConsumer) {
        constexpr int kFirstOff = (kAgMmUseTma && kAgMmProdOut == 0) ? 0 : 1;
        constexpr int kPeerCnt = kNumLocalRanks - kFirstOff;
        const int peer_rot = (kAgMmGray != 0) ? ((local_rank >> 1) & 1) : 0;

        if constexpr (kAgMmUseTma) {
            constexpr int kProdStoreDepth = (kProdStages >= 4) ? (kProdStages - 2) : ((kProdStages >= 3) ? 2 : 1);
            constexpr int kConsStoreDepth = (kConsStages >= 6) ? 4 : ((kConsStages >= 3) ? 2 : 1);
            const int warp_id = static_cast<int>(threadIdx.x >> 5);
            const int lane_id = static_cast<int>(threadIdx.x & 31u);

            auto run_direct_thread_consumer = [&]() {
                constexpr int kNlrWords = (kNumLocalRanks + 63) / 64;
                uint64_t cached_min_prod = 0;
                for (uint64_t s = 0; s < sm_slots; ++s) {
                    const uint64_t nvl_step = mm_base_slot + s;
                    const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(sub_bytes);
                    const size_t bytes_local = static_cast<size_t>(
                        ag_min<uint64_t>(static_cast<uint64_t>(sub_bytes), sm_byte_end - v_off));
                    const uint32_t m = static_cast<uint32_t>(nvl_step % static_cast<uint64_t>(kMmRing));
                    const uint64_t ep = nvl_step / static_cast<uint64_t>(kMmRing) + 1ull;
                    const uint8_t* local_slot_base = buf.nvl_recv + static_cast<size_t>(m) * kMmSlotBytes;
                    const int t_start = kSingleTensor ? 0 : find_tensor_byte(v_off);

                    if constexpr (kAgMmNoBarrier) {
                        const uint32_t want_step = static_cast<uint32_t>(nvl_step + 1ull);
                        AgBitset<kNlrWords> done_bits;
                        done_bits.clear();
                        int p_done = 0;
                        int batch_idx = 0;
                        while (p_done < kPeerCnt) {
                            const int bslot = batch_idx & 1;
                            if (cons_tid == 0) {
                                int cnt = 0;
                                const auto bt = clock64();
                                while (cnt == 0) {
                                    for (int idx = 0; idx < kPeerCnt; ++idx) {
                                        const int off_r = kFirstOff + ((idx + peer_rot) % kPeerCnt);
                                        const int r = (local_rank + off_r) % kNumLocalRanks;
                                        if (done_bits.test(r)) continue;
                                        const uint32_t val = ag_mm_ld_acquire_sys_u32(local_peer_ready + r);
                                        if (static_cast<uint32_t>(val - want_step) <= 0x7FFFFFFFu) {
                                            done_bits.set(r);
                                            s_mm_ready_list[bslot][cnt++] = r;
                                        }
                                    }
                                    if (cnt == 0 && (clock64() - bt > NUM_TIMEOUT_CYCLES)) {
                                        printf("[rank %d dev %d sm %u] ag_multimem nobar_v8 timeout want=%u done=%d/%d\n",
                                               rank, cuda_device_id, sm_id, want_step, p_done, kPeerCnt);
                                        __trap();
                                    }
                                }
                                s_mm_ready_cnt[bslot] = cnt;
                            }
                            ag_mm_wg_sync<kConsT>(2);
                            const int cnt = s_mm_ready_cnt[bslot];
                            for (int bi = 0; bi < cnt; ++bi) {
                                const int r = s_mm_ready_list[bslot][bi];
                                const uint8_t* peer_src = local_slot_base + static_cast<size_t>(r) * kSubBytes;
                                store_local_to_output(peer_src, r, v_off, bytes_local, t_start);
                            }
                            p_done += cnt;
                            ++batch_idx;
                        }
                        ag_mm_wg_sync<kConsT>(2);
                        if (cons_tid == 0) {
                            ag_mm_red_release_sys_add_u32(mm_ack_sig + m);
                        }
                    } else {
                        if constexpr (kAgMmMinPoll) {
                            const uint64_t need_prod = nvl_step + 1ull;
                            if (cached_min_prod < need_prod) {
                                if (cons_tid == 0) {
                                    s_mm_min_prod = ag_mm_wait_min_u64_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        mm_prod_step, need_prod, "mm_min_prod",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                ag_mm_wg_sync<kConsT>(2);
                                cached_min_prod = s_mm_min_prod;
                            }
                        } else {
                            if (cons_tid == 0) {
                                const uint32_t data_target =
                                    static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                                ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                    local_data_sig + m, data_target, "mm_data",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }
                            ag_mm_wg_sync<kConsT>(2);
                        }

                        for (int idx = 0; idx < kPeerCnt; ++idx) {
                            const int off_r = kFirstOff + ((idx + peer_rot) % kPeerCnt);
                            const int r = (local_rank + off_r) % kNumLocalRanks;
                            const uint8_t* peer_src = local_slot_base + static_cast<size_t>(r) * kSubBytes;
                            store_local_to_output(peer_src, r, v_off, bytes_local, t_start);
                        }

                        ag_mm_wg_sync<kConsT>(2);
                        if (cons_tid == 0) {
                            if constexpr (kAgMmMinPoll) {
                                st_release_sys_global(local_cons_step, nvl_step + 1ull);
                            } else {
                                ag_mm_red_release_sys_add_u32(mm_ack_sig + m);
                            }
                        }
                    }
                }
            };
            (void)run_direct_thread_consumer;

            if constexpr (kAgMmSingleWarpProd) {
                if (warp_id == 0) {
                    if (lane_id == 0) {
                        constexpr uint32_t kKeep =
                            (kProdStages >= 4) ? static_cast<uint32_t>(kProdStages / 2) : 1u;
                        uint32_t load_iter = 0;
                        uint32_t store_iter = 0;
                        uint64_t cached_min_cons = 0;
                        for (uint64_t s = 0; s < sm_slots; ++s) {
                            const uint64_t nvl_step = mm_base_slot + s;
                            const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(sub_bytes);
                            const size_t bytes_local = static_cast<size_t>(
                                ag_min<uint64_t>(static_cast<uint64_t>(sub_bytes), sm_byte_end - v_off));
                            const uint32_t m = static_cast<uint32_t>(nvl_step % static_cast<uint64_t>(kMmRing));
                            const uint64_t ep = nvl_step / static_cast<uint64_t>(kMmRing) + 1ull;
                            const uint32_t num_chunks = static_cast<uint32_t>(
                                ceil_div<size_t>(bytes_local, static_cast<size_t>(kAgMmTmaChunk)));
                            const uint32_t c0 = (kAgMmGray != 0 && num_chunks > 1u)
                                ? (static_cast<uint32_t>(local_rank ^ ((local_rank >> 1) & 1)) % num_chunks)
                                : 0u;

                            auto load_one = [&](uint32_t ci) {
                                const uint32_t c = (ci + c0 < num_chunks) ? (ci + c0) : (ci + c0 - num_chunks);
                                const size_t off = static_cast<size_t>(c) * static_cast<size_t>(kAgMmTmaChunk);
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));
                                const uint32_t stage = load_iter % static_cast<uint32_t>(kProdStages);
                                mm_tma_load_input_stage(s_prod_meta, s_mm_tma_buf, stage, v_off + off, bytes);
                                ++load_iter;
                            };

                            // Pre-load up to kProdStages chunks into SMEM while overlapping any ack wait.
                            const uint32_t pre = ag_min<uint32_t>(num_chunks, static_cast<uint32_t>(kProdStages));
                            uint32_t load_c = 0;
                            for (; load_c < pre; ++load_c) {
                                load_one(load_c);
                            }

                            if constexpr (kAgMmMinPoll) {
                                if (nvl_step >= static_cast<uint64_t>(kMmRing)) {
                                    const uint64_t need_cons = nvl_step + 1ull - static_cast<uint64_t>(kMmRing);
                                    if (cached_min_cons < need_cons) {
                                        cached_min_cons = ag_mm_wait_min_u64_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                            mm_cons_step, need_cons, "mm_min_cons",
                                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    }
                                }
                            } else if (ep > 1ull) {
                                const uint32_t ack_target =
                                    static_cast<uint32_t>((ep - 1ull) * static_cast<uint64_t>(kNumLocalRanks));
                                ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                    local_ack_sig + m, ack_target, "mm_ack",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }

                            uint8_t* mm_slot_dst = mm_nvl_recv
                                + static_cast<size_t>(m) * kMmSlotBytes
                                + static_cast<size_t>(local_rank) * kSubBytes;
                            for (uint32_t store_c = 0; store_c < num_chunks; ++store_c) {
                                const uint32_t c =
                                    (store_c + c0 < num_chunks) ? (store_c + c0) : (store_c + c0 - num_chunks);
                                const uint32_t stage = store_iter % static_cast<uint32_t>(kProdStages);
                                const uint32_t phase = (store_iter / static_cast<uint32_t>(kProdStages)) & 1u;
                                mbarrier_wait_parity(&s_prod_meta.full[stage], phase);
                                const uint8_t* smem_slot =
                                    s_mm_tma_buf + static_cast<size_t>(stage) * static_cast<size_t>(kAgMmTmaChunk);
                                const size_t off = static_cast<size_t>(c) * static_cast<size_t>(kAgMmTmaChunk);
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));

                                ag_mm_tma_store_1d<kAgMmL2Hot != 0>(smem_slot, mm_slot_dst + off, bytes);
                                if constexpr (kAgMmProdOut != 0) {
                                    mm_tma_store_output_chunk(smem_slot, local_rank, v_off + off, bytes);
                                }
                                tma_commit_group();
                                ++store_iter;

                                if (store_c >= kKeep && load_c < num_chunks) {
                                    tma_store_wait<kKeep>();
                                    load_one(load_c++);
                                }
                            }

                            tma_store_wait_complete<0>();
                            if constexpr (kAgMmMinPoll) {
                                tma_store_gmem_fence<2>();
                                st_relaxed_sys_global(local_prod_step, nvl_step + 1ull);
                            } else {
                                tma_store_gmem_fence<1>();
                                if constexpr (kAgMmNoBarrier) {
                                    ag_mm_red_release_sys_add_u32(mm_peer_ready + local_rank);
                                } else {
                                    ag_mm_red_release_sys_add_u32(mm_data_sig + m);
                                }
                            }
                        }
                    }
                } else {
                    run_direct_thread_consumer();
                }
            } else if (warp_id == 0) {
                if (lane_id == 0) {
                    uint32_t load_iter = 0;
                    for (uint64_t s = 0; s < sm_slots; ++s) {
                        const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(sub_bytes);
                        const size_t bytes_local = static_cast<size_t>(
                            ag_min<uint64_t>(static_cast<uint64_t>(sub_bytes), sm_byte_end - v_off));
                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(bytes_local, static_cast<size_t>(kAgMmTmaChunk)));
                        const uint32_t c0 = (kAgMmGray != 0 && num_chunks > 1u)
                            ? (static_cast<uint32_t>(local_rank ^ ((local_rank >> 1) & 1)) % num_chunks)
                            : 0u;
                        for (uint32_t ci = 0; ci < num_chunks; ++ci) {
                            const uint32_t c = (ci + c0 < num_chunks) ? (ci + c0) : (ci + c0 - num_chunks);
                            const size_t off = static_cast<size_t>(c) * static_cast<size_t>(kAgMmTmaChunk);
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));
                            mm_tma_load_input_chunk(s_prod_meta, s_mm_tma_buf, v_off + off, bytes, load_iter++);
                        }
                    }
                }
            } else if (warp_id == 1) {
                if (lane_id == 0) {
                    uint32_t store_iter = 0;
                    uint64_t cached_min_cons = 0;
                    for (uint64_t s = 0; s < sm_slots; ++s) {
                        const uint64_t nvl_step = mm_base_slot + s;
                        const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(sub_bytes);
                        const size_t bytes_local = static_cast<size_t>(
                            ag_min<uint64_t>(static_cast<uint64_t>(sub_bytes), sm_byte_end - v_off));
                        const uint32_t m = static_cast<uint32_t>(nvl_step % static_cast<uint64_t>(kMmRing));
                        const uint64_t ep = nvl_step / static_cast<uint64_t>(kMmRing) + 1ull;

                        if constexpr (kAgMmMinPoll) {
                            if (nvl_step >= static_cast<uint64_t>(kMmRing)) {
                                const uint64_t need_cons = nvl_step + 1ull - static_cast<uint64_t>(kMmRing);
                                if (cached_min_cons < need_cons) {
                                    cached_min_cons = ag_mm_wait_min_u64_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        mm_cons_step, need_cons, "mm_min_cons",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                            }
                        } else if (ep > 1ull) {
                            const uint32_t ack_target =
                                static_cast<uint32_t>((ep - 1ull) * static_cast<uint64_t>(kNumLocalRanks));
                            ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                local_ack_sig + m, ack_target, "mm_ack",
                                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                        }

                        uint8_t* mm_slot_dst = mm_nvl_recv
                            + static_cast<size_t>(m) * kMmSlotBytes
                            + static_cast<size_t>(local_rank) * kSubBytes;
                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(bytes_local, static_cast<size_t>(kAgMmTmaChunk)));
                        const uint32_t c0 = (kAgMmGray != 0 && num_chunks > 1u)
                            ? (static_cast<uint32_t>(local_rank ^ ((local_rank >> 1) & 1)) % num_chunks)
                            : 0u;
                        for (uint32_t ci = 0; ci < num_chunks; ++ci) {
                            const uint32_t c = (ci + c0 < num_chunks) ? (ci + c0) : (ci + c0 - num_chunks);
                            const uint32_t stage = store_iter % static_cast<uint32_t>(kProdStages);
                            const uint32_t phase = (store_iter / static_cast<uint32_t>(kProdStages)) & 1u;
                            mbarrier_wait_parity(&s_prod_meta.full[stage], phase);
                            const uint8_t* smem_slot =
                                s_mm_tma_buf + static_cast<size_t>(stage) * static_cast<size_t>(kAgMmTmaChunk);
                            const size_t off = static_cast<size_t>(c) * static_cast<size_t>(kAgMmTmaChunk);
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));

                            ag_mm_tma_store_1d<kAgMmL2Hot != 0>(smem_slot, mm_slot_dst + off, bytes);
                            if constexpr (kAgMmProdOut != 0) {
                                mm_tma_store_output_chunk(smem_slot, local_rank, v_off + off, bytes);
                            }
                            tma_commit_group();

                            if (ci >= static_cast<uint32_t>(kProdStoreDepth)) {
                                tma_store_wait<kProdStoreDepth>();
                                const uint32_t done_stage =
                                    (store_iter - static_cast<uint32_t>(kProdStoreDepth))
                                    % static_cast<uint32_t>(kProdStages);
                                mbarrier_arrive(&s_prod_meta.empty[done_stage]);
                            }
                            ++store_iter;
                        }

                        tma_store_wait<0>();
                        const uint32_t tail =
                            ag_min<uint32_t>(num_chunks, static_cast<uint32_t>(kProdStoreDepth));
                        for (uint32_t t = 0; t < tail; ++t) {
                            const uint32_t done_stage =
                                (store_iter - tail + t) % static_cast<uint32_t>(kProdStages);
                            mbarrier_arrive(&s_prod_meta.empty[done_stage]);
                        }
                        tma_store_wait_complete<0>();
                        if constexpr (kAgMmMinPoll) {
                            tma_store_gmem_fence<2>();
                            st_relaxed_sys_global(local_prod_step, nvl_step + 1ull);
                        } else {
                            tma_store_gmem_fence<1>();
                            if constexpr (kAgMmNoBarrier) {
                                ag_mm_red_release_sys_add_u32(mm_peer_ready + local_rank);
                            } else {
                                ag_mm_red_release_sys_add_u32(mm_data_sig + m);
                            }
                        }
                    }
                }
            } else if constexpr (kAgMmEffConsMode == 0) {
                run_direct_thread_consumer();
            } else if constexpr (kAgMmEffConsMode == 5) {
                constexpr int kNlrWords = (kNumLocalRanks + 63) / 64;
                constexpr int kConsWarps = 4;
                constexpr int kKeep = (kConsStages >= 2) ? (kConsStages - 1) : 1;
                const int cw = warp_id - 2;
                const int my_peer_cnt = (kPeerCnt > cw)
                    ? ((kPeerCnt - 1 - cw) / kConsWarps + 1)
                    : 0;
                uint8_t* cons_buf = s_mm_tma_buf
                    + (static_cast<size_t>(kProdStages)
                       + static_cast<size_t>(cw) * static_cast<size_t>(kConsStages))
                          * static_cast<size_t>(kAgMmTmaChunk);
                pace_jit::TmaRingMeta<kConsStages>& cmeta = s_cons_meta[cw];

                uint32_t c_load_iter = 0;
                uint32_t c_store_iter = 0;
                uint64_t cached_min_prod = 0;
                for (uint64_t s = 0; s < sm_slots; ++s) {
                    const uint64_t nvl_step = mm_base_slot + s;
                    const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(sub_bytes);
                    const size_t bytes_local = static_cast<size_t>(
                        ag_min<uint64_t>(static_cast<uint64_t>(sub_bytes), sm_byte_end - v_off));
                    const uint32_t m = static_cast<uint32_t>(nvl_step % static_cast<uint64_t>(kMmRing));
                    const uint8_t* local_slot_base =
                        buf.nvl_recv + static_cast<size_t>(m) * kMmSlotBytes;
                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(bytes_local, static_cast<size_t>(kAgMmTmaChunk)));

                    if constexpr (kAgMmNoBarrier) {
                        if (lane_id == 0 && my_peer_cnt > 0) {
                            const uint32_t want_step = static_cast<uint32_t>(nvl_step + 1ull);
                            AgBitset<kNlrWords> done_bits;
                            done_bits.clear();
                            int done_cnt = 0;
                            auto bt = clock64();
                            while (done_cnt < my_peer_cnt) {
                                bool progressed = false;
                                for (int idx = cw; idx < kPeerCnt; idx += kConsWarps) {
                                    const int off_r = kFirstOff + ((idx + peer_rot) % kPeerCnt);
                                    const int r = (local_rank + off_r) % kNumLocalRanks;
                                    if (done_bits.test(r)) continue;
                                    const uint32_t val = ag_mm_ld_acquire_sys_u32(local_peer_ready + r);
                                    if (static_cast<uint32_t>(val - want_step) > 0x7FFFFFFFu) continue;
                                    done_bits.set(r);
                                    ++done_cnt;
                                    progressed = true;
                                    if (c_store_iter > 0u) {
                                        tma_store_wait<0>();
                                    }
                                    const uint8_t* peer_src =
                                        local_slot_base + static_cast<size_t>(r) * kSubBytes;
                                    auto load_peer_chunk = [&](uint32_t c) {
                                        const size_t off =
                                            static_cast<size_t>(c) * static_cast<size_t>(kAgMmTmaChunk);
                                        const int bytes = static_cast<int>(
                                            ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));
                                        const uint32_t stage = c_load_iter % static_cast<uint32_t>(kConsStages);
                                        uint8_t* smem_slot = cons_buf
                                            + static_cast<size_t>(stage) * static_cast<size_t>(kAgMmTmaChunk);
                                        mbarrier_arrive_and_expect_tx(&cmeta.full[stage], bytes);
                                        tma_load_1d(smem_slot, peer_src + off, &cmeta.full[stage],
                                                    bytes, /*evict_first=*/(kAgMmL2Hot == 0));
                                        ++c_load_iter;
                                    };
                                    const uint32_t pre =
                                        ag_min<uint32_t>(num_chunks, static_cast<uint32_t>(kConsStages));
                                    uint32_t load_c = 0;
                                    for (; load_c < pre; ++load_c) {
                                        load_peer_chunk(load_c);
                                    }
                                    for (uint32_t c = 0; c < num_chunks; ++c) {
                                        const uint32_t stage = c_store_iter % static_cast<uint32_t>(kConsStages);
                                        const uint32_t phase =
                                            (c_store_iter / static_cast<uint32_t>(kConsStages)) & 1u;
                                        mbarrier_wait_parity(&cmeta.full[stage], phase);
                                        const uint8_t* smem_slot = cons_buf
                                            + static_cast<size_t>(stage) * static_cast<size_t>(kAgMmTmaChunk);
                                        const size_t off =
                                            static_cast<size_t>(c) * static_cast<size_t>(kAgMmTmaChunk);
                                        const int bytes = static_cast<int>(
                                            ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));
                                        mm_tma_store_output_chunk(smem_slot, r, v_off + off, bytes);
                                        tma_commit_group();
                                        ++c_store_iter;
                                        if (c >= static_cast<uint32_t>(kKeep) && load_c < num_chunks) {
                                            tma_store_wait<kKeep>();
                                            load_peer_chunk(load_c++);
                                        }
                                    }
                                }
                                if (progressed) {
                                    bt = clock64();
                                } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                    printf("[rank %d dev %d sm %u] ag_multimem nobar4w timeout cw=%d want=%u done=%d/%d\n",
                                           rank, cuda_device_id, sm_id, cw, want_step, done_cnt, my_peer_cnt);
                                    __trap();
                                }
                            }
                        }
                        ag_mm_wg_sync<kConsT>(2);
                        if (cw == 0 && lane_id == 0) {
                            ag_mm_red_release_sys_add_u32(mm_ack_sig + m);
                        }
                    } else {
                        if constexpr (kAgMmMinPoll) {
                            const uint64_t need_prod = nvl_step + 1ull;
                            if (cached_min_prod < need_prod) {
                                if (cw == 0 && lane_id == 0) {
                                    s_mm_min_prod = ag_mm_wait_min_u64_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        mm_prod_step, need_prod, "mm_min_prod",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                ag_mm_wg_sync<kConsT>(2);
                                cached_min_prod = s_mm_min_prod;
                            }
                        } else {
                            if (cw == 0 && lane_id == 0) {
                                const uint64_t ep = nvl_step / static_cast<uint64_t>(kMmRing) + 1ull;
                                const uint32_t data_target =
                                    static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                                ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                    local_data_sig + m, data_target, "mm_data",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }
                            ag_mm_wg_sync<kConsT>(2);
                        }

                        if (lane_id == 0 && my_peer_cnt > 0) {
                            if (c_store_iter > 0u) {
                                tma_store_wait<0>();
                            }
                            const uint32_t total_chunks = static_cast<uint32_t>(my_peer_cnt) * num_chunks;
                            uint32_t lp_idx = 0;
                            uint32_t lc = 0;
                            int l_r = (local_rank + kFirstOff + ((cw + peer_rot) % kPeerCnt)) % kNumLocalRanks;
                            const uint8_t* l_src = local_slot_base + static_cast<size_t>(l_r) * kSubBytes;

                            auto load_next = [&]() {
                                const size_t off =
                                    static_cast<size_t>(lc) * static_cast<size_t>(kAgMmTmaChunk);
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));
                                const uint32_t stage = c_load_iter % static_cast<uint32_t>(kConsStages);
                                uint8_t* smem_slot = cons_buf
                                    + static_cast<size_t>(stage) * static_cast<size_t>(kAgMmTmaChunk);
                                mbarrier_arrive_and_expect_tx(&cmeta.full[stage], bytes);
                                tma_load_1d(smem_slot, l_src + off, &cmeta.full[stage],
                                            bytes, /*evict_first=*/(kAgMmL2Hot == 0));
                                ++c_load_iter;
                                if (++lc == num_chunks) {
                                    lc = 0;
                                    ++lp_idx;
                                    if (lp_idx < static_cast<uint32_t>(my_peer_cnt)) {
                                        const int idx = cw + static_cast<int>(lp_idx) * kConsWarps;
                                        const int off_r = kFirstOff + ((idx + peer_rot) % kPeerCnt);
                                        l_r = (local_rank + off_r) % kNumLocalRanks;
                                        l_src = local_slot_base + static_cast<size_t>(l_r) * kSubBytes;
                                    }
                                }
                            };

                            const uint32_t pre =
                                ag_min<uint32_t>(total_chunks, static_cast<uint32_t>(kConsStages));
                            uint32_t load_k = 0;
                            for (; load_k < pre; ++load_k) {
                                load_next();
                            }

                            uint32_t sp_idx = 0;
                            uint32_t sc = 0;
                            int s_r = (local_rank + kFirstOff + ((cw + peer_rot) % kPeerCnt)) % kNumLocalRanks;
                            for (uint32_t k = 0; k < total_chunks; ++k) {
                                const uint32_t stage = c_store_iter % static_cast<uint32_t>(kConsStages);
                                const uint32_t phase =
                                    (c_store_iter / static_cast<uint32_t>(kConsStages)) & 1u;
                                mbarrier_wait_parity(&cmeta.full[stage], phase);
                                const uint8_t* smem_slot = cons_buf
                                    + static_cast<size_t>(stage) * static_cast<size_t>(kAgMmTmaChunk);
                                const size_t off =
                                    static_cast<size_t>(sc) * static_cast<size_t>(kAgMmTmaChunk);
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));
                                mm_tma_store_output_chunk(smem_slot, s_r, v_off + off, bytes);
                                tma_commit_group();
                                ++c_store_iter;

                                if (k >= static_cast<uint32_t>(kKeep) && load_k < total_chunks) {
                                    tma_store_wait<kKeep>();
                                    load_next();
                                    ++load_k;
                                }

                                if (++sc == num_chunks) {
                                    sc = 0;
                                    ++sp_idx;
                                    if (sp_idx < static_cast<uint32_t>(my_peer_cnt)) {
                                        const int idx = cw + static_cast<int>(sp_idx) * kConsWarps;
                                        const int off_r = kFirstOff + ((idx + peer_rot) % kPeerCnt);
                                        s_r = (local_rank + off_r) % kNumLocalRanks;
                                    }
                                }
                            }
                        }

                        ag_mm_wg_sync<kConsT>(2);
                        if (cw == 0 && lane_id == 0) {
                            if constexpr (kAgMmMinPoll) {
                                st_release_sys_global(local_cons_step, nvl_step + 1ull);
                            } else {
                                ag_mm_red_release_sys_add_u32(mm_ack_sig + m);
                            }
                        }
                    }
                }
                if (lane_id == 0 && c_store_iter > 0u) {
                    tma_store_wait_complete<0>();
                    tma_store_gmem_fence<1>();
                }
            } else {
                constexpr int kNlrWords = (kNumLocalRanks + 63) / 64;
                const int c_warp = warp_id - 2;
                const int cwg = (kConsTmaWGs == 1) ? 0 : (c_warp >> 1);
                const bool is_cstore = (c_warp & 1) != 0;
                const int my_peer_cnt = (kPeerCnt > cwg)
                    ? ((kPeerCnt - 1 - cwg) / kConsTmaWGs + 1)
                    : 0;
                uint8_t* cons_buf = s_mm_tma_buf
                    + (static_cast<size_t>(kProdStages)
                       + static_cast<size_t>(cwg) * static_cast<size_t>(kConsStages))
                          * static_cast<size_t>(kAgMmTmaChunk);
                pace_jit::TmaRingMeta<kConsStages>& cmeta = s_cons_meta[cwg];

                if (!is_cstore) {
                    uint32_t c_load_iter = 0;
                    uint64_t cached_min_prod = 0;
                    for (uint64_t s = 0; s < sm_slots; ++s) {
                        const uint64_t nvl_step = mm_base_slot + s;
                        const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(sub_bytes);
                        const size_t bytes_local = static_cast<size_t>(
                            ag_min<uint64_t>(static_cast<uint64_t>(sub_bytes), sm_byte_end - v_off));
                        const uint32_t m = static_cast<uint32_t>(nvl_step % static_cast<uint64_t>(kMmRing));
                        const uint8_t* local_slot_base =
                            buf.nvl_recv + static_cast<size_t>(m) * kMmSlotBytes;
                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(bytes_local, static_cast<size_t>(kAgMmTmaChunk)));

                        if constexpr (kAgMmMinPoll) {
                            const uint64_t need_prod = nvl_step + 1ull;
                            if (cached_min_prod < need_prod) {
                                if constexpr (kConsTmaWGs > 1) {
                                    if (cwg == 0 && lane_id == 0) {
                                        s_mm_min_prod = ag_mm_wait_min_u64_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                            mm_prod_step, need_prod, "mm_min_prod",
                                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    }
                                    ag_mm_wg_sync<kConsTmaWGs * 32>(3);
                                    cached_min_prod = s_mm_min_prod;
                                    ag_mm_wg_sync<kConsTmaWGs * 32>(3);
                                } else if (lane_id == 0) {
                                    cached_min_prod = ag_mm_wait_min_u64_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        mm_prod_step, need_prod, "mm_min_prod",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                            }
                            if (lane_id == 0) {
                                for (int idx = cwg; idx < kPeerCnt; idx += kConsTmaWGs) {
                                    const int off_r = kFirstOff + ((idx + peer_rot) % kPeerCnt);
                                    const int r = (local_rank + off_r) % kNumLocalRanks;
                                    const uint8_t* peer_src =
                                        local_slot_base + static_cast<size_t>(r) * kSubBytes;
                                    for (uint32_t c = 0; c < num_chunks; ++c) {
                                        const size_t off =
                                            static_cast<size_t>(c) * static_cast<size_t>(kAgMmTmaChunk);
                                        const int bytes = static_cast<int>(
                                            ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));
                                        pace_jit::tma_ring_load_chunk<kConsStages>(
                                            cmeta, cons_buf, static_cast<size_t>(kAgMmTmaChunk),
                                            peer_src + off, bytes, c_load_iter++, /*evict_first=*/(kAgMmL2Hot == 0));
                                    }
                                }
                            }
                        } else if (lane_id == 0) {
                            if constexpr (kAgMmNoBarrier) {
                                const uint32_t want_step = static_cast<uint32_t>(nvl_step + 1ull);
                                AgBitset<kNlrWords> done_bits;
                                done_bits.clear();
                                int done_cnt = 0;
                                auto bt = clock64();
                                while (done_cnt < my_peer_cnt) {
                                    bool progressed = false;
                                    for (int idx = cwg; idx < kPeerCnt; idx += kConsTmaWGs) {
                                        const int off_r = kFirstOff + ((idx + peer_rot) % kPeerCnt);
                                        const int r = (local_rank + off_r) % kNumLocalRanks;
                                        if (done_bits.test(r)) continue;
                                        const uint32_t val = ag_mm_ld_acquire_sys_u32(local_peer_ready + r);
                                        if (static_cast<uint32_t>(val - want_step) > 0x7FFFFFFFu) continue;
                                        done_bits.set(r);
                                        ++done_cnt;
                                        progressed = true;
                                        const uint8_t* peer_src =
                                            local_slot_base + static_cast<size_t>(r) * kSubBytes;
                                        for (uint32_t c = 0; c < num_chunks; ++c) {
                                            const uint32_t stage = c_load_iter % static_cast<uint32_t>(kConsStages);
                                            const uint32_t phase =
                                                (c_load_iter / static_cast<uint32_t>(kConsStages)) & 1u;
                                            mbarrier_wait_parity(&cmeta.empty[stage], phase);
                                            if (c == 0u) {
                                                s_cons_peer_ring[cwg][stage] = r;
                                            }
                                            uint8_t* smem_slot = cons_buf
                                                + static_cast<size_t>(stage) * static_cast<size_t>(kAgMmTmaChunk);
                                            const size_t off =
                                                static_cast<size_t>(c) * static_cast<size_t>(kAgMmTmaChunk);
                                            const int bytes = static_cast<int>(
                                                ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));
                                            mbarrier_arrive_and_expect_tx(&cmeta.full[stage], bytes);
                                            tma_load_1d(smem_slot, peer_src + off, &cmeta.full[stage],
                                                        bytes, /*evict_first=*/(kAgMmL2Hot == 0));
                                            ++c_load_iter;
                                        }
                                    }
                                    if (progressed) {
                                        bt = clock64();
                                    } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                        printf("[rank %d dev %d sm %u] ag_multimem nobar peer_ready timeout cwg=%d want=%u done=%d/%d low64=0x%lx\n",
                                               rank, cuda_device_id, sm_id, cwg, want_step,
                                               done_cnt, my_peer_cnt,
                                               static_cast<unsigned long>(done_bits.low64()));
                                        __trap();
                                    }
                                }
                            } else {
                                const uint64_t ep = nvl_step / static_cast<uint64_t>(kMmRing) + 1ull;
                                const uint32_t data_target =
                                    static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                                ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                    local_data_sig + m, data_target, "mm_data",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);

                                for (int idx = cwg; idx < kPeerCnt; idx += kConsTmaWGs) {
                                    const int off_r = kFirstOff + ((idx + peer_rot) % kPeerCnt);
                                    const int r = (local_rank + off_r) % kNumLocalRanks;
                                    const uint8_t* peer_src =
                                        local_slot_base + static_cast<size_t>(r) * kSubBytes;
                                    for (uint32_t c = 0; c < num_chunks; ++c) {
                                        const size_t off =
                                            static_cast<size_t>(c) * static_cast<size_t>(kAgMmTmaChunk);
                                        const int bytes = static_cast<int>(
                                            ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));
                                        pace_jit::tma_ring_load_chunk<kConsStages>(
                                            cmeta, cons_buf, static_cast<size_t>(kAgMmTmaChunk),
                                            peer_src + off, bytes, c_load_iter++, /*evict_first=*/(kAgMmL2Hot == 0));
                                    }
                                }
                            }
                        }
                    }
                } else {
                    uint32_t c_store_iter = 0;
                    for (uint64_t s = 0; s < sm_slots; ++s) {
                        const uint64_t nvl_step = mm_base_slot + s;
                        const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(sub_bytes);
                        const size_t bytes_local = static_cast<size_t>(
                            ag_min<uint64_t>(static_cast<uint64_t>(sub_bytes), sm_byte_end - v_off));
                        const uint32_t m = static_cast<uint32_t>(nvl_step % static_cast<uint64_t>(kMmRing));
                        if (lane_id == 0) {
                            const uint32_t num_chunks = static_cast<uint32_t>(
                                ceil_div<size_t>(bytes_local, static_cast<size_t>(kAgMmTmaChunk)));
                            if constexpr (kAgMmNoBarrier) {
                                for (int p_idx = 0; p_idx < my_peer_cnt; ++p_idx) {
                                    int r = 0;
                                    for (uint32_t c = 0; c < num_chunks; ++c) {
                                        const uint32_t stage = c_store_iter % static_cast<uint32_t>(kConsStages);
                                        const uint32_t phase =
                                            (c_store_iter / static_cast<uint32_t>(kConsStages)) & 1u;
                                        mbarrier_wait_parity(&cmeta.full[stage], phase);
                                        if (c == 0u) {
                                            r = s_cons_peer_ring[cwg][stage];
                                        }
                                        const uint8_t* smem_slot =
                                            cons_buf + static_cast<size_t>(stage) * static_cast<size_t>(kAgMmTmaChunk);
                                        const size_t off =
                                            static_cast<size_t>(c) * static_cast<size_t>(kAgMmTmaChunk);
                                        const int bytes = static_cast<int>(
                                            ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));
                                        mm_tma_store_output_chunk(smem_slot, r, v_off + off, bytes);
                                        tma_commit_group();
                                        if (c_store_iter >= static_cast<uint32_t>(kConsStoreDepth)) {
                                            tma_store_wait<kConsStoreDepth>();
                                            const uint32_t done_stage =
                                                (c_store_iter - static_cast<uint32_t>(kConsStoreDepth))
                                                % static_cast<uint32_t>(kConsStages);
                                            mbarrier_arrive(&cmeta.empty[done_stage]);
                                        }
                                        ++c_store_iter;
                                    }
                                }
                            } else {
                                for (int idx = cwg; idx < kPeerCnt; idx += kConsTmaWGs) {
                                    const int off_r = kFirstOff + ((idx + peer_rot) % kPeerCnt);
                                    const int r = (local_rank + off_r) % kNumLocalRanks;
                                    for (uint32_t c = 0; c < num_chunks; ++c) {
                                        const uint32_t stage = c_store_iter % static_cast<uint32_t>(kConsStages);
                                        const uint32_t phase =
                                            (c_store_iter / static_cast<uint32_t>(kConsStages)) & 1u;
                                        mbarrier_wait_parity(&cmeta.full[stage], phase);
                                        const uint8_t* smem_slot =
                                            cons_buf + static_cast<size_t>(stage) * static_cast<size_t>(kAgMmTmaChunk);
                                        const size_t off =
                                            static_cast<size_t>(c) * static_cast<size_t>(kAgMmTmaChunk);
                                        const int bytes = static_cast<int>(
                                            ag_min<size_t>(static_cast<size_t>(kAgMmTmaChunk), bytes_local - off));
                                        mm_tma_store_output_chunk(smem_slot, r, v_off + off, bytes);
                                        tma_commit_group();
                                        if (c_store_iter >= static_cast<uint32_t>(kConsStoreDepth)) {
                                            tma_store_wait<kConsStoreDepth>();
                                            const uint32_t done_stage =
                                                (c_store_iter - static_cast<uint32_t>(kConsStoreDepth))
                                                % static_cast<uint32_t>(kConsStages);
                                            mbarrier_arrive(&cmeta.empty[done_stage]);
                                        }
                                        ++c_store_iter;
                                    }
                                }
                            }
                        }
                        if constexpr (kConsTmaWGs > 1) {
                            ag_mm_wg_sync<kConsTmaWGs * 32>(2);
                            if (cwg == 0 && lane_id == 0) {
                                if constexpr (kAgMmMinPoll) {
                                    st_release_sys_global(local_cons_step, nvl_step + 1ull);
                                } else {
                                    ag_mm_red_release_sys_add_u32(mm_ack_sig + m);
                                }
                            }
                        } else if (lane_id == 0) {
                            if constexpr (kAgMmMinPoll) {
                                st_release_sys_global(local_cons_step, nvl_step + 1ull);
                            } else {
                                ag_mm_red_release_sys_add_u32(mm_ack_sig + m);
                            }
                        }
                    }
                    if (lane_id == 0 && c_store_iter > 0u) {
                        tma_store_wait_complete<0>();
                        tma_store_gmem_fence<1>();
                        const uint32_t tail =
                            ag_min<uint32_t>(c_store_iter, static_cast<uint32_t>(kConsStoreDepth));
                        for (uint32_t t = 0; t < tail; ++t) {
                            const uint32_t done_stage =
                                (c_store_iter - tail + t) % static_cast<uint32_t>(kConsStages);
                            mbarrier_arrive(&cmeta.empty[done_stage]);
                        }
                    }
                }
            }
        } else {
            // Asymmetric full-duplex single-node NVLS Multimem:
            //   Producer (256 threads): 1-shard multimem.st NVLink broadcast (+ own output)
            //   Consumer (256 threads): (Nlr-1)-shard local HBM drain -> output
            if (is_prod) {
                uint64_t cached_min_cons = 0;
                for (uint64_t s = 0; s < sm_slots; ++s) {
                    const uint64_t nvl_step = mm_base_slot + s;
                    const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(sub_bytes);
                    const size_t bytes_local = static_cast<size_t>(
                        ag_min<uint64_t>(static_cast<uint64_t>(sub_bytes), sm_byte_end - v_off));
                    const uint32_t m = static_cast<uint32_t>(nvl_step % static_cast<uint64_t>(kMmRing));
                    const uint64_t ep = nvl_step / static_cast<uint64_t>(kMmRing) + 1ull;

                    if (prod_tid == 0) {
                        if constexpr (kAgMmMinPoll) {
                            if (nvl_step >= static_cast<uint64_t>(kMmRing)) {
                                const uint64_t need_cons = nvl_step + 1ull - static_cast<uint64_t>(kMmRing);
                                if (cached_min_cons < need_cons) {
                                    cached_min_cons = ag_mm_wait_min_u64_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        mm_cons_step, need_cons, "mm_min_cons",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                            }
                        } else if (ep > 1ull) {
                            const uint32_t ack_target =
                                static_cast<uint32_t>((ep - 1ull) * static_cast<uint64_t>(kNumLocalRanks));
                            ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                local_ack_sig + m, ack_target, "mm_ack",
                                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                        }
                    }
                    ag_mm_wg_sync<kProdT>(1);

                    uint8_t* mm_slot_dst = mm_nvl_recv
                        + static_cast<size_t>(m) * kMmSlotBytes
                        + static_cast<size_t>(local_rank) * kSubBytes;
                    const int t_start = kSingleTensor ? 0 : find_tensor_byte(v_off);
                    emit_bcast_input(mm_slot_dst, nullptr, false, local_rank, v_off, bytes_local, t_start);

                    ag_mm_wg_sync<kProdT>(1);
                    if (prod_tid == 0) {
                        if constexpr (kAgMmMinPoll) {
                            fence_acq_rel_sys();
                            st_relaxed_sys_global(local_prod_step, nvl_step + 1ull);
                        } else {
                            ag_mm_red_release_sys_add_u32(mm_data_sig + m);
                        }
                    }
                }
            } else {
                uint64_t cached_min_prod = 0;
                for (uint64_t s = 0; s < sm_slots; ++s) {
                    const uint64_t nvl_step = mm_base_slot + s;
                    const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(sub_bytes);
                    const size_t bytes_local = static_cast<size_t>(
                        ag_min<uint64_t>(static_cast<uint64_t>(sub_bytes), sm_byte_end - v_off));
                    const uint32_t m = static_cast<uint32_t>(nvl_step % static_cast<uint64_t>(kMmRing));
                    const uint64_t ep = nvl_step / static_cast<uint64_t>(kMmRing) + 1ull;

                    if constexpr (kAgMmMinPoll) {
                        const uint64_t need_prod = nvl_step + 1ull;
                        if (cached_min_prod < need_prod) {
                            if (cons_tid == 0) {
                                s_mm_min_prod = ag_mm_wait_min_u64_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                    mm_prod_step, need_prod, "mm_min_prod",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }
                            ag_mm_wg_sync<kConsT>(2);
                            cached_min_prod = s_mm_min_prod;
                        }
                    } else {
                        if (cons_tid == 0) {
                            const uint32_t data_target =
                                static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                            ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                                local_data_sig + m, data_target, "mm_data",
                                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                        }
                        ag_mm_wg_sync<kConsT>(2);
                    }

                    const uint8_t* local_slot_base = buf.nvl_recv + static_cast<size_t>(m) * kMmSlotBytes;
                    const int t_start = kSingleTensor ? 0 : find_tensor_byte(v_off);
                    for (int idx = 0; idx < kPeerCnt; ++idx) {
                        const int off_r = kFirstOff + ((idx + peer_rot) % kPeerCnt);
                        const int r = (local_rank + off_r) % kNumLocalRanks;
                        const uint8_t* peer_src = local_slot_base + static_cast<size_t>(r) * kSubBytes;
                        store_local_to_output(peer_src, r, v_off, bytes_local, t_start);
                    }

                    ag_mm_wg_sync<kConsT>(2);
                    if (cons_tid == 0) {
                        if constexpr (kAgMmMinPoll) {
                            st_release_sys_global(local_cons_step, nvl_step + 1ull);
                        } else {
                            ag_mm_red_release_sys_add_u32(mm_ack_sig + m);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            if constexpr (kAgMmMinPoll) {
                ag_mm_wait_min_u64_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                    mm_cons_step, mm_base_slot + sm_slots, "mm_min_final_cons",
                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            } else {
                // Wait for all local peers' Consumers to finish reading every trailing slot
                // so a subsequent call (same or different backend) cannot overwrite nvl_recv early.
                const uint64_t check_cnt = ag_min<uint64_t>(sm_slots, static_cast<uint64_t>(kMmRing));
                for (uint64_t j = 0; j < check_cnt; ++j) {
                    const uint64_t chk_step = mm_base_slot + sm_slots - 1ull - j;
                    const uint32_t chk_m = static_cast<uint32_t>(chk_step % static_cast<uint64_t>(kMmRing));
                    const uint64_t chk_ep = chk_step / static_cast<uint64_t>(kMmRing) + 1ull;
                    const uint32_t ack_target =
                        static_cast<uint32_t>(chk_ep * static_cast<uint64_t>(kNumLocalRanks));
                    ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                        local_ack_sig + chk_m, ack_target, "mm_final_ack",
                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                }
            }
            st_na_global(local_base_slot_ptr, mm_base_slot + sm_slots);
        }
        return;
    }

    auto make_mm_gin = [&]() -> ncclGin {
        const int ctx = (dev_comm.ginContextCount > 0u)
            ? static_cast<int>(sm_id % dev_comm.ginContextCount)
            : static_cast<int>(sm_id);
        if constexpr (kAgMmGinOpt == 2) {
            return ncclGin{dev_comm, ctx, NCCL_GIN_RESOURCE_SHARING_THREAD};
        } else if constexpr (kAgMmGinOpt == 1) {
            return ncclGin{dev_comm, ctx, NCCL_GIN_RESOURCE_SHARING_CTA};
        } else {
            return ncclGin{dev_comm, ctx};
        }
    };
    (void)make_mm_gin;

    uint64_t last_nvl_step = 0;
    for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
        mm_base_slot, sm_slots,
        [&](uint64_t s, int n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq, uint64_t nvl_step) {
            last_nvl_step = nvl_step;
            const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(kSubBytes);
            const size_t bytes_local = static_cast<size_t>(
                ag_min<uint64_t>(static_cast<uint64_t>(kSubBytes), sm_byte_end - v_off));
            const size_t n_v4 = bytes_local >> 4;
            const uint32_t m = static_cast<uint32_t>(nvl_step % static_cast<uint64_t>(kNvlRing));
            const uint64_t ep = nvl_step / static_cast<uint64_t>(kNvlRing) + 1ull;

            const int src_node = (node_id - n + kNumNodes) % kNumNodes;
            const int my_src_rank = src_node * kNumLocalRanks + local_rank;
            const bool from_rdma = (!kSingleNode) && (n >= 1);
            const bool do_rdma = (!kSingleNode) && (n < kNumNodes - 1);

            const uint64_t rdma_recv_slot_idx = (!kSingleNode) ? (rdma_recv_seq % static_cast<uint64_t>(kRdmaRing)) : 0ull;
            const uint64_t rdma_push_slot_idx = (!kSingleNode) ? (rdma_push_seq % static_cast<uint64_t>(kRdmaRing)) : 0ull;

            // Phase A: Wait prerequisites (RDMA recv, RDMA ack, NVL slot free)
            if (threadIdx.x == 0) {
                if constexpr (!kSingleNode) {
                    if (from_rdma) {
                        ncclGin gin = make_mm_gin();
                        wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                            gin, r_data_sig, rdma_recv_seq + 1ull, rdma_prev_rank, "mm_rdma_data",
                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                    }
                    if (do_rdma && (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing))) {
                        ncclGin gin = make_mm_gin();
                        wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                            gin, r_ack_sig, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                            rdma_next_rank, "mm_rdma_ack",
                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                    }
                }
                if (ep > 1ull) {
                    const uint32_t ack_target = static_cast<uint32_t>((ep - 1ull) * static_cast<uint64_t>(kNumLocalRanks));
                    ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                        local_ack_sig + m, ack_target, "mm_ack",
                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                }
            }
            __syncthreads();

            uint8_t* mm_slot_dst = mm_nvl_recv
                + static_cast<size_t>(m) * kSlotBytes
                + static_cast<size_t>(local_rank) * kSubBytes;
            uint8_t* rdma_send_p = (!kSingleNode && do_rdma) ? buf.rdma_send_slot(rdma_push_slot_idx) : nullptr;
            const int t_start = kSingleTensor ? 0 : find_tensor_byte(v_off);

            // Phase B: 1-hop hardware multicast broadcast (+ own output shard + optional RDMA send staging)
            if (n == 0) {
                emit_bcast_input(mm_slot_dst, rdma_send_p, do_rdma, my_src_rank, v_off, bytes_local, t_start);
            } else {
                const uint8_t* rdma_recv_p = buf.rdma_recv_slot(rdma_recv_slot_idx);
                if constexpr (kSingleTensor) {
                    uint4* out_v4 = reinterpret_cast<uint4*>(
                        output_u8 + static_cast<uint64_t>(my_src_rank) * tensor_bytes + v_off);
                    if (do_rdma) {
                        ag_mm_bcast_contiguous<true, true, kProdT>(
                            reinterpret_cast<const uint4*>(rdma_recv_p),
                            reinterpret_cast<uint4*>(mm_slot_dst),
                            out_v4, reinterpret_cast<uint4*>(rdma_send_p), n_v4, prod_tid);
                    } else {
                        ag_mm_bcast_contiguous<false, true, kProdT>(
                            reinterpret_cast<const uint4*>(rdma_recv_p),
                            reinterpret_cast<uint4*>(mm_slot_dst),
                            out_v4, nullptr, n_v4, prod_tid);
                    }
                } else {
                    if (do_rdma) {
                        ag_mm_bcast_contiguous<true, false, kProdT>(
                            reinterpret_cast<const uint4*>(rdma_recv_p),
                            reinterpret_cast<uint4*>(mm_slot_dst),
                            nullptr, reinterpret_cast<uint4*>(rdma_send_p), n_v4, prod_tid);
                    } else {
                        ag_mm_bcast_contiguous<false, false, kProdT>(
                            reinterpret_cast<const uint4*>(rdma_recv_p),
                            reinterpret_cast<uint4*>(mm_slot_dst),
                            nullptr, nullptr, n_v4, prod_tid);
                    }
                    store_local_to_output(rdma_recv_p, my_src_rank, v_off, bytes_local, t_start);
                }
            }

            if constexpr (!kSingleNode) {
                if (do_rdma) {
                    __threadfence_system();
                }
            }
            __syncthreads();

            // Phase C: Overlap RDMA ack/put + 1-instruction hardware multicast barrier
            if (threadIdx.x == 0) {
                if constexpr (!kSingleNode) {
                    if (from_rdma || do_rdma) {
                        ncclGin gin = make_mm_gin();
                        ncclTeam world = ncclTeamWorld(dev_comm);
                        if (from_rdma) {
                            gin.signal(world, rdma_prev_rank, ncclGin_SignalInc{r_ack_sig});
                        }
                        if (do_rdma) {
                            const size_t dst_off = buf.rdma_recv_offset(rdma_push_slot_idx);
                            const size_t src_off = buf.rdma_send_offset(rdma_push_slot_idx);
                            gin.put(world, rdma_next_rank, gin_win, dst_off, gin_win, src_off,
                                    bytes_local, ncclGin_SignalInc{r_data_sig});
                        }
                    }
                }
                ag_mm_red_release_sys_add_u32(mm_data_sig + m);
                const uint32_t data_target = static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                    local_data_sig + m, data_target, "mm_data",
                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            }
            __syncthreads();

            // Phase D: Local HBM fanout copy (8 TB/s) for the other Nlr-1 local peers
            const uint8_t* local_slot_base = buf.nvl_recv_slot(m);
            for (int off = 1; off < kNumLocalRanks; ++off) {
                const int r = (local_rank + off) % kNumLocalRanks;
                const int src_rank = src_node * kNumLocalRanks + r;
                const uint8_t* peer_src = local_slot_base + static_cast<size_t>(r) * kSubBytes;
                store_local_to_output(peer_src, src_rank, v_off, bytes_local, t_start);
            }

            // Phase E: Signal slot free to all local peers
            __syncthreads();
            if (threadIdx.x == 0) {
                ag_mm_red_release_sys_add_u32(mm_ack_sig + m);
            }
        });

    // Ensure all local peers have finished draining the final slot before exit
    // so subsequent calls (even if falling back to Ring/ThreadCopy) are race-free.
    if (threadIdx.x == 0) {
        if constexpr (!kSingleNode) {
            ncclGin gin = make_mm_gin();
            const uint64_t final_rdma_acks =
                (mm_base_slot + sm_slots) * static_cast<uint64_t>(kNumNodes - 1);
            wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                gin, r_ack_sig, final_rdma_acks, rdma_next_rank, "mm_rdma_final_ack",
                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
        }
        const uint32_t last_m = static_cast<uint32_t>(last_nvl_step % static_cast<uint64_t>(kNvlRing));
        const uint64_t last_ep = last_nvl_step / static_cast<uint64_t>(kNvlRing) + 1ull;
        const uint32_t last_ack_target = static_cast<uint32_t>(last_ep * static_cast<uint64_t>(kNumLocalRanks));
        ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
            local_ack_sig + last_m, last_ack_target, "mm_final_ack",
            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
        st_na_global(local_base_slot_ptr, mm_base_slot + sm_slots);
    }
#else
    (void)input_ptr; (void)output_ptr; (void)tensor_bytes; (void)args_gpu;
    (void)num_tensors; (void)gin_win; (void)gin_buffer; (void)signal_buffer;
    (void)multimem_ptr; (void)buffer_bytes; (void)rank; (void)dev_comm;
    (void)arrival_sig_base; (void)round_n; (void)cuda_device_id; (void)eff_sub_bytes;
#endif
}
