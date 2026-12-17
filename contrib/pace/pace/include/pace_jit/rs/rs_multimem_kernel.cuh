#pragma once

#include <cstddef>
#include <cstdint>
#include <pace_jit/rs/rs_common.cuh>

// ==========================================================================
// DeepJIT NVLS Hardware Multicast (multimem.ld_reduce) ReduceScatter Kernel
// (Hopper sm_90+ / Blackwell sm_100+/sm_103+ NVSwitch)
//
// Expects `namespace pace_rs_cfg` constexpr specialization constants injected
// by rs.cpp before including this header:
//   kInIsBF16, kWireBF16, kMul, kOutMode, kSingleTensor,
//   kNumLocalRanks, kNumRanks, kNumNodes, kUseWG, kWG,
//   kNvlRing, kRdmaRing, kSlotBytes
//
// Architecture:
//   - Single-node (N=1, Nlr>=2) AND Multi-node (N>1, Nlr>=2, outer rail-aligned
//     GIN RDMA ring + inner 1-hop NVSwitch hardware reduction).
//   - Supports ALL 4 (in_is_bf16, out_is_bf16) combinations:
//       * BF16->BF16 : multimem.ld_reduce.global.add.acc::f32.v4.bf16x2
//       * BF16->FP32 : stage FP32 + multimem.ld_reduce.global.add.v4.f32
//       * FP32->FP32 : multimem.ld_reduce.global.add.v4.f32
//       * FP32->BF16 : multimem.ld_reduce.global.add.v4.f32 + cast to BF16
//   - Reuses RSComm's existing symmetric buffer (kFullSlotBytes = kWgStride * kSlotBytes),
//     divided into kNumLocalRanks equal sub-slots of kSubBytes.
//   - Uses a dedicated signal region at 2 MiB offset inside signal_buffer and
//     dedicated GIN signals at (num_sms * kWG + sm_id) * 2 + {0, 1} so consecutive
//     calls can switch between Multimem and Ring/TMA/ThreadCopy safely.
// ==========================================================================

namespace pace_rs_cfg {
#ifndef PACE_RS_HAS_MM_OPT
constexpr int kMmOpt = 0;
#endif
#ifndef PACE_RS_HAS_GIN_OPT
constexpr int kGinOpt = 0;
#endif
#ifndef PACE_RS_HAS_ALLOC_SMS
constexpr int kAllocSms = 0;
#endif
#ifndef PACE_RS_HAS_MM_SUB_KB
constexpr int kMmSubKb = 0;
#endif
#ifndef PACE_RS_HAS_MM_PER_SHARD
constexpr bool kMmPerShard = false;
#endif
#ifndef PACE_RS_HAS_MM_SHARD_GROUP
constexpr int kMmShardGroup = 1;
#endif
#ifndef PACE_RS_HAS_GIN_SPLIT_CTX
constexpr bool kGinSplitCtx = false;
#endif
#ifndef PACE_RS_HAS_MM_RING
constexpr int kMmRing = 0;
#endif
#ifndef PACE_RS_HAS_MM_L2_HOT
constexpr bool kMmL2Hot = true;
#endif
#ifndef PACE_RS_HAS_MM_TMA_PRODS
constexpr int kMmTmaProds = 1;
#endif
#ifndef PACE_RS_HAS_MM_CONS_THREADS
constexpr int kMmConsThreads = 0;
#endif
#ifndef PACE_RS_HAS_MM_MIN_POLL
constexpr bool kMmMinPoll = false;
#endif
}  // namespace pace_rs_cfg

namespace pace_rs {

constexpr size_t kRsMultimemSigOffset = 2ULL * 1024ULL * 1024ULL;
constexpr size_t kRsMmMinPollSigOffset = kRsMultimemSigOffset + 384ULL * 1024ULL;
constexpr bool kRsMmCompactPc =
    (pace_rs_cfg::kNumNodes == 1) && (pace_rs_cfg::kNvlRing >= 2) && (pace_rs_cfg::kNumLocalRanks <= 4);
constexpr bool kRsMmUsePc =
    (pace_rs_cfg::kMmOpt == 0)
        ? ((pace_rs_cfg::kNumNodes == 1) && (pace_rs_cfg::kNvlRing >= 2))
        : (pace_rs_cfg::kNvlRing >= 2);
constexpr bool kRsMmUseTmaV3 =
    (pace_rs_cfg::kMmOpt == 4) && kRsMmUsePc && (pace_rs_cfg::kStages >= 3) &&
    (pace_rs_cfg::kChunkBytes == 16384 || pace_rs_cfg::kChunkBytes == 32768);
constexpr int kRsMmTmaProds =
    (pace_rs_cfg::kMmTmaProds == 4) ? 4 : ((pace_rs_cfg::kMmTmaProds == 2) ? 2 : 1);
constexpr int kRsMmTmaV3AutoCons =
    (pace_rs_cfg::kNumNodes == 1)
        ? ((kRsMmTmaProds == 4) ? 512 : ((kRsMmTmaProds == 2) ? 448 : 480))
        : 384;
constexpr int kRsMmTmaV3ConsThreads =
    (pace_rs_cfg::kMmConsThreads >= 128 && (pace_rs_cfg::kMmConsThreads % 32) == 0)
        ? pace_rs_cfg::kMmConsThreads
        : kRsMmTmaV3AutoCons;
constexpr bool kRsMmUseTmaStage =
    (pace_rs_cfg::kMmOpt == 2) && (pace_rs_cfg::kNumNodes == 1) &&
    (pace_rs_cfg::kNvlRing >= 2) && pace_rs_cfg::kWireBF16 && (!pace_rs_cfg::kMul);
constexpr int kRsMmTmaStages = 6;
constexpr int kRsMmTmaChunkBytes = 16384;
constexpr int kRsMultimemWgThreads = 256;
constexpr int kRsMultimemProdThreads =
    !kRsMmUsePc ? 256 :
    (pace_rs_cfg::kMmOpt == 0) ? (kRsMmCompactPc ? 128 : 256) :
    (pace_rs_cfg::kMmOpt == 7) ? 384 :
    (pace_rs_cfg::kMmOpt >= 5) ? 256 :
    kRsMmUseTmaV3 ? (kRsMmTmaProds * 32) :
    kRsMmUseTmaStage ? 64 :
    (pace_rs_cfg::kNumNodes == 1)
        ? ((pace_rs_cfg::kNumLocalRanks > 4)
               ? 256
               : ((pace_rs_cfg::kMmOpt == 3) ? 256 : 128))
        : ((pace_rs_cfg::kMmOpt == 2) ? 256 : 128);
constexpr int kRsMultimemConsThreads =
    !kRsMmUsePc ? 256 :
    (pace_rs_cfg::kMmOpt == 0) ? (kRsMmCompactPc ? 128 : 256) :
    (pace_rs_cfg::kMmOpt == 6) ? 512 :
    (pace_rs_cfg::kMmOpt >= 5) ? 384 :
    kRsMmUseTmaV3 ? kRsMmTmaV3ConsThreads :
    kRsMmUseTmaStage ? ((pace_rs_cfg::kNumLocalRanks > 4) ? 384 : 256) :
    (pace_rs_cfg::kNumNodes == 1)
        ? ((pace_rs_cfg::kNumLocalRanks > 4)
               ? ((pace_rs_cfg::kMmOpt == 3) ? 256 : 384)
               : 256)
        : ((pace_rs_cfg::kMmOpt == 3) ? 384 : 256);
constexpr int kRsMultimemLaunchThreads =
    kRsMmUsePc ? (kRsMultimemProdThreads + kRsMultimemConsThreads) : kRsMultimemWgThreads;
constexpr int kRsMultimemThreads = 256;
constexpr int kRsMultimemUnroll = 4;

struct alignas(128) RsMmTmaMeta {
    uint64_t empty[kRsMmTmaStages];
    uint64_t full[kRsMmTmaStages];
};
static_assert(sizeof(RsMmTmaMeta) <= 256, "RsMmTmaMeta must fit within 256B header");

template <int kTmaBars>
struct alignas(128) RsMmTmaV3Meta {
    uint64_t full[kTmaBars > 0 ? kTmaBars : 1];
};
static_assert(sizeof(RsMmTmaV3Meta<16>) <= 256, "RsMmTmaV3Meta must fit within 256B header");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

template <int kThreads>
__device__ __forceinline__ void rs_mm_wg_sync(int bar_id) {
    asm volatile("bar.sync %0, %1;" :: "r"(bar_id), "n"(kThreads) : "memory");
}

__device__ __forceinline__ int4 rs_mm_ld_reduce_bf16x8(const void* mm_ptr) {
    uint32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    asm volatile(
        "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "l"(mm_ptr));
    return make_int4(static_cast<int>(r0), static_cast<int>(r1),
                     static_cast<int>(r2), static_cast<int>(r3));
}

__device__ __forceinline__ float4 rs_mm_ld_reduce_f4(const void* mm_ptr) {
    float4 v{0.0f, 0.0f, 0.0f, 0.0f};
    asm volatile(
        "multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(mm_ptr));
    return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
struct alignas(32) rs_mm_u32x8 {
    uint32_t a, b, c, d, e, f, g, h;
};

__device__ __forceinline__ rs_mm_u32x8 rs_mm_ld_nc_u8(const rs_mm_u32x8* ptr) {
    rs_mm_u32x8 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d),
          "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void rs_mm_st_cs_u8(rs_mm_u32x8* ptr, const rs_mm_u32x8& v) {
    asm volatile(
        "st.global.cs.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "l"(ptr), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d),
           "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
}

__device__ __forceinline__ void rs_mm_st_l2_u8(rs_mm_u32x8* ptr, const rs_mm_u32x8& v) {
    asm volatile(
        ST_NA_FUNC ".v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "l"(ptr), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d),
           "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
}

template <bool kL2Hot>
__device__ __forceinline__ void rs_mm_st_stage_u8(rs_mm_u32x8* ptr, const rs_mm_u32x8& v) {
    if constexpr (kL2Hot) {
        rs_mm_st_l2_u8(ptr, v);
    } else {
        rs_mm_st_cs_u8(ptr, v);
    }
}
#endif

__device__ __forceinline__ void rs_mm_st_cs_i4(int4* ptr, int4 v) {
    asm volatile(
        "st.global.cs.v4.s32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void rs_mm_st_l2_i4(int4* ptr, int4 v) {
    asm volatile(
        ST_NA_FUNC ".v4.s32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

template <bool kL2Hot>
__device__ __forceinline__ void rs_mm_st_stage_i4(int4* ptr, int4 v) {
    if constexpr (kL2Hot) {
        rs_mm_st_l2_i4(ptr, v);
    } else {
        rs_mm_st_cs_i4(ptr, v);
    }
}

__device__ __forceinline__ void rs_mm_st_cs_f4(float4* ptr, float4 v) {
    asm volatile(
        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ void rs_mm_st_l2_f4(float4* ptr, float4 v) {
    asm volatile(
        ST_NA_FUNC ".v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

template <bool kL2Hot>
__device__ __forceinline__ void rs_mm_st_stage_f4(float4* ptr, float4 v) {
    if constexpr (kL2Hot) {
        rs_mm_st_l2_f4(ptr, v);
    } else {
        rs_mm_st_cs_f4(ptr, v);
    }
}

__device__ __forceinline__ void rs_mm_red_release_sys_add_u32(uint32_t* mm_sig_ptr) {
    asm volatile(
        "multimem.red.release.sys.add.u32 [%0], 1;"
        :: "l"(mm_sig_ptr)
        : "memory");
}

__device__ __forceinline__ uint32_t rs_mm_ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t ret = 0;
    asm volatile(
        "ld.acquire.sys.global.u32 %0, [%1];"
        : "=r"(ret)
        : "l"(ptr)
        : "memory");
    return ret;
}

__device__ __forceinline__ uint64_t rs_mm_ld_reduce_min_acq_sys_u64(const uint64_t* mm_ptr) {
    uint64_t ret = 0;
    asm volatile(
        "multimem.ld_reduce.acquire.sys.global.min.u64 %0, [%1];"
        : "=l"(ret)
        : "l"(mm_ptr)
        : "memory");
    return ret;
}

__device__ __forceinline__ void rs_mm_st_relaxed_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile(
        "st.relaxed.sys.global.u64 [%0], %1;"
        :: "l"(ptr), "l"(val)
        : "memory");
}

__device__ __forceinline__ void rs_mm_st_release_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile(
        "st.release.sys.global.u64 [%0], %1;"
        :: "l"(ptr), "l"(val)
        : "memory");
}

template <int kNumLocalRanks, int kNumNodes>
__device__ __forceinline__ uint64_t rs_mm_wait_min_u64_ge(
    const uint64_t* mm_sig_ptr,
    uint64_t target,
    const char* tag,
    ncclDevComm devComm,
    int local_rank,
    int node_id,
    int arrival_sig_base,
    int round_n,
    int rank,
    int sm_id,
    int cuda_device_id) {
    const auto start_t = clock64();
    uint64_t value = 0;
    while ((value = rs_mm_ld_reduce_min_acq_sys_u64(mm_sig_ptr)) < target) {
        if (clock64() - start_t > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %d] rs_multimem %s min.u64 wait timeout: %llu < %llu\n",
                   rank, cuda_device_id, sm_id, tag,
                   static_cast<unsigned long long>(value),
                   static_cast<unsigned long long>(target));
#ifdef PACE_ARRIVAL_DEBUG
            if constexpr (kNumNodes > 1) {
                ::dump_arrival_status(devComm, kNumLocalRanks, kNumNodes,
                                      local_rank, node_id, arrival_sig_base, round_n,
                                      rank, sm_id, cuda_device_id);
            }
#else
            (void)devComm;
            (void)local_rank;
            (void)node_id;
            (void)arrival_sig_base;
            (void)round_n;
#endif
            __trap();
        }
    }
    return value;
}

template <int kNumLocalRanks, int kNumNodes>
__device__ __forceinline__ void rs_mm_wait_sig_ge(
    const uint32_t* sig_ptr,
    uint32_t target,
    const char* tag,
    ncclDevComm devComm,
    int local_rank,
    int node_id,
    int arrival_sig_base,
    int round_n,
    int rank,
    int sm_id,
    int cuda_device_id) {
    const auto start_t = clock64();
    uint32_t value = 0;
    while (static_cast<uint32_t>((value = rs_mm_ld_acquire_sys_u32(sig_ptr)) - target) > 0x7FFFFFFFu) {
        if (clock64() - start_t > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %d] rs_multimem %s wait timeout: %u !>= %u\n",
                   rank, cuda_device_id, sm_id, tag, value, target);
#ifdef PACE_ARRIVAL_DEBUG
            if constexpr (kNumNodes > 1) {
                ::dump_arrival_status(devComm, kNumLocalRanks, kNumNodes,
                                      local_rank, node_id, arrival_sig_base, round_n,
                                      rank, sm_id, cuda_device_id);
            }
#else
            (void)devComm;
            (void)local_rank;
            (void)node_id;
            (void)arrival_sig_base;
            (void)round_n;
#endif
            __trap();
        }
    }
}

template <bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, int kGroupThreads = kRsMultimemWgThreads>
__device__ __forceinline__ void rs_mm_stage_contiguous(
    const uint8_t* src_in,
    uint8_t* dst_wire,
    size_t n_units,
    float extra_mul,
    size_t wg_tid) {
    constexpr bool kL2Hot = (pace_rs_cfg::kMmOpt >= 1) && pace_rs_cfg::kMmL2Hot;
    constexpr int kUnroll = (pace_rs_cfg::kMmOpt >= 5) ? 4 : 8;
    rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kL2Hot, kGroupThreads, kUnroll>(
        src_in, dst_wire, n_units, extra_mul, wg_tid);
}

template <bool kNeedFinalScale, bool kHasRdmaIn, bool kIsFinalOut, int kGroupThreads, int kU, bool kGrayStagger>
__device__ __forceinline__ size_t rs_mm_reduce_bf16_pass(
    const int4* mm_v,
    const int4* r_v,
    int4* dst_v,
    size_t start_u,
    size_t n_units,
    float post_scale,
    size_t warp_id,
    size_t lane_id,
    uint32_t gray_rank) {
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kU);
    constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
    const size_t rem = n_units - start_u;
    const size_t n_iters = rem / kGroupChunk;
    if (n_iters == 0) {
        return start_u;
    }
    const size_t start_it = kGrayStagger ? (static_cast<size_t>(gray_rank) % n_iters) : 0ULL;
    const size_t local_off = warp_id * kWarpChunk + lane_id;
    for (size_t it = 0; it < n_iters; ++it) {
        size_t gi = it + start_it;
        if constexpr (kGrayStagger) {
            if (gi >= n_iters) gi -= n_iters;
        }
        const size_t base = start_u + gi * kGroupChunk + local_off;
        int4 v[kU];
        int4 rv[kU];
        #pragma unroll
        for (int u = 0; u < kU; ++u) {
            const size_t idx = base + static_cast<size_t>(u) * kWarp;
            v[u] = rs_mm_ld_reduce_bf16x8(mm_v + idx);
            if constexpr (kHasRdmaIn) {
                rv[u] = ld_nc_global(r_v + idx);
            }
        }
        #pragma unroll
        for (int u = 0; u < kU; ++u) {
            int4 out_v = v[u];
            if constexpr (kHasRdmaIn) {
                out_v = rs_bf16x8_reduce<false, (kIsFinalOut && kNeedFinalScale)>(
                    out_v, rv[u], 1.0f, post_scale);
            } else if constexpr (kIsFinalOut && kNeedFinalScale) {
                out_v = rs_bf16x8_scale(out_v, post_scale);
            }
            rs_mm_st_stage_i4<(pace_rs_cfg::kMmOpt >= 1 && !kIsFinalOut)>(
                dst_v + base + static_cast<size_t>(u) * kWarp, out_v);
        }
    }
    return start_u + n_iters * kGroupChunk;
}

template <bool kNeedFinalScale, bool kHasRdmaIn, bool kIsFinalOut, int kGroupThreads, int kU, bool kGrayStagger>
__device__ __forceinline__ size_t rs_mm_reduce_f4_pass(
    const float4* mm_v,
    const float4* r_v,
    float4* dst_v,
    size_t start_u,
    size_t n_f4,
    float post_scale,
    size_t warp_id,
    size_t lane_id,
    uint32_t gray_rank) {
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kU);
    constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
    const size_t rem = n_f4 - start_u;
    const size_t n_iters = rem / kGroupChunk;
    if (n_iters == 0) {
        return start_u;
    }
    const size_t start_it = kGrayStagger ? (static_cast<size_t>(gray_rank) % n_iters) : 0ULL;
    const size_t local_off = warp_id * kWarpChunk + lane_id;
    for (size_t it = 0; it < n_iters; ++it) {
        size_t gi = it + start_it;
        if constexpr (kGrayStagger) {
            if (gi >= n_iters) gi -= n_iters;
        }
        const size_t base = start_u + gi * kGroupChunk + local_off;
        float4 v[kU];
        float4 rv[kU];
        #pragma unroll
        for (int u = 0; u < kU; ++u) {
            const size_t idx = base + static_cast<size_t>(u) * kWarp;
            v[u] = rs_mm_ld_reduce_f4(mm_v + idx);
            if constexpr (kHasRdmaIn) {
                rv[u] = ld_nc_global(r_v + idx);
            }
        }
        #pragma unroll
        for (int u = 0; u < kU; ++u) {
            float4 out_v = v[u];
            if constexpr (kHasRdmaIn) {
                f4_add(out_v, rv[u]);
            }
            if constexpr (kIsFinalOut && kNeedFinalScale) {
                out_v = rs_f4_scale(out_v, post_scale);
            }
            rs_mm_st_stage_f4<(pace_rs_cfg::kMmOpt >= 1 && !kIsFinalOut)>(
                dst_v + base + static_cast<size_t>(u) * kWarp, out_v);
        }
    }
    return start_u + n_iters * kGroupChunk;
}

template <bool kWireBF16, bool kOutIsBF16, bool kNeedFinalScale, bool kHasRdmaIn, bool kIsFinalOut, int kGroupThreads = kRsMultimemWgThreads>
__device__ __forceinline__ void rs_mm_reduce_store(
    const uint8_t* mm_src,
    const uint8_t* rdma_recv_src,
    uint8_t* dst_buf,
    size_t n_units,
    size_t wire_bytes,
    float post_scale,
    size_t wg_tid,
    int local_rank = 0) {
    // Warp-contiguous coalesced 128-bit v4 unrolling to hide cross-NVSwitch
    // multimem.ld_reduce latency (16x v4 under compact/optimized P/C,
    // 8x v4 under baseline 512T P/C or baseline multi-node).
    constexpr bool kOpt = (pace_rs_cfg::kMmOpt >= 1);
    [[maybe_unused]] constexpr bool kGray = kOpt && (pace_rs_cfg::kNumLocalRanks >= 4);
    [[maybe_unused]] constexpr int kUnroll = kOpt ? 16 : (kRsMmCompactPc ? 16 : 8);
    [[maybe_unused]] constexpr size_t kWarp = 32;
    const size_t warp_id = wg_tid >> 5;
    const size_t lane_id = wg_tid & 31u;
    [[maybe_unused]] const uint32_t gray_rank =
        static_cast<uint32_t>(local_rank) ^ (static_cast<uint32_t>(local_rank) >> 1);
    if constexpr (kWireBF16) {
        const auto* mm_v = reinterpret_cast<const int4*>(mm_src);
        const auto* r_v = reinterpret_cast<const int4*>(rdma_recv_src);
        auto* dst_v = reinterpret_cast<int4*>(dst_buf);
        size_t pos = 0;
        if constexpr (kOpt && kGroupThreads >= 384) {
            if constexpr (!kHasRdmaIn) {
                pos = rs_mm_reduce_bf16_pass<kNeedFinalScale, kHasRdmaIn, kIsFinalOut, kGroupThreads, 16, kGray>(
                    mm_v, r_v, dst_v, pos, n_units, post_scale, warp_id, lane_id, gray_rank);
            }
            pos = rs_mm_reduce_bf16_pass<kNeedFinalScale, kHasRdmaIn, kIsFinalOut, kGroupThreads, 8, kGray>(
                mm_v, r_v, dst_v, pos, n_units, post_scale, warp_id, lane_id, gray_rank);
            pos = rs_mm_reduce_bf16_pass<kNeedFinalScale, kHasRdmaIn, kIsFinalOut, kGroupThreads, 4, false>(
                mm_v, r_v, dst_v, pos, n_units, post_scale, warp_id, lane_id, gray_rank);
            pos = rs_mm_reduce_bf16_pass<kNeedFinalScale, kHasRdmaIn, kIsFinalOut, kGroupThreads, 2, false>(
                mm_v, r_v, dst_v, pos, n_units, post_scale, warp_id, lane_id, gray_rank);
        } else {
            pos = rs_mm_reduce_bf16_pass<kNeedFinalScale, kHasRdmaIn, kIsFinalOut, kGroupThreads, kUnroll, kGray>(
                mm_v, r_v, dst_v, pos, n_units, post_scale, warp_id, lane_id, gray_rank);
        }
        #pragma unroll 4
        for (size_t idx = pos + wg_tid; idx < n_units; idx += static_cast<size_t>(kGroupThreads)) {
            int4 out_v = rs_mm_ld_reduce_bf16x8(mm_v + idx);
            if constexpr (kHasRdmaIn) {
                const int4 rv = ld_nc_global(r_v + idx);
                out_v = rs_bf16x8_reduce<false, (kIsFinalOut && kNeedFinalScale)>(
                    out_v, rv, 1.0f, post_scale);
            } else if constexpr (kIsFinalOut && kNeedFinalScale) {
                out_v = rs_bf16x8_scale(out_v, post_scale);
            }
            rs_mm_st_stage_i4<(kOpt && !kIsFinalOut)>(dst_v + idx, out_v);
        }
    } else if constexpr (!kOutIsBF16 || !kIsFinalOut) {
        // FP32 wire -> FP32 dst (final FP32 out OR intermediate FP32 rdma_send)
        const size_t n_f4 = wire_bytes >> 4;
        const auto* mm_v = reinterpret_cast<const float4*>(mm_src);
        const auto* r_v = reinterpret_cast<const float4*>(rdma_recv_src);
        auto* dst_v = reinterpret_cast<float4*>(dst_buf);
        size_t pos = 0;
        if constexpr (kOpt && kGroupThreads >= 384) {
            if constexpr (!kHasRdmaIn) {
                pos = rs_mm_reduce_f4_pass<kNeedFinalScale, kHasRdmaIn, kIsFinalOut, kGroupThreads, 16, kGray>(
                    mm_v, r_v, dst_v, pos, n_f4, post_scale, warp_id, lane_id, gray_rank);
            }
            pos = rs_mm_reduce_f4_pass<kNeedFinalScale, kHasRdmaIn, kIsFinalOut, kGroupThreads, 8, kGray>(
                mm_v, r_v, dst_v, pos, n_f4, post_scale, warp_id, lane_id, gray_rank);
            pos = rs_mm_reduce_f4_pass<kNeedFinalScale, kHasRdmaIn, kIsFinalOut, kGroupThreads, 4, false>(
                mm_v, r_v, dst_v, pos, n_f4, post_scale, warp_id, lane_id, gray_rank);
            pos = rs_mm_reduce_f4_pass<kNeedFinalScale, kHasRdmaIn, kIsFinalOut, kGroupThreads, 2, false>(
                mm_v, r_v, dst_v, pos, n_f4, post_scale, warp_id, lane_id, gray_rank);
        } else {
            pos = rs_mm_reduce_f4_pass<kNeedFinalScale, kHasRdmaIn, kIsFinalOut, kGroupThreads, kUnroll, kGray>(
                mm_v, r_v, dst_v, pos, n_f4, post_scale, warp_id, lane_id, gray_rank);
        }
        #pragma unroll 4
        for (size_t idx = pos + wg_tid; idx < n_f4; idx += static_cast<size_t>(kGroupThreads)) {
            float4 out_v = rs_mm_ld_reduce_f4(mm_v + idx);
            if constexpr (kHasRdmaIn) {
                f4_add(out_v, ld_nc_global(r_v + idx));
            }
            if constexpr (kIsFinalOut && kNeedFinalScale) {
                out_v = rs_f4_scale(out_v, post_scale);
            }
            rs_mm_st_stage_f4<(kOpt && !kIsFinalOut)>(dst_v + idx, out_v);
        }
    } else {
        // FP32 wire -> final BF16 out (2 float4 wire -> 1 int4 = 8 BF16 out per unit)
        constexpr int kCastUnroll = 4;
        constexpr size_t kCastWc = kWarp * static_cast<size_t>(kCastUnroll);
        constexpr size_t kCastGc = (static_cast<size_t>(kGroupThreads) / kWarp) * kCastWc;
        const auto* mm_v = reinterpret_cast<const float4*>(mm_src);
        const auto* r_v = reinterpret_cast<const float4*>(rdma_recv_src);
        auto* dst_v = reinterpret_cast<int4*>(dst_buf);
        const size_t main_n = (n_units / kCastGc) * kCastGc;
        for (size_t base = warp_id * kCastWc + lane_id; base < main_n; base += kCastGc) {
            float8 acc[kCastUnroll];
            float8 rv[kCastUnroll];
            #pragma unroll
            for (int u = 0; u < kCastUnroll; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                acc[u].low = rs_mm_ld_reduce_f4(mm_v + idx * 2ULL + 0ULL);
                acc[u].high = rs_mm_ld_reduce_f4(mm_v + idx * 2ULL + 1ULL);
                if constexpr (kHasRdmaIn) {
                    rv[u].low = ld_nc_global(r_v + idx * 2ULL + 0ULL);
                    rv[u].high = ld_nc_global(r_v + idx * 2ULL + 1ULL);
                }
            }
            #pragma unroll
            for (int u = 0; u < kCastUnroll; ++u) {
                if constexpr (kHasRdmaIn) {
                    f4_add(acc[u].low, rv[u].low);
                    f4_add(acc[u].high, rv[u].high);
                }
                if constexpr (kNeedFinalScale) {
                    acc[u] = rs_f8_scale(acc[u], post_scale);
                }
                rs_mm_st_cs_i4(dst_v + base + static_cast<size_t>(u) * kWarp,
                               rs_f8_to_bf16x8(acc[u]));
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + wg_tid; idx < n_units; idx += static_cast<size_t>(kGroupThreads)) {
            float8 acc;
            acc.low = rs_mm_ld_reduce_f4(mm_v + idx * 2ULL + 0ULL);
            acc.high = rs_mm_ld_reduce_f4(mm_v + idx * 2ULL + 1ULL);
            if constexpr (kHasRdmaIn) {
                f4_add(acc.low, ld_nc_global(r_v + idx * 2ULL + 0ULL));
                f4_add(acc.high, ld_nc_global(r_v + idx * 2ULL + 1ULL));
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f8_scale(acc, post_scale);
            }
            rs_mm_st_cs_i4(dst_v + idx, rs_f8_to_bf16x8(acc));
        }
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

}  // namespace pace_rs

extern "C" __global__ void __launch_bounds__(pace_rs::kRsMultimemLaunchThreads, 1)
pace_reduce_scatter_multimem(
    const float extra_mul,
    const float extra_post_mul,
    const void* in_ptr,
    const size_t per_rank_elems,
    const uint64_t* args,
    const size_t nargs,
    void* out_ptr,
    ncclWindow_t gin_win,
    void* gin_win_ptr,
    int* gmem_barrier,
    void* multimem_ptr,
    size_t buffer_bytes,
    int round_n,
    int rank,
    ncclDevComm devComm,
    int arrival_sig_base,
    int cuda_device_id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_rs;
    using namespace pace_rs_cfg;

    static_assert(kNumLocalRanks >= 2 && kNumNodes >= 1 && kNumRanks == kNumLocalRanks * kNumNodes,
                  "RS multimem kernel requires kNumLocalRanks >= 2");
    static_assert(kNvlRing >= 1, "RS multimem kernel requires kNvlRing >= 1");
    static_assert(kNumNodes == 1 || kRdmaRing >= 1, "RS multimem kernel requires kRdmaRing >= 1 for multi-node");

    constexpr bool kNeedAvg = (kOutMode == kOutModeAvg || kOutMode == kOutModeAvgCastBF16);
    constexpr bool kOutIsBF16 = (kOutMode == kOutModeCastBF16 || kOutMode == kOutModeAvgCastBF16);
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    constexpr size_t kInElemBytes = kInIsBF16 ? 2ULL : 4ULL;
    constexpr size_t kWireElemBytes = kWireBF16 ? 2ULL : 4ULL;
    constexpr size_t kOutElemBytes = kOutIsBF16 ? 2ULL : 4ULL;

    constexpr size_t kUnitElems = (kInIsBF16 || kOutIsBF16) ? 8ULL : 4ULL;
    constexpr size_t kInUnitBytes = kUnitElems * kInElemBytes;
    constexpr size_t kWireUnitBytes = kUnitElems * kWireElemBytes;
    constexpr size_t kOutUnitBytes = kUnitElems * kOutElemBytes;

    constexpr size_t kWgStride = kUseWG ? static_cast<size_t>(kWG) : 1ULL;
    constexpr size_t kBaseFullSlotBytes = kWgStride * kSlotBytes;
    constexpr size_t kSmNvlTotalBytes = static_cast<size_t>(kNvlRing) * kBaseFullSlotBytes;
    constexpr size_t kUnfoldedSubBytes = (kBaseFullSlotBytes / static_cast<size_t>(kNumLocalRanks)) & ~size_t(15);
    constexpr bool kNeedFoldForSub =
        (kMmSubKb > 0) && (static_cast<size_t>(kMmSubKb) * 1024ULL > kUnfoldedSubBytes);
    constexpr bool kCanFold = (kNvlRing >= 4) && ((kNvlRing & 1) == 0);
    constexpr bool kAutoRing8Nlr4 =
        (kNumNodes == 1) && (kNumLocalRanks <= 4) && (kMmOpt == 4) &&
        (kSmNvlTotalBytes >= static_cast<size_t>(kNumLocalRanks) * 262144ULL * 8ULL);
    constexpr bool kFoldSlot = kCanFold && (
        ((kMmOpt >= 1) && (kNumNodes == 1) && (kNumLocalRanks > 8) && (kUnfoldedSubBytes < 131072ULL)) ||
        ((kMmOpt == 4) && (kNumNodes == 1) && (kNumLocalRanks > 4) && (kUnfoldedSubBytes < 131072ULL)) ||
        kNeedFoldForSub);
    constexpr bool kUseCustomRing =
        (kMmRing >= 2) && (kMmRing <= 16) &&
        (((kSmNvlTotalBytes / static_cast<size_t>(kMmRing)) & ~size_t(31)) >=
         static_cast<size_t>(kNumLocalRanks) * 256ULL);
    constexpr int kMmNvlRing = kUseCustomRing
        ? kMmRing
        : (kAutoRing8Nlr4 ? 8 : (kFoldSlot ? (kNvlRing / 2) : kNvlRing));
    constexpr size_t kFullSlotBytes =
        (kMmNvlRing == kNvlRing)
            ? kBaseFullSlotBytes
            : ((kMmNvlRing * 2 == kNvlRing)
                   ? (kBaseFullSlotBytes * 2ULL)
                   : ((kSmNvlTotalBytes / static_cast<size_t>(kMmNvlRing)) & ~size_t(31)));
    constexpr size_t kRawSubBytes = (kFullSlotBytes / static_cast<size_t>(kNumLocalRanks)) & ~size_t(15);
    constexpr bool kUseProducerConsumer = kRsMmUsePc;
    // Adaptive P/C sub-chunk cap:
    //   - Baseline (kMmOpt == 0): ~1 MiB / Nlr (256 KiB for Nlr<=4, 128 KiB for Nlr<=8, 64 KiB for Nlr>8).
    //   - Optimized (kMmOpt >= 1): stride adapts cleanly via sub_stride_bytes <= kSubBytes <= kRawSubBytes.
    constexpr size_t kSubCap = (kNumLocalRanks <= 4)
        ? 262144ULL
        : ((kNumLocalRanks <= 8) ? 131072ULL : 65536ULL);
    constexpr size_t kSubBytes = (kMmOpt == 0 && kUseProducerConsumer && kRawSubBytes > kSubCap)
        ? kSubCap
        : kRawSubBytes;
    constexpr size_t kSubUnits = kSubBytes / kWireUnitBytes;
    static_assert(kSubBytes >= 256 && (kSubBytes % 16) == 0 && kSubUnits >= 1,
                  "RS multimem kSubBytes must be >= 256 and hold at least 1 work unit");
    static_assert(static_cast<size_t>(kMmNvlRing) * kFullSlotBytes <= kSmNvlTotalBytes,
                  "RS multimem ring must fit within per-SM NVL buffer footprint");

    constexpr bool kMmPerShardActive =
        pace_rs_cfg::kMmPerShard && kRsMmUseTmaV3 && (kNumNodes == 1) && (kRsMmTmaProds == 1);
    constexpr bool kMmMinPollActive =
        pace_rs_cfg::kMmMinPoll && (kNumNodes == 1) && kUseProducerConsumer &&
        (!kMmPerShardActive) && (!kRsMmUseTmaStage);
    constexpr int kMmShardGroupEff =
        (pace_rs_cfg::kMmShardGroup < 1)
            ? 1
            : ((pace_rs_cfg::kMmShardGroup > kNumLocalRanks) ? kNumLocalRanks : pace_rs_cfg::kMmShardGroup);
    constexpr size_t kSigSlots = kMmPerShardActive
        ? (static_cast<size_t>(kMmNvlRing) * static_cast<size_t>(kNumLocalRanks))
        : static_cast<size_t>(kMmNvlRing);
    constexpr size_t kPerSmSigBytes = kMmMinPollActive
        ? 128ULL
        : align_up<size_t>(kSigSlots * 2ULL * sizeof(uint32_t) + 2ULL * sizeof(uint64_t), 128ULL);
    constexpr size_t kStateFieldOff = kMmMinPollActive
        ? 80ULL
        : align_up<size_t>(kSigSlots * 2ULL * sizeof(uint32_t), 8ULL);
    constexpr bool kIsFoldedRing = (kMmNvlRing * 2 == kNvlRing);
    constexpr bool kIsCustomRing = (kMmNvlRing != kNvlRing) && (!kIsFoldedRing);
    constexpr size_t kSigRegionBase = kMmMinPollActive
        ? kRsMmMinPollSigOffset
        : (kRsMultimemSigOffset +
           (kMmPerShardActive
                ? (kIsFoldedRing ? 786432ULL : 524288ULL)
                : (kIsFoldedRing ? 262144ULL : (kIsCustomRing ? 131072ULL : 0ULL))));

    const int node_id = rank / kNumLocalRanks;
    const int local_rank = rank % kNumLocalRanks;
    const int sm_id = static_cast<int>(blockIdx.x);
    const int num_sms = static_cast<int>(gridDim.x);
    const int alloc_sms = (kAllocSms > 0) ? kAllocSms : num_sms;

    rs_emit_arrival_beacon<kNumLocalRanks, kNumNodes>(
        devComm, rank, local_rank, node_id, arrival_sig_base);

    __shared__ uint64_t s_in_ptrs[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_prefix_units[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_rank_stride_bytes[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_total_units;

    if constexpr (!kSingleTensor) {
        for (int i = static_cast<int>(threadIdx.x); i < static_cast<int>(nargs); i += kRsMultimemLaunchThreads) {
            const uint64_t in_addr = __ldg(args + i * 4 + 0);
            const uint64_t chunks = __ldg(args + i * 4 + 1);
            const uint64_t chunk_elements = __ldg(args + i * 4 + 2);
            const size_t t_per_rank = static_cast<size_t>((chunks / static_cast<uint64_t>(kNumRanks)) * chunk_elements);
            s_in_ptrs[i] = in_addr;
            s_prefix_units[i] = t_per_rank / kUnitElems;
            s_rank_stride_bytes[i] = t_per_rank * kInElemBytes;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            size_t pref = 0;
            for (size_t i = 0; i < nargs; ++i) {
                pref += s_prefix_units[i];
                s_prefix_units[i] = pref;
            }
            s_total_units = pref;
        }
        __syncthreads();
    }

    const size_t total_units = kSingleTensor ? (per_rank_elems / kUnitElems) : s_total_units;
    if (total_units == 0) {
        return;
    }

    size_t sm_u_start = 0, sm_u_end = 0;
    get_work_range<size_t>(total_units, num_sms, sm_id, sm_u_start, sm_u_end);
    const size_t sm_units = sm_u_end - sm_u_start;
    if (sm_units == 0) {
        return;
    }

    size_t eff_sub_units = kSubUnits;
    if constexpr (kMmSubKb > 0) {
        const size_t req_bytes = (static_cast<size_t>(kMmSubKb) * 1024ULL) & ~size_t(15);
        const size_t cap_units = req_bytes / kWireUnitBytes;
        if (cap_units >= 16ULL && cap_units < eff_sub_units) {
            eff_sub_units = cap_units;
        }
    } else if constexpr (kMmOpt >= 1) {
        const size_t sm_wire_bytes = sm_units * kWireUnitBytes;
        const size_t total_in_bytes = total_units * kInUnitBytes * static_cast<size_t>(kNumRanks);
        size_t cap_bytes = kSubBytes;
        if constexpr (kNumNodes == 1) {
            if constexpr (kNumLocalRanks > 8) {
                if constexpr (kMmOpt >= 4) {
                    // NVL16 adaptive sub_kb:
                    //   <=96 MiB: 64K (2 segs P/C overlap at 64M -> 472 GB/s)
                    //   >96 MiB @ 8 MiB/SM (kRawSubBytes>=128K, ring>=4): 128K (ep==1 for all 4 steps, zero ack stalls)
                    //   >96 MiB @ 4 MiB/SM ring>=3: 80K
                    //   >96 MiB @ 32 SM ring==2: 112K; <=24 SM: 128K
                    cap_bytes = (total_in_bytes <= 96ULL * 1024ULL * 1024ULL)
                                    ? 65536ULL
                                    : ((kRawSubBytes >= 131072ULL && kMmNvlRing >= 4)
                                           ? 131072ULL
                                           : ((kMmNvlRing >= 3)
                                                  ? 81920ULL
                                                  : ((num_sms <= 24) ? 131072ULL : 114688ULL)));
                } else {
                    cap_bytes = (sm_wire_bytes <= 262144ULL) ? 65536ULL : 131072ULL;
                }
            } else if constexpr (kNumLocalRanks <= 4) {
                if constexpr (kMmOpt == 4) {
                    // 1x4 NVLink (32 SM * 4 * 256K * 2 = 64 MiB << 126M L2)
                    cap_bytes = (sm_wire_bytes <= 262144ULL)
                                    ? 65536ULL
                                    : ((sm_wire_bytes <= 1048576ULL) ? 131072ULL : 262144ULL);
                } else {
                    cap_bytes = (sm_wire_bytes <= 524288ULL) ? 65536ULL : 131072ULL;
                }
            } else {
                cap_bytes = (sm_wire_bytes <= 262144ULL) ? 65536ULL : 131072ULL;
            }
        } else {
            // Multi-node NVLS (2x4 IB W3-3E lock-in):
            //   <=32 MiB: 64K (169 GB/s @ 16M)
            //   32..128 MiB: 128K (336 GB/s @ 64M)
            cap_bytes = (total_in_bytes <= 32ULL * 1024ULL * 1024ULL) ? 65536ULL : 131072ULL;
        }
        const size_t cap_units = cap_bytes / kWireUnitBytes;
        if (cap_units >= 16ULL && cap_units < eff_sub_units) {
            eff_sub_units = cap_units;
        }
    }
    const size_t sub_stride_bytes = eff_sub_units * kWireUnitBytes;
    const size_t sm_segs = ceil_div<size_t>(sm_units, eff_sub_units);

    const float inv_num_ranks = kNeedAvg ? (1.0f / static_cast<float>(kNumRanks)) : 1.0f;
    const float post_scale = (kNeedAvg ? inv_num_ranks : 1.0f) * (kMul ? extra_post_mul : 1.0f);

    const uint8_t* in_base = reinterpret_cast<const uint8_t*>(in_ptr);
    uint8_t* out_base = reinterpret_cast<uint8_t*>(out_ptr);
    const size_t in_rank_stride_bytes = per_rank_elems * kInElemBytes;

    uint8_t* local_data_base = reinterpret_cast<uint8_t*>(gin_win_ptr);
    uint8_t* mm_data_base = reinterpret_cast<uint8_t*>(multimem_ptr);

    const size_t sm_sig_off = kSigRegionBase + static_cast<size_t>(sm_id) * kPerSmSigBytes;
    uint8_t* local_sig_block = reinterpret_cast<uint8_t*>(gmem_barrier) + sm_sig_off;
    uint8_t* mm_sig_block = mm_data_base + buffer_bytes + sm_sig_off;

    const uint32_t* local_data_sig = reinterpret_cast<const uint32_t*>(local_sig_block);
    const uint32_t* local_ack_sig = local_data_sig + kSigSlots;
    uint32_t* mm_data_sig = reinterpret_cast<uint32_t*>(mm_sig_block);
    uint32_t* mm_ack_sig = mm_data_sig + kSigSlots;
    uint64_t* local_prod_step = reinterpret_cast<uint64_t*>(local_sig_block);
    uint64_t* local_cons_step = reinterpret_cast<uint64_t*>(local_sig_block + 64ULL);
    const uint64_t* mm_prod_step = reinterpret_cast<const uint64_t*>(mm_sig_block);
    const uint64_t* mm_cons_step = reinterpret_cast<const uint64_t*>(mm_sig_block + 64ULL);
    uint64_t* local_state_ptr = reinterpret_cast<uint64_t*>(local_sig_block + kStateFieldOff);

    const uint64_t init_nvl_step = __ldg(local_state_ptr + 0);
    const uint64_t init_rdma_gstart = __ldg(local_state_ptr + 1);

    const size_t sm_nvl_base_off = static_cast<size_t>(sm_id) * kSmNvlTotalBytes;
    const size_t all_nvl_bytes = static_cast<size_t>(alloc_sms) * static_cast<size_t>(kNvlRing) * kBaseFullSlotBytes;
    const size_t sm_rdma_send_base_off =
        all_nvl_bytes + static_cast<size_t>(sm_id) * static_cast<size_t>(kRdmaRing) * kBaseFullSlotBytes;
    const size_t sm_rdma_recv_base_off =
        all_nvl_bytes + static_cast<size_t>(alloc_sms + sm_id) * static_cast<size_t>(kRdmaRing) * kBaseFullSlotBytes;

    const int rdma_next_node = (node_id == kNumNodes - 1) ? 0 : (node_id + 1);
    const int rdma_prev_node = (node_id == 0) ? (kNumNodes - 1) : (node_id - 1);
    const int rdma_next_peer = rdma_next_node * kNumLocalRanks + local_rank;
    const int rdma_prev_peer = rdma_prev_node * kNumLocalRanks + local_rank;
    const uint32_t rdma_data_sig_idx =
        static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) + static_cast<uint32_t>((alloc_sms * kWG + sm_id) * 2);
    const uint32_t rdma_ack_sig_idx =
        static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) + static_cast<uint32_t>((alloc_sms * kWG + sm_id) * 2 + 1);

    auto wait_all_final_acks = [&](uint64_t total_steps) {
        const uint64_t drain_cnt = (total_steps < static_cast<uint64_t>(kMmNvlRing))
                                       ? total_steps
                                       : static_cast<uint64_t>(kMmNvlRing);
        for (uint64_t d = 0; d < drain_cnt; ++d) {
            const uint64_t step = init_nvl_step + total_steps - 1ULL - d;
            const uint32_t m = static_cast<uint32_t>(step % static_cast<uint64_t>(kMmNvlRing));
            const uint64_t ep = step / static_cast<uint64_t>(kMmNvlRing) + 1ULL;
            if constexpr (kMmPerShardActive) {
                const uint32_t ack_target = static_cast<uint32_t>(ep);
                const uint32_t base_idx = m * static_cast<uint32_t>(kNumLocalRanks);
                for (int p = 0; p < kNumLocalRanks; ++p) {
                    rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                        local_ack_sig + base_idx + static_cast<uint32_t>(p), ack_target, "mm_final_sack",
                        devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                }
            } else {
                const uint32_t ack_target = static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                    local_ack_sig + m, ack_target, "mm_final_ack",
                    devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            }
        }
    };

    auto find_rs_tensor = [&](size_t u_off) -> int {
        int lo = 0;
        int hi = static_cast<int>(nargs) - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_prefix_units[mid] <= u_off) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    };

    constexpr int kProdT = kUseProducerConsumer ? kRsMultimemProdThreads : kRsMultimemWgThreads;
    constexpr int kConsT = kUseProducerConsumer ? kRsMultimemConsThreads : kRsMultimemWgThreads;
    const bool is_prod = (!kUseProducerConsumer) || (static_cast<int>(threadIdx.x) < kRsMultimemProdThreads);
    const size_t prod_tid = static_cast<size_t>(threadIdx.x);
    const size_t cons_tid = kUseProducerConsumer
        ? static_cast<size_t>(static_cast<int>(threadIdx.x) - kRsMultimemProdThreads)
        : static_cast<size_t>(threadIdx.x);

    auto stage_shard = [&](int target_rank, size_t seg_u_off, size_t seg_units, uint8_t* dst_sub, int t_hint) {
        if constexpr (kSingleTensor) {
            const uint8_t* src_in = in_base
                + static_cast<size_t>(target_rank) * in_rank_stride_bytes
                + seg_u_off * kInUnitBytes;
            rs_mm_stage_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kProdT>(
                src_in, dst_sub, seg_units, extra_mul, prod_tid);
        } else {
            int t = t_hint;
            const size_t t_lb0 = (t == 0) ? 0ULL : s_prefix_units[t - 1];
            if (seg_u_off + seg_units <= s_prefix_units[t]) {
                const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t])
                    + static_cast<size_t>(target_rank) * s_rank_stride_bytes[t]
                    + (seg_u_off - t_lb0) * kInUnitBytes;
                rs_mm_stage_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kProdT>(
                    src_in, dst_sub, seg_units, extra_mul, prod_tid);
            } else {
                size_t cur = seg_u_off;
                size_t dst_off = 0;
                size_t rem = seg_units;
                while (rem > 0) {
                    while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                        ++t;
                    }
                    const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                    const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                    const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t])
                        + static_cast<size_t>(target_rank) * s_rank_stride_bytes[t]
                        + (cur - t_lb) * kInUnitBytes;
                    rs_mm_stage_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kProdT>(
                        src_in, dst_sub + dst_off, sub_u, extra_mul, prod_tid);
                    cur += sub_u;
                    dst_off += sub_u * kWireUnitBytes;
                    rem -= sub_u;
                }
            }
        }
    };

    if constexpr (kUseProducerConsumer) {
        if constexpr (kRsMmUseTmaV3) {
            extern __shared__ uint8_t smem_mm_dyn[];
            static_assert(!kRsMmUseTmaV3 || kStages >= 3, "TMA V3 requires kStages >= 3 per producer warp");
            constexpr int kSafeStages = kRsMmUseTmaV3 ? kStages : 3;
            constexpr int kTmaTotalBars = kRsMmTmaProds * kSafeStages;
            static_assert(sizeof(RsMmTmaV3Meta<kTmaTotalBars>) <= 256,
                          "RsMmTmaV3Meta must fit within 256B header");
            auto* mbar_v3 = reinterpret_cast<RsMmTmaV3Meta<kTmaTotalBars>*>(smem_mm_dyn);
            uint8_t* tma_smem = smem_mm_dyn + 256;
            constexpr size_t kTmaChunkUnits = static_cast<size_t>(kChunkBytes) / kWireUnitBytes;
            constexpr uint32_t kLoadLead = 2u;
            constexpr uint32_t kStoreLead = static_cast<uint32_t>(kSafeStages - 2);
            constexpr bool kPureTmaCopy = (!kMul) && (kInIsBF16 == kWireBF16);

            if (threadIdx.x == 0) {
                #pragma unroll
                for (int st = 0; st < kTmaTotalBars; ++st) {
                    mbarrier_init(&mbar_v3->full[st], 1);
                }
                fence_barrier_init();
            }
            __syncthreads();

            auto tma_v3_load_shard_chunk = [&](int target_rank, size_t u_off, size_t c_units,
                                               uint8_t* smem_dst, uint64_t* mbar_ptr) {
                if constexpr (kSingleTensor) {
                    const uint8_t* src_in = in_base
                        + static_cast<size_t>(target_rank) * in_rank_stride_bytes
                        + u_off * kInUnitBytes;
                    tma_load_1d(smem_dst, src_in, mbar_ptr, static_cast<int>(c_units * kInUnitBytes),
                                /*evict_first=*/true);
                } else {
                    int t = find_rs_tensor(u_off);
                    size_t cur = u_off;
                    size_t dst_off = 0;
                    size_t rem = c_units;
                    while (rem > 0) {
                        while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                            ++t;
                        }
                        const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                        const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                        const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t])
                            + static_cast<size_t>(target_rank) * s_rank_stride_bytes[t]
                            + (cur - t_lb) * kInUnitBytes;
                        tma_load_1d(smem_dst + dst_off, src_in, mbar_ptr,
                                    static_cast<int>(sub_u * kInUnitBytes), /*evict_first=*/true);
                        cur += sub_u;
                        dst_off += sub_u * kInUnitBytes;
                        rem -= sub_u;
                    }
                }
            };

            if (is_prod) {
                const int pw = static_cast<int>(prod_tid) >> 5;
                const int p_lane = static_cast<int>(prod_tid) & 31;
                uint64_t* my_mbar = &mbar_v3->full[pw * kSafeStages];
                uint8_t* my_smem = tma_smem
                    + static_cast<size_t>(pw) * static_cast<size_t>(kSafeStages) * static_cast<size_t>(kChunkBytes);
                const int my_shards =
                    (pw < kNumLocalRanks) ? ((kNumLocalRanks - 1 - pw) / kRsMmTmaProds + 1) : 0;
                uint32_t g_chunk = 0;
                uint64_t cached_cons_step = init_nvl_step;

                auto tma_v3_stage_seg = [&](uint64_t cur_step, int wnode, size_t seg_u_off, size_t seg_units) {
                    const uint32_t m = static_cast<uint32_t>(cur_step % static_cast<uint64_t>(kMmNvlRing));
                    const uint64_t ep = cur_step / static_cast<uint64_t>(kMmNvlRing) + 1ULL;

                    if constexpr (kMmMinPollActive) {
                        if (cur_step >= static_cast<uint64_t>(kMmNvlRing)) {
                            if (prod_tid == 0) {
                                const uint64_t need_cons = cur_step + 1ULL - static_cast<uint64_t>(kMmNvlRing);
                                if (cached_cons_step < need_cons) {
                                    cached_cons_step = rs_mm_wait_min_u64_ge<kNumLocalRanks, kNumNodes>(
                                        mm_cons_step, need_cons, "mm_cons_min",
                                        devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id,
                                        cuda_device_id);
                                }
                            }
                            if constexpr (kRsMmTmaProds > 1) {
                                rs_mm_wg_sync<kRsMultimemProdThreads>(1);
                            }
                        }
                    } else if constexpr (!kMmPerShardActive) {
                        if (ep > 1ULL) {
                            if (prod_tid == 0) {
                                const uint32_t ack_target =
                                    static_cast<uint32_t>((ep - 1ULL) * static_cast<uint64_t>(kNumLocalRanks));
                                rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                                    local_ack_sig + m, ack_target, "mm_ack",
                                    devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id,
                                    cuda_device_id);
                            }
                            if constexpr (kRsMmTmaProds > 1) {
                                rs_mm_wg_sync<kRsMultimemProdThreads>(1);
                            }
                        }
                    }

                    const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kTmaChunkUnits));
                    const uint32_t my_total = static_cast<uint32_t>(my_shards) * num_chunks;
                    const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
                    uint8_t* local_slot_base = local_data_base + slot_off;

                    auto issue_load = [&](int ls, uint32_t lc, uint32_t lidx) {
                        const int off_r = pw + ls * kRsMmTmaProds;
                        const int r = kMmPerShardActive
                                          ? ((off_r + sm_id) % kNumLocalRanks)
                                          : ((local_rank + off_r) % kNumLocalRanks);
                        const int target_rank = wnode * kNumLocalRanks + r;
                        const size_t c_u_off = static_cast<size_t>(lc) * kTmaChunkUnits;
                        const size_t c_units =
                            (seg_units - c_u_off) < kTmaChunkUnits ? (seg_units - c_u_off) : kTmaChunkUnits;
                        const uint32_t gi = g_chunk + lidx;
                        const uint32_t st = gi % static_cast<uint32_t>(kSafeStages);
                        uint8_t* smem_stage = my_smem + static_cast<size_t>(st) * static_cast<size_t>(kChunkBytes);
                        uint8_t* smem_load_dst =
                            (kInIsBF16 && !kWireBF16) ? (smem_stage + (kChunkBytes / 2)) : smem_stage;
                        const int in_bytes = static_cast<int>(c_units * kInUnitBytes);
                        mbarrier_arrive_and_expect_tx(&my_mbar[st], in_bytes);
                        tma_v3_load_shard_chunk(target_rank, seg_u_off + c_u_off, c_units,
                                                smem_load_dst, &my_mbar[st]);
                    };

                    uint32_t load_idx = 0;
                    int load_s = 0;
                    uint32_t load_c = 0;
                    if (p_lane == 0 && my_total > 0) {
                        const uint32_t init_loads = (my_total < kLoadLead) ? my_total : kLoadLead;
                        for (uint32_t i = 0; i < init_loads; ++i) {
                            issue_load(load_s, load_c, load_idx);
                            ++load_idx;
                            if (++load_c == num_chunks) {
                                load_c = 0;
                                ++load_s;
                            }
                        }
                    }

                    uint32_t store_idx = 0;
                    const uint32_t shard_sig_base = m * static_cast<uint32_t>(kNumLocalRanks);
                    for (int ls = 0; ls < my_shards; ++ls) {
                        const int off_r = pw + ls * kRsMmTmaProds;
                        const int r = kMmPerShardActive
                                          ? ((off_r + sm_id) % kNumLocalRanks)
                                          : ((local_rank + off_r) % kNumLocalRanks);
                        if constexpr (kMmPerShardActive) {
                            if (ep > 1ULL) {
                                if (p_lane == 0) {
                                    const uint32_t ack_target = static_cast<uint32_t>(ep - 1ULL);
                                    rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                                        local_ack_sig + shard_sig_base + static_cast<uint32_t>(r),
                                        ack_target, "mm_sack",
                                        devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id,
                                        cuda_device_id);
                                }
                                if constexpr (!kPureTmaCopy) {
                                    __syncwarp();
                                }
                            }
                        }
                        uint8_t* dst_sub = local_slot_base + static_cast<size_t>(r) * sub_stride_bytes;
                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const size_t c_u_off = static_cast<size_t>(c) * kTmaChunkUnits;
                            const size_t c_units =
                                (seg_units - c_u_off) < kTmaChunkUnits ? (seg_units - c_u_off) : kTmaChunkUnits;
                            const int wire_bytes = static_cast<int>(c_units * kWireUnitBytes);
                            const uint32_t gi = g_chunk + store_idx;
                            const uint32_t st = gi % static_cast<uint32_t>(kSafeStages);
                            const uint32_t ph = (gi / static_cast<uint32_t>(kSafeStages)) & 1u;
                            uint8_t* smem_stage =
                                my_smem + static_cast<size_t>(st) * static_cast<size_t>(kChunkBytes);

                            if constexpr (kPureTmaCopy) {
                                if (p_lane == 0) {
                                    mbarrier_wait_parity(&my_mbar[st], ph);
                                    tma_store_1d<true>(smem_stage, dst_sub + c_u_off * kWireUnitBytes,
                                                       wire_bytes, /*evict_first=*/false);
                                    if (load_idx < my_total) {
                                        tma_store_wait<static_cast<int>(kStoreLead)>();
                                        issue_load(load_s, load_c, load_idx);
                                        ++load_idx;
                                        if (++load_c == num_chunks) {
                                            load_c = 0;
                                            ++load_s;
                                        }
                                    }
                                }
                            } else {
                                if (p_lane == 0) {
                                    mbarrier_wait_parity(&my_mbar[st], ph);
                                }
                                __syncwarp();
                                const int c_elems = static_cast<int>(c_units * kUnitElems);
                                if constexpr (kWireBF16) {
                                    const int n_vec8 = c_elems >> 3;
                                    auto* v = reinterpret_cast<int4*>(smem_stage);
                                    #pragma unroll 4
                                    for (int i = p_lane; i < n_vec8; i += 32) {
                                        v[i] = rs_bf16x8_scale(v[i], extra_mul);
                                    }
                                } else if constexpr (kInIsBF16) {
                                    const int n_f4 = c_elems >> 2;
                                    const auto* in_v4 =
                                        reinterpret_cast<const int4*>(smem_stage + (kChunkBytes / 2));
                                    auto* out_v = reinterpret_cast<float4*>(smem_stage);
                                    constexpr int kHalfF4 = kChunkBytes / 32;
                                    int cur = 0;
                                    int span = kHalfF4;
                                    while (cur < n_f4 && span >= 64) {
                                        const int lim = ((cur + span) < n_f4) ? (cur + span) : n_f4;
                                        const int j0 = cur >> 1;
                                        const int j1 = lim >> 1;
                                        #pragma unroll 4
                                        for (int j = j0 + p_lane; j < j1; j += 32) {
                                            float8 f = rs_bf16x8_to_f8(in_v4[j]);
                                            if constexpr (kMul) {
                                                f = rs_f8_scale(f, extra_mul);
                                            }
                                            out_v[j * 2 + 0] = f.low;
                                            out_v[j * 2 + 1] = f.high;
                                        }
                                        cur = lim;
                                        span >>= 1;
                                        if (cur < n_f4) {
                                            __syncwarp();
                                        }
                                    }
                                    if (cur < n_f4) {
                                        const int j0 = cur >> 1;
                                        const int rem_v4 = (n_f4 - cur) >> 1;
                                        float8 f{};
                                        if (p_lane < rem_v4) {
                                            f = rs_bf16x8_to_f8(in_v4[j0 + p_lane]);
                                            if constexpr (kMul) {
                                                f = rs_f8_scale(f, extra_mul);
                                            }
                                        }
                                        __syncwarp();
                                        if (p_lane < rem_v4) {
                                            out_v[cur + p_lane * 2 + 0] = f.low;
                                            out_v[cur + p_lane * 2 + 1] = f.high;
                                        }
                                    }
                                } else {
                                    const int n_f4 = c_elems >> 2;
                                    auto* v = reinterpret_cast<float4*>(smem_stage);
                                    #pragma unroll 4
                                    for (int i = p_lane; i < n_f4; i += 32) {
                                        v[i] = rs_f4_scale(v[i], extra_mul);
                                    }
                                }
                                tma_store_fence();
                                __syncwarp();
                                if (p_lane == 0) {
                                    tma_store_1d<true>(smem_stage, dst_sub + c_u_off * kWireUnitBytes,
                                                       wire_bytes, /*evict_first=*/false);
                                    if (load_idx < my_total) {
                                        tma_store_wait<static_cast<int>(kStoreLead)>();
                                        issue_load(load_s, load_c, load_idx);
                                        ++load_idx;
                                        if (++load_c == num_chunks) {
                                            load_c = 0;
                                            ++load_s;
                                        }
                                    }
                                }
                            }
                            ++store_idx;
                        }
                        if constexpr (kMmPerShardActive) {
                            if ((((off_r + 1) % kMmShardGroupEff) == 0) || (off_r == kNumLocalRanks - 1)) {
                                if (p_lane == 0) {
                                    rs_tma_drain_and_fence<false>();
                                    const int grp_start = off_r - (off_r % kMmShardGroupEff);
                                    for (int gd = grp_start; gd <= off_r; ++gd) {
                                        const int gp = (gd + sm_id) % kNumLocalRanks;
                                        rs_mm_red_release_sys_add_u32(
                                            mm_data_sig + shard_sig_base + static_cast<uint32_t>(gp));
                                    }
                                }
                            }
                        }
                    }

                    g_chunk += my_total;
                    if constexpr (!kMmPerShardActive) {
                        if constexpr (kRsMmTmaProds == 1) {
                            if (p_lane == 0) {
                                if constexpr (kMmMinPollActive) {
                                    rs_tma_drain_and_fence<true>();
                                    rs_mm_st_relaxed_sys_u64(local_prod_step, cur_step + 1ULL);
                                } else {
                                    rs_tma_drain_and_fence<false>();
                                    rs_mm_red_release_sys_add_u32(mm_data_sig + m);
                                }
                            }
                        } else {
                            if (p_lane == 0 && my_total > 0) {
                                rs_tma_drain_and_fence<false>();
                            }
                            rs_mm_wg_sync<kRsMultimemProdThreads>(1);
                            if (prod_tid == 0) {
                                if constexpr (kMmMinPollActive) {
                                    asm volatile("fence.acq_rel.sys;" ::: "memory");
                                    rs_mm_st_relaxed_sys_u64(local_prod_step, cur_step + 1ULL);
                                } else {
                                    rs_mm_red_release_sys_add_u32(mm_data_sig + m);
                                }
                            }
                        }
                    }
                };

                if constexpr (kNumNodes == 1) {
                    for (size_t s = 0; s < sm_segs; ++s) {
                        const size_t seg_u_off = sm_u_start + s * eff_sub_units;
                        const size_t seg_units =
                            (sm_u_end - seg_u_off) < eff_sub_units ? (sm_u_end - seg_u_off) : eff_sub_units;
                        tma_v3_stage_seg(init_nvl_step + static_cast<uint64_t>(s), 0, seg_u_off, seg_units);
                    }
                } else {
                    uint64_t p_step = init_nvl_step;
                    rs_for_each_sn<kNumNodes, kRdmaRing>(
                        init_rdma_gstart, sm_segs,
                        [&](size_t s_idx, int _n, uint64_t /*rdma_push_seq*/, uint64_t /*rdma_recv_seq*/) {
                            const size_t seg_u_off = sm_u_start + s_idx * eff_sub_units;
                            const size_t seg_units =
                                (sm_u_end - seg_u_off) < eff_sub_units ? (sm_u_end - seg_u_off) : eff_sub_units;
                            const int wnode = (node_id - 1 - _n + 2 * kNumNodes) % kNumNodes;
                            tma_v3_stage_seg(p_step++, wnode, seg_u_off, seg_units);
                        });
                }
            } else {
                if constexpr (kNumNodes == 1) {
                    uint64_t cached_prod_step = init_nvl_step;
                    for (size_t s = 0; s < sm_segs; ++s) {
                        const uint64_t cur_step = init_nvl_step + static_cast<uint64_t>(s);
                        const size_t seg_u_off = sm_u_start + s * eff_sub_units;
                        const size_t seg_units =
                            (sm_u_end - seg_u_off) < eff_sub_units ? (sm_u_end - seg_u_off) : eff_sub_units;
                        const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                        const uint32_t m = static_cast<uint32_t>(cur_step % static_cast<uint64_t>(kMmNvlRing));
                        const uint64_t ep = cur_step / static_cast<uint64_t>(kMmNvlRing) + 1ULL;

                        if (cons_tid == 0) {
                            if constexpr (kMmMinPollActive) {
                                const uint64_t need_prod = cur_step + 1ULL;
                                if (cached_prod_step < need_prod) {
                                    cached_prod_step = rs_mm_wait_min_u64_ge<kNumLocalRanks, kNumNodes>(
                                        mm_prod_step, need_prod, "mm_prod_min",
                                        devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id,
                                        cuda_device_id);
                                }
                            } else {
                                const uint32_t data_target =
                                    static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                                if constexpr (kMmPerShardActive) {
                                    const uint32_t s_idx = m * static_cast<uint32_t>(kNumLocalRanks) +
                                                           static_cast<uint32_t>(local_rank);
                                    rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                                        local_data_sig + s_idx, data_target, "mm_sdata",
                                        devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id,
                                        cuda_device_id);
                                } else {
                                    rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                                        local_data_sig + m, data_target, "mm_data",
                                        devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id,
                                        cuda_device_id);
                                }
                            }
                        }
                        rs_mm_wg_sync<kRsMultimemConsThreads>(2);

                        const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
                        const uint8_t* mm_src =
                            mm_data_base + slot_off + static_cast<size_t>(local_rank) * sub_stride_bytes;
                        uint8_t* dst_buf = out_base + seg_u_off * kOutUnitBytes;
                        rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, false, true, kConsT>(
                            mm_src, nullptr, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);

                        rs_mm_wg_sync<kRsMultimemConsThreads>(2);
                        if (cons_tid == 0) {
                            if constexpr (kMmMinPollActive) {
                                rs_mm_st_release_sys_u64(local_cons_step, cur_step + 1ULL);
                            } else if constexpr (kMmPerShardActive) {
                                const uint32_t s_idx = m * static_cast<uint32_t>(kNumLocalRanks) +
                                                       static_cast<uint32_t>(local_rank);
                                rs_mm_red_release_sys_add_u32(mm_ack_sig + s_idx);
                            } else {
                                rs_mm_red_release_sys_add_u32(mm_ack_sig + m);
                            }
                        }
                    }
                } else {
                    uint64_t c_step = init_nvl_step;
                    ncclGin gin_tx = rs_make_gin_split<kGinOpt, pace_rs_cfg::kGinSplitCtx>(devComm, sm_id, false);
                    ncclGin gin_rx = rs_make_gin_split<kGinOpt, pace_rs_cfg::kGinSplitCtx>(devComm, sm_id, true);
                    ncclTeam world = ncclTeamWorld(devComm);
                    rs_for_each_sn<kNumNodes, kRdmaRing>(
                        init_rdma_gstart, sm_segs,
                        [&](size_t s_idx, int _n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                            const uint64_t cur_step = c_step++;
                            const size_t seg_u_off = sm_u_start + s_idx * eff_sub_units;
                            const size_t seg_units =
                                (sm_u_end - seg_u_off) < eff_sub_units ? (sm_u_end - seg_u_off) : eff_sub_units;
                            const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                            const uint32_t m = static_cast<uint32_t>(cur_step % static_cast<uint64_t>(kMmNvlRing));
                            const uint64_t ep = cur_step / static_cast<uint64_t>(kMmNvlRing) + 1ULL;

                            const bool has_rdma_in = (_n != 0);
                            const bool has_rdma_out = (_n != kNumNodes - 1);
                            const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                            const int rdma_read_slot = static_cast<int>(rdma_recv_sig % static_cast<uint64_t>(kRdmaRing));
                            const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                            const int rdma_write_slot = static_cast<int>(rdma_put_sig % static_cast<uint64_t>(kRdmaRing));

                            if (cons_tid == 0) {
                                const uint32_t data_target =
                                    static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                                rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                                    local_data_sig + m, data_target, "mm_data",
                                    devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                if (has_rdma_out && rdma_push_seq >= static_cast<uint64_t>(kRdmaRing)) {
                                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                        gin_rx, rdma_ack_sig_idx, rdma_push_seq - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                                        rank, rdma_next_peer, cuda_device_id, "mm_rdma_ack", _n,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                if (has_rdma_in) {
                                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                        gin_tx, rdma_data_sig_idx, rdma_recv_sig, rank, rdma_prev_peer,
                                        cuda_device_id, "mm_rdma_data", _n,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                            }
                            rs_mm_wg_sync<kRsMultimemConsThreads>(2);

                            const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
                            const uint8_t* mm_src =
                                mm_data_base + slot_off + static_cast<size_t>(local_rank) * sub_stride_bytes;
                            const uint8_t* rdma_recv_p = has_rdma_in
                                ? (local_data_base + sm_rdma_recv_base_off +
                                   static_cast<size_t>(rdma_read_slot) * kBaseFullSlotBytes)
                                : nullptr;
                            uint8_t* dst_buf = has_rdma_out
                                ? (local_data_base + sm_rdma_send_base_off +
                                   static_cast<size_t>(rdma_write_slot) * kBaseFullSlotBytes)
                                : (out_base + seg_u_off * kOutUnitBytes);

                            if (!has_rdma_in && has_rdma_out) {
                                rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, false, false, kConsT>(
                                    mm_src, nullptr, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);
                            } else if (has_rdma_in && has_rdma_out) {
                                rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, true, false, kConsT>(
                                    mm_src, rdma_recv_p, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);
                            } else {
                                rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, true, true, kConsT>(
                                    mm_src, rdma_recv_p, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);
                            }

                            if (has_rdma_out) {
                                __threadfence_system();
                            }
                            rs_mm_wg_sync<kRsMultimemConsThreads>(2);
                            if (cons_tid == 0) {
                                rs_mm_red_release_sys_add_u32(mm_ack_sig + m);
                                if (has_rdma_in) {
                                    gin_rx.signal(world, rdma_prev_peer, ncclGin_SignalInc{rdma_ack_sig_idx});
                                }
                                if (has_rdma_out) {
                                    const size_t dst_off =
                                        sm_rdma_recv_base_off + static_cast<size_t>(rdma_write_slot) * kBaseFullSlotBytes;
                                    const size_t src_off =
                                        sm_rdma_send_base_off + static_cast<size_t>(rdma_write_slot) * kBaseFullSlotBytes;
                                    gin_tx.put(world, rdma_next_peer, gin_win, dst_off, gin_win, src_off,
                                               seg_wire_bytes, ncclGin_SignalInc{rdma_data_sig_idx});
                                }
                            }
                        });
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                const uint64_t total_steps =
                    static_cast<uint64_t>(sm_segs) * static_cast<uint64_t>(kNumNodes);
                if constexpr (kMmMinPollActive) {
                    const uint64_t final_step = init_nvl_step + total_steps;
                    rs_mm_wait_min_u64_ge<kNumLocalRanks, kNumNodes>(
                        mm_cons_step, final_step, "mm_final_min",
                        devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                } else {
                    wait_all_final_acks(total_steps);
                }
                if constexpr (kNumNodes > 1) {
                    ncclGin gin_rx = rs_make_gin_split<kGinOpt, pace_rs_cfg::kGinSplitCtx>(devComm, sm_id, true);
                    const uint64_t final_rdma_ack =
                        (init_rdma_gstart + static_cast<uint64_t>(sm_segs)) * static_cast<uint64_t>(kNumNodes - 1);
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_rx, rdma_ack_sig_idx, final_rdma_ack, rank, rdma_next_peer, cuda_device_id, "mm_rdma_fin", 0,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                    st_na_global(local_state_ptr + 1, init_rdma_gstart + static_cast<uint64_t>(sm_segs));
                }
                st_na_global(local_state_ptr + 0, init_nvl_step + total_steps);
                #pragma unroll
                for (int st = 0; st < kTmaTotalBars; ++st) {
                    mbarrier_inval(&mbar_v3->full[st]);
                }
            }
            return;
        } else if constexpr (kRsMmUseTmaStage) {
            extern __shared__ uint8_t smem_mm_dyn[];
            auto* mbar_mm = reinterpret_cast<RsMmTmaMeta*>(smem_mm_dyn);
            uint8_t* tma_smem = smem_mm_dyn + 256;
            constexpr size_t kTmaChunkUnits = static_cast<size_t>(kRsMmTmaChunkBytes) / kWireUnitBytes;
            constexpr uint32_t kTmaStoreWait = 2u;

            if (threadIdx.x == 0) {
                #pragma unroll
                for (int st = 0; st < kRsMmTmaStages; ++st) {
                    mbarrier_init(&mbar_mm->empty[st], 1);
                    mbarrier_init(&mbar_mm->full[st], 1);
                }
                fence_barrier_init();
                #pragma unroll
                for (int st = 0; st < kRsMmTmaStages; ++st) {
                    mbarrier_arrive(&mbar_mm->empty[st]);
                }
            }
            __syncthreads();

            auto tma_load_shard_chunk = [&](int target_rank, size_t u_off, size_t c_units, uint8_t* smem_dst, uint64_t* mbar_ptr) {
                if constexpr (kSingleTensor) {
                    const uint8_t* g_in = in_base
                        + static_cast<size_t>(target_rank) * in_rank_stride_bytes
                        + u_off * kInUnitBytes;
                    tma_load_1d(smem_dst, g_in, mbar_ptr, static_cast<int>(c_units * kInUnitBytes), true);
                } else {
                    int t = find_rs_tensor(u_off);
                    size_t cur = u_off;
                    size_t smem_off = 0;
                    size_t rem = c_units;
                    while (rem > 0) {
                        while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                            ++t;
                        }
                        const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                        const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                        const int sub_bytes = static_cast<int>(sub_u * kInUnitBytes);
                        const uint8_t* g_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t])
                            + static_cast<size_t>(target_rank) * s_rank_stride_bytes[t]
                            + (cur - t_lb) * kInUnitBytes;
                        tma_load_1d(smem_dst + smem_off, g_in, mbar_ptr, sub_bytes, true);
                        cur += sub_u;
                        smem_off += static_cast<size_t>(sub_bytes);
                        rem -= sub_u;
                    }
                }
            };

            if (is_prod) {
                const int p_warp = static_cast<int>(prod_tid) >> 5;
                const int p_lane = static_cast<int>(prod_tid) & 31;
                if (p_warp == 0) {
                    if (p_lane == 0) {
                        uint32_t l_iter = 0;
                        for (size_t s = 0; s < sm_segs; ++s) {
                            const size_t seg_u_off = sm_u_start + s * eff_sub_units;
                            const size_t seg_units = (sm_u_end - seg_u_off) < eff_sub_units ? (sm_u_end - seg_u_off) : eff_sub_units;
                            const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kTmaChunkUnits));
                            for (int off = 0; off < kNumLocalRanks; ++off) {
                                const int r = (local_rank + off) % kNumLocalRanks;
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const uint32_t st = l_iter % static_cast<uint32_t>(kRsMmTmaStages);
                                    const uint32_t ph = (l_iter / static_cast<uint32_t>(kRsMmTmaStages)) & 1u;
                                    const size_t c_u_off = static_cast<size_t>(c) * kTmaChunkUnits;
                                    const size_t c_units = (seg_units - c_u_off) < kTmaChunkUnits ? (seg_units - c_u_off) : kTmaChunkUnits;
                                    const int c_bytes = static_cast<int>(c_units * kInUnitBytes);
                                    mbarrier_wait_parity(&mbar_mm->empty[st], ph);
                                    mbarrier_arrive_and_expect_tx(&mbar_mm->full[st], c_bytes);
                                    tma_load_shard_chunk(
                                        r, seg_u_off + c_u_off, c_units,
                                        tma_smem + static_cast<size_t>(st) * static_cast<size_t>(kRsMmTmaChunkBytes),
                                        &mbar_mm->full[st]);
                                    ++l_iter;
                                }
                            }
                        }
                    }
                } else {
                    if (p_lane == 0) {
                        uint32_t st_iter = 0;
                        for (size_t s = 0; s < sm_segs; ++s) {
                            const uint64_t cur_step = init_nvl_step + static_cast<uint64_t>(s);
                            const size_t seg_u_off = sm_u_start + s * eff_sub_units;
                            const size_t seg_units = (sm_u_end - seg_u_off) < eff_sub_units ? (sm_u_end - seg_u_off) : eff_sub_units;
                            const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kTmaChunkUnits));
                            const uint32_t m = static_cast<uint32_t>(cur_step % static_cast<uint64_t>(kMmNvlRing));
                            const uint64_t ep = cur_step / static_cast<uint64_t>(kMmNvlRing) + 1ULL;

                            if (ep > 1ULL) {
                                const uint32_t ack_target = static_cast<uint32_t>((ep - 1ULL) * static_cast<uint64_t>(kNumLocalRanks));
                                rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                                    local_ack_sig + m, ack_target, "mm_ack",
                                    devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }

                            const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
                            uint8_t* local_slot_base = local_data_base + slot_off;
                            const uint32_t base_iter = st_iter;
                            uint32_t b_local = 0;
                            for (int off = 0; off < kNumLocalRanks; ++off) {
                                const int r = (local_rank + off) % kNumLocalRanks;
                                uint8_t* dst_sub = local_slot_base + static_cast<size_t>(r) * sub_stride_bytes;
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const uint32_t iter = base_iter + b_local;
                                    const uint32_t st = iter % static_cast<uint32_t>(kRsMmTmaStages);
                                    const uint32_t ph = (iter / static_cast<uint32_t>(kRsMmTmaStages)) & 1u;
                                    const size_t c_u_off = static_cast<size_t>(c) * kTmaChunkUnits;
                                    const size_t c_units = (seg_units - c_u_off) < kTmaChunkUnits ? (seg_units - c_u_off) : kTmaChunkUnits;
                                    const int c_bytes = static_cast<int>(c_units * kWireUnitBytes);
                                    mbarrier_wait_parity(&mbar_mm->full[st], ph);
                                    tma_store_1d<true>(
                                        tma_smem + static_cast<size_t>(st) * static_cast<size_t>(kRsMmTmaChunkBytes),
                                        dst_sub + c_u_off * kWireUnitBytes,
                                        c_bytes,
                                        /*evict_first=*/false);
                                    tma_store_wait<static_cast<int>(kTmaStoreWait)>();
                                    if (b_local >= kTmaStoreWait) {
                                        const uint32_t done_st = (iter - kTmaStoreWait) % static_cast<uint32_t>(kRsMmTmaStages);
                                        mbarrier_arrive(&mbar_mm->empty[done_st]);
                                    }
                                    ++b_local;
                                }
                            }
                            tma_store_wait<0>();
                            const uint32_t tail = (b_local < kTmaStoreWait) ? b_local : kTmaStoreWait;
                            for (uint32_t t = 0; t < tail; ++t) {
                                const uint32_t done_st = (base_iter + b_local - tail + t) % static_cast<uint32_t>(kRsMmTmaStages);
                                mbarrier_arrive(&mbar_mm->empty[done_st]);
                            }
                            st_iter += b_local;
                            rs_tma_drain_and_fence<false>();
                            rs_mm_red_release_sys_add_u32(mm_data_sig + m);
                        }
                    }
                }
            } else {
                for (size_t s = 0; s < sm_segs; ++s) {
                    const uint64_t cur_step = init_nvl_step + static_cast<uint64_t>(s);
                    const size_t seg_u_off = sm_u_start + s * eff_sub_units;
                    const size_t seg_units = (sm_u_end - seg_u_off) < eff_sub_units ? (sm_u_end - seg_u_off) : eff_sub_units;
                    const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                    const uint32_t m = static_cast<uint32_t>(cur_step % static_cast<uint64_t>(kMmNvlRing));
                    const uint64_t ep = cur_step / static_cast<uint64_t>(kMmNvlRing) + 1ULL;

                    if (cons_tid == 0) {
                        const uint32_t data_target = static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                        rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                            local_data_sig + m, data_target, "mm_data",
                            devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                    }
                    rs_mm_wg_sync<kRsMultimemConsThreads>(2);

                    const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
                    const uint8_t* mm_src = mm_data_base + slot_off + static_cast<size_t>(local_rank) * sub_stride_bytes;
                    uint8_t* dst_buf = out_base + seg_u_off * kOutUnitBytes;
                    rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, false, true, kConsT>(
                        mm_src, nullptr, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);

                    rs_mm_wg_sync<kRsMultimemConsThreads>(2);
                    if (cons_tid == 0) {
                        rs_mm_red_release_sys_add_u32(mm_ack_sig + m);
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                wait_all_final_acks(static_cast<uint64_t>(sm_segs));
                st_na_global(local_state_ptr + 0, init_nvl_step + static_cast<uint64_t>(sm_segs));
                #pragma unroll
                for (int st = 0; st < kRsMmTmaStages; ++st) {
                    mbarrier_inval(&mbar_mm->empty[st]);
                    mbarrier_inval(&mbar_mm->full[st]);
                }
            }
            return;
        } else if constexpr (kNumNodes == 1) {
            // Asymmetric full-duplex single-node NVLS Multimem ReduceScatter:
            //   Producer: stages all Nlr shards into local L2/HBM
            //   Consumer: runs unrolled NVSwitch multimem.ld_reduce -> out
            if (is_prod) {
                uint64_t cached_cons_step = init_nvl_step;
                for (size_t s = 0; s < sm_segs; ++s) {
                    const uint64_t cur_step = init_nvl_step + static_cast<uint64_t>(s);
                    const size_t seg_u_off = sm_u_start + s * eff_sub_units;
                    const size_t seg_units = (sm_u_end - seg_u_off) < eff_sub_units ? (sm_u_end - seg_u_off) : eff_sub_units;
                    const uint32_t m = static_cast<uint32_t>(cur_step % static_cast<uint64_t>(kMmNvlRing));
                    const uint64_t ep = cur_step / static_cast<uint64_t>(kMmNvlRing) + 1ULL;

                    if constexpr (kMmMinPollActive) {
                        if (cur_step >= static_cast<uint64_t>(kMmNvlRing)) {
                            if (prod_tid == 0) {
                                const uint64_t need_cons = cur_step + 1ULL - static_cast<uint64_t>(kMmNvlRing);
                                if (cached_cons_step < need_cons) {
                                    cached_cons_step = rs_mm_wait_min_u64_ge<kNumLocalRanks, kNumNodes>(
                                        mm_cons_step, need_cons, "mm_cons_min",
                                        devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id,
                                        cuda_device_id);
                                }
                            }
                            rs_mm_wg_sync<kRsMultimemProdThreads>(1);
                        }
                    } else {
                        if (prod_tid == 0 && ep > 1ULL) {
                            const uint32_t ack_target =
                                static_cast<uint32_t>((ep - 1ULL) * static_cast<uint64_t>(kNumLocalRanks));
                            rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                                local_ack_sig + m, ack_target, "mm_ack",
                                devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                        }
                        rs_mm_wg_sync<kRsMultimemProdThreads>(1);
                    }

                    const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
                    uint8_t* local_slot_base = local_data_base + slot_off;
                    const int t_start = kSingleTensor ? 0 : find_rs_tensor(seg_u_off);
                    for (int off = 0; off < kNumLocalRanks; ++off) {
                        const int r = (local_rank + off) % kNumLocalRanks;
                        uint8_t* dst_sub = local_slot_base + static_cast<size_t>(r) * sub_stride_bytes;
                        stage_shard(r, seg_u_off, seg_units, dst_sub, t_start);
                    }

                    rs_mm_wg_sync<kRsMultimemProdThreads>(1);
                    if (prod_tid == 0) {
                        if constexpr (kMmMinPollActive) {
                            asm volatile("fence.acq_rel.sys;" ::: "memory");
                            rs_mm_st_relaxed_sys_u64(local_prod_step, cur_step + 1ULL);
                        } else {
                            rs_mm_red_release_sys_add_u32(mm_data_sig + m);
                        }
                    }
                }
            } else {
                uint64_t cached_prod_step = init_nvl_step;
                for (size_t s = 0; s < sm_segs; ++s) {
                    const uint64_t cur_step = init_nvl_step + static_cast<uint64_t>(s);
                    const size_t seg_u_off = sm_u_start + s * eff_sub_units;
                    const size_t seg_units = (sm_u_end - seg_u_off) < eff_sub_units ? (sm_u_end - seg_u_off) : eff_sub_units;
                    const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                    const uint32_t m = static_cast<uint32_t>(cur_step % static_cast<uint64_t>(kMmNvlRing));
                    const uint64_t ep = cur_step / static_cast<uint64_t>(kMmNvlRing) + 1ULL;

                    if (cons_tid == 0) {
                        if constexpr (kMmMinPollActive) {
                            const uint64_t need_prod = cur_step + 1ULL;
                            if (cached_prod_step < need_prod) {
                                cached_prod_step = rs_mm_wait_min_u64_ge<kNumLocalRanks, kNumNodes>(
                                    mm_prod_step, need_prod, "mm_prod_min",
                                    devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id,
                                    cuda_device_id);
                            }
                        } else {
                            const uint32_t data_target =
                                static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                            rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                                local_data_sig + m, data_target, "mm_data",
                                devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                        }
                    }
                    rs_mm_wg_sync<kRsMultimemConsThreads>(2);

                    const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
                    const uint8_t* mm_src = mm_data_base + slot_off + static_cast<size_t>(local_rank) * sub_stride_bytes;
                    uint8_t* dst_buf = out_base + seg_u_off * kOutUnitBytes;
                    rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, false, true, kConsT>(
                        mm_src, nullptr, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);

                    rs_mm_wg_sync<kRsMultimemConsThreads>(2);
                    if (cons_tid == 0) {
                        if constexpr (kMmMinPollActive) {
                            rs_mm_st_release_sys_u64(local_cons_step, cur_step + 1ULL);
                        } else {
                            rs_mm_red_release_sys_add_u32(mm_ack_sig + m);
                        }
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                const uint64_t final_step = init_nvl_step + static_cast<uint64_t>(sm_segs);
                if constexpr (kMmMinPollActive) {
                    rs_mm_wait_min_u64_ge<kNumLocalRanks, kNumNodes>(
                        mm_cons_step, final_step, "mm_final_min",
                        devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                } else {
                    wait_all_final_acks(static_cast<uint64_t>(sm_segs));
                }
                st_na_global(local_state_ptr + 0, final_step);
            }
            return;
        } else {
            // Multi-node full-duplex Producer/Consumer NVLS + GIN RDMA Ring:
            //   Producer stages upcoming NVL slots into local L2/HBM without blocking on RDMA
            //   Consumer runs unrolled NVSwitch multimem.ld_reduce + RDMA fold/put/ack
            if (is_prod) {
                uint64_t p_step = init_nvl_step;
                rs_for_each_sn<kNumNodes, kRdmaRing>(
                    init_rdma_gstart, sm_segs,
                    [&](size_t s_idx, int _n, uint64_t /*rdma_push_seq*/, uint64_t /*rdma_recv_seq*/) {
                        const uint64_t cur_step = p_step++;
                        const size_t seg_u_off = sm_u_start + s_idx * eff_sub_units;
                        const size_t seg_units = (sm_u_end - seg_u_off) < eff_sub_units ? (sm_u_end - seg_u_off) : eff_sub_units;
                        const uint32_t m = static_cast<uint32_t>(cur_step % static_cast<uint64_t>(kMmNvlRing));
                        const uint64_t ep = cur_step / static_cast<uint64_t>(kMmNvlRing) + 1ULL;
                        const int wnode = (node_id - 1 - _n + 2 * kNumNodes) % kNumNodes;

                        if (prod_tid == 0 && ep > 1ULL) {
                            const uint32_t ack_target = static_cast<uint32_t>((ep - 1ULL) * static_cast<uint64_t>(kNumLocalRanks));
                            rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                                local_ack_sig + m, ack_target, "mm_ack",
                                devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                        }
                        rs_mm_wg_sync<kRsMultimemProdThreads>(1);

                        const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
                        uint8_t* local_slot_base = local_data_base + slot_off;
                        const int t_start = kSingleTensor ? 0 : find_rs_tensor(seg_u_off);
                        for (int off = 0; off < kNumLocalRanks; ++off) {
                            const int r = (local_rank + off) % kNumLocalRanks;
                            const int target_rank = wnode * kNumLocalRanks + r;
                            uint8_t* dst_sub = local_slot_base + static_cast<size_t>(r) * sub_stride_bytes;
                            stage_shard(target_rank, seg_u_off, seg_units, dst_sub, t_start);
                        }

                        rs_mm_wg_sync<kRsMultimemProdThreads>(1);
                        if (prod_tid == 0) {
                            rs_mm_red_release_sys_add_u32(mm_data_sig + m);
                        }
                    });
            } else {
                uint64_t c_step = init_nvl_step;
                ncclGin gin_tx = rs_make_gin_split<kGinOpt, pace_rs_cfg::kGinSplitCtx>(devComm, sm_id, false);
                ncclGin gin_rx = rs_make_gin_split<kGinOpt, pace_rs_cfg::kGinSplitCtx>(devComm, sm_id, true);
                ncclTeam world = ncclTeamWorld(devComm);
                rs_for_each_sn<kNumNodes, kRdmaRing>(
                    init_rdma_gstart, sm_segs,
                    [&](size_t s_idx, int _n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                        const uint64_t cur_step = c_step++;
                        const size_t seg_u_off = sm_u_start + s_idx * eff_sub_units;
                        const size_t seg_units = (sm_u_end - seg_u_off) < eff_sub_units ? (sm_u_end - seg_u_off) : eff_sub_units;
                        const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                        const uint32_t m = static_cast<uint32_t>(cur_step % static_cast<uint64_t>(kMmNvlRing));
                        const uint64_t ep = cur_step / static_cast<uint64_t>(kMmNvlRing) + 1ULL;

                        const bool has_rdma_in = (_n != 0);
                        const bool has_rdma_out = (_n != kNumNodes - 1);
                        const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                        const int rdma_read_slot = static_cast<int>(rdma_recv_sig % static_cast<uint64_t>(kRdmaRing));
                        const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                        const int rdma_write_slot = static_cast<int>(rdma_put_sig % static_cast<uint64_t>(kRdmaRing));

                        if (cons_tid == 0) {
                            const uint32_t data_target = static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                            rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                                local_data_sig + m, data_target, "mm_data",
                                devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            if (has_rdma_out && rdma_push_seq >= static_cast<uint64_t>(kRdmaRing)) {
                                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                    gin_rx, rdma_ack_sig_idx, rdma_push_seq - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                                    rank, rdma_next_peer, cuda_device_id, "mm_rdma_ack", _n,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            if (has_rdma_in) {
                                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                    gin_tx, rdma_data_sig_idx, rdma_recv_sig, rank, rdma_prev_peer,
                                    cuda_device_id, "mm_rdma_data", _n,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                        }
                        rs_mm_wg_sync<kRsMultimemConsThreads>(2);

                        const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
                        const uint8_t* mm_src = mm_data_base + slot_off + static_cast<size_t>(local_rank) * sub_stride_bytes;
                        const uint8_t* rdma_recv_p = has_rdma_in
                            ? (local_data_base + sm_rdma_recv_base_off + static_cast<size_t>(rdma_read_slot) * kBaseFullSlotBytes)
                            : nullptr;
                        uint8_t* dst_buf = has_rdma_out
                            ? (local_data_base + sm_rdma_send_base_off + static_cast<size_t>(rdma_write_slot) * kBaseFullSlotBytes)
                            : (out_base + seg_u_off * kOutUnitBytes);

                        if (!has_rdma_in && has_rdma_out) {
                            rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, false, false, kConsT>(
                                mm_src, nullptr, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);
                        } else if (has_rdma_in && has_rdma_out) {
                            rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, true, false, kConsT>(
                                mm_src, rdma_recv_p, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);
                        } else {
                            rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, true, true, kConsT>(
                                mm_src, rdma_recv_p, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);
                        }

                        if (has_rdma_out) {
                            __threadfence_system();
                        }
                        rs_mm_wg_sync<kRsMultimemConsThreads>(2);
                        if (cons_tid == 0) {
                            rs_mm_red_release_sys_add_u32(mm_ack_sig + m);
                            if (has_rdma_in) {
                                gin_rx.signal(world, rdma_prev_peer, ncclGin_SignalInc{rdma_ack_sig_idx});
                            }
                            if (has_rdma_out) {
                                const size_t dst_off = sm_rdma_recv_base_off + static_cast<size_t>(rdma_write_slot) * kBaseFullSlotBytes;
                                const size_t src_off = sm_rdma_send_base_off + static_cast<size_t>(rdma_write_slot) * kBaseFullSlotBytes;
                                gin_tx.put(world, rdma_next_peer, gin_win, dst_off, gin_win, src_off,
                                           seg_wire_bytes, ncclGin_SignalInc{rdma_data_sig_idx});
                            }
                        }
                    });
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                const uint64_t total_steps = static_cast<uint64_t>(sm_segs) * static_cast<uint64_t>(kNumNodes);
                wait_all_final_acks(total_steps);
                {
                    ncclGin gin_rx = rs_make_gin_split<kGinOpt, pace_rs_cfg::kGinSplitCtx>(devComm, sm_id, true);
                    const uint64_t final_rdma_ack =
                        (init_rdma_gstart + static_cast<uint64_t>(sm_segs)) * static_cast<uint64_t>(kNumNodes - 1);
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_rx, rdma_ack_sig_idx, final_rdma_ack, rank, rdma_next_peer, cuda_device_id, "mm_rdma_fin", 0,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
                st_na_global(local_state_ptr + 0, init_nvl_step + total_steps);
                st_na_global(local_state_ptr + 1, init_rdma_gstart + static_cast<uint64_t>(sm_segs));
            }
            return;
        }
    }

    uint64_t nvl_step = init_nvl_step;
    uint64_t last_nvl_step = init_nvl_step;

    auto run_step = [&](size_t s_idx, int _n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
        const uint64_t cur_nvl_step = nvl_step++;
        last_nvl_step = cur_nvl_step;

        const size_t seg_u_off = sm_u_start + s_idx * eff_sub_units;
        const size_t seg_units = (sm_u_end - seg_u_off) < eff_sub_units ? (sm_u_end - seg_u_off) : eff_sub_units;
        const size_t seg_wire_bytes = seg_units * kWireUnitBytes;

        const uint32_t m = static_cast<uint32_t>(cur_nvl_step % static_cast<uint64_t>(kMmNvlRing));
        const uint64_t ep = cur_nvl_step / static_cast<uint64_t>(kMmNvlRing) + 1ULL;

        const bool has_rdma_in = (kNumNodes > 1) && (_n != 0);
        const bool has_rdma_out = (kNumNodes > 1) && (_n != kNumNodes - 1);
        const int wnode = (kNumNodes == 1) ? 0 : ((node_id - 1 - _n + 2 * kNumNodes) % kNumNodes);

        const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
        const int rdma_read_slot = (kNumNodes > 1) ? static_cast<int>(rdma_recv_sig % static_cast<uint64_t>(kRdmaRing)) : 0;
        const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
        const int rdma_write_slot = (kNumNodes > 1) ? static_cast<int>(rdma_put_sig % static_cast<uint64_t>(kRdmaRing)) : 0;

        // 1. Wait NVL slot free (ep > 1) and RDMA send slot ack (if multi-node)
        if (threadIdx.x == 0) {
            if (ep > 1ULL) {
                const uint32_t ack_target = static_cast<uint32_t>((ep - 1ULL) * static_cast<uint64_t>(kNumLocalRanks));
                rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                    local_ack_sig + m, ack_target, "mm_ack",
                    devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            }
            if constexpr (kNumNodes > 1) {
                if (has_rdma_out && rdma_push_seq >= static_cast<uint64_t>(kRdmaRing)) {
                    ncclGin gin_rx = rs_make_gin_split<kGinOpt, pace_rs_cfg::kGinSplitCtx>(devComm, sm_id, true);
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_rx, rdma_ack_sig_idx, rdma_push_seq - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                        rank, rdma_next_peer, cuda_device_id, "mm_rdma_ack", _n,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
            }
        }
        __syncthreads();

        // 2. Stage all Nlr local peers' shards into THIS rank's OWN local HBM (8 TB/s!)
        const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
        uint8_t* local_slot_base = local_data_base + slot_off;
        const int t_start = kSingleTensor ? 0 : find_rs_tensor(seg_u_off);
        for (int off = 0; off < kNumLocalRanks; ++off) {
            const int r = (local_rank + off) % kNumLocalRanks;
            const int target_rank = wnode * kNumLocalRanks + r;
            uint8_t* dst_sub = local_slot_base + static_cast<size_t>(r) * sub_stride_bytes;
            stage_shard(target_rank, seg_u_off, seg_units, dst_sub, t_start);
        }

        // 3. 1-instruction hardware multicast barrier (+ wait RDMA recv if multi-node)
        __syncthreads();
        if (threadIdx.x == 0) {
            rs_mm_red_release_sys_add_u32(mm_data_sig + m);
            const uint32_t data_target = static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
            rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                local_data_sig + m, data_target, "mm_data",
                devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            if constexpr (kNumNodes > 1) {
                if (has_rdma_in) {
                    ncclGin gin_tx = rs_make_gin_split<kGinOpt, pace_rs_cfg::kGinSplitCtx>(devComm, sm_id, false);
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_tx, rdma_data_sig_idx, rdma_recv_sig, rank, rdma_prev_peer,
                        cuda_device_id, "mm_rdma_data", _n,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
            }
        }
        __syncthreads();

        // 4. Hardware NVSwitch multimem.ld_reduce on THIS rank's shard (+ optional RDMA fold -> out / rdma_send)
        const uint8_t* mm_src = mm_data_base + slot_off + static_cast<size_t>(local_rank) * sub_stride_bytes;
        const uint8_t* rdma_recv_p = (kNumNodes > 1 && has_rdma_in)
            ? (local_data_base + sm_rdma_recv_base_off + static_cast<size_t>(rdma_read_slot) * kBaseFullSlotBytes)
            : nullptr;
        uint8_t* dst_buf = has_rdma_out
            ? (local_data_base + sm_rdma_send_base_off + static_cast<size_t>(rdma_write_slot) * kBaseFullSlotBytes)
            : (out_base + seg_u_off * kOutUnitBytes);

        if constexpr (kNumNodes == 1) {
            rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, false, true, kConsT>(
                mm_src, nullptr, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);
        } else {
            if (!has_rdma_in && has_rdma_out) {
                rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, false, false, kConsT>(
                    mm_src, nullptr, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);
            } else if (has_rdma_in && has_rdma_out) {
                rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, true, false, kConsT>(
                    mm_src, rdma_recv_p, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);
            } else {
                rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, true, true, kConsT>(
                    mm_src, rdma_recv_p, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid, local_rank);
            }
        }

        // 5. Release NVL slot + post RDMA ack / put
        if constexpr (kNumNodes > 1) {
            if (has_rdma_out) {
                __threadfence_system();
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            rs_mm_red_release_sys_add_u32(mm_ack_sig + m);
            if constexpr (kNumNodes > 1) {
                if (has_rdma_in || has_rdma_out) {
                    ncclTeam world = ncclTeamWorld(devComm);
                    if (has_rdma_in) {
                        ncclGin gin_rx = rs_make_gin_split<kGinOpt, pace_rs_cfg::kGinSplitCtx>(devComm, sm_id, true);
                        gin_rx.signal(world, rdma_prev_peer, ncclGin_SignalInc{rdma_ack_sig_idx});
                    }
                    if (has_rdma_out) {
                        ncclGin gin_tx = rs_make_gin_split<kGinOpt, pace_rs_cfg::kGinSplitCtx>(devComm, sm_id, false);
                        const size_t dst_off = sm_rdma_recv_base_off + static_cast<size_t>(rdma_write_slot) * kBaseFullSlotBytes;
                        const size_t src_off = sm_rdma_send_base_off + static_cast<size_t>(rdma_write_slot) * kBaseFullSlotBytes;
                        gin_tx.put(world, rdma_next_peer, gin_win, dst_off, gin_win, src_off,
                                   seg_wire_bytes, ncclGin_SignalInc{rdma_data_sig_idx});
                    }
                }
            }
        }
    };

    if constexpr (kNumNodes == 1) {
        for (size_t s = 0; s < sm_segs; ++s) {
            run_step(s, 0, 0ULL, 0ULL);
        }
    } else {
        rs_for_each_sn<kNumNodes, kRdmaRing>(init_rdma_gstart, sm_segs, run_step);
    }

    // Wait for all local peers to finish reducing all active ring slots before exit.
    if (threadIdx.x == 0) {
        wait_all_final_acks(nvl_step - init_nvl_step);
        st_na_global(local_state_ptr + 0, nvl_step);
        if constexpr (kNumNodes > 1) {
            ncclGin gin_rx = rs_make_gin_split<kGinOpt, pace_rs_cfg::kGinSplitCtx>(devComm, sm_id, true);
            const uint64_t final_rdma_ack =
                (init_rdma_gstart + static_cast<uint64_t>(sm_segs)) * static_cast<uint64_t>(kNumNodes - 1);
            rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                gin_rx, rdma_ack_sig_idx, final_rdma_ack, rank, rdma_next_peer, cuda_device_id, "mm_rdma_fin", 0,
                devComm, local_rank, node_id, arrival_sig_base, round_n);
            st_na_global(local_state_ptr + 1, init_rdma_gstart + static_cast<uint64_t>(sm_segs));
        }
    }
#else
    (void)extra_mul; (void)extra_post_mul; (void)in_ptr; (void)per_rank_elems;
    (void)args; (void)nargs; (void)out_ptr; (void)gin_win; (void)gin_win_ptr;
    (void)gmem_barrier; (void)multimem_ptr; (void)buffer_bytes; (void)round_n;
    (void)rank; (void)devComm; (void)arrival_sig_base; (void)cuda_device_id;
#endif
}
