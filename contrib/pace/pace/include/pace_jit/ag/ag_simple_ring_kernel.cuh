#pragma once

#include <pace_jit/ag/ag_common.cuh>

#ifndef PACE_AG_SRING_SLICE_BYTES
#define PACE_AG_SRING_SLICE_BYTES 65536ull
#endif
#ifndef PACE_AG_SRING_SPC
#define PACE_AG_SRING_SPC 1
#endif
#ifndef PACE_AG_SRING_BIDIR
#define PACE_AG_SRING_BIDIR 0
#endif
#ifndef PACE_AG_SRING_THREADS
#define PACE_AG_SRING_THREADS 512
#endif
#ifndef PACE_AG_SRING_POST_WARP
#define PACE_AG_SRING_POST_WARP 1
#endif
#ifndef PACE_AG_SRING_IMAP
#define PACE_AG_SRING_IMAP 0
#endif
#ifndef PACE_AG_SRING_OUT_STORE
#define PACE_AG_SRING_OUT_STORE 1
#endif
#ifndef PACE_AG_SRING_UNROLL
#define PACE_AG_SRING_UNROLL 4
#endif
#ifndef PACE_AG_SRING_NO_EXIT_WAIT
#define PACE_AG_SRING_NO_EXIT_WAIT 0
#endif
#ifndef PACE_AG_SRING_DEFER_SELF
#define PACE_AG_SRING_DEFER_SELF 1
#endif
#ifndef PACE_AG_SRING_SLOTS
#define PACE_AG_SRING_SLOTS 0
#endif

namespace pace_jit::ag {

constexpr size_t kAgSimpleRingSliceBytes = static_cast<size_t>(PACE_AG_SRING_SLICE_BYTES);
constexpr int kAgSimpleRingSpc = PACE_AG_SRING_SPC;
constexpr bool kAgSimpleRingBidir = (PACE_AG_SRING_BIDIR != 0);
constexpr int kAgSimpleRingWorkers = PACE_AG_SRING_THREADS;
constexpr bool kAgSimpleRingPostWarp = (PACE_AG_SRING_POST_WARP != 0);
constexpr int kAgSimpleRingTotalThreads =
    kAgSimpleRingWorkers + (kAgSimpleRingPostWarp ? 32 : 0);
constexpr int kAgSimpleRingImap = PACE_AG_SRING_IMAP;
constexpr int kAgSimpleRingOutStore = PACE_AG_SRING_OUT_STORE;
constexpr int kAgSimpleRingUnroll =
    (PACE_AG_SRING_UNROLL == 8) ? 8 : ((PACE_AG_SRING_UNROLL == 2) ? 2 : 4);
constexpr bool kAgSimpleRingNoExitWait = (PACE_AG_SRING_NO_EXIT_WAIT != 0);
constexpr bool kAgSimpleRingDeferSelf = (PACE_AG_SRING_DEFER_SELF != 0);
constexpr int kAgSimpleRingReqSlots = PACE_AG_SRING_SLOTS;

template <int kSlots>
__device__ __forceinline__ size_t ag_sr_slot_idx(uint64_t step) {
    if constexpr ((kSlots & (kSlots - 1)) == 0) {
        return static_cast<size_t>(step & static_cast<uint64_t>(kSlots - 1));
    } else {
        return static_cast<size_t>(step % static_cast<uint64_t>(kSlots));
    }
}

struct alignas(32) ag_sr_u32x8 {
    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
};

template <int kWorkers>
__device__ __forceinline__ void ag_sr_worker_barrier() {
    asm volatile("bar.sync 1, %0;" :: "n"(kWorkers) : "memory");
}

template <int kTotalThreads>
__device__ __forceinline__ void ag_sr_full_barrier() {
    asm volatile("bar.sync 0, %0;" :: "n"(kTotalThreads) : "memory");
}

__device__ __forceinline__ void ag_sr_fence_release_sys() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.release.sys;" ::: "memory");
#else
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
}

template <bool kFromInput>
__device__ __forceinline__ uint4 ag_sr_ld_u4(const uint4* p) {
    uint4 v;
    if constexpr (kFromInput) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    } else {
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    return v;
}

template <bool kFromInput>
__device__ __forceinline__ uint32_t ag_sr_ld_u32(const uint32_t* p) {
    uint32_t v;
    if constexpr (kFromInput) {
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    } else {
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    }
    return v;
}

template <bool kFromInput>
__device__ __forceinline__ uint8_t ag_sr_ld_u8_byte(const uint8_t* p) {
    uint32_t v;
    if constexpr (kFromInput) {
        asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(v) : "l"(p));
    } else {
        asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    }
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ void ag_sr_st_out_u4(uint4* p, const uint4& v) {
    if constexpr (kAgSimpleRingOutStore == 0) {
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    } else if constexpr (kAgSimpleRingOutStore == 2) {
        asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    } else {
        asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    }
}

__device__ __forceinline__ void ag_sr_st_peer_u4(uint4* p, const uint4& v) {
    asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint4 ag_sr_fp32x8_to_bf16x8(const uint4& lo, const uint4& hi) {
    uint4 out;
    const float* flo = reinterpret_cast<const float*>(&lo);
    const float* fhi = reinterpret_cast<const float*>(&hi);
    __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&out);
    bo[0] = __float22bfloat162_rn(make_float2(flo[0], flo[1]));
    bo[1] = __float22bfloat162_rn(make_float2(flo[2], flo[3]));
    bo[2] = __float22bfloat162_rn(make_float2(fhi[0], fhi[1]));
    bo[3] = __float22bfloat162_rn(make_float2(fhi[2], fhi[3]));
    return out;
}

template <bool kFromInput, int kImap>
__device__ __forceinline__ uint4 ag_sr_load_comm_u4(const uint4* base, size_t idx) {
    if constexpr (kFromInput && kImap == kAgImapFp32ToBf16) {
        const uint4 lo = ag_sr_ld_u4<true>(base + (idx << 1));
        const uint4 hi = ag_sr_ld_u4<true>(base + (idx << 1) + 1u);
        return ag_sr_fp32x8_to_bf16x8(lo, hi);
    } else {
        return ag_sr_ld_u4<kFromInput>(base + idx);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
template <bool kFromInput>
__device__ __forceinline__ ag_sr_u32x8 ag_sr_ld_u8(const ag_sr_u32x8* p) {
    ag_sr_u32x8 v;
    if constexpr (kFromInput) {
        asm volatile(
            "ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(v.d0), "=r"(v.d1), "=r"(v.d2), "=r"(v.d3),
              "=r"(v.d4), "=r"(v.d5), "=r"(v.d6), "=r"(v.d7)
            : "l"(p));
    } else {
        asm volatile(
            "ld.global.cs.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(v.d0), "=r"(v.d1), "=r"(v.d2), "=r"(v.d3),
              "=r"(v.d4), "=r"(v.d5), "=r"(v.d6), "=r"(v.d7)
            : "l"(p));
    }
    return v;
}

__device__ __forceinline__ ag_sr_u32x8 ag_sr_fp32x16_to_bf16x16(
    const ag_sr_u32x8& lo, const ag_sr_u32x8& hi) {
    ag_sr_u32x8 out;
    const float* flo = reinterpret_cast<const float*>(&lo);
    const float* fhi = reinterpret_cast<const float*>(&hi);
    __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&out);
    bo[0] = __float22bfloat162_rn(make_float2(flo[0], flo[1]));
    bo[1] = __float22bfloat162_rn(make_float2(flo[2], flo[3]));
    bo[2] = __float22bfloat162_rn(make_float2(flo[4], flo[5]));
    bo[3] = __float22bfloat162_rn(make_float2(flo[6], flo[7]));
    bo[4] = __float22bfloat162_rn(make_float2(fhi[0], fhi[1]));
    bo[5] = __float22bfloat162_rn(make_float2(fhi[2], fhi[3]));
    bo[6] = __float22bfloat162_rn(make_float2(fhi[4], fhi[5]));
    bo[7] = __float22bfloat162_rn(make_float2(fhi[6], fhi[7]));
    return out;
}

template <bool kFromInput, int kImap>
__device__ __forceinline__ ag_sr_u32x8 ag_sr_load_comm_u8(const ag_sr_u32x8* base, size_t idx) {
    if constexpr (kFromInput && kImap == kAgImapFp32ToBf16) {
        const ag_sr_u32x8 lo = ag_sr_ld_u8<true>(base + (idx << 1));
        const ag_sr_u32x8 hi = ag_sr_ld_u8<true>(base + (idx << 1) + 1u);
        return ag_sr_fp32x16_to_bf16x16(lo, hi);
    } else {
        return ag_sr_ld_u8<kFromInput>(base + idx);
    }
}

__device__ __forceinline__ void ag_sr_st_out_u8(ag_sr_u32x8* p, const ag_sr_u32x8& v) {
    if constexpr (kAgSimpleRingOutStore == 0) {
        asm volatile(
            "st.global.cs.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
            :: "l"(p),
               "r"(v.d0), "r"(v.d1), "r"(v.d2), "r"(v.d3),
               "r"(v.d4), "r"(v.d5), "r"(v.d6), "r"(v.d7));
    } else if constexpr (kAgSimpleRingOutStore == 2) {
        asm volatile(
            "st.global.wt.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
            :: "l"(p),
               "r"(v.d0), "r"(v.d1), "r"(v.d2), "r"(v.d3),
               "r"(v.d4), "r"(v.d5), "r"(v.d6), "r"(v.d7));
    } else {
        asm volatile(
            "st.global.L1::no_allocate.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
            :: "l"(p),
               "r"(v.d0), "r"(v.d1), "r"(v.d2), "r"(v.d3),
               "r"(v.d4), "r"(v.d5), "r"(v.d6), "r"(v.d7));
    }
}

__device__ __forceinline__ void ag_sr_st_peer_u8(ag_sr_u32x8* p, const ag_sr_u32x8& v) {
    asm volatile(
        "st.global.L1::no_allocate.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "l"(p),
           "r"(v.d0), "r"(v.d1), "r"(v.d2), "r"(v.d3),
           "r"(v.d4), "r"(v.d5), "r"(v.d6), "r"(v.d7));
}
#endif

__device__ __forceinline__ uint64_t ag_sr_wait_sig_ge(
    const uint64_t* sig_ptr,
    uint64_t target,
    const char* tag,
    int rank,
    uint32_t sm_id,
    int cuda_device_id) {
    uint64_t val = ld_acquire_sys_global(sig_ptr);
    if (val >= target) {
        return val;
    }
    const auto start = clock64();
    while ((val = ld_acquire_sys_global(sig_ptr)) < target) {
        if (static_cast<uint64_t>(clock64() - start) > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %u] ag_simple_ring timeout %s want=%llu got=%llu\n",
                   rank, cuda_device_id, sm_id, tag,
                   static_cast<unsigned long long>(target),
                   static_cast<unsigned long long>(val));
            __trap();
        }
    }
    return val;
}

template <bool kFromInput, bool kDstIsPeer, int kImap>
__device__ __forceinline__ void ag_sr_copy_tail_1dst(
    const uint8_t* src,
    uint8_t* dst,
    size_t rem_bytes,
    size_t tid) {
    size_t off = 0;
    if (rem_bytes >= 16u) {
        if (tid == 0u) {
            const uint4 v = ag_sr_load_comm_u4<kFromInput, kImap>(
                reinterpret_cast<const uint4*>(src), 0u);
            if constexpr (kDstIsPeer) {
                ag_sr_st_peer_u4(reinterpret_cast<uint4*>(dst), v);
            } else {
                ag_sr_st_out_u4(reinterpret_cast<uint4*>(dst), v);
            }
        }
        off += 16u;
        rem_bytes -= 16u;
    }
    if constexpr (kFromInput && kImap == kAgImapFp32ToBf16) {
        if (tid == 0u && rem_bytes > 0u) {
            const int4 v = load_input_int4<kAgImapFp32ToBf16>(
                src + (off << 1), static_cast<int>(rem_bytes));
            store_int4_partial(dst + off, v, static_cast<int>(rem_bytes));
        }
    } else {
        const size_t n_u32 = rem_bytes >> 2;
        if (tid < n_u32) {
            reinterpret_cast<uint32_t*>(dst + off)[tid] =
                ag_sr_ld_u32<kFromInput>(reinterpret_cast<const uint32_t*>(src + off) + tid);
        }
        off += (n_u32 << 2);
        rem_bytes &= 3u;
        if (tid < rem_bytes) {
            dst[off + tid] = ag_sr_ld_u8_byte<kFromInput>(src + off + tid);
        }
    }
}

template <bool kFromInput, int kImap>
__device__ __forceinline__ void ag_sr_copy_tail_2dst(
    const uint8_t* src,
    uint8_t* dst_peer,
    uint8_t* dst_out,
    size_t rem_bytes,
    size_t tid) {
    size_t off = 0;
    if (rem_bytes >= 16u) {
        if (tid == 0u) {
            const uint4 v = ag_sr_load_comm_u4<kFromInput, kImap>(
                reinterpret_cast<const uint4*>(src), 0u);
            ag_sr_st_peer_u4(reinterpret_cast<uint4*>(dst_peer), v);
            ag_sr_st_out_u4(reinterpret_cast<uint4*>(dst_out), v);
        }
        off += 16u;
        rem_bytes -= 16u;
    }
    if constexpr (kFromInput && kImap == kAgImapFp32ToBf16) {
        if (tid == 0u && rem_bytes > 0u) {
            const int4 v = load_input_int4<kAgImapFp32ToBf16>(
                src + (off << 1), static_cast<int>(rem_bytes));
            store_int4_partial(dst_peer + off, v, static_cast<int>(rem_bytes));
            store_int4_partial(dst_out + off, v, static_cast<int>(rem_bytes));
        }
    } else {
        const size_t n_u32 = rem_bytes >> 2;
        if (tid < n_u32) {
            const uint32_t v =
                ag_sr_ld_u32<kFromInput>(reinterpret_cast<const uint32_t*>(src + off) + tid);
            reinterpret_cast<uint32_t*>(dst_peer + off)[tid] = v;
            reinterpret_cast<uint32_t*>(dst_out + off)[tid] = v;
        }
        off += (n_u32 << 2);
        rem_bytes &= 3u;
        if (tid < rem_bytes) {
            const uint8_t v = ag_sr_ld_u8_byte<kFromInput>(src + off + tid);
            dst_peer[off + tid] = v;
            dst_out[off + tid] = v;
        }
    }
}

template <int kThreads, bool kFromInput, bool kDstIsPeer, int kImap = kAgImapNone>
__device__ __forceinline__ void ag_sr_copy_1dst(
    const uint8_t* src,
    uint8_t* dst,
    size_t nbytes,
    size_t tid) {
    constexpr int kUnroll = kAgSimpleRingUnroll;
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
    constexpr size_t kGroupChunk = (static_cast<size_t>(kThreads) / kWarp) * kWarpChunk;
    const size_t warp_id = tid >> 5;
    const size_t lane_id = tid & 31u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const size_t n_v8 = nbytes >> 5;
    const auto* s8 = reinterpret_cast<const ag_sr_u32x8*>(src);
    auto* d8 = reinterpret_cast<ag_sr_u32x8*>(dst);
    const size_t main_n = (n_v8 / kGroupChunk) * kGroupChunk;
    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        ag_sr_u32x8 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = ag_sr_load_comm_u8<kFromInput, kImap>(s8, base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            if constexpr (kDstIsPeer) {
                ag_sr_st_peer_u8(d8 + base + static_cast<size_t>(u) * kWarp, v[u]);
            } else {
                ag_sr_st_out_u8(d8 + base + static_cast<size_t>(u) * kWarp, v[u]);
            }
        }
    }
    const size_t tail_base = main_n + tid;
    if (tail_base < n_v8) {
        ag_sr_u32x8 tv[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kThreads);
            if (idx < n_v8) {
                tv[u] = ag_sr_load_comm_u8<kFromInput, kImap>(s8, idx);
            }
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kThreads);
            if (idx < n_v8) {
                if constexpr (kDstIsPeer) {
                    ag_sr_st_peer_u8(d8 + idx, tv[u]);
                } else {
                    ag_sr_st_out_u8(d8 + idx, tv[u]);
                }
            }
        }
    }
    const size_t done = n_v8 << 5;
#else
    const size_t n_v4 = nbytes >> 4;
    const auto* s4 = reinterpret_cast<const uint4*>(src);
    auto* d4 = reinterpret_cast<uint4*>(dst);
    const size_t main_n = (n_v4 / kGroupChunk) * kGroupChunk;
    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        uint4 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = ag_sr_load_comm_u4<kFromInput, kImap>(s4, base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            if constexpr (kDstIsPeer) {
                ag_sr_st_peer_u4(d4 + base + static_cast<size_t>(u) * kWarp, v[u]);
            } else {
                ag_sr_st_out_u4(d4 + base + static_cast<size_t>(u) * kWarp, v[u]);
            }
        }
    }
    for (size_t idx = main_n + tid; idx < n_v4; idx += static_cast<size_t>(kThreads)) {
        const uint4 v = ag_sr_load_comm_u4<kFromInput, kImap>(s4, idx);
        if constexpr (kDstIsPeer) {
            ag_sr_st_peer_u4(d4 + idx, v);
        } else {
            ag_sr_st_out_u4(d4 + idx, v);
        }
    }
    const size_t done = n_v4 << 4;
#endif
    const size_t rem = nbytes - done;
    if (rem != 0u) {
        const size_t src_done = (kFromInput && kImap == kAgImapFp32ToBf16) ? (done << 1) : done;
        ag_sr_copy_tail_1dst<kFromInput, kDstIsPeer, kImap>(src + src_done, dst + done, rem, tid);
    }
}

template <int kThreads, bool kFromInput, int kImap = kAgImapNone>
__device__ __forceinline__ void ag_sr_copy_2dst(
    const uint8_t* src,
    uint8_t* dst_peer,
    uint8_t* dst_out,
    size_t nbytes,
    size_t tid) {
    constexpr int kUnroll = kAgSimpleRingUnroll;
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
    constexpr size_t kGroupChunk = (static_cast<size_t>(kThreads) / kWarp) * kWarpChunk;
    const size_t warp_id = tid >> 5;
    const size_t lane_id = tid & 31u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const size_t n_v8 = nbytes >> 5;
    const auto* s8 = reinterpret_cast<const ag_sr_u32x8*>(src);
    auto* p8 = reinterpret_cast<ag_sr_u32x8*>(dst_peer);
    auto* o8 = reinterpret_cast<ag_sr_u32x8*>(dst_out);
    const size_t main_n = (n_v8 / kGroupChunk) * kGroupChunk;
    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        ag_sr_u32x8 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = ag_sr_load_comm_u8<kFromInput, kImap>(s8, base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            ag_sr_st_peer_u8(p8 + base + static_cast<size_t>(u) * kWarp, v[u]);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            ag_sr_st_out_u8(o8 + base + static_cast<size_t>(u) * kWarp, v[u]);
        }
    }
    const size_t tail_base = main_n + tid;
    if (tail_base < n_v8) {
        ag_sr_u32x8 tv[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kThreads);
            if (idx < n_v8) {
                tv[u] = ag_sr_load_comm_u8<kFromInput, kImap>(s8, idx);
            }
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kThreads);
            if (idx < n_v8) {
                ag_sr_st_peer_u8(p8 + idx, tv[u]);
            }
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kThreads);
            if (idx < n_v8) {
                ag_sr_st_out_u8(o8 + idx, tv[u]);
            }
        }
    }
    const size_t done = n_v8 << 5;
#else
    const size_t n_v4 = nbytes >> 4;
    const auto* s4 = reinterpret_cast<const uint4*>(src);
    auto* p4 = reinterpret_cast<uint4*>(dst_peer);
    auto* o4 = reinterpret_cast<uint4*>(dst_out);
    const size_t main_n = (n_v4 / kGroupChunk) * kGroupChunk;
    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        uint4 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = ag_sr_load_comm_u4<kFromInput, kImap>(s4, base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            ag_sr_st_peer_u4(p4 + base + static_cast<size_t>(u) * kWarp, v[u]);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            ag_sr_st_out_u4(o4 + base + static_cast<size_t>(u) * kWarp, v[u]);
        }
    }
    for (size_t idx = main_n + tid; idx < n_v4; idx += static_cast<size_t>(kThreads)) {
        const uint4 v = ag_sr_load_comm_u4<kFromInput, kImap>(s4, idx);
        ag_sr_st_peer_u4(p4 + idx, v);
        ag_sr_st_out_u4(o4 + idx, v);
    }
    const size_t done = n_v4 << 4;
#endif
    const size_t rem = nbytes - done;
    if (rem != 0u) {
        const size_t src_done = (kFromInput && kImap == kAgImapFp32ToBf16) ? (done << 1) : done;
        ag_sr_copy_tail_2dst<kFromInput, kImap>(
            src + src_done, dst_peer + done, dst_out + done, rem, tid);
    }
}

}  // namespace pace_jit::ag

extern "C" __global__ __launch_bounds__(pace_jit::ag::kAgSimpleRingTotalThreads, 1)
void pace_ag_simple_ring_kernel(
    uint64_t input_ptr,
    uint64_t output_ptr,
    uint64_t rank_bytes,
    void* __restrict__ gin_buffer,
    void* __restrict__ signal_buffer,
    int rank,
    int cuda_device_id)
{
    using namespace pace_jit::ag;

    static_assert(kSingleNode && kNumLocalRanks >= 2 && kNumRanks == kNumLocalRanks,
                  "pace_ag_simple_ring_kernel requires single-node kNumLocalRanks >= 2");
    static_assert(kAgSimpleRingWorkers == 512 || kAgSimpleRingWorkers == 640,
                  "pace_ag_simple_ring_kernel supports 512 or 640 worker threads/SM");
    static_assert((kAgSimpleRingSliceBytes % 32ull) == 0ull && kAgSimpleRingSliceBytes >= 4096ull,
                  "kAgSimpleRingSliceBytes must be >= 4 KiB and 32B aligned");
    static_assert(kAgSimpleRingImap == kAgImapNone || kAgSimpleRingImap == kAgImapFp32ToBf16,
                  "kAgSimpleRingImap must be kAgImapNone or kAgImapFp32ToBf16");

    using Layout = SmBufferLayout<true, kNumLocalRanks, kNvlRing, kRdmaRing, kSlotBytes>;
    constexpr int kAutoSlots =
        (Layout::kNvlRecvBytes >= 8ull * kAgSimpleRingSliceBytes) ? 8 : 4;
    constexpr int kSlots =
        (kAgSimpleRingReqSlots >= 4) ? kAgSimpleRingReqSlots : kAutoSlots;
    static_assert(kSlots >= 4 && kSlots <= 16,
                  "Simple-Ring FIFO kSlots must be in [4, 16]");
    static_assert(static_cast<size_t>(kSlots) * kAgSimpleRingSliceBytes <= Layout::kNvlRecvBytes,
                  "Simple-Ring FIFO (kSlots * slice_bytes) exceeds per-SM nvl_recv buffer");
    static_assert(kAgSimpleRingSpc >= 1 && kAgSimpleRingSpc <= (kSlots / 2),
                  "kAgSimpleRingSpc must be in [1, kSlots / 2]");

    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const int local_rank = rank % kNumLocalRanks;

    const uint64_t total_v8 = ceil_div<uint64_t>(rank_bytes, 32ull);
    uint64_t sm_v8_start = 0, sm_v8_end = 0;
    get_work_range<uint64_t>(total_v8, static_cast<int>(num_sms),
                             static_cast<int>(sm_id), sm_v8_start, sm_v8_end);
    const uint64_t sm_off = ag_min<uint64_t>(sm_v8_start << 5, rank_bytes);
    const uint64_t sm_end = ag_min<uint64_t>(sm_v8_end << 5, rank_bytes);
    const uint64_t sm_bytes = sm_end - sm_off;
    if (sm_bytes == 0ull) {
        return;
    }

    int next_local = local_rank;
    int prev_local = local_rank;
    int dir = 1;
    ring_nvl_neighbors<kNumLocalRanks, kAgSimpleRingBidir>(
        local_rank, sm_id, next_local, prev_local, dir);

    void* const* p2p_tbl = reinterpret_cast<void* const*>(signal_buffer);
    uint8_t* next_gin_base = reinterpret_cast<uint8_t*>(p2p_tbl[next_local]);
    uint8_t* prev_gin_base = reinterpret_cast<uint8_t*>(p2p_tbl[prev_local]);

    Layout buf(gin_buffer, sm_id);
    uint64_t* my_sig_blk = ag_simple_ring_sig_block_local(signal_buffer, sm_id);
    uint64_t* my_head = my_sig_blk + 0;        // offset 0   (sector 0): written by prev_rank
    uint64_t* my_tail = my_sig_blk + 8;        // offset 64  (sector 2): written by next_rank
    uint64_t* my_stride_ptr = my_sig_blk + 14; // offset 112 (sector 3): persisted layout tag
    uint64_t* my_step_ptr = my_sig_blk + 15;   // offset 120 (sector 3): persisted local monotonic step
    uint64_t* next_head = reinterpret_cast<uint64_t*>(
        next_gin_base + static_cast<size_t>(reinterpret_cast<uint8_t*>(my_head) - buf.gin_base));
    uint64_t* prev_tail = reinterpret_cast<uint64_t*>(
        prev_gin_base + static_cast<size_t>(reinterpret_cast<uint8_t*>(my_tail) - buf.gin_base));

    constexpr uint64_t kLayoutTag =
        (static_cast<uint64_t>(kAgSimpleRingSliceBytes) << 8u) | static_cast<uint64_t>(kSlots);
    const uint64_t base_step = ld_acquire_sys_global(my_step_ptr);
    uint64_t tx_step = base_step;
    uint64_t rx_step = base_step;

    constexpr uint64_t kChunkBytes =
        static_cast<uint64_t>(kAgSimpleRingSliceBytes) * static_cast<uint64_t>(kAgSimpleRingSpc);

    if constexpr (kAgSimpleRingPostWarp) {
        if (tid >= static_cast<size_t>(kAgSimpleRingWorkers)) {
            const uint32_t post_lane =
                static_cast<uint32_t>(tid - static_cast<size_t>(kAgSimpleRingWorkers));

            for (uint64_t chunk_off = 0ull; chunk_off < sm_bytes; chunk_off += kChunkBytes) {
                const uint64_t chunk_len = ag_min<uint64_t>(kChunkBytes, sm_bytes - chunk_off);
                const int n_slices = static_cast<int>(
                    ceil_div<uint64_t>(chunk_len, static_cast<uint64_t>(kAgSimpleRingSliceBytes)));

                // Step 0: send only
                for (int s = 0; s < n_slices; ++s) {
                    ag_sr_full_barrier<kAgSimpleRingTotalThreads>();
                    ++tx_step;
                    if (post_lane == 0u) {
                        ag_sr_fence_release_sys();
                        st_relaxed_sys_global(next_head, tx_step);
                    }
                }

                // Steps 1 .. N - 2: recv + send
                for (int j = 1; j < kNumLocalRanks - 1; ++j) {
                    for (int s = 0; s < n_slices; ++s) {
                        ag_sr_full_barrier<kAgSimpleRingTotalThreads>();
                        ++rx_step;
                        ++tx_step;
                        if (post_lane == 0u) {
                            ag_sr_fence_release_sys();
                            st_relaxed_sys_global(next_head, tx_step);
                            st_relaxed_sys_global(prev_tail, rx_step);
                        }
                    }
                }

                // Step N - 1: recv only
                for (int s = 0; s < n_slices; ++s) {
                    ag_sr_full_barrier<kAgSimpleRingTotalThreads>();
                    ++rx_step;
                    if (post_lane == 0u) {
                        st_release_sys_global(prev_tail, rx_step);
                    }
                }
            }

            ag_sr_full_barrier<kAgSimpleRingTotalThreads>();
            return;
        }
    }

    uint8_t* my_fifo = buf.nvl_recv;
    uint8_t* next_fifo = next_gin_base + static_cast<size_t>(buf.nvl_recv - buf.gin_base);

    const uint64_t sm_in_off = (kAgSimpleRingImap == kAgImapFp32ToBf16) ? (sm_off << 1) : sm_off;
    const uint8_t* in_base = reinterpret_cast<const uint8_t*>(input_ptr) + sm_in_off;
    uint8_t* out_base = reinterpret_cast<uint8_t*>(output_ptr) + sm_off;
    uint8_t* out_my_base = out_base + static_cast<uint64_t>(local_rank) * rank_bytes;
    const bool in_place = (kAgSimpleRingImap == kAgImapNone) && (in_base == out_my_base);

    const uint64_t prev_stride = ld_acquire_sys_global(my_stride_ptr);
    uint64_t cached_head = base_step;
    uint64_t cached_tail = 0ull;
    if (prev_stride != 0ull && prev_stride != kLayoutTag && base_step > 0ull) {
        if (tid == 1u) {
            cached_tail = ag_sr_wait_sig_ge(my_tail, base_step, "sr_stride",
                                            rank, sm_id, cuda_device_id);
        }
    }

    for (uint64_t chunk_off = 0ull; chunk_off < sm_bytes; chunk_off += kChunkBytes) {
        const uint64_t chunk_len = ag_min<uint64_t>(kChunkBytes, sm_bytes - chunk_off);
        const int n_slices = static_cast<int>(
            ceil_div<uint64_t>(chunk_len, static_cast<uint64_t>(kAgSimpleRingSliceBytes)));

        // Step 0: copySend (or send-only if in-place)
        for (int s = 0; s < n_slices; ++s) {
            const uint64_t slice_off = chunk_off + static_cast<uint64_t>(s) * static_cast<uint64_t>(kAgSimpleRingSliceBytes);
            const size_t slice_len = static_cast<size_t>(
                ag_min<uint64_t>(static_cast<uint64_t>(kAgSimpleRingSliceBytes), sm_bytes - slice_off));

            if (tid == 1u && tx_step >= static_cast<uint64_t>(kSlots) &&
                cached_tail + static_cast<uint64_t>(kSlots) <= tx_step) {
                const uint64_t need_tail = tx_step + 1ull - static_cast<uint64_t>(kSlots);
                cached_tail = ag_sr_wait_sig_ge(my_tail, need_tail, "sr_tail0",
                                                rank, sm_id, cuda_device_id);
            }
            if constexpr (kAgSimpleRingPostWarp) {
                ag_sr_worker_barrier<kAgSimpleRingWorkers>();
            } else {
                ag_sr_full_barrier<kAgSimpleRingTotalThreads>();
            }

            const uint64_t in_slice_off =
                (kAgSimpleRingImap == kAgImapFp32ToBf16) ? (slice_off << 1) : slice_off;
            uint8_t* dst_slot = next_fifo + ag_sr_slot_idx<kSlots>(tx_step) * kAgSimpleRingSliceBytes;
            if constexpr (kAgSimpleRingDeferSelf) {
                ag_sr_copy_1dst<kAgSimpleRingWorkers, true, true, kAgSimpleRingImap>(
                    in_base + in_slice_off, dst_slot, slice_len, tid);
            } else if (in_place) {
                ag_sr_copy_1dst<kAgSimpleRingWorkers, true, true, kAgSimpleRingImap>(
                    in_base + in_slice_off, dst_slot, slice_len, tid);
            } else {
                ag_sr_copy_2dst<kAgSimpleRingWorkers, true, kAgSimpleRingImap>(
                    in_base + in_slice_off, dst_slot, out_my_base + slice_off, slice_len, tid);
            }

            ag_sr_full_barrier<kAgSimpleRingTotalThreads>();
            ++tx_step;
            if constexpr (!kAgSimpleRingPostWarp) {
                if (tid == 0u) {
                    ag_sr_fence_release_sys();
                    st_relaxed_sys_global(next_head, tx_step);
                }
            }
        }

        // Steps 1 .. N - 2: recvCopySend
        for (int j = 1; j < kNumLocalRanks - 1; ++j) {
            const int src_rank = ring_src_local<kNumLocalRanks>(local_rank, j, dir);
            uint8_t* out_src_base = out_base + static_cast<uint64_t>(src_rank) * rank_bytes;

            for (int s = 0; s < n_slices; ++s) {
                const uint64_t slice_off = chunk_off + static_cast<uint64_t>(s) * static_cast<uint64_t>(kAgSimpleRingSliceBytes);
                const size_t slice_len = static_cast<size_t>(
                    ag_min<uint64_t>(static_cast<uint64_t>(kAgSimpleRingSliceBytes), sm_bytes - slice_off));

                if (tid == 0u && cached_head < rx_step + 1ull) {
                    cached_head = ag_sr_wait_sig_ge(my_head, rx_step + 1ull, "sr_head",
                                                    rank, sm_id, cuda_device_id);
                } else if (tid == 1u && tx_step >= static_cast<uint64_t>(kSlots) &&
                           cached_tail + static_cast<uint64_t>(kSlots) <= tx_step) {
                    const uint64_t need_tail = tx_step + 1ull - static_cast<uint64_t>(kSlots);
                    cached_tail = ag_sr_wait_sig_ge(my_tail, need_tail, "sr_tail",
                                                    rank, sm_id, cuda_device_id);
                }
                if constexpr (kAgSimpleRingPostWarp) {
                    ag_sr_worker_barrier<kAgSimpleRingWorkers>();
                } else {
                    ag_sr_full_barrier<kAgSimpleRingTotalThreads>();
                }

                const uint8_t* src_slot = my_fifo + ag_sr_slot_idx<kSlots>(rx_step) * kAgSimpleRingSliceBytes;
                uint8_t* dst_slot = next_fifo + ag_sr_slot_idx<kSlots>(tx_step) * kAgSimpleRingSliceBytes;
                ag_sr_copy_2dst<kAgSimpleRingWorkers, false, kAgImapNone>(
                    src_slot, dst_slot, out_src_base + slice_off, slice_len, tid);

                ag_sr_full_barrier<kAgSimpleRingTotalThreads>();
                ++rx_step;
                ++tx_step;
                if constexpr (!kAgSimpleRingPostWarp) {
                    if (tid == 0u) {
                        ag_sr_fence_release_sys();
                        st_relaxed_sys_global(next_head, tx_step);
                        st_relaxed_sys_global(prev_tail, rx_step);
                    }
                }
            }
        }

        // Step N - 1: recv
        {
            const int src_rank = ring_src_local<kNumLocalRanks>(local_rank, kNumLocalRanks - 1, dir);
            uint8_t* out_src_base = out_base + static_cast<uint64_t>(src_rank) * rank_bytes;

            for (int s = 0; s < n_slices; ++s) {
                const uint64_t slice_off = chunk_off + static_cast<uint64_t>(s) * static_cast<uint64_t>(kAgSimpleRingSliceBytes);
                const size_t slice_len = static_cast<size_t>(
                    ag_min<uint64_t>(static_cast<uint64_t>(kAgSimpleRingSliceBytes), sm_bytes - slice_off));

                if (tid == 0u && cached_head < rx_step + 1ull) {
                    cached_head = ag_sr_wait_sig_ge(my_head, rx_step + 1ull, "sr_head_last",
                                                    rank, sm_id, cuda_device_id);
                }
                if constexpr (kAgSimpleRingPostWarp) {
                    ag_sr_worker_barrier<kAgSimpleRingWorkers>();
                } else {
                    ag_sr_full_barrier<kAgSimpleRingTotalThreads>();
                }

                const uint8_t* src_slot = my_fifo + ag_sr_slot_idx<kSlots>(rx_step) * kAgSimpleRingSliceBytes;
                ag_sr_copy_1dst<kAgSimpleRingWorkers, false, false, kAgImapNone>(
                    src_slot, out_src_base + slice_off, slice_len, tid);

                ag_sr_full_barrier<kAgSimpleRingTotalThreads>();
                ++rx_step;
                if constexpr (!kAgSimpleRingPostWarp) {
                    if (tid == 0u) {
                        st_release_sys_global(prev_tail, rx_step);
                    }
                }
            }
        }
    }

    if constexpr (kAgSimpleRingDeferSelf) {
        if (!in_place) {
            ag_sr_copy_1dst<kAgSimpleRingWorkers, true, false, kAgSimpleRingImap>(
                in_base, out_my_base, sm_bytes, tid);
        }
    }

    ag_sr_full_barrier<kAgSimpleRingTotalThreads>();
    if (tid == 1u) {
        if constexpr (!kAgSimpleRingNoExitWait) {
            if (cached_tail < tx_step) {
                cached_tail = ag_sr_wait_sig_ge(my_tail, tx_step, "sr_final_tail",
                                                rank, sm_id, cuda_device_id);
            }
        }
        st_na_global(my_step_ptr, tx_step);
        st_na_global(my_stride_ptr, kLayoutTag);
    }
}
