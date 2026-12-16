#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <pace_jit/rs/rs_common.cuh>

namespace pace_rs_cfg {
#ifndef PACE_RS_HAS_ALLOC_SMS
constexpr int kAllocSms = 0;
#endif
#ifndef PACE_RS_HAS_SIMPLE_RING_SLICE_KB
constexpr int kSimpleRingSliceKb = 64;
#endif
#ifndef PACE_RS_HAS_SIMPLE_RING_SLICES_PER_CHUNK
constexpr int kSimpleRingSlicesPerChunk = 1;
#endif
#ifndef PACE_RS_HAS_SIMPLE_RING_BIDIR
constexpr bool kSimpleRingBidir = false;
#endif
#ifndef PACE_RS_HAS_SIMPLE_RING_THREADS
constexpr int kSimpleRingThreads = 512;
#endif
#ifndef PACE_RS_HAS_SIMPLE_RING_POST_WARP
constexpr bool kSimpleRingPostWarp = true;
#endif
#ifndef PACE_RS_HAS_SIMPLE_RING_NO_EXIT_WAIT
constexpr bool kSimpleRingNoExitWait = true;
#endif
}  // namespace pace_rs_cfg

namespace pace_rs {

constexpr int kRsSimpleRingWorkers =
    (pace_rs_cfg::kSimpleRingThreads >= 640) ? 640 : 512;
constexpr bool kRsSimpleRingPostWarp = pace_rs_cfg::kSimpleRingPostWarp;
constexpr int kRsSimpleRingTotalThreads =
    kRsSimpleRingWorkers + (kRsSimpleRingPostWarp ? 32 : 0);
constexpr int kRsSimpleRingUnroll = (kRsSimpleRingWorkers == 512) ? 4 : 2;

template <int kWorkers>
__device__ __forceinline__ void rs_sr_sub_barrier() {
    asm volatile("bar.sync 1, %0;" :: "n"(kWorkers) : "memory");
}

template <int kTotalThreads>
__device__ __forceinline__ void rs_sr_full_barrier() {
    asm volatile("bar.sync 0, %0;" :: "n"(kTotalThreads) : "memory");
}

struct alignas(128) RsSimpleRingSig {
    uint64_t head;
    uint64_t pad0[3];
    uint64_t tail;
    uint64_t pad1[3];
    uint64_t local_step;
    uint64_t last_stride;
    uint64_t pad2[6];
};
static_assert(sizeof(RsSimpleRingSig) == 128, "RsSimpleRingSig must be 128B");
static_assert(offsetof(RsSimpleRingSig, tail) == 32, "head and tail must sit on disjoint 32B L2 sectors");
static_assert(offsetof(RsSimpleRingSig, local_step) == 64, "local_step must sit on disjoint 32B L2 sector");

template <bool kBidir>
__device__ __forceinline__ RsSimpleRingSig* rs_simple_ring_sig_ptr(
    int peer_local, int local_rank, int* gmem_barrier, void* gin_win_ptr, int sm_id) {
    constexpr size_t kOff = kBidir ? kRsSimpleRingBidirSigOffset : kRsSimpleRingUnidirSigOffset;
    uint8_t* base;
    if (peer_local == local_rank) {
        base = reinterpret_cast<uint8_t*>(gmem_barrier) + kOff;
    } else {
        const uintptr_t peer_base = __ldg(reinterpret_cast<const uint64_t*>(gmem_barrier) + peer_local);
        const ptrdiff_t barrier_off =
            reinterpret_cast<uint8_t*>(gmem_barrier) - reinterpret_cast<uint8_t*>(gin_win_ptr);
        base = reinterpret_cast<uint8_t*>(peer_base) + barrier_off + kOff;
    }
    return reinterpret_cast<RsSimpleRingSig*>(base) + sm_id;
}

struct alignas(32) rs_sr_u32x8 {
    uint32_t a, b, c, d, e, f, g, h;
};

__device__ __forceinline__ rs_sr_u32x8 rs_sr_ld_cs_u8(const rs_sr_u32x8* ptr) {
    rs_sr_u32x8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "ld.global.cs.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d),
          "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h)
        : "l"(ptr));
#else
    const auto* p4 = reinterpret_cast<const uint4*>(ptr);
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d) : "l"(p4));
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h) : "l"(p4 + 1));
#endif
    return v;
}

__device__ __forceinline__ rs_sr_u32x8 rs_sr_ld_in_u8(const rs_sr_u32x8* ptr) {
    rs_sr_u32x8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d),
          "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h)
        : "l"(ptr));
#else
    const auto* p4 = reinterpret_cast<const uint4*>(ptr);
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d) : "l"(p4));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h) : "l"(p4 + 1));
#endif
    return v;
}

__device__ __forceinline__ void rs_sr_st_l2_u8(rs_sr_u32x8* ptr, const rs_sr_u32x8& v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "st.global.L1::no_allocate.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "l"(ptr), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d),
           "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
#else
    auto* p4 = reinterpret_cast<uint4*>(ptr);
    asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p4), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d));
    asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p4 + 1), "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
#endif
}

__device__ __forceinline__ void rs_sr_st_cs_u8(rs_sr_u32x8* ptr, const rs_sr_u32x8& v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "st.global.cs.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "l"(ptr), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d),
           "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
#else
    auto* p4 = reinterpret_cast<uint4*>(ptr);
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p4), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d));
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p4 + 1), "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
#endif
}

__device__ __forceinline__ int4 rs_sr_ld_cs_i4(const int4* ptr) {
    int4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#else
    asm volatile("ld.global.cs.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t rs_sr_add_bf16x2(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
#else
    const __nv_bfloat162 ha = *reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162 hb = *reinterpret_cast<const __nv_bfloat162*>(&b);
    const float2 fa = __bfloat1622float2(ha);
    const float2 fb = __bfloat1622float2(hb);
    const __nv_bfloat162 hr = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
    return *reinterpret_cast<const uint32_t*>(&hr);
#endif
}

__device__ __forceinline__ rs_sr_u32x8 rs_sr_bf16x16_add_native(
    const rs_sr_u32x8& a, const rs_sr_u32x8& b) {
    rs_sr_u32x8 r;
    r.a = rs_sr_add_bf16x2(a.a, b.a);
    r.b = rs_sr_add_bf16x2(a.b, b.b);
    r.c = rs_sr_add_bf16x2(a.c, b.c);
    r.d = rs_sr_add_bf16x2(a.d, b.d);
    r.e = rs_sr_add_bf16x2(a.e, b.e);
    r.f = rs_sr_add_bf16x2(a.f, b.f);
    r.g = rs_sr_add_bf16x2(a.g, b.g);
    r.h = rs_sr_add_bf16x2(a.h, b.h);
    return r;
}

__device__ __forceinline__ rs_sr_u32x8 rs_sr_bf16x16_scale(const rs_sr_u32x8& raw, float s) {
    const auto* in4 = reinterpret_cast<const int4*>(&raw);
    rs_sr_u32x8 out;
    auto* o4 = reinterpret_cast<int4*>(&out);
    o4[0] = rs_bf16x8_scale(in4[0], s);
    o4[1] = rs_bf16x8_scale(in4[1], s);
    return out;
}

template <bool kMul, bool kPostScale>
__device__ __forceinline__ rs_sr_u32x8 rs_sr_bf16x16_reduce(
    const rs_sr_u32x8& in_raw, const rs_sr_u32x8& fifo_raw,
    float extra_mul, float post_scale) {
    if constexpr (!kMul && !kPostScale) {
        return rs_sr_bf16x16_add_native(fifo_raw, in_raw);
    } else {
        const auto* a4 = reinterpret_cast<const int4*>(&in_raw);
        const auto* b4 = reinterpret_cast<const int4*>(&fifo_raw);
        rs_sr_u32x8 out;
        auto* o4 = reinterpret_cast<int4*>(&out);
        o4[0] = rs_bf16x8_reduce<kMul, kPostScale>(a4[0], b4[0], extra_mul, post_scale);
        o4[1] = rs_bf16x8_reduce<kMul, kPostScale>(a4[1], b4[1], extra_mul, post_scale);
        return out;
    }
}

__device__ __forceinline__ rs_sr_u32x8 rs_sr_f8_to_u8(const float8& f) {
    return *reinterpret_cast<const rs_sr_u32x8*>(&f);
}

__device__ __forceinline__ float8 rs_sr_u8_to_f8(const rs_sr_u32x8& u) {
    return *reinterpret_cast<const float8*>(&u);
}

template <bool kInIsBF16, bool kWireBF16, bool kMul, int kThreads, int kU>
__device__ __forceinline__ void rs_sr_send_slice(
    const uint8_t* src_in,
    uint8_t* dst_fifo,
    size_t n_units,
    float extra_mul,
    size_t tid) {
    constexpr size_t kWarp = 32;
    constexpr size_t kWc = kWarp * static_cast<size_t>(kU);
    constexpr size_t kGc = (static_cast<size_t>(kThreads) / kWarp) * kWc;
    const size_t warp_id = tid >> 5;
    const size_t lane_id = tid & 31u;
    const size_t main_n = (n_units / kGc) * kGc;
    auto* d8 = reinterpret_cast<rs_sr_u32x8*>(dst_fifo);

    if constexpr (kWireBF16) {
        const auto* s8 = reinterpret_cast<const rs_sr_u32x8*>(src_in);
        for (size_t base = warp_id * kWc + lane_id; base < main_n; base += kGc) {
            rs_sr_u32x8 v[kU];
            #pragma unroll
            for (int u = 0; u < kU; ++u) {
                v[u] = rs_sr_ld_in_u8(s8 + base + static_cast<size_t>(u) * kWarp);
            }
            #pragma unroll
            for (int u = 0; u < kU; ++u) {
                if constexpr (kMul) {
                    v[u] = rs_sr_bf16x16_scale(v[u], extra_mul);
                }
                rs_sr_st_l2_u8(d8 + base + static_cast<size_t>(u) * kWarp, v[u]);
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + tid; idx < n_units; idx += static_cast<size_t>(kThreads)) {
            rs_sr_u32x8 v = rs_sr_ld_in_u8(s8 + idx);
            if constexpr (kMul) {
                v = rs_sr_bf16x16_scale(v, extra_mul);
            }
            rs_sr_st_l2_u8(d8 + idx, v);
        }
    } else if constexpr (kInIsBF16) {
        const auto* s4 = reinterpret_cast<const int4*>(src_in);
        for (size_t base = warp_id * kWc + lane_id; base < main_n; base += kGc) {
            int4 v[kU];
            #pragma unroll
            for (int u = 0; u < kU; ++u) {
                v[u] = rs_sr_ld_cs_i4(s4 + base + static_cast<size_t>(u) * kWarp);
            }
            #pragma unroll
            for (int u = 0; u < kU; ++u) {
                float8 f = rs_bf16x8_to_f8(v[u]);
                if constexpr (kMul) {
                    f = rs_f8_scale(f, extra_mul);
                }
                rs_sr_st_l2_u8(d8 + base + static_cast<size_t>(u) * kWarp, rs_sr_f8_to_u8(f));
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + tid; idx < n_units; idx += static_cast<size_t>(kThreads)) {
            float8 f = rs_bf16x8_to_f8(rs_sr_ld_cs_i4(s4 + idx));
            if constexpr (kMul) {
                f = rs_f8_scale(f, extra_mul);
            }
            rs_sr_st_l2_u8(d8 + idx, rs_sr_f8_to_u8(f));
        }
    } else {
        const auto* s8 = reinterpret_cast<const rs_sr_u32x8*>(src_in);
        for (size_t base = warp_id * kWc + lane_id; base < main_n; base += kGc) {
            rs_sr_u32x8 v[kU];
            #pragma unroll
            for (int u = 0; u < kU; ++u) {
                v[u] = rs_sr_ld_in_u8(s8 + base + static_cast<size_t>(u) * kWarp);
            }
            #pragma unroll
            for (int u = 0; u < kU; ++u) {
                if constexpr (kMul) {
                    v[u] = rs_sr_f8_to_u8(rs_f8_scale(rs_sr_u8_to_f8(v[u]), extra_mul));
                }
                rs_sr_st_l2_u8(d8 + base + static_cast<size_t>(u) * kWarp, v[u]);
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + tid; idx < n_units; idx += static_cast<size_t>(kThreads)) {
            rs_sr_u32x8 v = rs_sr_ld_in_u8(s8 + idx);
            if constexpr (kMul) {
                v = rs_sr_f8_to_u8(rs_f8_scale(rs_sr_u8_to_f8(v), extra_mul));
            }
            rs_sr_st_l2_u8(d8 + idx, v);
        }
    }
}

template <bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, bool kPostScale, bool kIsFinal, int kThreads, int kU>
__device__ __forceinline__ void rs_sr_reduce_slice(
    const uint8_t* src_in,
    const uint8_t* src_fifo,
    uint8_t* dst_buf,
    size_t n_units,
    float extra_mul,
    float post_scale,
    size_t tid) {
    constexpr size_t kWarp = 32;
    constexpr size_t kWc = kWarp * static_cast<size_t>(kU);
    constexpr size_t kGc = (static_cast<size_t>(kThreads) / kWarp) * kWc;
    constexpr bool kApplyPost = kIsFinal && kPostScale;
    const size_t warp_id = tid >> 5;
    const size_t lane_id = tid & 31u;
    const size_t main_n = (n_units / kGc) * kGc;
    const auto* f8 = reinterpret_cast<const rs_sr_u32x8*>(src_fifo);

    if constexpr (kWireBF16) {
        const auto* s8 = reinterpret_cast<const rs_sr_u32x8*>(src_in);
        auto* d8 = reinterpret_cast<rs_sr_u32x8*>(dst_buf);
        for (size_t base = warp_id * kWc + lane_id; base < main_n; base += kGc) {
            rs_sr_u32x8 a[kU], b[kU];
            #pragma unroll
            for (int u = 0; u < kU; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                a[u] = rs_sr_ld_cs_u8(f8 + idx);
                b[u] = rs_sr_ld_in_u8(s8 + idx);
            }
            #pragma unroll
            for (int u = 0; u < kU; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                const rs_sr_u32x8 r = rs_sr_bf16x16_reduce<kMul, kApplyPost>(b[u], a[u], extra_mul, post_scale);
                if constexpr (kIsFinal) {
                    rs_sr_st_cs_u8(d8 + idx, r);
                } else {
                    rs_sr_st_l2_u8(d8 + idx, r);
                }
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + tid; idx < n_units; idx += static_cast<size_t>(kThreads)) {
            const rs_sr_u32x8 a = rs_sr_ld_cs_u8(f8 + idx);
            const rs_sr_u32x8 b = rs_sr_ld_in_u8(s8 + idx);
            const rs_sr_u32x8 r = rs_sr_bf16x16_reduce<kMul, kApplyPost>(b, a, extra_mul, post_scale);
            if constexpr (kIsFinal) {
                rs_sr_st_cs_u8(d8 + idx, r);
            } else {
                rs_sr_st_l2_u8(d8 + idx, r);
            }
        }
    } else if constexpr (kInIsBF16) {
        const auto* s4 = reinterpret_cast<const int4*>(src_in);
        auto* d8 = reinterpret_cast<rs_sr_u32x8*>(dst_buf);
        for (size_t base = warp_id * kWc + lane_id; base < main_n; base += kGc) {
            rs_sr_u32x8 a[kU];
            int4 b[kU];
            #pragma unroll
            for (int u = 0; u < kU; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                a[u] = rs_sr_ld_cs_u8(f8 + idx);
                b[u] = rs_sr_ld_cs_i4(s4 + idx);
            }
            #pragma unroll
            for (int u = 0; u < kU; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                const float8 r = rs_f8_reduce<kMul, kApplyPost>(
                    rs_bf16x8_to_f8(b[u]), rs_sr_u8_to_f8(a[u]), extra_mul, post_scale);
                if constexpr (kIsFinal) {
                    rs_sr_st_cs_u8(d8 + idx, rs_sr_f8_to_u8(r));
                } else {
                    rs_sr_st_l2_u8(d8 + idx, rs_sr_f8_to_u8(r));
                }
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + tid; idx < n_units; idx += static_cast<size_t>(kThreads)) {
            const float8 r = rs_f8_reduce<kMul, kApplyPost>(
                rs_bf16x8_to_f8(rs_sr_ld_cs_i4(s4 + idx)),
                rs_sr_u8_to_f8(rs_sr_ld_cs_u8(f8 + idx)),
                extra_mul, post_scale);
            if constexpr (kIsFinal) {
                rs_sr_st_cs_u8(d8 + idx, rs_sr_f8_to_u8(r));
            } else {
                rs_sr_st_l2_u8(d8 + idx, rs_sr_f8_to_u8(r));
            }
        }
    } else {
        const auto* s8 = reinterpret_cast<const rs_sr_u32x8*>(src_in);
        auto* d8 = reinterpret_cast<rs_sr_u32x8*>(dst_buf);
        auto* d4 = reinterpret_cast<int4*>(dst_buf);
        for (size_t base = warp_id * kWc + lane_id; base < main_n; base += kGc) {
            rs_sr_u32x8 a[kU], b[kU];
            #pragma unroll
            for (int u = 0; u < kU; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                a[u] = rs_sr_ld_cs_u8(f8 + idx);
                b[u] = rs_sr_ld_in_u8(s8 + idx);
            }
            #pragma unroll
            for (int u = 0; u < kU; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                const float8 r = rs_f8_reduce<kMul, kApplyPost>(
                    rs_sr_u8_to_f8(b[u]), rs_sr_u8_to_f8(a[u]), extra_mul, post_scale);
                if constexpr (kIsFinal && kOutIsBF16) {
                    rs_st_cs_i4(d4 + idx, rs_f8_to_bf16x8(r));
                } else if constexpr (kIsFinal) {
                    rs_sr_st_cs_u8(d8 + idx, rs_sr_f8_to_u8(r));
                } else {
                    rs_sr_st_l2_u8(d8 + idx, rs_sr_f8_to_u8(r));
                }
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + tid; idx < n_units; idx += static_cast<size_t>(kThreads)) {
            const float8 r = rs_f8_reduce<kMul, kApplyPost>(
                rs_sr_u8_to_f8(rs_sr_ld_in_u8(s8 + idx)),
                rs_sr_u8_to_f8(rs_sr_ld_cs_u8(f8 + idx)),
                extra_mul, post_scale);
            if constexpr (kIsFinal && kOutIsBF16) {
                rs_st_cs_i4(d4 + idx, rs_f8_to_bf16x8(r));
            } else if constexpr (kIsFinal) {
                rs_sr_st_cs_u8(d8 + idx, rs_sr_f8_to_u8(r));
            } else {
                rs_sr_st_l2_u8(d8 + idx, rs_sr_f8_to_u8(r));
            }
        }
    }
}

__device__ __forceinline__ uint64_t rs_sr_wait_ge(
    const uint64_t* ptr, uint64_t expect,
    int rank, int peer, int cuda_device_id, const char* desc, int hop, int round_n) {
    const uint64_t start_t = clock64();
    uint64_t val;
    while ((val = ld_acquire_sys_global(ptr)) < expect) {
        if (clock64() - start_t > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %d round %d %s hop=%d]: timeout waiting peer %d, %llu !>= %llu\n",
                   rank, cuda_device_id, static_cast<int>(blockIdx.x), round_n, desc, hop,
                   peer, static_cast<unsigned long long>(val), static_cast<unsigned long long>(expect));
            __trap();
        }
    }
    return val;
}

}  // namespace pace_rs

extern "C" __global__ void __launch_bounds__(pace_rs::kRsSimpleRingTotalThreads, 1)
pace_reduce_scatter_simple_ring(
    const float extra_mul,
    const float extra_post_mul,
    const void* in_ptr,
    const size_t per_rank_elems,
    void* out_ptr,
    void* gin_win_ptr,
    int* gmem_barrier,
    int round_n,
    int rank,
    int cuda_device_id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace pace_rs;
    using namespace pace_rs_cfg;

    static_assert(kNumNodes == 1 && kNumLocalRanks >= 2 && kNumRanks == kNumLocalRanks,
                  "RS Simple-Ring requires single-node kNumLocalRanks >= 2");
    static_assert(kNvlRing >= 1, "RS Simple-Ring requires kNvlRing >= 1");
    static_assert(kSimpleRingSliceKb == 64 || kSimpleRingSliceKb == 128 ||
                  kSimpleRingSliceKb == 256 || kSimpleRingSliceKb == 512,
                  "RS Simple-Ring slice size must be 64, 128, 256, or 512 KiB");
    static_assert(kSimpleRingSlicesPerChunk == 1 || kSimpleRingSlicesPerChunk == 2 || kSimpleRingSlicesPerChunk == 4,
                  "RS Simple-Ring slices_per_chunk must be 1, 2, or 4");

    constexpr bool kOutIsBF16 = (kOutMode == kOutModeCastBF16 || kOutMode == kOutModeAvgCastBF16);
    constexpr bool kNeedAvg = (kOutMode == kOutModeAvg || kOutMode == kOutModeAvgCastBF16);
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    constexpr size_t kUnitElems = kWireBF16 ? 16ULL : 8ULL;
    constexpr size_t kInElemBytes = kInIsBF16 ? 2ULL : 4ULL;
    constexpr size_t kWireElemBytes = kWireBF16 ? 2ULL : 4ULL;
    constexpr size_t kOutElemBytes = kOutIsBF16 ? 2ULL : 4ULL;
    constexpr size_t kInUnitBytes = kUnitElems * kInElemBytes;
    constexpr size_t kWireUnitBytes = kUnitElems * kWireElemBytes;
    constexpr size_t kOutUnitBytes = kUnitElems * kOutElemBytes;
    static_assert(kWireUnitBytes == 32ULL, "RS Simple-Ring wire unit must be 32B (v8.u32)");

    constexpr size_t kSliceBytes = static_cast<size_t>(kSimpleRingSliceKb) * 1024ULL;
    constexpr size_t kSliceUnits = kSliceBytes / kWireUnitBytes;
    constexpr size_t kChunkUnits = kSliceUnits * static_cast<size_t>(kSimpleRingSlicesPerChunk);
    constexpr size_t kWgStride = kUseWG ? static_cast<size_t>(kWG) : 1ULL;
    constexpr size_t kSmNvlBytes = kWgStride * static_cast<size_t>(kNvlRing) * kSlotBytes;
    constexpr int kSlots = (kSmNvlBytes >= 8ULL * kSliceBytes) ? 8 : 4;
    constexpr size_t kFifoTotalBytes = static_cast<size_t>(kSlots) * kSliceBytes;
    static_assert(kSmNvlBytes >= kFifoTotalBytes, "Per-SM NVL buffer must hold Simple-Ring FIFO slots");
    constexpr size_t kFifoBaseInSm = kSmNvlBytes - kFifoTotalBytes;
    constexpr uint64_t kLayoutTag =
        (static_cast<uint64_t>(kSliceBytes) << 4u) | static_cast<uint64_t>(kSlots);
    constexpr int kWorkers = kRsSimpleRingWorkers;
    constexpr int kTotalThreads = kRsSimpleRingTotalThreads;
    constexpr bool kPostWarp = kRsSimpleRingPostWarp;

    const int sm_id = static_cast<int>(blockIdx.x);
    const int num_sms = static_cast<int>(gridDim.x);
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const int local_rank = rank;

    const size_t total_units = per_rank_elems / kUnitElems;
    if (total_units == 0ULL) {
        return;
    }
    size_t sm_u_start = 0ULL, sm_u_end = 0ULL;
    get_work_range<size_t>(total_units, num_sms, sm_id, sm_u_start, sm_u_end);
    const size_t sm_units = sm_u_end - sm_u_start;
    if (sm_units == 0ULL) {
        return;
    }

    const bool ccw = kSimpleRingBidir && ((sm_id & 1) != 0);
    const int next_rank = ccw
                              ? ((local_rank == 0) ? (kNumLocalRanks - 1) : (local_rank - 1))
                              : ((local_rank == kNumLocalRanks - 1) ? 0 : (local_rank + 1));
    const int prev_rank = ccw
                              ? ((local_rank == kNumLocalRanks - 1) ? 0 : (local_rank + 1))
                              : ((local_rank == 0) ? (kNumLocalRanks - 1) : (local_rank - 1));

    RsSimpleRingSig* my_sig =
        rs_simple_ring_sig_ptr<kSimpleRingBidir>(local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id);
    RsSimpleRingSig* next_sig =
        rs_simple_ring_sig_ptr<kSimpleRingBidir>(next_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id);
    RsSimpleRingSig* prev_sig =
        rs_simple_ring_sig_ptr<kSimpleRingBidir>(prev_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id);

    const uint64_t init_step = __ldg(&my_sig->local_step);
    uint64_t send_step = init_step;
    uint64_t recv_step = init_step;

    if constexpr (kPostWarp) {
        if (tid < static_cast<size_t>(kWorkers)) {
            const uint64_t prev_stride = ld_acquire_sys_global(&my_sig->last_stride);
            uint64_t cached_head = init_step;
            uint64_t cached_tail = 0ULL;

            if (prev_stride != 0ULL && prev_stride != kLayoutTag && init_step > 0ULL) {
                if (tid == 1ULL) {
                    cached_tail = rs_sr_wait_ge(
                        &my_sig->tail, init_step, rank, next_rank, cuda_device_id, "sr_stride", 0, round_n);
                }
            }

            const size_t sm_fifo_off = static_cast<size_t>(sm_id) * kSmNvlBytes + kFifoBaseInSm;
            uint8_t* my_fifo = reinterpret_cast<uint8_t*>(gin_win_ptr) + sm_fifo_off;
            uint8_t* next_fifo = rs_peer_data_ptr(next_rank, local_rank, gmem_barrier, gin_win_ptr, my_fifo);

            const auto* in_base = reinterpret_cast<const uint8_t*>(in_ptr);
            auto* out_base = reinterpret_cast<uint8_t*>(out_ptr);
            const size_t in_rank_stride = per_rank_elems * kInElemBytes;
            const float inv_num_ranks = kNeedAvg ? (1.0f / static_cast<float>(kNumRanks)) : 1.0f;
            const float post_scale = (kNeedAvg ? inv_num_ranks : 1.0f) * (kMul ? extra_post_mul : 1.0f);

            for (size_t c_off = 0ULL; c_off < sm_units; c_off += kChunkUnits) {
                const size_t cur_chunk_units =
                    ((sm_units - c_off) < kChunkUnits) ? (sm_units - c_off) : kChunkUnits;

                // Step j = 0: send in_buf[target_0] -> next_fifo
                {
                    const int target_0 = ccw
                                             ? ((local_rank + 1) % kNumLocalRanks)
                                             : ((local_rank + kNumLocalRanks - 1) % kNumLocalRanks);
                    const uint8_t* src_rank = in_base + static_cast<size_t>(target_0) * in_rank_stride;
                    for (int s = 0; s < kSimpleRingSlicesPerChunk; ++s) {
                        const size_t s_rel = static_cast<size_t>(s) * kSliceUnits;
                        if (s_rel >= cur_chunk_units) break;
                        const size_t s_units =
                            ((cur_chunk_units - s_rel) < kSliceUnits) ? (cur_chunk_units - s_rel) : kSliceUnits;
                        const size_t s_u_off = sm_u_start + c_off + s_rel;

                        if (tid == 1ULL) {
                            if (send_step >= static_cast<uint64_t>(kSlots) &&
                                cached_tail + static_cast<uint64_t>(kSlots) <= send_step) {
                                const uint64_t need_tail =
                                    send_step + 1ULL - static_cast<uint64_t>(kSlots);
                                cached_tail = rs_sr_wait_ge(
                                    &my_sig->tail, need_tail, rank, next_rank, cuda_device_id, "sr_tail0", 0, round_n);
                            }
                        }
                        rs_sr_sub_barrier<kWorkers>();

                        const size_t wslot = static_cast<size_t>(send_step & static_cast<uint64_t>(kSlots - 1));
                        rs_sr_send_slice<kInIsBF16, kWireBF16, kMul, kWorkers, kRsSimpleRingUnroll>(
                            src_rank + s_u_off * kInUnitBytes,
                            next_fifo + wslot * kSliceBytes,
                            s_units, extra_mul, tid);

                        ++send_step;
                        rs_sr_full_barrier<kTotalThreads>();
                    }
                }

                // Steps j = 1 .. N - 2: recvReduceSend
                for (int j = 1; j < kNumLocalRanks - 1; ++j) {
                    const int target_j = ccw
                                             ? ((local_rank + 1 + j) % kNumLocalRanks)
                                             : ((local_rank + 2 * kNumLocalRanks - 1 - j) % kNumLocalRanks);
                    const uint8_t* src_rank = in_base + static_cast<size_t>(target_j) * in_rank_stride;
                    for (int s = 0; s < kSimpleRingSlicesPerChunk; ++s) {
                        const size_t s_rel = static_cast<size_t>(s) * kSliceUnits;
                        if (s_rel >= cur_chunk_units) break;
                        const size_t s_units =
                            ((cur_chunk_units - s_rel) < kSliceUnits) ? (cur_chunk_units - s_rel) : kSliceUnits;
                        const size_t s_u_off = sm_u_start + c_off + s_rel;

                        if (tid == 0ULL) {
                            const uint64_t need_head = recv_step + 1ULL;
                            if (cached_head < need_head) {
                                cached_head = rs_sr_wait_ge(
                                    &my_sig->head, need_head, rank, prev_rank, cuda_device_id, "sr_head", j, round_n);
                            }
                        } else if (tid == 1ULL) {
                            if (send_step >= static_cast<uint64_t>(kSlots) &&
                                cached_tail + static_cast<uint64_t>(kSlots) <= send_step) {
                                const uint64_t need_tail =
                                    send_step + 1ULL - static_cast<uint64_t>(kSlots);
                                cached_tail = rs_sr_wait_ge(
                                    &my_sig->tail, need_tail, rank, next_rank, cuda_device_id, "sr_tail", j, round_n);
                            }
                        }
                        rs_sr_sub_barrier<kWorkers>();

                        const size_t rslot = static_cast<size_t>(recv_step & static_cast<uint64_t>(kSlots - 1));
                        const size_t wslot = static_cast<size_t>(send_step & static_cast<uint64_t>(kSlots - 1));
                        rs_sr_reduce_slice<
                            kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, false,
                            kWorkers, kRsSimpleRingUnroll>(
                            src_rank + s_u_off * kInUnitBytes,
                            my_fifo + rslot * kSliceBytes,
                            next_fifo + wslot * kSliceBytes,
                            s_units, extra_mul, post_scale, tid);

                        ++send_step;
                        ++recv_step;
                        rs_sr_full_barrier<kTotalThreads>();
                    }
                }

                // Step j = N - 1: recvReduceCopy -> out_buf
                {
                    const uint8_t* src_rank = in_base + static_cast<size_t>(local_rank) * in_rank_stride;
                    for (int s = 0; s < kSimpleRingSlicesPerChunk; ++s) {
                        const size_t s_rel = static_cast<size_t>(s) * kSliceUnits;
                        if (s_rel >= cur_chunk_units) break;
                        const size_t s_units =
                            ((cur_chunk_units - s_rel) < kSliceUnits) ? (cur_chunk_units - s_rel) : kSliceUnits;
                        const size_t s_u_off = sm_u_start + c_off + s_rel;

                        if (tid == 0ULL) {
                            const uint64_t need_head = recv_step + 1ULL;
                            if (cached_head < need_head) {
                                cached_head = rs_sr_wait_ge(
                                    &my_sig->head, need_head, rank, prev_rank, cuda_device_id, "sr_head_f",
                                    kNumLocalRanks - 1, round_n);
                            }
                        }
                        rs_sr_sub_barrier<kWorkers>();

                        const size_t rslot = static_cast<size_t>(recv_step & static_cast<uint64_t>(kSlots - 1));
                        rs_sr_reduce_slice<
                            kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, true,
                            kWorkers, kRsSimpleRingUnroll>(
                            src_rank + s_u_off * kInUnitBytes,
                            my_fifo + rslot * kSliceBytes,
                            out_base + s_u_off * kOutUnitBytes,
                            s_units, extra_mul, post_scale, tid);

                        ++recv_step;
                        rs_sr_full_barrier<kTotalThreads>();
                    }
                }
            }
        } else {
            for (size_t c_off = 0ULL; c_off < sm_units; c_off += kChunkUnits) {
                const size_t cur_chunk_units =
                    ((sm_units - c_off) < kChunkUnits) ? (sm_units - c_off) : kChunkUnits;

                for (int s = 0; s < kSimpleRingSlicesPerChunk; ++s) {
                    const size_t s_rel = static_cast<size_t>(s) * kSliceUnits;
                    if (s_rel >= cur_chunk_units) break;
                    ++send_step;
                    rs_sr_full_barrier<kTotalThreads>();
                    if (tid == static_cast<size_t>(kWorkers)) {
                        rs_fence_release_sys();
                        rs_st_relaxed_sys_global(&next_sig->head, send_step);
                    }
                }

                for (int j = 1; j < kNumLocalRanks - 1; ++j) {
                    for (int s = 0; s < kSimpleRingSlicesPerChunk; ++s) {
                        const size_t s_rel = static_cast<size_t>(s) * kSliceUnits;
                        if (s_rel >= cur_chunk_units) break;
                        ++send_step;
                        ++recv_step;
                        rs_sr_full_barrier<kTotalThreads>();
                        if (tid == static_cast<size_t>(kWorkers)) {
                            rs_fence_release_sys();
                            rs_st_relaxed_sys_global(&next_sig->head, send_step);
                            rs_st_relaxed_sys_global(&prev_sig->tail, recv_step);
                        }
                    }
                }

                for (int s = 0; s < kSimpleRingSlicesPerChunk; ++s) {
                    const size_t s_rel = static_cast<size_t>(s) * kSliceUnits;
                    if (s_rel >= cur_chunk_units) break;
                    ++recv_step;
                    rs_sr_full_barrier<kTotalThreads>();
                    if (tid == static_cast<size_t>(kWorkers)) {
                        st_release_sys_global(&prev_sig->tail, recv_step);
                    }
                }
            }
        }
        rs_sr_full_barrier<kTotalThreads>();
    } else {
        const size_t sm_fifo_off = static_cast<size_t>(sm_id) * kSmNvlBytes + kFifoBaseInSm;
        uint8_t* my_fifo = reinterpret_cast<uint8_t*>(gin_win_ptr) + sm_fifo_off;
        uint8_t* next_fifo = rs_peer_data_ptr(next_rank, local_rank, gmem_barrier, gin_win_ptr, my_fifo);

        const uint64_t prev_stride = ld_acquire_sys_global(&my_sig->last_stride);
        uint64_t cached_head = init_step;
        uint64_t cached_tail = 0ULL;

        if (prev_stride != 0ULL && prev_stride != kLayoutTag && init_step > 0ULL) {
            if (tid == 0ULL) {
                cached_tail = rs_sr_wait_ge(
                    &my_sig->tail, init_step, rank, next_rank, cuda_device_id, "sr_stride", 0, round_n);
            }
        }

        const auto* in_base = reinterpret_cast<const uint8_t*>(in_ptr);
        auto* out_base = reinterpret_cast<uint8_t*>(out_ptr);
        const size_t in_rank_stride = per_rank_elems * kInElemBytes;
        const float inv_num_ranks = kNeedAvg ? (1.0f / static_cast<float>(kNumRanks)) : 1.0f;
        const float post_scale = (kNeedAvg ? inv_num_ranks : 1.0f) * (kMul ? extra_post_mul : 1.0f);

        for (size_t c_off = 0ULL; c_off < sm_units; c_off += kChunkUnits) {
            const size_t cur_chunk_units =
                ((sm_units - c_off) < kChunkUnits) ? (sm_units - c_off) : kChunkUnits;

            // Step j = 0: send in_buf[target_0] -> next_fifo
            {
                const int target_0 = ccw
                                         ? ((local_rank + 1) % kNumLocalRanks)
                                         : ((local_rank + kNumLocalRanks - 1) % kNumLocalRanks);
                const uint8_t* src_rank = in_base + static_cast<size_t>(target_0) * in_rank_stride;
                for (int s = 0; s < kSimpleRingSlicesPerChunk; ++s) {
                    const size_t s_rel = static_cast<size_t>(s) * kSliceUnits;
                    if (s_rel >= cur_chunk_units) break;
                    const size_t s_units =
                        ((cur_chunk_units - s_rel) < kSliceUnits) ? (cur_chunk_units - s_rel) : kSliceUnits;
                    const size_t s_u_off = sm_u_start + c_off + s_rel;

                    if (tid == 0ULL) {
                        if (send_step >= static_cast<uint64_t>(kSlots) &&
                            cached_tail + static_cast<uint64_t>(kSlots) <= send_step) {
                            const uint64_t need_tail =
                                send_step + 1ULL - static_cast<uint64_t>(kSlots);
                            cached_tail = rs_sr_wait_ge(
                                &my_sig->tail, need_tail, rank, next_rank, cuda_device_id, "sr_tail0", 0, round_n);
                        }
                    }
                    __syncthreads();

                    const size_t wslot = static_cast<size_t>(send_step & static_cast<uint64_t>(kSlots - 1));
                    rs_sr_send_slice<kInIsBF16, kWireBF16, kMul, kWorkers, kRsSimpleRingUnroll>(
                        src_rank + s_u_off * kInUnitBytes,
                        next_fifo + wslot * kSliceBytes,
                        s_units, extra_mul, tid);

                    __syncthreads();
                    ++send_step;
                    if (tid == 0ULL) {
                        st_release_sys_global(&next_sig->head, send_step);
                    }
                }
            }

            // Steps j = 1 .. N - 2: recvReduceSend
            for (int j = 1; j < kNumLocalRanks - 1; ++j) {
                const int target_j = ccw
                                         ? ((local_rank + 1 + j) % kNumLocalRanks)
                                         : ((local_rank + 2 * kNumLocalRanks - 1 - j) % kNumLocalRanks);
                const uint8_t* src_rank = in_base + static_cast<size_t>(target_j) * in_rank_stride;
                for (int s = 0; s < kSimpleRingSlicesPerChunk; ++s) {
                    const size_t s_rel = static_cast<size_t>(s) * kSliceUnits;
                    if (s_rel >= cur_chunk_units) break;
                    const size_t s_units =
                        ((cur_chunk_units - s_rel) < kSliceUnits) ? (cur_chunk_units - s_rel) : kSliceUnits;
                    const size_t s_u_off = sm_u_start + c_off + s_rel;

                    if (tid == 0ULL) {
                        const uint64_t need_head = recv_step + 1ULL;
                        if (cached_head < need_head) {
                            cached_head = rs_sr_wait_ge(
                                &my_sig->head, need_head, rank, prev_rank, cuda_device_id, "sr_head", j, round_n);
                        }
                        if (send_step >= static_cast<uint64_t>(kSlots) &&
                            cached_tail + static_cast<uint64_t>(kSlots) <= send_step) {
                            const uint64_t need_tail =
                                send_step + 1ULL - static_cast<uint64_t>(kSlots);
                            cached_tail = rs_sr_wait_ge(
                                &my_sig->tail, need_tail, rank, next_rank, cuda_device_id, "sr_tail", j, round_n);
                        }
                    }
                    __syncthreads();

                    const size_t rslot = static_cast<size_t>(recv_step & static_cast<uint64_t>(kSlots - 1));
                    const size_t wslot = static_cast<size_t>(send_step & static_cast<uint64_t>(kSlots - 1));
                    rs_sr_reduce_slice<
                        kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, false,
                        kWorkers, kRsSimpleRingUnroll>(
                        src_rank + s_u_off * kInUnitBytes,
                        my_fifo + rslot * kSliceBytes,
                        next_fifo + wslot * kSliceBytes,
                        s_units, extra_mul, post_scale, tid);

                    __syncthreads();
                    ++send_step;
                    ++recv_step;
                    if (tid == 0ULL) {
                        rs_fence_release_sys();
                        rs_st_relaxed_sys_global(&next_sig->head, send_step);
                        rs_st_relaxed_sys_global(&prev_sig->tail, recv_step);
                    }
                }
            }

            // Step j = N - 1: recvReduceCopy -> out_buf
            {
                const uint8_t* src_rank = in_base + static_cast<size_t>(local_rank) * in_rank_stride;
                for (int s = 0; s < kSimpleRingSlicesPerChunk; ++s) {
                    const size_t s_rel = static_cast<size_t>(s) * kSliceUnits;
                    if (s_rel >= cur_chunk_units) break;
                    const size_t s_units =
                        ((cur_chunk_units - s_rel) < kSliceUnits) ? (cur_chunk_units - s_rel) : kSliceUnits;
                    const size_t s_u_off = sm_u_start + c_off + s_rel;

                    if (tid == 0ULL) {
                        const uint64_t need_head = recv_step + 1ULL;
                        if (cached_head < need_head) {
                            cached_head = rs_sr_wait_ge(
                                &my_sig->head, need_head, rank, prev_rank, cuda_device_id, "sr_head_f",
                                kNumLocalRanks - 1, round_n);
                        }
                    }
                    __syncthreads();

                    const size_t rslot = static_cast<size_t>(recv_step & static_cast<uint64_t>(kSlots - 1));
                    rs_sr_reduce_slice<
                        kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, true,
                        kWorkers, kRsSimpleRingUnroll>(
                        src_rank + s_u_off * kInUnitBytes,
                        my_fifo + rslot * kSliceBytes,
                        out_base + s_u_off * kOutUnitBytes,
                        s_units, extra_mul, post_scale, tid);

                    __syncthreads();
                    ++recv_step;
                    if (tid == 0ULL) {
                        st_release_sys_global(&prev_sig->tail, recv_step);
                    }
                }
            }
        }
    }

    if (tid == 0ULL) {
        if constexpr (!kSimpleRingNoExitWait) {
            if (send_step > init_step) {
                rs_sr_wait_ge(
                    &my_sig->tail, send_step, rank, next_rank, cuda_device_id, "sr_fin", 0, round_n);
            }
        }
        st_na_global(&my_sig->local_step, send_step);
        st_na_global(&my_sig->last_stride, kLayoutTag);
    }
#else
    (void)extra_mul;
    (void)extra_post_mul;
    (void)in_ptr;
    (void)per_rank_elems;
    (void)out_ptr;
    (void)gin_win_ptr;
    (void)gmem_barrier;
    (void)round_n;
    (void)rank;
    (void)cuda_device_id;
#endif
}
