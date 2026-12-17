#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include <pace_jit/comm.cuh>
#include <pace_jit/common.cuh>
#include <pace_jit/configs.cuh>
#include <pace_jit/math.cuh>
#include <pace_jit/mem.cuh>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define SG_F8_ARCH_SUPPORTED 1
#else
#define SG_F8_ARCH_SUPPORTED 0
#endif

#define SG_MAX_TENSORS 64

#ifndef PACE_SG_GIN_SIG_BASE
#define PACE_SG_GIN_SIG_BASE 0u
#endif

#define SG_DEBUG_RECORD_TS_AND_BATCH(batch) \
    do { \
        if (debug_buf != nullptr && blockIdx.x == 0 && threadIdx.x < 2) { \
            debug_buf[threadIdx.x] = threadIdx.x == 0 ? static_cast<uint64_t>(batch) : clock64(); \
        } \
    } while (0)

#define SG_DEBUG_RECORD_TS(index) \
    do { \
        if (debug_buf != nullptr && blockIdx.x == 0 && threadIdx.x == 0) { \
            debug_buf[index] = clock64(); \
        } \
    } while (0)

#define WG_BAR_SYNC(BAR_ID, N_THREADS) \
    do { \
        asm volatile("bar.sync %0, %1;" :: "r"(BAR_ID), "r"(N_THREADS) : "memory"); \
    } while (0)

namespace pace_sg {

__host__ __device__ __forceinline__ size_t sg_sig_base_offset(int num_local_ranks) {
    const size_t p2p_bytes = align_up(static_cast<size_t>(num_local_ranks) * sizeof(void*), static_cast<size_t>(128));
    return (p2p_bytes > 1024) ? p2p_bytes : 1024;
}

template <int kWords>
struct SgBitset {
    static_assert(kWords >= 1, "SgBitset requires at least 1 word");
    uint64_t words[kWords];

    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (int i = 0; i < kWords; ++i) {
            words[i] = 0ULL;
        }
    }

    __device__ __forceinline__ bool test(int idx) const {
        return (words[idx >> 6] & (1ULL << (idx & 63))) != 0ULL;
    }

    __device__ __forceinline__ void set(int idx) {
        words[idx >> 6] |= (1ULL << (idx & 63));
    }

    __device__ __forceinline__ bool any() const {
        uint64_t acc = 0ULL;
        #pragma unroll
        for (int i = 0; i < kWords; ++i) {
            acc |= words[i];
        }
        return acc != 0ULL;
    }

    __device__ __forceinline__ uint64_t low64() const {
        return words[0];
    }
};

__device__ __forceinline__ void sg_gin_lock(int* lock_ptr) {
    while (atomicCAS_block(lock_ptr, 0, 1) != 0) {}
    __threadfence_block();
}

__device__ __forceinline__ void sg_gin_unlock(int* lock_ptr) {
    __threadfence_block();
    atomicExch_block(lock_ptr, 0);
}

__device__ __forceinline__ uint64_t sg_strided_s0g1_offset(
    const uint64_t dst_rank, const uint64_t chunk_bytes, const uint64_t row_bytes,
    const uint64_t off, const uint64_t row_stride) {
    const uint64_t rb_mask = row_bytes - 1;
    if ((row_bytes & rb_mask) == 0) {
        const uint64_t rb_log2 = static_cast<uint64_t>(__ffsll(row_bytes) - 1);
        const uint64_t row = dst_rank * (chunk_bytes >> rb_log2) + (off >> rb_log2);
        return row * row_stride + (off & rb_mask);
    }
    const uint64_t row = dst_rank * (chunk_bytes / row_bytes) + off / row_bytes;
    return row * row_stride + off % row_bytes;
}

template <int kScatterDim = -1>
__device__ __forceinline__ uint64_t sg_general_3d_offset(
    const uint64_t dst_rank,
    const uint64_t in_Z,
    const uint64_t out_Z,
    const uint64_t local_byte,
    const uint64_t stride_s_bytes,
    const uint64_t stride_h_bytes,
    const uint64_t d_bytes,
    const int scatter_dim) {
    const int sdim = (kScatterDim >= 0) ? kScatterDim : scatter_dim;
    uint64_t s, h, d_byte;
    if (sdim == 0) {
        const uint64_t s_sub = in_Z / out_Z;
        const uint64_t s_local = local_byte / out_Z;
        const uint64_t rem_hd = local_byte - s_local * out_Z;
        s = dst_rank * s_sub + s_local;
        h = rem_hd / d_bytes;
        d_byte = rem_hd - h * d_bytes;
    } else {
        const uint64_t h_sub = in_Z / d_bytes;
        s = local_byte / in_Z;
        const uint64_t rem_hd = local_byte - s * in_Z;
        const uint64_t h_local = rem_hd / d_bytes;
        h = dst_rank * h_sub + h_local;
        d_byte = rem_hd - h_local * d_bytes;
    }
    return s * stride_s_bytes + h * stride_h_bytes + d_byte;
}

template <bool kFlat = false, bool kLogZ = false, int kScatterDim = -1, typename T = float4, bool kGeneralStridedH = false>
__device__ __forceinline__ T sg_unified_ld(
    const size_t& nargs,
    const uint64_t* cached_args,
    const int* prefix_f4,
    const int* tensor_f4,
    const int& dst_rank,
    const int& num_ranks,
    const int& f4idx,
    int& t,
    int& cache_bound,
    int& cache_lowerbound,
    uint64_t& cache_Z,
    uint64_t& cache_Z_log2,
    uint64_t& cache_Z_mask,
    uint64_t& cache_ptr,
    uint64_t& cache_row_stride,
    uint64_t& cache_row_bytes,
    const int scatter_dim,
    uint64_t& cache_h_stride,
    const uint64_t d_bytes) {
    (void)tensor_f4;
    if (t == -1) {
        t = nargs == 1 ? 0 : bound<false>(prefix_f4, static_cast<int>(nargs), f4idx) + 1;
        cache_bound = prefix_f4[t];
        cache_lowerbound = (t > 0) ? prefix_f4[t - 1] : 0;
        cache_Z = cached_args[t * 8 + 3];
        if constexpr (kLogZ) {
            cache_Z_log2 = static_cast<uint64_t>(__ffsll(cache_Z) - 1);
            cache_Z_mask = cache_Z - 1;
        }
        cache_ptr = cached_args[t * 8];
        cache_row_stride = cached_args[t * 8 + 2];
        cache_row_bytes = cached_args[t * 8 + 7];
        if constexpr (kGeneralStridedH) {
            cache_h_stride = cached_args[t * 8 + 6];
        }
    } else {
        while (f4idx >= cache_bound) {
            t += 1;
            cache_lowerbound = cache_bound;
            cache_bound = prefix_f4[t];
            cache_Z = cached_args[t * 8 + 3];
            if constexpr (kLogZ) {
                cache_Z_log2 = static_cast<uint64_t>(__ffsll(cache_Z) - 1);
                cache_Z_mask = cache_Z - 1;
            }
            cache_ptr = cached_args[t * 8];
            cache_row_stride = cached_args[t * 8 + 2];
            cache_row_bytes = cached_args[t * 8 + 7];
            if constexpr (kGeneralStridedH) {
                cache_h_stride = cached_args[t * 8 + 6];
            }
        }
    }
    const int sdim = (kScatterDim >= 0) ? kScatterDim : scatter_dim;
    const int local_f4 = f4idx - cache_lowerbound;
    const float4* f4_base;
    if constexpr (kGeneralStridedH) {
        const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
        f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                  sg_general_3d_offset<kScatterDim>(
                      dst_rank, cache_Z, cache_row_bytes, local_byte,
                      cache_row_stride, cache_h_stride, d_bytes, scatter_dim) /
                      sizeof(float4);
    } else if constexpr (kFlat) {
        if (sdim == 0 && cache_row_stride != cache_row_bytes) {
            const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      sg_strided_s0g1_offset(dst_rank, cache_Z, cache_row_bytes, local_byte, cache_row_stride) /
                          sizeof(float4);
        } else {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      dst_rank * static_cast<uint64_t>(cache_Z) / sizeof(float4) + local_f4;
        }
    } else {
        const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
        uint64_t x_coord, z_byte;
        if constexpr (kLogZ) {
            x_coord = local_byte >> cache_Z_log2;
            z_byte = local_byte & cache_Z_mask;
        } else {
            x_coord = local_byte / cache_Z;
            z_byte = local_byte - x_coord * cache_Z;
        }
        if (sdim == 1) {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      (x_coord * cache_row_stride + static_cast<uint64_t>(dst_rank) * cache_Z + z_byte) /
                          sizeof(float4);
        } else if (cache_row_stride == cache_row_bytes) {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      (static_cast<uint64_t>(dst_rank) * cache_Z + z_byte) / sizeof(float4);
        } else {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      sg_strided_s0g1_offset(dst_rank, cache_Z, cache_row_bytes, z_byte, cache_row_stride) /
                          sizeof(float4);
        }
    }
    if constexpr (std::is_same_v<T, float8>) {
        return ld_nc_global(reinterpret_cast<const float8*>(f4_base));
    } else {
        return ld_nc_global(f4_base);
    }
}

template <bool kFlat = false, bool kLogZ = false, typename T = float4>
__device__ __forceinline__ void sg_unified_st(
    const size_t& nargs,
    const uint64_t* cached_args,
    const int* prefix_f4,
    const int* tensor_f4,
    const int& dst_rank,
    const int& num_ranks,
    const int& f4idx,
    int& t,
    int& cache_bound,
    int& cache_lowerbound,
    uint64_t& cache_Z,
    uint64_t& cache_Z_log2,
    uint64_t& cache_Z_mask,
    uint64_t& cache_ptr,
    const T& f4_value) {
    (void)tensor_f4;
    if (t == -1) {
        t = nargs == 1 ? 0 : (bound<false>(prefix_f4, static_cast<int>(nargs), f4idx) + 1);
        cache_bound = prefix_f4[t];
        cache_lowerbound = (t > 0) ? prefix_f4[t - 1] : 0;
        cache_Z = cached_args[t * 8 + 7];
        if constexpr (kLogZ) {
            cache_Z_log2 = static_cast<uint64_t>(__ffsll(cache_Z) - 1);
            cache_Z_mask = cache_Z - 1;
        }
        cache_ptr = cached_args[t * 8 + 4];
    } else {
        while (f4idx >= cache_bound) {
            t += 1;
            cache_lowerbound = cache_bound;
            cache_bound = prefix_f4[t];
            cache_Z = cached_args[t * 8 + 7];
            if constexpr (kLogZ) {
                cache_Z_log2 = static_cast<uint64_t>(__ffsll(cache_Z) - 1);
                cache_Z_mask = cache_Z - 1;
            }
            cache_ptr = cached_args[t * 8 + 4];
        }
    }
    const int local_f4 = f4idx - cache_lowerbound;
    float4* f4_base;
    if constexpr (kFlat) {
        f4_base = reinterpret_cast<float4*>(cache_ptr) +
                  dst_rank * static_cast<uint64_t>(cache_Z) / sizeof(float4) + local_f4;
    } else {
        const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
        uint64_t x_coord, z_byte;
        if constexpr (kLogZ) {
            x_coord = local_byte >> cache_Z_log2;
            z_byte = local_byte & cache_Z_mask;
        } else {
            x_coord = local_byte / cache_Z;
            z_byte = local_byte - x_coord * cache_Z;
        }
        f4_base = reinterpret_cast<float4*>(cache_ptr) +
                  (x_coord * num_ranks * cache_Z + static_cast<uint64_t>(dst_rank) * cache_Z + z_byte) /
                      sizeof(float4);
    }
    if constexpr (std::is_same_v<T, float8>) {
        st_na_global(reinterpret_cast<float8*>(f4_base), f4_value);
    } else {
        st_na_global(f4_base, f4_value);
    }
}

template <bool kFlat = false, bool kLogZ = false, int kScatterDim = -1, typename T = float4, bool kGeneralStridedH = false>
__device__ __forceinline__ T sg_direct_ld(
    const uint64_t cache_ptr,
    const uint64_t cache_Z,
    const uint64_t cache_Z_log2,
    const uint64_t cache_Z_mask,
    const int tensor_lb,
    const int& dst_rank,
    const int& num_ranks,
    const int& f4idx,
    const uint64_t row_stride,
    const uint64_t row_bytes,
    const int scatter_dim,
    const uint64_t h_stride = 0,
    const uint64_t d_bytes = 0) {
    (void)num_ranks;
    const int sdim = (kScatterDim >= 0) ? kScatterDim : scatter_dim;
    const int local_f4 = f4idx - tensor_lb;
    const float4* f4_base;
    if constexpr (kGeneralStridedH) {
        const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
        f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                  sg_general_3d_offset<kScatterDim>(
                      dst_rank, cache_Z, row_bytes, local_byte,
                      row_stride, h_stride, d_bytes, scatter_dim) /
                      sizeof(float4);
    } else if constexpr (kFlat) {
        if (sdim == 0 && row_stride != row_bytes) {
            const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      sg_strided_s0g1_offset(dst_rank, cache_Z, row_bytes, local_byte, row_stride) /
                          sizeof(float4);
        } else {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      dst_rank * static_cast<uint64_t>(cache_Z) / sizeof(float4) + local_f4;
        }
    } else {
        const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
        uint64_t x_coord, z_byte;
        if constexpr (kLogZ) {
            x_coord = local_byte >> cache_Z_log2;
            z_byte = local_byte & cache_Z_mask;
        } else {
            x_coord = local_byte / cache_Z;
            z_byte = local_byte - x_coord * cache_Z;
        }
        if (sdim == 1) {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      (x_coord * row_stride + static_cast<uint64_t>(dst_rank) * cache_Z + z_byte) /
                          sizeof(float4);
        } else if (row_stride == row_bytes) {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      (static_cast<uint64_t>(dst_rank) * cache_Z + z_byte) / sizeof(float4);
        } else {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      sg_strided_s0g1_offset(dst_rank, cache_Z, row_bytes, z_byte, row_stride) /
                          sizeof(float4);
        }
    }
    if constexpr (std::is_same_v<T, float8>) {
        return ld_nc_global(reinterpret_cast<const float8*>(f4_base));
    } else {
        return ld_nc_global(f4_base);
    }
}

template <bool kFlat = false, bool kLogZ = false, typename T = float4>
__device__ __forceinline__ void sg_direct_st(
    const uint64_t cache_ptr,
    const uint64_t cache_Z,
    const uint64_t cache_Z_log2,
    const uint64_t cache_Z_mask,
    const int tensor_lb,
    const int& dst_rank,
    const int& num_ranks,
    const int& f4idx,
    const T& f4_value) {
    const int local_f4 = f4idx - tensor_lb;
    float4* f4_base;
    if constexpr (kFlat) {
        f4_base = reinterpret_cast<float4*>(cache_ptr) +
                  dst_rank * static_cast<uint64_t>(cache_Z) / sizeof(float4) + local_f4;
    } else {
        const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
        uint64_t x_coord, z_byte;
        if constexpr (kLogZ) {
            x_coord = local_byte >> cache_Z_log2;
            z_byte = local_byte & cache_Z_mask;
        } else {
            x_coord = local_byte / cache_Z;
            z_byte = local_byte - x_coord * cache_Z;
        }
        f4_base = reinterpret_cast<float4*>(cache_ptr) +
                  (x_coord * num_ranks * cache_Z + static_cast<uint64_t>(dst_rank) * cache_Z + z_byte) /
                      sizeof(float4);
    }
    if constexpr (std::is_same_v<T, float8>) {
        st_na_global(reinterpret_cast<float8*>(f4_base), f4_value);
    } else {
        st_na_global(f4_base, f4_value);
    }
}

struct alignas(32) sg_u32x8 {
    uint32_t a, b, c, d, e, f, g, h;
};

__device__ __forceinline__ sg_u32x8 sg_ld_nc_u8(const sg_u32x8* ptr) {
    sg_u32x8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        LD_NC_FUNC ".v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d),
          "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h)
        : "l"(ptr));
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    asm volatile(
        LD_NC_FUNC ".v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d)
        : "l"(p4));
    asm volatile(
        LD_NC_FUNC ".v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h)
        : "l"(p4 + 1));
#endif
    return v;
}

__device__ __forceinline__ sg_u32x8 sg_ld_cs_u8(const sg_u32x8* ptr) {
    sg_u32x8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "ld.global.cs.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d),
          "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h)
        : "l"(ptr));
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d)
        : "l"(p4));
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h)
        : "l"(p4 + 1));
#endif
    return v;
}

template <bool kStreamLd>
__device__ __forceinline__ sg_u32x8 sg_ld_u8(const sg_u32x8* ptr) {
    if constexpr (kStreamLd) {
        return sg_ld_cs_u8(ptr);
    } else {
        return sg_ld_nc_u8(ptr);
    }
}

__device__ __forceinline__ void sg_st_cs_u8(sg_u32x8* ptr, const sg_u32x8& v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "st.global.cs.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "l"(ptr), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d),
           "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
#else
    uint4* p4 = reinterpret_cast<uint4*>(ptr);
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(p4), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d));
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(p4 + 1), "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
#endif
}

__device__ __forceinline__ void sg_st_l2_u8(sg_u32x8* ptr, const sg_u32x8& v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        ST_NA_FUNC ".v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "l"(ptr), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d),
           "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
#else
    uint4* p4 = reinterpret_cast<uint4*>(ptr);
    asm volatile(
        ST_NA_FUNC ".v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(p4), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d));
    asm volatile(
        ST_NA_FUNC ".v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(p4 + 1), "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
#endif
}

template <bool kL2Hot>
__device__ __forceinline__ void sg_st_stage_u8(sg_u32x8* ptr, const sg_u32x8& v) {
    if constexpr (kL2Hot) {
        sg_st_l2_u8(ptr, v);
    } else {
        sg_st_cs_u8(ptr, v);
    }
}

__device__ __forceinline__ int sg_pow2_shift(size_t val) {
    if (val == 0 || (val & (val - 1)) != 0) {
        return -1;
    }
    return __ffsll(static_cast<long long>(val)) - 1;
}

template <int kUF, bool kL2Hot, int kGroupSize, bool kStreamLd = false>
__device__ __forceinline__ void sg_v8_copy_1d(
    int tid, sg_u32x8* dst, const sg_u32x8* src, size_t n_vecs) {
    constexpr size_t kStep = static_cast<size_t>(kGroupSize) * static_cast<size_t>(kUF);
    const size_t main_end = (n_vecs / kStep) * kStep;
    sg_u32x8 vals[kUF];
    for (size_t i = static_cast<size_t>(tid); i < main_end; i += kStep) {
        #pragma unroll
        for (int j = 0; j < kUF; ++j) {
            vals[j] = sg_ld_u8<kStreamLd>(src + i + static_cast<size_t>(j) * kGroupSize);
        }
        #pragma unroll
        for (int j = 0; j < kUF; ++j) {
            sg_st_stage_u8<kL2Hot>(dst + i + static_cast<size_t>(j) * kGroupSize, vals[j]);
        }
    }
    const size_t tail_base = main_end + static_cast<size_t>(tid);
    #pragma unroll
    for (int j = 0; j < kUF; ++j) {
        const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
        if (idx < n_vecs) {
            vals[j] = sg_ld_u8<kStreamLd>(src + idx);
        }
    }
    #pragma unroll
    for (int j = 0; j < kUF; ++j) {
        const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
        if (idx < n_vecs) {
            sg_st_stage_u8<kL2Hot>(dst + idx, vals[j]);
        }
    }
}

template <int kInMode, int kScatterDim, int kUF, bool kL2Hot, int kGroupSize, bool kStreamLd = false>
__device__ __forceinline__ void sg_v8_pack_in(
    int tid,
    uint8_t* dst_bytes,
    const uint8_t* in_ptr,
    int dst_rank,
    size_t u0,
    size_t nu,
    size_t total_sh,
    size_t S_chunk,
    size_t H_chunk,
    size_t in_D_bytes,
    size_t in_stride_s,
    size_t in_stride_h,
    size_t d_vecs,
    int d_vecs_shift,
    size_t row_vecs,
    int row_vecs_shift,
    int h_shift) {
    sg_u32x8* dst = reinterpret_cast<sg_u32x8*>(dst_bytes);
    const size_t n_vecs = nu * d_vecs;
    if constexpr (kInMode == 0) {
        (void)S_chunk; (void)H_chunk; (void)in_stride_s; (void)in_stride_h;
        (void)d_vecs_shift; (void)row_vecs; (void)row_vecs_shift; (void)h_shift;
        const sg_u32x8* src = reinterpret_cast<const sg_u32x8*>(
            in_ptr + (static_cast<size_t>(dst_rank) * total_sh + u0) * in_D_bytes);
        sg_v8_copy_1d<kUF, kL2Hot, kGroupSize, kStreamLd>(tid, dst, src, n_vecs);
    } else if constexpr (kInMode == 1) {
        (void)total_sh; (void)in_stride_h; (void)d_vecs_shift; (void)h_shift;
        const size_t row_bytes = H_chunk * in_D_bytes;
        const uint8_t* peer_base = (kScatterDim == 0)
            ? (in_ptr + static_cast<size_t>(dst_rank) * S_chunk * in_stride_s)
            : (in_ptr + static_cast<size_t>(dst_rank) * row_bytes);
        const size_t base_v = u0 * d_vecs;
        const size_t rv_mask = (row_vecs_shift >= 0) ? ((static_cast<size_t>(1) << row_vecs_shift) - 1) : 0;
        auto load_at = [&](size_t idx) -> sg_u32x8 {
            const size_t v_abs = base_v + idx;
            const size_t s = (row_vecs_shift >= 0) ? (v_abs >> row_vecs_shift) : (v_abs / row_vecs);
            const size_t col_v = (row_vecs_shift >= 0) ? (v_abs & rv_mask) : (v_abs - s * row_vecs);
            return sg_ld_u8<kStreamLd>(reinterpret_cast<const sg_u32x8*>(peer_base + s * in_stride_s) + col_v);
        };
        constexpr size_t kStep = static_cast<size_t>(kGroupSize) * static_cast<size_t>(kUF);
        const size_t main_end = (n_vecs / kStep) * kStep;
        sg_u32x8 vals[kUF];
        for (size_t i = static_cast<size_t>(tid); i < main_end; i += kStep) {
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                vals[j] = load_at(i + static_cast<size_t>(j) * kGroupSize);
            }
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                sg_st_stage_u8<kL2Hot>(dst + i + static_cast<size_t>(j) * kGroupSize, vals[j]);
            }
        }
        const size_t tail_base = main_end + static_cast<size_t>(tid);
        #pragma unroll
        for (int j = 0; j < kUF; ++j) {
            const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
            if (idx < n_vecs) vals[j] = load_at(idx);
        }
        #pragma unroll
        for (int j = 0; j < kUF; ++j) {
            const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
            if (idx < n_vecs) sg_st_stage_u8<kL2Hot>(dst + idx, vals[j]);
        }
    } else {
        (void)total_sh; (void)in_D_bytes; (void)row_vecs; (void)row_vecs_shift;
        const uint8_t* peer_base = (kScatterDim == 0)
            ? (in_ptr + static_cast<size_t>(dst_rank) * S_chunk * in_stride_s)
            : (in_ptr + static_cast<size_t>(dst_rank) * H_chunk * in_stride_h);
        const size_t dv_mask = (d_vecs_shift >= 0) ? ((static_cast<size_t>(1) << d_vecs_shift) - 1) : 0;
        constexpr size_t kStep = static_cast<size_t>(kGroupSize) * static_cast<size_t>(kUF);
        const size_t main_end = (n_vecs / kStep) * kStep;
        sg_u32x8 vals[kUF];
        if (H_chunk == 1 && d_vecs_shift >= 0 && (static_cast<size_t>(kGroupSize) & dv_mask) == 0) {
            const size_t d_v = static_cast<size_t>(tid) & dv_mask;
            const size_t s_step = static_cast<size_t>(kGroupSize) >> d_vecs_shift;
            const size_t ptr_step = s_step * in_stride_s;
            const uint8_t* row_ptr = peer_base +
                                     (u0 + (static_cast<size_t>(tid) >> d_vecs_shift)) * in_stride_s +
                                     d_v * sizeof(sg_u32x8);
            for (size_t i = static_cast<size_t>(tid); i < main_end; i += kStep) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    vals[j] = sg_ld_u8<kStreamLd>(
                        reinterpret_cast<const sg_u32x8*>(row_ptr + static_cast<size_t>(j) * ptr_step));
                }
                row_ptr += static_cast<size_t>(kUF) * ptr_step;
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    sg_st_stage_u8<kL2Hot>(dst + i + static_cast<size_t>(j) * kGroupSize, vals[j]);
                }
            }
            const size_t tail_base = main_end + static_cast<size_t>(tid);
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
                if (idx < n_vecs) {
                    vals[j] = sg_ld_u8<kStreamLd>(
                        reinterpret_cast<const sg_u32x8*>(row_ptr + static_cast<size_t>(j) * ptr_step));
                }
            }
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
                if (idx < n_vecs) sg_st_stage_u8<kL2Hot>(dst + idx, vals[j]);
            }
            return;
        }
        const size_t h_mask = (h_shift >= 0) ? ((static_cast<size_t>(1) << h_shift) - 1) : 0;
        auto load_at = [&](size_t idx) -> sg_u32x8 {
            const size_t u_off = (d_vecs_shift >= 0) ? (idx >> d_vecs_shift) : (idx / d_vecs);
            const size_t d_v = (d_vecs_shift >= 0) ? (idx & dv_mask) : (idx - u_off * d_vecs);
            const size_t u = u0 + u_off;
            size_t s, h;
            if (H_chunk == 1) {
                s = u;
                h = 0;
            } else if (h_shift >= 0) {
                s = u >> h_shift;
                h = u & h_mask;
            } else {
                s = u / H_chunk;
                h = u - s * H_chunk;
            }
            return sg_ld_u8<kStreamLd>(
                reinterpret_cast<const sg_u32x8*>(peer_base + s * in_stride_s + h * in_stride_h) + d_v);
        };
        for (size_t i = static_cast<size_t>(tid); i < main_end; i += kStep) {
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                vals[j] = load_at(i + static_cast<size_t>(j) * kGroupSize);
            }
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                sg_st_stage_u8<kL2Hot>(dst + i + static_cast<size_t>(j) * kGroupSize, vals[j]);
            }
        }
        const size_t tail_base = main_end + static_cast<size_t>(tid);
        #pragma unroll
        for (int j = 0; j < kUF; ++j) {
            const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
            if (idx < n_vecs) vals[j] = load_at(idx);
        }
        #pragma unroll
        for (int j = 0; j < kUF; ++j) {
            const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
            if (idx < n_vecs) sg_st_stage_u8<kL2Hot>(dst + idx, vals[j]);
        }
    }
}

template <int kScatterDim, int kNumRanks, int kUF, int kGroupSize, bool kStreamLd = false>
__device__ __forceinline__ void sg_v8_unpack_out(
    int tid,
    uint8_t* out_ptr,
    const uint8_t* src_bytes,
    int src_rank,
    size_t u0,
    size_t nu,
    size_t total_sh,
    size_t H_chunk,
    size_t in_D_bytes,
    size_t d_vecs,
    size_t row_vecs,
    int row_vecs_shift) {
    const sg_u32x8* src = reinterpret_cast<const sg_u32x8*>(src_bytes);
    const size_t n_vecs = nu * d_vecs;
    if constexpr (kScatterDim == 1) {
        (void)H_chunk; (void)row_vecs; (void)row_vecs_shift;
        sg_u32x8* dst = reinterpret_cast<sg_u32x8*>(
            out_ptr + (static_cast<size_t>(src_rank) * total_sh + u0) * in_D_bytes);
        sg_v8_copy_1d<kUF, false, kGroupSize, kStreamLd>(tid, dst, src, n_vecs);
    } else {
        (void)total_sh;
        const size_t row_bytes = H_chunk * in_D_bytes;
        const size_t out_stride_s = static_cast<size_t>(kNumRanks) * row_bytes;
        uint8_t* peer_out_base = out_ptr + static_cast<size_t>(src_rank) * row_bytes;
        const size_t base_v = u0 * d_vecs;
        const size_t rv_mask = (row_vecs_shift >= 0) ? ((static_cast<size_t>(1) << row_vecs_shift) - 1) : 0;
        constexpr size_t kStep = static_cast<size_t>(kGroupSize) * static_cast<size_t>(kUF);
        const size_t main_end = (n_vecs / kStep) * kStep;
        sg_u32x8 vals[kUF];
        if (row_vecs_shift >= 0 && (static_cast<size_t>(kGroupSize) & rv_mask) == 0) {
            const size_t v0 = base_v + static_cast<size_t>(tid);
            const size_t col_v = v0 & rv_mask;
            const size_t s_step = static_cast<size_t>(kGroupSize) >> row_vecs_shift;
            const size_t ptr_step = s_step * out_stride_s;
            uint8_t* row_ptr = peer_out_base + (v0 >> row_vecs_shift) * out_stride_s + col_v * sizeof(sg_u32x8);
            for (size_t i = static_cast<size_t>(tid); i < main_end; i += kStep) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    vals[j] = sg_ld_u8<kStreamLd>(src + i + static_cast<size_t>(j) * kGroupSize);
                }
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    sg_st_cs_u8(reinterpret_cast<sg_u32x8*>(row_ptr + static_cast<size_t>(j) * ptr_step), vals[j]);
                }
                row_ptr += static_cast<size_t>(kUF) * ptr_step;
            }
            const size_t tail_base = main_end + static_cast<size_t>(tid);
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
                if (idx < n_vecs) vals[j] = sg_ld_u8<kStreamLd>(src + idx);
            }
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
                if (idx < n_vecs) {
                    sg_st_cs_u8(reinterpret_cast<sg_u32x8*>(row_ptr + static_cast<size_t>(j) * ptr_step), vals[j]);
                }
            }
            return;
        }
        auto store_at = [&](size_t idx, const sg_u32x8& v) {
            const size_t v_abs = base_v + idx;
            const size_t s = (row_vecs_shift >= 0) ? (v_abs >> row_vecs_shift) : (v_abs / row_vecs);
            const size_t col_v = (row_vecs_shift >= 0) ? (v_abs & rv_mask) : (v_abs - s * row_vecs);
            sg_st_cs_u8(reinterpret_cast<sg_u32x8*>(peer_out_base + s * out_stride_s) + col_v, v);
        };
        for (size_t i = static_cast<size_t>(tid); i < main_end; i += kStep) {
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                vals[j] = sg_ld_u8<kStreamLd>(src + i + static_cast<size_t>(j) * kGroupSize);
            }
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                store_at(i + static_cast<size_t>(j) * kGroupSize, vals[j]);
            }
        }
        const size_t tail_base = main_end + static_cast<size_t>(tid);
        #pragma unroll
        for (int j = 0; j < kUF; ++j) {
            const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
            if (idx < n_vecs) vals[j] = sg_ld_u8<kStreamLd>(src + idx);
        }
        #pragma unroll
        for (int j = 0; j < kUF; ++j) {
            const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
            if (idx < n_vecs) store_at(idx, vals[j]);
        }
    }
}

template <int kInMode, int kScatterDim, int kNumRanks, int kUF, int kGroupSize, bool kStreamLd = false>
__device__ __forceinline__ void sg_v8_self_copy(
    int tid,
    uint8_t* out_ptr,
    const uint8_t* in_ptr,
    int my_rank,
    size_t u0,
    size_t nu,
    size_t total_sh,
    size_t S_chunk,
    size_t H_chunk,
    size_t in_D_bytes,
    size_t in_stride_s,
    size_t in_stride_h,
    size_t d_vecs,
    int d_vecs_shift,
    size_t row_vecs,
    int row_vecs_shift,
    int h_shift) {
    const size_t n_vecs = nu * d_vecs;
    const size_t row_bytes = H_chunk * in_D_bytes;
    const size_t out_stride_s = static_cast<size_t>(kNumRanks) * row_bytes;
    const size_t base_v = u0 * d_vecs;
    const size_t rv_mask = (row_vecs_shift >= 0) ? ((static_cast<size_t>(1) << row_vecs_shift) - 1) : 0;
    const size_t dv_mask = (d_vecs_shift >= 0) ? ((static_cast<size_t>(1) << d_vecs_shift) - 1) : 0;
    const size_t h_mask = (h_shift >= 0) ? ((static_cast<size_t>(1) << h_shift) - 1) : 0;

    const uint8_t* peer_in_base = nullptr;
    if constexpr (kInMode == 0) {
        peer_in_base = in_ptr + (static_cast<size_t>(my_rank) * total_sh + u0) * in_D_bytes;
    } else if constexpr (kInMode == 1) {
        peer_in_base = (kScatterDim == 0)
            ? (in_ptr + static_cast<size_t>(my_rank) * S_chunk * in_stride_s)
            : (in_ptr + static_cast<size_t>(my_rank) * row_bytes);
    } else {
        peer_in_base = (kScatterDim == 0)
            ? (in_ptr + static_cast<size_t>(my_rank) * S_chunk * in_stride_s)
            : (in_ptr + static_cast<size_t>(my_rank) * H_chunk * in_stride_h);
    }
    uint8_t* peer_out_base = (kScatterDim == 1)
        ? (out_ptr + (static_cast<size_t>(my_rank) * total_sh + u0) * in_D_bytes)
        : (out_ptr + static_cast<size_t>(my_rank) * row_bytes);

    auto load_at = [&](size_t idx) -> sg_u32x8 {
        if constexpr (kInMode == 0) {
            return sg_ld_u8<kStreamLd>(reinterpret_cast<const sg_u32x8*>(peer_in_base) + idx);
        } else if constexpr (kInMode == 1) {
            const size_t v_abs = base_v + idx;
            const size_t s = (row_vecs_shift >= 0) ? (v_abs >> row_vecs_shift) : (v_abs / row_vecs);
            const size_t col_v = (row_vecs_shift >= 0) ? (v_abs & rv_mask) : (v_abs - s * row_vecs);
            return sg_ld_u8<kStreamLd>(reinterpret_cast<const sg_u32x8*>(peer_in_base + s * in_stride_s) + col_v);
        } else {
            const size_t u_off = (d_vecs_shift >= 0) ? (idx >> d_vecs_shift) : (idx / d_vecs);
            const size_t d_v = (d_vecs_shift >= 0) ? (idx & dv_mask) : (idx - u_off * d_vecs);
            const size_t u = u0 + u_off;
            size_t s, h;
            if (H_chunk == 1) {
                s = u;
                h = 0;
            } else if (h_shift >= 0) {
                s = u >> h_shift;
                h = u & h_mask;
            } else {
                s = u / H_chunk;
                h = u - s * H_chunk;
            }
            return sg_ld_u8<kStreamLd>(
                reinterpret_cast<const sg_u32x8*>(peer_in_base + s * in_stride_s + h * in_stride_h) + d_v);
        }
    };
    auto store_at = [&](size_t idx, const sg_u32x8& v) {
        if constexpr (kScatterDim == 1) {
            sg_st_cs_u8(reinterpret_cast<sg_u32x8*>(peer_out_base) + idx, v);
        } else {
            const size_t v_abs = base_v + idx;
            const size_t s = (row_vecs_shift >= 0) ? (v_abs >> row_vecs_shift) : (v_abs / row_vecs);
            const size_t col_v = (row_vecs_shift >= 0) ? (v_abs & rv_mask) : (v_abs - s * row_vecs);
            sg_st_cs_u8(reinterpret_cast<sg_u32x8*>(peer_out_base + s * out_stride_s) + col_v, v);
        }
    };
    constexpr size_t kStep = static_cast<size_t>(kGroupSize) * static_cast<size_t>(kUF);
    const size_t main_end = (n_vecs / kStep) * kStep;
    sg_u32x8 vals[kUF];
    if constexpr (kInMode == 0 && kScatterDim == 0) {
        if (row_vecs_shift >= 0 && (static_cast<size_t>(kGroupSize) & rv_mask) == 0) {
            const sg_u32x8* src = reinterpret_cast<const sg_u32x8*>(peer_in_base);
            const size_t v0 = base_v + static_cast<size_t>(tid);
            const size_t col_v = v0 & rv_mask;
            const size_t s_step = static_cast<size_t>(kGroupSize) >> row_vecs_shift;
            const size_t ptr_step = s_step * out_stride_s;
            uint8_t* row_ptr = peer_out_base + (v0 >> row_vecs_shift) * out_stride_s + col_v * sizeof(sg_u32x8);
            for (size_t i = static_cast<size_t>(tid); i < main_end; i += kStep) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    vals[j] = sg_ld_u8<kStreamLd>(src + i + static_cast<size_t>(j) * kGroupSize);
                }
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    sg_st_cs_u8(reinterpret_cast<sg_u32x8*>(row_ptr + static_cast<size_t>(j) * ptr_step), vals[j]);
                }
                row_ptr += static_cast<size_t>(kUF) * ptr_step;
            }
            const size_t tail_base = main_end + static_cast<size_t>(tid);
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
                if (idx < n_vecs) vals[j] = sg_ld_u8<kStreamLd>(src + idx);
            }
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
                if (idx < n_vecs) {
                    sg_st_cs_u8(reinterpret_cast<sg_u32x8*>(row_ptr + static_cast<size_t>(j) * ptr_step), vals[j]);
                }
            }
            return;
        }
    } else if constexpr (kInMode == 2 && kScatterDim == 1) {
        if (H_chunk == 1 && d_vecs_shift >= 0 && (static_cast<size_t>(kGroupSize) & dv_mask) == 0) {
            sg_u32x8* dst = reinterpret_cast<sg_u32x8*>(peer_out_base);
            const size_t d_v = static_cast<size_t>(tid) & dv_mask;
            const size_t s_step = static_cast<size_t>(kGroupSize) >> d_vecs_shift;
            const size_t ptr_step = s_step * in_stride_s;
            const uint8_t* row_ptr = peer_in_base +
                                     (u0 + (static_cast<size_t>(tid) >> d_vecs_shift)) * in_stride_s +
                                     d_v * sizeof(sg_u32x8);
            for (size_t i = static_cast<size_t>(tid); i < main_end; i += kStep) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    vals[j] = sg_ld_u8<kStreamLd>(
                        reinterpret_cast<const sg_u32x8*>(row_ptr + static_cast<size_t>(j) * ptr_step));
                }
                row_ptr += static_cast<size_t>(kUF) * ptr_step;
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    sg_st_cs_u8(dst + i + static_cast<size_t>(j) * kGroupSize, vals[j]);
                }
            }
            const size_t tail_base = main_end + static_cast<size_t>(tid);
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
                if (idx < n_vecs) {
                    vals[j] = sg_ld_u8<kStreamLd>(
                        reinterpret_cast<const sg_u32x8*>(row_ptr + static_cast<size_t>(j) * ptr_step));
                }
            }
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
                if (idx < n_vecs) sg_st_cs_u8(dst + idx, vals[j]);
            }
            return;
        }
    }
    for (size_t i = static_cast<size_t>(tid); i < main_end; i += kStep) {
        #pragma unroll
        for (int j = 0; j < kUF; ++j) {
            vals[j] = load_at(i + static_cast<size_t>(j) * kGroupSize);
        }
        #pragma unroll
        for (int j = 0; j < kUF; ++j) {
            store_at(i + static_cast<size_t>(j) * kGroupSize, vals[j]);
        }
    }
    const size_t tail_base = main_end + static_cast<size_t>(tid);
    #pragma unroll
    for (int j = 0; j < kUF; ++j) {
        const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
        if (idx < n_vecs) vals[j] = load_at(idx);
    }
    #pragma unroll
    for (int j = 0; j < kUF; ++j) {
        const size_t idx = tail_base + static_cast<size_t>(j) * kGroupSize;
        if (idx < n_vecs) store_at(idx, vals[j]);
    }
}

__device__ __forceinline__ uint4 sg_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void sg_st_cs_u4(uint4* ptr, const uint4& v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void sg_st_na_u4(uint4* ptr, const uint4& v) {
    asm volatile(
        "st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

template <int kInMode, int kScatterDim, int kUF, bool kL2Keep, int kGroupSize>
__device__ __forceinline__ void sg_v8_pack_in_safe(
    int tid,
    uint8_t* dst_buf,
    const uint8_t* in_ptr,
    int dst_rank,
    size_t u0,
    size_t nu,
    size_t total_sh,
    size_t S_chunk,
    size_t H_chunk,
    size_t in_D_bytes,
    size_t in_stride_s,
    size_t in_stride_h) {
    if (nu == 0 || in_D_bytes == 0) return;
    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in_ptr);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst_buf);
    const bool aligned32 =
        ((in_D_bytes & 31u) == 0u) &&
        ((in_addr & 31u) == 0u) &&
        ((dst_addr & 31u) == 0u) &&
        ((in_stride_s & 31u) == 0u) &&
        ((in_stride_h & 31u) == 0u);
    if (aligned32) {
        const size_t d_vecs = in_D_bytes >> 5;
        const int d_vecs_shift = sg_pow2_shift(d_vecs);
        const size_t row_vecs = H_chunk * d_vecs;
        const int row_vecs_shift = sg_pow2_shift(row_vecs);
        const int h_shift = sg_pow2_shift(H_chunk);
        sg_v8_pack_in<kInMode, kScatterDim, kUF, kL2Keep, kGroupSize>(
            tid, dst_buf, in_ptr, dst_rank, u0, nu, total_sh, S_chunk, H_chunk,
            in_D_bytes, in_stride_s, in_stride_h, d_vecs, d_vecs_shift,
            row_vecs, row_vecs_shift, h_shift);
        return;
    }

    const uint8_t* peer_in_base = (kScatterDim == 0)
        ? (in_ptr + static_cast<size_t>(dst_rank) * S_chunk * in_stride_s)
        : (in_ptr + static_cast<size_t>(dst_rank) * H_chunk * in_stride_h);
    const bool aligned16 =
        ((in_D_bytes & 15u) == 0u) &&
        ((in_addr & 15u) == 0u) &&
        ((dst_addr & 15u) == 0u) &&
        ((in_stride_s & 15u) == 0u) &&
        ((in_stride_h & 15u) == 0u);
    if (aligned16) {
        const size_t d_f4 = in_D_bytes >> 4;
        const size_t total_f4 = nu * d_f4;
        uint4* dst_f4 = reinterpret_cast<uint4*>(dst_buf);
        for (size_t idx = static_cast<size_t>(tid); idx < total_f4; idx += static_cast<size_t>(kGroupSize)) {
            const size_t u_off = idx / d_f4;
            const size_t d_idx = idx - u_off * d_f4;
            const size_t u = u0 + u_off;
            const size_t s = (H_chunk == 1) ? u : (u / H_chunk);
            const size_t h = (H_chunk == 1) ? 0 : (u - s * H_chunk);
            const uint4* src_p = reinterpret_cast<const uint4*>(
                peer_in_base + s * in_stride_s + h * in_stride_h) + d_idx;
            if constexpr (kL2Keep) {
                sg_st_na_u4(dst_f4 + idx, sg_ld_cs_u4(src_p));
            } else {
                sg_st_cs_u4(dst_f4 + idx, sg_ld_cs_u4(src_p));
            }
        }
        return;
    }

    const size_t total_bytes = nu * in_D_bytes;
    for (size_t idx = static_cast<size_t>(tid); idx < total_bytes; idx += static_cast<size_t>(kGroupSize)) {
        const size_t u_off = idx / in_D_bytes;
        const size_t b_off = idx - u_off * in_D_bytes;
        const size_t u = u0 + u_off;
        const size_t s = (H_chunk == 1) ? u : (u / H_chunk);
        const size_t h = (H_chunk == 1) ? 0 : (u - s * H_chunk);
        dst_buf[idx] = *(peer_in_base + s * in_stride_s + h * in_stride_h + b_off);
    }
}

template <int kScatterDim, int kNumRanks, int kUF, int kGroupSize, bool kStreamLd = true>
__device__ __forceinline__ void sg_v8_unpack_out_safe(
    int tid,
    uint8_t* out_ptr,
    const uint8_t* src_buf,
    int src_rank,
    size_t u0,
    size_t nu,
    size_t total_sh,
    size_t H_chunk,
    size_t in_D_bytes) {
    if (nu == 0 || in_D_bytes == 0) return;
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src_buf);
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_ptr);
    const bool aligned32 =
        ((in_D_bytes & 31u) == 0u) &&
        ((src_addr & 31u) == 0u) &&
        ((out_addr & 31u) == 0u);
    if (aligned32) {
        const size_t d_vecs = in_D_bytes >> 5;
        const size_t row_vecs = H_chunk * d_vecs;
        const int row_vecs_shift = sg_pow2_shift(row_vecs);
        sg_v8_unpack_out<kScatterDim, kNumRanks, kUF, kGroupSize, kStreamLd>(
            tid, out_ptr, src_buf, src_rank, u0, nu, total_sh, H_chunk,
            in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
        return;
    }

    const size_t row_bytes = H_chunk * in_D_bytes;
    const size_t out_stride_s = static_cast<size_t>(kNumRanks) * row_bytes;
    uint8_t* peer_out_base = (kScatterDim == 1)
        ? (out_ptr + static_cast<size_t>(src_rank) * total_sh * in_D_bytes)
        : (out_ptr + static_cast<size_t>(src_rank) * row_bytes);

    const bool aligned16 =
        ((in_D_bytes & 15u) == 0u) &&
        ((src_addr & 15u) == 0u) &&
        ((out_addr & 15u) == 0u);
    if (aligned16) {
        const size_t d_f4 = in_D_bytes >> 4;
        const size_t total_f4 = nu * d_f4;
        const uint4* src_f4 = reinterpret_cast<const uint4*>(src_buf);
        for (size_t idx = static_cast<size_t>(tid); idx < total_f4; idx += static_cast<size_t>(kGroupSize)) {
            const size_t u_off = idx / d_f4;
            const size_t d_idx = idx - u_off * d_f4;
            const size_t u = u0 + u_off;
            const size_t s = (H_chunk == 1) ? u : (u / H_chunk);
            const size_t h = (H_chunk == 1) ? 0 : (u - s * H_chunk);
            uint4* dst_p = (kScatterDim == 1)
                ? (reinterpret_cast<uint4*>(peer_out_base + u * in_D_bytes) + d_idx)
                : (reinterpret_cast<uint4*>(peer_out_base + s * out_stride_s + h * in_D_bytes) + d_idx);
            sg_st_cs_u4(dst_p, sg_ld_cs_u4(src_f4 + idx));
        }
        return;
    }

    const size_t total_bytes = nu * in_D_bytes;
    for (size_t idx = static_cast<size_t>(tid); idx < total_bytes; idx += static_cast<size_t>(kGroupSize)) {
        const size_t u_off = idx / in_D_bytes;
        const size_t b_off = idx - u_off * in_D_bytes;
        const size_t u = u0 + u_off;
        const size_t s = (H_chunk == 1) ? u : (u / H_chunk);
        const size_t h = (H_chunk == 1) ? 0 : (u - s * H_chunk);
        uint8_t* dst_p = (kScatterDim == 1)
            ? (peer_out_base + u * in_D_bytes + b_off)
            : (peer_out_base + s * out_stride_s + h * in_D_bytes + b_off);
        *dst_p = src_buf[idx];
    }
}

template <int kInMode, int kScatterDim, int kNumRanks, int kUF, int kGroupSize, bool kStreamLd = true>
__device__ __forceinline__ void sg_v8_self_copy_safe(
    int tid,
    uint8_t* out_ptr,
    const uint8_t* in_ptr,
    int my_rank,
    size_t u0,
    size_t nu,
    size_t total_sh,
    size_t S_chunk,
    size_t H_chunk,
    size_t in_D_bytes,
    size_t in_stride_s,
    size_t in_stride_h) {
    if (nu == 0 || in_D_bytes == 0) return;
    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in_ptr);
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_ptr);
    const bool aligned32 =
        ((in_D_bytes & 31u) == 0u) &&
        ((in_addr & 31u) == 0u) &&
        ((out_addr & 31u) == 0u) &&
        ((in_stride_s & 31u) == 0u) &&
        ((in_stride_h & 31u) == 0u);
    if (aligned32) {
        const size_t d_vecs = in_D_bytes >> 5;
        const int d_vecs_shift = sg_pow2_shift(d_vecs);
        const size_t row_vecs = H_chunk * d_vecs;
        const int row_vecs_shift = sg_pow2_shift(row_vecs);
        const int h_shift = sg_pow2_shift(H_chunk);
        sg_v8_self_copy<kInMode, kScatterDim, kNumRanks, kUF, kGroupSize, kStreamLd>(
            tid, out_ptr, in_ptr, my_rank, u0, nu, total_sh, S_chunk, H_chunk,
            in_D_bytes, in_stride_s, in_stride_h, d_vecs, d_vecs_shift,
            row_vecs, row_vecs_shift, h_shift);
        return;
    }

    const size_t row_bytes = H_chunk * in_D_bytes;
    const size_t out_stride_s = static_cast<size_t>(kNumRanks) * row_bytes;
    const uint8_t* peer_in_base = (kScatterDim == 0)
        ? (in_ptr + static_cast<size_t>(my_rank) * S_chunk * in_stride_s)
        : (in_ptr + static_cast<size_t>(my_rank) * H_chunk * in_stride_h);
    uint8_t* peer_out_base = (kScatterDim == 1)
        ? (out_ptr + static_cast<size_t>(my_rank) * total_sh * in_D_bytes)
        : (out_ptr + static_cast<size_t>(my_rank) * row_bytes);

    const bool aligned16 =
        ((in_D_bytes & 15u) == 0u) &&
        ((in_addr & 15u) == 0u) &&
        ((out_addr & 15u) == 0u) &&
        ((in_stride_s & 15u) == 0u) &&
        ((in_stride_h & 15u) == 0u);
    if (aligned16) {
        const size_t d_f4 = in_D_bytes >> 4;
        const size_t total_f4 = nu * d_f4;
        for (size_t idx = static_cast<size_t>(tid); idx < total_f4; idx += static_cast<size_t>(kGroupSize)) {
            const size_t u_off = idx / d_f4;
            const size_t d_idx = idx - u_off * d_f4;
            const size_t u = u0 + u_off;
            const size_t s = (H_chunk == 1) ? u : (u / H_chunk);
            const size_t h = (H_chunk == 1) ? 0 : (u - s * H_chunk);
            const uint4* src_p = reinterpret_cast<const uint4*>(
                peer_in_base + s * in_stride_s + h * in_stride_h) + d_idx;
            uint4* dst_p = (kScatterDim == 1)
                ? (reinterpret_cast<uint4*>(peer_out_base + u * in_D_bytes) + d_idx)
                : (reinterpret_cast<uint4*>(peer_out_base + s * out_stride_s + h * in_D_bytes) + d_idx);
            sg_st_cs_u4(dst_p, sg_ld_cs_u4(src_p));
        }
        return;
    }

    const size_t total_bytes = nu * in_D_bytes;
    for (size_t idx = static_cast<size_t>(tid); idx < total_bytes; idx += static_cast<size_t>(kGroupSize)) {
        const size_t u_off = idx / in_D_bytes;
        const size_t b_off = idx - u_off * in_D_bytes;
        const size_t u = u0 + u_off;
        const size_t s = (H_chunk == 1) ? u : (u / H_chunk);
        const size_t h = (H_chunk == 1) ? 0 : (u - s * H_chunk);
        const uint8_t* src_p = peer_in_base + s * in_stride_s + h * in_stride_h + b_off;
        uint8_t* dst_p = (kScatterDim == 1)
            ? (peer_out_base + u * in_D_bytes + b_off)
            : (peer_out_base + s * out_stride_s + h * in_D_bytes + b_off);
        *dst_p = *src_p;
    }
}

__device__ __forceinline__ uint32_t sg_ld_acquire_cta_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.cta.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void sg_st_release_cta_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.cta.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

constexpr uint32_t kSgGinQSize = 8u;
constexpr uint32_t kSgGinQMask = kSgGinQSize - 1u;

struct alignas(16) SgGinTxTask {
    uint64_t gslot;
    int32_t dst_node;
    uint32_t nbytes;
};

struct alignas(16) SgGinTxQueue {
    SgGinTxTask items[kSgGinQSize];
    uint32_t head;
    uint32_t tail;
    uint32_t pad[2];
};

struct alignas(8) SgGinRxTask {
    int32_t src_node;
    uint32_t cnt;
};

struct alignas(16) SgGinRxQueue {
    SgGinRxTask items[kSgGinQSize];
    uint32_t head;
    uint32_t tail;
    uint32_t pad[2];
};

__device__ __forceinline__ void sg_gin_tx_push(
    SgGinTxQueue* q, uint32_t& local_head, uint64_t gslot, int32_t dst_node, uint32_t nbytes) {
    while (local_head - sg_ld_acquire_cta_u32(&q->tail) >= kSgGinQSize) {}
    const uint32_t idx = local_head & kSgGinQMask;
    q->items[idx].gslot = gslot;
    q->items[idx].dst_node = dst_node;
    q->items[idx].nbytes = nbytes;
    ++local_head;
    sg_st_release_cta_u32(&q->head, local_head);
}

__device__ __forceinline__ SgGinTxTask sg_gin_tx_pop(SgGinTxQueue* q, uint32_t& local_tail) {
    while (sg_ld_acquire_cta_u32(&q->head) == local_tail) {}
    const uint32_t idx = local_tail & kSgGinQMask;
    const SgGinTxTask t = q->items[idx];
    ++local_tail;
    sg_st_release_cta_u32(&q->tail, local_tail);
    return t;
}

__device__ __forceinline__ uint32_t sg_gin_tx_wait_avail(SgGinTxQueue* q, uint32_t local_tail) {
    uint32_t head;
    while ((head = sg_ld_acquire_cta_u32(&q->head)) == local_tail) {}
    return head;
}

__device__ __forceinline__ bool sg_gin_tx_try_pop(
    SgGinTxQueue* q, uint32_t& local_tail, SgGinTxTask& out) {
    if (sg_ld_acquire_cta_u32(&q->head) == local_tail) return false;
    const uint32_t idx = local_tail & kSgGinQMask;
    out = q->items[idx];
    ++local_tail;
    sg_st_release_cta_u32(&q->tail, local_tail);
    return true;
}

__device__ __forceinline__ void sg_gin_rx_push(
    SgGinRxQueue* q, uint32_t& local_head, int32_t src_node, uint32_t cnt) {
    while (local_head - sg_ld_acquire_cta_u32(&q->tail) >= kSgGinQSize) {}
    const uint32_t idx = local_head & kSgGinQMask;
    q->items[idx].src_node = src_node;
    q->items[idx].cnt = cnt;
    ++local_head;
    sg_st_release_cta_u32(&q->head, local_head);
}

__device__ __forceinline__ SgGinRxTask sg_gin_rx_pop(SgGinRxQueue* q, uint32_t& local_tail) {
    while (sg_ld_acquire_cta_u32(&q->head) == local_tail) {}
    const uint32_t idx = local_tail & kSgGinQMask;
    const SgGinRxTask t = q->items[idx];
    ++local_tail;
    sg_st_release_cta_u32(&q->tail, local_tail);
    return t;
}

__device__ __forceinline__ bool sg_gin_rx_try_pop(
    SgGinRxQueue* q, uint32_t& local_tail, SgGinRxTask& out) {
    if (sg_ld_acquire_cta_u32(&q->head) == local_tail) return false;
    const uint32_t idx = local_tail & kSgGinQMask;
    out = q->items[idx];
    ++local_tail;
    sg_st_release_cta_u32(&q->tail, local_tail);
    return true;
}

template <int kNumNodes, bool kInterleavePeers>
__device__ __forceinline__ int sg_xor_node_delta(int n, uint32_t sm_id) {
    constexpr int kRem = (kNumNodes > 1) ? (kNumNodes - 1) : 1;
    const int idx = (n + static_cast<int>(sm_id % static_cast<uint32_t>(kRem))) % kRem;
    if constexpr (kInterleavePeers && kNumNodes >= 8 && ((kNumNodes & (kNumNodes - 1)) == 0)) {
        constexpr int kHalf = kNumNodes >> 1;
        return ((idx & 1) == 0) ? (kHalf + (idx >> 1)) : (1 + (idx >> 1));
    } else {
        return idx + 1;
    }
}

}  // namespace pace_sg
