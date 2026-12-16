#pragma once

#include <pace_jit/ag/ag_common.cuh>

#ifndef PACE_AG_THR_DIRECT
#define PACE_AG_THR_DIRECT 0
#endif
#ifndef PACE_AG_THR_L2_HOT
#define PACE_AG_THR_L2_HOT 1
#endif
#ifndef PACE_AG_THR_RING_CAP
#define PACE_AG_THR_RING_CAP 8
#endif

namespace pace_jit::ag {

constexpr int kAgThrBidirThreads = 512;
constexpr int kAgThrBidirWgThreads = 256;
constexpr bool kAgThrUseDirect = (PACE_AG_THR_DIRECT != 0);
constexpr bool kAgThrL2Hot = (PACE_AG_THR_L2_HOT != 0);
constexpr uint32_t kAgThrRingCap = static_cast<uint32_t>(PACE_AG_THR_RING_CAP);

struct alignas(32) ag_tb_u32x8 {
    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
};

__device__ __forceinline__ uint4 ag_tb_ld_nc_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

template <bool kL2Hot>
__device__ __forceinline__ void ag_tb_st_out_u4(uint4* p, const uint4& v) {
    if constexpr (kL2Hot) {
        asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    } else {
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
}

__device__ __forceinline__ void ag_tb_st_peer_u4(uint4* p, const uint4& v) {
    asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ ag_tb_u32x8 ag_tb_ld_nc_u8(const ag_tb_u32x8* p) {
    ag_tb_u32x8 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.d0), "=r"(v.d1), "=r"(v.d2), "=r"(v.d3),
          "=r"(v.d4), "=r"(v.d5), "=r"(v.d6), "=r"(v.d7)
        : "l"(p));
    return v;
}

template <bool kL2Hot>
__device__ __forceinline__ void ag_tb_st_out_u8(ag_tb_u32x8* p, const ag_tb_u32x8& v) {
    if constexpr (kL2Hot) {
        asm volatile(
            "st.global.L1::no_allocate.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
            :: "l"(p),
               "r"(v.d0), "r"(v.d1), "r"(v.d2), "r"(v.d3),
               "r"(v.d4), "r"(v.d5), "r"(v.d6), "r"(v.d7)
            : "memory");
    } else {
        asm volatile(
            "st.global.cs.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
            :: "l"(p),
               "r"(v.d0), "r"(v.d1), "r"(v.d2), "r"(v.d3),
               "r"(v.d4), "r"(v.d5), "r"(v.d6), "r"(v.d7)
            : "memory");
    }
}

__device__ __forceinline__ void ag_tb_st_peer_u8(ag_tb_u32x8* p, const ag_tb_u32x8& v) {
    asm volatile(
        "st.global.L1::no_allocate.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "l"(p),
           "r"(v.d0), "r"(v.d1), "r"(v.d2), "r"(v.d3),
           "r"(v.d4), "r"(v.d5), "r"(v.d6), "r"(v.d7)
        : "memory");
}
#endif

template <int kThreads>
__device__ __forceinline__ void ag_tb_wg_sync(int bar_id) {
    asm volatile("bar.sync %0, %1;" :: "r"(bar_id), "n"(kThreads) : "memory");
}

__device__ __forceinline__ void ag_tb_wait_sig_ge(
    const uint64_t* sig_ptr,
    uint64_t target,
    const char* tag,
    int rank,
    uint32_t sm_id,
    int cuda_device_id) {
    const auto start = clock64();
    while (ld_acquire_sys_global(sig_ptr) < target) {
        if (clock64() - start > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %u] ag_thr_bidir timeout %s want=%llu got=%llu\n",
                   rank, cuda_device_id, sm_id, tag,
                   static_cast<unsigned long long>(target),
                   static_cast<unsigned long long>(ld_acquire_sys_global(sig_ptr)));
            __trap();
        }
    }
}

template <int kGroupThreads, bool kL2Hot>
__device__ __forceinline__ void ag_tb_copy_1dst(
    const uint4* src,
    uint4* dst_out,
    size_t n_v4,
    size_t tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst_out)) & 31u) == 0u) {
        const size_t n_v8 = n_v4 >> 1;
        const auto* s8 = reinterpret_cast<const ag_tb_u32x8*>(src);
        auto* d8 = reinterpret_cast<ag_tb_u32x8*>(dst_out);
        constexpr int kUnroll = 4;
        constexpr size_t kWarp = 32;
        constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
        constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
        const size_t warp_id = tid >> 5;
        const size_t lane_id = tid & 31u;
        const size_t main_n = (n_v8 / kGroupChunk) * kGroupChunk;
        for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
            ag_tb_u32x8 v[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                v[u] = ag_tb_ld_nc_u8(s8 + base + static_cast<size_t>(u) * kWarp);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                ag_tb_st_out_u8<kL2Hot>(d8 + base + static_cast<size_t>(u) * kWarp, v[u]);
            }
        }
        const size_t tail_base = main_n + tid;
        if (tail_base < n_v8) {
            ag_tb_u32x8 tv[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kGroupThreads);
                if (idx < n_v8) {
                    tv[u] = ag_tb_ld_nc_u8(s8 + idx);
                }
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kGroupThreads);
                if (idx < n_v8) {
                    ag_tb_st_out_u8<kL2Hot>(d8 + idx, tv[u]);
                }
            }
        }
        if (((n_v4 & 1u) != 0u) && tid == 0u) {
            ag_tb_st_out_u4<kL2Hot>(dst_out + (n_v4 - 1u), ag_tb_ld_nc_u4(src + (n_v4 - 1u)));
        }
        return;
    }
#endif
    constexpr int kUnroll = 4;
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
    constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
    const size_t warp_id = tid >> 5;
    const size_t lane_id = tid & 31u;
    const size_t main_n = (n_v4 / kGroupChunk) * kGroupChunk;
    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        uint4 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = ag_tb_ld_nc_u4(src + base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            ag_tb_st_out_u4<kL2Hot>(dst_out + base + static_cast<size_t>(u) * kWarp, v[u]);
        }
    }
    for (size_t idx = main_n + tid; idx < n_v4; idx += static_cast<size_t>(kGroupThreads)) {
        ag_tb_st_out_u4<kL2Hot>(dst_out + idx, ag_tb_ld_nc_u4(src + idx));
    }
}

template <int kGroupThreads, bool kL2Hot>
__device__ __forceinline__ void ag_tb_copy_2dst(
    const uint4* src,
    uint4* dst_out,
    uint4* dst_peer,
    size_t n_v4,
    size_t tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (((reinterpret_cast<uintptr_t>(src)
          | reinterpret_cast<uintptr_t>(dst_out)
          | reinterpret_cast<uintptr_t>(dst_peer)) & 31u) == 0u) {
        const size_t n_v8 = n_v4 >> 1;
        const auto* s8 = reinterpret_cast<const ag_tb_u32x8*>(src);
        auto* o8 = reinterpret_cast<ag_tb_u32x8*>(dst_out);
        auto* p8 = reinterpret_cast<ag_tb_u32x8*>(dst_peer);
        constexpr int kUnroll = 4;
        constexpr size_t kWarp = 32;
        constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
        constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
        const size_t warp_id = tid >> 5;
        const size_t lane_id = tid & 31u;
        const size_t main_n = (n_v8 / kGroupChunk) * kGroupChunk;
        for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
            ag_tb_u32x8 v[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                v[u] = ag_tb_ld_nc_u8(s8 + base + static_cast<size_t>(u) * kWarp);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                ag_tb_st_peer_u8(p8 + base + static_cast<size_t>(u) * kWarp, v[u]);
                ag_tb_st_out_u8<kL2Hot>(o8 + base + static_cast<size_t>(u) * kWarp, v[u]);
            }
        }
        const size_t tail_base = main_n + tid;
        if (tail_base < n_v8) {
            ag_tb_u32x8 tv[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kGroupThreads);
                if (idx < n_v8) {
                    tv[u] = ag_tb_ld_nc_u8(s8 + idx);
                }
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kGroupThreads);
                if (idx < n_v8) {
                    ag_tb_st_peer_u8(p8 + idx, tv[u]);
                    ag_tb_st_out_u8<kL2Hot>(o8 + idx, tv[u]);
                }
            }
        }
        if (((n_v4 & 1u) != 0u) && tid == 0u) {
            const uint4 tail_v = ag_tb_ld_nc_u4(src + (n_v4 - 1u));
            ag_tb_st_peer_u4(dst_peer + (n_v4 - 1u), tail_v);
            ag_tb_st_out_u4<kL2Hot>(dst_out + (n_v4 - 1u), tail_v);
        }
        return;
    }
#endif
    constexpr int kUnroll = 4;
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
    constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
    const size_t warp_id = tid >> 5;
    const size_t lane_id = tid & 31u;
    const size_t main_n = (n_v4 / kGroupChunk) * kGroupChunk;
    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        uint4 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = ag_tb_ld_nc_u4(src + base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            ag_tb_st_peer_u4(dst_peer + base + static_cast<size_t>(u) * kWarp, v[u]);
            ag_tb_st_out_u4<kL2Hot>(dst_out + base + static_cast<size_t>(u) * kWarp, v[u]);
        }
    }
    for (size_t idx = main_n + tid; idx < n_v4; idx += static_cast<size_t>(kGroupThreads)) {
        const uint4 v = ag_tb_ld_nc_u4(src + idx);
        ag_tb_st_peer_u4(dst_peer + idx, v);
        ag_tb_st_out_u4<kL2Hot>(dst_out + idx, v);
    }
}

template <int kGroupThreads, bool kL2Hot, int kNumPeers>
__device__ __forceinline__ void ag_tb_copy_bcast_peers(
    const uint4* src,
    uint4* dst_out,
    uint4* const (&dst_peers)[kNumPeers],
    size_t n_v4,
    size_t tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uintptr_t mask = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst_out);
    #pragma unroll
    for (int p = 0; p < kNumPeers; ++p) {
        mask |= reinterpret_cast<uintptr_t>(dst_peers[p]);
    }
    if ((mask & 31u) == 0u) {
        const size_t n_v8 = n_v4 >> 1;
        const auto* s8 = reinterpret_cast<const ag_tb_u32x8*>(src);
        auto* o8 = reinterpret_cast<ag_tb_u32x8*>(dst_out);
        ag_tb_u32x8* p8[kNumPeers];
        #pragma unroll
        for (int p = 0; p < kNumPeers; ++p) {
            p8[p] = reinterpret_cast<ag_tb_u32x8*>(dst_peers[p]);
        }
        constexpr int kUnroll = 4;
        constexpr size_t kWarp = 32;
        constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
        constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
        const size_t warp_id = tid >> 5;
        const size_t lane_id = tid & 31u;
        const size_t main_n = (n_v8 / kGroupChunk) * kGroupChunk;
        for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
            ag_tb_u32x8 v[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                v[u] = ag_tb_ld_nc_u8(s8 + base + static_cast<size_t>(u) * kWarp);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t off = base + static_cast<size_t>(u) * kWarp;
                #pragma unroll
                for (int p = 0; p < kNumPeers; ++p) {
                    ag_tb_st_peer_u8(p8[p] + off, v[u]);
                }
                ag_tb_st_out_u8<kL2Hot>(o8 + off, v[u]);
            }
        }
        const size_t tail_base = main_n + tid;
        if (tail_base < n_v8) {
            ag_tb_u32x8 tv[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kGroupThreads);
                if (idx < n_v8) {
                    tv[u] = ag_tb_ld_nc_u8(s8 + idx);
                }
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kGroupThreads);
                if (idx < n_v8) {
                    #pragma unroll
                    for (int p = 0; p < kNumPeers; ++p) {
                        ag_tb_st_peer_u8(p8[p] + idx, tv[u]);
                    }
                    ag_tb_st_out_u8<kL2Hot>(o8 + idx, tv[u]);
                }
            }
        }
        if (((n_v4 & 1u) != 0u) && tid == 0u) {
            const uint4 tail_v = ag_tb_ld_nc_u4(src + (n_v4 - 1u));
            #pragma unroll
            for (int p = 0; p < kNumPeers; ++p) {
                ag_tb_st_peer_u4(dst_peers[p] + (n_v4 - 1u), tail_v);
            }
            ag_tb_st_out_u4<kL2Hot>(dst_out + (n_v4 - 1u), tail_v);
        }
        return;
    }
#endif
    constexpr int kUnroll = 4;
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
    constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
    const size_t warp_id = tid >> 5;
    const size_t lane_id = tid & 31u;
    const size_t main_n = (n_v4 / kGroupChunk) * kGroupChunk;
    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        uint4 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = ag_tb_ld_nc_u4(src + base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t off = base + static_cast<size_t>(u) * kWarp;
            #pragma unroll
            for (int p = 0; p < kNumPeers; ++p) {
                ag_tb_st_peer_u4(dst_peers[p] + off, v[u]);
            }
            ag_tb_st_out_u4<kL2Hot>(dst_out + off, v[u]);
        }
    }
    for (size_t idx = main_n + tid; idx < n_v4; idx += static_cast<size_t>(kGroupThreads)) {
        const uint4 v = ag_tb_ld_nc_u4(src + idx);
        #pragma unroll
        for (int p = 0; p < kNumPeers; ++p) {
            ag_tb_st_peer_u4(dst_peers[p] + idx, v);
        }
        ag_tb_st_out_u4<kL2Hot>(dst_out + idx, v);
    }
}

}  // namespace pace_jit::ag

// 512-thread Blackwell v8.u32 Direct-Thread AG kernel (single-node NVLink):
//   - PACE_AG_THR_DIRECT == 0: 2 x 256T WGs running pipelined Bidirectional Dual-Ring (CW +1 / CCW -1)
//   - PACE_AG_THR_DIRECT == 1: 512T 1-Hop Direct-Push (fused 1-pass broadcast + OOO v8.u32 drain)
extern "C" __global__ __launch_bounds__(pace_jit::ag::kAgThrBidirThreads)
void pace_ag_thread_bidir_kernel(
    uint64_t single_in_ptr,
    uint64_t single_out_ptr,
    uint64_t single_tensor_bytes,
    const uint64_t* __restrict__ args_gpu,
    int num_tensors,
    void* __restrict__ gin_buffer,
    void* __restrict__ signal_buffer,
    uint64_t eff_sub_bytes,
    int rank,
    int cuda_device_id)
{
    using namespace pace_jit::ag;

    static_assert(kSingleNode && kNumLocalRanks >= 2,
                  "pace_ag_thread_bidir_kernel requires single-node kNumLocalRanks >= 2");
    static_assert(kNvlRing >= 1 && kSlotBytes >= 1024,
                  "pace_ag_thread_bidir_kernel requires kNvlRing >= 1 and kSlotBytes >= 1024");

    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int local_rank = rank % kNumLocalRanks;

    __shared__ void* s_p2p[kNumLocalRanks];
    __shared__ uint64_t s_input_ptrs[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_output_ptrs[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_tensor_bytes[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_prefix_bytes[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_total_bytes;
    __shared__ int s_ready_list[2][kNumLocalRanks];
    __shared__ int s_ready_cnt[2];

    if (static_cast<int>(threadIdx.x) < kNumLocalRanks) {
        s_p2p[threadIdx.x] = reinterpret_cast<void**>(signal_buffer)[threadIdx.x];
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
    }
    __syncthreads();

    const uint64_t total_bytes = kSingleTensor ? single_tensor_bytes : s_total_bytes;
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

    const uint8_t* input_u8 = reinterpret_cast<const uint8_t*>(single_in_ptr);
    uint8_t* output_u8 = reinterpret_cast<uint8_t*>(single_out_ptr);

    using Layout = SmBufferLayout<true, kNumLocalRanks, kNvlRing, kRdmaRing, kSlotBytes>;
    Layout buf(gin_buffer, sm_id);
    constexpr size_t kNvlRecvArea = static_cast<size_t>(kNvlRing) * kSlotBytes;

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

    if constexpr (!kAgThrUseDirect) {
        // 512T Pipelined Bidirectional Dual-Ring: WG 0 = CW (+1), WG 1 = CCW (-1).
        constexpr size_t kWgArea = (kNvlRecvArea / 2ull) & ~size_t(255);
        static_assert(kWgArea >= 512ull, "kWgArea must fit >= 2 slots of >= 256B");
        const size_t max_sub = (kWgArea / 2ull) & ~size_t(255);
        const size_t req_sub = (eff_sub_bytes >= 256ull)
            ? static_cast<size_t>(eff_sub_bytes & ~uint64_t(255))
            : size_t{65536};
        const size_t sub_bytes = ag_max<size_t>(size_t{256}, ag_min<size_t>(req_sub, max_sub));
        const uint32_t ring_slots = ag_min<uint32_t>(
            kAgThrRingCap,
            ag_max<uint32_t>(2u, static_cast<uint32_t>(kWgArea / sub_bytes)));
        const uint32_t win = ag_max<uint32_t>(1u, ring_slots / 2u);

        const int wg = static_cast<int>(threadIdx.x >> 8);
        const size_t wg_tid = static_cast<size_t>(threadIdx.x & 255u);
        const int bar_id = wg + 1;
        const int next_local = (wg == 0)
            ? ((local_rank + 1) % kNumLocalRanks)
            : ((local_rank + kNumLocalRanks - 1) % kNumLocalRanks);
        const int prev_local = (wg == 0)
            ? ((local_rank + kNumLocalRanks - 1) % kNumLocalRanks)
            : ((local_rank + 1) % kNumLocalRanks);

        // Split SM's 32B-aligned byte range across WG 0 and WG 1.
        const uint64_t sm_v8 = (my_bytes + 31ull) >> 5;
        const uint64_t half_v8 = (sm_v8 + 1ull) >> 1;
        const uint64_t mid_byte = ag_min<uint64_t>(sm_byte_end, sm_byte_start + (half_v8 << 5));
        const uint64_t wg_start = (wg == 0) ? sm_byte_start : mid_byte;
        const uint64_t wg_end = (wg == 0) ? mid_byte : sm_byte_end;
        const uint64_t wg_bytes = wg_end - wg_start;
        if (wg_bytes == 0) {
            return;
        }

        uint8_t* local_wg_recv = buf.nvl_recv + static_cast<size_t>(wg) * kWgArea;
        uint8_t* next_wg_recv = nvl_p2p_ptr(local_wg_recv, buf.gin_base, s_p2p, next_local);

        uint64_t* my_sig_blk = ag_thr_bidir_sig_block_local(signal_buffer, sm_id);
        uint64_t* my_data_sig = my_sig_blk + wg * 2 + 0;
        uint64_t* my_ack_sig = my_sig_blk + wg * 2 + 1;
        uint64_t* my_base_seq = my_sig_blk + 8 + wg;
        uint64_t* my_last_sub = my_sig_blk + 10 + wg;
        uint64_t* next_data_sig = nvl_p2p_u64(my_data_sig, buf.gin_base, s_p2p, next_local);
        uint64_t* prev_ack_sig = nvl_p2p_u64(my_ack_sig, buf.gin_base, s_p2p, prev_local);

        const uint64_t geom_key = (static_cast<uint64_t>(ring_slots) << 32)
            | static_cast<uint64_t>(sub_bytes);
        const uint64_t base_seq = *my_base_seq;
        const uint64_t last_geom = *my_last_sub;
        if (base_seq > 0ull && last_geom != geom_key) {
            if (wg_tid == 0u) {
                ag_tb_wait_sig_ge(my_ack_sig, base_seq, "bidir_geom_drain",
                                  rank, sm_id, cuda_device_id);
            }
            ag_tb_wg_sync<kAgThrBidirWgThreads>(bar_id);
        }

        auto copy_in_to_out_and_peer = [&](uint8_t* peer_dst, uint64_t v_off, size_t nbytes) {
            if constexpr (kSingleTensor) {
                const uint4* in_v4 = reinterpret_cast<const uint4*>(input_u8 + v_off);
                uint4* out_v4 = reinterpret_cast<uint4*>(
                    output_u8 + static_cast<uint64_t>(local_rank) * single_tensor_bytes + v_off);
                ag_tb_copy_2dst<kAgThrBidirWgThreads, kAgThrL2Hot>(
                    in_v4, out_v4, reinterpret_cast<uint4*>(peer_dst), nbytes >> 4, wg_tid);
            } else {
                int t = find_tensor_byte(v_off);
                uint64_t cur = v_off;
                size_t buf_off = 0;
                size_t rem = nbytes;
                while (rem > 0) {
                    while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                        ++t;
                    }
                    const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                    const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                    const uint4* in_v4 = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint8_t*>(s_input_ptrs[t]) + (cur - t_lb));
                    uint4* out_v4 = reinterpret_cast<uint4*>(
                        reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                        + static_cast<uint64_t>(local_rank) * s_tensor_bytes[t]
                        + (cur - t_lb));
                    ag_tb_copy_2dst<kAgThrBidirWgThreads, kAgThrL2Hot>(
                        in_v4, out_v4, reinterpret_cast<uint4*>(peer_dst + buf_off), sub >> 4, wg_tid);
                    cur += sub;
                    buf_off += sub;
                    rem -= sub;
                }
            }
        };

        auto copy_slot_to_out_and_peer = [&](const uint8_t* src_slot, uint8_t* peer_dst,
                                             int src_local, uint64_t v_off, size_t nbytes) {
            if constexpr (kSingleTensor) {
                uint4* out_v4 = reinterpret_cast<uint4*>(
                    output_u8 + static_cast<uint64_t>(src_local) * single_tensor_bytes + v_off);
                ag_tb_copy_2dst<kAgThrBidirWgThreads, kAgThrL2Hot>(
                    reinterpret_cast<const uint4*>(src_slot), out_v4,
                    reinterpret_cast<uint4*>(peer_dst), nbytes >> 4, wg_tid);
            } else {
                int t = find_tensor_byte(v_off);
                uint64_t cur = v_off;
                size_t buf_off = 0;
                size_t rem = nbytes;
                while (rem > 0) {
                    while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                        ++t;
                    }
                    const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                    const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                    uint4* out_v4 = reinterpret_cast<uint4*>(
                        reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                        + static_cast<uint64_t>(src_local) * s_tensor_bytes[t]
                        + (cur - t_lb));
                    ag_tb_copy_2dst<kAgThrBidirWgThreads, kAgThrL2Hot>(
                        reinterpret_cast<const uint4*>(src_slot + buf_off), out_v4,
                        reinterpret_cast<uint4*>(peer_dst + buf_off), sub >> 4, wg_tid);
                    cur += sub;
                    buf_off += sub;
                    rem -= sub;
                }
            }
        };

        auto copy_slot_to_out = [&](const uint8_t* src_slot, int src_local,
                                    uint64_t v_off, size_t nbytes) {
            if constexpr (kSingleTensor) {
                uint4* out_v4 = reinterpret_cast<uint4*>(
                    output_u8 + static_cast<uint64_t>(src_local) * single_tensor_bytes + v_off);
                ag_tb_copy_1dst<kAgThrBidirWgThreads, kAgThrL2Hot>(
                    reinterpret_cast<const uint4*>(src_slot), out_v4, nbytes >> 4, wg_tid);
            } else {
                int t = find_tensor_byte(v_off);
                uint64_t cur = v_off;
                size_t buf_off = 0;
                size_t rem = nbytes;
                while (rem > 0) {
                    while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                        ++t;
                    }
                    const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                    const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                    uint4* out_v4 = reinterpret_cast<uint4*>(
                        reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                        + static_cast<uint64_t>(src_local) * s_tensor_bytes[t]
                        + (cur - t_lb));
                    ag_tb_copy_1dst<kAgThrBidirWgThreads, kAgThrL2Hot>(
                        reinterpret_cast<const uint4*>(src_slot + buf_off), out_v4, sub >> 4, wg_tid);
                    cur += sub;
                    buf_off += sub;
                    rem -= sub;
                }
            }
        };

        const uint64_t num_chunks = ceil_div<uint64_t>(wg_bytes, static_cast<uint64_t>(sub_bytes));
        uint64_t tx_seq = base_seq;
        uint64_t rx_seq = base_seq;

        for (uint64_t c0 = 0; c0 < num_chunks; c0 += static_cast<uint64_t>(win)) {
            const uint32_t cur_w = static_cast<uint32_t>(
                ag_min<uint64_t>(static_cast<uint64_t>(win), num_chunks - c0));

            // Hop 0: in_buf -> out_buf[local_rank] + next_wg_recv[slot].
            for (uint32_t w = 0; w < cur_w; ++w) {
                if (tx_seq + 1ull > static_cast<uint64_t>(ring_slots)) {
                    const uint64_t ack_target = tx_seq + 1ull - static_cast<uint64_t>(ring_slots);
                    if (wg_tid == 0u) {
                        ag_tb_wait_sig_ge(my_ack_sig, ack_target, "bidir_ack0",
                                          rank, sm_id, cuda_device_id);
                    }
                    ag_tb_wg_sync<kAgThrBidirWgThreads>(bar_id);
                }
                const uint64_t v_off = wg_start + (c0 + static_cast<uint64_t>(w)) * static_cast<uint64_t>(sub_bytes);
                const size_t nbytes = static_cast<size_t>(
                    ag_min<uint64_t>(static_cast<uint64_t>(sub_bytes), wg_end - v_off));
                const uint32_t out_m = static_cast<uint32_t>(tx_seq % static_cast<uint64_t>(ring_slots));
                copy_in_to_out_and_peer(next_wg_recv + static_cast<size_t>(out_m) * sub_bytes, v_off, nbytes);
                ag_tb_wg_sync<kAgThrBidirWgThreads>(bar_id);
                ++tx_seq;
                if (wg_tid == 0u) {
                    st_release_sys_global(next_data_sig, tx_seq);
                }
            }

            // Hops 1 .. kNumLocalRanks - 1: forward and/or store to out_buf[src_local].
            #pragma unroll
            for (int h = 1; h < kNumLocalRanks; ++h) {
                const int src_local = (wg == 0)
                    ? ((local_rank - h + kNumLocalRanks) % kNumLocalRanks)
                    : ((local_rank + h) % kNumLocalRanks);
                const bool is_last = (h == kNumLocalRanks - 1);

                for (uint32_t w = 0; w < cur_w; ++w) {
                    if (wg_tid == 0u) {
                        ag_tb_wait_sig_ge(my_data_sig, rx_seq + 1ull, "bidir_data",
                                          rank, sm_id, cuda_device_id);
                        if (!is_last && (tx_seq + 1ull > static_cast<uint64_t>(ring_slots))) {
                            const uint64_t ack_target = tx_seq + 1ull - static_cast<uint64_t>(ring_slots);
                            ag_tb_wait_sig_ge(my_ack_sig, ack_target, "bidir_ack",
                                              rank, sm_id, cuda_device_id);
                        }
                    }
                    ag_tb_wg_sync<kAgThrBidirWgThreads>(bar_id);

                    const uint64_t v_off = wg_start + (c0 + static_cast<uint64_t>(w)) * static_cast<uint64_t>(sub_bytes);
                    const size_t nbytes = static_cast<size_t>(
                        ag_min<uint64_t>(static_cast<uint64_t>(sub_bytes), wg_end - v_off));
                    const uint32_t in_m = static_cast<uint32_t>(rx_seq % static_cast<uint64_t>(ring_slots));
                    const uint8_t* in_slot = local_wg_recv + static_cast<size_t>(in_m) * sub_bytes;

                    if (!is_last) {
                        const uint32_t out_m = static_cast<uint32_t>(tx_seq % static_cast<uint64_t>(ring_slots));
                        uint8_t* out_slot = next_wg_recv + static_cast<size_t>(out_m) * sub_bytes;
                        copy_slot_to_out_and_peer(in_slot, out_slot, src_local, v_off, nbytes);
                        ag_tb_wg_sync<kAgThrBidirWgThreads>(bar_id);
                        ++rx_seq;
                        ++tx_seq;
                        if (wg_tid == 0u) {
                            st_release_sys_global(prev_ack_sig, rx_seq);
                            st_release_sys_global(next_data_sig, tx_seq);
                        }
                    } else {
                        copy_slot_to_out(in_slot, src_local, v_off, nbytes);
                        ag_tb_wg_sync<kAgThrBidirWgThreads>(bar_id);
                        ++rx_seq;
                        if (wg_tid == 0u) {
                            st_release_sys_global(prev_ack_sig, rx_seq);
                        }
                    }
                }
            }
        }

        if (wg_tid == 0u) {
            *my_base_seq = tx_seq;
            *my_last_sub = geom_key;
        }
    } else {
        // 512T 1-Hop Direct-Push: fused 1-pass v8.u32 broadcast to all remote peers + OOO drain.
        static_assert(kNumLocalRanks <= 16, "Direct-Push thread kernel supports up to 16 local ranks");
        constexpr int kNumPeers = kNumLocalRanks - 1;
        const size_t max_sub = (kNvlRecvArea / static_cast<size_t>(kNumLocalRanks)) & ~size_t(255);
        const size_t req_sub = (eff_sub_bytes >= 256ull)
            ? static_cast<size_t>(eff_sub_bytes & ~uint64_t(255))
            : size_t{131072};
        const size_t sub_bytes = ag_max<size_t>(size_t{256}, ag_min<size_t>(req_sub, max_sub));
        const size_t slot_stride = static_cast<size_t>(kNumLocalRanks) * sub_bytes;
        const uint32_t ring_slots = ag_min<uint32_t>(
            kAgThrRingCap,
            ag_max<uint32_t>(1u, static_cast<uint32_t>(kNvlRecvArea / slot_stride)));

        const size_t tid = static_cast<size_t>(threadIdx.x);
        uint64_t* my_sig_blk = ag_thr_direct_sig_block_local<kNumLocalRanks>(signal_buffer, sm_id);
        uint64_t* my_data_sig = my_sig_blk;
        uint64_t* my_ack_sig = my_sig_blk + kNumLocalRanks;
        uint64_t* my_base_seq = my_sig_blk + 2 * kNumLocalRanks;
        uint64_t* my_last_sub = my_sig_blk + 2 * kNumLocalRanks + 1;

        int peer_ranks[kNumPeers];
        uint8_t* peer_recv_base[kNumPeers];
        #pragma unroll
        for (int p = 0; p < kNumPeers; ++p) {
            const int r = (local_rank + 1 + p) % kNumLocalRanks;
            peer_ranks[p] = r;
            peer_recv_base[p] = nvl_p2p_ptr(buf.nvl_recv, buf.gin_base, s_p2p, r);
        }
        uint64_t* my_peer_data_sig = nullptr;
        uint64_t* my_peer_ack_sig = nullptr;
        if (static_cast<int>(tid) < kNumPeers) {
            const int my_sig_r = (local_rank + 1 + static_cast<int>(tid)) % kNumLocalRanks;
            my_peer_data_sig = nvl_p2p_u64(my_data_sig, buf.gin_base, s_p2p, my_sig_r) + local_rank;
            my_peer_ack_sig = nvl_p2p_u64(my_ack_sig, buf.gin_base, s_p2p, my_sig_r) + local_rank;
        }

        const uint64_t geom_key = (static_cast<uint64_t>(ring_slots) << 32)
            | static_cast<uint64_t>(sub_bytes);
        const uint64_t base_seq = *my_base_seq;
        const uint64_t last_geom = *my_last_sub;
        if (base_seq > 0ull && last_geom != geom_key) {
            if (tid == 0u) {
                #pragma unroll
                for (int p = 0; p < kNumPeers; ++p) {
                    ag_tb_wait_sig_ge(my_ack_sig + peer_ranks[p], base_seq, "tdir_geom_drain",
                                      rank, sm_id, cuda_device_id);
                }
            }
            __syncthreads();
        }

        auto push_chunk_to_all = [&](uint32_t m, uint64_t v_off, size_t nbytes) {
            const size_t peer_slot_off = static_cast<size_t>(m) * slot_stride
                + static_cast<size_t>(local_rank) * sub_bytes;
            if constexpr (kSingleTensor) {
                uint4* dst_peers[kNumPeers];
                #pragma unroll
                for (int p = 0; p < kNumPeers; ++p) {
                    dst_peers[p] = reinterpret_cast<uint4*>(peer_recv_base[p] + peer_slot_off);
                }
                const uint4* in_v4 = reinterpret_cast<const uint4*>(input_u8 + v_off);
                uint4* out_v4 = reinterpret_cast<uint4*>(
                    output_u8 + static_cast<uint64_t>(local_rank) * single_tensor_bytes + v_off);
                ag_tb_copy_bcast_peers<kAgThrBidirThreads, kAgThrL2Hot, kNumPeers>(
                    in_v4, out_v4, dst_peers, nbytes >> 4, tid);
            } else {
                int t = find_tensor_byte(v_off);
                uint64_t cur = v_off;
                size_t buf_off = 0;
                size_t rem = nbytes;
                while (rem > 0) {
                    while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                        ++t;
                    }
                    const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                    const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                    uint4* dst_peers[kNumPeers];
                    #pragma unroll
                    for (int p = 0; p < kNumPeers; ++p) {
                        dst_peers[p] = reinterpret_cast<uint4*>(peer_recv_base[p] + peer_slot_off + buf_off);
                    }
                    const uint4* in_v4 = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint8_t*>(s_input_ptrs[t]) + (cur - t_lb));
                    uint4* out_v4 = reinterpret_cast<uint4*>(
                        reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                        + static_cast<uint64_t>(local_rank) * s_tensor_bytes[t]
                        + (cur - t_lb));
                    ag_tb_copy_bcast_peers<kAgThrBidirThreads, kAgThrL2Hot, kNumPeers>(
                        in_v4, out_v4, dst_peers, sub >> 4, tid);
                    cur += sub;
                    buf_off += sub;
                    rem -= sub;
                }
            }
        };

        auto drain_peer_to_out = [&](const uint8_t* src_slot, int src_local,
                                     uint64_t v_off, size_t nbytes) {
            if constexpr (kSingleTensor) {
                uint4* out_v4 = reinterpret_cast<uint4*>(
                    output_u8 + static_cast<uint64_t>(src_local) * single_tensor_bytes + v_off);
                ag_tb_copy_1dst<kAgThrBidirThreads, kAgThrL2Hot>(
                    reinterpret_cast<const uint4*>(src_slot), out_v4, nbytes >> 4, tid);
            } else {
                int t = find_tensor_byte(v_off);
                uint64_t cur = v_off;
                size_t buf_off = 0;
                size_t rem = nbytes;
                while (rem > 0) {
                    while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                        ++t;
                    }
                    const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                    const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                    uint4* out_v4 = reinterpret_cast<uint4*>(
                        reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                        + static_cast<uint64_t>(src_local) * s_tensor_bytes[t]
                        + (cur - t_lb));
                    ag_tb_copy_1dst<kAgThrBidirThreads, kAgThrL2Hot>(
                        reinterpret_cast<const uint4*>(src_slot + buf_off), out_v4, sub >> 4, tid);
                    cur += sub;
                    buf_off += sub;
                    rem -= sub;
                }
            }
        };

        const uint64_t num_chunks = ceil_div<uint64_t>(my_bytes, static_cast<uint64_t>(sub_bytes));
        for (uint64_t s = 0; s < num_chunks; ++s) {
            const uint64_t step = base_seq + s + 1ull;
            const uint32_t m = static_cast<uint32_t>((base_seq + s) % static_cast<uint64_t>(ring_slots));
            const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(sub_bytes);
            const size_t nbytes = static_cast<size_t>(
                ag_min<uint64_t>(static_cast<uint64_t>(sub_bytes), sm_byte_end - v_off));

            if (step > static_cast<uint64_t>(ring_slots)) {
                const uint64_t ack_target = step - static_cast<uint64_t>(ring_slots);
                if (tid == 0u) {
                    #pragma unroll
                    for (int p = 0; p < kNumPeers; ++p) {
                        ag_tb_wait_sig_ge(my_ack_sig + peer_ranks[p], ack_target, "tdir_ack",
                                          rank, sm_id, cuda_device_id);
                    }
                }
                __syncthreads();
            }

            push_chunk_to_all(m, v_off, nbytes);
            __syncthreads();
            if (my_peer_data_sig != nullptr) {
                st_release_sys_global(my_peer_data_sig, step);
            }

            // Out-of-order batched drain of all kNumPeers remote ranks.
            uint32_t done_mask = 0u;
            int p_done = 0;
            int batch_idx = 0;
            const uint8_t* local_slot_base = buf.nvl_recv + static_cast<size_t>(m) * slot_stride;
            while (p_done < kNumPeers) {
                const int bslot = batch_idx & 1;
                if (tid == 0u) {
                    int cnt = 0;
                    const auto bt = clock64();
                    while (cnt == 0) {
                        #pragma unroll
                        for (int p = 0; p < kNumPeers; ++p) {
                            if ((done_mask & (1u << p)) != 0u) continue;
                            const int r = peer_ranks[p];
                            if (ld_acquire_sys_global(my_data_sig + r) >= step) {
                                done_mask |= (1u << p);
                                s_ready_list[bslot][cnt++] = r;
                            }
                        }
                        if (cnt == 0 && (clock64() - bt > NUM_TIMEOUT_CYCLES)) {
                            printf("[rank %d dev %d sm %u] ag_thr_direct timeout step=%llu done=%d/%d\n",
                                   rank, cuda_device_id, sm_id,
                                   static_cast<unsigned long long>(step), p_done, kNumPeers);
                            __trap();
                        }
                    }
                    s_ready_cnt[bslot] = cnt;
                }
                __syncthreads();
                const int cnt = s_ready_cnt[bslot];
                for (int bi = 0; bi < cnt; ++bi) {
                    const int r = s_ready_list[bslot][bi];
                    const uint8_t* peer_src = local_slot_base + static_cast<size_t>(r) * sub_bytes;
                    drain_peer_to_out(peer_src, r, v_off, nbytes);
                }
                p_done += cnt;
                ++batch_idx;
            }
            __syncthreads();
            if (my_peer_ack_sig != nullptr) {
                st_release_sys_global(my_peer_ack_sig, step);
            }
        }

        if (tid == 0u) {
            *my_base_seq = base_seq + num_chunks;
            *my_last_sub = geom_key;
        }
    }
}
