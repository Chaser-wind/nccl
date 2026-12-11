#pragma once

#include <pace_jit/rs/rs_common.cuh>

namespace pace_rs_cfg {
#ifndef PACE_RS_HAS_HYPERNODE_DIRECT
constexpr bool kUseHypernodeDirect = (kNumLocalRanks > 8);
#endif
}  // namespace pace_rs_cfg

// Expects `namespace pace_rs_cfg` constexpr specialization constants injected
// by the host JIT launcher before including this header:
//   kInIsBF16, kWireBF16, kMul, kOutMode, kAligned, kSingleTensor,
//   kNumLocalRanks, kNumRanks, kNumNodes, kUseWG, kWG, kTmaWG, kNvlRing,
//   kRdmaRing, kSlotBytes, kChunkBytes, kStages, kUseF8, kUseHypernodeDirect

namespace pace_rs {

template <int kStages>
struct alignas(128) RsTmaRingMeta {
    static_assert(kStages >= 2 && kStages <= 10, "RsTmaRingMeta requires 2 <= kStages <= 10");
    uint64_t empty[kStages];
    uint64_t full[kStages];
    uint64_t computed[kStages];
    uint64_t acc_done;
};

static_assert(sizeof(RsTmaRingMeta<10>) <= 256, "RsTmaRingMeta must fit within 256B header");

constexpr int kTmaLoadWarp = 0;
constexpr int kTmaStoreWarp = 1;
constexpr int kTmaComputeWarpBase = 2;
constexpr int kTmaComputeWarps = 2;
constexpr int kTmaComputeThreads = kTmaComputeWarps * 32;  // 64
constexpr int kTmaWgWarps = kTmaComputeWarpBase + kTmaComputeWarps;  // 4
constexpr int kTmaWgThreads = kTmaWgWarps * 32;  // 128

__device__ __forceinline__ void rs_tma_comp_sync(int comp_bar_id) {
    asm volatile("bar.sync %0, %1;" :: "r"(comp_bar_id), "n"(kTmaComputeThreads) : "memory");
}

template <bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, bool kNeedAvg>
__device__ __forceinline__ void rs_tma_compute_chunk(
    const uint8_t* smem_in_slot,
    uint8_t* smem_peer_slot,
    int chunk_elems,
    bool has_peer_in,
    bool is_final_out,
    int comp_tid,
    int comp_bar_id,
    float extra_mul,
    float post_scale) {
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    if constexpr (kWireBF16) {
        // BF16 -> BF16 wire -> BF16 out (8 BF16 per int4)
        const int n_vec8 = chunk_elems >> 3;
        const auto* in_v = reinterpret_cast<const int4*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<int4*>(smem_peer_slot);
        if (!has_peer_in) {
            const float s = is_final_out
                                ? ((kMul ? extra_mul : 1.0f) * (kNeedFinalScale ? post_scale : 1.0f))
                                : extra_mul;
            #pragma unroll 4
            for (int i = comp_tid; i < n_vec8; i += kTmaComputeThreads) {
                peer_v[i] = rs_bf16x8_scale(in_v[i], s);
            }
        } else if (is_final_out && kNeedFinalScale) {
            #pragma unroll 4
            for (int i = comp_tid; i < n_vec8; i += kTmaComputeThreads) {
                peer_v[i] = rs_bf16x8_reduce<kMul, true>(in_v[i], peer_v[i], extra_mul, post_scale);
            }
        } else {
            #pragma unroll 4
            for (int i = comp_tid; i < n_vec8; i += kTmaComputeThreads) {
                peer_v[i] = rs_bf16x8_reduce<kMul, false>(in_v[i], peer_v[i], extra_mul, 1.0f);
            }
        }
    } else if constexpr (kInIsBF16) {
        // BF16 -> FP32 wire -> FP32 out (4 elems per step: int2 in -> float4 wire/out)
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const int2*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<float4*>(smem_peer_slot);
        if (!has_peer_in) {
            const float s = is_final_out
                                ? ((kMul ? extra_mul : 1.0f) * (kNeedFinalScale ? post_scale : 1.0f))
                                : extra_mul;
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                float4 a = rs_bf16x4_to_f4(in_v[i]);
                if constexpr (kMul) {
                    a = rs_f4_scale(a, s);
                } else if (is_final_out && kNeedFinalScale) {
                    a = rs_f4_scale(a, s);
                }
                peer_v[i] = a;
            }
        } else if (is_final_out && kNeedFinalScale) {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                const float4 a = rs_bf16x4_to_f4(in_v[i]);
                peer_v[i] = rs_f4_reduce<kMul, true>(a, peer_v[i], extra_mul, post_scale);
            }
        } else {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                const float4 a = rs_bf16x4_to_f4(in_v[i]);
                peer_v[i] = rs_f4_reduce<kMul, false>(a, peer_v[i], extra_mul, 1.0f);
            }
        }
    } else if constexpr (!kOutIsBF16) {
        // FP32 -> FP32 wire -> FP32 out (4 FP32 per float4)
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<float4*>(smem_peer_slot);
        if (!has_peer_in) {
            const float s = is_final_out
                                ? ((kMul ? extra_mul : 1.0f) * (kNeedFinalScale ? post_scale : 1.0f))
                                : extra_mul;
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                peer_v[i] = rs_f4_scale(in_v[i], s);
            }
        } else if (is_final_out && kNeedFinalScale) {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                peer_v[i] = rs_f4_reduce<kMul, true>(in_v[i], peer_v[i], extra_mul, post_scale);
            }
        } else {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                peer_v[i] = rs_f4_reduce<kMul, false>(in_v[i], peer_v[i], extra_mul, 1.0f);
            }
        }
    } else {
        // FP32 -> FP32 wire -> BF16 out
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<float4*>(smem_peer_slot);
        if (!is_final_out) {
            if (!has_peer_in) {
                #pragma unroll 4
                for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                    peer_v[i] = rs_f4_scale(in_v[i], extra_mul);
                }
            } else {
                #pragma unroll 4
                for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                    peer_v[i] = rs_f4_reduce<kMul, false>(in_v[i], peer_v[i], extra_mul, 1.0f);
                }
            }
        } else {
            // Final FP32 -> BF16 cast: stage into registers + bar.sync before
            // repacking 8B int2 into smem_peer_slot so threads never overwrite
            // unread 16B float4s belonging to other threads.
            constexpr int kMaxF4PerThread = (16384 / 16) / kTmaComputeThreads;
            static_assert((16384 / 16) % kTmaComputeThreads == 0,
                          "kTmaComputeThreads must divide 1024 float4s per 16 KB chunk");
            int2 reg_out[kMaxF4PerThread];
            #pragma unroll
            for (int k = 0; k < kMaxF4PerThread; ++k) {
                const int idx = comp_tid + k * kTmaComputeThreads;
                if (idx < n_f4) {
                    const float4 a = in_v[idx];
                    float4 r;
                    if (has_peer_in) {
                        r = rs_f4_reduce<kMul, kNeedFinalScale>(a, peer_v[idx], extra_mul, post_scale);
                    } else {
                        const float s = (kMul ? extra_mul : 1.0f) * (kNeedFinalScale ? post_scale : 1.0f);
                        r = (kMul || kNeedFinalScale) ? rs_f4_scale(a, s) : a;
                    }
                    reg_out[k] = rs_f4_to_bf16x4(r);
                }
            }
            rs_tma_comp_sync(comp_bar_id);
            auto* out_v = reinterpret_cast<int2*>(smem_peer_slot);
            #pragma unroll
            for (int k = 0; k < kMaxF4PerThread; ++k) {
                const int idx = comp_tid + k * kTmaComputeThreads;
                if (idx < n_f4) {
                    out_v[idx] = reg_out[k];
                }
            }
        }
    }
}

// Wire-to-wire accumulation helper for Hypernode Direct-Push Recv(k >= 1):
// both smem_in_slot (running acc) and smem_peer_slot (incoming peer partial)
// are already in wire format with extra_mul applied.
template <bool kWireBF16, bool kOutIsBF16, bool kNeedFinalScale>
__device__ __forceinline__ void rs_tma_accum_wire_chunk(
    const uint8_t* smem_in_slot,
    uint8_t* smem_peer_slot,
    int chunk_elems,
    bool is_final_out,
    int comp_tid,
    int comp_bar_id,
    float post_scale) {
    if constexpr (kWireBF16) {
        const int n_vec8 = chunk_elems >> 3;
        const auto* in_v = reinterpret_cast<const int4*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<int4*>(smem_peer_slot);
        if (is_final_out && kNeedFinalScale) {
            #pragma unroll 4
            for (int i = comp_tid; i < n_vec8; i += kTmaComputeThreads) {
                peer_v[i] = rs_bf16x8_reduce<false, true>(in_v[i], peer_v[i], 1.0f, post_scale);
            }
        } else {
            #pragma unroll 4
            for (int i = comp_tid; i < n_vec8; i += kTmaComputeThreads) {
                peer_v[i] = rs_bf16x8_reduce<false, false>(in_v[i], peer_v[i], 1.0f, 1.0f);
            }
        }
    } else if constexpr (!kOutIsBF16) {
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<float4*>(smem_peer_slot);
        if (is_final_out && kNeedFinalScale) {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                peer_v[i] = rs_f4_reduce<false, true>(in_v[i], peer_v[i], 1.0f, post_scale);
            }
        } else {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                peer_v[i] = rs_f4_reduce<false, false>(in_v[i], peer_v[i], 1.0f, 1.0f);
            }
        }
    } else {
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<float4*>(smem_peer_slot);
        if (!is_final_out) {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                peer_v[i] = rs_f4_reduce<false, false>(in_v[i], peer_v[i], 1.0f, 1.0f);
            }
        } else {
            constexpr int kMaxF4PerThread = (16384 / 16) / kTmaComputeThreads;
            int2 reg_out[kMaxF4PerThread];
            #pragma unroll
            for (int k = 0; k < kMaxF4PerThread; ++k) {
                const int idx = comp_tid + k * kTmaComputeThreads;
                if (idx < n_f4) {
                    const float4 r = rs_f4_reduce<false, kNeedFinalScale>(
                        in_v[idx], peer_v[idx], 1.0f, post_scale);
                    reg_out[k] = rs_f4_to_bf16x4(r);
                }
            }
            rs_tma_comp_sync(comp_bar_id);
            auto* out_v = reinterpret_cast<int2*>(smem_peer_slot);
            #pragma unroll
            for (int k = 0; k < kMaxF4PerThread; ++k) {
                const int idx = comp_tid + k * kTmaComputeThreads;
                if (idx < n_f4) {
                    out_v[idx] = reg_out[k];
                }
            }
        }
    }
}

}  // namespace pace_rs

extern "C" __global__ void __launch_bounds__(pace_rs_cfg::kTmaWG * pace_rs::kTmaWgThreads, 1)
pace_reduce_scatter_tma_ring(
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
    int round_n,
    int rank,
    ncclDevComm devComm,
    int arrival_sig_base,
    int cuda_device_id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_rs;
    using namespace pace_rs_cfg;

    static_assert(kChunkBytes == 16384, "TMA RS ring kernel expects 16 KB wire chunks");
    static_assert(kSlotBytes >= static_cast<size_t>(kChunkBytes), "kSlotBytes must be >= kChunkBytes");
    static_assert(kTmaWG >= 1 && kTmaWG <= 2, "TMA RS ring kernel supports 1 or 2 TMA warp-groups per CTA");
    static_assert(kTmaWG <= kWG, "kTmaWG must not exceed allocated kWG slots");
    static_assert(kTmaWG == 1 || kUseWG, "kTmaWG > 1 requires kUseWG");

    constexpr bool kNeedAvg = (kOutMode == kOutModeAvg || kOutMode == kOutModeAvgCastBF16);
    constexpr bool kOutIsBF16 = (kOutMode == kOutModeCastBF16 || kOutMode == kOutModeAvgCastBF16);
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    constexpr size_t kInElemBytes = kInIsBF16 ? 2 : 4;
    constexpr size_t kWireElemBytes = kWireBF16 ? 2 : 4;
    constexpr size_t kOutElemBytes = kOutIsBF16 ? 2 : 4;

    // Work unit guarantees 16B alignment on input, wire, and output simultaneously.
    constexpr size_t kUnitElems = (kInIsBF16 || kOutIsBF16) ? 8 : 4;
    constexpr size_t kInUnitBytes = kUnitElems * kInElemBytes;
    constexpr size_t kWireUnitBytes = kUnitElems * kWireElemBytes;
    constexpr size_t kChunkUnits = static_cast<size_t>(kChunkBytes) / kWireUnitBytes;
    constexpr size_t kSlotUnits = kSlotBytes / kWireUnitBytes;

    constexpr bool kDirectActive = kUseHypernodeDirect && (kNumLocalRanks >= 2);
    constexpr size_t kWireChunkStride = static_cast<size_t>(kChunkBytes);
    constexpr size_t kInChunkStride = (kInIsBF16 && !kWireBF16 && !kDirectActive)
                                          ? (static_cast<size_t>(kChunkBytes) / 2)
                                          : static_cast<size_t>(kChunkBytes);
    constexpr size_t kWgSmemStride =
        256 + static_cast<size_t>(kStages) * (kWireChunkStride + kInChunkStride);

    constexpr bool kPureCopyStep0 = (!kMul) && (kInIsBF16 == kWireBF16);
    constexpr bool kPureCopySingleRank = (!kMul) && (kInIsBF16 == kOutIsBF16);

    const int node_id = rank / kNumLocalRanks;
    const int local_rank = rank % kNumLocalRanks;
    const int sm_id = static_cast<int>(blockIdx.x);
    const int num_sms = static_cast<int>(gridDim.x);

    rs_emit_arrival_beacon<kNumLocalRanks, kNumNodes>(
        devComm, rank, local_rank, node_id, arrival_sig_base);

    __shared__ int s_gin_lock;
    __shared__ uint64_t s_in_ptrs[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_prefix_units[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_rank_stride_bytes[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_total_units;

    if (threadIdx.x == 0) {
        s_gin_lock = 0;
    }
    if constexpr (!kSingleTensor) {
        for (int i = static_cast<int>(threadIdx.x); i < static_cast<int>(nargs); i += static_cast<int>(blockDim.x)) {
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
    }

    const int wg = (kTmaWG > 1) ? (static_cast<int>(threadIdx.x) / kTmaWgThreads) : 0;
    const int wg_tid = (kTmaWG > 1) ? (static_cast<int>(threadIdx.x) % kTmaWgThreads) : static_cast<int>(threadIdx.x);
    const int wg_warp = wg_tid >> 5;
    const int lane_id = wg_tid & 31;
    const int comp_tid = wg_tid - kTmaComputeWarpBase * 32;
    const int comp_bar_id = wg + 1;

    extern __shared__ uint8_t smem_dyn[];
    uint8_t* wg_smem = smem_dyn + static_cast<size_t>(wg) * kWgSmemStride;
    auto* mbar = reinterpret_cast<RsTmaRingMeta<kStages>*>(wg_smem);
    uint8_t* smem_peer_base = wg_smem + 256;
    uint8_t* smem_in_base = smem_peer_base + static_cast<size_t>(kStages) * kWireChunkStride;

    if (wg_tid == 0) {
        #pragma unroll
        for (int st = 0; st < kStages; ++st) {
            mbarrier_init(&mbar->empty[st], 1);
            mbarrier_init(&mbar->full[st], 1);
            mbarrier_init(&mbar->computed[st], 1);
        }
        mbarrier_init(&mbar->acc_done, 1);
        fence_barrier_init();
        #pragma unroll
        for (int st = 0; st < kStages; ++st) {
            mbarrier_arrive(&mbar->empty[st]);
        }
    }
    __syncthreads();

    const size_t total_units = kSingleTensor ? (per_rank_elems / kUnitElems) : s_total_units;
    size_t sm_u_start = 0, sm_u_end = 0;
    get_work_range<size_t>(total_units, num_sms, sm_id, sm_u_start, sm_u_end);
    const size_t sm_units = sm_u_end - sm_u_start;
    const size_t seg_batch = ceil_div<size_t>(sm_units, kSlotUnits);
    if (seg_batch == 0) {
        if (wg_tid == 0) {
            #pragma unroll
            for (int st = 0; st < kStages; ++st) {
                mbarrier_inval(&mbar->empty[st]);
                mbarrier_inval(&mbar->full[st]);
                mbarrier_inval(&mbar->computed[st]);
            }
            mbarrier_inval(&mbar->acc_done);
        }
        return;
    }

    const float inv_num_ranks = kNeedAvg ? (1.0f / static_cast<float>(kNumRanks)) : 1.0f;
    const float post_scale = (kNeedAvg ? inv_num_ranks : 1.0f) * (kMul ? extra_post_mul : 1.0f);

    const uint8_t* in_base = reinterpret_cast<const uint8_t*>(in_ptr);
    uint8_t* out_base = reinterpret_cast<uint8_t*>(out_ptr);
    const size_t in_rank_stride_bytes = per_rank_elems * kInElemBytes;

    // -------------------------------------------------------------------------
    // Shared 3-stage TMA pipeline step helpers (one per warp specialization)
    // -------------------------------------------------------------------------
    uint32_t load_iter = 0;
    uint32_t comp_iter = 0;
    uint32_t store_iter = 0;
    uint32_t full_phase_mask = 0;
    uint32_t acc_phase = 0;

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

    auto tma_load_in_chunk = [&](uint8_t* smem_dst, uint64_t* mbar_ptr, size_t u_off, size_t c_units, int wrank) {
        if constexpr (kSingleTensor) {
            const uint8_t* g_in = in_base + static_cast<size_t>(wrank) * in_rank_stride_bytes + u_off * kInUnitBytes;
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
                    + static_cast<size_t>(wrank) * s_rank_stride_bytes[t]
                    + (cur - t_lb) * kInUnitBytes;
                tma_load_1d(smem_dst + smem_off, g_in, mbar_ptr, sub_bytes, true);
                cur += sub_u;
                smem_off += static_cast<size_t>(sub_bytes);
                rem -= sub_u;
            }
        }
    };

    auto tma_load_step = [&](size_t seg_u_off,
                             int wrank,
                             const uint8_t* src_peer_seg,
                             size_t seg_units,
                             bool has_peer_in,
                             bool is_pure_copy) {
        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
        if (lane_id == 0) {
            for (uint32_t c = 0; c < num_chunks; ++c) {
                const uint32_t iter = load_iter + c;
                const uint32_t stage = iter % static_cast<uint32_t>(kStages);
                const uint32_t ephase = (iter / static_cast<uint32_t>(kStages)) & 1u;
                const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                const size_t c_units = (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
                const size_t c_elems = c_units * kUnitElems;
                const int in_bytes = static_cast<int>(c_elems * kInElemBytes);
                const int wire_bytes = static_cast<int>(c_elems * kWireElemBytes);

                mbarrier_wait_parity(&mbar->empty[stage], ephase);
                uint8_t* smem_peer_slot = smem_peer_base + static_cast<size_t>(stage) * kWireChunkStride;
                uint8_t* smem_in_slot = smem_in_base + static_cast<size_t>(stage) * kInChunkStride;

                if (is_pure_copy) {
                    mbarrier_arrive_and_expect_tx(&mbar->computed[stage], in_bytes);
                    tma_load_in_chunk(smem_peer_slot, &mbar->computed[stage], seg_u_off + c_u_off, c_units, wrank);
                } else if (!has_peer_in) {
                    mbarrier_arrive_and_expect_tx(&mbar->full[stage], in_bytes);
                    tma_load_in_chunk(smem_in_slot, &mbar->full[stage], seg_u_off + c_u_off, c_units, wrank);
                } else {
                    const uint8_t* g_peer = src_peer_seg + c_u_off * kWireUnitBytes;
                    mbarrier_arrive_and_expect_tx(&mbar->full[stage], in_bytes + wire_bytes);
                    tma_load_in_chunk(smem_in_slot, &mbar->full[stage], seg_u_off + c_u_off, c_units, wrank);
                    tma_load_1d(smem_peer_slot, g_peer, &mbar->full[stage], wire_bytes, true);
                }
            }
        }
        load_iter += num_chunks;
    };

    auto tma_load_wire_pair_step = [&](const uint8_t* src_acc_seg,
                                       const uint8_t* src_peer_seg,
                                       size_t seg_units) {
        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
        if (lane_id == 0) {
            for (uint32_t c = 0; c < num_chunks; ++c) {
                const uint32_t iter = load_iter + c;
                const uint32_t stage = iter % static_cast<uint32_t>(kStages);
                const uint32_t ephase = (iter / static_cast<uint32_t>(kStages)) & 1u;
                const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                const size_t c_units = (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
                const int wire_bytes = static_cast<int>(c_units * kWireUnitBytes);

                mbarrier_wait_parity(&mbar->empty[stage], ephase);
                uint8_t* smem_peer_slot = smem_peer_base + static_cast<size_t>(stage) * kWireChunkStride;
                uint8_t* smem_in_slot = smem_in_base + static_cast<size_t>(stage) * kInChunkStride;
                const uint8_t* g_acc = src_acc_seg + c_u_off * kWireUnitBytes;
                const uint8_t* g_peer = src_peer_seg + c_u_off * kWireUnitBytes;

                mbarrier_arrive_and_expect_tx(&mbar->full[stage], wire_bytes * 2);
                tma_load_1d(smem_in_slot, g_acc, &mbar->full[stage], wire_bytes, true);
                tma_load_1d(smem_peer_slot, g_peer, &mbar->full[stage], wire_bytes, true);
            }
        }
        load_iter += num_chunks;
    };

    auto tma_compute_step = [&](size_t seg_units,
                                bool has_peer_in,
                                bool is_final_out,
                                bool is_pure_copy) {
        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
        if (!is_pure_copy) {
            for (uint32_t c = 0; c < num_chunks; ++c) {
                const uint32_t iter = comp_iter + c;
                const uint32_t stage = iter % static_cast<uint32_t>(kStages);
                const uint32_t fphase = (full_phase_mask >> stage) & 1u;
                const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                const size_t c_units = (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
                const int c_elems = static_cast<int>(c_units * kUnitElems);

                mbarrier_wait_parity(&mbar->full[stage], fphase);
                full_phase_mask ^= (1u << stage);

                uint8_t* smem_peer_slot = smem_peer_base + static_cast<size_t>(stage) * kWireChunkStride;
                const uint8_t* smem_in_slot = smem_in_base + static_cast<size_t>(stage) * kInChunkStride;

                rs_tma_compute_chunk<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedAvg>(
                    smem_in_slot, smem_peer_slot, c_elems, has_peer_in, is_final_out,
                    comp_tid, comp_bar_id, extra_mul, post_scale);

                tma_store_fence();
                rs_tma_comp_sync(comp_bar_id);
                if (comp_tid == 0) {
                    mbarrier_arrive(&mbar->computed[stage]);
                }
            }
        }
        comp_iter += num_chunks;
    };

    auto tma_compute_wire_step = [&](size_t seg_units, bool is_final_out) {
        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
        for (uint32_t c = 0; c < num_chunks; ++c) {
            const uint32_t iter = comp_iter + c;
            const uint32_t stage = iter % static_cast<uint32_t>(kStages);
            const uint32_t fphase = (full_phase_mask >> stage) & 1u;
            const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
            const size_t c_units = (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
            const int c_elems = static_cast<int>(c_units * kUnitElems);

            mbarrier_wait_parity(&mbar->full[stage], fphase);
            full_phase_mask ^= (1u << stage);

            uint8_t* smem_peer_slot = smem_peer_base + static_cast<size_t>(stage) * kWireChunkStride;
            const uint8_t* smem_in_slot = smem_in_base + static_cast<size_t>(stage) * kInChunkStride;

            rs_tma_accum_wire_chunk<kWireBF16, kOutIsBF16, kNeedFinalScale>(
                smem_in_slot, smem_peer_slot, c_elems, is_final_out,
                comp_tid, comp_bar_id, post_scale);

            tma_store_fence();
            rs_tma_comp_sync(comp_bar_id);
            if (comp_tid == 0) {
                mbarrier_arrive(&mbar->computed[stage]);
            }
        }
        comp_iter += num_chunks;
    };

    auto tma_store_step = [&](uint8_t* dst_seg,
                              size_t seg_units,
                              bool is_final_out,
                              bool need_sys_fence) {
        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
        if (lane_id == 0) {
            constexpr uint32_t kStoreWait = (kStages >= 4) ? 2u : 1u;
            const size_t dst_unit_bytes = is_final_out ? (kUnitElems * kOutElemBytes) : kWireUnitBytes;
            for (uint32_t c = 0; c < num_chunks; ++c) {
                const uint32_t iter = store_iter + c;
                const uint32_t stage = iter % static_cast<uint32_t>(kStages);
                const uint32_t cphase = (iter / static_cast<uint32_t>(kStages)) & 1u;
                const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                const size_t c_units = (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
                const int store_bytes = static_cast<int>(c_units * dst_unit_bytes);

                mbarrier_wait_parity(&mbar->computed[stage], cphase);
                const uint8_t* smem_peer_slot = smem_peer_base + static_cast<size_t>(stage) * kWireChunkStride;
                tma_store_1d<true>(smem_peer_slot, dst_seg + c_u_off * dst_unit_bytes, store_bytes, true);
                tma_store_wait<static_cast<int>(kStoreWait)>();
                if (c >= kStoreWait) {
                    const uint32_t done_stage = (iter - kStoreWait) % static_cast<uint32_t>(kStages);
                    mbarrier_arrive(&mbar->empty[done_stage]);
                }
            }
            if (need_sys_fence) {
                rs_tma_drain_and_fence<true>();
            } else {
                rs_tma_drain_and_fence<false>();
            }
            const uint32_t tail_drain = (num_chunks < kStoreWait) ? num_chunks : kStoreWait;
            for (uint32_t t = 0; t < tail_drain; ++t) {
                const uint32_t done_stage = (store_iter + num_chunks - tail_drain + t) % static_cast<uint32_t>(kStages);
                mbarrier_arrive(&mbar->empty[done_stage]);
            }
        }
        store_iter += num_chunks;
    };

    // =========================================================================
    // Mode 1: Single-Rank Fast Copy / Scale / Cast (single or multi-tensor)
    // =========================================================================
    if constexpr (kNumRanks == 1) {
        for (size_t s = static_cast<size_t>(wg); s < seg_batch; s += static_cast<size_t>(kTmaWG)) {
            const size_t seg_u_off = sm_u_start + s * kSlotUnits;
            const size_t seg_units = (sm_u_end - seg_u_off) < kSlotUnits ? (sm_u_end - seg_u_off) : kSlotUnits;
            uint8_t* dst_out = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

            if (wg_warp == kTmaLoadWarp) {
                tma_load_step(seg_u_off, 0, nullptr, seg_units, false, kPureCopySingleRank);
            } else if (wg_warp == kTmaStoreWarp) {
                tma_store_step(dst_out, seg_units, true, false);
            } else {
                tma_compute_step(seg_units, false, true, kPureCopySingleRank);
            }
        }
    }
    // =========================================================================
    // Mode 2: Single-Node NVLink (Hypernode Direct-Push or Bidirectional Ring)
    // =========================================================================
    else if constexpr (kNumNodes == 1 && kNumLocalRanks > 1) {
        if constexpr (kUseHypernodeDirect) {
            constexpr bool kNeedScratchAcc = (!kInIsBF16 && kOutIsBF16 && kNumLocalRanks > 2);
            constexpr int kDirectRing = (kNeedScratchAcc && kNvlRing > 1)
                                            ? (kNvlRing - 1)
                                            : (kNvlRing > 0 ? kNvlRing : 1);
            constexpr int kPeers = kNumLocalRanks - 1;
            constexpr int kLead = ((kDirectRing - 1) < kPeers) ? (kDirectRing - 1) : kPeers;
            static_assert(!(kUseHypernodeDirect && kNumNodes == 1 && kNumLocalRanks > 1) || kDirectRing >= 1,
                          "RS Hypernode Direct-Push requires kDirectRing >= 1");

            const uint64_t gstart = __ldg(
                rs_direct_gstart_ptr<kNumLocalRanks, kWG, kNvlRing>(
                    local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg));

            size_t my_segs = 0;
            uint64_t seg_seq = gstart;
            for (size_t s = static_cast<size_t>(wg); s < seg_batch; s += static_cast<size_t>(kTmaWG)) {
                ++my_segs;
                const size_t seg_u_off = sm_u_start + s * kSlotUnits;
                const size_t seg_units = (sm_u_end - seg_u_off) < kSlotUnits ? (sm_u_end - seg_u_off) : kSlotUnits;
                uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);
                uint8_t* acc_seg = kNeedScratchAcc
                                       ? rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                             gin_win_ptr, sm_id, wg, kNvlRing - 1)
                                       : dst_out_seg;
                const uint64_t gstep_base = seg_seq * static_cast<uint64_t>(kPeers);

                auto do_send = [&](int k) {
                    const uint64_t gstep = gstep_base + static_cast<uint64_t>(k);
                    const int m = static_cast<int>(gstep % static_cast<uint64_t>(kDirectRing));
                    const uint64_t ep = gstep / static_cast<uint64_t>(kDirectRing) + 1ULL;
                    const int d = rs_hypernode_shift<kNumLocalRanks>(sm_id, wg, k);
                    const int dst_local = (local_rank + d) % kNumLocalRanks;

                    if (wg_warp == kTmaLoadWarp) {
                        tma_load_step(seg_u_off, dst_local, nullptr, seg_units, false, kPureCopyStep0);
                    } else if (wg_warp == kTmaStoreWarp) {
                        if (lane_id == 0 && ep > 1ULL) {
                            const uint64_t* dst_free_ptr = rs_direct_slot_free_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                            rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                dst_free_ptr, ep - 1ULL, rank, dst_local, cuda_device_id, "hd_free", k,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        uint8_t* dst_seg = rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                            dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                        tma_store_step(dst_seg, seg_units, false, false);
                        if (lane_id == 0) {
                            uint64_t* dst_data_ptr = rs_direct_data_sig_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                            st_release_sys_global(dst_data_ptr, ep);
                        }
                    } else {
                        tma_compute_step(seg_units, false, false, kPureCopyStep0);
                    }
                };

                auto do_recv = [&](int k) {
                    const uint64_t gstep = gstep_base + static_cast<uint64_t>(k);
                    const int m = static_cast<int>(gstep % static_cast<uint64_t>(kDirectRing));
                    const uint64_t ep = gstep / static_cast<uint64_t>(kDirectRing) + 1ULL;
                    const int d = rs_hypernode_shift<kNumLocalRanks>(sm_id, wg, k);
                    const int src_local = (local_rank - d + kNumLocalRanks) % kNumLocalRanks;
                    const bool is_first_recv = (k == 0);
                    const bool is_final_out = (k == kPeers - 1);

                    if (wg_warp == kTmaLoadWarp) {
                        if (lane_id == 0) {
                            const uint64_t* my_data_ptr = rs_direct_data_sig_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                            rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                my_data_ptr, ep, rank, src_local, cuda_device_id, "hd_data", k,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                            if (!is_first_recv) {
                                mbarrier_wait_parity(&mbar->acc_done, acc_phase);
                                acc_phase ^= 1u;
                            }
                        }
                        const uint8_t* src_peer = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                            gin_win_ptr, sm_id, wg, m);
                        if (is_first_recv) {
                            tma_load_step(seg_u_off, local_rank, src_peer, seg_units, true, false);
                        } else {
                            tma_load_wire_pair_step(acc_seg, src_peer, seg_units);
                        }
                    } else if (wg_warp == kTmaStoreWarp) {
                        uint8_t* dst_seg = is_final_out ? dst_out_seg : acc_seg;
                        tma_store_step(dst_seg, seg_units, is_final_out, false);
                        if (lane_id == 0) {
                            if (!is_final_out) {
                                mbarrier_arrive(&mbar->acc_done);
                            }
                            uint64_t* my_free_ptr = rs_direct_slot_free_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                            st_release_sys_global(my_free_ptr, ep);
                        }
                    } else {
                        if (is_first_recv) {
                            tma_compute_step(seg_units, true, is_final_out, false);
                        } else {
                            tma_compute_wire_step(seg_units, is_final_out);
                        }
                    }
                };

                if constexpr (kLead == 0) {
                    for (int k = 0; k < kPeers; ++k) {
                        do_send(k);
                        do_recv(k);
                    }
                } else {
                    for (int k = 0; k < kLead; ++k) {
                        do_send(k);
                    }
                    for (int k = kLead; k < kPeers; ++k) {
                        do_recv(k - kLead);
                        do_send(k);
                    }
                    for (int k = kPeers - kLead; k < kPeers; ++k) {
                        do_recv(k);
                    }
                }
                ++seg_seq;
            }

            __syncthreads();
            if (wg_tid == 0 && my_segs > 0) {
                st_na_global(
                    rs_direct_gstart_ptr<kNumLocalRanks, kWG, kNvlRing>(
                        local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg),
                    gstart + static_cast<uint64_t>(my_segs));
            }
        } else {
            const uint64_t gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg));
            const bool ccw = (num_sms >= 2) && ((sm_id & 1) != 0);
            const int nvl_next = ccw
                                     ? (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1))
                                     : (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1));
            const int nvl_prev = ccw
                                     ? (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1))
                                     : (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1));
            const int wrank_init = ccw
                                       ? (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1))
                                       : (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1));

            uint64_t prev_sig = gstart * static_cast<uint64_t>(kNumLocalRanks - 1);
            uint64_t next_ack = gstart * static_cast<uint64_t>(kNumLocalRanks - 1);

            const uint64_t* data_sig_ld = rs_intra_data_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            const uint64_t* ack_sig_ld = rs_intra_ack_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg);
            uint64_t* data_sig_st = rs_intra_data_sig_ptr<kWG>(nvl_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            uint64_t* ack_sig_st = rs_intra_ack_sig_ptr<kWG>(nvl_prev, local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg);

            size_t my_segs = 0;
            for (size_t s = static_cast<size_t>(wg); s < seg_batch; s += static_cast<size_t>(kTmaWG)) {
                ++my_segs;
                const size_t seg_u_off = sm_u_start + s * kSlotUnits;
                const size_t seg_units = (sm_u_end - seg_u_off) < kSlotUnits ? (sm_u_end - seg_u_off) : kSlotUnits;
                uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                int wrank = wrank_init;
                for (int _w = 0; _w < kNumLocalRanks; ++_w) {
                    const bool has_peer_in = (_w != 0);
                    const bool is_final_out = (_w == kNumLocalRanks - 1);
                    const bool is_pure_copy = (!has_peer_in) && kPureCopyStep0;

                    if (has_peer_in) {
                        prev_sig += 1;
                    }
                    const int read_slot = static_cast<int>(prev_sig % static_cast<uint64_t>(kNvlRing));

                    const uint64_t ack_before = next_ack;
                    if (!is_final_out) {
                        next_ack += 1;
                    }
                    const int write_slot = static_cast<int>(next_ack % static_cast<uint64_t>(kNvlRing));

                    if (wg_warp == kTmaLoadWarp) {
                        const uint8_t* src_peer = nullptr;
                        if (has_peer_in) {
                            if (lane_id == 0) {
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    data_sig_ld, prev_sig, rank, nvl_prev, cuda_device_id, "_w", _w,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            src_peer = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                gin_win_ptr, sm_id, wg, read_slot);
                        }
                        tma_load_step(seg_u_off, wrank, src_peer, seg_units, has_peer_in, is_pure_copy);
                    } else if (wg_warp == kTmaStoreWarp) {
                        uint8_t* dst_seg = dst_out_seg;
                        if (!is_final_out) {
                            if (lane_id == 0 && ack_before >= static_cast<uint64_t>(kNvlRing)) {
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    ack_sig_ld, ack_before - static_cast<uint64_t>(kNvlRing) + 1ULL,
                                    rank, nvl_next, cuda_device_id, "_w_ack", _w,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            dst_seg = rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                nvl_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, write_slot);
                        }
                        tma_store_step(dst_seg, seg_units, is_final_out, false);
                        if (lane_id == 0) {
                            if (has_peer_in) {
                                st_release_sys_global(ack_sig_st, prev_sig);
                            }
                            if (!is_final_out) {
                                st_release_sys_global(data_sig_st, next_ack);
                            }
                        }
                    } else {
                        tma_compute_step(seg_units, has_peer_in, is_final_out, is_pure_copy);
                    }

                    wrank = ccw
                                ? (wrank == kNumLocalRanks - 1 ? 0 : (wrank + 1))
                                : (wrank == 0 ? (kNumLocalRanks - 1) : (wrank - 1));
                }
            }

            __syncthreads();
            if (wg_tid == 0 && my_segs > 0) {
                st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg),
                             gstart + static_cast<uint64_t>(my_segs));
            }
        }
    }
    // =========================================================================
    // Mode 3: Pure-Inter Bidirectional Pipelined RDMA Ring (num_nodes > 1, Nlr == 1)
    //   - kTmaWG independent WGs (default 2 when use_wg=true)
    //   - Bidirectional across SMs (even sm_id CW, odd sm_id CCW)
    //   - Lead-ahead / windowed RDMA pipelining via rs_for_each_sn
    // =========================================================================
    else if constexpr (kNumNodes > 1 && kNumLocalRanks == 1) {
        ncclGin gin{devComm, sm_id};
        ncclTeam world = ncclTeamWorld(devComm);

        const uint64_t gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg));
        const bool ccw = (num_sms >= 2) && (kNumRanks >= 2) && ((sm_id & 1) != 0);
        const int rdma_next = ccw
                                  ? (rank == 0 ? (kNumRanks - 1) : (rank - 1))
                                  : (rank == kNumRanks - 1 ? 0 : (rank + 1));
        const int rdma_prev = ccw
                                  ? (rank == kNumRanks - 1 ? 0 : (rank + 1))
                                  : (rank == 0 ? (kNumRanks - 1) : (rank - 1));
        const uint32_t data_sig_idx = rs_inter_data_sig_idx<kWG>(sm_id, wg);
        const uint32_t ack_sig_idx = rs_inter_ack_sig_idx<kWG>(sm_id, wg);

        constexpr size_t kMinSlotUnits = ceil_div<size_t>(32768ULL, kWireUnitBytes);
        size_t eff_slot_units = kSlotUnits;
        constexpr size_t kTargetSegs = static_cast<size_t>(kTmaWG) * 4ULL;
        if (sm_units > 0 && sm_units < kSlotUnits * kTargetSegs) {
            eff_slot_units = ceil_div<size_t>(sm_units, kTargetSegs);
            if (eff_slot_units < kMinSlotUnits) eff_slot_units = kMinSlotUnits;
            if (eff_slot_units > kSlotUnits) eff_slot_units = kSlotUnits;
        }
        const size_t mode3_seg_batch = (sm_units > 0) ? ceil_div<size_t>(sm_units, eff_slot_units) : 0ULL;

        const size_t my_segs = (static_cast<size_t>(wg) < mode3_seg_batch)
                                   ? ((mode3_seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kTmaWG) - 1) /
                                      static_cast<size_t>(kTmaWG))
                                   : 0ULL;

        rs_for_each_sn<kNumNodes, kRdmaRing>(
            gstart, my_segs,
            [&](size_t s_idx, int _w, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                const size_t s = static_cast<size_t>(wg) + s_idx * static_cast<size_t>(kTmaWG);
                const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                const size_t seg_units = (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                const bool has_peer_in = (_w != 0);
                const bool is_final_out = (_w == kNumRanks - 1);
                const bool is_pure_copy = (!has_peer_in) && kPureCopyStep0;

                const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                const int read_slot = static_cast<int>(rdma_recv_sig % static_cast<uint64_t>(kRdmaRing));

                const uint64_t ack_before = rdma_push_seq;
                const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                const int write_slot = static_cast<int>(rdma_put_sig % static_cast<uint64_t>(kRdmaRing));

                const int wrank = ccw
                                      ? ((rank + 1 + _w) % kNumRanks)
                                      : ((rank - 1 - _w + 2 * kNumRanks) % kNumRanks);

                if (wg_warp == kTmaLoadWarp) {
                    const uint8_t* src_peer = nullptr;
                    if (has_peer_in) {
                        if (lane_id == 0) {
                            rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                gin, data_sig_idx, rdma_recv_sig, rank, rdma_prev, cuda_device_id, "_w", _w,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        src_peer = rs_rdma_recv_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                            gin_win_ptr, num_sms, sm_id, wg, read_slot);
                    }
                    tma_load_step(seg_u_off, wrank, src_peer, seg_units, has_peer_in, is_pure_copy);
                } else if (wg_warp == kTmaStoreWarp) {
                    uint8_t* dst_seg = dst_out_seg;
                    if (!is_final_out) {
                        if (lane_id == 0 && ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                            rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                gin, ack_sig_idx, ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                                rank, rdma_next, cuda_device_id, "_w_ack", _w,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        dst_seg = rs_rdma_send_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                            gin_win_ptr, num_sms, sm_id, wg, write_slot);
                    }
                    tma_store_step(dst_seg, seg_units, is_final_out, !is_final_out);
                    if (lane_id == 0) {
                        if (has_peer_in) {
                            if constexpr (kTmaWG > 1) rs_gin_lock(&s_gin_lock);
                            gin.signal(world, rdma_prev, ncclGin_SignalInc{ack_sig_idx});
                            if constexpr (kTmaWG > 1) rs_gin_unlock(&s_gin_lock);
                        }
                        if (!is_final_out) {
                            const size_t dst_off = rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                num_sms, sm_id, wg, write_slot);
                            const size_t src_off = rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                num_sms, sm_id, wg, write_slot);
                            if constexpr (kTmaWG > 1) rs_gin_lock(&s_gin_lock);
                            gin.put(world, rdma_next, gin_win, dst_off, gin_win, src_off,
                                    seg_wire_bytes, ncclGin_SignalInc{data_sig_idx});
                            if constexpr (kTmaWG > 1) rs_gin_unlock(&s_gin_lock);
                        }
                    }
                } else {
                    tma_compute_step(seg_units, has_peer_in, is_final_out, is_pure_copy);
                }
            });

        __syncthreads();
        if (wg_tid == 0 && my_segs > 0) {
            st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg),
                         gstart + static_cast<uint64_t>(my_segs));
        }
    }
    // =========================================================================
    // Mode 4: Mixed Outer Rail-Aligned RDMA Ring + Inner NVL (Direct-Push or Ring)
    // =========================================================================
    else if constexpr (kNumNodes > 1 && kNumLocalRanks > 1) {
        ncclGin gin{devComm, sm_id};
        ncclTeam world = ncclTeamWorld(devComm);

        const int rdma_next_node = (node_id == kNumNodes - 1) ? 0 : (node_id + 1);
        const int rdma_prev_node = (node_id == 0) ? (kNumNodes - 1) : (node_id - 1);
        const int rdma_next_peer = rdma_next_node * kNumLocalRanks + local_rank;
        const int rdma_prev_peer = rdma_prev_node * kNumLocalRanks + local_rank;

        const uint32_t rdma_data_sig_idx = rs_inter_data_sig_idx<kWG>(sm_id, wg);
        const uint32_t rdma_ack_sig_idx = rs_inter_ack_sig_idx<kWG>(sm_id, wg);

        const size_t my_segs = (static_cast<size_t>(wg) < seg_batch)
                                   ? ((seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kTmaWG) - 1) /
                                      static_cast<size_t>(kTmaWG))
                                   : 0ULL;

        if constexpr (kUseHypernodeDirect) {
            constexpr bool kNeedScratchAcc = (!kInIsBF16 && kOutIsBF16);
            constexpr int kDirectRing = (kNeedScratchAcc && kNvlRing > 1)
                                            ? (kNvlRing - 1)
                                            : (kNvlRing > 0 ? kNvlRing : 1);
            constexpr int kPeers = kNumLocalRanks - 1;
            constexpr int kLead = ((kDirectRing - 1) < kPeers) ? (kDirectRing - 1) : kPeers;
            static_assert(!(kUseHypernodeDirect && kNumNodes > 1 && kNumLocalRanks > 1) || kDirectRing >= 1,
                          "RS Multi-Node Hypernode Direct-Push requires kDirectRing >= 1");

            const uint64_t gstart = __ldg(
                rs_direct_gstart_ptr<kNumLocalRanks, kWG, kNvlRing>(
                    local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg));
            uint64_t nvl_step = gstart * static_cast<uint64_t>(kNumNodes);

            rs_for_each_sn<kNumNodes, kRdmaRing>(
                gstart, my_segs,
                [&](size_t s_idx, int _n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                    const size_t s = static_cast<size_t>(wg) + s_idx * static_cast<size_t>(kTmaWG);
                    const size_t seg_u_off = sm_u_start + s * kSlotUnits;
                    const size_t seg_units = (sm_u_end - seg_u_off) < kSlotUnits ? (sm_u_end - seg_u_off) : kSlotUnits;
                    const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                    uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                    const bool has_rdma_in = (_n != 0);
                    const bool has_rdma_out = (_n != kNumNodes - 1);

                    const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                    const int rdma_read_slot = static_cast<int>(rdma_recv_sig % static_cast<uint64_t>(kRdmaRing));
                    const uint64_t rdma_ack_before = rdma_push_seq;
                    const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                    const int rdma_write_slot = static_cast<int>(rdma_put_sig % static_cast<uint64_t>(kRdmaRing));

                    const int wnode = (node_id - 1 - _n + 2 * kNumNodes) % kNumNodes;
                    const int self_shard = wnode * kNumLocalRanks + local_rank;

                    uint8_t* rdma_send_seg = has_rdma_out
                                                 ? rs_rdma_send_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                                       gin_win_ptr, num_sms, sm_id, wg, rdma_write_slot)
                                                 : dst_out_seg;
                    uint8_t* final_seg = has_rdma_out ? rdma_send_seg : dst_out_seg;
                    uint8_t* acc_seg = has_rdma_out
                                           ? rdma_send_seg
                                           : (kNeedScratchAcc
                                                  ? rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                                        gin_win_ptr, sm_id, wg, kNvlRing - 1)
                                                  : dst_out_seg);

                    const uint64_t gstep_base = nvl_step * static_cast<uint64_t>(kPeers);
                    ++nvl_step;

                    // Wait RDMA send slot availability once before first write to acc_seg (when has_rdma_out).
                    bool rdma_send_ready = !has_rdma_out;
                    auto ensure_rdma_send_ready = [&]() {
                        if (!rdma_send_ready) {
                            if (lane_id == 0 && rdma_ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                    gin, rdma_ack_sig_idx, rdma_ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                                    rank, rdma_next_peer, cuda_device_id, "_n_ack", _n,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            rdma_send_ready = true;
                        }
                    };

                    // If has_rdma_in, fold in[self_shard] + rdma_recv -> acc_seg and ack rdma_prev immediately.
                    if (has_rdma_in) {
                        if (wg_warp == kTmaLoadWarp) {
                            if (lane_id == 0) {
                                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                    gin, rdma_data_sig_idx, rdma_recv_sig, rank, rdma_prev_peer,
                                    cuda_device_id, "_n", _n,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            const uint8_t* src_rdma = rs_rdma_recv_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                gin_win_ptr, num_sms, sm_id, wg, rdma_read_slot);
                            tma_load_step(seg_u_off, self_shard, src_rdma, seg_units, true, false);
                        } else if (wg_warp == kTmaStoreWarp) {
                            ensure_rdma_send_ready();
                            tma_store_step(acc_seg, seg_units, false, false);
                            if (lane_id == 0) {
                                mbarrier_arrive(&mbar->acc_done);
                                if constexpr (kTmaWG > 1) rs_gin_lock(&s_gin_lock);
                                gin.signal(world, rdma_prev_peer, ncclGin_SignalInc{rdma_ack_sig_idx});
                                if constexpr (kTmaWG > 1) rs_gin_unlock(&s_gin_lock);
                            }
                        } else {
                            tma_compute_step(seg_units, true, false, false);
                        }
                    }

                    auto do_send = [&](int k) {
                        const uint64_t gstep = gstep_base + static_cast<uint64_t>(k);
                        const int m = static_cast<int>(gstep % static_cast<uint64_t>(kDirectRing));
                        const uint64_t ep = gstep / static_cast<uint64_t>(kDirectRing) + 1ULL;
                        const int d = rs_hypernode_shift<kNumLocalRanks>(sm_id, wg, k);
                        const int dst_local = (local_rank + d) % kNumLocalRanks;
                        const int dst_shard = wnode * kNumLocalRanks + dst_local;

                        if (wg_warp == kTmaLoadWarp) {
                            tma_load_step(seg_u_off, dst_shard, nullptr, seg_units, false, kPureCopyStep0);
                        } else if (wg_warp == kTmaStoreWarp) {
                            if (lane_id == 0 && ep > 1ULL) {
                                const uint64_t* dst_free_ptr = rs_direct_slot_free_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                    dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    dst_free_ptr, ep - 1ULL, rank, node_id * kNumLocalRanks + dst_local,
                                    cuda_device_id, "hd_free", k,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            uint8_t* dst_seg = rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                            tma_store_step(dst_seg, seg_units, false, false);
                            if (lane_id == 0) {
                                uint64_t* dst_data_ptr = rs_direct_data_sig_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                    dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                                st_release_sys_global(dst_data_ptr, ep);
                            }
                        } else {
                            tma_compute_step(seg_units, false, false, kPureCopyStep0);
                        }
                    };

                    auto do_recv = [&](int k) {
                        const uint64_t gstep = gstep_base + static_cast<uint64_t>(k);
                        const int m = static_cast<int>(gstep % static_cast<uint64_t>(kDirectRing));
                        const uint64_t ep = gstep / static_cast<uint64_t>(kDirectRing) + 1ULL;
                        const int d = rs_hypernode_shift<kNumLocalRanks>(sm_id, wg, k);
                        const int src_local = (local_rank - d + kNumLocalRanks) % kNumLocalRanks;
                        const bool fold_self_input = (!has_rdma_in) && (k == 0);
                        const bool is_last_k = (k == kPeers - 1);
                        const bool is_final_out = is_last_k && (!has_rdma_out);
                        const bool writes_rdma_now = is_last_k && has_rdma_out;

                        if (wg_warp == kTmaLoadWarp) {
                            if (lane_id == 0) {
                                const uint64_t* my_data_ptr = rs_direct_data_sig_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                    local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    my_data_ptr, ep, rank, node_id * kNumLocalRanks + src_local,
                                    cuda_device_id, "hd_data", k,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                                if (!fold_self_input) {
                                    mbarrier_wait_parity(&mbar->acc_done, acc_phase);
                                    acc_phase ^= 1u;
                                }
                            }
                            const uint8_t* src_peer = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                gin_win_ptr, sm_id, wg, m);
                            if (fold_self_input) {
                                tma_load_step(seg_u_off, self_shard, src_peer, seg_units, true, false);
                            } else {
                                tma_load_wire_pair_step(acc_seg, src_peer, seg_units);
                            }
                        } else if (wg_warp == kTmaStoreWarp) {
                            ensure_rdma_send_ready();
                            uint8_t* dst_seg = is_last_k ? final_seg : acc_seg;
                            tma_store_step(dst_seg, seg_units, is_final_out, writes_rdma_now);
                            if (lane_id == 0) {
                                if (!is_last_k) {
                                    mbarrier_arrive(&mbar->acc_done);
                                }
                                uint64_t* my_free_ptr = rs_direct_slot_free_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                    local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                                st_release_sys_global(my_free_ptr, ep);
                                if (writes_rdma_now) {
                                    const size_t dst_off = rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                        num_sms, sm_id, wg, rdma_write_slot);
                                    const size_t src_off = rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                        num_sms, sm_id, wg, rdma_write_slot);
                                    if constexpr (kTmaWG > 1) rs_gin_lock(&s_gin_lock);
                                    gin.put(world, rdma_next_peer, gin_win, dst_off, gin_win, src_off,
                                            seg_wire_bytes, ncclGin_SignalInc{rdma_data_sig_idx});
                                    if constexpr (kTmaWG > 1) rs_gin_unlock(&s_gin_lock);
                                }
                            }
                        } else {
                            if (fold_self_input) {
                                tma_compute_step(seg_units, true, is_final_out, false);
                            } else {
                                tma_compute_wire_step(seg_units, is_final_out);
                            }
                        }
                    };

                    if constexpr (kLead == 0) {
                        for (int k = 0; k < kPeers; ++k) {
                            do_send(k);
                            do_recv(k);
                        }
                    } else {
                        for (int k = 0; k < kLead; ++k) {
                            do_send(k);
                        }
                        for (int k = kLead; k < kPeers; ++k) {
                            do_recv(k - kLead);
                            do_send(k);
                        }
                        for (int k = kPeers - kLead; k < kPeers; ++k) {
                            do_recv(k);
                        }
                    }
                });

            __syncthreads();
            if (wg_tid == 0 && my_segs > 0) {
                st_na_global(
                    rs_direct_gstart_ptr<kNumLocalRanks, kWG, kNvlRing>(
                        local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg),
                    gstart + static_cast<uint64_t>(my_segs));
            }
        } else {
            const uint64_t gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg));

            const int nvl_next_local = (local_rank == kNumLocalRanks - 1) ? 0 : (local_rank + 1);
            const int nvl_prev_local = (local_rank == 0) ? (kNumLocalRanks - 1) : (local_rank - 1);
            const int nvl_next_peer = node_id * kNumLocalRanks + nvl_next_local;
            const int nvl_prev_peer = node_id * kNumLocalRanks + nvl_prev_local;

            const uint64_t* nvl_data_sig_ld = rs_intra_data_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            const uint64_t* nvl_ack_sig_ld = rs_intra_ack_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg);
            uint64_t* nvl_data_sig_st = rs_intra_data_sig_ptr<kWG>(nvl_next_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            uint64_t* nvl_ack_sig_st = rs_intra_ack_sig_ptr<kWG>(nvl_prev_local, local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg);

            uint64_t nvl_prev_sig = gstart * static_cast<uint64_t>(kNumNodes * (kNumLocalRanks - 1));
            uint64_t nvl_next_ack = gstart * static_cast<uint64_t>(kNumNodes * (kNumLocalRanks - 1));

            rs_for_each_sn<kNumNodes, kRdmaRing>(
                gstart, my_segs,
                [&](size_t s_idx, int _n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                    const size_t s = static_cast<size_t>(wg) + s_idx * static_cast<size_t>(kTmaWG);
                    const size_t seg_u_off = sm_u_start + s * kSlotUnits;
                    const size_t seg_units = (sm_u_end - seg_u_off) < kSlotUnits ? (sm_u_end - seg_u_off) : kSlotUnits;
                    const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                    uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                    const bool has_rdma_in = (_n != 0);
                    const bool has_rdma_out = (_n != kNumNodes - 1);

                    const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                    const int rdma_read_slot = static_cast<int>(rdma_recv_sig % static_cast<uint64_t>(kRdmaRing));

                    const uint64_t rdma_ack_before = rdma_push_seq;
                    const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                    const int rdma_write_slot = static_cast<int>(rdma_put_sig % static_cast<uint64_t>(kRdmaRing));

                    const int wnode = (node_id - 1 - _n + 2 * kNumNodes) % kNumNodes;
                    int wlocal = (local_rank - kNumNodes + _n + kNumRanks) % kNumLocalRanks;
                    for (int _l = 0; _l < kNumLocalRanks; ++_l) {
                        const bool has_nvl_in = (_l != 0);
                        const bool has_nvl_out = (_l != kNumLocalRanks - 1);
                        const bool reads_rdma = (!has_nvl_in) && has_rdma_in;
                        const bool has_peer_in = has_nvl_in || reads_rdma;
                        const bool writes_rdma = (!has_nvl_out) && has_rdma_out;
                        const bool is_final_out = (!has_nvl_out) && (!has_rdma_out);
                        const bool is_pure_copy = (!has_peer_in) && kPureCopyStep0;

                        if (has_nvl_in) {
                            nvl_prev_sig += 1;
                        }
                        const int nvl_read_slot = static_cast<int>(nvl_prev_sig % static_cast<uint64_t>(kNvlRing));

                        const uint64_t nvl_ack_before = nvl_next_ack;
                        if (has_nvl_out) {
                            nvl_next_ack += 1;
                        }
                        const int nvl_write_slot = static_cast<int>(nvl_next_ack % static_cast<uint64_t>(kNvlRing));

                        const int current_rank = wnode * kNumLocalRanks + wlocal;

                        if (wg_warp == kTmaLoadWarp) {
                            const uint8_t* src_peer = nullptr;
                            if (reads_rdma) {
                                if (lane_id == 0) {
                                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                        gin, rdma_data_sig_idx, rdma_recv_sig, rank, rdma_prev_peer,
                                        cuda_device_id, "_n", _n,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                src_peer = rs_rdma_recv_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                    gin_win_ptr, num_sms, sm_id, wg, rdma_read_slot);
                            } else if (has_nvl_in) {
                                if (lane_id == 0) {
                                    rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                        nvl_data_sig_ld, nvl_prev_sig, rank, nvl_prev_peer,
                                        cuda_device_id, "_l", _l,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                src_peer = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                    gin_win_ptr, sm_id, wg, nvl_read_slot);
                            }
                            tma_load_step(seg_u_off, current_rank, src_peer, seg_units, has_peer_in, is_pure_copy);
                        } else if (wg_warp == kTmaStoreWarp) {
                            uint8_t* dst_seg = dst_out_seg;
                            if (has_nvl_out) {
                                if (lane_id == 0 && nvl_ack_before >= static_cast<uint64_t>(kNvlRing)) {
                                    rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                        nvl_ack_sig_ld, nvl_ack_before - static_cast<uint64_t>(kNvlRing) + 1ULL,
                                        rank, nvl_next_peer, cuda_device_id, "_l_ack", _l,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                dst_seg = rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                    nvl_next_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, nvl_write_slot);
                            } else if (writes_rdma) {
                                if (lane_id == 0 && rdma_ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                        gin, rdma_ack_sig_idx, rdma_ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                                        rank, rdma_next_peer, cuda_device_id, "_n_ack", _n,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                dst_seg = rs_rdma_send_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                    gin_win_ptr, num_sms, sm_id, wg, rdma_write_slot);
                            }

                            tma_store_step(dst_seg, seg_units, is_final_out, writes_rdma);

                            if (lane_id == 0) {
                                if (reads_rdma) {
                                    if constexpr (kTmaWG > 1) rs_gin_lock(&s_gin_lock);
                                    gin.signal(world, rdma_prev_peer, ncclGin_SignalInc{rdma_ack_sig_idx});
                                    if constexpr (kTmaWG > 1) rs_gin_unlock(&s_gin_lock);
                                }
                                if (has_nvl_in) {
                                    st_release_sys_global(nvl_ack_sig_st, nvl_prev_sig);
                                }
                                if (has_nvl_out) {
                                    st_release_sys_global(nvl_data_sig_st, nvl_next_ack);
                                } else if (writes_rdma) {
                                    const size_t dst_off = rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                        num_sms, sm_id, wg, rdma_write_slot);
                                    const size_t src_off = rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                        num_sms, sm_id, wg, rdma_write_slot);
                                    if constexpr (kTmaWG > 1) rs_gin_lock(&s_gin_lock);
                                    gin.put(world, rdma_next_peer, gin_win, dst_off, gin_win, src_off,
                                            seg_wire_bytes, ncclGin_SignalInc{rdma_data_sig_idx});
                                    if constexpr (kTmaWG > 1) rs_gin_unlock(&s_gin_lock);
                                }
                            }
                        } else {
                            tma_compute_step(seg_units, has_peer_in, is_final_out, is_pure_copy);
                        }

                        wlocal = (wlocal == 0) ? (kNumLocalRanks - 1) : (wlocal - 1);
                    }
                });

            __syncthreads();
            if (wg_tid == 0 && my_segs > 0) {
                st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, num_sms, sm_id, wg),
                             gstart + static_cast<uint64_t>(my_segs));
            }
        }
    }

    __syncthreads();
    if (wg_tid == 0) {
        #pragma unroll
        for (int st = 0; st < kStages; ++st) {
            mbarrier_inval(&mbar->empty[st]);
            mbarrier_inval(&mbar->full[st]);
            mbarrier_inval(&mbar->computed[st]);
        }
        mbarrier_inval(&mbar->acc_done);
    }
#else
    (void)extra_mul;
    (void)extra_post_mul;
    (void)in_ptr;
    (void)per_rank_elems;
    (void)args;
    (void)nargs;
    (void)out_ptr;
    (void)gin_win;
    (void)gin_win_ptr;
    (void)gmem_barrier;
    (void)round_n;
    (void)rank;
    (void)devComm;
    (void)arrival_sig_base;
    (void)cuda_device_id;
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        printf("pace_reduce_scatter_tma_ring requires sm_90+\n");
        __trap();
    }
#endif
}
