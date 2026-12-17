#pragma once

#include <pace_jit/rs/rs_common.cuh>

namespace pace_rs_cfg {
#ifndef PACE_RS_HAS_HYPERNODE_DIRECT
constexpr bool kUseHypernodeDirect = (kNumLocalRanks > 8);
#endif
#ifndef PACE_RS_HAS_ALLOC_SMS
constexpr int kAllocSms = 0;
#endif
#ifndef PACE_RS_HAS_TMA_OPT
constexpr int kTmaOpt = 0;
#endif
#ifndef PACE_RS_HAS_RDMA_OPT
constexpr int kRdmaOpt = 0;
#endif
#ifndef PACE_RS_HAS_GIN_OPT
constexpr int kGinOpt = 0;
#endif
#ifndef PACE_RS_HAS_RING_SUB_KB
constexpr int kRingSubKb = 0;
#endif
#ifndef PACE_RS_HAS_RING_BIDIR
constexpr bool kRingBidir = false;
#endif
#ifndef PACE_RS_HAS_RING_WIN
constexpr int kRingWin = 0;
#endif
#ifndef PACE_RS_HAS_RDMA_DIRECT
constexpr bool kRdmaDirect = false;
#endif
#ifndef PACE_RS_HAS_RDMA_SUB_KB
constexpr int kRdmaSubKb = 0;
#endif
#ifndef PACE_RS_HAS_PEER_PULL
constexpr bool kPeerPull = false;
#endif
#ifndef PACE_RS_HAS_PEER_PULL_SUB_KB
constexpr int kPeerPullSubKb = 0;
#endif
#ifndef PACE_RS_HAS_PEER_PULL_PROD_STAGES
constexpr int kPeerPullProdStages = 3;
#endif
#ifndef PACE_RS_HAS_PEER_PULL_PROD_CHUNK_BYTES
constexpr int kPeerPullProdChunkBytes = 8192;
#endif
#ifndef PACE_RS_HAS_GIN_SPLIT_CTX
constexpr bool kGinSplitCtx = false;
#endif
#ifndef PACE_RS_HAS_RDMA_OOO
constexpr bool kRdmaOoo = false;
#endif
#ifndef PACE_RS_HAS_RDMA_COMP_WARPS
constexpr int kRdmaCompWarps = 0;
#endif
#ifndef PACE_RS_HAS_NLR4_THREAD_RING
constexpr bool kNlr4ThreadRing = false;
#endif
#ifndef PACE_RS_HAS_NLR4_BIDIR
constexpr bool kNlr4Bidir = false;
#endif
#ifndef PACE_RS_HAS_NLR4_SUB_KB
constexpr int kNlr4SubKb = 0;
#endif
#ifndef PACE_RS_HAS_RDMA_DIRECT_THR
constexpr bool kRdmaDirectThr = false;
#endif
#ifndef PACE_RS_HAS_RDMA_DIRECT_THREADS
constexpr int kRdmaDirectThreads = 256;
#endif
#ifndef PACE_RS_HAS_RDMA_RING_THR
constexpr bool kRdmaRingThr = false;
#endif
#ifndef PACE_RS_HAS_RDMA_RING_LEAD64
constexpr bool kRdmaRingLead64 = false;
#endif
#ifndef PACE_RS_HAS_RDMA_RING_TAIL64
constexpr bool kRdmaRingTail64 = false;
#endif
#ifndef PACE_RS_HAS_RDMA_RING_DT_THREADS
constexpr int kRdmaRingDtThreads = 256;
#endif
#ifndef PACE_RS_HAS_RDMA_DIRECT_SUB_KB
constexpr int kRdmaDirectSubKb = 0;
#endif
#ifndef PACE_RS_HAS_RDMA_DIRECT_PIPE
constexpr bool kRdmaDirectPipe = false;
#endif
#ifndef PACE_RS_HAS_RDMA_DIRECT_SMEM_BYTES
constexpr int kRdmaDirectSmemBytes = 0;
#endif
#ifndef PACE_RS_HAS_RDMA_LEAD_KB
constexpr int kRdmaLeadKb = 0;
#endif
#ifndef PACE_RS_HAS_RDMA_AGG
constexpr bool kRdmaAgg = false;
#endif
#ifndef PACE_RS_HAS_RDMA_DIRECT_PW
constexpr bool kRdmaDirectPw = false;
#endif
#ifndef PACE_RS_HAS_RDMA_RING_PW
constexpr bool kRdmaRingPw = false;
#endif
#ifndef PACE_RS_HAS_RDMA_NO_EXIT_ACK
constexpr bool kRdmaNoExitAck = false;
#endif
#ifndef PACE_RS_HAS_RDMA_RING_GINPW
constexpr bool kRdmaRingGinPw = false;
#endif
#ifndef PACE_RS_HAS_GIN_SKIP_CREDIT
constexpr bool kGinSkipCredit = false;
#endif
#ifndef PACE_RS_HAS_RDMA_RING_DT_2WG
constexpr bool kRdmaRingDt2Wg = false;
#endif
}  // namespace pace_rs_cfg

// Expects `namespace pace_rs_cfg` constexpr specialization constants injected
// by the host JIT launcher before including this header:
//   kInIsBF16, kWireBF16, kMul, kOutMode, kAligned, kSingleTensor,
//   kNumLocalRanks, kNumRanks, kNumNodes, kUseWG, kWG, kTmaWG, kNvlRing,
//   kRdmaRing, kSlotBytes, kChunkBytes, kStages, kUseF8, kUseHypernodeDirect

namespace pace_rs {

constexpr size_t kRsRdmaDirectSigOffset = 2ULL * 1024ULL * 1024ULL;

template <int kStages>
struct alignas(128) RsTmaRingMeta {
    static_assert(kStages >= 2 && kStages <= 10, "RsTmaRingMeta requires 2 <= kStages <= 10");
    uint64_t empty[kStages];
    uint64_t full[kStages];
    uint64_t computed[kStages];
    uint64_t acc_done;
};

static_assert(sizeof(RsTmaRingMeta<10>) <= 256, "RsTmaRingMeta must fit within 256B header");

template <int kSendStages, int kRecvInStages, int kRecvOutStages>
struct alignas(128) RsTmaHdMeta {
    uint64_t send_empty[kSendStages];
    uint64_t send_full[kSendStages];
    uint64_t recv_in_empty[kRecvInStages];
    uint64_t recv_in_full[kRecvInStages];
    uint64_t recv_out_empty[kRecvOutStages];
    uint64_t recv_out_full[kRecvOutStages];
};

template <int kPullStages, int kProdStages>
struct alignas(128) RsPeerPullMeta {
    static_assert(kPullStages >= 2 && kPullStages <= 4, "RsPeerPullMeta requires 2 <= kPullStages <= 4");
    static_assert(kProdStages >= 2 && kProdStages <= 6, "RsPeerPullMeta requires 2 <= kProdStages <= 6");
    uint64_t prod_full[kProdStages];
    uint64_t pull_empty[kPullStages];
    uint64_t pull_full[kPullStages];
    uint64_t pull_computed[kPullStages];
};

static_assert(sizeof(RsPeerPullMeta<4, 6>) <= 256, "RsPeerPullMeta must fit within 256B header");

template <bool kInIsBF16, bool kWireBF16, bool kMul>
__device__ __forceinline__ void rs_tma_hd_send_convert_chunk(
    uint8_t* smem_slot,
    int c_elems,
    int lane_id,
    float extra_mul) {
    if constexpr (kWireBF16) {
        if constexpr (kMul) {
            const int n_vec8 = c_elems >> 3;
            auto* v = reinterpret_cast<int4*>(smem_slot);
            #pragma unroll 4
            for (int i = lane_id; i < n_vec8; i += 32) {
                v[i] = rs_bf16x8_scale(v[i], extra_mul);
            }
        }
    } else if constexpr (kInIsBF16) {
        const int n_f4 = c_elems >> 2;
        constexpr int kMaxPerLane = (16384 / 16) / 32;
        int2 reg_in[kMaxPerLane];
        const auto* in_v = reinterpret_cast<const int2*>(smem_slot);
        #pragma unroll
        for (int k = 0; k < kMaxPerLane; ++k) {
            const int idx = lane_id + k * 32;
            if (idx < n_f4) {
                reg_in[k] = in_v[idx];
            }
        }
        __syncwarp();
        auto* out_v = reinterpret_cast<float4*>(smem_slot);
        #pragma unroll
        for (int k = 0; k < kMaxPerLane; ++k) {
            const int idx = lane_id + k * 32;
            if (idx < n_f4) {
                float4 f = rs_bf16x4_to_f4(reg_in[k]);
                if constexpr (kMul) {
                    f = rs_f4_scale(f, extra_mul);
                }
                out_v[idx] = f;
            }
        }
    } else if constexpr (kMul) {
        const int n_f4 = c_elems >> 2;
        auto* v = reinterpret_cast<float4*>(smem_slot);
        #pragma unroll 4
        for (int i = lane_id; i < n_f4; i += 32) {
            v[i] = rs_f4_scale(v[i], extra_mul);
        }
    }
}

__device__ __forceinline__ size_t rs_tma_select_eff_slot_units(
    size_t sm_units,
    size_t slot_units,
    size_t chunk_units,
    size_t wire_unit_bytes,
    size_t target_segs,
    size_t min_bytes = 65536ULL,
    size_t cap_bytes = 0ULL,
    int override_kb = 0) {
    if (override_kb > 0) {
        const size_t ov_raw = ceil_div<size_t>(static_cast<size_t>(override_kb) * 1024ULL, wire_unit_bytes);
        size_t ov = align_up<size_t>(ov_raw, chunk_units);
        if (ov < chunk_units) ov = chunk_units;
        if (ov > slot_units) ov = slot_units;
        return ov;
    }
    const size_t min_raw = ceil_div<size_t>(min_bytes, wire_unit_bytes);
    const size_t min_aligned = align_up<size_t>(min_raw, chunk_units);
    const size_t min_units = (min_aligned < slot_units) ? min_aligned : slot_units;
    size_t max_units = slot_units;
    if (cap_bytes > 0ULL) {
        const size_t cap_raw = ceil_div<size_t>(cap_bytes, wire_unit_bytes);
        const size_t cap_aligned = align_up<size_t>(cap_raw, chunk_units);
        if (cap_aligned < max_units) max_units = cap_aligned;
        if (max_units < min_units) max_units = min_units;
    }
    size_t eff = max_units;
    if (sm_units > 0 && sm_units < max_units * target_segs) {
        eff = align_up<size_t>(ceil_div<size_t>(sm_units, target_segs), chunk_units);
        if (eff < min_units) eff = min_units;
        if (eff > max_units) eff = max_units;
    }
    return eff;
}

constexpr int kTmaLoadWarp = 0;
constexpr int kTmaStoreWarp = 1;
constexpr int kTmaComputeWarpBase = 2;
constexpr bool kTmaIsPureRdma = (pace_rs_cfg::kNumNodes > 1) && (pace_rs_cfg::kNumLocalRanks == 1);
constexpr int kTmaRdmaCompWarps =
    (pace_rs_cfg::kRdmaCompWarps == 8)
        ? 8
        : ((pace_rs_cfg::kRdmaCompWarps == 4)
               ? 4
               : ((pace_rs_cfg::kRdmaDirect && pace_rs_cfg::kRdmaOpt >= 2)
                      ? 8
                      : ((pace_rs_cfg::kRdmaOpt >= 1 || pace_rs_cfg::kRdmaDirect) ? 4 : 2)));
constexpr bool kTmaUltraComp = (!kTmaIsPureRdma) && (pace_rs_cfg::kTmaOpt == 2);
constexpr bool kTmaWideComp =
    (!kTmaIsPureRdma) && ((pace_rs_cfg::kTmaOpt >= 1) || (pace_rs_cfg::kRingWin > 0));
constexpr int kTmaComputeWarps =
    kTmaIsPureRdma ? kTmaRdmaCompWarps : (kTmaUltraComp ? 8 : (kTmaWideComp ? 4 : 2));
constexpr int kTmaComputeThreads = kTmaComputeWarps * 32;  // 64, 128, or 256
constexpr int kTmaWgWarps = kTmaComputeWarpBase + kTmaComputeWarps;  // 4, 6, or 10
constexpr int kTmaWgThreads = kTmaWgWarps * 32;  // 128, 192, or 320

constexpr int kPeerPullCompWarps = 8;
constexpr int kPeerPullCompThreads = kPeerPullCompWarps * 32;  // 256
constexpr int kPeerPullLaunchThreads = (3 + kPeerPullCompWarps) * 32;  // 352
constexpr bool kRdmaDirectThrActive =
    pace_rs_cfg::kRdmaDirect && pace_rs_cfg::kRdmaDirectThr && (!pace_rs_cfg::kRdmaOoo) &&
    (pace_rs_cfg::kNumNodes > 1) && (pace_rs_cfg::kNumLocalRanks == 1);
constexpr bool kRdmaDirectPwActive =
    kRdmaDirectThrActive && pace_rs_cfg::kRdmaDirectPw;
constexpr bool kRdmaRingThrActive =
    (!pace_rs_cfg::kRdmaDirect) && pace_rs_cfg::kRdmaRingThr &&
    (pace_rs_cfg::kNumNodes > 1) && (pace_rs_cfg::kNumLocalRanks == 1);
constexpr bool kRdmaRingPwActive =
    kRdmaRingThrActive && pace_rs_cfg::kRdmaRingPw;
constexpr bool kRdmaRingDt2WgActive =
    kRdmaRingThrActive && pace_rs_cfg::kRdmaRingDt2Wg && pace_rs_cfg::kUseWG && (pace_rs_cfg::kWG >= 2);
constexpr bool kRdmaTmaRingGinPwActive =
    (!pace_rs_cfg::kRdmaDirect) && (!pace_rs_cfg::kRdmaRingThr) &&
    pace_rs_cfg::kRdmaRingGinPw && (pace_rs_cfg::kTmaWG == 1) &&
    (pace_rs_cfg::kNumNodes > 1) && (pace_rs_cfg::kNumLocalRanks == 1);
constexpr int kTmaGinPostWarp = kTmaWgWarps;
constexpr int kRdmaDirThrEff = (pace_rs_cfg::kRdmaDirectThreads >= 512) ? 512 : 256;
constexpr int kRdmaRingDtEff = (!kRdmaRingDt2WgActive && pace_rs_cfg::kRdmaRingDtThreads >= 512) ? 512 : 256;
constexpr uint32_t kGinOptFlags =
    pace_rs_cfg::kGinSkipCredit ? ncclGinOptFlagsMaySkipCreditCheck : ncclGinOptFlagsDefault;
constexpr int kTmaLaunchThreads =
    pace_rs_cfg::kNlr4ThreadRing ? 512 :
    kRdmaDirectPwActive ? 416 :
    kRdmaDirectThrActive ? kRdmaDirThrEff :
    kRdmaRingThrActive ? ((kRdmaRingDt2WgActive ? 2 : 1) * (kRdmaRingDtEff + (kRdmaRingPwActive ? 32 : 0))) :
    pace_rs_cfg::kPeerPull ? kPeerPullLaunchThreads :
    kRdmaTmaRingGinPwActive ? (kTmaWgThreads + 32) :
    (pace_rs_cfg::kTmaWG * kTmaWgThreads);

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

// 3-way final merge helper for Meet-in-the-Middle Bidirectional Dual-Ring:
// combines local input (smem_in_slot), dir1 peer partial (smem_peer_slot), and
// dir0 peer partial (g_peer2_chunk in local L2 via L2-coherent cg loads).
template <bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, bool kNeedAvg>
__device__ __forceinline__ void rs_tma_compute_chunk_3way(
    const uint8_t* smem_in_slot,
    uint8_t* smem_peer_slot,
    const uint8_t* g_peer2_chunk,
    int chunk_elems,
    int comp_tid,
    int comp_bar_id,
    float extra_mul,
    float post_scale) {
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    if constexpr (kWireBF16) {
        const int n_vec8 = chunk_elems >> 3;
        const auto* in_v = reinterpret_cast<const int4*>(smem_in_slot);
        auto* peer1_v = reinterpret_cast<int4*>(smem_peer_slot);
        const auto* peer2_v = reinterpret_cast<const int4*>(g_peer2_chunk);
        #pragma unroll 4
        for (int i = comp_tid; i < n_vec8; i += kTmaComputeThreads) {
            const int4 p2 = rs_ld_cg_i4(peer2_v + i);
            peer1_v[i] = rs_bf16x8_reduce3<kMul, kNeedFinalScale>(
                in_v[i], peer1_v[i], p2, extra_mul, post_scale);
        }
    } else if constexpr (kInIsBF16) {
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const int2*>(smem_in_slot);
        auto* peer1_v = reinterpret_cast<float4*>(smem_peer_slot);
        const auto* peer2_v = reinterpret_cast<const float4*>(g_peer2_chunk);
        #pragma unroll 4
        for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
            const float4 a = rs_bf16x4_to_f4(in_v[i]);
            const float4 p2 = rs_ld_cg_f4(peer2_v + i);
            peer1_v[i] = rs_f4_reduce3<kMul, kNeedFinalScale>(
                a, peer1_v[i], p2, extra_mul, post_scale);
        }
    } else if constexpr (!kOutIsBF16) {
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        auto* peer1_v = reinterpret_cast<float4*>(smem_peer_slot);
        const auto* peer2_v = reinterpret_cast<const float4*>(g_peer2_chunk);
        #pragma unroll 4
        for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
            const float4 p2 = rs_ld_cg_f4(peer2_v + i);
            peer1_v[i] = rs_f4_reduce3<kMul, kNeedFinalScale>(
                in_v[i], peer1_v[i], p2, extra_mul, post_scale);
        }
    } else {
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        const auto* peer1_v = reinterpret_cast<const float4*>(smem_peer_slot);
        const auto* peer2_v = reinterpret_cast<const float4*>(g_peer2_chunk);
        constexpr int kMaxF4PerThread = (16384 / 16) / kTmaComputeThreads;
        int2 reg_out[kMaxF4PerThread];
        #pragma unroll
        for (int k = 0; k < kMaxF4PerThread; ++k) {
            const int idx = comp_tid + k * kTmaComputeThreads;
            if (idx < n_f4) {
                const float4 p2 = rs_ld_cg_f4(peer2_v + idx);
                const float4 r = rs_f4_reduce3<kMul, kNeedFinalScale>(
                    in_v[idx], peer1_v[idx], p2, extra_mul, post_scale);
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

// Single-pass N-way reduction helper for 1-Hop Direct-Push Pure RDMA RS:
//   - smem_in_slot holds local in_buf[rank] (TMA-loaded)
//   - g_recv_base + p * peer_stride_bytes + chunk_wire_off holds peer p's wire shard (L1-bypass L2-coherent ld.global.cg)
//   - writes final reduced (+ post_scale + cast) output into smem_peer_slot for TMA-store to out_buf.
template <bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, bool kNeedAvg, int kPeers>
__device__ __forceinline__ void rs_tma_compute_chunk_nway(
    const uint8_t* smem_in_slot,
    uint8_t* smem_peer_slot,
    const uint8_t* g_recv_base,
    size_t peer_stride_bytes,
    size_t chunk_wire_off,
    int chunk_elems,
    int comp_tid,
    float extra_mul,
    float post_scale) {
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    if constexpr (kWireBF16) {
        const int n_vec8 = chunk_elems >> 3;
        const auto* in_v = reinterpret_cast<const int4*>(smem_in_slot);
        auto* out_v = reinterpret_cast<int4*>(smem_peer_slot);
        #pragma unroll 2
        for (int i = comp_tid; i < n_vec8; i += kTmaComputeThreads) {
            float8 acc = rs_bf16x8_to_f8(in_v[i]);
            if constexpr (kMul) {
                acc = rs_f8_scale(acc, extra_mul);
            }
            #pragma unroll
            for (int p = 0; p < kPeers; ++p) {
                const auto* peer_v = reinterpret_cast<const int4*>(
                    g_recv_base + static_cast<size_t>(p) * peer_stride_bytes + chunk_wire_off);
                const float8 b = rs_bf16x8_to_f8(rs_ld_cg_i4(peer_v + i));
                acc.low.x += b.low.x; acc.low.y += b.low.y; acc.low.z += b.low.z; acc.low.w += b.low.w;
                acc.high.x += b.high.x; acc.high.y += b.high.y; acc.high.z += b.high.z; acc.high.w += b.high.w;
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f8_scale(acc, post_scale);
            }
            out_v[i] = rs_f8_to_bf16x8(acc);
        }
    } else if constexpr (kInIsBF16) {
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const int2*>(smem_in_slot);
        auto* out_v = reinterpret_cast<float4*>(smem_peer_slot);
        #pragma unroll 2
        for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
            float4 acc = rs_bf16x4_to_f4(in_v[i]);
            if constexpr (kMul) {
                acc = rs_f4_scale(acc, extra_mul);
            }
            #pragma unroll
            for (int p = 0; p < kPeers; ++p) {
                const auto* peer_v = reinterpret_cast<const float4*>(
                    g_recv_base + static_cast<size_t>(p) * peer_stride_bytes + chunk_wire_off);
                const float4 b = rs_ld_cg_f4(peer_v + i);
                acc.x += b.x; acc.y += b.y; acc.z += b.z; acc.w += b.w;
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f4_scale(acc, post_scale);
            }
            out_v[i] = acc;
        }
    } else if constexpr (!kOutIsBF16) {
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        auto* out_v = reinterpret_cast<float4*>(smem_peer_slot);
        #pragma unroll 2
        for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
            float4 acc = in_v[i];
            if constexpr (kMul) {
                acc = rs_f4_scale(acc, extra_mul);
            }
            #pragma unroll
            for (int p = 0; p < kPeers; ++p) {
                const auto* peer_v = reinterpret_cast<const float4*>(
                    g_recv_base + static_cast<size_t>(p) * peer_stride_bytes + chunk_wire_off);
                const float4 b = rs_ld_cg_f4(peer_v + i);
                acc.x += b.x; acc.y += b.y; acc.z += b.z; acc.w += b.w;
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f4_scale(acc, post_scale);
            }
            out_v[i] = acc;
        }
    } else {
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        auto* out_v = reinterpret_cast<int2*>(smem_peer_slot);
        #pragma unroll 2
        for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
            float4 acc = in_v[i];
            if constexpr (kMul) {
                acc = rs_f4_scale(acc, extra_mul);
            }
            #pragma unroll
            for (int p = 0; p < kPeers; ++p) {
                const auto* peer_v = reinterpret_cast<const float4*>(
                    g_recv_base + static_cast<size_t>(p) * peer_stride_bytes + chunk_wire_off);
                const float4 b = rs_ld_cg_f4(peer_v + i);
                acc.x += b.x; acc.y += b.y; acc.z += b.z; acc.w += b.w;
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f4_scale(acc, post_scale);
            }
            out_v[i] = rs_f4_to_bf16x4(acc);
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

// Vectorized (kPeers + 1)-way FP32 reduction in SMEM for 1-Hop L2-hot Peer-Pull RS.
// smem_in_slot holds local input; smem_peers_base holds kPeers contiguous kWireChunkStride peer tiles.
// Reduced output is written in-place into peer 0's tile (smem_peers_base).
template <bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, bool kNeedAvg, int kPeers, size_t kWireChunkStride>
__device__ __forceinline__ void rs_peer_pull_compute_chunk(
    const uint8_t* smem_in_slot,
    uint8_t* smem_peers_base,
    int chunk_elems,
    int comp_tid,
    float extra_mul,
    float post_scale) {
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    if constexpr (kWireBF16) {
        const int n_vec8 = chunk_elems >> 3;
        const auto* in_v = reinterpret_cast<const int4*>(smem_in_slot);
        auto* out_v = reinterpret_cast<int4*>(smem_peers_base);
        #pragma unroll 4
        for (int i = comp_tid; i < n_vec8; i += kPeerPullCompThreads) {
            float8 acc = rs_bf16x8_to_f8(in_v[i]);
            if constexpr (kMul) {
                acc = rs_f8_scale(acc, extra_mul);
            }
            #pragma unroll
            for (int p = 0; p < kPeers; ++p) {
                const auto* pv = reinterpret_cast<const int4*>(
                    smem_peers_base + static_cast<size_t>(p) * kWireChunkStride);
                const float8 b = rs_bf16x8_to_f8(pv[i]);
                acc.low.x += b.low.x; acc.low.y += b.low.y; acc.low.z += b.low.z; acc.low.w += b.low.w;
                acc.high.x += b.high.x; acc.high.y += b.high.y; acc.high.z += b.high.z; acc.high.w += b.high.w;
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f8_scale(acc, post_scale);
            }
            out_v[i] = rs_f8_to_bf16x8(acc);
        }
    } else if constexpr (kInIsBF16) {
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const int2*>(smem_in_slot);
        auto* out_v = reinterpret_cast<float4*>(smem_peers_base);
        #pragma unroll 4
        for (int i = comp_tid; i < n_f4; i += kPeerPullCompThreads) {
            float4 acc = rs_bf16x4_to_f4(in_v[i]);
            if constexpr (kMul) {
                acc = rs_f4_scale(acc, extra_mul);
            }
            #pragma unroll
            for (int p = 0; p < kPeers; ++p) {
                const auto* pv = reinterpret_cast<const float4*>(
                    smem_peers_base + static_cast<size_t>(p) * kWireChunkStride);
                const float4 b = pv[i];
                acc.x += b.x; acc.y += b.y; acc.z += b.z; acc.w += b.w;
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f4_scale(acc, post_scale);
            }
            out_v[i] = acc;
        }
    } else if constexpr (!kOutIsBF16) {
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        auto* out_v = reinterpret_cast<float4*>(smem_peers_base);
        #pragma unroll 4
        for (int i = comp_tid; i < n_f4; i += kPeerPullCompThreads) {
            float4 acc = in_v[i];
            if constexpr (kMul) {
                acc = rs_f4_scale(acc, extra_mul);
            }
            #pragma unroll
            for (int p = 0; p < kPeers; ++p) {
                const auto* pv = reinterpret_cast<const float4*>(
                    smem_peers_base + static_cast<size_t>(p) * kWireChunkStride);
                const float4 b = pv[i];
                acc.x += b.x; acc.y += b.y; acc.z += b.z; acc.w += b.w;
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f4_scale(acc, post_scale);
            }
            out_v[i] = acc;
        }
    } else {
        const int n_f4 = chunk_elems >> 2;
        constexpr int kMaxF4PerThread = (16384 / 16) / kPeerPullCompThreads;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        int2 reg_out[kMaxF4PerThread];
        #pragma unroll
        for (int k = 0; k < kMaxF4PerThread; ++k) {
            const int idx = comp_tid + k * kPeerPullCompThreads;
            if (idx < n_f4) {
                float4 acc = in_v[idx];
                if constexpr (kMul) {
                    acc = rs_f4_scale(acc, extra_mul);
                }
                #pragma unroll
                for (int p = 0; p < kPeers; ++p) {
                    const auto* pv = reinterpret_cast<const float4*>(
                        smem_peers_base + static_cast<size_t>(p) * kWireChunkStride);
                    const float4 b = pv[idx];
                    acc.x += b.x; acc.y += b.y; acc.z += b.z; acc.w += b.w;
                }
                if constexpr (kNeedFinalScale) {
                    acc = rs_f4_scale(acc, post_scale);
                }
                reg_out[k] = rs_f4_to_bf16x4(acc);
            }
        }
        asm volatile("bar.sync 1, %0;" :: "n"(kPeerPullCompThreads) : "memory");
        auto* out_v = reinterpret_cast<int2*>(smem_peers_base);
        #pragma unroll
        for (int k = 0; k < kMaxF4PerThread; ++k) {
            const int idx = comp_tid + k * kPeerPullCompThreads;
            if (idx < n_f4) {
                out_v[idx] = reg_out[k];
            }
        }
    }
}

// Streaming Out-of-Order peer reduction helpers for 1-Hop Pure RDMA Direct-Push.
template <bool kInIsBF16, bool kWireBF16, bool kMul>
__device__ __forceinline__ void rs_rdma_ooo_init_slice(
    const uint8_t* src_in,
    uint8_t* dst_acc,
    size_t slice_elems,
    int comp_tid,
    float extra_mul) {
    if constexpr (kWireBF16) {
        const size_t n_vec8 = slice_elems >> 3;
        const auto* in_v = reinterpret_cast<const int4*>(src_in);
        auto* out_v = reinterpret_cast<int4*>(dst_acc);
        for (size_t i = static_cast<size_t>(comp_tid); i < n_vec8; i += static_cast<size_t>(kTmaComputeThreads)) {
            int4 v = __ldg(in_v + i);
            if constexpr (kMul) {
                v = rs_bf16x8_scale(v, extra_mul);
            }
            out_v[i] = v;
        }
    } else if constexpr (kInIsBF16) {
        const size_t n_f4 = slice_elems >> 2;
        const auto* in_v = reinterpret_cast<const int2*>(src_in);
        auto* out_v = reinterpret_cast<float4*>(dst_acc);
        for (size_t i = static_cast<size_t>(comp_tid); i < n_f4; i += static_cast<size_t>(kTmaComputeThreads)) {
            float4 f = rs_bf16x4_to_f4(__ldg(in_v + i));
            if constexpr (kMul) {
                f = rs_f4_scale(f, extra_mul);
            }
            out_v[i] = f;
        }
    } else {
        const size_t n_f4 = slice_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(src_in);
        auto* out_v = reinterpret_cast<float4*>(dst_acc);
        for (size_t i = static_cast<size_t>(comp_tid); i < n_f4; i += static_cast<size_t>(kTmaComputeThreads)) {
            float4 f = __ldg(in_v + i);
            if constexpr (kMul) {
                f = rs_f4_scale(f, extra_mul);
            }
            out_v[i] = f;
        }
    }
}

template <bool kWireBF16, bool kOutIsBF16, bool kNeedFinalScale>
__device__ __forceinline__ void rs_rdma_ooo_accum_peer(
    uint8_t* acc_buf,
    const uint8_t* peer_buf,
    uint8_t* final_out_buf,
    size_t seg_elems,
    bool is_last,
    int comp_tid,
    float post_scale) {
    if constexpr (kWireBF16) {
        const size_t n_vec8 = seg_elems >> 3;
        auto* acc_v = reinterpret_cast<int4*>(acc_buf);
        const auto* peer_v = reinterpret_cast<const int4*>(peer_buf);
        if (is_last && kNeedFinalScale) {
            for (size_t i = static_cast<size_t>(comp_tid); i < n_vec8; i += static_cast<size_t>(kTmaComputeThreads)) {
                acc_v[i] = rs_bf16x8_reduce<false, true>(acc_v[i], rs_ld_cg_i4(peer_v + i), 1.0f, post_scale);
            }
        } else {
            for (size_t i = static_cast<size_t>(comp_tid); i < n_vec8; i += static_cast<size_t>(kTmaComputeThreads)) {
                acc_v[i] = rs_bf16x8_reduce<false, false>(acc_v[i], rs_ld_cg_i4(peer_v + i), 1.0f, 1.0f);
            }
        }
    } else if constexpr (!kOutIsBF16) {
        const size_t n_f4 = seg_elems >> 2;
        auto* acc_v = reinterpret_cast<float4*>(acc_buf);
        const auto* peer_v = reinterpret_cast<const float4*>(peer_buf);
        if (is_last && kNeedFinalScale) {
            for (size_t i = static_cast<size_t>(comp_tid); i < n_f4; i += static_cast<size_t>(kTmaComputeThreads)) {
                acc_v[i] = rs_f4_reduce<false, true>(acc_v[i], rs_ld_cg_f4(peer_v + i), 1.0f, post_scale);
            }
        } else {
            for (size_t i = static_cast<size_t>(comp_tid); i < n_f4; i += static_cast<size_t>(kTmaComputeThreads)) {
                acc_v[i] = rs_f4_reduce<false, false>(acc_v[i], rs_ld_cg_f4(peer_v + i), 1.0f, 1.0f);
            }
        }
    } else {
        const size_t n_f4 = seg_elems >> 2;
        auto* acc_v = reinterpret_cast<float4*>(acc_buf);
        const auto* peer_v = reinterpret_cast<const float4*>(peer_buf);
        if (is_last) {
            auto* out_v = reinterpret_cast<int2*>(final_out_buf);
            for (size_t i = static_cast<size_t>(comp_tid); i < n_f4; i += static_cast<size_t>(kTmaComputeThreads)) {
                const float4 r = rs_f4_reduce<false, kNeedFinalScale>(
                    acc_v[i], rs_ld_cg_f4(peer_v + i), 1.0f, post_scale);
                out_v[i] = rs_f4_to_bf16x4(r);
            }
        } else {
            for (size_t i = static_cast<size_t>(comp_tid); i < n_f4; i += static_cast<size_t>(kTmaComputeThreads)) {
                acc_v[i] = rs_f4_reduce<false, false>(acc_v[i], rs_ld_cg_f4(peer_v + i), 1.0f, 1.0f);
            }
        }
    }
}

template <bool kMul, bool kNeedFinalScale>
__device__ __forceinline__ void rs_rdma_ooo_fp32_to_bf16_first_slice(
    const uint8_t* src_in,
    uint8_t* peer_acc_buf,
    uint8_t* final_out_buf,
    size_t slice_elems,
    bool is_last,
    int comp_tid,
    float extra_mul,
    float post_scale) {
    const size_t n_f4 = slice_elems >> 2;
    const auto* in_v = reinterpret_cast<const float4*>(src_in);
    auto* peer_v = reinterpret_cast<float4*>(peer_acc_buf);
    if (is_last) {
        auto* out_v = reinterpret_cast<int2*>(final_out_buf);
        for (size_t i = static_cast<size_t>(comp_tid); i < n_f4; i += static_cast<size_t>(kTmaComputeThreads)) {
            const float4 r = rs_f4_reduce<kMul, kNeedFinalScale>(
                __ldg(in_v + i), rs_ld_cg_f4(peer_v + i), extra_mul, post_scale);
            out_v[i] = rs_f4_to_bf16x4(r);
        }
    } else {
        for (size_t i = static_cast<size_t>(comp_tid); i < n_f4; i += static_cast<size_t>(kTmaComputeThreads)) {
            peer_v[i] = rs_f4_reduce<kMul, false>(__ldg(in_v + i), rs_ld_cg_f4(peer_v + i), extra_mul, 1.0f);
        }
    }
}

template <size_t kInUnitBytes, int kThreads>
__device__ __forceinline__ void rs_dir_copy_raw_to_smem(
    const uint8_t* src_in,
    uint8_t* dst_smem,
    size_t n_units,
    size_t tid) {
    if constexpr ((kInUnitBytes & 15ULL) == 0ULL) {
        const size_t n_i4 = (n_units * kInUnitBytes) >> 4;
        const auto* sv = reinterpret_cast<const int4*>(src_in);
        auto* dv = reinterpret_cast<int4*>(dst_smem);
        #pragma unroll 4
        for (size_t i = tid; i < n_i4; i += static_cast<size_t>(kThreads)) {
            dv[i] = ld_nc_global(sv + i);
        }
    } else {
        const size_t n_i2 = (n_units * kInUnitBytes) >> 3;
        const auto* sv = reinterpret_cast<const int2*>(src_in);
        auto* dv = reinterpret_cast<int2*>(dst_smem);
        #pragma unroll 4
        for (size_t i = tid; i < n_i2; i += static_cast<size_t>(kThreads)) {
            dv[i] = ld_nc_global(sv + i);
        }
    }
}

template <bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, bool kNeedFinalScale, int kDirPeers, int kThreads, bool kSrcInSmem = false>
__device__ __forceinline__ void rs_rdma_dir_nway_reduce_slice(
    const uint8_t* src_in,
    const uint8_t* recv_ring_base,
    size_t peer_stride_bytes,
    size_t seg_byte_off,
    uint8_t* dst_out,
    size_t slice_units,
    float extra_mul,
    float post_scale,
    size_t tid) {
    if constexpr (kWireBF16) {
        const auto* in_v = reinterpret_cast<const int4*>(src_in);
        auto* out_v = reinterpret_cast<int4*>(dst_out);
        for (size_t i = tid; i < slice_units; i += static_cast<size_t>(kThreads)) {
            const int4 raw_in = kSrcInSmem ? in_v[i] : ld_nc_global(in_v + i);
            float8 acc = rs_bf16x8_to_f8(raw_in);
            if constexpr (kMul) {
                acc = rs_f8_scale(acc, extra_mul);
            }
            #pragma unroll
            for (int p = 0; p < kDirPeers; ++p) {
                const auto* pv = reinterpret_cast<const int4*>(
                    recv_ring_base + static_cast<size_t>(p) * peer_stride_bytes + seg_byte_off);
                const float8 pf = rs_bf16x8_to_f8(rs_ld_cg_i4(pv + i));
                acc.low.x += pf.low.x; acc.low.y += pf.low.y;
                acc.low.z += pf.low.z; acc.low.w += pf.low.w;
                acc.high.x += pf.high.x; acc.high.y += pf.high.y;
                acc.high.z += pf.high.z; acc.high.w += pf.high.w;
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f8_scale(acc, post_scale);
            }
            rs_st_cs_i4(out_v + i, rs_f8_to_bf16x8(acc));
        }
    } else if constexpr (kInIsBF16) {
        const auto* in_v = reinterpret_cast<const int4*>(src_in);
        auto* out_v = reinterpret_cast<float4*>(dst_out);
        for (size_t i = tid; i < slice_units; i += static_cast<size_t>(kThreads)) {
            const int4 raw_in = kSrcInSmem ? in_v[i] : ld_nc_global(in_v + i);
            float8 acc = rs_bf16x8_to_f8(raw_in);
            if constexpr (kMul) {
                acc = rs_f8_scale(acc, extra_mul);
            }
            #pragma unroll
            for (int p = 0; p < kDirPeers; ++p) {
                const auto* pv = reinterpret_cast<const float4*>(
                    recv_ring_base + static_cast<size_t>(p) * peer_stride_bytes + seg_byte_off);
                const float4 pl = rs_ld_cg_f4(pv + i * 2ULL + 0ULL);
                const float4 ph = rs_ld_cg_f4(pv + i * 2ULL + 1ULL);
                acc.low.x += pl.x; acc.low.y += pl.y; acc.low.z += pl.z; acc.low.w += pl.w;
                acc.high.x += ph.x; acc.high.y += ph.y; acc.high.z += ph.z; acc.high.w += ph.w;
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f8_scale(acc, post_scale);
            }
            rs_st_cs_f4(out_v + i * 2ULL + 0ULL, acc.low);
            rs_st_cs_f4(out_v + i * 2ULL + 1ULL, acc.high);
        }
    } else if constexpr (!kOutIsBF16) {
        const auto* in_v = reinterpret_cast<const float4*>(src_in);
        auto* out_v = reinterpret_cast<float4*>(dst_out);
        for (size_t i = tid; i < slice_units; i += static_cast<size_t>(kThreads)) {
            float4 acc = kSrcInSmem ? in_v[i] : ld_nc_global(in_v + i);
            if constexpr (kMul) {
                acc = rs_f4_scale(acc, extra_mul);
            }
            #pragma unroll
            for (int p = 0; p < kDirPeers; ++p) {
                const auto* pv = reinterpret_cast<const float4*>(
                    recv_ring_base + static_cast<size_t>(p) * peer_stride_bytes + seg_byte_off);
                const float4 pf = rs_ld_cg_f4(pv + i);
                acc.x += pf.x; acc.y += pf.y; acc.z += pf.z; acc.w += pf.w;
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f4_scale(acc, post_scale);
            }
            rs_st_cs_f4(out_v + i, acc);
        }
    } else {
        const auto* in_v = reinterpret_cast<const float4*>(src_in);
        auto* out_v = reinterpret_cast<int4*>(dst_out);
        for (size_t i = tid; i < slice_units; i += static_cast<size_t>(kThreads)) {
            float8 acc;
            acc.low = kSrcInSmem ? in_v[i * 2ULL + 0ULL] : ld_nc_global(in_v + i * 2ULL + 0ULL);
            acc.high = kSrcInSmem ? in_v[i * 2ULL + 1ULL] : ld_nc_global(in_v + i * 2ULL + 1ULL);
            if constexpr (kMul) {
                acc = rs_f8_scale(acc, extra_mul);
            }
            #pragma unroll
            for (int p = 0; p < kDirPeers; ++p) {
                const auto* pv = reinterpret_cast<const float4*>(
                    recv_ring_base + static_cast<size_t>(p) * peer_stride_bytes + seg_byte_off);
                const float4 pl = rs_ld_cg_f4(pv + i * 2ULL + 0ULL);
                const float4 ph = rs_ld_cg_f4(pv + i * 2ULL + 1ULL);
                acc.low.x += pl.x; acc.low.y += pl.y; acc.low.z += pl.z; acc.low.w += pl.w;
                acc.high.x += ph.x; acc.high.y += ph.y; acc.high.z += ph.z; acc.high.w += ph.w;
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f8_scale(acc, post_scale);
            }
            rs_st_cs_i4(out_v + i, rs_f8_to_bf16x8(acc));
        }
    }
}

// Warp-Specialized 1-Hop RDMA Direct-Push OOO SMEM / Global Accumulator Helpers
template <bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, bool kDstIsSmem, int kThreads>
__device__ __forceinline__ void rs_ws_init_acc(
    const uint8_t* src_in,
    uint8_t* dst_acc,
    size_t n_units,
    float extra_mul,
    size_t rtid) {
    if constexpr (kWireBF16) {
        if constexpr (!kMul) {
            if ((((reinterpret_cast<uintptr_t>(src_in) | reinterpret_cast<uintptr_t>(dst_acc)) & 31u) == 0u) &&
                ((n_units & 1u) == 0u)) {
                const size_t n_v8 = n_units >> 1;
                const auto* s8 = reinterpret_cast<const rs_u32x8*>(src_in);
                auto* d8 = reinterpret_cast<rs_u32x8*>(dst_acc);
                #pragma unroll 4
                for (size_t i = rtid; i < n_v8; i += static_cast<size_t>(kThreads)) {
                    const rs_u32x8 v = rs_ld_nc_u8(s8 + i);
                    if constexpr (kDstIsSmem) {
                        d8[i] = v;
                    } else {
                        rs_st_l2_u8(d8 + i, v);
                    }
                }
                return;
            }
        }
        const auto* sv = reinterpret_cast<const int4*>(src_in);
        auto* dv = reinterpret_cast<int4*>(dst_acc);
        #pragma unroll 4
        for (size_t i = rtid; i < n_units; i += static_cast<size_t>(kThreads)) {
            int4 v = ld_nc_global(sv + i);
            if constexpr (kMul) {
                v = rs_bf16x8_scale(v, extra_mul);
            }
            if constexpr (kDstIsSmem) {
                dv[i] = v;
            } else {
                rs_st_l2_i4(dv + i, v);
            }
        }
    } else if constexpr (kInIsBF16) {
        const auto* sv = reinterpret_cast<const int4*>(src_in);
        auto* dv = reinterpret_cast<float4*>(dst_acc);
        #pragma unroll 2
        for (size_t i = rtid; i < n_units; i += static_cast<size_t>(kThreads)) {
            float8 f = rs_bf16x8_to_f8(ld_nc_global(sv + i));
            if constexpr (kMul) {
                f = rs_f8_scale(f, extra_mul);
            }
            if constexpr (kDstIsSmem) {
                dv[i * 2ULL + 0ULL] = f.low;
                dv[i * 2ULL + 1ULL] = f.high;
            } else {
                rs_st_l2_f4(dv + i * 2ULL + 0ULL, f.low);
                rs_st_l2_f4(dv + i * 2ULL + 1ULL, f.high);
            }
        }
    } else {
        const size_t n_f4 = kOutIsBF16 ? (n_units * 2ULL) : n_units;
        const auto* sv = reinterpret_cast<const float4*>(src_in);
        auto* dv = reinterpret_cast<float4*>(dst_acc);
        #pragma unroll 4
        for (size_t i = rtid; i < n_f4; i += static_cast<size_t>(kThreads)) {
            float4 f = ld_nc_global(sv + i);
            if constexpr (kMul) {
                f = rs_f4_scale(f, extra_mul);
            }
            if constexpr (kDstIsSmem) {
                dv[i] = f;
            } else {
                rs_st_l2_f4(dv + i, f);
            }
        }
    }
}

template <bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kNeedFinalScale, bool kAccIsSmem, bool kIsLast, int kThreads>
__device__ __forceinline__ void rs_ws_accum_peer(
    uint8_t* acc_buf,
    const uint8_t* peer_buf,
    uint8_t* final_out_buf,
    size_t n_units,
    float post_scale,
    size_t rtid) {
    if constexpr (kWireBF16) {
        constexpr bool kPureNative = !(kIsLast && kNeedFinalScale);
        if constexpr (kPureNative) {
            const uintptr_t out_check = kIsLast ? reinterpret_cast<uintptr_t>(final_out_buf) : 0u;
            if ((((reinterpret_cast<uintptr_t>(acc_buf) |
                   reinterpret_cast<uintptr_t>(peer_buf) | out_check) & 31u) == 0u) &&
                ((n_units & 1u) == 0u)) {
                const size_t n_v8 = n_units >> 1;
                auto* a8 = reinterpret_cast<rs_u32x8*>(acc_buf);
                const auto* p8 = reinterpret_cast<const rs_u32x8*>(peer_buf);
                auto* o8 = reinterpret_cast<rs_u32x8*>(final_out_buf);
                #pragma unroll 4
                for (size_t i = rtid; i < n_v8; i += static_cast<size_t>(kThreads)) {
                    const rs_u32x8 av = kAccIsSmem ? a8[i] : rs_ld_cg_u8(a8 + i);
                    const rs_u32x8 pv = rs_ld_cg_u8(p8 + i);
                    const rs_u32x8 r = rs_bf16x16_add_native(av, pv);
                    if constexpr (kIsLast) {
                        rs_st_cs_u8(o8 + i, r);
                    } else if constexpr (kAccIsSmem) {
                        a8[i] = r;
                    } else {
                        rs_st_l2_u8(a8 + i, r);
                    }
                }
                return;
            }
        }
        auto* av = reinterpret_cast<int4*>(acc_buf);
        const auto* pv = reinterpret_cast<const int4*>(peer_buf);
        auto* ov = reinterpret_cast<int4*>(final_out_buf);
        #pragma unroll 4
        for (size_t i = rtid; i < n_units; i += static_cast<size_t>(kThreads)) {
            const int4 a = kAccIsSmem ? av[i] : rs_ld_cg_i4(av + i);
            const int4 b = rs_ld_cg_i4(pv + i);
            const int4 r = kPureNative
                               ? rs_bf16x8_add_native(a, b)
                               : rs_bf16x8_reduce<false, (kIsLast && kNeedFinalScale)>(a, b, 1.0f, post_scale);
            if constexpr (kIsLast) {
                rs_st_cs_i4(ov + i, r);
            } else if constexpr (kAccIsSmem) {
                av[i] = r;
            } else {
                rs_st_l2_i4(av + i, r);
            }
        }
    } else if constexpr (!kOutIsBF16) {
        const size_t n_f4 = kInIsBF16 ? (n_units * 2ULL) : n_units;
        auto* av = reinterpret_cast<float4*>(acc_buf);
        const auto* pv = reinterpret_cast<const float4*>(peer_buf);
        auto* ov = reinterpret_cast<float4*>(final_out_buf);
        #pragma unroll 4
        for (size_t i = rtid; i < n_f4; i += static_cast<size_t>(kThreads)) {
            const float4 a = kAccIsSmem ? av[i] : rs_ld_cg_f4(av + i);
            const float4 b = rs_ld_cg_f4(pv + i);
            const float4 r = rs_f4_reduce<false, (kIsLast && kNeedFinalScale)>(a, b, 1.0f, post_scale);
            if constexpr (kIsLast) {
                rs_st_cs_f4(ov + i, r);
            } else if constexpr (kAccIsSmem) {
                av[i] = r;
            } else {
                rs_st_l2_f4(av + i, r);
            }
        }
    } else {
        auto* av = reinterpret_cast<float4*>(acc_buf);
        const auto* pv = reinterpret_cast<const float4*>(peer_buf);
        if constexpr (kIsLast) {
            auto* ov = reinterpret_cast<int4*>(final_out_buf);
            #pragma unroll 2
            for (size_t i = rtid; i < n_units; i += static_cast<size_t>(kThreads)) {
                float8 fa, fb;
                fa.low = kAccIsSmem ? av[i * 2ULL + 0ULL] : rs_ld_cg_f4(av + i * 2ULL + 0ULL);
                fa.high = kAccIsSmem ? av[i * 2ULL + 1ULL] : rs_ld_cg_f4(av + i * 2ULL + 1ULL);
                fb.low = rs_ld_cg_f4(pv + i * 2ULL + 0ULL);
                fb.high = rs_ld_cg_f4(pv + i * 2ULL + 1ULL);
                const float8 r = rs_f8_reduce<false, kNeedFinalScale>(fa, fb, 1.0f, post_scale);
                rs_st_cs_i4(ov + i, rs_f8_to_bf16x8(r));
            }
        } else {
            const size_t n_f4 = n_units * 2ULL;
            #pragma unroll 4
            for (size_t i = rtid; i < n_f4; i += static_cast<size_t>(kThreads)) {
                const float4 a = kAccIsSmem ? av[i] : rs_ld_cg_f4(av + i);
                const float4 b = rs_ld_cg_f4(pv + i);
                const float4 r = rs_f4_reduce<false, false>(a, b, 1.0f, 1.0f);
                if constexpr (kAccIsSmem) {
                    av[i] = r;
                } else {
                    rs_st_l2_f4(av + i, r);
                }
            }
        }
    }
}

template <bool kMul, bool kNeedFinalScale, bool kIsLast, int kThreads>
__device__ __forceinline__ void rs_ws_fp32_to_bf16_first(
    const uint8_t* src_in,
    uint8_t* peer_acc_buf,
    uint8_t* final_out_buf,
    size_t n_units,
    float extra_mul,
    float post_scale,
    size_t rtid) {
    const auto* iv = reinterpret_cast<const float4*>(src_in);
    auto* pv = reinterpret_cast<float4*>(peer_acc_buf);
    if constexpr (kIsLast) {
        auto* ov = reinterpret_cast<int4*>(final_out_buf);
        #pragma unroll 2
        for (size_t i = rtid; i < n_units; i += static_cast<size_t>(kThreads)) {
            float8 fa, fb;
            fa.low = ld_nc_global(iv + i * 2ULL + 0ULL);
            fa.high = ld_nc_global(iv + i * 2ULL + 1ULL);
            fb.low = rs_ld_cg_f4(pv + i * 2ULL + 0ULL);
            fb.high = rs_ld_cg_f4(pv + i * 2ULL + 1ULL);
            const float8 r = rs_f8_reduce<kMul, kNeedFinalScale>(fa, fb, extra_mul, post_scale);
            rs_st_cs_i4(ov + i, rs_f8_to_bf16x8(r));
        }
    } else {
        const size_t n_f4 = n_units * 2ULL;
        #pragma unroll 4
        for (size_t i = rtid; i < n_f4; i += static_cast<size_t>(kThreads)) {
            const float4 r = rs_f4_reduce<kMul, false>(
                ld_nc_global(iv + i), rs_ld_cg_f4(pv + i), extra_mul, 1.0f);
            rs_st_l2_f4(pv + i, r);
        }
    }
}

}  // namespace pace_rs

extern "C" __global__ void __launch_bounds__(pace_rs::kTmaLaunchThreads, 1)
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
    constexpr uint64_t kSafeNvlRing = (kNvlRing > 0) ? static_cast<uint64_t>(kNvlRing) : 1ULL;
    constexpr uint64_t kSafeRdmaRing = (kRdmaRing > 0) ? static_cast<uint64_t>(kRdmaRing) : 1ULL;

    constexpr bool kDirectActive = kUseHypernodeDirect && (kNumLocalRanks >= 2);
    constexpr bool kSingleNodeDirect = (kNumNodes == 1 && kNumLocalRanks > 1 && kUseHypernodeDirect);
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
    const int alloc_sms = (kAllocSms > 0) ? kAllocSms : num_sms;

    rs_emit_arrival_beacon<kNumLocalRanks, kNumNodes>(
        devComm, rank, local_rank, node_id, arrival_sig_base);

    __shared__ int s_gin_lock;
    __shared__ int s_ooo_arrived_p;
    __shared__ RsGinRingQueue s_ring_gin_q[kRdmaRingDt2WgActive ? 2 : 1];
    __shared__ int s_hd_arrived_order[kSingleNodeDirect ? kNumLocalRanks : 1];
    __shared__ uint64_t s_in_ptrs[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_prefix_units[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_rank_stride_bytes[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_total_units;

    if (threadIdx.x == 0) {
        s_gin_lock = 0;
        s_ring_gin_q[0].head = 0u;
        s_ring_gin_q[0].tail = 0u;
        if constexpr (kRdmaRingDt2WgActive) {
            s_ring_gin_q[1].head = 0u;
            s_ring_gin_q[1].tail = 0u;
        }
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
        __syncthreads();
    }

    const size_t total_units = kSingleTensor ? (per_rank_elems / kUnitElems) : s_total_units;
    size_t sm_u_start = 0, sm_u_end = 0;
    get_work_range<size_t>(total_units, num_sms, sm_id, sm_u_start, sm_u_end);
    const size_t sm_units = sm_u_end - sm_u_start;
    const size_t seg_batch = ceil_div<size_t>(sm_units, kSlotUnits);
    if (seg_batch == 0) {
        return;
    }

    const float inv_num_ranks = kNeedAvg ? (1.0f / static_cast<float>(kNumRanks)) : 1.0f;
    const float post_scale = (kNeedAvg ? inv_num_ranks : 1.0f) * (kMul ? extra_post_mul : 1.0f);

    const uint8_t* in_base = reinterpret_cast<const uint8_t*>(in_ptr);
    uint8_t* out_base = reinterpret_cast<uint8_t*>(out_ptr);
    const size_t in_rank_stride_bytes = per_rank_elems * kInElemBytes;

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

    extern __shared__ uint8_t smem_dyn[];

    // =========================================================================
    // Mode 2-TR: 512-Thread Blackwell Direct-Thread Pipelined Sub-Slot Ring RS
    //   - Single-node 2 <= Nlr <= 4, ZERO SMEM bounce, direct P2P v8.u32 / v4
    //   - Unidir (kNlr4Bidir=false): 1 WG x 512T, alternating CW/CCW per SM
    //   - Bidir  (kNlr4Bidir=true):  2 WGs x 256T per SM (WG0 CW, WG1 CCW)
    // =========================================================================
    if constexpr (kNlr4ThreadRing) {
        static_assert(!kNlr4ThreadRing || (kNumNodes == 1 && kNumLocalRanks >= 2 && kNumLocalRanks <= 4),
                      "RS 512T Direct-Thread Ring requires single-node 2 <= kNumLocalRanks <= 4");
        constexpr size_t kOutUnitBytes = kUnitElems * kOutElemBytes;
        constexpr size_t kWgStride = kUseWG ? static_cast<size_t>(kWG) : 1ULL;
        constexpr size_t kSmNvlBytes = kWgStride * static_cast<size_t>(kSafeNvlRing) * kSlotBytes;
        constexpr int kNumWg = kNlr4Bidir ? 2 : 1;
        constexpr int kWgT = kNlr4Bidir ? 256 : 512;
        constexpr size_t kWgNvlBytes = kSmNvlBytes / static_cast<size_t>(kNumWg);

        const int tr_wg = kNlr4Bidir ? static_cast<int>(threadIdx.x >> 8) : 0;
        const size_t tr_tid = kNlr4Bidir ? static_cast<size_t>(threadIdx.x & 255u) : static_cast<size_t>(threadIdx.x);
        auto tr_sync = [&]() {
            if constexpr (kNlr4Bidir) {
                asm volatile("bar.sync %0, %1;" :: "r"(tr_wg + 1), "n"(256) : "memory");
            } else {
                __syncthreads();
            }
        };

        size_t wg_lo = 0, wg_hi = sm_units;
        if constexpr (kNlr4Bidir) {
            get_work_range<size_t>(sm_units, 2, tr_wg, wg_lo, wg_hi);
        }
        const size_t wg_u_start = sm_u_start + wg_lo;
        const size_t wg_u_end = sm_u_start + wg_hi;
        const size_t wg_units = wg_u_end - wg_u_start;
        if (wg_units == 0) {
            return;
        }

        const bool ccw = kNlr4Bidir
                             ? (tr_wg != 0)
                             : ((num_sms >= 2) && (kNumLocalRanks >= 2) && ((sm_id & 1) != 0));
        const int nvl_next = ccw
                                 ? (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1))
                                 : (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1));
        const int nvl_prev = ccw
                                 ? (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1))
                                 : (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1));

        const size_t total_in_bytes = total_units * kInUnitBytes * static_cast<size_t>(kNumRanks);
        const bool l2_hot = (total_in_bytes <= 128ULL * 1024ULL * 1024ULL);
        constexpr int kEffSubKb = (kNlr4SubKb > 0) ? kNlr4SubKb : kRingSubKb;
        size_t target_sub_bytes = (kEffSubKb > 0)
                                      ? (static_cast<size_t>(kEffSubKb) * 1024ULL)
                                      : (l2_hot ? 65536ULL : 131072ULL);
        const size_t max_sub_bytes = (kWgNvlBytes / 2ULL) & ~size_t(63);
        if (target_sub_bytes > max_sub_bytes) {
            target_sub_bytes = max_sub_bytes;
        }
        size_t sub_units = target_sub_bytes / kWireUnitBytes;
        if (sub_units < 1ULL) {
            sub_units = 1ULL;
        }
        const size_t slot_stride = align_up<size_t>(sub_units * kWireUnitBytes, 64ULL);
        const size_t max_ring = kWgNvlBytes / slot_stride;
        const size_t target_w = (kNlr4Bidir && slot_stride >= 262144ULL) ? 2ULL : 4ULL;
        const size_t ring_slots = (max_ring >= 2ULL * target_w)
                                      ? (2ULL * target_w)
                                      : ((max_ring >= 2ULL) ? max_ring : 1ULL);
        const size_t win_w = (target_w <= ring_slots) ? target_w : ring_slots;

        const size_t wg_nvl_base_off =
            static_cast<size_t>(sm_id) * kSmNvlBytes + static_cast<size_t>(tr_wg) * kWgNvlBytes;
        uint8_t* local_nvl_base = reinterpret_cast<uint8_t*>(gin_win_ptr) + wg_nvl_base_off;
        uint8_t* next_nvl_base = rs_peer_data_ptr(nvl_next, local_rank, gmem_barrier, gin_win_ptr, local_nvl_base);

        uint64_t* my_data_sig =
            rs_thr_ring_data_sig_ptr<kNlr4Bidir>(local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, tr_wg);
        uint64_t* next_data_sig =
            rs_thr_ring_data_sig_ptr<kNlr4Bidir>(nvl_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, tr_wg);
        uint64_t* my_ack_sig =
            rs_thr_ring_ack_sig_ptr<kNlr4Bidir>(local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, tr_wg);
        uint64_t* prev_ack_sig =
            rs_thr_ring_ack_sig_ptr<kNlr4Bidir>(nvl_prev, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, tr_wg);
        uint64_t* gstart_ptr =
            rs_thr_ring_gstart_ptr<kNlr4Bidir>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, tr_wg);

        const uint64_t init_seq = __ldg(gstart_ptr);
        uint64_t send_seq = init_seq;
        uint64_t recv_seq = init_seq;

        auto copy_hop0 = [&](int wrank, size_t seg_u_off, size_t seg_units, uint8_t* dst_slot) {
            if constexpr (kSingleTensor) {
                const uint8_t* src_in =
                    in_base + static_cast<size_t>(wrank) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                if (l2_hot) {
                    rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, true, kWgT, 4>(
                        src_in, dst_slot, seg_units, extra_mul, tr_tid);
                } else {
                    rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, false, kWgT, 4>(
                        src_in, dst_slot, seg_units, extra_mul, tr_tid);
                }
            } else {
                int t = find_rs_tensor(seg_u_off);
                size_t cur = seg_u_off;
                size_t dst_off = 0;
                size_t rem = seg_units;
                while (rem > 0) {
                    while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                        ++t;
                    }
                    const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                    const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                    const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t]) +
                                            static_cast<size_t>(wrank) * s_rank_stride_bytes[t] +
                                            (cur - t_lb) * kInUnitBytes;
                    if (l2_hot) {
                        rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, true, kWgT, 4>(
                            src_in, dst_slot + dst_off, sub_u, extra_mul, tr_tid);
                    } else {
                        rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, false, kWgT, 4>(
                            src_in, dst_slot + dst_off, sub_u, extra_mul, tr_tid);
                    }
                    cur += sub_u;
                    dst_off += sub_u * kWireUnitBytes;
                    rem -= sub_u;
                }
            }
        };

        auto reduce_hop_mid = [&](int wrank, size_t seg_u_off, size_t seg_units,
                                  const uint8_t* peer_slot, uint8_t* dst_slot) {
            if constexpr (kSingleTensor) {
                const uint8_t* src_in =
                    in_base + static_cast<size_t>(wrank) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                if (l2_hot) {
                    rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, false, true, kWgT>(
                        src_in, peer_slot, dst_slot, seg_units, extra_mul, post_scale, tr_tid);
                } else {
                    rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, false, false, kWgT>(
                        src_in, peer_slot, dst_slot, seg_units, extra_mul, post_scale, tr_tid);
                }
            } else {
                int t = find_rs_tensor(seg_u_off);
                size_t cur = seg_u_off;
                size_t off_b = 0;
                size_t rem = seg_units;
                while (rem > 0) {
                    while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                        ++t;
                    }
                    const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                    const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                    const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t]) +
                                            static_cast<size_t>(wrank) * s_rank_stride_bytes[t] +
                                            (cur - t_lb) * kInUnitBytes;
                    if (l2_hot) {
                        rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, false, true, kWgT>(
                            src_in, peer_slot + off_b, dst_slot + off_b, sub_u, extra_mul, post_scale, tr_tid);
                    } else {
                        rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, false, false, kWgT>(
                            src_in, peer_slot + off_b, dst_slot + off_b, sub_u, extra_mul, post_scale, tr_tid);
                    }
                    cur += sub_u;
                    off_b += sub_u * kWireUnitBytes;
                    rem -= sub_u;
                }
            }
        };

        auto reduce_hop_final = [&](int wrank, size_t seg_u_off, size_t seg_units,
                                    const uint8_t* peer_slot, uint8_t* dst_out) {
            if constexpr (kSingleTensor) {
                const uint8_t* src_in =
                    in_base + static_cast<size_t>(wrank) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, true, false, kWgT>(
                    src_in, peer_slot, dst_out, seg_units, extra_mul, post_scale, tr_tid);
            } else {
                int t = find_rs_tensor(seg_u_off);
                size_t cur = seg_u_off;
                size_t peer_off = 0;
                size_t out_off = 0;
                size_t rem = seg_units;
                while (rem > 0) {
                    while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                        ++t;
                    }
                    const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                    const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                    const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t]) +
                                            static_cast<size_t>(wrank) * s_rank_stride_bytes[t] +
                                            (cur - t_lb) * kInUnitBytes;
                    rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, true, false, kWgT>(
                        src_in, peer_slot + peer_off, dst_out + out_off, sub_u, extra_mul, post_scale, tr_tid);
                    cur += sub_u;
                    peer_off += sub_u * kWireUnitBytes;
                    out_off += sub_u * kOutUnitBytes;
                    rem -= sub_u;
                }
            }
        };

        const size_t num_steps = ceil_div<size_t>(wg_units, sub_units);
        for (size_t w0 = 0; w0 < num_steps; w0 += win_w) {
            const size_t cur_w = ((num_steps - w0) < win_w) ? (num_steps - w0) : win_w;
            for (int h = 0; h < kNumLocalRanks; ++h) {
                const int wrank = ccw
                                      ? ((local_rank + 1 + h) % kNumLocalRanks)
                                      : ((local_rank - 1 - h + 2 * kNumLocalRanks) % kNumLocalRanks);
                const bool has_peer_in = (h > 0);
                const bool is_final_out = (h == kNumLocalRanks - 1);
                for (size_t wi = 0; wi < cur_w; ++wi) {
                    const size_t st = w0 + wi;
                    const size_t seg_u_off = wg_u_start + st * sub_units;
                    const size_t seg_units =
                        ((wg_u_end - seg_u_off) < sub_units) ? (wg_u_end - seg_u_off) : sub_units;
                    const uint64_t need_data = recv_seq + 1ULL;
                    const size_t read_slot = static_cast<size_t>(recv_seq % ring_slots);
                    const uint64_t ack_before = send_seq;
                    const size_t write_slot = static_cast<size_t>(send_seq % ring_slots);

                    if (tr_tid == 0) {
                        if (has_peer_in) {
                            rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                my_data_sig, need_data, rank, nvl_prev, cuda_device_id, "tr_data", h,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        if (!is_final_out && ack_before >= ring_slots) {
                            rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                my_ack_sig, ack_before - ring_slots + 1ULL, rank, nvl_next, cuda_device_id, "tr_ack", h,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                    }
                    tr_sync();

                    if (!has_peer_in) {
                        copy_hop0(wrank, seg_u_off, seg_units, next_nvl_base + write_slot * slot_stride);
                    } else if (!is_final_out) {
                        reduce_hop_mid(wrank, seg_u_off, seg_units,
                                       local_nvl_base + read_slot * slot_stride,
                                       next_nvl_base + write_slot * slot_stride);
                    } else {
                        reduce_hop_final(wrank, seg_u_off, seg_units,
                                         local_nvl_base + read_slot * slot_stride,
                                         out_base + seg_u_off * kOutUnitBytes);
                    }

                    tr_sync();
                    if (tr_tid == 0) {
                        if (!is_final_out) {
                            ++send_seq;
                            st_release_sys_global(next_data_sig, send_seq);
                        }
                        if (has_peer_in) {
                            ++recv_seq;
                            st_release_sys_global(prev_ack_sig, recv_seq);
                        }
                    }
                }
            }
        }

        if (tr_tid == 0 && send_seq > init_seq) {
            rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                my_ack_sig, send_seq, rank, nvl_next, cuda_device_id, "tr_fin", tr_wg,
                devComm, local_rank, node_id, arrival_sig_base, round_n);
            st_na_global(gstart_ptr, send_seq);
        }
        return;
    }

    // =========================================================================
    // Mode 3-DT: Direct-Thread v8.u32 1-Hop Pure RDMA Direct-Push (256T / 512T)
    //   - ZERO SMEM bounce: all threads blast in_buf[p] -> rdma_send[p] + immediate gin_tx.put
    //   - ZERO SMEM N-way FP32 register reduction straight to out_buf
    // =========================================================================
    if constexpr (kRdmaDirectThrActive) {
        static_assert(!kRdmaDirectThrActive || (kNumNodes > 1 && kNumLocalRanks == 1 && kNumNodes <= 16),
                      "RS Direct-Thread RDMA Direct-Push requires pure RDMA with N <= 16");
        constexpr int kDirPeers = (kNumNodes > 1) ? (kNumNodes - 1) : 1;
        constexpr size_t kOutUnitBytes = kUnitElems * kOutElemBytes;
        constexpr size_t kWgStride = kUseWG ? static_cast<size_t>(kWG) : 1ULL;
        constexpr size_t kSmHalfBytes = kWgStride * static_cast<size_t>(kSafeRdmaRing) * kSlotBytes;
        constexpr bool kStageL2Hot = !kRdmaDirectPipe;
        constexpr size_t kLocalSmemCap = ((kRdmaDirectPipe || kRdmaDirectPw) && kRdmaDirectSmemBytes > 0)
                                             ? static_cast<size_t>(kRdmaDirectSmemBytes)
                                             : 0ULL;

        ncclGin gin_tx = rs_make_gin_split<kGinOpt, kGinSplitCtx>(devComm, sm_id, false);
        ncclGin gin_rx = rs_make_gin_split<kGinOpt, kGinSplitCtx>(devComm, sm_id, true);
        ncclTeam world = ncclTeamWorld(devComm);

        const uint32_t dir_data_sig_idx =
            static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) + static_cast<uint32_t>((alloc_sms * kWG + sm_id) * 2);
        const uint32_t dir_ack_sig_idx =
            static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) + static_cast<uint32_t>((alloc_sms * kWG + sm_id) * 2 + 1);
        uint64_t* dir_step_ptr = reinterpret_cast<uint64_t*>(
            reinterpret_cast<uint8_t*>(gmem_barrier) + kRsRdmaDirectSigOffset) + sm_id;

        const size_t sm_send_base_off = static_cast<size_t>(sm_id) * kSmHalfBytes;
        const size_t sm_recv_base_off = static_cast<size_t>(alloc_sms + sm_id) * kSmHalfBytes;
        auto* gin_win_u8 = reinterpret_cast<uint8_t*>(gin_win_ptr);

        const size_t sm_wire_bytes = sm_units * kWireUnitBytes;
        const size_t padded_sm_bytes = align_up<size_t>(sm_wire_bytes, 32ULL);
        size_t dir_ring = 1ULL;
        size_t dir_seg_units = sm_units;
        size_t peer_stride_bytes = padded_sm_bytes;
        if (static_cast<size_t>(kDirPeers) * padded_sm_bytes > kSmHalfBytes) {
            dir_ring = (kSmHalfBytes >= 2ULL * static_cast<size_t>(kDirPeers) * static_cast<size_t>(kChunkBytes))
                           ? 2ULL
                           : 1ULL;
            const size_t max_peer_bytes =
                (kSmHalfBytes / (dir_ring * static_cast<size_t>(kDirPeers))) &
                ~(static_cast<size_t>(kChunkBytes) - 1ULL);
            dir_seg_units = max_peer_bytes / kWireUnitBytes;
            peer_stride_bytes = dir_seg_units * kWireUnitBytes;
        }
        if constexpr (kRdmaDirectSubKb > 0) {
            const size_t req_bytes = (static_cast<size_t>(kRdmaDirectSubKb) * 1024ULL) & ~size_t(31);
            const size_t sub_cap_units = req_bytes / kWireUnitBytes;
            if (sub_cap_units >= 16ULL && sub_cap_units < dir_seg_units) {
                dir_seg_units = sub_cap_units;
                peer_stride_bytes = align_up<size_t>(dir_seg_units * kWireUnitBytes, 32ULL);
                dir_ring = (kSmHalfBytes >= 2ULL * static_cast<size_t>(kDirPeers) * peer_stride_bytes)
                               ? 2ULL
                               : 1ULL;
            }
        }
        if constexpr (kRdmaDirectPwActive) {
            if (peer_stride_bytes > 0ULL) {
                const size_t max_slots = kSmHalfBytes / (static_cast<size_t>(kDirPeers) * peer_stride_bytes);
                dir_ring = (max_slots >= 4ULL) ? 4ULL : ((max_slots >= 2ULL) ? 2ULL : 1ULL);
            }
            const size_t ws_ring_stride = static_cast<size_t>(kDirPeers) * peer_stride_bytes;
            const size_t ws_num_segs = (sm_units > 0 && dir_seg_units > 0)
                                           ? ceil_div<size_t>(sm_units, dir_seg_units)
                                           : 0ULL;
            constexpr int kDirSendThreads = 128;
            constexpr int kDirSendPutThreads = 160;
            constexpr int kDirRecvThreads = 256;
            constexpr int kDirWsTotalThreads = 416;
            constexpr bool kFp32ToBf16 = (!kInIsBF16) && kOutIsBF16;

            const size_t tid = static_cast<size_t>(threadIdx.x);
            const uint32_t dir_ooo_base =
                static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) +
                static_cast<uint32_t>(alloc_sms * (kWG + 1) * 2 + sm_id * kNumNodes);
            const uint32_t dir_slot_ack_base =
                static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) +
                static_cast<uint32_t>(alloc_sms * ((kWG + 1) * 2 + kNumNodes) + sm_id * 4);
            uint64_t* ooo_step_ptr = dir_step_ptr + static_cast<size_t>(alloc_sms);
            uint64_t* ooo_layout_ptr = dir_step_ptr + static_cast<size_t>(alloc_sms) * 4ULL;
            const uint64_t init_dir_step = __ldg(ooo_step_ptr);
            const uint64_t cur_layout =
                (static_cast<uint64_t>(peer_stride_bytes) << 4u) | static_cast<uint64_t>(dir_ring);
            const uint64_t prev_layout = __ldg(ooo_layout_ptr);
            if (prev_layout != 0ULL && prev_layout != cur_layout && init_dir_step > 0ULL && tid == 0ULL) {
                const uint64_t drain_n = (init_dir_step < 4ULL) ? init_dir_step : 4ULL;
                for (uint64_t k = 0; k < drain_n; ++k) {
                    const uint64_t last_g = init_dir_step - 1ULL - k;
                    const uint32_t last_ack_sig =
                        dir_slot_ack_base + static_cast<uint32_t>(last_g & 3ULL);
                    const uint64_t final_ack =
                        ((last_g >> 2) + 1ULL) * static_cast<uint64_t>(kDirPeers);
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_rx, last_ack_sig, final_ack, rank, rank, cuda_device_id, "rdir_ws_lchg", 0,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
            }

            asm volatile("bar.sync 0, %0;" :: "n"(kDirWsTotalThreads) : "memory");

            if (tid < static_cast<size_t>(kDirSendThreads)) {
                auto stage_peer_seg_128 = [&](int dst_peer, size_t seg_u_off, size_t seg_units, uint8_t* dst_seg) {
                    if constexpr (kSingleTensor) {
                        const uint8_t* src_in =
                            in_base + static_cast<size_t>(dst_peer) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                        rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, true, kDirSendThreads, 4>(
                            src_in, dst_seg, seg_units, extra_mul, tid);
                    } else {
                        int t = find_rs_tensor(seg_u_off);
                        size_t cur = seg_u_off;
                        size_t dst_off = 0;
                        size_t rem = seg_units;
                        while (rem > 0) {
                            while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                                ++t;
                            }
                            const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                            const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                            const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t]) +
                                                    static_cast<size_t>(dst_peer) * s_rank_stride_bytes[t] +
                                                    (cur - t_lb) * kInUnitBytes;
                            rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, true, kDirSendThreads, 4>(
                                src_in, dst_seg + dst_off, sub_u, extra_mul, tid);
                            cur += sub_u;
                            dst_off += sub_u * kWireUnitBytes;
                            rem -= sub_u;
                        }
                    }
                };

                for (size_t seg = 0; seg < ws_num_segs; ++seg) {
                    const uint64_t gstep = init_dir_step + static_cast<uint64_t>(seg);
                    const size_t rslot = static_cast<size_t>(gstep % dir_ring);
                    const size_t seg_u_off = sm_u_start + seg * dir_seg_units;
                    const size_t seg_units =
                        (sm_u_end - seg_u_off) < dir_seg_units ? (sm_u_end - seg_u_off) : dir_seg_units;

                    if (gstep >= static_cast<uint64_t>(dir_ring)) {
                        if (tid == 0ULL) {
                            const uint64_t prev_gstep = gstep - static_cast<uint64_t>(dir_ring);
                            const uint32_t prev_ack_sig =
                                dir_slot_ack_base + static_cast<uint32_t>(prev_gstep & 3ULL);
                            const uint64_t need_ack =
                                ((prev_gstep >> 2) + 1ULL) * static_cast<uint64_t>(kDirPeers);
                            rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                gin_rx, prev_ack_sig, need_ack, rank, rank, cuda_device_id, "rdir_ws_ack", 0,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        asm volatile("bar.sync 1, %0;" :: "n"(kDirSendThreads) : "memory");
                    }

                    for (int p = 0; p < kDirPeers; ++p) {
                        const int dst_peer = (rank + 1 + ((p + sm_id) % kDirPeers)) % kNumNodes;
                        const size_t my_send_off =
                            sm_send_base_off + rslot * ws_ring_stride + static_cast<size_t>(p) * peer_stride_bytes;
                        stage_peer_seg_128(dst_peer, seg_u_off, seg_units, gin_win_u8 + my_send_off);
                        asm volatile("bar.sync 2, %0;" :: "n"(kDirSendPutThreads) : "memory");
                    }
                }
            } else if (tid < static_cast<size_t>(kDirSendPutThreads)) {
                for (size_t seg = 0; seg < ws_num_segs; ++seg) {
                    const uint64_t gstep = init_dir_step + static_cast<uint64_t>(seg);
                    const size_t rslot = static_cast<size_t>(gstep % dir_ring);
                    const size_t seg_u_off = sm_u_start + seg * dir_seg_units;
                    const size_t seg_units =
                        (sm_u_end - seg_u_off) < dir_seg_units ? (sm_u_end - seg_u_off) : dir_seg_units;
                    const size_t seg_wire_bytes = seg_units * kWireUnitBytes;

                    for (int p = 0; p < kDirPeers; ++p) {
                        asm volatile("bar.sync 2, %0;" :: "n"(kDirSendPutThreads) : "memory");
                        if (tid == static_cast<size_t>(kDirSendThreads)) {
                            const int dst_peer = (rank + 1 + ((p + sm_id) % kDirPeers)) % kNumNodes;
                            const int sender_slot_at_dst = (rank < dst_peer) ? rank : (rank - 1);
                            const size_t my_send_off =
                                sm_send_base_off + rslot * ws_ring_stride + static_cast<size_t>(p) * peer_stride_bytes;
                            const size_t peer_recv_off =
                                sm_recv_base_off + rslot * ws_ring_stride +
                                static_cast<size_t>(sender_slot_at_dst) * peer_stride_bytes;
                            const uint32_t peer_data_sig =
                                dir_ooo_base + static_cast<uint32_t>(sender_slot_at_dst);
                            if constexpr (!kGinSplitCtx) {
                                rs_gin_lock(&s_gin_lock);
                            }
                            gin_tx.put(world, dst_peer, gin_win, peer_recv_off, gin_win, my_send_off,
                                       seg_wire_bytes, ncclGin_SignalInc{peer_data_sig},
                                       ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                       cuda::thread_scope_device, cuda::thread_scope_system,
                                       kGinOptFlags);
                            if constexpr (!kGinSplitCtx) {
                                rs_gin_unlock(&s_gin_lock);
                            }
                        }
                    }
                }
            } else {
                const size_t rtid = tid - static_cast<size_t>(kDirSendPutThreads);

                auto init_local_acc_256 = [&](size_t seg_u_off, size_t seg_units, uint8_t* dst_acc, bool dst_is_smem) {
                    auto run_one = [&](const uint8_t* src_in, uint8_t* d, size_t u) {
                        if (dst_is_smem) {
                            rs_ws_init_acc<kInIsBF16, kWireBF16, kOutIsBF16, kMul, true, kDirRecvThreads>(
                                src_in, d, u, extra_mul, rtid);
                        } else {
                            rs_ws_init_acc<kInIsBF16, kWireBF16, kOutIsBF16, kMul, false, kDirRecvThreads>(
                                src_in, d, u, extra_mul, rtid);
                        }
                    };
                    if constexpr (kSingleTensor) {
                        const uint8_t* src_in =
                            in_base + static_cast<size_t>(rank) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                        run_one(src_in, dst_acc, seg_units);
                    } else {
                        int t = find_rs_tensor(seg_u_off);
                        size_t cur = seg_u_off;
                        size_t dst_off = 0;
                        size_t rem = seg_units;
                        while (rem > 0) {
                            while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                                ++t;
                            }
                            const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                            const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                            const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t]) +
                                                    static_cast<size_t>(rank) * s_rank_stride_bytes[t] +
                                                    (cur - t_lb) * kInUnitBytes;
                            run_one(src_in, dst_acc + dst_off, sub_u);
                            cur += sub_u;
                            dst_off += sub_u * kWireUnitBytes;
                            rem -= sub_u;
                        }
                    }
                };

                auto fp32_bf16_first_256 = [&](size_t seg_u_off, size_t seg_units,
                                               uint8_t* peer_acc, uint8_t* dst_out, bool is_last) {
                    if constexpr (kFp32ToBf16) {
                        auto run_one = [&](const uint8_t* src_in, uint8_t* pa, uint8_t* fo, size_t u) {
                            if (is_last) {
                                rs_ws_fp32_to_bf16_first<kMul, kNeedFinalScale, true, kDirRecvThreads>(
                                    src_in, pa, fo, u, extra_mul, post_scale, rtid);
                            } else {
                                rs_ws_fp32_to_bf16_first<kMul, kNeedFinalScale, false, kDirRecvThreads>(
                                    src_in, pa, fo, u, extra_mul, post_scale, rtid);
                            }
                        };
                        if constexpr (kSingleTensor) {
                            const uint8_t* src_in =
                                in_base + static_cast<size_t>(rank) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                            run_one(src_in, peer_acc, dst_out, seg_units);
                        } else {
                            int t = find_rs_tensor(seg_u_off);
                            size_t cur = seg_u_off;
                            size_t wire_off = 0;
                            size_t out_off = 0;
                            size_t rem = seg_units;
                            while (rem > 0) {
                                while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                                    ++t;
                                }
                                const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                                const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                                const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t]) +
                                                        static_cast<size_t>(rank) * s_rank_stride_bytes[t] +
                                                        (cur - t_lb) * kInUnitBytes;
                                run_one(src_in, peer_acc + wire_off, dst_out + out_off, sub_u);
                                cur += sub_u;
                                wire_off += sub_u * kWireUnitBytes;
                                out_off += sub_u * kOutUnitBytes;
                                rem -= sub_u;
                            }
                        }
                    } else {
                        (void)seg_u_off;
                        (void)seg_units;
                        (void)peer_acc;
                        (void)dst_out;
                        (void)is_last;
                    }
                };

                for (size_t seg = 0; seg < ws_num_segs; ++seg) {
                    const uint64_t gstep = init_dir_step + static_cast<uint64_t>(seg);
                    const size_t rslot = static_cast<size_t>(gstep % dir_ring);
                    const uint64_t ep = gstep + 1ULL;
                    const size_t seg_u_off = sm_u_start + seg * dir_seg_units;
                    const size_t seg_units =
                        (sm_u_end - seg_u_off) < dir_seg_units ? (sm_u_end - seg_u_off) : dir_seg_units;
                    const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                    const bool use_smem_acc = (kLocalSmemCap > 0ULL) && (seg_wire_bytes <= kLocalSmemCap);
                    uint8_t* recv_ring_base = gin_win_u8 + sm_recv_base_off + rslot * ws_ring_stride;
                    uint8_t* dst_out_seg = out_base + seg_u_off * kOutUnitBytes;

                    if (use_smem_acc) {
                        init_local_acc_256(seg_u_off, seg_units, smem_dyn, true);
                    } else if constexpr (!kFp32ToBf16) {
                        init_local_acc_256(seg_u_off, seg_units, dst_out_seg, false);
                    }

                    uint32_t rem_mask = (1u << kDirPeers) - 1u;
                    int fp32_bf16_acc_peer = -1;
                    for (int done = 0; done < kDirPeers; ++done) {
                        const bool is_first = (done == 0);
                        const bool is_last = (done == kDirPeers - 1);
                        if (rtid == 0ULL) {
                            const uint64_t start_t = clock64();
                            int chosen = -1;
                            while (chosen < 0) {
                                #pragma unroll
                                for (int k = 0; k < kDirPeers; ++k) {
                                    const int cand = (done + sm_id + k) % kDirPeers;
                                    if ((rem_mask & (1u << cand)) != 0u) {
                                        if (gin_tx.readSignal(dir_ooo_base + static_cast<uint32_t>(cand)) >= ep) {
                                            chosen = cand;
                                            break;
                                        }
                                    }
                                }
                                if (chosen < 0 && (clock64() - start_t > NUM_TIMEOUT_CYCLES)) {
                                    printf("[rank %d dev %d sm %d rdir_ws_data seg=%llu]: timeout ep=%llu rem=0x%x\n",
                                           rank, cuda_device_id, sm_id, static_cast<unsigned long long>(seg),
                                           static_cast<unsigned long long>(ep), rem_mask);
                                    __trap();
                                }
                            }
                            rem_mask &= ~(1u << chosen);
                            s_ooo_arrived_p = chosen;
                        }
                        asm volatile("bar.sync 3, %0;" :: "n"(kDirRecvThreads) : "memory");
                        const int p = s_ooo_arrived_p;
                        uint8_t* peer_ptr = recv_ring_base + static_cast<size_t>(p) * peer_stride_bytes;

                        if (use_smem_acc) {
                            if (is_last) {
                                rs_ws_accum_peer<kInIsBF16, kWireBF16, kOutIsBF16, kNeedFinalScale, true, true, kDirRecvThreads>(
                                    smem_dyn, peer_ptr, dst_out_seg, seg_units, post_scale, rtid);
                            } else {
                                rs_ws_accum_peer<kInIsBF16, kWireBF16, kOutIsBF16, kNeedFinalScale, true, false, kDirRecvThreads>(
                                    smem_dyn, peer_ptr, dst_out_seg, seg_units, post_scale, rtid);
                            }
                        } else if constexpr (!kFp32ToBf16) {
                            if (is_last) {
                                rs_ws_accum_peer<kInIsBF16, kWireBF16, kOutIsBF16, kNeedFinalScale, false, true, kDirRecvThreads>(
                                    dst_out_seg, peer_ptr, dst_out_seg, seg_units, post_scale, rtid);
                            } else {
                                rs_ws_accum_peer<kInIsBF16, kWireBF16, kOutIsBF16, kNeedFinalScale, false, false, kDirRecvThreads>(
                                    dst_out_seg, peer_ptr, dst_out_seg, seg_units, post_scale, rtid);
                            }
                        } else {
                            if (is_first) {
                                fp32_bf16_acc_peer = p;
                                fp32_bf16_first_256(seg_u_off, seg_units, peer_ptr, dst_out_seg, is_last);
                            } else {
                                uint8_t* acc_ptr =
                                    recv_ring_base + static_cast<size_t>(fp32_bf16_acc_peer) * peer_stride_bytes;
                                if (is_last) {
                                    rs_ws_accum_peer<kInIsBF16, kWireBF16, kOutIsBF16, kNeedFinalScale, false, true, kDirRecvThreads>(
                                        acc_ptr, peer_ptr, dst_out_seg, seg_units, post_scale, rtid);
                                } else {
                                    rs_ws_accum_peer<kInIsBF16, kWireBF16, kOutIsBF16, kNeedFinalScale, false, false, kDirRecvThreads>(
                                        acc_ptr, peer_ptr, dst_out_seg, seg_units, post_scale, rtid);
                                }
                            }
                        }

                        asm volatile("bar.sync 3, %0;" :: "n"(kDirRecvThreads) : "memory");
                        const bool is_ack_thread = kGinSplitCtx ? (rtid == 32ULL) : (rtid == 0ULL);
                        if (is_ack_thread) {
                            const bool defer_acc_ack = (!use_smem_acc) && kFp32ToBf16 && (p == fp32_bf16_acc_peer) && (!is_last);
                            if (!defer_acc_ack) {
                                const uint32_t cur_ack_sig =
                                    dir_slot_ack_base + static_cast<uint32_t>(gstep & 3ULL);
                                const int src_rank = (p < rank) ? p : (p + 1);
                                if constexpr (!kGinSplitCtx) {
                                    rs_gin_lock(&s_gin_lock);
                                }
                                gin_rx.signal(world, src_rank, ncclGin_SignalInc{cur_ack_sig},
                                              ncclCoopThread{}, ncclGin_None{},
                                              cuda::thread_scope_system, cuda::thread_scope_device,
                                              kGinOptFlags);
                                if ((!use_smem_acc) && kFp32ToBf16 && is_last && fp32_bf16_acc_peer >= 0 &&
                                    fp32_bf16_acc_peer != p) {
                                    const int acc_src =
                                        (fp32_bf16_acc_peer < rank) ? fp32_bf16_acc_peer : (fp32_bf16_acc_peer + 1);
                                    gin_rx.signal(world, acc_src, ncclGin_SignalInc{cur_ack_sig},
                                                  ncclCoopThread{}, ncclGin_None{},
                                                  cuda::thread_scope_system, cuda::thread_scope_device,
                                                  kGinOptFlags);
                                }
                                if constexpr (!kGinSplitCtx) {
                                    rs_gin_unlock(&s_gin_lock);
                                }
                            }
                        }
                    }
                }
            }

            asm volatile("bar.sync 0, %0;" :: "n"(kDirWsTotalThreads) : "memory");
            if (tid == 0ULL && ws_num_segs > 0ULL) {
                if constexpr (!kRdmaNoExitAck) {
                    const size_t drain_n = (ws_num_segs < 4ULL) ? ws_num_segs : 4ULL;
                    for (size_t k = 0; k < drain_n; ++k) {
                        const uint64_t last_g = init_dir_step + static_cast<uint64_t>(ws_num_segs - 1ULL - k);
                        const uint32_t last_ack_sig =
                            dir_slot_ack_base + static_cast<uint32_t>(last_g & 3ULL);
                        const uint64_t final_ack =
                            ((last_g >> 2) + 1ULL) * static_cast<uint64_t>(kDirPeers);
                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                            gin_rx, last_ack_sig, final_ack, rank, rank, cuda_device_id, "rdir_ws_fin", 0,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                }
                st_na_global(ooo_step_ptr, init_dir_step + static_cast<uint64_t>(ws_num_segs));
                st_na_global(ooo_layout_ptr, cur_layout);
            }
            return;
        }
        const size_t ring_stride_bytes = static_cast<size_t>(kDirPeers) * peer_stride_bytes;
        const size_t num_segs = (sm_units > 0 && dir_seg_units > 0)
                                    ? ceil_div<size_t>(sm_units, dir_seg_units)
                                    : 0ULL;
        const size_t tid = static_cast<size_t>(threadIdx.x);

        auto stage_peer_seg = [&](int dst_peer, size_t seg_u_off, size_t seg_units, uint8_t* dst_seg) {
            if constexpr (kSingleTensor) {
                const uint8_t* src_in =
                    in_base + static_cast<size_t>(dst_peer) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kStageL2Hot, kRdmaDirThrEff, 4>(
                    src_in, dst_seg, seg_units, extra_mul, tid);
            } else {
                int t = find_rs_tensor(seg_u_off);
                size_t cur = seg_u_off;
                size_t dst_off = 0;
                size_t rem = seg_units;
                while (rem > 0) {
                    while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                        ++t;
                    }
                    const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                    const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                    const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t]) +
                                            static_cast<size_t>(dst_peer) * s_rank_stride_bytes[t] +
                                            (cur - t_lb) * kInUnitBytes;
                    rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kStageL2Hot, kRdmaDirThrEff, 4>(
                        src_in, dst_seg + dst_off, sub_u, extra_mul, tid);
                    cur += sub_u;
                    dst_off += sub_u * kWireUnitBytes;
                    rem -= sub_u;
                }
            }
        };

        auto preload_local_to_smem = [&](size_t seg_u_off, size_t seg_units) -> bool {
            if constexpr (kLocalSmemCap == 0ULL) {
                (void)seg_u_off;
                (void)seg_units;
                return false;
            } else {
                if (seg_units * kInUnitBytes > kLocalSmemCap) {
                    return false;
                }
                if constexpr (kSingleTensor) {
                    const uint8_t* src_in =
                        in_base + static_cast<size_t>(rank) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                    rs_dir_copy_raw_to_smem<kInUnitBytes, kRdmaDirThrEff>(src_in, smem_dyn, seg_units, tid);
                } else {
                    int t = find_rs_tensor(seg_u_off);
                    size_t cur = seg_u_off;
                    size_t dst_off = 0;
                    size_t rem = seg_units;
                    while (rem > 0) {
                        while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                            ++t;
                        }
                        const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                        const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                        const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t]) +
                                                static_cast<size_t>(rank) * s_rank_stride_bytes[t] +
                                                (cur - t_lb) * kInUnitBytes;
                        rs_dir_copy_raw_to_smem<kInUnitBytes, kRdmaDirThrEff>(
                            src_in, smem_dyn + dst_off, sub_u, tid);
                        cur += sub_u;
                        dst_off += sub_u * kInUnitBytes;
                        rem -= sub_u;
                    }
                }
                return true;
            }
        };

        auto reduce_seg_out = [&](size_t seg_u_off, size_t seg_units, size_t rslot, bool local_in_smem) {
            const uint8_t* recv_ring_base = gin_win_u8 + sm_recv_base_off + rslot * ring_stride_bytes;
            uint8_t* dst_out_seg = out_base + seg_u_off * kOutUnitBytes;
            if (local_in_smem) {
                rs_rdma_dir_nway_reduce_slice<
                    kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, kDirPeers, kRdmaDirThrEff, true>(
                    smem_dyn, recv_ring_base, peer_stride_bytes, 0ULL, dst_out_seg,
                    seg_units, extra_mul, post_scale, tid);
            } else if constexpr (kSingleTensor) {
                const uint8_t* src_in =
                    in_base + static_cast<size_t>(rank) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                rs_rdma_dir_nway_reduce_slice<
                    kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, kDirPeers, kRdmaDirThrEff, false>(
                    src_in, recv_ring_base, peer_stride_bytes, 0ULL, dst_out_seg,
                    seg_units, extra_mul, post_scale, tid);
            } else {
                int t = find_rs_tensor(seg_u_off);
                size_t cur = seg_u_off;
                size_t wire_off = 0;
                size_t out_off = 0;
                size_t rem = seg_units;
                while (rem > 0) {
                    while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                        ++t;
                    }
                    const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                    const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                    const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t]) +
                                            static_cast<size_t>(rank) * s_rank_stride_bytes[t] +
                                            (cur - t_lb) * kInUnitBytes;
                    rs_rdma_dir_nway_reduce_slice<
                        kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, kDirPeers, kRdmaDirThrEff, false>(
                        src_in, recv_ring_base, peer_stride_bytes, wire_off, dst_out_seg + out_off,
                        sub_u, extra_mul, post_scale, tid);
                    cur += sub_u;
                    wire_off += sub_u * kWireUnitBytes;
                    out_off += sub_u * kOutUnitBytes;
                    rem -= sub_u;
                }
            }
        };

        auto post_peer_puts = [&](size_t seg_u_off, size_t seg_units, size_t rslot, uint32_t data_sig) {
            const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
            for (int p = 0; p < kDirPeers; ++p) {
                const int dst_peer = (rank + 1 + ((p + sm_id) % kDirPeers)) % kNumNodes;
                const int sender_slot_at_dst = (rank < dst_peer) ? rank : (rank - 1);
                const size_t my_send_off =
                    sm_send_base_off + rslot * ring_stride_bytes + static_cast<size_t>(p) * peer_stride_bytes;
                const size_t peer_recv_off =
                    sm_recv_base_off + rslot * ring_stride_bytes +
                    static_cast<size_t>(sender_slot_at_dst) * peer_stride_bytes;
                stage_peer_seg(dst_peer, seg_u_off, seg_units, gin_win_u8 + my_send_off);
                __syncthreads();
                if (threadIdx.x == 0) {
                    if constexpr (kRdmaAgg) {
                        const bool ring_now = (p + 1 == kDirPeers);
                        gin_tx.put(world, dst_peer, gin_win, peer_recv_off, gin_win, my_send_off,
                                   seg_wire_bytes, ncclGin_SignalInc{data_sig},
                                   ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                   cuda::thread_scope_device, cuda::thread_scope_system,
                                   kGinOptFlags | (ring_now ? 0u : ncclGinOptFlagsAggregateRequests));
                    } else {
                        gin_tx.put(world, dst_peer, gin_win, peer_recv_off, gin_win, my_send_off,
                                   seg_wire_bytes, ncclGin_SignalInc{data_sig},
                                   ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                   cuda::thread_scope_device, cuda::thread_scope_system,
                                   kGinOptFlags);
                    }
                }
            }
        };

        auto post_peer_acks = [&](uint32_t ack_sig) {
            if (threadIdx.x == 0) {
                for (int p = 0; p < kDirPeers; ++p) {
                    const int peer = (rank + 1 + ((p + sm_id) % kDirPeers)) % kNumNodes;
                    if constexpr (kRdmaAgg) {
                        gin_rx.signal(world, peer, ncclGin_SignalInc{ack_sig},
                                      ncclCoopThread{}, ncclGin_None{},
                                      cuda::thread_scope_system, cuda::thread_scope_device,
                                      kGinOptFlags | ((p + 1 == kDirPeers) ? 0u : ncclGinOptFlagsAggregateRequests));
                    } else {
                        gin_rx.signal(world, peer, ncclGin_SignalInc{ack_sig},
                                      ncclCoopThread{}, ncclGin_None{},
                                      cuda::thread_scope_system, cuda::thread_scope_device,
                                      kGinOptFlags);
                    }
                }
            }
        };

        const uint32_t pipe_sig_base =
            static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) +
            static_cast<uint32_t>((kWG + 1) * 2 * alloc_sms + kNumNodes * alloc_sms + sm_id * 4);
        const bool use_two_slot_pipe =
            kRdmaDirectPipe && (kRdmaDirectSubKb > 0) && (dir_ring == 2ULL) && (num_segs >= 2ULL) &&
            (devComm.ginSignalCount >= static_cast<int>(pipe_sig_base + 4u));

        if (use_two_slot_pipe) {
            const uint32_t pipe_data_sig[2] = {pipe_sig_base + 0u, pipe_sig_base + 1u};
            const uint32_t pipe_ack_sig[2] = {pipe_sig_base + 2u, pipe_sig_base + 3u};
            uint64_t* pipe_step_ptr = dir_step_ptr + static_cast<size_t>(alloc_sms) * 2ULL;
            uint64_t* pipe_layout_ptr = dir_step_ptr + static_cast<size_t>(alloc_sms) * 5ULL;
            const uint64_t init_pipe_step = __ldg(pipe_step_ptr);
            const uint64_t cur_layout =
                (static_cast<uint64_t>(peer_stride_bytes) << 4u) | static_cast<uint64_t>(dir_ring);
            const uint64_t prev_layout = __ldg(pipe_layout_ptr);
            if (prev_layout != 0ULL && prev_layout != cur_layout && init_pipe_step > 0ULL) {
                if (threadIdx.x == 0) {
                    const uint64_t cnt0 = (init_pipe_step + 1ULL) >> 1;
                    const uint64_t cnt1 = init_pipe_step >> 1;
                    if (cnt0 > 0ULL) {
                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                            gin_rx, pipe_ack_sig[0], cnt0 * static_cast<uint64_t>(kDirPeers),
                            rank, rank, cuda_device_id, "rdir_plchg0", 0,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                    if (cnt1 > 0ULL) {
                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                            gin_rx, pipe_ack_sig[1], cnt1 * static_cast<uint64_t>(kDirPeers),
                            rank, rank, cuda_device_id, "rdir_plchg1", 0,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                }
                __syncthreads();
            }

            auto fire_seg = [&](size_t seg) {
                const uint64_t gstep = init_pipe_step + static_cast<uint64_t>(seg);
                const size_t sl = static_cast<size_t>(gstep & 1ULL);
                const uint64_t sep = (gstep >> 1) + 1ULL;
                const size_t seg_u_off = sm_u_start + seg * dir_seg_units;
                const size_t seg_units =
                    (sm_u_end - seg_u_off) < dir_seg_units ? (sm_u_end - seg_u_off) : dir_seg_units;
                if (sep > 1ULL) {
                    if (threadIdx.x == 0) {
                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                            gin_rx, pipe_ack_sig[sl], (sep - 1ULL) * static_cast<uint64_t>(kDirPeers),
                            rank, rank, cuda_device_id, "rdir_pack", 0,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                    __syncthreads();
                }
                post_peer_puts(seg_u_off, seg_units, sl, pipe_data_sig[sl]);
            };

            auto finish_seg = [&](size_t seg, bool local_in_smem) {
                const uint64_t gstep = init_pipe_step + static_cast<uint64_t>(seg);
                const size_t sl = static_cast<size_t>(gstep & 1ULL);
                const uint64_t sep = (gstep >> 1) + 1ULL;
                const size_t seg_u_off = sm_u_start + seg * dir_seg_units;
                const size_t seg_units =
                    (sm_u_end - seg_u_off) < dir_seg_units ? (sm_u_end - seg_u_off) : dir_seg_units;
                if (threadIdx.x == 0) {
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_tx, pipe_data_sig[sl], sep * static_cast<uint64_t>(kDirPeers),
                        rank, rank, cuda_device_id, "rdir_pdata", 0,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
                __syncthreads();
                reduce_seg_out(seg_u_off, seg_units, sl, local_in_smem);
                __syncthreads();
                post_peer_acks(pipe_ack_sig[sl]);
            };

            fire_seg(0);
            fire_seg(1);
            for (size_t seg = 0; seg < num_segs; ++seg) {
                if (seg >= 1 && (seg + 1) < num_segs) {
                    fire_seg(seg + 1);
                }
                const size_t seg_u_off = sm_u_start + seg * dir_seg_units;
                const size_t seg_units =
                    (sm_u_end - seg_u_off) < dir_seg_units ? (sm_u_end - seg_u_off) : dir_seg_units;
                const bool local_in_smem = preload_local_to_smem(seg_u_off, seg_units);
                finish_seg(seg, local_in_smem);
            }

            if (threadIdx.x == 0 && num_segs > 0) {
                const uint64_t end_step = init_pipe_step + static_cast<uint64_t>(num_segs);
                if constexpr (!kRdmaNoExitAck) {
                    const uint64_t cnt0 = (end_step + 1ULL) >> 1;
                    const uint64_t cnt1 = end_step >> 1;
                    if (cnt0 > 0ULL) {
                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                            gin_rx, pipe_ack_sig[0], cnt0 * static_cast<uint64_t>(kDirPeers),
                            rank, rank, cuda_device_id, "rdir_pfin0", 0,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                    if (cnt1 > 0ULL) {
                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                            gin_rx, pipe_ack_sig[1], cnt1 * static_cast<uint64_t>(kDirPeers),
                            rank, rank, cuda_device_id, "rdir_pfin1", 0,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                }
                st_na_global(pipe_step_ptr, end_step);
                st_na_global(pipe_layout_ptr, cur_layout);
            }
            return;
        }

        uint64_t* dir_layout_ptr = dir_step_ptr + static_cast<size_t>(alloc_sms) * 3ULL;
        const uint64_t init_dir_step = __ldg(dir_step_ptr);
        const uint64_t cur_layout =
            (static_cast<uint64_t>(peer_stride_bytes) << 4u) | static_cast<uint64_t>(dir_ring);
        const uint64_t prev_layout = __ldg(dir_layout_ptr);
        if (prev_layout != 0ULL && prev_layout != cur_layout && init_dir_step > 0ULL) {
            if (threadIdx.x == 0) {
                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                    gin_rx, dir_ack_sig_idx, init_dir_step * static_cast<uint64_t>(kDirPeers),
                    rank, rank, cuda_device_id, "rdir_lchg", 0,
                    devComm, local_rank, node_id, arrival_sig_base, round_n);
            }
            __syncthreads();
        }
        for (size_t seg = 0; seg < num_segs; ++seg) {
            const uint64_t gstep = init_dir_step + static_cast<uint64_t>(seg);
            const size_t rslot = static_cast<size_t>(gstep % dir_ring);
            const uint64_t ep = gstep + 1ULL;
            const size_t seg_u_off = sm_u_start + seg * dir_seg_units;
            const size_t seg_units =
                (sm_u_end - seg_u_off) < dir_seg_units ? (sm_u_end - seg_u_off) : dir_seg_units;

            if (gstep >= dir_ring) {
                if (threadIdx.x == 0) {
                    const uint64_t need_ack =
                        (gstep + 1ULL - static_cast<uint64_t>(dir_ring)) * static_cast<uint64_t>(kDirPeers);
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_rx, dir_ack_sig_idx, need_ack, rank, rank, cuda_device_id, "rdir_ack", 0,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
                __syncthreads();
            }

            post_peer_puts(seg_u_off, seg_units, rslot, dir_data_sig_idx);

            const bool local_in_smem = preload_local_to_smem(seg_u_off, seg_units);

            if (threadIdx.x == 0) {
                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                    gin_tx, dir_data_sig_idx, ep * static_cast<uint64_t>(kDirPeers),
                    rank, rank, cuda_device_id, "rdir_data", 0,
                    devComm, local_rank, node_id, arrival_sig_base, round_n);
            }
            __syncthreads();

            reduce_seg_out(seg_u_off, seg_units, rslot, local_in_smem);

            __syncthreads();
            post_peer_acks(dir_ack_sig_idx);
        }

        if (threadIdx.x == 0 && num_segs > 0) {
            if constexpr (!kRdmaNoExitAck) {
                const uint64_t final_ack =
                    (init_dir_step + static_cast<uint64_t>(num_segs)) * static_cast<uint64_t>(kDirPeers);
                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                    gin_rx, dir_ack_sig_idx, final_ack, rank, rank, cuda_device_id, "rdir_fin", 0,
                    devComm, local_rank, node_id, arrival_sig_base, round_n);
            }
            st_na_global(dir_step_ptr, init_dir_step + static_cast<uint64_t>(num_segs));
            st_na_global(dir_layout_ptr, cur_layout);
        }
        return;
    }

    // =========================================================================
    // Mode 3-RT: 256T Direct-Thread v8.u32 Pure RDMA Ring (+ optional lead64)
    //   - ZERO SMEM bounce, split TX/RX GIN, supports 128K/256K/512K & lead64
    // =========================================================================
    if constexpr (kRdmaRingThrActive) {
        static_assert(!kRdmaRingThrActive || (kNumNodes > 1 && kNumLocalRanks == 1),
                      "RS Direct-Thread RDMA Ring requires pure RDMA");
        constexpr int kRtNumWg = kRdmaRingDt2WgActive ? 2 : 1;
        constexpr int kRtThreads = kRdmaRingDtEff;
        constexpr int kRtWgTotalThreads = kRtThreads + (kRdmaRingPwActive ? 32 : 0);
        constexpr size_t kOutUnitBytes = kUnitElems * kOutElemBytes;
        constexpr size_t kWgStride = kUseWG ? static_cast<size_t>(kWG) : 1ULL;
        constexpr size_t kSmHalfBytes = kWgStride * static_cast<size_t>(kSafeRdmaRing) * kSlotBytes;
        constexpr size_t kWgHalfBytes = kSmHalfBytes / static_cast<size_t>(kRtNumWg);

        const int wg = (kRtNumWg == 1)
                           ? 0
                           : static_cast<int>(threadIdx.x / static_cast<unsigned int>(kRtWgTotalThreads));
        const size_t tid = (kRtNumWg == 1)
                               ? static_cast<size_t>(threadIdx.x)
                               : static_cast<size_t>(threadIdx.x % static_cast<unsigned int>(kRtWgTotalThreads));
        const int comp_bar = wg + 1;
        const int wg_bar = (kRtNumWg == 1) ? 0 : (wg + 3);

        size_t wg_u_start = sm_u_start;
        size_t wg_u_end = sm_u_end;
        if constexpr (kRtNumWg == 2) {
            const size_t sm_pairs = sm_units >> 1;
            const size_t half_pairs = (sm_pairs + 1ULL) >> 1;
            const size_t split_u = half_pairs << 1;
            const size_t clamped_split = (split_u < sm_units) ? split_u : sm_units;
            if (wg == 0) {
                wg_u_end = sm_u_start + clamped_split;
            } else {
                wg_u_start = sm_u_start + clamped_split;
            }
        }
        const size_t wg_units = wg_u_end - wg_u_start;

        ncclGin gin_tx = (kRtNumWg == 1)
                             ? rs_make_gin_split<kGinOpt, kGinSplitCtx>(devComm, sm_id, false)
                             : rs_make_gin_split<kGinOpt, kGinSplitCtx>(devComm, sm_id, wg != 0);
        ncclGin gin_rx = (kRtNumWg == 1)
                             ? rs_make_gin_split<kGinOpt, kGinSplitCtx>(devComm, sm_id, true)
                             : gin_tx;
        ncclTeam world = ncclTeamWorld(devComm);

        const uint64_t gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));
        const bool ccw = (kRtNumWg == 2)
                             ? ((kNumRanks >= 2) && (((sm_id + wg) & 1) != 0))
                             : ((num_sms >= 2) && (kNumRanks >= 2) && ((sm_id & 1) != 0));
        const int rdma_next = ccw
                                  ? (rank == 0 ? (kNumRanks - 1) : (rank - 1))
                                  : (rank == kNumRanks - 1 ? 0 : (rank + 1));
        const int rdma_prev = ccw
                                  ? (rank == kNumRanks - 1 ? 0 : (rank + 1))
                                  : (rank == 0 ? (kNumRanks - 1) : (rank - 1));
        const uint32_t data_sig_idx = rs_inter_data_sig_idx<kWG>(sm_id, wg);
        const uint32_t ack_sig_idx = rs_inter_ack_sig_idx<kWG>(sm_id, wg);

        constexpr size_t kTargetSegs = (kRdmaOpt == 0) ? 2ULL : ((kRdmaOpt == 2) ? 8ULL : 4ULL);
        constexpr size_t kRdmaMinBytes = (kRdmaOpt >= 2) ? 32768ULL : 65536ULL;
        constexpr int kEffRdmaSubKb = (kRdmaSubKb > 0) ? kRdmaSubKb : kRingSubKb;
        constexpr size_t kMaxRdmaSlotBytes = (kWgStride / static_cast<size_t>(kRtNumWg)) * kSlotBytes;
        constexpr size_t kAutoMaxRdmaBytes =
            (kRdmaOpt >= 1) ? ((524288ULL < kMaxRdmaSlotBytes) ? 524288ULL : kMaxRdmaSlotBytes) : kSlotBytes;
        constexpr size_t kAvailSlotUnits =
            ((kEffRdmaSubKb > 0) ? kMaxRdmaSlotBytes : kAutoMaxRdmaBytes) / kWireUnitBytes;
        const size_t total_in_bytes = total_units * kInUnitBytes * static_cast<size_t>(kNumRanks);
        const size_t rdma_cap_bytes =
            (kEffRdmaSubKb == 0 && kRdmaOpt >= 1)
                ? ((total_in_bytes <= 96ULL * 1024ULL * 1024ULL) ? 131072ULL : 524288ULL)
                : 0ULL;
        const size_t eff_slot_units = rs_tma_select_eff_slot_units(
            wg_units, kAvailSlotUnits, kChunkUnits, kWireUnitBytes, kTargetSegs,
            kRdmaMinBytes, rdma_cap_bytes, kEffRdmaSubKb);
        const size_t eff_rdma_slot_bytes = eff_slot_units * kWireUnitBytes;
        const bool use_wide_rdma_slot = (eff_slot_units > kSlotUnits);

        constexpr size_t kLead64Units = 65536ULL / kWireUnitBytes;
        constexpr size_t kTail64Units = 65536ULL / kWireUnitBytes;
        const size_t lead_units =
            (kRdmaRingLead64 && eff_slot_units > kLead64Units && wg_units > kLead64Units) ? kLead64Units : 0ULL;
        const size_t rem_after_lead = wg_units - lead_units;
        const size_t natural_last = (eff_slot_units > 0ULL) ? (rem_after_lead % eff_slot_units) : 0ULL;
        const bool natural_last_small = (natural_last > 0ULL && natural_last <= kTail64Units);
        const size_t tail_units =
            (kRdmaRingTail64 && eff_slot_units > kTail64Units &&
             rem_after_lead > kTail64Units && !natural_last_small)
                ? kTail64Units
                : 0ULL;
        const size_t mid_units = rem_after_lead - tail_units;
        const size_t lead_segs = (lead_units > 0ULL) ? 1ULL : 0ULL;
        const size_t tail_segs = (tail_units > 0ULL) ? 1ULL : 0ULL;
        const size_t mid_segs = ceil_div<size_t>(mid_units, eff_slot_units);
        const size_t my_segs = (wg_units == 0ULL) ? 0ULL : (lead_segs + mid_segs + tail_segs);

        auto get_seg_range = [&](size_t s_idx, size_t& seg_u_off, size_t& seg_units) {
            if (lead_units > 0ULL && s_idx == 0ULL) {
                seg_u_off = wg_u_start;
                seg_units = lead_units;
            } else if (tail_units > 0ULL && s_idx == my_segs - 1ULL) {
                seg_u_off = wg_u_end - tail_units;
                seg_units = tail_units;
            } else {
                const size_t m_idx = s_idx - lead_segs;
                const size_t m_off = m_idx * eff_slot_units;
                const size_t m_rem = mid_units - m_off;
                seg_u_off = wg_u_start + lead_units + m_off;
                seg_units = (m_rem < eff_slot_units) ? m_rem : eff_slot_units;
            }
        };

        auto mode3_send_off = [&](int slot) -> size_t {
            if constexpr (kRtNumWg == 2) {
                return static_cast<size_t>(sm_id) * kSmHalfBytes +
                       static_cast<size_t>(wg) * kWgHalfBytes +
                       static_cast<size_t>(slot) * eff_rdma_slot_bytes;
            } else {
                if (use_wide_rdma_slot) {
                    return static_cast<size_t>(sm_id) * kSmHalfBytes +
                           static_cast<size_t>(slot) * eff_rdma_slot_bytes;
                }
                return rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                    alloc_sms, sm_id, 0, slot);
            }
        };
        auto mode3_recv_off = [&](int slot) -> size_t {
            if constexpr (kRtNumWg == 2) {
                return static_cast<size_t>(alloc_sms + sm_id) * kSmHalfBytes +
                       static_cast<size_t>(wg) * kWgHalfBytes +
                       static_cast<size_t>(slot) * eff_rdma_slot_bytes;
            } else {
                if (use_wide_rdma_slot) {
                    return static_cast<size_t>(alloc_sms + sm_id) * kSmHalfBytes +
                           static_cast<size_t>(slot) * eff_rdma_slot_bytes;
                }
                return rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                    alloc_sms, sm_id, 0, slot);
            }
        };

        auto* gin_win_u8 = reinterpret_cast<uint8_t*>(gin_win_ptr);

        uint64_t* layout_ptr = rs_ring_layout_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg);
        const uint64_t cur_layout =
            (static_cast<uint64_t>(eff_rdma_slot_bytes) << 3u) |
            (static_cast<uint64_t>(kRtNumWg) << 1u) | 1ULL;
        const uint64_t prev_layout = __ldg(layout_ptr);
        if (prev_layout != 0ULL && prev_layout != cur_layout && gstart > 0ULL) {
            if (tid == 0ULL) {
                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                    gin_rx, ack_sig_idx, gstart * static_cast<uint64_t>(kNumNodes - 1),
                    rank, rdma_next, cuda_device_id, "_w_lchg", wg,
                    devComm, local_rank, node_id, arrival_sig_base, round_n);
            }
            asm volatile("bar.sync %0, %1;" :: "r"(wg_bar), "n"(kRtWgTotalThreads) : "memory");
        }

        if constexpr (kRdmaRingPwActive) {
            if constexpr (kRdmaRingGinPw) {
                if (tid == 0ULL) {
                    s_ring_gin_q[wg].head = 0u;
                    s_ring_gin_q[wg].tail = 0u;
                }
                asm volatile("bar.sync %0, %1;" :: "r"(wg_bar), "n"(kRtWgTotalThreads) : "memory");
            }
            if (tid < static_cast<size_t>(kRtThreads)) {
                uint64_t cached_data_sig = 0ULL;
                uint64_t cached_ack_sig = 0ULL;
                uint32_t q_head = 0u;
                rs_for_each_sn<kNumNodes, kRdmaRing, (kRdmaOpt >= 1)>(
                    gstart, my_segs,
                    [&](size_t s_idx, int _w, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                        size_t seg_u_off = 0ULL;
                        size_t seg_units = 0ULL;
                        get_seg_range(s_idx, seg_u_off, seg_units);
                        const size_t seg_wire_bytes = seg_units * kWireUnitBytes;

                        const bool has_peer_in = (_w != 0);
                        const bool is_final_out = (_w == kNumRanks - 1);
                        const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                        const int read_slot = static_cast<int>(rdma_recv_sig % kSafeRdmaRing);
                        const uint64_t ack_before = rdma_push_seq;
                        const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                        const int write_slot = static_cast<int>(rdma_put_sig % kSafeRdmaRing);
                        const int wrank = ccw
                                              ? ((rank + 1 + _w) % kNumRanks)
                                              : ((rank - 1 - _w + 2 * kNumRanks) % kNumRanks);

                        if (tid == 0ULL) {
                            if (has_peer_in && cached_data_sig < rdma_recv_sig) {
                                uint64_t v = gin_tx.readSignal(data_sig_idx);
                                if (v < rdma_recv_sig) {
                                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                        gin_tx, data_sig_idx, rdma_recv_sig, rank, rdma_prev, cuda_device_id, "_w", _w,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                    v = gin_tx.readSignal(data_sig_idx);
                                }
                                cached_data_sig = v;
                            }
                        } else if (tid == 32ULL) {
                            if (!is_final_out && ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                                const uint64_t need_ack = ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL;
                                if (cached_ack_sig < need_ack) {
                                    uint64_t v = gin_rx.readSignal(ack_sig_idx);
                                    if (v < need_ack) {
                                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                            gin_rx, ack_sig_idx, need_ack, rank, rdma_next, cuda_device_id, "_w_ack", _w,
                                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                                        v = gin_rx.readSignal(ack_sig_idx);
                                    }
                                    cached_ack_sig = v;
                                }
                            }
                        }
                        asm volatile("bar.sync %0, %1;" :: "r"(comp_bar), "n"(kRtThreads) : "memory");

                        const uint8_t* src_peer = has_peer_in ? (gin_win_u8 + mode3_recv_off(read_slot)) : nullptr;
                        uint8_t* dst_seg = is_final_out ? (out_base + seg_u_off * kOutUnitBytes)
                                                        : (gin_win_u8 + mode3_send_off(write_slot));

                        if constexpr (kSingleTensor) {
                            const uint8_t* src_in =
                                in_base + static_cast<size_t>(wrank) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                            if (!has_peer_in) {
                                rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, true, kRtThreads, 4>(
                                    src_in, dst_seg, seg_units, extra_mul, tid);
                            } else if (!is_final_out) {
                                rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, false, true, kRtThreads>(
                                    src_in, src_peer, dst_seg, seg_units, extra_mul, post_scale, tid);
                            } else {
                                rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, true, false, kRtThreads>(
                                    src_in, src_peer, dst_seg, seg_units, extra_mul, post_scale, tid);
                            }
                        } else {
                            int t = find_rs_tensor(seg_u_off);
                            size_t cur = seg_u_off;
                            size_t wire_off = 0;
                            size_t out_off = 0;
                            size_t rem = seg_units;
                            while (rem > 0) {
                                while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                                    ++t;
                                }
                                const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                                const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                                const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t]) +
                                                        static_cast<size_t>(wrank) * s_rank_stride_bytes[t] +
                                                        (cur - t_lb) * kInUnitBytes;
                                if (!has_peer_in) {
                                    rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, true, kRtThreads, 4>(
                                        src_in, dst_seg + wire_off, sub_u, extra_mul, tid);
                                } else if (!is_final_out) {
                                    rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, false, true, kRtThreads>(
                                        src_in, src_peer + wire_off, dst_seg + wire_off, sub_u, extra_mul, post_scale, tid);
                                } else {
                                    rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, true, false, kRtThreads>(
                                        src_in, src_peer + wire_off, dst_seg + out_off, sub_u, extra_mul, post_scale, tid);
                                }
                                cur += sub_u;
                                wire_off += sub_u * kWireUnitBytes;
                                out_off += sub_u * kOutUnitBytes;
                                rem -= sub_u;
                            }
                        }

                        if constexpr (kRdmaRingGinPw) {
                            asm volatile("bar.sync %0, %1;" :: "r"(comp_bar), "n"(kRtThreads) : "memory");
                            if (tid == 0ULL && (!is_final_out || has_peer_in)) {
                                const uint32_t flags =
                                    ((!is_final_out) ? kRsGinFlagPut : 0u) |
                                    (has_peer_in ? kRsGinFlagAck : 0u);
                                const uint64_t dst_off = (!is_final_out) ? static_cast<uint64_t>(mode3_recv_off(write_slot)) : 0ULL;
                                const uint64_t src_off = (!is_final_out) ? static_cast<uint64_t>(mode3_send_off(write_slot)) : 0ULL;
                                rs_gin_ring_push(&s_ring_gin_q[wg], q_head, dst_off, src_off,
                                                 static_cast<uint32_t>(seg_wire_bytes), flags);
                            }
                        } else {
                            asm volatile("bar.sync %0, %1;" :: "r"(wg_bar), "n"(kRtWgTotalThreads) : "memory");
                        }
                    });
                if constexpr (kRdmaRingGinPw) {
                    if (tid == 0ULL) {
                        rs_gin_ring_push(&s_ring_gin_q[wg], q_head, 0ULL, 0ULL, 0u, kRsGinFlagQuit);
                    }
                }
            } else {
                if constexpr (kRdmaRingGinPw) {
                    if (tid == static_cast<size_t>(kRtThreads)) {
                        uint32_t q_tail = 0u;
                        for (;;) {
                            const RsGinRingTask t = rs_gin_ring_pop(&s_ring_gin_q[wg], q_tail);
                            if (t.flags & kRsGinFlagQuit) {
                                break;
                            }
                            if constexpr (kRtNumWg > 1 && !kGinSplitCtx) {
                                rs_gin_lock(&s_gin_lock);
                            }
                            if (t.flags & kRsGinFlagPut) {
                                gin_tx.put(world, rdma_next, gin_win, static_cast<size_t>(t.dst_off),
                                           gin_win, static_cast<size_t>(t.src_off),
                                           static_cast<size_t>(t.nbytes), ncclGin_SignalInc{data_sig_idx},
                                           ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                           cuda::thread_scope_device, cuda::thread_scope_system,
                                           kGinOptFlags);
                            }
                            if (t.flags & kRsGinFlagAck) {
                                gin_rx.signal(world, rdma_prev, ncclGin_SignalInc{ack_sig_idx},
                                              ncclCoopThread{}, ncclGin_None{},
                                              cuda::thread_scope_system, cuda::thread_scope_device,
                                              kGinOptFlags);
                            }
                            if constexpr (kRtNumWg > 1 && !kGinSplitCtx) {
                                rs_gin_unlock(&s_gin_lock);
                            }
                        }
                    }
                } else {
                    rs_for_each_sn<kNumNodes, kRdmaRing, (kRdmaOpt >= 1)>(
                        gstart, my_segs,
                        [&](size_t s_idx, int _w, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                            (void)rdma_recv_seq;
                            size_t seg_u_off = 0ULL;
                            size_t seg_units = 0ULL;
                            get_seg_range(s_idx, seg_u_off, seg_units);
                            const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                            const bool has_peer_in = (_w != 0);
                            const bool is_final_out = (_w == kNumRanks - 1);
                            const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                            const int write_slot = static_cast<int>(rdma_put_sig % kSafeRdmaRing);

                            asm volatile("bar.sync %0, %1;" :: "r"(wg_bar), "n"(kRtWgTotalThreads) : "memory");
                            if (tid == static_cast<size_t>(kRtThreads) && (!is_final_out || has_peer_in)) {
                                if constexpr (kRtNumWg > 1 && !kGinSplitCtx) {
                                    rs_gin_lock(&s_gin_lock);
                                }
                                if (!is_final_out) {
                                    const size_t dst_off = mode3_recv_off(write_slot);
                                    const size_t src_off = mode3_send_off(write_slot);
                                    gin_tx.put(world, rdma_next, gin_win, dst_off, gin_win, src_off,
                                               seg_wire_bytes, ncclGin_SignalInc{data_sig_idx},
                                               ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                               cuda::thread_scope_device, cuda::thread_scope_system,
                                               kGinOptFlags);
                                }
                                if (has_peer_in) {
                                    gin_rx.signal(world, rdma_prev, ncclGin_SignalInc{ack_sig_idx},
                                                  ncclCoopThread{}, ncclGin_None{},
                                                  cuda::thread_scope_system, cuda::thread_scope_device,
                                                  kGinOptFlags);
                                }
                                if constexpr (kRtNumWg > 1 && !kGinSplitCtx) {
                                    rs_gin_unlock(&s_gin_lock);
                                }
                            }
                        });
                }
            }

            asm volatile("bar.sync %0, %1;" :: "r"(wg_bar), "n"(kRtWgTotalThreads) : "memory");
            if (tid == 0ULL && my_segs > 0) {
                if constexpr (!kRdmaNoExitAck) {
                    const uint64_t final_rdma_ack =
                        (gstart + static_cast<uint64_t>(my_segs)) * static_cast<uint64_t>(kNumNodes - 1);
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_rx, ack_sig_idx, final_rdma_ack, rank, rdma_next, cuda_device_id, "_w_fin", wg,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
                st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                             gstart + static_cast<uint64_t>(my_segs));
                st_na_global(layout_ptr, cur_layout);
            }
            return;
        }

        rs_for_each_sn<kNumNodes, kRdmaRing, (kRdmaOpt >= 1)>(
            gstart, my_segs,
            [&](size_t s_idx, int _w, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                size_t seg_u_off = 0ULL;
                size_t seg_units = 0ULL;
                get_seg_range(s_idx, seg_u_off, seg_units);
                const size_t seg_wire_bytes = seg_units * kWireUnitBytes;

                const bool has_peer_in = (_w != 0);
                const bool is_final_out = (_w == kNumRanks - 1);
                const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                const int read_slot = static_cast<int>(rdma_recv_sig % kSafeRdmaRing);
                const uint64_t ack_before = rdma_push_seq;
                const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                const int write_slot = static_cast<int>(rdma_put_sig % kSafeRdmaRing);
                const int wrank = ccw
                                      ? ((rank + 1 + _w) % kNumRanks)
                                      : ((rank - 1 - _w + 2 * kNumRanks) % kNumRanks);

                if (tid == 0ULL) {
                    if (has_peer_in) {
                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                            gin_tx, data_sig_idx, rdma_recv_sig, rank, rdma_prev, cuda_device_id, "_w", _w,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                } else if (tid == 32ULL) {
                    if (!is_final_out && ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                            gin_rx, ack_sig_idx, ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                            rank, rdma_next, cuda_device_id, "_w_ack", _w,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                }
                asm volatile("bar.sync %0, %1;" :: "r"(comp_bar), "n"(kRtThreads) : "memory");

                const uint8_t* src_peer = has_peer_in ? (gin_win_u8 + mode3_recv_off(read_slot)) : nullptr;
                uint8_t* dst_seg = is_final_out ? (out_base + seg_u_off * kOutUnitBytes)
                                                : (gin_win_u8 + mode3_send_off(write_slot));

                if constexpr (kSingleTensor) {
                    const uint8_t* src_in =
                        in_base + static_cast<size_t>(wrank) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                    if (!has_peer_in) {
                        rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, true, kRtThreads, 4>(
                            src_in, dst_seg, seg_units, extra_mul, tid);
                    } else if (!is_final_out) {
                        rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, false, true, kRtThreads>(
                            src_in, src_peer, dst_seg, seg_units, extra_mul, post_scale, tid);
                    } else {
                        rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, true, false, kRtThreads>(
                            src_in, src_peer, dst_seg, seg_units, extra_mul, post_scale, tid);
                    }
                } else {
                    int t = find_rs_tensor(seg_u_off);
                    size_t cur = seg_u_off;
                    size_t wire_off = 0;
                    size_t out_off = 0;
                    size_t rem = seg_units;
                    while (rem > 0) {
                        while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                            ++t;
                        }
                        const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                        const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                        const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t]) +
                                                static_cast<size_t>(wrank) * s_rank_stride_bytes[t] +
                                                (cur - t_lb) * kInUnitBytes;
                        if (!has_peer_in) {
                            rs_dir_copy_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, true, kRtThreads, 4>(
                                src_in, dst_seg + wire_off, sub_u, extra_mul, tid);
                        } else if (!is_final_out) {
                            rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, false, true, kRtThreads>(
                                src_in, src_peer + wire_off, dst_seg + wire_off, sub_u, extra_mul, post_scale, tid);
                        } else {
                            rs_dir_reduce2_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedFinalScale, true, false, kRtThreads>(
                                src_in, src_peer + wire_off, dst_seg + out_off, sub_u, extra_mul, post_scale, tid);
                        }
                        cur += sub_u;
                        wire_off += sub_u * kWireUnitBytes;
                        out_off += sub_u * kOutUnitBytes;
                        rem -= sub_u;
                    }
                }

                asm volatile("bar.sync %0, %1;" :: "r"(comp_bar), "n"(kRtThreads) : "memory");

                if (tid == 0ULL && (!is_final_out || has_peer_in)) {
                    if constexpr (kRtNumWg > 1 && !kGinSplitCtx) {
                        rs_gin_lock(&s_gin_lock);
                    }
                    if (!is_final_out) {
                        const size_t dst_off = mode3_recv_off(write_slot);
                        const size_t src_off = mode3_send_off(write_slot);
                        gin_tx.put(world, rdma_next, gin_win, dst_off, gin_win, src_off,
                                   seg_wire_bytes, ncclGin_SignalInc{data_sig_idx},
                                   ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                   cuda::thread_scope_device, cuda::thread_scope_system,
                                   kGinOptFlags);
                    }
                    if (has_peer_in) {
                        gin_rx.signal(world, rdma_prev, ncclGin_SignalInc{ack_sig_idx},
                                      ncclCoopThread{}, ncclGin_None{},
                                      cuda::thread_scope_system, cuda::thread_scope_device,
                                      kGinOptFlags);
                    }
                    if constexpr (kRtNumWg > 1 && !kGinSplitCtx) {
                        rs_gin_unlock(&s_gin_lock);
                    }
                }
            });

        if (tid == 0ULL && my_segs > 0) {
            if constexpr (!kRdmaNoExitAck) {
                const uint64_t final_rdma_ack =
                    (gstart + static_cast<uint64_t>(my_segs)) * static_cast<uint64_t>(kNumNodes - 1);
                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                    gin_rx, ack_sig_idx, final_rdma_ack, rank, rdma_next, cuda_device_id, "_w_fin", wg,
                    devComm, local_rank, node_id, arrival_sig_base, round_n);
            }
            st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                         gstart + static_cast<uint64_t>(my_segs));
            st_na_global(layout_ptr, cur_layout);
        }
        return;
    }

    // =========================================================================
    // Mode 2-PP: 1-Hop L2-Hot Peer-Pull RS (single-node, 2 <= Nlr <= 4)
    //   Warp 0 (32T): TMA Producer stages Nlr-1 peer shards into OWN L2-hot buf
    //   Warp 1 (32T): TMA Pull loads Nlr-1 peers' L2-hot shards + local in_buf
    //   Warp 2 (32T): TMA Store writes reduced output to out_buf (evict_first)
    //   Warps 3..10 (256T): Vectorized Nlr-way FP32 reduction + early peer ACK
    // =========================================================================
    if constexpr (kPeerPull) {
        static_assert(!kPeerPull || (kNumNodes == 1 && kNumLocalRanks >= 2 && kNumLocalRanks <= 4 && kTmaWG == 1),
                      "RS Peer-Pull requires single-node 2 <= kNumLocalRanks <= 4 and kTmaWG == 1");
        constexpr int kPullPeers = (kNumLocalRanks >= 2 && kNumLocalRanks <= 4) ? (kNumLocalRanks - 1) : 1;
        constexpr int kSafePullStages = (kStages >= 2 && kStages <= 4) ? kStages : 2;
        constexpr int kSafeProdStages = (kPeerPullProdStages >= 2 && kPeerPullProdStages <= 6) ? kPeerPullProdStages : 3;
        constexpr int kSafeProdChunkBytes = (kPeerPullProdChunkBytes >= 4096) ? kPeerPullProdChunkBytes : 8192;
        constexpr size_t kProdChunkUnits = static_cast<size_t>(kSafeProdChunkBytes) / kWireUnitBytes;
        constexpr size_t kPullInStride = (kInIsBF16 && !kWireBF16) ? (kWireChunkStride / 2) : kWireChunkStride;
        constexpr size_t kPullStageBytes = static_cast<size_t>(kPullPeers) * kWireChunkStride + kPullInStride;
        constexpr size_t kPullRing = 2ULL;
        constexpr size_t kWgStride = kUseWG ? static_cast<size_t>(kWG) : 1ULL;
        constexpr size_t kPerSmNvlBytes = kWgStride * static_cast<size_t>(kSafeNvlRing) * kSlotBytes;

        const size_t max_peer_slot_bytes =
            (kPerSmNvlBytes / (kPullRing * static_cast<size_t>(kPullPeers))) & ~(kWireChunkStride - 1ULL);
        const size_t max_peer_slot_units = max_peer_slot_bytes / kWireUnitBytes;
        const size_t sm_wire_bytes = sm_units * kWireUnitBytes;
        size_t req_slot_bytes = 131072ULL;
        if constexpr (kPeerPullSubKb > 0) {
            req_slot_bytes = align_up<size_t>(static_cast<size_t>(kPeerPullSubKb) * 1024ULL, kWireChunkStride);
        } else {
            req_slot_bytes = (sm_wire_bytes <= 262144ULL)
                                 ? 65536ULL
                                 : ((sm_wire_bytes <= 1048576ULL) ? 131072ULL : 262144ULL);
        }
        size_t eff_slot_units = req_slot_bytes / kWireUnitBytes;
        if (eff_slot_units < kChunkUnits) eff_slot_units = kChunkUnits;
        if (eff_slot_units > max_peer_slot_units) eff_slot_units = max_peer_slot_units;
        const size_t eff_slot_bytes = eff_slot_units * kWireUnitBytes;
        const size_t pp_seg_batch = ceil_div<size_t>(sm_units, eff_slot_units);

        auto* mbar_pp = reinterpret_cast<RsPeerPullMeta<kSafePullStages, kSafeProdStages>*>(smem_dyn);
        uint8_t* pull_smem_base = smem_dyn + 256;
        uint8_t* prod_smem_base = pull_smem_base + static_cast<size_t>(kSafePullStages) * kPullStageBytes;

        if (threadIdx.x == 0) {
            #pragma unroll
            for (int st = 0; st < kSafeProdStages; ++st) {
                mbarrier_init(&mbar_pp->prod_full[st], 1);
            }
            #pragma unroll
            for (int st = 0; st < kSafePullStages; ++st) {
                mbarrier_init(&mbar_pp->pull_empty[st], 1);
                mbarrier_init(&mbar_pp->pull_full[st], 1);
                mbarrier_init(&mbar_pp->pull_computed[st], 1);
            }
            fence_barrier_init();
            #pragma unroll
            for (int st = 0; st < kSafePullStages; ++st) {
                mbarrier_arrive(&mbar_pp->pull_empty[st]);
            }
        }
        __syncthreads();

        const uint64_t gstart =
            __ldg(rs_peer_pull_gstart_ptr<kNumLocalRanks>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id));
        auto* gin_win_u8 = reinterpret_cast<uint8_t*>(gin_win_ptr);
        const size_t sm_base_off = static_cast<size_t>(sm_id) * kPerSmNvlBytes;
        auto stage_slot_off = [&](size_t rslot, int compact_idx) -> size_t {
            return sm_base_off + (rslot * static_cast<size_t>(kPullPeers) + static_cast<size_t>(compact_idx)) *
                                     eff_slot_bytes;
        };

        const int pp_warp = static_cast<int>(threadIdx.x) >> 5;
        const int pp_lane = static_cast<int>(threadIdx.x) & 31;

        if (pp_warp == 0) {
            // Warp 0: TMA Producer — stage Nlr-1 peer shards into OWN L2-hot staging slots.
            constexpr uint32_t kProdLead =
                (kSafeProdStages >= 3) ? static_cast<uint32_t>(kSafeProdStages - 2) : 1u;
            uint32_t g_prod_chunk = 0;
            for (size_t s = 0; s < pp_seg_batch; ++s) {
                const uint64_t gslot = gstart + static_cast<uint64_t>(s);
                const size_t rslot = static_cast<size_t>(gslot % kPullRing);
                const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                const size_t seg_units =
                    (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                const uint32_t num_pchunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kProdChunkUnits));

                for (int d = 0; d < kPullPeers; ++d) {
                    const int dst_peer = (local_rank + 1 + ((d + sm_id) % kPullPeers)) % kNumLocalRanks;
                    const int dst_compact = (dst_peer < local_rank) ? dst_peer : (dst_peer - 1);
                    if (gslot >= kPullRing) {
                        if (pp_lane == 0) {
                            const uint64_t* my_ack = rs_peer_pull_ack_sig_ptr<kNumLocalRanks>(
                                local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, dst_peer);
                            rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                my_ack, gslot + 1ULL - kPullRing, rank, dst_peer, cuda_device_id, "pp_ack", d,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        if constexpr (!kPureCopyStep0) {
                            __syncwarp();
                        }
                    }

                    uint8_t* dst_sub = gin_win_u8 + stage_slot_off(rslot, dst_compact);
                    auto issue_prod_load = [&](uint32_t lc) {
                        const size_t c_u_off = static_cast<size_t>(lc) * kProdChunkUnits;
                        const size_t c_units =
                            (seg_units - c_u_off) < kProdChunkUnits ? (seg_units - c_u_off) : kProdChunkUnits;
                        const uint32_t gi = g_prod_chunk + lc;
                        const uint32_t st = gi % static_cast<uint32_t>(kSafeProdStages);
                        uint8_t* smem_stage =
                            prod_smem_base + static_cast<size_t>(st) * static_cast<size_t>(kSafeProdChunkBytes);
                        uint8_t* smem_load_dst =
                            (kInIsBF16 && !kWireBF16) ? (smem_stage + (kSafeProdChunkBytes / 2)) : smem_stage;
                        const int in_bytes = static_cast<int>(c_units * kInUnitBytes);
                        mbarrier_arrive_and_expect_tx(&mbar_pp->prod_full[st], in_bytes);
                        tma_load_in_chunk(smem_load_dst, &mbar_pp->prod_full[st], seg_u_off + c_u_off, c_units,
                                          dst_peer);
                    };

                    uint32_t load_c = 0;
                    if (pp_lane == 0) {
                        const uint32_t init_loads = (num_pchunks < kProdLead) ? num_pchunks : kProdLead;
                        for (uint32_t i = 0; i < init_loads; ++i) {
                            issue_prod_load(load_c++);
                        }
                    }

                    for (uint32_t c = 0; c < num_pchunks; ++c) {
                        const size_t c_u_off = static_cast<size_t>(c) * kProdChunkUnits;
                        const size_t c_units =
                            (seg_units - c_u_off) < kProdChunkUnits ? (seg_units - c_u_off) : kProdChunkUnits;
                        const int wire_bytes = static_cast<int>(c_units * kWireUnitBytes);
                        const uint32_t gi = g_prod_chunk + c;
                        const uint32_t st = gi % static_cast<uint32_t>(kSafeProdStages);
                        const uint32_t ph = (gi / static_cast<uint32_t>(kSafeProdStages)) & 1u;
                        uint8_t* smem_stage =
                            prod_smem_base + static_cast<size_t>(st) * static_cast<size_t>(kSafeProdChunkBytes);

                        if constexpr (kPureCopyStep0) {
                            if (pp_lane == 0) {
                                mbarrier_wait_parity(&mbar_pp->prod_full[st], ph);
                                tma_store_1d<true>(smem_stage, dst_sub + c_u_off * kWireUnitBytes, wire_bytes,
                                                   /*evict_first=*/false);
                                tma_store_wait<1>();
                                if (load_c < num_pchunks) {
                                    issue_prod_load(load_c++);
                                }
                            }
                        } else {
                            if (pp_lane == 0) {
                                mbarrier_wait_parity(&mbar_pp->prod_full[st], ph);
                            }
                            __syncwarp();
                            const int c_elems = static_cast<int>(c_units * kUnitElems);
                            if constexpr (kWireBF16) {
                                const int n_vec8 = c_elems >> 3;
                                auto* v = reinterpret_cast<int4*>(smem_stage);
                                #pragma unroll 4
                                for (int i = pp_lane; i < n_vec8; i += 32) {
                                    v[i] = rs_bf16x8_scale(v[i], extra_mul);
                                }
                            } else if constexpr (kInIsBF16) {
                                const int n_f4 = c_elems >> 2;
                                const auto* in_v =
                                    reinterpret_cast<const int2*>(smem_stage + (kSafeProdChunkBytes / 2));
                                auto* out_v = reinterpret_cast<float4*>(smem_stage);
                                for (int base = 0; base < n_f4; base += 32) {
                                    const int i = base + pp_lane;
                                    float4 f{};
                                    if (i < n_f4) {
                                        f = rs_bf16x4_to_f4(in_v[i]);
                                        if constexpr (kMul) {
                                            f = rs_f4_scale(f, extra_mul);
                                        }
                                    }
                                    __syncwarp();
                                    if (i < n_f4) {
                                        out_v[i] = f;
                                    }
                                }
                            } else {
                                const int n_f4 = c_elems >> 2;
                                auto* v = reinterpret_cast<float4*>(smem_stage);
                                #pragma unroll 4
                                for (int i = pp_lane; i < n_f4; i += 32) {
                                    v[i] = rs_f4_scale(v[i], extra_mul);
                                }
                            }
                            tma_store_fence();
                            __syncwarp();
                            if (pp_lane == 0) {
                                tma_store_1d<true>(smem_stage, dst_sub + c_u_off * kWireUnitBytes, wire_bytes,
                                                   /*evict_first=*/false);
                                tma_store_wait<1>();
                                if (load_c < num_pchunks) {
                                    issue_prod_load(load_c++);
                                }
                            }
                        }
                    }

                    g_prod_chunk += num_pchunks;
                    if (pp_lane == 0) {
                        rs_tma_drain_and_fence<false>();
                        uint64_t* dst_ready = rs_peer_pull_ready_sig_ptr<kNumLocalRanks>(
                            dst_peer, local_rank, gmem_barrier, gin_win_ptr, sm_id, local_rank);
                        st_release_sys_global(dst_ready, gslot + 1ULL);
                    }
                }
            }
            // Wait for all peers to finish pulling our staging slots before kernel exit.
            if (pp_lane == 0) {
                const uint64_t final_ack = gstart + static_cast<uint64_t>(pp_seg_batch);
                for (int d = 0; d < kPullPeers; ++d) {
                    const int peer_r = (local_rank + 1 + d) % kNumLocalRanks;
                    const uint64_t* my_ack = rs_peer_pull_ack_sig_ptr<kNumLocalRanks>(
                        local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, peer_r);
                    rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                        my_ack, final_ack, rank, peer_r, cuda_device_id, "pp_fin", d,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
            }
        } else if (pp_warp == 1) {
            // Warp 1: TMA Pull — wait peers' ready_sig, concurrently TMA-load peer L2 shards + local in_buf.
            if (pp_lane == 0) {
                uint32_t pull_iter = 0;
                for (size_t s = 0; s < pp_seg_batch; ++s) {
                    const uint64_t gslot = gstart + static_cast<uint64_t>(s);
                    const size_t rslot = static_cast<size_t>(gslot % kPullRing);
                    const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                    const size_t seg_units =
                        (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                    const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));

                    const uint8_t* peer_ptrs[kPullPeers];
                    #pragma unroll
                    for (int pi = 0; pi < kPullPeers; ++pi) {
                        const int peer_r = (local_rank + 1 + pi) % kNumLocalRanks;
                        const uint64_t* my_ready = rs_peer_pull_ready_sig_ptr<kNumLocalRanks>(
                            local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, peer_r);
                        rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                            my_ready, gslot + 1ULL, rank, peer_r, cuda_device_id, "pp_rdy", pi,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                        const int idx_at_peer = (local_rank < peer_r) ? local_rank : (local_rank - 1);
                        const uint8_t* local_equiv = gin_win_u8 + stage_slot_off(rslot, idx_at_peer);
                        peer_ptrs[pi] =
                            rs_peer_data_ptr(peer_r, local_rank, gmem_barrier, gin_win_ptr, local_equiv);
                    }

                    for (uint32_t c = 0; c < num_chunks; ++c) {
                        const uint32_t iter = pull_iter++;
                        const uint32_t st = iter % static_cast<uint32_t>(kSafePullStages);
                        const uint32_t eph = (iter / static_cast<uint32_t>(kSafePullStages)) & 1u;
                        const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                        const size_t c_units =
                            (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
                        const int in_bytes = static_cast<int>(c_units * kInUnitBytes);
                        const int wire_bytes = static_cast<int>(c_units * kWireUnitBytes);

                        mbarrier_wait_parity(&mbar_pp->pull_empty[st], eph);
                        uint8_t* stage_base = pull_smem_base + static_cast<size_t>(st) * kPullStageBytes;
                        uint8_t* stage_in = stage_base + static_cast<size_t>(kPullPeers) * kWireChunkStride;
                        mbarrier_arrive_and_expect_tx(&mbar_pp->pull_full[st], in_bytes + kPullPeers * wire_bytes);
                        tma_load_in_chunk(stage_in, &mbar_pp->pull_full[st], seg_u_off + c_u_off, c_units, local_rank);
                        const size_t c_wire_off = c_u_off * kWireUnitBytes;
                        #pragma unroll
                        for (int pi = 0; pi < kPullPeers; ++pi) {
                            tma_load_1d(stage_base + static_cast<size_t>(pi) * kWireChunkStride,
                                        peer_ptrs[pi] + c_wire_off, &mbar_pp->pull_full[st], wire_bytes,
                                        /*evict_first=*/true);
                        }
                    }
                }
            }
        } else if (pp_warp == 2) {
            // Warp 2: TMA Store — continuously pipeline TMA stores to out_buf (evict_first).
            if (pp_lane == 0) {
                constexpr uint32_t kPullStoreWait = (kSafePullStages >= 3) ? 1u : 0u;
                const size_t dst_unit_bytes = kUnitElems * kOutElemBytes;
                uint32_t store_iter_pp = 0;
                uint32_t released_iter_pp = 0;
                for (size_t s = 0; s < pp_seg_batch; ++s) {
                    const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                    const size_t seg_units =
                        (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                    const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
                    uint8_t* dst_out_seg = out_base + seg_u_off * dst_unit_bytes;

                    for (uint32_t c = 0; c < num_chunks; ++c) {
                        const uint32_t iter = store_iter_pp++;
                        const uint32_t st = iter % static_cast<uint32_t>(kSafePullStages);
                        const uint32_t cph = (iter / static_cast<uint32_t>(kSafePullStages)) & 1u;
                        const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                        const size_t c_units =
                            (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
                        const int store_bytes = static_cast<int>(c_units * dst_unit_bytes);

                        mbarrier_wait_parity(&mbar_pp->pull_computed[st], cph);
                        const uint8_t* stage_out = pull_smem_base + static_cast<size_t>(st) * kPullStageBytes;
                        tma_store_1d<true>(stage_out, dst_out_seg + c_u_off * dst_unit_bytes, store_bytes,
                                           /*evict_first=*/true);
                        tma_store_wait<static_cast<int>(kPullStoreWait)>();
                        while (released_iter_pp + kPullStoreWait <= iter) {
                            mbarrier_arrive(&mbar_pp->pull_empty[released_iter_pp % static_cast<uint32_t>(kSafePullStages)]);
                            ++released_iter_pp;
                        }
                    }
                }
                tma_store_wait<0>();
                while (released_iter_pp < store_iter_pp) {
                    mbarrier_arrive(&mbar_pp->pull_empty[released_iter_pp % static_cast<uint32_t>(kSafePullStages)]);
                    ++released_iter_pp;
                }
                rs_tma_drain_and_fence<false>();
            }
        } else {
            // Warps 3..10 (256T): Vectorized (Nlr)-way FP32 reduction + early peer ACK.
            const int pp_comp_tid = static_cast<int>(threadIdx.x) - 3 * 32;
            uint32_t comp_iter_pp = 0;
            for (size_t s = 0; s < pp_seg_batch; ++s) {
                const uint64_t gslot = gstart + static_cast<uint64_t>(s);
                const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                const size_t seg_units =
                    (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));

                for (uint32_t c = 0; c < num_chunks; ++c) {
                    const uint32_t iter = comp_iter_pp++;
                    const uint32_t st = iter % static_cast<uint32_t>(kSafePullStages);
                    const uint32_t fph = (iter / static_cast<uint32_t>(kSafePullStages)) & 1u;
                    const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                    const size_t c_units =
                        (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
                    const int c_elems = static_cast<int>(c_units * kUnitElems);

                    mbarrier_wait_parity(&mbar_pp->pull_full[st], fph);
                    if (c == num_chunks - 1 && pp_comp_tid == 0) {
                        rs_fence_release_sys();
                        #pragma unroll
                        for (int pi = 0; pi < kPullPeers; ++pi) {
                            const int peer_r = (local_rank + 1 + pi) % kNumLocalRanks;
                            uint64_t* peer_ack = rs_peer_pull_ack_sig_ptr<kNumLocalRanks>(
                                peer_r, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, local_rank);
                            rs_st_relaxed_sys_global(peer_ack, gslot + 1ULL);
                        }
                    }

                    uint8_t* stage_base = pull_smem_base + static_cast<size_t>(st) * kPullStageBytes;
                    const uint8_t* stage_in = stage_base + static_cast<size_t>(kPullPeers) * kWireChunkStride;
                    rs_peer_pull_compute_chunk<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedAvg, kPullPeers,
                                               kWireChunkStride>(
                        stage_in, stage_base, c_elems, pp_comp_tid, extra_mul, post_scale);

                    tma_store_fence();
                    asm volatile("bar.sync 1, %0;" :: "n"(kPeerPullCompThreads) : "memory");
                    if (pp_comp_tid == 0) {
                        mbarrier_arrive(&mbar_pp->pull_computed[st]);
                    }
                }
            }
        }

        __syncthreads();
        if (threadIdx.x == 0) {
            st_na_global(rs_peer_pull_gstart_ptr<kNumLocalRanks>(
                             local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id),
                         gstart + static_cast<uint64_t>(pp_seg_batch));
            #pragma unroll
            for (int st = 0; st < kSafeProdStages; ++st) {
                mbarrier_inval(&mbar_pp->prod_full[st]);
            }
            #pragma unroll
            for (int st = 0; st < kSafePullStages; ++st) {
                mbarrier_inval(&mbar_pp->pull_empty[st]);
                mbarrier_inval(&mbar_pp->pull_full[st]);
                mbarrier_inval(&mbar_pp->pull_computed[st]);
            }
        }
        return;
    }

    const int wg = (kTmaWG > 1) ? (static_cast<int>(threadIdx.x) / kTmaWgThreads) : 0;
    const int wg_tid = (kTmaWG > 1) ? (static_cast<int>(threadIdx.x) % kTmaWgThreads) : static_cast<int>(threadIdx.x);
    const int wg_warp = wg_tid >> 5;
    const int lane_id = wg_tid & 31;
    const int comp_tid = wg_tid - kTmaComputeWarpBase * 32;
    const int comp_bar_id = wg + 1;

    uint8_t* wg_smem = smem_dyn + static_cast<size_t>(wg) * kWgSmemStride;
    auto* mbar = reinterpret_cast<RsTmaRingMeta<kStages>*>(wg_smem);
    uint8_t* smem_peer_base = wg_smem + 256;
    uint8_t* smem_in_base = smem_peer_base + static_cast<size_t>(kStages) * kWireChunkStride;

    if constexpr (!kSingleNodeDirect) {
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
    }

    // -------------------------------------------------------------------------
    // Shared 3-stage TMA pipeline step helpers (one per warp specialization)
    // -------------------------------------------------------------------------
    uint32_t load_iter = 0;
    uint32_t comp_iter = 0;
    uint32_t store_iter = 0;
    uint32_t full_phase_mask = 0;
    uint32_t acc_phase = 0;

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

    auto tma_compute_step_3way = [&](size_t seg_units, const uint8_t* src_ch2_seg) {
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
            const uint8_t* g_ch2_chunk = src_ch2_seg + c_u_off * kWireUnitBytes;

            rs_tma_compute_chunk_3way<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedAvg>(
                smem_in_slot, smem_peer_slot, g_ch2_chunk, c_elems,
                comp_tid, comp_bar_id, extra_mul, post_scale);

            tma_store_fence();
            rs_tma_comp_sync(comp_bar_id);
            if (comp_tid == 0) {
                mbarrier_arrive(&mbar->computed[stage]);
            }
        }
        comp_iter += num_chunks;
    };

    auto tma_compute_step_nway = [&](size_t seg_units, const uint8_t* g_recv_base, size_t peer_stride_bytes) {
        constexpr int kDirPeers = (kNumNodes > 1) ? (kNumNodes - 1) : 1;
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

            rs_tma_compute_chunk_nway<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedAvg, kDirPeers>(
                smem_in_slot, smem_peer_slot, g_recv_base, peer_stride_bytes,
                c_u_off * kWireUnitBytes, c_elems, comp_tid, extra_mul, post_scale);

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
        if (num_chunks == 0) return;
        if (lane_id == 0) {
            constexpr uint32_t kStoreWait = (kStages >= 4) ? 2u : 1u;
            constexpr bool kL2HotStage =
                (kTmaOpt >= 1) || (kRingWin > 0) ||
                ((kNumNodes > 1) && (kNumLocalRanks == 1) && (kRdmaOpt >= 1 || kRdmaDirect));
            const bool evict_first = kL2HotStage ? is_final_out : true;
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
                tma_store_1d<true>(smem_peer_slot, dst_seg + c_u_off * dst_unit_bytes, store_bytes, evict_first);
                tma_store_wait<static_cast<int>(kStoreWait)>();
                if (c >= kStoreWait) {
                    const uint32_t done_stage = (iter - kStoreWait) % static_cast<uint32_t>(kStages);
                    mbarrier_arrive(&mbar->empty[done_stage]);
                }
            }
            tma_store_wait<0>();
            const uint32_t tail_drain = (num_chunks < kStoreWait) ? num_chunks : kStoreWait;
            for (uint32_t t = 0; t < tail_drain; ++t) {
                const uint32_t done_stage = (store_iter + num_chunks - tail_drain + t) % static_cast<uint32_t>(kStages);
                mbarrier_arrive(&mbar->empty[done_stage]);
            }
            if (!is_final_out || need_sys_fence) {
                if (need_sys_fence) {
                    rs_tma_drain_and_fence<true>();
                } else {
                    rs_tma_drain_and_fence<false>();
                }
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
            constexpr size_t kWgStride = kUseWG ? static_cast<size_t>(kWG) : 1ULL;
            constexpr size_t kPerSmNvlBytes = kWgStride * static_cast<size_t>(kNvlRing) * kSlotBytes;
            constexpr int kBaseDirectRing =
                (kPerSmNvlBytes >= 2ULL * static_cast<size_t>(kNumLocalRanks) * static_cast<size_t>(kChunkBytes))
                    ? 2
                    : 1;
            constexpr size_t kBaseRawPeerSlotBytes =
                kPerSmNvlBytes / (static_cast<size_t>(kBaseDirectRing) * static_cast<size_t>(kNumLocalRanks));
            constexpr size_t kPeerSlotCapBytes =
                (kTmaOpt == 0 || kNumLocalRanks > 8)
                    ? kBaseRawPeerSlotBytes
                    : ((kTmaOpt == 3 && kNumLocalRanks <= 4) ? 65536ULL : 131072ULL);
            constexpr size_t kCappedRawPeerSlotBytes =
                (kBaseRawPeerSlotBytes > kPeerSlotCapBytes) ? kPeerSlotCapBytes : kBaseRawPeerSlotBytes;
            constexpr size_t kPeerSlotBytes =
                (kCappedRawPeerSlotBytes >= static_cast<size_t>(kChunkBytes))
                    ? ((kCappedRawPeerSlotBytes / static_cast<size_t>(kChunkBytes)) * static_cast<size_t>(kChunkBytes))
                    : ((kCappedRawPeerSlotBytes / kWireUnitBytes) * kWireUnitBytes);
            constexpr size_t kMaxRingFromCap =
                (kPeerSlotBytes > 0)
                    ? (kPerSmNvlBytes / (static_cast<size_t>(kNumLocalRanks) * kPeerSlotBytes))
                    : 1ULL;
            constexpr int kDirectRing =
                (kTmaOpt == 0)
                    ? kBaseDirectRing
                    : static_cast<int>(kMaxRingFromCap > 8ULL ? 8ULL : (kMaxRingFromCap < 1ULL ? 1ULL : kMaxRingFromCap));
            static_assert(!(kNumNodes == 1 && kNumLocalRanks > 1 && kUseHypernodeDirect) ||
                              (kPeerSlotBytes >= kWireUnitBytes &&
                               static_cast<size_t>(kDirectRing) * static_cast<size_t>(kNumLocalRanks) * kPeerSlotBytes <= kPerSmNvlBytes),
                          "Direct-Push per-peer slot must hold >= 1 unit and fit in kPerSmNvlBytes");
            static_assert(!(kNumNodes == 1 && kNumLocalRanks > 1 && kUseHypernodeDirect) ||
                              kChunkBytes <= 16384,
                          "Direct-Push register accumulator assumes kChunkBytes <= 16384");
            constexpr size_t kPeerSlotUnits = (kPeerSlotBytes >= kWireUnitBytes)
                                                  ? (kPeerSlotBytes / kWireUnitBytes)
                                                  : 1ULL;
            constexpr int kPeers = (kNumLocalRanks > 1) ? (kNumLocalRanks - 1) : 1;
            constexpr int kNlrWords = (kNumLocalRanks + 63) / 64;

            constexpr int kAvailChunks = kTmaWG * kStages * 2;
            constexpr int kRecvOutStages = (kAvailChunks >= 6) ? 2 : 1;
            constexpr int kSendStages = (kAvailChunks >= 12) ? 4 : ((kAvailChunks >= 8) ? 3 : 2);
            constexpr int kRecvInStagesRaw = kAvailChunks - kSendStages - kRecvOutStages;
            constexpr int kRecvInStages = (kRecvInStagesRaw > 8) ? 8 : kRecvInStagesRaw;
            static_assert(!(kNumNodes == 1 && kNumLocalRanks > 1 && kUseHypernodeDirect) ||
                              (kSendStages >= 2 && kRecvInStages >= 1 && kRecvOutStages >= 1),
                          "Direct-Push SMEM requires >= 4 chunk buffers");
            using HdMeta = RsTmaHdMeta<kSendStages, kRecvInStages, kRecvOutStages>;
            static_assert(sizeof(HdMeta) <= 256, "RsTmaHdMeta must fit within 256B header");

            auto* mbar_hd = reinterpret_cast<HdMeta*>(smem_dyn);
            uint8_t* send_smem = smem_dyn + 256;
            uint8_t* recv_in_smem = send_smem + static_cast<size_t>(kSendStages) * static_cast<size_t>(kChunkBytes);
            uint8_t* recv_out_smem = recv_in_smem + static_cast<size_t>(kRecvInStages) * static_cast<size_t>(kChunkBytes);

            if (threadIdx.x == 0) {
                #pragma unroll
                for (int st = 0; st < kSendStages; ++st) {
                    mbarrier_init(&mbar_hd->send_empty[st], 1);
                    mbarrier_init(&mbar_hd->send_full[st], 1);
                }
                #pragma unroll
                for (int st = 0; st < kRecvInStages; ++st) {
                    mbarrier_init(&mbar_hd->recv_in_empty[st], 1);
                    mbarrier_init(&mbar_hd->recv_in_full[st], 1);
                }
                #pragma unroll
                for (int st = 0; st < kRecvOutStages; ++st) {
                    mbarrier_init(&mbar_hd->recv_out_empty[st], 1);
                    mbarrier_init(&mbar_hd->recv_out_full[st], 1);
                }
                fence_barrier_init();
                #pragma unroll
                for (int st = 0; st < kSendStages; ++st) {
                    mbarrier_arrive(&mbar_hd->send_empty[st]);
                }
                #pragma unroll
                for (int st = 0; st < kRecvInStages; ++st) {
                    mbarrier_arrive(&mbar_hd->recv_in_empty[st]);
                }
                #pragma unroll
                for (int st = 0; st < kRecvOutStages; ++st) {
                    mbarrier_arrive(&mbar_hd->recv_out_empty[st]);
                }
            }
            __syncthreads();

            size_t eff_peer_slot_units = kPeerSlotUnits;
            if constexpr (kTmaOpt == 1 && kNumLocalRanks <= 4 && kPeerSlotBytes > 65536ULL) {
                if (sm_units * kWireUnitBytes <= 524288ULL) {
                    const size_t sub64 = align_up<size_t>(ceil_div<size_t>(65536ULL, kWireUnitBytes), kChunkUnits);
                    if (sub64 < eff_peer_slot_units) {
                        eff_peer_slot_units = sub64;
                    }
                }
            }
            const size_t hd_seg_batch = ceil_div<size_t>(sm_units, eff_peer_slot_units);
            const uint64_t gstart = __ldg(
                rs_peer_direct_gstart_ptr<kNumLocalRanks>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id));

            auto my_peer_slot = [&](int ring_slot, int peer_idx) -> uint8_t* {
                return reinterpret_cast<uint8_t*>(gin_win_ptr)
                    + static_cast<size_t>(sm_id) * kPerSmNvlBytes
                    + (static_cast<size_t>(ring_slot) * static_cast<size_t>(kNumLocalRanks)
                       + static_cast<size_t>(peer_idx)) * kPeerSlotBytes;
            };

            auto hd_select_signal_batch = [&](size_t seg_cnt, uint32_t num_chunks) -> int {
                if constexpr (kNumLocalRanks <= 4) {
                    if constexpr (kTmaOpt >= 1) {
                        return 1;
                    } else {
                        return (num_chunks <= 8 || seg_cnt > 1) ? kPeers : 1;
                    }
                } else {
                    const int b = (num_chunks <= 4) ? 8 : 4;
                    return (b < kPeers) ? b : kPeers;
                }
            };

            const int cta_warp = static_cast<int>(threadIdx.x) >> 5;
            const int cta_lane = static_cast<int>(threadIdx.x) & 31;

            if (cta_warp == 0) {
                if (cta_lane == 0) {
                    uint32_t s_iter = 0;
                    for (size_t slot_idx = 0; slot_idx < hd_seg_batch; ++slot_idx) {
                        const size_t seg_u_off = sm_u_start + slot_idx * eff_peer_slot_units;
                        const size_t seg_units = (sm_u_end - seg_u_off) < eff_peer_slot_units
                                                     ? (sm_u_end - seg_u_off)
                                                     : eff_peer_slot_units;
                        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
                        for (int p = 0; p < kPeers; ++p) {
                            const int dst_peer = (local_rank + 1 + ((p + sm_id) % kPeers)) % kNumLocalRanks;
                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const uint32_t stage = s_iter % static_cast<uint32_t>(kSendStages);
                                const uint32_t phase = (s_iter / static_cast<uint32_t>(kSendStages)) & 1u;
                                const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                                const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                           ? (seg_units - c_u_off)
                                                           : kChunkUnits;
                                const int in_bytes = static_cast<int>(c_units * kInUnitBytes);
                                mbarrier_wait_parity(&mbar_hd->send_empty[stage], phase);
                                mbarrier_arrive_and_expect_tx(&mbar_hd->send_full[stage], in_bytes);
                                tma_load_in_chunk(
                                    send_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes),
                                    &mbar_hd->send_full[stage], seg_u_off + c_u_off, c_units, dst_peer);
                                ++s_iter;
                            }
                        }
                    }
                }
            } else if (cta_warp == 1) {
                constexpr uint32_t kSendStoreWait = (kSendStages >= 4) ? 2u : 1u;
                uint32_t s_iter = 0;
                for (size_t slot_idx = 0; slot_idx < hd_seg_batch; ++slot_idx) {
                    const uint64_t gslot = gstart + static_cast<uint64_t>(slot_idx);
                    const int ring_slot = static_cast<int>(gslot % static_cast<uint64_t>(kDirectRing));
                    const size_t seg_u_off = sm_u_start + slot_idx * eff_peer_slot_units;
                    const size_t seg_units = (sm_u_end - seg_u_off) < eff_peer_slot_units
                                                 ? (sm_u_end - seg_u_off)
                                                 : eff_peer_slot_units;
                    const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
                    const int batch_sz = hd_select_signal_batch(hd_seg_batch, num_chunks);

                    for (int b_start = 0; b_start < kPeers; b_start += batch_sz) {
                        const int b_end = (b_start + batch_sz < kPeers) ? (b_start + batch_sz) : kPeers;
                        const uint32_t batch_base_iter = s_iter;
                        const uint32_t batch_chunks = static_cast<uint32_t>(b_end - b_start) * num_chunks;

                        if (cta_lane == 0 && gslot >= static_cast<uint64_t>(kDirectRing)) {
                            const uint64_t need_ack = gslot + 1ULL - static_cast<uint64_t>(kDirectRing);
                            for (int p = b_start; p < b_end; ++p) {
                                const int dst_peer = (local_rank + 1 + ((p + sm_id) % kPeers)) % kNumLocalRanks;
                                const uint64_t* ack_ld = rs_peer_direct_ack_sig_ptr<kNumLocalRanks>(
                                    local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, dst_peer);
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    ack_ld, need_ack, rank, dst_peer, cuda_device_id, "hd_ack", p,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                        }

                        if constexpr (kPureCopyStep0) {
                            if (cta_lane == 0) {
                                uint32_t b_local = 0;
                                for (int p = b_start; p < b_end; ++p) {
                                    const int dst_peer = (local_rank + 1 + ((p + sm_id) % kPeers)) % kNumLocalRanks;
                                    uint8_t* dst_slot = rs_peer_data_ptr(
                                        dst_peer, local_rank, gmem_barrier, gin_win_ptr,
                                        my_peer_slot(ring_slot, local_rank));
                                    for (uint32_t c = 0; c < num_chunks; ++c) {
                                        const uint32_t iter = batch_base_iter + b_local;
                                        const uint32_t stage = iter % static_cast<uint32_t>(kSendStages);
                                        const uint32_t phase = (iter / static_cast<uint32_t>(kSendStages)) & 1u;
                                        const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                                        const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                                   ? (seg_units - c_u_off)
                                                                   : kChunkUnits;
                                        const int wire_bytes = static_cast<int>(c_units * kWireUnitBytes);
                                        mbarrier_wait_parity(&mbar_hd->send_full[stage], phase);
                                        const uint8_t* smem_slot =
                                            send_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes);
                                        tma_store_1d<true>(smem_slot, dst_slot + c_u_off * kWireUnitBytes, wire_bytes, (kTmaOpt == 0));
                                        tma_store_wait<static_cast<int>(kSendStoreWait)>();
                                        if (b_local >= kSendStoreWait) {
                                            const uint32_t done_stage =
                                                (iter - kSendStoreWait) % static_cast<uint32_t>(kSendStages);
                                            mbarrier_arrive(&mbar_hd->send_empty[done_stage]);
                                        }
                                        ++b_local;
                                    }
                                }
                                tma_store_wait<0>();
                                const uint32_t tail = (batch_chunks < kSendStoreWait) ? batch_chunks : kSendStoreWait;
                                for (uint32_t t = 0; t < tail; ++t) {
                                    const uint32_t done_stage =
                                        (batch_base_iter + batch_chunks - tail + t) % static_cast<uint32_t>(kSendStages);
                                    mbarrier_arrive(&mbar_hd->send_empty[done_stage]);
                                }
                                rs_tma_drain_and_fence<false>();
                            }
                        } else {
                            __syncwarp();
                            uint32_t b_local = 0;
                            for (int p = b_start; p < b_end; ++p) {
                                const int dst_peer = (local_rank + 1 + ((p + sm_id) % kPeers)) % kNumLocalRanks;
                                uint8_t* dst_slot = rs_peer_data_ptr(
                                    dst_peer, local_rank, gmem_barrier, gin_win_ptr,
                                    my_peer_slot(ring_slot, local_rank));
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const uint32_t iter = batch_base_iter + b_local;
                                    const uint32_t stage = iter % static_cast<uint32_t>(kSendStages);
                                    const uint32_t phase = (iter / static_cast<uint32_t>(kSendStages)) & 1u;
                                    const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                                    const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                               ? (seg_units - c_u_off)
                                                               : kChunkUnits;
                                    const int c_elems = static_cast<int>(c_units * kUnitElems);
                                    const int wire_bytes = static_cast<int>(c_units * kWireUnitBytes);
                                    if (cta_lane == 0) {
                                        mbarrier_wait_parity(&mbar_hd->send_full[stage], phase);
                                    }
                                    __syncwarp();
                                    uint8_t* smem_slot =
                                        send_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes);
                                    rs_tma_hd_send_convert_chunk<kInIsBF16, kWireBF16, kMul>(
                                        smem_slot, c_elems, cta_lane, extra_mul);
                                    tma_store_fence();
                                    __syncwarp();
                                    if (cta_lane == 0) {
                                        tma_store_1d<true>(smem_slot, dst_slot + c_u_off * kWireUnitBytes, wire_bytes, (kTmaOpt == 0));
                                        tma_store_wait<static_cast<int>(kSendStoreWait)>();
                                        if (b_local >= kSendStoreWait) {
                                            const uint32_t done_stage =
                                                (iter - kSendStoreWait) % static_cast<uint32_t>(kSendStages);
                                            mbarrier_arrive(&mbar_hd->send_empty[done_stage]);
                                        }
                                    }
                                    ++b_local;
                                }
                            }
                            if (cta_lane == 0) {
                                tma_store_wait<0>();
                                const uint32_t tail = (batch_chunks < kSendStoreWait) ? batch_chunks : kSendStoreWait;
                                for (uint32_t t = 0; t < tail; ++t) {
                                    const uint32_t done_stage =
                                        (batch_base_iter + batch_chunks - tail + t) % static_cast<uint32_t>(kSendStages);
                                    mbarrier_arrive(&mbar_hd->send_empty[done_stage]);
                                }
                                rs_tma_drain_and_fence<false>();
                            }
                        }

                        s_iter += batch_chunks;
                        __syncwarp();
                        const int b_cnt = b_end - b_start;
                        if (cta_lane < b_cnt) {
                            rs_fence_release_sys();
                        }
                        for (int p = b_start + cta_lane; p < b_end; p += 32) {
                            const int dst_peer = (local_rank + 1 + ((p + sm_id) % kPeers)) % kNumLocalRanks;
                            uint64_t* dst_sig = rs_peer_direct_data_sig_ptr<kNumLocalRanks>(
                                dst_peer, local_rank, gmem_barrier, gin_win_ptr, sm_id, local_rank);
                            rs_st_relaxed_sys_global(dst_sig, gslot + 1ULL);
                        }
                        __syncwarp();
                    }
                }
                if constexpr (kTmaOpt >= 1) {
                    if (cta_lane == 0 && hd_seg_batch > 0) {
                        const uint64_t final_ack = gstart + static_cast<uint64_t>(hd_seg_batch);
                        for (int p = 0; p < kPeers; ++p) {
                            const int dst_peer = (local_rank + 1 + ((p + sm_id) % kPeers)) % kNumLocalRanks;
                            const uint64_t* ack_ld = rs_peer_direct_ack_sig_ptr<kNumLocalRanks>(
                                local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, dst_peer);
                            rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                ack_ld, final_ack, rank, dst_peer, cuda_device_id, "hd_final_ack", p,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                    }
                }
            } else if (cta_warp == 2) {
                if (cta_lane == 0) {
                    uint32_t r_iter = 0;
                    auto load_local_in_chunk = [&](size_t u_start, size_t c_units) {
                        const uint32_t stage = r_iter % static_cast<uint32_t>(kRecvInStages);
                        const uint32_t phase = (r_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                        const int in_bytes = static_cast<int>(c_units * kInUnitBytes);
                        mbarrier_wait_parity(&mbar_hd->recv_in_empty[stage], phase);
                        mbarrier_arrive_and_expect_tx(&mbar_hd->recv_in_full[stage], in_bytes);
                        tma_load_in_chunk(
                            recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes),
                            &mbar_hd->recv_in_full[stage], u_start, c_units, local_rank);
                        ++r_iter;
                    };
                    auto load_peer_wire_chunk = [&](int ring_slot, int src_peer, size_t c_u_off, size_t c_units) {
                        const uint32_t stage = r_iter % static_cast<uint32_t>(kRecvInStages);
                        const uint32_t phase = (r_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                        const int wire_bytes = static_cast<int>(c_units * kWireUnitBytes);
                        mbarrier_wait_parity(&mbar_hd->recv_in_empty[stage], phase);
                        mbarrier_arrive_and_expect_tx(&mbar_hd->recv_in_full[stage], wire_bytes);
                        tma_load_1d(
                            recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes),
                            my_peer_slot(ring_slot, src_peer) + c_u_off * kWireUnitBytes,
                            &mbar_hd->recv_in_full[stage],
                            wire_bytes, true);
                        ++r_iter;
                    };

                    for (size_t slot_idx = 0; slot_idx < hd_seg_batch; ++slot_idx) {
                        const uint64_t gslot = gstart + static_cast<uint64_t>(slot_idx);
                        const int ring_slot = static_cast<int>(gslot % static_cast<uint64_t>(kDirectRing));
                        const size_t seg_u_off = sm_u_start + slot_idx * eff_peer_slot_units;
                        const size_t seg_units = (sm_u_end - seg_u_off) < eff_peer_slot_units
                                                     ? (sm_u_end - seg_u_off)
                                                     : eff_peer_slot_units;
                        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));

                        const size_t c0_units = (seg_units < kChunkUnits) ? seg_units : kChunkUnits;
                        load_local_in_chunk(seg_u_off, c0_units);

                        RsBitset<kNlrWords> done_bits;
                        done_bits.clear();
                        int done_cnt = 0;
                        auto bt = clock64();
                        while (done_cnt < kPeers) {
                            bool progressed = false;
                            for (int p = 0; p < kPeers; ++p) {
                                const int src_peer =
                                    (local_rank + kNumLocalRanks - 1 - ((p + sm_id) % kPeers)) % kNumLocalRanks;
                                if (done_bits.test(src_peer)) continue;
                                const uint64_t* sig_ld = rs_peer_direct_data_sig_ptr<kNumLocalRanks>(
                                    local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, src_peer);
                                if (ld_acquire_sys_global(sig_ld) < gslot + 1ULL) continue;
                                done_bits.set(src_peer);
                                s_hd_arrived_order[done_cnt++] = src_peer;
                                progressed = true;
                                load_peer_wire_chunk(ring_slot, src_peer, 0ULL, c0_units);
                            }
                            if (progressed) {
                                bt = clock64();
                            } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                printf("PACE RS TMA Direct-Push timeout rank=%d sm=%d gslot=%llu done=%d/%d mask=0x%llx\n",
                                       rank, sm_id, static_cast<unsigned long long>(gslot),
                                       done_cnt, kPeers, static_cast<unsigned long long>(done_bits.low64()));
                                __trap();
                            }
                        }

                        for (uint32_t c = 1; c < num_chunks; ++c) {
                            const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                            const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                       ? (seg_units - c_u_off)
                                                       : kChunkUnits;
                            load_local_in_chunk(seg_u_off + c_u_off, c_units);
                            for (int idx = 0; idx < kPeers; ++idx) {
                                load_peer_wire_chunk(ring_slot, s_hd_arrived_order[idx], c_u_off, c_units);
                            }
                        }
                    }
                }
            } else if constexpr (kTmaWG >= 2) {
                if (cta_warp == 3) {
                    constexpr uint32_t kRecvOutWait = (kRecvOutStages >= 2) ? 1u : 0u;
                    constexpr size_t kDstUnitBytes = kUnitElems * kOutElemBytes;
                    uint32_t out_iter = 0;
                    for (size_t slot_idx = 0; slot_idx < hd_seg_batch; ++slot_idx) {
                        const uint64_t gslot = gstart + static_cast<uint64_t>(slot_idx);
                        const size_t seg_u_off = sm_u_start + slot_idx * eff_peer_slot_units;
                        const size_t seg_units = (sm_u_end - seg_u_off) < eff_peer_slot_units
                                                     ? (sm_u_end - seg_u_off)
                                                     : eff_peer_slot_units;
                        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
                        uint8_t* dst_out_seg = out_base + seg_u_off * kDstUnitBytes;

                        if (cta_lane == 0) {
                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const uint32_t stage = out_iter % static_cast<uint32_t>(kRecvOutStages);
                                const uint32_t phase = (out_iter / static_cast<uint32_t>(kRecvOutStages)) & 1u;
                                const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                                const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                           ? (seg_units - c_u_off)
                                                           : kChunkUnits;
                                const int store_bytes = static_cast<int>(c_units * kDstUnitBytes);
                                mbarrier_wait_parity(&mbar_hd->recv_out_full[stage], phase);
                                const uint8_t* smem_out =
                                    recv_out_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes);
                                tma_store_1d<true>(smem_out, dst_out_seg + c_u_off * kDstUnitBytes, store_bytes, true);
                                tma_store_wait<static_cast<int>(kRecvOutWait)>();
                                if (out_iter >= kRecvOutWait) {
                                    const uint32_t done_stage =
                                        (out_iter - kRecvOutWait) % static_cast<uint32_t>(kRecvOutStages);
                                    mbarrier_arrive(&mbar_hd->recv_out_empty[done_stage]);
                                }
                                ++out_iter;
                            }
                        } else {
                            out_iter += num_chunks;
                        }

                        __syncwarp();
                        if (cta_lane < kPeers) {
                            rs_fence_release_sys();
                        }
                        for (int p = cta_lane; p < kPeers; p += 32) {
                            const int ack_peer = (local_rank + 1 + p) % kNumLocalRanks;
                            uint64_t* ack_st = rs_peer_direct_ack_sig_ptr<kNumLocalRanks>(
                                ack_peer, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, local_rank);
                            rs_st_relaxed_sys_global(ack_st, gslot + 1ULL);
                        }
                        __syncwarp();
                    }

                    if (cta_lane == 0) {
                        tma_store_wait<0>();
                        const uint32_t tail = (out_iter < kRecvOutWait) ? out_iter : kRecvOutWait;
                        for (uint32_t t = 0; t < tail; ++t) {
                            const uint32_t done_stage =
                                (out_iter - tail + t) % static_cast<uint32_t>(kRecvOutStages);
                            mbarrier_arrive(&mbar_hd->recv_out_empty[done_stage]);
                        }
                        rs_tma_drain_and_fence<false>();
                    }
                } else {
                    const int rcomp_tid = static_cast<int>(threadIdx.x) - 128;
                    constexpr int kRCompThreads = kTmaWG * kTmaWgThreads - 128;
                    constexpr int kVecsPerThread =
                        (kRCompThreads >= 32 && (1024 % kRCompThreads) == 0) ? (1024 / kRCompThreads) : 1;
                    static_assert(!(kNumNodes == 1 && kNumLocalRanks > 1 && kUseHypernodeDirect) ||
                                      (kRCompThreads >= 32 && (1024 % kRCompThreads) == 0),
                                  "Direct-Push kRCompThreads must divide 1024 vectors per 16 KB chunk");
                    constexpr int kRCompBarId = 3;
                    uint32_t in_iter = 0;
                    uint32_t out_iter = 0;

                    for (size_t slot_idx = 0; slot_idx < hd_seg_batch; ++slot_idx) {
                        const size_t seg_u_off = sm_u_start + slot_idx * eff_peer_slot_units;
                        const size_t seg_units = (sm_u_end - seg_u_off) < eff_peer_slot_units
                                                     ? (sm_u_end - seg_u_off)
                                                     : eff_peer_slot_units;
                        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));

                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                            const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                       ? (seg_units - c_u_off)
                                                       : kChunkUnits;
                            const int c_elems = static_cast<int>(c_units * kUnitElems);

                            if constexpr (kWireBF16) {
                                const int n_vec8 = c_elems >> 3;
                                float4 acc[2 * kVecsPerThread];

                                {
                                    const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                    const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                    mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                    const auto* in_v = reinterpret_cast<const int4*>(
                                        recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes));
                                    #pragma unroll
                                    for (int j = 0; j < kVecsPerThread; ++j) {
                                        const int idx = rcomp_tid + j * kRCompThreads;
                                        if (idx < n_vec8) {
                                            float8 f = rs_bf16x8_to_f8(in_v[idx]);
                                            if constexpr (kMul) f = rs_f8_scale(f, extra_mul);
                                            acc[2 * j] = f.low;
                                            acc[2 * j + 1] = f.high;
                                        }
                                    }
                                    asm volatile("bar.sync %0, %1;" :: "r"(kRCompBarId), "n"(kRCompThreads) : "memory");
                                    if (rcomp_tid == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                    ++in_iter;
                                }

                                for (int p = 0; p < kPeers; ++p) {
                                    const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                    const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                    mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                    const auto* peer_v = reinterpret_cast<const int4*>(
                                        recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes));
                                    #pragma unroll
                                    for (int j = 0; j < kVecsPerThread; ++j) {
                                        const int idx = rcomp_tid + j * kRCompThreads;
                                        if (idx < n_vec8) {
                                            const float8 f = rs_bf16x8_to_f8(peer_v[idx]);
                                            acc[2 * j].x += f.low.x;
                                            acc[2 * j].y += f.low.y;
                                            acc[2 * j].z += f.low.z;
                                            acc[2 * j].w += f.low.w;
                                            acc[2 * j + 1].x += f.high.x;
                                            acc[2 * j + 1].y += f.high.y;
                                            acc[2 * j + 1].z += f.high.z;
                                            acc[2 * j + 1].w += f.high.w;
                                        }
                                    }
                                    asm volatile("bar.sync %0, %1;" :: "r"(kRCompBarId), "n"(kRCompThreads) : "memory");
                                    if (rcomp_tid == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                    ++in_iter;
                                }

                                {
                                    const uint32_t ostage = out_iter % static_cast<uint32_t>(kRecvOutStages);
                                    const uint32_t ophase = (out_iter / static_cast<uint32_t>(kRecvOutStages)) & 1u;
                                    mbarrier_wait_parity(&mbar_hd->recv_out_empty[ostage], ophase);
                                    auto* out_v = reinterpret_cast<int4*>(
                                        recv_out_smem + static_cast<size_t>(ostage) * static_cast<size_t>(kChunkBytes));
                                    #pragma unroll
                                    for (int j = 0; j < kVecsPerThread; ++j) {
                                        const int idx = rcomp_tid + j * kRCompThreads;
                                        if (idx < n_vec8) {
                                            float8 f;
                                            f.low = acc[2 * j];
                                            f.high = acc[2 * j + 1];
                                            if constexpr (kNeedFinalScale) f = rs_f8_scale(f, post_scale);
                                            out_v[idx] = rs_f8_to_bf16x8(f);
                                        }
                                    }
                                    tma_store_fence();
                                    asm volatile("bar.sync %0, %1;" :: "r"(kRCompBarId), "n"(kRCompThreads) : "memory");
                                    if (rcomp_tid == 0) mbarrier_arrive(&mbar_hd->recv_out_full[ostage]);
                                    ++out_iter;
                                }
                            } else {
                                const int n_f4 = c_elems >> 2;
                                float4 acc[kVecsPerThread];

                                {
                                    const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                    const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                    mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                    const uint8_t* smem_in =
                                        recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes);
                                    if constexpr (kInIsBF16) {
                                        const auto* in_v = reinterpret_cast<const int2*>(smem_in);
                                        #pragma unroll
                                        for (int j = 0; j < kVecsPerThread; ++j) {
                                            const int idx = rcomp_tid + j * kRCompThreads;
                                            if (idx < n_f4) {
                                                float4 f = rs_bf16x4_to_f4(in_v[idx]);
                                                if constexpr (kMul) f = rs_f4_scale(f, extra_mul);
                                                acc[j] = f;
                                            }
                                        }
                                    } else {
                                        const auto* in_v = reinterpret_cast<const float4*>(smem_in);
                                        #pragma unroll
                                        for (int j = 0; j < kVecsPerThread; ++j) {
                                            const int idx = rcomp_tid + j * kRCompThreads;
                                            if (idx < n_f4) {
                                                float4 f = in_v[idx];
                                                if constexpr (kMul) f = rs_f4_scale(f, extra_mul);
                                                acc[j] = f;
                                            }
                                        }
                                    }
                                    asm volatile("bar.sync %0, %1;" :: "r"(kRCompBarId), "n"(kRCompThreads) : "memory");
                                    if (rcomp_tid == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                    ++in_iter;
                                }

                                for (int p = 0; p < kPeers; ++p) {
                                    const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                    const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                    mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                    const auto* peer_v = reinterpret_cast<const float4*>(
                                        recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes));
                                    #pragma unroll
                                    for (int j = 0; j < kVecsPerThread; ++j) {
                                        const int idx = rcomp_tid + j * kRCompThreads;
                                        if (idx < n_f4) {
                                            const float4 f = peer_v[idx];
                                            acc[j].x += f.x;
                                            acc[j].y += f.y;
                                            acc[j].z += f.z;
                                            acc[j].w += f.w;
                                        }
                                    }
                                    asm volatile("bar.sync %0, %1;" :: "r"(kRCompBarId), "n"(kRCompThreads) : "memory");
                                    if (rcomp_tid == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                    ++in_iter;
                                }

                                {
                                    const uint32_t ostage = out_iter % static_cast<uint32_t>(kRecvOutStages);
                                    const uint32_t ophase = (out_iter / static_cast<uint32_t>(kRecvOutStages)) & 1u;
                                    mbarrier_wait_parity(&mbar_hd->recv_out_empty[ostage], ophase);
                                    uint8_t* smem_out =
                                        recv_out_smem + static_cast<size_t>(ostage) * static_cast<size_t>(kChunkBytes);
                                    if constexpr (kOutIsBF16) {
                                        auto* out_v = reinterpret_cast<int2*>(smem_out);
                                        #pragma unroll
                                        for (int j = 0; j < kVecsPerThread; ++j) {
                                            const int idx = rcomp_tid + j * kRCompThreads;
                                            if (idx < n_f4) {
                                                float4 f = acc[j];
                                                if constexpr (kNeedFinalScale) f = rs_f4_scale(f, post_scale);
                                                out_v[idx] = rs_f4_to_bf16x4(f);
                                            }
                                        }
                                    } else {
                                        auto* out_v = reinterpret_cast<float4*>(smem_out);
                                        #pragma unroll
                                        for (int j = 0; j < kVecsPerThread; ++j) {
                                            const int idx = rcomp_tid + j * kRCompThreads;
                                            if (idx < n_f4) {
                                                float4 f = acc[j];
                                                if constexpr (kNeedFinalScale) f = rs_f4_scale(f, post_scale);
                                                out_v[idx] = f;
                                            }
                                        }
                                    }
                                    tma_store_fence();
                                    asm volatile("bar.sync %0, %1;" :: "r"(kRCompBarId), "n"(kRCompThreads) : "memory");
                                    if (rcomp_tid == 0) mbarrier_arrive(&mbar_hd->recv_out_full[ostage]);
                                    ++out_iter;
                                }
                            }
                        }
                    }
                }
            } else if (cta_warp == 3) {
                constexpr uint32_t kRecvOutWait = (kRecvOutStages >= 2) ? 1u : 0u;
                constexpr size_t kDstUnitBytes = kUnitElems * kOutElemBytes;
                uint32_t in_iter = 0;
                uint32_t out_iter = 0;

                for (size_t slot_idx = 0; slot_idx < hd_seg_batch; ++slot_idx) {
                    const uint64_t gslot = gstart + static_cast<uint64_t>(slot_idx);
                    const size_t seg_u_off = sm_u_start + slot_idx * eff_peer_slot_units;
                    const size_t seg_units = (sm_u_end - seg_u_off) < eff_peer_slot_units
                                                 ? (sm_u_end - seg_u_off)
                                                 : eff_peer_slot_units;
                    const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
                    uint8_t* dst_out_seg = out_base + seg_u_off * kDstUnitBytes;

                    for (uint32_t c = 0; c < num_chunks; ++c) {
                        const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                        const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                   ? (seg_units - c_u_off)
                                                   : kChunkUnits;
                        const int c_elems = static_cast<int>(c_units * kUnitElems);
                        const int store_bytes = static_cast<int>(c_units * kDstUnitBytes);
                        const uint32_t ostage = out_iter % static_cast<uint32_t>(kRecvOutStages);
                        const uint32_t ophase = (out_iter / static_cast<uint32_t>(kRecvOutStages)) & 1u;

                        if constexpr (kWireBF16) {
                            const int n_vec8 = c_elems >> 3;
                            int4 acc[32];
                            {
                                const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                if (cta_lane == 0) mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                __syncwarp();
                                const auto* in_v = reinterpret_cast<const int4*>(
                                    recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes));
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) {
                                    const int idx = cta_lane + j * 32;
                                    if (idx < n_vec8) {
                                        int4 v = in_v[idx];
                                        if constexpr (kMul) v = rs_bf16x8_scale(v, extra_mul);
                                        acc[j] = v;
                                    }
                                }
                                __syncwarp();
                                if (cta_lane == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                ++in_iter;
                            }
                            for (int p = 0; p < kPeers; ++p) {
                                const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                if (cta_lane == 0) mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                __syncwarp();
                                const auto* peer_v = reinterpret_cast<const int4*>(
                                    recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes));
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) {
                                    const int idx = cta_lane + j * 32;
                                    if (idx < n_vec8) {
                                        acc[j] = rs_bf16x8_reduce<false, false>(acc[j], peer_v[idx], 1.0f, 1.0f);
                                    }
                                }
                                __syncwarp();
                                if (cta_lane == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                ++in_iter;
                            }
                            if (cta_lane == 0) mbarrier_wait_parity(&mbar_hd->recv_out_empty[ostage], ophase);
                            __syncwarp();
                            auto* out_v = reinterpret_cast<int4*>(
                                recv_out_smem + static_cast<size_t>(ostage) * static_cast<size_t>(kChunkBytes));
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) {
                                const int idx = cta_lane + j * 32;
                                if (idx < n_vec8) {
                                    int4 v = acc[j];
                                    if constexpr (kNeedFinalScale) v = rs_bf16x8_scale(v, post_scale);
                                    out_v[idx] = v;
                                }
                            }
                        } else {
                            const int n_f4 = c_elems >> 2;
                            float4 acc[32];
                            {
                                const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                if (cta_lane == 0) mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                __syncwarp();
                                const uint8_t* smem_in =
                                    recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes);
                                if constexpr (kInIsBF16) {
                                    const auto* in_v = reinterpret_cast<const int2*>(smem_in);
                                    #pragma unroll
                                    for (int j = 0; j < 32; ++j) {
                                        const int idx = cta_lane + j * 32;
                                        if (idx < n_f4) {
                                            float4 f = rs_bf16x4_to_f4(in_v[idx]);
                                            if constexpr (kMul) f = rs_f4_scale(f, extra_mul);
                                            acc[j] = f;
                                        }
                                    }
                                } else {
                                    const auto* in_v = reinterpret_cast<const float4*>(smem_in);
                                    #pragma unroll
                                    for (int j = 0; j < 32; ++j) {
                                        const int idx = cta_lane + j * 32;
                                        if (idx < n_f4) {
                                            float4 f = in_v[idx];
                                            if constexpr (kMul) f = rs_f4_scale(f, extra_mul);
                                            acc[j] = f;
                                        }
                                    }
                                }
                                __syncwarp();
                                if (cta_lane == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                ++in_iter;
                            }
                            for (int p = 0; p < kPeers; ++p) {
                                const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                if (cta_lane == 0) mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                __syncwarp();
                                const auto* peer_v = reinterpret_cast<const float4*>(
                                    recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes));
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) {
                                    const int idx = cta_lane + j * 32;
                                    if (idx < n_f4) {
                                        const float4 f = peer_v[idx];
                                        acc[j].x += f.x;
                                        acc[j].y += f.y;
                                        acc[j].z += f.z;
                                        acc[j].w += f.w;
                                    }
                                }
                                __syncwarp();
                                if (cta_lane == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                ++in_iter;
                            }
                            if (cta_lane == 0) mbarrier_wait_parity(&mbar_hd->recv_out_empty[ostage], ophase);
                            __syncwarp();
                            uint8_t* smem_out =
                                recv_out_smem + static_cast<size_t>(ostage) * static_cast<size_t>(kChunkBytes);
                            if constexpr (kOutIsBF16) {
                                auto* out_v = reinterpret_cast<int2*>(smem_out);
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) {
                                    const int idx = cta_lane + j * 32;
                                    if (idx < n_f4) {
                                        float4 f = acc[j];
                                        if constexpr (kNeedFinalScale) f = rs_f4_scale(f, post_scale);
                                        out_v[idx] = rs_f4_to_bf16x4(f);
                                    }
                                }
                            } else {
                                auto* out_v = reinterpret_cast<float4*>(smem_out);
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) {
                                    const int idx = cta_lane + j * 32;
                                    if (idx < n_f4) {
                                        float4 f = acc[j];
                                        if constexpr (kNeedFinalScale) f = rs_f4_scale(f, post_scale);
                                        out_v[idx] = f;
                                    }
                                }
                            }
                        }

                        tma_store_fence();
                        __syncwarp();
                        if (cta_lane == 0) {
                            const uint8_t* smem_out =
                                recv_out_smem + static_cast<size_t>(ostage) * static_cast<size_t>(kChunkBytes);
                            tma_store_1d<true>(smem_out, dst_out_seg + c_u_off * kDstUnitBytes, store_bytes, true);
                            tma_store_wait<static_cast<int>(kRecvOutWait)>();
                            if (out_iter >= kRecvOutWait) {
                                const uint32_t done_stage =
                                    (out_iter - kRecvOutWait) % static_cast<uint32_t>(kRecvOutStages);
                                mbarrier_arrive(&mbar_hd->recv_out_empty[done_stage]);
                            }
                        }
                        ++out_iter;
                    }

                    __syncwarp();
                    if (cta_lane < kPeers) {
                        rs_fence_release_sys();
                    }
                    for (int p = cta_lane; p < kPeers; p += 32) {
                        const int ack_peer = (local_rank + 1 + p) % kNumLocalRanks;
                        uint64_t* ack_st = rs_peer_direct_ack_sig_ptr<kNumLocalRanks>(
                            ack_peer, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, local_rank);
                        rs_st_relaxed_sys_global(ack_st, gslot + 1ULL);
                    }
                    __syncwarp();
                }

                if (cta_lane == 0) {
                    tma_store_wait<0>();
                    const uint32_t tail = (out_iter < kRecvOutWait) ? out_iter : kRecvOutWait;
                    for (uint32_t t = 0; t < tail; ++t) {
                        const uint32_t done_stage =
                            (out_iter - tail + t) % static_cast<uint32_t>(kRecvOutStages);
                        mbarrier_arrive(&mbar_hd->recv_out_empty[done_stage]);
                    }
                    rs_tma_drain_and_fence<false>();
                }
            }

            __syncthreads();
            if (threadIdx.x == 0) {
                if (hd_seg_batch > 0) {
                    st_na_global(
                        rs_peer_direct_gstart_ptr<kNumLocalRanks>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id),
                        gstart + static_cast<uint64_t>(hd_seg_batch));
                }
                #pragma unroll
                for (int st = 0; st < kSendStages; ++st) {
                    mbarrier_inval(&mbar_hd->send_empty[st]);
                    mbarrier_inval(&mbar_hd->send_full[st]);
                }
                #pragma unroll
                for (int st = 0; st < kRecvInStages; ++st) {
                    mbarrier_inval(&mbar_hd->recv_in_empty[st]);
                    mbarrier_inval(&mbar_hd->recv_in_full[st]);
                }
                #pragma unroll
                for (int st = 0; st < kRecvOutStages; ++st) {
                    mbarrier_inval(&mbar_hd->recv_out_empty[st]);
                    mbarrier_inval(&mbar_hd->recv_out_full[st]);
                }
            }
            return;
        } else if constexpr (kRingBidir && kTmaWG == 2 && kUseWG && kWG >= 3 && kNvlRing >= 2) {
            // Meet-in-the-Middle Bidirectional Dual-Ring (WG 0 = dir0 long half-ring,
            // WG 1 = dir1 short half-ring + 3-way merge via dedicated ch=2 slot).
            // Cuts pipeline hop count in half (1x4: 3->2 hops; 4x4 NVL16: 15->8 hops).
            constexpr int kLongHops = kNumLocalRanks / 2;
            constexpr int kShortHops = kNumLocalRanks - 1 - kLongHops;
            constexpr size_t kCapBytes = (kTmaOpt == 3) ? 131072ULL : 262144ULL;
            size_t eff_slot_units = kSlotUnits;
            if constexpr (kTmaOpt >= 1 || kRingSubKb > 0) {
                eff_slot_units = rs_tma_select_eff_slot_units(
                    sm_units, kSlotUnits, kChunkUnits, kWireUnitBytes,
                    /*target_segs=*/4ULL, /*min_bytes=*/65536ULL, kCapBytes, kRingSubKb);
            }
            const size_t mode2_seg_batch = ceil_div<size_t>(sm_units, eff_slot_units);

            const uint64_t gstart = __ldg(
                rs_bidir_gstart_ptr(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id));
            const bool dir0_ccw = (num_sms >= 2) && ((sm_id & 1) != 0);
            const int dir0_next = dir0_ccw
                                      ? (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1))
                                      : (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1));
            const int dir0_prev = dir0_ccw
                                      ? (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1))
                                      : (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1));
            const int dir1_next = dir0_prev;
            const int dir1_prev = dir0_next;

            if (wg == 0) {
                uint64_t ch0_prev_sig = gstart * static_cast<uint64_t>(kLongHops - 1);
                uint64_t ch0_next_ack = gstart * static_cast<uint64_t>(kLongHops - 1);
                uint64_t ch2_send_seq = gstart;

                const uint64_t* ch0_data_ld = rs_bidir_data_sig_ptr(local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, 0);
                const uint64_t* ch0_ack_ld = rs_bidir_ack_sig_ptr(local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, 0);
                uint64_t* ch0_data_st = rs_bidir_data_sig_ptr(dir0_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, 0);
                uint64_t* ch0_ack_st = rs_bidir_ack_sig_ptr(dir0_prev, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, 0);

                const uint64_t* ch2_ack_ld = rs_bidir_ack_sig_ptr(local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, 2);
                uint64_t* ch2_data_st = rs_bidir_data_sig_ptr(dir0_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, 2);

                for (size_t s = 0; s < mode2_seg_batch; ++s) {
                    const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                    const size_t seg_units = (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;

                    for (int _w = 0; _w < kLongHops; ++_w) {
                        const bool has_peer_in = (_w > 0);
                        const bool is_ch2_out = (_w == kLongHops - 1);
                        const bool is_pure_copy = (!has_peer_in) && kPureCopyStep0;
                        const int dist = kLongHops - _w;
                        const int wrank = dir0_ccw
                                              ? ((local_rank - dist + kNumLocalRanks) % kNumLocalRanks)
                                              : ((local_rank + dist) % kNumLocalRanks);

                        if (has_peer_in) {
                            ch0_prev_sig += 1;
                        }
                        const int read_slot = static_cast<int>(ch0_prev_sig % kSafeNvlRing);

                        uint64_t ack_before = 0;
                        uint64_t out_sig_val = 0;
                        int write_slot = 0;
                        int out_wg_slot = 0;
                        const uint64_t* out_ack_ld = ch0_ack_ld;
                        uint64_t* out_data_st = ch0_data_st;
                        if (is_ch2_out) {
                            ack_before = ch2_send_seq;
                            ch2_send_seq += 1;
                            out_sig_val = ch2_send_seq;
                            write_slot = static_cast<int>(ch2_send_seq % kSafeNvlRing);
                            out_wg_slot = 2;
                            out_ack_ld = ch2_ack_ld;
                            out_data_st = ch2_data_st;
                        } else {
                            ack_before = ch0_next_ack;
                            ch0_next_ack += 1;
                            out_sig_val = ch0_next_ack;
                            write_slot = static_cast<int>(ch0_next_ack % kSafeNvlRing);
                            out_wg_slot = 0;
                        }

                        if (wg_warp == kTmaLoadWarp) {
                            const uint8_t* src_peer = nullptr;
                            if (has_peer_in) {
                                if (lane_id == 0) {
                                    rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                        ch0_data_ld, ch0_prev_sig, rank, dir0_prev, cuda_device_id, "bd_ch0", _w,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                src_peer = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                    gin_win_ptr, sm_id, 0, read_slot);
                            }
                            tma_load_step(seg_u_off, wrank, src_peer, seg_units, has_peer_in, is_pure_copy);
                        } else if (wg_warp == kTmaStoreWarp) {
                            if (lane_id == 0 && ack_before >= static_cast<uint64_t>(kNvlRing)) {
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    out_ack_ld, ack_before - static_cast<uint64_t>(kNvlRing) + 1ULL,
                                    rank, dir0_next, cuda_device_id, is_ch2_out ? "bd_ch2_ack" : "bd_ch0_ack", _w,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            uint8_t* dst_seg = rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                dir0_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, out_wg_slot, write_slot);
                            tma_store_step(dst_seg, seg_units, /*is_final_out=*/false, false);
                            if (lane_id == 0) {
                                st_release_sys_global(out_data_st, out_sig_val);
                                if (has_peer_in) {
                                    st_release_sys_global(ch0_ack_st, ch0_prev_sig);
                                }
                            }
                        } else {
                            tma_compute_step(seg_units, has_peer_in, /*is_final_out=*/false, is_pure_copy);
                        }
                    }
                }
                if (wg_warp == kTmaStoreWarp && lane_id == 0 && mode2_seg_batch > 0) {
                    if constexpr (kLongHops >= 2) {
                        rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                            ch0_ack_ld, ch0_next_ack, rank, dir0_next, cuda_device_id, "bd_ch0_fin", 0,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                    rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                        ch2_ack_ld, ch2_send_seq, rank, dir0_next, cuda_device_id, "bd_ch2_fin", 0,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
            } else {
                uint64_t ch1_prev_sig = gstart * static_cast<uint64_t>(kShortHops);
                uint64_t ch1_next_ack = gstart * static_cast<uint64_t>(kShortHops);
                uint64_t ch2_recv_seq = gstart;

                const uint64_t* ch1_data_ld = rs_bidir_data_sig_ptr(local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, 1);
                const uint64_t* ch1_ack_ld = rs_bidir_ack_sig_ptr(local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, 1);
                uint64_t* ch1_data_st = rs_bidir_data_sig_ptr(dir1_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, 1);
                uint64_t* ch1_ack_st = rs_bidir_ack_sig_ptr(dir1_prev, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, 1);

                const uint64_t* ch2_data_ld = rs_bidir_data_sig_ptr(local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, 2);
                uint64_t* ch2_ack_st = rs_bidir_ack_sig_ptr(dir0_prev, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, 2);

                for (size_t s = 0; s < mode2_seg_batch; ++s) {
                    const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                    const size_t seg_units = (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                    uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                    for (int _w = 0; _w < kShortHops; ++_w) {
                        const bool has_peer_in = (_w > 0);
                        const bool is_pure_copy = (!has_peer_in) && kPureCopyStep0;
                        const int dist = kShortHops - _w;
                        const int wrank = dir0_ccw
                                              ? ((local_rank + dist) % kNumLocalRanks)
                                              : ((local_rank - dist + kNumLocalRanks) % kNumLocalRanks);

                        if (has_peer_in) {
                            ch1_prev_sig += 1;
                        }
                        const int read_slot = static_cast<int>(ch1_prev_sig % kSafeNvlRing);

                        const uint64_t ack_before = ch1_next_ack;
                        ch1_next_ack += 1;
                        const int write_slot = static_cast<int>(ch1_next_ack % kSafeNvlRing);

                        if (wg_warp == kTmaLoadWarp) {
                            const uint8_t* src_peer = nullptr;
                            if (has_peer_in) {
                                if (lane_id == 0) {
                                    rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                        ch1_data_ld, ch1_prev_sig, rank, dir1_prev, cuda_device_id, "bd_ch1", _w,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                src_peer = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                    gin_win_ptr, sm_id, 1, read_slot);
                            }
                            tma_load_step(seg_u_off, wrank, src_peer, seg_units, has_peer_in, is_pure_copy);
                        } else if (wg_warp == kTmaStoreWarp) {
                            if (lane_id == 0 && ack_before >= static_cast<uint64_t>(kNvlRing)) {
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    ch1_ack_ld, ack_before - static_cast<uint64_t>(kNvlRing) + 1ULL,
                                    rank, dir1_next, cuda_device_id, "bd_ch1_ack", _w,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            uint8_t* dst_seg = rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                dir1_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, 1, write_slot);
                            tma_store_step(dst_seg, seg_units, /*is_final_out=*/false, false);
                            if (lane_id == 0) {
                                st_release_sys_global(ch1_data_st, ch1_next_ack);
                                if (has_peer_in) {
                                    st_release_sys_global(ch1_ack_st, ch1_prev_sig);
                                }
                            }
                        } else {
                            tma_compute_step(seg_units, has_peer_in, /*is_final_out=*/false, is_pure_copy);
                        }
                    }

                    // Final Merge step for segment s: in[local_rank] + ch2 + (ch1 if kShortHops > 0) -> out
                    ch2_recv_seq += 1;
                    const int ch2_read_slot = static_cast<int>(ch2_recv_seq % kSafeNvlRing);
                    const uint8_t* src_ch2 = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                        gin_win_ptr, sm_id, 2, ch2_read_slot);
                    int ch1_read_slot = 0;
                    if constexpr (kShortHops > 0) {
                        ch1_prev_sig += 1;
                        ch1_read_slot = static_cast<int>(ch1_prev_sig % kSafeNvlRing);
                    }

                    if (wg_warp == kTmaLoadWarp) {
                        if (lane_id == 0) {
                            rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                ch2_data_ld, ch2_recv_seq, rank, dir0_prev, cuda_device_id, "bd_ch2_m", 0,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                            if constexpr (kShortHops > 0) {
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    ch1_data_ld, ch1_prev_sig, rank, dir1_prev, cuda_device_id, "bd_ch1_m", 0,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                        }
                        const uint8_t* src_tma_peer = (kShortHops > 0)
                                                          ? rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                                                gin_win_ptr, sm_id, 1, ch1_read_slot)
                                                          : src_ch2;
                        tma_load_step(seg_u_off, local_rank, src_tma_peer, seg_units, true, false);
                    } else if (wg_warp == kTmaStoreWarp) {
                        tma_store_step(dst_out_seg, seg_units, /*is_final_out=*/true, false);
                        if (lane_id == 0) {
                            st_release_sys_global(ch2_ack_st, ch2_recv_seq);
                            if constexpr (kShortHops > 0) {
                                st_release_sys_global(ch1_ack_st, ch1_prev_sig);
                            }
                        }
                    } else {
                        if constexpr (kShortHops > 0) {
                            tma_compute_step_3way(seg_units, src_ch2);
                        } else {
                            tma_compute_step(seg_units, true, /*is_final_out=*/true, false);
                        }
                    }
                }
                if (wg_warp == kTmaStoreWarp && lane_id == 0 && mode2_seg_batch > 0) {
                    if constexpr (kShortHops >= 1) {
                        rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                            ch1_ack_ld, ch1_next_ack, rank, dir1_next, cuda_device_id, "bd_ch1_fin", 0,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                }
            }

            __syncthreads();
            if (threadIdx.x == 0 && mode2_seg_batch > 0) {
                st_na_global(rs_bidir_gstart_ptr(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id),
                             gstart + static_cast<uint64_t>(mode2_seg_batch));
            }
        } else {
            size_t eff_slot_units = kSlotUnits;
            if constexpr (kRingWin > 0) {
                constexpr size_t kTargetSegs = static_cast<size_t>(kRingWin * kTmaWG);
                constexpr size_t kCapBytes = 131072ULL;
                eff_slot_units = rs_tma_select_eff_slot_units(
                    sm_units, kSlotUnits, kChunkUnits, kWireUnitBytes, kTargetSegs,
                    /*min_bytes=*/65536ULL, kCapBytes, kRingSubKb);
            } else if constexpr (kRingSubKb > 0) {
                eff_slot_units = rs_tma_select_eff_slot_units(
                    sm_units, kSlotUnits, kChunkUnits, kWireUnitBytes, /*target_segs=*/1ULL,
                    /*min_bytes=*/65536ULL, /*cap_bytes=*/0ULL, kRingSubKb);
            }
            const size_t mode2_seg_batch = ceil_div<size_t>(sm_units, eff_slot_units);

            const uint64_t gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));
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
            const uint64_t* ack_sig_ld = rs_intra_ack_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg);
            uint64_t* data_sig_st = rs_intra_data_sig_ptr<kWG>(nvl_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            uint64_t* ack_sig_st = rs_intra_ack_sig_ptr<kWG>(nvl_prev, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg);

            size_t my_segs = 0;
            if constexpr (kRingWin > 0) {
                my_segs = (static_cast<size_t>(wg) < mode2_seg_batch)
                              ? ((mode2_seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kTmaWG) - 1ULL) /
                                 static_cast<size_t>(kTmaWG))
                              : 0ULL;
                constexpr size_t kWgBufBytes = static_cast<size_t>(kSafeNvlRing) * kSlotBytes;
                const size_t eff_slot_bytes = eff_slot_units * kWireUnitBytes;
                const size_t max_virt_ring = kWgBufBytes / eff_slot_bytes;
                const size_t want_ring = static_cast<size_t>(2 * kRingWin);
                const size_t win_ring = (max_virt_ring >= want_ring) ? want_ring : max_virt_ring;
                const size_t eff_win = (win_ring >= 2ULL)
                                           ? ((static_cast<size_t>(kRingWin) < win_ring)
                                                  ? static_cast<size_t>(kRingWin)
                                                  : (win_ring - 1ULL))
                                           : 1ULL;
                uint8_t* my_wg_nvl_base =
                    rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(gin_win_ptr, sm_id, wg, 0);
                uint8_t* peer_wg_nvl_base =
                    rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                        nvl_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, 0);

                for (size_t base_s = 0; base_s < my_segs; base_s += eff_win) {
                    const size_t cur_w = ((my_segs - base_s) < eff_win) ? (my_segs - base_s) : eff_win;
                    int wrank = wrank_init;
                    for (int k = 0; k < kNumLocalRanks; ++k) {
                        const bool has_peer_in = (k != 0);
                        const bool is_final_out = (k == kNumLocalRanks - 1);
                        const bool is_pure_copy = (!has_peer_in) && kPureCopyStep0;

                        for (size_t w = 0; w < cur_w; ++w) {
                            const size_t s =
                                static_cast<size_t>(wg) + (base_s + w) * static_cast<size_t>(kTmaWG);
                            const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                            const size_t seg_units =
                                (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                            uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                            if (has_peer_in) {
                                prev_sig += 1;
                            }
                            const size_t read_vslot = static_cast<size_t>(prev_sig % static_cast<uint64_t>(win_ring));

                            const uint64_t ack_before = next_ack;
                            if (!is_final_out) {
                                next_ack += 1;
                            }
                            const size_t write_vslot = static_cast<size_t>(next_ack % static_cast<uint64_t>(win_ring));

                            if (wg_warp == kTmaLoadWarp) {
                                const uint8_t* src_peer = nullptr;
                                if (has_peer_in) {
                                    if (lane_id == 0) {
                                        rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                            data_sig_ld, prev_sig, rank, nvl_prev, cuda_device_id, "_wk", k,
                                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                                    }
                                    src_peer = my_wg_nvl_base + read_vslot * eff_slot_bytes;
                                }
                                tma_load_step(seg_u_off, wrank, src_peer, seg_units, has_peer_in, is_pure_copy);
                            } else if (wg_warp == kTmaStoreWarp) {
                                uint8_t* dst_seg = dst_out_seg;
                                if (!is_final_out) {
                                    if (lane_id == 0 && ack_before >= static_cast<uint64_t>(win_ring)) {
                                        rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                            ack_sig_ld, ack_before - static_cast<uint64_t>(win_ring) + 1ULL,
                                            rank, nvl_next, cuda_device_id, "_wk_ack", k,
                                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                                    }
                                    dst_seg = peer_wg_nvl_base + write_vslot * eff_slot_bytes;
                                }
                                tma_store_step(dst_seg, seg_units, is_final_out, false);
                                if (lane_id == 0) {
                                    if (!is_final_out) {
                                        st_release_sys_global(data_sig_st, next_ack);
                                    }
                                    if (has_peer_in) {
                                        st_release_sys_global(ack_sig_st, prev_sig);
                                    }
                                }
                            } else {
                                tma_compute_step(seg_units, has_peer_in, is_final_out, is_pure_copy);
                            }
                        }

                        wrank = ccw
                                    ? (wrank == kNumLocalRanks - 1 ? 0 : (wrank + 1))
                                    : (wrank == 0 ? (kNumLocalRanks - 1) : (wrank - 1));
                    }
                }
            } else {
                for (size_t s = static_cast<size_t>(wg); s < mode2_seg_batch; s += static_cast<size_t>(kTmaWG)) {
                    ++my_segs;
                    const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                    const size_t seg_units = (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                    uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                    int wrank = wrank_init;
                    for (int _w = 0; _w < kNumLocalRanks; ++_w) {
                        const bool has_peer_in = (_w != 0);
                        const bool is_final_out = (_w == kNumLocalRanks - 1);
                        const bool is_pure_copy = (!has_peer_in) && kPureCopyStep0;

                        if (has_peer_in) {
                            prev_sig += 1;
                        }
                        const int read_slot = static_cast<int>(prev_sig % kSafeNvlRing);

                        const uint64_t ack_before = next_ack;
                        if (!is_final_out) {
                            next_ack += 1;
                        }
                        const int write_slot = static_cast<int>(next_ack % kSafeNvlRing);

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
                                if (!is_final_out) {
                                    st_release_sys_global(data_sig_st, next_ack);
                                }
                                if (has_peer_in) {
                                    st_release_sys_global(ack_sig_st, prev_sig);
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
            }

            if (wg_warp == kTmaStoreWarp && lane_id == 0 && my_segs > 0) {
                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                    ack_sig_ld, next_ack, rank, nvl_next, cuda_device_id, "_w_fin", 0,
                    devComm, local_rank, node_id, arrival_sig_base, round_n);
            }

            __syncthreads();
            if (wg_tid == 0 && my_segs > 0) {
                st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                             gstart + static_cast<uint64_t>(my_segs));
            }
        }
    }
    // =========================================================================
    // Mode 3: Pure-Inter RDMA (num_nodes > 1, Nlr == 1)
    //   - kRdmaDirect: 1-Hop Direct-Push (N-1 parallel gin.put + Streaming OOO / 1-pass reduce)
    //   - Ring-TMA: Bidirectional Pipelined RDMA Ring with Split TX/RX GIN & adaptive sub-slot
    // =========================================================================
    else if constexpr (kNumNodes > 1 && kNumLocalRanks == 1) {
        ncclGin gin_tx = rs_make_gin_split<kGinOpt, kGinSplitCtx>(devComm, sm_id, false);
        ncclGin gin_rx = rs_make_gin_split<kGinOpt, kGinSplitCtx>(devComm, sm_id, true);
        ncclTeam world = ncclTeamWorld(devComm);

        constexpr size_t kWgStride = kUseWG ? static_cast<size_t>(kWG) : 1ULL;
        constexpr size_t kSmHalfBytes = kWgStride * static_cast<size_t>(kSafeRdmaRing) * kSlotBytes;

        if constexpr (kRdmaDirect) {
            static_assert(!kRdmaDirect || (kNumNodes > 1 && kNumLocalRanks == 1 && kNumNodes <= 16 && kTmaWG == 1),
                          "RS 1-Hop Direct-Push RDMA requires pure RDMA with N <= 16 and kTmaWG == 1");
            constexpr int kDirPeers = (kNumNodes > 1) ? (kNumNodes - 1) : 1;
            const uint32_t dir_data_sig_idx =
                static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) + static_cast<uint32_t>((alloc_sms * kWG + sm_id) * 2);
            const uint32_t dir_ack_sig_idx =
                static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) + static_cast<uint32_t>((alloc_sms * kWG + sm_id) * 2 + 1);
            const uint32_t dir_ooo_base =
                static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) +
                static_cast<uint32_t>(alloc_sms * (kWG + 1) * 2 + sm_id * kNumNodes);
            const uint32_t dir_ooo_ack_idx = dir_ooo_base + static_cast<uint32_t>(kDirPeers);
            const uint32_t eff_ack_sig_idx = kRdmaOoo ? dir_ooo_ack_idx : dir_ack_sig_idx;
            uint64_t* dir_step_ptr = reinterpret_cast<uint64_t*>(
                reinterpret_cast<uint8_t*>(gmem_barrier) + kRsRdmaDirectSigOffset) +
                (kRdmaOoo ? (alloc_sms + sm_id) : sm_id);
            uint64_t* dir_layout_ptr = reinterpret_cast<uint64_t*>(
                reinterpret_cast<uint8_t*>(gmem_barrier) + kRsRdmaDirectSigOffset) +
                (kRdmaOoo ? (4 * alloc_sms + sm_id) : (3 * alloc_sms + sm_id));
            const uint64_t init_dir_step = __ldg(dir_step_ptr);

            const size_t sm_send_base_off = static_cast<size_t>(sm_id) * kSmHalfBytes;
            const size_t sm_recv_base_off = static_cast<size_t>(alloc_sms + sm_id) * kSmHalfBytes;
            auto* gin_win_u8 = reinterpret_cast<uint8_t*>(gin_win_ptr);

            const size_t sm_wire_bytes = sm_units * kWireUnitBytes;
            const size_t padded_sm_bytes = align_up<size_t>(sm_wire_bytes, 16ULL);
            size_t dir_ring = 1ULL;
            size_t dir_seg_units = sm_units;
            size_t peer_stride_bytes = padded_sm_bytes;
            if (static_cast<size_t>(kDirPeers) * padded_sm_bytes > kSmHalfBytes) {
                dir_ring = (kSmHalfBytes >= 2ULL * static_cast<size_t>(kDirPeers) * static_cast<size_t>(kChunkBytes))
                               ? 2ULL
                               : 1ULL;
                const size_t max_peer_bytes =
                    (kSmHalfBytes / (dir_ring * static_cast<size_t>(kDirPeers))) &
                    ~(static_cast<size_t>(kChunkBytes) - 1ULL);
                dir_seg_units = max_peer_bytes / kWireUnitBytes;
                peer_stride_bytes = dir_seg_units * kWireUnitBytes;
            }
            const size_t ring_stride_bytes = static_cast<size_t>(kDirPeers) * peer_stride_bytes;
            const size_t num_segs = (sm_units > 0 && dir_seg_units > 0)
                                        ? ceil_div<size_t>(sm_units, dir_seg_units)
                                        : 0ULL;
            const uint64_t cur_layout =
                (static_cast<uint64_t>(peer_stride_bytes) << 4u) | static_cast<uint64_t>(dir_ring);
            const uint64_t prev_layout = __ldg(dir_layout_ptr);
            if (prev_layout != 0ULL && prev_layout != cur_layout && init_dir_step > 0ULL) {
                if (threadIdx.x == 0) {
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_rx, eff_ack_sig_idx, init_dir_step * static_cast<uint64_t>(kDirPeers),
                        rank, rank, cuda_device_id, "rdir_lchg", 0,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
                __syncthreads();
            }

            // Overlapped TMA staging helper for Phase 1: overlaps peer p+1 chunk 0 TMA store
            // with wait_group<1> drain + gin_tx.put of peer p (eliminates inter-peer drain bubble).
            auto stage_and_put_all_peers = [&](size_t rslot, size_t seg_units, size_t seg_wire_bytes) {
                const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
                if (num_chunks == 0) return;
                if (lane_id == 0) {
                    constexpr uint32_t kOvWait = (kStages >= 4) ? 2u : 1u;
                    uint32_t released_iter = store_iter;
                    bool pre_issued = false;
                    for (int p = 0; p < kDirPeers; ++p) {
                        const int dst_peer = (rank + 1 + ((p + sm_id) % kDirPeers)) % kNumNodes;
                        const int sender_slot_at_dst = (rank < dst_peer) ? rank : (rank - 1);
                        const size_t my_send_off =
                            sm_send_base_off + rslot * ring_stride_bytes + static_cast<size_t>(p) * peer_stride_bytes;
                        const size_t peer_recv_off =
                            sm_recv_base_off + rslot * ring_stride_bytes +
                            static_cast<size_t>(sender_slot_at_dst) * peer_stride_bytes;
                        uint8_t* dst_seg_p = gin_win_u8 + my_send_off;
                        const uint32_t c_start = pre_issued ? 1u : 0u;
                        for (uint32_t c = c_start; c < num_chunks; ++c) {
                            const uint32_t iter = store_iter + c;
                            const uint32_t stage = iter % static_cast<uint32_t>(kStages);
                            const uint32_t cphase = (iter / static_cast<uint32_t>(kStages)) & 1u;
                            const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                            const size_t c_units =
                                (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
                            const int store_bytes = static_cast<int>(c_units * kWireUnitBytes);
                            mbarrier_wait_parity(&mbar->computed[stage], cphase);
                            const uint8_t* smem_peer_slot = smem_peer_base + static_cast<size_t>(stage) * kWireChunkStride;
                            tma_store_1d<true>(smem_peer_slot, dst_seg_p + c_u_off * kWireUnitBytes, store_bytes,
                                               /*evict_first=*/false);
                            tma_store_wait<static_cast<int>(kOvWait)>();
                            while (released_iter + kOvWait <= iter) {
                                mbarrier_arrive(&mbar->empty[released_iter % static_cast<uint32_t>(kStages)]);
                                ++released_iter;
                            }
                        }
                        const uint32_t peer_end_iter = store_iter + num_chunks;
                        if constexpr (kStages >= 3) {
                            if (p + 1 < kDirPeers) {
                                const size_t next_send_off = sm_send_base_off + rslot * ring_stride_bytes +
                                                             static_cast<size_t>(p + 1) * peer_stride_bytes;
                                const uint32_t next_stage = peer_end_iter % static_cast<uint32_t>(kStages);
                                const uint32_t next_cphase = (peer_end_iter / static_cast<uint32_t>(kStages)) & 1u;
                                const size_t c0_units = (seg_units < kChunkUnits) ? seg_units : kChunkUnits;
                                const int c0_bytes = static_cast<int>(c0_units * kWireUnitBytes);
                                mbarrier_wait_parity(&mbar->computed[next_stage], next_cphase);
                                const uint8_t* smem_next =
                                    smem_peer_base + static_cast<size_t>(next_stage) * kWireChunkStride;
                                tma_store_1d<true>(smem_next, gin_win_u8 + next_send_off, c0_bytes,
                                                   /*evict_first=*/false);
                                tma_store_wait_complete<1>();
                                while (released_iter < peer_end_iter) {
                                    mbarrier_arrive(&mbar->empty[released_iter % static_cast<uint32_t>(kStages)]);
                                    ++released_iter;
                                }
                                asm volatile("fence.proxy.async.global;" ::: "memory");
                                pre_issued = true;
                            } else {
                                tma_store_wait_complete<0>();
                                while (released_iter < peer_end_iter) {
                                    mbarrier_arrive(&mbar->empty[released_iter % static_cast<uint32_t>(kStages)]);
                                    ++released_iter;
                                }
                                asm volatile("fence.proxy.async.global;" ::: "memory");
                                pre_issued = false;
                            }
                        } else {
                            tma_store_wait_complete<0>();
                            while (released_iter < peer_end_iter) {
                                mbarrier_arrive(&mbar->empty[released_iter % static_cast<uint32_t>(kStages)]);
                                ++released_iter;
                            }
                            asm volatile("fence.proxy.async.global;" ::: "memory");
                        }
                        store_iter = peer_end_iter;
                        const uint32_t sig_id =
                            kRdmaOoo ? (dir_ooo_base + static_cast<uint32_t>(sender_slot_at_dst)) : dir_data_sig_idx;
                        if constexpr (kRdmaOoo) {
                            if constexpr (!kGinSplitCtx) rs_gin_lock(&s_gin_lock);
                            gin_tx.put(world, dst_peer, gin_win, peer_recv_off, gin_win, my_send_off,
                                       seg_wire_bytes, ncclGin_SignalInc{sig_id},
                                       ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                       cuda::thread_scope_device, cuda::thread_scope_system,
                                       kGinOptFlags);
                            if constexpr (!kGinSplitCtx) rs_gin_unlock(&s_gin_lock);
                        } else {
                            gin_tx.put(world, dst_peer, gin_win, peer_recv_off, gin_win, my_send_off,
                                       seg_wire_bytes, ncclGin_SignalInc{sig_id},
                                       ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                       cuda::thread_scope_device, cuda::thread_scope_system,
                                       kGinOptFlags);
                        }
                    }
                } else {
                    store_iter += static_cast<uint32_t>(kDirPeers) * num_chunks;
                }
            };

            auto init_local_ooo_acc = [&](size_t seg_u_off, size_t seg_units, uint8_t* dst_acc) {
                if constexpr (kSingleTensor) {
                    const uint8_t* src_in =
                        in_base + static_cast<size_t>(rank) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                    rs_rdma_ooo_init_slice<kInIsBF16, kWireBF16, kMul>(
                        src_in, dst_acc, seg_units * kUnitElems, comp_tid, extra_mul);
                } else {
                    int t = find_rs_tensor(seg_u_off);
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
                            + static_cast<size_t>(rank) * s_rank_stride_bytes[t]
                            + (cur - t_lb) * kInUnitBytes;
                        rs_rdma_ooo_init_slice<kInIsBF16, kWireBF16, kMul>(
                            src_in, dst_acc + dst_off, sub_u * kUnitElems, comp_tid, extra_mul);
                        cur += sub_u;
                        dst_off += sub_u * kWireUnitBytes;
                        rem -= sub_u;
                    }
                }
            };

            auto init_fp32_to_bf16_first_ooo = [&](size_t seg_u_off, size_t seg_units, uint8_t* peer_acc,
                                                   uint8_t* dst_out_seg, bool is_last) {
                if constexpr (kSingleTensor) {
                    const uint8_t* src_in =
                        in_base + static_cast<size_t>(rank) * in_rank_stride_bytes + seg_u_off * kInUnitBytes;
                    rs_rdma_ooo_fp32_to_bf16_first_slice<kMul, kNeedFinalScale>(
                        src_in, peer_acc, dst_out_seg, seg_units * kUnitElems, is_last, comp_tid, extra_mul,
                        post_scale);
                } else {
                    int t = find_rs_tensor(seg_u_off);
                    size_t cur = seg_u_off;
                    size_t wire_off = 0;
                    size_t out_off = 0;
                    size_t rem = seg_units;
                    while (rem > 0) {
                        while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                            ++t;
                        }
                        const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                        const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                        const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t])
                            + static_cast<size_t>(rank) * s_rank_stride_bytes[t]
                            + (cur - t_lb) * kInUnitBytes;
                        rs_rdma_ooo_fp32_to_bf16_first_slice<kMul, kNeedFinalScale>(
                            src_in, peer_acc + wire_off, dst_out_seg + out_off, sub_u * kUnitElems, is_last,
                            comp_tid, extra_mul, post_scale);
                        cur += sub_u;
                        wire_off += sub_u * kWireUnitBytes;
                        out_off += sub_u * (kUnitElems * kOutElemBytes);
                        rem -= sub_u;
                    }
                }
            };

            for (size_t seg = 0; seg < num_segs; ++seg) {
                const uint64_t gstep = init_dir_step + static_cast<uint64_t>(seg);
                const uint64_t ep = gstep + 1ULL;
                const size_t rslot = static_cast<size_t>(gstep % static_cast<uint64_t>(dir_ring));
                const size_t seg_u_off = sm_u_start + seg * dir_seg_units;
                const size_t seg_units =
                    (sm_u_end - seg_u_off) < dir_seg_units ? (sm_u_end - seg_u_off) : dir_seg_units;
                const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                if (wg_warp == kTmaStoreWarp && lane_id == 0 && gstep >= static_cast<uint64_t>(dir_ring)) {
                    const uint64_t need_ack =
                        (gstep + 1ULL - static_cast<uint64_t>(dir_ring)) * static_cast<uint64_t>(kDirPeers);
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_rx, eff_ack_sig_idx, need_ack, rank, rank, cuda_device_id, "rdir_ack", 0,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }

                // Phase 1: stage & fire N-1 parallel gin.puts with overlapped TMA staging
                if (wg_warp == kTmaLoadWarp) {
                    for (int p = 0; p < kDirPeers; ++p) {
                        const int dst_peer = (rank + 1 + ((p + sm_id) % kDirPeers)) % kNumNodes;
                        tma_load_step(seg_u_off, dst_peer, nullptr, seg_units, false, kPureCopyStep0);
                    }
                } else if (wg_warp == kTmaStoreWarp) {
                    stage_and_put_all_peers(rslot, seg_units, seg_wire_bytes);
                } else {
                    for (int p = 0; p < kDirPeers; ++p) {
                        tma_compute_step(seg_units, false, false, kPureCopyStep0);
                    }
                }

                if constexpr (kRdmaOoo) {
                    // Phase 2 (Streaming OOO): Compute warps initialize local acc immediately
                    // (at T=0 when kPureCopyStep0!), poll remaining_mask, and reduce each peer
                    // as soon as its per-peer GIN signal arrives, then fire ACKs on gin_rx.
                    if (wg_warp >= kTmaComputeWarpBase) {
                        constexpr bool kOutSameAsWire = (kOutElemBytes == kWireElemBytes);
                        uint8_t* g_recv_base = gin_win_u8 + sm_recv_base_off + rslot * ring_stride_bytes;
                        if constexpr (kOutSameAsWire) {
                            init_local_ooo_acc(seg_u_off, seg_units, dst_out_seg);
                        }
                        uint32_t remaining_mask = (1u << kDirPeers) - 1u;
                        uint8_t* fp32_acc_buf = nullptr;
                        int arrived_cnt = 0;
                        while (remaining_mask != 0u) {
                            if (comp_tid == 0) {
                                int found = -1;
                                const uint64_t wait_start = clock64();
                                while (found < 0) {
                                    uint32_t scan = remaining_mask;
                                    while (scan != 0u) {
                                        const int p_slot = __ffs(static_cast<int>(scan)) - 1;
                                        if (gin_tx.readSignal(dir_ooo_base + static_cast<uint32_t>(p_slot)) >= ep) {
                                            found = p_slot;
                                            break;
                                        }
                                        scan &= (scan - 1u);
                                    }
                                    if (found >= 0) break;
                                    if ((clock64() - wait_start) > NUM_TIMEOUT_CYCLES) {
                                        printf("[PACE-RS-HANG] rank=%d sm=%d dev=%d rdir_ooo ep=%llu mask=0x%x\n",
                                               rank, sm_id, cuda_device_id,
                                               static_cast<unsigned long long>(ep), remaining_mask);
                                        __trap();
                                    }
                                }
                                s_ooo_arrived_p = found;
                            }
                            rs_tma_comp_sync(comp_bar_id);
                            const int p_slot = s_ooo_arrived_p;
                            const bool is_last = (remaining_mask == (1u << p_slot));
                            uint8_t* peer_buf = g_recv_base + static_cast<size_t>(p_slot) * peer_stride_bytes;
                            if constexpr (kOutSameAsWire) {
                                rs_rdma_ooo_accum_peer<kWireBF16, kOutIsBF16, kNeedFinalScale>(
                                    dst_out_seg, peer_buf, dst_out_seg, seg_units * kUnitElems, is_last,
                                    comp_tid, post_scale);
                            } else {
                                if (arrived_cnt == 0) {
                                    fp32_acc_buf = peer_buf;
                                    init_fp32_to_bf16_first_ooo(seg_u_off, seg_units, fp32_acc_buf, dst_out_seg,
                                                                is_last);
                                } else {
                                    rs_rdma_ooo_accum_peer<false, true, kNeedFinalScale>(
                                        fp32_acc_buf, peer_buf, dst_out_seg, seg_units * kUnitElems, is_last,
                                        comp_tid, post_scale);
                                }
                            }
                            remaining_mask &= ~(1u << p_slot);
                            ++arrived_cnt;
                            rs_tma_comp_sync(comp_bar_id);
                        }
                        if (comp_tid == 0) {
                            if constexpr (!kGinSplitCtx) rs_gin_lock(&s_gin_lock);
                            for (int p = 0; p < kDirPeers; ++p) {
                                const int peer = (rank + 1 + ((p + sm_id) % kDirPeers)) % kNumNodes;
                                gin_rx.signal(world, peer, ncclGin_SignalInc{dir_ooo_ack_idx},
                                              ncclCoopThread{}, ncclGin_None{},
                                              cuda::thread_scope_system, cuda::thread_scope_device,
                                              kGinOptFlags);
                            }
                            if constexpr (!kGinSplitCtx) rs_gin_unlock(&s_gin_lock);
                        }
                    }
                } else {
                    // Phase 2 (Legacy wait-all): overlap local in_buf[rank] TMA load with 1-RTT wait,
                    // then 1-pass N-way reduce -> out_buf
                    if (wg_warp == kTmaLoadWarp) {
                        tma_load_step(seg_u_off, rank, nullptr, seg_units, false, false);
                    } else if (wg_warp == kTmaStoreWarp) {
                        tma_store_step(dst_out_seg, seg_units, /*is_final_out=*/true, false);
                        if (lane_id == 0) {
                            for (int p = 0; p < kDirPeers; ++p) {
                                const int peer = (rank + 1 + ((p + sm_id) % kDirPeers)) % kNumNodes;
                                gin_rx.signal(world, peer, ncclGin_SignalInc{dir_ack_sig_idx},
                                              ncclCoopThread{}, ncclGin_None{},
                                              cuda::thread_scope_system, cuda::thread_scope_device,
                                              kGinOptFlags);
                            }
                        }
                    } else {
                        if (comp_tid == 0) {
                            rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                gin_tx, dir_data_sig_idx, ep * static_cast<uint64_t>(kDirPeers),
                                rank, rank, cuda_device_id, "rdir_data", 0,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        rs_tma_comp_sync(comp_bar_id);
                        const uint8_t* g_recv_base = gin_win_u8 + sm_recv_base_off + rslot * ring_stride_bytes;
                        tma_compute_step_nway(seg_units, g_recv_base, peer_stride_bytes);
                    }
                }
            }

            __syncthreads();
            if (threadIdx.x == 0 && num_segs > 0) {
                if constexpr (!kRdmaNoExitAck) {
                    const uint64_t final_ack =
                        (init_dir_step + static_cast<uint64_t>(num_segs)) * static_cast<uint64_t>(kDirPeers);
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_rx, eff_ack_sig_idx, final_ack, rank, rank, cuda_device_id, "rdir_fin", 0,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
                st_na_global(dir_step_ptr, init_dir_step + static_cast<uint64_t>(num_segs));
                st_na_global(dir_layout_ptr, cur_layout);
            }
            __syncthreads();
        } else {
            const uint64_t gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));
            const bool ccw = (num_sms >= 2) && (kNumRanks >= 2) && ((sm_id & 1) != 0);
            const int rdma_next = ccw
                                      ? (rank == 0 ? (kNumRanks - 1) : (rank - 1))
                                      : (rank == kNumRanks - 1 ? 0 : (rank + 1));
            const int rdma_prev = ccw
                                      ? (rank == kNumRanks - 1 ? 0 : (rank + 1))
                                      : (rank == 0 ? (kNumRanks - 1) : (rank - 1));
            const uint32_t data_sig_idx = rs_inter_data_sig_idx<kWG>(sm_id, wg);
            const uint32_t ack_sig_idx = rs_inter_ack_sig_idx<kWG>(sm_id, wg);

            constexpr size_t kTargetSegs =
                (kRdmaOpt == 0)
                    ? static_cast<size_t>((kTmaWG > 1) ? (2 * kTmaWG) : 2)
                    : ((kRdmaOpt == 2) ? 8ULL : 4ULL);
            constexpr size_t kRdmaMinBytes = (kRdmaOpt >= 2) ? 32768ULL : 65536ULL;
            constexpr int kEffRdmaSubKb = (kRdmaSubKb > 0) ? kRdmaSubKb : kRingSubKb;
            constexpr size_t kMaxRdmaSlotBytes = (kTmaWG == 1) ? (kWgStride * kSlotBytes) : kSlotBytes;
            constexpr size_t kAutoMaxRdmaBytes =
                (kTmaWG == 1 && kRdmaOpt >= 1)
                    ? ((524288ULL < kMaxRdmaSlotBytes) ? 524288ULL : kMaxRdmaSlotBytes)
                    : kSlotBytes;
            constexpr size_t kAvailSlotUnits =
                ((kEffRdmaSubKb > 0) ? kMaxRdmaSlotBytes : kAutoMaxRdmaBytes) / kWireUnitBytes;
            const size_t total_in_bytes = total_units * kInUnitBytes * static_cast<size_t>(kNumRanks);
            const size_t rdma_cap_bytes =
                (kEffRdmaSubKb == 0 && kRdmaOpt >= 1)
                    ? ((total_in_bytes <= 96ULL * 1024ULL * 1024ULL) ? 131072ULL : 524288ULL)
                    : 0ULL;
            const size_t eff_slot_units = rs_tma_select_eff_slot_units(
                sm_units, kAvailSlotUnits, kChunkUnits, kWireUnitBytes, kTargetSegs,
                kRdmaMinBytes, rdma_cap_bytes, kEffRdmaSubKb);
            const size_t eff_rdma_slot_bytes = eff_slot_units * kWireUnitBytes;
            const bool use_wide_rdma_slot = (kTmaWG == 1) && (eff_slot_units > kSlotUnits);
            const size_t lead_raw_units =
                (kRdmaLeadKb > 0 && kTmaWG == 1 && total_in_bytes >= 32ULL * 1024ULL * 1024ULL)
                    ? align_up<size_t>(
                          ceil_div<size_t>(static_cast<size_t>(kRdmaLeadKb) * 1024ULL, kWireUnitBytes),
                          kChunkUnits)
                    : 0ULL;
            const size_t lead_units =
                (lead_raw_units > 0ULL && lead_raw_units < eff_slot_units && sm_units > lead_raw_units)
                    ? lead_raw_units
                    : 0ULL;
            const size_t mode3_seg_batch =
                (sm_units == 0)
                    ? 0ULL
                    : ((lead_units > 0ULL)
                           ? (1ULL + ceil_div<size_t>(sm_units - lead_units, eff_slot_units))
                           : ceil_div<size_t>(sm_units, eff_slot_units));

            const size_t my_segs = (static_cast<size_t>(wg) < mode3_seg_batch)
                                       ? ((mode3_seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kTmaWG) - 1) /
                                          static_cast<size_t>(kTmaWG))
                                       : 0ULL;

            auto mode3_send_off = [&](int slot) -> size_t {
                if (use_wide_rdma_slot) {
                    return static_cast<size_t>(sm_id) * kSmHalfBytes +
                           static_cast<size_t>(slot) * eff_rdma_slot_bytes;
                }
                return rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                    alloc_sms, sm_id, wg, slot);
            };
            auto mode3_recv_off = [&](int slot) -> size_t {
                if (use_wide_rdma_slot) {
                    return static_cast<size_t>(alloc_sms + sm_id) * kSmHalfBytes +
                           static_cast<size_t>(slot) * eff_rdma_slot_bytes;
                }
                return rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                    alloc_sms, sm_id, wg, slot);
            };

            uint64_t* layout_ptr =
                rs_ring_layout_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg);
            const uint64_t cur_layout =
                (static_cast<uint64_t>(eff_rdma_slot_bytes) << 2u) | static_cast<uint64_t>(kTmaWG);
            const uint64_t prev_layout = __ldg(layout_ptr);
            if (prev_layout != 0ULL && prev_layout != cur_layout) {
                if (wg_tid == 0 && gstart > 0ULL) {
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_rx, ack_sig_idx, gstart * static_cast<uint64_t>(kNumNodes - 1),
                        rank, rdma_next, cuda_device_id, "_w_lchg", 0,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
                __syncthreads();
            }

            if constexpr (kRdmaTmaRingGinPwActive) {
                if (wg_warp == kTmaGinPostWarp) {
                    if (lane_id == 0) {
                        uint32_t q_tail = 0u;
                        for (;;) {
                            const RsGinRingTask t = rs_gin_ring_pop(&s_ring_gin_q[0], q_tail);
                            if (t.flags & kRsGinFlagQuit) {
                                break;
                            }
                            if (t.flags & kRsGinFlagPut) {
                                gin_tx.put(world, rdma_next, gin_win, static_cast<size_t>(t.dst_off),
                                           gin_win, static_cast<size_t>(t.src_off),
                                           static_cast<size_t>(t.nbytes), ncclGin_SignalInc{data_sig_idx},
                                           ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                           cuda::thread_scope_device, cuda::thread_scope_system,
                                           kGinOptFlags);
                            }
                            if (t.flags & kRsGinFlagAck) {
                                gin_rx.signal(world, rdma_prev, ncclGin_SignalInc{ack_sig_idx},
                                              ncclCoopThread{}, ncclGin_None{},
                                              cuda::thread_scope_system, cuda::thread_scope_device,
                                              kGinOptFlags);
                            }
                        }
                    }
                } else {
                    uint32_t q_head = 0u;
                    rs_for_each_sn<kNumNodes, kRdmaRing, (kRdmaOpt >= 1)>(
                        gstart, my_segs,
                        [&](size_t s_idx, int _w, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                            const size_t s = static_cast<size_t>(wg) + s_idx * static_cast<size_t>(kTmaWG);
                            const size_t seg_u_off =
                                (lead_units > 0ULL)
                                    ? ((s == 0ULL) ? sm_u_start : (sm_u_start + lead_units + (s - 1ULL) * eff_slot_units))
                                    : (sm_u_start + s * eff_slot_units);
                            const size_t seg_cap = (lead_units > 0ULL && s == 0ULL) ? lead_units : eff_slot_units;
                            const size_t seg_units = (sm_u_end - seg_u_off) < seg_cap ? (sm_u_end - seg_u_off) : seg_cap;
                            const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                            uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                            const bool has_peer_in = (_w != 0);
                            const bool is_final_out = (_w == kNumRanks - 1);
                            const bool is_pure_copy = (!has_peer_in) && kPureCopyStep0;

                            const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                            const int read_slot = static_cast<int>(rdma_recv_sig % kSafeRdmaRing);

                            const uint64_t ack_before = rdma_push_seq;
                            const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                            const int write_slot = static_cast<int>(rdma_put_sig % kSafeRdmaRing);

                            const int wrank = ccw
                                                  ? ((rank + 1 + _w) % kNumRanks)
                                                  : ((rank - 1 - _w + 2 * kNumRanks) % kNumRanks);

                            auto* gin_win_u8 = reinterpret_cast<uint8_t*>(gin_win_ptr);
                            if (wg_warp == kTmaLoadWarp) {
                                const uint8_t* src_peer = nullptr;
                                if (has_peer_in) {
                                    if (lane_id == 0) {
                                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                            gin_tx, data_sig_idx, rdma_recv_sig, rank, rdma_prev, cuda_device_id, "_w", _w,
                                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                                    }
                                    src_peer = gin_win_u8 + mode3_recv_off(read_slot);
                                }
                                tma_load_step(seg_u_off, wrank, src_peer, seg_units, has_peer_in, is_pure_copy);
                            } else if (wg_warp == kTmaStoreWarp) {
                                uint8_t* dst_seg = dst_out_seg;
                                if (!is_final_out) {
                                    if (lane_id == 0 && ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                            gin_rx, ack_sig_idx, ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                                            rank, rdma_next, cuda_device_id, "_w_ack", _w,
                                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                                    }
                                    dst_seg = gin_win_u8 + mode3_send_off(write_slot);
                                }
                                tma_store_step(dst_seg, seg_units, is_final_out, false);
                                if (lane_id == 0 && (!is_final_out || has_peer_in)) {
                                    const uint32_t flags =
                                        ((!is_final_out) ? kRsGinFlagPut : 0u) |
                                        (has_peer_in ? kRsGinFlagAck : 0u);
                                    const uint64_t dst_off =
                                        (!is_final_out) ? static_cast<uint64_t>(mode3_recv_off(write_slot)) : 0ULL;
                                    const uint64_t src_off =
                                        (!is_final_out) ? static_cast<uint64_t>(mode3_send_off(write_slot)) : 0ULL;
                                    rs_gin_ring_push(&s_ring_gin_q[0], q_head, dst_off, src_off,
                                                     static_cast<uint32_t>(seg_wire_bytes), flags);
                                }
                            } else {
                                tma_compute_step(seg_units, has_peer_in, is_final_out, is_pure_copy);
                            }
                        });
                    if (wg_warp == kTmaStoreWarp && lane_id == 0) {
                        rs_gin_ring_push(&s_ring_gin_q[0], q_head, 0ULL, 0ULL, 0u, kRsGinFlagQuit);
                    }
                }
            } else {
                rs_for_each_sn<kNumNodes, kRdmaRing, (kRdmaOpt >= 1)>(
                    gstart, my_segs,
                    [&](size_t s_idx, int _w, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                        const size_t s = static_cast<size_t>(wg) + s_idx * static_cast<size_t>(kTmaWG);
                        const size_t seg_u_off =
                            (lead_units > 0ULL)
                                ? ((s == 0ULL) ? sm_u_start : (sm_u_start + lead_units + (s - 1ULL) * eff_slot_units))
                                : (sm_u_start + s * eff_slot_units);
                        const size_t seg_cap = (lead_units > 0ULL && s == 0ULL) ? lead_units : eff_slot_units;
                        const size_t seg_units = (sm_u_end - seg_u_off) < seg_cap ? (sm_u_end - seg_u_off) : seg_cap;
                        const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                        uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                        const bool has_peer_in = (_w != 0);
                        const bool is_final_out = (_w == kNumRanks - 1);
                        const bool is_pure_copy = (!has_peer_in) && kPureCopyStep0;

                        const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                        const int read_slot = static_cast<int>(rdma_recv_sig % kSafeRdmaRing);

                        const uint64_t ack_before = rdma_push_seq;
                        const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                        const int write_slot = static_cast<int>(rdma_put_sig % kSafeRdmaRing);

                        const int wrank = ccw
                                              ? ((rank + 1 + _w) % kNumRanks)
                                              : ((rank - 1 - _w + 2 * kNumRanks) % kNumRanks);

                        auto* gin_win_u8 = reinterpret_cast<uint8_t*>(gin_win_ptr);
                        if (wg_warp == kTmaLoadWarp) {
                            const uint8_t* src_peer = nullptr;
                            if (has_peer_in) {
                                if (lane_id == 0) {
                                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                        gin_tx, data_sig_idx, rdma_recv_sig, rank, rdma_prev, cuda_device_id, "_w", _w,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                src_peer = gin_win_u8 + mode3_recv_off(read_slot);
                            }
                            tma_load_step(seg_u_off, wrank, src_peer, seg_units, has_peer_in, is_pure_copy);
                        } else if (wg_warp == kTmaStoreWarp) {
                            uint8_t* dst_seg = dst_out_seg;
                            if (!is_final_out) {
                                if (lane_id == 0 && ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                        gin_rx, ack_sig_idx, ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                                        rank, rdma_next, cuda_device_id, "_w_ack", _w,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                dst_seg = gin_win_u8 + mode3_send_off(write_slot);
                            }
                            tma_store_step(dst_seg, seg_units, is_final_out, !is_final_out);
                            if (lane_id == 0 && (!is_final_out || has_peer_in)) {
                                rs_gin_lock_opt<kGinOpt, (kTmaWG > 1)>(&s_gin_lock);
                                if (!is_final_out) {
                                    const size_t dst_off = mode3_recv_off(write_slot);
                                    const size_t src_off = mode3_send_off(write_slot);
                                    gin_tx.put(world, rdma_next, gin_win, dst_off, gin_win, src_off,
                                               seg_wire_bytes, ncclGin_SignalInc{data_sig_idx},
                                               ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                               cuda::thread_scope_system, cuda::thread_scope_system,
                                               kGinOptFlags);
                                }
                                if (has_peer_in) {
                                    gin_rx.signal(world, rdma_prev, ncclGin_SignalInc{ack_sig_idx},
                                                  ncclCoopThread{}, ncclGin_None{},
                                                  cuda::thread_scope_system, cuda::thread_scope_device,
                                                  kGinOptFlags);
                                }
                                rs_gin_unlock_opt<kGinOpt, (kTmaWG > 1)>(&s_gin_lock);
                            }
                        } else {
                            tma_compute_step(seg_units, has_peer_in, is_final_out, is_pure_copy);
                        }
                    });
            }

            if constexpr (!kRdmaNoExitAck) {
                if (wg_warp == kTmaStoreWarp && lane_id == 0 && my_segs > 0) {
                    const uint64_t final_rdma_ack =
                        (gstart + static_cast<uint64_t>(my_segs)) * static_cast<uint64_t>(kNumNodes - 1);
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin_rx, ack_sig_idx, final_rdma_ack, rank, rdma_next, cuda_device_id, "_w_fin", 0,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
            }

            __syncthreads();
            if (wg_tid == 0 && my_segs > 0) {
                st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                             gstart + static_cast<uint64_t>(my_segs));
                st_na_global(layout_ptr, cur_layout);
            }
        }
    }
    // =========================================================================
    // Mode 4: Mixed Outer Rail-Aligned RDMA Ring + Inner NVL (Direct-Push or Ring)
    // =========================================================================
    else if constexpr (kNumNodes > 1 && kNumLocalRanks > 1) {
        ncclGin gin = rs_make_gin<kGinOpt>(devComm, sm_id);
        ncclTeam world = ncclTeamWorld(devComm);

        const int rdma_next_node = (node_id == kNumNodes - 1) ? 0 : (node_id + 1);
        const int rdma_prev_node = (node_id == 0) ? (kNumNodes - 1) : (node_id - 1);
        const int rdma_next_peer = rdma_next_node * kNumLocalRanks + local_rank;
        const int rdma_prev_peer = rdma_prev_node * kNumLocalRanks + local_rank;

        const uint32_t rdma_data_sig_idx = rs_inter_data_sig_idx<kWG>(sm_id, wg);
        const uint32_t rdma_ack_sig_idx = rs_inter_ack_sig_idx<kWG>(sm_id, wg);

        if constexpr (kUseHypernodeDirect) {
            constexpr bool kNeedScratchAcc = (!kInIsBF16 && kOutIsBF16);
            constexpr int kDirectRing = (kNeedScratchAcc && kNvlRing > 1)
                                            ? (kNvlRing - 1)
                                            : (kNvlRing > 0 ? kNvlRing : 1);
            constexpr int kPeers = kNumLocalRanks - 1;
            constexpr int kLead = ((kDirectRing - 1) < kPeers) ? (kDirectRing - 1) : kPeers;
            static_assert(!(kUseHypernodeDirect && kNumNodes > 1 && kNumLocalRanks > 1) || kDirectRing >= 1,
                          "RS Multi-Node Hypernode Direct-Push requires kDirectRing >= 1");

            const size_t my_segs = (static_cast<size_t>(wg) < seg_batch)
                                       ? ((seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kTmaWG) - 1) /
                                          static_cast<size_t>(kTmaWG))
                                       : 0ULL;

            const uint64_t gstart = __ldg(
                rs_direct_gstart_ptr<kNumLocalRanks, kWG, kNvlRing>(
                    local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));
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
                    const int rdma_read_slot = static_cast<int>(rdma_recv_sig % kSafeRdmaRing);
                    const uint64_t rdma_ack_before = rdma_push_seq;
                    const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                    const int rdma_write_slot = static_cast<int>(rdma_put_sig % kSafeRdmaRing);

                    const int wnode = (node_id - 1 - _n + 2 * kNumNodes) % kNumNodes;
                    const int self_shard = wnode * kNumLocalRanks + local_rank;

                    uint8_t* rdma_send_seg = has_rdma_out
                                                 ? rs_rdma_send_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                                       gin_win_ptr, alloc_sms, sm_id, wg, rdma_write_slot)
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

                    if (has_rdma_in) {
                        if (wg_warp == kTmaLoadWarp) {
                            if (lane_id == 0) {
                                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                    gin, rdma_data_sig_idx, rdma_recv_sig, rank, rdma_prev_peer,
                                    cuda_device_id, "_n", _n,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            const uint8_t* src_rdma = rs_rdma_recv_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                gin_win_ptr, alloc_sms, sm_id, wg, rdma_read_slot);
                            tma_load_step(seg_u_off, self_shard, src_rdma, seg_units, true, false);
                        } else if (wg_warp == kTmaStoreWarp) {
                            ensure_rdma_send_ready();
                            tma_store_step(acc_seg, seg_units, false, false);
                            if (lane_id == 0) {
                                mbarrier_arrive(&mbar->acc_done);
                                rs_gin_lock_opt<kGinOpt, (kTmaWG > 1)>(&s_gin_lock);
                                gin.signal(world, rdma_prev_peer, ncclGin_SignalInc{rdma_ack_sig_idx});
                                rs_gin_unlock_opt<kGinOpt, (kTmaWG > 1)>(&s_gin_lock);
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
                                if (writes_rdma_now) {
                                    const size_t dst_off = rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                        alloc_sms, sm_id, wg, rdma_write_slot);
                                    const size_t src_off = rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                        alloc_sms, sm_id, wg, rdma_write_slot);
                                    rs_gin_lock_opt<kGinOpt, (kTmaWG > 1)>(&s_gin_lock);
                                    gin.put(world, rdma_next_peer, gin_win, dst_off, gin_win, src_off,
                                            seg_wire_bytes, ncclGin_SignalInc{rdma_data_sig_idx});
                                    rs_gin_unlock_opt<kGinOpt, (kTmaWG > 1)>(&s_gin_lock);
                                }
                                uint64_t* my_free_ptr = rs_direct_slot_free_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                    local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                                st_release_sys_global(my_free_ptr, ep);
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
                        local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                    gstart + static_cast<uint64_t>(my_segs));
            }
        } else {
            size_t eff_slot_units = kSlotUnits;
            if constexpr (kTmaOpt >= 1 || kRingSubKb > 0) {
                constexpr size_t kTargetSegs = static_cast<size_t>((kTmaWG > 1) ? (2 * kTmaWG) : 4);
                eff_slot_units = rs_tma_select_eff_slot_units(
                    sm_units, kSlotUnits, kChunkUnits, kWireUnitBytes, kTargetSegs,
                    /*min_bytes=*/65536ULL, /*cap_bytes=*/0ULL, kRingSubKb);
            }
            const size_t mode4_seg_batch = ceil_div<size_t>(sm_units, eff_slot_units);
            const size_t my_segs = (static_cast<size_t>(wg) < mode4_seg_batch)
                                       ? ((mode4_seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kTmaWG) - 1) /
                                          static_cast<size_t>(kTmaWG))
                                       : 0ULL;

            const uint64_t gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));

            const bool nvl_ccw = (num_sms >= 2) && ((sm_id & 1) != 0);
            const int nvl_next_local = nvl_ccw
                                           ? (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1))
                                           : (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1));
            const int nvl_prev_local = nvl_ccw
                                           ? (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1))
                                           : (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1));
            const int nvl_next_peer = node_id * kNumLocalRanks + nvl_next_local;
            const int nvl_prev_peer = node_id * kNumLocalRanks + nvl_prev_local;

            const uint64_t* nvl_data_sig_ld = rs_intra_data_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            const uint64_t* nvl_ack_sig_ld = rs_intra_ack_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg);
            uint64_t* nvl_data_sig_st = rs_intra_data_sig_ptr<kWG>(nvl_next_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            uint64_t* nvl_ack_sig_st = rs_intra_ack_sig_ptr<kWG>(nvl_prev_local, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg);

            uint64_t nvl_prev_sig = gstart * static_cast<uint64_t>(kNumNodes * (kNumLocalRanks - 1));
            uint64_t nvl_next_ack = gstart * static_cast<uint64_t>(kNumNodes * (kNumLocalRanks - 1));

            rs_for_each_sn<kNumNodes, kRdmaRing>(
                gstart, my_segs,
                [&](size_t s_idx, int _n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                    const size_t s = static_cast<size_t>(wg) + s_idx * static_cast<size_t>(kTmaWG);
                    const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                    const size_t seg_units = (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                    const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                    uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                    const bool has_rdma_in = (_n != 0);
                    const bool has_rdma_out = (_n != kNumNodes - 1);

                    const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                    const int rdma_read_slot = static_cast<int>(rdma_recv_sig % kSafeRdmaRing);

                    const uint64_t rdma_ack_before = rdma_push_seq;
                    const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                    const int rdma_write_slot = static_cast<int>(rdma_put_sig % kSafeRdmaRing);

                    const int wnode = (node_id - 1 - _n + 2 * kNumNodes) % kNumNodes;
                    int wlocal = nvl_ccw
                                     ? ((local_rank + kNumNodes - _n) % kNumLocalRanks)
                                     : ((local_rank - kNumNodes + _n + kNumRanks) % kNumLocalRanks);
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
                        const int nvl_read_slot = static_cast<int>(nvl_prev_sig % kSafeNvlRing);

                        const uint64_t nvl_ack_before = nvl_next_ack;
                        if (has_nvl_out) {
                            nvl_next_ack += 1;
                        }
                        const int nvl_write_slot = static_cast<int>(nvl_next_ack % kSafeNvlRing);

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
                                    gin_win_ptr, alloc_sms, sm_id, wg, rdma_read_slot);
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
                                    gin_win_ptr, alloc_sms, sm_id, wg, rdma_write_slot);
                            }

                            tma_store_step(dst_seg, seg_units, is_final_out, writes_rdma);

                            if (lane_id == 0) {
                                if (has_nvl_out) {
                                    st_release_sys_global(nvl_data_sig_st, nvl_next_ack);
                                } else if (writes_rdma) {
                                    const size_t dst_off = rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                        alloc_sms, sm_id, wg, rdma_write_slot);
                                    const size_t src_off = rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                        alloc_sms, sm_id, wg, rdma_write_slot);
                                    rs_gin_lock_opt<kGinOpt, (kTmaWG > 1)>(&s_gin_lock);
                                    gin.put(world, rdma_next_peer, gin_win, dst_off, gin_win, src_off,
                                            seg_wire_bytes, ncclGin_SignalInc{rdma_data_sig_idx});
                                    rs_gin_unlock_opt<kGinOpt, (kTmaWG > 1)>(&s_gin_lock);
                                }
                                if (has_nvl_in) {
                                    st_release_sys_global(nvl_ack_sig_st, nvl_prev_sig);
                                }
                                if (reads_rdma) {
                                    rs_gin_lock_opt<kGinOpt, (kTmaWG > 1)>(&s_gin_lock);
                                    gin.signal(world, rdma_prev_peer, ncclGin_SignalInc{rdma_ack_sig_idx});
                                    rs_gin_unlock_opt<kGinOpt, (kTmaWG > 1)>(&s_gin_lock);
                                }
                            }
                        } else {
                            tma_compute_step(seg_units, has_peer_in, is_final_out, is_pure_copy);
                        }

                        wlocal = nvl_ccw
                                     ? ((wlocal == kNumLocalRanks - 1) ? 0 : (wlocal + 1))
                                     : ((wlocal == 0) ? (kNumLocalRanks - 1) : (wlocal - 1));
                    }
                });

            if (wg_warp == kTmaStoreWarp && lane_id == 0 && my_segs > 0) {
                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                    nvl_ack_sig_ld, nvl_next_ack, rank, nvl_next_peer, cuda_device_id, "_l_fin", 0,
                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                const uint64_t final_rdma_ack =
                    (gstart + static_cast<uint64_t>(my_segs)) * static_cast<uint64_t>(kNumNodes - 1);
                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                    gin, rdma_ack_sig_idx, final_rdma_ack, rank, rdma_next_peer, cuda_device_id, "_n_fin", 0,
                    devComm, local_rank, node_id, arrival_sig_base, round_n);
            }

            __syncthreads();
            if (wg_tid == 0 && my_segs > 0) {
                st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                             gstart + static_cast<uint64_t>(my_segs));
            }
        }
    }

    if (wg_warp == kTmaStoreWarp && lane_id == 0) {
        rs_tma_drain_and_fence<false>();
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
