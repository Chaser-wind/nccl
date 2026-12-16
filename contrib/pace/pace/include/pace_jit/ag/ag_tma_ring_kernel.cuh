#pragma once

#include <cstddef>
#include <cstdint>
#include <pace_jit/ag/ag_common.cuh>

#ifndef PACE_AG_HAS_SINGLE_TENSOR
constexpr bool kSingleTensor = true;
#endif
#ifndef PACE_AG_HAS_HYPERNODE_DIRECT
constexpr bool kUseHypernodeDirect = (kNumLocalRanks > 8);
#endif
#ifndef PACE_AG_DIRECT_SLOT_CAP
#define PACE_AG_DIRECT_SLOT_CAP 0
#endif
#ifndef PACE_AG_DIRECT_OPT
#define PACE_AG_DIRECT_OPT 1
#endif
#ifndef PACE_AG_RING_L2_HOT
#define PACE_AG_RING_L2_HOT 1
#endif
#ifndef PACE_AG_RING_BIDIR_DUAL
#define PACE_AG_RING_BIDIR_DUAL 0
#endif
#ifndef PACE_AG_RDMA_GIN_OPT
#define PACE_AG_RDMA_GIN_OPT 0
#endif
#ifndef PACE_AG_DIRECT_BATCH
#define PACE_AG_DIRECT_BATCH 0
#endif
#ifndef PACE_AG_RING_WIN
#define PACE_AG_RING_WIN 0
#endif
#ifndef PACE_AG_RDMA_DIRECT
#define PACE_AG_RDMA_DIRECT 0
#endif
#ifndef PACE_AG_RDMA_DIRECT_SIG_BASE
#define PACE_AG_RDMA_DIRECT_SIG_BASE 0
#endif
#ifndef PACE_AG_PEER_PULL
#define PACE_AG_PEER_PULL 0
#endif
#ifndef PACE_AG_PEER_PULL_CWG
#define PACE_AG_PEER_PULL_CWG 1
#endif

constexpr bool kAgUsePeerPull = (PACE_AG_PEER_PULL != 0) && kSingleNode
    && (!kUseHypernodeDirect) && (kNumLocalRanks >= 2) && (kNumLocalRanks <= 8);
constexpr int kAgPeerPullCwg = (kAgUsePeerPull && PACE_AG_PEER_PULL_CWG == 2) ? 2 : 1;
constexpr int kAgTmaTotalWGs = kAgUsePeerPull ? (1 + kAgPeerPullCwg) : kTmaWG;

// ==========================================================================
// DeepJIT Multi-WG TMA 1D Ring & Hypernode Direct-Push AllGather Kernel
// (Hopper sm_90+ / Blackwell sm_100+/sm_103+)
//
// Expects compile-time constexpr constants injected by ag_ring.cpp:
//   kNumLocalRanks, kNumRanks, kNumNodes, kSingleNode, kSingleTensor,
//   kNvlRing, kRdmaRing, kSlotBytes, kChunkBytes, kStages, kTmaWG,
//   kUseBidirectional, kUseHypernodeDirect
//
// Architecture:
//   - Ring mode (default for num_local_ranks <= 8 and multi-node):
//     kTmaWG independent TMA Warp-Groups per CTA (default kTmaWG = 2 -> 4 warps = 128 threads),
//     runtime eff_slot_f4 sub-slotting (zero extra memory), per-SM device gstart,
//     tma_store_wait<kStoreDepth>() pipelining, and bidirectional Pure-RDMA ring for N_n > 2.
//   - Hypernode Direct-Push mode (auto for single-node num_local_ranks > 8, overridable via
//     PACE_AG_HYPERNODE_DIRECT=0|1):
//     Zero-extra-memory per-peer independent slots carved from nvl_recv, batched
//     fence.release.sys + warp-parallel st.relaxed.sys.global signals, local-HBM ack
//     polling, multi-word bitset out-of-order receive, and single-read SMEM/L2 reuse.
//   - Fused multi-tensor TMA (kSingleTensor == false): splits 16B-aligned chunks at tensor
//     boundaries directly in TMA Load/Store with zero inter-tensor bubble.
// ==========================================================================

extern "C" __global__ void __launch_bounds__(kAgTmaTotalWGs * 64, 1)
pace_ag_tma_ring_kernel(
    uint64_t input_ptr,
    uint64_t output_ptr,
    uint64_t tensor_bytes,
    uint64_t* args_gpu,
    int num_tensors,
    ncclWindow_t gin_win,
    void* gin_buffer,
    void* signal_buffer,
    uint64_t eff_slot_f4,
    int rank,
    ncclDevComm dev_comm,
    int arrival_sig_base,
    int round_n,
    int cuda_device_id)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_jit::ag;

    static_assert(kNumLocalRanks >= 1 && kNumNodes >= 1 && kNumRanks == kNumLocalRanks * kNumNodes,
                  "Invalid ring topology constants");
    static_assert(kTmaWG == 1 || kTmaWG == 2, "kTmaWG must be 1 or 2");
    static_assert((kSlotBytes % (sizeof(int4) * static_cast<size_t>(kTmaWG) * 2)) == 0 && kSlotBytes > 0,
                  "kSlotBytes must be aligned to 32 * kTmaWG");
    static_assert((kChunkBytes % 16) == 0 && kChunkBytes >= 16, "kChunkBytes must be 16B aligned");
    static_assert(kStages >= 2, "kStages must be >= 2");
    static_assert(!(kUseHypernodeDirect && kNumLocalRanks >= 2) || kTmaWG == 2,
                  "Hypernode Direct-Push TMA requires kTmaWG == 2 (2 Send + 2 Recv warps)");

    constexpr uint64_t kSlotF4 = static_cast<uint64_t>(kSlotBytes / sizeof(int4));
    constexpr size_t kSubSlotBytes = kSlotBytes / static_cast<size_t>(kTmaWG);
    constexpr int kSigStride = kAgMaxWG / kTmaWG;
    constexpr int kStoreDepth = (kStages >= 6) ? 4 : ((kStages >= 3) ? 2 : 1);
    constexpr bool kRingL2Hot = (PACE_AG_RING_L2_HOT != 0);
    constexpr bool kRingBidirDual = (PACE_AG_RING_BIDIR_DUAL != 0) && kSingleNode
        && (!kUseHypernodeDirect) && (kNumLocalRanks >= 3) && (kTmaWG == 2);
    constexpr int kRingWinCfg = PACE_AG_RING_WIN;
    constexpr bool kUseRingWin = kSingleNode && (!kUseHypernodeDirect)
        && (kNumLocalRanks >= 2) && (kRingWinCfg >= 2);
    constexpr int kEffWinNvlRing = kUseRingWin
        ? ((2 * kRingWinCfg > kNvlRing) ? (2 * kRingWinCfg) : kNvlRing)
        : kNvlRing;
    constexpr size_t kNvlRecvAreaRing = static_cast<size_t>(kNvlRing) * kSlotBytes;
    constexpr size_t kWinSlotAlign = sizeof(int4) * static_cast<size_t>(kTmaWG) * 2ull;
    constexpr size_t kWinSlotBytes = kUseRingWin
        ? ((kNvlRecvAreaRing / static_cast<size_t>(kEffWinNvlRing)) & ~(kWinSlotAlign - 1ull))
        : kSlotBytes;
    constexpr size_t kWinSubSlotBytes = kWinSlotBytes / static_cast<size_t>(kTmaWG);
    constexpr uint64_t kRingMaxSlotF4 = static_cast<uint64_t>(kWinSlotBytes / sizeof(int4));
    static_assert(!kUseRingWin
                  || (kWinSlotBytes >= kWinSlotAlign
                      && static_cast<size_t>(kEffWinNvlRing) * kWinSlotBytes <= kNvlRecvAreaRing),
                  "Windowed Ring-TMA carved slot bytes must fit within nvl_recv area");
    constexpr bool kUseRdmaDirect = (PACE_AG_RDMA_DIRECT != 0) && (!kSingleNode)
        && (kNumLocalRanks == 1) && (kNumNodes >= 2) && (kNumNodes <= 16);
    static_assert(!kUseRdmaDirect || kTmaWG == 1,
                  "1-Hop Direct-Push RDMA AG requires kTmaWG == 1");
    constexpr int kAgGinOpt = PACE_AG_RDMA_GIN_OPT;
    static_assert(kStoreDepth >= 1 && kStoreDepth < kStages,
                  "kStoreDepth must satisfy 1 <= kStoreDepth < kStages");

    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane_id = static_cast<int>(threadIdx.x & 31u);
    const int wg = (kAgTmaTotalWGs == 1) ? 0 : (warp_id >> 1);
    const bool is_store_warp = (warp_id & 1) != 0;
    const int node_id = rank / kNumLocalRanks;
    const int local_rank = rank % kNumLocalRanks;

    auto make_gin = [&]() -> ncclGin {
        const int ctx = (dev_comm.ginContextCount > 0u)
            ? static_cast<int>(sm_id % dev_comm.ginContextCount)
            : static_cast<int>(sm_id);
        if constexpr (kAgGinOpt == 1) {
            return ncclGin{dev_comm, ctx, NCCL_GIN_RESOURCE_SHARING_CTA};
        } else if constexpr (kAgGinOpt == 2) {
            return ncclGin{dev_comm, ctx, NCCL_GIN_RESOURCE_SHARING_THREAD};
        } else {
            return ncclGin{dev_comm, ctx};
        }
    };
    (void)make_gin;

    emit_arrival_beacon<kSingleNode, kNumLocalRanks, kNumNodes>(
        dev_comm, rank, sm_id, arrival_sig_base);

    // Dynamic shared memory: kAgTmaTotalWGs independent N-stage TMA ring buffers.
    extern __shared__ __align__(128) uint8_t s_ring_buf[];
    __shared__ pace_jit::TmaRingMeta<kStages> s_meta[kAgTmaTotalWGs];
    __shared__ volatile int s_recv_peer_ring[kAgPeerPullCwg][kStages];
    __shared__ void* s_p2p[kNumLocalRanks];
    __shared__ int s_gin_lock;

    __shared__ uint64_t s_input_ptrs[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_output_ptrs[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_tensor_bytes[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_prefix_bytes[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_total_bytes;

    for (int i = static_cast<int>(threadIdx.x); i < kNumLocalRanks; i += static_cast<int>(blockDim.x)) {
        s_p2p[i] = reinterpret_cast<void**>(signal_buffer)[i];
    }
    if constexpr (!kSingleTensor) {
        for (int i = static_cast<int>(threadIdx.x); i < num_tensors; i += static_cast<int>(blockDim.x)) {
            s_input_ptrs[i] = __ldg(args_gpu + i * 4 + 0);
            s_tensor_bytes[i] = __ldg(args_gpu + i * 4 + 1);
            s_output_ptrs[i] = __ldg(args_gpu + i * 4 + 2);
        }
    }
    if (threadIdx.x == 0) {
        s_gin_lock = 0;
        #pragma unroll
        for (int w = 0; w < kAgTmaTotalWGs; ++w) {
            pace_jit::tma_ring_init<kStages>(s_meta[w]);
        }
    }
    __syncthreads();

    if constexpr (!kSingleTensor) {
        if (threadIdx.x == 0) {
            uint64_t prefix = 0;
            for (int i = 0; i < num_tensors; ++i) {
                prefix += s_tensor_bytes[i];
                s_prefix_bytes[i] = prefix;
            }
            s_total_bytes = prefix;
        }
        __syncthreads();
    }

    uint8_t* wg_ring_buf = s_ring_buf
        + static_cast<size_t>(wg) * static_cast<size_t>(kStages) * static_cast<size_t>(kChunkBytes);
    pace_jit::TmaRingMeta<kStages>& wg_meta = s_meta[wg];

    // Partition tensor(s) in 32-byte (2 int4) units matching host & ThreadCopy work_range.
    const uint64_t total_bytes = kSingleTensor ? tensor_bytes : s_total_bytes;
    const uint64_t total_f4 = total_bytes / sizeof(int4);
    if (total_f4 == 0) {
        return;
    }

    const uint64_t total_pairs = ceil_div<uint64_t>(total_f4, 2ull);
    uint64_t sm_pair_start = 0, sm_pair_end = 0;
    get_work_range<uint64_t>(total_pairs, static_cast<int>(num_sms),
                             static_cast<int>(sm_id), sm_pair_start, sm_pair_end);
    const uint64_t smf4start = ag_min<uint64_t>(sm_pair_start * 2ull, total_f4);
    const uint64_t smf4end = ag_min<uint64_t>(sm_pair_end * 2ull, total_f4);
    const uint64_t my_work_f4 = smf4end - smf4start;

    const uint64_t ring_slot_f4 =
        (eff_slot_f4 > 0ull && eff_slot_f4 <= kRingMaxSlotF4) ? eff_slot_f4 : kRingMaxSlotF4;
    const uint64_t per_sm_f4_max = ceil_div<uint64_t>(total_pairs, static_cast<uint64_t>(num_sms)) * 2ull;
    const uint64_t total_slots_for_sm = ceil_div<uint64_t>(per_sm_f4_max, ring_slot_f4);
    const uint64_t unrolled_times = my_work_f4 / ring_slot_f4;
    const uint64_t tail_f4 = my_work_f4 - unrolled_times * ring_slot_f4;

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

    auto tma_load_input_chunk = [&](pace_jit::TmaRingMeta<kStages>& meta,
                                    uint8_t* ring_buf,
                                    uint64_t v_byte_off,
                                    int bytes,
                                    uint32_t iter,
                                    bool evict_first = true) {
        if constexpr (kSingleTensor) {
            pace_jit::tma_ring_load_chunk<kStages>(
                meta, ring_buf, kChunkBytes, input_u8 + v_byte_off,
                bytes, iter, evict_first);
        } else {
            const uint32_t stage = iter % static_cast<uint32_t>(kStages);
            const uint32_t phase = (iter / static_cast<uint32_t>(kStages)) & 1u;
            mbarrier_wait_parity(&meta.empty[stage], phase);
            uint8_t* smem_slot = ring_buf + static_cast<size_t>(stage) * kChunkBytes;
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
                            static_cast<int>(sub), evict_first);
                cur += sub;
                smem_off += sub;
                rem -= sub;
            }
        }
    };

    auto tma_store_output_chunk = [&](const uint8_t* smem_slot,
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

    auto get_wg_slice = [&](uint64_t s, uint64_t& wg_byte_off_base, size_t& wg_bytes_local) {
        const uint64_t slot_f4_local =
            (s < unrolled_times) ? ring_slot_f4 : ((s == unrolled_times) ? tail_f4 : 0ull);
        uint64_t wg_f4_start = 0;
        uint64_t wg_f4_len = slot_f4_local;
        if constexpr (kTmaWG > 1) {
            const uint64_t total_slot_pairs = (slot_f4_local + 1ull) >> 1;
            uint64_t p_start = 0, p_end = 0;
            get_work_range<uint64_t>(total_slot_pairs, kTmaWG, wg, p_start, p_end);
            wg_f4_start = ag_min<uint64_t>(p_start * 2ull, slot_f4_local);
            const uint64_t wg_f4_end = ag_min<uint64_t>(p_end * 2ull, slot_f4_local);
            wg_f4_len = wg_f4_end - wg_f4_start;
        }
        wg_byte_off_base = (smf4start + s * ring_slot_f4 + wg_f4_start) * sizeof(int4);
        wg_bytes_local = static_cast<size_t>(wg_f4_len) * sizeof(int4);
    };

    // Special case: single rank (fast local TMA D2D copy, single or multi-tensor).
    if constexpr (kNumRanks == 1) {
        if (!is_store_warp) {
            if (elect_one_sync()) {
                uint32_t load_iter = 0;
                for (uint64_t s = 0; s < total_slots_for_sm; ++s) {
                    uint64_t byte_off_base = 0;
                    size_t bytes_local = 0;
                    get_wg_slice(s, byte_off_base, bytes_local);
                    if (bytes_local == 0) continue;
                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(bytes_local, kChunkBytes));
                    for (uint32_t c = 0; c < num_chunks; ++c) {
                        const size_t off = static_cast<size_t>(c) * kChunkBytes;
                        const int bytes = static_cast<int>(
                            ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                        tma_load_input_chunk(wg_meta, wg_ring_buf, byte_off_base + off, bytes, load_iter++);
                    }
                }
            }
        } else {
            if (elect_one_sync()) {
                uint32_t store_iter = 0;
                for (uint64_t s = 0; s < total_slots_for_sm; ++s) {
                    uint64_t byte_off_base = 0;
                    size_t bytes_local = 0;
                    get_wg_slice(s, byte_off_base, bytes_local);
                    if (bytes_local == 0) continue;
                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(bytes_local, kChunkBytes));
                    for (uint32_t c = 0; c < num_chunks; ++c) {
                        const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                        const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                        mbarrier_wait_parity(&wg_meta.full[stage], phase);
                        const uint8_t* smem_slot = wg_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                        const size_t off = static_cast<size_t>(c) * kChunkBytes;
                        const int bytes = static_cast<int>(
                            ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                        tma_store_output_chunk(smem_slot, 0, byte_off_base + off, bytes);
                        tma_commit_group();
                        if (store_iter >= static_cast<uint32_t>(kStoreDepth)) {
                            tma_store_wait<kStoreDepth>();
                            const uint32_t done_stage =
                                (store_iter - static_cast<uint32_t>(kStoreDepth)) % static_cast<uint32_t>(kStages);
                            mbarrier_arrive(&wg_meta.empty[done_stage]);
                        }
                        ++store_iter;
                    }
                }
                if (store_iter > 0u) {
                    tma_store_wait_complete<0>();
                    tma_store_gmem_fence<1>();
                    const uint32_t tail = ag_min<uint32_t>(store_iter, static_cast<uint32_t>(kStoreDepth));
                    for (uint32_t t = 0; t < tail; ++t) {
                        const uint32_t done_stage =
                            (store_iter - tail + t) % static_cast<uint32_t>(kStages);
                        mbarrier_arrive(&wg_meta.empty[done_stage]);
                    }
                }
            }
        }
        return;
    }

    constexpr bool kUseRdmaBidir = (kNumLocalRanks == 1) && (kNumNodes > 2);
    const bool rdma_ccw = kUseRdmaBidir && (num_sms >= 2u) && ((sm_id & 1u) != 0u);
    const int rdma_next_node = rdma_ccw
        ? ((node_id + kNumNodes - 1) % kNumNodes)
        : ((node_id + 1) % kNumNodes);
    const int rdma_prev_node = rdma_ccw
        ? ((node_id + 1) % kNumNodes)
        : ((node_id + kNumNodes - 1) % kNumNodes);
    const int rdma_next_rank = rdma_next_node * kNumLocalRanks + local_rank;
    const int rdma_prev_rank = rdma_prev_node * kNumLocalRanks + local_rank;

    SmBufferLayout<kSingleNode, kNumLocalRanks, kNvlRing, kRdmaRing, kSlotBytes> buf(gin_buffer, sm_id);

    // ======================================================================
    // 1-Hop Direct-Push RDMA AllGather (Pure RDMA: Nlr == 1, 2 <= N <= 16)
    //   Stages local in_buf ONCE into rdma_send (TMA, evict_first=false),
    //   issues N-1 parallel peer-rotated gin.puts from the SAME rdma_send
    //   slot into each peer's rdma_recv[m][rank] (1 RTT, 0 forwarding hops),
    //   overlaps local in_buf -> out_buf[rank], and drains each peer's
    //   rdma_recv[m][src] -> out_buf[src] out-of-order on GIN signal arrival.
    // ======================================================================
    if constexpr (kUseRdmaDirect) {
        constexpr uint32_t kRdmaDirectSigBase = static_cast<uint32_t>(PACE_AG_RDMA_DIRECT_SIG_BASE);
        constexpr size_t kRdmaSendArea = static_cast<size_t>(kRdmaRing) * kSlotBytes;
        constexpr size_t kRdmaRecvArea = static_cast<size_t>(kRdmaRing) * kSlotBytes;
        constexpr int kRdmaDirectRing =
            ((kRdmaRecvArea / (2ull * static_cast<size_t>(kNumNodes))) >= 65536ull) ? 2 : 1;
        constexpr size_t kRdmaRecvPerPeer =
            (kRdmaRecvArea / (static_cast<size_t>(kRdmaDirectRing) * static_cast<size_t>(kNumNodes)))
            & ~size_t(31);
        constexpr size_t kRdmaSendPerSlot =
            (kRdmaSendArea / static_cast<size_t>(kRdmaDirectRing)) & ~size_t(31);
        constexpr size_t kRdmaDirectSlotBytes =
            (kRdmaRecvPerPeer < kRdmaSendPerSlot) ? kRdmaRecvPerPeer : kRdmaSendPerSlot;
        static_assert(!kUseRdmaDirect
                      || (kRdmaDirectSlotBytes >= 16ull && (kRdmaDirectSlotBytes % 16ull) == 0ull),
                      "kRdmaDirectSlotBytes must be >= 16 and 16B aligned");
        static_assert(!kUseRdmaDirect
                      || (static_cast<size_t>(kRdmaDirectRing) * static_cast<size_t>(kNumNodes)
                          * kRdmaDirectSlotBytes <= kRdmaRecvArea),
                      "1-Hop RDMA Direct-Push recv slots exceed rdma_recv area");
        static_assert(!kUseRdmaDirect
                      || (static_cast<size_t>(kRdmaDirectRing) * kRdmaDirectSlotBytes <= kRdmaSendArea),
                      "1-Hop RDMA Direct-Push send slots exceed rdma_send area");

        if (my_work_f4 == 0ull) {
            return;
        }

        constexpr uint64_t kRdmaDirectSlotF4 =
            static_cast<uint64_t>(kRdmaDirectSlotBytes / sizeof(int4));
        const uint64_t rdma_direct_slot_f4 =
            (eff_slot_f4 > 0ull && eff_slot_f4 <= kRdmaDirectSlotF4) ? eff_slot_f4 : kRdmaDirectSlotF4;
        const uint64_t sm_waves = ceil_div<uint64_t>(my_work_f4, rdma_direct_slot_f4);

        uint64_t* my_gstart_ptr = ag_rdma_direct_gstart_ptr(signal_buffer, sm_id);
        const uint64_t base_wave = __ldg(my_gstart_ptr);
        const uint32_t my_ack_sig_at_peer =
            rdma_direct_ack_sig_idx(kRdmaDirectSigBase, sm_id, kNumNodes, rank);
        const uint32_t my_sender_sig_at_peer =
            rdma_direct_data_sig_idx(kRdmaDirectSigBase, sm_id, kNumNodes, rank);

        auto rdma_direct_send_slot = [&](int m) -> uint8_t* {
            return buf.rdma_send + static_cast<size_t>(m) * kRdmaDirectSlotBytes;
        };
        auto rdma_direct_recv_slot = [&](int m, int sender) -> uint8_t* {
            return buf.rdma_recv
                + (static_cast<size_t>(m) * static_cast<size_t>(kNumNodes) + static_cast<size_t>(sender))
                      * kRdmaDirectSlotBytes;
        };

        if (!is_store_warp) {
            if (elect_one_sync()) {
                uint32_t load_iter = 0;
                ncclGin gin = make_gin();
                for (uint64_t w = 0; w < sm_waves; ++w) {
                    const uint64_t wave_f4_off = w * rdma_direct_slot_f4;
                    const uint64_t wave_f4_len =
                        ag_min<uint64_t>(rdma_direct_slot_f4, my_work_f4 - wave_f4_off);
                    const uint64_t byte_off_base = (smf4start + wave_f4_off) * sizeof(int4);
                    const size_t bytes_local = static_cast<size_t>(wave_f4_len) * sizeof(int4);
                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(bytes_local, kChunkBytes));
                    const uint64_t abs_w = base_wave + w;
                    const int m = static_cast<int>(abs_w % static_cast<uint64_t>(kRdmaDirectRing));
                    const uint64_t want_sig = abs_w + 1ull;

                    for (uint32_t c = 0; c < num_chunks; ++c) {
                        const size_t off = static_cast<size_t>(c) * kChunkBytes;
                        const int bytes = static_cast<int>(
                            ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                        tma_load_input_chunk(
                            s_meta[0], s_ring_buf, byte_off_base + off, bytes,
                            load_iter++, /*evict_first=*/true);
                    }

                    uint32_t done_mask = 0u;
                    int done_cnt = 0;
                    auto bt = clock64();
                    while (done_cnt < kNumNodes - 1) {
                        bool progressed = false;
                        for (int i = 0; i < kNumNodes - 1; ++i) {
                            const int d = 1 + static_cast<int>(
                                (static_cast<uint64_t>(sm_id) + static_cast<uint64_t>(i))
                                % static_cast<uint64_t>(kNumNodes - 1));
                            const int src_rank = (rank - d + kNumNodes) % kNumNodes;
                            if ((done_mask & (1u << src_rank)) != 0u) continue;
                            const uint32_t peer_sig = rdma_direct_data_sig_idx(
                                kRdmaDirectSigBase, sm_id, kNumNodes, src_rank);
                            if (gin.readSignal(peer_sig) < want_sig) continue;
                            done_mask |= (1u << src_rank);
                            ++done_cnt;
                            progressed = true;
                            const uint8_t* recv_base = rdma_direct_recv_slot(m, src_rank);
                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                const uint32_t stage = load_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (load_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&s_meta[0].empty[stage], phase);
                                if (c == 0u) {
                                    s_recv_peer_ring[0][stage] = src_rank;
                                }
                                uint8_t* smem_slot = s_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                mbarrier_arrive_and_expect_tx(&s_meta[0].full[stage], bytes);
                                tma_load_1d(smem_slot, recv_base + off, &s_meta[0].full[stage],
                                            bytes, /*evict_first=*/true);
                                ++load_iter;
                            }
                        }
                        if (progressed) {
                            bt = clock64();
                        } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                            printf("[rank %d dev %d sm %u] ag_rdma_direct data_sig timeout want=%lu done=%d/%d mask=0x%x\n",
                                   rank, cuda_device_id, sm_id,
                                   static_cast<unsigned long>(want_sig),
                                   done_cnt, kNumNodes - 1, done_mask);
                            __trap();
                        }
                    }
                }
            }
        } else {
            if (elect_one_sync()) {
                uint32_t store_iter = 0;
                ncclGin gin = make_gin();
                ncclTeam world = ncclTeamWorld(dev_comm);
                for (uint64_t w = 0; w < sm_waves; ++w) {
                    const uint64_t wave_f4_off = w * rdma_direct_slot_f4;
                    const uint64_t wave_f4_len =
                        ag_min<uint64_t>(rdma_direct_slot_f4, my_work_f4 - wave_f4_off);
                    const uint64_t byte_off_base = (smf4start + wave_f4_off) * sizeof(int4);
                    const size_t bytes_local = static_cast<size_t>(wave_f4_len) * sizeof(int4);
                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(bytes_local, kChunkBytes));
                    const uint64_t abs_w = base_wave + w;
                    const int m = static_cast<int>(abs_w % static_cast<uint64_t>(kRdmaDirectRing));

                    if (abs_w >= static_cast<uint64_t>(kRdmaDirectRing)) {
                        const uint64_t ack_need =
                            abs_w + 1ull - static_cast<uint64_t>(kRdmaDirectRing);
                        for (int d = 1; d < kNumNodes; ++d) {
                            const int dst_rank = (rank + d) % kNumNodes;
                            const uint32_t peer_ack_sig = rdma_direct_ack_sig_idx(
                                kRdmaDirectSigBase, sm_id, kNumNodes, dst_rank);
                            wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                gin, peer_ack_sig, ack_need, dst_rank, "rdma_direct_ack",
                                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                        }
                    }

                    uint8_t* send_base = rdma_direct_send_slot(m);
                    const size_t src_send_off = static_cast<size_t>(send_base - buf.gin_base);
                    const size_t dst_recv_off =
                        static_cast<size_t>(rdma_direct_recv_slot(m, rank) - buf.gin_base);
                    const bool smem_res = (num_chunks <= static_cast<uint32_t>(kStages));

                    if (smem_res) {
                        const uint32_t wave_base_iter = store_iter;
                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const uint32_t it = wave_base_iter + c;
                            const uint32_t stage = it % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (it / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&s_meta[0].full[stage], phase);
                            const uint8_t* smem_slot = s_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                            const size_t off = static_cast<size_t>(c) * kChunkBytes;
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                            tma_store_1d<false>(smem_slot, send_base + off, bytes, /*evict_first=*/false);
                            tma_commit_group();
                        }
                        tma_store_wait_complete<0>();
                        tma_store_gmem_fence<2>();

                        for (int i = 0; i < kNumNodes - 1; ++i) {
                            const int d = 1 + static_cast<int>(
                                (static_cast<uint64_t>(sm_id) + static_cast<uint64_t>(i))
                                % static_cast<uint64_t>(kNumNodes - 1));
                            const int dst_rank = (rank + d) % kNumNodes;
                            gin.put(world, dst_rank,
                                    gin_win, dst_recv_off,
                                    gin_win, src_send_off,
                                    bytes_local, ncclGin_SignalInc{my_sender_sig_at_peer});
                        }

                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const uint32_t it = wave_base_iter + c;
                            const uint32_t stage = it % static_cast<uint32_t>(kStages);
                            const uint8_t* smem_slot = s_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                            const size_t off = static_cast<size_t>(c) * kChunkBytes;
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                            tma_store_output_chunk(smem_slot, rank, byte_off_base + off, bytes);
                            tma_commit_group();
                            if (c >= static_cast<uint32_t>(kStoreDepth)) {
                                tma_store_wait<kStoreDepth>();
                                const uint32_t done_stage =
                                    (wave_base_iter + c - static_cast<uint32_t>(kStoreDepth))
                                    % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&s_meta[0].empty[done_stage]);
                            }
                        }
                        tma_store_wait<0>();
                        const uint32_t tail =
                            ag_min<uint32_t>(num_chunks, static_cast<uint32_t>(kStoreDepth));
                        for (uint32_t t = 0; t < tail; ++t) {
                            const uint32_t done_stage =
                                (wave_base_iter + num_chunks - tail + t) % static_cast<uint32_t>(kStages);
                            mbarrier_arrive(&s_meta[0].empty[done_stage]);
                        }
                        store_iter = wave_base_iter + num_chunks;
                    } else {
                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&s_meta[0].full[stage], phase);
                            const uint8_t* smem_slot = s_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                            const size_t off = static_cast<size_t>(c) * kChunkBytes;
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                            tma_store_1d<false>(smem_slot, send_base + off, bytes, /*evict_first=*/false);
                            tma_store_output_chunk(smem_slot, rank, byte_off_base + off, bytes);
                            tma_commit_group();
                            if (c >= static_cast<uint32_t>(kStoreDepth)) {
                                tma_store_wait<kStoreDepth>();
                                const uint32_t done_stage =
                                    (store_iter - static_cast<uint32_t>(kStoreDepth))
                                    % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&s_meta[0].empty[done_stage]);
                            }
                            ++store_iter;
                        }
                        tma_store_wait<0>();
                        const uint32_t tail =
                            ag_min<uint32_t>(num_chunks, static_cast<uint32_t>(kStoreDepth));
                        for (uint32_t t = 0; t < tail; ++t) {
                            const uint32_t done_stage =
                                (store_iter - tail + t) % static_cast<uint32_t>(kStages);
                            mbarrier_arrive(&s_meta[0].empty[done_stage]);
                        }
                        tma_store_wait_complete<0>();
                        tma_store_gmem_fence<2>();

                        for (int i = 0; i < kNumNodes - 1; ++i) {
                            const int d = 1 + static_cast<int>(
                                (static_cast<uint64_t>(sm_id) + static_cast<uint64_t>(i))
                                % static_cast<uint64_t>(kNumNodes - 1));
                            const int dst_rank = (rank + d) % kNumNodes;
                            gin.put(world, dst_rank,
                                    gin_win, dst_recv_off,
                                    gin_win, src_send_off,
                                    bytes_local, ncclGin_SignalInc{my_sender_sig_at_peer});
                        }
                    }

                    uint32_t drain_local = 0;
                    for (int p = 0; p < kNumNodes - 1; ++p) {
                        int src_rank = 0;
                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&s_meta[0].full[stage], phase);
                            if (c == 0u) {
                                src_rank = s_recv_peer_ring[0][stage];
                            }
                            const uint8_t* smem_slot = s_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                            const size_t off = static_cast<size_t>(c) * kChunkBytes;
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                            tma_store_output_chunk(smem_slot, src_rank, byte_off_base + off, bytes);
                            tma_commit_group();
                            if (drain_local >= static_cast<uint32_t>(kStoreDepth)) {
                                tma_store_wait<kStoreDepth>();
                                const uint32_t done_stage =
                                    (store_iter - static_cast<uint32_t>(kStoreDepth))
                                    % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&s_meta[0].empty[done_stage]);
                            }
                            ++store_iter;
                            ++drain_local;
                        }
                        gin.signal(world, src_rank, ncclGin_SignalInc{my_ack_sig_at_peer});
                    }
                    tma_store_wait<0>();
                    const uint32_t dtail =
                        ag_min<uint32_t>(drain_local, static_cast<uint32_t>(kStoreDepth));
                    for (uint32_t t = 0; t < dtail; ++t) {
                        const uint32_t done_stage =
                            (store_iter - dtail + t) % static_cast<uint32_t>(kStages);
                        mbarrier_arrive(&s_meta[0].empty[done_stage]);
                    }
                }
                tma_store_wait_complete<0>();
                tma_store_gmem_fence<1>();
                const uint64_t final_ack = base_wave + sm_waves;
                for (int d = 1; d < kNumNodes; ++d) {
                    const int dst_rank = (rank + d) % kNumNodes;
                    const uint32_t peer_ack_sig = rdma_direct_ack_sig_idx(
                        kRdmaDirectSigBase, sm_id, kNumNodes, dst_rank);
                    wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                        gin, peer_ack_sig, final_ack, dst_rank, "rdma_direct_final_ack",
                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                }
            }
        }

        __syncthreads();
        if (threadIdx.x == 0) {
            st_na_global(my_gstart_ptr, base_wave + sm_waves);
        }
        return;
    }

    // ======================================================================
    // 1-Hop L2-Hot Peer-Pull AllGather (Single-Node NVLink, 2 <= Nlr <= 8)
    //
    // Each rank stages ONLY its OWN input slice ONCE into its OWN local
    // nvl_recv[slot] (evict_first=false -> 100% L2-hot, e.g. 64 MiB at 256M
    // on 1x4 << 126 MiB GB300 L2) + simultaneously writes local out_buf[r].
    // Remote peers (1 or 2 Consumer TMA WGs) poll peer_ready out-of-order and
    // TMA-PULL directly from peer_nvl_recv[p][slot] (peer's L2 over NVLink)
    // -> SMEM -> out_buf[p] (evict_first=true).
    // ======================================================================
    if constexpr (kAgUsePeerPull) {
        constexpr size_t kNvlRecvArea = static_cast<size_t>(kNvlRing) * kSlotBytes;
        constexpr size_t kPullSlotRaw = (kNvlRecvArea >= 524288ull)
            ? 262144ull
            : ((kNvlRecvArea / 2ull) & ~size_t(31));
        constexpr size_t kPullSlotBytes =
            (kPullSlotRaw < kSlotBytes) ? kPullSlotRaw : kSlotBytes;
        constexpr int kPullRingRaw = static_cast<int>(kNvlRecvArea / kPullSlotBytes);
        constexpr int kPullRing = (kPullRingRaw > 8) ? 8 : kPullRingRaw;
        static_assert(!kAgUsePeerPull || (kPullSlotBytes >= 16ull && (kPullSlotBytes % 16ull) == 0ull),
                      "kPullSlotBytes must be >= 16 and 16B-aligned");
        static_assert(!kAgUsePeerPull || (kPullRing >= 1
                      && static_cast<size_t>(kPullRing) * kPullSlotBytes <= kNvlRecvArea),
                      "kPullRing * kPullSlotBytes must fit within kNvlRecvArea");

        constexpr uint64_t kPullSlotF4 = kPullSlotBytes / 16ull;
        const uint64_t pull_slot_f4 =
            (eff_slot_f4 >= 16ull && eff_slot_f4 <= kPullSlotF4) ? eff_slot_f4 : kPullSlotF4;
        const uint64_t total_pull_slots = ceil_div<uint64_t>(per_sm_f4_max, pull_slot_f4);

        uint64_t* my_pull_blk =
            ag_peer_pull_sig_block_local<kNumLocalRanks>(signal_buffer, sm_id);
        uint64_t* my_data_ready = my_pull_blk;
        uint64_t* my_ack = my_pull_blk + kNumLocalRanks;
        uint64_t* my_pull_gstart = my_pull_blk + 2 * kNumLocalRanks;
        const uint64_t pull_base_slot = __ldg(my_pull_gstart);

        constexpr int kPeerCnt = kNumLocalRanks - 1;
        constexpr int kNlrWords = (kNumLocalRanks + 63) / 64;

        if (warp_id == 0) {
            if (lane_id == 0) {
                pace_jit::TmaRingMeta<kStages>& p_meta = s_meta[0];
                uint8_t* p_ring_buf = s_ring_buf;
                uint32_t load_iter = 0u;
                for (uint64_t s = 0; s < total_pull_slots; ++s) {
                    const uint64_t f4_off = s * pull_slot_f4;
                    const uint64_t cnt_f4 = (f4_off < my_work_f4)
                        ? ag_min<uint64_t>(pull_slot_f4, my_work_f4 - f4_off)
                        : 0ull;
                    const size_t bytes_local = static_cast<size_t>(cnt_f4 * 16ull);
                    if (bytes_local == 0ull) continue;
                    const uint64_t byte_off_base = (smf4start + f4_off) * 16ull;
                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(bytes_local, kChunkBytes));
                    for (uint32_t c = 0u; c < num_chunks; ++c) {
                        const size_t off = static_cast<size_t>(c) * kChunkBytes;
                        const int bytes = static_cast<int>(
                            ag_min<size_t>(kChunkBytes, bytes_local - off));
                        tma_load_input_chunk(
                            p_meta, p_ring_buf, byte_off_base + off, bytes,
                            load_iter++, /*evict_first=*/true);
                    }
                }
            }
        } else if (warp_id == 1) {
            pace_jit::TmaRingMeta<kStages>& p_meta = s_meta[0];
            uint8_t* p_ring_buf = s_ring_buf;
            uint32_t store_iter = 0u;
            uint64_t min_acked = pull_base_slot;
            for (uint64_t s = 0; s < total_pull_slots; ++s) {
                const uint64_t global_step = pull_base_slot + s;
                const uint64_t f4_off = s * pull_slot_f4;
                const uint64_t cnt_f4 = (f4_off < my_work_f4)
                    ? ag_min<uint64_t>(pull_slot_f4, my_work_f4 - f4_off)
                    : 0ull;
                const size_t bytes_local = static_cast<size_t>(cnt_f4 * 16ull);
                const uint32_t m = static_cast<uint32_t>(
                    global_step % static_cast<uint64_t>(kPullRing));
                uint8_t* local_stage_base =
                    buf.nvl_recv + static_cast<size_t>(m) * kPullSlotBytes;

                if (lane_id == 0) {
                    if (s >= static_cast<uint64_t>(kPullRing)) {
                        const uint64_t need_ack = global_step + 1ull - static_cast<uint64_t>(kPullRing);
                        if (need_ack > min_acked) {
                            uint64_t new_min = ~0ull;
                            const auto bt = clock64();
                            for (int k = 1; k < kNumLocalRanks; ++k) {
                                const int dst_local = (local_rank + k) % kNumLocalRanks;
                                uint64_t v = ld_acquire_sys_global(my_ack + dst_local);
                                while (v < need_ack) {
                                    if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                        printf("[rank %d dev %d sm %u] ag_peer_pull ack timeout peer=%d got=%lu need=%lu\n",
                                               rank, cuda_device_id, sm_id, dst_local,
                                               static_cast<unsigned long>(v),
                                               static_cast<unsigned long>(need_ack));
                                        __trap();
                                    }
                                    v = ld_acquire_sys_global(my_ack + dst_local);
                                }
                                if (v < new_min) new_min = v;
                            }
                            min_acked = new_min;
                        }
                    }

                    if (bytes_local > 0ull) {
                        const uint64_t byte_off_base = (smf4start + f4_off) * 16ull;
                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(bytes_local, kChunkBytes));
                        for (uint32_t c = 0u; c < num_chunks; ++c) {
                            const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase =
                                (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&p_meta.full[stage], phase);
                            const uint8_t* smem_slot =
                                p_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                            const size_t off = static_cast<size_t>(c) * kChunkBytes;
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(kChunkBytes, bytes_local - off));
                            tma_store_1d<false>(smem_slot, local_stage_base + off, bytes,
                                                /*evict_first=*/false);
                            tma_store_output_chunk(smem_slot, local_rank,
                                                   byte_off_base + off, bytes);
                            tma_commit_group();
                            if (c >= static_cast<uint32_t>(kStoreDepth)) {
                                tma_store_wait<kStoreDepth>();
                                const uint32_t done_stage =
                                    (store_iter - static_cast<uint32_t>(kStoreDepth))
                                    % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&p_meta.empty[done_stage]);
                            }
                            ++store_iter;
                        }
                        tma_store_wait_complete<0>();
                        tma_store_gmem_fence<1>();
                        const uint32_t tail =
                            (num_chunks < static_cast<uint32_t>(kStoreDepth))
                                ? num_chunks
                                : static_cast<uint32_t>(kStoreDepth);
                        for (uint32_t t = 0u; t < tail; ++t) {
                            const uint32_t done_stage =
                                (store_iter - tail + t) % static_cast<uint32_t>(kStages);
                            mbarrier_arrive(&p_meta.empty[done_stage]);
                        }
                    }
                    fence_release_sys();
                }
                __syncwarp();
                const uint64_t sig_val = global_step + 1ull;
                for (int k = lane_id; k < kPeerCnt; k += 32) {
                    const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                    const int dst_local = (local_rank + d) % kNumLocalRanks;
                    uint64_t* peer_ready =
                        nvl_p2p_u64(my_data_ready, buf.gin_base, s_p2p, dst_local) + local_rank;
                    st_relaxed_sys_global(peer_ready, sig_val);
                }
                __syncwarp();
            }
        } else {
            const int c_warp = warp_id - 2;
            const int cwg = (kAgPeerPullCwg == 1) ? 0 : (c_warp >> 1);
            const bool is_cstore = (c_warp & 1) != 0;
            pace_jit::TmaRingMeta<kStages>& c_meta = s_meta[1 + cwg];
            uint8_t* c_ring_buf =
                s_ring_buf + static_cast<size_t>(1 + cwg) * static_cast<size_t>(kStages) * kChunkBytes;

            auto compute_cwg_slice = [&](size_t bytes_local, size_t& cwg_off, size_t& cwg_bytes) {
                if constexpr (kAgPeerPullCwg == 1) {
                    cwg_off = 0ull;
                    cwg_bytes = bytes_local;
                } else {
                    const uint32_t total_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(bytes_local, kChunkBytes));
                    const size_t split = static_cast<size_t>(total_chunks / 2u) * kChunkBytes;
                    if (cwg == 0) {
                        cwg_off = 0ull;
                        cwg_bytes = ag_min<size_t>(split, bytes_local);
                    } else {
                        cwg_off = ag_min<size_t>(split, bytes_local);
                        cwg_bytes = bytes_local - cwg_off;
                    }
                }
            };

            if (!is_cstore) {
                if (lane_id == 0) {
                    uint32_t c_load_iter = 0u;
                    for (uint64_t s = 0; s < total_pull_slots; ++s) {
                        const uint64_t global_step = pull_base_slot + s;
                        const uint64_t want_sig = global_step + 1ull;
                        const uint64_t f4_off = s * pull_slot_f4;
                        const uint64_t cnt_f4 = (f4_off < my_work_f4)
                            ? ag_min<uint64_t>(pull_slot_f4, my_work_f4 - f4_off)
                            : 0ull;
                        const size_t bytes_local = static_cast<size_t>(cnt_f4 * 16ull);
                        size_t cwg_off = 0ull, cwg_bytes = 0ull;
                        compute_cwg_slice(bytes_local, cwg_off, cwg_bytes);
                        if (cwg_bytes == 0ull) continue;

                        const uint32_t m = static_cast<uint32_t>(
                            global_step % static_cast<uint64_t>(kPullRing));
                        uint8_t* local_equiv_stage =
                            buf.nvl_recv + static_cast<size_t>(m) * kPullSlotBytes;
                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(cwg_bytes, kChunkBytes));
                        AgBitset<kNlrWords> done_bits;
                        done_bits.clear();
                        int done_cnt = 0;
                        auto bt = clock64();
                        while (done_cnt < kPeerCnt) {
                            bool progressed = false;
                            for (int k = 0; k < kPeerCnt; ++k) {
                                const int d = hypernode_shift<kNumLocalRanks>(sm_id, cwg, k);
                                const int src_local = (local_rank + d) % kNumLocalRanks;
                                if (done_bits.test(src_local)) continue;
                                if (ld_acquire_sys_global(my_data_ready + src_local) < want_sig) {
                                    continue;
                                }
                                done_bits.set(src_local);
                                ++done_cnt;
                                progressed = true;
                                const uint8_t* remote_stage_base =
                                    nvl_p2p_ptr(local_equiv_stage, buf.gin_base, s_p2p, src_local);
                                for (uint32_t c = 0u; c < num_chunks; ++c) {
                                    const uint32_t stage =
                                        c_load_iter % static_cast<uint32_t>(kStages);
                                    const uint32_t phase =
                                        (c_load_iter / static_cast<uint32_t>(kStages)) & 1u;
                                    mbarrier_wait_parity(&c_meta.empty[stage], phase);
                                    if (c == 0u) {
                                        s_recv_peer_ring[cwg][stage] = src_local;
                                    }
                                    uint8_t* smem_slot =
                                        c_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                    const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                    const int bytes = static_cast<int>(
                                        ag_min<size_t>(kChunkBytes, cwg_bytes - off));
                                    mbarrier_arrive_and_expect_tx(&c_meta.full[stage], bytes);
                                    tma_load_1d(smem_slot, remote_stage_base + cwg_off + off,
                                                &c_meta.full[stage], bytes,
                                                /*evict_first=*/false);
                                    ++c_load_iter;
                                }
                            }
                            if (progressed) {
                                bt = clock64();
                            } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                printf("[rank %d dev %d sm %u] ag_peer_pull data_ready timeout cwg=%d want=%lu done=%d/%d\n",
                                       rank, cuda_device_id, sm_id, cwg,
                                       static_cast<unsigned long>(want_sig), done_cnt, kPeerCnt);
                                __trap();
                            }
                        }
                    }
                }
            } else {
                uint32_t c_store_iter = 0u;
                for (uint64_t s = 0; s < total_pull_slots; ++s) {
                    const uint64_t global_step = pull_base_slot + s;
                    const uint64_t want_sig = global_step + 1ull;
                    const uint64_t f4_off = s * pull_slot_f4;
                    const uint64_t cnt_f4 = (f4_off < my_work_f4)
                        ? ag_min<uint64_t>(pull_slot_f4, my_work_f4 - f4_off)
                        : 0ull;
                    const size_t bytes_local = static_cast<size_t>(cnt_f4 * 16ull);
                    size_t cwg_off = 0ull, cwg_bytes = 0ull;
                    compute_cwg_slice(bytes_local, cwg_off, cwg_bytes);

                    if (bytes_local == 0ull) {
                        if (cwg == 0 && lane_id == 0) {
                            const auto bt = clock64();
                            for (int k = 1; k < kNumLocalRanks; ++k) {
                                const int src_local = (local_rank + k) % kNumLocalRanks;
                                while (ld_acquire_sys_global(my_data_ready + src_local) < want_sig) {
                                    if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                        printf("[rank %d dev %d sm %u] ag_peer_pull pad_ready timeout peer=%d want=%lu\n",
                                               rank, cuda_device_id, sm_id, src_local,
                                               static_cast<unsigned long>(want_sig));
                                        __trap();
                                    }
                                }
                            }
                            fence_release_sys();
                        }
                        if constexpr (kAgPeerPullCwg > 1) {
                            asm volatile("bar.sync 3, %0;" :: "n"(kAgPeerPullCwg * 32) : "memory");
                        }
                        if (cwg == 0) {
                            __syncwarp();
                            for (int k = lane_id; k < kPeerCnt; k += 32) {
                                const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                                const int src_local = (local_rank + d) % kNumLocalRanks;
                                uint64_t* peer_ack =
                                    nvl_p2p_u64(my_ack, buf.gin_base, s_p2p, src_local) + local_rank;
                                st_relaxed_sys_global(peer_ack, want_sig);
                            }
                            __syncwarp();
                        }
                        continue;
                    }

                    if (cwg_bytes > 0ull && lane_id == 0) {
                        const uint64_t byte_off_base = (smf4start + f4_off) * 16ull;
                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(cwg_bytes, kChunkBytes));
                        for (int p_done = 0; p_done < kPeerCnt; ++p_done) {
                            int src_local = 0;
                            for (uint32_t c = 0u; c < num_chunks; ++c) {
                                const uint32_t stage =
                                    c_store_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase =
                                    (c_store_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&c_meta.full[stage], phase);
                                if (c == 0u) {
                                    src_local = s_recv_peer_ring[cwg][stage];
                                }
                                const uint8_t* smem_slot =
                                    c_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(kChunkBytes, cwg_bytes - off));
                                tma_store_output_chunk(smem_slot, src_local,
                                                       byte_off_base + cwg_off + off, bytes);
                                tma_commit_group();
                                if (c_store_iter >= static_cast<uint32_t>(kStoreDepth)) {
                                    tma_store_wait<kStoreDepth>();
                                    const uint32_t done_stage =
                                        (c_store_iter - static_cast<uint32_t>(kStoreDepth))
                                        % static_cast<uint32_t>(kStages);
                                    mbarrier_arrive(&c_meta.empty[done_stage]);
                                }
                                ++c_store_iter;
                            }
                            if constexpr (kAgPeerPullCwg == 1) {
                                uint64_t* peer_ack =
                                    nvl_p2p_u64(my_ack, buf.gin_base, s_p2p, src_local) + local_rank;
                                st_release_sys_global(peer_ack, want_sig);
                            }
                        }
                    }

                    if constexpr (kAgPeerPullCwg > 1) {
                        asm volatile("bar.sync 3, %0;" :: "n"(kAgPeerPullCwg * 32) : "memory");
                        if (cwg == 0) {
                            if (lane_id == 0) fence_release_sys();
                            __syncwarp();
                            for (int k = lane_id; k < kPeerCnt; k += 32) {
                                const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                                const int src_local = (local_rank + d) % kNumLocalRanks;
                                uint64_t* peer_ack =
                                    nvl_p2p_u64(my_ack, buf.gin_base, s_p2p, src_local) + local_rank;
                                st_relaxed_sys_global(peer_ack, want_sig);
                            }
                            __syncwarp();
                        }
                    }
                }
                if (lane_id == 0 && c_store_iter > 0u) {
                    tma_store_wait_complete<0>();
                    tma_store_gmem_fence<1>();
                    const uint32_t tail =
                        (c_store_iter < static_cast<uint32_t>(kStoreDepth))
                            ? c_store_iter
                            : static_cast<uint32_t>(kStoreDepth);
                    for (uint32_t t = 0u; t < tail; ++t) {
                        const uint32_t done_stage =
                            (c_store_iter - tail + t) % static_cast<uint32_t>(kStages);
                        mbarrier_arrive(&c_meta.empty[done_stage]);
                    }
                }
            }
        }

        __syncthreads();
        if (threadIdx.x == 0) {
            const uint64_t final_ack = pull_base_slot + total_pull_slots;
            const auto bt = clock64();
            for (int k = 1; k < kNumLocalRanks; ++k) {
                const int dst_local = (local_rank + k) % kNumLocalRanks;
                while (ld_acquire_sys_global(my_ack + dst_local) < final_ack) {
                    if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                        printf("[rank %d dev %d sm %u] ag_peer_pull final_ack timeout peer=%d need=%lu\n",
                               rank, cuda_device_id, sm_id, dst_local,
                               static_cast<unsigned long>(final_ack));
                        __trap();
                    }
                }
            }
            st_na_global(my_pull_gstart, final_ack);
        }
        return;
    }

    // ======================================================================
    // NVL Hypernode Direct-Push (Zero Extra Memory Per-Peer Independent Slots,
    // Batched fence.release.sys + Warp-Parallel st.relaxed.sys.global,
    // Local-HBM Ack Polling, Multi-Word Bitset OOO Recv, Single-Read SMEM/L2)
    // ======================================================================
    if constexpr (kUseHypernodeDirect && kNumLocalRanks >= 2) {
        constexpr size_t kDirectSlotCapBytes = static_cast<size_t>(PACE_AG_DIRECT_SLOT_CAP);
        constexpr bool kDirectOpt = (PACE_AG_DIRECT_OPT != 0);
        constexpr size_t kNvlRecvArea = static_cast<size_t>(kNvlRing) * kSlotBytes;
        constexpr size_t kSub2 =
            (kNvlRecvArea / (2ull * static_cast<size_t>(kNumLocalRanks))) & ~size_t(31);
        constexpr size_t kSub1 =
            (kNvlRecvArea / static_cast<size_t>(kNumLocalRanks)) & ~size_t(31);
        constexpr size_t kDefaultDirectSlotRaw = (kSub2 >= 16384ull) ? kSub2 : kSub1;
        constexpr size_t kDefaultDirectSlot =
            (kDefaultDirectSlotRaw < kSlotBytes) ? kDefaultDirectSlotRaw : kSlotBytes;
        constexpr bool kApplyDirectCap =
            (kDirectSlotCapBytes >= 16384ull) && (kDirectSlotCapBytes < kDefaultDirectSlot);
        constexpr size_t kDirectSlotBytes = kApplyDirectCap
            ? (kDirectSlotCapBytes & ~size_t(31))
            : kDefaultDirectSlot;
        constexpr int kDirectRing = kApplyDirectCap
            ? static_cast<int>(kNvlRecvArea / (static_cast<size_t>(kNumLocalRanks) * kDirectSlotBytes))
            : ((kSub2 >= 16384ull) ? 2 : 1);
        static_assert(kDirectSlotBytes >= 16 && (kDirectSlotBytes % 16) == 0
                      && kDirectSlotBytes <= kSlotBytes,
                      "kDirectSlotBytes must be 16B aligned and <= kSlotBytes");
        static_assert(kDirectRing >= 1 && static_cast<size_t>(kDirectRing) * static_cast<size_t>(kNumLocalRanks)
                      * kDirectSlotBytes <= kNvlRecvArea,
                      "Direct-Push per-peer slots exceed nvl_recv area");

        constexpr uint64_t kDirectSlotF4 = static_cast<uint64_t>(kDirectSlotBytes / sizeof(int4));
        const uint64_t direct_slot_f4 =
            (eff_slot_f4 > 0ull && eff_slot_f4 <= kDirectSlotF4) ? eff_slot_f4 : kDirectSlotF4;
        constexpr int kMaxDirectBatch = 8;
        constexpr int kNlrWords = (kNumLocalRanks + 63) / 64;

        uint64_t* my_peer_blk = ag_direct_peer_sig_block_local<kNumLocalRanks>(signal_buffer, sm_id);
        uint64_t* my_data_ready = my_peer_blk;
        uint64_t* my_ack = my_peer_blk + kNumLocalRanks;
        uint64_t* my_direct_gstart = my_peer_blk + 2 * kNumLocalRanks;
        const uint64_t direct_base_slot = __ldg(my_direct_gstart);

        // Dedicated GIN signal pair (wg = 2), disjoint from Ring/ThreadCopy (0, 1) and Multimem (3).
        const uint32_t r_data_sig_0 = rdma_data_sig_idx(sm_id, 2u);
        const uint32_t r_ack_sig_0 = rdma_ack_sig_idx(sm_id, 2u);

        const uint64_t total_direct_slots = ceil_div<uint64_t>(per_sm_f4_max, direct_slot_f4);
        const uint64_t unrolled_direct = my_work_f4 / direct_slot_f4;
        const uint64_t tail_direct = my_work_f4 - unrolled_direct * direct_slot_f4;

        auto get_direct_slot = [&](uint64_t s, uint64_t& byte_off_base, size_t& bytes_local) {
            const uint64_t slot_f4_local =
                (s < unrolled_direct) ? direct_slot_f4 : ((s == unrolled_direct) ? tail_direct : 0ull);
            byte_off_base = (smf4start + s * direct_slot_f4) * sizeof(int4);
            bytes_local = static_cast<size_t>(slot_f4_local) * sizeof(int4);
        };

        auto direct_nvl_slot = [&](int m, int peer) -> uint8_t* {
            return buf.nvl_recv
                + (static_cast<size_t>(m) * static_cast<size_t>(kNumLocalRanks)
                   + static_cast<size_t>(peer))
                      * kDirectSlotBytes;
        };

        constexpr int kDirectBatchCfg = PACE_AG_DIRECT_BATCH;
        auto select_direct_batch = [](size_t bytes_local) -> int {
            if constexpr (kDirectBatchCfg > 0) {
                return ag_min<int>(kDirectBatchCfg, kNumLocalRanks - 1);
            } else {
                const int b = (bytes_local <= 65536ull) ? 8 : 4;
                return ag_min<int>(b, kNumLocalRanks - 1);
            }
        };

        if (warp_id == 0) {
            // Warp 0: Send TMA Load (input / rdma_recv -> send_smem).
            // Single HBM read via SMEM residency when num_chunks <= kStages, or L2 retention
            // (evict_first = false) across batches when num_chunks > kStages.
            if (lane_id == 0) {
                uint32_t load_iter = 0;
                for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                    direct_base_slot, total_direct_slots,
                    [&](uint64_t s, int n, uint64_t /*rdma_push_seq*/, uint64_t rdma_recv_seq, uint64_t /*nvl_step*/) {
                        uint64_t byte_off_base = 0;
                        size_t bytes_local = 0;
                        get_direct_slot(s, byte_off_base, bytes_local);
                        if (bytes_local == 0) return;

                        const uint8_t* rdma_recv_base = nullptr;
                        if constexpr (!kSingleNode) {
                            if (n >= 1) {
                                ncclGin gin = make_gin();
                                wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                    gin, r_data_sig_0, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                rdma_recv_base = buf.rdma_recv_slot(rdma_recv_seq % static_cast<uint64_t>(kRdmaRing));
                            }
                        }

                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(bytes_local, kChunkBytes));
                        const int batch_sz = select_direct_batch(bytes_local);
                        const bool smem_resident = (num_chunks <= static_cast<uint32_t>(kStages))
                            && (!kDirectOpt || (kNumLocalRanks - 1 > batch_sz));
                        if (smem_resident) {
                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                if (n == 0) {
                                    tma_load_input_chunk(
                                        s_meta[0], s_ring_buf, byte_off_base + off, bytes,
                                        load_iter++, /*evict_first=*/true);
                                } else {
                                    pace_jit::tma_ring_load_chunk<kStages>(
                                        s_meta[0], s_ring_buf, kChunkBytes, rdma_recv_base + off,
                                        bytes, load_iter++, /*evict_first=*/true);
                                }
                            }
                        } else {
                            for (int k0 = 0; k0 < kNumLocalRanks - 1; k0 += batch_sz) {
                                const bool is_last_batch = (k0 + batch_sz >= kNumLocalRanks - 1);
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                    const int bytes = static_cast<int>(
                                        ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                    if (n == 0) {
                                        tma_load_input_chunk(
                                            s_meta[0], s_ring_buf, byte_off_base + off, bytes,
                                            load_iter++, /*evict_first=*/is_last_batch);
                                    } else {
                                        pace_jit::tma_ring_load_chunk<kStages>(
                                            s_meta[0], s_ring_buf, kChunkBytes, rdma_recv_base + off,
                                            bytes, load_iter++, /*evict_first=*/is_last_batch);
                                    }
                                }
                            }
                        }
                    });
            }
        } else if (warp_id == 1) {
            // Warp 1: Send TMA Store + Local-HBM Ack Wait + Batched fence.release.sys
            // + Warp-Parallel st.relaxed.sys.global data_ready push.
            uint32_t store_iter = 0;
            for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                direct_base_slot, total_direct_slots,
                [&](uint64_t s, int n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq, uint64_t nvl_step) {
                    uint64_t byte_off_base = 0;
                    size_t bytes_local = 0;
                    get_direct_slot(s, byte_off_base, bytes_local);
                    const int src_node = (node_id - n + kNumNodes) % kNumNodes;
                    const int my_src_rank = src_node * kNumLocalRanks + local_rank;
                    const bool from_rdma = (!kSingleNode) && (n >= 1);
                    const bool do_rdma_stage = (!kSingleNode) && (n < kNumNodes - 1);
                    const int m = static_cast<int>(nvl_step % static_cast<uint64_t>(kDirectRing));
                    const uint64_t want_sig = nvl_step + 1ull;

                    if (bytes_local == 0) {
                        if (lane_id == 0) {
                            if constexpr (!kSingleNode) {
                                ncclGin gin = make_gin();
                                ncclTeam world = ncclTeamWorld(dev_comm);
                                if (from_rdma) {
                                    wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                        gin, r_data_sig_0, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                if (do_rdma_stage) {
                                    if (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing)) {
                                        wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                            gin, r_ack_sig_0, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                                            rdma_next_rank, "rdma_ack",
                                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    }
                                    gin.signal(world, rdma_next_rank, ncclGin_SignalInc{r_data_sig_0});
                                }
                            }
                            if (nvl_step >= static_cast<uint64_t>(kDirectRing)) {
                                const uint64_t ack_want = want_sig - static_cast<uint64_t>(kDirectRing);
                                for (int k = 0; k < kNumLocalRanks - 1; ++k) {
                                    const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                                    const int dst_local = (local_rank + d) % kNumLocalRanks;
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        ack_want, my_ack + dst_local,
                                        node_id * kNumLocalRanks + dst_local,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                            }
                            fence_release_sys();
                        }
                        __syncwarp();
                        for (int k = lane_id; k < kNumLocalRanks - 1; k += 32) {
                            const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                            const int dst_local = (local_rank + d) % kNumLocalRanks;
                            uint64_t* dst_ready =
                                nvl_p2p_u64(my_data_ready, buf.gin_base, s_p2p, dst_local) + local_rank;
                            st_relaxed_sys_global(dst_ready, want_sig);
                        }
                        __syncwarp();
                        if constexpr (!kSingleNode) {
                            if (from_rdma && lane_id == 0) {
                                ncclGin gin = make_gin();
                                ncclTeam world = ncclTeamWorld(dev_comm);
                                gin.signal(world, rdma_prev_rank, ncclGin_SignalInc{r_ack_sig_0});
                            }
                        }
                        return;
                    }

                    uint8_t* rdma_send_base = nullptr;
                    if constexpr (!kSingleNode) {
                        if (do_rdma_stage && lane_id == 0) {
                            if (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing)) {
                                ncclGin gin = make_gin();
                                wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                    gin, r_ack_sig_0, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                                    rdma_next_rank, "rdma_ack",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }
                            rdma_send_base = buf.rdma_send_slot(rdma_push_seq % static_cast<uint64_t>(kRdmaRing));
                        }
                    }

                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(bytes_local, kChunkBytes));
                    const int batch_sz = select_direct_batch(bytes_local);
                    const bool smem_resident = (num_chunks <= static_cast<uint32_t>(kStages))
                        && (!kDirectOpt || (kNumLocalRanks - 1 > batch_sz));
                    const uint32_t slot_base_iter = store_iter;
                    uint8_t* local_equiv_slot = direct_nvl_slot(m, local_rank);

                    for (int k0 = 0; k0 < kNumLocalRanks - 1; k0 += batch_sz) {
                        const int batch_len = ag_min<int>(batch_sz, (kNumLocalRanks - 1) - k0);
                        const bool is_first_batch = (k0 == 0);
                        const bool is_last_batch = (k0 + batch_len >= kNumLocalRanks - 1);

                        if (lane_id == 0) {
                            uint8_t* dst_nvl_ptrs[kMaxDirectBatch];
                            for (int b = 0; b < batch_len; ++b) {
                                const int k = k0 + b;
                                const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                                const int dst_local = (local_rank + d) % kNumLocalRanks;
                                if (nvl_step >= static_cast<uint64_t>(kDirectRing)) {
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        want_sig - static_cast<uint64_t>(kDirectRing),
                                        my_ack + dst_local,
                                        node_id * kNumLocalRanks + dst_local,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                dst_nvl_ptrs[b] = nvl_p2p_ptr(local_equiv_slot, buf.gin_base, s_p2p, dst_local);
                            }

                            if (smem_resident) {
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const uint32_t it = slot_base_iter + c;
                                    const uint32_t stage = it % static_cast<uint32_t>(kStages);
                                    if (is_first_batch) {
                                        const uint32_t phase = (it / static_cast<uint32_t>(kStages)) & 1u;
                                        mbarrier_wait_parity(&s_meta[0].full[stage], phase);
                                    }
                                    const uint8_t* smem_slot =
                                        s_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                    const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                    const int bytes = static_cast<int>(
                                        ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));

                                    if constexpr (kDirectOpt) {
                                        for (int b = 0; b < batch_len; ++b) {
                                            tma_store_1d<false>(
                                                smem_slot, dst_nvl_ptrs[b] + off, bytes, /*evict_first=*/!kRingL2Hot);
                                        }
                                        if (is_first_batch) {
                                            if constexpr (!kSingleNode) {
                                                if (do_rdma_stage) {
                                                    tma_store_1d<false>(
                                                        smem_slot, rdma_send_base + off, bytes, /*evict_first=*/true);
                                                }
                                            }
                                        }
                                        if (is_last_batch) {
                                            tma_store_output_chunk(smem_slot, my_src_rank, byte_off_base + off, bytes);
                                        }
                                    } else {
                                        if (is_first_batch) {
                                            tma_store_output_chunk(smem_slot, my_src_rank, byte_off_base + off, bytes);
                                            if constexpr (!kSingleNode) {
                                                if (do_rdma_stage) {
                                                    tma_store_1d<false>(
                                                        smem_slot, rdma_send_base + off, bytes, /*evict_first=*/true);
                                                }
                                            }
                                        }
                                        for (int b = 0; b < batch_len; ++b) {
                                            tma_store_1d<false>(
                                                smem_slot, dst_nvl_ptrs[b] + off, bytes, /*evict_first=*/!kRingL2Hot);
                                        }
                                    }
                                    tma_commit_group();
                                }
                                if constexpr (kDirectOpt) {
                                    if (is_last_batch) {
                                        tma_store_wait<0>();
                                        for (uint32_t c = 0; c < num_chunks; ++c) {
                                            const uint32_t done_stage =
                                                (slot_base_iter + c) % static_cast<uint32_t>(kStages);
                                            mbarrier_arrive(&s_meta[0].empty[done_stage]);
                                        }
                                        store_iter = slot_base_iter + num_chunks;
                                    }
                                    tma_store_wait_complete<0>();
                                } else {
                                    tma_store_wait_complete<0>();
                                    if (is_last_batch) {
                                        for (uint32_t c = 0; c < num_chunks; ++c) {
                                            const uint32_t done_stage =
                                                (slot_base_iter + c) % static_cast<uint32_t>(kStages);
                                            mbarrier_arrive(&s_meta[0].empty[done_stage]);
                                        }
                                        store_iter = slot_base_iter + num_chunks;
                                    }
                                }
                            } else {
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                                    const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                                    mbarrier_wait_parity(&s_meta[0].full[stage], phase);

                                    const uint8_t* smem_slot =
                                        s_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                    const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                    const int bytes = static_cast<int>(
                                        ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));

                                    if constexpr (kDirectOpt) {
                                        for (int b = 0; b < batch_len; ++b) {
                                            tma_store_1d<false>(
                                                smem_slot, dst_nvl_ptrs[b] + off, bytes, /*evict_first=*/!kRingL2Hot);
                                        }
                                        if (is_first_batch) {
                                            if constexpr (!kSingleNode) {
                                                if (do_rdma_stage) {
                                                    tma_store_1d<false>(
                                                        smem_slot, rdma_send_base + off, bytes, /*evict_first=*/true);
                                                }
                                            }
                                        }
                                        if (is_last_batch) {
                                            tma_store_output_chunk(smem_slot, my_src_rank, byte_off_base + off, bytes);
                                        }
                                    } else {
                                        if (is_first_batch) {
                                            tma_store_output_chunk(smem_slot, my_src_rank, byte_off_base + off, bytes);
                                            if constexpr (!kSingleNode) {
                                                if (do_rdma_stage) {
                                                    tma_store_1d<false>(
                                                        smem_slot, rdma_send_base + off, bytes, /*evict_first=*/true);
                                                }
                                            }
                                        }
                                        for (int b = 0; b < batch_len; ++b) {
                                            tma_store_1d<false>(
                                                smem_slot, dst_nvl_ptrs[b] + off, bytes, /*evict_first=*/!kRingL2Hot);
                                        }
                                    }
                                    tma_commit_group();

                                    if (c >= static_cast<uint32_t>(kStoreDepth)) {
                                        tma_store_wait<kStoreDepth>();
                                        const uint32_t done_stage =
                                            (store_iter - static_cast<uint32_t>(kStoreDepth))
                                            % static_cast<uint32_t>(kStages);
                                        mbarrier_arrive(&s_meta[0].empty[done_stage]);
                                    }
                                    ++store_iter;
                                }
                                if constexpr (kDirectOpt) {
                                    tma_store_wait<0>();
                                    const uint32_t tail =
                                        ag_min<uint32_t>(num_chunks, static_cast<uint32_t>(kStoreDepth));
                                    for (uint32_t t = 0; t < tail; ++t) {
                                        const uint32_t done_stage =
                                            (store_iter - tail + t) % static_cast<uint32_t>(kStages);
                                        mbarrier_arrive(&s_meta[0].empty[done_stage]);
                                    }
                                    tma_store_wait_complete<0>();
                                } else {
                                    tma_store_wait_complete<0>();
                                    const uint32_t tail =
                                        ag_min<uint32_t>(num_chunks, static_cast<uint32_t>(kStoreDepth));
                                    for (uint32_t t = 0; t < tail; ++t) {
                                        const uint32_t done_stage =
                                            (store_iter - tail + t) % static_cast<uint32_t>(kStages);
                                        mbarrier_arrive(&s_meta[0].empty[done_stage]);
                                    }
                                }
                            }

                            if constexpr (!kSingleNode) {
                                if (is_first_batch && do_rdma_stage) {
                                    tma_store_gmem_fence<2>();
                                    ncclGin gin = make_gin();
                                    ncclTeam world = ncclTeamWorld(dev_comm);
                                    const uint64_t rslot = rdma_push_seq % static_cast<uint64_t>(kRdmaRing);
                                    gin.put(world, rdma_next_rank,
                                            gin_win, buf.rdma_recv_offset(rslot, 0),
                                            gin_win, buf.rdma_send_offset(rslot, 0),
                                            bytes_local, ncclGin_SignalInc{r_data_sig_0});
                                } else {
                                    tma_store_gmem_fence<1>();
                                    fence_release_sys();
                                }
                            } else {
                                tma_store_gmem_fence<1>();
                                fence_release_sys();
                            }
                        }

                        __syncwarp();
                        for (int b = lane_id; b < batch_len; b += 32) {
                            const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k0 + b);
                            const int dst_local = (local_rank + d) % kNumLocalRanks;
                            uint64_t* dst_ready =
                                nvl_p2p_u64(my_data_ready, buf.gin_base, s_p2p, dst_local) + local_rank;
                            st_relaxed_sys_global(dst_ready, want_sig);
                        }
                        __syncwarp();
                    }

                    if constexpr (!kSingleNode) {
                        if (from_rdma && lane_id == 0) {
                            ncclGin gin = make_gin();
                            ncclTeam world = ncclTeamWorld(dev_comm);
                            gin.signal(world, rdma_prev_rank, ncclGin_SignalInc{r_ack_sig_0});
                        }
                    }
                });
            if (lane_id == 0) {
                tma_store_wait_complete<0>();
                tma_store_gmem_fence<1>();
            }
        } else if (warp_id == 2) {
            // Warp 2: Recv TMA Load with Multi-Word Bitset Out-of-Order Polling on local HBM.
            if (lane_id == 0) {
                uint8_t* recv_ring_buf = s_ring_buf
                    + static_cast<size_t>(kStages) * static_cast<size_t>(kChunkBytes);
                uint32_t recv_load_iter = 0;
                for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                    direct_base_slot, total_direct_slots,
                    [&](uint64_t s, int /*n*/, uint64_t /*rdma_push_seq*/, uint64_t /*rdma_recv_seq*/, uint64_t nvl_step) {
                        uint64_t byte_off_base = 0;
                        size_t bytes_local = 0;
                        get_direct_slot(s, byte_off_base, bytes_local);
                        if (bytes_local == 0) return;

                        const int m = static_cast<int>(nvl_step % static_cast<uint64_t>(kDirectRing));
                        const uint64_t want_sig = nvl_step + 1ull;
                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(bytes_local, kChunkBytes));

                        AgBitset<kNlrWords> done_bits;
                        done_bits.clear();
                        int done_cnt = 0;
                        auto bt = clock64();
                        while (done_cnt < kNumLocalRanks - 1) {
                            bool progressed = false;
                            for (int k = 0; k < kNumLocalRanks - 1; ++k) {
                                const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                                const int src_local = (local_rank - d + kNumLocalRanks) % kNumLocalRanks;
                                if (done_bits.test(src_local)) continue;
                                if (ld_acquire_sys_global(my_data_ready + src_local) < want_sig) continue;
                                done_bits.set(src_local);
                                ++done_cnt;
                                progressed = true;
                                const uint8_t* recv_base = direct_nvl_slot(m, src_local);
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                    const int bytes = static_cast<int>(
                                        ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                    const uint32_t stage = recv_load_iter % static_cast<uint32_t>(kStages);
                                    const uint32_t phase =
                                        (recv_load_iter / static_cast<uint32_t>(kStages)) & 1u;
                                    mbarrier_wait_parity(&s_meta[1].empty[stage], phase);
                                    if (c == 0u) {
                                        s_recv_peer_ring[0][stage] = src_local;
                                    }
                                    uint8_t* smem_slot =
                                        recv_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                    mbarrier_arrive_and_expect_tx(&s_meta[1].full[stage], bytes);
                                    tma_load_1d(smem_slot, recv_base + off, &s_meta[1].full[stage],
                                                bytes, /*evict_first=*/true);
                                    ++recv_load_iter;
                                }
                            }
                            if (progressed) {
                                bt = clock64();
                            } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                printf("[rank %d dev %d sm %u] ag_tma_direct data_ready timeout want=%lu done=%d/%d low64=0x%lx\n",
                                       rank, cuda_device_id, sm_id,
                                       static_cast<unsigned long>(want_sig),
                                       done_cnt, kNumLocalRanks - 1,
                                       static_cast<unsigned long>(done_bits.low64()));
                                __trap();
                            }
                        }
                    });
            }
        } else {
            // Warp 3: Recv TMA Store with kStoreDepth + Coalesced Batch Local-HBM Ack Push.
            uint8_t* recv_ring_buf = s_ring_buf
                + static_cast<size_t>(kStages) * static_cast<size_t>(kChunkBytes);
            uint32_t recv_store_iter = 0;
            for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                direct_base_slot, total_direct_slots,
                [&](uint64_t s, int n, uint64_t /*rdma_push_seq*/, uint64_t /*rdma_recv_seq*/, uint64_t nvl_step) {
                    uint64_t byte_off_base = 0;
                    size_t bytes_local = 0;
                    get_direct_slot(s, byte_off_base, bytes_local);
                    const int src_node = (node_id - n + kNumNodes) % kNumNodes;
                    const uint64_t want_sig = nvl_step + 1ull;
                    const uint32_t num_chunks = (bytes_local == 0)
                        ? 0u
                        : static_cast<uint32_t>(ceil_div<size_t>(bytes_local, kChunkBytes));

                    if (lane_id == 0) {
                        if (num_chunks == 0u) {
                            for (int k = 0; k < kNumLocalRanks - 1; ++k) {
                                const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                                const int src_local = (local_rank - d + kNumLocalRanks) % kNumLocalRanks;
                                wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                    want_sig, my_data_ready + src_local,
                                    node_id * kNumLocalRanks + src_local,
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }
                        } else {
                            for (int p = 0; p < kNumLocalRanks - 1; ++p) {
                                int src_local = 0;
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const uint32_t stage = recv_store_iter % static_cast<uint32_t>(kStages);
                                    const uint32_t phase =
                                        (recv_store_iter / static_cast<uint32_t>(kStages)) & 1u;
                                    mbarrier_wait_parity(&s_meta[1].full[stage], phase);
                                    if (c == 0u) {
                                        src_local = s_recv_peer_ring[0][stage];
                                    }
                                    const int src_rank = src_node * kNumLocalRanks + src_local;
                                    const uint8_t* smem_slot =
                                        recv_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                    const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                    const int bytes = static_cast<int>(
                                        ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                    tma_store_output_chunk(smem_slot, src_rank, byte_off_base + off, bytes);
                                    tma_commit_group();
                                    if (recv_store_iter >= static_cast<uint32_t>(kStoreDepth)) {
                                        tma_store_wait<kStoreDepth>();
                                        const uint32_t done_stage =
                                            (recv_store_iter - static_cast<uint32_t>(kStoreDepth))
                                            % static_cast<uint32_t>(kStages);
                                        mbarrier_arrive(&s_meta[1].empty[done_stage]);
                                    }
                                    ++recv_store_iter;
                                }
                            }
                        }
                        fence_release_sys();
                    }
                    __syncwarp();
                    for (int p = lane_id; p < kNumLocalRanks - 1; p += 32) {
                        const int ack_peer = (local_rank + 1 + p) % kNumLocalRanks;
                        uint64_t* peer_ack =
                            nvl_p2p_u64(my_ack, buf.gin_base, s_p2p, ack_peer) + local_rank;
                        st_relaxed_sys_global(peer_ack, want_sig);
                    }
                    __syncwarp();
                });
            if (lane_id == 0 && recv_store_iter > 0u) {
                tma_store_wait_complete<0>();
                tma_store_gmem_fence<1>();
                const uint32_t tail =
                    ag_min<uint32_t>(recv_store_iter, static_cast<uint32_t>(kStoreDepth));
                for (uint32_t t = 0; t < tail; ++t) {
                    const uint32_t done_stage =
                        (recv_store_iter - tail + t) % static_cast<uint32_t>(kStages);
                    mbarrier_arrive(&s_meta[1].empty[done_stage]);
                }
            }
        }

        __syncthreads();
        const uint64_t final_direct_ack =
            (direct_base_slot + total_direct_slots) * static_cast<uint64_t>(kNumNodes);
        for (int p = static_cast<int>(threadIdx.x); p < kNumLocalRanks - 1; p += static_cast<int>(blockDim.x)) {
            const int dst_local = (local_rank + 1 + p) % kNumLocalRanks;
            wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                final_direct_ack, my_ack + dst_local,
                node_id * kNumLocalRanks + dst_local,
                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            if constexpr (!kSingleNode) {
                ncclGin gin = make_gin();
                const uint64_t final_rdma_acks =
                    (direct_base_slot + total_direct_slots) * static_cast<uint64_t>(kNumNodes - 1);
                wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                    gin, r_ack_sig_0, final_rdma_acks, rdma_next_rank, "direct_rdma_final_ack",
                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            }
            st_na_global(my_direct_gstart, direct_base_slot + total_direct_slots);
        }
        return;
    }

    // ======================================================================
    // Meet-in-the-Middle Bidirectional Dual-Ring TMA (Single-Node, Nlr >= 3)
    //   WG 0 runs kPushesWg0 = N/2 hops in +dir (writes own + N/2 peers).
    //   WG 1 runs kPushesWg1 = (N-1)-N/2 hops in -dir (writes remaining peers).
    //   Halves hop count, saturates both TX/RX directions, 100% L2-hot staging.
    // ======================================================================
    if constexpr (kRingBidirDual) {
        constexpr size_t kDualWinSlotBytes = kUseRingWin ? kWinSlotBytes : kSlotBytes;
        constexpr size_t kDualWinSubBytes = kUseRingWin ? kWinSubSlotBytes : kSubSlotBytes;
        constexpr int kDualRingDepth = kUseRingWin ? kEffWinNvlRing : kNvlRing;
        constexpr uint64_t kDualMaxSlotF4 = static_cast<uint64_t>(kDualWinSubBytes / sizeof(int4));
        const uint64_t dual_slot_f4 =
            (eff_slot_f4 > 0ull && eff_slot_f4 <= kDualMaxSlotF4) ? eff_slot_f4 : kDualMaxSlotF4;
        const uint64_t total_dual_slots = ceil_div<uint64_t>(per_sm_f4_max, dual_slot_f4);
        const uint64_t unrolled_dual = my_work_f4 / dual_slot_f4;
        const uint64_t tail_dual = my_work_f4 - unrolled_dual * dual_slot_f4;

        auto get_dual_slot = [&](uint64_t s, uint64_t& byte_off_base, size_t& bytes_local) {
            const uint64_t slot_f4_local =
                (s < unrolled_dual) ? dual_slot_f4 : ((s == unrolled_dual) ? tail_dual : 0ull);
            byte_off_base = (smf4start + s * dual_slot_f4) * sizeof(int4);
            bytes_local = static_cast<size_t>(slot_f4_local) * sizeof(int4);
        };

        auto dual_nvl_slot = [&](uint64_t ring_idx) -> uint8_t* {
            return buf.nvl_recv + ring_idx * kDualWinSlotBytes
                + static_cast<size_t>(wg) * kDualWinSubBytes;
        };

        constexpr int kPushesWg0 = kNumLocalRanks / 2;
        constexpr int kPushesWg1 = (kNumLocalRanks - 1) - kPushesWg0;
        static_assert(!kRingBidirDual
                      || (kPushesWg0 >= 1 && kPushesWg1 >= 1
                          && (kPushesWg0 + kPushesWg1) == (kNumLocalRanks - 1)),
                      "Invalid dual-ring hop split");

        const bool sm_flip = ((sm_id & 1u) != 0u);
        const int dir = (wg == 0) ? (sm_flip ? -1 : 1) : (sm_flip ? 1 : -1);
        const int my_pushes = (wg == 0) ? kPushesWg0 : kPushesWg1;
        const uint64_t my_pushes_u64 = static_cast<uint64_t>(my_pushes);
        const int my_next_local = (dir > 0)
            ? ((local_rank + 1) % kNumLocalRanks)
            : ((local_rank + kNumLocalRanks - 1) % kNumLocalRanks);
        const int my_prev_local = (dir > 0)
            ? ((local_rank + kNumLocalRanks - 1) % kNumLocalRanks)
            : ((local_rank + 1) % kNumLocalRanks);
        const int my_next_rank = node_id * kNumLocalRanks + my_next_local;
        const int my_prev_rank = node_id * kNumLocalRanks + my_prev_local;

        uint64_t* dual_sigs = ag_dual_ring_sig_block_local(signal_buffer, sm_id);
        uint64_t* my_data_local = dual_sigs + wg * 2 + 0;
        uint64_t* my_ack_local = dual_sigs + wg * 2 + 1;
        uint64_t* dual_gstart_ptr = dual_sigs + 4;
        uint64_t* my_data_at_next = nvl_p2p_u64(my_data_local, buf.gin_base, s_p2p, my_next_local);
        uint64_t* my_ack_at_prev = nvl_p2p_u64(my_ack_local, buf.gin_base, s_p2p, my_prev_local);
        const uint64_t dual_base_slot = __ldg(dual_gstart_ptr);

        constexpr uint64_t kDualWin = kUseRingWin ? static_cast<uint64_t>(kRingWinCfg) : 1ull;

        if (!is_store_warp) {
            if (elect_one_sync()) {
                uint32_t load_iter = 0;
                for (uint64_t base_s = 0; base_s < total_dual_slots; base_s += kDualWin) {
                    const uint64_t cur_w = ag_min<uint64_t>(kDualWin, total_dual_slots - base_s);
                    const uint64_t win_base = (dual_base_slot + base_s) * my_pushes_u64;
                    for (int k = 0; k <= my_pushes; ++k) {
                        for (uint64_t wi = 0; wi < cur_w; ++wi) {
                            const uint64_t s = base_s + wi;
                            uint64_t byte_off_base = 0;
                            size_t bytes_local = 0;
                            get_dual_slot(s, byte_off_base, bytes_local);
                            if (bytes_local == 0) continue;
                            const uint32_t num_chunks = static_cast<uint32_t>(
                                ceil_div<size_t>(bytes_local, kChunkBytes));

                            const uint8_t* src_base = nullptr;
                            if (k >= 1) {
                                const uint64_t recv_seq =
                                    win_base + static_cast<uint64_t>(k - 1) * cur_w + wi;
                                wait_nvl_sig<true, kNumLocalRanks, 1>(
                                    recv_seq + 1ull, my_data_local, my_prev_rank,
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                src_base = dual_nvl_slot(recv_seq % static_cast<uint64_t>(kDualRingDepth));
                            }
                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                if (k == 0) {
                                    tma_load_input_chunk(
                                        wg_meta, wg_ring_buf, byte_off_base + off, bytes,
                                        load_iter++, /*evict_first=*/!kRingL2Hot);
                                } else {
                                    pace_jit::tma_ring_load_chunk<kStages>(
                                        wg_meta, wg_ring_buf, kChunkBytes, src_base + off,
                                        bytes, load_iter++, /*evict_first=*/true);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if (elect_one_sync()) {
                uint32_t store_iter = 0;
                for (uint64_t base_s = 0; base_s < total_dual_slots; base_s += kDualWin) {
                    const uint64_t cur_w = ag_min<uint64_t>(kDualWin, total_dual_slots - base_s);
                    const uint64_t win_base = (dual_base_slot + base_s) * my_pushes_u64;
                    for (int k = 0; k <= my_pushes; ++k) {
                        const bool from_nvl = (k >= 1);
                        const bool will_nvl_fwd = (k < my_pushes);
                        const bool write_out = (k >= 1) || (wg == 0);
                        const int src_local = ring_src_local<kNumLocalRanks>(local_rank, k, dir);
                        const int src_rank = node_id * kNumLocalRanks + src_local;

                        for (uint64_t wi = 0; wi < cur_w; ++wi) {
                            const uint64_t s = base_s + wi;
                            uint64_t byte_off_base = 0;
                            size_t bytes_local = 0;
                            get_dual_slot(s, byte_off_base, bytes_local);
                            const uint32_t num_chunks = (bytes_local == 0)
                                ? 0u
                                : static_cast<uint32_t>(ceil_div<size_t>(bytes_local, kChunkBytes));
                            const uint64_t push_seq =
                                win_base + static_cast<uint64_t>(k) * cur_w + wi;
                            const uint64_t recv_seq = (k >= 1)
                                ? (win_base + static_cast<uint64_t>(k - 1) * cur_w + wi)
                                : 0ull;

                            if (num_chunks == 0u) {
                                if (from_nvl) {
                                    wait_nvl_sig<true, kNumLocalRanks, 1>(
                                        recv_seq + 1ull, my_data_local, my_prev_rank,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                if (will_nvl_fwd) {
                                    if (push_seq + 1ull > static_cast<uint64_t>(kDualRingDepth)) {
                                        wait_nvl_sig<true, kNumLocalRanks, 1>(
                                            push_seq + 1ull - static_cast<uint64_t>(kDualRingDepth),
                                            my_ack_local, my_next_rank,
                                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    }
                                    st_release_sys_global(my_data_at_next, push_seq + 1ull);
                                }
                                if (from_nvl) {
                                    st_release_sys_global(my_ack_at_prev, recv_seq + 1ull);
                                }
                                continue;
                            }

                            uint8_t* nvl_fwd_base = nullptr;
                            if (will_nvl_fwd) {
                                if (push_seq + 1ull > static_cast<uint64_t>(kDualRingDepth)) {
                                    wait_nvl_sig<true, kNumLocalRanks, 1>(
                                        push_seq + 1ull - static_cast<uint64_t>(kDualRingDepth),
                                        my_ack_local, my_next_rank,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                uint8_t* local_equiv =
                                    dual_nvl_slot(push_seq % static_cast<uint64_t>(kDualRingDepth));
                                nvl_fwd_base =
                                    nvl_p2p_ptr(local_equiv, buf.gin_base, s_p2p, my_next_local);
                            }

                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase =
                                    (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&wg_meta.full[stage], phase);

                                const uint8_t* smem_slot =
                                    wg_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));

                                if (will_nvl_fwd) {
                                    tma_store_1d<false>(
                                        smem_slot, nvl_fwd_base + off, bytes,
                                        /*evict_first=*/!kRingL2Hot);
                                }
                                if (write_out) {
                                    tma_store_output_chunk(smem_slot, src_rank, byte_off_base + off, bytes);
                                }
                                tma_commit_group();

                                if (c >= static_cast<uint32_t>(kStoreDepth)) {
                                    tma_store_wait<kStoreDepth>();
                                    const uint32_t done_stage =
                                        (store_iter - static_cast<uint32_t>(kStoreDepth))
                                        % static_cast<uint32_t>(kStages);
                                    mbarrier_arrive(&wg_meta.empty[done_stage]);
                                }
                                ++store_iter;
                            }

                            tma_store_wait<0>();
                            const uint32_t tail =
                                ag_min<uint32_t>(num_chunks, static_cast<uint32_t>(kStoreDepth));
                            for (uint32_t t = 0; t < tail; ++t) {
                                const uint32_t done_stage =
                                    (store_iter - tail + t) % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&wg_meta.empty[done_stage]);
                            }

                            if (will_nvl_fwd) {
                                tma_store_wait_complete<0>();
                                tma_store_gmem_fence<1>();
                                st_release_sys_global(my_data_at_next, push_seq + 1ull);
                            }
                            if (from_nvl) {
                                st_release_sys_global(my_ack_at_prev, recv_seq + 1ull);
                            }
                        }
                    }
                }
                tma_store_wait_complete<0>();
                tma_store_gmem_fence<1>();
                const uint64_t final_pushes =
                    (dual_base_slot + total_dual_slots) * my_pushes_u64;
                wait_nvl_sig<true, kNumLocalRanks, 1>(
                    final_pushes, my_ack_local, my_next_rank,
                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            }
        }

        __syncthreads();
        if (threadIdx.x == 0) {
            st_na_global(dual_gstart_ptr, dual_base_slot + total_dual_slots);
        }
        return;
    }

    // Ring neighbors.
    int nvl_next_local = local_rank;
    int nvl_prev_local = local_rank;
    int dir = 1;
    ring_nvl_neighbors<kNumLocalRanks, kUseBidirectional>(
        local_rank, sm_id, nvl_next_local, nvl_prev_local, dir);
    const int nvl_next_rank = node_id * kNumLocalRanks + nvl_next_local;
    const int nvl_prev_rank = node_id * kNumLocalRanks + nvl_prev_local;

    // Buffers & signals for this (SM, WG).
    const size_t wg_buf_byte_off = static_cast<size_t>(wg) * kSubSlotBytes;
    auto win_nvl_slot = [&](uint64_t ring_idx) -> uint8_t* {
        if constexpr (kUseRingWin) {
            return buf.nvl_recv + ring_idx * kWinSlotBytes + static_cast<size_t>(wg) * kWinSubSlotBytes;
        } else {
            return buf.nvl_recv_slot(ring_idx) + wg_buf_byte_off;
        }
    };

    uint64_t* local_sigs = nvl_sig_block_local<kNumLocalRanks>(signal_buffer, sm_id);
    const int primary_sig = wg * kSigStride;
    uint64_t* nvl_data_local = local_sigs + primary_sig * 2 + 0;
    uint64_t* nvl_ack_local = local_sigs + primary_sig * 2 + 1;
    uint64_t* nvl_data_at_next = (kNumLocalRanks > 1)
        ? nvl_p2p_u64(nvl_data_local, buf.gin_base, s_p2p, nvl_next_local) : nullptr;
    uint64_t* nvl_ack_at_prev_base = (kNumLocalRanks > 1)
        ? nvl_p2p_u64(local_sigs, buf.gin_base, s_p2p, nvl_prev_local) : nullptr;
    uint64_t* nvl_ack_at_prev = (kNumLocalRanks > 1)
        ? (nvl_ack_at_prev_base + primary_sig * 2 + 1) : nullptr;

    const uint32_t r_data_sig = rdma_data_sig_idx(sm_id, static_cast<uint32_t>(wg));
    const uint32_t r_ack_sig = rdma_ack_sig_idx(sm_id, static_cast<uint32_t>(wg));

    const uint64_t sm_base_slot = __ldg(ag_ring_gstart_ptr(signal_buffer, sm_id));

    constexpr uint64_t kNvlPushesPerNodeStep = static_cast<uint64_t>(kNumLocalRanks - 1);
    constexpr uint64_t kNvlPushesPerSlot = static_cast<uint64_t>(kNumNodes) * kNvlPushesPerNodeStep;
    const uint64_t nvl_base_push = sm_base_slot * kNvlPushesPerSlot;

    if (!is_store_warp) {
        // ==================================================================
        // Dedicated TMA Load Warp (one per WG)
        // ==================================================================
        if (elect_one_sync()) {
            uint32_t load_iter = 0;
            if constexpr (kUseRingWin) {
                constexpr uint64_t kWin = static_cast<uint64_t>(kRingWinCfg);
                for (uint64_t base_s = 0; base_s < total_slots_for_sm; base_s += kWin) {
                    const uint64_t cur_w = ag_min<uint64_t>(kWin, total_slots_for_sm - base_s);
                    const uint64_t win_nvl_base = (sm_base_slot + base_s) * kNvlPushesPerNodeStep;
                    for (int k = 0; k < kNumLocalRanks; ++k) {
                        for (uint64_t wi = 0; wi < cur_w; ++wi) {
                            const uint64_t s = base_s + wi;
                            uint64_t byte_off_base = 0;
                            size_t bytes_local = 0;
                            get_wg_slice(s, byte_off_base, bytes_local);
                            if (bytes_local == 0) continue;
                            const uint32_t num_chunks = static_cast<uint32_t>(
                                ceil_div<size_t>(bytes_local, kChunkBytes));

                            const uint8_t* src_base = nullptr;
                            if (k >= 1) {
                                const uint64_t nvl_recv_seq =
                                    win_nvl_base + static_cast<uint64_t>(k - 1) * cur_w + wi;
                                wait_nvl_sig<true, kNumLocalRanks, 1>(
                                    nvl_recv_seq + 1ull, nvl_data_local, nvl_prev_rank,
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                src_base = win_nvl_slot(nvl_recv_seq % static_cast<uint64_t>(kEffWinNvlRing));
                            }
                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                if (k == 0) {
                                    tma_load_input_chunk(
                                        wg_meta, wg_ring_buf, byte_off_base + off, bytes,
                                        load_iter++, /*evict_first=*/true);
                                } else {
                                    pace_jit::tma_ring_load_chunk<kStages>(
                                        wg_meta, wg_ring_buf, kChunkBytes, src_base + off,
                                        bytes, load_iter++, /*evict_first=*/true);
                                }
                            }
                        }
                    }
                }
            } else {
                for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                    sm_base_slot, total_slots_for_sm,
                    [&](uint64_t s, int n, uint64_t /*rdma_push_seq*/, uint64_t rdma_recv_seq, uint64_t nvl_step) {
                        uint64_t byte_off_base = 0;
                        size_t bytes_local = 0;
                        get_wg_slice(s, byte_off_base, bytes_local);
                        if (bytes_local == 0) {
                            // Empty padded sub-slot: Store warp directly advances peer signals.
                            return;
                        }
                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(bytes_local, kChunkBytes));

                        for (int k = 0; k < kNumLocalRanks; ++k) {
                            const uint8_t* src_base = nullptr;
                            if (n == 0 && k == 0) {
                                src_base = input_u8 + byte_off_base;
                            } else if (k == 0) {
                                if constexpr (!kSingleNode) {
                                    ncclGin gin = make_gin();
                                    wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                        gin, r_data_sig, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    src_base = buf.rdma_recv_slot(rdma_recv_seq % static_cast<uint64_t>(kRdmaRing))
                                        + wg_buf_byte_off;
                                }
                            } else {
                                if constexpr (kNumLocalRanks > 1) {
                                    const uint64_t nvl_recv_seq = nvl_step * kNvlPushesPerNodeStep
                                        + static_cast<uint64_t>(k - 1);
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        nvl_recv_seq + 1ull, nvl_data_local, nvl_prev_rank,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    src_base = buf.nvl_recv_slot(nvl_recv_seq % static_cast<uint64_t>(kNvlRing))
                                        + wg_buf_byte_off;
                                }
                            }

                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                if (n == 0 && k == 0) {
                                    tma_load_input_chunk(wg_meta, wg_ring_buf, byte_off_base + off, bytes, load_iter++);
                                } else {
                                    pace_jit::tma_ring_load_chunk<kStages>(
                                        wg_meta, wg_ring_buf, kChunkBytes, src_base + off,
                                        bytes, load_iter++, /*evict_first=*/true);
                                }
                            }
                        }
                    });
            }
        }
    } else {
        // ==================================================================
        // Dedicated TMA Store + Peer Signal/Ack + RDMA Put Warp (one per WG)
        // ==================================================================
        if (elect_one_sync()) {
            uint32_t store_iter = 0;

            constexpr uint64_t kRingAckDepth = static_cast<uint64_t>(kEffWinNvlRing);
            auto wait_nvl_ack_fn = [&](uint64_t nvl_push_after) {
                if constexpr (kNumLocalRanks > 1) {
                    if (nvl_push_after > kRingAckDepth) {
                        const uint64_t ack_target = nvl_push_after - kRingAckDepth;
                        if constexpr (kSingleNode && kSigStride > 1) {
                            if (ack_target <= nvl_base_push) {
                                #pragma unroll
                                for (int d = 0; d < kSigStride; ++d) {
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        ack_target, local_sigs + (primary_sig + d) * 2 + 1, nvl_next_rank,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                return;
                            }
                        }
                        wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                            ack_target, nvl_ack_local, nvl_next_rank,
                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                    }
                }
            };

            constexpr bool kNeedGinLock = (kTmaWG > 1) && (kAgGinOpt != 1);

            auto post_gin_put = [&](uint64_t rslot, size_t put_bytes) {
                if constexpr (!kSingleNode) {
                    ncclGin gin = make_gin();
                    ncclTeam world = ncclTeamWorld(dev_comm);
                    if constexpr (kNeedGinLock) gin_lock(&s_gin_lock);
                    gin.put(world, rdma_next_rank,
                            gin_win, buf.rdma_recv_offset(rslot, wg_buf_byte_off),
                            gin_win, buf.rdma_send_offset(rslot, wg_buf_byte_off),
                            put_bytes, ncclGin_SignalInc{r_data_sig});
                    if constexpr (kNeedGinLock) gin_unlock(&s_gin_lock);
                }
            };

            auto post_gin_signal = [&](int peer_rank, uint32_t sig_idx) {
                if constexpr (!kSingleNode) {
                    ncclGin gin = make_gin();
                    ncclTeam world = ncclTeamWorld(dev_comm);
                    if constexpr (kNeedGinLock) gin_lock(&s_gin_lock);
                    gin.signal(world, peer_rank, ncclGin_SignalInc{sig_idx});
                    if constexpr (kNeedGinLock) gin_unlock(&s_gin_lock);
                }
            };

            if constexpr (kUseRingWin) {
                constexpr uint64_t kWin = static_cast<uint64_t>(kRingWinCfg);
                for (uint64_t base_s = 0; base_s < total_slots_for_sm; base_s += kWin) {
                    const uint64_t cur_w = ag_min<uint64_t>(kWin, total_slots_for_sm - base_s);
                    const uint64_t win_nvl_base = (sm_base_slot + base_s) * kNvlPushesPerNodeStep;
                    for (int k = 0; k < kNumLocalRanks; ++k) {
                        const bool from_nvl = (k >= 1);
                        const bool will_nvl_fwd = (k < kNumLocalRanks - 1);
                        const int src_local = ring_src_local<kNumLocalRanks>(local_rank, k, dir);
                        const int src_rank = node_id * kNumLocalRanks + src_local;

                        for (uint64_t wi = 0; wi < cur_w; ++wi) {
                            const uint64_t s = base_s + wi;
                            uint64_t byte_off_base = 0;
                            size_t bytes_local = 0;
                            get_wg_slice(s, byte_off_base, bytes_local);
                            const uint32_t num_chunks = (bytes_local == 0)
                                ? 0u
                                : static_cast<uint32_t>(ceil_div<size_t>(bytes_local, kChunkBytes));
                            const uint64_t nvl_push_seq =
                                win_nvl_base + static_cast<uint64_t>(k) * cur_w + wi;
                            const uint64_t nvl_recv_seq = (k >= 1)
                                ? (win_nvl_base + static_cast<uint64_t>(k - 1) * cur_w + wi)
                                : 0ull;

                            if (num_chunks == 0u) {
                                if (from_nvl) {
                                    wait_nvl_sig<true, kNumLocalRanks, 1>(
                                        nvl_recv_seq + 1ull, nvl_data_local, nvl_prev_rank,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                if (will_nvl_fwd) {
                                    wait_nvl_ack_fn(nvl_push_seq + 1ull);
                                    st_release_sys_global(nvl_data_at_next, nvl_push_seq + 1ull);
                                }
                                if (from_nvl) {
                                    st_release_sys_global(nvl_ack_at_prev, nvl_recv_seq + 1ull);
                                }
                                continue;
                            }

                            uint8_t* nvl_fwd_base = nullptr;
                            if (will_nvl_fwd) {
                                wait_nvl_ack_fn(nvl_push_seq + 1ull);
                                uint8_t* local_equiv =
                                    win_nvl_slot(nvl_push_seq % static_cast<uint64_t>(kEffWinNvlRing));
                                nvl_fwd_base =
                                    nvl_p2p_ptr(local_equiv, buf.gin_base, s_p2p, nvl_next_local);
                            }

                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase =
                                    (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&wg_meta.full[stage], phase);

                                const uint8_t* smem_slot =
                                    wg_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));

                                if (will_nvl_fwd) {
                                    tma_store_1d<false>(
                                        smem_slot, nvl_fwd_base + off, bytes,
                                        /*evict_first=*/!kRingL2Hot);
                                }
                                tma_store_output_chunk(smem_slot, src_rank, byte_off_base + off, bytes);
                                tma_commit_group();

                                if (c >= static_cast<uint32_t>(kStoreDepth)) {
                                    tma_store_wait<kStoreDepth>();
                                    const uint32_t done_stage =
                                        (store_iter - static_cast<uint32_t>(kStoreDepth))
                                        % static_cast<uint32_t>(kStages);
                                    mbarrier_arrive(&wg_meta.empty[done_stage]);
                                }
                                ++store_iter;
                            }

                            tma_store_wait<0>();
                            const uint32_t tail =
                                ag_min<uint32_t>(num_chunks, static_cast<uint32_t>(kStoreDepth));
                            for (uint32_t t = 0; t < tail; ++t) {
                                const uint32_t done_stage =
                                    (store_iter - tail + t) % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&wg_meta.empty[done_stage]);
                            }

                            if (will_nvl_fwd) {
                                tma_store_wait_complete<0>();
                                tma_store_gmem_fence<1>();
                                st_release_sys_global(nvl_data_at_next, nvl_push_seq + 1ull);
                            }
                            if (from_nvl) {
                                st_release_sys_global(nvl_ack_at_prev, nvl_recv_seq + 1ull);
                            }
                        }
                    }
                }
            } else {
                for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                    sm_base_slot, total_slots_for_sm,
                    [&](uint64_t s, int n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq, uint64_t nvl_step) {
                        uint64_t byte_off_base = 0;
                        size_t bytes_local = 0;
                        get_wg_slice(s, byte_off_base, bytes_local);
                        const uint32_t num_chunks = (bytes_local == 0)
                            ? 0u
                            : static_cast<uint32_t>(ceil_div<size_t>(bytes_local, kChunkBytes));

                        const int src_node = rdma_ccw
                            ? ((node_id + n) % kNumNodes)
                            : ((node_id - n + kNumNodes) % kNumNodes);
                        const bool will_rdma_node = (!kSingleNode) && (n < kNumNodes - 1);

                        for (int k = 0; k < kNumLocalRanks; ++k) {
                            const bool from_rdma = (!kSingleNode) && (n >= 1) && (k == 0);
                            const bool from_nvl = (kNumLocalRanks > 1) && (k >= 1);
                            const bool will_nvl_fwd = (kNumLocalRanks > 1) && (k < kNumLocalRanks - 1);
                            const bool do_rdma_stage = will_rdma_node && (k == 0);

                            const uint64_t nvl_push_seq = (kNumLocalRanks > 1)
                                ? (nvl_step * kNvlPushesPerNodeStep + static_cast<uint64_t>(k))
                                : 0ull;
                            const uint64_t nvl_recv_seq = (kNumLocalRanks > 1 && k >= 1)
                                ? (nvl_step * kNvlPushesPerNodeStep + static_cast<uint64_t>(k - 1))
                                : 0ull;

                            // Empty padded sub-slot: advance signal protocol directly in Store warp.
                            if (num_chunks == 0u) {
                                if constexpr (!kSingleNode) {
                                    ncclGin gin = make_gin();
                                    if (from_rdma) {
                                        wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                            gin, r_data_sig, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    }
                                    if constexpr (kNumLocalRanks > 1) {
                                        if (from_nvl) {
                                            wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                                nvl_recv_seq + 1ull, nvl_data_local, nvl_prev_rank,
                                                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                        }
                                        if (will_nvl_fwd) {
                                            wait_nvl_ack_fn(nvl_push_seq + 1ull);
                                        }
                                    }
                                    if (do_rdma_stage && (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing))) {
                                        wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                            gin, r_ack_sig, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                                            rdma_next_rank, "rdma_ack",
                                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    }
                                    if (do_rdma_stage) {
                                        post_gin_signal(rdma_next_rank, r_data_sig);
                                    }
                                    if constexpr (kNumLocalRanks > 1) {
                                        if (will_nvl_fwd) {
                                            st_release_sys_global(nvl_data_at_next, nvl_push_seq + 1ull);
                                        }
                                    }
                                    if (from_rdma) {
                                        post_gin_signal(rdma_prev_rank, r_ack_sig);
                                    }
                                    if constexpr (kNumLocalRanks > 1) {
                                        if (from_nvl) {
                                            st_release_sys_global(nvl_ack_at_prev, nvl_recv_seq + 1ull);
                                        }
                                    }
                                } else {
                                    if (from_nvl) {
                                        wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                            nvl_recv_seq + 1ull, nvl_data_local, nvl_prev_rank,
                                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    }
                                    if (will_nvl_fwd) {
                                        wait_nvl_ack_fn(nvl_push_seq + 1ull);
                                        st_release_sys_global(nvl_data_at_next, nvl_push_seq + 1ull);
                                    }
                                    if (from_nvl) {
                                        st_release_sys_global(nvl_ack_at_prev, nvl_recv_seq + 1ull);
                                    }
                                }
                                continue;
                            }

                            // Wait destination slot acks BEFORE reading chunk 0 (overlaps with Load warp!).
                            uint8_t* nvl_fwd_base = nullptr;
                            if constexpr (kNumLocalRanks > 1) {
                                if (will_nvl_fwd) {
                                    wait_nvl_ack_fn(nvl_push_seq + 1ull);
                                    uint8_t* local_equiv = buf.nvl_recv_slot(nvl_push_seq % static_cast<uint64_t>(kNvlRing))
                                        + wg_buf_byte_off;
                                    nvl_fwd_base = nvl_p2p_ptr(local_equiv, buf.gin_base, s_p2p, nvl_next_local);
                                }
                            }

                            uint8_t* rdma_send_base = nullptr;
                            if constexpr (!kSingleNode) {
                                if (do_rdma_stage) {
                                    if (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing)) {
                                        ncclGin gin = make_gin();
                                        wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                            gin, r_ack_sig, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                                            rdma_next_rank, "rdma_ack",
                                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    }
                                    rdma_send_base = buf.rdma_send_slot(rdma_push_seq % static_cast<uint64_t>(kRdmaRing))
                                        + wg_buf_byte_off;
                                }
                            }

                            const int src_local = ring_src_local<kNumLocalRanks>(local_rank, k, dir);
                            const int src_rank = src_node * kNumLocalRanks + src_local;

                            // Fanout streaming TMA stores from smem ring (evict_first=true everywhere).
                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&wg_meta.full[stage], phase);

                                const uint8_t* smem_slot = wg_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));

                                if constexpr (!kSingleNode) {
                                    if (do_rdma_stage) {
                                        tma_store_1d<false>(smem_slot, rdma_send_base + off, bytes, /*evict_first=*/true);
                                    }
                                }
                                if (will_nvl_fwd) {
                                    tma_store_1d<false>(
                                        smem_slot, nvl_fwd_base + off, bytes, /*evict_first=*/!kRingL2Hot);
                                }
                                tma_store_output_chunk(smem_slot, src_rank, byte_off_base + off, bytes);
                                tma_commit_group();

                                if (c >= static_cast<uint32_t>(kStoreDepth)) {
                                    tma_store_wait<kStoreDepth>();
                                    const uint32_t done_stage =
                                        (store_iter - static_cast<uint32_t>(kStoreDepth))
                                        % static_cast<uint32_t>(kStages);
                                    mbarrier_arrive(&wg_meta.empty[done_stage]);
                                }
                                ++store_iter;
                            }

                            // Release all trailing in-flight smem stages once TMA store finishes reading smem.
                            tma_store_wait<0>();
                            const uint32_t tail =
                                ag_min<uint32_t>(num_chunks, static_cast<uint32_t>(kStoreDepth));
                            for (uint32_t t = 0; t < tail; ++t) {
                                const uint32_t done_stage =
                                    (store_iter - tail + t) % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&wg_meta.empty[done_stage]);
                            }

                            // Ensure remote NVL / RDMA staging writes are visible before signaling peers:
                            //   - NVLink-only: lightweight fence.proxy.async.global (<1>) + st_release_sys_global.
                            //   - RDMA stage: full .sys fence (<2>) before gin.put so the NIC sees staged data.
                            if (will_nvl_fwd || do_rdma_stage) {
                                tma_store_wait_complete<0>();
                                if constexpr (!kSingleNode) {
                                    if (do_rdma_stage) {
                                        tma_store_gmem_fence<2>();
                                        post_gin_put(rdma_push_seq % static_cast<uint64_t>(kRdmaRing), bytes_local);
                                    } else {
                                        tma_store_gmem_fence<1>();
                                    }
                                } else {
                                    tma_store_gmem_fence<1>();
                                }
                                if constexpr (kNumLocalRanks > 1) {
                                    if (will_nvl_fwd) {
                                        st_release_sys_global(nvl_data_at_next, nvl_push_seq + 1ull);
                                    }
                                }
                            }

                            // Ack prev: all TMA loads from rdma_recv / nvl_recv completed before
                            // the last chunk's mbarrier_wait_parity returned.
                            if constexpr (!kSingleNode) {
                                if (from_rdma) {
                                    post_gin_signal(rdma_prev_rank, r_ack_sig);
                                }
                            }
                            if constexpr (kNumLocalRanks > 1) {
                                if (from_nvl) {
                                    st_release_sys_global(nvl_ack_at_prev, nvl_recv_seq + 1ull);
                                }
                            }
                        }
                    });
            }

            // Drain final local output TMA stores before kernel exit.
            tma_store_wait_complete<0>();
            tma_store_gmem_fence<1>();

            // Keep secondary NVL ack counters synchronized on single-node so a subsequent
            // ThreadCopy kWG=4 call on this AGComm sees up-to-date acks, and ensure peer
            // has consumed all our NVL pushes before exit so cross-backend transitions are race-free.
            if constexpr (kSingleNode && kNumLocalRanks > 1) {
                const uint64_t final_nvl_acks = (sm_base_slot + total_slots_for_sm) * kNvlPushesPerSlot;
                if constexpr (kSigStride > 1) {
                    #pragma unroll
                    for (int d = 1; d < kSigStride; ++d) {
                        st_release_sys_global(nvl_ack_at_prev_base + (primary_sig + d) * 2 + 1, final_nvl_acks);
                    }
                }
                wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                    final_nvl_acks, nvl_ack_local, nvl_next_rank,
                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            }
            if constexpr (!kSingleNode) {
                ncclGin gin = make_gin();
                const uint64_t final_rdma_acks =
                    (sm_base_slot + total_slots_for_sm) * static_cast<uint64_t>(kNumNodes - 1);
                wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                    gin, r_ack_sig, final_rdma_acks, rdma_next_rank, "rdma_ring_final_ack",
                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        st_na_global(ag_ring_gstart_ptr(signal_buffer, sm_id), sm_base_slot + total_slots_for_sm);
    }
#else
    (void)input_ptr;
    (void)output_ptr;
    (void)tensor_bytes;
    (void)args_gpu;
    (void)num_tensors;
    (void)gin_win;
    (void)gin_buffer;
    (void)signal_buffer;
    (void)eff_slot_f4;
    (void)rank;
    (void)dev_comm;
    (void)arrival_sig_base;
    (void)round_n;
    (void)cuda_device_id;
    asm volatile("trap;");
#endif
}
