#pragma once

#include <cstddef>
#include <cstdint>
#include <pace_jit/ag/ag_common.cuh>

// ==========================================================================
// DeepJIT Multi-WG TMA 1D Ring AllGather Kernel (Hopper sm_90+ / Blackwell sm_100+/sm_103+)
//
// Expects compile-time constexpr constants injected by ag_ring.cpp:
//   kNumLocalRanks, kNumRanks, kNumNodes, kSingleNode,
//   kNvlRing, kRdmaRing, kSlotBytes, kChunkBytes, kStages, kTmaWG, kUseBidirectional
//
// Architecture (Wave 3 tuned):
//   - kTmaWG independent TMA Warp-Groups per CTA (default kTmaWG = 2 -> 4 warps = 128 threads):
//     each WG has 1 dedicated TMA Load warp + 1 dedicated TMA Store warp, its own
//     kStages x 16 KB smem ring, its own sub-slot buffer slice, and its own NVL/GIN signals.
//   - Pipelined smem release via wait_group.read 1 (tma_store_wait<1>).
//   - Lightweight fence.proxy.async.global (tma_store_gmem_fence<1>) on NVLink hops,
//     full .sys fence (tma_store_gmem_fence<2>) only before multi-node gin.put.
//   - Streaming evict_first=true on all TMA loads and stores (no L2 cache pollution).
//   - Bidirectional multi-channel NVL ring (even sm_id CW, odd sm_id CCW).
//   - Pipelined multi-node RDMA schedule (lead-ahead for 2-node, windowed for N>=3)
//     supporting ANY num_nodes >= 1 with zero RDMA bubbles.
// ==========================================================================

extern "C" __global__ void __launch_bounds__(kTmaWG * 64, 1)
pace_ag_tma_ring_kernel(
    uint64_t input_ptr,
    uint64_t output_ptr,
    uint64_t tensor_bytes,
    ncclWindow_t gin_win,
    void* gin_buffer,
    void* signal_buffer,
    uint64_t base_slot,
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

    constexpr uint64_t kSlotF4 = static_cast<uint64_t>(kSlotBytes / sizeof(int4));
    constexpr size_t kSubSlotBytes = kSlotBytes / static_cast<size_t>(kTmaWG);
    constexpr int kSigStride = kAgMaxWG / kTmaWG;

    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int wg = (kTmaWG == 1) ? 0 : (warp_id >> 1);
    const bool is_store_warp = (warp_id & 1) != 0;
    const int node_id = rank / kNumLocalRanks;
    const int local_rank = rank % kNumLocalRanks;

    emit_arrival_beacon<kSingleNode, kNumLocalRanks, kNumNodes>(
        dev_comm, rank, sm_id, arrival_sig_base);

    // Dynamic shared memory: kTmaWG independent N-stage TMA ring buffers.
    extern __shared__ __align__(128) uint8_t s_ring_buf[];
    __shared__ pace_jit::TmaRingMeta<kStages> s_meta[kTmaWG];
    __shared__ void* s_p2p[kNumLocalRanks];
    __shared__ int s_gin_lock;

    for (int i = static_cast<int>(threadIdx.x); i < kNumLocalRanks; i += static_cast<int>(blockDim.x)) {
        s_p2p[i] = reinterpret_cast<void**>(signal_buffer)[i];
    }
    if (threadIdx.x == 0) {
        s_gin_lock = 0;
        #pragma unroll
        for (int w = 0; w < kTmaWG; ++w) {
            pace_jit::tma_ring_init<kStages>(s_meta[w]);
        }
    }
    __syncthreads();

    uint8_t* wg_ring_buf = s_ring_buf
        + static_cast<size_t>(wg) * static_cast<size_t>(kStages) * static_cast<size_t>(kChunkBytes);
    pace_jit::TmaRingMeta<kStages>& wg_meta = s_meta[wg];

    // Partition tensor in 32-byte (2 int4) units matching host & ThreadCopy work_range.
    const uint64_t total_f4 = tensor_bytes / sizeof(int4);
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

    const uint64_t per_sm_f4_max = ceil_div<uint64_t>(total_pairs, static_cast<uint64_t>(num_sms)) * 2ull;
    const uint64_t total_slots_for_sm = ceil_div<uint64_t>(per_sm_f4_max, kSlotF4);
    const uint64_t unrolled_times = my_work_f4 / kSlotF4;
    const uint64_t tail_f4 = my_work_f4 - unrolled_times * kSlotF4;

    const uint8_t* input_u8 = reinterpret_cast<const uint8_t*>(input_ptr);
    uint8_t* output_u8 = reinterpret_cast<uint8_t*>(output_ptr);

    auto get_wg_slice = [&](uint64_t s, uint64_t& wg_byte_off_base, size_t& wg_bytes_local) {
        const uint64_t slot_f4_local =
            (s < unrolled_times) ? kSlotF4 : ((s == unrolled_times) ? tail_f4 : 0ull);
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
        wg_byte_off_base = (smf4start + s * kSlotF4 + wg_f4_start) * sizeof(int4);
        wg_bytes_local = static_cast<size_t>(wg_f4_len) * sizeof(int4);
    };

    // Special case: single rank (fast local TMA D2D copy).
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
                        pace_jit::tma_ring_load_chunk<kStages>(
                            wg_meta, wg_ring_buf, kChunkBytes, input_u8 + byte_off_base + off,
                            bytes, load_iter++, /*evict_first=*/true);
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
                        const size_t off = static_cast<size_t>(c) * kChunkBytes;
                        const int bytes = static_cast<int>(
                            ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                        pace_jit::tma_ring_store_chunk<kStages, 1>(
                            wg_meta, wg_ring_buf, kChunkBytes, output_u8 + byte_off_base + off,
                            bytes, store_iter, c, /*evict_first=*/true);
                        ++store_iter;
                    }
                    tma_store_wait<0>();
                    mbarrier_arrive(&wg_meta.empty[(store_iter - 1u) % static_cast<uint32_t>(kStages)]);
                }
                tma_store_wait_complete<0>();
                tma_store_gmem_fence<1>();
            }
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

    const int rdma_next_node = (node_id + 1) % kNumNodes;
    const int rdma_prev_node = (node_id + kNumNodes - 1) % kNumNodes;
    const int rdma_next_rank = rdma_next_node * kNumLocalRanks + local_rank;
    const int rdma_prev_rank = rdma_prev_node * kNumLocalRanks + local_rank;

    // Buffers & signals for this (SM, WG).
    SmBufferLayout<kSingleNode, kNumLocalRanks, kNvlRing, kRdmaRing, kSlotBytes> buf(gin_buffer, sm_id);
    const size_t wg_buf_byte_off = static_cast<size_t>(wg) * kSubSlotBytes;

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

    constexpr uint64_t kNvlPushesPerNodeStep = static_cast<uint64_t>(kNumLocalRanks - 1);
    constexpr uint64_t kNvlPushesPerSlot = static_cast<uint64_t>(kNumNodes) * kNvlPushesPerNodeStep;
    const uint64_t nvl_base_push = base_slot * kNvlPushesPerSlot;

    if (!is_store_warp) {
        // ==================================================================
        // Dedicated TMA Load Warp (one per WG)
        // ==================================================================
        if (elect_one_sync()) {
            uint32_t load_iter = 0;
            for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                base_slot, total_slots_for_sm,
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
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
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
                            pace_jit::tma_ring_load_chunk<kStages>(
                                wg_meta, wg_ring_buf, kChunkBytes, src_base + off,
                                bytes, load_iter++, /*evict_first=*/true);
                        }
                    }
                });
        }
    } else {
        // ==================================================================
        // Dedicated TMA Store + Peer Signal/Ack + RDMA Put Warp (one per WG)
        // ==================================================================
        if (elect_one_sync()) {
            uint32_t store_iter = 0;

            auto wait_nvl_ack_fn = [&](uint64_t nvl_push_after) {
                if constexpr (kNumLocalRanks > 1) {
                    if (nvl_push_after > static_cast<uint64_t>(kNvlRing)) {
                        const uint64_t ack_target = nvl_push_after - static_cast<uint64_t>(kNvlRing);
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

            auto post_gin_put = [&](uint64_t rslot, size_t put_bytes) {
                if constexpr (!kSingleNode) {
                    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                    ncclTeam world = ncclTeamWorld(dev_comm);
                    if constexpr (kTmaWG > 1) gin_lock(&s_gin_lock);
                    gin.put(world, rdma_next_rank,
                            gin_win, buf.rdma_recv_offset(rslot, wg_buf_byte_off),
                            gin_win, buf.rdma_send_offset(rslot, wg_buf_byte_off),
                            put_bytes, ncclGin_SignalInc{r_data_sig});
                    if constexpr (kTmaWG > 1) gin_unlock(&s_gin_lock);
                }
            };

            auto post_gin_signal = [&](int peer_rank, uint32_t sig_idx) {
                if constexpr (!kSingleNode) {
                    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                    ncclTeam world = ncclTeamWorld(dev_comm);
                    if constexpr (kTmaWG > 1) gin_lock(&s_gin_lock);
                    gin.signal(world, peer_rank, ncclGin_SignalInc{sig_idx});
                    if constexpr (kTmaWG > 1) gin_unlock(&s_gin_lock);
                }
            };

            for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                base_slot, total_slots_for_sm,
                [&](uint64_t s, int n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq, uint64_t nvl_step) {
                    uint64_t byte_off_base = 0;
                    size_t bytes_local = 0;
                    get_wg_slice(s, byte_off_base, bytes_local);
                    const uint32_t num_chunks = (bytes_local == 0)
                        ? 0u
                        : static_cast<uint32_t>(ceil_div<size_t>(bytes_local, kChunkBytes));

                    const int src_node = (node_id - n + kNumNodes) % kNumNodes;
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
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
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
                                if constexpr (kNumLocalRanks > 1) {
                                    if (will_nvl_fwd) {
                                        st_release_sys_global(nvl_data_at_next, nvl_push_seq + 1ull);
                                    }
                                }
                                if (do_rdma_stage) {
                                    post_gin_signal(rdma_next_rank, r_data_sig);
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
                                    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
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
                        uint8_t* out_base = output_u8
                            + static_cast<uint64_t>(src_rank) * tensor_bytes
                            + byte_off_base;

                        // Fanout streaming TMA stores from smem ring (evict_first=true everywhere).
                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&wg_meta.full[stage], phase);

                            const uint8_t* smem_slot = wg_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                            const size_t off = static_cast<size_t>(c) * kChunkBytes;
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));

                            tma_store_1d<false>(smem_slot, out_base + off, bytes, /*evict_first=*/true);
                            if (will_nvl_fwd) {
                                tma_store_1d<false>(smem_slot, nvl_fwd_base + off, bytes, /*evict_first=*/true);
                            }
                            if constexpr (!kSingleNode) {
                                if (do_rdma_stage) {
                                    tma_store_1d<false>(smem_slot, rdma_send_base + off, bytes, /*evict_first=*/true);
                                }
                            }
                            tma_commit_group();

                            if (c >= 1u) {
                                tma_store_wait<1>();
                                const uint32_t done_stage = (store_iter - 1u) % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&wg_meta.empty[done_stage]);
                            }
                            ++store_iter;
                        }

                        // Release the final smem stage once TMA store finishes reading smem.
                        tma_store_wait<0>();
                        mbarrier_arrive(&wg_meta.empty[(store_iter - 1u) % static_cast<uint32_t>(kStages)]);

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

            // Drain final local output TMA stores before kernel exit.
            tma_store_wait_complete<0>();
            tma_store_gmem_fence<1>();

            // Keep secondary NVL ack counters synchronized on single-node so a subsequent
            // ThreadCopy kWG=4 call on this AGComm sees up-to-date acks.
            if constexpr (kSingleNode && kNumLocalRanks > 1 && kSigStride > 1) {
                const uint64_t final_nvl_acks = (base_slot + total_slots_for_sm) * kNvlPushesPerSlot;
                #pragma unroll
                for (int d = 1; d < kSigStride; ++d) {
                    st_release_sys_global(nvl_ack_at_prev_base + (primary_sig + d) * 2 + 1, final_nvl_acks);
                }
            }
        }
    }
#else
    (void)input_ptr;
    (void)output_ptr;
    (void)tensor_bytes;
    (void)gin_win;
    (void)gin_buffer;
    (void)signal_buffer;
    (void)base_slot;
    (void)rank;
    (void)dev_comm;
    (void)arrival_sig_base;
    (void)round_n;
    (void)cuda_device_id;
    asm volatile("trap;");
#endif
}
