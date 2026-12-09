#pragma once

#include <cstddef>
#include <cstdint>
#include <pace_jit/ag/ag_common.cuh>

// ==========================================================================
// DeepJIT TMA 1D Ring AllGather Kernel (Hopper sm_90+ / Blackwell sm_100+/sm_103+)
//
// Expects compile-time constexpr constants injected by ag_ring.cpp:
//   kNumLocalRanks, kNumRanks, kNumNodes, kSingleNode,
//   kNvlRing, kRdmaRing, kSlotBytes, kChunkBytes, kStages, kUseBidirectional
//
// Architecture (tuned per advanced-cuda-communication Part 2):
//   - 2-warp CTA (64 threads): Warp 0 = dedicated TMA Load, Warp 1 = dedicated TMA Store.
//   - N=kStages (8..10) smem ring with kChunkBytes = 16 KB chunks and full/empty mbarriers.
//   - Pipelined smem release via wait_group.read 1 (tma_store_wait<1>).
//   - Cross-GPU visibility via wait_group 0 (tma_store_wait_complete<0>) +
//     fence.proxy.async.release.sys (tma_store_gmem_fence<2>) before signaling peers.
//   - Bidirectional multi-channel NVL ring (even sm_id CW, odd sm_id CCW).
//   - Multi-node Hierarchical Rail-Aligned Ring supporting ANY num_nodes >= 1.
// ==========================================================================

extern "C" __global__ void __launch_bounds__(64, 1)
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
    static_assert((kSlotBytes % sizeof(int4)) == 0 && kSlotBytes > 0, "kSlotBytes must be 16B aligned");
    static_assert((kChunkBytes % 16) == 0 && kChunkBytes >= 16, "kChunkBytes must be 16B aligned");
    static_assert(kStages >= 2, "kStages must be >= 2");

    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int node_id = rank / kNumLocalRanks;
    const int local_rank = rank % kNumLocalRanks;

    emit_arrival_beacon<kSingleNode, kNumLocalRanks, kNumNodes>(
        dev_comm, rank, sm_id, arrival_sig_base);

    // Dynamic shared memory for the N-stage TMA ring buffer.
    extern __shared__ __align__(128) uint8_t s_ring_buf[];
    __shared__ pace_jit::TmaRingMeta<kStages> s_meta;
    __shared__ void* s_p2p[kNumLocalRanks];

    for (int i = static_cast<int>(threadIdx.x); i < kNumLocalRanks; i += static_cast<int>(blockDim.x)) {
        s_p2p[i] = reinterpret_cast<void**>(signal_buffer)[i];
    }
    if (threadIdx.x == 0) {
        pace_jit::tma_ring_init<kStages>(s_meta);
    }
    __syncthreads();

    // Partition tensor in 32-byte (2 int4) units matching host & ThreadCopy work_range.
    constexpr uint64_t kSlotF4 = static_cast<uint64_t>(kSlotBytes / sizeof(int4));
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

    // Special case: single rank (fast local TMA D2D copy).
    if constexpr (kNumRanks == 1) {
        if (warp_id == 0) {
            if (elect_one_sync()) {
                uint32_t load_iter = 0;
                for (uint64_t s = 0; s < total_slots_for_sm; ++s) {
                    const uint64_t slot_f4_local =
                        (s < unrolled_times) ? kSlotF4 : ((s == unrolled_times) ? tail_f4 : 0ull);
                    if (slot_f4_local == 0) continue;
                    const size_t slot_bytes_local = static_cast<size_t>(slot_f4_local) * sizeof(int4);
                    const uint64_t byte_off_base = (smf4start + s * kSlotF4) * sizeof(int4);
                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(slot_bytes_local, kChunkBytes));
                    for (uint32_t c = 0; c < num_chunks; ++c) {
                        const size_t off = static_cast<size_t>(c) * kChunkBytes;
                        const int bytes = static_cast<int>(ag_min<size_t>(static_cast<size_t>(kChunkBytes), slot_bytes_local - off));
                        pace_jit::tma_ring_load_chunk<kStages>(
                            s_meta, s_ring_buf, kChunkBytes, input_u8 + byte_off_base + off,
                            bytes, load_iter++, /*evict_first=*/true);
                    }
                }
            }
        } else {
            if (elect_one_sync()) {
                uint32_t store_iter = 0;
                for (uint64_t s = 0; s < total_slots_for_sm; ++s) {
                    const uint64_t slot_f4_local =
                        (s < unrolled_times) ? kSlotF4 : ((s == unrolled_times) ? tail_f4 : 0ull);
                    if (slot_f4_local == 0) continue;
                    const size_t slot_bytes_local = static_cast<size_t>(slot_f4_local) * sizeof(int4);
                    const uint64_t byte_off_base = (smf4start + s * kSlotF4) * sizeof(int4);
                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(slot_bytes_local, kChunkBytes));
                    for (uint32_t c = 0; c < num_chunks; ++c) {
                        const size_t off = static_cast<size_t>(c) * kChunkBytes;
                        const int bytes = static_cast<int>(ag_min<size_t>(static_cast<size_t>(kChunkBytes), slot_bytes_local - off));
                        pace_jit::tma_ring_store_chunk<kStages, 1>(
                            s_meta, s_ring_buf, kChunkBytes, output_u8 + byte_off_base + off,
                            bytes, store_iter, c, /*evict_first=*/true);
                        ++store_iter;
                    }
                    tma_store_wait<0>();
                    mbarrier_arrive(&s_meta.empty[(store_iter - 1u) % static_cast<uint32_t>(kStages)]);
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

    // Buffers & signals for this SM.
    SmBufferLayout<kSingleNode, kNumLocalRanks, kNvlRing, kRdmaRing, kSlotBytes> buf(gin_buffer, sm_id);
    uint64_t* local_sigs = nvl_sig_block_local<kNumLocalRanks>(signal_buffer, sm_id);
    uint64_t* nvl_data_local = local_sigs + 0;  // wg 0 data_sig
    uint64_t* nvl_data_at_next = (kNumLocalRanks > 1)
        ? nvl_p2p_u64(local_sigs + 0, buf.gin_base, s_p2p, nvl_next_local) : nullptr;
    uint64_t* nvl_ack_at_prev_base = (kNumLocalRanks > 1)
        ? nvl_p2p_u64(local_sigs, buf.gin_base, s_p2p, nvl_prev_local) : nullptr;

    const uint32_t r_data_sig = rdma_data_sig_idx(sm_id);
    const uint32_t r_ack_sig = rdma_ack_sig_idx(sm_id);

    constexpr uint64_t kNvlPushesPerNodeStep = static_cast<uint64_t>(kNumLocalRanks - 1);
    constexpr uint64_t kNvlPushesPerSlot = static_cast<uint64_t>(kNumNodes) * kNvlPushesPerNodeStep;
    constexpr uint64_t kRdmaPushesPerSlot = static_cast<uint64_t>(kNumNodes - 1);
    const uint64_t nvl_base_push = base_slot * kNvlPushesPerSlot;

    if (warp_id == 0) {
        // ==================================================================
        // Warp 0: Dedicated TMA Load Warp
        // ==================================================================
        if (elect_one_sync()) {
            uint32_t load_iter = 0;
            for (uint64_t s = 0; s < total_slots_for_sm; ++s) {
                const uint64_t slot_f4_local =
                    (s < unrolled_times) ? kSlotF4 : ((s == unrolled_times) ? tail_f4 : 0ull);
                if (slot_f4_local == 0) {
                    // Empty padded slot: Warp 1 directly advances peer signals.
                    continue;
                }
                const uint64_t G = base_slot + s;
                const size_t slot_bytes_local = static_cast<size_t>(slot_f4_local) * sizeof(int4);
                const uint64_t byte_off_base = (smf4start + s * kSlotF4) * sizeof(int4);
                const uint32_t num_chunks = static_cast<uint32_t>(
                    ceil_div<size_t>(slot_bytes_local, kChunkBytes));

                for (int n = 0; n < kNumNodes; ++n) {
                    for (int k = 0; k < kNumLocalRanks; ++k) {
                        const uint8_t* src_base = nullptr;
                        if (n == 0 && k == 0) {
                            src_base = input_u8 + byte_off_base;
                        } else if (k == 0) {
                            // Multi-node RDMA recv for remote node step n >= 1.
                            if constexpr (!kSingleNode) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                const uint64_t rdma_recv_seq = G * kRdmaPushesPerSlot + static_cast<uint64_t>(n - 1);
                                wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                    gin, r_data_sig, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                src_base = buf.rdma_recv_slot(rdma_recv_seq % static_cast<uint64_t>(kRdmaRing));
                            }
                        } else {
                            // Intra-node NVLink ring recv for k >= 1.
                            if constexpr (kNumLocalRanks > 1) {
                                const uint64_t nvl_recv_seq =
                                    (G * static_cast<uint64_t>(kNumNodes) + static_cast<uint64_t>(n)) * kNvlPushesPerNodeStep
                                    + static_cast<uint64_t>(k - 1);
                                wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                    nvl_recv_seq + 1ull, nvl_data_local, nvl_prev_rank,
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                src_base = buf.nvl_recv_slot(nvl_recv_seq % static_cast<uint64_t>(kNvlRing));
                            }
                        }

                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const size_t off = static_cast<size_t>(c) * kChunkBytes;
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(static_cast<size_t>(kChunkBytes), slot_bytes_local - off));
                            pace_jit::tma_ring_load_chunk<kStages>(
                                s_meta, s_ring_buf, kChunkBytes, src_base + off,
                                bytes, load_iter++, /*evict_first=*/true);
                        }
                    }
                }
            }
        }
    } else {
        // ==================================================================
        // Warp 1: Dedicated TMA Store + Peer Signal/Ack + RDMA Put Warp
        // ==================================================================
        if (elect_one_sync()) {
            uint32_t store_iter = 0;

            auto wait_nvl_ack_fn = [&](uint64_t nvl_push_after) {
                if constexpr (kNumLocalRanks > 1) {
                    if (nvl_push_after > static_cast<uint64_t>(kNvlRing)) {
                        const uint64_t ack_target = nvl_push_after - static_cast<uint64_t>(kNvlRing);
                        if constexpr (kSingleNode) {
                            if (ack_target <= nvl_base_push) {
                                // Previous call may have been ThreadCopy kWG=4; wait all WG acks.
                                #pragma unroll
                                for (int w = 0; w < kAgMaxWG; ++w) {
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        ack_target, local_sigs + w * 2 + 1, nvl_next_rank,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                return;
                            }
                        }
                        wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                            ack_target, local_sigs + 1, nvl_next_rank,
                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                    }
                }
            };

            for (uint64_t s = 0; s < total_slots_for_sm; ++s) {
                const uint64_t G = base_slot + s;
                const uint64_t slot_f4_local =
                    (s < unrolled_times) ? kSlotF4 : ((s == unrolled_times) ? tail_f4 : 0ull);
                const size_t slot_bytes_local = static_cast<size_t>(slot_f4_local) * sizeof(int4);
                const uint64_t byte_off_base = (smf4start + s * kSlotF4) * sizeof(int4);
                const uint32_t num_chunks = (slot_bytes_local == 0)
                    ? 0u
                    : static_cast<uint32_t>(ceil_div<size_t>(slot_bytes_local, kChunkBytes));

                for (int n = 0; n < kNumNodes; ++n) {
                    const int src_node = (node_id - n + kNumNodes) % kNumNodes;
                    const bool will_rdma_node = (!kSingleNode) && (n < kNumNodes - 1);

                    for (int k = 0; k < kNumLocalRanks; ++k) {
                        const bool from_rdma = (!kSingleNode) && (n >= 1) && (k == 0);
                        const bool from_nvl = (kNumLocalRanks > 1) && (k >= 1);
                        const bool will_nvl_fwd = (kNumLocalRanks > 1) && (k < kNumLocalRanks - 1);
                        const bool do_rdma_stage = will_rdma_node && (k == 0);

                        const uint64_t nvl_push_seq = (kNumLocalRanks > 1)
                            ? ((G * static_cast<uint64_t>(kNumNodes) + static_cast<uint64_t>(n)) * kNvlPushesPerNodeStep
                               + static_cast<uint64_t>(k))
                            : 0ull;
                        const uint64_t nvl_recv_seq = (kNumLocalRanks > 1 && k >= 1)
                            ? ((G * static_cast<uint64_t>(kNumNodes) + static_cast<uint64_t>(n)) * kNvlPushesPerNodeStep
                               + static_cast<uint64_t>(k - 1))
                            : 0ull;
                        const uint64_t rdma_push_seq = (!kSingleNode)
                            ? (G * kRdmaPushesPerSlot + static_cast<uint64_t>(n))
                            : 0ull;
                        const uint64_t rdma_recv_seq = (!kSingleNode && n >= 1)
                            ? (G * kRdmaPushesPerSlot + static_cast<uint64_t>(n - 1))
                            : 0ull;

                        // Empty padded slot: advance signal protocol directly in Warp 1.
                        if (num_chunks == 0u) {
                            if constexpr (!kSingleNode) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                ncclTeam world = ncclTeamWorld(dev_comm);
                                if (from_rdma) {
                                    wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                        gin, r_data_sig, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                if (from_nvl) {
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        nvl_recv_seq + 1ull, nvl_data_local, nvl_prev_rank,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                if (will_nvl_fwd) {
                                    wait_nvl_ack_fn(nvl_push_seq + 1ull);
                                }
                                if (do_rdma_stage && (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing))) {
                                    wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                        gin, r_ack_sig, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                                        rdma_next_rank, "rdma_ack",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                if (will_nvl_fwd) {
                                    st_release_sys_global(nvl_data_at_next, nvl_push_seq + 1ull);
                                }
                                if (do_rdma_stage) {
                                    gin.signal(world, rdma_next_rank, ncclGin_SignalInc{r_data_sig});
                                }
                                if (from_rdma) {
                                    gin.signal(world, rdma_prev_rank, ncclGin_SignalInc{r_ack_sig});
                                }
                                if (from_nvl) {
                                    st_release_sys_global(nvl_ack_at_prev_base + 1, nvl_recv_seq + 1ull);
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
                                    st_release_sys_global(nvl_ack_at_prev_base + 1, nvl_recv_seq + 1ull);
                                }
                            }
                            continue;
                        }

                        // Wait destination slot acks BEFORE reading chunk 0 (overlaps with Warp 0 loads!).
                        uint8_t* nvl_fwd_base = nullptr;
                        if constexpr (kNumLocalRanks > 1) {
                            if (will_nvl_fwd) {
                                wait_nvl_ack_fn(nvl_push_seq + 1ull);
                                uint8_t* local_equiv = buf.nvl_recv_slot(nvl_push_seq % static_cast<uint64_t>(kNvlRing));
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
                                rdma_send_base = buf.rdma_send_slot(rdma_push_seq % static_cast<uint64_t>(kRdmaRing));
                            }
                        }

                        const int src_local = ring_src_local<kNumLocalRanks>(local_rank, k, dir);
                        const int src_rank = src_node * kNumLocalRanks + src_local;
                        uint8_t* out_base = output_u8
                            + static_cast<uint64_t>(src_rank) * tensor_bytes
                            + byte_off_base;

                        // Fanout TMA stores from smem ring:
                        //   - output: streaming (evict_first=true)
                        //   - nvl_fwd / rdma_send: keep warm in L2 (evict_first=false)
                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&s_meta.full[stage], phase);

                            const uint8_t* smem_slot = s_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                            const size_t off = static_cast<size_t>(c) * kChunkBytes;
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(static_cast<size_t>(kChunkBytes), slot_bytes_local - off));

                            tma_store_1d<false>(smem_slot, out_base + off, bytes, /*evict_first=*/true);
                            if (will_nvl_fwd) {
                                tma_store_1d<false>(smem_slot, nvl_fwd_base + off, bytes, /*evict_first=*/false);
                            }
                            if constexpr (!kSingleNode) {
                                if (do_rdma_stage) {
                                    tma_store_1d<false>(smem_slot, rdma_send_base + off, bytes, /*evict_first=*/false);
                                }
                            }
                            tma_commit_group();

                            if (c >= 1u) {
                                tma_store_wait<1>();
                                const uint32_t done_stage = (store_iter - 1u) % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&s_meta.empty[done_stage]);
                            }
                            ++store_iter;
                        }

                        // Immediately release the final smem stage once TMA store finishes reading smem,
                        // so Warp 0 can pipeline the next round while global writes complete.
                        tma_store_wait<0>();
                        mbarrier_arrive(&s_meta.empty[(store_iter - 1u) % static_cast<uint32_t>(kStages)]);

                        // Ensure remote NVL / RDMA staging writes are globally visible before signaling peers.
                        if (will_nvl_fwd || do_rdma_stage) {
                            tma_store_wait_complete<0>();
                            tma_store_gmem_fence<2>();  // fence.proxy.async.release.sys
                            if (will_nvl_fwd) {
                                st_release_sys_global(nvl_data_at_next, nvl_push_seq + 1ull);
                            }
                            if constexpr (!kSingleNode) {
                                if (do_rdma_stage) {
                                    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                    ncclTeam world = ncclTeamWorld(dev_comm);
                                    const uint64_t rslot = rdma_push_seq % static_cast<uint64_t>(kRdmaRing);
                                    gin.put(world, rdma_next_rank,
                                            gin_win, buf.rdma_recv_offset(rslot),
                                            gin_win, buf.rdma_send_offset(rslot),
                                            slot_bytes_local, ncclGin_SignalInc{r_data_sig});
                                }
                            }
                        }

                        // Ack prev: all TMA loads from my_rdma_recv / my_nvl_recv completed before
                        // the last chunk's mbarrier_wait_parity returned.
                        if constexpr (!kSingleNode) {
                            if (from_rdma) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                ncclTeam world = ncclTeamWorld(dev_comm);
                                gin.signal(world, rdma_prev_rank, ncclGin_SignalInc{r_ack_sig});
                            }
                        }
                        if (from_nvl) {
                            st_release_sys_global(nvl_ack_at_prev_base + 1, nvl_recv_seq + 1ull);
                        }
                    }
                }
            }

            // Drain all final local output TMA stores to system visibility before kernel exit.
            tma_store_wait_complete<0>();
            tma_store_gmem_fence<2>();

            // Keep WG 1..3 NVL ack counters synchronized on single-node so a subsequent
            // ThreadCopy kWG=4 call on this AGComm sees accurate buffer-release acks.
            if constexpr (kSingleNode && kNumLocalRanks > 1) {
                const uint64_t final_nvl_acks = (base_slot + total_slots_for_sm) * kNvlPushesPerSlot;
                #pragma unroll
                for (int w = 1; w < kAgMaxWG; ++w) {
                    st_release_sys_global(nvl_ack_at_prev_base + w * 2 + 1, final_nvl_acks);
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
