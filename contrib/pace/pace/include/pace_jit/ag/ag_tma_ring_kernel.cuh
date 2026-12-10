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
//   - Ring mode (default for num_local_ranks <= 8):
//     kTmaWG independent TMA Warp-Groups per CTA (default kTmaWG = 2 -> 4 warps = 128 threads).
//   - Hypernode Direct-Push mode (auto for num_local_ranks > 8, overridable via
//     PACE_AG_HYPERNODE_DIRECT=0|1):
//     O(1)-memory 1-hop CTA-Rotated Latin-Square Direct-Push with 2 Send warps (Load+Store)
//     + 2 Recv warps (Load+Store) executing concurrently (full-duplex, deadlock-free).
//   - Fused multi-tensor TMA (kSingleTensor == false): splits 16B-aligned chunks at tensor
//     boundaries directly in TMA Load/Store with zero inter-tensor bubble.
// ==========================================================================

extern "C" __global__ void __launch_bounds__(kTmaWG * 64, 1)
pace_ag_tma_ring_kernel(
    uint64_t input_ptr,
    uint64_t output_ptr,
    uint64_t tensor_bytes,
    uint64_t* args_gpu,
    int num_tensors,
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
    static_assert(!(kUseHypernodeDirect && kNumLocalRanks >= 2) || kTmaWG == 2,
                  "Hypernode Direct-Push TMA requires kTmaWG == 2 (2 Send + 2 Recv warps)");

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
        for (int w = 0; w < kTmaWG; ++w) {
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

    const uint64_t per_sm_f4_max = ceil_div<uint64_t>(total_pairs, static_cast<uint64_t>(num_sms)) * 2ull;
    const uint64_t total_slots_for_sm = ceil_div<uint64_t>(per_sm_f4_max, kSlotF4);
    const uint64_t unrolled_times = my_work_f4 / kSlotF4;
    const uint64_t tail_f4 = my_work_f4 - unrolled_times * kSlotF4;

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
                                    uint32_t iter) {
        if constexpr (kSingleTensor) {
            pace_jit::tma_ring_load_chunk<kStages>(
                meta, ring_buf, kChunkBytes, input_u8 + v_byte_off,
                bytes, iter, /*evict_first=*/true);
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
                            static_cast<int>(sub), /*evict_first=*/true);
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
                        if (c >= 1u) {
                            tma_store_wait<1>();
                            const uint32_t done_stage = (store_iter - 1u) % static_cast<uint32_t>(kStages);
                            mbarrier_arrive(&wg_meta.empty[done_stage]);
                        }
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

    const int rdma_next_node = (node_id + 1) % kNumNodes;
    const int rdma_prev_node = (node_id + kNumNodes - 1) % kNumNodes;
    const int rdma_next_rank = rdma_next_node * kNumLocalRanks + local_rank;
    const int rdma_prev_rank = rdma_prev_node * kNumLocalRanks + local_rank;

    SmBufferLayout<kSingleNode, kNumLocalRanks, kNvlRing, kRdmaRing, kSlotBytes> buf(gin_buffer, sm_id);

    // ======================================================================
    // NVL Hypernode Hotspot-Free Uniform Distribution:
    // O(1)-Memory CTA-Rotated Latin-Square 1-Hop Direct-Push (2 Send + 2 Recv warps)
    // ======================================================================
    if constexpr (kUseHypernodeDirect && kNumLocalRanks >= 2) {
        constexpr int kDirectBatch = (kNvlRing < 4) ? kNvlRing : 4;
        constexpr uint64_t kPeersPerStep = static_cast<uint64_t>(kNumLocalRanks - 1);
        uint64_t* my_direct_sigs = nvl_direct_sig_block_local<kNumLocalRanks, kNvlRing>(signal_buffer, sm_id);
        const uint32_t r_data_sig_0 = rdma_data_sig_idx(sm_id, 0u);
        const uint32_t r_ack_sig_0 = rdma_ack_sig_idx(sm_id, 0u);

        auto get_full_slot = [&](uint64_t s, uint64_t& byte_off_base, size_t& bytes_local) {
            const uint64_t slot_f4_local =
                (s < unrolled_times) ? kSlotF4 : ((s == unrolled_times) ? tail_f4 : 0ull);
            byte_off_base = (smf4start + s * kSlotF4) * sizeof(int4);
            bytes_local = static_cast<size_t>(slot_f4_local) * sizeof(int4);
        };

        if (warp_id == 0) {
            // Warp 0: Send TMA Load (input / rdma_recv -> send_smem)
            if (elect_one_sync()) {
                uint32_t load_iter = 0;
                for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                    base_slot, total_slots_for_sm,
                    [&](uint64_t s, int n, uint64_t /*rdma_push_seq*/, uint64_t rdma_recv_seq, uint64_t /*nvl_step*/) {
                        uint64_t byte_off_base = 0;
                        size_t bytes_local = 0;
                        get_full_slot(s, byte_off_base, bytes_local);
                        if (bytes_local == 0) return;

                        const uint8_t* rdma_recv_base = nullptr;
                        if constexpr (!kSingleNode) {
                            if (n >= 1) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                    gin, r_data_sig_0, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                rdma_recv_base = buf.rdma_recv_slot(rdma_recv_seq % static_cast<uint64_t>(kRdmaRing));
                            }
                        }

                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(bytes_local, kChunkBytes));
                        for (int k0 = 0; k0 < kNumLocalRanks - 1; k0 += kDirectBatch) {
                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                if (n == 0) {
                                    tma_load_input_chunk(s_meta[0], s_ring_buf, byte_off_base + off, bytes, load_iter++);
                                } else {
                                    pace_jit::tma_ring_load_chunk<kStages>(
                                        s_meta[0], s_ring_buf, kChunkBytes, rdma_recv_base + off,
                                        bytes, load_iter++, /*evict_first=*/true);
                                }
                            }
                        }
                    });
            }
        } else if (warp_id == 1) {
            // Warp 1: Send TMA Store (send_smem -> output[my_rank], rdma_send, dst_nvl_recv[m]) + Signal
            if (elect_one_sync()) {
                uint32_t store_iter = 0;
                for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                    base_slot, total_slots_for_sm,
                    [&](uint64_t s, int n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq, uint64_t nvl_step) {
                        uint64_t byte_off_base = 0;
                        size_t bytes_local = 0;
                        get_full_slot(s, byte_off_base, bytes_local);
                        const int src_node = (node_id - n + kNumNodes) % kNumNodes;
                        const int my_src_rank = src_node * kNumLocalRanks + local_rank;
                        const bool from_rdma = (!kSingleNode) && (n >= 1);
                        const bool do_rdma_stage = (!kSingleNode) && (n < kNumNodes - 1);

                        if (bytes_local == 0) {
                            if constexpr (!kSingleNode) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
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
                            for (int k = 0; k < kNumLocalRanks - 1; ++k) {
                                const uint64_t gstep = nvl_step * kPeersPerStep + static_cast<uint64_t>(k);
                                const uint64_t m = gstep % static_cast<uint64_t>(kNvlRing);
                                const uint64_t ep = gstep / static_cast<uint64_t>(kNvlRing) + 1ull;
                                const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                                const int dst_local = (local_rank + d) % kNumLocalRanks;
                                uint64_t* dst_sigs = nvl_p2p_u64(my_direct_sigs, buf.gin_base, s_p2p, dst_local);
                                if (ep > 1ull) {
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        ep - 1ull, dst_sigs + m * 2ull + 1ull,
                                        node_id * kNumLocalRanks + dst_local,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                st_release_sys_global(dst_sigs + m * 2ull + 0ull, ep);
                            }
                            if constexpr (!kSingleNode) {
                                if (from_rdma) {
                                    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                    ncclTeam world = ncclTeamWorld(dev_comm);
                                    gin.signal(world, rdma_prev_rank, ncclGin_SignalInc{r_ack_sig_0});
                                }
                            }
                            return;
                        }

                        uint8_t* rdma_send_base = nullptr;
                        if constexpr (!kSingleNode) {
                            if (do_rdma_stage) {
                                if (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing)) {
                                    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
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
                        for (int k0 = 0; k0 < kNumLocalRanks - 1; k0 += kDirectBatch) {
                            const int batch_len = ag_min<int>(kDirectBatch, (kNumLocalRanks - 1) - k0);
                            const bool is_first_batch = (k0 == 0);
                            uint8_t* dst_nvl_ptrs[kDirectBatch];
                            uint64_t* dst_data_sigs[kDirectBatch];
                            uint64_t dst_eps[kDirectBatch];

                            for (int b = 0; b < batch_len; ++b) {
                                const int k = k0 + b;
                                const uint64_t gstep = nvl_step * kPeersPerStep + static_cast<uint64_t>(k);
                                const uint64_t m = gstep % static_cast<uint64_t>(kNvlRing);
                                const uint64_t ep = gstep / static_cast<uint64_t>(kNvlRing) + 1ull;
                                const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                                const int dst_local = (local_rank + d) % kNumLocalRanks;
                                uint64_t* dst_sigs = nvl_p2p_u64(my_direct_sigs, buf.gin_base, s_p2p, dst_local);
                                if (ep > 1ull) {
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        ep - 1ull, dst_sigs + m * 2ull + 1ull,
                                        node_id * kNumLocalRanks + dst_local,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                dst_nvl_ptrs[b] = nvl_p2p_ptr(buf.nvl_recv_slot(m), buf.gin_base, s_p2p, dst_local);
                                dst_data_sigs[b] = dst_sigs + m * 2ull + 0ull;
                                dst_eps[b] = ep;
                            }

                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&s_meta[0].full[stage], phase);

                                const uint8_t* smem_slot = s_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));

                                if (is_first_batch) {
                                    tma_store_output_chunk(smem_slot, my_src_rank, byte_off_base + off, bytes);
                                    if constexpr (!kSingleNode) {
                                        if (do_rdma_stage) {
                                            tma_store_1d<false>(smem_slot, rdma_send_base + off, bytes, /*evict_first=*/true);
                                        }
                                    }
                                }
                                for (int b = 0; b < batch_len; ++b) {
                                    tma_store_1d<false>(smem_slot, dst_nvl_ptrs[b] + off, bytes, /*evict_first=*/true);
                                }
                                tma_commit_group();

                                if (c >= 1u) {
                                    tma_store_wait<1>();
                                    const uint32_t done_stage = (store_iter - 1u) % static_cast<uint32_t>(kStages);
                                    mbarrier_arrive(&s_meta[0].empty[done_stage]);
                                }
                                ++store_iter;
                            }

                            tma_store_wait<0>();
                            mbarrier_arrive(&s_meta[0].empty[(store_iter - 1u) % static_cast<uint32_t>(kStages)]);
                            tma_store_wait_complete<0>();
                            if constexpr (!kSingleNode) {
                                if (is_first_batch && do_rdma_stage) {
                                    tma_store_gmem_fence<2>();
                                    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                    ncclTeam world = ncclTeamWorld(dev_comm);
                                    const uint64_t rslot = rdma_push_seq % static_cast<uint64_t>(kRdmaRing);
                                    gin.put(world, rdma_next_rank,
                                            gin_win, buf.rdma_recv_offset(rslot, 0),
                                            gin_win, buf.rdma_send_offset(rslot, 0),
                                            bytes_local, ncclGin_SignalInc{r_data_sig_0});
                                } else {
                                    tma_store_gmem_fence<1>();
                                }
                            } else {
                                tma_store_gmem_fence<1>();
                            }
                            for (int b = 0; b < batch_len; ++b) {
                                st_release_sys_global(dst_data_sigs[b], dst_eps[b]);
                            }
                        }

                        if constexpr (!kSingleNode) {
                            if (from_rdma) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                ncclTeam world = ncclTeamWorld(dev_comm);
                                gin.signal(world, rdma_prev_rank, ncclGin_SignalInc{r_ack_sig_0});
                            }
                        }
                    });
                tma_store_wait_complete<0>();
                tma_store_gmem_fence<1>();
            }
        } else if (warp_id == 2) {
            // Warp 2: Recv TMA Load (wait my_data_sig[m] >= ep, my_nvl_recv[m] -> recv_smem)
            if (elect_one_sync()) {
                uint8_t* recv_ring_buf = s_ring_buf
                    + static_cast<size_t>(kStages) * static_cast<size_t>(kChunkBytes);
                uint32_t recv_load_iter = 0;
                for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                    base_slot, total_slots_for_sm,
                    [&](uint64_t s, int /*n*/, uint64_t /*rdma_push_seq*/, uint64_t /*rdma_recv_seq*/, uint64_t nvl_step) {
                        uint64_t byte_off_base = 0;
                        size_t bytes_local = 0;
                        get_full_slot(s, byte_off_base, bytes_local);
                        if (bytes_local == 0) return;

                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(bytes_local, kChunkBytes));
                        for (int k = 0; k < kNumLocalRanks - 1; ++k) {
                            const uint64_t gstep = nvl_step * kPeersPerStep + static_cast<uint64_t>(k);
                            const uint64_t m = gstep % static_cast<uint64_t>(kNvlRing);
                            const uint64_t ep = gstep / static_cast<uint64_t>(kNvlRing) + 1ull;
                            const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                            const int src_local = (local_rank - d + kNumLocalRanks) % kNumLocalRanks;
                            wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                ep, my_direct_sigs + m * 2ull + 0ull,
                                node_id * kNumLocalRanks + src_local,
                                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            const uint8_t* recv_base = buf.nvl_recv_slot(m);
                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                pace_jit::tma_ring_load_chunk<kStages>(
                                    s_meta[1], recv_ring_buf, kChunkBytes, recv_base + off,
                                    bytes, recv_load_iter++, /*evict_first=*/true);
                            }
                        }
                    });
            }
        } else {
            // Warp 3: Recv TMA Store (recv_smem -> output[src_rank]) + local my_slot_free[m] release
            if (elect_one_sync()) {
                uint8_t* recv_ring_buf = s_ring_buf
                    + static_cast<size_t>(kStages) * static_cast<size_t>(kChunkBytes);
                uint32_t recv_store_iter = 0;
                for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                    base_slot, total_slots_for_sm,
                    [&](uint64_t s, int n, uint64_t /*rdma_push_seq*/, uint64_t /*rdma_recv_seq*/, uint64_t nvl_step) {
                        uint64_t byte_off_base = 0;
                        size_t bytes_local = 0;
                        get_full_slot(s, byte_off_base, bytes_local);
                        const int src_node = (node_id - n + kNumNodes) % kNumNodes;
                        const uint32_t num_chunks = (bytes_local == 0)
                            ? 0u
                            : static_cast<uint32_t>(ceil_div<size_t>(bytes_local, kChunkBytes));

                        for (int k = 0; k < kNumLocalRanks - 1; ++k) {
                            const uint64_t gstep = nvl_step * kPeersPerStep + static_cast<uint64_t>(k);
                            const uint64_t m = gstep % static_cast<uint64_t>(kNvlRing);
                            const uint64_t ep = gstep / static_cast<uint64_t>(kNvlRing) + 1ull;
                            const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                            const int src_local = (local_rank - d + kNumLocalRanks) % kNumLocalRanks;
                            const int src_rank = src_node * kNumLocalRanks + src_local;

                            if (num_chunks == 0u) {
                                wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                    ep, my_direct_sigs + m * 2ull + 0ull,
                                    node_id * kNumLocalRanks + src_local,
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                st_release_sys_global(my_direct_sigs + m * 2ull + 1ull, ep);
                                continue;
                            }

                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const uint32_t stage = recv_store_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (recv_store_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&s_meta[1].full[stage], phase);
                                if (c == num_chunks - 1u) {
                                    st_release_sys_global(my_direct_sigs + m * 2ull + 1ull, ep);
                                }
                                const uint8_t* smem_slot = recv_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                tma_store_output_chunk(smem_slot, src_rank, byte_off_base + off, bytes);
                                tma_commit_group();
                                if (c >= 1u) {
                                    tma_store_wait<1>();
                                    const uint32_t done_stage = (recv_store_iter - 1u) % static_cast<uint32_t>(kStages);
                                    mbarrier_arrive(&s_meta[1].empty[done_stage]);
                                }
                                ++recv_store_iter;
                            }
                            tma_store_wait<0>();
                            mbarrier_arrive(&s_meta[1].empty[(recv_store_iter - 1u) % static_cast<uint32_t>(kStages)]);
                        }
                    });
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

    // Buffers & signals for this (SM, WG).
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

                        // Fanout streaming TMA stores from smem ring (evict_first=true everywhere).
                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&wg_meta.full[stage], phase);

                            const uint8_t* smem_slot = wg_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                            const size_t off = static_cast<size_t>(c) * kChunkBytes;
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));

                            tma_store_output_chunk(smem_slot, src_rank, byte_off_base + off, bytes);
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
    (void)args_gpu;
    (void)num_tensors;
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
