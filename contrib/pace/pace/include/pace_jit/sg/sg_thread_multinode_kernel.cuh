#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <pace_jit/sg/sg_common.cuh>

#ifndef PACE_SG_F8
#define PACE_SG_F8 0
#endif
#ifndef PACE_SG_SINGLE_NODE
#define PACE_SG_SINGLE_NODE 0
#endif
#ifndef PACE_SG_FLAT
#define PACE_SG_FLAT 0
#endif
#ifndef PACE_SG_SCATTER_DIM
#define PACE_SG_SCATTER_DIM 0
#endif
#ifndef PACE_SG_UNROLL_FACTOR
#define PACE_SG_UNROLL_FACTOR 2
#endif
#ifndef PACE_SG_LOG_Z
#define PACE_SG_LOG_Z 0
#endif
#ifndef PACE_SG_GENERAL_STRIDED_H
#define PACE_SG_GENERAL_STRIDED_H 0
#endif

namespace pace_sg_mn {

constexpr bool kF8 = (PACE_SG_F8 != 0);
constexpr bool kSingleNode = (PACE_SG_SINGLE_NODE != 0);
constexpr int kFlat = PACE_SG_FLAT;
constexpr int kScatterDim = PACE_SG_SCATTER_DIM;
constexpr int kUnrollFactor = PACE_SG_UNROLL_FACTOR;
constexpr bool kLogZ = (PACE_SG_LOG_Z != 0);
constexpr bool kGeneralStridedH = (PACE_SG_GENERAL_STRIDED_H != 0);

__device__ __forceinline__ void sg_gin_lock(int* lock_ptr) {
    while (atomicCAS_block(lock_ptr, 0, 1) != 0) {}
    __threadfence_block();
}

__device__ __forceinline__ void sg_gin_unlock(int* lock_ptr) {
    __threadfence_block();
    atomicExch_block(lock_ptr, 0);
}

}  // namespace pace_sg_mn

extern "C" __global__ void __launch_bounds__(GIN_CTA_THREADS, 1)
pace_sg_thread_multinode_kernel(
    uint64_t* args,
    size_t nargs,
    void* gin_win_ptr,
    void** p2p_ptrs,
    int* gmem_barrier,
    uint64_t* debug_buf,
    ncclWindow_t gin_win,
    const int nvl_ring,
    const int rdma_ring,
    const size_t rdma_unroll,
    int round_n,
    int rank,
    int num_local_ranks,
    int num_ranks,
    ncclDevComm dev_comm,
    const int c1_warps,
    const int cord_warps,
    const int c_warps,
    const int scatter_dim,
    const uint64_t d_bytes) {
    using namespace pace_sg;
    using namespace pace_sg_mn;

    const int num_nodes = num_ranks / num_local_ranks;
    const int node_id = rank / num_local_ranks;
    const int local_rank = rank % num_local_ranks;
    const uint32_t sm_id = blockIdx.x, num_sms = gridDim.x;
    constexpr bool kSrcFlat = (kFlat & 1) != 0;
    constexpr bool kDstFlat = (kFlat & 2) != 0;

    __shared__ int prefix_f4[SG_MAX_TENSORS];
    __shared__ int tensor_f4[SG_MAX_TENSORS];
    __shared__ uint64_t cached_args[SG_MAX_TENSORS * 8];
    __shared__ int s_gin_lock;

    DEVICE_ASSERT(nargs <= SG_MAX_TENSORS);

    if (threadIdx.x == 0) {
        s_gin_lock = 0;
    }
    for (size_t i = threadIdx.x; i < nargs * 8; i += blockDim.x) {
        cached_args[i] = args[i];
    }
    __syncthreads();

    if (threadIdx.x < nargs) {
        const uint64_t X = cached_args[threadIdx.x * 8 + 1];
        const uint64_t Z = cached_args[threadIdx.x * 8 + 3];
        const int f4_count = static_cast<int>(static_cast<uint64_t>(X) * Z / sizeof(float4));
        tensor_f4[threadIdx.x] = f4_count;
        prefix_f4[threadIdx.x] = f4_count;
    }
    __syncthreads();

    if ((threadIdx.x >> 5) == 0) {
        hillis_steele_sum<EAGER_SCOPE_WARP>(prefix_f4, static_cast<int>(nargs), threadIdx.x);
    }
    __syncthreads();

    const int total_f4 = prefix_f4[nargs - 1];
    const size_t slot_bytes = rdma_unroll * blockDim.x * sizeof(float4);
    const int slot_f4 = static_cast<int>(rdma_unroll * blockDim.x);

    int smf4start, smf4end;
    if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
        const int total_f8 = total_f4 / 2;
        int smf8start, smf8end;
        get_work_range(total_f8, static_cast<int>(num_sms), static_cast<int>(sm_id), smf8start, smf8end);
        smf4start = smf8start * 2;
        smf4end = smf8end * 2;
    } else {
        get_work_range(total_f4, static_cast<int>(num_sms), static_cast<int>(sm_id), smf4start, smf4end);
    }

    const int unrolled_times = (smf4end - smf4start) / slot_f4;
    const int tailf4 = (smf4end - smf4start) - unrolled_times * slot_f4;
    const int seg_batch = unrolled_times + (tailf4 > 0);

    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
    ncclTeam world;
    if constexpr (!kSingleNode) {
        if (num_nodes > 1) {
            world = ncclTeamWorld(dev_comm);
        }
    }

    auto sig_ptr = [&](const int& peer) -> uint8_t* {
        if (peer == local_rank) {
            return reinterpret_cast<uint8_t*>(gmem_barrier) + 1024;
        }
        return reinterpret_cast<uint8_t*>(__ldg(reinterpret_cast<const uint64_t*>(gmem_barrier) + peer)) +
               (reinterpret_cast<uint8_t*>(gmem_barrier) - reinterpret_cast<uint8_t*>(gin_win_ptr)) + 1024;
    };

    auto c1_gstart_ptr = [&]() {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + 2 * num_local_ranks * gridDim.x + blockIdx.x;
    };
    const uint64_t gstart_id = __ldg(reinterpret_cast<const uint64_t*>(c1_gstart_ptr()));

    __syncthreads();

    const int R = (nvl_ring > rdma_ring) ? nvl_ring : rdma_ring;
    const size_t sig_base = static_cast<size_t>(2) * num_local_ranks * num_sms + num_sms;
    const size_t sig_base_c1done = sig_base;
    const size_t sig_base_c1picked = sig_base + static_cast<size_t>(num_sms) * num_nodes * num_local_ranks;
    const size_t sig_base_c3signal = sig_base + 2 * static_cast<size_t>(num_sms) * num_nodes * num_local_ranks;
    const size_t sig_base_c3ack = sig_base_c3signal + static_cast<size_t>(num_sms) * num_nodes;

    auto c1_done_st_ptr = [&](const int& N, const int& dst_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(dst_peer)) + sig_base_c1done +
               (static_cast<size_t>(sm_id) * num_nodes + N) * num_local_ranks + local_rank;
    };
    auto c2_got_ld_ptr = [&](const int& N, const int& src_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1done +
               (static_cast<size_t>(sm_id) * num_nodes + N) * num_local_ranks + src_peer;
    };
    auto c2_ack_st_ptr = [&](const int& N, const int& src_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(src_peer)) + sig_base_c1picked +
               (static_cast<size_t>(sm_id) * num_nodes + N) * num_local_ranks + local_rank;
    };
    auto c1_picked_ld_ptr = [&](const int& N, const int& dst_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1picked +
               (static_cast<size_t>(sm_id) * num_nodes + N) * num_local_ranks + dst_peer;
    };
    auto c3_signal_ptr = [&](const int& N) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c3signal +
               static_cast<size_t>(sm_id) * num_nodes + N;
    };
    auto c3_ack_ptr = [&](const int& N) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c3ack +
               static_cast<size_t>(sm_id) * num_nodes + N;
    };

    auto rdma_ready_sig_w_index = [&]() { return static_cast<uint32_t>(sm_id * num_nodes + node_id); };
    auto rdma_ready_sig_r_index = [&](const int& src_node) { return static_cast<uint32_t>(sm_id * num_nodes + src_node); };
    auto rdma_picked_sig_w_index = [&]() { return static_cast<uint32_t>(num_sms * num_nodes + sm_id * num_nodes + node_id); };
    auto rdma_picked_sig_r_index = [&](const int& dst_node) { return static_cast<uint32_t>(num_sms * num_nodes + sm_id * num_nodes + dst_node); };

    auto peer_send_st_ptr = [&](const size_t& slot, const int& dst_rank) -> float4* {
        const int dst_node = dst_rank / num_local_ranks;
        const int dst_local = dst_rank % num_local_ranks;
        return reinterpret_cast<float4*>(
            reinterpret_cast<uint8_t*>(p2p_ptrs[dst_local]) +
            ((static_cast<size_t>(sm_id) * num_nodes + dst_node) * R + (slot % R)) * num_local_ranks * slot_bytes +
            static_cast<size_t>(local_rank) * slot_bytes);
    };
    auto my_send_ld_ptr = [&](const size_t& slot, const int& src_local) -> float4* {
        return reinterpret_cast<float4*>(
            reinterpret_cast<uint8_t*>(gin_win_ptr) +
            ((static_cast<size_t>(sm_id) * num_nodes + node_id) * R + (slot % R)) * num_local_ranks * slot_bytes +
            static_cast<size_t>(src_local) * slot_bytes);
    };
    auto my_recv_ptr = [&](const int& src_node, const int& src_local, const size_t& slot) -> float4* {
        const size_t send_area = static_cast<size_t>(num_sms) * num_ranks * R * slot_bytes;
        return reinterpret_cast<float4*>(
            reinterpret_cast<uint8_t*>(gin_win_ptr) + send_area +
            ((static_cast<size_t>(sm_id) * num_nodes + src_node) * R + (slot % R)) * num_local_ranks * slot_bytes +
            static_cast<size_t>(src_local) * slot_bytes);
    };
    auto rdma_send_offset = [&](const int& dst_node, const size_t& slot) -> uint64_t {
        return ((static_cast<size_t>(sm_id) * num_nodes + dst_node) * R + (slot % R)) * num_local_ranks * slot_bytes;
    };
    auto rdma_recv_offset = [&](const int& src_node, const size_t& slot) -> uint64_t {
        const size_t send_area = static_cast<size_t>(num_sms) * num_ranks * R * slot_bytes;
        return send_area + ((static_cast<size_t>(sm_id) * num_nodes + src_node) * R + (slot % R)) * num_local_ranks * slot_bytes;
    };

    const int C1_WARPS = c1_warps;
    const int CORD_WARPS = cord_warps;
    const int C_WARPS = c_warps;
    const int C1_THREADS = C1_WARPS * 32;
    const int C_THREADS = C_WARPS * 32;
    DEVICE_ASSERT(C1_WARPS + CORD_WARPS + C_WARPS == 32);
    const auto warp_id = threadIdx.x >> 5;
    const auto lane_id = threadIdx.x & 31;

    SG_DEBUG_RECORD_TS_AND_BATCH(seg_batch);

    if (warp_id < C1_WARPS) {
        const int c1_tid = threadIdx.x;
        uint32_t c1_progress = 0;
        while (c1_progress < static_cast<uint32_t>(seg_batch)) {
            const uint32_t slot_idx = c1_progress;
            const size_t gslot = gstart_id + slot_idx;

            if (slot_idx >= static_cast<uint32_t>(R)) {
                const uint64_t wait_val = gslot + 1 - R;
                const int total = num_nodes * num_local_ranks;
                for (int i = c1_tid; i < total; i += C1_THREADS) {
                    const int N = i / num_local_ranks;
                    const int dst = i % num_local_ranks;
                    auto bt = clock64();
                    while (true) {
                        if (ld_acquire_sys_global(c1_picked_ld_ptr(N, dst)) >= wait_val) break;
                        if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                            printf("[rank %d sm %u] c1 flow ctrl stuck N=%d dst=%d want=%lu\n",
                                   rank, sm_id, N, dst, static_cast<unsigned long>(wait_val));
                            __trap();
                        }
                    }
                }
                WG_BAR_SYNC(1, C1_THREADS);
            }

            for (int __p = 0; __p < num_nodes; ++__p) {
                const int _p = (__p + static_cast<int>(sm_id)) % num_nodes;
                const auto f4start = smf4start + static_cast<int>(slot_idx) * slot_f4;
                const auto nfloat4 = (static_cast<int>(slot_idx) < unrolled_times) ? slot_f4 : tailf4;

                for (int __lr = 0; __lr < num_local_ranks; ++__lr) {
                    const int local_rank_ = (__lr + local_rank + 1) % num_local_ranks;
                    const auto dst_rank = _p * num_local_ranks + local_rank_;
                    int tidx = -1, cbound = -1, clowerbound = 0;
                    uint64_t ciZ = 0, ciZ_log2 = 0, ciZ_mask = 0;
                    uint64_t ciptr = 0, ciStride = 0, ciBytes = 0, ciHStride = 0;
                    auto ld_func = [&](const int& f4idx) {
                        return sg_unified_ld<kSrcFlat, kLogZ, kScatterDim, float4, kGeneralStridedH>(
                            nargs, cached_args, prefix_f4, tensor_f4, dst_rank, num_ranks, f4idx,
                            tidx, cbound, clowerbound, ciZ, ciZ_log2, ciZ_mask, ciptr, ciStride, ciBytes, scatter_dim, ciHStride, d_bytes);
                    };
                    auto f8_ld_func = [&](const int& f8idx) {
                        return sg_unified_ld<kSrcFlat, kLogZ, kScatterDim, float8, kGeneralStridedH>(
                            nargs, cached_args, prefix_f4, tensor_f4, dst_rank, num_ranks, f8idx * 2,
                            tidx, cbound, clowerbound, ciZ, ciZ_log2, ciZ_mask, ciptr, ciStride, ciBytes, scatter_dim, ciHStride, d_bytes);
                    };
                    if (dst_rank == rank) {
                        int out_tidx = -1, out_cbound = -1, out_lb = 0;
                        uint64_t out_Z = 0, out_Z_log2 = 0, out_Z_mask = 0, coptr = 0;
                        auto st_func = [&](const int& f4idx, const float4& value) {
                            sg_unified_st<kDstFlat, kLogZ, float4>(
                                nargs, cached_args, prefix_f4, tensor_f4, dst_rank, num_ranks, f4idx,
                                out_tidx, out_cbound, out_lb, out_Z, out_Z_log2, out_Z_mask, coptr, value);
                        };
                        auto f8_st_func = [&](const int& f8idx, const float8& value) {
                            sg_unified_st<kDstFlat, kLogZ, float8>(
                                nargs, cached_args, prefix_f4, tensor_f4, dst_rank, num_ranks, f8idx * 2,
                                out_tidx, out_cbound, out_lb, out_Z, out_Z_log2, out_Z_mask, coptr, value);
                        };
                        if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
                            UNROLLED_GROUP_COPY(kUnrollFactor, c1_tid, C1_THREADS, nfloat4 / 2, f4start / 2, f4start / 2, f8_ld_func, f8_st_func);
                        } else {
                            UNROLLED_GROUP_COPY(kUnrollFactor, c1_tid, C1_THREADS, nfloat4, f4start, f4start, ld_func, st_func);
                        }
                    } else {
                        auto st_ptr = peer_send_st_ptr(gslot, dst_rank);
                        if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
                            UNROLLED_GROUP_COPY(kUnrollFactor, c1_tid, C1_THREADS, nfloat4 / 2, reinterpret_cast<float8*>(st_ptr), f4start / 2, f8_ld_func, st_na_global);
                        } else {
                            UNROLLED_GROUP_COPY(kUnrollFactor, c1_tid, C1_THREADS, nfloat4, st_ptr, f4start, ld_func, st_na_global);
                        }
                    }
                }
                __threadfence_system();
                WG_BAR_SYNC(1, C1_THREADS);
                if (warp_id == 0 && lane_id < num_local_ranks) {
                    st_release_sys_global(c1_done_st_ptr(_p, lane_id), gslot + 1);
                }
            }
            c1_progress++;
        }
    } else if (warp_id < C1_WARPS + CORD_WARPS) {
        if constexpr (!kSingleNode) {
            const int cord_subrole = warp_id - C1_WARPS;
            if (cord_subrole == 0) {
                for (uint32_t slot = 0; slot < static_cast<uint32_t>(seg_batch); ++slot) {
                    const size_t pending_slot = gstart_id + slot + 1;
                    const size_t valid_sub_bytes = (static_cast<int>(slot) < unrolled_times)
                        ? slot_bytes
                        : static_cast<size_t>(tailf4) * sizeof(float4);
                    for (int N = 0; N < num_nodes; ++N) {
                        if (N == node_id) continue;
                        auto bt = clock64();
                        uint64_t mn;
                        do {
                            mn = UINT64_MAX;
                            if (lane_id < num_local_ranks) {
                                mn = ld_acquire_sys_global(c2_got_ld_ptr(N, lane_id));
                            }
                            mn = warp_reduce_min(mn);
                            if (mn < pending_slot && clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                if (lane_id == 0) {
                                    printf("[rank %d sm %u] cord gin.put stuck N=%d slot=%u pending=%lu min=%lu\n",
                                           rank, sm_id, N, slot, static_cast<unsigned long>(pending_slot),
                                           static_cast<unsigned long>(mn));
                                }
                                __trap();
                            }
                        } while (mn < pending_slot);
                        if (elect_one_sync()) {
                            const int target = N * num_local_ranks + local_rank;
                            const uint64_t dst_base = rdma_recv_offset(node_id, pending_slot - 1);
                            const uint64_t src_base = rdma_send_offset(N, pending_slot - 1);
                            sg_gin_lock(&s_gin_lock);
                            if (valid_sub_bytes >= slot_bytes) {
                                const size_t batch_bytes = slot_bytes * num_local_ranks;
                                gin.put(world, target, gin_win, dst_base, gin_win, src_base,
                                        batch_bytes, ncclGin_SignalInc{rdma_ready_sig_w_index()});
                            } else {
                                for (int s = 0; s < num_local_ranks; ++s) {
                                    const uint64_t sub_off = static_cast<uint64_t>(s) * slot_bytes;
                                    if (s < num_local_ranks - 1) {
                                        gin.put(world, target, gin_win, dst_base + sub_off,
                                                gin_win, src_base + sub_off, valid_sub_bytes, ncclGin_None{});
                                    } else {
                                        gin.put(world, target, gin_win, dst_base + sub_off,
                                                gin_win, src_base + sub_off, valid_sub_bytes,
                                                ncclGin_SignalInc{rdma_ready_sig_w_index()});
                                    }
                                }
                            }
                            sg_gin_unlock(&s_gin_lock);
                        }
                        __syncwarp();
                    }
                }
            } else if (cord_subrole == 1) {
                for (uint32_t slot = 0; slot < static_cast<uint32_t>(seg_batch); ++slot) {
                    const size_t wait_slot = gstart_id + slot + 1;
                    if (elect_one_sync()) {
                        for (int N = 0; N < num_nodes; ++N) {
                            if (N == node_id) continue;
                            LOOP_READ_GIN_SIGNAL_64GE(wait_slot, gin.readSignal(rdma_picked_sig_r_index(N)),
                                                      N * num_local_ranks + local_rank, static_cast<int>(sm_id));
                        }
                    }
                    __syncwarp();
                    if (lane_id < num_local_ranks) {
                        for (int N = 0; N < num_nodes; ++N) {
                            if (N == node_id) continue;
                            st_release_sys_global(c2_ack_st_ptr(N, lane_id), wait_slot);
                        }
                    }
                    __syncwarp();
                }
            } else if (cord_subrole == 2) {
                for (uint32_t slot = 0; slot < static_cast<uint32_t>(seg_batch); ++slot) {
                    const size_t wait_slot = gstart_id + slot + 1;
                    if (elect_one_sync()) {
                        for (int N = 0; N < num_nodes; ++N) {
                            if (N == node_id) continue;
                            LOOP_READ_GIN_SIGNAL_64GE(wait_slot, gin.readSignal(rdma_ready_sig_r_index(N)),
                                                      N * num_local_ranks + local_rank, static_cast<int>(sm_id));
                        }
                    }
                    __syncwarp();
                    if (elect_one_sync()) {
                        for (int N = 0; N < num_nodes; ++N) {
                            if (N == node_id) continue;
                            st_release_sys_global(c3_signal_ptr(N), wait_slot);
                        }
                    }
                    __syncwarp();
                }
            } else {
                for (uint32_t slot = 0; slot < static_cast<uint32_t>(seg_batch); ++slot) {
                    const size_t wait_slot = gstart_id + slot + 1;
                    if (elect_one_sync()) {
                        for (int N = 0; N < num_nodes; ++N) {
                            if (N == node_id) continue;
                            LL_READ_64GE(wait_slot, c3_ack_ptr(N), N * num_local_ranks + local_rank);
                        }
                    }
                    __syncwarp();
                    if (elect_one_sync()) {
                        sg_gin_lock(&s_gin_lock);
                        for (int N = 0; N < num_nodes; ++N) {
                            if (N == node_id) continue;
                            gin.signal(world, N * num_local_ranks + local_rank,
                                       ncclGin_SignalInc{rdma_picked_sig_w_index()});
                        }
                        sg_gin_unlock(&s_gin_lock);
                    }
                    __syncwarp();
                }
            }
        }
    } else {
        DEVICE_ASSERT(num_local_ranks <= 32 && num_nodes <= 64);
        const int c_tid = threadIdx.x - (C1_WARPS + CORD_WARPS) * 32;
        const int c_first_warp = C1_WARPS + CORD_WARPS;
        uint64_t c2_target = 0;
        for (int s = 0; s < num_local_ranks; ++s) c2_target |= (1ull << s);
        uint64_t c3_target = 0;
        if constexpr (!kSingleNode) {
            for (int N = 0; N < num_nodes; ++N) {
                if (N != node_id) c3_target |= (1ull << N);
            }
        }
        __shared__ uint64_t c2_new_mask;
        __shared__ uint64_t c3_new_mask;
        uint32_t c_progress = 0;
        while (c_progress < static_cast<uint32_t>(seg_batch)) {
            const uint32_t slot_idx = c_progress;
            const size_t gslot = gstart_id + slot_idx;
            uint64_t c2_processed = 0;
            uint64_t c3_processed = 0;
            while (c2_processed != c2_target || c3_processed != c3_target) {
                if (warp_id == c_first_warp) {
                    uint64_t c2_new = 0, c3_new = 0;
                    auto bt = clock64();
                    while (c2_new == 0 && c3_new == 0) {
                        uint64_t c2_ready = 0, c3_ready = 0;
                        for (int s = 0; s < num_local_ranks; ++s) {
                            if (s == local_rank) { c2_ready |= (1ull << s); continue; }
                            if (c2_processed & (1ull << s)) continue;
                            if (ld_acquire_sys_global(c2_got_ld_ptr(node_id, s)) >= gslot + 1) {
                                c2_ready |= (1ull << s);
                            }
                        }
                        if constexpr (!kSingleNode) {
                            for (int N = 0; N < num_nodes; ++N) {
                                if (N == node_id) continue;
                                if (c3_processed & (1ull << N)) continue;
                                if (ld_acquire_sys_global(c3_signal_ptr(N)) >= gslot + 1) {
                                    c3_ready |= (1ull << N);
                                }
                            }
                        }
                        c2_new = c2_ready & ~c2_processed;
                        c3_new = c3_ready & ~c3_processed;
                        if (c2_new == 0 && c3_new == 0 && clock64() - bt > NUM_TIMEOUT_CYCLES) {
                            if (lane_id == 0) {
                                printf("[rank %d sm %u] consumer wait stuck slot=%u want=%lu\n",
                                       rank, sm_id, slot_idx, static_cast<unsigned long>(gslot + 1));
                                __trap();
                            }
                        }
                    }
                    c2_new_mask = c2_new;
                    c3_new_mask = c3_new;
                }
                WG_BAR_SYNC(2, C_THREADS);
                const uint64_t c2_new = c2_new_mask;
                const uint64_t c3_new = c3_new_mask;
                const auto f4start = smf4start + static_cast<int>(slot_idx) * slot_f4;
                const auto nfloat4 = (static_cast<int>(slot_idx) < unrolled_times) ? slot_f4 : tailf4;
                for (int __p = 0; __p < num_local_ranks; ++__p) {
                    const int _p = (__p + static_cast<int>(sm_id)) % num_local_ranks;
                    if (_p == local_rank) continue;
                    if (!(c2_new & (1ull << _p))) continue;
                    const int src_rank = node_id * num_local_ranks + _p;
                    auto ld_ptr = my_send_ld_ptr(gslot, _p);
                    int out_tidx = -1, out_cbound = -1, out_lb = 0;
                    uint64_t out_Z = 0, out_Z_log2 = 0, out_Z_mask = 0, coptr = 0;
                    auto st_func = [&](const int& f4idx, const float4& value) {
                        sg_unified_st<kDstFlat, kLogZ, float4>(
                            nargs, cached_args, prefix_f4, tensor_f4, src_rank, num_ranks, f4idx,
                            out_tidx, out_cbound, out_lb, out_Z, out_Z_log2, out_Z_mask, coptr, value);
                    };
                    if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
                        auto f8_st_func = [&](const int& f8idx, const float8& value) {
                            sg_unified_st<kDstFlat, kLogZ, float8>(
                                nargs, cached_args, prefix_f4, tensor_f4, src_rank, num_ranks, f8idx * 2,
                                out_tidx, out_cbound, out_lb, out_Z, out_Z_log2, out_Z_mask, coptr, value);
                        };
                        UNROLLED_GROUP_COPY(kUnrollFactor, c_tid, C_THREADS, nfloat4 / 2, f4start / 2, reinterpret_cast<const float8*>(ld_ptr), ld_nc_global, f8_st_func);
                    } else {
                        UNROLLED_GROUP_COPY(kUnrollFactor, c_tid, C_THREADS, nfloat4, f4start, ld_ptr, ld_nc_global, st_func);
                    }
                }
                if constexpr (!kSingleNode) {
                    for (int __node = 0; __node < num_nodes; ++__node) {
                        const int _node = (__node + static_cast<int>(sm_id)) % num_nodes;
                        if (_node == node_id) continue;
                        if (!(c3_new & (1ull << _node))) continue;
                        for (int __p = 0; __p < num_local_ranks; ++__p) {
                            const int _p = (__p + static_cast<int>(sm_id)) % num_local_ranks;
                            const int src_rank = _node * num_local_ranks + _p;
                            auto ld_ptr = my_recv_ptr(_node, _p, gslot);
                            int out_tidx = -1, out_cbound = -1, out_lb = 0;
                            uint64_t out_Z = 0, out_Z_log2 = 0, out_Z_mask = 0, coptr = 0;
                            auto st_func = [&](const int& f4idx, const float4& value) {
                                sg_unified_st<kDstFlat, kLogZ, float4>(
                                    nargs, cached_args, prefix_f4, tensor_f4, src_rank, num_ranks, f4idx,
                                    out_tidx, out_cbound, out_lb, out_Z, out_Z_log2, out_Z_mask, coptr, value);
                            };
                            if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
                                auto f8_st_func = [&](const int& f8idx, const float8& value) {
                                    sg_unified_st<kDstFlat, kLogZ, float8>(
                                        nargs, cached_args, prefix_f4, tensor_f4, src_rank, num_ranks, f8idx * 2,
                                        out_tidx, out_cbound, out_lb, out_Z, out_Z_log2, out_Z_mask, coptr, value);
                                };
                                UNROLLED_GROUP_COPY(kUnrollFactor, c_tid, C_THREADS, nfloat4 / 2, f4start / 2, reinterpret_cast<const float8*>(ld_ptr), ld_nc_global, f8_st_func);
                            } else {
                                UNROLLED_GROUP_COPY(kUnrollFactor, c_tid, C_THREADS, nfloat4, f4start, ld_ptr, ld_nc_global, st_func);
                            }
                        }
                    }
                }
                __threadfence_system();
                WG_BAR_SYNC(2, C_THREADS);
                if (warp_id == c_first_warp) {
                    for (int s = 0; s < num_local_ranks; ++s) {
                        if (!(c2_new & (1ull << s))) continue;
                        st_release_sys_global(c2_ack_st_ptr(node_id, s), gslot + 1);
                    }
                    if constexpr (!kSingleNode) {
                        for (int N = 0; N < num_nodes; ++N) {
                            if (N == node_id) continue;
                            if (!(c3_new & (1ull << N))) continue;
                            st_release_sys_global(c3_ack_ptr(N), gslot + 1);
                        }
                    }
                }
                c2_processed |= c2_new;
                c3_processed |= c3_new;
            }
            c_progress++;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        st_na_global(c1_gstart_ptr(), static_cast<uint64_t>(gstart_id + seg_batch));
    }
    SG_DEBUG_RECORD_TS(2 + seg_batch * 2 * (num_nodes + num_local_ranks));
}
