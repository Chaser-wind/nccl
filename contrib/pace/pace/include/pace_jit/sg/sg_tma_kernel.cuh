#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <pace_jit/sg/sg_common.cuh>

#ifndef PACE_SG_TMA_NLR
#define PACE_SG_TMA_NLR 4
#endif
#ifndef PACE_SG_TMA_SCATTER_DIM
#define PACE_SG_TMA_SCATTER_DIM 0
#endif
#ifndef PACE_SG_TMA_MODE
#define PACE_SG_TMA_MODE 0
#endif
#ifndef PACE_SG_TMA_FLAT_STAGES
#define PACE_SG_TMA_FLAT_STAGES 5
#endif

namespace pace_sg_tma {

constexpr int kNlr = PACE_SG_TMA_NLR;
constexpr int kScatterDim = PACE_SG_TMA_SCATTER_DIM;
constexpr int kMode = PACE_SG_TMA_MODE;
constexpr int kFlatStages = PACE_SG_TMA_FLAT_STAGES;
constexpr int kChunkBytes = 16384;
constexpr int kTransStages = 2;
constexpr int kTransStageMaxBytes = 32768;
constexpr int kMetaPadBytes = 1024;
constexpr int kPackThreads = 128;
constexpr int kNumThreads = (kMode == 0) ? 128 : 256;

static_assert(kNlr >= 2 && kNlr <= 8, "PACE_SG_TMA_NLR must be in [2, 8]");
static_assert(kScatterDim == 0 || kScatterDim == 1, "PACE_SG_TMA_SCATTER_DIM must be 0 or 1");
static_assert(kMode == 0 || kMode == 1, "PACE_SG_TMA_MODE must be 0 or 1");
static_assert(kFlatStages >= 2, "PACE_SG_TMA_FLAT_STAGES must be >= 2");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

__device__ __forceinline__ void tma_global_fence() {
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

struct alignas(8) TransMeta {
    uint64_t in_empty[kTransStages];
    uint64_t in_full[kTransStages];
    uint64_t out_empty[kTransStages];
    uint64_t out_full[kTransStages];
};

__device__ __forceinline__ void trans_meta_init(TransMeta& m) {
    #pragma unroll
    for (int s = 0; s < kTransStages; ++s) {
        mbarrier_init(&m.in_empty[s], 1);
        mbarrier_init(&m.in_full[s], 1);
        mbarrier_init(&m.out_empty[s], 1);
        mbarrier_init(&m.out_full[s], 1);
    }
    fence_barrier_init();
    #pragma unroll
    for (int s = 0; s < kTransStages; ++s) {
        mbarrier_arrive(&m.in_empty[s]);
        mbarrier_arrive(&m.out_empty[s]);
    }
}

__device__ __forceinline__ void wait_sig_geq(
    const uint64_t* ptr, uint64_t want, int rank, uint32_t sm_id, int peer, const char* tag) {
    auto bt = clock64();
    while (ld_acquire_sys_global(ptr) < want) {
        if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d sm %u] sg_tma %s stuck peer=%d want=%lu got=%lu\n",
                   rank, sm_id, tag, peer, static_cast<unsigned long>(want),
                   static_cast<unsigned long>(ld_acquire_sys_global(ptr)));
            __trap();
        }
    }
}

template <int kStages, int kReadWaitGroup = 1>
__device__ __forceinline__ void drain_store_ring_and_fence(
    pace_jit::TmaRingMeta<kStages>& meta, uint32_t base_iter, uint32_t num_chunks) {
    if (num_chunks == 0) return;
    tma_store_wait_complete<0>();
    tma_global_fence();
    const uint32_t tail = num_chunks < static_cast<uint32_t>(kReadWaitGroup)
                              ? num_chunks
                              : static_cast<uint32_t>(kReadWaitGroup);
    for (uint32_t t = 0; t < tail; ++t) {
        const uint32_t done_iter = base_iter + num_chunks - tail + t;
        mbarrier_arrive(&meta.empty[done_iter % static_cast<uint32_t>(kStages)]);
    }
}

template <bool kIsFlat, typename Fn>
__device__ __forceinline__ void emit_direct_chunks(
    int rank_id,
    size_t slot_off,
    size_t slot_len,
    size_t total_bytes,
    size_t row_bytes,
    const uint8_t* base_ptr,
    Fn&& cb) {
    if constexpr (kIsFlat) {
        const uint8_t* p = base_ptr + static_cast<size_t>(rank_id) * total_bytes + slot_off;
        for (size_t off = 0; off < slot_len; off += kChunkBytes) {
            const int step = static_cast<int>(
                (slot_len - off < static_cast<size_t>(kChunkBytes)) ? (slot_len - off) : static_cast<size_t>(kChunkBytes));
            cb(p + off, off, step);
        }
    } else {
        size_t cur = slot_off;
        const size_t end = slot_off + slot_len;
        size_t buf_off = 0;
        size_t row = cur / row_bytes;
        size_t in_row = cur - row * row_bytes;
        while (cur < end) {
            size_t rem_row = row_bytes - in_row;
            size_t rem_slot = end - cur;
            size_t step_sz = (rem_row < rem_slot) ? rem_row : rem_slot;
            if (step_sz > static_cast<size_t>(kChunkBytes)) step_sz = static_cast<size_t>(kChunkBytes);
            const uint8_t* p = base_ptr + (row * static_cast<size_t>(kNlr) + static_cast<size_t>(rank_id)) * row_bytes + in_row;
            cb(p, buf_off, static_cast<int>(step_sz));
            cur += step_sz;
            buf_off += step_sz;
            in_row += step_sz;
            if (in_row == row_bytes) {
                in_row = 0;
                ++row;
            }
        }
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

}  // namespace pace_sg_tma

extern "C" __global__ void __launch_bounds__(pace_sg_tma::kNumThreads, 1)
pace_sg_tma_kernel(
    const uint8_t* in_ptr,
    uint8_t* out_ptr,
    size_t num_rows,
    size_t row_bytes,
    void* gin_win_ptr,
    void** p2p_ptrs,
    int* gmem_barrier,
    int nvl_ring,
    int rdma_ring,
    size_t rdma_unroll,
    int rank) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_sg_tma;
    extern __shared__ uint8_t dyn_smem[];

    const int local_rank = rank % kNlr;
    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int R = (nvl_ring > rdma_ring) ? nvl_ring : rdma_ring;
    const size_t slot_bytes = rdma_unroll * GIN_CTA_THREADS * sizeof(float4);

    auto sig_ptr = [&](int peer) -> uint8_t* {
        if (peer == local_rank) {
            return reinterpret_cast<uint8_t*>(gmem_barrier) + 1024;
        }
        return reinterpret_cast<uint8_t*>(__ldg(reinterpret_cast<const uint64_t*>(gmem_barrier) + peer)) +
               (reinterpret_cast<uint8_t*>(gmem_barrier) - reinterpret_cast<uint8_t*>(gin_win_ptr)) + 1024;
    };

    auto c1_gstart_ptr = [&]() -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + 2 * kNlr * gridDim.x + blockIdx.x;
    };
    const uint64_t gstart_id = __ldg(c1_gstart_ptr());

    const size_t sig_base = static_cast<size_t>(2) * kNlr * num_sms + num_sms;
    const size_t sig_base_c1done = sig_base;
    const size_t sig_base_c1picked = sig_base + static_cast<size_t>(num_sms) * kNlr;

    auto c1_done_st_ptr = [&](int dst_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(dst_peer)) + sig_base_c1done + static_cast<size_t>(sm_id) * kNlr + local_rank;
    };
    auto c2_got_ld_ptr = [&](int src_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1done + static_cast<size_t>(sm_id) * kNlr + src_peer;
    };
    auto c2_ack_st_ptr = [&](int src_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(src_peer)) + sig_base_c1picked + static_cast<size_t>(sm_id) * kNlr + local_rank;
    };
    auto c1_picked_ld_ptr = [&](int dst_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1picked + static_cast<size_t>(sm_id) * kNlr + dst_peer;
    };

    auto peer_send_st_ptr = [&](size_t slot, int dst_local) -> uint8_t* {
        return reinterpret_cast<uint8_t*>(p2p_ptrs[dst_local]) +
               (static_cast<size_t>(sm_id) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes +
               static_cast<size_t>(local_rank) * slot_bytes;
    };
    auto my_send_ld_ptr = [&](size_t slot, int src_local) -> const uint8_t* {
        return reinterpret_cast<const uint8_t*>(gin_win_ptr) +
               (static_cast<size_t>(sm_id) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes +
               static_cast<size_t>(src_local) * slot_bytes;
    };

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    if constexpr (kMode == 0) {
        // ===== Mode 0: Direct 1D TMA (Flat or Large-Z row_bytes >= 16 KB) =====
        const size_t total_bytes = num_rows * row_bytes;
        const size_t total_f4 = total_bytes >> 4;
        size_t sm_f4_start = 0, sm_f4_end = 0;
        get_work_range(total_f4, static_cast<int>(num_sms), static_cast<int>(sm_id), sm_f4_start, sm_f4_end);
        const size_t sm_byte_start = sm_f4_start << 4;
        const size_t sm_byte_end = sm_f4_end << 4;
        const size_t sm_bytes = sm_byte_end - sm_byte_start;
        const int seg_batch = (sm_bytes > 0) ? static_cast<int>(ceil_div(sm_bytes, slot_bytes)) : 0;

        auto& send_meta = *reinterpret_cast<pace_jit::TmaRingMeta<kFlatStages>*>(dyn_smem);
        auto& recv_meta = *reinterpret_cast<pace_jit::TmaRingMeta<kFlatStages>*>(
            dyn_smem + align_up(sizeof(pace_jit::TmaRingMeta<kFlatStages>), static_cast<size_t>(64)));
        uint8_t* send_smem = dyn_smem + kMetaPadBytes;
        uint8_t* recv_smem = send_smem + static_cast<size_t>(kFlatStages) * kChunkBytes;

        if (threadIdx.x == 0) {
            pace_jit::tma_ring_init(send_meta);
            pace_jit::tma_ring_init(recv_meta);
        }
        __syncthreads();

        constexpr bool kSrcFlat = (kScatterDim == 0);
        constexpr bool kDstFlat = (kScatterDim == 1);

        if (warp_id == 0) {
            // Send Load Warp: local in_ptr -> send_smem for remote peers.
            if (lane_id == 0) {
                uint32_t send_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t slot_off = sm_byte_start + static_cast<size_t>(slot_idx) * slot_bytes;
                    const size_t slot_len = (slot_bytes < sm_byte_end - slot_off) ? slot_bytes : (sm_byte_end - slot_off);
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                        emit_direct_chunks<kSrcFlat>(
                            dst_peer, slot_off, slot_len, total_bytes, row_bytes, in_ptr,
                            [&](const uint8_t* src, size_t, int step) {
                                pace_jit::tma_ring_load_chunk<kFlatStages>(
                                    send_meta, send_smem, kChunkBytes, src, step, send_iter++);
                            });
                    }
                }
            }
        } else if (warp_id == 1) {
            // Send Store Warp: send_smem -> peer_send_st_ptr(gslot, dst_peer) + c1_done.
            if (lane_id == 0) {
                uint32_t send_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t slot_off = sm_byte_start + static_cast<size_t>(slot_idx) * slot_bytes;
                    const size_t slot_len = (slot_bytes < sm_byte_end - slot_off) ? slot_bytes : (sm_byte_end - slot_off);
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                        if (slot_idx >= R) {
                            wait_sig_geq(c1_picked_ld_ptr(dst_peer), gslot + 1 - static_cast<size_t>(R),
                                         rank, sm_id, dst_peer, "m0_c1_picked");
                        }
                        uint8_t* dst_base = peer_send_st_ptr(gslot, dst_peer);
                        const uint32_t base_iter = send_iter;
                        uint32_t local_iter = 0;
                        emit_direct_chunks<kSrcFlat>(
                            dst_peer, slot_off, slot_len, total_bytes, row_bytes, in_ptr,
                            [&](const uint8_t*, size_t buf_off, int step) {
                                pace_jit::tma_ring_store_chunk<kFlatStages, 1>(
                                    send_meta, send_smem, kChunkBytes, dst_base + buf_off, step,
                                    send_iter++, local_iter++);
                            });
                        drain_store_ring_and_fence<kFlatStages, 1>(send_meta, base_iter, local_iter);
                        st_release_sys_global(c1_done_st_ptr(dst_peer), gslot + 1);
                    }
                }
            }
        } else if (warp_id == 2) {
            // Recv Load Warp: self in_ptr + peers' my_send_ld_ptr -> recv_smem.
            if (lane_id == 0) {
                uint32_t recv_iter = 0;
                // Copy self first (immediately ready, hides slot-0 NVLink latency!).
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t slot_off = sm_byte_start + static_cast<size_t>(slot_idx) * slot_bytes;
                    const size_t slot_len = (slot_bytes < sm_byte_end - slot_off) ? slot_bytes : (sm_byte_end - slot_off);
                    // Walk on the non-flat side so src and dst chunks align identically.
                    emit_direct_chunks<false>(
                        local_rank, slot_off, slot_len, total_bytes, row_bytes, in_ptr,
                        [&](const uint8_t* nonflat_ptr, size_t buf_off, int step) {
                            const uint8_t* src = kSrcFlat
                                ? (in_ptr + static_cast<size_t>(local_rank) * total_bytes + slot_off + buf_off)
                                : nonflat_ptr;
                            pace_jit::tma_ring_load_chunk<kFlatStages>(
                                recv_meta, recv_smem, kChunkBytes, src, step, recv_iter++);
                        });
                }
                // Drain remote peers per slot.
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t slot_off = sm_byte_start + static_cast<size_t>(slot_idx) * slot_bytes;
                    const size_t slot_len = (slot_bytes < sm_byte_end - slot_off) ? slot_bytes : (sm_byte_end - slot_off);
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int src_peer = (local_rank + kNlr - 1 - ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                        wait_sig_geq(c2_got_ld_ptr(src_peer), gslot + 1, rank, sm_id, src_peer, "m0_c2_got");
                        tma_global_fence();
                        const uint8_t* src_base = my_send_ld_ptr(gslot, src_peer);
                        emit_direct_chunks<kDstFlat>(
                            src_peer, slot_off, slot_len, total_bytes, row_bytes, out_ptr,
                            [&](const uint8_t*, size_t buf_off, int step) {
                                pace_jit::tma_ring_load_chunk<kFlatStages>(
                                    recv_meta, recv_smem, kChunkBytes, src_base + buf_off, step, recv_iter++);
                            });
                    }
                }
            }
        } else if (warp_id == 3) {
            // Recv Store Warp: recv_smem -> out_ptr (continuous pipeline) + c2_ack.
            if (lane_id == 0) {
                uint32_t recv_iter = 0;
                // Self copy stores.
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t slot_off = sm_byte_start + static_cast<size_t>(slot_idx) * slot_bytes;
                    const size_t slot_len = (slot_bytes < sm_byte_end - slot_off) ? slot_bytes : (sm_byte_end - slot_off);
                    emit_direct_chunks<false>(
                        local_rank, slot_off, slot_len, total_bytes, row_bytes, out_ptr,
                        [&](const uint8_t* nonflat_ptr, size_t buf_off, int step) {
                            uint8_t* dst = kDstFlat
                                ? (out_ptr + static_cast<size_t>(local_rank) * total_bytes + slot_off + buf_off)
                                : const_cast<uint8_t*>(nonflat_ptr);
                            pace_jit::tma_ring_store_chunk<kFlatStages, 1>(
                                recv_meta, recv_smem, kChunkBytes, dst, step, recv_iter, recv_iter);
                            ++recv_iter;
                        });
                }
                // Remote peers stores + early c2_ack as soon as last chunk of peer lands in smem.
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t slot_off = sm_byte_start + static_cast<size_t>(slot_idx) * slot_bytes;
                    const size_t slot_len = (slot_bytes < sm_byte_end - slot_off) ? slot_bytes : (sm_byte_end - slot_off);
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int src_peer = (local_rank + kNlr - 1 - ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                        emit_direct_chunks<kDstFlat>(
                            src_peer, slot_off, slot_len, total_bytes, row_bytes, out_ptr,
                            [&](const uint8_t* dst_c, size_t, int step) {
                                uint8_t* dst = const_cast<uint8_t*>(dst_c);
                                pace_jit::tma_ring_store_chunk<kFlatStages, 1>(
                                    recv_meta, recv_smem, kChunkBytes, dst, step, recv_iter, recv_iter);
                                ++recv_iter;
                            });
                        // Every chunk of src_peer in this slot has finished TMA load into smem.
                        tma_global_fence();
                        st_release_sys_global(c2_ack_st_ptr(src_peer), gslot + 1);
                    }
                }
                if (recv_iter > 0) {
                    tma_store_wait_complete<0>();
                    tma_global_fence();
                }
            }
        }

        __syncthreads();
        if (threadIdx.x == 0) {
            st_na_global(c1_gstart_ptr(), gstart_id + static_cast<uint64_t>(seg_batch));
        }
    } else {
        // ===== Mode 1: Small-Z Transpose 1D TMA (row_bytes < 16 KB, kNlr * row_bytes <= 32 KB) =====
        size_t row_start = 0, row_end = 0;
        get_work_range(num_rows, static_cast<int>(num_sms), static_cast<int>(sm_id), row_start, row_end);
        const size_t sm_rows = row_end - row_start;
        const size_t slot_rows = slot_bytes / row_bytes;
        const int seg_batch = (sm_rows > 0) ? static_cast<int>(ceil_div(sm_rows, slot_rows)) : 0;
        const size_t row_group = static_cast<size_t>(kTransStageMaxBytes) / (static_cast<size_t>(kNlr) * row_bytes);

        auto& flat_meta = *reinterpret_cast<pace_jit::TmaRingMeta<kFlatStages>*>(dyn_smem);
        auto& trans_meta = *reinterpret_cast<TransMeta*>(
            dyn_smem + align_up(sizeof(pace_jit::TmaRingMeta<kFlatStages>), static_cast<size_t>(64)));
        uint8_t* flat_smem = dyn_smem + kMetaPadBytes;
        uint8_t* trans_in_base = flat_smem + static_cast<size_t>(kFlatStages) * kChunkBytes;
        uint8_t* trans_out_base = trans_in_base + static_cast<size_t>(kTransStages) * kTransStageMaxBytes;

        if (threadIdx.x == 0) {
            pace_jit::tma_ring_init(flat_meta);
            trans_meta_init(trans_meta);
        }
        __syncthreads();

        const int Z_f4 = static_cast<int>(row_bytes >> 4);
        const bool z_pow2 = (Z_f4 & (Z_f4 - 1)) == 0;
        const int z_log2 = z_pow2 ? (__ffs(Z_f4) - 1) : 0;
        const int z_mask = Z_f4 - 1;

        if constexpr (kScatterDim == 0) {
            // ----- s0g1: Flat Send (16 KB TMA ring) + Transpose Recv (per-peer load -> smem interleave -> 32 KB TMA store) -----
            if (warp_id == 0) {
                // Send Load Warp (FLAT)
                if (lane_id == 0) {
                    uint32_t send_iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                        const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                        const size_t bytes = nr * row_bytes;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                            const uint8_t* src_base = in_ptr + (static_cast<size_t>(dst_peer) * num_rows + r0) * row_bytes;
                            for (size_t off = 0; off < bytes; off += kChunkBytes) {
                                const int step = static_cast<int>(
                                    (bytes - off < static_cast<size_t>(kChunkBytes)) ? (bytes - off) : static_cast<size_t>(kChunkBytes));
                                pace_jit::tma_ring_load_chunk<kFlatStages>(
                                    flat_meta, flat_smem, kChunkBytes, src_base + off, step, send_iter++);
                            }
                        }
                    }
                }
            } else if (warp_id == 1) {
                // Send Store Warp (FLAT -> NVL peer send buf)
                if (lane_id == 0) {
                    uint32_t send_iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                        const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                        const size_t bytes = nr * row_bytes;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                            if (slot_idx >= R) {
                                wait_sig_geq(c1_picked_ld_ptr(dst_peer), gslot + 1 - static_cast<size_t>(R),
                                             rank, sm_id, dst_peer, "s0g1_c1_picked");
                            }
                            uint8_t* dst_base = peer_send_st_ptr(gslot, dst_peer);
                            const uint32_t base_iter = send_iter;
                            uint32_t local_iter = 0;
                            for (size_t off = 0; off < bytes; off += kChunkBytes) {
                                const int step = static_cast<int>(
                                    (bytes - off < static_cast<size_t>(kChunkBytes)) ? (bytes - off) : static_cast<size_t>(kChunkBytes));
                                pace_jit::tma_ring_store_chunk<kFlatStages, 1>(
                                    flat_meta, flat_smem, kChunkBytes, dst_base + off, step,
                                    send_iter++, local_iter++);
                            }
                            drain_store_ring_and_fence<kFlatStages, 1>(flat_meta, base_iter, local_iter);
                            st_release_sys_global(c1_done_st_ptr(dst_peer), gslot + 1);
                        }
                    }
                }
            } else if (warp_id == 2) {
                // Recv Load Warp: wait c2_got, TMA load each peer + self into trans_in[s], then c2_ack.
                if (lane_id == 0) {
                    uint32_t iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                        const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                        for (int p = 0; p < kNlr; ++p) {
                            if (p == local_rank) continue;
                            wait_sig_geq(c2_got_ld_ptr(p), gslot + 1, rank, sm_id, p, "s0g1_c2_got");
                        }
                        tma_global_fence();

                        uint32_t slot_batches = 0;
                        for (size_t b_row = 0; b_row < nr; b_row += row_group) {
                            const size_t b_nr = (row_group < nr - b_row) ? row_group : (nr - b_row);
                            const int peer_bytes = static_cast<int>(b_nr * row_bytes);
                            const uint32_t s = iter & 1u;
                            const uint32_t phase = (iter >> 1) & 1u;
                            mbarrier_wait_parity(&trans_meta.in_empty[s], phase);
                            mbarrier_arrive_and_expect_tx(&trans_meta.in_full[s], peer_bytes * kNlr);
                            uint8_t* stage_in = trans_in_base + static_cast<size_t>(s) * kTransStageMaxBytes;
                            #pragma unroll
                            for (int p = 0; p < kNlr; ++p) {
                                const uint8_t* src_p = (p == local_rank)
                                    ? (in_ptr + (static_cast<size_t>(local_rank) * num_rows + r0 + b_row) * row_bytes)
                                    : (my_send_ld_ptr(gslot, p) + b_row * row_bytes);
                                tma_load_1d(stage_in + static_cast<size_t>(p) * peer_bytes, src_p,
                                            &trans_meta.in_full[s], peer_bytes);
                            }
                            ++iter;
                            ++slot_batches;
                        }
                        // Ensure all TMA loads from my_send_ld_ptr for this slot completed before c2_ack.
                        if (slot_batches >= 2) {
                            const uint32_t prev = iter - 2;
                            mbarrier_wait_parity(&trans_meta.in_full[prev & 1u], (prev >> 1) & 1u);
                        }
                        if (slot_batches >= 1) {
                            const uint32_t last = iter - 1;
                            mbarrier_wait_parity(&trans_meta.in_full[last & 1u], (last >> 1) & 1u);
                        }
                        tma_global_fence();
                        #pragma unroll
                        for (int p = 0; p < kNlr; ++p) {
                            if (p != local_rank) {
                                st_release_sys_global(c2_ack_st_ptr(p), gslot + 1);
                            }
                        }
                    }
                }
            } else if (warp_id == 3) {
                // Recv Store Warp: coalesced 1D TMA store trans_out[s] -> out_ptr.
                if (lane_id == 0) {
                    uint32_t iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                        const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                        for (size_t b_row = 0; b_row < nr; b_row += row_group) {
                            const size_t b_nr = (row_group < nr - b_row) ? row_group : (nr - b_row);
                            const int out_bytes = static_cast<int>(b_nr * static_cast<size_t>(kNlr) * row_bytes);
                            const uint32_t s = iter & 1u;
                            const uint32_t phase = (iter >> 1) & 1u;
                            mbarrier_wait_parity(&trans_meta.out_full[s], phase);
                            const uint8_t* stage_out = trans_out_base + static_cast<size_t>(s) * kTransStageMaxBytes;
                            uint8_t* dst = out_ptr + (r0 + b_row) * static_cast<size_t>(kNlr) * row_bytes;
                            tma_store_1d<true>(stage_out, dst, out_bytes);
                            tma_store_wait<1>();
                            if (iter >= 1) {
                                mbarrier_arrive(&trans_meta.out_empty[(iter - 1) & 1u]);
                            }
                            ++iter;
                        }
                    }
                    if (iter > 0) {
                        tma_store_wait_complete<0>();
                        tma_global_fence();
                    }
                }
            } else {
                // Warps 4..7 (128 threads): Smem Interleave [p][r][z] -> [r][p][z].
                const int pack_tid = threadIdx.x - 128;
                uint32_t iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                    const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                    for (size_t b_row = 0; b_row < nr; b_row += row_group) {
                        const int b_nr = static_cast<int>((row_group < nr - b_row) ? row_group : (nr - b_row));
                        const uint32_t s = iter & 1u;
                        const uint32_t phase = (iter >> 1) & 1u;
                        if (pack_tid == 0) {
                            mbarrier_wait_parity(&trans_meta.in_full[s], phase);
                            mbarrier_wait_parity(&trans_meta.out_empty[s], phase);
                        }
                        WG_BAR_SYNC(1, kPackThreads);

                        const float4* src_f4 = reinterpret_cast<const float4*>(
                            trans_in_base + static_cast<size_t>(s) * kTransStageMaxBytes);
                        float4* dst_f4 = reinterpret_cast<float4*>(
                            trans_out_base + static_cast<size_t>(s) * kTransStageMaxBytes);
                        const int total_f4 = b_nr * kNlr * Z_f4;
                        if (z_pow2) {
                            for (int idx = pack_tid; idx < total_f4; idx += kPackThreads) {
                                const int rp = idx >> z_log2;
                                const int z = idx & z_mask;
                                const int r = rp / kNlr;
                                const int p = rp - r * kNlr;
                                dst_f4[idx] = src_f4[((p * b_nr + r) << z_log2) + z];
                            }
                        } else {
                            for (int idx = pack_tid; idx < total_f4; idx += kPackThreads) {
                                const int rp = idx / Z_f4;
                                const int z = idx - rp * Z_f4;
                                const int r = rp / kNlr;
                                const int p = rp - r * kNlr;
                                dst_f4[idx] = src_f4[(p * b_nr + r) * Z_f4 + z];
                            }
                        }
                        tma_store_fence();
                        WG_BAR_SYNC(1, kPackThreads);
                        if (pack_tid == 0) {
                            mbarrier_arrive(&trans_meta.in_empty[s]);
                            mbarrier_arrive(&trans_meta.out_full[s]);
                        }
                        ++iter;
                    }
                }
            }
        } else {
            // ----- s1g0: Transpose Send (32 KB TMA load -> smem de-interleave -> per-peer TMA store) + Flat Recv (16 KB TMA ring) -----
            if (warp_id == 0) {
                // Send Load Warp: coalesced 1D TMA load in_ptr -> trans_in[s].
                if (lane_id == 0) {
                    uint32_t iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                        const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                        for (size_t b_row = 0; b_row < nr; b_row += row_group) {
                            const size_t b_nr = (row_group < nr - b_row) ? row_group : (nr - b_row);
                            const int in_bytes = static_cast<int>(b_nr * static_cast<size_t>(kNlr) * row_bytes);
                            const uint32_t s = iter & 1u;
                            const uint32_t phase = (iter >> 1) & 1u;
                            mbarrier_wait_parity(&trans_meta.in_empty[s], phase);
                            mbarrier_arrive_and_expect_tx(&trans_meta.in_full[s], in_bytes);
                            uint8_t* stage_in = trans_in_base + static_cast<size_t>(s) * kTransStageMaxBytes;
                            const uint8_t* src = in_ptr + (r0 + b_row) * static_cast<size_t>(kNlr) * row_bytes;
                            tma_load_1d(stage_in, src, &trans_meta.in_full[s], in_bytes);
                            ++iter;
                        }
                    }
                }
            } else if (warp_id == 1) {
                // Send Store Warp: per-peer TMA store trans_out[s] -> peer_send_st_ptr / self out_ptr + c1_done.
                if (lane_id == 0) {
                    uint32_t iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                        const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                        if (slot_idx >= R) {
                            #pragma unroll
                            for (int p = 0; p < kNlr; ++p) {
                                if (p == local_rank) continue;
                                wait_sig_geq(c1_picked_ld_ptr(p), gslot + 1 - static_cast<size_t>(R),
                                             rank, sm_id, p, "s1g0_c1_picked");
                            }
                        }
                        uint32_t batch_local = 0;
                        for (size_t b_row = 0; b_row < nr; b_row += row_group) {
                            const size_t b_nr = (row_group < nr - b_row) ? row_group : (nr - b_row);
                            const int peer_bytes = static_cast<int>(b_nr * row_bytes);
                            const uint32_t s = iter & 1u;
                            const uint32_t phase = (iter >> 1) & 1u;
                            mbarrier_wait_parity(&trans_meta.out_full[s], phase);
                            const uint8_t* stage_out = trans_out_base + static_cast<size_t>(s) * kTransStageMaxBytes;
                            #pragma unroll
                            for (int pp = 0; pp < kNlr; ++pp) {
                                const int peer = (local_rank + pp + static_cast<int>(sm_id)) % kNlr;
                                uint8_t* dst = (peer == local_rank)
                                    ? (out_ptr + (static_cast<size_t>(local_rank) * num_rows + r0 + b_row) * row_bytes)
                                    : (peer_send_st_ptr(gslot, peer) + b_row * row_bytes);
                                if (pp == kNlr - 1) {
                                    tma_store_1d<true>(stage_out + static_cast<size_t>(peer) * peer_bytes, dst, peer_bytes);
                                } else {
                                    tma_store_1d<false>(stage_out + static_cast<size_t>(peer) * peer_bytes, dst, peer_bytes);
                                }
                            }
                            tma_store_wait<1>();
                            if (batch_local >= 1) {
                                mbarrier_arrive(&trans_meta.out_empty[(iter - 1) & 1u]);
                            }
                            ++iter;
                            ++batch_local;
                        }
                        tma_store_wait_complete<0>();
                        tma_global_fence();
                        if (batch_local >= 1) {
                            mbarrier_arrive(&trans_meta.out_empty[(iter - 1) & 1u]);
                        }
                        #pragma unroll
                        for (int p = 0; p < kNlr; ++p) {
                            if (p != local_rank) {
                                st_release_sys_global(c1_done_st_ptr(p), gslot + 1);
                            }
                        }
                    }
                }
            } else if (warp_id == 2) {
                // Recv Load Warp (FLAT): wait c2_got -> 16 KB TMA load my_send_ld_ptr -> flat_smem.
                if (lane_id == 0) {
                    uint32_t recv_iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                        const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                        const size_t bytes = nr * row_bytes;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int src_peer = (local_rank + kNlr - 1 - ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                            wait_sig_geq(c2_got_ld_ptr(src_peer), gslot + 1, rank, sm_id, src_peer, "s1g0_c2_got");
                            tma_global_fence();
                            const uint8_t* src_base = my_send_ld_ptr(gslot, src_peer);
                            for (size_t off = 0; off < bytes; off += kChunkBytes) {
                                const int step = static_cast<int>(
                                    (bytes - off < static_cast<size_t>(kChunkBytes)) ? (bytes - off) : static_cast<size_t>(kChunkBytes));
                                pace_jit::tma_ring_load_chunk<kFlatStages>(
                                    flat_meta, flat_smem, kChunkBytes, src_base + off, step, recv_iter++);
                            }
                        }
                    }
                }
            } else if (warp_id == 3) {
                // Recv Store Warp (FLAT): 16 KB TMA store flat_smem -> out_ptr[src_peer] + c2_ack.
                if (lane_id == 0) {
                    uint32_t recv_iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                        const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                        const size_t bytes = nr * row_bytes;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int src_peer = (local_rank + kNlr - 1 - ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                            uint8_t* dst_base = out_ptr + (static_cast<size_t>(src_peer) * num_rows + r0) * row_bytes;
                            for (size_t off = 0; off < bytes; off += kChunkBytes) {
                                const int step = static_cast<int>(
                                    (bytes - off < static_cast<size_t>(kChunkBytes)) ? (bytes - off) : static_cast<size_t>(kChunkBytes));
                                pace_jit::tma_ring_store_chunk<kFlatStages, 1>(
                                    flat_meta, flat_smem, kChunkBytes, dst_base + off, step, recv_iter, recv_iter);
                                ++recv_iter;
                            }
                            tma_global_fence();
                            st_release_sys_global(c2_ack_st_ptr(src_peer), gslot + 1);
                        }
                    }
                    if (recv_iter > 0) {
                        tma_store_wait_complete<0>();
                        tma_global_fence();
                    }
                }
            } else {
                // Warps 4..7 (128 threads): Smem De-interleave [r][p][z] -> [p][r][z].
                const int pack_tid = threadIdx.x - 128;
                uint32_t iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                    const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                    for (size_t b_row = 0; b_row < nr; b_row += row_group) {
                        const int b_nr = static_cast<int>((row_group < nr - b_row) ? row_group : (nr - b_row));
                        const uint32_t s = iter & 1u;
                        const uint32_t phase = (iter >> 1) & 1u;
                        if (pack_tid == 0) {
                            mbarrier_wait_parity(&trans_meta.in_full[s], phase);
                            mbarrier_wait_parity(&trans_meta.out_empty[s], phase);
                        }
                        WG_BAR_SYNC(1, kPackThreads);

                        const float4* src_f4 = reinterpret_cast<const float4*>(
                            trans_in_base + static_cast<size_t>(s) * kTransStageMaxBytes);
                        float4* dst_f4 = reinterpret_cast<float4*>(
                            trans_out_base + static_cast<size_t>(s) * kTransStageMaxBytes);
                        const int total_f4 = b_nr * kNlr * Z_f4;
                        const bool b_pow2 = (b_nr & (b_nr - 1)) == 0;
                        const int b_log2 = b_pow2 ? (__ffs(b_nr) - 1) : 0;
                        const int b_mask = b_nr - 1;

                        if (z_pow2 && b_pow2) {
                            for (int idx = pack_tid; idx < total_f4; idx += kPackThreads) {
                                const int pr = idx >> z_log2;
                                const int z = idx & z_mask;
                                const int p = pr >> b_log2;
                                const int r = pr & b_mask;
                                dst_f4[idx] = src_f4[((r * kNlr + p) << z_log2) + z];
                            }
                        } else if (z_pow2) {
                            for (int idx = pack_tid; idx < total_f4; idx += kPackThreads) {
                                const int pr = idx >> z_log2;
                                const int z = idx & z_mask;
                                const int p = pr / b_nr;
                                const int r = pr - p * b_nr;
                                dst_f4[idx] = src_f4[((r * kNlr + p) << z_log2) + z];
                            }
                        } else {
                            for (int idx = pack_tid; idx < total_f4; idx += kPackThreads) {
                                const int pr = idx / Z_f4;
                                const int z = idx - pr * Z_f4;
                                const int p = pr / b_nr;
                                const int r = pr - p * b_nr;
                                dst_f4[idx] = src_f4[(r * kNlr + p) * Z_f4 + z];
                            }
                        }
                        tma_store_fence();
                        WG_BAR_SYNC(1, kPackThreads);
                        if (pack_tid == 0) {
                            mbarrier_arrive(&trans_meta.in_empty[s]);
                            mbarrier_arrive(&trans_meta.out_full[s]);
                        }
                        ++iter;
                    }
                }
            }
        }

        __syncthreads();
        if (threadIdx.x == 0) {
            st_na_global(c1_gstart_ptr(), gstart_id + static_cast<uint64_t>(seg_batch));
        }
    }
#else
    (void)in_ptr; (void)out_ptr; (void)num_rows; (void)row_bytes;
    (void)gin_win_ptr; (void)p2p_ptrs; (void)gmem_barrier;
    (void)nvl_ring; (void)rdma_ring; (void)rdma_unroll; (void)rank;
    DEVICE_ASSERT(false && "pace_sg_tma_kernel requires sm_90+");
#endif
}
