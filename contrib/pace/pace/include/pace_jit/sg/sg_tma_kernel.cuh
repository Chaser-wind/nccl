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
#define PACE_SG_TMA_FLAT_STAGES 6
#endif

namespace pace_sg_tma {

constexpr int kNlr = PACE_SG_TMA_NLR;
constexpr int kScatterDim = PACE_SG_TMA_SCATTER_DIM;
constexpr int kMode = PACE_SG_TMA_MODE;
constexpr int kFlatStages = PACE_SG_TMA_FLAT_STAGES;
constexpr int kChunkBytes = 16384;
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

// Vectorized self-copy for a single warp (32 threads) covering rows [row_start, row_end).
// Runs in parallel with NVLink TMA warps from t = 0 so self-copy latency is completely hidden.
template <int kSdim, typename VecT>
__device__ __forceinline__ void self_copy_warp(
    const uint8_t* in_ptr,
    uint8_t* out_ptr,
    size_t num_rows,
    size_t row_start,
    size_t sm_rows,
    size_t row_bytes,
    int local_rank,
    int lane_id) {
    constexpr int kVecShift = (sizeof(VecT) == 32) ? 5 : 4;
    const size_t z_vec = row_bytes >> kVecShift;
    const size_t total_vec = sm_rows * z_vec;
    if (total_vec == 0) return;

    const bool z_pow2 = (z_vec & (z_vec - 1)) == 0;
    const int z_log2 = z_pow2 ? (__ffsll(static_cast<long long>(z_vec)) - 1) : 0;
    const size_t z_mask = z_vec - 1;

    const VecT* in_v = reinterpret_cast<const VecT*>(in_ptr);
    VecT* out_v = reinterpret_cast<VecT*>(out_ptr);

    if constexpr (kSdim == 0) {
        // s0g1: flat src -> strided dst
        const VecT* flat_src = in_v + (static_cast<size_t>(local_rank) * num_rows + row_start) * z_vec;
        auto ld_fn = [&](const size_t idx) -> VecT { return ld_nc_global(flat_src + idx); };
        if (z_pow2) {
            auto st_fn = [&](const size_t idx, const VecT& v) {
                const size_t r = row_start + (idx >> z_log2);
                const size_t c = idx & z_mask;
                st_na_global(out_v + ((r * static_cast<size_t>(kNlr) + static_cast<size_t>(local_rank)) << z_log2) + c, v);
            };
            UNROLLED_WARP_COPY(4, lane_id, static_cast<int>(total_vec), static_cast<size_t>(0), static_cast<size_t>(0), ld_fn, st_fn);
        } else {
            auto st_fn = [&](const size_t idx, const VecT& v) {
                const size_t r_off = idx / z_vec;
                const size_t c = idx - r_off * z_vec;
                const size_t r = row_start + r_off;
                st_na_global(out_v + (r * static_cast<size_t>(kNlr) + static_cast<size_t>(local_rank)) * z_vec + c, v);
            };
            UNROLLED_WARP_COPY(4, lane_id, static_cast<int>(total_vec), static_cast<size_t>(0), static_cast<size_t>(0), ld_fn, st_fn);
        }
    } else {
        // s1g0: strided src -> flat dst
        VecT* flat_dst = out_v + (static_cast<size_t>(local_rank) * num_rows + row_start) * z_vec;
        auto st_fn = [&](const size_t idx, const VecT& v) { st_na_global(flat_dst + idx, v); };
        if (z_pow2) {
            auto ld_fn = [&](const size_t idx) -> VecT {
                const size_t r = row_start + (idx >> z_log2);
                const size_t c = idx & z_mask;
                return ld_nc_global(in_v + ((r * static_cast<size_t>(kNlr) + static_cast<size_t>(local_rank)) << z_log2) + c);
            };
            UNROLLED_WARP_COPY(4, lane_id, static_cast<int>(total_vec), static_cast<size_t>(0), static_cast<size_t>(0), ld_fn, st_fn);
        } else {
            auto ld_fn = [&](const size_t idx) -> VecT {
                const size_t r_off = idx / z_vec;
                const size_t c = idx - r_off * z_vec;
                const size_t r = row_start + r_off;
                return ld_nc_global(in_v + (r * static_cast<size_t>(kNlr) + static_cast<size_t>(local_rank)) * z_vec + c);
            };
            UNROLLED_WARP_COPY(4, lane_id, static_cast<int>(total_vec), static_cast<size_t>(0), static_cast<size_t>(0), ld_fn, st_fn);
        }
    }
}

// Scatter 16 KB (or tail) smem chunk to strided out_ptr for s0g1 Recv Unpack Group (128 threads).
template <typename VecT>
__device__ __forceinline__ void unpack_smem_to_strided_out(
    const uint8_t* smem_stage,
    uint8_t* out_ptr,
    size_t r0,
    size_t off,
    int step,
    size_t row_bytes,
    int src_peer,
    int pack_tid) {
    constexpr int kVecShift = (sizeof(VecT) == 32) ? 5 : 4;
    const size_t z_vec = row_bytes >> kVecShift;
    const int n_vec = step >> kVecShift;
    const size_t base_vec = off >> kVecShift;
    const bool z_pow2 = (z_vec & (z_vec - 1)) == 0;
    const int z_log2 = z_pow2 ? (__ffsll(static_cast<long long>(z_vec)) - 1) : 0;
    const size_t z_mask = z_vec - 1;

    const VecT* src_s = reinterpret_cast<const VecT*>(smem_stage);
    VecT* out_v = reinterpret_cast<VecT*>(out_ptr);

    if (z_pow2) {
        #pragma unroll 4
        for (int idx = pack_tid; idx < n_vec; idx += kPackThreads) {
            const size_t b = base_vec + static_cast<size_t>(idx);
            const size_t r = r0 + (b >> z_log2);
            const size_t c = b & z_mask;
            st_na_global(out_v + ((r * static_cast<size_t>(kNlr) + static_cast<size_t>(src_peer)) << z_log2) + c, src_s[idx]);
        }
    } else {
        #pragma unroll 4
        for (int idx = pack_tid; idx < n_vec; idx += kPackThreads) {
            const size_t b = base_vec + static_cast<size_t>(idx);
            const size_t r_off = b / z_vec;
            const size_t c = b - r_off * z_vec;
            const size_t r = r0 + r_off;
            st_na_global(out_v + (r * static_cast<size_t>(kNlr) + static_cast<size_t>(src_peer)) * z_vec + c, src_s[idx]);
        }
    }
}

// Gather strided in_ptr into contiguous 16 KB (or tail) smem chunk for s1g0 Send Pack Group (128 threads).
template <typename VecT>
__device__ __forceinline__ void pack_strided_in_to_smem(
    const uint8_t* in_ptr,
    uint8_t* smem_stage,
    size_t r0,
    size_t off,
    int step,
    size_t row_bytes,
    int dst_peer,
    int pack_tid) {
    constexpr int kVecShift = (sizeof(VecT) == 32) ? 5 : 4;
    const size_t z_vec = row_bytes >> kVecShift;
    const int n_vec = step >> kVecShift;
    const size_t base_vec = off >> kVecShift;
    const bool z_pow2 = (z_vec & (z_vec - 1)) == 0;
    const int z_log2 = z_pow2 ? (__ffsll(static_cast<long long>(z_vec)) - 1) : 0;
    const size_t z_mask = z_vec - 1;

    const VecT* in_v = reinterpret_cast<const VecT*>(in_ptr);
    VecT* dst_s = reinterpret_cast<VecT*>(smem_stage);

    if (z_pow2) {
        #pragma unroll 4
        for (int idx = pack_tid; idx < n_vec; idx += kPackThreads) {
            const size_t b = base_vec + static_cast<size_t>(idx);
            const size_t r = r0 + (b >> z_log2);
            const size_t c = b & z_mask;
            dst_s[idx] = ld_nc_global(in_v + ((r * static_cast<size_t>(kNlr) + static_cast<size_t>(dst_peer)) << z_log2) + c);
        }
    } else {
        #pragma unroll 4
        for (int idx = pack_tid; idx < n_vec; idx += kPackThreads) {
            const size_t b = base_vec + static_cast<size_t>(idx);
            const size_t r_off = b / z_vec;
            const size_t c = b - r_off * z_vec;
            const size_t r = r0 + r_off;
            dst_s[idx] = ld_nc_global(in_v + (r * static_cast<size_t>(kNlr) + static_cast<size_t>(dst_peer)) * z_vec + c);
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

    // Unified dual N-stage 16 KB TMA ring layout (96 KB send + 96 KB recv = 192 KB for N=6).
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

        constexpr bool kSrcFlat = (kScatterDim == 0);
        constexpr bool kDstFlat = (kScatterDim == 1);

        if (warp_id == 0) {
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
            if (lane_id == 0) {
                uint32_t send_iter = 0;
                const bool per_peer_drain = (seg_batch <= 1);
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t slot_off = sm_byte_start + static_cast<size_t>(slot_idx) * slot_bytes;
                    const size_t slot_len = (slot_bytes < sm_byte_end - slot_off) ? slot_bytes : (sm_byte_end - slot_off);
                    if (!per_peer_drain && slot_idx >= R) {
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                            wait_sig_geq(c1_picked_ld_ptr(dst_peer), gslot + 1 - static_cast<size_t>(R),
                                         rank, sm_id, dst_peer, "m0_c1_picked");
                        }
                    }
                    const uint32_t slot_base_iter = send_iter;
                    uint32_t slot_local_iter = 0;
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                        if (per_peer_drain && slot_idx >= R) {
                            wait_sig_geq(c1_picked_ld_ptr(dst_peer), gslot + 1 - static_cast<size_t>(R),
                                         rank, sm_id, dst_peer, "m0_c1_picked");
                        }
                        uint8_t* dst_base = peer_send_st_ptr(gslot, dst_peer);
                        const uint32_t peer_base_iter = send_iter;
                        uint32_t peer_local_iter = 0;
                        emit_direct_chunks<kSrcFlat>(
                            dst_peer, slot_off, slot_len, total_bytes, row_bytes, in_ptr,
                            [&](const uint8_t*, size_t buf_off, int step) {
                                const uint32_t loc = per_peer_drain ? peer_local_iter++ : slot_local_iter++;
                                pace_jit::tma_ring_store_chunk<kFlatStages, 1>(
                                    send_meta, send_smem, kChunkBytes, dst_base + buf_off, step,
                                    send_iter++, loc);
                            });
                        if (per_peer_drain) {
                            drain_store_ring_and_fence<kFlatStages, 1>(send_meta, peer_base_iter, peer_local_iter);
                            st_release_sys_global(c1_done_st_ptr(dst_peer), gslot + 1);
                        }
                    }
                    if (!per_peer_drain) {
                        drain_store_ring_and_fence<kFlatStages, 1>(send_meta, slot_base_iter, slot_local_iter);
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                            st_release_sys_global(c1_done_st_ptr(dst_peer), gslot + 1);
                        }
                    }
                }
            }
        } else if (warp_id == 2) {
            if (lane_id == 0) {
                uint32_t recv_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t slot_off = sm_byte_start + static_cast<size_t>(slot_idx) * slot_bytes;
                    const size_t slot_len = (slot_bytes < sm_byte_end - slot_off) ? slot_bytes : (sm_byte_end - slot_off);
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
            if (lane_id == 0) {
                uint32_t recv_iter = 0;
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
        // ===== Mode 1: Hybrid Direct-Smem + 16 KB TMA (row_bytes < 16 KB, N=6 deep rings) =====
        // Every NVLink & peer-buffer TMA transfer is a full 16 KB chunk with N=6 ring depth;
        // the strided local-HBM side uses 128-thread vectorized float8/float4 directly to/from smem;
        // a dedicated Self-Copy Warp overlaps local self-copy from t=0 with zero interference.
        size_t row_start = 0, row_end = 0;
        get_work_range(num_rows, static_cast<int>(num_sms), static_cast<int>(sm_id), row_start, row_end);
        const size_t sm_rows = row_end - row_start;
        const size_t slot_rows = slot_bytes / row_bytes;
        const int seg_batch = (sm_rows > 0) ? static_cast<int>(ceil_div(sm_rows, slot_rows)) : 0;

        const bool aligned_32 =
            ((row_bytes & 31) == 0) &&
            ((reinterpret_cast<uintptr_t>(in_ptr) & 31) == 0) &&
            ((reinterpret_cast<uintptr_t>(out_ptr) & 31) == 0);

        if constexpr (kScatterDim == 0) {
            // ----- s0g1: Flat 16 KB TMA Send (Warps 0,1) + Independent 16 KB TMA Recv (Warp 2)
            //             + Vectorized Unpack (Warps 4..7) + Dedicated Self-Copy (Warp 3) -----
            if (warp_id == 0) {
                // Send Load Warp (FLAT 16 KB TMA load in_ptr -> send_smem)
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
                                    send_meta, send_smem, kChunkBytes, src_base + off, step, send_iter++);
                            }
                        }
                    }
                }
            } else if (warp_id == 1) {
                // Send Store Warp (FLAT 16 KB TMA store send_smem -> peer_send_st_ptr)
                if (lane_id == 0) {
                    uint32_t send_iter = 0;
                    const bool per_peer_drain = (seg_batch <= 1);
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                        const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                        const size_t bytes = nr * row_bytes;
                        if (!per_peer_drain && slot_idx >= R) {
                            for (int p = 0; p < kNlr - 1; ++p) {
                                const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                                wait_sig_geq(c1_picked_ld_ptr(dst_peer), gslot + 1 - static_cast<size_t>(R),
                                             rank, sm_id, dst_peer, "s0g1_c1_picked");
                            }
                        }
                        const uint32_t slot_base_iter = send_iter;
                        uint32_t slot_local_iter = 0;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                            if (per_peer_drain && slot_idx >= R) {
                                wait_sig_geq(c1_picked_ld_ptr(dst_peer), gslot + 1 - static_cast<size_t>(R),
                                             rank, sm_id, dst_peer, "s0g1_c1_picked");
                            }
                            uint8_t* dst_base = peer_send_st_ptr(gslot, dst_peer);
                            const uint32_t peer_base_iter = send_iter;
                            uint32_t peer_local_iter = 0;
                            for (size_t off = 0; off < bytes; off += kChunkBytes) {
                                const int step = static_cast<int>(
                                    (bytes - off < static_cast<size_t>(kChunkBytes)) ? (bytes - off) : static_cast<size_t>(kChunkBytes));
                                const uint32_t loc = per_peer_drain ? peer_local_iter++ : slot_local_iter++;
                                pace_jit::tma_ring_store_chunk<kFlatStages, 1>(
                                    send_meta, send_smem, kChunkBytes, dst_base + off, step,
                                    send_iter++, loc);
                            }
                            if (per_peer_drain) {
                                drain_store_ring_and_fence<kFlatStages, 1>(send_meta, peer_base_iter, peer_local_iter);
                                st_release_sys_global(c1_done_st_ptr(dst_peer), gslot + 1);
                            }
                        }
                        if (!per_peer_drain) {
                            drain_store_ring_and_fence<kFlatStages, 1>(send_meta, slot_base_iter, slot_local_iter);
                            for (int p = 0; p < kNlr - 1; ++p) {
                                const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                                st_release_sys_global(c1_done_st_ptr(dst_peer), gslot + 1);
                            }
                        }
                    }
                }
            } else if (warp_id == 2) {
                // Recv Load Warp: poll EACH peer independently -> 16 KB TMA load into recv_smem.
                if (lane_id == 0) {
                    uint32_t recv_iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                        const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                        const size_t bytes = nr * row_bytes;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int src_peer = (local_rank + kNlr - 1 - ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                            wait_sig_geq(c2_got_ld_ptr(src_peer), gslot + 1, rank, sm_id, src_peer, "s0g1_c2_got");
                            tma_global_fence();
                            const uint8_t* src_base = my_send_ld_ptr(gslot, src_peer);
                            for (size_t off = 0; off < bytes; off += kChunkBytes) {
                                const int step = static_cast<int>(
                                    (bytes - off < static_cast<size_t>(kChunkBytes)) ? (bytes - off) : static_cast<size_t>(kChunkBytes));
                                pace_jit::tma_ring_load_chunk<kFlatStages>(
                                    recv_meta, recv_smem, kChunkBytes, src_base + off, step, recv_iter++);
                            }
                        }
                    }
                }
            } else if (warp_id == 3) {
                // Dedicated Self-Copy Warp: flat in_ptr[local_rank] -> strided out_ptr[local_rank].
                if constexpr (SG_F8_ARCH_SUPPORTED) {
                    if (aligned_32) {
                        self_copy_warp<0, float8>(in_ptr, out_ptr, num_rows, row_start, sm_rows, row_bytes, local_rank, lane_id);
                    } else {
                        self_copy_warp<0, float4>(in_ptr, out_ptr, num_rows, row_start, sm_rows, row_bytes, local_rank, lane_id);
                    }
                } else {
                    self_copy_warp<0, float4>(in_ptr, out_ptr, num_rows, row_start, sm_rows, row_bytes, local_rank, lane_id);
                }
            } else {
                // Warps 4..7 (128 threads): Unpack 16 KB recv_smem chunks -> strided out_ptr + early c2_ack.
                const int pack_tid = threadIdx.x - 128;
                uint32_t recv_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                    const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                    const size_t bytes = nr * row_bytes;
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int src_peer = (local_rank + kNlr - 1 - ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                        for (size_t off = 0; off < bytes; off += kChunkBytes) {
                            const int step = static_cast<int>(
                                (bytes - off < static_cast<size_t>(kChunkBytes)) ? (bytes - off) : static_cast<size_t>(kChunkBytes));
                            const uint32_t stage = recv_iter % static_cast<uint32_t>(kFlatStages);
                            const uint32_t phase = (recv_iter / static_cast<uint32_t>(kFlatStages)) & 1u;
                            if (pack_tid == 0) {
                                mbarrier_wait_parity(&recv_meta.full[stage], phase);
                                if (off + static_cast<size_t>(step) == bytes) {
                                    // All chunks of src_peer in gslot finished TMA load into smem.
                                    tma_global_fence();
                                    st_release_sys_global(c2_ack_st_ptr(src_peer), gslot + 1);
                                }
                            }
                            WG_BAR_SYNC(1, kPackThreads);

                            const uint8_t* stage_ptr = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                            if constexpr (SG_F8_ARCH_SUPPORTED) {
                                if (aligned_32 && ((step & 31) == 0)) {
                                    unpack_smem_to_strided_out<float8>(
                                        stage_ptr, out_ptr, r0, off, step, row_bytes, src_peer, pack_tid);
                                } else {
                                    unpack_smem_to_strided_out<float4>(
                                        stage_ptr, out_ptr, r0, off, step, row_bytes, src_peer, pack_tid);
                                }
                            } else {
                                unpack_smem_to_strided_out<float4>(
                                    stage_ptr, out_ptr, r0, off, step, row_bytes, src_peer, pack_tid);
                            }
                            WG_BAR_SYNC(1, kPackThreads);
                            if (pack_tid == 0) {
                                mbarrier_arrive(&recv_meta.empty[stage]);
                            }
                            ++recv_iter;
                        }
                    }
                }
            }
        } else {
            // ----- s1g0: Dedicated Self-Copy (Warp 0) + Vectorized Pack (Warps 4..7)
            //             + 16 KB TMA Send Store (Warp 1) + Flat 16 KB TMA Recv (Warps 2,3) -----
            if (warp_id == 0) {
                // Dedicated Self-Copy Warp: strided in_ptr[local_rank] -> flat out_ptr[local_rank].
                if constexpr (SG_F8_ARCH_SUPPORTED) {
                    if (aligned_32) {
                        self_copy_warp<1, float8>(in_ptr, out_ptr, num_rows, row_start, sm_rows, row_bytes, local_rank, lane_id);
                    } else {
                        self_copy_warp<1, float4>(in_ptr, out_ptr, num_rows, row_start, sm_rows, row_bytes, local_rank, lane_id);
                    }
                } else {
                    self_copy_warp<1, float4>(in_ptr, out_ptr, num_rows, row_start, sm_rows, row_bytes, local_rank, lane_id);
                }
            } else if (warp_id == 1) {
                // Send Store Warp: 16 KB TMA store send_smem -> peer_send_st_ptr + c1_done.
                if (lane_id == 0) {
                    uint32_t send_iter = 0;
                    const bool per_peer_drain = (seg_batch <= 1);
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                        const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                        const size_t bytes = nr * row_bytes;
                        if (!per_peer_drain && slot_idx >= R) {
                            for (int p = 0; p < kNlr - 1; ++p) {
                                const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                                wait_sig_geq(c1_picked_ld_ptr(dst_peer), gslot + 1 - static_cast<size_t>(R),
                                             rank, sm_id, dst_peer, "s1g0_c1_picked");
                            }
                        }
                        const uint32_t slot_base_iter = send_iter;
                        uint32_t slot_local_iter = 0;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                            if (per_peer_drain && slot_idx >= R) {
                                wait_sig_geq(c1_picked_ld_ptr(dst_peer), gslot + 1 - static_cast<size_t>(R),
                                             rank, sm_id, dst_peer, "s1g0_c1_picked");
                            }
                            uint8_t* dst_base = peer_send_st_ptr(gslot, dst_peer);
                            const uint32_t peer_base_iter = send_iter;
                            uint32_t peer_local_iter = 0;
                            for (size_t off = 0; off < bytes; off += kChunkBytes) {
                                const int step = static_cast<int>(
                                    (bytes - off < static_cast<size_t>(kChunkBytes)) ? (bytes - off) : static_cast<size_t>(kChunkBytes));
                                const uint32_t loc = per_peer_drain ? peer_local_iter++ : slot_local_iter++;
                                pace_jit::tma_ring_store_chunk<kFlatStages, 1>(
                                    send_meta, send_smem, kChunkBytes, dst_base + off, step,
                                    send_iter++, loc);
                            }
                            if (per_peer_drain) {
                                drain_store_ring_and_fence<kFlatStages, 1>(send_meta, peer_base_iter, peer_local_iter);
                                st_release_sys_global(c1_done_st_ptr(dst_peer), gslot + 1);
                            }
                        }
                        if (!per_peer_drain) {
                            drain_store_ring_and_fence<kFlatStages, 1>(send_meta, slot_base_iter, slot_local_iter);
                            for (int p = 0; p < kNlr - 1; ++p) {
                                const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                                st_release_sys_global(c1_done_st_ptr(dst_peer), gslot + 1);
                            }
                        }
                    }
                }
            } else if (warp_id == 2) {
                // Recv Load Warp (FLAT 16 KB TMA load my_send_ld_ptr -> recv_smem)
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
                                    recv_meta, recv_smem, kChunkBytes, src_base + off, step, recv_iter++);
                            }
                        }
                    }
                }
            } else if (warp_id == 3) {
                // Recv Store Warp (FLAT 16 KB TMA store recv_smem -> out_ptr[src_peer] + c2_ack)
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
                                    recv_meta, recv_smem, kChunkBytes, dst_base + off, step, recv_iter, recv_iter);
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
                // Warps 4..7 (128 threads): Gather strided in_ptr -> contiguous 16 KB send_smem chunks.
                const int pack_tid = threadIdx.x - 128;
                uint32_t send_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t r0 = row_start + static_cast<size_t>(slot_idx) * slot_rows;
                    const size_t nr = (slot_rows < row_end - r0) ? slot_rows : (row_end - r0);
                    const size_t bytes = nr * row_bytes;
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                        for (size_t off = 0; off < bytes; off += kChunkBytes) {
                            const int step = static_cast<int>(
                                (bytes - off < static_cast<size_t>(kChunkBytes)) ? (bytes - off) : static_cast<size_t>(kChunkBytes));
                            const uint32_t stage = send_iter % static_cast<uint32_t>(kFlatStages);
                            const uint32_t phase = (send_iter / static_cast<uint32_t>(kFlatStages)) & 1u;
                            if (pack_tid == 0) {
                                mbarrier_wait_parity(&send_meta.empty[stage], phase);
                            }
                            WG_BAR_SYNC(1, kPackThreads);

                            uint8_t* stage_ptr = send_smem + static_cast<size_t>(stage) * kChunkBytes;
                            if constexpr (SG_F8_ARCH_SUPPORTED) {
                                if (aligned_32 && ((step & 31) == 0)) {
                                    pack_strided_in_to_smem<float8>(
                                        in_ptr, stage_ptr, r0, off, step, row_bytes, dst_peer, pack_tid);
                                } else {
                                    pack_strided_in_to_smem<float4>(
                                        in_ptr, stage_ptr, r0, off, step, row_bytes, dst_peer, pack_tid);
                                }
                            } else {
                                pack_strided_in_to_smem<float4>(
                                    in_ptr, stage_ptr, r0, off, step, row_bytes, dst_peer, pack_tid);
                            }
                            tma_store_fence();
                            WG_BAR_SYNC(1, kPackThreads);
                            if (pack_tid == 0) {
                                mbarrier_arrive(&send_meta.full[stage]);
                            }
                            ++send_iter;
                        }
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
