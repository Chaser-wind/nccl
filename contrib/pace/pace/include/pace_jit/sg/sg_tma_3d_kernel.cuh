#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda.h>

#include <pace_jit/sg/sg_common.cuh>

#ifndef PACE_SG_TMA3D_NLR
#define PACE_SG_TMA3D_NLR 4
#endif
#ifndef PACE_SG_TMA3D_SCATTER_DIM
#define PACE_SG_TMA3D_SCATTER_DIM 0
#endif
#ifndef PACE_SG_TMA3D_OUT_USE_3D
#define PACE_SG_TMA3D_OUT_USE_3D 1
#endif
#ifndef PACE_SG_TMA3D_STAGES
#define PACE_SG_TMA3D_STAGES 5
#endif
#ifndef PACE_SG_TMA3D_SELF_STAGES
#define PACE_SG_TMA3D_SELF_STAGES 2
#endif

namespace pace_sg_tma3d {

constexpr int kNlr = PACE_SG_TMA3D_NLR;
constexpr int kScatterDim = PACE_SG_TMA3D_SCATTER_DIM;
constexpr bool kOutUse3D = (PACE_SG_TMA3D_OUT_USE_3D != 0);
constexpr int kStages = PACE_SG_TMA3D_STAGES;
constexpr int kSelfStages = PACE_SG_TMA3D_SELF_STAGES;
constexpr int kChunkBytes = 16384;
constexpr int kMetaPadBytes = 1024;
constexpr int kNumThreads = 192;

struct alignas(128) SmemAlign128 {
    uint8_t bytes[128];
};

static_assert(kNlr >= 2 && kNlr <= 8, "PACE_SG_TMA3D_NLR must be in [2, 8]");
static_assert(kScatterDim == 0 || kScatterDim == 1, "PACE_SG_TMA3D_SCATTER_DIM must be 0 or 1");
static_assert(kStages >= 2, "PACE_SG_TMA3D_STAGES must be >= 2");
static_assert(kSelfStages >= 2, "PACE_SG_TMA3D_SELF_STAGES must be >= 2");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

__device__ __forceinline__ void tma_global_fence() {
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ void wait_sig_geq(
    const uint64_t* ptr, uint64_t want, int rank, uint32_t sm_id, int peer, const char* tag) {
    auto bt = clock64();
    while (ld_acquire_sys_global(ptr) < want) {
        if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d sm %u] sg_tma3d %s stuck peer=%d want=%lu got=%lu\n",
                   rank, sm_id, tag, peer, static_cast<unsigned long>(want),
                   static_cast<unsigned long>(ld_acquire_sys_global(ptr)));
            __trap();
        }
    }
}

template <int kRingStages, int kReadWaitGroup = 1>
__device__ __forceinline__ void drain_store_ring_and_fence(
    pace_jit::TmaRingMeta<kRingStages>& meta, uint32_t base_iter, uint32_t num_chunks) {
    if (num_chunks == 0) return;
    tma_store_wait_complete<0>();
    tma_global_fence();
    const uint32_t tail = num_chunks < static_cast<uint32_t>(kReadWaitGroup)
                              ? num_chunks
                              : static_cast<uint32_t>(kReadWaitGroup);
    for (uint32_t t = 0; t < tail; ++t) {
        const uint32_t done_iter = base_iter + num_chunks - tail + t;
        mbarrier_arrive(&meta.empty[done_iter % static_cast<uint32_t>(kRingStages)]);
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

}  // namespace pace_sg_tma3d

extern "C" __global__ void __launch_bounds__(pace_sg_tma3d::kNumThreads, 1)
pace_sg_tma_3d_kernel(
    const __grid_constant__ CUtensorMap in_tmap,
    const __grid_constant__ CUtensorMap out_tmap,
    uint8_t* out_ptr,
    size_t S_chunk,
    size_t H_chunk,
    size_t box_H,
    size_t box_S,
    size_t tile_row_bytes,
    size_t tile_bytes,
    void* gin_win_ptr,
    void** p2p_ptrs,
    int* gmem_barrier,
    int nvl_ring,
    int rdma_ring,
    size_t rdma_unroll,
    int rank) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_sg_tma3d;
    extern __shared__ SmemAlign128 dyn_smem_aligned[];
    uint8_t* dyn_smem = dyn_smem_aligned[0].bytes;
    (void)out_tmap;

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

    constexpr size_t kMetaStride = align_up(sizeof(pace_jit::TmaRingMeta<kStages>), static_cast<size_t>(64));
    constexpr size_t kSelfMetaStride = align_up(sizeof(pace_jit::TmaRingMeta<kSelfStages>), static_cast<size_t>(64));
    constexpr size_t kPeerRingOff = 2 * kMetaStride + kSelfMetaStride;
    static_assert(kPeerRingOff + static_cast<size_t>(kStages) * sizeof(int) <= kMetaPadBytes,
                  "TMA3D ring metadata exceeds kMetaPadBytes");

    auto& send_meta = *reinterpret_cast<pace_jit::TmaRingMeta<kStages>*>(dyn_smem);
    auto& recv_meta = *reinterpret_cast<pace_jit::TmaRingMeta<kStages>*>(dyn_smem + kMetaStride);
    auto& self_meta = *reinterpret_cast<pace_jit::TmaRingMeta<kSelfStages>*>(dyn_smem + 2 * kMetaStride);
    volatile int* recv_peer_ring = reinterpret_cast<volatile int*>(dyn_smem + kPeerRingOff);

    uint8_t* send_smem = dyn_smem + kMetaPadBytes;
    uint8_t* recv_smem = send_smem + static_cast<size_t>(kStages) * kChunkBytes;
    uint8_t* self_smem = recv_smem + static_cast<size_t>(kStages) * kChunkBytes;

    if (threadIdx.x == 0) {
        pace_jit::tma_ring_init(send_meta);
        pace_jit::tma_ring_init(recv_meta);
        pace_jit::tma_ring_init(self_meta);
    }
    __syncthreads();

    const size_t num_h_tiles = H_chunk / box_H;
    const size_t total_s_tiles = ceil_div(S_chunk, box_S);
    const size_t total_tiles = total_s_tiles * num_h_tiles;

    size_t tile_start = 0, tile_end = 0;
    get_work_range(total_tiles, static_cast<int>(num_sms), static_cast<int>(sm_id), tile_start, tile_end);
    const size_t sm_tiles = tile_end - tile_start;
    const size_t tiles_per_slot = slot_bytes / tile_bytes;
    const int seg_batch = (sm_tiles > 0) ? static_cast<int>(ceil_div(sm_tiles, tiles_per_slot)) : 0;
    const int tile_bytes_i32 = static_cast<int>(tile_bytes);

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    if (warp_id == 0) {
        if (lane_id == 0) {
            uint32_t send_iter = 0;
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                for (int p = 0; p < kNlr - 1; ++p) {
                    const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                    for (size_t k = 0; k < nt; ++k) {
                        const size_t ti = t0 + k;
                        const size_t s_tile = ti / num_h_tiles;
                        const size_t h_tile = ti - s_tile * num_h_tiles;
                        const int32_t s_off = static_cast<int32_t>(s_tile * box_S);
                        const int32_t h_off = static_cast<int32_t>(h_tile * box_H);
                        const int32_t c1 = (kScatterDim == 1)
                            ? (dst_peer * static_cast<int32_t>(H_chunk) + h_off)
                            : h_off;
                        const int32_t c2 = (kScatterDim == 0)
                            ? (dst_peer * static_cast<int32_t>(S_chunk) + s_off)
                            : s_off;
                        pace_jit::tma_ring_load_3d<kStages>(
                            send_meta, send_smem, kChunkBytes, &in_tmap,
                            0, c1, c2, tile_bytes_i32, send_iter++);
                    }
                }
            }
        }
    } else if (warp_id == 1) {
        if (lane_id == 0) {
            uint32_t send_iter = 0;
            const bool per_peer_drain = (seg_batch <= 1);
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                if (!per_peer_drain && slot_idx >= R) {
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                        wait_sig_geq(c1_picked_ld_ptr(dst_peer), gslot + 1 - static_cast<size_t>(R),
                                     rank, sm_id, dst_peer, "c1_picked");
                    }
                }
                const uint32_t slot_base_iter = send_iter;
                uint32_t slot_local_iter = 0;
                for (int p = 0; p < kNlr - 1; ++p) {
                    const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                    if (per_peer_drain && slot_idx >= R) {
                        wait_sig_geq(c1_picked_ld_ptr(dst_peer), gslot + 1 - static_cast<size_t>(R),
                                     rank, sm_id, dst_peer, "c1_picked");
                    }
                    uint8_t* dst_base = peer_send_st_ptr(gslot, dst_peer);
                    const uint32_t peer_base_iter = send_iter;
                    uint32_t peer_local_iter = 0;
                    for (size_t k = 0; k < nt; ++k) {
                        const size_t ti = t0 + k;
                        const size_t s_off = (ti / num_h_tiles) * box_S;
                        const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                        const int step = static_cast<int>(valid_s * tile_row_bytes);
                        const uint32_t loc = per_peer_drain ? peer_local_iter++ : slot_local_iter++;
                        pace_jit::tma_ring_store_chunk<kStages, 1>(
                            send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                            send_iter++, loc);
                    }
                    if (per_peer_drain) {
                        drain_store_ring_and_fence<kStages, 1>(send_meta, peer_base_iter, peer_local_iter);
                        st_release_sys_global(c1_done_st_ptr(dst_peer), gslot + 1);
                    }
                }
                if (!per_peer_drain) {
                    drain_store_ring_and_fence<kStages, 1>(send_meta, slot_base_iter, slot_local_iter);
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
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                uint32_t done_mask = 0;
                int done_cnt = 0;
                auto bt = clock64();
                while (done_cnt < kNlr - 1) {
                    bool progressed = false;
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int src_peer = (local_rank + kNlr - 1 - ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                        if (done_mask & (1u << src_peer)) continue;
                        if (ld_acquire_sys_global(c2_got_ld_ptr(src_peer)) < gslot + 1) continue;
                        done_mask |= (1u << src_peer);
                        ++done_cnt;
                        progressed = true;
                        tma_global_fence();
                        const uint8_t* src_base = my_send_ld_ptr(gslot, src_peer);
                        for (size_t k = 0; k < nt; ++k) {
                            const size_t ti = t0 + k;
                            const size_t s_off = (ti / num_h_tiles) * box_S;
                            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                            const int step = static_cast<int>(valid_s * tile_row_bytes);
                            const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&recv_meta.empty[stage], phase);
                            recv_peer_ring[stage] = src_peer;
                            void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                            mbarrier_arrive_and_expect_tx(&recv_meta.full[stage], step);
                            tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, true);
                            ++recv_iter;
                        }
                    }
                    if (progressed) {
                        bt = clock64();
                    } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                        printf("[rank %d sm %u] sg_tma3d c2_got stuck slot=%d gslot=%lu done_mask=0x%x\n",
                               rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), done_mask);
                        __trap();
                    }
                }
            }
        }
    } else if (warp_id == 3) {
        if (lane_id == 0) {
            uint32_t recv_iter = 0;
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                for (int p = 0; p < kNlr - 1; ++p) {
                    int src_peer = 0;
                    for (size_t k = 0; k < nt; ++k) {
                        const size_t ti = t0 + k;
                        const size_t s_tile = ti / num_h_tiles;
                        const size_t h_tile = ti - s_tile * num_h_tiles;
                        const size_t s_off = s_tile * box_S;
                        const size_t h_off = h_tile * box_H;
                        const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                        const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                        mbarrier_wait_parity(&recv_meta.full[stage], phase);
                        if (k == 0) {
                            src_peer = recv_peer_ring[stage];
                        }
                        if (k + 1 == nt) {
                            tma_global_fence();
                            st_release_sys_global(c2_ack_st_ptr(src_peer), gslot + 1);
                        }
                        const void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                        if constexpr (kOutUse3D) {
                            const int32_t c1 = (kScatterDim == 0)
                                ? (src_peer * static_cast<int32_t>(H_chunk) + static_cast<int32_t>(h_off))
                                : static_cast<int32_t>(h_off);
                            const int32_t c2 = (kScatterDim == 0)
                                ? static_cast<int32_t>(s_off)
                                : (src_peer * static_cast<int32_t>(S_chunk) + static_cast<int32_t>(s_off));
                            tma_store_3d<true>(smem_slot, &out_tmap, 0, c1, c2, true);
                        } else {
                            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                            const int step = static_cast<int>(valid_s * tile_row_bytes);
                            uint8_t* dst = out_ptr + (static_cast<size_t>(src_peer) * S_chunk + s_off) * tile_row_bytes;
                            tma_store_1d<true>(smem_slot, dst, step, true);
                        }
                        tma_store_wait<1>();
                        if (recv_iter >= 1u) {
                            const uint32_t done_stage = (recv_iter - 1u) % static_cast<uint32_t>(kStages);
                            mbarrier_arrive(&recv_meta.empty[done_stage]);
                        }
                        ++recv_iter;
                    }
                }
            }
            if (recv_iter > 0) {
                tma_store_wait_complete<0>();
                tma_global_fence();
            }
        }
    } else if (warp_id == 4) {
        if (lane_id == 0) {
            uint32_t self_iter = 0;
            for (size_t ti = tile_start; ti < tile_end; ++ti) {
                const size_t s_tile = ti / num_h_tiles;
                const size_t h_tile = ti - s_tile * num_h_tiles;
                const int32_t s_off = static_cast<int32_t>(s_tile * box_S);
                const int32_t h_off = static_cast<int32_t>(h_tile * box_H);
                const int32_t c1 = (kScatterDim == 1)
                    ? (local_rank * static_cast<int32_t>(H_chunk) + h_off)
                    : h_off;
                const int32_t c2 = (kScatterDim == 0)
                    ? (local_rank * static_cast<int32_t>(S_chunk) + s_off)
                    : s_off;
                pace_jit::tma_ring_load_3d<kSelfStages>(
                    self_meta, self_smem, kChunkBytes, &in_tmap,
                    0, c1, c2, tile_bytes_i32, self_iter++);
            }
        }
    } else if (warp_id == 5) {
        if (lane_id == 0) {
            uint32_t self_iter = 0;
            for (size_t ti = tile_start; ti < tile_end; ++ti) {
                const size_t s_tile = ti / num_h_tiles;
                const size_t h_tile = ti - s_tile * num_h_tiles;
                const size_t s_off = s_tile * box_S;
                const size_t h_off = h_tile * box_H;
                if constexpr (kOutUse3D) {
                    const int32_t c1 = (kScatterDim == 0)
                        ? (local_rank * static_cast<int32_t>(H_chunk) + static_cast<int32_t>(h_off))
                        : static_cast<int32_t>(h_off);
                    const int32_t c2 = (kScatterDim == 0)
                        ? static_cast<int32_t>(s_off)
                        : (local_rank * static_cast<int32_t>(S_chunk) + static_cast<int32_t>(s_off));
                    pace_jit::tma_ring_store_3d<kSelfStages, 1>(
                        self_meta, self_smem, kChunkBytes, &out_tmap,
                        0, c1, c2, self_iter, self_iter);
                } else {
                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                    uint8_t* dst = out_ptr + (static_cast<size_t>(local_rank) * S_chunk + s_off) * tile_row_bytes;
                    pace_jit::tma_ring_store_chunk<kSelfStages, 1>(
                        self_meta, self_smem, kChunkBytes, dst, step, self_iter, self_iter);
                }
                ++self_iter;
            }
            if (self_iter > 0) {
                tma_store_wait_complete<0>();
                tma_global_fence();
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        st_na_global(c1_gstart_ptr(), gstart_id + static_cast<uint64_t>(seg_batch));
    }
#else
    (void)in_tmap; (void)out_tmap; (void)out_ptr;
    (void)S_chunk; (void)H_chunk; (void)box_H; (void)box_S;
    (void)tile_row_bytes; (void)tile_bytes;
    (void)gin_win_ptr; (void)p2p_ptrs; (void)gmem_barrier;
    (void)nvl_ring; (void)rdma_ring; (void)rdma_unroll; (void)rank;
    DEVICE_ASSERT(false && "pace_sg_tma_3d_kernel requires sm_90+");
#endif
}
