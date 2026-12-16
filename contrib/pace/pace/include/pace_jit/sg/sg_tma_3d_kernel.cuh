#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda.h>

#include <pace_jit/sg/sg_common.cuh>

#ifndef PACE_SG_TMA3D_NLR
#define PACE_SG_TMA3D_NLR 4
#endif
#ifndef PACE_SG_TMA3D_NUM_NODES
#define PACE_SG_TMA3D_NUM_NODES 1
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
#ifndef PACE_SG_TMA3D_SIGNAL_BATCH
#define PACE_SG_TMA3D_SIGNAL_BATCH 0
#endif
#ifndef PACE_SG_TMA3D_CHUNK_BYTES
#define PACE_SG_TMA3D_CHUNK_BYTES 16384
#endif
#ifndef PACE_SG_TMA3D_PIPE_SIG
#define PACE_SG_TMA3D_PIPE_SIG 0
#endif
#ifndef PACE_SG_TMA3D_GIN_OPT
#define PACE_SG_TMA3D_GIN_OPT 0
#endif
#ifndef PACE_SG_TMA3D_GIN_SPLIT_CTX
#define PACE_SG_TMA3D_GIN_SPLIT_CTX 0
#endif
#ifndef PACE_SG_TMA3D_DEFER_SELF
#define PACE_SG_TMA3D_DEFER_SELF 0
#endif
#ifndef PACE_SG_TMA3D_RDMA_SUBSLOT_BYTES
#define PACE_SG_TMA3D_RDMA_SUBSLOT_BYTES 0
#endif
#ifndef PACE_SG_TMA3D_RDMA_ACK_COALESCE
#define PACE_SG_TMA3D_RDMA_ACK_COALESCE 0
#endif
#ifndef PACE_SG_TMA3D_RDMA_FAST_FLUSH
#define PACE_SG_TMA3D_RDMA_FAST_FLUSH 1
#endif
#ifndef PACE_SG_TMA3D_L2_STAGE_KEEP
#define PACE_SG_TMA3D_L2_STAGE_KEEP 0
#endif
#ifndef PACE_SG_TMA3D_XOR_ORDER
#define PACE_SG_TMA3D_XOR_ORDER 0
#endif
#ifndef PACE_SG_TMA3D_RDMA_PEER_SHARD
#define PACE_SG_TMA3D_RDMA_PEER_SHARD 0
#endif
#ifndef PACE_SG_TMA3D_RDMA_SHARD_SLOT_BYTES
#define PACE_SG_TMA3D_RDMA_SHARD_SLOT_BYTES 524288
#endif
#ifndef PACE_SG_TMA3D_OOO_RECV
#define PACE_SG_TMA3D_OOO_RECV 1
#endif
#ifndef PACE_SG_TMA3D_SELF_WARP
#define PACE_SG_TMA3D_SELF_WARP 0
#endif
#ifndef PACE_SG_TMA3D_RDMA_PIPE_STAGE
#define PACE_SG_TMA3D_RDMA_PIPE_STAGE 1
#endif
#ifndef PACE_SG_TMA3D_THREAD_RECV
#define PACE_SG_TMA3D_THREAD_RECV 0
#endif
#ifndef PACE_SG_TMA3D_IN_MODE
#define PACE_SG_TMA3D_IN_MODE 2
#endif

namespace pace_sg_tma3d {

constexpr int kNlr = PACE_SG_TMA3D_NLR;
constexpr int kNumNodes = PACE_SG_TMA3D_NUM_NODES;
constexpr int kRemNlr = (kNlr > 1) ? (kNlr - 1) : 1;
constexpr int kRemNodes = (kNumNodes > 1) ? (kNumNodes - 1) : 1;
constexpr int kNumRanks = kNlr * kNumNodes;
constexpr int kNlrWords = (kNlr + 63) / 64;
constexpr int kNodeWords = (kNumNodes + 63) / 64;
constexpr int kScatterDim = PACE_SG_TMA3D_SCATTER_DIM;
constexpr bool kOutUse3D = (PACE_SG_TMA3D_OUT_USE_3D != 0);
constexpr int kStages = PACE_SG_TMA3D_STAGES;
constexpr int kStoreDepth = (kStages >= 7) ? 5 : ((kStages >= 6) ? 4 : ((kStages >= 5) ? 3 : ((kStages >= 3) ? 2 : 1)));
constexpr int kSignalBatchOverride = PACE_SG_TMA3D_SIGNAL_BATCH;
constexpr int kChunkBytes = PACE_SG_TMA3D_CHUNK_BYTES;
constexpr bool kPipeSig = (PACE_SG_TMA3D_PIPE_SIG != 0);
constexpr int kGinOpt = PACE_SG_TMA3D_GIN_OPT;
constexpr bool kGinSplitCtx = (PACE_SG_TMA3D_GIN_SPLIT_CTX != 0) && (kNumNodes > 1);
constexpr int kDeferSelf = PACE_SG_TMA3D_DEFER_SELF;
constexpr size_t kRdmaSubSlotBytes = static_cast<size_t>(PACE_SG_TMA3D_RDMA_SUBSLOT_BYTES);
constexpr int kRdmaAckCoalesce = PACE_SG_TMA3D_RDMA_ACK_COALESCE;
constexpr bool kRdmaFastFlush = (PACE_SG_TMA3D_RDMA_FAST_FLUSH != 0);
constexpr bool kStageEvictFirst = (PACE_SG_TMA3D_L2_STAGE_KEEP == 0);
constexpr bool kXorOrder = (PACE_SG_TMA3D_XOR_ORDER != 0);
constexpr bool kUseXorNlr = kXorOrder && (kNlr > 1) && ((kNlr & (kNlr - 1)) == 0);
constexpr bool kUseXorNodes = kXorOrder && (kNumNodes > 1) && ((kNumNodes & (kNumNodes - 1)) == 0);
constexpr bool kRdmaPeerShard = (PACE_SG_TMA3D_RDMA_PEER_SHARD != 0) && (kNumNodes > 1 && kNlr == 1);
constexpr size_t kRdmaShardSlotBytes = static_cast<size_t>(PACE_SG_TMA3D_RDMA_SHARD_SLOT_BYTES);
constexpr bool kOooRecv = (PACE_SG_TMA3D_OOO_RECV != 0);
constexpr bool kThreadRecv = (PACE_SG_TMA3D_THREAD_RECV != 0) && (kNumNodes == 1 && kNlr >= 2);
constexpr int kInMode = PACE_SG_TMA3D_IN_MODE;
constexpr bool kSelfWarp =
    (PACE_SG_TMA3D_SELF_WARP != 0) && !kThreadRecv && !(kNumNodes == 1 && kNlr == 1) && !kRdmaPeerShard;
constexpr bool kRdmaPipeStage = (PACE_SG_TMA3D_RDMA_PIPE_STAGE != 0);
constexpr bool kMultiNodeHier = (kNumNodes > 1 && kNlr >= 2);
// Exact 1-warp-per-role specialization:
//   Regimes A/B/C: 4 warps (128 threads, +1 dedicated concurrent self-copy warp = 160 when kSelfWarp).
//   Hybrid Thread-Recv (Regime B): 2 TMA Send warps (64T) + 256T Direct-Thread Recv WG = 320 threads.
//   Regime D:      6 warps (192 threads, +1 dedicated concurrent self-copy warp = 224 when kSelfWarp).
constexpr int kBaseThreads = kThreadRecv ? 320 : (kMultiNodeHier ? 192 : 128);
constexpr int kNumThreads = kBaseThreads + (kSelfWarp ? 32 : 0);
constexpr int kSelfWarpId = kMultiNodeHier ? 6 : 4;

struct alignas(128) SmemAlign128 {
    uint8_t bytes[128];
};

static_assert(kNlr >= 1, "PACE_SG_TMA3D_NLR must be >= 1");
static_assert(kNumNodes >= 1, "PACE_SG_TMA3D_NUM_NODES must be >= 1");
static_assert(kScatterDim == 0 || kScatterDim == 1, "PACE_SG_TMA3D_SCATTER_DIM must be 0 or 1");
static_assert(kStages >= 2, "PACE_SG_TMA3D_STAGES must be >= 2");
static_assert(kStoreDepth >= 1 && kStoreDepth < kStages, "kStoreDepth must satisfy 1 <= kStoreDepth < kStages");
static_assert(kChunkBytes == 16384 || kChunkBytes == 32768, "PACE_SG_TMA3D_CHUNK_BYTES must be 16384 or 32768");
static_assert((kNumThreads % 32) == 0 && kNumThreads <= 384, "kNumThreads must be a multiple of 32 and <= 384");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

constexpr size_t kMetaStride = align_up(sizeof(pace_jit::TmaRingMeta<kStages>), static_cast<size_t>(64));
constexpr size_t kPeerRingOff = 2 * kMetaStride;
constexpr size_t kSelfMbarOff = align_up(kPeerRingOff + static_cast<size_t>(kStages) * sizeof(int), static_cast<size_t>(16));
constexpr size_t kSelfMbarBytes = kSelfWarp ? (2 * sizeof(uint64_t)) : 0;
constexpr size_t kAckProgOff = align_up(kSelfMbarOff + kSelfMbarBytes, static_cast<size_t>(16));
constexpr size_t kAckProgBytes = (kNumNodes > 1) ? (static_cast<size_t>(kNumNodes) * sizeof(uint32_t)) : 0;
constexpr size_t kRecvAckOff = align_up(kAckProgOff + kAckProgBytes, static_cast<size_t>(16));
constexpr size_t kRecvAckBytes = (kNumNodes > 1) ? (static_cast<size_t>(kNumNodes) * sizeof(uint32_t)) : 0;
constexpr size_t kMetaPadBytes = align_up(kRecvAckOff + kRecvAckBytes, static_cast<size_t>(1024));
static_assert((kMetaPadBytes % 128) == 0, "kMetaPadBytes must be 128-byte aligned for TMA SMEM");
static_assert(kRecvAckOff + kRecvAckBytes <= kMetaPadBytes, "SMEM metadata exceeds kMetaPadBytes");

__device__ __forceinline__ void tma_global_fence() {
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ void fence_release_sys() {
    asm volatile("fence.release.sys;" ::: "memory");
}

__device__ __forceinline__ void st_relaxed_sys_global(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

template <int kMaxWait>
__device__ __forceinline__ void tma_store_wait_complete_n(int n) {
    if (n <= 0) {
        tma_store_wait_complete<0>();
    } else if (n == 1) {
        tma_store_wait_complete<1>();
    } else if (kMaxWait >= 2 && n == 2) {
        if constexpr (kMaxWait >= 2) tma_store_wait_complete<2>();
    } else if (kMaxWait >= 3 && n == 3) {
        if constexpr (kMaxWait >= 3) tma_store_wait_complete<3>();
    } else if (kMaxWait >= 4 && n == 4) {
        if constexpr (kMaxWait >= 4) tma_store_wait_complete<4>();
    } else {
        tma_store_wait_complete<kMaxWait>();
    }
}

__device__ __forceinline__ ncclGin make_gin_ctx(const ncclDevComm& dev_comm, uint32_t ctx_raw, uint32_t num_sms) {
    const uint32_t n_ctx = dev_comm.ginContextCount;
    const int ctx = (n_ctx > 0u) ? static_cast<int>(ctx_raw % n_ctx) : static_cast<int>(ctx_raw);
    const bool exclusive_cta = (n_ctx == 0u || n_ctx >= num_sms);
    if constexpr (kGinOpt == 2) {
        if constexpr (kGinSplitCtx) {
            return ncclGin{dev_comm, ctx, NCCL_GIN_RESOURCE_SHARING_THREAD};
        } else {
            return ncclGin{dev_comm, ctx,
                           exclusive_cta ? NCCL_GIN_RESOURCE_SHARING_THREAD : NCCL_GIN_RESOURCE_SHARING_GPU};
        }
    } else if constexpr (kGinOpt == 1) {
        return ncclGin{dev_comm, ctx,
                       exclusive_cta ? NCCL_GIN_RESOURCE_SHARING_CTA : NCCL_GIN_RESOURCE_SHARING_GPU};
    } else {
        return ncclGin{dev_comm, ctx};
    }
}

__device__ __forceinline__ ncclGin make_gin_tx(const ncclDevComm& dev_comm, uint32_t sm_id, uint32_t num_sms) {
    return make_gin_ctx(dev_comm, sm_id, num_sms);
}

__device__ __forceinline__ ncclGin make_gin_rx(const ncclDevComm& dev_comm, uint32_t sm_id, uint32_t num_sms) {
    if constexpr (kGinSplitCtx) {
        return make_gin_ctx(dev_comm, sm_id + num_sms, num_sms);
    } else {
        return make_gin_ctx(dev_comm, sm_id, num_sms);
    }
}

__device__ __forceinline__ void gin_lock_opt(int* lock_ptr) {
    if constexpr (!kGinSplitCtx && kGinOpt != 1) {
        pace_sg::sg_gin_lock(lock_ptr);
    } else {
        (void)lock_ptr;
    }
}

__device__ __forceinline__ void gin_unlock_opt(int* lock_ptr) {
    if constexpr (!kGinSplitCtx && kGinOpt != 1) {
        pace_sg::sg_gin_unlock(lock_ptr);
    } else {
        (void)lock_ptr;
    }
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

template <int kRingStages, int kReadWaitGroup = 1, bool kSysScope = false>
__device__ __forceinline__ void drain_store_ring_and_fence(
    pace_jit::TmaRingMeta<kRingStages>& meta, uint32_t base_iter, uint32_t num_chunks) {
    if (num_chunks == 0) return;
    tma_store_wait_complete<0>();
    if constexpr (kSysScope) {
        tma_store_gmem_fence<2>();
    } else {
        tma_global_fence();
    }
    const uint32_t tail = num_chunks < static_cast<uint32_t>(kReadWaitGroup)
                              ? num_chunks
                              : static_cast<uint32_t>(kReadWaitGroup);
    for (uint32_t t = 0; t < tail; ++t) {
        const uint32_t done_iter = base_iter + num_chunks - tail + t;
        mbarrier_arrive(&meta.empty[done_iter % static_cast<uint32_t>(kRingStages)]);
    }
}

template <int kRingStages, int kReadWaitGroup>
__device__ __forceinline__ void drain_recv_store_ring(
    pace_jit::TmaRingMeta<kRingStages>& meta, uint32_t total_iters) {
    if (total_iters == 0) return;
    tma_store_wait_complete<0>();
    tma_global_fence();
    const uint32_t tail = total_iters < static_cast<uint32_t>(kReadWaitGroup)
                              ? total_iters
                              : static_cast<uint32_t>(kReadWaitGroup);
    for (uint32_t t = 0; t < tail; ++t) {
        const uint32_t done_stage = (total_iters - tail + t) % static_cast<uint32_t>(kRingStages);
        mbarrier_arrive(&meta.empty[done_stage]);
    }
}

__device__ __forceinline__ int select_signal_batch(int seg_batch, size_t nt) {
    constexpr int kMaxPeers = (kNlr > 1) ? (kNlr - 1) : 1;
    if constexpr (kSignalBatchOverride > 0) {
        return (kSignalBatchOverride < kMaxPeers) ? kSignalBatchOverride : kMaxPeers;
    }
    if constexpr (kNlr <= 4) {
        return (nt <= 8 || seg_batch > 1) ? kMaxPeers : 1;
    } else {
        if constexpr (kPipeSig) {
            constexpr int b = 4;
            return (b < kMaxPeers) ? b : kMaxPeers;
        } else {
            const int b = (nt <= 4) ? 8 : 4;
            return (b < kMaxPeers) ? b : kMaxPeers;
        }
    }
}

__device__ __forceinline__ size_t select_rdma_eff_tiles_per_slot(
    size_t sm_tiles, size_t tiles_per_slot, size_t tile_bytes) {
    if constexpr (kRdmaSubSlotBytes == 0) {
        (void)sm_tiles;
        (void)tile_bytes;
        return tiles_per_slot;
    } else {
        const size_t min_sub_tiles = ceil_div(kRdmaSubSlotBytes, tile_bytes);
        size_t eff = tiles_per_slot;
        if (sm_tiles >= 2 * min_sub_tiles && tiles_per_slot > min_sub_tiles) {
            const size_t target_slots = (sm_tiles >= 4 * min_sub_tiles)
                ? static_cast<size_t>(4)
                : static_cast<size_t>(2);
            const size_t cand = ceil_div(sm_tiles, target_slots);
            if (cand < eff) {
                eff = cand;
            }
        }
        return eff;
    }
}

__device__ __forceinline__ size_t select_rdma_shard_tiles_per_slot(
    size_t sm_tiles, size_t max_tiles, size_t tile_bytes) {
    if constexpr (kRdmaSubSlotBytes == 0) {
        (void)sm_tiles;
        (void)tile_bytes;
        return max_tiles;
    } else {
        const size_t min_sub_tiles = ceil_div(kRdmaSubSlotBytes, tile_bytes);
        size_t eff = max_tiles;
        if (sm_tiles >= 2 * min_sub_tiles && max_tiles > min_sub_tiles) {
            const size_t target_slots = (sm_tiles >= 8 * min_sub_tiles)
                ? static_cast<size_t>(8)
                : ((sm_tiles >= 4 * min_sub_tiles) ? static_cast<size_t>(4) : static_cast<size_t>(2));
            const size_t cand = ceil_div(sm_tiles, target_slots);
            if (cand < eff) {
                eff = (cand > min_sub_tiles) ? cand : min_sub_tiles;
            }
        }
        return eff;
    }
}

__device__ __forceinline__ void emit_self_load_tiles(
    pace_jit::TmaRingMeta<kStages>& recv_meta,
    uint8_t* recv_smem,
    const CUtensorMap& in_tmap,
    int my_rank,
    size_t t0,
    size_t nt,
    size_t num_h_tiles,
    size_t S_chunk,
    size_t H_chunk,
    size_t box_H,
    size_t box_S,
    int tile_bytes_i32,
    uint32_t& recv_iter) {
    for (size_t k = 0; k < nt; ++k) {
        const size_t ti = t0 + k;
        const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
        const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
        const int32_t s_off = static_cast<int32_t>(s_tile * box_S);
        const int32_t h_off = static_cast<int32_t>(h_tile * box_H);
        const int32_t c1 = (kScatterDim == 1)
            ? (my_rank * static_cast<int32_t>(H_chunk) + h_off)
            : h_off;
        const int32_t c2 = (kScatterDim == 0)
            ? (my_rank * static_cast<int32_t>(S_chunk) + s_off)
            : s_off;
        pace_jit::tma_ring_load_3d<kStages>(
            recv_meta, recv_smem, kChunkBytes, &in_tmap,
            0, c1, c2, tile_bytes_i32, recv_iter++);
    }
}

__device__ __forceinline__ void emit_self_store_tiles(
    pace_jit::TmaRingMeta<kStages>& recv_meta,
    const uint8_t* recv_smem,
    const CUtensorMap& out_tmap,
    uint8_t* out_ptr,
    int my_rank,
    size_t t0,
    size_t nt,
    size_t num_h_tiles,
    size_t S_chunk,
    size_t H_chunk,
    size_t box_H,
    size_t box_S,
    size_t tile_row_bytes,
    uint32_t& recv_iter) {
    for (size_t k = 0; k < nt; ++k) {
        const size_t ti = t0 + k;
        const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
        const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
        const size_t s_off = s_tile * box_S;
        const size_t h_off = h_tile * box_H;
        const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
        const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
        mbarrier_wait_parity(&recv_meta.full[stage], phase);
        const void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
        if constexpr (kOutUse3D) {
            const int32_t c1 = (kScatterDim == 0)
                ? (my_rank * static_cast<int32_t>(H_chunk) + static_cast<int32_t>(h_off))
                : static_cast<int32_t>(h_off);
            const int32_t c2 = (kScatterDim == 0)
                ? static_cast<int32_t>(s_off)
                : (my_rank * static_cast<int32_t>(S_chunk) + static_cast<int32_t>(s_off));
            tma_store_3d<true>(smem_slot, &out_tmap, 0, c1, c2, true);
        } else {
            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
            const int step = static_cast<int>(valid_s * tile_row_bytes);
            uint8_t* dst = out_ptr + (static_cast<size_t>(my_rank) * S_chunk + s_off) * tile_row_bytes;
            tma_store_1d<true>(smem_slot, dst, step, true);
        }
        tma_store_wait<kStoreDepth>();
        if (recv_iter >= static_cast<uint32_t>(kStoreDepth)) {
            const uint32_t done_stage = (recv_iter - static_cast<uint32_t>(kStoreDepth)) % static_cast<uint32_t>(kStages);
            mbarrier_arrive(&recv_meta.empty[done_stage]);
        }
        ++recv_iter;
    }
}

__device__ __forceinline__ void emit_self_copy_concurrent(
    uint64_t* self_full,
    uint8_t* self_smem,
    const CUtensorMap& in_tmap,
    const CUtensorMap& out_tmap,
    uint8_t* out_ptr,
    int my_rank,
    size_t tile_start,
    size_t sm_tiles,
    size_t num_h_tiles,
    size_t S_chunk,
    size_t H_chunk,
    size_t box_H,
    size_t box_S,
    size_t tile_row_bytes,
    int tile_bytes_i32) {
    if (sm_tiles == 0) return;

    auto issue_load = [&](size_t idx) {
        const size_t ti = tile_start + idx;
        const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
        const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
        const int32_t s_off = static_cast<int32_t>(s_tile * box_S);
        const int32_t h_off = static_cast<int32_t>(h_tile * box_H);
        const int32_t c1 = (kScatterDim == 1)
            ? (my_rank * static_cast<int32_t>(H_chunk) + h_off)
            : h_off;
        const int32_t c2 = (kScatterDim == 0)
            ? (my_rank * static_cast<int32_t>(S_chunk) + s_off)
            : s_off;
        const uint32_t stage = static_cast<uint32_t>(idx & 1u);
        void* smem_slot = self_smem + static_cast<size_t>(stage) * kChunkBytes;
        mbarrier_arrive_and_expect_tx(&self_full[stage], tile_bytes_i32);
        tma_load_3d(smem_slot, &in_tmap, &self_full[stage], 0, c1, c2, true);
    };

    auto issue_store = [&](size_t idx) {
        const size_t ti = tile_start + idx;
        const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
        const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
        const size_t s_off = s_tile * box_S;
        const size_t h_off = h_tile * box_H;
        const uint32_t stage = static_cast<uint32_t>(idx & 1u);
        const void* smem_slot = self_smem + static_cast<size_t>(stage) * kChunkBytes;
        if constexpr (kOutUse3D) {
            const int32_t c1 = (kScatterDim == 0)
                ? (my_rank * static_cast<int32_t>(H_chunk) + static_cast<int32_t>(h_off))
                : static_cast<int32_t>(h_off);
            const int32_t c2 = (kScatterDim == 0)
                ? static_cast<int32_t>(s_off)
                : (my_rank * static_cast<int32_t>(S_chunk) + static_cast<int32_t>(s_off));
            tma_store_3d<true>(smem_slot, &out_tmap, 0, c1, c2, true);
        } else {
            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
            const int step = static_cast<int>(valid_s * tile_row_bytes);
            uint8_t* dst = out_ptr + (static_cast<size_t>(my_rank) * S_chunk + s_off) * tile_row_bytes;
            tma_store_1d<true>(smem_slot, dst, step, true);
        }
    };

    issue_load(0);
    if (sm_tiles >= 2) {
        issue_load(1);
    }
    for (size_t idx = 0; idx < sm_tiles; ++idx) {
        const uint32_t stage = static_cast<uint32_t>(idx & 1u);
        const uint32_t phase = static_cast<uint32_t>((idx >> 1) & 1u);
        mbarrier_wait_parity(&self_full[stage], phase);
        issue_store(idx);
        if (idx >= 1) {
            tma_store_wait<1>();
            if (idx + 1 < sm_tiles) {
                issue_load(idx + 1);
            }
        }
    }
    tma_store_wait_complete<0>();
    tma_global_fence();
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
    int rank,
    ncclWindow_t gin_win,
    ncclDevComm dev_comm,
    int round_n,
    size_t work_slot_bytes,
    const uint8_t* in_ptr,
    size_t in_stride_s,
    size_t in_stride_h,
    size_t in_D_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_sg_tma3d;
    extern __shared__ SmemAlign128 dyn_smem_aligned[];
    uint8_t* dyn_smem = dyn_smem_aligned[0].bytes;
    __shared__ int s_gin_lock;
    __shared__ uint64_t s_ack_sig;
    __shared__ int s_rdma_started;
    __shared__ int s_recv_cmd;
    (void)out_tmap;
    (void)gin_win;
    (void)dev_comm;
    (void)round_n;
    (void)in_ptr;
    (void)in_stride_s;
    (void)in_stride_h;
    (void)in_D_bytes;
    (void)s_recv_cmd;

    const int node_id = rank / kNlr;
    const int local_rank = rank % kNlr;
    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int R = (nvl_ring > rdma_ring) ? nvl_ring : rdma_ring;
    const size_t slot_bytes = rdma_unroll * GIN_CTA_THREADS * sizeof(float4);
    const size_t eff_slot_bytes = (work_slot_bytes > 0 && work_slot_bytes < slot_bytes)
        ? work_slot_bytes
        : slot_bytes;
    const size_t sig_base_off = pace_sg::sg_sig_base_offset(kNlr);

    auto sig_ptr = [&](int peer) -> uint8_t* {
        if (peer == local_rank) {
            return reinterpret_cast<uint8_t*>(gmem_barrier) + sig_base_off;
        }
        return reinterpret_cast<uint8_t*>(__ldg(reinterpret_cast<const uint64_t*>(gmem_barrier) + peer)) +
               (reinterpret_cast<uint8_t*>(gmem_barrier) - reinterpret_cast<uint8_t*>(gin_win_ptr)) + sig_base_off;
    };

    auto c1_gstart_ptr = [&]() -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + 2 * kNlr * gridDim.x + blockIdx.x;
    };
    const uint64_t gstart_id = __ldg(c1_gstart_ptr());

    const size_t sig_base = static_cast<size_t>(2) * kNlr * num_sms + num_sms;
    const size_t sig_base_c1done = sig_base;
    const size_t sig_base_c1picked = sig_base + static_cast<size_t>(num_sms) * kNumNodes * kNlr;

    auto c1_done_st_ptr = [&](int N, int dst_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(dst_peer)) + sig_base_c1done +
               (static_cast<size_t>(sm_id) * kNumNodes + N) * kNlr + local_rank;
    };
    auto c2_got_ld_ptr = [&](int N, int src_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1done +
               (static_cast<size_t>(sm_id) * kNumNodes + N) * kNlr + src_peer;
    };
    auto c2_ack_st_ptr = [&](int N, int src_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(src_peer)) + sig_base_c1picked +
               (static_cast<size_t>(sm_id) * kNumNodes + N) * kNlr + local_rank;
    };
    auto c1_picked_ld_ptr = [&](int N, int dst_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1picked +
               (static_cast<size_t>(sm_id) * kNumNodes + N) * kNlr + dst_peer;
    };

    auto rdma_ready_sig_w_index = [&]() -> uint32_t {
        return static_cast<uint32_t>(sm_id * kNumNodes + node_id);
    };
    auto rdma_ready_sig_r_index = [&](int src_node) -> uint32_t {
        return static_cast<uint32_t>(sm_id * kNumNodes + src_node);
    };
    auto rdma_picked_sig_w_index = [&]() -> uint32_t {
        return static_cast<uint32_t>(num_sms * kNumNodes + sm_id * kNumNodes + node_id);
    };
    auto rdma_picked_sig_r_index = [&](int dst_node) -> uint32_t {
        return static_cast<uint32_t>(num_sms * kNumNodes + sm_id * kNumNodes + dst_node);
    };

    auto peer_send_st_ptr = [&](int dst_node, size_t slot, int dst_local) -> uint8_t* {
        return reinterpret_cast<uint8_t*>(p2p_ptrs[dst_local]) +
               ((static_cast<size_t>(sm_id) * kNumNodes + dst_node) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes +
               static_cast<size_t>(local_rank) * eff_slot_bytes;
    };
    auto my_send_ld_ptr = [&](size_t slot, int src_local) -> const uint8_t* {
        return reinterpret_cast<const uint8_t*>(gin_win_ptr) +
               ((static_cast<size_t>(sm_id) * kNumNodes + node_id) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes +
               static_cast<size_t>(src_local) * eff_slot_bytes;
    };
    auto my_recv_ptr = [&](int src_node, int src_local, size_t slot) -> const uint8_t* {
        const size_t send_area = static_cast<size_t>(num_sms) * kNumRanks * R * slot_bytes;
        return reinterpret_cast<const uint8_t*>(gin_win_ptr) + send_area +
               ((static_cast<size_t>(sm_id) * kNumNodes + src_node) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes +
               static_cast<size_t>(src_local) * eff_slot_bytes;
    };
    auto rdma_send_offset = [&](int dst_node, size_t slot) -> uint64_t {
        return ((static_cast<size_t>(sm_id) * kNumNodes + dst_node) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes;
    };
    auto rdma_recv_offset = [&](int src_node, size_t slot) -> uint64_t {
        const size_t send_area = static_cast<size_t>(num_sms) * kNumRanks * R * slot_bytes;
        return send_area + ((static_cast<size_t>(sm_id) * kNumNodes + src_node) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes;
    };

    auto& send_meta = *reinterpret_cast<pace_jit::TmaRingMeta<kStages>*>(dyn_smem);
    auto& recv_meta = *reinterpret_cast<pace_jit::TmaRingMeta<kStages>*>(dyn_smem + kMetaStride);
    volatile int* recv_peer_ring = reinterpret_cast<volatile int*>(dyn_smem + kPeerRingOff);
    uint64_t* self_full = reinterpret_cast<uint64_t*>(dyn_smem + kSelfMbarOff);
    uint32_t* ack_prog = reinterpret_cast<uint32_t*>(dyn_smem + kAckProgOff);
    uint32_t* recv_ack_pending = reinterpret_cast<uint32_t*>(dyn_smem + kRecvAckOff);
    (void)recv_peer_ring;
    (void)self_full;
    (void)ack_prog;
    (void)recv_ack_pending;

    uint8_t* send_smem = dyn_smem + kMetaPadBytes;
    uint8_t* recv_smem = send_smem + static_cast<size_t>(kStages) * kChunkBytes;
    uint8_t* self_smem = recv_smem + static_cast<size_t>(kStages) * kChunkBytes;
    (void)self_smem;

    if (threadIdx.x == 0) {
        pace_jit::tma_ring_init(send_meta);
        pace_jit::tma_ring_init(recv_meta);
        if constexpr (kSelfWarp) {
            mbarrier_init(&self_full[0], 1);
            mbarrier_init(&self_full[1], 1);
            fence_barrier_init();
        }
        s_gin_lock = 0;
        s_ack_sig = 0;
        s_rdma_started = 0;
    }
    if constexpr (kNumNodes > 1) {
        for (int i = static_cast<int>(threadIdx.x); i < kNumNodes; i += blockDim.x) {
            if constexpr (kMultiNodeHier) {
                ack_prog[i] = 0;
            }
            if constexpr (kRdmaAckCoalesce > 1) {
                recv_ack_pending[i] = 0;
            }
        }
    }
    __syncthreads();

    const size_t num_h_tiles = H_chunk / box_H;
    const size_t total_s_tiles = ceil_div(S_chunk, box_S);
    const size_t total_tiles = total_s_tiles * num_h_tiles;

    size_t tile_start = 0, tile_end = 0;
    size_t sm_tiles = 0;
    size_t tiles_per_slot = 1;
    size_t shard_slot_stride = slot_bytes;
    (void)shard_slot_stride;
    if constexpr (kRdmaPeerShard) {
        const int sms_per_peer = static_cast<int>(num_sms) / kNumNodes;
        const int sub_sm = static_cast<int>(sm_id) % sms_per_peer;
        get_work_range(total_tiles, sms_per_peer, sub_sm, tile_start, tile_end);
        sm_tiles = tile_end - tile_start;
        const size_t max_possible_stride = static_cast<size_t>(kNumNodes) * slot_bytes;
        shard_slot_stride = (kRdmaShardSlotBytes > slot_bytes)
            ? ((kRdmaShardSlotBytes < max_possible_stride) ? kRdmaShardSlotBytes : max_possible_stride)
            : slot_bytes;
        const size_t shard_max_tiles = (shard_slot_stride >= tile_bytes) ? (shard_slot_stride / tile_bytes) : 1;
        tiles_per_slot = select_rdma_shard_tiles_per_slot(sm_tiles, shard_max_tiles, tile_bytes);
    } else {
        get_work_range(total_tiles, static_cast<int>(num_sms), static_cast<int>(sm_id), tile_start, tile_end);
        sm_tiles = tile_end - tile_start;
        const size_t raw_tiles_per_slot = (eff_slot_bytes >= tile_bytes) ? (eff_slot_bytes / tile_bytes) : 1;
        tiles_per_slot = (kNumNodes > 1 && kNlr == 1)
            ? select_rdma_eff_tiles_per_slot(sm_tiles, raw_tiles_per_slot, tile_bytes)
            : raw_tiles_per_slot;
    }
    const int seg_batch = (sm_tiles > 0) ? static_cast<int>(ceil_div(sm_tiles, tiles_per_slot)) : 0;
    const int tile_bytes_i32 = static_cast<int>(tile_bytes);

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    if constexpr (kNumNodes == 1 && kNlr == 1) {
        // Regime A: Single-rank trivial self-copy (reuses recv_meta/recv_smem on warps 2 & 3)
        if (warp_id == 2 && lane_id == 0) {
            uint32_t recv_iter = 0;
            emit_self_load_tiles(recv_meta, recv_smem, in_tmap, rank, tile_start, sm_tiles,
                                 num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_bytes_i32, recv_iter);
        } else if (warp_id == 3 && lane_id == 0) {
            uint32_t recv_iter = 0;
            emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, rank, tile_start, sm_tiles,
                                  num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
            drain_recv_store_ring<kStages, kStoreDepth>(recv_meta, recv_iter);
        }
    } else if constexpr (kNumNodes == 1 && kNlr >= 2) {
        // Regime B: Single-node & NVL16/32/36/72 Hypernode (4-warp = 128-thread NVLink fast path)
        auto pick_nvl_dst = [&](int p) -> int {
            const int step = 1 + ((p + static_cast<int>(sm_id)) % kRemNlr);
            if constexpr (kUseXorNlr) {
                return local_rank ^ step;
            } else {
                return (local_rank + step) % kNlr;
            }
        };
        auto pick_nvl_src = [&](int p) -> int {
            const int step = 1 + ((p + static_cast<int>(sm_id)) % kRemNlr);
            if constexpr (kUseXorNlr) {
                return local_rank ^ step;
            } else {
                return (local_rank + kNlr - step) % kNlr;
            }
        };
        if (warp_id == 0) {
            if (lane_id == 0) {
                uint32_t send_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int dst_peer = pick_nvl_dst(p);
                        for (size_t k = 0; k < nt; ++k) {
                            const size_t ti = t0 + k;
                            const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                            const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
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
            uint32_t send_iter = 0;
            if constexpr (kPipeSig) {
                bool has_pending = false;
                int pend_start = 0;
                int pend_end = 0;
                size_t pend_gslot = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    const int batch_sz = select_signal_batch(seg_batch, nt);
                    for (int b_start = 0; b_start < kNlr - 1; b_start += batch_sz) {
                        const int b_end = (b_start + batch_sz < kNlr - 1) ? (b_start + batch_sz) : (kNlr - 1);
                        const size_t total_batch_tiles = static_cast<size_t>(b_end - b_start) * nt;
                        const size_t first_phase = (static_cast<size_t>(kStoreDepth) < total_batch_tiles)
                            ? static_cast<size_t>(kStoreDepth)
                            : total_batch_tiles;
                        if (has_pending && gslot >= static_cast<size_t>(R)) {
                            int need_early_flush = 0;
                            if (lane_id == 0) {
                                const uint64_t want = gslot + 1 - static_cast<size_t>(R);
                                for (int p = b_start; p < b_end; ++p) {
                                    const int dst_peer = pick_nvl_dst(p);
                                    if (ld_acquire_sys_global(c1_picked_ld_ptr(0, dst_peer)) < want) {
                                        need_early_flush = 1;
                                        break;
                                    }
                                }
                            }
                            need_early_flush = __shfl_sync(0xffffffffu, need_early_flush, 0);
                            if (need_early_flush) {
                                if (lane_id == 0) {
                                    tma_store_wait_complete<0>();
                                    tma_global_fence();
                                    fence_release_sys();
                                }
                                __syncwarp();
                                for (int p = pend_start + lane_id; p < pend_end; p += 32) {
                                    const int dst_peer = pick_nvl_dst(p);
                                    st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), pend_gslot + 1);
                                }
                                __syncwarp();
                                has_pending = false;
                            }
                        }
                        if (lane_id == 0) {
                            if (gslot >= static_cast<size_t>(R)) {
                                for (int p = b_start; p < b_end; ++p) {
                                    const int dst_peer = pick_nvl_dst(p);
                                    wait_sig_geq(c1_picked_ld_ptr(0, dst_peer), gslot + 1 - static_cast<size_t>(R),
                                                 rank, sm_id, dst_peer, "c1_picked");
                                }
                            }
                            for (size_t idx = 0; idx < first_phase; ++idx) {
                                const int p = b_start + static_cast<int>(idx / nt);
                                const size_t k = idx - static_cast<size_t>(p - b_start) * nt;
                                const int dst_peer = pick_nvl_dst(p);
                                uint8_t* dst_base = peer_send_st_ptr(0, gslot, dst_peer);
                                const size_t ti = t0 + k;
                                const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                    send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                    send_iter, send_iter, kStageEvictFirst);
                                ++send_iter;
                            }
                            if (has_pending) {
                                tma_store_wait_complete_n<kStoreDepth>(static_cast<int>(first_phase));
                                tma_global_fence();
                                fence_release_sys();
                            }
                        }
                        __syncwarp();
                        if (has_pending) {
                            for (int p = pend_start + lane_id; p < pend_end; p += 32) {
                                const int dst_peer = pick_nvl_dst(p);
                                st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), pend_gslot + 1);
                            }
                            __syncwarp();
                            has_pending = false;
                        }
                        if (lane_id == 0) {
                            for (size_t idx = first_phase; idx < total_batch_tiles; ++idx) {
                                const int p = b_start + static_cast<int>(idx / nt);
                                const size_t k = idx - static_cast<size_t>(p - b_start) * nt;
                                const int dst_peer = pick_nvl_dst(p);
                                uint8_t* dst_base = peer_send_st_ptr(0, gslot, dst_peer);
                                const size_t ti = t0 + k;
                                const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                    send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                    send_iter, send_iter, kStageEvictFirst);
                                ++send_iter;
                            }
                            if constexpr (!kSelfWarp && !kThreadRecv && kDeferSelf == 1) {
                                if (slot_idx == 0 && b_start == 0) {
                                    __threadfence_block();
                                    *reinterpret_cast<volatile int*>(&s_rdma_started) = 1;
                                }
                            }
                        }
                        has_pending = true;
                        pend_start = b_start;
                        pend_end = b_end;
                        pend_gslot = gslot;
                    }
                }
                if (has_pending) {
                    if (lane_id == 0) {
                        tma_store_wait_complete<0>();
                        tma_global_fence();
                        fence_release_sys();
                    }
                    __syncwarp();
                    for (int p = pend_start + lane_id; p < pend_end; p += 32) {
                        const int dst_peer = pick_nvl_dst(p);
                        st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), pend_gslot + 1);
                    }
                    __syncwarp();
                }
                if (lane_id == 0) {
                    drain_recv_store_ring<kStages, kStoreDepth>(send_meta, send_iter);
                }
            } else {
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    const int batch_sz = select_signal_batch(seg_batch, nt);
                    for (int b_start = 0; b_start < kNlr - 1; b_start += batch_sz) {
                        const int b_end = (b_start + batch_sz < kNlr - 1) ? (b_start + batch_sz) : (kNlr - 1);
                        if (lane_id == 0) {
                            if (gslot >= static_cast<size_t>(R)) {
                                for (int p = b_start; p < b_end; ++p) {
                                    const int dst_peer = pick_nvl_dst(p);
                                    wait_sig_geq(c1_picked_ld_ptr(0, dst_peer), gslot + 1 - static_cast<size_t>(R),
                                                 rank, sm_id, dst_peer, "c1_picked");
                                }
                            }
                            const uint32_t batch_base_iter = send_iter;
                            uint32_t batch_local_iter = 0;
                            for (int p = b_start; p < b_end; ++p) {
                                const int dst_peer = pick_nvl_dst(p);
                                uint8_t* dst_base = peer_send_st_ptr(0, gslot, dst_peer);
                                for (size_t k = 0; k < nt; ++k) {
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                        send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                        send_iter++, batch_local_iter++, kStageEvictFirst);
                                }
                            }
                            drain_store_ring_and_fence<kStages, kStoreDepth>(send_meta, batch_base_iter, batch_local_iter);
                            fence_release_sys();
                        }
                        __syncwarp();
                        for (int p = b_start + lane_id; p < b_end; p += 32) {
                            const int dst_peer = pick_nvl_dst(p);
                            st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), gslot + 1);
                        }
                        __syncwarp();
                        if constexpr (!kSelfWarp && !kThreadRecv && kDeferSelf == 1) {
                            if (slot_idx == 0 && b_start == 0 && lane_id == 0) {
                                __threadfence_block();
                                *reinterpret_cast<volatile int*>(&s_rdma_started) = 1;
                            }
                        }
                    }
                }
            }
        } else if constexpr (kThreadRecv) {
            if (warp_id >= 2) {
                const int recv_tid = static_cast<int>(threadIdx.x) - 64;
                const size_t total_sh = S_chunk * H_chunk;
                const size_t d_vecs = in_D_bytes >> 5;
                const int d_vecs_shift = pace_sg::sg_pow2_shift(d_vecs);
                const size_t row_vecs = H_chunk * d_vecs;
                const int row_vecs_shift = pace_sg::sg_pow2_shift(row_vecs);
                const int h_shift = pace_sg::sg_pow2_shift(H_chunk);

                const size_t sm_s0 = tile_start * box_S;
                const size_t sm_s_end_raw = tile_end * box_S;
                const size_t sm_s_end = (sm_s_end_raw < S_chunk) ? sm_s_end_raw : S_chunk;
                const size_t sm_self_u0 = sm_s0 * H_chunk;
                const size_t sm_self_total_u = (sm_s_end > sm_s0) ? ((sm_s_end - sm_s0) * H_chunk) : 0;
                const size_t self_chunk_u = tiles_per_slot * box_S * H_chunk;
                size_t self_u_done = 0;

                int p_cur = (local_rank + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNlr))) % kNlr;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    const size_t s0 = t0 * box_S;
                    const size_t slot_s_rem = S_chunk - s0;
                    const size_t slot_valid_s = (nt * box_S < slot_s_rem) ? (nt * box_S) : slot_s_rem;
                    const size_t u0 = s0 * H_chunk;
                    const size_t nu = slot_valid_s * H_chunk;

                    if constexpr (!kOooRecv) {
                        (void)p_cur;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int src_peer = pick_nvl_src(p);
                            if (recv_tid == 0) {
                                wait_sig_geq(c2_got_ld_ptr(0, src_peer), gslot + 1,
                                             rank, sm_id, src_peer, "tr_c2_got");
                            }
                            WG_BAR_SYNC(1, 256);
                            const uint8_t* src_base = my_send_ld_ptr(gslot, src_peer);
                            pace_sg::sg_v8_unpack_out<kScatterDim, kNumRanks, 4, 256>(
                                recv_tid, out_ptr, src_base, src_peer, u0, nu, total_sh,
                                H_chunk, in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
                            WG_BAR_SYNC(1, 256);
                            if (recv_tid == 0) {
                                st_release_sys_global(c2_ack_st_ptr(0, src_peer), gslot + 1);
                            }
                        }
                    } else if constexpr (kNlr <= 32) {
                        constexpr uint32_t kAllNlrMask =
                            (kNlr >= 32) ? 0xffffffffu : ((1u << (kNlr & 31)) - 1u);
                        uint32_t pending_mask = kAllNlrMask & ~(1u << local_rank);
                        int peers_rem = kNlr - 1;
                        while (peers_rem > 0) {
                            if (recv_tid == 0) {
                                int chosen = -1;
                                auto bt = clock64();
                                while (chosen == -1) {
                                    const uint32_t mask_ge = (~0u << p_cur);
                                    uint32_t hi = pending_mask & mask_ge;
                                    uint32_t lo = pending_mask & ~mask_ge;
                                    while (hi != 0u || lo != 0u) {
                                        int cand;
                                        if (hi != 0u) {
                                            cand = __ffs(static_cast<int>(hi)) - 1;
                                            hi &= ~(1u << cand);
                                        } else {
                                            cand = __ffs(static_cast<int>(lo)) - 1;
                                            lo &= ~(1u << cand);
                                        }
                                        if (ld_acquire_sys_global(c2_got_ld_ptr(0, cand)) >= gslot + 1) {
                                            pending_mask &= ~(1u << cand);
                                            p_cur = (cand + 1 < kNlr) ? (cand + 1) : 0;
                                            chosen = cand;
                                            break;
                                        }
                                    }
                                    if (chosen == -1) {
                                        if (self_u_done < sm_self_total_u) {
                                            chosen = -2;
                                            break;
                                        }
                                        if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                            printf("[rank %d sm %u] sg_tma3d tr c2_got stuck slot=%d gslot=%lu pend=0x%x\n",
                                                   rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), pending_mask);
                                            __trap();
                                        }
                                    }
                                }
                                s_recv_cmd = chosen;
                            }
                            WG_BAR_SYNC(1, 256);
                            const int cmd = s_recv_cmd;
                            if (cmd == -2) {
                                const size_t rem_u = sm_self_total_u - self_u_done;
                                const size_t chunk_nu = (self_chunk_u < rem_u) ? self_chunk_u : rem_u;
                                pace_sg::sg_v8_self_copy<kInMode, kScatterDim, kNumRanks, 4, 256>(
                                    recv_tid, out_ptr, in_ptr, local_rank,
                                    sm_self_u0 + self_u_done, chunk_nu, total_sh,
                                    S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                                    d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                                self_u_done += chunk_nu;
                                WG_BAR_SYNC(1, 256);
                            } else {
                                const uint8_t* src_base = my_send_ld_ptr(gslot, cmd);
                                pace_sg::sg_v8_unpack_out<kScatterDim, kNumRanks, 4, 256>(
                                    recv_tid, out_ptr, src_base, cmd, u0, nu, total_sh,
                                    H_chunk, in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
                                WG_BAR_SYNC(1, 256);
                                if (recv_tid == 0) {
                                    st_release_sys_global(c2_ack_st_ptr(0, cmd), gslot + 1);
                                }
                                --peers_rem;
                            }
                        }
                    } else {
                        (void)p_cur;
                        pace_sg::SgBitset<kNlrWords> done_bits;
                        done_bits.clear();
                        int peers_rem = kNlr - 1;
                        while (peers_rem > 0) {
                            if (recv_tid == 0) {
                                int chosen = -1;
                                auto bt = clock64();
                                while (chosen == -1) {
                                    for (int p = 0; p < kNlr - 1; ++p) {
                                        const int cand = pick_nvl_src(p);
                                        if (done_bits.test(cand)) continue;
                                        if (ld_acquire_sys_global(c2_got_ld_ptr(0, cand)) >= gslot + 1) {
                                            done_bits.set(cand);
                                            chosen = cand;
                                            break;
                                        }
                                    }
                                    if (chosen == -1) {
                                        if (self_u_done < sm_self_total_u) {
                                            chosen = -2;
                                            break;
                                        }
                                        if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                            printf("[rank %d sm %u] sg_tma3d tr c2_got stuck slot=%d gslot=%lu rem=%d\n",
                                                   rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), peers_rem);
                                            __trap();
                                        }
                                    }
                                }
                                s_recv_cmd = chosen;
                            }
                            WG_BAR_SYNC(1, 256);
                            const int cmd = s_recv_cmd;
                            if (cmd == -2) {
                                const size_t rem_u = sm_self_total_u - self_u_done;
                                const size_t chunk_nu = (self_chunk_u < rem_u) ? self_chunk_u : rem_u;
                                pace_sg::sg_v8_self_copy<kInMode, kScatterDim, kNumRanks, 4, 256>(
                                    recv_tid, out_ptr, in_ptr, local_rank,
                                    sm_self_u0 + self_u_done, chunk_nu, total_sh,
                                    S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                                    d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                                self_u_done += chunk_nu;
                                WG_BAR_SYNC(1, 256);
                            } else {
                                const uint8_t* src_base = my_send_ld_ptr(gslot, cmd);
                                pace_sg::sg_v8_unpack_out<kScatterDim, kNumRanks, 4, 256>(
                                    recv_tid, out_ptr, src_base, cmd, u0, nu, total_sh,
                                    H_chunk, in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
                                WG_BAR_SYNC(1, 256);
                                if (recv_tid == 0) {
                                    st_release_sys_global(c2_ack_st_ptr(0, cmd), gslot + 1);
                                }
                                --peers_rem;
                            }
                        }
                    }
                }
                if (self_u_done < sm_self_total_u) {
                    pace_sg::sg_v8_self_copy<kInMode, kScatterDim, kNumRanks, 4, 256>(
                        recv_tid, out_ptr, in_ptr, local_rank,
                        sm_self_u0 + self_u_done, sm_self_total_u - self_u_done, total_sh,
                        S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                        d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                }
            }
        } else if (warp_id == 2) {
            if (lane_id == 0) {
                uint32_t recv_iter = 0;
                int p_cur = (local_rank + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNlr))) % kNlr;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    if constexpr (!kSelfWarp && kDeferSelf == 1) {
                        if (slot_idx == 0) {
                            while (*reinterpret_cast<volatile int*>(&s_rdma_started) == 0) {}
                        }
                    }
                    if constexpr (!kSelfWarp && kDeferSelf != 2) {
                        emit_self_load_tiles(recv_meta, recv_smem, in_tmap, local_rank, t0, nt,
                                             num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_bytes_i32, recv_iter);
                    }
                    auto drain_nvl_peer = [&](int src_peer) {
                        const uint8_t* src_base = my_send_ld_ptr(gslot, src_peer);
                        for (size_t k = 0; k < nt; ++k) {
                            const size_t ti = t0 + k;
                            const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                            const int step = static_cast<int>(valid_s * tile_row_bytes);
                            const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&recv_meta.empty[stage], phase);
                            recv_peer_ring[stage] = src_peer;
                            void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                            mbarrier_arrive_and_expect_tx(&recv_meta.full[stage], step);
                            tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, kStageEvictFirst);
                            ++recv_iter;
                        }
                    };
                    if constexpr (!kOooRecv) {
                        (void)p_cur;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int src_peer = pick_nvl_src(p);
                            wait_sig_geq(c2_got_ld_ptr(0, src_peer), gslot + 1,
                                         rank, sm_id, src_peer, "c2_got");
                            drain_nvl_peer(src_peer);
                        }
                    } else if constexpr (kNlr <= 32) {
                        constexpr uint32_t kAllNlrMask =
                            (kNlr >= 32) ? 0xffffffffu : ((1u << (kNlr & 31)) - 1u);
                        uint32_t pending_mask = kAllNlrMask & ~(1u << local_rank);
                        auto bt = clock64();
                        while (pending_mask != 0u) {
                            bool progressed = false;
                            const uint32_t mask_ge = (~0u << p_cur);
                            uint32_t hi = pending_mask & mask_ge;
                            uint32_t lo = pending_mask & ~mask_ge;
                            while (hi != 0u || lo != 0u) {
                                int src_peer;
                                if (hi != 0u) {
                                    src_peer = __ffs(static_cast<int>(hi)) - 1;
                                    hi &= ~(1u << src_peer);
                                } else {
                                    src_peer = __ffs(static_cast<int>(lo)) - 1;
                                    lo &= ~(1u << src_peer);
                                }
                                if (ld_acquire_sys_global(c2_got_ld_ptr(0, src_peer)) < gslot + 1) continue;
                                pending_mask &= ~(1u << src_peer);
                                p_cur = (src_peer + 1 < kNlr) ? (src_peer + 1) : 0;
                                progressed = true;
                                drain_nvl_peer(src_peer);
                            }
                            if (progressed) {
                                bt = clock64();
                            } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                printf("[rank %d sm %u] sg_tma3d c2_got stuck slot=%d gslot=%lu pend=0x%x\n",
                                       rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), pending_mask);
                                __trap();
                            }
                        }
                    } else {
                        (void)p_cur;
                        pace_sg::SgBitset<kNlrWords> done_bits;
                        done_bits.clear();
                        int done_cnt = 0;
                        auto bt = clock64();
                        while (done_cnt < kNlr - 1) {
                            bool progressed = false;
                            for (int p = 0; p < kNlr - 1; ++p) {
                                const int src_peer = pick_nvl_src(p);
                                if (done_bits.test(src_peer)) continue;
                                if (ld_acquire_sys_global(c2_got_ld_ptr(0, src_peer)) < gslot + 1) continue;
                                done_bits.set(src_peer);
                                ++done_cnt;
                                progressed = true;
                                drain_nvl_peer(src_peer);
                            }
                            if (progressed) {
                                bt = clock64();
                            } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                printf("[rank %d sm %u] sg_tma3d c2_got stuck slot=%d gslot=%lu done=%d/%d low64=0x%lx\n",
                                       rank, sm_id, slot_idx, static_cast<unsigned long>(gslot),
                                       done_cnt, kNlr - 1, static_cast<unsigned long>(done_bits.low64()));
                                __trap();
                            }
                        }
                    }
                    if constexpr (!kSelfWarp && kDeferSelf == 2) {
                        emit_self_load_tiles(recv_meta, recv_smem, in_tmap, local_rank, t0, nt,
                                             num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_bytes_i32, recv_iter);
                    }
                }
            }
        } else if (warp_id == 3) {
            uint32_t recv_iter = 0;
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                if (lane_id == 0) {
                    if constexpr (!kSelfWarp && kDeferSelf != 2) {
                        emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, local_rank, t0, nt,
                                              num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                    }
                    for (int p = 0; p < kNlr - 1; ++p) {
                        int src_peer = 0;
                        for (size_t k = 0; k < nt; ++k) {
                            const size_t ti = t0 + k;
                            const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                            const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                            const size_t s_off = s_tile * box_S;
                            const size_t h_off = h_tile * box_H;
                            const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&recv_meta.full[stage], phase);
                            if (k == 0) {
                                src_peer = recv_peer_ring[stage];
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
                            tma_store_wait<kStoreDepth>();
                            if (recv_iter >= static_cast<uint32_t>(kStoreDepth)) {
                                const uint32_t done_stage = (recv_iter - static_cast<uint32_t>(kStoreDepth)) % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&recv_meta.empty[done_stage]);
                            }
                            ++recv_iter;
                        }
                    }
                    // All kNlr-1 peers' recv TMA loads for this slot finished mbarrier_wait_parity;
                    // release once at .sys scope and emit c2_ack in parallel across warp 3.
                    fence_release_sys();
                }
                __syncwarp();
                for (int p = lane_id; p < kNlr - 1; p += 32) {
                    const int ack_peer = (local_rank + 1 + p) % kNlr;
                    st_relaxed_sys_global(c2_ack_st_ptr(0, ack_peer), gslot + 1);
                }
                __syncwarp();
                if constexpr (!kSelfWarp && kDeferSelf == 2) {
                    if (lane_id == 0) {
                        emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, local_rank, t0, nt,
                                              num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                    }
                }
            }
            if (lane_id == 0) {
                drain_recv_store_ring<kStages, kStoreDepth>(recv_meta, recv_iter);
            }
        } else if (warp_id == kSelfWarpId) {
            if constexpr (kSelfWarp) {
                if (lane_id == 0) {
                    emit_self_copy_concurrent(
                        self_full, self_smem, in_tmap, out_tmap, out_ptr, local_rank,
                        tile_start, sm_tiles, num_h_tiles, S_chunk, H_chunk,
                        box_H, box_S, tile_row_bytes, tile_bytes_i32);
                }
            }
        }
    } else if constexpr (kNumNodes > 1 && kNlr == 1) {
        // Regime C: Pure-RDMA Multi-Node 3D TMA (p2p_domain_size=1, 4 warps = 128 threads)
        ncclGin gin_tx = make_gin_tx(dev_comm, sm_id, num_sms);
        ncclGin gin_rx = make_gin_rx(dev_comm, sm_id, num_sms);
        ncclTeam world = ncclTeamWorld(dev_comm);

        if constexpr (kRdmaPeerShard) {
            // Peer-Sharded SM Mapping: partition num_sms evenly across kNumNodes peers
            // (sms_per_peer = num_sms / kNumNodes). Each SM handles 1 dedicated peer with
            // up to kNumNodes x larger RDMA PUTs, fewer WQEs/signals/ACKs, and zero
            // cross-peer serialization. Self-copy runs on the peer_node == node_id SMs.
            const int sms_per_peer = static_cast<int>(num_sms) / kNumNodes;
            const int peer_group = static_cast<int>(sm_id) / sms_per_peer;
            const int sub_sm = static_cast<int>(sm_id) % sms_per_peer;
            constexpr bool kPow2Nodes = (kNumNodes & (kNumNodes - 1)) == 0;
            const int peer_node = kPow2Nodes ? (node_id ^ peer_group) : peer_group;
            const uint32_t remote_sm_id = kPow2Nodes
                ? sm_id
                : static_cast<uint32_t>(node_id * sms_per_peer + sub_sm);

            if (peer_node == node_id) {
                if (warp_id == 2 && lane_id == 0) {
                    uint32_t recv_iter = 0;
                    emit_self_load_tiles(recv_meta, recv_smem, in_tmap, rank, tile_start, sm_tiles,
                                         num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_bytes_i32, recv_iter);
                } else if (warp_id == 3 && lane_id == 0) {
                    uint32_t recv_iter = 0;
                    emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, rank, tile_start, sm_tiles,
                                          num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                    drain_recv_store_ring<kStages, kStoreDepth>(recv_meta, recv_iter);
                }
            } else {
                const size_t send_area = static_cast<size_t>(num_sms) * kNumNodes * static_cast<size_t>(R) * slot_bytes;
                const size_t my_sm_base = static_cast<size_t>(sm_id) * kNumNodes * static_cast<size_t>(R) * slot_bytes;
                const size_t rem_sm_base = static_cast<size_t>(remote_sm_id) * kNumNodes * static_cast<size_t>(R) * slot_bytes;
                auto shard_send_off = [&](size_t gslot_v) -> uint64_t {
                    return my_sm_base + (gslot_v % static_cast<size_t>(R)) * shard_slot_stride;
                };
                auto shard_remote_recv_off = [&](size_t gslot_v) -> uint64_t {
                    return send_area + rem_sm_base + (gslot_v % static_cast<size_t>(R)) * shard_slot_stride;
                };
                auto shard_my_recv_ptr = [&](size_t gslot_v) -> const uint8_t* {
                    return reinterpret_cast<const uint8_t*>(gin_win_ptr) + send_area + my_sm_base +
                           (gslot_v % static_cast<size_t>(R)) * shard_slot_stride;
                };
                const uint32_t sig_ready_w = remote_sm_id * kNumNodes + static_cast<uint32_t>(node_id);
                const uint32_t sig_ready_r = sm_id * kNumNodes + static_cast<uint32_t>(peer_node);
                const uint32_t sig_picked_w = num_sms * kNumNodes + remote_sm_id * kNumNodes + static_cast<uint32_t>(node_id);
                const uint32_t sig_picked_r = num_sms * kNumNodes + sm_id * kNumNodes + static_cast<uint32_t>(peer_node);

                if (warp_id == 0) {
                    if (lane_id == 0) {
                        uint32_t send_iter = 0;
                        for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                            const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                            const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                                const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                                const int32_t s_off = static_cast<int32_t>(s_tile * box_S);
                                const int32_t h_off = static_cast<int32_t>(h_tile * box_H);
                                const int32_t c1 = (kScatterDim == 1)
                                    ? (peer_node * static_cast<int32_t>(H_chunk) + h_off)
                                    : h_off;
                                const int32_t c2 = (kScatterDim == 0)
                                    ? (peer_node * static_cast<int32_t>(S_chunk) + s_off)
                                    : s_off;
                                pace_jit::tma_ring_load_3d<kStages>(
                                    send_meta, send_smem, kChunkBytes, &in_tmap,
                                    0, c1, c2, tile_bytes_i32, send_iter++);
                            }
                        }
                    }
                } else if (warp_id == 1) {
                    if (lane_id == 0) {
                        uint32_t send_iter = 0;
                        auto issue_shard_put = [&](size_t gslot_v, size_t nbytes) {
                            gin_lock_opt(&s_gin_lock);
                            if constexpr (kGinOpt != 0) {
                                gin_tx.put(world, peer_node, gin_win, shard_remote_recv_off(gslot_v),
                                           gin_win, shard_send_off(gslot_v),
                                           nbytes, ncclGin_SignalInc{sig_ready_w},
                                           ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                           cuda::thread_scope_system, cuda::thread_scope_device,
                                           ncclGinOptFlagsDefault);
                            } else {
                                gin_tx.put(world, peer_node, gin_win, shard_remote_recv_off(gslot_v),
                                           gin_win, shard_send_off(gslot_v),
                                           nbytes, ncclGin_SignalInc{sig_ready_w});
                            }
                            gin_unlock_opt(&s_gin_lock);
                        };

                        if constexpr (kPipeSig) {
                            bool has_pending = false;
                            size_t pend_gslot = 0;
                            size_t pend_bytes = 0;
                            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                                const size_t last_ti = t0 + nt - 1;
                                const size_t last_s_off = ((num_h_tiles == 1) ? last_ti : (last_ti / num_h_tiles)) * box_S;
                                const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                                const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;

                                if (gslot >= static_cast<size_t>(R)) {
                                    const uint64_t wait_val = gslot + 1 - static_cast<size_t>(R);
                                    if (has_pending && gin_rx.readSignal(sig_picked_r) < wait_val) {
                                        tma_store_wait_complete<0>();
                                        tma_global_fence();
                                        fence_release_sys();
                                        issue_shard_put(pend_gslot, pend_bytes);
                                        has_pending = false;
                                    }
                                    LOOP_READ_GIN_SIGNAL_64GE(wait_val, gin_rx.readSignal(sig_picked_r),
                                                              peer_node, static_cast<int>(sm_id));
                                }
                                uint8_t* dst_base = reinterpret_cast<uint8_t*>(gin_win_ptr) + shard_send_off(gslot);
                                const size_t flush_at = kRdmaPipeStage
                                    ? static_cast<size_t>(1)
                                    : ((static_cast<size_t>(kStoreDepth) < nt)
                                           ? static_cast<size_t>(kStoreDepth)
                                           : nt);
                                for (size_t k = 0; k < nt; ++k) {
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                        send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                        send_iter, send_iter, kStageEvictFirst);
                                    ++send_iter;
                                    if (has_pending && (k + 1 == flush_at)) {
                                        if constexpr (kRdmaPipeStage) {
                                            tma_store_wait_complete<1>();
                                        } else {
                                            tma_store_wait_complete_n<kStoreDepth>(static_cast<int>(flush_at));
                                        }
                                        tma_global_fence();
                                        fence_release_sys();
                                        issue_shard_put(pend_gslot, pend_bytes);
                                        has_pending = false;
                                    }
                                }
                                has_pending = true;
                                pend_gslot = gslot;
                                pend_bytes = valid_slot_bytes;
                            }
                            if (has_pending) {
                                tma_store_wait_complete<0>();
                                tma_global_fence();
                                fence_release_sys();
                                issue_shard_put(pend_gslot, pend_bytes);
                            }
                            drain_recv_store_ring<kStages, kStoreDepth>(send_meta, send_iter);
                        } else {
                            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                                const size_t last_ti = t0 + nt - 1;
                                const size_t last_s_off = ((num_h_tiles == 1) ? last_ti : (last_ti / num_h_tiles)) * box_S;
                                const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                                const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;

                                if (gslot >= static_cast<size_t>(R)) {
                                    const uint64_t wait_val = gslot + 1 - static_cast<size_t>(R);
                                    LOOP_READ_GIN_SIGNAL_64GE(wait_val, gin_rx.readSignal(sig_picked_r),
                                                              peer_node, static_cast<int>(sm_id));
                                }
                                uint8_t* dst_base = reinterpret_cast<uint8_t*>(gin_win_ptr) + shard_send_off(gslot);
                                const uint32_t slot_base_iter = send_iter;
                                uint32_t slot_local_iter = 0;
                                for (size_t k = 0; k < nt; ++k) {
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                        send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                        send_iter++, slot_local_iter++, kStageEvictFirst);
                                }
                                drain_store_ring_and_fence<kStages, kStoreDepth, true>(send_meta, slot_base_iter, slot_local_iter);
                                issue_shard_put(gslot, valid_slot_bytes);
                            }
                        }
                        if constexpr (!kRdmaFastFlush) {
                            if (seg_batch > 0) {
                                gin_lock_opt(&s_gin_lock);
                                gin_tx.flush(ncclCoopThread{});
                                gin_unlock_opt(&s_gin_lock);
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
                            LOOP_READ_GIN_SIGNAL_64GE(gslot + 1, gin_tx.readSignal(sig_ready_r),
                                                      peer_node, static_cast<int>(sm_id));
                            const uint8_t* src_base = shard_my_recv_ptr(gslot);
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&recv_meta.empty[stage], phase);
                                void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                                mbarrier_arrive_and_expect_tx(&recv_meta.full[stage], step);
                                tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, kStageEvictFirst);
                                ++recv_iter;
                            }
                        }
                    }
                } else if (warp_id == 3) {
                    if (lane_id == 0) {
                        uint32_t recv_iter = 0;
                        const uint32_t eff_coalesce = (kRdmaAckCoalesce > 1)
                            ? static_cast<uint32_t>((kRdmaAckCoalesce < (R / 2)) ? kRdmaAckCoalesce : ((R / 2) > 1 ? (R / 2) : 1))
                            : 1u;
                        uint32_t ack_pending = 0u;
                        (void)eff_coalesce;
                        (void)ack_pending;
                        for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                            const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                            const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                                const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                                const size_t s_off = s_tile * box_S;
                                const size_t h_off = h_tile * box_H;
                                const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&recv_meta.full[stage], phase);
                                if (k + 1 == nt) {
                                    if constexpr (kRdmaAckCoalesce > 1) {
                                        const uint32_t cnt = ack_pending + 1u;
                                        if (cnt >= eff_coalesce || (slot_idx + 1 == seg_batch)) {
                                            gin_lock_opt(&s_gin_lock);
                                            gin_rx.signal(world, peer_node,
                                                          ncclGin_SignalAdd{sig_picked_w, static_cast<uint64_t>(cnt)});
                                            gin_unlock_opt(&s_gin_lock);
                                            ack_pending = 0u;
                                        } else {
                                            ack_pending = cnt;
                                        }
                                    } else {
                                        gin_lock_opt(&s_gin_lock);
                                        gin_rx.signal(world, peer_node, ncclGin_SignalInc{sig_picked_w});
                                        gin_unlock_opt(&s_gin_lock);
                                    }
                                }
                                const void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                                if constexpr (kOutUse3D) {
                                    const int32_t c1 = (kScatterDim == 0)
                                        ? (peer_node * static_cast<int32_t>(H_chunk) + static_cast<int32_t>(h_off))
                                        : static_cast<int32_t>(h_off);
                                    const int32_t c2 = (kScatterDim == 0)
                                        ? static_cast<int32_t>(s_off)
                                        : (peer_node * static_cast<int32_t>(S_chunk) + static_cast<int32_t>(s_off));
                                    tma_store_3d<true>(smem_slot, &out_tmap, 0, c1, c2, true);
                                } else {
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    uint8_t* dst = out_ptr + (static_cast<size_t>(peer_node) * S_chunk + s_off) * tile_row_bytes;
                                    tma_store_1d<true>(smem_slot, dst, step, true);
                                }
                                tma_store_wait<kStoreDepth>();
                                if (recv_iter >= static_cast<uint32_t>(kStoreDepth)) {
                                    const uint32_t done_stage = (recv_iter - static_cast<uint32_t>(kStoreDepth)) % static_cast<uint32_t>(kStages);
                                    mbarrier_arrive(&recv_meta.empty[done_stage]);
                                }
                                ++recv_iter;
                            }
                        }
                        drain_recv_store_ring<kStages, kStoreDepth>(recv_meta, recv_iter);
                    }
                }
            }
        } else {
            auto pick_rdma_dst = [&](int n) -> int {
                const int step = 1 + ((n + static_cast<int>(sm_id)) % kRemNodes);
                if constexpr (kUseXorNodes) {
                    return node_id ^ step;
                } else {
                    return (node_id + step) % kNumNodes;
                }
            };
            auto pick_rdma_src = [&](int n) -> int {
                const int step = 1 + ((n + static_cast<int>(sm_id)) % kRemNodes);
                if constexpr (kUseXorNodes) {
                    return node_id ^ step;
                } else {
                    return (node_id + kNumNodes - step) % kNumNodes;
                }
            };

            if (warp_id == 0) {
                if (lane_id == 0) {
                    uint32_t send_iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        for (int n = 0; n < kNumNodes - 1; ++n) {
                            const int dst_node = pick_rdma_dst(n);
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                                const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                                const int32_t s_off = static_cast<int32_t>(s_tile * box_S);
                                const int32_t h_off = static_cast<int32_t>(h_tile * box_H);
                                const int32_t c1 = (kScatterDim == 1)
                                    ? (dst_node * static_cast<int32_t>(H_chunk) + h_off)
                                    : h_off;
                                const int32_t c2 = (kScatterDim == 0)
                                    ? (dst_node * static_cast<int32_t>(S_chunk) + s_off)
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
                    int slot0_puts_issued = 0;
                    (void)slot0_puts_issued;
                    auto issue_rdma_put = [&](int target_node, size_t gslot_v, size_t nbytes) {
                        gin_lock_opt(&s_gin_lock);
                        if constexpr (kGinOpt != 0) {
                            gin_tx.put(world, target_node, gin_win, rdma_recv_offset(node_id, gslot_v),
                                       gin_win, rdma_send_offset(target_node, gslot_v),
                                       nbytes, ncclGin_SignalInc{rdma_ready_sig_w_index()},
                                       ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                       cuda::thread_scope_system, cuda::thread_scope_device,
                                       ncclGinOptFlagsDefault);
                        } else {
                            gin_tx.put(world, target_node, gin_win, rdma_recv_offset(node_id, gslot_v),
                                       gin_win, rdma_send_offset(target_node, gslot_v),
                                       nbytes, ncclGin_SignalInc{rdma_ready_sig_w_index()});
                        }
                        gin_unlock_opt(&s_gin_lock);
                        if constexpr (!kSelfWarp && kDeferSelf == 1) {
                            if (slot0_puts_issued < kNumNodes - 1) {
                                ++slot0_puts_issued;
                                if (slot0_puts_issued == kNumNodes - 1) {
                                    __threadfence_block();
                                    *reinterpret_cast<volatile int*>(&s_rdma_started) = 1;
                                }
                            }
                        }
                    };
                    if constexpr (kRdmaPipeStage) {
                        bool has_pending = false;
                        int pending_dst = -1;
                        size_t pending_gslot = 0;
                        size_t pending_bytes = 0;
                        for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                            const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                            const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                            const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                            const size_t last_ti = t0 + nt - 1;
                            const size_t last_s_off = ((num_h_tiles == 1) ? last_ti : (last_ti / num_h_tiles)) * box_S;
                            const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                            const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;

                            for (int n = 0; n < kNumNodes - 1; ++n) {
                                const int dst_node = pick_rdma_dst(n);
                                if (gslot >= static_cast<size_t>(R)) {
                                    const uint64_t wait_val = gslot + 1 - static_cast<size_t>(R);
                                    if (has_pending && gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)) < wait_val) {
                                        tma_store_wait_complete<0>();
                                        tma_global_fence();
                                        fence_release_sys();
                                        issue_rdma_put(pending_dst, pending_gslot, pending_bytes);
                                        has_pending = false;
                                    }
                                    LOOP_READ_GIN_SIGNAL_64GE(wait_val, gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)),
                                                              dst_node, static_cast<int>(sm_id));
                                }
                                uint8_t* dst_base = reinterpret_cast<uint8_t*>(gin_win_ptr) + rdma_send_offset(dst_node, gslot);
                                for (size_t k = 0; k < nt; ++k) {
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                        send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                        send_iter, send_iter, kStageEvictFirst);
                                    ++send_iter;
                                    if (has_pending && k == 0) {
                                        // Wait only for previous peer's stores to reach gmem while current peer's k=0 store is in flight.
                                        tma_store_wait_complete<1>();
                                        tma_global_fence();
                                        fence_release_sys();
                                        issue_rdma_put(pending_dst, pending_gslot, pending_bytes);
                                        has_pending = false;
                                    }
                                }
                                has_pending = true;
                                pending_dst = dst_node;
                                pending_gslot = gslot;
                                pending_bytes = valid_slot_bytes;
                            }
                        }
                        if (has_pending) {
                            tma_store_wait_complete<0>();
                            tma_global_fence();
                            fence_release_sys();
                            issue_rdma_put(pending_dst, pending_gslot, pending_bytes);
                        }
                        drain_recv_store_ring<kStages, kStoreDepth>(send_meta, send_iter);
                    } else {
                        for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                            const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                            const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                            const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                            const size_t last_ti = t0 + nt - 1;
                            const size_t last_s_off = ((num_h_tiles == 1) ? last_ti : (last_ti / num_h_tiles)) * box_S;
                            const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                            const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;

                            for (int n = 0; n < kNumNodes - 1; ++n) {
                                const int dst_node = pick_rdma_dst(n);
                                if (gslot >= static_cast<size_t>(R)) {
                                    const uint64_t wait_val = gslot + 1 - static_cast<size_t>(R);
                                    LOOP_READ_GIN_SIGNAL_64GE(wait_val, gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)),
                                                              dst_node, static_cast<int>(sm_id));
                                }
                                uint8_t* dst_base = reinterpret_cast<uint8_t*>(gin_win_ptr) + rdma_send_offset(dst_node, gslot);
                                const uint32_t peer_base_iter = send_iter;
                                uint32_t peer_local_iter = 0;
                                for (size_t k = 0; k < nt; ++k) {
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                        send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                        send_iter++, peer_local_iter++, kStageEvictFirst);
                                }
                                drain_store_ring_and_fence<kStages, kStoreDepth, true>(send_meta, peer_base_iter, peer_local_iter);
                                issue_rdma_put(dst_node, gslot, valid_slot_bytes);
                            }
                        }
                    }
                    if constexpr (!kRdmaFastFlush) {
                        if (seg_batch > 0) {
                            gin_lock_opt(&s_gin_lock);
                            gin_tx.flush(ncclCoopThread{});
                            gin_unlock_opt(&s_gin_lock);
                        }
                    }
                    if (seg_batch > 0) {
                        // No network wait at kernel exit: my_rdma_send_st_ptr is persistent
                        // in gin_win and protected across calls by the gslot >= R rdma_picked
                        // wait above. Advance local-HBM c1_done/c2_ack shadow counters so
                        // switching backends on the same SGComm stays consistent.
                        const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                        for (int N = 0; N < kNumNodes; ++N) {
                            st_release_sys_global(c1_done_st_ptr(N, 0), end_slot);
                            st_release_sys_global(c2_ack_st_ptr(N, 0), end_slot);
                        }
                    }
                }
            } else if (warp_id == 2) {
                if (lane_id == 0) {
                    uint32_t recv_iter = 0;
                    int p_cur = (node_id + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNodes))) % kNumNodes;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        if constexpr (!kSelfWarp && kDeferSelf == 1) {
                            if (slot_idx == 0) {
                                while (*reinterpret_cast<volatile int*>(&s_rdma_started) == 0) {}
                            }
                        }
                        if constexpr (!kSelfWarp && kDeferSelf != 2) {
                            emit_self_load_tiles(recv_meta, recv_smem, in_tmap, rank, t0, nt,
                                                 num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_bytes_i32, recv_iter);
                        }
                        auto drain_rdma_node = [&](int src_node) {
                            const uint8_t* src_base = my_recv_ptr(src_node, 0, gslot);
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&recv_meta.empty[stage], phase);
                                recv_peer_ring[stage] = src_node;
                                void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                                mbarrier_arrive_and_expect_tx(&recv_meta.full[stage], step);
                                tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, kStageEvictFirst);
                                ++recv_iter;
                            }
                        };
                        if constexpr (!kOooRecv) {
                            (void)p_cur;
                            for (int n = 0; n < kNumNodes - 1; ++n) {
                                const int src_node = pick_rdma_src(n);
                                LOOP_READ_GIN_SIGNAL_64GE(gslot + 1, gin_tx.readSignal(rdma_ready_sig_r_index(src_node)),
                                                          src_node, static_cast<int>(sm_id));
                                drain_rdma_node(src_node);
                            }
                        } else if constexpr (kNumNodes <= 32) {
                            constexpr uint32_t kAllNodeMask =
                                (kNumNodes >= 32) ? 0xffffffffu : ((1u << (kNumNodes & 31)) - 1u);
                            uint32_t pending_mask = kAllNodeMask & ~(1u << node_id);
                            auto bt = clock64();
                            while (pending_mask != 0u) {
                                bool progressed = false;
                                const uint32_t mask_ge = (~0u << p_cur);
                                uint32_t hi = pending_mask & mask_ge;
                                uint32_t lo = pending_mask & ~mask_ge;
                                while (hi != 0u || lo != 0u) {
                                    int src_node;
                                    if (hi != 0u) {
                                        src_node = __ffs(static_cast<int>(hi)) - 1;
                                        hi &= ~(1u << src_node);
                                    } else {
                                        src_node = __ffs(static_cast<int>(lo)) - 1;
                                        lo &= ~(1u << src_node);
                                    }
                                    if (gin_tx.readSignal(rdma_ready_sig_r_index(src_node)) < gslot + 1) continue;
                                    pending_mask &= ~(1u << src_node);
                                    p_cur = (src_node + 1 < kNumNodes) ? (src_node + 1) : 0;
                                    progressed = true;
                                    drain_rdma_node(src_node);
                                }
                                if (progressed) {
                                    bt = clock64();
                                } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                    printf("[rank %d sm %u] sg_tma3d rdma_ready stuck slot=%d gslot=%lu pend=0x%x\n",
                                           rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), pending_mask);
                                    __trap();
                                }
                            }
                        } else {
                            (void)p_cur;
                            pace_sg::SgBitset<kNodeWords> done_bits;
                            done_bits.clear();
                            int done_cnt = 0;
                            auto bt = clock64();
                            while (done_cnt < kNumNodes - 1) {
                                bool progressed = false;
                                for (int n = 0; n < kNumNodes - 1; ++n) {
                                    const int src_node = pick_rdma_src(n);
                                    if (done_bits.test(src_node)) continue;
                                    if (gin_tx.readSignal(rdma_ready_sig_r_index(src_node)) < gslot + 1) continue;
                                    done_bits.set(src_node);
                                    ++done_cnt;
                                    progressed = true;
                                    drain_rdma_node(src_node);
                                }
                                if (progressed) {
                                    bt = clock64();
                                } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                    printf("[rank %d sm %u] sg_tma3d rdma_ready stuck slot=%d gslot=%lu done=%d/%d low64=0x%lx\n",
                                           rank, sm_id, slot_idx, static_cast<unsigned long>(gslot),
                                           done_cnt, kNumNodes - 1, static_cast<unsigned long>(done_bits.low64()));
                                    __trap();
                                }
                            }
                        }
                        if constexpr (!kSelfWarp && kDeferSelf == 2) {
                            emit_self_load_tiles(recv_meta, recv_smem, in_tmap, rank, t0, nt,
                                                 num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_bytes_i32, recv_iter);
                        }
                    }
                }
            } else if (warp_id == 3) {
                if (lane_id == 0) {
                    uint32_t recv_iter = 0;
                    const uint32_t eff_coalesce = (kRdmaAckCoalesce > 1)
                        ? static_cast<uint32_t>((kRdmaAckCoalesce < (R / 2)) ? kRdmaAckCoalesce : ((R / 2) > 1 ? (R / 2) : 1))
                        : 1u;
                    (void)eff_coalesce;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        if constexpr (!kSelfWarp && kDeferSelf != 2) {
                            emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, rank, t0, nt,
                                                  num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                        }
                        for (int n = 0; n < kNumNodes - 1; ++n) {
                            int src_node = 0;
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                                const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                                const size_t s_off = s_tile * box_S;
                                const size_t h_off = h_tile * box_H;
                                const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&recv_meta.full[stage], phase);
                                if (k == 0) {
                                    src_node = recv_peer_ring[stage];
                                }
                                if (k + 1 == nt) {
                                    if constexpr (kRdmaAckCoalesce > 1) {
                                        const uint32_t cnt = recv_ack_pending[src_node] + 1u;
                                        if (cnt >= eff_coalesce || (slot_idx + 1 == seg_batch)) {
                                            gin_lock_opt(&s_gin_lock);
                                            gin_rx.signal(world, src_node,
                                                          ncclGin_SignalAdd{rdma_picked_sig_w_index(), static_cast<uint64_t>(cnt)});
                                            gin_unlock_opt(&s_gin_lock);
                                            recv_ack_pending[src_node] = 0u;
                                        } else {
                                            recv_ack_pending[src_node] = cnt;
                                        }
                                    } else {
                                        gin_lock_opt(&s_gin_lock);
                                        gin_rx.signal(world, src_node, ncclGin_SignalInc{rdma_picked_sig_w_index()});
                                        gin_unlock_opt(&s_gin_lock);
                                    }
                                }
                                const void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                                if constexpr (kOutUse3D) {
                                    const int32_t c1 = (kScatterDim == 0)
                                        ? (src_node * static_cast<int32_t>(H_chunk) + static_cast<int32_t>(h_off))
                                        : static_cast<int32_t>(h_off);
                                    const int32_t c2 = (kScatterDim == 0)
                                        ? static_cast<int32_t>(s_off)
                                        : (src_node * static_cast<int32_t>(S_chunk) + static_cast<int32_t>(s_off));
                                    tma_store_3d<true>(smem_slot, &out_tmap, 0, c1, c2, true);
                                } else {
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    uint8_t* dst = out_ptr + (static_cast<size_t>(src_node) * S_chunk + s_off) * tile_row_bytes;
                                    tma_store_1d<true>(smem_slot, dst, step, true);
                                }
                                tma_store_wait<kStoreDepth>();
                                if (recv_iter >= static_cast<uint32_t>(kStoreDepth)) {
                                    const uint32_t done_stage = (recv_iter - static_cast<uint32_t>(kStoreDepth)) % static_cast<uint32_t>(kStages);
                                    mbarrier_arrive(&recv_meta.empty[done_stage]);
                                }
                                ++recv_iter;
                            }
                        }
                        if constexpr (!kSelfWarp && kDeferSelf == 2) {
                            emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, rank, t0, nt,
                                                  num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                        }
                    }
                    drain_recv_store_ring<kStages, kStoreDepth>(recv_meta, recv_iter);
                }
            } else if (warp_id == kSelfWarpId) {
                if constexpr (kSelfWarp) {
                    if (lane_id == 0) {
                        emit_self_copy_concurrent(
                            self_full, self_smem, in_tmap, out_tmap, out_ptr, rank,
                            tile_start, sm_tiles, num_h_tiles, S_chunk, H_chunk,
                            box_H, box_S, tile_row_bytes, tile_bytes_i32);
                    }
                }
            }
        }
    } else {
        // Regime D: Hierarchical Multi-Node NVLink + RDMA 3D TMA (6 warps = 192 threads)
        ncclGin gin_tx = make_gin_tx(dev_comm, sm_id, num_sms);
        ncclGin gin_rx = make_gin_rx(dev_comm, sm_id, num_sms);
        ncclTeam world = ncclTeamWorld(dev_comm);
        auto pick_dst_node = [&](int n) -> int {
            if constexpr (kPipeSig) {
                return (n < kNumNodes - 1)
                    ? ((node_id + 1 + ((n + static_cast<int>(sm_id)) % kRemNodes)) % kNumNodes)
                    : node_id;
            } else {
                return (node_id + ((n + static_cast<int>(sm_id)) % kNumNodes)) % kNumNodes;
            }
        };
        auto pick_local_peer = [&](int p) -> int {
            const int step = (p + static_cast<int>(sm_id)) % kNlr;
            if constexpr (kUseXorNlr) {
                return local_rank ^ step;
            } else {
                return (local_rank + step) % kNlr;
            }
        };
        auto pick_nvl_recv_local = [&](int p) -> int {
            const int step = 1 + ((p + static_cast<int>(sm_id)) % kRemNlr);
            if constexpr (kUseXorNlr) {
                return local_rank ^ step;
            } else {
                return (local_rank + kNlr - step) % kNlr;
            }
        };

        if (warp_id == 0) {
            if (lane_id == 0) {
                uint32_t send_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    for (int n = 0; n < kNumNodes; ++n) {
                        const int dst_node = pick_dst_node(n);
                        for (int p = 0; p < kNlr; ++p) {
                            const int dst_local = pick_local_peer(p);
                            if (dst_node == node_id && dst_local == local_rank) continue;
                            const int dst_rank = dst_node * kNlr + dst_local;
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                                const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                                const int32_t s_off = static_cast<int32_t>(s_tile * box_S);
                                const int32_t h_off = static_cast<int32_t>(h_tile * box_H);
                                const int32_t c1 = (kScatterDim == 1)
                                    ? (dst_rank * static_cast<int32_t>(H_chunk) + h_off)
                                    : h_off;
                                const int32_t c2 = (kScatterDim == 0)
                                    ? (dst_rank * static_cast<int32_t>(S_chunk) + s_off)
                                    : s_off;
                                pace_jit::tma_ring_load_3d<kStages>(
                                    send_meta, send_smem, kChunkBytes, &in_tmap,
                                    0, c1, c2, tile_bytes_i32, send_iter++);
                            }
                        }
                    }
                }
            }
        } else if (warp_id == 1) {
            uint32_t send_iter = 0;
            constexpr int kSignalBatch = (kNlr > 8) ? 4 : kNlr;
            const int batch_sz = (kSignalBatchOverride > 0)
                ? ((kSignalBatchOverride < kNlr) ? kSignalBatchOverride : kNlr)
                : kSignalBatch;
            if constexpr (kPipeSig) {
                bool has_pending = false;
                int pend_node = 0;
                int pend_b_start = 0;
                int pend_b_end = 0;
                size_t pend_gslot = 0;
                bool rdma_started_signaled = false;
                (void)rdma_started_signaled;

                auto signal_pending_warp = [&]() {
                    __syncwarp();
                    for (int p = pend_b_start + lane_id; p < pend_b_end; p += 32) {
                        const int dst_local = pick_local_peer(p);
                        if (pend_node == node_id && dst_local == local_rank) continue;
                        st_relaxed_sys_global(c1_done_st_ptr(pend_node, dst_local), pend_gslot + 1);
                    }
                    __syncwarp();
                    if constexpr (!kSelfWarp && kDeferSelf == 1) {
                        if (!rdma_started_signaled && lane_id == 0) {
                            __threadfence_block();
                            *reinterpret_cast<volatile int*>(&s_rdma_started) = 1;
                            rdma_started_signaled = true;
                        }
                    }
                    has_pending = false;
                };

                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    for (int n = 0; n < kNumNodes; ++n) {
                        const int dst_node = pick_dst_node(n);
                        for (int b_start = 0; b_start < kNlr; b_start += batch_sz) {
                            const int b_end = (b_start + batch_sz < kNlr) ? (b_start + batch_sz) : kNlr;
                            int valid_peers = 0;
                            for (int p = b_start; p < b_end; ++p) {
                                const int dst_local = pick_local_peer(p);
                                if (dst_node == node_id && dst_local == local_rank) continue;
                                ++valid_peers;
                            }
                            if (valid_peers == 0) continue;

                            const size_t total_batch_tiles = static_cast<size_t>(valid_peers) * nt;
                            const size_t first_phase = kRdmaPipeStage
                                ? static_cast<size_t>(1)
                                : ((static_cast<size_t>(kStoreDepth) < total_batch_tiles)
                                       ? static_cast<size_t>(kStoreDepth)
                                       : total_batch_tiles);

                            if (has_pending && gslot >= static_cast<size_t>(R)) {
                                int need_early_flush = 0;
                                if (lane_id == 0) {
                                    const uint64_t want = gslot + 1 - static_cast<size_t>(R);
                                    for (int p = b_start; p < b_end; ++p) {
                                        const int dst_local = pick_local_peer(p);
                                        if (dst_node == node_id && dst_local == local_rank) continue;
                                        if (ld_acquire_sys_global(c1_picked_ld_ptr(dst_node, dst_local)) < want) {
                                            need_early_flush = 1;
                                            break;
                                        }
                                    }
                                }
                                need_early_flush = __shfl_sync(0xffffffffu, need_early_flush, 0);
                                if (need_early_flush) {
                                    if (lane_id == 0) {
                                        tma_store_wait_complete<0>();
                                        tma_global_fence();
                                        fence_release_sys();
                                    }
                                    signal_pending_warp();
                                }
                            }

                            if (lane_id == 0) {
                                if (gslot >= static_cast<size_t>(R)) {
                                    for (int p = b_start; p < b_end; ++p) {
                                        const int dst_local = pick_local_peer(p);
                                        if (dst_node == node_id && dst_local == local_rank) continue;
                                        wait_sig_geq(c1_picked_ld_ptr(dst_node, dst_local), gslot + 1 - static_cast<size_t>(R),
                                                     rank, sm_id, dst_node * kNlr + dst_local, "mn_c1_picked");
                                    }
                                }
                                size_t emitted = 0;
                                for (int p = b_start; p < b_end && emitted < first_phase; ++p) {
                                    const int dst_local = pick_local_peer(p);
                                    if (dst_node == node_id && dst_local == local_rank) continue;
                                    uint8_t* dst_base = peer_send_st_ptr(dst_node, gslot, dst_local);
                                    for (size_t k = 0; k < nt && emitted < first_phase; ++k) {
                                        const size_t ti = t0 + k;
                                        const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                        const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                        const int step = static_cast<int>(valid_s * tile_row_bytes);
                                        pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                            send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                            send_iter, send_iter, kStageEvictFirst);
                                        ++send_iter;
                                        ++emitted;
                                    }
                                }
                                if (has_pending) {
                                    if constexpr (kRdmaPipeStage) {
                                        tma_store_wait_complete<1>();
                                    } else {
                                        tma_store_wait_complete_n<kStoreDepth>(static_cast<int>(first_phase));
                                    }
                                    tma_global_fence();
                                    fence_release_sys();
                                }
                            }
                            if (has_pending) {
                                signal_pending_warp();
                            }
                            if (lane_id == 0) {
                                size_t skipped = 0;
                                for (int p = b_start; p < b_end; ++p) {
                                    const int dst_local = pick_local_peer(p);
                                    if (dst_node == node_id && dst_local == local_rank) continue;
                                    uint8_t* dst_base = peer_send_st_ptr(dst_node, gslot, dst_local);
                                    for (size_t k = 0; k < nt; ++k) {
                                        if (skipped < first_phase) {
                                            ++skipped;
                                            continue;
                                        }
                                        const size_t ti = t0 + k;
                                        const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                        const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                        const int step = static_cast<int>(valid_s * tile_row_bytes);
                                        pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                            send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                            send_iter, send_iter, kStageEvictFirst);
                                        ++send_iter;
                                    }
                                }
                            }
                            has_pending = true;
                            pend_node = dst_node;
                            pend_b_start = b_start;
                            pend_b_end = b_end;
                            pend_gslot = gslot;
                        }
                    }
                }
                if (has_pending) {
                    if (lane_id == 0) {
                        tma_store_wait_complete<0>();
                        tma_global_fence();
                        fence_release_sys();
                    }
                    signal_pending_warp();
                }
                if (lane_id == 0) {
                    drain_recv_store_ring<kStages, kStoreDepth>(send_meta, send_iter);
                }
            } else {
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    for (int n = 0; n < kNumNodes; ++n) {
                        const int dst_node = pick_dst_node(n);
                        for (int b_start = 0; b_start < kNlr; b_start += batch_sz) {
                            const int b_end = (b_start + batch_sz < kNlr) ? (b_start + batch_sz) : kNlr;
                            if (lane_id == 0) {
                                if (gslot >= static_cast<size_t>(R)) {
                                    for (int p = b_start; p < b_end; ++p) {
                                        const int dst_local = pick_local_peer(p);
                                        if (dst_node == node_id && dst_local == local_rank) continue;
                                        wait_sig_geq(c1_picked_ld_ptr(dst_node, dst_local), gslot + 1 - static_cast<size_t>(R),
                                                     rank, sm_id, dst_node * kNlr + dst_local, "mn_c1_picked");
                                    }
                                }
                                const uint32_t batch_base_iter = send_iter;
                                uint32_t batch_local_iter = 0;
                                for (int p = b_start; p < b_end; ++p) {
                                    const int dst_local = pick_local_peer(p);
                                    if (dst_node == node_id && dst_local == local_rank) continue;
                                    uint8_t* dst_base = peer_send_st_ptr(dst_node, gslot, dst_local);
                                    for (size_t k = 0; k < nt; ++k) {
                                        const size_t ti = t0 + k;
                                        const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                        const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                        const int step = static_cast<int>(valid_s * tile_row_bytes);
                                        pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                            send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                            send_iter++, batch_local_iter++, kStageEvictFirst);
                                    }
                                }
                                if (batch_local_iter > 0) {
                                    drain_store_ring_and_fence<kStages, kStoreDepth>(send_meta, batch_base_iter, batch_local_iter);
                                    fence_release_sys();
                                }
                            }
                            __syncwarp();
                            for (int p = b_start + lane_id; p < b_end; p += 32) {
                                const int dst_local = pick_local_peer(p);
                                if (dst_node == node_id && dst_local == local_rank) continue;
                                st_relaxed_sys_global(c1_done_st_ptr(dst_node, dst_local), gslot + 1);
                            }
                            __syncwarp();
                        }
                        if constexpr (!kSelfWarp && kDeferSelf == 1) {
                            if (slot_idx == 0 && n == 0 && lane_id == 0) {
                                __threadfence_block();
                                *reinterpret_cast<volatile int*>(&s_rdma_started) = 1;
                            }
                        }
                    }
                }
            }
        } else if (warp_id == 2) {
            // GIN RDMA Send Coordinator: waits for all kNlr local peers' c2_got(dst_node, s), issues gin_tx.put
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                const size_t pending_slot = gslot + 1;
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                const size_t last_s_off = ((t0 + nt - 1) / num_h_tiles) * box_S;
                const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                const size_t valid_sub_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;

                pace_sg::SgBitset<kNodeWords> sent_bits;
                sent_bits.clear();
                int sent_cnt = 0;
                auto bt = clock64();
                while (sent_cnt < kNumNodes - 1) {
                    int ready_nodes[kNumNodes];
                    int ready_cnt = 0;
                    for (int n = 0; n < kNumNodes - 1; ++n) {
                        const int dst_node = (node_id + 1 + ((n + static_cast<int>(sm_id)) % kRemNodes)) % kNumNodes;
                        if (sent_bits.test(dst_node)) continue;
                        uint64_t mn = UINT64_MAX;
                        for (int s = lane_id; s < kNlr; s += 32) {
                            const uint64_t v = ld_acquire_sys_global(c2_got_ld_ptr(dst_node, s));
                            if (v < mn) mn = v;
                        }
                        mn = warp_reduce_min(mn);
                        if (mn < pending_slot) continue;

                        sent_bits.set(dst_node);
                        ++sent_cnt;
                        ready_nodes[ready_cnt++] = dst_node;
                    }
                    if (ready_cnt > 0) {
                        if (lane_id == 0) {
                            if (gslot >= static_cast<size_t>(R)) {
                                const uint64_t wait_val = gslot + 1 - static_cast<size_t>(R);
                                for (int r = 0; r < ready_cnt; ++r) {
                                    const int dst_node = ready_nodes[r];
                                    LOOP_READ_GIN_SIGNAL_64GE(wait_val, gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)),
                                                              dst_node * kNlr + local_rank, static_cast<int>(sm_id));
                                }
                            }
                            if constexpr (kGinOpt != 0) {
                                fence_release_sys();
                            } else {
                                __threadfence_system();
                            }
                            gin_lock_opt(&s_gin_lock);
                            for (int r = 0; r < ready_cnt; ++r) {
                                const int dst_node = ready_nodes[r];
                                const bool is_last_ready = (r + 1 == ready_cnt);
                                const int target = dst_node * kNlr + local_rank;
                                const uint64_t dst_base = rdma_recv_offset(node_id, gslot);
                                const uint64_t src_base = rdma_send_offset(dst_node, gslot);
                                if (valid_sub_bytes >= eff_slot_bytes) {
                                    const size_t batch_bytes = eff_slot_bytes * static_cast<size_t>(kNlr);
                                    if constexpr (kGinOpt != 0) {
                                        gin_tx.put(world, target, gin_win, dst_base, gin_win, src_base,
                                                   batch_bytes, ncclGin_SignalInc{rdma_ready_sig_w_index()},
                                                   ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                                   cuda::thread_scope_system, cuda::thread_scope_device,
                                                   is_last_ready ? ncclGinOptFlagsDefault : ncclGinOptFlagsAggregateRequests);
                                    } else {
                                        gin_tx.put(world, target, gin_win, dst_base, gin_win, src_base,
                                                   batch_bytes, ncclGin_SignalInc{rdma_ready_sig_w_index()});
                                    }
                                } else {
                                    for (int s = 0; s < kNlr; ++s) {
                                        const uint64_t sub_off = static_cast<uint64_t>(s) * eff_slot_bytes;
                                        if (s < kNlr - 1) {
                                            if constexpr (kGinOpt != 0) {
                                                gin_tx.put(world, target, gin_win, dst_base + sub_off,
                                                           gin_win, src_base + sub_off, valid_sub_bytes,
                                                           ncclGin_None{}, ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                                           cuda::thread_scope_system, cuda::thread_scope_device,
                                                           ncclGinOptFlagsAggregateRequests);
                                            } else {
                                                gin_tx.put(world, target, gin_win, dst_base + sub_off,
                                                           gin_win, src_base + sub_off, valid_sub_bytes, ncclGin_None{});
                                            }
                                        } else {
                                            if constexpr (kGinOpt != 0) {
                                                gin_tx.put(world, target, gin_win, dst_base + sub_off,
                                                           gin_win, src_base + sub_off, valid_sub_bytes,
                                                           ncclGin_SignalInc{rdma_ready_sig_w_index()},
                                                           ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                                           cuda::thread_scope_system, cuda::thread_scope_device,
                                                           is_last_ready ? ncclGinOptFlagsDefault : ncclGinOptFlagsAggregateRequests);
                                            } else {
                                                gin_tx.put(world, target, gin_win, dst_base + sub_off,
                                                           gin_win, src_base + sub_off, valid_sub_bytes,
                                                           ncclGin_SignalInc{rdma_ready_sig_w_index()});
                                            }
                                        }
                                    }
                                }
                            }
                            gin_unlock_opt(&s_gin_lock);
                        }
                        __syncwarp();
                        bt = clock64();
                    } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                        if (lane_id == 0) {
                            printf("[rank %d sm %u] sg_tma3d rdma send cord stuck slot=%d pending=%lu sent=%d/%d\n",
                                   rank, sm_id, slot_idx, static_cast<unsigned long>(pending_slot),
                                   sent_cnt, kNumNodes - 1);
                            __trap();
                        }
                    }
                }
            }
            if constexpr (!kRdmaFastFlush) {
                if (seg_batch > 0 && lane_id == 0) {
                    gin_lock_opt(&s_gin_lock);
                    gin_tx.flush(ncclCoopThread{});
                    gin_unlock_opt(&s_gin_lock);
                }
            }
        } else if (warp_id == 3) {
            // GIN RDMA Ack Coordinator: per-node non-blocking progress tracker + broadcast c2_ack to all kNlr peers
            const uint32_t total_acks = static_cast<uint32_t>(kNumNodes - 1) * static_cast<uint32_t>(seg_batch);
            uint32_t acks_done = 0;
            const uint64_t target_max = gstart_id + static_cast<uint64_t>(seg_batch);
            auto bt = clock64();
            while (acks_done < total_acks) {
                bool progressed = false;
                for (int n = 0; n < kNumNodes - 1; ++n) {
                    const int dst_node = (node_id + 1 + ((n + static_cast<int>(sm_id)) % kRemNodes)) % kNumNodes;
                    const uint32_t cur = ack_prog[dst_node];
                    if (cur >= static_cast<uint32_t>(seg_batch)) continue;
                    if (lane_id == 0) {
                        uint64_t sv = gin_rx.readSignal(rdma_picked_sig_r_index(dst_node));
                        if (sv > target_max) sv = target_max;
                        s_ack_sig = sv;
                    }
                    __syncwarp();
                    const uint64_t sig_val = s_ack_sig;
                    if (sig_val > gstart_id + static_cast<uint64_t>(cur)) {
                        const uint32_t new_cur = static_cast<uint32_t>(sig_val - gstart_id);
                        if (lane_id == 0) {
                            fence_release_sys();
                        }
                        __syncwarp();
                        for (int s = lane_id; s < kNlr; s += 32) {
                            st_relaxed_sys_global(c2_ack_st_ptr(dst_node, s), sig_val);
                        }
                        __syncwarp();
                        if (lane_id == 0) {
                            ack_prog[dst_node] = new_cur;
                        }
                        __syncwarp();
                        acks_done += (new_cur - cur);
                        progressed = true;
                    }
                }
                if (progressed) {
                    bt = clock64();
                } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                    if (lane_id == 0) {
                        printf("[rank %d sm %u] sg_tma3d rdma ack cord stuck done=%u/%u\n",
                               rank, sm_id, acks_done, total_acks);
                        __trap();
                    }
                }
            }
        } else if (warp_id == 4) {
            // Recv 1D TMA Load: polls both local NVL peers & remote RDMA nodes out-of-order
            if (lane_id == 0) {
                uint32_t recv_iter = 0;
                int nvl_cur = (local_rank + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNlr))) % kNlr;
                int rdma_cur = (node_id + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNodes))) % kNumNodes;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    if constexpr (!kSelfWarp && kDeferSelf == 1) {
                        if (slot_idx == 0) {
                            while (*reinterpret_cast<volatile int*>(&s_rdma_started) == 0) {}
                        }
                    }
                    if constexpr (!kSelfWarp && kDeferSelf != 2) {
                        emit_self_load_tiles(recv_meta, recv_smem, in_tmap, rank, t0, nt,
                                             num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_bytes_i32, recv_iter);
                    }
                    auto drain_nvl_local = [&](int src_local) {
                        const uint8_t* src_base = my_send_ld_ptr(gslot, src_local);
                        const int src_rank = node_id * kNlr + src_local;
                        for (size_t k = 0; k < nt; ++k) {
                            const size_t ti = t0 + k;
                            const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                            const int step = static_cast<int>(valid_s * tile_row_bytes);
                            const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&recv_meta.empty[stage], phase);
                            recv_peer_ring[stage] = src_rank;
                            void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                            mbarrier_arrive_and_expect_tx(&recv_meta.full[stage], step);
                            tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, kStageEvictFirst);
                            ++recv_iter;
                        }
                    };
                    auto drain_rdma_src = [&](int src_node) {
                        for (int p = 0; p < kNlr; ++p) {
                            const int src_local = (local_rank + ((p + static_cast<int>(sm_id)) % kNlr)) % kNlr;
                            const uint8_t* src_base = my_recv_ptr(src_node, src_local, gslot);
                            const int src_rank = src_node * kNlr + src_local;
                            const int enc = src_rank | ((p + 1 == kNlr) ? (1 << 30) : 0);
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&recv_meta.empty[stage], phase);
                                recv_peer_ring[stage] = enc;
                                void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                                mbarrier_arrive_and_expect_tx(&recv_meta.full[stage], step);
                                tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, kStageEvictFirst);
                                ++recv_iter;
                            }
                        }
                    };
                    if constexpr (!kOooRecv) {
                        (void)nvl_cur;
                        (void)rdma_cur;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int src_local = pick_nvl_recv_local(p);
                            wait_sig_geq(c2_got_ld_ptr(node_id, src_local), gslot + 1,
                                         rank, sm_id, node_id * kNlr + src_local, "mn_c2_got");
                            drain_nvl_local(src_local);
                        }
                        for (int n = 0; n < kNumNodes - 1; ++n) {
                            const int src_node = (node_id + kNumNodes - 1 - ((n + static_cast<int>(sm_id)) % kRemNodes)) % kNumNodes;
                            LOOP_READ_GIN_SIGNAL_64GE(gslot + 1, gin_tx.readSignal(rdma_ready_sig_r_index(src_node)),
                                                      src_node * kNlr + local_rank, static_cast<int>(sm_id));
                            drain_rdma_src(src_node);
                        }
                    } else if constexpr (kNlr <= 32 && kNumNodes <= 32) {
                        constexpr uint32_t kAllNlrMask =
                            (kNlr >= 32) ? 0xffffffffu : ((1u << (kNlr & 31)) - 1u);
                        constexpr uint32_t kAllNodeMask =
                            (kNumNodes >= 32) ? 0xffffffffu : ((1u << (kNumNodes & 31)) - 1u);
                        uint32_t nvl_pending = kAllNlrMask & ~(1u << local_rank);
                        uint32_t rdma_pending = kAllNodeMask & ~(1u << node_id);
                        auto bt = clock64();
                        auto poll_nvl_mask = [&]() -> bool {
                            bool got = false;
                            const uint32_t mask_ge = (~0u << nvl_cur);
                            uint32_t hi = nvl_pending & mask_ge;
                            uint32_t lo = nvl_pending & ~mask_ge;
                            while (hi != 0u || lo != 0u) {
                                int src_local;
                                if (hi != 0u) {
                                    src_local = __ffs(static_cast<int>(hi)) - 1;
                                    hi &= ~(1u << src_local);
                                } else {
                                    src_local = __ffs(static_cast<int>(lo)) - 1;
                                    lo &= ~(1u << src_local);
                                }
                                if (ld_acquire_sys_global(c2_got_ld_ptr(node_id, src_local)) < gslot + 1) continue;
                                nvl_pending &= ~(1u << src_local);
                                nvl_cur = (src_local + 1 < kNlr) ? (src_local + 1) : 0;
                                got = true;
                                drain_nvl_local(src_local);
                            }
                            return got;
                        };
                        auto poll_rdma_mask = [&]() -> bool {
                            bool got = false;
                            const uint32_t mask_ge = (~0u << rdma_cur);
                            uint32_t hi = rdma_pending & mask_ge;
                            uint32_t lo = rdma_pending & ~mask_ge;
                            while (hi != 0u || lo != 0u) {
                                int src_node;
                                if (hi != 0u) {
                                    src_node = __ffs(static_cast<int>(hi)) - 1;
                                    hi &= ~(1u << src_node);
                                } else {
                                    src_node = __ffs(static_cast<int>(lo)) - 1;
                                    lo &= ~(1u << src_node);
                                }
                                if (gin_tx.readSignal(rdma_ready_sig_r_index(src_node)) < gslot + 1) continue;
                                rdma_pending &= ~(1u << src_node);
                                rdma_cur = (src_node + 1 < kNumNodes) ? (src_node + 1) : 0;
                                got = true;
                                drain_rdma_src(src_node);
                            }
                            return got;
                        };
                        while (nvl_pending != 0u || rdma_pending != 0u) {
                            bool progressed = false;
                            if constexpr (kPipeSig) {
                                if (rdma_pending != 0u && poll_rdma_mask()) progressed = true;
                                if (nvl_pending != 0u && poll_nvl_mask()) progressed = true;
                            } else {
                                if (nvl_pending != 0u && poll_nvl_mask()) progressed = true;
                                if (rdma_pending != 0u && poll_rdma_mask()) progressed = true;
                            }
                            if (progressed) {
                                bt = clock64();
                            } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                printf("[rank %d sm %u] sg_tma3d mn recv stuck slot=%d gslot=%lu nvl_pend=0x%x rdma_pend=0x%x\n",
                                       rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), nvl_pending, rdma_pending);
                                __trap();
                            }
                        }
                    } else {
                        (void)nvl_cur;
                        (void)rdma_cur;
                        pace_sg::SgBitset<kNlrWords> nvl_done;
                        pace_sg::SgBitset<kNodeWords> rdma_done;
                        nvl_done.clear();
                        rdma_done.clear();
                        int nvl_cnt = 0;
                        int rdma_cnt = 0;
                        auto bt = clock64();
                        auto poll_nvl = [&]() -> bool {
                            bool got = false;
                            for (int p = 0; p < kNlr - 1; ++p) {
                                const int src_local = pick_nvl_recv_local(p);
                                if (nvl_done.test(src_local)) continue;
                                if (ld_acquire_sys_global(c2_got_ld_ptr(node_id, src_local)) < gslot + 1) continue;
                                nvl_done.set(src_local);
                                ++nvl_cnt;
                                got = true;
                                drain_nvl_local(src_local);
                            }
                            return got;
                        };
                        auto poll_rdma = [&]() -> bool {
                            bool got = false;
                            for (int n = 0; n < kNumNodes - 1; ++n) {
                                const int src_node = (node_id + kNumNodes - 1 - ((n + static_cast<int>(sm_id)) % kRemNodes)) % kNumNodes;
                                if (rdma_done.test(src_node)) continue;
                                if (gin_tx.readSignal(rdma_ready_sig_r_index(src_node)) < gslot + 1) continue;
                                rdma_done.set(src_node);
                                ++rdma_cnt;
                                got = true;
                                drain_rdma_src(src_node);
                            }
                            return got;
                        };
                        while (nvl_cnt < kNlr - 1 || rdma_cnt < kNumNodes - 1) {
                            bool progressed = false;
                            if constexpr (kPipeSig) {
                                if (rdma_cnt < kNumNodes - 1 && poll_rdma()) progressed = true;
                                if (nvl_cnt < kNlr - 1 && poll_nvl()) progressed = true;
                            } else {
                                if (poll_nvl()) progressed = true;
                                if (poll_rdma()) progressed = true;
                            }
                            if (progressed) {
                                bt = clock64();
                            } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                printf("[rank %d sm %u] sg_tma3d mn recv stuck slot=%d gslot=%lu nvl=%d/%d rdma=%d/%d\n",
                                       rank, sm_id, slot_idx, static_cast<unsigned long>(gslot),
                                       nvl_cnt, kNlr - 1, rdma_cnt, kNumNodes - 1);
                                __trap();
                            }
                        }
                    }
                    if constexpr (!kSelfWarp && kDeferSelf == 2) {
                        emit_self_load_tiles(recv_meta, recv_smem, in_tmap, rank, t0, nt,
                                             num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_bytes_i32, recv_iter);
                    }
                }
            }
        } else if (warp_id == 5) {
            // Recv 3D/1D TMA Store + batched local c2_ack / remote GIN rdma_picked ack
            uint32_t recv_iter = 0;
            const uint32_t eff_coalesce = (kRdmaAckCoalesce > 1)
                ? static_cast<uint32_t>((kRdmaAckCoalesce < (R / 2)) ? kRdmaAckCoalesce : ((R / 2) > 1 ? (R / 2) : 1))
                : 1u;
            (void)eff_coalesce;
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                if (lane_id == 0) {
                    if constexpr (!kSelfWarp && kDeferSelf != 2) {
                        emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, rank, t0, nt,
                                              num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                    }
                    for (int r_idx = 0; r_idx < kNumRanks - 1; ++r_idx) {
                        int src_rank = 0;
                        bool is_last_rdma_sub = false;
                        for (size_t k = 0; k < nt; ++k) {
                            const size_t ti = t0 + k;
                            const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                            const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                            const size_t s_off = s_tile * box_S;
                            const size_t h_off = h_tile * box_H;
                            const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&recv_meta.full[stage], phase);
                            if (k == 0) {
                                const int enc = recv_peer_ring[stage];
                                is_last_rdma_sub = (enc & (1 << 30)) != 0;
                                src_rank = enc & ~(1 << 30);
                            }
                            if (k + 1 == nt) {
                                const int src_node = src_rank / kNlr;
                                if (src_node != node_id && is_last_rdma_sub) {
                                    if constexpr (kRdmaAckCoalesce > 1) {
                                        const uint32_t cnt = recv_ack_pending[src_node] + 1u;
                                        if (cnt >= eff_coalesce || (slot_idx + 1 == seg_batch)) {
                                            gin_lock_opt(&s_gin_lock);
                                            gin_rx.signal(world, src_node * kNlr + local_rank,
                                                          ncclGin_SignalAdd{rdma_picked_sig_w_index(), static_cast<uint64_t>(cnt)});
                                            gin_unlock_opt(&s_gin_lock);
                                            recv_ack_pending[src_node] = 0u;
                                        } else {
                                            recv_ack_pending[src_node] = cnt;
                                        }
                                    } else {
                                        gin_lock_opt(&s_gin_lock);
                                        gin_rx.signal(world, src_node * kNlr + local_rank,
                                                      ncclGin_SignalInc{rdma_picked_sig_w_index()});
                                        gin_unlock_opt(&s_gin_lock);
                                    }
                                }
                            }
                            const void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                            if constexpr (kOutUse3D) {
                                const int32_t c1 = (kScatterDim == 0)
                                    ? (src_rank * static_cast<int32_t>(H_chunk) + static_cast<int32_t>(h_off))
                                    : static_cast<int32_t>(h_off);
                                const int32_t c2 = (kScatterDim == 0)
                                    ? static_cast<int32_t>(s_off)
                                    : (src_rank * static_cast<int32_t>(S_chunk) + static_cast<int32_t>(s_off));
                                tma_store_3d<true>(smem_slot, &out_tmap, 0, c1, c2, true);
                            } else {
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                uint8_t* dst = out_ptr + (static_cast<size_t>(src_rank) * S_chunk + s_off) * tile_row_bytes;
                                tma_store_1d<true>(smem_slot, dst, step, true);
                            }
                            tma_store_wait<kStoreDepth>();
                            if (recv_iter >= static_cast<uint32_t>(kStoreDepth)) {
                                const uint32_t done_stage = (recv_iter - static_cast<uint32_t>(kStoreDepth)) % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&recv_meta.empty[done_stage]);
                            }
                            ++recv_iter;
                        }
                    }
                    fence_release_sys();
                }
                __syncwarp();
                for (int p = lane_id; p < kNlr - 1; p += 32) {
                    const int ack_local = (local_rank + 1 + p) % kNlr;
                    st_relaxed_sys_global(c2_ack_st_ptr(node_id, ack_local), gslot + 1);
                }
                __syncwarp();
                if constexpr (!kSelfWarp && kDeferSelf == 2) {
                    if (lane_id == 0) {
                        emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, rank, t0, nt,
                                              num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                    }
                }
            }
            if (lane_id == 0) {
                drain_recv_store_ring<kStages, kStoreDepth>(recv_meta, recv_iter);
            }
        } else if (warp_id == kSelfWarpId) {
            if constexpr (kSelfWarp) {
                if (lane_id == 0) {
                    emit_self_copy_concurrent(
                        self_full, self_smem, in_tmap, out_tmap, out_ptr, rank,
                        tile_start, sm_tiles, num_h_tiles, S_chunk, H_chunk,
                        box_H, box_S, tile_row_bytes, tile_bytes_i32);
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        if constexpr (kRdmaPeerShard) {
            if (seg_batch > 0) {
                const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                for (int N = 0; N < kNumNodes; ++N) {
                    st_release_sys_global(c1_done_st_ptr(N, 0), end_slot);
                    st_release_sys_global(c2_ack_st_ptr(N, 0), end_slot);
                }
            }
        } else if constexpr (kMultiNodeHier) {
            if (seg_batch > 0) {
                const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                st_na_global(c1_done_st_ptr(node_id, local_rank), end_slot);
                st_na_global(c2_ack_st_ptr(node_id, local_rank), end_slot);
            }
        }
        st_na_global(c1_gstart_ptr(), gstart_id + static_cast<uint64_t>(seg_batch));
    }
#else
    (void)in_tmap; (void)out_tmap; (void)out_ptr;
    (void)S_chunk; (void)H_chunk; (void)box_H; (void)box_S;
    (void)tile_row_bytes; (void)tile_bytes;
    (void)gin_win_ptr; (void)p2p_ptrs; (void)gmem_barrier;
    (void)nvl_ring; (void)rdma_ring; (void)rdma_unroll; (void)rank;
    (void)gin_win; (void)dev_comm; (void)round_n; (void)work_slot_bytes;
    (void)in_ptr; (void)in_stride_s; (void)in_stride_h; (void)in_D_bytes;
    DEVICE_ASSERT(false && "pace_sg_tma_3d_kernel requires sm_90+");
#endif
}
