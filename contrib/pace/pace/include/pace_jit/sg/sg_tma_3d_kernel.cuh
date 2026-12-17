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
#ifndef PACE_SG_TMA3D_INTERLEAVE_PEERS
#define PACE_SG_TMA3D_INTERLEAVE_PEERS 0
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
#ifndef PACE_SG_TMA3D_2W
#define PACE_SG_TMA3D_2W 0
#endif
#ifndef PACE_SG_TMA3D_RDMA_LEAD_BYTES
#define PACE_SG_TMA3D_RDMA_LEAD_BYTES 0
#endif
#ifndef PACE_SG_TMA3D_GIN_POST_WARP
#define PACE_SG_TMA3D_GIN_POST_WARP 0
#endif
#ifndef PACE_SG_TMA3D_V8_SELF
#define PACE_SG_TMA3D_V8_SELF 0
#endif
#ifndef PACE_SG_TMA3D_V8_SELF_DELAY
#define PACE_SG_TMA3D_V8_SELF_DELAY 0
#endif
#ifndef PACE_SG_TMA3D_GIN_SKIP_CREDIT
#define PACE_SG_TMA3D_GIN_SKIP_CREDIT 0
#endif
#ifndef PACE_SG_TMA3D_IB_V8_LOCAL
#define PACE_SG_TMA3D_IB_V8_LOCAL 0
#endif
#ifndef PACE_SG_TMA3D_NO_EXIT_ACK
#define PACE_SG_TMA3D_NO_EXIT_ACK 1
#endif
#ifndef PACE_SG_TMA3D_IN_USE_1D
#define PACE_SG_TMA3D_IN_USE_1D 0
#endif
#ifndef PACE_SG_TMA3D_SEND_CHUNK_BYTES
#define PACE_SG_TMA3D_SEND_CHUNK_BYTES PACE_SG_TMA3D_CHUNK_BYTES
#endif
#ifndef PACE_SG_TMA3D_SEND_STAGES
#define PACE_SG_TMA3D_SEND_STAGES PACE_SG_TMA3D_STAGES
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
constexpr bool kGinSkipCredit = (PACE_SG_TMA3D_GIN_SKIP_CREDIT != 0) && (kGinOpt != 0);
constexpr uint32_t kGinOptFlags = kGinSkipCredit ? ncclGinOptFlagsMaySkipCreditCheck : ncclGinOptFlagsDefault;
constexpr int kDeferSelf = PACE_SG_TMA3D_DEFER_SELF;
constexpr size_t kRdmaSubSlotBytes = static_cast<size_t>(PACE_SG_TMA3D_RDMA_SUBSLOT_BYTES);
constexpr size_t kRdmaLeadBytes = static_cast<size_t>(PACE_SG_TMA3D_RDMA_LEAD_BYTES);
constexpr int kRdmaAckCoalesce = PACE_SG_TMA3D_RDMA_ACK_COALESCE;
constexpr bool kRdmaFastFlush = (PACE_SG_TMA3D_RDMA_FAST_FLUSH != 0);
constexpr bool kStageEvictFirst = (PACE_SG_TMA3D_L2_STAGE_KEEP == 0);
constexpr bool kXorOrder = (PACE_SG_TMA3D_XOR_ORDER != 0);
constexpr bool kUseXorNlr = kXorOrder && (kNlr > 1) && ((kNlr & (kNlr - 1)) == 0);
constexpr bool kUseXorNodes = kXorOrder && (kNumNodes > 1) && ((kNumNodes & (kNumNodes - 1)) == 0);
constexpr bool kInterleavePeers =
    (PACE_SG_TMA3D_INTERLEAVE_PEERS != 0) && kUseXorNodes && (kNumNodes >= 8);
constexpr bool kRdmaPeerShard = (PACE_SG_TMA3D_RDMA_PEER_SHARD != 0) && (kNumNodes > 1 && kNlr == 1);
constexpr size_t kRdmaShardSlotBytes = static_cast<size_t>(PACE_SG_TMA3D_RDMA_SHARD_SLOT_BYTES);
constexpr bool kOooRecv = (PACE_SG_TMA3D_OOO_RECV != 0);
constexpr bool kThreadRecv = (PACE_SG_TMA3D_THREAD_RECV != 0) && (kNumNodes == 1 && kNlr >= 2);
constexpr int kInMode = PACE_SG_TMA3D_IN_MODE;
constexpr bool kRdmaPipeStage = (PACE_SG_TMA3D_RDMA_PIPE_STAGE != 0);
constexpr bool kMultiNodeHier = (kNumNodes > 1 && kNlr >= 2);
constexpr bool kTma2W =
    (PACE_SG_TMA3D_2W != 0) && !kThreadRecv && !kRdmaPeerShard && !(kNumNodes == 1 && kNlr == 1) &&
    (kMultiNodeHier || (kNumNodes == 1 && kNlr >= 3) || (kNumNodes >= 3 && kNlr == 1));
constexpr bool kGinPostWarp =
    (PACE_SG_TMA3D_GIN_POST_WARP != 0) && (kNumNodes > 1) && !kTma2W && !kRdmaPeerShard;
constexpr bool kIbV8Local =
    (PACE_SG_TMA3D_IB_V8_LOCAL != 0) && kMultiNodeHier && !kTma2W && !kThreadRecv && !kRdmaPeerShard;
constexpr bool kV8Self =
    (PACE_SG_TMA3D_V8_SELF != 0) && !kIbV8Local && !kThreadRecv && !(kNumNodes == 1 && kNlr == 1) && !kRdmaPeerShard;
constexpr bool kV8SelfDelay =
    (PACE_SG_TMA3D_V8_SELF_DELAY != 0) && kV8Self && (kNumNodes > 1) && !kTma2W;
constexpr bool kSelfWarp =
    (PACE_SG_TMA3D_SELF_WARP != 0) && !kIbV8Local && !kV8Self && !kThreadRecv && !(kNumNodes == 1 && kNlr == 1) && !kRdmaPeerShard;
constexpr bool kExternalSelf = kSelfWarp || kV8Self || kIbV8Local;
constexpr bool kNoExitAck = (PACE_SG_TMA3D_NO_EXIT_ACK != 0) && !kRdmaPeerShard;
constexpr bool kInUse1D =
    (PACE_SG_TMA3D_IN_USE_1D != 0) && (kScatterDim == 0) && !kTma2W && !kRdmaPeerShard &&
    !(kNumNodes == 1 && kNlr == 1);
constexpr int kSendChunkBytes = kInUse1D ? PACE_SG_TMA3D_SEND_CHUNK_BYTES : kChunkBytes;
constexpr int kSendStages = kInUse1D ? PACE_SG_TMA3D_SEND_STAGES : kStages;
constexpr int kSendStoreDepth =
    (kSendStages >= 7) ? 5 : ((kSendStages >= 6) ? 4 : ((kSendStages >= 5) ? 3 : ((kSendStages >= 3) ? 2 : 1)));
constexpr int kGinPostThreads = kGinPostWarp ? 64 : 0;
constexpr int kNumPipes = kTma2W ? 2 : 1;
// Exact 1-warp-per-role specialization:
//   1W Regimes A/B/C: 4 warps (128T, +64T when kGinPostWarp in Regime C, +32T kSelfWarp / +128T kV8Self).
//   1W Regime D:      6 warps (192T, +64T when kGinPostWarp, +32T kSelfWarp / +128T kV8Self / +256T kIbV8Local).
//   2W Regimes B/C:   8 warps (256T: 2 Send pairs + 2 Recv pairs, +32T kSelfWarp / +128T kV8Self).
//   2W Regime D:      10 warps (320T: IB Send/Recv pairs + NVL Send/Recv pairs + 2 GIN cords, +32T / +128T).
//   Hybrid Thread-Recv (Regime B): 2 TMA Send warps (64T) + 256T Direct-Thread Recv WG = 320T.
constexpr int kBaseThreads = kThreadRecv
    ? 320
    : (kTma2W ? (kMultiNodeHier ? 320 : 256) : ((kMultiNodeHier ? 192 : 128) + kGinPostThreads));
constexpr int kNumThreads =
    kBaseThreads + (kSelfWarp ? 32 : 0) + (kV8Self ? 128 : 0) + (kIbV8Local ? 256 : 0);
constexpr int kSelfWarpId = kTma2W
    ? (kMultiNodeHier ? 10 : 8)
    : (kMultiNodeHier ? (kGinPostWarp ? 8 : 6) : (kGinPostWarp ? 6 : 4));
constexpr int kV8SelfBaseWarp = kBaseThreads >> 5;
constexpr int kIbV8BaseWarp = kBaseThreads >> 5;

struct alignas(128) SmemAlign128 {
    uint8_t bytes[128];
};

static_assert(kNlr >= 1, "PACE_SG_TMA3D_NLR must be >= 1");
static_assert(kNumNodes >= 1, "PACE_SG_TMA3D_NUM_NODES must be >= 1");
static_assert(kScatterDim == 0 || kScatterDim == 1, "PACE_SG_TMA3D_SCATTER_DIM must be 0 or 1");
static_assert(kStages >= 2, "PACE_SG_TMA3D_STAGES must be >= 2");
static_assert(kStoreDepth >= 1 && kStoreDepth < kStages, "kStoreDepth must satisfy 1 <= kStoreDepth < kStages");
static_assert(kChunkBytes == 16384 || kChunkBytes == 32768, "PACE_SG_TMA3D_CHUNK_BYTES must be 16384 or 32768");
static_assert(kSendStages >= 2, "PACE_SG_TMA3D_SEND_STAGES must be >= 2");
static_assert(kSendStoreDepth >= 1 && kSendStoreDepth < kSendStages,
              "kSendStoreDepth must satisfy 1 <= kSendStoreDepth < kSendStages");
static_assert(kSendChunkBytes == 16384 || kSendChunkBytes == 32768 || kSendChunkBytes == 65536,
              "PACE_SG_TMA3D_SEND_CHUNK_BYTES must be 16384, 32768, or 65536");
static_assert((kNumThreads % 32) == 0 && kNumThreads <= 512, "kNumThreads must be a multiple of 32 and <= 512");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

constexpr size_t kSendMetaStride = align_up(sizeof(pace_jit::TmaRingMeta<kSendStages>), static_cast<size_t>(64));
constexpr size_t kRecvMetaStride = align_up(sizeof(pace_jit::TmaRingMeta<kStages>), static_cast<size_t>(64));
constexpr size_t kRecvMetaOff = static_cast<size_t>(kNumPipes) * kSendMetaStride;
constexpr size_t kPeerRingOff = kRecvMetaOff + static_cast<size_t>(kNumPipes) * kRecvMetaStride;
constexpr size_t kSelfMbarOff = align_up(kPeerRingOff + static_cast<size_t>(kNumPipes * kStages) * sizeof(int), static_cast<size_t>(16));
constexpr size_t kSelfMbarBytes = kSelfWarp ? (2 * sizeof(uint64_t)) : 0;
constexpr size_t kAckProgOff = align_up(kSelfMbarOff + kSelfMbarBytes, static_cast<size_t>(16));
constexpr size_t kAckProgBytes = (kNumNodes > 1) ? (static_cast<size_t>(kNumNodes) * sizeof(uint64_t)) : 0;
constexpr size_t kRecvAckOff = align_up(kAckProgOff + kAckProgBytes, static_cast<size_t>(16));
constexpr size_t kRecvAckBytes = (kNumNodes > 1) ? (static_cast<size_t>(kNumNodes) * sizeof(uint32_t)) : 0;
constexpr size_t kGinTxQOff = align_up(kRecvAckOff + kRecvAckBytes, static_cast<size_t>(16));
constexpr size_t kGinTxQBytes = kGinPostWarp ? sizeof(pace_sg::SgGinTxQueue) : 0;
constexpr size_t kGinRxQOff = align_up(kGinTxQOff + kGinTxQBytes, static_cast<size_t>(16));
constexpr size_t kGinRxQBytes = kGinPostWarp ? sizeof(pace_sg::SgGinRxQueue) : 0;
constexpr size_t kMetaPadBytes = align_up(kGinRxQOff + kGinRxQBytes, static_cast<size_t>(1024));
constexpr size_t kSendPipeBytes = static_cast<size_t>(kSendStages) * static_cast<size_t>(kSendChunkBytes);
constexpr size_t kRecvPipeBytes = static_cast<size_t>(kStages) * static_cast<size_t>(kChunkBytes);
constexpr size_t kTotalSendSmemBytes = static_cast<size_t>(kNumPipes) * kSendPipeBytes;
constexpr size_t kTotalRecvSmemBytes = static_cast<size_t>(kNumPipes) * kRecvPipeBytes;
constexpr size_t kSelfSmemBytes = kSelfWarp ? (static_cast<size_t>(2) * static_cast<size_t>(kChunkBytes)) : 0;
constexpr size_t kTotalSmemBytes = kMetaPadBytes + kTotalSendSmemBytes + kTotalRecvSmemBytes + kSelfSmemBytes;
static_assert(sizeof(pace_sg::SgGinTxQueue) == 144, "SgGinTxQueue size must match host compute_tma3d_smem");
static_assert(sizeof(pace_sg::SgGinRxQueue) == 80, "SgGinRxQueue size must match host compute_tma3d_smem");
static_assert((kMetaPadBytes % 128) == 0, "kMetaPadBytes must be 128-byte aligned for TMA SMEM");
static_assert(kGinRxQOff + kGinRxQBytes <= kMetaPadBytes, "SMEM metadata exceeds kMetaPadBytes");
static_assert(kTotalSmemBytes <= 232448, "sg_tma_3d_kernel SMEM exceeds 232448B opt-in limit");

__device__ __forceinline__ void tma_global_fence() {
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ void fence_release_sys() {
    asm volatile("fence.release.sys;" ::: "memory");
}

__device__ __forceinline__ void fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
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

__device__ __forceinline__ ncclGin make_gin_ctx(
    const ncclDevComm& dev_comm, uint32_t ctx_raw, uint32_t min_exclusive_ctx) {
    const uint32_t n_ctx = dev_comm.ginContextCount;
    const int ctx = (n_ctx > 0u) ? static_cast<int>(ctx_raw % n_ctx) : static_cast<int>(ctx_raw);
    const bool exclusive_cta = (n_ctx == 0u || n_ctx >= min_exclusive_ctx);
    if constexpr (kGinOpt == 2) {
        return ncclGin{dev_comm, ctx,
                       exclusive_cta ? NCCL_GIN_RESOURCE_SHARING_THREAD : NCCL_GIN_RESOURCE_SHARING_GPU};
    } else if constexpr (kGinOpt == 1) {
        return ncclGin{dev_comm, ctx,
                       exclusive_cta ? NCCL_GIN_RESOURCE_SHARING_CTA : NCCL_GIN_RESOURCE_SHARING_GPU};
    } else {
        return ncclGin{dev_comm, ctx};
    }
}

__device__ __forceinline__ ncclGin make_gin_tx(const ncclDevComm& dev_comm, uint32_t sm_id, uint32_t num_sms) {
    return make_gin_ctx(dev_comm, sm_id, kGinSplitCtx ? (2u * num_sms) : num_sms);
}

__device__ __forceinline__ ncclGin make_gin_rx(const ncclDevComm& dev_comm, uint32_t sm_id, uint32_t num_sms) {
    if constexpr (kGinSplitCtx) {
        return make_gin_ctx(dev_comm, sm_id + num_sms, 2u * num_sms);
    } else {
        return make_gin_ctx(dev_comm, sm_id, num_sms);
    }
}

__device__ __forceinline__ ncclGin make_gin_pipe(
    const ncclDevComm& dev_comm, uint32_t sm_id, uint32_t num_sms, int pipe_id) {
    if constexpr (kGinSplitCtx) {
        return make_gin_ctx(dev_comm, sm_id * 2u + static_cast<uint32_t>(pipe_id), 2u * num_sms);
    } else {
        (void)pipe_id;
        return make_gin_ctx(dev_comm, sm_id, num_sms);
    }
}

__device__ __forceinline__ void gin_lock_pipe(int* lock_ptr) {
    if constexpr (kGinOpt != 1) {
        pace_sg::sg_gin_lock(lock_ptr);
    } else {
        (void)lock_ptr;
    }
}

__device__ __forceinline__ void gin_unlock_pipe(int* lock_ptr) {
    if constexpr (kGinOpt != 1) {
        pace_sg::sg_gin_unlock(lock_ptr);
    } else {
        (void)lock_ptr;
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

template <typename GinT, typename SigOp>
__device__ __forceinline__ void sg_gin_signal_opt(
    GinT& gin, const ncclTeam& world, int peer, SigOp sig_op) {
    if constexpr (kGinSkipCredit) {
        gin.signal(world, peer, sig_op,
                   ncclCoopThread{}, ncclGin_None{},
                   cuda::thread_scope_system, cuda::thread_scope_device,
                   ncclGinOptFlagsMaySkipCreditCheck);
    } else {
        gin.signal(world, peer, sig_op);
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

__device__ __forceinline__ int select_signal_batch_n(int max_peers, int seg_batch, size_t nt) {
    if (max_peers <= 1) return 1;
    if constexpr (kSignalBatchOverride > 0) {
        return (kSignalBatchOverride < max_peers) ? kSignalBatchOverride : max_peers;
    }
    if constexpr (kNlr <= 4) {
        return (nt <= 8 || seg_batch > 1) ? max_peers : 1;
    } else {
        if constexpr (kPipeSig) {
            const int b = (nt >= 16) ? 2 : 4;
            return (b < max_peers) ? b : max_peers;
        } else {
            const int b = (nt <= 4) ? 8 : 4;
            return (b < max_peers) ? b : max_peers;
        }
    }
}

__device__ __forceinline__ int select_signal_batch(int seg_batch, size_t nt) {
    constexpr int kMaxPeers = (kNlr > 1) ? (kNlr - 1) : 1;
    return select_signal_batch_n(kMaxPeers, seg_batch, nt);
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
            const size_t raw_slots = ceil_div(sm_tiles, min_sub_tiles);
            const size_t target_slots = (raw_slots >= 4) ? static_cast<size_t>(4) : raw_slots;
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
    const uint8_t* in_ptr,
    int my_rank,
    size_t t0,
    size_t nt,
    size_t num_h_tiles,
    size_t S_chunk,
    size_t H_chunk,
    size_t box_H,
    size_t box_S,
    size_t tile_row_bytes,
    size_t tile_bytes,
    int tile_bytes_i32,
    uint32_t& recv_iter) {
    if constexpr (kInUse1D) {
        (void)in_tmap;
        (void)num_h_tiles;
        (void)H_chunk;
        (void)box_H;
        (void)tile_bytes_i32;
        const uint8_t* src_peer = in_ptr + static_cast<size_t>(my_rank) * S_chunk * tile_row_bytes;
        for (size_t k = 0; k < nt; ++k) {
            const size_t ti = t0 + k;
            const size_t s_off = ti * box_S;
            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
            const int step = static_cast<int>(valid_s * tile_row_bytes);
            pace_jit::tma_ring_load_chunk<kStages>(
                recv_meta, recv_smem, kChunkBytes, src_peer + ti * tile_bytes,
                step, recv_iter++, true);
        }
    } else {
        (void)in_ptr;
        (void)tile_row_bytes;
        (void)tile_bytes;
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
    const uint8_t* in_ptr,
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
    size_t tile_bytes,
    int tile_bytes_i32) {
    if (sm_tiles == 0) return;

    auto issue_load = [&](size_t idx) {
        const size_t ti = tile_start + idx;
        const uint32_t stage = static_cast<uint32_t>(idx & 1u);
        void* smem_slot = self_smem + static_cast<size_t>(stage) * kChunkBytes;
        if constexpr (kInUse1D) {
            const size_t s_off = ti * box_S;
            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
            const int step = static_cast<int>(valid_s * tile_row_bytes);
            const uint8_t* src = in_ptr + static_cast<size_t>(my_rank) * S_chunk * tile_row_bytes + ti * tile_bytes;
            mbarrier_arrive_and_expect_tx(&self_full[stage], step);
            tma_load_1d(smem_slot, src, &self_full[stage], step, true);
        } else {
            (void)in_ptr;
            (void)tile_bytes;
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
            mbarrier_arrive_and_expect_tx(&self_full[stage], tile_bytes_i32);
            tma_load_3d(smem_slot, &in_tmap, &self_full[stage], 0, c1, c2, true);
        }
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
    __shared__ int s_gin_lock_2w[2];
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
    (void)s_gin_lock_2w;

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
        return static_cast<uint32_t>(PACE_SG_GIN_SIG_BASE) + static_cast<uint32_t>(sm_id * kNumNodes + node_id);
    };
    auto rdma_ready_sig_r_index = [&](int src_node) -> uint32_t {
        return static_cast<uint32_t>(PACE_SG_GIN_SIG_BASE) + static_cast<uint32_t>(sm_id * kNumNodes + src_node);
    };
    auto rdma_picked_sig_w_index = [&]() -> uint32_t {
        return static_cast<uint32_t>(PACE_SG_GIN_SIG_BASE) + static_cast<uint32_t>(num_sms * kNumNodes + sm_id * kNumNodes + node_id);
    };
    auto rdma_picked_sig_r_index = [&](int dst_node) -> uint32_t {
        return static_cast<uint32_t>(PACE_SG_GIN_SIG_BASE) + static_cast<uint32_t>(num_sms * kNumNodes + sm_id * kNumNodes + dst_node);
    };

    auto peer_send_st_ptr = [&](int dst_node, size_t slot, int dst_local, size_t sub_stride = 0) -> uint8_t* {
        const size_t stride = (sub_stride > 0) ? sub_stride : eff_slot_bytes;
        return reinterpret_cast<uint8_t*>(p2p_ptrs[dst_local]) +
               ((static_cast<size_t>(sm_id) * kNumNodes + dst_node) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes +
               static_cast<size_t>(local_rank) * stride;
    };
    auto my_send_ld_ptr = [&](size_t slot, int src_local, size_t sub_stride = 0) -> const uint8_t* {
        const size_t stride = (sub_stride > 0) ? sub_stride : eff_slot_bytes;
        return reinterpret_cast<const uint8_t*>(gin_win_ptr) +
               ((static_cast<size_t>(sm_id) * kNumNodes + node_id) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes +
               static_cast<size_t>(src_local) * stride;
    };
    auto my_recv_ptr = [&](int src_node, int src_local, size_t slot, size_t sub_stride = 0) -> const uint8_t* {
        const size_t stride = (sub_stride > 0) ? sub_stride : eff_slot_bytes;
        const size_t send_area = static_cast<size_t>(num_sms) * kNumRanks * R * slot_bytes;
        return reinterpret_cast<const uint8_t*>(gin_win_ptr) + send_area +
               ((static_cast<size_t>(sm_id) * kNumNodes + src_node) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes +
               static_cast<size_t>(src_local) * stride;
    };
    auto rdma_send_offset = [&](int dst_node, size_t slot) -> uint64_t {
        return ((static_cast<size_t>(sm_id) * kNumNodes + dst_node) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes;
    };
    auto rdma_recv_offset = [&](int src_node, size_t slot) -> uint64_t {
        const size_t send_area = static_cast<size_t>(num_sms) * kNumRanks * R * slot_bytes;
        return send_area + ((static_cast<size_t>(sm_id) * kNumNodes + src_node) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes;
    };

    auto get_send_meta = [&](int p) -> pace_jit::TmaRingMeta<kSendStages>& {
        return *reinterpret_cast<pace_jit::TmaRingMeta<kSendStages>*>(
            dyn_smem + static_cast<size_t>(p) * kSendMetaStride);
    };
    auto get_recv_meta = [&](int p) -> pace_jit::TmaRingMeta<kStages>& {
        return *reinterpret_cast<pace_jit::TmaRingMeta<kStages>*>(
            dyn_smem + kRecvMetaOff + static_cast<size_t>(p) * kRecvMetaStride);
    };
    auto get_recv_peer_ring = [&](int p) -> volatile int* {
        return reinterpret_cast<volatile int*>(dyn_smem + kPeerRingOff) + static_cast<size_t>(p) * kStages;
    };
    auto get_send_smem = [&](int p) -> uint8_t* {
        return dyn_smem + kMetaPadBytes + static_cast<size_t>(p) * kSendPipeBytes;
    };
    auto get_recv_smem = [&](int p) -> uint8_t* {
        return dyn_smem + kMetaPadBytes + kTotalSendSmemBytes + static_cast<size_t>(p) * kRecvPipeBytes;
    };
    auto& send_meta = get_send_meta(0);
    auto& recv_meta = get_recv_meta(0);
    volatile int* recv_peer_ring = get_recv_peer_ring(0);
    uint64_t* self_full = reinterpret_cast<uint64_t*>(dyn_smem + kSelfMbarOff);
    uint64_t* ack_prog = reinterpret_cast<uint64_t*>(dyn_smem + kAckProgOff);
    uint32_t* recv_ack_pending = reinterpret_cast<uint32_t*>(dyn_smem + kRecvAckOff);
    pace_sg::SgGinTxQueue* gin_tx_q = reinterpret_cast<pace_sg::SgGinTxQueue*>(dyn_smem + kGinTxQOff);
    pace_sg::SgGinRxQueue* gin_rx_q = reinterpret_cast<pace_sg::SgGinRxQueue*>(dyn_smem + kGinRxQOff);
    (void)recv_peer_ring;
    (void)self_full;
    (void)ack_prog;
    (void)recv_ack_pending;
    (void)gin_tx_q;
    (void)gin_rx_q;

    uint8_t* send_smem = get_send_smem(0);
    uint8_t* recv_smem = get_recv_smem(0);
    uint8_t* self_smem = dyn_smem + kMetaPadBytes + kTotalSendSmemBytes + kTotalRecvSmemBytes;
    (void)self_smem;

    if (threadIdx.x == 0) {
        #pragma unroll
        for (int p = 0; p < kNumPipes; ++p) {
            pace_jit::tma_ring_init(get_send_meta(p));
            pace_jit::tma_ring_init(get_recv_meta(p));
        }
        if constexpr (kSelfWarp) {
            mbarrier_init(&self_full[0], 1);
            mbarrier_init(&self_full[1], 1);
            fence_barrier_init();
        }
        if constexpr (kGinPostWarp) {
            gin_tx_q->head = 0u;
            gin_tx_q->tail = 0u;
            gin_rx_q->head = 0u;
            gin_rx_q->tail = 0u;
        }
        s_gin_lock = 0;
        s_gin_lock_2w[0] = 0;
        s_gin_lock_2w[1] = 0;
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
    const size_t lead_tiles_raw = (kRdmaLeadBytes > 0) ? ceil_div(kRdmaLeadBytes, tile_bytes) : 0;
    const bool has_lead = (kNumNodes > 1 && kNlr == 1 && !kRdmaPeerShard) &&
                          (lead_tiles_raw > 0) &&
                          (lead_tiles_raw < tiles_per_slot) &&
                          (sm_tiles > lead_tiles_raw);
    const int seg_batch = (sm_tiles == 0)
        ? 0
        : (has_lead
               ? (1 + static_cast<int>(ceil_div(sm_tiles - lead_tiles_raw, tiles_per_slot)))
               : static_cast<int>(ceil_div(sm_tiles, tiles_per_slot)));
    auto get_slot_tiles = [&](int slot_idx, size_t& t0_out, size_t& nt_out) {
        if (has_lead) {
            if (slot_idx == 0) {
                t0_out = tile_start;
                nt_out = lead_tiles_raw;
            } else {
                t0_out = tile_start + lead_tiles_raw + static_cast<size_t>(slot_idx - 1) * tiles_per_slot;
                const size_t rem = tile_end - t0_out;
                nt_out = (tiles_per_slot < rem) ? tiles_per_slot : rem;
            }
        } else {
            t0_out = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
            const size_t rem = tile_end - t0_out;
            nt_out = (tiles_per_slot < rem) ? tiles_per_slot : rem;
        }
    };
    (void)get_slot_tiles;
    const int tile_bytes_i32 = static_cast<int>(tile_bytes);

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    if (kV8Self && warp_id >= kV8SelfBaseWarp) {
        if constexpr (kV8Self) {
            const int self_tid = static_cast<int>(threadIdx.x) - kBaseThreads;
            if constexpr (kV8SelfDelay) {
                if (seg_batch > 0 && lane_id == 0) {
                    while (*reinterpret_cast<volatile int*>(&s_rdma_started) == 0) {
                        __nanosleep(32);
                    }
                }
                __syncwarp();
            }
            const size_t total_sh = S_chunk * H_chunk;
            size_t sh_start = 0, sh_end = 0;
            get_work_range(total_sh, static_cast<int>(num_sms), static_cast<int>(sm_id), sh_start, sh_end);
            const size_t sm_units = sh_end - sh_start;
            if (sm_units > 0) {
                pace_sg::sg_v8_self_copy_safe<kInMode, kScatterDim, kNumRanks, 4, 128, true>(
                    self_tid, out_ptr, in_ptr, rank,
                    sh_start, sm_units, total_sh, S_chunk, H_chunk,
                    in_D_bytes, in_stride_s, in_stride_h);
            }
        }
    } else if constexpr (kNumNodes == 1 && kNlr == 1) {
        // Regime A: Single-rank trivial self-copy (reuses recv_meta/recv_smem on warps 2 & 3)
        if (warp_id == 2 && lane_id == 0) {
            uint32_t recv_iter = 0;
            emit_self_load_tiles(recv_meta, recv_smem, in_tmap, in_ptr, rank, tile_start, sm_tiles,
                                 num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32, recv_iter);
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
        if constexpr (kTma2W) {
            if (warp_id == 0 || warp_id == 2) {
                if (lane_id == 0) {
                    const int w = warp_id >> 1;
                    auto& smeta = get_send_meta(w);
                    uint8_t* ssmem = get_send_smem(w);
                    uint32_t send_iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        for (int p = w; p < kNlr - 1; p += 2) {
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
                                pace_jit::tma_ring_load_3d<kSendStages>(
                                    smeta, ssmem, kSendChunkBytes, &in_tmap,
                                    0, c1, c2, tile_bytes_i32, send_iter++);
                            }
                        }
                    }
                }
            } else if (warp_id == 1 || warp_id == 3) {
                const int w = warp_id >> 1;
                auto& smeta = get_send_meta(w);
                uint8_t* ssmem = get_send_smem(w);
                const int my_peers = (kNlr - 1 - w + 1) / 2;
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
                        const int batch_sz = select_signal_batch_n(my_peers, seg_batch, nt);
                        for (int b_start = 0; b_start < my_peers; b_start += batch_sz) {
                            const int b_end = (b_start + batch_sz < my_peers) ? (b_start + batch_sz) : my_peers;
                            const size_t total_batch_tiles = static_cast<size_t>(b_end - b_start) * nt;
                            const size_t first_phase = (static_cast<size_t>(kStoreDepth) < total_batch_tiles)
                                ? static_cast<size_t>(kStoreDepth)
                                : total_batch_tiles;
                            if (has_pending && gslot >= static_cast<size_t>(R)) {
                                int need_early_flush = 0;
                                if (lane_id == 0) {
                                    const uint64_t want = gslot + 1 - static_cast<size_t>(R);
                                    for (int pl = b_start; pl < b_end; ++pl) {
                                        const int dst_peer = pick_nvl_dst(w + 2 * pl);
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
                                    for (int pl = pend_start + lane_id; pl < pend_end; pl += 32) {
                                        const int dst_peer = pick_nvl_dst(w + 2 * pl);
                                        st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), pend_gslot + 1);
                                    }
                                    __syncwarp();
                                    has_pending = false;
                                }
                            }
                            if (lane_id == 0) {
                                if (gslot >= static_cast<size_t>(R)) {
                                    for (int pl = b_start; pl < b_end; ++pl) {
                                        const int dst_peer = pick_nvl_dst(w + 2 * pl);
                                        wait_sig_geq(c1_picked_ld_ptr(0, dst_peer), gslot + 1 - static_cast<size_t>(R),
                                                     rank, sm_id, dst_peer, "c1_picked_2w");
                                    }
                                }
                                for (size_t idx = 0; idx < first_phase; ++idx) {
                                    const int pl = b_start + static_cast<int>(idx / nt);
                                    const size_t k = idx - static_cast<size_t>(pl - b_start) * nt;
                                    const int dst_peer = pick_nvl_dst(w + 2 * pl);
                                    uint8_t* dst_base = peer_send_st_ptr(0, gslot, dst_peer);
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                        smeta, ssmem, kSendChunkBytes, dst_base + k * tile_bytes, step,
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
                                for (int pl = pend_start + lane_id; pl < pend_end; pl += 32) {
                                    const int dst_peer = pick_nvl_dst(w + 2 * pl);
                                    st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), pend_gslot + 1);
                                }
                                __syncwarp();
                                has_pending = false;
                            }
                            if (lane_id == 0) {
                                for (size_t idx = first_phase; idx < total_batch_tiles; ++idx) {
                                    const int pl = b_start + static_cast<int>(idx / nt);
                                    const size_t k = idx - static_cast<size_t>(pl - b_start) * nt;
                                    const int dst_peer = pick_nvl_dst(w + 2 * pl);
                                    uint8_t* dst_base = peer_send_st_ptr(0, gslot, dst_peer);
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                        smeta, ssmem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                        send_iter, send_iter, kStageEvictFirst);
                                    ++send_iter;
                                }
                                if constexpr (!kExternalSelf && kDeferSelf == 1) {
                                    if (w == 0 && slot_idx == 0 && b_start == 0) {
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
                        for (int pl = pend_start + lane_id; pl < pend_end; pl += 32) {
                            const int dst_peer = pick_nvl_dst(w + 2 * pl);
                            st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), pend_gslot + 1);
                        }
                        __syncwarp();
                    }
                    if (lane_id == 0) {
                        drain_recv_store_ring<kSendStages, kSendStoreDepth>(smeta, send_iter);
                    }
                } else {
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        const int batch_sz = select_signal_batch_n(my_peers, seg_batch, nt);
                        for (int b_start = 0; b_start < my_peers; b_start += batch_sz) {
                            const int b_end = (b_start + batch_sz < my_peers) ? (b_start + batch_sz) : my_peers;
                            if (lane_id == 0) {
                                if (gslot >= static_cast<size_t>(R)) {
                                    for (int pl = b_start; pl < b_end; ++pl) {
                                        const int dst_peer = pick_nvl_dst(w + 2 * pl);
                                        wait_sig_geq(c1_picked_ld_ptr(0, dst_peer), gslot + 1 - static_cast<size_t>(R),
                                                     rank, sm_id, dst_peer, "c1_picked_2w");
                                    }
                                }
                                const uint32_t batch_base_iter = send_iter;
                                uint32_t batch_local_iter = 0;
                                for (int pl = b_start; pl < b_end; ++pl) {
                                    const int dst_peer = pick_nvl_dst(w + 2 * pl);
                                    uint8_t* dst_base = peer_send_st_ptr(0, gslot, dst_peer);
                                    for (size_t k = 0; k < nt; ++k) {
                                        const size_t ti = t0 + k;
                                        const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                        const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                        const int step = static_cast<int>(valid_s * tile_row_bytes);
                                        pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                            smeta, ssmem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                            send_iter++, batch_local_iter++, kStageEvictFirst);
                                    }
                                }
                                drain_store_ring_and_fence<kSendStages, kSendStoreDepth>(smeta, batch_base_iter, batch_local_iter);
                                fence_release_sys();
                            }
                            __syncwarp();
                            for (int pl = b_start + lane_id; pl < b_end; pl += 32) {
                                const int dst_peer = pick_nvl_dst(w + 2 * pl);
                                st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), gslot + 1);
                            }
                            __syncwarp();
                            if constexpr (!kExternalSelf && kDeferSelf == 1) {
                                if (w == 0 && slot_idx == 0 && b_start == 0 && lane_id == 0) {
                                    __threadfence_block();
                                    *reinterpret_cast<volatile int*>(&s_rdma_started) = 1;
                                }
                            }
                        }
                    }
                }
                if constexpr (!kNoExitAck) {
                    if (seg_batch > 0 && lane_id == 0) {
                        const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                        for (int p = w; p < kNlr - 1; p += 2) {
                            const int dst_peer = pick_nvl_dst(p);
                            wait_sig_geq(c1_picked_ld_ptr(0, dst_peer), end_slot,
                                         rank, sm_id, dst_peer, "c1_picked_exit");
                        }
                    }
                }
            } else if (warp_id == 4 || warp_id == 6) {
                if (lane_id == 0) {
                    const int w = (warp_id - 4) >> 1;
                    auto& rmeta = get_recv_meta(w);
                    uint8_t* rsmem = get_recv_smem(w);
                    volatile int* rpring = get_recv_peer_ring(w);
                    const int my_peers = (kNlr - 1 - w + 1) / 2;
                    uint32_t my_peer_mask = 0u;
                    if constexpr (kNlr <= 32) {
                        for (int p = w; p < kNlr - 1; p += 2) {
                            my_peer_mask |= (1u << pick_nvl_src(p));
                        }
                    }
                    uint32_t recv_iter = 0;
                    int p_cur = pick_nvl_src(w);
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        if constexpr (!kExternalSelf && kDeferSelf == 1) {
                            if (w == 0 && slot_idx == 0) {
                                while (*reinterpret_cast<volatile int*>(&s_rdma_started) == 0) {}
                            }
                        }
                        if constexpr (!kExternalSelf && kDeferSelf != 2) {
                            if (w == 0) {
                                emit_self_load_tiles(rmeta, rsmem, in_tmap, in_ptr, local_rank, t0, nt,
                                                     num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32, recv_iter);
                            }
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
                                mbarrier_wait_parity(&rmeta.empty[stage], phase);
                                rpring[stage] = src_peer;
                                void* smem_slot = rsmem + static_cast<size_t>(stage) * kChunkBytes;
                                mbarrier_arrive_and_expect_tx(&rmeta.full[stage], step);
                                tma_load_1d(smem_slot, src_base + k * tile_bytes, &rmeta.full[stage], step, true);
                                ++recv_iter;
                            }
                        };
                        if constexpr (!kOooRecv) {
                            (void)p_cur;
                            (void)my_peer_mask;
                            for (int p = w; p < kNlr - 1; p += 2) {
                                const int src_peer = pick_nvl_src(p);
                                wait_sig_geq(c2_got_ld_ptr(0, src_peer), gslot + 1,
                                             rank, sm_id, src_peer, "c2_got_2w");
                                drain_nvl_peer(src_peer);
                            }
                        } else if constexpr (kNlr <= 32) {
                            uint32_t pending_mask = my_peer_mask;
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
                                    printf("[rank %d sm %u] sg_tma3d 2w c2_got stuck w=%d slot=%d gslot=%lu pend=0x%x\n",
                                           rank, sm_id, w, slot_idx, static_cast<unsigned long>(gslot), pending_mask);
                                    __trap();
                                }
                            }
                        } else {
                            (void)p_cur;
                            (void)my_peer_mask;
                            pace_sg::SgBitset<kNlrWords> done_bits;
                            done_bits.clear();
                            int done_cnt = 0;
                            auto bt = clock64();
                            while (done_cnt < my_peers) {
                                bool progressed = false;
                                for (int p = w; p < kNlr - 1; p += 2) {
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
                                    printf("[rank %d sm %u] sg_tma3d 2w c2_got stuck w=%d slot=%d gslot=%lu done=%d/%d\n",
                                           rank, sm_id, w, slot_idx, static_cast<unsigned long>(gslot), done_cnt, my_peers);
                                    __trap();
                                }
                            }
                        }
                        if constexpr (!kExternalSelf && kDeferSelf == 2) {
                            if (w == 0) {
                                emit_self_load_tiles(rmeta, rsmem, in_tmap, in_ptr, local_rank, t0, nt,
                                                     num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32, recv_iter);
                            }
                        }
                    }
                }
            } else if (warp_id == 5 || warp_id == 7) {
                const int w = (warp_id - 4) >> 1;
                auto& rmeta = get_recv_meta(w);
                uint8_t* rsmem = get_recv_smem(w);
                volatile int* rpring = get_recv_peer_ring(w);
                const int my_peers = (kNlr - 1 - w + 1) / 2;
                uint32_t recv_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    if (lane_id == 0) {
                        if constexpr (!kExternalSelf && kDeferSelf != 2) {
                            if (w == 0) {
                                emit_self_store_tiles(rmeta, rsmem, out_tmap, out_ptr, local_rank, t0, nt,
                                                      num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                            }
                        }
                        for (int pl = 0; pl < my_peers; ++pl) {
                            int src_peer = 0;
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                                const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                                const size_t s_off = s_tile * box_S;
                                const size_t h_off = h_tile * box_H;
                                const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&rmeta.full[stage], phase);
                                if (k == 0) {
                                    src_peer = rpring[stage];
                                }
                                const void* smem_slot = rsmem + static_cast<size_t>(stage) * kChunkBytes;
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
                                    mbarrier_arrive(&rmeta.empty[done_stage]);
                                }
                                ++recv_iter;
                            }
                        }
                        fence_release_sys();
                    }
                    __syncwarp();
                    for (int pl = lane_id; pl < my_peers; pl += 32) {
                        const int ack_peer = pick_nvl_src(w + 2 * pl);
                        st_relaxed_sys_global(c2_ack_st_ptr(0, ack_peer), gslot + 1);
                    }
                    __syncwarp();
                    if constexpr (!kExternalSelf && kDeferSelf == 2) {
                        if (w == 0 && lane_id == 0) {
                            emit_self_store_tiles(rmeta, rsmem, out_tmap, out_ptr, local_rank, t0, nt,
                                                  num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                        }
                    }
                }
                if (lane_id == 0) {
                    drain_recv_store_ring<kStages, kStoreDepth>(rmeta, recv_iter);
                }
            } else if (warp_id == kSelfWarpId) {
                if constexpr (kSelfWarp) {
                    if (lane_id == 0) {
                        emit_self_copy_concurrent(
                            self_full, self_smem, in_tmap, in_ptr, out_tmap, out_ptr, local_rank,
                            tile_start, sm_tiles, num_h_tiles, S_chunk, H_chunk,
                            box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32);
                    }
                }
            }
        } else if (warp_id == 0) {
            if (lane_id == 0) {
                uint32_t send_iter = 0;
                const size_t peer_bytes = S_chunk * tile_row_bytes;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    if constexpr (kInUse1D) {
                        const size_t last_s_off = (t0 + nt - 1) * box_S;
                        const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                        const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;
                        const size_t n_chunks = (valid_slot_bytes + static_cast<size_t>(kSendChunkBytes) - 1) /
                                                static_cast<size_t>(kSendChunkBytes);
                        const size_t slot_in_off = t0 * tile_bytes;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int dst_peer = pick_nvl_dst(p);
                            const uint8_t* src_slot = in_ptr + static_cast<size_t>(dst_peer) * peer_bytes + slot_in_off;
                            for (size_t c = 0; c < n_chunks; ++c) {
                                const size_t off = c * static_cast<size_t>(kSendChunkBytes);
                                const size_t rem = valid_slot_bytes - off;
                                const int step = static_cast<int>(
                                    (static_cast<size_t>(kSendChunkBytes) < rem)
                                        ? static_cast<size_t>(kSendChunkBytes)
                                        : rem);
                                pace_jit::tma_ring_load_chunk<kSendStages>(
                                    send_meta, send_smem, kSendChunkBytes, src_slot + off,
                                    step, send_iter++, true);
                            }
                        }
                    } else {
                        (void)peer_bytes;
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
                                pace_jit::tma_ring_load_3d<kSendStages>(
                                    send_meta, send_smem, kSendChunkBytes, &in_tmap,
                                    0, c1, c2, tile_bytes_i32, send_iter++);
                            }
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
                    const size_t last_s_off = (t0 + nt - 1) * box_S;
                    const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                    const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;
                    const size_t n_unit = kInUse1D
                        ? ((valid_slot_bytes + static_cast<size_t>(kSendChunkBytes) - 1) /
                           static_cast<size_t>(kSendChunkBytes))
                        : nt;
                    const int batch_sz = select_signal_batch(seg_batch, nt);
                    for (int b_start = 0; b_start < kNlr - 1; b_start += batch_sz) {
                        const int b_end = (b_start + batch_sz < kNlr - 1) ? (b_start + batch_sz) : (kNlr - 1);
                        const size_t total_batch_units = static_cast<size_t>(b_end - b_start) * n_unit;
                        const size_t first_phase = (static_cast<size_t>(kSendStoreDepth) < total_batch_units)
                            ? static_cast<size_t>(kSendStoreDepth)
                            : total_batch_units;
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
                                const int p = b_start + static_cast<int>(idx / n_unit);
                                const size_t k = idx - static_cast<size_t>(p - b_start) * n_unit;
                                const int dst_peer = pick_nvl_dst(p);
                                uint8_t* dst_base = peer_send_st_ptr(0, gslot, dst_peer);
                                if constexpr (kInUse1D) {
                                    const size_t off = k * static_cast<size_t>(kSendChunkBytes);
                                    const size_t rem = valid_slot_bytes - off;
                                    const int step = static_cast<int>(
                                        (static_cast<size_t>(kSendChunkBytes) < rem)
                                            ? static_cast<size_t>(kSendChunkBytes)
                                            : rem);
                                    pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                        send_meta, send_smem, kSendChunkBytes, dst_base + off, step,
                                        send_iter, send_iter, kStageEvictFirst);
                                } else {
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                        send_meta, send_smem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                        send_iter, send_iter, kStageEvictFirst);
                                }
                                ++send_iter;
                            }
                            if (has_pending) {
                                tma_store_wait_complete_n<kSendStoreDepth>(static_cast<int>(first_phase));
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
                            for (size_t idx = first_phase; idx < total_batch_units; ++idx) {
                                const int p = b_start + static_cast<int>(idx / n_unit);
                                const size_t k = idx - static_cast<size_t>(p - b_start) * n_unit;
                                const int dst_peer = pick_nvl_dst(p);
                                uint8_t* dst_base = peer_send_st_ptr(0, gslot, dst_peer);
                                if constexpr (kInUse1D) {
                                    const size_t off = k * static_cast<size_t>(kSendChunkBytes);
                                    const size_t rem = valid_slot_bytes - off;
                                    const int step = static_cast<int>(
                                        (static_cast<size_t>(kSendChunkBytes) < rem)
                                            ? static_cast<size_t>(kSendChunkBytes)
                                            : rem);
                                    pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                        send_meta, send_smem, kSendChunkBytes, dst_base + off, step,
                                        send_iter, send_iter, kStageEvictFirst);
                                } else {
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                        send_meta, send_smem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                        send_iter, send_iter, kStageEvictFirst);
                                }
                                ++send_iter;
                            }
                            if constexpr (!kExternalSelf && !kThreadRecv && kDeferSelf == 1) {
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
                    drain_recv_store_ring<kSendStages, kSendStoreDepth>(send_meta, send_iter);
                }
            } else {
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    const size_t last_s_off = (t0 + nt - 1) * box_S;
                    const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                    const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;
                    const size_t n_chunks = (valid_slot_bytes + static_cast<size_t>(kSendChunkBytes) - 1) /
                                            static_cast<size_t>(kSendChunkBytes);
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
                                if constexpr (kInUse1D) {
                                    for (size_t c = 0; c < n_chunks; ++c) {
                                        const size_t off = c * static_cast<size_t>(kSendChunkBytes);
                                        const size_t rem = valid_slot_bytes - off;
                                        const int step = static_cast<int>(
                                            (static_cast<size_t>(kSendChunkBytes) < rem)
                                                ? static_cast<size_t>(kSendChunkBytes)
                                                : rem);
                                        pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                            send_meta, send_smem, kSendChunkBytes, dst_base + off, step,
                                            send_iter++, batch_local_iter++, kStageEvictFirst);
                                    }
                                } else {
                                    (void)n_chunks;
                                    for (size_t k = 0; k < nt; ++k) {
                                        const size_t ti = t0 + k;
                                        const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                        const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                        const int step = static_cast<int>(valid_s * tile_row_bytes);
                                        pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                            send_meta, send_smem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                            send_iter++, batch_local_iter++, kStageEvictFirst);
                                    }
                                }
                            }
                            drain_store_ring_and_fence<kSendStages, kSendStoreDepth>(send_meta, batch_base_iter, batch_local_iter);
                            fence_release_sys();
                        }
                        __syncwarp();
                        for (int p = b_start + lane_id; p < b_end; p += 32) {
                            const int dst_peer = pick_nvl_dst(p);
                            st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), gslot + 1);
                        }
                        __syncwarp();
                        if constexpr (!kExternalSelf && !kThreadRecv && kDeferSelf == 1) {
                            if (slot_idx == 0 && b_start == 0 && lane_id == 0) {
                                __threadfence_block();
                                *reinterpret_cast<volatile int*>(&s_rdma_started) = 1;
                            }
                        }
                    }
                }
            }
            if constexpr (!kNoExitAck) {
                if (seg_batch > 0 && lane_id == 0) {
                    const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int dst_peer = pick_nvl_dst(p);
                        wait_sig_geq(c1_picked_ld_ptr(0, dst_peer), end_slot,
                                     rank, sm_id, dst_peer, "c1_picked_exit");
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
                    if constexpr (!kExternalSelf && kDeferSelf == 1) {
                        if (slot_idx == 0) {
                            while (*reinterpret_cast<volatile int*>(&s_rdma_started) == 0) {}
                        }
                    }
                    if constexpr (!kExternalSelf && kDeferSelf != 2) {
                        emit_self_load_tiles(recv_meta, recv_smem, in_tmap, in_ptr, local_rank, t0, nt,
                                             num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32, recv_iter);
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
                            tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, true);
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
                    if constexpr (!kExternalSelf && kDeferSelf == 2) {
                        emit_self_load_tiles(recv_meta, recv_smem, in_tmap, in_ptr, local_rank, t0, nt,
                                             num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32, recv_iter);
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
                    if constexpr (!kExternalSelf && kDeferSelf != 2) {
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
                if constexpr (!kExternalSelf && kDeferSelf == 2) {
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
                        self_full, self_smem, in_tmap, in_ptr, out_tmap, out_ptr, local_rank,
                        tile_start, sm_tiles, num_h_tiles, S_chunk, H_chunk,
                        box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32);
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
                    emit_self_load_tiles(recv_meta, recv_smem, in_tmap, in_ptr, rank, tile_start, sm_tiles,
                                         num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, tile_bytes,
                                         tile_bytes_i32, recv_iter);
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
                const uint32_t sig_ready_w = static_cast<uint32_t>(PACE_SG_GIN_SIG_BASE) + remote_sm_id * kNumNodes + static_cast<uint32_t>(node_id);
                const uint32_t sig_ready_r = static_cast<uint32_t>(PACE_SG_GIN_SIG_BASE) + sm_id * kNumNodes + static_cast<uint32_t>(peer_node);
                const uint32_t sig_picked_w = static_cast<uint32_t>(PACE_SG_GIN_SIG_BASE) + num_sms * kNumNodes + remote_sm_id * kNumNodes + static_cast<uint32_t>(node_id);
                const uint32_t sig_picked_r = static_cast<uint32_t>(PACE_SG_GIN_SIG_BASE) + num_sms * kNumNodes + sm_id * kNumNodes + static_cast<uint32_t>(peer_node);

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
                                pace_jit::tma_ring_load_3d<kSendStages>(
                                    send_meta, send_smem, kSendChunkBytes, &in_tmap,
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
                                           cuda::thread_scope_system, cuda::thread_scope_system,
                                           kGinOptFlags);
                            } else {
                                gin_tx.put(world, peer_node, gin_win, shard_remote_recv_off(gslot_v),
                                           gin_win, shard_send_off(gslot_v),
                                           nbytes, ncclGin_SignalInc{sig_ready_w});
                            }
                            if constexpr (kGinSkipCredit) {
                                if ((gslot_v & static_cast<size_t>(255)) == static_cast<size_t>(255)) {
                                    gin_tx.flush(ncclCoopThread{});
                                }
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
                                    pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                        send_meta, send_smem, kSendChunkBytes, dst_base + k * tile_bytes, step,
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
                            drain_recv_store_ring<kSendStages, kSendStoreDepth>(send_meta, send_iter);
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
                                    pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                        send_meta, send_smem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                        send_iter++, slot_local_iter++, kStageEvictFirst);
                                }
                                drain_store_ring_and_fence<kSendStages, kSendStoreDepth, true>(send_meta, slot_base_iter, slot_local_iter);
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
                                tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, true);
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
                                            sg_gin_signal_opt(gin_rx, world, peer_node,
                                                              ncclGin_SignalAdd{sig_picked_w, static_cast<uint64_t>(cnt)});
                                            gin_unlock_opt(&s_gin_lock);
                                            ack_pending = 0u;
                                        } else {
                                            ack_pending = cnt;
                                        }
                                    } else {
                                        gin_lock_opt(&s_gin_lock);
                                        sg_gin_signal_opt(gin_rx, world, peer_node, ncclGin_SignalInc{sig_picked_w});
                                        gin_unlock_opt(&s_gin_lock);
                                    }
                                    if constexpr (kGinSkipCredit && kGinSplitCtx) {
                                        const size_t gslot_rx = gstart_id + static_cast<size_t>(slot_idx);
                                        if ((gslot_rx & static_cast<size_t>(255)) == static_cast<size_t>(255)) {
                                            gin_rx.flush(ncclCoopThread{});
                                        }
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
                if constexpr (kUseXorNodes) {
                    return node_id ^ pace_sg::sg_xor_node_delta<kNumNodes, kInterleavePeers>(n, sm_id);
                } else {
                    const int step = 1 + ((n + static_cast<int>(sm_id)) % kRemNodes);
                    return (node_id + step) % kNumNodes;
                }
            };
            auto pick_rdma_src = [&](int n) -> int {
                if constexpr (kUseXorNodes) {
                    return node_id ^ pace_sg::sg_xor_node_delta<kNumNodes, kInterleavePeers>(n, sm_id);
                } else {
                    const int step = 1 + ((n + static_cast<int>(sm_id)) % kRemNodes);
                    return (node_id + kNumNodes - step) % kNumNodes;
                }
            };

            if constexpr (kTma2W) {
                if (warp_id == 0 || warp_id == 2) {
                    if (lane_id == 0) {
                        const int w = warp_id >> 1;
                        auto& smeta = get_send_meta(w);
                        uint8_t* ssmem = get_send_smem(w);
                        uint32_t send_iter = 0;
                        for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                            size_t t0 = 0, nt = 0;
                            get_slot_tiles(slot_idx, t0, nt);
                            for (int n = w; n < kNumNodes - 1; n += 2) {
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
                                    pace_jit::tma_ring_load_3d<kSendStages>(
                                        smeta, ssmem, kSendChunkBytes, &in_tmap,
                                        0, c1, c2, tile_bytes_i32, send_iter++);
                                }
                            }
                        }
                    }
                } else if (warp_id == 1 || warp_id == 3) {
                    if (lane_id == 0) {
                        const int w = warp_id >> 1;
                        auto& smeta = get_send_meta(w);
                        uint8_t* ssmem = get_send_smem(w);
                        ncclGin gin_w = make_gin_pipe(dev_comm, sm_id, num_sms, w);
                        int* lock_w = kGinSplitCtx ? &s_gin_lock_2w[w] : &s_gin_lock_2w[0];
                        const int my_nodes = (kNumNodes - 1 - w + 1) / 2;
                        uint32_t send_iter = 0;
                        int slot0_puts_issued = 0;
                        (void)slot0_puts_issued;
                        uint32_t tx_flush_cnt_2w = 0u;
                        (void)tx_flush_cnt_2w;
                        auto issue_rdma_put_2w = [&](int target_node, size_t gslot_v, size_t nbytes) {
                            gin_lock_pipe(lock_w);
                            if constexpr (kGinOpt != 0) {
                                gin_w.put(world, target_node, gin_win, rdma_recv_offset(node_id, gslot_v),
                                          gin_win, rdma_send_offset(target_node, gslot_v),
                                          nbytes, ncclGin_SignalInc{rdma_ready_sig_w_index()},
                                          ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                          cuda::thread_scope_system, cuda::thread_scope_system,
                                          kGinOptFlags);
                            } else {
                                gin_w.put(world, target_node, gin_win, rdma_recv_offset(node_id, gslot_v),
                                          gin_win, rdma_send_offset(target_node, gslot_v),
                                          nbytes, ncclGin_SignalInc{rdma_ready_sig_w_index()});
                            }
                            if constexpr (kGinSkipCredit) {
                                if ((gslot_v & static_cast<size_t>(255)) == static_cast<size_t>(255)) {
                                    if (++tx_flush_cnt_2w == static_cast<uint32_t>(my_nodes)) {
                                        gin_w.flush(ncclCoopThread{});
                                        tx_flush_cnt_2w = 0u;
                                    }
                                }
                            }
                            gin_unlock_pipe(lock_w);
                            if constexpr ((!kExternalSelf && kDeferSelf == 1) || kV8SelfDelay) {
                                if (w == 0 && slot0_puts_issued < my_nodes) {
                                    ++slot0_puts_issued;
                                    if (slot0_puts_issued == my_nodes) {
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
                                size_t t0 = 0, nt = 0;
                                get_slot_tiles(slot_idx, t0, nt);
                                const size_t last_ti = t0 + nt - 1;
                                const size_t last_s_off = ((num_h_tiles == 1) ? last_ti : (last_ti / num_h_tiles)) * box_S;
                                const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                                const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;

                                for (int n = w; n < kNumNodes - 1; n += 2) {
                                    const int dst_node = pick_rdma_dst(n);
                                    if (gslot >= static_cast<size_t>(R)) {
                                        const uint64_t wait_val = gslot + 1 - static_cast<size_t>(R);
                                        if (has_pending && gin_w.readSignal(rdma_picked_sig_r_index(dst_node)) < wait_val) {
                                            tma_store_wait_complete<0>();
                                            tma_global_fence();
                                            fence_release_sys();
                                            issue_rdma_put_2w(pending_dst, pending_gslot, pending_bytes);
                                            has_pending = false;
                                        }
                                        LOOP_READ_GIN_SIGNAL_64GE(wait_val, gin_w.readSignal(rdma_picked_sig_r_index(dst_node)),
                                                                  dst_node, static_cast<int>(sm_id));
                                    }
                                    uint8_t* dst_base = reinterpret_cast<uint8_t*>(gin_win_ptr) + rdma_send_offset(dst_node, gslot);
                                    for (size_t k = 0; k < nt; ++k) {
                                        const size_t ti = t0 + k;
                                        const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                        const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                        const int step = static_cast<int>(valid_s * tile_row_bytes);
                                        pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                            smeta, ssmem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                            send_iter, send_iter, kStageEvictFirst);
                                        ++send_iter;
                                        if (has_pending && k == 0) {
                                            tma_store_wait_complete<1>();
                                            tma_global_fence();
                                            fence_release_sys();
                                            issue_rdma_put_2w(pending_dst, pending_gslot, pending_bytes);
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
                                issue_rdma_put_2w(pending_dst, pending_gslot, pending_bytes);
                            }
                            drain_recv_store_ring<kSendStages, kSendStoreDepth>(smeta, send_iter);
                        } else {
                            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                                size_t t0 = 0, nt = 0;
                                get_slot_tiles(slot_idx, t0, nt);
                                const size_t last_ti = t0 + nt - 1;
                                const size_t last_s_off = ((num_h_tiles == 1) ? last_ti : (last_ti / num_h_tiles)) * box_S;
                                const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                                const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;

                                for (int n = w; n < kNumNodes - 1; n += 2) {
                                    const int dst_node = pick_rdma_dst(n);
                                    if (gslot >= static_cast<size_t>(R)) {
                                        const uint64_t wait_val = gslot + 1 - static_cast<size_t>(R);
                                        LOOP_READ_GIN_SIGNAL_64GE(wait_val, gin_w.readSignal(rdma_picked_sig_r_index(dst_node)),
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
                                        pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                            smeta, ssmem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                            send_iter++, peer_local_iter++, kStageEvictFirst);
                                    }
                                    drain_store_ring_and_fence<kSendStages, kSendStoreDepth, true>(smeta, peer_base_iter, peer_local_iter);
                                    issue_rdma_put_2w(dst_node, gslot, valid_slot_bytes);
                                }
                            }
                        }
                        if constexpr (!kRdmaFastFlush || !kNoExitAck) {
                            if (seg_batch > 0) {
                                gin_lock_pipe(lock_w);
                                gin_w.flush(ncclCoopThread{});
                                gin_unlock_pipe(lock_w);
                            }
                        }
                        if constexpr (!kNoExitAck) {
                            if (seg_batch > 0) {
                                const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                                for (int n = w; n < kNumNodes - 1; n += 2) {
                                    const int dst_node = pick_rdma_dst(n);
                                    LOOP_READ_GIN_SIGNAL_64GE(end_slot, gin_w.readSignal(rdma_picked_sig_r_index(dst_node)),
                                                              dst_node, static_cast<int>(sm_id));
                                }
                            }
                        }
                    }
                } else if (warp_id == 4 || warp_id == 6) {
                    if (lane_id == 0) {
                        const int w = (warp_id - 4) >> 1;
                        auto& rmeta = get_recv_meta(w);
                        uint8_t* rsmem = get_recv_smem(w);
                        volatile int* rpring = get_recv_peer_ring(w);
                        ncclGin gin_w = make_gin_pipe(dev_comm, sm_id, num_sms, w);
                        const int my_nodes = (kNumNodes - 1 - w + 1) / 2;
                        uint32_t my_node_mask = 0u;
                        if constexpr (kNumNodes <= 32) {
                            for (int n = w; n < kNumNodes - 1; n += 2) {
                                my_node_mask |= (1u << pick_rdma_src(n));
                            }
                        }
                        uint32_t recv_iter = 0;
                        int p_cur = pick_rdma_src(w);
                        for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                            const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                            size_t t0 = 0, nt = 0;
                            get_slot_tiles(slot_idx, t0, nt);
                            if constexpr (!kExternalSelf && kDeferSelf == 1) {
                                if (w == 0 && slot_idx == 0) {
                                    while (*reinterpret_cast<volatile int*>(&s_rdma_started) == 0) {}
                                }
                            }
                            if constexpr (!kExternalSelf && kDeferSelf != 2) {
                                if (w == 0) {
                                    emit_self_load_tiles(rmeta, rsmem, in_tmap, in_ptr, rank, t0, nt,
                                                         num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32, recv_iter);
                                }
                            }
                            auto drain_rdma_node_2w = [&](int src_node) {
                                const uint8_t* src_base = my_recv_ptr(src_node, 0, gslot);
                                for (size_t k = 0; k < nt; ++k) {
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                    const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                    mbarrier_wait_parity(&rmeta.empty[stage], phase);
                                    rpring[stage] = src_node;
                                    void* smem_slot = rsmem + static_cast<size_t>(stage) * kChunkBytes;
                                    mbarrier_arrive_and_expect_tx(&rmeta.full[stage], step);
                                    tma_load_1d(smem_slot, src_base + k * tile_bytes, &rmeta.full[stage], step, true);
                                    ++recv_iter;
                                }
                            };
                            if constexpr (!kOooRecv) {
                                (void)p_cur;
                                (void)my_node_mask;
                                for (int n = w; n < kNumNodes - 1; n += 2) {
                                    const int src_node = pick_rdma_src(n);
                                    LOOP_READ_GIN_SIGNAL_64GE(gslot + 1, gin_w.readSignal(rdma_ready_sig_r_index(src_node)),
                                                              src_node, static_cast<int>(sm_id));
                                    drain_rdma_node_2w(src_node);
                                }
                            } else if constexpr (kNumNodes <= 32) {
                                uint32_t pending_mask = my_node_mask;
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
                                        if (gin_w.readSignal(rdma_ready_sig_r_index(src_node)) < gslot + 1) continue;
                                        pending_mask &= ~(1u << src_node);
                                        p_cur = (src_node + 1 < kNumNodes) ? (src_node + 1) : 0;
                                        progressed = true;
                                        drain_rdma_node_2w(src_node);
                                    }
                                    if (progressed) {
                                        bt = clock64();
                                    } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                        printf("[rank %d sm %u] sg_tma3d 2w rdma_ready stuck w=%d slot=%d gslot=%lu pend=0x%x\n",
                                               rank, sm_id, w, slot_idx, static_cast<unsigned long>(gslot), pending_mask);
                                        __trap();
                                    }
                                }
                            } else {
                                (void)p_cur;
                                (void)my_node_mask;
                                pace_sg::SgBitset<kNodeWords> done_bits;
                                done_bits.clear();
                                int done_cnt = 0;
                                auto bt = clock64();
                                while (done_cnt < my_nodes) {
                                    bool progressed = false;
                                    for (int n = w; n < kNumNodes - 1; n += 2) {
                                        const int src_node = pick_rdma_src(n);
                                        if (done_bits.test(src_node)) continue;
                                        if (gin_w.readSignal(rdma_ready_sig_r_index(src_node)) < gslot + 1) continue;
                                        done_bits.set(src_node);
                                        ++done_cnt;
                                        progressed = true;
                                        drain_rdma_node_2w(src_node);
                                    }
                                    if (progressed) {
                                        bt = clock64();
                                    } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                        printf("[rank %d sm %u] sg_tma3d 2w rdma_ready stuck w=%d slot=%d gslot=%lu done=%d/%d\n",
                                               rank, sm_id, w, slot_idx, static_cast<unsigned long>(gslot), done_cnt, my_nodes);
                                        __trap();
                                    }
                                }
                            }
                            if constexpr (!kExternalSelf && kDeferSelf == 2) {
                                if (w == 0) {
                                    emit_self_load_tiles(rmeta, rsmem, in_tmap, in_ptr, rank, t0, nt,
                                                         num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32, recv_iter);
                                }
                            }
                        }
                    }
                } else if (warp_id == 5 || warp_id == 7) {
                    if (lane_id == 0) {
                        const int w = (warp_id - 4) >> 1;
                        auto& rmeta = get_recv_meta(w);
                        uint8_t* rsmem = get_recv_smem(w);
                        volatile int* rpring = get_recv_peer_ring(w);
                        ncclGin gin_w = make_gin_pipe(dev_comm, sm_id, num_sms, w);
                        int* lock_w = kGinSplitCtx ? &s_gin_lock_2w[w] : &s_gin_lock_2w[0];
                        const int my_nodes = (kNumNodes - 1 - w + 1) / 2;
                        uint32_t recv_iter = 0;
                        const uint32_t eff_coalesce = (kRdmaAckCoalesce > 1)
                            ? static_cast<uint32_t>((kRdmaAckCoalesce < (R / 2)) ? kRdmaAckCoalesce : ((R / 2) > 1 ? (R / 2) : 1))
                            : 1u;
                        (void)eff_coalesce;
                        for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                            size_t t0 = 0, nt = 0;
                            get_slot_tiles(slot_idx, t0, nt);
                            if constexpr (!kExternalSelf && kDeferSelf != 2) {
                                if (w == 0) {
                                    emit_self_store_tiles(rmeta, rsmem, out_tmap, out_ptr, rank, t0, nt,
                                                          num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                                }
                            }
                            for (int nl = 0; nl < my_nodes; ++nl) {
                                int src_node = 0;
                                for (size_t k = 0; k < nt; ++k) {
                                    const size_t ti = t0 + k;
                                    const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                                    const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                                    const size_t s_off = s_tile * box_S;
                                    const size_t h_off = h_tile * box_H;
                                    const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                    const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                    mbarrier_wait_parity(&rmeta.full[stage], phase);
                                    if (k == 0) {
                                        src_node = rpring[stage];
                                    }
                                    if (k + 1 == nt) {
                                        if constexpr (kRdmaAckCoalesce > 1) {
                                            const uint32_t cnt = recv_ack_pending[src_node] + 1u;
                                            if (cnt >= eff_coalesce || (slot_idx + 1 == seg_batch)) {
                                                gin_lock_pipe(lock_w);
                                                sg_gin_signal_opt(gin_w, world, src_node,
                                                                  ncclGin_SignalAdd{rdma_picked_sig_w_index(), static_cast<uint64_t>(cnt)});
                                                gin_unlock_pipe(lock_w);
                                                recv_ack_pending[src_node] = 0u;
                                            } else {
                                                recv_ack_pending[src_node] = cnt;
                                            }
                                        } else {
                                            gin_lock_pipe(lock_w);
                                            sg_gin_signal_opt(gin_w, world, src_node, ncclGin_SignalInc{rdma_picked_sig_w_index()});
                                            gin_unlock_pipe(lock_w);
                                        }
                                    }
                                    const void* smem_slot = rsmem + static_cast<size_t>(stage) * kChunkBytes;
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
                                        mbarrier_arrive(&rmeta.empty[done_stage]);
                                    }
                                    ++recv_iter;
                                }
                            }
                            if constexpr (!kExternalSelf && kDeferSelf == 2) {
                                if (w == 0) {
                                    emit_self_store_tiles(rmeta, rsmem, out_tmap, out_ptr, rank, t0, nt,
                                                          num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                                }
                            }
                        }
                        drain_recv_store_ring<kStages, kStoreDepth>(rmeta, recv_iter);
                    }
                } else if (warp_id == kSelfWarpId) {
                    if constexpr (kSelfWarp) {
                        if (lane_id == 0) {
                            emit_self_copy_concurrent(
                                self_full, self_smem, in_tmap, in_ptr, out_tmap, out_ptr, rank,
                                tile_start, sm_tiles, num_h_tiles, S_chunk, H_chunk,
                                box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32);
                        }
                    }
                }
            } else if (warp_id == 0) {
                if (lane_id == 0) {
                    uint32_t send_iter = 0;
                    const size_t peer_bytes = S_chunk * tile_row_bytes;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        size_t t0 = 0, nt = 0;
                        get_slot_tiles(slot_idx, t0, nt);
                        if constexpr (kInUse1D) {
                            const size_t last_s_off = (t0 + nt - 1) * box_S;
                            const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                            const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;
                            const size_t n_chunks = (valid_slot_bytes + static_cast<size_t>(kSendChunkBytes) - 1) /
                                                    static_cast<size_t>(kSendChunkBytes);
                            const size_t slot_in_off = t0 * tile_bytes;
                            for (int n = 0; n < kNumNodes - 1; ++n) {
                                const int dst_node = pick_rdma_dst(n);
                                const uint8_t* src_slot = in_ptr + static_cast<size_t>(dst_node) * peer_bytes + slot_in_off;
                                for (size_t c = 0; c < n_chunks; ++c) {
                                    const size_t off = c * static_cast<size_t>(kSendChunkBytes);
                                    const size_t rem = valid_slot_bytes - off;
                                    const int step = static_cast<int>(
                                        (static_cast<size_t>(kSendChunkBytes) < rem)
                                            ? static_cast<size_t>(kSendChunkBytes)
                                            : rem);
                                    pace_jit::tma_ring_load_chunk<kSendStages>(
                                        send_meta, send_smem, kSendChunkBytes, src_slot + off,
                                        step, send_iter++, true);
                                }
                            }
                        } else {
                            (void)peer_bytes;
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
                                    pace_jit::tma_ring_load_3d<kSendStages>(
                                        send_meta, send_smem, kSendChunkBytes, &in_tmap,
                                        0, c1, c2, tile_bytes_i32, send_iter++);
                                }
                            }
                        }
                    }
                }
            } else if (warp_id == 1) {
                if (lane_id == 0) {
                    uint32_t send_iter = 0;
                    uint32_t tx_q_head = 0;
                    (void)tx_q_head;
                    int slot0_puts_issued = 0;
                    (void)slot0_puts_issued;
                    uint32_t tx_flush_cnt_1w = 0u;
                    (void)tx_flush_cnt_1w;
                    auto issue_rdma_put = [&](int target_node, size_t gslot_v, size_t nbytes) {
                        if constexpr (kGinPostWarp) {
                            pace_sg::sg_gin_tx_push(
                                gin_tx_q, tx_q_head, gslot_v, target_node, static_cast<uint32_t>(nbytes));
                        } else {
                            gin_lock_opt(&s_gin_lock);
                            if constexpr (kGinOpt != 0) {
                                gin_tx.put(world, target_node, gin_win, rdma_recv_offset(node_id, gslot_v),
                                           gin_win, rdma_send_offset(target_node, gslot_v),
                                           nbytes, ncclGin_SignalInc{rdma_ready_sig_w_index()},
                                           ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                           cuda::thread_scope_system, cuda::thread_scope_system,
                                           kGinOptFlags);
                            } else {
                                gin_tx.put(world, target_node, gin_win, rdma_recv_offset(node_id, gslot_v),
                                           gin_win, rdma_send_offset(target_node, gslot_v),
                                           nbytes, ncclGin_SignalInc{rdma_ready_sig_w_index()});
                            }
                            if constexpr (kGinSkipCredit) {
                                if ((gslot_v & static_cast<size_t>(255)) == static_cast<size_t>(255)) {
                                    if (++tx_flush_cnt_1w == static_cast<uint32_t>(kRemNodes)) {
                                        gin_tx.flush(ncclCoopThread{});
                                        tx_flush_cnt_1w = 0u;
                                    }
                                }
                            }
                            gin_unlock_opt(&s_gin_lock);
                        }
                        if constexpr ((!kExternalSelf && kDeferSelf == 1) || kV8SelfDelay) {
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
                            size_t t0 = 0, nt = 0;
                            get_slot_tiles(slot_idx, t0, nt);
                            const size_t last_ti = t0 + nt - 1;
                            const size_t last_s_off = ((num_h_tiles == 1) ? last_ti : (last_ti / num_h_tiles)) * box_S;
                            const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                            const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;
                            const size_t n_chunks = (valid_slot_bytes + static_cast<size_t>(kSendChunkBytes) - 1) /
                                                    static_cast<size_t>(kSendChunkBytes);

                            for (int n = 0; n < kNumNodes - 1; ++n) {
                                const int dst_node = pick_rdma_dst(n);
                                if (gslot >= static_cast<size_t>(R)) {
                                    const uint64_t wait_val = gslot + 1 - static_cast<size_t>(R);
                                    if (has_pending && gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)) < wait_val) {
                                        tma_store_wait_complete<0>();
                                        tma_global_fence();
                                        if constexpr (!kGinPostWarp) {
                                            fence_release_sys();
                                        }
                                        issue_rdma_put(pending_dst, pending_gslot, pending_bytes);
                                        has_pending = false;
                                    }
                                    LOOP_READ_GIN_SIGNAL_64GE(wait_val, gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)),
                                                              dst_node, static_cast<int>(sm_id));
                                }
                                uint8_t* dst_base = reinterpret_cast<uint8_t*>(gin_win_ptr) + rdma_send_offset(dst_node, gslot);
                                if constexpr (kInUse1D) {
                                    for (size_t c = 0; c < n_chunks; ++c) {
                                        const size_t off = c * static_cast<size_t>(kSendChunkBytes);
                                        const size_t rem = valid_slot_bytes - off;
                                        const int step = static_cast<int>(
                                            (static_cast<size_t>(kSendChunkBytes) < rem)
                                                ? static_cast<size_t>(kSendChunkBytes)
                                                : rem);
                                        pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                            send_meta, send_smem, kSendChunkBytes, dst_base + off, step,
                                            send_iter, send_iter, kStageEvictFirst);
                                        ++send_iter;
                                        if (has_pending && c == 0) {
                                            tma_store_wait_complete<1>();
                                            tma_global_fence();
                                            if constexpr (!kGinPostWarp) {
                                                fence_release_sys();
                                            }
                                            issue_rdma_put(pending_dst, pending_gslot, pending_bytes);
                                            has_pending = false;
                                        }
                                    }
                                } else {
                                    (void)n_chunks;
                                    for (size_t k = 0; k < nt; ++k) {
                                        const size_t ti = t0 + k;
                                        const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                        const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                        const int step = static_cast<int>(valid_s * tile_row_bytes);
                                        pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                            send_meta, send_smem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                            send_iter, send_iter, kStageEvictFirst);
                                        ++send_iter;
                                        if (has_pending && k == 0) {
                                            // Wait only for previous peer's stores to reach gmem while current peer's k=0 store is in flight.
                                            tma_store_wait_complete<1>();
                                            tma_global_fence();
                                            if constexpr (!kGinPostWarp) {
                                                fence_release_sys();
                                            }
                                            issue_rdma_put(pending_dst, pending_gslot, pending_bytes);
                                            has_pending = false;
                                        }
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
                            if constexpr (!kGinPostWarp) {
                                fence_release_sys();
                            }
                            issue_rdma_put(pending_dst, pending_gslot, pending_bytes);
                        }
                        drain_recv_store_ring<kSendStages, kSendStoreDepth>(send_meta, send_iter);
                    } else {
                        for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                            const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                            size_t t0 = 0, nt = 0;
                            get_slot_tiles(slot_idx, t0, nt);
                            const size_t last_ti = t0 + nt - 1;
                            const size_t last_s_off = ((num_h_tiles == 1) ? last_ti : (last_ti / num_h_tiles)) * box_S;
                            const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                            const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;
                            const size_t n_chunks = (valid_slot_bytes + static_cast<size_t>(kSendChunkBytes) - 1) /
                                                    static_cast<size_t>(kSendChunkBytes);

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
                                if constexpr (kInUse1D) {
                                    for (size_t c = 0; c < n_chunks; ++c) {
                                        const size_t off = c * static_cast<size_t>(kSendChunkBytes);
                                        const size_t rem = valid_slot_bytes - off;
                                        const int step = static_cast<int>(
                                            (static_cast<size_t>(kSendChunkBytes) < rem)
                                                ? static_cast<size_t>(kSendChunkBytes)
                                                : rem);
                                        pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                            send_meta, send_smem, kSendChunkBytes, dst_base + off, step,
                                            send_iter++, peer_local_iter++, kStageEvictFirst);
                                    }
                                } else {
                                    (void)n_chunks;
                                    for (size_t k = 0; k < nt; ++k) {
                                        const size_t ti = t0 + k;
                                        const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                        const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                        const int step = static_cast<int>(valid_s * tile_row_bytes);
                                        pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                            send_meta, send_smem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                            send_iter++, peer_local_iter++, kStageEvictFirst);
                                    }
                                }
                                drain_store_ring_and_fence<kSendStages, kSendStoreDepth, !kGinPostWarp>(send_meta, peer_base_iter, peer_local_iter);
                                issue_rdma_put(dst_node, gslot, valid_slot_bytes);
                            }
                        }
                    }
                    if constexpr (kGinPostWarp) {
                        pace_sg::sg_gin_tx_push(gin_tx_q, tx_q_head, 0ULL, -1, 0u);
                    } else {
                        if constexpr (!kRdmaFastFlush || !kNoExitAck) {
                            if (seg_batch > 0) {
                                gin_lock_opt(&s_gin_lock);
                                gin_tx.flush(ncclCoopThread{});
                                gin_unlock_opt(&s_gin_lock);
                            }
                        }
                        if constexpr (!kNoExitAck) {
                            if (seg_batch > 0) {
                                const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                                for (int n = 0; n < kNumNodes - 1; ++n) {
                                    const int dst_node = pick_rdma_dst(n);
                                    LOOP_READ_GIN_SIGNAL_64GE(end_slot, gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)),
                                                              dst_node, static_cast<int>(sm_id));
                                }
                            }
                        }
                    }
                    if (seg_batch > 0) {
                        // Advance local-HBM c1_done/c2_ack shadow counters so switching
                        // backends on the same SGComm stays consistent.
                        const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                        for (int N = 0; N < kNumNodes; ++N) {
                            st_na_global(c1_done_st_ptr(N, 0), end_slot);
                            st_na_global(c2_ack_st_ptr(N, 0), end_slot);
                        }
                    }
                }
            } else if (warp_id == 2) {
                if (lane_id == 0) {
                    uint32_t recv_iter = 0;
                    int p_cur = (node_id + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNodes))) % kNumNodes;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        size_t t0 = 0, nt = 0;
                        get_slot_tiles(slot_idx, t0, nt);
                        if constexpr (!kExternalSelf && kDeferSelf == 1) {
                            if (slot_idx == 0) {
                                while (*reinterpret_cast<volatile int*>(&s_rdma_started) == 0) {}
                            }
                        }
                        if constexpr (!kExternalSelf && kDeferSelf != 2) {
                            emit_self_load_tiles(recv_meta, recv_smem, in_tmap, in_ptr, rank, t0, nt,
                                                 num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes,
                                                 tile_bytes, tile_bytes_i32, recv_iter);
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
                                tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, true);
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
                        if constexpr (!kExternalSelf && kDeferSelf == 2) {
                            emit_self_load_tiles(recv_meta, recv_smem, in_tmap, in_ptr, rank, t0, nt,
                                                 num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes,
                                                 tile_bytes, tile_bytes_i32, recv_iter);
                        }
                    }
                }
            } else if (warp_id == 3) {
                if (lane_id == 0) {
                    uint32_t recv_iter = 0;
                    uint32_t rx_q_head = 0;
                    (void)rx_q_head;
                    const uint32_t eff_coalesce = (kRdmaAckCoalesce > 1)
                        ? static_cast<uint32_t>((kRdmaAckCoalesce < (R / 2)) ? kRdmaAckCoalesce : ((R / 2) > 1 ? (R / 2) : 1))
                        : 1u;
                    (void)eff_coalesce;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        size_t t0 = 0, nt = 0;
                        get_slot_tiles(slot_idx, t0, nt);
                        if constexpr (!kExternalSelf && kDeferSelf != 2) {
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
                                            if constexpr (kGinPostWarp) {
                                                pace_sg::sg_gin_rx_push(gin_rx_q, rx_q_head, src_node, cnt);
                                            } else {
                                                gin_lock_opt(&s_gin_lock);
                                                sg_gin_signal_opt(gin_rx, world, src_node,
                                                                  ncclGin_SignalAdd{rdma_picked_sig_w_index(), static_cast<uint64_t>(cnt)});
                                                gin_unlock_opt(&s_gin_lock);
                                            }
                                            recv_ack_pending[src_node] = 0u;
                                        } else {
                                            recv_ack_pending[src_node] = cnt;
                                        }
                                    } else {
                                        if constexpr (kGinPostWarp) {
                                            pace_sg::sg_gin_rx_push(gin_rx_q, rx_q_head, src_node, 1u);
                                        } else {
                                            gin_lock_opt(&s_gin_lock);
                                            sg_gin_signal_opt(gin_rx, world, src_node, ncclGin_SignalInc{rdma_picked_sig_w_index()});
                                            gin_unlock_opt(&s_gin_lock);
                                        }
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
                        if constexpr (!kExternalSelf && kDeferSelf == 2) {
                            emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, rank, t0, nt,
                                                  num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                        }
                        if constexpr (!kGinPostWarp && kGinSkipCredit && kGinSplitCtx) {
                            const size_t gslot_rx = gstart_id + static_cast<size_t>(slot_idx);
                            if ((gslot_rx & static_cast<size_t>(255)) == static_cast<size_t>(255)) {
                                gin_rx.flush(ncclCoopThread{});
                            }
                        }
                    }
                    if constexpr (kGinPostWarp) {
                        pace_sg::sg_gin_rx_push(gin_rx_q, rx_q_head, -1, 0u);
                    }
                    drain_recv_store_ring<kStages, kStoreDepth>(recv_meta, recv_iter);
                }
            } else if (kGinPostWarp && warp_id == 4) {
                if constexpr (kGinPostWarp) {
                    if (lane_id == 0) {
                        uint32_t tx_q_tail = 0;
                        uint32_t tx_flush_cnt = 0u;
                        (void)tx_flush_cnt;
                        while (true) {
                            const uint32_t head = pace_sg::sg_gin_tx_wait_avail(gin_tx_q, tx_q_tail);
                            const pace_sg::SgGinTxTask first_task = gin_tx_q->items[tx_q_tail & pace_sg::kSgGinQMask];
                            if (first_task.dst_node < 0) {
                                ++tx_q_tail;
                                pace_sg::sg_st_release_cta_u32(&gin_tx_q->tail, tx_q_tail);
                                break;
                            }
                            fence_release_sys();
                            bool hit_end = false;
                            while (tx_q_tail != head) {
                                const pace_sg::SgGinTxTask task = gin_tx_q->items[tx_q_tail & pace_sg::kSgGinQMask];
                                ++tx_q_tail;
                                pace_sg::sg_st_release_cta_u32(&gin_tx_q->tail, tx_q_tail);
                                if (task.dst_node < 0) {
                                    hit_end = true;
                                    break;
                                }
                                gin_lock_opt(&s_gin_lock);
                                if constexpr (kGinOpt != 0) {
                                    gin_tx.put(world, task.dst_node, gin_win, rdma_recv_offset(node_id, task.gslot),
                                               gin_win, rdma_send_offset(task.dst_node, task.gslot),
                                               static_cast<size_t>(task.nbytes), ncclGin_SignalInc{rdma_ready_sig_w_index()},
                                               ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                               cuda::thread_scope_system, cuda::thread_scope_system,
                                               kGinOptFlags);
                                } else {
                                    gin_tx.put(world, task.dst_node, gin_win, rdma_recv_offset(node_id, task.gslot),
                                               gin_win, rdma_send_offset(task.dst_node, task.gslot),
                                               static_cast<size_t>(task.nbytes), ncclGin_SignalInc{rdma_ready_sig_w_index()});
                                }
                                if constexpr (kGinSkipCredit) {
                                    if ((task.gslot & static_cast<uint64_t>(255)) == static_cast<uint64_t>(255)) {
                                        if (++tx_flush_cnt == static_cast<uint32_t>(kRemNodes)) {
                                            gin_tx.flush(ncclCoopThread{});
                                            tx_flush_cnt = 0u;
                                        }
                                    }
                                }
                                gin_unlock_opt(&s_gin_lock);
                            }
                            if (hit_end) break;
                        }
                        if constexpr (!kRdmaFastFlush || !kNoExitAck) {
                            if (seg_batch > 0) {
                                gin_lock_opt(&s_gin_lock);
                                gin_tx.flush(ncclCoopThread{});
                                gin_unlock_opt(&s_gin_lock);
                            }
                        }
                        if constexpr (!kNoExitAck) {
                            if (seg_batch > 0) {
                                const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                                for (int n = 0; n < kNumNodes - 1; ++n) {
                                    const int dst_node = pick_rdma_dst(n);
                                    LOOP_READ_GIN_SIGNAL_64GE(end_slot, gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)),
                                                              dst_node, static_cast<int>(sm_id));
                                }
                            }
                        }
                    }
                }
            } else if (kGinPostWarp && warp_id == 5) {
                if constexpr (kGinPostWarp) {
                    if (lane_id == 0) {
                        uint32_t rx_q_tail = 0;
                        uint32_t rx_ops = 0u;
                        (void)rx_ops;
                        while (true) {
                            const pace_sg::SgGinRxTask task = pace_sg::sg_gin_rx_pop(gin_rx_q, rx_q_tail);
                            if (task.src_node < 0) break;
                            gin_lock_opt(&s_gin_lock);
                            if (task.cnt == 1u) {
                                sg_gin_signal_opt(gin_rx, world, task.src_node, ncclGin_SignalInc{rdma_picked_sig_w_index()});
                            } else {
                                sg_gin_signal_opt(gin_rx, world, task.src_node,
                                                  ncclGin_SignalAdd{rdma_picked_sig_w_index(), static_cast<uint64_t>(task.cnt)});
                            }
                            if constexpr (kGinSkipCredit && kGinSplitCtx) {
                                if (++rx_ops >= 256u * static_cast<uint32_t>(kRemNodes)) {
                                    gin_rx.flush(ncclCoopThread{});
                                    rx_ops = 0u;
                                }
                            }
                            gin_unlock_opt(&s_gin_lock);
                        }
                        if constexpr (kGinSkipCredit && kGinSplitCtx) {
                            if (seg_batch > 0 && (((gstart_id + static_cast<size_t>(seg_batch)) >> 8) != (gstart_id >> 8))) {
                                gin_rx.flush(ncclCoopThread{});
                            }
                        }
                    }
                }
            } else if (warp_id == kSelfWarpId) {
                if constexpr (kSelfWarp) {
                    if (lane_id == 0) {
                        emit_self_copy_concurrent(
                            self_full, self_smem, in_tmap, in_ptr, out_tmap, out_ptr, rank,
                            tile_start, sm_tiles, num_h_tiles, S_chunk, H_chunk,
                            box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32);
                    }
                }
            }
        }
    } else {
        // Regime D: Hierarchical Multi-Node NVLink + RDMA 3D TMA (6 warps = 192T, +32T kGinPostWarp)
        ncclGin gin_tx = make_gin_tx(dev_comm, sm_id, num_sms);
        ncclGin gin_rx = make_gin_rx(dev_comm, sm_id, num_sms);
        ncclTeam world = ncclTeamWorld(dev_comm);
        auto compute_valid_sub_bytes = [&](size_t t0, size_t nt) -> size_t {
            const size_t last_ti = t0 + nt - 1;
            const size_t last_s_off = ((num_h_tiles == 1) ? last_ti : (last_ti / num_h_tiles)) * box_S;
            const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
            return (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;
        };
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
        auto pick_nvl_send_local = [&](int p) -> int {
            const int step = 1 + ((p + static_cast<int>(sm_id)) % kRemNlr);
            if constexpr (kUseXorNlr) {
                return local_rank ^ step;
            } else {
                return (local_rank + step) % kNlr;
            }
        };
        (void)pick_nvl_send_local;

        if constexpr (kTma2W) {
            if (warp_id == 0) {
                // Pipe 0 Send Load: Remote IB peers only (dst_node != node_id, all kNlr local rail peers)
                if (lane_id == 0) {
                    auto& smeta = get_send_meta(0);
                    uint8_t* ssmem = get_send_smem(0);
                    uint32_t send_iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        for (int n = 0; n < kNumNodes - 1; ++n) {
                            const int dst_node = (node_id + 1 + ((n + static_cast<int>(sm_id)) % kRemNodes)) % kNumNodes;
                            for (int p = 0; p < kNlr; ++p) {
                                const int dst_local = pick_local_peer(p);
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
                                    pace_jit::tma_ring_load_3d<kSendStages>(
                                        smeta, ssmem, kSendChunkBytes, &in_tmap,
                                        0, c1, c2, tile_bytes_i32, send_iter++);
                                }
                            }
                        }
                    }
                }
            } else if (warp_id == 1) {
                // Pipe 0 Send Store: Remote IB peers only -> writes peer_send_st_ptr(dst_node, gslot, dst_local)
                auto& smeta = get_send_meta(0);
                uint8_t* ssmem = get_send_smem(0);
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
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        const size_t valid_sub_bytes = compute_valid_sub_bytes(t0, nt);
                        for (int n = 0; n < kNumNodes - 1; ++n) {
                            const int dst_node = (node_id + 1 + ((n + static_cast<int>(sm_id)) % kRemNodes)) % kNumNodes;
                            for (int b_start = 0; b_start < kNlr; b_start += batch_sz) {
                                const int b_end = (b_start + batch_sz < kNlr) ? (b_start + batch_sz) : kNlr;
                                const size_t total_batch_tiles = static_cast<size_t>(b_end - b_start) * nt;
                                const size_t first_phase = (static_cast<size_t>(kStoreDepth) < total_batch_tiles)
                                    ? static_cast<size_t>(kStoreDepth)
                                    : total_batch_tiles;
                                if (has_pending && gslot >= static_cast<size_t>(R)) {
                                    int need_early_flush = 0;
                                    if (lane_id == 0) {
                                        const uint64_t want = gslot + 1 - static_cast<size_t>(R);
                                        for (int p = b_start; p < b_end; ++p) {
                                            const int dst_local = pick_local_peer(p);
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
                                        __syncwarp();
                                        for (int p = pend_b_start + lane_id; p < pend_b_end; p += 32) {
                                            const int dst_local = pick_local_peer(p);
                                            st_relaxed_sys_global(c1_done_st_ptr(pend_node, dst_local), pend_gslot + 1);
                                        }
                                        __syncwarp();
                                        has_pending = false;
                                    }
                                }
                                if (lane_id == 0) {
                                    if (gslot >= static_cast<size_t>(R)) {
                                        for (int p = b_start; p < b_end; ++p) {
                                            const int dst_local = pick_local_peer(p);
                                            wait_sig_geq(c1_picked_ld_ptr(dst_node, dst_local),
                                                         gslot + 1 - static_cast<size_t>(R),
                                                         rank, sm_id, dst_node * kNlr + dst_local, "c1_picked_ib2w");
                                        }
                                    }
                                    for (size_t idx = 0; idx < first_phase; ++idx) {
                                        const int p = b_start + static_cast<int>(idx / nt);
                                        const size_t k = idx - static_cast<size_t>(p - b_start) * nt;
                                        const int dst_local = pick_local_peer(p);
                                        uint8_t* dst_base = peer_send_st_ptr(dst_node, gslot, dst_local, valid_sub_bytes);
                                        const size_t ti = t0 + k;
                                        const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                        const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                        const int step = static_cast<int>(valid_s * tile_row_bytes);
                                        pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                            smeta, ssmem, kSendChunkBytes, dst_base + k * tile_bytes, step,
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
                                    for (int p = pend_b_start + lane_id; p < pend_b_end; p += 32) {
                                        const int dst_local = pick_local_peer(p);
                                        st_relaxed_sys_global(c1_done_st_ptr(pend_node, dst_local), pend_gslot + 1);
                                    }
                                    __syncwarp();
                                    has_pending = false;
                                }
                                if (lane_id == 0) {
                                    for (size_t idx = first_phase; idx < total_batch_tiles; ++idx) {
                                        const int p = b_start + static_cast<int>(idx / nt);
                                        const size_t k = idx - static_cast<size_t>(p - b_start) * nt;
                                        const int dst_local = pick_local_peer(p);
                                        uint8_t* dst_base = peer_send_st_ptr(dst_node, gslot, dst_local, valid_sub_bytes);
                                        const size_t ti = t0 + k;
                                        const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                        const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                        const int step = static_cast<int>(valid_s * tile_row_bytes);
                                        pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                            smeta, ssmem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                            send_iter, send_iter, kStageEvictFirst);
                                        ++send_iter;
                                    }
                                }
                                has_pending = true;
                                pend_node = dst_node;
                                pend_b_start = b_start;
                                pend_b_end = b_end;
                                pend_gslot = gslot;
                            }
                            if constexpr (!kExternalSelf && kDeferSelf == 1) {
                                if (slot_idx == 0 && n == 0 && lane_id == 0) {
                                    __threadfence_block();
                                    *reinterpret_cast<volatile int*>(&s_rdma_started) = 1;
                                }
                            }
                        }
                    }
                    if (has_pending) {
                        if (lane_id == 0) {
                            tma_store_wait_complete<0>();
                            tma_global_fence();
                            fence_release_sys();
                        }
                        __syncwarp();
                        for (int p = pend_b_start + lane_id; p < pend_b_end; p += 32) {
                            const int dst_local = pick_local_peer(p);
                            st_relaxed_sys_global(c1_done_st_ptr(pend_node, dst_local), pend_gslot + 1);
                        }
                        __syncwarp();
                    }
                    if (lane_id == 0) {
                        drain_recv_store_ring<kSendStages, kSendStoreDepth>(smeta, send_iter);
                    }
                } else {
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        const size_t valid_sub_bytes = compute_valid_sub_bytes(t0, nt);
                        for (int n = 0; n < kNumNodes - 1; ++n) {
                            const int dst_node = (node_id + 1 + ((n + static_cast<int>(sm_id)) % kRemNodes)) % kNumNodes;
                            for (int b_start = 0; b_start < kNlr; b_start += batch_sz) {
                                const int b_end = (b_start + batch_sz < kNlr) ? (b_start + batch_sz) : kNlr;
                                if (lane_id == 0) {
                                    if (gslot >= static_cast<size_t>(R)) {
                                        for (int p = b_start; p < b_end; ++p) {
                                            const int dst_local = pick_local_peer(p);
                                            wait_sig_geq(c1_picked_ld_ptr(dst_node, dst_local),
                                                         gslot + 1 - static_cast<size_t>(R),
                                                         rank, sm_id, dst_node * kNlr + dst_local, "c1_picked_ib2w");
                                        }
                                    }
                                    const uint32_t batch_base_iter = send_iter;
                                    uint32_t batch_local_iter = 0;
                                    for (int p = b_start; p < b_end; ++p) {
                                        const int dst_local = pick_local_peer(p);
                                        uint8_t* dst_base = peer_send_st_ptr(dst_node, gslot, dst_local, valid_sub_bytes);
                                        for (size_t k = 0; k < nt; ++k) {
                                            const size_t ti = t0 + k;
                                            const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                            const int step = static_cast<int>(valid_s * tile_row_bytes);
                                            pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                                smeta, ssmem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                                send_iter++, batch_local_iter++, kStageEvictFirst);
                                        }
                                    }
                                    drain_store_ring_and_fence<kSendStages, kSendStoreDepth>(smeta, batch_base_iter, batch_local_iter);
                                    fence_release_sys();
                                }
                                __syncwarp();
                                for (int p = b_start + lane_id; p < b_end; p += 32) {
                                    const int dst_local = pick_local_peer(p);
                                    st_relaxed_sys_global(c1_done_st_ptr(dst_node, dst_local), gslot + 1);
                                }
                                __syncwarp();
                            }
                            if constexpr (!kExternalSelf && kDeferSelf == 1) {
                                if (slot_idx == 0 && n == 0 && lane_id == 0) {
                                    __threadfence_block();
                                    *reinterpret_cast<volatile int*>(&s_rdma_started) = 1;
                                }
                            }
                        }
                    }
                }
            } else if (warp_id == 2) {
                // Pipe 1 Send Load: Local NVLink peers only (dst_node == node_id, dst_local != local_rank)
                if (lane_id == 0) {
                    auto& smeta = get_send_meta(1);
                    uint8_t* ssmem = get_send_smem(1);
                    uint32_t send_iter = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int dst_local = pick_nvl_send_local(p);
                            const int dst_rank = node_id * kNlr + dst_local;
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
                                pace_jit::tma_ring_load_3d<kSendStages>(
                                    smeta, ssmem, kSendChunkBytes, &in_tmap,
                                    0, c1, c2, tile_bytes_i32, send_iter++);
                            }
                        }
                    }
                }
            } else if (warp_id == 3) {
                // Pipe 1 Send Store: Local NVLink peers only -> writes peer_send_st_ptr(node_id, gslot, dst_local)
                auto& smeta = get_send_meta(1);
                uint8_t* ssmem = get_send_smem(1);
                uint32_t send_iter = 0;
                constexpr int kNvlPeers = kNlr - 1;
                if constexpr (kPipeSig) {
                    bool has_pending = false;
                    int pend_b_start = 0;
                    int pend_b_end = 0;
                    size_t pend_gslot = 0;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        const size_t valid_sub_bytes = compute_valid_sub_bytes(t0, nt);
                        const int batch_sz = select_signal_batch_n(kNvlPeers, seg_batch, nt);
                        for (int b_start = 0; b_start < kNvlPeers; b_start += batch_sz) {
                            const int b_end = (b_start + batch_sz < kNvlPeers) ? (b_start + batch_sz) : kNvlPeers;
                            const size_t total_batch_tiles = static_cast<size_t>(b_end - b_start) * nt;
                            const size_t first_phase = (static_cast<size_t>(kStoreDepth) < total_batch_tiles)
                                ? static_cast<size_t>(kStoreDepth)
                                : total_batch_tiles;
                            if (has_pending && gslot >= static_cast<size_t>(R)) {
                                int need_early_flush = 0;
                                if (lane_id == 0) {
                                    const uint64_t want = gslot + 1 - static_cast<size_t>(R);
                                    for (int p = b_start; p < b_end; ++p) {
                                        const int dst_local = pick_nvl_send_local(p);
                                        if (ld_acquire_sys_global(c1_picked_ld_ptr(node_id, dst_local)) < want) {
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
                                    for (int p = pend_b_start + lane_id; p < pend_b_end; p += 32) {
                                        const int dst_local = pick_nvl_send_local(p);
                                        st_relaxed_sys_global(c1_done_st_ptr(node_id, dst_local), pend_gslot + 1);
                                    }
                                    __syncwarp();
                                    has_pending = false;
                                }
                            }
                            if (lane_id == 0) {
                                if (gslot >= static_cast<size_t>(R)) {
                                    for (int p = b_start; p < b_end; ++p) {
                                        const int dst_local = pick_nvl_send_local(p);
                                        wait_sig_geq(c1_picked_ld_ptr(node_id, dst_local),
                                                     gslot + 1 - static_cast<size_t>(R),
                                                     rank, sm_id, node_id * kNlr + dst_local, "c1_picked_nvl2w");
                                    }
                                }
                                for (size_t idx = 0; idx < first_phase; ++idx) {
                                    const int p = b_start + static_cast<int>(idx / nt);
                                    const size_t k = idx - static_cast<size_t>(p - b_start) * nt;
                                    const int dst_local = pick_nvl_send_local(p);
                                    uint8_t* dst_base = peer_send_st_ptr(node_id, gslot, dst_local, valid_sub_bytes);
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                        smeta, ssmem, kSendChunkBytes, dst_base + k * tile_bytes, step,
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
                                for (int p = pend_b_start + lane_id; p < pend_b_end; p += 32) {
                                    const int dst_local = pick_nvl_send_local(p);
                                    st_relaxed_sys_global(c1_done_st_ptr(node_id, dst_local), pend_gslot + 1);
                                }
                                __syncwarp();
                                has_pending = false;
                            }
                            if (lane_id == 0) {
                                for (size_t idx = first_phase; idx < total_batch_tiles; ++idx) {
                                    const int p = b_start + static_cast<int>(idx / nt);
                                    const size_t k = idx - static_cast<size_t>(p - b_start) * nt;
                                    const int dst_local = pick_nvl_send_local(p);
                                    uint8_t* dst_base = peer_send_st_ptr(node_id, gslot, dst_local, valid_sub_bytes);
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                        smeta, ssmem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                        send_iter, send_iter, kStageEvictFirst);
                                    ++send_iter;
                                }
                            }
                            has_pending = true;
                            pend_b_start = b_start;
                            pend_b_end = b_end;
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
                        for (int p = pend_b_start + lane_id; p < pend_b_end; p += 32) {
                            const int dst_local = pick_nvl_send_local(p);
                            st_relaxed_sys_global(c1_done_st_ptr(node_id, dst_local), pend_gslot + 1);
                        }
                        __syncwarp();
                    }
                    if (lane_id == 0) {
                        drain_recv_store_ring<kSendStages, kSendStoreDepth>(smeta, send_iter);
                    }
                } else {
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        const size_t valid_sub_bytes = compute_valid_sub_bytes(t0, nt);
                        const int batch_sz = select_signal_batch_n(kNvlPeers, seg_batch, nt);
                        for (int b_start = 0; b_start < kNvlPeers; b_start += batch_sz) {
                            const int b_end = (b_start + batch_sz < kNvlPeers) ? (b_start + batch_sz) : kNvlPeers;
                            if (lane_id == 0) {
                                if (gslot >= static_cast<size_t>(R)) {
                                    for (int p = b_start; p < b_end; ++p) {
                                        const int dst_local = pick_nvl_send_local(p);
                                        wait_sig_geq(c1_picked_ld_ptr(node_id, dst_local),
                                                     gslot + 1 - static_cast<size_t>(R),
                                                     rank, sm_id, node_id * kNlr + dst_local, "c1_picked_nvl2w");
                                    }
                                }
                                const uint32_t batch_base_iter = send_iter;
                                uint32_t batch_local_iter = 0;
                                for (int p = b_start; p < b_end; ++p) {
                                    const int dst_local = pick_nvl_send_local(p);
                                    uint8_t* dst_base = peer_send_st_ptr(node_id, gslot, dst_local, valid_sub_bytes);
                                    for (size_t k = 0; k < nt; ++k) {
                                        const size_t ti = t0 + k;
                                        const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                        const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                        const int step = static_cast<int>(valid_s * tile_row_bytes);
                                        pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                            smeta, ssmem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                            send_iter++, batch_local_iter++, kStageEvictFirst);
                                    }
                                }
                                drain_store_ring_and_fence<kSendStages, kSendStoreDepth>(smeta, batch_base_iter, batch_local_iter);
                                fence_release_sys();
                            }
                            __syncwarp();
                            for (int p = b_start + lane_id; p < b_end; p += 32) {
                                const int dst_local = pick_nvl_send_local(p);
                                st_relaxed_sys_global(c1_done_st_ptr(node_id, dst_local), gslot + 1);
                            }
                            __syncwarp();
                        }
                    }
                }
            } else if (warp_id == 4) {
                // Pipe 0 Recv Load: Remote IB nodes only
                if (lane_id == 0) {
                    auto& rmeta = get_recv_meta(0);
                    uint8_t* rsmem = get_recv_smem(0);
                    volatile int* rpring = get_recv_peer_ring(0);
                    uint32_t recv_iter = 0;
                    int rdma_cur = (node_id + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNodes))) % kNumNodes;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        const size_t valid_sub_bytes = compute_valid_sub_bytes(t0, nt);
                        auto drain_rdma_src_0 = [&](int src_node) {
                            for (int sub_local = 0; sub_local < kNlr; ++sub_local) {
                                const uint8_t* src_base = my_recv_ptr(src_node, sub_local, gslot, valid_sub_bytes);
                                const int src_rank = src_node * kNlr + sub_local;
                                const int enc = src_rank | ((sub_local + 1 == kNlr) ? (1 << 30) : 0);
                                for (size_t k = 0; k < nt; ++k) {
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                    const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                    mbarrier_wait_parity(&rmeta.empty[stage], phase);
                                    rpring[stage] = enc;
                                    void* smem_slot = rsmem + static_cast<size_t>(stage) * kChunkBytes;
                                    mbarrier_arrive_and_expect_tx(&rmeta.full[stage], step);
                                    tma_load_1d(smem_slot, src_base + k * tile_bytes, &rmeta.full[stage], step, true);
                                    ++recv_iter;
                                }
                            }
                        };
                        if constexpr (!kOooRecv) {
                            (void)rdma_cur;
                            for (int n = 0; n < kNumNodes - 1; ++n) {
                                const int src_node = (node_id + kNumNodes - 1 - ((n + static_cast<int>(sm_id)) % kRemNodes)) % kNumNodes;
                                LOOP_READ_GIN_SIGNAL_64GE(gslot + 1, gin_tx.readSignal(rdma_ready_sig_r_index(src_node)),
                                                          src_node * kNlr + local_rank, static_cast<int>(sm_id));
                                drain_rdma_src_0(src_node);
                            }
                        } else if constexpr (kNumNodes <= 32) {
                            uint32_t rdma_pend = ((kNumNodes == 32) ? ~0u : ((1u << kNumNodes) - 1u)) & ~(1u << node_id);
                            auto bt = clock64();
                            while (rdma_pend != 0u) {
                                bool progressed = false;
                                const uint32_t mask_ge = (~0u << rdma_cur);
                                uint32_t hi = rdma_pend & mask_ge;
                                uint32_t lo = rdma_pend & ~mask_ge;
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
                                    rdma_pend &= ~(1u << src_node);
                                    rdma_cur = (src_node + 1 < kNumNodes) ? (src_node + 1) : 0;
                                    progressed = true;
                                    drain_rdma_src_0(src_node);
                                }
                                if (progressed) {
                                    bt = clock64();
                                } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                    printf("[rank %d sm %u] sg_tma3d mn2w rdma recv stuck slot=%d gslot=%lu pend=0x%x\n",
                                           rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), rdma_pend);
                                    __trap();
                                }
                            }
                        } else {
                            (void)rdma_cur;
                            pace_sg::SgBitset<kNodeWords> rdma_done;
                            rdma_done.clear();
                            int rdma_cnt = 0;
                            auto bt = clock64();
                            while (rdma_cnt < kNumNodes - 1) {
                                bool progressed = false;
                                for (int n = 0; n < kNumNodes - 1; ++n) {
                                    const int src_node = (node_id + kNumNodes - 1 - ((n + static_cast<int>(sm_id)) % kRemNodes)) % kNumNodes;
                                    if (rdma_done.test(src_node)) continue;
                                    if (gin_tx.readSignal(rdma_ready_sig_r_index(src_node)) < gslot + 1) continue;
                                    rdma_done.set(src_node);
                                    ++rdma_cnt;
                                    progressed = true;
                                    drain_rdma_src_0(src_node);
                                }
                                if (progressed) {
                                    bt = clock64();
                                } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                    printf("[rank %d sm %u] sg_tma3d mn2w rdma recv stuck slot=%d gslot=%lu done=%d/%d\n",
                                           rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), rdma_cnt, kNumNodes - 1);
                                    __trap();
                                }
                            }
                        }
                    }
                }
            } else if (warp_id == 5) {
                // Pipe 0 Recv Store: Remote IB nodes only + coalesced GIN rdma_picked ACK
                if (lane_id == 0) {
                    auto& rmeta = get_recv_meta(0);
                    uint8_t* rsmem = get_recv_smem(0);
                    volatile int* rpring = get_recv_peer_ring(0);
                    uint32_t recv_iter = 0;
                    const uint32_t eff_coalesce = (kRdmaAckCoalesce > 1)
                        ? static_cast<uint32_t>((kRdmaAckCoalesce < (R / 2)) ? kRdmaAckCoalesce : ((R / 2) > 1 ? (R / 2) : 1))
                        : 1u;
                    (void)eff_coalesce;
                    constexpr int kRemoteRanks = (kNumNodes - 1) * kNlr;
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        for (int r_idx = 0; r_idx < kRemoteRanks; ++r_idx) {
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
                                mbarrier_wait_parity(&rmeta.full[stage], phase);
                                if (k == 0) {
                                    const int enc = rpring[stage];
                                    is_last_rdma_sub = (enc & (1 << 30)) != 0;
                                    src_rank = enc & ~(1 << 30);
                                }
                                if (k + 1 == nt && is_last_rdma_sub) {
                                    const int src_node = src_rank / kNlr;
                                    if constexpr (kRdmaAckCoalesce > 1) {
                                        const uint32_t cnt = recv_ack_pending[src_node] + 1u;
                                        if (cnt >= eff_coalesce || (slot_idx + 1 == seg_batch)) {
                                            gin_lock_opt(&s_gin_lock);
                                            sg_gin_signal_opt(gin_rx, world, src_node * kNlr + local_rank,
                                                              ncclGin_SignalAdd{rdma_picked_sig_w_index(), static_cast<uint64_t>(cnt)});
                                            gin_unlock_opt(&s_gin_lock);
                                            recv_ack_pending[src_node] = 0u;
                                        } else {
                                            recv_ack_pending[src_node] = cnt;
                                        }
                                    } else {
                                        gin_lock_opt(&s_gin_lock);
                                        sg_gin_signal_opt(gin_rx, world, src_node * kNlr + local_rank,
                                                          ncclGin_SignalInc{rdma_picked_sig_w_index()});
                                        gin_unlock_opt(&s_gin_lock);
                                    }
                                }
                                const void* smem_slot = rsmem + static_cast<size_t>(stage) * kChunkBytes;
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
                                    mbarrier_arrive(&rmeta.empty[done_stage]);
                                }
                                ++recv_iter;
                            }
                        }
                        if constexpr (kGinSkipCredit && kGinSplitCtx) {
                            const size_t gslot_rx = gstart_id + static_cast<size_t>(slot_idx);
                            if ((gslot_rx & static_cast<size_t>(255)) == static_cast<size_t>(255)) {
                                gin_rx.flush(ncclCoopThread{});
                            }
                        }
                    }
                    drain_recv_store_ring<kStages, kStoreDepth>(rmeta, recv_iter);
                }
            } else if (warp_id == 6) {
                // Pipe 1 Recv Load: Local NVLink peers only (plus inline self-load if !kExternalSelf)
                if (lane_id == 0) {
                    auto& rmeta = get_recv_meta(1);
                    uint8_t* rsmem = get_recv_smem(1);
                    volatile int* rpring = get_recv_peer_ring(1);
                    uint32_t recv_iter = 0;
                    int nvl_cur = pick_nvl_recv_local(0);
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        if constexpr (!kExternalSelf && kDeferSelf == 1) {
                            if (slot_idx == 0) {
                                while (*reinterpret_cast<volatile int*>(&s_rdma_started) == 0) {}
                            }
                        }
                        if constexpr (!kExternalSelf && kDeferSelf != 2) {
                            emit_self_load_tiles(rmeta, rsmem, in_tmap, in_ptr, rank, t0, nt,
                                                 num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32, recv_iter);
                        }
                        auto drain_nvl_src_1 = [&](int src_local) {
                            const size_t valid_sub_bytes = compute_valid_sub_bytes(t0, nt);
                            const uint8_t* src_base = my_send_ld_ptr(gslot, src_local, valid_sub_bytes);
                            const int src_rank = node_id * kNlr + src_local;
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&rmeta.empty[stage], phase);
                                rpring[stage] = src_rank;
                                void* smem_slot = rsmem + static_cast<size_t>(stage) * kChunkBytes;
                                mbarrier_arrive_and_expect_tx(&rmeta.full[stage], step);
                                tma_load_1d(smem_slot, src_base + k * tile_bytes, &rmeta.full[stage], step, true);
                                ++recv_iter;
                            }
                        };
                        if constexpr (!kOooRecv) {
                            (void)nvl_cur;
                            for (int p = 0; p < kNlr - 1; ++p) {
                                const int src_local = pick_nvl_recv_local(p);
                                wait_sig_geq(c2_got_ld_ptr(node_id, src_local), gslot + 1,
                                             rank, sm_id, node_id * kNlr + src_local, "c2_got_nvl2w");
                                drain_nvl_src_1(src_local);
                            }
                        } else if constexpr (kNlr <= 32) {
                            uint32_t nvl_pend = ((kNlr == 32) ? ~0u : ((1u << kNlr) - 1u)) & ~(1u << local_rank);
                            auto bt = clock64();
                            while (nvl_pend != 0u) {
                                bool progressed = false;
                                const uint32_t mask_ge = (~0u << nvl_cur);
                                uint32_t hi = nvl_pend & mask_ge;
                                uint32_t lo = nvl_pend & ~mask_ge;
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
                                    nvl_pend &= ~(1u << src_local);
                                    nvl_cur = (src_local + 1 < kNlr) ? (src_local + 1) : 0;
                                    progressed = true;
                                    drain_nvl_src_1(src_local);
                                }
                                if (progressed) {
                                    bt = clock64();
                                } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                    printf("[rank %d sm %u] sg_tma3d mn2w nvl recv stuck slot=%d gslot=%lu pend=0x%x\n",
                                           rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), nvl_pend);
                                    __trap();
                                }
                            }
                        } else {
                            (void)nvl_cur;
                            pace_sg::SgBitset<kNlrWords> nvl_done;
                            nvl_done.clear();
                            int nvl_cnt = 0;
                            auto bt = clock64();
                            while (nvl_cnt < kNlr - 1) {
                                bool progressed = false;
                                for (int p = 0; p < kNlr - 1; ++p) {
                                    const int src_local = pick_nvl_recv_local(p);
                                    if (nvl_done.test(src_local)) continue;
                                    if (ld_acquire_sys_global(c2_got_ld_ptr(node_id, src_local)) < gslot + 1) continue;
                                    nvl_done.set(src_local);
                                    ++nvl_cnt;
                                    progressed = true;
                                    drain_nvl_src_1(src_local);
                                }
                                if (progressed) {
                                    bt = clock64();
                                } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                    printf("[rank %d sm %u] sg_tma3d mn2w nvl recv stuck slot=%d gslot=%lu done=%d/%d\n",
                                           rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), nvl_cnt, kNlr - 1);
                                    __trap();
                                }
                            }
                        }
                        if constexpr (!kExternalSelf && kDeferSelf == 2) {
                            emit_self_load_tiles(rmeta, rsmem, in_tmap, in_ptr, rank, t0, nt,
                                                 num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32, recv_iter);
                        }
                    }
                }
            } else if (warp_id == 7) {
                // Pipe 1 Recv Store: Local NVLink peers only + batched local c2_ack
                auto& rmeta = get_recv_meta(1);
                uint8_t* rsmem = get_recv_smem(1);
                volatile int* rpring = get_recv_peer_ring(1);
                uint32_t recv_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    if (lane_id == 0) {
                        if constexpr (!kExternalSelf && kDeferSelf != 2) {
                            emit_self_store_tiles(rmeta, rsmem, out_tmap, out_ptr, rank, t0, nt,
                                                  num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                        }
                        for (int p = 0; p < kNlr - 1; ++p) {
                            int src_rank = 0;
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                                const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                                const size_t s_off = s_tile * box_S;
                                const size_t h_off = h_tile * box_H;
                                const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&rmeta.full[stage], phase);
                                if (k == 0) {
                                    src_rank = rpring[stage];
                                }
                                const void* smem_slot = rsmem + static_cast<size_t>(stage) * kChunkBytes;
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
                                    mbarrier_arrive(&rmeta.empty[done_stage]);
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
                    if constexpr (!kExternalSelf && kDeferSelf == 2) {
                        if (lane_id == 0) {
                            emit_self_store_tiles(rmeta, rsmem, out_tmap, out_ptr, rank, t0, nt,
                                                  num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                        }
                    }
                }
                if (lane_id == 0) {
                    drain_recv_store_ring<kStages, kStoreDepth>(rmeta, recv_iter);
                }
            }
        }

        constexpr int kGinSendCordWarp = kTma2W ? 8 : 2;
        constexpr int kGinAckCordWarp = kTma2W ? 9 : 3;

        if (!kTma2W && warp_id == 0) {
            if (lane_id == 0) {
                uint32_t send_iter = 0;
                const size_t peer_bytes = S_chunk * tile_row_bytes;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    if constexpr (kInUse1D) {
                        const size_t valid_sub_bytes = compute_valid_sub_bytes(t0, nt);
                        const size_t n_chunks = (valid_sub_bytes + static_cast<size_t>(kSendChunkBytes) - 1) /
                                                static_cast<size_t>(kSendChunkBytes);
                        const size_t slot_in_off = t0 * tile_bytes;
                        for (int n = 0; n < kNumNodes; ++n) {
                            const int dst_node = pick_dst_node(n);
                            if constexpr (kIbV8Local) {
                                if (dst_node == node_id) continue;
                            }
                            for (int p = 0; p < kNlr; ++p) {
                                const int dst_local = pick_local_peer(p);
                                if (dst_node == node_id && dst_local == local_rank) continue;
                                const int dst_rank = dst_node * kNlr + dst_local;
                                const uint8_t* src_slot = in_ptr + static_cast<size_t>(dst_rank) * peer_bytes + slot_in_off;
                                for (size_t c = 0; c < n_chunks; ++c) {
                                    const size_t off = c * static_cast<size_t>(kSendChunkBytes);
                                    const size_t rem = valid_sub_bytes - off;
                                    const int step = static_cast<int>(
                                        (static_cast<size_t>(kSendChunkBytes) < rem)
                                            ? static_cast<size_t>(kSendChunkBytes)
                                            : rem);
                                    pace_jit::tma_ring_load_chunk<kSendStages>(
                                        send_meta, send_smem, kSendChunkBytes, src_slot + off,
                                        step, send_iter++, true);
                                }
                            }
                        }
                    } else {
                        (void)peer_bytes;
                        for (int n = 0; n < kNumNodes; ++n) {
                            const int dst_node = pick_dst_node(n);
                            if constexpr (kIbV8Local) {
                                if (dst_node == node_id) continue;
                            }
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
                                    pace_jit::tma_ring_load_3d<kSendStages>(
                                        send_meta, send_smem, kSendChunkBytes, &in_tmap,
                                        0, c1, c2, tile_bytes_i32, send_iter++);
                                }
                            }
                        }
                    }
                }
            }
        } else if (!kTma2W && warp_id == 1) {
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
                    if constexpr (!kExternalSelf && kDeferSelf == 1) {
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
                    const size_t valid_sub_bytes = compute_valid_sub_bytes(t0, nt);
                    const size_t n_unit = kInUse1D
                        ? ((valid_sub_bytes + static_cast<size_t>(kSendChunkBytes) - 1) /
                           static_cast<size_t>(kSendChunkBytes))
                        : nt;
                    for (int n = 0; n < kNumNodes; ++n) {
                        const int dst_node = pick_dst_node(n);
                        if constexpr (kIbV8Local) {
                            if (dst_node == node_id) continue;
                        }
                        for (int b_start = 0; b_start < kNlr; b_start += batch_sz) {
                            const int b_end = (b_start + batch_sz < kNlr) ? (b_start + batch_sz) : kNlr;
                            int valid_peers = 0;
                            for (int p = b_start; p < b_end; ++p) {
                                const int dst_local = pick_local_peer(p);
                                if (dst_node == node_id && dst_local == local_rank) continue;
                                ++valid_peers;
                            }
                            if (valid_peers == 0) continue;

                            const size_t total_batch_units = static_cast<size_t>(valid_peers) * n_unit;
                            const size_t first_phase = kRdmaPipeStage
                                ? static_cast<size_t>(1)
                                : ((static_cast<size_t>(kSendStoreDepth) < total_batch_units)
                                       ? static_cast<size_t>(kSendStoreDepth)
                                       : total_batch_units);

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
                                    uint8_t* dst_base = peer_send_st_ptr(dst_node, gslot, dst_local, valid_sub_bytes);
                                    for (size_t k = 0; k < n_unit && emitted < first_phase; ++k) {
                                        if constexpr (kInUse1D) {
                                            const size_t off = k * static_cast<size_t>(kSendChunkBytes);
                                            const size_t rem = valid_sub_bytes - off;
                                            const int step = static_cast<int>(
                                                (static_cast<size_t>(kSendChunkBytes) < rem)
                                                    ? static_cast<size_t>(kSendChunkBytes)
                                                    : rem);
                                            pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                                send_meta, send_smem, kSendChunkBytes, dst_base + off, step,
                                                send_iter, send_iter, kStageEvictFirst);
                                        } else {
                                            const size_t ti = t0 + k;
                                            const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                            const int step = static_cast<int>(valid_s * tile_row_bytes);
                                            pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                                send_meta, send_smem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                                send_iter, send_iter, kStageEvictFirst);
                                        }
                                        ++send_iter;
                                        ++emitted;
                                    }
                                }
                                if (has_pending) {
                                    if constexpr (kRdmaPipeStage) {
                                        tma_store_wait_complete<1>();
                                    } else {
                                        tma_store_wait_complete_n<kSendStoreDepth>(static_cast<int>(first_phase));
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
                                    uint8_t* dst_base = peer_send_st_ptr(dst_node, gslot, dst_local, valid_sub_bytes);
                                    for (size_t k = 0; k < n_unit; ++k) {
                                        if (skipped < first_phase) {
                                            ++skipped;
                                            continue;
                                        }
                                        if constexpr (kInUse1D) {
                                            const size_t off = k * static_cast<size_t>(kSendChunkBytes);
                                            const size_t rem = valid_sub_bytes - off;
                                            const int step = static_cast<int>(
                                                (static_cast<size_t>(kSendChunkBytes) < rem)
                                                    ? static_cast<size_t>(kSendChunkBytes)
                                                    : rem);
                                            pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                                send_meta, send_smem, kSendChunkBytes, dst_base + off, step,
                                                send_iter, send_iter, kStageEvictFirst);
                                        } else {
                                            const size_t ti = t0 + k;
                                            const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                            const int step = static_cast<int>(valid_s * tile_row_bytes);
                                            pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                                send_meta, send_smem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                                send_iter, send_iter, kStageEvictFirst);
                                        }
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
                    drain_recv_store_ring<kSendStages, kSendStoreDepth>(send_meta, send_iter);
                }
            } else {
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    const size_t valid_sub_bytes = compute_valid_sub_bytes(t0, nt);
                    const size_t n_chunks = (valid_sub_bytes + static_cast<size_t>(kSendChunkBytes) - 1) /
                                            static_cast<size_t>(kSendChunkBytes);
                    for (int n = 0; n < kNumNodes; ++n) {
                        const int dst_node = pick_dst_node(n);
                        if constexpr (kIbV8Local) {
                            if (dst_node == node_id) continue;
                        }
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
                                    uint8_t* dst_base = peer_send_st_ptr(dst_node, gslot, dst_local, valid_sub_bytes);
                                    if constexpr (kInUse1D) {
                                        for (size_t c = 0; c < n_chunks; ++c) {
                                            const size_t off = c * static_cast<size_t>(kSendChunkBytes);
                                            const size_t rem = valid_sub_bytes - off;
                                            const int step = static_cast<int>(
                                                (static_cast<size_t>(kSendChunkBytes) < rem)
                                                    ? static_cast<size_t>(kSendChunkBytes)
                                                    : rem);
                                            pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                                send_meta, send_smem, kSendChunkBytes, dst_base + off, step,
                                                send_iter++, batch_local_iter++, kStageEvictFirst);
                                        }
                                    } else {
                                        (void)n_chunks;
                                        for (size_t k = 0; k < nt; ++k) {
                                            const size_t ti = t0 + k;
                                            const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                            const int step = static_cast<int>(valid_s * tile_row_bytes);
                                            pace_jit::tma_ring_store_chunk<kSendStages, kSendStoreDepth>(
                                                send_meta, send_smem, kSendChunkBytes, dst_base + k * tile_bytes, step,
                                                send_iter++, batch_local_iter++, kStageEvictFirst);
                                        }
                                    }
                                }
                                if (batch_local_iter > 0) {
                                    drain_store_ring_and_fence<kSendStages, kSendStoreDepth>(send_meta, batch_base_iter, batch_local_iter);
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
                        if constexpr (!kExternalSelf && kDeferSelf == 1) {
                            if (slot_idx == 0 && n == 0 && lane_id == 0) {
                                __threadfence_block();
                                *reinterpret_cast<volatile int*>(&s_rdma_started) = 1;
                            }
                        }
                    }
                }
            }
            if constexpr (!kNoExitAck) {
                if (seg_batch > 0 && lane_id == 0) {
                    const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                    for (int n = 0; n < kNumNodes; ++n) {
                        const int dst_node = pick_dst_node(n);
                        if constexpr (kIbV8Local) {
                            if (dst_node == node_id) continue;
                        }
                        for (int p = 0; p < kNlr; ++p) {
                            const int dst_local = pick_local_peer(p);
                            if (dst_node == node_id && dst_local == local_rank) continue;
                            wait_sig_geq(c1_picked_ld_ptr(dst_node, dst_local), end_slot,
                                         rank, sm_id, dst_node * kNlr + dst_local, "mn_c1_picked_exit");
                        }
                    }
                }
            }
        } else if (warp_id == kGinSendCordWarp) {
            // GIN RDMA Send Coordinator: waits for all kNlr local peers' c2_got(dst_node, s), issues gin_tx.put (or pushes to TX GIN-Post warp)
            uint32_t tx_q_head = 0u;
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
                            const size_t batch_bytes = valid_sub_bytes * static_cast<size_t>(kNlr);
                            if constexpr (kGinPostWarp) {
                                for (int r = 0; r < ready_cnt; ++r) {
                                    pace_sg::sg_gin_tx_push(
                                        gin_tx_q, tx_q_head, static_cast<uint64_t>(gslot),
                                        ready_nodes[r], static_cast<uint32_t>(batch_bytes));
                                }
                            } else {
                                if constexpr (kGinOpt != 0) {
                                    fence_release_sys();
                                } else {
                                    __threadfence_system();
                                }
                                gin_lock_opt(&s_gin_lock);
                                for (int r = 0; r < ready_cnt; ++r) {
                                    const int dst_node = ready_nodes[r];
                                    const int target = dst_node * kNlr + local_rank;
                                    const uint64_t dst_base = rdma_recv_offset(node_id, gslot);
                                    const uint64_t src_base = rdma_send_offset(dst_node, gslot);
                                    if constexpr (kGinOpt != 0) {
                                        gin_tx.put(world, target, gin_win, dst_base, gin_win, src_base,
                                                   batch_bytes, ncclGin_SignalInc{rdma_ready_sig_w_index()},
                                                   ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                                   cuda::thread_scope_system, cuda::thread_scope_system,
                                                   kGinOptFlags);
                                    } else {
                                        gin_tx.put(world, target, gin_win, dst_base, gin_win, src_base,
                                                   batch_bytes, ncclGin_SignalInc{rdma_ready_sig_w_index()});
                                    }
                                }
                                if constexpr (kGinSkipCredit) {
                                    if (sent_cnt == kNumNodes - 1 &&
                                        (gslot & static_cast<size_t>(255)) == static_cast<size_t>(255)) {
                                        gin_tx.flush(ncclCoopThread{});
                                    }
                                }
                                gin_unlock_opt(&s_gin_lock);
                            }
                            if constexpr (kV8SelfDelay) {
                                if (slot_idx == 0 && sent_cnt == kNumNodes - 1) {
                                    __threadfence_block();
                                    *reinterpret_cast<volatile int*>(&s_rdma_started) = 1;
                                }
                            }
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
            if constexpr (kGinPostWarp) {
                if (lane_id == 0) {
                    pace_sg::sg_gin_tx_push(gin_tx_q, tx_q_head, 0ULL, -1, 0u);
                }
            } else if constexpr (!kRdmaFastFlush || !kNoExitAck) {
                if (seg_batch > 0 && lane_id == 0) {
                    gin_lock_opt(&s_gin_lock);
                    gin_tx.flush(ncclCoopThread{});
                    gin_unlock_opt(&s_gin_lock);
                }
            }
        } else if (warp_id == kGinAckCordWarp) {
            // GIN RDMA Ack Coordinator: per-node non-blocking progress tracker + broadcast c2_ack to all kNlr peers
            const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
            const uint64_t min_target = kNoExitAck
                ? ((end_slot > static_cast<uint64_t>(R)) ? (end_slot - static_cast<uint64_t>(R)) : 0ULL)
                : end_slot;
            if (lane_id == 0) {
                for (int n = 0; n < kNumNodes - 1; ++n) {
                    const int dst_node = (node_id + 1 + ((n + static_cast<int>(sm_id)) % kRemNodes)) % kNumNodes;
                    ack_prog[dst_node] = ld_acquire_sys_global(c1_picked_ld_ptr(dst_node, local_rank));
                }
            }
            __syncwarp();
            auto bt = clock64();
            while (seg_batch > 0) {
                bool all_reached = true;
                bool progressed = false;
                for (int n = 0; n < kNumNodes - 1; ++n) {
                    const int dst_node = (node_id + 1 + ((n + static_cast<int>(sm_id)) % kRemNodes)) % kNumNodes;
                    uint64_t cur = 0;
                    uint64_t sv = 0;
                    if (lane_id == 0) {
                        cur = ack_prog[dst_node];
                        if (cur < end_slot) {
                            sv = gin_rx.readSignal(rdma_picked_sig_r_index(dst_node));
                            if (sv > end_slot) sv = end_slot;
                        } else {
                            sv = cur;
                        }
                    }
                    cur = __shfl_sync(0xffffffffu, cur, 0);
                    sv = __shfl_sync(0xffffffffu, sv, 0);
                    if (sv > cur) {
                        if (lane_id == 0) {
                            fence_release_sys();
                        }
                        __syncwarp();
                        for (int s = lane_id; s < kNlr; s += 32) {
                            st_relaxed_sys_global(c2_ack_st_ptr(dst_node, s), sv);
                        }
                        __syncwarp();
                        if (lane_id == 0) {
                            ack_prog[dst_node] = sv;
                        }
                        __syncwarp();
                        cur = sv;
                        progressed = true;
                    }
                    if (cur < min_target) {
                        all_reached = false;
                    }
                }
                if (all_reached) break;
                if (progressed) {
                    bt = clock64();
                } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                    if (lane_id == 0) {
                        printf("[rank %d sm %u] sg_tma3d rdma ack cord stuck min_target=%lu end_slot=%lu\n",
                               rank, sm_id, static_cast<unsigned long>(min_target),
                               static_cast<unsigned long>(end_slot));
                        __trap();
                    }
                }
            }
        } else if (!kTma2W && warp_id == 4) {
            // Recv 1D TMA Load: polls both local NVL peers & remote RDMA nodes out-of-order
            if (lane_id == 0) {
                uint32_t recv_iter = 0;
                int nvl_cur = (local_rank + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNlr))) % kNlr;
                int rdma_cur = (node_id + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNodes))) % kNumNodes;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    const size_t valid_sub_bytes = compute_valid_sub_bytes(t0, nt);
                    if constexpr (!kExternalSelf && kDeferSelf == 1) {
                        if (slot_idx == 0) {
                            while (*reinterpret_cast<volatile int*>(&s_rdma_started) == 0) {}
                        }
                    }
                    if constexpr (!kExternalSelf && kDeferSelf != 2) {
                        emit_self_load_tiles(recv_meta, recv_smem, in_tmap, in_ptr, rank, t0, nt,
                                             num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32, recv_iter);
                    }
                    auto drain_nvl_local = [&](int src_local) {
                        const uint8_t* src_base = my_send_ld_ptr(gslot, src_local, valid_sub_bytes);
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
                            tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, true);
                            ++recv_iter;
                        }
                    };
                    auto drain_rdma_src = [&](int src_node) {
                        for (int p = 0; p < kNlr; ++p) {
                            const int src_local = (local_rank + ((p + static_cast<int>(sm_id)) % kNlr)) % kNlr;
                            const uint8_t* src_base = my_recv_ptr(src_node, src_local, gslot, valid_sub_bytes);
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
                                tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, true);
                                ++recv_iter;
                            }
                        }
                    };
                    if constexpr (!kOooRecv) {
                        (void)nvl_cur;
                        (void)rdma_cur;
                        if constexpr (!kIbV8Local) {
                            for (int p = 0; p < kNlr - 1; ++p) {
                                const int src_local = pick_nvl_recv_local(p);
                                wait_sig_geq(c2_got_ld_ptr(node_id, src_local), gslot + 1,
                                             rank, sm_id, node_id * kNlr + src_local, "mn_c2_got");
                                drain_nvl_local(src_local);
                            }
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
                        uint32_t nvl_pending = kIbV8Local ? 0u : (kAllNlrMask & ~(1u << local_rank));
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
                        int nvl_cnt = kIbV8Local ? (kNlr - 1) : 0;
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
                    if constexpr (!kExternalSelf && kDeferSelf == 2) {
                        emit_self_load_tiles(recv_meta, recv_smem, in_tmap, in_ptr, rank, t0, nt,
                                             num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32, recv_iter);
                    }
                }
            }
        } else if (!kTma2W && warp_id == 5) {
            // Recv 3D/1D TMA Store + batched local c2_ack / remote GIN rdma_picked ack
            uint32_t recv_iter = 0;
            uint32_t rx_q_head = 0;
            (void)rx_q_head;
            const uint32_t eff_coalesce = (kRdmaAckCoalesce > 1)
                ? static_cast<uint32_t>((kRdmaAckCoalesce < (R / 2)) ? kRdmaAckCoalesce : ((R / 2) > 1 ? (R / 2) : 1))
                : 1u;
            (void)eff_coalesce;
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                if (lane_id == 0) {
                    if constexpr (!kExternalSelf && kDeferSelf != 2) {
                        emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, rank, t0, nt,
                                              num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                    }
                    constexpr int kTmaRecvPeers = kIbV8Local ? ((kNumNodes - 1) * kNlr) : (kNumRanks - 1);
                    for (int r_idx = 0; r_idx < kTmaRecvPeers; ++r_idx) {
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
                                            if constexpr (kGinPostWarp) {
                                                pace_sg::sg_gin_rx_push(gin_rx_q, rx_q_head, src_node, cnt);
                                            } else {
                                                gin_lock_opt(&s_gin_lock);
                                                sg_gin_signal_opt(gin_rx, world, src_node * kNlr + local_rank,
                                                                  ncclGin_SignalAdd{rdma_picked_sig_w_index(), static_cast<uint64_t>(cnt)});
                                                gin_unlock_opt(&s_gin_lock);
                                            }
                                            recv_ack_pending[src_node] = 0u;
                                        } else {
                                            recv_ack_pending[src_node] = cnt;
                                        }
                                    } else {
                                        if constexpr (kGinPostWarp) {
                                            pace_sg::sg_gin_rx_push(gin_rx_q, rx_q_head, src_node, 1u);
                                        } else {
                                            gin_lock_opt(&s_gin_lock);
                                            sg_gin_signal_opt(gin_rx, world, src_node * kNlr + local_rank,
                                                              ncclGin_SignalInc{rdma_picked_sig_w_index()});
                                            gin_unlock_opt(&s_gin_lock);
                                        }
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
                    if constexpr (!kIbV8Local) {
                        fence_release_sys();
                    }
                }
                if constexpr (!kIbV8Local) {
                    __syncwarp();
                    for (int p = lane_id; p < kNlr - 1; p += 32) {
                        const int ack_local = (local_rank + 1 + p) % kNlr;
                        st_relaxed_sys_global(c2_ack_st_ptr(node_id, ack_local), gslot + 1);
                    }
                    __syncwarp();
                }
                if constexpr (!kExternalSelf && kDeferSelf == 2) {
                    if (lane_id == 0) {
                        emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, rank, t0, nt,
                                              num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                    }
                }
                if constexpr (!kGinPostWarp && kGinSkipCredit && kGinSplitCtx) {
                    if (lane_id == 0 && (gslot & static_cast<size_t>(255)) == static_cast<size_t>(255)) {
                        gin_rx.flush(ncclCoopThread{});
                    }
                }
            }
            if (lane_id == 0) {
                if constexpr (kGinPostWarp) {
                    pace_sg::sg_gin_rx_push(gin_rx_q, rx_q_head, -1, 0u);
                }
                drain_recv_store_ring<kStages, kStoreDepth>(recv_meta, recv_iter);
            }
        } else if (kGinPostWarp && warp_id == 6) {
            if constexpr (kGinPostWarp) {
                if (lane_id == 0) {
                    uint32_t tx_q_tail = 0;
                    uint32_t tx_flush_cnt = 0u;
                    (void)tx_flush_cnt;
                    while (true) {
                        const uint32_t head = pace_sg::sg_gin_tx_wait_avail(gin_tx_q, tx_q_tail);
                        const pace_sg::SgGinTxTask first_task = gin_tx_q->items[tx_q_tail & pace_sg::kSgGinQMask];
                        if (first_task.dst_node < 0) {
                            ++tx_q_tail;
                            pace_sg::sg_st_release_cta_u32(&gin_tx_q->tail, tx_q_tail);
                            break;
                        }
                        fence_release_sys();
                        bool hit_end = false;
                        while (tx_q_tail != head) {
                            const pace_sg::SgGinTxTask task = gin_tx_q->items[tx_q_tail & pace_sg::kSgGinQMask];
                            ++tx_q_tail;
                            pace_sg::sg_st_release_cta_u32(&gin_tx_q->tail, tx_q_tail);
                            if (task.dst_node < 0) {
                                hit_end = true;
                                break;
                            }
                            const int target = task.dst_node * kNlr + local_rank;
                            const uint64_t dst_base = rdma_recv_offset(node_id, static_cast<size_t>(task.gslot));
                            const uint64_t src_base = rdma_send_offset(task.dst_node, static_cast<size_t>(task.gslot));
                            gin_lock_opt(&s_gin_lock);
                            if constexpr (kGinOpt != 0) {
                                gin_tx.put(world, target, gin_win, dst_base, gin_win, src_base,
                                           static_cast<size_t>(task.nbytes), ncclGin_SignalInc{rdma_ready_sig_w_index()},
                                           ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                                           cuda::thread_scope_system, cuda::thread_scope_system,
                                           kGinOptFlags);
                            } else {
                                gin_tx.put(world, target, gin_win, dst_base, gin_win, src_base,
                                           static_cast<size_t>(task.nbytes), ncclGin_SignalInc{rdma_ready_sig_w_index()});
                            }
                            if constexpr (kGinSkipCredit) {
                                if ((task.gslot & static_cast<uint64_t>(255)) == static_cast<uint64_t>(255)) {
                                    if (++tx_flush_cnt == static_cast<uint32_t>(kRemNodes)) {
                                        gin_tx.flush(ncclCoopThread{});
                                        tx_flush_cnt = 0u;
                                    }
                                }
                            }
                            gin_unlock_opt(&s_gin_lock);
                        }
                        if (hit_end) break;
                    }
                    if constexpr (!kRdmaFastFlush || !kNoExitAck) {
                        if (seg_batch > 0) {
                            gin_lock_opt(&s_gin_lock);
                            gin_tx.flush(ncclCoopThread{});
                            gin_unlock_opt(&s_gin_lock);
                        }
                    }
                }
            }
        } else if (kGinPostWarp && warp_id == 7) {
            if constexpr (kGinPostWarp) {
                if (lane_id == 0) {
                    uint32_t rx_q_tail = 0;
                    uint32_t rx_ops = 0u;
                    (void)rx_ops;
                    while (true) {
                        const pace_sg::SgGinRxTask task = pace_sg::sg_gin_rx_pop(gin_rx_q, rx_q_tail);
                        if (task.src_node < 0) break;
                        gin_lock_opt(&s_gin_lock);
                        if (task.cnt == 1u) {
                            sg_gin_signal_opt(gin_rx, world, task.src_node * kNlr + local_rank,
                                              ncclGin_SignalInc{rdma_picked_sig_w_index()});
                        } else {
                            sg_gin_signal_opt(gin_rx, world, task.src_node * kNlr + local_rank,
                                              ncclGin_SignalAdd{rdma_picked_sig_w_index(), static_cast<uint64_t>(task.cnt)});
                        }
                        if constexpr (kGinSkipCredit && kGinSplitCtx) {
                            if (++rx_ops >= 256u * static_cast<uint32_t>(kRemNodes)) {
                                gin_rx.flush(ncclCoopThread{});
                                rx_ops = 0u;
                            }
                        }
                        gin_unlock_opt(&s_gin_lock);
                    }
                    if constexpr (kGinSkipCredit && kGinSplitCtx) {
                        if (seg_batch > 0 && (((gstart_id + static_cast<size_t>(seg_batch)) >> 8) != (gstart_id >> 8))) {
                            gin_rx.flush(ncclCoopThread{});
                        }
                    }
                }
            }
        } else if (kIbV8Local && warp_id >= kIbV8BaseWarp) {
            if constexpr (kIbV8Local) {
                DEVICE_ASSERT(num_h_tiles == 1);
                const int loc_tid = static_cast<int>(threadIdx.x) - kBaseThreads;
                const size_t total_sh = S_chunk * H_chunk;
                if (loc_tid < 128) {
                    // Subgroup A (128T, 0 SMEM): Local NVLink Send via st.global.L1::no_allocate.v8.u32
                    for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                        const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                        const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                        const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                        const size_t s0 = t0 * box_S;
                        const size_t s1_raw = (t0 + nt) * box_S;
                        const size_t s1 = (s1_raw < S_chunk) ? s1_raw : S_chunk;
                        const size_t u0 = s0 * H_chunk;
                        const size_t nu = (s1 > s0) ? ((s1 - s0) * H_chunk) : 0;

                        if (gslot >= static_cast<size_t>(R)) {
                            if (loc_tid < 32) {
                                for (int p = loc_tid; p < kNlr - 1; p += 32) {
                                    const int dst_local = pick_nvl_send_local(p);
                                    wait_sig_geq(c1_picked_ld_ptr(node_id, dst_local),
                                                 gslot + 1 - static_cast<size_t>(R),
                                                 rank, sm_id, node_id * kNlr + dst_local, "ib_v8_loc_picked");
                                }
                                __syncwarp();
                            }
                            WG_BAR_SYNC(1, 128);
                        }
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int dst_local = pick_nvl_send_local(p);
                            const int dst_rank = node_id * kNlr + dst_local;
                            uint8_t* dst_buf = peer_send_st_ptr(node_id, gslot, dst_local);
                            pace_sg::sg_v8_pack_in_safe<kInMode, kScatterDim, 4, !kStageEvictFirst, 128>(
                                loc_tid, dst_buf, in_ptr, dst_rank, u0, nu, total_sh,
                                S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h);
                        }
                        WG_BAR_SYNC(1, 128);
                        if (loc_tid < 32) {
                            if (loc_tid == 0) {
                                fence_release_sys();
                            }
                            __syncwarp();
                            for (int p = loc_tid; p < kNlr - 1; p += 32) {
                                const int dst_local = pick_nvl_send_local(p);
                                st_relaxed_sys_global(c1_done_st_ptr(node_id, dst_local), gslot + 1);
                            }
                            __syncwarp();
                        }
                    }
                    if constexpr (!kNoExitAck) {
                        if (seg_batch > 0 && loc_tid < 32) {
                            const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                            for (int p = loc_tid; p < kNlr - 1; p += 32) {
                                const int dst_local = pick_nvl_send_local(p);
                                wait_sig_geq(c1_picked_ld_ptr(node_id, dst_local), end_slot,
                                             rank, sm_id, node_id * kNlr + dst_local, "ib_v8_loc_exit");
                            }
                            __syncwarp();
                        }
                    }
                } else {
                    // Subgroup B (128T, 0 SMEM): Local NVLink Recv + Self-Copy via ld/st.global.cs.v8.u32
                    const int recv_tid = loc_tid - 128;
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
                        const size_t s1_raw = (t0 + nt) * box_S;
                        const size_t s1 = (s1_raw < S_chunk) ? s1_raw : S_chunk;
                        const size_t u0 = s0 * H_chunk;
                        const size_t nu = (s1 > s0) ? ((s1 - s0) * H_chunk) : 0;

                        pace_sg::SgBitset<kNlrWords> done_bits;
                        done_bits.clear();
                        done_bits.set(local_rank);
                        int peers_rem = kNlr - 1;
                        while (peers_rem > 0) {
                            if (recv_tid == 0) {
                                int chosen = -1;
                                auto bt = clock64();
                                while (chosen == -1) {
                                    for (int k = 0; k < kNlr; ++k) {
                                        const int cand = (p_cur + k) % kNlr;
                                        if (done_bits.test(cand)) continue;
                                        if (ld_acquire_sys_global(c2_got_ld_ptr(node_id, cand)) >= gslot + 1) {
                                            done_bits.set(cand);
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
                                            printf("[rank %d sm %u] sg_tma3d ib_v8_loc recv stuck slot=%d gslot=%lu rem=%d\n",
                                                   rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), peers_rem);
                                            __trap();
                                        }
                                    }
                                }
                                s_recv_cmd = chosen;
                            }
                            WG_BAR_SYNC(2, 128);
                            const int cmd = s_recv_cmd;
                            if (cmd == -2) {
                                const size_t rem_u = sm_self_total_u - self_u_done;
                                const size_t chunk_nu = (self_chunk_u < rem_u) ? self_chunk_u : rem_u;
                                pace_sg::sg_v8_self_copy_safe<kInMode, kScatterDim, kNumRanks, 4, 128, true>(
                                    recv_tid, out_ptr, in_ptr, rank,
                                    sm_self_u0 + self_u_done, chunk_nu, total_sh,
                                    S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h);
                                self_u_done += chunk_nu;
                                WG_BAR_SYNC(2, 128);
                            } else {
                                const uint8_t* src_buf = my_send_ld_ptr(gslot, cmd);
                                pace_sg::sg_v8_unpack_out_safe<kScatterDim, kNumRanks, 4, 128, true>(
                                    recv_tid, out_ptr, src_buf, node_id * kNlr + cmd, u0, nu,
                                    total_sh, H_chunk, in_D_bytes);
                                WG_BAR_SYNC(2, 128);
                                if (recv_tid == 0) {
                                    st_release_sys_global(c2_ack_st_ptr(node_id, cmd), gslot + 1);
                                }
                                --peers_rem;
                            }
                        }
                    }
                    if (self_u_done < sm_self_total_u) {
                        pace_sg::sg_v8_self_copy_safe<kInMode, kScatterDim, kNumRanks, 4, 128, true>(
                            recv_tid, out_ptr, in_ptr, rank,
                            sm_self_u0 + self_u_done, sm_self_total_u - self_u_done, total_sh,
                            S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h);
                    }
                }
            }
        } else if (warp_id == kSelfWarpId) {
            if constexpr (kSelfWarp) {
                if (lane_id == 0) {
                    emit_self_copy_concurrent(
                        self_full, self_smem, in_tmap, in_ptr, out_tmap, out_ptr, rank,
                        tile_start, sm_tiles, num_h_tiles, S_chunk, H_chunk,
                        box_H, box_S, tile_row_bytes, tile_bytes, tile_bytes_i32);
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
        } else if constexpr (kTma2W && kNumNodes > 1 && kNlr == 1) {
            if (seg_batch > 0) {
                const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                for (int N = 0; N < kNumNodes; ++N) {
                    st_na_global(c1_done_st_ptr(N, 0), end_slot);
                    st_na_global(c2_ack_st_ptr(N, 0), end_slot);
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
