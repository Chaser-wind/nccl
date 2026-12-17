#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda.h>

#include <pace_jit/sg/sg_common.cuh>

#ifndef PACE_SG_DT_NLR
#define PACE_SG_DT_NLR 4
#endif
#ifndef PACE_SG_DT_NUM_NODES
#define PACE_SG_DT_NUM_NODES 1
#endif
#ifndef PACE_SG_DT_SCATTER_DIM
#define PACE_SG_DT_SCATTER_DIM 0
#endif
#ifndef PACE_SG_DT_IN_MODE
#define PACE_SG_DT_IN_MODE 2
#endif
#ifndef PACE_SG_DT_OOO_RECV
#define PACE_SG_DT_OOO_RECV 1
#endif
#ifndef PACE_SG_DT_SIGNAL_BATCH
#define PACE_SG_DT_SIGNAL_BATCH 0
#endif
#ifndef PACE_SG_DT_GIN_OPT
#define PACE_SG_DT_GIN_OPT 1
#endif
#ifndef PACE_SG_DT_GIN_SPLIT_CTX
#define PACE_SG_DT_GIN_SPLIT_CTX 0
#endif
#ifndef PACE_SG_DT_RDMA_ACK_COALESCE
#define PACE_SG_DT_RDMA_ACK_COALESCE 1
#endif
#ifndef PACE_SG_DT_RDMA_FAST_FLUSH
#define PACE_SG_DT_RDMA_FAST_FLUSH 1
#endif
#ifndef PACE_SG_DT_L2_STAGE_KEEP
#define PACE_SG_DT_L2_STAGE_KEEP 0
#endif
#ifndef PACE_SG_DT_XOR_ORDER
#define PACE_SG_DT_XOR_ORDER 1
#endif
#ifndef PACE_SG_DT_INTERLEAVE_PEERS
#define PACE_SG_DT_INTERLEAVE_PEERS 0
#endif
#ifndef PACE_SG_DT_THREADS
#define PACE_SG_DT_THREADS 512
#endif
#ifndef PACE_SG_DT_CREDIT_RING
#define PACE_SG_DT_CREDIT_RING 0
#endif
#ifndef PACE_SG_DT_POST_WARP
#define PACE_SG_DT_POST_WARP 1
#endif
#ifndef PACE_SG_DT_NO_EXIT_ACK
#define PACE_SG_DT_NO_EXIT_ACK 1
#endif
#ifndef PACE_SG_DT_GIN_SKIP_CREDIT
#define PACE_SG_DT_GIN_SKIP_CREDIT 0
#endif

namespace pace_sg_dt {

constexpr int kNlr = PACE_SG_DT_NLR;
constexpr int kNumNodes = PACE_SG_DT_NUM_NODES;
constexpr int kRemNlr = (kNlr > 1) ? (kNlr - 1) : 1;
constexpr int kRemNodes = (kNumNodes > 1) ? (kNumNodes - 1) : 1;
constexpr int kNlrWords = (kNlr + 63) / 64;
constexpr int kNodeWords = (kNumNodes + 63) / 64;
constexpr int kNumRanks = kNlr * kNumNodes;
constexpr int kScatterDim = PACE_SG_DT_SCATTER_DIM;
constexpr int kInMode = PACE_SG_DT_IN_MODE;
constexpr bool kOooRecv = (PACE_SG_DT_OOO_RECV != 0);
constexpr int kSignalBatchOverride = PACE_SG_DT_SIGNAL_BATCH;
constexpr int kGinOpt = PACE_SG_DT_GIN_OPT;
constexpr bool kGinSplitCtx = (PACE_SG_DT_GIN_SPLIT_CTX != 0);
constexpr bool kGinSkipCredit = (PACE_SG_DT_GIN_SKIP_CREDIT != 0) && (kGinOpt != 0);
constexpr uint32_t kGinOptFlags = kGinSkipCredit ? ncclGinOptFlagsMaySkipCreditCheck : ncclGinOptFlagsDefault;
constexpr int kRdmaAckCoalesce = (PACE_SG_DT_RDMA_ACK_COALESCE < 1) ? 1 : PACE_SG_DT_RDMA_ACK_COALESCE;
constexpr bool kRdmaFastFlush = (PACE_SG_DT_RDMA_FAST_FLUSH != 0);
constexpr bool kNoExitAck = (PACE_SG_DT_NO_EXIT_ACK != 0);
constexpr bool kL2StageKeep = (PACE_SG_DT_L2_STAGE_KEEP != 0);
constexpr bool kXorOrder = (PACE_SG_DT_XOR_ORDER != 0);
constexpr bool kUseXorNlr = kXorOrder && (kNlr > 1) && ((kNlr & (kNlr - 1)) == 0);
constexpr bool kUseXorNodes = kXorOrder && (kNumNodes > 1) && ((kNumNodes & (kNumNodes - 1)) == 0);
constexpr bool kInterleavePeers =
    (PACE_SG_DT_INTERLEAVE_PEERS != 0) && kUseXorNodes && (kNumNodes >= 8);
constexpr bool kMultiNodeHier = (kNumNodes > 1 && kNlr >= 2);
constexpr bool kPostWarp =
    (PACE_SG_DT_POST_WARP != 0) && ((kNumNodes == 1 && kNlr >= 2) || (kNumNodes > 1 && kNlr == 1));
constexpr int kPostWarpThreads = kPostWarp ? ((kNumNodes > 1 && kNlr == 1) ? 64 : 32) : 0;
constexpr int kWorkerThreads = PACE_SG_DT_THREADS;
constexpr int kWgThreads = kWorkerThreads / 2;
constexpr int kRecvBaseTid = kWgThreads + kPostWarpThreads;
constexpr int kNumThreads = kMultiNodeHier
    ? (kWorkerThreads + 64)
    : (kWorkerThreads + kPostWarpThreads);
constexpr int kCreditRingOverride = PACE_SG_DT_CREDIT_RING;
constexpr int kCordSendWarp = kWorkerThreads >> 5;
constexpr int kCordAckWarp = kCordSendWarp + 1;
constexpr int kCmdRemoteBase = 1024;

static_assert(kNlr >= 1, "PACE_SG_DT_NLR must be >= 1");
static_assert(kNumNodes >= 1, "PACE_SG_DT_NUM_NODES must be >= 1");
static_assert(kScatterDim == 0 || kScatterDim == 1, "PACE_SG_DT_SCATTER_DIM must be 0 or 1");
static_assert(kInMode >= 0 && kInMode <= 2, "PACE_SG_DT_IN_MODE must be 0, 1, or 2");
static_assert(kWorkerThreads == 256 || kWorkerThreads == 512 || kWorkerThreads == 640,
              "PACE_SG_DT_THREADS must be 256, 512, or 640");
static_assert((kNumThreads % 32) == 0 && kNumThreads <= 704, "kNumThreads must be a multiple of 32 and <= 704");

__device__ __forceinline__ void fence_release_sys() {
    asm volatile("fence.release.sys;" ::: "memory");
}

__device__ __forceinline__ void fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ void st_relaxed_sys_global(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void gin_lock(int* lock_ptr) {
    while (atomicCAS_block(lock_ptr, 0, 1) != 0) {}
}

__device__ __forceinline__ void gin_unlock(int* lock_ptr) {
    __threadfence_block();
    atomicExch_block(lock_ptr, 0);
}

__device__ __forceinline__ void gin_lock_opt(int* lock_ptr) {
    if constexpr (!kGinSplitCtx) {
        gin_lock(lock_ptr);
    } else {
        (void)lock_ptr;
    }
}

__device__ __forceinline__ void gin_unlock_opt(int* lock_ptr) {
    if constexpr (!kGinSplitCtx) {
        gin_unlock(lock_ptr);
    } else {
        (void)lock_ptr;
    }
}

template <typename GinT, typename SigOp>
__device__ __forceinline__ void sg_dt_gin_signal_opt(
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

__device__ __forceinline__ ncclGin make_gin_ctx(const ncclDevComm& dev_comm, uint32_t ctx_raw, uint32_t num_sms) {
    const uint32_t n_ctx = dev_comm.ginContextCount;
    const int ctx = (n_ctx > 0u) ? static_cast<int>(ctx_raw % n_ctx) : static_cast<int>(ctx_raw);
    const uint32_t min_exclusive_ctx = kGinSplitCtx ? (2u * num_sms) : num_sms;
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

__device__ __forceinline__ ncclGin make_gin_tx(
    const ncclDevComm& dev_comm, uint32_t sm_id, uint32_t num_sms) {
    return make_gin_ctx(dev_comm, sm_id, num_sms);
}

__device__ __forceinline__ ncclGin make_gin_rx(
    const ncclDevComm& dev_comm, uint32_t sm_id, uint32_t num_sms) {
    if constexpr (kGinSplitCtx) {
        return make_gin_ctx(dev_comm, sm_id + num_sms, num_sms);
    }
    return make_gin_ctx(dev_comm, sm_id, num_sms);
}

__device__ __forceinline__ void wait_sig_geq(
    const uint64_t* ptr, uint64_t target, int rank, uint32_t sm_id, int peer, const char* tag) {
    auto bt = clock64();
    while (ld_acquire_sys_global(ptr) < target) {
        if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d sm %u] sg_dt %s stuck peer=%d target=%lu got=%lu\n",
                   rank, sm_id, tag, peer,
                   static_cast<unsigned long>(target),
                   static_cast<unsigned long>(ld_acquire_sys_global(ptr)));
            __trap();
        }
    }
}

__device__ __forceinline__ int select_signal_batch(int rem_peers, size_t valid_bytes) {
    if constexpr (kSignalBatchOverride > 0) {
        return (kSignalBatchOverride < rem_peers) ? kSignalBatchOverride : rem_peers;
    } else {
        if constexpr (kPostWarp) {
            return 1;
        }
        if (valid_bytes >= static_cast<size_t>(65536)) {
            return 1;
        }
        if (rem_peers >= 8) {
            return 4;
        }
        return 1;
    }
}

}  // namespace pace_sg_dt

extern "C" __global__ __launch_bounds__(pace_sg_dt::kNumThreads, 1) void pace_sg_direct_thread_kernel(
    const uint8_t* in_ptr,
    uint8_t* out_ptr,
    size_t S_chunk,
    size_t H_chunk,
    size_t in_D_bytes,
    size_t in_stride_s,
    size_t in_stride_h,
    uint8_t* gin_win_ptr,
    void** p2p_ptrs,
    void* gmem_barrier,
    int nvl_ring,
    int rdma_ring,
    size_t rdma_unroll,
    int rank,
    ncclWindow_t gin_win,
    ncclDevComm dev_comm,
    int round_n,
    size_t work_slot_bytes,
    size_t lead_slot_bytes) {
    using namespace pace_sg_dt;
    __shared__ int s_gin_lock;
    __shared__ int s_recv_cmd;
    __shared__ uint64_t s_ack_sig;
    __shared__ pace_sg::SgGinTxQueue s_dt_tx_q;
    __shared__ pace_sg::SgGinRxQueue s_dt_rx_q;
    (void)gin_win;
    (void)dev_comm;
    (void)round_n;
    (void)s_gin_lock;
    (void)s_recv_cmd;
    (void)s_ack_sig;
    __shared__ uint32_t s_rdma_started;
    (void)s_dt_tx_q;
    (void)s_dt_rx_q;
    (void)s_rdma_started;

    const int node_id = rank / kNlr;
    const int local_rank = rank % kNlr;
    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;

    if (threadIdx.x == 0) {
        s_gin_lock = 0;
        s_recv_cmd = -1;
        s_ack_sig = 0;
        s_rdma_started = 0u;
        if constexpr (kPostWarp && kNumNodes > 1 && kNlr == 1) {
            s_dt_tx_q.head = 0u;
            s_dt_tx_q.tail = 0u;
            s_dt_rx_q.head = 0u;
            s_dt_rx_q.tail = 0u;
        }
    }
    __syncthreads();

    const size_t total_sh = S_chunk * H_chunk;
    const size_t d_vecs = in_D_bytes >> 5;
    const int d_vecs_shift = pace_sg::sg_pow2_shift(d_vecs);
    const size_t row_vecs = H_chunk * d_vecs;
    const int row_vecs_shift = pace_sg::sg_pow2_shift(row_vecs);
    const int h_shift = pace_sg::sg_pow2_shift(H_chunk);

    const size_t base_sh = total_sh / num_sms;
    const size_t rem_sh = total_sh % num_sms;
    const size_t sh_start = static_cast<size_t>(sm_id) * base_sh + (sm_id < rem_sh ? sm_id : rem_sh);
    const size_t sh_end = sh_start + base_sh + (sm_id < rem_sh ? 1 : 0);
    const size_t sm_units = sh_end - sh_start;

    const size_t slot_bytes = rdma_unroll * static_cast<size_t>(GIN_CTA_THREADS) * sizeof(float4);
    const size_t eff_slot_bytes =
        (work_slot_bytes > 0 && work_slot_bytes < slot_bytes) ? work_slot_bytes : slot_bytes;
    const size_t steady_units_raw = eff_slot_bytes / in_D_bytes;
    const size_t steady_units = (steady_units_raw > 0) ? steady_units_raw : 1;
    const size_t lead_units_raw =
        (!kMultiNodeHier && lead_slot_bytes > 0 && lead_slot_bytes < eff_slot_bytes)
            ? (lead_slot_bytes / in_D_bytes)
            : 0;
    const bool has_lead = (lead_units_raw > 0 && lead_units_raw < steady_units && sm_units > lead_units_raw);
    const int seg_batch = (sm_units == 0)
        ? 0
        : (has_lead
               ? (1 + static_cast<int>((sm_units - lead_units_raw + steady_units - 1) / steady_units))
               : static_cast<int>((sm_units + steady_units - 1) / steady_units));

    auto get_slot_range = [&](int slot_idx, size_t& u0, size_t& nu) {
        if (has_lead) {
            if (slot_idx == 0) {
                u0 = sh_start;
                nu = lead_units_raw;
            } else {
                u0 = sh_start + lead_units_raw + static_cast<size_t>(slot_idx - 1) * steady_units;
                const size_t rem = sh_end - u0;
                nu = (steady_units < rem) ? steady_units : rem;
            }
        } else {
            u0 = sh_start + static_cast<size_t>(slot_idx) * steady_units;
            const size_t rem = sh_end - u0;
            nu = (steady_units < rem) ? steady_units : rem;
        }
    };

    const int R = (nvl_ring > rdma_ring) ? nvl_ring : rdma_ring;
    const size_t per_sm_area = static_cast<size_t>(kNumNodes) * static_cast<size_t>(R) *
                               static_cast<size_t>(kNlr) * slot_bytes;
    const size_t send_area_bytes = static_cast<size_t>(num_sms) * per_sm_area;

    const size_t sig_base_off = pace_sg::sg_sig_base_offset(kNlr);
    auto sig_ptr = [&](int peer) -> uint8_t* {
        if (peer == local_rank) {
            return reinterpret_cast<uint8_t*>(gmem_barrier) + sig_base_off;
        }
        return reinterpret_cast<uint8_t*>(__ldg(reinterpret_cast<const uint64_t*>(gmem_barrier) + peer)) +
               (reinterpret_cast<uint8_t*>(gmem_barrier) - reinterpret_cast<uint8_t*>(gin_win_ptr)) + sig_base_off;
    };
    auto c1_gstart_ptr = [&]() -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + 2 * kNlr * num_sms + sm_id;
    };
    const size_t sig_base = static_cast<size_t>(2) * kNlr * num_sms + num_sms;
    const size_t sig_base_c1done = sig_base;
    const size_t sig_base_c1picked = sig_base + static_cast<size_t>(num_sms) * kNumNodes * kNlr;
    auto c1_done_st_ptr = [&](int target_node, int dst_local) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(dst_local)) + sig_base_c1done +
               (static_cast<size_t>(sm_id) * kNumNodes + target_node) * kNlr + local_rank;
    };
    auto c2_got_ld_ptr = [&](int target_node, int src_local) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1done +
               (static_cast<size_t>(sm_id) * kNumNodes + target_node) * kNlr + src_local;
    };
    auto c2_ack_st_ptr = [&](int target_node, int src_local) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(src_local)) + sig_base_c1picked +
               (static_cast<size_t>(sm_id) * kNumNodes + target_node) * kNlr + local_rank;
    };
    auto c1_picked_ld_ptr = [&](int target_node, int dst_local) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1picked +
               (static_cast<size_t>(sm_id) * kNumNodes + target_node) * kNlr + dst_local;
    };

    const uint64_t gstart_id = __ldg(c1_gstart_ptr());

    auto pick_nvl_dst = [&](int p) -> int {
        if constexpr (kUseXorNlr) {
            const int idx = ((p + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNlr))) % kRemNlr) + 1;
            return local_rank ^ idx;
        } else {
            return (local_rank + 1 + p + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNlr))) % kNlr;
        }
    };
    auto pick_nvl_src = [&](int p) -> int {
        if constexpr (kUseXorNlr) {
            const int idx = ((p + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNlr))) % kRemNlr) + 1;
            return local_rank ^ idx;
        } else {
            return (local_rank + kNlr - 1 - ((p + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNlr))) % kRemNlr)) % kNlr;
        }
    };
    auto pick_rdma_dst = [&](int n) -> int {
        if constexpr (kUseXorNodes) {
            return node_id ^ pace_sg::sg_xor_node_delta<kNumNodes, kInterleavePeers>(n, sm_id);
        } else {
            return (node_id + 1 + n) % kNumNodes;
        }
    };
    auto pick_rdma_src = [&](int n) -> int {
        if constexpr (kUseXorNodes) {
            return node_id ^ pace_sg::sg_xor_node_delta<kNumNodes, kInterleavePeers>(n, sm_id);
        } else {
            return (node_id + kNumNodes - 1 - n) % kNumNodes;
        }
    };

    auto peer_send_st_ptr = [&](int dst_node, size_t gslot, int dst_local, size_t sub_stride) -> uint8_t* {
        const size_t off =
            ((static_cast<size_t>(sm_id) * static_cast<size_t>(kNumNodes) + static_cast<size_t>(dst_node)) *
                 static_cast<size_t>(R) +
             (gslot % static_cast<size_t>(R))) *
                static_cast<size_t>(kNlr) * slot_bytes +
            static_cast<size_t>(local_rank) * sub_stride;
        return reinterpret_cast<uint8_t*>(p2p_ptrs[dst_local]) + off;
    };
    auto my_send_ld_ptr = [&](int target_node, size_t gslot, int src_local, size_t sub_stride) -> const uint8_t* {
        const size_t off =
            ((static_cast<size_t>(sm_id) * static_cast<size_t>(kNumNodes) + static_cast<size_t>(target_node)) *
                 static_cast<size_t>(R) +
             (gslot % static_cast<size_t>(R))) *
                static_cast<size_t>(kNlr) * slot_bytes +
            static_cast<size_t>(src_local) * sub_stride;
        return gin_win_ptr + off;
    };
    auto rdma_send_base_off = [&](int dst_node, size_t gslot) -> size_t {
        return ((static_cast<size_t>(sm_id) * static_cast<size_t>(kNumNodes) + static_cast<size_t>(dst_node)) *
                    static_cast<size_t>(R) +
                (gslot % static_cast<size_t>(R))) *
               static_cast<size_t>(kNlr) * slot_bytes;
    };
    auto rdma_recv_base_off = [&](int src_node, size_t gslot) -> size_t {
        return send_area_bytes +
               ((static_cast<size_t>(sm_id) * static_cast<size_t>(kNumNodes) + static_cast<size_t>(src_node)) *
                    static_cast<size_t>(R) +
                (gslot % static_cast<size_t>(R))) *
                   static_cast<size_t>(kNlr) * slot_bytes;
    };
    auto my_recv_ptr = [&](int src_node, int src_local, size_t gslot, size_t sub_stride) -> const uint8_t* {
        return gin_win_ptr + rdma_recv_base_off(src_node, gslot) + static_cast<size_t>(src_local) * sub_stride;
    };

    auto rdma_ready_sig_w_index = [&]() -> ncclGinSignal_t {
        return static_cast<ncclGinSignal_t>(PACE_SG_GIN_SIG_BASE) +
               static_cast<ncclGinSignal_t>(sm_id * static_cast<uint32_t>(kNumNodes) + static_cast<uint32_t>(node_id));
    };
    auto rdma_ready_sig_r_index = [&](int src_node) -> ncclGinSignal_t {
        return static_cast<ncclGinSignal_t>(PACE_SG_GIN_SIG_BASE) +
               static_cast<ncclGinSignal_t>(sm_id * static_cast<uint32_t>(kNumNodes) + static_cast<uint32_t>(src_node));
    };
    auto rdma_picked_sig_w_index = [&]() -> ncclGinSignal_t {
        return static_cast<ncclGinSignal_t>(PACE_SG_GIN_SIG_BASE) +
               static_cast<ncclGinSignal_t>((num_sms + sm_id) * static_cast<uint32_t>(kNumNodes) +
                                            static_cast<uint32_t>(node_id));
    };
    auto rdma_picked_sig_r_index = [&](int dst_node) -> ncclGinSignal_t {
        return static_cast<ncclGinSignal_t>(PACE_SG_GIN_SIG_BASE) +
               static_cast<ncclGinSignal_t>((num_sms + sm_id) * static_cast<uint32_t>(kNumNodes) +
                                            static_cast<uint32_t>(dst_node));
    };

    if constexpr (kNumNodes == 1 && kNlr == 1) {
        if (sm_units > 0 && threadIdx.x < kWgThreads) {
            pace_sg::sg_v8_self_copy<kInMode, kScatterDim, kNumRanks, 4, kWgThreads, kL2StageKeep>(
                static_cast<int>(threadIdx.x), out_ptr, in_ptr, 0,
                sh_start, sm_units, total_sh, S_chunk, H_chunk, in_D_bytes,
                in_stride_s, in_stride_h, d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
        }
    } else if constexpr (kNumNodes == 1 && kNlr >= 2) {
        // =========================================================================
        // Regime 1: Single-node / MNNVL (NVL4 / NVL16) — Direct-Thread v8.u32
        //   WG 0 (threads 0..kWgThreads-1): Send Workers (P2P push, bar 1 credit, bar 3 handoff)
        //   Post Warp (kPostWarp: kWgThreads..kWgThreads+31): Overlapped fence_acq_rel_sys + signal (bar 3)
        //   WG 1 (threads kRecvBaseTid..kRecvBaseTid+kWgThreads-1): OOO Recv Drain + Self (bar 2)
        // =========================================================================
        const int credit_R =
            (kCreditRingOverride > 0 && kCreditRingOverride < R) ? kCreditRingOverride : R;
        if (threadIdx.x < kWgThreads) {
            const int send_tid = static_cast<int>(threadIdx.x);
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                size_t u0 = 0, nu = 0;
                get_slot_range(slot_idx, u0, nu);
                const size_t valid_bytes = nu * in_D_bytes;
                const int batch_sz = select_signal_batch(kNlr - 1, valid_bytes);
                if (batch_sz == 1) {
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int dst_peer = pick_nvl_dst(p);
                        if (gslot >= static_cast<size_t>(credit_R)) {
                            if (send_tid == 0) {
                                wait_sig_geq(c1_picked_ld_ptr(0, dst_peer),
                                             gslot + 1 - static_cast<size_t>(credit_R),
                                             rank, sm_id, dst_peer, "nvl_picked");
                            }
                            WG_BAR_SYNC(1, kWgThreads);
                        }
                        uint8_t* dst_buf = peer_send_st_ptr(0, gslot, dst_peer, valid_bytes);
                        pace_sg::sg_v8_pack_in<kInMode, kScatterDim, 4, kL2StageKeep, kWgThreads, kL2StageKeep>(
                            send_tid, dst_buf, in_ptr, dst_peer, u0, nu, total_sh,
                            S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                            d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                        if constexpr (kPostWarp) {
                            WG_BAR_SYNC(3, kWgThreads + 32);
                        } else {
                            WG_BAR_SYNC(1, kWgThreads);
                            if (send_tid == 0) {
                                st_release_sys_global(c1_done_st_ptr(0, dst_peer), gslot + 1);
                            }
                        }
                    }
                } else {
                    for (int b_start = 0; b_start < kNlr - 1; b_start += batch_sz) {
                        const int b_end = (b_start + batch_sz < kNlr - 1) ? (b_start + batch_sz) : (kNlr - 1);
                        if (gslot >= static_cast<size_t>(credit_R)) {
                            if (warp_id == 0) {
                                const uint64_t want = gslot + 1 - static_cast<size_t>(credit_R);
                                for (int p = b_start + static_cast<int>(lane_id); p < b_end; p += 32) {
                                    const int dst_peer = pick_nvl_dst(p);
                                    wait_sig_geq(c1_picked_ld_ptr(0, dst_peer), want,
                                                 rank, sm_id, dst_peer, "nvl_picked");
                                }
                                __syncwarp();
                            }
                            WG_BAR_SYNC(1, kWgThreads);
                        }
                        for (int p = b_start; p < b_end; ++p) {
                            const int dst_peer = pick_nvl_dst(p);
                            uint8_t* dst_buf = peer_send_st_ptr(0, gslot, dst_peer, valid_bytes);
                            pace_sg::sg_v8_pack_in<kInMode, kScatterDim, 4, kL2StageKeep, kWgThreads, kL2StageKeep>(
                                send_tid, dst_buf, in_ptr, dst_peer, u0, nu, total_sh,
                                S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                                d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                        }
                        if constexpr (kPostWarp) {
                            WG_BAR_SYNC(3, kWgThreads + 32);
                        } else {
                            WG_BAR_SYNC(1, kWgThreads);
                            if (warp_id == 0) {
                                if (lane_id == 0) {
                                    fence_release_sys();
                                }
                                __syncwarp();
                                for (int p = b_start + static_cast<int>(lane_id); p < b_end; p += 32) {
                                    const int dst_peer = pick_nvl_dst(p);
                                    st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), gslot + 1);
                                }
                                __syncwarp();
                            }
                        }
                    }
                }
            }
            if constexpr (kPostWarp) {
                WG_BAR_SYNC(3, kWgThreads + 32);
            }
            if constexpr (!kNoExitAck) {
                if (seg_batch > 0 && warp_id == 0) {
                    const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                    for (int p = static_cast<int>(lane_id); p < kNlr - 1; p += 32) {
                        const int dst_peer = pick_nvl_dst(p);
                        wait_sig_geq(c1_picked_ld_ptr(0, dst_peer), end_slot,
                                     rank, sm_id, dst_peer, "nvl_picked_exit");
                    }
                    __syncwarp();
                }
            }
        } else if (kPostWarp && threadIdx.x < kRecvBaseTid) {
            if constexpr (kPostWarp) {
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    size_t u0 = 0, nu = 0;
                    get_slot_range(slot_idx, u0, nu);
                    const size_t valid_bytes = nu * in_D_bytes;
                    const int batch_sz = select_signal_batch(kNlr - 1, valid_bytes);
                    if (batch_sz == 1) {
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int dst_peer = pick_nvl_dst(p);
                            WG_BAR_SYNC(3, kWgThreads + 32);
                            if (lane_id == 0) {
                                fence_acq_rel_sys();
                                st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), gslot + 1);
                            }
                            __syncwarp();
                        }
                    } else {
                        for (int b_start = 0; b_start < kNlr - 1; b_start += batch_sz) {
                            const int b_end = (b_start + batch_sz < kNlr - 1) ? (b_start + batch_sz) : (kNlr - 1);
                            WG_BAR_SYNC(3, kWgThreads + 32);
                            if (lane_id == 0) {
                                fence_acq_rel_sys();
                            }
                            __syncwarp();
                            for (int p = b_start + static_cast<int>(lane_id); p < b_end; p += 32) {
                                const int dst_peer = pick_nvl_dst(p);
                                st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), gslot + 1);
                            }
                            __syncwarp();
                        }
                    }
                }
                WG_BAR_SYNC(3, kWgThreads + 32);
            }
        } else {
            const int recv_tid = static_cast<int>(threadIdx.x) - kRecvBaseTid;
            size_t self_u_done = 0;
            const size_t self_chunk_u = steady_units;
            int p_cur = (local_rank + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNlr))) % kNlr;
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                size_t u0 = 0, nu = 0;
                get_slot_range(slot_idx, u0, nu);
                const size_t valid_bytes = nu * in_D_bytes;

                if constexpr (!kOooRecv) {
                    (void)p_cur;
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int src_peer = pick_nvl_src(p);
                        if (recv_tid == 0) {
                            wait_sig_geq(c2_got_ld_ptr(0, src_peer), gslot + 1,
                                         rank, sm_id, src_peer, "nvl_got");
                        }
                        WG_BAR_SYNC(2, kWgThreads);
                        const uint8_t* src_buf = my_send_ld_ptr(0, gslot, src_peer, valid_bytes);
                        pace_sg::sg_v8_unpack_out<kScatterDim, kNumRanks, 4, kWgThreads, kL2StageKeep>(
                            recv_tid, out_ptr, src_buf, src_peer, u0, nu, total_sh,
                            H_chunk, in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
                        WG_BAR_SYNC(2, kWgThreads);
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
                                    if (self_u_done < sm_units) {
                                        chosen = -2;
                                        break;
                                    }
                                    if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                        printf("[rank %d sm %u] sg_dt nvl_got stuck slot=%d gslot=%lu pend=0x%x\n",
                                               rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), pending_mask);
                                        __trap();
                                    }
                                }
                            }
                            s_recv_cmd = chosen;
                        }
                        WG_BAR_SYNC(2, kWgThreads);
                        const int cmd = s_recv_cmd;
                        if (cmd == -2) {
                            const size_t rem_u = sm_units - self_u_done;
                            const size_t chunk_nu = (self_chunk_u < rem_u) ? self_chunk_u : rem_u;
                            pace_sg::sg_v8_self_copy<kInMode, kScatterDim, kNumRanks, 4, kWgThreads, kL2StageKeep>(
                                recv_tid, out_ptr, in_ptr, local_rank,
                                sh_start + self_u_done, chunk_nu, total_sh,
                                S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                                d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                            self_u_done += chunk_nu;
                            WG_BAR_SYNC(2, kWgThreads);
                        } else {
                            const uint8_t* src_buf = my_send_ld_ptr(0, gslot, cmd, valid_bytes);
                            pace_sg::sg_v8_unpack_out<kScatterDim, kNumRanks, 4, kWgThreads, kL2StageKeep>(
                                recv_tid, out_ptr, src_buf, cmd, u0, nu, total_sh,
                                H_chunk, in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
                            WG_BAR_SYNC(2, kWgThreads);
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
                                    if (self_u_done < sm_units) {
                                        chosen = -2;
                                        break;
                                    }
                                    if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                        printf("[rank %d sm %u] sg_dt nvl_got stuck slot=%d gslot=%lu rem=%d\n",
                                               rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), peers_rem);
                                        __trap();
                                    }
                                }
                            }
                            s_recv_cmd = chosen;
                        }
                        WG_BAR_SYNC(2, kWgThreads);
                        const int cmd = s_recv_cmd;
                        if (cmd == -2) {
                            const size_t rem_u = sm_units - self_u_done;
                            const size_t chunk_nu = (self_chunk_u < rem_u) ? self_chunk_u : rem_u;
                            pace_sg::sg_v8_self_copy<kInMode, kScatterDim, kNumRanks, 4, kWgThreads, kL2StageKeep>(
                                recv_tid, out_ptr, in_ptr, local_rank,
                                sh_start + self_u_done, chunk_nu, total_sh,
                                S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                                d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                            self_u_done += chunk_nu;
                            WG_BAR_SYNC(2, kWgThreads);
                        } else {
                            const uint8_t* src_buf = my_send_ld_ptr(0, gslot, cmd, valid_bytes);
                            pace_sg::sg_v8_unpack_out<kScatterDim, kNumRanks, 4, kWgThreads, kL2StageKeep>(
                                recv_tid, out_ptr, src_buf, cmd, u0, nu, total_sh,
                                H_chunk, in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
                            WG_BAR_SYNC(2, kWgThreads);
                            if (recv_tid == 0) {
                                st_release_sys_global(c2_ack_st_ptr(0, cmd), gslot + 1);
                            }
                            --peers_rem;
                        }
                    }
                }
            }
            if (self_u_done < sm_units) {
                pace_sg::sg_v8_self_copy<kInMode, kScatterDim, kNumRanks, 4, kWgThreads, kL2StageKeep>(
                    recv_tid, out_ptr, in_ptr, local_rank,
                    sh_start + self_u_done, sm_units - self_u_done, total_sh,
                    S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                    d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
            }
        }
    } else if constexpr (kNumNodes > 1 && kNlr == 1) {
        // =========================================================================
        // Regime 2: Pure RDMA (rdma2x4) — 512T/576T Direct-Thread v8.u32 + Lead-in
        //   WG 0 (threads 0..kWgThreads-1):            256T Direct-Thread Staging
        //   TX GIN-Post Warp (kPostWarp: 32T):         Dedicated Async TX GIN-Post (gin_tx.put)
        //   RX GIN-Post Warp (kPostWarp: 32T):         Dedicated Async RX-ACK Post (gin_rx.signal)
        //   WG 1 (threads kRecvBaseTid..end):          256T OOO Recv Drain + Delayed Self
        //   GIN polarity: data put & data readSignal on gin_tx; ACK signal & ACK readSignal on gin_rx!
        // =========================================================================
        constexpr bool kRdmaStreamLd = !kL2StageKeep;
        ncclTeam world = ncclTeamWorld(dev_comm);
        ncclGin gin_tx = make_gin_tx(dev_comm, sm_id, num_sms);
        ncclGin gin_rx = make_gin_rx(dev_comm, sm_id, num_sms);

        if (threadIdx.x < kWgThreads) {
            const int send_tid = static_cast<int>(threadIdx.x);
            uint32_t tx_q_head = 0u;
            (void)tx_q_head;
            if (seg_batch == 0 && send_tid == 0) {
                pace_sg::sg_st_release_cta_u32(&s_rdma_started, 1u);
            }
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                size_t u0 = 0, nu = 0;
                get_slot_range(slot_idx, u0, nu);
                const size_t valid_bytes = nu * in_D_bytes;

                for (int n = 0; n < kNumNodes - 1; ++n) {
                    const int dst_node = pick_rdma_dst(n);
                    if (gslot >= static_cast<size_t>(R)) {
                        if (send_tid == 0) {
                            LOOP_READ_GIN_SIGNAL_64GE(
                                gslot + 1 - static_cast<size_t>(R),
                                gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)),
                                dst_node, sm_id);
                        }
                        WG_BAR_SYNC(1, kWgThreads);
                    }
                    uint8_t* stage_buf = gin_win_ptr + rdma_send_base_off(dst_node, gslot);
                    pace_sg::sg_v8_pack_in<kInMode, kScatterDim, 4, kL2StageKeep, kWgThreads, kRdmaStreamLd>(
                        send_tid, stage_buf, in_ptr, dst_node, u0, nu, total_sh,
                        S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                        d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                    WG_BAR_SYNC(1, kWgThreads);
                    if (send_tid == 0) {
                        if constexpr (kPostWarp) {
                            pace_sg::sg_gin_tx_push(
                                &s_dt_tx_q, tx_q_head, gslot, dst_node, static_cast<uint32_t>(valid_bytes));
                        } else {
                            fence_release_sys();
                            gin_lock_opt(&s_gin_lock);
                            gin_tx.put(world, dst_node,
                                       gin_win, rdma_recv_base_off(node_id, gslot),
                                       gin_win, rdma_send_base_off(dst_node, gslot),
                                       valid_bytes,
                                       ncclGin_SignalInc{rdma_ready_sig_w_index()},
                                       ncclGin_None{},
                                       ncclCoopThread{},
                                       ncclGin_None{},
                                       cuda::thread_scope_system,
                                       cuda::thread_scope_system,
                                       kGinOptFlags);
                            if constexpr (kGinSkipCredit) {
                                if (n + 1 == kNumNodes - 1 &&
                                    (gslot & static_cast<size_t>(255)) == static_cast<size_t>(255)) {
                                    gin_tx.flush(ncclCoopThread{});
                                }
                            }
                            gin_unlock_opt(&s_gin_lock);
                        }
                        if (slot_idx == 0 && n == 0) {
                            pace_sg::sg_st_release_cta_u32(&s_rdma_started, 1u);
                        }
                    }
                }
            }
            if (send_tid == 0) {
                if constexpr (kPostWarp) {
                    pace_sg::sg_gin_tx_push(&s_dt_tx_q, tx_q_head, 0ULL, -1, 0u);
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
                                LOOP_READ_GIN_SIGNAL_64GE(
                                    end_slot,
                                    gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)),
                                    dst_node, sm_id);
                            }
                        }
                    }
                }
            }
        } else if (kPostWarp && threadIdx.x < kWgThreads + 32) {
            if constexpr (kPostWarp) {
                if (lane_id == 0) {
                    uint32_t tx_q_tail = 0u;
                    uint32_t tx_flush_cnt = 0u;
                    (void)tx_flush_cnt;
                    while (true) {
                        const pace_sg::SgGinTxTask tx_task = pace_sg::sg_gin_tx_pop(&s_dt_tx_q, tx_q_tail);
                        if (tx_task.dst_node < 0) break;
                        fence_release_sys();
                        gin_lock_opt(&s_gin_lock);
                        gin_tx.put(world, tx_task.dst_node,
                                   gin_win, rdma_recv_base_off(node_id, tx_task.gslot),
                                   gin_win, rdma_send_base_off(tx_task.dst_node, tx_task.gslot),
                                   static_cast<size_t>(tx_task.nbytes),
                                   ncclGin_SignalInc{rdma_ready_sig_w_index()},
                                   ncclGin_None{},
                                   ncclCoopThread{},
                                   ncclGin_None{},
                                   cuda::thread_scope_system,
                                   cuda::thread_scope_system,
                                   kGinOptFlags);
                        if constexpr (kGinSkipCredit) {
                            if ((tx_task.gslot & static_cast<uint64_t>(255)) == static_cast<uint64_t>(255)) {
                                if (++tx_flush_cnt == static_cast<uint32_t>(kRemNodes)) {
                                    gin_tx.flush(ncclCoopThread{});
                                    tx_flush_cnt = 0u;
                                }
                            }
                        }
                        gin_unlock_opt(&s_gin_lock);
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
                                LOOP_READ_GIN_SIGNAL_64GE(
                                    end_slot,
                                    gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)),
                                    dst_node, sm_id);
                            }
                        }
                    }
                }
            }
        } else if (kPostWarp && threadIdx.x < kRecvBaseTid) {
            if constexpr (kPostWarp) {
                if (lane_id == 0) {
                    uint32_t rx_q_tail = 0u;
                    uint32_t rx_ops = 0u;
                    (void)rx_ops;
                    while (true) {
                        const pace_sg::SgGinRxTask rx_task = pace_sg::sg_gin_rx_pop(&s_dt_rx_q, rx_q_tail);
                        if (rx_task.src_node < 0) break;
                        fence_release_sys();
                        gin_lock_opt(&s_gin_lock);
                        if (rx_task.cnt == 1u) {
                            sg_dt_gin_signal_opt(gin_rx, world, rx_task.src_node,
                                                 ncclGin_SignalInc{rdma_picked_sig_w_index()});
                        } else {
                            sg_dt_gin_signal_opt(gin_rx, world, rx_task.src_node,
                                                 ncclGin_SignalAdd{rdma_picked_sig_w_index(), static_cast<uint64_t>(rx_task.cnt)});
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
        } else {
            const int recv_tid = static_cast<int>(threadIdx.x) - kRecvBaseTid;
            uint32_t rx_q_head = 0u;
            (void)rx_q_head;
            size_t self_u_done = 0;
            const size_t self_chunk_u = steady_units;
            const int eff_coalesce = (kRdmaAckCoalesce < ((R / 2) > 1 ? (R / 2) : 1))
                ? kRdmaAckCoalesce : ((R / 2) > 1 ? (R / 2) : 1);
            int ack_pending_cnt[kNumNodes];
            for (int i = 0; i < kNumNodes; ++i) {
                ack_pending_cnt[i] = 0;
            }
            int n_cur = (node_id + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNodes))) % kNumNodes;

            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                size_t u0 = 0, nu = 0;
                get_slot_range(slot_idx, u0, nu);
                const size_t valid_bytes = nu * in_D_bytes;

                if constexpr (!kOooRecv) {
                    (void)n_cur;
                    for (int n = 0; n < kNumNodes - 1; ++n) {
                        const int src_node = pick_rdma_src(n);
                        if (recv_tid == 0) {
                            LOOP_READ_GIN_SIGNAL_64GE(
                                gslot + 1,
                                gin_tx.readSignal(rdma_ready_sig_r_index(src_node)),
                                src_node, sm_id);
                        }
                        WG_BAR_SYNC(2, kWgThreads);
                        const uint8_t* src_buf = my_recv_ptr(src_node, 0, gslot, valid_bytes);
                        pace_sg::sg_v8_unpack_out<kScatterDim, kNumRanks, 4, kWgThreads, kRdmaStreamLd>(
                            recv_tid, out_ptr, src_buf, src_node, u0, nu, total_sh,
                            H_chunk, in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
                        WG_BAR_SYNC(2, kWgThreads);
                        if (recv_tid == 0) {
                            int cnt = ++ack_pending_cnt[src_node];
                            if (cnt >= eff_coalesce || (slot_idx + 1 == seg_batch)) {
                                ack_pending_cnt[src_node] = 0;
                                if constexpr (kPostWarp) {
                                    pace_sg::sg_gin_rx_push(&s_dt_rx_q, rx_q_head, src_node, static_cast<uint32_t>(cnt));
                                } else {
                                    fence_release_sys();
                                    gin_lock_opt(&s_gin_lock);
                                    if (cnt == 1) {
                                        sg_dt_gin_signal_opt(gin_rx, world, src_node,
                                                             ncclGin_SignalInc{rdma_picked_sig_w_index()});
                                    } else {
                                        sg_dt_gin_signal_opt(gin_rx, world, src_node,
                                                             ncclGin_SignalAdd{rdma_picked_sig_w_index(), static_cast<uint64_t>(cnt)});
                                    }
                                    gin_unlock_opt(&s_gin_lock);
                                }
                            }
                        }
                    }
                } else {
                    pace_sg::SgBitset<kNodeWords> done_bits;
                    done_bits.clear();
                    done_bits.set(node_id);
                    int nodes_rem = kNumNodes - 1;
                    while (nodes_rem > 0) {
                        if (recv_tid == 0) {
                            int chosen = -1;
                            auto bt = clock64();
                            while (chosen == -1) {
                                for (int k = 0; k < kNumNodes; ++k) {
                                    const int cand = (n_cur + k) % kNumNodes;
                                    if (done_bits.test(cand)) continue;
                                    if (gin_tx.readSignal(rdma_ready_sig_r_index(cand)) >= gslot + 1) {
                                        done_bits.set(cand);
                                        n_cur = (cand + 1 < kNumNodes) ? (cand + 1) : 0;
                                        chosen = cand;
                                        break;
                                    }
                                }
                                if (chosen == -1) {
                                    if (self_u_done < sm_units &&
                                        pace_sg::sg_ld_acquire_cta_u32(&s_rdma_started) != 0u) {
                                        chosen = -2;
                                        break;
                                    }
                                    if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                        printf("[rank %d sm %u] sg_dt rdma_ready stuck slot=%d gslot=%lu rem=%d\n",
                                               rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), nodes_rem);
                                        __trap();
                                    }
                                }
                            }
                            s_recv_cmd = chosen;
                        }
                        WG_BAR_SYNC(2, kWgThreads);
                        const int cmd = s_recv_cmd;
                        if (cmd == -2) {
                            const size_t rem_u = sm_units - self_u_done;
                            const size_t chunk_nu = (self_chunk_u < rem_u) ? self_chunk_u : rem_u;
                            pace_sg::sg_v8_self_copy<kInMode, kScatterDim, kNumRanks, 4, kWgThreads, kRdmaStreamLd>(
                                recv_tid, out_ptr, in_ptr, node_id,
                                sh_start + self_u_done, chunk_nu, total_sh,
                                S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                                d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                            self_u_done += chunk_nu;
                            WG_BAR_SYNC(2, kWgThreads);
                        } else {
                            const uint8_t* src_buf = my_recv_ptr(cmd, 0, gslot, valid_bytes);
                            pace_sg::sg_v8_unpack_out<kScatterDim, kNumRanks, 4, kWgThreads, kRdmaStreamLd>(
                                recv_tid, out_ptr, src_buf, cmd, u0, nu, total_sh,
                                H_chunk, in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
                            WG_BAR_SYNC(2, kWgThreads);
                            if (recv_tid == 0) {
                                int cnt = ++ack_pending_cnt[cmd];
                                if (cnt >= eff_coalesce || (slot_idx + 1 == seg_batch)) {
                                    ack_pending_cnt[cmd] = 0;
                                    if constexpr (kPostWarp) {
                                        pace_sg::sg_gin_rx_push(&s_dt_rx_q, rx_q_head, cmd, static_cast<uint32_t>(cnt));
                                    } else {
                                        fence_release_sys();
                                        gin_lock_opt(&s_gin_lock);
                                        if (cnt == 1) {
                                            sg_dt_gin_signal_opt(gin_rx, world, cmd,
                                                                 ncclGin_SignalInc{rdma_picked_sig_w_index()});
                                        } else {
                                            sg_dt_gin_signal_opt(gin_rx, world, cmd,
                                                                 ncclGin_SignalAdd{rdma_picked_sig_w_index(), static_cast<uint64_t>(cnt)});
                                        }
                                        gin_unlock_opt(&s_gin_lock);
                                    }
                                }
                            }
                            --nodes_rem;
                        }
                    }
                }
                if constexpr (!kPostWarp && kGinSkipCredit && kGinSplitCtx) {
                    if (recv_tid == 0 && (gslot & static_cast<size_t>(255)) == static_cast<size_t>(255)) {
                        gin_rx.flush(ncclCoopThread{});
                    }
                }
            }
            if (recv_tid == 0) {
                if constexpr (kPostWarp) {
                    pace_sg::sg_gin_rx_push(&s_dt_rx_q, rx_q_head, -1, 0u);
                }
            }
            if (self_u_done < sm_units) {
                pace_sg::sg_v8_self_copy<kInMode, kScatterDim, kNumRanks, 4, kWgThreads, kRdmaStreamLd>(
                    recv_tid, out_ptr, in_ptr, node_id,
                    sh_start + self_u_done, sm_units - self_u_done, total_sh,
                    S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                    d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
            }
        }
    } else {
        // =========================================================================
        // Regime 3: Hierarchical NVLink + IB (ib2x4) — Direct-Thread v8.u32
        //   WG 0 (threads 0..kWgThreads-1):            Remote-First NVL Stage + Local NVL Push
        //   WG 1 (threads kWgThreads..kWorkerThreads): Unified OOO RDMA + NVL Recv Drain + Self
        //   Warp kCordSendWarp:                        32T GIN RDMA Send Coordinator
        //   Warp kCordAckWarp:                         32T GIN RDMA ACK Coordinator
        //   GIN polarity: data put & data readSignal on gin_tx; ACK signal & ACK readSignal on gin_rx!
        // =========================================================================
        ncclTeam world = ncclTeamWorld(dev_comm);
        ncclGin gin_tx = make_gin_tx(dev_comm, sm_id, num_sms);
        ncclGin gin_rx = make_gin_rx(dev_comm, sm_id, num_sms);

        if (threadIdx.x < kWgThreads) {
            const int send_tid = static_cast<int>(threadIdx.x);
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                size_t u0 = 0, nu = 0;
                get_slot_range(slot_idx, u0, nu);
                const size_t valid_sub_bytes = nu * in_D_bytes;

                // Phase A: Remote nodes FIRST so NIC begins transmitting within < 0.6 us
                for (int n = 0; n < kNumNodes - 1; ++n) {
                    const int dst_node = pick_rdma_dst(n);
                    if (gslot >= static_cast<size_t>(R)) {
                        if (warp_id == 0) {
                            for (int dl = static_cast<int>(lane_id); dl < kNlr; dl += 32) {
                                wait_sig_geq(c1_picked_ld_ptr(dst_node, dl), gslot + 1 - static_cast<size_t>(R),
                                             rank, sm_id, dst_node * kNlr + dl, "hier_rem_picked");
                            }
                            __syncwarp();
                        }
                        WG_BAR_SYNC(1, kWgThreads);
                    }
                    for (int k = 0; k < kNlr; ++k) {
                        const int dst_local = (local_rank + k) % kNlr;
                        const int dst_rank = dst_node * kNlr + dst_local;
                        uint8_t* dst_buf = peer_send_st_ptr(dst_node, gslot, dst_local, valid_sub_bytes);
                        pace_sg::sg_v8_pack_in<kInMode, kScatterDim, 4, kL2StageKeep, kWgThreads>(
                            send_tid, dst_buf, in_ptr, dst_rank, u0, nu, total_sh,
                            S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                            d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                    }
                    WG_BAR_SYNC(1, kWgThreads);
                    if (warp_id == 0) {
                        if (lane_id == 0) {
                            fence_release_sys();
                        }
                        __syncwarp();
                        for (int dl = static_cast<int>(lane_id); dl < kNlr; dl += 32) {
                            st_relaxed_sys_global(c1_done_st_ptr(dst_node, dl), gslot + 1);
                        }
                        __syncwarp();
                    }
                }

                // Phase B: Local NVLink peers while RDMA is in flight
                if (gslot >= static_cast<size_t>(R)) {
                    if (warp_id == 0) {
                        for (int p = static_cast<int>(lane_id); p < kNlr - 1; p += 32) {
                            const int dst_local = pick_nvl_dst(p);
                            wait_sig_geq(c1_picked_ld_ptr(node_id, dst_local), gslot + 1 - static_cast<size_t>(R),
                                         rank, sm_id, dst_local, "hier_loc_picked");
                        }
                        __syncwarp();
                    }
                    WG_BAR_SYNC(1, kWgThreads);
                }
                for (int p = 0; p < kNlr - 1; ++p) {
                    const int dst_local = pick_nvl_dst(p);
                    const int dst_rank = node_id * kNlr + dst_local;
                    // Local NVLink peers are drained and ACKed out-of-order independently, so each
                    // local sender must occupy a fixed slot_bytes-strided lane to avoid partial-tail overlap.
                    uint8_t* dst_buf = peer_send_st_ptr(node_id, gslot, dst_local, slot_bytes);
                    pace_sg::sg_v8_pack_in<kInMode, kScatterDim, 4, kL2StageKeep, kWgThreads>(
                        send_tid, dst_buf, in_ptr, dst_rank, u0, nu, total_sh,
                        S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                        d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                }
                WG_BAR_SYNC(1, kWgThreads);
                if (warp_id == 0) {
                    if (lane_id == 0) {
                        fence_release_sys();
                    }
                    __syncwarp();
                    for (int p = static_cast<int>(lane_id); p < kNlr - 1; p += 32) {
                        const int dst_local = pick_nvl_dst(p);
                        st_relaxed_sys_global(c1_done_st_ptr(node_id, dst_local), gslot + 1);
                    }
                    __syncwarp();
                }
            }
            if constexpr (!kNoExitAck) {
                if (seg_batch > 0 && warp_id == 0) {
                    const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                    for (int n = 0; n < kNumNodes; ++n) {
                        for (int dl = static_cast<int>(lane_id); dl < kNlr; dl += 32) {
                            if (n == node_id && dl == local_rank) continue;
                            wait_sig_geq(c1_picked_ld_ptr(n, dl), end_slot,
                                         rank, sm_id, n * kNlr + dl, "hier_picked_exit");
                        }
                        __syncwarp();
                    }
                }
            }
        } else if (threadIdx.x < kWorkerThreads) {
            const int recv_tid = static_cast<int>(threadIdx.x) - kWgThreads;
            size_t self_u_done = 0;
            const size_t self_chunk_u = steady_units;
            const int eff_coalesce = (kRdmaAckCoalesce < ((R / 2) > 1 ? (R / 2) : 1))
                ? kRdmaAckCoalesce : ((R / 2) > 1 ? (R / 2) : 1);
            int ack_pending_cnt[kNumNodes];
            for (int i = 0; i < kNumNodes; ++i) {
                ack_pending_cnt[i] = 0;
            }
            int p_cur = (local_rank + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNlr))) % kNlr;
            int n_cur = (node_id + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNodes))) % kNumNodes;

            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                size_t u0 = 0, nu = 0;
                get_slot_range(slot_idx, u0, nu);
                const size_t valid_sub_bytes = nu * in_D_bytes;

                pace_sg::SgBitset<kNlrWords> loc_done;
                loc_done.clear();
                loc_done.set(local_rank);
                pace_sg::SgBitset<kNodeWords> rem_done;
                rem_done.clear();
                rem_done.set(node_id);
                int loc_rem = kNlr - 1;
                int rem_rem = kNumNodes - 1;

                while (loc_rem > 0 || rem_rem > 0) {
                    if (recv_tid == 0) {
                        int chosen = -1;
                        auto bt = clock64();
                        while (chosen == -1) {
                            // Prioritize draining arrived RDMA nodes to free RDMA ring slots immediately
                            if (rem_rem > 0) {
                                for (int k = 0; k < kNumNodes; ++k) {
                                    const int cand = (n_cur + k) % kNumNodes;
                                    if (rem_done.test(cand)) continue;
                                    if (gin_tx.readSignal(rdma_ready_sig_r_index(cand)) >= gslot + 1) {
                                        rem_done.set(cand);
                                        n_cur = (cand + 1 < kNumNodes) ? (cand + 1) : 0;
                                        chosen = kCmdRemoteBase + cand;
                                        break;
                                    }
                                }
                            }
                            if (chosen == -1 && loc_rem > 0) {
                                for (int k = 0; k < kNlr; ++k) {
                                    const int cand = (p_cur + k) % kNlr;
                                    if (loc_done.test(cand)) continue;
                                    if (ld_acquire_sys_global(c2_got_ld_ptr(node_id, cand)) >= gslot + 1) {
                                        loc_done.set(cand);
                                        p_cur = (cand + 1 < kNlr) ? (cand + 1) : 0;
                                        chosen = cand;
                                        break;
                                    }
                                }
                            }
                            if (chosen == -1) {
                                if (self_u_done < sm_units) {
                                    chosen = -2;
                                    break;
                                }
                                if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                    printf("[rank %d sm %u] sg_dt hier recv stuck slot=%d gslot=%lu loc=%d rem=%d\n",
                                           rank, sm_id, slot_idx, static_cast<unsigned long>(gslot), loc_rem, rem_rem);
                                    __trap();
                                }
                            }
                        }
                        s_recv_cmd = chosen;
                    }
                    WG_BAR_SYNC(2, kWgThreads);
                    const int cmd = s_recv_cmd;
                    if (cmd == -2) {
                        const size_t rem_u = sm_units - self_u_done;
                        const size_t chunk_nu = (self_chunk_u < rem_u) ? self_chunk_u : rem_u;
                        pace_sg::sg_v8_self_copy<kInMode, kScatterDim, kNumRanks, 4, kWgThreads>(
                            recv_tid, out_ptr, in_ptr, rank,
                            sh_start + self_u_done, chunk_nu, total_sh,
                            S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                            d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                        self_u_done += chunk_nu;
                        WG_BAR_SYNC(2, kWgThreads);
                    } else if (cmd >= kCmdRemoteBase) {
                        const int src_node = cmd - kCmdRemoteBase;
                        for (int sl = 0; sl < kNlr; ++sl) {
                            const int src_rank = src_node * kNlr + sl;
                            const uint8_t* src_buf = my_recv_ptr(src_node, sl, gslot, valid_sub_bytes);
                            pace_sg::sg_v8_unpack_out<kScatterDim, kNumRanks, 4, kWgThreads>(
                                recv_tid, out_ptr, src_buf, src_rank, u0, nu, total_sh,
                                H_chunk, in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
                        }
                        WG_BAR_SYNC(2, kWgThreads);
                        if (recv_tid == 0) {
                            int cnt = ++ack_pending_cnt[src_node];
                            if (cnt >= eff_coalesce || (slot_idx + 1 == seg_batch)) {
                                ack_pending_cnt[src_node] = 0;
                                fence_release_sys();
                                gin_lock_opt(&s_gin_lock);
                                const int remote_peer = src_node * kNlr + local_rank;
                                if (cnt == 1) {
                                    sg_dt_gin_signal_opt(gin_rx, world, remote_peer,
                                                         ncclGin_SignalInc{rdma_picked_sig_w_index()});
                                } else {
                                    sg_dt_gin_signal_opt(gin_rx, world, remote_peer,
                                                         ncclGin_SignalAdd{rdma_picked_sig_w_index(), static_cast<uint64_t>(cnt)});
                                }
                                gin_unlock_opt(&s_gin_lock);
                            }
                        }
                        --rem_rem;
                    } else {
                        const int src_local = cmd;
                        const int src_rank = node_id * kNlr + src_local;
                        const uint8_t* src_buf = my_send_ld_ptr(node_id, gslot, src_local, slot_bytes);
                        pace_sg::sg_v8_unpack_out<kScatterDim, kNumRanks, 4, kWgThreads>(
                            recv_tid, out_ptr, src_buf, src_rank, u0, nu, total_sh,
                            H_chunk, in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
                        WG_BAR_SYNC(2, kWgThreads);
                        if (recv_tid == 0) {
                            st_release_sys_global(c2_ack_st_ptr(node_id, src_local), gslot + 1);
                        }
                        --loc_rem;
                    }
                }
                if constexpr (kGinSkipCredit && kGinSplitCtx) {
                    if (recv_tid == 0 && (gslot & static_cast<size_t>(255)) == static_cast<size_t>(255)) {
                        gin_rx.flush(ncclCoopThread{});
                    }
                }
            }
            if (self_u_done < sm_units) {
                pace_sg::sg_v8_self_copy<kInMode, kScatterDim, kNumRanks, 4, kWgThreads>(
                    recv_tid, out_ptr, in_ptr, rank,
                    sh_start + self_u_done, sm_units - self_u_done, total_sh,
                    S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                    d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
            }
        } else if (warp_id == kCordSendWarp) {
            // GIN RDMA Send Coordinator (single contiguous rail-aligned WQE per slot!)
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                size_t u0 = 0, nu = 0;
                get_slot_range(slot_idx, u0, nu);
                const size_t total_put_bytes = static_cast<size_t>(kNlr) * nu * in_D_bytes;

                for (int n = 0; n < kNumNodes - 1; ++n) {
                    const int dst_node = pick_rdma_dst(n);
                    for (int sl = static_cast<int>(lane_id); sl < kNlr; sl += 32) {
                        wait_sig_geq(c2_got_ld_ptr(dst_node, sl), gslot + 1,
                                     rank, sm_id, sl, "hier_cord_got");
                    }
                    __syncwarp();
                    if (lane_id == 0) {
                        if (gslot >= static_cast<size_t>(R)) {
                            LOOP_READ_GIN_SIGNAL_64GE(
                                gslot + 1 - static_cast<size_t>(R),
                                gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)),
                                dst_node, sm_id);
                        }
                        fence_release_sys();
                        gin_lock_opt(&s_gin_lock);
                        gin_tx.put(world, dst_node * kNlr + local_rank,
                                   gin_win, rdma_recv_base_off(node_id, gslot),
                                   gin_win, rdma_send_base_off(dst_node, gslot),
                                   total_put_bytes,
                                   ncclGin_SignalInc{rdma_ready_sig_w_index()},
                                   ncclGin_None{},
                                   ncclCoopThread{},
                                   ncclGin_None{},
                                   cuda::thread_scope_system,
                                   cuda::thread_scope_system,
                                   kGinOptFlags);
                        if constexpr (kGinSkipCredit) {
                            if (n + 1 == kNumNodes - 1 &&
                                (gslot & static_cast<size_t>(255)) == static_cast<size_t>(255)) {
                                gin_tx.flush(ncclCoopThread{});
                            }
                        }
                        gin_unlock_opt(&s_gin_lock);
                    }
                    __syncwarp();
                }
            }
            if (lane_id == 0 && seg_batch > 0) {
                if constexpr (!kRdmaFastFlush || !kNoExitAck) {
                    gin_lock_opt(&s_gin_lock);
                    gin_tx.flush(ncclCoopThread{});
                    gin_unlock_opt(&s_gin_lock);
                }
            }
        } else if (warp_id == kCordAckWarp) {
            // Warp 17: GIN RDMA ACK Coordinator (broadcasts remote rdma_picked to local c2_ack)
            uint64_t last_ack[kNumNodes];
            for (int i = 0; i < kNumNodes; ++i) {
                last_ack[i] = 0ULL;
            }
            for (int n = 0; n < kNumNodes - 1; ++n) {
                const int dst_node = pick_rdma_dst(n);
                uint64_t cur = 0ULL;
                if (lane_id == 0) {
                    cur = ld_acquire_sys_global(c1_picked_ld_ptr(dst_node, local_rank));
                }
                last_ack[dst_node] = __shfl_sync(0xffffffffu, cur, 0);
            }
            const uint64_t target_end = gstart_id + static_cast<uint64_t>(seg_batch);
            const uint64_t min_target = kNoExitAck
                ? ((target_end > static_cast<uint64_t>(R)) ? (target_end - static_cast<uint64_t>(R)) : 0ULL)
                : target_end;
            auto bt = clock64();
            while (seg_batch > 0) {
                bool all_reached = true;
                bool progressed = false;
                for (int n = 0; n < kNumNodes - 1; ++n) {
                    const int dst_node = pick_rdma_dst(n);
                    uint64_t sig_val = last_ack[dst_node];
                    if (sig_val < target_end) {
                        if (lane_id == 0) {
                            sig_val = gin_rx.readSignal(rdma_picked_sig_r_index(dst_node));
                        }
                        sig_val = __shfl_sync(0xffffffffu, sig_val, 0);
                        if (sig_val > target_end) sig_val = target_end;
                    }
                    if (sig_val > last_ack[dst_node]) {
                        last_ack[dst_node] = sig_val;
                        for (int sl = static_cast<int>(lane_id); sl < kNlr; sl += 32) {
                            st_release_sys_global(c2_ack_st_ptr(dst_node, sl), sig_val);
                        }
                        __syncwarp();
                        progressed = true;
                    }
                    if (last_ack[dst_node] < min_target) {
                        all_reached = false;
                    }
                }
                if (all_reached) break;
                if (progressed) {
                    bt = clock64();
                } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                    if (lane_id == 0) {
                        printf("[rank %d sm %u] sg_dt hier ack_cord stuck min_target=%lu target_end=%lu\n",
                               rank, sm_id, static_cast<unsigned long>(min_target),
                               static_cast<unsigned long>(target_end));
                        __trap();
                    }
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        if constexpr (kNumNodes > 1 && kNlr == 1) {
            if (seg_batch > 0) {
                const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                for (int N = 0; N < kNumNodes; ++N) {
                    st_release_sys_global(c1_done_st_ptr(N, 0), end_slot);
                    st_release_sys_global(c2_ack_st_ptr(N, 0), end_slot);
                }
            }
        } else if constexpr (kNumNodes > 1 && kNlr > 1) {
            if (seg_batch > 0) {
                const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                st_na_global(c1_done_st_ptr(node_id, local_rank), end_slot);
                st_na_global(c2_ack_st_ptr(node_id, local_rank), end_slot);
            }
        }
        st_na_global(c1_gstart_ptr(), gstart_id + static_cast<uint64_t>(seg_batch));
    }
}
