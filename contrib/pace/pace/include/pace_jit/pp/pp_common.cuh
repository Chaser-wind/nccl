// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <nccl.h>
#include <nccl_device.h>
#include <nccl_device/coop.h>
#include <nccl_device/core.h>
#include <nccl_device/gin.h>
#include <pace_jit/configs.cuh>
#include <pace_jit/math.cuh>
#include <pace_jit/mem.cuh>

namespace pace_jit::pp {

template <typename T>
__device__ __forceinline__ T pp_min(T a, T b) {
    return a < b ? a : b;
}

constexpr int kMaxSmemGinBuckets = 64;

// Per-(peer, sm_id) cache-line-aligned signal block inside signal_buffer:
//   [0]: data_ready  (written remotely by peer's Send CTA, read locally by Recv CTA)
//   [1]: slot_ack    (written remotely by peer's Recv CTA, read locally by Send CTA)
//   [2]: send_seq    (local monotonic chunk sequence sent to peer by this CTA)
//   [3]: recv_seq    (local monotonic chunk sequence received from peer by this CTA)
//   [4..7]: padding to 64 bytes (1 cache line, zero false sharing)
constexpr int kSigStrideU64 = 8;
constexpr int kSigDataReadyOff = 0;
constexpr int kSigSlotAckOff = 1;
constexpr int kSigSendSeqOff = 2;
constexpr int kSigRecvSeqOff = 3;

constexpr uint32_t kTaskSysScope = 1u << 0;
constexpr uint32_t kTaskSentinel = 1u << 1;
constexpr uint32_t kTaskGinSend = 1u << 2;
constexpr uint32_t kTaskGinRecv = 1u << 3;
constexpr uint32_t kTaskGinFlushBefore = 1u << 4;
constexpr uint32_t kTaskGinWaitSlot = 1u << 5;
constexpr uint32_t kTaskGinFlushOnly = 1u << 6;
constexpr uint32_t kTaskGinSlotShift = 16u;
constexpr uint32_t kTaskGinSlotMask = 0xFFFFu;
constexpr uint64_t kGinChunkAdaptive = 1ull;
constexpr uint64_t kDefaultGinLeadSubBytes = 65536ull;  // 64 KiB lead-in sub-slot per SM
constexpr uint64_t kGinLeadMinOpBytes = 8ull << 20;     // Enable lead-in for >= 8 MiB ops

static_assert(sizeof(ncclGinRequest_t) == 2 * sizeof(uint64_t), "ncclGinRequest_t size mismatch");

// Must match host POD definitions in csrc/collective/pp/pp_sm.hpp byte-for-byte.
struct alignas(8) PPBucketState {
    uint64_t seq;
    int32_t op_idx;
    int32_t chunk_idx;
};
static_assert(sizeof(PPBucketState) == 16, "PPBucketState size mismatch");
using IntraBucketState = PPBucketState;

struct alignas(16) PPIntraOp {
    uint64_t ptr;
    uint64_t nbytes;
    int32_t peer_local;
    int32_t _pad;
};
static_assert(sizeof(PPIntraOp) == 32, "PPIntraOp size mismatch");

struct alignas(8) PPIntraPeerBucket {
    int32_t peer_local;
    int32_t op_offset;
    int32_t op_count;
    int32_t _pad;
};
static_assert(sizeof(PPIntraPeerBucket) == 16, "PPIntraPeerBucket size mismatch");

struct alignas(16) PPGinOp {
    uint64_t ptr;
    uint64_t nbytes;
    int32_t peer_world;
    int32_t dense_peer;
};
static_assert(sizeof(PPGinOp) == 32, "PPGinOp size mismatch");

struct alignas(8) PPGinPeerBucket {
    int32_t peer_world;
    int32_t dense_peer;
    int32_t my_dense_at_peer;
    int32_t op_offset;
    int32_t op_count;
    int32_t _pad;
};
static_assert(sizeof(PPGinPeerBucket) == 24, "PPGinPeerBucket size mismatch");

struct alignas(16) PPGinInlineOp {
    uint64_t ptr;
    uint64_t nbytes;
    int32_t peer_world;
    int32_t dense_peer;
    int32_t my_dense_at_peer;
    int32_t _pad;
};
static_assert(sizeof(PPGinInlineOp) == 32, "PPGinInlineOp size mismatch");

struct alignas(16) PPInterSendChunk {
    uint64_t user_src;
    uint64_t stage_dst;
    uint64_t freed_flag_addr;
    uint64_t staged_flag_addr;
    uint64_t stage_round;
    uint64_t done_counter_addr;
    uint32_t chunk_bytes;
    uint32_t num_stripes;
    uint32_t local_slot;
    uint32_t _pad;
};
static_assert(sizeof(PPInterSendChunk) == 64, "PPInterSendChunk size mismatch");

struct alignas(8) PPInterSendSlotBucket {
    int32_t local_slot;
    int32_t chunk_offset;
    int32_t chunk_count;
    int32_t owner_sm;
    int32_t cursor;
    int32_t _pad;
};
static_assert(sizeof(PPInterSendSlotBucket) == 24, "PPInterSendSlotBucket size mismatch");

struct alignas(16) PPInterRecvChunk {
    uint64_t stage_src;
    uint64_t user_dst;
    uint64_t ready_flag_addr;
    uint64_t acked_flag_addr;
    uint64_t recv_seq;
    uint64_t done_counter_addr;
    uint32_t chunk_bytes;
    uint32_t num_stripes;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(PPInterRecvChunk) == 64, "PPInterRecvChunk size mismatch");

struct alignas(8) PPInterRecvPeerBucket {
    int32_t dense_src;
    int32_t chunk_offset;
    int32_t chunk_count;
    int32_t owner_sm;
    int32_t cursor;
    int32_t _pad;
};
static_assert(sizeof(PPInterRecvPeerBucket) == 24, "PPInterRecvPeerBucket size mismatch");

struct PPBatchParams {
    void* data_buffer;
    void* signal_buffer;
    uint64_t buffer_bytes;
    uint64_t sig_base_offset;
    uint64_t slot_bytes;
    uint64_t sub_slot_bytes;
    int32_t rank;
    int32_t intra_active_sms;

    PPIntraOp inline_send_op;
    PPIntraOp inline_recv_op;

    const PPIntraPeerBucket* intra_send_buckets;
    const PPIntraOp* intra_send_ops;
    const PPIntraPeerBucket* intra_recv_buckets;
    const PPIntraOp* intra_recv_ops;

    PPInterSendSlotBucket* inter_send_buckets;
    const PPInterSendChunk* inter_send_chunks;
    PPInterRecvPeerBucket* inter_recv_buckets;
    const PPInterRecvChunk* inter_recv_chunks;

    int32_t num_intra_send_buckets;
    int32_t num_intra_recv_buckets;
    int32_t num_inter_send_buckets;
    int32_t num_inter_recv_buckets;
    int32_t use_inline_send;
    int32_t use_inline_recv;

    ncclDevComm dev_comm;
    ncclWindow_t gin_win;
    uint64_t* gin_seq_buf;
    PPBucketState* gin_send_state_gmem;
    PPBucketState* gin_recv_state_gmem;
    uint64_t inter_recv_base;
    uint64_t inter_send_base;
    uint64_t inter_sub_slot_bytes;
    int32_t inter_gin_sms;
    int32_t num_inter_peers;
    int32_t inter_ring;
    int32_t send_ring_depth;

    PPGinInlineOp inline_gin_send[2];
    PPGinInlineOp inline_gin_recv[2];
    const PPGinPeerBucket* gin_send_buckets;
    const PPGinOp* gin_send_ops;
    const PPGinPeerBucket* gin_recv_buckets;
    const PPGinOp* gin_recv_ops;
    int32_t num_gin_send_buckets;
    int32_t num_gin_recv_buckets;
    int32_t use_inline_gin_send;
    int32_t use_inline_gin_recv;
    uint64_t* gin_req_buf;
    uint64_t inter_eff_sub_slot_bytes;
    uint64_t inter_slot_bytes;
    uint32_t gin_sig_base;
    uint32_t _pad_gin_sig_base;
};

struct alignas(16) PPWorkItem {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint64_t sig_addr;
    uint64_t sig_val;
    uint64_t done_counter_addr;
    uint32_t nbytes;
    uint32_t flags;
    uint32_t num_stripes;
    uint32_t gin_sig_idx;
};

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu_u32(uint32_t* addr, uint32_t val)
{
#if defined(__CUDA_ARCH__) && (defined(__NVCC__) || defined(__CUDACC__))
    uint32_t prev;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;"
                 : "=r"(prev)
                 : "l"(addr), "r"(val)
                 : "memory");
    return prev;
#else
    uint32_t prev = *addr;
    *addr = prev + val;
    return prev;
#endif
}

__device__ __forceinline__ void atomic_max_release_sys_u64(uint64_t* addr, uint64_t val)
{
#if defined(__CUDA_ARCH__) && (defined(__NVCC__) || defined(__CUDACC__))
    uint64_t unused;
    asm volatile("atom.global.release.sys.max.u64 %0, [%1], %2;"
                 : "=l"(unused)
                 : "l"(addr), "l"(val)
                 : "memory");
#else
    if (val > *addr) *addr = val;
#endif
}

__device__ __forceinline__ void pp_signal_complete(
    uint64_t sig_addr,
    uint64_t sig_val,
    uint64_t done_counter_addr,
    uint32_t num_stripes)
{
    if (num_stripes <= 1u) {
        st_release_sys_global(reinterpret_cast<uint64_t*>(sig_addr), sig_val);
    } else {
        const uint32_t prev = atomic_add_acq_rel_gpu_u32(
            reinterpret_cast<uint32_t*>(done_counter_addr), 1u);
        if (prev + 1u == num_stripes) {
            atomic_max_release_sys_u64(reinterpret_cast<uint64_t*>(sig_addr), sig_val);
        }
    }
}

__device__ __forceinline__ void pp_gin_lock(int* lock_ptr)
{
#if defined(__CUDA_ARCH__)
    while (atomicCAS_block(lock_ptr, 0, 1) != 0) {}
    __threadfence_block();
#else
    (void)lock_ptr;
#endif
}

__device__ __forceinline__ void pp_gin_unlock(int* lock_ptr)
{
#if defined(__CUDA_ARCH__)
    __threadfence_block();
    atomicExch_block(lock_ptr, 0);
#else
    (void)lock_ptr;
#endif
}

__device__ __forceinline__ uint32_t pp_gin_data_sig_idx(
    int sm_id, int num_inter_peers, int dense_peer, uint32_t gin_sig_base = 0u)
{
    return gin_sig_base + static_cast<uint32_t>((sm_id * num_inter_peers + dense_peer) * 2 + 0);
}

__device__ __forceinline__ uint32_t pp_gin_ack_sig_idx(
    int sm_id, int num_inter_peers, int dense_peer, uint32_t gin_sig_base = 0u)
{
    return gin_sig_base + static_cast<uint32_t>((sm_id * num_inter_peers + dense_peer) * 2 + 1);
}

template <bool kGinSplitCtx>
__device__ __forceinline__ int pp_gin_send_ctx(const ncclDevComm& dev_comm, int sm_id)
{
    if constexpr (kGinSplitCtx) {
        return sm_id;
    } else {
        const int nctx = static_cast<int>(dev_comm.ginContextCount);
        return (nctx > 0) ? (sm_id % nctx) : sm_id;
    }
}

template <bool kGinSplitCtx>
__device__ __forceinline__ int pp_gin_ack_ctx(const ncclDevComm& dev_comm, int sm_id, int inter_gin_sms)
{
    if constexpr (kGinSplitCtx) {
        return sm_id + inter_gin_sms;
    } else {
        const int nctx = static_cast<int>(dev_comm.ginContextCount);
        return (nctx > 0) ? (sm_id % nctx) : sm_id;
    }
}

template <bool kGinSplitCtx>
__device__ __forceinline__ uint32_t pp_gin_data_sig(
    const ncclDevComm& dev_comm, int sm_id, int inter_gin_sms, int num_inter_peers, int dense_peer,
    uint32_t gin_sig_base = 0u)
{
    if constexpr (kGinSplitCtx) {
        return gin_sig_base + static_cast<uint32_t>(dense_peer);
    } else if (static_cast<int>(dev_comm.ginContextCount) >= inter_gin_sms) {
        return gin_sig_base + static_cast<uint32_t>(dense_peer * 2 + 0);
    } else {
        return pp_gin_data_sig_idx(sm_id, num_inter_peers, dense_peer, gin_sig_base);
    }
}

template <bool kGinSplitCtx>
__device__ __forceinline__ uint32_t pp_gin_ack_sig(
    const ncclDevComm& dev_comm, int sm_id, int inter_gin_sms, int num_inter_peers, int dense_peer,
    uint32_t gin_sig_base = 0u)
{
    if constexpr (kGinSplitCtx) {
        return gin_sig_base + static_cast<uint32_t>(dense_peer);
    } else if (static_cast<int>(dev_comm.ginContextCount) >= inter_gin_sms) {
        return gin_sig_base + static_cast<uint32_t>(dense_peer * 2 + 1);
    } else {
        return pp_gin_ack_sig_idx(sm_id, num_inter_peers, dense_peer, gin_sig_base);
    }
}

template <int kGinSharingMode>
__device__ __forceinline__ ncclGinResourceSharingMode pp_gin_sharing_mode_enum()
{
    if constexpr (kGinSharingMode == 2) {
        return NCCL_GIN_RESOURCE_SHARING_THREAD;
    } else if constexpr (kGinSharingMode == 1) {
        return NCCL_GIN_RESOURCE_SHARING_CTA;
    } else {
        return NCCL_GIN_RESOURCE_SHARING_GPU;
    }
}

__device__ __forceinline__ ncclGinRequest_t* pp_gin_req_ptr(
    uint64_t* gin_req_buf, int sm_id, int send_ring_depth, uint32_t local_slot)
{
    return reinterpret_cast<ncclGinRequest_t*>(
        gin_req_buf +
        (static_cast<size_t>(sm_id) * static_cast<size_t>(send_ring_depth) +
         static_cast<size_t>(local_slot)) * 2u);
}

__device__ __forceinline__ uint64_t pp_gin_op_slot_bytes(
    const PPBatchParams* params, uint64_t op_nbytes)
{
    const uint64_t max_sub = params->inter_sub_slot_bytes;
    const uint64_t cfg = params->inter_eff_sub_slot_bytes;
    uint64_t eff_sub = max_sub;
    if (cfg == kGinChunkAdaptive) {
        // Wave 5 GB300 winner (lead64_sm24_c256k): 256 KiB steady-state beats Pure NCCL at 16/64/256 MiB.
        const uint64_t cap = (256ull << 10);
        eff_sub = (cap < max_sub) ? cap : max_sub;
    } else if (cfg > kGinChunkAdaptive && cfg < max_sub) {
        eff_sub = cfg;
    }
    return static_cast<uint64_t>(params->inter_gin_sms) * eff_sub;
}

template <bool kGinLeadChunk, uint64_t kLeadSubBytes = kDefaultGinLeadSubBytes>
__device__ __forceinline__ void pp_gin_slot_range(
    const PPBatchParams* params,
    uint64_t op_nbytes,
    int slot_idx,
    uint64_t& out_byte_off,
    uint64_t& out_chunk_bytes)
{
    const uint64_t steady_slot = pp_gin_op_slot_bytes(params, op_nbytes);
    if constexpr (kGinLeadChunk && kLeadSubBytes > 0ull) {
        const uint64_t lead_slot =
            static_cast<uint64_t>(params->inter_gin_sms) * kLeadSubBytes;
        if (op_nbytes >= kGinLeadMinOpBytes &&
            op_nbytes > steady_slot &&
            steady_slot >= (lead_slot << 1)) {
            if (slot_idx == 0) {
                out_byte_off = 0ull;
                out_chunk_bytes = lead_slot;
                return;
            }
            out_byte_off = lead_slot + static_cast<uint64_t>(slot_idx - 1) * steady_slot;
            if (out_byte_off >= op_nbytes) {
                out_chunk_bytes = 0ull;
                return;
            }
            out_chunk_bytes = pp_min<uint64_t>(steady_slot, op_nbytes - out_byte_off);
            return;
        }
    }
    out_byte_off = static_cast<uint64_t>(slot_idx) * steady_slot;
    if (out_byte_off >= op_nbytes) {
        out_chunk_bytes = 0ull;
        return;
    }
    out_chunk_bytes = pp_min<uint64_t>(steady_slot, op_nbytes - out_byte_off);
}

__device__ __forceinline__ void compute_inter_sm_slice(
    uint64_t chunk_bytes,
    int sm_id,
    int inter_gin_sms,
    uint64_t& out_off,
    uint64_t& out_len)
{
    if (chunk_bytes == 0ull || sm_id < 0 || sm_id >= inter_gin_sms || inter_gin_sms <= 0) {
        out_off = 0ull;
        out_len = 0ull;
        return;
    }
    if (chunk_bytes <= 4096ull || inter_gin_sms == 1) {
        out_off = 0ull;
        out_len = (sm_id == 0) ? chunk_bytes : 0ull;
        return;
    }
    const uint64_t total_u32 = ceil_div<uint64_t>(chunk_bytes, 32ull);
    uint64_t u_start = 0ull;
    uint64_t u_end = 0ull;
    get_work_range<uint64_t>(total_u32, inter_gin_sms, sm_id, u_start, u_end);
    out_off = pp_min<uint64_t>(u_start * 32ull, chunk_bytes);
    const uint64_t byte_end = pp_min<uint64_t>(u_end * 32ull, chunk_bytes);
    out_len = byte_end - out_off;
}

// Partition an intra-domain tensor across `intra_active_sms` CTAs in 32-byte units
// so every CTA slice is 32B-aligned at start (optimal for float8 and TMA 16B) and
// any non-32B tail lands on the last active CTA.
__device__ __forceinline__ void compute_sm_byte_range(
    uint64_t nbytes,
    int intra_active_sms,
    int sm_id,
    uint64_t& byte_start,
    uint64_t& sm_bytes)
{
    if (nbytes == 0ull || sm_id >= intra_active_sms) {
        byte_start = 0ull;
        sm_bytes = 0ull;
        return;
    }
    const uint64_t total_u32 = ceil_div<uint64_t>(nbytes, 32ull);
    uint64_t u_start = 0ull;
    uint64_t u_end = 0ull;
    get_work_range<uint64_t>(total_u32, intra_active_sms, sm_id, u_start, u_end);
    byte_start = pp_min<uint64_t>(u_start * 32ull, nbytes);
    const uint64_t byte_end = pp_min<uint64_t>(u_end * 32ull, nbytes);
    sm_bytes = byte_end - byte_start;
}

__device__ __forceinline__ uint64_t* sig_block_ptr(
    void* p2p_base,
    uint64_t buffer_bytes,
    uint64_t sig_base_offset,
    int peer_local,
    int sm_id,
    int intra_active_sms)
{
    uint8_t* sig_base = reinterpret_cast<uint8_t*>(p2p_base) + buffer_bytes + sig_base_offset;
    const size_t idx =
        static_cast<size_t>(peer_local) * static_cast<size_t>(intra_active_sms) +
        static_cast<size_t>(sm_id);
    return reinterpret_cast<uint64_t*>(sig_base) + idx * static_cast<size_t>(kSigStrideU64);
}

__device__ __forceinline__ uint8_t* intra_sub_slot_ptr(
    void* p2p_base,
    int src_local,
    uint64_t slot,
    int intra_ring,
    uint64_t slot_bytes,
    int sm_id,
    uint64_t sub_slot_bytes)
{
    const size_t offset =
        (static_cast<size_t>(src_local) * static_cast<size_t>(intra_ring) +
         static_cast<size_t>(slot)) *
            static_cast<size_t>(slot_bytes) +
        static_cast<size_t>(sm_id) * static_cast<size_t>(sub_slot_bytes);
    return reinterpret_cast<uint8_t*>(p2p_base) + offset;
}

// Non-blocking multi-peer Send scheduler (handles intra-domain NVLink peer
// buckets with CTA-rotated order and inter-domain GIN or IB buckets).
template <int kNumLocalRanks, int kIntraRing, bool kUseGinInter = false,
          bool kGinSplitCtx = false, bool kGinAsyncFlush = false, bool kGinPeerRing = false,
          bool kGinLeadChunk = false, uint64_t kLeadSubBytes = kDefaultGinLeadSubBytes>
struct PPSendScheduler {
    const PPBatchParams* params;
    void* const* s_p2p;
    PPBucketState* s_state;
    PPBucketState* gin_state;
    int my_local;
    int sm_id;
    int intra_active;
    int inter_active;
    int intra_cursor;
    int inter_begin;
    int inter_end;
    int inter_cursor;
    uint64_t gin_local_ticket;
    bool prefer_inter;

    __device__ __forceinline__ PPIntraOp get_intra_op(int bucket_idx, int op_idx) const {
        if (params->use_inline_send) {
            return params->inline_send_op;
        }
        const PPIntraPeerBucket b = params->intra_send_buckets[bucket_idx];
        return params->intra_send_ops[b.op_offset + op_idx];
    }

    __device__ __forceinline__ int get_intra_op_count(int bucket_idx) const {
        if (params->use_inline_send) {
            return 1;
        }
        return params->intra_send_buckets[bucket_idx].op_count;
    }

    __device__ __forceinline__ int get_intra_peer(int bucket_idx) const {
        if (params->use_inline_send) {
            return params->inline_send_op.peer_local;
        }
        return params->intra_send_buckets[bucket_idx].peer_local;
    }

    __device__ __forceinline__ int find_next_nonempty_op(int bucket_idx, int start_op, int op_count) const {
        for (int idx = start_op; idx < op_count; ++idx) {
            const PPIntraOp op = get_intra_op(bucket_idx, idx);
            uint64_t bs = 0ull, sb = 0ull;
            compute_sm_byte_range(op.nbytes, params->intra_active_sms, sm_id, bs, sb);
            if (sb > 0ull) {
                return idx;
            }
        }
        return op_count;
    }

    __device__ __forceinline__ PPGinPeerBucket get_gin_bucket(int bucket_idx) const {
        if (params->use_inline_gin_send > 0) {
            const PPGinInlineOp& inl = params->inline_gin_send[bucket_idx];
            return PPGinPeerBucket{inl.peer_world, inl.dense_peer, inl.my_dense_at_peer, 0, 1, 0};
        }
        return params->gin_send_buckets[bucket_idx];
    }

    __device__ __forceinline__ PPGinOp get_gin_op(int bucket_idx, int op_idx) const {
        if (params->use_inline_gin_send > 0) {
            const PPGinInlineOp& inl = params->inline_gin_send[bucket_idx];
            return PPGinOp{inl.ptr, inl.nbytes, inl.peer_world, inl.dense_peer};
        }
        const PPGinPeerBucket b = params->gin_send_buckets[bucket_idx];
        return params->gin_send_ops[b.op_offset + op_idx];
    }

    __device__ __forceinline__ int get_gin_op_count(int bucket_idx) const {
        if (params->use_inline_gin_send > 0) {
            return 1;
        }
        return params->gin_send_buckets[bucket_idx].op_count;
    }

    __device__ __forceinline__ void find_next_nonempty_gin_slot(
        int bucket_idx,
        int start_op,
        int start_slot,
        int op_count,
        int& out_op,
        int& out_slot) const
    {
        int op_idx = start_op;
        int slot_idx = start_slot;
        while (op_idx < op_count) {
            const PPGinOp op = get_gin_op(bucket_idx, op_idx);
            uint64_t slot_byte_off = 0ull, chunk_bytes = 0ull;
            pp_gin_slot_range<kGinLeadChunk, kLeadSubBytes>(params, op.nbytes, slot_idx, slot_byte_off, chunk_bytes);
            if (chunk_bytes == 0ull) {
                ++op_idx;
                slot_idx = 0;
                continue;
            }
            uint64_t s_off = 0ull, s_len = 0ull;
            compute_inter_sm_slice(chunk_bytes, sm_id, params->inter_gin_sms, s_off, s_len);
            if (s_len > 0ull) {
                out_op = op_idx;
                out_slot = slot_idx;
                return;
            }
            ++op_idx;
            slot_idx = 0;
        }
        out_op = op_count;
        out_slot = 0;
    }

    __device__ __forceinline__ void init(
        const PPBatchParams& p,
        void* const* p2p_table,
        PPBucketState* state_buf,
        PPBucketState* gin_state_buf,
        int local_rank,
        int cta_id)
    {
        params = &p;
        s_p2p = p2p_table;
        s_state = state_buf;
        gin_state = gin_state_buf;
        my_local = local_rank;
        sm_id = cta_id;
        intra_active = 0;
        inter_active = 0;
        inter_begin = 0;
        inter_end = 0;
        gin_local_ticket = 0ull;

        const int n_intra = (sm_id < params->intra_active_sms) ? params->num_intra_send_buckets : 0;
        for (int b = 0; b < n_intra; ++b) {
            const int peer_local = get_intra_peer(b);
            const int op_count = get_intra_op_count(b);
            uint64_t* local_sig = sig_block_ptr(
                params->data_buffer, params->buffer_bytes, params->sig_base_offset,
                peer_local, sm_id, params->intra_active_sms);
            const int first_op = find_next_nonempty_op(b, 0, op_count);
            s_state[b].seq = local_sig[kSigSendSeqOff];
            s_state[b].op_idx = first_op;
            s_state[b].chunk_idx = 0;
            if (first_op < op_count) {
                ++intra_active;
            }
        }

        if constexpr (kUseGinInter) {
            const int n_gin = (sm_id < params->inter_gin_sms) ? params->num_gin_send_buckets : 0;
            if (n_gin > 0) {
                const size_t ticket_idx =
                    static_cast<size_t>(params->inter_gin_sms) * static_cast<size_t>(params->num_inter_peers) * 2u +
                    static_cast<size_t>(sm_id);
                gin_local_ticket = params->gin_seq_buf[ticket_idx];
            }
            for (int b = 0; b < n_gin; ++b) {
                const PPGinPeerBucket bkt = get_gin_bucket(b);
                const size_t seq_idx =
                    (static_cast<size_t>(sm_id) * static_cast<size_t>(params->num_inter_peers) +
                     static_cast<size_t>(bkt.dense_peer)) * 2u + 0u;
                int first_op = 0;
                int first_slot = 0;
                find_next_nonempty_gin_slot(b, 0, 0, bkt.op_count, first_op, first_slot);
                gin_state[b].seq = params->gin_seq_buf[seq_idx];
                gin_state[b].op_idx = first_op;
                gin_state[b].chunk_idx = first_slot;
                if (first_op < bkt.op_count) {
                    ++inter_active;
                }
            }
            inter_cursor = (n_gin > 0) ? (sm_id % n_gin) : 0;
        } else {
            const int n_inter = params->num_inter_send_buckets;
            inter_begin = n_inter;
            inter_end = 0;
            for (int i = 0; i < n_inter; ++i) {
                const PPInterSendSlotBucket& ib = params->inter_send_buckets[i];
                if (ib.owner_sm == sm_id && ib.cursor < ib.chunk_count) {
                    if (i < inter_begin) inter_begin = i;
                    inter_end = i + 1;
                    ++inter_active;
                }
            }
            inter_cursor = 0;
        }

        // CTA-rotated starting peer prevents NVSwitch hotspot on multi-peer fan-out.
        // Prioritize inter-domain staging first so RDMA chunk 0 hits the NIC immediately
        // instead of waiting behind an intra-domain NVLink sub-slot.
        intra_cursor = (n_intra > 0) ? (sm_id % n_intra) : 0;
        prefer_inter = (inter_active > 0);
    }

    __device__ __forceinline__ bool next_task(PPWorkItem& out) {
        const int n_intra = (sm_id < params->intra_active_sms) ? params->num_intra_send_buckets : 0;
        const int n_inter_span = (inter_end > inter_begin) ? (inter_end - inter_begin) : 0;
        const int gin_ack_ctx = (kUseGinInter && sm_id < params->inter_gin_sms)
            ? pp_gin_ack_ctx<kGinSplitCtx>(params->dev_comm, sm_id, params->inter_gin_sms)
            : 0;
        const uint64_t eff_inter_slot =
            (params->inter_slot_bytes > 0ull) ? params->inter_slot_bytes : params->slot_bytes;

        while (intra_active > 0 || inter_active > 0) {
            if (intra_active > 0 && (!prefer_inter || inter_active == 0)) {
                for (int step = 0; step < n_intra; ++step) {
                    const int b = (intra_cursor + step) % n_intra;
                    const int op_count = get_intra_op_count(b);
                    const int op_idx = s_state[b].op_idx;
                    if (op_idx >= op_count) continue;

                    const int peer_local = get_intra_peer(b);
                    const uint64_t next_seq = s_state[b].seq + 1ull;
                    uint64_t* local_sig = sig_block_ptr(
                        params->data_buffer, params->buffer_bytes, params->sig_base_offset,
                        peer_local, sm_id, params->intra_active_sms);

                    if (next_seq > static_cast<uint64_t>(kIntraRing)) {
                        const uint64_t need_ack = next_seq - static_cast<uint64_t>(kIntraRing);
                        if (ld_acquire_sys_global(local_sig + kSigSlotAckOff) < need_ack) {
                            continue;
                        }
                    }

                    const PPIntraOp op = get_intra_op(b, op_idx);
                    uint64_t byte_start = 0ull, sm_bytes = 0ull;
                    compute_sm_byte_range(op.nbytes, params->intra_active_sms, sm_id, byte_start, sm_bytes);

                    const uint64_t chunk_off = static_cast<uint64_t>(s_state[b].chunk_idx) * params->sub_slot_bytes;
                    const uint32_t chunk_bytes = static_cast<uint32_t>(
                        pp_min<uint64_t>(params->sub_slot_bytes, sm_bytes - chunk_off));
                    const uint64_t slot = (next_seq - 1ull) % static_cast<uint64_t>(kIntraRing);

                    uint8_t* dst_slot = intra_sub_slot_ptr(
                        s_p2p[peer_local], my_local, slot, kIntraRing,
                        params->slot_bytes, sm_id, params->sub_slot_bytes);
                    uint64_t* dst_sig = sig_block_ptr(
                        s_p2p[peer_local], params->buffer_bytes, params->sig_base_offset,
                        my_local, sm_id, params->intra_active_sms);

                    out.src_addr = op.ptr + byte_start + chunk_off;
                    out.dst_addr = reinterpret_cast<uint64_t>(dst_slot);
                    out.sig_addr = reinterpret_cast<uint64_t>(dst_sig + kSigDataReadyOff);
                    out.sig_val = next_seq;
                    out.done_counter_addr = 0ull;
                    out.nbytes = chunk_bytes;
                    out.flags = 0u;
                    out.num_stripes = 1u;
                    out.gin_sig_idx = 0u;

                    s_state[b].seq = next_seq;
                    if (chunk_off + static_cast<uint64_t>(chunk_bytes) < sm_bytes) {
                        s_state[b].chunk_idx += 1;
                    } else {
                        const int next_op = find_next_nonempty_op(b, op_idx + 1, op_count);
                        s_state[b].op_idx = next_op;
                        s_state[b].chunk_idx = 0;
                        if (next_op >= op_count) {
                            local_sig[kSigSendSeqOff] = next_seq;
                            --intra_active;
                        }
                    }

                    intra_cursor = (b + 1) % n_intra;
                    prefer_inter = (inter_active > 0);
                    return true;
                }
            }

            if constexpr (kUseGinInter) {
                if (inter_active > 0) {
                    const int n_gin = params->num_gin_send_buckets;
                    const bool static_peer_ring =
                        kGinPeerRing && !kGinAsyncFlush &&
                        (params->num_inter_peers * params->inter_ring <= params->send_ring_depth);
                    const bool dynamic_peer_ring =
                        kGinPeerRing && !kGinAsyncFlush && !static_peer_ring &&
                        (n_gin * params->inter_ring <= params->send_ring_depth);
                    ncclGin gin{params->dev_comm, gin_ack_ctx};
                    for (int step = 0; step < n_gin; ++step) {
                        const int b = (inter_cursor + step) % n_gin;
                        const int op_count = get_gin_op_count(b);
                        const int op_idx = gin_state[b].op_idx;
                        if (op_idx >= op_count) continue;

                        const PPGinPeerBucket bkt = get_gin_bucket(b);
                        const uint64_t next_seq = gin_state[b].seq + 1ull;
                        const uint32_t local_ack_sig = pp_gin_ack_sig<kGinSplitCtx>(
                            params->dev_comm, sm_id, params->inter_gin_sms,
                            params->num_inter_peers, bkt.dense_peer, params->gin_sig_base);

                        if (next_seq > static_cast<uint64_t>(params->inter_ring)) {
                            const uint64_t need_ack = next_seq - static_cast<uint64_t>(params->inter_ring);
                            if (gin.readSignal(local_ack_sig) < need_ack) {
                                continue;
                            }
                        }

                        const PPGinOp op = get_gin_op(b, op_idx);
                        const int slot_idx = gin_state[b].chunk_idx;
                        uint64_t slot_byte_off = 0ull, chunk_bytes = 0ull;
                        pp_gin_slot_range<kGinLeadChunk, kLeadSubBytes>(params, op.nbytes, slot_idx, slot_byte_off, chunk_bytes);
                        uint64_t slice_off = 0ull, slice_len = 0ull;
                        compute_inter_sm_slice(chunk_bytes, sm_id, params->inter_gin_sms, slice_off, slice_len);

                        const uint64_t remote_slot = (next_seq - 1ull) % static_cast<uint64_t>(params->inter_ring);
                        uint64_t local_slot = 0ull;
                        uint32_t flush_flags = 0u;
                        if (static_peer_ring) {
                            local_slot =
                                static_cast<uint64_t>(bkt.dense_peer) * static_cast<uint64_t>(params->inter_ring) +
                                remote_slot;
                        } else if (dynamic_peer_ring) {
                            local_slot =
                                static_cast<uint64_t>(b) * static_cast<uint64_t>(params->inter_ring) +
                                remote_slot;
                        } else {
                            local_slot = gin_local_ticket % static_cast<uint64_t>(params->send_ring_depth);
                            if constexpr (kGinAsyncFlush) {
                                if (gin_local_ticket >= static_cast<uint64_t>(params->send_ring_depth)) {
                                    flush_flags = kTaskGinWaitSlot;
                                }
                                flush_flags |= (static_cast<uint32_t>(local_slot) & kTaskGinSlotMask) << kTaskGinSlotShift;
                            } else {
                                const bool need_flush_before =
                                    (gin_local_ticket >= static_cast<uint64_t>(params->send_ring_depth)) &&
                                    (local_slot == 0ull);
                                flush_flags = need_flush_before ? kTaskGinFlushBefore : 0u;
                            }
                            ++gin_local_ticket;
                        }

                        const uint64_t remote_recv_off =
                            params->inter_recv_base +
                            (static_cast<uint64_t>(bkt.my_dense_at_peer) * static_cast<uint64_t>(params->inter_ring) +
                             remote_slot) * eff_inter_slot +
                            static_cast<uint64_t>(sm_id) * params->inter_sub_slot_bytes;
                        const uint64_t local_send_off =
                            params->inter_send_base +
                            local_slot * eff_inter_slot +
                            static_cast<uint64_t>(sm_id) * params->inter_sub_slot_bytes;
                        const uint32_t remote_data_sig = pp_gin_data_sig<kGinSplitCtx>(
                            params->dev_comm, sm_id, params->inter_gin_sms,
                            params->num_inter_peers, bkt.my_dense_at_peer, params->gin_sig_base);

                        out.src_addr = op.ptr + slot_byte_off + slice_off;
                        out.dst_addr = reinterpret_cast<uint64_t>(params->data_buffer) + local_send_off;
                        out.sig_addr = remote_recv_off;
                        out.sig_val = local_send_off;
                        out.done_counter_addr = 0ull;
                        out.nbytes = static_cast<uint32_t>(slice_len);
                        out.flags = kTaskSysScope | kTaskGinSend | flush_flags;
                        out.num_stripes = static_cast<uint32_t>(bkt.peer_world);
                        out.gin_sig_idx = remote_data_sig;

                        gin_state[b].seq = next_seq;
                        int next_op = op_idx;
                        int next_slot = slot_idx + 1;
                        if (slot_byte_off + chunk_bytes >= op.nbytes) {
                            next_op = op_idx + 1;
                            next_slot = 0;
                        }
                        find_next_nonempty_gin_slot(b, next_op, next_slot, op_count, next_op, next_slot);
                        gin_state[b].op_idx = next_op;
                        gin_state[b].chunk_idx = next_slot;
                        if (next_op >= op_count) {
                            const size_t seq_idx =
                                (static_cast<size_t>(sm_id) * static_cast<size_t>(params->num_inter_peers) +
                                 static_cast<size_t>(bkt.dense_peer)) * 2u + 0u;
                            params->gin_seq_buf[seq_idx] = next_seq;
                            --inter_active;
                            if (inter_active == 0) {
                                const size_t ticket_idx =
                                    static_cast<size_t>(params->inter_gin_sms) * static_cast<size_t>(params->num_inter_peers) * 2u +
                                    static_cast<size_t>(sm_id);
                                params->gin_seq_buf[ticket_idx] = gin_local_ticket;
                            }
                        }

                        inter_cursor = (b + 1) % n_gin;
                        prefer_inter = false;
                        return true;
                    }
                }
            } else {
                if (inter_active > 0 && n_inter_span > 0) {
                    for (int step = 0; step < n_inter_span; ++step) {
                        const int rel = (inter_cursor + step) % n_inter_span;
                        const int i = inter_begin + rel;
                        PPInterSendSlotBucket& ib = params->inter_send_buckets[i];
                        if (ib.owner_sm != sm_id || ib.cursor >= ib.chunk_count) continue;

                        const PPInterSendChunk chunk =
                            params->inter_send_chunks[ib.chunk_offset + ib.cursor];
                        if (chunk.stage_round > 1ull) {
                            const uint64_t freed = ld_acquire_sys_global(
                                reinterpret_cast<const uint64_t*>(chunk.freed_flag_addr));
                            if (freed < chunk.stage_round - 1ull) {
                                continue;
                            }
                        }

                        out.src_addr = chunk.user_src;
                        out.dst_addr = chunk.stage_dst;
                        out.sig_addr = chunk.staged_flag_addr;
                        out.sig_val = chunk.stage_round;
                        out.done_counter_addr = chunk.done_counter_addr;
                        out.nbytes = chunk.chunk_bytes;
                        out.flags = kTaskSysScope;
                        out.num_stripes = chunk.num_stripes;
                        out.gin_sig_idx = 0u;

                        ib.cursor += 1;
                        if (ib.cursor >= ib.chunk_count) {
                            --inter_active;
                        }
                        inter_cursor = (rel + 1) % n_inter_span;
                        prefer_inter = false;
                        return true;
                    }
                }
            }

            prefer_inter = !prefer_inter;
        }
        return false;
    }
};

// Non-blocking multi-peer Recv scheduler (handles intra-domain NVLink peer
// buckets with CTA-rotated order and inter-domain GIN or IB peer buckets).
template <int kNumLocalRanks, int kIntraRing, bool kUseGinInter = false,
          bool kGinSplitCtx = false, bool kGinLeadChunk = false,
          uint64_t kLeadSubBytes = kDefaultGinLeadSubBytes>
struct PPRecvScheduler {
    const PPBatchParams* params;
    void* const* s_p2p;
    PPBucketState* s_state;
    PPBucketState* gin_state;
    int my_local;
    int sm_id;
    int intra_active;
    int inter_active;
    int intra_cursor;
    int inter_begin;
    int inter_end;
    int inter_cursor;
    bool prefer_inter;

    __device__ __forceinline__ PPIntraOp get_intra_op(int bucket_idx, int op_idx) const {
        if (params->use_inline_recv) {
            return params->inline_recv_op;
        }
        const PPIntraPeerBucket b = params->intra_recv_buckets[bucket_idx];
        return params->intra_recv_ops[b.op_offset + op_idx];
    }

    __device__ __forceinline__ int get_intra_op_count(int bucket_idx) const {
        if (params->use_inline_recv) {
            return 1;
        }
        return params->intra_recv_buckets[bucket_idx].op_count;
    }

    __device__ __forceinline__ int get_intra_peer(int bucket_idx) const {
        if (params->use_inline_recv) {
            return params->inline_recv_op.peer_local;
        }
        return params->intra_recv_buckets[bucket_idx].peer_local;
    }

    __device__ __forceinline__ int find_next_nonempty_op(int bucket_idx, int start_op, int op_count) const {
        for (int idx = start_op; idx < op_count; ++idx) {
            const PPIntraOp op = get_intra_op(bucket_idx, idx);
            uint64_t bs = 0ull, sb = 0ull;
            compute_sm_byte_range(op.nbytes, params->intra_active_sms, sm_id, bs, sb);
            if (sb > 0ull) {
                return idx;
            }
        }
        return op_count;
    }

    __device__ __forceinline__ PPGinPeerBucket get_gin_bucket(int bucket_idx) const {
        if (params->use_inline_gin_recv > 0) {
            const PPGinInlineOp& inl = params->inline_gin_recv[bucket_idx];
            return PPGinPeerBucket{inl.peer_world, inl.dense_peer, inl.my_dense_at_peer, 0, 1, 0};
        }
        return params->gin_recv_buckets[bucket_idx];
    }

    __device__ __forceinline__ PPGinOp get_gin_op(int bucket_idx, int op_idx) const {
        if (params->use_inline_gin_recv > 0) {
            const PPGinInlineOp& inl = params->inline_gin_recv[bucket_idx];
            return PPGinOp{inl.ptr, inl.nbytes, inl.peer_world, inl.dense_peer};
        }
        const PPGinPeerBucket b = params->gin_recv_buckets[bucket_idx];
        return params->gin_recv_ops[b.op_offset + op_idx];
    }

    __device__ __forceinline__ int get_gin_op_count(int bucket_idx) const {
        if (params->use_inline_gin_recv > 0) {
            return 1;
        }
        return params->gin_recv_buckets[bucket_idx].op_count;
    }

    __device__ __forceinline__ void find_next_nonempty_gin_slot(
        int bucket_idx,
        int start_op,
        int start_slot,
        int op_count,
        int& out_op,
        int& out_slot) const
    {
        int op_idx = start_op;
        int slot_idx = start_slot;
        while (op_idx < op_count) {
            const PPGinOp op = get_gin_op(bucket_idx, op_idx);
            uint64_t slot_byte_off = 0ull, chunk_bytes = 0ull;
            pp_gin_slot_range<kGinLeadChunk, kLeadSubBytes>(params, op.nbytes, slot_idx, slot_byte_off, chunk_bytes);
            if (chunk_bytes == 0ull) {
                ++op_idx;
                slot_idx = 0;
                continue;
            }
            uint64_t s_off = 0ull, s_len = 0ull;
            compute_inter_sm_slice(chunk_bytes, sm_id, params->inter_gin_sms, s_off, s_len);
            if (s_len > 0ull) {
                out_op = op_idx;
                out_slot = slot_idx;
                return;
            }
            ++op_idx;
            slot_idx = 0;
        }
        out_op = op_count;
        out_slot = 0;
    }

    __device__ __forceinline__ void init(
        const PPBatchParams& p,
        void* const* p2p_table,
        PPBucketState* state_buf,
        PPBucketState* gin_state_buf,
        int local_rank,
        int cta_id)
    {
        params = &p;
        s_p2p = p2p_table;
        s_state = state_buf;
        gin_state = gin_state_buf;
        my_local = local_rank;
        sm_id = cta_id;
        intra_active = 0;
        inter_active = 0;
        inter_begin = 0;
        inter_end = 0;

        const int n_intra = (sm_id < params->intra_active_sms) ? params->num_intra_recv_buckets : 0;
        for (int b = 0; b < n_intra; ++b) {
            const int peer_local = get_intra_peer(b);
            const int op_count = get_intra_op_count(b);
            uint64_t* local_sig = sig_block_ptr(
                params->data_buffer, params->buffer_bytes, params->sig_base_offset,
                peer_local, sm_id, params->intra_active_sms);
            const int first_op = find_next_nonempty_op(b, 0, op_count);
            s_state[b].seq = local_sig[kSigRecvSeqOff];
            s_state[b].op_idx = first_op;
            s_state[b].chunk_idx = 0;
            if (first_op < op_count) {
                ++intra_active;
            }
        }

        if constexpr (kUseGinInter) {
            const int n_gin = (sm_id < params->inter_gin_sms) ? params->num_gin_recv_buckets : 0;
            for (int b = 0; b < n_gin; ++b) {
                const PPGinPeerBucket bkt = get_gin_bucket(b);
                const size_t seq_idx =
                    (static_cast<size_t>(sm_id) * static_cast<size_t>(params->num_inter_peers) +
                     static_cast<size_t>(bkt.dense_peer)) * 2u + 1u;
                int first_op = 0;
                int first_slot = 0;
                find_next_nonempty_gin_slot(b, 0, 0, bkt.op_count, first_op, first_slot);
                gin_state[b].seq = params->gin_seq_buf[seq_idx];
                gin_state[b].op_idx = first_op;
                gin_state[b].chunk_idx = first_slot;
                if (first_op < bkt.op_count) {
                    ++inter_active;
                }
            }
            inter_cursor = (n_gin > 0) ? (sm_id % n_gin) : 0;
        } else {
            const int n_inter = params->num_inter_recv_buckets;
            inter_begin = n_inter;
            inter_end = 0;
            for (int i = 0; i < n_inter; ++i) {
                const PPInterRecvPeerBucket& ib = params->inter_recv_buckets[i];
                if (ib.owner_sm == sm_id && ib.cursor < ib.chunk_count) {
                    if (i < inter_begin) inter_begin = i;
                    inter_end = i + 1;
                    ++inter_active;
                }
            }
            inter_cursor = 0;
        }

        intra_cursor = (n_intra > 0) ? (sm_id % n_intra) : 0;
        prefer_inter = (inter_active > 0);
    }

    __device__ __forceinline__ bool next_task(PPWorkItem& out) {
        const int n_intra = (sm_id < params->intra_active_sms) ? params->num_intra_recv_buckets : 0;
        const int n_inter_span = (inter_end > inter_begin) ? (inter_end - inter_begin) : 0;
        const int gin_data_ctx = (kUseGinInter && sm_id < params->inter_gin_sms)
            ? pp_gin_send_ctx<kGinSplitCtx>(params->dev_comm, sm_id)
            : 0;
        const uint64_t eff_inter_slot =
            (params->inter_slot_bytes > 0ull) ? params->inter_slot_bytes : params->slot_bytes;

        while (intra_active > 0 || inter_active > 0) {
            if (intra_active > 0 && (!prefer_inter || inter_active == 0)) {
                for (int step = 0; step < n_intra; ++step) {
                    const int b = (intra_cursor + step) % n_intra;
                    const int op_count = get_intra_op_count(b);
                    const int op_idx = s_state[b].op_idx;
                    if (op_idx >= op_count) continue;

                    const int peer_local = get_intra_peer(b);
                    const uint64_t next_seq = s_state[b].seq + 1ull;
                    uint64_t* local_sig = sig_block_ptr(
                        params->data_buffer, params->buffer_bytes, params->sig_base_offset,
                        peer_local, sm_id, params->intra_active_sms);

                    if (ld_acquire_sys_global(local_sig + kSigDataReadyOff) < next_seq) {
                        continue;
                    }

                    const PPIntraOp op = get_intra_op(b, op_idx);
                    uint64_t byte_start = 0ull, sm_bytes = 0ull;
                    compute_sm_byte_range(op.nbytes, params->intra_active_sms, sm_id, byte_start, sm_bytes);

                    const uint64_t chunk_off = static_cast<uint64_t>(s_state[b].chunk_idx) * params->sub_slot_bytes;
                    const uint32_t chunk_bytes = static_cast<uint32_t>(
                        pp_min<uint64_t>(params->sub_slot_bytes, sm_bytes - chunk_off));
                    const uint64_t slot = (next_seq - 1ull) % static_cast<uint64_t>(kIntraRing);

                    uint8_t* src_slot = intra_sub_slot_ptr(
                        params->data_buffer, peer_local, slot, kIntraRing,
                        params->slot_bytes, sm_id, params->sub_slot_bytes);
                    uint64_t* peer_sig = sig_block_ptr(
                        s_p2p[peer_local], params->buffer_bytes, params->sig_base_offset,
                        my_local, sm_id, params->intra_active_sms);

                    out.src_addr = reinterpret_cast<uint64_t>(src_slot);
                    out.dst_addr = op.ptr + byte_start + chunk_off;
                    out.sig_addr = reinterpret_cast<uint64_t>(peer_sig + kSigSlotAckOff);
                    out.sig_val = next_seq;
                    out.done_counter_addr = 0ull;
                    out.nbytes = chunk_bytes;
                    out.flags = 0u;
                    out.num_stripes = 1u;
                    out.gin_sig_idx = 0u;

                    s_state[b].seq = next_seq;
                    if (chunk_off + static_cast<uint64_t>(chunk_bytes) < sm_bytes) {
                        s_state[b].chunk_idx += 1;
                    } else {
                        const int next_op = find_next_nonempty_op(b, op_idx + 1, op_count);
                        s_state[b].op_idx = next_op;
                        s_state[b].chunk_idx = 0;
                        if (next_op >= op_count) {
                            local_sig[kSigRecvSeqOff] = next_seq;
                            --intra_active;
                        }
                    }

                    intra_cursor = (b + 1) % n_intra;
                    prefer_inter = (inter_active > 0);
                    return true;
                }
            }

            if constexpr (kUseGinInter) {
                if (inter_active > 0) {
                    const int n_gin = params->num_gin_recv_buckets;
                    ncclGin gin{params->dev_comm, gin_data_ctx};
                    for (int step = 0; step < n_gin; ++step) {
                        const int b = (inter_cursor + step) % n_gin;
                        const int op_count = get_gin_op_count(b);
                        const int op_idx = gin_state[b].op_idx;
                        if (op_idx >= op_count) continue;

                        const PPGinPeerBucket bkt = get_gin_bucket(b);
                        const uint64_t next_seq = gin_state[b].seq + 1ull;
                        const uint32_t local_data_sig = pp_gin_data_sig<kGinSplitCtx>(
                            params->dev_comm, sm_id, params->inter_gin_sms,
                            params->num_inter_peers, bkt.dense_peer, params->gin_sig_base);

                        if (gin.readSignal(local_data_sig) < next_seq) {
                            continue;
                        }

                        const PPGinOp op = get_gin_op(b, op_idx);
                        const int slot_idx = gin_state[b].chunk_idx;
                        uint64_t slot_byte_off = 0ull, chunk_bytes = 0ull;
                        pp_gin_slot_range<kGinLeadChunk, kLeadSubBytes>(params, op.nbytes, slot_idx, slot_byte_off, chunk_bytes);
                        uint64_t slice_off = 0ull, slice_len = 0ull;
                        compute_inter_sm_slice(chunk_bytes, sm_id, params->inter_gin_sms, slice_off, slice_len);

                        const uint64_t remote_slot = (next_seq - 1ull) % static_cast<uint64_t>(params->inter_ring);
                        const uint64_t local_recv_off =
                            params->inter_recv_base +
                            (static_cast<uint64_t>(bkt.dense_peer) * static_cast<uint64_t>(params->inter_ring) +
                             remote_slot) * eff_inter_slot +
                            static_cast<uint64_t>(sm_id) * params->inter_sub_slot_bytes;
                        const uint32_t remote_ack_sig = pp_gin_ack_sig<kGinSplitCtx>(
                            params->dev_comm, sm_id, params->inter_gin_sms,
                            params->num_inter_peers, bkt.my_dense_at_peer, params->gin_sig_base);

                        out.src_addr = reinterpret_cast<uint64_t>(params->data_buffer) + local_recv_off;
                        out.dst_addr = op.ptr + slot_byte_off + slice_off;
                        out.sig_addr = 0ull;
                        out.sig_val = 0ull;
                        out.done_counter_addr = 0ull;
                        out.nbytes = static_cast<uint32_t>(slice_len);
                        out.flags = kTaskSysScope | kTaskGinRecv;
                        out.num_stripes = static_cast<uint32_t>(bkt.peer_world);
                        out.gin_sig_idx = remote_ack_sig;

                        gin_state[b].seq = next_seq;
                        int next_op = op_idx;
                        int next_slot = slot_idx + 1;
                        if (slot_byte_off + chunk_bytes >= op.nbytes) {
                            next_op = op_idx + 1;
                            next_slot = 0;
                        }
                        find_next_nonempty_gin_slot(b, next_op, next_slot, op_count, next_op, next_slot);
                        gin_state[b].op_idx = next_op;
                        gin_state[b].chunk_idx = next_slot;
                        if (next_op >= op_count) {
                            const size_t seq_idx =
                                (static_cast<size_t>(sm_id) * static_cast<size_t>(params->num_inter_peers) +
                                 static_cast<size_t>(bkt.dense_peer)) * 2u + 1u;
                            params->gin_seq_buf[seq_idx] = next_seq;
                            --inter_active;
                        }

                        inter_cursor = (b + 1) % n_gin;
                        prefer_inter = false;
                        return true;
                    }
                }
            } else {
                if (inter_active > 0 && n_inter_span > 0) {
                    for (int step = 0; step < n_inter_span; ++step) {
                        const int rel = (inter_cursor + step) % n_inter_span;
                        const int i = inter_begin + rel;
                        PPInterRecvPeerBucket& ib = params->inter_recv_buckets[i];
                        if (ib.owner_sm != sm_id || ib.cursor >= ib.chunk_count) continue;

                        const PPInterRecvChunk chunk =
                            params->inter_recv_chunks[ib.chunk_offset + ib.cursor];
                        const uint64_t ready = ld_acquire_sys_global(
                            reinterpret_cast<const uint64_t*>(chunk.ready_flag_addr));
                        if (ready < chunk.recv_seq) {
                            continue;
                        }

                        out.src_addr = chunk.stage_src;
                        out.dst_addr = chunk.user_dst;
                        out.sig_addr = chunk.acked_flag_addr;
                        out.sig_val = chunk.recv_seq;
                        out.done_counter_addr = chunk.done_counter_addr;
                        out.nbytes = chunk.chunk_bytes;
                        out.flags = kTaskSysScope;
                        out.num_stripes = chunk.num_stripes;
                        out.gin_sig_idx = 0u;

                        ib.cursor += 1;
                        if (ib.cursor >= ib.chunk_count) {
                            --inter_active;
                        }
                        inter_cursor = (rel + 1) % n_inter_span;
                        prefer_inter = false;
                        return true;
                    }
                }
            }

            prefer_inter = !prefer_inter;
        }
        return false;
    }
};

}  // namespace pace_jit::pp
