// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <pace_jit/configs.cuh>
#include <pace_jit/math.cuh>
#include <pace_jit/mem.cuh>

namespace pace_jit::pp {

template <typename T>
__device__ __forceinline__ T pp_min(T a, T b) {
    return a < b ? a : b;
}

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

// Must match host POD definitions in csrc/collective/pp/pp_sm.hpp byte-for-byte.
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
    uint32_t _pad;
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

struct IntraBucketState {
    uint64_t seq;
    int32_t op_idx;
    int32_t chunk_idx;
};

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

// Non-blocking multi-peer Send scheduler (handles both intra-domain NVLink peer
// buckets with CTA-rotated order and inter-domain IB local_slot buckets).
template <int kNumLocalRanks, int kIntraRing>
struct PPSendScheduler {
    const PPBatchParams* params;
    void* const* s_p2p;
    IntraBucketState* s_state;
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

    __device__ __forceinline__ void init(
        const PPBatchParams& p,
        void* const* p2p_table,
        IntraBucketState* state_buf,
        int local_rank,
        int cta_id)
    {
        params = &p;
        s_p2p = p2p_table;
        s_state = state_buf;
        my_local = local_rank;
        sm_id = cta_id;
        intra_active = 0;
        inter_active = 0;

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

        // CTA-rotated starting peer prevents NVSwitch hotspot on multi-peer fan-out.
        // Prioritize inter-domain staging first so IB chunk 0 hits the NIC immediately
        // instead of waiting behind an intra-domain NVLink sub-slot.
        intra_cursor = (n_intra > 0) ? (sm_id % n_intra) : 0;
        inter_cursor = 0;
        prefer_inter = (inter_active > 0);
    }

    __device__ __forceinline__ bool next_task(PPWorkItem& out) {
        const int n_intra = (sm_id < params->intra_active_sms) ? params->num_intra_send_buckets : 0;
        const int n_inter_span = (inter_end > inter_begin) ? (inter_end - inter_begin) : 0;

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

                    ib.cursor += 1;
                    if (ib.cursor >= ib.chunk_count) {
                        --inter_active;
                    }
                    inter_cursor = (rel + 1) % n_inter_span;
                    prefer_inter = false;
                    return true;
                }
            }

            prefer_inter = !prefer_inter;
        }
        return false;
    }
};

// Non-blocking multi-peer Recv scheduler (handles both intra-domain NVLink peer
// buckets with CTA-rotated order and inter-domain IB peer buckets).
template <int kNumLocalRanks, int kIntraRing>
struct PPRecvScheduler {
    const PPBatchParams* params;
    void* const* s_p2p;
    IntraBucketState* s_state;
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

    __device__ __forceinline__ void init(
        const PPBatchParams& p,
        void* const* p2p_table,
        IntraBucketState* state_buf,
        int local_rank,
        int cta_id)
    {
        params = &p;
        s_p2p = p2p_table;
        s_state = state_buf;
        my_local = local_rank;
        sm_id = cta_id;
        intra_active = 0;
        inter_active = 0;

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

        intra_cursor = (n_intra > 0) ? (sm_id % n_intra) : 0;
        inter_cursor = 0;
        prefer_inter = (inter_active > 0);
    }

    __device__ __forceinline__ bool next_task(PPWorkItem& out) {
        const int n_intra = (sm_id < params->intra_active_sms) ? params->num_intra_recv_buckets : 0;
        const int n_inter_span = (inter_end > inter_begin) ? (inter_end - inter_begin) : 0;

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

                    ib.cursor += 1;
                    if (ib.cursor >= ib.chunk_count) {
                        --inter_active;
                    }
                    inter_cursor = (rel + 1) % n_inter_span;
                    prefer_inter = false;
                    return true;
                }
            }

            prefer_inter = !prefer_inter;
        }
        return false;
    }
};

}  // namespace pace_jit::pp
