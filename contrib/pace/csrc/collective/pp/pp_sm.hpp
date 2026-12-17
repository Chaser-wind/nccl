// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef PACE_COLLECTIVE_PP_PP_SM_HPP_
#define PACE_COLLECTIVE_PP_PP_SM_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nccl_device.h>

#include "collective/pp/pp_ib_backend.hpp"
#include "services/event.hpp"

namespace pace {

struct P2POpDesc;

constexpr int kMaxSmemGinBuckets = 64;

// Host mirrors of pace_jit::pp POD structs (must match pp_common.cuh byte-for-byte).
struct alignas(8) PPBucketState {
    uint64_t seq = 0;
    int32_t op_idx = 0;
    int32_t chunk_idx = 0;
};
static_assert(sizeof(PPBucketState) == 16, "PPBucketState size mismatch");

struct alignas(16) PPIntraOp {
    uint64_t ptr = 0;
    uint64_t nbytes = 0;
    int32_t peer_local = 0;
    int32_t _pad = 0;
};
static_assert(sizeof(PPIntraOp) == 32, "PPIntraOp size mismatch");

struct alignas(8) PPIntraPeerBucket {
    int32_t peer_local = 0;
    int32_t op_offset = 0;
    int32_t op_count = 0;
    int32_t _pad = 0;
};
static_assert(sizeof(PPIntraPeerBucket) == 16, "PPIntraPeerBucket size mismatch");

struct alignas(16) PPGinOp {
    uint64_t ptr = 0;
    uint64_t nbytes = 0;
    int32_t peer_world = 0;
    int32_t dense_peer = 0;
};
static_assert(sizeof(PPGinOp) == 32, "PPGinOp size mismatch");

struct alignas(8) PPGinPeerBucket {
    int32_t peer_world = 0;
    int32_t dense_peer = 0;
    int32_t my_dense_at_peer = 0;
    int32_t op_offset = 0;
    int32_t op_count = 0;
    int32_t _pad = 0;
};
static_assert(sizeof(PPGinPeerBucket) == 24, "PPGinPeerBucket size mismatch");

struct alignas(16) PPGinInlineOp {
    uint64_t ptr = 0;
    uint64_t nbytes = 0;
    int32_t peer_world = 0;
    int32_t dense_peer = 0;
    int32_t my_dense_at_peer = 0;
    int32_t _pad = 0;
};
static_assert(sizeof(PPGinInlineOp) == 32, "PPGinInlineOp size mismatch");

struct alignas(16) PPInterSendChunk {
    uint64_t user_src = 0;
    uint64_t stage_dst = 0;
    uint64_t freed_flag_addr = 0;
    uint64_t staged_flag_addr = 0;
    uint64_t stage_round = 0;
    uint64_t done_counter_addr = 0;
    uint32_t chunk_bytes = 0;
    uint32_t num_stripes = 1;
    uint32_t local_slot = 0;
    uint32_t _pad = 0;
};
static_assert(sizeof(PPInterSendChunk) == 64, "PPInterSendChunk size mismatch");

struct alignas(8) PPInterSendSlotBucket {
    int32_t local_slot = 0;
    int32_t chunk_offset = 0;
    int32_t chunk_count = 0;
    int32_t owner_sm = 0;
    int32_t cursor = 0;
    int32_t _pad = 0;
};
static_assert(sizeof(PPInterSendSlotBucket) == 24, "PPInterSendSlotBucket size mismatch");

struct alignas(16) PPInterRecvChunk {
    uint64_t stage_src = 0;
    uint64_t user_dst = 0;
    uint64_t ready_flag_addr = 0;
    uint64_t acked_flag_addr = 0;
    uint64_t recv_seq = 0;
    uint64_t done_counter_addr = 0;
    uint32_t chunk_bytes = 0;
    uint32_t num_stripes = 1;
    uint32_t _pad0 = 0;
    uint32_t _pad1 = 0;
};
static_assert(sizeof(PPInterRecvChunk) == 64, "PPInterRecvChunk size mismatch");

struct alignas(8) PPInterRecvPeerBucket {
    int32_t dense_src = 0;
    int32_t chunk_offset = 0;
    int32_t chunk_count = 0;
    int32_t owner_sm = 0;
    int32_t cursor = 0;
    int32_t _pad = 0;
};
static_assert(sizeof(PPInterRecvPeerBucket) == 24, "PPInterRecvPeerBucket size mismatch");

struct PPBatchParams {
    void* data_buffer = nullptr;
    void* signal_buffer = nullptr;
    uint64_t buffer_bytes = 0;
    uint64_t sig_base_offset = 0;
    uint64_t slot_bytes = 0;
    uint64_t sub_slot_bytes = 0;
    int32_t rank = 0;
    int32_t intra_active_sms = 1;

    PPIntraOp inline_send_op{};
    PPIntraOp inline_recv_op{};

    const PPIntraPeerBucket* intra_send_buckets = nullptr;
    const PPIntraOp* intra_send_ops = nullptr;
    const PPIntraPeerBucket* intra_recv_buckets = nullptr;
    const PPIntraOp* intra_recv_ops = nullptr;

    PPInterSendSlotBucket* inter_send_buckets = nullptr;
    const PPInterSendChunk* inter_send_chunks = nullptr;
    PPInterRecvPeerBucket* inter_recv_buckets = nullptr;
    const PPInterRecvChunk* inter_recv_chunks = nullptr;

    int32_t num_intra_send_buckets = 0;
    int32_t num_intra_recv_buckets = 0;
    int32_t num_inter_send_buckets = 0;
    int32_t num_inter_recv_buckets = 0;
    int32_t use_inline_send = 0;
    int32_t use_inline_recv = 0;

    ncclDevComm dev_comm{};
    ncclWindow_t gin_win = nullptr;
    uint64_t* gin_seq_buf = nullptr;
    PPBucketState* gin_send_state_gmem = nullptr;
    PPBucketState* gin_recv_state_gmem = nullptr;
    uint64_t inter_recv_base = 0;
    uint64_t inter_send_base = 0;
    uint64_t inter_sub_slot_bytes = 0;
    int32_t inter_gin_sms = 0;
    int32_t num_inter_peers = 0;
    int32_t inter_ring = 4;
    int32_t send_ring_depth = 16;

    PPGinInlineOp inline_gin_send[2]{};
    PPGinInlineOp inline_gin_recv[2]{};
    const PPGinPeerBucket* gin_send_buckets = nullptr;
    const PPGinOp* gin_send_ops = nullptr;
    const PPGinPeerBucket* gin_recv_buckets = nullptr;
    const PPGinOp* gin_recv_ops = nullptr;
    int32_t num_gin_send_buckets = 0;
    int32_t num_gin_recv_buckets = 0;
    int32_t use_inline_gin_send = 0;
    int32_t use_inline_gin_recv = 0;
    uint64_t* gin_req_buf = nullptr;
    uint64_t inter_eff_sub_slot_bytes = 0;
    uint64_t inter_slot_bytes = 0;
    uint32_t gin_sig_base = 0;
    uint32_t _pad_gin_sig_base = 0;
};

// Compute SM intra-domain sub-slot layout ensuring sub_slot_bytes is 32B-aligned,
// >= 16 KiB, and per-(peer, sm_id) 64B signal blocks fit inside SIGNAL_BYTES.
void compute_pp_sm_layout(
    int num_sms,
    int nvl_local_ranks,
    size_t slot_bytes,
    size_t sig_base_offset,
    size_t signal_bytes,
    int& out_intra_active_sms,
    size_t& out_sub_slot_bytes);

void compute_pp_gin_layout(
    int num_sms,
    int requested_gin_sms,
    int num_inter_peers,
    size_t slot_bytes,
    int& out_inter_gin_sms,
    size_t& out_inter_sub_slot_bytes,
    bool split_ctx = false);

struct PPSmBatchInput {
    const std::vector<P2POpDesc>* intra_sends = nullptr;
    const std::vector<P2POpDesc>* intra_recvs = nullptr;
    const std::vector<P2POpDesc>* inter_sends = nullptr;
    const std::vector<P2POpDesc>* inter_recvs = nullptr;

    int rank = 0;
    int nvl_local_ranks = 1;
    int intra_ring = 4;
    int inter_ring = 4;
    int send_ring_depth = 0;
    int num_inter_peers = 0;
    int num_sms = 0;
    int intra_active_sms = 1;
    int inter_gin_sms = 0;
    int kernel_backend = 0;
    bool use_gin_inter = false;
    bool gin_split_ctx = false;
    bool gin_async_flush = false;
    bool gin_peer_ring = false;
    bool gin_exit_flush = false;
    bool gin_lead_chunk = false;
    int gin_lead_kb = 64;
    uint64_t gin_thread_stage_max_bytes = 0;
    bool tma_l2_staging = false;
    bool tma_2w = false;
    bool use_kernel_cache = false;
    int gin_sharing_mode = 0;
    int tma_chunk_kb = 16;

    size_t slot_bytes = 0;
    size_t inter_slot_bytes = 0;
    size_t sub_slot_bytes = 0;
    size_t inter_sub_slot_bytes = 0;
    size_t inter_eff_sub_slot_bytes = 0;
    size_t buffer_bytes = 0;
    size_t sig_base_offset = 0;
    size_t inter_recv_base = 0;
    size_t inter_send_base = 0;

    void* data_buffer = nullptr;
    void* signal_buffer = nullptr;
    ncclDevComm dev_comm{};
    ncclWindow_t gin_win = nullptr;
    uint64_t* gin_seq_buf = nullptr;
    uint64_t* gin_req_buf = nullptr;
    uint32_t gin_sig_base = 0;

    std::vector<uint64_t>* inter_send_seq = nullptr;
    std::vector<uint64_t>* inter_recv_seq = nullptr;
    uint64_t* local_send_cursor = nullptr;
    PPInterDomainIbEngine* inter_ib_engine = nullptr;
};

struct PPKernelCacheKey {
    int device_id = 0;
    int nvl = 0;
    int intra_ring = 0;
    int chunk_bytes = 0;
    int stages = 0;
    int gin_sharing_mode = 0;
    int gin_lead_kb = 0;
    int thread_group_size = 0;
    uint16_t flags = 0;

    bool operator==(const PPKernelCacheKey&) const = default;
};

class PPSmExecutor {
public:
    PPSmExecutor() = default;
    ~PPSmExecutor();

    PPSmExecutor(const PPSmExecutor&) = delete;
    PPSmExecutor& operator=(const PPSmExecutor&) = delete;

    void launch_batch(const PPSmBatchInput& in, const at::cuda::CUDAStream& stream);
    void destroy();

private:
    static constexpr size_t kDescRingSize = 64;

    struct DescSlot {
        uint8_t* host_buf = nullptr;
        uint8_t* dev_buf = nullptr;
        size_t cap_bytes = 0;
        std::optional<EventHandle> done_evt;
    };

    DescSlot& acquire_desc_slot(size_t needed_bytes);

    std::array<DescSlot, kDescRingSize> desc_ring_{};
    size_t desc_cursor_ = 0;

    bool device_info_cached_ = false;
    int cached_device_id_ = 0;
    int cached_arch_major_ = 0;
    int cached_device_smem_bytes_ = 0;
    int cached_backend_req_ = -1;
    int cached_resolved_backend_ = 0;

    PPKernelCacheKey last_cache_key_{};
    std::shared_ptr<void> last_kernel_owner_;
    CUfunction last_kernel_fn_ = nullptr;
    int last_smem_configured_ = 0;

    std::vector<PPIntraPeerBucket> scratch_intra_send_buckets_;
    std::vector<PPIntraOp> scratch_intra_send_ops_;
    std::vector<PPIntraPeerBucket> scratch_intra_recv_buckets_;
    std::vector<PPIntraOp> scratch_intra_recv_ops_;
    std::vector<PPGinPeerBucket> scratch_gin_send_buckets_;
    std::vector<PPGinOp> scratch_gin_send_ops_;
    std::vector<PPGinPeerBucket> scratch_gin_recv_buckets_;
    std::vector<PPGinOp> scratch_gin_recv_ops_;
    std::vector<PPInterTxDesc> scratch_tx_batch_;
    std::vector<PPInterSendSlotBucket> scratch_inter_send_buckets_;
    std::vector<PPInterSendChunk> scratch_inter_send_chunks_;
    std::vector<PPInterRecvPeerBucket> scratch_inter_recv_buckets_;
    std::vector<PPInterRecvChunk> scratch_inter_recv_chunks_;
};

}  // namespace pace

#endif  // PACE_COLLECTIVE_PP_PP_SM_HPP_
