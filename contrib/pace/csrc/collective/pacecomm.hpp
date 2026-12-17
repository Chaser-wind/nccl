// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef PACE_COLLECTIVE_PACECOMM_HPP_
#define PACE_COLLECTIVE_PACECOMM_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <torch/types.h>

#include "collective/pp/pp_ib_backend.hpp"
#include "collective/pp/pp_sm.hpp"
#include "collective/pp/ppcomm.hpp"
#include "collective/sg/sg.cuh"
#include "runtime/gincomm.hpp"
#include "services/event.hpp"

namespace pace {

enum PaceCapBits : uint32_t {
    PACE_CAP_NONE = 0u,
    PACE_CAP_AG   = 1u << 0,
    PACE_CAP_RS   = 1u << 1,
    PACE_CAP_SG   = 1u << 2,
    PACE_CAP_PP   = 1u << 3,
    PACE_CAP_ALL  = PACE_CAP_AG | PACE_CAP_RS | PACE_CAP_SG | PACE_CAP_PP,
};

struct PaceAgConfig {
    int unroll = 64;
    int nvl_ring = 4;
    int rdma_ring = 4;
    int num_sms = 32;
    bool use_ring = true;
    bool use_graph = false;
    bool force_graph_capture = false;
    int min_graph_nodes = 32;
    bool d2d_over_p2p = false;
    int kernel_backend = 0;
    int zero_sm_rdma_backend = 0;
};

struct PaceRsConfig {
    int unroll = 32;
    int nvl_ring = 4;
    int rdma_ring = 4;
    int num_sms = 32;
    bool use_wg = true;
    int kernel_backend = 0;
};

struct PaceSgConfig {
    int unroll = 32;
    int nvl_ring = 4;
    int rdma_ring = 4;
    int num_sms = 32;
    bool use_graph = false;
    bool force_graph_capture = false;
    int min_graph_nodes = 32;
    bool d2d_over_p2p = false;
    int kernel_backend = 0;
    int zero_sm_rdma_backend = 0;
};

struct PacePpConfig {
    int unroll = 128;
    int nvl_ring = 4;
    int rdma_ring = 8;
    int num_sms = 32;
    int kernel_backend = 0;
};

class PaceComm {
public:
    Comm comm;

    PaceComm(
        int rank,
        int num_ranks,
        int num_local_ranks,
        uint32_t capabilities,
        std::vector<int> topo_key,
        PaceAgConfig ag_cfg = {},
        PaceRsConfig rs_cfg = {},
        PaceSgConfig sg_cfg = {},
        PacePpConfig pp_cfg = {},
        int p2p_domain_size = 0,
        int device_id = -1,
        size_t min_buffer_bytes = 0);
    ~PaceComm();

    // Lifecycle (mirrors Comm/PPComm for bootstrap_runtime compatibility)
    pybind11::bytearray GenHeadInfo();
    std::tuple<int64_t, int64_t, int64_t> GetStream() const;
    size_t GetSharedMemoryBytes() const;
    int Connect(pybind11::bytearray head_info);
    void Destroy();

    // Inspection
    uint32_t capabilities() const;
    bool has_cap(uint32_t cap_bit) const;
    int p2p_domain_size() const;
    int num_p2p_domains() const;
    int nccl_lsa_team_size() const;
    int gin_ctx_count() const;
    size_t shared_buffer_bytes() const;
    size_t signal_arena_bytes() const;
    size_t cap_buffer_bytes(uint32_t cap_bit) const;
    uint32_t cap_gin_sig_base(uint32_t cap_bit) const;
    uint32_t total_gin_sigs() const;
    uint64_t barrier_count() const;
    uint32_t active_cap() const;
    int ag_num_sms() const;
    int rs_num_sms() const;
    int sg_num_sms() const;
    int pp_num_sms() const;
    int out_numel_alignment() const;  // 4
    bool is_p2p_peer(int peer_rank) const;
    std::string inter_backend_name() const;
    size_t pp_slot_bytes() const;
    int pp_ring_size() const;
    int pp_inter_ring_size() const;
    size_t pp_intra_buffer_bytes() const;
    size_t pp_inter_buffer_bytes() const;

    // Cross-collective / cross-rank GPU barrier
    std::optional<EventHandle> Barrier(uint64_t stream_ptr = 0, bool async_op = false);

    // Collectives (exact signatures matching AGComm/RSComm/SGComm/PPComm)
    std::tuple<std::optional<torch::Tensor>, std::optional<EventHandle>> AllGather(
        const std::vector<torch::Tensor>& src,
        const std::optional<std::vector<torch::Tensor>>& output_tensors,
        std::optional<EventHandle>& previous_event,
        bool async,
        int input_dtype_mapping);

    std::tuple<torch::Tensor, std::optional<EventHandle>> ReduceScatter(
        const std::vector<torch::Tensor>& src,
        int red_op,
        float extra_mul,
        float extra_post_mul,
        int out_cast_type,
        std::optional<torch::Tensor>& output,
        std::optional<EventHandle>& previous_event,
        bool async);

    std::tuple<std::vector<torch::Tensor>, std::optional<EventHandle>> ScatterGather(
        const std::vector<torch::Tensor>& src,
        int scatter_dim,
        int gather_dim,
        std::optional<EventHandle>& previous_event,
        bool async,
        const std::optional<std::vector<torch::Tensor>>& out);

    EventHandle Send(const torch::Tensor& tensor, int dst, uint64_t stream_ptr = 0, bool async_op = false);
    EventHandle Recv(torch::Tensor tensor, int src, uint64_t stream_ptr = 0, bool async_op = false);
    EventHandle BatchIsendIrecv(
        const std::vector<torch::Tensor>& send_tensors,
        const std::vector<int>& send_dsts,
        const std::vector<torch::Tensor>& recv_tensors,
        const std::vector<int>& recv_srcs,
        uint64_t stream_ptr = 0,
        bool async_op = false);

private:
    void* ag_signal_buffer() const;
    void* rs_signal_buffer() const;
    void* sg_signal_buffer() const;
    void* pp_signal_buffer() const;
    void* barrier_signal_buffer() const;

    void drain_active_cap(const at::cuda::CUDAStream& stream);
    void run_barrier_on_stream(const at::cuda::CUDAStream& stream);
    void transition_to(uint32_t next_cap, const at::cuda::CUDAStream& launch_stream);
    at::cuda::CUDAStream resolve_user_stream(uint64_t stream_ptr) const;

    void* pp_peer_recv_slot_ptr(int dst_local, int src_local, uint64_t seq) const;
    void* pp_inter_recv_slot_ptr(int dense_src, size_t slot) const;
    void* pp_inter_send_slot_ptr(size_t local_slot) const;
    uint64_t* pp_data_ready_ptr(int dst_local, int src_local) const;
    uint64_t* pp_slot_ack_ptr(int src_local, int dst_local) const;

    void pp_enqueue_intra_sends(const std::vector<P2POpDesc>& sends, cudaStream_t stream);
    void pp_enqueue_intra_recvs(const std::vector<P2POpDesc>& recvs, cudaStream_t stream);
    void pp_enqueue_inter_sends(const std::vector<P2POpDesc>& sends, cudaStream_t stream);
    void pp_enqueue_inter_recvs(const std::vector<P2POpDesc>& recvs, cudaStream_t stream);

    std::mutex lock_;

    uint32_t capabilities_ = PACE_CAP_NONE;
    PaceAgConfig ag_cfg_{};
    PaceRsConfig rs_cfg_{};
    PaceSgConfig sg_cfg_{};
    PacePpConfig pp_cfg_{};
    size_t min_buffer_bytes_ = 0;

    // Shared data buffer + per-capability sizing and disjoint signal arena offsets
    size_t ag_buffer_bytes_ = 0;
    size_t rs_buffer_bytes_ = 0;
    size_t sg_buffer_bytes_ = 0;
    size_t pp_buffer_bytes_ = 0;

    size_t ag_sig_offset_ = 0;
    size_t rs_sig_offset_ = 0;
    size_t sg_sig_offset_ = 0;
    size_t pp_sig_offset_ = 0;
    size_t barrier_sig_offset_ = 0;

    // Disjoint GIN signal bases
    uint32_t ag_gin_sig_base_ = 0;
    uint32_t rs_gin_sig_base_ = 0;
    uint32_t sg_gin_sig_base_ = 0;
    uint32_t pp_gin_sig_base_ = 0;
    uint32_t barrier_gin_sig_base_ = 0;
    int ag_arrival_sig_base_ = 0;
    int rs_arrival_sig_base_ = 0;

    // Cross-collective transition & barrier state machine
    uint32_t active_cap_ = PACE_CAP_NONE;
    bool barrier_clean_ = false;
    uint64_t barrier_epoch_ = 0;
    bool auto_barrier_before_pp_ = false;

    // Separate batch-memop scratch for 0-SM AG/SG so they never clobber SM FillArgs mparam
    CUstreamBatchMemOpParams* zero_sm_mparam_ = nullptr;

    // AG effective config & runtime state
    int ag_eff_unroll_ = 64;
    int ag_eff_nvl_ring_ = 4;
    int ag_eff_rdma_ring_ = 4;
    int ag_eff_num_sms_ = 0;
    int ag_round_n_ = 0;
    size_t ag_send_slots_ = 0;

    // RS effective config & runtime state
    int rs_eff_unroll_ = 32;
    int rs_eff_nvl_ring_ = 4;
    int rs_eff_rdma_ring_ = 4;
    int rs_eff_num_sms_ = 0;
    int rs_round_n_ = 0;

    // SG effective config & runtime state
    int sg_eff_unroll_ = 32;
    int sg_eff_nvl_ring_ = 4;
    int sg_eff_rdma_ring_ = 4;
    int sg_eff_num_sms_ = 0;
    int sg_round_n_ = 0;
    size_t sg_send_slots_ = 0;
    int sg_split_ctx_override_ = -1;
    SgNoExitAckState sg_no_exit_ack_state_{};
    SgHostCache sg_host_cache_{};

    // PP effective config & runtime state
    int pp_num_sms_ = 0;
    int pp_intra_active_sms_ = 0;
    int pp_inter_gin_sms_ = 0;
    int pp_intra_ring_ = 4;
    int pp_inter_ring_ = 4;
    int pp_num_inter_peers_ = 0;
    int pp_send_ring_depth_ = 0;
    size_t pp_slot_bytes_ = 0;
    size_t pp_inter_slot_bytes_ = 0;
    size_t pp_sub_slot_bytes_ = 0;
    size_t pp_inter_sub_slot_bytes_ = 0;
    size_t pp_inter_eff_sub_slot_bytes_ = 0;
    size_t pp_inter_recv_base_ = 0;
    size_t pp_inter_send_base_ = 0;
    size_t pp_sig_base_offset_ = 0;
    bool pp_use_gin_inter_ = false;
    bool pp_gin_split_ctx_ = false;
    bool pp_gin_async_flush_ = false;
    bool pp_gin_peer_ring_ = false;
    bool pp_gin_exit_flush_ = false;
    bool pp_gin_lead_chunk_ = false;
    bool pp_tma_l2_staging_ = false;
    bool pp_tma_2w_ = false;
    bool pp_direct_sync_stream_ = false;
    bool pp_use_kernel_cache_ = false;
    int pp_gin_sharing_mode_ = 0;
    int pp_gin_lead_kb_ = 64;
    int pp_tma_chunk_kb_ = 16;
    uint64_t pp_gin_thread_stage_max_bytes_ = 0;
    uint64_t* pp_gin_seq_buf_ = nullptr;
    uint64_t* pp_gin_req_buf_ = nullptr;

    std::vector<uint64_t> pp_send_seq_;
    std::vector<uint64_t> pp_recv_seq_;
    std::vector<uint64_t> pp_inter_send_seq_;
    std::vector<uint64_t> pp_inter_recv_seq_;
    uint64_t pp_local_send_cursor_ = 0;

    std::vector<P2POpDesc> pp_scratch_intra_sends_;
    std::vector<P2POpDesc> pp_scratch_intra_recvs_;
    std::vector<P2POpDesc> pp_scratch_inter_sends_;
    std::vector<P2POpDesc> pp_scratch_inter_recvs_;
    std::vector<P2POpDesc> pp_scratch_self_sends_;
    std::vector<P2POpDesc> pp_scratch_self_recvs_;

    cudaStream_t pp_inter_recv_stream_ = nullptr;
    std::shared_ptr<IbVerbsTransport> pp_inter_ib_transport_;
    std::unique_ptr<PPInterDomainIbEngine> pp_inter_ib_engine_;
    std::unique_ptr<PPSmExecutor> pp_sm_executor_;
};

}  // namespace pace

#endif  // PACE_COLLECTIVE_PACECOMM_HPP_
