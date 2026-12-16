// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef PACE_COLLECTIVE_PP_PPCOMM_HPP_
#define PACE_COLLECTIVE_PP_PPCOMM_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <torch/types.h>

#include "collective/pp/pp_ib_backend.hpp"
#include "collective/pp/pp_sm.hpp"
#include "runtime/gincomm.hpp"
#include "services/event.hpp"

namespace pace {

struct P2POpDesc {
    void* ptr = nullptr;
    size_t nbytes = 0;
    int peer = -1;
    bool is_send = false;
};

class PPComm {
public:
    Comm comm;

    PPComm(int rank,
           int num_ranks,
           int num_local_ranks,
           int unroll,
           int nvl_ring,
           int rdma_ring,
           int device_id,
           std::vector<int> topo_key,
           bool has_nccl_comm = true,
           int p2p_domain_size = 0,
           int num_sms = 0,
           int kernel_backend = 0);
    ~PPComm();

    int Connect(pybind11::bytearray head_info);
    int ConnectIpc(pybind11::bytearray head_info);
    int ConnectNccl(pybind11::bytearray head_info);
    void Destroy();

    bool has_nccl_comm() const { return allow_nccl_comm_ && comm.transport.global_comm != nullptr; }
    bool is_p2p_peer(int peer_rank) const;
    int nvl_local_ranks() const { return comm.topo.nvl_local_ranks; }
    int p2p_domain_size() const { return comm.p2p_domain_size(); }
    int num_p2p_domains() const { return comm.num_p2p_domains(); }
    int nccl_lsa_team_size() const { return comm.nccl_lsa_team_size(); }
    int gin_ctx_count() const { return comm.gin_ctx_count(); }
    int num_sms() const { return num_sms_; }
    std::string kernel_backend_name() const;
    size_t slot_bytes() const { return slot_bytes_; }
    int ring_size() const { return intra_ring_; }
    int inter_ring_size() const { return inter_ring_; }
    size_t intra_buffer_bytes() const;
    size_t inter_buffer_bytes() const {
        if (num_inter_peers_ <= 0) return 0;
        if (use_gin_inter_) {
            return static_cast<size_t>(inter_ring_) *
                   static_cast<size_t>(inter_gin_sms_) * inter_sub_slot_bytes_;
        }
        return static_cast<size_t>(inter_ring_) *
               (inter_slot_bytes_ > 0 ? inter_slot_bytes_ : slot_bytes_);
    }
    std::string inter_backend_name() const;

    EventHandle Send(const torch::Tensor& tensor,
                     int dst,
                     uint64_t stream_ptr = 0,
                     bool async_op = false);

    EventHandle Recv(torch::Tensor tensor,
                     int src,
                     uint64_t stream_ptr = 0,
                     bool async_op = false);

    EventHandle BatchIsendIrecv(const std::vector<torch::Tensor>& send_tensors,
                                const std::vector<int>& send_dsts,
                                const std::vector<torch::Tensor>& recv_tensors,
                                const std::vector<int>& recv_srcs,
                                uint64_t stream_ptr = 0,
                                bool async_op = false);

private:
    void* peer_recv_slot_ptr(int dst_local, int src_local, uint64_t seq) const;
    void* inter_recv_slot_ptr(int dense_src, size_t slot) const;
    void* inter_send_slot_ptr(size_t local_slot) const;
    uint64_t* data_ready_ptr(int dst_local, int src_local) const;
    uint64_t* slot_ack_ptr(int src_local, int dst_local) const;

    void enqueue_intra_sends(const std::vector<P2POpDesc>& sends, cudaStream_t stream);
    void enqueue_intra_recvs(const std::vector<P2POpDesc>& recvs, cudaStream_t stream);
    void enqueue_inter_sends(const std::vector<P2POpDesc>& sends, cudaStream_t stream);
    void enqueue_inter_recvs(const std::vector<P2POpDesc>& recvs, cudaStream_t stream);

    at::cuda::CUDAStream resolve_user_stream(uint64_t stream_ptr) const;

    std::mutex lock_;
    int num_sms_ = 0;
    int intra_active_sms_ = 0;
    int inter_gin_sms_ = 0;
    int intra_ring_ = 4;
    int inter_ring_ = 4;
    int num_inter_peers_ = 0;
    int send_ring_depth_ = 0;
    size_t slot_bytes_ = 0;
    size_t inter_slot_bytes_ = 0;
    size_t sub_slot_bytes_ = 0;
    size_t inter_sub_slot_bytes_ = 0;
    size_t inter_eff_sub_slot_bytes_ = 0;
    size_t inter_recv_base_ = 0;
    size_t inter_send_base_ = 0;
    size_t sig_base_offset_ = 0;
    bool allow_nccl_comm_ = true;
    bool use_gin_inter_ = false;
    bool gin_split_ctx_ = false;
    bool gin_async_flush_ = false;
    bool gin_peer_ring_ = false;
    bool gin_exit_flush_ = false;
    bool gin_lead_chunk_ = false;
    bool tma_l2_staging_ = false;
    bool tma_2w_ = false;
    bool direct_sync_stream_ = false;
    bool use_kernel_cache_ = false;
    int gin_sharing_mode_ = 0;
    int gin_lead_kb_ = 64;
    int tma_chunk_kb_ = 16;
    uint64_t gin_thread_stage_max_bytes_ = 0;
    uint64_t* gin_seq_buf_ = nullptr;
    uint64_t* gin_req_buf_ = nullptr;

    std::vector<uint64_t> send_seq_;
    std::vector<uint64_t> recv_seq_;
    std::vector<uint64_t> inter_send_seq_;
    std::vector<uint64_t> inter_recv_seq_;
    uint64_t local_send_cursor_ = 0;

    std::vector<P2POpDesc> scratch_intra_sends_;
    std::vector<P2POpDesc> scratch_intra_recvs_;
    std::vector<P2POpDesc> scratch_inter_sends_;
    std::vector<P2POpDesc> scratch_inter_recvs_;
    std::vector<P2POpDesc> scratch_self_sends_;
    std::vector<P2POpDesc> scratch_self_recvs_;

    cudaStream_t inter_recv_stream_ = nullptr;
    std::shared_ptr<IbVerbsTransport> inter_ib_transport_;
    std::unique_ptr<PPInterDomainIbEngine> inter_ib_engine_;
    std::unique_ptr<PPSmExecutor> sm_executor_;
};

}  // namespace pace

#endif  // PACE_COLLECTIVE_PP_PPCOMM_HPP_
