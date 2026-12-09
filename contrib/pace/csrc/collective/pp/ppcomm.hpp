// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef PACE_COLLECTIVE_PP_PPCOMM_HPP_
#define PACE_COLLECTIVE_PP_PPCOMM_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <torch/types.h>

#include "runtime/gincomm.hpp"
#include "services/event.hpp"

namespace pace {

struct P2POpDesc {
    void* ptr = nullptr;
    size_t nbytes = 0;
    int peer = -1;
    bool is_send = false;
};

class InterDomainBackend {
public:
    virtual ~InterDomainBackend() = default;
    virtual const char* name() const = 0;
    virtual bool available() const = 0;
    virtual void execute_batch(const std::vector<P2POpDesc>& ops, cudaStream_t stream) = 0;
};

using InterDomainBackendFactory = std::function<std::unique_ptr<InterDomainBackend>(const Comm&)>;

void register_ibverbs_p2p_backend_factory(InterDomainBackendFactory factory);

std::unique_ptr<InterDomainBackend> create_inter_domain_backend(
    const Comm& comm, bool allow_nccl_comm = true);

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
           int p2p_domain_size = 0);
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
    size_t slot_bytes() const { return slot_bytes_; }
    int ring_size() const { return ring_size_; }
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
    uint64_t* data_ready_ptr(int dst_local, int src_local) const;
    uint64_t* slot_ack_ptr(int src_local, int dst_local) const;

    void enqueue_intra_sends(const std::vector<P2POpDesc>& sends, cudaStream_t stream);
    void enqueue_intra_recvs(const std::vector<P2POpDesc>& recvs, cudaStream_t stream);

    at::cuda::CUDAStream resolve_user_stream(uint64_t stream_ptr) const;

    std::mutex lock_;
    int ring_size_ = 4;
    size_t slot_bytes_ = 0;
    size_t sig_base_offset_ = 0;
    bool allow_nccl_comm_ = true;

    std::vector<uint64_t> send_seq_;
    std::vector<uint64_t> recv_seq_;
    std::unique_ptr<InterDomainBackend> inter_backend_;
};

}  // namespace pace

#endif  // PACE_COLLECTIVE_PP_PPCOMM_HPP_
