// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "collective/pp/ppcomm.hpp"

#include <algorithm>
#include <cstring>
#include <deque>
#include <utility>

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include "util/error.hpp"
#include "util/math.hpp"

namespace pace {

namespace {

constexpr size_t kSlotUnitBytes = sizeof(int4) * 1024;  // 16 KiB per unroll unit
constexpr size_t kSignalAlignBytes = 64;

struct PeerOpState {
    uint8_t* ptr = nullptr;
    size_t remaining = 0;
};

void emit_wait_value_64(cudaStream_t stream, uint64_t* addr, uint64_t value) {
    CUstreamBatchMemOpParams param;
    std::memset(&param, 0, sizeof(param));
    param.operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
    param.waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
    param.waitValue.address = reinterpret_cast<CUdeviceptr>(addr);
    param.waitValue.value64 = value;
    param.waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
    CUCHECK(cuStreamBatchMemOp(static_cast<CUstream>(stream), 1, &param, 0));
}

void emit_write_value_64(cudaStream_t stream, uint64_t* addr, uint64_t value) {
    CUstreamBatchMemOpParams param;
    std::memset(&param, 0, sizeof(param));
    param.operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
    param.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
    param.writeValue.address = reinterpret_cast<CUdeviceptr>(addr);
    param.writeValue.value64 = value;
    param.writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
    CUCHECK(cuStreamBatchMemOp(static_cast<CUstream>(stream), 1, &param, 0));
}

void validate_p2p_tensor(const torch::Tensor& tensor) {
    HOST_ASSERT(tensor.defined());
    HOST_ASSERT(tensor.is_cuda());
    HOST_ASSERT(tensor.is_contiguous());
}

void safe_stream_wait(const at::cuda::CUDAStream& dst, const at::cuda::CUDAStream& src) {
    if (dst.id() != src.id()) {
        stream_wait(dst, src);
    }
}

}  // namespace

PPComm::PPComm(int rank,
               int num_ranks,
               int num_local_ranks,
               int unroll,
               int nvl_ring,
               int rdma_ring,
               int device_id,
               std::vector<int> topo_key,
               bool has_nccl_comm,
               int p2p_domain_size)
    : comm(rank,
           num_ranks,
           num_local_ranks,
           std::max(1, unroll),
           std::max(1, nvl_ring),
           std::max(0, rdma_ring),
           /*num_sms=*/0,
           std::move(topo_key),
           /*marshals_args=*/false,
           /*kernel_backend=*/0,
           p2p_domain_size),
      ring_size_(std::max(1, nvl_ring)),
      allow_nccl_comm_(has_nccl_comm) {
    if (device_id >= 0) {
        comm.topo.cuda_device_id = device_id;
    }
    const size_t eff_unroll = static_cast<size_t>(std::max(1, unroll));
    slot_bytes_ = kSlotUnitBytes * eff_unroll;

    comm.post_connect_fn = [this]() {
        const int nvl = comm.topo.nvl_local_ranks;
        HOST_ASSERT(nvl > 0);
        comm.buffer.buffer_bytes =
            static_cast<size_t>(nvl) * static_cast<size_t>(ring_size_) * slot_bytes_;
        comm.buffer.scratch_bytes = 0;
        // PPComm does not use GIN device comms; inter-domain transfers use
        // InterDomainBackend (NCCL P2P or registered IB Verbs backend).
        comm.transport.gin_sigs = 0;
        comm.transport.gin_qps = 0;

        sig_base_offset_ = align_up<size_t>(
            static_cast<size_t>(nvl) * sizeof(void*), kSignalAlignBytes);
        HOST_ASSERT(sig_base_offset_ + 2 * static_cast<size_t>(nvl) * sizeof(uint64_t) <= SIGNAL_BYTES);

        send_seq_.assign(static_cast<size_t>(nvl), 0);
        recv_seq_.assign(static_cast<size_t>(nvl), 0);
    };
}

PPComm::~PPComm() {
    Destroy();
}

int PPComm::Connect(pybind11::bytearray head_info) {
    const int rc = comm.Connect(std::move(head_info));
    inter_backend_ = create_inter_domain_backend(comm, allow_nccl_comm_);
    return rc;
}

int PPComm::ConnectIpc(pybind11::bytearray head_info) {
    return Connect(std::move(head_info));
}

int PPComm::ConnectNccl(pybind11::bytearray head_info) {
    return Connect(std::move(head_info));
}

void PPComm::Destroy() {
    inter_backend_.reset();
    comm.Destroy();
}

bool PPComm::is_p2p_peer(int peer_rank) const {
    if (peer_rank < 0 || peer_rank >= comm.topo.num_ranks) return false;
    return (peer_rank / comm.topo.nvl_local_ranks) == (comm.topo.rank / comm.topo.nvl_local_ranks);
}

std::string PPComm::inter_backend_name() const {
    return inter_backend_ ? std::string(inter_backend_->name()) : std::string("none");
}

void* PPComm::peer_recv_slot_ptr(int dst_local, int src_local, uint64_t seq) const {
    HOST_ASSERT(dst_local >= 0 && dst_local < comm.topo.nvl_local_ranks);
    HOST_ASSERT(src_local >= 0 && src_local < comm.topo.nvl_local_ranks);
    HOST_ASSERT(seq > 0);
    const size_t slot = static_cast<size_t>((seq - 1) % static_cast<uint64_t>(ring_size_));
    const size_t offset =
        (static_cast<size_t>(src_local) * static_cast<size_t>(ring_size_) + slot) * slot_bytes_;
    return reinterpret_cast<uint8_t*>(comm.buffer.p2p_ptrs[dst_local]) + offset;
}

uint64_t* PPComm::data_ready_ptr(int dst_local, int src_local) const {
    uint8_t* base = reinterpret_cast<uint8_t*>(comm.buffer.p2p_ptrs[dst_local]) +
                    comm.buffer.buffer_bytes + sig_base_offset_;
    return reinterpret_cast<uint64_t*>(base) + src_local;
}

uint64_t* PPComm::slot_ack_ptr(int src_local, int dst_local) const {
    uint8_t* base = reinterpret_cast<uint8_t*>(comm.buffer.p2p_ptrs[src_local]) +
                    comm.buffer.buffer_bytes + sig_base_offset_;
    return reinterpret_cast<uint64_t*>(base) + comm.topo.nvl_local_ranks + dst_local;
}

at::cuda::CUDAStream PPComm::resolve_user_stream(uint64_t stream_ptr) const {
    if (stream_ptr != 0) {
        return at::cuda::getStreamFromExternal(
            reinterpret_cast<cudaStream_t>(stream_ptr),
            static_cast<c10::DeviceIndex>(comm.topo.cuda_device_id));
    }
    return at::cuda::getCurrentCUDAStream();
}

void PPComm::enqueue_intra_sends(const std::vector<P2POpDesc>& sends, cudaStream_t stream) {
    const int nvl = comm.topo.nvl_local_ranks;
    const int my_local = comm.topo.rank % nvl;
    std::vector<std::deque<PeerOpState>> queues(static_cast<size_t>(nvl));
    std::vector<int> active_peers;

    for (const auto& op : sends) {
        if (op.nbytes == 0) continue;
        const int dst_local = op.peer % nvl;
        if (queues[dst_local].empty()) {
            active_peers.push_back(dst_local);
        }
        queues[dst_local].push_back({reinterpret_cast<uint8_t*>(op.ptr), op.nbytes});
    }
    std::sort(active_peers.begin(), active_peers.end());

    // Round-robin 1 ring slot per active peer per step so no peer blocks another.
    bool progress = true;
    while (progress) {
        progress = false;
        for (int dst_local : active_peers) {
            auto& q = queues[dst_local];
            if (q.empty()) continue;
            progress = true;
            auto& cur = q.front();
            const size_t chunk = std::min(cur.remaining, slot_bytes_);
            const uint64_t seq = ++send_seq_[dst_local];

            if (seq > static_cast<uint64_t>(ring_size_)) {
                emit_wait_value_64(stream, slot_ack_ptr(my_local, dst_local),
                                   seq - static_cast<uint64_t>(ring_size_));
            }
            void* dst_slot = peer_recv_slot_ptr(dst_local, my_local, seq);
            CUDACHECK(cudaMemcpyAsync(dst_slot, cur.ptr, chunk, cudaMemcpyDeviceToDevice, stream));
            emit_write_value_64(stream, data_ready_ptr(dst_local, my_local), seq);

            cur.ptr += chunk;
            cur.remaining -= chunk;
            if (cur.remaining == 0) {
                q.pop_front();
            }
        }
    }
}

void PPComm::enqueue_intra_recvs(const std::vector<P2POpDesc>& recvs, cudaStream_t stream) {
    const int nvl = comm.topo.nvl_local_ranks;
    const int my_local = comm.topo.rank % nvl;
    std::vector<std::deque<PeerOpState>> queues(static_cast<size_t>(nvl));
    std::vector<int> active_peers;

    for (const auto& op : recvs) {
        if (op.nbytes == 0) continue;
        const int src_local = op.peer % nvl;
        if (queues[src_local].empty()) {
            active_peers.push_back(src_local);
        }
        queues[src_local].push_back({reinterpret_cast<uint8_t*>(op.ptr), op.nbytes});
    }
    std::sort(active_peers.begin(), active_peers.end());

    bool progress = true;
    while (progress) {
        progress = false;
        for (int src_local : active_peers) {
            auto& q = queues[src_local];
            if (q.empty()) continue;
            progress = true;
            auto& cur = q.front();
            const size_t chunk = std::min(cur.remaining, slot_bytes_);
            const uint64_t seq = ++recv_seq_[src_local];

            emit_wait_value_64(stream, data_ready_ptr(my_local, src_local), seq);
            void* src_slot = peer_recv_slot_ptr(my_local, src_local, seq);
            CUDACHECK(cudaMemcpyAsync(cur.ptr, src_slot, chunk, cudaMemcpyDeviceToDevice, stream));
            emit_write_value_64(stream, slot_ack_ptr(src_local, my_local), seq);

            cur.ptr += chunk;
            cur.remaining -= chunk;
            if (cur.remaining == 0) {
                q.pop_front();
            }
        }
    }
}

EventHandle PPComm::Send(const torch::Tensor& tensor,
                         int dst,
                         uint64_t stream_ptr,
                         bool async_op) {
    HOST_ASSERT(dst >= 0 && dst < comm.topo.num_ranks);
    HOST_ASSERT(dst != comm.topo.rank);
    return BatchIsendIrecv({tensor}, {dst}, {}, {}, stream_ptr, async_op);
}

EventHandle PPComm::Recv(torch::Tensor tensor,
                         int src,
                         uint64_t stream_ptr,
                         bool async_op) {
    HOST_ASSERT(src >= 0 && src < comm.topo.num_ranks);
    HOST_ASSERT(src != comm.topo.rank);
    return BatchIsendIrecv({}, {}, {std::move(tensor)}, {src}, stream_ptr, async_op);
}

EventHandle PPComm::BatchIsendIrecv(const std::vector<torch::Tensor>& send_tensors,
                                    const std::vector<int>& send_dsts,
                                    const std::vector<torch::Tensor>& recv_tensors,
                                    const std::vector<int>& recv_srcs,
                                    uint64_t stream_ptr,
                                    bool async_op) {
    std::lock_guard<std::mutex> guard(lock_);
    HOST_ASSERT(comm.transport.active);
    HOST_ASSERT(send_tensors.size() == send_dsts.size());
    HOST_ASSERT(recv_tensors.size() == recv_srcs.size());

    const int my_rank = comm.topo.rank;
    const int world_size = comm.topo.num_ranks;

    std::vector<P2POpDesc> intra_sends;
    std::vector<P2POpDesc> intra_recvs;
    std::vector<P2POpDesc> inter_ops;
    std::vector<P2POpDesc> self_sends;
    std::vector<P2POpDesc> self_recvs;

    for (size_t i = 0; i < send_tensors.size(); ++i) {
        const auto& t = send_tensors[i];
        const int dst = send_dsts[i];
        validate_p2p_tensor(t);
        HOST_ASSERT(dst >= 0 && dst < world_size);
        const size_t nbytes = static_cast<size_t>(t.numel()) * static_cast<size_t>(t.element_size());
        P2POpDesc desc{t.data_ptr(), nbytes, dst, true};
        if (dst == my_rank) {
            self_sends.push_back(desc);
        } else if (nbytes == 0) {
            continue;
        } else if (is_p2p_peer(dst)) {
            intra_sends.push_back(desc);
        } else {
            inter_ops.push_back(desc);
        }
    }

    for (size_t i = 0; i < recv_tensors.size(); ++i) {
        const auto& t = recv_tensors[i];
        const int src = recv_srcs[i];
        validate_p2p_tensor(t);
        HOST_ASSERT(src >= 0 && src < world_size);
        const size_t nbytes = static_cast<size_t>(t.numel()) * static_cast<size_t>(t.element_size());
        P2POpDesc desc{t.data_ptr(), nbytes, src, false};
        if (src == my_rank) {
            self_recvs.push_back(desc);
        } else if (nbytes == 0) {
            continue;
        } else if (is_p2p_peer(src)) {
            intra_recvs.push_back(desc);
        } else {
            inter_ops.push_back(desc);
        }
    }

    HOST_ASSERT(self_sends.size() == self_recvs.size());
    for (size_t i = 0; i < self_sends.size(); ++i) {
        HOST_ASSERT(self_sends[i].nbytes == self_recvs[i].nbytes);
    }

    auto user_stream = resolve_user_stream(stream_ptr);
    auto join_stream = comm.launch.kstream;
    auto send_stream = comm.launch.c1_stream;
    auto recv_stream = comm.launch.c2_stream;
    auto inter_stream = comm.launch.c3_stream;

    EventHandle entry_evt(user_stream);
    const bool has_intra_sends = !intra_sends.empty();
    const bool has_intra_recvs = !intra_recvs.empty();
    const bool has_inter = !inter_ops.empty();
    const bool has_self = !self_sends.empty();

    if (has_self) {
        stream_wait(join_stream, entry_evt);
        for (size_t i = 0; i < self_sends.size(); ++i) {
            if (self_sends[i].nbytes > 0 && self_sends[i].ptr != self_recvs[i].ptr) {
                CUDACHECK(cudaMemcpyAsync(
                    self_recvs[i].ptr,
                    self_sends[i].ptr,
                    self_sends[i].nbytes,
                    cudaMemcpyDeviceToDevice,
                    join_stream.stream()));
            }
        }
    }

    if (has_intra_sends) {
        stream_wait(send_stream, entry_evt);
        enqueue_intra_sends(intra_sends, send_stream.stream());
    }

    if (has_intra_recvs) {
        stream_wait(recv_stream, entry_evt);
        enqueue_intra_recvs(intra_recvs, recv_stream.stream());
    }

    if (has_inter) {
        HOST_ASSERT(inter_backend_ && inter_backend_->available());
        stream_wait(inter_stream, entry_evt);
        inter_backend_->execute_batch(inter_ops, inter_stream.stream());
    }

    if (!has_self && !has_intra_sends && !has_intra_recvs && !has_inter) {
        return entry_evt;
    }

    if (has_intra_sends) {
        safe_stream_wait(join_stream, send_stream);
    }
    if (has_intra_recvs) {
        safe_stream_wait(join_stream, recv_stream);
    }
    if (has_inter) {
        safe_stream_wait(join_stream, inter_stream);
    }

    EventHandle done_evt(join_stream);
    if (!async_op) {
        stream_wait(user_stream, done_evt);
    }
    return done_evt;
}

}  // namespace pace
