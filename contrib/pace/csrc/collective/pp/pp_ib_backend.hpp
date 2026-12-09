// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifndef PACE_PP_IB_NO_CUDA
#include <cuda_runtime_api.h>
#include <nccl.h>
#endif

namespace pace {

class RdmaTransportInterface;
class IbVerbsTransport;
class Comm;

// Closed-form bijection mapping any inter-domain peer_rank (in a different P2P
// domain from target_rank) onto dense index [0, num_ranks - nvl).
inline int dense_inter_peer_idx(int peer_rank, int target_rank, int nvl) {
    const int target_dom = target_rank / nvl;
    const int peer_dom = peer_rank / nvl;
    return (peer_dom < target_dom) ? peer_rank : (peer_rank - nvl);
}

// Inverse of dense_inter_peer_idx: maps dense index [0, num_ranks - nvl) back
// to world rank for a given target_rank and P2P domain size nvl.
inline int inter_peer_world_rank(int dense_idx, int target_rank, int nvl) {
    const int target_dom_base = (target_rank / nvl) * nvl;
    return (dense_idx < target_dom_base) ? dense_idx : (dense_idx + nvl);
}

struct PPInterConfig {
    int my_rank = 0;
    int num_ranks = 1;
    int nvl_local_ranks = 1;
    int inter_ring = 4;
    int send_ring_depth = 16;
    size_t slot_bytes = 0;
    size_t inter_recv_base = 0;
    size_t inter_send_base = 0;
};

struct PPInterTxDesc {
    int dst_world_rank = -1;
    int dense_dst = -1;
    size_t remote_slot = 0;
    uint64_t send_seq = 0;
    size_t local_slot = 0;
    uint64_t stage_round = 0;
    size_t chunk_bytes = 0;
};

// One-sided IB Verbs inter-domain P2P engine (RDMA_WRITE + RDMA_ATOMIC_FETCH_ADD).
// Core state machine depends solely on RdmaTransportInterface so it is directly
// testable on CPU-only hosts without CUDA or libibverbs.
class PPInterDomainIbEngine {
public:
    PPInterDomainIbEngine(
        const PPInterConfig& cfg,
        std::shared_ptr<RdmaTransportInterface> transport);
    ~PPInterDomainIbEngine();

    PPInterDomainIbEngine(const PPInterDomainIbEngine&) = delete;
    PPInterDomainIbEngine& operator=(const PPInterDomainIbEngine&) = delete;

    // Allocate pinned host-mapped flags (cudaHostAllocMapped, or aligned heap
    // memory under PACE_PP_IB_NO_CUDA) and start background progress thread.
    bool start();

    // Wait until all enqueued TX descriptors and all GPU-acked RX ACKs have
    // posted and completed in send_cq.
    void drain();

    // Stop background progress thread and free pinned host-mapped flags.
    void stop();

    // Thread-safe non-blocking TX descriptor submission.
    void enqueue_tx(const PPInterTxDesc& desc);
    void enqueue_tx_batch(const std::vector<PPInterTxDesc>& descs);

    // Wake background progress thread (e.g., when GPU recv work is posted).
    void notify_work();

    bool has_error() const;
    std::string error_message() const;

    int num_inter_peers() const;
    int inter_ring() const;
    int send_ring_depth() const;
    size_t slot_bytes() const;
    size_t inter_recv_base() const;
    size_t inter_send_base() const;

    // Signal layout within IbVerbsTransport's symmetric signal array:
    //   data_sig(dense_src, slot) = dense_src * inter_ring + slot
    //   ack_sig(dense_dst, slot)  = num_inter_peers * inter_ring + dense_dst * inter_ring + slot
    size_t data_sig_idx(int dense_src, size_t slot) const;
    size_t ack_sig_idx(int dense_dst, size_t slot) const;
    size_t total_signal_count() const;

    // Device-accessible addresses (CUdeviceptr-compatible uint64_t) for
    // cuStreamBatchMemOp / cuStreamWaitValue64 / cuStreamWriteValue64.
    uint64_t dev_gpu_send_staged(size_t local_slot) const;
    uint64_t dev_host_send_freed(size_t local_slot) const;
    uint64_t dev_host_recv_ready(int dense_src) const;
    uint64_t dev_gpu_recv_acked(int dense_src) const;

    // Host pointers to pinned mapped flags (for host tests & diagnostics).
    uint64_t* host_gpu_send_staged(size_t local_slot);
    uint64_t* host_host_send_freed(size_t local_slot);
    uint64_t* host_host_recv_ready(int dense_src);
    uint64_t* host_gpu_recv_acked(int dense_src);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#ifndef PACE_PP_IB_NO_CUDA
struct PPIbSetupResult {
    std::shared_ptr<IbVerbsTransport> transport;
    std::unique_ptr<PPInterDomainIbEngine> engine;
    std::string hca_name;
    int port_num = 0;
    bool used_dmabuf = false;
    bool used_data_direct = false;
    bool gdr_flush_enabled = false;
};

// Initialize IbVerbsTransport across all inter-domain peers of `comm`, allocate
// one-sided signal slots, exchange QP/MR metadata via ncclAllGather over
// comm.transport.global_comm, and construct + start PPInterDomainIbEngine.
// Throws std::runtime_error on failure (no NCCL P2P fallback).
PPIbSetupResult create_pp_ib_engine(const Comm& comm, const PPInterConfig& cfg);
#endif

}  // namespace pace
