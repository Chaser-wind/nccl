#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifndef PACE_IB_NO_CUDA_NCCL
#include <cuda_runtime_api.h>
#include <nccl.h>
#endif

namespace pace {

struct IbRecvEvent {
    int peer_idx = -1;
    uint32_t imm_data = 0;
};

// Pure-C++ RDMA transport interface consumed by ZeroSmHostCord (also mockable
// in host-only unit tests without CUDA or libibverbs).
class RdmaTransportInterface {
public:
    virtual ~RdmaTransportInterface() = default;

    // Post an RDMA Write (without immediate data). Used e.g. for SG partial
    // last-slot sub-chunks preceding the final RDMA Write With Immediate.
    virtual bool post_rdma_write(
        int peer_idx,
        size_t local_off,
        size_t remote_off,
        size_t bytes,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) = 0;

    // Post an RDMA Write With Immediate.
    virtual bool post_rdma_write_imm(
        int peer_idx,
        size_t local_off,
        size_t remote_off,
        size_t bytes,
        uint32_t imm_data,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) = 0;

    // Post a 0-byte RDMA Write With Immediate (used for low-latency ACKs).
    virtual bool post_imm_only(
        int peer_idx,
        uint32_t imm_data,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) = 0;

    // Drain up to max_wc send completions, writing user wr_ids into out_wr_ids
    // (out_wr_ids may be nullptr). Returns number of completions polled, or -1 on error.
    virtual int poll_send_cq(uint64_t* out_wr_ids, int max_wc) = 0;

    // Drain up to max_wc recv completions, writing (peer_idx, imm_data) into
    // out_events and replenishing recv WRs automatically. Returns count, or -1 on error.
    virtual int poll_recv_cq(IbRecvEvent* out_events, int max_wc) = 0;

    // Optional GPUDirect RDMA PCIe posted-write flush so received data at
    // gpu_off is guaranteed visible in GPU HBM before waking GPU stream waits.
    virtual void flush_gpu_recv(size_t gpu_off) = 0;

    // Number of send WR slots currently available on (peer_idx, qp_hint).
    virtual int sq_available(int peer_idx, int qp_hint = 0) const = 0;

    virtual int num_qps_per_peer() const = 0;

    // Optional sysfs NUMA cpulist string for the selected NIC (for thread affinity).
    virtual std::string nic_local_cpulist() const { return ""; }
};

#ifndef PACE_IB_NO_CUDA_NCCL

// Dynamically-loaded libibverbs GPUDirect RDMA transport (zero -libverbs link
// dependency). Reusable across AG/SG rail peers and arbitrary P2P peer sets.
class IbVerbsTransport final : public RdmaTransportInterface {
public:
    IbVerbsTransport();
    ~IbVerbsTransport() override;

    IbVerbsTransport(const IbVerbsTransport&) = delete;
    IbVerbsTransport& operator=(const IbVerbsTransport&) = delete;

    // Returns true if libibverbs.so.1 can be dlopen'd and at least one IB/RoCE
    // device exists on this host.
    static bool is_available();

    // Select best HCA & active port for cuda_device_id (honoring PACE_IB_HCA /
    // NCCL_IB_HCA and PCIe sysfs distance), open context, and allocate PD.
    bool init_device(int cuda_device_id);

    // Register a GPU memory range for GPUDirect RDMA (DMA-BUF primary,
    // ibv_reg_mr / nvidia-peermem fallback).
    bool register_gpu_mr(void* ptr, size_t size);

    // Connect RC QPs to all rail peers (n * nvl_local_ranks + local_rank for
    // n = 0..num_nodes-1, n != node_id). Logical peer_idx == peer_node.
    // Performs collective consensus checks over nccl_comm so all ranks agree.
    bool connect_rail_peers(
        ncclComm_t nccl_comm,
        cudaStream_t stream,
        int my_rank,
        int num_ranks,
        int nvl_local_ranks);

    // Connect RC QPs to an arbitrary list of world ranks (entries == -1 are
    // skipped, preserving logical peer indexing). Exchanges QP/MR metadata via
    // ncclAllGather over nccl_comm (no external TCP sockets required).
    bool connect_peers(
        ncclComm_t nccl_comm,
        cudaStream_t stream,
        int my_rank,
        int num_ranks,
        const std::vector<int>& peer_world_ranks);

    void shutdown();

    bool post_rdma_write(
        int peer_idx,
        size_t local_off,
        size_t remote_off,
        size_t bytes,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) override;

    bool post_rdma_write_imm(
        int peer_idx,
        size_t local_off,
        size_t remote_off,
        size_t bytes,
        uint32_t imm_data,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) override;

    bool post_imm_only(
        int peer_idx,
        uint32_t imm_data,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) override;

    int poll_send_cq(uint64_t* out_wr_ids, int max_wc) override;
    int poll_recv_cq(IbRecvEvent* out_events, int max_wc) override;
    void flush_gpu_recv(size_t gpu_off) override;
    int sq_available(int peer_idx, int qp_hint = 0) const override;
    int num_qps_per_peer() const override;
    std::string nic_local_cpulist() const override;

    const std::string& last_error() const;
    const std::string& hca_name() const;
    int port_num() const;
    bool gdr_flush_enabled() const;
    bool used_dmabuf() const;
    bool used_data_direct() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // PACE_IB_NO_CUDA_NCCL

}  // namespace pace
