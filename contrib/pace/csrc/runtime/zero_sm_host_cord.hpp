#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace pace {

class RdmaTransportInterface;

enum class ZeroSmHostCordMode : int {
    None = 0,
    AG = 1,
    SG = 2,
};

// 32-bit IB immediate-data encoding shared by AG and SG host coordinators:
//   Bit  31     : is_ack (0 = data, 1 = ack)
//   Bits 30..20 : orig_node (11 bits -> up to 2048 nodes)
//   Bits 19..0  : slot_low20 (20 bits, reconstructed monotonically to 64-bit)
constexpr uint32_t kZeroSmImmAckBit = 1u << 31;
constexpr uint32_t kZeroSmImmNodeShift = 20;
constexpr uint32_t kZeroSmImmNodeMask = 0x7FFu;
constexpr uint32_t kZeroSmImmSlotMask = 0xFFFFFu;

inline uint32_t encode_zero_sm_imm(bool is_ack, int orig_node, uint64_t slot) {
    return (is_ack ? kZeroSmImmAckBit : 0u) |
           ((static_cast<uint32_t>(orig_node) & kZeroSmImmNodeMask) << kZeroSmImmNodeShift) |
           static_cast<uint32_t>(slot & kZeroSmImmSlotMask);
}

struct DecodedZeroSmImm {
    bool is_ack = false;
    int orig_node = 0;
    uint32_t slot_low20 = 0;
};

inline DecodedZeroSmImm decode_zero_sm_imm(uint32_t imm) {
    return DecodedZeroSmImm{
        (imm & kZeroSmImmAckBit) != 0,
        static_cast<int>((imm >> kZeroSmImmNodeShift) & kZeroSmImmNodeMask),
        imm & kZeroSmImmSlotMask,
    };
}

inline uint64_t reconstruct_slot_u64(uint32_t low20, uint64_t ref_slot) {
    constexpr uint64_t kMask = (1ULL << 20) - 1;
    constexpr int64_t kHalf = 1LL << 19;
    int64_t diff = static_cast<int64_t>(low20) - static_cast<int64_t>(ref_slot & kMask);
    if (diff < -kHalf) {
        diff += (1LL << 20);
    } else if (diff >= kHalf) {
        diff -= (1LL << 20);
    }
    return static_cast<uint64_t>(static_cast<int64_t>(ref_slot) + diff);
}

struct AgHostOp {
    uint64_t base_slot = 0;
    int send_times = 0;
    size_t slot_bytes = 0;
    bool use_ring = true;
};

struct SgHostOp {
    uint64_t base_slot = 0;
    int send_times = 0;
    size_t last_slot_bytes = 0;
};

struct ZeroSmHostCordConfig {
    ZeroSmHostCordMode mode = ZeroSmHostCordMode::None;
    int rank = 0;
    int num_local_ranks = 1;
    int num_ranks = 1;
    int ring = 1;
    size_t slot_bytes = 0;
    bool ag_use_ring = true;
};

// Dedicated low-latency host progress thread + pinned host-mapped flag memory
// for true 0SM multi-node AG and SG (zero coordinator CUDA kernels).
class ZeroSmHostCord {
public:
    ZeroSmHostCord(const ZeroSmHostCordConfig& cfg, std::shared_ptr<RdmaTransportInterface> transport);
    ~ZeroSmHostCord();

    ZeroSmHostCord(const ZeroSmHostCord&) = delete;
    ZeroSmHostCord& operator=(const ZeroSmHostCord&) = delete;

    // Allocate pinned host-mapped flags (cudaHostAllocMapped) and launch the
    // dedicated background progress thread.
    bool start();

    // Wait until all enqueued ops, sends, relays, and ACKs have completed.
    void drain();

    // Stop the background thread and release pinned host-mapped flags.
    void stop();

    // Lock-free SPSC enqueue called right before launching GPU stream/graph ops.
    void enqueue_ag_op(const AgHostOp& op);
    void enqueue_sg_op(const SgHostOp& op);

    bool has_error() const;
    std::string error_message() const;

    // Device-accessible addresses (for cuStreamWriteValue64 / cuStreamWaitValue64).
    // Returned as uint64_t (compatible with CUdeviceptr without pulling cuda.h here).
    uint64_t dev_ag_c1_done() const;
    uint64_t dev_ag_c2_all_done() const;
    uint64_t dev_ag_c3_all_done() const;
    uint64_t dev_ag_c1_ready() const;
    uint64_t dev_ag_c3_ready(int node) const;

    uint64_t dev_sg_c2_all_got(int node) const;
    uint64_t dev_sg_c3_ack(int node) const;
    uint64_t dev_sg_c2_ack(int node) const;
    uint64_t dev_sg_c3_signal(int node) const;

    // Host pointers to the pinned host-mapped flags (for host tests / diagnostics).
    uint64_t* host_ag_c1_done();
    uint64_t* host_ag_c2_all_done();
    uint64_t* host_ag_c3_all_done();
    uint64_t* host_ag_c1_ready();
    uint64_t* host_ag_c3_ready(int node);

    uint64_t* host_sg_c2_all_got(int node);
    uint64_t* host_sg_c3_ack(int node);
    uint64_t* host_sg_c2_ack(int node);
    uint64_t* host_sg_c3_signal(int node);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace pace
