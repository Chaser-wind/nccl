#ifndef PACE_KERNELS_INCLUDE_SG_CUH
#define PACE_KERNELS_INCLUDE_SG_CUH

#include <cstddef>
#include <cstdint>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>

#include "device/common.cuh"
#include "collective/sg/tensor_layout.hpp"

namespace pace {

class ZeroSmHostCord;

enum class SgKernelMode : int {
    kNone = 0,
    kDirectThread = 1,
    kTma3d = 2,
    kTma1d = 3,
    kThreadP2p = 4,
    kThreadMultiNode = 5,
    kSimpleP2p = 6,
};

struct SgNoExitAckState {
    bool dirty = false;
    SgKernelMode last_mode = SgKernelMode::kNone;
    uint64_t last_layout_tag = 0;
};

struct SgTmapKey {
    uintptr_t ptr = 0;
    uint64_t D_u64 = 0;
    uint64_t H_full = 0;
    uint64_t S_full = 0;
    uint64_t stride_h = 0;
    uint64_t stride_s = 0;
    uint32_t box_H = 0;
    uint32_t box_S = 0;
    uint32_t l2_promo = 0;

    bool operator==(const SgTmapKey& o) const {
        return ptr == o.ptr && D_u64 == o.D_u64 && H_full == o.H_full &&
               S_full == o.S_full && stride_h == o.stride_h && stride_s == o.stride_s &&
               box_H == o.box_H && box_S == o.box_S && l2_promo == o.l2_promo;
    }
};

struct SgTmapLruCache {
    static constexpr int kCap = 16;
    struct Entry {
        bool valid = false;
        uint64_t stamp = 0;
        SgTmapKey key{};
        CUtensorMap tmap{};
    };
    Entry entries[kCap]{};
    uint64_t clock = 0;

    bool lookup(const SgTmapKey& key, CUtensorMap* out) {
        for (int i = 0; i < kCap; ++i) {
            if (entries[i].valid && entries[i].key == key) {
                entries[i].stamp = ++clock;
                *out = entries[i].tmap;
                return true;
            }
        }
        return false;
    }

    void insert(const SgTmapKey& key, const CUtensorMap& tmap) {
        int victim = 0;
        uint64_t min_stamp = UINT64_MAX;
        for (int i = 0; i < kCap; ++i) {
            if (!entries[i].valid) {
                victim = i;
                break;
            }
            if (entries[i].stamp < min_stamp) {
                min_stamp = entries[i].stamp;
                victim = i;
            }
        }
        entries[victim].valid = true;
        entries[victim].stamp = ++clock;
        entries[victim].key = key;
        entries[victim].tmap = tmap;
    }
};

struct SgEnvCache {
    bool initialized = false;
    int host_cache = 1;
    int tma_opt = 1;
    int rdma_peer_shard_req = 0;
    int thr_recv = 0;
    int rdma_thr_stage = 0;
    int sp2p_slice_kb = 256;
    int sp2p_out_mode = 0;
    int dt_threads_raw = 512;
    int dt_post_warp = 1;
    int dt_slot_kb = 0;
    int dt_ring_req = 0;
    int signal_batch_override = 0;
    int ooo_recv = 1;
    int gin_opt_raw = 2;
    int gin_split_ctx_env = 1;
    int gin_skip_credit_env = 1;
    int gin_queue_depth = 1024;
    int ack_coalesce_dt_raw = 2;
    int ack_coalesce_tma_raw = 2;
    int rdma_fast_flush = 1;
    int xor_order = 1;
    int interleave_peers_env = -1;
    int l2_req = -1;
    int rdma_put_kb = 0;
    bool has_rdma_subslot_kb = false;
    int rdma_subslot_kb_env = 0;
    bool has_rdma_lead_kb = false;
    int rdma_lead_kb_env = 0;
    bool has_no_exit_ack = false;
    int no_exit_ack_env = 1;
    bool has_mnnvl_unroll = false;
    int mnnvl_adaptive_unroll = 1;
    int mnnvl_work_unroll = 0;
    int chunk_kb_req = 16;
    int in_1d_env = -1;
    int send_chunk_kb_req = 0;
    int tma_2w_env = 0;
    bool has_gin_post_warp = false;
    int gin_post_warp_env = 1;
    bool has_v8_self = false;
    int v8_self_env = 0;
    bool has_v8_self_delay = false;
    int v8_self_delay_env = 0;
    bool has_ib_v8_self_delay = false;
    int ib_v8_self_delay_env = 0;
    bool has_ib_v8_local = false;
    int ib_v8_local_env = 0;
    int self_warp_env = 0;
    int stages_override = 0;
    bool has_pipe_sig = false;
    int pipe_sig_env = 1;
    bool has_defer_self = false;
    int defer_self_env = 0;
    int rdma_pipe_stage = 1;
    int rdma_shard_slot_kb_raw = 512;
    int rdma_unsplit = 0;
    bool has_ib_unroll = false;
    int ib_large_unroll = 8;
    bool has_rdma_unroll = false;
    int rdma_adaptive_unroll = 1;
    int rdma_large_unroll = 32;

    void reload();
};

struct SgHostCache {
    SgEnvCache env{};
    SgTmapLruCache tmap_cache{};
};

void clear_sg_zero_sm_graph_cache();

void scattergather_drain_ack_func(
    void* gin_buffer,
    void* signal_buffer,
    int rank,
    int num_local_ranks,
    int num_ranks,
    ncclDevComm dev_comm,
    int num_sms,
    cudaStream_t stream,
    int gin_split_ctx_override = -1,
    uint32_t gin_sig_base = 0);

void scattergatherfunc(
    std::vector<TensorLayout> layouts,
    std::vector<TensorLayout> rlayouts,
    ncclWindow_t gin_win,
    void* gin_buffer,
    void* signal_buffer,
    void** p2p_ptrs,
    int unroll,
    int nvl_ring,
    int rdma_ring,
    size_t& total_send_slots,
    int capture_round_n,
    int rank,
    int num_local_ranks,
    int num_ranks,
    CUstreamBatchMemOpParams* mparam,
    ncclDevComm dev_comm,
    int num_sms,
    cudaStream_t stream,
    cudaStream_t c1_stream,
    cudaStream_t c2_stream,
    const std::vector<uint64_t>& src_row_strides,
    bool use_graph = false,
    bool force_graph_capture = false,
    int min_graph_nodes = 32,
    void* peer_scratch = nullptr,
    ZeroSmHostCord* host_cord = nullptr,
    cudaStream_t host_sync_stream = nullptr,
    cudaStream_t c2_ack_relay_stream = nullptr,
    uint32_t gin_sig_base = 0);

void scattergather_kernel_func(
    uint64_t* args_host,
    uint64_t* args_dev,
    int num_tensors,
    ncclWindow_t gin_win,
    void* gin_buffer,
    void* signal_buffer,
    uint64_t* debug_buf,
    int unroll,
    int nvl_ring,
    int rdma_ring,
    int capture_round_n,
    int rank,
    int num_local_ranks,
    int num_ranks,
    ncclDevComm dev_comm,
    int num_sms,
    cudaStream_t stream,
    int scatter_dim,
    int kernel_backend = 0,
    uint64_t in_D_bytes = 0,
    int gin_split_ctx_override = -1,
    SgNoExitAckState* no_exit_ack_state = nullptr,
    SgHostCache* host_cache = nullptr,
    uint32_t gin_sig_base = 0);

}  // namespace pace

#endif
