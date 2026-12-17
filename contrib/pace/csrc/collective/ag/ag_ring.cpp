#include "collective/ag/ag_ring.cuh"
#include "jit/pace_jit.hpp"
#include "util/error.hpp"
#include "util/math.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <format>
#include <mutex>
#include <string>
#include <unordered_set>

namespace pace {

namespace {

constexpr int kRingMaxTensors = 256;
constexpr int kTmaChunkBytes = 16384;  // 16 KB TMA chunk (tuned plateau on Hopper/Blackwell)
constexpr size_t kAgSignalBufferBytes = 4ull * 1024ull * 1024ull;
constexpr size_t kAgRingGstartOffset = 1ull * 1024ull * 1024ull;
constexpr size_t kAgSimpleRingSigOffset = 1280ull * 1024ull;
constexpr size_t kAgSimpleRingSigPerSmBytes = 128ull;
constexpr size_t kAgSringDrainBarOffset = 1472ull * 1024ull;
constexpr size_t kAgDualRingSigOffset = 1536ull * 1024ull;
constexpr size_t kAgDualRingSigPerSmBytes = 64ull;
constexpr size_t kAgThrBidirSigOffset = 1664ull * 1024ull;
constexpr size_t kAgThrBidirSigPerSmBytes = 128ull;
constexpr size_t kAgThrDirectSigOffset = 1792ull * 1024ull;
constexpr size_t kAgMultimemSigOffset = 2ull * 1024ull * 1024ull;
constexpr size_t kAgMultimemNoBarSigOffset = 2560ull * 1024ull;
constexpr size_t kAgMmMinPollSigOffset = 2816ull * 1024ull;
constexpr size_t kAgMmMinPollSigPerSmBytes = 128ull;
constexpr size_t kAgDirectPeerSigOffset = 3ull * 1024ull * 1024ull;
constexpr size_t kAgRdmaDirectGstartOffset = 3584ull * 1024ull;
constexpr size_t kAgPeerPullSigOffset = 3840ull * 1024ull;
static_assert(kAgRingGstartOffset < kAgSimpleRingSigOffset
              && kAgSimpleRingSigOffset < kAgSringDrainBarOffset
              && kAgSringDrainBarOffset < kAgDualRingSigOffset
              && kAgDualRingSigOffset < kAgThrBidirSigOffset
              && kAgThrBidirSigOffset < kAgThrDirectSigOffset
              && kAgThrDirectSigOffset < kAgMultimemSigOffset,
              "Simple-Ring/Dual-Ring/ThrBidir/ThrDirect signal offsets must be strictly ordered in (1 MiB, 2 MiB)");

std::mutex g_ag_sring_dirty_mu;
std::unordered_set<void*> g_ag_sring_dirty;

void mark_ag_sring_dirty(void* signal_buffer) {
    if (signal_buffer == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_ag_sring_dirty_mu);
    g_ag_sring_dirty.insert(signal_buffer);
}

bool consume_ag_sring_dirty(void* signal_buffer) {
    if (signal_buffer == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_ag_sring_dirty_mu);
    return g_ag_sring_dirty.erase(signal_buffer) > 0;
}
static_assert(kAgMultimemSigOffset < kAgMultimemNoBarSigOffset
              && kAgMultimemNoBarSigOffset < kAgMmMinPollSigOffset
              && kAgMmMinPollSigOffset < kAgDirectPeerSigOffset,
              "Multimem/NoBar/MinPoll signal offsets must be strictly ordered in [2 MiB, 3 MiB)");
static_assert(kAgDirectPeerSigOffset < kAgRdmaDirectGstartOffset
              && kAgRdmaDirectGstartOffset < kAgPeerPullSigOffset
              && kAgPeerPullSigOffset < kAgSignalBufferBytes,
              "Direct/RDMA-Direct/Peer-Pull signal regions must be strictly ordered within [3 MiB, 4 MiB)");

bool ag_tma_direct_slot_fits(int num_local_ranks, int nvl_ring, size_t slot_bytes) {
    if (num_local_ranks < 2 || nvl_ring < 1) {
        return false;
    }
    const size_t nvl_recv_area = static_cast<size_t>(nvl_ring) * slot_bytes;
    const size_t sub1 = (nvl_recv_area / static_cast<size_t>(num_local_ranks)) & ~size_t(31);
    const size_t eff_sub = std::min<size_t>(sub1, slot_bytes);
    return eff_sub >= 16384ull;
}

bool ag_peer_pull_fits(int num_local_ranks, int nvl_ring, size_t slot_bytes, int num_blocks) {
    if (num_local_ranks < 2 || num_local_ranks > 8 || nvl_ring < 1 || num_blocks < 1) {
        return false;
    }
    const size_t nvl_recv_area = static_cast<size_t>(nvl_ring) * slot_bytes;
    if (nvl_recv_area < 65536ull) {
        return false;
    }
    const size_t peer_pull_per_sm = align_up<size_t>(
        (static_cast<size_t>(num_local_ranks) * 2ull + 1ull) * sizeof(uint64_t), 128ull);
    const size_t peer_pull_end =
        kAgPeerPullSigOffset + static_cast<size_t>(num_blocks) * peer_pull_per_sm;
    return peer_pull_end <= kAgSignalBufferBytes;
}

bool env_is_auto(const char* env) {
    return env == nullptr || env[0] == '\0'
        || std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0;
}

bool env_is_true(const char* env) {
    return env != nullptr && (std::strcmp(env, "1") == 0
        || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0
        || std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0);
}

bool env_is_false(const char* env) {
    return env != nullptr && (std::strcmp(env, "0") == 0
        || std::strcmp(env, "false") == 0 || std::strcmp(env, "FALSE") == 0
        || std::strcmp(env, "off") == 0 || std::strcmp(env, "OFF") == 0);
}

int parse_env_int(const char* env, int fallback) {
    if (env == nullptr || env[0] == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0') {
        return fallback;
    }
    return static_cast<int>(v);
}

size_t resolve_ag_ib_hybrid_bytes(bool single_node, int num_local_ranks, void* multimem_ptr) {
    if (single_node || num_local_ranks < 4 || multimem_ptr == nullptr) {
        return 0ull;
    }
    const char* env = std::getenv("PACE_AG_IB_HYBRID_MB");
    if (env_is_auto(env)) {
        return 128ull * 1024ull * 1024ull;
    }
    const int mb = parse_env_int(env, 0);
    if (mb <= 0) {
        return 0ull;
    }
    return static_cast<size_t>(mb) * 1024ull * 1024ull;
}

bool resolve_ag_multimem(
    void* multimem_ptr, bool single_node, int num_local_ranks,
    size_t slot_bytes, int nvl_ring, size_t total_gathered_bytes)
{
    if (multimem_ptr == nullptr || num_local_ranks < 2 || nvl_ring < 1) {
        return false;
    }
    const size_t sub_bytes = (slot_bytes / static_cast<size_t>(num_local_ranks)) & ~size_t(15);
    if (sub_bytes < 256ull) {
        return false;
    }
    const char* env = std::getenv("PACE_AG_MULTIMEM");
    if (env_is_auto(env)) {
        if (single_node) {
            if (num_local_ranks >= 8) {
                return true;
            }
            if (num_local_ranks == 4) {
                return env_is_true(std::getenv("PACE_AG_NLR4_MM_AUTO"));
            }
            return false;
        }
        const size_t ib_hybrid_bytes = resolve_ag_ib_hybrid_bytes(single_node, num_local_ranks, multimem_ptr);
        return (ib_hybrid_bytes > 0ull) && (total_gathered_bytes <= ib_hybrid_bytes);
    }
    return env_is_true(env);
}

int resolve_ag_tma_chunk_bytes(
    bool single_node, int num_local_ranks, bool use_hypernode_direct,
    bool use_peer_pull, int peer_pull_cwg)
{
    const char* env = std::getenv("PACE_AG_TMA_CHUNK_KB");
    if (env_is_auto(env)) {
        // Wave 2 proved 32 KiB TMA chunks boost 1x4 Direct-Push to 717.9 GB/s at 256M.
        // Peer-Pull with 1 Consumer WG (2 WGs total) likewise fits 3x32K=96K/WG (192 KiB SMEM);
        // 2 Consumer WGs (3 WGs total) uses 16 KiB to preserve 4 pipeline stages (192 KiB SMEM).
        if (single_node && use_hypernode_direct && num_local_ranks >= 2 && num_local_ranks <= 8) {
            return 32768;
        }
        if (use_peer_pull && peer_pull_cwg == 1) {
            return 32768;
        }
        return kTmaChunkBytes;
    }
    const int kb = parse_env_int(env, 16);
    if (kb == 32) {
        return 32768;
    }
    return 16384;
}

int resolve_ag_peer_pull_cwg() {
    const char* env = std::getenv("PACE_AG_PEER_PULL_CWG");
    if (env_is_auto(env)) {
        return 1;
    }
    return (parse_env_int(env, 1) == 2) ? 2 : 1;
}

uint64_t compute_ag_peer_pull_eff_slot_f4(
    int nvl_ring, size_t slot_bytes, size_t total_gathered_bytes)
{
    const size_t nvl_recv_area = static_cast<size_t>(nvl_ring) * slot_bytes;
    const size_t pull_slot_raw = (nvl_recv_area >= 524288ull)
        ? 262144ull
        : ((nvl_recv_area / 2ull) & ~size_t(31));
    const size_t pull_slot_bytes = std::min<size_t>(pull_slot_raw, slot_bytes);
    const uint64_t max_pull_f4 = static_cast<uint64_t>(pull_slot_bytes / sizeof(int4));

    const char* env = std::getenv("PACE_AG_PEER_PULL_SUB_KB");
    if (!env_is_auto(env)) {
        const int kb = parse_env_int(env, 0);
        if (kb > 0) {
            const size_t req_b = std::min<size_t>(
                static_cast<size_t>(kb) * size_t{1024}, pull_slot_bytes);
            return std::min<uint64_t>(
                max_pull_f4,
                std::max<uint64_t>(16ull, (req_b / sizeof(int4)) & ~uint64_t(1)));
        }
    }
    size_t auto_bytes = 131072ull;
    if (total_gathered_bytes <= (32ull * 1024ull * 1024ull)) {
        auto_bytes = 65536ull;
    } else if (total_gathered_bytes > (128ull * 1024ull * 1024ull)) {
        auto_bytes = 262144ull;
    }
    const size_t eff_b = std::min<size_t>(auto_bytes, pull_slot_bytes);
    return std::min<uint64_t>(
        max_pull_f4,
        std::max<uint64_t>(16ull, (eff_b / sizeof(int4)) & ~uint64_t(1)));
}

int resolve_ag_rdma_wg(bool single_node, int num_local_ranks, bool use_hypernode_direct) {
    if (single_node || num_local_ranks != 1 || use_hypernode_direct) {
        return 2;
    }
    const char* env = std::getenv("PACE_AG_RDMA_WG");
    if (env_is_auto(env)) {
        // Pure RDMA has 1 exclusive GIN QP per SM: kTmaWG=1 eliminates s_gin_lock
        // spinlock contention, doubles gin.put payload per slot, and halves WQE doorbells.
        return 1;
    }
    const int v = parse_env_int(env, 2);
    if (v == 1) {
        return 1;
    }
    return 2;  // 0 (baseline) or 2
}

size_t resolve_ag_direct_slot_cap(bool single_node, int num_local_ranks) {
    const char* env = std::getenv("PACE_AG_DIRECT_SLOT_KB");
    if (env_is_auto(env)) {
        // On small/medium single-node NVLink domains (e.g. 1x4), baseline 512 KiB
        // physical slots cause 1-slot serialization at 64 MiB and 25% tail bubble at
        // 256 MiB. Capping to 128 KiB grows kDirectRing from 2 -> 8 with zero extra RAM.
        return (single_node && num_local_ranks >= 2 && num_local_ranks <= 8) ? 131072ull : 0ull;
    }
    const int kb = parse_env_int(env, 0);
    if (kb <= 0) {
        return 0ull;
    }
    const size_t bytes = (static_cast<size_t>(kb) * 1024ull) & ~size_t(31);
    return (bytes >= 16384ull) ? bytes : 16384ull;
}

int resolve_ag_direct_opt() {
    const char* env = std::getenv("PACE_AG_DIRECT_OPT");
    if (env_is_auto(env)) {
        return 1;
    }
    return env_is_true(env) ? 1 : 0;
}

int resolve_ag_ring_l2_hot(bool single_node, bool use_hypernode_direct, size_t total_gathered_bytes) {
    const char* env = std::getenv("PACE_AG_RING_L2_HOT");
    if (env_is_auto(env)) {
        // Adaptive L2-hot gating for Ring / Dual-Ring: keep L2-hot for <= 128 MiB
        // (1x4 Dual-Ring hits 357.9 / 601.1 GB/s at 16M / 64M) and evict_first > 128 MiB
        // to avoid L2 thrashing at 256M (restores 718 GB/s on 1x4 Direct-Push 256M).
        // Multi-node IB Direct-Push stays L2-hot to lock in 2x4 IB wins.
        if ((single_node || !use_hypernode_direct) && total_gathered_bytes > (128ull * 1024ull * 1024ull)) {
            return 0;
        }
        return 1;
    }
    return env_is_true(env) ? 1 : 0;
}

int resolve_ag_ring_bidir_dual(
    bool single_node, int num_local_ranks, bool use_hypernode_direct, int tma_wg)
{
    if (!single_node || use_hypernode_direct || num_local_ranks < 3 || tma_wg != 2) {
        return 0;
    }
    const char* env = std::getenv("PACE_AG_RING_BIDIR");
    if (env_is_auto(env)) {
        return 1;
    }
    return env_is_true(env) ? 1 : 0;
}

int resolve_ag_direct_batch() {
    const char* env = std::getenv("PACE_AG_DIRECT_BATCH");
    if (env_is_auto(env)) {
        return 0;
    }
    const int v = parse_env_int(env, 0);
    return (v > 0) ? std::min(v, 15) : 0;
}

int resolve_ag_ring_win(bool single_node, int num_local_ranks, bool use_hypernode_direct) {
    if (!single_node || use_hypernode_direct || num_local_ranks < 2) {
        return 0;
    }
    const char* env = std::getenv("PACE_AG_RING_WIN");
    if (env_is_auto(env)) {
        return 0;
    }
    const int v = parse_env_int(env, 0);
    if (v < 2) {
        return 0;
    }
    return std::min(v, 8);
}

size_t resolve_ag_nvl16_ring_thresh_bytes(bool single_node, int num_local_ranks) {
    if (!single_node || num_local_ranks < 16) {
        return 0ull;
    }
    const char* env = std::getenv("PACE_AG_NVL16_RING_THRESH_MB");
    if (env_is_auto(env)) {
        // Wave 2 proved NVL16 Ring fallback severely regressed 256M (166.9 vs 613.1 GB/s).
        // Keep NVLS TMA-Multicast L2-hot for ALL sizes on NVL16 unless explicitly opted in.
        return 0ull;
    }
    const int mb = parse_env_int(env, 0);
    if (mb <= 0) {
        return 0ull;
    }
    return static_cast<size_t>(mb) * 1024ull * 1024ull;
}

size_t resolve_ag_nlr4_ring_thresh_bytes(bool single_node, int num_local_ranks) {
    if (!single_node || num_local_ranks < 2 || num_local_ranks > 8) {
        return 0ull;
    }
    const char* env = std::getenv("PACE_AG_NLR4_RING_THRESH_MB");
    if (env_is_auto(env)) {
        // Keep Direct-Push TMA on 1x4 across all sizes unless explicitly opted into Ring.
        return 0ull;
    }
    const int mb = parse_env_int(env, 0);
    if (mb <= 0) {
        return 0ull;
    }
    return static_cast<size_t>(mb) * 1024ull * 1024ull;
}

int resolve_ag_mm_active_sms(int num_blocks) {
    const char* env = std::getenv("PACE_AG_MM_SMS");
    if (env_is_auto(env)) {
        return num_blocks;
    }
    const int v = parse_env_int(env, 0);
    if (v > 0) {
        return std::max(1, std::min(num_blocks, v));
    }
    return num_blocks;
}

size_t resolve_ag_rdma_direct_max_bytes(bool single_node, int num_local_ranks, int num_nodes) {
    if (single_node || num_local_ranks != 1 || num_nodes < 2 || num_nodes > AG_RDMA_DIRECT_MAX_NODES) {
        return 0ull;
    }
    const char* env = std::getenv("PACE_AG_RDMA_DIRECT_MAX_MB");
    if (env_is_auto(env)) {
        return 32ull * 1024ull * 1024ull;
    }
    const int mb = parse_env_int(env, 0);
    if (mb <= 0) {
        return 0ull;
    }
    return static_cast<size_t>(mb) * 1024ull * 1024ull;
}

bool ag_rdma_direct_fits(
    int num_nodes, int rdma_ring, size_t slot_bytes, int num_blocks, int active_sms,
    int arrival_sig_base, int gin_signal_count, uint32_t gin_sig_base, size_t& out_slot_bytes)
{
    if (num_nodes < 2 || num_nodes > AG_RDMA_DIRECT_MAX_NODES || rdma_ring < 1 || active_sms < 1) {
        return false;
    }
    const size_t rdma_area = static_cast<size_t>(rdma_ring) * slot_bytes;
    const int rdma_direct_ring =
        ((rdma_area / (2ull * static_cast<size_t>(num_nodes))) >= 65536ull) ? 2 : 1;
    const size_t per_peer =
        (rdma_area / (static_cast<size_t>(rdma_direct_ring) * static_cast<size_t>(num_nodes))) & ~size_t(31);
    const size_t per_send =
        (rdma_area / static_cast<size_t>(rdma_direct_ring)) & ~size_t(31);
    out_slot_bytes = std::min<size_t>(per_peer, per_send);
    if (out_slot_bytes < 16384ull) {
        return false;
    }
    const size_t base_ring_sigs =
        static_cast<size_t>(num_blocks) * 2ull * static_cast<size_t>(AG_RING_MAX_WG);
    const size_t direct_sigs =
        static_cast<size_t>(active_sms) * static_cast<size_t>(2 * num_nodes);
    const size_t need_sigs = static_cast<size_t>(gin_sig_base) + base_ring_sigs + direct_sigs;
    if (arrival_sig_base > 0
        && static_cast<size_t>(arrival_sig_base) >= static_cast<size_t>(gin_sig_base)
        && static_cast<size_t>(arrival_sig_base) < need_sigs) {
        return false;
    }
    if (gin_signal_count < 0 || static_cast<size_t>(gin_signal_count) < need_sigs) {
        return false;
    }
    return (kAgRdmaDirectGstartOffset + static_cast<size_t>(active_sms) * sizeof(uint64_t))
        <= kAgSignalBufferBytes;
}

int resolve_ag_rdma_gin_opt(
    bool single_node, int active_sms, uint32_t gin_ctx_count,
    int tma_wg, bool use_hypernode_direct)
{
    if (single_node) {
        return 0;
    }
    const bool exclusive_ctx = (gin_ctx_count >= static_cast<uint32_t>(active_sms));
    const bool single_thread_qp = (tma_wg == 1) || use_hypernode_direct;
    const char* env = std::getenv("PACE_AG_RDMA_GIN_OPT");
    if (env_is_auto(env)) {
        if (!exclusive_ctx) {
            return 0;
        }
        return single_thread_qp ? 2 : 1;
    }
    const int v = parse_env_int(env, 0);
    if (v <= 0 || !exclusive_ctx) {
        return 0;
    }
    if (v >= 2 && single_thread_qp) {
        return 2;
    }
    return 1;
}

int resolve_ag_rdma_active_sms(
    bool single_node, int num_local_ranks, int num_blocks,
    size_t total_gathered_bytes, bool use_rdma_direct)
{
    if (single_node || num_local_ranks != 1) {
        return num_blocks;
    }
    if (use_rdma_direct) {
        const char* env = std::getenv("PACE_AG_RDMA_DIRECT_SMS");
        if (!env_is_auto(env)) {
            const int v = parse_env_int(env, 0);
            if (v > 0) {
                return std::max(1, std::min(num_blocks, v));
            }
        }
    }
    const char* env = std::getenv("PACE_AG_RDMA_16M_SMS");
    if (env_is_auto(env)) {
        return num_blocks;
    }
    const int v = parse_env_int(env, 0);
    if (v > 0 && total_gathered_bytes <= (16ull * 1024ull * 1024ull)) {
        return std::max(1, std::min(num_blocks, v));
    }
    return num_blocks;
}

uint64_t compute_ag_direct_eff_slot_f4(
    bool single_node, int num_local_ranks, int nvl_ring, size_t slot_bytes,
    size_t direct_slot_cap_bytes, size_t per_sm_f4_max, size_t total_gathered_bytes)
{
    const size_t nvl_recv_area = static_cast<size_t>(nvl_ring) * slot_bytes;
    const size_t sub2 = (nvl_recv_area / (2ull * static_cast<size_t>(num_local_ranks))) & ~size_t(31);
    const size_t sub1 = (nvl_recv_area / static_cast<size_t>(num_local_ranks)) & ~size_t(31);
    const size_t def_slot = std::min<size_t>((sub2 >= 16384ull) ? sub2 : sub1, slot_bytes);
    const bool apply_cap = (direct_slot_cap_bytes >= 16384ull) && (direct_slot_cap_bytes < def_slot);
    const size_t direct_slot_bytes = apply_cap ? (direct_slot_cap_bytes & ~size_t(31)) : def_slot;
    const int direct_ring = apply_cap
        ? static_cast<int>(nvl_recv_area / (static_cast<size_t>(num_local_ranks) * direct_slot_bytes))
        : ((sub2 >= 16384ull) ? 2 : 1);
    const uint64_t direct_slot_f4 = static_cast<uint64_t>(direct_slot_bytes / sizeof(int4));

    const char* env = std::getenv("PACE_AG_DIRECT_SUBSLOT");
    if (env != nullptr && env[0] != '\0' && std::strcmp(env, "0") == 0) {
        return direct_slot_f4;
    }
    if (!env_is_auto(env) && !env_is_true(env)) {
        const int kb = parse_env_int(env, 0);
        if (kb > 0) {
            const size_t req_bytes = std::min<size_t>(static_cast<size_t>(kb) * size_t{1024}, direct_slot_bytes);
            const uint64_t req_f4 = std::max<uint64_t>(16ull, (req_bytes / sizeof(int4)) & ~uint64_t(1));
            return std::min<uint64_t>(req_f4, direct_slot_f4);
        }
        return direct_slot_f4;
    }
    if (!single_node) {
        return direct_slot_f4;
    }
    const size_t per_sm_bytes = per_sm_f4_max * sizeof(int4);
    // Adaptive Direct-Push sub-slotting on 1x4..1x8:
    //   - <= 96 MiB (e.g. 64 MiB): 96 KiB (3x 32K TMA chunks) pipelines Send/Recv cleanly
    //     without the 4-wave 128K fill bubble (Wave 2: 541.8 vs 488.0 GB/s).
    //   - > 96 MiB (e.g. 256 MiB): full 128 KiB physical slot (Wave 2: 717.9 GB/s).
    if (total_gathered_bytes <= (96ull * 1024ull * 1024ull)
        && per_sm_bytes >= 262144ull && direct_ring >= 4) {
        const size_t target_sub_bytes = std::min<size_t>(98304ull, direct_slot_bytes);
        const uint64_t eff = static_cast<uint64_t>(target_sub_bytes / sizeof(int4));
        return std::min<uint64_t>(eff, direct_slot_f4);
    }
    return direct_slot_f4;
}

uint64_t compute_ag_ring_eff_slot_f4(
    bool single_node, int num_local_ranks, int num_nodes,
    int nvl_ring, int rdma_ring, int tma_wg, bool ring_bidir_dual,
    int ring_win, size_t slot_f4, size_t per_sm_f4_max)
{
    const size_t slot_bytes = slot_f4 * sizeof(int4);
    const size_t per_sm_bytes = per_sm_f4_max * sizeof(int4);
    if (!single_node && num_local_ranks == 1) {
        const char* env = std::getenv("PACE_AG_RDMA_MIN_SUB_KB");
        int min_sub_kb = 64;
        if (!env_is_auto(env)) {
            min_sub_kb = parse_env_int(env, 0);
        }
        if (min_sub_kb <= 0 || per_sm_bytes >= slot_bytes) {
            return static_cast<uint64_t>(slot_f4);
        }
        const size_t min_sub_bytes = static_cast<size_t>(min_sub_kb) * 1024ull * static_cast<size_t>(tma_wg);
        const size_t max_possible = per_sm_bytes / std::max<size_t>(1ull, min_sub_bytes);
        if (max_possible < 2ull) {
            return static_cast<uint64_t>(slot_f4);
        }
        const size_t win = static_cast<size_t>(std::max(1, rdma_ring - 1));
        size_t target_slots = 2ull;
        if (num_nodes >= 3) {
            // Match for_each_sn window kWin = rdma_ring - 1 to avoid a serialized w_len=1 tail window.
            target_slots = (max_possible >= win && win >= 2ull) ? win : 2ull;
        } else {
            target_slots = std::min<size_t>(max_possible, static_cast<size_t>(std::max(2, rdma_ring)));
        }
        const size_t align_f4 = static_cast<size_t>(16 * tma_wg);
        const size_t cand_f4 = align_up<size_t>(
            ceil_div<size_t>(per_sm_f4_max, target_slots), align_f4);
        return static_cast<uint64_t>(std::min<size_t>(slot_f4, std::max<size_t>(align_f4, cand_f4)));
    }

    const bool use_ring_win = single_node && (num_local_ranks >= 2) && (ring_win >= 2);
    size_t max_slot_bytes = slot_bytes;
    if (use_ring_win) {
        const int eff_win_ring = std::max(nvl_ring, 2 * ring_win);
        const size_t nvl_recv_area = static_cast<size_t>(nvl_ring) * slot_bytes;
        const size_t align_b = sizeof(int4) * static_cast<size_t>(tma_wg) * 2ull;
        max_slot_bytes = (nvl_recv_area / static_cast<size_t>(eff_win_ring)) & ~(align_b - 1ull);
    }
    const size_t max_slot_f4 = ring_bidir_dual
        ? ((max_slot_bytes / size_t{2}) / sizeof(int4))
        : (max_slot_bytes / sizeof(int4));

    const char* env = std::getenv("PACE_AG_RING_SUB_KB");
    if (env == nullptr || env[0] == '\0') {
        env = std::getenv("PACE_AG_RING_SUBSLOT");
    }
    if (env != nullptr && env[0] != '\0' && std::strcmp(env, "0") == 0) {
        return static_cast<uint64_t>(max_slot_f4);
    }
    if (env_is_auto(env) || env_is_true(env)) {
        // Wave 2 proved small Ring sub-slots collapse when k-outer windowing is off (W=1).
        // Revert to full physical slot when ring_win == 0; when ring_win >= 2, max_slot_f4
        // is already carved to kWinSlotBytes (e.g. 256K total / 128K per WG for W=4, ring=8).
        return static_cast<uint64_t>(max_slot_f4);
    }
    const int kb = parse_env_int(env, 0);
    if (kb > 0) {
        const size_t align_f4 = ring_bidir_dual
            ? size_t{2}
            : static_cast<size_t>(2 * tma_wg);
        const size_t req_f4 = align_up<size_t>(
            (static_cast<size_t>(kb) * size_t{1024}) / sizeof(int4), align_f4);
        return static_cast<uint64_t>(
            std::min<size_t>(max_slot_f4, std::max<size_t>(align_f4, req_f4)));
    }
    return static_cast<uint64_t>(max_slot_f4);
}

struct AgMmConfig {
    int mm_tma = 0;
    int cons_mode = 0;
    int tma_chunk = 16384;
    int prod_stages = 4;
    int cons_stages = 4;
    int mm_ring = 0;
    int gray = 0;
    int prod_out = 1;
    int l2_hot = 1;
    int gin_opt = 0;
    int no_barrier = 0;
    int min_poll = 0;
    unsigned int threads = 256;
    int smem_bytes = 0;
    uint64_t eff_sub_bytes = 0;
};

AgMmConfig resolve_ag_mm_config(
    int arch_major, bool single_node, bool single_tensor, int input_dtype_mapping,
    int num_local_ranks, int nvl_ring, size_t slot_bytes,
    int avail_smem, size_t total_f4, int num_blocks, uint32_t gin_ctx_count)
{
    AgMmConfig cfg{};
    cfg.gin_opt = resolve_ag_rdma_gin_opt(
        single_node, num_blocks, gin_ctx_count, /*tma_wg=*/2, /*use_hypernode_direct=*/true);
    const bool use_pc = single_node && (nvl_ring >= 2);
    if (!use_pc) {
        cfg.threads = 256u;
        return cfg;
    }

    // Ring count override (0 = baseline kNvlRing; 1..8 supported whenever physical sub-slot >= 256 B).
    const size_t nvl_recv_area = static_cast<size_t>(nvl_ring) * slot_bytes;
    const char* ring_env = std::getenv("PACE_AG_MM_RING");
    if (env_is_auto(ring_env)) {
        if (num_local_ranks == 4 && nvl_recv_area >= (8ull * 1024ull * 1024ull)) {
            cfg.mm_ring = 8;
        } else if (num_local_ranks >= 4 && nvl_recv_area >= (8ull * 1024ull * 1024ull)) {
            cfg.mm_ring = 4;
        } else if (num_local_ranks == 4 && nvl_recv_area >= (4ull * 1024ull * 1024ull)) {
            cfg.mm_ring = 4;
        } else if (nvl_ring >= 4 && (num_local_ranks >= 16 || num_local_ranks == 4)) {
            cfg.mm_ring = 2;
        } else {
            cfg.mm_ring = 0;
        }
    } else {
        const int rv = parse_env_int(ring_env, 0);
        if (rv >= 1 && rv <= 8) {
            const size_t test_slot = (nvl_recv_area / static_cast<size_t>(rv)) & ~size_t(255);
            const size_t test_sub = (test_slot / static_cast<size_t>(num_local_ranks)) & ~size_t(31);
            cfg.mm_ring = (test_sub >= 256ull) ? rv : 0;
        } else {
            cfg.mm_ring = 0;
        }
    }

    // Physical sub-slot size under eff_ring (needed to validate TMA chunk & sub-slot caps).
    const int eff_ring = (cfg.mm_ring >= 1 && cfg.mm_ring <= 8) ? cfg.mm_ring : nvl_ring;
    const size_t mm_slot_bytes = (nvl_recv_area / static_cast<size_t>(eff_ring)) & ~size_t(255);
    const size_t raw_sub = (mm_slot_bytes / static_cast<size_t>(num_local_ranks)) & ~size_t(31);
    const size_t sub_cap = (cfg.mm_ring > 0)
        ? raw_sub
        : ((num_local_ranks <= 4) ? 262144ull : ((num_local_ranks <= 8) ? 131072ull : 65536ull));
    const size_t ksub_bytes = (raw_sub > sub_cap) ? sub_cap : raw_sub;

    // Blackwell sm_100+ Hardware TMA Multicast (cp.async.bulk to multimem_ptr).
    const char* tma_env = std::getenv("PACE_AG_MM_TMA");
    if (input_dtype_mapping != AGCOMM_INPUT_DTYPE_MAPPING_NONE || arch_major < 10) {
        cfg.mm_tma = 0;
    } else if (env_is_auto(tma_env)) {
        cfg.mm_tma = 1;
    } else {
        cfg.mm_tma = env_is_true(tma_env) ? 1 : 0;
    }

    const char* gray_env = std::getenv("PACE_AG_MM_GRAY");
    if (env_is_auto(gray_env)) {
        cfg.gray = cfg.mm_tma ? 1 : 0;
    } else {
        cfg.gray = env_is_true(gray_env) ? 1 : 0;
    }

    const char* po_env = std::getenv("PACE_AG_MM_PROD_OUT");
    if (env_is_auto(po_env)) {
        cfg.prod_out = 1;
    } else {
        cfg.prod_out = env_is_true(po_env) ? 1 : 0;
    }

    const char* l2_env = std::getenv("PACE_AG_MM_L2_HOT");
    if (env_is_auto(l2_env)) {
        cfg.l2_hot = 1;
    } else {
        cfg.l2_hot = env_is_true(l2_env) ? 1 : 0;
    }

    // TMA chunk size: PACE_AG_MM_CHUNK_KB (fallback: legacy PACE_AG_MM_TMA_CHUNK).
    // Wave 3 proved 16 KiB gives 2x more TMA pipeline stages and beat 32 KiB at all sizes on NVL16.
    const char* ck_env = std::getenv("PACE_AG_MM_CHUNK_KB");
    if (ck_env == nullptr || ck_env[0] == '\0') {
        ck_env = std::getenv("PACE_AG_MM_TMA_CHUNK");
    }
    const int smem_cap = std::min<int>(avail_smem, 220 * 1024);
    if (env_is_auto(ck_env)) {
        cfg.tma_chunk = 16384;
    } else if (parse_env_int(ck_env, 16) == 32 && smem_cap >= 6 * 32768) {
        cfg.tma_chunk = 32768;
    } else {
        cfg.tma_chunk = 16384;
    }

    if (cfg.mm_tma) {
        const int total_slots = smem_cap / cfg.tma_chunk;
        const char* cw_env = std::getenv("PACE_AG_MM_CONS_WARPS");
        int req_cons_warps = 2;
        if (env_is_auto(cw_env)) {
            req_cons_warps = 2;
        } else {
            req_cons_warps = (parse_env_int(cw_env, 2) >= 4) ? 4 : 2;
        }
        const int default_tma_cons = (req_cons_warps == 4 && total_slots >= 10)
            ? 5
            : ((num_local_ranks >= 4 && total_slots >= 6) ? 2 : 1);

        const char* cm_env = std::getenv("PACE_AG_MM_CONS");
        if (env_is_auto(cm_env) || std::strcmp(cm_env, "1") == 0 || std::strcmp(cm_env, "tma") == 0) {
            cfg.cons_mode = default_tma_cons;
        } else if (std::strcmp(cm_env, "thread") == 0 || std::strcmp(cm_env, "0") == 0) {
            cfg.cons_mode = 0;
        } else if (std::strcmp(cm_env, "tma1") == 0) {
            cfg.cons_mode = 1;
        } else if (std::strcmp(cm_env, "tma2") == 0 || std::strcmp(cm_env, "2") == 0) {
            cfg.cons_mode = 2;
        } else if (std::strcmp(cm_env, "v8") == 0 || std::strcmp(cm_env, "v8_480") == 0
                   || std::strcmp(cm_env, "3") == 0) {
            cfg.cons_mode = 3;
        } else if (std::strcmp(cm_env, "v8_384") == 0 || std::strcmp(cm_env, "4") == 0) {
            cfg.cons_mode = 4;
        } else if (std::strcmp(cm_env, "tma4") == 0 || std::strcmp(cm_env, "5") == 0) {
            cfg.cons_mode = 5;
        } else {
            cfg.cons_mode = default_tma_cons;
        }

        if (cfg.cons_mode == 5 && total_slots < 10) {
            cfg.cons_mode = (total_slots >= 6) ? 2 : ((total_slots >= 4) ? 1 : 0);
        }
        if (cfg.cons_mode == 2 && total_slots < 6) {
            cfg.cons_mode = (total_slots >= 4) ? 1 : 0;
        }
        if (cfg.cons_mode == 1 && total_slots < 4) {
            cfg.cons_mode = 0;
        }
        if (total_slots < 2) {
            cfg.mm_tma = 0;
            cfg.cons_mode = 0;
        } else if (cfg.cons_mode == 5) {
            cfg.prod_stages = (total_slots >= 12) ? 4 : 2;
            cfg.cons_stages = 2;
            cfg.smem_bytes = (cfg.prod_stages + 4 * cfg.cons_stages) * cfg.tma_chunk;
            cfg.threads = 192u;
        } else if (cfg.cons_mode == 3 || cfg.cons_mode == 4) {
            cfg.prod_stages = std::clamp(total_slots, 2, 8);
            cfg.cons_stages = 2;
            cfg.smem_bytes = cfg.prod_stages * cfg.tma_chunk;
            cfg.threads = (cfg.cons_mode == 3) ? 512u : 416u;
        } else if (cfg.cons_mode == 0) {
            cfg.prod_stages = std::clamp(total_slots, 2, 4);
            cfg.cons_stages = 2;
            cfg.smem_bytes = cfg.prod_stages * cfg.tma_chunk;
            cfg.threads = 512u;
        } else if (cfg.cons_mode == 1) {
            if (cfg.tma_chunk == 16384 && total_slots >= 10) {
                cfg.prod_stages = 4;
                cfg.cons_stages = 6;
            } else if (total_slots >= 6) {
                cfg.prod_stages = 2;
                cfg.cons_stages = std::min(6, total_slots - 2);
            } else {
                cfg.prod_stages = 2;
                cfg.cons_stages = 2;
            }
            cfg.smem_bytes = (cfg.prod_stages + cfg.cons_stages) * cfg.tma_chunk;
            cfg.threads = 128u;
        } else {
            if (cfg.tma_chunk == 16384 && total_slots >= 12) {
                cfg.prod_stages = 4;
                cfg.cons_stages = 4;
            } else if (total_slots >= 6) {
                cfg.prod_stages = std::min(3, std::max(2, total_slots - 4));
                cfg.cons_stages = std::min(4, (total_slots - cfg.prod_stages) / 2);
            } else {
                cfg.prod_stages = 2;
                cfg.cons_stages = 2;
            }
            cfg.smem_bytes = (cfg.prod_stages + 2 * cfg.cons_stages) * cfg.tma_chunk;
            cfg.threads = 192u;
        }
    }
    if (!cfg.mm_tma) {
        cfg.cons_mode = 0;
        cfg.prod_stages = 4;
        cfg.cons_stages = 4;
        cfg.smem_bytes = 0;
        cfg.threads = 512u;
    }

    // Lockless per-peer NVLS multicast (PACE_AG_MM_NO_BARRIER=1, default 0 in Wave 6).
    const int mm_sig_slots = std::max<int>(nvl_ring, 8);
    const size_t nobar_sig_u32 =
        static_cast<size_t>(num_local_ranks) + static_cast<size_t>(mm_sig_slots);
    const size_t nobar_base_off = align_up<size_t>(nobar_sig_u32 * sizeof(uint32_t), 8ull);
    const size_t nobar_per_sm = align_up<size_t>(nobar_base_off + sizeof(uint64_t), 128ull);
    const bool nobar_sig_fits =
        (kAgMultimemNoBarSigOffset + static_cast<size_t>(num_blocks) * nobar_per_sm)
        <= kAgMmMinPollSigOffset;
    const char* nb_env = std::getenv("PACE_AG_MM_NO_BARRIER");
    if (!cfg.mm_tma || !nobar_sig_fits) {
        cfg.no_barrier = 0;
    } else if (env_is_auto(nb_env)) {
        cfg.no_barrier = 0;
    } else {
        cfg.no_barrier = env_is_true(nb_env) ? 1 : 0;
    }

    // Zero-atomic NVSwitch hardware multimem.ld_reduce.min.u64 credit sync (default 0; opt-in via PACE_AG_MM_MIN_POLL=1).
    const bool min_poll_sig_fits =
        (kAgMmMinPollSigOffset + static_cast<size_t>(num_blocks) * kAgMmMinPollSigPerSmBytes)
        <= kAgDirectPeerSigOffset;
    const char* mp_env = std::getenv("PACE_AG_MM_MIN_POLL");
    if (!single_node || arch_major < 9 || !min_poll_sig_fits || cfg.no_barrier != 0) {
        cfg.min_poll = 0;
    } else if (env_is_auto(mp_env)) {
        cfg.min_poll = 0;
    } else {
        cfg.min_poll = env_is_true(mp_env) ? 1 : 0;
    }

    // Dynamic runtime eff_sub_bytes <= kSubBytes (fixed physical slot stride).
    const size_t per_sm_bytes = ceil_div<size_t>(total_f4, static_cast<size_t>(num_blocks)) * sizeof(int4);
    const char* sub_env = std::getenv("PACE_AG_MM_SUB_KB");
    if (sub_env == nullptr || sub_env[0] == '\0') {
        sub_env = std::getenv("PACE_AG_MM_SUBSLOT");
    }
    if (env_is_auto(sub_env)) {
        if (cfg.mm_tma) {
            const size_t total_gathered_bytes =
                total_f4 * sizeof(int4) * static_cast<size_t>(num_local_ranks);
            if (num_local_ranks == 4) {
                size_t target = 65536ull;
                if (total_gathered_bytes > (96ull * 1024ull * 1024ull)) {
                    target = 262144ull;
                } else if (total_gathered_bytes > (32ull * 1024ull * 1024ull)) {
                    target = 131072ull;
                }
                cfg.eff_sub_bytes = static_cast<uint64_t>(std::min<size_t>(ksub_bytes, target));
            } else if (nvl_recv_area >= (8ull * 1024ull * 1024ull) && per_sm_bytes >= 131072ull) {
                const size_t target_waves = (per_sm_bytes >= 262144ull)
                    ? static_cast<size_t>(std::max<int>(4, eff_ring))
                    : size_t{2};
                const size_t cand = align_up<size_t>(
                    ceil_div<size_t>(per_sm_bytes, target_waves), size_t{256});
                const size_t clamped = std::min<size_t>(ksub_bytes, std::max<size_t>(65536ull, cand));
                cfg.eff_sub_bytes = static_cast<uint64_t>(clamped);
            } else if (per_sm_bytes >= 131072ull) {
                // GB300 has 126 MiB L2: 96 MiB working-set budget yields exact sweet spots
                // for legacy 4 MiB/SM buffers (e.g. NVL16 @ 32 SMs -> 96 KiB).
                const size_t l2_ws_budget = (arch_major >= 10)
                    ? (96ull * 1024ull * 1024ull)
                    : (48ull * 1024ull * 1024ull);
                const size_t total_live_slots =
                    static_cast<size_t>(num_blocks)
                    * static_cast<size_t>(num_local_ranks)
                    * static_cast<size_t>(std::min<int>(eff_ring, 2));
                const size_t l2_sub_cap = std::max<size_t>(
                    32768ull,
                    (l2_ws_budget / std::max<size_t>(size_t{1}, total_live_slots)) & ~size_t(255));
                const size_t auto_sub_cap = std::min<size_t>(ksub_bytes, l2_sub_cap);
                const size_t target_waves = (per_sm_bytes >= 262144ull) ? size_t{4} : size_t{2};
                const size_t cand = align_up<size_t>(
                    ceil_div<size_t>(per_sm_bytes, target_waves), size_t{256});
                const size_t clamped = std::min<size_t>(auto_sub_cap, std::max<size_t>(65536ull, cand));
                cfg.eff_sub_bytes = static_cast<uint64_t>(clamped);
            }
        }
    } else if (std::strcmp(sub_env, "0") != 0) {
        const int kb = parse_env_int(sub_env, 0);
        if (kb > 0) {
            const size_t req = std::min<size_t>(ksub_bytes, static_cast<size_t>(kb) * size_t{1024});
            if (req >= 256ull) {
                cfg.eff_sub_bytes = static_cast<uint64_t>(req & ~size_t(31));
            }
        }
    }
    (void)single_tensor;
    return cfg;
}

std::string build_multimem_source(
    int num_local_ranks, int num_ranks, int num_nodes, bool single_node,
    bool single_tensor, int imap, int nvl_ring, int rdma_ring, size_t slot_bytes,
    const AgMmConfig& mm_cfg, uint32_t gin_sig_base)
{
    std::string prefix;
    if (gin_sig_base > 0u) {
        prefix = std::format("#define PACE_AG_GIN_SIG_BASE {}u\n", gin_sig_base);
    }
    return prefix + std::format(
        "#include <cstddef>\n"
        "#define PACE_AG_MM_IMAP {}\n"
        "#define PACE_AG_MM_TMA {}\n"
        "#define PACE_AG_MM_CONS_MODE {}\n"
        "#define PACE_AG_MM_TMA_CHUNK {}\n"
        "#define PACE_AG_MM_PROD_STAGES {}\n"
        "#define PACE_AG_MM_CONS_STAGES {}\n"
        "#define PACE_AG_MM_RING {}\n"
        "#define PACE_AG_MM_GRAY {}\n"
        "#define PACE_AG_MM_PROD_OUT {}\n"
        "#define PACE_AG_MM_L2_HOT {}\n"
        "#define PACE_AG_MM_GIN_OPT {}\n"
        "#define PACE_AG_MM_NO_BARRIER {}\n"
        "#define PACE_AG_MM_MIN_POLL {}\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kNumRanks = {};\n"
        "constexpr int kNumNodes = {};\n"
        "constexpr bool kSingleNode = {};\n"
        "constexpr bool kSingleTensor = {};\n"
        "constexpr int kNvlRing = {};\n"
        "constexpr int kRdmaRing = {};\n"
        "constexpr size_t kSlotBytes = {}ull;\n"
        "#include <pace_jit/ag/ag_multimem_kernel.cuh>\n",
        imap,
        mm_cfg.mm_tma,
        mm_cfg.cons_mode,
        mm_cfg.tma_chunk,
        mm_cfg.prod_stages,
        mm_cfg.cons_stages,
        mm_cfg.mm_ring,
        mm_cfg.gray,
        mm_cfg.prod_out,
        mm_cfg.l2_hot,
        mm_cfg.gin_opt,
        mm_cfg.no_barrier,
        mm_cfg.min_poll,
        num_local_ranks,
        num_ranks,
        num_nodes,
        single_node ? "true" : "false",
        single_tensor ? "true" : "false",
        nvl_ring,
        rdma_ring,
        slot_bytes);
}

bool resolve_ag_hypernode_direct(int num_local_ranks, bool use_tma) {
    if (num_local_ranks < 2) {
        return false;
    }
    const char* env = std::getenv("PACE_AG_HYPERNODE_DIRECT");
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        // 1-hop per-peer Direct-Push TMA outperforms multi-hop Ring across all
        // NVLink domain sizes (Nlr >= 2, both single-node and multi-node NVL+IB)
        // whenever buffer slots fit; ThreadCopy stays on Ring unless explicitly opted in.
        return use_tma;
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0
        || std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0) {
        return true;
    }
    return false;
}

void select_tma_config(
    int device_smem_bytes, int num_ranks, int req_tma_wg, int chunk_bytes,
    int& out_tma_wg, int& out_stages)
{
    if (req_tma_wg == 3) {
        // Peer-Pull with 2 Consumer WGs (3 TMA WGs = 6 warps = 192 threads).
        // Keep out_tma_wg = 2 for kTmaWG invariants while sizing stages for 3 WGs.
        out_tma_wg = 2;
        const int max_s = std::max(2, device_smem_bytes / std::max(1, 3 * chunk_bytes));
        if (max_s >= 4) {
            out_stages = 4;  // 3 * 4 * 16 KB = 192 KB
        } else if (max_s >= 3) {
            out_stages = 3;  // 3 * 3 * 16 KB = 144 KB
        } else {
            out_stages = 2;  // 3 * 2 * 32 KB = 192 KB
        }
        return;
    }
    if (num_ranks == 1 || req_tma_wg == 1) {
        out_tma_wg = 1;
        const int max_s = std::max(2, device_smem_bytes / std::max(1, chunk_bytes));
        if (max_s >= 10) {
            out_stages = 10;
        } else if (max_s >= 8) {
            out_stages = 8;
        } else if (max_s >= 6) {
            out_stages = 6;
        } else if (max_s >= 4) {
            out_stages = 4;
        } else {
            out_stages = 2;
        }
        return;
    }
    // 2 independent TMA WGs per CTA (4 warps = 128 threads): hides wait_group 0 & peer wait latency.
    out_tma_wg = 2;
    const int max_s = std::max(2, device_smem_bytes / std::max(1, 2 * chunk_bytes));
    if (max_s >= 6) {
        out_stages = 6;   // 2 * 6 * 16 KB = 192 KB (fits 227 KB opt-in smem on H100/H200/B200/B300/GB300)
    } else if (max_s >= 4) {
        out_stages = 4;   // 2 * 4 * 16 KB = 128 KB
    } else if (max_s >= 3) {
        out_stages = 3;   // 2 * 3 * 32 KB = 192 KB
    } else {
        out_stages = 2;   // 2 * 2 * 16 KB = 64 KB
    }
}

std::string build_tma_source(
    int num_local_ranks, int num_ranks, int num_nodes, bool single_node,
    bool single_tensor, int nvl_ring, int rdma_ring, size_t slot_bytes,
    int chunk_bytes, int stages, int tma_wg, bool use_bidirectional,
    bool use_hypernode_direct, size_t direct_slot_cap_bytes, int direct_opt,
    int ring_l2_hot, int ring_bidir_dual, int rdma_gin_opt,
    int direct_batch, int ring_win, bool use_rdma_direct, int rdma_direct_sig_base,
    bool use_peer_pull, int peer_pull_cwg, uint32_t gin_sig_base)
{
    std::string prefix;
    if (gin_sig_base > 0u) {
        prefix = std::format("#define PACE_AG_GIN_SIG_BASE {}u\n", gin_sig_base);
    }
    return prefix + std::format(
        "#include <cstddef>\n"
        "#define PACE_AG_HAS_SINGLE_TENSOR 1\n"
        "#define PACE_AG_HAS_HYPERNODE_DIRECT 1\n"
        "#define PACE_AG_DIRECT_SLOT_CAP {}ull\n"
        "#define PACE_AG_DIRECT_OPT {}\n"
        "#define PACE_AG_RING_L2_HOT {}\n"
        "#define PACE_AG_RING_BIDIR_DUAL {}\n"
        "#define PACE_AG_RDMA_GIN_OPT {}\n"
        "#define PACE_AG_DIRECT_BATCH {}\n"
        "#define PACE_AG_RING_WIN {}\n"
        "#define PACE_AG_RDMA_DIRECT {}\n"
        "#define PACE_AG_RDMA_DIRECT_SIG_BASE {}\n"
        "#define PACE_AG_PEER_PULL {}\n"
        "#define PACE_AG_PEER_PULL_CWG {}\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kNumRanks = {};\n"
        "constexpr int kNumNodes = {};\n"
        "constexpr bool kSingleNode = {};\n"
        "constexpr bool kSingleTensor = {};\n"
        "constexpr int kNvlRing = {};\n"
        "constexpr int kRdmaRing = {};\n"
        "constexpr size_t kSlotBytes = {}ull;\n"
        "constexpr int kChunkBytes = {};\n"
        "constexpr int kStages = {};\n"
        "constexpr int kTmaWG = {};\n"
        "constexpr bool kUseBidirectional = {};\n"
        "constexpr bool kUseHypernodeDirect = {};\n"
        "#include <pace_jit/ag/ag_tma_ring_kernel.cuh>\n",
        direct_slot_cap_bytes,
        direct_opt,
        ring_l2_hot,
        ring_bidir_dual,
        rdma_gin_opt,
        direct_batch,
        ring_win,
        use_rdma_direct ? 1 : 0,
        rdma_direct_sig_base,
        use_peer_pull ? 1 : 0,
        peer_pull_cwg,
        num_local_ranks,
        num_ranks,
        num_nodes,
        single_node ? "true" : "false",
        single_tensor ? "true" : "false",
        nvl_ring,
        rdma_ring,
        slot_bytes,
        chunk_bytes,
        stages,
        tma_wg,
        use_bidirectional ? "true" : "false",
        use_hypernode_direct ? "true" : "false");
}

struct AgSimpleRingConfig {
    bool enabled = false;
    size_t slice_bytes = 65536ull;
    int slots = 8;
    int slices_per_chunk = 2;
    int bidir = 0;
    int threads = 512;
    int post_warp = 1;
    int imap = AGCOMM_INPUT_DTYPE_MAPPING_NONE;
    int out_store = 1;
    int unroll = 4;
    int no_exit_wait = 0;
    int defer_self = 1;
};

AgSimpleRingConfig resolve_ag_simple_ring_config(
    int arch_major, bool single_node, bool single_tensor, int input_dtype_mapping,
    int num_local_ranks, int nvl_ring, size_t slot_bytes, int num_blocks,
    uint64_t single_in_ptr, uint64_t single_out_ptr, uint64_t single_tensor_bytes,
    size_t total_gathered_bytes)
{
    AgSimpleRingConfig cfg{};
    if (!single_node || num_local_ranks < 2 || !single_tensor
        || (input_dtype_mapping != AGCOMM_INPUT_DTYPE_MAPPING_NONE
            && input_dtype_mapping != AGCOMM_INPUT_DTYPE_MAPPING_FP32_TO_BF16)
        || arch_major < 9 || single_tensor_bytes == 0ull) {
        return cfg;
    }
    if (((single_in_ptr & 0x1Fu) != 0u)
        || ((single_out_ptr & 0x1Fu) != 0u)
        || ((single_tensor_bytes & 0x1Fu) != 0u)) {
        return cfg;
    }
    const size_t nvl_recv_area = static_cast<size_t>(nvl_ring) * slot_bytes;
    if (nvl_recv_area < 4ull * 4096ull) {
        return cfg;
    }
    const size_t sig_end =
        kAgSimpleRingSigOffset + static_cast<size_t>(num_blocks) * kAgSimpleRingSigPerSmBytes;
    if (sig_end > kAgSringDrainBarOffset) {
        return cfg;
    }

    const char* env = std::getenv("PACE_AG_SIMPLE_RING");
    if (env_is_false(env)) {
        return cfg;
    }
    if (env_is_auto(env)) {
        const char* mm_env = std::getenv("PACE_AG_MULTIMEM");
        const char* rt_env = std::getenv("PACE_AG_RING_THREAD");
        if ((!env_is_auto(mm_env) && env_is_true(mm_env))
            || (!env_is_auto(rt_env) && !env_is_false(rt_env))
            || env_is_true(std::getenv("PACE_AG_PEER_PULL"))) {
            return cfg;
        }
        if (num_local_ranks == 4) {
            if (env_is_true(std::getenv("PACE_AG_NLR4_MM_AUTO"))
                || !env_is_auto(std::getenv("PACE_AG_HYPERNODE_DIRECT"))
                || !env_is_auto(std::getenv("PACE_AG_NLR4_MODE"))) {
                return cfg;
            }
            if (total_gathered_bytes <= (32ull * 1024ull * 1024ull)) {
                return cfg;
            }
        } else if (num_local_ranks >= 8) {
            if (total_gathered_bytes <= (128ull * 1024ull * 1024ull)) {
                return cfg;
            }
        } else {
            return cfg;
        }
    } else if (!env_is_true(env)) {
        return cfg;
    }

    cfg.enabled = true;
    cfg.imap = input_dtype_mapping;

    const char* pw_env = std::getenv("PACE_AG_SIMPLE_RING_POST_WARP");
    cfg.post_warp = (!env_is_auto(pw_env) && env_is_false(pw_env)) ? 0 : 1;

    const size_t max_slice = (nvl_recv_area / 4ull) & ~size_t(31);
    size_t req_slice = 262144ull;
    if (num_local_ranks >= 8) {
        if (total_gathered_bytes <= (32ull * 1024ull * 1024ull)) {
            req_slice = 65536ull;
        } else if (total_gathered_bytes <= (128ull * 1024ull * 1024ull)) {
            req_slice = 131072ull;
        } else {
            req_slice = 262144ull;
        }
    } else {
        if (total_gathered_bytes <= (32ull * 1024ull * 1024ull)) {
            req_slice = 131072ull;
        } else {
            req_slice = 262144ull;
        }
    }
    const char* sl_env = std::getenv("PACE_AG_SIMPLE_RING_SLICE_KB");
    if (!env_is_auto(sl_env)) {
        const int kb = parse_env_int(sl_env, 0);
        if (kb > 0) {
            req_slice = static_cast<size_t>(kb) * 1024ull;
        }
    }
    cfg.slice_bytes = std::max<size_t>(
        4096ull,
        std::min<size_t>(max_slice, std::min<size_t>(524288ull, req_slice & ~size_t(31))));

    const int max_slots = static_cast<int>(
        std::min<size_t>(16ull, nvl_recv_area / cfg.slice_bytes));
    const int def_slots = (max_slots >= 8) ? 8 : 4;
    const char* sk_env = std::getenv("PACE_AG_SRING_SLOTS");
    if (sk_env == nullptr || sk_env[0] == '\0') {
        sk_env = std::getenv("PACE_AG_SIMPLE_RING_SLOTS");
    }
    if (env_is_auto(sk_env)) {
        cfg.slots = def_slots;
    } else {
        const int req_slots = parse_env_int(sk_env, def_slots);
        if (req_slots >= 16 && max_slots >= 16) {
            cfg.slots = 16;
        } else if (req_slots >= 12 && max_slots >= 12) {
            cfg.slots = 12;
        } else if (req_slots >= 8 && max_slots >= 8) {
            cfg.slots = 8;
        } else {
            cfg.slots = 4;
        }
    }

    const int max_spc = std::min(4, cfg.slots / 2);
    const char* spc_env = std::getenv("PACE_AG_SIMPLE_RING_SLICES_PER_CHUNK");
    if (env_is_auto(spc_env)) {
        cfg.slices_per_chunk = std::min(max_spc, cfg.post_warp ? 2 : 1);
    } else {
        const int spc = parse_env_int(spc_env, 2);
        cfg.slices_per_chunk = std::clamp(spc, 1, max_spc);
    }

    const char* bi_env = std::getenv("PACE_AG_SIMPLE_RING_BIDIR");
    cfg.bidir = (!env_is_auto(bi_env) && env_is_true(bi_env)) ? 1 : 0;

    const char* th_env = std::getenv("PACE_AG_SIMPLE_RING_THREADS");
    if (env_is_auto(th_env)) {
        cfg.threads = 512;
    } else {
        cfg.threads = (parse_env_int(th_env, 512) == 640) ? 640 : 512;
    }

    const char* os_env = std::getenv("PACE_AG_SRING_OUT_STORE");
    if (os_env == nullptr || os_env[0] == '\0') {
        os_env = std::getenv("PACE_AG_SIMPLE_RING_OUT_STORE");
    }
    if (env_is_auto(os_env)) {
        cfg.out_store = 1;
    } else if (env_is_false(os_env)) {
        cfg.out_store = 0;
    } else {
        const int osv = parse_env_int(os_env, 1);
        cfg.out_store = (osv == 2) ? 2 : ((osv == 0) ? 0 : 1);
    }

    const char* u_env = std::getenv("PACE_AG_SRING_UNROLL");
    if (u_env == nullptr || u_env[0] == '\0') {
        u_env = std::getenv("PACE_AG_SIMPLE_RING_UNROLL");
    }
    if (env_is_auto(u_env)) {
        cfg.unroll = 4;
    } else {
        const int uv = parse_env_int(u_env, 4);
        cfg.unroll = (uv == 8) ? 8 : ((uv == 2) ? 2 : 4);
    }
    if (cfg.threads > 512 && cfg.unroll > 4) {
        cfg.unroll = 4;
    }

    const char* nxw_env = std::getenv("PACE_AG_SRING_NO_EXIT_WAIT");
    if (nxw_env == nullptr || nxw_env[0] == '\0') {
        nxw_env = std::getenv("PACE_AG_SIMPLE_RING_NO_EXIT_WAIT");
    }
    if (env_is_auto(nxw_env)) {
        cfg.no_exit_wait = (num_local_ranks >= 8) ? 0 : 1;
    } else {
        cfg.no_exit_wait = env_is_true(nxw_env) ? 1 : 0;
    }

    const char* ds_env = std::getenv("PACE_AG_SRING_DEFER_SELF");
    if (ds_env == nullptr || ds_env[0] == '\0') {
        ds_env = std::getenv("PACE_AG_SIMPLE_RING_DEFER_SELF");
    }
    cfg.defer_self = (!env_is_auto(ds_env) && env_is_true(ds_env)) ? 1 : 0;

    return cfg;
}

std::string build_simple_ring_source(
    int num_local_ranks, int num_ranks, int nvl_ring, int rdma_ring,
    size_t slot_bytes, const AgSimpleRingConfig& cfg)
{
    return std::format(
        "#include <cstddef>\n"
        "#define PACE_AG_SRING_SLICE_BYTES {}ull\n"
        "#define PACE_AG_SRING_SLOTS {}\n"
        "#define PACE_AG_SRING_SPC {}\n"
        "#define PACE_AG_SRING_BIDIR {}\n"
        "#define PACE_AG_SRING_THREADS {}\n"
        "#define PACE_AG_SRING_POST_WARP {}\n"
        "#define PACE_AG_SRING_IMAP {}\n"
        "#define PACE_AG_SRING_OUT_STORE {}\n"
        "#define PACE_AG_SRING_UNROLL {}\n"
        "#define PACE_AG_SRING_NO_EXIT_WAIT {}\n"
        "#define PACE_AG_SRING_DEFER_SELF {}\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kNumRanks = {};\n"
        "constexpr int kNumNodes = 1;\n"
        "constexpr bool kSingleNode = true;\n"
        "constexpr int kNvlRing = {};\n"
        "constexpr int kRdmaRing = {};\n"
        "constexpr size_t kSlotBytes = {}ull;\n"
        "#include <pace_jit/ag/ag_simple_ring_kernel.cuh>\n",
        cfg.slice_bytes,
        cfg.slots,
        cfg.slices_per_chunk,
        cfg.bidir,
        cfg.threads,
        cfg.post_warp,
        cfg.imap,
        cfg.out_store,
        cfg.unroll,
        cfg.no_exit_wait,
        cfg.defer_self,
        num_local_ranks,
        num_ranks,
        nvl_ring,
        rdma_ring,
        slot_bytes);
}

std::string build_sring_drain_barrier_source(int num_local_ranks) {
    return std::format(
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#include <cstdio>\n"
        "#include <pace_jit/ag/ag_common.cuh>\n"
        "constexpr int kNumLocalRanks = {};\n"
        "extern \"C\" __global__ void pace_ag_sring_drain_barrier(\n"
        "    void* __restrict__ gin_buffer,\n"
        "    void* __restrict__ signal_buffer,\n"
        "    int rank,\n"
        "    int num_sms,\n"
        "    int cuda_device_id)\n"
        "{{\n"
        "    using namespace pace_jit::ag;\n"
        "    const int local_rank = rank % kNumLocalRanks;\n"
        "    for (int sm = static_cast<int>(threadIdx.x); sm < num_sms; sm += 32) {{\n"
        "        uint64_t* sm_sig = ag_simple_ring_sig_block_local(signal_buffer, static_cast<uint32_t>(sm));\n"
        "        const uint64_t* sm_tail = sm_sig + 8;\n"
        "        const uint64_t* sm_step = sm_sig + 15;\n"
        "        const uint64_t want = ld_acquire_sys_global(sm_step);\n"
        "        if (want > 0ull) {{\n"
        "            const uint64_t start = clock64();\n"
        "            while (ld_acquire_sys_global(sm_tail) < want) {{\n"
        "                if (static_cast<uint64_t>(clock64() - start) > NUM_TIMEOUT_CYCLES) {{\n"
        "                    printf(\"[rank %d dev %d sm %d] ag_sring_drain_barrier tail timeout want=%llu\\n\",\n"
        "                           rank, cuda_device_id, sm, static_cast<unsigned long long>(want));\n"
        "                    __trap();\n"
        "                }}\n"
        "            }}\n"
        "        }}\n"
        "    }}\n"
        "    __syncwarp();\n"
        "    uint8_t* local_gin = reinterpret_cast<uint8_t*>(gin_buffer);\n"
        "    uint8_t* local_bar = reinterpret_cast<uint8_t*>(signal_buffer) + kAgSringDrainBarOffset;\n"
        "    uint64_t* my_epoch_ptr = reinterpret_cast<uint64_t*>(local_bar);\n"
        "    uint64_t* my_arrived = reinterpret_cast<uint64_t*>(local_bar + 64u);\n"
        "    void* const* p2p_tbl = reinterpret_cast<void* const*>(signal_buffer);\n"
        "    const size_t arrived_off = static_cast<size_t>(\n"
        "        reinterpret_cast<uint8_t*>(my_arrived + static_cast<size_t>(local_rank) * 4u) - local_gin);\n"
        "    const uint64_t target = ld_acquire_sys_global(my_epoch_ptr) + 1ull;\n"
        "    __syncwarp();\n"
        "    for (int p = static_cast<int>(threadIdx.x); p < kNumLocalRanks; p += 32) {{\n"
        "        if (p != local_rank) {{\n"
        "            uint64_t* peer_slot = reinterpret_cast<uint64_t*>(\n"
        "                reinterpret_cast<uint8_t*>(p2p_tbl[p]) + arrived_off);\n"
        "            pace_jit::ag::st_release_sys_global(peer_slot, target);\n"
        "        }}\n"
        "    }}\n"
        "    for (int p = static_cast<int>(threadIdx.x); p < kNumLocalRanks; p += 32) {{\n"
        "        if (p != local_rank) {{\n"
        "            const uint64_t* slot = my_arrived + static_cast<size_t>(p) * 4u;\n"
        "            const uint64_t start = clock64();\n"
        "            while (ld_acquire_sys_global(slot) < target) {{\n"
        "                if (static_cast<uint64_t>(clock64() - start) > NUM_TIMEOUT_CYCLES) {{\n"
        "                    printf(\"[rank %d dev %d] ag_sring_drain_barrier timeout peer=%d want=%llu\\n\",\n"
        "                           rank, cuda_device_id, p, static_cast<unsigned long long>(target));\n"
        "                    __trap();\n"
        "                }}\n"
        "            }}\n"
        "        }}\n"
        "    }}\n"
        "    __syncwarp();\n"
        "    if (threadIdx.x == 0u) {{\n"
        "        st_na_global(my_epoch_ptr, target);\n"
        "    }}\n"
        "}}\n",
        num_local_ranks);
}

std::string build_thr_bidir_source(
    int num_local_ranks, int num_ranks, bool single_tensor,
    int nvl_ring, int rdma_ring, size_t slot_bytes,
    bool use_direct, int l2_hot, int ring_cap)
{
    return std::format(
        "#include <cstddef>\n"
        "#define PACE_AG_THR_DIRECT {}\n"
        "#define PACE_AG_THR_L2_HOT {}\n"
        "#define PACE_AG_THR_RING_CAP {}\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kNumRanks = {};\n"
        "constexpr int kNumNodes = 1;\n"
        "constexpr bool kSingleNode = true;\n"
        "constexpr bool kSingleTensor = {};\n"
        "constexpr int kNvlRing = {};\n"
        "constexpr int kRdmaRing = {};\n"
        "constexpr size_t kSlotBytes = {}ull;\n"
        "#include <pace_jit/ag/ag_thread_bidir_kernel.cuh>\n",
        use_direct ? 1 : 0,
        l2_hot,
        ring_cap,
        num_local_ranks,
        num_ranks,
        single_tensor ? "true" : "false",
        nvl_ring,
        rdma_ring,
        slot_bytes);
}

struct AgThrBidirConfig {
    int mode = 0;       // 0 = disabled, 1 = 512T pipelined dual-ring, 2 = 512T 1-hop direct-push
    int l2_hot = 1;
    int ring_cap = 8;
    uint64_t eff_sub_bytes = 65536ull;
};

AgThrBidirConfig resolve_ag_thr_bidir_config(
    int arch_major, bool single_node, bool eligible_base,
    int num_local_ranks, int nvl_ring, size_t slot_bytes,
    int num_blocks, size_t total_gathered_bytes,
    const char* pp_env, const char* hd_env, const char* nlr4_mode_env)
{
    AgThrBidirConfig cfg{};
    if (!eligible_base || !single_node || num_local_ranks < 2 || arch_major < 9) {
        return cfg;
    }

    const char* env = std::getenv("PACE_AG_RING_THREAD");
    (void)pp_env;
    (void)hd_env;
    (void)nlr4_mode_env;
    int req_mode = 0;
    if (env_is_auto(env) || env_is_false(env)) {
        req_mode = 0;
    } else if (std::strcmp(env, "2") == 0 || std::strcmp(env, "direct") == 0
               || std::strcmp(env, "push") == 0) {
        req_mode = 2;
    } else {
        req_mode = 1;
    }
    if (req_mode == 0) {
        return cfg;
    }

    const size_t nvl_recv_area = static_cast<size_t>(nvl_ring) * slot_bytes;
    if (req_mode == 2) {
        const size_t dir_per_sm = align_up<size_t>(
            (static_cast<size_t>(num_local_ranks) * 2ull + 2ull) * sizeof(uint64_t), 128ull);
        const size_t dir_end =
            kAgThrDirectSigOffset + static_cast<size_t>(num_blocks) * dir_per_sm;
        if (num_local_ranks > 16 || dir_end > kAgMultimemSigOffset
            || nvl_recv_area < static_cast<size_t>(num_local_ranks) * 256ull) {
            return cfg;
        }
    } else {
        const size_t bidir_end =
            kAgThrBidirSigOffset + static_cast<size_t>(num_blocks) * kAgThrBidirSigPerSmBytes;
        if (bidir_end > kAgThrDirectSigOffset || nvl_recv_area < 1024ull) {
            return cfg;
        }
    }

    cfg.mode = req_mode;

    const char* l2_env = std::getenv("PACE_AG_THR_L2_HOT");
    if (l2_env == nullptr || l2_env[0] == '\0') {
        l2_env = std::getenv("PACE_AG_RING_L2_HOT");
    }
    if (env_is_auto(l2_env)) {
        cfg.l2_hot = (total_gathered_bytes <= (128ull * 1024ull * 1024ull)) ? 1 : 0;
    } else {
        cfg.l2_hot = env_is_true(l2_env) ? 1 : 0;
    }

    const char* rc_env = std::getenv("PACE_AG_THR_RING");
    if (env_is_auto(rc_env)) {
        cfg.ring_cap = 8;
    } else {
        const int rv = parse_env_int(rc_env, 8);
        cfg.ring_cap = std::clamp(rv, (req_mode == 2) ? 1 : 2, 8);
    }

    const size_t max_sub = (req_mode == 2)
        ? ((nvl_recv_area / static_cast<size_t>(num_local_ranks)) & ~size_t(255))
        : (((nvl_recv_area / 2ull) & ~size_t(255)) / 2ull & ~size_t(255));
    const char* sub_env = std::getenv("PACE_AG_THR_SUB_KB");
    if (sub_env == nullptr || sub_env[0] == '\0') {
        sub_env = std::getenv("PACE_AG_RING_SUB_KB");
    }
    size_t req_sub = (total_gathered_bytes <= (96ull * 1024ull * 1024ull))
        ? 65536ull
        : 131072ull;
    if (!env_is_auto(sub_env) && std::strcmp(sub_env, "0") != 0) {
        const int kb = parse_env_int(sub_env, 0);
        if (kb > 0) {
            req_sub = static_cast<size_t>(kb) * size_t{1024};
        }
    }
    cfg.eff_sub_bytes = static_cast<uint64_t>(
        std::max<size_t>(size_t{256}, std::min<size_t>(req_sub & ~size_t(255), max_sub)));
    return cfg;
}

std::string build_thread_source(
    int num_local_ranks, int num_ranks, int num_nodes, bool single_node,
    bool single_tensor, int imap, int nvl_ring, int rdma_ring,
    size_t slot_bytes, bool aligned16, bool use_f8, bool use_bidirectional, int wg,
    bool use_hypernode_direct, uint32_t gin_sig_base)
{
    std::string prefix;
    if (gin_sig_base > 0u) {
        prefix = std::format("#define PACE_AG_GIN_SIG_BASE {}u\n", gin_sig_base);
    }
    return prefix + std::format(
        "#include <cstddef>\n"
        "#define PACE_AG_HAS_HYPERNODE_DIRECT 1\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kNumRanks = {};\n"
        "constexpr int kNumNodes = {};\n"
        "constexpr bool kSingleNode = {};\n"
        "constexpr bool kSingleTensor = {};\n"
        "constexpr int kImap = {};\n"
        "constexpr int kNvlRing = {};\n"
        "constexpr int kRdmaRing = {};\n"
        "constexpr size_t kSlotBytes = {}ull;\n"
        "constexpr bool kAligned16 = {};\n"
        "constexpr bool kUseF8 = {};\n"
        "constexpr bool kUseBidirectional = {};\n"
        "constexpr int kWG = {};\n"
        "constexpr bool kUseHypernodeDirect = {};\n"
        "#include <pace_jit/ag/ag_thread_ring_kernel.cuh>\n",
        num_local_ranks,
        num_ranks,
        num_nodes,
        single_node ? "true" : "false",
        single_tensor ? "true" : "false",
        imap,
        nvl_ring,
        rdma_ring,
        slot_bytes,
        aligned16 ? "true" : "false",
        use_f8 ? "true" : "false",
        use_bidirectional ? "true" : "false",
        wg,
        use_hypernode_direct ? "true" : "false");
}

}  // namespace

bool drain_ag_sring_if_dirty(
    void* gin_buffer,
    void* signal_buffer,
    int rank,
    int num_local_ranks,
    int num_sms,
    int cuda_device_id,
    cudaStream_t stream)
{
    if (!consume_ag_sring_dirty(signal_buffer)) {
        return false;
    }
    if (gin_buffer == nullptr || signal_buffer == nullptr || num_local_ranks < 2) {
        return false;
    }
    const int eff_sms = std::max(1, num_sms);
    HOST_ASSERT(kAgSringDrainBarOffset + 64ull + static_cast<size_t>(num_local_ranks) * 32ull
                <= kAgDualRingSigOffset);
    auto& rt = pace::jit::get_runtime();
    const std::string bar_tag = std::format("pace_ag_sring_drain_v2_nl{}", num_local_ranks);
    HOST_ASSERT(bar_tag.size() < 140);
    const std::string bar_src = build_sring_drain_barrier_source(num_local_ranks);
    const auto bar_kernel = rt.compile(bar_tag, bar_src);
    rt.launch(
        bar_kernel,
        deep_jit::cuda::LaunchOptions{
            .stream = static_cast<CUstream>(stream),
            .num_smem_bytes = 0,
            .grid_dim = dim3(1u, 1u, 1u),
            .block_dim = dim3(32u, 1u, 1u),
            .cooperative = false,
        },
        gin_buffer,
        signal_buffer,
        rank,
        eff_sms,
        cuda_device_id);
    return true;
}

void clear_ag_sring_dirty(void* signal_buffer) {
    if (signal_buffer == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_ag_sring_dirty_mu);
    g_ag_sring_dirty.erase(signal_buffer);
}

void allgather_ring_func(
    uint64_t* args_cpu, uint64_t* args_gpu, int num_tensors,
    ncclWindow_t gin_win, void* gin_buffer, void* signal_buffer,
    int unroll, int nvl_ring, int rdma_ring, size_t& total_send_slots,
    int capture_round_n, int input_dtype_mapping,
    int rank, int num_local_ranks, int num_ranks,
    ncclDevComm dev_comm,
    int num_sms, cudaStream_t stream,
    int arrival_sig_base, int cuda_device_id,
    int kernel_backend,
    void* multimem_ptr, size_t buffer_bytes,
    uint32_t gin_sig_base)
{
    HOST_ASSERT(num_local_ranks >= 1);
    HOST_ASSERT(num_ranks >= 1 && (num_ranks % num_local_ranks) == 0);
    const int num_nodes = num_ranks / num_local_ranks;
    HOST_ASSERT(num_nodes >= 1);
    HOST_ASSERT(nvl_ring >= 1);
    HOST_ASSERT(num_local_ranks <= 2 || nvl_ring >= 2);
    HOST_ASSERT(num_nodes == 1 || rdma_ring >= 1);
    HOST_ASSERT(num_nodes <= 2 || rdma_ring >= 2);
    HOST_ASSERT(unroll >= 1);
    HOST_ASSERT(num_tensors > 0 && num_tensors <= kRingMaxTensors);

    // Compute per-SM virtual int4 slice and slot count (matches device 32B pair partitioning).
    size_t total_aligned_bytes = 0;
    for (int i = 0; i < num_tensors; ++i) {
        total_aligned_bytes += align_up<size_t>(
            static_cast<size_t>(args_cpu[4 * i + 1]), sizeof(int4));
    }
    const size_t total_f4 = total_aligned_bytes / sizeof(int4);
    if (total_f4 == 0) {
        return;
    }

    const int num_blocks = std::max(1, num_sms);
    const size_t slot_f4 = static_cast<size_t>(GIN_CTA_THREADS) * static_cast<size_t>(unroll);
    const size_t slot_bytes = slot_f4 * sizeof(int4);

    const size_t total_pairs = ceil_div<size_t>(total_f4, 2ull);
    const size_t per_sm_f4_max = ceil_div<size_t>(total_pairs, static_cast<size_t>(num_blocks)) * 2ull;
    const size_t max_slots_per_sm = ceil_div<size_t>(per_sm_f4_max, slot_f4);
    const uint64_t base_slot = static_cast<uint64_t>(total_send_slots);

    const bool single_node = (num_nodes == 1);
    const bool single_tensor = (num_tensors == 1);

    const size_t ring_sig_end =
        align_up<size_t>(static_cast<size_t>(num_local_ranks) * sizeof(void*), 64ull)
        + static_cast<size_t>(num_blocks) * static_cast<size_t>(AG_RING_MAX_WG) * 2ull * sizeof(uint64_t);
    HOST_ASSERT(ring_sig_end <= kAgRingGstartOffset);
    const size_t ring_gstart_end =
        kAgRingGstartOffset + static_cast<size_t>(num_blocks) * sizeof(uint64_t);
    HOST_ASSERT(ring_gstart_end <= kAgSimpleRingSigOffset);
    const size_t simple_ring_sig_end =
        kAgSimpleRingSigOffset + static_cast<size_t>(num_blocks) * kAgSimpleRingSigPerSmBytes;
    HOST_ASSERT(simple_ring_sig_end <= kAgSringDrainBarOffset);
    const size_t dual_ring_sig_end =
        kAgDualRingSigOffset + static_cast<size_t>(num_blocks) * kAgDualRingSigPerSmBytes;
    HOST_ASSERT(dual_ring_sig_end <= kAgThrBidirSigOffset);
    const size_t rdma_direct_gstart_end =
        kAgRdmaDirectGstartOffset + static_cast<size_t>(num_blocks) * sizeof(uint64_t);
    HOST_ASSERT(rdma_direct_gstart_end <= kAgPeerPullSigOffset);

    const uint64_t single_in_ptr = single_tensor ? args_cpu[0] : 0ull;
    const uint64_t single_tensor_bytes = single_tensor ? args_cpu[1] : 0ull;
    const uint64_t single_out_ptr = single_tensor ? args_cpu[2] : 0ull;

    const bool aligned16 = single_tensor
        && ((single_in_ptr & 0xFu) == 0u)
        && ((single_out_ptr & 0xFu) == 0u)
        && ((single_tensor_bytes & 0xFu) == 0u);

    bool all_aligned16 = true;
    for (int i = 0; i < num_tensors; ++i) {
        const uint64_t in_p = args_cpu[4 * i + 0];
        const uint64_t t_bytes = args_cpu[4 * i + 1];
        const uint64_t out_p = args_cpu[4 * i + 2];
        if (((in_p & 0xFu) != 0u) || ((out_p & 0xFu) != 0u) || ((t_bytes & 0xFu) != 0u)) {
            all_aligned16 = false;
            break;
        }
    }

    auto& rt = pace::jit::get_runtime();
    const auto backend = pace::jit::resolve_kernel_backend(kernel_backend);
    const auto [arch_major, arch_minor] = pace::jit::get_device_arch();
    (void)arch_minor;

    const size_t total_gathered_bytes = total_aligned_bytes * static_cast<size_t>(num_ranks);

    const AgSimpleRingConfig sring_cfg = resolve_ag_simple_ring_config(
        arch_major, single_node, single_tensor, input_dtype_mapping,
        num_local_ranks, nvl_ring, slot_bytes, num_blocks,
        single_in_ptr, single_out_ptr, single_tensor_bytes,
        total_gathered_bytes);
    if (sring_cfg.enabled) {
        const std::string tag = std::format(
            "pace_ag_sring_v4_nl{}_nr{}_im{}_r{}_sb{}_sl{}_sk{}_spc{}_bi{}_th{}_pw{}_os{}_u{}_nxw{}_ds{}",
            num_local_ranks, num_ranks, sring_cfg.imap, nvl_ring, slot_bytes,
            sring_cfg.slice_bytes, sring_cfg.slots, sring_cfg.slices_per_chunk,
            sring_cfg.bidir, sring_cfg.threads, sring_cfg.post_warp,
            sring_cfg.out_store, sring_cfg.unroll, sring_cfg.no_exit_wait,
            sring_cfg.defer_self);
        HOST_ASSERT(tag.size() < 140);
        const std::string src = build_simple_ring_source(
            num_local_ranks, num_ranks, nvl_ring, rdma_ring, slot_bytes, sring_cfg);
        const auto kernel = rt.compile(tag, src);
        const unsigned int total_threads = static_cast<unsigned int>(
            sring_cfg.threads + (sring_cfg.post_warp ? 32 : 0));
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = 0,
                .grid_dim = dim3(static_cast<unsigned int>(num_blocks), 1, 1),
                .block_dim = dim3(total_threads, 1, 1),
                .cooperative = false,
            },
            single_in_ptr,
            single_out_ptr,
            single_tensor_bytes,
            gin_buffer,
            signal_buffer,
            rank,
            cuda_device_id);
        mark_ag_sring_dirty(signal_buffer);
        return;
    }

    if (single_node && num_local_ranks >= 2) {
        drain_ag_sring_if_dirty(
            gin_buffer, signal_buffer, rank, num_local_ranks, num_blocks, cuda_device_id, stream);
    }

    const bool use_tma = (backend == pace::jit::KernelBackend::TMA)
        && (arch_major >= 9)
        && (input_dtype_mapping == AGCOMM_INPUT_DTYPE_MAPPING_NONE)
        && all_aligned16
        && (total_aligned_bytes > 0);

    const char* mm_env = std::getenv("PACE_AG_MULTIMEM");
    const size_t nvl16_ring_thresh = resolve_ag_nvl16_ring_thresh_bytes(single_node, num_local_ranks);
    const bool nvl16_prefer_ring = use_tma
        && env_is_auto(mm_env)
        && (nvl16_ring_thresh > 0ull)
        && (total_gathered_bytes > nvl16_ring_thresh);

    const int mm_sig_slots = std::max<int>(nvl_ring, 8);
    const size_t mm_per_sm_sig_bytes = align_up<size_t>(
        align_up<size_t>(static_cast<size_t>(mm_sig_slots) * 2ull * sizeof(uint32_t), 8ull)
        + sizeof(uint64_t), 128ull);
    const bool mm_sig_fits =
        (kAgMultimemSigOffset + static_cast<size_t>(num_blocks) * mm_per_sm_sig_bytes)
        <= kAgMultimemNoBarSigOffset;

    const bool use_multimem =
        !nvl16_prefer_ring &&
        resolve_ag_multimem(
            multimem_ptr, single_node, num_local_ranks, slot_bytes, nvl_ring, total_gathered_bytes) &&
        mm_sig_fits &&
        (arch_major >= 9) &&
        (input_dtype_mapping == AGCOMM_INPUT_DTYPE_MAPPING_NONE ||
         input_dtype_mapping == AGCOMM_INPUT_DTYPE_MAPPING_FP32_TO_BF16) &&
        all_aligned16 &&
        (total_aligned_bytes > 0) &&
        (buffer_bytes > 0);

    if (use_multimem) {
        if (!single_tensor) {
            CUDACHECK(cudaMemcpyAsync(args_gpu, args_cpu,
                                      sizeof(uint64_t) * static_cast<size_t>(num_tensors) * 4,
                                      cudaMemcpyHostToDevice, stream));
        }
        const int mm_active_sms = resolve_ag_mm_active_sms(num_blocks);
        const int static_smem_reserve = single_tensor ? (4 * 1024) : (12 * 1024);
        const int avail_smem = std::max(0, pace::jit::get_device_smem_bytes() - static_smem_reserve);
        const AgMmConfig mm_cfg = resolve_ag_mm_config(
            arch_major, single_node, single_tensor, input_dtype_mapping,
            num_local_ranks, nvl_ring, slot_bytes, avail_smem, total_f4,
            mm_active_sms, dev_comm.ginContextCount);
        std::string tag = std::format(
            "pace_ag_multimem_v10_nl{}_nr{}_st{}_im{}_r{}_{}_sb{}_tma{}_cm{}_ck{}_ps{}_cs{}_mr{}_gr{}_po{}_l2{}_go{}_nb{}_mp{}",
            num_local_ranks, num_ranks, single_tensor ? 1 : 0, input_dtype_mapping,
            nvl_ring, rdma_ring, slot_bytes,
            mm_cfg.mm_tma, mm_cfg.cons_mode, mm_cfg.tma_chunk,
            mm_cfg.prod_stages, mm_cfg.cons_stages, mm_cfg.mm_ring,
            mm_cfg.gray, mm_cfg.prod_out, mm_cfg.l2_hot, mm_cfg.gin_opt,
            mm_cfg.no_barrier, mm_cfg.min_poll);
        if (gin_sig_base > 0u) {
            tag += std::format("_gb{}", gin_sig_base);
        }
        const std::string src = build_multimem_source(
            num_local_ranks, num_ranks, num_nodes, single_node, single_tensor,
            input_dtype_mapping, nvl_ring, rdma_ring, slot_bytes, mm_cfg, gin_sig_base);
        const auto kernel = rt.compile(tag, src);
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = mm_cfg.smem_bytes,
                .grid_dim = dim3(static_cast<unsigned int>(mm_active_sms), 1, 1),
                .block_dim = dim3(mm_cfg.threads, 1, 1),
                .cooperative = false,
            },
            single_in_ptr,
            single_out_ptr,
            single_tensor_bytes,
            args_gpu,
            num_tensors,
            gin_win,
            gin_buffer,
            signal_buffer,
            multimem_ptr,
            buffer_bytes,
            rank,
            dev_comm,
            arrival_sig_base,
            capture_round_n,
            cuda_device_id,
            mm_cfg.eff_sub_bytes);
        return;
    }

    const char* hd_env = std::getenv("PACE_AG_HYPERNODE_DIRECT");
    const char* pp_env = std::getenv("PACE_AG_PEER_PULL");
    const char* nlr4_mode_env = std::getenv("PACE_AG_NLR4_MODE");

    const AgThrBidirConfig thr_bidir_cfg = resolve_ag_thr_bidir_config(
        arch_major, single_node, use_tma,
        num_local_ranks, nvl_ring, slot_bytes,
        num_blocks, total_gathered_bytes,
        pp_env, hd_env, nlr4_mode_env);
    if (thr_bidir_cfg.mode > 0) {
        if (!single_tensor) {
            CUDACHECK(cudaMemcpyAsync(args_gpu, args_cpu,
                                      sizeof(uint64_t) * static_cast<size_t>(num_tensors) * 4,
                                      cudaMemcpyHostToDevice, stream));
        }
        const bool use_thr_direct = (thr_bidir_cfg.mode == 2);
        const std::string tag = std::format(
            "pace_ag_tma_ring_v7_thr_nl{}_nr{}_st{}_r{}_sb{}_dir{}_l2{}_rc{}",
            num_local_ranks, num_ranks, single_tensor ? 1 : 0, nvl_ring, slot_bytes,
            use_thr_direct ? 1 : 0, thr_bidir_cfg.l2_hot, thr_bidir_cfg.ring_cap);
        const std::string src = build_thr_bidir_source(
            num_local_ranks, num_ranks, single_tensor,
            nvl_ring, rdma_ring, slot_bytes,
            use_thr_direct, thr_bidir_cfg.l2_hot, thr_bidir_cfg.ring_cap);
        const auto kernel = rt.compile(tag, src);
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = 0,
                .grid_dim = dim3(static_cast<unsigned int>(num_blocks), 1, 1),
                .block_dim = dim3(512u, 1, 1),
                .cooperative = false,
            },
            single_in_ptr,
            single_out_ptr,
            single_tensor_bytes,
            args_gpu,
            num_tensors,
            gin_buffer,
            signal_buffer,
            thr_bidir_cfg.eff_sub_bytes,
            rank,
            cuda_device_id);
        return;
    }
    const size_t nlr4_ring_thresh = resolve_ag_nlr4_ring_thresh_bytes(single_node, num_local_ranks);
    const bool nlr4_prefer_ring = use_tma
        && env_is_auto(hd_env)
        && (nlr4_ring_thresh > 0ull)
        && (total_gathered_bytes > nlr4_ring_thresh);

    const bool peer_pull_cap_ok = use_tma && single_node
        && ag_peer_pull_fits(num_local_ranks, nvl_ring, slot_bytes, num_blocks);
    bool use_peer_pull = false;
    bool use_hypernode_direct = false;

    if (use_tma && single_node && num_local_ranks >= 2 && num_local_ranks <= 4) {
        if (!env_is_auto(pp_env) && env_is_true(pp_env) && peer_pull_cap_ok) {
            use_peer_pull = true;
            use_hypernode_direct = false;
        } else if (!env_is_auto(hd_env)) {
            use_peer_pull = false;
            use_hypernode_direct = env_is_true(hd_env);
        } else if (nlr4_prefer_ring) {
            use_peer_pull = false;
            use_hypernode_direct = false;
        } else if (!env_is_auto(nlr4_mode_env)) {
            if (std::strcmp(nlr4_mode_env, "direct") == 0) {
                use_peer_pull = false;
                use_hypernode_direct = true;
            } else if (std::strcmp(nlr4_mode_env, "bidir") == 0
                       || std::strcmp(nlr4_mode_env, "ring") == 0) {
                use_peer_pull = false;
                use_hypernode_direct = false;
            } else {
                use_peer_pull = peer_pull_cap_ok;
                use_hypernode_direct = false;
            }
        } else {
            // Auto dispatch on single-node 1x4 NVLink: Dual-Ring TMA <= 128 MiB (365.8 / 616.4 GB/s)
            // and 32K Direct-Push TMA > 128 MiB (680+ GB/s). Peer-Pull remains opt-in via env.
            use_peer_pull = false;
            use_hypernode_direct = (total_gathered_bytes > (128ull * 1024ull * 1024ull));
        }
    } else {
        if (peer_pull_cap_ok && !env_is_auto(pp_env) && env_is_true(pp_env)) {
            use_peer_pull = true;
            use_hypernode_direct = false;
        } else {
            use_hypernode_direct =
                ((nvl16_prefer_ring || nlr4_prefer_ring) && env_is_auto(hd_env))
                ? false
                : resolve_ag_hypernode_direct(num_local_ranks, use_tma);
        }
    }

    if (use_tma && use_hypernode_direct) {
        const size_t direct_peer_per_sm = align_up<size_t>(
            (static_cast<size_t>(num_local_ranks) * 2ull + 1ull) * sizeof(uint64_t), 128ull);
        const size_t direct_peer_end =
            kAgDirectPeerSigOffset + static_cast<size_t>(num_blocks) * direct_peer_per_sm;
        if (!ag_tma_direct_slot_fits(num_local_ranks, nvl_ring, slot_bytes)
            || direct_peer_end > kAgRdmaDirectGstartOffset) {
            use_hypernode_direct = false;
        } else {
            HOST_ASSERT(direct_peer_end <= kAgRdmaDirectGstartOffset);
        }
    } else if (!use_tma && use_hypernode_direct) {
        const size_t direct_sig_bytes =
            align_up<size_t>(static_cast<size_t>(num_local_ranks) * sizeof(void*), 128ull)
            + static_cast<size_t>(num_blocks) * static_cast<size_t>(nvl_ring) * 2ull * sizeof(uint64_t);
        HOST_ASSERT(direct_sig_bytes <= kAgRingGstartOffset);
    }

    const bool use_bidirectional =
        (!use_hypernode_direct) && (!use_peer_pull) && (num_blocks >= 2) && (num_local_ranks >= 2);
    const int rdma_wg = resolve_ag_rdma_wg(single_node, num_local_ranks, use_hypernode_direct);

    if (use_tma) {
        if (!single_tensor) {
            CUDACHECK(cudaMemcpyAsync(args_gpu, args_cpu,
                                      sizeof(uint64_t) * static_cast<size_t>(num_tensors) * 4,
                                      cudaMemcpyHostToDevice, stream));
        }
        const size_t rdma_direct_max_bytes =
            resolve_ag_rdma_direct_max_bytes(single_node, num_local_ranks, num_nodes);
        const bool want_rdma_direct = (!single_node) && (num_local_ranks == 1)
            && (rdma_direct_max_bytes > 0ull) && (total_gathered_bytes <= rdma_direct_max_bytes);
        const int active_sms = resolve_ag_rdma_active_sms(
            single_node, num_local_ranks, num_blocks, total_gathered_bytes, want_rdma_direct);
        size_t rdma_direct_slot_bytes = 0;
        const bool use_rdma_direct = want_rdma_direct
            && ag_rdma_direct_fits(
                num_nodes, rdma_ring, slot_bytes, num_blocks, active_sms,
                arrival_sig_base, dev_comm.ginSignalCount, gin_sig_base, rdma_direct_slot_bytes);
        const int rdma_direct_sig_base = use_rdma_direct
            ? (num_blocks * 2 * AG_RING_MAX_WG)
            : 0;

        const int peer_pull_cwg = use_peer_pull ? resolve_ag_peer_pull_cwg() : 1;
        int tma_wg = 2;
        int stages = 6;
        const int chunk_bytes = resolve_ag_tma_chunk_bytes(
            single_node, num_local_ranks, use_hypernode_direct, use_peer_pull, peer_pull_cwg);
        const int req_tma_wg = use_peer_pull
            ? (1 + peer_pull_cwg)
            : (use_rdma_direct ? 1 : (use_hypernode_direct ? 2 : rdma_wg));
        const int static_smem_reserve = single_tensor ? 0 : (12 * 1024);
        const int avail_smem = std::max(0, pace::jit::get_device_smem_bytes() - static_smem_reserve);
        select_tma_config(avail_smem, num_ranks, req_tma_wg, chunk_bytes, tma_wg, stages);
        const int tma_total_wgs = use_peer_pull ? (1 + peer_pull_cwg) : tma_wg;
        const int smem_bytes = tma_total_wgs * stages * chunk_bytes;

        const size_t direct_slot_cap_bytes = use_hypernode_direct
            ? resolve_ag_direct_slot_cap(single_node, num_local_ranks)
            : 0ull;
        const int direct_opt = use_hypernode_direct ? resolve_ag_direct_opt() : 1;
        const int direct_batch = use_hypernode_direct ? resolve_ag_direct_batch() : 0;
        const int ring_l2_hot = resolve_ag_ring_l2_hot(single_node, use_hypernode_direct, total_gathered_bytes);
        const int ring_bidir_dual = use_peer_pull
            ? 0
            : resolve_ag_ring_bidir_dual(single_node, num_local_ranks, use_hypernode_direct, tma_wg);
        const int ring_win = use_peer_pull
            ? 0
            : resolve_ag_ring_win(single_node, num_local_ranks, use_hypernode_direct);

        const int rdma_gin_opt = resolve_ag_rdma_gin_opt(
            single_node, active_sms, dev_comm.ginContextCount, tma_wg, use_hypernode_direct);
        const size_t active_per_sm_f4_max =
            ceil_div<size_t>(total_pairs, static_cast<size_t>(active_sms)) * size_t{2};

        uint64_t eff_slot_f4 = 0ull;
        if (use_peer_pull) {
            eff_slot_f4 = compute_ag_peer_pull_eff_slot_f4(
                nvl_ring, slot_bytes, total_gathered_bytes);
        } else if (use_rdma_direct) {
            const uint64_t max_rdma_direct_f4 = static_cast<uint64_t>(rdma_direct_slot_bytes / sizeof(int4));
            const char* rds_env = std::getenv("PACE_AG_RDMA_DIRECT_SUB_KB");
            if (!env_is_auto(rds_env)) {
                const int kb = parse_env_int(rds_env, 0);
                if (kb > 0) {
                    const size_t req_b = std::min<size_t>(
                        static_cast<size_t>(kb) * size_t{1024}, rdma_direct_slot_bytes);
                    eff_slot_f4 = std::min<uint64_t>(
                        max_rdma_direct_f4, std::max<uint64_t>(16ull, (req_b / sizeof(int4)) & ~uint64_t(1)));
                }
            }
        } else if (use_hypernode_direct) {
            eff_slot_f4 = compute_ag_direct_eff_slot_f4(
                single_node, num_local_ranks, nvl_ring, slot_bytes,
                direct_slot_cap_bytes, active_per_sm_f4_max, total_gathered_bytes);
        } else {
            eff_slot_f4 = compute_ag_ring_eff_slot_f4(
                single_node, num_local_ranks, num_nodes, nvl_ring, rdma_ring,
                tma_wg, ring_bidir_dual != 0, ring_win, slot_f4, active_per_sm_f4_max);
        }

        std::string tag = std::format(
            "pace_ag_tma_ring_v7_nl{}_nr{}_st{}_r{}_{}_sb{}_cb{}_stg{}_wg{}_bi{}_hd{}_dsc{}_do{}_db{}_l2{}_bd{}_rw{}_go{}_rd{}_rsb{}_pp{}_pcwg{}",
            num_local_ranks, num_ranks, single_tensor ? 1 : 0, nvl_ring, rdma_ring, slot_bytes,
            chunk_bytes, stages, tma_wg, use_bidirectional ? 1 : 0, use_hypernode_direct ? 1 : 0,
            direct_slot_cap_bytes, direct_opt, direct_batch, ring_l2_hot, ring_bidir_dual,
            ring_win, rdma_gin_opt, use_rdma_direct ? 1 : 0, rdma_direct_sig_base,
            use_peer_pull ? 1 : 0, peer_pull_cwg);
        if (gin_sig_base > 0u) {
            tag += std::format("_gb{}", gin_sig_base);
        }
        const std::string src = build_tma_source(
            num_local_ranks, num_ranks, num_nodes, single_node, single_tensor,
            nvl_ring, rdma_ring, slot_bytes, chunk_bytes, stages, tma_wg,
            use_bidirectional, use_hypernode_direct, direct_slot_cap_bytes, direct_opt,
            ring_l2_hot, ring_bidir_dual, rdma_gin_opt,
            direct_batch, ring_win, use_rdma_direct, rdma_direct_sig_base,
            use_peer_pull, peer_pull_cwg, gin_sig_base);
        const auto kernel = rt.compile(tag, src);
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = smem_bytes,
                .grid_dim = dim3(static_cast<unsigned int>(active_sms), 1, 1),
                .block_dim = dim3(static_cast<unsigned int>(tma_total_wgs * 64), 1, 1),
                .cooperative = false,
            },
            single_in_ptr,
            single_out_ptr,
            single_tensor_bytes,
            args_gpu,
            num_tensors,
            gin_win,
            gin_buffer,
            signal_buffer,
            eff_slot_f4,
            rank,
            dev_comm,
            arrival_sig_base,
            capture_round_n,
            cuda_device_id);
    } else {
        if (!single_tensor) {
            CUDACHECK(cudaMemcpyAsync(args_gpu, args_cpu,
                                      sizeof(uint64_t) * static_cast<size_t>(num_tensors) * 4,
                                      cudaMemcpyHostToDevice, stream));
        }
        const bool use_f8 = aligned16
            && (input_dtype_mapping == AGCOMM_INPUT_DTYPE_MAPPING_NONE)
            && (arch_major >= 10)
            && ((single_in_ptr & 0x1Fu) == 0u)
            && ((single_out_ptr & 0x1Fu) == 0u)
            && ((single_tensor_bytes & 0x1Fu) == 0u);
        // Hypernode Direct-Push: kWG=2 (Send WG=0 512T + Recv WG=1 512T concurrent full-duplex).
        // Single-node Ring: kWG=4 (256 threads/WG) hides NVLink latency across 4 pipelines/SM.
        // Multi-node Ring: match rdma_wg (1 on Pure RDMA, 2 on NVL+IB) so TMA and ThreadCopy
        // share identical GIN signal pairs across consecutive calls on the same AGComm.
        const int wg = (num_ranks == 1)
            ? 1
            : (use_hypernode_direct ? 2 : (single_node ? 4 : rdma_wg));

        std::string tag = std::format(
            "pace_ag_thread_ring_v2_nl{}_nr{}_st{}_im{}_r{}_{}_sb{}_a{}_f8{}_bi{}_wg{}_hd{}",
            num_local_ranks, num_ranks, single_tensor ? 1 : 0, input_dtype_mapping,
            nvl_ring, rdma_ring, slot_bytes,
            aligned16 ? 1 : 0, use_f8 ? 1 : 0, use_bidirectional ? 1 : 0, wg,
            use_hypernode_direct ? 1 : 0);
        if (gin_sig_base > 0u) {
            tag += std::format("_gb{}", gin_sig_base);
        }
        const std::string src = build_thread_source(
            num_local_ranks, num_ranks, num_nodes, single_node,
            single_tensor, input_dtype_mapping, nvl_ring, rdma_ring,
            slot_bytes, aligned16, use_f8, use_bidirectional, wg,
            use_hypernode_direct, gin_sig_base);
        const auto kernel = rt.compile(tag, src);
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = 0,
                .grid_dim = dim3(static_cast<unsigned int>(num_blocks), 1, 1),
                .block_dim = dim3(GIN_CTA_THREADS, 1, 1),
                .cooperative = false,
            },
            args_gpu,
            single_in_ptr,
            single_out_ptr,
            single_tensor_bytes,
            num_tensors,
            gin_win,
            gin_buffer,
            signal_buffer,
            base_slot,
            rank,
            dev_comm,
            arrival_sig_base,
            capture_round_n,
            cuda_device_id);
        if (use_hypernode_direct) {
            total_send_slots += max_slots_per_sm;
        }
    }
}

}  // namespace pace
