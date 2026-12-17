// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "collective/pp/pp_sm.hpp"
#include "collective/pp/ppcomm.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <format>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "jit/pace_jit.hpp"
#include "util/error.hpp"
#include "util/math.hpp"

namespace pace {

namespace {

constexpr int kDefaultTmaChunkBytes = 16384;  // 16 KiB minimum TMA chunk
constexpr int kStaticSmemMargin = 16384;      // 16 KiB margin for s_p2p / s_state / s_q / s_meta
constexpr int kThreadGroupSize = 256;
constexpr size_t kMinSubSlotBytes = 16384;    // 16 KiB minimum per-SM intra sub-slot
constexpr size_t kSigBlockBytes = 64;         // 8 * uint64_t (1 cache line per peer x SM)
constexpr size_t kDescAlignBytes = 64;
constexpr int kMaxPPGinSms = 32;
constexpr int kMaxPPGinSignals = 4096;

struct InterPeerOpState {
    uint8_t* ptr = nullptr;
    size_t remaining = 0;
};

std::pair<int, int> select_tma_chunk_and_stages(
    int device_smem_bytes, int num_dirs, int requested_chunk_kb)
{
    const int avail = std::max<int>(0, device_smem_bytes - kStaticSmemMargin);
    int chunk_bytes = kDefaultTmaChunkBytes;
    if (requested_chunk_kb >= 64) {
        chunk_bytes = 65536;
    } else if (requested_chunk_kb == 63) {
        chunk_bytes = 64512;
    } else if (requested_chunk_kb > 16) {
        chunk_bytes = (requested_chunk_kb * 1024) & ~15;
    }
    if (num_dirs * 2 * chunk_bytes > avail) {
        constexpr int kStepDownBytes[] = {65536, 64512, 49152, 32768, 16384};
        const int max_req_bytes = std::max<int>(kDefaultTmaChunkBytes, requested_chunk_kb * 1024);
        chunk_bytes = kDefaultTmaChunkBytes;
        for (int cand : kStepDownBytes) {
            if (cand <= max_req_bytes && num_dirs * 2 * cand <= avail) {
                chunk_bytes = cand;
                break;
            }
        }
    }
    const int max_stages =
        (num_dirs * chunk_bytes > 0) ? (avail / (num_dirs * chunk_bytes)) : 2;
    const int cap_stages = (num_dirs == 1) ? 10 : 6;
    const int stages = std::max<int>(2, std::min<int>(max_stages, cap_stages));
    return {chunk_bytes, stages};
}

std::string build_pp_tma_source(
    int num_local_ranks,
    int intra_ring,
    int chunk_bytes,
    int stages,
    bool has_send,
    bool has_recv,
    bool use_gin_inter,
    bool gin_split_ctx,
    int gin_sharing_mode,
    bool gin_async_flush,
    bool gin_peer_ring,
    bool gin_exit_flush,
    bool gin_lead_chunk,
    int gin_lead_kb,
    bool l2_hot_staging,
    bool tma_2w)
{
    const uint64_t lead_sub_bytes =
        (gin_lead_chunk && gin_lead_kb > 0) ? (static_cast<uint64_t>(gin_lead_kb) << 10) : 0ull;
    return std::format(
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kIntraRing = {};\n"
        "constexpr int kChunkBytes = {};\n"
        "constexpr int kStages = {};\n"
        "constexpr bool kHasSend = {};\n"
        "constexpr bool kHasRecv = {};\n"
        "constexpr bool kUseGinInter = {};\n"
        "constexpr bool kGinSplitCtx = {};\n"
        "constexpr int kGinSharingMode = {};\n"
        "constexpr bool kGinAsyncFlush = {};\n"
        "constexpr bool kGinPeerRing = {};\n"
        "constexpr bool kGinExitFlush = {};\n"
        "constexpr bool kGinLeadChunk = {};\n"
        "constexpr uint64_t kGinLeadSubBytes = {}ull;\n"
        "constexpr bool kL2HotStaging = {};\n"
        "constexpr bool kTma2W = {};\n"
        "#include <pace_jit/pp/pp_tma_kernel.cuh>\n",
        num_local_ranks,
        intra_ring,
        chunk_bytes,
        stages,
        has_send ? "true" : "false",
        has_recv ? "true" : "false",
        use_gin_inter ? "true" : "false",
        gin_split_ctx ? "true" : "false",
        gin_sharing_mode,
        gin_async_flush ? "true" : "false",
        gin_peer_ring ? "true" : "false",
        gin_exit_flush ? "true" : "false",
        gin_lead_chunk ? "true" : "false",
        lead_sub_bytes,
        l2_hot_staging ? "true" : "false",
        tma_2w ? "true" : "false");
}

std::string build_pp_thread_source(
    int num_local_ranks,
    int intra_ring,
    int thread_group_size,
    bool has_send,
    bool has_recv,
    bool aligned16,
    bool use_f8,
    bool use_gin_inter,
    bool gin_split_ctx,
    int gin_sharing_mode,
    bool gin_async_flush,
    bool gin_peer_ring,
    bool gin_exit_flush,
    bool gin_lead_chunk,
    int gin_lead_kb)
{
    const uint64_t lead_sub_bytes =
        (gin_lead_chunk && gin_lead_kb > 0) ? (static_cast<uint64_t>(gin_lead_kb) << 10) : 0ull;
    return std::format(
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kIntraRing = {};\n"
        "constexpr int kThreadGroupSize = {};\n"
        "constexpr bool kHasSend = {};\n"
        "constexpr bool kHasRecv = {};\n"
        "constexpr bool kAligned16 = {};\n"
        "constexpr bool kUseF8 = {};\n"
        "constexpr bool kUseGinInter = {};\n"
        "constexpr bool kGinSplitCtx = {};\n"
        "constexpr int kGinSharingMode = {};\n"
        "constexpr bool kGinAsyncFlush = {};\n"
        "constexpr bool kGinPeerRing = {};\n"
        "constexpr bool kGinExitFlush = {};\n"
        "constexpr bool kGinLeadChunk = {};\n"
        "constexpr uint64_t kGinLeadSubBytes = {}ull;\n"
        "#include <pace_jit/pp/pp_thread_kernel.cuh>\n",
        num_local_ranks,
        intra_ring,
        thread_group_size,
        has_send ? "true" : "false",
        has_recv ? "true" : "false",
        aligned16 ? "true" : "false",
        use_f8 ? "true" : "false",
        use_gin_inter ? "true" : "false",
        gin_split_ctx ? "true" : "false",
        gin_sharing_mode,
        gin_async_flush ? "true" : "false",
        gin_peer_ring ? "true" : "false",
        gin_exit_flush ? "true" : "false",
        gin_lead_chunk ? "true" : "false",
        lead_sub_bytes);
}

using PPKernelPtr = decltype(pace::jit::get_runtime().compile(std::string{}, std::string{}));

template <typename CompileFn>
PPKernelPtr lookup_or_compile_pp_kernel(
    bool use_cache,
    const PPKernelCacheKey& key,
    CompileFn&& compile_fn)
{
    if (!use_cache) {
        return compile_fn();
    }
    static std::mutex cache_mu;
    static std::vector<std::pair<PPKernelCacheKey, PPKernelPtr>> cache;
    {
        std::lock_guard<std::mutex> guard(cache_mu);
        for (const auto& entry : cache) {
            if (entry.first == key) {
                return entry.second;
            }
        }
    }
    PPKernelPtr compiled = compile_fn();
    if (compiled != nullptr) {
        std::lock_guard<std::mutex> guard(cache_mu);
        for (const auto& entry : cache) {
            if (entry.first == key) {
                return entry.second;
            }
        }
        cache.emplace_back(key, compiled);
    }
    return compiled;
}

void group_intra_ops(
    const std::vector<P2POpDesc>& ops,
    int nvl,
    std::vector<PPIntraPeerBucket>& out_buckets,
    std::vector<PPIntraOp>& out_ops)
{
    std::vector<std::vector<PPIntraOp>> by_peer(static_cast<size_t>(nvl));
    for (const auto& op : ops) {
        if (op.nbytes == 0) continue;
        const int peer_local = op.peer % nvl;
        by_peer[static_cast<size_t>(peer_local)].push_back(PPIntraOp{
            reinterpret_cast<uint64_t>(op.ptr),
            static_cast<uint64_t>(op.nbytes),
            static_cast<int32_t>(peer_local),
            0,
        });
    }
    for (int p = 0; p < nvl; ++p) {
        const auto& vec = by_peer[static_cast<size_t>(p)];
        if (vec.empty()) continue;
        out_buckets.push_back(PPIntraPeerBucket{
            static_cast<int32_t>(p),
            static_cast<int32_t>(out_ops.size()),
            static_cast<int32_t>(vec.size()),
            0,
        });
        out_ops.insert(out_ops.end(), vec.begin(), vec.end());
    }
}

void group_gin_ops(
    const std::vector<P2POpDesc>& ops,
    int my_rank,
    int nvl,
    int num_inter_peers,
    std::vector<PPGinPeerBucket>& out_buckets,
    std::vector<PPGinOp>& out_ops)
{
    std::vector<std::vector<PPGinOp>> by_peer(static_cast<size_t>(num_inter_peers));
    for (const auto& op : ops) {
        if (op.nbytes == 0) continue;
        const int dense_peer = dense_inter_peer_idx(op.peer, my_rank, nvl);
        by_peer[static_cast<size_t>(dense_peer)].push_back(PPGinOp{
            reinterpret_cast<uint64_t>(op.ptr),
            static_cast<uint64_t>(op.nbytes),
            static_cast<int32_t>(op.peer),
            static_cast<int32_t>(dense_peer),
        });
    }
    for (int dp = 0; dp < num_inter_peers; ++dp) {
        const auto& vec = by_peer[static_cast<size_t>(dp)];
        if (vec.empty()) continue;
        const int peer_world = vec[0].peer_world;
        const int my_dense_at_peer = dense_inter_peer_idx(my_rank, peer_world, nvl);
        out_buckets.push_back(PPGinPeerBucket{
            static_cast<int32_t>(peer_world),
            static_cast<int32_t>(dp),
            static_cast<int32_t>(my_dense_at_peer),
            static_cast<int32_t>(out_ops.size()),
            static_cast<int32_t>(vec.size()),
            0,
        });
        out_ops.insert(out_ops.end(), vec.begin(), vec.end());
    }
}

int try_fill_inline_gin_ops(
    const std::vector<P2POpDesc>& ops,
    int my_rank,
    int nvl,
    PPGinInlineOp out_inline[2])
{
    int count = 0;
    for (const auto& op : ops) {
        if (op.nbytes == 0) continue;
        if (count >= 2) return 0;
        const int dense_peer = dense_inter_peer_idx(op.peer, my_rank, nvl);
        if (count == 1 && out_inline[0].dense_peer == dense_peer) {
            return 0;
        }
        out_inline[count++] = PPGinInlineOp{
            reinterpret_cast<uint64_t>(op.ptr),
            static_cast<uint64_t>(op.nbytes),
            static_cast<int32_t>(op.peer),
            static_cast<int32_t>(dense_peer),
            static_cast<int32_t>(dense_inter_peer_idx(my_rank, op.peer, nvl)),
            0,
        };
    }
    if (count == 2 && out_inline[0].dense_peer > out_inline[1].dense_peer) {
        std::swap(out_inline[0], out_inline[1]);
    }
    return count;
}

void check_ops_alignment(
    const std::vector<P2POpDesc>& ops,
    bool& all_aligned16,
    bool& all_aligned32)
{
    for (const auto& op : ops) {
        if (op.nbytes == 0) continue;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(op.ptr);
        if (((addr & 0xFu) != 0u) || ((op.nbytes & 0xFu) != 0u)) {
            all_aligned16 = false;
            all_aligned32 = false;
        } else if (((addr & 0x1Fu) != 0u) || ((op.nbytes & 0x1Fu) != 0u)) {
            all_aligned32 = false;
        }
    }
}

}  // namespace

void compute_pp_sm_layout(
    int num_sms,
    int nvl_local_ranks,
    size_t slot_bytes,
    size_t sig_base_offset,
    size_t signal_bytes,
    int& out_intra_active_sms,
    size_t& out_sub_slot_bytes)
{
    HOST_ASSERT(num_sms > 0);
    HOST_ASSERT(nvl_local_ranks > 0);
    HOST_ASSERT(slot_bytes >= kMinSubSlotBytes);
    HOST_ASSERT(signal_bytes > sig_base_offset);

    const int max_sms_by_slot = std::max(1, static_cast<int>(slot_bytes / kMinSubSlotBytes));
    const size_t avail_sig_bytes = signal_bytes - sig_base_offset;
    const size_t per_sm_sig_bytes = static_cast<size_t>(nvl_local_ranks) * kSigBlockBytes;
    const int max_sms_by_sig = static_cast<int>(avail_sig_bytes / per_sm_sig_bytes);
    HOST_ASSERT(max_sms_by_sig >= 1);

    out_intra_active_sms = std::max(1, std::min(num_sms, std::min(max_sms_by_slot, max_sms_by_sig)));
    // Align down to 32 bytes so every SM sub-slot is 32B-aligned (float8 & TMA 16B).
    out_sub_slot_bytes = (slot_bytes / static_cast<size_t>(out_intra_active_sms)) & ~size_t(31);
    HOST_ASSERT(out_sub_slot_bytes >= kMinSubSlotBytes);
}

void compute_pp_gin_layout(
    int num_sms,
    int requested_gin_sms,
    int num_inter_peers,
    size_t slot_bytes,
    int& out_inter_gin_sms,
    size_t& out_inter_sub_slot_bytes,
    bool split_ctx)
{
    if (num_sms <= 0 || num_inter_peers <= 0 || slot_bytes < kMinSubSlotBytes) {
        out_inter_gin_sms = 0;
        out_inter_sub_slot_bytes = 0;
        return;
    }
    const int cap_sms = (requested_gin_sms > 0)
        ? std::min(requested_gin_sms, kMaxPPGinSms)
        : std::min(num_sms, kMaxPPGinSms);
    const int max_by_slot = std::max(1, static_cast<int>(slot_bytes / kMinSubSlotBytes));
    const int max_by_sig = split_ctx
        ? (kMaxPPGinSignals / num_inter_peers)
        : (kMaxPPGinSignals / (2 * num_inter_peers));
    if (max_by_sig <= 0) {
        out_inter_gin_sms = 0;
        out_inter_sub_slot_bytes = 0;
        return;
    }
    out_inter_gin_sms = std::max(1, std::min(cap_sms, std::min(max_by_slot, max_by_sig)));
    out_inter_sub_slot_bytes = (slot_bytes / static_cast<size_t>(out_inter_gin_sms)) & ~size_t(31);
    HOST_ASSERT(out_inter_sub_slot_bytes >= kMinSubSlotBytes);
}

PPSmExecutor::~PPSmExecutor() {
    destroy();
}

void PPSmExecutor::destroy() {
    for (auto& slot : desc_ring_) {
        if (slot.done_evt.has_value()) {
            slot.done_evt->host_wait();
            slot.done_evt.reset();
        }
        if (slot.host_buf != nullptr) {
            cudaFreeHost(slot.host_buf);
            slot.host_buf = nullptr;
        }
        if (slot.dev_buf != nullptr) {
            cudaFree(slot.dev_buf);
            slot.dev_buf = nullptr;
        }
        slot.cap_bytes = 0;
    }
    desc_cursor_ = 0;
    device_info_cached_ = false;
    cached_backend_req_ = -1;
    last_cache_key_ = PPKernelCacheKey{};
    last_kernel_owner_.reset();
    last_kernel_fn_ = nullptr;
    last_smem_configured_ = 0;
}

PPSmExecutor::DescSlot& PPSmExecutor::acquire_desc_slot(size_t needed_bytes) {
    DescSlot& slot = desc_ring_[desc_cursor_++ % kDescRingSize];
    if (slot.done_evt.has_value()) {
        slot.done_evt->host_wait();
        slot.done_evt.reset();
    }
    if (needed_bytes > slot.cap_bytes) {
        if (slot.host_buf != nullptr) {
            CUDACHECK(cudaFreeHost(slot.host_buf));
            slot.host_buf = nullptr;
        }
        if (slot.dev_buf != nullptr) {
            CUDACHECK(cudaFree(slot.dev_buf));
            slot.dev_buf = nullptr;
        }
        const size_t new_cap = std::max(std::max(slot.cap_bytes * 2, size_t(4096)),
                                        align_up<size_t>(needed_bytes, kDescAlignBytes));
        void* raw_host = nullptr;
        void* raw_dev = nullptr;
        CUDACHECK(cudaHostAlloc(&raw_host, new_cap, 0u));
        CUDACHECK(cudaMalloc(&raw_dev, new_cap));
        slot.host_buf = reinterpret_cast<uint8_t*>(raw_host);
        slot.dev_buf = reinterpret_cast<uint8_t*>(raw_dev);
        slot.cap_bytes = new_cap;
    }
    return slot;
}

void PPSmExecutor::launch_batch(const PPSmBatchInput& in, const at::cuda::CUDAStream& stream) {
    HOST_ASSERT(in.intra_sends != nullptr && in.intra_recvs != nullptr);
    HOST_ASSERT(in.inter_sends != nullptr && in.inter_recvs != nullptr);
    HOST_ASSERT(in.num_sms > 0);
    HOST_ASSERT(in.intra_active_sms >= 1);

    const bool has_intra_send = !in.intra_sends->empty();
    const bool has_intra_recv = !in.intra_recvs->empty();
    const bool has_inter_send = !in.inter_sends->empty();
    const bool has_inter_recv = !in.inter_recvs->empty();

    const bool has_send = has_intra_send || has_inter_send;
    const bool has_recv = has_intra_recv || has_inter_recv;
    if (!has_send && !has_recv) {
        return;
    }

    const bool use_gin_inter = in.use_gin_inter && (has_inter_send || has_inter_recv);

    if ((has_inter_send || has_inter_recv) && !use_gin_inter &&
        in.inter_ib_engine != nullptr && in.inter_ib_engine->has_error()) {
        throw std::runtime_error(
            "[PACE PPComm] Inter-domain IB engine error: " + in.inter_ib_engine->error_message());
    }

    const int nvl = in.nvl_local_ranks;
    int grid_sms = in.intra_active_sms;
    if (has_inter_send || has_inter_recv) {
        if (use_gin_inter) {
            HOST_ASSERT(in.inter_gin_sms >= 1);
            grid_sms = (has_intra_send || has_intra_recv)
                ? std::max(in.intra_active_sms, in.inter_gin_sms)
                : in.inter_gin_sms;
        } else {
            grid_sms = in.num_sms;
        }
    }

    bool all_aligned16 = true;
    bool all_aligned32 = true;
    check_ops_alignment(*in.intra_sends, all_aligned16, all_aligned32);
    check_ops_alignment(*in.intra_recvs, all_aligned16, all_aligned32);
    check_ops_alignment(*in.inter_sends, all_aligned16, all_aligned32);
    check_ops_alignment(*in.inter_recvs, all_aligned16, all_aligned32);

    auto& intra_send_buckets = scratch_intra_send_buckets_;
    auto& intra_send_ops = scratch_intra_send_ops_;
    auto& intra_recv_buckets = scratch_intra_recv_buckets_;
    auto& intra_recv_ops = scratch_intra_recv_ops_;
    if (!intra_send_buckets.empty()) intra_send_buckets.clear();
    if (!intra_send_ops.empty()) intra_send_ops.clear();
    if (!intra_recv_buckets.empty()) intra_recv_buckets.clear();
    if (!intra_recv_ops.empty()) intra_recv_ops.clear();

    const bool use_inline_send = (in.intra_sends->size() == 1);
    const bool use_inline_recv = (in.intra_recvs->size() == 1);

    const size_t eff_inter_slot_bytes =
        (in.inter_slot_bytes > 0) ? in.inter_slot_bytes : in.slot_bytes;

    PPBatchParams params{};
    params.data_buffer = in.data_buffer;
    params.signal_buffer = in.signal_buffer;
    params.buffer_bytes = static_cast<uint64_t>(in.buffer_bytes);
    params.sig_base_offset = static_cast<uint64_t>(in.sig_base_offset);
    params.slot_bytes = static_cast<uint64_t>(in.slot_bytes);
    params.sub_slot_bytes = static_cast<uint64_t>(in.sub_slot_bytes);
    params.inter_slot_bytes = static_cast<uint64_t>(eff_inter_slot_bytes);
    params.rank = static_cast<int32_t>(in.rank);
    params.intra_active_sms = static_cast<int32_t>(in.intra_active_sms);
    params.gin_sig_base = in.gin_sig_base;
    params._pad_gin_sig_base = 0u;

    if (use_inline_send) {
        const auto& op = (*in.intra_sends)[0];
        params.inline_send_op = PPIntraOp{
            reinterpret_cast<uint64_t>(op.ptr),
            static_cast<uint64_t>(op.nbytes),
            static_cast<int32_t>(op.peer % nvl),
            0,
        };
        params.num_intra_send_buckets = 1;
        params.use_inline_send = 1;
    } else if (has_intra_send) {
        group_intra_ops(*in.intra_sends, nvl, intra_send_buckets, intra_send_ops);
        params.num_intra_send_buckets = static_cast<int32_t>(intra_send_buckets.size());
    }

    if (use_inline_recv) {
        const auto& op = (*in.intra_recvs)[0];
        params.inline_recv_op = PPIntraOp{
            reinterpret_cast<uint64_t>(op.ptr),
            static_cast<uint64_t>(op.nbytes),
            static_cast<int32_t>(op.peer % nvl),
            0,
        };
        params.num_intra_recv_buckets = 1;
        params.use_inline_recv = 1;
    } else if (has_intra_recv) {
        group_intra_ops(*in.intra_recvs, nvl, intra_recv_buckets, intra_recv_ops);
        params.num_intra_recv_buckets = static_cast<int32_t>(intra_recv_buckets.size());
    }

    // Build inter-domain GIN op descriptors (zero-copy inline for 1-2 distinct peers)
    // or IB Verbs staging chunks when falling back to PPInterDomainIbEngine.
    auto& gin_send_buckets = scratch_gin_send_buckets_;
    auto& gin_send_ops = scratch_gin_send_ops_;
    auto& gin_recv_buckets = scratch_gin_recv_buckets_;
    auto& gin_recv_ops = scratch_gin_recv_ops_;
    if (!gin_send_buckets.empty()) gin_send_buckets.clear();
    if (!gin_send_ops.empty()) gin_send_ops.clear();
    if (!gin_recv_buckets.empty()) gin_recv_buckets.clear();
    if (!gin_recv_ops.empty()) gin_recv_ops.clear();

    if (use_gin_inter) {
        HOST_ASSERT(in.gin_win != nullptr);
        HOST_ASSERT(in.gin_seq_buf != nullptr);
        HOST_ASSERT(in.inter_gin_sms >= 1);
        HOST_ASSERT(in.inter_sub_slot_bytes >= kMinSubSlotBytes);
        HOST_ASSERT(in.send_ring_depth > 0);

        params.dev_comm = in.dev_comm;
        params.gin_win = in.gin_win;
        params.gin_seq_buf = in.gin_seq_buf;
        params.gin_req_buf = in.gin_req_buf;
        params.inter_recv_base = static_cast<uint64_t>(in.inter_recv_base);
        params.inter_send_base = static_cast<uint64_t>(in.inter_send_base);
        params.inter_sub_slot_bytes = static_cast<uint64_t>(in.inter_sub_slot_bytes);
        params.inter_eff_sub_slot_bytes = static_cast<uint64_t>(
            in.inter_eff_sub_slot_bytes > 0 ? in.inter_eff_sub_slot_bytes : in.inter_sub_slot_bytes);
        params.inter_gin_sms = static_cast<int32_t>(in.inter_gin_sms);
        params.num_inter_peers = static_cast<int32_t>(in.num_inter_peers);
        params.inter_ring = static_cast<int32_t>(in.inter_ring);
        params.send_ring_depth = static_cast<int32_t>(in.send_ring_depth);

        if (has_inter_send) {
            const int n_inline = try_fill_inline_gin_ops(
                *in.inter_sends, in.rank, nvl, params.inline_gin_send);
            if (n_inline > 0) {
                params.num_gin_send_buckets = static_cast<int32_t>(n_inline);
                params.use_inline_gin_send = static_cast<int32_t>(n_inline);
            } else {
                group_gin_ops(
                    *in.inter_sends, in.rank, nvl, in.num_inter_peers,
                    gin_send_buckets, gin_send_ops);
                params.num_gin_send_buckets = static_cast<int32_t>(gin_send_buckets.size());
            }
        }
        if (has_inter_recv) {
            const int n_inline = try_fill_inline_gin_ops(
                *in.inter_recvs, in.rank, nvl, params.inline_gin_recv);
            if (n_inline > 0) {
                params.num_gin_recv_buckets = static_cast<int32_t>(n_inline);
                params.use_inline_gin_recv = static_cast<int32_t>(n_inline);
            } else {
                group_gin_ops(
                    *in.inter_recvs, in.rank, nvl, in.num_inter_peers,
                    gin_recv_buckets, gin_recv_ops);
                params.num_gin_recv_buckets = static_cast<int32_t>(gin_recv_buckets.size());
            }
        }
    }

    // Build inter-domain send chunks + PPInterTxDesc batch (round-robin across active peers),
    // striping large chunks across up to kMaxInterStripes SMs so HBM staging saturates
    // >1 TB/s without 64-way atomic contention or starving intra-NVLink SMs.
    constexpr size_t kMinInterStripeBytes = 262144;  // 256 KiB per SM stripe
    constexpr int kMaxInterStripes = 8;
    auto& tx_batch = scratch_tx_batch_;
    auto& inter_send_buckets = scratch_inter_send_buckets_;
    auto& inter_send_chunks = scratch_inter_send_chunks_;
    if (!tx_batch.empty()) tx_batch.clear();
    if (!inter_send_buckets.empty()) inter_send_buckets.clear();
    if (!inter_send_chunks.empty()) inter_send_chunks.clear();
    size_t num_inter_counters = 0;
    if (has_inter_send && !use_gin_inter) {
        HOST_ASSERT(in.inter_ib_engine != nullptr);
        HOST_ASSERT(in.inter_send_seq != nullptr && in.local_send_cursor != nullptr);
        HOST_ASSERT(in.send_ring_depth > 0);

        std::vector<std::deque<InterPeerOpState>> queues(static_cast<size_t>(in.num_inter_peers));
        std::vector<int> active_peers;
        for (const auto& op : *in.inter_sends) {
            if (op.nbytes == 0) continue;
            const int dense_dst = dense_inter_peer_idx(op.peer, in.rank, nvl);
            if (queues[static_cast<size_t>(dense_dst)].empty()) {
                active_peers.push_back(dense_dst);
            }
            queues[static_cast<size_t>(dense_dst)].push_back(
                {reinterpret_cast<uint8_t*>(op.ptr), op.nbytes});
        }
        std::sort(active_peers.begin(), active_peers.end());

        // Per-(owner_sm, local_slot) chunk lists keep every SM's buckets contiguous
        // in inter_send_buckets (O(send_ring_depth) scan instead of O(grid_sms * depth)).
        std::vector<std::vector<PPInterSendChunk>> per_sm_slot_chunks(
            static_cast<size_t>(grid_sms) * static_cast<size_t>(in.send_ring_depth));

        bool progress = true;
        while (progress) {
            progress = false;
            for (int dense_dst : active_peers) {
                auto& q = queues[static_cast<size_t>(dense_dst)];
                if (q.empty()) continue;
                progress = true;
                auto& cur = q.front();
                const size_t chunk = std::min<size_t>(cur.remaining, eff_inter_slot_bytes);
                const uint64_t send_seq = ++(*in.inter_send_seq)[static_cast<size_t>(dense_dst)];
                const size_t remote_slot =
                    static_cast<size_t>((send_seq - 1) % static_cast<uint64_t>(in.inter_ring));
                const uint64_t local_ticket = ++(*in.local_send_cursor);
                const size_t local_slot =
                    static_cast<size_t>((local_ticket - 1) % static_cast<uint64_t>(in.send_ring_depth));
                const uint64_t stage_round =
                    (local_ticket - 1) / static_cast<uint64_t>(in.send_ring_depth) + 1;

                uint8_t* stage_dst = reinterpret_cast<uint8_t*>(in.data_buffer) +
                                     in.inter_send_base + local_slot * eff_inter_slot_bytes;

                const int want_stripes =
                    (chunk >= 2 * kMinInterStripeBytes && grid_sms > 1)
                        ? std::min<int>(std::min<int>(grid_sms, kMaxInterStripes),
                                        static_cast<int>(chunk / kMinInterStripeBytes))
                        : 1;
                const uint64_t total_u32 = ceil_div<uint64_t>(chunk, 32ull);
                std::vector<std::pair<size_t, size_t>> slices;
                slices.reserve(static_cast<size_t>(want_stripes));
                for (int k = 0; k < want_stripes; ++k) {
                    const uint64_t u_start = (total_u32 * static_cast<uint64_t>(k)) / static_cast<uint64_t>(want_stripes);
                    const uint64_t u_end = (total_u32 * static_cast<uint64_t>(k + 1)) / static_cast<uint64_t>(want_stripes);
                    const size_t b_start = static_cast<size_t>(std::min<uint64_t>(u_start * 32ull, chunk));
                    const size_t b_end = static_cast<size_t>(std::min<uint64_t>(u_end * 32ull, chunk));
                    if (b_end > b_start) {
                        slices.emplace_back(b_start, b_end - b_start);
                    }
                }
                const uint32_t actual_stripes = static_cast<uint32_t>(slices.size());
                const uint64_t counter_idx = (actual_stripes > 1u) ? static_cast<uint64_t>(num_inter_counters++) : 0ull;
                for (uint32_t k = 0; k < actual_stripes; ++k) {
                    const int owner_sm = (static_cast<int>(local_slot) * kMaxInterStripes + static_cast<int>(k)) % grid_sms;
                    const size_t b_start = slices[k].first;
                    const size_t b_len = slices[k].second;
                    per_sm_slot_chunks[static_cast<size_t>(owner_sm) * static_cast<size_t>(in.send_ring_depth) +
                                       local_slot]
                        .push_back(PPInterSendChunk{
                            reinterpret_cast<uint64_t>(cur.ptr + b_start),
                            reinterpret_cast<uint64_t>(stage_dst + b_start),
                            in.inter_ib_engine->dev_host_send_freed(local_slot),
                            in.inter_ib_engine->dev_gpu_send_staged(local_slot),
                            stage_round,
                            counter_idx,  // patched to device counter ptr below when actual_stripes > 1
                            static_cast<uint32_t>(b_len),
                            actual_stripes,
                            static_cast<uint32_t>(local_slot),
                            0u,
                        });
                }

                const int dst_world = inter_peer_world_rank(dense_dst, in.rank, nvl);
                tx_batch.push_back(PPInterTxDesc{
                    dst_world,
                    dense_dst,
                    remote_slot,
                    send_seq,
                    local_slot,
                    stage_round,
                    chunk,
                });

                cur.ptr += chunk;
                cur.remaining -= chunk;
                if (cur.remaining == 0) {
                    q.pop_front();
                }
            }
        }

        for (int sm = 0; sm < grid_sms; ++sm) {
            for (int s = 0; s < in.send_ring_depth; ++s) {
                const auto& vec =
                    per_sm_slot_chunks[static_cast<size_t>(sm) * static_cast<size_t>(in.send_ring_depth) +
                                       static_cast<size_t>(s)];
                if (vec.empty()) continue;
                inter_send_buckets.push_back(PPInterSendSlotBucket{
                    static_cast<int32_t>(s),
                    static_cast<int32_t>(inter_send_chunks.size()),
                    static_cast<int32_t>(vec.size()),
                    static_cast<int32_t>(sm),
                    0,
                    0,
                });
                inter_send_chunks.insert(inter_send_chunks.end(), vec.begin(), vec.end());
            }
        }
        params.num_inter_send_buckets = static_cast<int32_t>(inter_send_buckets.size());
    }

    // Build inter-domain recv chunks striped across up to kMaxInterStripes SMs per dense_src
    // (each SM processes recv_seq in strict monotonic order so causal ordering is preserved).
    auto& inter_recv_buckets = scratch_inter_recv_buckets_;
    auto& inter_recv_chunks = scratch_inter_recv_chunks_;
    if (!inter_recv_buckets.empty()) inter_recv_buckets.clear();
    if (!inter_recv_chunks.empty()) inter_recv_chunks.clear();
    if (has_inter_recv && !use_gin_inter) {
        HOST_ASSERT(in.inter_ib_engine != nullptr);
        HOST_ASSERT(in.inter_recv_seq != nullptr);

        std::vector<std::vector<InterPeerOpState>> by_peer(static_cast<size_t>(in.num_inter_peers));
        std::vector<int> active_peers;
        for (const auto& op : *in.inter_recvs) {
            if (op.nbytes == 0) continue;
            const int dense_src = dense_inter_peer_idx(op.peer, in.rank, nvl);
            if (by_peer[static_cast<size_t>(dense_src)].empty()) {
                active_peers.push_back(dense_src);
            }
            by_peer[static_cast<size_t>(dense_src)].push_back(
                {reinterpret_cast<uint8_t*>(op.ptr), op.nbytes});
        }
        std::sort(active_peers.begin(), active_peers.end());

        for (size_t active_idx = 0; active_idx < active_peers.size(); ++active_idx) {
            const int dense_src = active_peers[active_idx];
            const uint64_t ready_addr = in.inter_ib_engine->dev_host_recv_ready(dense_src);
            const uint64_t acked_addr = in.inter_ib_engine->dev_gpu_recv_acked(dense_src);

            std::vector<std::vector<PPInterRecvChunk>> per_sm_chunks(static_cast<size_t>(grid_sms));

            for (auto cur : by_peer[static_cast<size_t>(dense_src)]) {
                while (cur.remaining > 0) {
                    const size_t chunk = std::min<size_t>(cur.remaining, eff_inter_slot_bytes);
                    const uint64_t recv_seq = ++(*in.inter_recv_seq)[static_cast<size_t>(dense_src)];
                    const size_t slot =
                        static_cast<size_t>((recv_seq - 1) % static_cast<uint64_t>(in.inter_ring));
                    uint8_t* stage_src =
                        reinterpret_cast<uint8_t*>(in.data_buffer) + in.inter_recv_base +
                        (static_cast<size_t>(dense_src) * static_cast<size_t>(in.inter_ring) + slot) *
                            eff_inter_slot_bytes;

                    const int want_stripes =
                        (chunk >= 2 * kMinInterStripeBytes && grid_sms > 1)
                            ? std::min<int>(std::min<int>(grid_sms, kMaxInterStripes),
                                            static_cast<int>(chunk / kMinInterStripeBytes))
                            : 1;
                    const uint64_t total_u32 = ceil_div<uint64_t>(chunk, 32ull);
                    std::vector<std::pair<size_t, size_t>> slices;
                    slices.reserve(static_cast<size_t>(want_stripes));
                    for (int k = 0; k < want_stripes; ++k) {
                        const uint64_t u_start = (total_u32 * static_cast<uint64_t>(k)) / static_cast<uint64_t>(want_stripes);
                        const uint64_t u_end = (total_u32 * static_cast<uint64_t>(k + 1)) / static_cast<uint64_t>(want_stripes);
                        const size_t b_start = static_cast<size_t>(std::min<uint64_t>(u_start * 32ull, chunk));
                        const size_t b_end = static_cast<size_t>(std::min<uint64_t>(u_end * 32ull, chunk));
                        if (b_end > b_start) {
                            slices.emplace_back(b_start, b_end - b_start);
                        }
                    }
                    const uint32_t actual_stripes = static_cast<uint32_t>(slices.size());
                    const uint64_t counter_idx = (actual_stripes > 1u) ? static_cast<uint64_t>(num_inter_counters++) : 0ull;
                    for (uint32_t k = 0; k < actual_stripes; ++k) {
                        const int owner_sm = (static_cast<int>(active_idx) * kMaxInterStripes + static_cast<int>(k)) % grid_sms;
                        const size_t b_start = slices[k].first;
                        const size_t b_len = slices[k].second;
                        per_sm_chunks[static_cast<size_t>(owner_sm)].push_back(PPInterRecvChunk{
                            reinterpret_cast<uint64_t>(stage_src + b_start),
                            reinterpret_cast<uint64_t>(cur.ptr + b_start),
                            ready_addr,
                            acked_addr,
                            recv_seq,
                            counter_idx,  // patched to device counter ptr below when actual_stripes > 1
                            static_cast<uint32_t>(b_len),
                            actual_stripes,
                            0u,
                            0u,
                        });
                    }
                    cur.ptr += chunk;
                    cur.remaining -= chunk;
                }
            }

            for (int sm = 0; sm < grid_sms; ++sm) {
                const auto& vec = per_sm_chunks[static_cast<size_t>(sm)];
                if (vec.empty()) continue;
                inter_recv_buckets.push_back(PPInterRecvPeerBucket{
                    static_cast<int32_t>(dense_src),
                    static_cast<int32_t>(inter_recv_chunks.size()),
                    static_cast<int32_t>(vec.size()),
                    static_cast<int32_t>(sm),
                    0,
                    0,
                });
                inter_recv_chunks.insert(inter_recv_chunks.end(), vec.begin(), vec.end());
            }
        }
        params.num_inter_recv_buckets = static_cast<int32_t>(inter_recv_buckets.size());
    }

    // Pack descriptor arrays + zero-initialized inter-chunk completion counters into active_slot.
    auto section_bytes = [](size_t count, size_t elem_size) -> size_t {
        return count == 0 ? 0 : align_up<size_t>(count * elem_size, kDescAlignBytes);
    };

    const size_t sz_isb = section_bytes(intra_send_buckets.size(), sizeof(PPIntraPeerBucket));
    const size_t sz_iso = section_bytes(intra_send_ops.size(), sizeof(PPIntraOp));
    const size_t sz_irb = section_bytes(intra_recv_buckets.size(), sizeof(PPIntraPeerBucket));
    const size_t sz_iro = section_bytes(intra_recv_ops.size(), sizeof(PPIntraOp));
    const size_t sz_xsb = section_bytes(inter_send_buckets.size(), sizeof(PPInterSendSlotBucket));
    const size_t sz_xsc = section_bytes(inter_send_chunks.size(), sizeof(PPInterSendChunk));
    const size_t sz_xrb = section_bytes(inter_recv_buckets.size(), sizeof(PPInterRecvPeerBucket));
    const size_t sz_xrc = section_bytes(inter_recv_chunks.size(), sizeof(PPInterRecvChunk));
    const size_t sz_gsb = section_bytes(gin_send_buckets.size(), sizeof(PPGinPeerBucket));
    const size_t sz_gso = section_bytes(gin_send_ops.size(), sizeof(PPGinOp));
    const size_t sz_grb = section_bytes(gin_recv_buckets.size(), sizeof(PPGinPeerBucket));
    const size_t sz_gro = section_bytes(gin_recv_ops.size(), sizeof(PPGinOp));
    const size_t gin_send_state_elems =
        (use_gin_inter && params.num_gin_send_buckets > kMaxSmemGinBuckets)
            ? static_cast<size_t>(in.inter_gin_sms) * static_cast<size_t>(params.num_gin_send_buckets)
            : 0;
    const size_t gin_recv_state_elems =
        (use_gin_inter && params.num_gin_recv_buckets > kMaxSmemGinBuckets)
            ? static_cast<size_t>(in.inter_gin_sms) * static_cast<size_t>(params.num_gin_recv_buckets)
            : 0;
    const size_t sz_gss = section_bytes(gin_send_state_elems, sizeof(PPBucketState));
    const size_t sz_grs = section_bytes(gin_recv_state_elems, sizeof(PPBucketState));
    const size_t sz_cnt = section_bytes(num_inter_counters, sizeof(uint32_t));
    const size_t total_desc_bytes =
        sz_isb + sz_iso + sz_irb + sz_iro + sz_xsb + sz_xsc + sz_xrb + sz_xrc +
        sz_gsb + sz_gso + sz_grb + sz_gro + sz_gss + sz_grs + sz_cnt;

    DescSlot* active_slot = nullptr;
    if (total_desc_bytes > 0) {
        active_slot = &acquire_desc_slot(total_desc_bytes);
        if (sz_cnt > 0) {
            const size_t cnt_off = total_desc_bytes - sz_cnt;
            const uint64_t cnt_dev_base = reinterpret_cast<uint64_t>(active_slot->dev_buf + cnt_off);
            std::memset(active_slot->host_buf + cnt_off, 0, sz_cnt);
            for (auto& c : inter_send_chunks) {
                if (c.num_stripes > 1u) {
                    c.done_counter_addr = cnt_dev_base + c.done_counter_addr * sizeof(uint32_t);
                } else {
                    c.done_counter_addr = 0ull;
                }
            }
            for (auto& c : inter_recv_chunks) {
                if (c.num_stripes > 1u) {
                    c.done_counter_addr = cnt_dev_base + c.done_counter_addr * sizeof(uint32_t);
                } else {
                    c.done_counter_addr = 0ull;
                }
            }
        }
        size_t off = 0;

        auto pack = [&](const void* src_ptr, size_t count, size_t elem_size, size_t sec_sz) -> uint8_t* {
            if (sec_sz == 0) return nullptr;
            std::memcpy(active_slot->host_buf + off, src_ptr, count * elem_size);
            uint8_t* dev_ptr = active_slot->dev_buf + off;
            off += sec_sz;
            return dev_ptr;
        };

        auto pack_zero = [&](size_t sec_sz) -> uint8_t* {
            if (sec_sz == 0) return nullptr;
            std::memset(active_slot->host_buf + off, 0, sec_sz);
            uint8_t* dev_ptr = active_slot->dev_buf + off;
            off += sec_sz;
            return dev_ptr;
        };

        params.intra_send_buckets = reinterpret_cast<const PPIntraPeerBucket*>(
            pack(intra_send_buckets.data(), intra_send_buckets.size(), sizeof(PPIntraPeerBucket), sz_isb));
        params.intra_send_ops = reinterpret_cast<const PPIntraOp*>(
            pack(intra_send_ops.data(), intra_send_ops.size(), sizeof(PPIntraOp), sz_iso));
        params.intra_recv_buckets = reinterpret_cast<const PPIntraPeerBucket*>(
            pack(intra_recv_buckets.data(), intra_recv_buckets.size(), sizeof(PPIntraPeerBucket), sz_irb));
        params.intra_recv_ops = reinterpret_cast<const PPIntraOp*>(
            pack(intra_recv_ops.data(), intra_recv_ops.size(), sizeof(PPIntraOp), sz_iro));
        params.inter_send_buckets = reinterpret_cast<PPInterSendSlotBucket*>(
            pack(inter_send_buckets.data(), inter_send_buckets.size(), sizeof(PPInterSendSlotBucket), sz_xsb));
        params.inter_send_chunks = reinterpret_cast<const PPInterSendChunk*>(
            pack(inter_send_chunks.data(), inter_send_chunks.size(), sizeof(PPInterSendChunk), sz_xsc));
        params.inter_recv_buckets = reinterpret_cast<PPInterRecvPeerBucket*>(
            pack(inter_recv_buckets.data(), inter_recv_buckets.size(), sizeof(PPInterRecvPeerBucket), sz_xrb));
        params.inter_recv_chunks = reinterpret_cast<const PPInterRecvChunk*>(
            pack(inter_recv_chunks.data(), inter_recv_chunks.size(), sizeof(PPInterRecvChunk), sz_xrc));
        params.gin_send_buckets = reinterpret_cast<const PPGinPeerBucket*>(
            pack(gin_send_buckets.data(), gin_send_buckets.size(), sizeof(PPGinPeerBucket), sz_gsb));
        params.gin_send_ops = reinterpret_cast<const PPGinOp*>(
            pack(gin_send_ops.data(), gin_send_ops.size(), sizeof(PPGinOp), sz_gso));
        params.gin_recv_buckets = reinterpret_cast<const PPGinPeerBucket*>(
            pack(gin_recv_buckets.data(), gin_recv_buckets.size(), sizeof(PPGinPeerBucket), sz_grb));
        params.gin_recv_ops = reinterpret_cast<const PPGinOp*>(
            pack(gin_recv_ops.data(), gin_recv_ops.size(), sizeof(PPGinOp), sz_gro));
        params.gin_send_state_gmem = reinterpret_cast<PPBucketState*>(pack_zero(sz_gss));
        params.gin_recv_state_gmem = reinterpret_cast<PPBucketState*>(pack_zero(sz_grs));

        CUDACHECK(cudaMemcpyAsync(
            active_slot->dev_buf, active_slot->host_buf, total_desc_bytes,
            cudaMemcpyHostToDevice, stream.stream()));
    }

    if (!tx_batch.empty()) {
        in.inter_ib_engine->enqueue_tx_batch(tx_batch);
    }

    // Dispatch to TMA or ThreadCopy DeepJIT kernel (cache device/backend metadata on executor).
    if (!device_info_cached_) {
        CUDACHECK(cudaGetDevice(&cached_device_id_));
        const auto [arch_major, arch_minor] = pace::jit::get_device_arch();
        (void)arch_minor;
        cached_arch_major_ = arch_major;
        cached_device_smem_bytes_ = pace::jit::get_device_smem_bytes();
        device_info_cached_ = true;
    }
    if (!in.use_kernel_cache || cached_backend_req_ != in.kernel_backend) {
        cached_resolved_backend_ = static_cast<int>(pace::jit::resolve_kernel_backend(in.kernel_backend));
        cached_backend_req_ = in.kernel_backend;
    }
    const auto backend = static_cast<pace::jit::KernelBackend>(cached_resolved_backend_);
    const int arch_major = cached_arch_major_;
    const int cuda_dev = cached_device_id_;

    const int num_dirs = (has_send ? 1 : 0) + (has_recv ? 1 : 0);
    bool force_gin_thread_stage = false;
    if (use_gin_inter && in.gin_thread_stage_max_bytes > 0u) {
        uint64_t max_inter_bytes = 0u;
        for (const auto& op : *in.inter_sends) {
            max_inter_bytes = std::max<uint64_t>(max_inter_bytes, static_cast<uint64_t>(op.nbytes));
        }
        for (const auto& op : *in.inter_recvs) {
            max_inter_bytes = std::max<uint64_t>(max_inter_bytes, static_cast<uint64_t>(op.nbytes));
        }
        if (max_inter_bytes <= in.gin_thread_stage_max_bytes) {
            force_gin_thread_stage = true;
        }
    }
    const bool use_tma = !force_gin_thread_stage &&
                         (backend == pace::jit::KernelBackend::TMA) &&
                         (arch_major >= 9) &&
                         all_aligned16;
    const bool eff_split_ctx = use_gin_inter && in.gin_split_ctx;
    const int eff_sharing_mode = use_gin_inter ? in.gin_sharing_mode : 0;
    const bool eff_async_flush = use_gin_inter && in.gin_async_flush && (in.gin_req_buf != nullptr);
    const bool eff_peer_ring = use_gin_inter && in.gin_peer_ring && !eff_async_flush;
    const bool eff_exit_flush = eff_peer_ring && in.gin_exit_flush;
    const int eff_lead_kb = (use_gin_inter && in.gin_lead_chunk && in.gin_lead_kb > 0) ? in.gin_lead_kb : 0;
    const bool eff_lead_chunk = (eff_lead_kb > 0);
    const bool eff_l2_staging = use_gin_inter && in.tma_l2_staging;
    const bool eff_tma_2w = use_tma && in.tma_2w;

    auto fast_launch_cached = [&](const PPKernelCacheKey& cache_key,
                                  int smem_bytes,
                                  unsigned int block_threads,
                                  auto&& compile_fn) {
        if (!in.use_kernel_cache) {
            auto& rt = pace::jit::get_runtime();
            const auto kernel = compile_fn(rt);
            rt.launch(
                kernel,
                deep_jit::cuda::LaunchOptions{
                    .stream = static_cast<CUstream>(stream.stream()),
                    .num_smem_bytes = smem_bytes,
                    .grid_dim = dim3(static_cast<unsigned int>(grid_sms), 1, 1),
                    .block_dim = dim3(block_threads, 1, 1),
                    .cooperative = false,
                },
                params);
            return;
        }
        if (last_kernel_fn_ == nullptr || !(last_cache_key_ == cache_key)) {
            const auto kernel = lookup_or_compile_pp_kernel(true, cache_key, [&] {
                auto& rt = pace::jit::get_runtime();
                return compile_fn(rt);
            });
            HOST_ASSERT(kernel != nullptr && kernel->kernel_handle != nullptr);
            if (smem_bytes > 0) {
                DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuFuncSetAttribute(
                    kernel->kernel_handle,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem_bytes));
            }
            last_cache_key_ = cache_key;
            last_kernel_owner_ = kernel;
            last_kernel_fn_ = kernel->kernel_handle;
            last_smem_configured_ = smem_bytes;
        } else if (smem_bytes > last_smem_configured_) {
            DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuFuncSetAttribute(
                last_kernel_fn_,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem_bytes));
            last_smem_configured_ = smem_bytes;
        }
        void* arg_ptrs[2] = {static_cast<void*>(&params), nullptr};
        CUlaunchConfig launch_cfg{};
        launch_cfg.gridDimX = static_cast<unsigned int>(grid_sms);
        launch_cfg.gridDimY = 1u;
        launch_cfg.gridDimZ = 1u;
        launch_cfg.blockDimX = block_threads;
        launch_cfg.blockDimY = 1u;
        launch_cfg.blockDimZ = 1u;
        launch_cfg.sharedMemBytes = static_cast<unsigned int>(smem_bytes);
        launch_cfg.hStream = static_cast<CUstream>(stream.stream());
        launch_cfg.attrs = nullptr;
        launch_cfg.numAttrs = 0u;
        DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuLaunchKernelEx(
            &launch_cfg, last_kernel_fn_, arg_ptrs, nullptr));
    };

    if (use_tma) {
        const auto [chunk_bytes, stages] =
            select_tma_chunk_and_stages(cached_device_smem_bytes_, num_dirs, in.tma_chunk_kb);
        const int smem_bytes = num_dirs * stages * chunk_bytes;
        const unsigned int threads_per_dir = (eff_tma_2w && use_gin_inter) ? 96u : 64u;
        const PPKernelCacheKey cache_key{
            cuda_dev,
            nvl,
            in.intra_ring,
            chunk_bytes,
            stages,
            eff_sharing_mode,
            eff_lead_kb,
            0,
            static_cast<uint16_t>(
                (1u << 0) |
                ((has_send ? 1u : 0u) << 1) |
                ((has_recv ? 1u : 0u) << 2) |
                ((use_gin_inter ? 1u : 0u) << 5) |
                ((eff_split_ctx ? 1u : 0u) << 6) |
                ((eff_async_flush ? 1u : 0u) << 7) |
                ((eff_peer_ring ? 1u : 0u) << 8) |
                ((eff_l2_staging ? 1u : 0u) << 9) |
                ((eff_exit_flush ? 1u : 0u) << 10) |
                ((eff_lead_chunk ? 1u : 0u) << 11) |
                ((eff_tma_2w ? 1u : 0u) << 12)),
        };
        fast_launch_cached(cache_key, smem_bytes, static_cast<unsigned int>(num_dirs) * threads_per_dir,
                           [&](auto& rt) {
            const std::string tag = std::format(
                "pace_pp_tma_nl{}_ir{}_cb{}_st{}_s{}_r{}_gin{}_sc{}_sm{}_af{}_pr{}_ef{}_lc{}_lkb{}_l2{}_tw{}",
                nvl, in.intra_ring, chunk_bytes, stages, has_send ? 1 : 0, has_recv ? 1 : 0,
                use_gin_inter ? 1 : 0, eff_split_ctx ? 1 : 0, eff_sharing_mode,
                eff_async_flush ? 1 : 0, eff_peer_ring ? 1 : 0, eff_exit_flush ? 1 : 0,
                eff_lead_chunk ? 1 : 0, eff_lead_kb, eff_l2_staging ? 1 : 0, eff_tma_2w ? 1 : 0);
            const std::string src = build_pp_tma_source(
                nvl, in.intra_ring, chunk_bytes, stages, has_send, has_recv,
                use_gin_inter, eff_split_ctx, eff_sharing_mode, eff_async_flush,
                eff_peer_ring, eff_exit_flush, eff_lead_chunk, eff_lead_kb,
                eff_l2_staging, eff_tma_2w);
            return rt.compile(tag, src);
        });
    } else {
        const bool use_f8 = all_aligned32 && (arch_major >= 10);
        const int thread_group_size =
            (use_gin_inter && force_gin_thread_stage) ? 128 : kThreadGroupSize;
        const PPKernelCacheKey cache_key{
            cuda_dev,
            nvl,
            in.intra_ring,
            0,
            0,
            eff_sharing_mode,
            eff_lead_kb,
            thread_group_size,
            static_cast<uint16_t>(
                ((has_send ? 1u : 0u) << 1) |
                ((has_recv ? 1u : 0u) << 2) |
                ((all_aligned16 ? 1u : 0u) << 3) |
                ((use_f8 ? 1u : 0u) << 4) |
                ((use_gin_inter ? 1u : 0u) << 5) |
                ((eff_split_ctx ? 1u : 0u) << 6) |
                ((eff_async_flush ? 1u : 0u) << 7) |
                ((eff_peer_ring ? 1u : 0u) << 8) |
                ((eff_exit_flush ? 1u : 0u) << 10) |
                ((eff_lead_chunk ? 1u : 0u) << 11)),
        };
        fast_launch_cached(cache_key, 0, static_cast<unsigned int>(num_dirs * thread_group_size),
                           [&](auto& rt) {
            const std::string tag = std::format(
                "pace_pp_thread_nl{}_ir{}_tg{}_s{}_r{}_a{}_f8{}_gin{}_sc{}_sm{}_af{}_pr{}_ef{}_lc{}_lkb{}",
                nvl, in.intra_ring, thread_group_size, has_send ? 1 : 0, has_recv ? 1 : 0,
                all_aligned16 ? 1 : 0, use_f8 ? 1 : 0, use_gin_inter ? 1 : 0,
                eff_split_ctx ? 1 : 0, eff_sharing_mode, eff_async_flush ? 1 : 0,
                eff_peer_ring ? 1 : 0, eff_exit_flush ? 1 : 0, eff_lead_chunk ? 1 : 0, eff_lead_kb);
            const std::string src = build_pp_thread_source(
                nvl, in.intra_ring, thread_group_size, has_send, has_recv, all_aligned16, use_f8,
                use_gin_inter, eff_split_ctx, eff_sharing_mode, eff_async_flush,
                eff_peer_ring, eff_exit_flush, eff_lead_chunk, eff_lead_kb);
            return rt.compile(tag, src);
        });
    }

    if (active_slot != nullptr) {
        active_slot->done_evt.emplace(stream);
    }

    if (has_inter_recv && !use_gin_inter && in.inter_ib_engine != nullptr) {
        in.inter_ib_engine->notify_work();
    }
}

}  // namespace pace
