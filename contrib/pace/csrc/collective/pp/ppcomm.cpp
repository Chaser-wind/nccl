// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "collective/pp/ppcomm.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <utility>

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nccl.h>

#include "jit/pace_jit.hpp"
#include "runtime/ib_verbs_transport.hpp"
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

void emit_wait_value_64(cudaStream_t stream, CUdeviceptr addr, uint64_t value) {
    CUstreamBatchMemOpParams param;
    std::memset(&param, 0, sizeof(param));
    param.operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
    param.waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
    param.waitValue.address = addr;
    param.waitValue.value64 = value;
    param.waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
    CUCHECK(cuStreamBatchMemOp(static_cast<CUstream>(stream), 1, &param, 0));
}

void emit_wait_value_64(cudaStream_t stream, uint64_t* addr, uint64_t value) {
    emit_wait_value_64(stream, reinterpret_cast<CUdeviceptr>(addr), value);
}

struct PinnedSigRing {
    static constexpr size_t kCap = 16384;  // 128 KiB pinned host ring
    uint64_t* buf = nullptr;
    std::atomic<uint64_t> cursor{0};

    PinnedSigRing() {
        CUDACHECK(cudaHostAlloc(reinterpret_cast<void**>(&buf), kCap * sizeof(uint64_t), 0u));
    }

    uint64_t* push(uint64_t value) {
        const uint64_t idx = cursor.fetch_add(1, std::memory_order_relaxed) & (kCap - 1);
        buf[idx] = value;
        return &buf[idx];
    }
};

uint64_t* alloc_pinned_sig_val(uint64_t value) {
    static PinnedSigRing ring;
    return ring.push(value);
}

void emit_write_value_64(cudaStream_t stream, CUdeviceptr addr, uint64_t value) {
    CUstreamBatchMemOpParams param;
    std::memset(&param, 0, sizeof(param));
    param.operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
    param.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
    param.writeValue.address = addr;
    param.writeValue.value64 = value;
    param.writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
    const CUresult res = cuStreamBatchMemOp(static_cast<CUstream>(stream), 1, &param, 0);
    if (res != CUDA_SUCCESS && static_cast<int>(res) == 1) {
        // Cross-tray MNNVL FABRIC memory (e.g. NVL72 hypernode) does not support
        // cuStreamWriteValue64 / cuStreamBatchMemOp, whereas an 8-byte Copy Engine
        // HtoD transfer from PINNED host memory is 100% asynchronous (never blocks
        // the host thread or synchronizes the stream) and executes in FIFO stream
        // order over MNNVL with 0 SMs.
        uint64_t* pinned_src = alloc_pinned_sig_val(value);
        CUDACHECK(cudaMemcpyAsync(
            reinterpret_cast<void*>(addr), pinned_src, sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        return;
    }
    CUCHECK(res);
}

void emit_write_value_64(cudaStream_t stream, uint64_t* addr, uint64_t value) {
    emit_write_value_64(stream, reinterpret_cast<CUdeviceptr>(addr), value);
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

std::string resolve_pp_sm_inter_backend() {
    const char* env = std::getenv("PACE_PP_SM_INTER_BACKEND");
    if (env == nullptr || env[0] == '\0') {
        return "auto";
    }
    std::string val(env);
    for (char& c : val) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (val == "auto" || val == "gin" || val == "ib_verbs") {
        return val;
    }
    throw std::invalid_argument(
        "Invalid PACE_PP_SM_INTER_BACKEND='" + std::string(env) +
        "'; expected 'auto', 'gin', or 'ib_verbs'");
}

bool resolve_bool_env(const char* name, bool default_val) {
    const char* env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return default_val;
    }
    std::string val(env);
    for (char& c : val) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (val == "auto") return default_val;
    if (val == "1" || val == "true" || val == "on") return true;
    if (val == "0" || val == "false" || val == "off") return false;
    throw std::invalid_argument(
        std::string("Invalid ") + name + "='" + env + "'; expected '0', '1', or 'auto'");
}

bool resolve_pp_sm_opt() {
    return resolve_bool_env("PACE_PP_SM_OPT", true);
}

int resolve_nonneg_int_env(const char* name, int default_val) {
    const char* env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return default_val;
    }
    std::string raw(env);
    size_t start = 0;
    while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start]))) {
        ++start;
    }
    size_t end = raw.size();
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) {
        --end;
    }
    if (start == end) {
        return default_val;
    }
    const std::string trimmed = raw.substr(start, end - start);
    if (trimmed == "auto" || trimmed == "AUTO") {
        return default_val;
    }
    errno = 0;
    char* endptr = nullptr;
    const long long val = std::strtoll(trimmed.c_str(), &endptr, 10);
    if (errno != 0 || endptr != trimmed.c_str() + trimmed.size() || val < 0 || val > INT_MAX) {
        throw std::invalid_argument(
            std::string("Invalid ") + name + "='" + raw + "'; expected integer >= 0 or 'auto'");
    }
    return static_cast<int>(val);
}

int resolve_pp_gin_sms(bool sm_opt) {
    const char* env = std::getenv("PACE_PP_GIN_SMS");
    if (env == nullptr || env[0] == '\0') {
        return sm_opt ? 24 : 0;
    }
    std::string raw(env);
    size_t start = 0;
    while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start]))) {
        ++start;
    }
    size_t end = raw.size();
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) {
        --end;
    }
    if (start == end) {
        return sm_opt ? 24 : 0;
    }
    const std::string trimmed = raw.substr(start, end - start);
    if (trimmed == "auto" || trimmed == "AUTO") {
        return sm_opt ? 24 : 0;
    }
    errno = 0;
    char* endptr = nullptr;
    const long long val = std::strtoll(trimmed.c_str(), &endptr, 10);
    if (errno != 0 || endptr != trimmed.c_str() + trimmed.size() || val <= 0 || val > INT_MAX) {
        throw std::invalid_argument(
            "Invalid PACE_PP_GIN_SMS='" + raw + "'; expected integer > 0 or 'auto'");
    }
    return static_cast<int>(val);
}

size_t resolve_pp_gin_chunk_target_bytes(bool sm_opt, bool& out_explicit) {
    out_explicit = false;
    const size_t auto_target = sm_opt ? (384ull << 10) : 0u;
    const char* env = std::getenv("PACE_PP_GIN_CHUNK_KB");
    if (env == nullptr || env[0] == '\0') {
        return auto_target;
    }
    std::string raw(env);
    size_t start = 0;
    while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start]))) {
        ++start;
    }
    size_t end = raw.size();
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) {
        --end;
    }
    if (start == end) {
        return auto_target;
    }
    const std::string trimmed = raw.substr(start, end - start);
    if (trimmed == "auto" || trimmed == "AUTO") {
        return auto_target;
    }
    const int chunk_kb = resolve_nonneg_int_env("PACE_PP_GIN_CHUNK_KB", 0);
    if (chunk_kb <= 0) {
        return auto_target;
    }
    out_explicit = true;
    size_t bytes = static_cast<size_t>(chunk_kb) * 1024u;
    bytes = (bytes / kSlotUnitBytes) * kSlotUnitBytes;
    return std::max<size_t>(kSlotUnitBytes, bytes);
}

int resolve_pp_tma_chunk_kb(bool sm_opt) {
    (void)sm_opt;
    constexpr int kDefaultKb = 16;
    const int val = resolve_nonneg_int_env("PACE_PP_TMA_CHUNK_KB", kDefaultKb);
    if (val <= 0) {
        return kDefaultKb;
    }
    return std::max<int>(16, val);
}

bool resolve_pp_gin_lead_chunk(bool sm_opt) {
    const char* env = std::getenv("PACE_PP_GIN_LEAD_CHUNK");
    if (env != nullptr && env[0] != '\0') {
        return resolve_bool_env("PACE_PP_GIN_LEAD_CHUNK", sm_opt);
    }
    return resolve_bool_env("PACE_PP_GIN_PIPE_PUT", sm_opt);
}

int resolve_pp_gin_lead_kb(bool lead_chunk) {
    if (!lead_chunk) {
        return 0;
    }
    constexpr int kDefaultLeadKb = 64;
    const char* env = std::getenv("PACE_PP_GIN_LEAD_KB");
    if (env == nullptr || env[0] == '\0') {
        return kDefaultLeadKb;
    }
    std::string raw(env);
    size_t start = 0;
    while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start]))) {
        ++start;
    }
    size_t end = raw.size();
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) {
        --end;
    }
    if (start == end) {
        return kDefaultLeadKb;
    }
    const std::string trimmed = raw.substr(start, end - start);
    if (trimmed == "auto" || trimmed == "AUTO") {
        return kDefaultLeadKb;
    }
    const int val = resolve_nonneg_int_env("PACE_PP_GIN_LEAD_KB", kDefaultLeadKb);
    if (val <= 0) {
        return 0;
    }
    const int clamped = std::min<int>(256, std::max<int>(16, val));
    return (clamped / 16) * 16;
}

uint64_t resolve_pp_gin_thread_stage_max_bytes() {
    const char* env = std::getenv("PACE_PP_GIN_THREAD_STAGE");
    if (env == nullptr || env[0] == '\0') {
        return 0u;
    }
    std::string val(env);
    size_t start = 0;
    while (start < val.size() && std::isspace(static_cast<unsigned char>(val[start]))) {
        ++start;
    }
    size_t end = val.size();
    while (end > start && std::isspace(static_cast<unsigned char>(val[end - 1]))) {
        --end;
    }
    if (start == end) {
        return 0u;
    }
    val = val.substr(start, end - start);
    for (char& c : val) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (val == "0" || val == "false" || val == "off" || val == "auto") {
        return 0u;
    }
    if (val == "1" || val == "true" || val == "on" || val == "all") {
        return UINT64_MAX;
    }
    if (val == "small" || val == "32m") {
        return 32ull << 20;
    }
    errno = 0;
    char* endptr = nullptr;
    const long long mib = std::strtoll(val.c_str(), &endptr, 10);
    if (errno != 0 || endptr != val.c_str() + val.size() || mib < 0 || mib > INT_MAX) {
        throw std::invalid_argument(
            "Invalid PACE_PP_GIN_THREAD_STAGE='" + std::string(env) +
            "'; expected '0', '1', 'small', 'auto', or threshold in MiB");
    }
    return static_cast<uint64_t>(mib) << 20;
}

size_t resolve_pp_gin_chunk_bytes(size_t max_sub_slot, bool sm_opt) {
    const char* env = std::getenv("PACE_PP_GIN_CHUNK_KB");
    if (env == nullptr || env[0] == '\0') {
        return sm_opt ? 1u : max_sub_slot;
    }
    std::string raw(env);
    size_t start = 0;
    while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start]))) {
        ++start;
    }
    size_t end = raw.size();
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) {
        --end;
    }
    if (start == end) {
        return sm_opt ? 1u : max_sub_slot;
    }
    const std::string trimmed = raw.substr(start, end - start);
    if (trimmed == "auto" || trimmed == "AUTO") {
        return sm_opt ? 1u : max_sub_slot;
    }
    const int chunk_kb = resolve_nonneg_int_env("PACE_PP_GIN_CHUNK_KB", 0);
    if (chunk_kb <= 0 || max_sub_slot <= kSlotUnitBytes) {
        return max_sub_slot;
    }
    size_t bytes = static_cast<size_t>(chunk_kb) * 1024u;
    bytes = (bytes / kSlotUnitBytes) * kSlotUnitBytes;
    if (bytes < kSlotUnitBytes) {
        bytes = kSlotUnitBytes;
    }
    return std::min<size_t>(bytes, max_sub_slot);
}

int resolve_pp_gin_sharing_mode(bool sm_opt, bool split_ctx, int nctx, int inter_gin_sms) {
    if (nctx < inter_gin_sms) {
        return 0;  // Cross-SM shared context requires GPU-scope sharing mode.
    }
    const char* env = std::getenv("PACE_PP_GIN_SHARING_MODE");
    if (env != nullptr && env[0] != '\0') {
        std::string val(env);
        for (char& c : val) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (val == "gpu") return 0;
        if (val == "cta") return 1;
        if (val == "thread") return 2;
        if (val != "auto") {
            throw std::invalid_argument(
                "Invalid PACE_PP_GIN_SHARING_MODE='" + std::string(env) +
                "'; expected 'auto', 'gpu', 'cta', or 'thread'");
        }
    }
    if (!sm_opt) return 0;
    return split_ctx ? 2 : 1;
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
               int p2p_domain_size,
               int num_sms,
               int kernel_backend)
    : comm(rank,
           num_ranks,
           num_local_ranks,
           std::max(1, unroll),
           std::max(1, nvl_ring),
           std::max(1, rdma_ring),
           num_sms < 0 ? 0 : num_sms,
           std::move(topo_key),
           /*marshals_args=*/false,
           kernel_backend,
           p2p_domain_size),
      num_sms_(num_sms),
      intra_ring_(std::max(1, nvl_ring)),
      inter_ring_(std::max(1, rdma_ring)),
      allow_nccl_comm_(has_nccl_comm) {
    if (num_sms < 0) {
        throw std::invalid_argument(
            "Invalid num_sms=" + std::to_string(num_sms) + "; expected integer >= 0");
    }
    if (device_id >= 0) {
        comm.topo.cuda_device_id = device_id;
    }
    const size_t eff_unroll = static_cast<size_t>(std::max(1, unroll));
    slot_bytes_ = kSlotUnitBytes * eff_unroll;
    if (num_sms_ > 0) {
        sm_executor_ = std::make_unique<PPSmExecutor>();
    }

    comm.post_connect_fn = [this]() {
        const int nvl = comm.topo.nvl_local_ranks;
        const int world = comm.topo.num_ranks;
        HOST_ASSERT(nvl > 0);
        HOST_ASSERT(world >= nvl && (world % nvl == 0));

        num_inter_peers_ = world - nvl;

        // 0-SM always uses PPInterDomainIbEngine; SM mode (num_sms > 0) requests
        // optional all-to-all GIN unless PACE_PP_SM_INTER_BACKEND=ib_verbs.
        inter_gin_sms_ = 0;
        inter_slot_bytes_ = slot_bytes_;
        inter_sub_slot_bytes_ = 0;
        inter_eff_sub_slot_bytes_ = 0;
        use_gin_inter_ = false;
        gin_split_ctx_ = false;
        const bool sm_opt = resolve_pp_sm_opt();
        const std::string req_backend =
            (num_sms_ > 0 && num_inter_peers_ > 0) ? resolve_pp_sm_inter_backend() : std::string("ib_verbs");
        direct_sync_stream_ = resolve_bool_env("PACE_PP_DIRECT_STREAM", sm_opt);
        gin_async_flush_ = resolve_bool_env("PACE_PP_GIN_ASYNC_FLUSH", false);
        gin_peer_ring_ = resolve_bool_env("PACE_PP_GIN_PEER_RING", sm_opt && !gin_async_flush_);
        gin_exit_flush_ = resolve_bool_env("PACE_PP_GIN_EXIT_FLUSH", !gin_peer_ring_);
        gin_lead_chunk_ = resolve_pp_gin_lead_chunk(sm_opt);
        gin_lead_kb_ = resolve_pp_gin_lead_kb(gin_lead_chunk_);
        gin_lead_chunk_ = (gin_lead_kb_ > 0);
        gin_thread_stage_max_bytes_ = resolve_pp_gin_thread_stage_max_bytes();
        tma_l2_staging_ = resolve_bool_env("PACE_PP_TMA_L2_STAGING", sm_opt);
        tma_2w_ = resolve_bool_env("PACE_PP_TMA_2W", false);
        use_kernel_cache_ = resolve_bool_env("PACE_PP_KERNEL_CACHE", sm_opt);
        tma_chunk_kb_ = resolve_pp_tma_chunk_kb(sm_opt);
        gin_sharing_mode_ = 0;
        if (num_sms_ > 0 && num_inter_peers_ > 0) {
            const int env_ring = resolve_nonneg_int_env("PACE_PP_GIN_RING", 0);
            if (env_ring > 0) {
                inter_ring_ = env_ring;
            } else if (sm_opt && req_backend != "ib_verbs") {
                inter_ring_ = std::min<int>(inter_ring_, 4);
            }
        }
        send_ring_depth_ = (num_inter_peers_ > 0) ? std::max<int>(inter_ring_ * 2, 16) : 0;
        if (num_sms_ > 0 && num_inter_peers_ > 0 && req_backend != "ib_verbs" &&
            gin_peer_ring_ && !gin_async_flush_) {
            constexpr int kMaxStaticPeerRingSlots = 64;
            const int static_slots = num_inter_peers_ * inter_ring_;
            if (static_slots <= kMaxStaticPeerRingSlots) {
                send_ring_depth_ = std::max<int>(send_ring_depth_, static_slots);
            }
        }
        comm.transport.gin_connection_full = false;
        comm.transport.gin_optional = false;
        comm.transport.gin_allow_shared_ctx = false;
        comm.transport.gin_sigs = 0;
        comm.transport.gin_qps = 0;

        if (num_sms_ > 0 && num_inter_peers_ > 0) {
            if (req_backend != "ib_verbs") {
                const int req_gin_sms = resolve_pp_gin_sms(sm_opt);
                const bool want_split_ctx = resolve_bool_env("PACE_PP_GIN_SPLIT_CTX", sm_opt);
                const int env_ctx = resolve_nonneg_int_env("PACE_GIN_CTX_COUNT", 0);
                compute_pp_gin_layout(
                    num_sms_,
                    req_gin_sms,
                    num_inter_peers_,
                    slot_bytes_,
                    inter_gin_sms_,
                    inter_sub_slot_bytes_,
                    want_split_ctx);
                if (inter_gin_sms_ > 0) {
                    const bool can_split = want_split_ctx &&
                                           (env_ctx == 0 || env_ctx >= 2 * inter_gin_sms_);
                    if (!can_split && want_split_ctx) {
                        compute_pp_gin_layout(
                            num_sms_,
                            req_gin_sms,
                            num_inter_peers_,
                            slot_bytes_,
                            inter_gin_sms_,
                            inter_sub_slot_bytes_,
                            false);
                    }
                    if (inter_gin_sms_ > 0) {
                        bool chunk_explicit = false;
                        const size_t target_sub =
                            resolve_pp_gin_chunk_target_bytes(sm_opt, chunk_explicit);
                        if (target_sub > 0) {
                            const size_t want_slot = std::max<size_t>(
                                slot_bytes_,
                                static_cast<size_t>(inter_gin_sms_) * target_sub);
                            const size_t total_inter_slots =
                                static_cast<size_t>(num_inter_peers_) *
                                    static_cast<size_t>(inter_ring_) +
                                static_cast<size_t>(send_ring_depth_);
                            constexpr size_t kDefaultMaxInterBufBytes = 1536ull << 20;
                            constexpr size_t kExplicitMaxInterBufBytes = 2560ull << 20;
                            const size_t mem_cap =
                                chunk_explicit ? kExplicitMaxInterBufBytes : kDefaultMaxInterBufBytes;
                            const size_t max_slot_by_mem = (total_inter_slots > 0)
                                ? ((mem_cap / total_inter_slots) & ~size_t(kSlotUnitBytes - 1))
                                : slot_bytes_;
                            inter_slot_bytes_ = std::max<size_t>(
                                slot_bytes_, std::min<size_t>(want_slot, max_slot_by_mem));
                            inter_sub_slot_bytes_ =
                                (inter_slot_bytes_ / static_cast<size_t>(inter_gin_sms_)) & ~size_t(31);
                        }
                        gin_split_ctx_ = can_split;
                        inter_eff_sub_slot_bytes_ = resolve_pp_gin_chunk_bytes(inter_sub_slot_bytes_, sm_opt);
                        comm.transport.gin_connection_full = true;
                        comm.transport.gin_optional = (req_backend == "auto");
                        comm.transport.gin_allow_shared_ctx = true;
                        comm.transport.gin_qps = static_cast<uint32_t>(
                            gin_split_ctx_ ? (2 * inter_gin_sms_) : inter_gin_sms_);
                        const size_t shared_sigs =
                            2u * static_cast<size_t>(num_inter_peers_) * static_cast<size_t>(inter_gin_sms_);
                        const bool need_shared_ctx_sigs =
                            (env_ctx > 0 && env_ctx < inter_gin_sms_) || (shared_sigs <= 4096u);
                        comm.transport.gin_sigs = static_cast<uint32_t>(
                            need_shared_ctx_sigs
                                ? shared_sigs
                                : (2u * static_cast<size_t>(num_inter_peers_)));
                    }
                }
                if (inter_gin_sms_ == 0 && req_backend == "gin") {
                    throw std::runtime_error(
                        "[PACE PPComm] PACE_PP_SM_INTER_BACKEND=gin requested, but "
                        "num_inter_peers=" + std::to_string(num_inter_peers_) +
                        " exceeds GIN signal budget");
                }
            }
        }

        const size_t intra_bytes =
            static_cast<size_t>(nvl) * static_cast<size_t>(intra_ring_) * slot_bytes_;
        const size_t inter_recv_bytes =
            static_cast<size_t>(num_inter_peers_) * static_cast<size_t>(inter_ring_) * inter_slot_bytes_;
        const size_t inter_send_bytes =
            static_cast<size_t>(send_ring_depth_) * inter_slot_bytes_;

        inter_recv_base_ = intra_bytes;
        inter_send_base_ = inter_recv_base_ + inter_recv_bytes;
        comm.buffer.buffer_bytes = intra_bytes + inter_recv_bytes + inter_send_bytes;
        comm.buffer.scratch_bytes = 0;

        sig_base_offset_ = align_up<size_t>(
            static_cast<size_t>(nvl) * sizeof(void*), kSignalAlignBytes);
        if (num_sms_ > 0) {
            compute_pp_sm_layout(
                num_sms_,
                nvl,
                slot_bytes_,
                sig_base_offset_,
                SIGNAL_BYTES,
                intra_active_sms_,
                sub_slot_bytes_);
        } else {
            HOST_ASSERT(sig_base_offset_ + 2 * static_cast<size_t>(nvl) * sizeof(uint64_t) <= SIGNAL_BYTES);
            intra_active_sms_ = 0;
            sub_slot_bytes_ = 0;
        }

        send_seq_.assign(static_cast<size_t>(nvl), 0);
        recv_seq_.assign(static_cast<size_t>(nvl), 0);
        inter_send_seq_.assign(static_cast<size_t>(num_inter_peers_), 0);
        inter_recv_seq_.assign(static_cast<size_t>(num_inter_peers_), 0);
        local_send_cursor_ = 0;
    };
}

PPComm::~PPComm() {
    Destroy();
}

int PPComm::Connect(pybind11::bytearray head_info) {
    const int rc = comm.Connect(std::move(head_info));
    if (num_inter_peers_ > 0) {
        if (num_sms_ > 0 && inter_gin_sms_ > 0 && comm.transport.gin_active) {
            const int nctx = static_cast<int>(comm.transport.dev_comm.ginContextCount);
            const bool shared_sigs_ok =
                (nctx >= inter_gin_sms_) ||
                (static_cast<size_t>(comm.transport.dev_comm.ginSignalCount) >=
                 2u * static_cast<size_t>(num_inter_peers_) * static_cast<size_t>(inter_gin_sms_));
            if (shared_sigs_ok) {
                use_gin_inter_ = true;
                if (gin_split_ctx_ && nctx < 2 * inter_gin_sms_) {
                    gin_split_ctx_ = false;
                }
                gin_sharing_mode_ = resolve_pp_gin_sharing_mode(
                    resolve_pp_sm_opt(), gin_split_ctx_, nctx, inter_gin_sms_);
                const size_t seq_entries =
                    static_cast<size_t>(inter_gin_sms_) * static_cast<size_t>(num_inter_peers_) * 2 +
                    static_cast<size_t>(inter_gin_sms_);
                const size_t req_offset_u64 = (seq_entries + 1u) & ~size_t(1u);
                const size_t req_entries_u64 =
                    static_cast<size_t>(inter_gin_sms_) * static_cast<size_t>(send_ring_depth_) * 2u;
                const size_t seq_bytes = (req_offset_u64 + req_entries_u64) * sizeof(uint64_t);
                try {
                    CUDACHECK(cudaMalloc(&gin_seq_buf_, seq_bytes));
                    gin_req_buf_ = gin_seq_buf_ + req_offset_u64;
                    CUDACHECK(cudaMemsetAsync(gin_seq_buf_, 0, seq_bytes, comm.launch.kstream.stream()));
                    CUDACHECK(cudaStreamSynchronize(comm.launch.kstream.stream()));
                } catch (...) {
                    if (gin_seq_buf_ != nullptr) {
                        cudaFree(gin_seq_buf_);
                        gin_seq_buf_ = nullptr;
                    }
                    gin_req_buf_ = nullptr;
                    use_gin_inter_ = false;
                    comm.Destroy();
                    throw;
                }
            }
        }
        if (!use_gin_inter_) {
            use_gin_inter_ = false;
            PPInterConfig cfg;
            cfg.my_rank = comm.topo.rank;
            cfg.num_ranks = comm.topo.num_ranks;
            cfg.nvl_local_ranks = comm.topo.nvl_local_ranks;
            cfg.inter_ring = inter_ring_;
            cfg.send_ring_depth = send_ring_depth_;
            cfg.slot_bytes = inter_slot_bytes_;
            cfg.inter_recv_base = inter_recv_base_;
            cfg.inter_send_base = inter_send_base_;
            try {
                auto setup = create_pp_ib_engine(comm, cfg);
                CUDACHECK(cudaStreamCreateWithFlags(&inter_recv_stream_, cudaStreamNonBlocking));
                inter_ib_transport_ = std::move(setup.transport);
                inter_ib_engine_ = std::move(setup.engine);
            } catch (...) {
                if (inter_recv_stream_ != nullptr) {
                    cudaStreamDestroy(inter_recv_stream_);
                    inter_recv_stream_ = nullptr;
                }
                inter_ib_engine_.reset();
                if (inter_ib_transport_) {
                    inter_ib_transport_->shutdown();
                    inter_ib_transport_.reset();
                }
                comm.Destroy();
                throw;
            }
        }
    }
    return rc;
}

int PPComm::ConnectIpc(pybind11::bytearray head_info) {
    return Connect(std::move(head_info));
}

int PPComm::ConnectNccl(pybind11::bytearray head_info) {
    return Connect(std::move(head_info));
}

void PPComm::Destroy() {
    if (comm.launch.last_launch_event.has_value()) {
        comm.launch.last_launch_event->host_wait();
        comm.launch.last_launch_event.reset();
        comm.launch.last_launch_stream = nullptr;
    }
    if (sm_executor_) {
        if (comm.transport.active) {
            CUDACHECK(cudaStreamSynchronize(comm.launch.kstream.stream()));
        }
        sm_executor_->destroy();
    }
    if (use_gin_inter_ && comm.transport.active && comm.transport.global_comm != nullptr) {
        NCCLCHECK(ncclAllReduce(
            nullptr, nullptr, 0, ncclFloat, ncclSum,
            comm.transport.global_comm, comm.launch.kstream.stream()));
        CUDACHECK(cudaStreamSynchronize(comm.launch.kstream.stream()));
    }
    if (gin_seq_buf_ != nullptr) {
        if (comm.transport.active) {
            CUDACHECK(cudaStreamSynchronize(comm.launch.kstream.stream()));
        }
        CUDACHECK(cudaFree(gin_seq_buf_));
        gin_seq_buf_ = nullptr;
        gin_req_buf_ = nullptr;
    }
    use_gin_inter_ = false;
    if (inter_ib_engine_ || inter_ib_transport_ || inter_recv_stream_ != nullptr) {
        if (comm.transport.active) {
            CUDACHECK(cudaStreamSynchronize(comm.launch.kstream.stream()));
            CUDACHECK(cudaStreamSynchronize(comm.launch.c1_stream.stream()));
            CUDACHECK(cudaStreamSynchronize(comm.launch.c2_stream.stream()));
            CUDACHECK(cudaStreamSynchronize(comm.launch.c3_stream.stream()));
            if (inter_recv_stream_ != nullptr) {
                CUDACHECK(cudaStreamSynchronize(inter_recv_stream_));
            }
        }
        if (inter_ib_engine_) {
            inter_ib_engine_->drain();
        }
        // Collective barrier before tearing down IB QPs/MRs so no peer has an
        // in-flight one-sided RDMA Write or Atomic FA targeting our memory.
        if (comm.transport.active && comm.transport.global_comm != nullptr) {
            NCCLCHECK(ncclAllReduce(
                nullptr, nullptr, 0, ncclFloat, ncclSum,
                comm.transport.global_comm, comm.launch.kstream.stream()));
            CUDACHECK(cudaStreamSynchronize(comm.launch.kstream.stream()));
        }
        if (inter_ib_engine_) {
            inter_ib_engine_->stop();
            inter_ib_engine_.reset();
        }
        if (inter_ib_transport_) {
            inter_ib_transport_->shutdown();
            inter_ib_transport_.reset();
        }
        if (inter_recv_stream_ != nullptr) {
            CUDACHECK(cudaStreamDestroy(inter_recv_stream_));
            inter_recv_stream_ = nullptr;
        }
    }
    comm.Destroy();
}

bool PPComm::is_p2p_peer(int peer_rank) const {
    if (peer_rank < 0 || peer_rank >= comm.topo.num_ranks) return false;
    return (peer_rank / comm.topo.nvl_local_ranks) == (comm.topo.rank / comm.topo.nvl_local_ranks);
}

std::string PPComm::inter_backend_name() const {
    if (use_gin_inter_) {
        return std::string("gin_onesided");
    }
    return inter_ib_engine_ ? std::string("ib_verbs_onesided") : std::string("none");
}

std::string PPComm::kernel_backend_name() const {
    if (num_sms_ == 0) {
        return "0sm";
    }
    return std::string(pace::jit::kernel_backend_name(
        pace::jit::resolve_kernel_backend(comm.launch.kernel_backend)));
}

size_t PPComm::intra_buffer_bytes() const {
    if (num_sms_ > 0) {
        return static_cast<size_t>(intra_ring_) *
               static_cast<size_t>(intra_active_sms_) * sub_slot_bytes_;
    }
    return static_cast<size_t>(intra_ring_) * slot_bytes_;
}

void* PPComm::peer_recv_slot_ptr(int dst_local, int src_local, uint64_t seq) const {
    HOST_ASSERT(dst_local >= 0 && dst_local < comm.topo.nvl_local_ranks);
    HOST_ASSERT(src_local >= 0 && src_local < comm.topo.nvl_local_ranks);
    HOST_ASSERT(seq > 0);
    const size_t slot = static_cast<size_t>((seq - 1) % static_cast<uint64_t>(intra_ring_));
    const size_t offset =
        (static_cast<size_t>(src_local) * static_cast<size_t>(intra_ring_) + slot) * slot_bytes_;
    return reinterpret_cast<uint8_t*>(comm.buffer.p2p_ptrs[dst_local]) + offset;
}

void* PPComm::inter_recv_slot_ptr(int dense_src, size_t slot) const {
    HOST_ASSERT(dense_src >= 0 && dense_src < num_inter_peers_);
    HOST_ASSERT(slot < static_cast<size_t>(inter_ring_));
    const size_t offset =
        inter_recv_base_ +
        (static_cast<size_t>(dense_src) * static_cast<size_t>(inter_ring_) + slot) * inter_slot_bytes_;
    return reinterpret_cast<uint8_t*>(comm.buffer.data_buffer) + offset;
}

void* PPComm::inter_send_slot_ptr(size_t local_slot) const {
    HOST_ASSERT(local_slot < static_cast<size_t>(send_ring_depth_));
    const size_t offset = inter_send_base_ + local_slot * inter_slot_bytes_;
    return reinterpret_cast<uint8_t*>(comm.buffer.data_buffer) + offset;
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

            if (seq > static_cast<uint64_t>(intra_ring_)) {
                emit_wait_value_64(stream, slot_ack_ptr(my_local, dst_local),
                                   seq - static_cast<uint64_t>(intra_ring_));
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

void PPComm::enqueue_inter_sends(const std::vector<P2POpDesc>& sends, cudaStream_t stream) {
    HOST_ASSERT(inter_ib_engine_ != nullptr);
    if (inter_ib_engine_->has_error()) {
        throw std::runtime_error(
            "[PACE PPComm] Inter-domain IB engine error: " + inter_ib_engine_->error_message());
    }

    const int nvl = comm.topo.nvl_local_ranks;
    const int my_rank = comm.topo.rank;
    std::vector<std::deque<PeerOpState>> queues(static_cast<size_t>(num_inter_peers_));
    std::vector<int> active_peers;

    for (const auto& op : sends) {
        if (op.nbytes == 0) continue;
        const int dense_dst = dense_inter_peer_idx(op.peer, my_rank, nvl);
        if (queues[static_cast<size_t>(dense_dst)].empty()) {
            active_peers.push_back(dense_dst);
        }
        queues[static_cast<size_t>(dense_dst)].push_back(
            {reinterpret_cast<uint8_t*>(op.ptr), op.nbytes});
    }
    std::sort(active_peers.begin(), active_peers.end());

    std::vector<PPInterTxDesc> tx_batch;
    tx_batch.reserve(static_cast<size_t>(send_ring_depth_));

    bool progress = true;
    while (progress) {
        progress = false;
        for (int dense_dst : active_peers) {
            auto& q = queues[static_cast<size_t>(dense_dst)];
            if (q.empty()) continue;
            progress = true;
            auto& cur = q.front();
            const size_t chunk = std::min<size_t>(cur.remaining, inter_slot_bytes_);
            const uint64_t send_seq = ++inter_send_seq_[static_cast<size_t>(dense_dst)];
            const size_t remote_slot =
                static_cast<size_t>((send_seq - 1) % static_cast<uint64_t>(inter_ring_));
            const uint64_t local_ticket = ++local_send_cursor_;
            const size_t local_slot =
                static_cast<size_t>((local_ticket - 1) % static_cast<uint64_t>(send_ring_depth_));
            const uint64_t stage_round =
                (local_ticket - 1) / static_cast<uint64_t>(send_ring_depth_) + 1;

            if (stage_round > 1) {
                emit_wait_value_64(
                    stream,
                    static_cast<CUdeviceptr>(inter_ib_engine_->dev_host_send_freed(local_slot)),
                    stage_round - 1);
            }
            CUDACHECK(cudaMemcpyAsync(
                inter_send_slot_ptr(local_slot), cur.ptr, chunk, cudaMemcpyDeviceToDevice, stream));
            emit_write_value_64(
                stream,
                static_cast<CUdeviceptr>(inter_ib_engine_->dev_gpu_send_staged(local_slot)),
                stage_round);

            const int dst_world = inter_peer_world_rank(dense_dst, my_rank, nvl);
            tx_batch.push_back(PPInterTxDesc{
                dst_world,
                dense_dst,
                remote_slot,
                send_seq,
                local_slot,
                stage_round,
                chunk,
            });
            if (tx_batch.size() >= static_cast<size_t>(send_ring_depth_)) {
                inter_ib_engine_->enqueue_tx_batch(tx_batch);
                tx_batch.clear();
            }

            cur.ptr += chunk;
            cur.remaining -= chunk;
            if (cur.remaining == 0) {
                q.pop_front();
            }
        }
    }

    if (!tx_batch.empty()) {
        inter_ib_engine_->enqueue_tx_batch(tx_batch);
    }
}

void PPComm::enqueue_inter_recvs(const std::vector<P2POpDesc>& recvs, cudaStream_t stream) {
    HOST_ASSERT(inter_ib_engine_ != nullptr);
    if (inter_ib_engine_->has_error()) {
        throw std::runtime_error(
            "[PACE PPComm] Inter-domain IB engine error: " + inter_ib_engine_->error_message());
    }

    const int nvl = comm.topo.nvl_local_ranks;
    const int my_rank = comm.topo.rank;
    std::vector<std::deque<PeerOpState>> queues(static_cast<size_t>(num_inter_peers_));
    std::vector<int> active_peers;

    for (const auto& op : recvs) {
        if (op.nbytes == 0) continue;
        const int dense_src = dense_inter_peer_idx(op.peer, my_rank, nvl);
        if (queues[static_cast<size_t>(dense_src)].empty()) {
            active_peers.push_back(dense_src);
        }
        queues[static_cast<size_t>(dense_src)].push_back(
            {reinterpret_cast<uint8_t*>(op.ptr), op.nbytes});
    }
    std::sort(active_peers.begin(), active_peers.end());

    bool progress = true;
    while (progress) {
        progress = false;
        for (int dense_src : active_peers) {
            auto& q = queues[static_cast<size_t>(dense_src)];
            if (q.empty()) continue;
            progress = true;
            auto& cur = q.front();
            const size_t chunk = std::min<size_t>(cur.remaining, inter_slot_bytes_);
            const uint64_t recv_seq = ++inter_recv_seq_[static_cast<size_t>(dense_src)];
            const size_t slot =
                static_cast<size_t>((recv_seq - 1) % static_cast<uint64_t>(inter_ring_));

            emit_wait_value_64(
                stream,
                static_cast<CUdeviceptr>(inter_ib_engine_->dev_host_recv_ready(dense_src)),
                recv_seq);
            CUDACHECK(cudaMemcpyAsync(
                cur.ptr, inter_recv_slot_ptr(dense_src, slot), chunk,
                cudaMemcpyDeviceToDevice, stream));
            emit_write_value_64(
                stream,
                static_cast<CUdeviceptr>(inter_ib_engine_->dev_gpu_recv_acked(dense_src)),
                recv_seq);

            cur.ptr += chunk;
            cur.remaining -= chunk;
            if (cur.remaining == 0) {
                q.pop_front();
            }
        }
    }

    inter_ib_engine_->notify_work();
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

    auto& intra_sends = scratch_intra_sends_;
    auto& intra_recvs = scratch_intra_recvs_;
    auto& inter_sends = scratch_inter_sends_;
    auto& inter_recvs = scratch_inter_recvs_;
    auto& self_sends = scratch_self_sends_;
    auto& self_recvs = scratch_self_recvs_;
    intra_sends.clear();
    intra_recvs.clear();
    inter_sends.clear();
    inter_recvs.clear();
    self_sends.clear();
    self_recvs.clear();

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
            inter_sends.push_back(desc);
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
            inter_recvs.push_back(desc);
        }
    }

    HOST_ASSERT(self_sends.size() == self_recvs.size());
    for (size_t i = 0; i < self_sends.size(); ++i) {
        HOST_ASSERT(self_sends[i].nbytes == self_recvs[i].nbytes);
    }

    auto user_stream = resolve_user_stream(stream_ptr);
    auto join_stream = comm.launch.kstream;

    const bool has_intra_sends = !intra_sends.empty();
    const bool has_intra_recvs = !intra_recvs.empty();
    const bool has_inter_sends = !inter_sends.empty();
    const bool has_inter_recvs = !inter_recvs.empty();
    const bool has_self = !self_sends.empty();

    if (num_sms_ > 0) {
        const bool has_sm_work =
            has_intra_sends || has_intra_recvs || has_inter_sends || has_inter_recvs;
        if (!has_self && !has_sm_work) {
            return EventHandle(user_stream);
        }
        const bool use_direct = direct_sync_stream_ && !async_op;
        auto launch_stream = use_direct ? user_stream : join_stream;
        if (!use_direct) {
            EventHandle entry_evt(user_stream);
            stream_wait(launch_stream, entry_evt);
        }
        comm.SerializeCrossStream(launch_stream);
        if (has_self) {
            for (size_t i = 0; i < self_sends.size(); ++i) {
                if (self_sends[i].nbytes > 0 && self_sends[i].ptr != self_recvs[i].ptr) {
                    CUDACHECK(cudaMemcpyAsync(
                        self_recvs[i].ptr,
                        self_sends[i].ptr,
                        self_sends[i].nbytes,
                        cudaMemcpyDeviceToDevice,
                        launch_stream.stream()));
                }
            }
        }
        if (has_sm_work) {
            HOST_ASSERT(sm_executor_ != nullptr);
            PPSmBatchInput sm_in{};
            sm_in.intra_sends = &intra_sends;
            sm_in.intra_recvs = &intra_recvs;
            sm_in.inter_sends = &inter_sends;
            sm_in.inter_recvs = &inter_recvs;
            sm_in.rank = comm.topo.rank;
            sm_in.nvl_local_ranks = comm.topo.nvl_local_ranks;
            sm_in.intra_ring = intra_ring_;
            sm_in.inter_ring = inter_ring_;
            sm_in.send_ring_depth = send_ring_depth_;
            sm_in.num_inter_peers = num_inter_peers_;
            sm_in.num_sms = num_sms_;
            sm_in.intra_active_sms = intra_active_sms_;
            sm_in.inter_gin_sms = inter_gin_sms_;
            sm_in.kernel_backend = comm.launch.kernel_backend;
            sm_in.use_gin_inter = use_gin_inter_;
            sm_in.gin_split_ctx = gin_split_ctx_;
            sm_in.gin_async_flush = gin_async_flush_;
            sm_in.gin_peer_ring = gin_peer_ring_;
            sm_in.gin_exit_flush = gin_exit_flush_;
            sm_in.gin_lead_chunk = gin_lead_chunk_;
            sm_in.gin_lead_kb = gin_lead_kb_;
            sm_in.gin_thread_stage_max_bytes = gin_thread_stage_max_bytes_;
            sm_in.tma_l2_staging = tma_l2_staging_;
            sm_in.tma_2w = tma_2w_;
            sm_in.use_kernel_cache = use_kernel_cache_;
            sm_in.gin_sharing_mode = gin_sharing_mode_;
            sm_in.tma_chunk_kb = tma_chunk_kb_;
            sm_in.slot_bytes = slot_bytes_;
            sm_in.inter_slot_bytes = inter_slot_bytes_;
            sm_in.sub_slot_bytes = sub_slot_bytes_;
            sm_in.inter_sub_slot_bytes = inter_sub_slot_bytes_;
            sm_in.inter_eff_sub_slot_bytes = inter_eff_sub_slot_bytes_;
            sm_in.buffer_bytes = comm.buffer.buffer_bytes;
            sm_in.sig_base_offset = sig_base_offset_;
            sm_in.inter_recv_base = inter_recv_base_;
            sm_in.inter_send_base = inter_send_base_;
            sm_in.data_buffer = comm.buffer.data_buffer;
            sm_in.signal_buffer = comm.buffer.signal_buffer;
            sm_in.dev_comm = comm.transport.dev_comm;
            sm_in.gin_win = comm.buffer.gin_win;
            sm_in.gin_seq_buf = gin_seq_buf_;
            sm_in.gin_req_buf = gin_req_buf_;
            sm_in.inter_send_seq = &inter_send_seq_;
            sm_in.inter_recv_seq = &inter_recv_seq_;
            sm_in.local_send_cursor = &local_send_cursor_;
            sm_in.inter_ib_engine = inter_ib_engine_.get();
            sm_executor_->launch_batch(sm_in, launch_stream);
        }
        comm.RecordLaunchStream(launch_stream);
        if (use_direct) {
            return *comm.launch.last_launch_event;
        }
        EventHandle done_evt(launch_stream);
        if (!async_op) {
            stream_wait(user_stream, done_evt);
        }
        return done_evt;
    }

    auto intra_send_stream = comm.launch.c1_stream;
    auto intra_recv_stream = comm.launch.c2_stream;
    auto inter_send_stream = comm.launch.c3_stream;

    EventHandle entry_evt(user_stream);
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
        stream_wait(intra_send_stream, entry_evt);
        enqueue_intra_sends(intra_sends, intra_send_stream.stream());
    }

    if (has_intra_recvs) {
        stream_wait(intra_recv_stream, entry_evt);
        enqueue_intra_recvs(intra_recvs, intra_recv_stream.stream());
    }

    if (has_inter_sends) {
        HOST_ASSERT(inter_ib_engine_ != nullptr);
        stream_wait(inter_send_stream, entry_evt);
        enqueue_inter_sends(inter_sends, inter_send_stream.stream());
    }

    std::optional<at::cuda::CUDAStream> inter_recv_ext;
    if (has_inter_recvs) {
        HOST_ASSERT(inter_ib_engine_ != nullptr && inter_recv_stream_ != nullptr);
        inter_recv_ext = at::cuda::getStreamFromExternal(
            inter_recv_stream_, static_cast<c10::DeviceIndex>(comm.topo.cuda_device_id));
        stream_wait(*inter_recv_ext, entry_evt);
        enqueue_inter_recvs(inter_recvs, inter_recv_stream_);
    }

    if (!has_self && !has_intra_sends && !has_intra_recvs &&
        !has_inter_sends && !has_inter_recvs) {
        return entry_evt;
    }

    if (has_intra_sends) {
        safe_stream_wait(join_stream, intra_send_stream);
    }
    if (has_intra_recvs) {
        safe_stream_wait(join_stream, intra_recv_stream);
    }
    if (has_inter_sends) {
        safe_stream_wait(join_stream, inter_send_stream);
    }
    if (has_inter_recvs) {
        safe_stream_wait(join_stream, *inter_recv_ext);
    }

    EventHandle done_evt(join_stream);
    if (!async_op) {
        stream_wait(user_stream, done_evt);
    }
    return done_evt;
}

}  // namespace pace
