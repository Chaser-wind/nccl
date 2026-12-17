// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "collective/pacecomm.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDADataType.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <nccl.h>
#include <torch/python.h>

// Track 1 provides trailing `uint32_t gin_sig_base = 0` parameters on AG/RS/SG
// launch & drain functions, `gin_sig_base` on PPSmBatchInput, `drain_rs_if_dirty`,
// `clear_rs_dirty`, and `pace_barrier_func` per `/tmp/pace-kda/pacecomm_contract.md`.
#include "collective/ag/ag_ring.cuh"
#include "collective/ag/ag_zero_sm.cuh"
#include "collective/rs/rs.cuh"
#include "collective/sg/sg.cuh"
#include "collective/sg/tensor_layout.hpp"
#include "device/configs.cuh"
#include "device/sync.cuh"
#include "runtime/ib_verbs_transport.hpp"
#include "util/error.hpp"
#include "util/math.hpp"

namespace pace {

namespace {

constexpr size_t kBarrierSigBytes = 64u * 1024u;
constexpr size_t kPpSlotUnitBytes = sizeof(int4) * 1024u;  // 16 KiB per unroll unit
constexpr size_t kPpSignalAlignBytes = 64u;

int parse_env_int_default(const char* name, int default_val) {
    if (const char* v = std::getenv(name); v != nullptr && v[0] != '\0') {
        return std::atoi(v);
    }
    return default_val;
}

int resolve_rs_int_env(const char* name, int default_val, int min_val, int max_val) {
    const char* env = std::getenv(name);
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        return default_val;
    }
    char* endp = nullptr;
    const long v = std::strtol(env, &endp, 10);
    if (endp == env || *endp != '\0') {
        return default_val;
    }
    if (v < min_val) return min_val;
    if (v > max_val) return max_val;
    return static_cast<int>(v);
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

bool resolve_pp_sm_opt() {
    return resolve_bool_env("PACE_PP_SM_OPT", true);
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
    bytes = (bytes / kPpSlotUnitBytes) * kPpSlotUnitBytes;
    return std::max<size_t>(kPpSlotUnitBytes, bytes);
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
    if (chunk_kb <= 0 || max_sub_slot <= kPpSlotUnitBytes) {
        return max_sub_slot;
    }
    size_t bytes = static_cast<size_t>(chunk_kb) * 1024u;
    bytes = (bytes / kPpSlotUnitBytes) * kPpSlotUnitBytes;
    if (bytes < kPpSlotUnitBytes) {
        bytes = kPpSlotUnitBytes;
    }
    return std::min<size_t>(bytes, max_sub_slot);
}

int resolve_pp_gin_sharing_mode(bool sm_opt, bool split_ctx, int nctx, int inter_gin_sms) {
    if (nctx < inter_gin_sms) {
        return 0;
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

struct PeerOpState {
    uint8_t* ptr = nullptr;
    size_t remaining = 0;
};

struct PacePinnedSigRing {
    static constexpr size_t kCap = 16384;
    uint64_t* buf = nullptr;
    std::atomic<uint64_t> cursor{0};

    PacePinnedSigRing() {
        CUDACHECK(cudaHostAlloc(reinterpret_cast<void**>(&buf), kCap * sizeof(uint64_t), 0u));
    }

    uint64_t* push(uint64_t value) {
        const uint64_t idx = cursor.fetch_add(1, std::memory_order_relaxed) & (kCap - 1);
        buf[idx] = value;
        return &buf[idx];
    }
};

uint64_t* alloc_pinned_sig_val(uint64_t value) {
    static PacePinnedSigRing ring;
    return ring.push(value);
}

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

int compute_initial_max_sms(
    uint32_t capabilities,
    const PaceAgConfig& ag_cfg,
    const PaceRsConfig& rs_cfg,
    const PaceSgConfig& sg_cfg,
    const PacePpConfig& pp_cfg) {
    int max_sms = 0;
    if ((capabilities & PACE_CAP_AG) != 0u) max_sms = std::max<int>(max_sms, std::max<int>(0, ag_cfg.num_sms));
    if ((capabilities & PACE_CAP_RS) != 0u) max_sms = std::max<int>(max_sms, std::max<int>(0, rs_cfg.num_sms));
    if ((capabilities & PACE_CAP_SG) != 0u) max_sms = std::max<int>(max_sms, std::max<int>(0, sg_cfg.num_sms));
    if ((capabilities & PACE_CAP_PP) != 0u) max_sms = std::max<int>(max_sms, std::max<int>(0, pp_cfg.num_sms));
    return max_sms;
}

bool compute_initial_marshals_args(uint32_t capabilities) {
    return (capabilities & (PACE_CAP_AG | PACE_CAP_RS | PACE_CAP_SG)) != 0u;
}

}  // namespace

PaceComm::PaceComm(
    int rank,
    int num_ranks,
    int num_local_ranks,
    uint32_t capabilities,
    std::vector<int> topo_key,
    PaceAgConfig ag_cfg,
    PaceRsConfig rs_cfg,
    PaceSgConfig sg_cfg,
    PacePpConfig pp_cfg,
    int p2p_domain_size,
    int device_id,
    size_t min_buffer_bytes)
    : comm(
          rank,
          num_ranks,
          num_local_ranks,
          /*unroll=*/16,
          /*nvl_ring=*/4,
          /*rdma_ring=*/4,
          compute_initial_max_sms(capabilities, ag_cfg, rs_cfg, sg_cfg, pp_cfg),
          std::move(topo_key),
          compute_initial_marshals_args(capabilities),
          /*kernel_backend=*/0,
          p2p_domain_size),
      capabilities_(capabilities),
      ag_cfg_(ag_cfg),
      rs_cfg_(rs_cfg),
      sg_cfg_(sg_cfg),
      pp_cfg_(pp_cfg),
      min_buffer_bytes_(min_buffer_bytes) {
    if (capabilities_ == PACE_CAP_NONE || (capabilities_ & ~static_cast<uint32_t>(PACE_CAP_ALL)) != 0u) {
        throw std::invalid_argument(
            "Invalid PaceComm capabilities bitmask=" + std::to_string(capabilities_) +
            "; must be a non-empty subset of PACE_CAP_ALL");
    }
    if ((has_cap(PACE_CAP_AG) && ag_cfg_.num_sms < 0) ||
        (has_cap(PACE_CAP_RS) && rs_cfg_.num_sms < 0) ||
        (has_cap(PACE_CAP_SG) && sg_cfg_.num_sms < 0) ||
        (has_cap(PACE_CAP_PP) && pp_cfg_.num_sms < 0)) {
        throw std::invalid_argument("Invalid negative num_sms in PaceComm capability config");
    }
    if (device_id >= 0) {
        comm.topo.cuda_device_id = device_id;
    }

    auto_barrier_before_pp_ = resolve_bool_env("PACE_COMM_AUTO_BARRIER_PP", false);

    if (has_cap(PACE_CAP_AG)) {
        ag_eff_unroll_ = ag_cfg_.unroll;
        const int r = (ag_cfg_.num_sms > 0)
            ? std::max<int>(2, std::max<int>(ag_cfg_.nvl_ring, ag_cfg_.rdma_ring))
            : std::max<int>(1, std::max<int>(ag_cfg_.nvl_ring, ag_cfg_.rdma_ring));
        ag_eff_nvl_ring_ = r;
        ag_eff_rdma_ring_ = r;
        ag_eff_num_sms_ = ag_cfg_.num_sms;
    }
    if (has_cap(PACE_CAP_RS)) {
        rs_eff_unroll_ = rs_cfg_.unroll;
        rs_eff_nvl_ring_ = rs_cfg_.nvl_ring;
        rs_eff_rdma_ring_ = rs_cfg_.rdma_ring;
        rs_eff_num_sms_ = rs_cfg_.num_sms;
    }
    if (has_cap(PACE_CAP_SG)) {
        sg_eff_unroll_ = sg_cfg_.unroll;
        sg_eff_nvl_ring_ = sg_cfg_.nvl_ring;
        sg_eff_rdma_ring_ = sg_cfg_.rdma_ring;
        sg_eff_num_sms_ = sg_cfg_.num_sms;
    }
    if (has_cap(PACE_CAP_PP)) {
        pp_num_sms_ = pp_cfg_.num_sms;
        pp_intra_ring_ = std::max<int>(1, pp_cfg_.nvl_ring);
        pp_inter_ring_ = std::max<int>(1, pp_cfg_.rdma_ring);
        pp_slot_bytes_ = kPpSlotUnitBytes * static_cast<size_t>(std::max<int>(1, pp_cfg_.unroll));
        if (pp_num_sms_ > 0) {
            pp_sm_executor_ = std::make_unique<PPSmExecutor>();
        }
    }

    const bool any_zero_sm_coll =
        (has_cap(PACE_CAP_AG) && ag_cfg_.num_sms == 0) ||
        (has_cap(PACE_CAP_SG) && sg_cfg_.num_sms == 0);
    if (any_zero_sm_coll) {
        zero_sm_mparam_ = static_cast<CUstreamBatchMemOpParams*>(
            std::malloc(sizeof(CUstreamBatchMemOpParams) * static_cast<size_t>(std::max<int>(num_ranks, 4))));
        HOST_ASSERT(zero_sm_mparam_ != nullptr);
    }

    // Configure NVLS multimem pre-Connect policy across AG and RS.
    const bool ag_wants_mm = has_cap(PACE_CAP_AG) && (ag_cfg_.num_sms > 0);
    const bool rs_wants_mm = has_cap(PACE_CAP_RS) && (rs_cfg_.num_sms > 0);
    comm.transport.request_multimem = ag_wants_mm || rs_wants_mm;

    const char* ag_mm_env = std::getenv("PACE_AG_MULTIMEM");
    const bool ag_mm_env_auto = (ag_mm_env == nullptr || ag_mm_env[0] == '\0'
                                 || std::strcmp(ag_mm_env, "auto") == 0 || std::strcmp(ag_mm_env, "AUTO") == 0);
    const bool ag_mm_env_off = (ag_mm_env != nullptr && (std::strcmp(ag_mm_env, "0") == 0
                                || std::strcmp(ag_mm_env, "false") == 0 || std::strcmp(ag_mm_env, "FALSE") == 0
                                || std::strcmp(ag_mm_env, "off") == 0 || std::strcmp(ag_mm_env, "OFF") == 0));
    const char* ag_nlr4_env = std::getenv("PACE_AG_NLR4_MM_AUTO");
    const bool ag_nlr4_mm_on = (ag_nlr4_env != nullptr && (std::strcmp(ag_nlr4_env, "1") == 0
                                || std::strcmp(ag_nlr4_env, "true") == 0 || std::strcmp(ag_nlr4_env, "TRUE") == 0
                                || std::strcmp(ag_nlr4_env, "on") == 0 || std::strcmp(ag_nlr4_env, "ON") == 0));
    const char* ag_mm_env_name =
        (ag_mm_env_auto && ag_nlr4_mm_on && ag_cfg_.num_sms > 0
         && num_ranks == num_local_ranks
         && num_ranks >= 4 && num_ranks < 8)
            ? "PACE_AG_NLR4_MM_AUTO"
            : "PACE_AG_MULTIMEM";

    const char* rs_mm_env = std::getenv("PACE_RS_MULTIMEM");
    const bool rs_mm_env_auto = (rs_mm_env == nullptr || rs_mm_env[0] == '\0'
                                 || std::strcmp(rs_mm_env, "auto") == 0 || std::strcmp(rs_mm_env, "AUTO") == 0);
    const bool rs_nlr4_mm_auto =
        (resolve_rs_int_env("PACE_RS_NLR4_MM_AUTO", 0, 0, 1) != 0);
    const bool rs_single_node_nlr4 =
        rs_wants_mm && (num_ranks == num_local_ranks) && (num_ranks >= 4) && (num_ranks < 8) &&
        (p2p_domain_size == 0 || p2p_domain_size == num_ranks);
    const char* rs_mm_env_name = "PACE_RS_MULTIMEM";
    if (rs_wants_mm && rs_mm_env_auto && rs_nlr4_mm_auto && rs_single_node_nlr4) {
        ::setenv("PACE_RS_INTERNAL_MM_ENABLE", "1", 1);
        rs_mm_env_name = "PACE_RS_INTERNAL_MM_ENABLE";
    }

    if (ag_wants_mm && rs_wants_mm) {
        comm.transport.multimem_env_name = ag_mm_env_name;
        comm.transport.multimem_env_name_alt = rs_mm_env_name;
    } else if (ag_wants_mm) {
        comm.transport.multimem_env_name = ag_mm_env_name;
    } else if (rs_wants_mm) {
        comm.transport.multimem_env_name = rs_mm_env_name;
    }

    // Configure 0-SM RDMA backend preference.
    const bool ag_is_0sm = has_cap(PACE_CAP_AG) && (ag_cfg_.num_sms == 0);
    const bool sg_is_0sm = has_cap(PACE_CAP_SG) && (sg_cfg_.num_sms == 0);
    if (ag_is_0sm && sg_is_0sm) {
        comm.transport.zero_sm_rdma_backend_req = ZeroSmRdmaBackend::GinCord;
    } else if (ag_is_0sm) {
        comm.transport.zero_sm_rdma_backend_req =
            static_cast<ZeroSmRdmaBackend>(ag_cfg_.zero_sm_rdma_backend);
    } else if (sg_is_0sm) {
        comm.transport.zero_sm_rdma_backend_req =
            static_cast<ZeroSmRdmaBackend>(sg_cfg_.zero_sm_rdma_backend);
    }

    comm.post_connect_fn = [this, ag_mm_env_auto, ag_mm_env_off, ag_nlr4_mm_on]() {
        const int nvl = comm.topo.nvl_local_ranks;
        const int world = comm.topo.num_ranks;
        HOST_ASSERT(nvl > 0);
        HOST_ASSERT(world >= nvl && (world % nvl == 0));
        const int num_nodes = world / nvl;

        ag_buffer_bytes_ = 0;
        rs_buffer_bytes_ = 0;
        sg_buffer_bytes_ = 0;
        pp_buffer_bytes_ = 0;

        uint32_t ag_gin_sigs = 0u;
        uint32_t rs_gin_sigs = 0u;
        uint32_t sg_gin_sigs = 0u;
        uint32_t pp_gin_sigs = 0u;

        uint32_t max_gin_qps = 0u;
        bool any_allow_shared_ctx = false;
        bool pp_wants_gin_full = false;
        bool pp_gin_is_optional = false;
        size_t scratch_bytes = 0u;

        comm.transport.host_cord_mode = ZeroSmHostCordMode::None;
        comm.transport.host_cord_slot_bytes = 0u;
        comm.transport.host_cord_ag_use_ring = true;

        // ---- 1. AG sizing (matches agcomm.cpp verbatim) ----
        if (has_cap(PACE_CAP_AG)) {
            const int num_sms = ag_cfg_.num_sms;
            const int eng = std::max<int>(1, num_sms);
            const int R = (num_sms > 0)
                ? std::max<int>(2, std::max<int>(ag_cfg_.nvl_ring, ag_cfg_.rdma_ring))
                : std::max<int>(1, std::max<int>(ag_cfg_.nvl_ring, ag_cfg_.rdma_ring));
            ag_eff_nvl_ring_ = R;
            ag_eff_rdma_ring_ = R;
            ag_eff_num_sms_ = num_sms;

            int eff_unroll = ag_cfg_.unroll;
            if (num_sms > 0 && nvl >= 4) {
                const char* mb_env = std::getenv("PACE_AG_MM_PER_SM_MB");
                const char* sr_env = std::getenv("PACE_AG_SIMPLE_RING");
                const bool sring_active = (num_nodes == 1)
                    && !(sr_env != nullptr && (std::strcmp(sr_env, "0") == 0
                         || std::strcmp(sr_env, "false") == 0 || std::strcmp(sr_env, "FALSE") == 0
                         || std::strcmp(sr_env, "off") == 0 || std::strcmp(sr_env, "OFF") == 0));
                const bool nlr4_nvls_active = (nvl >= 8)
                    || (!ag_mm_env_off && (!ag_mm_env_auto || ag_nlr4_mm_on));
                int per_sm_mb = (num_nodes == 1)
                    ? ((nlr4_nvls_active || sring_active) ? 4 : 0)
                    : ((nvl >= 8) ? 4 : 0);
                if (mb_env != nullptr && mb_env[0] != '\0'
                    && std::strcmp(mb_env, "auto") != 0 && std::strcmp(mb_env, "AUTO") != 0) {
                    char* end = nullptr;
                    const long v = std::strtol(mb_env, &end, 10);
                    if (end != mb_env && *end == '\0' && v >= 0 && v <= 64) {
                        per_sm_mb = static_cast<int>(v);
                    }
                }
                if (per_sm_mb > 0) {
                    const size_t min_nvl_recv_per_sm =
                        static_cast<size_t>(per_sm_mb) * 1024ull * 1024ull;
                    const size_t min_slot_bytes =
                        ceil_div<size_t>(min_nvl_recv_per_sm, static_cast<size_t>(R));
                    const int min_unroll = static_cast<int>(
                        ceil_div<size_t>(min_slot_bytes, sizeof(int4) * GIN_CTA_THREADS));
                    if (eff_unroll < min_unroll) {
                        eff_unroll = min_unroll;
                    }
                }
            }
            ag_eff_unroll_ = eff_unroll;
            const size_t slot_bytes = sizeof(int4) * GIN_CTA_THREADS * static_cast<size_t>(eff_unroll);

            if (num_sms == 0) {
                const size_t per_node = slot_bytes * static_cast<size_t>(R);
                ag_buffer_bytes_ = per_node * static_cast<size_t>(num_nodes);
                const bool sg_0sm_also = has_cap(PACE_CAP_SG) && (sg_cfg_.num_sms == 0);
                if (!sg_0sm_also && comm.launch.num_sms == 0) {
                    comm.transport.host_cord_mode = ZeroSmHostCordMode::AG;
                    comm.transport.host_cord_slot_bytes = slot_bytes;
                    comm.transport.host_cord_ag_use_ring = ag_cfg_.use_ring && (num_nodes > 1);
                    comm.launch.nvl_ring = R;
                    comm.launch.rdma_ring = R;
                }
                if (ag_cfg_.d2d_over_p2p) {
                    if (nvl > 1) {
                        scratch_bytes = std::max<size_t>(scratch_bytes, slot_bytes);
                    } else if (comm.topo.rank == 0) {
                        std::printf(
                            "[rank %d]: PaceComm AG disabling d2d_over_p2p because effective p2p_domain_size=%d (no local P2P peer)\n",
                            comm.topo.rank, nvl);
                    }
                }
            } else {
                const size_t nvl_recv_area = (num_nodes == 1 || nvl > 1)
                    ? slot_bytes * static_cast<size_t>(R)
                    : 0u;
                const size_t rdma_send_area = (num_nodes == 1)
                    ? 0u
                    : slot_bytes * static_cast<size_t>(R);
                const size_t rdma_recv_area = (num_nodes == 1)
                    ? 0u
                    : slot_bytes * static_cast<size_t>(R);
                ag_buffer_bytes_ = (nvl_recv_area + rdma_send_area + rdma_recv_area)
                    * static_cast<size_t>(eng);
            }

            if (num_nodes > 1) {
                if (num_sms == 0) {
                    ag_gin_sigs = static_cast<uint32_t>(2 * num_nodes);
                } else {
                    ag_gin_sigs = static_cast<uint32_t>(AG_RING_GIN_SIGS_PER_ENGINE * eng);
                    if (nvl == 1 && num_nodes <= AG_RDMA_DIRECT_MAX_NODES) {
                        ag_gin_sigs += static_cast<uint32_t>(2 * num_nodes * eng);
                    }
                }
                max_gin_qps = std::max<uint32_t>(
                    max_gin_qps, static_cast<uint32_t>(std::max<int>(GIN_QPS, num_sms)));
            }
        }

        // ---- 2. RS sizing (matches rscomm.cpp verbatim) ----
        if (has_cap(PACE_CAP_RS)) {
            const int num_sms = rs_cfg_.num_sms;
            rs_eff_num_sms_ = num_sms;
            int eff_nvl_ring = (nvl == 1) ? 0 : rs_cfg_.nvl_ring;
            int eff_rdma_ring = rs_cfg_.rdma_ring;
            if (num_nodes > 1 && eff_rdma_ring <= 0) {
                eff_rdma_ring = std::max<int>(rs_cfg_.nvl_ring, 4);
            }
            rs_eff_nvl_ring_ = eff_nvl_ring;
            rs_eff_rdma_ring_ = eff_rdma_ring;

            int eff_unroll = rs_cfg_.unroll;
            if (num_sms > 0 && num_nodes == 1 && nvl >= 4 && eff_nvl_ring > 0) {
                const char* per_sm_env = std::getenv("PACE_RS_MM_PER_SM_MB");
                const bool per_sm_explicit =
                    (per_sm_env != nullptr && per_sm_env[0] != '\0' &&
                     std::strcmp(per_sm_env, "auto") != 0 && std::strcmp(per_sm_env, "AUTO") != 0);
                const int target_per_sm_mb = resolve_rs_int_env("PACE_RS_MM_PER_SM_MB", 4, 0, 32);
                if (target_per_sm_mb > 0) {
                    const size_t wg_stride = rs_cfg_.use_wg ? static_cast<size_t>(kRSRingWarpGroups) : 1ULL;
                    const size_t unit_slot_bytes = sizeof(float4) * GIN_CTA_THREADS;
                    const size_t target_per_sm_bytes = static_cast<size_t>(target_per_sm_mb) * 1024ULL * 1024ULL;
                    const size_t denom = wg_stride * static_cast<size_t>(eff_nvl_ring) * unit_slot_bytes;
                    const int target_unroll = std::max<int>(
                        1, static_cast<int>(ceil_div<size_t>(target_per_sm_bytes, denom)));
                    if (per_sm_explicit) {
                        eff_unroll = target_unroll;
                    } else if (eff_unroll < target_unroll) {
                        eff_unroll = target_unroll;
                    }
                }
            }
            rs_eff_unroll_ = eff_unroll;

            const size_t slot_bytes =
                sizeof(float4) * GIN_CTA_THREADS * static_cast<size_t>(eff_unroll) *
                static_cast<size_t>(std::max<int>(num_sms, 1));
            rs_buffer_bytes_ =
                static_cast<size_t>(rs_cfg_.use_wg ? kRSRingWarpGroups : 1) * slot_bytes *
                (static_cast<size_t>(nvl == 1 ? 0 : 1) * static_cast<size_t>(eff_nvl_ring) +
                 static_cast<size_t>(num_nodes == 1 ? 0 : 2) * static_cast<size_t>(eff_rdma_ring));

            if (num_nodes > 1) {
                const uint32_t eff_sms_u32 = static_cast<uint32_t>(std::max<int>(1, num_sms));
                const uint32_t base_gin_sigs = (static_cast<uint32_t>(kRSRingWarpGroups) + 1u) * 2u * eff_sms_u32;
                const uint32_t rdma_ooo_sigs =
                    (nvl == 1 && num_nodes <= 16)
                        ? (static_cast<uint32_t>(num_nodes) * eff_sms_u32)
                        : 0u;
                const uint32_t rdma_dir_pipe_sigs =
                    (nvl == 1 && num_nodes <= 16)
                        ? (4u * eff_sms_u32)
                        : 0u;
                rs_gin_sigs = base_gin_sigs + rdma_ooo_sigs + rdma_dir_pipe_sigs;
                max_gin_qps = std::max<uint32_t>(max_gin_qps, static_cast<uint32_t>(std::max<int>(0, num_sms)));
            }
        }

        // ---- 3. SG sizing (matches sgcomm.cpp verbatim) ----
        if (has_cap(PACE_CAP_SG)) {
            const int tma_opt = parse_env_int_default("PACE_SG_TMA_OPT", 1);
            int eff_unroll = sg_cfg_.unroll;
            int eff_nvl_ring = sg_cfg_.nvl_ring;
            int eff_rdma_ring = sg_cfg_.rdma_ring;
            int eff_num_sms = sg_cfg_.num_sms;

            if (eff_num_sms > 0) {
                if (num_nodes == 1 && nvl > comm.topo.num_local_ranks && eff_num_sms <= 32) {
                    const int mnnvl_sms = parse_env_int_default("PACE_SG_MNNVL_SMS", -1);
                    if (mnnvl_sms > 0) {
                        eff_num_sms = mnnvl_sms;
                    } else if (mnnvl_sms < 0 && eff_num_sms == 16 && eff_unroll == 16 && eff_rdma_ring == 4) {
                        eff_num_sms = 32;
                    }
                    const int mnnvl_u = parse_env_int_default("PACE_SG_MNNVL_UNROLL", -1);
                    const int dt_slot_kb = parse_env_int_default("PACE_SG_DT_SLOT_KB", 0);
                    if (mnnvl_u > 0) {
                        eff_unroll = mnnvl_u;
                    } else if (dt_slot_kb > 0) {
                        const int need_u = std::min<int>(
                            64, std::max<int>(1, static_cast<int>(ceil_div<size_t>(static_cast<size_t>(dt_slot_kb), 16u))));
                        eff_unroll = std::max<int>(eff_unroll, need_u);
                    } else if (mnnvl_u < 0 && tma_opt != 0 && eff_unroll == 16 && nvl <= 36) {
                        eff_unroll = 32;
                    }
                    const int mnnvl_ring = parse_env_int_default(
                        "PACE_SG_DT_RING", parse_env_int_default("PACE_SG_MNNVL_RING", -1));
                    if (mnnvl_ring > 0) {
                        eff_nvl_ring = mnnvl_ring;
                        eff_rdma_ring = mnnvl_ring;
                    }
                } else if (num_nodes == 1 && nvl >= 2 && eff_num_sms <= 32) {
                    const int dt_slot_kb = parse_env_int_default("PACE_SG_DT_SLOT_KB", 0);
                    if (dt_slot_kb > 0) {
                        const int need_u = std::min<int>(
                            64, std::max<int>(1, static_cast<int>(ceil_div<size_t>(static_cast<size_t>(dt_slot_kb), 16u))));
                        eff_unroll = std::max<int>(eff_unroll, need_u);
                    }
                    const int dt_ring = parse_env_int_default("PACE_SG_DT_RING", -1);
                    if (dt_ring > 0) {
                        eff_nvl_ring = dt_ring;
                        eff_rdma_ring = dt_ring;
                    }
                } else if (num_nodes > 1 && nvl >= 2) {
                    const int ib_ring = parse_env_int_default("PACE_SG_IB_RING", -1);
                    if (ib_ring > 0) {
                        eff_nvl_ring = ib_ring;
                        eff_rdma_ring = ib_ring;
                    } else if (ib_ring < 0 && tma_opt != 0 && eff_rdma_ring == 4 && world <= 32) {
                        eff_nvl_ring = 4;
                        eff_rdma_ring = 4;
                    }
                    const int ib_u = parse_env_int_default("PACE_SG_IB_UNROLL", -1);
                    if (ib_u > 0) {
                        eff_unroll = ib_u;
                    } else if (ib_u < 0 && tma_opt != 0 && world <= 32) {
                        const int ib_large_u = parse_env_int_default("PACE_SG_IB_LARGE_UNROLL", 6);
                        const int target_alloc_u = (ib_large_u > 0) ? std::max<int>(4, ib_large_u) : 6;
                        if (eff_unroll == 16 || eff_unroll == 32) {
                            eff_unroll = target_alloc_u;
                        }
                    }
                } else if (num_nodes > 1 && nvl == 1) {
                    const int rdma_sms = parse_env_int_default("PACE_SG_RDMA_SMS", 0);
                    if (rdma_sms > 0) {
                        eff_num_sms = rdma_sms;
                    }
                    const int rdma_u = parse_env_int_default("PACE_SG_RDMA_UNROLL", 0);
                    const int rdma_put_kb = parse_env_int_default("PACE_SG_RDMA_PUT_KB", 0);
                    const int rdma_unsplit = parse_env_int_default("PACE_SG_RDMA_UNSPLIT", 0);
                    if (rdma_u > 0) {
                        eff_unroll = rdma_u;
                    } else if (rdma_put_kb > 0) {
                        const int put_u = std::min<int>(
                            64, std::max<int>(1, static_cast<int>(ceil_div<size_t>(static_cast<size_t>(rdma_put_kb), 16u))));
                        eff_unroll = std::max<int>(eff_unroll, put_u);
                    } else if (tma_opt != 0 && world <= 32 && eff_num_sms <= 32) {
                        const int rdma_adaptive = parse_env_int_default("PACE_SG_RDMA_ADAPTIVE_UNROLL", 1);
                        if (rdma_unsplit != 0 && rdma_adaptive != 0) {
                            const int rdma_large_u = parse_env_int_default("PACE_SG_RDMA_LARGE_UNROLL", 32);
                            if (rdma_large_u > eff_unroll) {
                                eff_unroll = rdma_large_u;
                            }
                        } else if (rdma_unsplit == 0) {
                            const int subslot_kb = parse_env_int_default("PACE_SG_RDMA_SUBSLOT_KB", 128);
                            const int need_u = std::min<int>(
                                16, std::max<int>(4, static_cast<int>(ceil_div<size_t>(static_cast<size_t>(subslot_kb), 16u))));
                            eff_unroll = need_u;
                        }
                    }
                    const int rdma_ring_ov = parse_env_int_default("PACE_SG_RDMA_RING", 0);
                    if (rdma_ring_ov > 0) {
                        eff_rdma_ring = rdma_ring_ov;
                    } else if (tma_opt != 0 && rdma_unsplit == 0 && world <= 32 && eff_num_sms <= 32) {
                        eff_rdma_ring = 8;
                    }
                }
            }

            sg_eff_unroll_ = eff_unroll;
            sg_eff_nvl_ring_ = eff_nvl_ring;
            sg_eff_rdma_ring_ = eff_rdma_ring;
            sg_eff_num_sms_ = eff_num_sms;

            const int R = std::max<int>(1, std::max<int>(eff_nvl_ring, eff_rdma_ring));
            if (sg_eff_nvl_ring_ == 0 && sg_eff_rdma_ring_ == 0) {
                sg_eff_rdma_ring_ = R;
            }
            const size_t slot_bytes =
                sizeof(float4) * GIN_CTA_THREADS * static_cast<size_t>(eff_unroll) *
                static_cast<size_t>(std::max<int>(eff_num_sms, 1));
            const size_t batch_slot_bytes = slot_bytes * static_cast<size_t>(nvl);
            const size_t send_area = batch_slot_bytes * static_cast<size_t>(R) * static_cast<size_t>(num_nodes);
            const size_t recv_area = (num_nodes == 1)
                ? 0u
                : batch_slot_bytes * static_cast<size_t>(R) * static_cast<size_t>(num_nodes);
            sg_buffer_bytes_ = send_area + recv_area;

            if (eff_num_sms == 0) {
                const bool ag_0sm_also = has_cap(PACE_CAP_AG) && (ag_cfg_.num_sms == 0);
                if (!ag_0sm_also && comm.launch.num_sms == 0) {
                    comm.transport.host_cord_mode = ZeroSmHostCordMode::SG;
                    comm.transport.host_cord_slot_bytes = slot_bytes;
                    comm.launch.nvl_ring = sg_eff_nvl_ring_;
                    comm.launch.rdma_ring = sg_eff_rdma_ring_;
                }
                if (sg_cfg_.d2d_over_p2p) {
                    if (nvl > 1) {
                        scratch_bytes = std::max<size_t>(scratch_bytes, slot_bytes);
                    } else if (comm.topo.rank == 0) {
                        std::printf(
                            "[rank %d]: PaceComm SG disabling d2d_over_p2p because effective p2p_domain_size=%d (no local P2P peer)\n",
                            comm.topo.rank, nvl);
                    }
                }
            }

            const bool want_split_ctx =
                (num_nodes > 1 && eff_num_sms > 0 &&
                 parse_env_int_default("PACE_SG_GIN_SPLIT_CTX", tma_opt ? 1 : 0) != 0);
            sg_split_ctx_override_ = want_split_ctx ? 1 : 0;
            sg_host_cache_.env.reload();

            if (num_nodes > 1) {
                sg_gin_sigs = static_cast<uint32_t>(num_nodes * 2 * std::max<int>(1, eff_num_sms));
                if (want_split_ctx) {
                    any_allow_shared_ctx = true;
                    max_gin_qps = std::max<uint32_t>(
                        max_gin_qps, static_cast<uint32_t>(std::max<int>(GIN_QPS, 2 * eff_num_sms)));
                } else {
                    if (eff_num_sms > 16) {
                        any_allow_shared_ctx = true;
                    }
                    max_gin_qps = std::max<uint32_t>(
                        max_gin_qps, static_cast<uint32_t>(std::max<int>(GIN_QPS, eff_num_sms)));
                }
            }

            const size_t nlr_sz = static_cast<size_t>(nvl);
            const size_t nn_sz = static_cast<size_t>(num_nodes);
            if (eff_num_sms > 0) {
                const size_t sms = static_cast<size_t>(eff_num_sms);
                const size_t p2p_bytes = align_up<size_t>(nlr_sz * sizeof(void*), 128u);
                const size_t sig_base_off = (p2p_bytes > 1024u) ? p2p_bytes : 1024u;
                const size_t sig_u64s =
                    2u * nlr_sz * sms + sms + 2u * sms * nn_sz * nlr_sz + 2u * sms * nn_sz;
                const size_t sig_used_bytes = sig_base_off + sig_u64s * sizeof(uint64_t);
                HOST_ASSERT(sig_used_bytes <= SIGNAL_BYTES);
            } else {
                const size_t sig_used_bytes =
                    nlr_sz * sizeof(void*) + (2u * nn_sz * nlr_sz + 2u * nn_sz) * sizeof(uint64_t);
                HOST_ASSERT(sig_used_bytes <= SIGNAL_BYTES);
            }
        }

        // ---- 4. PP sizing (matches ppcomm.cpp verbatim) ----
        if (has_cap(PACE_CAP_PP)) {
            pp_num_inter_peers_ = world - nvl;
            pp_inter_gin_sms_ = 0;
            pp_inter_slot_bytes_ = pp_slot_bytes_;
            pp_inter_sub_slot_bytes_ = 0u;
            pp_inter_eff_sub_slot_bytes_ = 0u;
            pp_use_gin_inter_ = false;
            pp_gin_split_ctx_ = false;

            const bool sm_opt = resolve_pp_sm_opt();
            const std::string req_backend =
                (pp_num_sms_ > 0 && pp_num_inter_peers_ > 0)
                    ? resolve_pp_sm_inter_backend()
                    : std::string("ib_verbs");
            pp_direct_sync_stream_ = resolve_bool_env("PACE_PP_DIRECT_STREAM", sm_opt);
            pp_gin_async_flush_ = resolve_bool_env("PACE_PP_GIN_ASYNC_FLUSH", false);
            pp_gin_peer_ring_ = resolve_bool_env("PACE_PP_GIN_PEER_RING", sm_opt && !pp_gin_async_flush_);
            pp_gin_exit_flush_ = resolve_bool_env("PACE_PP_GIN_EXIT_FLUSH", !pp_gin_peer_ring_);
            pp_gin_lead_chunk_ = resolve_pp_gin_lead_chunk(sm_opt);
            pp_gin_lead_kb_ = resolve_pp_gin_lead_kb(pp_gin_lead_chunk_);
            pp_gin_lead_chunk_ = (pp_gin_lead_kb_ > 0);
            pp_gin_thread_stage_max_bytes_ = resolve_pp_gin_thread_stage_max_bytes();
            pp_tma_l2_staging_ = resolve_bool_env("PACE_PP_TMA_L2_STAGING", sm_opt);
            pp_tma_2w_ = resolve_bool_env("PACE_PP_TMA_2W", false);
            pp_use_kernel_cache_ = resolve_bool_env("PACE_PP_KERNEL_CACHE", sm_opt);
            pp_tma_chunk_kb_ = resolve_pp_tma_chunk_kb(sm_opt);
            pp_gin_sharing_mode_ = 0;

            pp_inter_ring_ = std::max<int>(1, pp_cfg_.rdma_ring);
            if (pp_num_sms_ > 0 && pp_num_inter_peers_ > 0) {
                const int env_ring = resolve_nonneg_int_env("PACE_PP_GIN_RING", 0);
                if (env_ring > 0) {
                    pp_inter_ring_ = env_ring;
                } else if (sm_opt && req_backend != "ib_verbs") {
                    pp_inter_ring_ = std::min<int>(pp_inter_ring_, 4);
                }
            }
            pp_send_ring_depth_ = (pp_num_inter_peers_ > 0) ? std::max<int>(pp_inter_ring_ * 2, 16) : 0;
            if (pp_num_sms_ > 0 && pp_num_inter_peers_ > 0 && req_backend != "ib_verbs" &&
                pp_gin_peer_ring_ && !pp_gin_async_flush_) {
                constexpr int kMaxStaticPeerRingSlots = 64;
                const int static_slots = pp_num_inter_peers_ * pp_inter_ring_;
                if (static_slots <= kMaxStaticPeerRingSlots) {
                    pp_send_ring_depth_ = std::max<int>(pp_send_ring_depth_, static_slots);
                }
            }

            if (pp_num_sms_ > 0 && pp_num_inter_peers_ > 0 && req_backend != "ib_verbs") {
                const int req_gin_sms = resolve_pp_gin_sms(sm_opt);
                const bool want_split_ctx = resolve_bool_env("PACE_PP_GIN_SPLIT_CTX", sm_opt);
                const int env_ctx = resolve_nonneg_int_env("PACE_GIN_CTX_COUNT", 0);
                compute_pp_gin_layout(
                    pp_num_sms_,
                    req_gin_sms,
                    pp_num_inter_peers_,
                    pp_slot_bytes_,
                    pp_inter_gin_sms_,
                    pp_inter_sub_slot_bytes_,
                    want_split_ctx);
                if (pp_inter_gin_sms_ > 0) {
                    const bool can_split = want_split_ctx &&
                                           (env_ctx == 0 || env_ctx >= 2 * pp_inter_gin_sms_);
                    if (!can_split && want_split_ctx) {
                        compute_pp_gin_layout(
                            pp_num_sms_,
                            req_gin_sms,
                            pp_num_inter_peers_,
                            pp_slot_bytes_,
                            pp_inter_gin_sms_,
                            pp_inter_sub_slot_bytes_,
                            false);
                    }
                    if (pp_inter_gin_sms_ > 0) {
                        bool chunk_explicit = false;
                        const size_t target_sub =
                            resolve_pp_gin_chunk_target_bytes(sm_opt, chunk_explicit);
                        if (target_sub > 0u) {
                            const size_t want_slot = std::max<size_t>(
                                pp_slot_bytes_,
                                static_cast<size_t>(pp_inter_gin_sms_) * target_sub);
                            const size_t total_inter_slots =
                                static_cast<size_t>(pp_num_inter_peers_) *
                                    static_cast<size_t>(pp_inter_ring_) +
                                static_cast<size_t>(pp_send_ring_depth_);
                            constexpr size_t kDefaultMaxInterBufBytes = 1536ull << 20;
                            constexpr size_t kExplicitMaxInterBufBytes = 2560ull << 20;
                            const size_t mem_cap =
                                chunk_explicit ? kExplicitMaxInterBufBytes : kDefaultMaxInterBufBytes;
                            const size_t max_slot_by_mem = (total_inter_slots > 0u)
                                ? ((mem_cap / total_inter_slots) & ~size_t(kPpSlotUnitBytes - 1))
                                : pp_slot_bytes_;
                            pp_inter_slot_bytes_ = std::max<size_t>(
                                pp_slot_bytes_, std::min<size_t>(want_slot, max_slot_by_mem));
                            pp_inter_sub_slot_bytes_ =
                                (pp_inter_slot_bytes_ / static_cast<size_t>(pp_inter_gin_sms_)) & ~size_t(31);
                        }
                        pp_gin_split_ctx_ = can_split;
                        pp_inter_eff_sub_slot_bytes_ =
                            resolve_pp_gin_chunk_bytes(pp_inter_sub_slot_bytes_, sm_opt);
                        pp_wants_gin_full = true;
                        pp_gin_is_optional = (req_backend == "auto");
                        any_allow_shared_ctx = true;
                        max_gin_qps = std::max<uint32_t>(
                            max_gin_qps,
                            static_cast<uint32_t>(
                                pp_gin_split_ctx_ ? (2 * pp_inter_gin_sms_) : pp_inter_gin_sms_));
                        const size_t shared_sigs =
                            2u * static_cast<size_t>(pp_num_inter_peers_) * static_cast<size_t>(pp_inter_gin_sms_);
                        const bool need_shared_ctx_sigs =
                            (env_ctx > 0 && env_ctx < pp_inter_gin_sms_) || (shared_sigs <= 4096u);
                        pp_gin_sigs = static_cast<uint32_t>(
                            need_shared_ctx_sigs
                                ? shared_sigs
                                : (2u * static_cast<size_t>(pp_num_inter_peers_)));
                    }
                }
                if (pp_inter_gin_sms_ == 0 && req_backend == "gin") {
                    throw std::runtime_error(
                        "[PACE PaceComm] PACE_PP_SM_INTER_BACKEND=gin requested, but "
                        "num_inter_peers=" + std::to_string(pp_num_inter_peers_) +
                        " exceeds GIN signal budget");
                }
            }

            const size_t intra_bytes =
                static_cast<size_t>(nvl) * static_cast<size_t>(pp_intra_ring_) * pp_slot_bytes_;
            const size_t inter_recv_bytes =
                static_cast<size_t>(pp_num_inter_peers_) * static_cast<size_t>(pp_inter_ring_) * pp_inter_slot_bytes_;
            const size_t inter_send_bytes =
                static_cast<size_t>(pp_send_ring_depth_) * pp_inter_slot_bytes_;

            pp_inter_recv_base_ = intra_bytes;
            pp_inter_send_base_ = pp_inter_recv_base_ + inter_recv_bytes;
            pp_buffer_bytes_ = intra_bytes + inter_recv_bytes + inter_send_bytes;

            pp_sig_base_offset_ = align_up<size_t>(
                static_cast<size_t>(nvl) * sizeof(void*), kPpSignalAlignBytes);
            if (pp_num_sms_ > 0) {
                compute_pp_sm_layout(
                    pp_num_sms_,
                    nvl,
                    pp_slot_bytes_,
                    pp_sig_base_offset_,
                    SIGNAL_BYTES,
                    pp_intra_active_sms_,
                    pp_sub_slot_bytes_);
            } else {
                HOST_ASSERT(pp_sig_base_offset_ + 2u * static_cast<size_t>(nvl) * sizeof(uint64_t) <= SIGNAL_BYTES);
                pp_intra_active_sms_ = 0;
                pp_sub_slot_bytes_ = 0u;
            }

            pp_send_seq_.assign(static_cast<size_t>(nvl), 0u);
            pp_recv_seq_.assign(static_cast<size_t>(nvl), 0u);
            pp_inter_send_seq_.assign(static_cast<size_t>(pp_num_inter_peers_), 0u);
            pp_inter_recv_seq_.assign(static_cast<size_t>(pp_num_inter_peers_), 0u);
            pp_local_send_cursor_ = 0u;
        }

        // Update comm.launch.num_sms to max effective SMs across enabled capabilities
        // so commoncomm.cpp sizes GIN contexts generously.
        int max_eff_sms = 0;
        if (has_cap(PACE_CAP_AG)) max_eff_sms = std::max<int>(max_eff_sms, ag_eff_num_sms_);
        if (has_cap(PACE_CAP_RS)) max_eff_sms = std::max<int>(max_eff_sms, rs_eff_num_sms_);
        if (has_cap(PACE_CAP_SG)) max_eff_sms = std::max<int>(max_eff_sms, sg_eff_num_sms_);
        if (has_cap(PACE_CAP_PP)) max_eff_sms = std::max<int>(max_eff_sms, pp_num_sms_);
        comm.launch.num_sms = max_eff_sms;

        // ---- 5. Shared Data Buffer Reuse: max(min_buffer_bytes, max_c cap_bytes[c]) ----
        const size_t max_cap_bytes = std::max<size_t>({
            min_buffer_bytes_,
            ag_buffer_bytes_,
            rs_buffer_bytes_,
            sg_buffer_bytes_,
            pp_buffer_bytes_,
        });
        const size_t shared_bytes = (max_cap_bytes == 0u)
            ? static_cast<size_t>(4096u)
            : align_up<size_t>(max_cap_bytes, static_cast<size_t>(4096u));
        comm.buffer.buffer_bytes = shared_bytes;
        comm.buffer.scratch_bytes = scratch_bytes;

        // ---- 6. Disjoint Signal Arenas (4 MiB per enabled capability + 64 KiB barrier) ----
        ag_sig_offset_ = 0u;
        rs_sig_offset_ = 0u;
        sg_sig_offset_ = 0u;
        pp_sig_offset_ = 0u;
        barrier_sig_offset_ = 0u;
        comm.buffer.extra_p2p_header_offsets.clear();

        size_t sig_cursor = 0u;
        auto assign_sig_slot = [&](size_t& abs_offset_out) {
            abs_offset_out = shared_bytes + sig_cursor;
            if (sig_cursor > 0u) {
                comm.buffer.extra_p2p_header_offsets.push_back(sig_cursor);
            }
            sig_cursor += SIGNAL_BYTES;
        };
        if (has_cap(PACE_CAP_AG)) assign_sig_slot(ag_sig_offset_);
        if (has_cap(PACE_CAP_RS)) assign_sig_slot(rs_sig_offset_);
        if (has_cap(PACE_CAP_SG)) assign_sig_slot(sg_sig_offset_);
        if (has_cap(PACE_CAP_PP)) assign_sig_slot(pp_sig_offset_);

        barrier_sig_offset_ = shared_bytes + sig_cursor;
        if (sig_cursor > 0u) {
            comm.buffer.extra_p2p_header_offsets.push_back(sig_cursor);
        }
        sig_cursor += kBarrierSigBytes;
        comm.buffer.signal_arena_bytes = sig_cursor;

        // ---- 7. Disjoint GIN Signal Ranges on One Shared ncclDevComm ----
        ag_gin_sig_base_ = 0u;
        rs_gin_sig_base_ = 0u;
        sg_gin_sig_base_ = 0u;
        pp_gin_sig_base_ = 0u;
        barrier_gin_sig_base_ = 0u;
        ag_arrival_sig_base_ = 0;
        rs_arrival_sig_base_ = 0;

        uint32_t next_sig = 0u;
        if (has_cap(PACE_CAP_AG) && num_nodes > 1 && ag_gin_sigs > 0u) {
            ag_gin_sig_base_ = next_sig;
            next_sig += ag_gin_sigs;
#ifdef PACE_ARRIVAL_DEBUG
            ag_arrival_sig_base_ = static_cast<int>(next_sig);
            next_sig += static_cast<uint32_t>(world);
#else
            ag_arrival_sig_base_ = 0;
#endif
        }
        if (has_cap(PACE_CAP_RS) && num_nodes > 1 && rs_gin_sigs > 0u) {
            rs_gin_sig_base_ = next_sig;
            next_sig += rs_gin_sigs;
#ifdef PACE_ARRIVAL_DEBUG
            rs_arrival_sig_base_ = static_cast<int>(next_sig);
            next_sig += static_cast<uint32_t>(world);
#else
            rs_arrival_sig_base_ = 0;
#endif
        }
        if (has_cap(PACE_CAP_SG) && num_nodes > 1 && sg_gin_sigs > 0u) {
            sg_gin_sig_base_ = next_sig;
            next_sig += sg_gin_sigs;
        }
        if (has_cap(PACE_CAP_PP) && num_nodes > 1 && pp_gin_sigs > 0u) {
            pp_gin_sig_base_ = next_sig;
            next_sig += pp_gin_sigs;
        }
        if (num_nodes > 1 && next_sig > 0u) {
            barrier_gin_sig_base_ = next_sig;
            next_sig += 2u;
        }

        const bool has_non_pp_gin = (ag_gin_sigs > 0u) || (rs_gin_sigs > 0u) || (sg_gin_sigs > 0u);
        comm.transport.gin_sigs = next_sig;
        comm.transport.gin_qps = (next_sig > 0u) ? max_gin_qps : 0u;
        comm.transport.gin_allow_shared_ctx = any_allow_shared_ctx;
        comm.transport.gin_connection_full = pp_wants_gin_full;
        comm.transport.gin_full_optional = pp_wants_gin_full && pp_gin_is_optional && has_non_pp_gin;
        comm.transport.gin_optional = pp_wants_gin_full && pp_gin_is_optional && !has_non_pp_gin;
    };
}

PaceComm::~PaceComm() {
    Destroy();
    if (zero_sm_mparam_ != nullptr) {
        std::free(zero_sm_mparam_);
        zero_sm_mparam_ = nullptr;
    }
}

pybind11::bytearray PaceComm::GenHeadInfo() {
    return comm.GenHeadInfo();
}

std::tuple<int64_t, int64_t, int64_t> PaceComm::GetStream() const {
    return comm.GetStream();
}

size_t PaceComm::GetSharedMemoryBytes() const {
    return comm.GetSharedMemoryBytes();
}

int PaceComm::Connect(pybind11::bytearray head_info) {
    const int rc = comm.Connect(std::move(head_info));

    if (has_cap(PACE_CAP_PP) && pp_num_inter_peers_ > 0) {
        if (pp_num_sms_ > 0 && pp_inter_gin_sms_ > 0 &&
            comm.transport.gin_active && comm.transport.gin_connection_full_granted) {
            const int nctx = static_cast<int>(comm.transport.dev_comm.ginContextCount);
            const uint32_t total_dev_sigs =
                static_cast<uint32_t>(std::max<int>(0, comm.transport.dev_comm.ginSignalCount));
            const size_t avail_pp_sigs =
                (total_dev_sigs > pp_gin_sig_base_)
                    ? static_cast<size_t>(total_dev_sigs - pp_gin_sig_base_)
                    : 0u;
            const bool shared_sigs_ok =
                (nctx >= pp_inter_gin_sms_) ||
                (avail_pp_sigs >=
                 2u * static_cast<size_t>(pp_num_inter_peers_) * static_cast<size_t>(pp_inter_gin_sms_));
            if (shared_sigs_ok) {
                pp_use_gin_inter_ = true;
                if (pp_gin_split_ctx_ && nctx < 2 * pp_inter_gin_sms_) {
                    pp_gin_split_ctx_ = false;
                }
                pp_gin_sharing_mode_ = resolve_pp_gin_sharing_mode(
                    resolve_pp_sm_opt(), pp_gin_split_ctx_, nctx, pp_inter_gin_sms_);
                const size_t seq_entries =
                    static_cast<size_t>(pp_inter_gin_sms_) * static_cast<size_t>(pp_num_inter_peers_) * 2u +
                    static_cast<size_t>(pp_inter_gin_sms_);
                const size_t req_offset_u64 = (seq_entries + 1u) & ~size_t(1u);
                const size_t req_entries_u64 =
                    static_cast<size_t>(pp_inter_gin_sms_) * static_cast<size_t>(pp_send_ring_depth_) * 2u;
                const size_t seq_bytes = (req_offset_u64 + req_entries_u64) * sizeof(uint64_t);
                try {
                    CUDACHECK(cudaMalloc(&pp_gin_seq_buf_, seq_bytes));
                    pp_gin_req_buf_ = pp_gin_seq_buf_ + req_offset_u64;
                    CUDACHECK(cudaMemsetAsync(pp_gin_seq_buf_, 0, seq_bytes, comm.launch.kstream.stream()));
                    CUDACHECK(cudaStreamSynchronize(comm.launch.kstream.stream()));
                } catch (...) {
                    if (pp_gin_seq_buf_ != nullptr) {
                        cudaFree(pp_gin_seq_buf_);
                        pp_gin_seq_buf_ = nullptr;
                    }
                    pp_gin_req_buf_ = nullptr;
                    pp_use_gin_inter_ = false;
                    comm.Destroy();
                    throw;
                }
            }
        }
        if (!pp_use_gin_inter_) {
            PPInterConfig cfg;
            cfg.my_rank = comm.topo.rank;
            cfg.num_ranks = comm.topo.num_ranks;
            cfg.nvl_local_ranks = comm.topo.nvl_local_ranks;
            cfg.inter_ring = pp_inter_ring_;
            cfg.send_ring_depth = pp_send_ring_depth_;
            cfg.slot_bytes = pp_inter_slot_bytes_;
            cfg.inter_recv_base = pp_inter_recv_base_;
            cfg.inter_send_base = pp_inter_send_base_;
            try {
                auto setup = create_pp_ib_engine(comm, cfg);
                CUDACHECK(cudaStreamCreateWithFlags(&pp_inter_recv_stream_, cudaStreamNonBlocking));
                pp_inter_ib_transport_ = std::move(setup.transport);
                pp_inter_ib_engine_ = std::move(setup.engine);
            } catch (...) {
                if (pp_inter_recv_stream_ != nullptr) {
                    cudaStreamDestroy(pp_inter_recv_stream_);
                    pp_inter_recv_stream_ = nullptr;
                }
                pp_inter_ib_engine_.reset();
                if (pp_inter_ib_transport_) {
                    pp_inter_ib_transport_->shutdown();
                    pp_inter_ib_transport_.reset();
                }
                comm.Destroy();
                throw;
            }
        }
    }

    return rc;
}

void PaceComm::Destroy() {
    std::lock_guard<std::mutex> guard(lock_);

    if (has_cap(PACE_CAP_AG)) {
        clear_ag_zero_sm_graph_cache();
        if (comm.transport.active &&
            comm.topo.n_lsa_teams == 1 &&
            comm.topo.nvl_local_ranks >= 2 &&
            ag_eff_num_sms_ > 0 &&
            comm.buffer.data_buffer != nullptr &&
            ag_signal_buffer() != nullptr) {
            comm.SerializeCrossStream(comm.launch.kstream);
            if (drain_ag_sring_if_dirty(
                    comm.buffer.data_buffer,
                    ag_signal_buffer(),
                    comm.topo.rank,
                    comm.topo.nvl_local_ranks,
                    ag_eff_num_sms_,
                    comm.topo.cuda_device_id,
                    comm.launch.kstream.stream())) {
                (void)cudaStreamSynchronize(comm.launch.kstream.stream());
            }
        }
        clear_ag_sring_dirty(ag_signal_buffer());
    }

    if (has_cap(PACE_CAP_RS)) {
        if (comm.transport.active &&
            rs_eff_num_sms_ > 0 &&
            comm.buffer.data_buffer != nullptr &&
            rs_signal_buffer() != nullptr) {
            comm.SerializeCrossStream(comm.launch.kstream);
            if (drain_rs_if_dirty(
                    comm.buffer.data_buffer,
                    reinterpret_cast<int*>(rs_signal_buffer()),
                    rs_round_n_,
                    comm.topo.rank,
                    comm.topo.nvl_local_ranks,
                    comm.topo.num_ranks,
                    comm.transport.dev_comm,
                    comm.topo.cuda_device_id,
                    comm.launch.kstream.stream(),
                    rs_gin_sig_base_)) {
                (void)cudaStreamSynchronize(comm.launch.kstream.stream());
            }
        }
        clear_rs_dirty(rs_signal_buffer());
    }

    if (has_cap(PACE_CAP_SG)) {
        if (sg_no_exit_ack_state_.dirty &&
            comm.transport.active &&
            sg_eff_num_sms_ > 0 &&
            comm.buffer.data_buffer != nullptr &&
            sg_signal_buffer() != nullptr) {
            auto drain_stream = comm.launch.kstream;
            comm.SerializeCrossStream(drain_stream);
            scattergather_drain_ack_func(
                comm.buffer.data_buffer,
                sg_signal_buffer(),
                comm.topo.rank,
                comm.topo.nvl_local_ranks,
                comm.topo.num_ranks,
                comm.transport.dev_comm,
                sg_eff_num_sms_,
                drain_stream.stream(),
                sg_split_ctx_override_,
                sg_gin_sig_base_);
            (void)cudaStreamSynchronize(drain_stream.stream());
            sg_no_exit_ack_state_.dirty = false;
            sg_no_exit_ack_state_.last_mode = SgKernelMode::kNone;
            sg_no_exit_ack_state_.last_layout_tag = 0;
        }
        clear_sg_zero_sm_graph_cache();
    }

    if (has_cap(PACE_CAP_PP)) {
        if (comm.launch.last_launch_event.has_value()) {
            comm.launch.last_launch_event->host_wait();
            comm.launch.last_launch_event.reset();
            comm.launch.last_launch_stream = nullptr;
        }
        if (pp_sm_executor_) {
            if (comm.transport.active) {
                CUDACHECK(cudaStreamSynchronize(comm.launch.kstream.stream()));
            }
            pp_sm_executor_->destroy();
        }
        if (pp_use_gin_inter_ && comm.transport.active && comm.transport.global_comm != nullptr) {
            NCCLCHECK(ncclAllReduce(
                nullptr, nullptr, 0, ncclFloat, ncclSum,
                comm.transport.global_comm, comm.launch.kstream.stream()));
            CUDACHECK(cudaStreamSynchronize(comm.launch.kstream.stream()));
        }
        if (pp_gin_seq_buf_ != nullptr) {
            if (comm.transport.active) {
                CUDACHECK(cudaStreamSynchronize(comm.launch.kstream.stream()));
            }
            CUDACHECK(cudaFree(pp_gin_seq_buf_));
            pp_gin_seq_buf_ = nullptr;
            pp_gin_req_buf_ = nullptr;
        }
        pp_use_gin_inter_ = false;
        if (pp_inter_ib_engine_ || pp_inter_ib_transport_ || pp_inter_recv_stream_ != nullptr) {
            if (comm.transport.active) {
                CUDACHECK(cudaStreamSynchronize(comm.launch.kstream.stream()));
                CUDACHECK(cudaStreamSynchronize(comm.launch.c1_stream.stream()));
                CUDACHECK(cudaStreamSynchronize(comm.launch.c2_stream.stream()));
                CUDACHECK(cudaStreamSynchronize(comm.launch.c3_stream.stream()));
                if (pp_inter_recv_stream_ != nullptr) {
                    CUDACHECK(cudaStreamSynchronize(pp_inter_recv_stream_));
                }
            }
            if (pp_inter_ib_engine_) {
                pp_inter_ib_engine_->drain();
            }
            if (comm.transport.active && comm.transport.global_comm != nullptr) {
                NCCLCHECK(ncclAllReduce(
                    nullptr, nullptr, 0, ncclFloat, ncclSum,
                    comm.transport.global_comm, comm.launch.kstream.stream()));
                CUDACHECK(cudaStreamSynchronize(comm.launch.kstream.stream()));
            }
            if (pp_inter_ib_engine_) {
                pp_inter_ib_engine_->stop();
                pp_inter_ib_engine_.reset();
            }
            if (pp_inter_ib_transport_) {
                pp_inter_ib_transport_->shutdown();
                pp_inter_ib_transport_.reset();
            }
            if (pp_inter_recv_stream_ != nullptr) {
                CUDACHECK(cudaStreamDestroy(pp_inter_recv_stream_));
                pp_inter_recv_stream_ = nullptr;
            }
        }
    }

    comm.Destroy();
    active_cap_ = PACE_CAP_NONE;
    barrier_clean_ = false;
}

// ============================================================================
// Inspection
// ============================================================================

uint32_t PaceComm::capabilities() const { return capabilities_; }
bool PaceComm::has_cap(uint32_t cap_bit) const {
    return cap_bit != 0u && (capabilities_ & cap_bit) == cap_bit;
}
int PaceComm::p2p_domain_size() const { return comm.p2p_domain_size(); }
int PaceComm::num_p2p_domains() const { return comm.num_p2p_domains(); }
int PaceComm::nccl_lsa_team_size() const { return comm.nccl_lsa_team_size(); }
int PaceComm::gin_ctx_count() const { return comm.gin_ctx_count(); }
size_t PaceComm::shared_buffer_bytes() const { return comm.buffer.buffer_bytes; }
size_t PaceComm::signal_arena_bytes() const { return comm.buffer.signal_arena_bytes; }

size_t PaceComm::cap_buffer_bytes(uint32_t cap_bit) const {
    switch (cap_bit) {
        case PACE_CAP_AG: return ag_buffer_bytes_;
        case PACE_CAP_RS: return rs_buffer_bytes_;
        case PACE_CAP_SG: return sg_buffer_bytes_;
        case PACE_CAP_PP: return pp_buffer_bytes_;
        default: return 0u;
    }
}

uint32_t PaceComm::cap_gin_sig_base(uint32_t cap_bit) const {
    switch (cap_bit) {
        case PACE_CAP_AG: return ag_gin_sig_base_;
        case PACE_CAP_RS: return rs_gin_sig_base_;
        case PACE_CAP_SG: return sg_gin_sig_base_;
        case PACE_CAP_PP: return pp_gin_sig_base_;
        case PACE_CAP_NONE: return barrier_gin_sig_base_;
        default: return 0u;
    }
}

uint32_t PaceComm::total_gin_sigs() const { return comm.transport.gin_sigs; }
uint64_t PaceComm::barrier_count() const { return barrier_epoch_; }
uint32_t PaceComm::active_cap() const { return active_cap_; }
int PaceComm::ag_num_sms() const { return has_cap(PACE_CAP_AG) ? ag_eff_num_sms_ : 0; }
int PaceComm::rs_num_sms() const { return has_cap(PACE_CAP_RS) ? rs_eff_num_sms_ : 0; }
int PaceComm::sg_num_sms() const { return has_cap(PACE_CAP_SG) ? sg_eff_num_sms_ : 0; }
int PaceComm::pp_num_sms() const { return has_cap(PACE_CAP_PP) ? pp_num_sms_ : 0; }
int PaceComm::out_numel_alignment() const { return 4; }

bool PaceComm::is_p2p_peer(int peer_rank) const {
    if (peer_rank < 0 || peer_rank >= comm.topo.num_ranks) return false;
    return (peer_rank / comm.topo.nvl_local_ranks) == (comm.topo.rank / comm.topo.nvl_local_ranks);
}

std::string PaceComm::inter_backend_name() const {
    if (has_cap(PACE_CAP_PP)) {
        if (pp_use_gin_inter_) {
            return std::string("gin_onesided");
        }
        return pp_inter_ib_engine_ ? std::string("ib_verbs_onesided") : std::string("none");
    }
    if (comm.topo.n_lsa_teams <= 1) {
        return std::string("none");
    }
    if (comm.transport.gin_active) {
        return std::string("gin");
    }
    if (comm.transport.zero_sm_uses_ib_verbs) {
        return std::string("ib_verbs");
    }
    return std::string("none");
}

size_t PaceComm::pp_slot_bytes() const { return pp_slot_bytes_; }
int PaceComm::pp_ring_size() const { return pp_intra_ring_; }
int PaceComm::pp_inter_ring_size() const { return pp_inter_ring_; }

size_t PaceComm::pp_intra_buffer_bytes() const {
    if (!has_cap(PACE_CAP_PP)) return 0u;
    if (pp_num_sms_ > 0) {
        return static_cast<size_t>(pp_intra_ring_) *
               static_cast<size_t>(pp_intra_active_sms_) * pp_sub_slot_bytes_;
    }
    return static_cast<size_t>(pp_intra_ring_) * pp_slot_bytes_;
}

size_t PaceComm::pp_inter_buffer_bytes() const {
    if (!has_cap(PACE_CAP_PP) || pp_num_inter_peers_ <= 0) return 0u;
    if (pp_use_gin_inter_) {
        return static_cast<size_t>(pp_inter_ring_) *
               static_cast<size_t>(pp_inter_gin_sms_) * pp_inter_sub_slot_bytes_;
    }
    return static_cast<size_t>(pp_inter_ring_) *
           (pp_inter_slot_bytes_ > 0u ? pp_inter_slot_bytes_ : pp_slot_bytes_);
}

// ============================================================================
// Internal Signal Arena Helpers & Transition State Machine
// ============================================================================

void* PaceComm::ag_signal_buffer() const {
    if (comm.buffer.data_buffer == nullptr || !has_cap(PACE_CAP_AG)) return nullptr;
    return reinterpret_cast<uint8_t*>(comm.buffer.data_buffer) + ag_sig_offset_;
}

void* PaceComm::rs_signal_buffer() const {
    if (comm.buffer.data_buffer == nullptr || !has_cap(PACE_CAP_RS)) return nullptr;
    return reinterpret_cast<uint8_t*>(comm.buffer.data_buffer) + rs_sig_offset_;
}

void* PaceComm::sg_signal_buffer() const {
    if (comm.buffer.data_buffer == nullptr || !has_cap(PACE_CAP_SG)) return nullptr;
    return reinterpret_cast<uint8_t*>(comm.buffer.data_buffer) + sg_sig_offset_;
}

void* PaceComm::pp_signal_buffer() const {
    if (comm.buffer.data_buffer == nullptr || !has_cap(PACE_CAP_PP)) return nullptr;
    return reinterpret_cast<uint8_t*>(comm.buffer.data_buffer) + pp_sig_offset_;
}

void* PaceComm::barrier_signal_buffer() const {
    if (comm.buffer.data_buffer == nullptr) return nullptr;
    return reinterpret_cast<uint8_t*>(comm.buffer.data_buffer) + barrier_sig_offset_;
}

at::cuda::CUDAStream PaceComm::resolve_user_stream(uint64_t stream_ptr) const {
    if (stream_ptr != 0u) {
        return at::cuda::getStreamFromExternal(
            reinterpret_cast<cudaStream_t>(stream_ptr),
            static_cast<c10::DeviceIndex>(comm.topo.cuda_device_id));
    }
    return at::cuda::getCurrentCUDAStream();
}

void PaceComm::drain_active_cap(const at::cuda::CUDAStream& stream) {
    switch (active_cap_) {
        case PACE_CAP_AG:
            if (ag_eff_num_sms_ > 0 && comm.topo.n_lsa_teams == 1 && comm.topo.nvl_local_ranks >= 2 &&
                comm.buffer.data_buffer != nullptr && ag_signal_buffer() != nullptr) {
                drain_ag_sring_if_dirty(
                    comm.buffer.data_buffer,
                    ag_signal_buffer(),
                    comm.topo.rank,
                    comm.topo.nvl_local_ranks,
                    ag_eff_num_sms_,
                    comm.topo.cuda_device_id,
                    stream.stream());
            }
            break;
        case PACE_CAP_RS:
            if (rs_eff_num_sms_ > 0 && comm.buffer.data_buffer != nullptr && rs_signal_buffer() != nullptr) {
                drain_rs_if_dirty(
                    comm.buffer.data_buffer,
                    reinterpret_cast<int*>(rs_signal_buffer()),
                    rs_round_n_,
                    comm.topo.rank,
                    comm.topo.nvl_local_ranks,
                    comm.topo.num_ranks,
                    comm.transport.dev_comm,
                    comm.topo.cuda_device_id,
                    stream.stream(),
                    rs_gin_sig_base_);
            }
            break;
        case PACE_CAP_SG:
            if (sg_no_exit_ack_state_.dirty && sg_eff_num_sms_ > 0 &&
                comm.buffer.data_buffer != nullptr && sg_signal_buffer() != nullptr) {
                scattergather_drain_ack_func(
                    comm.buffer.data_buffer,
                    sg_signal_buffer(),
                    comm.topo.rank,
                    comm.topo.nvl_local_ranks,
                    comm.topo.num_ranks,
                    comm.transport.dev_comm,
                    sg_eff_num_sms_,
                    stream.stream(),
                    sg_split_ctx_override_,
                    sg_gin_sig_base_);
                sg_no_exit_ack_state_.dirty = false;
                sg_no_exit_ack_state_.last_mode = SgKernelMode::kNone;
                sg_no_exit_ack_state_.last_layout_tag = 0;
            }
            break;
        case PACE_CAP_PP:
            if (pp_inter_recv_stream_ != nullptr) {
                auto recv_ext = at::cuda::getStreamFromExternal(
                    pp_inter_recv_stream_,
                    static_cast<c10::DeviceIndex>(comm.topo.cuda_device_id));
                safe_stream_wait(stream, recv_ext);
            }
            if (pp_inter_ib_engine_ != nullptr) {
                CUDACHECK(cudaStreamSynchronize(stream.stream()));
                pp_inter_ib_engine_->drain();
            }
            break;
        default:
            break;
    }
}

void PaceComm::run_barrier_on_stream(const at::cuda::CUDAStream& stream) {
    comm.SerializeCrossStream(stream);
    drain_active_cap(stream);
    ++barrier_epoch_;
    pace_barrier_func(
        comm.buffer.data_buffer,
        barrier_signal_buffer(),
        comm.buffer.multimem_ptr,
        barrier_sig_offset_,
        barrier_epoch_,
        comm.topo.rank,
        comm.topo.nvl_local_ranks,
        comm.topo.num_ranks,
        comm.transport.gin_active,
        barrier_gin_sig_base_,
        comm.transport.dev_comm,
        comm.transport.global_comm,
        comm.topo.cuda_device_id,
        stream.stream());
    barrier_clean_ = true;
}

void PaceComm::transition_to(uint32_t next_cap, const at::cuda::CUDAStream& launch_stream) {
    if (active_cap_ != PACE_CAP_NONE && active_cap_ != next_cap) {
        if (!barrier_clean_) {
            run_barrier_on_stream(launch_stream);
        } else {
            comm.SerializeCrossStream(launch_stream);
        }
    } else {
        comm.SerializeCrossStream(launch_stream);
    }
    active_cap_ = next_cap;
    barrier_clean_ = false;
}

std::optional<EventHandle> PaceComm::Barrier(uint64_t stream_ptr, bool async_op) {
    std::lock_guard<std::mutex> guard(lock_);
    HOST_ASSERT(comm.transport.active);
    auto target_stream = resolve_user_stream(stream_ptr);
    run_barrier_on_stream(target_stream);
    comm.RecordLaunchStream(target_stream);
    if (async_op) {
        return EventHandle(target_stream);
    }
    return std::nullopt;
}

// ============================================================================
// AllGather
// ============================================================================

std::tuple<std::optional<torch::Tensor>, std::optional<EventHandle>> PaceComm::AllGather(
    const std::vector<torch::Tensor>& src,
    const std::optional<std::vector<torch::Tensor>>& output_tensors,
    std::optional<EventHandle>& previous_event,
    bool async,
    int input_dtype_mapping) {
    if (!has_cap(PACE_CAP_AG)) {
        throw std::runtime_error("PaceComm: AG capability was not enabled at initialization");
    }
    std::lock_guard<std::mutex> guard(lock_);
    HOST_ASSERT(comm.transport.active);

    const int num_tensors = static_cast<int>(src.size());
    std::optional<EventHandle> event;
    HOST_ASSERT(num_tensors <= kMaxArgs);

    int64_t total_out_numel = 0;
    uint64_t* args_data = comm.launch.args_host_buffer;
    for (int i = 0; i < num_tensors; ++i) {
        args_data[4 * i] = reinterpret_cast<uint64_t>(src[i].data_ptr());
        args_data[4 * i + 1] = static_cast<uint64_t>(
            src[i].numel() *
            (input_dtype_mapping == AGCOMM_INPUT_DTYPE_MAPPING_NONE
                 ? src[i].element_size()
                 : static_cast<int64_t>(sizeof(__nv_bfloat16))));
        total_out_numel += src[i].numel() * comm.topo.num_ranks;
    }

    auto compute_stream = at::cuda::getCurrentCUDAStream();
    auto launch_stream = !async ? compute_stream : comm.launch.kstream;
    if (launch_stream != compute_stream) {
        if (previous_event.has_value()) {
            stream_wait(launch_stream, previous_event.value());
        } else {
            stream_wait(launch_stream, compute_stream);
        }
    }
    transition_to(PACE_CAP_AG, launch_stream);

    std::optional<torch::Tensor> result = std::nullopt;
    if (output_tensors.has_value()) {
        const auto& out_tensors = output_tensors.value();
        HOST_ASSERT(static_cast<int>(out_tensors.size()) == num_tensors);
        for (int i = 0; i < num_tensors; ++i) {
            HOST_ASSERT(out_tensors[i].numel() == src[i].numel() * comm.topo.num_ranks);
            args_data[4 * i + 2] = reinterpret_cast<uint64_t>(out_tensors[i].data_ptr());
        }
    } else {
        bool uniform_dtype = true;
        for (int i = 1; i < num_tensors; ++i) {
            if (src[i].scalar_type() != src[0].scalar_type()) {
                uniform_dtype = false;
                break;
            }
        }
        if (uniform_dtype) {
            if (input_dtype_mapping == AGCOMM_INPUT_DTYPE_MAPPING_NONE) {
                result = torch::empty({total_out_numel}, dtype(src[0].scalar_type()).device(torch::kCUDA));
            } else {
                result = torch::empty({total_out_numel}, dtype(torch::kBFloat16).device(torch::kCUDA));
            }
            int64_t offset = 0;
            const int64_t out_elem_size = static_cast<int64_t>(result.value().element_size());
            for (int i = 0; i < num_tensors; ++i) {
                const int64_t tensor_out_numel = src[i].numel() * comm.topo.num_ranks;
                void* out_ptr = reinterpret_cast<void*>(
                    reinterpret_cast<uint8_t*>(result.value().data_ptr()) + offset * out_elem_size);
                args_data[4 * i + 2] = reinterpret_cast<uint64_t>(out_ptr);
                offset += tensor_out_numel;
            }
        } else {
            size_t total_out_bytes = 0u;
            std::vector<size_t> out_offsets(static_cast<size_t>(num_tensors));
            for (int i = 0; i < num_tensors; ++i) {
                out_offsets[static_cast<size_t>(i)] = total_out_bytes;
                total_out_bytes +=
                    static_cast<size_t>(src[i].numel()) *
                    static_cast<size_t>(comm.topo.num_ranks) *
                    static_cast<size_t>(src[i].element_size());
            }
            result = torch::empty(
                {static_cast<int64_t>(total_out_bytes)},
                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
            for (int i = 0; i < num_tensors; ++i) {
                void* out_ptr = reinterpret_cast<void*>(
                    reinterpret_cast<uint8_t*>(result.value().data_ptr()) + out_offsets[static_cast<size_t>(i)]);
                args_data[4 * i + 2] = reinterpret_cast<uint64_t>(out_ptr);
            }
        }
    }

    const int capture_round_n = ag_round_n_;
    ag_round_n_ += 1;
    if (ag_eff_num_sms_ == 0) {
        stream_wait(comm.launch.c1_stream, launch_stream);
        const bool eff_use_ring = ag_cfg_.use_ring && (comm.topo.nvl_local_ranks != comm.topo.num_ranks);
        void* peer_scratch = nullptr;
        if (comm.buffer.scratch_bytes != 0u && comm.topo.nvl_local_ranks > 1) {
            const int next = (comm.topo.rank + 1) % comm.topo.nvl_local_ranks;
            peer_scratch = static_cast<uint8_t*>(comm.buffer.p2p_ptrs[next]) +
                           comm.buffer.buffer_bytes + comm.buffer.signal_arena_bytes;
        }
        allgather_zero_sm_func(
            args_data,
            num_tensors,
            comm.buffer.gin_win,
            comm.buffer.data_buffer,
            ag_signal_buffer(),
            comm.buffer.p2p_ptrs,
            ag_eff_unroll_,
            ag_eff_nvl_ring_,
            ag_eff_rdma_ring_,
            ag_send_slots_,
            capture_round_n,
            comm.topo.rank,
            comm.topo.nvl_local_ranks,
            comm.topo.num_ranks,
            zero_sm_mparam_,
            comm.transport.dev_comm,
            launch_stream.stream(),
            comm.launch.c1_stream.stream(),
            eff_use_ring,
            ag_cfg_.use_graph,
            ag_cfg_.force_graph_capture,
            ag_cfg_.min_graph_nodes,
            peer_scratch,
            comm.transport.zero_sm_uses_ib_verbs ? comm.transport.host_cord.get() : nullptr,
            comm.launch.host_sync_stream,
            comm.launch.ack_relay_stream,
            comm.launch.c2_ack_relay_stream,
            ag_gin_sig_base_);
        stream_wait(launch_stream, comm.launch.c1_stream);
    } else {
        allgather_ring_func(
            args_data,
            comm.launch.args_gpu,
            num_tensors,
            comm.buffer.gin_win,
            comm.buffer.data_buffer,
            ag_signal_buffer(),
            ag_eff_unroll_,
            ag_eff_nvl_ring_,
            ag_eff_rdma_ring_,
            ag_send_slots_,
            capture_round_n,
            input_dtype_mapping,
            comm.topo.rank,
            comm.topo.nvl_local_ranks,
            comm.topo.num_ranks,
            comm.transport.dev_comm,
            ag_eff_num_sms_,
            launch_stream.stream(),
            ag_arrival_sig_base_,
            comm.topo.cuda_device_id,
            ag_cfg_.kernel_backend,
            comm.buffer.multimem_ptr,
            ag_sig_offset_,
            ag_gin_sig_base_);
    }

    comm.RecordLaunchStream(launch_stream);
    if (async) {
        event.emplace(launch_stream);
    } else if (launch_stream != compute_stream) {
        stream_wait(compute_stream, launch_stream);
    }
    return {std::move(result), event};
}

// ============================================================================
// ReduceScatter
// ============================================================================

std::tuple<torch::Tensor, std::optional<EventHandle>> PaceComm::ReduceScatter(
    const std::vector<torch::Tensor>& src,
    int red_op,
    float extra_mul,
    float extra_post_mul,
    int out_cast_type,
    std::optional<torch::Tensor>& output,
    std::optional<EventHandle>& previous_event,
    bool async) {
    if (!has_cap(PACE_CAP_RS)) {
        throw std::runtime_error("PaceComm: RS capability was not enabled at initialization");
    }
    std::lock_guard<std::mutex> guard(lock_);
    HOST_ASSERT(comm.transport.active);

    const int num_tensors = static_cast<int>(src.size());
    std::optional<EventHandle> event;

    const auto e_type = src[0].scalar_type();
    HOST_ASSERT(e_type == torch::kFloat32 || e_type == torch::kBFloat16);
    HOST_ASSERT(red_op == RS_RED_OP_AVG || red_op == RS_RED_OP_SUM);
    HOST_ASSERT(num_tensors <= kMaxArgs);
    const int64_t numel_align = out_numel_alignment();

    auto logical_chunks_and_elems = [&](const torch::Tensor& t) -> std::pair<uint64_t, uint64_t> {
        const uint64_t dim0 = static_cast<uint64_t>(t.size(0));
        const uint64_t total_numel = static_cast<uint64_t>(t.numel());
        const uint64_t nr = static_cast<uint64_t>(comm.topo.num_ranks);
        if (dim0 % nr == 0u) {
            return {nr, total_numel / nr};
        }
        return {dim0, total_numel / dim0};
    };

    const size_t ptr_align = (e_type == torch::kFloat32) ? sizeof(float4) : sizeof(float2);
    const uint64_t elem_align = 4ULL;
    std::vector<int> aligned_indices, nonaligned_indices;
    aligned_indices.reserve(static_cast<size_t>(num_tensors));
    nonaligned_indices.reserve(static_cast<size_t>(num_tensors));
    for (int i = 0; i < num_tensors; ++i) {
        HOST_ASSERT(src[i].scalar_type() == e_type);
        const uint64_t ptr = reinterpret_cast<uint64_t>(src[i].data_ptr());
        auto [chunks, chunk_elements] = logical_chunks_and_elems(src[i]);
        (void)chunks;
        const bool is_aligned = (ptr % ptr_align == 0u) && (chunk_elements % elem_align == 0u);
        if (is_aligned) {
            aligned_indices.push_back(i);
        } else {
            nonaligned_indices.push_back(i);
        }
    }
    const int n_aligned = static_cast<int>(aligned_indices.size());
    const int n_nonaligned = static_cast<int>(nonaligned_indices.size());

    uint64_t* args_data = comm.launch.args_host_buffer;
    int64_t aligned_out_numel = 0;
    int64_t total_out_numel = 0;
    int slot = 0;
    for (int idx : aligned_indices) {
        auto [chunks, chunk_elements] = logical_chunks_and_elems(src[idx]);
        args_data[4 * slot] = reinterpret_cast<uint64_t>(src[idx].data_ptr());
        args_data[4 * slot + 1] = chunks;
        args_data[4 * slot + 2] = chunk_elements;
        const int64_t out_numel =
            static_cast<int64_t>(ceil_div<uint64_t>(chunks, static_cast<uint64_t>(comm.topo.num_ranks))) *
            static_cast<int64_t>(chunk_elements);
        aligned_out_numel += align_up<int64_t>(out_numel, numel_align);
        slot++;
    }
    total_out_numel = aligned_out_numel;
    for (int idx : nonaligned_indices) {
        auto [chunks, chunk_elements] = logical_chunks_and_elems(src[idx]);
        args_data[4 * slot] = reinterpret_cast<uint64_t>(src[idx].data_ptr());
        args_data[4 * slot + 1] = chunks;
        args_data[4 * slot + 2] = chunk_elements;
        const int64_t out_numel =
            static_cast<int64_t>(ceil_div<uint64_t>(chunks, static_cast<uint64_t>(comm.topo.num_ranks))) *
            static_cast<int64_t>(chunk_elements);
        total_out_numel += align_up<int64_t>(out_numel, numel_align);
        slot++;
    }

    auto compute_stream = at::cuda::getCurrentCUDAStream();
    auto launch_stream = !async ? compute_stream : comm.launch.kstream;
    if (launch_stream != compute_stream) {
        if (previous_event.has_value()) {
            stream_wait(launch_stream, previous_event.value());
        } else {
            stream_wait(launch_stream, compute_stream);
        }
    }
    transition_to(PACE_CAP_RS, launch_stream);

    torch::Tensor result;
    const auto expected_out_dtype = (out_cast_type == RS_OUT_CAST_BF16) ? torch::kBFloat16 : torch::kFloat32;
    if (output.has_value()) {
        HOST_ASSERT(output->device().is_cuda() && output->is_contiguous());
        HOST_ASSERT(output->scalar_type() == expected_out_dtype);
        HOST_ASSERT(output->numel() == total_out_numel);
        result = *output;
    } else {
        result = torch::empty({total_out_numel}, dtype(expected_out_dtype).device(torch::kCUDA));
    }
    void* output_ptr = result.data_ptr();

    const int u64s = num_tensors * 4;
    comm.FillArgs(u64s);
    CUCHECK(cuStreamBatchMemOp(launch_stream, static_cast<unsigned int>(u64s), comm.launch.mparam, 0));

    const int dtype_ = (e_type == torch::kFloat32) ? RS_TYPE_FLOAT32 : RS_TYPE_BFLOAT16;
    const size_t aligned_out_bytes =
        static_cast<size_t>(aligned_out_numel) * static_cast<size_t>(result.element_size());
    void* nonaligned_output_ptr = static_cast<char*>(output_ptr) + aligned_out_bytes;

    int round_n_aligned = -1;
    int round_n_nonaligned = -1;
    if (n_aligned > 0) {
        round_n_aligned = rs_round_n_;
        rs_round_n_ += 1;
    }
    if (n_nonaligned > 0) {
        round_n_nonaligned = rs_round_n_;
        rs_round_n_ += 1;
    }

    if (n_aligned > 0) {
        reduce_scatter_func(
            dtype_,
            red_op,
            extra_mul,
            extra_post_mul,
            out_cast_type,
            rs_eff_unroll_,
            args_data,
            comm.launch.args_gpu,
            static_cast<size_t>(n_aligned),
            output_ptr,
            comm.buffer.gin_win,
            comm.buffer.data_buffer,
            reinterpret_cast<int*>(rs_signal_buffer()),
            rs_eff_nvl_ring_,
            rs_eff_rdma_ring_,
            round_n_aligned,
            rs_cfg_.use_wg,
            comm.topo.rank,
            comm.topo.nvl_local_ranks,
            comm.topo.num_ranks,
            comm.transport.dev_comm,
            rs_eff_num_sms_,
            launch_stream.stream(),
            rs_arrival_sig_base_,
            comm.topo.cuda_device_id,
            rs_cfg_.kernel_backend,
            comm.buffer.multimem_ptr,
            rs_sig_offset_,
            rs_gin_sig_base_);
    }
    if (n_nonaligned > 0) {
        reduce_scatter_func(
            dtype_,
            red_op,
            extra_mul,
            extra_post_mul,
            out_cast_type,
            rs_eff_unroll_,
            args_data + n_aligned * 4,
            comm.launch.args_gpu + n_aligned * 4,
            static_cast<size_t>(n_nonaligned),
            nonaligned_output_ptr,
            comm.buffer.gin_win,
            comm.buffer.data_buffer,
            reinterpret_cast<int*>(rs_signal_buffer()),
            rs_eff_nvl_ring_,
            rs_eff_rdma_ring_,
            round_n_nonaligned,
            rs_cfg_.use_wg,
            comm.topo.rank,
            comm.topo.nvl_local_ranks,
            comm.topo.num_ranks,
            comm.transport.dev_comm,
            rs_eff_num_sms_,
            launch_stream.stream(),
            rs_arrival_sig_base_,
            comm.topo.cuda_device_id,
            rs_cfg_.kernel_backend,
            comm.buffer.multimem_ptr,
            rs_sig_offset_,
            rs_gin_sig_base_);
    }

    comm.RecordLaunchStream(launch_stream);
    if (async) {
        event.emplace(launch_stream);
    } else if (launch_stream != compute_stream) {
        stream_wait(compute_stream, launch_stream);
    }
    return {result, event};
}

// ============================================================================
// ScatterGather
// ============================================================================

std::tuple<std::vector<torch::Tensor>, std::optional<EventHandle>> PaceComm::ScatterGather(
    const std::vector<torch::Tensor>& src,
    int scatter_dim,
    int gather_dim,
    std::optional<EventHandle>& previous_event,
    bool async,
    const std::optional<std::vector<torch::Tensor>>& out) {
    if (!has_cap(PACE_CAP_SG)) {
        throw std::runtime_error("PaceComm: SG capability was not enabled at initialization");
    }
    std::lock_guard<std::mutex> guard(lock_);
    HOST_ASSERT(comm.transport.active);

    if (src.empty() && scatter_dim == -1 && gather_dim == -1) {
        if (sg_no_exit_ack_state_.dirty && sg_eff_num_sms_ > 0 &&
            comm.buffer.data_buffer != nullptr && sg_signal_buffer() != nullptr) {
            auto drain_stream = comm.launch.kstream;
            comm.SerializeCrossStream(drain_stream);
            scattergather_drain_ack_func(
                comm.buffer.data_buffer,
                sg_signal_buffer(),
                comm.topo.rank,
                comm.topo.nvl_local_ranks,
                comm.topo.num_ranks,
                comm.transport.dev_comm,
                sg_eff_num_sms_,
                drain_stream.stream(),
                sg_split_ctx_override_,
                sg_gin_sig_base_);
            CUDACHECK(cudaStreamSynchronize(drain_stream.stream()));
            sg_no_exit_ack_state_.dirty = false;
            sg_no_exit_ack_state_.last_mode = SgKernelMode::kNone;
            sg_no_exit_ack_state_.last_layout_tag = 0;
        }
        return std::make_tuple(std::vector<torch::Tensor>{}, std::optional<EventHandle>{std::nullopt});
    }

    const int num_tensors = static_cast<int>(src.size());
    std::optional<EventHandle> event;
    std::vector<TensorLayout> layouts(static_cast<size_t>(num_tensors));
    std::vector<TensorLayout> rlayouts(static_cast<size_t>(num_tensors));
    HOST_ASSERT(num_tensors <= kMaxArgs);

    auto compute_stream = at::cuda::getCurrentCUDAStream();
    const bool use_kernel = (sg_eff_num_sms_ > 0);
    auto launch_stream = (use_kernel && !async && !previous_event.has_value())
        ? compute_stream
        : comm.launch.kstream;
    const int capture_round_n = sg_round_n_;
    sg_round_n_ += 1;

    if (launch_stream != compute_stream) {
        if (previous_event.has_value()) {
            stream_wait(launch_stream, previous_event.value());
        } else {
            stream_wait(launch_stream, compute_stream);
        }
    }
    transition_to(PACE_CAP_SG, launch_stream);

    std::vector<torch::Tensor> results(static_cast<size_t>(num_tensors));
    uint64_t* args_host = comm.launch.args_host_buffer;
    size_t size2 = 0u;
    size_t esize = 0u;
    if (out.has_value()) {
        HOST_ASSERT(static_cast<int>(out->size()) == num_tensors);
    }

    auto alloc_or_adopt = [&](int i, std::initializer_list<int64_t> out_shape) -> torch::Tensor {
        if (!out.has_value()) {
            return torch::empty(out_shape, dtype(src[i].scalar_type()).device(torch::kCUDA));
        }
        const torch::Tensor& o = (*out)[static_cast<size_t>(i)];
        HOST_ASSERT(o.device().is_cuda() && o.is_contiguous());
        HOST_ASSERT(o.scalar_type() == src[i].scalar_type());
        HOST_ASSERT(o.sizes() == torch::IntArrayRef(out_shape));
        HOST_ASSERT((reinterpret_cast<int64_t>(o.data_ptr()) % static_cast<int64_t>(sizeof(int4))) == 0);
        return o;
    };

    for (int i = 0; i < num_tensors; ++i) {
        HOST_ASSERT(src[i].dim() == 3);
        if (size2 == 0u) {
            size2 = static_cast<size_t>(src[i].size(2));
            esize = static_cast<size_t>(src[i].element_size());
            HOST_ASSERT((size2 * esize) % sizeof(float4) == 0u);
        } else {
            HOST_ASSERT(static_cast<size_t>(src[i].size(2)) == size2);
            HOST_ASSERT(static_cast<size_t>(src[i].element_size()) == esize);
        }
        HOST_ASSERT(src[i].stride(2) == 1);
        HOST_ASSERT(src[i].stride(1) >= 0 && (src[i].size(1) <= 1 || src[i].stride(1) > 0));
        HOST_ASSERT((static_cast<size_t>(src[i].stride(1)) * esize) % sizeof(float4) == 0u);
        HOST_ASSERT(src[i].stride(0) >= 0 && (src[i].size(0) <= 1 || src[i].stride(0) > 0));
        HOST_ASSERT((static_cast<size_t>(src[i].stride(0)) * esize) % sizeof(float4) == 0u);
        HOST_ASSERT((reinterpret_cast<uintptr_t>(src[i].data_ptr()) % sizeof(float4)) == 0u);

        if (sg_eff_num_sms_ == 0) {
            const bool zero_sm_strided_s_ok =
                (src[i].stride(1) == src[i].size(2)) &&
                (src[i].stride(0) >= src[i].size(1) * src[i].size(2));
            HOST_ASSERT(zero_sm_strided_s_ok);
        }

        std::vector<size_t> shape(4);
        if (scatter_dim == 0) {
            shape[0] = static_cast<size_t>(comm.topo.num_ranks);
            shape[1] = static_cast<size_t>(src[i].size(0) / comm.topo.num_ranks);
            shape[2] = static_cast<size_t>(src[i].size(1));
            shape[3] = static_cast<size_t>(src[i].size(2));
            results[static_cast<size_t>(i)] = alloc_or_adopt(
                i, {src[i].size(0) / comm.topo.num_ranks, src[i].size(1) * comm.topo.num_ranks, src[i].size(2)});
            rlayouts[static_cast<size_t>(i)] = TensorLayout(
                results[static_cast<size_t>(i)].data_ptr(),
                {static_cast<size_t>(src[i].size(0) / comm.topo.num_ranks),
                 static_cast<size_t>(comm.topo.num_ranks),
                 static_cast<size_t>(src[i].size(1)),
                 static_cast<size_t>(src[i].size(2))},
                static_cast<size_t>(results[static_cast<size_t>(i)].element_size()),
                gather_dim);
        } else {
            shape[0] = static_cast<size_t>(src[i].size(0));
            shape[1] = static_cast<size_t>(comm.topo.num_ranks);
            shape[2] = static_cast<size_t>(src[i].size(1) / comm.topo.num_ranks);
            shape[3] = static_cast<size_t>(src[i].size(2));
            results[static_cast<size_t>(i)] = alloc_or_adopt(
                i, {src[i].size(0) * comm.topo.num_ranks, src[i].size(1) / comm.topo.num_ranks, src[i].size(2)});
            rlayouts[static_cast<size_t>(i)] = TensorLayout(
                results[static_cast<size_t>(i)].data_ptr(),
                {static_cast<size_t>(comm.topo.num_ranks),
                 static_cast<size_t>(src[i].size(0)),
                 static_cast<size_t>(src[i].size(1) / comm.topo.num_ranks),
                 static_cast<size_t>(src[i].size(2))},
                static_cast<size_t>(results[static_cast<size_t>(i)].element_size()),
                gather_dim);
        }
        layouts[static_cast<size_t>(i)] = TensorLayout(
            src[i].data_ptr(), shape, static_cast<size_t>(src[i].element_size()), scatter_dim);
    }

    for (int i = 0; i < num_tensors; ++i) {
        const size_t idx = static_cast<size_t>(i);
        args_host[i * 8 + 0] = reinterpret_cast<uint64_t>(layouts[idx].get_base_ptr());
        args_host[i * 8 + 1] = static_cast<uint64_t>(layouts[idx].get_X());
        args_host[i * 8 + 2] = static_cast<uint64_t>(src[i].stride(0)) * static_cast<uint64_t>(esize);
        args_host[i * 8 + 3] = static_cast<uint64_t>(layouts[idx].get_Z());

        args_host[i * 8 + 4] = reinterpret_cast<uint64_t>(rlayouts[idx].get_base_ptr());
        args_host[i * 8 + 5] = static_cast<uint64_t>(rlayouts[idx].get_X());
        args_host[i * 8 + 6] = static_cast<uint64_t>(src[i].stride(1)) * static_cast<uint64_t>(esize);
        args_host[i * 8 + 7] = static_cast<uint64_t>(rlayouts[idx].get_Z());
    }

    uint64_t* args_dev = comm.launch.args_gpu;
    if (use_kernel) {
        const int u64s = num_tensors * 8;
        comm.FillArgs(u64s);
        CUCHECK(cuStreamBatchMemOp(launch_stream, static_cast<unsigned int>(u64s), comm.launch.mparam, 0));
        scattergather_kernel_func(
            args_host,
            args_dev,
            num_tensors,
            comm.buffer.gin_win,
            comm.buffer.data_buffer,
            sg_signal_buffer(),
            nullptr,
            sg_eff_unroll_,
            sg_eff_nvl_ring_,
            sg_eff_rdma_ring_,
            capture_round_n,
            comm.topo.rank,
            comm.topo.nvl_local_ranks,
            comm.topo.num_ranks,
            comm.transport.dev_comm,
            sg_eff_num_sms_,
            launch_stream.stream(),
            scatter_dim,
            sg_cfg_.kernel_backend,
            static_cast<uint64_t>(size2 * esize),
            sg_split_ctx_override_,
            &sg_no_exit_ack_state_,
            &sg_host_cache_,
            sg_gin_sig_base_);
    } else {
        void* peer_scratch = nullptr;
        if (comm.buffer.scratch_bytes != 0u && comm.topo.nvl_local_ranks > 1) {
            const int next = (comm.topo.rank + 1) % comm.topo.nvl_local_ranks;
            peer_scratch = static_cast<uint8_t*>(comm.buffer.p2p_ptrs[next]) +
                           comm.buffer.buffer_bytes + comm.buffer.signal_arena_bytes;
        }
        stream_wait(comm.launch.c1_stream, launch_stream);
        if (peer_scratch == nullptr) {
            stream_wait(comm.launch.c2_stream, launch_stream);
        }
        std::vector<uint64_t> src_row_strides(static_cast<size_t>(num_tensors));
        for (int i = 0; i < num_tensors; ++i) {
            src_row_strides[static_cast<size_t>(i)] =
                static_cast<uint64_t>(src[i].stride(0)) * static_cast<uint64_t>(esize);
        }
        scattergatherfunc(
            layouts,
            rlayouts,
            comm.buffer.gin_win,
            comm.buffer.data_buffer,
            sg_signal_buffer(),
            comm.buffer.p2p_ptrs,
            sg_eff_unroll_,
            sg_eff_nvl_ring_,
            sg_eff_rdma_ring_,
            sg_send_slots_,
            capture_round_n,
            comm.topo.rank,
            comm.topo.nvl_local_ranks,
            comm.topo.num_ranks,
            zero_sm_mparam_,
            comm.transport.dev_comm,
            sg_eff_num_sms_,
            launch_stream.stream(),
            comm.launch.c1_stream.stream(),
            comm.launch.c2_stream.stream(),
            src_row_strides,
            sg_cfg_.use_graph,
            sg_cfg_.force_graph_capture,
            sg_cfg_.min_graph_nodes,
            peer_scratch,
            comm.transport.zero_sm_uses_ib_verbs ? comm.transport.host_cord.get() : nullptr,
            comm.launch.host_sync_stream,
            comm.launch.c2_ack_relay_stream,
            sg_gin_sig_base_);
        stream_wait(launch_stream, comm.launch.c1_stream);
        if (peer_scratch == nullptr) {
            stream_wait(launch_stream, comm.launch.c2_stream);
        }
    }

    comm.RecordLaunchStream(launch_stream);
    if (async) {
        event.emplace(launch_stream);
    } else if (launch_stream != compute_stream) {
        stream_wait(compute_stream, launch_stream);
    }
    return {results, event};
}

// ============================================================================
// PP (Send / Recv / BatchIsendIrecv)
// ============================================================================

void* PaceComm::pp_peer_recv_slot_ptr(int dst_local, int src_local, uint64_t seq) const {
    HOST_ASSERT(dst_local >= 0 && dst_local < comm.topo.nvl_local_ranks);
    HOST_ASSERT(src_local >= 0 && src_local < comm.topo.nvl_local_ranks);
    HOST_ASSERT(seq > 0u);
    const size_t slot = static_cast<size_t>((seq - 1u) % static_cast<uint64_t>(pp_intra_ring_));
    const size_t offset =
        (static_cast<size_t>(src_local) * static_cast<size_t>(pp_intra_ring_) + slot) * pp_slot_bytes_;
    return reinterpret_cast<uint8_t*>(comm.buffer.p2p_ptrs[dst_local]) + offset;
}

void* PaceComm::pp_inter_recv_slot_ptr(int dense_src, size_t slot) const {
    HOST_ASSERT(dense_src >= 0 && dense_src < pp_num_inter_peers_);
    HOST_ASSERT(slot < static_cast<size_t>(pp_inter_ring_));
    const size_t offset =
        pp_inter_recv_base_ +
        (static_cast<size_t>(dense_src) * static_cast<size_t>(pp_inter_ring_) + slot) * pp_inter_slot_bytes_;
    return reinterpret_cast<uint8_t*>(comm.buffer.data_buffer) + offset;
}

void* PaceComm::pp_inter_send_slot_ptr(size_t local_slot) const {
    HOST_ASSERT(local_slot < static_cast<size_t>(pp_send_ring_depth_));
    const size_t offset = pp_inter_send_base_ + local_slot * pp_inter_slot_bytes_;
    return reinterpret_cast<uint8_t*>(comm.buffer.data_buffer) + offset;
}

uint64_t* PaceComm::pp_data_ready_ptr(int dst_local, int src_local) const {
    uint8_t* base = reinterpret_cast<uint8_t*>(comm.buffer.p2p_ptrs[dst_local]) +
                    pp_sig_offset_ + pp_sig_base_offset_;
    return reinterpret_cast<uint64_t*>(base) + src_local;
}

uint64_t* PaceComm::pp_slot_ack_ptr(int src_local, int dst_local) const {
    uint8_t* base = reinterpret_cast<uint8_t*>(comm.buffer.p2p_ptrs[src_local]) +
                    pp_sig_offset_ + pp_sig_base_offset_;
    return reinterpret_cast<uint64_t*>(base) + comm.topo.nvl_local_ranks + dst_local;
}

void PaceComm::pp_enqueue_intra_sends(const std::vector<P2POpDesc>& sends, cudaStream_t stream) {
    const int nvl = comm.topo.nvl_local_ranks;
    const int my_local = comm.topo.rank % nvl;
    std::vector<std::deque<PeerOpState>> queues(static_cast<size_t>(nvl));
    std::vector<int> active_peers;

    for (const auto& op : sends) {
        if (op.nbytes == 0u) continue;
        const int dst_local = op.peer % nvl;
        if (queues[static_cast<size_t>(dst_local)].empty()) {
            active_peers.push_back(dst_local);
        }
        queues[static_cast<size_t>(dst_local)].push_back({reinterpret_cast<uint8_t*>(op.ptr), op.nbytes});
    }
    std::sort(active_peers.begin(), active_peers.end());

    bool progress = true;
    while (progress) {
        progress = false;
        for (int dst_local : active_peers) {
            auto& q = queues[static_cast<size_t>(dst_local)];
            if (q.empty()) continue;
            progress = true;
            auto& cur = q.front();
            const size_t chunk = std::min<size_t>(cur.remaining, pp_slot_bytes_);
            const uint64_t seq = ++pp_send_seq_[static_cast<size_t>(dst_local)];

            if (seq > static_cast<uint64_t>(pp_intra_ring_)) {
                emit_wait_value_64(
                    stream,
                    pp_slot_ack_ptr(my_local, dst_local),
                    seq - static_cast<uint64_t>(pp_intra_ring_));
            }
            void* dst_slot = pp_peer_recv_slot_ptr(dst_local, my_local, seq);
            CUDACHECK(cudaMemcpyAsync(dst_slot, cur.ptr, chunk, cudaMemcpyDeviceToDevice, stream));
            emit_write_value_64(stream, pp_data_ready_ptr(dst_local, my_local), seq);

            cur.ptr += chunk;
            cur.remaining -= chunk;
            if (cur.remaining == 0u) {
                q.pop_front();
            }
        }
    }
}

void PaceComm::pp_enqueue_intra_recvs(const std::vector<P2POpDesc>& recvs, cudaStream_t stream) {
    const int nvl = comm.topo.nvl_local_ranks;
    const int my_local = comm.topo.rank % nvl;
    std::vector<std::deque<PeerOpState>> queues(static_cast<size_t>(nvl));
    std::vector<int> active_peers;

    for (const auto& op : recvs) {
        if (op.nbytes == 0u) continue;
        const int src_local = op.peer % nvl;
        if (queues[static_cast<size_t>(src_local)].empty()) {
            active_peers.push_back(src_local);
        }
        queues[static_cast<size_t>(src_local)].push_back({reinterpret_cast<uint8_t*>(op.ptr), op.nbytes});
    }
    std::sort(active_peers.begin(), active_peers.end());

    bool progress = true;
    while (progress) {
        progress = false;
        for (int src_local : active_peers) {
            auto& q = queues[static_cast<size_t>(src_local)];
            if (q.empty()) continue;
            progress = true;
            auto& cur = q.front();
            const size_t chunk = std::min<size_t>(cur.remaining, pp_slot_bytes_);
            const uint64_t seq = ++pp_recv_seq_[static_cast<size_t>(src_local)];

            emit_wait_value_64(stream, pp_data_ready_ptr(my_local, src_local), seq);
            void* src_slot = pp_peer_recv_slot_ptr(my_local, src_local, seq);
            CUDACHECK(cudaMemcpyAsync(cur.ptr, src_slot, chunk, cudaMemcpyDeviceToDevice, stream));
            emit_write_value_64(stream, pp_slot_ack_ptr(src_local, my_local), seq);

            cur.ptr += chunk;
            cur.remaining -= chunk;
            if (cur.remaining == 0u) {
                q.pop_front();
            }
        }
    }
}

void PaceComm::pp_enqueue_inter_sends(const std::vector<P2POpDesc>& sends, cudaStream_t stream) {
    HOST_ASSERT(pp_inter_ib_engine_ != nullptr);
    if (pp_inter_ib_engine_->has_error()) {
        throw std::runtime_error(
            "[PACE PaceComm] Inter-domain IB engine error: " + pp_inter_ib_engine_->error_message());
    }

    const int nvl = comm.topo.nvl_local_ranks;
    const int my_rank = comm.topo.rank;
    std::vector<std::deque<PeerOpState>> queues(static_cast<size_t>(pp_num_inter_peers_));
    std::vector<int> active_peers;

    for (const auto& op : sends) {
        if (op.nbytes == 0u) continue;
        const int dense_dst = dense_inter_peer_idx(op.peer, my_rank, nvl);
        if (queues[static_cast<size_t>(dense_dst)].empty()) {
            active_peers.push_back(dense_dst);
        }
        queues[static_cast<size_t>(dense_dst)].push_back({reinterpret_cast<uint8_t*>(op.ptr), op.nbytes});
    }
    std::sort(active_peers.begin(), active_peers.end());

    std::vector<PPInterTxDesc> tx_batch;
    tx_batch.reserve(static_cast<size_t>(pp_send_ring_depth_));

    bool progress = true;
    while (progress) {
        progress = false;
        for (int dense_dst : active_peers) {
            auto& q = queues[static_cast<size_t>(dense_dst)];
            if (q.empty()) continue;
            progress = true;
            auto& cur = q.front();
            const size_t chunk = std::min<size_t>(cur.remaining, pp_inter_slot_bytes_);
            const uint64_t send_seq = ++pp_inter_send_seq_[static_cast<size_t>(dense_dst)];
            const size_t remote_slot =
                static_cast<size_t>((send_seq - 1u) % static_cast<uint64_t>(pp_inter_ring_));
            const uint64_t local_ticket = ++pp_local_send_cursor_;
            const size_t local_slot =
                static_cast<size_t>((local_ticket - 1u) % static_cast<uint64_t>(pp_send_ring_depth_));
            const uint64_t stage_round =
                (local_ticket - 1u) / static_cast<uint64_t>(pp_send_ring_depth_) + 1u;

            if (stage_round > 1u) {
                emit_wait_value_64(
                    stream,
                    static_cast<CUdeviceptr>(pp_inter_ib_engine_->dev_host_send_freed(local_slot)),
                    stage_round - 1u);
            }
            CUDACHECK(cudaMemcpyAsync(
                pp_inter_send_slot_ptr(local_slot), cur.ptr, chunk, cudaMemcpyDeviceToDevice, stream));
            emit_write_value_64(
                stream,
                static_cast<CUdeviceptr>(pp_inter_ib_engine_->dev_gpu_send_staged(local_slot)),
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
            if (tx_batch.size() >= static_cast<size_t>(pp_send_ring_depth_)) {
                pp_inter_ib_engine_->enqueue_tx_batch(tx_batch);
                tx_batch.clear();
            }

            cur.ptr += chunk;
            cur.remaining -= chunk;
            if (cur.remaining == 0u) {
                q.pop_front();
            }
        }
    }

    if (!tx_batch.empty()) {
        pp_inter_ib_engine_->enqueue_tx_batch(tx_batch);
    }
}

void PaceComm::pp_enqueue_inter_recvs(const std::vector<P2POpDesc>& recvs, cudaStream_t stream) {
    HOST_ASSERT(pp_inter_ib_engine_ != nullptr);
    if (pp_inter_ib_engine_->has_error()) {
        throw std::runtime_error(
            "[PACE PaceComm] Inter-domain IB engine error: " + pp_inter_ib_engine_->error_message());
    }

    const int nvl = comm.topo.nvl_local_ranks;
    const int my_rank = comm.topo.rank;
    std::vector<std::deque<PeerOpState>> queues(static_cast<size_t>(pp_num_inter_peers_));
    std::vector<int> active_peers;

    for (const auto& op : recvs) {
        if (op.nbytes == 0u) continue;
        const int dense_src = dense_inter_peer_idx(op.peer, my_rank, nvl);
        if (queues[static_cast<size_t>(dense_src)].empty()) {
            active_peers.push_back(dense_src);
        }
        queues[static_cast<size_t>(dense_src)].push_back({reinterpret_cast<uint8_t*>(op.ptr), op.nbytes});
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
            const size_t chunk = std::min<size_t>(cur.remaining, pp_inter_slot_bytes_);
            const uint64_t recv_seq = ++pp_inter_recv_seq_[static_cast<size_t>(dense_src)];
            const size_t slot =
                static_cast<size_t>((recv_seq - 1u) % static_cast<uint64_t>(pp_inter_ring_));

            emit_wait_value_64(
                stream,
                static_cast<CUdeviceptr>(pp_inter_ib_engine_->dev_host_recv_ready(dense_src)),
                recv_seq);
            CUDACHECK(cudaMemcpyAsync(
                cur.ptr, pp_inter_recv_slot_ptr(dense_src, slot), chunk,
                cudaMemcpyDeviceToDevice, stream));
            emit_write_value_64(
                stream,
                static_cast<CUdeviceptr>(pp_inter_ib_engine_->dev_gpu_recv_acked(dense_src)),
                recv_seq);

            cur.ptr += chunk;
            cur.remaining -= chunk;
            if (cur.remaining == 0u) {
                q.pop_front();
            }
        }
    }

    pp_inter_ib_engine_->notify_work();
}

EventHandle PaceComm::Send(const torch::Tensor& tensor, int dst, uint64_t stream_ptr, bool async_op) {
    if (!has_cap(PACE_CAP_PP)) {
        throw std::runtime_error("PaceComm: PP capability was not enabled at initialization");
    }
    HOST_ASSERT(dst >= 0 && dst < comm.topo.num_ranks);
    HOST_ASSERT(dst != comm.topo.rank);
    return BatchIsendIrecv({tensor}, {dst}, {}, {}, stream_ptr, async_op);
}

EventHandle PaceComm::Recv(torch::Tensor tensor, int src, uint64_t stream_ptr, bool async_op) {
    if (!has_cap(PACE_CAP_PP)) {
        throw std::runtime_error("PaceComm: PP capability was not enabled at initialization");
    }
    HOST_ASSERT(src >= 0 && src < comm.topo.num_ranks);
    HOST_ASSERT(src != comm.topo.rank);
    return BatchIsendIrecv({}, {}, {std::move(tensor)}, {src}, stream_ptr, async_op);
}

EventHandle PaceComm::BatchIsendIrecv(
    const std::vector<torch::Tensor>& send_tensors,
    const std::vector<int>& send_dsts,
    const std::vector<torch::Tensor>& recv_tensors,
    const std::vector<int>& recv_srcs,
    uint64_t stream_ptr,
    bool async_op) {
    if (!has_cap(PACE_CAP_PP)) {
        throw std::runtime_error("PaceComm: PP capability was not enabled at initialization");
    }
    std::lock_guard<std::mutex> guard(lock_);
    HOST_ASSERT(comm.transport.active);
    HOST_ASSERT(send_tensors.size() == send_dsts.size());
    HOST_ASSERT(recv_tensors.size() == recv_srcs.size());

    const int my_rank = comm.topo.rank;
    const int world_size = comm.topo.num_ranks;

    auto& intra_sends = pp_scratch_intra_sends_;
    auto& intra_recvs = pp_scratch_intra_recvs_;
    auto& inter_sends = pp_scratch_inter_sends_;
    auto& inter_recvs = pp_scratch_inter_recvs_;
    auto& self_sends = pp_scratch_self_sends_;
    auto& self_recvs = pp_scratch_self_recvs_;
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
        } else if (nbytes == 0u) {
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
        } else if (nbytes == 0u) {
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

    // Deadlock-free transition into P2P: P2P can run on a subset of ranks, so
    // only run local stream serialization + drain unless PACE_COMM_AUTO_BARRIER_PP=1.
    // The next collective (AG/RS/SG) always runs a global barrier after PP.
    auto enter_pp_on_stream = [&](const at::cuda::CUDAStream& s) {
        if (active_cap_ != PACE_CAP_NONE && active_cap_ != PACE_CAP_PP) {
            if (!barrier_clean_) {
                if (auto_barrier_before_pp_) {
                    run_barrier_on_stream(s);
                } else {
                    comm.SerializeCrossStream(s);
                    drain_active_cap(s);
                }
            } else {
                comm.SerializeCrossStream(s);
            }
        } else {
            comm.SerializeCrossStream(s);
        }
        active_cap_ = PACE_CAP_PP;
        barrier_clean_ = false;
    };

    if (pp_num_sms_ > 0) {
        const bool has_sm_work =
            has_intra_sends || has_intra_recvs || has_inter_sends || has_inter_recvs;
        if (!has_self && !has_sm_work) {
            return EventHandle(user_stream);
        }
        const bool use_direct = pp_direct_sync_stream_ && !async_op;
        auto launch_stream = use_direct ? user_stream : join_stream;
        if (!use_direct) {
            EventHandle entry_evt(user_stream);
            stream_wait(launch_stream, entry_evt);
        }
        enter_pp_on_stream(launch_stream);
        if (has_self) {
            for (size_t i = 0; i < self_sends.size(); ++i) {
                if (self_sends[i].nbytes > 0u && self_sends[i].ptr != self_recvs[i].ptr) {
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
            HOST_ASSERT(pp_sm_executor_ != nullptr);
            PPSmBatchInput sm_in{};
            sm_in.intra_sends = &intra_sends;
            sm_in.intra_recvs = &intra_recvs;
            sm_in.inter_sends = &inter_sends;
            sm_in.inter_recvs = &inter_recvs;
            sm_in.rank = comm.topo.rank;
            sm_in.nvl_local_ranks = comm.topo.nvl_local_ranks;
            sm_in.intra_ring = pp_intra_ring_;
            sm_in.inter_ring = pp_inter_ring_;
            sm_in.send_ring_depth = pp_send_ring_depth_;
            sm_in.num_inter_peers = pp_num_inter_peers_;
            sm_in.num_sms = pp_num_sms_;
            sm_in.intra_active_sms = pp_intra_active_sms_;
            sm_in.inter_gin_sms = pp_inter_gin_sms_;
            sm_in.kernel_backend = pp_cfg_.kernel_backend;
            sm_in.use_gin_inter = pp_use_gin_inter_;
            sm_in.gin_split_ctx = pp_gin_split_ctx_;
            sm_in.gin_async_flush = pp_gin_async_flush_;
            sm_in.gin_peer_ring = pp_gin_peer_ring_;
            sm_in.gin_exit_flush = pp_gin_exit_flush_;
            sm_in.gin_lead_chunk = pp_gin_lead_chunk_;
            sm_in.gin_lead_kb = pp_gin_lead_kb_;
            sm_in.gin_thread_stage_max_bytes = pp_gin_thread_stage_max_bytes_;
            sm_in.tma_l2_staging = pp_tma_l2_staging_;
            sm_in.tma_2w = pp_tma_2w_;
            sm_in.use_kernel_cache = pp_use_kernel_cache_;
            sm_in.gin_sharing_mode = pp_gin_sharing_mode_;
            sm_in.tma_chunk_kb = pp_tma_chunk_kb_;
            sm_in.slot_bytes = pp_slot_bytes_;
            sm_in.inter_slot_bytes = pp_inter_slot_bytes_;
            sm_in.sub_slot_bytes = pp_sub_slot_bytes_;
            sm_in.inter_sub_slot_bytes = pp_inter_sub_slot_bytes_;
            sm_in.inter_eff_sub_slot_bytes = pp_inter_eff_sub_slot_bytes_;
            sm_in.buffer_bytes = pp_sig_offset_;
            sm_in.sig_base_offset = pp_sig_base_offset_;
            sm_in.inter_recv_base = pp_inter_recv_base_;
            sm_in.inter_send_base = pp_inter_send_base_;
            sm_in.data_buffer = comm.buffer.data_buffer;
            sm_in.signal_buffer = pp_signal_buffer();
            sm_in.dev_comm = comm.transport.dev_comm;
            sm_in.gin_win = comm.buffer.gin_win;
            sm_in.gin_seq_buf = pp_gin_seq_buf_;
            sm_in.gin_req_buf = pp_gin_req_buf_;
            sm_in.inter_send_seq = &pp_inter_send_seq_;
            sm_in.inter_recv_seq = &pp_inter_recv_seq_;
            sm_in.local_send_cursor = &pp_local_send_cursor_;
            sm_in.inter_ib_engine = pp_inter_ib_engine_.get();
            sm_in.gin_sig_base = pp_gin_sig_base_;
            pp_sm_executor_->launch_batch(sm_in, launch_stream);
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

    if (!has_self && !has_intra_sends && !has_intra_recvs &&
        !has_inter_sends && !has_inter_recvs) {
        return EventHandle(user_stream);
    }

    auto intra_send_stream = comm.launch.c1_stream;
    auto intra_recv_stream = comm.launch.c2_stream;
    auto inter_send_stream = comm.launch.c3_stream;

    EventHandle user_evt(user_stream);
    stream_wait(join_stream, user_evt);
    enter_pp_on_stream(join_stream);
    EventHandle ready_evt(join_stream);

    if (has_self) {
        for (size_t i = 0; i < self_sends.size(); ++i) {
            if (self_sends[i].nbytes > 0u && self_sends[i].ptr != self_recvs[i].ptr) {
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
        stream_wait(intra_send_stream, ready_evt);
        pp_enqueue_intra_sends(intra_sends, intra_send_stream.stream());
    }

    if (has_intra_recvs) {
        stream_wait(intra_recv_stream, ready_evt);
        pp_enqueue_intra_recvs(intra_recvs, intra_recv_stream.stream());
    }

    if (has_inter_sends) {
        HOST_ASSERT(pp_inter_ib_engine_ != nullptr);
        stream_wait(inter_send_stream, ready_evt);
        pp_enqueue_inter_sends(inter_sends, inter_send_stream.stream());
    }

    std::optional<at::cuda::CUDAStream> inter_recv_ext;
    if (has_inter_recvs) {
        HOST_ASSERT(pp_inter_ib_engine_ != nullptr && pp_inter_recv_stream_ != nullptr);
        inter_recv_ext = at::cuda::getStreamFromExternal(
            pp_inter_recv_stream_, static_cast<c10::DeviceIndex>(comm.topo.cuda_device_id));
        stream_wait(*inter_recv_ext, ready_evt);
        pp_enqueue_inter_recvs(inter_recvs, pp_inter_recv_stream_);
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

    comm.RecordLaunchStream(join_stream);
    EventHandle done_evt(join_stream);
    if (!async_op) {
        stream_wait(user_stream, done_evt);
    }
    return done_evt;
}

}  // namespace pace
