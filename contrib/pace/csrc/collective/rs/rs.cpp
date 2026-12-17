#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <unordered_map>

#include <cuda.h>
#include <cuda_runtime.h>

#include "collective/rs/rs.cuh"
#include "jit/pace_jit.hpp"
#include "util/error.hpp"

namespace pace {

namespace {

struct RsSringDirtyState {
    bool bidir = false;
    int active_sms = 0;
};

enum class RsRdmaDirtyKind : int {
    None = 0,
    Ring = 1,
    DirectPw = 2,
    DirectPipe = 3,
    DirectBase = 4,
    DirectOoo = 5,
    DirectThrMixed = 6,
    Ring2Wg = 7,
};

struct RsRdmaDirtyState {
    RsRdmaDirtyKind kind = RsRdmaDirtyKind::None;
    int active_sms = 0;
    int alloc_sms = 0;
    bool gin_split_ctx = false;
    int gin_opt = 2;
};

std::mutex g_rs_dirty_mu;
std::unordered_map<void*, RsSringDirtyState> g_rs_sring_dirty;
std::unordered_map<void*, RsRdmaDirtyState> g_rs_rdma_dirty;

void clear_rs_dirty_all(void* gmem_barrier) {
    if (gmem_barrier == nullptr) return;
    std::lock_guard<std::mutex> lk(g_rs_dirty_mu);
    g_rs_sring_dirty.erase(gmem_barrier);
    g_rs_rdma_dirty.erase(gmem_barrier);
}

void set_rs_sring_dirty(void* gmem_barrier, bool bidir, int active_sms) {
    if (gmem_barrier == nullptr) return;
    std::lock_guard<std::mutex> lk(g_rs_dirty_mu);
    g_rs_sring_dirty[gmem_barrier] = RsSringDirtyState{bidir, active_sms};
}

void clear_rs_sring_dirty(void* gmem_barrier) {
    if (gmem_barrier == nullptr) return;
    std::lock_guard<std::mutex> lk(g_rs_dirty_mu);
    g_rs_sring_dirty.erase(gmem_barrier);
}

bool consume_rs_sring_dirty_if(void* gmem_barrier, bool any_mode, bool next_bidir, int next_sms,
                               RsSringDirtyState& out) {
    if (gmem_barrier == nullptr) return false;
    std::lock_guard<std::mutex> lk(g_rs_dirty_mu);
    auto it = g_rs_sring_dirty.find(gmem_barrier);
    if (it == g_rs_sring_dirty.end()) return false;
    if (!any_mode && it->second.bidir == next_bidir && it->second.active_sms == next_sms) {
        return false;
    }
    out = it->second;
    g_rs_sring_dirty.erase(it);
    return true;
}

void set_rs_rdma_dirty(void* gmem_barrier, RsRdmaDirtyState st) {
    if (gmem_barrier == nullptr) return;
    std::lock_guard<std::mutex> lk(g_rs_dirty_mu);
    g_rs_rdma_dirty[gmem_barrier] = st;
}

void clear_rs_rdma_dirty(void* gmem_barrier) {
    if (gmem_barrier == nullptr) return;
    std::lock_guard<std::mutex> lk(g_rs_dirty_mu);
    g_rs_rdma_dirty.erase(gmem_barrier);
}

bool consume_rs_rdma_dirty_if(void* gmem_barrier, RsRdmaDirtyKind next_kind, int next_sms,
                              RsRdmaDirtyState& out) {
    if (gmem_barrier == nullptr) return false;
    std::lock_guard<std::mutex> lk(g_rs_dirty_mu);
    auto it = g_rs_rdma_dirty.find(gmem_barrier);
    if (it == g_rs_rdma_dirty.end()) return false;
    if (next_kind != RsRdmaDirtyKind::None &&
        it->second.kind == next_kind &&
        it->second.active_sms == next_sms) {
        return false;
    }
    out = it->second;
    g_rs_rdma_dirty.erase(it);
    return true;
}

void launch_rs_sring_drain_barrier(
    deep_jit::Runtime<deep_jit::CUDA>& rt,
    cudaStream_t stream,
    int num_local_ranks,
    const RsSringDirtyState& dirty,
    int* gmem_barrier,
    int round_n,
    int rank,
    int cuda_device_id) {
    if (dirty.active_sms <= 0 || num_local_ranks < 2) return;
    const std::string tag = std::format(
        "pace_rs_sring_drain_v1_nl{}_bd{}",
        num_local_ranks, dirty.bidir ? 1 : 0);
    HOST_ASSERT(tag.size() < 140);
    const std::string source = std::format(
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#include <cstdio>\n"
        "#include <pace_jit/rs/rs_common.cuh>\n"
        "extern \"C\" __global__ void __launch_bounds__(32, 1)\n"
        "pace_rs_sring_drain_barrier(int* gmem_barrier, int round_n, int rank, int cuda_device_id) {{\n"
        "    if (threadIdx.x != 0) return;\n"
        "    constexpr int kNumLocalRanks = {};\n"
        "    constexpr bool kBidir = {};\n"
        "    constexpr size_t kOff = kBidir ? pace_rs::kRsSimpleRingBidirSigOffset\n"
        "                                   : pace_rs::kRsSimpleRingUnidirSigOffset;\n"
        "    const int sm_id = static_cast<int>(blockIdx.x);\n"
        "    const bool ccw = kBidir && ((sm_id & 1) != 0);\n"
        "    const int next_rank = ccw\n"
        "        ? ((rank == 0) ? (kNumLocalRanks - 1) : (rank - 1))\n"
        "        : ((rank == kNumLocalRanks - 1) ? 0 : (rank + 1));\n"
        "    auto* sig = reinterpret_cast<uint64_t*>(\n"
        "        reinterpret_cast<uint8_t*>(gmem_barrier) + kOff) + static_cast<size_t>(sm_id) * 16ULL;\n"
        "    const uint64_t step = __ldg(sig + 8);\n"
        "    if (step == 0ULL) return;\n"
        "    const uint64_t start_t = clock64();\n"
        "    uint64_t val;\n"
        "    while ((val = ld_acquire_sys_global(sig + 4)) < step) {{\n"
        "        if (clock64() - start_t > NUM_TIMEOUT_CYCLES) {{\n"
        "            printf(\"[rank %d dev %d sm %d round %d sr_drain]: timeout peer %d, %llu !>= %llu\\n\",\n"
        "                   rank, cuda_device_id, sm_id, round_n, next_rank,\n"
        "                   static_cast<unsigned long long>(val), static_cast<unsigned long long>(step));\n"
        "            __trap();\n"
        "        }}\n"
        "    }}\n"
        "}}\n",
        num_local_ranks,
        dirty.bidir ? "true" : "false");
    const auto kernel = rt.compile(tag, source);
    rt.launch(
        kernel,
        deep_jit::cuda::LaunchOptions{
            .stream = static_cast<CUstream>(stream),
            .num_smem_bytes = 0,
            .grid_dim = dim3(static_cast<unsigned int>(dirty.active_sms), 1, 1),
            .block_dim = dim3(32, 1, 1),
        },
        gmem_barrier,
        round_n,
        rank,
        cuda_device_id);
}

void launch_rs_rdma_drain_barrier(
    deep_jit::Runtime<deep_jit::CUDA>& rt,
    cudaStream_t stream,
    int num_nodes,
    int alloc_sms,
    const RsRdmaDirtyState& dirty,
    void* gin_win_ptr,
    int* gmem_barrier,
    int round_n,
    int rank,
    ncclDevComm devComm,
    int arrival_sig_base,
    int cuda_device_id,
    uint32_t gin_sig_base = 0u) {
    if (dirty.active_sms <= 0 || num_nodes < 2 || dirty.kind == RsRdmaDirtyKind::None) return;
    const int kind_i = static_cast<int>(dirty.kind);
    std::string tag = std::format(
        "pace_rs_rdma_drain_v1_nn{}_wg{}_nsm{}_k{}_gs{}_go{}",
        num_nodes, kRSRingWarpGroups, alloc_sms, kind_i,
        dirty.gin_split_ctx ? 1 : 0, dirty.gin_opt);
    if (gin_sig_base > 0u) {
        tag += std::format("_gb{}", gin_sig_base);
    }
    HOST_ASSERT(tag.size() < 140);
    std::string prefix;
    if (gin_sig_base > 0u) {
        prefix = std::format("#define PACE_RS_GIN_SIG_BASE {}u\n", gin_sig_base);
    }
    const std::string source = prefix + std::format(
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#include <cstdio>\n"
        "#include <pace_jit/rs/rs_common.cuh>\n"
        "extern \"C\" __global__ void __launch_bounds__(32, 1)\n"
        "pace_rs_rdma_drain_barrier(void* gin_win_ptr, int* gmem_barrier, int round_n, int rank,\n"
        "                           ncclDevComm devComm, int arrival_sig_base, int cuda_device_id) {{\n"
        "    if (threadIdx.x != 0) return;\n"
        "    using namespace pace_rs;\n"
        "    constexpr int kNumNodes = {};\n"
        "    constexpr int kWG = {};\n"
        "    constexpr int kAllocSms = {};\n"
        "    constexpr int kKind = {};\n"
        "    constexpr bool kGinSplitCtx = {};\n"
        "    constexpr int kGinOpt = {};\n"
        "    constexpr int kDirPeers = (kNumNodes > 1) ? (kNumNodes - 1) : 1;\n"
        "    constexpr size_t kDirSigOff = 2ULL * 1024ULL * 1024ULL;\n"
        "    const int sm_id = static_cast<int>(blockIdx.x);\n"
        "    ncclGin gin_rx = rs_make_gin_split<kGinOpt, kGinSplitCtx>(devComm, sm_id, true);\n"
        "    auto* dir_step_base = reinterpret_cast<uint64_t*>(\n"
        "        reinterpret_cast<uint8_t*>(gmem_barrier) + kDirSigOff);\n"
        "    if constexpr (kKind == 1) {{\n"
        "        const uint64_t gstart = __ldg(rs_gstart_ptr<kWG>(0, gmem_barrier, gin_win_ptr, kAllocSms, sm_id, 0));\n"
        "        if (gstart > 0ULL) {{\n"
        "            const uint32_t ack_sig = rs_inter_ack_sig_idx<kWG>(sm_id, 0);\n"
        "            rs_wait_gin_signal_ge<1, kNumNodes>(\n"
        "                gin_rx, ack_sig, gstart * static_cast<uint64_t>(kDirPeers),\n"
        "                rank, rank, cuda_device_id, \"rdma_dr_ring\", 0,\n"
        "                devComm, 0, rank, arrival_sig_base, round_n);\n"
        "        }}\n"
        "    }} else if constexpr (kKind == 2) {{\n"
        "        const uint64_t step = __ldg(dir_step_base + kAllocSms + sm_id);\n"
        "        if (step > 0ULL) {{\n"
        "            const uint32_t slot_ack_base =\n"
        "                static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) +\n"
        "                static_cast<uint32_t>(kAllocSms * ((kWG + 1) * 2 + kNumNodes) + sm_id * 4);\n"
        "            const uint64_t drain_n = (step < 4ULL) ? step : 4ULL;\n"
        "            for (uint64_t k = 0; k < drain_n; ++k) {{\n"
        "                const uint64_t last_g = step - 1ULL - k;\n"
        "                const uint32_t sig = slot_ack_base + static_cast<uint32_t>(last_g & 3ULL);\n"
        "                const uint64_t need = ((last_g >> 2) + 1ULL) * static_cast<uint64_t>(kDirPeers);\n"
        "                rs_wait_gin_signal_ge<1, kNumNodes>(\n"
        "                    gin_rx, sig, need, rank, rank, cuda_device_id, \"rdma_dr_pw\", 0,\n"
        "                    devComm, 0, rank, arrival_sig_base, round_n);\n"
        "            }}\n"
        "        }}\n"
        "    }} else if constexpr (kKind == 3 || kKind == 6) {{\n"
        "        const uint64_t pstep = __ldg(dir_step_base + 2 * kAllocSms + sm_id);\n"
        "        if (pstep > 0ULL) {{\n"
        "            const uint32_t pipe_base =\n"
        "                static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) +\n"
        "                static_cast<uint32_t>((kWG + 1) * 2 * kAllocSms + kNumNodes * kAllocSms + sm_id * 4);\n"
        "            const uint64_t cnt0 = (pstep + 1ULL) >> 1;\n"
        "            const uint64_t cnt1 = pstep >> 1;\n"
        "            if (cnt0 > 0ULL) {{\n"
        "                rs_wait_gin_signal_ge<1, kNumNodes>(\n"
        "                    gin_rx, pipe_base + 2u, cnt0 * static_cast<uint64_t>(kDirPeers),\n"
        "                    rank, rank, cuda_device_id, \"rdma_dr_p0\", 0,\n"
        "                    devComm, 0, rank, arrival_sig_base, round_n);\n"
        "            }}\n"
        "            if (cnt1 > 0ULL) {{\n"
        "                rs_wait_gin_signal_ge<1, kNumNodes>(\n"
        "                    gin_rx, pipe_base + 3u, cnt1 * static_cast<uint64_t>(kDirPeers),\n"
        "                    rank, rank, cuda_device_id, \"rdma_dr_p1\", 0,\n"
        "                    devComm, 0, rank, arrival_sig_base, round_n);\n"
        "            }}\n"
        "        }}\n"
        "        if constexpr (kKind == 6) {{\n"
        "            const uint64_t bstep = __ldg(dir_step_base + sm_id);\n"
        "            if (bstep > 0ULL) {{\n"
        "                const uint32_t ack_sig =\n"
        "                    static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) +\n"
        "                    static_cast<uint32_t>((kAllocSms * kWG + sm_id) * 2 + 1);\n"
        "                rs_wait_gin_signal_ge<1, kNumNodes>(\n"
        "                    gin_rx, ack_sig, bstep * static_cast<uint64_t>(kDirPeers),\n"
        "                    rank, rank, cuda_device_id, \"rdma_dr_b\", 0,\n"
        "                    devComm, 0, rank, arrival_sig_base, round_n);\n"
        "            }}\n"
        "        }}\n"
        "    }} else if constexpr (kKind == 4) {{\n"
        "        const uint64_t bstep = __ldg(dir_step_base + sm_id);\n"
        "        if (bstep > 0ULL) {{\n"
        "            const uint32_t ack_sig =\n"
        "                static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) +\n"
        "                static_cast<uint32_t>((kAllocSms * kWG + sm_id) * 2 + 1);\n"
        "            rs_wait_gin_signal_ge<1, kNumNodes>(\n"
        "                gin_rx, ack_sig, bstep * static_cast<uint64_t>(kDirPeers),\n"
        "                rank, rank, cuda_device_id, \"rdma_dr_base\", 0,\n"
        "                devComm, 0, rank, arrival_sig_base, round_n);\n"
        "        }}\n"
        "    }} else if constexpr (kKind == 5) {{\n"
        "        const uint64_t ostep = __ldg(dir_step_base + kAllocSms + sm_id);\n"
        "        if (ostep > 0ULL) {{\n"
        "            const uint32_t ack_sig =\n"
        "                static_cast<uint32_t>(PACE_RS_GIN_SIG_BASE) +\n"
        "                static_cast<uint32_t>(kAllocSms * (kWG + 1) * 2 + sm_id * kNumNodes + kDirPeers);\n"
        "            rs_wait_gin_signal_ge<1, kNumNodes>(\n"
        "                gin_rx, ack_sig, ostep * static_cast<uint64_t>(kDirPeers),\n"
        "                rank, rank, cuda_device_id, \"rdma_dr_ooo\", 0,\n"
        "                devComm, 0, rank, arrival_sig_base, round_n);\n"
        "        }}\n"
        "    }} else if constexpr (kKind == 7) {{\n"
        "        for (int wg = 0; wg < 2; ++wg) {{\n"
        "            const uint64_t gstart = __ldg(rs_gstart_ptr<kWG>(0, gmem_barrier, gin_win_ptr, kAllocSms, sm_id, wg));\n"
        "            if (gstart > 0ULL) {{\n"
        "                ncclGin gin_wg = rs_make_gin_split<kGinOpt, kGinSplitCtx>(devComm, sm_id, wg != 0);\n"
        "                const uint32_t ack_sig = rs_inter_ack_sig_idx<kWG>(sm_id, wg);\n"
        "                rs_wait_gin_signal_ge<1, kNumNodes>(\n"
        "                    gin_wg, ack_sig, gstart * static_cast<uint64_t>(kDirPeers),\n"
        "                    rank, rank, cuda_device_id, \"rdma_dr_ring2\", wg,\n"
        "                    devComm, 0, rank, arrival_sig_base, round_n);\n"
        "            }}\n"
        "        }}\n"
        "    }}\n"
        "}}\n",
        num_nodes,
        kRSRingWarpGroups,
        alloc_sms,
        kind_i,
        dirty.gin_split_ctx ? "true" : "false",
        dirty.gin_opt);
    const auto kernel = rt.compile(tag, source);
    rt.launch(
        kernel,
        deep_jit::cuda::LaunchOptions{
            .stream = static_cast<CUstream>(stream),
            .num_smem_bytes = 0,
            .grid_dim = dim3(static_cast<unsigned int>(dirty.active_sms), 1, 1),
            .block_dim = dim3(32, 1, 1),
        },
        gin_win_ptr,
        gmem_barrier,
        round_n,
        rank,
        devComm,
        arrival_sig_base,
        cuda_device_id);
}

bool is_rs_env_explicit(const char* name) {
    const char* env = std::getenv(name);
    return env != nullptr && env[0] != '\0' &&
           std::strcmp(env, "auto") != 0 && std::strcmp(env, "AUTO") != 0;
}

int resolve_rs_int_env(const char* name, int default_val, int max_val) {
    const char* env = std::getenv(name);
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        return default_val;
    }
    char* endp = nullptr;
    const long v = std::strtol(env, &endp, 10);
    if (endp == env || *endp != '\0') {
        return default_val;
    }
    if (v < 0) return 0;
    if (v > max_val) return max_val;
    return static_cast<int>(v);
}

bool resolve_rs_multimem(
    void* multimem_ptr,
    int num_local_ranks,
    int num_nodes,
    size_t full_slot_bytes,
    int nvl_ring,
    size_t total_in_bytes) {
    if (multimem_ptr == nullptr || num_local_ranks < 2 || nvl_ring < 1) {
        return false;
    }
    const size_t sub_bytes = (full_slot_bytes / static_cast<size_t>(num_local_ranks)) & ~size_t(15);
    if (sub_bytes < 256ULL) {
        return false;
    }
    const char* env = std::getenv("PACE_RS_MULTIMEM");
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        if (num_nodes == 1 && num_local_ranks >= 8) {
            const int nvl16_ring_mb =
                resolve_rs_int_env("PACE_RS_NVL16_RING_THRESH_MB", /*default_val=*/0, /*max_val=*/4096);
            if (nvl16_ring_mb > 0) {
                return total_in_bytes <= (static_cast<size_t>(nvl16_ring_mb) * 1024ULL * 1024ULL);
            }
            return true;
        }
        if (num_nodes > 1 && num_local_ranks >= 4) {
            const int ib_auto = resolve_rs_int_env("PACE_RS_IB_MM_AUTO", /*default_val=*/2, /*max_val=*/2);
            if (ib_auto == 1) {
                return true;
            }
            if (ib_auto == 2) {
                const int ib_ring_mb =
                    resolve_rs_int_env("PACE_RS_IB_RING_THRESH_MB", /*default_val=*/128, /*max_val=*/4096);
                if (ib_ring_mb > 0 && num_local_ranks <= 4) {
                    return total_in_bytes <= (static_cast<size_t>(ib_ring_mb) * 1024ULL * 1024ULL);
                }
                return true;
            }
        }
        if (num_nodes == 1 && num_local_ranks >= 4 && num_local_ranks < 8) {
            const bool nlr4_mm_auto =
                (resolve_rs_int_env("PACE_RS_NLR4_MM_AUTO", /*default_val=*/0, /*max_val=*/1) != 0);
            if (nlr4_mm_auto) {
                const int nvl4_mm_mb =
                    resolve_rs_int_env("PACE_RS_NVL4_MM_THRESH_MB", /*default_val=*/0, /*max_val=*/4096);
                if (nvl4_mm_mb > 0) {
                    return total_in_bytes <= (static_cast<size_t>(nvl4_mm_mb) * 1024ULL * 1024ULL);
                }
                return true;
            }
            return false;
        }
        if (num_nodes == 1 && num_local_ranks >= 2 && num_local_ranks < 4) {
            const int nvl4_mm_mb =
                resolve_rs_int_env("PACE_RS_NVL4_MM_THRESH_MB", /*default_val=*/16, /*max_val=*/4096);
            if (nvl4_mm_mb > 0) {
                return total_in_bytes <= (static_cast<size_t>(nvl4_mm_mb) * 1024ULL * 1024ULL);
            }
        }
        return false;
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0
        || std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0) {
        if (num_nodes == 1 && num_local_ranks < 8) {
            const int nvl4_mm_mb =
                resolve_rs_int_env("PACE_RS_NVL4_MM_THRESH_MB", /*default_val=*/0, /*max_val=*/4096);
            if (nvl4_mm_mb > 0) {
                return total_in_bytes <= (static_cast<size_t>(nvl4_mm_mb) * 1024ULL * 1024ULL);
            }
        }
        return true;
    }
    return false;
}

bool resolve_rs_simple_ring(int num_local_ranks, int num_nodes, size_t total_in_bytes, bool wire_bf16) {
    if (num_nodes != 1 || num_local_ranks < 2) {
        return false;
    }
    const char* env = std::getenv("PACE_RS_SIMPLE_RING");
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        const char* mm_env = std::getenv("PACE_RS_MULTIMEM");
        if (mm_env != nullptr && (std::strcmp(mm_env, "1") == 0 || std::strcmp(mm_env, "true") == 0 ||
                                  std::strcmp(mm_env, "TRUE") == 0 || std::strcmp(mm_env, "on") == 0 ||
                                  std::strcmp(mm_env, "ON") == 0)) {
            return false;
        }
        if (num_local_ranks >= 8) {
            (void)wire_bf16;
            const int min_mb =
                resolve_rs_int_env("PACE_RS_SIMPLE_RING_MIN_MB", /*default_val=*/128, /*max_val=*/4096);
            return total_in_bytes > (static_cast<size_t>(min_mb) * 1024ULL * 1024ULL);
        }
        if (num_local_ranks >= 4) {
            const int min_mb =
                resolve_rs_int_env("PACE_RS_SIMPLE_RING_MIN_MB", /*default_val=*/0, /*max_val=*/4096);
            return total_in_bytes > (static_cast<size_t>(min_mb) * 1024ULL * 1024ULL);
        }
        return false;
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0
        || std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0) {
        return true;
    }
    return false;
}

std::string build_rs_simple_ring_preamble(
    bool in_is_bf16,
    bool wire_bf16,
    bool use_mul,
    int out_mode,
    int num_local_ranks,
    int num_ranks,
    bool use_wg,
    int wg,
    int nvl_ring,
    size_t slot_bytes,
    int alloc_sms,
    int slice_kb,
    int slices_per_chunk,
    bool bidir,
    int threads,
    bool post_warp,
    bool no_exit_wait) {
    return std::format(
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#define PACE_RS_HAS_ALLOC_SMS 1\n"
        "#define PACE_RS_HAS_SIMPLE_RING_SLICE_KB 1\n"
        "#define PACE_RS_HAS_SIMPLE_RING_SLICES_PER_CHUNK 1\n"
        "#define PACE_RS_HAS_SIMPLE_RING_BIDIR 1\n"
        "#define PACE_RS_HAS_SIMPLE_RING_THREADS 1\n"
        "#define PACE_RS_HAS_SIMPLE_RING_POST_WARP 1\n"
        "#define PACE_RS_HAS_SIMPLE_RING_NO_EXIT_WAIT 1\n"
        "namespace pace_rs_cfg {{\n"
        "constexpr bool kInIsBF16 = {};\n"
        "constexpr bool kWireBF16 = {};\n"
        "constexpr bool kMul = {};\n"
        "constexpr int kOutMode = {};\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kNumRanks = {};\n"
        "constexpr int kNumNodes = 1;\n"
        "constexpr bool kUseWG = {};\n"
        "constexpr int kWG = {};\n"
        "constexpr int kNvlRing = {};\n"
        "constexpr size_t kSlotBytes = {}ULL;\n"
        "constexpr int kAllocSms = {};\n"
        "constexpr int kSimpleRingSliceKb = {};\n"
        "constexpr int kSimpleRingSlicesPerChunk = {};\n"
        "constexpr bool kSimpleRingBidir = {};\n"
        "constexpr int kSimpleRingThreads = {};\n"
        "constexpr bool kSimpleRingPostWarp = {};\n"
        "constexpr bool kSimpleRingNoExitWait = {};\n"
        "}}  // namespace pace_rs_cfg\n",
        in_is_bf16 ? "true" : "false",
        wire_bf16 ? "true" : "false",
        use_mul ? "true" : "false",
        out_mode,
        num_local_ranks,
        num_ranks,
        use_wg ? "true" : "false",
        wg,
        nvl_ring,
        slot_bytes,
        alloc_sms,
        slice_kb,
        slices_per_chunk,
        bidir ? "true" : "false",
        threads,
        post_warp ? "true" : "false",
        no_exit_wait ? "true" : "false");
}

bool resolve_rs_hypernode_direct(int num_local_ranks, int num_nodes, int nvl_ring, bool in_is_bf16, bool out_is_bf16, bool tma_eligible) {
    if (num_local_ranks < 2) {
        return false;
    }
    // Only ThreadCopy and multi-node Mode 4 Direct-Push need an extra NVL slot for
    // FP32->BF16 scratch accumulation; single-node TMA Mode 2 accumulates in registers.
    const bool need_scratch_acc =
        (!tma_eligible || num_nodes > 1) && (!in_is_bf16 && out_is_bf16) && (num_nodes > 1 || num_local_ranks > 2);
    if (need_scratch_acc && nvl_ring < 2) {
        return false;
    }
    // Default policy when unset or "auto": disabled by default so single-node NVLink
    // (1x4 and NVL16 large-size ring fallback) uses L2-hot pipelined Ring-TMA / Bidir Ring;
    // Direct-Push remains available via PACE_RS_HYPERNODE_DIRECT=1 or PACE_RS_DIRECT_NLR4/NVL16=1.
    const char* env = std::getenv("PACE_RS_HYPERNODE_DIRECT");
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        if (num_nodes == 1 && num_local_ranks > 8) {
            return resolve_rs_int_env("PACE_RS_DIRECT_NVL16", /*default_val=*/0, /*max_val=*/1) != 0;
        }
        if (num_nodes == 1 && tma_eligible && num_local_ranks >= 2 && num_local_ranks <= 8) {
            return resolve_rs_int_env("PACE_RS_DIRECT_NLR4", /*default_val=*/0, /*max_val=*/1) != 0;
        }
        return false;
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0
        || std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0) {
        return true;
    }
    return false;
}

std::string build_rs_cfg_preamble(
    bool in_is_bf16,
    bool wire_bf16,
    bool use_mul,
    int out_mode,
    bool aligned,
    bool single_tensor,
    int num_local_ranks,
    int num_ranks,
    int num_nodes,
    bool use_wg,
    int wg,
    int active_wg,
    int tma_wg,
    int nvl_ring,
    int rdma_ring,
    size_t slot_bytes,
    int chunk_bytes,
    int stages,
    bool use_f8,
    bool direct16,
    bool use_hypernode_direct,
    int alloc_sms,
    int tma_opt = 0,
    int mm_opt = 0,
    int rdma_opt = 0,
    int gin_opt = 0,
    int ring_sub_kb = 0,
    bool ring_bidir = false,
    int mm_sub_kb = 0,
    int ring_win = 0,
    bool rdma_direct = false,
    int rdma_sub_kb = 0,
    bool mm_per_shard = false,
    int mm_shard_group = 1,
    bool peer_pull = false,
    int peer_pull_sub_kb = 0,
    int peer_pull_prod_stages = 3,
    int peer_pull_prod_chunk_bytes = 8192,
    bool gin_split_ctx = false,
    bool rdma_ooo = false,
    int rdma_comp_warps = 0,
    int mm_ring = 0,
    bool mm_l2_hot = true,
    bool nlr4_thread_ring = false,
    bool nlr4_bidir = false,
    int nlr4_sub_kb = 0,
    bool rdma_direct_thr = false,
    int rdma_direct_threads = 256,
    bool rdma_ring_thr = false,
    bool rdma_ring_lead64 = false,
    int mm_tma_prods = 1,
    int mm_cons_threads = 0,
    bool mm_min_poll = false,
    int rdma_direct_sub_kb = 0,
    bool rdma_direct_pipe = false,
    int rdma_direct_smem_bytes = 0,
    int rdma_lead_kb = 0,
    bool rdma_agg = false,
    bool rdma_direct_pw = false,
    bool rdma_ring_pw = false,
    bool rdma_no_exit_ack = false,
    bool rdma_ring_ginpw = false,
    bool rdma_ring_tail64 = false,
    int rdma_ring_dt_threads = 256,
    bool gin_skip_credit = false,
    bool rdma_ring_dt_2wg = false) {
    return std::format(
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#define PACE_RS_HAS_HYPERNODE_DIRECT 1\n"
        "#define PACE_RS_HAS_ACTIVE_WG 1\n"
        "#define PACE_RS_HAS_ALLOC_SMS 1\n"
        "#define PACE_RS_HAS_TMA_OPT 1\n"
        "#define PACE_RS_HAS_MM_OPT 1\n"
        "#define PACE_RS_HAS_RDMA_OPT 1\n"
        "#define PACE_RS_HAS_GIN_OPT 1\n"
        "#define PACE_RS_HAS_RING_SUB_KB 1\n"
        "#define PACE_RS_HAS_RING_BIDIR 1\n"
        "#define PACE_RS_HAS_MM_SUB_KB 1\n"
        "#define PACE_RS_HAS_RING_WIN 1\n"
        "#define PACE_RS_HAS_RDMA_DIRECT 1\n"
        "#define PACE_RS_HAS_RDMA_SUB_KB 1\n"
        "#define PACE_RS_HAS_MM_PER_SHARD 1\n"
        "#define PACE_RS_HAS_MM_SHARD_GROUP 1\n"
        "#define PACE_RS_HAS_PEER_PULL 1\n"
        "#define PACE_RS_HAS_PEER_PULL_SUB_KB 1\n"
        "#define PACE_RS_HAS_PEER_PULL_PROD_STAGES 1\n"
        "#define PACE_RS_HAS_PEER_PULL_PROD_CHUNK_BYTES 1\n"
        "#define PACE_RS_HAS_GIN_SPLIT_CTX 1\n"
        "#define PACE_RS_HAS_RDMA_OOO 1\n"
        "#define PACE_RS_HAS_RDMA_COMP_WARPS 1\n"
        "#define PACE_RS_HAS_MM_RING 1\n"
        "#define PACE_RS_HAS_MM_L2_HOT 1\n"
        "#define PACE_RS_HAS_NLR4_THREAD_RING 1\n"
        "#define PACE_RS_HAS_NLR4_BIDIR 1\n"
        "#define PACE_RS_HAS_NLR4_SUB_KB 1\n"
        "#define PACE_RS_HAS_RDMA_DIRECT_THR 1\n"
        "#define PACE_RS_HAS_RDMA_DIRECT_THREADS 1\n"
        "#define PACE_RS_HAS_RDMA_RING_THR 1\n"
        "#define PACE_RS_HAS_RDMA_RING_LEAD64 1\n"
        "#define PACE_RS_HAS_MM_TMA_PRODS 1\n"
        "#define PACE_RS_HAS_MM_CONS_THREADS 1\n"
        "#define PACE_RS_HAS_MM_MIN_POLL 1\n"
        "#define PACE_RS_HAS_RDMA_DIRECT_SUB_KB 1\n"
        "#define PACE_RS_HAS_RDMA_DIRECT_PIPE 1\n"
        "#define PACE_RS_HAS_RDMA_DIRECT_SMEM_BYTES 1\n"
        "#define PACE_RS_HAS_RDMA_LEAD_KB 1\n"
        "#define PACE_RS_HAS_RDMA_AGG 1\n"
        "#define PACE_RS_HAS_RDMA_DIRECT_PW 1\n"
        "#define PACE_RS_HAS_RDMA_RING_PW 1\n"
        "#define PACE_RS_HAS_RDMA_NO_EXIT_ACK 1\n"
        "#define PACE_RS_HAS_RDMA_RING_GINPW 1\n"
        "#define PACE_RS_HAS_RDMA_RING_TAIL64 1\n"
        "#define PACE_RS_HAS_RDMA_RING_DT_THREADS 1\n"
        "#define PACE_RS_HAS_GIN_SKIP_CREDIT 1\n"
        "#define PACE_RS_HAS_RDMA_RING_DT_2WG 1\n"
        "namespace pace_rs_cfg {{\n"
        "constexpr bool kInIsBF16 = {};\n"
        "constexpr bool kWireBF16 = {};\n"
        "constexpr bool kMul = {};\n"
        "constexpr int kOutMode = {};\n"
        "constexpr bool kAligned = {};\n"
        "constexpr bool kSingleTensor = {};\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kNumRanks = {};\n"
        "constexpr int kNumNodes = {};\n"
        "constexpr bool kUseWG = {};\n"
        "constexpr int kWG = {};\n"
        "constexpr int kActiveWG = {};\n"
        "constexpr int kTmaWG = {};\n"
        "constexpr int kNvlRing = {};\n"
        "constexpr int kRdmaRing = {};\n"
        "constexpr size_t kSlotBytes = {}ULL;\n"
        "constexpr int kChunkBytes = {};\n"
        "constexpr int kStages = {};\n"
        "constexpr bool kUseF8 = {};\n"
        "constexpr bool kDirect16 = {};\n"
        "constexpr bool kUseHypernodeDirect = {};\n"
        "constexpr int kAllocSms = {};\n"
        "constexpr int kTmaOpt = {};\n"
        "constexpr int kMmOpt = {};\n"
        "constexpr int kRdmaOpt = {};\n"
        "constexpr int kGinOpt = {};\n"
        "constexpr int kRingSubKb = {};\n"
        "constexpr bool kRingBidir = {};\n"
        "constexpr int kMmSubKb = {};\n"
        "constexpr int kRingWin = {};\n"
        "constexpr bool kRdmaDirect = {};\n"
        "constexpr int kRdmaSubKb = {};\n"
        "constexpr bool kMmPerShard = {};\n"
        "constexpr int kMmShardGroup = {};\n"
        "constexpr bool kPeerPull = {};\n"
        "constexpr int kPeerPullSubKb = {};\n"
        "constexpr int kPeerPullProdStages = {};\n"
        "constexpr int kPeerPullProdChunkBytes = {};\n"
        "constexpr bool kGinSplitCtx = {};\n"
        "constexpr bool kRdmaOoo = {};\n"
        "constexpr int kRdmaCompWarps = {};\n"
        "constexpr int kMmRing = {};\n"
        "constexpr bool kMmL2Hot = {};\n"
        "constexpr bool kNlr4ThreadRing = {};\n"
        "constexpr bool kNlr4Bidir = {};\n"
        "constexpr int kNlr4SubKb = {};\n"
        "constexpr bool kRdmaDirectThr = {};\n"
        "constexpr int kRdmaDirectThreads = {};\n"
        "constexpr bool kRdmaRingThr = {};\n"
        "constexpr bool kRdmaRingLead64 = {};\n"
        "constexpr int kMmTmaProds = {};\n"
        "constexpr int kMmConsThreads = {};\n"
        "constexpr bool kMmMinPoll = {};\n"
        "constexpr int kRdmaDirectSubKb = {};\n"
        "constexpr bool kRdmaDirectPipe = {};\n"
        "constexpr int kRdmaDirectSmemBytes = {};\n"
        "constexpr int kRdmaLeadKb = {};\n"
        "constexpr bool kRdmaAgg = {};\n"
        "constexpr bool kRdmaDirectPw = {};\n"
        "constexpr bool kRdmaRingPw = {};\n"
        "constexpr bool kRdmaNoExitAck = {};\n"
        "constexpr bool kRdmaRingGinPw = {};\n"
        "constexpr bool kRdmaRingTail64 = {};\n"
        "constexpr int kRdmaRingDtThreads = {};\n"
        "constexpr bool kGinSkipCredit = {};\n"
        "constexpr bool kRdmaRingDt2Wg = {};\n"
        "}}  // namespace pace_rs_cfg\n",
        in_is_bf16 ? "true" : "false",
        wire_bf16 ? "true" : "false",
        use_mul ? "true" : "false",
        out_mode,
        aligned ? "true" : "false",
        single_tensor ? "true" : "false",
        num_local_ranks,
        num_ranks,
        num_nodes,
        use_wg ? "true" : "false",
        wg,
        active_wg,
        tma_wg,
        nvl_ring,
        rdma_ring,
        slot_bytes,
        chunk_bytes,
        stages,
        use_f8 ? "true" : "false",
        direct16 ? "true" : "false",
        use_hypernode_direct ? "true" : "false",
        alloc_sms,
        tma_opt,
        mm_opt,
        rdma_opt,
        gin_opt,
        ring_sub_kb,
        ring_bidir ? "true" : "false",
        mm_sub_kb,
        ring_win,
        rdma_direct ? "true" : "false",
        rdma_sub_kb,
        mm_per_shard ? "true" : "false",
        mm_shard_group,
        peer_pull ? "true" : "false",
        peer_pull_sub_kb,
        peer_pull_prod_stages,
        peer_pull_prod_chunk_bytes,
        gin_split_ctx ? "true" : "false",
        rdma_ooo ? "true" : "false",
        rdma_comp_warps,
        mm_ring,
        mm_l2_hot ? "true" : "false",
        nlr4_thread_ring ? "true" : "false",
        nlr4_bidir ? "true" : "false",
        nlr4_sub_kb,
        rdma_direct_thr ? "true" : "false",
        rdma_direct_threads,
        rdma_ring_thr ? "true" : "false",
        rdma_ring_lead64 ? "true" : "false",
        mm_tma_prods,
        mm_cons_threads,
        mm_min_poll ? "true" : "false",
        rdma_direct_sub_kb,
        rdma_direct_pipe ? "true" : "false",
        rdma_direct_smem_bytes,
        rdma_lead_kb,
        rdma_agg ? "true" : "false",
        rdma_direct_pw ? "true" : "false",
        rdma_ring_pw ? "true" : "false",
        rdma_no_exit_ack ? "true" : "false",
        rdma_ring_ginpw ? "true" : "false",
        rdma_ring_tail64 ? "true" : "false",
        rdma_ring_dt_threads,
        gin_skip_credit ? "true" : "false",
        rdma_ring_dt_2wg ? "true" : "false");
}

}  // namespace

void reduce_scatter_func(const int& type, const int& red_op,
    const float extra_mul, const float extra_post_mul, const int& out_cast_type,
    const int& rdma_unroll,
    uint64_t *args_cpu, uint64_t *args, size_t nargs,
    void *out_ptr, ncclWindow_t gin_win, void *gin_win_ptr,
    int *gmem_barrier, const int nvl_ring, const int rdma_ring,
    int round_n, bool use_wg, int rank, int num_local_ranks, int num_ranks,
    ncclDevComm devComm, const int num_sms, cudaStream_t stream,
    int arrival_sig_base, int cuda_device_id,
    int kernel_backend,
    void* multimem_ptr, size_t buffer_bytes,
    uint32_t gin_sig_base)
{
    if (nargs == 0) {
        return;
    }
    if (round_n == 0) {
        clear_rs_dirty_all(gmem_barrier);
    }

    HOST_ASSERT(type == RS_TYPE_FLOAT32 || type == RS_TYPE_BFLOAT16);
    HOST_ASSERT(num_local_ranks > 0 && num_ranks > 0 && (num_ranks % num_local_ranks) == 0);
    HOST_ASSERT(num_sms > 0);

    const bool in_is_bf16 = (type == RS_TYPE_BFLOAT16);
    const bool out_is_bf16 = (out_cast_type == RS_OUT_CAST_BF16);
    const bool wire_bf16 = in_is_bf16 && out_is_bf16;
    const bool use_mul = (extra_mul != 1.0f) || (extra_post_mul != 1.0f);
    const int num_nodes = num_ranks / num_local_ranks;
    HOST_ASSERT(num_local_ranks == 1 || nvl_ring > 0);
    HOST_ASSERT(num_nodes == 1 || rdma_ring > 0);

    int out_mode = RS_OUT_MODE_DIRECT;
    if (red_op == RS_RED_OP_SUM && out_cast_type == RS_OUT_CAST_NONE) {
        out_mode = RS_OUT_MODE_DIRECT;
    } else if (red_op == RS_RED_OP_AVG && out_cast_type == RS_OUT_CAST_NONE) {
        out_mode = RS_OUT_MODE_AVG;
    } else if (red_op == RS_RED_OP_SUM && out_cast_type == RS_OUT_CAST_BF16) {
        out_mode = RS_OUT_MODE_CAST_BF16;
    } else {
        out_mode = RS_OUT_MODE_AVG_CAST_BF16;
    }

    const size_t in_elem_bytes = in_is_bf16 ? 2ULL : 4ULL;
    const size_t out_elem_bytes = out_is_bf16 ? 2ULL : 4ULL;
    const size_t ptr_align = in_is_bf16 ? 8ULL : 16ULL;

    bool data_aligned = true;
    for (size_t i = 0; i < nargs; ++i) {
        if ((args_cpu[4 * i] % ptr_align) != 0 || (args_cpu[4 * i + 2] % 4ULL) != 0) {
            data_aligned = false;
            break;
        }
    }

    const bool single_tensor = (nargs == 1);
    bool no_tail_pad = false;
    uint64_t single_in_addr = 0;
    size_t single_per_rank_elems = 0;
    size_t single_in_per_rank_bytes = 0;
    size_t single_out_per_rank_bytes = 0;
    if (single_tensor) {
        single_in_addr = args_cpu[0];
        const uint64_t chunks = args_cpu[1];
        const uint64_t chunk_elements = args_cpu[2];
        no_tail_pad = (chunks % static_cast<uint64_t>(num_ranks)) == 0;
        if (no_tail_pad) {
            single_per_rank_elems = static_cast<size_t>((chunks / static_cast<uint64_t>(num_ranks)) * chunk_elements);
            single_in_per_rank_bytes = single_per_rank_elems * in_elem_bytes;
            single_out_per_rank_bytes = single_per_rank_elems * out_elem_bytes;
        }
    }

    // Check TMA 16B alignment & zero-tail-padding across ALL nargs tensors (single or multi-tensor).
    bool all_tma_aligned = data_aligned && (nargs <= 256);
    size_t total_tma_per_rank_elems = 0;
    if (all_tma_aligned) {
        for (size_t i = 0; i < nargs; ++i) {
            const uint64_t in_addr_i = args_cpu[4 * i + 0];
            const uint64_t chunks_i = args_cpu[4 * i + 1];
            const uint64_t chunk_elems_i = args_cpu[4 * i + 2];
            if ((chunks_i % static_cast<uint64_t>(num_ranks)) != 0) {
                all_tma_aligned = false;
                break;
            }
            const size_t per_rank_i = static_cast<size_t>((chunks_i / static_cast<uint64_t>(num_ranks)) * chunk_elems_i);
            const size_t in_bytes_i = per_rank_i * in_elem_bytes;
            const size_t out_bytes_i = per_rank_i * out_elem_bytes;
            if (((in_addr_i % 16ULL) != 0) || ((in_bytes_i % 16ULL) != 0) || ((out_bytes_i % 16ULL) != 0)) {
                all_tma_aligned = false;
                break;
            }
            total_tma_per_rank_elems += per_rank_i;
        }
    }

    const int active_sms = num_sms;
    const int active_wg = (num_nodes > 1 && use_wg) ? 2 : (use_wg ? kRSRingWarpGroups : 1);

    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_ptr);
    const size_t slot_bytes = static_cast<size_t>(rdma_unroll) * static_cast<size_t>(GIN_CTA_THREADS) * 16ULL;
    constexpr int kChunkBytes = 16384;
    constexpr int kTmaWgThreads = 128;

    auto& rt = pace::jit::get_runtime();
    const auto backend = pace::jit::resolve_kernel_backend(kernel_backend);
    const auto [arch_major, arch_minor] = pace::jit::get_device_arch();
    (void)arch_minor;

    constexpr size_t kRsMultimemSigOffset = 2ULL * 1024ULL * 1024ULL;
    constexpr size_t kRsMultimemFoldSigReserve = 262144ULL;
    constexpr int kRsMultimemThreads = 256;
    const size_t full_slot_bytes = (use_wg ? static_cast<size_t>(kRSRingWarpGroups) : 1ULL) * slot_bytes;
    const size_t mm_per_sm_sig_bytes =
        (((static_cast<size_t>(std::max<int>(0, nvl_ring)) * 2ULL * sizeof(uint32_t) + 2ULL * sizeof(uint64_t)) + 127ULL) / 128ULL) * 128ULL;
    const bool mm_sig_fits =
        (kRsMultimemSigOffset + kRsMultimemFoldSigReserve + static_cast<size_t>(num_sms) * mm_per_sm_sig_bytes)
        <= (4ULL * 1024ULL * 1024ULL);

    const size_t total_in_bytes = total_tma_per_rank_elems * static_cast<size_t>(num_ranks) * in_elem_bytes;
    const size_t total_wire_bytes =
        total_tma_per_rank_elems * static_cast<size_t>(num_ranks) * (wire_bf16 ? 2ULL : 4ULL);

    // Dedicated Sliced 512T/640T Blackwell v8.u32 P2P Simple-Ring (single-node NVLink)
    const size_t sr_in_align = (in_is_bf16 && !wire_bf16) ? 16ULL : 32ULL;
    const size_t sr_out_align = (!in_is_bf16 && out_is_bf16) ? 16ULL : 32ULL;
    const size_t sr_unit_elems = wire_bf16 ? 16ULL : 8ULL;
    const size_t sr_sm_nvl_bytes = static_cast<size_t>(std::max<int>(0, nvl_ring)) * full_slot_bytes;
    const int sr_slice_req = resolve_rs_int_env("PACE_RS_SIMPLE_RING_SLICE_KB", /*default_val=*/0, /*max_val=*/512);
    const int sr_default_slice_kb =
        (num_local_ranks >= 8)
            ? ((total_wire_bytes > 256ULL * 1024ULL * 1024ULL)
                   ? 512
                   : ((total_wire_bytes > 128ULL * 1024ULL * 1024ULL) ? 256 : 128))
            : ((total_in_bytes <= 32ULL * 1024ULL * 1024ULL)
                   ? 128
                   : ((total_in_bytes <= 96ULL * 1024ULL * 1024ULL) ? 256 : 512));
    int sr_slice_kb = (sr_slice_req >= 512)
                          ? 512
                          : ((sr_slice_req >= 256)
                                 ? 256
                                 : ((sr_slice_req >= 128)
                                        ? 128
                                        : ((sr_slice_req > 0) ? 64 : sr_default_slice_kb)));
    if (sr_slice_req == 0) {
        while (sr_slice_kb > 64 && sr_sm_nvl_bytes < 8ULL * static_cast<size_t>(sr_slice_kb) * 1024ULL) {
            sr_slice_kb /= 2;
        }
    }
    const size_t sr_min_fifo_bytes = 4ULL * static_cast<size_t>(sr_slice_kb) * 1024ULL;
    const bool sr_sig_fits = (static_cast<size_t>(num_sms) * 128ULL) <= (128ULL * 1024ULL);
    const bool use_simple_ring =
        resolve_rs_simple_ring(num_local_ranks, num_nodes, total_in_bytes, wire_bf16) &&
        (arch_major >= 8) &&
        single_tensor &&
        data_aligned &&
        no_tail_pad &&
        (single_per_rank_elems > 0ULL) &&
        ((single_per_rank_elems % sr_unit_elems) == 0ULL) &&
        ((single_in_addr % sr_in_align) == 0ULL) &&
        ((out_addr % sr_out_align) == 0ULL) &&
        ((single_in_per_rank_bytes % sr_in_align) == 0ULL) &&
        ((single_out_per_rank_bytes % sr_out_align) == 0ULL) &&
        (nvl_ring >= 1) &&
        (sr_sm_nvl_bytes >= sr_min_fifo_bytes) &&
        sr_sig_fits;

    if (use_simple_ring) {
        const int sr_default_spc =
            (num_local_ranks >= 8)
                ? ((total_in_bytes > 128ULL * 1024ULL * 1024ULL) ? 2 : 1)
                : ((total_in_bytes <= 32ULL * 1024ULL * 1024ULL) ? 1 : 2);
        const int sr_spc_req =
            resolve_rs_int_env("PACE_RS_SIMPLE_RING_SLICES_PER_CHUNK", /*default_val=*/sr_default_spc, /*max_val=*/4);
        const int sr_spc = (sr_spc_req >= 4) ? 4 : ((sr_spc_req >= 2) ? 2 : 1);
        const bool sr_bidir =
            (resolve_rs_int_env("PACE_RS_SIMPLE_RING_BIDIR", /*default_val=*/0, /*max_val=*/1) != 0);
        const int sr_threads_req =
            resolve_rs_int_env("PACE_RS_SIMPLE_RING_THREADS", /*default_val=*/512, /*max_val=*/640);
        const int sr_threads = (sr_threads_req >= 640) ? 640 : 512;
        const bool sr_post_warp =
            (resolve_rs_int_env("PACE_RS_SIMPLE_RING_POST_WARP", /*default_val=*/1, /*max_val=*/1) != 0);
        const bool sr_no_exit_wait =
            (resolve_rs_int_env("PACE_RS_SRING_NO_EXIT_WAIT", /*default_val=*/(num_local_ranks < 8) ? 1 : 0, /*max_val=*/1) != 0);
        const int sr_launch_threads = sr_threads + (sr_post_warp ? 32 : 0);

        RsSringDirtyState sr_dirty{};
        if (consume_rs_sring_dirty_if(gmem_barrier, /*any_mode=*/false, sr_bidir, active_sms, sr_dirty)) {
            launch_rs_sring_drain_barrier(
                rt, stream, num_local_ranks, sr_dirty, gmem_barrier, round_n, rank, cuda_device_id);
        }

        const std::string tag = std::format(
            "pace_rs_sring_v3_in{}_w{}_m{}_o{}_nl{}_wg{}_nvr{}_sb{}_nsm{}_sl{}_spc{}_bd{}_th{}_pw{}_exw{}",
            in_is_bf16 ? 1 : 0, wire_bf16 ? 1 : 0, use_mul ? 1 : 0, out_mode,
            num_local_ranks, use_wg ? 1 : 0, nvl_ring, slot_bytes, num_sms,
            sr_slice_kb, sr_spc, sr_bidir ? 1 : 0, sr_threads, sr_post_warp ? 1 : 0,
            sr_no_exit_wait ? 1 : 0);
        HOST_ASSERT(tag.size() < 140);

        std::string source = build_rs_simple_ring_preamble(
            in_is_bf16, wire_bf16, use_mul, out_mode,
            num_local_ranks, num_ranks,
            use_wg, kRSRingWarpGroups, nvl_ring, slot_bytes, num_sms,
            sr_slice_kb, sr_spc, sr_bidir, sr_threads, sr_post_warp, sr_no_exit_wait);
        source += "#include <pace_jit/rs/rs_simple_ring_kernel.cuh>\n";

        const auto kernel = rt.compile(tag, source);
        const void* in_ptr_arg = reinterpret_cast<const void*>(single_in_addr);
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = 0,
                .grid_dim = dim3(static_cast<unsigned int>(active_sms), 1, 1),
                .block_dim = dim3(static_cast<unsigned int>(sr_launch_threads), 1, 1),
            },
            extra_mul,
            extra_post_mul,
            in_ptr_arg,
            single_per_rank_elems,
            out_ptr,
            gin_win_ptr,
            gmem_barrier,
            round_n,
            rank,
            cuda_device_id);
        if (sr_no_exit_wait) {
            set_rs_sring_dirty(gmem_barrier, sr_bidir, active_sms);
        } else {
            clear_rs_sring_dirty(gmem_barrier);
        }
        return;
    }

    {
        RsSringDirtyState sr_dirty{};
        if (consume_rs_sring_dirty_if(gmem_barrier, /*any_mode=*/true, false, 0, sr_dirty)) {
            launch_rs_sring_drain_barrier(
                rt, stream, num_local_ranks, sr_dirty, gmem_barrier, round_n, rank, cuda_device_id);
        }
    }

    const bool use_multimem =
        resolve_rs_multimem(multimem_ptr, num_local_ranks, num_nodes, full_slot_bytes, nvl_ring, total_in_bytes) &&
        mm_sig_fits &&
        (arch_major >= 9) &&
        all_tma_aligned &&
        (total_tma_per_rank_elems > 0) &&
        ((out_addr % 16ULL) == 0) &&
        (buffer_bytes > 0);

    if (use_multimem) {
        const int default_mm_opt =
            (num_nodes == 1)
                ? ((num_local_ranks >= 8 && in_is_bf16 && !wire_bf16 &&
                    total_in_bytes <= 32ULL * 1024ULL * 1024ULL)
                       ? 1
                       : 4)
                : 1;
        int mm_opt = resolve_rs_int_env("PACE_RS_MM_OPT", /*default_val=*/default_mm_opt, /*max_val=*/7);
        const int gin_opt = (num_nodes > 1)
                                ? resolve_rs_int_env("PACE_RS_GIN_OPT", /*default_val=*/2, /*max_val=*/2)
                                : 0;
        const int mm_sub_kb = resolve_rs_int_env("PACE_RS_MM_SUB_KB", /*default_val=*/0, /*max_val=*/1024);
        const size_t sm_nvl_total_bytes = static_cast<size_t>(std::max<int>(0, nvl_ring)) * full_slot_bytes;
        const int mm_ring_req =
            resolve_rs_int_env("PACE_RS_MM_RING", /*default_val=*/0, /*max_val=*/16);
        const bool mm_ring_valid =
            (mm_ring_req >= 2) && (mm_ring_req <= 16) &&
            (((sm_nvl_total_bytes / static_cast<size_t>(mm_ring_req)) & ~size_t(31)) >=
             static_cast<size_t>(num_local_ranks) * 256ULL);
        const int mm_ring = mm_ring_valid ? mm_ring_req : 0;
        const bool mm_l2_hot =
            (resolve_rs_int_env("PACE_RS_MM_L2_HOT", /*default_val=*/1, /*max_val=*/1) != 0);
        const int mm_sms_req = resolve_rs_int_env("PACE_RS_MM_SMS", /*default_val=*/0, /*max_val=*/num_sms);
        const int mm_active_sms = (mm_sms_req > 0) ? std::min<int>(mm_sms_req, num_sms) : num_sms;

        const bool mm_use_pc_pre = (mm_opt == 0) ? (num_nodes == 1 && nvl_ring >= 2) : (nvl_ring >= 2);
        const int device_smem = pace::jit::get_device_smem_bytes();
        const int default_tma_prods = (num_nodes == 1 && num_local_ranks >= 4) ? 2 : 1;
        const int mm_tma_prods_req =
            resolve_rs_int_env("PACE_RS_MM_TMA_PRODS", /*default_val=*/default_tma_prods, /*max_val=*/4);
        int mm_tma_prods = (mm_tma_prods_req >= 4) ? 4 : ((mm_tma_prods_req >= 2) ? 2 : 1);
        if (mm_tma_prods > num_local_ranks) {
            mm_tma_prods = (num_local_ranks >= 2) ? 2 : 1;
        }
        int mm_chunk_bytes = kChunkBytes;
        int mm_stages = 0;
        if (mm_opt == 4 && mm_use_pc_pre) {
            const int mm_static_reserve = single_tensor ? 4096 : 12288;
            const int usable_mm_smem =
                (device_smem > mm_static_reserve + 256) ? (device_smem - mm_static_reserve - 256) : 0;
            if (mm_tma_prods == 4) {
                if (usable_mm_smem >= 4 * 3 * 16384) {
                    mm_chunk_bytes = 16384;
                    mm_stages = 3;
                } else {
                    mm_tma_prods = 2;
                }
            }
            if (mm_tma_prods == 2 && mm_stages == 0) {
                if (usable_mm_smem >= 2 * 4 * 16384) {
                    mm_chunk_bytes = 16384;
                    mm_stages = 4;
                } else if (usable_mm_smem >= 2 * 3 * 16384) {
                    mm_chunk_bytes = 16384;
                    mm_stages = 3;
                } else {
                    mm_tma_prods = 1;
                }
            }
            if (mm_tma_prods == 1 && mm_stages == 0) {
                if (usable_mm_smem >= 8 * 16384) {
                    mm_chunk_bytes = 16384;
                    mm_stages = 8;
                } else if (usable_mm_smem >= 4 * 16384) {
                    mm_chunk_bytes = 16384;
                    mm_stages = 4;
                } else {
                    mm_opt = 1;
                }
            }
        }
        const bool mm_use_tma_stage_req =
            (mm_opt == 2) && (num_nodes == 1) && (nvl_ring >= 2) && wire_bf16 && (!use_mul);
        constexpr int kRsMmTmaSmemBytes = 256 + 6 * 16384;
        if (mm_use_tma_stage_req && device_smem < (kRsMmTmaSmemBytes + 16384)) {
            mm_opt = 1;
        }
        const bool mm_use_pc = (mm_opt == 0) ? (num_nodes == 1 && nvl_ring >= 2) : (nvl_ring >= 2);
        const bool mm_use_tma_v3 =
            (mm_opt == 4) && mm_use_pc && (mm_stages >= 3) &&
            (mm_chunk_bytes == 16384 || mm_chunk_bytes == 32768);
        const bool mm_use_tma_stage =
            (mm_opt == 2) && (num_nodes == 1) && (nvl_ring >= 2) && wire_bf16 && (!use_mul);
        const bool mm_compact_pc = (num_nodes == 1) && (nvl_ring >= 2) && (num_local_ranks <= 4);
        const int mm_cons_req =
            mm_use_tma_v3
                ? resolve_rs_int_env("PACE_RS_MM_CONS_THREADS", /*default_val=*/0, /*max_val=*/512)
                : 0;
        const int mm_cons_auto_v3 =
            (num_nodes == 1)
                ? ((mm_tma_prods == 4) ? 512 : ((mm_tma_prods == 2) ? 448 : 480))
                : 384;
        const int mm_cons_v3_cfg =
            (mm_cons_req >= 128) ? ((mm_cons_req / 32) * 32) : mm_cons_auto_v3;
        const int mm_prod_threads =
            !mm_use_pc ? 256 :
            (mm_opt == 0) ? (mm_compact_pc ? 128 : 256) :
            (mm_opt == 7) ? 384 :
            (mm_opt >= 5) ? 256 :
            mm_use_tma_v3 ? (mm_tma_prods * 32) :
            mm_use_tma_stage ? 64 :
            (num_nodes == 1)
                ? ((num_local_ranks > 4)
                       ? 256
                       : ((mm_opt == 3) ? 256 : 128))
                : ((mm_opt == 2) ? 256 : 128);
        const int mm_cons_threads =
            !mm_use_pc ? 256 :
            (mm_opt == 0) ? (mm_compact_pc ? 128 : 256) :
            (mm_opt == 6) ? 512 :
            (mm_opt >= 5) ? 384 :
            mm_use_tma_v3 ? mm_cons_v3_cfg :
            mm_use_tma_stage ? ((num_local_ranks > 4) ? 384 : 256) :
            (num_nodes == 1)
                ? ((num_local_ranks > 4)
                       ? ((mm_opt == 3) ? 256 : 384)
                       : 256)
                : ((mm_opt == 3) ? 384 : 256);
        const unsigned int rs_mm_threads = mm_use_pc
            ? static_cast<unsigned int>(mm_prod_threads + mm_cons_threads)
            : static_cast<unsigned int>(kRsMultimemThreads);
        const int rs_mm_smem_bytes =
            mm_use_tma_v3 ? (256 + mm_tma_prods * mm_stages * mm_chunk_bytes)
                          : (mm_use_tma_stage ? kRsMmTmaSmemBytes : 0);

        const size_t mm_unfolded_sub_bytes =
            (full_slot_bytes / static_cast<size_t>(num_local_ranks)) & ~size_t(15);
        const bool mm_need_fold_for_sub =
            (mm_sub_kb > 0) && (static_cast<size_t>(mm_sub_kb) * 1024ULL > mm_unfolded_sub_bytes);
        const bool mm_can_fold = (nvl_ring >= 4) && ((nvl_ring & 1) == 0);
        const bool mm_auto_ring8_nlr4 =
            (num_nodes == 1) && (num_local_ranks <= 4) && (mm_opt == 4) &&
            (sm_nvl_total_bytes >= static_cast<size_t>(num_local_ranks) * 262144ULL * 8ULL);
        const bool mm_fold_slot = mm_can_fold && (
            ((mm_opt >= 1) && (num_nodes == 1) && (num_local_ranks > 8) && (mm_unfolded_sub_bytes < 131072ULL)) ||
            ((mm_opt == 4) && (num_nodes == 1) && (num_local_ranks > 4) && (mm_unfolded_sub_bytes < 131072ULL)) ||
            mm_need_fold_for_sub);
        const int mm_nvl_ring =
            (mm_ring >= 2) ? mm_ring : (mm_auto_ring8_nlr4 ? 8 : (mm_fold_slot ? (nvl_ring / 2) : nvl_ring));
        const size_t mm_ps_sig_slots =
            static_cast<size_t>(mm_nvl_ring) * static_cast<size_t>(num_local_ranks);
        const size_t mm_ps_per_sm_sig_bytes =
            (((mm_ps_sig_slots * 2ULL * sizeof(uint32_t) + 2ULL * sizeof(uint64_t)) + 127ULL) / 128ULL) * 128ULL;
        const bool mm_per_shard_fits =
            (num_nodes == 1) && mm_use_tma_v3 && (mm_tma_prods == 1) &&
            (static_cast<size_t>(num_sms) * mm_ps_per_sm_sig_bytes <= 262144ULL);
        const bool mm_per_shard =
            mm_per_shard_fits &&
            (resolve_rs_int_env("PACE_RS_MM_PER_SHARD", /*default_val=*/0, /*max_val=*/1) != 0);
        const int mm_shard_group =
            mm_per_shard
                ? std::max<int>(1, resolve_rs_int_env("PACE_RS_MM_SHARD_GROUP", /*default_val=*/1, /*max_val=*/16))
                : 1;
        const bool mm_min_poll_eligible =
            (num_nodes == 1) && (arch_major >= 9) && mm_use_pc && (!mm_per_shard) && (!mm_use_tma_stage);
        const bool mm_min_poll =
            mm_min_poll_eligible &&
            (resolve_rs_int_env("PACE_RS_MM_MIN_POLL", /*default_val=*/0, /*max_val=*/1) != 0);
        const bool mm_gin_split_ctx =
            (num_nodes > 1) &&
            (resolve_rs_int_env("PACE_RS_GIN_SPLIT_CTX", /*default_val=*/0, /*max_val=*/1) != 0);

        std::string tag = std::format(
            "pace_rs_mm_v10_i{}_w{}_m{}_o{}_s{}_nl{}_nr{}_wg{}_nv{}_rr{}_sb{}_sm{}_mo{}_go{}_ms{}_cb{}_st{}_ps{}_sg{}_gs{}_mr{}_l{}_tp{}_ct{}_mp{}",
            in_is_bf16 ? 1 : 0, wire_bf16 ? 1 : 0, use_mul ? 1 : 0, out_mode,
            single_tensor ? 1 : 0, num_local_ranks, num_ranks, use_wg ? 1 : 0,
            nvl_ring, rdma_ring, slot_bytes, num_sms, mm_opt, gin_opt,
            mm_sub_kb, mm_chunk_bytes, mm_stages,
            mm_per_shard ? 1 : 0, mm_shard_group, mm_gin_split_ctx ? 1 : 0,
            mm_ring, mm_l2_hot ? 1 : 0,
            mm_use_tma_v3 ? mm_tma_prods : 1,
            mm_use_tma_v3 ? mm_cons_v3_cfg : 0,
            mm_min_poll ? 1 : 0);
        if (gin_sig_base > 0u) {
            tag += std::format("_gb{}", gin_sig_base);
        }
        HOST_ASSERT(tag.size() < 160);

        std::string source = (gin_sig_base > 0u)
            ? std::format("#define PACE_RS_GIN_SIG_BASE {}u\n", gin_sig_base)
            : std::string{};
        source += build_rs_cfg_preamble(
            in_is_bf16, wire_bf16, use_mul, out_mode,
            /*aligned=*/true, single_tensor,
            num_local_ranks, num_ranks, num_nodes,
            use_wg, kRSRingWarpGroups, /*active_wg=*/1, /*tma_wg=*/1, nvl_ring, rdma_ring,
            slot_bytes, mm_chunk_bytes, mm_stages,
            /*use_f8=*/false, /*direct16=*/false, /*use_hypernode_direct=*/false, num_sms,
            /*tma_opt=*/0, mm_opt, /*rdma_opt=*/0, gin_opt, /*ring_sub_kb=*/0, /*ring_bidir=*/false,
            mm_sub_kb, /*ring_win=*/0, /*rdma_direct=*/false, /*rdma_sub_kb=*/0,
            mm_per_shard, mm_shard_group,
            /*peer_pull=*/false, /*peer_pull_sub_kb=*/0, /*peer_pull_prod_stages=*/3,
            /*peer_pull_prod_chunk_bytes=*/8192, mm_gin_split_ctx, /*rdma_ooo=*/false, /*rdma_comp_warps=*/0,
            mm_ring, mm_l2_hot,
            /*nlr4_thread_ring=*/false, /*nlr4_bidir=*/false, /*nlr4_sub_kb=*/0,
            /*rdma_direct_thr=*/false, /*rdma_direct_threads=*/256, /*rdma_ring_thr=*/false,
            /*rdma_ring_lead64=*/false,
            mm_use_tma_v3 ? mm_tma_prods : 1,
            mm_use_tma_v3 ? mm_cons_v3_cfg : 0,
            mm_min_poll);
        source += "#include <pace_jit/rs/rs_multimem_kernel.cuh>\n";

        const auto kernel = rt.compile(tag, source);
        const void* in_ptr_arg = reinterpret_cast<const void*>(single_in_addr);
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = rs_mm_smem_bytes,
                .grid_dim = dim3(static_cast<unsigned int>(mm_active_sms), 1, 1),
                .block_dim = dim3(rs_mm_threads, 1, 1),
            },
            extra_mul,
            extra_post_mul,
            in_ptr_arg,
            single_per_rank_elems,
            args,
            nargs,
            out_ptr,
            gin_win,
            gin_win_ptr,
            gmem_barrier,
            multimem_ptr,
            buffer_bytes,
            round_n,
            rank,
            devComm,
            arrival_sig_base,
            cuda_device_id);
        return;
    }

    const bool tma_eligible =
        (backend == pace::jit::KernelBackend::TMA) &&
        (arch_major >= 9) &&
        all_tma_aligned &&
        (total_tma_per_rank_elems > 0) &&
        ((out_addr % 16ULL) == 0) &&
        (slot_bytes >= static_cast<size_t>(kChunkBytes));

    const bool use_hypernode_direct = resolve_rs_hypernode_direct(
        num_local_ranks, num_nodes, nvl_ring, in_is_bf16, out_is_bf16, tma_eligible);
    if (use_hypernode_direct) {
        const size_t table_bytes = ((static_cast<size_t>(num_local_ranks) * sizeof(uint64_t) + 127ULL) / 128ULL) * 128ULL;
        const size_t header = std::max<size_t>(1024ULL, table_bytes);
        const size_t need_bytes = header
            + (static_cast<size_t>(num_sms) * static_cast<size_t>(kRSRingWarpGroups) * static_cast<size_t>(nvl_ring) * 2ULL
               + static_cast<size_t>(num_sms) * static_cast<size_t>(kRSRingWarpGroups)) * sizeof(uint64_t);
        HOST_ASSERT(need_bytes <= 1ULL * 1024ULL * 1024ULL);
        if (num_nodes == 1) {
            const size_t peer_need_bytes =
                static_cast<size_t>(num_sms) * (2ULL * static_cast<size_t>(num_local_ranks) + 1ULL) * sizeof(uint64_t);
            HOST_ASSERT(peer_need_bytes <= 1ULL * 1024ULL * 1024ULL);
        }
    }

    if (tma_eligible) {
        const int tma_opt = resolve_rs_int_env("PACE_RS_TMA_OPT", /*default_val=*/1, /*max_val=*/3);
        const int rdma_opt = resolve_rs_int_env("PACE_RS_RDMA_OPT", /*default_val=*/1, /*max_val=*/4);
        const int gin_opt = (num_nodes > 1)
                                ? resolve_rs_int_env("PACE_RS_GIN_OPT", /*default_val=*/2, /*max_val=*/2)
                                : 0;
        const int ring_sub_kb = resolve_rs_int_env("PACE_RS_RING_SUB_KB", /*default_val=*/0, /*max_val=*/512);
        const int rdma_sub_kb = resolve_rs_int_env("PACE_RS_RDMA_SUB_KB", /*default_val=*/0, /*max_val=*/1024);
        const bool is_pure_rdma = (num_nodes > 1) && (num_local_ranks == 1);

        const int rdma_direct_max_mb =
            is_pure_rdma
                ? resolve_rs_int_env("PACE_RS_RDMA_DIRECT_MAX_MB", /*default_val=*/32, /*max_val=*/256)
                : 0;
        const size_t per_sm_rdma_half_bytes =
            (use_wg ? static_cast<size_t>(kRSRingWarpGroups) : 1ULL) *
            static_cast<size_t>(std::max<int>(0, rdma_ring)) * slot_bytes;
        const bool rdma_direct_fits =
            is_pure_rdma && (num_nodes <= 16) &&
            (per_sm_rdma_half_bytes >= static_cast<size_t>(num_nodes - 1) * static_cast<size_t>(kChunkBytes)) &&
            ((2ULL * 1024ULL * 1024ULL + static_cast<size_t>(num_sms) * sizeof(uint64_t)) <= 3ULL * 1024ULL * 1024ULL);
        const bool rdma_direct =
            rdma_direct_fits && (rdma_direct_max_mb > 0) &&
            (total_in_bytes <= static_cast<size_t>(rdma_direct_max_mb) * 1024ULL * 1024ULL);

        const int device_smem = pace::jit::get_device_smem_bytes();
        const bool direct_active = use_hypernode_direct && (num_local_ranks >= 2);
        const int in_chunk_bytes = (in_is_bf16 && !wire_bf16 && !direct_active) ? (kChunkBytes / 2) : kChunkBytes;
        const int stage_bytes = kChunkBytes + in_chunk_bytes;
        const int static_smem_reserve = single_tensor ? 4096 : (4096 + 8192);
        const int usable_smem = device_smem > static_smem_reserve ? (device_smem - static_smem_reserve) : device_smem;

        int tma_num_wg = (use_wg && num_ranks > 1) ? 2 : 1;
        if (is_pure_rdma && (rdma_opt >= 1 || rdma_direct)) {
            tma_num_wg = 1;
        }
        if (tma_num_wg == 2 && (usable_smem / 2 - 256) < 2 * stage_bytes) {
            tma_num_wg = 1;
        }
        const int max_stages = (usable_smem / tma_num_wg - 256) / stage_bytes;
        const bool half_in_chunk = (in_chunk_bytes == (kChunkBytes / 2));
        const int target_stages = (tma_num_wg == 2)
                                      ? (half_in_chunk ? 4 : 3)
                                      : (half_in_chunk ? 8 : 6);
        int stages = std::max<int>(2, std::min<int>(target_stages, max_stages));
        int smem_bytes = tma_num_wg * (256 + stages * stage_bytes);

        const bool ring_bidir =
            (num_nodes == 1) && (num_local_ranks >= 2) && (!use_hypernode_direct) &&
            (tma_num_wg == 2) && use_wg && (kRSRingWarpGroups >= 3) && (nvl_ring >= 2) &&
            (resolve_rs_int_env("PACE_RS_RING_BIDIR", /*default_val=*/0, /*max_val=*/1) != 0);
        if (ring_bidir) {
            const size_t bidir_need_bytes =
                (static_cast<size_t>(num_sms) * 6ULL + static_cast<size_t>(num_sms)) * sizeof(uint64_t);
            HOST_ASSERT(bidir_need_bytes <= 1ULL * 1024ULL * 1024ULL);
        }

        // B-W4-2: 1-Hop L2-Hot Peer-Pull RS for single-node 2 <= num_local_ranks <= 4.
        const bool peer_pull_topo =
            (num_nodes == 1) && (num_local_ranks >= 2) && (num_local_ranks <= 4) &&
            (!use_hypernode_direct) && (!ring_bidir) && (nvl_ring >= 1);
        const int pp_peers = (num_local_ranks >= 2) ? (num_local_ranks - 1) : 1;
        const size_t pp_per_sm_nvl_bytes =
            (use_wg ? static_cast<size_t>(kRSRingWarpGroups) : 1ULL) *
            static_cast<size_t>(std::max<int>(0, nvl_ring)) * slot_bytes;
        const size_t pp_sig_need_bytes =
            static_cast<size_t>(num_sms) * (2ULL * static_cast<size_t>(num_local_ranks) + 1ULL) * sizeof(uint64_t);
        const int pp_in_stride = (in_is_bf16 && !wire_bf16) ? (kChunkBytes / 2) : kChunkBytes;
        const int pp_stage_bytes = pp_peers * kChunkBytes + pp_in_stride;
        int pp_pull_stages = 0;
        int pp_prod_stages = 3;
        int pp_prod_chunk_bytes = 8192;
        if (peer_pull_topo) {
            if (usable_smem >= 256 + 3 * pp_stage_bytes + 3 * 16384) {
                pp_pull_stages = 3;
                pp_prod_stages = 3;
                pp_prod_chunk_bytes = 16384;
            } else if (usable_smem >= 256 + 3 * pp_stage_bytes + 3 * 8192) {
                pp_pull_stages = 3;
                pp_prod_stages = 3;
                pp_prod_chunk_bytes = 8192;
            } else if (usable_smem >= 256 + 2 * pp_stage_bytes + 4 * 16384) {
                pp_pull_stages = 2;
                pp_prod_stages = 4;
                pp_prod_chunk_bytes = 16384;
            } else if (usable_smem >= 256 + 2 * pp_stage_bytes + 3 * 8192) {
                pp_pull_stages = 2;
                pp_prod_stages = 3;
                pp_prod_chunk_bytes = 8192;
            }
        }
        const bool peer_pull_fits =
            peer_pull_topo && (pp_pull_stages >= 2) &&
            (pp_per_sm_nvl_bytes >= 2ULL * static_cast<size_t>(pp_peers) * static_cast<size_t>(kChunkBytes)) &&
            (pp_sig_need_bytes <= 512ULL * 1024ULL);
        const bool peer_pull =
            peer_pull_fits &&
            (resolve_rs_int_env("PACE_RS_PEER_PULL", /*default_val=*/0, /*max_val=*/1) != 0);
        const int peer_pull_sub_kb =
            peer_pull
                ? resolve_rs_int_env("PACE_RS_PEER_PULL_SUB_KB", /*default_val=*/0, /*max_val=*/512)
                : 0;
        if (peer_pull) {
            tma_num_wg = 1;
            stages = pp_pull_stages;
            smem_bytes = 256 + pp_pull_stages * pp_stage_bytes + pp_prod_stages * pp_prod_chunk_bytes;
        }

        const int ring_win_env = resolve_rs_int_env("PACE_RS_RING_WIN", /*default_val=*/0, /*max_val=*/8);
        const bool nlr4_thr_ring_topo =
            (num_nodes == 1) && (num_local_ranks >= 2) && (num_local_ranks <= 4) &&
            (!use_hypernode_direct) && (!ring_bidir) && (!peer_pull) && (nvl_ring >= 1) &&
            (ring_win_env == 0);
        const size_t thr_ring_sig_need_bytes =
            static_cast<size_t>(num_sms) * 6ULL * sizeof(uint64_t);
        const int nlr4_thr_ring_env =
            (std::getenv("PACE_RS_NLR4_THREAD_RING") != nullptr)
                ? resolve_rs_int_env("PACE_RS_NLR4_THREAD_RING", /*default_val=*/0, /*max_val=*/1)
                : resolve_rs_int_env("PACE_RS_RING_THREAD", /*default_val=*/0, /*max_val=*/1);
        const bool nlr4_thread_ring =
            nlr4_thr_ring_topo &&
            (thr_ring_sig_need_bytes <= 256ULL * 1024ULL) &&
            (nlr4_thr_ring_env != 0);
        const bool nlr4_bidir =
            nlr4_thread_ring &&
            (resolve_rs_int_env("PACE_RS_NLR4_BIDIR", /*default_val=*/0, /*max_val=*/1) != 0);
        const int nlr4_sub_kb =
            nlr4_thread_ring
                ? resolve_rs_int_env("PACE_RS_NLR4_SUB_KB", /*default_val=*/0, /*max_val=*/512)
                : 0;

        const bool mode2_ring_eligible =
            (num_nodes == 1) && (num_local_ranks >= 2) && (!use_hypernode_direct) &&
            (!ring_bidir) && (!peer_pull) && (!nlr4_thread_ring) && (nvl_ring >= 2);
        const int ring_win = mode2_ring_eligible ? ring_win_env : 0;

        const int default_gin_split_ctx = is_pure_rdma ? 1 : 0;
        const bool gin_split_ctx =
            (num_nodes > 1) &&
            (static_cast<uint32_t>(devComm.ginContextCount) >= 2u * static_cast<uint32_t>(active_sms)) &&
            (resolve_rs_int_env("PACE_RS_GIN_SPLIT_CTX", /*default_val=*/default_gin_split_ctx, /*max_val=*/1) != 0);
        const bool gin_skip_credit_safe =
            (num_nodes > 1) && (rdma_ring * std::max<int>(1, num_nodes - 1) < 512);
        // Keep default 0: unconditional SKIP_AVAILABILITY_CHECK skips SCQ polling
        // and overflows the 1024-WQE send queue on sustained runs.
        const int default_gin_skip_credit = 0;
        const bool gin_skip_credit =
            gin_skip_credit_safe &&
            (resolve_rs_int_env("PACE_RS_GIN_SKIP_CREDIT", /*default_val=*/default_gin_skip_credit, /*max_val=*/1) != 0);
        const uint32_t base_gin_sigs =
            (static_cast<uint32_t>(kRSRingWarpGroups) + 1u) * 2u * static_cast<uint32_t>(std::max<int>(1, num_sms));
        const uint32_t ooo_need_sigs =
            gin_sig_base + base_gin_sigs + static_cast<uint32_t>(num_nodes) * static_cast<uint32_t>(std::max<int>(1, num_sms));
        const uint32_t pw_need_sigs =
            ooo_need_sigs + 4u * static_cast<uint32_t>(std::max<int>(1, num_sms));
        const bool rdma_ooo_fits =
            rdma_direct &&
            (devComm.ginSignalCount > 0) &&
            (static_cast<uint32_t>(devComm.ginSignalCount) >= ooo_need_sigs) &&
            ((2ULL * 1024ULL * 1024ULL + 2ULL * static_cast<size_t>(num_sms) * sizeof(uint64_t)) <= 3ULL * 1024ULL * 1024ULL);
        const bool rdma_pw_fits =
            rdma_ooo_fits && (static_cast<uint32_t>(devComm.ginSignalCount) >= pw_need_sigs);
        const int rdma_ooo_env =
            (std::getenv("PACE_RS_RDMA_DIRECT_OOO") != nullptr)
                ? resolve_rs_int_env("PACE_RS_RDMA_DIRECT_OOO", /*default_val=*/0, /*max_val=*/1)
                : resolve_rs_int_env("PACE_RS_RDMA_OOO", /*default_val=*/0, /*max_val=*/1);
        const bool rdma_ooo = rdma_ooo_fits && (rdma_ooo_env != 0);
        const bool rdma_direct_thr =
            rdma_direct && (!rdma_ooo) &&
            (resolve_rs_int_env("PACE_RS_RDMA_DIRECT_THR", /*default_val=*/1, /*max_val=*/1) != 0);
        const int rdma_direct_threads_req =
            rdma_direct_thr
                ? resolve_rs_int_env("PACE_RS_RDMA_DIRECT_THREADS", /*default_val=*/512, /*max_val=*/512)
                : 256;
        const int rdma_direct_threads = (rdma_direct_threads_req >= 512) ? 512 : 256;
        const bool rdma_direct_pipe =
            rdma_direct_thr &&
            (resolve_rs_int_env("PACE_RS_RDMA_DIRECT_PIPE", /*default_val=*/1, /*max_val=*/1) != 0);
        const bool rdma_direct_pw =
            rdma_direct_thr && rdma_pw_fits &&
            (resolve_rs_int_env("PACE_RS_RDMA_DIRECT_PW", /*default_val=*/1, /*max_val=*/1) != 0);
        const int default_rdma_dir_sub_kb =
            (total_in_bytes <= 32ULL * 1024ULL * 1024ULL) ? 64 : 128;
        const int rdma_direct_sub_kb =
            rdma_direct_thr
                ? resolve_rs_int_env("PACE_RS_RDMA_DIRECT_SUB_KB", /*default_val=*/default_rdma_dir_sub_kb, /*max_val=*/512)
                : 0;
        const int rdma_direct_smem_bytes =
            (rdma_direct_thr && (rdma_direct_pipe || rdma_direct_pw))
                ? ((device_smem >= 131072 + 16384) ? 131072 : ((device_smem >= 65536 + 16384) ? 65536 : 0))
                : 0;
        const int default_rdma_ring_dt = 1;
        const int rdma_ring_thr_env =
            is_rs_env_explicit("PACE_RS_RDMA_RING_DT")
                ? resolve_rs_int_env("PACE_RS_RDMA_RING_DT", /*default_val=*/default_rdma_ring_dt, /*max_val=*/1)
                : (is_rs_env_explicit("PACE_RS_RDMA_RING_DIRECT_THR")
                       ? resolve_rs_int_env("PACE_RS_RDMA_RING_DIRECT_THR", /*default_val=*/default_rdma_ring_dt, /*max_val=*/1)
                       : resolve_rs_int_env("PACE_RS_RDMA_RING_THR", /*default_val=*/default_rdma_ring_dt, /*max_val=*/1));
        const bool rdma_ring_thr =
            is_pure_rdma && (!rdma_direct) && (rdma_ring_thr_env != 0);
        const bool rdma_ring_dt_2wg =
            rdma_ring_thr && use_wg && (kRSRingWarpGroups >= 2) &&
            (resolve_rs_int_env("PACE_RS_RDMA_DT_2WG", /*default_val=*/1, /*max_val=*/1) != 0);
        const int rdma_ring_dt_threads_req =
            (rdma_ring_thr && !rdma_ring_dt_2wg)
                ? resolve_rs_int_env("PACE_RS_RDMA_RING_DT_THREADS", /*default_val=*/256, /*max_val=*/512)
                : 256;
        const int rdma_ring_dt_threads = (rdma_ring_dt_threads_req >= 512) ? 512 : 256;
        const bool rdma_ring_pw =
            rdma_ring_thr &&
            (resolve_rs_int_env("PACE_RS_RDMA_RING_PW", /*default_val=*/1, /*max_val=*/1) != 0);
        const int default_rdma_ring_lead64 = 0;
        const bool rdma_ring_lead64 =
            rdma_ring_thr &&
            (resolve_rs_int_env("PACE_RS_RDMA_RING_LEAD64", /*default_val=*/default_rdma_ring_lead64, /*max_val=*/1) != 0);
        const bool rdma_ring_tail64 =
            rdma_ring_thr &&
            (resolve_rs_int_env("PACE_RS_RDMA_RING_TAIL64", /*default_val=*/0, /*max_val=*/1) != 0);
        const int rdma_lead_kb =
            (is_pure_rdma && (!rdma_direct) && (!rdma_ring_thr))
                ? resolve_rs_int_env("PACE_RS_RDMA_LEAD_KB", /*default_val=*/0, /*max_val=*/256)
                : 0;
        const bool rdma_agg =
            rdma_direct_thr &&
            (resolve_rs_int_env("PACE_RS_RDMA_AGG", /*default_val=*/0, /*max_val=*/1) != 0);
        const bool rdma_no_exit_ack =
            is_pure_rdma &&
            (resolve_rs_int_env("PACE_RS_RDMA_NO_EXIT_ACK", /*default_val=*/1, /*max_val=*/1) != 0);
        const int default_rdma_ring_ginpw =
            (rdma_ring_thr && total_in_bytes > 96ULL * 1024ULL * 1024ULL) ? 1 : 0;
        const bool rdma_ring_ginpw =
            is_pure_rdma && (!rdma_direct) &&
            (resolve_rs_int_env("PACE_RS_RDMA_RING_GINPW", /*default_val=*/default_rdma_ring_ginpw, /*max_val=*/1) != 0);
        if (nlr4_thread_ring || rdma_ring_thr) {
            tma_num_wg = 1;
            smem_bytes = 0;
        } else if (rdma_direct_thr) {
            tma_num_wg = 1;
            smem_bytes = rdma_direct_smem_bytes;
        }
        const bool rdma_tma_ring_ginpw_active =
            is_pure_rdma && (!rdma_direct) && (!rdma_ring_thr) && rdma_ring_ginpw && (tma_num_wg == 1);
        const int rdma_comp_req =
            is_pure_rdma
                ? resolve_rs_int_env("PACE_RS_RDMA_COMP_WARPS", /*default_val=*/0, /*max_val=*/8)
                : 0;
        const int rdma_comp_warps =
            is_pure_rdma
                ? ((rdma_comp_req == 8) ? 8 : ((rdma_comp_req == 4) ? 4 : (rdma_direct ? 8 : 0)))
                : 0;

        const int rdma_eff_comp_warps =
            (rdma_comp_warps == 8)
                ? 8
                : ((rdma_comp_warps == 4)
                       ? 4
                       : ((rdma_direct && rdma_opt >= 2) ? 8 : ((rdma_opt >= 1 || rdma_direct) ? 4 : 2)));
        const int eff_comp_warps =
            is_pure_rdma
                ? rdma_eff_comp_warps
                : ((tma_opt == 2) ? 8 : ((tma_opt >= 1 || ring_win > 0) ? 4 : 2));
        const int tma_wg_threads = (2 + eff_comp_warps) * 32;
        const int tma_cta_threads =
            nlr4_thread_ring ? 512 :
            rdma_direct_pw ? 416 :
            rdma_direct_thr ? rdma_direct_threads :
            rdma_ring_thr ? ((rdma_ring_dt_2wg ? 2 : 1) * (rdma_ring_dt_threads + (rdma_ring_pw ? 32 : 0))) :
            peer_pull ? 352 :
            rdma_tma_ring_ginpw_active ? (tma_wg_threads + 32) :
            (tma_num_wg * tma_wg_threads);
        const int tma_active_sms = (is_pure_rdma && (!rdma_direct) && (rdma_opt == 4))
                                       ? std::min<int>(active_sms, 8)
                                       : active_sms;

        const uint32_t tma_flag_mask =
            ((in_is_bf16 ? 1u : 0u) << 0u) |
            ((wire_bf16 ? 1u : 0u) << 1u) |
            ((use_mul ? 1u : 0u) << 2u) |
            ((single_tensor ? 1u : 0u) << 3u) |
            ((use_wg ? 1u : 0u) << 4u) |
            ((use_hypernode_direct ? 1u : 0u) << 5u) |
            ((ring_bidir ? 1u : 0u) << 6u) |
            ((rdma_direct ? 1u : 0u) << 7u) |
            ((peer_pull ? 1u : 0u) << 8u) |
            ((gin_split_ctx ? 1u : 0u) << 9u) |
            ((rdma_ooo ? 1u : 0u) << 10u) |
            ((nlr4_thread_ring ? 1u : 0u) << 11u) |
            ((nlr4_bidir ? 1u : 0u) << 12u) |
            ((rdma_direct_thr ? 1u : 0u) << 13u) |
            ((rdma_ring_thr ? 1u : 0u) << 14u) |
            ((rdma_ring_lead64 ? 1u : 0u) << 15u) |
            ((rdma_direct_pipe ? 1u : 0u) << 16u) |
            ((rdma_agg ? 1u : 0u) << 17u) |
            ((rdma_direct_pw ? 1u : 0u) << 18u) |
            ((rdma_ring_pw ? 1u : 0u) << 19u) |
            ((rdma_no_exit_ack ? 1u : 0u) << 20u) |
            ((rdma_ring_ginpw ? 1u : 0u) << 21u) |
            ((rdma_ring_tail64 ? 1u : 0u) << 22u) |
            (((rdma_ring_thr && rdma_ring_dt_threads >= 512) ? 1u : 0u) << 23u) |
            ((gin_skip_credit ? 1u : 0u) << 24u) |
            ((rdma_ring_dt_2wg ? 1u : 0u) << 25u);
        const uint32_t tma_cfg_mask =
            (static_cast<uint32_t>(out_mode & 3) << 0u) |
            (static_cast<uint32_t>(tma_num_wg & 3) << 2u) |
            (static_cast<uint32_t>(stages & 15) << 4u) |
            (static_cast<uint32_t>(tma_opt & 3) << 8u) |
            (static_cast<uint32_t>((is_pure_rdma ? rdma_opt : 0) & 7) << 10u) |
            (static_cast<uint32_t>(gin_opt & 3) << 13u) |
            (static_cast<uint32_t>(ring_win & 15) << 15u) |
            (static_cast<uint32_t>((peer_pull ? pp_prod_stages : 0) & 7) << 19u) |
            (static_cast<uint32_t>(rdma_comp_warps & 15) << 22u) |
            (static_cast<uint32_t>((rdma_direct_thr ? (rdma_direct_threads >> 8) : 0) & 3) << 26u) |
            (static_cast<uint32_t>((peer_pull ? (pp_prod_chunk_bytes >> 13) : 0) & 3) << 28u) |
            (static_cast<uint32_t>((rdma_direct_smem_bytes >> 16) & 3) << 30u);
        const uint64_t tma_kb_mask =
            (static_cast<uint64_t>(ring_sub_kb & 0x3FF) << 0u) |
            (static_cast<uint64_t>((is_pure_rdma ? rdma_sub_kb : 0) & 0x7FF) << 10u) |
            (static_cast<uint64_t>(peer_pull_sub_kb & 0x3FF) << 21u) |
            (static_cast<uint64_t>(nlr4_sub_kb & 0x3FF) << 31u) |
            (static_cast<uint64_t>(rdma_direct_sub_kb & 0x3FF) << 41u) |
            (static_cast<uint64_t>(rdma_lead_kb & 0x1FF) << 51u);
        std::string tag = std::format(
            "pace_rs_tma_v13_l{}_r{}_v{}_d{}_s{:x}_m{}_f{:x}_c{:x}_k{:x}",
            num_local_ranks, num_ranks, nvl_ring, rdma_ring, slot_bytes, num_sms,
            tma_flag_mask, tma_cfg_mask, tma_kb_mask);
        if (gin_sig_base > 0u) {
            tag += std::format("_gb{}", gin_sig_base);
        }
        HOST_ASSERT(tag.size() < 140);

        std::string source = (gin_sig_base > 0u)
            ? std::format("#define PACE_RS_GIN_SIG_BASE {}u\n", gin_sig_base)
            : std::string{};
        source += build_rs_cfg_preamble(
            in_is_bf16, wire_bf16, use_mul, out_mode,
            /*aligned=*/true, single_tensor,
            num_local_ranks, num_ranks, num_nodes,
            use_wg, kRSRingWarpGroups, active_wg, tma_num_wg, nvl_ring, rdma_ring,
            slot_bytes, kChunkBytes, stages,
            /*use_f8=*/false, /*direct16=*/false, use_hypernode_direct, num_sms,
            tma_opt, /*mm_opt=*/0, is_pure_rdma ? rdma_opt : 0, gin_opt, ring_sub_kb, ring_bidir,
            /*mm_sub_kb=*/0, ring_win, rdma_direct, is_pure_rdma ? rdma_sub_kb : 0,
            /*mm_per_shard=*/false, /*mm_shard_group=*/1,
            peer_pull, peer_pull_sub_kb, pp_prod_stages, pp_prod_chunk_bytes,
            gin_split_ctx, rdma_ooo, rdma_comp_warps,
            /*mm_ring=*/0, /*mm_l2_hot=*/true,
            nlr4_thread_ring, nlr4_bidir, nlr4_sub_kb,
            rdma_direct_thr, rdma_direct_threads, rdma_ring_thr, rdma_ring_lead64,
            /*mm_tma_prods=*/1, /*mm_cons_threads=*/0, /*mm_min_poll=*/false,
            rdma_direct_sub_kb, rdma_direct_pipe, rdma_direct_smem_bytes, rdma_lead_kb, rdma_agg,
            rdma_direct_pw, rdma_ring_pw, rdma_no_exit_ack, rdma_ring_ginpw,
            rdma_ring_tail64, rdma_ring_dt_threads, gin_skip_credit, rdma_ring_dt_2wg);
        source += "#include <pace_jit/rs/rs_tma_ring_kernel.cuh>\n";

        if (is_pure_rdma) {
            const RsRdmaDirtyKind cur_kind =
                !rdma_direct ? (rdma_ring_dt_2wg ? RsRdmaDirtyKind::Ring2Wg : RsRdmaDirtyKind::Ring) :
                rdma_direct_pw ? RsRdmaDirtyKind::DirectPw :
                rdma_direct_thr ? (rdma_direct_pipe ? RsRdmaDirtyKind::DirectThrMixed
                                                    : RsRdmaDirtyKind::DirectBase) :
                rdma_ooo ? RsRdmaDirtyKind::DirectOoo :
                RsRdmaDirtyKind::DirectBase;
            RsRdmaDirtyState rdma_dirty{};
            if (consume_rs_rdma_dirty_if(gmem_barrier, cur_kind, tma_active_sms, rdma_dirty)) {
                launch_rs_rdma_drain_barrier(
                    rt, stream, num_nodes, num_sms, rdma_dirty,
                    gin_win_ptr, gmem_barrier, round_n, rank, devComm, arrival_sig_base, cuda_device_id,
                    gin_sig_base);
            }
            if (rdma_no_exit_ack) {
                set_rs_rdma_dirty(
                    gmem_barrier, RsRdmaDirtyState{cur_kind, tma_active_sms, num_sms, gin_split_ctx, gin_opt});
            } else {
                clear_rs_rdma_dirty(gmem_barrier);
            }
        }

        const auto kernel = rt.compile(tag, source);
        const void* in_ptr_arg = reinterpret_cast<const void*>(single_in_addr);
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = smem_bytes,
                .grid_dim = dim3(static_cast<unsigned int>(tma_active_sms), 1, 1),
                .block_dim = dim3(static_cast<unsigned int>(tma_cta_threads), 1, 1),
            },
            extra_mul,
            extra_post_mul,
            in_ptr_arg,
            single_per_rank_elems,
            args,
            nargs,
            out_ptr,
            gin_win,
            gin_win_ptr,
            gmem_barrier,
            round_n,
            rank,
            devComm,
            arrival_sig_base,
            cuda_device_id);
        return;
    }

    if (num_nodes > 1) {
        RsRdmaDirtyState rdma_dirty{};
        if (consume_rs_rdma_dirty_if(gmem_barrier, RsRdmaDirtyKind::None, 0, rdma_dirty)) {
            launch_rs_rdma_drain_barrier(
                rt, stream, num_nodes, num_sms, rdma_dirty,
                gin_win_ptr, gmem_barrier, round_n, rank, devComm, arrival_sig_base, cuda_device_id,
                gin_sig_base);
        }
    }

    // ThreadCopy JIT kernel (sm_120 / RTX 5090 / RTX PRO 6000, < sm_90, or unaligned/tail-padded fallback)
    const size_t f8_in_align = (in_is_bf16 && !wire_bf16) ? 16ULL : 32ULL;
    const size_t f8_out_align = (!in_is_bf16 && out_is_bf16) ? 16ULL : 32ULL;
    const size_t f8_unit_elems = wire_bf16 ? 16ULL : 8ULL;
    const bool use_f8 =
        (arch_major >= 10) &&
        single_tensor &&
        data_aligned &&
        no_tail_pad &&
        (single_per_rank_elems > 0) &&
        ((single_per_rank_elems % f8_unit_elems) == 0) &&
        ((single_in_addr % f8_in_align) == 0) &&
        ((out_addr % f8_out_align) == 0) &&
        ((single_in_per_rank_bytes % f8_in_align) == 0) &&
        ((single_out_per_rank_bytes % f8_out_align) == 0);

    const size_t v16_in_align = (in_is_bf16 && !wire_bf16) ? 8ULL : 16ULL;
    const size_t v16_out_align = (!in_is_bf16 && out_is_bf16) ? 8ULL : 16ULL;
    const size_t v16_unit_elems = wire_bf16 ? 8ULL : 4ULL;
    const bool direct16 =
        (!use_f8) &&
        single_tensor &&
        data_aligned &&
        no_tail_pad &&
        (single_per_rank_elems > 0) &&
        ((single_per_rank_elems % v16_unit_elems) == 0) &&
        ((single_in_addr % v16_in_align) == 0) &&
        ((out_addr % v16_out_align) == 0) &&
        ((single_in_per_rank_bytes % v16_in_align) == 0) &&
        ((single_out_per_rank_bytes % v16_out_align) == 0);

    const int thr_tma_opt = resolve_rs_int_env("PACE_RS_TMA_OPT", /*default_val=*/1, /*max_val=*/3);
    const int thr_gin_opt = (num_nodes > 1)
                                ? resolve_rs_int_env("PACE_RS_GIN_OPT", /*default_val=*/2, /*max_val=*/2)
                                : 0;
    const int thr_ring_sub_kb = resolve_rs_int_env("PACE_RS_RING_SUB_KB", /*default_val=*/0, /*max_val=*/512);

    std::string tag = std::format(
        "pace_rs_thr_v2_in{}_w{}_m{}_o{}_a{}_s{}_f8{}_d16{}_nl{}_nr{}_wg{}_awg{}_nvr{}_rr{}_sb{}_hd{}_nsm{}_to{}_go{}_sub{}",
        in_is_bf16 ? 1 : 0, wire_bf16 ? 1 : 0, use_mul ? 1 : 0, out_mode,
        data_aligned ? 1 : 0, single_tensor ? 1 : 0, use_f8 ? 1 : 0, direct16 ? 1 : 0,
        num_local_ranks, num_ranks, use_wg ? 1 : 0, active_wg, nvl_ring, rdma_ring, slot_bytes,
        use_hypernode_direct ? 1 : 0, num_sms, thr_tma_opt, thr_gin_opt, thr_ring_sub_kb);
    if (gin_sig_base > 0u) {
        tag += std::format("_gb{}", gin_sig_base);
    }

    std::string source = (gin_sig_base > 0u)
        ? std::format("#define PACE_RS_GIN_SIG_BASE {}u\n", gin_sig_base)
        : std::string{};
    source += build_rs_cfg_preamble(
        in_is_bf16, wire_bf16, use_mul, out_mode,
        data_aligned, single_tensor,
        num_local_ranks, num_ranks, num_nodes,
        use_wg, kRSRingWarpGroups, active_wg, /*tma_wg=*/1, nvl_ring, rdma_ring,
        slot_bytes, kChunkBytes, /*stages=*/0,
        use_f8, direct16, use_hypernode_direct, num_sms,
        thr_tma_opt, /*mm_opt=*/0, /*rdma_opt=*/0, thr_gin_opt, thr_ring_sub_kb, /*ring_bidir=*/false);
    source += "#include <pace_jit/rs/rs_thread_ring_kernel.cuh>\n";

    const auto kernel = rt.compile(tag, source);
    rt.launch(
        kernel,
        deep_jit::cuda::LaunchOptions{
            .stream = static_cast<CUstream>(stream),
            .grid_dim = dim3(static_cast<unsigned int>(active_sms), 1, 1),
            .block_dim = dim3(GIN_CTA_THREADS, 1, 1),
        },
        extra_mul,
        extra_post_mul,
        args,
        nargs,
        out_ptr,
        gin_win,
        gin_win_ptr,
        gmem_barrier,
        round_n,
        rank,
        devComm,
        arrival_sig_base,
        cuda_device_id);
}

bool drain_rs_if_dirty(
    void* gin_win_ptr,
    int* gmem_barrier,
    int round_n,
    int rank,
    int num_local_ranks,
    int num_ranks,
    ncclDevComm dev_comm,
    int cuda_device_id,
    cudaStream_t stream,
    uint32_t gin_sig_base)
{
    if (gmem_barrier == nullptr || num_local_ranks <= 0 || num_ranks <= 0 || (num_ranks % num_local_ranks) != 0) {
        return false;
    }
    const int num_nodes = num_ranks / num_local_ranks;
    bool drained = false;

    RsSringDirtyState sr_dirty{};
    if (consume_rs_sring_dirty_if(gmem_barrier, /*any_mode=*/true, false, 0, sr_dirty)) {
        auto& rt = pace::jit::get_runtime();
        launch_rs_sring_drain_barrier(
            rt, stream, num_local_ranks, sr_dirty, gmem_barrier, round_n, rank, cuda_device_id);
        drained = true;
    }

    if (num_nodes > 1) {
        RsRdmaDirtyState rdma_dirty{};
        if (consume_rs_rdma_dirty_if(gmem_barrier, RsRdmaDirtyKind::None, 0, rdma_dirty)) {
            auto& rt = pace::jit::get_runtime();
            launch_rs_rdma_drain_barrier(
                rt, stream, num_nodes, rdma_dirty.alloc_sms, rdma_dirty,
                gin_win_ptr, gmem_barrier, round_n, rank, dev_comm,
                /*arrival_sig_base=*/0, cuda_device_id, gin_sig_base);
            drained = true;
        }
    }

    return drained;
}

void clear_rs_dirty(void* gmem_barrier) {
    clear_rs_dirty_all(gmem_barrier);
}

}  // namespace pace
