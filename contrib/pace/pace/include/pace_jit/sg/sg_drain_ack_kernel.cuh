#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda.h>

#include <pace_jit/sg/sg_common.cuh>

#ifndef PACE_SG_DRAIN_NLR
#define PACE_SG_DRAIN_NLR 4
#endif
#ifndef PACE_SG_DRAIN_NUM_NODES
#define PACE_SG_DRAIN_NUM_NODES 1
#endif
#ifndef PACE_SG_DRAIN_GIN_OPT
#define PACE_SG_DRAIN_GIN_OPT 1
#endif
#ifndef PACE_SG_DRAIN_GIN_SPLIT_CTX
#define PACE_SG_DRAIN_GIN_SPLIT_CTX 0
#endif

namespace pace_sg_drain {

constexpr int kNlr = PACE_SG_DRAIN_NLR;
constexpr int kNumNodes = PACE_SG_DRAIN_NUM_NODES;
constexpr int kGinOpt = PACE_SG_DRAIN_GIN_OPT;
constexpr bool kGinSplitCtx = (PACE_SG_DRAIN_GIN_SPLIT_CTX != 0) && (kNumNodes > 1);

__device__ __forceinline__ void fence_release_sys() {
    asm volatile("fence.release.sys;" ::: "memory");
}

__device__ __forceinline__ void st_relaxed_sys_global(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ ncclGin make_gin_ctx(
    const ncclDevComm& dev_comm, uint32_t ctx_raw, uint32_t min_exclusive_ctx) {
    const uint32_t n_ctx = dev_comm.ginContextCount;
    const int ctx = (n_ctx > 0u) ? static_cast<int>(ctx_raw % n_ctx) : static_cast<int>(ctx_raw);
    const bool exclusive_cta = (n_ctx == 0u || n_ctx >= min_exclusive_ctx);
    if constexpr (kGinOpt == 2) {
        return ncclGin{dev_comm, ctx,
                       exclusive_cta ? NCCL_GIN_RESOURCE_SHARING_THREAD : NCCL_GIN_RESOURCE_SHARING_GPU};
    } else if constexpr (kGinOpt == 1) {
        return ncclGin{dev_comm, ctx,
                       exclusive_cta ? NCCL_GIN_RESOURCE_SHARING_CTA : NCCL_GIN_RESOURCE_SHARING_GPU};
    } else {
        return ncclGin{dev_comm, ctx};
    }
}

__device__ __forceinline__ ncclGin make_gin_tx(const ncclDevComm& dev_comm, uint32_t sm_id, uint32_t num_sms) {
    return make_gin_ctx(dev_comm, sm_id, kGinSplitCtx ? (2u * num_sms) : num_sms);
}

__device__ __forceinline__ ncclGin make_gin_rx(const ncclDevComm& dev_comm, uint32_t sm_id, uint32_t num_sms) {
    if constexpr (kGinSplitCtx) {
        return make_gin_ctx(dev_comm, sm_id + num_sms, 2u * num_sms);
    } else {
        return make_gin_ctx(dev_comm, sm_id, num_sms);
    }
}

__device__ __forceinline__ void wait_sig_geq(
    uint64_t* ptr, uint64_t want, int rank, uint32_t sm_id, int peer, const char* tag) {
    auto bt = clock64();
    while (ld_acquire_sys_global(ptr) < want) {
        if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d sm %u] sg_drain %s stuck peer=%d want=%lu got=%lu\n",
                   rank, sm_id, tag, peer,
                   static_cast<unsigned long>(want),
                   static_cast<unsigned long>(ld_acquire_sys_global(ptr)));
            __trap();
        }
    }
}

}  // namespace pace_sg_drain

extern "C" __global__ void __launch_bounds__(32, 1)
pace_sg_drain_ack_kernel(
    void* gin_win_ptr,
    int* gmem_barrier,
    int rank,
    ncclDevComm dev_comm) {
    using namespace pace_sg_drain;
    (void)dev_comm;

    const int node_id = rank / kNlr;
    const int local_rank = rank % kNlr;
    const int round_n = 0;
    (void)round_n;
    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int lane_id = static_cast<int>(threadIdx.x);
    const size_t sig_base_off = pace_sg::sg_sig_base_offset(kNlr);

    auto sig_ptr = [&](int peer) -> uint8_t* {
        if (peer == local_rank) {
            return reinterpret_cast<uint8_t*>(gmem_barrier) + sig_base_off;
        }
        return reinterpret_cast<uint8_t*>(__ldg(reinterpret_cast<const uint64_t*>(gmem_barrier) + peer)) +
               (reinterpret_cast<uint8_t*>(gmem_barrier) - reinterpret_cast<uint8_t*>(gin_win_ptr)) + sig_base_off;
    };

    const uint64_t* gstart_ptr = reinterpret_cast<const uint64_t*>(sig_ptr(local_rank)) +
                                 static_cast<size_t>(2) * kNlr * num_sms + sm_id;
    const uint64_t end_slot = __ldg(gstart_ptr);
    if (end_slot == 0ULL) return;

    const size_t sig_base = static_cast<size_t>(2) * kNlr * num_sms + num_sms;
    const size_t sig_base_c1picked = sig_base + static_cast<size_t>(num_sms) * kNumNodes * kNlr;

    auto c2_ack_st_ptr = [&](int N, int src_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(src_peer)) + sig_base_c1picked +
               (static_cast<size_t>(sm_id) * kNumNodes + N) * kNlr + local_rank;
    };
    auto c1_picked_ld_ptr = [&](int N, int dst_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1picked +
               (static_cast<size_t>(sm_id) * kNumNodes + N) * kNlr + dst_peer;
    };
    auto rdma_picked_sig_r_index = [&](int dst_node) -> uint32_t {
        return static_cast<uint32_t>(PACE_SG_GIN_SIG_BASE) +
               static_cast<uint32_t>(num_sms * kNumNodes + sm_id * kNumNodes + dst_node);
    };

    if constexpr (kNumNodes == 1 && kNlr >= 2) {
        for (int p = lane_id; p < kNlr; p += 32) {
            if (p == local_rank) continue;
            wait_sig_geq(c1_picked_ld_ptr(0, p), end_slot, rank, sm_id, p, "nvl_picked");
        }
        __syncwarp();
    } else if constexpr (kNumNodes > 1 && kNlr == 1) {
        if (lane_id == 0) {
            ncclGin gin_tx = make_gin_tx(dev_comm, sm_id, num_sms);
            ncclGin gin_rx = make_gin_rx(dev_comm, sm_id, num_sms);
            for (int dst_node = 0; dst_node < kNumNodes; ++dst_node) {
                if (dst_node == node_id) continue;
                LOOP_READ_GIN_SIGNAL_64GE(
                    end_slot, gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)),
                    dst_node, static_cast<int>(sm_id));
            }
            gin_tx.flush(ncclCoopThread{});
        }
    } else if constexpr (kNumNodes > 1 && kNlr >= 2) {
        ncclGin gin_tx = make_gin_tx(dev_comm, sm_id, num_sms);
        ncclGin gin_rx = make_gin_rx(dev_comm, sm_id, num_sms);
        for (int dst_node = 0; dst_node < kNumNodes; ++dst_node) {
            if (dst_node == node_id) continue;
            if (lane_id == 0) {
                LOOP_READ_GIN_SIGNAL_64GE(
                    end_slot, gin_rx.readSignal(rdma_picked_sig_r_index(dst_node)),
                    dst_node * kNlr + local_rank, static_cast<int>(sm_id));
                fence_release_sys();
            }
            __syncwarp();
            for (int s = lane_id; s < kNlr; s += 32) {
                st_relaxed_sys_global(c2_ack_st_ptr(dst_node, s), end_slot);
            }
            __syncwarp();
        }
        if (lane_id == 0) {
            gin_tx.flush(ncclCoopThread{});
        }
        __syncwarp();
        for (int dst_node = 0; dst_node < kNumNodes; ++dst_node) {
            for (int dl = lane_id; dl < kNlr; dl += 32) {
                if (dst_node == node_id && dl == local_rank) continue;
                wait_sig_geq(c1_picked_ld_ptr(dst_node, dl), end_slot,
                             rank, sm_id, dst_node * kNlr + dl, "hier_picked");
            }
            __syncwarp();
        }
    }
}
