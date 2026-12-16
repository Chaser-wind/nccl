#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda.h>

#include <pace_jit/sg/sg_common.cuh>

#ifndef PACE_SG_SP2P_NLR
#define PACE_SG_SP2P_NLR 16
#endif
#ifndef PACE_SG_SP2P_SCATTER_DIM
#define PACE_SG_SP2P_SCATTER_DIM 0
#endif
#ifndef PACE_SG_SP2P_IN_MODE
#define PACE_SG_SP2P_IN_MODE 0
#endif
#ifndef PACE_SG_SP2P_SLICE_BYTES
#define PACE_SG_SP2P_SLICE_BYTES 262144
#endif
#ifndef PACE_SG_SP2P_SLOTS
#define PACE_SG_SP2P_SLOTS 8
#endif
#ifndef PACE_SG_SP2P_OUT_MODE
#define PACE_SG_SP2P_OUT_MODE 0
#endif
#ifndef PACE_SG_SP2P_NO_EXIT_ACK
#define PACE_SG_SP2P_NO_EXIT_ACK 1
#endif

namespace pace_sg_sp2p {

constexpr int kNlr = PACE_SG_SP2P_NLR;
constexpr int kRemNlr = (kNlr > 1) ? (kNlr - 1) : 1;
constexpr int kNlrWords = (kNlr + 63) / 64;
constexpr int kScatterDim = PACE_SG_SP2P_SCATTER_DIM;
constexpr int kInMode = PACE_SG_SP2P_IN_MODE;
constexpr size_t kSliceBytes = static_cast<size_t>(PACE_SG_SP2P_SLICE_BYTES);
constexpr int kSlots = PACE_SG_SP2P_SLOTS;
constexpr int kOutMode = PACE_SG_SP2P_OUT_MODE;
constexpr bool kNoExitAck = (PACE_SG_SP2P_NO_EXIT_ACK != 0);
constexpr bool kPow2Nlr = (kNlr > 1) && ((kNlr & (kNlr - 1)) == 0);

constexpr int kWgThreads = 256;
constexpr int kPostWarpThreads = 32;
constexpr int kRecvBaseTid = kWgThreads;
constexpr int kPostBaseTid = 2 * kWgThreads;
constexpr int kNumThreads = 2 * kWgThreads + kPostWarpThreads;  // 544T
constexpr int kUnroll = 4;
constexpr size_t kWarp = 32;
constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
constexpr size_t kGroupChunk = (static_cast<size_t>(kWgThreads) / kWarp) * kWarpChunk;

constexpr uint32_t kQSize = 32u;
constexpr uint32_t kQMask = kQSize - 1u;

static_assert(kNlr >= 2, "PACE_SG_SP2P_NLR must be >= 2");
static_assert(kScatterDim == 0 || kScatterDim == 1, "PACE_SG_SP2P_SCATTER_DIM must be 0 or 1");
static_assert(kInMode >= 0 && kInMode <= 2, "PACE_SG_SP2P_IN_MODE must be 0, 1, or 2");
static_assert(kSliceBytes >= 32 && (kSliceBytes % 32) == 0, "PACE_SG_SP2P_SLICE_BYTES must be >= 32 and 32B aligned");
static_assert(kSlots >= 2 && kSlots <= 64, "PACE_SG_SP2P_SLOTS must be in [2, 64]");

struct alignas(32) sp2p_u32x8 {
    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
};

struct alignas(16) Sp2pSendTask {
    uint64_t sig_val;
    int32_t dst_peer;
    int32_t pad;
};

struct alignas(16) Sp2pSendQueue {
    Sp2pSendTask items[kQSize];
    uint32_t head;
    uint32_t tail;
    uint32_t pad[2];
};

__device__ __forceinline__ void sp2p_fence_release_sys() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.release.sys;" ::: "memory");
#else
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
}

__device__ __forceinline__ void sp2p_st_relaxed_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ sp2p_u32x8 sp2p_ld_nc_u8(const sp2p_u32x8* p) {
    sp2p_u32x8 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.d0), "=r"(v.d1), "=r"(v.d2), "=r"(v.d3),
          "=r"(v.d4), "=r"(v.d5), "=r"(v.d6), "=r"(v.d7)
        : "l"(p));
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(p);
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.d0), "=r"(v.d1), "=r"(v.d2), "=r"(v.d3)
        : "l"(p4));
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.d4), "=r"(v.d5), "=r"(v.d6), "=r"(v.d7)
        : "l"(p4 + 1));
#endif
    return v;
}

__device__ __forceinline__ void sp2p_st_peer_u8(sp2p_u32x8* p, const sp2p_u32x8& v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "st.global.L1::no_allocate.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "l"(p),
           "r"(v.d0), "r"(v.d1), "r"(v.d2), "r"(v.d3),
           "r"(v.d4), "r"(v.d5), "r"(v.d6), "r"(v.d7));
#else
    uint4* p4 = reinterpret_cast<uint4*>(p);
    asm volatile(
        "st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};"
        :: "l"(p4), "r"(v.d0), "r"(v.d1), "r"(v.d2), "r"(v.d3));
    asm volatile(
        "st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};"
        :: "l"(p4 + 1), "r"(v.d4), "r"(v.d5), "r"(v.d6), "r"(v.d7));
#endif
}

__device__ __forceinline__ void sp2p_st_out_u8(sp2p_u32x8* p, const sp2p_u32x8& v) {
    if constexpr (kOutMode == 1) {
        sp2p_st_peer_u8(p, v);
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        asm volatile(
            "st.global.cs.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
            :: "l"(p),
               "r"(v.d0), "r"(v.d1), "r"(v.d2), "r"(v.d3),
               "r"(v.d4), "r"(v.d5), "r"(v.d6), "r"(v.d7));
#else
        uint4* p4 = reinterpret_cast<uint4*>(p);
        asm volatile(
            "st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
            :: "l"(p4), "r"(v.d0), "r"(v.d1), "r"(v.d2), "r"(v.d3));
        asm volatile(
            "st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
            :: "l"(p4 + 1), "r"(v.d4), "r"(v.d5), "r"(v.d6), "r"(v.d7));
#endif
    }
}

__device__ __forceinline__ void sp2p_q_push(
    Sp2pSendQueue* q, uint32_t& local_head, uint64_t sig_val, int32_t dst_peer) {
    while (local_head - pace_sg::sg_ld_acquire_cta_u32(&q->tail) >= kQSize) {}
    const uint32_t idx = local_head & kQMask;
    q->items[idx].sig_val = sig_val;
    q->items[idx].dst_peer = dst_peer;
    ++local_head;
    pace_sg::sg_st_release_cta_u32(&q->head, local_head);
}

__device__ __forceinline__ Sp2pSendTask sp2p_q_pop(Sp2pSendQueue* q, uint32_t& local_tail) {
    while (pace_sg::sg_ld_acquire_cta_u32(&q->head) == local_tail) {}
    const uint32_t idx = local_tail & kQMask;
    const Sp2pSendTask t = q->items[idx];
    ++local_tail;
    pace_sg::sg_st_release_cta_u32(&q->tail, local_tail);
    return t;
}

__device__ __forceinline__ size_t sp2p_slot_idx(uint64_t step) {
    if constexpr ((kSlots & (kSlots - 1)) == 0) {
        return static_cast<size_t>(step & static_cast<uint64_t>(kSlots - 1));
    } else {
        return static_cast<size_t>(step % static_cast<uint64_t>(kSlots));
    }
}

__device__ __forceinline__ void sp2p_wait_sig_ge(
    const uint64_t* ptr, uint64_t want, int rank, uint32_t sm_id, int peer, const char* tag) {
    if (ld_acquire_sys_global(ptr) >= want) return;
    const auto bt = clock64();
    while (ld_acquire_sys_global(ptr) < want) {
        if (static_cast<uint64_t>(clock64() - bt) > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d sm %u] sg_sp2p %s stuck peer=%d want=%llu got=%llu\n",
                   rank, sm_id, tag, peer,
                   static_cast<unsigned long long>(want),
                   static_cast<unsigned long long>(ld_acquire_sys_global(ptr)));
            __trap();
        }
    }
}

template <bool kDstIsPeer>
__device__ __forceinline__ void sp2p_copy_1d(
    int tid, sp2p_u32x8* dst, const sp2p_u32x8* src, size_t n_vecs) {
    const size_t warp_id = static_cast<size_t>(tid) >> 5;
    const size_t lane_id = static_cast<size_t>(tid) & 31u;
    const size_t main_n = (n_vecs / kGroupChunk) * kGroupChunk;
    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        sp2p_u32x8 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = sp2p_ld_nc_u8(src + base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            if constexpr (kDstIsPeer) {
                sp2p_st_peer_u8(dst + base + static_cast<size_t>(u) * kWarp, v[u]);
            } else {
                sp2p_st_out_u8(dst + base + static_cast<size_t>(u) * kWarp, v[u]);
            }
        }
    }
    const size_t tail_base = main_n + static_cast<size_t>(tid);
    if (tail_base < n_vecs) {
        sp2p_u32x8 tv[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kWgThreads);
            if (idx < n_vecs) tv[u] = sp2p_ld_nc_u8(src + idx);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kWgThreads);
            if (idx < n_vecs) {
                if constexpr (kDstIsPeer) {
                    sp2p_st_peer_u8(dst + idx, tv[u]);
                } else {
                    sp2p_st_out_u8(dst + idx, tv[u]);
                }
            }
        }
    }
}

__device__ __forceinline__ void sp2p_pack_in(
    int tid,
    uint8_t* dst_bytes,
    const uint8_t* in_ptr,
    int dst_rank,
    size_t u0,
    size_t nu,
    size_t total_sh,
    size_t S_chunk,
    size_t H_chunk,
    size_t in_D_bytes,
    size_t in_stride_s,
    size_t in_stride_h,
    size_t d_vecs,
    int d_vecs_shift,
    size_t row_vecs,
    int row_vecs_shift,
    int h_shift) {
    sp2p_u32x8* dst = reinterpret_cast<sp2p_u32x8*>(dst_bytes);
    const size_t n_vecs = nu * d_vecs;
    const size_t warp_id = static_cast<size_t>(tid) >> 5;
    const size_t lane_id = static_cast<size_t>(tid) & 31u;
    const size_t main_n = (n_vecs / kGroupChunk) * kGroupChunk;

    if constexpr (kInMode == 0) {
        (void)S_chunk; (void)H_chunk; (void)in_stride_s; (void)in_stride_h;
        (void)d_vecs_shift; (void)row_vecs; (void)row_vecs_shift; (void)h_shift;
        (void)warp_id; (void)lane_id; (void)main_n;
        const sp2p_u32x8* src = reinterpret_cast<const sp2p_u32x8*>(
            in_ptr + (static_cast<size_t>(dst_rank) * total_sh + u0) * in_D_bytes);
        sp2p_copy_1d<true>(tid, dst, src, n_vecs);
    } else if constexpr (kInMode == 1) {
        (void)total_sh; (void)in_stride_h; (void)d_vecs_shift; (void)h_shift;
        const size_t row_bytes = H_chunk * in_D_bytes;
        const uint8_t* peer_base = (kScatterDim == 0)
            ? (in_ptr + static_cast<size_t>(dst_rank) * S_chunk * in_stride_s)
            : (in_ptr + static_cast<size_t>(dst_rank) * row_bytes);
        const size_t base_v = u0 * d_vecs;
        const size_t rv_mask = (row_vecs_shift >= 0) ? ((static_cast<size_t>(1) << row_vecs_shift) - 1) : 0;
        auto load_at = [&](size_t idx) -> sp2p_u32x8 {
            const size_t v_abs = base_v + idx;
            const size_t s = (row_vecs_shift >= 0) ? (v_abs >> row_vecs_shift) : (v_abs / row_vecs);
            const size_t col_v = (row_vecs_shift >= 0) ? (v_abs & rv_mask) : (v_abs - s * row_vecs);
            return sp2p_ld_nc_u8(reinterpret_cast<const sp2p_u32x8*>(peer_base + s * in_stride_s) + col_v);
        };
        if (row_vecs_shift >= 0 && (kWarp & rv_mask) == 0) {
            const size_t base0 = warp_id * kWarpChunk + lane_id;
            const size_t v0 = base_v + base0;
            const size_t col_v = v0 & rv_mask;
            const size_t ptr_step_u = (kWarp >> row_vecs_shift) * in_stride_s;
            const size_t ptr_step_iter = (kGroupChunk >> row_vecs_shift) * in_stride_s;
            const uint8_t* row_ptr = peer_base + (v0 >> row_vecs_shift) * in_stride_s + col_v * sizeof(sp2p_u32x8);
            for (size_t base = base0; base < main_n; base += kGroupChunk) {
                sp2p_u32x8 v[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    v[u] = sp2p_ld_nc_u8(reinterpret_cast<const sp2p_u32x8*>(row_ptr + static_cast<size_t>(u) * ptr_step_u));
                }
                row_ptr += ptr_step_iter;
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    sp2p_st_peer_u8(dst + base + static_cast<size_t>(u) * kWarp, v[u]);
                }
            }
        } else {
            for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
                sp2p_u32x8 v[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    v[u] = load_at(base + static_cast<size_t>(u) * kWarp);
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    sp2p_st_peer_u8(dst + base + static_cast<size_t>(u) * kWarp, v[u]);
                }
            }
        }
        const size_t tail_base = main_n + static_cast<size_t>(tid);
        if (tail_base < n_vecs) {
            sp2p_u32x8 tv[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kWgThreads);
                if (idx < n_vecs) tv[u] = load_at(idx);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kWgThreads);
                if (idx < n_vecs) sp2p_st_peer_u8(dst + idx, tv[u]);
            }
        }
    } else {
        (void)total_sh; (void)in_D_bytes; (void)row_vecs; (void)row_vecs_shift;
        const uint8_t* peer_base = (kScatterDim == 0)
            ? (in_ptr + static_cast<size_t>(dst_rank) * S_chunk * in_stride_s)
            : (in_ptr + static_cast<size_t>(dst_rank) * H_chunk * in_stride_h);
        const size_t dv_mask = (d_vecs_shift >= 0) ? ((static_cast<size_t>(1) << d_vecs_shift) - 1) : 0;
        const size_t h_mask = (h_shift >= 0) ? ((static_cast<size_t>(1) << h_shift) - 1) : 0;
        auto load_at = [&](size_t idx) -> sp2p_u32x8 {
            const size_t u_off = (d_vecs_shift >= 0) ? (idx >> d_vecs_shift) : (idx / d_vecs);
            const size_t d_v = (d_vecs_shift >= 0) ? (idx & dv_mask) : (idx - u_off * d_vecs);
            const size_t u = u0 + u_off;
            size_t s, h;
            if (H_chunk == 1) {
                s = u;
                h = 0;
            } else if (h_shift >= 0) {
                s = u >> h_shift;
                h = u & h_mask;
            } else {
                s = u / H_chunk;
                h = u - s * H_chunk;
            }
            return sp2p_ld_nc_u8(reinterpret_cast<const sp2p_u32x8*>(peer_base + s * in_stride_s + h * in_stride_h) + d_v);
        };
        if (H_chunk == 1 && d_vecs_shift >= 0 && (kWarp & dv_mask) == 0) {
            const size_t base0 = warp_id * kWarpChunk + lane_id;
            const size_t d_v = lane_id & dv_mask;
            const size_t ptr_step_u = (kWarp >> d_vecs_shift) * in_stride_s;
            const size_t ptr_step_iter = (kGroupChunk >> d_vecs_shift) * in_stride_s;
            const uint8_t* row_ptr = peer_base + (u0 + (base0 >> d_vecs_shift)) * in_stride_s + d_v * sizeof(sp2p_u32x8);
            for (size_t base = base0; base < main_n; base += kGroupChunk) {
                sp2p_u32x8 v[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    v[u] = sp2p_ld_nc_u8(reinterpret_cast<const sp2p_u32x8*>(row_ptr + static_cast<size_t>(u) * ptr_step_u));
                }
                row_ptr += ptr_step_iter;
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    sp2p_st_peer_u8(dst + base + static_cast<size_t>(u) * kWarp, v[u]);
                }
            }
        } else {
            for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
                sp2p_u32x8 v[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    v[u] = load_at(base + static_cast<size_t>(u) * kWarp);
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    sp2p_st_peer_u8(dst + base + static_cast<size_t>(u) * kWarp, v[u]);
                }
            }
        }
        const size_t tail_base = main_n + static_cast<size_t>(tid);
        if (tail_base < n_vecs) {
            sp2p_u32x8 tv[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kWgThreads);
                if (idx < n_vecs) tv[u] = load_at(idx);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kWgThreads);
                if (idx < n_vecs) sp2p_st_peer_u8(dst + idx, tv[u]);
            }
        }
    }
}

__device__ __forceinline__ void sp2p_unpack_out(
    int tid,
    uint8_t* out_ptr,
    const uint8_t* src_bytes,
    int src_rank,
    size_t u0,
    size_t nu,
    size_t total_sh,
    size_t H_chunk,
    size_t in_D_bytes,
    size_t d_vecs,
    size_t row_vecs,
    int row_vecs_shift) {
    const sp2p_u32x8* src = reinterpret_cast<const sp2p_u32x8*>(src_bytes);
    const size_t n_vecs = nu * d_vecs;
    if constexpr (kScatterDim == 1) {
        (void)H_chunk; (void)row_vecs; (void)row_vecs_shift;
        sp2p_u32x8* dst = reinterpret_cast<sp2p_u32x8*>(
            out_ptr + (static_cast<size_t>(src_rank) * total_sh + u0) * in_D_bytes);
        sp2p_copy_1d<false>(tid, dst, src, n_vecs);
    } else {
        (void)total_sh;
        const size_t row_bytes = H_chunk * in_D_bytes;
        const size_t out_stride_s = static_cast<size_t>(kNlr) * row_bytes;
        uint8_t* peer_out_base = out_ptr + static_cast<size_t>(src_rank) * row_bytes;
        const size_t base_v = u0 * d_vecs;
        const size_t rv_mask = (row_vecs_shift >= 0) ? ((static_cast<size_t>(1) << row_vecs_shift) - 1) : 0;
        const size_t warp_id = static_cast<size_t>(tid) >> 5;
        const size_t lane_id = static_cast<size_t>(tid) & 31u;
        const size_t main_n = (n_vecs / kGroupChunk) * kGroupChunk;

        auto store_at = [&](size_t idx, const sp2p_u32x8& v) {
            const size_t v_abs = base_v + idx;
            const size_t s = (row_vecs_shift >= 0) ? (v_abs >> row_vecs_shift) : (v_abs / row_vecs);
            const size_t col_v = (row_vecs_shift >= 0) ? (v_abs & rv_mask) : (v_abs - s * row_vecs);
            sp2p_st_out_u8(reinterpret_cast<sp2p_u32x8*>(peer_out_base + s * out_stride_s) + col_v, v);
        };

        if (row_vecs_shift >= 0 && (kWarp & rv_mask) == 0) {
            const size_t base0 = warp_id * kWarpChunk + lane_id;
            const size_t v0 = base_v + base0;
            const size_t col_v = v0 & rv_mask;
            const size_t ptr_step_u = (kWarp >> row_vecs_shift) * out_stride_s;
            const size_t ptr_step_iter = (kGroupChunk >> row_vecs_shift) * out_stride_s;
            uint8_t* row_ptr = peer_out_base + (v0 >> row_vecs_shift) * out_stride_s + col_v * sizeof(sp2p_u32x8);
            for (size_t base = base0; base < main_n; base += kGroupChunk) {
                sp2p_u32x8 v[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    v[u] = sp2p_ld_nc_u8(src + base + static_cast<size_t>(u) * kWarp);
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    sp2p_st_out_u8(reinterpret_cast<sp2p_u32x8*>(row_ptr + static_cast<size_t>(u) * ptr_step_u), v[u]);
                }
                row_ptr += ptr_step_iter;
            }
        } else {
            for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
                sp2p_u32x8 v[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    v[u] = sp2p_ld_nc_u8(src + base + static_cast<size_t>(u) * kWarp);
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    store_at(base + static_cast<size_t>(u) * kWarp, v[u]);
                }
            }
        }
        const size_t tail_base = main_n + static_cast<size_t>(tid);
        if (tail_base < n_vecs) {
            sp2p_u32x8 tv[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kWgThreads);
                if (idx < n_vecs) tv[u] = sp2p_ld_nc_u8(src + idx);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kWgThreads);
                if (idx < n_vecs) store_at(idx, tv[u]);
            }
        }
    }
}

__device__ __forceinline__ void sp2p_self_copy(
    int tid,
    uint8_t* out_ptr,
    const uint8_t* in_ptr,
    int my_rank,
    size_t u0,
    size_t nu,
    size_t total_sh,
    size_t S_chunk,
    size_t H_chunk,
    size_t in_D_bytes,
    size_t in_stride_s,
    size_t in_stride_h,
    size_t d_vecs,
    int d_vecs_shift,
    size_t row_vecs,
    int row_vecs_shift,
    int h_shift) {
    const size_t n_vecs = nu * d_vecs;
    const size_t row_bytes = H_chunk * in_D_bytes;
    const size_t out_stride_s = static_cast<size_t>(kNlr) * row_bytes;
    const size_t base_v = u0 * d_vecs;
    const size_t rv_mask = (row_vecs_shift >= 0) ? ((static_cast<size_t>(1) << row_vecs_shift) - 1) : 0;
    const size_t dv_mask = (d_vecs_shift >= 0) ? ((static_cast<size_t>(1) << d_vecs_shift) - 1) : 0;
    const size_t h_mask = (h_shift >= 0) ? ((static_cast<size_t>(1) << h_shift) - 1) : 0;
    const size_t warp_id = static_cast<size_t>(tid) >> 5;
    const size_t lane_id = static_cast<size_t>(tid) & 31u;
    const size_t main_n = (n_vecs / kGroupChunk) * kGroupChunk;

    const uint8_t* peer_in_base = nullptr;
    if constexpr (kInMode == 0) {
        peer_in_base = in_ptr + (static_cast<size_t>(my_rank) * total_sh + u0) * in_D_bytes;
    } else if constexpr (kInMode == 1) {
        peer_in_base = (kScatterDim == 0)
            ? (in_ptr + static_cast<size_t>(my_rank) * S_chunk * in_stride_s)
            : (in_ptr + static_cast<size_t>(my_rank) * row_bytes);
    } else {
        peer_in_base = (kScatterDim == 0)
            ? (in_ptr + static_cast<size_t>(my_rank) * S_chunk * in_stride_s)
            : (in_ptr + static_cast<size_t>(my_rank) * H_chunk * in_stride_h);
    }
    uint8_t* peer_out_base = (kScatterDim == 1)
        ? (out_ptr + (static_cast<size_t>(my_rank) * total_sh + u0) * in_D_bytes)
        : (out_ptr + static_cast<size_t>(my_rank) * row_bytes);

    auto load_at = [&](size_t idx) -> sp2p_u32x8 {
        if constexpr (kInMode == 0) {
            return sp2p_ld_nc_u8(reinterpret_cast<const sp2p_u32x8*>(peer_in_base) + idx);
        } else if constexpr (kInMode == 1) {
            const size_t v_abs = base_v + idx;
            const size_t s = (row_vecs_shift >= 0) ? (v_abs >> row_vecs_shift) : (v_abs / row_vecs);
            const size_t col_v = (row_vecs_shift >= 0) ? (v_abs & rv_mask) : (v_abs - s * row_vecs);
            return sp2p_ld_nc_u8(reinterpret_cast<const sp2p_u32x8*>(peer_in_base + s * in_stride_s) + col_v);
        } else {
            const size_t u_off = (d_vecs_shift >= 0) ? (idx >> d_vecs_shift) : (idx / d_vecs);
            const size_t d_v = (d_vecs_shift >= 0) ? (idx & dv_mask) : (idx - u_off * d_vecs);
            const size_t u = u0 + u_off;
            size_t s, h;
            if (H_chunk == 1) {
                s = u;
                h = 0;
            } else if (h_shift >= 0) {
                s = u >> h_shift;
                h = u & h_mask;
            } else {
                s = u / H_chunk;
                h = u - s * H_chunk;
            }
            return sp2p_ld_nc_u8(reinterpret_cast<const sp2p_u32x8*>(peer_in_base + s * in_stride_s + h * in_stride_h) + d_v);
        }
    };
    auto store_at = [&](size_t idx, const sp2p_u32x8& v) {
        if constexpr (kScatterDim == 1) {
            sp2p_st_out_u8(reinterpret_cast<sp2p_u32x8*>(peer_out_base) + idx, v);
        } else {
            const size_t v_abs = base_v + idx;
            const size_t s = (row_vecs_shift >= 0) ? (v_abs >> row_vecs_shift) : (v_abs / row_vecs);
            const size_t col_v = (row_vecs_shift >= 0) ? (v_abs & rv_mask) : (v_abs - s * row_vecs);
            sp2p_st_out_u8(reinterpret_cast<sp2p_u32x8*>(peer_out_base + s * out_stride_s) + col_v, v);
        }
    };

    if constexpr (kInMode == 2 && kScatterDim == 1) {
        if (H_chunk == 1 && d_vecs_shift >= 0 && (kWarp & dv_mask) == 0) {
            sp2p_u32x8* dst = reinterpret_cast<sp2p_u32x8*>(peer_out_base);
            const size_t base0 = warp_id * kWarpChunk + lane_id;
            const size_t d_v = lane_id & dv_mask;
            const size_t ptr_step_u = (kWarp >> d_vecs_shift) * in_stride_s;
            const size_t ptr_step_iter = (kGroupChunk >> d_vecs_shift) * in_stride_s;
            const uint8_t* row_ptr = peer_in_base + (u0 + (base0 >> d_vecs_shift)) * in_stride_s + d_v * sizeof(sp2p_u32x8);
            for (size_t base = base0; base < main_n; base += kGroupChunk) {
                sp2p_u32x8 v[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    v[u] = sp2p_ld_nc_u8(reinterpret_cast<const sp2p_u32x8*>(row_ptr + static_cast<size_t>(u) * ptr_step_u));
                }
                row_ptr += ptr_step_iter;
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    sp2p_st_out_u8(dst + base + static_cast<size_t>(u) * kWarp, v[u]);
                }
            }
            const size_t tail_base = main_n + static_cast<size_t>(tid);
            if (tail_base < n_vecs) {
                sp2p_u32x8 tv[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kWgThreads);
                    if (idx < n_vecs) tv[u] = load_at(idx);
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kWgThreads);
                    if (idx < n_vecs) sp2p_st_out_u8(dst + idx, tv[u]);
                }
            }
            return;
        }
    }

    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        sp2p_u32x8 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = load_at(base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            store_at(base + static_cast<size_t>(u) * kWarp, v[u]);
        }
    }
    const size_t tail_base = main_n + static_cast<size_t>(tid);
    if (tail_base < n_vecs) {
        sp2p_u32x8 tv[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kWgThreads);
            if (idx < n_vecs) tv[u] = load_at(idx);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = tail_base + static_cast<size_t>(u) * static_cast<size_t>(kWgThreads);
            if (idx < n_vecs) store_at(idx, tv[u]);
        }
    }
}

}  // namespace pace_sg_sp2p

extern "C" __global__ __launch_bounds__(pace_sg_sp2p::kNumThreads, 1)
void pace_sg_simple_p2p_kernel(
    const uint8_t* in_ptr,
    uint8_t* out_ptr,
    size_t S_chunk,
    size_t H_chunk,
    size_t in_D_bytes,
    size_t in_stride_s,
    size_t in_stride_h,
    uint8_t* gin_win_ptr,
    void** p2p_ptrs,
    void* gmem_barrier,
    int rank) {
    using namespace pace_sg_sp2p;

    __shared__ Sp2pSendQueue s_send_q;
    __shared__ int s_recv_peer;

    const int local_rank = rank % kNlr;
    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int tid = static_cast<int>(threadIdx.x);

    if (tid == 0) {
        s_send_q.head = 0u;
        s_send_q.tail = 0u;
        s_recv_peer = -1;
    }
    __syncthreads();

    const size_t total_sh = S_chunk * H_chunk;
    const size_t d_vecs = in_D_bytes >> 5;
    const int d_vecs_shift = pace_sg::sg_pow2_shift(d_vecs);
    const size_t row_vecs = H_chunk * d_vecs;
    const int row_vecs_shift = pace_sg::sg_pow2_shift(row_vecs);
    const int h_shift = pace_sg::sg_pow2_shift(H_chunk);

    const size_t base_sh = total_sh / num_sms;
    const size_t rem_sh = total_sh % num_sms;
    const size_t sh_start = static_cast<size_t>(sm_id) * base_sh + (sm_id < rem_sh ? sm_id : rem_sh);
    const size_t sh_end = sh_start + base_sh + (sm_id < rem_sh ? 1 : 0);
    const size_t sm_units = sh_end - sh_start;

    const size_t slice_units_raw = kSliceBytes / in_D_bytes;
    const size_t slice_units = (slice_units_raw > 0) ? slice_units_raw : 1;
    const int num_slices = (sm_units == 0)
        ? 0
        : static_cast<int>((sm_units + slice_units - 1) / slice_units);

    constexpr size_t kPeerStride = static_cast<size_t>(kSlots) * kSliceBytes;
    const size_t sig_base_off = pace_sg::sg_sig_base_offset(kNlr);
    const ptrdiff_t barrier_off =
        reinterpret_cast<uint8_t*>(gmem_barrier) - reinterpret_cast<uint8_t*>(gin_win_ptr);

    auto sig_ptr = [&](int peer) -> uint8_t* {
        if (peer == local_rank) {
            return reinterpret_cast<uint8_t*>(gmem_barrier) + sig_base_off;
        }
        return reinterpret_cast<uint8_t*>(__ldg(reinterpret_cast<const uint64_t*>(gmem_barrier) + peer)) +
               barrier_off + sig_base_off;
    };
    auto c1_gstart_ptr = [&]() -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) +
               static_cast<size_t>(2) * kNlr * num_sms + sm_id;
    };
    const size_t sig_base_c1done = static_cast<size_t>(2) * kNlr * num_sms + num_sms;
    const size_t sig_base_c1picked = sig_base_c1done + static_cast<size_t>(num_sms) * kNlr;
    auto data_sig_st_ptr = [&](int dst_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(dst_peer)) + sig_base_c1done +
               static_cast<size_t>(sm_id) * kNlr + local_rank;
    };
    auto my_data_sig_ld_ptr = [&](int src_peer) -> const uint64_t* {
        return reinterpret_cast<const uint64_t*>(sig_ptr(local_rank)) + sig_base_c1done +
               static_cast<size_t>(sm_id) * kNlr + src_peer;
    };
    auto ack_sig_st_ptr = [&](int src_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(src_peer)) + sig_base_c1picked +
               static_cast<size_t>(sm_id) * kNlr + local_rank;
    };
    auto my_ack_sig_ld_ptr = [&](int dst_peer) -> const uint64_t* {
        return reinterpret_cast<const uint64_t*>(sig_ptr(local_rank)) + sig_base_c1picked +
               static_cast<size_t>(sm_id) * kNlr + dst_peer;
    };

    auto peer_nvl_slot = [&](int dst_peer, uint64_t step) -> uint8_t* {
        return reinterpret_cast<uint8_t*>(__ldg(reinterpret_cast<const uint64_t*>(p2p_ptrs) + dst_peer)) +
               (static_cast<size_t>(sm_id) * kNlr + static_cast<size_t>(local_rank)) * kPeerStride +
               sp2p_slot_idx(step) * kSliceBytes;
    };
    auto my_nvl_slot = [&](int src_peer, uint64_t step) -> const uint8_t* {
        return gin_win_ptr +
               (static_cast<size_t>(sm_id) * kNlr + static_cast<size_t>(src_peer)) * kPeerStride +
               sp2p_slot_idx(step) * kSliceBytes;
    };

    auto pick_dst_peer = [&](int p) -> int {
        const int step = 1 + ((p + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNlr))) % kRemNlr);
        if constexpr (kPow2Nlr) {
            return local_rank ^ step;
        } else {
            return (local_rank + step) % kNlr;
        }
    };

    const uint64_t gstart_id = __ldg(c1_gstart_ptr());

    if (tid < kWgThreads) {
        // Send WG (tid 0..255, 8 warps): zero-SMEM direct P2P v8.u32 push -> lock-free handoff to Send-Post Warp
        const int send_tid = tid;
        uint32_t q_head = 0u;

        for (int s = 0; s < num_slices; ++s) {
            const uint64_t step = gstart_id + static_cast<uint64_t>(s);
            const size_t u0 = sh_start + static_cast<size_t>(s) * slice_units;
            const size_t rem = sh_end - u0;
            const size_t nu = (slice_units < rem) ? slice_units : rem;

            if (step >= static_cast<uint64_t>(kSlots)) {
                if (send_tid < 32) {
                    const uint64_t need_ack = step + 1ULL - static_cast<uint64_t>(kSlots);
                    for (int p = send_tid; p < kNlr; p += 32) {
                        if (p == local_rank) continue;
                        sp2p_wait_sig_ge(my_ack_sig_ld_ptr(p), need_ack, rank, sm_id, p, "ack_credit");
                    }
                    __syncwarp();
                }
                WG_BAR_SYNC(1, kWgThreads);
            }

            for (int p = 0; p < kNlr - 1; ++p) {
                const int dst_peer = pick_dst_peer(p);
                uint8_t* dst_buf = peer_nvl_slot(dst_peer, step);
                sp2p_pack_in(
                    send_tid, dst_buf, in_ptr, dst_peer, u0, nu, total_sh,
                    S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                    d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
                WG_BAR_SYNC(1, kWgThreads);
                if (send_tid == 0) {
                    sp2p_q_push(&s_send_q, q_head, step + 1ULL, dst_peer);
                }
            }
        }
        if (send_tid == 0) {
            sp2p_q_push(&s_send_q, q_head, 0ULL, -1);
        }
    } else if (tid < kPostBaseTid) {
        // Recv WG (tid 256..511, 8 warps): Self-Copy FIRST (overlapped with slice 0 flight), then OOO bitmask drain
        const int recv_tid = tid - kRecvBaseTid;
        if (sm_units > 0) {
            sp2p_self_copy(
                recv_tid, out_ptr, in_ptr, local_rank,
                sh_start, sm_units, total_sh,
                S_chunk, H_chunk, in_D_bytes, in_stride_s, in_stride_h,
                d_vecs, d_vecs_shift, row_vecs, row_vecs_shift, h_shift);
        }

        int p_cur = (local_rank + 1 + static_cast<int>(sm_id % static_cast<uint32_t>(kRemNlr))) % kNlr;
        for (int s = 0; s < num_slices; ++s) {
            const uint64_t step = gstart_id + static_cast<uint64_t>(s);
            const uint64_t want_sig = step + 1ULL;
            const size_t u0 = sh_start + static_cast<size_t>(s) * slice_units;
            const size_t rem = sh_end - u0;
            const size_t nu = (slice_units < rem) ? slice_units : rem;

            if constexpr (kNlr <= 32) {
                constexpr uint32_t kAllMask =
                    (kNlr >= 32) ? 0xffffffffu : ((1u << (kNlr & 31)) - 1u);
                uint32_t pending = kAllMask & ~(1u << local_rank);
                for (int peers_rem = kNlr - 1; peers_rem > 0; --peers_rem) {
                    if (recv_tid == 0) {
                        int chosen = -1;
                        const auto bt = clock64();
                        while (chosen == -1) {
                            const uint32_t mask_ge = (~0u << p_cur);
                            uint32_t hi = pending & mask_ge;
                            uint32_t lo = pending & ~mask_ge;
                            while (hi != 0u || lo != 0u) {
                                int cand;
                                if (hi != 0u) {
                                    cand = __ffs(static_cast<int>(hi)) - 1;
                                    hi &= ~(1u << cand);
                                } else {
                                    cand = __ffs(static_cast<int>(lo)) - 1;
                                    lo &= ~(1u << cand);
                                }
                                if (ld_acquire_sys_global(my_data_sig_ld_ptr(cand)) >= want_sig) {
                                    pending &= ~(1u << cand);
                                    p_cur = (cand + 1 < kNlr) ? (cand + 1) : 0;
                                    chosen = cand;
                                    break;
                                }
                            }
                            if (chosen == -1 && static_cast<uint64_t>(clock64() - bt) > NUM_TIMEOUT_CYCLES) {
                                printf("[rank %d sm %u] sg_sp2p recv stuck s=%d want=%llu pend=0x%x\n",
                                       rank, sm_id, s, static_cast<unsigned long long>(want_sig), pending);
                                __trap();
                            }
                        }
                        s_recv_peer = chosen;
                    }
                    WG_BAR_SYNC(2, kWgThreads);
                    const int src_peer = s_recv_peer;
                    const uint8_t* src_buf = my_nvl_slot(src_peer, step);
                    sp2p_unpack_out(
                        recv_tid, out_ptr, src_buf, src_peer, u0, nu, total_sh,
                        H_chunk, in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
                    WG_BAR_SYNC(2, kWgThreads);
                    if (recv_tid == 0) {
                        st_release_sys_global(ack_sig_st_ptr(src_peer), want_sig);
                    }
                }
            } else {
                (void)p_cur;
                pace_sg::SgBitset<kNlrWords> done_bits;
                done_bits.clear();
                done_bits.set(local_rank);
                int peers_rem = kNlr - 1;
                while (peers_rem > 0) {
                    if (recv_tid == 0) {
                        int chosen = -1;
                        const auto bt = clock64();
                        while (chosen == -1) {
                            for (int p = 0; p < kNlr - 1; ++p) {
                                const int cand = pick_dst_peer(p);
                                if (done_bits.test(cand)) continue;
                                if (ld_acquire_sys_global(my_data_sig_ld_ptr(cand)) >= want_sig) {
                                    done_bits.set(cand);
                                    chosen = cand;
                                    break;
                                }
                            }
                            if (chosen == -1 && static_cast<uint64_t>(clock64() - bt) > NUM_TIMEOUT_CYCLES) {
                                printf("[rank %d sm %u] sg_sp2p recv stuck s=%d want=%llu rem=%d\n",
                                       rank, sm_id, s, static_cast<unsigned long long>(want_sig), peers_rem);
                                __trap();
                            }
                        }
                        s_recv_peer = chosen;
                    }
                    WG_BAR_SYNC(2, kWgThreads);
                    const int src_peer = s_recv_peer;
                    const uint8_t* src_buf = my_nvl_slot(src_peer, step);
                    sp2p_unpack_out(
                        recv_tid, out_ptr, src_buf, src_peer, u0, nu, total_sh,
                        H_chunk, in_D_bytes, d_vecs, row_vecs, row_vecs_shift);
                    WG_BAR_SYNC(2, kWgThreads);
                    if (recv_tid == 0) {
                        st_release_sys_global(ack_sig_st_ptr(src_peer), want_sig);
                    }
                    --peers_rem;
                }
            }
        }
    } else {
        // Overlapped Send-Post Warp (warp 16, tid 512..543): pops (dst_peer, sig_val), executes fence.release.sys + st.relaxed.sys
        const int post_lane = tid - kPostBaseTid;
        if (post_lane == 0) {
            uint32_t q_tail = 0u;
            while (true) {
                const Sp2pSendTask task = sp2p_q_pop(&s_send_q, q_tail);
                if (task.dst_peer < 0) break;
                sp2p_fence_release_sys();
                sp2p_st_relaxed_sys_u64(data_sig_st_ptr(task.dst_peer), task.sig_val);
            }
        }
        if constexpr (!kNoExitAck) {
            __syncwarp();
            if (num_slices > 0) {
                const uint64_t end_slot = gstart_id + static_cast<uint64_t>(num_slices);
                for (int p = post_lane; p < kNlr; p += 32) {
                    if (p == local_rank) continue;
                    sp2p_wait_sig_ge(my_ack_sig_ld_ptr(p), end_slot, rank, sm_id, p, "ack_exit");
                }
                __syncwarp();
            }
        }
    }

    __syncthreads();
    if (tid == 0 && num_slices > 0) {
        st_na_global(c1_gstart_ptr(), gstart_id + static_cast<uint64_t>(num_slices));
    }
}
