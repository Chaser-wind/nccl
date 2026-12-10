// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "collective/pp/pp_ib_backend.hpp"

#include "runtime/ib_verbs_transport.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef PACE_PP_IB_NO_CUDA
#include <cuda_runtime.h>
#include "runtime/gincomm.hpp"
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace pace {

namespace {

constexpr size_t kCacheLine = 64;
constexpr uint64_t kPpAckWrId = 0ULL;
constexpr uint64_t kPpDataWrBit = 1ULL << 63;
constexpr uint64_t kPpSlotShift = 48;
constexpr uint64_t kPpSlotMask = 0x7FFFULL;
constexpr uint64_t kPpRoundMask = 0xFFFFFFFFFFFFULL;
constexpr int kSpinBeforeSleep = 4000;
constexpr int kIdleSleepUs = 25;

inline size_t align_up_64(size_t n) {
    return (n + kCacheLine - 1) & ~(kCacheLine - 1);
}

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline uint64_t load_acquire_u64(const uint64_t* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

inline void store_release_u64(uint64_t* p, uint64_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

inline uint64_t encode_pp_data_wr_id(size_t local_slot, uint64_t stage_round) {
    return kPpDataWrBit |
           ((static_cast<uint64_t>(local_slot) & kPpSlotMask) << kPpSlotShift) |
           (stage_round & kPpRoundMask);
}

inline bool is_pp_data_wr_id(uint64_t wr_id) {
    return (wr_id & kPpDataWrBit) != 0;
}

inline void decode_pp_data_wr_id(uint64_t wr_id, size_t* local_slot, uint64_t* stage_round) {
    *local_slot = static_cast<size_t>((wr_id >> kPpSlotShift) & kPpSlotMask);
    *stage_round = wr_id & kPpRoundMask;
}

struct PPFlagOffsets {
    size_t gpu_send_staged = 0;
    size_t host_send_freed = 0;
    size_t host_recv_ready = 0;
    size_t gpu_recv_acked = 0;
    size_t total_bytes = 0;

    static PPFlagOffsets compute(int send_ring_depth, int num_inter_peers) {
        PPFlagOffsets o;
        size_t off = 0;
        const size_t send_bytes = align_up_64(
            static_cast<size_t>(std::max(1, send_ring_depth)) * sizeof(uint64_t));
        const size_t peer_bytes = align_up_64(
            static_cast<size_t>(std::max(1, num_inter_peers)) * sizeof(uint64_t));
        o.gpu_send_staged = off; off += send_bytes;
        o.host_send_freed = off; off += send_bytes;
        o.host_recv_ready = off; off += peer_bytes;
        o.gpu_recv_acked = off;  off += peer_bytes;
        o.total_bytes = off;
        return o;
    }
};

#if defined(__linux__)
void maybe_set_pp_worker_affinity(const std::string& nic_cpulist) {
    const char* env_aff = std::getenv("PACE_PP_IB_AFFINITY");
    if (env_aff != nullptr && std::strcmp(env_aff, "0") == 0) {
        return;
    }
    if (nic_cpulist.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    int added = 0;
    std::stringstream ss(nic_cpulist);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        auto dash = tok.find('-');
        if (dash == std::string::npos) {
            int c = std::atoi(tok.c_str());
            if (c >= 0 && c < CPU_SETSIZE) {
                CPU_SET(c, &set);
                ++added;
            }
        } else {
            int lo = std::atoi(tok.substr(0, dash).c_str());
            int hi = std::atoi(tok.substr(dash + 1).c_str());
            for (int c = lo; c <= hi && c < CPU_SETSIZE; ++c) {
                if (c >= 0) {
                    CPU_SET(c, &set);
                    ++added;
                }
            }
        }
    }
    if (added > 0) {
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
}
#endif

#ifndef PACE_PP_IB_NO_CUDA
bool pp_allreduce_min_int(ncclComm_t nccl_comm, cudaStream_t stream, int local_val, int* out_val) {
    int* d_buf = nullptr;
    if (cudaMalloc(&d_buf, 2 * sizeof(int)) != cudaSuccess) return false;
    bool ok = (cudaMemcpyAsync(d_buf, &local_val, sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess) &&
              (ncclAllReduce(d_buf, d_buf + 1, 1, ncclInt, ncclMin, nccl_comm, stream) == ncclSuccess) &&
              (cudaMemcpyAsync(out_val, d_buf + 1, sizeof(int), cudaMemcpyDeviceToHost, stream) == cudaSuccess) &&
              (cudaStreamSynchronize(stream) == cudaSuccess);
    cudaFree(d_buf);
    return ok;
}

bool pp_debug_enabled() {
    const char* v = std::getenv("PACE_DEBUG");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}
#endif

}  // namespace

struct PPInterDomainIbEngine::Impl {
    PPInterConfig cfg;
    std::shared_ptr<RdmaTransportInterface> transport;

    int num_inter_peers = 0;
    std::vector<int> peer_world_ranks;  // dense_idx -> world_rank

    PPFlagOffsets offsets;
    uint8_t* host_flags = nullptr;
    uint64_t dev_flags = 0;

    // Producer -> worker TX inbox (double-buffered swap under tx_mu).
    std::mutex tx_mu;
    std::vector<PPInterTxDesc> tx_inbox;
    std::atomic<bool> tx_has_items{false};

    // Worker-only state.
    std::vector<PPInterTxDesc> tx_swap_buf;
    std::vector<std::deque<PPInterTxDesc>> pending_tx;
    size_t total_pending_tx = 0;
    int tx_rr_cursor = 0;
    int inflight_sends = 0;
    int inflight_flushes = 0;
    std::vector<uint64_t> rx_flush_posted_seq;
    std::vector<uint64_t> rx_ready_seq;
    std::vector<uint64_t> rx_ack_sent;

    // Lifecycle & wakeups.
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> running{false};
    std::atomic<bool> error_flag{false};
    std::atomic<bool> work_nudged{false};
    std::atomic<uint64_t> drain_req{0};
    std::atomic<uint64_t> drain_done{0};

    std::mutex wake_mu;
    std::condition_variable wake_cv;
    std::mutex drain_mu;
    std::condition_variable drain_cv;
    std::mutex err_mu;
    std::string error_msg;
    std::thread worker;

    Impl(const PPInterConfig& c, std::shared_ptr<RdmaTransportInterface> t)
        : cfg(c), transport(std::move(t)) {
        num_inter_peers = std::max(0, cfg.num_ranks - cfg.nvl_local_ranks);
        peer_world_ranks.resize(static_cast<size_t>(num_inter_peers));
        for (int p = 0; p < num_inter_peers; ++p) {
            peer_world_ranks[static_cast<size_t>(p)] =
                inter_peer_world_rank(p, cfg.my_rank, cfg.nvl_local_ranks);
        }
        offsets = PPFlagOffsets::compute(cfg.send_ring_depth, num_inter_peers);
        pending_tx.resize(static_cast<size_t>(num_inter_peers));
        rx_flush_posted_seq.assign(static_cast<size_t>(num_inter_peers), 0);
        rx_ready_seq.assign(static_cast<size_t>(num_inter_peers), 0);
        rx_ack_sent.assign(static_cast<size_t>(num_inter_peers), 0);
        inflight_flushes = 0;
    }

    uint64_t* ptr_u64(size_t off, size_t idx) const {
        return reinterpret_cast<uint64_t*>(host_flags + off) + idx;
    }

    uint64_t dev_u64(size_t off, size_t idx) const {
        return dev_flags + static_cast<uint64_t>(off) + static_cast<uint64_t>(idx) * sizeof(uint64_t);
    }

    size_t data_sig_idx(int dense_src, size_t slot) const {
        return static_cast<size_t>(dense_src) * static_cast<size_t>(cfg.inter_ring) + slot;
    }

    size_t ack_sig_idx(int dense_dst, size_t slot) const {
        return static_cast<size_t>(num_inter_peers) * static_cast<size_t>(cfg.inter_ring) +
               static_cast<size_t>(dense_dst) * static_cast<size_t>(cfg.inter_ring) + slot;
    }

    void record_error(const std::string& msg) {
        {
            std::lock_guard<std::mutex> g(err_mu);
            if (error_msg.empty()) error_msg = msg;
        }
        error_flag.store(true, std::memory_order_release);
        drain_cv.notify_all();
    }

    void wake_worker() {
        work_nudged.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> g(wake_mu);
        wake_cv.notify_one();
    }

    bool is_drained_now() const {
        if (tx_has_items.load(std::memory_order_acquire)) return false;
        if (total_pending_tx != 0 || inflight_sends != 0 || inflight_flushes != 0) return false;
        for (int p = 0; p < num_inter_peers; ++p) {
            const uint64_t acked = load_acquire_u64(ptr_u64(offsets.gpu_recv_acked, static_cast<size_t>(p)));
            if (rx_ack_sent[static_cast<size_t>(p)] < acked) {
                return false;
            }
        }
        return true;
    }

    bool step() {
        bool did_work = false;
        const int num_qps = std::max(1, transport->num_qps_per_peer());
        const uint64_t ring_u64 = static_cast<uint64_t>(cfg.inter_ring);

        // 1. Drain send_cq: mark completed local send slots freed for GPU reuse.
        uint64_t send_wrs[64];
        const int n_send = transport->poll_send_cq(send_wrs, 64);
        if (n_send < 0) {
            record_error("PPInterDomainIbEngine: poll_send_cq failed");
            return false;
        }
        for (int i = 0; i < n_send; ++i) {
            did_work = true;
            if (inflight_sends > 0) --inflight_sends;
            if (is_pp_data_wr_id(send_wrs[i])) {
                size_t local_slot = 0;
                uint64_t stage_round = 0;
                decode_pp_data_wr_id(send_wrs[i], &local_slot, &stage_round);
                if (local_slot < static_cast<size_t>(cfg.send_ring_depth)) {
                    store_release_u64(ptr_u64(offsets.host_send_freed, local_slot), stage_round);
                }
            }
        }

        // 2. Ingest newly submitted TX descriptors into per-peer queues.
        if (tx_has_items.load(std::memory_order_acquire)) {
            tx_swap_buf.clear();
            {
                std::lock_guard<std::mutex> g(tx_mu);
                tx_swap_buf.swap(tx_inbox);
                tx_has_items.store(false, std::memory_order_release);
            }
            for (const auto& d : tx_swap_buf) {
                if (d.dense_dst < 0 || d.dense_dst >= num_inter_peers) {
                    record_error("PPInterDomainIbEngine: invalid dense_dst in TX descriptor");
                    return false;
                }
                pending_tx[static_cast<size_t>(d.dense_dst)].push_back(d);
                ++total_pending_tx;
                did_work = true;
            }
        }

        // 3. Advance TX across all peers round-robin (stalled peer never blocks another).
        if (total_pending_tx > 0) {
            const int start_p = tx_rr_cursor;
            for (int off = 0; off < num_inter_peers; ++off) {
                const int p = (start_p + off) % num_inter_peers;
                auto& q = pending_tx[static_cast<size_t>(p)];
                if (q.empty()) continue;

                const PPInterTxDesc& d = q.front();
                const uint64_t staged = load_acquire_u64(ptr_u64(offsets.gpu_send_staged, d.local_slot));
                if (staged < d.stage_round) {
                    continue;
                }

                const bool remote_slot_free =
                    (d.send_seq <= ring_u64) ||
                    (transport->read_signal(ack_sig_idx(p, d.remote_slot)) >=
                     (d.send_seq - 1) / ring_u64);
                if (!remote_slot_free) {
                    continue;
                }

                const int qp = static_cast<int>((d.send_seq - 1) % static_cast<uint64_t>(num_qps));
                const int needed_sq = (d.chunk_bytes > 0) ? 2 : 1;
                if (transport->sq_available(d.dst_world_rank, qp) < needed_sq) {
                    continue;
                }

                const int remote_my_dense =
                    dense_inter_peer_idx(cfg.my_rank, d.dst_world_rank, cfg.nvl_local_ranks);
                const size_t local_off = cfg.inter_send_base + d.local_slot * cfg.slot_bytes;
                const size_t remote_off =
                    cfg.inter_recv_base +
                    (static_cast<size_t>(remote_my_dense) * static_cast<size_t>(cfg.inter_ring) +
                     d.remote_slot) *
                        cfg.slot_bytes;
                const size_t remote_data_sig_idx =
                    static_cast<size_t>(remote_my_dense) * static_cast<size_t>(cfg.inter_ring) +
                    d.remote_slot;
                const uint64_t wr_id = encode_pp_data_wr_id(d.local_slot, d.stage_round);

                if (!transport->post_rdma_write_atomic_fa(
                        d.dst_world_rank,
                        local_off,
                        remote_off,
                        d.chunk_bytes,
                        remote_data_sig_idx,
                        1ULL,
                        wr_id,
                        /*signaled=*/true,
                        qp)) {
                    record_error("PPInterDomainIbEngine: post_rdma_write_atomic_fa failed");
                    return false;
                }

                ++inflight_sends;
                q.pop_front();
                --total_pending_tx;
                tx_rr_cursor = (p + 1) % num_inter_peers;
                did_work = true;
            }
        }

        static auto encode_flush_wr_id = [](int p, uint64_t seq) -> uint64_t {
            return (static_cast<uint64_t>(static_cast<uint32_t>(p)) << 48) |
                   (seq & 0x0000FFFFFFFFFFFFULL);
        };
        static auto decode_flush_wr_id = [](uint64_t wr_id, int* p, uint64_t* seq) {
            *p = static_cast<int>(wr_id >> 48);
            *seq = wr_id & 0x0000FFFFFFFFFFFFULL;
        };

        // 4a. Drain completed async GDR flushes and publish host_recv_ready.
        if (inflight_flushes > 0) {
            uint64_t flush_wrs[32];
            const int nf = transport->poll_flush_cq(flush_wrs, 32);
            if (nf > 0) {
                did_work = true;
                for (int i = 0; i < nf; ++i) {
                    if (inflight_flushes > 0) --inflight_flushes;
                    int p = 0;
                    uint64_t seq = 0;
                    decode_flush_wr_id(flush_wrs[i], &p, &seq);
                    if (p >= 0 && p < num_inter_peers && seq > rx_ready_seq[static_cast<size_t>(p)]) {
                        rx_ready_seq[static_cast<size_t>(p)] = seq;
                        store_release_u64(ptr_u64(offsets.host_recv_ready, static_cast<size_t>(p)), seq);
                    }
                }
            }
        }

        // 4b. Advance RX across all inter-domain source peers (one-sided data_sig).
        for (int p = 0; p < num_inter_peers; ++p) {
            for (int iter = 0; iter < cfg.inter_ring; ++iter) {
                const uint64_t next_seq = rx_flush_posted_seq[static_cast<size_t>(p)] + 1;
                const size_t slot = static_cast<size_t>((next_seq - 1) % ring_u64);
                const uint64_t expected_round = (next_seq - 1) / ring_u64 + 1;

                if (transport->read_signal(data_sig_idx(p, slot)) < expected_round) {
                    break;
                }

                const size_t recv_off =
                    cfg.inter_recv_base +
                    (static_cast<size_t>(p) * static_cast<size_t>(cfg.inter_ring) + slot) *
                        cfg.slot_bytes;
                const int fres = transport->post_flush_gpu_recv_async(
                    recv_off, encode_flush_wr_id(p, next_seq));
                if (fres < 0) {
                    break;
                }
                rx_flush_posted_seq[static_cast<size_t>(p)] = next_seq;
                if (fres > 0) {
                    ++inflight_flushes;
                } else if (next_seq > rx_ready_seq[static_cast<size_t>(p)]) {
                    rx_ready_seq[static_cast<size_t>(p)] = next_seq;
                    store_release_u64(ptr_u64(offsets.host_recv_ready, static_cast<size_t>(p)), next_seq);
                }
                did_work = true;
            }
        }

        // 5. Advance ACKs across all inter-domain source peers (8B inline RDMA Write
        //    to remote host ack_sig slot — no GPU data precedes an ACK).
        for (int p = 0; p < num_inter_peers; ++p) {
            const int src_world_rank = peer_world_ranks[static_cast<size_t>(p)];
            const uint64_t acked =
                load_acquire_u64(ptr_u64(offsets.gpu_recv_acked, static_cast<size_t>(p)));
            while (rx_ack_sent[static_cast<size_t>(p)] < acked) {
                const uint64_t ack_seq = rx_ack_sent[static_cast<size_t>(p)] + 1;
                const size_t slot = static_cast<size_t>((ack_seq - 1) % ring_u64);
                const uint64_t ack_round = (ack_seq - 1) / ring_u64 + 1;
                const int ack_qp = static_cast<int>((ack_seq - 1) % static_cast<uint64_t>(num_qps));
                if (transport->sq_available(src_world_rank, ack_qp) < 1) {
                    break;
                }
                const int remote_my_dense =
                    dense_inter_peer_idx(cfg.my_rank, src_world_rank, cfg.nvl_local_ranks);
                const size_t remote_ack_sig_idx =
                    static_cast<size_t>(num_inter_peers) * static_cast<size_t>(cfg.inter_ring) +
                    static_cast<size_t>(remote_my_dense) * static_cast<size_t>(cfg.inter_ring) +
                    slot;

                if (!transport->post_signal_inline(
                        src_world_rank,
                        remote_ack_sig_idx,
                        ack_round,
                        kPpAckWrId,
                        /*signaled=*/true,
                        ack_qp)) {
                    record_error("PPInterDomainIbEngine: post_signal_inline(ack) failed");
                    return false;
                }

                rx_ack_sent[static_cast<size_t>(p)] = ack_seq;
                ++inflight_sends;
                did_work = true;
            }
        }

        return did_work;
    }

    void worker_loop() {
#if defined(__linux__)
        maybe_set_pp_worker_affinity(transport->nic_local_cpulist());
#endif
        int idle_iters = 0;
        while (!stop_flag.load(std::memory_order_acquire) &&
               !error_flag.load(std::memory_order_acquire)) {
            const uint64_t req_before = drain_req.load(std::memory_order_acquire);
            const bool did_work = step();
            const bool nudged = work_nudged.exchange(false, std::memory_order_acq_rel);

            if (req_before > drain_done.load(std::memory_order_relaxed) && is_drained_now()) {
                drain_done.store(req_before, std::memory_order_release);
                std::lock_guard<std::mutex> g(drain_mu);
                drain_cv.notify_all();
            }

            if (did_work || nudged || total_pending_tx > 0 || inflight_sends > 0) {
                idle_iters = 0;
                if (!did_work) {
                    cpu_pause();
                }
            } else {
                if (idle_iters < kSpinBeforeSleep) {
                    ++idle_iters;
                    cpu_pause();
                } else {
                    std::unique_lock<std::mutex> lk(wake_mu);
                    wake_cv.wait_for(lk, std::chrono::microseconds(kIdleSleepUs), [&]() {
                        return stop_flag.load(std::memory_order_acquire) ||
                               tx_has_items.load(std::memory_order_acquire) ||
                               work_nudged.load(std::memory_order_acquire) ||
                               drain_req.load(std::memory_order_acquire) >
                                   drain_done.load(std::memory_order_relaxed);
                    });
                }
            }
        }
        {
            std::lock_guard<std::mutex> g(drain_mu);
            drain_cv.notify_all();
        }
    }
};

PPInterDomainIbEngine::PPInterDomainIbEngine(
    const PPInterConfig& cfg,
    std::shared_ptr<RdmaTransportInterface> transport)
    : impl_(std::make_unique<Impl>(cfg, std::move(transport))) {}

PPInterDomainIbEngine::~PPInterDomainIbEngine() {
    stop();
}

bool PPInterDomainIbEngine::start() {
    if (impl_->running.load(std::memory_order_acquire)) return true;
    if (!impl_->transport) {
        impl_->record_error("PPInterDomainIbEngine: null transport");
        return false;
    }
    if (impl_->num_inter_peers <= 0 ||
        impl_->cfg.inter_ring <= 0 ||
        impl_->cfg.send_ring_depth <= 0 ||
        impl_->cfg.slot_bytes == 0) {
        impl_->record_error("PPInterDomainIbEngine: invalid configuration");
        return false;
    }
    if (static_cast<size_t>(impl_->cfg.send_ring_depth) > (kPpSlotMask + 1)) {
        impl_->record_error("PPInterDomainIbEngine: send_ring_depth exceeds wr_id slot encoding");
        return false;
    }

#ifndef PACE_PP_IB_NO_CUDA
    void* raw = nullptr;
    cudaError_t cerr = cudaHostAlloc(&raw, impl_->offsets.total_bytes, cudaHostAllocMapped);
    if (cerr != cudaSuccess) {
        impl_->record_error(
            std::string("PPInterDomainIbEngine: cudaHostAlloc failed: ") +
            cudaGetErrorString(cerr));
        return false;
    }
    std::memset(raw, 0, impl_->offsets.total_bytes);
    void* dev = nullptr;
    cerr = cudaHostGetDevicePointer(&dev, raw, 0);
    if (cerr != cudaSuccess) {
        cudaFreeHost(raw);
        impl_->record_error(
            std::string("PPInterDomainIbEngine: cudaHostGetDevicePointer failed: ") +
            cudaGetErrorString(cerr));
        return false;
    }
    impl_->host_flags = reinterpret_cast<uint8_t*>(raw);
    impl_->dev_flags = reinterpret_cast<uint64_t>(dev);
#else
    void* raw = nullptr;
    if (posix_memalign(&raw, kCacheLine, impl_->offsets.total_bytes) != 0 || raw == nullptr) {
        impl_->record_error("PPInterDomainIbEngine: posix_memalign failed");
        return false;
    }
    std::memset(raw, 0, impl_->offsets.total_bytes);
    impl_->host_flags = reinterpret_cast<uint8_t*>(raw);
    impl_->dev_flags = reinterpret_cast<uint64_t>(raw);
#endif

    impl_->stop_flag.store(false, std::memory_order_release);
    impl_->running.store(true, std::memory_order_release);
    impl_->worker = std::thread([this]() { impl_->worker_loop(); });
    return true;
}

void PPInterDomainIbEngine::drain() {
    if (!impl_->running.load(std::memory_order_acquire)) return;
    const uint64_t target = impl_->drain_req.fetch_add(1, std::memory_order_acq_rel) + 1;
    impl_->wake_worker();
    std::unique_lock<std::mutex> lk(impl_->drain_mu);
    impl_->drain_cv.wait(lk, [&]() {
        return impl_->drain_done.load(std::memory_order_acquire) >= target ||
               impl_->error_flag.load(std::memory_order_acquire) ||
               impl_->stop_flag.load(std::memory_order_acquire);
    });
}

void PPInterDomainIbEngine::stop() {
    if (impl_->running.exchange(false, std::memory_order_acq_rel)) {
        impl_->stop_flag.store(true, std::memory_order_release);
        impl_->wake_worker();
        if (impl_->worker.joinable()) {
            impl_->worker.join();
        }
    }
    if (impl_->host_flags != nullptr) {
#ifndef PACE_PP_IB_NO_CUDA
        cudaFreeHost(impl_->host_flags);
#else
        std::free(impl_->host_flags);
#endif
        impl_->host_flags = nullptr;
        impl_->dev_flags = 0;
    }
}

void PPInterDomainIbEngine::enqueue_tx(const PPInterTxDesc& desc) {
    {
        std::lock_guard<std::mutex> g(impl_->tx_mu);
        impl_->tx_inbox.push_back(desc);
        impl_->tx_has_items.store(true, std::memory_order_release);
    }
    impl_->wake_worker();
}

void PPInterDomainIbEngine::enqueue_tx_batch(const std::vector<PPInterTxDesc>& descs) {
    if (descs.empty()) return;
    {
        std::lock_guard<std::mutex> g(impl_->tx_mu);
        impl_->tx_inbox.insert(impl_->tx_inbox.end(), descs.begin(), descs.end());
        impl_->tx_has_items.store(true, std::memory_order_release);
    }
    impl_->wake_worker();
}

void PPInterDomainIbEngine::notify_work() {
    impl_->wake_worker();
}

bool PPInterDomainIbEngine::has_error() const {
    return impl_->error_flag.load(std::memory_order_acquire);
}

std::string PPInterDomainIbEngine::error_message() const {
    std::lock_guard<std::mutex> g(impl_->err_mu);
    return impl_->error_msg;
}

int PPInterDomainIbEngine::num_inter_peers() const { return impl_->num_inter_peers; }
int PPInterDomainIbEngine::inter_ring() const { return impl_->cfg.inter_ring; }
int PPInterDomainIbEngine::send_ring_depth() const { return impl_->cfg.send_ring_depth; }
size_t PPInterDomainIbEngine::slot_bytes() const { return impl_->cfg.slot_bytes; }
size_t PPInterDomainIbEngine::inter_recv_base() const { return impl_->cfg.inter_recv_base; }
size_t PPInterDomainIbEngine::inter_send_base() const { return impl_->cfg.inter_send_base; }

size_t PPInterDomainIbEngine::data_sig_idx(int dense_src, size_t slot) const {
    return impl_->data_sig_idx(dense_src, slot);
}

size_t PPInterDomainIbEngine::ack_sig_idx(int dense_dst, size_t slot) const {
    return impl_->ack_sig_idx(dense_dst, slot);
}

size_t PPInterDomainIbEngine::total_signal_count() const {
    return 2 * static_cast<size_t>(impl_->num_inter_peers) * static_cast<size_t>(impl_->cfg.inter_ring);
}

uint64_t PPInterDomainIbEngine::dev_gpu_send_staged(size_t local_slot) const {
    return impl_->dev_u64(impl_->offsets.gpu_send_staged, local_slot);
}

uint64_t PPInterDomainIbEngine::dev_host_send_freed(size_t local_slot) const {
    return impl_->dev_u64(impl_->offsets.host_send_freed, local_slot);
}

uint64_t PPInterDomainIbEngine::dev_host_recv_ready(int dense_src) const {
    return impl_->dev_u64(impl_->offsets.host_recv_ready, static_cast<size_t>(dense_src));
}

uint64_t PPInterDomainIbEngine::dev_gpu_recv_acked(int dense_src) const {
    return impl_->dev_u64(impl_->offsets.gpu_recv_acked, static_cast<size_t>(dense_src));
}

uint64_t* PPInterDomainIbEngine::host_gpu_send_staged(size_t local_slot) {
    return impl_->ptr_u64(impl_->offsets.gpu_send_staged, local_slot);
}

uint64_t* PPInterDomainIbEngine::host_host_send_freed(size_t local_slot) {
    return impl_->ptr_u64(impl_->offsets.host_send_freed, local_slot);
}

uint64_t* PPInterDomainIbEngine::host_host_recv_ready(int dense_src) {
    return impl_->ptr_u64(impl_->offsets.host_recv_ready, static_cast<size_t>(dense_src));
}

uint64_t* PPInterDomainIbEngine::host_gpu_recv_acked(int dense_src) {
    return impl_->ptr_u64(impl_->offsets.gpu_recv_acked, static_cast<size_t>(dense_src));
}

#ifndef PACE_PP_IB_NO_CUDA
PPIbSetupResult create_pp_ib_engine(const Comm& comm, const PPInterConfig& cfg) {
    if (comm.transport.global_comm == nullptr) {
        throw std::runtime_error(
            "[PACE PPComm] Inter-domain one-sided IB Verbs setup requires global_comm for "
            "init-time QP/MR handshake (ncclAllGather), but global_comm is null");
    }

    const int num_inter_peers = cfg.num_ranks - cfg.nvl_local_ranks;
    const size_t num_signals =
        2 * static_cast<size_t>(num_inter_peers) * static_cast<size_t>(cfg.inter_ring);

    auto ib = std::make_shared<IbVerbsTransport>();
    std::string fail_reason;

    bool local_init_ok = ib->init_device(comm.topo.cuda_device_id);
    if (local_init_ok) {
        local_init_ok = ib->register_gpu_mr(comm.buffer.data_buffer, comm.buffer.buffer_bytes);
    }
    if (local_init_ok) {
        local_init_ok = ib->allocate_signal_buffer(num_signals);
    }
    if (!local_init_ok) {
        fail_reason = ib->last_error();
    }

    int global_init_ok = 0;
    if (!pp_allreduce_min_int(
            comm.transport.global_comm,
            comm.launch.kstream.stream(),
            local_init_ok ? 1 : 0,
            &global_init_ok)) {
        global_init_ok = 0;
        if (fail_reason.empty()) {
            fail_reason = "Collective consensus failed during PPComm IB Verbs init";
        }
    }

    if (global_init_ok != 1) {
        ib->shutdown();
        if (fail_reason.empty()) {
            fail_reason = "IB Verbs device/MR/signal initialization failed on one or more ranks";
        }
        throw std::runtime_error(
            "[PACE PPComm] One-sided IB Verbs inter-domain backend initialization failed: " +
            fail_reason);
    }

    std::vector<int> peer_world_ranks(static_cast<size_t>(cfg.num_ranks), -1);
    const int my_dom = cfg.my_rank / cfg.nvl_local_ranks;
    for (int r = 0; r < cfg.num_ranks; ++r) {
        if ((r / cfg.nvl_local_ranks) != my_dom) {
            peer_world_ranks[static_cast<size_t>(r)] = r;
        }
    }

    if (!ib->connect_peers(
            comm.transport.global_comm,
            comm.launch.kstream.stream(),
            cfg.my_rank,
            cfg.num_ranks,
            peer_world_ranks)) {
        fail_reason = ib->last_error();
        ib->shutdown();
        if (fail_reason.empty()) {
            fail_reason = "IB Verbs QP connection handshake failed";
        }
        throw std::runtime_error(
            "[PACE PPComm] One-sided IB Verbs inter-domain connect_peers failed: " + fail_reason);
    }

    auto engine = std::make_unique<PPInterDomainIbEngine>(cfg, ib);
    const bool local_engine_ok = engine->start();
    if (!local_engine_ok) {
        fail_reason = engine->error_message();
    }

    int global_engine_ok = 0;
    if (!pp_allreduce_min_int(
            comm.transport.global_comm,
            comm.launch.kstream.stream(),
            local_engine_ok ? 1 : 0,
            &global_engine_ok)) {
        global_engine_ok = 0;
        if (fail_reason.empty()) {
            fail_reason = "Collective consensus failed during PPInterDomainIbEngine start";
        }
    }

    if (global_engine_ok != 1) {
        engine->stop();
        ib->shutdown();
        if (fail_reason.empty()) {
            fail_reason = "PPInterDomainIbEngine::start failed on one or more ranks";
        }
        throw std::runtime_error(
            "[PACE PPComm] One-sided IB Verbs progress engine start failed: " + fail_reason);
    }

    if (cfg.my_rank == 0 && pp_debug_enabled()) {
        std::printf(
            "[rank %d]: PACE PPComm using one-sided ib_verbs backend "
            "(HCA=%s:%d, dmabuf=%d, data_direct=%d, gdr_flush=%d, inter_peers=%d, inter_ring=%d, send_ring=%d)\n",
            cfg.my_rank,
            ib->hca_name().c_str(),
            ib->port_num(),
            ib->used_dmabuf() ? 1 : 0,
            ib->used_data_direct() ? 1 : 0,
            ib->gdr_flush_enabled() ? 1 : 0,
            num_inter_peers,
            cfg.inter_ring,
            cfg.send_ring_depth);
    }

    PPIbSetupResult res;
    res.hca_name = ib->hca_name();
    res.port_num = ib->port_num();
    res.used_dmabuf = ib->used_dmabuf();
    res.used_data_direct = ib->used_data_direct();
    res.gdr_flush_enabled = ib->gdr_flush_enabled();
    res.transport = std::move(ib);
    res.engine = std::move(engine);
    return res;
}
#endif

}  // namespace pace
