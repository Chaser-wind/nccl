#include "runtime/ib_verbs_transport.hpp"
#include "runtime/zero_sm_host_cord.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace pace;

namespace {

inline uint64_t load_acq(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void store_rel(uint64_t* p, uint64_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

struct MockFabric {
    int num_nodes;
    int num_qps;
    size_t buf_bytes;
    size_t num_signals;
    std::vector<std::vector<uint8_t>> node_bufs;

    struct DeferredSig {
        size_t sig_idx = 0;
        uint64_t add_val = 0;
        int countdown = 0;
    };

    struct NodeQueues {
        std::mutex mu;
        std::deque<uint64_t> send_cqe;
        std::unique_ptr<std::atomic<uint64_t>[]> signals;
        std::deque<DeferredSig> deferred_sigs;
        std::atomic<uint64_t> flush_count{0};
        std::atomic<uint64_t> write_count{0};
        std::atomic<uint64_t> write_atomic_count{0};
        std::atomic<uint64_t> atomic_only_count{0};
        std::atomic<uint64_t> ooo_reorders{0};
        std::atomic<uint64_t> bytes_sent{0};

        explicit NodeQueues(size_t n_sigs)
            : signals(std::make_unique<std::atomic<uint64_t>[]>(n_sigs)) {
            for (size_t i = 0; i < n_sigs; ++i) {
                signals[i].store(0, std::memory_order_relaxed);
            }
        }
    };
    std::vector<std::unique_ptr<NodeQueues>> queues;

    MockFabric(int n, int qps, size_t bytes, size_t n_signals)
        : num_nodes(n), num_qps(qps), buf_bytes(bytes), num_signals(n_signals), node_bufs(n) {
        for (int i = 0; i < n; ++i) {
            node_bufs[i].assign(bytes, 0xCC);
            queues.push_back(std::make_unique<NodeQueues>(n_signals));
        }
    }
};

class MockNodeTransport final : public RdmaTransportInterface {
    static constexpr int kMockMaxSendWr = 128;

    struct MockSqEntry {
        uint64_t user_wr_id = 0;
        uint8_t wr_count = 0;
    };

    struct MockQpSq {
        int inflight = 0;
        std::deque<MockSqEntry> ring;
    };

    struct PendingCqe {
        int peer_idx = 0;
        int qp_idx = 0;
        uint64_t user_wr_id = 0;
        uint32_t entries_to_drain = 0;
    };

    MockFabric* fab_;
    int my_node_;
    bool reverse_ooo_;  // simulate out-of-order signal arrival across multi-QP
    mutable std::mutex sq_mu_;
    std::vector<std::vector<MockQpSq>> sqs_;
    std::deque<PendingCqe> send_cq_;

    void deliver_remote_signal(int peer_idx, size_t remote_sig_idx, uint64_t add_val, int qp_hint) {
        auto& rq = *fab_->queues[peer_idx];
        if (reverse_ooo_ && fab_->num_qps > 1 && (qp_hint % 2 == 0)) {
            std::lock_guard<std::mutex> g(rq.mu);
            rq.deferred_sigs.push_back(MockFabric::DeferredSig{remote_sig_idx, add_val, 3});
            rq.ooo_reorders.fetch_add(1, std::memory_order_relaxed);
        } else {
            rq.signals[remote_sig_idx].fetch_add(add_val, std::memory_order_release);
        }
    }

public:
    MockNodeTransport(MockFabric* fab, int my_node, bool reverse_ooo = false)
        : fab_(fab), my_node_(my_node), reverse_ooo_(reverse_ooo) {
        sqs_.resize(static_cast<size_t>(fab_->num_nodes));
        for (int p = 0; p < fab_->num_nodes; ++p) {
            sqs_[static_cast<size_t>(p)].resize(static_cast<size_t>(fab_->num_qps));
        }
    }

    bool post_rdma_write(
        int peer_idx, size_t local_off, size_t remote_off, size_t bytes,
        uint64_t wr_id, bool signaled, int qp_hint) override {
        if (peer_idx < 0 || peer_idx >= fab_->num_nodes || peer_idx == my_node_) return false;
        if (local_off + bytes > fab_->buf_bytes || remote_off + bytes > fab_->buf_bytes) return false;
        const int qp_idx = (qp_hint >= 0 ? qp_hint : 0) % fab_->num_qps;
        {
            std::lock_guard<std::mutex> g(sq_mu_);
            auto& sq = sqs_[static_cast<size_t>(peer_idx)][static_cast<size_t>(qp_idx)];
            if (sq.inflight + 1 > kMockMaxSendWr) return false;
            sq.inflight += 1;
            sq.ring.push_back(MockSqEntry{wr_id, 1});
            if (signaled) {
                send_cq_.push_back(PendingCqe{peer_idx, qp_idx, wr_id, static_cast<uint32_t>(sq.ring.size())});
            }
        }
        if (bytes > 0) {
            std::memcpy(
                fab_->node_bufs[peer_idx].data() + remote_off,
                fab_->node_bufs[my_node_].data() + local_off,
                bytes);
        }
        auto& q = *fab_->queues[my_node_];
        q.write_count.fetch_add(1, std::memory_order_relaxed);
        q.bytes_sent.fetch_add(bytes, std::memory_order_relaxed);
        return true;
    }

    bool post_rdma_write_atomic_fa(
        int peer_idx, size_t local_off, size_t remote_off, size_t bytes,
        size_t remote_sig_idx, uint64_t add_val, uint64_t wr_id,
        bool signaled, int qp_hint) override {
        if (peer_idx < 0 || peer_idx >= fab_->num_nodes || peer_idx == my_node_) return false;
        if (remote_sig_idx >= fab_->num_signals) return false;
        if (local_off + bytes > fab_->buf_bytes || remote_off + bytes > fab_->buf_bytes) return false;
        const int qp_idx = (qp_hint >= 0 ? qp_hint : 0) % fab_->num_qps;
        const uint8_t need_wr = (bytes > 0) ? 2 : 1;
        {
            std::lock_guard<std::mutex> g(sq_mu_);
            auto& sq = sqs_[static_cast<size_t>(peer_idx)][static_cast<size_t>(qp_idx)];
            if (sq.inflight + need_wr > kMockMaxSendWr) return false;
            sq.inflight += need_wr;
            sq.ring.push_back(MockSqEntry{wr_id, need_wr});
            if (signaled) {
                send_cq_.push_back(PendingCqe{peer_idx, qp_idx, wr_id, static_cast<uint32_t>(sq.ring.size())});
            }
        }
        if (bytes > 0) {
            std::memcpy(
                fab_->node_bufs[peer_idx].data() + remote_off,
                fab_->node_bufs[my_node_].data() + local_off,
                bytes);
        }
        deliver_remote_signal(peer_idx, remote_sig_idx, add_val, qp_idx);
        auto& sq = *fab_->queues[my_node_];
        sq.write_atomic_count.fetch_add(1, std::memory_order_relaxed);
        sq.bytes_sent.fetch_add(bytes, std::memory_order_relaxed);
        return true;
    }

    bool post_atomic_fa(
        int peer_idx, size_t remote_sig_idx, uint64_t add_val,
        uint64_t wr_id, bool signaled, int qp_hint) override {
        if (peer_idx < 0 || peer_idx >= fab_->num_nodes || peer_idx == my_node_) return false;
        if (remote_sig_idx >= fab_->num_signals) return false;
        const int qp_idx = (qp_hint >= 0 ? qp_hint : 0) % fab_->num_qps;
        {
            std::lock_guard<std::mutex> g(sq_mu_);
            auto& sq = sqs_[static_cast<size_t>(peer_idx)][static_cast<size_t>(qp_idx)];
            if (sq.inflight + 1 > kMockMaxSendWr) return false;
            sq.inflight += 1;
            sq.ring.push_back(MockSqEntry{wr_id, 1});
            if (signaled) {
                send_cq_.push_back(PendingCqe{peer_idx, qp_idx, wr_id, static_cast<uint32_t>(sq.ring.size())});
            }
        }
        deliver_remote_signal(peer_idx, remote_sig_idx, add_val, qp_idx);
        fab_->queues[my_node_]->atomic_only_count.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    uint64_t read_signal(size_t sig_idx) const override {
        if (sig_idx >= fab_->num_signals) return 0;
        auto& rq = *fab_->queues[my_node_];
        if (reverse_ooo_ && fab_->num_qps > 1) {
            std::lock_guard<std::mutex> g(rq.mu);
            for (auto it = rq.deferred_sigs.begin(); it != rq.deferred_sigs.end(); ) {
                if (--it->countdown <= 0) {
                    rq.signals[it->sig_idx].fetch_add(it->add_val, std::memory_order_release);
                    it = rq.deferred_sigs.erase(it);
                } else {
                    ++it;
                }
            }
        }
        return rq.signals[sig_idx].load(std::memory_order_acquire);
    }

    int poll_send_cq(uint64_t* out_wr_ids, int max_wc) override {
        std::lock_guard<std::mutex> g(sq_mu_);
        int n = 0;
        while (n < max_wc && !send_cq_.empty()) {
            const auto cqe = send_cq_.front();
            send_cq_.pop_front();
            auto& sq = sqs_[static_cast<size_t>(cqe.peer_idx)][static_cast<size_t>(cqe.qp_idx)];
            while (!sq.ring.empty()) {
                const auto ent = sq.ring.front();
                sq.ring.pop_front();
                sq.inflight -= static_cast<int>(ent.wr_count);
                assert(sq.inflight >= 0);
                if (ent.user_wr_id == cqe.user_wr_id) break;
            }
            if (out_wr_ids) out_wr_ids[n] = cqe.user_wr_id;
            ++n;
        }
        return n;
    }

    void flush_gpu_recv(size_t /*gpu_off*/) override {
        fab_->queues[my_node_]->flush_count.fetch_add(1, std::memory_order_relaxed);
    }

    int sq_available(int peer_idx, int qp_hint) const override {
        if (peer_idx < 0 || peer_idx >= fab_->num_nodes) return 0;
        const int qp_idx = (qp_hint >= 0 ? qp_hint : 0) % fab_->num_qps;
        std::lock_guard<std::mutex> g(sq_mu_);
        return std::max(0, kMockMaxSendWr - sqs_[static_cast<size_t>(peer_idx)][static_cast<size_t>(qp_idx)].inflight);
    }

    int num_qps_per_peer() const override { return fab_->num_qps; }
};

void wait_flag_geq(const uint64_t* ptr, uint64_t target, const char* label) {
    auto start = std::chrono::steady_clock::now();
    while (load_acq(ptr) < target) {
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(5)) {
            fprintf(stderr, "TIMEOUT waiting for %s >= %llu (actual=%llu)\n",
                    label, static_cast<unsigned long long>(target),
                    static_cast<unsigned long long>(load_acq(ptr)));
            std::abort();
        }
        std::this_thread::yield();
    }
}

void test_signal_index_layout() {
    for (int num_nodes : {2, 3, 4, 8, 16}) {
        for (int ring : {1, 2, 4, 8}) {
            const size_t total = ZeroSmHostCord::required_signals(num_nodes, ring);
            assert(total == static_cast<size_t>(2 * num_nodes * ring));
            std::vector<int> seen(total, 0);
            for (int n = 0; n < num_nodes; ++n) {
                for (int r = 0; r < ring; ++r) {
                    const size_t d = ZeroSmHostCord::data_signal_idx(n, static_cast<size_t>(r), ring);
                    const size_t a = ZeroSmHostCord::ack_signal_idx(n, static_cast<size_t>(r), num_nodes, ring);
                    assert(d < total && a < total && d != a);
                    seen[d] += 1;
                    seen[a] += 1;
                }
            }
            for (size_t i = 0; i < total; ++i) {
                assert(seen[i] == 1);
            }
        }
    }
    printf("[PASS] One-sided signal buffer index layout (data_sig / ack_sig bijection) verified\n");
}

void run_ag_case(int num_nodes, int num_local_ranks, int ring, bool use_ring, int num_qps) {
    const size_t slot_bytes = 256;
    const size_t buf_bytes = slot_bytes * static_cast<size_t>(ring) * static_cast<size_t>(num_nodes);
    const size_t num_signals = ZeroSmHostCord::required_signals(num_nodes, ring);
    MockFabric fab(num_nodes, num_qps, buf_bytes, num_signals);

    std::vector<std::shared_ptr<MockNodeTransport>> transports;
    std::vector<std::unique_ptr<ZeroSmHostCord>> cords;
    for (int n = 0; n < num_nodes; ++n) {
        ZeroSmHostCordConfig cfg;
        cfg.mode = ZeroSmHostCordMode::AG;
        cfg.rank = n * num_local_ranks;  // rail 0
        cfg.num_local_ranks = num_local_ranks;
        cfg.num_ranks = num_nodes * num_local_ranks;
        cfg.ring = ring;
        cfg.slot_bytes = slot_bytes;
        cfg.ag_use_ring = use_ring;
        auto tr = std::make_shared<MockNodeTransport>(&fab, n, num_qps > 1);
        auto cord = std::make_unique<ZeroSmHostCord>(cfg, tr);
        assert(cord->start());
        transports.push_back(std::move(tr));
        cords.push_back(std::move(cord));
    }

    const std::vector<int> call_slots = {1, ring + 3, 2 * ring + 1};
    uint64_t total_slots = 0;
    for (int s : call_slots) total_slots += static_cast<uint64_t>(s);

    auto make_pattern = [](int orig_node, uint64_t slot, size_t byte_idx) -> uint8_t {
        return static_cast<uint8_t>((orig_node * 37 + slot * 13 + byte_idx) & 0xFFu);
    };

    // Simulate GPU copy_stream + host_sync/ack_relay per node concurrently.
    std::vector<std::thread> gpu_sim;
    for (int n = 0; n < num_nodes; ++n) {
        gpu_sim.emplace_back([&, n]() {
            if (n % 2 == 1) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            ZeroSmHostCord* cord = cords[n].get();
            uint64_t base_slot = 0;
            for (int send_times : call_slots) {
                cord->enqueue_ag_op(AgHostOp{base_slot, send_times, slot_bytes, use_ring});
                const int c3_lag = std::min(send_times, ring) - 1;

                auto do_c1c2 = [&](int st) {
                    const uint64_t gslot = base_slot + static_cast<uint64_t>(st);
                    const uint64_t s = gslot + 1;
                    const uint64_t wait_val = (gslot >= static_cast<uint64_t>(ring)) ? (s - static_cast<uint64_t>(ring)) : 0;
                    if (wait_val > 0) {
                        wait_flag_geq(cord->host_ag_c1_ready(), wait_val, "ag_c1_ready");
                    }
                    // Write deterministic payload into local_rdma_send_ptr(gslot)
                    const size_t send_off = slot_bytes * (static_cast<size_t>(ring) * static_cast<size_t>(n) + (gslot % static_cast<size_t>(ring)));
                    for (size_t b = 0; b < slot_bytes; ++b) {
                        fab.node_bufs[n][send_off + b] = make_pattern(n, s, b);
                    }
                    store_rel(cord->host_ag_c1_done(), s);
                    // Simulate local NVL c2 completing
                    store_rel(cord->host_ag_c2_all_done(), s);
                };

                auto do_c3 = [&](int c3_st) {
                    const uint64_t gslot = base_slot + static_cast<uint64_t>(c3_st);
                    const uint64_t s = gslot + 1;
                    for (int orig = 0; orig < num_nodes; ++orig) {
                        if (orig == n) continue;
                        wait_flag_geq(cord->host_ag_c3_ready(orig), s, "ag_c3_ready");
                        const size_t recv_off = slot_bytes * (static_cast<size_t>(ring) * static_cast<size_t>(orig) + (gslot % static_cast<size_t>(ring)));
                        for (size_t b = 0; b < slot_bytes; ++b) {
                            uint8_t got = fab.node_bufs[n][recv_off + b];
                            uint8_t exp = make_pattern(orig, s, b);
                            if (got != exp) {
                                fprintf(stderr, "AG DATA MISMATCH node=%d orig=%d slot=%llu byte=%zu got=%u exp=%u\n",
                                        n, orig, static_cast<unsigned long long>(s), b, got, exp);
                                std::abort();
                            }
                        }
                    }
                    store_rel(cord->host_ag_c3_all_done(), s);
                };

                for (int st = 0; st < send_times; ++st) {
                    do_c1c2(st);
                    if (st >= c3_lag) {
                        do_c3(st - c3_lag);
                    }
                }
                for (int c3_st = send_times - c3_lag; c3_st < send_times; ++c3_st) {
                    do_c3(c3_st);
                }
                base_slot += static_cast<uint64_t>(send_times);
            }
        });
    }

    for (auto& t : gpu_sim) t.join();
    for (int n = 0; n < num_nodes; ++n) {
        cords[n]->drain();
        assert(!cords[n]->has_error());
        assert(load_acq(cords[n]->host_ag_c1_ready()) == total_slots);
        assert(fab.queues[n]->flush_count.load() == total_slots * static_cast<uint64_t>(num_nodes - 1));
        assert(fab.queues[n]->write_atomic_count.load() == total_slots * static_cast<uint64_t>(num_nodes - 1));
        assert(fab.queues[n]->atomic_only_count.load() ==
               total_slots * static_cast<uint64_t>(use_ring ? 1 : (num_nodes - 1)));
        if (num_qps > 1) {
            assert(fab.queues[n]->ooo_reorders.load() > 0);
        }
        for (int p = 0; p < num_nodes; ++p) {
            if (p == n) continue;
            for (int q = 0; q < num_qps; ++q) {
                assert(transports[n]->sq_available(p, q) == 128);
            }
        }
        cords[n]->stop();
    }
}

void run_sg_case(int num_nodes, int num_local_ranks, int ring, int num_qps) {
    const size_t slot_bytes = 256;
    const size_t batch_slot_bytes = slot_bytes * static_cast<size_t>(num_local_ranks);
    const size_t send_area_bytes = batch_slot_bytes * static_cast<size_t>(ring) * static_cast<size_t>(num_nodes);
    const size_t recv_area_bytes = send_area_bytes;
    const size_t buf_bytes = send_area_bytes + recv_area_bytes;
    const size_t num_signals = ZeroSmHostCord::required_signals(num_nodes, ring);
    MockFabric fab(num_nodes, num_qps, buf_bytes, num_signals);

    std::vector<std::shared_ptr<MockNodeTransport>> transports;
    std::vector<std::unique_ptr<ZeroSmHostCord>> cords;
    for (int n = 0; n < num_nodes; ++n) {
        ZeroSmHostCordConfig cfg;
        cfg.mode = ZeroSmHostCordMode::SG;
        cfg.rank = n * num_local_ranks;
        cfg.num_local_ranks = num_local_ranks;
        cfg.num_ranks = num_nodes * num_local_ranks;
        cfg.ring = ring;
        cfg.slot_bytes = slot_bytes;
        auto tr = std::make_shared<MockNodeTransport>(&fab, n, num_qps > 1);
        auto cord = std::make_unique<ZeroSmHostCord>(cfg, tr);
        assert(cord->start());
        transports.push_back(std::move(tr));
        cords.push_back(std::move(cord));
    }

    struct SgCallSpec {
        int send_times;
        size_t last_slot_bytes;
    };
    const std::vector<SgCallSpec> calls = {
        {1, 64},            // single-slot partial
        {ring + 2, 128},    // multi-slot partial tail
        {ring + 1, 256},    // full final slot
    };
    uint64_t total_slots = 0;
    for (const auto& c : calls) total_slots += static_cast<uint64_t>(c.send_times);

    auto make_pattern = [](int src_node, int dst_node, int sub_p, uint64_t slot, size_t byte_idx) -> uint8_t {
        return static_cast<uint8_t>((src_node * 53 + dst_node * 19 + sub_p * 7 + slot * 11 + byte_idx) & 0xFFu);
    };

    std::vector<std::thread> gpu_sim;
    for (int n = 0; n < num_nodes; ++n) {
        gpu_sim.emplace_back([&, n]() {
            if (n == num_nodes - 1) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            ZeroSmHostCord* cord = cords[n].get();
            uint64_t base_slot = 0;
            for (const auto& call : calls) {
                cord->enqueue_sg_op(SgHostOp{base_slot, call.send_times, call.last_slot_bytes});

                // Simulate dual-stream c1 (producer) and c2/c3 (consumer) concurrently per node!
                std::thread c1_thr([&]() {
                    for (int st = 0; st < call.send_times; ++st) {
                        const uint64_t gslot = base_slot + static_cast<uint64_t>(st);
                        const uint64_t s = gslot + 1;
                        const uint64_t wait_val = (gslot >= static_cast<uint64_t>(ring)) ? (s - static_cast<uint64_t>(ring)) : 0;
                        const bool is_last = (st + 1 == call.send_times);
                        const size_t valid_bytes = (is_last && call.last_slot_bytes < slot_bytes)
                                                       ? call.last_slot_bytes : slot_bytes;
                        for (int dst = 0; dst < num_nodes; ++dst) {
                            if (dst == n) continue;
                            if (wait_val > 0) {
                                wait_flag_geq(cord->host_sg_c2_ack(dst), wait_val, "sg_c2_ack");
                            }
                            const size_t src_base = static_cast<size_t>(dst) * static_cast<size_t>(ring) * batch_slot_bytes +
                                                    batch_slot_bytes * (gslot % static_cast<size_t>(ring));
                            for (int p = 0; p < num_local_ranks; ++p) {
                                const size_t sub_off = src_base + static_cast<size_t>(p) * slot_bytes;
                                for (size_t b = 0; b < valid_bytes; ++b) {
                                    fab.node_bufs[n][sub_off + b] = make_pattern(n, dst, p, s, b);
                                }
                                // Poison padding tail to verify partial transfers never depend on padding
                                for (size_t b = valid_bytes; b < slot_bytes; ++b) {
                                    fab.node_bufs[n][sub_off + b] = 0xEE;
                                }
                            }
                            store_rel(cord->host_sg_c2_all_got(dst), s);
                        }
                    }
                });

                std::thread c3_thr([&]() {
                    for (int st = 0; st < call.send_times; ++st) {
                        const uint64_t gslot = base_slot + static_cast<uint64_t>(st);
                        const uint64_t s = gslot + 1;
                        const bool is_last = (st + 1 == call.send_times);
                        const size_t valid_bytes = (is_last && call.last_slot_bytes < slot_bytes)
                                                       ? call.last_slot_bytes : slot_bytes;
                        for (int src = 0; src < num_nodes; ++src) {
                            if (src == n) continue;
                            wait_flag_geq(cord->host_sg_c3_signal(src), s, "sg_c3_signal");
                            const size_t recv_base = send_area_bytes +
                                                     batch_slot_bytes * (static_cast<size_t>(ring) * static_cast<size_t>(src) +
                                                                         (gslot % static_cast<size_t>(ring)));
                            for (int p = 0; p < num_local_ranks; ++p) {
                                const size_t sub_off = recv_base + static_cast<size_t>(p) * slot_bytes;
                                for (size_t b = 0; b < valid_bytes; ++b) {
                                    uint8_t got = fab.node_bufs[n][sub_off + b];
                                    uint8_t exp = make_pattern(src, n, p, s, b);
                                    if (got != exp) {
                                        fprintf(stderr, "SG DATA MISMATCH dst=%d src=%d p=%d slot=%llu byte=%zu got=%u exp=%u\n",
                                                n, src, p, static_cast<unsigned long long>(s), b, got, exp);
                                        std::abort();
                                    }
                                }
                            }
                            store_rel(cord->host_sg_c3_ack(src), s);
                        }
                    }
                });

                c1_thr.join();
                c3_thr.join();
                base_slot += static_cast<uint64_t>(call.send_times);
            }
        });
    }

    for (auto& t : gpu_sim) t.join();

    // Verify exact tail-slot byte transmission savings (no padding transmitted on partial last slots).
    uint64_t expected_bytes_per_peer = 0;
    for (const auto& c : calls) {
        expected_bytes_per_peer += static_cast<uint64_t>(c.send_times - 1) * batch_slot_bytes;
        expected_bytes_per_peer += static_cast<uint64_t>(num_local_ranks) * c.last_slot_bytes;
    }
    const uint64_t expected_total_bytes_per_node = expected_bytes_per_peer * static_cast<uint64_t>(num_nodes - 1);

    for (int n = 0; n < num_nodes; ++n) {
        cords[n]->drain();
        assert(!cords[n]->has_error());
        assert(fab.queues[n]->bytes_sent.load() == expected_total_bytes_per_node);
        assert(fab.queues[n]->flush_count.load() == total_slots * static_cast<uint64_t>(num_nodes - 1));
        assert(fab.queues[n]->write_atomic_count.load() == total_slots * static_cast<uint64_t>(num_nodes - 1));
        assert(fab.queues[n]->atomic_only_count.load() == total_slots * static_cast<uint64_t>(num_nodes - 1));
        if (num_qps > 1) {
            assert(fab.queues[n]->ooo_reorders.load() > 0);
        }
        for (int p = 0; p < num_nodes; ++p) {
            if (p == n) continue;
            assert(load_acq(cords[n]->host_sg_c2_ack(p)) == total_slots);
            for (int q = 0; q < num_qps; ++q) {
                assert(transports[n]->sq_available(p, q) == 128);
            }
        }
        cords[n]->stop();
    }
}

}  // namespace

int main() {
    test_signal_index_layout();

    int ag_cases = 0;
    for (int num_nodes : {2, 3, 4, 8}) {
        for (int nvl : {1, 2, 4, 8}) {
            for (int ring : {1, 2, 4}) {
                // Sweep ring & broadcast, single-QP & multi-QP (with OOO delivery)
                if (ring == 2 || nvl == 1 || (num_nodes <= 4 && nvl <= 4)) {
                    run_ag_case(num_nodes, nvl, ring, true, (ring == 4) ? 2 : 1);
                    ++ag_cases;
                    run_ag_case(num_nodes, nvl, ring, false, (ring == 4) ? 2 : 1);
                    ++ag_cases;
                }
            }
        }
    }
    printf("[PASS] AG ZeroSmHostCord multi-threaded ring & broadcast simulations (%d cases, N in {2,3,4,8}, NVL in {1,2,4,8}, R in {1,2,4}, Q in {1,2})\n", ag_cases);

    int sg_cases = 0;
    for (int num_nodes : {2, 3, 4, 8}) {
        for (int nvl : {1, 2, 4, 8}) {
            for (int ring : {1, 2, 4}) {
                if (ring == 2 || nvl == 1 || (num_nodes <= 4 && nvl <= 4)) {
                    run_sg_case(num_nodes, nvl, ring, (ring == 4) ? 2 : 1);
                    ++sg_cases;
                }
            }
        }
    }
    printf("[PASS] SG ZeroSmHostCord multi-threaded simulations + exact partial last_slot_bytes (%d cases, N in {2,3,4,8}, NVL in {1,2,4,8}, R in {1,2,4}, Q in {1,2})\n", sg_cases);

    printf("\nAll ZeroSmHostCord C++ state machine tests PASSED!\n");
    return 0;
}
