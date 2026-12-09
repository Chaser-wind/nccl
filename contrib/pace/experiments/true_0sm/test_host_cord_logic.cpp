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
    std::vector<std::vector<uint8_t>> node_bufs;

    struct NodeQueues {
        std::mutex mu;
        std::deque<uint64_t> send_cqe;
        std::deque<IbRecvEvent> recv_cqe;
        std::atomic<uint64_t> flush_count{0};
        std::atomic<uint64_t> write_count{0};
        std::atomic<uint64_t> write_imm_count{0};
        std::atomic<uint64_t> imm_only_count{0};
        std::atomic<uint64_t> bytes_sent{0};
    };
    std::vector<std::unique_ptr<NodeQueues>> queues;

    MockFabric(int n, int qps, size_t bytes)
        : num_nodes(n), num_qps(qps), buf_bytes(bytes), node_bufs(n) {
        for (int i = 0; i < n; ++i) {
            node_bufs[i].assign(bytes, 0xCC);
            queues.push_back(std::make_unique<NodeQueues>());
        }
    }
};

class MockNodeTransport final : public RdmaTransportInterface {
    MockFabric* fab_;
    int my_node_;
    bool reverse_ooo_;  // simulate out-of-order delivery across multi-QP

public:
    MockNodeTransport(MockFabric* fab, int my_node, bool reverse_ooo = false)
        : fab_(fab), my_node_(my_node), reverse_ooo_(reverse_ooo) {}

    bool post_rdma_write(
        int peer_idx, size_t local_off, size_t remote_off, size_t bytes,
        uint64_t wr_id, bool signaled, int /*qp_hint*/) override {
        if (peer_idx < 0 || peer_idx >= fab_->num_nodes || peer_idx == my_node_) return false;
        if (local_off + bytes > fab_->buf_bytes || remote_off + bytes > fab_->buf_bytes) return false;
        if (bytes > 0) {
            std::memcpy(
                fab_->node_bufs[peer_idx].data() + remote_off,
                fab_->node_bufs[my_node_].data() + local_off,
                bytes);
        }
        auto& q = *fab_->queues[my_node_];
        q.write_count.fetch_add(1, std::memory_order_relaxed);
        q.bytes_sent.fetch_add(bytes, std::memory_order_relaxed);
        if (signaled) {
            std::lock_guard<std::mutex> g(q.mu);
            q.send_cqe.push_back(wr_id);
        }
        return true;
    }

    bool post_rdma_write_imm(
        int peer_idx, size_t local_off, size_t remote_off, size_t bytes,
        uint32_t imm_data, uint64_t wr_id, bool signaled, int qp_hint) override {
        if (peer_idx < 0 || peer_idx >= fab_->num_nodes || peer_idx == my_node_) return false;
        if (local_off + bytes > fab_->buf_bytes || remote_off + bytes > fab_->buf_bytes) return false;
        if (bytes > 0) {
            std::memcpy(
                fab_->node_bufs[peer_idx].data() + remote_off,
                fab_->node_bufs[my_node_].data() + local_off,
                bytes);
        }
        {
            auto& rq = *fab_->queues[peer_idx];
            std::lock_guard<std::mutex> g(rq.mu);
            if (reverse_ooo_ && (qp_hint & 1) && !rq.recv_cqe.empty()) {
                rq.recv_cqe.push_front(IbRecvEvent{my_node_, imm_data});
            } else {
                rq.recv_cqe.push_back(IbRecvEvent{my_node_, imm_data});
            }
        }
        auto& sq = *fab_->queues[my_node_];
        sq.write_imm_count.fetch_add(1, std::memory_order_relaxed);
        sq.bytes_sent.fetch_add(bytes, std::memory_order_relaxed);
        if (signaled) {
            std::lock_guard<std::mutex> g(sq.mu);
            sq.send_cqe.push_back(wr_id);
        }
        return true;
    }

    bool post_imm_only(
        int peer_idx, uint32_t imm_data, uint64_t wr_id, bool signaled, int qp_hint) override {
        if (peer_idx < 0 || peer_idx >= fab_->num_nodes || peer_idx == my_node_) return false;
        {
            auto& rq = *fab_->queues[peer_idx];
            std::lock_guard<std::mutex> g(rq.mu);
            if (reverse_ooo_ && (qp_hint & 1) && !rq.recv_cqe.empty()) {
                rq.recv_cqe.push_front(IbRecvEvent{my_node_, imm_data});
            } else {
                rq.recv_cqe.push_back(IbRecvEvent{my_node_, imm_data});
            }
        }
        auto& sq = *fab_->queues[my_node_];
        sq.imm_only_count.fetch_add(1, std::memory_order_relaxed);
        if (signaled) {
            std::lock_guard<std::mutex> g(sq.mu);
            sq.send_cqe.push_back(wr_id);
        }
        return true;
    }

    int poll_send_cq(uint64_t* out_wr_ids, int max_wc) override {
        auto& sq = *fab_->queues[my_node_];
        std::lock_guard<std::mutex> g(sq.mu);
        int n = 0;
        while (n < max_wc && !sq.send_cqe.empty()) {
            if (out_wr_ids) out_wr_ids[n] = sq.send_cqe.front();
            sq.send_cqe.pop_front();
            ++n;
        }
        return n;
    }

    int poll_recv_cq(IbRecvEvent* out_events, int max_wc) override {
        auto& rq = *fab_->queues[my_node_];
        std::lock_guard<std::mutex> g(rq.mu);
        int n = 0;
        while (n < max_wc && !rq.recv_cqe.empty()) {
            if (out_events) out_events[n] = rq.recv_cqe.front();
            rq.recv_cqe.pop_front();
            ++n;
        }
        return n;
    }

    void flush_gpu_recv(size_t /*gpu_off*/) override {
        fab_->queues[my_node_]->flush_count.fetch_add(1, std::memory_order_relaxed);
    }

    int sq_available(int /*peer_idx*/, int /*qp_hint*/) const override { return 128; }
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

void test_imm_encoding_and_wraparound() {
    for (int is_ack = 0; is_ack <= 1; ++is_ack) {
        for (int node : {0, 1, 7, 63, 1024, 2047}) {
            for (uint64_t slot : {0ULL, 1ULL, 255ULL, 0xFFFFEULL, 0xFFFFFULL, 0x100000ULL, 0x100001ULL, 0x543210ULL}) {
                uint32_t imm = encode_zero_sm_imm(is_ack != 0, node, slot);
                auto dec = decode_zero_sm_imm(imm);
                assert(dec.is_ack == (is_ack != 0));
                assert(dec.orig_node == node);
                assert(dec.slot_low20 == (slot & 0xFFFFFu));
                // Reconstruct around nearby reference slots (including wrap boundaries)
                for (int delta : {-5, -1, 0, 1, 5, 100}) {
                    if (static_cast<int64_t>(slot) + delta < 0) continue;
                    uint64_t ref = static_cast<uint64_t>(static_cast<int64_t>(slot) + delta);
                    uint64_t rec = reconstruct_slot_u64(dec.slot_low20, ref);
                    assert(rec == slot);
                }
            }
        }
    }
    printf("[PASS] IMM 32-bit encoding/decoding & 20-bit wraparound tests\n");
}

void run_ag_case(int num_nodes, int num_local_ranks, int ring, bool use_ring, int num_qps) {
    const size_t slot_bytes = 256;
    const size_t buf_bytes = slot_bytes * static_cast<size_t>(ring) * static_cast<size_t>(num_nodes);
    MockFabric fab(num_nodes, num_qps, buf_bytes);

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
        cords[n]->stop();
    }
}

void run_sg_case(int num_nodes, int num_local_ranks, int ring, int num_qps) {
    const size_t slot_bytes = 256;
    const size_t batch_slot_bytes = slot_bytes * static_cast<size_t>(num_local_ranks);
    const size_t send_area_bytes = batch_slot_bytes * static_cast<size_t>(ring) * static_cast<size_t>(num_nodes);
    const size_t recv_area_bytes = send_area_bytes;
    const size_t buf_bytes = send_area_bytes + recv_area_bytes;
    MockFabric fab(num_nodes, num_qps, buf_bytes);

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
        for (int p = 0; p < num_nodes; ++p) {
            if (p == n) continue;
            assert(load_acq(cords[n]->host_sg_c2_ack(p)) == total_slots);
        }
        cords[n]->stop();
    }
}

}  // namespace

int main() {
    test_imm_encoding_and_wraparound();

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
