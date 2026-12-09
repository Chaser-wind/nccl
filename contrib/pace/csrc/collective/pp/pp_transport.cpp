// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "collective/pp/ppcomm.hpp"

#include <mutex>
#include <utility>

#include <nccl.h>

#include "util/error.hpp"

namespace pace {

namespace {

std::mutex g_ibverbs_factory_mutex;
InterDomainBackendFactory g_ibverbs_factory = nullptr;

class NcclP2PBackend final : public InterDomainBackend {
public:
    explicit NcclP2PBackend(ncclComm_t comm) : comm_(comm) {}

    const char* name() const override { return "nccl_p2p"; }

    bool available() const override { return comm_ != nullptr; }

    void execute_batch(const std::vector<P2POpDesc>& ops, cudaStream_t stream) override {
        if (ops.empty()) return;
        HOST_ASSERT(comm_ != nullptr);
        NCCLCHECK(ncclGroupStart());
        for (const auto& op : ops) {
            if (op.nbytes == 0) continue;
            if (op.is_send) {
                NCCLCHECK(ncclSend(op.ptr, op.nbytes, ncclUint8, op.peer, comm_, stream));
            } else {
                NCCLCHECK(ncclRecv(op.ptr, op.nbytes, ncclUint8, op.peer, comm_, stream));
            }
        }
        NCCLCHECK(ncclGroupEnd());
    }

private:
    ncclComm_t comm_ = nullptr;
};

class UnavailableInterDomainBackend final : public InterDomainBackend {
public:
    const char* name() const override { return "none"; }

    bool available() const override { return false; }

    void execute_batch(const std::vector<P2POpDesc>& ops, cudaStream_t /*stream*/) override {
        for (const auto& op : ops) {
            HOST_ASSERT(op.nbytes == 0);
        }
    }
};

}  // namespace

void register_ibverbs_p2p_backend_factory(InterDomainBackendFactory factory) {
    std::lock_guard<std::mutex> guard(g_ibverbs_factory_mutex);
    g_ibverbs_factory = std::move(factory);
}

std::unique_ptr<InterDomainBackend> create_inter_domain_backend(
    const Comm& comm, bool allow_nccl_comm) {
    InterDomainBackendFactory ib_factory;
    {
        std::lock_guard<std::mutex> guard(g_ibverbs_factory_mutex);
        ib_factory = g_ibverbs_factory;
    }
    if (ib_factory) {
        auto backend = ib_factory(comm);
        if (backend && backend->available()) {
            return backend;
        }
    }
    if (allow_nccl_comm && comm.transport.global_comm != nullptr) {
        return std::make_unique<NcclP2PBackend>(comm.transport.global_comm);
    }
    return std::make_unique<UnavailableInterDomainBackend>();
}

}  // namespace pace
