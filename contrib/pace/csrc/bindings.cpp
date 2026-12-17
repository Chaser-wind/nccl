
#include <cassert>
#include <cstddef>
#include <nccl.h>
#include <optional>
#include <torch/python.h>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <torch/types.h>
#include "jit/pace_jit.hpp"
#include "runtime/gincomm.hpp"
#include "collective/pp/ppcomm.hpp"
#include "collective/pacecomm.hpp"
#include "services/nccl_comm_cache.hpp"
#include <cstring>
#include <vector>
#include <string>
#include <stdexcept>


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "PACE: Parallelism Aware Collective Engine";

    pybind11::class_<deep_jit::Runtime<deep_jit::CUDA>,
                     std::shared_ptr<deep_jit::Runtime<deep_jit::CUDA>>>(
        m, "Runtime", pybind11::module_local());

    m.def("init_jit", &pace::jit::init,
          py::arg("library_root"),
          py::arg("nccl_include_dir") = "",
          py::arg("extra_sig") = "");
    m.def("get_jit", &pace::jit::get_runtime_shared);
    m.def("get_kernel_backend", [](int requested) {
        return std::string(pace::jit::kernel_backend_name(pace::jit::resolve_kernel_backend(requested)));
    }, py::arg("requested") = 0);
    m.def("get_device_arch", &pace::jit::get_device_arch);

    m.def("has_cached_comm", [](const std::vector<int>& key) {
        return pace::NcclCommRegistry::instance().has(key);
    });
    m.def("cached_comm_count", []() {
        return pace::NcclCommRegistry::instance().size();
    });

    pybind11::class_<pace::EventHandle>(m, "EventHandle")
        .def(pybind11::init<>())
        .def("current_stream_wait", &pace::EventHandle::current_stream_wait)
        .def("host_wait", &pace::EventHandle::host_wait)
        .def("host_query", &pace::EventHandle::host_query)
        .def("wait", &pace::EventHandle::wait);

    // Collectives HAVE-A pace::Comm (composition; see runtime/gincomm.hpp).
    // The lifecycle methods live on Comm, so each collective exposes them to
    // Python via thin forwarding lambdas to its `.comm` member.
    pybind11::class_<pace::SGComm>(m, "SGComm")
        .def(pybind11::init<int, int, int, int, int, int, int, std::vector<int>, bool, bool, int, bool, int, int, int>(),
             pybind11::arg("rank"), pybind11::arg("num_ranks"), pybind11::arg("num_local_ranks"), pybind11::arg("unroll"),
             pybind11::arg("nvl_ring"), pybind11::arg("rdma_ring"), pybind11::arg("num_sms"), pybind11::arg("topo_key"),
             pybind11::arg("use_graph") = false, pybind11::arg("force_graph_capture") = false,
             pybind11::arg("min_graph_nodes") = 32, pybind11::arg("d2d_over_p2p") = false,
             pybind11::arg("kernel_backend") = 0, pybind11::arg("p2p_domain_size") = 0,
             pybind11::arg("zero_sm_rdma_backend") = 0)
        .def("get_head_info", [](pace::SGComm& s) { return s.comm.GenHeadInfo(); })
        .def("get_stream", [](pace::SGComm& s) { return s.comm.GetStream(); })
        .def("get_shared_memory_bytes", [](pace::SGComm& s) { return s.comm.GetSharedMemoryBytes(); })
        .def("connect", [](pace::SGComm& s, pybind11::bytearray h) { return s.comm.Connect(h); })
        .def("destroy", [](pace::SGComm& s) { s.comm.Destroy(); })
        .def("scatter_gather", &pace::SGComm::ScatterGather, py::call_guard<py::gil_scoped_release>())
        .def("is_ring_mode", &pace::SGComm::is_ring_mode)
        .def("num_sms", &pace::SGComm::num_sms)
        .def_property_readonly("p2p_domain_size", &pace::SGComm::p2p_domain_size)
        .def_property_readonly("num_p2p_domains", &pace::SGComm::num_p2p_domains)
        .def_property_readonly("nccl_lsa_team_size", &pace::SGComm::nccl_lsa_team_size)
        .def_property_readonly("zero_sm_rdma_backend", &pace::SGComm::zero_sm_rdma_backend);

    pybind11::class_<pace::AGComm>(m, "AGComm")
        .def(pybind11::init<int, int, int, int, int, int, int, bool, bool, bool, int, std::vector<int>, bool, int, int, int>(),
             pybind11::arg("rank"), pybind11::arg("num_ranks"), pybind11::arg("num_local_ranks"), pybind11::arg("unroll"),
             pybind11::arg("nvl_ring"), pybind11::arg("rdma_ring"), pybind11::arg("num_sms"), pybind11::arg("use_ring"),
             pybind11::arg("use_graph"), pybind11::arg("force_graph_capture"), pybind11::arg("min_graph_nodes"),
             pybind11::arg("topo_key"), pybind11::arg("d2d_over_p2p") = false,
             pybind11::arg("kernel_backend") = 0, pybind11::arg("p2p_domain_size") = 0,
             pybind11::arg("zero_sm_rdma_backend") = 0)
        .def("get_head_info", [](pace::AGComm& s) { return s.comm.GenHeadInfo(); })
        .def("get_stream", [](pace::AGComm& s) { return s.comm.GetStream(); })
        .def("get_shared_memory_bytes", [](pace::AGComm& s) { return s.comm.GetSharedMemoryBytes(); })
        .def("connect", [](pace::AGComm& s, pybind11::bytearray h) { return s.comm.Connect(h); })
        .def("destroy", [](pace::AGComm& s) { s.comm.Destroy(); })
        .def("all_gather", &pace::AGComm::AllGather, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("p2p_domain_size", &pace::AGComm::p2p_domain_size)
        .def_property_readonly("num_p2p_domains", &pace::AGComm::num_p2p_domains)
        .def_property_readonly("nccl_lsa_team_size", &pace::AGComm::nccl_lsa_team_size)
        .def_property_readonly("zero_sm_rdma_backend", &pace::AGComm::zero_sm_rdma_backend);

    pybind11::class_<pace::RSComm>(m, "RSComm")
        .def(pybind11::init<int, int, int, int, int, int, int, bool, std::vector<int>, int, int>(),
             pybind11::arg("rank"), pybind11::arg("num_ranks"), pybind11::arg("num_local_ranks"), pybind11::arg("unroll"),
             pybind11::arg("nvl_ring"), pybind11::arg("rdma_ring"), pybind11::arg("num_sms"), pybind11::arg("use_wg"),
             pybind11::arg("topo_key"), pybind11::arg("kernel_backend") = 0, pybind11::arg("p2p_domain_size") = 0)
        .def("get_head_info", [](pace::RSComm& s) { return s.comm.GenHeadInfo(); })
        .def("get_stream", [](pace::RSComm& s) { return s.comm.GetStream(); })
        .def("get_shared_memory_bytes", [](pace::RSComm& s) { return s.comm.GetSharedMemoryBytes(); })
        .def("connect", [](pace::RSComm& s, pybind11::bytearray h) { return s.comm.Connect(h); })
        .def("destroy", [](pace::RSComm& s) { s.comm.Destroy(); })
        .def("out_numel_alignment", &pace::RSComm::out_numel_alignment)
        .def("reduce_scatter", &pace::RSComm::ReduceScatter, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("p2p_domain_size", &pace::RSComm::p2p_domain_size)
        .def_property_readonly("num_p2p_domains", &pace::RSComm::num_p2p_domains)
        .def_property_readonly("nccl_lsa_team_size", &pace::RSComm::nccl_lsa_team_size);

    pybind11::class_<pace::PPComm>(m, "PPComm")
        .def(pybind11::init<int, int, int, int, int, int, int, std::vector<int>, bool, int, int, int>(),
             pybind11::arg("rank"), pybind11::arg("num_ranks"), pybind11::arg("num_local_ranks"),
             pybind11::arg("unroll") = 16, pybind11::arg("nvl_ring") = 4, pybind11::arg("rdma_ring") = 4,
             pybind11::arg("device_id") = -1, pybind11::arg("topo_key") = std::vector<int>{},
             pybind11::arg("has_nccl_comm") = true, pybind11::arg("p2p_domain_size") = 0,
             pybind11::arg("num_sms") = 0, pybind11::arg("kernel_backend") = 0)
        .def("get_head_info", [](pace::PPComm& s) { return s.comm.GenHeadInfo(); })
        .def("get_stream", [](pace::PPComm& s) { return s.comm.GetStream(); })
        .def("get_shared_memory_bytes", [](pace::PPComm& s) { return s.comm.GetSharedMemoryBytes(); })
        .def("connect", &pace::PPComm::Connect, pybind11::arg("head_info") = pybind11::bytearray())
        .def("connect_ipc", &pace::PPComm::ConnectIpc, pybind11::arg("head_info") = pybind11::bytearray())
        .def("connect_nccl", &pace::PPComm::ConnectNccl, pybind11::arg("head_info") = pybind11::bytearray())
        .def("destroy", &pace::PPComm::Destroy)
        .def("has_nccl_comm", &pace::PPComm::has_nccl_comm)
        .def("is_p2p_peer", &pace::PPComm::is_p2p_peer, pybind11::arg("peer_rank"))
        .def("inter_backend_name", &pace::PPComm::inter_backend_name)
        .def_property_readonly("nvl_local_ranks", &pace::PPComm::nvl_local_ranks)
        .def_property_readonly("p2p_domain_size", &pace::PPComm::p2p_domain_size)
        .def_property_readonly("num_p2p_domains", &pace::PPComm::num_p2p_domains)
        .def_property_readonly("nccl_lsa_team_size", &pace::PPComm::nccl_lsa_team_size)
        .def_property_readonly("num_sms", &pace::PPComm::num_sms)
        .def_property_readonly("kernel_backend_name", &pace::PPComm::kernel_backend_name)
        .def_property_readonly("slot_bytes", &pace::PPComm::slot_bytes)
        .def_property_readonly("ring_size", &pace::PPComm::ring_size)
        .def_property_readonly("inter_ring_size", &pace::PPComm::inter_ring_size)
        .def_property_readonly("intra_buffer_bytes", &pace::PPComm::intra_buffer_bytes)
        .def_property_readonly("inter_buffer_bytes", &pace::PPComm::inter_buffer_bytes)
        .def("send", &pace::PPComm::Send,
             pybind11::arg("tensor"), pybind11::arg("dst"),
             pybind11::arg("stream_ptr") = 0, pybind11::arg("async_op") = false,
             py::call_guard<py::gil_scoped_release>())
        .def("recv", &pace::PPComm::Recv,
             pybind11::arg("tensor"), pybind11::arg("src"),
             pybind11::arg("stream_ptr") = 0, pybind11::arg("async_op") = false,
             py::call_guard<py::gil_scoped_release>())
        .def("batch_isend_irecv", &pace::PPComm::BatchIsendIrecv,
             pybind11::arg("send_tensors"), pybind11::arg("send_dsts"),
             pybind11::arg("recv_tensors"), pybind11::arg("recv_srcs"),
             pybind11::arg("stream_ptr") = 0, pybind11::arg("async_op") = false,
             py::call_guard<py::gil_scoped_release>());

    py::enum_<pace::PaceCapBits>(m, "PaceCapBits", py::arithmetic())
        .value("PACE_CAP_NONE", pace::PACE_CAP_NONE)
        .value("PACE_CAP_AG", pace::PACE_CAP_AG)
        .value("PACE_CAP_RS", pace::PACE_CAP_RS)
        .value("PACE_CAP_SG", pace::PACE_CAP_SG)
        .value("PACE_CAP_PP", pace::PACE_CAP_PP)
        .value("PACE_CAP_ALL", pace::PACE_CAP_ALL);

    m.attr("PACE_CAP_NONE") = static_cast<uint32_t>(pace::PACE_CAP_NONE);
    m.attr("PACE_CAP_AG") = static_cast<uint32_t>(pace::PACE_CAP_AG);
    m.attr("PACE_CAP_RS") = static_cast<uint32_t>(pace::PACE_CAP_RS);
    m.attr("PACE_CAP_SG") = static_cast<uint32_t>(pace::PACE_CAP_SG);
    m.attr("PACE_CAP_PP") = static_cast<uint32_t>(pace::PACE_CAP_PP);
    m.attr("PACE_CAP_ALL") = static_cast<uint32_t>(pace::PACE_CAP_ALL);

    py::class_<pace::PaceAgConfig>(m, "PaceAgConfig")
        .def(py::init<>())
        .def_readwrite("unroll", &pace::PaceAgConfig::unroll)
        .def_readwrite("nvl_ring", &pace::PaceAgConfig::nvl_ring)
        .def_readwrite("rdma_ring", &pace::PaceAgConfig::rdma_ring)
        .def_readwrite("num_sms", &pace::PaceAgConfig::num_sms)
        .def_readwrite("use_ring", &pace::PaceAgConfig::use_ring)
        .def_readwrite("use_graph", &pace::PaceAgConfig::use_graph)
        .def_readwrite("force_graph_capture", &pace::PaceAgConfig::force_graph_capture)
        .def_readwrite("min_graph_nodes", &pace::PaceAgConfig::min_graph_nodes)
        .def_readwrite("d2d_over_p2p", &pace::PaceAgConfig::d2d_over_p2p)
        .def_readwrite("kernel_backend", &pace::PaceAgConfig::kernel_backend)
        .def_readwrite("zero_sm_rdma_backend", &pace::PaceAgConfig::zero_sm_rdma_backend);

    py::class_<pace::PaceRsConfig>(m, "PaceRsConfig")
        .def(py::init<>())
        .def_readwrite("unroll", &pace::PaceRsConfig::unroll)
        .def_readwrite("nvl_ring", &pace::PaceRsConfig::nvl_ring)
        .def_readwrite("rdma_ring", &pace::PaceRsConfig::rdma_ring)
        .def_readwrite("num_sms", &pace::PaceRsConfig::num_sms)
        .def_readwrite("use_wg", &pace::PaceRsConfig::use_wg)
        .def_readwrite("kernel_backend", &pace::PaceRsConfig::kernel_backend);

    py::class_<pace::PaceSgConfig>(m, "PaceSgConfig")
        .def(py::init<>())
        .def_readwrite("unroll", &pace::PaceSgConfig::unroll)
        .def_readwrite("nvl_ring", &pace::PaceSgConfig::nvl_ring)
        .def_readwrite("rdma_ring", &pace::PaceSgConfig::rdma_ring)
        .def_readwrite("num_sms", &pace::PaceSgConfig::num_sms)
        .def_readwrite("use_graph", &pace::PaceSgConfig::use_graph)
        .def_readwrite("force_graph_capture", &pace::PaceSgConfig::force_graph_capture)
        .def_readwrite("min_graph_nodes", &pace::PaceSgConfig::min_graph_nodes)
        .def_readwrite("d2d_over_p2p", &pace::PaceSgConfig::d2d_over_p2p)
        .def_readwrite("kernel_backend", &pace::PaceSgConfig::kernel_backend)
        .def_readwrite("zero_sm_rdma_backend", &pace::PaceSgConfig::zero_sm_rdma_backend);

    py::class_<pace::PacePpConfig>(m, "PacePpConfig")
        .def(py::init<>())
        .def_readwrite("unroll", &pace::PacePpConfig::unroll)
        .def_readwrite("nvl_ring", &pace::PacePpConfig::nvl_ring)
        .def_readwrite("rdma_ring", &pace::PacePpConfig::rdma_ring)
        .def_readwrite("num_sms", &pace::PacePpConfig::num_sms)
        .def_readwrite("kernel_backend", &pace::PacePpConfig::kernel_backend);

    py::class_<pace::PaceComm>(m, "PaceComm")
        .def(py::init<int, int, int, uint32_t, std::vector<int>,
                      pace::PaceAgConfig, pace::PaceRsConfig, pace::PaceSgConfig, pace::PacePpConfig,
                      int, int, size_t>(),
             py::arg("rank"), py::arg("num_ranks"), py::arg("num_local_ranks"),
             py::arg("capabilities"), py::arg("topo_key"),
             py::arg("ag_cfg") = pace::PaceAgConfig{},
             py::arg("rs_cfg") = pace::PaceRsConfig{},
             py::arg("sg_cfg") = pace::PaceSgConfig{},
             py::arg("pp_cfg") = pace::PacePpConfig{},
             py::arg("p2p_domain_size") = 0,
             py::arg("device_id") = -1,
             py::arg("min_buffer_bytes") = 0)
        .def("get_head_info", &pace::PaceComm::GenHeadInfo)
        .def("get_stream", &pace::PaceComm::GetStream)
        .def("get_shared_memory_bytes", &pace::PaceComm::GetSharedMemoryBytes)
        .def("connect", &pace::PaceComm::Connect, py::arg("head_info") = py::bytearray())
        .def("destroy", &pace::PaceComm::Destroy, py::call_guard<py::gil_scoped_release>())
        .def("capabilities", &pace::PaceComm::capabilities)
        .def("has_cap", &pace::PaceComm::has_cap, py::arg("cap_bit"))
        .def("p2p_domain_size", &pace::PaceComm::p2p_domain_size)
        .def("num_p2p_domains", &pace::PaceComm::num_p2p_domains)
        .def("nccl_lsa_team_size", &pace::PaceComm::nccl_lsa_team_size)
        .def("gin_ctx_count", &pace::PaceComm::gin_ctx_count)
        .def("shared_buffer_bytes", &pace::PaceComm::shared_buffer_bytes)
        .def("signal_arena_bytes", &pace::PaceComm::signal_arena_bytes)
        .def("cap_buffer_bytes", &pace::PaceComm::cap_buffer_bytes, py::arg("cap_bit"))
        .def("cap_gin_sig_base", &pace::PaceComm::cap_gin_sig_base, py::arg("cap_bit"))
        .def("total_gin_sigs", &pace::PaceComm::total_gin_sigs)
        .def("barrier_count", &pace::PaceComm::barrier_count)
        .def("active_cap", &pace::PaceComm::active_cap)
        .def("ag_num_sms", &pace::PaceComm::ag_num_sms)
        .def("rs_num_sms", &pace::PaceComm::rs_num_sms)
        .def("sg_num_sms", &pace::PaceComm::sg_num_sms)
        .def("pp_num_sms", &pace::PaceComm::pp_num_sms)
        .def("out_numel_alignment", &pace::PaceComm::out_numel_alignment)
        .def("is_p2p_peer", &pace::PaceComm::is_p2p_peer, py::arg("peer_rank"))
        .def("inter_backend_name", &pace::PaceComm::inter_backend_name)
        .def("pp_slot_bytes", &pace::PaceComm::pp_slot_bytes)
        .def("pp_ring_size", &pace::PaceComm::pp_ring_size)
        .def("pp_inter_ring_size", &pace::PaceComm::pp_inter_ring_size)
        .def("pp_intra_buffer_bytes", &pace::PaceComm::pp_intra_buffer_bytes)
        .def("pp_inter_buffer_bytes", &pace::PaceComm::pp_inter_buffer_bytes)
        .def("barrier", &pace::PaceComm::Barrier,
             py::arg("stream_ptr") = 0, py::arg("async_op") = false,
             py::call_guard<py::gil_scoped_release>())
        .def("all_gather", &pace::PaceComm::AllGather,
             py::call_guard<py::gil_scoped_release>())
        .def("reduce_scatter", &pace::PaceComm::ReduceScatter,
             py::call_guard<py::gil_scoped_release>())
        .def("scatter_gather", &pace::PaceComm::ScatterGather,
             py::call_guard<py::gil_scoped_release>())
        .def("send", &pace::PaceComm::Send,
             py::arg("tensor"), py::arg("dst"),
             py::arg("stream_ptr") = 0, py::arg("async_op") = false,
             py::call_guard<py::gil_scoped_release>())
        .def("recv", &pace::PaceComm::Recv,
             py::arg("tensor"), py::arg("src"),
             py::arg("stream_ptr") = 0, py::arg("async_op") = false,
             py::call_guard<py::gil_scoped_release>())
        .def("batch_isend_irecv", &pace::PaceComm::BatchIsendIrecv,
             py::arg("send_tensors"), py::arg("send_dsts"),
             py::arg("recv_tensors"), py::arg("recv_srcs"),
             py::arg("stream_ptr") = 0, py::arg("async_op") = false,
             py::call_guard<py::gil_scoped_release>());

}
