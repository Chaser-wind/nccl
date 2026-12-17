# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified multi-collective PACE communicator (`PaceComm`) and capability flags (`PaceCap`)."""

from __future__ import annotations

import copy
from enum import IntFlag
import os
import re
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist

import pace_cpp
from .ag.agcomm import AGComm
from .pp.ppcomm import (
    P2POp,
    PPComm,
    TensorCollection,
    _align_up,
    _normalize_tensor_map,
    _packed_wire_bytes,
    _stream_ptr,
)
from .pp.reshard import (
    LoadBalanceMode,
    MeshLike,
    ParamReshardSpec,
    ReshardPlan,
    SliceTransfer,
    plan_reshard as _plan_reshard,
)
from .rs.rscomm import RSComm
from .sg.sgcomm import SGComm
from .utils import (
    BaseComm,
    CommConfig,
    EventOverlap,
    resolve_p2p_domain_size,
)


class PaceCap(IntFlag):
    """Bitmask of collective capabilities enabled on a unified `PaceComm`."""

    NONE = 0
    AG = 1 << 0
    RS = 1 << 1
    SG = 1 << 2
    PP = 1 << 3
    ALL = AG | RS | SG | PP


_CAP_NAME_MAP = {
    "ag": PaceCap.AG,
    "rs": PaceCap.RS,
    "sg": PaceCap.SG,
    "pp": PaceCap.PP,
    "all": PaceCap.ALL,
}

_SINGLE_CAP_BITS = (PaceCap.AG, PaceCap.RS, PaceCap.SG, PaceCap.PP)
_CAP_SPLIT_RE = re.compile(r"[,+|]")

CapabilityLike = Union[PaceCap, int, str, Iterable[Union[PaceCap, int, str]]]


def parse_capabilities(capabilities: CapabilityLike) -> PaceCap:
    """Parse a capability specification into a non-empty `PaceCap` bitmask.

    Accepted inputs:
        - `PaceCap` bitmask (e.g. `PaceCap.ALL`, `PaceCap.AG | PaceCap.RS`)
        - positive `int` bitmask with only valid `PaceCap` bits set
        - string: `"all"`, `"ag"`, `"rs"`, `"sg"`, `"pp"` (case-insensitive),
          or comma/plus/pipe-separated combinations such as `"ag,rs"` or `"ag+pp"`
        - iterable of strings, `PaceCap`, or valid ints (e.g. `("ag", "rs")`,
          `["ag", "rs", "sg", "pp"]`, `{PaceCap.AG, PaceCap.PP}`)

    Raises:
        ValueError: if the specification is empty, contains unknown capability
            names/bits, or has an unsupported type.
    """
    if isinstance(capabilities, bool):
        raise ValueError(f"Invalid capabilities={capabilities!r}; expected PaceCap, int, str, or iterable")

    if isinstance(capabilities, PaceCap):
        raw = int(capabilities)
        if raw == 0 or (raw & ~int(PaceCap.ALL)) != 0:
            raise ValueError(f"Invalid capabilities={capabilities!r}; must be non-empty subset of PaceCap.ALL")
        return PaceCap(raw)

    if isinstance(capabilities, int):
        if capabilities <= 0 or (capabilities & ~int(PaceCap.ALL)) != 0:
            raise ValueError(
                f"Invalid capabilities={capabilities!r}; expected non-empty bitmask within 0x{int(PaceCap.ALL):x}"
            )
        return PaceCap(capabilities)

    if isinstance(capabilities, str):
        text = capabilities.strip()
        if not text:
            raise ValueError("capabilities string must not be empty")
        result = PaceCap.NONE
        for tok in _CAP_SPLIT_RE.split(text):
            name = tok.strip().lower()
            if not name:
                raise ValueError(f"Malformed capabilities string {capabilities!r}")
            if name not in _CAP_NAME_MAP:
                raise ValueError(
                    f"Unknown capability {name!r} in {capabilities!r}; "
                    f"expected one of {tuple(_CAP_NAME_MAP)}"
                )
            result |= _CAP_NAME_MAP[name]
        if result == PaceCap.NONE:
            raise ValueError("capabilities must not be empty")
        return result

    if isinstance(capabilities, (bytes, bytearray)):
        raise ValueError(f"Invalid capabilities={capabilities!r}; expected PaceCap, int, str, or iterable")

    if isinstance(capabilities, Iterable):
        result = PaceCap.NONE
        count = 0
        for item in capabilities:
            count += 1
            result |= parse_capabilities(item)
        if count == 0 or result == PaceCap.NONE:
            raise ValueError("capabilities iterable must not be empty")
        return result

    raise ValueError(f"Invalid capabilities={capabilities!r}; expected PaceCap, int, str, or iterable")


def _parse_single_cap(cap: Union[PaceCap, int, str]) -> PaceCap:
    parsed = parse_capabilities(cap)
    if parsed not in _SINGLE_CAP_BITS:
        raise ValueError(
            f"Expected a single capability (AG, RS, SG, or PP), got {cap!r} -> {parsed!r}"
        )
    return parsed


def _is_single_domain_or_mnnvl(eff_local: int, num_ranks: int, eff_p2p: int) -> bool:
    if eff_local == num_ranks:
        return True
    if eff_p2p > 0:
        return eff_p2p == num_ranks
    if eff_local <= 1:
        return False
    mnnvl_env = os.environ.get("NCCL_MNNVL_ENABLE", "").strip()
    if mnnvl_env == "1":
        return True
    if mnnvl_env == "0":
        return False
    try:
        props = torch.cuda.get_device_properties(0)
        return props.major >= 10
    except Exception:
        return False


class PaceComm(BaseComm):
    """Unified PACE communicator sharing one symmetric memory arena, NCCL/GIN
    transport, and stream/barrier domain across enabled AG / RS / SG / PP
    collectives.

    When `ag_config` is omitted and `num_sms` is None, AG defaults to SM-resident
    execution (`num_sms=32` on single-node/MNNVL domains, `16` on multi-node IB/RDMA)
    for peak Blackwell/Hopper performance out of the box. Pass `num_sms=0` or an
    explicit `ag_config=AGComm.get_recommended_config(..., num_sms=0)` to select
    the 0-SM cord path.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_local_ranks: int,
        capabilities: CapabilityLike = PaceCap.ALL,
        *,
        ag_config: Optional[CommConfig] = None,
        rs_config: Optional[CommConfig] = None,
        sg_config: Optional[CommConfig] = None,
        pp_config: Optional[CommConfig] = None,
        num_sms: Optional[int] = None,
        p2p_domain_size: int = 0,
        kernel_backend: str = "auto",
        min_buffer_bytes: int = 0,
    ) -> None:
        self._capabilities = parse_capabilities(capabilities)
        if num_sms is not None and (isinstance(num_sms, bool) or not isinstance(num_sms, int) or num_sms < 0):
            raise ValueError(f"Invalid num_sms={num_sms!r}; expected None or integer >= 0")
        if isinstance(min_buffer_bytes, bool) or not isinstance(min_buffer_bytes, int) or min_buffer_bytes < 0:
            raise ValueError(f"Invalid min_buffer_bytes={min_buffer_bytes!r}; expected integer >= 0")
        # Validate kernel_backend eagerly.
        CommConfig(kernel_backend=kernel_backend)

        eff_p2p = resolve_p2p_domain_size(p2p_domain_size)
        num_ranks = group.size()
        eff_local = eff_p2p if (0 < eff_p2p <= num_local_ranks and num_ranks % eff_p2p == 0) else num_local_ranks
        is_single_domain = _is_single_domain_or_mnnvl(eff_local, num_ranks, eff_p2p)

        self._p2p_domain_size_req = eff_p2p
        self._min_buffer_bytes = min_buffer_bytes
        self._sg_config_auto = sg_config is None

        if PaceCap.AG in self._capabilities:
            if ag_config is not None:
                self.ag_config: Optional[CommConfig] = copy.deepcopy(ag_config)
            else:
                ag_sms = (32 if is_single_domain else 16) if num_sms is None else num_sms
                self.ag_config = AGComm.get_recommended_config(eff_local, num_ranks, num_sms=ag_sms)
                self.ag_config.p2p_domain_size = eff_p2p
                self.ag_config.kernel_backend = kernel_backend
        else:
            self.ag_config = None

        if PaceCap.RS in self._capabilities:
            if rs_config is not None:
                self.rs_config: Optional[CommConfig] = copy.deepcopy(rs_config)
            else:
                self.rs_config = RSComm.get_recommended_config(eff_local, num_ranks, num_sms=num_sms)
                self.rs_config.p2p_domain_size = eff_p2p
                self.rs_config.kernel_backend = kernel_backend
        else:
            self.rs_config = None

        if PaceCap.SG in self._capabilities:
            if sg_config is not None:
                self.sg_config: Optional[CommConfig] = copy.deepcopy(sg_config)
            else:
                self.sg_config = SGComm.get_recommended_config(eff_local, num_ranks, num_sms=num_sms)
                self.sg_config.p2p_domain_size = eff_p2p
                self.sg_config.kernel_backend = kernel_backend
        else:
            self.sg_config = None

        if PaceCap.PP in self._capabilities:
            if pp_config is not None:
                self.pp_config: Optional[CommConfig] = copy.deepcopy(pp_config)
            else:
                if num_sms is None:
                    self.pp_config = PPComm.get_recommended_config(
                        eff_local,
                        num_ranks,
                        min_buffer_bytes=min_buffer_bytes,
                        kernel_backend=kernel_backend,
                    )
                else:
                    self.pp_config = PPComm.get_recommended_config(
                        eff_local,
                        num_ranks,
                        min_buffer_bytes=min_buffer_bytes,
                        num_sms=num_sms,
                        kernel_backend=kernel_backend,
                    )
                self.pp_config.p2p_domain_size = eff_p2p
        else:
            self.pp_config = None

        # Primary summary config for callers inspecting `comm.config`.
        self.config: Optional[CommConfig] = next(
            (c for c in (self.ag_config, self.rs_config, self.sg_config, self.pp_config) if c is not None),
            None,
        )

        super().__init__(group, num_local_ranks)

        if self.sg_config is not None and self._sg_config_auto:
            self.sg_config.num_sms = int(self.runtime.sg_num_sms())

    def _build_runtime(self, topo_key):
        ag_cfg = pace_cpp.PaceAgConfig()
        if self.ag_config is not None:
            c = self.ag_config
            ring = max(c.nvl_ring_size, c.rdma_ring_size)
            z = c.ag_zero_sm
            ag_cfg.unroll = c.slot_unroll
            ag_cfg.nvl_ring = ring
            ag_cfg.rdma_ring = ring
            ag_cfg.num_sms = c.num_sms
            ag_cfg.use_ring = z.use_ring
            ag_cfg.use_graph = z.use_graph
            ag_cfg.force_graph_capture = z.force_graph_capture
            ag_cfg.min_graph_nodes = z.min_graph_nodes
            ag_cfg.d2d_over_p2p = z.d2d_over_p2p
            ag_cfg.kernel_backend = c.kernel_backend_code()
            ag_cfg.zero_sm_rdma_backend = z.rdma_backend_code()

        rs_cfg = pace_cpp.PaceRsConfig()
        if self.rs_config is not None:
            c = self.rs_config
            rs_cfg.unroll = c.slot_unroll
            rs_cfg.nvl_ring = c.nvl_ring_size
            rs_cfg.rdma_ring = c.rdma_ring_size
            rs_cfg.num_sms = c.num_sms
            rs_cfg.use_wg = c.use_wg
            rs_cfg.kernel_backend = c.kernel_backend_code()

        sg_cfg = pace_cpp.PaceSgConfig()
        if self.sg_config is not None:
            c = self.sg_config
            z = c.sg_zero_sm
            sg_cfg.unroll = c.slot_unroll
            sg_cfg.nvl_ring = c.nvl_ring_size
            sg_cfg.rdma_ring = c.rdma_ring_size
            sg_cfg.num_sms = c.num_sms
            sg_cfg.use_graph = z.use_graph
            sg_cfg.force_graph_capture = z.force_graph_capture
            sg_cfg.min_graph_nodes = z.min_graph_nodes
            sg_cfg.d2d_over_p2p = z.d2d_over_p2p
            sg_cfg.kernel_backend = c.kernel_backend_code()
            sg_cfg.zero_sm_rdma_backend = z.rdma_backend_code()

        pp_cfg = pace_cpp.PacePpConfig()
        if self.pp_config is not None:
            c = self.pp_config
            pp_cfg.unroll = c.slot_unroll
            pp_cfg.nvl_ring = c.nvl_ring_size
            pp_cfg.rdma_ring = c.rdma_ring_size
            pp_cfg.num_sms = c.num_sms
            pp_cfg.kernel_backend = c.kernel_backend_code()

        resolved_p2p = self._p2p_domain_size_req
        if resolved_p2p == 0:
            for cfg in (self.ag_config, self.rs_config, self.sg_config, self.pp_config):
                if cfg is not None and cfg.p2p_domain_size > 0:
                    resolved_p2p = cfg.resolved_p2p_domain_size()
                    break

        device_id = torch.cuda.current_device()
        return pace_cpp.PaceComm(
            self.rank,
            self.num_ranks,
            self.num_local_ranks,
            int(self._capabilities),
            topo_key,
            ag_cfg,
            rs_cfg,
            sg_cfg,
            pp_cfg,
            resolved_p2p,
            device_id,
            self._min_buffer_bytes,
        )

    def _require_cap(self, cap: PaceCap, op_name: str) -> None:
        if self.runtime is None:
            raise RuntimeError(f"PaceComm.{op_name}() called after destroy()")
        if cap not in self._capabilities:
            raise RuntimeError(
                f"PaceComm.{op_name}() requires capability {cap.name!r}, "
                f"but this PaceComm was initialized with capabilities={self._capabilities!r}"
            )

    # ------------------------------------------------------------------
    # Inspection properties and methods
    # ------------------------------------------------------------------

    @property
    def capabilities(self) -> PaceCap:
        if self.runtime is None:
            return self._capabilities
        return PaceCap(int(self.runtime.capabilities()))

    def has_capability(self, cap: CapabilityLike) -> bool:
        if cap is PaceCap.NONE or (isinstance(cap, int) and not isinstance(cap, bool) and cap == 0):
            return False
        parsed = parse_capabilities(cap)
        if self.runtime is None:
            return (self._capabilities & parsed) == parsed
        return all(bool(self.runtime.has_cap(int(bit))) for bit in _SINGLE_CAP_BITS if bit in parsed)

    @property
    def shared_buffer_bytes(self) -> int:
        return int(self.runtime.shared_buffer_bytes())

    @property
    def signal_arena_bytes(self) -> int:
        return int(self.runtime.signal_arena_bytes())

    @property
    def total_shared_memory_bytes(self) -> int:
        return int(self.runtime.get_shared_memory_bytes())

    def cap_buffer_bytes(self, cap: Union[PaceCap, int, str]) -> int:
        bit = _parse_single_cap(cap)
        return int(self.runtime.cap_buffer_bytes(int(bit)))

    def cap_gin_sig_base(self, cap: Union[PaceCap, int, str]) -> int:
        bit = _parse_single_cap(cap)
        return int(self.runtime.cap_gin_sig_base(int(bit)))

    @property
    def total_gin_sigs(self) -> int:
        return int(self.runtime.total_gin_sigs())

    @property
    def barrier_count(self) -> int:
        return int(self.runtime.barrier_count())

    @property
    def active_capability(self) -> PaceCap:
        return PaceCap(int(self.runtime.active_cap()))

    @property
    def p2p_domain_size(self) -> int:
        return int(self.runtime.p2p_domain_size())

    @property
    def num_p2p_domains(self) -> int:
        return int(self.runtime.num_p2p_domains())

    @property
    def nccl_lsa_team_size(self) -> int:
        return int(self.runtime.nccl_lsa_team_size())

    @property
    def gin_ctx_count(self) -> int:
        return int(self.runtime.gin_ctx_count())

    def is_p2p_peer(self, peer_rank: int) -> bool:
        return bool(self.runtime.is_p2p_peer(int(peer_rank)))

    def inter_backend_name(self) -> str:
        return str(self.runtime.inter_backend_name())

    @property
    def slot_bytes(self) -> int:
        return int(self.runtime.pp_slot_bytes())

    @property
    def ring_size(self) -> int:
        return int(self.runtime.pp_ring_size())

    @property
    def inter_ring_size(self) -> int:
        return int(self.runtime.pp_inter_ring_size())

    @property
    def intra_buffer_bytes(self) -> int:
        return int(self.runtime.pp_intra_buffer_bytes())

    @property
    def inter_buffer_bytes(self) -> int:
        return int(self.runtime.pp_inter_buffer_bytes())

    @property
    def ag_num_sms(self) -> int:
        return int(self.runtime.ag_num_sms())

    @property
    def rs_num_sms(self) -> int:
        return int(self.runtime.rs_num_sms())

    @property
    def sg_num_sms(self) -> int:
        return int(self.runtime.sg_num_sms())

    @property
    def pp_num_sms(self) -> int:
        return int(self.runtime.pp_num_sms())

    # ------------------------------------------------------------------
    # Barrier
    # ------------------------------------------------------------------

    def barrier(
        self,
        stream: Optional[torch.cuda.Stream] = None,
        async_finish: bool = False,
    ) -> Optional[EventOverlap]:
        """Cross-rank / cross-collective GPU-stream-resident barrier."""
        if self.runtime is None:
            raise RuntimeError("PaceComm.barrier() called after destroy()")
        event = self.runtime.barrier(_stream_ptr(stream), bool(async_finish))
        return EventOverlap(event) if event is not None else None

    # ------------------------------------------------------------------
    # All-Gather (AG)
    # ------------------------------------------------------------------

    def all_gather(
        self,
        tensor: Union[torch.Tensor, List[torch.Tensor]],
        out: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        input_dtype_mapping: Optional[Tuple[torch.dtype, torch.dtype]] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
    ):
        self._require_cap(PaceCap.AG, "all_gather")

        storage_type, comm_type = None, None
        if input_dtype_mapping is not None:
            storage_type, comm_type = input_dtype_mapping

        assert (storage_type is None) == (comm_type is None)
        if storage_type == comm_type:
            storage_type = None
            comm_type = None

        if storage_type is not None:
            assert self.ag_num_sms > 0, "Mapping can only be used with num_sms > 0"
            assert storage_type in [torch.float32], f"storage_type ({storage_type}) must be in [torch.float32]"
            assert comm_type in [torch.float32, torch.bfloat16], (
                f"comm_type ({comm_type}) must be in [torch.float32, torch.bfloat16]"
            )

        assert isinstance(tensor, list) or isinstance(tensor, torch.Tensor)
        list_input = isinstance(tensor, list)
        if list_input:
            for t in tensor:
                assert isinstance(t, torch.Tensor)
        if not list_input:
            tensor = [tensor]
        for t in tensor:
            assert t.is_contiguous(), "PaceComm.all_gather requires contiguous input tensors"

        if storage_type is not None:
            for t in tensor:
                assert t.dtype == storage_type, (
                    f"tensor dtype ({t.dtype}) must match mapping requested dtype ({storage_type})"
                )

        output_list = None
        if out is not None:
            if isinstance(out, torch.Tensor):
                assert not list_input, "out must be a list when input is a list of tensors"
                output_list = [out]
            else:
                assert isinstance(out, list), "out must be a Tensor or a list of tensors"
                output_list = out

            assert len(output_list) == len(tensor), (
                f"output list length ({len(output_list)}) must match input tensor count ({len(tensor)})"
            )
            for i, (inp, o) in enumerate(zip(tensor, output_list)):
                expected_numel = inp.numel() * self.num_ranks
                assert o.numel() == expected_numel, (
                    f"output[{i}] has {o.numel()} elements, expected {expected_numel}"
                )
                if comm_type is not None:
                    assert o.dtype == comm_type, (
                        f"output[{i}] dtype ({o.dtype}) must match mapping requested dtype ({comm_type})"
                    )
                else:
                    assert o.dtype == inp.dtype, (
                        f"output[{i}] dtype ({o.dtype}) must match input dtype ({inp.dtype})"
                    )

        imapping_int = 0
        if storage_type == torch.float32 and comm_type == torch.bfloat16:
            imapping_int = 1

        result, event = self.runtime.all_gather(
            tensor,
            output_list,
            getattr(previous_event, "event", None),
            async_finish,
            imapping_int,
        )
        evt = EventOverlap(event) if event is not None else None
        return (out if out is not None else result), evt

    def get_ag_split_tensors(
        self,
        tensors: Union[torch.Tensor, List[torch.Tensor]],
        output: torch.Tensor,
    ):
        if isinstance(tensors, torch.Tensor):
            tensors = [tensors]
        tensor_numels = [t.numel() for t in tensors]
        tensor_offsets = [0]
        offset = 0
        for numel in tensor_numels:
            offset += numel * self.num_ranks
            tensor_offsets.append(offset)
        return [
            [
                output[
                    tensor_offsets[i] + j * tensor_numels[i] : tensor_offsets[i] + (j + 1) * tensor_numels[i]
                ]
                for j in range(self.num_ranks)
            ]
            for i in range(len(tensors))
        ]

    def get_ag_gathered_tensors(
        self,
        tensors: Union[torch.Tensor, List[torch.Tensor]],
        output: torch.Tensor,
    ):
        if isinstance(tensors, torch.Tensor):
            tensors = [tensors]
        tensor_numels = [t.numel() for t in tensors]
        tensor_offsets = [0]
        offset = 0
        for numel in tensor_numels:
            offset += numel * self.num_ranks
            tensor_offsets.append(offset)
        return [output[tensor_offsets[i] : tensor_offsets[i + 1]] for i in range(len(tensors))]

    # ------------------------------------------------------------------
    # Reduce-Scatter (RS)
    # ------------------------------------------------------------------

    def out_numel_alignment(self) -> int:
        return int(self.runtime.out_numel_alignment())

    def reduce_scatter(
        self,
        tensor: Union[torch.Tensor, List[torch.Tensor]],
        red_op: Union[dist.ReduceOp.RedOpType, dist.ReduceOp] = dist.ReduceOp.SUM,
        extra_mul: float = 1.0,
        extra_post_mul: float = 1.0,
        out_dtype: Optional[torch.dtype] = None,
        out: Optional[torch.Tensor] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
    ):
        self._require_cap(PaceCap.RS, "reduce_scatter")

        if isinstance(tensor, torch.Tensor):
            tensor = [tensor]
        elif isinstance(tensor, list):
            assert len(tensor) > 0
            for t in tensor:
                assert isinstance(t, torch.Tensor)
        else:
            raise Exception("input ilegal, must be torch.Tensor or List [torch.Tensor]")
        for t in tensor:
            assert t.is_contiguous(), "PaceComm.reduce_scatter requires contiguous input tensors"

        red_op_type = red_op if isinstance(red_op, dist.ReduceOp.RedOpType) else red_op.op
        assert red_op_type in [dist.ReduceOp.SUM, dist.ReduceOp.AVG, dist.ReduceOp.PREMUL_SUM], (
            f"PaceComm.reduce_scatter supports sum, avg, and premul_sum, but got {red_op}"
        )
        red_op_premul = 1.0
        if red_op_type == dist.ReduceOp.PREMUL_SUM:
            _, pf = red_op.__getstate__()
            red_op_premul = float(pf)
        extra_mul *= red_op_premul
        red_int = 1 if red_op_type in [dist.ReduceOp.SUM, dist.ReduceOp.PREMUL_SUM] else 2
        assert out_dtype in (None, torch.float32, torch.bfloat16), (
            f"PaceComm.reduce_scatter out_dtype must be None, torch.float32, or torch.bfloat16, but got {out_dtype}"
        )
        out_type_int = 1 if out_dtype == torch.bfloat16 else 0

        result, event = self.runtime.reduce_scatter(
            tensor,
            red_int,
            extra_mul,
            extra_post_mul,
            out_type_int,
            out,
            getattr(previous_event, "event", None),
            async_finish,
        )
        evt = EventOverlap(event, extra_tensors=(list(tensor), result)) if event is not None else None
        return result, evt

    def get_rs_call_times(self, tensors: Union[torch.Tensor, List[torch.Tensor]]) -> Tuple[bool, bool]:
        if isinstance(tensors, torch.Tensor):
            tensors = [tensors]
        aligned_idx, nonaligned_idx = [], []
        for i, t in enumerate(tensors):
            chunk_el = t.numel() // t.size(0)
            ptr_align = 16 if t.dtype == torch.float32 else 8
            if (t.data_ptr() % ptr_align == 0) and (chunk_el % 4 == 0):
                aligned_idx.append(i)
            else:
                nonaligned_idx.append(i)
        return len(aligned_idx) > 0, len(nonaligned_idx) > 0

    def get_rs_split_tensors(
        self,
        tensors: Union[torch.Tensor, List[torch.Tensor]],
        output: torch.Tensor,
        tight: bool = False,
    ):
        if isinstance(tensors, torch.Tensor):
            tensors = [tensors]
        alignment = self.out_numel_alignment()
        aligned_idx, nonaligned_idx = [], []
        for i, t in enumerate(tensors):
            chunk_el = t.numel() // t.size(0)
            ptr_align = 16 if t.dtype == torch.float32 else 8
            if (t.data_ptr() % ptr_align == 0) and (chunk_el % 4 == 0):
                aligned_idx.append(i)
            else:
                nonaligned_idx.append(i)
        outs = [None] * len(tensors)
        cnt = 0
        for idx in aligned_idx + nonaligned_idx:
            t = tensors[idx]
            dim0_chunks = (t.size(0) + self.num_ranks - 1) // self.num_ranks
            numel = dim0_chunks * (t.numel() // t.size(0))
            outs[idx] = output[cnt : cnt + numel]
            if not tight:
                cnt += (numel + alignment - 1) // alignment * alignment
            else:
                cnt += numel
        return outs

    # ------------------------------------------------------------------
    # Scatter-Gather (SG)
    # ------------------------------------------------------------------

    _STRIDE_ALIGN = getattr(SGComm, "_STRIDE_ALIGN", 16)

    def _validate_sg_input(self, t: torch.Tensor, idx: int) -> None:
        if t.is_contiguous():
            return
        if t.dim() != 3:
            raise ValueError(
                f"[PaceComm.SG] input {idx}: expected a 3-D (S, H, D) tensor, got dim={t.dim()}"
            )
        S, H, D = t.size(0), t.size(1), t.size(2)
        esize = t.element_size()
        st = t.stride()
        reasons = []
        if st[2] != 1:
            reasons.append(f"stride(2)=={st[2]} (must be 1)")
        if (D * esize) % self._STRIDE_ALIGN != 0:
            reasons.append(f"size(2)*element_size={D * esize} (must be %{self._STRIDE_ALIGN} == 0)")
        if st[1] < 0 or (H > 1 and st[1] <= 0):
            reasons.append(f"stride(1)=={st[1]} (must be >= 0, and > 0 when size(1)={H} > 1)")
        if (st[1] * esize) % self._STRIDE_ALIGN != 0:
            reasons.append(f"stride(1)*element_size={st[1] * esize} (must be %{self._STRIDE_ALIGN} == 0)")
        if st[0] < 0 or (S > 1 and st[0] <= 0):
            reasons.append(f"stride(0)=={st[0]} (must be >= 0, and > 0 when size(0)={S} > 1)")
        if (st[0] * esize) % self._STRIDE_ALIGN != 0:
            reasons.append(f"stride(0)*element_size={st[0] * esize} (must be %{self._STRIDE_ALIGN} == 0)")
        if (t.data_ptr() % self._STRIDE_ALIGN) != 0:
            reasons.append(f"data_ptr()={t.data_ptr()} (must be %{self._STRIDE_ALIGN} == 0)")
        if self.sg_num_sms == 0:
            if st[1] != D:
                reasons.append(
                    f"0-SM SG requires stride(1)==size(2)={D}, got stride(1)=={st[1]} (no silent contiguous fallback)"
                )
            if st[0] < H * D:
                reasons.append(
                    f"0-SM SG requires stride(0)>=size(1)*size(2)={H * D}, got stride(0)=={st[0]} (no silent contiguous fallback)"
                )
        if reasons:
            raise ValueError(
                f"[PaceComm.SG] input {idx}: non-contiguous tensor does not satisfy the 3-D strided "
                f"contract: " + "; ".join(reasons)
            )

    def scatter_gather(
        self,
        tensor: Union[torch.Tensor, List[torch.Tensor]],
        scatter_dim: int = 0,
        gather_dim: int = 1,
        out: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
    ):
        self._require_cap(PaceCap.SG, "scatter_gather")

        assert (scatter_dim, gather_dim) in [(1, 0), (0, 1)], (
            "Only support scatter_dim=1 and gather_dim=0 or scatter_dim=0 and gather_dim=1."
        )
        list_trans = False
        if isinstance(tensor, torch.Tensor):
            tensor = [tensor]
            list_trans = True
        else:
            for t in tensor:
                assert isinstance(t, torch.Tensor)
        for i, t in enumerate(tensor):
            self._validate_sg_input(t, i)

        out_list = None
        if out is not None:
            out_list = [out] if isinstance(out, torch.Tensor) else list(out)
            assert len(out_list) == len(tensor), "out must provide one tensor per input tensor"

        result, event = self.runtime.scatter_gather(
            tensor,
            scatter_dim,
            gather_dim,
            getattr(previous_event, "event", None),
            async_finish,
            out_list,
        )
        evt = EventOverlap(event) if event is not None else None
        result = result[0] if list_trans else result
        return result, evt

    # ------------------------------------------------------------------
    # Point-to-Point & Weight Resharding (PP)
    # ------------------------------------------------------------------

    def send(
        self,
        tensor: torch.Tensor,
        dst: int,
        stream: Optional[torch.cuda.Stream] = None,
        async_op: bool = False,
    ) -> Optional[EventOverlap]:
        self._require_cap(PaceCap.PP, "send")
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        evt = self.runtime.send(tensor, int(dst), _stream_ptr(stream), bool(async_op))
        return EventOverlap(evt, extra_tensors=tensor) if async_op else None

    def recv(
        self,
        tensor: torch.Tensor,
        src: int,
        stream: Optional[torch.cuda.Stream] = None,
        async_op: bool = False,
    ) -> Optional[EventOverlap]:
        self._require_cap(PaceCap.PP, "recv")
        assert tensor.is_contiguous(), "PaceComm.recv requires a contiguous CUDA tensor"
        evt = self.runtime.recv(tensor, int(src), _stream_ptr(stream), bool(async_op))
        return EventOverlap(evt, extra_tensors=tensor) if async_op else None

    def isend(
        self,
        tensor: torch.Tensor,
        dst: int,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> EventOverlap:
        evt = self.send(tensor, dst, stream=stream, async_op=True)
        assert evt is not None
        return evt

    def irecv(
        self,
        tensor: torch.Tensor,
        src: int,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> EventOverlap:
        evt = self.recv(tensor, src, stream=stream, async_op=True)
        assert evt is not None
        return evt

    def send_recv(
        self,
        send_tensor: torch.Tensor,
        dst: int,
        recv_tensor: torch.Tensor,
        src: int,
        stream: Optional[torch.cuda.Stream] = None,
        async_op: bool = False,
    ) -> Optional[EventOverlap]:
        return self.batch_isend_irecv(
            [P2POp("send", send_tensor, dst), P2POp("recv", recv_tensor, src)],
            stream=stream,
            async_op=async_op,
        )

    def batch_isend_irecv(
        self,
        ops: Sequence[P2POp],
        stream: Optional[torch.cuda.Stream] = None,
        async_op: bool = False,
    ) -> Optional[EventOverlap]:
        self._require_cap(PaceCap.PP, "batch_isend_irecv")

        send_tensors: List[torch.Tensor] = []
        send_dsts: List[int] = []
        recv_tensors: List[torch.Tensor] = []
        recv_srcs: List[int] = []

        for item in ops:
            if not isinstance(item, P2POp):
                raise TypeError(f"Expected P2POp, got {type(item).__name__}")
            if item.op == "send":
                t = item.tensor if item.tensor.is_contiguous() else item.tensor.contiguous()
                send_tensors.append(t)
                send_dsts.append(int(item.peer))
            else:
                assert item.tensor.is_contiguous(), (
                    "PaceComm.batch_isend_irecv requires contiguous recv tensors"
                )
                recv_tensors.append(item.tensor)
                recv_srcs.append(int(item.peer))

        evt = self.runtime.batch_isend_irecv(
            send_tensors,
            send_dsts,
            recv_tensors,
            recv_srcs,
            _stream_ptr(stream),
            bool(async_op),
        )
        if async_op:
            keep = tuple(send_tensors + recv_tensors)
            return EventOverlap(evt, extra_tensors=keep)
        return None

    def plan_reshard(
        self,
        specs: Union[ParamReshardSpec, Sequence[ParamReshardSpec]],
        src_strategy: MeshLike,
        dst_strategy: MeshLike,
        *,
        load_balance: Union[str, LoadBalanceMode] = LoadBalanceMode.NODE_AWARE,
    ) -> ReshardPlan:
        self._require_cap(PaceCap.PP, "plan_reshard")
        return _plan_reshard(
            self.rank,
            specs,
            src_strategy,
            dst_strategy,
            p2p_domain_size=self.p2p_domain_size,
            load_balance=load_balance,
        )

    compile_reshard = plan_reshard

    def reshard(
        self,
        plan: ReshardPlan,
        src_tensors: TensorCollection = None,
        dst_tensors: TensorCollection = None,
        stream: Optional[torch.cuda.Stream] = None,
        async_op: bool = False,
        *,
        send_tensors: TensorCollection = None,
        recv_tensors: TensorCollection = None,
    ) -> Optional[EventOverlap]:
        self._require_cap(PaceCap.PP, "reshard")
        if src_tensors is not None and send_tensors is not None:
            raise ValueError("Specify either src_tensors or send_tensors, not both")
        if dst_tensors is not None and recv_tensors is not None:
            raise ValueError("Specify either dst_tensors or recv_tensors, not both")
        eff_src = src_tensors if src_tensors is not None else send_tensors
        eff_dst = dst_tensors if dst_tensors is not None else recv_tensors

        if plan.my_rank != self.rank:
            raise ValueError(
                f"ReshardPlan was compiled for rank {plan.my_rank}, but this PaceComm is rank {self.rank}"
            )

        src_map = _normalize_tensor_map(eff_src, plan.specs, plan.expected_src_shapes, "send")
        dst_map = _normalize_tensor_map(eff_dst, plan.specs, plan.expected_dst_shapes, "recv")

        exec_stream = stream if stream is not None else torch.cuda.current_stream()
        device = torch.device("cuda", torch.cuda.current_device())
        keep_alive: List[torch.Tensor] = []

        src_ptrs = {t.data_ptr() for t in src_map.values()}
        dst_ptrs = {t.data_ptr() for t in dst_map.values()}

        def _pack_peer_sends(
            peer_map: Mapping[int, Tuple[SliceTransfer, ...]],
            tensor_source: Mapping[str, torch.Tensor],
            alias_ptrs: set,
        ) -> Tuple[List[torch.Tensor], List[int]]:
            bufs: List[torch.Tensor] = []
            peers: List[int] = []
            for peer, transfers in peer_map.items():
                total_bytes = _packed_wire_bytes(transfers)
                if total_bytes == 0:
                    continue
                if len(transfers) == 1 and transfers[0].is_src_contiguous:
                    tr = transfers[0]
                    src_t = tensor_source[tr.param_name]
                    if src_t.data_ptr() not in alias_ptrs:
                        sl = src_t[tr.src_slices]
                        if sl.is_contiguous():
                            buf = sl.reshape(-1).view(torch.uint8)
                            bufs.append(buf)
                            peers.append(peer)
                            keep_alive.append(buf)
                            continue
                packed = torch.empty(total_bytes, dtype=torch.uint8, device=device)
                offset = 0
                multi = len(transfers) > 1
                for tr in transfers:
                    chunk = (
                        tensor_source[tr.param_name][tr.src_slices]
                        .contiguous()
                        .reshape(-1)
                        .view(torch.uint8)
                    )
                    packed[offset : offset + tr.nbytes].copy_(chunk)
                    offset += _align_up(tr.nbytes) if multi else tr.nbytes
                bufs.append(packed)
                peers.append(peer)
                keep_alive.append(packed)
            return bufs, peers

        def _prepare_peer_recvs(
            peer_map: Mapping[int, Tuple[SliceTransfer, ...]],
            tensor_target: Mapping[str, torch.Tensor],
            alias_ptrs: set,
        ) -> Tuple[List[torch.Tensor], List[int], List[Tuple[torch.Tensor, Tuple[SliceTransfer, ...]]]]:
            bufs: List[torch.Tensor] = []
            peers: List[int] = []
            unpack_list: List[Tuple[torch.Tensor, Tuple[SliceTransfer, ...]]] = []
            for peer, transfers in peer_map.items():
                total_bytes = _packed_wire_bytes(transfers)
                if total_bytes == 0:
                    continue
                if len(transfers) == 1 and transfers[0].is_dst_contiguous:
                    tr = transfers[0]
                    dst_t = tensor_target[tr.param_name]
                    if dst_t.data_ptr() not in alias_ptrs:
                        sl = dst_t[tr.dst_slices]
                        if sl.is_contiguous():
                            buf = sl.reshape(-1).view(torch.uint8)
                            bufs.append(buf)
                            peers.append(peer)
                            keep_alive.append(buf)
                            continue
                packed = torch.empty(total_bytes, dtype=torch.uint8, device=device)
                bufs.append(packed)
                peers.append(peer)
                unpack_list.append((packed, transfers))
                keep_alive.append(packed)
            return bufs, peers, unpack_list

        def _unpack_recvs(
            unpack_list: List[Tuple[torch.Tensor, Tuple[SliceTransfer, ...]]],
            tensor_target: Mapping[str, torch.Tensor],
        ) -> None:
            for packed, transfers in unpack_list:
                offset = 0
                multi = len(transfers) > 1
                for tr in transfers:
                    dst_t = tensor_target[tr.param_name]
                    view = packed[offset : offset + tr.nbytes].view(dst_t.dtype).reshape(tr.shape)
                    dst_t[tr.dst_slices].copy_(view)
                    offset += _align_up(tr.nbytes) if multi else tr.nbytes

        has_stage2 = bool(plan.stage2_fanout_sends or plan.stage2_fanout_recvs)

        with torch.cuda.stream(exec_stream):
            s1_send_bufs, s1_send_peers = _pack_peer_sends(plan.stage1_sends, src_map, dst_ptrs)
            s1_recv_bufs, s1_recv_peers, s1_unpack = _prepare_peer_recvs(
                plan.stage1_recvs, dst_map, src_ptrs
            )

            can_tail_async_s1 = (
                async_op and not s1_unpack and not plan.self_copies and not has_stage2
            )
            tail_evt = None
            if s1_send_bufs or s1_recv_bufs:
                evt = self.runtime.batch_isend_irecv(
                    s1_send_bufs,
                    s1_send_peers,
                    s1_recv_bufs,
                    s1_recv_peers,
                    _stream_ptr(exec_stream),
                    bool(can_tail_async_s1),
                )
                if can_tail_async_s1:
                    tail_evt = evt

            for tr in plan.self_copies:
                src_t = src_map[tr.param_name]
                dst_t = dst_map[tr.param_name]
                if src_t.data_ptr() == dst_t.data_ptr() and tr.src_slices == tr.dst_slices:
                    continue
                src_slice = src_t[tr.src_slices]
                if src_t.data_ptr() == dst_t.data_ptr():
                    src_slice = src_slice.clone()
                dst_t[tr.dst_slices].copy_(src_slice)

            if s1_unpack:
                _unpack_recvs(s1_unpack, dst_map)

            if has_stage2:
                s2_send_bufs, s2_send_peers = _pack_peer_sends(
                    plan.stage2_fanout_sends, dst_map, set()
                )
                s2_recv_bufs, s2_recv_peers, s2_unpack = _prepare_peer_recvs(
                    plan.stage2_fanout_recvs, dst_map, set()
                )
                can_tail_async_s2 = async_op and not s2_unpack
                if s2_send_bufs or s2_recv_bufs:
                    evt = self.runtime.batch_isend_irecv(
                        s2_send_bufs,
                        s2_send_peers,
                        s2_recv_bufs,
                        s2_recv_peers,
                        _stream_ptr(exec_stream),
                        bool(can_tail_async_s2),
                    )
                    if can_tail_async_s2:
                        tail_evt = evt
                if s2_unpack:
                    _unpack_recvs(s2_unpack, dst_map)

            if async_op:
                keep_alive.extend(src_map.values())
                keep_alive.extend(dst_map.values())
                if tail_evt is not None:
                    return EventOverlap(tail_evt, extra_tensors=tuple(keep_alive))
                return EventOverlap(pace_cpp.EventHandle(), extra_tensors=tuple(keep_alive))

        return None


__all__ = [
    "PaceCap",
    "PaceComm",
    "parse_capabilities",
]
