# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline Parallelism & RL Weight Resharding communicator (`PPComm`)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist

import pace_cpp
from ..utils import BaseComm, CommConfig, EventOverlap, resolve_p2p_domain_size
from .reshard import (
    LoadBalanceMode,
    MeshLike,
    ParamReshardSpec,
    ReshardPlan,
    SliceTransfer,
    plan_reshard as _plan_reshard,
)


@dataclass(frozen=True)
class P2POp:
    """Point-to-point send/recv descriptor for `PPComm.batch_isend_irecv`."""

    op: str
    tensor: torch.Tensor
    peer: int

    def __post_init__(self) -> None:
        norm = self.op.strip().lower()
        if norm in ("send", "isend"):
            object.__setattr__(self, "op", "send")
        elif norm in ("recv", "irecv"):
            object.__setattr__(self, "op", "recv")
        else:
            raise ValueError(
                f"Invalid P2POp.op={self.op!r}; expected 'send', 'isend', 'recv', or 'irecv'"
            )


TensorCollection = Optional[
    Union[torch.Tensor, Sequence[Optional[torch.Tensor]], Mapping[str, torch.Tensor]]
]


_PACK_ALIGN_BYTES = 16
_SLOT_UNIT_BYTES = 16 * 1024  # Matches C++ kSlotUnitBytes = sizeof(int4) * 1024


def _align_up(n: int, align: int = _PACK_ALIGN_BYTES) -> int:
    return (n + align - 1) // align * align


def _packed_wire_bytes(transfers: Tuple[SliceTransfer, ...]) -> int:
    if len(transfers) == 1:
        return transfers[0].nbytes
    return sum(_align_up(tr.nbytes) for tr in transfers)


def _stream_ptr(stream: Optional[torch.cuda.Stream]) -> int:
    if stream is None:
        return 0
    return int(stream.cuda_stream)


def _normalize_tensor_map(
    tensors: TensorCollection,
    specs: Tuple[ParamReshardSpec, ...],
    expected_shapes: Mapping[str, Tuple[int, ...]],
    side_label: str,
) -> Dict[str, torch.Tensor]:
    if tensors is None:
        result: Dict[str, torch.Tensor] = {}
    elif isinstance(tensors, Mapping):
        result = dict(tensors)
    elif isinstance(tensors, torch.Tensor):
        if len(specs) != 1:
            raise ValueError(
                f"{side_label}_tensors passed as a single Tensor, but plan has {len(specs)} params"
            )
        result = {specs[0].name: tensors}
    else:
        seq = list(tensors)
        if len(seq) != len(specs):
            raise ValueError(
                f"{side_label}_tensors length ({len(seq)}) != plan param count ({len(specs)})"
            )
        result = {
            spec.name: t for spec, t in zip(specs, seq) if t is not None
        }

    spec_by_name = {s.name: s for s in specs}
    for name, exp_shape in expected_shapes.items():
        if name not in result:
            raise KeyError(
                f"Missing {side_label} tensor for parameter {name!r} (expected shape {exp_shape})"
            )
        t = result[name]
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{side_label} tensor for {name!r} must be a torch.Tensor")
        if not t.is_cuda:
            raise ValueError(f"{side_label} tensor for {name!r} must be on CUDA")
        if tuple(t.shape) != exp_shape:
            raise ValueError(
                f"{side_label} tensor shape mismatch for {name!r}: "
                f"got {tuple(t.shape)}, expected {exp_shape}"
            )
        spec = spec_by_name[name]
        if isinstance(spec.dtype, torch.dtype) and t.dtype != spec.dtype:
            raise ValueError(
                f"{side_label} tensor dtype mismatch for {name!r}: "
                f"got {t.dtype}, expected {spec.dtype}"
            )
    return result


class PPComm(BaseComm):
    """Pipeline Parallelism & RL Weight Resharding P2P communicator.

    Uses self-managed send/recv ring buffers with 0-SM pipelined Copy-Engine
    transfers (`cuStreamBatchMemOp` signal/ack) for intra-P2P-domain peers and
    one-sided IB Verbs (`RDMA_WRITE` + `RDMA_ATOMIC_FETCH_ADD`) for inter-domain
    peers. Never calls `ncclSend`/`ncclRecv`.

    When a tensor (or cumulative un-received sends) fits within the per-peer
    ring buffer capacity (`intra_buffer_bytes` / `inter_buffer_bytes`),
    `pp.send()` is genuinely one-sided and completes immediately without waiting
    for the destination rank to post `pp.recv()`.

    Args:
        group: PyTorch distributed ProcessGroup.
        num_local_ranks: Local ranks per physical node.
        config: Optional `CommConfig`.
        has_nccl_comm: Retained for backwards compatibility. Note that `PPComm`
            never uses `ncclSend`/`ncclRecv`; NCCL is only used at init time
            for LSA discovery and QP/MR metadata exchange.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_local_ranks: int,
        config: Optional[CommConfig] = None,
        has_nccl_comm: bool = True,
    ) -> None:
        if config is None:
            env_p2p = resolve_p2p_domain_size(0)
            eff_local = env_p2p if (0 < env_p2p <= num_local_ranks and group.size() % env_p2p == 0) else num_local_ranks
            self.config = self.get_recommended_config(eff_local, group.size())
            self.config.p2p_domain_size = env_p2p
        else:
            self.config = copy.deepcopy(config)
        self._has_nccl_comm_requested = bool(has_nccl_comm)
        super().__init__(group, num_local_ranks)

    def _build_runtime(self, topo_key):
        c = self.config
        device_id = torch.cuda.current_device()
        return pace_cpp.PPComm(
            self.rank,
            self.num_ranks,
            self.num_local_ranks,
            c.slot_unroll,
            c.nvl_ring_size,
            c.rdma_ring_size,
            device_id,
            topo_key,
            self._has_nccl_comm_requested,
            c.resolved_p2p_domain_size(),
            c.num_sms,
            c.kernel_backend_code(),
        )

    @staticmethod
    def get_recommended_config(
        num_local_ranks: int,
        num_ranks: int,
        min_buffer_bytes: int = 0,
        num_sms: int = 0,
        kernel_backend: str = "auto",
    ) -> CommConfig:
        """Return recommended ring-buffer configuration for `PPComm`.

        When `num_sms == 0`, returns the 0-SM Copy-Engine + one-sided IB Verbs
        defaults. When `num_sms > 0`, returns SM-based DeepJIT (TMA / ThreadCopy)
        ring defaults.

        If `min_buffer_bytes > 0`, chooses `slot_unroll`, `nvl_ring_size`, and
        `rdma_ring_size` so that per-peer one-sided buffer capacity
        (`ring_size * slot_unroll * 16 KiB`) is at least `min_buffer_bytes`.
        """
        if isinstance(min_buffer_bytes, bool) or not isinstance(min_buffer_bytes, int) or min_buffer_bytes < 0:
            raise ValueError(
                f"Invalid min_buffer_bytes={min_buffer_bytes!r}; expected integer >= 0"
            )
        if isinstance(num_sms, bool) or not isinstance(num_sms, int) or num_sms < 0:
            raise ValueError(
                f"Invalid num_sms={num_sms!r}; expected integer >= 0"
            )
        is_multinode = (num_local_ranks != num_ranks)
        if num_sms == 0:
            slot_unroll = 64 if num_local_ranks > 8 else 128
            nvl_ring = 4
            rdma_ring = 8 if is_multinode else 4
        else:
            # Single-node NVLink favors 8 MiB slots (unroll=512 -> 128 KiB/SM at 64 SMs);
            # multi-node IB favors 4 MiB slots x 8 inter ring slots for deep RDMA pipelining.
            if num_local_ranks > 16:
                slot_unroll = 64
            elif num_local_ranks > 8:
                slot_unroll = 128
            else:
                slot_unroll = 256 if is_multinode else 512
            if num_local_ranks <= 8 and num_sms > slot_unroll:
                slot_unroll = min(512, ((num_sms + 15) // 16) * 16)
            nvl_ring = 4
            rdma_ring = 8 if is_multinode else 4
        if min_buffer_bytes > nvl_ring * slot_unroll * _SLOT_UNIT_BYTES:
            target_slot_bytes = (min_buffer_bytes + 3) // 4
            needed_unroll = (target_slot_bytes + _SLOT_UNIT_BYTES - 1) // _SLOT_UNIT_BYTES
            needed_unroll = ((needed_unroll + 15) // 16) * 16
            slot_unroll = min(max(slot_unroll, needed_unroll), 512)
            slot_bytes = slot_unroll * _SLOT_UNIT_BYTES
            nvl_ring = max(4, (min_buffer_bytes + slot_bytes - 1) // slot_bytes)
            rdma_ring = max(rdma_ring, nvl_ring)
        return CommConfig(
            slot_unroll=slot_unroll,
            nvl_ring_size=nvl_ring,
            rdma_ring_size=rdma_ring,
            num_sms=num_sms,
            kernel_backend=kernel_backend,
        )

    @property
    def num_sms(self) -> int:
        return int(self.runtime.num_sms)

    @property
    def kernel_backend_name(self) -> str:
        return str(self.runtime.kernel_backend_name)

    @property
    def p2p_domain_size(self) -> int:
        return int(self.runtime.p2p_domain_size)

    @property
    def num_p2p_domains(self) -> int:
        return int(self.runtime.num_p2p_domains)

    @property
    def nccl_lsa_team_size(self) -> int:
        return int(self.runtime.nccl_lsa_team_size)

    @property
    def nvl_local_ranks(self) -> int:
        return int(self.runtime.nvl_local_ranks)

    @property
    def slot_bytes(self) -> int:
        return int(self.runtime.slot_bytes)

    @property
    def ring_size(self) -> int:
        return int(self.runtime.ring_size)

    @property
    def inter_ring_size(self) -> int:
        return int(self.runtime.inter_ring_size)

    @property
    def intra_buffer_bytes(self) -> int:
        """Per-peer one-sided intra-domain recv ring capacity in bytes."""
        return int(self.runtime.intra_buffer_bytes)

    @property
    def inter_buffer_bytes(self) -> int:
        """Per-peer one-sided inter-domain recv ring capacity in bytes."""
        return int(self.runtime.inter_buffer_bytes)

    def is_p2p_peer(self, peer_rank: int) -> bool:
        """Return True if `peer_rank` is in this rank's intra-domain NVLink/P2P scope."""
        return bool(self.runtime.is_p2p_peer(int(peer_rank)))

    def has_nccl_comm(self) -> bool:
        return bool(self.runtime.has_nccl_comm())

    def inter_backend_name(self) -> str:
        return str(self.runtime.inter_backend_name())

    def send(
        self,
        tensor: torch.Tensor,
        dst: int,
        stream: Optional[torch.cuda.Stream] = None,
        async_op: bool = False,
    ) -> Optional[EventOverlap]:
        """Send a contiguous CUDA tensor to `dst`."""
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
        """Receive into a contiguous CUDA tensor from `src`."""
        assert tensor.is_contiguous(), "PPComm.recv requires a contiguous CUDA tensor"
        evt = self.runtime.recv(tensor, int(src), _stream_ptr(stream), bool(async_op))
        return EventOverlap(evt, extra_tensors=tensor) if async_op else None

    def isend(
        self,
        tensor: torch.Tensor,
        dst: int,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> EventOverlap:
        """Asynchronous send returning an `EventOverlap` handle."""
        evt = self.send(tensor, dst, stream=stream, async_op=True)
        assert evt is not None
        return evt

    def irecv(
        self,
        tensor: torch.Tensor,
        src: int,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> EventOverlap:
        """Asynchronous recv returning an `EventOverlap` handle."""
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
        """Simultaneous bidirectional send to `dst` and recv from `src`."""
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
        """Execute a simultaneous batch of P2P sends and recvs deadlock-free."""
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
                    "PPComm.batch_isend_irecv requires contiguous recv tensors"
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
        """Compile a deterministic cross-parallelism RL weight resharding plan for this rank."""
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
        send_tensors: TensorCollection = None,
        recv_tensors: TensorCollection = None,
        *,
        stream: Optional[torch.cuda.Stream] = None,
        async_op: bool = False,
    ) -> Optional[EventOverlap]:
        """Execute a compiled `ReshardPlan` across training and inference ranks."""
        if plan.my_rank != self.rank:
            raise ValueError(
                f"ReshardPlan was compiled for rank {plan.my_rank}, but this PPComm is rank {self.rank}"
            )

        src_map = _normalize_tensor_map(send_tensors, plan.specs, plan.expected_src_shapes, "send")
        dst_map = _normalize_tensor_map(recv_tensors, plan.specs, plan.expected_dst_shapes, "recv")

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
            # Stage 1: pack sends, execute cross-rank P2P, self-copies, unpack recvs.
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

            # Stage 2: intra-domain NVLink replica fanout from domain leaders to followers.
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
