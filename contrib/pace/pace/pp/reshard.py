# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RL train-to-infer cross-parallelism weight resharding planner.

Pure-Python (zero GPU / PyTorch runtime dependency) N-D mesh resharding planner
supporting DP, PP, TP, EP, FSDP, CP, repeated Shard(d), uneven dimensions,
colocated or disaggregated train/infer worlds, and UNIFORM / NODE_AWARE
replication load balancing with 2-stage intra-domain NVLink fanout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


_DTYPE_ITEMSIZE_BY_NAME: Dict[str, int] = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "float8_e4m3fnuz": 1,
    "float8_e5m2fnuz": 1,
    "fp8": 1,
    "int16": 2,
    "uint16": 2,
    "float16": 2,
    "fp16": 2,
    "half": 2,
    "bfloat16": 2,
    "bf16": 2,
    "int32": 4,
    "uint32": 4,
    "int": 4,
    "float32": 4,
    "fp32": 4,
    "float": 4,
    "int64": 8,
    "uint64": 8,
    "long": 8,
    "float64": 8,
    "fp64": 8,
    "double": 8,
    "complex64": 8,
    "complex128": 16,
}


def dtype_itemsize(dtype: Any) -> int:
    """Return element byte width for a torch.dtype, numpy.dtype, string, or descriptor."""
    if hasattr(dtype, "itemsize"):
        return int(dtype.itemsize)
    if isinstance(dtype, str):
        key = dtype.lower().replace("torch.", "")
        if key in _DTYPE_ITEMSIZE_BY_NAME:
            return _DTYPE_ITEMSIZE_BY_NAME[key]
        raise ValueError(f"Unsupported dtype string: {dtype!r}")
    if isinstance(dtype, int) and dtype > 0:
        return dtype
    # Fallback for older torch.dtype builds without .itemsize
    name = str(dtype).lower().replace("torch.", "")
    if name in _DTYPE_ITEMSIZE_BY_NAME:
        return _DTYPE_ITEMSIZE_BY_NAME[name]
    raise ValueError(f"Cannot determine element size for dtype={dtype!r}")


class LoadBalanceMode(str, Enum):
    """Replication load-balancing mode for source-to-destination replica mapping."""

    UNIFORM = "uniform"
    NODE_AWARE = "node_aware"

    @classmethod
    def parse(cls, value: Union[str, "LoadBalanceMode"]) -> "LoadBalanceMode":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            norm = value.strip().lower()
            for member in cls:
                if member.value == norm:
                    return member
        raise ValueError(
            f"Invalid load_balance={value!r}; expected 'uniform' or 'node_aware'"
        )


class Placement:
    """Base class for per-mesh-axis tensor placement specifications."""


@dataclass(frozen=True)
class Replicate(Placement):
    """Tensor is replicated across this mesh axis."""


@dataclass(frozen=True)
class Shard(Placement):
    """Tensor is sharded along tensor dimension `dim` across this mesh axis."""

    dim: int

    def normalize(self, ndim: int) -> "Shard":
        d = self.dim if self.dim >= 0 else self.dim + ndim
        if d < 0 or d >= ndim:
            raise ValueError(
                f"Shard(dim={self.dim}) is out of range for tensor with ndim={ndim}"
            )
        return Shard(d)


def _prod(vals: Iterable[int]) -> int:
    out = 1
    for v in vals:
        out *= int(v)
    return out


def _unravel_index(linear: int, dims: Tuple[int, ...]) -> Tuple[int, ...]:
    coords = [0] * len(dims)
    rem = linear
    for i in range(len(dims) - 1, -1, -1):
        coords[i] = rem % dims[i]
        rem //= dims[i]
    return tuple(coords)


def _ravel_index(coords: Sequence[int], dims: Tuple[int, ...]) -> int:
    idx = 0
    for c, d in zip(coords, dims):
        idx = idx * d + c
    return idx


def _is_contiguous_range(ranks: Tuple[int, ...]) -> bool:
    if not ranks:
        return True
    r0 = ranks[0]
    return all(r == r0 + i for i, r in enumerate(ranks))


@dataclass(frozen=True)
class MeshSpec:
    """N-D device mesh descriptor (topology only, no tensor placement)."""

    dims: Tuple[int, ...]
    axis_names: Tuple[str, ...]
    start_rank: int = 0
    ranks: Optional[Tuple[int, ...]] = None
    _rank_to_linear_map: Optional[Dict[int, int]] = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        dims = tuple(int(d) for d in self.dims)
        axis_names = tuple(str(n) for n in self.axis_names)
        if len(dims) == 0:
            raise ValueError("MeshSpec.dims must be non-empty")
        if len(dims) != len(axis_names):
            raise ValueError(
                f"MeshSpec dims length ({len(dims)}) != axis_names length ({len(axis_names)})"
            )
        if any(d <= 0 for d in dims):
            raise ValueError(f"All MeshSpec.dims must be positive, got {dims}")
        if len(set(axis_names)) != len(axis_names):
            raise ValueError(f"Duplicate axis names in MeshSpec: {axis_names}")
        if self.start_rank < 0:
            raise ValueError(f"MeshSpec.start_rank must be >= 0, got {self.start_rank}")

        object.__setattr__(self, "dims", dims)
        object.__setattr__(self, "axis_names", axis_names)

        total = _prod(dims)
        if self.ranks is not None:
            ranks_t = tuple(int(r) for r in self.ranks)
            if len(ranks_t) != total:
                raise ValueError(
                    f"MeshSpec.ranks length ({len(ranks_t)}) != prod(dims) ({total})"
                )
            if any(r < 0 for r in ranks_t):
                raise ValueError("All ranks in MeshSpec.ranks must be >= 0")
            if len(set(ranks_t)) != len(ranks_t):
                raise ValueError("Duplicate ranks in MeshSpec.ranks")
            if _is_contiguous_range(ranks_t):
                object.__setattr__(self, "start_rank", ranks_t[0])
                object.__setattr__(self, "ranks", None)
                object.__setattr__(self, "_rank_to_linear_map", None)
            else:
                object.__setattr__(self, "ranks", ranks_t)
                object.__setattr__(
                    self,
                    "_rank_to_linear_map",
                    {r: idx for idx, r in enumerate(ranks_t)},
                )

    @property
    def ndim(self) -> int:
        return len(self.dims)

    @property
    def world_size(self) -> int:
        return _prod(self.dims)

    def all_ranks(self) -> Tuple[int, ...]:
        if self.ranks is not None:
            return self.ranks
        return tuple(range(self.start_rank, self.start_rank + self.world_size))

    def contains(self, rank: int) -> bool:
        if self.ranks is not None:
            return rank in self._rank_to_linear_map  # type: ignore[operator]
        return self.start_rank <= rank < self.start_rank + self.world_size

    def rank_to_linear(self, rank: int) -> int:
        if self.ranks is not None:
            idx = self._rank_to_linear_map.get(rank)  # type: ignore[union-attr]
            if idx is None:
                raise ValueError(f"Rank {rank} is not in mesh {self}")
            return idx
        if not (self.start_rank <= rank < self.start_rank + self.world_size):
            raise ValueError(f"Rank {rank} is not in mesh [{self.start_rank}, {self.start_rank + self.world_size})")
        return rank - self.start_rank

    def linear_to_rank(self, linear: int) -> int:
        if linear < 0 or linear >= self.world_size:
            raise IndexError(f"Linear index {linear} out of bounds for world_size={self.world_size}")
        if self.ranks is not None:
            return self.ranks[linear]
        return self.start_rank + linear

    def axis_index(self, axis_name: str) -> int:
        try:
            return self.axis_names.index(axis_name)
        except ValueError as exc:
            raise KeyError(f"Axis {axis_name!r} not in mesh axes {self.axis_names}") from exc

    def axis_size(self, axis_name: str) -> int:
        return self.dims[self.axis_index(axis_name)]

    def rank_to_coords(self, rank: int) -> Dict[str, int]:
        coords = _unravel_index(self.rank_to_linear(rank), self.dims)
        return dict(zip(self.axis_names, coords))

    def coords_to_rank(self, coords: Union[Mapping[str, int], Sequence[int]]) -> int:
        if isinstance(coords, Mapping):
            coord_tuple = tuple(int(coords[name]) for name in self.axis_names)
        else:
            if len(coords) != len(self.dims):
                raise ValueError(f"Expected {len(self.dims)} coordinates, got {len(coords)}")
            coord_tuple = tuple(int(c) for c in coords)
        for c, d, name in zip(coord_tuple, self.dims, self.axis_names):
            if c < 0 or c >= d:
                raise ValueError(f"Coordinate {c} out of range for axis {name!r} of size {d}")
        return self.linear_to_rank(_ravel_index(coord_tuple, self.dims))

    def slice_axis(self, axis_name: str, index: int) -> "MeshSpec":
        """Fix `axis_name == index` and return the sub-mesh over remaining axes."""
        ax_idx = self.axis_index(axis_name)
        ax_size = self.dims[ax_idx]
        if index < 0 or index >= ax_size:
            raise ValueError(
                f"Index {index} out of range for axis {axis_name!r} of size {ax_size}"
            )
        rem_dims = self.dims[:ax_idx] + self.dims[ax_idx + 1 :]
        rem_names = self.axis_names[:ax_idx] + self.axis_names[ax_idx + 1 :]
        if not rem_dims:
            rank = self.coords_to_rank((index,))
            return MeshSpec(dims=(1,), axis_names=("_unit",), start_rank=rank)

        rem_world = _prod(rem_dims)
        sub_ranks: List[int] = []
        for lin in range(rem_world):
            rem_coords = _unravel_index(lin, rem_dims)
            full_coords = rem_coords[:ax_idx] + (index,) + rem_coords[ax_idx:]
            sub_ranks.append(self.linear_to_rank(_ravel_index(full_coords, self.dims)))
        return MeshSpec(dims=rem_dims, axis_names=rem_names, ranks=tuple(sub_ranks))


_VALID_STRATEGY_AXES = ("pp", "dp", "fsdp", "ep", "cp", "tp")


@dataclass(frozen=True)
class ParallelStrategy:
    """High-level parallelism configuration for RL training or inference engines."""

    dp: int = 1
    pp: int = 1
    tp: int = 1
    ep: int = 1
    fsdp: int = 1
    cp: int = 1
    axis_order: Tuple[str, ...] = ("pp", "dp", "fsdp", "ep", "cp", "tp")
    start_rank: int = 0
    ranks: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        for ax in _VALID_STRATEGY_AXES:
            if getattr(self, ax) <= 0:
                raise ValueError(f"ParallelStrategy.{ax} must be >= 1, got {getattr(self, ax)}")
        order = tuple(str(a) for a in self.axis_order)
        if len(set(order)) != len(order):
            raise ValueError(f"Duplicate axes in axis_order: {order}")
        unknown = [a for a in order if a not in _VALID_STRATEGY_AXES]
        if unknown:
            raise ValueError(f"Unknown axes in axis_order: {unknown}; valid: {_VALID_STRATEGY_AXES}")
        for ax in _VALID_STRATEGY_AXES:
            if ax not in order and getattr(self, ax) != 1:
                raise ValueError(
                    f"Axis {ax!r} has size {getattr(self, ax)} > 1 but is missing from axis_order={order}"
                )
        object.__setattr__(self, "axis_order", order)
        if self.ranks is not None:
            ranks_t = tuple(int(r) for r in self.ranks)
            if len(ranks_t) != self.world_size:
                raise ValueError(
                    f"ParallelStrategy.ranks length ({len(ranks_t)}) != world_size ({self.world_size})"
                )
            object.__setattr__(self, "ranks", ranks_t)

    @property
    def world_size(self) -> int:
        return self.dp * self.pp * self.tp * self.ep * self.fsdp * self.cp

    def to_mesh(self) -> MeshSpec:
        dims = tuple(int(getattr(self, ax)) for ax in self.axis_order)
        return MeshSpec(
            dims=dims,
            axis_names=self.axis_order,
            start_rank=self.start_rank,
            ranks=self.ranks,
        )


MeshLike = Union[ParallelStrategy, MeshSpec]


def to_mesh_spec(strategy_or_mesh: MeshLike) -> MeshSpec:
    if isinstance(strategy_or_mesh, MeshSpec):
        return strategy_or_mesh
    if isinstance(strategy_or_mesh, ParallelStrategy):
        return strategy_or_mesh.to_mesh()
    raise TypeError(f"Expected ParallelStrategy or MeshSpec, got {type(strategy_or_mesh).__name__}")


PlacementSpec = Union[Mapping[str, Placement], Sequence[Placement]]


@dataclass(frozen=True)
class ParamReshardSpec:
    """Sharding & pipeline-stage specification for a single parameter."""

    name: str
    global_shape: Tuple[int, ...]
    dtype: Any
    src_placements: PlacementSpec
    dst_placements: PlacementSpec
    src_pp_stage: Optional[int] = None
    dst_pp_stage: Optional[int] = None

    def __post_init__(self) -> None:
        shape = tuple(int(s) for s in self.global_shape)
        if len(shape) == 0:
            raise ValueError(f"Param {self.name!r}: global_shape must be at least 1-D")
        if any(s < 0 for s in shape):
            raise ValueError(f"Param {self.name!r}: global_shape dimensions must be >= 0, got {shape}")
        object.__setattr__(self, "global_shape", shape)
        # Validate dtype eagerly
        dtype_itemsize(self.dtype)


def _normalize_side_mesh_and_placements(
    mesh: MeshSpec,
    placements: PlacementSpec,
    pp_stage: Optional[int],
    ndim: int,
    param_name: str,
    side_label: str,
) -> Tuple[MeshSpec, Tuple[Placement, ...]]:
    """Apply optional PP-stage slicing and normalize placements to a per-axis tuple."""
    if isinstance(placements, Mapping):
        for ax in placements:
            if ax not in mesh.axis_names:
                raise ValueError(
                    f"Param {param_name!r} ({side_label}): placement axis {ax!r} "
                    f"not in mesh axes {mesh.axis_names}"
                )
        if pp_stage is not None:
            if "pp" in placements and isinstance(placements["pp"], Shard):
                raise ValueError(
                    f"Param {param_name!r} ({side_label}): cannot both set {side_label}_pp_stage={pp_stage} "
                    f"and shard along 'pp'"
                )
            if "pp" in mesh.axis_names:
                active_mesh = mesh.slice_axis("pp", pp_stage)
            else:
                if pp_stage != 0:
                    raise ValueError(
                        f"Param {param_name!r} ({side_label}): {side_label}_pp_stage={pp_stage} "
                        f"specified, but mesh has no 'pp' axis"
                    )
                active_mesh = mesh
        else:
            if "pp" in mesh.axis_names and mesh.axis_size("pp") > 1 and "pp" not in placements:
                raise ValueError(
                    f"Param {param_name!r} ({side_label}): mesh has pp={mesh.axis_size('pp')} > 1; "
                    f"specify {side_label}_pp_stage or explicitly include 'pp' in {side_label}_placements"
                )
            active_mesh = mesh

        norm: List[Placement] = []
        for ax in active_mesh.axis_names:
            p = placements.get(ax, Replicate())
            if isinstance(p, Shard):
                norm.append(p.normalize(ndim))
            elif isinstance(p, Replicate):
                norm.append(p)
            else:
                raise TypeError(f"Invalid placement {p!r} for axis {ax!r}")
        return active_mesh, tuple(norm)

    # Sequence[Placement] aligned with mesh.axis_names
    p_list = list(placements)
    if len(p_list) != mesh.ndim:
        raise ValueError(
            f"Param {param_name!r} ({side_label}): sequence placements length ({len(p_list)}) "
            f"!= mesh.ndim ({mesh.ndim})"
        )
    p_map: Dict[str, Placement] = dict(zip(mesh.axis_names, p_list))
    if pp_stage is not None:
        if "pp" in p_map and isinstance(p_map["pp"], Shard):
            raise ValueError(
                f"Param {param_name!r} ({side_label}): cannot both set {side_label}_pp_stage={pp_stage} "
                f"and shard along 'pp'"
            )
        if "pp" in mesh.axis_names:
            active_mesh = mesh.slice_axis("pp", pp_stage)
        else:
            if pp_stage != 0:
                raise ValueError(
                    f"Param {param_name!r} ({side_label}): {side_label}_pp_stage={pp_stage} "
                    f"specified, but mesh has no 'pp' axis"
                )
            active_mesh = mesh
    else:
        active_mesh = mesh

    norm = []
    for ax in active_mesh.axis_names:
        p = p_map.get(ax, Replicate())
        if isinstance(p, Shard):
            norm.append(p.normalize(ndim))
        elif isinstance(p, Replicate):
            norm.append(p)
        else:
            raise TypeError(f"Invalid placement {p!r} for axis {ax!r}")
    return active_mesh, tuple(norm)


def _compute_global_box(
    global_shape: Tuple[int, ...],
    mesh: MeshSpec,
    placements: Tuple[Placement, ...],
    shard_axes: Tuple[int, ...],
    shard_coords: Tuple[int, ...],
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Compute N-D global [start, end) box by subdividing outer-to-inner along sharded axes."""
    starts = [0] * len(global_shape)
    ends = list(global_shape)
    for ax_idx, coord in zip(shard_axes, shard_coords):
        p = placements[ax_idx]
        assert isinstance(p, Shard)
        dim = p.dim
        size = mesh.dims[ax_idx]
        length = ends[dim] - starts[dim]
        base = length // size
        rem = length % size
        sub_start = coord * base + min(coord, rem)
        sub_len = base + (1 if coord < rem else 0)
        starts[dim] += sub_start
        ends[dim] = starts[dim] + sub_len
    return tuple(starts), tuple(ends)


def _is_slice_contiguous(local_shape: Tuple[int, ...], slices: Tuple[slice, ...]) -> bool:
    """Return True if `tensor[slices]` is contiguous in a C-contiguous tensor of `local_shape`."""
    ndim = len(local_shape)
    lengths = [s.stop - s.start for s in slices]
    if any(l == 0 for l in lengths):
        return True
    first_partial = -1
    for d in range(ndim - 1, -1, -1):
        if lengths[d] < local_shape[d]:
            first_partial = d
            break
    if first_partial <= 0:
        return True
    return all(lengths[j] == 1 for j in range(first_partial))


def _uniform_src_for_dst(src_count: int, dst_count: int, dst_idx: int) -> int:
    """Uniform source replica assignment matching nccl_m2n/src/reshard_loadbalance.cc."""
    if src_count > dst_count:
        per_dst = src_count // dst_count
        extra = src_count % dst_count
        if dst_idx < extra:
            return dst_idx * (per_dst + 1)
        return extra * (per_dst + 1) + (dst_idx - extra) * per_dst
    if src_count == dst_count:
        return dst_idx
    per_src = dst_count // src_count
    extra = dst_count % src_count
    threshold = extra * (per_src + 1)
    if dst_idx < threshold:
        return dst_idx // (per_src + 1)
    return extra + (dst_idx - threshold) // per_src


def _assign_source_rep(src_rep_count: int, target_count: int, target_idx: int, param_idx: int) -> int:
    base = _uniform_src_for_dst(src_rep_count, target_count, target_idx)
    return (base + param_idx) % src_rep_count


@dataclass(frozen=True)
class _DecomposedMesh:
    mesh: MeshSpec
    placements: Tuple[Placement, ...]
    shard_axes: Tuple[int, ...]
    rep_axes: Tuple[int, ...]
    shard_dims: Tuple[int, ...]
    rep_dims: Tuple[int, ...]
    shard_count: int
    rep_count: int

    @classmethod
    def from_mesh(cls, mesh: MeshSpec, placements: Tuple[Placement, ...]) -> "_DecomposedMesh":
        shard_axes = tuple(i for i, p in enumerate(placements) if isinstance(p, Shard))
        rep_axes = tuple(i for i, p in enumerate(placements) if isinstance(p, Replicate))
        shard_dims = tuple(mesh.dims[i] for i in shard_axes)
        rep_dims = tuple(mesh.dims[i] for i in rep_axes)
        return cls(
            mesh=mesh,
            placements=placements,
            shard_axes=shard_axes,
            rep_axes=rep_axes,
            shard_dims=shard_dims,
            rep_dims=rep_dims,
            shard_count=_prod(shard_dims) if shard_dims else 1,
            rep_count=_prod(rep_dims) if rep_dims else 1,
        )

    def rank_of(self, shard_idx: int, rep_idx: int) -> int:
        s_coords = _unravel_index(shard_idx, self.shard_dims) if self.shard_dims else ()
        r_coords = _unravel_index(rep_idx, self.rep_dims) if self.rep_dims else ()
        full = [0] * self.mesh.ndim
        for ax, c in zip(self.shard_axes, s_coords):
            full[ax] = c
        for ax, c in zip(self.rep_axes, r_coords):
            full[ax] = c
        return self.mesh.linear_to_rank(_ravel_index(full, self.mesh.dims))

    def split_rank(self, rank: int) -> Tuple[int, int]:
        full = _unravel_index(self.mesh.rank_to_linear(rank), self.mesh.dims)
        s_coords = tuple(full[ax] for ax in self.shard_axes)
        r_coords = tuple(full[ax] for ax in self.rep_axes)
        shard_idx = _ravel_index(s_coords, self.shard_dims) if self.shard_dims else 0
        rep_idx = _ravel_index(r_coords, self.rep_dims) if self.rep_dims else 0
        return shard_idx, rep_idx

    def box_of(self, global_shape: Tuple[int, ...], shard_idx: int) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        s_coords = _unravel_index(shard_idx, self.shard_dims) if self.shard_dims else ()
        return _compute_global_box(global_shape, self.mesh, self.placements, self.shard_axes, s_coords)


@dataclass(frozen=True)
class _DomainGroup:
    domain_id: int
    leader_rep: int
    leader_rank: int
    follower_ranks: Tuple[int, ...]


def _compute_node_aware_domains(
    dst_dec: _DecomposedMesh, dst_shard_idx: int, p2p_domain_size: int
) -> List[_DomainGroup]:
    """Group destination replicas of `dst_shard_idx` by their P2P domain."""
    by_domain: Dict[int, List[Tuple[int, int]]] = {}
    for rep_idx in range(dst_dec.rep_count):
        r = dst_dec.rank_of(dst_shard_idx, rep_idx)
        dom = r // p2p_domain_size
        by_domain.setdefault(dom, []).append((rep_idx, r))
    groups: List[_DomainGroup] = []
    for dom in sorted(by_domain):
        entries = by_domain[dom]
        leader_rep, leader_rank = entries[0]
        followers = tuple(r for _, r in entries[1:])
        groups.append(
            _DomainGroup(
                domain_id=dom,
                leader_rep=leader_rep,
                leader_rank=leader_rank,
                follower_ranks=followers,
            )
        )
    return groups


@dataclass(frozen=True)
class SliceTransfer:
    """Single tensor slice transfer between a source rank and destination rank."""

    param_idx: int
    param_name: str
    src_rank: int
    dst_rank: int
    src_slices: Tuple[slice, ...]
    dst_slices: Tuple[slice, ...]
    global_start: Tuple[int, ...]
    shape: Tuple[int, ...]
    numel: int
    nbytes: int
    dtype: Any
    itemsize: int
    is_src_contiguous: bool
    is_dst_contiguous: bool


def _make_overlap_transfer(
    param_idx: int,
    spec: ParamReshardSpec,
    itemsize: int,
    src_rank: int,
    dst_rank: int,
    src_box: Tuple[Tuple[int, ...], Tuple[int, ...]],
    dst_box: Tuple[Tuple[int, ...], Tuple[int, ...]],
) -> Optional[SliceTransfer]:
    src_s, src_e = src_box
    dst_s, dst_e = dst_box
    ndim = len(spec.global_shape)
    ov_s: List[int] = []
    ov_e: List[int] = []
    for d in range(ndim):
        lo = max(src_s[d], dst_s[d])
        hi = min(src_e[d], dst_e[d])
        if lo >= hi:
            return None
        ov_s.append(lo)
        ov_e.append(hi)

    shape = tuple(ov_e[d] - ov_s[d] for d in range(ndim))
    numel = _prod(shape)
    if numel == 0:
        return None
    src_local_shape = tuple(src_e[d] - src_s[d] for d in range(ndim))
    dst_local_shape = tuple(dst_e[d] - dst_s[d] for d in range(ndim))
    src_slices = tuple(slice(ov_s[d] - src_s[d], ov_e[d] - src_s[d]) for d in range(ndim))
    dst_slices = tuple(slice(ov_s[d] - dst_s[d], ov_e[d] - dst_s[d]) for d in range(ndim))
    return SliceTransfer(
        param_idx=param_idx,
        param_name=spec.name,
        src_rank=src_rank,
        dst_rank=dst_rank,
        src_slices=src_slices,
        dst_slices=dst_slices,
        global_start=tuple(ov_s),
        shape=shape,
        numel=numel,
        nbytes=numel * itemsize,
        dtype=spec.dtype,
        itemsize=itemsize,
        is_src_contiguous=_is_slice_contiguous(src_local_shape, src_slices),
        is_dst_contiguous=_is_slice_contiguous(dst_local_shape, dst_slices),
    )


def expected_local_shape(
    rank: int,
    spec: ParamReshardSpec,
    strategy: MeshLike,
    *,
    side: str = "src",
) -> Optional[Tuple[int, ...]]:
    """Return expected local tensor shape on `rank`, or None if rank is inactive for this param."""
    if side not in ("src", "dst"):
        raise ValueError(f"side must be 'src' or 'dst', got {side!r}")
    mesh = to_mesh_spec(strategy)
    placements = spec.src_placements if side == "src" else spec.dst_placements
    pp_stage = spec.src_pp_stage if side == "src" else spec.dst_pp_stage
    active_mesh, norm_p = _normalize_side_mesh_and_placements(
        mesh, placements, pp_stage, len(spec.global_shape), spec.name, side
    )
    if not active_mesh.contains(rank):
        return None
    dec = _DecomposedMesh.from_mesh(active_mesh, norm_p)
    shard_idx, _ = dec.split_rank(rank)
    starts, ends = dec.box_of(spec.global_shape, shard_idx)
    return tuple(e - s for s, e in zip(starts, ends))


@dataclass(frozen=True)
class ReshardPlan:
    """Per-rank compiled resharding plan for one or more parameters."""

    my_rank: int
    p2p_domain_size: int
    load_balance: LoadBalanceMode
    specs: Tuple[ParamReshardSpec, ...]
    expected_src_shapes: Dict[str, Tuple[int, ...]]
    expected_dst_shapes: Dict[str, Tuple[int, ...]]
    self_copies: Tuple[SliceTransfer, ...]
    stage1_sends: Dict[int, Tuple[SliceTransfer, ...]]
    stage1_recvs: Dict[int, Tuple[SliceTransfer, ...]]
    stage2_fanout_sends: Dict[int, Tuple[SliceTransfer, ...]]
    stage2_fanout_recvs: Dict[int, Tuple[SliceTransfer, ...]]

    def expected_src_shape(self, param_name: str) -> Optional[Tuple[int, ...]]:
        return self.expected_src_shapes.get(param_name)

    def expected_dst_shape(self, param_name: str) -> Optional[Tuple[int, ...]]:
        return self.expected_dst_shapes.get(param_name)

    def _same_domain(self, peer: int) -> bool:
        if self.p2p_domain_size <= 0:
            return False
        return (peer // self.p2p_domain_size) == (self.my_rank // self.p2p_domain_size)

    @property
    def stage1_peer_send_bytes(self) -> Dict[int, int]:
        return {p: sum(t.nbytes for t in ts) for p, ts in self.stage1_sends.items()}

    @property
    def stage1_peer_recv_bytes(self) -> Dict[int, int]:
        return {p: sum(t.nbytes for t in ts) for p, ts in self.stage1_recvs.items()}

    @property
    def stage2_peer_send_bytes(self) -> Dict[int, int]:
        return {p: sum(t.nbytes for t in ts) for p, ts in self.stage2_fanout_sends.items()}

    @property
    def stage2_peer_recv_bytes(self) -> Dict[int, int]:
        return {p: sum(t.nbytes for t in ts) for p, ts in self.stage2_fanout_recvs.items()}

    @property
    def peer_send_bytes(self) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for p, b in self.stage1_peer_send_bytes.items():
            out[p] = out.get(p, 0) + b
        for p, b in self.stage2_peer_send_bytes.items():
            out[p] = out.get(p, 0) + b
        return out

    @property
    def peer_recv_bytes(self) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for p, b in self.stage1_peer_recv_bytes.items():
            out[p] = out.get(p, 0) + b
        for p, b in self.stage2_peer_recv_bytes.items():
            out[p] = out.get(p, 0) + b
        return out

    @property
    def total_send_bytes(self) -> int:
        return sum(self.peer_send_bytes.values())

    @property
    def total_recv_bytes(self) -> int:
        return sum(self.peer_recv_bytes.values())

    @property
    def total_self_copy_bytes(self) -> int:
        return sum(t.nbytes for t in self.self_copies)

    @property
    def inter_domain_send_bytes(self) -> int:
        return sum(b for p, b in self.peer_send_bytes.items() if not self._same_domain(p))

    @property
    def inter_domain_recv_bytes(self) -> int:
        return sum(b for p, b in self.peer_recv_bytes.items() if not self._same_domain(p))

    @property
    def intra_domain_send_bytes(self) -> int:
        return sum(b for p, b in self.peer_send_bytes.items() if self._same_domain(p))

    @property
    def intra_domain_recv_bytes(self) -> int:
        return sum(b for p, b in self.peer_recv_bytes.items() if self._same_domain(p))

    @property
    def num_stage1_peers(self) -> int:
        return len(set(self.stage1_sends.keys()) | set(self.stage1_recvs.keys()))

    @property
    def num_stage2_peers(self) -> int:
        return len(set(self.stage2_fanout_sends.keys()) | set(self.stage2_fanout_recvs.keys()))

    def summary(self) -> str:
        return (
            f"ReshardPlan(rank={self.my_rank}, mode={self.load_balance.value}, "
            f"params={len(self.specs)}, stage1_peers={self.num_stage1_peers}, "
            f"stage2_peers={self.num_stage2_peers}, "
            f"send_bytes={self.total_send_bytes} [intra={self.intra_domain_send_bytes}, "
            f"inter={self.inter_domain_send_bytes}], "
            f"recv_bytes={self.total_recv_bytes} [intra={self.intra_domain_recv_bytes}, "
            f"inter={self.inter_domain_recv_bytes}], "
            f"self_copy_bytes={self.total_self_copy_bytes})"
        )


def plan_reshard(
    my_rank: int,
    specs: Union[ParamReshardSpec, Sequence[ParamReshardSpec]],
    src_strategy: MeshLike,
    dst_strategy: MeshLike,
    *,
    p2p_domain_size: int = 1,
    load_balance: Union[str, LoadBalanceMode] = LoadBalanceMode.NODE_AWARE,
) -> ReshardPlan:
    """Compile a deterministic per-rank multi-parameter RL weight resharding plan.

    Every rank computes its own plan independently with zero collective communication.
    Senders and receivers sort slice transfers per peer by `(param_idx, global_start)`
    so packed multi-parameter wire buffers have identical byte layouts on both sides.
    """
    if p2p_domain_size <= 0:
        raise ValueError(f"p2p_domain_size must be >= 1, got {p2p_domain_size}")
    lb_mode = LoadBalanceMode.parse(load_balance)
    spec_tuple = (specs,) if isinstance(specs, ParamReshardSpec) else tuple(specs)
    seen_names = set()
    for sp in spec_tuple:
        if sp.name in seen_names:
            raise ValueError(f"Duplicate parameter name in reshard specs: {sp.name!r}")
        seen_names.add(sp.name)

    src_mesh_full = to_mesh_spec(src_strategy)
    dst_mesh_full = to_mesh_spec(dst_strategy)

    expected_src_shapes: Dict[str, Tuple[int, ...]] = {}
    expected_dst_shapes: Dict[str, Tuple[int, ...]] = {}
    self_copies: List[SliceTransfer] = []
    stage1_sends_mut: Dict[int, List[SliceTransfer]] = {}
    stage1_recvs_mut: Dict[int, List[SliceTransfer]] = {}
    stage2_sends_mut: Dict[int, List[SliceTransfer]] = {}
    stage2_recvs_mut: Dict[int, List[SliceTransfer]] = {}

    for param_idx, spec in enumerate(spec_tuple):
        ndim = len(spec.global_shape)
        itemsize = dtype_itemsize(spec.dtype)
        active_src_mesh, src_p = _normalize_side_mesh_and_placements(
            src_mesh_full, spec.src_placements, spec.src_pp_stage, ndim, spec.name, "src"
        )
        active_dst_mesh, dst_p = _normalize_side_mesh_and_placements(
            dst_mesh_full, spec.dst_placements, spec.dst_pp_stage, ndim, spec.name, "dst"
        )

        is_src = active_src_mesh.contains(my_rank)
        is_dst = active_dst_mesh.contains(my_rank)
        if not is_src and not is_dst:
            continue

        src_dec = _DecomposedMesh.from_mesh(active_src_mesh, src_p)
        dst_dec = _DecomposedMesh.from_mesh(active_dst_mesh, dst_p)
        use_node_aware = (
            lb_mode == LoadBalanceMode.NODE_AWARE
            and p2p_domain_size > 1
            and dst_dec.rep_count > 1
        )

        if is_src:
            my_src_shard, my_src_rep = src_dec.split_rank(my_rank)
            my_src_box = src_dec.box_of(spec.global_shape, my_src_shard)
            expected_src_shapes[spec.name] = tuple(
                e - s for s, e in zip(my_src_box[0], my_src_box[1])
            )

            for dst_shard in range(dst_dec.shard_count):
                dst_box = dst_dec.box_of(spec.global_shape, dst_shard)
                probe = _make_overlap_transfer(
                    param_idx, spec, itemsize, my_rank, -1, my_src_box, dst_box
                )
                if probe is None:
                    continue

                if use_node_aware:
                    domains = _compute_node_aware_domains(dst_dec, dst_shard, p2p_domain_size)
                    num_domains = len(domains)
                    for dom_idx, dom_group in enumerate(domains):
                        assigned_src_rep = _assign_source_rep(
                            src_dec.rep_count, num_domains, dom_idx, param_idx
                        )
                        if assigned_src_rep != my_src_rep:
                            continue
                        dst_rank = dom_group.leader_rank
                        tr = _make_overlap_transfer(
                            param_idx, spec, itemsize, my_rank, dst_rank, my_src_box, dst_box
                        )
                        assert tr is not None
                        if dst_rank == my_rank:
                            self_copies.append(tr)
                        else:
                            stage1_sends_mut.setdefault(dst_rank, []).append(tr)
                else:
                    for dst_rep in range(dst_dec.rep_count):
                        assigned_src_rep = _assign_source_rep(
                            src_dec.rep_count, dst_dec.rep_count, dst_rep, param_idx
                        )
                        if assigned_src_rep != my_src_rep:
                            continue
                        dst_rank = dst_dec.rank_of(dst_shard, dst_rep)
                        tr = _make_overlap_transfer(
                            param_idx, spec, itemsize, my_rank, dst_rank, my_src_box, dst_box
                        )
                        assert tr is not None
                        if dst_rank == my_rank:
                            self_copies.append(tr)
                        else:
                            stage1_sends_mut.setdefault(dst_rank, []).append(tr)

        if is_dst:
            my_dst_shard, my_dst_rep = dst_dec.split_rank(my_rank)
            my_dst_box = dst_dec.box_of(spec.global_shape, my_dst_shard)
            dst_local_shape = tuple(e - s for s, e in zip(my_dst_box[0], my_dst_box[1]))
            expected_dst_shapes[spec.name] = dst_local_shape

            if use_node_aware:
                domains = _compute_node_aware_domains(dst_dec, my_dst_shard, p2p_domain_size)
                num_domains = len(domains)
                my_dom_id = my_rank // p2p_domain_size
                my_dom_idx = -1
                my_dom_group: Optional[_DomainGroup] = None
                for idx, grp in enumerate(domains):
                    if grp.domain_id == my_dom_id:
                        my_dom_idx = idx
                        my_dom_group = grp
                        break
                assert my_dom_group is not None

                if my_dom_group.leader_rank == my_rank:
                    assigned_src_rep = _assign_source_rep(
                        src_dec.rep_count, num_domains, my_dom_idx, param_idx
                    )
                    for src_shard in range(src_dec.shard_count):
                        src_box = src_dec.box_of(spec.global_shape, src_shard)
                        src_rank = src_dec.rank_of(src_shard, assigned_src_rep)
                        tr = _make_overlap_transfer(
                            param_idx, spec, itemsize, src_rank, my_rank, src_box, my_dst_box
                        )
                        if tr is None:
                            continue
                        if src_rank != my_rank:
                            stage1_recvs_mut.setdefault(src_rank, []).append(tr)
                        # Note: if src_rank == my_rank, already recorded in self_copies above.

                    # Stage 2: fan out complete local shard to same-domain followers.
                    numel = _prod(dst_local_shape)
                    if numel > 0 and my_dom_group.follower_ranks:
                        full_slices = tuple(slice(0, s) for s in dst_local_shape)
                        for follower in my_dom_group.follower_ranks:
                            tr2 = SliceTransfer(
                                param_idx=param_idx,
                                param_name=spec.name,
                                src_rank=my_rank,
                                dst_rank=follower,
                                src_slices=full_slices,
                                dst_slices=full_slices,
                                global_start=my_dst_box[0],
                                shape=dst_local_shape,
                                numel=numel,
                                nbytes=numel * itemsize,
                                dtype=spec.dtype,
                                itemsize=itemsize,
                                is_src_contiguous=True,
                                is_dst_contiguous=True,
                            )
                            stage2_sends_mut.setdefault(follower, []).append(tr2)
                else:
                    # Follower: receive complete local shard from domain leader in Stage 2.
                    numel = _prod(dst_local_shape)
                    if numel > 0:
                        full_slices = tuple(slice(0, s) for s in dst_local_shape)
                        leader = my_dom_group.leader_rank
                        tr2 = SliceTransfer(
                            param_idx=param_idx,
                            param_name=spec.name,
                            src_rank=leader,
                            dst_rank=my_rank,
                            src_slices=full_slices,
                            dst_slices=full_slices,
                            global_start=my_dst_box[0],
                            shape=dst_local_shape,
                            numel=numel,
                            nbytes=numel * itemsize,
                            dtype=spec.dtype,
                            itemsize=itemsize,
                            is_src_contiguous=True,
                            is_dst_contiguous=True,
                        )
                        stage2_recvs_mut.setdefault(leader, []).append(tr2)
            else:
                assigned_src_rep = _assign_source_rep(
                    src_dec.rep_count, dst_dec.rep_count, my_dst_rep, param_idx
                )
                for src_shard in range(src_dec.shard_count):
                    src_box = src_dec.box_of(spec.global_shape, src_shard)
                    src_rank = src_dec.rank_of(src_shard, assigned_src_rep)
                    tr = _make_overlap_transfer(
                        param_idx, spec, itemsize, src_rank, my_rank, src_box, my_dst_box
                    )
                    if tr is None:
                        continue
                    if src_rank != my_rank:
                        stage1_recvs_mut.setdefault(src_rank, []).append(tr)

    def _freeze_peer_map(
        m: Dict[int, List[SliceTransfer]]
    ) -> Dict[int, Tuple[SliceTransfer, ...]]:
        out: Dict[int, Tuple[SliceTransfer, ...]] = {}
        for peer in sorted(m.keys()):
            items = sorted(m[peer], key=lambda t: (t.param_idx, t.global_start))
            out[peer] = tuple(items)
        return out

    self_copies.sort(key=lambda t: (t.param_idx, t.global_start))
    return ReshardPlan(
        my_rank=my_rank,
        p2p_domain_size=p2p_domain_size,
        load_balance=lb_mode,
        specs=spec_tuple,
        expected_src_shapes=expected_src_shapes,
        expected_dst_shapes=expected_dst_shapes,
        self_copies=tuple(self_copies),
        stage1_sends=_freeze_peer_map(stage1_sends_mut),
        stage1_recvs=_freeze_peer_map(stage1_recvs_mut),
        stage2_fanout_sends=_freeze_peer_map(stage2_sends_mut),
        stage2_fanout_recvs=_freeze_peer_map(stage2_recvs_mut),
    )
