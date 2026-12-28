"""Lossless compact storage for replay-buffer observations.

Observations are packed into owned compact storage as:
- a bitmask of cells whose IEEE-754 bits are exactly ``+1.0``
- compact ``(index, float32)`` pairs for every other non-``+0.0`` cell
- a dense contiguous float32 fallback when packing would not shrink the payload

``+0.0`` is omitted. ``-0.0``, fractional values, ``KNOWN_EMPTY`` decay, NaN,
and infinities keep their original float32 bits. Unpacking rebuilds a new
contiguous float32 array; it never returns a view of live observation caches.
"""

from __future__ import annotations

import threading
from collections import UserDict
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch

_POS_ZERO_BITS = np.uint32(0x00000000)
_POS_ONE_BITS = np.uint32(0x3F800000)
_UINT16_INDEX_LIMIT = 65_535
_OBS_KEYS = frozenset({"state", "next_state"})
_WORKSPACE = threading.local()
# Conservative CPython/NumPy object overhead used only for the layout decision.
_PACKED_OBJECT_OVERHEAD = 96
_ARRAY_OBJECT_OVERHEAD = 128
_EMPTY_ONES_MASK = np.empty(0, dtype=np.uint8)
_EMPTY_UINT16_INDICES = np.empty(0, dtype=np.uint16)
_EMPTY_UINT32_INDICES = np.empty(0, dtype=np.uint32)
_EMPTY_SPARSE_VALUES = np.empty(0, dtype=np.float32)


class _PackWorkspace:
    """Reusable scratch buffers so packing does not allocate masks every call."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.is_one = np.empty(count, dtype=bool)
        self.is_pos_zero = np.empty(count, dtype=bool)
        self.sparse_mask = np.empty(count, dtype=bool)


def _workspace(count: int) -> _PackWorkspace:
    workspace = getattr(_WORKSPACE, "buffers", None)
    if workspace is None or workspace.count != count:
        workspace = _PackWorkspace(count)
        _WORKSPACE.buffers = workspace
    return workspace


class PackedObservation:
    """Owned compact (or dense-fallback) snapshot of one observation."""

    __slots__ = ("dense", "dtype", "ones_mask", "shape", "sparse_indices", "sparse_values")

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        dtype: np.dtype,
        ones_mask: np.ndarray,
        sparse_indices: np.ndarray,
        sparse_values: np.ndarray,
        dense: np.ndarray | None,
    ) -> None:
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self.ones_mask = ones_mask
        self.sparse_indices = sparse_indices
        self.sparse_values = sparse_values
        self.dense = dense

    @property
    def nbytes(self) -> int:
        """Return payload bytes owned by this packed observation."""
        if self.dense is not None:
            return int(self.dense.nbytes)
        return int(self.ones_mask.nbytes + self.sparse_indices.nbytes + self.sparse_values.nbytes)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        unpacked = unpack_observation(self)
        if dtype is None:
            return unpacked
        return unpacked.astype(dtype, copy=False)


class UnpackingExperience(UserDict):
    """Replay entry that stores packed observations and unpacks them on read.

    Direct ``buffer[i]["state"]`` / ``["next_state"]`` access therefore still
    returns contiguous float32 arrays, matching the historical contract used by
    checkpoints, transfer slices, Tianshou training, and tests. ``UserDict`` is
    used instead of ``dict`` so ``dict(entry)`` and ``{**entry}`` also unpack.
    """

    def __getitem__(self, key: Any) -> Any:
        value = super().__getitem__(key)
        if key in _OBS_KEYS:
            return unpack_observation(value)
        return value

    def get(self, key: Any, default: Any = None) -> Any:
        if key in self:
            return self[key]
        return default

    def items(self):
        for key, value in self.data.items():
            if key in _OBS_KEYS:
                yield key, unpack_observation(value)
            else:
                yield key, value

    def values(self):
        for key in self:
            yield self[key]

    def copy(self) -> dict[str, Any]:
        return {key: value for key, value in self.items()}


def copy_observation(value: np.ndarray | torch.Tensor | Any) -> np.ndarray:
    """Return an owned contiguous float32 snapshot of an observation."""
    if torch.is_tensor(value):
        value = value.detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.array(value, dtype=np.float32, copy=True, order="C")


def _float32_source(value: np.ndarray | torch.Tensor | Any) -> np.ndarray:
    """Return a contiguous float32 view or copy suitable for packing.

    The returned array may alias ``value``. Callers must copy any bytes they
    keep; packed storage never retains this source array.
    """
    if torch.is_tensor(value):
        value = value.detach().to(device="cpu", dtype=torch.float32).numpy()
    array = np.asarray(value, dtype=np.float32)
    if array.dtype != np.float32 or not array.flags["C_CONTIGUOUS"]:
        return np.array(array, dtype=np.float32, copy=True, order="C")
    return array


def packed_nbytes(packed: PackedObservation) -> int:
    """Return payload bytes owned by ``packed``."""
    return packed.nbytes


def observations_bit_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Return whether two float32 observations have identical IEEE-754 bits."""
    if left.shape != right.shape:
        return False
    left_bits = np.ascontiguousarray(left, dtype=np.float32).view(np.uint32)
    right_bits = np.ascontiguousarray(right, dtype=np.float32).view(np.uint32)
    return bool(np.array_equal(left_bits, right_bits))


def packed_observations_bit_equal(left: PackedObservation, right: PackedObservation) -> bool:
    """Return whether two packed snapshots decode to identical float32 bits."""
    if left is right:
        return True
    if left.shape != right.shape:
        return False
    if left.dense is not None and right.dense is not None:
        return observations_bit_equal(left.dense, right.dense)
    if left.dense is None and right.dense is None:
        if not np.array_equal(left.ones_mask, right.ones_mask):
            return False
        if not np.array_equal(left.sparse_indices, right.sparse_indices):
            return False
        return observations_bit_equal(left.sparse_values, right.sparse_values)
    return observations_bit_equal(unpack_observation(left), unpack_observation(right))


def _retained_dense_bytes(payload_bytes: int) -> int:
    """Estimate retained memory for a dense fallback snapshot."""
    return int(payload_bytes) + _PACKED_OBJECT_OVERHEAD + _ARRAY_OBJECT_OVERHEAD


def _retained_packed_bytes(payload_bytes: int) -> int:
    """Estimate retained memory for a compact packed snapshot."""
    return int(payload_bytes) + _PACKED_OBJECT_OVERHEAD + (3 * _ARRAY_OBJECT_OVERHEAD)


def _dense_fallback(source: np.ndarray, shape: tuple[int, ...], index_dtype: np.dtype) -> PackedObservation:
    """Store an owned dense snapshot without allocating unused packed arrays."""
    empty_indices = _EMPTY_UINT16_INDICES if index_dtype == np.uint16 else _EMPTY_UINT32_INDICES
    return PackedObservation(
        shape=shape,
        dtype=np.dtype(np.float32),
        ones_mask=_EMPTY_ONES_MASK,
        sparse_indices=empty_indices,
        sparse_values=_EMPTY_SPARSE_VALUES,
        dense=copy_observation(source),
    )


def pack_observation(value: np.ndarray | torch.Tensor | Any | PackedObservation) -> PackedObservation:
    """Pack an observation into an owned compact representation."""
    if isinstance(value, PackedObservation):
        return value

    source = _float32_source(value)
    shape = tuple(int(dim) for dim in source.shape)
    flat = source.reshape(-1)
    count = int(flat.size)
    bits = flat.view(np.uint32)
    workspace = _workspace(count)
    np.equal(bits, _POS_ONE_BITS, out=workspace.is_one)
    np.equal(bits, _POS_ZERO_BITS, out=workspace.is_pos_zero)
    np.logical_or(workspace.is_one, workspace.is_pos_zero, out=workspace.sparse_mask)
    np.logical_not(workspace.sparse_mask, out=workspace.sparse_mask)

    index_dtype = np.dtype(np.uint16 if count <= _UINT16_INDEX_LIMIT else np.uint32)
    sparse_count = int(np.count_nonzero(workspace.sparse_mask))
    packed_payload = ((count + 7) // 8) + (sparse_count * int(index_dtype.itemsize)) + (sparse_count * 4)
    if _retained_packed_bytes(packed_payload) >= _retained_dense_bytes(int(source.nbytes)):
        return _dense_fallback(source, shape, index_dtype)

    ones_mask = np.packbits(workspace.is_one)
    sparse_indices = np.flatnonzero(workspace.sparse_mask).astype(index_dtype, copy=True)
    sparse_values = np.array(flat[workspace.sparse_mask], dtype=np.float32, copy=True)
    return PackedObservation(
        shape=shape,
        dtype=np.dtype(np.float32),
        ones_mask=ones_mask,
        sparse_indices=sparse_indices,
        sparse_values=sparse_values,
        dense=None,
    )


def unpack_observation(packed: PackedObservation | np.ndarray) -> np.ndarray:
    """Rebuild a contiguous owned float32 observation from packed storage."""
    if isinstance(packed, np.ndarray):
        return copy_observation(packed)

    if packed.dense is not None:
        return np.array(packed.dense, dtype=np.float32, copy=True, order="C")

    out = np.empty(packed.shape, dtype=np.float32)
    unpack_observation_into(packed, out)
    return out


def unpack_observation_into(packed: PackedObservation, dest: np.ndarray) -> None:
    """Write an unpacked observation into ``dest`` without per-cell Python loops."""
    if packed.dense is not None:
        dest[...] = packed.dense
        return

    dest.fill(np.float32(0.0))
    flat = dest.reshape(-1)
    count = int(flat.size)
    ones = np.unpackbits(packed.ones_mask, count=count).astype(bool, copy=False)
    flat[ones] = np.float32(1.0)
    if packed.sparse_indices.size:
        flat[packed.sparse_indices.astype(np.intp, copy=False)] = packed.sparse_values


def unpack_observation_batch(packed_observations: Iterable[PackedObservation]) -> np.ndarray:
    """Unpack a batch of observations into a contiguous float32 array."""
    packed_list = list(packed_observations)
    if not packed_list:
        raise ValueError("packed_observations must be non-empty")
    first = packed_list[0]
    batch = np.empty((len(packed_list), *first.shape), dtype=np.float32)
    for index, packed in enumerate(packed_list):
        # ``batch[index]`` is a NumPy scalar when ``shape == ()``. Slice first so
        # zero-dimensional observations stay writable array views.
        unpack_observation_into(packed, batch[index : index + 1].reshape(packed.shape))
    return batch


def stored_observation(entry: dict | UnpackingExperience, key: str) -> PackedObservation:
    """Return the packed observation stored under ``key`` without unpacking."""
    if isinstance(entry, UnpackingExperience):
        return entry.data[key]
    return dict.__getitem__(entry, key)
