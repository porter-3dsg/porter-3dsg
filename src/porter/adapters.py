from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import operator
import time
from typing import Any, Callable, Protocol, TypeVar, runtime_checkable

import numpy as np

from ._arrays import as_numpy
from .catalog import ObjectCatalog, ObjectRecord, PreparedScene, ResidencyState
from .types import ObjectId, nonnegative_integer, object_id_sort_key


ObjectT = TypeVar("ObjectT")
SourceKeyT = TypeVar("SourceKeyT")
PathPart = str | int
FieldPath = PathPart | tuple[PathPart, ...]


@runtime_checkable
class ObjectAdapter(Protocol[SourceKeyT, ObjectT]):
    """Convert one arbitrary mapper object into Porter's lightweight record."""

    def to_record(self, source_key: SourceKeyT, obj: ObjectT) -> ObjectRecord: ...


@dataclass(frozen=True, slots=True)
class CallbackObjectAdapter:
    """Adapter for arbitrary Python objects using caller-provided accessors."""

    embedding_getter: Callable[[Any, Any], Any]
    payload_nbytes_getter: Callable[[Any, Any], int]
    id_getter: Callable[[Any, Any], ObjectId] = lambda key, _obj: key

    def to_record(self, source_key: Any, obj: Any) -> ObjectRecord:
        return ObjectRecord(
            object_id=self.id_getter(source_key, obj),
            clip_embedding=self.embedding_getter(source_key, obj),
            payload_nbytes=self.payload_nbytes_getter(source_key, obj),
        )


def _normalise_path(path: FieldPath, *, name: str) -> tuple[PathPart, ...]:
    values = path if isinstance(path, tuple) else (path,)
    if not values:
        raise ValueError(f"{name} cannot be empty.")
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (str, int)):
            raise TypeError(f"{name} entries must be str or int.")
        if isinstance(item, str) and not item:
            raise ValueError(f"{name} contains an empty key.")
    return tuple(values)


def _resolve_path(value: Any, path: tuple[PathPart, ...]) -> Any:
    current = value
    traversed: list[PathPart] = []
    for part in path:
        traversed.append(part)
        try:
            if isinstance(current, Mapping):
                current = current[part]
            elif isinstance(part, int) and isinstance(current, Sequence) and not isinstance(
                current, (str, bytes, bytearray)
            ):
                current = current[part]
            elif isinstance(part, str):
                current = getattr(current, part)
            else:
                raise TypeError
        except (KeyError, IndexError, AttributeError, TypeError) as exc:
            raise KeyError(f"Cannot resolve object field path {tuple(traversed)!r}.") from exc
    return current


def payload_nbytes(value: Any) -> int:
    """Count common payload containers without using shallow ``sys.getsizeof``.

    Unsupported custom objects fail loudly. Callers can always provide their own
    size function through :class:`CallbackObjectAdapter` or ``payload_sizer``.
    Shared buffers are counted once within this call.
    """

    visited: set[int] = set()

    def measure(item: Any) -> int:
        if item is None:
            return 0
        if isinstance(item, (bool, int, float, complex, np.generic)):
            return int(np.asarray(item).nbytes)
        if isinstance(item, str):
            return len(item.encode("utf-8"))
        if isinstance(item, (bytes, bytearray)):
            return len(item)
        if isinstance(item, memoryview):
            return int(item.nbytes)

        identity = id(item)
        if identity in visited:
            return 0
        visited.add(identity)

        if isinstance(item, np.ndarray):
            return int(item.nbytes)
        nbytes = getattr(item, "nbytes", None)
        if nbytes is not None and not callable(nbytes):
            try:
                return operator.index(nbytes)
            except TypeError:
                pass
        nelement = getattr(item, "nelement", None)
        element_size = getattr(item, "element_size", None)
        if callable(nelement) and callable(element_size):
            return int(nelement()) * int(element_size())
        if isinstance(item, Mapping):
            return sum(measure(key) + measure(child) for key, child in item.items())
        if isinstance(item, Sequence):
            return sum(measure(child) for child in item)
        raise TypeError(
            f"Cannot determine payload bytes for {type(item).__name__}; "
            "provide a custom payload_nbytes_getter."
        )

    result = measure(value)
    if result < 0:
        raise ValueError("Payload byte count cannot be negative.")
    return int(result)


class DictObjectAdapter:
    """Convenience adapter for mapping/nested-field based object formats."""

    __slots__ = (
        "_clip_path",
        "_id_path",
        "_payload_nbytes_path",
        "_payload_paths",
        "_payload_sizer",
    )

    def __init__(
        self,
        *,
        clip_key: FieldPath,
        id_key: FieldPath | None = None,
        payload_nbytes_key: FieldPath | None = None,
        payload_keys: Sequence[FieldPath] | None = None,
        payload_sizer: Callable[[Any], int] = payload_nbytes,
    ) -> None:
        if (payload_nbytes_key is None) == (payload_keys is None):
            raise ValueError(
                "Provide exactly one of payload_nbytes_key or payload_keys."
            )
        paths = None
        if payload_keys is not None:
            paths = tuple(
                _normalise_path(path, name="payload_keys") for path in payload_keys
            )
            if not paths:
                raise ValueError("payload_keys must contain at least one field path.")
        self._clip_path = _normalise_path(clip_key, name="clip_key")
        self._id_path = None if id_key is None else _normalise_path(id_key, name="id_key")
        self._payload_nbytes_path = (
            None
            if payload_nbytes_key is None
            else _normalise_path(payload_nbytes_key, name="payload_nbytes_key")
        )
        self._payload_paths = paths
        self._payload_sizer = payload_sizer

    def to_record(self, source_key: Any, obj: Any) -> ObjectRecord:
        object_id = (
            source_key if self._id_path is None else _resolve_path(obj, self._id_path)
        )
        embedding = _resolve_path(obj, self._clip_path)
        if self._payload_nbytes_path is not None:
            size = _resolve_path(obj, self._payload_nbytes_path)
        else:
            assert self._payload_paths is not None
            size = sum(
                nonnegative_integer(
                    self._payload_sizer(_resolve_path(obj, path)),
                    name="payload_sizer result",
                )
                for path in self._payload_paths
            )
        return ObjectRecord(object_id, embedding, size)


def _normalised_feature(record: ObjectRecord) -> np.ndarray:
    feature = np.asarray(as_numpy(record.clip_embedding), dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(feature))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"Object {record.object_id!r} has a zero CLIP embedding.")
    return feature / norm


def _merge_record(
    existing: ObjectRecord,
    incoming: ObjectRecord,
) -> ObjectRecord:
    if existing.payload_nbytes != incoming.payload_nbytes:
        raise ValueError(
            f"Local/remote payload byte mismatch for object {existing.object_id!r}: "
            f"{existing.payload_nbytes} != {incoming.payload_nbytes}."
        )
    first = _normalised_feature(existing)
    second = _normalised_feature(incoming)
    if first.shape != second.shape or not np.allclose(first, second, rtol=1e-5, atol=1e-6):
        raise ValueError(
            f"Local/remote CLIP embedding mismatch for object {existing.object_id!r}."
        )
    return existing


def prepare_objects(
    *,
    local_objects: Mapping[Any, Any],
    cloud_objects: Mapping[Any, Any],
    adapter: ObjectAdapter[Any, Any],
    embedding_space: str,
    cloud_adapter: ObjectAdapter[Any, Any] | None = None,
) -> PreparedScene:
    """Compile arbitrary mapper dictionaries without retaining their Payloads."""

    started = time.perf_counter()
    if not isinstance(local_objects, Mapping) or not isinstance(cloud_objects, Mapping):
        raise TypeError("local_objects and cloud_objects must be mappings.")
    remote_adapter = adapter if cloud_adapter is None else cloud_adapter
    records: dict[ObjectId, ObjectRecord] = {}
    local_ids: set[ObjectId] = set()
    remote_ids: set[ObjectId] = set()

    for source_key, obj in local_objects.items():
        record = adapter.to_record(source_key, obj)
        if record.object_id in local_ids:
            raise ValueError(
                f"Adapter produced duplicate local object ID {record.object_id!r}."
            )
        records[record.object_id] = record
        local_ids.add(record.object_id)
    for source_key, obj in cloud_objects.items():
        record = remote_adapter.to_record(source_key, obj)
        if record.object_id in remote_ids:
            raise ValueError(
                f"Adapter produced duplicate cloud object ID {record.object_id!r}."
            )
        if record.object_id in local_ids:
            records[record.object_id] = _merge_record(records[record.object_id], record)
        else:
            records[record.object_id] = record
        remote_ids.add(record.object_id)

    if not records:
        raise ValueError("At least one local or cloud object is required.")
    ordered_records = [records[key] for key in sorted(records, key=object_id_sort_key)]
    catalog = ObjectCatalog.from_records(ordered_records, embedding_space=embedding_space)
    state = ResidencyState(frozenset(local_ids), frozenset(remote_ids))
    state.validate(catalog)
    return PreparedScene(
        catalog=catalog,
        state=state,
        preparation_ms=(time.perf_counter() - started) * 1000.0,
    )
