from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import pickle
import time
from typing import Any

import numpy as np

from porter._arrays import as_numpy
from porter.adapters import ObjectAdapter
from porter.catalog import ObjectCatalog, ObjectRecord, PreparedScene, ResidencyState
from porter.lineage import LineageRegistry, MergeEvent, TombstoneEvent
from porter.types import (
    ObjectId,
    SchedulePlan,
    nonnegative_integer,
    object_id_sort_key,
    validate_object_id,
)

MapObjectListFactory = Callable[[], Any]
PayloadBlobGetter = Callable[[ObjectId, Any], bytes]


def _default_map_object_list_factory() -> Any:
    try:
        from conceptgraph.slam.slam_classes import MapObjectList
    except ImportError as exc:  # pragma: no cover - exercised in CG environments
        raise ImportError(
            "ConceptGraphs is not importable. Add its repository to PYTHONPATH or "
            "inject map_object_list_factory when constructing the codec."
        ) from exc
    return MapObjectList()


def _config_value(cfg: Any, name: str) -> Any:
    if isinstance(cfg, Mapping):
        try:
            return cfg[name]
        except KeyError as exc:
            raise KeyError(f"ConceptGraphs config is missing {name!r}.") from exc
    try:
        return getattr(cfg, name)
    except AttributeError as exc:
        raise AttributeError(f"ConceptGraphs config is missing {name!r}.") from exc


def _cosine_similarity(first: Any, second: Any) -> float:
    left = np.asarray(as_numpy(first), dtype=np.float64).reshape(-1)
    right = np.asarray(as_numpy(second), dtype=np.float64).reshape(-1)
    if left.shape != right.shape or left.size == 0:
        return float("-inf")
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if not math.isfinite(denominator) or denominator <= 0.0:
        return float("-inf")
    return float(np.dot(left, right) / denominator)


class ConceptGraphObjectCodec:
    """Serialize one complete ConceptGraphs object into an immutable blob.

    The codec delegates object conversion to ``MapObjectList.to_serializable``
    and ``load_serializable`` and then pickles the resulting one-element list.
    Consequently Open3D geometries and Torch tensors follow ConceptGraphs' own
    persistence format.  Blobs must only be loaded from a trusted object store,
    because Python pickle is not a safe untrusted interchange format.
    """

    __slots__ = ("_factory", "_pickle_protocol", "_tensor_device")

    def __init__(
        self,
        *,
        map_object_list_factory: MapObjectListFactory | None = None,
        pickle_protocol: int = 5,
        tensor_device: Any | None = None,
    ) -> None:
        protocol = nonnegative_integer(pickle_protocol, name="pickle_protocol")
        if protocol > pickle.HIGHEST_PROTOCOL:
            raise ValueError(
                f"pickle_protocol {protocol} exceeds this Python's highest "
                f"protocol {pickle.HIGHEST_PROTOCOL}."
            )
        self._factory = (
            _default_map_object_list_factory
            if map_object_list_factory is None
            else map_object_list_factory
        )
        if not callable(self._factory):
            raise TypeError("map_object_list_factory must be callable.")
        self._pickle_protocol = protocol
        self._tensor_device = tensor_device

    @property
    def pickle_protocol(self) -> int:
        return self._pickle_protocol

    @property
    def tensor_device(self) -> Any | None:
        return self._tensor_device

    def new_object_list(self, objects: Iterable[Any] = ()) -> Any:
        result = self._factory()
        append = getattr(result, "append", None)
        if not callable(append):
            raise TypeError(
                "map_object_list_factory must return a mutable list-like object."
            )
        for obj in objects:
            append(obj)
        return result

    def encode(self, obj: Any) -> bytes:
        object_list = self.new_object_list((obj,))
        serialize = getattr(object_list, "to_serializable", None)
        if not callable(serialize):
            raise TypeError("MapObjectList-like value lacks to_serializable().")
        serializable = serialize()
        if len(serializable) != 1:
            raise ValueError("Single-object serialization did not produce one object.")
        return pickle.dumps(serializable, protocol=self._pickle_protocol)

    def decode(self, blob: bytes | bytearray | memoryview) -> Any:
        raw = bytes(blob)
        serializable = pickle.loads(raw)
        if not isinstance(serializable, Sequence) or len(serializable) != 1:
            raise ValueError(
                "ConceptGraphs object blob must contain exactly one object."
            )
        object_list = self.new_object_list()
        load = getattr(object_list, "load_serializable", None)
        if not callable(load):
            raise TypeError("MapObjectList-like value lacks load_serializable().")
        load(serializable)
        if len(object_list) != 1:
            raise ValueError(
                "Single-object deserialization did not produce one object."
            )
        obj = object_list[0]
        if self._tensor_device is not None:
            for key in ("clip_ft", "text_ft"):
                value = obj.get(key) if isinstance(obj, Mapping) else None
                move = getattr(value, "to", None)
                if callable(move):
                    obj[key] = move(self._tensor_device)
        return obj

    def payload_nbytes(self, obj: Any) -> int:
        return len(self.encode(obj))


@dataclass(frozen=True, slots=True)
class CloudObjectVersion:
    """Immutable cloud envelope: a complete object blob plus a small anchor."""

    object_id: ObjectId
    revision: int
    clip_embedding: np.ndarray
    blob: bytes

    def __post_init__(self) -> None:
        object_id = validate_object_id(self.object_id)
        revision = nonnegative_integer(self.revision, name="revision")
        raw = bytes(self.blob)
        if not raw:
            raise ValueError("Cloud object blob must be non-empty.")
        anchor = ObjectRecord(object_id, self.clip_embedding, len(raw)).clip_embedding
        anchor = np.asarray(anchor).copy()
        anchor.setflags(write=False)
        object.__setattr__(self, "object_id", object_id)
        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "clip_embedding", anchor)
        object.__setattr__(self, "blob", raw)

    @property
    def payload_nbytes(self) -> int:
        return len(self.blob)


class ConceptGraphLiveObjectAdapter(ObjectAdapter[ObjectId, Any]):
    """Compile a live CG object, optionally using a store's revision cache."""

    __slots__ = ("_blob_getter", "_clip_key", "_codec")

    def __init__(
        self,
        *,
        codec: ConceptGraphObjectCodec | None = None,
        clip_key: str = "clip_ft",
        payload_blob_getter: PayloadBlobGetter | None = None,
    ) -> None:
        key = str(clip_key).strip()
        if not key:
            raise ValueError("clip_key must be non-empty.")
        self._codec = ConceptGraphObjectCodec() if codec is None else codec
        self._clip_key = key
        self._blob_getter = payload_blob_getter

    def to_record(self, source_key: ObjectId, obj: Any) -> ObjectRecord:
        object_id = validate_object_id(source_key)
        try:
            embedding = obj[self._clip_key]
        except (KeyError, TypeError) as exc:
            raise KeyError(f"ConceptGraphs object lacks {self._clip_key!r}.") from exc
        blob = (
            self._codec.encode(obj)
            if self._blob_getter is None
            else bytes(self._blob_getter(object_id, obj))
        )
        return ObjectRecord(object_id, embedding, len(blob))


class ConceptGraphCloudObjectAdapter(ObjectAdapter[ObjectId, CloudObjectVersion]):
    """Compile a cloud envelope without decoding its large object blob."""

    __slots__ = ()

    def to_record(
        self,
        source_key: ObjectId,
        obj: CloudObjectVersion,
    ) -> ObjectRecord:
        object_id = validate_object_id(source_key)
        if object_id != obj.object_id:
            raise ValueError(
                f"Cloud dictionary key {object_id!r} does not match envelope ID "
                f"{obj.object_id!r}."
            )
        return ObjectRecord(object_id, obj.clip_embedding, obj.payload_nbytes)


@dataclass(frozen=True, slots=True)
class MappingSyncResult:
    object_ids: tuple[ObjectId, ...]
    new_ids: tuple[ObjectId, ...]
    dirty_ids: tuple[ObjectId, ...]
    frame_idx: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_ids": list(self.object_ids),
            "new_ids": list(self.new_ids),
            "dirty_ids": list(self.dirty_ids),
            "frame_idx": self.frame_idx,
        }


@dataclass(frozen=True, slots=True)
class TransferResult:
    push_ids: tuple[ObjectId, ...]
    pull_ids: tuple[ObjectId, ...]
    uploaded_ids: tuple[ObjectId, ...]
    evict_only_ids: tuple[ObjectId, ...]
    logical_push_bytes: int
    logical_pull_bytes: int
    upload_bytes: int
    local_object_count_before: int
    local_object_count_after: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "push_ids": list(self.push_ids),
            "pull_ids": list(self.pull_ids),
            "uploaded_ids": list(self.uploaded_ids),
            "evict_only_ids": list(self.evict_only_ids),
            "logical_push_count": len(self.push_ids),
            "logical_pull_count": len(self.pull_ids),
            "upload_count": len(self.uploaded_ids),
            "evict_only_count": len(self.evict_only_ids),
            "logical_push_bytes": self.logical_push_bytes,
            "logical_pull_bytes": self.logical_pull_bytes,
            "upload_bytes": self.upload_bytes,
            "local_object_count_before": self.local_object_count_before,
            "local_object_count_after": self.local_object_count_after,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass(frozen=True, slots=True)
class TrackedMergeResult:
    objects: Any
    merge_events: tuple[MergeEvent, ...]

    @property
    def absorbed_ids(self) -> tuple[ObjectId, ...]:
        return tuple(event.absorbed_id for event in self.merge_events)


@dataclass(frozen=True, slots=True)
class TrackedFilterResult:
    objects: Any
    removed_ids: tuple[ObjectId, ...]
    tombstone_events: tuple[TombstoneEvent, ...]


class ConceptGraphResidencyStore:
    """Keep live CG objects local and versioned full-object blobs in the cloud.

    ``mapping_objects()`` is the only mapping view and contains local objects
    only.  Stable IDs are held in parallel dictionaries and never inserted into
    ConceptGraphs' object payloads.
    """

    __slots__ = (
        "_cache",
        "_clip_key",
        "_cloud",
        "_codec",
        "_embedding_space",
        "_identity_to_id",
        "_lineage",
        "_local",
        "_next_id",
        "_peak_local_object_count",
        "_peak_local_payload_bytes",
        "_revisions",
    )

    def __init__(
        self,
        *,
        codec: ConceptGraphObjectCodec | None = None,
        initial_objects: Iterable[Any] = (),
        id_start: int = 0,
        clip_key: str = "clip_ft",
        embedding_space: str = "conceptgraphs/clip_ft",
        lineage: LineageRegistry | None = None,
        tensor_device: Any | None = None,
    ) -> None:
        start = nonnegative_integer(id_start, name="id_start")
        key = str(clip_key).strip()
        space = str(embedding_space).strip()
        if not key:
            raise ValueError("clip_key must be non-empty.")
        if not space:
            raise ValueError("embedding_space must be non-empty.")
        if codec is not None and tensor_device is not None:
            raise ValueError(
                "Pass tensor_device to ConceptGraphObjectCodec when providing codec."
            )
        self._codec = (
            ConceptGraphObjectCodec(tensor_device=tensor_device)
            if codec is None
            else codec
        )
        self._clip_key = key
        self._embedding_space = space
        self._lineage = LineageRegistry() if lineage is None else lineage
        self._local: dict[ObjectId, Any] = {}
        self._cloud: dict[ObjectId, CloudObjectVersion] = {}
        self._revisions: dict[ObjectId, int] = {}
        self._cache: dict[ObjectId, tuple[int, bytes]] = {}
        self._identity_to_id: dict[int, ObjectId] = {}
        self._next_id = start
        self._peak_local_object_count = 0
        self._peak_local_payload_bytes = 0
        for obj in initial_objects:
            self.add_local(obj)

    @property
    def codec(self) -> ConceptGraphObjectCodec:
        return self._codec

    @property
    def lineage(self) -> LineageRegistry:
        return self._lineage

    def local_items(self) -> tuple[tuple[ObjectId, Any], ...]:
        return tuple(self._local.items())

    def cloud_items(self) -> tuple[tuple[ObjectId, CloudObjectVersion], ...]:
        return tuple(
            (object_id, self._cloud[object_id])
            for object_id in sorted(self._cloud, key=object_id_sort_key)
        )

    @property
    def local_ids(self) -> tuple[ObjectId, ...]:
        return tuple(self._local)

    @property
    def cloud_ids(self) -> tuple[ObjectId, ...]:
        return tuple(sorted(self._cloud, key=object_id_sort_key))

    def object_id_for_live(self, obj: Any) -> ObjectId:
        try:
            object_id = self._identity_to_id[id(obj)]
        except KeyError as exc:
            raise KeyError("Object is not a live local ConceptGraphs object.") from exc
        if self._local.get(object_id) is not obj:
            raise KeyError("Object identity was reused and is no longer registered.")
        return object_id

    def _allocate_id(self) -> int:
        while self._next_id in self._lineage:
            self._next_id += 1
        object_id = self._next_id
        self._next_id += 1
        self._lineage.register(object_id)
        return object_id

    def add_local(self, obj: Any, *, object_id: ObjectId | None = None) -> ObjectId:
        identity = id(obj)
        existing = self._identity_to_id.get(identity)
        if existing is not None and self._local.get(existing) is obj:
            return existing

        if object_id is None:
            resolved = self._allocate_id()
        else:
            resolved = validate_object_id(object_id)
            if resolved in self._lineage:
                raise ValueError(f"Object ID {resolved!r} has already been used.")
            self._lineage.register(resolved)
            if isinstance(resolved, int) and resolved >= self._next_id:
                self._next_id = resolved + 1

        self._local[resolved] = obj
        self._identity_to_id[identity] = resolved
        self._revisions[resolved] = 0
        self._peak_local_object_count = max(
            self._peak_local_object_count, len(self._local)
        )
        return resolved

    def mapping_objects(self) -> Any:
        """Return a MapObjectList containing local live objects in ID-map order."""

        return self._codec.new_object_list(
            obj for _object_id, obj in self.local_items()
        )

    def sync_mapping(
        self,
        mapped_objects: Sequence[Any],
        *,
        frame_idx: int | None = None,
        dirty_object_ids: Iterable[ObjectId] | None = None,
    ) -> MappingSyncResult:
        """Commit a mapper frame while preserving IDs by Python identity.

        Existing objects missing from ``mapped_objects`` are rejected: periodic
        merge and filtering must go through the tracked methods so lineage is
        never silently lost.  If the mapper cannot report changed rows, passing
        no ``dirty_object_ids`` conservatively invalidates every existing live
        object's serialization cache.
        """

        if frame_idx is not None:
            if isinstance(frame_idx, bool) or not isinstance(frame_idx, int):
                raise TypeError("frame_idx must be an int or None.")
            if frame_idx < 0:
                raise ValueError("frame_idx must be non-negative.")
        mapped_values = tuple(mapped_objects)
        previous_ids = tuple(self._local)
        previous_set = set(previous_ids)
        seen_identities: set[int] = set()
        provisional_ids: list[ObjectId | None] = []
        known_present: set[ObjectId] = set()

        for obj in mapped_values:
            identity = id(obj)
            if identity in seen_identities:
                raise ValueError("mapped_objects contains the same live object twice.")
            seen_identities.add(identity)
            object_id = self._identity_to_id.get(identity)
            if object_id is None or self._local.get(object_id) is not obj:
                provisional_ids.append(None)
            else:
                provisional_ids.append(object_id)
                known_present.add(object_id)

        missing = previous_set - known_present
        if missing:
            ordered = sorted(missing, key=object_id_sort_key)
            raise RuntimeError(
                "Mapper removed local objects without lineage tracking: "
                f"{ordered!r}. Use tracked_periodic_merge() or tracked_filter()."
            )

        if dirty_object_ids is None:
            dirty = tuple(
                object_id for object_id in provisional_ids if object_id is not None
            )
        else:
            dirty = self._canonical_unique(dirty_object_ids)
            unknown_dirty = set(dirty) - known_present
            if unknown_dirty:
                ordered = sorted(unknown_dirty, key=object_id_sort_key)
                raise ValueError(f"Dirty IDs are not local after mapping: {ordered!r}.")

        ordered_ids: list[ObjectId] = []
        new_ids: list[ObjectId] = []
        for obj, object_id in zip(mapped_values, provisional_ids):
            if object_id is None:
                object_id = self.add_local(obj)
                new_ids.append(object_id)
            ordered_ids.append(object_id)
        self._local = {
            object_id: obj for object_id, obj in zip(ordered_ids, mapped_values)
        }
        self._rebuild_identity_index()
        self.mark_dirty(dirty)
        return MappingSyncResult(
            object_ids=tuple(ordered_ids),
            new_ids=tuple(new_ids),
            dirty_ids=tuple(dirty),
            frame_idx=frame_idx,
        )

    def _canonical_unique(self, object_ids: Iterable[ObjectId]) -> tuple[ObjectId, ...]:
        ordered: list[ObjectId] = []
        seen: set[ObjectId] = set()
        for object_id in object_ids:
            canonical = self._lineage.resolve(object_id)
            if self._lineage.is_tombstoned(canonical):
                raise ValueError(f"Object {canonical!r} is tombstoned.")
            if canonical not in seen:
                ordered.append(canonical)
                seen.add(canonical)
        return tuple(ordered)

    def mark_dirty(self, object_ids: Iterable[ObjectId]) -> tuple[ObjectId, ...]:
        canonical_ids = self._canonical_unique(object_ids)
        missing = set(canonical_ids) - set(self._local)
        if missing:
            ordered = sorted(missing, key=object_id_sort_key)
            raise KeyError(f"Cannot mark non-local objects dirty: {ordered!r}.")
        for object_id in canonical_ids:
            self._revisions[object_id] += 1
            self._cache.pop(object_id, None)
        return canonical_ids

    def revision(self, object_id: ObjectId) -> int:
        canonical = self._lineage.resolve(object_id)
        try:
            return self._revisions[canonical]
        except KeyError as exc:
            raise KeyError(f"No live revision for object {canonical!r}.") from exc

    def _current_blob(self, object_id: ObjectId, obj: Any | None = None) -> bytes:
        canonical = self._lineage.resolve(object_id)
        if obj is None:
            try:
                obj = self._local[canonical]
            except KeyError as exc:
                raise KeyError(f"Object {canonical!r} is not local.") from exc
        elif self._local.get(canonical) is not obj:
            raise ValueError(f"Object value does not match local ID {canonical!r}.")
        revision = self._revisions[canonical]
        cached = self._cache.get(canonical)
        if cached is not None and cached[0] == revision:
            return cached[1]
        blob = self._codec.encode(obj)
        self._cache[canonical] = (revision, blob)
        return blob

    def prepare_scene(self) -> PreparedScene:
        started = time.perf_counter()
        records: list[ObjectRecord] = []
        local_adapter = ConceptGraphLiveObjectAdapter(
            codec=self._codec,
            clip_key=self._clip_key,
            payload_blob_getter=self._current_blob,
        )
        cloud_adapter = ConceptGraphCloudObjectAdapter()
        for object_id, obj in self._local.items():
            records.append(local_adapter.to_record(object_id, obj))
        for object_id, envelope in self._cloud.items():
            if object_id not in self._local:
                records.append(cloud_adapter.to_record(object_id, envelope))
        if not records:
            raise ValueError("Cannot prepare an empty ConceptGraphs residency store.")
        catalog = ObjectCatalog.from_records(
            records, embedding_space=self._embedding_space
        )
        remote_ids = frozenset(
            object_id
            for object_id, envelope in self._cloud.items()
            if object_id not in self._local
            or envelope.revision == self._revisions[object_id]
        )
        state = ResidencyState(
            local_ids=frozenset(self._local),
            remote_ids=remote_ids,
        )
        return PreparedScene(
            catalog=catalog,
            state=state,
            preparation_ms=(time.perf_counter() - started) * 1000.0,
        )

    def residency_stats(
        self, *, include_payload_bytes: bool = True
    ) -> dict[str, int | None]:
        if include_payload_bytes:
            local_bytes: int | None = sum(
                len(self._current_blob(object_id, obj))
                for object_id, obj in self._local.items()
            )
            cloud_bytes: int | None = sum(
                item.payload_nbytes for item in self._cloud.values()
            )
        else:
            # Frame-level object-count sampling stays O(1) and never serializes
            # a dirty payload. Exact bytes can be sampled at query/switch points.
            local_bytes = None
            cloud_bytes = None
        self._peak_local_object_count = max(
            self._peak_local_object_count, len(self._local)
        )
        if local_bytes is not None:
            self._peak_local_payload_bytes = max(
                self._peak_local_payload_bytes, local_bytes
            )
        return {
            "local_object_count": len(self._local),
            "local_payload_bytes": local_bytes,
            "cloud_object_count": len(self._cloud),
            "cloud_payload_bytes": cloud_bytes,
            "peak_local_object_count": self._peak_local_object_count,
            "peak_local_payload_bytes": (
                self._peak_local_payload_bytes if include_payload_bytes else None
            ),
        }

    def push(self, object_ids: Iterable[ObjectId]) -> TransferResult:
        return self._transition(push_ids=object_ids, pull_ids=())

    def pull(self, object_ids: Iterable[ObjectId]) -> TransferResult:
        return self._transition(push_ids=(), pull_ids=object_ids)

    def apply_plan(
        self, plan: SchedulePlan, *, frame_idx: int | None = None
    ) -> TransferResult:
        if not isinstance(plan, SchedulePlan):
            raise TypeError("plan must be a SchedulePlan.")
        if not plan.feasible:
            raise ValueError(f"Cannot execute infeasible Porter plan: {plan.reason}")
        if frame_idx is not None:
            if isinstance(frame_idx, bool) or not isinstance(frame_idx, int):
                raise TypeError("frame_idx must be an int or None.")
            if frame_idx < 0:
                raise ValueError("frame_idx must be non-negative.")
        return self._transition(push_ids=plan.push_ids, pull_ids=plan.pull_ids)

    def _transition(
        self,
        *,
        push_ids: Iterable[ObjectId],
        pull_ids: Iterable[ObjectId],
    ) -> TransferResult:
        started = time.perf_counter()
        push = self._canonical_unique(push_ids)
        pull = self._canonical_unique(pull_ids)
        conflicts = set(push) & set(pull)
        if conflicts:
            raise ValueError(
                f"Objects cannot be pushed and pulled together: {conflicts!r}."
            )
        missing_local = set(push) - set(self._local)
        if missing_local:
            raise KeyError(f"Push objects are not local: {missing_local!r}.")
        missing_cloud = set(pull) - set(self._cloud)
        if missing_cloud:
            raise KeyError(f"Pull objects are not in cloud: {missing_cloud!r}.")
        already_local = set(pull) & set(self._local)
        if already_local:
            raise ValueError(f"Pull objects are already local: {already_local!r}.")

        local_before = len(self._local)
        staged_cloud: dict[ObjectId, CloudObjectVersion] = {}
        uploaded: list[ObjectId] = []
        logical_push_bytes = 0
        upload_bytes = 0
        for object_id in push:
            obj = self._local[object_id]
            blob = self._current_blob(object_id, obj)
            logical_push_bytes += len(blob)
            revision = self._revisions[object_id]
            previous = self._cloud.get(object_id)
            if previous is None or previous.revision != revision:
                envelope = CloudObjectVersion(
                    object_id=object_id,
                    revision=revision,
                    clip_embedding=obj[self._clip_key],
                    blob=blob,
                )
                staged_cloud[object_id] = envelope
                uploaded.append(object_id)
                upload_bytes += envelope.payload_nbytes

        staged_local: dict[ObjectId, tuple[Any, CloudObjectVersion]] = {}
        logical_pull_bytes = 0
        for object_id in pull:
            envelope = self._cloud[object_id]
            staged_local[object_id] = (self._codec.decode(envelope.blob), envelope)
            logical_pull_bytes += envelope.payload_nbytes

        self._cloud.update(staged_cloud)
        for object_id in push:
            obj = self._local.pop(object_id)
            self._identity_to_id.pop(id(obj), None)
            self._cache.pop(object_id, None)
        for object_id, (obj, envelope) in staged_local.items():
            self._local[object_id] = obj
            self._identity_to_id[id(obj)] = object_id
            self._revisions[object_id] = envelope.revision
            # This is a reference to the already-accounted cloud blob, not a
            # second simulated local payload. It avoids immediate reserialization.
            self._cache[object_id] = (envelope.revision, envelope.blob)

        self._peak_local_object_count = max(
            self._peak_local_object_count, len(self._local)
        )
        uploaded_set = set(uploaded)
        return TransferResult(
            push_ids=push,
            pull_ids=pull,
            uploaded_ids=tuple(uploaded),
            evict_only_ids=tuple(
                object_id for object_id in push if object_id not in uploaded_set
            ),
            logical_push_bytes=logical_push_bytes,
            logical_pull_bytes=logical_pull_bytes,
            upload_bytes=upload_bytes,
            local_object_count_before=local_before,
            local_object_count_after=len(self._local),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def tracked_periodic_merge(
        self,
        cfg: Any,
        *,
        frame_idx: int | None = None,
        overlap_matrix: Any | None = None,
        compute_overlap_matrix_fn: Callable[[Any, Any], Any] | None = None,
        merge_object_fn: Callable[..., Any] | None = None,
    ) -> TrackedMergeResult:
        """Run CG's periodic merge while preserving survivor/alias lineage."""

        threshold = float(_config_value(cfg, "merge_overlap_thresh"))
        if threshold <= 0.0 or len(self._local) < 2:
            return TrackedMergeResult(self.mapping_objects(), ())
        objects = self.mapping_objects()
        object_ids = list(self._local)
        if overlap_matrix is None:
            if compute_overlap_matrix_fn is None:
                try:
                    from conceptgraph.slam.utils import compute_overlap_matrix
                except ImportError as exc:  # pragma: no cover - CG environment
                    raise ImportError(
                        "ConceptGraphs merge utilities are unavailable."
                    ) from exc
                compute_overlap_matrix_fn = compute_overlap_matrix
            overlap_matrix = compute_overlap_matrix_fn(cfg, objects)
        matrix = np.asarray(overlap_matrix, dtype=np.float64)
        expected = (len(objects), len(objects))
        if matrix.shape != expected:
            raise ValueError(
                f"overlap_matrix must have shape {expected}, got {matrix.shape}."
            )
        if not np.all(np.isfinite(matrix)):
            raise ValueError("overlap_matrix must contain only finite values.")
        if merge_object_fn is None:
            try:
                from conceptgraph.slam.utils import merge_obj2_into_obj1
            except ImportError as exc:  # pragma: no cover - CG environment
                raise ImportError(
                    "ConceptGraphs merge utilities are unavailable."
                ) from exc
            merge_object_fn = merge_obj2_into_obj1

        rows, columns = matrix.nonzero()
        ratios = matrix[rows, columns]
        order = np.argsort(ratios)[::-1]
        kept = np.ones(len(objects), dtype=bool)
        events: list[MergeEvent] = []
        visual_threshold = float(_config_value(cfg, "merge_visual_sim_thresh"))
        text_threshold = float(_config_value(cfg, "merge_text_sim_thresh"))
        for position in order:
            source_index = int(rows[position])
            survivor_index = int(columns[position])
            ratio = float(ratios[position])
            if ratio <= threshold:
                break
            if source_index == survivor_index:
                continue
            # CG's original loop only checked the survivor. Checking both sides
            # prevents an already-absorbed payload from being merged twice and
            # makes every recorded alias correspond to one physical merge.
            if not kept[source_index] or not kept[survivor_index]:
                continue
            source = objects[source_index]
            survivor = objects[survivor_index]
            if (
                _cosine_similarity(source[self._clip_key], survivor[self._clip_key])
                <= visual_threshold
            ):
                continue
            if (
                _cosine_similarity(source["text_ft"], survivor["text_ft"])
                <= text_threshold
            ):
                continue
            merged = merge_object_fn(
                cfg,
                survivor,
                source,
                run_dbscan=True,
            )
            objects[survivor_index] = merged
            kept[source_index] = False
            event = self._apply_merge(
                survivor_id=object_ids[survivor_index],
                absorbed_id=object_ids[source_index],
                merged_obj=merged,
                frame_idx=frame_idx,
            )
            events.append(event)

        self._local = {
            object_ids[index]: objects[index]
            for index in range(len(objects))
            if kept[index]
        }
        self._rebuild_identity_index()
        return TrackedMergeResult(self.mapping_objects(), tuple(events))

    def _apply_merge(
        self,
        *,
        survivor_id: ObjectId,
        absorbed_id: ObjectId,
        merged_obj: Any,
        frame_idx: int | None,
    ) -> MergeEvent:
        survivor = self._lineage.resolve(survivor_id)
        absorbed = self._lineage.resolve(absorbed_id)
        if survivor not in self._local or absorbed not in self._local:
            raise RuntimeError("Tracked merge inputs must both be local live objects.")
        event = self._lineage.merge(survivor, absorbed, frame_idx=frame_idx)
        revision = max(self._revisions[survivor], self._revisions[absorbed]) + 1
        self._local[survivor] = merged_obj
        self._local.pop(absorbed)
        self._revisions[survivor] = revision
        self._revisions.pop(absorbed, None)
        self._cache.pop(survivor, None)
        self._cache.pop(absorbed, None)
        # An absorbed cloud envelope is no longer a schedulable payload. The
        # survivor's envelope, if any, remains as a stale revision and will be
        # refreshed automatically before the next eviction.
        self._cloud.pop(absorbed, None)
        return event

    def tracked_filter(
        self,
        cfg: Any | None = None,
        *,
        frame_idx: int | None = None,
        keep_predicate: Callable[[Any], bool] | None = None,
        reason: str = "conceptgraphs_filter",
    ) -> TrackedFilterResult:
        """Filter local objects and record removals as tombstones, not merges."""

        if keep_predicate is None:
            if cfg is None:
                raise ValueError("cfg is required when keep_predicate is not provided.")
            min_points = int(_config_value(cfg, "obj_min_points"))
            min_detections = int(_config_value(cfg, "obj_min_detections"))

            def keep_predicate(obj: Any) -> bool:
                return (
                    len(obj["pcd"].points) >= min_points
                    and int(obj["num_detections"]) >= min_detections
                )

        kept: dict[ObjectId, Any] = {}
        removed: list[ObjectId] = []
        events: list[TombstoneEvent] = []
        for object_id, obj in self._local.items():
            if bool(keep_predicate(obj)):
                kept[object_id] = obj
                continue
            removed.append(object_id)
            events.append(
                self._lineage.tombstone(object_id, reason=reason, frame_idx=frame_idx)
            )
            self._cloud.pop(object_id, None)
            self._cache.pop(object_id, None)
            self._revisions.pop(object_id, None)
        self._local = kept
        self._rebuild_identity_index()
        return TrackedFilterResult(
            objects=self.mapping_objects(),
            removed_ids=tuple(removed),
            tombstone_events=tuple(events),
        )

    def _rebuild_identity_index(self) -> None:
        self._identity_to_id = {
            id(obj): object_id for object_id, obj in self._local.items()
        }


__all__ = [
    "CloudObjectVersion",
    "ConceptGraphCloudObjectAdapter",
    "ConceptGraphLiveObjectAdapter",
    "ConceptGraphObjectCodec",
    "ConceptGraphResidencyStore",
    "MappingSyncResult",
    "TrackedFilterResult",
    "TrackedMergeResult",
    "TransferResult",
]
