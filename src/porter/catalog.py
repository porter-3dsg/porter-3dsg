from __future__ import annotations

from dataclasses import dataclass
import hashlib
from types import MappingProxyType
from typing import Any, Iterable, Mapping

import numpy as np

from ._arrays import as_numpy
from .types import ObjectId, nonnegative_integer, object_id_sort_key, validate_object_id


@dataclass(frozen=True, slots=True)
class ObjectRecord:
    """The complete object-level input needed by Porter; no Payload is retained."""

    object_id: ObjectId
    clip_embedding: Any
    payload_nbytes: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "object_id", validate_object_id(self.object_id))
        object.__setattr__(
            self,
            "payload_nbytes",
            nonnegative_integer(self.payload_nbytes, name="payload_nbytes"),
        )
        feature = as_numpy(self.clip_embedding)
        if feature.ndim == 0:
            raise ValueError("clip_embedding must contain a feature vector.")
        feature = feature.reshape(-1)
        if (
            feature.size == 0
            or not np.issubdtype(feature.dtype, np.number)
            or np.issubdtype(feature.dtype, np.complexfloating)
        ):
            raise ValueError("clip_embedding must be a non-empty real numeric vector.")
        if not np.all(np.isfinite(feature)):
            raise ValueError("clip_embedding must contain only finite values.")
        object.__setattr__(self, "clip_embedding", feature)


class ObjectCatalog:
    """Immutable columnar catalog compiled once and reused across task switches."""

    __slots__ = (
        "_catalog_id",
        "_embedding_space",
        "_object_ids",
        "_embeddings",
        "_payload_nbytes",
        "_id_to_row",
    )

    def __init__(
        self,
        *,
        object_ids: tuple[ObjectId, ...],
        embeddings: np.ndarray,
        payload_nbytes: np.ndarray,
        embedding_space: str,
    ) -> None:
        space = str(embedding_space).strip()
        if not space:
            raise ValueError("embedding_space must be a non-empty stable descriptor.")
        input_ids = tuple(validate_object_id(value) for value in object_ids)
        if not input_ids:
            raise ValueError("ObjectCatalog cannot be empty.")
        if len(set(input_ids)) != len(input_ids):
            raise ValueError("ObjectCatalog object IDs must be unique.")
        canonical_order = sorted(
            range(len(input_ids)),
            key=lambda row: object_id_sort_key(input_ids[row]),
        )
        ids = tuple(input_ids[row] for row in canonical_order)

        features = np.asarray(as_numpy(embeddings), dtype=np.float32)
        sizes = np.asarray(payload_nbytes)
        if features.ndim != 2 or features.shape[0] != len(ids) or features.shape[1] == 0:
            raise ValueError("embeddings must have shape [objects, nonzero_feature_dim].")
        if sizes.shape != (len(ids),):
            raise ValueError("payload_nbytes must have one entry per object.")
        # The low-level columnar constructor is public, so it must provide the
        # same canonical-ID tie order as ``from_records`` and every Adapter.
        features = features[canonical_order]
        sizes = sizes[canonical_order]
        if not np.all(np.isfinite(features)):
            raise ValueError("Object embeddings must be finite.")
        norms = np.linalg.norm(features.astype(np.float64), axis=1, keepdims=True)
        if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
            raise ValueError("Every object embedding must have nonzero finite norm.")
        features = np.ascontiguousarray(features / norms.astype(np.float32), dtype=np.float32)

        checked_sizes = np.asarray(
            [nonnegative_integer(value, name="payload_nbytes") for value in sizes.tolist()],
            dtype=np.int64,
        )
        features.setflags(write=False)
        checked_sizes.setflags(write=False)

        digest = hashlib.sha256()
        digest.update(space.encode("utf-8"))
        for object_id in ids:
            digest.update(type(object_id).__name__.encode("ascii"))
            digest.update(repr(object_id).encode("utf-8"))
            digest.update(b"\0")
        digest.update(memoryview(features.view(np.uint8).reshape(-1)))
        digest.update(memoryview(checked_sizes.view(np.uint8).reshape(-1)))

        self._catalog_id = f"sha256:{digest.hexdigest()}"
        self._embedding_space = space
        self._object_ids = ids
        self._embeddings = features
        self._payload_nbytes = checked_sizes
        self._id_to_row = MappingProxyType({object_id: row for row, object_id in enumerate(ids)})

    @classmethod
    def from_records(
        cls,
        records: Iterable[ObjectRecord],
        *,
        embedding_space: str,
    ) -> "ObjectCatalog":
        values = list(records)
        if not values:
            raise ValueError("At least one ObjectRecord is required.")
        values.sort(key=lambda item: object_id_sort_key(item.object_id))
        ids = tuple(item.object_id for item in values)
        if len(set(ids)) != len(ids):
            raise ValueError("ObjectRecord IDs must be unique.")
        dimensions = {int(as_numpy(item.clip_embedding).size) for item in values}
        if len(dimensions) != 1:
            raise ValueError(f"Object embedding dimensions are inconsistent: {sorted(dimensions)}")
        features = np.stack(
            [
                np.asarray(as_numpy(item.clip_embedding), dtype=np.float32).reshape(-1)
                for item in values
            ],
            axis=0,
        )
        sizes = np.asarray([item.payload_nbytes for item in values], dtype=np.int64)
        return cls(
            object_ids=ids,
            embeddings=features,
            payload_nbytes=sizes,
            embedding_space=embedding_space,
        )

    def __len__(self) -> int:
        return len(self._object_ids)

    @property
    def catalog_id(self) -> str:
        return self._catalog_id

    @property
    def embedding_space(self) -> str:
        return self._embedding_space

    @property
    def object_ids(self) -> tuple[ObjectId, ...]:
        return self._object_ids

    @property
    def embeddings(self) -> np.ndarray:
        return self._embeddings

    @property
    def payload_nbytes(self) -> np.ndarray:
        return self._payload_nbytes

    @property
    def feature_dim(self) -> int:
        return int(self._embeddings.shape[1])

    @property
    def total_payload_nbytes(self) -> int:
        # Python's integer sum avoids int64 wraparound for unusually large
        # catalogs while keeping this cold-path property simple.
        return sum(int(value) for value in self._payload_nbytes)

    @property
    def id_to_row(self) -> Mapping[ObjectId, int]:
        return self._id_to_row

    def rows_for(self, object_ids: Iterable[ObjectId]) -> np.ndarray:
        rows: list[int] = []
        for object_id in object_ids:
            resolved = validate_object_id(object_id)
            try:
                rows.append(self._id_to_row[resolved])
            except KeyError as exc:
                raise KeyError(f"Unknown object ID: {resolved!r}") from exc
        return np.asarray(rows, dtype=np.int64)


@dataclass(frozen=True, slots=True)
class ResidencyState:
    """Payload availability flags; local and remote IDs may overlap."""

    local_ids: frozenset[ObjectId]
    remote_ids: frozenset[ObjectId]

    def __post_init__(self) -> None:
        local = frozenset(validate_object_id(value, name="local object ID") for value in self.local_ids)
        remote = frozenset(validate_object_id(value, name="remote object ID") for value in self.remote_ids)
        object.__setattr__(self, "local_ids", local)
        object.__setattr__(self, "remote_ids", remote)

    def validate(self, catalog: ObjectCatalog) -> None:
        universe = set(catalog.object_ids)
        unknown = (set(self.local_ids) | set(self.remote_ids)) - universe
        if unknown:
            ordered = sorted(unknown, key=object_id_sort_key)
            raise ValueError(f"ResidencyState contains unknown object IDs: {ordered!r}.")
        unavailable = universe - (set(self.local_ids) | set(self.remote_ids))
        if unavailable:
            ordered = sorted(unavailable, key=object_id_sort_key)
            raise ValueError(
                "Every catalog payload must be available locally or remotely; missing "
                f"{ordered!r}."
            )

    def masks(self, catalog: ObjectCatalog) -> tuple[np.ndarray, np.ndarray]:
        self.validate(catalog)
        local = np.fromiter(
            (object_id in self.local_ids for object_id in catalog.object_ids),
            dtype=bool,
            count=len(catalog),
        )
        remote = np.fromiter(
            (object_id in self.remote_ids for object_id in catalog.object_ids),
            dtype=bool,
            count=len(catalog),
        )
        return local, remote


@dataclass(frozen=True, slots=True)
class PreparedScene:
    catalog: ObjectCatalog
    state: ResidencyState
    preparation_ms: float = 0.0

    def __post_init__(self) -> None:
        self.state.validate(self.catalog)
        elapsed = float(self.preparation_ms)
        if not np.isfinite(elapsed) or elapsed < 0.0:
            raise ValueError("preparation_ms must be finite and non-negative.")
        object.__setattr__(self, "preparation_ms", elapsed)
