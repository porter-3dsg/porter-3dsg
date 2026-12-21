from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .types import ObjectId, object_id_sort_key, validate_object_id


@dataclass(frozen=True, slots=True)
class MergeEvent:
    """One canonical-object merge recorded outside the mapper payload."""

    sequence: int
    survivor_id: ObjectId
    absorbed_id: ObjectId
    frame_idx: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "survivor_id": self.survivor_id,
            "absorbed_id": self.absorbed_id,
            "frame_idx": self.frame_idx,
        }


@dataclass(frozen=True, slots=True)
class TombstoneEvent:
    """A canonical object removed without being merged into another object."""

    sequence: int
    object_id: ObjectId
    reason: str
    frame_idx: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "object_id": self.object_id,
            "reason": self.reason,
            "frame_idx": self.frame_idx,
        }


def _optional_frame_idx(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("frame_idx must be an int or None.")
    if value < 0:
        raise ValueError("frame_idx must be non-negative.")
    return value


class LineageRegistry:
    """Track stable IDs while a mapper merges and filters live objects.

    IDs never live inside the mapper's object dictionary. A merge attaches the
    absorbed canonical root to the survivor's canonical root, so both branches
    and chains resolve in effectively constant amortized time.
    """

    __slots__ = (
        "_parent",
        "_merge_events",
        "_tombstones",
        "_tombstone_events",
        "_sequence",
    )

    def __init__(self, object_ids: Iterable[ObjectId] = ()) -> None:
        self._parent: dict[ObjectId, ObjectId] = {}
        self._merge_events: list[MergeEvent] = []
        self._tombstones: set[ObjectId] = set()
        self._tombstone_events: list[TombstoneEvent] = []
        self._sequence = 0
        for object_id in object_ids:
            self.register(object_id)

    def __contains__(self, object_id: object) -> bool:
        try:
            resolved = validate_object_id(object_id)
        except (TypeError, ValueError):
            return False
        return resolved in self._parent

    def __len__(self) -> int:
        return len(self._parent)

    @property
    def merge_events(self) -> tuple[MergeEvent, ...]:
        return tuple(self._merge_events)

    @property
    def tombstone_events(self) -> tuple[TombstoneEvent, ...]:
        return tuple(self._tombstone_events)

    def register(self, object_id: ObjectId) -> ObjectId:
        resolved = validate_object_id(object_id)
        self._parent.setdefault(resolved, resolved)
        return resolved

    def resolve(self, object_id: ObjectId) -> ObjectId:
        resolved = validate_object_id(object_id)
        if resolved not in self._parent:
            raise KeyError(f"Unknown lineage object ID: {resolved!r}")

        root = resolved
        while self._parent[root] != root:
            root = self._parent[root]

        current = resolved
        while self._parent[current] != current:
            parent = self._parent[current]
            self._parent[current] = root
            current = parent
        return root

    def merge(
        self,
        survivor_id: ObjectId,
        absorbed_id: ObjectId,
        *,
        frame_idx: int | None = None,
    ) -> MergeEvent:
        survivor = self.resolve(survivor_id)
        absorbed = self.resolve(absorbed_id)
        frame = _optional_frame_idx(frame_idx)
        if survivor == absorbed:
            raise ValueError(
                f"Cannot merge object {absorbed_id!r}; both IDs already resolve to "
                f"{survivor!r}."
            )
        if survivor in self._tombstones:
            raise ValueError(
                f"Cannot use tombstoned object {survivor!r} as a survivor."
            )
        if absorbed in self._tombstones:
            raise ValueError(f"Cannot merge tombstoned object {absorbed!r}.")

        self._parent[absorbed] = survivor
        event = MergeEvent(
            sequence=self._sequence,
            survivor_id=survivor,
            absorbed_id=absorbed,
            frame_idx=frame,
        )
        self._sequence += 1
        self._merge_events.append(event)
        return event

    def tombstone(
        self,
        object_id: ObjectId,
        *,
        reason: str = "filtered",
        frame_idx: int | None = None,
    ) -> TombstoneEvent:
        canonical = self.resolve(object_id)
        frame = _optional_frame_idx(frame_idx)
        label = str(reason).strip()
        if not label:
            raise ValueError("Tombstone reason must be non-empty.")
        if canonical in self._tombstones:
            raise ValueError(f"Object {canonical!r} is already tombstoned.")

        self._tombstones.add(canonical)
        event = TombstoneEvent(
            sequence=self._sequence,
            object_id=canonical,
            reason=label,
            frame_idx=frame,
        )
        self._sequence += 1
        self._tombstone_events.append(event)
        return event

    def is_tombstoned(self, object_id: ObjectId) -> bool:
        return self.resolve(object_id) in self._tombstones

    @property
    def canonical_ids(self) -> tuple[ObjectId, ...]:
        roots = (
            object_id
            for object_id, parent in self._parent.items()
            if object_id == parent
        )
        return tuple(sorted(roots, key=object_id_sort_key))

    @property
    def live_canonical_ids(self) -> tuple[ObjectId, ...]:
        return tuple(
            object_id
            for object_id in self.canonical_ids
            if object_id not in self._tombstones
        )

    def snapshot(self) -> dict[str, Any]:
        ordered_ids = sorted(self._parent, key=object_id_sort_key)
        aliases = []
        for object_id in ordered_ids:
            canonical_id = self.resolve(object_id)
            if canonical_id != object_id:
                aliases.append({"object_id": object_id, "canonical_id": canonical_id})
        return {
            "registered_ids": list(ordered_ids),
            "canonical_ids": list(self.canonical_ids),
            "live_canonical_ids": list(self.live_canonical_ids),
            "aliases": aliases,
            "tombstones": list(sorted(self._tombstones, key=object_id_sort_key)),
            "merge_events": [event.to_dict() for event in self._merge_events],
            "tombstone_events": [event.to_dict() for event in self._tombstone_events],
        }


__all__ = ["LineageRegistry", "MergeEvent", "TombstoneEvent"]
