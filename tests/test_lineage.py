from __future__ import annotations

import json

import pytest

from porter.lineage import LineageRegistry


def test_lineage_resolves_branch_and_chain_without_mutating_payloads():
    registry = LineageRegistry(("a", "b", "c", "d"))

    first = registry.merge("b", "a", frame_idx=10)
    second = registry.merge("b", "c", frame_idx=11)
    third = registry.merge("d", "b", frame_idx=12)

    assert first.survivor_id == "b"
    assert second.absorbed_id == "c"
    assert third.survivor_id == "d"
    assert registry.resolve("a") == "d"
    assert registry.resolve("b") == "d"
    assert registry.resolve("c") == "d"
    assert registry.resolve("d") == "d"
    assert registry.canonical_ids == ("d",)
    assert registry.live_canonical_ids == ("d",)

    snapshot = registry.snapshot()
    assert snapshot["aliases"] == [
        {"object_id": "a", "canonical_id": "d"},
        {"object_id": "b", "canonical_id": "d"},
        {"object_id": "c", "canonical_id": "d"},
    ]
    json.dumps(snapshot)


def test_tombstone_is_distinct_from_merge_and_applies_to_aliases():
    registry = LineageRegistry((1, 2, 3))
    registry.merge(2, 1)
    event = registry.tombstone(1, reason="too_few_points", frame_idx=7)

    assert event.object_id == 2
    assert registry.is_tombstoned(1)
    assert registry.is_tombstoned(2)
    assert registry.live_canonical_ids == (3,)
    assert registry.snapshot()["tombstone_events"] == [
        {
            "sequence": 1,
            "object_id": 2,
            "reason": "too_few_points",
            "frame_idx": 7,
        }
    ]
    with pytest.raises(ValueError, match="tombstoned"):
        registry.merge(3, 1)
    with pytest.raises(ValueError, match="already tombstoned"):
        registry.tombstone(2)


def test_lineage_rejects_unknown_ids_and_cycles_through_same_root():
    registry = LineageRegistry(("left", "right"))
    with pytest.raises(KeyError, match="Unknown lineage"):
        registry.resolve("missing")
    registry.merge("left", "right")
    with pytest.raises(ValueError, match="already resolve"):
        registry.merge("right", "left")
