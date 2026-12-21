from __future__ import annotations

import copy

import numpy as np
import pytest

from porter.integrations.conceptgraphs import (
    CloudObjectVersion,
    ConceptGraphCloudObjectAdapter,
    ConceptGraphLiveObjectAdapter,
    ConceptGraphObjectCodec,
    ConceptGraphResidencyStore,
)


class FakeMapObjectList(list):
    def to_serializable(self):
        return copy.deepcopy(list(self))

    def load_serializable(self, values):
        assert not self
        self.extend(copy.deepcopy(values))


class MovableTensor:
    def __init__(self, device="cpu"):
        self.device = device

    def to(self, device):
        self.device = str(device)
        return self


class CountingCodec(ConceptGraphObjectCodec):
    def __init__(self):
        super().__init__(map_object_list_factory=FakeMapObjectList)
        self.encode_calls = 0

    def encode(self, obj):
        self.encode_calls += 1
        return super().encode(obj)


def fake_object(name: str, payload_size: int = 8):
    return {
        "name": name,
        "clip_ft": np.asarray([1.0, 0.0], dtype=np.float32),
        "text_ft": np.asarray([1.0, 0.0], dtype=np.float32),
        "payload": bytearray(payload_size),
        "num_detections": 1,
    }


def test_codec_roundtrip_is_full_independent_object_and_protocol_five():
    codec = ConceptGraphObjectCodec(map_object_list_factory=FakeMapObjectList)
    original = fake_object("chair", 64)

    blob = codec.encode(original)
    restored = codec.decode(blob)

    assert codec.pickle_protocol == 5
    assert len(blob) == codec.payload_nbytes(original)
    assert restored["name"] == original["name"]
    assert restored["payload"] == original["payload"]
    np.testing.assert_array_equal(restored["clip_ft"], original["clip_ft"])
    np.testing.assert_array_equal(restored["text_ft"], original["text_ft"])
    assert restored is not original
    assert restored["payload"] is not original["payload"]
    restored["name"] = "changed"
    assert original["name"] == "chair"


def test_live_and_cloud_adapters_produce_same_anchor_and_exact_blob_bytes():
    codec = ConceptGraphObjectCodec(map_object_list_factory=FakeMapObjectList)
    obj = fake_object("desk", 32)
    live = ConceptGraphLiveObjectAdapter(codec=codec)
    record = live.to_record(7, obj)
    blob = codec.encode(obj)
    cloud_value = CloudObjectVersion(7, 2, obj["clip_ft"], blob)
    remote_record = ConceptGraphCloudObjectAdapter().to_record(7, cloud_value)

    assert record.object_id == remote_record.object_id == 7
    assert record.payload_nbytes == remote_record.payload_nbytes == len(blob)
    np.testing.assert_array_equal(record.clip_embedding, remote_record.clip_embedding)
    with pytest.raises(ValueError, match="does not match"):
        ConceptGraphCloudObjectAdapter().to_record(8, cloud_value)


def test_store_sync_preserves_identity_allocates_new_ids_and_tracks_dirty_cache():
    codec = CountingCodec()
    first = fake_object("first")
    store = ConceptGraphResidencyStore(codec=codec, initial_objects=(first,))
    assert store.local_ids == (0,)
    assert store.object_id_for_live(first) == 0

    first_stats = store.residency_stats()
    second_stats = store.residency_stats()
    assert codec.encode_calls == 1
    assert first_stats == second_stats

    second = fake_object("second")
    mapped = FakeMapObjectList((first, second))
    sync = store.sync_mapping(mapped, frame_idx=4, dirty_object_ids=(0,))
    assert sync.object_ids == (0, 1)
    assert sync.new_ids == (1,)
    assert sync.dirty_ids == (0,)
    assert store.object_id_for_live(second) == 1
    store.residency_stats()
    assert codec.encode_calls == 3
    store.mark_dirty((0,))
    before_fast_stats = codec.encode_calls
    fast_stats = store.residency_stats(include_payload_bytes=False)
    assert codec.encode_calls == before_fast_stats
    assert fast_stats["local_payload_bytes"] is None
    assert fast_stats["cloud_payload_bytes"] is None
    assert fast_stats["peak_local_object_count"] == 2

    unknown = fake_object("unknown")
    with pytest.raises(RuntimeError, match="without lineage"):
        store.sync_mapping(FakeMapObjectList((first, unknown)))
    assert store.local_ids == (0, 1)
    with pytest.raises(KeyError, match="not a live local"):
        store.object_id_for_live(unknown)


def test_push_pull_isolates_live_payload_and_refreshes_stale_cloud_revision():
    codec = ConceptGraphObjectCodec(map_object_list_factory=FakeMapObjectList)
    original = fake_object("lamp", 128)
    store = ConceptGraphResidencyStore(codec=codec, initial_objects=(original,))

    pushed = store.push((0,))
    assert pushed.uploaded_ids == (0,)
    assert pushed.evict_only_ids == ()
    assert pushed.local_object_count_after == 0
    assert store.local_items() == ()
    assert store.cloud_ids == (0,)
    cloud_revision = store.cloud_items()[0][1].revision

    pulled = store.pull((0,))
    restored = store.local_items()[0][1]
    assert pulled.pull_ids == (0,)
    assert restored is not original
    assert store.mapping_objects()[0] is restored
    # Pull retains the immutable cloud copy, allowing a later clean eviction.
    clean_evict = store.push((0,))
    assert clean_evict.uploaded_ids == ()
    assert clean_evict.evict_only_ids == (0,)

    store.pull((0,))
    store.local_items()[0][1]["payload"].extend(b"new")
    store.mark_dirty((0,))
    refreshed = store.push((0,))
    assert refreshed.uploaded_ids == (0,)
    assert store.cloud_items()[0][1].revision > cloud_revision


def test_prepare_scene_unions_local_and_cloud_without_decoding_cloud_objects():
    codec = ConceptGraphObjectCodec(map_object_list_factory=FakeMapObjectList)
    store = ConceptGraphResidencyStore(
        codec=codec,
        initial_objects=(fake_object("a", 10), fake_object("b", 20)),
        embedding_space="clip/fake",
    )
    store.push((1,))
    prepared = store.prepare_scene()

    assert prepared.catalog.object_ids == (0, 1)
    assert prepared.state.local_ids == frozenset({0})
    assert prepared.state.remote_ids == frozenset({1})
    stats = store.residency_stats()
    assert stats["local_object_count"] == 1
    assert stats["cloud_object_count"] == 1
    assert stats["local_payload_bytes"] > 0
    assert stats["cloud_payload_bytes"] > 0


def test_tracked_periodic_merge_records_chain_and_keeps_survivor_id():
    codec = ConceptGraphObjectCodec(map_object_list_factory=FakeMapObjectList)
    store = ConceptGraphResidencyStore(
        codec=codec,
        initial_objects=(
            fake_object("source"),
            fake_object("middle"),
            fake_object("survivor"),
        ),
    )
    overlap = np.zeros((3, 3), dtype=np.float64)
    overlap[0, 1] = 0.95
    overlap[1, 2] = 0.90
    cfg = {
        "merge_overlap_thresh": 0.5,
        "merge_visual_sim_thresh": 0.5,
        "merge_text_sim_thresh": 0.5,
    }

    def merge_object(_cfg, survivor, absorbed, run_dbscan=True):
        assert run_dbscan
        survivor["payload"].extend(absorbed["payload"])
        survivor["num_detections"] += absorbed["num_detections"]
        return survivor

    result = store.tracked_periodic_merge(
        cfg,
        frame_idx=20,
        overlap_matrix=overlap,
        merge_object_fn=merge_object,
    )

    assert result.absorbed_ids == (0, 1)
    assert store.local_ids == (2,)
    assert store.lineage.resolve(0) == 2
    assert store.lineage.resolve(1) == 2
    assert store.lineage.resolve(2) == 2
    assert result.objects[0]["num_detections"] == 3
    assert [event.frame_idx for event in result.merge_events] == [20, 20]


def test_tracked_filter_creates_tombstones_and_removes_cloud_envelopes():
    codec = ConceptGraphObjectCodec(map_object_list_factory=FakeMapObjectList)
    store = ConceptGraphResidencyStore(
        codec=codec,
        initial_objects=(fake_object("keep"), fake_object("drop")),
    )
    # Give object 1 a cloud backup, then pull it so filtering must remove both.
    store.push((1,))
    store.pull((1,))

    result = store.tracked_filter(
        frame_idx=9,
        keep_predicate=lambda obj: obj["name"] == "keep",
    )

    assert result.removed_ids == (1,)
    assert store.local_ids == (0,)
    assert store.cloud_ids == ()
    assert store.lineage.is_tombstoned(1)
    assert result.tombstone_events[0].frame_idx == 9
