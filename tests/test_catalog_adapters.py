from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from porter.adapters import (
    CallbackObjectAdapter,
    DictObjectAdapter,
    payload_nbytes,
    prepare_objects,
)
from porter.catalog import ObjectCatalog, ObjectRecord, PreparedScene, ResidencyState


def test_catalog_is_canonical_normalized_contiguous_and_read_only():
    records = [
        ObjectRecord("z", [3.0, 4.0], np.int64(20)),
        ObjectRecord(2, [0.0, 7.0], 10),
        ObjectRecord("a", [8.0, 0.0], 30),
        ObjectRecord(1, [1.0, 1.0], 40),
    ]
    catalog = ObjectCatalog.from_records(records, embedding_space="clip/test")

    assert catalog.object_ids == (1, 2, "a", "z")
    assert catalog.embeddings.dtype == np.float32
    assert catalog.embeddings.flags.c_contiguous
    assert not catalog.embeddings.flags.writeable
    assert not catalog.payload_nbytes.flags.writeable
    np.testing.assert_allclose(np.linalg.norm(catalog.embeddings, axis=1), 1.0)
    assert catalog.payload_nbytes.tolist() == [40, 10, 30, 20]
    assert catalog.total_payload_nbytes == 100
    assert catalog.rows_for(["z", 1]).tolist() == [3, 0]
    with pytest.raises(KeyError, match="Unknown object ID"):
        catalog.rows_for(["missing"])
    with pytest.raises(ValueError, match="read-only"):
        catalog.embeddings[0, 0] = 0.0


def test_catalog_fingerprint_is_independent_of_record_order_and_input_scale():
    first = ObjectCatalog.from_records(
        [ObjectRecord("b", [0.0, 2.0], 20), ObjectRecord("a", [3.0, 0.0], 10)],
        embedding_space="clip/test",
    )
    second = ObjectCatalog.from_records(
        [ObjectRecord("a", [1.0, 0.0], 10), ObjectRecord("b", [0.0, 1.0], 20)],
        embedding_space="clip/test",
    )
    assert first.catalog_id == second.catalog_id


def test_low_level_columnar_catalog_canonicalizes_ids_and_aligned_columns():
    catalog = ObjectCatalog(
        object_ids=("b", 2, "a", 1),
        embeddings=np.asarray(
            [[0.0, 2.0], [2.0, 2.0], [3.0, 0.0], [1.0, 1.0]]
        ),
        payload_nbytes=np.asarray([20, 40, 10, 30]),
        embedding_space="clip/test",
    )
    assert catalog.object_ids == (1, 2, "a", "b")
    assert catalog.payload_nbytes.tolist() == [30, 40, 10, 20]
    np.testing.assert_allclose(
        catalog.embeddings,
        np.asarray(
            [
                [np.sqrt(0.5), np.sqrt(0.5)],
                [np.sqrt(0.5), np.sqrt(0.5)],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        ),
    )


@pytest.mark.parametrize("bad_id", [True, 1.5, "   ", None])
def test_object_record_rejects_unsafe_ids(bad_id):
    expected = (TypeError, ValueError)
    with pytest.raises(expected):
        ObjectRecord(bad_id, [1.0, 0.0], 1)


@pytest.mark.parametrize("bad_size", [True, -1, 1.5])
def test_object_record_requires_exact_nonnegative_integer_bytes(bad_size):
    with pytest.raises((TypeError, ValueError)):
        ObjectRecord("object", [1.0, 0.0], bad_size)


def test_catalog_rejects_bad_embeddings_and_duplicate_ids():
    with pytest.raises(ValueError, match="inconsistent"):
        ObjectCatalog.from_records(
            [ObjectRecord("a", [1.0, 0.0], 1), ObjectRecord("b", [1.0], 1)],
            embedding_space="clip/test",
        )


def test_object_record_accepts_torch_like_embedding_without_torch_dependency():
    calls: list[str] = []

    class TorchLike:
        def detach(self):
            calls.append("detach")
            return self

        def cpu(self):
            calls.append("cpu")
            return self

        def numpy(self):
            calls.append("numpy")
            return np.asarray([3.0, 4.0], dtype=np.float32)

    record = ObjectRecord("gpu-object", TorchLike(), 10)
    assert calls == ["detach", "cpu", "numpy"]
    np.testing.assert_array_equal(record.clip_embedding, [3.0, 4.0])
    with pytest.raises(ValueError, match="nonzero"):
        ObjectCatalog.from_records(
            [ObjectRecord("a", [0.0, 0.0], 1)], embedding_space="clip/test"
        )
    with pytest.raises(ValueError, match="finite"):
        ObjectRecord("a", [np.nan, 0.0], 1)
    with pytest.raises(ValueError, match="unique"):
        ObjectCatalog.from_records(
            [ObjectRecord("a", [1.0, 0.0], 1), ObjectRecord("a", [1.0, 0.0], 1)],
            embedding_space="clip/test",
        )


def test_payload_nbytes_counts_nested_values_and_shared_buffers_once():
    shared = np.zeros(7, dtype=np.float32)
    assert payload_nbytes([shared, shared, b"abc"]) == shared.nbytes + 3
    assert payload_nbytes(memoryview(b"abcd")) == 4
    assert payload_nbytes("你好") == len("你好".encode("utf-8"))

    class Unsupported:
        pass

    with pytest.raises(TypeError, match="custom payload_nbytes_getter"):
        payload_nbytes(Unsupported())


def test_dict_adapter_resolves_nested_mapping_attribute_and_sequence_paths():
    @dataclass
    class MapperObject:
        features: dict
        payload: list

    obj = MapperObject(
        features={"vision": {"clip": np.asarray([3.0, 4.0])}},
        payload=[np.zeros((2, 3), dtype=np.float32), b"xy"],
    )
    adapter = DictObjectAdapter(
        clip_key=("features", "vision", "clip"),
        payload_keys=(("payload", 0), ("payload", 1)),
    )
    record = adapter.to_record("chair-7", obj)
    assert record.object_id == "chair-7"
    np.testing.assert_array_equal(record.clip_embedding, [3.0, 4.0])
    assert record.payload_nbytes == 26

    with pytest.raises(KeyError, match="Cannot resolve"):
        DictObjectAdapter(
            clip_key=("features", "missing"), payload_nbytes_key="payload_bytes"
        ).to_record("chair-7", obj)


def test_dict_adapter_supports_explicit_id_and_precomputed_byte_count():
    adapter = DictObjectAdapter(
        id_key="canonical_id",
        clip_key=("anchor", "clip"),
        payload_nbytes_key=("payload", "logical_bytes"),
    )
    record = adapter.to_record(
        "unstable-list-position",
        {
            "canonical_id": 42,
            "anchor": {"clip": [1.0, 0.0]},
            "payload": {"logical_bytes": 1234},
        },
    )
    assert record.object_id == 42
    assert record.payload_nbytes == 1234

    with pytest.raises(ValueError, match="exactly one"):
        DictObjectAdapter(
            clip_key="clip",
            payload_nbytes_key="bytes",
            payload_keys=("payload",),
        )


def test_prepare_objects_unions_residency_and_accepts_consistent_overlap():
    adapter = DictObjectAdapter(clip_key="clip", payload_nbytes_key="bytes")
    prepared = prepare_objects(
        local_objects={
            "local": {"clip": [1.0, 0.0], "bytes": 100},
            "both": {"clip": [0.0, 2.0], "bytes": 200},
        },
        cloud_objects={
            "remote": {"clip": [1.0, 1.0], "bytes": 300},
            "both": {"clip": [0.0, 1.0], "bytes": 200},
        },
        adapter=adapter,
        embedding_space="clip/test",
    )

    assert isinstance(prepared, PreparedScene)
    assert prepared.catalog.object_ids == ("both", "local", "remote")
    assert prepared.state.local_ids == frozenset({"local", "both"})
    assert prepared.state.remote_ids == frozenset({"remote", "both"})
    local_mask, remote_mask = prepared.state.masks(prepared.catalog)
    assert local_mask.tolist() == [True, True, False]
    assert remote_mask.tolist() == [True, False, True]


@pytest.mark.parametrize(
    ("remote", "message"),
    [
        ({"same": {"clip": [1.0, 0.0], "bytes": 101}}, "byte mismatch"),
        ({"same": {"clip": [0.0, 1.0], "bytes": 100}}, "embedding mismatch"),
    ],
)
def test_prepare_objects_rejects_conflicting_local_remote_anchors(remote, message):
    adapter = DictObjectAdapter(clip_key="clip", payload_nbytes_key="bytes")
    with pytest.raises(ValueError, match=message):
        prepare_objects(
            local_objects={"same": {"clip": [1.0, 0.0], "bytes": 100}},
            cloud_objects=remote,
            adapter=adapter,
            embedding_space="clip/test",
        )


def test_prepare_objects_supports_distinct_cloud_adapter_and_calls_getters_once():
    calls = {"local": 0, "cloud": 0}

    def local_embedding(key, obj):
        calls["local"] += 1
        return obj["feature"]

    def cloud_embedding(key, obj):
        calls["cloud"] += 1
        return obj["anchor"]["feature"]

    local_adapter = CallbackObjectAdapter(
        embedding_getter=local_embedding,
        payload_nbytes_getter=lambda key, obj: obj["bytes"],
    )
    cloud_adapter = CallbackObjectAdapter(
        id_getter=lambda key, obj: obj["id"],
        embedding_getter=cloud_embedding,
        payload_nbytes_getter=lambda key, obj: obj["logical_bytes"],
    )
    prepared = prepare_objects(
        local_objects={"a": {"feature": [1.0, 0.0], "bytes": 10}},
        cloud_objects={"opaque-key": {"id": "b", "anchor": {"feature": [0.0, 1.0]}, "logical_bytes": 20}},
        adapter=local_adapter,
        cloud_adapter=cloud_adapter,
        embedding_space="clip/test",
    )
    assert prepared.catalog.object_ids == ("a", "b")
    assert calls == {"local": 1, "cloud": 1}

    # Compiled scenes contain only columnar anchor data; reusing it calls no adapter.
    prepared.state.masks(prepared.catalog)
    prepared.catalog.rows_for(["a", "b"])
    assert calls == {"local": 1, "cloud": 1}


def test_residency_state_requires_known_and_available_objects(three_object_catalog):
    with pytest.raises(ValueError, match="unknown"):
        ResidencyState(frozenset({"a", "unknown"}), frozenset({"b", "c"})).validate(
            three_object_catalog
        )
    with pytest.raises(ValueError, match="available"):
        ResidencyState(frozenset({"a"}), frozenset({"b"})).validate(
            three_object_catalog
        )


def test_prepare_objects_requires_mapping_inputs_and_at_least_one_object():
    adapter = DictObjectAdapter(clip_key="clip", payload_nbytes_key="bytes")
    with pytest.raises(TypeError, match="must be mappings"):
        prepare_objects(
            local_objects=[],
            cloud_objects={},
            adapter=adapter,
            embedding_space="clip/test",
        )
    with pytest.raises(ValueError, match="At least one"):
        prepare_objects(
            local_objects={},
            cloud_objects={},
            adapter=adapter,
            embedding_space="clip/test",
        )
