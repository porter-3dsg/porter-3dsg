from __future__ import annotations

import copy

import numpy as np
import pytest

from porter.integrations.conceptgraphs import (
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
    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    def to(self, device):
        self.device = str(device)
        return self


def fake_object(payload: bytes = b"payload") -> dict:
    return {
        "clip_ft": np.asarray([1.0, 0.0], dtype=np.float32),
        "text_ft": np.asarray([1.0, 0.0], dtype=np.float32),
        "payload": bytearray(payload),
        "num_detections": 1,
    }


def test_codec_moves_pulled_tensor_fields_to_mapping_device():
    codec = ConceptGraphObjectCodec(
        map_object_list_factory=FakeMapObjectList,
        tensor_device="cuda:3",
    )
    obj = {
        "clip_ft": MovableTensor(),
        "text_ft": MovableTensor(),
        "payload": b"full",
    }

    restored = codec.decode(codec.encode(obj))

    assert codec.tensor_device == "cuda:3"
    assert restored["clip_ft"].device == "cuda:3"
    assert restored["text_ft"].device == "cuda:3"
    with pytest.raises(ValueError, match="Pass tensor_device"):
        ConceptGraphResidencyStore(codec=codec, tensor_device="cuda:0")


def test_prepare_scene_excludes_stale_overlapping_cloud_revision():
    codec = ConceptGraphObjectCodec(map_object_list_factory=FakeMapObjectList)
    store = ConceptGraphResidencyStore(codec=codec, initial_objects=(fake_object(),))
    store.push((0,))
    store.pull((0,))

    clean = store.prepare_scene()
    assert clean.state.local_ids == frozenset({0})
    assert clean.state.remote_ids == frozenset({0})

    store.local_items()[0][1]["payload"].extend(b"dirty")
    store.mark_dirty((0,))
    stale = store.prepare_scene()
    assert stale.state.local_ids == frozenset({0})
    assert stale.state.remote_ids == frozenset()
