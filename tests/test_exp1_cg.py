"""Small CPU fixtures. No native dependencies, release download or GPU."""

import json
import sys
from zipfile import ZipFile

import numpy as np
import pytest

import porter as pt
from experiments.exp1.cg import __main__ as cli, inputs, SCENES, SPACE
from experiments.exp1.cg.capture import Recorder
from experiments.exp1.cg.native import ordered_events
from experiments.exp1.cg.replay import ground, replay, summarize


def test_prior_query_before_switch_not_same_task_query():
    old = {"type": "query", "task_id": "a"}
    start = {"type": "inject", "task_id": "b"}
    new = {"type": "query", "task_id": "b"}
    assert ordered_events([start, new, old]) == [old, start, new]
    with pytest.raises(ValueError):
        ordered_events([{"type": "unknown", "task_id": "c"}])


def test_grounding_uses_best_box_after_cosine_ranking():
    boxes = np.array([[[0, 0, 0], [1, 1, 1]], [[2, 0, 0], [3, 1, 1]]])
    objects = dict(ids=np.array([91, 8]), boxes=boxes, features=np.array([[1, 0], [2, 4]]))
    result = ground(objects, np.array([1, 0]), np.array([boxes[0] + 10, boxes[1]]))
    assert result["top3_ids"] == [91, 8] and result["ious"] == [0, 1]
    row = summarize("toy", "porter", [{"porter": result}, {"porter": {"ious": [0.2]}}], 1, 2)
    assert row["mR@1"] == 2/6 and row["mR@3"] == 5/6


class UnitBox:
    def get_box_points(self):
        return np.array([[0, 0, 0], [1, 1, 1]])


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setitem(SCENES, "toy", (3, 2))
    folder = tmp_path / "toy"
    rec = Recorder(folder, "toy")
    features = np.eye(2, 1024, dtype=np.float32)
    catalog = pt.ObjectCatalog(object_ids=(1, 2), embeddings=features,
                               payload_nbytes=np.array([20, 10]), embedding_space=SPACE)
    gt = np.array([UnitBox().get_box_points()])
    for i, task in enumerate(("cup", "lamp")):
        state = pt.ResidencyState({1} if i else {1, 2}, {2} if i else set())
        rec.switch(i, task, [pt.Requirement("r1", task)], features[i:i+1], pt.PreparedScene(catalog, state))
        rec.query(i+1, task, features[i], [(i+1, dict(bbox=UnitBox(), clip_ft=features[i]))], gt)
    rec.finish([2, 1, 1], 1, 3)
    return folder


def test_replay_carries_offloads_and_reads_counts_before_merging(toy):
    data = inputs.collect(toy)
    assert data["bank"].shape == (2, 1024)
    rows, details = replay(data, "toy")
    first, second = details["switches"]
    assert first["push_ids"] == [2] and first["offload_fraction"] == pytest.approx(1/3)
    assert second["pull_ids"] == [2] and second["push_ids"] == [1]
    assert rows[0]["mR@1"] == 1 and rows[0]["peak"] == 3
    # If the second switch ran first, the first query could not access ID 1.
    data["query_1.gt"] += 10
    changed, events = replay(data, "toy")
    assert changed[0]["mR@1"] == .5 and events["switches"] == details["switches"]
    data["switch_1.local"][:] = True
    with pytest.raises(ValueError, match="trajectory"):
        replay(data, "toy")


def test_byte_cap_replaces_loss_and_cli_scores_local_capture(toy, monkeypatch):
    (toy / "capture.json").write_text(json.dumps({"budget_bytes": 20}))
    result = toy.parent / "out"
    monkeypatch.setattr(sys, "argv", [
        "cg", "--input-dir", str(toy.parent), "--scenes", "toy", "--output", str(result),
    ])
    cli.main()
    summary = json.loads((result / "table.json").read_text())
    assert not summary["release_check"] and len(summary["rows"]) == 1
    # The same recorded inputs cannot be repackaged as a loss-limited release.
    data = inputs.collect(toy)
    assert data["budget_bytes"] == 20
    data["budget_bytes"] = 0
    with pytest.raises(ValueError, match="offloaded"):
        replay(data, "toy")


def test_archive_round_trip_and_mismatch_detection(toy, monkeypatch):
    (toy / "vanilla_counts.json").write_text(json.dumps({"final": 5, "peak": 10}))
    np.save(toy / "vanilla_end_bytes.npy", [10, 100])
    with pytest.raises(ValueError, match="Incomplete Vanilla"):
        inputs.collect(toy)
    for i in (1, 2):
        with np.load(toy / f"query_{i}.npz") as q:
            np.savez(toy / f"vanilla_{i}.npz", **{k: q[k] for k in inputs.FIELDS["vanilla"]})
    archive = toy.parent / "test.zip"
    monkeypatch.setattr(inputs, "SCENES", {"toy": (3, 2)})
    monkeypatch.setattr(sys, "argv", ["pack", str(toy.parent), str(archive)])
    inputs.main()
    with ZipFile(archive) as z:
        assert z.namelist() == ["toy.npz"]
        data = inputs.load_scene(z, "toy")
    assert set(data) == set(inputs.collect(toy))
    rows, details = replay(data, "toy")
    assert rows[0]["method"] == "vanilla" and rows[0]["peak"] == 10
    assert details["queries"][0]["vanilla"]["ious"] == [1]
    data["vanilla_1.text"] = "different task"
    with pytest.raises(ValueError, match="mismatch"):
        replay(data, "toy")


def test_no_network_by_default(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["cg"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "--download" in capsys.readouterr().err
