"""Offline tests for RG replay; no release archive or ROS installation required."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from experiments.exp1.rg import __main__ as cli, inputs
from experiments.exp1.rg.geometry import obb_iou
from experiments.exp1.rg.replay import estimate_peak, evaluate_query, summarize


def test_peak_includes_start_intervals_and_tail():
    # Arrivals 2, 3, 4, 6, 7. Events exactly at a query precede its new plan.
    objects = [{"member_ts": [0, 1, 1, 1, x, 10]} for x in [2, 3, 4, 6]]
    objects.append({"member_ts": [7]})  # fewer than five after outlier filtering
    assert estimate_peak(objects, [2, 4], [1, 0]) == 3
    assert estimate_peak(objects, [2, 4], [0, 2]) == 4
    assert estimate_peak(objects, [6, 7], [0, 0]) == 4
    with pytest.raises(ValueError):
        estimate_peak(objects, [7, 6], [0, 0])


def test_obb_extents_are_full_lengths():
    center, sides = np.zeros(3), np.ones(3)
    rotation = np.eye(3)
    assert obb_iou(center, sides, rotation, center, sides, rotation) == 1
    assert obb_iou(center, sides, rotation, [1.1, 0, 0], sides, rotation) == 0


def test_resident_only_search_and_ground_truth_does_not_influence_plan():
    q = dict(query_id="q", frame=3, task_text="get rock", query_text="rock")
    snap = dict(ids=np.array([12, 10]), feats=np.eye(2), payload=np.array([12, 1200]),
                centers=np.array([[0, 0, 0], [3, 0, 0]]), extents=np.ones((2, 3)),
                axes=np.stack([np.eye(3), np.eye(3)]))
    vector = np.array([1.0, 0.0])
    box = dict(center=[3, 0, 0], extents=[1, 1, 1], rotation=dict(w=1, x=0, y=0, z=0))
    result = evaluate_query(snap, q, vector, [box])
    assert result["vanilla"]["iou1"] == 0 and result["vanilla"]["iou3"] == 1
    assert result["porter"]["top3_ids"] == result["porter"]["target_local_ids"] == [12]
    assert result["porter"]["iou3"] == 0
    assert result["porter"]["target_payload_bytes"] == 12
    hit = evaluate_query(snap, q, vector, [dict(box, center=[0, 0, 0])])
    assert hit["porter"]["target_local_ids"] == [12] and hit["porter"]["iou1"] == 1
    row = summarize("test", [result, hit], "porter", 2, 1.5)
    assert row["mR@1"] == row["mR@3"] == 0.5


def test_release_opt_in_cache_and_rejection(tmp_path, monkeypatch):
    path = tmp_path / "inputs.zip"
    with pytest.raises(SystemExit, match="Missing"):
        inputs.release(path, False)
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr("name", b"ok")
    monkeypatch.setattr(inputs, "ARCHIVE_SHA256", sha256(buf.getvalue()).hexdigest())
    monkeypatch.setattr(inputs, "urlopen", lambda url, timeout: BytesIO(b"wrong"))
    with pytest.raises(SystemExit, match="mismatch"):
        inputs.release(path, True)
    assert not path.exists()
    monkeypatch.setattr(inputs, "urlopen", lambda url, timeout: BytesIO(buf.getvalue()))
    with inputs.release(path, True) as z:
        assert z.read("name") == b"ok"
    monkeypatch.setattr(inputs, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    with inputs.release(path, True):
        pass
    path.write_bytes(b"broken")
    with pytest.raises(SystemExit, match="mismatch"):
        inputs.release(path, True)
    assert path.read_bytes() == b"broken"


def test_reference_checks_can_fail_and_new_capture_still_checks_count():
    expected = json.loads(Path(cli.__file__).with_name("expected_results.json").read_bytes())
    assert cli.LOSS_LIMIT == 0.10 and set(expected) == {"0.1"}
    rows = [dict(v, method=k, scene="cubicle") for k, v in expected["0.1"]["cubicle"].items()]
    qs = [dict(vanilla=dict(iou1=0, iou3=0), porter=dict(iou1=0, iou3=0)) for _ in range(9)]
    cli.verify(rows, qs)
    rows[1]["peak"] += 1
    with pytest.raises(ValueError, match="peak"):
        cli.verify(rows, qs)
    cli.verify(rows, qs, new_capture=True)
    with pytest.raises(ValueError, match="expected 9 queries"):
        cli.verify(rows, qs[:-1], new_capture=True)


def test_table1_limit_cannot_be_overridden(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rg", "--guard-fraction", "0.2"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_no_archive_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["rg"])
    with pytest.raises(SystemExit, match="--download"):
        cli.main()
