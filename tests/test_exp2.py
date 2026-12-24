"""Small protocol checks; no external data or model is required."""

import numpy as np
import pytest

pytest.importorskip("yaml")

from experiments.exp2.cg import POLICIES
from experiments.exp2.cg.geometry import Box3D, approximate_iou_3d
from experiments.exp2.cg.metric import match_recall, recall_curve
from experiments.exp2.cg.report import aggregate
from experiments.exp2.cg.sweep import Curve


def test_actual_byte_breakpoints():
    c = Curve(np.array([0, 0.2, 0.9, 1]), np.array([1, 0.8, 0.4, 0]))
    np.testing.assert_equal(c.sample([0, 0.2, 0.201, 0.91, 1]), [1, 0.8, 0.4, 0, 0])
    assert c.area() == pytest.approx(0.2 * 0.8 + 0.7 * 0.4)


def test_cross_query_matching_and_inclusive_thresholds():
    assert match_recall(np.array([[0, 0.1], [0.3, 0]])) == pytest.approx(2 / 3)
    assert match_recall(np.array([[1, 0], [1, 0]])) == 0.5


def test_retrieval_only_searches_residents():
    # Removing a distractor lets the fourth candidate enter the top three.
    ranks = [np.arange(4)]
    ious = np.array([[0], [0], [0], [1]])
    np.testing.assert_equal(recall_curve(ranks, ious, np.arange(4)), [0, 1, 1, 1, 0])
    with pytest.raises(ValueError):
        recall_curve(ranks, ious, np.array([0, 1, 2, 2]))


def test_box_extents_are_full_lengths():
    a = Box3D([0, 0, 0], [2, 2, 2])
    b = Box3D([1, 0, 0], [2, 2, 2])
    assert approximate_iou_3d(a, b) == pytest.approx(1 / 3)


def test_divide_after_pooling_not_per_task():
    curves = {}
    runs = [*POLICIES[1:], *(f"random_seed_{i}" for i in range(5))]
    for task, scores in enumerate(([0, 0.5, 0], [1, 1, 0])):
        curves[task] = {r: Curve(np.array([0, 0.5, 1]), np.array(scores)) for r in runs}
    keep, values, auc, std = aggregate(curves, [0, 0.5, 1])
    assert keep == 0.5
    np.testing.assert_equal(values["random"], [1, 1.5, 0])
    assert auc["porter_dynamic"] == 0.75
    np.testing.assert_equal(std, np.zeros(3))
