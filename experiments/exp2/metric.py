"""JITOMA Tier 3: match retrieval queries to distinct required GT groups."""

from itertools import permutations

import numpy as np

from .geometry import approximate_iou_3d


def ground_truth_ious(boxes, groups):
    """A group can have several valid instances. Only the best overlap counts."""
    return np.array(
        [
            [
                max(approximate_iou_3d(box, gt) for gt in group.gt_boxes)
                for group in groups
            ]
            for box in boxes
        ]
    )


def match_recall(best_ious):
    """Maximum matched fraction at each threshold, then average thresholds.

    There are at most three query rows. Any partial matching can be extended
    to a permutation with misses, so enumerating all permutations suffices.
    Nodes can recur across queries; query rows and GT groups cannot recur.
    """
    n = len(best_ious)
    assignments = np.array(list(permutations(range(n))))
    pairs = best_ious[np.arange(n), assignments]
    return sum(int((pairs >= t).sum(axis=1).max()) / n for t in (0.1, 0.2, 0.3)) / 3


def recall_curve(rankings, ious, order):
    """Keep-All and every subsequent complete-object state, including empty."""
    n = len(ious)
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("Invalid eviction permutation")
    local = np.ones(n, dtype=bool)
    scores = np.empty(n + 1)
    for step in range(n):
        top3 = np.stack([row[local[row]][:3] for row in rankings])
        scores[step] = match_recall(ious[top3].max(axis=1))
        local[order[step]] = False
    scores[-1] = 0.0
    return scores
