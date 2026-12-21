"""Exhaustive residency sweep on the fixed, complete ConceptGraphs maps."""

import csv
from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np
from porter import Requirement

from . import SCENES
from .annotations import load_tier3
from .inputs import load_scene
from .metric import ground_truth_ious, recall_curve
from .policies import eviction_orders


@dataclass
class Curve:
    ratios: np.ndarray
    recall: np.ndarray

    def sample(self, targets):
        # First state that reaches the requested bytes: no fractional objects.
        return self.recall[np.searchsorted(self.ratios, targets, side="left")]

    def area(self):
        return np.sum(np.diff(self.ratios) * self.recall[1:])


def sweep(archive, benchmark, output):
    curves = {}
    with ZipFile(archive) as z, (output / "steps.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "scene",
                "task_id",
                "policy",
                "step",
                "removed_id",
                "offloaded_bytes",
                "actual_byte_push_ratio",
                "m_recall_at_3",
            ]
        )
        for scene in SCENES:
            tasks = load_tier3(benchmark, scene).tasks
            data = load_scene(z, scene, tasks)
            catalog = data.catalog
            print(f"{scene}: {len(catalog)} objects, {len(tasks)} tasks", flush=True)
            for task in tasks:
                key = (scene, task.task_id)
                if key in curves:
                    raise ValueError(f"Duplicate task: {key}")
                curves[key] = {}
                groups = task.required_groups
                requirements = tuple(
                    Requirement(id=g.slot_id, text=g.label) for g in groups
                )
                queries = np.stack([data.text[g.label] for g in groups])
                orders = eviction_orders(
                    catalog,
                    task.task_id,
                    data.text[task.task_text],
                    requirements,
                    queries,
                )
                # GT geometry is evaluation-only. Retrieval uses raw normalized
                # CLIP similarities, independently of the scheduling support.
                ious = ground_truth_ious(data.boxes, groups)
                features = data.embeddings.astype(np.float64)
                rankings = [
                    np.argsort(-(features @ q.astype(np.float64)), kind="stable")
                    for q in queries
                ]
                for policy, order in orders:
                    recall = recall_curve(rankings, ious, order)
                    pushed = np.r_[0, np.cumsum(catalog.payload_nbytes[order])]
                    ratios = pushed / pushed[-1]
                    curves[key][policy] = Curve(ratios, recall)
                    for step in range(len(recall)):
                        removed = catalog.object_ids[order[step - 1]] if step else ""
                        writer.writerow(
                            [
                                *key,
                                policy,
                                step,
                                removed,
                                pushed[step],
                                ratios[step],
                                recall[step],
                            ]
                        )
    return curves
