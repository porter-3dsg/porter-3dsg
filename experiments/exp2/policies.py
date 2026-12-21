"""Figure 2 rankings. No predicted boxes or ground truth enter these functions."""

import hashlib

import numpy as np
from porter import (
    LogSurvivalResidencyPolicy,
    ObjectCatalog,
    Requirement,
    ResidencyState,
    ScheduleConstraints,
    SupportConfig,
    prepare_task,
)

from . import SPACE


def _unit(x):
    norms = np.linalg.norm(x.astype(np.float64), axis=-1, keepdims=True)
    return (x / norms.astype(np.float32)).astype(np.float64)


def eviction_orders(
    catalog: ObjectCatalog,
    task_id: str,
    task_embedding: np.ndarray,
    requirements: tuple[Requirement, ...],
    requirement_embeddings: np.ndarray,
):
    """Yield each complete eviction permutation as catalog row indices."""
    sizes = catalog.payload_nbytes.astype(np.float64)
    if np.any(sizes <= 0):
        raise ValueError("The paper experiment requires positive payload sizes.")
    for seed in range(5):
        digest = hashlib.sha256(f"{seed}\0{task_id}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:4], "little"))
        yield f"random_seed_{seed}", np.argsort(rng.random(len(sizes)), kind="stable")

    # Stable sorting breaks ties by canonical object ID.
    yield "largest_first", np.argsort(-sizes, kind="stable")
    features = catalog.embeddings.astype(np.float64)
    yield (
        "clip_per_byte",
        np.argsort((features @ _unit(task_embedding)) / sizes, kind="stable"),
    )

    task = prepare_task(
        catalog,
        requirements,
        requirement_embeddings,
        embedding_space=SPACE,
        config=SupportConfig(
            similarity_threshold=0.2, top_k_per_requirement=5, anchor_support_scale=0.0
        ),
    )
    # Dense baseline: no support threshold, top-K or Noisy-OR.
    fused = task.weights.astype(np.float64) @ _unit(requirement_embeddings)
    yield (
        "dense_requirement_clip_per_byte",
        np.argsort((features @ fused) / sizes, kind="stable"),
    )

    # Only the trace carries the decision order. The transfer plan sorts IDs.
    selection = LogSurvivalResidencyPolicy(coverage_floor=1e-6).select(
        catalog,
        ResidencyState(local_ids=frozenset(catalog.object_ids), remote_ids=frozenset()),
        task,
        ScheduleConstraints(budget_bytes=0),
        trace=True,
    )
    yield (
        "porter_dynamic",
        np.array([catalog.id_to_row[d.object_id] for d in selection.push_trace]),
    )
