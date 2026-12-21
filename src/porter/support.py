from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Sequence

import numpy as np

from ._arrays import as_numpy
from .catalog import ObjectCatalog
from .types import ObjectId, Requirement, SupportConfig

_FLOAT32_MAX_SUPPORT = np.nextafter(np.float32(1.0), np.float32(0.0))
DEFAULT_COVERAGE_FLOOR = 1e-6
_INV_LN_2 = 1.0 / math.log(2.0)


def normalized_weights(requirements: Sequence[Requirement]) -> np.ndarray:
    if not requirements:
        raise ValueError("At least one requirement is required.")
    ids = [item.id for item in requirements]
    if len(set(ids)) != len(ids):
        raise ValueError("Requirement IDs must be unique.")
    weights = np.asarray([item.weight for item in requirements], dtype=np.float64)
    total = float(weights.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Requirement weights must have a positive finite sum.")
    result = np.ascontiguousarray(weights / total, dtype=np.float64)
    result.setflags(write=False)
    return result


def task_entropy(requirements: Sequence[Requirement]) -> float:
    """Legacy requirement-identity entropy used by the linear baseline."""

    weights = normalized_weights(requirements)
    positive = weights > 0.0
    return float(-np.sum(weights[positive] * np.log2(weights[positive])))


@dataclass(frozen=True, slots=True)
class SupportMatrix:
    """Owned read-only Full/Anchor support arrays in catalog row order."""

    full: np.ndarray
    anchor: np.ndarray
    object_ids: tuple[ObjectId, ...]
    requirement_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        full = np.array(self.full, dtype=np.float32, order="C", copy=True)
        anchor = np.array(self.anchor, dtype=np.float32, order="C", copy=True)
        if full.ndim != 2 or anchor.shape != full.shape:
            raise ValueError(
                "full and anchor support must share shape [objects, requirements]."
            )
        if full.shape != (len(self.object_ids), len(self.requirement_ids)):
            raise ValueError("Support shape does not match object/requirement IDs.")
        if len(set(self.object_ids)) != len(self.object_ids):
            raise ValueError("Support object IDs must be unique.")
        if len(set(self.requirement_ids)) != len(self.requirement_ids):
            raise ValueError("Support requirement IDs must be unique.")
        if not np.all(np.isfinite(full)) or not np.all(np.isfinite(anchor)):
            raise ValueError("Support values must be finite.")
        if np.any(full < 0.0) or np.any(full > 1.0):
            raise ValueError("Full support must lie in [0, 1].")
        if np.any(anchor < 0.0) or np.any(anchor > full):
            raise ValueError("Anchor support must satisfy 0 <= anchor <= full.")
        full.setflags(write=False)
        anchor.setflags(write=False)
        object.__setattr__(self, "full", full)
        object.__setattr__(self, "anchor", anchor)


@dataclass(frozen=True, slots=True)
class PreparedTask:
    """Catalog-specific support kernel reusable across budgets and revisited tasks."""

    catalog_id: str
    embedding_space: str
    requirements: tuple[Requirement, ...]
    support: SupportMatrix
    weights: np.ndarray
    entropy_bits: float
    support_config: SupportConfig
    preparation_ms: float

    def __post_init__(self) -> None:
        catalog_id = str(self.catalog_id).strip()
        space = str(self.embedding_space).strip()
        requirements = tuple(self.requirements)
        if not catalog_id:
            raise ValueError("PreparedTask.catalog_id must be non-empty.")
        if not space:
            raise ValueError("PreparedTask.embedding_space must be non-empty.")
        if not isinstance(self.support, SupportMatrix):
            raise TypeError("PreparedTask.support must be a SupportMatrix.")
        if not isinstance(self.support_config, SupportConfig):
            raise TypeError("PreparedTask.support_config must be SupportConfig.")
        if not requirements:
            raise ValueError("PreparedTask requires at least one task requirement.")
        if self.support.requirement_ids != tuple(item.id for item in requirements):
            raise ValueError("PreparedTask support columns do not match requirements.")

        weights = np.array(self.weights, dtype=np.float64, order="C", copy=True)
        if weights.shape != (len(requirements),) or not np.all(np.isfinite(weights)):
            raise ValueError("PreparedTask weights do not align with requirements.")
        expected_weights = normalized_weights(requirements)
        if not np.allclose(weights, expected_weights, rtol=1e-12, atol=1e-15):
            raise ValueError("PreparedTask weights are inconsistent with requirements.")
        entropy = float(self.entropy_bits)
        expected_entropy = task_entropy(requirements)
        if (
            not math.isfinite(entropy)
            or entropy < 0.0
            or not math.isclose(entropy, expected_entropy, rel_tol=1e-12, abs_tol=1e-15)
        ):
            raise ValueError("PreparedTask entropy is inconsistent with requirements.")
        elapsed = float(self.preparation_ms)
        if not math.isfinite(elapsed) or elapsed < 0.0:
            raise ValueError(
                "PreparedTask.preparation_ms must be finite and non-negative."
            )
        weights.setflags(write=False)
        object.__setattr__(self, "catalog_id", catalog_id)
        object.__setattr__(self, "embedding_space", space)
        object.__setattr__(self, "requirements", requirements)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "entropy_bits", entropy)
        object.__setattr__(self, "preparation_ms", elapsed)


def _normalise_text_embeddings(
    embeddings: np.ndarray,
    *,
    requirement_count: int,
    feature_dim: int,
) -> np.ndarray:
    features = np.asarray(as_numpy(embeddings), dtype=np.float32)
    if features.ndim != 2 or features.shape != (requirement_count, feature_dim):
        raise ValueError(
            "requirement_embeddings must have shape "
            f"({requirement_count}, {feature_dim}), got {features.shape}."
        )
    if not np.all(np.isfinite(features)):
        raise ValueError("Requirement embeddings must be finite.")
    norms = np.linalg.norm(features.astype(np.float64), axis=1, keepdims=True)
    if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
        raise ValueError("Requirement embeddings must have nonzero finite norm.")
    return np.ascontiguousarray(features / norms.astype(np.float32), dtype=np.float32)


def _deterministic_top_k(values: np.ndarray, top_k: int) -> np.ndarray:
    """Return a deterministic mask, using canonical row order to break cutoff ties."""

    rows, columns = values.shape
    if top_k >= rows:
        return np.ones_like(values, dtype=bool)
    keep = np.zeros_like(values, dtype=bool)
    for column in range(columns):
        scores = values[:, column]
        candidates = np.argpartition(scores, rows - top_k)[rows - top_k :]
        cutoff = float(np.min(scores[candidates]))
        greater = np.flatnonzero(scores > cutoff)
        equal = np.flatnonzero(scores == cutoff)
        needed = top_k - int(greater.size)
        selected = greater if needed <= 0 else np.concatenate((greater, equal[:needed]))
        keep[selected, column] = True
    return keep


def compute_support_matrix(
    catalog: ObjectCatalog,
    requirements: Sequence[Requirement],
    requirement_embeddings: np.ndarray,
    *,
    config: SupportConfig | None = None,
) -> SupportMatrix:
    values = tuple(requirements)
    # This validation intentionally permits H(Y) == 0.  In particular, a
    # single requirement has normalized weight 1 and zero Shannon entropy,
    # but its weighted Noisy-OR coverage is still a useful scheduling signal.
    normalized_weights(values)
    resolved = config or SupportConfig()
    text_features = _normalise_text_embeddings(
        requirement_embeddings,
        requirement_count=len(values),
        feature_dim=catalog.feature_dim,
    )

    similarities = catalog.embeddings @ text_features.T
    alpha = np.float32(resolved.similarity_threshold)
    full = np.clip(
        (similarities - alpha) / np.float32(1.0 - resolved.similarity_threshold),
        np.float32(0.0),
        _FLOAT32_MAX_SUPPORT,
    ).astype(np.float32, copy=False)
    top_k = resolved.top_k_per_requirement
    if top_k is not None and top_k < len(catalog):
        full = np.where(_deterministic_top_k(full, top_k), full, np.float32(0.0))
    anchor = np.float32(resolved.anchor_support_scale) * full
    return SupportMatrix(
        full=full,
        anchor=anchor,
        object_ids=catalog.object_ids,
        requirement_ids=tuple(item.id for item in values),
    )


def prepare_task(
    catalog: ObjectCatalog,
    requirements: Sequence[Requirement],
    requirement_embeddings: np.ndarray,
    *,
    embedding_space: str,
    config: SupportConfig | None = None,
) -> PreparedTask:
    started = time.perf_counter()
    space = str(embedding_space).strip()
    if space != catalog.embedding_space:
        raise ValueError(
            "Text/object embedding spaces do not match: "
            f"{space!r} != {catalog.embedding_space!r}."
        )
    values = tuple(requirements)
    weights = normalized_weights(values)
    entropy = task_entropy(values)
    resolved = config or SupportConfig()
    support = compute_support_matrix(
        catalog,
        values,
        requirement_embeddings,
        config=resolved,
    )
    return PreparedTask(
        catalog_id=catalog.catalog_id,
        embedding_space=space,
        requirements=values,
        support=support,
        weights=weights,
        entropy_bits=entropy,
        support_config=resolved,
        preparation_ms=(time.perf_counter() - started) * 1000.0,
    )


def effective_support(support: SupportMatrix, resident_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(resident_mask, dtype=bool).reshape(-1)
    if mask.shape != (support.full.shape[0],):
        raise ValueError("resident_mask must have one entry per object.")
    return np.where(mask[:, None], support.full, support.anchor)


def requirement_coverage(effective: np.ndarray) -> np.ndarray:
    values = np.asarray(effective, dtype=np.float64)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError(
            "effective support must be a finite [objects, requirements] matrix."
        )
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("effective support values must lie in [0, 1].")
    return 1.0 - np.prod(1.0 - values, axis=0)


def _validated_survival_inputs(
    support: SupportMatrix,
    resident_mask: np.ndarray,
    requirements: Sequence[Requirement],
    coverage_floor: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    values = tuple(requirements)
    if tuple(item.id for item in values) != support.requirement_ids:
        raise ValueError(
            "Support matrix requirement order does not match requirements."
        )
    # Besides validating the weights, this preserves the existing requirement
    # contract (at least one requirement, unique IDs, and positive total weight).
    weights = normalized_weights(values)

    mask = np.asarray(resident_mask, dtype=bool).reshape(-1)
    if mask.shape != (support.full.shape[0],):
        raise ValueError("resident_mask must have one entry per object.")

    epsilon = float(coverage_floor)
    if not math.isfinite(epsilon) or not 0.0 < epsilon <= 1.0:
        raise ValueError("coverage_floor must be finite and lie in (0, 1].")
    return mask, weights, epsilon


def _survival_coverages(
    support: SupportMatrix,
    resident_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    full_coverage = requirement_coverage(support.full)
    resident_coverage = requirement_coverage(
        effective_support(support, resident_mask)
    )
    # The SupportMatrix invariant gives resident_coverage <= full_coverage.
    # Clamp only sub-ULP monotonicity violations from the product reduction.
    resident_coverage = np.minimum(resident_coverage, full_coverage)
    return full_coverage, resident_coverage


def requirement_survival_ratios(
    support: SupportMatrix,
    resident_mask: np.ndarray,
    requirements: Sequence[Requirement],
    *,
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR,
) -> np.ndarray:
    """Return requirement-wise support survival relative to Full residency.

    The result is ``(c_r(S) + epsilon) / (c_r(V) + epsilon)`` in requirement
    order.  It is exactly one for Full residency and also for requirements that
    have no support even in the Full reference state.
    """

    mask, _weights, epsilon = _validated_survival_inputs(
        support, resident_mask, requirements, coverage_floor
    )
    full_coverage, resident_coverage = _survival_coverages(support, mask)
    ratios = (resident_coverage + epsilon) / (full_coverage + epsilon)
    return np.minimum(ratios, 1.0)


def survival_divergence(
    support: SupportMatrix,
    resident_mask: np.ndarray,
    requirements: Sequence[Requirement],
    *,
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR,
) -> float:
    """Compute weighted base-2 log-survival divergence from Full residency."""

    mask, weights, epsilon = _validated_survival_inputs(
        support, resident_mask, requirements, coverage_floor
    )
    full_coverage, resident_coverage = _survival_coverages(support, mask)
    erased = np.maximum(full_coverage - resident_coverage, 0.0)
    log_surprisal = np.log1p(erased / (resident_coverage + epsilon)) * _INV_LN_2
    return float(np.dot(weights, log_surprisal))


def treib_information(
    support: SupportMatrix,
    resident_mask: np.ndarray,
    requirements: Sequence[Requirement],
) -> float:
    """Legacy ``H(Y) * weighted_coverage`` score for linear ablations."""

    values = tuple(requirements)
    if tuple(item.id for item in values) != support.requirement_ids:
        raise ValueError(
            "Support matrix requirement order does not match requirements."
        )
    coverage = requirement_coverage(effective_support(support, resident_mask))
    return float(task_entropy(values) * np.dot(normalized_weights(values), coverage))


def _failure_without_each_object(effective: np.ndarray) -> np.ndarray:
    factors = 1.0 - np.asarray(effective, dtype=np.float64)
    is_zero = factors == 0.0
    zero_count = np.sum(is_zero, axis=0)
    nonzero_product = np.prod(np.where(is_zero, 1.0, factors), axis=0)
    result = np.zeros_like(factors)
    no_zero = zero_count == 0
    if np.any(no_zero):
        result[:, no_zero] = nonzero_product[no_zero][None, :] / factors[:, no_zero]
    one_zero = zero_count == 1
    if np.any(one_zero):
        result[:, one_zero] = np.where(
            is_zero[:, one_zero], nonzero_product[one_zero][None, :], 0.0
        )
    return result


def all_push_losses(
    support: SupportMatrix,
    resident_mask: np.ndarray,
    requirements: Sequence[Requirement],
) -> np.ndarray:
    """Legacy linear-TREIB loss for pushing every resident object."""

    values = tuple(requirements)
    if tuple(item.id for item in values) != support.requirement_ids:
        raise ValueError(
            "Support matrix requirement order does not match requirements."
        )
    mask = np.asarray(resident_mask, dtype=bool).reshape(-1)
    effective = effective_support(support, mask)
    other_failure = _failure_without_each_object(effective)
    delta = (
        support.full.astype(np.float64) - support.anchor.astype(np.float64)
    ) * other_failure
    losses = task_entropy(values) * (delta @ normalized_weights(values))
    return np.where(mask, losses, np.inf)


def all_survival_push_losses(
    support: SupportMatrix,
    resident_mask: np.ndarray,
    requirements: Sequence[Requirement],
    *,
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR,
) -> np.ndarray:
    """Return exact log-survival loss for pushing each resident payload.

    Non-resident rows receive ``+inf`` so the result can be used directly as a
    masked reverse-greedy priority vector.
    """

    mask, weights, epsilon = _validated_survival_inputs(
        support, resident_mask, requirements, coverage_floor
    )
    effective = effective_support(support, mask)
    coverage = requirement_coverage(effective)
    other_failure = _failure_without_each_object(effective)
    delta = (
        support.full.astype(np.float64) - support.anchor.astype(np.float64)
    ) * other_failure
    delta = np.minimum(np.maximum(delta, 0.0), coverage[None, :])
    next_coverage = np.maximum(coverage[None, :] - delta, 0.0)
    marginal = np.log1p(delta / (next_coverage + epsilon)) * _INV_LN_2
    losses = marginal @ weights
    losses = np.maximum(losses, 0.0)
    return np.where(mask, losses, np.inf)


def all_pull_gains(
    support: SupportMatrix,
    resident_mask: np.ndarray,
    requirements: Sequence[Requirement],
) -> np.ndarray:
    """Legacy linear-TREIB gain for pulling every remote object."""

    values = tuple(requirements)
    if tuple(item.id for item in values) != support.requirement_ids:
        raise ValueError(
            "Support matrix requirement order does not match requirements."
        )
    mask = np.asarray(resident_mask, dtype=bool).reshape(-1)
    effective = effective_support(support, mask)
    other_failure = _failure_without_each_object(effective)
    delta = (
        support.full.astype(np.float64) - support.anchor.astype(np.float64)
    ) * other_failure
    gains = task_entropy(values) * (delta @ normalized_weights(values))
    return np.where(mask, -np.inf, gains)


def all_survival_pull_gains(
    support: SupportMatrix,
    resident_mask: np.ndarray,
    requirements: Sequence[Requirement],
    *,
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR,
) -> np.ndarray:
    """Return exact reduction in log-survival divergence from each Pull.

    Resident rows receive ``-inf`` so the result can be used directly as a
    masked Pull-gain vector.
    """

    mask, weights, epsilon = _validated_survival_inputs(
        support, resident_mask, requirements, coverage_floor
    )
    effective = effective_support(support, mask)
    coverage = requirement_coverage(effective)
    other_failure = _failure_without_each_object(effective)
    delta = (
        support.full.astype(np.float64) - support.anchor.astype(np.float64)
    ) * other_failure
    delta = np.minimum(np.maximum(delta, 0.0), (1.0 - coverage)[None, :])
    marginal = np.log1p(delta / (coverage[None, :] + epsilon)) * _INV_LN_2
    gains = marginal @ weights
    gains = np.maximum(gains, 0.0)
    return np.where(mask, -np.inf, gains)
