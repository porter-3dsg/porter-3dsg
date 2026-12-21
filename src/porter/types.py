from __future__ import annotations

from dataclasses import dataclass, field
import math
import operator
from types import MappingProxyType
from typing import Any, Mapping, TypeAlias

import numpy as np

ObjectId: TypeAlias = str | int


def validate_object_id(value: Any, *, name: str = "object_id") -> ObjectId:
    """Validate an ID without silently changing the caller's dictionary key."""

    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(
            f"{name} must be a stable str or int, got {type(value).__name__}."
        )
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{name} must not be empty.")
    return value


def object_id_sort_key(value: ObjectId) -> tuple[int, int | str]:
    """Total order for the two supported ID types; ``1`` and ``"1"`` stay distinct."""

    resolved = validate_object_id(value)
    return (0, resolved) if isinstance(resolved, int) else (1, resolved)


def nonnegative_integer(value: Any, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a non-negative integer, not bool.")
    try:
        resolved = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be a non-negative integer.") from exc
    if resolved < 0:
        raise ValueError(f"{name} must be non-negative.")
    return int(resolved)


@dataclass(frozen=True, slots=True)
class Requirement:
    """One independently searchable requirement of the active task."""

    id: str
    text: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        requirement_id = str(self.id).strip()
        text = str(self.text).strip()
        weight = float(self.weight)
        if not requirement_id:
            raise ValueError("Requirement.id must be non-empty.")
        if not text:
            raise ValueError("Requirement.text must be non-empty.")
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError("Requirement.weight must be finite and non-negative.")
        object.__setattr__(self, "id", requirement_id)
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "weight", weight)


@dataclass(frozen=True, slots=True)
class SupportConfig:
    """How object/text cosine similarities become pseudo-support."""

    similarity_threshold: float = 0.2
    anchor_support_scale: float = 0.0
    top_k_per_requirement: int | None = 5

    def __post_init__(self) -> None:
        alpha = float(self.similarity_threshold)
        scale = float(self.anchor_support_scale)
        if not math.isfinite(alpha) or not -1.0 <= alpha < 1.0:
            raise ValueError("similarity_threshold must lie in [-1, 1).")
        if not math.isfinite(scale) or not 0.0 <= scale <= 1.0:
            raise ValueError("anchor_support_scale must lie in [0, 1].")
        top_k = self.top_k_per_requirement
        if top_k is not None:
            top_k = nonnegative_integer(top_k, name="top_k_per_requirement")
            if top_k == 0:
                raise ValueError("top_k_per_requirement must be positive.")
        object.__setattr__(self, "similarity_threshold", alpha)
        object.__setattr__(self, "anchor_support_scale", scale)
        object.__setattr__(self, "top_k_per_requirement", top_k)


@dataclass(frozen=True, slots=True)
class ScheduleConstraints:
    """At least one stopping rule for target-residency selection."""

    budget_bytes: int | None = None
    max_information_loss_bits: float | None = None
    max_information_loss_fraction: float | None = None

    def __post_init__(self) -> None:
        budget = self.budget_bytes
        bits = self.max_information_loss_bits
        fraction = self.max_information_loss_fraction
        if budget is not None:
            budget = nonnegative_integer(budget, name="budget_bytes")
        if bits is not None:
            bits = float(bits)
            if not math.isfinite(bits) or bits < 0.0:
                raise ValueError(
                    "max_information_loss_bits must be finite and non-negative."
                )
        if fraction is not None:
            fraction = float(fraction)
            if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
                raise ValueError("max_information_loss_fraction must lie in [0, 1].")
        if budget is None and bits is None and fraction is None:
            raise ValueError("At least one scheduling stopping rule must be provided.")
        object.__setattr__(self, "budget_bytes", budget)
        object.__setattr__(self, "max_information_loss_bits", bits)
        object.__setattr__(self, "max_information_loss_fraction", fraction)


@dataclass(frozen=True, slots=True)
class PushDecision:
    object_id: ObjectId
    payload_bytes: int
    marginal_information_loss: float
    loss_per_byte: float
    retained_information: float
    cumulative_information_loss_bits: float
    cumulative_loss_fraction: float
    marginal_coverage_loss: float = 0.0
    coverage_loss_per_byte: float = 0.0
    retained_weighted_coverage: float = 0.0
    cumulative_coverage_loss: float = 0.0


@dataclass(frozen=True, slots=True)
class TargetSelection:
    """A policy result before it is reconciled with physical residency."""

    policy: str
    target_local_ids: tuple[ObjectId, ...]
    full_information: float
    current_information: float
    target_information: float
    information_loss_bits: float
    information_loss_fraction: float
    current_payload_bytes: int
    target_payload_bytes: int
    budget_bytes: int | None
    max_information_loss_bits: float | None
    max_information_loss_fraction: float | None
    feasible: bool = True
    reason: str = "ok"
    full_coverage: tuple[float, ...] = ()
    target_coverage: tuple[float, ...] = ()
    push_trace: tuple[PushDecision, ...] = ()
    statistics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "statistics", MappingProxyType(dict(self.statistics)))


@dataclass(frozen=True, slots=True)
class SchedulePlan:
    """Immutable target plus logical and physical transfer deltas."""

    policy: str
    target_local_ids: tuple[ObjectId, ...]
    target_remote_ids: tuple[ObjectId, ...]
    current_local_ids: tuple[ObjectId, ...]
    current_remote_ids: tuple[ObjectId, ...]
    push_ids: tuple[ObjectId, ...]
    pull_ids: tuple[ObjectId, ...]
    upload_ids: tuple[ObjectId, ...]
    evict_only_ids: tuple[ObjectId, ...]
    full_information: float
    current_information: float
    target_information: float
    information_loss_bits: float
    information_loss_fraction: float
    current_payload_bytes: int
    target_payload_bytes: int
    budget_bytes: int | None
    max_information_loss_bits: float | None
    max_information_loss_fraction: float | None
    feasible: bool = True
    reason: str = "ok"
    full_coverage: tuple[float, ...] = ()
    target_coverage: tuple[float, ...] = ()
    push_trace: tuple[PushDecision, ...] = ()
    statistics: Mapping[str, Any] = field(default_factory=dict)
    timings_ms: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "statistics", MappingProxyType(dict(self.statistics)))
        object.__setattr__(
            self,
            "timings_ms",
            MappingProxyType(
                {str(key): float(value) for key, value in self.timings_ms.items()}
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        # ``dataclasses.asdict`` deep-copies every value.  Besides being wasteful,
        # that fails for ``MappingProxyType`` and is undesirable on Porter's hot
        # result path.  Build the small JSON-ready view explicitly instead.
        return {
            "policy": self.policy,
            "target_local_ids": list(self.target_local_ids),
            "target_remote_ids": list(self.target_remote_ids),
            "current_local_ids": list(self.current_local_ids),
            "current_remote_ids": list(self.current_remote_ids),
            "push_ids": list(self.push_ids),
            "pull_ids": list(self.pull_ids),
            "upload_ids": list(self.upload_ids),
            "evict_only_ids": list(self.evict_only_ids),
            "full_information": self.full_information,
            "current_information": self.current_information,
            "target_information": self.target_information,
            "information_loss_bits": self.information_loss_bits,
            "information_loss_fraction": self.information_loss_fraction,
            "current_payload_bytes": self.current_payload_bytes,
            "target_payload_bytes": self.target_payload_bytes,
            "budget_bytes": self.budget_bytes,
            "max_information_loss_bits": self.max_information_loss_bits,
            "max_information_loss_fraction": self.max_information_loss_fraction,
            "feasible": self.feasible,
            "reason": self.reason,
            "full_coverage": list(self.full_coverage),
            "target_coverage": list(self.target_coverage),
            "push_trace": [
                {
                    "object_id": item.object_id,
                    "payload_bytes": item.payload_bytes,
                    "marginal_information_loss": item.marginal_information_loss,
                    "loss_per_byte": item.loss_per_byte,
                    "retained_information": item.retained_information,
                    "cumulative_information_loss_bits": (
                        item.cumulative_information_loss_bits
                    ),
                    "cumulative_loss_fraction": item.cumulative_loss_fraction,
                    "marginal_coverage_loss": item.marginal_coverage_loss,
                    "coverage_loss_per_byte": item.coverage_loss_per_byte,
                    "retained_weighted_coverage": (item.retained_weighted_coverage),
                    "cumulative_coverage_loss": item.cumulative_coverage_loss,
                }
                for item in self.push_trace
            ],
            "statistics": dict(self.statistics),
            "timings_ms": dict(self.timings_ms),
        }
