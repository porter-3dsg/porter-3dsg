from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

import numpy as np

from .catalog import ObjectCatalog, ResidencyState
from .support import (
    DEFAULT_COVERAGE_FLOOR,
    PreparedTask,
    effective_support,
    requirement_coverage,
)
from .types import PushDecision, ScheduleConstraints, TargetSelection

_TOLERANCE = 1e-12
_LOG_2 = math.log(2.0)


@runtime_checkable
class ResidencyPolicy(Protocol):
    """Interface for policies that select the target set of local payloads."""

    @property
    def name(self) -> str: ...

    def select(
        self,
        catalog: ObjectCatalog,
        state: ResidencyState,
        task: PreparedTask,
        constraints: ScheduleConstraints,
        *,
        trace: bool = False,
    ) -> TargetSelection: ...


class _NoisyOrState:
    """Incremental, zero-safe Noisy-OR state for Full -> Anchor transitions.

    We keep ``sum(log(1 - support))`` rather than a raw product.  A product
    that underflows to zero cannot recover after enough objects are evicted;
    the log representation can.  Exact unit support is tracked separately.
    """

    __slots__ = (
        "_anchor",
        "_delta",
        "_delta_over_full_failure",
        "_full",
        "_log_nonzero_failure",
        "_weights",
        "_zero_count",
    )

    def __init__(self, task: PreparedTask) -> None:
        full = task.support.full
        anchor = task.support.anchor
        factors = 1.0 - full.astype(np.float64)
        positive = factors > 0.0
        logs = np.zeros_like(factors)
        np.log(factors, out=logs, where=positive)
        delta = full.astype(np.float64) - anchor.astype(np.float64)
        delta_over_full_failure = np.zeros_like(delta)
        np.divide(
            delta,
            factors,
            out=delta_over_full_failure,
            where=positive,
        )

        self._full = full
        self._anchor = anchor
        self._delta = delta
        self._delta_over_full_failure = delta_over_full_failure
        self._zero_count = np.sum(~positive, axis=0, dtype=np.int64)
        self._log_nonzero_failure = np.sum(logs, axis=0, dtype=np.float64)
        self._weights = np.asarray(
            task.weights,
            dtype=np.float64,
        )

    def failure(self) -> np.ndarray:
        failure = np.zeros_like(self._log_nonzero_failure)
        no_zero = self._zero_count == 0
        np.exp(
            self._log_nonzero_failure,
            out=failure,
            where=no_zero,
        )
        return failure

    def coverage(self) -> np.ndarray:
        return np.clip(1.0 - self.failure(), 0.0, 1.0)

    def weighted_coverage(self) -> float:
        return float(np.dot(self._weights, self.coverage()))

    def marginal_losses(self, rows: np.ndarray) -> np.ndarray:
        """Compute exact marginal weighted-coverage losses for resident rows."""

        drops = self.marginal_support_drops(rows)
        return np.maximum(drops @ self._weights, 0.0)

    def marginal_support_drops(self, rows: np.ndarray) -> np.ndarray:
        """Return exact ``delta[v, r]`` for Full -> Anchor transitions.

        The returned matrix keeps the requirement axis intact so objectives
        can calibrate the same absolute support drop differently depending on
        each requirement's remaining coverage.
        """

        selected = np.asarray(rows, dtype=np.int64).reshape(-1)
        if selected.size == 0:
            return np.empty((0, self._weights.size), dtype=np.float64)

        drops = np.zeros((selected.size, self._weights.size), dtype=np.float64)

        no_zero_columns = np.flatnonzero(self._zero_count == 0)
        if no_zero_columns.size:
            failure = np.exp(self._log_nonzero_failure[no_zero_columns])
            drops[:, no_zero_columns] = (
                self._delta_over_full_failure[selected][:, no_zero_columns]
                * failure[None, :]
            )

        one_zero_columns = np.flatnonzero(self._zero_count == 1)
        if one_zero_columns.size:
            zero_owner = self._full[selected][:, one_zero_columns] == 1.0
            failure = np.exp(self._log_nonzero_failure[one_zero_columns])
            drops[:, one_zero_columns] = (
                self._delta[selected][:, one_zero_columns] * zero_owner
            ) * failure[None, :]

        # Numerical noise must not make a marginal negative or larger than
        # the currently available coverage.
        return np.clip(drops, 0.0, self.coverage()[None, :])

    def evict(self, row: int) -> None:
        old_factors = 1.0 - self._full[row].astype(np.float64)
        new_factors = 1.0 - self._anchor[row].astype(np.float64)
        old_positive = old_factors > 0.0
        new_positive = new_factors > 0.0

        old_logs = np.zeros_like(old_factors)
        new_logs = np.zeros_like(new_factors)
        np.log(old_factors, out=old_logs, where=old_positive)
        np.log(new_factors, out=new_logs, where=new_positive)
        self._log_nonzero_failure += new_logs - old_logs
        self._zero_count += (~new_positive).astype(np.int64)
        self._zero_count -= (~old_positive).astype(np.int64)


def _validate_inputs(
    catalog: ObjectCatalog,
    state: ResidencyState,
    task: PreparedTask,
    constraints: ScheduleConstraints,
) -> None:
    if not isinstance(catalog, ObjectCatalog):
        raise TypeError("catalog must be an ObjectCatalog.")
    if not isinstance(state, ResidencyState):
        raise TypeError("state must be a ResidencyState.")
    if not isinstance(task, PreparedTask):
        raise TypeError("task must be a PreparedTask.")
    if not isinstance(constraints, ScheduleConstraints):
        raise TypeError("constraints must be ScheduleConstraints.")
    if task.catalog_id != catalog.catalog_id:
        raise ValueError("PreparedTask was compiled for a different ObjectCatalog.")
    if task.embedding_space != catalog.embedding_space:
        raise ValueError(
            "PreparedTask and ObjectCatalog embedding spaces do not match."
        )
    if task.support.object_ids != catalog.object_ids:
        raise ValueError("PreparedTask support rows do not match catalog object order.")
    if task.support.requirement_ids != tuple(item.id for item in task.requirements):
        raise ValueError("PreparedTask support columns do not match requirement order.")


def _linear_trace_item(
    *,
    catalog: ObjectCatalog,
    row: int,
    marginal_coverage_loss: float,
    retained_weighted_coverage: float,
    full_weighted_coverage: float,
    entropy_bits: float,
) -> PushDecision:
    size = int(catalog.payload_nbytes[row])
    cumulative_coverage_loss = max(
        0.0, full_weighted_coverage - retained_weighted_coverage
    )
    fraction = (
        0.0
        if full_weighted_coverage <= 0.0
        else cumulative_coverage_loss / full_weighted_coverage
    )
    marginal_information_loss = entropy_bits * marginal_coverage_loss
    retained_information = entropy_bits * retained_weighted_coverage
    cumulative_information_loss_bits = entropy_bits * cumulative_coverage_loss
    return PushDecision(
        object_id=catalog.object_ids[row],
        payload_bytes=size,
        marginal_information_loss=float(marginal_information_loss),
        loss_per_byte=float(marginal_information_loss) / float(size),
        retained_information=float(retained_information),
        cumulative_information_loss_bits=float(cumulative_information_loss_bits),
        cumulative_loss_fraction=float(fraction),
        marginal_coverage_loss=float(marginal_coverage_loss),
        coverage_loss_per_byte=float(marginal_coverage_loss) / float(size),
        retained_weighted_coverage=float(retained_weighted_coverage),
        cumulative_coverage_loss=float(cumulative_coverage_loss),
    )


class LinearCoverageResidencyPolicy:
    """Legacy linear-coverage selector retained as an ablation baseline.

    Selection intentionally starts from virtual Keep-All.  ``state`` affects
    current metrics and later reconciliation, but not the target itself.  This
    preserves Eraser's task-conditioned target semantics while keeping the
    policy mapper- and transfer-backend-agnostic.
    """

    name = "porter_linear_coverage"

    def select(
        self,
        catalog: ObjectCatalog,
        state: ResidencyState,
        task: PreparedTask,
        constraints: ScheduleConstraints,
        *,
        trace: bool = False,
    ) -> TargetSelection:
        _validate_inputs(catalog, state, task, constraints)

        bits_constraint_vacuous = (
            task.entropy_bits == 0.0
            and constraints.max_information_loss_bits is not None
        )
        if (
            bits_constraint_vacuous
            and constraints.max_information_loss_fraction is None
        ):
            raise ValueError(
                "max_information_loss_bits is vacuous when task entropy is zero; "
                "provide max_information_loss_fraction as the information guard."
            )

        count = len(catalog)
        sizes = catalog.payload_nbytes
        current_mask, _remote_mask = state.masks(catalog)
        target_mask = np.ones(count, dtype=bool)
        target_bytes = catalog.total_payload_nbytes
        current_bytes = int(np.sum(sizes[current_mask], dtype=np.int64))

        noisy_or = _NoisyOrState(task)
        full_coverage = noisy_or.coverage()
        full_weighted_coverage = noisy_or.weighted_coverage()
        retained_weighted_coverage = full_weighted_coverage
        full_information = task.entropy_bits * full_weighted_coverage
        current_coverage = requirement_coverage(
            effective_support(task.support, current_mask)
        )
        current_weighted_coverage = float(np.dot(task.weights, current_coverage))
        current_information = task.entropy_bits * current_weighted_coverage

        delta = task.support.full - task.support.anchor
        positive_bytes = sizes > 0
        positive_weight = task.weights > 0.0
        informative = np.any(delta[:, positive_weight] > 0.0, axis=1)
        structural_rows = np.flatnonzero(positive_bytes & ~informative)
        active_rows = np.flatnonzero(positive_bytes & informative)
        active_alive = np.ones(active_rows.size, dtype=bool)
        structural_cursor = 0

        decisions: list[PushDecision] = []
        feasible = True
        reason = "ok"
        active_rounds = 0
        structural_evictions = 0
        structural_batch_operations = 0

        while True:
            budget = constraints.budget_bytes
            budget_satisfied = budget is None or target_bytes <= budget
            if budget is not None and budget_satisfied:
                break

            best_slot: int | None = None
            best_row: int | None = None
            best_coverage_loss = float("inf")
            best_ratio = float("inf")

            alive_slots = np.flatnonzero(active_alive)
            if alive_slots.size:
                candidate_rows = active_rows[alive_slots]
                coverage_losses = noisy_or.marginal_losses(candidate_rows)
                next_weighted_coverage = np.maximum(
                    0.0, retained_weighted_coverage - coverage_losses
                )
                cumulative_coverage_loss = np.maximum(
                    0.0,
                    full_weighted_coverage - next_weighted_coverage,
                )
                cumulative_bits = task.entropy_bits * cumulative_coverage_loss
                if full_weighted_coverage <= 0.0:
                    cumulative_fraction = np.zeros_like(cumulative_coverage_loss)
                else:
                    cumulative_fraction = (
                        cumulative_coverage_loss / full_weighted_coverage
                    )

                allowed = np.ones(candidate_rows.size, dtype=bool)
                if constraints.max_information_loss_bits is not None:
                    allowed &= (
                        cumulative_bits
                        <= constraints.max_information_loss_bits + _TOLERANCE
                    )
                if constraints.max_information_loss_fraction is not None:
                    allowed &= (
                        cumulative_fraction
                        <= constraints.max_information_loss_fraction + _TOLERANCE
                    )

                # H(Y) is a task-wide constant, so coverage loss / byte gives
                # the same multi-requirement ordering as TREIB bits / byte and
                # remains meaningful for the H(Y) == 0 single-requirement case.
                ratios = coverage_losses / sizes[candidate_rows].astype(np.float64)
                priorities = np.where(allowed, ratios, np.inf)
                candidate_index = int(np.argmin(priorities))
                if np.isfinite(priorities[candidate_index]):
                    best_slot = int(alive_slots[candidate_index])
                    best_row = int(candidate_rows[candidate_index])
                    best_coverage_loss = float(coverage_losses[candidate_index])
                    best_ratio = float(priorities[candidate_index])

            # Structurally zero rows have permanent loss 0 and do not alter the
            # failure state.  Batch their canonical prefix whenever no active
            # zero-loss candidate must be interleaved by ID.
            structural_end = len(structural_rows)
            if best_row is not None and best_ratio <= 0.0:
                structural_end = int(
                    np.searchsorted(structural_rows, best_row, side="left")
                )
            if structural_cursor < structural_end:
                candidates = structural_rows[structural_cursor:structural_end]
                take = int(candidates.size)
                if budget is not None:
                    bytes_to_release = target_bytes - budget
                    cumulative = np.cumsum(sizes[candidates], dtype=np.int64)
                    take = min(
                        take,
                        int(np.searchsorted(cumulative, bytes_to_release, side="left"))
                        + 1,
                    )
                selected = candidates[:take]
                target_mask[selected] = False
                target_bytes -= int(np.sum(sizes[selected], dtype=np.int64))
                structural_cursor += take
                structural_evictions += take
                structural_batch_operations += 1
                if trace:
                    decisions.extend(
                        _linear_trace_item(
                            catalog=catalog,
                            row=int(row),
                            marginal_coverage_loss=0.0,
                            retained_weighted_coverage=retained_weighted_coverage,
                            full_weighted_coverage=full_weighted_coverage,
                            entropy_bits=task.entropy_bits,
                        )
                        for row in selected
                    )
                continue

            if best_row is not None and best_slot is not None:
                target_mask[best_row] = False
                target_bytes -= int(sizes[best_row])
                noisy_or.evict(best_row)
                retained_weighted_coverage = noisy_or.weighted_coverage()
                active_alive[best_slot] = False
                active_rounds += 1
                if trace:
                    decisions.append(
                        _linear_trace_item(
                            catalog=catalog,
                            row=best_row,
                            marginal_coverage_loss=best_coverage_loss,
                            retained_weighted_coverage=retained_weighted_coverage,
                            full_weighted_coverage=full_weighted_coverage,
                            entropy_bits=task.entropy_bits,
                        )
                    )
                continue

            if structural_cursor < len(structural_rows):
                # This can only happen at a zero-loss tie in which the active
                # row had the lower canonical ID; it will be reconsidered next.
                continue

            if budget is not None and not budget_satisfied:
                feasible = False
                reason = (
                    "greedy_path_blocked_by_information_limit"
                    if np.any(active_alive)
                    else "no_positive_byte_candidate"
                )
            break

        # Zero-weight-only objects are safely batchable because they never
        # affect TREIB or ordering, but users still expect diagnostic coverage
        # for *all* requirements.  Recompute the final coverage once from the
        # target mask so those zero-weight columns are not reported as Full.
        target_coverage = requirement_coverage(
            effective_support(task.support, target_mask)
        )
        target_weighted_coverage = float(np.dot(task.weights, target_coverage))
        coverage_loss = max(0.0, full_weighted_coverage - target_weighted_coverage)
        target_information = task.entropy_bits * target_weighted_coverage
        information_loss_bits = task.entropy_bits * coverage_loss
        information_loss_fraction = (
            0.0
            if full_weighted_coverage <= 0.0
            else coverage_loss / full_weighted_coverage
        )
        target_ids = tuple(
            object_id
            for row, object_id in enumerate(catalog.object_ids)
            if target_mask[row]
        )

        return TargetSelection(
            policy=self.name,
            target_local_ids=target_ids,
            full_information=float(full_information),
            current_information=float(current_information),
            target_information=float(target_information),
            information_loss_bits=float(information_loss_bits),
            information_loss_fraction=float(information_loss_fraction),
            current_payload_bytes=int(current_bytes),
            target_payload_bytes=int(target_bytes),
            budget_bytes=constraints.budget_bytes,
            max_information_loss_bits=constraints.max_information_loss_bits,
            max_information_loss_fraction=constraints.max_information_loss_fraction,
            feasible=bool(feasible),
            reason=reason,
            full_coverage=tuple(float(value) for value in full_coverage),
            target_coverage=tuple(float(value) for value in target_coverage),
            push_trace=tuple(decisions),
            statistics={
                "backend": "incremental_vectorized",
                "object_count": count,
                "requirement_count": len(task.requirements),
                "target_object_count": len(target_ids),
                "positive_byte_candidates": int(np.count_nonzero(positive_bytes)),
                "structural_zero_candidates": int(structural_rows.size),
                "structural_zero_evictions": structural_evictions,
                "structural_batch_operations": structural_batch_operations,
                "active_candidates": int(active_rows.size),
                "active_greedy_rounds": active_rounds,
                "trace_enabled": bool(trace),
                "full_weighted_coverage": float(full_weighted_coverage),
                "current_weighted_coverage": float(current_weighted_coverage),
                "target_weighted_coverage": float(target_weighted_coverage),
                "coverage_loss": float(coverage_loss),
                "bits_constraint_vacuous": bool(bits_constraint_vacuous),
                "decision_metric": "marginal_weighted_coverage_loss_per_byte",
            },
        )


def _validate_coverage_floor(value: float) -> float:
    floor = float(value)
    if not math.isfinite(floor) or not 0.0 < floor <= 1.0:
        raise ValueError("coverage_floor must be finite and lie in (0, 1].")
    return floor


def _survival_divergence(
    coverage: np.ndarray,
    full_coverage: np.ndarray,
    weights: np.ndarray,
    coverage_floor: float,
) -> float:
    """Weighted negative log support-survival in bits."""

    current = np.asarray(coverage, dtype=np.float64)
    full = np.asarray(full_coverage, dtype=np.float64)
    ratios = (current + coverage_floor) / (full + coverage_floor)
    # Both arrays originate from the same Full/Anchor support kernel.  Clip
    # only round-off above one; unsupported requirements correctly give 1.
    ratios = np.clip(ratios, np.finfo(np.float64).tiny, 1.0)
    positive = weights > 0.0
    if not np.any(positive):  # PreparedTask rejects this, kept for robustness.
        return 0.0
    value = -np.dot(weights[positive], np.log(ratios[positive])) / _LOG_2
    return max(0.0, float(value))


def _geometric_survival(divergence_bits: float) -> float:
    return float(np.exp(-_LOG_2 * max(0.0, divergence_bits)))


def _survival_loss_fraction(divergence_bits: float) -> float:
    # -expm1 is accurate for small losses and naturally saturates at one.
    return float(-np.expm1(-_LOG_2 * max(0.0, divergence_bits)))


def _survival_trace_item(
    *,
    catalog: ObjectCatalog,
    row: int,
    marginal_information_loss: float,
    cumulative_divergence_bits: float,
    marginal_coverage_loss: float,
    retained_weighted_coverage: float,
    full_weighted_coverage: float,
) -> PushDecision:
    size = int(catalog.payload_nbytes[row])
    cumulative_coverage_loss = max(
        0.0, full_weighted_coverage - retained_weighted_coverage
    )
    return PushDecision(
        object_id=catalog.object_ids[row],
        payload_bytes=size,
        marginal_information_loss=float(marginal_information_loss),
        loss_per_byte=float(marginal_information_loss) / float(size),
        retained_information=_geometric_survival(cumulative_divergence_bits),
        cumulative_information_loss_bits=float(cumulative_divergence_bits),
        cumulative_loss_fraction=_survival_loss_fraction(
            cumulative_divergence_bits
        ),
        marginal_coverage_loss=float(marginal_coverage_loss),
        coverage_loss_per_byte=float(marginal_coverage_loss) / float(size),
        retained_weighted_coverage=float(retained_weighted_coverage),
        cumulative_coverage_loss=float(cumulative_coverage_loss),
    )


class TreibResidencyPolicy:
    """Fast reverse-greedy Task-Requirement Erasure IB selector.

    The policy implements the log-survival objective from the PORTER method:
    each candidate is ranked by its marginal erasure cross-entropy per byte.
    Selection starts from virtual Keep-All, so the task-conditioned target is
    independent of the current physical placement; ``state`` is used only for
    current metrics and subsequent Push/Pull reconciliation.
    """

    __slots__ = ("_coverage_floor",)

    name = "porter_treib_log_survival"

    def __init__(self, *, coverage_floor: float = DEFAULT_COVERAGE_FLOOR) -> None:
        self._coverage_floor = _validate_coverage_floor(coverage_floor)

    @property
    def coverage_floor(self) -> float:
        return self._coverage_floor

    def select(
        self,
        catalog: ObjectCatalog,
        state: ResidencyState,
        task: PreparedTask,
        constraints: ScheduleConstraints,
        *,
        trace: bool = False,
    ) -> TargetSelection:
        _validate_inputs(catalog, state, task, constraints)

        count = len(catalog)
        sizes = catalog.payload_nbytes
        weights = np.asarray(task.weights, dtype=np.float64)
        current_mask, _remote_mask = state.masks(catalog)
        target_mask = np.ones(count, dtype=bool)
        target_bytes = catalog.total_payload_nbytes
        current_bytes = int(np.sum(sizes[current_mask], dtype=np.int64))

        noisy_or = _NoisyOrState(task)
        full_coverage = noisy_or.coverage()
        full_weighted_coverage = float(np.dot(weights, full_coverage))
        retained_weighted_coverage = full_weighted_coverage
        current_coverage = requirement_coverage(
            effective_support(task.support, current_mask)
        )
        current_weighted_coverage = float(np.dot(weights, current_coverage))
        current_divergence = _survival_divergence(
            current_coverage,
            full_coverage,
            weights,
            self._coverage_floor,
        )
        target_divergence = 0.0

        delta = task.support.full - task.support.anchor
        positive_bytes = sizes > 0
        positive_weight = weights > 0.0
        informative = np.any(delta[:, positive_weight] > 0.0, axis=1)
        structural_rows = np.flatnonzero(positive_bytes & ~informative)
        active_rows = np.flatnonzero(positive_bytes & informative)
        active_alive = np.ones(active_rows.size, dtype=bool)
        structural_cursor = 0

        decisions: list[PushDecision] = []
        feasible = True
        reason = "ok"
        active_rounds = 0
        structural_evictions = 0
        structural_batch_operations = 0

        while True:
            budget = constraints.budget_bytes
            budget_satisfied = budget is None or target_bytes <= budget
            if budget is not None and budget_satisfied:
                break

            best_slot: int | None = None
            best_row: int | None = None
            best_information_loss = float("inf")
            best_coverage_loss = float("inf")
            best_ratio = float("inf")

            alive_slots = np.flatnonzero(active_alive)
            if alive_slots.size:
                candidate_rows = active_rows[alive_slots]
                marginal_drops = noisy_or.marginal_support_drops(candidate_rows)
                coverage = noisy_or.coverage()
                next_coverage = np.maximum(
                    coverage[None, :] - marginal_drops,
                    0.0,
                )
                # log((c+eps)/(c-delta+eps)) is evaluated as log1p to
                # preserve precision when delta is small.
                per_requirement_loss = np.log1p(
                    marginal_drops
                    / (next_coverage + self._coverage_floor)
                ) / _LOG_2
                information_losses = np.maximum(
                    per_requirement_loss @ weights,
                    0.0,
                )
                coverage_losses = np.maximum(marginal_drops @ weights, 0.0)
                next_divergence = target_divergence + information_losses
                next_fraction = -np.expm1(-_LOG_2 * next_divergence)

                allowed = np.ones(candidate_rows.size, dtype=bool)
                if constraints.max_information_loss_bits is not None:
                    allowed &= (
                        next_divergence
                        <= constraints.max_information_loss_bits + _TOLERANCE
                    )
                if constraints.max_information_loss_fraction is not None:
                    allowed &= (
                        next_fraction
                        <= constraints.max_information_loss_fraction + _TOLERANCE
                    )

                ratios = information_losses / sizes[candidate_rows].astype(
                    np.float64
                )
                priorities = np.where(allowed, ratios, np.inf)
                candidate_index = int(np.argmin(priorities))
                if np.isfinite(priorities[candidate_index]):
                    best_slot = int(alive_slots[candidate_index])
                    best_row = int(candidate_rows[candidate_index])
                    best_information_loss = float(
                        information_losses[candidate_index]
                    )
                    best_coverage_loss = float(coverage_losses[candidate_index])
                    best_ratio = float(priorities[candidate_index])

            # Permanently zero-loss rows never alter Noisy-OR state and can be
            # processed as a canonical batch.  An active zero-loss row is
            # interleaved by stable catalog order to preserve determinism.
            structural_end = len(structural_rows)
            if best_row is not None and best_ratio <= 0.0:
                structural_end = int(
                    np.searchsorted(structural_rows, best_row, side="left")
                )
            if structural_cursor < structural_end:
                candidates = structural_rows[structural_cursor:structural_end]
                take = int(candidates.size)
                if budget is not None:
                    bytes_to_release = target_bytes - budget
                    cumulative = np.cumsum(sizes[candidates], dtype=np.int64)
                    take = min(
                        take,
                        int(np.searchsorted(cumulative, bytes_to_release, side="left"))
                        + 1,
                    )
                selected = candidates[:take]
                target_mask[selected] = False
                target_bytes -= int(np.sum(sizes[selected], dtype=np.int64))
                structural_cursor += take
                structural_evictions += take
                structural_batch_operations += 1
                if trace:
                    decisions.extend(
                        _survival_trace_item(
                            catalog=catalog,
                            row=int(row),
                            marginal_information_loss=0.0,
                            cumulative_divergence_bits=target_divergence,
                            marginal_coverage_loss=0.0,
                            retained_weighted_coverage=retained_weighted_coverage,
                            full_weighted_coverage=full_weighted_coverage,
                        )
                        for row in selected
                    )
                continue

            if best_row is not None and best_slot is not None:
                target_mask[best_row] = False
                target_bytes -= int(sizes[best_row])
                noisy_or.evict(best_row)
                retained_coverage = noisy_or.coverage()
                retained_weighted_coverage = float(
                    np.dot(weights, retained_coverage)
                )
                # Recompute from state rather than summing marginals so long
                # eviction sequences do not accumulate floating-point drift.
                target_divergence = _survival_divergence(
                    retained_coverage,
                    full_coverage,
                    weights,
                    self._coverage_floor,
                )
                active_alive[best_slot] = False
                active_rounds += 1
                if trace:
                    decisions.append(
                        _survival_trace_item(
                            catalog=catalog,
                            row=best_row,
                            marginal_information_loss=best_information_loss,
                            cumulative_divergence_bits=target_divergence,
                            marginal_coverage_loss=best_coverage_loss,
                            retained_weighted_coverage=retained_weighted_coverage,
                            full_weighted_coverage=full_weighted_coverage,
                        )
                    )
                continue

            if structural_cursor < len(structural_rows):
                continue

            if budget is not None and not budget_satisfied:
                feasible = False
                reason = (
                    "greedy_path_blocked_by_information_limit"
                    if np.any(active_alive)
                    else "no_positive_byte_candidate"
                )
            break

        # Recompute all diagnostic columns once, including zero-weight ones
        # that may have been removed in the structural batch.
        target_coverage = requirement_coverage(
            effective_support(task.support, target_mask)
        )
        target_weighted_coverage = float(np.dot(weights, target_coverage))
        coverage_loss = max(
            0.0, full_weighted_coverage - target_weighted_coverage
        )
        target_divergence = _survival_divergence(
            target_coverage,
            full_coverage,
            weights,
            self._coverage_floor,
        )
        current_geometric_survival = _geometric_survival(current_divergence)
        target_geometric_survival = _geometric_survival(target_divergence)
        information_loss_fraction = _survival_loss_fraction(target_divergence)
        target_ids = tuple(
            object_id
            for row, object_id in enumerate(catalog.object_ids)
            if target_mask[row]
        )

        return TargetSelection(
            policy=self.name,
            target_local_ids=target_ids,
            # Compatibility fields expose normalized geometric support
            # survival; the explicit erasure quantity remains in bits below.
            full_information=1.0,
            current_information=float(current_geometric_survival),
            target_information=float(target_geometric_survival),
            information_loss_bits=float(target_divergence),
            information_loss_fraction=float(information_loss_fraction),
            current_payload_bytes=int(current_bytes),
            target_payload_bytes=int(target_bytes),
            budget_bytes=constraints.budget_bytes,
            max_information_loss_bits=constraints.max_information_loss_bits,
            max_information_loss_fraction=constraints.max_information_loss_fraction,
            feasible=bool(feasible),
            reason=reason,
            full_coverage=tuple(float(value) for value in full_coverage),
            target_coverage=tuple(float(value) for value in target_coverage),
            push_trace=tuple(decisions),
            statistics={
                "backend": "incremental_vectorized",
                "objective": "task_requirement_erasure_cross_entropy",
                "metric_version": 2,
                "coverage_floor": float(self._coverage_floor),
                "object_count": count,
                "requirement_count": len(task.requirements),
                "target_object_count": len(target_ids),
                "positive_byte_candidates": int(np.count_nonzero(positive_bytes)),
                "structural_zero_candidates": int(structural_rows.size),
                "structural_zero_evictions": structural_evictions,
                "structural_batch_operations": structural_batch_operations,
                "active_candidates": int(active_rows.size),
                "active_greedy_rounds": active_rounds,
                "trace_enabled": bool(trace),
                "full_weighted_coverage": float(full_weighted_coverage),
                "current_weighted_coverage": float(current_weighted_coverage),
                "target_weighted_coverage": float(target_weighted_coverage),
                "coverage_loss": float(coverage_loss),
                "current_survival_divergence_bits": float(current_divergence),
                "target_survival_divergence_bits": float(target_divergence),
                "current_geometric_survival": float(current_geometric_survival),
                "target_geometric_survival": float(target_geometric_survival),
                "bits_constraint_vacuous": False,
                "decision_metric": (
                    "marginal_survival_divergence_bits_per_byte"
                ),
                "fraction_metric": "one_minus_weighted_geometric_survival",
                "information_field_metric": "weighted_geometric_survival",
            },
        )


# Descriptive alias for users who prefer the objective name over the paper's
# acronym.  Both names intentionally refer to the exact same implementation.
LogSurvivalResidencyPolicy = TreibResidencyPolicy


__all__ = [
    "DEFAULT_COVERAGE_FLOOR",
    "LinearCoverageResidencyPolicy",
    "LogSurvivalResidencyPolicy",
    "ResidencyPolicy",
    "TreibResidencyPolicy",
]
