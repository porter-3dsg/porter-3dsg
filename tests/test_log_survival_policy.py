from __future__ import annotations

import math

import numpy as np
import pytest

import porter
from porter.catalog import ObjectCatalog, ObjectRecord, ResidencyState
from porter.policies import (
    LinearCoverageResidencyPolicy,
    LogSurvivalResidencyPolicy,
    TreibResidencyPolicy,
)
from porter.reconciliation import reconcile_selection
from porter.support import (
    PreparedTask,
    SupportMatrix,
    all_survival_pull_gains,
    all_survival_push_losses,
    effective_support,
    normalized_weights,
    requirement_coverage,
    requirement_survival_ratios,
    survival_divergence,
    task_entropy,
)
from porter.types import (
    Requirement,
    ScheduleConstraints,
    SupportConfig,
    object_id_sort_key,
)


_DEFAULT_FLOOR = 1e-6
_TOLERANCE = 1e-12


def _catalog(ids, sizes) -> ObjectCatalog:
    return ObjectCatalog.from_records(
        [
            ObjectRecord(object_id, [1.0, float(index + 1)], size)
            for index, (object_id, size) in enumerate(zip(ids, sizes, strict=True))
        ],
        embedding_space="clip/test",
    )


def _task(catalog, requirements, full, anchor=None) -> PreparedTask:
    full_values = np.asarray(full, dtype=np.float32)
    anchor_values = (
        np.zeros_like(full_values)
        if anchor is None
        else np.asarray(anchor, dtype=np.float32)
    )
    support = SupportMatrix(
        full=full_values,
        anchor=anchor_values,
        object_ids=catalog.object_ids,
        requirement_ids=tuple(item.id for item in requirements),
    )
    return PreparedTask(
        catalog_id=catalog.catalog_id,
        embedding_space=catalog.embedding_space,
        requirements=tuple(requirements),
        support=support,
        weights=normalized_weights(requirements),
        entropy_bits=task_entropy(requirements),
        support_config=SupportConfig(top_k_per_requirement=None),
        preparation_ms=0.0,
    )


def _coverage(task: PreparedTask, mask: np.ndarray) -> np.ndarray:
    return requirement_coverage(effective_support(task.support, mask))


def _erasure_bits(
    task: PreparedTask,
    mask: np.ndarray,
    *,
    coverage_floor: float = _DEFAULT_FLOOR,
) -> float:
    full = _coverage(task, np.ones(task.support.full.shape[0], dtype=bool))
    current = _coverage(task, mask)
    return float(
        np.dot(
            task.weights,
            np.log2((full + coverage_floor) / (current + coverage_floor)),
        )
    )


def _erasure_fraction(bits: float) -> float:
    # Stable form of 1 - 2**(-D), including very small D.
    return float(-math.expm1(-math.log(2.0) * max(0.0, bits)))


def _naive_target(
    catalog: ObjectCatalog,
    task: PreparedTask,
    constraints: ScheduleConstraints,
    *,
    coverage_floor: float = _DEFAULT_FLOOR,
):
    """Definition-level reverse greedy used independently of the fast policy."""

    sizes = catalog.payload_nbytes
    target = np.ones(len(catalog), dtype=bool)
    target_bytes = catalog.total_payload_nbytes
    feasible = True
    reason = "ok"
    evicted_ids = []

    while True:
        budget = constraints.budget_bytes
        budget_satisfied = budget is None or target_bytes <= budget
        if budget is not None and budget_satisfied:
            break

        candidates = np.flatnonzero(target & (sizes > 0))
        if candidates.size == 0:
            if budget is not None and not budget_satisfied:
                feasible = False
                reason = "no_positive_byte_candidate"
            break

        before_bits = _erasure_bits(
            task, target, coverage_floor=coverage_floor
        )
        ranked = []
        for row in candidates:
            after = target.copy()
            after[row] = False
            after_bits = _erasure_bits(
                task, after, coverage_floor=coverage_floor
            )
            marginal = max(0.0, after_bits - before_bits)
            ranked.append(
                (
                    marginal / float(sizes[row]),
                    object_id_sort_key(catalog.object_ids[row]),
                    int(row),
                    after_bits,
                )
            )
        ranked.sort(key=lambda item: (item[0], item[1]))

        selected = None
        for _ratio, _id_key, row, after_bits in ranked:
            bits_allowed = (
                constraints.max_information_loss_bits is None
                or after_bits
                <= constraints.max_information_loss_bits + _TOLERANCE
            )
            fraction_allowed = (
                constraints.max_information_loss_fraction is None
                or _erasure_fraction(after_bits)
                <= constraints.max_information_loss_fraction + _TOLERANCE
            )
            if bits_allowed and fraction_allowed:
                selected = row
                break

        if selected is None:
            if budget is not None and not budget_satisfied:
                feasible = False
                reason = "greedy_path_blocked_by_information_limit"
            break

        target[selected] = False
        target_bytes -= int(sizes[selected])
        evicted_ids.append(catalog.object_ids[selected])

    loss_bits = _erasure_bits(task, target, coverage_floor=coverage_floor)
    return {
        "target_ids": tuple(
            object_id
            for row, object_id in enumerate(catalog.object_ids)
            if target[row]
        ),
        "target_bytes": target_bytes,
        "loss_bits": loss_bits,
        "loss_fraction": _erasure_fraction(loss_bits),
        "feasible": feasible,
        "reason": reason,
        "evicted_ids": tuple(evicted_ids),
    }


def test_public_policy_names_alias_and_legacy_baseline_are_explicit():
    assert LogSurvivalResidencyPolicy is TreibResidencyPolicy
    assert porter.LogSurvivalResidencyPolicy is porter.TreibResidencyPolicy
    assert TreibResidencyPolicy.name == "porter_treib_log_survival"
    assert LinearCoverageResidencyPolicy.name == "porter_linear_coverage"


def test_public_survival_helpers_match_definition_and_brute_force_marginals():
    catalog = _catalog(("a", "b", "c"), (100, 120, 140))
    requirements = (
        Requirement("r1", "one", 1.0),
        Requirement("r2", "two", 3.0),
    )
    task = _task(
        catalog,
        requirements,
        [[0.75, 0.15], [0.30, 0.80], [0.20, 0.45]],
        [[0.10, 0.03], [0.06, 0.16], [0.04, 0.09]],
    )
    mask = np.asarray([True, False, True])
    full_coverage = _coverage(task, np.ones(len(catalog), dtype=bool))
    current_coverage = _coverage(task, mask)
    expected_ratios = (current_coverage + _DEFAULT_FLOOR) / (
        full_coverage + _DEFAULT_FLOOR
    )
    expected_divergence = float(
        -np.dot(task.weights, np.log2(expected_ratios))
    )

    np.testing.assert_allclose(
        requirement_survival_ratios(
            task.support, mask, requirements, coverage_floor=_DEFAULT_FLOOR
        ),
        expected_ratios,
        rtol=1e-12,
        atol=1e-14,
    )
    assert survival_divergence(
        task.support, mask, requirements, coverage_floor=_DEFAULT_FLOOR
    ) == pytest.approx(expected_divergence, rel=1e-12, abs=1e-14)

    push_losses = all_survival_push_losses(
        task.support, mask, requirements, coverage_floor=_DEFAULT_FLOOR
    )
    pull_gains = all_survival_pull_gains(
        task.support, mask, requirements, coverage_floor=_DEFAULT_FLOOR
    )
    before = _erasure_bits(task, mask)
    for row in range(len(catalog)):
        changed = mask.copy()
        changed[row] = not bool(mask[row])
        changed_divergence = _erasure_bits(task, changed)
        if mask[row]:
            assert push_losses[row] == pytest.approx(
                changed_divergence - before, rel=2e-10, abs=2e-12
            )
            assert pull_gains[row] == -np.inf
        else:
            assert push_losses[row] == np.inf
            assert pull_gains[row] == pytest.approx(
                before - changed_divergence, rel=2e-10, abs=2e-12
            )


@pytest.mark.parametrize("mode", ["budget", "fraction", "bits", "combined"])
def test_log_survival_fast_policy_matches_naive_random_reference(mode):
    policy = TreibResidencyPolicy()
    for seed in range(12):
        rng = np.random.default_rng(37_000 + seed)
        object_count = int(rng.integers(2, 13))
        requirement_count = int(rng.integers(1, 6))
        ids = tuple(f"o{index:03d}" for index in range(object_count))
        sizes = rng.integers(1, 2_000, size=object_count, dtype=np.int64)
        catalog = _catalog(ids, sizes)
        requirements = tuple(
            Requirement(
                f"r{index}",
                f"requirement {index}",
                float(rng.uniform(0.2, 2.0)),
            )
            for index in range(requirement_count)
        )
        full = rng.uniform(0.0, 0.9, size=(object_count, requirement_count))
        anchor = full * rng.uniform(
            0.0, 0.45, size=(object_count, requirement_count)
        )
        task = _task(catalog, requirements, full, anchor)
        local_mask = rng.random(object_count) < 0.55
        remote_mask = (~local_mask) | (rng.random(object_count) < 0.2)
        state = ResidencyState(
            frozenset(ids[row] for row in range(object_count) if local_mask[row]),
            frozenset(ids[row] for row in range(object_count) if remote_mask[row]),
        )
        max_bits = _erasure_bits(task, np.zeros(object_count, dtype=bool))
        if mode == "budget":
            constraints = ScheduleConstraints(
                budget_bytes=int(rng.integers(0, int(sizes.sum()) + 1))
            )
        elif mode == "fraction":
            constraints = ScheduleConstraints(
                max_information_loss_fraction=float(rng.uniform(0.03, 0.75))
            )
        elif mode == "bits":
            constraints = ScheduleConstraints(
                max_information_loss_bits=float(max_bits * rng.uniform(0.03, 0.75))
            )
        else:
            constraints = ScheduleConstraints(
                budget_bytes=int(rng.integers(0, int(sizes.sum()) + 1)),
                max_information_loss_fraction=float(rng.uniform(0.05, 0.7)),
            )

        expected = _naive_target(catalog, task, constraints)
        actual = policy.select(catalog, state, task, constraints, trace=True)
        assert actual.target_local_ids == expected["target_ids"], (mode, seed)
        assert actual.target_payload_bytes == expected["target_bytes"], (mode, seed)
        assert actual.feasible is expected["feasible"], (mode, seed)
        assert actual.reason == expected["reason"], (mode, seed)
        assert actual.information_loss_bits == pytest.approx(
            expected["loss_bits"], rel=2e-9, abs=2e-11
        ), (mode, seed)
        assert actual.information_loss_fraction == pytest.approx(
            expected["loss_fraction"], rel=2e-9, abs=2e-11
        ), (mode, seed)
        assert tuple(step.object_id for step in actual.push_trace) == expected[
            "evicted_ids"
        ], (mode, seed)


def test_trace_marginals_match_definition_along_dynamic_greedy_path():
    catalog = _catalog(("a", "b", "c", "d"), (80, 120, 160, 200))
    requirements = (
        Requirement("r1", "one", 1.0),
        Requirement("r2", "two", 2.0),
        Requirement("r3", "three", 0.5),
    )
    task = _task(
        catalog,
        requirements,
        [
            [0.72, 0.10, 0.25],
            [0.35, 0.64, 0.05],
            [0.18, 0.31, 0.70],
            [0.08, 0.22, 0.40],
        ],
        [
            [0.12, 0.02, 0.05],
            [0.07, 0.13, 0.01],
            [0.04, 0.06, 0.14],
            [0.01, 0.04, 0.08],
        ],
    )
    selection = TreibResidencyPolicy().select(
        catalog,
        ResidencyState(frozenset(catalog.object_ids), frozenset()),
        task,
        ScheduleConstraints(budget_bytes=0),
        trace=True,
    )

    mask = np.ones(len(catalog), dtype=bool)
    previous_bits = 0.0
    previous_coverage = _coverage(task, mask)
    for step in selection.push_trace:
        row = catalog.id_to_row[step.object_id]
        mask[row] = False
        current_bits = _erasure_bits(task, mask)
        current_coverage = _coverage(task, mask)
        expected_marginal = current_bits - previous_bits
        expected_coverage_drop = float(
            np.dot(task.weights, previous_coverage - current_coverage)
        )
        assert step.marginal_information_loss == pytest.approx(
            expected_marginal, rel=2e-9, abs=2e-11
        )
        assert step.loss_per_byte == pytest.approx(
            expected_marginal / step.payload_bytes, rel=2e-9, abs=2e-12
        )
        assert step.cumulative_information_loss_bits == pytest.approx(
            current_bits, rel=2e-9, abs=2e-11
        )
        assert step.cumulative_loss_fraction == pytest.approx(
            _erasure_fraction(current_bits), rel=2e-9, abs=2e-11
        )
        assert step.marginal_coverage_loss == pytest.approx(
            expected_coverage_drop, rel=2e-9, abs=2e-11
        )
        previous_bits = current_bits
        previous_coverage = current_coverage


def test_single_requirement_has_nonzero_bits_and_bits_only_guard():
    catalog = _catalog(("a-main", "b-weak"), (100, 100))
    task = _task(
        catalog,
        (Requirement("r", "find the cup"),),
        [[0.9], [0.1]],
    )
    state = ResidencyState(frozenset(catalog.object_ids), frozenset())
    weak_only_loss = _erasure_bits(task, np.asarray([True, False]))

    selection = TreibResidencyPolicy().select(
        catalog,
        state,
        task,
        ScheduleConstraints(max_information_loss_bits=weak_only_loss + 1e-10),
        trace=True,
    )

    assert selection.target_local_ids == ("a-main",)
    assert selection.information_loss_bits == pytest.approx(weak_only_loss)
    assert selection.information_loss_bits > 0.0
    assert selection.information_loss_fraction == pytest.approx(
        _erasure_fraction(selection.information_loss_bits)
    )
    assert selection.push_trace[0].marginal_information_loss > 0.0

    protected = TreibResidencyPolicy().select(
        catalog,
        state,
        task,
        ScheduleConstraints(max_information_loss_bits=0.0),
    )
    assert protected.target_local_ids == catalog.object_ids
    assert protected.information_loss_bits == 0.0


def test_log_survival_protects_fragile_requirement_for_equal_absolute_drop():
    catalog = _catalog(
        ("a-safe-base", "b-safe-drop", "c-fragile-base", "d-fragile-drop"),
        (100, 100, 100, 100),
    )
    task = _task(
        catalog,
        (Requirement("safe", "safe"), Requirement("fragile", "fragile")),
        [
            [0.8, 0.0],
            [0.5, 0.0],
            [0.0, 0.1],
            [0.0, 1.0 / 9.0],
        ],
    )
    full_mask = np.ones(len(catalog), dtype=bool)
    safe_removed = full_mask.copy()
    safe_removed[1] = False
    fragile_removed = full_mask.copy()
    fragile_removed[3] = False
    safe_loss = _erasure_bits(task, safe_removed)
    fragile_loss = _erasure_bits(task, fragile_removed)

    assert safe_loss < fragile_loss
    selection = TreibResidencyPolicy().select(
        catalog,
        ResidencyState(frozenset(catalog.object_ids), frozenset()),
        task,
        ScheduleConstraints(budget_bytes=300),
        trace=True,
    )
    assert selection.push_trace[0].object_id == "b-safe-drop"
    assert "d-fragile-drop" in selection.target_local_ids


def test_coverage_floor_controls_final_support_penalty_and_is_validated():
    catalog = _catalog(("only",), (100,))
    task = _task(catalog, (Requirement("r", "only"),), [[0.2]])
    state = ResidencyState(frozenset(catalog.object_ids), frozenset())

    small_floor = TreibResidencyPolicy(coverage_floor=1e-6).select(
        catalog, state, task, ScheduleConstraints(budget_bytes=0)
    )
    large_floor = TreibResidencyPolicy(coverage_floor=0.1).select(
        catalog, state, task, ScheduleConstraints(budget_bytes=0)
    )
    assert small_floor.information_loss_bits > large_floor.information_loss_bits
    assert small_floor.statistics["coverage_floor"] == pytest.approx(1e-6)
    assert large_floor.statistics["coverage_floor"] == pytest.approx(0.1)

    for invalid in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="coverage_floor"):
            TreibResidencyPolicy(coverage_floor=invalid)


def test_zero_coverage_and_exact_unit_support_remain_finite_and_deterministic():
    zero_catalog = _catalog(("a", "b"), (100, 100))
    zero_task = _task(
        zero_catalog,
        (Requirement("r", "unsupported"),),
        [[0.0], [0.0]],
    )
    zero = TreibResidencyPolicy().select(
        zero_catalog,
        ResidencyState(frozenset(zero_catalog.object_ids), frozenset()),
        zero_task,
        ScheduleConstraints(budget_bytes=0),
        trace=True,
    )
    assert zero.target_local_ids == ()
    assert zero.information_loss_bits == 0.0
    assert zero.information_loss_fraction == 0.0
    assert all(
        math.isfinite(step.marginal_information_loss) for step in zero.push_trace
    )

    unit_catalog = _catalog(("a-perfect", "b-perfect"), (100, 100))
    unit_task = _task(
        unit_catalog,
        (Requirement("r", "perfect"),),
        [[1.0], [1.0]],
    )
    unit = TreibResidencyPolicy().select(
        unit_catalog,
        ResidencyState(frozenset(unit_catalog.object_ids), frozenset()),
        unit_task,
        ScheduleConstraints(budget_bytes=100),
        trace=True,
    )
    assert unit.target_local_ids == ("b-perfect",)
    assert tuple(step.object_id for step in unit.push_trace) == ("a-perfect",)
    assert unit.information_loss_bits == 0.0
    assert math.isfinite(unit.information_loss_fraction)


def test_anchor_support_sets_erasure_denominator_and_trace_serializes_log_loss():
    catalog = _catalog(("object",), (128,))
    task = _task(
        catalog,
        (Requirement("r", "object"),),
        [[0.8]],
        [[0.2]],
    )
    selection = TreibResidencyPolicy().select(
        catalog,
        ResidencyState(frozenset(catalog.object_ids), frozenset()),
        task,
        ScheduleConstraints(budget_bytes=0),
        trace=True,
    )
    expected = math.log2((0.8 + _DEFAULT_FLOOR) / (0.2 + _DEFAULT_FLOOR))
    assert selection.information_loss_bits == pytest.approx(expected, rel=1e-7)
    assert selection.information_loss_fraction == pytest.approx(
        _erasure_fraction(expected), rel=1e-7
    )
    step = selection.push_trace[0]
    assert step.marginal_information_loss == pytest.approx(expected, rel=1e-7)
    assert step.cumulative_information_loss_bits == pytest.approx(expected, rel=1e-7)

    payload = reconcile_selection(
        catalog,
        ResidencyState(frozenset(catalog.object_ids), frozenset()),
        selection,
    ).to_dict()
    assert payload["policy"] == "porter_treib_log_survival"
    assert payload["information_loss_bits"] == pytest.approx(expected, rel=1e-7)
    assert payload["information_loss_fraction"] == pytest.approx(
        _erasure_fraction(expected), rel=1e-7
    )
    assert payload["push_trace"][0]["marginal_information_loss"] == pytest.approx(
        expected, rel=1e-7
    )
