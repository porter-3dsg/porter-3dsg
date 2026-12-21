from __future__ import annotations

import numpy as np
import pytest

from porter.catalog import ObjectCatalog, ObjectRecord, ResidencyState
from porter.policies import LinearCoverageResidencyPolicy
from porter.reconciliation import reconcile_selection
from porter.support import (
    PreparedTask,
    SupportMatrix,
    all_push_losses,
    normalized_weights,
    task_entropy,
    treib_information,
)
from porter.types import (
    Requirement,
    ScheduleConstraints,
    SupportConfig,
    object_id_sort_key,
)


def _catalog(ids, sizes) -> ObjectCatalog:
    return ObjectCatalog.from_records(
        [
            ObjectRecord(object_id, [1.0, float(index + 1)], size)
            for index, (object_id, size) in enumerate(zip(ids, sizes, strict=True))
        ],
        embedding_space="clip/test",
    )


def _prepared_task(catalog, requirements, full, anchor=None) -> PreparedTask:
    full = np.asarray(full, dtype=np.float32)
    anchor = (
        np.zeros_like(full) if anchor is None else np.asarray(anchor, dtype=np.float32)
    )
    support = SupportMatrix(
        full=full,
        anchor=anchor,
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


def _reference_target(catalog, task, constraints):
    """Small, deliberately naive implementation of the legacy linear policy."""

    requirements = task.requirements
    support = task.support
    sizes = catalog.payload_nbytes
    target = np.ones(len(catalog), dtype=bool)
    full_information = treib_information(support, target, requirements)
    retained_information = full_information
    target_bytes = int(sizes.sum(dtype=np.int64))
    feasible = True
    reason = "ok"
    evicted_ids = []

    while np.any(target):
        budget_satisfied = (
            constraints.budget_bytes is None or target_bytes <= constraints.budget_bytes
        )
        if constraints.budget_bytes is not None and budget_satisfied:
            break

        losses = all_push_losses(support, target, requirements)
        candidates = np.flatnonzero(target & (sizes > 0))
        if candidates.size == 0:
            if not budget_satisfied:
                feasible = False
                reason = "no_positive_byte_candidate"
            break
        ranked = sorted(
            (int(index) for index in candidates),
            key=lambda index: (
                float(losses[index]) / float(sizes[index]),
                object_id_sort_key(catalog.object_ids[index]),
            ),
        )
        selected = None
        for candidate in ranked:
            next_information = max(0.0, retained_information - float(losses[candidate]))
            loss_bits = max(0.0, full_information - next_information)
            loss_fraction = (
                0.0 if full_information <= 0.0 else loss_bits / full_information
            )
            fraction_allowed = (
                constraints.max_information_loss_fraction is None
                or loss_fraction <= constraints.max_information_loss_fraction + 1e-12
            )
            bits_allowed = (
                constraints.max_information_loss_bits is None
                or loss_bits <= constraints.max_information_loss_bits + 1e-12
            )
            if fraction_allowed and bits_allowed:
                selected = candidate
                break
        if selected is None:
            if not budget_satisfied:
                feasible = False
                reason = "greedy_path_blocked_by_information_limit"
            break
        target[selected] = False
        evicted_ids.append(catalog.object_ids[selected])
        target_bytes -= int(sizes[selected])
        retained_information = treib_information(support, target, requirements)

    return {
        "target_ids": tuple(
            catalog.object_ids[row] for row in range(len(catalog)) if target[row]
        ),
        "target_bytes": target_bytes,
        "target_information": treib_information(support, target, requirements),
        "feasible": feasible,
        "reason": reason,
        "evicted_ids": tuple(evicted_ids),
    }


def test_linear_policy_removes_redundant_object_deterministically():
    catalog = _catalog(("cup", "faucet", "mug"), (240, 240, 240))
    requirements = (
        Requirement("container", "container"),
        Requirement("water", "water"),
    )
    # Catalog canonical order is cup, faucet, mug.
    task = _prepared_task(
        catalog,
        requirements,
        [[0.9, 0.0], [0.0, 0.95], [0.8, 0.0]],
    )
    state = ResidencyState(frozenset(catalog.object_ids), frozenset())
    selection = LinearCoverageResidencyPolicy().select(
        catalog,
        state,
        task,
        ScheduleConstraints(max_information_loss_fraction=0.05),
        trace=True,
    )
    assert selection.target_local_ids == ("cup", "faucet")
    assert selection.target_payload_bytes == 480
    assert selection.information_loss_fraction <= 0.05
    assert selection.feasible
    assert [step.object_id for step in selection.push_trace] == ["mug"]


def test_single_requirement_uses_coverage_fraction_and_keeps_bits_truthful():
    catalog = _catalog(("a-main", "b-mid", "c-weak"), (100, 100, 100))
    requirements = (Requirement("r1", "find the cup"),)
    task = _prepared_task(catalog, requirements, [[0.9], [0.5], [0.1]])
    state = ResidencyState(frozenset(catalog.object_ids), frozenset())

    selection = LinearCoverageResidencyPolicy().select(
        catalog,
        state,
        task,
        ScheduleConstraints(max_information_loss_fraction=0.02),
        trace=True,
    )

    assert selection.target_local_ids == ("a-main", "b-mid")
    assert selection.full_information == 0.0
    assert selection.current_information == 0.0
    assert selection.target_information == 0.0
    assert selection.information_loss_bits == 0.0
    assert 0.0 < selection.information_loss_fraction < 0.02
    assert selection.statistics["full_weighted_coverage"] == pytest.approx(
        selection.full_coverage[0]
    )
    assert selection.statistics["target_weighted_coverage"] == pytest.approx(
        selection.target_coverage[0]
    )
    assert selection.statistics["coverage_loss"] == pytest.approx(
        selection.full_coverage[0] - selection.target_coverage[0]
    )
    assert selection.statistics["bits_constraint_vacuous"] is False
    assert selection.statistics["decision_metric"] == (
        "marginal_weighted_coverage_loss_per_byte"
    )

    assert len(selection.push_trace) == 1
    step = selection.push_trace[0]
    assert step.object_id == "c-weak"
    assert step.marginal_information_loss == 0.0
    assert step.loss_per_byte == 0.0
    assert step.retained_information == 0.0
    assert step.cumulative_information_loss_bits == 0.0
    assert step.marginal_coverage_loss > 0.0
    assert step.coverage_loss_per_byte == pytest.approx(
        step.marginal_coverage_loss / step.payload_bytes
    )
    assert step.retained_weighted_coverage == pytest.approx(
        selection.statistics["target_weighted_coverage"]
    )
    assert step.cumulative_coverage_loss == pytest.approx(
        selection.statistics["coverage_loss"]
    )
    assert step.cumulative_loss_fraction == pytest.approx(
        selection.information_loss_fraction
    )

    trace_json = reconcile_selection(catalog, state, selection).to_dict()["push_trace"][
        0
    ]
    assert trace_json["marginal_information_loss"] == 0.0
    assert trace_json["marginal_coverage_loss"] == pytest.approx(
        step.marginal_coverage_loss
    )
    assert trace_json["coverage_loss_per_byte"] == pytest.approx(
        step.coverage_loss_per_byte
    )
    assert trace_json["retained_weighted_coverage"] == pytest.approx(
        step.retained_weighted_coverage
    )
    assert trace_json["cumulative_coverage_loss"] == pytest.approx(
        step.cumulative_coverage_loss
    )


def test_single_requirement_budget_only_and_fraction_guarded_bits_are_supported():
    catalog = _catalog(("a-main", "b-mid", "c-weak"), (100, 100, 100))
    task = _prepared_task(
        catalog,
        (Requirement("r1", "find the cup"),),
        [[0.9], [0.5], [0.1]],
    )
    state = ResidencyState(frozenset(catalog.object_ids), frozenset())
    policy = LinearCoverageResidencyPolicy()

    budget_only = policy.select(
        catalog,
        state,
        task,
        ScheduleConstraints(budget_bytes=200),
    )
    assert budget_only.target_local_ids == ("a-main", "b-mid")

    with_fraction = policy.select(
        catalog,
        state,
        task,
        ScheduleConstraints(
            max_information_loss_bits=0.0,
            max_information_loss_fraction=0.02,
        ),
    )
    assert with_fraction.target_local_ids == ("a-main", "b-mid")
    assert with_fraction.information_loss_bits == 0.0
    assert with_fraction.statistics["bits_constraint_vacuous"] is True


@pytest.mark.parametrize(
    "constraints",
    [
        ScheduleConstraints(max_information_loss_bits=0.0),
        ScheduleConstraints(budget_bytes=200, max_information_loss_bits=0.1),
    ],
)
def test_zero_entropy_rejects_bits_as_the_only_information_guard(constraints):
    catalog = _catalog(("a", "b"), (100, 100))
    task = _prepared_task(catalog, (Requirement("r1", "one"),), [[0.9], [0.2]])
    state = ResidencyState(frozenset(catalog.object_ids), frozenset())
    with pytest.raises(ValueError, match="vacuous.*entropy is zero"):
        LinearCoverageResidencyPolicy().select(catalog, state, task, constraints)


def test_effective_single_requirement_with_zero_weight_column_uses_coverage_fraction():
    catalog = _catalog(("a-main", "b-mid", "c-weak"), (100, 100, 100))
    requirements = (
        Requirement("active", "find the cup", 1.0),
        Requirement("ignored", "diagnostic only", 0.0),
    )
    task = _prepared_task(
        catalog,
        requirements,
        [[0.9, 0.0], [0.5, 0.99], [0.1, 0.99]],
    )
    assert task.entropy_bits == 0.0

    selection = LinearCoverageResidencyPolicy().select(
        catalog,
        ResidencyState(frozenset(catalog.object_ids), frozenset()),
        task,
        ScheduleConstraints(max_information_loss_fraction=0.02),
    )

    assert selection.target_local_ids == ("a-main", "b-mid")
    assert selection.information_loss_bits == 0.0
    assert 0.0 < selection.information_loss_fraction < 0.02
    assert selection.target_coverage[1] > 0.0
    assert selection.statistics["coverage_loss"] == pytest.approx(
        selection.full_coverage[0] - selection.target_coverage[0]
    )


def test_zero_full_weighted_coverage_defines_fraction_as_zero():
    catalog = _catalog(("a", "b"), (100, 100))
    task = _prepared_task(
        catalog,
        (Requirement("r1", "unsupported requirement"),),
        [[0.0], [0.0]],
    )

    selection = LinearCoverageResidencyPolicy().select(
        catalog,
        ResidencyState(frozenset(catalog.object_ids), frozenset()),
        task,
        ScheduleConstraints(max_information_loss_fraction=0.0),
    )

    assert selection.target_local_ids == ()
    assert selection.full_coverage == (0.0,)
    assert selection.target_coverage == (0.0,)
    assert selection.information_loss_bits == 0.0
    assert selection.information_loss_fraction == 0.0
    assert selection.statistics["full_weighted_coverage"] == 0.0
    assert selection.statistics["coverage_loss"] == 0.0


def test_linear_target_is_independent_of_current_residency_but_current_metrics_are_not():
    catalog = _catalog(("a", "b", "c"), (100, 100, 100))
    requirements = (Requirement("r1", "one"), Requirement("r2", "two"))
    task = _prepared_task(catalog, requirements, [[0.9, 0.0], [0.0, 0.9], [0.01, 0.01]])
    constraints = ScheduleConstraints(budget_bytes=200)
    policy = LinearCoverageResidencyPolicy()
    all_local = policy.select(
        catalog,
        ResidencyState(frozenset({"a", "b", "c"}), frozenset()),
        task,
        constraints,
    )
    mostly_remote = policy.select(
        catalog,
        ResidencyState(frozenset({"c"}), frozenset({"a", "b"})),
        task,
        constraints,
    )
    assert all_local.target_local_ids == mostly_remote.target_local_ids == ("a", "b")
    assert all_local.target_information == pytest.approx(
        mostly_remote.target_information
    )
    assert all_local.current_information != pytest.approx(
        mostly_remote.current_information
    )


def test_combined_constraints_report_when_information_limit_blocks_budget():
    catalog = _catalog(("a", "b"), (240, 240))
    requirements = (Requirement("r1", "one"), Requirement("r2", "two"))
    task = _prepared_task(catalog, requirements, [[0.9, 0.0], [0.0, 0.9]])
    selection = LinearCoverageResidencyPolicy().select(
        catalog,
        ResidencyState(frozenset(catalog.object_ids), frozenset()),
        task,
        ScheduleConstraints(budget_bytes=240, max_information_loss_fraction=0.1),
    )
    assert not selection.feasible
    assert selection.reason == "greedy_path_blocked_by_information_limit"
    assert selection.target_local_ids == ("a", "b")
    assert selection.target_payload_bytes == 480


def test_policy_skips_low_ratio_candidate_when_its_absolute_loss_is_too_large():
    catalog = _catalog(("large", "small"), (24_000, 24))
    requirements = (Requirement("r1", "one"), Requirement("r2", "two"))
    task = _prepared_task(catalog, requirements, [[0.5, 0.5], [0.1, 0.0]])
    selection = LinearCoverageResidencyPolicy().select(
        catalog,
        ResidencyState(frozenset(catalog.object_ids), frozenset()),
        task,
        ScheduleConstraints(max_information_loss_fraction=0.1),
    )
    assert selection.target_local_ids == ("large",)


def test_absolute_loss_bits_preserve_task_entropy_effect():
    catalog = _catalog(("main", "redundant"), (240, 240))
    two = (Requirement("r1", "one"), Requirement("r2", "two"))
    four = tuple(
        Requirement(f"r{index}", f"requirement {index}") for index in range(1, 5)
    )
    two_task = _prepared_task(catalog, two, [[0.9, 0.9], [0.1, 0.1]])
    four_task = _prepared_task(catalog, four, [[0.9] * 4, [0.1] * 4])
    state = ResidencyState(frozenset(catalog.object_ids), frozenset())
    constraints = ScheduleConstraints(max_information_loss_bits=0.015)
    policy = LinearCoverageResidencyPolicy()
    assert policy.select(catalog, state, two_task, constraints).target_local_ids == (
        "main",
    )
    assert policy.select(catalog, state, four_task, constraints).target_local_ids == (
        "main",
        "redundant",
    )


def test_hard_budget_stops_immediately_once_met_and_trace_is_optional():
    catalog = _catalog(("a", "b", "c"), (120, 240, 360))
    requirements = (Requirement("r1", "one"), Requirement("r2", "two"))
    task = _prepared_task(catalog, requirements, [[0.8, 0.0], [0.7, 0.1], [0.0, 0.9]])
    state = ResidencyState(frozenset(catalog.object_ids), frozenset())
    constraints = ScheduleConstraints(budget_bytes=480)
    without_trace = LinearCoverageResidencyPolicy().select(
        catalog, state, task, constraints
    )
    with_trace = LinearCoverageResidencyPolicy().select(
        catalog, state, task, constraints, trace=True
    )
    assert without_trace.target_payload_bytes <= 480
    assert without_trace.push_trace == ()
    assert with_trace.target_local_ids == without_trace.target_local_ids
    assert len(with_trace.push_trace) == len(catalog) - len(with_trace.target_local_ids)


def test_multi_requirement_coverage_priority_matches_legacy_linear_priority():
    catalog = _catalog(("a", "b", "c", "d"), (100, 300, 150, 200))
    requirements = (
        Requirement("r1", "one", 1.0),
        Requirement("r2", "two", 3.0),
        Requirement("r3", "three", 2.0),
    )
    task = _prepared_task(
        catalog,
        requirements,
        [
            [0.85, 0.05, 0.15],
            [0.10, 0.80, 0.20],
            [0.40, 0.15, 0.70],
            [0.20, 0.55, 0.05],
        ],
    )
    constraints = ScheduleConstraints(
        budget_bytes=450,
        max_information_loss_fraction=0.15,
    )
    expected = _reference_target(catalog, task, constraints)
    actual = LinearCoverageResidencyPolicy().select(
        catalog,
        ResidencyState(frozenset(catalog.object_ids), frozenset()),
        task,
        constraints,
    )
    assert actual.target_local_ids == expected["target_ids"]
    assert actual.target_payload_bytes == expected["target_bytes"]
    assert actual.feasible is expected["feasible"]
    assert actual.reason == expected["reason"]


def test_zero_value_payloads_can_all_be_removed_without_information_loss():
    catalog = _catalog(("a", "b", "zero-bytes"), (100, 100, 0))
    requirements = (Requirement("r1", "one"), Requirement("r2", "two"))
    task = _prepared_task(catalog, requirements, np.zeros((3, 2), dtype=np.float32))
    selection = LinearCoverageResidencyPolicy().select(
        catalog,
        ResidencyState(frozenset(catalog.object_ids), frozenset()),
        task,
        ScheduleConstraints(max_information_loss_fraction=0.0),
    )
    # A zero-byte record never releases storage and therefore is not a removal candidate.
    assert selection.target_local_ids == ("zero-bytes",)
    assert selection.target_payload_bytes == 0
    assert selection.information_loss_fraction == 0.0


@pytest.mark.parametrize("mode", ["budget", "fraction", "bits", "combined"])
def test_fast_policy_matches_naive_reference_on_random_inputs(mode):
    policy = LinearCoverageResidencyPolicy()
    for seed in range(20):
        rng = np.random.default_rng(seed)
        object_count = int(rng.integers(2, 14))
        requirement_count = int(rng.integers(2, 6))
        ids = tuple(f"o{index:03d}" for index in range(object_count))
        sizes = rng.integers(1, 2_000, size=object_count, dtype=np.int64)
        catalog = _catalog(ids, sizes)
        requirements = tuple(
            Requirement(
                f"r{index}", f"requirement {index}", float(rng.uniform(0.2, 2.0))
            )
            for index in range(requirement_count)
        )
        full = rng.uniform(0.0, 0.85, size=(object_count, requirement_count))
        anchor = full * rng.uniform(0.0, 0.4, size=(object_count, requirement_count))
        task = _prepared_task(catalog, requirements, full, anchor)
        local_mask = rng.random(object_count) < 0.5
        overlap_mask = rng.random(object_count) < 0.2
        state = ResidencyState(
            frozenset(ids[index] for index in range(object_count) if local_mask[index]),
            frozenset(
                ids[index]
                for index in range(object_count)
                if (not local_mask[index]) or overlap_mask[index]
            ),
        )
        full_information = treib_information(
            task.support, np.ones(object_count, dtype=bool), requirements
        )
        if mode == "budget":
            constraints = ScheduleConstraints(
                budget_bytes=int(rng.integers(0, int(sizes.sum()) + 1))
            )
        elif mode == "fraction":
            constraints = ScheduleConstraints(
                max_information_loss_fraction=float(rng.uniform(0.05, 0.8))
            )
        elif mode == "bits":
            constraints = ScheduleConstraints(
                max_information_loss_bits=float(
                    full_information * rng.uniform(0.05, 0.8)
                )
            )
        else:
            constraints = ScheduleConstraints(
                budget_bytes=int(rng.integers(0, int(sizes.sum()) + 1)),
                max_information_loss_fraction=float(rng.uniform(0.1, 0.8)),
            )

        expected = _reference_target(catalog, task, constraints)
        actual = policy.select(catalog, state, task, constraints)
        assert actual.target_local_ids == expected["target_ids"], (mode, seed)
        assert actual.target_payload_bytes == expected["target_bytes"], (mode, seed)
        assert actual.feasible is expected["feasible"], (mode, seed)
        assert actual.reason == expected["reason"], (mode, seed)
        assert actual.target_information == pytest.approx(
            expected["target_information"], rel=1e-10, abs=1e-12
        ), (mode, seed)


def test_policy_validates_catalog_task_and_state_alignment():
    catalog = _catalog(("a", "b"), (10, 10))
    other_catalog = _catalog(("a", "c"), (10, 10))
    requirements = (Requirement("r1", "one"), Requirement("r2", "two"))
    task = _prepared_task(other_catalog, requirements, [[0.5, 0.0], [0.0, 0.5]])
    with pytest.raises(ValueError, match="(?i)catalog"):
        LinearCoverageResidencyPolicy().select(
            catalog,
            ResidencyState(frozenset({"a", "b"}), frozenset()),
            task,
            ScheduleConstraints(budget_bytes=10),
        )


def test_zero_weight_only_support_is_batched_but_target_coverage_stays_exact():
    catalog = _catalog(("a", "b", "ignored"), (100, 100, 100))
    requirements = (
        Requirement("r1", "one", 1.0),
        Requirement("r2", "two", 1.0),
        Requirement("r3", "diagnostic only", 0.0),
    )
    task = _prepared_task(
        catalog,
        requirements,
        [[0.9, 0.0, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 0.9]],
    )
    selection = LinearCoverageResidencyPolicy().select(
        catalog,
        ResidencyState(frozenset(catalog.object_ids), frozenset()),
        task,
        ScheduleConstraints(budget_bytes=200),
    )
    assert selection.target_local_ids == ("a", "b")
    assert selection.statistics["structural_zero_evictions"] == 1
    assert selection.target_coverage == pytest.approx((0.9, 0.9, 0.0))


@pytest.mark.parametrize("mode", ["budget", "fraction", "bits", "combined"])
def test_dense_large_random_matches_naive_reference_for_every_stopping_rule(mode):
    """Exercise the N>=80 fast path without coupling to its backend implementation."""

    policy = LinearCoverageResidencyPolicy()
    object_count = 88
    requirement_count = 5
    for seed in range(3):
        rng = np.random.default_rng(10_000 + seed)
        ids = tuple(f"dense-{index:03d}" for index in range(object_count))
        sizes = rng.integers(64, 8_192, size=object_count, dtype=np.int64)
        catalog = _catalog(ids, sizes)
        requirements = tuple(
            Requirement(
                f"r{index}",
                f"requirement {index}",
                float(rng.uniform(0.25, 2.0)),
            )
            for index in range(requirement_count)
        )
        # Keep the matrix dense but away from saturation so the reference
        # product and the log-space incremental state both retain signal.
        full = rng.uniform(0.005, 0.12, size=(object_count, requirement_count))
        anchor_scale = float(rng.uniform(0.15, 0.45))
        anchor = full * anchor_scale
        task = _prepared_task(catalog, requirements, full, anchor)
        local_mask = rng.random(object_count) < 0.55
        overlap_mask = rng.random(object_count) < 0.2
        state = ResidencyState(
            frozenset(ids[row] for row in range(object_count) if local_mask[row]),
            frozenset(
                ids[row]
                for row in range(object_count)
                if (not local_mask[row]) or overlap_mask[row]
            ),
        )
        full_information = treib_information(
            task.support,
            np.ones(object_count, dtype=bool),
            requirements,
        )
        if mode == "budget":
            constraints = ScheduleConstraints(
                budget_bytes=int(catalog.total_payload_nbytes * 0.58)
            )
        elif mode == "fraction":
            constraints = ScheduleConstraints(max_information_loss_fraction=0.18)
        elif mode == "bits":
            constraints = ScheduleConstraints(
                max_information_loss_bits=float(full_information * 0.18)
            )
        else:
            constraints = ScheduleConstraints(
                budget_bytes=int(catalog.total_payload_nbytes * 0.68),
                max_information_loss_fraction=0.32,
            )

        expected = _reference_target(catalog, task, constraints)
        actual = policy.select(catalog, state, task, constraints)
        assert actual.statistics["active_candidates"] == object_count
        assert actual.target_local_ids == expected["target_ids"], (mode, seed)
        assert actual.target_payload_bytes == expected["target_bytes"], (mode, seed)
        assert actual.feasible is expected["feasible"], (mode, seed)
        assert actual.reason == expected["reason"], (mode, seed)
        assert actual.target_information == pytest.approx(
            expected["target_information"], rel=1e-9, abs=1e-11
        ), (mode, seed)


def test_dense_large_exact_unit_support_zero_loss_and_id_ties_match_reference():
    """Cover zero factors, structural zeros, and active zero-loss ID ties together."""

    object_count = 84
    requirement_count = 4
    ids = tuple(f"edge-{index:03d}" for index in range(object_count))
    sizes = np.full(object_count, 100, dtype=np.int64)
    catalog = _catalog(ids, sizes)
    requirements = tuple(
        Requirement(f"r{index}", f"requirement {index}")
        for index in range(requirement_count)
    )
    rng = np.random.default_rng(27)
    full = rng.uniform(0.01, 0.16, size=(object_count, requirement_count))
    anchor = 0.30 * full

    # Structural zero candidates are interleaved in canonical row order.
    for row in (0, 3, 83):
        full[row] = 0.0
        anchor[row] = 0.0
    # Two active rows have exact unit support for the same requirement. Each
    # initially has exact zero marginal loss because the other is perfect.
    full[1] = [1.0, 1.0, 1.0, 1.0]
    full[2] = full[1]
    anchor[1] = [0.25, 0.25, 0.25, 0.25]
    anchor[2] = anchor[1]
    # A second exact tie with non-unit dense support exercises row/ID ordering.
    full[4] = [0.11, 0.09, 0.07, 0.05]
    full[5] = full[4]
    anchor[4] = 0.3 * full[4]
    anchor[5] = anchor[4]

    task = _prepared_task(catalog, requirements, full, anchor)
    state = ResidencyState(frozenset(catalog.object_ids), frozenset())
    constraints = ScheduleConstraints(
        budget_bytes=5_600,
        max_information_loss_fraction=0.45,
    )
    expected = _reference_target(catalog, task, constraints)
    actual = LinearCoverageResidencyPolicy().select(
        catalog,
        state,
        task,
        constraints,
        trace=True,
    )

    assert actual.statistics["active_candidates"] == object_count - 3
    assert actual.statistics["structural_zero_candidates"] == 3
    assert actual.target_local_ids == expected["target_ids"]
    assert actual.target_payload_bytes == expected["target_bytes"]
    assert actual.feasible is expected["feasible"]
    assert actual.reason == expected["reason"]
    assert actual.target_information == pytest.approx(
        expected["target_information"], rel=1e-9, abs=1e-11
    )
    assert (
        tuple(step.object_id for step in actual.push_trace) == expected["evicted_ids"]
    )
    # Canonical ID breaks the active tie at rows 1/2. After row 1 is removed,
    # row 2 becomes informative, so the next structural zero row wins.
    assert expected["evicted_ids"][:3] == ("edge-000", "edge-001", "edge-003")
