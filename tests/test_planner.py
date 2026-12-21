from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from porter.adapters import CallbackObjectAdapter, DictObjectAdapter, prepare_objects
from porter.catalog import ObjectCatalog, ObjectRecord, ResidencyState
from porter.planner import (
    PorterPlanner,
    plan_from_objects,
    plan_prepared,
    plan_requirements,
    plan_task,
)
from porter.policies import TreibResidencyPolicy
from porter.reconciliation import reconcile_selection
from porter.support import PreparedTask, SupportMatrix, normalized_weights, task_entropy
from porter.tasks import CallbackRequirementProvider, CallbackTextEncoder
from porter.types import (
    Requirement,
    ScheduleConstraints,
    SupportConfig,
    TargetSelection,
)
from porter import prepare


def _catalog() -> ObjectCatalog:
    return ObjectCatalog.from_records(
        [
            ObjectRecord("a", [1.0, 0.0], 100),
            ObjectRecord("b", [0.0, 1.0], 100),
            ObjectRecord("c", [1.0, 1.0], 100),
        ],
        embedding_space="clip/test",
    )


def _task(catalog: ObjectCatalog) -> PreparedTask:
    requirements = (Requirement("r1", "one"), Requirement("r2", "two"))
    support = SupportMatrix(
        full=np.asarray([[0.01, 0.01], [0.9, 0.0], [0.0, 0.9]]),
        anchor=np.zeros((3, 2)),
        object_ids=catalog.object_ids,
        requirement_ids=("r1", "r2"),
    )
    return PreparedTask(
        catalog_id=catalog.catalog_id,
        embedding_space=catalog.embedding_space,
        requirements=requirements,
        support=support,
        weights=normalized_weights(requirements),
        entropy_bits=task_entropy(requirements),
        support_config=SupportConfig(top_k_per_requirement=None),
        preparation_ms=0.0,
    )


def test_reconcile_selection_returns_push_pull_upload_and_evict_partitions():
    catalog = _catalog()
    task = _task(catalog)
    state = ResidencyState(
        local_ids=frozenset({"a", "b"}),
        remote_ids=frozenset({"b", "c"}),
    )
    selection = TreibResidencyPolicy().select(
        catalog, state, task, ScheduleConstraints(budget_bytes=200)
    )
    assert selection.target_local_ids == ("b", "c")
    plan = reconcile_selection(catalog, state, selection, timings_ms={"custom": 1.25})
    assert plan.push_ids == ("a",)
    assert plan.pull_ids == ("c",)
    assert plan.upload_ids == ("a",)
    assert plan.evict_only_ids == ()
    assert plan.target_remote_ids == ("a", "b", "c")
    assert plan.timings_ms["custom"] == pytest.approx(1.25)

    replicated_state = ResidencyState(
        local_ids=frozenset({"a", "b"}),
        remote_ids=frozenset({"a", "b", "c"}),
    )
    replicated_selection = TreibResidencyPolicy().select(
        catalog, replicated_state, task, ScheduleConstraints(budget_bytes=200)
    )
    replicated_plan = reconcile_selection(
        catalog, replicated_state, replicated_selection
    )
    assert replicated_plan.push_ids == ("a",)
    assert replicated_plan.upload_ids == ()
    assert replicated_plan.evict_only_ids == ("a",)


def test_reconcile_rejects_unknown_target_and_preserves_infeasible_reason():
    catalog = _catalog()
    state = ResidencyState(frozenset(catalog.object_ids), frozenset())
    selection = TreibResidencyPolicy().select(
        catalog,
        state,
        _task(catalog),
        ScheduleConstraints(budget_bytes=200),
    )
    bad = replace(selection, target_local_ids=("missing",))
    with pytest.raises(ValueError, match="unknown|catalog"):
        reconcile_selection(catalog, state, bad)

    infeasible = replace(selection, feasible=False, reason="test_infeasible")
    plan = reconcile_selection(catalog, state, infeasible)
    assert not plan.feasible
    assert plan.reason == "test_infeasible"


def test_plan_prepared_equals_explicit_policy_then_reconciliation():
    catalog = _catalog()
    state = ResidencyState(frozenset({"a", "b"}), frozenset({"b", "c"}))
    task = _task(catalog)
    constraints = ScheduleConstraints(budget_bytes=200)
    expected = reconcile_selection(
        catalog,
        state,
        TreibResidencyPolicy().select(catalog, state, task, constraints),
    )
    actual = plan_prepared(catalog, state, task, constraints)
    assert actual.policy == "porter_treib_log_survival"
    assert actual.target_local_ids == expected.target_local_ids
    assert actual.push_ids == expected.push_ids
    assert actual.pull_ids == expected.pull_ids
    assert actual.target_information == pytest.approx(expected.target_information)


def test_plan_requirements_matches_warm_prepared_path(
    three_object_catalog, two_requirements
):
    state = ResidencyState(
        local_ids=frozenset({"a", "b"}),
        remote_ids=frozenset({"b", "c"}),
    )
    embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    config = SupportConfig(similarity_threshold=0.0, top_k_per_requirement=None)
    plan = plan_requirements(
        three_object_catalog,
        state,
        two_requirements,
        embeddings,
        embedding_space="test/clip",
        constraints=ScheduleConstraints(budget_bytes=360),
        support_config=config,
    )
    assert plan.target_payload_bytes <= 360
    assert set(plan.push_ids).issubset(state.local_ids)
    assert set(plan.pull_ids).issubset(state.remote_ids)
    assert plan.timings_ms["task_preparation"] >= 0.0


def test_porter_planner_plan_requirements_supports_single_requirement(
    three_object_catalog,
):
    requirement = Requirement("r1", "find the first object")
    state = ResidencyState(
        local_ids=frozenset(three_object_catalog.object_ids),
        remote_ids=frozenset(),
    )

    plan = PorterPlanner().plan_requirements(
        three_object_catalog,
        state,
        (requirement,),
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        embedding_space="test/clip",
        constraints=ScheduleConstraints(
            budget_bytes=120,
            max_information_loss_fraction=0.01,
        ),
        support_config=SupportConfig(
            similarity_threshold=0.0,
            top_k_per_requirement=None,
        ),
    )

    assert plan.feasible
    assert plan.target_local_ids == ("a",)
    assert plan.push_ids == ("b", "c")
    assert plan.pull_ids == ()
    assert plan.target_payload_bytes == 120
    assert plan.policy == "porter_treib_log_survival"
    assert plan.information_loss_bits > 0.0
    assert plan.information_loss_fraction == pytest.approx(
        -math.expm1(-math.log(2.0) * plan.information_loss_bits)
    )
    assert 0.0 < plan.information_loss_fraction < 0.01
    assert plan.statistics["requirement_count"] == 1
    assert plan.statistics["coverage_floor"] == pytest.approx(1e-6)
    assert plan.timings_ms["task_preparation"] >= 0.0


def test_plan_task_calls_provider_and_encoder_once_and_checks_space(
    three_object_catalog,
):
    calls = {"provider": 0, "encoder": 0}

    def provide(task):
        calls["provider"] += 1
        assert task == "find cup and water"
        return ("cup", "water source")

    def encode(texts):
        calls["encoder"] += 1
        assert tuple(texts) == ("cup", "water source")
        return np.asarray([[1.0, 0.0], [0.0, 1.0]])

    state = ResidencyState(frozenset({"a", "b", "c"}), frozenset())
    plan = plan_task(
        " find   cup and water ",
        catalog=three_object_catalog,
        state=state,
        requirement_provider=CallbackRequirementProvider(provide),
        text_encoder=CallbackTextEncoder(encode, embedding_space="test/clip"),
        constraints=ScheduleConstraints(budget_bytes=360),
    )
    assert plan.feasible
    assert calls == {"provider": 1, "encoder": 1}

    with pytest.raises(ValueError, match="embedding spaces|do not match"):
        plan_task(
            "find cup and water",
            catalog=three_object_catalog,
            state=state,
            requirement_provider=CallbackRequirementProvider(
                lambda task: ("cup", "water")
            ),
            text_encoder=CallbackTextEncoder(
                lambda texts: np.eye(2), embedding_space="other/clip"
            ),
            constraints=ScheduleConstraints(budget_bytes=360),
        )


def test_plan_from_objects_matches_manual_prepare_and_does_not_mutate_inputs():
    local = {
        "a": {"clip": np.asarray([1.0, 0.0]), "bytes": 100, "payload": object()},
        "b": {"clip": np.asarray([0.0, 1.0]), "bytes": 100, "payload": object()},
    }
    cloud = {
        "b": {"clip": np.asarray([0.0, 2.0]), "bytes": 100, "payload": object()},
        "c": {"clip": np.asarray([1.0, 1.0]), "bytes": 100, "payload": object()},
    }
    local_payloads = {key: value["payload"] for key, value in local.items()}
    cloud_payloads = {key: value["payload"] for key, value in cloud.items()}
    adapter = DictObjectAdapter(clip_key="clip", payload_nbytes_key="bytes")
    provider = CallbackRequirementProvider(lambda task: ("first", "second"))
    encoder = CallbackTextEncoder(lambda texts: np.eye(2), embedding_space="clip/test")
    constraints = ScheduleConstraints(budget_bytes=200)

    direct = plan_from_objects(
        "task",
        local_objects=local,
        cloud_objects=cloud,
        adapter=adapter,
        embedding_space="clip/test",
        requirement_provider=provider,
        text_encoder=encoder,
        constraints=constraints,
        support_config=SupportConfig(
            similarity_threshold=0.0, top_k_per_requirement=None
        ),
    )
    prepared = prepare_objects(
        local_objects=local,
        cloud_objects=cloud,
        adapter=adapter,
        embedding_space="clip/test",
    )
    manual = plan_task(
        "task",
        catalog=prepared.catalog,
        state=prepared.state,
        requirement_provider=provider,
        text_encoder=encoder,
        constraints=constraints,
        support_config=SupportConfig(
            similarity_threshold=0.0, top_k_per_requirement=None
        ),
    )
    assert direct.target_local_ids == manual.target_local_ids
    assert direct.push_ids == manual.push_ids
    assert direct.pull_ids == manual.pull_ids
    assert direct.timings_ms["scene_preparation"] >= 0.0
    assert {key: value["payload"] for key, value in local.items()} == local_payloads
    assert {key: value["payload"] for key, value in cloud.items()} == cloud_payloads


def test_prepare_is_public_alias_for_object_compilation():
    adapter = DictObjectAdapter(clip_key="clip", payload_nbytes_key="bytes")
    prepared = prepare(
        local_objects={"a": {"clip": [1.0, 0.0], "bytes": 10}},
        cloud_objects={},
        adapter=adapter,
        embedding_space="clip/test",
    )
    assert prepared.catalog.object_ids == ("a",)
    assert prepared.state.local_ids == frozenset({"a"})


def test_plan_prepared_calls_custom_policy():
    catalog = _catalog()
    state = ResidencyState(frozenset(catalog.object_ids), frozenset())
    task = _task(catalog)
    constraints = ScheduleConstraints(budget_bytes=200)
    base = TreibResidencyPolicy().select(catalog, state, task, constraints)

    class KeepBCPolicy:
        name = "keep_bc"

        def __init__(self):
            self.calls = 0

        def select(
            self,
            actual_catalog,
            actual_state,
            actual_task,
            actual_constraints,
            *,
            trace=False,
        ):
            self.calls += 1
            assert actual_catalog is catalog
            assert actual_state is state
            assert actual_task is task
            assert actual_constraints is constraints
            return replace(
                base,
                policy=self.name,
                target_local_ids=("b", "c"),
                target_payload_bytes=200,
            )

    policy = KeepBCPolicy()
    plan = plan_prepared(catalog, state, task, constraints, policy=policy)
    assert policy.calls == 1
    assert plan.policy == "keep_bc"
    assert plan.target_local_ids == ("b", "c")


def test_porter_planner_methods_match_module_level_functions(
    three_object_catalog, two_requirements
):
    planner = PorterPlanner()
    state = ResidencyState(frozenset(three_object_catalog.object_ids), frozenset())
    embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    kwargs = dict(
        embedding_space="test/clip",
        constraints=ScheduleConstraints(budget_bytes=360),
        support_config=SupportConfig(
            similarity_threshold=0.0, top_k_per_requirement=None
        ),
    )
    expected = plan_requirements(
        three_object_catalog, state, two_requirements, embeddings, **kwargs
    )
    actual = planner.plan_requirements(
        three_object_catalog, state, two_requirements, embeddings, **kwargs
    )
    assert actual.target_local_ids == expected.target_local_ids
    assert actual.push_ids == expected.push_ids
    assert actual.pull_ids == expected.pull_ids
