from __future__ import annotations

from dataclasses import replace
import time
from typing import Any, Mapping, Sequence

import numpy as np

from ._arrays import as_numpy
from .adapters import ObjectAdapter, prepare_objects
from .catalog import ObjectCatalog, PreparedScene, ResidencyState
from .policies import ResidencyPolicy, TreibResidencyPolicy
from .reconciliation import reconcile_selection
from .support import PreparedTask, prepare_task
from .tasks import RequirementProvider, TextEncoder
from .types import Requirement, ScheduleConstraints, SchedulePlan, SupportConfig


# Also expose these composition primitives from ``porter.planner`` so users
# can discover the complete pipeline from one module.  Their implementation
# remains in the focused adapter/reconciliation modules.
prepare = prepare_objects


def _merged_timings(
    plan: SchedulePlan,
    additions: Mapping[str, float],
) -> SchedulePlan:
    values = dict(plan.timings_ms)
    values.update({str(key): float(value) for key, value in additions.items()})
    return replace(plan, timings_ms=values)


class PorterPlanner:
    """Combine task preparation, target selection, and residency reconciliation."""

    __slots__ = ("_policy",)

    def __init__(self, policy: ResidencyPolicy | None = None) -> None:
        resolved = TreibResidencyPolicy() if policy is None else policy
        if not callable(getattr(resolved, "select", None)):
            raise TypeError("policy must implement ResidencyPolicy.select().")
        self._policy = resolved

    @property
    def policy(self) -> ResidencyPolicy:
        return self._policy

    def plan_prepared(
        self,
        catalog: ObjectCatalog,
        state: ResidencyState,
        task: PreparedTask,
        constraints: ScheduleConstraints,
        *,
        trace: bool = False,
    ) -> SchedulePlan:
        started = time.perf_counter()
        selection_started = time.perf_counter()
        selection = self._policy.select(
            catalog,
            state,
            task,
            constraints,
            trace=trace,
        )
        selection_ms = (time.perf_counter() - selection_started) * 1000.0
        plan = reconcile_selection(
            catalog,
            state,
            selection,
            timings_ms={"selection": selection_ms},
        )
        return _merged_timings(
            plan,
            {"total": (time.perf_counter() - started) * 1000.0},
        )

    def plan_requirements(
        self,
        catalog: ObjectCatalog,
        state: ResidencyState,
        requirements: Sequence[Requirement],
        requirement_embeddings: np.ndarray,
        *,
        embedding_space: str,
        constraints: ScheduleConstraints,
        support_config: SupportConfig | None = None,
        trace: bool = False,
    ) -> SchedulePlan:
        started = time.perf_counter()
        task_started = time.perf_counter()
        task = prepare_task(
            catalog,
            requirements,
            requirement_embeddings,
            embedding_space=embedding_space,
            config=support_config,
        )
        task_ms = (time.perf_counter() - task_started) * 1000.0
        plan = self.plan_prepared(catalog, state, task, constraints, trace=trace)
        return _merged_timings(
            plan,
            {
                "task_preparation": task_ms,
                "total": (time.perf_counter() - started) * 1000.0,
            },
        )

    def plan_task(
        self,
        task_text: str,
        *,
        catalog: ObjectCatalog,
        state: ResidencyState,
        requirement_provider: RequirementProvider,
        text_encoder: TextEncoder,
        constraints: ScheduleConstraints,
        support_config: SupportConfig | None = None,
        trace: bool = False,
    ) -> SchedulePlan:
        started = time.perf_counter()
        text = " ".join(str(task_text).strip().split())
        if not text:
            raise ValueError("task_text must be non-empty.")
        if not callable(getattr(requirement_provider, "decompose", None)):
            raise TypeError("requirement_provider must implement decompose(task).")
        if not callable(getattr(text_encoder, "encode", None)):
            raise TypeError("text_encoder must implement encode(texts).")
        if not isinstance(catalog, ObjectCatalog):
            raise TypeError("catalog must be an ObjectCatalog.")
        if not isinstance(state, ResidencyState):
            raise TypeError("state must be a ResidencyState.")
        if not isinstance(constraints, ScheduleConstraints):
            raise TypeError("constraints must be ScheduleConstraints.")
        embedding_space = str(getattr(text_encoder, "embedding_space", "")).strip()
        if not embedding_space:
            raise ValueError("text_encoder.embedding_space must be non-empty.")
        if embedding_space != catalog.embedding_space:
            raise ValueError(
                "Text/object embedding spaces do not match: "
                f"{embedding_space!r} != {catalog.embedding_space!r}."
            )

        decomposition_started = time.perf_counter()
        requirements = tuple(requirement_provider.decompose(text))
        decomposition_ms = (time.perf_counter() - decomposition_started) * 1000.0
        if not requirements:
            raise ValueError("Requirement provider returned no requirements.")
        if not all(isinstance(item, Requirement) for item in requirements):
            raise TypeError(
                "Requirement provider must return Requirement values; use "
                "CallbackRequirementProvider to normalize strings or mappings."
            )

        encoding_started = time.perf_counter()
        requirement_embeddings = as_numpy(
            text_encoder.encode(tuple(item.text for item in requirements))
        )
        encoding_ms = (time.perf_counter() - encoding_started) * 1000.0

        plan = self.plan_requirements(
            catalog,
            state,
            requirements,
            requirement_embeddings,
            embedding_space=embedding_space,
            constraints=constraints,
            support_config=support_config,
            trace=trace,
        )
        return _merged_timings(
            plan,
            {
                "requirement_decomposition": decomposition_ms,
                "text_encoding": encoding_ms,
                "total": (time.perf_counter() - started) * 1000.0,
            },
        )

    def plan_from_objects(
        self,
        task_text: str,
        *,
        local_objects: Mapping[Any, Any],
        cloud_objects: Mapping[Any, Any],
        adapter: ObjectAdapter[Any, Any],
        embedding_space: str,
        requirement_provider: RequirementProvider,
        text_encoder: TextEncoder,
        constraints: ScheduleConstraints,
        cloud_adapter: ObjectAdapter[Any, Any] | None = None,
        support_config: SupportConfig | None = None,
        trace: bool = False,
    ) -> SchedulePlan:
        started = time.perf_counter()
        scene: PreparedScene = prepare_objects(
            local_objects=local_objects,
            cloud_objects=cloud_objects,
            adapter=adapter,
            cloud_adapter=cloud_adapter,
            embedding_space=embedding_space,
        )
        plan = self.plan_task(
            task_text,
            catalog=scene.catalog,
            state=scene.state,
            requirement_provider=requirement_provider,
            text_encoder=text_encoder,
            constraints=constraints,
            support_config=support_config,
            trace=trace,
        )
        return _merged_timings(
            plan,
            {
                "scene_preparation": scene.preparation_ms,
                "total": (time.perf_counter() - started) * 1000.0,
            },
        )


def plan_prepared(
    catalog: ObjectCatalog,
    state: ResidencyState,
    task: PreparedTask,
    constraints: ScheduleConstraints,
    *,
    policy: ResidencyPolicy | None = None,
    trace: bool = False,
) -> SchedulePlan:
    return PorterPlanner(policy).plan_prepared(
        catalog,
        state,
        task,
        constraints,
        trace=trace,
    )


def plan_requirements(
    catalog: ObjectCatalog,
    state: ResidencyState,
    requirements: Sequence[Requirement],
    requirement_embeddings: np.ndarray,
    *,
    embedding_space: str,
    constraints: ScheduleConstraints,
    support_config: SupportConfig | None = None,
    policy: ResidencyPolicy | None = None,
    trace: bool = False,
) -> SchedulePlan:
    return PorterPlanner(policy).plan_requirements(
        catalog,
        state,
        requirements,
        requirement_embeddings,
        embedding_space=embedding_space,
        constraints=constraints,
        support_config=support_config,
        trace=trace,
    )


def plan_task(
    task_text: str,
    *,
    catalog: ObjectCatalog,
    state: ResidencyState,
    requirement_provider: RequirementProvider,
    text_encoder: TextEncoder,
    constraints: ScheduleConstraints,
    support_config: SupportConfig | None = None,
    policy: ResidencyPolicy | None = None,
    trace: bool = False,
) -> SchedulePlan:
    return PorterPlanner(policy).plan_task(
        task_text,
        catalog=catalog,
        state=state,
        requirement_provider=requirement_provider,
        text_encoder=text_encoder,
        constraints=constraints,
        support_config=support_config,
        trace=trace,
    )


def plan_from_objects(
    task_text: str,
    *,
    local_objects: Mapping[Any, Any],
    cloud_objects: Mapping[Any, Any],
    adapter: ObjectAdapter[Any, Any],
    embedding_space: str,
    requirement_provider: RequirementProvider,
    text_encoder: TextEncoder,
    constraints: ScheduleConstraints,
    cloud_adapter: ObjectAdapter[Any, Any] | None = None,
    support_config: SupportConfig | None = None,
    policy: ResidencyPolicy | None = None,
    trace: bool = False,
) -> SchedulePlan:
    return PorterPlanner(policy).plan_from_objects(
        task_text,
        local_objects=local_objects,
        cloud_objects=cloud_objects,
        adapter=adapter,
        embedding_space=embedding_space,
        requirement_provider=requirement_provider,
        text_encoder=text_encoder,
        constraints=constraints,
        cloud_adapter=cloud_adapter,
        support_config=support_config,
        trace=trace,
    )


__all__ = [
    "PorterPlanner",
    "plan_from_objects",
    "plan_prepared",
    "plan_requirements",
    "plan_task",
    "prepare",
    "reconcile_selection",
]
