"""Porter: mapper-agnostic task-conditioned object residency planning."""

from .adapters import (
    CallbackObjectAdapter,
    DictObjectAdapter,
    ObjectAdapter,
    payload_nbytes,
    prepare_objects,
)
from .catalog import ObjectCatalog, ObjectRecord, PreparedScene, ResidencyState
from .lineage import LineageRegistry, MergeEvent, TombstoneEvent
from .planner import (
    PorterPlanner,
    plan_from_objects,
    plan_prepared,
    plan_requirements,
    plan_task,
)
from .policies import (
    LinearCoverageResidencyPolicy,
    LogSurvivalResidencyPolicy,
    ResidencyPolicy,
    TreibResidencyPolicy,
)
from .reconciliation import reconcile_selection
from .support import (
    DEFAULT_COVERAGE_FLOOR,
    PreparedTask,
    SupportMatrix,
    all_pull_gains,
    all_push_losses,
    all_survival_pull_gains,
    all_survival_push_losses,
    compute_support_matrix,
    effective_support,
    normalized_weights,
    prepare_task,
    requirement_coverage,
    requirement_survival_ratios,
    survival_divergence,
    task_entropy,
    treib_information,
)
from .tasks import (
    CallbackRequirementProvider,
    CallbackTextEncoder,
    RequirementProvider,
    StaticRequirementProvider,
    TextEncoder,
    requirements_from_texts,
)
from .types import (
    ObjectId,
    PushDecision,
    Requirement,
    ScheduleConstraints,
    SchedulePlan,
    SupportConfig,
    TargetSelection,
)

# Concise public name for the cold-path mapper compilation step.
prepare = prepare_objects


__all__ = [
    "CallbackObjectAdapter",
    "CallbackRequirementProvider",
    "CallbackTextEncoder",
    "DictObjectAdapter",
    "DEFAULT_COVERAGE_FLOOR",
    "LineageRegistry",
    "LinearCoverageResidencyPolicy",
    "LogSurvivalResidencyPolicy",
    "MergeEvent",
    "ObjectAdapter",
    "ObjectCatalog",
    "ObjectId",
    "ObjectRecord",
    "PorterPlanner",
    "PreparedScene",
    "PreparedTask",
    "PushDecision",
    "Requirement",
    "RequirementProvider",
    "ResidencyPolicy",
    "ResidencyState",
    "ScheduleConstraints",
    "SchedulePlan",
    "StaticRequirementProvider",
    "SupportConfig",
    "SupportMatrix",
    "TargetSelection",
    "TextEncoder",
    "TombstoneEvent",
    "TreibResidencyPolicy",
    "all_pull_gains",
    "all_push_losses",
    "all_survival_pull_gains",
    "all_survival_push_losses",
    "compute_support_matrix",
    "effective_support",
    "normalized_weights",
    "payload_nbytes",
    "plan_from_objects",
    "plan_prepared",
    "plan_requirements",
    "plan_task",
    "prepare",
    "prepare_objects",
    "prepare_task",
    "reconcile_selection",
    "requirement_coverage",
    "requirement_survival_ratios",
    "requirements_from_texts",
    "task_entropy",
    "treib_information",
    "survival_divergence",
]
