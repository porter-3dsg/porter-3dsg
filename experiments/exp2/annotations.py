from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from .geometry import Box3D


@dataclass(frozen=True, slots=True)
class Tier3Requirement:
    """One independently required object in a JITOMA Tier-3 task.

    Multiple ``gt_boxes`` denote alternative valid instances of this one
    requirement.  Matching any one of them is sufficient.
    """

    slot_id: str
    label: str
    gt_boxes: list[Box3D]
    explicit: bool
    required: bool = True
    source_single_task: str | None = None
    interaction_role: str | None = None


@dataclass(frozen=True, slots=True)
class Tier3TaskSpec:
    task_id: str
    task_text: str
    scene: str
    requirements: list[Tier3Requirement]

    @property
    def required_groups(self) -> list[Tier3Requirement]:
        return [item for item in self.requirements if item.required]


@dataclass(frozen=True, slots=True)
class Tier3Suite:
    scene: str
    version: str | None
    tasks: list[Tier3TaskSpec]
    raw: dict[str, Any] = field(default_factory=dict)


def tier3_annotation_path(benchmark_root: str | Path, scene: str) -> Path:
    return Path(benchmark_root) / "annotations" / "tier3_complex" / f"{scene}.yaml"


def _load_requirement(
    payload: Mapping[str, Any],
    *,
    slot_id: str,
    explicit: bool,
    task_text: str,
) -> Tier3Requirement:
    label = str(payload.get("label", "")).strip()
    if not label:
        raise ValueError(
            f"Tier-3 task `{task_text}` requirement `{slot_id}` has no label."
        )
    raw_boxes = payload.get("boxes")
    if not isinstance(raw_boxes, list) or not raw_boxes:
        raise ValueError(
            f"Tier-3 task `{task_text}` requirement `{slot_id}` has no GT boxes."
        )
    boxes = [
        Box3D.from_mapping(item, label=label)
        for item in raw_boxes
        if isinstance(item, Mapping)
    ]
    if not boxes:
        raise ValueError(
            f"Tier-3 task `{task_text}` requirement `{slot_id}` has no valid GT boxes."
        )
    return Tier3Requirement(
        slot_id=str(payload.get("slot_id") or slot_id),
        label=label,
        gt_boxes=boxes,
        explicit=bool(explicit),
        required=bool(payload.get("required", True)),
        source_single_task=(
            None
            if payload.get("source_single_task") is None
            else str(payload["source_single_task"])
        ),
        interaction_role=(
            None
            if payload.get("interaction_role") is None
            else str(payload["interaction_role"])
        ),
    )


def load_tier3(benchmark_root: str | Path, scene: str) -> Tier3Suite:
    """Load canonical ``annotations/tier3_complex/<scene>.yaml``."""

    path = tier3_annotation_path(benchmark_root, scene)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    annotation_scene = str(payload.get("scene", "")).strip()
    if not annotation_scene:
        raise ValueError(f"JITOMA Tier-3 annotation is missing scene: {path}")
    if annotation_scene != str(scene):
        raise ValueError(
            f"Requested scene `{scene}` but Tier-3 annotation contains "
            f"`{annotation_scene}`: {path}"
        )
    raw_tasks = payload.get("tasks")
    if not isinstance(raw_tasks, list):
        raise ValueError(f"JITOMA Tier-3 tasks must be a list: {path}")

    tasks: list[Tier3TaskSpec] = []
    for task_index, raw_task in enumerate(raw_tasks, start=1):
        if not isinstance(raw_task, Mapping):
            raise ValueError(f"Tier-3 task #{task_index} must be a mapping: {path}")
        task_text = str(raw_task.get("task_text", "")).strip()
        if not task_text:
            raise ValueError(f"Tier-3 task #{task_index} has no task_text: {path}")
        explicit_payload = raw_task.get("explicit_object")
        if not isinstance(explicit_payload, Mapping):
            raise ValueError(f"Tier-3 task `{task_text}` has no explicit_object.")
        raw_implicit = raw_task.get("implicit_objects", [])
        if raw_implicit is None:
            raw_implicit = []
        if not isinstance(raw_implicit, list):
            raise ValueError(
                f"Tier-3 task `{task_text}` implicit_objects must be a list."
            )
        if len(raw_implicit) > 2:
            raise ValueError(
                f"Tier-3 task `{task_text}` has more than two implicit objects."
            )

        requirements = [
            _load_requirement(
                explicit_payload,
                slot_id="primary",
                explicit=True,
                task_text=task_text,
            )
        ]
        requirements.extend(
            _load_requirement(
                item,
                slot_id=f"related_{index}",
                explicit=False,
                task_text=task_text,
            )
            for index, item in enumerate(raw_implicit, start=1)
            if isinstance(item, Mapping)
        )
        if len(requirements) != 1 + len(raw_implicit):
            raise ValueError(
                f"Tier-3 task `{task_text}` contains a malformed implicit object."
            )
        slot_ids = [item.slot_id for item in requirements]
        if len(set(slot_ids)) != len(slot_ids):
            raise ValueError(f"Tier-3 task `{task_text}` has duplicate slot IDs.")
        tasks.append(
            Tier3TaskSpec(
                task_id=str(
                    raw_task.get("task_id")
                    or f"{annotation_scene}_complex_{task_index:03d}"
                ),
                task_text=task_text,
                scene=annotation_scene,
                requirements=requirements,
            )
        )
    return Tier3Suite(
        scene=annotation_scene,
        version=(None if payload.get("version") is None else str(payload["version"])),
        tasks=tasks,
        raw=dict(payload),
    )
