from __future__ import annotations

import time
from typing import Mapping

from .catalog import ObjectCatalog, ResidencyState
from .types import (
    ObjectId,
    SchedulePlan,
    TargetSelection,
    validate_object_id,
)


def reconcile_selection(
    catalog: ObjectCatalog,
    state: ResidencyState,
    selection: TargetSelection,
    *,
    timings_ms: Mapping[str, float] | None = None,
) -> SchedulePlan:
    """Turn a target set into logical Push/Pull and physical upload deltas.

    Porter does not execute any transfer.  The returned remote target assumes
    uploads succeed and that Pull keeps the cloud copy.
    """

    started = time.perf_counter()
    if not isinstance(catalog, ObjectCatalog):
        raise TypeError("catalog must be an ObjectCatalog.")
    if not isinstance(state, ResidencyState):
        raise TypeError("state must be a ResidencyState.")
    if not isinstance(selection, TargetSelection):
        raise TypeError("selection must be a TargetSelection.")
    state.validate(catalog)

    raw_target = tuple(
        validate_object_id(value, name="target local object ID")
        for value in selection.target_local_ids
    )
    if len(set(raw_target)) != len(raw_target):
        raise ValueError("TargetSelection contains duplicate object IDs.")
    universe = set(catalog.object_ids)
    target = set(raw_target)
    unknown = target - universe
    if unknown:
        # The catalog order cannot contain unknown values, so repr the set in
        # the validation error rather than pretending to provide an order.
        raise ValueError(f"TargetSelection contains unknown object IDs: {unknown!r}.")

    current_local = set(state.local_ids)
    current_remote = set(state.remote_ids)
    push = current_local - target
    pull = target - current_local
    missing_remote = pull - current_remote
    upload = push - current_remote
    evict_only = push & current_remote
    target_remote = current_remote | push

    # Canonicalize every output and accumulate transfer bytes in one catalog
    # scan.  Returning stable IDs is necessarily O(N); doing eight independent
    # scans made reconciliation noticeable at 10k+ objects.
    ordered_target: list[ObjectId] = []
    ordered_target_remote: list[ObjectId] = []
    ordered_current_local: list[ObjectId] = []
    ordered_current_remote: list[ObjectId] = []
    ordered_push: list[ObjectId] = []
    ordered_pull: list[ObjectId] = []
    ordered_upload: list[ObjectId] = []
    ordered_evict_only: list[ObjectId] = []
    ordered_missing: list[ObjectId] = []
    push_bytes = 0
    pull_bytes = 0
    upload_bytes = 0
    evict_only_bytes = 0
    for row, object_id in enumerate(catalog.object_ids):
        size = int(catalog.payload_nbytes[row])
        if object_id in target:
            ordered_target.append(object_id)
        if object_id in target_remote:
            ordered_target_remote.append(object_id)
        if object_id in current_local:
            ordered_current_local.append(object_id)
        if object_id in current_remote:
            ordered_current_remote.append(object_id)
        if object_id in push:
            ordered_push.append(object_id)
            push_bytes += size
        if object_id in pull:
            ordered_pull.append(object_id)
            pull_bytes += size
        if object_id in upload:
            ordered_upload.append(object_id)
            upload_bytes += size
        if object_id in evict_only:
            ordered_evict_only.append(object_id)
            evict_only_bytes += size
        if object_id in missing_remote:
            ordered_missing.append(object_id)

    feasible = bool(selection.feasible)
    reason = selection.reason
    if missing_remote:
        feasible = False
        reason = "missing_remote_payload:" + ",".join(
            repr(value) for value in ordered_missing
        )
    statistics = dict(selection.statistics)
    statistics.update(
        {
            "logical_push_count": len(push),
            "logical_pull_count": len(pull),
            "upload_count": len(upload),
            "evict_only_count": len(evict_only),
            "logical_push_bytes": push_bytes,
            "logical_pull_bytes": pull_bytes,
            "upload_bytes": upload_bytes,
            "evict_only_bytes": evict_only_bytes,
        }
    )
    timings = {} if timings_ms is None else {
        str(key): float(value) for key, value in timings_ms.items()
    }
    timings["reconcile"] = (time.perf_counter() - started) * 1000.0

    return SchedulePlan(
        policy=selection.policy,
        target_local_ids=tuple(ordered_target),
        target_remote_ids=tuple(ordered_target_remote),
        current_local_ids=tuple(ordered_current_local),
        current_remote_ids=tuple(ordered_current_remote),
        push_ids=tuple(ordered_push),
        pull_ids=tuple(ordered_pull),
        upload_ids=tuple(ordered_upload),
        evict_only_ids=tuple(ordered_evict_only),
        full_information=selection.full_information,
        current_information=selection.current_information,
        target_information=selection.target_information,
        information_loss_bits=selection.information_loss_bits,
        information_loss_fraction=selection.information_loss_fraction,
        current_payload_bytes=selection.current_payload_bytes,
        target_payload_bytes=selection.target_payload_bytes,
        budget_bytes=selection.budget_bytes,
        max_information_loss_bits=selection.max_information_loss_bits,
        max_information_loss_fraction=selection.max_information_loss_fraction,
        feasible=feasible,
        reason=reason,
        full_coverage=selection.full_coverage,
        target_coverage=selection.target_coverage,
        push_trace=selection.push_trace,
        statistics=statistics,
        timings_ms=timings,
    )


__all__ = ["reconcile_selection"]
