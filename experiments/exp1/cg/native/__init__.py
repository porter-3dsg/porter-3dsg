"""JITOMA Tier-2 event order, independent of ConceptGraphs and Torch."""


def ordered_events(events):
    """Order one frame: finish prior queries, inject, then query newly injected tasks."""
    events = list(events)
    starts = {e["task_id"] for e in events if e["type"] == "inject"}

    def priority(event):
        if event["type"] == "inject":
            return 1
        if event["type"] == "query":
            return 2 if event["task_id"] in starts else 0
        raise ValueError(f"Unexpected Tier-2 event: {event['type']}")

    return sorted(events, key=priority)
