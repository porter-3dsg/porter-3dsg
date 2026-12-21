from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from ._arrays import as_numpy
from .types import Requirement


@runtime_checkable
class RequirementProvider(Protocol):
    def decompose(self, task: str) -> Sequence[Requirement]: ...


@runtime_checkable
class TextEncoder(Protocol):
    @property
    def embedding_space(self) -> str: ...

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def requirements_from_texts(
    texts: Sequence[str], *, weights: Sequence[float] | None = None
) -> tuple[Requirement, ...]:
    raw_texts = list(texts)
    if weights is not None and len(weights) != len(raw_texts):
        raise ValueError("weights must have one entry per input requirement text.")
    raw_weights = [1.0] * len(raw_texts) if weights is None else list(weights)
    distinct: list[tuple[str, float]] = []
    seen: set[str] = set()
    for raw_text, weight in zip(raw_texts, raw_weights):
        text = " ".join(str(raw_text).strip().split())
        if not text or text in seen:
            continue
        seen.add(text)
        distinct.append((text, weight))
    if not distinct:
        raise ValueError("At least one distinct non-empty requirement text is required.")
    return tuple(
        Requirement(id=f"r{index}", text=text, weight=weight)
        for index, (text, weight) in enumerate(distinct, start=1)
    )


def _normalise_provider_output(values: Sequence[Any]) -> tuple[Requirement, ...]:
    output: list[Requirement] = []
    for index, value in enumerate(values, start=1):
        if isinstance(value, Requirement):
            output.append(value)
        elif isinstance(value, str):
            output.append(Requirement(id=f"r{index}", text=value))
        elif isinstance(value, Mapping):
            output.append(
                Requirement(
                    id=str(value.get("id") or f"r{index}"),
                    text=str(value.get("text") or value.get("requirement") or ""),
                    weight=float(value.get("weight", 1.0)),
                )
            )
        else:
            raise TypeError(
                "Requirement provider values must be Requirement, str, or mapping."
            )
    return tuple(output)


@dataclass(frozen=True, slots=True)
class CallbackRequirementProvider:
    callback: Callable[[str], Sequence[Any]]

    def decompose(self, task: str) -> tuple[Requirement, ...]:
        text = " ".join(str(task).strip().split())
        if not text:
            raise ValueError("task must be non-empty.")
        return _normalise_provider_output(self.callback(text))


class StaticRequirementProvider:
    def __init__(self, mapping: Mapping[str, Sequence[Any]]):
        self._mapping = {str(key): tuple(value) for key, value in mapping.items()}

    def decompose(self, task: str) -> tuple[Requirement, ...]:
        if task not in self._mapping:
            raise KeyError(f"No static requirements for task: {task}")
        return _normalise_provider_output(self._mapping[task])


@dataclass(frozen=True, slots=True)
class CallbackTextEncoder:
    callback: Callable[[Sequence[str]], Any]
    embedding_space: str

    def __post_init__(self) -> None:
        space = str(self.embedding_space).strip()
        if not space:
            raise ValueError("embedding_space must be non-empty.")
        object.__setattr__(self, "embedding_space", space)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return as_numpy(self.callback(tuple(texts)))
