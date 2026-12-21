from __future__ import annotations

import numpy as np
import pytest

from porter.catalog import ObjectCatalog, ObjectRecord
from porter.types import Requirement


@pytest.fixture
def two_requirements() -> tuple[Requirement, Requirement]:
    return (
        Requirement(id="r1", text="first object"),
        Requirement(id="r2", text="second object"),
    )


@pytest.fixture
def three_object_catalog() -> ObjectCatalog:
    return ObjectCatalog.from_records(
        (
            ObjectRecord("a", np.asarray([1.0, 0.0]), 120),
            ObjectRecord("b", np.asarray([0.0, 1.0]), 240),
            ObjectRecord("c", np.asarray([1.0, 1.0]), 360),
        ),
        embedding_space="test/clip",
    )
