from __future__ import annotations

import numpy as np
import pytest

from porter.catalog import ObjectCatalog, ObjectRecord
from porter.support import (
    SupportMatrix,
    all_pull_gains,
    all_push_losses,
    compute_support_matrix,
    prepare_task,
    requirement_coverage,
    task_entropy,
    treib_information,
)
from porter.tasks import (
    CallbackRequirementProvider,
    CallbackTextEncoder,
    RequirementProvider,
    StaticRequirementProvider,
    TextEncoder,
    requirements_from_texts,
)
from porter.types import Requirement, SupportConfig


def test_requirements_from_texts_normalizes_deduplicates_and_assigns_ids():
    values = requirements_from_texts(["  red   cup ", "", "red cup", "water source"])
    assert [(item.id, item.text, item.weight) for item in values] == [
        ("r1", "red cup", 1.0),
        ("r2", "water source", 1.0),
    ]
    weighted = requirements_from_texts(["cup", "cup"], weights=[1.0, 2.0])
    assert weighted == (Requirement("r1", "cup", 1.0),)
    with pytest.raises(ValueError, match="one entry per input"):
        requirements_from_texts(["cup", "cup"], weights=[1.0])


def test_requirement_providers_normalize_supported_outputs():
    callback = CallbackRequirementProvider(
        lambda task: [
            "red cup",
            {"id": "water", "text": "water source", "weight": 2.0},
        ]
    )
    assert isinstance(callback, RequirementProvider)
    assert callback.decompose(" make   coffee ") == (
        Requirement("r1", "red cup"),
        Requirement("water", "water source", 2.0),
    )
    with pytest.raises(ValueError, match="non-empty"):
        callback.decompose("  ")

    static = StaticRequirementProvider({"task": ["cup", "water"]})
    assert [item.text for item in static.decompose("task")] == ["cup", "water"]
    with pytest.raises(KeyError, match="No static requirements"):
        static.decompose("missing")


def test_callback_text_encoder_exposes_embedding_space_and_array():
    encoder = CallbackTextEncoder(
        lambda texts: [[float(index), 1.0] for index, _ in enumerate(texts)],
        embedding_space=" clip/test ",
    )
    assert isinstance(encoder, TextEncoder)
    assert encoder.embedding_space == "clip/test"
    assert encoder.encode(("a", "b")).shape == (2, 2)
    with pytest.raises(ValueError, match="non-empty"):
        CallbackTextEncoder(lambda texts: texts, embedding_space=" ")


def test_compute_support_matrix_normalizes_text_and_applies_anchor_scale():
    catalog = ObjectCatalog.from_records(
        [
            ObjectRecord("x", [2.0, 0.0], 1),
            ObjectRecord("y", [0.0, 5.0], 1),
            ObjectRecord("z", [1.0, 1.0], 1),
        ],
        embedding_space="clip/test",
    )
    requirements = (Requirement("rx", "x"), Requirement("ry", "y"))
    support = compute_support_matrix(
        catalog,
        requirements,
        np.asarray([[9.0, 0.0], [0.0, 3.0]]),
        config=SupportConfig(
            similarity_threshold=0.0,
            anchor_support_scale=0.25,
            top_k_per_requirement=None,
        ),
    )
    assert support.object_ids == ("x", "y", "z")
    np.testing.assert_allclose(support.full[2], [np.sqrt(0.5), np.sqrt(0.5)], rtol=1e-6)
    np.testing.assert_allclose(support.anchor, 0.25 * support.full)
    assert np.all(support.full < 1.0)


def test_top_k_cutoff_ties_use_canonical_catalog_order():
    catalog = ObjectCatalog.from_records(
        [ObjectRecord(object_id, [1.0, 0.0], 1) for object_id in ("d", "b", "c", "a")],
        embedding_space="clip/test",
    )
    requirements = (Requirement("r1", "one"), Requirement("r2", "two"))
    support = compute_support_matrix(
        catalog,
        requirements,
        np.asarray([[1.0, 0.0], [1.0, 0.0]]),
        config=SupportConfig(similarity_threshold=0.0, top_k_per_requirement=2),
    )
    assert catalog.object_ids == ("a", "b", "c", "d")
    assert np.flatnonzero(support.full[:, 0]).tolist() == [0, 1]
    assert np.flatnonzero(support.full[:, 1]).tolist() == [0, 1]


def test_noisy_or_coverage_and_closed_form_losses_match_recomputation(two_requirements):
    np.testing.assert_allclose(requirement_coverage(np.asarray([[0.8], [0.7]])), [0.94])
    support = SupportMatrix(
        full=np.asarray([[0.9, 0.1], [0.8, 0.0], [0.0, 1.0]]),
        anchor=np.asarray([[0.2, 0.0], [0.1, 0.0], [0.0, 0.0]]),
        object_ids=("a", "b", "c"),
        requirement_ids=("r1", "r2"),
    )
    resident = np.ones(3, dtype=bool)
    before = treib_information(support, resident, two_requirements)
    losses = all_push_losses(support, resident, two_requirements)
    for row in range(3):
        after = resident.copy()
        after[row] = False
        expected = before - treib_information(support, after, two_requirements)
        np.testing.assert_allclose(losses[row], expected, rtol=1e-9, atol=1e-12)

    after = resident.copy()
    after[0] = False
    np.testing.assert_allclose(
        all_pull_gains(support, after, two_requirements)[0],
        losses[0],
        rtol=1e-9,
        atol=1e-12,
    )


def test_support_matrix_owns_read_only_arrays_and_validates_anchor():
    source = np.asarray([[0.5, 0.4]], dtype=np.float32)
    support = SupportMatrix(
        full=source,
        anchor=np.zeros_like(source),
        object_ids=("object",),
        requirement_ids=("r1", "r2"),
    )
    source[0, 0] = 0.0
    assert support.full[0, 0] == 0.5
    with pytest.raises(ValueError, match="read-only"):
        support.full[0, 0] = 0.2
    with pytest.raises(ValueError, match="anchor <= full|Anchor support"):
        SupportMatrix(
            full=[[0.5, 0.4]],
            anchor=[[0.6, 0.0]],
            object_ids=("object",),
            requirement_ids=("r1", "r2"),
        )


@pytest.mark.parametrize(
    "embeddings",
    [
        np.zeros((2, 2)),
        np.asarray([[1.0, 0.0], [np.nan, 0.0]]),
        np.ones((2, 3)),
        np.ones((1, 2)),
    ],
)
def test_compute_support_rejects_bad_text_embeddings(
    three_object_catalog, two_requirements, embeddings
):
    with pytest.raises(ValueError):
        compute_support_matrix(three_object_catalog, two_requirements, embeddings)


def test_support_accepts_single_requirement_and_zero_entropy(three_object_catalog):
    single = (Requirement("r1", "one"),)
    support = compute_support_matrix(
        three_object_catalog,
        single,
        np.asarray([[1.0, 0.0]]),
    )
    assert support.full.shape == (3, 1)
    assert support.requirement_ids == ("r1",)
    assert task_entropy(single) == 0.0

    prepared = prepare_task(
        three_object_catalog,
        single,
        np.asarray([[1.0, 0.0]]),
        embedding_space=three_object_catalog.embedding_space,
    )
    assert prepared.entropy_bits == 0.0
    np.testing.assert_allclose(prepared.weights, [1.0])

    # H(Y) can also be zero for multiple requirements when all normalized
    # mass lies on one requirement; support construction remains well-defined.
    zero_entropy_multiple = (
        Requirement("r1", "one", 1.0),
        Requirement("r2", "two", 0.0),
    )
    multi_support = compute_support_matrix(
        three_object_catalog,
        zero_entropy_multiple,
        np.asarray([[1.0, 0.0], [0.0, 1.0]]),
    )
    assert multi_support.full.shape == (3, 2)
    assert task_entropy(zero_entropy_multiple) == 0.0


def test_compute_support_still_rejects_empty_requirements(three_object_catalog):
    with pytest.raises(ValueError, match="At least one requirement"):
        compute_support_matrix(
            three_object_catalog,
            (),
            np.empty((0, three_object_catalog.feature_dim), dtype=np.float32),
        )


def test_prepare_task_checks_embedding_space_and_freezes_weights(
    three_object_catalog, two_requirements
):
    embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="do not match"):
        prepare_task(
            three_object_catalog,
            two_requirements,
            embeddings,
            embedding_space="different/clip",
        )
    prepared = prepare_task(
        three_object_catalog,
        two_requirements,
        embeddings,
        embedding_space="test/clip",
        config=SupportConfig(top_k_per_requirement=None),
    )
    assert prepared.catalog_id == three_object_catalog.catalog_id
    assert prepared.entropy_bits == pytest.approx(1.0)
    assert not prepared.weights.flags.writeable
    np.testing.assert_allclose(prepared.weights, [0.5, 0.5])


def test_treib_rejects_requirement_order_mismatch(two_requirements):
    support = SupportMatrix(
        full=np.ones((1, 2)) * 0.5,
        anchor=np.zeros((1, 2)),
        object_ids=("a",),
        requirement_ids=("r1", "r2"),
    )
    with pytest.raises(ValueError, match="order"):
        treib_information(
            support, np.ones(1, dtype=bool), tuple(reversed(two_requirements))
        )


def test_single_requirement_treib_bits_remain_zero():
    requirements = (Requirement("r1", "one"),)
    support = SupportMatrix(
        full=np.asarray([[0.9], [0.4]], dtype=np.float32),
        anchor=np.zeros((2, 1), dtype=np.float32),
        object_ids=("a", "b"),
        requirement_ids=("r1",),
    )
    resident = np.ones(2, dtype=bool)
    assert treib_information(support, resident, requirements) == 0.0
    np.testing.assert_array_equal(
        all_push_losses(support, resident, requirements),
        np.zeros(2),
    )
    resident[1] = False
    assert all_pull_gains(support, resident, requirements)[1] == 0.0


def test_task_entropy_reflects_requirement_weights():
    assert task_entropy(
        (Requirement("a", "a"), Requirement("b", "b"))
    ) == pytest.approx(1.0)
    assert task_entropy(
        (
            Requirement("a", "a", 1.0),
            Requirement("b", "b", 1.0),
            Requirement("c", "c", 1.0),
        )
    ) == pytest.approx(np.log2(3.0))
