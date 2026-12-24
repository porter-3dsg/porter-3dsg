"""Only numeric arrays and identifiers are read from the frozen maps."""

from dataclasses import dataclass
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from porter import ObjectCatalog

from . import SPACE
from .geometry import Box3D
from .prepare import prompt_hashes, texts_for


@dataclass
class Inputs:
    catalog: ObjectCatalog
    embeddings: np.ndarray
    boxes: list[Box3D]
    text: dict[str, np.ndarray]


def load_scene(archive: ZipFile, scene: str, tasks) -> Inputs:
    texts = texts_for(tasks)
    with np.load(BytesIO(archive.read(scene + ".npz")), allow_pickle=False) as a:
        if str(a["embedding_space"]) != SPACE:
            raise ValueError(f"{scene}: incompatible embedding space")
        ids = tuple(a["object_ids"].tolist())
        features = a["embeddings"]
        catalog = ObjectCatalog(
            object_ids=ids,
            embeddings=features,
            payload_nbytes=a["payload_nbytes"],
            embedding_space=SPACE,
        )
        if ids != catalog.object_ids or catalog.catalog_id != str(a["catalog_id"]):
            raise ValueError(f"{scene}: inconsistent features, costs or object order")
        if not np.array_equal(a["text_keys"], prompt_hashes(texts)):
            raise ValueError(
                f"{scene}: annotations do not match the frozen text features"
            )
        vectors = a["text_features"]
        if (
            vectors.shape != (len(texts), features.shape[1])
            or not np.isfinite(vectors).all()
        ):
            raise ValueError(f"{scene}: invalid text features")
        centers, extents, rotations = (
            a["box_centers"],
            a["box_extents"],
            a["box_rotations_wxyz"],
        )
        if (
            centers.shape != (len(ids), 3)
            or extents.shape != centers.shape
            or rotations.shape != (len(ids), 4)
        ):
            raise ValueError(f"{scene}: invalid box dimensions")
        boxes = [
            Box3D(c.tolist(), e.tolist(), None if np.isnan(r).all() else r.tolist())
            for c, e, r in zip(centers, extents, rotations)
        ]
    return Inputs(catalog, features, boxes, dict(zip(texts, vectors)))
