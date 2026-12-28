"""Optional SAM-only ConceptGraphs detection cache for JITOMA RGB frames."""
import argparse
import gzip
from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np

from .. import SCENES
from .mapping import cache_dir


def dense_masks(masks):
    """Convert SAM XYWH to the XYXY format used by CG's crop encoder."""
    xyxy = np.asarray([m["bbox"] for m in masks]).reshape(-1, 4)
    xyxy[:, 2:] += xyxy[:, :2]
    return SimpleNamespace(
        xyxy=xyxy, class_id=np.zeros(len(masks), dtype=np.int64),
        confidence=np.asarray([m["predicted_iou"] for m in masks]),
        mask=np.asarray([m["segmentation"] for m in masks]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    args = parser.parse_args()

    import cv2
    import open_clip
    import torch
    from conceptgraph.utils.model_utils import compute_clip_features
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    root = args.benchmark / "scenes" / args.scene / "images"
    cache = cache_dir(args.artifact_root, args.scene)
    if not torch.cuda.is_available():
        raise RuntimeError("ConceptGraphs compute_clip_features requires CUDA")
    sam = sam_model_registry["vit_h"](checkpoint=str(args.sam_checkpoint)).cuda()
    generator = SamAutomaticMaskGenerator(
        sam, points_per_side=12, points_per_batch=144, pred_iou_thresh=0.88,
        stability_score_thresh=0.95, crop_n_layers=0, min_mask_region_area=100,
    )
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-H-14", "laion2b_s32b_b79k")
    model = model.cuda()
    tokenizer = open_clip.get_tokenizer("ViT-H-14")
    cache.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        for frame in range(SCENES[args.scene][0]):
            path = root / f"rgb_{frame}.jpg"
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            objects = dense_masks(generator.generate(rgb))
            record = dict(vars(objects), classes=["item"])
            if len(objects.xyxy):
                crops, features, text = compute_clip_features(
                    rgb, objects, model, preprocess, tokenizer, record["classes"], "cuda"
                )
                record.update(image_crops=crops, image_feats=features, text_feats=text)
            with gzip.open(cache / f"rgb_{frame}.pkl.gz", "xb") as fh:
                pickle.dump(record, fh)


if __name__ == "__main__":
    main()
