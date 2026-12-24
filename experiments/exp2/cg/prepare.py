"""Author-side packaging. No RGB, depth, payloads, annotation text or scores."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np

from . import SCENES, SPACE
from .annotations import load_tier3


def texts_for(tasks):
    """Encode in the same per-scene order as the paper, without repeated prompts."""
    texts = {}
    for task in tasks:
        texts[task.task_text] = None
        for group in task.required_groups:
            texts[group.label] = None
    return list(texts)


def prompt_hashes(texts):
    return np.array([hashlib.sha256(s.encode()).hexdigest() for s in texts])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/porter-fig2-v1.zip"))
    args = parser.parse_args()
    import open_clip
    import torch

    _, model_name, weights = SPACE.split(":")
    model, _, _ = open_clip.create_model_and_transforms(
        model_name, weights, device="cpu"
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    members = {}
    for scene in SCENES:
        folder = args.maps / f"{scene}_stride1_seed0"
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["scene"] != scene or manifest["embedding_space"] != SPACE:
            raise ValueError(f"Incompatible map for {scene}")
        texts = texts_for(load_tier3(args.benchmark, scene).tasks)
        with torch.inference_mode():
            tokens = tokenizer([" ".join(s.split()) for s in texts])
            features = torch.nn.functional.normalize(model.encode_text(tokens), dim=-1)
        with np.load(folder / "catalog.npz", allow_pickle=False) as source:
            arrays = {
                key: source[key]
                for key in (
                    "embeddings",
                    "payload_nbytes",
                    "box_centers",
                    "box_extents",
                    "box_rotations_wxyz",
                )
            }
        buf = BytesIO()
        np.savez_compressed(
            buf,
            **arrays,
            object_ids=np.asarray(manifest["object_ids"], dtype=np.int64),
            catalog_id=manifest["catalog_id"],
            embedding_space=SPACE,
            text_keys=prompt_hashes(texts),
            text_features=features.numpy().astype(np.float32),
        )
        members[scene + ".npz"] = buf.getvalue()
        print(
            f"{scene}: {len(arrays['embeddings'])} objects, {len(texts)} text features"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "x") as z:
        for name, content in members.items():
            z.writestr(ZipInfo(name), content)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == "__main__":
    main()
