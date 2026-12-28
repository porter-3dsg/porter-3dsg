"""Lossless snapshot packing: intern repeated float32 vectors, never pickle."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np

from . import LOSS_LIMIT, SCENES

ARCHIVE_NAME = "porter-exp1-cg-v1.zip"
ARCHIVE_URL = f"https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.2/{ARCHIVE_NAME}"
ARCHIVE_DIGEST = Path(__file__).with_name("archive.sha256")

# Only these fields are ever copied from trusted native captures.
FIELDS = {
    "switch": ("text", "ids", "features", "sizes", "local", "remote", "phrases",
               "weights", "requirement_features"),
    "query": ("text", "ids", "features", "boxes", "gt", "query"),
    "vanilla": ("text", "ids", "features", "boxes"),
}


def collect(folder: Path):
    """Read the native inputs for one scene; Vanilla is optional on new runs."""
    with np.load(folder / "counts.npz", allow_pickle=False) as counts:
        data = {k: counts[k] for k in ("frames", "final", "peak")}
    capture = folder / "capture.json"
    if capture.exists():
        settings = json.loads(capture.read_text())
        if settings["budget_bytes"] is not None:
            data["budget_bytes"] = settings["budget_bytes"]
        elif settings["max_information_loss_fraction"] != LOSS_LIMIT:
            raise ValueError("Unexpected information-loss constraint")
    meta = folder / "vanilla_counts.json"
    if meta.exists() != any(folder.glob("vanilla_*.npz")):
        raise ValueError("Incomplete Vanilla capture: expected both counts and query frames")
    if meta.exists():
        counts = json.loads(meta.read_text())
        data.update(vanilla_final=int(counts["final"]), vanilla_peak=int(counts["peak"]))
        data["vanilla_end_bytes"] = np.load(folder / "vanilla_end_bytes.npy", allow_pickle=False)
    bank = {}
    for kind, fields in FIELDS.items():
        files = sorted(folder.glob(f"{kind}_*.npz"))
        if not files and kind == "vanilla" and not meta.exists():
            continue
        data[kind] = np.array(sorted(int(p.stem.split("_")[1]) for p in files))
        for path in files:
            with np.load(path, allow_pickle=False) as src:
                for key in fields:
                    value = src[key]
                    if key == "features":
                        if value.dtype != np.float32 or value.ndim != 2 or value.shape[1] != 1024:
                            raise ValueError(f"Expected ViT-H-14 float32 vectors in {path}")
                        value = np.array([bank.setdefault(v.tobytes(), len(bank)) for v in value],
                                         dtype=np.int32)
                    data[f"{path.stem}.{key}"] = value
    data["bank"] = np.frombuffer(b"".join(bank), dtype=np.float32).reshape(-1, 1024)
    return data


def snapshot(data, kind, frame):
    out = {k: data[f"{kind}_{frame}.{k}"] for k in FIELDS[kind]}
    out["features"] = data["bank"][out["features"]]
    return out


def load_scene(source, scene):
    if isinstance(source, Path):
        return collect(source / scene)
    with np.load(BytesIO(source.read(f"{scene}.npz")), allow_pickle=False) as arrays:
        return dict(arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory with a native capture per scene")
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive, "x") as archive:
        for scene, (frames, queries) in SCENES.items():
            data = collect(args.root / scene)
            if ("budget_bytes" in data or len(data["frames"]) != frames or len(data["query"]) != queries
                    or len(data["switch"]) != queries or "vanilla" not in data
                    or not np.array_equal(data["query"], data["vanilla"])):
                raise ValueError(f"Incomplete paired capture: {scene}")
            buf = BytesIO()
            np.savez_compressed(buf, **data)
            # Use a fixed ZIP timestamp so the same inputs pack reproducibly.
            archive.writestr(ZipInfo(f"{scene}.npz"), buf.getvalue())


if __name__ == "__main__":
    main()
