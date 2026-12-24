"""Read the release in place; no extraction, ROS, YAML or pickled arrays."""

from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


ARCHIVE_NAME = "porter-exp1-rg-v1.zip"
ARCHIVE_URL = f"https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.1/{ARCHIVE_NAME}"
ARCHIVE_SHA256 = "d04050d14c73d90f71a2b6a6cfa1f06b55101c49307f2287061ebdec0fc04f49"
CLIP_MODEL = "ViT-H-14/laion2B-s32B-b79K"


def release(path: Path, download: bool) -> ZipFile:
    missing = not path.exists()
    if missing:
        if not download:
            raise SystemExit(f"Missing {path}. Use --download or supply --archive PATH.")
        print(f"Downloading {ARCHIVE_NAME} ...", flush=True)
        try:
            with urlopen(ARCHIVE_URL, timeout=60) as response:
                content = response.read(32_154_192 + 1)
        except (OSError, HTTPException) as exc:
            raise SystemExit(f"Download failed: {exc}. Save {ARCHIVE_URL} to {path} manually.") from exc
    else:
        content = path.read_bytes()
    if sha256(content).hexdigest() != ARCHIVE_SHA256:
        raise SystemExit(f"SHA-256 mismatch for {path}. No files changed. See {ARCHIVE_URL}")
    if missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(content)
    return ZipFile(BytesIO(content))


def load_scene(source: Path | ZipFile, scene: str):
    def read(name):
        if isinstance(source, ZipFile):
            return source.read(name)
        return (source / name).read_bytes()

    def arrays(group):
        with np.load(BytesIO(read(f"{group}_{scene}.npz")), allow_pickle=False) as archive:
            return dict(archive)

    def document(group):
        return json.loads(read(f"{group}_{scene}.json"))

    queries = document("queries")
    meta = document("snapshots")
    timeline = document("timeline")
    manifest = document("manifest")
    boxes = document("ground_truth")
    if (queries["scene"] != scene or meta["scene"] != scene or manifest["scene_id"] != scene
            or queries["clip_model"] != CLIP_MODEL or manifest["schema_version"] != 2):
        raise ValueError(f"{scene}: incompatible scene, feature space or manifest version")
    tasks = queries["tier2"]
    vectors = arrays("queries")["tier2"]
    snap = arrays("snapshots")
    ids = {q["query_id"] for q in tasks}
    if (len(ids) != len(tasks) or ids != set(meta["queries"]) or ids != set(timeline["query_times"])
            or vectors.shape != (len(tasks), 1024) or not np.isfinite(vectors).all()
            or np.any(np.linalg.norm(vectors, axis=1) == 0)):
        raise ValueError(f"{scene}: missing, duplicate or invalid queries")
    start = 0
    for q in tasks:
        info = meta["queries"][q["query_id"]]
        if (any(info[k] != q[k] for k in ("frame", "task_text", "query_text"))
                or info["start"] != start or info["count"] < 0 or not boxes.get(q["task_text"])):
            raise ValueError(f"{scene}: misaligned snapshot or GT for {q['query_id']}")
        start += info["count"]
    for key, dims in (("ids", ()), ("payload", ()), ("feats", (1024,)),
                      ("centers", (3,)), ("extents", (3,)), ("axes", (3, 3))):
        if snap[key].shape != (start, *dims) or not np.isfinite(snap[key]).all():
            raise ValueError(f"{scene}: invalid {key} array")
    if (snap["ids"].dtype.kind not in "iu" or snap["payload"].dtype.kind not in "iu"
            or (snap["payload"] <= 0).any() or (snap["payload"] % 12).any()):
        raise ValueError(f"{scene}: invalid IDs or XYZ payload sizes")
    return tasks, vectors, meta["queries"], snap, boxes, manifest, timeline
