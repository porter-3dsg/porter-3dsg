"""Record inputs before each CG decision and query, not rankings or scores."""
from pathlib import Path

import numpy as np


class Recorder:
    def __init__(self, out, scene):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.scene = scene

    def switch(self, frame, task_text, requirements, requirement_features, prepared_scene):
        cat = prepared_scene.catalog
        local, remote = prepared_scene.state.masks(cat)
        np.savez(
            self.out / f"switch_{frame}.npz", text=task_text,
            ids=np.asarray(cat.object_ids), features=cat.embeddings, sizes=cat.payload_nbytes,
            local=local, remote=remote, phrases=[r.text for r in requirements],
            weights=[r.weight for r in requirements], requirement_features=requirement_features,
        )

    def query(self, frame, task_text, query_feature, local_items, gt_bounds):
        features, boxes, ids = [], [], []
        for key, obj in local_items:
            ids.append(key)
            feature = obj["clip_ft"]
            if hasattr(feature, "detach"):
                feature = feature.detach().cpu().numpy()
            features.append(np.asarray(feature, dtype=np.float32).reshape(-1))
            corners = np.asarray(obj["bbox"].get_box_points())
            lo, hi = corners.min(0), corners.max(0)
            center, half = (lo + hi) / 2, np.maximum(hi - lo, 1e-6) / 2
            boxes.append([center - half, center + half])
        query = np.asarray(query_feature).reshape(-1)
        np.savez(
            self.out / f"query_{frame}.npz", text=task_text, query=query,
            ids=np.asarray(ids, dtype=np.int64), gt=np.asarray(gt_bounds).reshape(-1, 2, 3),
            features=np.asarray(features, dtype=np.float32).reshape(-1, len(query)),
            boxes=np.asarray(boxes).reshape(-1, 2, 3),
        )

    def finish(self, frame_counts, final_count, peak_count):
        np.savez(self.out / "counts.npz", frames=frame_counts, final=final_count, peak=peak_count)
