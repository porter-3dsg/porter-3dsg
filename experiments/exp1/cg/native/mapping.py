"""Run upstream ConceptGraphs on the foreground payloads resident at each frame."""

import gzip
import pickle
from types import SimpleNamespace

import numpy as np


# JITOMA's absolute camera-to-world poses and 640 x 480 calibration.
K = np.array([[372.4634094238281, 0, 315.9902073557914],
              [0, 371.5072021484375, 254.59437002701452],
              [0, 0, 1]], dtype=np.float32)


def cache_dir(artifacts, scene):
    return artifacts / scene / f"gsa_detections_none_adoma_{scene}_stride1_conceptgraphs"


def mapping_config(device):
    """Fix the CG settings used for SAM-only, class-agnostic mapping."""
    return SimpleNamespace(
        device=device, class_agnostic=True, skip_bg=True,
        spatial_sim_type="overlap", match_method="sim_sum", phys_bias=0.0,
        sim_threshold=1.2, mask_conf_threshold=0.95, mask_area_threshold=25,
        max_bbox_area_ratio=0.5, min_points_threshold=16,
        downsample_voxel_size=0.025, dbscan_remove_noise=True, dbscan_eps=0.1,
        dbscan_min_points=10, obj_min_points=0, obj_min_detections=3,
        merge_overlap_thresh=0.7, merge_visual_sim_thresh=0.8,
        merge_text_sim_thresh=0.8, denoise_interval=20, merge_interval=20,
    )


def detections(cfg, root, cache, frame, pose):
    import imageio.v2 as imageio
    from conceptgraph.slam.utils import gobs_to_detection_list

    rgb = root / "images" / f"rgb_{frame}.jpg"
    image = imageio.imread(rgb)
    depth = imageio.imread(root / "depth" / f"depth_{frame}.png")
    if image.shape != (480, 640, 3) or depth.shape != (480, 640):
        raise ValueError(f"Expected registered 640 x 480 RGB-D: {rgb}")
    # CG's native detection format uses pickle. Only use a trusted local cache.
    with gzip.open(cache / f"rgb_{frame}.pkl.gz", "rb") as fp:
        gobs = pickle.load(fp)
    foreground, _ = gobs_to_detection_list(
        cfg=cfg, image=image, depth_array=(depth / 1000.0).astype(np.float32),
        cam_K=K, idx=frame, gobs=gobs, trans_pose=pose, class_names=["item"],
        BG_CLASSES=["wall", "floor", "ceiling"], color_path=str(rgb),
    )
    return foreground


def _denoise(store, cfg, frame):
    from conceptgraph.slam.utils import denoise_objects

    objects = denoise_objects(cfg, store.mapping_objects())
    store.sync_mapping(objects, frame_idx=frame, dirty_object_ids=store.local_ids)


def map_frame(store, cfg, frame, foreground):
    from conceptgraph.slam import mapping

    if not foreground:
        return
    objects = store.mapping_objects()
    if not objects:
        objects.extend(foreground)
        store.sync_mapping(objects, frame_idx=frame, dirty_object_ids=())
        return

    spatial = mapping.compute_spatial_similarities(cfg, foreground, objects)
    visual = mapping.compute_visual_similarities(cfg, foreground, objects)
    scores = mapping.aggregate_similarities(cfg, spatial, visual)
    scores[scores < cfg.sim_threshold] = float("-inf")
    ids = store.local_ids
    # Mark only matching live objects dirty; CG creates objects for unmatched rows.
    dirty = {ids[int(row.argmax())] for row in scores if row.max() != float("-inf")}
    objects = mapping.merge_detections_to_objects(cfg, foreground, objects, scores)
    store.sync_mapping(objects, frame_idx=frame, dirty_object_ids=dirty)
    if (frame + 1) % cfg.denoise_interval == 0:
        _denoise(store, cfg, frame)
    if (frame + 1) % cfg.merge_interval == 0:
        store.tracked_periodic_merge(cfg, frame_idx=frame)


def finalize(store, cfg, frame):
    if store.local_ids:
        _denoise(store, cfg, None)
        store.tracked_filter(cfg, frame_idx=frame)
        store.tracked_periodic_merge(cfg, frame_idx=frame)
