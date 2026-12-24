# Optional: capture ReasoningGraph detections from RGB-D

[Back to the CPU replay](../README.md)

Skip this step if you have the released ZIP. To record a **new** run, use a
separate ROS Noetic environment and a fresh Catkin workspace. Run these Bash
commands from the PORTER repository root. Keep bags, checkpoints, the workspace
and outputs outside the repository.

## 1. Build the capture stack

The original Linux setup used Python 3.9, CUDA Toolkit 12.2, a compatible
GCC/G++, Catkin Tools, vcstool, ROS Python bindings, tf2, topic_tools,
interactive markers, cv_bridge and compressed image/depth transports. It
also needs Eigen, PCL, OpenCV, Boost, GTSAM 4.2, gflags, glog, yaml-cpp and
ZeroMQ. Obtain [OpenCLIP ViT-H-14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K)
and [YOLOE-11l-seg](https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11l-seg.pt)
separately. Ultralytics may also fetch [MobileCLIP](https://github.com/ultralytics/assets/releases/download/v8.3.0/mobileclip_blt.ts)
on first use. The semantic node imports DeepSeek-VL2 at startup, but the VLM
is disabled and its weights are not needed.

```bash
CAPTURE=experiments/exp1/rg/capture
WS=/path/to/rg_capture_ws
CLIP=/path/to/open_clip_model.safetensors
YOLOE=/path/to/yoloe-11l-seg.pt
CUDA_DIR=/path/to/cuda-12.2

python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r "$CAPTURE/requirements-capture.txt"
mkdir -p "$WS/src"
vcs import "$WS/src" < "$CAPTURE/workspace.repos"
DEEPSEEK="$WS/src/semantic_inference/semantic_inference_python/src/semantic_inference_python/models/deepseek"
git clone https://github.com/ntnu-arl/DeepSeek-VL2.git "$DEEPSEEK"
git -C "$DEEPSEEK" switch --detach 3600e177128bd13fe9c6fa2ddea56a3d9945765b
python "$CAPTURE/configure_workspace.py" --workspace "$WS" --clip-checkpoint "$CLIP"

(
  cd "$WS" || exit 1
  catkin init
  catkin config --blacklist hydra_ui kimera_pgmo_rviz mesh_rviz_plugins
  catkin config --cmake-args \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="$(command -v gcc)" \
    -DCMAKE_CXX_COMPILER="$(command -v g++)" -DPYTHON_EXECUTABLE="$(command -v python)" \
    -DBUILD_TESTING=OFF -DBUILD_DOC=OFF -DBUILD_WITH_MARCH_NATIVE=OFF \
    -DBUILD_TEASER_FPFH=OFF -DBUILD_PYTHON_BINDINGS=OFF \
    -DSPARK_DSG_BUILD_PYTHON=OFF -DSPARK_DSG_BUILD_TESTS=OFF \
    -DSPARK_DSG_BUILD_EXAMPLES=OFF -DSPARK_DSG_BUILD_ZMQ=ON \
    -DSEMANTIC_INFERENCE_USE_TRT=OFF -DSEMANTIC_INFERENCE_BUILD_TESTS=OFF \
    -DHYDRA_ENABLE_GNN=OFF -DHYDRA_ENABLE_PYTHON=OFF \
    -DHYDRA_ENABLE_TESTS=OFF -DHYDRA_ENABLE_EVAL=OFF -DKIMERA_PGMO_ENABLE_TESTS=OFF \
    -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_DIR" -DCUDA_HOST_COMPILER="$(command -v g++)"
  catkin build -j4 -p2
)
```

[configure_workspace.py](configure_workspace.py) checks the [pinned revisions](workspace.repos),
applies the [capture and build patches](patches), installs the fixed 198-class
vocabulary and sets the ViT-H-14 checkpoint and Python interpreter in this workspace.
The static camera transforms are identities because the bags already supply optical poses.
See [third-party notices](THIRD_PARTY_NOTICES.txt) and the upstream licenses.

## 2. Convert and capture

Supply the original ADOMA/Clio ROS 1 bags and [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench)
calibration separately. The converter expects the topics listed in
[adoma_bag_to_hydra_bag.py](adoma_bag_to_hydra_bag.py), not the exported image folders.

```bash
ADOMA=/path/to/ADOMA
JITOMA=/path/to/JITOMA_Bench
ARTIFACTS=/path/to/rg_artifacts
REPORTS=/path/to/rg_capture_reports
mkdir -p "$ARTIFACTS/bags"
for scene in apartment office cubicle; do
  python "$CAPTURE/adoma_bag_to_hydra_bag.py" \
    --input "$ADOMA/$scene/$scene.bag" --calibration "$JITOMA/calibration/realsense.yaml" \
    --output "$ARTIFACTS/bags/${scene}_hydra.bag" || break
  CUDA_VISIBLE_DEVICES=0 bash "$CAPTURE/capture_scene.sh" \
    "$WS" "$ARTIFACTS" "$scene" "$YOLOE" "$REPORTS" || break
done
```

Each scene uses a private ROS master (default port 11321). The [frame driver](step_pump.py)
measures wall time per frame through backend DSG acknowledgements, including
timeouts. Inspect `$REPORTS/<scene>/step_pump.log` for timeouts before using
`efficiency.json`. The [object graph](../prepare/inject_detections.py) comes from the
YOLOE/CLIP detection dump, **not** the saved Hydra object layer. This offline
clustering and PORTER replay are outside the timed interval.

Keep the converted bags, `detections_dump_v2_*_h14.jsonl` and
`detections_obb_mask_*_h14.json` in `$ARTIFACTS`. Use them with `$REPORTS`
to [prepare new inputs](../README.md). New captures can differ from the archived results.
