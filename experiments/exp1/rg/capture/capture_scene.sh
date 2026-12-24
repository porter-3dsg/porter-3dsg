#!/usr/bin/env bash
# Run from an active ROS 1 / ReasoningGraph Python environment after catkin build.
set -eo pipefail

if [ "$#" -lt 5 ] || [ "$#" -gt 6 ]; then
  echo "Usage: $0 WORKSPACE ARTIFACTS SCENE YOLOE_CHECKPOINT REPORTS [ROS_PORT]" >&2
  exit 2
fi
HERE="$(cd "$(dirname "$0")" && pwd)"
WS="$(realpath "$1")"
mkdir -p "$2" "$5"
ARTIFACTS="$(realpath "$2")"
REPORTS="$(realpath "$5")"
SCENE="$3"
YOLOE="$(realpath "$4")"
PORT="${6:-11321}"
case "$SCENE" in apartment|office|cubicle) ;; *) echo "Unknown scene $SCENE" >&2; exit 2 ;; esac

BAG="$ARTIFACTS/bags/${SCENE}_hydra.bag"
DUMP="$ARTIFACTS/detections_dump_v2_${SCENE}_h14.jsonl"
GRAPH="$ARTIFACTS/detections_obb_mask_${SCENE}_h14.json"
RUN="$REPORTS/$SCENE"
[ -f "$BAG" ] && [ -f "$YOLOE" ] && [ -f "$WS/devel/setup.bash" ] || {
  echo "Missing bag, YOLOE checkpoint or built workspace" >&2; exit 1;
}
for path in "$DUMP" "$GRAPH" "$RUN"; do
  [ ! -e "$path" ] || { echo "Output already exists: $path; use a fresh capture directory" >&2; exit 1; }
done

source "$WS/devel/setup.bash"
mkdir -p "$RUN/robot" "$RUN/ros_logs"
export ROS_MASTER_URI="http://127.0.0.1:$PORT"
export ROS_HOSTNAME=127.0.0.1
export ROS_LOG_DIR="$RUN/ros_logs"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export SEG_DEBUG_DUMP="$DUMP"
COLORMAP="$WS/src/semantic_inference/semantic_inference/config/ade20k_tier13_colors.csv"

# The original capture was sequential on a private ROS master. Avoid stopping
# other users' ROS processes; check the requested master port before launch.
python - "$PORT" <<'PY'
import socket, sys
with socket.socket() as s:
    if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0:
        raise SystemExit("Requested ROS master port is already occupied")
PY

roslaunch --port "$PORT" hydra_ros robot.launch \
  playback_mode:=True start_rviz:=False \
  use_vlm:=False promptable_relationships:=False navigation_vlm:=False \
  height:=480 width:=640 min_separation_s:=0.0 \
  labelspace_name:=ade20k_tier13 \
  colormap_path:="$COLORMAP" semantic_map_path:="$COLORMAP" \
  yolo_model_name:="$YOLOE" dsg_output_dir:="$RUN" > "$RUN/launch.log" 2>&1 &
LAUNCH_PID=$!
stop_launch() {
  if kill -0 "$LAUNCH_PID" 2>/dev/null; then
    kill -INT "$LAUNCH_PID" 2>/dev/null || true
  fi
  wait "$LAUNCH_PID" 2>/dev/null || true
}
trap stop_launch EXIT
trap 'exit 130' INT TERM

ready=0
for i in $(seq 1 180); do
  if grep -q "finished initializing" "$RUN/launch.log" ||
     grep -rqs "finished initializing" "$RUN/ros_logs"; then
    ready=1
    break
  fi
  kill -0 "$LAUNCH_PID" 2>/dev/null || { tail -60 "$RUN/launch.log"; exit 1; }
  sleep 2
done
[ "$ready" = 1 ] || { echo "Semantic inference did not initialize" >&2; exit 1; }
sleep 3
python "$HERE/step_pump.py" --bag "$BAG" --timeout 20 2>&1 | tee "$RUN/step_pump.log"
sleep 3
timeout 30 rosservice call /hydra_ros_node/save_graph "{}" || echo "Native DSG save failed; the detection dump is used for injection" >&2
sleep 3
stop_launch
trap - EXIT
[ -s "$DUMP" ] || { echo "Detection dump is empty: $DUMP" >&2; exit 1; }

python "$HERE/../prepare/inject_detections.py" \
  --dump "$DUMP" --bag "$BAG" --out "$GRAPH"

python - "$RUN" "$GRAPH" <<'PY'
import json, re, sys
from pathlib import Path
run, graph = map(Path, sys.argv[1:])
log = (run / "step_pump.log").read_text()
match = re.findall(r"TPF \(s/frame\)\s*:\s*([0-9.]+)", log)
if not match:
    raise SystemExit("Missing TPF in step-pump output")
report = {"metrics": {"tpf_s_per_frame": float(match[-1]),
                       "objs": len(json.loads(graph.read_text())["nodes"])}}
(run / "efficiency.json").write_text(json.dumps(report, indent=2) + "\n")
PY
echo "[capture] generated $DUMP, $GRAPH and $RUN/efficiency.json"
