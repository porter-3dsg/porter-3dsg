#!/usr/bin/env python3
"""Convert an ADOMA / Clio rosbag into a reasoning_hydra playback bag.

The original Clio bag (ADOMA) publishes raw RGB / depth / odometry / tf:

  /dominic/forward/color/image_raw       (sensor_msgs/Image, bgr8)
  /dominic/forward/depth/image_rect_raw  (sensor_msgs/Image, 16UC1)
  /dominic/forward/colmap_odom           (nav_msgs/Odometry, unused here)
  /tf                                    (tf2_msgs/TFMessage, world -> dominic/forward_link)

reasoning_hydra (robot.launch, playback_mode) expects:

  /camera/color/image_raw/compressed                      (CompressedImage, jpeg)
  /camera/aligned_depth_to_color/image_raw/compressedDepth (CompressedImage, 16UC1 png)
  /camera/color/camera_info                                (CameraInfo)
  /tf                                                      (world -> body)

The TF child frame is renamed dominic/forward_link -> body; hydra already ships
the static transforms body -> ... -> camera_color_optical_frame.
"""

import argparse
import struct
import sys
from pathlib import Path

import cv2
import cv_bridge
import genpy
import rosbag
import yaml
from sensor_msgs.msg import CameraInfo, CompressedImage
from tf2_msgs.msg import TFMessage

COLOR_TOPIC = "/dominic/forward/color/image_raw"
DEPTH_TOPIC = "/dominic/forward/depth/image_rect_raw"
TF_TOPIC = "/tf"

OUT_COLOR = "/camera/color/image_raw/compressed"
OUT_DEPTH = "/camera/aligned_depth_to_color/image_raw/compressedDepth"
OUT_INFO = "/camera/color/camera_info"
OUT_TF = "/tf"

BODY_FROM = "dominic/forward_link"
BODY_TO = "body"

# compressed_depth_image_transport prepends a 12-byte ConfigHeader
# (int format, float depthParam[2]) before the PNG payload. hydra's
# CompressedImageReceiver strips it and imdecode()s the rest for 16UC1.
DEPTH_HEADER = struct.pack("<iff", 0, 0.0, 0.0)


def build_camera_info(calib: dict, stamp: genpy.Time) -> CameraInfo:
    cam = calib["camera"]
    fx = cam["intrinsics"]["fx"]
    fy = cam["intrinsics"]["fy"]
    cx = cam["intrinsics"]["cx"]
    cy = cam["intrinsics"]["cy"]
    w = int(cam["width"])
    h = int(cam["height"])

    msg = CameraInfo()
    msg.header.stamp = stamp
    msg.header.frame_id = "camera_color_optical_frame"
    msg.width = w
    msg.height = h
    msg.distortion_model = "plumb_bob"
    msg.D = [0.0, 0.0, 0.0, 0.0, 0.0]
    msg.K = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    msg.R = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.P = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return msg


def encode_color(bridge: cv_bridge.CvBridge, image_msg) -> CompressedImage:
    bgr = bridge.imgmsg_to_cv2(image_msg, desired_encoding="bgr8")
    msg = bridge.cv2_to_compressed_imgmsg(bgr, dst_format="jpg")
    # cv_bridge leaves the header empty and sets a bare "jpg" format string; the
    # semantic node's Conversions.to_image() needs "bgr8; jpeg compressed bgr8"
    # and a valid stamp to time-synchronise with depth.
    msg.header = image_msg.header
    msg.format = "bgr8; jpeg compressed bgr8"
    return msg


def encode_depth(bridge: cv_bridge.CvBridge, image_msg) -> CompressedImage:
    depth_u16 = bridge.imgmsg_to_cv2(image_msg, desired_encoding="16UC1")
    ok, png = cv2.imencode(".png", depth_u16)
    if not ok:
        raise RuntimeError("failed to PNG-encode depth frame")
    msg = CompressedImage()
    msg.header = image_msg.header
    msg.format = "16UC1; compressedDepth png"
    msg.data = DEPTH_HEADER + png.tobytes()
    return msg


def rename_tf(msg: TFMessage) -> TFMessage:
    out = TFMessage()
    for tr in msg.transforms:
        if tr.header.frame_id == BODY_FROM:
            tr.header.frame_id = BODY_TO
        if tr.child_frame_id == BODY_FROM:
            tr.child_frame_id = BODY_TO
        out.transforms.append(tr)
    return out


def peek_first_color(input_path: Path, bridge: cv_bridge.CvBridge):
    with rosbag.Bag(str(input_path), "r") as bag:
        for topic, msg, t in bag.read_messages(topics=[COLOR_TOPIC]):
            return msg, t
    return None, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    if not args.input.is_file():
        print(f"input bag not found: {args.input}", file=sys.stderr)
        return 1
    if args.output.exists():
        print(f"output already exists: {args.output}", file=sys.stderr)
        return 1

    calib = yaml.safe_load(args.calibration.read_text())
    bridge = cv_bridge.CvBridge()

    first_color, first_t = peek_first_color(args.input, bridge)
    if first_color is None:
        print("no color messages found in input bag", file=sys.stderr)
        return 1

    counts = {"color": 0, "depth": 0, "tf": 0}
    with rosbag.Bag(str(args.input), "r") as inbag, rosbag.Bag(
        str(args.output), "w"
    ) as outbag:
        # Emit CameraInfo once, before the first image, so hydra and
        # semantic_inference can initialise their camera model early.
        outbag.write(OUT_INFO, build_camera_info(calib, first_color.header.stamp),
                     first_t - genpy.Duration(1.0))

        for topic, msg, t in inbag.read_messages():
            if topic == COLOR_TOPIC:
                # Re-emit CameraInfo on every color frame. The semantic node
                # loads YOLOE/CLIP for ~10s of bag time and only subscribes to
                # camera_info after it finishes initializing, so a single
                # camera_info at the bag start is already in the past by then.
                # Both hydra and the semantic node unregister after the first
                # camera_info, so the repeats are harmless.
                outbag.write(OUT_INFO, build_camera_info(calib, msg.header.stamp), t)
                outbag.write(OUT_COLOR, encode_color(bridge, msg), t)
                counts["color"] += 1
            elif topic == DEPTH_TOPIC:
                outbag.write(OUT_DEPTH, encode_depth(bridge, msg), t)
                counts["depth"] += 1
            elif topic == TF_TOPIC:
                outbag.write(OUT_TF, rename_tf(msg), t)
                counts["tf"] += 1

            if args.max_frames and counts["color"] >= args.max_frames:
                break

    print(f"wrote {args.output}")
    print(f"  color: {counts['color']}")
    print(f"  depth: {counts['depth']}")
    print(f"  tf:    {counts['tf']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
