#!/usr/bin/env python3
"""Replay a ReasoningGraph bag one frame at a time (min_separation_s:=0.0).

After publishing each frame, wait for a backend DSG update with a timestamp
at least as recent as that frame, or for the timeout. TPF includes timeouts;
inspect the reported count before interpreting a fresh measurement.
"""

import argparse
import sys
import threading
import time
from collections import defaultdict

import rosbag
import rospy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, CompressedImage
from tf2_msgs.msg import TFMessage

COLOR_TOPIC = "/camera/color/image_raw/compressed"
DEPTH_TOPIC = "/camera/aligned_depth_to_color/image_raw/compressedDepth"
INFO_TOPIC = "/camera/color/camera_info"
TF_TOPIC = "/tf"

DEFAULT_ACK_TOPIC = "/hydra_ros_node/backend/dsg"
DEFAULT_ACK_TYPE = "hydra_msgs/DsgUpdate"


def load_message_class(type_str):
    """Import a ROS message class from a 'pkg/Type' string."""
    pkg, _, name = type_str.rpartition("/")
    if not pkg or not name:
        raise ValueError(f"bad message type '{type_str}', expected 'pkg/Type'")
    module = __import__(pkg + ".msg", fromlist=[name])
    return getattr(module, name)


def extract_stamp_ns(msg):
    """Return msg.header.stamp in nanoseconds (all ack types carry a Header)."""
    return msg.header.stamp.to_nsec()


class StepPump:
    def __init__(self, args):
        self.bag_path = args.bag
        self.timeout = args.timeout
        self.max_frames = args.max_frames
        self.verbose = args.verbose

        ack_cls = load_message_class(args.ack_type)
        self.ack_cv = threading.Condition()
        self.latest_ack_ns = 0
        self.ack_sub = rospy.Subscriber(args.ack_topic, ack_cls, self._ack_cb,
                                       queue_size=10)

        self.pub_color = rospy.Publisher(COLOR_TOPIC, CompressedImage, queue_size=1)
        self.pub_depth = rospy.Publisher(DEPTH_TOPIC, CompressedImage, queue_size=1)
        self.pub_info = rospy.Publisher(INFO_TOPIC, CameraInfo, queue_size=1)
        self.pub_tf = rospy.Publisher(TF_TOPIC, TFMessage, queue_size=1)
        self.pub_clock = rospy.Publisher("/clock", Clock, queue_size=1)

    def _ack_cb(self, msg):
        with self.ack_cv:
            self.latest_ack_ns = extract_stamp_ns(msg)
            self.ack_cv.notify_all()

    def _wait_ack(self, frame_stamp_ns):
        """Block until ack >= frame stamp, or timeout. Returns acked (bool)."""
        deadline = time.perf_counter() + self.timeout
        with self.ack_cv:
            while self.latest_ack_ns < frame_stamp_ns:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return False
                self.ack_cv.wait(remaining)
        return True

    def _publish_frame(self, color, depth, info, tf):
        stamp = color.header.stamp

        clock = Clock()
        clock.clock = stamp
        self.pub_clock.publish(clock)

        if info is not None:
            self.pub_info.publish(info)
        self.pub_color.publish(color)
        if depth is not None:
            self.pub_depth.publish(depth)
        if tf is not None:
            self.pub_tf.publish(tf)

    def run(self):
        frames = self._load_frames()
        if not frames:
            rospy.logerr("no color frames found in bag")
            return 1

        rospy.loginfo(f"loaded {len(frames)} frames; ack topic "
                      f"{self.ack_sub.resolved_name}, timeout {self.timeout}s")
        rospy.loginfo("waiting 1s for publishers/subscribers to connect...")
        time.sleep(1.0)

        latencies = []
        timeouts = 0
        t0 = time.perf_counter()

        for i, frame in enumerate(frames):
            if self.max_frames and i >= self.max_frames:
                break

            stamp_ns = frame["color"].header.stamp.to_nsec()

            t_pub = time.perf_counter()
            self._publish_frame(frame["color"], frame["depth"],
                                frame["info"], frame["tf"])
            acked = self._wait_ack(stamp_ns)
            latency = time.perf_counter() - t_pub
            latencies.append(latency)

            if not acked:
                timeouts += 1
                if self.verbose:
                    rospy.logwarn(f"frame {i} (stamp {stamp_ns}) timed out "
                                  f"after {latency:.3f}s")

            if self.verbose or (i + 1) % 25 == 0:
                rospy.loginfo(f"frame {i + 1}/{len(frames)} latency={latency:.3f}s"
                              f"{' (timeout)' if not acked else ''}")

        total = time.perf_counter() - t0
        n = len(latencies)
        self._report(n, total, latencies, timeouts)
        return 0

    def _load_frames(self):
        by_stamp = defaultdict(lambda: {"color": None, "depth": None,
                                        "info": None, "tf": None})
        with rosbag.Bag(self.bag_path, "r") as bag:
            for topic, msg, t in bag.read_messages():
                key = t.to_nsec()
                if topic == COLOR_TOPIC:
                    by_stamp[key]["color"] = msg
                elif topic == DEPTH_TOPIC:
                    by_stamp[key]["depth"] = msg
                elif topic == INFO_TOPIC:
                    by_stamp[key]["info"] = msg
                elif topic == TF_TOPIC:
                    by_stamp[key]["tf"] = msg

        frames = [v for v in by_stamp.values() if v["color"] is not None]
        frames.sort(key=lambda f: f["color"].header.stamp.to_nsec())
        return frames

    def _report(self, n, total, latencies, timeouts):
        import statistics
        lat = sorted(latencies)
        p95 = lat[int(0.95 * (len(lat) - 1))] if lat else 0.0
        rospy.loginfo("=" * 60)
        rospy.loginfo("STEP PUMP SUMMARY")
        rospy.loginfo(f"  frames processed : {n}")
        rospy.loginfo(f"  total wall time  : {total:.3f} s")
        rospy.loginfo(f"  TPF (s/frame)    : {total / n:.4f}")
        rospy.loginfo(f"  FPS              : {n / total:.3f}")
        rospy.loginfo(f"  mean latency     : {statistics.mean(lat):.3f} s")
        rospy.loginfo(f"  median latency   : {statistics.median(lat):.3f} s")
        rospy.loginfo(f"  p95 latency      : {p95:.3f} s")
        rospy.loginfo(f"  ack timeouts     : {timeouts}")
        rospy.loginfo("=" * 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", required=True, help="path to *_hydra.bag")
    parser.add_argument("--ack-topic", default=DEFAULT_ACK_TOPIC)
    parser.add_argument("--ack-type", default=DEFAULT_ACK_TYPE,
                        help="message type of the ack topic, e.g. "
                             "hydra_msgs/DsgUpdate or sensor_msgs/PointCloud2")
    parser.add_argument("--timeout", type=float, default=5.0,
                        help="max seconds to wait for an ack before moving on")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="only pump the first N frames (smoke test)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    rospy.init_node("step_pump", anonymous=False)
    pump = StepPump(args)
    sys.exit(pump.run())


if __name__ == "__main__":
    main()
