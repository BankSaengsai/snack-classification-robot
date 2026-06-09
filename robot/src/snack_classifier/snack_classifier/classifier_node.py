"""
COMP8430 Phase 4 — Snack Classifier + Arm Trigger (ROS2 Node)
==============================================================
Behaviour:
  ALL times        →  wheels completely still (NO /cmd_vel published)
  Snack detected   →  arm/claw triggers once, then waits COOLDOWN seconds
  No snack / low
  confidence       →  arm stays still, nothing happens

Inference runs in a dedicated background thread so the camera callback
is NEVER blocked — it always returns in < 1 ms.

Files needed on the robot:
  best_model.pt           YOLOv8 classification weights (Phase 3)
  classes.json            ["doritos_chesse_supreme","red_rock_sweet_chilli","smiths_chicken"]
  pretty_classes.json     optional {"doritos_chesse_supreme": "Doritos Cheese Supreme", ...}

Build & run:
  cd ~/comp8430_project/robot
  colcon build
  source install/setup.zsh
  ros2 run snack_classifier classifier \\
      --model best_model.pt \\
      --threshold 0.55 \\
      --cooldown 3.0

Or run directly (no colcon needed):
  source /opt/ros/humble/setup.bash
  python3 classifier_node.py --model best_model.pt
"""

import sys
import json
import argparse
import time
import threading
import queue
from pathlib import Path
from collections import deque, Counter

import numpy as np
import cv2
import torch
import torch.nn.functional as F

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

# Real arm interface (replaces /arm_command + std_msgs/String stub)
from ros_robot_controller_msgs.msg import ServosPosition, ServoPosition


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
ARM_TOPIC     = '/ros_robot_controller/bus_servo/set_position'
SMOOTH_FRAMES = 7                # majority-vote window

# ── Arm configuration ────────────────────────────────────────────────────────
# Standard HiWonder JetRover layout — adjust IDs if your robot differs.
SERVO_BASE     = 1   # arm base rotation (left/right)
SERVO_SHOULDER = 2   # shoulder up/down
SERVO_ELBOW    = 3   # elbow up/down
SERVO_WRIST    = 4   # wrist up/down
SERVO_WROT     = 5   # wrist rotation
SERVO_GRIPPER  = 10  # gripper open/close

# ── Forward-facing home position ─────────────────────────────────────────────
# All-500 points the arm straight up — these values bring it forward/horizontal.
# If the arm still doesn't look right, adjust SERVO_SHOULDER and SERVO_ELBOW
# until it faces forward at rest, then save those values here.
FORWARD_HOME = {
    SERVO_BASE:     500,   # centre (no left/right tilt)
    SERVO_SHOULDER: 300,   # ↑ tune: lower = more forward, higher = more upright
    SERVO_ELBOW:    650,   # ↑ tune: extend the forearm forward
    SERVO_WRIST:    500,   # level
    SERVO_WROT:     500,   # centre
    SERVO_GRIPPER:  500,   # half-open
}

# ── Gesture targets (only the servos that actually move) ─────────────────────
# Each entry is the servo positions to hold for 2 seconds.
# After 2 s the arm automatically returns to FORWARD_HOME.
GESTURE_TARGETS = {
    'doritos_chesse_supreme': {SERVO_BASE: 700},   # rotate RIGHT
    'smiths_chicken':         {SERVO_BASE: 300},   # rotate LEFT
    'red_rock_sweet_chilli':  {SERVO_SHOULDER: 500,
                               SERVO_ELBOW:    500},  # raise arm straight UP
}

GESTURE_MOVE_DURATION   = 1.5   # seconds to reach the target pose
GESTURE_FREEZE_DURATION = 2.0   # seconds to hold the target pose
GESTURE_HOME_DURATION   = 1.5   # seconds to return to forward home


# ─────────────────────────────────────────────────────────────────────────────
# OVERLAY  — drawn at full camera FPS (in callback thread, never in inference)
# ─────────────────────────────────────────────────────────────────────────────
ORANGE = (0,  165, 255)
GREEN  = (0,  255,   0)
YELLOW = (0,  255, 255)
FONT   = cv2.FONT_HERSHEY_SIMPLEX


def draw_overlay(frame, label: str, conf: float,
                 above_thresh: bool, triggered: bool, fps: float):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 95), (0, 0, 0), -1)

    if not above_thresh:
        cv2.putText(frame, f'unknown  ({label}?  {conf * 100:.1f}%)',
                    (10, 38), FONT, 0.85, ORANGE, 2, cv2.LINE_AA)
        cv2.putText(frame, 'STAYING STILL',
                    (10, 78), FONT, 0.85, ORANGE, 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, f'{label}   {conf * 100:.1f}%',
                    (10, 38), FONT, 0.85, GREEN, 2, cv2.LINE_AA)
        if triggered:
            cv2.putText(frame, 'TRIGGER  →  move_arm',
                        (10, 78), FONT, 0.85, GREEN, 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, 'waiting...  (cooldown)',
                        (10, 78), FONT, 0.85, YELLOW, 2, cv2.LINE_AA)

    cv2.putText(frame, f'FPS: {fps:.1f}',
                (10, h - 10), FONT, 0.55, (100, 255, 100), 1, cv2.LINE_AA)
    return frame


# ─────────────────────────────────────────────────────────────────────────────
# ROS2 NODE
# ─────────────────────────────────────────────────────────────────────────────
class SnackClassifierNode(Node):
    """
    Camera → YOLOv8-cls → /ros_robot_controller/bus_servo/set_position.

    Wheels are NEVER moved.  The arm is triggered exactly once per
    detection burst (after the cooldown has elapsed).
    """

    def __init__(self, model, classes: list, pretty: dict,
                 threshold: float, cooldown: float,
                 image_topic: str):
        super().__init__('snack_classifier')

        self.model     = model
        self.classes   = classes
        self.pretty    = pretty
        self.threshold = threshold
        self.cooldown  = cooldown
        self.bridge    = CvBridge()

        # ── Shared state (inference thread ↔ display callback) ───────────────
        self._lock         = threading.Lock()
        self._label        = 'unknown'
        self._conf         = 0.0
        self._above_thresh = False
        self._triggered    = False

        # Frame queue — maxsize=1: inference always gets the LATEST frame.
        self._frame_q = queue.Queue(maxsize=1)

        # Majority-vote smoothing buffer (inside inference thread only)
        self._recent = deque(maxlen=SMOOTH_FRAMES)

        # Cooldown tracker
        self._last_action_t = 0.0

        # FPS counter
        self._fps_frames = 0
        self._fps_t0     = time.time()
        self._fps        = 0.0

        # ── ONLY publisher: arm command (NO cmd_vel, NO Twist) ──────────────
        self.arm_pub = self.create_publisher(ServosPosition, ARM_TOPIC, 10)

        # ── Camera subscriber — queue depth=1: always latest frame ───────────
        self.create_subscription(Image, image_topic, self._camera_cb, 1)

        # ── Inference thread (daemon — killed when main thread exits) ─────────
        self._running      = True
        self._infer_thread = threading.Thread(
            target=self._inference_loop, daemon=True
        )
        self._infer_thread.start()

        self.get_logger().info(
            f'SnackClassifierNode ready | {len(classes)} classes | '
            f'threshold={threshold} | cooldown={cooldown}s | arm={ARM_TOPIC}'
        )

    # ── Arm helpers ───────────────────────────────────────────────────────────

    def _publish_pose(self, duration: float, targets: dict):
        """Send a ServosPosition command and return immediately (non-blocking)."""
        msg = ServosPosition()
        msg.duration = float(duration)
        msg.position = [
            ServoPosition(id=int(sid), position=int(pos))
            for sid, pos in targets.items()
        ]
        self.arm_pub.publish(msg)

    def home_arm(self):
        """Move arm to forward-facing home position."""
        self._publish_pose(2.0, FORWARD_HOME)
        time.sleep(2.2)

    def _trigger_arm(self, cls_dir: str):
        """
        Three-step gesture: move → freeze 2 s → return home.

        Runs synchronously inside the inference thread.  The camera callback
        runs on a separate thread so it is unaffected by these sleeps.
        The cooldown prevents another trigger while this is executing.
        """
        target_overrides = GESTURE_TARGETS.get(cls_dir)
        if target_overrides is None:
            self.get_logger().warn(f'[ARM] no gesture defined for "{cls_dir}"')
            return

        # Build the full target pose: start from FORWARD_HOME, apply overrides
        target_pose = dict(FORWARD_HOME)
        target_pose.update(target_overrides)

        self.get_logger().info(f'[ARM] {cls_dir} → moving')
        self._publish_pose(GESTURE_MOVE_DURATION, target_pose)
        time.sleep(GESTURE_MOVE_DURATION + 0.1)   # wait for motion to finish

        self.get_logger().info(f'[ARM] {cls_dir} → holding {GESTURE_FREEZE_DURATION} s')
        time.sleep(GESTURE_FREEZE_DURATION)        # freeze (servo holds last command)

        self.get_logger().info(f'[ARM] {cls_dir} → returning home')
        self._publish_pose(GESTURE_HOME_DURATION, FORWARD_HOME)
        time.sleep(GESTURE_HOME_DURATION + 0.1)

        self.get_logger().info(f'[ARM] {cls_dir} → done')

    def _do_action(self, cls_dir: str) -> bool:
        """
        Decides whether to fire the arm.
        Wheels are NEVER touched here or anywhere else.

        Returns True  if arm was triggered.
        Returns False if low confidence / still on cooldown.
        """
        if cls_dir == 'other':
            return False

        if time.time() - self._last_action_t < self.cooldown:
            return False

        self._last_action_t = time.time()
        self._trigger_arm(cls_dir)
        return True

    # ── Inference thread  (runs independently of camera/ROS2) ────────────────

    def _inference_loop(self):
        """
        Runs in its own thread so the camera callback is never delayed.
        Pulls the latest frame from self._frame_q and runs YOLOv8 forward pass.
        """
        while self._running:
            try:
                frame = self._frame_q.get(timeout=0.5)
            except queue.Empty:
                continue

            # ── Preprocess: BGR → RGB → 224x224 → CHW float [0,1] tensor
            # YOLOv8-cls uses no ImageNet mean/std — just /255 normalisation.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
            tensor = torch.from_numpy(rgb).float().div(255.0)
            tensor = tensor.permute(2, 0, 1).unsqueeze(0)   # (1, 3, 224, 224)

            # ── TorchScript forward pass
            with torch.no_grad():
                out = self.model(tensor)
            # YOLOv8-cls TorchScript returns (logits, logits) tuple; first is enough
            logits = out[0] if isinstance(out, (tuple, list)) else out
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()

            idx     = int(probs.argmax())
            conf    = float(probs[idx])
            cls_dir = self.classes[idx] if idx < len(self.classes) else 'other'
            above   = conf >= self.threshold

            # ── Majority-vote smoothing ───────────────────────────────────────
            if above:
                self._recent.append(cls_dir)
            shown_dir = (
                Counter(self._recent).most_common(1)[0][0]
                if self._recent else 'other'
            )
            label = self.pretty.get(shown_dir, shown_dir)

            # ── Action — arm only, wheels never move ──────────────────────────
            triggered = False
            if above:
                triggered = self._do_action(shown_dir)

            # ── Top-3 terminal log ────────────────────────────────────────────
            top3     = np.argsort(-probs)[:3]
            top3_str = ' | '.join(
                f'{self.pretty.get(self.classes[i], self.classes[i])}'
                f'={probs[i] * 100:.1f}%'
                for i in top3 if i < len(self.classes)
            )
            if triggered:
                self.get_logger().info(f'TRIGGER → move_arm | {top3_str}')
            else:
                self.get_logger().info(top3_str)

            # ── Update shared state (read by display callback) ────────────────
            with self._lock:
                self._label        = label
                self._conf         = conf
                self._above_thresh = above
                self._triggered    = triggered

    # ── Camera callback — must return in < 1 ms ───────────────────────────────

    def _camera_cb(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

        try:
            self._frame_q.put_nowait(frame.copy())
        except queue.Full:
            pass

        self._fps_frames += 1
        elapsed = time.time() - self._fps_t0
        if elapsed >= 1.0:
            self._fps        = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_t0     = time.time()

        with self._lock:
            label        = self._label
            conf         = self._conf
            above_thresh = self._above_thresh
            triggered    = self._triggered

        disp = draw_overlay(
            frame.copy(), label, conf, above_thresh, triggered, self._fps
        )
        cv2.imshow('COMP8430 — Snack Classifier', disp)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            rclpy.shutdown()

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def destroy_node(self):
        self._running = False
        self._infer_thread.join(timeout=2.0)
        super().destroy_node()


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT  (both `ros2 run` and `python3 classifier_node.py`)
# ─────────────────────────────────────────────────────────────────────────────
def main(args=None):
    ap = argparse.ArgumentParser(
        description='COMP8430 Phase 4 — Snack classifier + arm trigger'
    )
    ap.add_argument('--model',     default='yolov8s_3cls_traced.pt',
                    help='Path to TorchScript classification .pt weights '
                         '(exported from YOLOv8 on a machine WITH ultralytics)')
    ap.add_argument('--classes',   default='classes.json',
                    help='JSON list of class directory names')
    ap.add_argument('--pretty',    default='pretty_classes.json',
                    help='Optional JSON dict of pretty display names')
    ap.add_argument('--topic',     default='/depth_cam/rgb/image_raw',
                    help='ROS2 camera image topic')
    ap.add_argument('--threshold', type=float, default=0.55,
                    help='Min softmax confidence to count a prediction (default: 0.55)')
    ap.add_argument('--cooldown',  type=float, default=3.0,
                    help='Seconds between successive arm triggers (default: 3.0)')
    parsed, _ = ap.parse_known_args()

    # ── Validate files ────────────────────────────────────────────────────────
    if not Path(parsed.model).exists():
        print(f'[ERROR] model not found: {parsed.model}')
        sys.exit(1)
    if not Path(parsed.classes).exists():
        print(f'[ERROR] classes.json not found: {parsed.classes}')
        sys.exit(1)

    # ── Load class names ──────────────────────────────────────────────────────
    classes = json.load(open(parsed.classes))
    pretty  = {}
    if Path(parsed.pretty).exists():
        pretty = json.load(open(parsed.pretty))
        print(f'pretty labels loaded from {parsed.pretty}')
    print(f'classes ({len(classes)}): {classes}')

    # ── Load TorchScript model (no ultralytics needed) ────────────────────────
    print(f'loading TorchScript model: {parsed.model}')
    model = torch.jit.load(parsed.model, map_location='cpu')
    model.eval()
    torch.set_num_threads(2)        # cap CPU threads so inference doesn't hog the Jetson
    print(f'model loaded ✓')

    # ── Warm-up pass (hides first-frame latency) ──────────────────────────────
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224)
        for _ in range(3):
            model(dummy)
    print(f'model ready ({len(classes)} classes) ✓')

    # ── Spin ROS2 node ────────────────────────────────────────────────────────
    rclpy.init(args=args)
    node = SnackClassifierNode(
        model, classes, pretty,
        threshold=parsed.threshold,
        cooldown=parsed.cooldown,
        image_topic=parsed.topic,
    )
    print('running — wheels never move. arm triggers on snack detection only.\n')
    # Send arm to neutral pose so each gesture starts from a known position.
    # Comment this out if your arm has a different mounted orientation and
    # HOME would crash it into something.
    try:
        node.home_arm()
    except Exception as e:
        print(f'[WARN] home_arm() failed (non-fatal): {e}')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
