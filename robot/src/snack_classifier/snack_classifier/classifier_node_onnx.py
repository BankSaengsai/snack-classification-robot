"""
COMP8430 Phase 4 — Snack Classifier + Arm Trigger (ONNX Runtime, ROS2 Node)
============================================================================
Use this node when ultralytics cannot be installed on the robot.

Convert your YOLOv8 .pt to ONNX ONCE on your laptop (ultralytics required
only on the laptop, NOT on the robot):

    python3 export_onnx.py --model best_model.pt

Then copy best_model.onnx to the robot.  The robot only needs:

    pip install onnxruntime opencv-python

Behaviour:
  ALL times        →  wheels completely still (NO /cmd_vel published)
  Snack detected   →  arm/claw triggers once, then waits COOLDOWN seconds
  No snack / low
  confidence       →  arm stays still, nothing happens

Build & run:
  cd ~/comp8430_project/robot
  colcon build
  source install/setup.zsh
  ros2 run snack_classifier classifier_onnx \\
      --model best_model.onnx \\
      --threshold 0.55 \\
      --cooldown 3.0

Or run directly (no colcon needed):
  source /opt/ros/humble/setup.bash
  python3 classifier_node_onnx.py --model best_model.onnx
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
import onnxruntime as ort

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
IMG_SIZE      = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ARM_TOPIC     = '/arm_command'
SMOOTH_FRAMES = 7


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESS  — pure NumPy/OpenCV, no PyTorch needed
# ─────────────────────────────────────────────────────────────────────────────
def preprocess(frame_bgr: np.ndarray) -> np.ndarray:
    """BGR frame → (1, 3, 224, 224) float32 ONNX input tensor."""
    rgb   = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    x = resized.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD          # normalise
    x = x.transpose(2, 0, 1)                        # HWC → CHW
    return np.expand_dims(x, axis=0)                # → (1, 3, H, W)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


# ─────────────────────────────────────────────────────────────────────────────
# OVERLAY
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
    Camera → ONNX Runtime (YOLOv8-cls) → /arm_command (String).

    Wheels are NEVER moved.  The arm is triggered exactly once per
    detection burst (after the cooldown has elapsed).
    """

    def __init__(self, session: ort.InferenceSession, input_name: str,
                 output_is_prob: bool, classes: list, pretty: dict,
                 threshold: float, cooldown: float, image_topic: str):
        super().__init__('snack_classifier')

        self.session        = session
        self.input_name     = input_name
        self.output_is_prob = output_is_prob   # True if ONNX output is already softmax
        self.classes        = classes
        self.pretty         = pretty
        self.threshold      = threshold
        self.cooldown       = cooldown
        self.bridge         = CvBridge()

        self._lock         = threading.Lock()
        self._label        = 'unknown'
        self._conf         = 0.0
        self._above_thresh = False
        self._triggered    = False

        self._frame_q = queue.Queue(maxsize=1)
        self._recent  = deque(maxlen=SMOOTH_FRAMES)

        self._last_action_t = 0.0
        self._fps_frames    = 0
        self._fps_t0        = time.time()
        self._fps           = 0.0

        self.arm_pub = self.create_publisher(String, ARM_TOPIC, 10)
        self.create_subscription(Image, image_topic, self._camera_cb, 1)

        self._running      = True
        self._infer_thread = threading.Thread(
            target=self._inference_loop, daemon=True
        )
        self._infer_thread.start()

        self.get_logger().info(
            f'SnackClassifierNode (ONNX) ready | {len(classes)} classes | '
            f'threshold={threshold} | cooldown={cooldown}s | arm={ARM_TOPIC}'
        )

    # ── Arm trigger ───────────────────────────────────────────────────────────

    def _trigger_arm(self, cls_dir: str):
        msg      = String()
        msg.data = cls_dir
        self.arm_pub.publish(msg)
        self.get_logger().info(f'[ARM] {cls_dir}  →  {ARM_TOPIC}')

    def _do_action(self, cls_dir: str) -> bool:
        if cls_dir == 'other':
            return False
        if time.time() - self._last_action_t < self.cooldown:
            return False
        self._last_action_t = time.time()
        self._trigger_arm(cls_dir)
        return True

    # ── Inference thread ──────────────────────────────────────────────────────

    def _inference_loop(self):
        while self._running:
            try:
                frame = self._frame_q.get(timeout=0.5)
            except queue.Empty:
                continue

            # ── ONNX forward pass ─────────────────────────────────────────────
            tensor  = preprocess(frame)
            outputs = self.session.run(None, {self.input_name: tensor})
            raw     = outputs[0][0]                  # shape: (num_classes,)

            # YOLOv8 cls ONNX exports softmax probabilities; EfficientNet ONNX
            # exports raw logits — apply softmax only when needed.
            probs = raw if self.output_is_prob else softmax(raw)

            idx     = int(probs.argmax())
            conf    = float(probs[idx])
            cls_dir = self.classes[idx] if idx < len(self.classes) else 'other'
            above   = conf >= self.threshold

            if above:
                self._recent.append(cls_dir)
            shown_dir = (
                Counter(self._recent).most_common(1)[0][0]
                if self._recent else 'other'
            )
            label = self.pretty.get(shown_dir, shown_dir)

            triggered = False
            if above:
                triggered = self._do_action(shown_dir)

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

            with self._lock:
                self._label        = label
                self._conf         = conf
                self._above_thresh = above
                self._triggered    = triggered

    # ── Camera callback ───────────────────────────────────────────────────────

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
        cv2.imshow('COMP8430 — Snack Classifier (ONNX)', disp)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            rclpy.shutdown()

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def destroy_node(self):
        self._running = False
        self._infer_thread.join(timeout=2.0)
        super().destroy_node()


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def main(args=None):
    ap = argparse.ArgumentParser(
        description='COMP8430 Phase 4 — Snack classifier (ONNX) + arm trigger'
    )
    ap.add_argument('--model',     default='best_model.onnx',
                    help='Path to exported .onnx model file')
    ap.add_argument('--classes',   default='classes.json',
                    help='JSON list of class directory names')
    ap.add_argument('--pretty',    default='pretty_classes.json',
                    help='Optional JSON dict of pretty display names')
    ap.add_argument('--topic',     default='/depth_cam/rgb/image_raw',
                    help='ROS2 camera image topic')
    ap.add_argument('--threshold', type=float, default=0.55,
                    help='Min confidence to count a prediction (default: 0.55)')
    ap.add_argument('--cooldown',  type=float, default=3.0,
                    help='Seconds between successive arm triggers (default: 3.0)')
    ap.add_argument('--logits',    action='store_true',
                    help='Set if the ONNX model outputs raw logits (not softmax). '
                         'Use for EfficientNet ONNX exports. '
                         'Leave unset for YOLOv8 ONNX exports.')
    parsed, _ = ap.parse_known_args()

    if not Path(parsed.model).exists():
        print(f'[ERROR] model not found: {parsed.model}')
        sys.exit(1)
    if not Path(parsed.classes).exists():
        print(f'[ERROR] classes.json not found: {parsed.classes}')
        sys.exit(1)

    classes = json.load(open(parsed.classes))
    pretty  = {}
    if Path(parsed.pretty).exists():
        pretty = json.load(open(parsed.pretty))
        print(f'pretty labels loaded from {parsed.pretty}')
    print(f'classes ({len(classes)}): {classes}')

    # ── Build ONNX session ────────────────────────────────────────────────────
    # Prefer CUDA EP if available, fall back to CPU
    providers = (
        ['CUDAExecutionProvider', 'CPUExecutionProvider']
        if 'CUDAExecutionProvider' in ort.get_available_providers()
        else ['CPUExecutionProvider']
    )
    session    = ort.InferenceSession(parsed.model, providers=providers)
    input_name = session.get_inputs()[0].name
    ep_used    = session.get_providers()[0]
    print(f'ONNX session ready | input="{input_name}" | provider={ep_used}')

    output_is_prob = not parsed.logits   # YOLOv8 exports probs; EfficientNet exports logits

    # ── Warm-up ───────────────────────────────────────────────────────────────
    dummy = np.zeros((1, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    for _ in range(3):
        session.run(None, {input_name: dummy})
    print(f'model ready ({len(classes)} classes) ✓')

    # ── Spin ROS2 node ────────────────────────────────────────────────────────
    rclpy.init(args=args)
    node = SnackClassifierNode(
        session, input_name, output_is_prob,
        classes, pretty,
        threshold=parsed.threshold,
        cooldown=parsed.cooldown,
        image_topic=parsed.topic,
    )
    print('running — wheels never move. arm triggers on snack detection only.\n')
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
