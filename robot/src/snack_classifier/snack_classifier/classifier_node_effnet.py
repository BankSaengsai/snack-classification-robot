"""
COMP8430 Phase 4 — Snack Classifier + Arm Trigger (EfficientNet-B0, ROS2 Node)
===============================================================================
Behaviour:
  ALL times        →  wheels completely still (NO /cmd_vel published)
  Snack detected   →  arm/claw triggers once, then waits COOLDOWN seconds
  No snack / low
  confidence       →  arm stays still, nothing happens

Inference runs in a dedicated background thread so the camera callback
is NEVER blocked — it always returns in < 1 ms.

Files needed on the robot:
  best_model.pth          fine-tuned EfficientNet-B0 weights (Phase 3)
  classes.json            ["doritos_chesse_supreme","red_rock_sweet_chilli","smiths_chicken"]
  pretty_classes.json     optional {"doritos_chesse_supreme": "Doritos Cheese Supreme", ...}

Build & run:
  cd ~/comp8430_project/robot
  colcon build
  source install/setup.zsh
  ros2 run snack_classifier classifier_effnet \\
      --model best_model.pth \\
      --threshold 0.55 \\
      --cooldown 3.0

Or run directly (no colcon needed):
  source /opt/ros/humble/setup.bash
  python3 classifier_node_effnet.py --model best_model.pth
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
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image as PILImage, ImageOps

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
IMG_SIZE      = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
ARM_TOPIC     = '/arm_command'   # ← change to your robot's arm topic if needed
SMOOTH_FRAMES = 7                # majority-vote window


# ─────────────────────────────────────────────────────────────────────────────
# MODEL  — EfficientNet-B0 (3-class head)
# ─────────────────────────────────────────────────────────────────────────────
def build_model(num_classes: int, arch: str = 'efficientnet_b0') -> nn.Module:
    if arch == 'resnet50':
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:  # efficientnet_b0 (default)
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m


def load_weights(model: nn.Module, path: str, device) -> nn.Module:
    sd = torch.load(path, map_location=device, weights_only=False)
    if isinstance(sd, dict):
        sd = sd.get('model_state_dict', sd.get('state_dict', sd))
    model.load_state_dict(sd)
    return model.to(device).eval()


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESS  (PIL-based — EXIF-safe, matches Phase 3 training pipeline)
# ─────────────────────────────────────────────────────────────────────────────
TFM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def preprocess(frame_bgr: np.ndarray, device) -> torch.Tensor:
    pil = PILImage.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    pil = ImageOps.exif_transpose(pil)
    return TFM(pil).unsqueeze(0).to(device)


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
    Camera → EfficientNet-B0 3-cls → /arm_command (String).

    Wheels are NEVER moved.  The arm is triggered exactly once per
    detection burst (after the cooldown has elapsed).
    """

    def __init__(self, model: nn.Module, classes: list, pretty: dict,
                 threshold: float, cooldown: float,
                 image_topic: str, device):
        super().__init__('snack_classifier')

        self.model     = model
        self.classes   = classes
        self.pretty    = pretty
        self.threshold = threshold
        self.cooldown  = cooldown
        self.device    = device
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

        # ── ONLY publisher: arm command  (NO cmd_vel, NO Twist) ──────────────
        self.arm_pub = self.create_publisher(String, ARM_TOPIC, 10)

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

    # ── Arm trigger — THE ONLY action the robot can take ─────────────────────

    def _trigger_arm(self, cls_dir: str):
        """
        Publishes the detected class name to ARM_TOPIC.

        ── Swap this body for your actual arm driver if needed ────────────────
        HiWonder servo:  self.servo_pub.publish(...)
        ROS2 service:    self.arm_client.call_async(request)
        Serial / USB:    serial_port.write(b'GRAB\\n')
        ──────────────────────────────────────────────────────────────────────
        """
        msg      = String()
        msg.data = cls_dir
        self.arm_pub.publish(msg)
        self.get_logger().info(f'[ARM] {cls_dir}  →  {ARM_TOPIC}')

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
        Pulls the latest frame from self._frame_q and runs EfficientNet forward pass.
        """
        while self._running:
            try:
                frame = self._frame_q.get(timeout=0.5)
            except queue.Empty:
                continue

            # ── EfficientNet forward pass ─────────────────────────────────────
            with torch.no_grad():
                probs = F.softmax(
                    self.model(preprocess(frame, self.device)), dim=1
                )[0].cpu().numpy()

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
        cv2.imshow('COMP8430 — Snack Classifier (EffNet)', disp)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            rclpy.shutdown()

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def destroy_node(self):
        self._running = False
        self._infer_thread.join(timeout=2.0)
        super().destroy_node()


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT  (both `ros2 run` and `python3 classifier_node_effnet.py`)
# ─────────────────────────────────────────────────────────────────────────────
def main(args=None):
    ap = argparse.ArgumentParser(
        description='COMP8430 Phase 4 — Snack classifier (EfficientNet-B0) + arm trigger'
    )
    ap.add_argument('--model',     default='best_model.pth',
                    help='Path to fine-tuned EfficientNet-B0 .pth weights')
    ap.add_argument('--classes',   default='classes.json',
                    help='JSON list of class directory names')
    ap.add_argument('--pretty',    default='pretty_classes.json',
                    help='Optional JSON dict of pretty display names')
    ap.add_argument('--arch',      default='efficientnet_b0',
                    choices=['efficientnet_b0', 'resnet50'],
                    help='Model architecture (default: efficientnet_b0)')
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

    # ── Select device (CUDA → MPS → CPU) ─────────────────────────────────────
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    print(f'device: {device}')

    # ── Build + load model ────────────────────────────────────────────────────
    model = build_model(len(classes), arch=parsed.arch)
    model = load_weights(model, parsed.model, device)

    # ── GPU warm-up (hides first-frame latency) ────────────────────────────────
    dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE).to(device)
    with torch.no_grad():
        for _ in range(3):
            model(dummy)
    print(f'model ready ({parsed.arch}, {len(classes)} classes) ✓')

    # ── Spin ROS2 node ────────────────────────────────────────────────────────
    rclpy.init(args=args)
    node = SnackClassifierNode(
        model, classes, pretty,
        threshold=parsed.threshold,
        cooldown=parsed.cooldown,
        image_topic=parsed.topic,
        device=device,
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
