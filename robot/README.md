# Phase 4 — Robot Deployment: Snack Classifier ROS2 Package

## Overview

This package (`snack_classifier`) is the Phase 4 deployment node for COMP8430.  
It subscribes to the robot camera, classifies snack packets using the fine-tuned
YOLOv8 classification model from Phase 3, and publishes arm commands.

```
Camera → /depth_cam/rgb/image_raw
              │
              ▼ (CvBridge + YOLOv8-cls 3-cls)
         Classification
              │
     ┌────────┴───────────────────────┐
     │  doritos_chesse_supreme        │
     │  red_rock_sweet_chilli         │
     │  smiths_chicken                │
     └────────────────────────────────┘
              │
              ▼
     /arm_command (String)
     (arm pick command — wheels NEVER move)
```

---

## Package Structure

```
robot/
└── src/
    └── snack_classifier/
        ├── package.xml
        ├── setup.py
        ├── setup.cfg
        ├── resource/
        │   └── snack_classifier
        └── snack_classifier/
            ├── __init__.py
            └── classifier_node.py   ← main node
```

---

## Prerequisites

### 1. Copy model weights to the robot

After training in Phase 3 (Colab), download the YOLOv8 `.pt` file and
place it on the robot, e.g.:

```bash
~/best_model.pt
```

### 2. Python dependencies (pip, not apt)

```bash
pip install ultralytics opencv-python
```

---

## Build and Run

### Step 1 — Build the package

```bash
cd ~/comp8430_project/robot          # or wherever this folder lives
colcon build
source install/setup.zsh
```

### Step 2 — Launch bringup (start robot drivers)

Open a **separate terminal**:

```bash
ros2 launch bringup bringup.launch.py
```

### Step 3 — Run the classifier node

```bash
ros2 run snack_classifier classifier \
    --model ~/best_model.pt \
    --threshold 0.55 \
    --cooldown 3.0
```

| Argument | Default | Description |
|---|---|---|
| `--model` | `best_model.pt` | Path to Phase 3 YOLOv8 `.pt` weights |
| `--classes` | `classes.json` | JSON list of class directory names |
| `--pretty` | `pretty_classes.json` | Optional JSON dict of pretty display names |
| `--topic` | `/depth_cam/rgb/image_raw` | ROS2 camera image topic |
| `--threshold` | `0.55` | Min softmax confidence to count a prediction |
| `--cooldown` | `3.0` | Min seconds between successive arm triggers |

### Step 4 — Stop the node

Press **Ctrl+C** — the node shuts down cleanly.

---

## Topics

| Topic | Type | Direction | Description |
|---|---|---|---|
| `/depth_cam/rgb/image_raw` | `sensor_msgs/Image` | SUB | Robot RGB camera |
| `/arm_command` | `std_msgs/String` | PUB | Arm pick command string |

> **Note:** `cmd_vel` / Twist is **never published**. Wheels do not move.

### `/arm_command` values

The raw class directory name is published directly, e.g.:

| Class detected | Published value |
|---|---|
| `doritos_chesse_supreme` | `doritos_chesse_supreme` |
| `red_rock_sweet_chilli` | `red_rock_sweet_chilli` |
| `smiths_chicken` | `smiths_chicken` |

---

## Design Decisions

| Feature | Guideline | Implementation |
|---|---|---|
| Camera subscription | Week 7 practical | `create_subscription` on `/depth_cam/rgb/image_raw`, queue=1 |
| CvBridge conversion | Week 7 practical | `imgmsg_to_cv2(msg, 'bgr8')` → BGR numpy array |
| Inference backend | Phase 3 training | YOLOv8-cls via `ultralytics.YOLO` |
| Prediction smoothing | Existing Drive code | `deque(maxlen=7)` + majority vote |
| Confidence gate | Existing Drive code | Skip predictions below threshold |
| Cooldown | Existing Drive code | `time.time()` delta check |
| No wheel movement | Phase 4 spec | `cmd_vel` is never published |
