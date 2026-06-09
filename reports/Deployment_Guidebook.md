# COMP8430 — Robot Deployment Guidebook
## Snack Classifier on HiWonder JetRover

---

# SECTION 1 — QUICK START

> **Goal:** Get the classifier running on the JetRover in under 10 minutes.

## The 4 Commands You Always Need

```
TERMINAL 1  (build once, then every time you change code)
cd ~/comp8430_project/robot
colcon build && source install/setup.zsh

TERMINAL 2  (start robot hardware drivers)
ros2 launch bringup bringup.launch.py

TERMINAL 1  (run the classifier)
ros2 run snack_classifier classifier --model best_model.pth
```

> **Before anything else:** run `python3 -c "import torch; print(torch.cuda.is_available())"` — must print `True`. If it prints `False`, stop and fix PyTorch first (Section 3.1).

---

# SECTION 2 — PACKAGE FILE REFERENCE

> **Goal:** Understand what every file does so you know which one to open when you need to change something.

## 2.1 — Full Folder Map

```
robot/
│
├── README.md                         How to build and run (quick reference)
│
└── src/
    └── snack_classifier/             ROS2 Python package root
        │
        ├── package.xml               ROS2 package manifest — declares dependencies
        ├── setup.py                  Python package installer — defines ros2 run entry point
        ├── setup.cfg                 Build configuration (test runner settings)
        │
        ├── resource/
        │   └── snack_classifier      Empty marker file — tells ROS2 this package exists
        │
        └── snack_classifier/         Python module (the actual code lives here)
            ├── __init__.py           Empty — marks folder as Python package
            ├── classifier_node.py    MAIN NODE — all inference and action logic
            ├── classes.json          Class directory names — model output mapping
            └── pretty_classes.json   Display names — shown on the HUD screen
```

## 2.2 — File-by-File Reference

---

### classifier_node.py

```
Location:  snack_classifier/snack_classifier/classifier_node.py
Size:      426 lines
Role:      THE BRAIN — everything the robot does is controlled from here
```

What it contains:

```
FUNCTION / CLASS          DOES
─────────────────────────────────────────────────────────────────────
build_model()             Creates EfficientNet-B0 with 3-class head
load_weights()            Loads best_model.pth into the model
preprocess()              Converts camera frame → model input tensor
draw_overlay()            Draws label + confidence on screen (HUD)
SnackClassifierNode       The ROS2 node class — coordinates everything
  .__init__()             Creates publisher, subscriber, inference thread
  ._camera_cb()           Called 30x/sec — receives each camera frame
  ._inference_loop()      Background thread — runs EfficientNet forward pass
  ._do_action()           Decides whether to fire the arm (cooldown check)
  ._trigger_arm()         Publishes class name to /arm_command topic
main()                    Entry point — parses CLI args, builds model, spins node
```

When to edit this file:

```
YOU WANT TO...                          EDIT THIS SECTION
────────────────────────────────────────────────────────────────
Change what the arm does                _trigger_arm()
Change confidence threshold             --threshold CLI arg (or default)
Change cooldown duration                --cooldown CLI arg (or default)
Change smoothing window                 SMOOTH_FRAMES constant (line 63)
Switch to a different model arch        build_model() + --arch CLI arg
Add logging / save predictions          _inference_loop()
Change camera topic                     --topic CLI arg (or default)
Change arm topic                        ARM_TOPIC constant (line 62)
```

---

### classes.json

```
Location:  snack_classifier/snack_classifier/classes.json
Content:   ["doritos_chesse_supreme", "red_rock_sweet_chilli", "smiths_chicken"]
Role:      Maps model output index → class directory name
```

The model outputs 3 numbers (one per class). `classes.json` tells the node which index maps to which class:

```
Model output index 0  →  classes[0]  =  "doritos_chesse_supreme"
Model output index 1  →  classes[1]  =  "red_rock_sweet_chilli"
Model output index 2  →  classes[2]  =  "smiths_chicken"
```

> **Critical rule:** The order in classes.json must exactly match the order used during Phase 3 training. If they are different, the model will label Doritos as Smiths and so on.

When to edit this file:

```
Adding a new class    →  append new directory name to the list
Removing a class      →  remove entry (and retrain the model)
```

---

### pretty_classes.json

```
Location:  snack_classifier/snack_classifier/pretty_classes.json
Content:   {"doritos_chesse_supreme": "Doritos Cheese Supreme", ...}
Role:      Human-readable display names for the HUD screen
```

This file is optional. If it is missing, the node falls back to the raw directory names. It only affects what is shown on screen — it does NOT affect what is published to `/arm_command`.

When to edit this file:

```
Fix a typo in the display name     →  edit the value (right side)
Add a new class display name       →  add new key-value pair
Remove this file entirely          →  node still works, shows raw names
```

---

### best_model.pth

```
Location:  wherever you put it on the robot (NOT inside the package)
Size:      ~16 MB
Role:      The learned weights — the actual "brain" of the classifier
```

This file is NOT included in the git repository. You copy it manually from Google Drive after Phase 3 training. The node loads it at startup:

```
best_model.pth  =  the result of 20 epochs of fine-tuning on 155 robot images
                   Contains every weight in EfficientNet-B0 (3-class version)
                   WITHOUT this file the node refuses to start
```

When to replace this file:

```
Better training run completed     →  replace with new .pth, same filename
Switching architecture            →  also change --arch flag and build_model()
Retraining with new classes       →  replace file AND update classes.json
```

---

### setup.py

```
Location:  snack_classifier/setup.py
Role:      Tells ROS2 how to install this package and what commands to register
```

The critical line:

```python
'console_scripts': [
    'classifier = snack_classifier.classifier_node:main',
]
```

This creates the `ros2 run snack_classifier classifier` command. The word `classifier` (left side) is the command name. `classifier_node:main` is the Python function it calls.

When to edit this file:

```
Rename the ros2 run command       →  change 'classifier' on the left side
Add a second node                 →  add another entry to console_scripts
Change package version            →  update version = '1.0.0'
```

> **After any change to setup.py:** you must run `colcon build` again for the change to take effect.

---

### package.xml

```
Location:  snack_classifier/package.xml
Role:      Declares ROS2 dependencies — what other packages this needs
```

Current dependencies declared:

```
rclpy          ROS2 Python client library
sensor_msgs    Provides sensor_msgs/Image (camera message type)
geometry_msgs  Provides geometry_msgs/Twist (not currently used)
std_msgs       Provides std_msgs/String (arm command message type)
cv_bridge      Converts ROS2 image messages to OpenCV arrays
```

When to edit this file:

```
Adding a new ROS2 message type    →  add <exec_depend>package_name</exec_depend>
Changing package description      →  edit <description> block
```

---

### setup.cfg

```
Location:  snack_classifier/setup.cfg
Role:      Configures the test runner (pytest)
Content:   [develop] script_dir=... [install] prefix=...
```

You will almost never need to edit this file. It is boilerplate required by ROS2's Python build system.

---

### resource/snack_classifier

```
Location:  snack_classifier/resource/snack_classifier
Content:   Empty file (0 bytes)
Role:      Marker file — tells the ROS2 ament index that this package exists
```

Do not delete or rename this file. ROS2 will not find the package without it.

---

### __init__.py

```
Location:  snack_classifier/snack_classifier/__init__.py
Content:   Empty
Role:      Marks the snack_classifier/ directory as a Python package
```

Do not delete this file. Python will not recognise the directory as importable without it.

---

# SECTION 3 — DEPLOYING ON JETROVER

> **Goal:** Step-by-step setup for the HiWonder JetRover (Jetson Nano).

## 3.1 — Verify PyTorch CUDA (Do This First)

```bash
python3 -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

Expected output: `CUDA: True`

If you see `CUDA: False`, PyTorch was installed from the standard pip index which does not include CUDA support for ARM. Fix it:

```bash
# Check your JetPack version
cat /etc/nv_tegra_release

# Download the correct wheel from NVIDIA:
# https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
# Example for JetPack 4.6, Python 3.6:
wget https://nvidia.box.com/shared/static/p57jwntv436lfrd78inwl7iml6p13fzh.whl \
     -O torch-1.8.0-cp36-cp36m-linux_aarch64.whl
pip3 install torch-1.8.0-cp36-cp36m-linux_aarch64.whl

# Verify again
python3 -c "import torch; print(torch.cuda.is_available())"
# Must print: True
```

## 3.2 — Install Python Dependencies

```bash
pip3 install torchvision Pillow opencv-python
```

> **Note:** `torchvision` must match your PyTorch version. Check the NVIDIA PyTorch page for the compatible torchvision wheel.

## 3.3 — Set Maximum Performance Mode

The Jetson Nano defaults to power-saving mode. Switch to max performance before running:

```bash
# Set 10W max performance mode
sudo nvpmodel -m 0

# Lock CPU and GPU to maximum frequency
sudo jetson_clocks

# Verify
sudo nvpmodel -q
# Should show: NV Power Mode: MAXN
```

This alone reduces inference time from ~40 ms to ~20 ms — worth doing every session.

## 3.4 — Copy Model Files to Robot

Copy these files from your laptop to the robot (via USB drive, scp, or shared drive):

```
Files to copy                      Where to put them on robot
─────────────────────────────────────────────────────────────────────────
best_model.pth                     ~/comp8430_project/robot/
                                   (or any path — just note where)
```

`classes.json` and `pretty_classes.json` are already inside the ROS2 package — no need to copy them separately.

## 3.5 — Build the Package

```bash
cd ~/comp8430_project/robot
colcon build
source install/setup.zsh
```

> **When to rebuild:** Every time you change classifier_node.py or setup.py. You do NOT need to rebuild when you swap best_model.pth.

## 3.6 — Launch Sequence

```bash
# TERMINAL 1 — Start robot hardware (camera, arm driver, etc.)
ros2 launch bringup bringup.launch.py

# Wait until you see camera publishing:
ros2 topic hz /depth_cam/rgb/image_raw
# Should show: average rate: 30.000

# TERMINAL 2 — Start classifier
ros2 run snack_classifier classifier \
    --model best_model.pth \
    --threshold 0.55 \
    --cooldown 3.0
```

## 3.7 — Reading the Startup Output

Correct startup looks like this:

```
pretty labels loaded from pretty_classes.json
classes (3): ['doritos_chesse_supreme', 'red_rock_sweet_chilli', 'smiths_chicken']
device: cuda                               <- GPU active
model ready (efficientnet_b0, 3 classes) ✓
running — wheels never move. arm triggers on snack detection only.
[INFO] SnackClassifierNode ready | threshold=0.55 | cooldown=3.0s
```

During operation:

```
[INFO] Doritos Cheese Supreme=87.3% | Smiths Chicken=8.1% | Red Rock=4.6%
[INFO] TRIGGER → move_arm | Doritos Cheese Supreme=91.5% | ...
```

## 3.8 — Stop the Node

```bash
Ctrl + C
```

The node closes the display window and shuts down cleanly. No special stop command needed.

---

# SECTION 4 — CHANGING THE MODEL

> **Goal:** Know exactly what to change when swapping to a different model.

## 4.1 — Swap Weights (Same Architecture — Easiest)

Use this when you have a new training run but same EfficientNet-B0 architecture.

```bash
# Just point --model to the new file. No code change. No rebuild.
ros2 run snack_classifier classifier --model my_new_best_model.pth
```

That is it. Nothing else changes.

---

## 4.2 — Switch to MobileNetV3 (Faster on CPU)

Use this if CUDA is not available or you want faster CPU inference.

**Step 1 — Retrain in Colab with MobileNetV3:**

```python
# In your Phase 3 training notebook — change the model builder
from torchvision import models
import torch.nn as nn

model = models.mobilenet_v3_large(weights='DEFAULT')
model.classifier[3] = nn.Linear(1280, 3)   # replace head for 3 classes

# Train exactly the same way — same dataset, same loss, same splits
# Save as: mobilenet_v3_best.pth
```

**Step 2 — Update classifier_node.py:**

```python
# In build_model() — add the mobilenet_v3_large branch
def build_model(num_classes, arch='efficientnet_b0'):
    if arch == 'mobilenet_v3_large':
        m = models.mobilenet_v3_large(weights=None)
        m.classifier[3] = nn.Linear(1280, num_classes)   # <- add this
    elif arch == 'resnet50':
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:   # efficientnet_b0 (default)
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(1280, num_classes)
    return m
```

**Step 3 — Rebuild and run:**

```bash
colcon build && source install/setup.zsh

ros2 run snack_classifier classifier \
    --model mobilenet_v3_best.pth \
    --arch mobilenet_v3_large
```

Speed improvement on Jetson Nano CPU: ~100 ms → ~30 ms per frame.

---

## 4.3 — Switch to YOLOv8 Classify (Fastest)

Use this for maximum inference speed. Requires Ultralytics library.

**Step 1 — Install Ultralytics on robot:**

```bash
pip3 install ultralytics
```

**Step 2 — Retrain in Colab:**

```python
from ultralytics import YOLO

model = YOLO('yolov8n-cls.pt')   # nano classify — fastest variant
model.train(
    data='path/to/dataset',      # same folder structure as Phase 3
    epochs=30,
    imgsz=224,
    batch=16,
)
# Saves: runs/classify/train/weights/best.pt
```

**Step 3 — Replace the inference block in classifier_node.py:**

In `_inference_loop()`, replace the EfficientNet forward pass:

```python
# REMOVE these lines:
with torch.no_grad():
    probs = F.softmax(
        self.model(preprocess(frame, self.device)), dim=1
    )[0].cpu().numpy()
idx  = int(probs.argmax())
conf = float(probs[idx])

# ADD these lines (YOLO classify):
results = self.model(frame, verbose=False)
probs   = results[0].probs.data.cpu().numpy()
idx     = int(probs.argmax())
conf    = float(probs[idx])
```

**Step 4 — Update build_model() and load_weights():**

```python
# At the top of classifier_node.py, add:
from ultralytics import YOLO as UltralyticsYOLO

# Replace build_model + load_weights call in main():
if parsed.arch == 'yolov8n-cls':
    model = UltralyticsYOLO('best.pt')   # load YOLO model directly
else:
    model = build_model(len(classes), arch=parsed.arch)
    model = load_weights(model, parsed.model, device)
```

Speed on Jetson Nano GPU: ~10–20 ms per frame (2× faster than EfficientNet-B0).

---

## 4.4 — Add a New Snack Class

Use this when the robot needs to recognise a 4th (or 5th) snack.

**Step 1 — Collect images of the new snack on the robot camera.**

Minimum 40 images. Place in a folder named exactly like the class:

```
robot_images/
    pringles_original/    ← new class
        img_001.jpg
        img_002.jpg
        ...
```

**Step 2 — Retrain in Colab** with all classes (existing 3 + new 1).

Change `num_classes=4` in the training notebook. Save new weights.

**Step 3 — Update classes.json:**

```json
["doritos_chesse_supreme", "red_rock_sweet_chilli",
 "smiths_chicken", "pringles_original"]
```

**Step 4 — Update pretty_classes.json:**

```json
{
  "doritos_chesse_supreme": "Doritos Cheese Supreme",
  "red_rock_sweet_chilli":  "Red Rock Sweet Chilli",
  "smiths_chicken":         "Smiths Chicken",
  "pringles_original":      "Pringles Original"
}
```

**Step 5 — Copy new weights, rebuild, run.** No code changes needed.

---

# SECTION 5 — CHANGING THE ACTION

> **Goal:** Customise what the robot does when a snack is confidently detected.

## 5.1 — How Actions Work Now

The entire action is in one function in `classifier_node.py`:

```python
def _trigger_arm(self, cls_dir: str):
    msg      = String()
    msg.data = cls_dir           # e.g. "doritos_chesse_supreme"
    self.arm_pub.publish(msg)    # sends to /arm_command ROS2 topic
```

The arm driver node (part of the HiWonder bringup) subscribes to `/arm_command` and executes the pick motion when it receives a message.

To change any action, edit only this function. Everything else (confidence gate, smoothing, cooldown) stays the same.

---

## 5.2 — Send a Different String to the Arm Driver

Check what strings the HiWonder arm driver expects. If it wants `pick_doritos` instead of `doritos_chesse_supreme`:

```python
# In classifier_node.py — add a mapping dict near the top
ARM_COMMANDS = {
    'doritos_chesse_supreme': 'pick_doritos',
    'red_rock_sweet_chilli':  'pick_red_rock',
    'smiths_chicken':         'pick_smiths',
}

# In _trigger_arm():
def _trigger_arm(self, cls_dir: str):
    msg      = String()
    msg.data = ARM_COMMANDS.get(cls_dir, cls_dir)   # map or fall back
    self.arm_pub.publish(msg)
```

Rebuild after this change: `colcon build && source install/setup.zsh`

---

## 5.3 — Do Different Movements Per Snack

If each snack needs a different arm trajectory (different height, grip, etc.):

```python
def _trigger_arm(self, cls_dir: str):
    msg = String()

    if cls_dir == 'doritos_chesse_supreme':
        msg.data = 'pick_low_grip_strong'    # Doritos bag is flat
    elif cls_dir == 'red_rock_sweet_chilli':
        msg.data = 'pick_mid_grip_normal'    # Red Rock bag is thicker
    elif cls_dir == 'smiths_chicken':
        msg.data = 'pick_mid_grip_normal'
    else:
        return   # unknown class — do nothing

    self.arm_pub.publish(msg)
    self.get_logger().info(f'[ARM] {cls_dir} → {msg.data}')
```

---

## 5.4 — Call a ROS2 Service Instead of a Topic

If the arm driver uses a ROS2 service (synchronous call):

```python
# In __init__() — add service client
from std_srvs.srv import Trigger
self.arm_client = self.create_client(Trigger, '/arm_pick')

# In _trigger_arm()
def _trigger_arm(self, cls_dir: str):
    request = Trigger.Request()
    future  = self.arm_client.call_async(request)
    # Non-blocking — result arrives later via callback
    self.get_logger().info(f'[ARM] service called for {cls_dir}')
```

> **Note:** Add `std_srvs` to `package.xml` as `<exec_depend>std_srvs</exec_depend>` and rebuild.

---

## 5.5 — Control a Servo via Serial (USB)

If the arm is connected via USB serial port (not ROS2):

```python
# At the top of classifier_node.py
import serial

# In __init__() — open serial port once
self.serial_port = serial.Serial('/dev/ttyUSB0', baudrate=115200, timeout=1)

# In _trigger_arm()
def _trigger_arm(self, cls_dir: str):
    commands = {
        'doritos_chesse_supreme': b'PICK_1\n',
        'red_rock_sweet_chilli':  b'PICK_2\n',
        'smiths_chicken':         b'PICK_3\n',
    }
    cmd = commands.get(cls_dir)
    if cmd:
        self.serial_port.write(cmd)
        self.get_logger().info(f'[SERIAL] sent {cmd} for {cls_dir}')
```

> **Note:** Install pyserial: `pip3 install pyserial`

---

## 5.6 — Adjust Detection Sensitivity

No code edits needed — change the CLI arguments when running:

```bash
# More sensitive — triggers on weaker detections
ros2 run snack_classifier classifier \
    --model best_model.pth \
    --threshold 0.45     # lower = easier to trigger (more false positives)
    --cooldown 2.0       # shorter wait between triggers

# More selective — only trigger on very confident detections
ros2 run snack_classifier classifier \
    --model best_model.pth \
    --threshold 0.70     # higher = harder to trigger (fewer false positives)
    --cooldown 5.0       # longer wait between triggers
```

To change the smoothing window (default 7 frames), edit `SMOOTH_FRAMES` in `classifier_node.py` line 63:

```python
SMOOTH_FRAMES = 7    # increase to 10 for more stability
                     # decrease to 3 for faster response
```

---

# SECTION 6 — TROUBLESHOOTING

## Problem: `device: cpu` instead of `device: cuda`

```
Cause:    PyTorch installed from standard pip — no ARM CUDA support
Fix:      Install NVIDIA's Jetson PyTorch wheel (Section 3.1)
Verify:   python3 -c "import torch; print(torch.cuda.is_available())"
```

## Problem: `[ERROR] model not found: best_model.pth`

```
Cause:    Node cannot find the weights file
Fix:      Run from the directory containing best_model.pth
          OR use the full path: --model /home/jetson/best_model.pth
```

## Problem: Camera window does not appear

```
Cause:    No display connected (headless mode)
Fix:      export DISPLAY=:0
          OR connect a monitor to the JetRover
          OR comment out the cv2.imshow lines (inference still works)
```

## Problem: No camera frames — node starts but never classifies

```
Cause:    Camera topic name mismatch
Diagnose: ros2 topic list | grep image
          ros2 topic hz /depth_cam/rgb/image_raw
Fix:      If topic is different, use --topic /your/actual/topic
```

## Problem: Arm never triggers

```
Cause 1:  Threshold too high for your lighting conditions
Fix:      Lower --threshold to 0.45 and test
Cause 2:  /arm_command not subscribed by arm driver
Fix:      ros2 topic echo /arm_command  — check messages appear
Cause 3:  Cooldown not elapsed from a previous trigger
Fix:      Wait 3 seconds, try again
```

## Problem: `RuntimeError: Error(s) in loading state_dict`

```
Cause:    Weights file architecture does not match build_model() definition
          e.g. saved as 22-class model but loading into 3-class model
Fix:      Ensure you are using the Phase 3 weights (3-class)
          NOT the Phase 2 weights (22-class)
          Check: the .pth filename should contain 'p3' or '3cls'
```

## Problem: Very low FPS on display (< 5)

```
Cause:    Inference running on CPU, not GPU
Fix:      Ensure device: cuda in startup log (Section 3.1)
          Also run: sudo nvpmodel -m 0 && sudo jetson_clocks
```

## Problem: `ImportError: No module named 'cv_bridge'`

```
Cause:    ROS2 cv_bridge not installed
Fix:      sudo apt install ros-humble-cv-bridge
          (replace humble with your ROS2 distro)
```

---

# QUICK REFERENCE

## All CLI Arguments

```
ros2 run snack_classifier classifier [OPTIONS]

  --model      PATH     Path to .pth weights file       default: best_model.pth
  --classes    PATH     Path to classes.json             default: classes.json
  --pretty     PATH     Path to pretty_classes.json      default: pretty_classes.json
  --arch       NAME     Model architecture               default: efficientnet_b0
                        choices: efficientnet_b0, resnet50
  --topic      TOPIC    Camera image topic               default: /depth_cam/rgb/image_raw
  --threshold  FLOAT    Min confidence to accept         default: 0.55
  --cooldown   FLOAT    Seconds between arm triggers     default: 3.0
```

## All ROS2 Topics

```
TOPIC                          TYPE                  DIRECTION
──────────────────────────────────────────────────────────────
/depth_cam/rgb/image_raw       sensor_msgs/Image     SUBSCRIBE
/arm_command                   std_msgs/String       PUBLISH
```

## Key Constants in classifier_node.py

```
LINE   CONSTANT         DEFAULT    CHANGE TO...
────────────────────────────────────────────────────────────────
59     IMG_SIZE         224        160 for faster inference
62     ARM_TOPIC        /arm_command   your arm driver's topic
63     SMOOTH_FRAMES    7          3 (faster) or 10 (more stable)
```

## Rebuild Checklist

```
CHANGED FILE                NEED TO REBUILD?
────────────────────────────────────────────
classifier_node.py          YES  — colcon build + source
setup.py                    YES  — colcon build + source
package.xml                 YES  — colcon build + source
classes.json                NO   — restart node only
pretty_classes.json         NO   — restart node only
best_model.pth              NO   — restart node only
```

## HUD Colour Guide

```
GREEN text   = confident detection (conf >= threshold)
               "TRIGGER → move_arm"    arm just fired
               "waiting... cooldown"   arm on 3-second timer
YELLOW text  = confident but cooldown active
ORANGE text  = low confidence (conf < threshold) — arm stays still
```

---

*COMP8430 Major Project — Robot Deployment Guidebook*
*HiWonder JetRover · Jetson Nano · ROS2 · EfficientNet-B0*
