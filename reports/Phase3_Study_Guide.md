# COMP8430 — Phase 3 & Deployment Study Guide
## Snack Classifier: Fine-Tuning → Robot Arm Trigger

---

## How to Use This Guide

This guide teaches you **everything** about Phase 3 and the deployment system.
It is structured in a progressive path — each part builds on the last.

```
PATH A  — Full read (recommended)
  Part A → B → C → D → E → F → Quick Reference
  Estimated time: ~60 minutes

PATH B  — Deployment focus (skip training theory)
  Part A → Part C → Part D → Part E → Quick Reference
  Estimated time: ~35 minutes

PATH C  — Just the code
  Part F → Quick Reference
  Estimated time: ~20 minutes
```

> **Before you start:** This guide assumes you know Python and basic machine learning concepts. No ROS2 experience needed — all ROS2 concepts are explained from scratch.

---

# PART A — SYSTEM OVERVIEW

> **Learning goal:** Understand the full picture before diving into details.

---

## A.1 — What This System Does

The complete Phase 3 system does one thing:

```
ROBOT SEES A SNACK BAG  →  ROBOT ARM PICKS IT UP
```

That is it. The wheels never move. The robot does not navigate. It just looks at what is in front of it and picks it up with the arm.

There are **three snack classes** the robot handles:

```
  CLASS NAME (directory)       DISPLAY NAME               IMAGES COLLECTED
  ───────────────────────────  ─────────────────────────  ────────────────
  doritos_chesse_supreme     → Doritos Cheese Supreme             55
  red_rock_sweet_chilli      → Red Rock Sweet Chilli              50
  smiths_chicken             → Smiths Chicken                     50
                                                          ────────────────
                                                   TOTAL          155
```

---

## A.2 — The Two Stages

The system works in two stages that happen at different times:

```
  ╔══════════════════════════════════╗    ╔══════════════════════════════════╗
  ║  STAGE 1: TRAINING               ║    ║  STAGE 2: DEPLOYMENT             ║
  ║  (Google Colab, before the demo) ║    ║  (Physical robot, during demo)   ║
  ╠══════════════════════════════════╣    ╠══════════════════════════════════╣
  ║                                  ║    ║                                  ║
  ║  Input:  155 robot images        ║    ║  Input:  live camera feed        ║
  ║  Output: best_model.pth (~16 MB) ║    ║  Output: arm command published   ║
  ║                                  ║    ║          to ROS2 topic           ║
  ║  Duration: ~9 minutes            ║    ║  Duration: runs until Ctrl+C     ║
  ║  Hardware: GPU (Colab)           ║    ║  Hardware: robot + CPU/GPU       ║
  ║                                  ║    ║                                  ║
  ╚══════════════════════════════════╝    ╚══════════════════════════════════╝
            │                                          ▲
            │         best_model.pth                   │
            └─────────── copied to robot ──────────────┘
```

The only thing that travels from Stage 1 to Stage 2 is the `.pth` file — a 16 MB file that contains every learned number (weight) in the neural network.

---

## A.3 — The Complete Flow

```
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  PHASE 3 COMPLETE SYSTEM FLOW                                            │
  │                                                                          │
  │  TRAINING (Colab)                  DEPLOYMENT (Robot)                    │
  │  ─────────────────────────         ─────────────────────────────────     │
  │                                                                          │
  │  Phase 2 weights (22-class)        Load EfficientNet-B0 (3-class)        │
  │         │                                    │                           │
  │         ▼                                    │ ← best_model.pth          │
  │  Replace head → 3-class            Load weights, model.eval()            │
  │  Freeze early layers                          │                           │
  │  Train 20 epochs                             ▼                           │
  │  Save best checkpoint              Camera frame arrives (30 FPS)         │
  │         │                                    │                           │
  │         ▼                                    ▼                           │
  │  best_model.pth                    Background inference thread           │
  │  (saved to Drive)                  ├── BGR → RGB → PIL → Tensor          │
  │                                    ├── EfficientNet forward pass          │
  │                                    ├── Softmax → confidence score        │
  │                                    ├── Confidence gate (≥ 0.55)          │
  │                                    ├── 7-frame majority vote             │
  │                                    └── 3-second cooldown check           │
  │                                               │                           │
  │                                               ▼  if all 3 checks pass    │
  │                                    Publish to /arm_command               │
  │                                    (std_msgs/String: "doritos_...")      │
  │                                               │                           │
  │                                               ▼                           │
  │                                    Arm driver executes pick              │
  └──────────────────────────────────────────────────────────────────────────┘
```

---

# PART B — WHY FINE-TUNING?

> **Learning goal:** Understand the problem that fine-tuning solves, so you know why Phase 3 exists.

---

## B.1 — The Domain Gap Problem

The Phase 2 model was trained on **studio photos** — carefully staged, well-lit, clean background shots. The robot camera captures something completely different.

```
  STUDIO PHOTO (Phase 2 training)      ROBOT CAMERA (Phase 3 target)
  ──────────────────────────────────   ──────────────────────────────────
  Even, bright studio lighting         Lab overhead fluorescent light
  Clean white background               Table surface, cluttered scene
  Fixed camera distance                Varies with arm position
  High-resolution, sharp focus         Lower resolution, some motion blur
  Bag perfectly upright                Bag tilted, partially visible
  No shadows                           Shadows from arm, objects
```

> **Why this matters:** A model that has only ever seen studio photos will fail on robot camera images — even if it scores 98.75% in the studio. The visual statistics are so different that the model's learned features do not transfer cleanly.

This problem is called a **domain gap**. The "domain" is the distribution of images the model was trained on. There is a gap between the training domain (studio) and the deployment domain (robot camera).

---

## B.2 — What Fine-Tuning Does

Fine-tuning adapts the Phase 2 model to the robot domain using only 155 images.

The key insight is that EfficientNet has two conceptually separate parts:

```
  EfficientNet-B0
  ───────────────────────────────────────────────────────────────────────
  BACKBONE (features[0] → features[8])                       ~3.7M params
    Learns to detect: edges → textures → patterns → shapes
    Already excellent after Phase 2. Keep mostly frozen.

  HEAD (classifier)                                           ~0.003M params
    Linear(1280 → N classes)
    Gives a score for each class. Replace this for 3 classes.
  ───────────────────────────────────────────────────────────────────────
```

For Phase 3, we:
1. **Replace the head** from `Linear(1280 → 22)` to `Linear(1280 → 3)` — brand new weights
2. **Freeze most of the backbone** to protect learned features
3. **Unfreeze only the last blocks** so they adapt to robot camera conditions
4. **Train for 20 epochs** on 108 robot images

---

## B.3 — Fine-Tuning Results

Two strategies were tested, both reaching 86.67% on the held-out test set:

```
  STRATEGY A — Conservative
  ─────────────────────────────────────────────────────────────
  Layers unfrozen:   last 2 MBConv blocks + head
  Trainable params:  1,157,574 / 4,035,730  (28.7%)
  Learning rate:     5e-6  (very small — careful updates)
  Robot test acc:    86.67%
  Studio acc:        96.75%  (preserved Phase 2 knowledge)
  Training time:     ~9 minutes

  STRATEGY B — Aggressive
  ─────────────────────────────────────────────────────────────
  Layers unfrozen:   last 4 MBConv blocks + head
  Trainable params:  3,727,070 / 4,035,730  (92.4%)
  Learning rate:     1e-5  (larger — faster adaptation)
  Robot test acc:    86.67%
  Studio acc:        97.40%  (slightly better retention)
  Training time:     ~9 minutes
```

> **Key result:** Both strategies score **86.67%** on the robot test set. The model confuses Red Rock and Smiths Chicken (both have red/orange packaging) but correctly identifies Doritos 100% of the time.

> **Why 86.67% is acceptable:** The deployment system adds a 3-layer robustness guard (see Part C). A single wrong frame does not trigger the arm — 7 consecutive frames must agree. This compensates for the 13.33% single-frame error rate.

---

# PART C — THE DEPLOYMENT NODE

> **Learning goal:** Understand every part of `classifier_node.py` — what it does, why it is designed that way, and how each component connects.

This is the main section. Take your time here.

---

## C.1 — The Node in One Sentence

`classifier_node.py` is a ROS2 node that:
- **Receives** camera images from `/depth_cam/rgb/image_raw`
- **Classifies** them using EfficientNet-B0
- **Publishes** the detected class name to `/arm_command`
- **Never** publishes to `cmd_vel` (wheels never move)

---

## C.2 — What Is a ROS2 Node?

ROS2 (Robot Operating System 2) is a communication framework that lets robot components talk to each other over **topics** — named message channels, like radio channels.

```
  ROS2 TOPIC SYSTEM (like a pub/sub message bus)
  ─────────────────────────────────────────────────────────────────
  Camera hardware
      │
      │ publishes sensor_msgs/Image at 30 FPS
      ▼
  /depth_cam/rgb/image_raw   ← TOPIC (channel name)
      │
      │ subscribed by our node
      ▼
  SnackClassifierNode
      │
      │ publishes std_msgs/String when snack detected
      ▼
  /arm_command               ← TOPIC (channel name)
      │
      │ subscribed by arm driver node
      ▼
  Arm hardware executes pick
  ─────────────────────────────────────────────────────────────────
  Rule: any node can publish or subscribe to any topic.
  Nodes do not call each other directly.
```

Our node has **one subscription** (camera) and **one publisher** (arm). That is the entire interface with the rest of the robot.

---

## C.3 — Startup Sequence

When you run `ros2 run snack_classifier classifier --model best_model.pth`, the following happens in order:

```
  STARTUP SEQUENCE (happens once before any camera frames arrive)
  ─────────────────────────────────────────────────────────────────────────
  Step 1: Parse command-line arguments
          --model      path to .pth weights file
          --classes    path to classes.json
          --threshold  min confidence to count a prediction (default 0.55)
          --cooldown   seconds between arm triggers (default 3.0)
          --topic      camera topic name
          --arch       model architecture (default efficientnet_b0)

  Step 2: Load class names
          classes.json  → ["doritos_chesse_supreme",
                           "red_rock_sweet_chilli", "smiths_chicken"]
          pretty_classes.json → display names for HUD

  Step 3: Select compute device
          Try CUDA first (NVIDIA GPU) → fastest
          Then MPS  (Apple Silicon)    → fast
          Then CPU  (fallback)         → slowest but always available

  Step 4: Build model architecture
          efficientnet_b0 with Linear(1280 → 3) head
          weights=None  (no pretrained weights — we load our own)

  Step 5: Load fine-tuned weights
          torch.load('best_model.pth', map_location=device)
          model.load_state_dict(state_dict)
          model.eval()  ← puts model in inference mode

  Step 6: GPU warm-up (3 dummy passes)
          Hides the JIT compilation delay on first real frame
          Without this, frame 1 would take 500ms+ instead of 20ms

  Step 7: ROS2 init + create node
          Create publisher for /arm_command
          Create subscription to camera topic
          Create background inference thread
          Background thread starts and waits for frames

  Step 8: rclpy.spin(node)
          Hands control to ROS2 event loop
          Now running — waiting for camera frames
  ─────────────────────────────────────────────────────────────────────────
```

---

## C.4 — The Threading Model

This is the most important design decision in the entire codebase. Read it carefully.

### The Problem Without Threading

```
  WITHOUT THREADING (naive approach):

  Camera callback called at 30 FPS (every 33 ms)
  │
  ├── Convert image:         2 ms
  ├── EfficientNet forward:  50 ms  ← PROBLEM: longer than 33 ms
  ├── Process result:        1 ms
  └── Display:               2 ms
      Total per callback:   55 ms

  Result: ROS2 event loop is blocked for 55 ms each frame.
  Camera fires every 33 ms → we can't keep up → FRAMES DROPPED,
  ROS2 backlog builds up, system becomes unresponsive.
```

### The Solution: Background Thread

```
  WITH THREADING (actual implementation):

  THREAD 1: ROS2 event loop (main thread)
  ─────────────────────────────────────────────────────────────────
  Camera callback called at 30 FPS (every 33 ms):
  │
  ├── Convert image (CvBridge):  0.3 ms
  ├── Push to queue (non-block): 0.01 ms  ← INSTANT, drops if busy
  ├── Read latest result:        0.01 ms  ← from shared state
  └── Draw + show overlay:       1.0 ms
      Total per callback:       ~1.5 ms   ← always under 33 ms ✓

  THREAD 2: Inference thread (daemon, runs independently)
  ─────────────────────────────────────────────────────────────────
  Loop runs independently of camera frame rate:
  │
  ├── Wait for frame (blocks on queue.get()):  waits until frame arrives
  ├── Preprocess image:                        5 ms
  ├── EfficientNet forward pass:               20-50 ms
  ├── Compute confidence + smoothing:          0.1 ms
  ├── Check cooldown + trigger arm:            0.1 ms
  └── Write result to shared state (lock):     0.01 ms
      Total per inference:                     25-55 ms (runs at its own pace)

  SHARED STATE (protected by threading.Lock):
  ─────────────────────────────────────────────────────────────────
  self._label        (string)   "Doritos Cheese Supreme"
  self._conf         (float)    0.823
  self._above_thresh (bool)     True
  self._triggered    (bool)     False

  The camera thread READS from shared state (to draw the HUD).
  The inference thread WRITES to shared state (after each inference).
  The Lock prevents them from reading/writing at the same time.
```

### The Frame Queue

```
  queue.Queue(maxsize=1)  ← holds at most ONE frame

  Scenario A: Inference is fast, camera is fast
  Camera       ──frame──►  [queue: frame]  ──frame──►  Inference
                                                        uses frame ✓

  Scenario B: Inference takes longer than one camera period
  Camera       ──frame1──►  [queue: frame1]
  Inference is still processing frame0
  Camera fires again:
  Camera       ──frame2──►  queue is FULL → frame1 DROPPED
               Now queue: [frame2]

  Inference finishes frame0, pulls frame2 (most recent) ✓

  The queue ALWAYS gives the inference thread the LATEST frame.
  It never processes a frame from 2 seconds ago.
```

> **Why maxsize=1 is correct:** The robot camera shows the current state of the world. We want inference to classify what is in front of the robot right now, not what was there 500ms ago. Dropping old frames is the right behaviour.

---

## C.5 — The Camera Callback

The camera callback runs in the main ROS2 thread. Its job is to be fast — always under 1 ms excluding display.

```python
  def _camera_cb(self, msg: Image):
      # ── Step 1: Convert ROS image to OpenCV array ────────────────────
      # msg is a ROS sensor_msgs/Image (binary data + metadata)
      # imgmsg_to_cv2 decodes it to a NumPy array in BGR colour order
      frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
      #                                       ^^^^
      #  'bgr8' = Blue-Green-Red, 8 bits per channel
      #  OpenCV uses BGR by default (not RGB like most things)

      # ── Step 2: Send frame to inference thread ───────────────────────
      try:
          self._frame_q.put_nowait(frame.copy())
          #                 ^^^^^^^^ non-blocking put
          #  .copy() is important: we do NOT want the inference thread
          #  working on the same memory we are about to modify
      except queue.Full:
          pass  # inference is busy — silently drop this frame

      # ── Step 3: Compute FPS ──────────────────────────────────────────
      self._fps_frames += 1
      elapsed = time.time() - self._fps_t0
      if elapsed >= 1.0:
          self._fps = self._fps_frames / elapsed
          self._fps_frames = 0
          self._fps_t0 = time.time()

      # ── Step 4: Read latest inference result ────────────────────────
      with self._lock:
          label        = self._label        # latest class name
          conf         = self._conf         # latest confidence
          above_thresh = self._above_thresh # was it above 0.55?
          triggered    = self._triggered    # was arm just fired?
      # The lock is held for microseconds — just reading 4 variables

      # ── Step 5: Draw HUD and display ────────────────────────────────
      disp = draw_overlay(frame.copy(), label, conf,
                          above_thresh, triggered, self._fps)
      cv2.imshow('COMP8430 - Snack Classifier', disp)
      if (cv2.waitKey(1) & 0xFF) == ord('q'):
          rclpy.shutdown()
```

---

## C.6 — The Inference Pipeline

The inference thread is where the neural network runs. It processes one frame at a time.

### Step 1: Receive Frame

```python
  frame = self._frame_q.get(timeout=0.5)
  # .get() BLOCKS until a frame is available
  # timeout=0.5: if no frame for 0.5s, raise Empty (then continue loop)
  # This allows the thread to check self._running and exit cleanly
```

### Step 2: Preprocess

```
  Raw frame from camera (NumPy array, BGR, arbitrary size)
  │
  ├── cv2.cvtColor(frame, BGR→RGB)
  │   OpenCV stores Blue-Green-Red. PIL expects Red-Green-Blue.
  │   Must convert or all colours are wrong.
  │
  ├── PIL.Image.fromarray(rgb_array)
  │   Convert NumPy array to PIL Image object
  │
  ├── ImageOps.exif_transpose(pil)
  │   Robot cameras embed rotation in EXIF metadata.
  │   OpenCV ignores it → image appears rotated.
  │   This applies the rotation before feeding to model.
  │
  ├── transforms.Resize((224, 224))
  │   EfficientNet-B0 expects exactly 224×224.
  │   Camera frames are typically 640×480 — must resize.
  │
  ├── transforms.ToTensor()
  │   PIL Image [H, W, 3] uint8  →  Tensor [3, H, W] float32
  │   Values 0-255  →  0.0-1.0
  │
  ├── transforms.Normalize([0.485, 0.456, 0.406],   ← ImageNet mean
  │                        [0.229, 0.224, 0.225])    ← ImageNet std
  │   pixel_norm = (pixel - mean) / std
  │   MUST match what was used during Phase 3 training.
  │
  └── .unsqueeze(0)  →  adds batch dimension
      Shape: [1, 3, 224, 224]
      Meaning: batch of 1, 3 colour channels, 224×224 pixels
      Move to device (.to(device))
```

> **Critical rule:** The preprocessing at deployment must be **byte-for-byte identical** to the preprocessing used during training. Any difference — wrong mean, wrong order, missing normalisation — will cause the model to see inputs it was never trained on, destroying accuracy.

### Step 3: Forward Pass

```python
  with torch.no_grad():           # disable gradient tracking (saves memory + time)
      logits = self.model(tensor) # shape: [1, 3]
      # logits are raw scores — can be any value, do NOT sum to 1
      # e.g. [2.1, -0.3, 0.5] for [Doritos, RedRock, Smiths]

      probs = F.softmax(logits, dim=1)[0].cpu().numpy()
      # softmax converts logits to probabilities that sum to 1
      # e.g. [0.72, 0.07, 0.21]
      # [0] removes batch dimension
      # .cpu().numpy() converts to NumPy array (needed for argmax)
```

### Step 4: Extract Prediction

```python
  idx     = int(probs.argmax())         # index of highest probability class
  conf    = float(probs[idx])           # that class's probability
  cls_dir = self.classes[idx]           # directory name, e.g. "doritos_chesse_supreme"
  above   = conf >= self.threshold      # is confidence ≥ 0.55?
```

---

## C.7 — The 3-Layer Robustness Guard

A single frame classification is unreliable. The system uses three layers of protection before firing the arm.

```
  LAYER 1: CONFIDENCE GATE
  ─────────────────────────────────────────────────────────────────
  if conf >= 0.55:
      accept this frame (add to smoothing buffer)
  else:
      discard this frame (model is uncertain)

  Why 0.55?
    0.33 = random chance for 3 classes (completely uncertain)
    0.55 = model is meaningfully more confident than random
    Higher threshold → fewer false triggers, but might miss some

  ─────────────────────────────────────────────────────────────────

  LAYER 2: MAJORITY VOTE (7-frame smoothing buffer)
  ─────────────────────────────────────────────────────────────────
  self._recent = deque(maxlen=7)  ← circular buffer, holds last 7 accepted frames

  Each accepted frame adds its class to the buffer:
    frame 1: doritos → buffer: [doritos]
    frame 2: doritos → buffer: [doritos, doritos]
    frame 3: smiths  → buffer: [doritos, doritos, smiths]   ← noise!
    frame 4: doritos → buffer: [doritos, doritos, smiths, doritos]
    frame 5: doritos → buffer: [doritos, doritos, smiths, doritos, doritos]
    frame 6: doritos → buffer: [doritos, doritos, smiths, doritos, doritos, doritos]
    frame 7: doritos → buffer: [doritos, doritos, smiths, doritos, doritos, doritos, doritos]

  Winner = Counter(buffer).most_common(1)[0][0]
         = "doritos_chesse_supreme"  (6 votes vs 1 for smiths)

  The single wrong frame (frame 3) is overruled by 6 correct frames. ✓

  ─────────────────────────────────────────────────────────────────

  LAYER 3: COOLDOWN TIMER
  ─────────────────────────────────────────────────────────────────
  if time.time() - self._last_action_t >= 3.0:
      fire arm ← cooldown has elapsed, safe to trigger
      self._last_action_t = time.time()  ← reset timer
  else:
      wait ← arm is still moving, do not interrupt it

  Why 3.0 seconds?
    Typical arm motion takes ~2 seconds.
    3 seconds gives comfortable margin for motion + return to ready.
    Without cooldown: arm would receive a new command every ~0.23s.
  ─────────────────────────────────────────────────────────────────

  FINAL DECISION:
    All 3 layers pass → _trigger_arm(cls_dir) → publish /arm_command
    Any layer fails  → arm stays still, HUD shows status
```

---

## C.8 — Publishing the Arm Command

When all three guard layers pass, one function is called:

```python
  def _trigger_arm(self, cls_dir: str):
      msg      = String()              # ROS2 std_msgs/String message
      msg.data = cls_dir               # the class directory name
      self.arm_pub.publish(msg)        # send to /arm_command topic

  # Example: msg.data = "doritos_chesse_supreme"
  #
  # The arm driver node (separate, not our code) subscribes to /arm_command.
  # It receives "doritos_chesse_supreme" and executes the corresponding
  # pick sequence — which position to move to, how to grip, etc.
  #
  # Why send the class name instead of just "PICK"?
  #   Different snacks may need different grip strategies.
  #   Sending the name lets the arm driver decide.
  #   Easy to extend: add new classes without changing this code.
```

> **Design rule: wheels NEVER move.** There is no `cmd_vel` publisher anywhere in this file. No `Twist` messages. No wheel control of any kind. This is intentional — the task is classification + arm trigger, not navigation.

---

## C.9 — The Live HUD Display

The HUD (heads-up display) window shows the model's state in real time, coloured by confidence level.

```
  ┌────────────────────────────────────────────────────────────────────┐
  │  ████████████████████████████  BLACK BANNER  ██████████████████████│
  │                                                                    │
  │   Doritos Cheese Supreme   82.3%          ← GREEN text             │
  │   TRIGGER  →  move_arm                    ← GREEN text             │
  │                                                                    │
  │   [live camera image below the banner]                             │
  │                                                                    │
  │                                                  FPS: 28.3         │
  └────────────────────────────────────────────────────────────────────┘

  COLOUR MEANINGS:
  ──────────────────────────────────────────────────────────────────────
  GREEN   = Confident detection (conf ≥ 0.55)
            "TRIGGER → move_arm"     arm just fired this frame
            "waiting... (cooldown)"  arm on 3-second cooldown

  YELLOW  = Confident but cooldown active
            "waiting... (cooldown)"  arm motion in progress, wait

  ORANGE  = Low confidence (conf < 0.55)
            "unknown (smiths_chicken? 42%)"  model is unsure
            "STAYING STILL"                  nothing happens
  ──────────────────────────────────────────────────────────────────────
```

The code that draws this:

```python
  def draw_overlay(frame, label, conf, above_thresh, triggered, fps):
      h, w = frame.shape[:2]
      cv2.rectangle(frame, (0, 0), (w, 95), (0, 0, 0), -1)  # black banner

      if not above_thresh:                              # LOW CONFIDENCE
          cv2.putText(frame, f'unknown  ({label}? {conf*100:.1f}%)',
                      (10, 38), FONT, 0.85, ORANGE, 2)
          cv2.putText(frame, 'STAYING STILL',
                      (10, 78), FONT, 0.85, ORANGE, 2)
      else:                                             # CONFIDENT
          cv2.putText(frame, f'{label}   {conf*100:.1f}%',
                      (10, 38), FONT, 0.85, GREEN, 2)
          if triggered:
              cv2.putText(frame, 'TRIGGER  →  move_arm',
                          (10, 78), FONT, 0.85, GREEN, 2)
          else:
              cv2.putText(frame, 'waiting...  (cooldown)',
                          (10, 78), FONT, 0.85, YELLOW, 2)

      cv2.putText(frame, f'FPS: {fps:.1f}',
                  (10, h - 10), FONT, 0.55, (100, 255, 100), 1)
      return frame
```

---

## C.10 — Shutdown

```python
  # Triggered by Ctrl+C
  finally:
      cv2.destroyAllWindows()       # close HUD window
      node.destroy_node()           # signals _running=False to inference thread
      rclpy.shutdown()              # shut down ROS2

  # In destroy_node():
  def destroy_node(self):
      self._running = False         # tells inference loop to exit
      self._infer_thread.join(timeout=2.0)  # wait up to 2s for clean exit
      super().destroy_node()
```

---

# PART D — RUNNING ON THE ROBOT

> **Learning goal:** Know exactly what commands to run and what to expect.

---

## D.1 — Files You Need

Copy these four files to the robot (into the `snack_classifier` package directory):

```
  best_model.pth          Phase 3 fine-tuned weights (~16 MB)
                          Renamed from effnet_b0_p3_stratA_best.pth

  classes.json            ["doritos_chesse_supreme",
                           "red_rock_sweet_chilli",
                           "smiths_chicken"]

  pretty_classes.json     {"doritos_chesse_supreme": "Doritos Cheese Supreme",
                           "red_rock_sweet_chilli":  "Red Rock Sweet Chilli",
                           "smiths_chicken":         "Smiths Chicken"}

  classifier_node.py      The deployment node (already in the ROS2 package)
```

---

## D.2 — Build and Launch

Open **two terminal windows**. Do this in order:

```
  TERMINAL 1: Build the ROS2 package
  ─────────────────────────────────────────────────────────────────────
  cd ~/comp8430_project/robot
  colcon build
  source install/setup.zsh

  What each command does:
    colcon build     → compiles the ROS2 package (sets up entry points)
    source install/  → makes 'ros2 run snack_classifier ...' available
  ─────────────────────────────────────────────────────────────────────

  TERMINAL 2: Launch the robot bringup (if not already running)
  ─────────────────────────────────────────────────────────────────────
  ros2 launch bringup bringup.launch.py
    → starts camera driver, arm driver, and other robot nodes
    → wait until you see camera topic publishing
  ─────────────────────────────────────────────────────────────────────

  TERMINAL 1: Run the classifier node
  ─────────────────────────────────────────────────────────────────────
  ros2 run snack_classifier classifier \
      --model best_model.pth \
      --threshold 0.55 \
      --cooldown 3.0

  Optional flags:
    --threshold 0.70   → stricter (fewer false positives)
    --cooldown 5.0     → longer wait between arm triggers
    --topic /my_cam    → use different camera topic
  ─────────────────────────────────────────────────────────────────────

  To stop: Ctrl+C in Terminal 1
```

---

## D.3 — Reading the Terminal Output

On startup you will see:

```
  pretty labels loaded from pretty_classes.json
  classes (3): ['doritos_chesse_supreme', 'red_rock_sweet_chilli', 'smiths_chicken']
  device: cuda                        ← or mps / cpu
  model ready (efficientnet_b0, 3 classes) ✓
  running — wheels never move. arm triggers on snack detection only.
  [INFO] SnackClassifierNode ready | 3 classes | threshold=0.55 | cooldown=3.0s
```

During normal operation:

```
  [INFO] Doritos Cheese Supreme=82.3% | Smiths Chicken=11.1% | Red Rock=6.6%
  [INFO] Doritos Cheese Supreme=87.1% | Smiths Chicken=8.2%  | Red Rock=4.7%
  [INFO] TRIGGER → move_arm | Doritos Cheese Supreme=91.5% | ...
  [INFO] Doritos Cheese Supreme=88.0% | Smiths Chicken=9.1%  | ...
```

The top-3 probabilities for every frame are logged. The `TRIGGER` line appears when the arm command is published.

---

## D.4 — Common Issues

```
  PROBLEM: "model not found: best_model.pth"
  SOLUTION: Ensure best_model.pth is in the current working directory
            OR use full path: --model /path/to/best_model.pth

  PROBLEM: cv2.imshow fails / display not found
  SOLUTION: Set DISPLAY env var: export DISPLAY=:0
            OR run with X forwarding: ssh -X robot@...

  PROBLEM: Very low FPS (< 5)
  SOLUTION: GPU not available — check torch.cuda.is_available()
            CPU inference is slower but still functional

  PROBLEM: Arm never triggers
  SOLUTION: Check threshold — try lowering to 0.45
            Ensure snack bag is clearly visible in frame
            Check /arm_command is being received: ros2 topic echo /arm_command

  PROBLEM: UnicodeDecodeError on classes.json
  SOLUTION: Ensure file is UTF-8 encoded (no BOM)
```

---

# PART E — DESIGN DECISIONS EXPLAINED

> **Learning goal:** Understand WHY each parameter and architectural decision was made.

---

## E.1 — Why a Background Thread?

EfficientNet takes 20–50 ms per inference. The camera publishes at 30 FPS (every 33 ms). Without a background thread, the camera callback would block for 50 ms — longer than the 33 ms camera period. This causes ROS2 frame drops and system lag.

With a background thread: the camera callback returns in under 2 ms every time. The inference thread takes as long as it needs. The two never block each other.

---

## E.2 — Why Confidence Threshold 0.55?

```
  0.33 = theoretical minimum (3 classes, uniform distribution)
         "model has no idea" — every class equally likely

  0.55 = chosen threshold
         "model leans toward one class" — 55% vs 22.5% and 22.5%
         Meaningfully above chance, not too strict

  0.70 = alternative for stricter setups
         "model is fairly sure"
         Fewer triggers but higher precision per trigger
```

The 13.33% error rate in testing is at single-frame level. At threshold 0.55, confident-but-wrong predictions still exist. The majority vote in Layer 2 handles this — a single wrong confident prediction is outvoted by 6 correct ones.

---

## E.3 — Why 7 Frames for Majority Vote?

```
  At 30 FPS, 7 frames spans ~0.23 seconds of video.

  Fewer frames (e.g. 3):
    Faster response but more vulnerable to noise.
    3 wrong frames in a row would trigger.

  More frames (e.g. 15):
    Very robust but slow response (~0.5 seconds of delay).
    Too sluggish for a snappy demo.

  7 frames:
    Responsive (~0.23 s)
    Robust (outlier frames are easily outvoted)
    Good balance for demo conditions
```

---

## E.4 — Why 3-Second Cooldown?

The physical arm takes roughly 2 seconds to complete a pick-and-place motion and return to the ready position. Without cooldown, the classifier would publish a new arm command every 0.23 seconds (one per majority vote cycle). The arm driver would receive a queue of commands it cannot execute — chaotic behaviour.

The 3-second cooldown ensures:
1. One command at a time
2. Time for arm motion (2 s) + safe return margin (1 s)

---

## E.5 — Why No cmd_vel?

`cmd_vel` is the ROS2 topic for wheel velocity (`geometry_msgs/Twist`). Publishing to it moves the robot.

The classification task does not require the robot to move. The snack bag is already placed in front of it. Driving the robot would:
- Move it away from the snack
- Change the viewing angle mid-classification
- Create safety hazards

**There is no `cmd_vel` publisher anywhere in `classifier_node.py`.** Not just "we don't publish to it" — the code has no publisher for it at all.

---

## E.6 — Why EXIF Transpose?

Cameras store rotation information in EXIF metadata (a small data block embedded in the image file). Some robot cameras rotate the image 90° or 180° at capture time and store the "fix" in EXIF.

OpenCV's `imgmsg_to_cv2` ignores EXIF metadata. So what you get from CvBridge is the raw rotated pixels.

`ImageOps.exif_transpose(pil)` reads the EXIF rotation tag and applies the corresponding rotation to the pixel data. Without this, the model sees a sideways image — accuracy drops significantly because the model was trained on correctly-oriented images.

---

## E.7 — Why ImageNet Normalisation?

EfficientNet was originally pre-trained on **ImageNet** — a dataset of 1.28 million images with known statistics:

```
  mean = [0.485, 0.456, 0.406]   ← average pixel value per channel (R, G, B)
  std  = [0.229, 0.224, 0.225]   ← standard deviation per channel

  normalised_pixel = (raw_pixel_0_to_1 - mean) / std
```

The backbone weights were tuned expecting inputs in this normalised range. Phase 3 fine-tuning also used these same statistics. Deployment MUST use them too.

> **Rule:** If training used normalisation X, deployment must use identical normalisation X. Any deviation and the model sees inputs it was never trained on.

---

# PART F — COMPLETE CODE WALKTHROUGH

> **Learning goal:** Read through every section of the code with explanations. Use this as a reference when working with the code.

---

## F.1 — Constants

```python
  IMG_SIZE      = 224                      # EfficientNet-B0 input size
  IMAGENET_MEAN = [0.485, 0.456, 0.406]   # must match training
  IMAGENET_STD  = [0.229, 0.224, 0.225]   # must match training
  ARM_TOPIC     = '/arm_command'           # ROS2 topic name for arm
  SMOOTH_FRAMES = 7                        # majority-vote window size
```

---

## F.2 — build_model() and load_weights()

```python
  def build_model(num_classes: int, arch: str = 'efficientnet_b0') -> nn.Module:
      """
      Builds the model architecture — weights=None because we load our own.
      Must match the architecture used during Phase 3 training.
      """
      m = models.efficientnet_b0(weights=None)
      m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
      #                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      #  m.classifier[1].in_features = 1280 for EfficientNet-B0
      #  num_classes = 3 for Phase 3
      #  This creates a fresh Linear(1280, 3) layer
      return m


  def load_weights(model: nn.Module, path: str, device) -> nn.Module:
      """
      Loads Phase 3 fine-tuned weights into the model.
      Handles different checkpoint formats from training.
      """
      sd = torch.load(path, map_location=device, weights_only=False)
      #                       ^^^^^^^^^^^^^^^ loads on correct device
      #                                       (avoids CUDA memory errors)

      if isinstance(sd, dict):
          # Some training scripts save a checkpoint dict with extra metadata.
          # Extract just the model weights if wrapped in a dict.
          sd = sd.get('model_state_dict', sd.get('state_dict', sd))

      model.load_state_dict(sd)
      return model.to(device).eval()
      #                       ^^^^ switches to inference mode:
      #   - Dropout layers become identity (no random dropping)
      #   - BatchNorm uses running mean/var instead of batch stats
```

---

## F.3 — preprocess()

```python
  TFM = transforms.Compose([
      transforms.Resize((224, 224)),       # resize to model input size
      transforms.ToTensor(),               # PIL [H,W,3] → Tensor [3,H,W] in 0-1
      transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),  # normalise
  ])
  # TFM is created ONCE at module load time (not per frame) — efficient

  def preprocess(frame_bgr: np.ndarray, device) -> torch.Tensor:
      pil = PILImage.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
      #                                     ^^^^^^^^^^^^^^^^^^^^^^^^^^
      #  Convert BGR (OpenCV) to RGB (PIL/PyTorch expects)
      pil = ImageOps.exif_transpose(pil)   # fix rotation metadata
      return TFM(pil).unsqueeze(0).to(device)
      #              ^^^^^^^^^^^
      #  unsqueeze(0) adds batch dimension: [3,224,224] → [1,3,224,224]
```

---

## F.4 — SnackClassifierNode.__init__()

```python
  class SnackClassifierNode(Node):
      def __init__(self, model, classes, pretty, threshold, cooldown,
                   image_topic, device):
          super().__init__('snack_classifier')  # register node name with ROS2

          # Store configuration
          self.model     = model
          self.threshold = threshold
          self.cooldown  = cooldown
          self.device    = device

          # ── Shared state between inference thread and camera callback
          self._lock         = threading.Lock()   # protects the 4 vars below
          self._label        = 'unknown'
          self._conf         = 0.0
          self._above_thresh = False
          self._triggered    = False

          # ── Inter-thread communication
          self._frame_q = queue.Queue(maxsize=1)  # latest frame only
          self._recent  = deque(maxlen=SMOOTH_FRAMES)  # 7-frame vote buffer
          self._last_action_t = 0.0               # cooldown timestamp

          # ── ROS2 publisher (ONE publisher, arm command only)
          self.arm_pub = self.create_publisher(String, ARM_TOPIC, 10)
          #                                           ^^^^^^^^^^^
          #  Queue depth=10: holds up to 10 messages if subscriber is slow

          # ── ROS2 subscriber (ONE subscription, camera only)
          self.create_subscription(Image, image_topic, self._camera_cb, 1)
          #                                                              ^
          #  Queue depth=1: always process most recent camera message

          # ── Start background inference thread
          self._running      = True
          self._infer_thread = threading.Thread(
              target=self._inference_loop, daemon=True
          )
          #  daemon=True: thread is killed when main program exits
          #  (no need to manually stop it on Ctrl+C)
          self._infer_thread.start()
```

---

## F.5 — _inference_loop()

```python
  def _inference_loop(self):
      while self._running:
          # Block until a frame arrives (or timeout to check _running)
          try:
              frame = self._frame_q.get(timeout=0.5)
          except queue.Empty:
              continue  # no frame yet, loop back and check _running

          # ── Forward pass
          with torch.no_grad():           # no gradient computation needed
              probs = F.softmax(
                  self.model(preprocess(frame, self.device)), dim=1
              )[0].cpu().numpy()

          idx     = int(probs.argmax())   # index of top class
          conf    = float(probs[idx])     # confidence of top class
          cls_dir = self.classes[idx]     # class directory name
          above   = conf >= self.threshold

          # ── Layer 2: Majority vote
          if above:
              self._recent.append(cls_dir)  # only add confident predictions
          shown_dir = (
              Counter(self._recent).most_common(1)[0][0]
              if self._recent else 'other'
          )

          # ── Layer 3: Cooldown + arm trigger
          triggered = False
          if above:
              triggered = self._do_action(shown_dir)

          # ── Update shared state (camera callback reads this for HUD)
          with self._lock:
              self._label        = self.pretty.get(shown_dir, shown_dir)
              self._conf         = conf
              self._above_thresh = above
              self._triggered    = triggered
```

---

## F.6 — _do_action() and _trigger_arm()

```python
  def _do_action(self, cls_dir: str) -> bool:
      """Layer 3: cooldown check. Returns True if arm was triggered."""
      if cls_dir == 'other':
          return False                  # nothing to do
      if time.time() - self._last_action_t < self.cooldown:
          return False                  # still cooling down
      self._last_action_t = time.time() # reset cooldown timer
      self._trigger_arm(cls_dir)        # fire arm
      return True


  def _trigger_arm(self, cls_dir: str):
      """Publish class name to /arm_command. Arm driver handles the rest."""
      msg      = String()
      msg.data = cls_dir               # "doritos_chesse_supreme"
      self.arm_pub.publish(msg)
      self.get_logger().info(f'[ARM] {cls_dir} → {ARM_TOPIC}')
```

---

## F.7 — main() Structure

```python
  def main(args=None):
      # 1. Parse CLI args (model path, threshold, cooldown, etc.)
      # 2. Validate files exist
      # 3. Load class names from JSON
      # 4. Select device: CUDA → MPS → CPU
      # 5. Build model + load weights + model.eval()
      # 6. GPU warm-up: 3 dummy forward passes
      #    (prevents 500ms+ delay on first real frame)
      # 7. rclpy.init()
      # 8. Create SnackClassifierNode
      #    (launches inference thread internally)
      # 9. rclpy.spin(node)
      #    (runs until Ctrl+C — calls _camera_cb every frame)
      # 10. Cleanup: destroyAllWindows, destroy_node, rclpy.shutdown
```

---

# QUICK REFERENCE

## Parameters

```
  PARAMETER           VALUE       MEANING
  ──────────────────────────────────────────────────────────────────────
  Input size          224 x 224   EfficientNet-B0 standard input
  Normalisation       ImageNet    mean=[.485,.456,.406] std=[.229,.224,.225]
  Classes             3           Doritos / Red Rock / Smiths
  Train split         70%=108     Phase 3 training images
  Val split           15%=23      Checkpoint selection
  Test split          15%=23      Final honest evaluation
  Fine-tune epochs    20          Converges fast with frozen backbone
  Strategy A          28.7%       Last 2 blocks, lr=5e-6 — conservative
  Strategy B          92.4%       Last 4 blocks, lr=1e-5 — aggressive
  Robot test acc      86.67%      Honest on held-out test set
  Studio acc          96.75-97.4% Phase 2 knowledge preserved
  Confidence gate     0.55        Layer 1 — above random for 3 classes
  Smoothing window    7 frames    Layer 2 — ~0.23s at 30 FPS
  Cooldown            3.0 s       Layer 3 — arm motion time
  Arm topic           /arm_command    std_msgs/String
  Camera topic        /depth_cam/rgb/image_raw    sensor_msgs/Image
  Weights file        ~16 MB      best_model.pth
```

## Key Files

```
  classifier_node.py          ROS2 deployment node (426 lines)
  best_model.pth              Phase 3 fine-tuned weights (~16 MB)
  classes.json                ["doritos_chesse_supreme", ...]
  pretty_classes.json         {"doritos_chesse_supreme": "Doritos...", ...}
  setup.py                    entry_point: 'classifier' = classifier_node:main
  package.xml                 ROS2 deps: rclpy, sensor_msgs, std_msgs, cv_bridge
```

## Build and Run

```
  cd ~/comp8430_project/robot
  colcon build
  source install/setup.zsh
  ros2 run snack_classifier classifier --model best_model.pth
```

## The 3 Guards

```
  Guard 1 (Confidence):  conf >= 0.55           reject uncertain frames
  Guard 2 (Smoothing):   7-frame majority vote  reject one-off errors
  Guard 3 (Cooldown):    3.0s timer             prevent rapid re-triggering
  All 3 pass → publish to /arm_command
```

---

*COMP8430 Major Project — Phase 3 & Deployment Study Guide*
