"""
Export a YOLOv8 or EfficientNet model to ONNX.
Run this on your laptop (requires ultralytics / torch), NOT on the robot.

Usage:
    # YOLOv8 classification model
    python3 export_onnx.py --model best_model.pt

    # EfficientNet-B0 .pth (needs --arch and --classes flags)
    python3 export_onnx.py --model best_model.pth --arch efficientnet_b0 --classes classes.json

Output:
    best_model.onnx  (same folder as input model)
    Copy this file to the robot, then run classifier_node_onnx.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def export_yolo(model_path: str, imgsz: int):
    from ultralytics import YOLO
    model  = YOLO(model_path)
    output = model.export(format='onnx', imgsz=imgsz, simplify=True)
    print(f'YOLO ONNX saved → {output}')
    print('Use classifier_node_onnx.py WITHOUT --logits flag.')


def export_effnet(model_path: str, classes_path: str, arch: str, imgsz: int):
    import torch
    import torch.nn as nn
    from torchvision import models

    classes = json.load(open(classes_path))
    n = len(classes)

    if arch == 'resnet50':
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n)
    else:
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)

    sd = torch.load(model_path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict):
        sd = sd.get('model_state_dict', sd.get('state_dict', sd))
    m.load_state_dict(sd)
    m.eval()

    dummy  = torch.zeros(1, 3, imgsz, imgsz)
    output = Path(model_path).with_suffix('.onnx')
    torch.onnx.export(
        m, dummy, str(output),
        input_names=['images'], output_names=['output'],
        dynamic_axes={'images': {0: 'batch'}, 'output': {0: 'batch'}},
        opset_version=17,
    )
    print(f'EfficientNet ONNX saved → {output}')
    print('Use classifier_node_onnx.py WITH --logits flag.')


def main():
    ap = argparse.ArgumentParser(description='Export model to ONNX for robot deployment')
    ap.add_argument('--model',   required=True, help='.pt (YOLO) or .pth (EfficientNet) model file')
    ap.add_argument('--arch',    default='efficientnet_b0',
                    choices=['efficientnet_b0', 'resnet50'],
                    help='Architecture — only used for .pth EfficientNet models')
    ap.add_argument('--classes', default='robot/src/snack_classifier/snack_classifier/classes.json',
                    help='classes.json path — only used for .pth EfficientNet models')
    ap.add_argument('--imgsz',   type=int, default=224, help='Input image size (default: 224)')
    args = ap.parse_args()

    if not Path(args.model).exists():
        print(f'[ERROR] model not found: {args.model}')
        sys.exit(1)

    suffix = Path(args.model).suffix.lower()

    if suffix == '.pt':
        export_yolo(args.model, args.imgsz)
    elif suffix == '.pth':
        if not Path(args.classes).exists():
            print(f'[ERROR] classes.json not found: {args.classes}')
            sys.exit(1)
        export_effnet(args.model, args.classes, args.arch, args.imgsz)
    else:
        print(f'[ERROR] unknown model extension "{suffix}" — expected .pt or .pth')
        sys.exit(1)


if __name__ == '__main__':
    main()
