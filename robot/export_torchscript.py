"""
Export a YOLOv8 classification .pt to a TorchScript traced model.
Run this on your LAPTOP (requires ultralytics + torch).
The output can be loaded on the robot with torch.jit.load — no ultralytics needed.

Usage:
    python3 export_torchscript.py --model yolov8s_3cls_stratB_best.pt

Output:
    yolov8s_3cls_stratB_best_traced.pt   (same folder as input)
    Copy this file to the robot, then run classifier_node.py with --model <file>
"""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description='Trace YOLOv8-cls → TorchScript for robot deployment')
    ap.add_argument('--model', required=True, help='YOLOv8 classification .pt file')
    ap.add_argument('--imgsz', type=int, default=224, help='Input image size (default: 224)')
    args = ap.parse_args()

    if not Path(args.model).exists():
        print(f'[ERROR] model not found: {args.model}')
        raise SystemExit(1)

    print(f'Loading {args.model} ...')
    yolo  = YOLO(args.model)
    inner = yolo.model       # bare nn.Module inside the YOLO wrapper
    inner.eval()

    dummy  = torch.zeros(1, 3, args.imgsz, args.imgsz)
    with torch.no_grad():
        traced = torch.jit.trace(inner, dummy)

    out = Path(args.model).with_name(Path(args.model).stem + '_traced.pt')
    traced.save(str(out))
    print(f'TorchScript saved → {out}')
    print(f'Copy to robot, then:')
    print(f'  python3 classifier_node.py --model {out.name}')


if __name__ == '__main__':
    main()
