"""
Inference Script — CADI-AI
Run trained model on single image / folder / webcam
"""

import os
import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO

CLASS_NAMES  = ['abiotic', 'insect', 'disease']
CLASS_COLORS = [(33, 150, 243), (255, 152, 0), (244, 67, 54)]   # BGR


def predict(model_path: str, source: str, device: str = 'cuda',
            conf: float = 0.25, iou: float = 0.45,
            save_dir: str = 'results/predictions'):
    """
    Run inference and save annotated images.
    source : path to image / folder / video
    """
    os.makedirs(save_dir, exist_ok=True)
    model = YOLO(model_path)

    results = model.predict(
        source  = source,
        conf    = conf,
        iou     = iou,
        device  = device,
        verbose = True,
    )

    for r in results:
        # Annotated image from ultralytics
        annotated = r.plot()   # numpy BGR

        # Save
        src_name = Path(r.path).stem if hasattr(r, 'path') else 'result'
        out_path = os.path.join(save_dir, f'{src_name}_pred.jpg')
        cv2.imwrite(out_path, annotated)
        print(f"[+] Saved → {out_path}")

        # Print detections
        if r.boxes is not None and len(r.boxes):
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf_v = float(box.conf[0])
                xyxy   = box.xyxy[0].cpu().numpy().astype(int)
                name   = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
                print(f"   {name:<10} conf={conf_v:.3f}  box={xyxy}")
        else:
            print("   No detections.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',  default='saved_models/modified_yolov8s_cbam.pt')
    parser.add_argument('--source', required=True,
                        help='Image path / folder / 0 for webcam')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--conf',   type=float, default=0.25)
    parser.add_argument('--iou',    type=float, default=0.45)
    parser.add_argument('--save_dir', default='results/predictions')
    args = parser.parse_args()

    predict(args.model, args.source, args.device,
            args.conf, args.iou, args.save_dir)
