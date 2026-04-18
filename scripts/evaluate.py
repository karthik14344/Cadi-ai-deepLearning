"""
Evaluation Script — CADI-AI
Computes: mAP50, mAP50-95, mAR, Precision, Recall, F1, IoU
Generates: PR curves, confusion matrix, comparison table
"""

import os
import json
import glob
import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import torch
from ultralytics import YOLO

CLASS_NAMES = ['abiotic', 'insect', 'disease']
COLORS      = ['#2196F3', '#FF9800', '#F44336']


# ──────────────────────────────────────────────────────
#  1. Run validation and extract raw metrics
# ──────────────────────────────────────────────────────
def evaluate_model(model_path: str, data_yaml: str, device: str = 'cuda',
                   conf: float = 0.25, iou: float = 0.45,
                   split: str = 'test'):
    """Run YOLO val and return metrics dict."""
    print(f"\n[~] Evaluating: {model_path}")
    model   = YOLO(model_path)
    metrics = model.val(
        data    = data_yaml,
        split   = split,
        conf    = conf,
        iou     = iou,
        device  = device,
        verbose = False,
    )
    # Pull out scalar results
    mp, mr, map50, map50_95 = (
        float(metrics.box.mp),
        float(metrics.box.mr),
        float(metrics.box.map50),
        float(metrics.box.map),
    )
    # Per-class precision, recall, F1, AP50
    ap_per_class = metrics.box.ap50          # shape (nc,)
    p_per_class  = metrics.box.p             # shape (nc,)
    r_per_class  = metrics.box.r             # shape (nc,)
    f1_per_class = metrics.box.f1            # shape (nc,)

    result = {
        'model_path'   : model_path,
        'mAP50'        : map50,
        'mAP50-95'     : map50_95,
        'mAP (mean)'   : (map50 + map50_95) / 2,
        'Precision'    : mp,
        'Recall'       : mr,
        'F1'           : 2 * mp * mr / (mp + mr + 1e-9),
        'per_class'    : {
            name: {
                'AP50'     : float(ap_per_class[i]) if i < len(ap_per_class) else 0,
                'Precision': float(p_per_class[i])  if i < len(p_per_class)  else 0,
                'Recall'   : float(r_per_class[i])  if i < len(r_per_class)  else 0,
                'F1'       : float(f1_per_class[i]) if i < len(f1_per_class) else 0,
            }
            for i, name in enumerate(CLASS_NAMES)
        }
    }
    return result, metrics, model


# ──────────────────────────────────────────────────────
#  2. PR Curves
# ──────────────────────────────────────────────────────
def plot_pr_curves(metrics_baseline, metrics_modified, save_dir):
    """Plot per-class PR curves for both models on one figure."""
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, (name, color) in enumerate(zip(CLASS_NAMES, COLORS)):
        ax = axes[idx]

        for label, metrics_obj, ls in [
            ('Baseline (YOLOv8n)',  metrics_baseline, '--'),
            ('Modified (YOLOv8s+)', metrics_modified,  '-'),
        ]:
            try:
                # ultralytics stores curves in metrics_obj.curves_results
                # precision_recall_curve(class_idx)
                p_curve = metrics_obj.box.p_curve   # (nc, 1000)
                r_curve = metrics_obj.box.r_curve   # (nc, 1000) -- recall at each conf
                if idx < p_curve.shape[0]:
                    r_vals = r_curve[idx]
                    p_vals = p_curve[idx]
                    # Sort by recall for clean curve
                    order  = np.argsort(r_vals)
                    ax.plot(r_vals[order], p_vals[order], ls=ls,
                            label=label, linewidth=1.8)
            except Exception:
                pass   # curves may not be available in all ultralytics versions

        ax.set_title(f'{name}', fontsize=11)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Precision-Recall Curves — Baseline vs Modified', fontsize=13)
    plt.tight_layout()
    path = os.path.join(save_dir, 'pr_curves.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[+] PR curves saved → {path}")


# ──────────────────────────────────────────────────────
#  3. Metric bar comparison
# ──────────────────────────────────────────────────────
def plot_metric_comparison(res_baseline, res_modified, save_dir):
    """Bar chart comparing key metrics."""
    os.makedirs(save_dir, exist_ok=True)

    keys   = ['mAP50', 'mAP50-95', 'Precision', 'Recall', 'F1']
    b_vals = [res_baseline[k] for k in keys]
    m_vals = [res_modified[k]  for k in keys]

    x   = np.arange(len(keys))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    bars_b = ax.bar(x - w/2, b_vals, w, label='Baseline (YOLOv8n)',
                    color='#607D8B', edgecolor='white')
    bars_m = ax.bar(x + w/2, m_vals, w, label='Modified (YOLOv8s+SPD-Conv+EMA+BiFPN)',
                    color='#4CAF50', edgecolor='white')

    for bar in bars_b:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    for bar in bars_m:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(keys, fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score')
    ax.set_title('Baseline vs Modified — Overall Metrics', fontsize=12)
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'metric_comparison.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[+] Metric comparison saved → {path}")


# ──────────────────────────────────────────────────────
#  4. Per-class F1 comparison
# ──────────────────────────────────────────────────────
def plot_per_class_f1(res_baseline, res_modified, save_dir):
    """Grouped bar chart of per-class F1."""
    os.makedirs(save_dir, exist_ok=True)
    b_f1 = [res_baseline['per_class'][c]['F1'] for c in CLASS_NAMES]
    m_f1 = [res_modified['per_class'][c]['F1']  for c in CLASS_NAMES]

    x = np.arange(len(CLASS_NAMES))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w/2, b_f1, w, label='Baseline', color='#607D8B', edgecolor='white')
    ax.bar(x + w/2, m_f1, w, label='Modified',  color='#4CAF50', edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('F1 Score')
    ax.set_title('Per-Class F1: Baseline vs Modified')
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'per_class_f1.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[+] Per-class F1 saved → {path}")


# ──────────────────────────────────────────────────────
#  5. Comparison table (CSV + pretty print)
# ──────────────────────────────────────────────────────
def build_comparison_table(res_baseline, res_modified, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    rows = []

    # Overall
    for label, res in [('YOLOv8n (Baseline)', res_baseline),
                        ('YOLOv8s+SPD-Conv+EMA+BiFPN (Ours)', res_modified)]:
        row = {'Model': label}
        for k in ['mAP50', 'mAP50-95', 'Precision', 'Recall', 'F1']:
            row[k] = f"{res[k]:.4f}"
        rows.append(row)

    df_overall = pd.DataFrame(rows)
    path_overall = os.path.join(save_dir, 'comparison_overall.csv')
    df_overall.to_csv(path_overall, index=False)
    print(f"\n[+] Overall comparison table saved → {path_overall}")
    print(df_overall.to_string(index=False))

    # Per-class
    rows_cls = []
    for cls in CLASS_NAMES:
        for label, res in [('Baseline', res_baseline), ('Modified', res_modified)]:
            pc = res['per_class'][cls]
            rows_cls.append({
                'Class': cls, 'Model': label,
                'AP50'      : f"{pc['AP50']:.4f}",
                'Precision' : f"{pc['Precision']:.4f}",
                'Recall'    : f"{pc['Recall']:.4f}",
                'F1'        : f"{pc['F1']:.4f}",
            })

    df_cls = pd.DataFrame(rows_cls)
    path_cls = os.path.join(save_dir, 'comparison_per_class.csv')
    df_cls.to_csv(path_cls, index=False)
    print(f"\n[+] Per-class table saved → {path_cls}")
    print(df_cls.to_string(index=False))

    return df_overall, df_cls


# ──────────────────────────────────────────────────────
#  6. IoU analysis on test set
# ──────────────────────────────────────────────────────
def compute_iou(box1, box2):
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    xi1 = max(box1[0], box2[0])
    yi1 = max(box1[1], box2[1])
    xi2 = min(box1[2], box2[2])
    yi2 = min(box1[3], box2[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    a1    = (box1[2]-box1[0]) * (box1[3]-box1[1])
    a2    = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union = a1 + a2 - inter
    return inter / (union + 1e-6)


def iou_analysis(model_path, test_img_dir, test_lbl_dir, device, save_dir, n=50):
    """Sample IoU distribution between predictions and ground truth."""
    model = YOLO(model_path)
    imgs  = glob.glob(os.path.join(test_img_dir, '*.*'))[:n]
    ious  = []

    for img_p in imgs:
        stem  = Path(img_p).stem
        lbl_p = os.path.join(test_lbl_dir, stem + '.txt')
        if not os.path.exists(lbl_p):
            continue
        img = cv2.imread(img_p)
        if img is None:
            continue
        ih, iw = img.shape[:2]

        # GT boxes
        gt_boxes = []
        with open(lbl_p) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    _, cx, cy, bw, bh = map(float, parts)
                    x1 = (cx - bw/2) * iw;  y1 = (cy - bh/2) * ih
                    x2 = (cx + bw/2) * iw;  y2 = (cy + bh/2) * ih
                    gt_boxes.append([x1, y1, x2, y2])

        # Predictions
        res = model.predict(img_p, conf=0.25, device=device, verbose=False)
        pred_boxes = res[0].boxes.xyxy.cpu().numpy() if res[0].boxes else []

        # Match predictions to GT greedily
        for pred in pred_boxes:
            if gt_boxes:
                best = max(compute_iou(pred, gt) for gt in gt_boxes)
                ious.append(best)

    if ious:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(ious, bins=30, color='#4CAF50', edgecolor='white')
        ax.axvline(np.mean(ious), color='red', linestyle='--',
                   label=f'Mean IoU = {np.mean(ious):.3f}')
        ax.set_xlabel('IoU')
        ax.set_ylabel('Count')
        ax.set_title('IoU Distribution (Modified Model — Test Set)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        path = os.path.join(save_dir, 'iou_distribution.png')
        plt.tight_layout()
        plt.savefig(path, dpi=120, bbox_inches='tight')
        plt.close()
        print(f"[+] IoU distribution saved → {path}")
        print(f"    Mean IoU: {np.mean(ious):.4f}  |  Median: {np.median(ious):.4f}")


# ──────────────────────────────────────────────────────
#  7. Entry point
# ──────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline',  default='saved_models/baseline_yolov8n.pt')
    parser.add_argument('--modified',  default='saved_models/modified_yolov8s_spd_ema_bifpn.pt')
    parser.add_argument('--data',      default='configs/cadi.yaml')
    parser.add_argument('--data_root', default='data')
    parser.add_argument('--save_dir',  default='results/plots')
    parser.add_argument('--device',    default='cuda')
    args = parser.parse_args()

    # Evaluate both
    res_b, metrics_b, _ = evaluate_model(args.baseline, args.data, args.device)
    res_m, metrics_m, _ = evaluate_model(args.modified, args.data, args.device)

    # Plots
    plot_pr_curves(metrics_b, metrics_m, args.save_dir)
    plot_metric_comparison(res_b, res_m, args.save_dir)
    plot_per_class_f1(res_b, res_m, args.save_dir)

    # Tables
    build_comparison_table(res_b, res_m, args.save_dir)

    # IoU analysis on modified model
    test_img = os.path.join(args.data_root, 'test', 'test', 'images')
    test_lbl = os.path.join(args.data_root, 'test', 'test', 'labels')
    if os.path.exists(test_img):
        iou_analysis(args.modified, test_img, test_lbl,
                     args.device, args.save_dir)

    print("\n[✓] Evaluation complete.")
