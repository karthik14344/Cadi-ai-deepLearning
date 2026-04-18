"""
run_all.py — One-shot pipeline for CADI-AI assignment
Steps:
  1. Explore dataset
  2. Train baseline (YOLOv8n)
  3. Train modified (YOLOv8s + CBAM)
  4. Evaluate both & generate all plots/tables
  5. Draw architecture diagram
"""

import os
import sys
import argparse

# Ensure project root is on path
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',    default='data',
                        help='Root of CADI-AI dataset')
    parser.add_argument('--steps',   default='all',
                        help='Comma-separated steps: explore,train,evaluate,diagram')
    parser.add_argument('--device',  default='cuda')
    args = parser.parse_args()

    steps = [s.strip() for s in args.steps.split(',')]
    run_all = 'all' in steps

    os.makedirs('results/plots', exist_ok=True)
    os.makedirs('saved_models', exist_ok=True)

    # ── 1. Dataset exploration
    if run_all or 'explore' in steps:
        print("\n" + "="*55)
        print("  STEP 1 — Dataset Exploration")
        print("="*55)
        from utils.dataset_explorer import explore_dataset, compute_image_stats
        splits = explore_dataset(args.data, save_dir='results/plots')
        train_recs = splits.get('train', [])
        if train_recs:
            compute_image_stats(train_recs)

    # ── 2. Architecture diagram
    if run_all or 'diagram' in steps:
        print("\n" + "="*55)
        print("  STEP 2 — Architecture Diagram")
        print("="*55)
        from utils.architecture_diagram import build_architecture_diagram
        build_architecture_diagram('results/plots/architecture.png')

    # ── 3. Train
    if run_all or 'train' in steps:
        print("\n" + "="*55)
        print("  STEP 3 — Training")
        print("="*55)
        from scripts.train import train_baseline, train_modified, check_gpu
        device = check_gpu()
        train_baseline(device=device)
        train_modified(device=device)

    # ── 4. Evaluate
    if run_all or 'evaluate' in steps:
        print("\n" + "="*55)
        print("  STEP 4 — Evaluation")
        print("="*55)
        from scripts.evaluate import (evaluate_model, plot_pr_curves,
                                       plot_metric_comparison, plot_per_class_f1,
                                       build_comparison_table, iou_analysis)
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        res_b, met_b, _ = evaluate_model('saved_models/baseline_yolov8n.pt',
                                          'configs/cadi.yaml', device)
        res_m, met_m, _ = evaluate_model('saved_models/modified_yolov8s_spd_ema_bifpn.pt',
                                          'configs/cadi.yaml', device)

        plot_pr_curves(met_b, met_m, 'results/plots')
        plot_metric_comparison(res_b, res_m, 'results/plots')
        plot_per_class_f1(res_b, res_m, 'results/plots')
        build_comparison_table(res_b, res_m, 'results/plots')

        test_img = os.path.join(args.data, 'test', 'test', 'images')
        test_lbl = os.path.join(args.data, 'test', 'test', 'labels')
        if os.path.exists(test_img):
            iou_analysis('saved_models/modified_yolov8s_spd_ema_bifpn.pt',
                         test_img, test_lbl, device, 'results/plots')

    print("\n[✓✓] Pipeline complete. Check results/ directory.")


if __name__ == '__main__':
    main()
