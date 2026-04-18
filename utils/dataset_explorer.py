"""
Dataset Exploration and Preparation
CADI-AI dataset (abiotic / insect / disease)
"""

import os
import glob
import yaml
import random
import shutil
from pathlib import Path
from collections import defaultdict, Counter

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


CLASS_NAMES = {0: 'abiotic', 1: 'insect', 2: 'disease'}
CLASS_COLORS = {0: '#2196F3', 1: '#FF9800', 2: '#F44336'}


# ──────────────────────────────────────────────────────
#  1. Scan dataset and gather stats
# ──────────────────────────────────────────────────────
def scan_split(split_img_dir, split_lbl_dir):
    """Return list of (img_path, label_path, annotations) for one split."""
    img_paths = sorted(glob.glob(os.path.join(split_img_dir, '*.*')))
    records = []
    for img_p in img_paths:
        stem = Path(img_p).stem
        lbl_p = os.path.join(split_lbl_dir, stem + '.txt')
        annots = []
        if os.path.exists(lbl_p):
            with open(lbl_p) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls = int(parts[0])
                        box = list(map(float, parts[1:]))
                        annots.append({'class': cls, 'box': box})
        records.append({'image': img_p, 'label': lbl_p, 'annotations': annots})
    return records


def explore_dataset(data_root, save_dir='results/plots'):
    """Full dataset exploration with visualizations."""
    os.makedirs(save_dir, exist_ok=True)

    splits = {}
    for split in ['train', 'val', 'test']:
        img_dir = os.path.join(data_root, split, split, 'images')
        lbl_dir = os.path.join(data_root, split, split, 'labels')
        if os.path.exists(img_dir):
            splits[split] = scan_split(img_dir, lbl_dir)
        else:
            print(f"[WARN] {img_dir} not found – skipping {split}")

    if not splits:
        raise RuntimeError(f"No valid splits found under {data_root}")

    print("\n" + "="*55)
    print("  CADI-AI Dataset Exploration")
    print("="*55)

    # ── Summary table
    for split, records in splits.items():
        total_imgs  = len(records)
        total_annot = sum(len(r['annotations']) for r in records)
        imgs_no_lbl = sum(1 for r in records if not r['annotations'])
        print(f"\n[{split.upper()}]  Images: {total_imgs}  |  "
              f"Annotations: {total_annot}  |  Unannotated: {imgs_no_lbl}")

    # ── Class distribution
    fig, axes = plt.subplots(1, len(splits), figsize=(5 * len(splits), 4))
    if len(splits) == 1:
        axes = [axes]
    for ax, (split, records) in zip(axes, splits.items()):
        counts = Counter(a['class'] for r in records for a in r['annotations'])
        labels = [CLASS_NAMES.get(c, str(c)) for c in sorted(counts)]
        values = [counts[c] for c in sorted(counts)]
        colors = [CLASS_COLORS.get(c, '#888') for c in sorted(counts)]
        ax.bar(labels, values, color=colors, edgecolor='white', linewidth=0.8)
        ax.set_title(f'{split} – class distribution', fontsize=11)
        ax.set_ylabel('# annotations')
        for i, v in enumerate(values):
            ax.text(i, v + max(values)*0.01, str(v), ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'class_distribution.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"\n[+] Class distribution saved → {save_dir}/class_distribution.png")

    # ── BBox size distribution
    train_recs = splits.get('train', [])
    w_list, h_list = [], []
    for r in train_recs:
        for a in r['annotations']:
            _, _, bw, bh = a['box']
            w_list.append(bw)
            h_list.append(bh)

    if w_list:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].hist(w_list, bins=40, color='#2196F3', edgecolor='white')
        axes[0].set_title('BBox width distribution (normalised)')
        axes[0].set_xlabel('Width')
        axes[1].hist(h_list, bins=40, color='#FF9800', edgecolor='white')
        axes[1].set_title('BBox height distribution (normalised)')
        axes[1].set_xlabel('Height')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'bbox_distribution.png'), dpi=120, bbox_inches='tight')
        plt.close()
        print(f"[+] BBox distribution saved → {save_dir}/bbox_distribution.png")

    # ── Sample visualisation
    visualise_samples(train_recs, save_dir, n=8)

    return splits


# ──────────────────────────────────────────────────────
#  2. Sample visualisation
# ──────────────────────────────────────────────────────
def visualise_samples(records, save_dir, n=8):
    """Draw bounding boxes on n random images."""
    sample = random.sample(records, min(n, len(records)))
    cols = 4
    rows = (len(sample) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3.5))
    axes = np.array(axes).flatten()

    for ax, r in zip(axes, sample):
        img = cv2.imread(r['image'])
        if img is None:
            ax.axis('off')
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ih, iw = img.shape[:2]
        ax.imshow(img)
        for a in r['annotations']:
            cls = a['class']
            cx, cy, bw, bh = a['box']
            x1 = (cx - bw / 2) * iw
            y1 = (cy - bh / 2) * ih
            bw_px = bw * iw
            bh_px = bh * ih
            rect = patches.Rectangle((x1, y1), bw_px, bh_px,
                                       linewidth=1.5,
                                       edgecolor=CLASS_COLORS.get(cls, '#fff'),
                                       facecolor='none')
            ax.add_patch(rect)
            ax.text(x1, y1 - 3, CLASS_NAMES.get(cls, str(cls)),
                    color=CLASS_COLORS.get(cls, '#fff'), fontsize=7,
                    bbox=dict(facecolor='black', alpha=0.5, pad=1))
        ax.axis('off')
        ax.set_title(Path(r['image']).name[:20], fontsize=7)

    for ax in axes[len(sample):]:
        ax.axis('off')

    plt.suptitle('CADI-AI Sample Annotations', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'sample_annotations.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[+] Sample annotations saved → {save_dir}/sample_annotations.png")


# ──────────────────────────────────────────────────────
#  3. Image stats (size, channel mean/std)
# ──────────────────────────────────────────────────────
def compute_image_stats(records, max_images=200):
    """Compute per-channel mean and std (for potential normalisation)."""
    means, stds = [], []
    subset = random.sample(records, min(max_images, len(records)))
    for r in subset:
        img = cv2.imread(r['image'])
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        means.append(img.mean(axis=(0, 1)))
        stds.append(img.std(axis=(0, 1)))
    if means:
        mean = np.array(means).mean(axis=0)
        std  = np.array(stds).mean(axis=0)
        print(f"\n[+] Image mean (RGB): {mean.round(4)}")
        print(f"[+] Image std  (RGB): {std.round(4)}")
        return mean, std
    return None, None


# ──────────────────────────────────────────────────────
#  4. Check for corrupted / missing labels
# ──────────────────────────────────────────────────────
def check_integrity(records, split_name):
    """Flag images with missing / malformed label files."""
    missing = [r for r in records if not os.path.exists(r['label'])]
    empty   = [r for r in records if os.path.exists(r['label'])
               and not r['annotations']]
    print(f"\n[{split_name}] Integrity check:")
    print(f"  Missing label files : {len(missing)}")
    print(f"  Empty label files   : {len(empty)}")
    return missing, empty


# ──────────────────────────────────────────────────────
#  5. Entry point
# ──────────────────────────────────────────────────────
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data',
                        help='Root directory of CADI-AI dataset')
    parser.add_argument('--save_dir', type=str, default='results/plots')
    args = parser.parse_args()

    splits = explore_dataset(args.data, args.save_dir)

    train_recs = splits.get('train', [])
    if train_recs:
        compute_image_stats(train_recs)
        check_integrity(train_recs, 'train')

    val_recs = splits.get('val', [])
    if val_recs:
        check_integrity(val_recs, 'val')

    print("\n[✓] Dataset exploration complete.")
