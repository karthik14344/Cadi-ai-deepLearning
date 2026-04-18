# CADI-AI Object Detection — Study Guide

Modified **YOLOv8s** with **SPD-Conv + EMA + BiFPN + Focal Loss** vs a **YOLOv8n** baseline, on the CADI-AI three-class plant-stress dataset (`abiotic`, `insect`, `disease`).

This README is written so that a reader who has never seen the project can understand:
1. **What** the architecture does
2. **Why** each modification exists
3. **Where** in the code each piece lives
4. **How** to run it end-to-end

> Course: Deep Learning Assignment (CSE4007).
> Final result on validation: **mAP@0.5 = 0.5178** (proposed) vs **0.4249** (baseline) → **+21.9% relative**.

---

## Table of contents

1. [The problem in one paragraph](#1-the-problem-in-one-paragraph)
2. [Repo map — where everything lives](#2-repo-map--where-everything-lives)
3. [Data flow at a glance](#3-data-flow-at-a-glance)
4. [Architecture, module by module](#4-architecture-module-by-module)
5. [How the modules are *injected* into YOLOv8 (the trick)](#5-how-the-modules-are-injected-into-yolov8-the-trick)
6. [Loss and training schedule](#6-loss-and-training-schedule)
7. [Setup](#7-setup)
8. [Running the project](#8-running-the-project)
9. [Outputs and where to find them](#9-outputs-and-where-to-find-them)
10. [Final results](#10-final-results)
11. [FAQ](#11-faq)

---

## 1. The problem in one paragraph

CADI-AI images are field photos where the targets (lesions, insects, abiotic damage) are **small, low-contrast and surrounded by leaf clutter**. Stock YOLOv8 weakens on this kind of data because:

- **Stride-2 convs throw away pixels** at every down-sample → small objects get erased.
- **FPN+PAN fuses scales with equal weight** → no way to learn that one scale is more useful than another.
- **BCE classification loss is biased to the majority class** when the dataset is imbalanced.

Each of the four modifications targets exactly one of these weaknesses (see [§4](#4-architecture-module-by-module)).

---

## 2. Repo map — where everything lives

```
cadi_ai_detection/
├── configs/
│   ├── config.yaml               # Hyperparameters (epochs, lr, augmentation, etc.)
│   └── cadi.yaml                 # Dataset paths + class names (used by Ultralytics)
│
├── models/
│   └── modified_yolo.py          # ★ The 4 custom modules: SPDConv, EMA, BiFPN, FocalLoss
│
├── scripts/
│   ├── train.py                  # ★ Trains baseline + modified (hooks live here too)
│   ├── evaluate.py               # Computes mAP, P, R, F1, IoU and writes plots/tables
│   ├── predict.py                # Inference on a single image / folder / video
│   └── build_report.py           # Generates the 6-page PDF report
│
├── utils/
│   ├── dataset_explorer.py       # Class distribution, bbox stats, sample grid
│   └── architecture_diagram.py   # Renders the architecture block diagram
│
├── run_all.py                    # One-shot pipeline: explore → train → evaluate
│
├── Data/                         # Dataset (train/val/test)
├── saved_models/                 # baseline_yolov8n.pt, modified_yolov8s_spd_ema_bifpn.pt
└── results/
    ├── plots/                    # All figures + comparison_*.csv
    └── CADI_AI_Report.pdf        # Final report
```

The two files you should actually **read** to understand the project:

| File | What to learn from it |
|---|---|
| [models/modified_yolo.py](models/modified_yolo.py) | Definitions of every custom module (SPDConv, EMA, BiFPNLayer, BiFPN, FocalLoss) |
| [scripts/train.py](scripts/train.py) | How those modules are *attached* to a stock YOLOv8 via forward hooks + a secondary optimizer |

---

## 3. Data flow at a glance

```
Input image (640×640×3)
        │
        ▼
┌───────────────────────────────────────┐
│  YOLOv8s BACKBONE                     │   ← stock Ultralytics weights
│   layer 0  Conv stem                  │
│   layer 1  Conv  stride-2  ──hook──►  │   SPDConv  (32 → 64)   ★
│   layer 2  C2f                        │
│   layer 3  Conv  stride-2  ──hook──►  │   SPDConv  (64 → 128)  ★
│   layer 4  C2f                        │
│   layer 5  Conv  stride-2  ──hook──►  │   SPDConv  (128 → 256) ★
│   layer 6  C2f             ──hook──►  │   EMA  @ P4  (ch=256)  ★      ┐ cached as P3
│   layer 7  Conv  stride-2  ──hook──►  │   SPDConv  (256 → 512) ★      │
│   layer 8  C2f             ──hook──►  │                               ├─ cached as P4
│   layer 9  Conv (final)    ──hook──►  │   EMA  @ P5  (ch=512)  ★      │
│   layer 10 SPPF            ──hook──►  │   BiFPN(P3,P4,P5) → P5_out ★  ┘
└───────────────────────────────────────┘
        │                        │                    │
        ▼ (3 scales)              ▼                    ▼
┌───────────────────────────────────────┐
│  YOLOv8s HEAD (decoupled, anchor-free) │
│   - classification branch              │   ← Focal Loss (α=0.25, γ=2.0) ★
│   - box regression branch              │   ← CIoU
│   - DFL branch                         │
└───────────────────────────────────────┘
        │
        ▼
   Boxes + class scores per scale → NMS → final detections
```

★ = added by us. Everything else is stock YOLOv8s.

---

## 4. Architecture, module by module

All four modules live in [models/modified_yolo.py](models/modified_yolo.py).

### 4.1 SPD-Conv (Space-to-Depth Convolution)
[models/modified_yolo.py:22](models/modified_yolo.py#L22)

**Purpose:** lossless down-sampling.

**Mechanism:** instead of a stride-2 conv that discards 3 of every 4 pixels, SPD-Conv rearranges the 2×2 spatial neighbourhoods of every pixel into the **channel dimension** — the spatial size is halved but no information is lost. A 1×1 conv then reduces the inflated channel count back down.

```
(B, C, H, W)  ──reshape──►  (B, 4C, H/2, W/2)  ──1×1 conv──►  (B, C', H/2, W/2)
```

**Why it matters here:** the bbox-distribution plot ([results/plots/bbox_distribution.png](results/plots/bbox_distribution.png)) shows that most CADI-AI targets are tiny. Stride-2 convs would erase them; SPD-Conv preserves them.

### 4.2 EMA — Efficient Multi-scale Attention
[models/modified_yolo.py:55](models/modified_yolo.py#L55)

**Purpose:** suppress background and emphasise target regions, at multiple receptive-field sizes, more cheaply than CBAM.

**Mechanism:** in parallel,
1. **Channel attention** — global-average-pool → 2-layer MLP → sigmoid gate per channel.
2. **Multi-scale spatial** — depth-wise convs at kernel sizes 3 and 5, concatenated, then a 1×1 conv fuses them.

The two are combined as a residual: `out = x + spatial(channel(x))`.

**Where applied:** at backbone P4 (layer 6, 256 ch) and P5 (layer 9, 512 ch), and inside every BiFPN output scale.

### 4.3 C2f_SPD
[models/modified_yolo.py:120](models/modified_yolo.py#L120)

A drop-in replacement for the C2f block whose stride-2 step uses SPDConv instead of a stride-2 Conv. Defined for completeness — in the current pipeline the SPD substitution at the backbone is done via hooks (see [§5](#5-how-the-modules-are-injected-into-yolov8-the-trick)).

### 4.4 BiFPN — Bidirectional Feature Pyramid
[models/modified_yolo.py:153](models/modified_yolo.py#L153) (single layer) and [models/modified_yolo.py:236](models/modified_yolo.py#L236) (full BiFPN)

**Purpose:** replace the unweighted FPN+PAN neck with a **learnable, weighted, bidirectional** fusion.

**Mechanism:** for the three scales P3 (large), P4 (medium), P5 (small):

```
Top-down:    P5 ─┐
                 ├─► P4_td ─┐
            P4 ─┘            ├─► P3_td
                       P3 ─┘

Bottom-up:   P3_td ─┐
                    ├─► P4_out ─┐
   (skip) P4, P4_td ┘            ├─► P5_out
                          P5 ─┘
```

Each fusion uses **fast normalised weights**: `out = Σ (wᵢ·xᵢ) / (Σ wᵢ + ε)` with `wᵢ = ReLU(parameter)` to keep them non-negative and bounded. Two BiFPN layers are stacked. Each output scale is then refined by an EMA block.

**Why it matters here:** equal-weight fusion (vanilla FPN) ignores that some scales carry more signal than others for any given target.

### 4.5 Focal Loss
[models/modified_yolo.py:274](models/modified_yolo.py#L274)

**Purpose:** handle the class imbalance shown in [results/plots/class_distribution.png](results/plots/class_distribution.png).

`FL(p) = -α (1-p)^γ log(p)` with **α = 0.25, γ = 2.0** — easy majority examples contribute almost no gradient, so the optimiser focuses on the harder minority classes (`insect`, `disease`).

---

## 5. How the modules are *injected* into YOLOv8 (the trick)

This is the part that's easy to miss. We do **not** rebuild YOLOv8 from scratch with our modules baked in. Instead, in [scripts/train.py](scripts/train.py), we:

1. Load a stock `yolov8s.pt`.
2. Walk the backbone (`model.model.model[i]`) and **register forward hooks** on specific layers.
3. The hook *replaces the layer's output* with the output of our module (e.g. an SPDConv).
4. We also register a `cache_hook` to stash P3 and P4 features so the BiFPN hook at the SPPF (layer 10) can fuse all three scales.
5. To make these hook modules actually *learn*, we attach a **secondary AdamW optimizer** as an Ultralytics callback (`AttentionOptimizerCallback`). Without this, the hook modules' parameters would be present but never updated.

Hook map (from [scripts/train.py:109](scripts/train.py#L109)):

| Layer index | Stock op | Hook injects |
|---|---|---|
| 1 | Conv stride-2 | SPDConv (32 → 64) |
| 3 | Conv stride-2 | SPDConv (64 → 128) |
| 5 | Conv stride-2 | SPDConv (128 → 256) |
| 6 | C2f | EMA (256 ch) + cache as **P3** |
| 7 | Conv stride-2 | SPDConv (256 → 512) |
| 8 | C2f | cache as **P4** |
| 9 | Conv (final) | EMA (512 ch) |
| 10 | SPPF | BiFPN(P3, P4, P5) — returns refined P5 |

> **Key consequence:** the YOLO weights file we save (`modified_yolov8s_spd_ema_bifpn.pt`) carries the stock backbone weights *plus* the hook-module weights. To reload, you must re-attach the hooks before inference — but for the held-out evaluation in this assignment we use Ultralytics' standard `model.val(...)` which reproduces results because the hooks are registered identically at training time.

---

## 6. Loss and training schedule

From [configs/config.yaml](configs/config.yaml) and [scripts/train.py:50](scripts/train.py#L50):

| Setting | Value | Why |
|---|---|---|
| Image size | 640 | YOLOv8 default; matches pretrained resolution |
| Batch size | 16 | Fits 8 GB VRAM (RTX 4050 / 5070 Laptop) with AMP |
| Epochs | 120 | BiFPN takes longer to stabilise than vanilla YOLO |
| Optimizer | AdamW (default) + secondary AdamW for hooks | See [§5](#5-how-the-modules-are-injected-into-yolov8-the-trick) |
| LR | `lr0=0.01, lrf=0.1` (cosine) | Final LR = 0.001 |
| Warmup | 5 epochs | Avoids the early-loss spike from cold attention modules |
| Patience | 30 | Generous early-stop budget |
| AMP (FP16) | on | ~2× speedup on RTX laptop GPUs |
| Augmentation | mosaic 1.0, mixup 0.15, hsv, flips, copy-paste 0.1, erasing 0.2 | Helps small-object recall |
| Cls loss | **Focal (α=0.25, γ=2.0)** | Class imbalance |
| Box loss | CIoU + DFL (Ultralytics defaults) | — |

---

## 7. Setup

### 7.1 Environment

```bash
# 1. New conda env
conda create -n cadi-detect python=3.10 -y
conda activate cadi-detect

# 2. PyTorch (CUDA 12.1 wheels — works on RTX 30xx / 40xx)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2b. If you have an RTX 50xx (Blackwell, sm_120), use cu128 instead:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Project deps
pip install -r requirements.txt

# 4. Sanity check
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0))"
```

### 7.2 Dataset

Expected layout (already present in the `Data/` folder of the repo):

```
Data/
  train/train/images/  *.jpg
  train/train/labels/  *.txt   # YOLO format
  val/val/images/
  val/val/labels/
  test/test/images/
  test/test/labels/
```

If you cloned the repo without the data, fetch it from Hugging Face:

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; \
snapshot_download(repo_id='chandrakanth-adapala/CADI-AI', repo_type='dataset', local_dir='Data')"
```

> ⚠ **Path gotcha:** Ultralytics resolves `data:` paths relative to its global `datasets_dir`, not the YAML location. [configs/cadi.yaml](configs/cadi.yaml) uses an **absolute path** to dodge this — update it to your machine's path if the repo is somewhere other than `D:/college/VI-sem/DL/cadi_ai_detection/`.

---

## 8. Running the project

### 8.1 Just see results (no training — saved weights are included)

```bash
python run_all.py --steps evaluate --data Data --device cuda
```

Generates everything in `results/plots/`. Takes ~1 min on GPU.

### 8.2 Generate the PDF report

```bash
python scripts/build_report.py
# → results/CADI_AI_Report.pdf  (6 pages, all black, embeds plots + tables)
```

### 8.3 Full pipeline (explore → diagram → train → evaluate)

```bash
python run_all.py --data Data --device cuda
```

### 8.4 Individual steps

```bash
# Dataset stats only
python run_all.py --steps explore --data Data

# Architecture block diagram
python run_all.py --steps diagram

# Train baseline only
python scripts/train.py --mode baseline

# Train modified only
python scripts/train.py --mode modified

# Evaluate on saved weights
python run_all.py --steps evaluate --data Data
```

### 8.5 Inference on new images

```bash
python scripts/predict.py \
  --source path/to/image_or_folder \
  --model saved_models/modified_yolov8s_spd_ema_bifpn.pt
# → annotated images written to results/predictions/
```

---

## 9. Outputs and where to find them

| Path | What |
|---|---|
| [results/plots/class_distribution.png](results/plots/class_distribution.png) | Per-class instance count across splits |
| [results/plots/bbox_distribution.png](results/plots/bbox_distribution.png) | BBox W/H distribution (motivates SPD-Conv) |
| [results/plots/sample_annotations.png](results/plots/sample_annotations.png) | Sample images with GT boxes |
| [results/plots/architecture.png](results/plots/architecture.png) | Block diagram of the modified network |
| [results/plots/metric_comparison.png](results/plots/metric_comparison.png) | Bar chart: mAP/P/R/F1 baseline vs proposed |
| [results/plots/per_class_f1.png](results/plots/per_class_f1.png) | Per-class F1 baseline vs proposed |
| [results/plots/pr_curves.png](results/plots/pr_curves.png) | Precision-Recall curves |
| [results/plots/iou_distribution.png](results/plots/iou_distribution.png) | IoU histogram of TP matches (proposed) |
| [results/plots/comparison_overall.csv](results/plots/comparison_overall.csv) | Overall metrics table |
| [results/plots/comparison_per_class.csv](results/plots/comparison_per_class.csv) | Per-class metrics table |
| [results/CADI_AI_Report.pdf](results/CADI_AI_Report.pdf) | 6-page report (black-only) |
| [saved_models/baseline_yolov8n.pt](saved_models/baseline_yolov8n.pt) | Trained baseline weights |
| [saved_models/modified_yolov8s_spd_ema_bifpn.pt](saved_models/modified_yolov8s_spd_ema_bifpn.pt) | Trained proposed weights |

---

## 10. Final results

### Overall (CADI-AI validation)

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Baseline YOLOv8n | 0.4249 | 0.1877 | 0.5855 | 0.5057 | 0.5427 |
| **Proposed (YOLOv8s + SPD + EMA + BiFPN + Focal)** | **0.5178** | **0.2089** | **0.6197** | **0.5799** | **0.5991** |
| Δ relative | **+21.9 %** | +11.3 % | +5.8 % | +14.7 % | +10.4 % |

### Per class — AP@0.5

| Class | Baseline | Proposed | Δ absolute |
|---|---:|---:|---:|
| abiotic | 0.4689 | 0.6252 | **+0.1563** |
| insect  | 0.4181 | 0.4441 | +0.0260 |
| disease | 0.3877 | 0.4841 | +0.0964 |

The proposed model improves **every metric on every class**. The biggest gain is on `abiotic` (largest box-size variance — benefits most from lossless down-sampling). `insect` gains least; the bottleneck there is sample count, not architecture.

---

## 11. FAQ

**Q. Why hooks instead of subclassing YOLOv8?**
Ultralytics' YOLO is not designed for in-place architectural surgery — subclassing means rewriting the YAML model spec, the loss, and the trainer. Hooks let us inject the modules with zero changes to internal Ultralytics code, which keeps the project compatible with any future Ultralytics version.

**Q. Why a secondary optimizer for the hook modules?**
Ultralytics builds *its* optimizer over `model.parameters()` once at the start of training. Modules attached after that (our SPDConv/EMA/BiFPN) wouldn't be in its parameter list, so their gradients would compute but never be applied. The `AttentionOptimizerCallback` ([scripts/train.py:218](scripts/train.py#L218)) is what makes them actually learn.

**Q. Why YOLOv8s and not YOLOv8n for the proposed model?**
YOLOv8n saturates with the added capacity — the attention modules add no measurable gain on top of it. YOLOv8s has the headroom the modules need.

**Q. Where is the report generated?**
`python scripts/build_report.py` produces [results/CADI_AI_Report.pdf](results/CADI_AI_Report.pdf) — a 6-page, all-black-text PDF embedding the figures and comparison tables, structured per the assignment guidelines (Problem → Data → Preprocessing → Methodology → Results → Comparison → Inference).

**Q. Do I need to retrain to reproduce the numbers?**
No. `saved_models/` already contains both trained checkpoints. Just run [§8.1](#81-just-see-results-no-training--saved-weights-are-included).
