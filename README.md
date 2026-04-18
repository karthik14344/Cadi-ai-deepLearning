# CADI-AI Object Detection — Deep Learning Assignment (CSE4007)

## Architecture: Modified YOLOv8s — SPD-Conv + EMA + BiFPN + Focal Loss

### What's Modified vs Baseline

| Component | Baseline (YOLOv8n) | Ours (YOLOv8s + SPD-Conv + EMA + BiFPN) |
|---|---|---|
| Downsampling | Stride-2 Conv (lossy) | **SPD-Conv** ★ — Space-to-Depth, lossless |
| Backbone attention | ✗ | **EMA** ★ — Efficient Multi-scale Attention @ P4 & P5 |
| Neck feature fusion | Standard FPN+PAN | **BiFPN** ★ — Bidirectional FPN with learnable weights |
| BiFPN refinement | ✗ | **EMA** ★ injected at each BiFPN output scale |
| C2f downsampling | Stride-2 Conv | **C2f_SPD** ★ — C2f with SPD instead of stride-2 |
| Classification loss | BCE | **Focal Loss** ★ — α=0.25, γ=2.0 |
| Model size | Nano | Small (larger capacity for attention modules) |

---

### Key Modules

**1. SPD-Conv (Space-to-Depth Convolution)**
Replaces every stride-2 downsampling layer. Rearranges spatial pixels into the channel
dimension before a 1×1 conv, so no fine-grained spatial information is discarded.
Critical for detecting small lesions and insects.

**2. EMA (Efficient Multi-scale Attention)**
Applied at P4 (256 ch) and P5 (512 ch) in the backbone, and at every BiFPN output scale.
Runs parallel depth-wise convolutions at kernel sizes 3 and 5, fuses them with channel
attention from a global average pool. Cheaper than CBAM while capturing multi-scale context.

**3. BiFPN (Bidirectional Feature Pyramid Network)**
Replaces the standard FPN+PAN neck. Performs a top-down pass (P5→P4→P3) followed by a
bottom-up pass (P3→P4→P5), with per-scale learnable fusion weights (fast normalisation).
Runs for 2 layers; all three scales are projected to a unified 256-channel width first.

**4. C2f_SPD**
The standard C2f block extended to use SPDConv for its stride-2 step, so the bottleneck
preserves spatial resolution during downsampling.

**5. Focal Loss**
Addresses class imbalance between abiotic / insect / disease categories.
Parameters: α = 0.25, γ = 2.0.

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

> **GPU:** RTX 4050 with CUDA 12.x is auto-detected. AMP (FP16) is enabled by default.

### 2. Download CADI-AI Dataset

**Option A — Hugging Face:**
```bash
pip install huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='chandrakanth-adapala/CADI-AI', repo_type='dataset', local_dir='data')
"
```

**Option B — Kaggle:**
```bash
pip install kaggle
kaggle datasets download -d <cadi-ai-dataset-id> -p data --unzip
```

### 3. Verify dataset structure
```
data/
  train/train/images/   *.jpg / *.png
  train/train/labels/   *.txt  (YOLO format)
  val/val/images/
  val/val/labels/
  test/test/images/
  test/test/labels/
```

---

## Running the Project

### Full pipeline (explore → train → evaluate)
```bash
python run_all.py --data data --device cuda
```

### Individual steps
```bash
# 1. Dataset exploration only
python run_all.py --steps explore --data data

# 2. Architecture diagram only
python run_all.py --steps diagram

# 3. Train only
python run_all.py --steps train --data data

# 4. Train baseline only
python scripts/train.py --mode baseline

# 5. Train modified only
python scripts/train.py --mode modified

# 6. Evaluate only (after training)
python run_all.py --steps evaluate --data data

# 7. Predict on new images
python scripts/predict.py --source path/to/image.jpg \
    --model saved_models/modified_yolov8s_spd_ema_bifpn.pt
```

---

## Outputs

All outputs are saved in `results/`:
```
results/
  plots/
    class_distribution.png      # Dataset class balance
    bbox_distribution.png       # BBox size distribution
    sample_annotations.png      # Sample images with GT boxes
    architecture.png            # Modified model architecture diagram
    pr_curves.png               # Precision-Recall curves (baseline vs modified)
    metric_comparison.png       # Bar chart of mAP, Precision, Recall, F1
    per_class_f1.png            # Per-class F1 comparison
    iou_distribution.png        # IoU distribution on test set
    comparison_overall.csv      # Overall metrics table
    comparison_per_class.csv    # Per-class metrics table
  runs/
    baseline_yolov8n/           # Ultralytics training output
    modified_yolov8s_spd_ema_bifpn/

saved_models/
  baseline_yolov8n.pt
  modified_yolov8s_spd_ema_bifpn.pt
```

---

## File Structure
```
cadi_project/
├── configs/
│   ├── config.yaml                  # All hyperparameters
│   └── cadi.yaml                    # Dataset paths for YOLO
├── models/
│   └── modified_yolo.py             # SPDConv, EMA, BiFPN, C2f_SPD, FocalLoss
├── utils/
│   ├── dataset_explorer.py          # Dataset stats & visualisation
│   └── architecture_diagram.py      # Architecture block diagram
├── scripts/
│   ├── train.py                     # Training (baseline + modified)
│   ├── evaluate.py                  # All metrics + comparison tables
│   └── predict.py                   # Inference on new images
├── run_all.py                       # One-shot pipeline runner
├── requirements.txt
└── README.md
```

---

## Expected Training Time (RTX 4050, 50 epochs)

| Model | Approx. time |
|---|---|
| Baseline YOLOv8n | ~25–40 min |
| Modified YOLOv8s + SPD-Conv + EMA + BiFPN | ~55–80 min |

> AMP (FP16) is enabled — roughly halves training time on RTX 4050.
> Reduce `epochs` in `configs/config.yaml` for faster experiments.

---

## Key Design Choices

1. **SPD-Conv** injected at layers 1, 3, 5, 7 (all stride-2 downsampling points) via forward hooks — no YOLO internals modified.
2. **EMA** applied after P4 (layer 6) and P5 (layer 9) in the backbone, and at every BiFPN output scale in the neck.
3. **BiFPN** wraps the P3/P4/P5 feature maps from the SPPF output (layer 10), projecting all three scales to a unified 256-channel width before bidirectional fusion.
4. **Secondary AdamW optimizer** (`AttentionOptimizerCallback`) ensures all injected hook modules (SPDConv, EMA, BiFPN) actually receive gradients and train alongside the base YOLOv8s weights.
5. **Focal Loss** handles class imbalance between the three plant-stress categories.
6. **YOLOv8s** as foundation (vs YOLOv8n baseline) — provides the extra capacity needed by the attention and fusion modules.