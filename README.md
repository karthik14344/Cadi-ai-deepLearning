# CADI-AI Object Detection — Deep Learning Assignment (CSE4007)

## Architecture: Modified YOLOv8s with CBAM Attention

### What's Modified vs Baseline
| Component | Baseline (YOLOv8n) | Ours (YOLOv8s + CBAM) |
|---|---|---|
| Backbone attention | ✗ | CBAM (Channel + Spatial) |
| Multi-scale fusion | Standard FPN | Enhanced P3+P4+P5 fusion |
| Classification loss | BCE | Focal Loss |
| Feature refinement | ✗ | Residual blocks in neck |
| Model size | Nano | Small |

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

> **GPU:** RTX 4050 with CUDA 12.x is auto-detected. AMP (FP16) is enabled by default for faster training.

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
python scripts/predict.py --source path/to/image.jpg --model saved_models/modified_yolov8s_cbam.pt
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
  plots/
    comparison_overall.csv      # Overall metrics table
    comparison_per_class.csv    # Per-class metrics table
  runs/
    baseline_yolov8n/           # Ultralytics training output
    modified_yolov8s_cbam/

saved_models/
  baseline_yolov8n.pt
  modified_yolov8s_cbam.pt
```

---

## File Structure
```
cadi_project/
├── configs/
│   ├── config.yaml             # All hyperparameters
│   └── cadi.yaml               # Dataset paths for YOLO
├── models/
│   └── modified_yolo.py        # CBAM, ResidualBlock, FocalLoss, MultiScaleFusion
├── utils/
│   ├── dataset_explorer.py     # Dataset stats & visualisation
│   └── architecture_diagram.py # Architecture block diagram
├── scripts/
│   ├── train.py                # Training (baseline + modified)
│   ├── evaluate.py             # All metrics + comparison tables
│   └── predict.py              # Inference on new images
├── run_all.py                  # One-shot pipeline runner
├── requirements.txt
└── README.md
```

---

## Expected Training Time (RTX 4050, 50 epochs)
| Model | Approx. time |
|---|---|
| Baseline YOLOv8n | ~25–40 min |
| Modified YOLOv8s+CBAM | ~40–60 min |

> AMP (FP16) is enabled — roughly halves training time on RTX 4050.
> Reduce `epochs` in `configs/config.yaml` for faster experiments.

---

## Key Design Choices
1. **CBAM** injected at P3/P4/P5 backbone layers via forward hooks — no YOLO internals modified
2. **Focal Loss** handles class imbalance between abiotic/insect/disease
3. **Residual blocks** in the neck improve gradient flow
4. **YOLOv8s** as foundation (vs YOLOv8n baseline) — provides extra capacity for attention modules
