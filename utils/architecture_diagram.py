"""
Architecture Diagram — CADI-AI Modified YOLOv8
Generates a clean block-diagram PNG showing the modified architecture.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, label, color='#CFE2FF', fontsize=9,
             text_color='black', bold=False):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                           boxstyle="round,pad=0.02",
                           linewidth=1.2, edgecolor='#444',
                           facecolor=color, zorder=3)
    ax.add_patch(rect)
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, label, ha='center', va='center',
            fontsize=fontsize, color=text_color, weight=weight, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color='#444', lw=1.2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, connectionstyle='arc3,rad=0'))


def build_architecture_diagram(save_path='results/plots/architecture.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')
    ax.set_facecolor('#F8F9FA')
    fig.patch.set_facecolor('#F8F9FA')

    # ── Title
    ax.text(8, 8.5, 'Modified YOLOv8s Architecture (CADI-AI)',
            ha='center', va='center', fontsize=14, weight='bold', color='#1a1a1a')

    # ──────────────── BACKBONE ────────────────
    ax.text(2, 7.8, 'BACKBONE', ha='center', fontsize=10,
            weight='bold', color='#1565C0')
    ax.add_patch(mpatches.FancyBboxPatch((0.2, 3.5), 3.6, 4.0,
                 boxstyle='round,pad=0.1', linewidth=1.5,
                 edgecolor='#1565C0', facecolor='#E3F2FD', zorder=1))

    backbone_layers = [
        (2, 7.0, 'Input (640×640)'),
        (2, 6.2, 'Conv + BN + SiLU'),
        (2, 5.4, 'C2f Block (P3, 128ch)'),
        (2, 4.9, '+ CBAM Attention ★', '#FFF9C4'),
        (2, 4.2, 'C2f Block (P4, 256ch)'),
        (2, 3.7, '+ CBAM Attention ★', '#FFF9C4'),
    ]
    for item in backbone_layers:
        x, y, lbl = item[0], item[1], item[2]
        clr = item[3] if len(item) == 4 else '#BBDEFB'
        draw_box(ax, x, y, 3.2, 0.40, lbl, color=clr, fontsize=8.5)

    for i in range(len(backbone_layers)-1):
        x, y1 = backbone_layers[i][0], backbone_layers[i][1]
        y2 = backbone_layers[i+1][1]
        draw_arrow(ax, x, y1-0.21, x, y2+0.21)

    # ──────────────── NECK (FPN + PAN) ────────────────
    ax.text(7.5, 7.8, 'NECK  (FPN + PAN + Multi-Scale Fusion)',
            ha='center', fontsize=10, weight='bold', color='#1B5E20')
    ax.add_patch(mpatches.FancyBboxPatch((5.2, 3.3), 4.6, 4.3,
                 boxstyle='round,pad=0.1', linewidth=1.5,
                 edgecolor='#1B5E20', facecolor='#E8F5E9', zorder=1))

    neck_layers = [
        (7.5, 7.0, 'Up-sample P5 → P4'),
        (7.5, 6.2, 'Concat + C2f'),
        (7.5, 5.4, 'Up-sample P4 → P3'),
        (7.5, 4.6, 'Concat + C2f'),
        (7.5, 3.8, 'Multi-Scale Fusion ★\n(P3+P4+P5 → fused)', '#C8E6C9'),
    ]
    for item in neck_layers:
        x, y, lbl = item[0], item[1], item[2]
        clr = item[3] if len(item) == 4 else '#A5D6A7'
        h = 0.50 if '\n' in lbl else 0.38
        draw_box(ax, x, y, 4.0, h, lbl, color=clr, fontsize=8.5)

    for i in range(len(neck_layers)-1):
        y1 = neck_layers[i][1];  y2 = neck_layers[i+1][1]
        draw_arrow(ax, 7.5, y1-0.22, 7.5, y2+0.22)

    # ──────────────── HEAD ────────────────
    ax.text(12.5, 7.8, 'DETECTION HEAD',
            ha='center', fontsize=10, weight='bold', color='#4A148C')
    ax.add_patch(mpatches.FancyBboxPatch((10.5, 3.0), 3.8, 4.6,
                 boxstyle='round,pad=0.1', linewidth=1.5,
                 edgecolor='#4A148C', facecolor='#EDE7F6', zorder=1))

    head_layers = [
        (12.4, 7.0, 'P3 Head (80×80)\nSmall objects'),
        (12.4, 5.8, 'P4 Head (40×40)\nMedium objects'),
        (12.4, 4.6, 'P5 Head (20×20)\nLarge objects'),
        (12.4, 3.4, 'Focal Loss ★\n+ CIoU Loss', '#EF9A9A'),
    ]
    for item in head_layers:
        x, y, lbl = item[0], item[1], item[2]
        clr = item[3] if len(item) == 4 else '#CE93D8'
        h = 0.55 if '\n' in lbl else 0.40
        draw_box(ax, x, y, 3.4, h, lbl, color=clr, fontsize=8.5)

    for i in range(len(head_layers)-1):
        y1 = head_layers[i][1];  y2 = head_layers[i+1][1]
        draw_arrow(ax, 12.4, y1-0.3, 12.4, y2+0.3)

    # ──────────────── Cross-connections ────────────────
    # Backbone → Neck
    draw_arrow(ax, 3.8, 5.4, 5.2, 7.0, color='#1565C0', lw=1.4)  # P3
    draw_arrow(ax, 3.8, 4.2, 5.2, 6.2, color='#1565C0', lw=1.4)  # P4

    # Neck → Head
    draw_arrow(ax, 9.8, 5.4, 10.5, 7.0, color='#1B5E20', lw=1.4)
    draw_arrow(ax, 9.8, 4.6, 10.5, 5.8, color='#1B5E20', lw=1.4)
    draw_arrow(ax, 9.8, 3.8, 10.5, 4.6, color='#1B5E20', lw=1.4)

    # Output
    draw_box(ax, 14.8, 5.4, 1.8, 0.40, 'Predictions\n(cls, bbox, conf)',
             color='#B2DFDB', fontsize=8)
    draw_arrow(ax, 14.3, 5.4, 13.9, 5.4, color='#444')

    # ──────────────── Legend ────────────────
    legend_y = 2.6
    ax.text(2.5, legend_y, '★ New additions:', fontsize=9, weight='bold')
    for i, (lbl, clr) in enumerate([
        ('CBAM Attention (channel + spatial)', '#FFF9C4'),
        ('Multi-Scale Fusion (P3+P4+P5)',      '#C8E6C9'),
        ('Focal Loss (class imbalance)',        '#EF9A9A'),
    ]):
        x_off = 2.0 + i * 4.8
        draw_box(ax, x_off + 1.8, legend_y - 0.55, 3.4, 0.40,
                 lbl, color=clr, fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
    plt.close()
    print(f"[+] Architecture diagram saved → {save_path}")


if __name__ == '__main__':
    build_architecture_diagram()
