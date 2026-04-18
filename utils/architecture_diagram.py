"""
Architecture Diagram — CADI-AI Modified YOLOv8
Generates a clean block-diagram PNG showing the modified architecture:
  SPD-Conv + EMA + BiFPN + Decoupled Head + Focal Loss
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch


def draw_box(ax, x, y, w, h, label, color='#CFE2FF', fontsize=9,
             text_color='black', bold=False):
    rect = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                          boxstyle="round,pad=0.025",
                          linewidth=1.3, edgecolor='#444',
                          facecolor=color, zorder=3)
    ax.add_patch(rect)
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, label, ha='center', va='center',
            fontsize=fontsize, color=text_color, weight=weight,
            zorder=4, multialignment='center')


def draw_arrow(ax, x1, y1, x2, y2, color='#555', lw=1.3, curved=False):
    style = 'arc3,rad=0.25' if curved else 'arc3,rad=0'
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, connectionstyle=style))


def build_architecture_diagram(save_path='results/plots/architecture.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(18, 10))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_facecolor('#F4F6F9')
    fig.patch.set_facecolor('#F4F6F9')

    # ── Title ──────────────────────────────────────────────────────────
    ax.text(9, 9.55,
            'Modified YOLOv8s Architecture — CADI-AI\n'
            'SPD-Conv  ·  EMA Attention  ·  BiFPN  ·  Focal Loss',
            ha='center', va='center', fontsize=13, weight='bold',
            color='#1a1a1a')

    # ═══════════════════════════════════════════════
    #  BACKBONE  (col 1, x≈2.3)
    # ═══════════════════════════════════════════════
    bx = 2.3
    ax.add_patch(mpatches.FancyBboxPatch((0.3, 1.8), 4.0, 7.2,
                 boxstyle='round,pad=0.12', linewidth=1.6,
                 edgecolor='#1565C0', facecolor='#E3F2FD', zorder=1))
    ax.text(bx, 9.1, 'BACKBONE', ha='center', fontsize=10,
            weight='bold', color='#1565C0')

    backbone = [
        (bx, 8.55, 'Input  640 × 640 × 3',          '#BBDEFB', False),
        (bx, 7.70, 'Conv + BN + SiLU\n(Stem)',        '#BBDEFB', False),
        (bx, 6.75, 'SPD-Conv ★\n(32→64, stride-2)',   '#FFF9C4', True),
        (bx, 5.85, 'C2f_SPD ★  P3  128 ch\n(80×80)', '#FFF9C4', True),
        (bx, 4.95, 'SPD-Conv ★\n(128→256, stride-2)', '#FFF9C4', True),
        (bx, 4.05, 'C2f_SPD ★  P4  256 ch\n(40×40)', '#FFF9C4', True),
        (bx, 3.15, 'SPD-Conv ★\n(256→512, stride-2)', '#FFF9C4', True),
        (bx, 2.25, 'C2f + SPPF  P5  512 ch\n(20×20)','#BBDEFB', False),
    ]
    for x, y, lbl, clr, is_new in backbone:
        h = 0.52 if '\n' in lbl else 0.40
        draw_box(ax, x, y, 3.6, h, lbl, color=clr, fontsize=8.5)

    for i in range(len(backbone) - 1):
        _, y1, _, _, _ = backbone[i]
        _, y2, _, _, _ = backbone[i + 1]
        draw_arrow(ax, bx, y1 - 0.28, bx, y2 + 0.28)

    # EMA annotations on P4 and P5
    for y_pos, label in [(4.05, 'EMA ★'), (2.25, 'EMA ★')]:
        draw_box(ax, bx + 2.55, y_pos, 1.0, 0.36,
                 label, color='#F8BBD0', fontsize=8)
        draw_arrow(ax, bx + 1.85, y_pos, bx + 2.0, y_pos,
                   color='#C62828', lw=1.1)

    # ═══════════════════════════════════════════════
    #  NECK — BiFPN  (col 2, x≈8.5)
    # ═══════════════════════════════════════════════
    nx = 8.5
    ax.add_patch(mpatches.FancyBboxPatch((6.1, 1.8), 4.8, 7.2,
                 boxstyle='round,pad=0.12', linewidth=1.6,
                 edgecolor='#2E7D32', facecolor='#E8F5E9', zorder=1))
    ax.text(nx, 9.1, 'NECK — BiFPN ★', ha='center', fontsize=10,
            weight='bold', color='#2E7D32')

    neck = [
        (nx, 8.40, 'Align Channels\nP3:128 P4:256 P5:512 → 256ch', '#A5D6A7'),
        (nx, 7.30, 'BiFPN Layer 1 ★\nTop-down: P5→P4_td→P3_td',    '#C8E6C9'),
        (nx, 6.20, 'BiFPN Layer 1 ★\nBottom-up: P3→P4_out→P5_out', '#C8E6C9'),
        (nx, 5.10, 'EMA Refinement ★\n@ P3 / P4 / P5',              '#F8BBD0'),
        (nx, 4.00, 'BiFPN Layer 2 ★\n(second pass, same structure)', '#C8E6C9'),
        (nx, 2.95, 'Output: P3 256ch\nP4 256ch  |  P5 256ch',       '#A5D6A7'),
    ]
    for x, y, lbl, clr in neck:
        h = 0.60 if '\n' in lbl else 0.42
        draw_box(ax, x, y, 4.4, h, lbl, color=clr, fontsize=8.5)

    for i in range(len(neck) - 1):
        _, y1, _, _ = neck[i]
        _, y2, _, _ = neck[i + 1]
        draw_arrow(ax, nx, y1 - 0.32, nx, y2 + 0.32)

    # ═══════════════════════════════════════════════
    #  HEAD  (col 3, x≈14.5)
    # ═══════════════════════════════════════════════
    hx = 14.5
    ax.add_patch(mpatches.FancyBboxPatch((11.8, 1.8), 5.2, 7.2,
                 boxstyle='round,pad=0.12', linewidth=1.6,
                 edgecolor='#4A148C', facecolor='#EDE7F6', zorder=1))
    ax.text(hx, 9.1, 'DETECTION HEAD  (Decoupled)', ha='center',
            fontsize=10, weight='bold', color='#4A148C')

    head = [
        (hx, 8.30, 'P3 Head  (80×80)\nSmall objects — Abiotic/Insect/Disease',
         '#CE93D8'),
        (hx, 7.00, 'P4 Head  (40×40)\nMedium objects',
         '#CE93D8'),
        (hx, 5.70, 'P5 Head  (20×20)\nLarge objects',
         '#CE93D8'),
        (hx, 4.40, 'Decoupled Branches\nCls branch  |  Reg branch',
         '#B39DDB'),
        (hx, 3.15, 'Focal Loss ★  (α=0.25, γ=2.0)\n+ CIoU Regression Loss',
         '#EF9A9A'),
        (hx, 2.10, 'Predictions\ncls · bbox · conf',
         '#80CBC4'),
    ]
    for x, y, lbl, clr in head:
        h = 0.60 if '\n' in lbl else 0.42
        draw_box(ax, x, y, 4.8, h, lbl, color=clr, fontsize=8.5)

    for i in range(len(head) - 1):
        _, y1, _, _ = head[i]
        _, y2, _, _ = head[i + 1]
        draw_arrow(ax, hx, y1 - 0.32, hx, y2 + 0.32)

    # ═══════════════════════════════════════════════
    #  Cross-connections: Backbone → BiFPN Neck
    # ═══════════════════════════════════════════════
    # P3 (80×80, 128ch) → Align in neck
    draw_arrow(ax, bx + 1.85, 5.85, 6.1, 8.10, color='#1565C0', lw=1.5)
    ax.text(4.6, 7.2, 'P3\n128ch', ha='center', fontsize=7.5,
            color='#1565C0', style='italic')

    # P4 (40×40, 256ch) → Align in neck
    draw_arrow(ax, bx + 1.85, 4.05, 6.1, 7.70, color='#1565C0', lw=1.5)
    ax.text(4.6, 5.9, 'P4\n256ch', ha='center', fontsize=7.5,
            color='#1565C0', style='italic')

    # P5 (20×20, 512ch) → Align in neck
    draw_arrow(ax, bx + 1.85, 2.25, 6.1, 7.30, color='#1565C0', lw=1.5,
               curved=True)
    ax.text(4.2, 4.0, 'P5\n512ch', ha='center', fontsize=7.5,
            color='#1565C0', style='italic')

    # ═══════════════════════════════════════════════
    #  Cross-connections: Neck → Head
    # ═══════════════════════════════════════════════
    draw_arrow(ax, nx + 2.45, 2.95, 11.8, 8.00, color='#2E7D32', lw=1.5)
    draw_arrow(ax, nx + 2.45, 2.95, 11.8, 6.70, color='#2E7D32', lw=1.5)
    draw_arrow(ax, nx + 2.45, 2.95, 11.8, 5.40, color='#2E7D32', lw=1.5)
    ax.text(11.0, 7.1, 'P3\n256ch', ha='center', fontsize=7.5,
            color='#2E7D32', style='italic')
    ax.text(11.0, 5.9, 'P4\n256ch', ha='center', fontsize=7.5,
            color='#2E7D32', style='italic')
    ax.text(11.0, 4.8, 'P5\n256ch', ha='center', fontsize=7.5,
            color='#2E7D32', style='italic')

    # ═══════════════════════════════════════════════
    #  Legend
    # ═══════════════════════════════════════════════
    legend_items = [
        ('SPD-Conv\n(lossless downsample)', '#FFF9C4'),
        ('EMA Attention\n(multi-scale channel+spatial)', '#F8BBD0'),
        ('BiFPN\n(bi-directional FPN)', '#C8E6C9'),
        ('Focal Loss\n(class imbalance)', '#EF9A9A'),
    ]
    ax.text(0.5, 1.55, '★  New components vs YOLOv8n baseline:',
            fontsize=9, weight='bold', color='#333')
    for i, (lbl, clr) in enumerate(legend_items):
        x_pos = 1.8 + i * 4.3
        draw_box(ax, x_pos, 0.85, 3.8, 0.60, lbl, color=clr, fontsize=8)

    plt.tight_layout(pad=0.5)
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor='#F4F6F9')
    plt.close()
    print(f"[+] Architecture diagram saved → {save_path}")


if __name__ == '__main__':
    build_architecture_diagram()