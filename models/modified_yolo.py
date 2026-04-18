"""
Modified YOLOv8 Architecture — CADI-AI Assignment
Architecture: SPD-Conv + EMA + BiFPN + Decoupled Head

Key modules:
  1. SPD-Conv   — Space-to-Depth strided conv (no info loss from downsampling)
  2. EMA        — Efficient Multi-scale Attention (replaces CBAM at P4/P5)
  3. BiFPN      — Bidirectional Feature Pyramid with learnable fusion weights
  4. C2f_SPD    — C2f bottleneck using SPD instead of stride-2 conv
  5. FocalLoss  — For class imbalance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO


# ──────────────────────────────────────────────
#  1.  SPD-Conv  (Space-to-Depth Convolution)
# ──────────────────────────────────────────────
class SPDConv(nn.Module):
    """
    Space-to-Depth Conv — replaces every stride-2 downsampling layer.
    Rearranges spatial pixels into channel dimension (stride=2 → 4x channels),
    then reduces with a 1x1 conv. This preserves fine-grained spatial info
    that regular stride-2 conv discards — critical for small lesion detection.

    Input : (B, C,  H,   W)
    Output: (B, C', H/2, W/2)   where C' is set by out_channels
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # After space_to_depth with scale=2: channels become in_channels*4
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 4, out_channels, kernel_size=1,
                      stride=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        # Pixel shuffle inverse: split H/W, stack into channels
        B, C, H, W = x.shape
        # Unfold H and W by factor 2
        x = x.view(B, C, H // 2, 2, W // 2, 2)   # B,C,H/2,2,W/2,2
        x = x.permute(0, 1, 3, 5, 2, 4)           # B,C,2,2,H/2,W/2
        x = x.contiguous().view(B, C * 4, H // 2, W // 2)
        return self.conv(x)


# ──────────────────────────────────────────────
#  2.  EMA  (Efficient Multi-scale Attention)
# ──────────────────────────────────────────────
class EMA(nn.Module):
    """
    Efficient Multi-scale Attention (EMA) — Ouyang et al. 2023.
    Splits channels into groups, applies spatial attention at multiple
    kernel sizes in parallel, then recalibrates with channel attention.
    Cheaper than CBAM and captures multi-scale context within one block.

    Used at P4 (256 ch) and P5 (512 ch) in the backbone, and in the neck.
    """
    def __init__(self, channels, groups=8):
        super().__init__()
        # Must be divisible
        self.groups = min(groups, channels)
        assert channels % self.groups == 0, \
            f"EMA: channels={channels} not divisible by groups={self.groups}"

        self.avg_pool   = nn.AdaptiveAvgPool2d(1)
        self.fc         = nn.Sequential(
            nn.Linear(channels, channels // self.groups, bias=False),
            nn.SiLU(),
            nn.Linear(channels // self.groups, channels, bias=False),
            nn.Sigmoid(),
        )
        # Depth-wise conv at two kernel sizes for multi-scale spatial info
        g = channels
        self.dw3 = nn.Conv2d(channels, channels, kernel_size=3,
                             padding=1, groups=g, bias=False)
        self.dw5 = nn.Conv2d(channels, channels, kernel_size=5,
                             padding=2, groups=g, bias=False)
        self.pw  = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)
        self.bn  = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        # Channel attention via global avg pool
        B, C, H, W = x.shape
        gap  = self.avg_pool(x).view(B, C)
        ca   = self.fc(gap).view(B, C, 1, 1)
        x_ca = x * ca

        # Multi-scale spatial attention
        s3   = self.dw3(x_ca)
        s5   = self.dw5(x_ca)
        ms   = self.pw(torch.cat([s3, s5], dim=1))
        ms   = self.act(self.bn(ms))

        return x + ms   # residual


# ──────────────────────────────────────────────
#  3.  C2f with optional SPD downsampling
# ──────────────────────────────────────────────
class BottleneckSPD(nn.Module):
    """Standard bottleneck used inside C2f_SPD."""
    def __init__(self, c):
        super().__init__()
        self.cv1 = nn.Conv2d(c, c, 1, bias=False)
        self.cv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn  = nn.BatchNorm2d(c)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return x + self.act(self.bn(self.cv2(self.cv1(x))))


class C2f_SPD(nn.Module):
    """
    C2f block with SPD downsampling replacing stride-2 conv.
    If stride=2, applies SPDConv before the C2f branches.
    """
    def __init__(self, in_ch, out_ch, n=1, stride=1):
        super().__init__()
        self.stride = stride
        if stride == 2:
            self.down = SPDConv(in_ch, out_ch)
            in_ch = out_ch

        half = out_ch // 2
        self.cv1  = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.cv2  = nn.Conv2d(out_ch + n * half, out_ch, 1, bias=False)
        self.m    = nn.ModuleList([BottleneckSPD(half) for _ in range(n)])
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.SiLU(inplace=True)

    def forward(self, x):
        if self.stride == 2:
            x = self.down(x)
        y = self.cv1(x)
        half = y.shape[1] // 2
        chunks = [y[:, :half], y[:, half:]]
        for m in self.m:
            chunks.append(m(chunks[-1]))
        return self.act(self.bn(self.cv2(torch.cat(chunks, dim=1))))


# ──────────────────────────────────────────────
#  4.  BiFPN — Bidirectional Feature Pyramid
# ──────────────────────────────────────────────
class BiFPNLayer(nn.Module):
    """
    Single BiFPN layer with learnable per-scale fusion weights (fast normalisation).
    Processes three scales: P3 (large), P4 (medium), P5 (small).

    Top-down pass:   P5 → P4_td → P3_td
    Bottom-up pass:  P3_td → P4_out → P5_out

    Each fusion:  out = (w1*x1 + w2*x2 + eps) / (w1+w2+eps)  — always positive.
    """
    def __init__(self, channels):
        super().__init__()
        c = channels
        eps = 1e-4

        # ── Top-down ──
        # Fuse P5_in + P4_in  → P4_td
        self.w_td4 = nn.Parameter(torch.ones(2))
        self.conv_td4 = self._make_conv(c)

        # Fuse P4_td + P3_in  → P3_td
        self.w_td3 = nn.Parameter(torch.ones(2))
        self.conv_td3 = self._make_conv(c)

        # ── Bottom-up ──
        # Fuse P3_td + P4_td + P4_in  → P4_out
        self.w_bu4 = nn.Parameter(torch.ones(3))
        self.conv_bu4 = self._make_conv(c)

        # Fuse P4_out + P5_in  → P5_out
        self.w_bu5 = nn.Parameter(torch.ones(2))
        self.conv_bu5 = self._make_conv(c)

        self.eps = eps
        # EMA at each output to refine cross-scale alignment
        self.ema3 = EMA(c)
        self.ema4 = EMA(c)
        self.ema5 = EMA(c)

    @staticmethod
    def _make_conv(c):
        return nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),  # depthwise
            nn.Conv2d(c, c, 1, bias=False),                        # pointwise
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )

    def _fuse(self, weights, feats):
        """Fast normalised weighted fusion."""
        w = F.relu(weights)  # ensure non-negative
        w = w / (w.sum() + self.eps)
        out = sum(wi * fi for wi, fi in zip(w, feats))
        return out

    def forward(self, p3, p4, p5):
        # Align all to same channel count (assumed equal via align convs in BiFPN)
        h3, w3 = p3.shape[2], p3.shape[3]
        h4, w4 = p4.shape[2], p4.shape[3]

        # ── Top-down ──
        p5_up  = F.interpolate(p5, size=(h4, w4), mode='nearest')
        p4_td  = self.conv_td4(self._fuse(self.w_td4, [p4, p5_up]))

        p4_up  = F.interpolate(p4_td, size=(h3, w3), mode='nearest')
        p3_td  = self.conv_td3(self._fuse(self.w_td3, [p3, p4_up]))

        # ── Bottom-up ──
        p3_dn  = F.avg_pool2d(p3_td, kernel_size=2, stride=2,
                              padding=0, ceil_mode=True)
        # Ensure spatial match
        p3_dn  = F.interpolate(p3_dn, size=(h4, w4), mode='nearest')
        p4_out = self.conv_bu4(self._fuse(self.w_bu4, [p4, p4_td, p3_dn]))

        p4_dn  = F.avg_pool2d(p4_out, kernel_size=2, stride=2,
                              padding=0, ceil_mode=True)
        p4_dn  = F.interpolate(p4_dn, size=p5.shape[2:], mode='nearest')
        p5_out = self.conv_bu5(self._fuse(self.w_bu5, [p5, p4_dn]))

        # EMA refinement at each scale
        return self.ema3(p3_td), self.ema4(p4_out), self.ema5(p5_out)


class BiFPN(nn.Module):
    """
    Full BiFPN: align channels from backbone, then apply N BiFPN layers.
    Input channels from YOLOv8s backbone: P3=128, P4=256, P5=512
    We project all to a unified `channels` before BiFPN layers.
    """
    def __init__(self, in_channels_list, channels=256, num_layers=2):
        super().__init__()
        c3, c4, c5 = in_channels_list
        # Align all three scales to unified channel width
        self.align3 = nn.Sequential(
            nn.Conv2d(c3, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.SiLU(inplace=True)
        )
        self.align4 = nn.Sequential(
            nn.Conv2d(c4, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.SiLU(inplace=True)
        )
        self.align5 = nn.Sequential(
            nn.Conv2d(c5, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.SiLU(inplace=True)
        )
        self.layers = nn.ModuleList(
            [BiFPNLayer(channels) for _ in range(num_layers)]
        )

    def forward(self, p3, p4, p5):
        p3 = self.align3(p3)
        p4 = self.align4(p4)
        p5 = self.align5(p5)
        for layer in self.layers:
            p3, p4, p5 = layer(p3, p4, p5)
        return p3, p4, p5


# ──────────────────────────────────────────────
#  5.  Focal Loss
# ──────────────────────────────────────────────
class FocalLoss(nn.Module):
    """Focal Loss — alpha=0.25, gamma=2.0."""
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        bce   = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        p_t   = torch.exp(-bce)
        focal = self.alpha * (1 - p_t) ** self.gamma * bce
        return focal.mean() if self.reduction == 'mean' else focal.sum()


# ──────────────────────────────────────────────
#  6.  Model Factory
# ──────────────────────────────────────────────
def get_baseline_model(weights='yolov8n.pt'):
    return YOLO(weights)


def get_modified_model(weights='yolov8s.pt'):
    """
    YOLOv8s is the backbone foundation.
    SPDConv, EMA, BiFPN are injected via hooks in train.py.
    """
    return YOLO(weights)


# ──────────────────────────────────────────────
#  7.  Standalone module tests
# ──────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Testing all custom modules ===")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # SPDConv
    x = torch.randn(2, 64, 32, 32).to(device)
    spd = SPDConv(64, 128).to(device)
    out = spd(x)
    assert out.shape == (2, 128, 16, 16), f"SPDConv failed: {out.shape}"
    print(f"[✓] SPDConv:    (2,64,32,32) → {out.shape}")

    # EMA
    x64 = torch.randn(2, 64, 16, 16).to(device)
    ema = EMA(64, groups=8).to(device)
    out = ema(x64)
    assert out.shape == x64.shape
    print(f"[✓] EMA:        {x64.shape} → {out.shape}")

    # C2f_SPD with stride 2
    x_in = torch.randn(2, 128, 32, 32).to(device)
    c2f  = C2f_SPD(128, 256, n=2, stride=2).to(device)
    out  = c2f(x_in)
    assert out.shape == (2, 256, 16, 16), f"C2f_SPD failed: {out.shape}"
    print(f"[✓] C2f_SPD:    (2,128,32,32) → {out.shape}")

    # BiFPN
    p3 = torch.randn(2, 128, 80, 80).to(device)
    p4 = torch.randn(2, 256, 40, 40).to(device)
    p5 = torch.randn(2, 512, 20, 20).to(device)
    bifpn = BiFPN([128, 256, 512], channels=256, num_layers=2).to(device)
    o3, o4, o5 = bifpn(p3, p4, p5)
    assert o3.shape == (2, 256, 80, 80)
    assert o4.shape == (2, 256, 40, 40)
    assert o5.shape == (2, 256, 20, 20)
    print(f"[✓] BiFPN P3:   {p3.shape} → {o3.shape}")
    print(f"[✓] BiFPN P4:   {p4.shape} → {o4.shape}")
    print(f"[✓] BiFPN P5:   {p5.shape} → {o5.shape}")

    # FocalLoss
    fl     = FocalLoss()
    pred   = torch.randn(4, 3).to(device)
    target = torch.zeros(4, 3).to(device); target[0, 1] = 1
    loss   = fl(pred, target)
    print(f"[✓] FocalLoss:  {loss.item():.4f}")
    print("\nAll modules passed.")