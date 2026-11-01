"""
HydroInspect - Concrete Dam Defect Segmentation Models
Architectures:
1. Standard U-Net Baseline
2. Attention U-Net (with Attention Gates)
3. HybridCrackTrNet (CNN-Transformer Hybrid Network with Multi-Head Self-Attention)
Losses:
- Dice Loss
- Combined Focal + Dice Loss
- Boundary-Aware Loss
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# LOSS FUNCTIONS
# ==========================================

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1)
        intersection = (probs * targets).sum()
        dice = (2. * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        return 1.0 - dice


class CombinedFocalDiceLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0, dice_weight=0.5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.dice_weight = dice_weight
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_loss = self.alpha * ((1 - p_t) ** self.gamma) * bce
        dice_loss = self.dice(logits, targets)
        return (1.0 - self.dice_weight) * focal_loss.mean() + self.dice_weight * dice_loss


# ==========================================
# 1. STANDARD U-NET BASELINE
# ==========================================

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, base_filters=32):
        super().__init__()
        f = base_filters
        self.enc1 = ConvBlock(in_channels, f)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(f, f * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(f * 2, f * 4)
        self.pool3 = nn.MaxPool2d(2)
        
        self.bottleneck = ConvBlock(f * 4, f * 8)

        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(f * 8, f * 4)
        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(f * 4, f * 2)
        self.up1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(f * 2, f)

        self.head = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        
        b = self.bottleneck(self.pool3(e3))
        
        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        return self.head(d1)


# ==========================================
# 2. ATTENTION U-NET
# ==========================================

class AttentionGate(nn.Module):
    def __init__(self, f_g, f_l, f_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class AttentionUNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, base_filters=32):
        super().__init__()
        f = base_filters
        self.enc1 = ConvBlock(in_channels, f)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(f, f * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(f * 2, f * 4)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(f * 4, f * 8)

        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.ag3 = AttentionGate(f_g=f * 4, f_l=f * 4, f_int=f * 2)
        self.dec3 = ConvBlock(f * 8, f * 4)

        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.ag2 = AttentionGate(f_g=f * 2, f_l=f * 2, f_int=f)
        self.dec2 = ConvBlock(f * 4, f * 2)

        self.up1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.ag1 = AttentionGate(f_g=f, f_l=f, f_int=f // 2)
        self.dec1 = ConvBlock(f * 2, f)

        self.head = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)
        e3_att = self.ag3(g=d3, x=e3)
        d3 = torch.cat([d3, e3_att], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        e2_att = self.ag2(g=d2, x=e2)
        d2 = torch.cat([d2, e2_att], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        e1_att = self.ag1(g=d1, x=e1)
        d1 = torch.cat([d1, e1_att], dim=1)
        d1 = self.dec1(d1)

        return self.head(d1)


# =======================================================
# 3. NOVEL CNN-TRANSFORMER HYBRID (HybridCrackTrNet)
# Captures local crack boundaries via CNN and global
# crack continuity across monoliths via Transformer MHSA.
# =======================================================

class TransformerBottleneck(nn.Module):
    def __init__(self, embed_dim=256, num_heads=4, mlp_dim=512, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # x is (B, C, H, W)
        B, C, H, W = x.shape
        x_flat = x.flatten(2).permute(0, 2, 1)  # (B, N, C) where N = H*W
        
        # Self-Attention block
        norm_x = self.norm1(x_flat)
        attn_out, _ = self.mha(norm_x, norm_x, norm_x)
        x_flat = x_flat + attn_out
        
        # MLP block
        x_flat = x_flat + self.mlp(self.norm2(x_flat))
        
        # Reshape back to (B, C, H, W)
        out = x_flat.permute(0, 2, 1).view(B, C, H, W)
        return out


class HybridCrackTrNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, base_filters=32):
        super().__init__()
        f = base_filters
        # CNN Encoder: captures fine-grained edge and texture details
        self.enc1 = ConvBlock(in_channels, f)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(f, f * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(f * 2, f * 4)
        self.pool3 = nn.MaxPool2d(2)

        # Transformer Bottleneck: models long-range spatial crack trajectories
        self.bottleneck_conv = nn.Conv2d(f * 4, f * 8, kernel_size=1)
        self.transformer1 = TransformerBottleneck(embed_dim=f * 8, num_heads=4, mlp_dim=f * 16)
        self.transformer2 = TransformerBottleneck(embed_dim=f * 8, num_heads=4, mlp_dim=f * 16)

        # Attention-Guided Decoder
        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.ag3 = AttentionGate(f_g=f * 4, f_l=f * 4, f_int=f * 2)
        self.dec3 = ConvBlock(f * 8, f * 4)

        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.ag2 = AttentionGate(f_g=f * 2, f_l=f * 2, f_int=f)
        self.dec2 = ConvBlock(f * 4, f * 2)

        self.up1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.ag1 = AttentionGate(f_g=f, f_l=f, f_int=f // 2)
        self.dec1 = ConvBlock(f * 2, f)

        self.head = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        b = self.bottleneck_conv(self.pool3(e3))
        b = self.transformer1(b)
        b = self.transformer2(b)

        d3 = self.up3(b)
        e3_att = self.ag3(g=d3, x=e3)
        d3 = torch.cat([d3, e3_att], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        e2_att = self.ag2(g=d2, x=e2)
        d2 = torch.cat([d2, e2_att], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        e1_att = self.ag1(g=d1, x=e1)
        d1 = torch.cat([d1, e1_att], dim=1)
        d1 = self.dec1(d1)

        return self.head(d1)
