"""Custom YOLO-DEW backbone modules used by training and checkpoint loading."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import C2f


class DSConv(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c1, c1, k, padding=k // 2, groups=c1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(),
            nn.Conv2d(c1, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.block(x)


class EMA(nn.Module):
    """Efficient Multi-Scale Attention used by the YOLO-DEW block."""

    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        self.groups = math.gcd(channels, groups)
        gc = channels // self.groups
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(gc, gc, 1)
        self.conv3 = nn.Conv2d(gc, gc, 3, padding=1)
        self.gn = nn.GroupNorm(1, gc)

    def forward(self, x):
        batch, channels, height, width = x.shape
        groups = self.groups
        z = x.reshape(batch * groups, channels // groups, height, width)

        xh = self.pool_h(z)
        xw = self.pool_w(z).transpose(2, 3)
        hw = self.conv1(torch.cat([xh, xw], dim=2))
        ah, aw = torch.split(hw, [height, width], dim=2)

        attended = z * ah.sigmoid() * aw.transpose(2, 3).sigmoid()
        branch1 = self.gn(attended)
        branch2 = self.conv3(z)

        weights = torch.softmax(
            F.adaptive_avg_pool2d(branch1, 1).flatten(1), dim=1
        ).unsqueeze(1)
        features = branch2.flatten(2)
        spatial_gate = (weights @ features).reshape(
            batch * groups, 1, height, width
        )
        return (z * spatial_gate.sigmoid()).reshape(x.shape)


class DSBottleneck(nn.Module):
    def __init__(self, channels: int, shortcut: bool = True):
        super().__init__()
        self.cv1 = DSConv(channels, channels, 3)
        self.cv2 = DSConv(channels, channels, 3)
        self.add = shortcut

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C2f_DSC(C2f):
    """C2f replacement using depthwise-separable bottlenecks and EMA."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(DSBottleneck(self.c, shortcut) for _ in range(n))
        self.ema = EMA(c2)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.ema(self.cv2(torch.cat(y, 1)))
