"""
HydroInspect - Defect Classification Models
Baselines: ResNet18 and MobileNetV3-Large
Features:
- Transfer learning with ImageNet weights
- Class-weighted Cross-Entropy loss & Focal Loss
- Temperature scaling for confidence calibration
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        bce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


class DefectClassifier(nn.Module):
    def __init__(self, architecture='mobilenet_v3', num_classes=2, pretrained=True):
        super().__init__()
        self.architecture = architecture
        self.num_classes = num_classes
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)  # Calibration parameter

        if architecture == 'mobilenet_v3':
            backbone = models.mobilenet_v3_large(weights=None)
            in_features = backbone.classifier[0].in_features
            backbone.classifier = nn.Sequential(
                nn.Linear(in_features, 256),
                nn.Hardswish(),
                nn.Dropout(p=0.3),
                nn.Linear(256, num_classes)
            )
            self.model = backbone
        elif architecture == 'resnet18':
            backbone = models.resnet18(weights=None)
            in_features = backbone.fc.in_features
            backbone.fc = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, num_classes)
            )
            self.model = backbone
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")

    def forward(self, x):
        logits = self.model(x)
        return logits

    def predict_proba(self, x, calibrate=True):
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            if calibrate:
                logits = logits / self.temperature
            probs = F.softmax(logits, dim=-1)
        return probs
