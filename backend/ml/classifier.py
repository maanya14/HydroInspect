"""Image-level crack classifier architectures and probability-based focal loss."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FocalLoss(nn.Module):
    """Multiclass focal loss computed from the actual target probability."""
    def __init__(self, gamma: float = 2.0, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, targets.long().unsqueeze(1)).squeeze(1)
        pt = log_pt.exp().clamp_min(1e-8)
        loss = -((1.0 - pt).pow(self.gamma)) * log_pt
        if self.class_weights is not None:
            loss = loss * self.class_weights.gather(0, targets.long())
        return loss.mean()


class DefectClassifier(nn.Module):
    """Binary classifier: class 0=Crack, class 1=Non-Crack."""
    SUPPORTED_ARCHITECTURES = ("mobilenet_v3", "resnet18", "efficientnet_b0")

    def __init__(self, architecture="mobilenet_v3", num_classes=2, pretrained=True):
        super().__init__()
        if architecture == "mobilenet_v3":
            weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            net = models.mobilenet_v3_large(weights=weights)
            n = net.classifier[0].in_features
            net.classifier = nn.Sequential(nn.Linear(n, 256), nn.Hardswish(), nn.Dropout(0.3), nn.Linear(256, num_classes))
        elif architecture == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, num_classes))
        elif architecture == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.classifier[-1].in_features, num_classes))
        else:
            raise ValueError(f"Unknown architecture '{architecture}'. Choose one of {self.SUPPORTED_ARCHITECTURES}.")
        self.architecture = architecture
        self.model = net

    def forward(self, x):
        return self.model(x)

    @torch.inference_mode()
    def predict_proba(self, x, temperature=1.0, calibrate=True, **kwargs):
        self.eval()
        return torch.softmax(self(x) / max(float(temperature), 1e-4), dim=1)
