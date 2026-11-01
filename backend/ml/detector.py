"""
HydroInspect - Multi-Scale Defect Detector
PyTorch Anchor-Free Feature Pyramid Network (FPN) Defect Detector
Classes:
0: Crack
1: Spalling
Outputs:
- Bounding boxes [xmin, ymin, xmax, ymax]
- Class scores [P(Crack), P(Spalling)]
- Confidence scores
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class DefectDetector(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        self.num_classes = num_classes

        # ResNet backbone as feature extractor
        resnet = models.resnet18(weights=None)

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1  # 64 channels
        self.layer2 = resnet.layer2  # 128 channels
        self.layer3 = resnet.layer3  # 256 channels
        self.layer4 = resnet.layer4  # 512 channels

        # FPN Top-down layers
        self.toplayer = nn.Conv2d(512, 128, kernel_size=1, stride=1, padding=0)
        self.latlayer1 = nn.Conv2d(256, 128, kernel_size=1, stride=1, padding=0)
        self.latlayer2 = nn.Conv2d(128, 128, kernel_size=1, stride=1, padding=0)

        # Smooth layers
        self.smooth1 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.smooth2 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)

        # Detection Heads: Class Head + Box Head (dx, dy, dw, dh)
        self.cls_head = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, num_classes, kernel_size=1)
        )
        self.reg_head = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 4, kernel_size=1)
        )

    def forward(self, x):
        # Bottom-up
        c1 = self.relu(self.bn1(self.conv1(x)))
        c1 = self.maxpool(c1)
        c2 = self.layer1(c1)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        # Top-down
        p5 = self.toplayer(c5)
        p4 = self._upsample_add(p5, self.latlayer1(c4))
        p4 = self.smooth1(p4)
        p3 = self._upsample_add(p4, self.latlayer2(c3))
        p3 = self.smooth2(p3)

        cls_p3 = self.cls_head(p3)
        reg_p3 = self.reg_head(p3)

        return cls_p3, reg_p3

    def _upsample_add(self, x, y):
        _, _, H, W = y.size()
        return F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False) + y

    def predict_boxes(self, x, score_thresh=0.45, iou_thresh=0.4):
        self.eval()
        with torch.no_grad():
            cls_out, reg_out = self.forward(x)
            # Sigmoid on classification
            probs = torch.sigmoid(cls_out)  # (B, num_classes, H, W)
            B, C, H, W = probs.shape

            results = []
            for b in range(B):
                batch_boxes = []
                batch_scores = []
                batch_labels = []

                for c in range(C):
                    mask = probs[b, c] > score_thresh
                    if not mask.any():
                        continue
                    ys, xs = torch.where(mask)
                    scores = probs[b, c, ys, xs]

                    for y, x_idx, s in zip(ys, xs, scores):
                        # decode center and scale from feature map to normalized [0, 1]
                        cx = (x_idx.item() + 0.5) / W
                        cy = (y.item() + 0.5) / H
                        # offsets
                        dx = reg_out[b, 0, y, x_idx].item() * 0.1
                        dy = reg_out[b, 1, y, x_idx].item() * 0.1
                        dw = math.exp(reg_out[b, 2, y, x_idx].item() * 0.1) * 0.15
                        dh = math.exp(reg_out[b, 3, y, x_idx].item() * 0.1) * 0.15

                        xmin = max(0.0, cx + dx - dw / 2)
                        ymin = max(0.0, cy + dy - dh / 2)
                        xmax = min(1.0, cx + dx + dw / 2)
                        ymax = min(1.0, cy + dy + dh / 2)

                        batch_boxes.append([xmin, ymin, xmax, ymax])
                        batch_scores.append(s.item())
                        batch_labels.append(c)

                # NMS suppression
                if batch_boxes:
                    keep = self._nms(torch.tensor(batch_boxes), torch.tensor(batch_scores), iou_thresh)
                    filtered = [{
                        "class_id": batch_labels[i],
                        "class_name": "crack" if batch_labels[i] == 0 else "spalling",
                        "confidence": float(batch_scores[i]),
                        "bbox": [round(float(v), 4) for v in batch_boxes[i]]
                    } for i in keep]
                    results.append(filtered)
                else:
                    results.append([])

            return results

    def _nms(self, boxes, scores, iou_thresh):
        if len(boxes) == 0:
            return []
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort(descending=True)
        keep = []
        while order.numel() > 0:
            i = order[0].item()
            keep.append(i)
            if order.numel() == 1:
                break
            xx1 = torch.max(x1[i], x1[order[1:]])
            yy1 = torch.max(y1[i], y1[order[1:]])
            xx2 = torch.min(x2[i], x2[order[1:]])
            yy2 = torch.min(y2[i], y2[order[1:]])
            w = torch.clamp(xx2 - xx1, min=0.0)
            h = torch.clamp(yy2 - yy1, min=0.0)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            inds = torch.where(iou <= iou_thresh)[0]
            order = order[inds + 1]
        return keep
