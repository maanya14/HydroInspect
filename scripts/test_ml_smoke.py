"""Fast architecture and one-step optimization smoke tests (no datasets required)."""
from pathlib import Path
import sys

# Direct execution makes ``scripts`` the first import location.  Add the
# repository root dynamically so ``backend`` resolves on Windows, Colab, and
# Linux without an environment-specific PYTHONPATH setting.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from backend.ml.classifier import DefectClassifier, FocalLoss
from backend.ml.segmenter import CombinedFocalDiceLoss, FocalTverskyDiceLoss, build_segmenter


def test_unetpp_spatial_shapes(device):
    """Nested decoder skips must preserve both conventional and odd image sizes."""
    model = build_segmenter("unetpp").to(device).eval()
    for height, width in ((256, 256), (512, 512), (255, 257)):
        with torch.inference_mode():
            logits = model(torch.randn(1, 3, height, width, device=device))
        assert logits.shape == (1, 3, height, width), (height, width, logits.shape)
        print(f"UNet++ spatial forward passed: {height}x{width}")


def main():
    device = torch.device("cpu")
    test_unetpp_spatial_shapes(device)
    classification_input = torch.randn(2, 3, 64, 64, device=device)
    classification_target = torch.tensor([0, 1], device=device)
    for architecture in DefectClassifier.SUPPORTED_ARCHITECTURES:
        model = DefectClassifier(architecture, pretrained=False).to(device)
        logits = model(classification_input)
        assert logits.shape == (2, 2), (architecture, logits.shape)
        FocalLoss(class_weights=torch.ones(2, device=device))(logits, classification_target).backward()
        print(f"classifier forward/backward passed: {architecture}")

    segmentation_input = torch.randn(1, 3, 64, 64, device=device)
    segmentation_target = torch.randint(0, 3, (1, 64, 64), device=device)
    for architecture in ("unet", "unetpp", "attention_unet", "hybrid_cracktrnet", "cracktrnet", "combined_cracktrnet"):
        model = build_segmenter(architecture).to(device)
        logits = model(segmentation_input)
        assert logits.shape == (1, 3, 64, 64), (architecture, logits.shape)
        CombinedFocalDiceLoss()(logits, segmentation_target).backward()
        print(f"segmenter forward/backward passed: {architecture}")
    logits = build_segmenter("unet").to(device)(segmentation_input)
    FocalTverskyDiceLoss()(logits, segmentation_target).backward()
    print("Focal Tversky + Dice smoke test passed")


if __name__ == "__main__":
    main()
