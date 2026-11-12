"""Cached inference for the six trained HydroInspect DamSegment checkpoints."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from backend.app.config import CHECKPOINT_DIR, UPLOADS_DIR
from backend.ml.segmenter import build_segmenter


# These values and the order below match SegmentationDataset in
# backend/ml/train_and_evaluate.py exactly.
IMAGE_SIZE = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASS_MAPPING = {"background": 0, "crack": 1, "spalling": 2}
MODEL_DEFINITIONS = {
    "unet": ("U-Net", "segmenter_unet_group1_20261110_164511.pth"),
    "unetpp": ("UNet++", "segmenter_unetpp_group1_20261110_164511.pth"),
    "attention_unet": ("Attention U-Net", "segmenter_attention_unet_group2_20261111_194034.pth"),
    "hybrid_cracktrnet": ("Hybrid CrackTrNet", "segmenter_hybrid_cracktrnet_group2_20261111_194034.pth"),
    "cracktrnet": ("CrackTrNet", "segmenter_cracktrnet_group3_20261109_193837.pth"),
    "combined_cracktrnet": ("Combined CrackTrNet Pipeline", "segmenter_combined_cracktrnet_group3_20261109_193837.pth"),
}


class SegmentationInferenceService:
    """Lazily loads each trained model once per API process."""

    def __init__(self) -> None:
        # Production inference is CPU-only so checkpoints remain portable to
        # Windows machines without an accelerator runtime.
        self.device = torch.device("cpu")
        self._models: dict[str, torch.nn.Module] = {}
        self.normalize = transforms.Normalize(MEAN, STD)

    def available_models(self) -> list[dict[str, Any]]:
        models = []
        for model_id, (display_name, filename) in MODEL_DEFINITIONS.items():
            checkpoint = CHECKPOINT_DIR / filename
            models.append({
                "id": model_id,
                "name": display_name,
                "checkpoint": filename,
                "available": checkpoint.is_file(),
                "loaded": model_id in self._models,
            })
        return models

    def _load_model(self, model_id: str) -> torch.nn.Module:
        if model_id not in MODEL_DEFINITIONS:
            raise ValueError(f"Unknown segmentation model '{model_id}'.")
        if model_id in self._models:
            return self._models[model_id]

        checkpoint_path = CHECKPOINT_DIR / MODEL_DEFINITIONS[model_id][1]
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint is unavailable: {checkpoint_path.name}")

        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
            model = build_segmenter(model_id, num_classes=3, base_filters=16).to(self.device)
            model.load_state_dict(state_dict, strict=True)
            model.eval()
        except Exception as exc:
            raise RuntimeError(f"Could not load {checkpoint_path.name}: {exc}") from exc

        self._models[model_id] = model
        return model

    def predict(self, image_path: Path, model_id: str) -> dict[str, Any]:
        model = self._load_model(model_id)
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as exc:
            raise ValueError("The uploaded file is not a readable image.") from exc

        original_width, original_height = image.size
        # Keep this identical to SegmentationDataset.__getitem__ in training.
        resized = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        tensor = self.normalize(transforms.ToTensor()(resized)).unsqueeze(0).to(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            class_ids = model(tensor).argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        inference_ms = (time.perf_counter() - started) * 1000

        full_mask = cv2.resize(class_ids, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
        artifacts = self._write_artifacts(np.asarray(image), full_mask, model_id)
        pixel_count = int(full_mask.size)
        counts = {name: int(np.count_nonzero(full_mask == class_id)) for name, class_id in CLASS_MAPPING.items()}
        percentages = {name: round((count / pixel_count) * 100, 4) for name, count in counts.items()}
        defect_pixel_count = int(np.count_nonzero(full_mask != CLASS_MAPPING["background"]))
        total_defect_percentage = round((defect_pixel_count / pixel_count) * 100, 4)

        return {
            "model_id": model_id,
            "model_name": MODEL_DEFINITIONS[model_id][0],
            "mask_url": artifacts["mask_url"],
            "overlay_url": artifacts["overlay_url"],
            "defect_percentages": {
                "crack": percentages["crack"],
                "spalling": percentages["spalling"],
                "total_defect": total_defect_percentage,
            },
            "class_pixel_counts": counts,
            "inference_time_ms": round(inference_ms, 2),
            "image_size": {"width": original_width, "height": original_height},
        }

    def _write_artifacts(self, rgb_image: np.ndarray, class_mask: np.ndarray, model_id: str) -> dict[str, str]:
        token = f"segmentation_{model_id}_{uuid.uuid4().hex}"
        mask_path = UPLOADS_DIR / f"{token}_mask.png"
        overlay_path = UPLOADS_DIR / f"{token}_overlay.png"
        # RGB output colors are the same colors used by the training annotations.
        color_mask = np.zeros((*class_mask.shape, 3), dtype=np.uint8)
        color_mask[class_mask == CLASS_MAPPING["crack"]] = (255, 0, 0)
        color_mask[class_mask == CLASS_MAPPING["spalling"]] = (0, 0, 255)
        overlay = rgb_image.copy()
        defect_pixels = class_mask != CLASS_MAPPING["background"]
        overlay[defect_pixels] = (
            rgb_image[defect_pixels].astype(np.float32) * 0.55
            + color_mask[defect_pixels].astype(np.float32) * 0.45
        ).astype(np.uint8)
        Image.fromarray(color_mask).save(mask_path)
        Image.fromarray(overlay).save(overlay_path)
        return {"mask_url": f"/uploads/{mask_path.name}", "overlay_url": f"/uploads/{overlay_path.name}"}
