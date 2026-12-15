from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

LABELS = ["No Tumor", "Pituitary", "Glioma", "Meningioma"]
NUM_DISPLAY_CLASSES = len(LABELS)


def is_likely_mri(pil_image: Image.Image) -> tuple[bool, dict]:
    """Heuristic check: brain MRIs are near-grayscale with dark backgrounds.

    Returns (is_mri_like, diagnostics).
    """
    arr = np.asarray(pil_image.convert("RGB"), dtype=np.float32)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        return False, {"reason": "not RGB"}
    chroma = arr.max(axis=-1) - arr.min(axis=-1)
    mean_chroma = float(chroma.mean())
    luma = arr.mean(axis=-1)
    dark_fraction = float((luma < 25).mean())
    diagnostics = {
        "mean_chroma": mean_chroma,
        "dark_fraction": dark_fraction,
    }
    is_mri = mean_chroma < 15 and dark_fraction > 0.05
    return is_mri, diagnostics


def predict_with_probs(model, image_tensor, device):
    model.eval()
    with torch.no_grad():
        logits = model(image_tensor.to(device))
        probs = torch.softmax(logits[:, :NUM_DISPLAY_CLASSES], dim=1)[0].cpu().numpy()
    top_idx = int(probs.argmax())
    return top_idx, probs


def _pil_to_normalized_array(pil_image: Image.Image, size: int = 224) -> np.ndarray:
    resized = pil_image.convert("RGB").resize((size, size))
    return np.asarray(resized, dtype=np.float32) / 255.0


def compute_gradcam(
    model,
    image_tensor,
    target_layer,
    predicted_class: int,
    original_pil: Image.Image,
) -> Image.Image:
    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(
        input_tensor=image_tensor,
        targets=[ClassifierOutputTarget(predicted_class)],
    )[0]
    rgb_image = _pil_to_normalized_array(original_pil)
    overlay = show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)
    return Image.fromarray(overlay)
