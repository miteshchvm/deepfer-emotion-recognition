"""Grad-CAM visual explanations for DeepFER models (no external CAM library)."""
from __future__ import annotations

import cv2
import numpy as np
import torch


def target_layer(model: torch.nn.Module, arch: str):
    """Return the last convolutional feature map used for Grad-CAM."""
    if arch == "deepfer_cnn":
        return model.features[29]  # ReLU after the last conv block (256 x 3 x 3)
    if arch == "resnet18":
        return model.layer4[-1]  # last BasicBlock (512 x 3 x 3 at 96 px)
    if arch == "mobilenet_v3_small":
        return model.features[12]  # last inverted-residual block (576 x 3 x 3)
    if arch == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Unknown architecture for Grad-CAM: {arch}")


def compute_gradcam(model: torch.nn.Module, x: torch.Tensor, arch: str,
                    target_class: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute a Grad-CAM heat map for one image tensor ``x`` of shape (1, C, H, W).

    Returns ``(cam, probs)`` where ``cam`` is a normalised HxW float map in [0, 1]
    and ``probs`` is the softmax probability vector.  Gradients are taken with
    respect to the stored activation via ``torch.autograd.grad`` (no backward
    hooks), which is robust to in-place ReLU layers.
    """
    model.eval()
    layer = target_layer(model, arch)
    store: dict[str, torch.Tensor] = {}

    def _hook(_m, _inp, out):
        store["act"] = out

    handle = layer.register_forward_hook(_hook)
    try:
        x = x.detach().clone().requires_grad_(False)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())
        score = logits[0, target_class]
        grad = torch.autograd.grad(score, store["act"], retain_graph=False)[0]
        act = store["act"].detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)  # global-average-pooled gradients
        cam = torch.relu((weights * act).sum(dim=1))[0]
        span = cam.max() - cam.min()
        cam = (cam - cam.min()) / (span + 1e-12) if float(span) > 1e-12 else torch.zeros_like(cam)
        return cam.detach().cpu().numpy().astype(np.float32), probs.astype(np.float32)
    finally:
        handle.remove()


def overlay_cam(image, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay a Grad-CAM heat map on an image (PIL image or uint8 RGB array)."""
    if hasattr(image, "convert"):
        img = np.asarray(image.convert("RGB"), dtype=np.float32)
    else:
        img = np.asarray(image, dtype=np.float32)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
    h, w = img.shape[:2]
    c = cv2.resize(np.asarray(cam, dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    c = np.clip(c, 0, 1)
    heat = cv2.applyColorMap(np.uint8(255 * c), cv2.COLORMAP_JET)[:, :, ::-1].astype(np.float32)
    out = (1.0 - alpha) * img + alpha * heat
    return np.uint8(np.clip(out, 0, 255))
