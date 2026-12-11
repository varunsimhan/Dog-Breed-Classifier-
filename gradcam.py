"""Grad-CAM (Selvaraju et al., 2017): highlights the image regions that drove a prediction.

Useful in a veterinary setting -- a clinician can check that the model looked at the
dog (head, coat, ears) and not at the background, a leash or a watermark.
"""
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        # Tensor-level hook (instead of module backward hooks) -> safe with in-place ReLU/SiLU.
        target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, module, inputs, output):
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._on_grad)

    def _on_grad(self, grad):
        self.gradients = grad.detach()

    def __call__(self, x: torch.Tensor, class_idx=None):
        """x: (1,3,H,W) normalised tensor. Returns (cam[H,W] in 0..1, class index, probabilities)."""
        self.model.eval()
        x = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
            idx = int(logits.argmax(dim=1)) if class_idx is None else int(class_idx)
            logits[0, idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), idx, probs


def overlay(pil_img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a 'jet' heat-map (cam in 0..1, same aspect as pil_img) onto the image."""
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    heat = Image.fromarray(heat).resize(pil_img.size, Image.BILINEAR)
    return Image.blend(pil_img.convert("RGB"), heat, alpha)
