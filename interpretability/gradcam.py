"""
Minimal Grad-CAM implementation (Selvaraju et al., 2017) for the CNN
backbone (ResNet50). For ViT-family backbones (ViT, DINOv2, CLIP), use
attention_rollout.py instead — raw Grad-CAM doesn't map cleanly onto
transformer patch attention.

This is intentionally a from-scratch ~60-line implementation rather than a
dependency on the `pytorch-grad-cam` package: for a research-oriented
project, being able to say (and show, in the write-up) exactly how the
saliency map is computed is worth more than a black-box import — and it's
genuinely this short.

Usage:
    from interpretability.gradcam import GradCAM
    cam = GradCAM(model, target_layer)
    heatmap = cam(image_tensor, class_idx)   # -> [H, W] in [0, 1]
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._activations = None
        self._gradients = None

        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, inp, out):
        self._activations = out.detach()

    def _save_gradients(self, module, grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def __call__(self, image: torch.Tensor, class_idx: int) -> torch.Tensor:
        """image: [1, 3, H, W]. Returns a [H, W] heatmap normalized to [0, 1]."""
        self.model.zero_grad()
        image = image.clone().requires_grad_(True)
        logits = self.model(image)
        score = logits[0, class_idx]
        score.backward()

        # Global-average-pool the gradients -> per-channel importance weights.
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # [1, 1, h, w]
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam
