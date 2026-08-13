"""
Frozen feature extractors for the four backbones compared in this study:

  - resnet50        : supervised, ImageNet-1k (torchvision)
  - vit_b16          : supervised, ImageNet-1k (torchvision)
  - dinov2_vitb14    : self-supervised, no labels ever (torch.hub, Meta AI)
  - clip_vitb16      : weakly-supervised via image-text contrastive pretraining (open_clip)

All four expose the same interface: `.get_transform()` and
`.extract_features(images) -> Tensor[B, D]`, so downstream code (linear
probe training, Grad-CAM, attention rollout) doesn't need per-backbone
special-casing beyond what's already isolated here.

Every backbone is used FROZEN (no fine-tuning) — only a linear probe is
trained on top. This is intentional: it isolates "what does the pretrained
representation already encode" from "what can a large enough head learn to
paper over," and keeps compute trivial (a single Colab T4 is enough).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torchvision.models as tvm
import torchvision.transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass
class Backbone:
    name: str
    model: nn.Module
    feature_dim: int
    transform: Callable
    # For interpretability: the last conv/attention block to hook into.
    # Populated per-backbone below; used by interpretability/*.py.
    target_layer: nn.Module | None = None
    kind: str = "cnn"  # "cnn" | "vit"

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        out = self.model(images)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.flatten(1)


def _standard_transform(size: int = 224, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    return T.Compose(
        [
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def load_resnet50() -> Backbone:
    net = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
    target_layer = net.layer4[-1]  # last residual block, standard Grad-CAM target
    net.fc = nn.Identity()  # strip classifier -> 2048-d features
    return Backbone(
        name="resnet50_supervised",
        model=net,
        feature_dim=2048,
        transform=_standard_transform(224),
        target_layer=target_layer,
        kind="cnn",
    )


def load_vit_b16() -> Backbone:
    net = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1)
    net.heads = nn.Identity()  # -> 768-d CLS token features
    return Backbone(
        name="vit_b16_supervised",
        model=net,
        feature_dim=768,
        transform=_standard_transform(224),
        target_layer=net.encoder.layers[-1],
        kind="vit",
    )


def load_dinov2_vitb14() -> Backbone:
    # torch.hub download requires internet access — run on Colab / local GPU.
    net = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    return Backbone(
        name="dinov2_vitb14_selfsupervised",
        model=net,
        feature_dim=768,
        # DINOv2's own preprocessing recipe (ImageNet stats, 224x224 patch-multiple).
        transform=_standard_transform(224),
        target_layer=net.blocks[-1],
        kind="vit",
    )


def load_clip_vitb16() -> Backbone:
    import open_clip  # pip install open_clip_torch

    net, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained="openai"
    )
    visual = net.visual
    return Backbone(
        name="clip_vitb16",
        model=visual,
        feature_dim=512,
        transform=preprocess,  # use CLIP's exact published preprocessing
        target_layer=visual.transformer.resblocks[-1] if hasattr(visual, "transformer") else None,
        kind="vit",
    )


BACKBONE_REGISTRY = {
    "resnet50": load_resnet50,
    "vit_b16": load_vit_b16,
    "dinov2_vitb14": load_dinov2_vitb14,
    "clip_vitb16": load_clip_vitb16,
}


def load_backbone(name: str) -> Backbone:
    if name not in BACKBONE_REGISTRY:
        raise ValueError(f"Unknown backbone '{name}'. Choices: {list(BACKBONE_REGISTRY)}")
    backbone = BACKBONE_REGISTRY[name]()
    for p in backbone.model.parameters():
        p.requires_grad = False
    return backbone
