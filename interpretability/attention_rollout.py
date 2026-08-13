"""
Attention rollout (Abnar & Zuidema, 2020) for ViT-family backbones
(supervised ViT, DINOv2, CLIP ViT). Aggregates attention weights across all
transformer layers into a single map of "how much does the CLS token
ultimately attend to each patch", which is the standard way to visualize
what a ViT is actually looking at (and is what makes DINOv2's famous
object-boundary attention maps possible in the first place — reproducing
that here, on Waterbirds specifically, is one of the more visually
convincing pieces of evidence for this project's headline claim).

Note: extracting per-layer attention matrices requires hooking each
attention module's softmax output, which differs slightly in variable
naming between torchvision's ViT, DINOv2's ViT (timm-style), and CLIP's ViT
(open_clip). A single hook function that works across all three is
genuinely fiddly — this file hooks torch.nn.MultiheadAttention /
scaled-dot-product-attention calls generically via forward hooks on each
block's attention submodule, which covers all three with minor
`attn_module_getter` customization per backbone (see `get_attn_modules`).

This file is provided as a working skeleton — when you wire it up against
the actual backbone objects, print each backbone's module tree
(`print(model)`) once and confirm `get_attn_modules` is pulling the right
submodules before trusting the output; ViT internals are the one place
across this repo most likely to need a small backbone-specific tweak.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def get_attn_modules(backbone_name: str, model: torch.nn.Module):
    """Returns the list of attention submodules, one per transformer block,
    in forward order. Backbone-specific because module naming differs.
    """
    if backbone_name == "vit_b16_supervised":
        return [layer.self_attention for layer in model.encoder.layers]
    if backbone_name == "dinov2_vitb14_selfsupervised":
        return [block.attn for block in model.blocks]
    if backbone_name == "clip_vitb16":
        return [block.attn for block in model.transformer.resblocks]
    raise ValueError(f"No attention-module mapping defined for '{backbone_name}'")


class AttentionRollout:
    def __init__(self, backbone_name: str, model: torch.nn.Module, discard_ratio: float = 0.9):
        self.model = model
        self.discard_ratio = discard_ratio
        self._attn_maps: list[torch.Tensor] = []

        for attn_module in get_attn_modules(backbone_name, model):
            attn_module.register_forward_hook(self._capture_attention)

    def _capture_attention(self, module, inp, out):
        # torch's MultiheadAttention returns (output, attn_weights) when
        # need_weights=True; many custom ViT attention modules instead expose
        # the weights via an internal attribute after forward(). This hook
        # covers the common case; if a given backbone's attn module doesn't
        # expose weights this way, patch its forward() to stash them on
        # `module._last_attn` and read that here instead.
        if isinstance(out, tuple) and len(out) == 2 and out[1] is not None:
            self._attn_maps.append(out[1].detach())

    @torch.no_grad()
    def __call__(self, image: torch.Tensor, patch_grid_size: int) -> torch.Tensor:
        """image: [1, 3, H, W]. Returns a [patch_grid_size, patch_grid_size]
        rollout map (CLS token's attention to each patch after propagating
        through all layers), normalized to [0, 1].
        """
        self._attn_maps = []
        self.model(image)

        if not self._attn_maps:
            raise RuntimeError(
                "No attention maps captured — this backbone's attention module "
                "doesn't expose weights via the standard (output, attn_weights) "
                "tuple. See the note in _capture_attention()."
            )

        # Average over heads, add identity for the residual connection, then
        # renormalize and chain-multiply across layers (Abnar & Zuidema, eq. 3).
        result = torch.eye(self._attn_maps[0].shape[-1])
        for attn in self._attn_maps:
            attn = attn.mean(dim=1) if attn.dim() == 4 else attn  # avg heads if present
            attn = attn[0]  # batch=1
            flat = attn.flatten()
            n_discard = int(flat.numel() * self.discard_ratio)
            threshold = flat.kthvalue(n_discard).values if n_discard > 0 else -float("inf")
            attn = torch.where(attn >= threshold, attn, torch.zeros_like(attn))

            identity = torch.eye(attn.shape[-1])
            attn = (attn + identity) / 2
            attn = attn / attn.sum(dim=-1, keepdim=True)
            result = attn @ result

        cls_attention = result[0, 1:]  # CLS token's attention to each patch (skip CLS-CLS)
        rollout = cls_attention.reshape(patch_grid_size, patch_grid_size)
        rollout = (rollout - rollout.min()) / (rollout.max() - rollout.min() + 1e-8)
        return rollout
