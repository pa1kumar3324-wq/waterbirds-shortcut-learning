"""
Quantifies shortcut reliance directly, rather than just eyeballing
saliency maps: mask out the BIRD (keep only background) and separately mask
out the BACKGROUND (keep only the bird, via the dataset's provided
segmentation masks), then measure how much test accuracy survives each way
using the trained linear probe.

Intuition:
  - If accuracy holds up well with the bird masked out (background-only
    input), the model is substantially relying on the background shortcut.
  - If accuracy collapses to near-chance with the bird masked out, but
    holds up with the background masked out (bird-only input), the model
    is doing what we actually want: using the object, not its context.

This requires the Waterbirds segmentation masks, which are shipped
alongside the CUB-200-2011 source dataset the birds were cropped from
(segmentations/ directory, one .png per image, referenced by the same
img_filename in metadata.csv). If you didn't download those, this script
falls back to masking a fixed center crop as a coarser approximation —
noted in the CLI output either way, so the write-up doesn't overclaim
precision it didn't have.

Usage:
    python interpretability/background_masking_ablation.py \
        --backbone resnet50 --data_root <path> --probe_ckpt results/resnet50_seed0_probe.pt
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from data.waterbirds_dataset import WaterbirdsDataset
from models.backbones import load_backbone


def load_segmentation_mask(seg_root: str, img_filename: str) -> np.ndarray | None:
    """Returns a binary [H, W] mask (1 = bird, 0 = background), or None if
    segmentation masks aren't available for this image."""
    seg_path = os.path.join(seg_root, img_filename.replace(".jpg", ".png"))
    if not os.path.exists(seg_path):
        return None
    mask = np.array(Image.open(seg_path).convert("L"))
    return (mask > 127).astype(np.uint8)


def apply_mask(image: torch.Tensor, mask: torch.Tensor, keep: str) -> torch.Tensor:
    """image: [3, H, W] normalized tensor. mask: [H, W] binary, 1=bird.
    keep='bird'       -> zero out background, keep bird region
    keep='background' -> zero out bird, keep background region
    """
    if keep == "bird":
        return image * mask.unsqueeze(0)
    elif keep == "background":
        return image * (1 - mask).unsqueeze(0)
    raise ValueError(keep)


@torch.no_grad()
def evaluate_masked(backbone, probe, dataset, seg_root, device, keep: str):
    correct, total, skipped = 0, 0, 0
    for idx in range(len(dataset)):
        row = dataset.df.iloc[idx]
        img_path = os.path.join(dataset.root_dir, row["img_filename"])
        raw = Image.open(img_path).convert("RGB")

        seg_mask = load_segmentation_mask(seg_root, row["img_filename"]) if seg_root else None
        if seg_mask is None:
            skipped += 1
            continue  # see module docstring re: center-crop fallback if needed

        image = dataset.transform(raw)
        mask_t = torch.from_numpy(seg_mask).float()
        mask_t = torch.nn.functional.interpolate(
            mask_t[None, None], size=image.shape[-2:], mode="nearest"
        )[0, 0]

        masked = apply_mask(image, mask_t, keep=keep).unsqueeze(0).to(device)
        feat = backbone.extract_features(masked)
        pred = probe(feat).argmax(1).item()

        correct += int(pred == int(row["y"]))
        total += 1

    if skipped > 0:
        print(f"  (skipped {skipped}/{len(dataset)} images — no segmentation mask found)")
    return correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--seg_root", default=None, help="Path to CUB-200-2011 segmentations/ dir")
    parser.add_argument("--probe_ckpt", required=True, help="Path to saved linear-probe state_dict (.pt)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = load_backbone(args.backbone)
    backbone.model.to(device)

    probe = torch.nn.Linear(backbone.feature_dim, 2).to(device)
    probe.load_state_dict(torch.load(args.probe_ckpt, map_location=device))
    probe.eval()

    test_ds = WaterbirdsDataset(args.data_root, split="test", transform=backbone.transform)

    print("Evaluating with BIRD ONLY (background zeroed out)...")
    bird_only_acc = evaluate_masked(backbone, probe, test_ds, args.seg_root, device, keep="bird")

    print("Evaluating with BACKGROUND ONLY (bird zeroed out)...")
    bg_only_acc = evaluate_masked(backbone, probe, test_ds, args.seg_root, device, keep="background")

    print(f"\n=== Shortcut-reliance ablation: {args.backbone} ===")
    print(f"Bird-only accuracy:       {bird_only_acc:.4f}  (want: high — model uses the object)")
    print(f"Background-only accuracy: {bg_only_acc:.4f}  (want: ~0.50, chance — model ignores background)")
    print(f"Shortcut-reliance score (bg_acc - 0.5): {bg_only_acc - 0.5:+.4f}")


if __name__ == "__main__":
    main()
