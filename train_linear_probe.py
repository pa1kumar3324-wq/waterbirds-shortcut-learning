"""
Trains a linear probe (single nn.Linear layer) on top of FROZEN backbone
features, then reports both average accuracy and worst-group accuracy on
the Waterbirds test set.

Worst-group accuracy is the standard metric from Sagawa et al. (2020) for
measuring reliance on spurious correlations: a model that learned to use
background as a shortcut will show high average accuracy but a much lower
score on the minority groups (e.g. waterbirds photographed on land).

Usage:
    python train_linear_probe.py --backbone resnet50 --data_root ./data/waterbirds/waterbird_complete95_forest2water2 --seed 0
    python train_linear_probe.py --backbone dinov2_vitb14 --data_root ... --seed 0

Run once per backbone x seed; results append to results/summary.csv so you
can aggregate mean +/- std across seeds afterward (see scripts/aggregate_results.py).
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.waterbirds_dataset import N_GROUPS, WaterbirdsDataset, group_name
from models.backbones import load_backbone


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract_all_features(backbone, loader, device):
    feats, labels, groups = [], [], []
    for images, y, g in loader:
        images = images.to(device)
        f = backbone.extract_features(images).cpu()
        feats.append(f)
        labels.append(y)
        groups.append(g)
    return torch.cat(feats), torch.cat(labels), torch.cat(groups)


def worst_and_average_accuracy(preds: torch.Tensor, labels: torch.Tensor, groups: torch.Tensor):
    correct = (preds == labels)
    avg_acc = correct.float().mean().item()

    group_accs = {}
    for g in range(N_GROUPS):
        mask = groups == g
        if mask.sum() == 0:
            continue
        group_accs[g] = correct[mask].float().mean().item()

    worst_acc = min(group_accs.values())
    return avg_acc, worst_acc, group_accs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=[
        "resnet50", "vit_b16", "dinov2_vitb14", "clip_vitb16"
    ])
    parser.add_argument("--data_root", required=True, help="Path to waterbird_complete95_forest2water2/")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--results_csv", default="results/summary.csv")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Backbone: {args.backbone} | Seed: {args.seed}")

    backbone = load_backbone(args.backbone)
    backbone.model.to(device)

    train_ds = WaterbirdsDataset(args.data_root, split="train", transform=backbone.transform)
    val_ds = WaterbirdsDataset(args.data_root, split="val", transform=backbone.transform)
    test_ds = WaterbirdsDataset(args.data_root, split="test", transform=backbone.transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Frozen backbone -> extract features once, then train the linear probe
    # on cached features (much faster than re-running the backbone every epoch).
    print("Extracting features (train/val/test)...")
    t0 = time.time()
    X_train, y_train, g_train = extract_all_features(backbone, train_loader, device)
    X_val, y_val, g_val = extract_all_features(backbone, val_loader, device)
    X_test, y_test, g_test = extract_all_features(backbone, test_loader, device)
    print(f"  done in {time.time() - t0:.1f}s | feature dim = {X_train.shape[1]}")

    probe = nn.Linear(backbone.feature_dim, 2).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    X_train, y_train = X_train.to(device), y_train.to(device)
    X_val, y_val, g_val = X_val.to(device), y_val.to(device), g_val.to(device)

    best_val_worst_acc = -1.0
    best_state = None

    for epoch in range(args.epochs):
        probe.train()
        optimizer.zero_grad()
        logits = probe(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()

        probe.eval()
        with torch.no_grad():
            val_preds = probe(X_val).argmax(1)
        _, val_worst_acc, _ = worst_and_average_accuracy(val_preds.cpu(), y_val.cpu(), g_val.cpu())

        # Model selection on VAL worst-group accuracy, not val average — this
        # matters: selecting on average accuracy can pick a checkpoint that's
        # already overfit to the shortcut.
        if val_worst_acc > best_val_worst_acc:
            best_val_worst_acc = val_worst_acc
            best_state = {k: v.clone() for k, v in probe.state_dict().items()}

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"  epoch {epoch:3d} | loss {loss.item():.4f} | val worst-group acc {val_worst_acc:.4f}")

    probe.load_state_dict(best_state)
    probe.eval()
    with torch.no_grad():
        test_preds = probe(X_test.to(device)).argmax(1).cpu()
    test_avg_acc, test_worst_acc, group_accs = worst_and_average_accuracy(test_preds, y_test, g_test)

    print("\n=== Test results ===")
    print(f"Average accuracy:     {test_avg_acc:.4f}")
    print(f"Worst-group accuracy: {test_worst_acc:.4f}")
    print(f"Gap (avg - worst):    {test_avg_acc - test_worst_acc:.4f}")
    for g, acc in sorted(group_accs.items()):
        print(f"  {group_name(g):22s} acc = {acc:.4f}")

    os.makedirs(os.path.dirname(args.results_csv), exist_ok=True)
    write_header = not os.path.exists(args.results_csv)
    with open(args.results_csv, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "backbone", "seed", "avg_acc", "worst_group_acc", "gap",
                *[f"group_{g}_acc" for g in range(N_GROUPS)],
            ])
        writer.writerow([
            args.backbone, args.seed, test_avg_acc, test_worst_acc,
            test_avg_acc - test_worst_acc,
            *[group_accs.get(g, float("nan")) for g in range(N_GROUPS)],
        ])
    print(f"\nAppended results to {args.results_csv}")


if __name__ == "__main__":
    main()
