#!/usr/bin/env bash
# Runs the full backbone x seed grid and aggregates results.
#
# Usage:
#   bash scripts/run_all_experiments.sh /path/to/waterbird_complete95_forest2water2

set -euo pipefail

DATA_ROOT="${1:?Usage: bash scripts/run_all_experiments.sh <data_root>}"
BACKBONES=("resnet50" "vit_b16" "dinov2_vitb14" "clip_vitb16")
SEEDS=(0 1 2)

for backbone in "${BACKBONES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    echo "=== $backbone | seed $seed ==="
    python train_linear_probe.py \
      --backbone "$backbone" \
      --data_root "$DATA_ROOT" \
      --seed "$seed"
  done
done

python scripts/aggregate_results.py --csv results/summary.csv --out_dir results/
