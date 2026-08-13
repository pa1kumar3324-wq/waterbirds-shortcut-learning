#!/usr/bin/env bash
# Downloads and extracts the Waterbirds dataset (Sagawa et al., 2020).
#
# The canonical release is hosted by the WILDS / Group-DRO authors. Run this
# from Colab or any machine with normal internet access (it will NOT work in
# a network-restricted sandbox).
#
# Usage:
#   bash data/download_waterbirds.sh [target_dir]
#
# Result: target_dir/waterbirds_complete95_forest2water2/metadata.csv + images

set -euo pipefail

TARGET_DIR="${1:-./data/waterbirds}"
URL="https://nlp.stanford.edu/data/dro/waterbirds_complete95_forest2water2.tar.gz"

mkdir -p "$TARGET_DIR"
cd "$TARGET_DIR"

echo "Downloading Waterbirds dataset (~1.1 GB) to $TARGET_DIR ..."
curl -L -o waterbirds.tar.gz "$URL"

echo "Extracting..."
tar -xzf waterbirds.tar.gz
rm waterbirds.tar.gz

echo "Done. Dataset is in: $TARGET_DIR/waterbird_complete95_forest2water2/"
echo "Pass that path as --data_root to train_linear_probe.py."
