"""
Aggregates results/summary.csv (one row per backbone x seed, appended by
train_linear_probe.py) into a mean +/- std table per backbone, and produces
the headline bar chart (avg vs worst-group accuracy per backbone).

Usage:
    python scripts/aggregate_results.py --csv results/summary.csv --out_dir results/
"""
from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/summary.csv")
    parser.add_argument("--out_dir", default="results/")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    summary = df.groupby("backbone").agg(
        n_seeds=("seed", "nunique"),
        avg_acc_mean=("avg_acc", "mean"),
        avg_acc_std=("avg_acc", "std"),
        worst_acc_mean=("worst_group_acc", "mean"),
        worst_acc_std=("worst_group_acc", "std"),
        gap_mean=("gap", "mean"),
        gap_std=("gap", "std"),
    ).reset_index()

    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "summary_table.csv")
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved table to {summary_path}")

    # Headline figure: grouped bar chart, avg vs worst-group accuracy per backbone.
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(summary))
    width = 0.35
    ax.bar([i - width / 2 for i in x], summary["avg_acc_mean"], width,
           yerr=summary["avg_acc_std"], label="Average accuracy", capsize=4)
    ax.bar([i + width / 2 for i in x], summary["worst_acc_mean"], width,
           yerr=summary["worst_acc_std"], label="Worst-group accuracy", capsize=4)
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary["backbone"], rotation=20, ha="right")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Shortcut reliance by backbone: avg vs. worst-group accuracy\n(Waterbirds, linear probe on frozen features)")
    ax.legend()
    fig.tight_layout()

    fig_path = os.path.join(args.out_dir, "avg_vs_worst_group_accuracy.png")
    fig.savefig(fig_path, dpi=150)
    print(f"Saved figure to {fig_path}")


if __name__ == "__main__":
    main()
