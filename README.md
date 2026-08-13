# Do Self-Supervised Vision Features Resist Shortcut Learning?

**A controlled comparison of supervised, self-supervised, and contrastively-pretrained
vision backbones under the Waterbirds spurious-correlation benchmark.**

## Research question

Supervised CNNs are known to latch onto spurious correlations when a
non-causal feature is easier to learn than the true one — the canonical
example being bird classifiers that learn to recognize *water vs. land
backgrounds* instead of birds. Self-supervised foundation models like
DINOv2 are widely believed to learn more object-centric representations
(their attention maps famously highlight object boundaries with zero
segmentation supervision). This project asks: **does that intuition
actually hold up under a rigorous shortcut-learning test, and does it make
downstream debiasing cheaper?**

We compare four frozen backbones — supervised ResNet-50, supervised ViT,
self-supervised DINOv2, and CLIP — using only a linear probe on top of each
(no fine-tuning), and measure both **average accuracy** and **worst-group
accuracy** (Sagawa et al., 2020) on the Waterbirds benchmark, backed by a
direct interpretability ablation (masking the bird vs. masking the
background) that quantifies shortcut reliance rather than just visualizing
it.

## Why this question, and why this benchmark

Worst-group accuracy is the standard metric in the spurious-correlation
literature specifically because average accuracy hides the problem: a
model that's 95% correlated-shortcut and 5% causal-signal will still score
high on average while failing badly on the minority groups where the
shortcut and the label disagree. Waterbirds is the canonical benchmark for
this exact failure mode (Sagawa et al., *"Distributionally Robust Neural
Networks for Group Shifts,"* ICLR 2020) — birds cropped from CUB-200-2011,
composited onto land/water backgrounds with a deliberate 95%/5%
label-background correlation in training data and no correlation at test
time.

## Method

1. **Backbones (all frozen):** `resnet50` (supervised, ImageNet-1k),
   `vit_b16` (supervised, ImageNet-1k), `dinov2_vitb14` (self-supervised,
   Meta AI), `clip_vitb16` (image-text contrastive, OpenAI weights).
2. **Probe:** a single `nn.Linear` layer trained on cached frozen features
   — isolates what the pretrained representation already encodes from what
   a sufficiently large head could learn to paper over.
3. **Model selection:** checkpoint chosen by *validation worst-group
   accuracy*, not validation average accuracy — selecting on average would
   silently favor an already-shortcut-reliant checkpoint.
4. **Metrics:** average accuracy, worst-group accuracy, and the gap between
   them, each averaged across 3 seeds with reported std.
5. **Interpretability:** Grad-CAM (ResNet) / attention rollout (ViT family)
   for qualitative comparison, plus a **background-masking ablation** —
   masking out the bird (background-only input) vs. masking out the
   background (bird-only input) — that turns "the attention map looks more
   object-centric" into a number: how much test accuracy survives when the
   model can *only* see the background.
6. **Stretch goal:** does a cheap group-reweighting debiasing method close
   the average/worst-group gap faster on foundation-model features than on
   supervised-CNN features?

## Results

_Populate this section after running the experiments — see "Running the
experiments" below. Expected artifacts:_

| Backbone | Avg. accuracy | Worst-group accuracy | Gap |
|---|---|---|---|
| ResNet-50 (supervised) | — | — | — |
| ViT-B/16 (supervised) | — | — | — |
| DINOv2 ViT-B/14 (self-supervised) | — | — | — |
| CLIP ViT-B/16 | — | — | — |

_(table auto-generated at `results/summary_table.csv`; bar chart at
`results/avg_vs_worst_group_accuracy.png`, both produced by
`scripts/aggregate_results.py`)_

<!-- TODO: add the Grad-CAM / attention-rollout comparison figure once generated -->
<!-- TODO: add the background-masking ablation table once generated -->

## Repository structure

```
data/
  waterbirds_dataset.py         # PyTorch Dataset, group-id logic
  download_waterbirds.sh        # fetches the dataset (run outside sandboxed envs)
models/
  backbones.py                  # frozen feature extractors for all 4 backbones
interpretability/
  gradcam.py                    # Grad-CAM, from scratch, for the CNN backbone
  attention_rollout.py          # attention rollout for the 3 ViT-family backbones
  background_masking_ablation.py # quantitative shortcut-reliance metric
train_linear_probe.py           # trains + evaluates one backbone x seed
scripts/
  run_all_experiments.sh        # loops over all backbones x seeds
  aggregate_results.py          # mean +/- std table + headline bar chart
configs/default.yaml            # documents default hyperparameters
results/                        # summary.csv, summary_table.csv, figures (generated)
```

## Running the experiments

This was scaffolded in a network-restricted sandbox and has **not** been
run end-to-end there (it can't reach the dataset host or pretrained-weight
servers). Run it on Colab or a local machine with GPU + normal internet
access:

```bash
pip install -r requirements.txt

# 1. Download the dataset (~1.1GB)
bash data/download_waterbirds.sh ./data/waterbirds

# 2. Run everything (4 backbones x 3 seeds) and produce the summary table + figure
bash scripts/run_all_experiments.sh ./data/waterbirds/waterbird_complete95_forest2water2

# 3. (optional) Background-masking ablation, once you have a trained probe
#    checkpoint and the CUB-200-2011 segmentation masks
python interpretability/background_masking_ablation.py \
  --backbone resnet50 \
  --data_root ./data/waterbirds/waterbird_complete95_forest2water2 \
  --seg_root /path/to/CUB_200_2011/segmentations \
  --probe_ckpt results/resnet50_seed0_probe.pt
```

A single Colab T4 GPU is enough — probes train in seconds once features
are extracted; feature extraction (4 backbones × ~11.8k images) is the
slower step but still fits comfortably in a Colab session.

## Status / honesty about what's implemented vs. scaffolded

- ✅ Dataset loader, all 4 backbone wrappers, linear-probe training +
  worst-group evaluation, results aggregation — implemented and ready to
  run.
- ✅ Grad-CAM — implemented from scratch and self-contained.
- ⚠️ Attention rollout — implemented, but ViT internals differ slightly
  across torchvision / DINOv2 / open_clip; **verify `get_attn_modules()`
  against each model's actual module tree** (`print(model)`) before
  trusting its output for the write-up. This is flagged explicitly in the
  file's docstring.
- ⚠️ Background-masking ablation requires the CUB-200-2011 segmentation
  masks (downloaded separately, not bundled with the Waterbirds release);
  the script skips images it can't find a mask for and reports how many
  were skipped, rather than silently producing a misleading number.
- ⬜ Stretch goal (group-reweighting debiasing comparison) — not yet
  implemented; natural next step once the baseline table above is filled
  in.

## References

- Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). *Distributionally
  Robust Neural Networks for Group Shifts: On the Importance of Regularization
  for Worst-Case Generalization.* ICLR.
- Oquab, M. et al. (2023). *DINOv2: Learning Robust Visual Features without
  Supervision.* Meta AI.
- Radford, A. et al. (2021). *Learning Transferable Visual Models From
  Natural Language Supervision.* (CLIP) OpenAI.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep
  Networks via Gradient-based Localization.* ICCV.
- Abnar, S., & Zuidema, W. (2020). *Quantifying Attention Flow in
  Transformers.* ACL.
