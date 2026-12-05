# Native-Resolution Segmentation of Thin Biological Structures (CS230 Final Project)

Stanford CS230 final project by Pavi Jain. The project segments eelgrass blades and their epiphytes. It looks at how
much accuracy is lost when high-resolution scans are downsampled to 512x512, how errors are distributed (boundaries
and thin structures), and whether native-resolution patch fine-tuning and frozen-backbone refinement heads recover
the lost accuracy.

There are four classes: 0 healthy blade, 1 background (lightbox), 2 algae, 3 other epiphytes.

**The dataset is unpublished and is NOT included** in this repository. That covers images, masks, annotations and
split files. Model checkpoints, logit caches and logs are not included either.

## What is and is not included

Included: training/evaluation code, Slurm job scripts, method/protocol documents, the report LaTeX source, and
aggregate results (`results/aggregate_results.md`). Not included: images, masks, annotations, split files, model
checkpoints, logit caches, logs, and data-derived figures. The dataset is unpublished and was collected by the author.

## Results summary

Validation mIoU at the last step (two values = two seeds); full table in `results/aggregate_results.md`.

| Model | Val mIoU | Test mIoU |
|---|---|---|
| K0 (high-res U-Net, native inference) | 0.8242 | 0.8240 |
| FT + K2 (retrain final 1x1 only, 132 params) | 0.8628 | 0.8664 (post hoc) |
| Train-fitted recalibration on K0 | 0.8457 | - |
| Full fine-tune, 600 steps (7.76M params) | 0.8618 / 0.8621 | 0.8656 / 0.8658 |
| Full fine-tune, 2400 steps | 0.8694 / 0.8679 | 0.8730 / 0.8714 |
| FT + A3 head | 0.8820 / 0.8844 | 0.8855 / 0.8876 (post hoc) |
| FT + K3-in (matched control) | 0.8785 / 0.8782 | 0.8819 / 0.8815 (post hoc) |
| A3 head on frozen K0 (39,271 params; seed 1, step 3000) | 0.8679 | - (val only) |
| K3-in head on frozen K0 (39,428 params; seed 1, step 3000) | 0.8662 | - (val only) |


## Evaluation limitations

- Seed is the unit of replication, and there are few seeds (1-3 per configuration). Refinement heads were trained on a
  single fine-tuned backbone seed.
- Bootstrap confidence intervals resample val/test images only; they do not capture training variance. The validation
  set has only 24 shoots.
- The 78-image test set was scored once for the fine-tuned models under a frozen protocol
  (`methods/TEST78_FROZEN_LIST.md`). Head test results were computed post hoc and are supplementary.
- The direct A3-head-on-frozen-K0 result is a single seed, validation only, and was added late.
- A3 and K3-in differ jointly in receptive field, rare-class-only editing and gating. The gate saturated (gamma ~ 1),
  so no claim is made about gating.
- No claim is made about generalization beyond this dataset.

## Repository layout

| Path | Contents |
|---|---|
| `code/evaluate.py` | Shared evaluation harness. It runs inference in several modes: `512squash` (the resize-to-512 baseline), `native` (full image), flip views, and `tiled`. It also handles optional fp16 logit caches, acceptance tests against reference mIoU values, and per-image metrics. |
| `code/metrics.py` | Confusion-matrix metrics: per-class IoU, mIoU and related quantities. |
| `code/cache_io.py` | Reads and writes cached per-image probabilities and logits. |
| `code/models_registry.py` | Builds and loads the baseline and earlier-project model variants by name. |
| `code/registry_ft.py` | Registers the native fine-tuned checkpoints (arms R/U, seeds) used in the final tables. |
| `code/train_patches.py` | Native-resolution fine-tuning of the high-res U-Net. Arms C (whole images), U (uniform 512x512 patches) and R (patches centred 40% on healthy blade, 60% on rare-class boundary bands and components). The loss is CE + 0.5 soft Dice and training uses AdamW with fp16 AMP. |
| `code/train_heads.py` | Harness for frozen-backbone refinement heads: context-margin crops, training, and validation. |
| `code/heads/` | Evaluated heads: `a3_thin_branch` (A3) and `controls` (K3-in matched plain head, K2 final-layer retrain). The modules `a2_gated_multiscale`, `a2p_scale_attention`, `a4_hierarchical` and `a5_global_context` are exploratory designs that were implemented but **not evaluated** in the report; they stay in this package only because the head registry in `train_heads.py` imports them by name. |
| `code/exploratory/`, `jobs/exploratory/` | Exploratory code **not used for any reported result**: multi-scale inference, fusion of cached predictions, and the script for an earlier architecture overview figure. |
| `results/aggregate_results.md` | Aggregate (non-per-image) results table. |
| `requirements.txt` | Pinned Python dependencies. |
| `code/compare.py`, `code/supp_eval.py`, `code/report_tables.py` | Seed-level comparisons, supplementary evaluation, and the LaTeX/markdown tables in the report. |
| `code/analysis/` | Boundary-band error analysis, fine-tuning, mechanism and test-set tables, and the qualitative figure. |
| `code/fig0_resolution.py`, `code/make_qual_figure.py`, `code/analysis/qual_fig.py` | Report figures (the architecture diagram is drawn in TikZ inside `report/main.tex`). |
| `jobs/*.sbatch` | Slurm job scripts used on Stanford's Sherlock cluster (GPU partition).  |
| `methods/` | Evaluation protocol with dated amendments (`EVAL_PROTOCOL.md`), preregistration (`PREREG_M1_logit_bias.md`), and the frozen test-set model list. These are verbatim, append-only records written during the project and are kept unedited. |
| `report/` | LaTeX source of the final report (`main.tex`, `refs.bib`, `nips_2017.sty`, `figures/`). |

## Environment

- See `requirements.txt`. Python 3.12 (Sherlock: `module load python/3.12.1`), PyTorch 2.6 with CUDA. Mixed precision is fp16 autocast.
- Imports used: `torch`, `numpy`, `scipy`, `pandas`, `PIL` (Pillow), `matplotlib`, `segmentation_models_pytorch`
  (only for one optional registry entry), plus the standard library (`argparse`, `json`, `csv`, `hashlib`, `pathlib`,
  `concurrent`, ...).

## External dependency: the original baseline code (not included)

The scripts import the original project's training code from `~/eelgrass-unet` (`EEL = Path.home() / "eelgrass-unet"`,
which is added to `sys.path`). That code is not part of this repository. To run the scripts, provide a directory at that
path (or edit `EEL`) whose `train_unet.py` exposes:

- `UNet(n_classes=4, base=32)`: a 4-level encoder-decoder U-Net (`torch.nn.Module`). `forward(x)` maps a float image
  tensor `[B,3,H,W]` (values /255, H and W padded to multiples of 16) to logits `[B,4,H,W]`. `train_heads.FrozenUNet`
  re-implements its forward pass and expects the standard submodule layout (encoders e1..e4, bottleneck b,
  decoders d4..d1, final 1x1 conv). Pretrained weights are loaded with a strict `load_state_dict`.
- `segmentation_loss(logits, target)`: cross-entropy + 0.5 x soft Dice.
- `EelgrassDataset`: the 512x512 bilinear-resize dataset used by the baseline (needed only for the `512squash` mode).

Data are expected under `~/eelgrass-unet` as `images/<stem>.png`, `masks/<stem>_mask.tif` (integer labels 0-3), and a
split CSV with a `filename` column and train/val/test assignment.

Model variants that are optional in `models_registry.py` (`boundary_model`, `dgm_model`, `detail_model`, ...) come from
the same original project. They are not needed for the main results.

## Running

All commands run from `code/` on a GPU node. See `jobs/` for the exact invocations and resources used.

```bash
# Evaluate the high-res model at native resolution and cache logits
python evaluate.py --models highres --modes native --cache
# Evaluate the 512x512 baseline in its own (resize) protocol
python evaluate.py --models baseline512 --modes 512squash --cache
# Native patch fine-tuning (arm R, seed 1); see jobs/p2_patch.sbatch and jobs/ft_confirm.sbatch
python train_patches.py --help
# Frozen-backbone refinement heads; see jobs/heads_ft.sbatch
python train_heads.py --help
```

Evaluation rules: seed is the unit of replication, the test set was scored once on a frozen model list
(`methods/TEST78_FROZEN_LIST.md`), and all model and protocol decisions used the validation set only. See
`methods/EVAL_PROTOCOL.md`.

## Report

Build with `pdflatex main && bibtex main && pdflatex main && pdflatex main` in `report/`. Three figures (`fig1_architecture.pdf` also contains a model prediction on an unpublished image),
`fig0_resolution.pdf` and `fig_qual.pdf`, show crops of the unpublished images and are not included. The scripts
that generate them are `code/fig0_resolution.py` and `code/analysis/qual_fig.py`.
