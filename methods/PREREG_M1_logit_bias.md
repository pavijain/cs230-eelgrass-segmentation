# Preregistration M1 — class-prior logit bias on the high-res model. FROZEN 2026-12-04 ~22:20, BEFORE any high-res probabilities were cached or inspected.
Motivation: INDEX 18–19 (systematic under-segmentation of algae and epi vs healthy; Menon et al. 2021 logit adjustment; Nowozin 2014 argmax is not IoU-optimal).
Model: unet_higher_resolution_model/best.pt, unchanged. Prediction = argmax(log p + b), b = (b0, 0, b2, b3) with background b1 fixed at 0.
Fitting (three variants, all reported):
  M1-train (PRIMARY if a train cache exists): b fitted on TRAIN-379 high-res probabilities (pooled mIoU, coordinate search over a grid of b ∈ {−1.0..+2.0 step 0.1}, 3 sweeps) → applied once to val. No val selection at all. Caveat: train probabilities are fitted data (likely less under-segmented), so this may under-correct.
  M1-xfit: site-stratified, shoot-grouped 2-fold cross-fitting within val-94 (fit on fold A → score fold B, and swap); the reported number = pooled metrics over the out-of-fold predictions. Repeated over 5 fold seeds; report the mean and range.
  M1-insample: fitted on all of val; labelled OPTIMISTIC and never used for claims.
Evaluation: frozen protocol (Amendments 1–3), against the high-res model scored from the SAME cache. Report per-class IoU, healthy IoU (guard −0.5 pp), small-component recall, coverage bias/MAE (coverage should move toward 0 bias).
Success: as in Amendment 3. Seed noise does not apply (no training), so the bootstrap CI is the uncertainty, plus fold-seed range for M1-xfit.
Test-78: M1-train and M1-xfit (b refitted on all of val with the same procedure) are included in the frozen final test list.

## Timestamp correction — appended 2026-12-04 21:10:13 PST (from `date`; guide proposal M17)
The "~21:40 / ~21:50 / ~22:00 / ~22:10 / ~22:20" times in headers above were the PI's estimates and are WRONG; the system clock read 21:10 PST when this note was written. Authoritative order = file mtimes: EVAL_PROTOCOL.md last modified 2026-12-04 21:10:13, PREREG_M1 2026-12-04 21:09:48. No CS230 GPU job had run and no cache existed at either time (squeue/ls verified). From now on, headers quote `date` output.
