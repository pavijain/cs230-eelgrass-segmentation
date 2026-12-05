# A5 — Global-context-conditioned correction: DECLARED CONFIGURATION (2026-12-04 21:16:59 PST, before any training; code md5 020b0326e92d99ff7f05d0fc7fb48aa9)
Single config: GlobalContextHead(hidden=64, conv_ch=32, use_global=True); 48,040 params; inputs d1, z (local, 3×3 → RF 3 px of the head) + g(img) ∈ R^516 = [mean bottleneck of the FULL image, mean predicted class composition]. No normalisation. Exact identity at init (all output layers zero-init).
Formulation: h = ReLU(W1 g + c1); β = W_b h; (γ, δ) = W_f h; d̃1 = d1 ⊙ (1+γ) + δ; z' = z + β + C2 ReLU(C1 [d̃1, z]).
Matched control K3-in(A5) = GlobalContextHead(use_global=False, conv_ch=146) (same local path, no global pathway, params matched ±10%; see the run log for the exact count). Also vs K1 (global constant bias) and K2.
Pre-declared signature of a real global-context gain: A5 > K3-in(A5) AND A5 > K3-in(A5)+M1 (equal recalibration); per-image coverage-ratio dispersion (IQR of pred/GT epi coverage across images) shrinks vs both; the gain is not concentrated in a single site.
GATE (Amendment 5 item 3): train only if the per-image oracle bias beats M1-xfit by ≥ 0.3 pp pooled mIoU on the val cache.
Training requirement: g must come from the FULL training image (precomputed per image and per flip with the frozen backbone), never from the patch.
Conflict of interest: designed by the PI; refereed by adversary-a and the guide; control built by worker2.

## Gate revision — 2026-12-04 21:18:22 PST, before any data (adversary-a objections 1–5, adopted; supersedes the oracle-only gate in Amendment 5 item 3)
G1. Per-image oracle b*(img): maximise that image's per-image mIoU (classes present in GT ∪ pred), over the same grid as M1 (b1 = 0, b ∈ {−1..+2 step 0.1}, 2 coordinate sweeps). Reported as an upper bound only.
G2. GATE = PREDICTABLE part: regress b* on image-level features available to A5 without GT (predicted class composition; plus bottleneck PCs if cached, else composition only, which is conservative) by ridge regression, cross-fitted on the SAME site-stratified shoot 2-fold splits as M1-xfit; score the predicted per-image bias vs M1-xfit. A5 trains only if predicted − M1-xfit ≥ 0.3 pp pooled mIoU. If the oracle passes and the predictable part fails, report "variation real but not predictable from image-level features".
G3. Dispersion endpoint recomputed from the cache with blade = {0,2,3}; report the IQR of pred/GT epi coverage for K0, K1, K3-in(A5)+M1 and A5.
G4. Site concentration: leave-one-site-out deltas (A5 − control) must all be > 0, or the gain is labelled site-concentrated.
G5. The guide verifies in code that the training-time g comes from the full image with the SAME flip as the patch.
The gate script is written by the guide and reviewed by adversary-a (the PI designed A5).

## Audit adoption — 2026-12-04 21:19:23 PST (guide A5_audit.md), before any training; code md5 now c36f6c8d (the control no longer instantiates the global modules; parameter counts unchanged: 48,040 / 48,038 / 10,532)
- Holm control = GlobalContextHead(use_global=False, conv_ch=146) (conservative, biases against A5). Secondary control = use_global=False, conv_ch=32 (the identical local path).
- Pre-declared diagnostic: train-vs-val distributions of β and of g's composition part (memorisation risk: 379 descriptors for 37.5k global params).
- Eval: g computed from the same AMP forward as b, z, d1.

## Config revision 2 — 2026-12-04 21:20:08 PST, before any training (pub-strategist flags 1–6)
- DECLARED CHANGE: g is standardised with FIXED (non-learned) per-dimension mean/std computed on the TRAIN-379 descriptors (stored alongside the g cache): g̃ = (g − μ_train)/(σ_train + 1e-6). Reason: ParseNet needed normalisation to combine global and local features; bottleneck means can have very different scales. This adds no parameters and no learned normalisation layer. The control is unaffected (it has no global path).
- NEW CONTROL (zero training, CPU, val cache): per-image Saerens–Latinne–Decaestecker (2002) EM prior adjustment of the frozen model's softmax (train priors from the train cache; EM per image to convergence) → reported as K_EM and K_EM+M1. Interpretation rule: if A5 ≤ K_EM(+M1) within the CI, the gain is label-shift correction, not architecture.
- Reported (never selected) ablations: g = composition only (4-d) vs bottleneck only (512-d).
- Limitations stated a priori: a per-image constant β cannot model along-blade variation (base vs tip); passing the oracle gate is necessary, not sufficient; at val/TTA time g must be computed with the same flip/autocast/padding as in training.
