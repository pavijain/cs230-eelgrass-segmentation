# Architectural track — plan v1, 2026-12-04 21:12:00 PST (user directive: a meaningful architectural contribution on top of the native U-Net)

## Shared design (all heads): frozen-backbone refinement
Backbone f_θ = unet_higher_resolution_model/best.pt, FROZEN (eval mode, BN stats frozen, no grad). Exposed features (native-res input x ∈ R^{3×H×W}):
  e1 (32ch, H), e2 (64, H/2), e3 (128, H/4), e4 (256, H/8), b (512, H/16), d4 (256, H/8), d3 (128, H/4), d2 (64, H/2), d1 (32, H), z = head(d1) (4ch logits, H).
A new module g_φ produces refined logits z' = z + Δ_φ(·); ONLY φ is trained. Zero-initialise the last layer of Δ, so that at step 0 z' = z exactly (training starts from the high-res model's predictions; no degradation at init).
Training (identical for every head and control; owned by worker2's harness, code/train_heads.py): train-379 native patches, the same R sampler as worker2's (rare-class edge-centred + blade-centred), same loss as the backbone (CE + 0.5 Dice), AdamW, fixed steps, flips augmentation, fp16, 2 seeds; selection by native val mIoU at a FIXED, equal set of evaluation steps (log the count = val looks); full native val inference.
Heads implement: class Head(nn.Module): forward(x, feats: dict) -> z' (4×H×W). Register in code/heads/__init__.py.

## Matched controls (the architectural claim is only vs these)
K0 high-res model as is. K1 M1 logit bias (calibration only: 3 parameters). K2 "head-only retrain": re-train ONLY the final 1×1 conv on d1 (132 params) with the same pipeline → isolates "extra training of the classifier / recalibration" from architecture. K3 parameter-matched plain residual head: the same parameter count as the candidate, plain conv stack on [d1, z], no gating/branching/hierarchy → isolates the specific mechanism from "more parameters". K4 worker2's continued-training control C (whole network unfrozen).
A candidate's contribution = Δ vs K3 (mechanism) and vs K1/K2 (not just calibration), with the shoot-bootstrap CI + 2-seed spread.

## Candidate mechanisms (evidence status per pub-strategist review: PENDING)
A1 Residual error-correction head with native colour (adversary-b). Δ = Conv([d1, z, x, local colour stats]); tests whether native RGB/texture beyond the backbone's features corrects systematic errors. Ablation: −RGB.
A2 Gated multi-scale decoder fusion (worker3). Upsample {d1,d2,d3,d4} to H, project each to 32 ch, per-pixel softmax gate α_s(x) = softmax_s(w_s·[projections]), fused F = Σ_s α_s P_s, Δ = Conv(F). Mechanism: lets the model use coarse context to decide healthy vs epi/algae where fine features are ambiguous. Ablation: uniform α (no gate) = K3-like. Close prior work: hierarchical multi-scale attention (Tao et al. 2020), attention-to-scale (Chen et al. 2016) — verify.
A3 Thin-structure / small-component branch with learned override gate (adversary-a). A full-resolution, no-downsampling branch (dilated 3×3 convs, dilation 1,2,4,8, 32 ch) on [x, e1, d1] predicting rare-class logits for {2,3}, and a gate γ(x) ∈ [0,1] (sigmoid conv) mixing it into z: z'_c = z_c + γ·Δ_c for c ∈ {2,3}. Target: algae and 5–25 px components (recall .35). Ablation: γ ≡ 1; branch without e1/x.
A4 Hierarchical biological-surface head (PI spec; implementer: worker1 after P0a, else worker2). Factorise the label tree: blade vs background → (healthy vs covered | blade) → (algae vs other epiphyte | covered):
   p(1) = 1 − σ(u), p(0) = σ(u)(1 − σ(v)), p(2) = σ(u)σ(v)σ(w), p(3) = σ(u)σ(v)(1 − σ(w)),
   u, v, w = scalar maps from a small head on [d1, z] (initialised so the induced distribution ≈ softmax(z); e.g. fit u,v,w from z log-odds, plus a zero-initialised residual). Loss = CE on the induced 4-class distribution + auxiliary BCE on each node (v on blade pixels only, w on covered pixels only). Motivation: the dominant errors are healthy↔covered decisions (INDEX 18) with a systematic bias (INDEX 19); the tree gives the covered-vs-healthy decision its own calibrated logit, independent of the trivial background decision. Ablation: the same head with a flat softmax (= K3).
Expected effect sizes: literature suggests ≤ ~1 pp for refinement add-ons on strong models (pub-strategist), and the epi gap is near the 1-px label floor (INDEX 20); the realistic target is algae IoU, small-component recall and coverage bias.

## Overhead analysis: report params(φ), extra FLOPs/pixel, measured inference time vs K0.

## Harness hyper-parameters — DECLARED 2026-12-04 21:21:42 PST (before any head run; identical for every head and control)
AdamW lr 1e-3, wd 1e-2, 100-step linear warm-up then cosine to 0; 3,000 steps × batch 8 × 512² native patches with context margin; R-sampler; CE + 0.5 Dice (+ head aux loss if defined); fp16; frozen backbone (eval mode); seeds {0,1}; val evals at steps {750,1500,2250,3000} (K=4) + step-0 identity check (must equal 0.82421 ± 1e-4); selection = max native val mIoU; last-step metrics also reported. Rationale: zero-initialised heads need lr ≫ the 1e-5 backbone fine-tuning lr (worker3: an Adam scalar gate moves ≈ lr per step).

Correction (2026-12-04 21:22:08 PST, worker3): the summed learning rate over 3,000 cosine-decayed steps at 1e-3 is ≈1.5 (not 1.9 as written in messages); still >1, so the decision stands.
