"""Readers for the probability cache written by evaluate.py --cache (val-94; plus hires_native_train on train-379).

Layout: /scratch/users/pavijain/cs230_final/cache/<name>/ + manifest.json.
  Names: hires_native, hires_hflip, hires_vflip, hires_hvflip, hires_last, baseline512_up, unet_40ep_anygpu,
  hires_native_train. Plain-tag symlinks point to the same dirs, e.g. highres_native -> hires_native.
  512squash dirs : logits512.npz -> {stem: float32 [4,512,512]}. native_probs_from_logits512 applies exactly the
                   harness bilinear upsample (align_corners=False) + softmax.
  native views   : <stem>_logits.npy float16 [4,H,W] LOGITS (P0 default; exact copy of the fp16-autocast output on
                   CUDA) -> probs = softmax(float32(logits)); load_logits() returns them directly (finite log-probs).
  other native   : <stem>.npy float16 [4,H,W] softmax, or legacy/aux <stem>.npz with q uint8 [4,H,W].
                   Dequantisation of uint8 (PI/adversary-a rule, used for EVERY u8 source): p = (q + 0.5) / 256,
                   renormalised over classes. This avoids log(0); argmax ties from rounding can remain.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CACHE = Path("/scratch/users/pavijain/cs230_final/cache")


def native_probs_from_logits512(l512, H, W):
    l = torch.from_numpy(np.asarray(l512, np.float32))[None]
    return torch.softmax(F.interpolate(l, size=(H, W), mode="bilinear", align_corners=False), 1)[0].numpy()


def dequant_u8(q):
    p = (q.astype(np.float32) + 0.5) / 256.0
    return p / p.sum(0, keepdims=True)


def load_probs(tag, stem, H=None, W=None, _memo={}):
    """Returns float32 [4,H,W] probabilities at native resolution."""
    d = CACHE / tag
    f = d / f"{stem}_logits.npy"
    if f.exists():
        return torch.softmax(torch.from_numpy(np.load(f).astype(np.float32)), 0).numpy()
    f = d / f"{stem}.npy"
    if f.exists():
        return np.load(f).astype(np.float32)
    f = d / f"{stem}.npz"
    if f.exists():
        return dequant_u8(np.load(f)["q"])
    if tag not in _memo:
        _memo.clear()
        _memo[tag] = np.load(d / "logits512.npz")
    assert H is not None and W is not None, "native H,W needed for 512 logits"
    return native_probs_from_logits512(_memo[tag][stem], H, W)


def load_logits(tag, stem):
    """float32 [4,H,W] logits for native-view caches (None if this cache stores probabilities)."""
    f = CACHE / tag / f"{stem}_logits.npy"
    return np.load(f).astype(np.float32) if f.exists() else None
