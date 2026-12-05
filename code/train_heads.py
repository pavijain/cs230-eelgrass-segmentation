#!/usr/bin/env python
"""Frozen-backbone refinement-head harness (owner: worker3). EVAL_PROTOCOL Amendments 4-7, ARCH_PLAN declared settings.

Backbone: unet_higher_resolution_model/best.pt (md5 25e95e54...), strict load, eval mode, no grad, fp16 autocast on CUDA.
FrozenUNet re-implements train_unet.UNet.forward and returns {x, e1, e2, e3, e4, b, d4, d3, d2, d1, z}
(selftest: z == UNet.forward(x) exactly).
Data / R sampler / loss: imported from train_patches.py (worker2; read-only; its md5 is recorded in config.json), so heads
train on exactly the same patch distribution and loss (CE + 0.5 soft Dice with ignore) as the patch arms.
Context-margin crops: each training sample is a (P+2M)^2 canvas centred on the sampler's P x P patch; pixels outside the image
are 0 (the U-Net's own zero padding) and the loss is computed on the inner P x P only (margin and outside-image = IGNORE).
M = smallest of {32, 64, 128} whose inner-patch argmax(z) agrees with full-image argmax(z) on >= 99.9% of pixels on 2 train
images (guide check; run by --stage bench or --stage mcheck, written to <runs>/margin.json, read by stages P and F).
Optimiser: AdamW(lr 1e-3, wd 1e-2) over requires_grad params only; 100-step linear warm-up, cosine to 0; GradScaler.
Stages:   bench : 200 steps per head, step-0 gate eval only, timing backbone forward vs head fwd+bwd (cuda-synchronised).
          P     : 1,000 steps, evals {500, 1000} (+ step-0 gate), seed given (pilot, Amendment 7).
          F     : 3,000 steps (or --steps, declared from the bench rule), evals every 750 (+ step 0), seeds {1,2}.
Step-0 gate: native full-image val-94 mIoU of the untrained head must be 0.82421 +- 1e-4, else exit 3 (identity heads).
Checkpoints: <out>/resume.pt every 250 steps (head, optimiser, scheduler, scaler, all RNG states, step, eval history),
atomically written; a rerun with the same --out resumes automatically. Eval schedule and seeds are unaffected.
Per eval: evals.csv (mIoU, per-class IoU), val_per_image_confusion.npz (one array per eval step), diagnostics.jsonl
(head.diagnostics() if defined; A3 gate stats: mean gamma and fraction gamma > 0.5 over valid val pixels).
Selected checkpoint (max val mIoU over the K evals, step 0 excluded): native val LOGITS cached as
/scratch/.../cache/head_<run>/<stem>_logits.npy (float16 [4,H,W]) + manifest.json  (cache_io.load_probs reads it).
A5: g = [mean b, mean softmax z] of the FULL image; precomputed for all train images x 4 flip states into
cache/a5_g_train.npz (keyed by backbone md5), standardised with train-set mean/std (stored in config and resume.pt).
Test-78 is never read.
"""
import argparse
import csv
import inspect
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
import train_patches as TP  # noqa: E402  (imports train_unet from ~/eelgrass-unet)
from train_unet import UNet  # noqa: E402

SCR = TP.SCR
RUNS = SCR / "runs" / "heads"
CACHE = SCR / "cache"
G_FILE = CACHE / "a5_g_train.npz"
IGNORE = TP.IGNORE
STAGES = {"bench": dict(steps=200, evals=[]),
          "P": dict(steps=1000, evals=[500, 1000]),
          "F": dict(steps=3000, evals=[750, 1500, 2250, 3000])}
WARMUP, LR, WD = 100, 1e-3, 1e-2
CKPT_EVERY = int(os.environ.get("W3_CKPT_EVERY", 250))   # env override for the resume test only
STOP_AT = int(os.environ.get("W3_STOP_AT", 0))            # resume test: simulate preemption after this step
MARGINS = (32, 64, 128)


# ============================================================ frozen backbone
class FrozenUNet(nn.Module):
    """Frozen high-res U-Net exposing all intermediate features (re-implementation of train_unet.UNet.forward)."""

    def __init__(self, path=TP.INIT):
        super().__init__()
        self.net = UNet(n_classes=4, base=32)
        TP.load_init(self.net, path)  # strict=True
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):  # always eval (BN running stats frozen)
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        n = self.net
        e1 = n.enc1(x)
        e2 = n.enc2(n.pool(e1))
        e3 = n.enc3(n.pool(e2))
        e4 = n.enc4(n.pool(e3))
        b = n.bottleneck(n.pool(e4))
        d4 = n.dec4(torch.cat([n.up4(b), e4], 1))
        d3 = n.dec3(torch.cat([n.up3(d4), e3], 1))
        d2 = n.dec2(torch.cat([n.up2(d3), e2], 1))
        d1 = n.dec1(torch.cat([n.up1(d2), e1], 1))
        z = n.head(d1)
        return {"x": x, "e1": e1, "e2": e2, "e3": e3, "e4": e4, "b": b, "d4": d4, "d3": d3, "d2": d2, "d1": d1, "z": z}


def pad16(x):
    h, w = x.shape[-2:]
    return F.pad(x, (0, (-w) % 16, 0, (-h) % 16)), h, w


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")


def feats_at(bb, x, device):
    """Backbone features of x (any size; padded to /16 internally, all features cropped back to x's grid)."""
    xp, h, w = pad16(x)
    with autocast(device):
        f = bb(xp)
    out = {}
    for k, v in f.items():
        s = xp.shape[-1] // v.shape[-1]
        out[k] = v[..., : -(-h // s), : -(-w // s)] if s > 1 else v[..., :h, :w]
    return out


# ============================================================ head registry
def _a3(**kw):
    from heads.a3_thin_branch import ThinBranchHead
    return ThinBranchHead(**kw)


def _a2p(**kw):
    from heads.a2p_scale_attention import ScaleAttentionHead
    return ScaleAttentionHead(**kw)


def _a2p_uniform(**kw):
    from heads.a2p_scale_attention import UniformScaleAverage
    return UniformScaleAverage(**kw)


def _a5(**kw):
    from heads.a5_global_context import GlobalContextHead
    return GlobalContextHead(**kw)


def _a4(**kw):
    from heads.a4_hierarchical import HierarchicalSurfaceHead
    return HierarchicalSurfaceHead(**kw)


class _K3InA3Fallback(nn.Module):
    """INTERIM K3-in(A3) (until worker1's controls.py): A3's inputs [x, e1, d1], A3's trunk (1x1 stem + residual dilated
    3x3 blocks d=1,2,4,8 -> 31 px receptive field), a plain zero-init 1x1 output on all 4 classes; no gate, no branch.
    hidden is chosen so that params are within 10% of A3 (checked in --stage selftest)."""
    name = "k3_a3_fallback"

    def __init__(self, hidden=32):
        super().__init__()
        from heads.a3_thin_branch import _DilBlock
        self.stem = nn.Conv2d(3 + 32 + 32, hidden, 1)
        self.blocks = nn.Sequential(*[_DilBlock(hidden, d) for d in (1, 2, 4, 8)])
        self.out = nn.Conv2d(hidden, 4, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, feats):
        z = feats["z"]
        h = self.blocks(F.relu(self.stem(torch.cat([x.to(feats["d1"].dtype), feats["e1"], feats["d1"]], 1))))
        return z + self.out(h).to(z.dtype)


def _k3_a3_fallback(**kw):
    return _K3InA3Fallback(**kw)


# name -> (constructor, kwargs, needs, trainable, identity_at_init)
#   needs: "ms" = backbone at input scales (0.75,1,1.25) (A2'); "g" = full-image global descriptor (A5)
HEADS = {
    "a3": (_a3, {}, set(), True, True),
    "a3_gate1": (_a3, {"gate": "one"}, set(), True, True),
    "a3_d1only": (_a3, {"inputs": "d1"}, set(), True, True),
    "a2p": (_a2p, {"init": "exact"}, {"ms"}, True, True),
    "a2p_bias6": (_a2p, {"init": "bias6"}, {"ms"}, True, False),
    "a2p_uniform": (_a2p_uniform, {}, {"ms"}, False, False),
    "a5": (_a5, {"use_global": True}, {"g"}, True, True),
    "a4": (_a4, {}, set(), True, True),
}


def register_controls():
    """worker1's code/heads/controls.py contract: CONTROLS = {name: (ctor, kwargs, needs, trainable, identity)};
    ctor(backbone=FrozenUNet, **kwargs) -> nn.Module with forward(x, feats) -> z'."""
    try:
        from heads import controls  # type: ignore
        for k, v in getattr(controls, "CONTROLS", {}).items():
            HEADS[k] = v
        return "heads/controls.py"
    except ImportError as e:
        if "controls" not in str(e):
            raise
        # interim fallbacks (own code), replaced as soon as controls.py exists
        from heads.a2p_scale_attention import K3InA2p
        HEADS.setdefault("k3_a2p", (lambda **kw: K3InA2p(**kw), {}, {"ms"}, True, True))
        HEADS.setdefault("k3_a5", (_a5, {"use_global": False}, set(), True, True))
        HEADS.setdefault("k3_a3", (_k3_a3_fallback, {}, set(), True, True))
        return "fallback (controls.py missing): k3_a2p=K3InA2p, k3_a5=GlobalContextHead(use_global=False)"


def build_head(name, bb):
    ctor, kw, needs, trainable, ident = HEADS[name]
    head = ctor(backbone=bb, **kw) if "backbone" in inspect.signature(ctor).parameters else ctor(**kw)
    return head, needs, trainable, ident


def head_forward(head, needs, bb, x, device, g=None):
    """x: (N,3,H,W) on device. Returns z' (N,4,H,W) in fp32 and the feats dict."""
    f = feats_at(bb, x, device)
    if "ms" in needs:
        from heads.a2p_scale_attention import multiscale_inputs
        f["ms"] = multiscale_inputs(lambda xi: feats_at(bb, xi, device), x)
    if "g" in needs:
        f["g"] = g
    with autocast(device):
        out = head(x, f)
    return out.float(), f


# ============================================================ data with context margin
def margin_batch(data, sampler, B, P, M, rng):
    """Canvas (P+2M)^2 around each sampled P x P patch; outside image = 0 / IGNORE; margin = IGNORE in the target.
    Flip (h, v) applied to the whole canvas (maps inner patch onto itself). Returns x, y, image idx, flip codes."""
    S = P + 2 * M
    xs = np.zeros((B, S, S, 3), np.uint8)
    ys = np.full((B, S, S), IGNORE, np.uint8)
    idx, flips = np.zeros(B, np.int64), np.zeros(B, np.int64)
    for k in range(B):
        i, y0, x0 = sampler()
        img, m = data[i]
        H, W = m.shape
        cy0, cx0 = y0 - M, x0 - M
        sy0, sx0, sy1, sx1 = max(cy0, 0), max(cx0, 0), min(cy0 + S, H), min(cx0 + S, W)
        xs[k, sy0 - cy0:sy1 - cy0, sx0 - cx0:sx1 - cx0] = img[sy0:sy1, sx0:sx1]
        iy1, ix1 = min(y0 + P, H), min(x0 + P, W)
        ys[k, M:M + iy1 - y0, M:M + ix1 - x0] = m[y0:iy1, x0:ix1]
        hf, vf = rng.random() < 0.5, rng.random() < 0.5  # same order/stream semantics as train_patches.flip_pair
        if hf:
            xs[k], ys[k] = xs[k][:, ::-1], ys[k][:, ::-1]
        if vf:
            xs[k], ys[k] = xs[k][::-1], ys[k][::-1]
        idx[k], flips[k] = i, int(hf) + 2 * int(vf)
    x = torch.from_numpy(xs).permute(0, 3, 1, 2).float().div_(255.0)
    return x, torch.from_numpy(ys).long(), idx, flips


def flip_img(img, code):
    if code & 1:
        img = img[:, ::-1]
    if code & 2:
        img = img[::-1]
    return np.ascontiguousarray(img)


def to_x(img, device):
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).to(device).float().div_(255.0)


# ============================================================ A5 global descriptor
@torch.no_grad()
def global_g(bb, img, device):
    from heads.a5_global_context import global_descriptor
    f = feats_at(bb, to_x(img, device), device)
    return global_descriptor(f["b"], f["z"])[0].float().cpu().numpy()


def prepare_g(bb, train, train_fns, device, bb_md5):
    if G_FILE.exists():
        z = np.load(G_FILE)
        if str(z["backbone_md5"]) == bb_md5 and list(z["filenames"]) == list(train_fns):
            return z["g"], z["mu"], z["sd"]
    t0 = time.time()
    g = np.stack([[global_g(bb, flip_img(img, c), device) for c in range(4)] for img, _ in train])  # (N,4,516)
    mu, sd = g.reshape(-1, g.shape[-1]).mean(0), g.reshape(-1, g.shape[-1]).std(0) + 1e-6
    if len(train) == len(TP.read_split()["train"]):  # only cache the full train set
        tmp = G_FILE.with_name(G_FILE.stem + f".tmp{os.getpid()}.npz")
        np.savez(tmp, g=g, mu=mu, sd=sd, filenames=np.array(train_fns), backbone_md5=bb_md5)
        os.replace(tmp, G_FILE)
    print(f"A5 g precomputed for {len(train)} train images x 4 flips in {time.time() - t0:.0f}s", flush=True)
    return g, mu, sd


# ============================================================ margin check (guide)
@torch.no_grad()
def margin_check(bb, train, sampler, device, P, n_img=2, n_patch=16, rng=None):
    """Agreement of argmax z on the inner P x P between canvas-with-margin and full-image inference."""
    res = {}
    imgs = sorted(range(len(train)), key=lambda i: -train[i][1].size)[:1] + [len(train) // 2]
    imgs = imgs[:n_img]
    full = {i: feats_at(bb, to_x(train[i][0], device), device)["z"].argmax(1)[0].cpu().numpy() for i in imgs}
    for M in MARGINS:
        agree = tot = 0
        for i in imgs:
            img, m = train[i]
            H, W = m.shape
            for _ in range(n_patch):
                y0, x0 = int(rng.integers(max(H - P, 0) + 1)), int(rng.integers(max(W - P, 0) + 1))
                S = P + 2 * M
                cv = np.zeros((S, S, 3), np.uint8)
                cy0, cx0 = y0 - M, x0 - M
                sy0, sx0, sy1, sx1 = max(cy0, 0), max(cx0, 0), min(cy0 + S, H), min(cx0 + S, W)
                cv[sy0 - cy0:sy1 - cy0, sx0 - cx0:sx1 - cx0] = img[sy0:sy1, sx0:sx1]
                zc = feats_at(bb, to_x(cv, device), device)["z"].argmax(1)[0].cpu().numpy()
                iy1, ix1 = min(y0 + P, H), min(x0 + P, W)
                a = zc[M:M + iy1 - y0, M:M + ix1 - x0] == full[i][y0:iy1, x0:ix1]
                agree += int(a.sum())
                tot += a.size
        res[M] = agree / max(tot, 1)
        print(f"margin check M={M}: inner-patch argmax agreement vs full image = {res[M]:.5f}", flush=True)
    ok = [M for M in MARGINS if res[M] >= 0.999]
    chosen = ok[0] if ok else MARGINS[-1]
    return chosen, res, imgs


# ============================================================ validation
@torch.no_grad()
def evaluate(head, needs, bb, val, device, g_val=None, cache_dir=None, val_fns=None):
    head.eval()
    per_img = np.zeros((len(val), 4, 4), np.int64)
    gstat = [0.0, 0, 0]  # sum gamma, n, n(gamma > 0.5)
    for k, (img, m) in enumerate(val):
        x = to_x(img, device)
        xp, h, w = pad16(x)
        g = None
        if "g" in needs:
            g = torch.from_numpy(g_val[k]).to(device)[None]
        out, _ = head_forward(head, needs, bb, xp, device, g)
        out = out[..., :h, :w]
        pred = out.argmax(1)[0].cpu().numpy()
        per_img[k] = np.bincount(m.astype(np.int64).ravel() * 4 + pred.ravel(), minlength=16).reshape(4, 4)
        gam = getattr(head, "_gamma", None)
        if gam is not None:
            gm = gam[..., :h, :w].float()
            gstat[0] += float(gm.sum()); gstat[1] += gm.numel(); gstat[2] += int((gm > 0.5).sum())
        if cache_dir is not None:
            np.save(Path(cache_dir) / f"{Path(val_fns[k]).stem}_logits.npy", out[0].half().cpu().numpy())
        del out, x, xp
    head.train()
    conf = per_img.sum(0).astype(np.float64)
    tp = np.diag(conf)
    iou = tp / np.maximum(conf.sum(0) + conf.sum(1) - tp, 1)
    diag = {}
    if gstat[1]:
        diag = {"gamma_mean": gstat[0] / gstat[1], "gamma_frac_gt_0.5": gstat[2] / gstat[1]}
    return {"miou": float(iou.mean()), "iou": iou.tolist()}, per_img, diag


# ============================================================ resumable state
def rng_state(rng_s, rng_a, device):
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "numpy_s": rng_s.bit_generator.state, "numpy_a": rng_a.bit_generator.state, "py": random.getstate(),
            "np_global": np.random.get_state()}


def set_rng_state(st, rng_s, rng_a, device):
    torch.set_rng_state(st["torch"])
    if device.type == "cuda" and st["cuda"] is not None:
        torch.cuda.set_rng_state_all(st["cuda"])
    rng_s.bit_generator.state, rng_a.bit_generator.state = st["numpy_s"], st["numpy_a"]
    random.setstate(st["py"])
    np.random.set_state(st["np_global"])


def atomic_save(obj, path):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_lambda(total):
    def f(step):  # step = number of optimiser steps already taken
        if step < WARMUP:
            return (step + 1) / WARMUP
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - WARMUP) / max(1, total - WARMUP))))
    return f


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# ============================================================ one head run
def run_head(name, a, bb, bb_md5, train, val, train_fns, val_fns, sampler_factory, device, stage, steps, evals, M,
             g_pack, ctrl_src):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    rng_s = np.random.default_rng([a.seed, 1])
    rng_a = np.random.default_rng([a.seed, 2])
    sampler = sampler_factory(rng_s)
    head, needs, trainable, ident = build_head(name, bb)
    head.to(device).train()
    params = [p for p in head.parameters() if p.requires_grad]
    n_par = sum(p.numel() for p in params)
    out = Path(a.out) if a.out else Path(a.root) / f"{stage}_{name}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"head": name, "stage": stage, "seed": a.seed, "steps": steps, "evals": evals, "margin": M, "patch": a.patch,
           "batch": a.batch, "lr": LR, "wd": WD, "warmup": WARMUP, "schedule": "linear warm-up + cosine to 0",
           "n_params": n_par, "needs": sorted(needs), "trainable": trainable, "identity_at_init": ident,
           "backbone_md5": bb_md5, "backbone": a.backbone, "gate_miou": a.gate_miou, "train_patches_md5": TP.md5(TP.__file__), "script_md5": TP.md5(__file__),
           "controls_source": ctrl_src, "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "slurm_job": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename, "torch": torch.__version__,
           "n_train": len(train), "n_val": len(val)}
    g_train = g_val = None
    if "g" in needs:
        g_all, mu, sd = g_pack["train"]
        g_train = (g_all - mu) / sd
        g_val = (g_pack["val"] - mu) / sd
        cfg["g_standardisation"] = "train-set mean/std over 379 images x 4 flips"
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"=== {name} stage={stage} seed={a.seed} params={n_par} needs={sorted(needs)} -> {out}", flush=True)

    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD) if params else None
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps)) if opt else None
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    st = {"step": 0, "hist": [], "best": [-1.0, None], "gate": None, "timing": {"bb": 0.0, "head": 0.0, "n": 0}}
    ck = out / "resume.pt"
    if ck.exists():
        r = torch.load(ck, map_location="cpu", weights_only=False)
        head.load_state_dict(r["head"])
        if opt:
            opt.load_state_dict(r["opt"]); sched.load_state_dict(r["sched"])
        scaler.load_state_dict(r["scaler"])
        set_rng_state(r["rng"], rng_s, rng_a, device)
        sampler.counts = r["sampler_counts"]
        st = r["state"]
        print(f"RESUMED from {ck} at step {st['step']}", flush=True)

    mode = "a" if st["step"] > 0 else "w"
    ev_f = open(out / "evals.csv", mode, newline="")
    ev = csv.writer(ev_f)
    if mode == "w":
        ev.writerow(["step", "candidate", "miou", "iou_healthy", "iou_background", "iou_algae", "iou_epi", "eval_s"])
    tl_f = open(out / "train_log.csv", mode, newline="")
    tl = csv.writer(tl_f)
    if mode == "w":
        tl.writerow(["step", "loss", "lr", "s_per_step", "bb_s", "head_s"])
    dg_f = open(out / "diagnostics.jsonl", mode)
    pi_path = out / "val_per_image_confusion.npz"
    per_img_all = dict(np.load(pi_path)) if (mode == "a" and pi_path.exists()) else {}

    def do_eval(step):
        te = time.time()
        met, per_img, gd = evaluate(head, needs, bb, val, device, g_val)
        dt = time.time() - te
        ev.writerow([step, int(step > 0), f"{met['miou']:.6f}"] + [f"{v:.6f}" for v in met["iou"]] + [f"{dt:.1f}"])
        ev_f.flush()
        per_img_all[f"step{step}"] = per_img
        np.savez_compressed(pi_path, filenames=np.array(val_fns), **{k: v for k, v in per_img_all.items()
                                                                       if k != "filenames"})
        d = {"step": step, **gd}
        if hasattr(head, "diagnostics"):
            d.update(head.diagnostics())
        dg_f.write(json.dumps(d) + "\n"); dg_f.flush()
        msg = f"EVAL {name} step {step} miou {met['miou']:.6f} iou {np.round(met['iou'], 4).tolist()} ({dt:.0f}s) {d}"
        if step > 0:
            st["hist"].append([step, met["miou"], met["iou"]])
            if met["miou"] > st["best"][0]:
                st["best"] = [met["miou"], step]
                torch.save(head.state_dict(), out / "best_head.pt")
                msg += " <- best"
        print(msg, flush=True)
        return met

    if st["step"] == 0 and st["gate"] is None:
        met0 = do_eval(0)
        st["gate"] = met0["miou"]
        if ident and not a.no_gate and not a.n_val:
            if abs(met0["miou"] - a.gate_miou) > TP.GATE_TOL:
                print(f"GATE FAIL {name}: step-0 val mIoU {met0['miou']:.6f} != {a.gate_miou} +- {TP.GATE_TOL}",
                      flush=True)
                sys.exit(3)
            print(f"GATE PASS {name}: step-0 val mIoU {met0['miou']:.6f}", flush=True)
    if not trainable:
        (out / "summary.json").write_text(json.dumps({"head": name, "eval_only": True, "miou": st["gate"]}, indent=2))
        return {"head": name, "eval_only": True, "miou": st["gate"]}

    t_start, acc, tw = time.time(), 0.0, time.time()
    for step in range(st["step"] + 1, steps + 1):
        x, y, idx, flips = margin_batch(train, sampler, a.batch, a.patch, M, rng_a)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        g = torch.from_numpy(g_train[idx, flips]).float().to(device) if g_train is not None else None
        sync(device); t0 = time.perf_counter()
        f = feats_at(bb, x, device)
        if "ms" in needs:
            from heads.a2p_scale_attention import multiscale_inputs
            f["ms"] = multiscale_inputs(lambda xi: feats_at(bb, xi, device), x)
        if g is not None:
            f["g"] = g
        sync(device); t1 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with autocast(device):
            logits = head(x, f)
        loss = TP.seg_loss(logits.float(), y)
        if hasattr(head, "aux_loss"):
            if "valid" in inspect.signature(head.aux_loss).parameters:
                loss = loss + head.aux_loss(y, valid=y != IGNORE)
            elif bool((y == IGNORE).any()):
                raise NotImplementedError(f"{name}.aux_loss must accept valid= (targets contain IGNORE margins)")
            else:
                loss = loss + head.aux_loss(y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        sync(device); t2 = time.perf_counter()
        st["timing"]["bb"] += t1 - t0; st["timing"]["head"] += t2 - t1; st["timing"]["n"] += 1
        acc += loss.item()
        st["step"] = step
        if step == 1:
            print(f"FIRST STEP {name} loss {loss.item():.5f} bb {t1 - t0:.3f}s head {t2 - t1:.3f}s | "
                  f"{TP.gpu_mem(device)}", flush=True)
        if step % a.log_every == 0:
            n = a.log_every
            tl.writerow([step, f"{acc / n:.5f}", f"{sched.get_last_lr()[0]:.3e}", f"{(time.time() - tw) / n:.4f}",
                         f"{st['timing']['bb'] / st['timing']['n']:.4f}", f"{st['timing']['head'] / st['timing']['n']:.4f}"])
            tl_f.flush()
            print(f"{name} step {step} loss {acc / n:.4f} {(time.time() - tw) / n:.3f}s/step lr "
                  f"{sched.get_last_lr()[0]:.2e} | {TP.gpu_mem(device)}", flush=True)
            acc, tw = 0.0, time.time()
        if step in evals:
            do_eval(step)
            tw = time.time()
        if step % CKPT_EVERY == 0 or step == steps:
            atomic_save({"head": head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "scaler": scaler.state_dict(), "rng": rng_state(rng_s, rng_a, device),
                         "sampler_counts": sampler.counts, "state": st}, ck)
        if STOP_AT and step == STOP_AT:
            print(f"SIMULATED PREEMPTION at step {step}", flush=True)
            sys.exit(99)

    tm = st["timing"]
    summ = {"head": name, "stage": stage, "seed": a.seed, "n_params": n_par, "steps": steps, "K": len(st["hist"]),
            "step0_miou": st["gate"], "best_miou": st["best"][0], "best_step": st["best"][1],
            "last": st["hist"][-1] if st["hist"] else None,
            "s_per_step_backbone": tm["bb"] / max(tm["n"], 1), "s_per_step_head_fwd_bwd": tm["head"] / max(tm["n"], 1),
            "backbone_frac": tm["bb"] / max(tm["bb"] + tm["head"], 1e-9), "sampler_counts": sampler.counts,
            "wall_s": time.time() - t_start, "peak_gpu_gb": (torch.cuda.max_memory_allocated() / 2**30)
            if device.type == "cuda" else None}
    if st["hist"] and not a.no_cache:  # cache the SELECTED checkpoint's native val logits
        cdir = (CACHE if Path(a.root) == RUNS else Path(a.root) / "cache") / f"head_{out.name}"
        cdir.mkdir(parents=True, exist_ok=True)
        head.load_state_dict(torch.load(out / "best_head.pt", map_location="cpu", weights_only=True))
        met_b, _, _ = evaluate(head, needs, bb, val, device, g_val, cache_dir=cdir, val_fns=val_fns)
        (cdir / "manifest.json").write_text(json.dumps(
            {"model": f"train_heads {name} stage {stage} seed {a.seed} (selected step {st['best'][1]})",
             "ckpt": str(out / "best_head.pt"), "mode": "native", "split": "val", "n_images": len(val),
             "format": "<stem>_logits.npy float16 [4,H,W] logits", "reader": "cache_io.load_probs",
             "selected_val_miou": st["best"][0], "recheck_miou": met_b["miou"], "config": cfg}, indent=2))
        summ["cache_dir"], summ["cache_recheck_miou"] = str(cdir), met_b["miou"]
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print("DONE", json.dumps(summ), flush=True)
    for fh in (ev_f, tl_f, dg_f):
        fh.close()
    return summ


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=False, help="head name, or comma list (bench), or 'all' (bench)")
    ap.add_argument("--stage", choices=["bench", "P", "F", "mcheck", "selftest"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0, help="override (Stage F reduction declared from the bench rule)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=512)
    ap.add_argument("--margin", type=int, default=0, help="0 = read <runs>/margin.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--root", default=str(RUNS), help="runs root (use a separate root for smoke tests!)")
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--no_gate", action="store_true", help="smoke tests only")
    ap.add_argument("--n_train", type=int, default=0)
    ap.add_argument("--n_val", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--backbone", default=str(TP.INIT), help="frozen backbone state_dict (PI 2026-12-04, Amendment 8.6)")
    ap.add_argument("--gate_miou", type=float, default=None, help="expected step-0 val mIoU of --backbone (required if not the default)")
    a = ap.parse_args()
    torch.set_num_threads(a.workers)
    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    torch.backends.cudnn.benchmark = False
    ctrl_src = register_controls()

    bb = FrozenUNet(a.backbone).to(device)
    bb_md5 = TP.md5(a.backbone)
    if Path(a.backbone).resolve() == Path(TP.INIT).resolve():
        if bb_md5 != TP.INIT_MD5:
            sys.exit(f"backbone md5 {bb_md5} != {TP.INIT_MD5}")
        if a.gate_miou is None:
            a.gate_miou = TP.GATE_MIOU
    elif a.gate_miou is None and a.stage not in ("selftest", "mcheck"):
        sys.exit("--gate_miou is required with a non-default --backbone")
    print(f"backbone {a.backbone} md5 {bb_md5} gate {a.gate_miou}", flush=True)

    if a.stage == "selftest":
        x = torch.rand(1, 3, 96, 80, device=device)
        with torch.no_grad():
            z_ref = bb.net(x)
            z = bb(x)["z"]
        assert torch.equal(z, z_ref), "FrozenUNet.forward != UNet.forward"
        assert not any(p.requires_grad for p in bb.parameters())
        print(f"selftest: FrozenUNet z == UNet.forward z exactly; backbone frozen; controls: {ctrl_src}")
        print("heads:", sorted(HEADS))
        npar = {}
        for nm in sorted(HEADS):
            h, _, _, _ = build_head(nm, bb)
            npar[nm] = sum(p.numel() for p in h.parameters() if p.requires_grad)
        print("trainable params:", npar)
        for x_, k_ in (("a3", "k3_a3"), ("a2p", "k3_a2p"), ("a5", "k3_a5")):
            if x_ in npar and k_ in npar:
                print(f"  {k_} vs {x_}: {npar[k_]} vs {npar[x_]} ({100 * (npar[k_] - npar[x_]) / npar[x_]:+.1f}%)")
        return

    split = TP.read_split()
    train_fns, val_fns = split["train"], split["val"]
    assert not set(val_fns) & set(split["test"])
    index = None
    if not Path(TP.INDEX).is_file():
        TP.build_index(train_fns, Path(TP.INDEX), a.workers)
    index = TP.load_index(Path(TP.INDEX), train_fns)
    tr_sel = list(range(len(train_fns)))
    if a.n_train:
        tr_sel = sorted(tr_sel, key=lambda i: TP.image_px(train_fns[i]))[:a.n_train]
        index = TP.subset_index(index, tr_sel)
    if a.n_val:
        val_fns = sorted(val_fns, key=TP.image_px)[:a.n_val]
    sel_train_fns = [train_fns[i] for i in tr_sel]
    t0 = time.time()
    train = TP.load_many(sel_train_fns, a.workers)
    val = TP.load_many(val_fns, a.workers)
    print(f"loaded {len(train)} train / {len(val)} val in {time.time() - t0:.0f}s; device {device}", flush=True)
    shapes = [m.shape for _, m in train]

    def sampler_factory(rng):
        return TP.PatchSampler("R", shapes, a.patch, rng, index, 0.4)

    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    mfile = root / "margin.json"
    if a.stage in ("bench", "mcheck") and not a.margin:
        M, res, imgs = margin_check(bb, train, sampler_factory(np.random.default_rng(12345)), device, a.patch,
                                    rng=np.random.default_rng(12345))
        rec = {"chosen_margin": M, "agreement": {str(k): v for k, v in res.items()}, "rule": "smallest M in {32,64,128} "
               "with >= 99.9% inner argmax agreement vs full image", "train_images": [sel_train_fns[i] for i in imgs],
               "n_patches_per_image": 16, "patch": a.patch, "slurm_job": os.environ.get("SLURM_JOB_ID"),
               "subset_smoke": bool(a.n_train)}
        if not a.n_train:
            mfile.write_text(json.dumps(rec, indent=2))
        print("MARGIN", json.dumps(rec), flush=True)
        if a.stage == "mcheck":
            return
    else:
        M = a.margin or json.loads(mfile.read_text())["chosen_margin"]

    names = list(HEADS) if a.head in (None, "all") else a.head.split(",")
    g_pack = None
    if any("g" in HEADS[n][2] for n in names):
        g_tr, mu, sd = prepare_g(bb, train, sel_train_fns, device, bb_md5)
        g_va = np.stack([global_g(bb, img, device) for img, _ in val])
        g_pack = {"train": (g_tr, mu, sd), "val": g_va}

    spec = STAGES[a.stage]
    steps = a.steps or spec["steps"]
    if a.stage == "bench" or not a.steps:
        evals = spec["evals"]
    else:  # declared Stage-F reduction: 4 equally spaced evals
        assert steps % 4 == 0
        evals = [steps // 4 * k for k in range(1, 5)]
    results = []
    for n in names:
        if len(names) > 1:
            a.out = None
        results.append(run_head(n, a, bb, bb_md5, train, val, train_fns, val_fns, sampler_factory, device, a.stage,
                                steps, evals, M, g_pack, ctrl_src))
    if a.stage == "bench":
        b = {"margin": M, "heads": {r["head"]: {k: r.get(k) for k in ("n_params", "s_per_step_backbone",
                                                                       "s_per_step_head_fwd_bwd", "backbone_frac",
                                                                       "step0_miou", "peak_gpu_gb", "wall_s")}
                                   for r in results},
             "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
             "slurm_job": os.environ.get("SLURM_JOB_ID")}
        for r in b["heads"].values():
            if r.get("s_per_step_backbone") is not None:
                r["est_min_3000_steps"] = 3000 * (r["s_per_step_backbone"] + r["s_per_step_head_fwd_bwd"]) / 60
        (root / f"bench{'_smoke' if a.n_train else ''}.json").write_text(json.dumps(b, indent=2))
        print("BENCH", json.dumps(b), flush=True)


if __name__ == "__main__":
    main()
