#!/usr/bin/env python
"""Native-resolution fine-tuning of the high-res eelgrass U-Net: arms C / U / R (CS230 final, worker2). v2.

Derived from ~/eelgrass-unet/unet_higher_resolution_model/train_unet_finetune.py (H13 recipe): same init checkpoint
(strict load), same model UNet(4, base=32), same loss train_unet.segmentation_loss (CE + 0.5 soft Dice), same
optimizer AdamW(lr=1e-5, default wd), fp16 autocast + GradScaler, full-image native val with pad-to-/16.
Class mapping (INDEX 13 / EVAL_PROTOCOL Amendment 2): 0 healthy blade, 1 background (lightbox), 2 algae, 3 other epiphyte.

Arms (only the sampler differs; flips, frozen-BN, optimizer, loss, eval schedule K identical):
  C : H13 recipe continued: whole native images, batch 1, epoch-wise shuffled; pixel-steps >= U's (set by --steps).
      Loss exactly train_unet.segmentation_loss on logits[..., :h, :w] (as in train_unet_finetune.py).
  U : 512x512 native patches, batch 8, image uniform, location uniform.
  R : 512x512 native patches, batch 8:
        40%  blade-centred : centre ~ uniform over HEALTHY-blade (class 0) TRAIN pixels
        60%  rare          : class c in {2,3} 50/50, then 50/50
               band : centre ~ uniform over class-c pixels within 3 px of healthy blade (c-vs-healthy boundary band)
               comp : centre = representative pixel of a class-c 8-conn component, 5..2000 px, uniform over components
      centre placed at a random offset (+-patch/4) from the patch centre; healthy surroundings are inside the patch.
  Patch losses use the same CE + 0.5 soft Dice with pixels padded beyond the image (images narrower than 512) masked
  out; identical to segmentation_loss when nothing is padded (checked in --selftest).
Frozen BN running stats in all arms (affine params trained): R batches are class-enriched; BN drift would be a confound.
Selection: native full-image val-94 mIoU at K = steps/eval_every fixed evaluation steps (step 0 = reference + GATE:
  must equal 0.82421 +- 1e-4 or the run aborts with exit code 3). best.pt = argmax over the K candidates; last-step and
  mean-of-last-3 metrics are also reported. The selected checkpoint's native val softmax is cached
  (cache_io format: <stem>.npz, q uint8 [4,H,W] = round(255*softmax)) in cache/patch_<run>/.
Index of rare/blade positions is built from TRAIN masks only. Test images are never read.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EEL = Path.home() / "eelgrass-unet"          # read-only original project
sys.path.insert(0, str(EEL))

import torch                                  # noqa: E402
import torch.nn.functional as F               # noqa: E402
from PIL import Image                         # noqa: E402
from scipy import ndimage as ndi              # noqa: E402

from train_unet import UNet, update_confusion, metrics_from_confusion, segmentation_loss  # noqa: E402

SPLIT = EEL / "unet_higher_resolution_model" / "split.csv"
INIT = EEL / "unet_higher_resolution_model" / "best.pt"
INIT_MD5 = "25e95e5488dbfb16c30548ee4fab1909"
IMG_DIR = EEL / "images"
MASK_DIR = EEL / "masks"
SCR = Path("/scratch/users/pavijain/cs230_final")
INDEX = SCR / "cache" / "patch_index_v2.npz"
INDEX_VERSION = "v2-healthy-band3"
IGNORE = 255
CELL = 16
BAND = 3
CLASS_NAMES = ["healthy", "background", "algae", "other_epiphyte"]
GATE_MIOU, GATE_TOL = 0.82421, 1e-4


# ------------------------------------------------------------------ data
def read_split():
    with open(SPLIT, newline="") as f:
        rows = list(csv.DictReader(f))
    by = {"train": [], "val": [], "test": []}
    for r in rows:
        by[r["split"].strip().lower()].append(r["filename"])
    assert not set(by["train"]) & set(by["test"]) and not set(by["val"]) & set(by["test"])
    return by


def load_mask(fn):
    with Image.open(MASK_DIR / f"{Path(fn).stem}_mask.tif") as im:
        m = np.asarray(im)
    if m.min() < 0 or m.max() > 3:
        raise ValueError(f"bad labels {fn}")
    return m.astype(np.uint8)


def load_pair(fn):
    with Image.open(IMG_DIR / fn) as im:
        img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    m = load_mask(fn)
    if img.shape[:2] != m.shape:
        raise ValueError(f"image/mask mismatch {fn}")
    return np.ascontiguousarray(img), m


def load_many(fns, workers):
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        return list(ex.map(load_pair, fns))


def image_px(fn):
    with Image.open(IMG_DIR / fn) as im:
        return im.size[0] * im.size[1]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ position index (TRAIN only)
def _grid(mask_bool, gh, gw):
    h, w = mask_bool.shape
    pad = np.zeros((gh * CELL, gw * CELL), dtype=np.int32)
    pad[:h, :w] = mask_bool
    return pad.reshape(gh, CELL, gw, CELL).sum((1, 3)).astype(np.int32)


def index_one(fn):
    m = load_mask(fn)
    h, w = m.shape
    gh, gw = -(-h // CELL), -(-w // CELL)
    healthy = m == 0
    near_h = ndi.binary_dilation(healthy, iterations=BAND)
    grids = {"g0": _grid(healthy, gh, gw)}
    comps = []
    st = np.ones((3, 3), dtype=bool)                       # 8-connectivity
    for c in (2, 3):
        region = m == c
        grids[f"band{c}"] = _grid(region & near_h, gh, gw)
        lab, n = ndi.label(region, structure=st)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())[1:]
        for k, sl in enumerate(ndi.find_objects(lab), start=1):
            if sizes[k - 1] < 5 or sizes[k - 1] > 2000:    # only the sampled range is stored
                continue
            ys, xs = np.nonzero(lab[sl] == k)
            j = int(np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2))   # member pixel nearest centroid
            comps.append((c, int(sizes[k - 1]), ys[j] + sl[0].start, xs[j] + sl[1].start))
    return (h, w), (gh, gw), grids, comps


def build_index(train_fns, path, workers=1):
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        res = list(ex.map(index_one, train_fns))
    shapes = np.array([r[0] for r in res], dtype=np.int32)
    g_shapes = np.array([r[1] for r in res], dtype=np.int32)
    g_off = np.concatenate([[0], np.cumsum(g_shapes.prod(1))]).astype(np.int64)
    grids = {k: np.concatenate([r[2][k].ravel() for r in res]) for k in ("g0", "band2", "band3")}
    comp = np.array([(i,) + cc for i, r in enumerate(res) for cc in r[3]], dtype=np.int64).reshape(-1, 5)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, filenames=np.array(train_fns), shapes=shapes, grid_shapes=g_shapes, grid_off=g_off,
                        comp=comp, cell=CELL, band=BAND, version=INDEX_VERSION, **grids)
    os.replace(tmp, path)                                  # atomic
    print(f"index built: {len(train_fns)} train masks, {len(comp)} components (5..2000 px), "
          f"{time.time() - t0:.0f}s -> {path}", flush=True)


def load_index(path, train_fns):
    z = np.load(path)
    if str(z["version"]) != INDEX_VERSION or list(z["filenames"]) != list(train_fns):
        raise RuntimeError(f"stale patch index {path}; rebuild with --build_index")
    return {k: z[k] for k in z.files}


def subset_index(ix, sel):
    """Restrict an index to the train images `sel` (smoke tests only)."""
    remap = {old: new for new, old in enumerate(sel)}
    comp = ix["comp"][np.isin(ix["comp"][:, 0], sel)].copy()
    comp[:, 0] = [remap[int(i)] for i in comp[:, 0]]
    gs = ix["grid_shapes"][sel]
    out = dict(ix, comp=comp, grid_shapes=gs, grid_off=np.concatenate([[0], np.cumsum(gs.prod(1))]),
               shapes=ix["shapes"][sel])
    for k in ("g0", "band2", "band3"):
        out[k] = np.concatenate([ix[k][ix["grid_off"][i]:ix["grid_off"][i + 1]] for i in sel])
    return out


# ------------------------------------------------------------------ samplers
class PatchSampler:
    """U: uniform. R: blade-centred (uniform_frac) + rare (band / comp)."""

    def __init__(self, arm, shapes, P, rng, index=None, uniform_frac=0.4):
        self.arm, self.shapes, self.P, self.rng, self.uf = arm, shapes, P, rng, uniform_frac
        self.counts = {"uniform": 0, "blade": 0, "band2": 0, "band3": 0, "comp2": 0, "comp3": 0}
        if arm == "R":
            ix = index
            self.cell = int(ix["cell"])
            self.gs, self.goff = ix["grid_shapes"], ix["grid_off"]
            self.img_of_cell = np.repeat(np.arange(len(self.gs)), np.diff(self.goff))
            self.cum = {}
            for key in ("g0", "band2", "band3"):
                nz = np.nonzero(ix[key])[0]
                self.cum[key] = (nz, np.cumsum(ix[key][nz]).astype(np.float64))
            comp = ix["comp"]
            self.comps = {c: comp[comp[:, 1] == c] for c in (2, 3)}

    def _clip(self, i, cy, cx):
        h, w = self.shapes[i]
        P = self.P
        return i, int(np.clip(cy - P // 2, 0, max(h - P, 0))), int(np.clip(cx - P // 2, 0, max(w - P, 0)))

    def _from_grid(self, key):
        r = self.rng
        nz, cum = self.cum[key]
        k = nz[np.searchsorted(cum, r.random() * cum[-1], side="right")]
        i = int(self.img_of_cell[k])
        gy, gx = divmod(int(k - self.goff[i]), int(self.gs[i][1]))
        return i, gy * self.cell + int(r.integers(self.cell)), gx * self.cell + int(r.integers(self.cell))

    def _jitter(self, i, y, x):
        j = self.P // 4
        return self._clip(i, y + int(self.rng.integers(-j, j + 1)), x + int(self.rng.integers(-j, j + 1)))

    def uniform(self):
        i = int(self.rng.integers(len(self.shapes)))
        h, w = self.shapes[i]
        self.counts["uniform"] += 1
        return (i, int(self.rng.integers(max(h - self.P, 0) + 1)),
                int(self.rng.integers(max(w - self.P, 0) + 1)))

    def __call__(self):
        r = self.rng
        if self.arm == "U":
            return self.uniform()
        if r.random() < self.uf:
            self.counts["blade"] += 1
            return self._jitter(*self._from_grid("g0"))
        c = 2 if r.random() < 0.5 else 3
        if r.random() < 0.5 and len(self.cum[f"band{c}"][0]):
            self.counts[f"band{c}"] += 1
            return self._jitter(*self._from_grid(f"band{c}"))
        cc = self.comps[c]
        i, _, _, y, x = cc[r.integers(len(cc))]
        self.counts[f"comp{c}"] += 1
        return self._jitter(int(i), int(y), int(x))


def flip_pair(img, m, rng):
    if rng.random() < 0.5:
        img, m = img[:, ::-1], m[:, ::-1]
    if rng.random() < 0.5:
        img, m = img[::-1], m[::-1]
    return img, m


def make_batch(data, sampler, B, P, rng):
    xs = np.zeros((B, P, P, 3), dtype=np.uint8)
    ys = np.full((B, P, P), IGNORE, dtype=np.uint8)
    for b in range(B):
        i, y0, x0 = sampler()
        img, m = data[i]
        pi, pm = flip_pair(img[y0:y0 + P, x0:x0 + P], m[y0:y0 + P, x0:x0 + P], rng)
        xs[b, :pi.shape[0], :pi.shape[1]] = pi
        ys[b, :pm.shape[0], :pm.shape[1]] = pm
    return torch.from_numpy(xs).permute(0, 3, 1, 2).float().div_(255.0), torch.from_numpy(ys).long()


class WholeImageSampler:
    """Arm C: epoch-wise shuffled whole images (as train_unet_finetune.py), with the same flip stream."""

    def __init__(self, n, rng):
        self.n, self.rng, self.order = n, rng, []
        self.counts = {"whole": 0, "epochs_started": 0}

    def __call__(self):
        if not self.order:
            self.order = list(self.rng.permutation(self.n))
            self.counts["epochs_started"] += 1
        self.counts["whole"] += 1
        return int(self.order.pop())


def whole_image_batch(data, i, rng):
    img, m = flip_pair(*data[i], rng)
    h, w = m.shape
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    x = F.pad(x, (0, (-w) % 16, 0, (-h) % 16))
    return x, torch.from_numpy(np.ascontiguousarray(m)).long().unsqueeze(0), h, w


# ------------------------------------------------------------------ loss (= train_unet.segmentation_loss + ignore mask)
def seg_loss(logits, target, n_classes=4):
    valid = target != IGNORE
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
    probs = torch.softmax(logits, 1) * valid.unsqueeze(1)
    t1h = F.one_hot(target.clamp(max=n_classes - 1), n_classes).permute(0, 3, 1, 2).float() * valid.unsqueeze(1)
    inter = (probs * t1h).sum((0, 2, 3))
    den = probs.sum((0, 2, 3)) + t1h.sum((0, 2, 3))
    dice = (2.0 * inter + 1e-6) / (den + 1e-6)
    return ce + 0.5 * (1.0 - dice.mean())


# ------------------------------------------------------------------ native full-image validation
def native_logits(model, img_u8, device, amp):
    h, w = img_u8.shape[:2]
    x = torch.from_numpy(img_u8).permute(2, 0, 1).unsqueeze(0).to(device).float().div_(255.0)
    x = F.pad(x, (0, (-w) % 16, 0, (-h) % 16))
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        logits = model(x)
    return logits[..., :h, :w]


@torch.no_grad()
def evaluate(model, val, device, amp, cache_dir=None, val_fns=None):
    was = model.training
    model.eval()
    conf = torch.zeros((4, 4), dtype=torch.int64)
    per_img = np.zeros((len(val), 4, 4), dtype=np.int64)
    for k, (img, m) in enumerate(val):
        logits = native_logits(model, img, device, amp)
        pred = logits.argmax(1).cpu()
        c = torch.zeros((4, 4), dtype=torch.int64)
        update_confusion(c, pred, torch.from_numpy(m.astype(np.int64)).unsqueeze(0))
        per_img[k] = c.numpy()
        conf += c
        if cache_dir is not None:
            q = torch.round(torch.softmax(logits.float(), 1)[0].clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
            np.savez_compressed(Path(cache_dir) / f"{Path(val_fns[k]).stem}.npz", q=q)
        del logits
    model.train(was)
    return metrics_from_confusion(conf), per_img


def set_bn_eval(model):
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()


def load_init(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    st = ck
    if isinstance(ck, dict):
        for key in ("model_state_dict", "model_state", "state_dict", "model"):
            if key in ck and isinstance(ck[key], dict):
                st = ck[key]
                break
    model.load_state_dict({k.removeprefix("module."): v for k, v in st.items()}, strict=True)


def gpu_mem(device):
    if device.type != "cuda":
        return "n/a"
    return (f"alloc {torch.cuda.memory_allocated() / 2**30:.2f} GB, peak {torch.cuda.max_memory_allocated() / 2**30:.2f}"
            f" GB, reserved-peak {torch.cuda.max_memory_reserved() / 2**30:.2f} GB")


def selftest_loss():
    g = torch.Generator().manual_seed(0)
    lg = torch.randn(2, 4, 64, 64, generator=g)
    tg = torch.randint(0, 4, (2, 64, 64), generator=g)
    a, b = seg_loss(lg, tg).item(), segmentation_loss(lg, tg).item()
    print(f"selftest seg_loss {a:.8f} == train_unet.segmentation_loss {b:.8f}  diff {abs(a - b):.2e}", flush=True)
    assert abs(a - b) < 1e-6


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["C", "U", "R"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--eval_every", type=int, default=750)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--uniform_frac", type=float, default=0.4, help="R: blade-centred share")
    ap.add_argument("--bn", choices=["frozen", "train"], default="frozen")
    ap.add_argument("--init", default=str(INIT))
    ap.add_argument("--index", default=str(INDEX))
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache_name", default=None, help="default patch_<out dir name>")
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--no_gate", action="store_true", help="smoke tests only")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--build_index", action="store_true", help="build TRAIN-only index and exit")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--save_all_evals", action="store_true")
    ap.add_argument("--n_train", type=int, default=0, help="smoke: limit #train images")
    ap.add_argument("--n_val", type=int, default=0, help="smoke: the n smallest val images")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    torch.set_num_threads(a.workers)
    split = read_split()
    train_fns, val_fns = split["train"], split["val"]
    if a.selftest:
        selftest_loss()
        return
    if a.build_index:
        build_index(train_fns, Path(a.index), a.workers)
        return
    assert a.arm is not None and a.steps % a.eval_every == 0 and a.eval_every % a.log_every == 0

    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    amp = device.type == "cuda"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = False
    rng_s = np.random.default_rng([a.seed, 1])        # sampler stream
    rng_a = np.random.default_rng([a.seed, 2])        # flip stream

    out = Path(a.out or SCR / "runs" / f"{a.arm}_s{a.seed}")
    out.mkdir(parents=True, exist_ok=True)
    init_md5 = md5(a.init)
    if a.init == str(INIT) and init_md5 != INIT_MD5:
        sys.exit(f"init md5 {init_md5} != {INIT_MD5}")
    cfg = vars(a) | {"device": str(device), "torch": torch.__version__, "init_md5": init_md5,
                     "script_md5": md5(__file__), "index_version": INDEX_VERSION, "class_names": CLASS_NAMES,
                     "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                     "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_array_job": os.environ.get("SLURM_ARRAY_JOB_ID"),
                     "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"), "host": os.uname().nodename}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg), flush=True)

    index = None
    if a.arm == "R":
        if not Path(a.index).is_file():
            build_index(train_fns, Path(a.index), a.workers)
        index = load_index(Path(a.index), train_fns)

    tr_sel = list(range(len(train_fns)))
    if a.n_train:                                      # smoke: smallest train images (RAM on CPU)
        tr_sel = sorted(tr_sel, key=lambda i: image_px(train_fns[i]))[:a.n_train]
        if index is not None:
            index = subset_index(index, tr_sel)
    if a.n_val:
        val_fns = sorted(val_fns, key=image_px)[:a.n_val]
    t0 = time.time()
    train = load_many([train_fns[i] for i in tr_sel], a.workers)
    val = load_many(val_fns, a.workers)
    print(f"loaded {len(train)} train / {len(val)} val in {time.time() - t0:.0f}s", flush=True)

    shapes = [m.shape for _, m in train]
    if a.arm == "C":
        sampler = WholeImageSampler(len(train), rng_s)
        print(f"C: {a.steps} whole-image steps = {a.steps / len(train):.2f} epochs; mean train px "
              f"{np.mean([h * w for h, w in shapes]) / 1e6:.3f} Mpx -> expected pixel-steps "
              f"{a.steps * np.mean([h * w for h, w in shapes]) / 1e9:.2f} Gpx", flush=True)
    else:
        sampler = PatchSampler(a.arm, shapes, a.patch, rng_s, index, a.uniform_frac)
        print(f"{a.arm}: pixel-steps {a.steps * a.batch * a.patch ** 2 / 1e9:.2f} Gpx", flush=True)

    model = UNet(n_classes=4, base=32)
    load_init(model, a.init)
    model.to(device).train()
    if a.bn == "frozen":
        set_bn_eval(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)      # = train_unet_finetune.py
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    ev_f = open(out / "evals.csv", "w", newline="")
    ev = csv.writer(ev_f)
    ev.writerow(["step", "candidate", "miou", "iou_healthy", "iou_background", "iou_algae", "iou_epi",
                 "mdice", "pix_acc", "eval_s", "elapsed_s", "train_gpx"])
    tr_f = open(out / "train_log.csv", "w", newline="")
    tl = csv.writer(tr_f)
    tl.writerow(["step", "loss", "s_per_step", "frac_healthy", "frac_background", "frac_algae", "frac_epi", "frac_pad"])
    per_img_all, hist = {}, []
    best = (-1.0, None)
    train_px = 0

    def do_eval(step):
        nonlocal best
        te = time.time()
        met, per_img = evaluate(model, val, device, amp)
        if a.bn == "frozen":
            set_bn_eval(model)
        dt = time.time() - te
        cand = step > 0
        iou = met["iou"]
        ev.writerow([step, int(cand), f"{met['miou']:.6f}"] + [f"{v:.6f}" for v in iou] +
                    [f"{met['mdice']:.6f}", f"{met['pixel_accuracy']:.6f}", f"{dt:.1f}",
                     f"{time.time() - t_start:.0f}", f"{train_px / 1e9:.4f}"])
        ev_f.flush()
        per_img_all[f"step{step}"] = per_img
        np.savez_compressed(out / "val_per_image_confusion.npz", filenames=np.array(val_fns), **per_img_all)
        msg = f"EVAL step {step} miou {met['miou']:.6f} iou {np.round(iou, 4).tolist()} ({dt:.1f}s) | {gpu_mem(device)}"
        if cand:
            hist.append((step, met["miou"], iou.tolist()))
            if met["miou"] > best[0]:
                best = (met["miou"], step)
                torch.save(model.state_dict(), out / "best.pt")             # raw state dict (strict-loadable)
                msg += "  <- new best"
            if a.save_all_evals:
                torch.save(model.state_dict(), out / f"step{step:06d}.pt")
        print(msg, flush=True)
        return met

    t_start = time.time()
    met0 = do_eval(0)                                                   # reference + gate
    if not (a.no_gate or a.n_val):
        if abs(met0["miou"] - GATE_MIOU) > GATE_TOL:
            print(f"GATE FAIL: step-0 native val mIoU {met0['miou']:.6f} != {GATE_MIOU} +- {GATE_TOL}", flush=True)
            sys.exit(3)
        print(f"GATE PASS: step-0 native val mIoU {met0['miou']:.6f}", flush=True)

    acc, cnt, tw = 0.0, np.zeros(5), time.time()
    for step in range(1, a.steps + 1):
        if a.arm == "C":
            x, y, h, w = whole_image_batch(train, sampler(), rng_a)
        else:
            x, y = make_batch(train, sampler, a.batch, a.patch, rng_a)
        yn = y.numpy()
        cnt += np.bincount(np.where(yn == IGNORE, 4, yn).ravel(), minlength=5)[:5]
        train_px += int((yn != IGNORE).sum())
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        if a.arm == "C":
            loss = segmentation_loss(logits[..., :h, :w].float(), y)           # exactly the H13 loss
        else:
            loss = seg_loss(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        acc += loss.item()
        del x, y, logits
        if step == 1:
            print(f"FIRST STEP loss {loss.item():.5f} ({time.time() - tw:.2f}s) | {gpu_mem(device)}", flush=True)
        if step % a.log_every == 0:
            n = a.log_every
            sps = (time.time() - tw) / n
            fr = cnt / max(cnt.sum(), 1)
            tl.writerow([step, f"{acc / n:.5f}", f"{sps:.4f}"] + [f"{v:.5f}" for v in fr])
            tr_f.flush()
            print(f"step {step} loss {acc / n:.4f} {sps:.3f}s/step class-frac[h,bg,alg,epi,pad] "
                  f"{np.round(fr, 4).tolist()} | {gpu_mem(device)}", flush=True)
            acc, cnt, tw = 0.0, np.zeros(5), time.time()
        if step % a.eval_every == 0:
            do_eval(step)
            tw = time.time()

    torch.save({"step": a.steps, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict()}, out / "last.pt")
    last = hist[-1]
    summ = {"arm": a.arm, "seed": a.seed, "K_candidates": len(hist), "selection": "max native val mIoU over K",
            "step0_miou": met0["miou"], "best_val_miou": best[0], "best_step": best[1],
            "last_step": last[0], "last_miou": last[1], "last_iou": last[2],
            "mean_last3_miou": float(np.mean([h[1] for h in hist[-3:]])),
            "train_gpx": train_px / 1e9, "sampler_counts": sampler.counts,
            "train_s": time.time() - t_start,
            "peak_gpu_mem_gb": (torch.cuda.max_memory_allocated() / 2**30) if device.type == "cuda" else None}

    if not a.no_cache:                                  # cache native val softmax of the SELECTED checkpoint
        cname = a.cache_name or f"patch_{out.name}"
        cdir = SCR / "cache" / cname
        cdir.mkdir(parents=True, exist_ok=True)
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True), strict=True)
        model.to(device)
        tc = time.time()
        met_b, _ = evaluate(model, val, device, amp, cache_dir=cdir, val_fns=val_fns)
        summ["cache_dir"] = str(cdir)
        summ["cache_recheck_miou"] = met_b["miou"]
        summ["cache_s"] = time.time() - tc
        with open(cdir / "manifest.json", "w") as f:
            json.dump({"model": f"train_patches arm {a.arm} seed {a.seed} (selected step {best[1]})",
                       "ckpt": str(out / "best.pt"), "mode": "native", "tta": False, "split": "val",
                       "n_images": len(val), "class_names": CLASS_NAMES,
                       "format": "<stem>.npz key q: uint8 [4,H,W] = round(255*softmax)",
                       "upsample": None, "flip_view": None,
                       "reader": "code/cache_io.py load_probs(<dir name>, stem, H, W)", "amp": amp,
                       "gpu": cfg["gpu"], "slurm_job": cfg["slurm_job"], "results": str(out),
                       "selected_val_miou": best[0], "script_md5": cfg["script_md5"]}, f, indent=2)
        print(f"cached selected-checkpoint val softmax -> {cdir} (recheck miou {met_b['miou']:.6f}, "
              f"{summ['cache_s']:.0f}s)", flush=True)

    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print("DONE", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
