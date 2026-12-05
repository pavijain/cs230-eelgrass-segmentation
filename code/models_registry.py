"""Registry of existing eelgrass checkpoints (read-only ~/eelgrass-unet).

Each entry: constructor, checkpoint path, input normalisation, training resolution.
train_res = "512"   -> trained on train_unet.EelgrassDataset 512x512 squashed images
train_res = "native"-> fine-tuned at native full resolution (train_unet_finetune.py)
Provenance ("init") is taken from the training scripts / config.json (see agent_reports/worker1/inventory.md).
"""
import sys
from pathlib import Path

import torch

EEL = Path.home() / "eelgrass-unet"
if str(EEL) not in sys.path:
    sys.path.insert(0, str(EEL))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _unet():
    from train_unet import UNet
    return UNet(n_classes=4, base=32)


def _boundary(variant):
    def f():
        from boundary_model import BoundaryUNet
        return BoundaryUNet(variant=variant, n_classes=4, base=32)
    return f


def _dgm(use_disagreement):
    def f():
        from dgm_model import DGMUNet
        return DGMUNet(n_classes=4, base=32, use_disagreement=use_disagreement)
    return f


def _dgm2(guided):
    def f():
        from dgm_v2_model import DGMv2
        return DGMv2(n_classes=4, base=32, guided=guided)
    return f


def _detail():
    from detail_model import DualResolutionUNet
    return DualResolutionUNet(n_classes=4, base=32, detail_channels=16)


def _uncert():
    from uncertainty_model import UncertaintyRefinementUNet
    return UncertaintyRefinementUNet(n_classes=4, base=32, detail_channels=16, refine_fraction=0.25)


def _resnet34():
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=4)


R = "runs"
MODELS = {
    # name: (ctor, ckpt, norm, train_res, essential)
    "baseline512": (_boundary("baseline"), f"{R}/boundary_baseline/best.pt", None, "512", True),
    "highres": (_unet, "unet_higher_resolution_model/best.pt", None, "native", True),
    "unet40any": (_unet, f"{R}/unet_40ep_anygpu/best.pt", None, "512", True),
    "unet40": (_unet, f"{R}/unet_40ep/best.pt", None, "512", False),
    "unet2h": (_unet, f"{R}/unet_2h/best.pt", None, "512", False),
    "unetweighted40": (_unet, f"{R}/unet_weighted_40ep/best.pt", None, "512", False),
    "resnet34_40": (_resnet34, f"{R}/unet_resnet34_40ep/best.pt", "imagenet", "512", False),
    "bnd_aux": (_boundary("auxiliary"), f"{R}/boundary_auxiliary/best.pt", None, "512", False),
    "bnd_guided": (_boundary("guided"), f"{R}/boundary_guided/best.pt", None, "512", False),
    "bnd_multiscale": (_boundary("multiscale"), f"{R}/boundary_multiscale/best.pt", None, "512", False),
    "bndw0p5": (_unet, f"{R}/boundary_weight_0p5/best.pt", None, "512", False),
    "bndw1p0": (_unet, f"{R}/boundary_weight_1p0/best.pt", None, "512", False),
    "bndw2p0": (_unet, f"{R}/boundary_weight_2p0/best.pt", None, "512", False),
    "dgm_disagree": (_dgm(True), f"{R}/dgm_disagreement/best.pt", None, "512", False),
    "dgm_multiscale": (_dgm(False), f"{R}/dgm_multiscale/best.pt", None, "512", False),
    "dgm2_control": (_dgm2(False), f"{R}/dgm_v2_control/best.pt", None, "512", False),
    "dgm2_guided": (_dgm2(True), f"{R}/dgm_v2_guided/best.pt", None, "512", False),
    "detail": (_detail, f"{R}/dual_resolution_detail/best.pt", None, "512", False),
    "uncert": (_uncert, f"{R}/uncertainty_refinement/best.pt", None, "512", False),
    # last epoch of the native fine-tune (wrapped dict, epoch 50) - selection-optimism check (guide)
    "highres_last": (_unet, f"{R}/unet_finetuned_fullres_50ep/last.pt", None, "native", True),
}

# ---- extension point for new model types (e.g. frozen high-res backbone + head, ARCH_PLAN) ----
# Any module code/registry_*.py may define EXTRA_MODELS = {name: (ctor, ckpt, norm, train_res, essential)}.
#   ctor() -> nn.Module whose forward(x[B,3,H,W] in [0,1] after `norm`) returns 4-class logits [B,4,H,W]
#   (a tuple/list -> element 0, a dict -> key "logits" are also accepted by evaluate.Runner).
#   ckpt: absolute path, or relative to ~/eelgrass-unet. Loaded with strict=True after extract_state().
def _load_extra():
    import importlib
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    for f in sorted(here.glob("registry_*.py")):
        mod = importlib.import_module(f.stem)
        for k, v in getattr(mod, "EXTRA_MODELS", {}).items():
            assert k not in MODELS, f"duplicate model name {k} in {f.name}"
            MODELS[k] = v


def register(name, ctor, ckpt, norm=None, train_res="native", essential=False):
    assert name not in MODELS, name
    MODELS[name] = (ctor, ckpt, norm, train_res, essential)


_load_extra()


def extract_state(obj):
    if isinstance(obj, dict):
        for k in ("model_state_dict", "model_state", "state_dict", "model"):
            if k in obj and isinstance(obj[k], dict):
                return obj[k]
    return obj


def load_model(name, device="cpu", strict=True):
    ctor, ckpt, norm, train_res, _ = MODELS[name]
    model = ctor()
    path = Path(ckpt) if Path(ckpt).is_absolute() else EEL / ckpt
    obj = torch.load(path, map_location="cpu", weights_only=True)
    state = extract_state(obj)
    model.load_state_dict(state, strict=strict)
    model.to(device).eval()
    return model, norm, train_res


def normalise(x, norm):
    """x: [B,3,H,W] float in [0,1]."""
    if norm == "imagenet":
        m = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        s = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        return (x - m) / s
    return x
