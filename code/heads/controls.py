"""Matched controls for the frozen-backbone refinement heads (methods/ARCH_PLAN.md; PI spec 2026-12-04). Owner: worker1.

Contract (worker3's code/train_heads.py):
    CONTROLS = {name: (ctor, kwargs, needs, trainable, identity_at_init)}
    ctor(**kwargs), or ctor(backbone=FrozenUNet, **kwargs) if the ctor declares `backbone`;
    module.forward(x, feats) -> z' (N,4,H,W); feats: x,e1..e4,b,d4..d1,z (+ "ms" for A2'-type, "g" for A5-type).
Classes: 0 healthy, 1 background, 2 algae, 3 other epiphyte.

k2      K2 "head-only retrain": Conv2d(32,4,1) on d1, initialised from the backbone's final 1x1 (bb.net.head),
        output = conv(d1) (= z at init). 132 params. RF 1 px. Isolates recalibration / extra classifier training.
k3_a3   K3-in(A3): A3's inputs + gate input [x, e1, d1, z] -> 1x1 stem (32) -> 4 PLAIN 3x3 residual layers (32 ch,
        ReLU, dilation 1, no gate, no class restriction) -> zero-init 1x1 -> +Delta to ALL 4 logits.
        39,428 params (A3 = 39,271; allowed 35,344-43,198). RF 9 px (A3: 31 px). Isolates A3's mechanism
        (dilated large-RF full-res branch + gate + rare-class-only edit) from "a full-res conv head on the same inputs".
k3_a5   K3-in(A5): GlobalContextHead(use_global=False, conv_ch=146): same local conv on [d1, z] without the global
        descriptor/FiLM/bias pathway, widened to 48,038 params (A5 = 48,040). RF 3 px.
k3_a2p  K3-in(A2'): worker3's K3InA2p (heads/a2p_scale_attention.py): plain conv on the concatenated 3-scale
        [z_s, d1_s] -> zero-init residual on z_1; 4,889 params (A2' = 5,220). Needs "ms".
All controls: no normalisation layers; exact identity at init (zero-initialised last layer, or for k2 the copied
backbone weights).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class K2HeadOnly(nn.Module):
    """Retrain ONLY the final 1x1 classifier on the frozen d1 features."""
    name = "k2_head_only"

    def __init__(self, backbone=None, feat_ch=32, n_classes=4):
        super().__init__()
        self.conv = nn.Conv2d(feat_ch, n_classes, 1)
        if backbone is not None:
            src = backbone.net.head if hasattr(backbone, "net") else backbone.head
            with torch.no_grad():
                self.conv.weight.copy_(src.weight)
                self.conv.bias.copy_(src.bias)

    def forward(self, x, feats):
        return self.conv(feats["d1"])


class _PlainRes(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, h):
        return h + F.relu(self.conv(h))


class K3InA3(nn.Module):
    """Parameter-matched plain full-resolution residual head on A3's inputs; edits all 4 logits, no gate."""
    name = "k3_in_a3"

    def __init__(self, n_classes=4, e1_ch=32, d1_ch=32, hidden=32, n_layers=4):
        super().__init__()
        self.stem = nn.Conv2d(3 + e1_ch + d1_ch + n_classes, hidden, 1)
        self.blocks = nn.Sequential(*[_PlainRes(hidden) for _ in range(n_layers)])
        self.out = nn.Conv2d(hidden, n_classes, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, feats):
        z, d1 = feats["z"], feats["d1"]
        dt = d1.dtype
        h = F.relu(self.stem(torch.cat([x.to(dt), feats["e1"], d1, z.to(dt)], 1)))
        return z + self.out(self.blocks(h)).to(z.dtype)


def _k3_a5(**kw):
    from heads.a5_global_context import GlobalContextHead
    return GlobalContextHead(**kw)


def _k3_a2p(**kw):
    from heads.a2p_scale_attention import K3InA2p
    return K3InA2p(**kw)


CONTROLS = {
    "k2": (K2HeadOnly, {}, set(), True, True),
    "k3_a3": (K3InA3, {}, set(), True, True),
    "k3_a5": (_k3_a5, {"use_global": False, "conv_ch": 146}, set(), True, True),
    "k3_a2p": (_k3_a2p, {}, {"ms"}, True, True),
}

# receptive field of the trainable part at native resolution (px), for the report
RECEPTIVE_FIELD = {"k2": 1, "k3_a3": 9, "k3_a5": 3, "k3_a2p": 3}


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def _rf(module_fn, H=41, W=41):
    """Empirical receptive field: gradient footprint of the centre output pixel w.r.t. the d1 input."""
    torch.manual_seed(0)
    m = module_fn()
    for p in m.parameters():
        if p.dim() > 1:
            nn.init.normal_(p, std=0.1)
    feats = {k: torch.randn(1, c, H, W) for k, c in (("e1", 32), ("d1", 32), ("z", 4))}
    feats["d1"].requires_grad_(True)
    x = torch.rand(1, 3, H, W)
    out = m(x, feats)
    out[0, :, H // 2, W // 2].sum().backward()
    nz = (feats["d1"].grad.abs().sum(1)[0] > 0).nonzero()
    return int(nz[:, 0].max() - nz[:, 0].min() + 1)


if __name__ == "__main__":   # CPU self-test: identity at init, gradient flow, params, receptive fields
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    torch.manual_seed(0)
    N, H, W = 2, 37, 29

    class _BB(nn.Module):           # stand-in exposing .net.head like train_heads.FrozenUNet
        def __init__(self):
            super().__init__()
            self.net = nn.Module()
            self.net.head = nn.Conv2d(32, 4, 1)

    bb = _BB()
    x = torch.rand(N, 3, H, W)
    d1 = torch.randn(N, 32, H, W)
    feats = {"x": x, "e1": torch.randn(N, 32, H, W), "d1": d1, "z": bb.net.head(d1).detach()}
    tgt = torch.randint(0, 4, (N, H, W))
    ref = {"a3": 39271, "a5": 48040, "a2p": 5220}
    for name in ("k2", "k3_a3", "k3_a5"):
        ctor, kw, needs, trainable, ident = CONTROLS[name]
        m = ctor(backbone=bb, **kw) if name == "k2" else ctor(**kw)
        out = m(x, feats)
        err = (out - feats["z"]).abs().max().item()
        assert err == 0.0, f"{name}: z' != z at init (max err {err})"
        F.cross_entropy(out, tgt).backward()
        gsum = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
        assert gsum > 0, name
        print(f"{name:7s} params={n_params(m):6d} identity_at_init=OK grad={gsum:.2e} RF(declared)={RECEPTIVE_FIELD[name]}")
    assert 35344 <= n_params(K3InA3()) <= 43198
    print("k3_a3 params within A3 +-10% (35,344-43,198); A3 = 39,271")
    print(f"empirical RF k3_a3 = {_rf(K3InA3)} px; k2 = {_rf(lambda: K2HeadOnly())} px")
    from heads.a5_global_context import GlobalContextHead
    print(f"k3_a5 params={n_params(GlobalContextHead(use_global=False, conv_ch=146))} vs A5 "
          f"{n_params(GlobalContextHead(use_global=True))}")
    try:
        from heads.a2p_scale_attention import K3InA2p, ScaleAttentionHead  # noqa: F401
    except ImportError:
        from heads.a2p_scale_attention import K3InA2p
    print(f"k3_a2p params={n_params(K3InA2p())} (A2' = {ref['a2p']})")
    print("controls self-test PASS")
