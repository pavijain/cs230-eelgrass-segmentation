"""A2' — Learned per-pixel attention over input scales of the FROZEN high-res backbone (EVAL_PROTOCOL Amendment 5). EXPLORATORY: implemented, not evaluated in the report.
Classes: 0 healthy, 1 background, 2 algae, 3 other epiphyte.  No BatchNorm (Amendment 4).

Inputs (all resampled to native H x W; built by multiscale_inputs()):
    for s in S = (0.75, 1.0, 1.25):  z_s (4 ch logits), d1_s (32 ch last decoder features) of the frozen backbone run on
    the input bilinearly resized by s (antialiased when s < 1), then bilinearly resampled back to H x W.
Attention (scorer shared across scales, as in attention-to-scale):
    e_s   = c(z_s, d1_s) + b_s          c: Conv3x3(36->16) -> ReLU -> Conv1x1(16->1, no bias); b_s per-scale bias
    ("exact": zero-init chain lam -> c's last layer -> c's first layer; the first layer receives gradient from step 3)
    alpha = softmax_s(e_s)              per pixel
Output, two pre-declared initialisations (constructor `init`):
    "exact"  (proposed DECLARED config): c's last layer = 0, b = 0 (alpha uniform at init) and
             z' = z_1 + lam * (sum_s alpha_s z_s - z_1),   lam a learned scalar, init 0   -> z' == z_1 EXACTLY at step 0.
             Equivalent to a per-pixel convex combination over scales when lam in [0,1]:
             weights (1 - lam + lam*alpha_1, lam*alpha_0.75, lam*alpha_1.25).
    "bias6"  (Amendment 5 text): c's last layer = 0, b = (0, +6, 0), z' = sum_s alpha_s z_s  -> z' ~= z_1
             (alpha_1 = e^6/(e^6+2) = 0.99505; NOT exact, deviates by ~0.25% of (z_0.75 + z_1.25 - 2 z_1)).
Controls in this file:
    UniformScaleAverage : z' = mean_s z_s (no params)            = TTA-over-scales baseline (Amendment 5)
    K3InA2p             : z' = z_1 + Conv1x1(ReLU(Conv3x3([z_s, d1_s]_s)))  same inputs, same 3x3 receptive field,
                          no attention; hidden width 5 -> params within 10% of A2' (zero-init last layer, exact at init).
Receptive field added on top of the backbone: 3x3 px at native resolution (scorer and K3).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SCALES = (0.75, 1.0, 1.25)


@torch.no_grad()
def multiscale_inputs(feat_fn, x, scales=SCALES):
    """feat_fn(x) -> dict with 'z' (N,4,h,w) and 'd1' (N,32,h,w) at the resolution of its input (cropped to it),
    i.e. the harness's frozen-backbone feature extractor. x: (N,3,H,W) in [0,1]. Returns {'z': {s: ...}, 'd1': {s: ...}}
    all at (H,W). Scale 1.0 is passed through unchanged (no resampling)."""
    N, _, H, W = x.shape
    out = {"z": {}, "d1": {}}
    for s in scales:
        if s == 1.0:
            f = feat_fn(x)
            out["z"][s], out["d1"][s] = f["z"], f["d1"]
            continue
        h, w = max(16, round(H * s)), max(16, round(W * s))
        xs = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False, antialias=s < 1)
        f = feat_fn(xs)
        out["z"][s] = F.interpolate(f["z"].float(), size=(H, W), mode="bilinear", align_corners=False).to(f["z"].dtype)
        out["d1"][s] = F.interpolate(f["d1"].float(), size=(H, W), mode="bilinear", align_corners=False).to(f["d1"].dtype)
    return out


class ScaleAttentionHead(nn.Module):
    name = "a2p_scale_attention"

    def __init__(self, n_classes=4, feat_ch=32, hidden=16, scales=SCALES, init="exact", lam_scale=1.0):
        super().__init__()
        assert init in ("exact", "bias6") and 1.0 in scales
        self.scales, self.init_mode = tuple(scales), init
        self.i1 = self.scales.index(1.0)
        self.scorer = nn.Sequential(nn.Conv2d(n_classes + feat_ch, hidden, 3, padding=1), nn.ReLU(inplace=True),
                                    nn.Conv2d(hidden, 1, 1, bias=False))  # a shared bias cancels in the softmax over scales
        nn.init.zeros_(self.scorer[-1].weight)
        b = torch.zeros(len(self.scales))
        if init == "bias6":
            b[self.i1] = 6.0
        self.scale_bias = nn.Parameter(b)
        self.lam = nn.Parameter(torch.zeros(())) if init == "exact" else None
        # effective lambda = lam_scale * lam. Under Adam a scalar moves ~lr per step, so lambda_eff <= lam_scale*lr*steps.
        self.lam_scale = float(lam_scale)
        self.last_alpha = None

    def forward(self, x, feats, keep_alpha=False):
        """feats: output of multiscale_inputs (dicts keyed by scale), or a dict with 'ms' holding it."""
        ms = feats.get("ms", feats)
        zs = [ms["z"][s] for s in self.scales]
        e = torch.cat([self.scorer(torch.cat([ms["z"][s], ms["d1"][s]], 1)) for s in self.scales], 1).float()
        alpha = torch.softmax(e + self.scale_bias.view(1, -1, 1, 1), 1)
        fused = sum(alpha[:, i:i + 1] * zs[i].float() for i in range(len(zs)))
        self.last_alpha = alpha.detach() if keep_alpha else None
        z1 = zs[self.i1].float()
        out = z1 + (self.lam_scale * self.lam) * (fused - z1) if self.lam is not None else fused
        return out.to(zs[self.i1].dtype)


    def diagnostics(self):
        """Log at every eval: lam stuck near 0 => A2' == identity (a reportable null)."""
        d = {"scale_bias": self.scale_bias.detach().float().cpu().tolist(),
             "scorer_last_abs_mean": float(self.scorer[-1].weight.detach().abs().mean())}
        if self.lam is not None:
            d["lam"] = float(self.lam.detach())
            d["lam_eff"] = self.lam_scale * d["lam"]
        return d


class UniformScaleAverage(nn.Module):
    name = "a2p_uniform_scale_average"

    def __init__(self, scales=SCALES):
        super().__init__()
        self.scales = tuple(scales)

    def forward(self, x, feats):
        ms = feats.get("ms", feats)
        return sum(ms["z"][s].float() for s in self.scales) / len(self.scales)


class K3InA2p(nn.Module):
    name = "k3_in_a2p"

    def __init__(self, n_classes=4, feat_ch=32, hidden=5, scales=SCALES):
        super().__init__()
        self.scales = tuple(scales)
        self.i1 = self.scales.index(1.0)
        self.body = nn.Sequential(nn.Conv2d(len(scales) * (n_classes + feat_ch), hidden, 3, padding=1),
                                  nn.ReLU(inplace=True), nn.Conv2d(hidden, n_classes, 1))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x, feats):
        ms = feats.get("ms", feats)
        inp = torch.cat([torch.cat([ms["z"][s], ms["d1"][s]], 1) for s in self.scales], 1)
        z1 = ms["z"][1.0]
        return z1 + self.body(inp).to(z1.dtype)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":  # CPU self-test with a tiny stand-in backbone (real backbone is supplied by the harness)
    torch.manual_seed(0)

    class TinyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv2d(3, 32, 3, padding=1)
            self.b = nn.Conv2d(32, 4, 1)

        def forward(self, x):
            d1 = torch.relu(self.a(x))
            return {"d1": d1, "z": self.b(d1) * 3}

    bb = TinyBackbone().eval()
    x = torch.rand(2, 3, 64, 40)
    tgt = torch.randint(0, 4, (2, 64, 40))
    ms = multiscale_inputs(bb, x)
    assert all(ms["z"][s].shape[-2:] == (64, 40) for s in SCALES)
    z1 = ms["z"][1.0]
    heads = {"A2p-exact": ScaleAttentionHead(init="exact"), "A2p-bias6": ScaleAttentionHead(init="bias6"),
             "K3-in(A2p)": K3InA2p(), "uniform": UniformScaleAverage()}
    pa = n_params(heads["A2p-exact"])
    for name, h in heads.items():
        out = h(x, ms)
        dev = (out - z1).abs().max().item()
        agree = (out.argmax(1) == z1.argmax(1)).float().mean().item()
        msg = f"{name:11s} params={n_params(h):5d} init max|z'-z1|={dev:.2e} argmax-agree={agree:.4f}"
        if name in ("A2p-exact", "K3-in(A2p)"):
            assert dev == 0.0, (name, dev)
        if n_params(h):
            opt = torch.optim.SGD(h.parameters(), lr=0.5)
            for _ in range(3):  # zero-init chain: lam -> scorer[-1] -> scorer[0] (gets grad from step 3)
                opt.zero_grad()
                F.cross_entropy(h(x, ms), tgt).backward()
                opt.step()
            nz = {n: p.grad.abs().sum().item() > 0 for n, p in h.named_parameters()}
            assert all(nz.values()), (name, nz)
            msg += " grads OK"
        print(msg)
    pk = n_params(heads["K3-in(A2p)"])
    assert abs(pk - pa) / pa <= 0.10, (pk, pa)
    print(f"K3-in(A2p) params {pk} vs A2' {pa}: {100 * (pk - pa) / pa:+.1f}% (within ±10%)")
    print("A2' self-test PASS")
