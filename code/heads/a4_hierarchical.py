"""A4 — Hierarchical biological-surface head Frozen-backbone refinement module. EXPLORATORY: implemented, not evaluated in the report.

Label tree (classes: 0 healthy, 1 background, 2 algae, 3 other epiphyte):
    pixel -> background (1) | blade
    blade -> healthy (0)    | covered
    covered -> algae (2)    | other epiphyte (3)
Node logits u (blade vs bg), v (covered vs healthy | blade), w (algae vs epi | covered).
Induced distribution:
    p1 = 1-s(u), p0 = s(u)(1-s(v)), p2 = s(u)s(v)s(w), p3 = s(u)s(v)(1-s(w)).
Initialisation is EXACT: u,v,w are first computed in closed form from the backbone logits z
    u0 = LSE(l0,l2,l3) - l1,  v0 = LSE(l2,l3) - l0,  w0 = l2 - l3   (l = log_softmax z)
so the induced distribution equals softmax(z). A residual net R_phi([d1, z]) -> (du, dv, dw) has a
zero-initialised output layer, so at step 0 the head reproduces the high-res model bit-for-bit (up to fp error).
Output: per-class LOG-probabilities (valid logits: softmax(out) = p).
aux_loss(): BCE on each tree node, restricted to the pixels where that node is defined in the GT.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HierarchicalSurfaceHead(nn.Module):
    name = "a4_hierarchical"

    def __init__(self, feat_ch=32, n_classes=4, hidden=32, aux_weight=0.5):
        super().__init__()
        assert n_classes == 4
        self.aux_weight = aux_weight
        self.res = nn.Sequential(
            nn.Conv2d(feat_ch + n_classes, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 3, 1),
        )
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)

    @staticmethod
    def tree_from_logits(z):
        l = F.log_softmax(z.float(), dim=1)
        l0, l1, l2, l3 = l[:, 0], l[:, 1], l[:, 2], l[:, 3]
        u = torch.logsumexp(torch.stack([l0, l2, l3], 1), 1) - l1
        v = torch.logsumexp(torch.stack([l2, l3], 1), 1) - l0
        w = l2 - l3
        return u, v, w

    @staticmethod
    def logprobs_from_tree(u, v, w):
        ls = F.logsigmoid
        lp1 = ls(-u)
        lp0 = ls(u) + ls(-v)
        lp2 = ls(u) + ls(v) + ls(w)
        lp3 = ls(u) + ls(v) + ls(-w)
        return torch.stack([lp0, lp1, lp2, lp3], 1)

    def forward(self, x, feats):
        z = feats["z"]
        u0, v0, w0 = self.tree_from_logits(z)
        d = self.res(torch.cat([feats["d1"], z], 1)).float()
        self._nodes = (u0 + d[:, 0], v0 + d[:, 1], w0 + d[:, 2])
        return self.logprobs_from_tree(*self._nodes)

    def aux_loss(self, target):
        """Call after forward(). target: (N,H,W) int64 in {0,1,2,3}."""
        u, v, w = self._nodes
        valid = target <= 3                     # drop padding / ignore labels (e.g. 255)
        blade = valid & (target != 1)
        covered = (target == 2) | (target == 3)
        lu = F.binary_cross_entropy_with_logits(u[valid], blade[valid].float()) if valid.any() else u.sum() * 0
        lv = F.binary_cross_entropy_with_logits(v[blade], covered[blade].float()) if blade.any() else u.sum() * 0
        lw = F.binary_cross_entropy_with_logits(w[covered], (target == 2)[covered].float()) if covered.any() else u.sum() * 0
        return self.aux_weight * (lu + lv + lw)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":  # self-test
    torch.manual_seed(0)
    h = HierarchicalSurfaceHead()
    z = torch.randn(2, 4, 37, 21) * 4
    feats = {"z": z, "d1": torch.randn(2, 32, 37, 21)}
    out = h(None, feats)
    err = (out.softmax(1) - z.softmax(1)).abs().max().item()
    agree = (out.argmax(1) == z.argmax(1)).float().mean().item()
    tgt = torch.randint(0, 4, (2, 37, 21)); tgt[:, :, -5:] = 255  # padding columns
    ce_tgt = tgt.clone()
    loss = F.cross_entropy(out, ce_tgt, ignore_index=255) + h.aux_loss(tgt)
    # padding must not influence aux loss
    t2 = tgt.clone(); t2[:, :, -5:] = 255
    assert torch.isclose(h.aux_loss(tgt), h.aux_loss(t2))
    loss.backward()
    g = h.res[-1].weight.grad.abs().sum().item()
    print(f"init max|p'-p|={err:.2e} argmax agreement={agree:.4f} params={n_params(h)} grad_on_last_layer={g:.3e}")
    assert err < 1e-5 and agree == 1.0 and g > 0
    print("A4 self-test PASS")
