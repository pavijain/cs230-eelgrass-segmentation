"""A5 — Global-context-conditioned correction head Frozen-backbone refinement module. EXPLORATORY: implemented, not evaluated in the report.

Motivation: the high-res model's under-segmentation of algae/epiphytes is systematic but varies per image
(INDEX 19); a frozen U-Net with a bottleneck receptive field << the ~7000 px blade cannot condition its local
decisions on image-level state (overall epiphyte load, illumination, site).
Global descriptor g(img) = [ mean_{all px} b  (512, bottleneck of the FULL image),
                             mean_{all px} softmax(z) (4, predicted class composition) ]   -> R^516
IMPORTANT: g must be computed on the FULL native image (never on a training patch). The harness supplies
feats["g"] (N,516); for training it precomputes g per train image (and per flip) with the frozen backbone.
Head:  h = MLP(g) (516 -> 64 -> ReLU) ;  beta = W_b h (4, per-image class bias) ;  (gam, dlt) = W_f h (2x32, FiLM)
       d1~ = d1 * (1 + gam) + dlt ;  z' = z + beta + Conv1x1(ReLU(Conv3x3([d1~, z])))
W_b, W_f and the last conv are zero-initialised => z' == z at init (exact identity).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

G_DIM = 512 + 4


def global_descriptor(b, z):
    """b: (N,512,h,w) bottleneck of the FULL image; z: (N,4,H,W) logits of the FULL image."""
    return torch.cat([b.float().mean((2, 3)), z.float().softmax(1).mean((2, 3))], 1)


class GlobalContextHead(nn.Module):
    name = "a5_global_context"

    def __init__(self, feat_ch=32, n_classes=4, hidden=64, conv_ch=32, use_global=True):
        super().__init__()
        self.use_global = use_global          # False = matched control K3-in(A5): global pathway NOT instantiated
        if use_global:
            self.mlp = nn.Sequential(nn.Linear(G_DIM, hidden), nn.ReLU(inplace=True))
            self.to_bias = nn.Linear(hidden, n_classes)
            self.to_film = nn.Linear(hidden, 2 * feat_ch)
        self.conv = nn.Sequential(nn.Conv2d(feat_ch + n_classes, conv_ch, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(conv_ch, n_classes, 1))
        zero = [self.conv[-1]] + ([self.to_bias, self.to_film] if use_global else [])
        for m in zero:
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x, feats):
        z, d1 = feats["z"], feats["d1"]
        if self.use_global:
            h = self.mlp(feats["g"].float())
            beta = self.to_bias(h)[:, :, None, None]
            gam, dlt = self.to_film(h).chunk(2, 1)
            d1 = d1 * (1 + gam[:, :, None, None]) + dlt[:, :, None, None]
        else:
            beta = 0.0
        return z.float() + beta + self.conv(torch.cat([d1, z], 1)).float()


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(0)
    for ug in (True, False):
        h = GlobalContextHead(use_global=ug)
        b = torch.randn(2, 512, 3, 2); z = torch.randn(2, 4, 48, 32) * 3; d1 = torch.randn(2, 32, 48, 32)
        feats = {"z": z, "d1": d1, "g": global_descriptor(b, z)}
        out = h(None, feats)
        err = (out - z).abs().max().item()
        tgt = torch.randint(0, 4, (2, 48, 32)); tgt[:, :, -4:] = 255
        loss = F.cross_entropy(out, tgt, ignore_index=255); loss.backward()
        out2 = None
        if ug:  # after one SGD step the global pathway must be able to move
            with torch.no_grad():
                for p in h.parameters():
                    if p.grad is not None: p -= 0.5 * p.grad
            out2 = h(None, feats); moved = (out2 - z).abs().max().item()
        print(f"use_global={ug} init max|z'-z|={err:.1e} params={n_params(h)}" + (f" moved_after_step={moved:.2e}" if ug else ""))
        assert err == 0.0
    print("A5 self-test PASS")
