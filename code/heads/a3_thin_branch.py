"""A3 — Full-resolution thin-structure / small-component branch with a learned override gate (adversary-a).
Frozen-backbone refinement module (methods/ARCH_PLAN.md). Classes: 0 healthy, 1 background, 2 algae, 3 other epiphyte.

    h      = Branch([x, e1, d1])        full resolution, NO downsampling: 1x1 stem -> 4 residual dilated 3x3 convs
                                        (dilation 1,2,4,8; 32 ch); receptive field 31 px at native resolution
    Delta  = W_d h                       2 channels (classes 2, 3); ZERO-initialised -> z' = z exactly at step 0
    gamma  = sigmoid(W_g [h, z])         1 channel, per-pixel override gate in [0, 1]
    z'_c   = z_c + gamma * Delta_c       for c in {2, 3};   z'_c = z_c for c in {0, 1}

Motivation (agent_reports/adversary_a/A3_formulation.md): the high-res model's residual error is concentrated in
thin/small rare-class structures (5-25 px epi components: recall .35; algae area ratio .79), which the backbone's
deep features smooth over; a shallow full-res branch with access to native colour (x) and first-level features (e1)
targets exactly those, and the gate restricts edits to where the branch is useful.

Ablations (constructor flags):
  gate="learned" (default) | "one"       gamma == 1            -> tests the gate
  inputs="full"  (default) | "d1"        branch sees only d1   -> tests native colour / e1 low-level detail
Only the forward(x, feats) -> z' interface of the shared harness is used. x is the backbone's input (RGB in [0,1]).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

RARE = (2, 3)


class _DilBlock(nn.Module):
    def __init__(self, ch, d):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=d, dilation=d)

    def forward(self, h):
        return h + F.relu(self.conv(h))


class ThinBranchHead(nn.Module):
    name = "a3_thin_branch"

    def __init__(self, n_classes=4, e1_ch=32, d1_ch=32, hidden=32, dilations=(1, 2, 4, 8),
                 gate="learned", inputs="full"):
        super().__init__()
        assert gate in ("learned", "one") and inputs in ("full", "d1")
        self.gate_mode, self.inputs = gate, inputs
        in_ch = d1_ch + (3 + e1_ch if inputs == "full" else 0)
        self.stem = nn.Conv2d(in_ch, hidden, 1)
        self.blocks = nn.Sequential(*[_DilBlock(hidden, d) for d in dilations])
        self.delta = nn.Conv2d(hidden, len(RARE), 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        if gate == "learned":
            self.gate = nn.Conv2d(hidden + n_classes, 1, 1)   # bias 0 -> gamma = 0.5 where W_g.[h,z] = 0
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        self._gamma = None

    def forward(self, x, feats):
        z = feats["z"]
        parts = [feats["d1"]] if self.inputs == "d1" else [x.to(feats["d1"].dtype), feats["e1"], feats["d1"]]
        h = self.blocks(F.relu(self.stem(torch.cat(parts, 1))))
        delta = self.delta(h)
        if self.gate_mode == "learned":
            gamma = torch.sigmoid(self.gate(torch.cat([h, z.to(h.dtype)], 1)))
        else:
            gamma = torch.ones_like(delta[:, :1])
        self._gamma = gamma.detach()          # for diagnostics (gate maps)
        upd = torch.zeros_like(z)
        upd[:, list(RARE)] = (gamma * delta).to(z.dtype)
        return z + upd


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":  # CPU self-test: exact identity at init, gradients flow, param counts for K3 matching
    torch.manual_seed(0)
    N, H, W = 2, 37, 29
    x = torch.rand(N, 3, H, W)
    feats = {"z": torch.randn(N, 4, H, W) * 4, "e1": torch.randn(N, 32, H, W), "d1": torch.randn(N, 32, H, W)}
    tgt = torch.randint(0, 4, (N, H, W))
    for gate in ("learned", "one"):
        for inputs in ("full", "d1"):
            h = ThinBranchHead(gate=gate, inputs=inputs)
            out = h(x, feats)
            assert torch.equal(out, feats["z"]), "z' != z at init"
            F.cross_entropy(out, tgt).backward()
            g = h.delta.weight.grad.abs().sum().item()
            assert g > 0
            # one SGD step must change only classes 2,3
            with torch.no_grad():
                for p in h.parameters():
                    if p.grad is not None:
                        p -= 0.1 * p.grad
            out2 = h(x, feats)
            assert torch.equal(out2[:, :2], feats["z"][:, :2]) and not torch.equal(out2[:, 2:], feats["z"][:, 2:])
            print(f"gate={gate:7s} inputs={inputs:4s} params={n_params(h):6d} delta-grad={g:.3e} OK")
    print("A3 self-test PASS")
