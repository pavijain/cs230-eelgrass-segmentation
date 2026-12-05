"""PI 2026-12-04 (Amendment 8): fine-tuned high-res U-Nets from train_patches.py; PRIMARY checkpoint = last.pt (no selection)."""
from models_registry import _unet

_RUNS = "/scratch/users/pavijain/cs230_final/runs"
EXTRA_MODELS = {}
for _r in ["pilot_R_s0", "ft_R600_s1", "ft_R600_s2", "ft_U600_s0", "ft_U600_s1", "ft_U600_s2", "ft_R2400_s1", "ft_R2400_s2"]:
    EXTRA_MODELS[_r] = (_unet, f"{_RUNS}/{_r}/last.pt", None, "native", False)
