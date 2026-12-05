"""EXPLORATORY (not evaluated in the report). A2 -- REPLACED per EVAL_PROTOCOL Amendments 5/6.
The decoder-level gated fusion that used to live here (md5 03281b997319460f9ba3006587370235) is archived verbatim at
an internal archive (not included) and is NOT a Holm-family candidate.
A2' (learned per-pixel attention over input scales 0.75/1/1.25, exact identity at init) is in a2p_scale_attention.py;
this module re-exports it so that imports of the old name resolve to the new head.
"""
from .a2p_scale_attention import (K3InA2p, ScaleAttentionHead, UniformScaleAverage,  # noqa: F401
                                  multiscale_inputs, n_params)

GatedMultiScaleHead = ScaleAttentionHead  # old name -> new head
build = ScaleAttentionHead
