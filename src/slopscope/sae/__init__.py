"""Centered Top-K Sparse Autoencoders and audited encoder banks."""

from .encoder import (
    AuditedSAEBank,
    LayerBankEntry,
    TopKSAE,
    TopKSAEEncoder,
    compute_band_scales,
    compute_collinearity_weights,
    huber_excess_loss,
)
from .train import (
    analyze_latents,
    build_confound_matrix,
    load_activation_metas,
    load_layers_from_shards,
    residualize_confounds,
    train_sae_microscope,
    train_topk_sae,
)

__all__ = [
    "AuditedSAEBank",
    "LayerBankEntry",
    "TopKSAE",
    "TopKSAEEncoder",
    "analyze_latents",
    "build_confound_matrix",
    "compute_band_scales",
    "compute_collinearity_weights",
    "huber_excess_loss",
    "load_activation_metas",
    "load_layers_from_shards",
    "residualize_confounds",
    "train_sae_microscope",
    "train_topk_sae",
]
