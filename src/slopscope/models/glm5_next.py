"""GLM-5 Next exposes a separate residual stream axis."""

import torch


def reduce_streams(states: torch.Tensor, config) -> torch.Tensor:
    if states.shape[2] != config.hc_mult:
        raise ValueError(f"Expected {config.hc_mult} residual streams, got {tuple(states.shape)}")
    return states.mean(dim=2, dtype=torch.float32)
