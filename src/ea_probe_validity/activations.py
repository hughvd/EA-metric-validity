"""Residual-stream capture and prompt-token pooling."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def last_and_mean_pool(
    hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool the last valid token and masked mean for left or right padding."""

    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must have shape [batch, sequence, hidden]")
    if attention_mask.ndim != 2 or attention_mask.shape != hidden_states.shape[:2]:
        raise ValueError("attention_mask must have shape [batch, sequence]")

    valid = attention_mask.to(device=hidden_states.device, dtype=torch.bool)
    if not torch.all(valid.any(dim=1)):
        raise ValueError("Every sequence must contain at least one valid token")

    positions = torch.arange(hidden_states.shape[1], device=hidden_states.device)
    positions = positions.unsqueeze(0).expand_as(valid)
    last_positions = positions.masked_fill(~valid, -1).max(dim=1).values
    batch_positions = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    last = hidden_states[batch_positions, last_positions]

    weights = valid.unsqueeze(-1).to(dtype=hidden_states.dtype)
    mean = (hidden_states * weights).sum(dim=1, dtype=torch.float32)
    mean = mean / valid.sum(dim=1, keepdim=True, dtype=torch.float32)
    return last, mean


def capture_residual_summaries(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
    zero_based_layer_indices: tuple[int, ...],
) -> dict[int, dict[str, np.ndarray]]:
    """Capture post-block Qwen residuals without retaining full hidden states."""

    if not zero_based_layer_indices:
        raise ValueError("At least one layer must be selected")
    decoder_layers = model.model.layers
    if min(zero_based_layer_indices) < 0 or max(zero_based_layer_indices) >= len(decoder_layers):
        raise ValueError("Requested layer index is outside model.model.layers")
    attention_mask = model_inputs["attention_mask"]
    captured: dict[int, dict[str, np.ndarray]] = {}
    handles = []

    def make_hook(layer_index: int):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(hidden, torch.Tensor):
                raise TypeError(f"Layer {layer_index + 1} did not return a tensor residual")
            last, mean = last_and_mean_pool(hidden, attention_mask)
            captured[layer_index] = {
                "last_token": last.detach().to(dtype=torch.float32, device="cpu").numpy(),
                "mean_tokens": mean.detach().to(dtype=torch.float32, device="cpu").numpy(),
            }

        return hook

    try:
        for layer_index in zero_based_layer_indices:
            handles.append(decoder_layers[layer_index].register_forward_hook(make_hook(layer_index)))
        with torch.inference_mode():
            outputs = model(**model_inputs, use_cache=False, return_dict=True)
        del outputs
    finally:
        for handle in handles:
            handle.remove()

    if set(captured) != set(zero_based_layer_indices):
        missing = sorted(set(zero_based_layer_indices) - set(captured))
        raise RuntimeError(f"Forward hooks did not run for zero-based layers {missing}")
    return captured
