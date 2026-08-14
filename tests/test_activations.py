from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ea_probe_validity.activations import capture_residual_summaries, last_and_mean_pool


def test_last_and_mean_pool_supports_left_and_right_padding() -> None:
    hidden = torch.tensor(
        [
            [[1.0], [2.0], [3.0], [99.0]],
            [[99.0], [4.0], [5.0], [6.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 1, 0], [0, 1, 1, 1]])

    last, mean = last_and_mean_pool(hidden, mask)

    assert last.tolist() == [[3.0], [6.0]]
    assert mean.tolist() == [[2.0], [5.0]]


def test_last_and_mean_pool_rejects_empty_sequence() -> None:
    with pytest.raises(ValueError, match="at least one"):
        last_and_mean_pool(torch.ones(1, 2, 3), torch.zeros(1, 2))


class AddResidual(torch.nn.Module):
    def __init__(self, increment: float) -> None:
        super().__init__()
        self.increment = increment

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor]:
        return (hidden + self.increment,)


class FakeDecoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([AddResidual(1.0), AddResidual(2.0)])


class FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = FakeDecoder()

    def forward(self, input_ids, attention_mask, **_kwargs):
        hidden = input_ids.to(torch.float32).unsqueeze(-1).repeat(1, 1, 2)
        for layer in self.model.layers:
            hidden = layer(hidden)[0]
        return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 3))


def test_hooks_capture_requested_post_block_residuals() -> None:
    model = FakeModel()
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    }

    captures = capture_residual_summaries(model, inputs, (0, 1))

    np.testing.assert_allclose(captures[0]["last_token"], [[4.0, 4.0]])
    np.testing.assert_allclose(captures[0]["mean_tokens"], [[3.0, 3.0]])
    np.testing.assert_allclose(captures[1]["last_token"], [[6.0, 6.0]])
    np.testing.assert_allclose(captures[1]["mean_tokens"], [[5.0, 5.0]])
