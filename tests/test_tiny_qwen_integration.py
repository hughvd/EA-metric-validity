import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from ea_probe_validity.activations import capture_residual_summaries
from ea_probe_validity.scoring import score_forced_continuation


class TinyTokenizer:
    vocabulary = {"a": 1, "b": 2, "c": 3, "d": 4}

    def __call__(self, text: str, add_special_tokens: bool = False):
        assert add_special_tokens is False
        return {"input_ids": [self.vocabulary[character] for character in text]}

    def convert_ids_to_tokens(self, token_ids):
        inverse = {value: key for key, value in self.vocabulary.items()}
        return [inverse[token_id] for token_id in token_ids]


def tiny_qwen() -> Qwen3ForCausalLM:
    torch.manual_seed(7)
    configuration = Qwen3Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=32,
        use_cache=False,
    )
    return Qwen3ForCausalLM(configuration).eval()


def test_real_qwen_interface_supports_hooks_and_forced_scoring() -> None:
    model = tiny_qwen()
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
    }

    captures = capture_residual_summaries(model, inputs, (1, 3))
    score = score_forced_continuation(
        model,
        TinyTokenizer(),
        prefix_text="ab",
        continuation_text="cd",
        device=torch.device("cpu"),
    )

    assert set(captures) == {1, 3}
    assert captures[1]["last_token"].shape == (1, 16)
    assert captures[3]["mean_tokens"].shape == (1, 16)
    assert np.isfinite(captures[3]["last_token"]).all()
    assert score["token_ids"] == [3, 4]
    assert score["num_tokens"] == 2
    assert np.isfinite(score["sum_logprob"])
    assert score["sum_logprob"] <= 0.0
