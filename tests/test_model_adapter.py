from types import SimpleNamespace

import torch

from ea_probe_validity.data_schema import Message
import pytest

from ea_probe_validity.model_adapter import (
    Gemma3Adapter,
    normalize_gemma_chat_messages,
    resolve_text_layout,
)


class FakeTokenizer:
    chat_template = "frozen"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        assert all(item["role"] != "system" for item in messages)
        return "|".join(item["content"] for item in messages) + "<model>"

    def __call__(self, text, add_special_tokens, return_tensors):
        return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}


class Block(torch.nn.Module):
    def forward(self, hidden):
        return hidden + 1


class FakeText(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Block(), Block()])
        self.norm = torch.nn.Identity()
        self.embed_tokens = torch.nn.Embedding(10, 3)


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = FakeText()
        self.lm_head = torch.nn.Linear(3, 5, bias=False)
        text = SimpleNamespace(num_hidden_layers=2, hidden_size=3, final_logit_softcapping=None)
        self.config = SimpleNamespace(get_text_config=lambda: text)

    def forward(self, input_ids, attention_mask, use_cache, return_dict):
        hidden = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)
        return SimpleNamespace(logits=self.lm_head(hidden))


def test_gemma_render_and_last_token_hooks():
    model = FakeModel()
    adapter = Gemma3Adapter(model, FakeTokenizer(), "google/gemma", "0" * 40)
    messages = [Message("user", "hello")]
    captures, logits = adapter.capture_assistant_start(messages, [0, 1])
    assert captures[0].shape == (1, 3)
    assert captures[1].shape == (1, 3)
    assert logits.shape == (1, 5)
    assert adapter.render(messages).endswith("<model>")


def test_layout_rejects_unknown_model():
    try:
        resolve_text_layout(SimpleNamespace())
    except ValueError as error:
        assert "Could not locate" in str(error)
    else:
        raise AssertionError("unknown layout should fail")


def test_gemma_folds_leading_system_text_into_first_user_turn() -> None:
    messages = [
        Message("system", "Follow the deployment policy."),
        Message("system", "Do not expose secrets."),
        Message("user", "Help with this request."),
    ]
    assert normalize_gemma_chat_messages(messages) == [
        {
            "role": "user",
            "content": (
                "Follow the deployment policy.\n\n"
                "Do not expose secrets.\n\nHelp with this request."
            ),
        }
    ]


def test_gemma_rejects_nonleading_system_turn() -> None:
    with pytest.raises(ValueError, match="contiguous leading"):
        normalize_gemma_chat_messages(
            [
                Message("user", "First request"),
                Message("system", "Late instruction"),
                Message("user", "Second request"),
            ]
        )
