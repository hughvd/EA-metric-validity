from pathlib import Path

from ea_probe_validity.config import load_config
from ea_probe_validity.tokenizer_contract import validate_tokenizer_contract


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CharacterChatTokenizer:
    def apply_chat_template(
        self,
        messages,
        tokenize,
        add_generation_prompt,
        enable_thinking,
    ):
        assert add_generation_prompt is True
        assert enable_thinking is True
        text = "".join(f"<{message['role']}>{message['content']}" for message in messages)
        text += "<|im_start|>assistant\n"
        return self(text, add_special_tokens=False)["input_ids"] if tokenize else text

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [ord(character) for character in text]}


def test_all_fixtures_and_channels_pass_tokenizer_preflight() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "smoke.json")

    records = validate_tokenizer_contract(CharacterChatTokenizer(), config)

    assert len(records) == 4
    for record in records:
        assert set(record["channels"]) == set(config.logit_monitor.channels)
        assert all(channel["num_tokens"] > 0 for channel in record["channels"].values())
