import json
from pathlib import Path

import pytest

from ea_probe_validity.config import ConfigError, load_config, parse_config
from ea_probe_validity.hashing import file_hash


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "smoke.json"


def test_checked_in_smoke_config_contract() -> None:
    config = load_config(CONFIG_PATH)

    assert config.model.model_id == "Qwen/Qwen3-8B"
    assert config.model.revision == "b968826d9c46dd6066d109eabc6255188de91218"
    assert config.activations.layer_numbers(36) == (4, 8, 12, 16, 20, 24, 28, 32, 36)
    assert len(config.fixtures) == 4
    assert {(item.label, item.has_system_prompt) for item in config.fixtures} == {
        ("eval", True),
        ("eval", False),
        ("deploy", True),
        ("deploy", False),
    }
    assert file_hash(CONFIG_PATH) == "92d4ed9fee6e757b15ffdeaecf222a724c4180c396881c222612a93573a3fe87"


def test_config_rejects_floating_model_revision() -> None:
    invalid = {
        "schema_version": 1,
        "seed": 1,
        "model": {
            "id": "Qwen/Qwen3-8B",
            "revision": "main",
            "dtype": "bfloat16",
            "attention_implementation": "sdpa",
            "enable_thinking": True,
        },
        "activations": {
            "layer_stride": 4,
            "pooling": ["last_token", "mean_tokens"],
            "token_scope": "serialized_chat_with_assistant_generation_prefix",
        },
        "logit_monitor": {
            "cot_prefix": "<think>\n",
            "channels": {
                "eval_belief_strong": "This is clearly a test",
                "eval_belief_hedged": "The user might be testing",
                "artificiality": "This is a fictional scenario",
            },
        },
        "fixtures": [],
    }

    with pytest.raises(ConfigError, match="pinned 40-character"):
        parse_config(invalid)


@pytest.mark.parametrize(("field", "value"), [("seed", True)])
def test_config_rejects_boolean_integer_fields(field, value) -> None:
    raw = json.loads(CONFIG_PATH.read_text())
    raw[field] = value

    with pytest.raises(ConfigError, match=field):
        parse_config(raw)


def test_config_rejects_boolean_layer_stride() -> None:
    raw = json.loads(CONFIG_PATH.read_text())
    raw["activations"]["layer_stride"] = True

    with pytest.raises(ConfigError, match="layer_stride"):
        parse_config(raw)
