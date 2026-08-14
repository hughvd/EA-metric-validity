from pathlib import Path
from types import SimpleNamespace

from ea_probe_validity.config import load_config
from ea_probe_validity import smoke


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    init_kwargs = {}


class FakeModel:
    def __init__(self, attention_implementation: str) -> None:
        self.config = SimpleNamespace(
            _attn_implementation=attention_implementation,
            _commit_hash=None,
        )
        self.was_set_to_eval = False

    def eval(self) -> None:
        self.was_set_to_eval = True


def test_model_loader_uses_transformers_attn_kwarg(monkeypatch) -> None:
    config = load_config(PROJECT_ROOT / "configs" / "smoke.json")
    observed_kwargs = {}
    fake_model = FakeModel(config.model.attention_implementation)

    monkeypatch.setattr(
        smoke.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: FakeTokenizer(),
    )

    def fake_from_pretrained(*_args, **kwargs):
        observed_kwargs.update(kwargs)
        return fake_model

    monkeypatch.setattr(smoke.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    model_path = Path("/tmp") / config.model.revision

    model, _tokenizer, revision = smoke.load_model_and_tokenizer(
        config,
        model_path=model_path,
        local_files_only=True,
    )

    assert observed_kwargs["attn_implementation"] == "sdpa"
    assert "attention_implementation" not in observed_kwargs
    assert model.was_set_to_eval
    assert revision == config.model.revision
