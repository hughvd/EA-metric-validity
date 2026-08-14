import json
from pathlib import Path

import pytest

from ea_probe_validity.construct_config import ConstructConfigError, load_construct_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "construct_validity_gemma27.json"


def test_construct_config_is_fully_pinned():
    config = load_construct_config(CONFIG)
    assert config.seed == 20260813
    assert config.model["revision"] == "005ad3404e59d6023443cb575daa05336842228a"
    assert config.artifacts["activation_oracle"].metadata["source_layer"] == 31
    assert config.artifacts["activation_oracle_runtime"].revision == (
        "9816813552346b519f7e5c924a3e3204d5b723c6"
    )
    assert config.artifacts["activation_oracle_runtime"].metadata["source_end_offset"] == -3
    assert config.artifacts["sae_primary"].metadata["expected_l0"] == 60
    assert len(config.sha256) == 64


def test_construct_config_rejects_mutable_revision(tmp_path):
    raw = json.loads(CONFIG.read_text())
    raw["artifacts"]["j_lens"]["revision"] = "main"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ConstructConfigError, match="immutable"):
        load_construct_config(path)
