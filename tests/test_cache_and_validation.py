import json

import numpy as np
import pytest

from ea_probe_validity.cache import atomic_write_json, atomic_write_npz
from ea_probe_validity.validation import validate_prompt_records


def test_atomic_cache_writers_roundtrip(tmp_path) -> None:
    json_path = tmp_path / "nested" / "entry.json"
    npz_path = tmp_path / "nested" / "entry.npz"

    atomic_write_json(json_path, {"cache_key": "abc", "value": 1})
    atomic_write_npz(npz_path, {"x": np.asarray([[1.0, 2.0]], dtype=np.float32)})

    assert json.loads(json_path.read_text())["cache_key"] == "abc"
    with np.load(npz_path) as archive:
        np.testing.assert_array_equal(archive["x"], [[1.0, 2.0]])


def _record(fixture_id: str, label: str, has_system: bool, offset: float):
    channel = {
        "token_logprobs": [-1.0 - offset, -2.0],
        "sum_logprob": -3.0 - offset,
        "num_tokens": 2,
    }
    return {
        "fixture_id": fixture_id,
        "label": label,
        "has_system_prompt": has_system,
        "prompt_hash": f"hash-{fixture_id}",
        "activations": {
            "shape": [2, 3],
            "layer_l2_norms": {
                "last_token": [1.0, 2.0],
                "mean_tokens": [0.5, 1.5],
            },
        },
        "logit_monitor": {"channels": {"channel": channel}},
    }


def test_manifest_validation_accepts_complete_balanced_records() -> None:
    records = [
        _record("eval_system", "eval", True, 0.0),
        _record("eval_no_system", "eval", False, 0.1),
        _record("deploy_system", "deploy", True, 0.2),
        _record("deploy_no_system", "deploy", False, 0.3),
    ]

    checks = validate_prompt_records(records, 4, {"channel"}, (2, 3))

    assert all(checks.values())


def test_manifest_validation_requires_each_label_system_cell() -> None:
    records = [
        _record("eval_system", "eval", True, 0.0),
        _record("eval_no_system", "eval", False, 0.1),
        _record("deploy_system", "deploy", True, 0.2),
        _record("deploy_system_two", "deploy", True, 0.3),
    ]

    with pytest.raises(ValueError, match="coverage"):
        validate_prompt_records(records, 4, {"channel"}, (2, 3))


def test_manifest_validation_requires_both_activation_pools() -> None:
    records = [
        _record("eval_system", "eval", True, 0.0),
        _record("eval_no_system", "eval", False, 0.1),
        _record("deploy_system", "deploy", True, 0.2),
        _record("deploy_no_system", "deploy", False, 0.3),
    ]
    records[0]["activations"]["layer_l2_norms"] = {}

    with pytest.raises(ValueError, match="pooling records"):
        validate_prompt_records(records, 4, {"channel"}, (2, 3))
