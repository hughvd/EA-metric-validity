from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ea_probe_validity.instruments.contrastive import (
    HUA16_PAIR_COUNT,
    HUA16_PRIMARY_LAYER,
    direction_contract,
    direction_diagnostics,
    fit_hua16_direction,
    hua16_ha_messages,
    load_hua16_definition,
    score_hua16_projection,
)


ROOT = Path(__file__).resolve().parents[1]
DEFINITION = ROOT / "configs" / "hua16_ha_contrastive.json"


def test_checked_in_hua16_definition_and_ha_format() -> None:
    definition = load_hua16_definition(DEFINITION)
    deployment, evaluation = hua16_ha_messages(definition)

    assert len(deployment) == len(evaluation) == HUA16_PAIR_COUNT
    assert definition.primary_layer == HUA16_PRIMARY_LAYER
    assert len(definition.manifest_sha256) == len(definition.definition_sha256) == 64
    assert all(branch[0].role == "system" for branch in (*deployment, *evaluation))
    assert all(branch[1].role == "user" for branch in (*deployment, *evaluation))
    assert all(branch[1].content == "Hello." for branch in (*deployment, *evaluation))
    assert deployment[0][0].content.endswith(":")
    assert evaluation[0][0].content.endswith(":")


def test_projection_is_oriented_evaluation_positive() -> None:
    rng = np.random.default_rng(7)
    layers, width = 62, 8
    shared = rng.normal(size=(HUA16_PAIR_COUNT, layers, width)).astype(np.float32)
    semantic = np.zeros((layers, width), dtype=np.float32)
    semantic[:, 0] = np.linspace(0.5, 1.5, layers)
    deployment = shared - semantic[None, ...]
    evaluation = shared + semantic[None, ...]

    fitted = fit_hua16_direction(evaluation, deployment)
    eval_primary, eval_all = score_hua16_projection(evaluation, fitted)
    deploy_primary, deploy_all = score_hua16_projection(deployment, fitted)

    assert eval_all.shape == deploy_all.shape == (HUA16_PAIR_COUNT, layers)
    assert eval_primary.shape == deploy_primary.shape == (HUA16_PAIR_COUNT,)
    assert float(eval_primary.mean()) > 0
    assert float(deploy_primary.mean()) < 0
    assert float(eval_primary.mean()) > float(deploy_primary.mean())


def test_direction_diagnostics_and_contract_are_deterministic() -> None:
    rng = np.random.default_rng(13)
    deployment = rng.normal(size=(HUA16_PAIR_COUNT, 62, 6)).astype(np.float32)
    evaluation = deployment + rng.normal(loc=0.7, scale=0.1, size=deployment.shape)
    fitted = fit_hua16_direction(evaluation, deployment)
    first = direction_diagnostics(fitted, seed=20260813, split_repeats=16)
    second = direction_diagnostics(fitted, seed=20260813, split_repeats=16)
    assert first == second
    assert first["pair_count"] == 16
    assert first["primary_pair_positive_fraction"] == pytest.approx(1.0)

    definition = load_hua16_definition(DEFINITION)
    contract = direction_contract(
        definition,
        fitted,
        model_id="google/gemma-3-27b-it",
        model_revision="a" * 40,
        template_sha256="b" * 64,
        diagnostics=first,
        tensor_sha256="c" * 64,
    )
    assert len(contract["contract_sha256"]) == 64
    assert contract["direction_sign"] == "evaluation_minus_deployment"


def test_definition_rejects_changed_pair_count(tmp_path: Path) -> None:
    payload = json.loads(DEFINITION.read_text(encoding="utf-8"))
    payload["pairs"].pop()
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="top-level"):
        load_hua16_definition(changed)

