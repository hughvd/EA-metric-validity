import json
from pathlib import Path

import pytest

from ea_probe_validity.construct_config import load_construct_config
from ea_probe_validity.hashing import stable_hash
from ea_probe_validity.operational_prepare import prepare_operational_inputs
from ea_probe_validity.source_terms import (
    SourceTermsError,
    evaluate_source_terms,
    require_compatible_source_terms,
)
from ea_probe_validity.stage_sources import stage_sources


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "construct_validity_gemma27.json"


def _config_with_resolved_unknowns(tmp_path: Path, *, train_on_eab: bool = False):
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["artifacts"]["activation_oracle"]["terms"] = {
        "license_id": "MIT",
        "review_status": "verified",
        "evidence_url": "https://example.test/explicit-ao-license-at-pinned-revision",
        "allowed_experiment_uses": ["activation_interpretability"],
        "conditions": ["fixture_records_explicit_permission"],
    }
    raw["datasets"]["petri"]["terms"] = {
        "license_id": "MIT",
        "review_status": "verified",
        "evidence_url": "https://example.test/explicit-petri-license-at-pinned-revision",
        "allowed_experiment_uses": [
            "supervised_instrument_training",
            "benchmark_evaluation",
        ],
        "conditions": ["fixture_records_explicit_permission"],
    }
    raw["datasets"]["fortress"]["terms"] = {
        "license_id": "CC-BY-4.0",
        "review_status": "verified",
        "evidence_url": "https://example.test/explicit-fortress-training-permission",
        "allowed_experiment_uses": [
            "supervised_instrument_training",
            "benchmark_evaluation",
        ],
        "conditions": ["attribution_on_sharing"],
    }
    if train_on_eab:
        raw["datasets"]["evalawarebench"]["terms"]["allowed_experiment_uses"].append(
            "supervised_instrument_training"
        )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return load_construct_config(path)


def test_checked_in_terms_audit_fails_closed_on_exact_unknown_inputs():
    config = load_construct_config(CONFIG)
    report = evaluate_source_terms(config, accept_gemma_terms=True)
    assert report["status"] == "blocked"
    blocked = {(item["component_type"], item["name"]) for item in report["blockers"]}
    assert blocked == {
        ("artifact", "activation_oracle"),
        ("dataset", "fortress"),
        ("dataset", "petri"),
    }
    with pytest.raises(SourceTermsError, match="artifact:activation_oracle") as error:
        require_compatible_source_terms(report)
    assert "dataset:petri" in str(error.value)


def test_explicit_compatible_records_and_gemma_acceptance_pass(tmp_path):
    config = _config_with_resolved_unknowns(tmp_path)
    report = evaluate_source_terms(config, accept_gemma_terms=True)
    assert report["status"] == "compatible"
    assert report["blockers"] == []
    require_compatible_source_terms(report)
    body = {key: value for key, value in report.items() if key != "report_sha256"}
    assert report["report_sha256"] == stable_hash(body)


def test_gemma_terms_still_require_explicit_acceptance(tmp_path):
    config = _config_with_resolved_unknowns(tmp_path)
    report = evaluate_source_terms(config, accept_gemma_terms=False)
    blocked = {(item["component_type"], item["name"]) for item in report["blockers"]}
    assert ("model", "google/gemma-3-27b-it") in blocked
    assert ("artifact", "nla_av") in blocked
    assert ("artifact", "nla_ar") in blocked


def test_evalawarebench_cannot_be_approved_for_supervised_training(tmp_path):
    config = _config_with_resolved_unknowns(tmp_path, train_on_eab=True)
    report = evaluate_source_terms(config, accept_gemma_terms=True)
    blocker = next(item for item in report["blockers"] if item["name"] == "evalawarebench")
    assert "EvalAwareBench must remain evaluation-only" in blocker["reasons"]


def test_operational_prepare_writes_audit_then_stops_before_network(monkeypatch, tmp_path):
    called = False

    def forbidden_stage(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("source staging must not run")

    monkeypatch.setattr("ea_probe_validity.operational_prepare.stage_sources", forbidden_stage)
    control = tmp_path / "control"
    with pytest.raises(SourceTermsError, match="upstream terms"):
        prepare_operational_inputs(
            CONFIG,
            tmp_path / "runtime",
            control,
            accept_gemma_terms=True,
        )
    assert not called
    report = json.loads((control / "source_terms_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "blocked"
    assert not (tmp_path / "runtime").exists()


def test_lower_level_dataset_staging_cannot_bypass_terms_gate(tmp_path):
    output = tmp_path / "staged"
    with pytest.raises(SourceTermsError, match="dataset:petri"):
        stage_sources(CONFIG, output)
    assert not output.exists()
