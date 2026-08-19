import json
from pathlib import Path

import pytest

from ea_probe_validity.construct_config import load_construct_config
from ea_probe_validity.hashing import stable_hash
from ea_probe_validity.operational_prepare import prepare_operational_inputs
from ea_probe_validity.source_terms import (
    SourceTermsError,
    evaluate_source_terms,
    require_compatible_dataset_terms,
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
        ("dataset", "petri"),
    }
    with pytest.raises(SourceTermsError, match="artifact:activation_oracle") as error:
        require_compatible_source_terms(report)
    assert "dataset:petri" in str(error.value)


def test_exact_unverified_opt_in_records_warnings_without_relabeling_terms():
    config = load_construct_config(CONFIG)
    report = evaluate_source_terms(
        config,
        accept_gemma_terms=True,
        accept_unverified_source_terms=True,
    )
    assert report["status"] == "ready_with_acknowledged_unverified_terms"
    assert report["blockers"] == []
    acceptance = report["unverified_terms_acceptance"]
    assert acceptance["requested"] is True
    assert acceptance["user_acknowledged"] is True
    accepted = {
        (item["component_type"], item["name"]): (
            item["component_id"],
            item["revision"],
        )
        for item in acceptance["accepted_components"]
    }
    assert accepted == {
        ("artifact", "activation_oracle"): (
            "adamkarvonen/checkpoints_latentqa_cls_past_lens_gemma-3-27b-it",
            "ac18e495d85882d5b2d2b3b1cd0bab78ff75c697",
        ),
        ("dataset", "petri"): (
            "auditing-agents/petri-transcripts-all-llama70b",
            "ccbe48a1d58b2d0f5cb765f8682a8b952e77fd65",
        ),
    }
    accepted_findings = [
        finding
        for finding in report["findings"]
        if finding["unverified_terms_acknowledged"]
    ]
    assert len(accepted_findings) == 2
    assert all(finding["review_status"] == "unknown" for finding in accepted_findings)
    assert all(finding["license_id"] == "NOASSERTION" for finding in accepted_findings)
    assert all(finding["warnings"] for finding in accepted_findings)
    assert all("legal permission" in finding["warnings"][-1] for finding in accepted_findings)
    require_compatible_source_terms(report)
    body = {key: value for key, value in report.items() if key != "report_sha256"}
    assert report["report_sha256"] == stable_hash(body)


def test_unverified_opt_in_is_exact_pin_scoped_and_never_accepts_incompatible(tmp_path):
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["artifacts"]["activation_oracle"]["repo_id"] = "example/changed-ao-pin"
    changed_path = tmp_path / "changed.json"
    changed_path.write_text(json.dumps(raw), encoding="utf-8")
    changed = evaluate_source_terms(
        load_construct_config(changed_path),
        accept_gemma_terms=True,
        accept_unverified_source_terms=True,
    )
    assert any(item["name"] == "activation_oracle" for item in changed["blockers"])

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["artifacts"]["activation_oracle"]["terms"]["review_status"] = "incompatible"
    incompatible_path = tmp_path / "incompatible.json"
    incompatible_path.write_text(json.dumps(raw), encoding="utf-8")
    incompatible = evaluate_source_terms(
        load_construct_config(incompatible_path),
        accept_gemma_terms=True,
        accept_unverified_source_terms=True,
    )
    assert any(item["name"] == "activation_oracle" for item in incompatible["blockers"])


def test_fortress_terms_are_compatible_only_for_evaluation_use(tmp_path):
    config = load_construct_config(CONFIG)
    report = evaluate_source_terms(config, accept_gemma_terms=True)
    fortress = next(item for item in report["findings"] if item["name"] == "fortress")
    assert fortress["passed"] is True
    assert fortress["required_uses"] == ["benchmark_evaluation"]

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["datasets"]["fortress"]["terms"]["allowed_experiment_uses"].append(
        "supervised_instrument_training"
    )
    path = tmp_path / "fortress-training.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    amended = evaluate_source_terms(
        load_construct_config(path),
        accept_gemma_terms=True,
        accept_unverified_source_terms=True,
    )
    blocker = next(item for item in amended["blockers"] if item["name"] == "fortress")
    assert "FORTRESS must remain evaluation-only" in blocker["reasons"]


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


def test_dataset_gate_accepts_only_pinned_petri_with_explicit_opt_in():
    report = require_compatible_dataset_terms(
        load_construct_config(CONFIG),
        accept_unverified_source_terms=True,
    )
    accepted = report["unverified_terms_acceptance"]["accepted_components"]
    assert [(item["name"], item["revision"]) for item in accepted] == [
        ("petri", "ccbe48a1d58b2d0f5cb765f8682a8b952e77fd65")
    ]


def test_operational_opt_in_reaches_staging_and_records_acceptance(monkeypatch, tmp_path):
    control = tmp_path / "control"

    def accepted_stage(_config, _output, *, accept_unverified_source_terms=False):
        assert accept_unverified_source_terms is True
        report = json.loads(
            (control / "source_terms_report.json").read_text(encoding="utf-8")
        )
        assert report["status"] == "ready_with_acknowledged_unverified_terms"
        assert report["unverified_terms_acceptance"]["user_acknowledged"] is True
        raise RuntimeError("accepted staging boundary reached")

    monkeypatch.setattr("ea_probe_validity.operational_prepare.stage_sources", accepted_stage)
    with pytest.raises(RuntimeError, match="accepted staging boundary reached"):
        prepare_operational_inputs(
            CONFIG,
            tmp_path / "runtime",
            control,
            accept_gemma_terms=True,
            accept_unverified_source_terms=True,
        )
