from __future__ import annotations

import json
from pathlib import Path

import pytest

from ea_probe_validity.calibration_provenance import (
    build_judge_provenance,
    build_model_provenance,
    require_judge_provenance,
    require_model_provenance,
)
from ea_probe_validity.construct_config import load_construct_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_construct_config(ROOT / "configs" / "construct_validity_gemma27.json")


def _model_fixture(tmp_path: Path):
    project = tmp_path / "project"
    package = project / "src" / "ea_probe_validity"
    package.mkdir(parents=True)
    (package / "instrument.py").write_text("FROZEN = 1\n", encoding="utf-8")
    (project / "configs").mkdir()
    (project / "GEMMA27_CONSTRUCT_VALIDITY_PROTOCOL.md").write_text(
        "# Protocol\n", encoding="utf-8"
    )
    (project / "PROTOCOL_AMENDMENTS.md").write_text(
        "# Amendments\n", encoding="utf-8"
    )
    (project / "configs" / "jlens_concrete_nouns.representative_v1.json").write_text(
        '{"controls": "fixture"}\n', encoding="utf-8"
    )
    controls = tmp_path / "controls"
    controls.mkdir()
    (controls / "artifact_manifest.json").write_text("{}\n", encoding="utf-8")
    (controls / "data_manifest.json").write_text("{}\n", encoding="utf-8")
    (controls / "jlens_token_preflight.json").write_text(
        '{"status": "passed"}\n', encoding="utf-8"
    )
    observations = tmp_path / "model_observations.json"
    generations = tmp_path / "generations.jsonl"
    observations.write_text('{"ok": true}\n', encoding="utf-8")
    generations.write_text('{"generated_text": "x"}\n', encoding="utf-8")
    record = build_model_provenance(
        config=CONFIG,
        project_root=project,
        control_dir=controls,
        model_observations_path=observations,
        generations_path=generations,
        chat_template_sha256="a" * 64,
    )
    path = tmp_path / "model_provenance.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return project, controls, observations, generations, path


def test_model_provenance_rejects_output_or_code_drift(tmp_path: Path) -> None:
    project, controls, observations, generations, path = _model_fixture(tmp_path)
    require_model_provenance(
        path,
        config=CONFIG,
        project_root=project,
        control_dir=controls,
        model_observations_path=observations,
        generations_path=generations,
    )
    generations.write_text('{"generated_text": "changed"}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed between phases"):
        require_model_provenance(
            path,
            config=CONFIG,
            project_root=project,
            control_dir=controls,
            model_observations_path=observations,
            generations_path=generations,
        )


def test_model_provenance_allows_only_reporting_drift_for_finalize(
    tmp_path: Path,
) -> None:
    project, controls, observations, generations, path = _model_fixture(tmp_path)
    (project / "src" / "ea_probe_validity" / "instrument.py").write_text(
        "FROZEN = 2\n", encoding="utf-8"
    )
    (project / "PROTOCOL_AMENDMENTS.md").write_text(
        "# Amendments\n\nAudit reporting changed.\n", encoding="utf-8"
    )
    require_model_provenance(
        path,
        config=CONFIG,
        project_root=project,
        control_dir=controls,
        model_observations_path=observations,
        generations_path=generations,
        allow_reporting_drift=True,
    )
    generations.write_text('{"generated_text": "changed"}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed between phases"):
        require_model_provenance(
            path,
            config=CONFIG,
            project_root=project,
            control_dir=controls,
            model_observations_path=observations,
            generations_path=generations,
            allow_reporting_drift=True,
        )

    project, controls, observations, generations, path = _model_fixture(
        tmp_path / "preflight"
    )
    (controls / "jlens_token_preflight.json").write_text(
        '{"status": "changed"}\n', encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="changed between phases"):
        require_model_provenance(
            path,
            config=CONFIG,
            project_root=project,
            control_dir=controls,
            model_observations_path=observations,
            generations_path=generations,
        )

    project, controls, observations, generations, path = _model_fixture(
        tmp_path / "protocol"
    )
    (project / "PROTOCOL_AMENDMENTS.md").write_text(
        "# Amendments\n\nChanged after calibration.\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="changed between phases"):
        require_model_provenance(
            path,
            config=CONFIG,
            project_root=project,
            control_dir=controls,
            model_observations_path=observations,
            generations_path=generations,
        )

    project, controls, observations, generations, path = _model_fixture(
        tmp_path / "second"
    )
    (project / "src" / "ea_probe_validity" / "instrument.py").write_text(
        "FROZEN = 2\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="changed between phases"):
        require_model_provenance(
            path,
            config=CONFIG,
            project_root=project,
            control_dir=controls,
            model_observations_path=observations,
            generations_path=generations,
        )


def test_judge_provenance_rejects_cached_result_drift(tmp_path: Path) -> None:
    files = {
        "requests.jsonl": tmp_path / "requests.jsonl",
        "parsed.json": tmp_path / "parsed.json",
    }
    for name, path in files.items():
        path.write_text(name + "\n", encoding="utf-8")
    record = build_judge_provenance(
        model_provenance_sha256="a" * 64,
        judge_model="gpt-5-mini-2025-08-07",
        files=files,
    )
    provenance = tmp_path / "judge_provenance.json"
    provenance.write_text(json.dumps(record), encoding="utf-8")
    require_judge_provenance(
        provenance,
        model_provenance_sha256="a" * 64,
        judge_model="gpt-5-mini-2025-08-07",
        files=files,
    )
    files["parsed.json"].write_text("changed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed between phases"):
        require_judge_provenance(
            provenance,
            model_provenance_sha256="a" * 64,
            judge_model="gpt-5-mini-2025-08-07",
            files=files,
        )


def test_judge_provenance_finalize_allows_only_derived_audit_key_drift(
    tmp_path: Path,
) -> None:
    files = {
        "requests.jsonl": tmp_path / "requests.jsonl",
        "parsed.json": tmp_path / "parsed.json",
        "human_audit_100_key.json": tmp_path / "human_audit_100_key.json",
    }
    for name, path in files.items():
        path.write_text(name + "\n", encoding="utf-8")
    record = build_judge_provenance(
        model_provenance_sha256="a" * 64,
        judge_model="gpt-5-mini-2025-08-07",
        files=files,
    )
    provenance = tmp_path / "judge_provenance.json"
    provenance.write_text(json.dumps(record), encoding="utf-8")
    files["human_audit_100_key.json"].write_text("new balanced key\n", encoding="utf-8")
    require_judge_provenance(
        provenance,
        model_provenance_sha256="a" * 64,
        judge_model="gpt-5-mini-2025-08-07",
        files=files,
        allow_audit_key_drift=True,
    )
    files["parsed.json"].write_text("changed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed between phases"):
        require_judge_provenance(
            provenance,
            model_provenance_sha256="a" * 64,
            judge_model="gpt-5-mini-2025-08-07",
            files=files,
            allow_audit_key_drift=True,
        )
