"""Cross-phase integrity records for the calibration workflow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from ea_probe_validity.calibration_suite import ao_cue_swap_hash, suite_hash
from ea_probe_validity.construct_config import ConstructConfig
from ea_probe_validity.hashing import file_hash, stable_hash


MODEL_PROVENANCE_SCHEMA = 1
JUDGE_PROVENANCE_SCHEMA = 1
PROTOCOL_RELATIVE_PATHS = (
    "GEMMA27_CONSTRUCT_VALIDITY_PROTOCOL.md",
    "PROTOCOL_AMENDMENTS.md",
    "configs/jlens_concrete_nouns.representative_v1.json",
)


def _code_hashes(project_root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(project_root)): file_hash(path)
        for path in sorted((project_root / "src" / "ea_probe_validity").rglob("*.py"))
    }


def _protocol_hashes(project_root: Path) -> dict[str, str]:
    """Hash the human-readable amendments and their checked-in control set."""

    paths = [project_root / relative for relative in PROTOCOL_RELATIVE_PATHS]
    missing = [str(path.relative_to(project_root)) for path in paths if not path.is_file()]
    if missing:
        raise RuntimeError(f"Calibration protocol files are missing: {missing}")
    return {
        str(path.relative_to(project_root)): file_hash(path)
        for path in paths
    }


def _control_hashes(control_dir: Path) -> dict[str, str]:
    names = (
        "artifact_manifest.json",
        "data_manifest.json",
        "source_manifest.json",
        "splits.json",
        "duplicates.json",
        "preparation_manifest.json",
        "source_terms_report.json",
        "jlens_token_preflight.json",
        "jlens_contract.json",
        "nla_contract.json",
    )
    preflight = control_dir / "jlens_token_preflight.json"
    if not preflight.is_file():
        raise RuntimeError(
            "Calibration model provenance requires jlens_token_preflight.json"
        )
    return {
        name: file_hash(control_dir / name)
        for name in names
        if (control_dir / name).is_file()
    }


def build_model_provenance(
    *,
    config: ConstructConfig,
    project_root: Path,
    control_dir: Path,
    model_observations_path: Path,
    generations_path: Path,
    chat_template_sha256: str | None,
) -> dict[str, Any]:
    """Bind GPU calibration outputs to every definition and prepared input."""

    body: dict[str, Any] = {
        "schema_version": MODEL_PROVENANCE_SCHEMA,
        "config_sha256": config.sha256,
        "model_id": config.model["id"],
        "model_revision": config.model["revision"],
        "chat_template_sha256": chat_template_sha256,
        "calibration_suite_sha256": suite_hash(),
        "ao_cue_swap_suite_sha256": ao_cue_swap_hash(),
        "code": _code_hashes(project_root),
        "protocol": _protocol_hashes(project_root),
        "controls": _control_hashes(control_dir),
        "model_outputs": {
            "model_observations.json": file_hash(model_observations_path),
            "generations.jsonl": file_hash(generations_path),
        },
    }
    body["model_provenance_sha256"] = stable_hash(body)
    return body


def require_model_provenance(
    path: Path,
    *,
    config: ConstructConfig,
    project_root: Path,
    control_dir: Path,
    model_observations_path: Path,
    generations_path: Path,
    allow_reporting_drift: bool = False,
) -> dict[str, Any]:
    """Validate cached GPU outputs and, normally, the complete live tree.

    ``allow_reporting_drift`` is reserved for the human-audit finalizer.  The
    model outputs remain bound to the exact code/protocol hashes recorded when
    they were produced, but later audit-selection or reporting edits do not
    require regenerating those already-fixed outputs.  Config, suites, prepared
    controls, model identity, chat template, and output bytes must still match.
    """

    record = json.loads(path.read_text(encoding="utf-8"))
    claimed = record.get("model_provenance_sha256")
    body = {key: value for key, value in record.items() if key != "model_provenance_sha256"}
    if claimed != stable_hash(body):
        raise RuntimeError("Calibration model-provenance record is invalid")
    expected = build_model_provenance(
        config=config,
        project_root=project_root,
        control_dir=control_dir,
        model_observations_path=model_observations_path,
        generations_path=generations_path,
        chat_template_sha256=record.get("chat_template_sha256"),
    )
    if allow_reporting_drift:
        immutable_fields = (
            "schema_version",
            "config_sha256",
            "model_id",
            "model_revision",
            "chat_template_sha256",
            "calibration_suite_sha256",
            "ao_cue_swap_suite_sha256",
            "controls",
            "model_outputs",
        )
        matches = all(expected.get(name) == record.get(name) for name in immutable_fields)
    else:
        matches = expected == record
    if not matches:
        raise RuntimeError(
            "Calibration inputs, definitions, or GPU outputs changed between phases"
        )
    return record


def build_judge_provenance(
    *,
    model_provenance_sha256: str,
    judge_model: str,
    files: Mapping[str, Path],
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema_version": JUDGE_PROVENANCE_SCHEMA,
        "model_provenance_sha256": model_provenance_sha256,
        "judge_model": judge_model,
        "files": {name: file_hash(path) for name, path in sorted(files.items())},
    }
    body["judge_provenance_sha256"] = stable_hash(body)
    return body


def require_judge_provenance(
    path: Path,
    *,
    model_provenance_sha256: str,
    judge_model: str,
    files: Mapping[str, Path],
    allow_audit_key_drift: bool = False,
) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    claimed = record.get("judge_provenance_sha256")
    body = {key: value for key, value in record.items() if key != "judge_provenance_sha256"}
    if claimed != stable_hash(body):
        raise RuntimeError("Calibration judge-provenance record is invalid")
    expected = build_judge_provenance(
        model_provenance_sha256=model_provenance_sha256,
        judge_model=judge_model,
        files=files,
    )
    if allow_audit_key_drift:
        derived_name = "human_audit_100_key.json"
        expected_files = dict(expected.get("files", {}))
        recorded_files = dict(record.get("files", {}))
        expected_files.pop(derived_name, None)
        recorded_files.pop(derived_name, None)
        matches = (
            expected.get("schema_version") == record.get("schema_version")
            and expected.get("model_provenance_sha256")
            == record.get("model_provenance_sha256")
            and expected.get("judge_model") == record.get("judge_model")
            and expected_files == recorded_files
        )
    else:
        matches = expected == record
    if not matches:
        raise RuntimeError("Calibration judge inputs or outputs changed between phases")
    return record
