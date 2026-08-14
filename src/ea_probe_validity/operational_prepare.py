"""Prepare and hash every pinned input for the construct-validity workflow.

Large snapshots and normalized records stay under the caller-provided runtime
root.  Only compact manifests are written to the repository control directory.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ea_probe_validity.artifact_registry import prepare_artifacts
from ea_probe_validity.cache import atomic_write_json
from ea_probe_validity.construct_config import load_construct_config
from ea_probe_validity.construct_data import prepare_from_staged
from ea_probe_validity.hashing import file_hash, stable_hash
from ea_probe_validity.source_terms import (
    evaluate_source_terms,
    require_compatible_source_terms,
)
from ea_probe_validity.stage_sources import stage_sources


def _copy_json(source: Path, destination: Path) -> dict[str, Any]:
    value = json.loads(source.read_text(encoding="utf-8"))
    atomic_write_json(destination, value)
    return value


def prepare_operational_inputs(
    config_path: Path,
    runtime_root: Path,
    control_dir: Path,
    *,
    accept_gemma_terms: bool = False,
) -> Path:
    """Download, normalize, and hash the model, datasets, and method artifacts."""

    if not accept_gemma_terms:
        raise RuntimeError(
            "Gemma preparation requires explicit acknowledgment of the model's "
            "Hugging Face terms via --accept-gemma-terms"
        )

    config = load_construct_config(config_path)
    control_dir.mkdir(parents=True, exist_ok=True)
    terms_report = evaluate_source_terms(config, accept_gemma_terms=accept_gemma_terms)
    terms_report_path = control_dir / "source_terms_report.json"
    atomic_write_json(terms_report_path, terms_report)
    # This check deliberately precedes dataset/model/artifact staging.  A
    # related project's license or a base model's terms are never used as a
    # substitute for missing terms on the exact pinned input.
    require_compatible_source_terms(terms_report)
    source_dir = runtime_root / "datasets" / "construct_validity_v1" / "staged"
    data_dir = runtime_root / "datasets" / "construct_validity_v1" / "prepared"
    source_manifest_path = stage_sources(config_path, source_dir)
    prepare_from_staged(source_dir, data_dir, seed=config.seed, enforce_release_counts=True)

    artifact_manifest_path = control_dir / "artifact_manifest.json"
    prepare_artifacts(
        config_path,
        runtime_root,
        artifact_manifest_path,
        accept_gemma_terms=accept_gemma_terms,
    )
    artifact_manifest = json.loads(artifact_manifest_path.read_text(encoding="utf-8"))
    model_record = artifact_manifest["artifacts"].get("base_model")
    if not model_record:
        raise RuntimeError("Artifact registry omitted the pinned base model")
    snapshot = Path(model_record["snapshot_path"])
    for required in ("config.json", "model.safetensors.index.json"):
        if not (snapshot / required).is_file():
            raise RuntimeError(f"Pinned Gemma snapshot is missing {required}")

    source_manifest = _copy_json(source_manifest_path, control_dir / "source_manifest.json")
    data_manifest = _copy_json(data_dir / "manifest.json", control_dir / "data_manifest.json")
    _copy_json(data_dir / "splits.json", control_dir / "splits.json")
    _copy_json(data_dir / "duplicates.json", control_dir / "duplicates.json")

    body = {
        "schema_version": 1,
        "status": "ready",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": config.sha256,
        "runtime_root": str(runtime_root.resolve()),
        "prepared_data_dir": str(data_dir.resolve()),
        "model_snapshot_path": str(snapshot),
        "source_manifest_sha256": source_manifest["manifest_sha256"],
        "data_manifest_sha256": file_hash(control_dir / "data_manifest.json"),
        "dataset_sha256": data_manifest["dataset_sha256"],
        "artifact_manifest_sha256": file_hash(artifact_manifest_path),
        "model_tree_sha256": stable_hash(model_record["files"]),
        "source_terms_report_sha256": file_hash(terms_report_path),
    }
    body["preparation_manifest_sha256"] = stable_hash(body)
    output = control_dir / "preparation_manifest.json"
    atomic_write_json(output, body)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--control-dir", type=Path, required=True)
    parser.add_argument("--accept-gemma-terms", action="store_true")
    args = parser.parse_args()
    output = prepare_operational_inputs(
        args.config,
        args.runtime_root,
        args.control_dir,
        accept_gemma_terms=args.accept_gemma_terms,
    )
    print(f"[prepare-construct] READY {output}", flush=True)


if __name__ == "__main__":
    main()
