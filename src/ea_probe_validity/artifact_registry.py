"""Pinned artifact preparation and compatibility verification.

Large files are written only to the caller-provided runtime root (normally
netscratch).  The compact manifest is safe to copy into the repository.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping

from ea_probe_validity.cache import atomic_write_json
from ea_probe_validity.construct_config import ConstructConfig, load_construct_config
from ea_probe_validity.hashing import file_hash, stable_hash
from ea_probe_validity.source_terms import (
    evaluate_source_terms,
    require_compatible_source_terms,
)


ArtifactValidationMode = Literal["full", "size"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_tree(root: Path) -> dict[str, dict[str, Any]]:
    return {
        str(path.relative_to(root)): {"sha256": file_hash(path), "bytes": path.stat().st_size}
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }


def _validate_small_configs(config: ConstructConfig, paths: dict[str, Path]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    primary = config.artifacts["sae_primary"]
    sae_config = json.loads((paths["sae_primary"] / primary.files[0]).read_text())
    checks["sae_primary"] = {
        "model": sae_config.get("model_name") == config.model["id"],
        "hook": sae_config.get("hf_hook_point_in") == "model.layers.40.output",
        "architecture": sae_config.get("architecture") == "jump_relu",
        "width": sae_config.get("width") == 65536,
        "l0": sae_config.get("l0") == 60,
    }
    alternate = config.artifacts["sae_alternate"]
    alternate_config = json.loads((paths["sae_alternate"] / alternate.files[0]).read_text())
    checks["sae_alternate"] = {
        "model": alternate_config.get("model_name") == config.model["id"],
        "hook": alternate_config.get("hf_hook_point_in") == "model.layers.40.output",
        "width": alternate_config.get("width") == 65536,
        "l0": alternate_config.get("l0") == 20,
    }
    oracle = config.artifacts["activation_oracle"]
    oracle_config = json.loads((paths["activation_oracle"] / "ao_config.json").read_text())
    checks["activation_oracle"] = {
        "model": oracle_config.get("model_name") == config.model["id"],
        "source_layers": oracle_config.get("act_layer_combinations") == [[15], [31], [46]],
        "injection_layer": oracle_config.get("hook_onto_layer") == 1,
        "lora": bool(oracle_config.get("use_lora")),
    }
    from ea_probe_validity.instruments.ao import load_official_singular_plural_controls

    ao_examples, ao_questions = load_official_singular_plural_controls(
        paths["activation_oracle_runtime"]
    )
    label_counts = {
        label: sum(example.label == label for example in ao_examples)
        for label in ("single", "multiple")
    }
    checks["activation_oracle_runtime"] = {
        "dataset_rows": len(ao_examples) == 368,
        "label_counts": all(label_counts[label] == 184 for label in label_counts),
        "question_banks": all(len(ao_questions[label]) == 15 for label in label_counts),
        "license_present": (paths["activation_oracle_runtime"] / "LICENSE").is_file(),
    }
    failures = [f"{artifact}.{name}" for artifact, values in checks.items() for name, passed in values.items() if not passed]
    if failures:
        raise RuntimeError(f"Artifact compatibility checks failed: {', '.join(failures)}")
    return checks


def prepare_artifacts(
    config_path: Path,
    runtime_root: Path,
    manifest_path: Path,
    *,
    accept_gemma_terms: bool = False,
    accept_unverified_source_terms: bool = False,
) -> Path:
    """Download exact snapshots and record every selected file hash."""

    from huggingface_hub import snapshot_download

    config = load_construct_config(config_path)
    if not accept_gemma_terms:
        raise RuntimeError(
            "Gemma access is gated by Google's terms. Re-run only after accepting "
            "the terms on Hugging Face and pass --accept-gemma-terms."
        )
    terms_report = evaluate_source_terms(
        config,
        accept_gemma_terms=accept_gemma_terms,
        accept_unverified_source_terms=accept_unverified_source_terms,
        include_datasets=False,
    )
    require_compatible_source_terms(terms_report)
    artifact_root = runtime_root / "artifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    records: dict[str, Any] = {}

    # The target model is itself a pinned runtime artifact.  Downloading it here
    # guarantees every later job is local-only and prevents a mutable Hub alias
    # from being resolved on a compute node.
    model_root = runtime_root / "models" / "gemma-3-27b-it" / config.model["revision"]
    model_snapshot = Path(
        snapshot_download(
            repo_id=config.model["id"],
            revision=config.model["revision"],
            local_dir=model_root,
        )
    ).resolve()
    records["base_model"] = {
        "repo_id": config.model["id"],
        "revision": config.model["revision"],
        "snapshot_path": str(model_snapshot),
        "files": _hash_tree(model_snapshot),
    }
    for name, spec in config.artifacts.items():
        local_dir = artifact_root / name / spec.revision
        allow_patterns = None if spec.files == ("*",) else list(spec.files)
        if name == "nla_runtime" or spec.metadata.get("provider") == "github":
            import urllib.request

            for relative in spec.files:
                destination = local_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                url = f"https://raw.githubusercontent.com/{spec.repo_id}/{spec.revision}/{relative}"
                with urllib.request.urlopen(url, timeout=180) as response:
                    destination.write_bytes(response.read())
            snapshot = local_dir.resolve()
        else:
            snapshot = Path(
                snapshot_download(
                    repo_id=spec.repo_id,
                    revision=spec.revision,
                    local_dir=local_dir,
                    allow_patterns=allow_patterns,
                )
            ).resolve()
        for relative in spec.files:
            if relative != "*" and not (snapshot / relative).is_file():
                raise RuntimeError(f"{name} is missing pinned file {relative}")
        paths[name] = snapshot
        records[name] = {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "request_fingerprint": spec.request_fingerprint(),
            "snapshot_path": str(snapshot),
            "files": _hash_tree(snapshot),
        }
    checks = _validate_small_configs(config, paths)
    manifest = {
        "schema_version": 1,
        "status": "ready",
        "created_at_utc": _utc_now(),
        "config_sha256": config.sha256,
        "gemma_terms_acknowledged": True,
        "source_terms_status": terms_report["status"],
        "unverified_terms_acceptance": terms_report["unverified_terms_acceptance"],
        "source_terms_report_sha256": terms_report["report_sha256"],
        "source_terms_report": terms_report,
        "artifacts": records,
        "compatibility_checks": checks,
    }
    manifest["manifest_sha256"] = stable_hash(manifest)
    atomic_write_json(manifest_path, manifest)
    return manifest_path


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_manifest_structure(
    manifest: Any, config: ConstructConfig
) -> Mapping[str, Mapping[str, Any]]:
    """Validate the signed registry contract without reading artifact contents."""

    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise RuntimeError("Artifact manifest has an unsupported structure")
    if manifest.get("status") != "ready" or manifest.get("config_sha256") != config.sha256:
        raise RuntimeError("Artifact manifest is not ready for this exact experiment config")
    claimed_hash = manifest.get("manifest_sha256")
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if not _is_sha256(claimed_hash) or claimed_hash != stable_hash(body):
        raise RuntimeError("Artifact manifest content hash is invalid")

    records = manifest.get("artifacts")
    expected_names = {"base_model", *config.artifacts}
    if not isinstance(records, dict) or set(records) != expected_names:
        observed = set(records) if isinstance(records, dict) else set()
        raise RuntimeError(
            "Artifact manifest registry differs from the frozen config: "
            f"missing={sorted(expected_names - observed)}, "
            f"unknown={sorted(observed - expected_names)}"
        )
    for name, value in records.items():
        if not isinstance(value, dict):
            raise RuntimeError(f"Artifact manifest record is invalid: {name}")
        if name == "base_model":
            expected_repo = str(config.model["id"])
            expected_revision = str(config.model["revision"])
        else:
            spec = config.artifacts[name]
            expected_repo = spec.repo_id
            expected_revision = spec.revision
            if value.get("request_fingerprint") != spec.request_fingerprint():
                raise RuntimeError(f"Artifact request fingerprint changed: {name}")
        if (
            value.get("repo_id") != expected_repo
            or value.get("revision") != expected_revision
        ):
            raise RuntimeError(f"Artifact identity changed: {name}")
        snapshot = value.get("snapshot_path")
        files = value.get("files")
        if (
            not isinstance(snapshot, str)
            or not snapshot
            or not Path(snapshot).is_absolute()
            or not isinstance(files, dict)
            or not files
        ):
            raise RuntimeError(f"Artifact path/file inventory is invalid: {name}")
        if name != "base_model" and config.artifacts[name].files != ("*",):
            missing_pins = set(config.artifacts[name].files).difference(files)
            if missing_pins:
                raise RuntimeError(
                    f"Artifact manifest omitted pinned files for {name}: "
                    + ", ".join(sorted(missing_pins))
                )
        for relative, expected in files.items():
            relative_path = Path(relative) if isinstance(relative, str) else Path()
            if (
                not isinstance(relative, str)
                or not relative
                or relative_path.is_absolute()
                or ".." in relative_path.parts
                or not isinstance(expected, dict)
                or not _is_sha256(expected.get("sha256"))
                or not isinstance(expected.get("bytes"), int)
                or isinstance(expected.get("bytes"), bool)
                or expected["bytes"] < 0
            ):
                raise RuntimeError(f"Artifact file contract is invalid: {name}/{relative}")
    return records


def validate_artifact_manifest(
    path: Path,
    config: ConstructConfig,
    *,
    mode: ArtifactValidationMode = "full",
) -> dict[str, Any]:
    """Validate a prepared registry at one of two explicit integrity levels.

    ``full`` validates the signed manifest, exact frozen artifact identities,
    every declared file's existence and byte size, and recomputes every file's
    SHA-256.  ``size`` performs the same structural, identity, existence, and
    size checks but trusts the recorded content hashes.  The latter is intended
    only for dependent jobs after a full validation preflight whose approved
    frozen manifest binds this exact artifact-manifest file.
    """

    if mode not in {"full", "size"}:
        raise ValueError(f"Unknown artifact validation mode: {mode!r}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read artifact manifest {path}: {error}") from error
    records = _validate_manifest_structure(manifest, config)
    for name, record in records.items():
        root = Path(str(record["snapshot_path"]))
        if not root.is_dir() or root.is_symlink():
            raise FileNotFoundError(f"Prepared artifact is missing or unsafe: {root}")
        for relative, expected in record["files"].items():
            target = root / relative
            if (
                not target.is_file()
                or target.is_symlink()
                or target.stat().st_size != expected["bytes"]
            ):
                raise RuntimeError(f"Prepared artifact changed: {name}/{relative}")
            if mode == "full" and file_hash(target) != expected["sha256"]:
                raise RuntimeError(f"Prepared artifact changed: {name}/{relative}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--accept-gemma-terms",
        action="store_true",
        help="Confirm that the Gemma terms were accepted on Hugging Face.",
    )
    parser.add_argument(
        "--accept-unverified-source-terms",
        action="store_true",
        default=os.environ.get("EA_ACCEPT_UNVERIFIED_SOURCE_TERMS") == "1",
        help=(
            "Acknowledge that the exact pinned AO adapter remains unlicensed; "
            "this is not a license finding. Also settable with "
            "EA_ACCEPT_UNVERIFIED_SOURCE_TERMS=1."
        ),
    )
    args = parser.parse_args()
    result = prepare_artifacts(
        args.config,
        args.runtime_root,
        args.manifest,
        accept_gemma_terms=args.accept_gemma_terms,
        accept_unverified_source_terms=args.accept_unverified_source_terms,
    )
    print(f"[artifacts] READY {result}")


if __name__ == "__main__":
    main()
