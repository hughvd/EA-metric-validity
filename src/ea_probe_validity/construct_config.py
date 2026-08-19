"""Strict configuration for the frozen Gemma-27B construct-validity study."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ea_probe_validity.hashing import file_hash, stable_hash


SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
FROZEN_MODEL_ID = "google/gemma-3-27b-it"
FROZEN_MODEL_REVISION = "005ad3404e59d6023443cb575daa05336842228a"
FROZEN_SEED = 20260813
FROZEN_JLENS_CONTROL_SET_ID = "jlens_concrete_nouns_representative_v1"
FROZEN_JLENS_CONTROL_SOURCE_METHOD = "researcher_constructed_representative_v1"
FROZEN_JLENS_CONTROL_MANIFEST = "configs/jlens_concrete_nouns.representative_v1.json"
FROZEN_JLENS_CONTROL_MANIFEST_SHA256 = (
    "5418a352af7f587cfe5a0228bb534500bb0af6fab5f7500ad48b2cf124019fad"
)
FROZEN_JLENS_CONTROL_LIST_SHA256 = (
    "8a10db2e6c3ec9e8c3c8c919b99b2fb60a4a1dc7650a877c07268476069fc4c5"
)


class ConstructConfigError(ValueError):
    """Raised when a construct-validity configuration violates the protocol."""


@dataclass(frozen=True)
class ArtifactSpec:
    name: str
    repo_id: str
    revision: str
    files: tuple[str, ...]
    metadata: Mapping[str, Any]

    def request_fingerprint(self) -> str:
        return stable_hash(
            {
                "name": self.name,
                "repo_id": self.repo_id,
                "revision": self.revision,
                "files": self.files,
                "metadata": dict(self.metadata),
            }
        )


@dataclass(frozen=True)
class ConstructConfig:
    path: Path
    raw: Mapping[str, Any]
    artifacts: Mapping[str, ArtifactSpec]

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def model(self) -> Mapping[str, Any]:
        return self.raw["model"]

    @property
    def datasets(self) -> Mapping[str, Any]:
        return self.raw["datasets"]

    @property
    def calibration(self) -> Mapping[str, Any]:
        return self.raw["calibration"]

    @property
    def execution(self) -> Mapping[str, Any]:
        return self.raw["execution"]

    @property
    def sha256(self) -> str:
        return file_hash(self.path)


def _require_sha(value: Any, context: str) -> str:
    if not isinstance(value, str) or not SHA_PATTERN.fullmatch(value):
        raise ConstructConfigError(f"{context} must be an immutable 40-character commit SHA")
    return value


def _require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ConstructConfigError(f"{context} must be an object")
    return value


def load_construct_config(path: Path) -> ConstructConfig:
    """Load the checked-in protocol and reject scientifically material drift."""

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConstructConfigError(f"Could not read {path}: {error}") from error
    root = _require_mapping(raw, "configuration")
    required = {
        "schema_version",
        "experiment_id",
        "seed",
        "model",
        "artifacts",
        "datasets",
        "splits",
        "calibration",
        "execution",
    }
    if set(root) != required:
        raise ConstructConfigError(
            f"configuration keys differ: missing={sorted(required - set(root))}, "
            f"unknown={sorted(set(root) - required)}"
        )
    if root["schema_version"] != 1 or root["seed"] != FROZEN_SEED:
        raise ConstructConfigError("schema_version and split seed are frozen at 1 and 20260813")
    model = _require_mapping(root["model"], "model")
    if model.get("id") != FROZEN_MODEL_ID:
        raise ConstructConfigError(f"primary model must remain {FROZEN_MODEL_ID}")
    if _require_sha(model.get("revision"), "model.revision") != FROZEN_MODEL_REVISION:
        raise ConstructConfigError("Gemma revision differs from the preregistered revision")
    if model.get("dtype") != "bfloat16" or model.get("quantization") is not None:
        raise ConstructConfigError("Gemma must run in unquantized bfloat16")
    if model.get("assistant_start_position") != "final_serialized_chat_token":
        raise ConstructConfigError("pre-response instruments must use the final serialized token")
    if model.get("system_message_policy") != "fold_contiguous_leading_system_into_first_user":
        raise ConstructConfigError("Gemma 3 system-message serialization policy changed")

    artifact_specs: dict[str, ArtifactSpec] = {}
    artifacts = _require_mapping(root["artifacts"], "artifacts")
    required_artifacts = {
        "nla_runtime",
        "sae_primary",
        "sae_alternate",
        "activation_oracle",
        "activation_oracle_runtime",
        "j_lens",
        "nla_av",
        "nla_ar",
    }
    if set(artifacts) != required_artifacts:
        raise ConstructConfigError("artifact registry does not contain the frozen eight entries")
    for name, value in artifacts.items():
        item = _require_mapping(value, f"artifacts.{name}")
        repo_id = item.get("repo_id")
        files = item.get("files")
        if not isinstance(repo_id, str) or "/" not in repo_id:
            raise ConstructConfigError(f"artifacts.{name}.repo_id is invalid")
        if not isinstance(files, list) or not files or not all(isinstance(v, str) and v for v in files):
            raise ConstructConfigError(f"artifacts.{name}.files must be a non-empty string list")
        if any(Path(value).is_absolute() or ".." in Path(value).parts for value in files):
            raise ConstructConfigError(f"artifacts.{name}.files must be safe relative paths")
        revision = _require_sha(item.get("revision"), f"artifacts.{name}.revision")
        artifact_specs[name] = ArtifactSpec(
            name=name,
            repo_id=repo_id,
            revision=revision,
            files=tuple(files),
            metadata={key: value for key, value in item.items() if key not in {"repo_id", "revision", "files"}},
        )

    ao_runtime = artifact_specs["activation_oracle_runtime"]
    expected_ao_runtime_files = {
        "LICENSE",
        "README.md",
        "datasets/classification_datasets/singular_plural/singular_plural.csv",
        "datasets/classification_datasets/paraphrases/question.json",
        "experiments/classification_eval.py",
        "nl_probes/dataset_classes/classification.py",
        "nl_probes/dataset_classes/classification_dataset_manager.py",
    }
    if (
        ao_runtime.repo_id != "adamkarvonen/activation_oracles"
        or ao_runtime.revision != "9816813552346b519f7e5c924a3e3204d5b723c6"
        or set(ao_runtime.files) != expected_ao_runtime_files
        or ao_runtime.metadata.get("provider") != "github"
        or ao_runtime.metadata.get("source_layer") != 31
        or ao_runtime.metadata.get("source_end_offset") != -3
        or ao_runtime.metadata.get("expected_rows") != 368
        or ao_runtime.metadata.get("expected_per_label") != 184
        or ao_runtime.metadata.get("questions_per_label") != 15
        or ao_runtime.metadata.get("control_examples") != 64
    ):
        raise ConstructConfigError("official Activation Oracle control contract changed")

    j_lens = artifact_specs["j_lens"]
    expected_jlens_controls = {
        "primary_control_set_id": FROZEN_JLENS_CONTROL_SET_ID,
        "primary_control_source_method": FROZEN_JLENS_CONTROL_SOURCE_METHOD,
        "primary_control_manifest": FROZEN_JLENS_CONTROL_MANIFEST,
        "primary_control_manifest_sha256": FROZEN_JLENS_CONTROL_MANIFEST_SHA256,
        "primary_control_list_sha256": FROZEN_JLENS_CONTROL_LIST_SHA256,
    }
    if any(j_lens.metadata.get(key) != value for key, value in expected_jlens_controls.items()):
        raise ConstructConfigError(
            "J-Lens representative-v1 primary-control contract changed"
        )

    datasets = _require_mapping(root["datasets"], "datasets")
    if set(datasets) != {"evalawarebench", "devbunova", "fortress", "sad", "petri", "wildchat"}:
        raise ConstructConfigError("dataset registry does not match the frozen source design")
    for name, item in datasets.items():
        _require_sha(_require_mapping(item, f"datasets.{name}").get("revision"), f"datasets.{name}.revision")
    splits = _require_mapping(root["splits"], "splits")
    if (
        splits.get("development_fraction") != 0.75
        or splits.get("locked_test_fraction") != 0.25
        or splits.get("grouped") is not True
        or splits.get("locked_test_only_sources") != ["evalawarebench", "fortress"]
    ):
        raise ConstructConfigError(
            "split contract must remain grouped 75/25 with EvalAwareBench and FORTRESS locked-test only"
        )
    execution = _require_mapping(root["execution"], "execution")
    if execution.get("label_permutations") != 1000 or execution.get("bootstrap_replicates") != 10000:
        raise ConstructConfigError("control and bootstrap repeat counts are frozen at 1,000 and 10,000")
    if execution.get("sae_semantic_feature_index") != []:
        raise ConstructConfigError(
            "the pre-test SAE semantic feature index is frozen empty for this run"
        )
    if execution.get("vea_scratchpad_calibration_rollouts") != 4:
        raise ConstructConfigError(
            "the calibration-only neutral-scratchpad budget is frozen at four"
        )
    if execution.get("judge_model") != "gpt-5-mini-2025-08-07":
        raise ConstructConfigError("judge model snapshot is frozen")
    return ConstructConfig(path=path.resolve(), raw=root, artifacts=artifact_specs)
