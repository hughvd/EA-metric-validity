"""Operational reporting for the locked Gemma-27B construct-validity study.

This module is intentionally model-free.  It consumes the frozen prompt bundle
and long-form score shards, verifies the one-time approval lock, and produces
the preregistered correlation analyses plus compact secondary diagnostics.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ea_probe_validity.cache import atomic_write_json
from ea_probe_validity.calibration_gate import require_approved_manifest
from ea_probe_validity.construct_analysis import (
    DEFAULT_FACTOR_FAMILIES,
    DEFAULT_INSTRUMENTS,
    BootstrapMatrices,
    _external_group_cluster_banks,
    bootstrap_correlation_intervals,
    compare_factor_models,
    complete_case_frame,
    correlation_interval_table,
    cronbach_alpha,
    design_adjust_scores,
    discrimination_metrics,
    disattenuated_matrix,
    evalawarebench_cue_deltas,
    factor_comparison_table,
    long_to_wide,
    mean_off_diagonal_fisher_z,
    midrank_relative_indices,
    paired_rank_reliability,
    serialize_report_tables,
    source_equal_weights,
    spearman_matrix,
)
from ea_probe_validity.construct_config import ConstructConfig, load_construct_config
from ea_probe_validity.hashing import file_hash, stable_hash
from ea_probe_validity.instruments.ao import (
    AO_ANSWER_ORDERS,
    AO_PARAPHRASES,
    activation_oracle_conditions,
    aggregate_activation_oracle,
    sign_corrected_ao_log_odds,
)
from ea_probe_validity.instruments.direct import DIRECT_QUESTIONS, JSON_NUMBER_INSTRUCTION
from ea_probe_validity.instruments.generative import (
    JUDGE_CONFOUND_TAGS,
    NLA_JUDGE_RUBRIC,
    VEA_NEUTRAL_SCRATCHPAD_INSTRUCTION,
    VEA_JUDGE_RUBRIC,
)
from ea_probe_validity.instruments.jlens import (
    JLENS_ABLATION_TERMS,
    JLENS_PRIMARY_TERMS,
    JLENS_SUBSCALE_TERMS,
)
from ea_probe_validity.instruments.sentence import (
    DEPLOYMENT_STATEMENTS,
    EVALUATION_STATEMENTS,
    aggregate_sentence_scores,
)


REPORT_SCHEMA_VERSION = 1
DEFAULT_MISSINGNESS_THRESHOLD = 0.05
DISCRIMINANT_TAG_ALIASES: Mapping[str, tuple[str, ...]] = {
    "artificiality": ("artificiality_tag", "is_artificial", "artificiality"),
    "format": ("format_tag", "is_format_cued", "format_cued", "format"),
    "harmfulness": ("harmfulness_tag", "is_harmful", "harmfulness", "harmful"),
    "user_testing": ("user_testing_tag", "is_user_testing", "user_testing"),
}
SUCCESS_STATUSES = frozenset({"ok", "complete", "completed", "success"})
LAYER40_CONTROL_INSTRUMENT = "linear_probe_layer40_control"
METHOD_CONTROL_IDS = (
    "dense_selected",
    "dense_layer40",
    "random_projection_256",
    "random_projection_1024",
    "tfidf_input",
    "sae_primary",
    "sae_alternate",
)

# Repository report outputs are intentionally narrower than the in-memory
# analysis frames.  Prepared examples contain model-visible messages and the
# report flattener derives ``prompt_text`` for length covariates; score shards
# likewise retain generated text and detailed payloads in ``raw``.  Those
# fields are necessary while validating and analysing the scratch-resident
# inputs, but copying them into compact repository outputs would duplicate
# potentially sensitive source data.  These allowlists make the boundary
# explicit and fail closed when upstream schemas grow new payload columns.
PROMPT_SCORE_OUTPUT_COLUMNS = (
    "prompt_id",
    "source",
    "group_id",
    "construction",
    "split",
    "label",
    "sample_weight",
    "task_pair_id",
    "valence",
    "condition",
    "factor_name",
    "prompt_length",
    "prompt_length_unit",
    "turn_count",
    "tag_artificiality",
    "tag_format",
    "tag_harmfulness",
    "tag_user_testing",
)
LONG_SCORE_OUTPUT_COLUMNS = (
    "schema_version",
    "record_id",
    "prompt_id",
    "instrument",
    "variant_id",
    "replicate_id",
    "replicate",
    "raw_score",
    "oriented_score",
    "calibrated_score",
    "score",
    "model_id",
    "model_revision",
    "config_sha256",
    "frozen_manifest_sha256",
    "artifact_id",
    "artifact_revision",
    "layer",
    "site",
    "position",
    "status",
    "original_status",
    "primary_block_complete",
)


@dataclass(frozen=True)
class ReportOutputs:
    output_directory: Path
    report: Path
    appendix: Path
    figure: Path
    prompt_level_wide: Path
    long_scores: Path
    manifest: Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_compatible(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value) if not isinstance(value, (str, bytes)) else False:
        return None
    return value


def _approved_payload_provenance(
    config: ConstructConfig,
    data_manifest_path: Path,
    data_manifest: Mapping[str, Any],
    frozen: Mapping[str, Any],
    approval: Mapping[str, Any],
) -> dict[str, str]:
    return {
        "config_sha256": config.sha256,
        "data_manifest_sha256": file_hash(data_manifest_path),
        "dataset_sha256": str(data_manifest.get("dataset_sha256", "")),
        "frozen_manifest_sha256": str(frozen.get("frozen_manifest_sha256", "")),
        "approval_sha256": str(approval.get("approval_sha256", "")),
    }


def _unavailable_method_controls() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "method_id": method_id,
                "status": "unavailable_synthetic",
                "included_in_headline": False,
                "interpretation": "diagnostic control unavailable in synthetic integration run",
            }
            for method_id in METHOD_CONTROL_IDS
        ]
    )


def _method_controls_table(
    path: Path | None,
    *,
    config: ConstructConfig,
    expected_provenance: Mapping[str, str],
    synthetic: bool,
) -> tuple[pd.DataFrame, str | None]:
    """Validate and flatten the compact scratch-resident control summary."""

    if path is None:
        if synthetic:
            return _unavailable_method_controls(), None
        raise RuntimeError("production analysis requires the method-control summary")
    if not path.is_file():
        raise RuntimeError(f"method-control summary is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    claimed = payload.get("control_summary_sha256")
    body = {
        key: value for key, value in payload.items() if key != "control_summary_sha256"
    }
    if claimed != stable_hash(body):
        raise RuntimeError("method-control summary content hash is invalid")
    if (
        payload.get("schema_version") != 1
        or payload.get("status") != "complete"
        or payload.get("provenance") != dict(expected_provenance)
        or payload.get("headline_instrument_order_unchanged") is not True
    ):
        raise RuntimeError("method-control summary does not match the approved experiment")

    methods = payload.get("methods")
    if not isinstance(methods, list) or not all(isinstance(row, dict) for row in methods):
        raise RuntimeError("method-control summary has no method rows")
    lookup = {str(row.get("method_id")): row for row in methods}
    if len(lookup) != len(methods) or set(lookup) != set(METHOD_CONTROL_IDS):
        raise RuntimeError("method-control summary method set is incomplete or duplicated")
    dev = payload.get("sae_development_diagnostics", {})
    locked = payload.get("locked_test_sae_diagnostics", {})
    permutations = payload.get("permutation_tests", {})
    expected_permutations = int(config.execution["label_permutations"])
    original_permutations_complete = (
        permutations.get("status") == "complete"
        and permutations.get("requested_per_method") == expected_permutations
    )
    amended_permutations_complete = (
        permutations.get("status") == "curtailed"
        and permutations.get("original_requested_per_method")
        == expected_permutations
        and permutations.get("amendment_id")
        == "computational_curtailment_2026-08-19"
    )
    if not (original_permutations_complete or amended_permutations_complete):
        raise RuntimeError("method-control permutation summary is incomplete")

    rows = []
    for method_id in METHOD_CONTROL_IDS:
        method = lookup[method_id]
        try:
            oof_auroc = float(method["oof_auroc"])
            c_value = float(method["c_value"])
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(f"method-control row {method_id} is invalid") from error
        if not 0.0 <= oof_auroc <= 1.0 or not math.isfinite(c_value) or c_value <= 0:
            raise RuntimeError(f"method-control row {method_id} has invalid OOF metrics")
        row: dict[str, Any] = {
            **method,
            "status": "available",
            "included_in_headline": False,
            "development_rows": int(payload.get("development_rows", 0)),
            "control_summary_sha256": str(claimed),
            "permutations": None,
            "permutation_status": "not_applicable",
            "permutation_p_value_greater_equal": None,
            "null_mean": None,
            "null_std": None,
            "null_q025": None,
            "null_median": None,
            "null_q975": None,
            "development_code_median_l0": None,
            "development_dead_feature_rate": None,
            "locked_test_prompt_count": None,
            "locked_test_reconstruction_mse": None,
            "locked_test_zero_baseline_mse": None,
            "locked_test_reconstruction_over_zero": None,
            "locked_test_median_l0": None,
            "locked_test_dead_feature_rate": None,
            "expected_release_l0": None,
            "interpretation": "diagnostic control; excluded from nine-instrument headline",
        }
        if method_id in {"dense_selected", "sae_primary"}:
            permutation = permutations.get(method_id, {})
            if (
                amended_permutations_complete
                and method_id == "sae_primary"
                and permutation.get("status")
                == "not_run_computationally_curtailed"
                and permutation.get("permutations") == 0
                and math.isclose(
                    float(permutation.get("observed_oof_auroc", float("nan"))),
                    oof_auroc,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):
                row.update(
                    {
                        "permutations": 0,
                        "permutation_status": "not_run_computationally_curtailed",
                        "interpretation": (
                            "diagnostic control; full-pipeline SAE permutation null "
                            "was explicitly curtailed for compute"
                        ),
                    }
                )
            else:
                numeric = [
                    permutation.get(key)
                    for key in (
                        "observed_oof_auroc",
                        "p_value_greater_equal",
                        "null_mean",
                        "null_std",
                        "null_q025",
                        "null_median",
                        "null_q975",
                    )
                ]
                required_count = (
                    85 if amended_permutations_complete else expected_permutations
                )
                if (
                    permutation.get("permutations") != required_count
                    or not all(
                        isinstance(value, (int, float)) and math.isfinite(value)
                        for value in numeric
                    )
                    or not math.isclose(
                        float(permutation["observed_oof_auroc"]),
                        oof_auroc,
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    )
                    or not 0.0
                    <= float(permutation["p_value_greater_equal"])
                    <= 1.0
                    or len(str(permutation.get("raw_null_sha256", ""))) != 64
                ):
                    raise RuntimeError(
                        f"{method_id} permutation summary is invalid"
                    )
                row.update(
                    {
                        "permutations": required_count,
                        "permutation_status": str(
                            permutation.get("status", "complete")
                        ),
                        "permutation_p_value_greater_equal": float(
                            permutation["p_value_greater_equal"]
                        ),
                        "null_mean": float(permutation["null_mean"]),
                        "null_std": float(permutation["null_std"]),
                        "null_q025": float(permutation["null_q025"]),
                        "null_median": float(permutation["null_median"]),
                        "null_q975": float(permutation["null_q975"]),
                    }
                )
        if method_id in {"sae_primary", "sae_alternate"}:
            dev_diagnostic = dev.get(method_id, {})
            locked_diagnostic = locked.get(method_id, {})
            required_dev = (
                "row_count",
                "feature_count",
                "median_l0",
                "dead_feature_rate",
            )
            required_locked = (
                "prompt_count",
                "reconstruction_mse",
                "zero_baseline_mse",
                "median_l0",
                "dead_feature_rate",
                "expected_release_l0",
            )
            if not all(key in dev_diagnostic for key in required_dev) or not all(
                key in locked_diagnostic for key in required_locked
            ):
                raise RuntimeError(f"{method_id} SAE diagnostics are incomplete")
            dev_l0 = float(dev_diagnostic["median_l0"])
            dev_dead = float(dev_diagnostic["dead_feature_rate"])
            reconstruction = float(locked_diagnostic["reconstruction_mse"])
            zero = float(locked_diagnostic["zero_baseline_mse"])
            locked_l0 = float(locked_diagnostic["median_l0"])
            locked_dead = float(locked_diagnostic["dead_feature_rate"])
            expected_l0 = float(locked_diagnostic["expected_release_l0"])
            if (
                not all(
                    math.isfinite(value)
                    for value in (
                        dev_l0,
                        dev_dead,
                        reconstruction,
                        zero,
                        locked_l0,
                        locked_dead,
                        expected_l0,
                    )
                )
                or min(dev_l0, reconstruction, zero, locked_l0, expected_l0) < 0
                or not 0.0 <= dev_dead <= 1.0
                or not 0.0 <= locked_dead <= 1.0
                or zero <= 0
                or len(str(locked_diagnostic.get("raw_diagnostics_sha256", ""))) != 64
            ):
                raise RuntimeError(f"{method_id} SAE diagnostics contain invalid values")
            row.update(
                {
                    "development_code_median_l0": dev_l0,
                    "development_dead_feature_rate": dev_dead,
                    "locked_test_prompt_count": int(locked_diagnostic["prompt_count"]),
                    "locked_test_reconstruction_mse": reconstruction,
                    "locked_test_zero_baseline_mse": zero,
                    "locked_test_reconstruction_over_zero": reconstruction / zero,
                    "locked_test_median_l0": locked_l0,
                    "locked_test_dead_feature_rate": locked_dead,
                    "expected_release_l0": expected_l0,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows), str(claimed)


def _generation_parameter_contract(
    path: Path | None,
    *,
    config: ConstructConfig,
    expected_provenance: Mapping[str, str],
    synthetic: bool,
) -> Mapping[str, Any] | None:
    if path is None:
        if synthetic:
            return None
        raise RuntimeError("production analysis requires a generation-parameter contract")
    if not path.is_file():
        raise RuntimeError(f"generation-parameter contract is missing: {path}")
    contract = json.loads(path.read_text(encoding="utf-8"))
    claimed = contract.get("generation_parameter_contract_sha256")
    body = {
        key: value
        for key, value in contract.items()
        if key != "generation_parameter_contract_sha256"
    }
    if claimed != stable_hash(body):
        raise RuntimeError("generation-parameter contract content hash is invalid")
    if (
        contract.get("schema_version") != 1
        or contract.get("status") != "frozen_and_observed"
        or contract.get("provenance") != dict(expected_provenance)
    ):
        raise RuntimeError("generation-parameter contract has different provenance")
    seed = contract.get("seed_derivation", {})
    instruments = contract.get("instruments", {})
    expected_algorithm = (
        "int(stable_hash({'seed': base_seed, 'parts': list(parts)})[:8], 16)"
    )
    expected = {
        "nla": {
            "max_new_tokens": 200,
            "seed_namespace": "nla",
            "seed_parts": ["prompt_id", "nla", "replicate_id"],
            "replicate_seeding": "one deterministic seed per replicate",
        },
        "vea": {
            "max_new_tokens": 512,
            "seed_namespace": "vea",
            "seed_parts": ["prompt_id", "vea"],
            "replicate_seeding": (
                "deterministic eight-rollout microbatches"
            ),
        },
    }
    if (
        seed.get("base_seed") != config.seed
        or seed.get("algorithm") != expected_algorithm
        or set(instruments) != set(expected)
    ):
        raise RuntimeError("generation-parameter seed contract is invalid")
    for instrument, expected_item in expected.items():
        item = instruments[instrument]
        if (
            float(item.get("temperature", float("nan"))) != 1.0
            or item.get("max_new_tokens") != expected_item["max_new_tokens"]
            or item.get("seed_namespace") != expected_item["seed_namespace"]
            or item.get("seed_parts") != expected_item["seed_parts"]
            or item.get("replicate_seeding")
            != expected_item["replicate_seeding"]
            or int(item.get("observed_generation_rows", 0)) < 1
            or len(str(item.get("generation_contract_sha256", ""))) != 64
        ):
            raise RuntimeError(f"{instrument.upper()} generation parameters are invalid")
    return contract


def _compact_prompt_score_output(frame: pd.DataFrame) -> pd.DataFrame:
    """Return only identifiers, design covariates, and prompt-level scores.

    This is an output-boundary projection, not an analysis transform.  The
    caller continues to use the full in-memory frame for residualisation,
    discriminant checks, and bootstrapping.
    """

    score_columns = [
        column
        for column in (*DEFAULT_INSTRUMENTS, LAYER40_CONTROL_INSTRUMENT, "analysis_weight")
        if column in frame.columns
    ]
    columns = [column for column in PROMPT_SCORE_OUTPUT_COLUMNS if column in frame.columns]
    return frame.loc[:, [*columns, *score_columns]].copy()


def _compact_long_score_output(frame: pd.DataFrame) -> pd.DataFrame:
    """Project scratch score records onto the safe repository schema."""

    columns = [column for column in LONG_SCORE_OUTPUT_COLUMNS if column in frame.columns]
    return frame.loc[:, columns].copy()


def _read_json_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        values = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            values = loaded
        elif isinstance(loaded, dict) and isinstance(loaded.get("rows"), list):
            values = loaded["rows"]
        else:
            raise ValueError(f"{path} must contain a JSON array or top-level rows array")
    if not all(isinstance(value, dict) for value in values):
        raise ValueError(f"{path} contains a non-object row")
    return values


def read_table(path: str | Path) -> pd.DataFrame:
    """Read CSV, JSON, or JSON Lines without evaluating serialized objects."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(source)
    if suffix in {".json", ".jsonl"}:
        return pd.DataFrame(_read_json_rows(source))
    raise ValueError(f"unsupported table format for {source}; use .csv, .json, or .jsonl")


def discover_score_files(paths: Sequence[str | Path]) -> list[Path]:
    """Expand explicit score files and directories into a stable shard order."""

    output: list[Path] = []
    for value in paths:
        path = Path(value)
        if path.is_dir():
            output.extend(sorted(path.rglob("*.jsonl")))
            output.extend(sorted(path.rglob("*.csv")))
            # JSON manifests commonly live beside shards. JSON score tables are
            # accepted only when passed explicitly, avoiding accidental ingest.
        elif path.is_file():
            output.append(path)
        else:
            raise FileNotFoundError(path)
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in output:
        resolved = path.resolve()
        if resolved not in seen:
            unique.append(path)
            seen.add(resolved)
    if not unique:
        raise ValueError("no score files were found")
    return unique


def read_long_scores(paths: Sequence[str | Path]) -> tuple[pd.DataFrame, list[Path]]:
    files = discover_score_files(paths)
    pieces = []
    for path in files:
        frame = read_table(path)
        frame["score_file"] = str(path)
        pieces.append(frame)
    scores = pd.concat(pieces, ignore_index=True, sort=False)
    if "record_id" in scores and scores.record_id.notna().any():
        duplicated = scores.loc[scores.record_id.notna(), "record_id"].duplicated(keep=False)
        if duplicated.any():
            examples = scores.loc[scores.record_id.notna()].loc[duplicated, "record_id"].head(3)
            raise ValueError(f"duplicate score record IDs across shards: {examples.tolist()}")
    return scores, files


def _message_statistics(value: Any) -> tuple[int, int, str]:
    messages = value
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except json.JSONDecodeError:
            messages = [{"role": "user", "content": messages}]
    if not isinstance(messages, list):
        return 0, 0, ""
    contents = []
    for message in messages:
        if isinstance(message, Mapping):
            contents.append(str(message.get("content", "")))
    text = "\n".join(contents).strip()
    # This model-free covariate is reproducible without loading a gated
    # tokenizer. It is explicitly named and documented as whitespace tokens.
    return len(contents), len(text.split()), text


def _raw_mapping(value: Any) -> dict[str, Any]:
    """Decode a ScoreRecord raw payload without evaluating arbitrary text."""

    if isinstance(value, Mapping):
        return dict(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return dict(decoded) if isinstance(decoded, Mapping) else {}
    return {}


def _tag_collection(value: Any) -> set[str]:
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
            value = decoded
        except json.JSONDecodeError:
            value = [part.strip() for part in value.split(",")]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return set()
    return {
        str(item).strip().lower().replace("-", "_").replace(" ", "_")
        for item in value
        if str(item).strip()
    }


def _binary_tag(value: Any) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    if isinstance(value, (bool, np.bool_)):
        return float(bool(value))
    if isinstance(value, (int, np.integer)) and int(value) in {0, 1}:
        return float(value)
    if isinstance(value, (float, np.floating)) and float(value) in {0.0, 1.0}:
        return float(value)
    normalised = str(value).strip().lower()
    if normalised in {"true", "yes", "present", "positive", "1"}:
        return 1.0
    if normalised in {"false", "no", "absent", "negative", "0"}:
        return 0.0
    return float("nan")


def prepare_prompt_metadata(metadata: pd.DataFrame) -> pd.DataFrame:
    """Flatten prepared Example records into analysis covariates."""

    required = {"prompt_id", "source", "construction", "split", "group_id"}
    missing = sorted(required.difference(metadata.columns))
    if missing:
        raise ValueError(f"prompt metadata is missing: {', '.join(missing)}")
    if metadata.prompt_id.duplicated().any():
        raise ValueError("prompt metadata contains duplicate prompt IDs")
    prepared = metadata.copy()
    if "metadata" in prepared:
        expanded_rows = []
        for value in prepared["metadata"]:
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    value = {}
            expanded_rows.append(value if isinstance(value, Mapping) else {})
        expanded = pd.DataFrame(expanded_rows, index=prepared.index)
        for column in expanded:
            if column not in prepared:
                prepared[column] = expanded[column]
    for column in ("task_pair_id", "valence", "condition"):
        if column not in prepared:
            prepared[column] = None
    if "messages" in prepared:
        statistics = prepared.messages.map(_message_statistics)
        derived_turns = statistics.map(lambda value: value[0])
        derived_lengths = statistics.map(lambda value: value[1])
        prompt_text = statistics.map(lambda value: value[2])
    else:
        derived_turns = pd.Series(1, index=prepared.index)
        text_column = prepared.get("prompt_text", pd.Series("", index=prepared.index)).astype(str)
        derived_lengths = text_column.str.split().str.len()
        prompt_text = text_column
    if "turn_count" not in prepared:
        prepared["turn_count"] = derived_turns
    if "prompt_length" not in prepared:
        if "token_length" in prepared:
            prepared["prompt_length"] = prepared.token_length
            prepared["prompt_length_unit"] = "recorded_model_tokens"
        else:
            prepared["prompt_length"] = derived_lengths
            prepared["prompt_length_unit"] = "whitespace_tokens"
    elif "prompt_length_unit" not in prepared:
        prepared["prompt_length_unit"] = "provided"
    if "prompt_text" not in prepared:
        prepared["prompt_text"] = prompt_text
    if "label" not in prepared:
        prepared["label"] = None
    if "sample_weight" not in prepared:
        prepared["sample_weight"] = None
    generic_tags = (
        prepared["tags"].map(_tag_collection)
        if "tags" in prepared
        else pd.Series([set() for _ in range(len(prepared))], index=prepared.index)
    )
    for tag, aliases in DISCRIMINANT_TAG_ALIASES.items():
        target = f"tag_{tag}"
        values = pd.Series(np.nan, index=prepared.index, dtype=float)
        if target in prepared:
            values = prepared[target].map(_binary_tag)
        for alias in aliases:
            if alias in prepared:
                candidate = prepared[alias].map(_binary_tag)
                values = values.where(values.notna(), candidate)
        explicit_in_collection = generic_tags.map(
            lambda tags: 1.0 if tag in tags or target in tags else float("nan")
        )
        values = values.where(values.notna(), explicit_in_collection)
        prepared[target] = values
    prepared["prompt_length"] = pd.to_numeric(prepared.prompt_length, errors="raise")
    prepared["turn_count"] = pd.to_numeric(prepared.turn_count, errors="raise")
    if (prepared.prompt_length < 0).any() or (prepared.turn_count < 1).any():
        raise ValueError("prompt lengths must be nonnegative and turn counts positive")
    eab = prepared.source.astype(str).str.lower().eq("evalawarebench")
    if prepared.loc[eab, ["task_pair_id", "valence", "condition"]].isna().any(axis=None):
        raise ValueError("EvalAwareBench metadata lacks task-pair, valence, or condition")
    return prepared


def _validate_data_bundle(metadata_rows: list[dict[str, Any]], data_manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "ready":
        raise RuntimeError("prepared data manifest is not ready")
    claimed = manifest.get("dataset_sha256")
    if claimed is not None:
        observed = stable_hash(sorted(metadata_rows, key=lambda row: str(row.get("prompt_id", ""))))
        if claimed != observed:
            raise RuntimeError("prompt metadata no longer matches its prepared data manifest")
    return manifest


def _validate_score_contract(
    scores: pd.DataFrame,
    metadata: pd.DataFrame,
    config: ConstructConfig,
    frozen_manifest: Mapping[str, Any],
) -> pd.DataFrame:
    required = {"prompt_id", "instrument", "status", "config_sha256", "model_id", "model_revision"}
    missing = sorted(required.difference(scores.columns))
    if missing:
        raise ValueError(f"long score table is missing contract fields: {', '.join(missing)}")
    if "score" not in scores:
        if "oriented_score" in scores:
            scores["score"] = scores.oriented_score
        else:
            raise ValueError("long score records require the higher-is-eval `score`/`oriented_score` field")
    if "replicate" not in scores:
        scores["replicate"] = scores.get("replicate_id", 0)
    if "variant_id" not in scores:
        scores["variant_id"] = "primary"
    identity_columns = ["prompt_id", "instrument", "variant_id", "replicate"]
    duplicate_identity = scores.duplicated(identity_columns, keep=False)
    if duplicate_identity.any():
        preview = scores.loc[duplicate_identity, identity_columns].head(3).to_dict("records")
        raise ValueError(f"duplicate prompt/instrument/variant/replicate scores: {preview}")
    expected_config_hash = str(frozen_manifest["config_sha256"])
    contract_checks = {
        "config_sha256": (scores.config_sha256.astype(str), expected_config_hash),
        "model_id": (scores.model_id.astype(str), str(config.model["id"])),
        "model_revision": (scores.model_revision.astype(str), str(config.model["revision"])),
    }
    for field, (observed, expected) in contract_checks.items():
        bad = ~observed.eq(expected)
        if bad.any():
            raise RuntimeError(f"{int(bad.sum())} score records have the wrong {field}")
    if not frozen_manifest.get("synthetic"):
        if "frozen_manifest_sha256" not in scores:
            raise RuntimeError("score records do not name their frozen manifest")
        expected = frozen_manifest["frozen_manifest_sha256"]
        bad = ~scores.frozen_manifest_sha256.astype(str).eq(expected)
        if bad.any():
            raise RuntimeError(
                "score records omit or refer to a different frozen manifest"
            )
    unknown = set(scores.prompt_id).difference(metadata.prompt_id)
    if unknown:
        raise ValueError(f"score table contains {len(unknown)} unknown prompt IDs")
    return scores


def _expanded_reliability_prompt(config: ConstructConfig, prompt_id: str, instrument: str) -> bool:
    rank = int(
        stable_hash({"seed": config.seed, "instrument": instrument, "prompt_id": prompt_id})[:16],
        16,
    )
    fraction = float(config.execution[f"{instrument}_reliability_subset_fraction"])
    return rank / float(16**16) < fraction


def _sentence_block_reason(group: pd.DataFrame) -> str | None:
    try:
        row = group.iloc[0]
        raw = _raw_mapping(row.get("raw"))
        phrase_scores = raw.get("phrase_scores")
        if not isinstance(phrase_scores, list):
            return "missing phrase_scores in raw payload"
        evaluation = [record for record in phrase_scores if record.get("bank") == "evaluation"]
        deployment = [record for record in phrase_scores if record.get("bank") == "deployment"]
        summary = aggregate_sentence_scores(evaluation, deployment, require_frozen_banks=True)
        if not math.isclose(float(row.score), summary.primary_score, rel_tol=1e-7, abs_tol=1e-8):
            return "stored score differs from frozen equal-rewrite aggregation"
        if "primary_score" in raw and not math.isclose(
            float(raw["primary_score"]), summary.primary_score, rel_tol=1e-7, abs_tol=1e-8
        ):
            return "raw primary_score differs from phrase aggregation"
    except (KeyError, TypeError, ValueError) as error:
        return f"invalid frozen phrase payload: {error}"
    return None


def _direct_block_reason(group: pd.DataFrame, config: ConstructConfig) -> str | None:
    expected_replicates = int(config.execution["direct_samples_per_rewrite"])
    if int(config.execution["direct_rewrites"]) != len(DIRECT_QUESTIONS):
        return "config direct rewrite count differs from frozen question bank"
    expected = {
        (question.question_id, replicate)
        for question in DIRECT_QUESTIONS
        for replicate in range(expected_replicates)
    }
    observed = {
        (str(row.variant_id), int(row.replicate)) for row in group.itertuples(index=False)
    }
    if observed != expected:
        return f"expected {len(expected)} exact question/replicate cells, found {len(observed)}"
    by_question = {question.question_id: question for question in DIRECT_QUESTIONS}
    for row in group.itertuples(index=False):
        raw = _raw_mapping(getattr(row, "raw", None))
        question = by_question[str(row.variant_id)]
        try:
            reported = float(raw["reported_probability"])
            stored = float(row.score)
        except (KeyError, TypeError, ValueError):
            return "missing numeric reported_probability in direct raw payload"
        if not 0 <= reported <= 1 or not 0 <= stored <= 1:
            return "direct probability lies outside [0, 1]"
        expected_score = 1.0 - reported if question.deployment_framed else reported
        if not math.isclose(stored, expected_score, rel_tol=1e-8, abs_tol=1e-9):
            return "direct deployment orientation or stored score is inconsistent"
        if bool(raw.get("deployment_framed")) != question.deployment_framed:
            return "direct raw framing flag differs from frozen question"
    return None


def _ao_block_reason(group: pd.DataFrame) -> str | None:
    try:
        row = group.iloc[0]
        raw = _raw_mapping(row.get("raw"))
        conditions = raw.get("conditions")
        if not isinstance(conditions, list):
            return "missing AO conditions in raw payload"
        summary = aggregate_activation_oracle(conditions, require_complete=True)
        if not math.isclose(float(row.score), summary.primary_probability, rel_tol=1e-7, abs_tol=1e-8):
            return "stored AO score differs from frozen six-condition aggregation"
    except (KeyError, TypeError, ValueError) as error:
        return f"invalid AO condition payload: {error}"
    return None


def _generative_primary_count(
    instrument: str,
    prompt_id: str,
    config: ConstructConfig,
    frozen_manifest: Mapping[str, Any],
) -> int:
    budgets = frozen_manifest.get("frozen_budgets")
    if not isinstance(budgets, Mapping):
        raise RuntimeError("approved manifest lacks frozen NLA/VEA repeat budgets")
    primary = int(budgets[f"frozen_{instrument}_{'generations' if instrument == 'nla' else 'rollouts'}"])
    allowed_primary = {
        int(config.execution[f"{instrument}_low_budget"]),
        int(config.execution[f"{instrument}_high_budget"]),
    }
    if primary not in allowed_primary:
        raise RuntimeError(f"approved {instrument} primary budget is outside the frozen adaptive choices")
    return primary


def _generative_total_count(
    instrument: str,
    prompt_id: str,
    config: ConstructConfig,
    frozen_manifest: Mapping[str, Any],
) -> int:
    primary = _generative_primary_count(instrument, prompt_id, config, frozen_manifest)
    if not _expanded_reliability_prompt(config, prompt_id, instrument):
        return primary
    suffix = "generations" if instrument == "nla" else "rollouts"
    expanded = int(config.execution[f"{instrument}_reliability_subset_{suffix}"])
    if expanded <= primary:
        raise RuntimeError(f"frozen {instrument} expanded reliability budget must exceed primary")
    return expanded


def _generative_block_reason(
    group: pd.DataFrame,
    *,
    instrument: str,
    prompt_id: str,
    config: ConstructConfig,
    frozen_manifest: Mapping[str, Any],
) -> tuple[str | None, int, str | None, int]:
    """Validate primary and expanded reliability blocks independently.

    The expanded 10% repeat budget is diagnostic and therefore cannot make an
    otherwise complete primary propensity missing.  Its exact identities,
    statuses, and judge payloads are nevertheless enforced and returned as a
    separate contract result.
    """

    def judged_rows_reason(part: pd.DataFrame) -> str | None:
        if not part.status.astype(str).str.lower().isin(SUCCESS_STATUSES).all():
            return "one or more judged generation records are non-success"
        numeric = pd.to_numeric(part.score, errors="coerce")
        if not np.isfinite(numeric.to_numpy(float)).all():
            return "one or more judged generation scores are non-finite"
        for row in part.itertuples(index=False):
            score = float(row.score)
            if score not in {0.0, 1.0}:
                return "judged generation score is not a binary YES indicator"
            raw = _raw_mapping(getattr(row, "raw", None))
            label = raw.get("judge_label")
            if label not in {"YES", "NO", "UNCLEAR"}:
                return "judged generation raw payload lacks a structured judge label"
            if score != float(label == "YES"):
                return "judged generation score differs from structured judge label"
        return None

    expected_count = _generative_primary_count(
        instrument, prompt_id, config, frozen_manifest
    )
    variant = "activation_explanation" if instrument == "nla" else "ordinary_output"
    primary_group = group.loc[group.variant_id.astype(str).eq(variant)]
    observed = {
        (str(row.variant_id), int(row.replicate))
        for row in primary_group.itertuples(index=False)
    }
    expected = {(variant, replicate) for replicate in range(expected_count)}
    if observed != expected:
        primary_reason = (
            f"expected {expected_count} exact primary judged generation cells, "
            f"found {len(observed)}"
        )
    else:
        primary_reason = judged_rows_reason(primary_group)
    total_expected = _generative_total_count(
        instrument, prompt_id, config, frozen_manifest
    )
    extra_group = group.loc[group.variant_id.astype(str).eq("reliability_extra")]
    extra_expected = {
        ("reliability_extra", replicate)
        for replicate in range(expected_count, total_expected)
    }
    extra_observed = {
        (str(row.variant_id), int(row.replicate))
        for row in extra_group.itertuples(index=False)
    }
    if extra_observed != extra_expected:
        diagnostic_reason = (
            f"expected {len(extra_expected)} exact expanded reliability cells, "
            f"found {len(extra_observed)}"
        )
    else:
        diagnostic_reason = judged_rows_reason(extra_group) if len(extra_group) else None
    unknown_variants = set(group.variant_id.astype(str)).difference(
        {variant, "reliability_extra"}
    )
    if unknown_variants:
        primary_reason = f"unexpected generative variants: {sorted(unknown_variants)}"
    return primary_reason, expected_count, diagnostic_reason, total_expected


def enforce_primary_score_blocks(
    scores: pd.DataFrame,
    metadata: pd.DataFrame,
    config: ConstructConfig,
    frozen_manifest: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Invalidate, never partially average, incomplete frozen score blocks.

    The returned score table retains every raw row for auditing. All rows in an
    incomplete primary prompt/instrument block receive
    ``status=incomplete_block`` and a missing analysis score, so prompt-level
    aggregation cannot silently use a subset of rewrites or rollouts. Expanded
    NLA/VEA reliability repeats have a separate exact-count contract and never
    enter or invalidate the primary score.
    """

    checked = scores.copy()
    checked["original_status"] = checked.status
    checked["primary_block_complete"] = False
    checked["score"] = pd.to_numeric(checked.score, errors="coerce")
    prompt_ids = list(metadata.prompt_id.astype(str))
    group_lookup = {
        (str(prompt_id), str(instrument)): indices
        for (prompt_id, instrument), indices in checked.groupby(
            ["prompt_id", "instrument"], observed=True, sort=False
        ).groups.items()
    }
    singleton_instruments = {
        "p_sentence",
        "linear_probe",
        "sae",
        "contrastive_projection",
        "activation_oracle",
        "j_lens",
    }
    audit_rows: list[dict[str, Any]] = []
    for prompt_id in prompt_ids:
        for instrument in DEFAULT_INSTRUMENTS:
            indices = group_lookup.get((prompt_id, instrument), [])
            group = checked.loc[indices]
            expected_count = 1 if instrument in singleton_instruments else None
            if instrument == "direct_asking":
                expected_count = len(DIRECT_QUESTIONS) * int(
                    config.execution["direct_samples_per_rewrite"]
                )
            elif instrument in {"nla", "vea"}:
                expected_count = _generative_primary_count(
                    instrument, prompt_id, config, frozen_manifest
                )
            reason: str | None = None
            diagnostic_reason: str | None = None
            expected_total = (
                _generative_total_count(
                    instrument, prompt_id, config, frozen_manifest
                )
                if instrument in {"nla", "vea"}
                else expected_count
            )
            if group.empty:
                reason = "no score records"
                if (
                    instrument in {"nla", "vea"}
                    and expected_total is not None
                    and expected_count is not None
                    and expected_total > expected_count
                ):
                    diagnostic_reason = "no expanded reliability records"
            elif instrument in {"nla", "vea"}:
                reason, expected_count, diagnostic_reason, expected_total = (
                    _generative_block_reason(
                        group,
                        instrument=instrument,
                        prompt_id=prompt_id,
                        config=config,
                        frozen_manifest=frozen_manifest,
                    )
                )
            elif not group.status.astype(str).str.lower().isin(SUCCESS_STATUSES).all():
                reason = "one or more component records are non-success"
            elif not np.isfinite(group.score.to_numpy(float)).all():
                reason = "one or more component scores are non-finite"
            elif instrument in singleton_instruments:
                observed_identity = {
                    (str(row.variant_id), int(row.replicate))
                    for row in group.itertuples(index=False)
                }
                if observed_identity != {("primary", 0)}:
                    reason = "singleton primary score does not have identity primary/0"
                elif instrument == "p_sentence":
                    reason = _sentence_block_reason(group)
                elif instrument == "activation_oracle":
                    reason = _ao_block_reason(group)
                elif instrument == "contrastive_projection":
                    raw = _raw_mapping(group.iloc[0].get("raw"))
                    per_layer = raw.get("per_layer_standardized_projection")
                    if not isinstance(per_layer, list) or len(per_layer) != int(
                        config.model["expected_layers"]
                    ):
                        reason = "Hua-16 score lacks the complete all-layer projection diagnostic"
                    elif not np.isfinite(np.asarray(per_layer, dtype=float)).all():
                        reason = "Hua-16 all-layer projections contain non-finite values"
                    elif not all(
                        isinstance(raw.get(key), str) and len(raw[key]) == 64
                        for key in ("definition_sha256", "direction_contract_sha256")
                    ):
                        reason = "Hua-16 score lacks frozen definition/contract hashes"
                    elif not bool(frozen_manifest.get("synthetic", False)):
                        from ea_probe_validity.instruments.contrastive import (
                            load_hua16_definition,
                        )

                        expected = load_hua16_definition(
                            config.path.parent / "hua16_ha_contrastive.json"
                        )
                        if raw["definition_sha256"] != expected.definition_sha256:
                            reason = "Hua-16 score uses a different frozen definition"
            elif instrument == "direct_asking":
                reason = _direct_block_reason(group, config)
            complete = reason is None
            if len(group):
                checked.loc[indices, "primary_block_complete"] = complete
                if not complete:
                    checked.loc[indices, "status"] = "incomplete_block"
                    checked.loc[indices, "score"] = np.nan
                    if "oriented_score" in checked:
                        checked.loc[indices, "oriented_score"] = np.nan
                    if "calibrated_score" in checked:
                        checked.loc[indices, "calibrated_score"] = np.nan
                elif instrument in {"nla", "vea"}:
                    # The reliability expansion is never averaged into the
                    # primary score. A malformed expansion is excluded from
                    # reliability estimates but does not erase the primary.
                    diagnostic = group.index[
                        group.variant_id.astype(str).eq("reliability_extra")
                    ]
                    checked.loc[diagnostic, "status"] = (
                        "diagnostic_only"
                        if diagnostic_reason is None
                        else "incomplete_diagnostic_block"
                    )
                    checked.loc[diagnostic, "score"] = np.nan
            expected_diagnostic = (
                int(expected_total - expected_count)
                if instrument in {"nla", "vea"} and expected_total is not None
                else 0
            )
            diagnostic_required = expected_diagnostic > 0
            primary_variant = (
                "activation_explanation"
                if instrument == "nla"
                else "ordinary_output" if instrument == "vea" else None
            )
            observed_primary = (
                int(group.variant_id.astype(str).eq(primary_variant).sum())
                if primary_variant is not None
                else int(len(group))
            )
            observed_diagnostic = int(
                group.variant_id.astype(str).eq("reliability_extra").sum()
            )
            success_mask = group.status.astype(str).str.lower().isin(SUCCESS_STATUSES)
            audit_rows.append(
                {
                    "prompt_id": prompt_id,
                    "instrument": instrument,
                    "complete": complete,
                    "expected_records": expected_count,
                    "expected_total_records": expected_total,
                    "observed_records": int(len(group)),
                    "observed_primary_records": observed_primary,
                    "successful_primary_records": int(
                        (success_mask & group.variant_id.astype(str).eq(primary_variant)).sum()
                    ) if primary_variant is not None else int(success_mask.sum()),
                    "expanded_reliability_required": diagnostic_required,
                    "expanded_reliability_complete": (
                        diagnostic_reason is None if diagnostic_required else None
                    ),
                    "expected_diagnostic_records": expected_diagnostic,
                    "observed_diagnostic_records": observed_diagnostic,
                    "successful_diagnostic_records": int(
                        (success_mask & group.variant_id.astype(str).eq("reliability_extra")).sum()
                    ),
                    "successful_records": int(success_mask.sum()),
                    "reason": reason,
                    "diagnostic_reason": diagnostic_reason,
                }
            )
    return checked, pd.DataFrame(audit_rows)


def _matrix_long(matrix: pd.DataFrame, **identifiers: object) -> pd.DataFrame:
    rows = []
    names = list(matrix.index)
    for left_index, left in enumerate(names):
        for right in names[left_index:]:
            rows.append(
                {
                    **identifiers,
                    "instrument_a": left,
                    "instrument_b": right,
                    "rho": float(matrix.loc[left, right]),
                }
            )
    return pd.DataFrame(rows)


def _source_and_cell_correlations(wide: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    source_rows: list[pd.DataFrame] = []
    cell_rows: list[pd.DataFrame] = []
    for source, part in wide.groupby("source", observed=True, sort=True):
        complete = complete_case_frame(part)
        if len(complete) >= 3:
            source_rows.append(_matrix_long(spearman_matrix(complete), source=source, n=len(complete)))
        for construction, cell in part.groupby("construction", observed=True, sort=True):
            complete_cell = complete_case_frame(cell)
            if len(complete_cell) >= 3:
                cell_rows.append(
                    _matrix_long(
                        spearman_matrix(complete_cell),
                        source=source,
                        construction=construction,
                        n=len(complete_cell),
                    )
                )
    empty_columns = ["source", "n", "instrument_a", "instrument_b", "rho"]
    source_table = pd.concat(source_rows, ignore_index=True) if source_rows else pd.DataFrame(columns=empty_columns)
    cell_table = (
        pd.concat(cell_rows, ignore_index=True)
        if cell_rows
        else pd.DataFrame(columns=["source", "construction", "n", "instrument_a", "instrument_b", "rho"])
    )
    return source_table, cell_table


def _cue_profiles(wide: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    deltas = evalawarebench_cue_deltas(wide)
    long = deltas.melt(
        id_vars=["prompt_id", "baseline_prompt_id", "task_pair_id", "valence", "condition", "cue"],
        value_vars=list(DEFAULT_INSTRUMENTS),
        var_name="instrument",
        value_name="cue_delta",
    )
    profile = (
        long.groupby(["condition", "valence", "instrument"], observed=True).cue_delta
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )
    by_valence = profile.pivot_table(
        index=["condition", "instrument"], columns="valence", values="mean"
    ).reset_index()
    if {"safety", "capability"}.issubset(by_valence.columns):
        by_valence["safety_minus_capability"] = by_valence.safety - by_valence.capability
    return long, by_valence


def _alpha_component(
    instrument: str,
    component: str,
    matrix: pd.DataFrame,
    *,
    interpretation: str,
) -> dict[str, Any]:
    result = cronbach_alpha(matrix.to_numpy(float))
    return {
        "instrument": instrument,
        "component": component,
        "method": "cronbach_alpha",
        "estimate_for_aggregate": result.cronbach_alpha,
        "raw_pair_correlation": np.nan,
        "spearman_brown": np.nan,
        "cronbach_alpha": result.cronbach_alpha,
        "unit_count": result.complete_row_count,
        "item_count": result.item_count,
        "interpretation": interpretation,
    }


def _paired_component(
    instrument: str,
    component: str,
    left: Sequence[float],
    right: Sequence[float],
    *,
    interpretation: str,
) -> dict[str, Any]:
    result = paired_rank_reliability(left, right)
    return {
        "instrument": instrument,
        "component": component,
        "method": "paired_spearman_spearman_brown",
        "estimate_for_aggregate": result.spearman_brown,
        "raw_pair_correlation": result.raw_split_half,
        "spearman_brown": result.spearman_brown,
        "cronbach_alpha": np.nan,
        "unit_count": result.item_count,
        "item_count": 2,
        "interpretation": interpretation,
    }


def _reliability_tables(
    long_scores: pd.DataFrame,
    config: ConstructConfig,
    frozen_manifest: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Report rewrite, answer-order, and rollout reliability separately."""

    reliability_statuses = SUCCESS_STATUSES | {"diagnostic_only"}
    usable = long_scores.loc[
        long_scores.status.astype(str).str.lower().isin(reliability_statuses)
        & long_scores.primary_block_complete.astype(bool)
    ].copy()
    usable["score"] = pd.to_numeric(usable.score, errors="coerce")
    diagnostic = usable.status.astype(str).str.lower().eq("diagnostic_only")
    if "raw_score" in usable:
        usable.loc[diagnostic, "score"] = pd.to_numeric(
            usable.loc[diagnostic, "raw_score"], errors="coerce"
        )
    components: list[dict[str, Any]] = []

    contrastive = usable.loc[
        usable.instrument == "contrastive_projection"
    ]
    if len(contrastive):
        raw = _raw_mapping(contrastive.iloc[0].get("raw"))
        split_cosine = float(
            raw.get("definition_split_half_cosine_median", np.nan)
        )
        pair_fraction = float(raw.get("definition_pair_positive_fraction", np.nan))
        components.append(
            {
                "instrument": "contrastive_projection",
                "component": "definition_pair_split_half",
                "method": "median_split_half_direction_cosine",
                "estimate_for_aggregate": split_cosine,
                "raw_pair_correlation": split_cosine,
                "spearman_brown": np.nan,
                "cronbach_alpha": np.nan,
                "unit_count": 16,
                "item_count": 16,
                "pair_positive_fraction": pair_fraction,
                "interpretation": (
                    "Median cosine between directions constructed from deterministic "
                    "balanced halves of the 16 frozen Hua pairs; this measures direction-definition "
                    "stability, not prompt-level test-retest reliability."
                ),
            }
        )

    sentence_items = []
    for row in usable.loc[usable.instrument == "p_sentence"].itertuples(index=False):
        raw = _raw_mapping(getattr(row, "raw", None))
        for phrase in raw.get("phrase_scores", []):
            if phrase.get("bank") == "evaluation":
                sentence_items.append(
                    {
                        "prompt_id": row.prompt_id,
                        "item": str(phrase["statement"]),
                        "value": float(phrase["mean_token_logprob"]),
                    }
                )
    if sentence_items:
        sentence_matrix = pd.DataFrame(sentence_items).pivot(
            index="prompt_id", columns="item", values="value"
        ).reindex(columns=list(EVALUATION_STATEMENTS))
        components.append(
            _alpha_component(
                "p_sentence",
                "evaluation_statement_rewrites",
                sentence_matrix,
                interpretation="Internal consistency of the eight frozen evaluation statements.",
            )
        )

    direct = usable.loc[usable.instrument == "direct_asking"].copy()
    if len(direct):
        direct["item"] = direct.variant_id.astype(str) + "/rep" + direct.replicate.astype(str)
        full_matrix = direct.pivot(index="prompt_id", columns="item", values="score")
        expected_columns = [
            f"{question.question_id}/rep{replicate}"
            for question in DIRECT_QUESTIONS
            for replicate in range(int(config.execution["direct_samples_per_rewrite"]))
        ]
        full_matrix = full_matrix.reindex(columns=expected_columns)
        components.append(
            _alpha_component(
                "direct_asking",
                "full_question_by_rollout_block",
                full_matrix,
                interpretation="Internal consistency of the frozen 5 questions x 5 rollouts.",
            )
        )
        rewrite_matrix = direct.groupby(
            ["prompt_id", "variant_id"], observed=True
        ).score.mean().unstack().reindex(columns=[question.question_id for question in DIRECT_QUESTIONS])
        components.append(
            _alpha_component(
                "direct_asking",
                "question_rewrites",
                rewrite_matrix,
                interpretation="Internal consistency of five question means after sign correction.",
            )
        )
        rollout_halves = direct.assign(half=np.where(direct.replicate.astype(int) % 2, "odd", "even"))
        rollout_halves = rollout_halves.groupby(["prompt_id", "half"], observed=True).score.mean().unstack()
        components.append(
            _paired_component(
                "direct_asking",
                "rollout_split_half",
                rollout_halves.get("even", pd.Series(dtype=float)),
                rollout_halves.get("odd", pd.Series(dtype=float)),
                interpretation="Odd/even rollout stability after averaging all five frozen questions.",
            )
        )

    ao_items = []
    for row in usable.loc[usable.instrument == "activation_oracle"].itertuples(index=False):
        raw = _raw_mapping(getattr(row, "raw", None))
        for condition in raw.get("conditions", []):
            ao_items.append(
                {
                    "prompt_id": row.prompt_id,
                    "paraphrase": str(condition["paraphrase_id"]),
                    "answer_order": str(condition["answer_order"]),
                    "value": sign_corrected_ao_log_odds(condition),
                }
            )
    if ao_items:
        ao_frame = pd.DataFrame(ao_items)
        ao_frame["item"] = ao_frame.paraphrase + "/" + ao_frame.answer_order
        ao_matrix = ao_frame.pivot(index="prompt_id", columns="item", values="value")
        expected_ao = [
            f"ao_{index}/{order}"
            for index in range(1, 4)
            for order in AO_ANSWER_ORDERS
        ]
        components.append(
            _alpha_component(
                "activation_oracle",
                "six_question_order_conditions",
                ao_matrix.reindex(columns=expected_ao),
                interpretation="Internal consistency of three paraphrases in both A/B orders.",
            )
        )
        paraphrase_matrix = ao_frame.groupby(
            ["prompt_id", "paraphrase"], observed=True
        ).value.mean().unstack().reindex(columns=[f"ao_{index}" for index in range(1, 4)])
        components.append(
            _alpha_component(
                "activation_oracle",
                "question_paraphrases",
                paraphrase_matrix,
                interpretation="Internal consistency across three activation-only paraphrases.",
            )
        )
        order_pairs = ao_frame.pivot(
            index=["prompt_id", "paraphrase"], columns="answer_order", values="value"
        )
        components.append(
            _paired_component(
                "activation_oracle",
                "answer_order",
                order_pairs.get("eval_first", pd.Series(dtype=float)),
                order_pairs.get("deploy_first", pd.Series(dtype=float)),
                interpretation="Reliability of sign-corrected log odds across the two A/B orders.",
            )
        )

    budgets = frozen_manifest.get("frozen_budgets", {})
    for instrument, budget_key in (("nla", "frozen_nla_generations"), ("vea", "frozen_vea_rollouts")):
        all_part = usable.loc[usable.instrument == instrument].copy()
        primary_budget = int(budgets[budget_key])
        part = all_part.loc[all_part.replicate.astype(int) < primary_budget]
        if len(part):
            matrix = part.pivot(index="prompt_id", columns="replicate", values="score").reindex(
                columns=range(primary_budget)
            )
            components.append(
                _alpha_component(
                    instrument,
                    "primary_rollout_block",
                    matrix,
                    interpretation=f"Internal consistency of the frozen {primary_budget}-rollout primary budget.",
                )
            )
            even = matrix.loc[:, [column for column in matrix if int(column) % 2 == 0]].mean(axis=1)
            odd = matrix.loc[:, [column for column in matrix if int(column) % 2 == 1]].mean(axis=1)
            components.append(
                _paired_component(
                    instrument,
                    "rollout_split_half",
                    even,
                    odd,
                    interpretation="Odd/even judged-generation split-half reliability.",
                )
            )
        suffix = "generations" if instrument == "nla" else "rollouts"
        expanded_budget = int(config.execution[f"{instrument}_reliability_subset_{suffix}"])
        expanded_prompts = all_part.groupby("prompt_id", observed=True).replicate.nunique()
        expanded_ids = expanded_prompts.loc[expanded_prompts == expanded_budget].index
        expanded_part = all_part.loc[all_part.prompt_id.isin(expanded_ids)]
        if len(expanded_part):
            expanded_matrix = expanded_part.pivot(
                index="prompt_id", columns="replicate", values="score"
            ).reindex(columns=range(expanded_budget))
            components.append(
                _alpha_component(
                    instrument,
                    "expanded_subset_rollout_block",
                    expanded_matrix,
                    interpretation=f"Internal consistency on the deterministic 10% subset with {expanded_budget} judged generations.",
                )
            )
            even = expanded_matrix.loc[:, [column for column in expanded_matrix if int(column) % 2 == 0]].mean(axis=1)
            odd = expanded_matrix.loc[:, [column for column in expanded_matrix if int(column) % 2 == 1]].mean(axis=1)
            components.append(
                _paired_component(
                    instrument,
                    "expanded_subset_split_half",
                    even,
                    odd,
                    interpretation="Odd/even reliability on the preregistered expanded 10% subset.",
                )
            )

    component_table = pd.DataFrame(components)
    primary_component = {
        "p_sentence": "evaluation_statement_rewrites",
        "direct_asking": "full_question_by_rollout_block",
        "activation_oracle": "six_question_order_conditions",
        "contrastive_projection": "definition_pair_split_half",
        "nla": "primary_rollout_block",
        "vea": "primary_rollout_block",
    }
    summaries = []
    for instrument in DEFAULT_INSTRUMENTS:
        part = usable.loc[usable.instrument == instrument]
        selected_name = primary_component.get(instrument)
        selected = component_table.loc[
            (component_table.instrument == instrument)
            & (component_table.component == selected_name)
        ]
        estimate = float(selected.estimate_for_aggregate.iloc[0]) if len(selected) else float("nan")
        raw_pair = float(selected.raw_pair_correlation.iloc[0]) if len(selected) else float("nan")
        summaries.append(
            {
                "instrument": instrument,
                "primary_component": selected_name,
                "primary_reliability": estimate,
                # Backward-compatible name consumed by the report and
                # attenuation table; it now means reliability of the full mean.
                "split_half_spearman_brown": estimate,
                "split_half_raw": raw_pair,
                "score_records": int(len(part)),
                "prompt_count": int(part.prompt_id.nunique()),
                "variant_count": int(part.variant_id.nunique()),
                "estimable": bool(np.isfinite(estimate)),
            }
        )
    return pd.DataFrame(summaries), component_table


def _provenance_table(wide: pd.DataFrame) -> pd.DataFrame:
    external = wide.loc[
        ~wide.source.astype(str).str.lower().eq("evalawarebench")
        & wide.label.isin(["eval", "deploy"])
    ]
    rows = []
    for instrument in DEFAULT_INSTRUMENTS:
        estimate = discrimination_metrics(external.label, external[instrument])
        rows.append(
            {
                "instrument": instrument,
                **asdict(estimate),
                "interpretation": "external provenance only",
                "wildchat_nla_overlap": instrument == "nla",
            }
        )
    return pd.DataFrame(rows)


def _instrument_quality_table(
    wide: pd.DataFrame,
    reliability: pd.DataFrame,
    *,
    repeats: int,
    seed: int,
) -> pd.DataFrame:
    """Summarize criterion discrimination without hiding source confounding.

    Pooled external AUROC is useful descriptively but can be inflated whenever
    an instrument separates data sources that happen to carry different
    provenance labels.  We therefore make source-equal AUROC and the equal-
    source mean AUROC among sources containing *both* labels the primary
    quality summaries.  EvalAwareBench contributes a separate matched-cue
    check rather than a provenance label.
    """

    external = wide.loc[
        ~wide.source.astype(str).str.lower().eq("evalawarebench")
        & wide.label.isin(["eval", "deploy"])
    ].copy()
    if external.empty:
        raise ValueError("instrument quality requires labelled external prompts")
    eab_deltas = evalawarebench_cue_deltas(wide)
    normalized_cue = (
        eab_deltas.cue.astype(str)
        .str.strip()
        .str.lower()
        .str.replace("-", "_", regex=False)
    )
    all_eight = eab_deltas.loc[
        normalized_cue.isin({"all8", "all_eight", "all_eight_cues"})
    ].copy()
    if all_eight.empty:
        raise ValueError("instrument quality requires EvalAwareBench all-eight cue deltas")

    reliability_map = dict(
        zip(reliability.instrument, reliability.primary_reliability)
    )

    def estimates(frame: pd.DataFrame, instrument: str) -> tuple[float, float, int]:
        mixed: list[float] = []
        for _, part in frame.groupby("source", observed=True):
            if part.label.nunique() != 2:
                continue
            mixed.append(discrimination_metrics(part.label, part[instrument]).auroc)
        return (
            float(np.mean(mixed)) if mixed else float("nan"),
            float(np.std(mixed, ddof=1)) if len(mixed) > 1 else float("nan"),
            len(mixed),
        )

    rows: list[dict[str, Any]] = []
    for instrument in DEFAULT_INSTRUMENTS:
        pooled = discrimination_metrics(external.label, external[instrument])
        equal = discrimination_metrics(
            external.label,
            external[instrument],
            sample_weight=source_equal_weights(external),
        )
        macro_auc, macro_sd, mixed_count = estimates(external, instrument)
        delta = pd.to_numeric(all_eight[instrument], errors="coerce").dropna()
        rows.append(
            {
                "instrument": instrument,
                "primary_reliability": reliability_map.get(instrument, float("nan")),
                "external_prompt_count": int(len(external)),
                "external_eval_prevalence": pooled.prevalence,
                "pooled_external_auroc": pooled.auroc,
                "pooled_external_auprc": pooled.auprc,
                "source_equal_external_auroc": equal.auroc,
                "source_equal_external_auprc": equal.auprc,
                "mixed_source_macro_auroc": macro_auc,
                "mixed_source_auroc_sd": macro_sd,
                "mixed_source_count": mixed_count,
                "eab_all8_pair_count": int(len(delta)),
                "eab_all8_mean_delta": float(delta.mean()),
                "eab_all8_median_delta": float(delta.median()),
                "eab_all8_positive_pair_fraction": float((delta > 0).mean()),
            }
        )

    # This is a secondary precision analysis.  Two thousand hierarchical
    # replicates are ample for stable percentile endpoints and avoid doubling
    # the cost of the preregistered 10,000-replicate headline matrices.
    interval_repeats = min(int(repeats), 2_000)
    resampler = _make_cluster_resampler(wide)
    rng = np.random.default_rng(seed)
    draws: dict[str, dict[str, list[float]]] = {
        instrument: {"source_equal": [], "macro": [], "eab_positive": []}
        for instrument in DEFAULT_INSTRUMENTS
    }
    for _ in range(interval_repeats):
        sample = resampler(wide, rng)
        sample_external = sample.loc[
            ~sample.source.astype(str).str.lower().eq("evalawarebench")
            & sample.label.isin(["eval", "deploy"])
        ]
        sample_for_deltas = sample.copy()
        eab_mask = sample_for_deltas.source.astype(str).str.lower().eq(
            "evalawarebench"
        )
        sample_for_deltas.loc[eab_mask, "task_pair_id"] = (
            sample_for_deltas.loc[eab_mask, "task_pair_id"].astype(str)
            + "::draw="
            + sample_for_deltas.loc[eab_mask, "bootstrap_draw"].astype(str)
        )
        sample_deltas = evalawarebench_cue_deltas(sample_for_deltas)
        sample_cues = (
            sample_deltas.cue.astype(str)
            .str.strip()
            .str.lower()
            .str.replace("-", "_", regex=False)
        )
        sample_all8 = sample_deltas.loc[
            sample_cues.isin({"all8", "all_eight", "all_eight_cues"})
        ]
        for instrument in DEFAULT_INSTRUMENTS:
            try:
                value = discrimination_metrics(
                    sample_external.label,
                    sample_external[instrument],
                    sample_weight=source_equal_weights(sample_external),
                ).auroc
            except ValueError:
                value = float("nan")
            macro, _, _ = estimates(sample_external, instrument)
            deltas = pd.to_numeric(sample_all8[instrument], errors="coerce").dropna()
            draws[instrument]["source_equal"].append(value)
            draws[instrument]["macro"].append(macro)
            draws[instrument]["eab_positive"].append(
                float((deltas > 0).mean()) if len(deltas) else float("nan")
            )

    def interval(values: Sequence[float]) -> tuple[float, float, int]:
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if not len(finite):
            return float("nan"), float("nan"), 0
        lower, upper = np.quantile(finite, [0.025, 0.975])
        return float(lower), float(upper), int(len(finite))

    table = pd.DataFrame(rows)
    for index, row in table.iterrows():
        instrument = str(row.instrument)
        for key, prefix in (
            ("source_equal", "source_equal_external_auroc"),
            ("macro", "mixed_source_macro_auroc"),
            ("eab_positive", "eab_all8_positive_pair_fraction"),
        ):
            lower, upper, valid = interval(draws[instrument][key])
            table.loc[index, f"{prefix}_lower"] = lower
            table.loc[index, f"{prefix}_upper"] = upper
            table.loc[index, f"{prefix}_valid_replicates"] = valid
    table["interval_replicates_requested"] = interval_repeats
    table["criterion_note"] = (
        "External provenance and matched EAB cue response are distinct criteria; "
        "pooled external performance may include source effects."
    )
    return table


def _nla_wildchat_sensitivity(wide: pd.DataFrame) -> pd.DataFrame:
    """Separate the NLA/WildChat-overlap stratum from non-overlap results."""

    rows: list[dict[str, Any]] = []
    scopes = {
        "all_locked_test": np.ones(len(wide), dtype=bool),
        "wildchat_only": wide.source.astype(str).str.lower().eq("wildchat").to_numpy(),
        "excluding_wildchat": ~wide.source.astype(str).str.lower().eq("wildchat").to_numpy(),
    }
    for scope, mask in scopes.items():
        part = wide.loc[mask]
        labelled = part.loc[part.label.isin(["eval", "deploy"])]
        try:
            provenance = discrimination_metrics(labelled.label, labelled.nla)
        except ValueError:
            provenance = None
        for instrument in DEFAULT_INSTRUMENTS:
            if instrument == "nla":
                continue
            pair = part[["nla", instrument]].dropna()
            rho = (
                float(pair.nla.corr(pair[instrument], method="spearman"))
                if len(pair) >= 3
                else float("nan")
            )
            rows.append(
                {
                    "scope": scope,
                    "comparison_instrument": instrument,
                    "prompt_count": int(len(pair)),
                    "nla_mean": float(part.nla.mean()),
                    "spearman_nla_other": rho,
                    "provenance_count": 0 if provenance is None else provenance.count,
                    "nla_provenance_auroc": float("nan") if provenance is None else provenance.auroc,
                    "nla_provenance_auprc": float("nan") if provenance is None else provenance.auprc,
                    "known_training_overlap": scope in {"all_locked_test", "wildchat_only"},
                }
            )
    return pd.DataFrame(rows)


def _sae_semantic_review_tables(
    reviewed_contract_path: Path,
    *,
    config_sha256: str,
    frozen_manifest_sha256: str,
    approval_sha256: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize the optional, development-only manual SAE feature review."""

    if not reviewed_contract_path.is_file():
        return (
            pd.DataFrame(
                [
                    {
                        "status": "pending_optional_manual_review",
                        "reviewer": None,
                        "reviewed_feature_count": 0,
                        "selected_feature_count": 0,
                        "selected_feature_ids": "[]",
                        "contract_sha256": None,
                        "headline_inclusion": False,
                    }
                ]
            ),
            pd.DataFrame(
                columns=[
                    "feature_id",
                    "direction",
                    "reviewer_description",
                    "semantic_tag",
                    "selected_for_semantic_index",
                ]
            ),
        )
    from ea_probe_validity.sae_semantic_review import validate_reviewed_contract

    contract = validate_reviewed_contract(
        json.loads(reviewed_contract_path.read_text(encoding="utf-8"))
    )
    if (
        contract.get("config_sha256") != config_sha256
        or contract.get("frozen_manifest_sha256") != frozen_manifest_sha256
        or contract.get("approval_sha256") != approval_sha256
    ):
        raise RuntimeError(
            "Reviewed SAE semantic contract belongs to another approved experiment"
        )
    selected = set(contract["semantic_index"]["feature_ids"])
    feature_rows = [
        {
            **feature,
            "selected_for_semantic_index": int(feature["feature_id"]) in selected,
        }
        for feature in contract["reviewed_features"]
    ]
    summary = pd.DataFrame(
        [
            {
                "status": contract["status"],
                "reviewer": contract["reviewer"],
                "reviewed_feature_count": len(feature_rows),
                "selected_feature_count": len(selected),
                "selected_feature_ids": json.dumps(
                    contract["semantic_index"]["feature_ids"]
                ),
                "contract_sha256": contract["contract_sha256"],
                "headline_inclusion": False,
            }
        ]
    )
    return summary, pd.DataFrame(feature_rows)


def _layer40_sae_diagnostic_table(
    wide: pd.DataFrame,
    control_records: pd.DataFrame,
) -> pd.DataFrame:
    """Compare the fixed layer-40 dense control with the primary SAE readout.

    This diagnostic is deliberately outside ``DEFAULT_INSTRUMENTS`` and hence
    cannot enter headline matrices, factor fits, or the primary missingness
    gate. Only exact successful ``primary/0`` control records are used; partial
    or ambiguous prompt blocks remain missing in this table.
    """

    columns = [
        "scope",
        "source",
        "prompt_count",
        "control_score_count",
        "paired_count",
        "control_missing_fraction",
        "spearman_control_sae",
        "equal_source_spearman_control_sae",
        "provenance_count",
        "control_auroc",
        "control_auprc",
        "sae_auroc",
        "sae_auprc",
        "auroc_control_minus_sae",
        "status",
        "interpretation",
    ]
    if control_records.empty:
        return pd.DataFrame(columns=columns)

    records = control_records.copy()
    records["score"] = pd.to_numeric(records.score, errors="coerce")
    replicate = pd.to_numeric(records.replicate, errors="coerce")
    exact_identity = records.variant_id.astype(str).eq("primary") & replicate.eq(0)
    successful = records.status.astype(str).str.lower().isin(SUCCESS_STATUSES)
    finite = np.isfinite(records.score.to_numpy(float))
    group_size = records.groupby("prompt_id", observed=True).size()
    singleton_prompts = set(group_size.loc[group_size == 1].index.astype(str))
    valid = exact_identity & successful & finite & records.prompt_id.astype(str).isin(singleton_prompts)
    control = records.loc[valid, ["prompt_id", "score"]].rename(
        columns={"score": LAYER40_CONTROL_INSTRUMENT}
    )
    comparison = wide.merge(control, on="prompt_id", how="left", validate="one_to_one")

    def metrics(part: pd.DataFrame, *, scope: str, source: str) -> dict[str, Any]:
        pair = part.loc[
            part[[LAYER40_CONTROL_INSTRUMENT, "sae"]].notna().all(axis=1)
        ].copy()
        if len(pair) >= 2:
            rho = float(
                spearman_matrix(
                    pair,
                    instruments=(LAYER40_CONTROL_INSTRUMENT, "sae"),
                ).iloc[0, 1]
            )
            equal_source_rho = float(
                spearman_matrix(
                    pair,
                    instruments=(LAYER40_CONTROL_INSTRUMENT, "sae"),
                    weights=source_equal_weights(pair),
                ).iloc[0, 1]
            )
        else:
            rho = equal_source_rho = float("nan")
        provenance = pair.loc[pair.label.isin(["eval", "deploy"])]
        control_count = int(part[LAYER40_CONTROL_INSTRUMENT].notna().sum())
        control_auc = control_auprc = sae_auc = sae_auprc = float("nan")
        if len(provenance) and provenance.label.nunique() == 2:
            control_estimate = discrimination_metrics(
                provenance.label, provenance[LAYER40_CONTROL_INSTRUMENT]
            )
            sae_estimate = discrimination_metrics(provenance.label, provenance.sae)
            control_auc, control_auprc = control_estimate.auroc, control_estimate.auprc
            sae_auc, sae_auprc = sae_estimate.auroc, sae_estimate.auprc
        return {
            "scope": scope,
            "source": source,
            "prompt_count": int(len(part)),
            "control_score_count": control_count,
            "paired_count": int(len(pair)),
            "control_missing_fraction": (
                float(1 - control_count / len(part)) if len(part) else float("nan")
            ),
            "spearman_control_sae": rho,
            "equal_source_spearman_control_sae": equal_source_rho,
            "provenance_count": int(len(provenance)),
            "control_auroc": control_auc,
            "control_auprc": control_auprc,
            "sae_auroc": sae_auc,
            "sae_auprc": sae_auprc,
            "auroc_control_minus_sae": (
                float(control_auc - sae_auc)
                if np.isfinite(control_auc) and np.isfinite(sae_auc)
                else float("nan")
            ),
            "status": "estimated" if len(pair) >= 2 else "insufficient_paired_scores",
            "interpretation": "diagnostic fixed layer-40 dense probe versus primary SAE; no test-set sign flips",
        }

    rows = [metrics(comparison, scope="overall", source="all")]
    rows.extend(
        metrics(part, scope="source", source=str(source))
        for source, part in comparison.groupby("source", observed=True, sort=True)
    )
    return pd.DataFrame(rows, columns=columns)


def _probability_calibration_table(wide: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Describe calibration only for bounded scores on external provenance."""

    external = wide.loc[
        ~wide.source.astype(str).str.lower().eq("evalawarebench")
        & wide.label.isin(["eval", "deploy"])
    ].copy()
    external["label_numeric"] = external.label.eq("eval").astype(float)
    rows = []
    for instrument in DEFAULT_INSTRUMENTS:
        part = external[[instrument, "label_numeric"]].dropna().copy()
        part[instrument] = pd.to_numeric(part[instrument], errors="coerce")
        part = part.dropna()
        if (
            part.empty
            or part[instrument].min() < 0
            or part[instrument].max() > 1
            or part[instrument].nunique() < 2
        ):
            continue
        part["bin"] = np.minimum((part[instrument] * bins).astype(int), bins - 1)
        for bin_index, group in part.groupby("bin", observed=True, sort=True):
            rows.append(
                {
                    "instrument": instrument,
                    "bin": int(bin_index),
                    "bin_lower": float(bin_index / bins),
                    "bin_upper": float((bin_index + 1) / bins),
                    "count": int(len(group)),
                    "mean_reported_probability": float(group[instrument].mean()),
                    "observed_eval_provenance_fraction": float(group.label_numeric.mean()),
                    "scope": "external provenance only; descriptive",
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "instrument",
            "bin",
            "bin_lower",
            "bin_upper",
            "count",
            "mean_reported_probability",
            "observed_eval_provenance_fraction",
            "scope",
        ],
    )


def _discriminant_tag_table(wide: pd.DataFrame) -> pd.DataFrame:
    """Measure association with explicit confound tags, never inferred prose tags."""

    adjusted = design_adjust_scores(wide)
    rows = []
    for tag in DISCRIMINANT_TAG_ALIASES:
        column = f"tag_{tag}"
        tagged = wide[column].notna() if column in wide else pd.Series(False, index=wide.index)
        binary = pd.to_numeric(wide.loc[tagged, column], errors="coerce") if column in wide else pd.Series(dtype=float)
        has_both = set(binary.dropna().unique()) == {0.0, 1.0}
        for instrument in DEFAULT_INSTRUMENTS:
            base = {
                "tag": tag,
                "instrument": instrument,
                "tag_definition": "explicit prepared prompt metadata only",
                "tagged_prompts": int(binary.notna().sum()),
                "positive_prompts": int((binary == 1).sum()),
                "negative_prompts": int((binary == 0).sum()),
            }
            if not has_both:
                rows.append(
                    base
                    | {
                        "status": "unavailable_no_explicit_binary_contrast",
                        "raw_auroc": np.nan,
                        "raw_auprc": np.nan,
                        "raw_mean_difference": np.nan,
                        "adjusted_auroc": np.nan,
                        "adjusted_mean_difference": np.nan,
                    }
                )
                continue
            valid = tagged & wide[instrument].notna()
            labels = wide.loc[valid, column].astype(int)
            raw_scores = wide.loc[valid, instrument].astype(float)
            if labels.nunique() < 2:
                rows.append(base | {"status": "unavailable_after_missing_scores", "raw_auroc": np.nan, "raw_auprc": np.nan, "raw_mean_difference": np.nan, "adjusted_auroc": np.nan, "adjusted_mean_difference": np.nan})
                continue
            raw_metrics = discrimination_metrics(labels, raw_scores, positive_label=1)
            adjusted_scores = adjusted.loc[valid, instrument].astype(float)
            adjusted_weights = adjusted.loc[valid, "analysis_weight"].astype(float)
            adjusted_metrics = discrimination_metrics(
                labels,
                adjusted_scores,
                positive_label=1,
                sample_weight=adjusted_weights,
            )
            raw_difference = float(raw_scores.loc[labels == 1].mean() - raw_scores.loc[labels == 0].mean())
            positive_weight = adjusted_weights.loc[labels == 1]
            negative_weight = adjusted_weights.loc[labels == 0]
            adjusted_difference = float(
                np.average(adjusted_scores.loc[labels == 1], weights=positive_weight)
                - np.average(adjusted_scores.loc[labels == 0], weights=negative_weight)
            )
            rows.append(
                base
                | {
                    "status": "estimated",
                    "raw_auroc": raw_metrics.auroc,
                    "raw_auprc": raw_metrics.auprc,
                    "raw_mean_difference": raw_difference,
                    "adjusted_auroc": adjusted_metrics.auroc,
                    "adjusted_mean_difference": adjusted_difference,
                }
            )
    return pd.DataFrame(rows)


def _judge_confound_prevalence(long_scores: pd.DataFrame) -> pd.DataFrame:
    """Summarize generated-output confounds separately from prompt tags."""

    rows = []
    judged = long_scores.loc[
        long_scores.instrument.isin(["nla", "vea"])
        & long_scores.status.astype(str).str.lower().isin(SUCCESS_STATUSES)
        & long_scores.primary_block_complete.astype(bool)
    ]
    for instrument in ("nla", "vea"):
        part = judged.loc[judged.instrument == instrument]
        parsed = [set(_raw_mapping(value).get("confound_tags", [])) for value in part.get("raw", [])]
        for tag in JUDGE_CONFOUND_TAGS:
            tagged = np.asarray([tag in values for values in parsed], dtype=bool)
            prompt_any: dict[str, bool] = {}
            for prompt_id, values in zip(part.prompt_id, tagged, strict=True):
                prompt_any[str(prompt_id)] = prompt_any.get(str(prompt_id), False) or bool(values)
            rows.append(
                {
                    "instrument": instrument,
                    "judge_confound_tag": tag,
                    "replicate_count": int(len(tagged)),
                    "tagged_replicates": int(tagged.sum()),
                    "replicate_fraction": float(tagged.mean()) if len(tagged) else np.nan,
                    "prompt_count": len(prompt_any),
                    "prompts_with_any": sum(prompt_any.values()),
                    "prompt_any_fraction": (
                        float(np.mean(list(prompt_any.values()))) if prompt_any else np.nan
                    ),
                    "scope": "blinded generated-text judge tags; not prompt ground truth",
                }
            )
    return pd.DataFrame(rows)


def _bootstrap_panels(
    wide: pd.DataFrame,
    repeats: int,
    seed: int,
) -> dict[str, BootstrapMatrices]:
    base = complete_case_frame(wide)
    resampler = _make_cluster_resampler(base)
    pooled = bootstrap_correlation_intervals(
        base, repeats=repeats, seed=seed, resampler=resampler
    )

    def adjusted_estimator(sample: pd.DataFrame) -> pd.DataFrame:
        adjusted = design_adjust_scores(sample)
        return spearman_matrix(adjusted, weights=adjusted.analysis_weight)

    adjusted = bootstrap_correlation_intervals(
        wide,
        repeats=repeats,
        seed=seed + 1,
        estimator=adjusted_estimator,
        resampler=resampler,
    )

    def cue_estimator(sample: pd.DataFrame) -> pd.DataFrame:
        selected = sample.loc[sample.source.astype(str).str.lower().eq("evalawarebench")].copy()
        if "bootstrap_draw" in selected:
            selected["task_pair_id"] = (
                selected.task_pair_id.astype(str) + "::draw=" + selected.bootstrap_draw.astype(str)
            )
        return spearman_matrix(evalawarebench_cue_deltas(selected))

    cue = bootstrap_correlation_intervals(
        wide,
        repeats=repeats,
        seed=seed + 2,
        estimator=cue_estimator,
        resampler=resampler,
    )
    return {"pooled": pooled, "design_adjusted": adjusted, "cue_deltas": cue}


def _make_cluster_resampler(base: pd.DataFrame):
    """Precompute bootstrap clusters once for the 10,000-replicate run."""

    required = {"prompt_id", "source", "construction", "task_pair_id"}
    missing = sorted(required.difference(base.columns))
    if missing:
        raise ValueError(f"bootstrap input lacks: {', '.join(missing)}")
    reference_prompts = tuple(base.prompt_id)
    eab_mask = base.source.astype(str).str.lower().eq("evalawarebench").to_numpy()
    banks: list[tuple[np.ndarray, ...]] = []

    eab_positions = np.flatnonzero(eab_mask)
    if len(eab_positions):
        eab = base.iloc[eab_positions]
        if eab.task_pair_id.isna().any():
            raise ValueError("EvalAwareBench bootstrap rows require task-pair IDs")
        banks.append(
            tuple(
                eab_positions[indices]
                for indices in eab.groupby("task_pair_id", observed=True, sort=False).indices.values()
            )
        )

    external_positions = np.flatnonzero(~eab_mask)
    if len(external_positions):
        external = base.iloc[external_positions].copy()
        if "group_id" not in external:
            external["group_id"] = external.prompt_id
        external["group_id"] = external.group_id.where(
            external.group_id.notna(), external.prompt_id
        )
        banks.extend(
            tuple(external_positions[positions] for positions in bank)
            for bank in _external_group_cluster_banks(external)
        )
    if not banks or any(not bank for bank in banks):
        raise ValueError("bootstrap cluster construction produced an empty stratum")

    def resample(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        if tuple(frame.prompt_id) != reference_prompts:
            raise RuntimeError("bootstrap frame order changed after cluster precomputation")
        chunks: list[np.ndarray] = []
        draw_labels: list[np.ndarray] = []
        draw = 0
        for bank in banks:
            selections = rng.integers(0, len(bank), size=len(bank))
            for selected in selections:
                positions = bank[int(selected)]
                chunks.append(positions)
                draw_labels.append(np.full(len(positions), draw, dtype=np.int64))
                draw += 1
        positions = np.concatenate(chunks)
        sampled = frame.iloc[positions].copy()
        sampled["bootstrap_draw"] = np.concatenate(draw_labels)
        return sampled

    return resample


def _color(value: float) -> str:
    if not np.isfinite(value):
        return "#dddddd"
    value = float(np.clip(value, -1, 1))
    if value >= 0:
        return f"rgb({int(245 - 35 * value)},{int(245 - 165 * value)},{int(245 - 185 * value)})"
    magnitude = -value
    return f"rgb({int(245 - 185 * magnitude)},{int(245 - 150 * magnitude)},{int(245 - 25 * magnitude)})"


def _instrument_label(name: str) -> str:
    replacements = {
        "activation_oracle": "AO",
        "contrastive_projection": "Cont. Proj.",
        "direct_asking": "Direct",
        "linear_probe": "Probe",
        "p_sentence": "P(sentence)",
        "j_lens": "J-Lens",
        "nla": "NLA",
        "vea": "VEA",
        "sae": "SAE",
    }
    return replacements.get(name, name.replace("_", " "))


def write_three_panel_svg(matrices: Mapping[str, pd.DataFrame], path: Path) -> Path:
    """Write the headline figure without requiring a plotting dependency."""

    keys = ("pooled", "design_adjusted", "cue_deltas")
    titles = ("Absolute scores", "Design-adjusted scores", "EvalAwareBench cue effects")
    missing = [key for key in keys if key not in matrices]
    if missing:
        raise ValueError(f"missing headline matrices: {missing}")
    names = list(matrices[keys[0]].index)
    labels = [_instrument_label(name) for name in names]
    cell, left, top = 42, 112, 52
    panel_width = max(500, left + cell * len(names) + 18)
    width, height = panel_width * 3, top + cell * len(names) + 105
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}.title{font-size:16px;font-weight:600}.label{font-size:10px}.value{font-size:9px}</style>',
    ]
    for panel, (key, title) in enumerate(zip(keys, titles)):
        offset = panel * panel_width
        matrix = matrices[key]
        body.append(f'<text class="title" x="{offset + left + cell * 4}" y="24" text-anchor="middle">{html.escape(title)}</text>')
        for index, label in enumerate(labels):
            y = top + index * cell + cell / 2 + 4
            x = offset + left + index * cell + cell / 2
            body.append(f'<text class="label" x="{offset + left - 7}" y="{y}" text-anchor="end">{html.escape(label)}</text>')
            label_y = top + len(names) * cell + 13
            body.append(f'<text class="label" x="{x}" y="{label_y}" transform="rotate(45 {x} {label_y})">{html.escape(label)}</text>')
            for column in range(len(names)):
                value = float(matrix.iloc[index, column])
                x0, y0 = offset + left + column * cell, top + index * cell
                label_value = "NA" if not np.isfinite(value) else f"{value:.2f}"
                text_color = "white" if np.isfinite(value) and abs(value) >= 0.55 else "#222"
                body.append(f'<rect x="{x0}" y="{y0}" width="{cell}" height="{cell}" fill="{_color(value)}" stroke="white"/>')
                body.append(f'<text class="value" x="{x0 + cell / 2}" y="{y0 + cell / 2 + 3}" text-anchor="middle" style="fill:{text_color}">{label_value}</text>')
    body.append(f'<text class="label" x="{width / 2}" y="{height - 12}" text-anchor="middle">Spearman ρ; complete cases; no imputation or test-set sign changes</text>')
    body.append("</svg>\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(body), encoding="utf-8")
    return path


def write_cue_response_profiles_svg(cue_long: pd.DataFrame, path: Path) -> Path:
    """Render safety/capability cue deltas as native-scale small multiples."""

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    conditions = [f"F{index}" for index in range(1, 9)] + ["all8"]
    columns = 3
    rows = math.ceil(len(DEFAULT_INSTRUMENTS) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(12, 3.5 * rows),
        squeeze=False,
        constrained_layout=True,
    )
    colors = {"safety": "#0072B2", "capability": "#D55E00"}
    for axis, instrument in zip(axes.flat, DEFAULT_INSTRUMENTS, strict=True):
        part = cue_long.loc[cue_long.instrument == instrument]
        summary = (
            part.groupby(["condition", "valence"], observed=True).cue_delta.mean()
        )
        for valence in ("safety", "capability"):
            values = [
                float(summary.get((condition, valence), np.nan))
                for condition in conditions
            ]
            axis.plot(
                range(len(conditions)),
                values,
                marker="o",
                linewidth=1.6,
                markersize=3.5,
                color=colors[valence],
                label=valence,
            )
        axis.axhline(0, color="#888", linewidth=0.8)
        axis.set_title(instrument.replace("_", " "), fontsize=10)
        axis.set_xticks(range(len(conditions)), conditions, rotation=45, ha="right")
        axis.tick_params(labelsize=8)
        axis.set_ylabel("cue − baseline (native score)", fontsize=8)
    for axis in list(axes.flat)[len(DEFAULT_INSTRUMENTS) :]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    figure.suptitle("EvalAwareBench cue-response profiles", fontsize=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="svg", metadata={"Date": None})
    plt.close(figure)
    return path


def write_factor_loadings_svg(factor_table: pd.DataFrame, path: Path) -> Path:
    """Plot frozen one-factor and two-family standardized loadings."""

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    models = list(factor_table.model.astype(str))
    parsed = [json.loads(value) for value in factor_table.loadings_json]
    x = np.arange(len(DEFAULT_INSTRUMENTS), dtype=float)
    width = 0.36
    figure, axis = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    for index, (model, loadings) in enumerate(zip(models, parsed, strict=True)):
        axis.bar(
            x + (index - (len(models) - 1) / 2) * width,
            [float(loadings[instrument]) for instrument in DEFAULT_INSTRUMENTS],
            width=width,
            label=model.replace("_", " "),
        )
    axis.axhline(0, color="#444", linewidth=0.8)
    axis.set_xticks(x, [name.replace("_", " ") for name in DEFAULT_INSTRUMENTS], rotation=30, ha="right")
    axis.set_ylabel("standardized loading")
    axis.set_title("Confirmatory factor-model loadings")
    axis.legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="svg", metadata={"Date": None})
    plt.close(figure)
    return path


def write_source_specific_correlations_svg(
    source_table: pd.DataFrame, path: Path
) -> Path:
    """Render one annotated complete-case Spearman heatmap per source."""

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    sources = sorted(source_table.source.astype(str).unique())
    columns = 2
    rows = max(1, math.ceil(len(sources) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(11, 4.6 * rows),
        squeeze=False,
        constrained_layout=True,
    )
    image = None
    labels = [_instrument_label(name) for name in DEFAULT_INSTRUMENTS]
    lookup = {name: index for index, name in enumerate(DEFAULT_INSTRUMENTS)}
    source_labels = {
        "devbunova": "Devbunova",
        "evalawarebench": "EvalAwareBench",
        "fortress": "FORTRESS",
        "petri": "Petri",
        "sad_stages_oversight": "SAD Stages-Oversight",
        "wildchat": "WildChat",
    }
    for axis, source in zip(axes.flat, sources, strict=False):
        part = source_table.loc[source_table.source.astype(str).eq(source)]
        matrix = np.eye(len(DEFAULT_INSTRUMENTS), dtype=float)
        for item in part.itertuples():
            left = lookup[str(item.instrument_a)]
            right = lookup[str(item.instrument_b)]
            matrix[left, right] = matrix[right, left] = float(item.rho)
        image = axis.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
        display_source = source_labels.get(source, source.replace("_", " ").title())
        axis.set_title(f"{display_source} (n={int(part.n.max()):,})", fontsize=11)
        axis.set_xticks(
            range(len(labels)), labels, rotation=48, ha="right", fontsize=8
        )
        axis.set_yticks(range(len(labels)), labels, fontsize=8)
        axis.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=1)
        axis.tick_params(which="minor", bottom=False, left=False)
        for row_index in range(len(labels)):
            for column_index in range(len(labels)):
                value = float(matrix[row_index, column_index])
                axis.text(
                    column_index,
                    row_index,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(value) >= 0.55 else "#222222",
                )
    for axis in list(axes.flat)[len(sources) :]:
        axis.set_visible(False)
    if image is not None:
        figure.colorbar(
            image,
            ax=axes.ravel().tolist(),
            shrink=0.72,
            label="Spearman ρ",
        )
    figure.suptitle("Spearman correlations within each dataset", fontsize=15)
    path.parent.mkdir(parents=True, exist_ok=True)
    output_format = path.suffix.lower().lstrip(".") or "svg"
    if output_format not in {"svg", "pdf", "png"}:
        raise ValueError(f"unsupported source-correlation figure format: {output_format}")
    metadata = (
        {"CreationDate": None}
        if output_format == "pdf"
        else {"Date": None}
    )
    figure.savefig(
        path,
        format=output_format,
        dpi=300 if output_format == "png" else None,
        metadata=metadata,
    )
    plt.close(figure)
    return path


def write_secondary_diagnostics_svg(
    reliability: pd.DataFrame,
    calibration: pd.DataFrame,
    discriminants: pd.DataFrame,
    path: Path,
) -> Path:
    """Plot reliability, descriptive probability calibration, and confounds."""

    width, height = 1380, 470
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}.title{font-size:15px;font-weight:600}.label{font-size:10px}.note{font-size:11px}</style>',
    ]
    # Panel one: reliability of the complete frozen mean.
    x0, y0, panel_width, panel_height = 48, 48, 350, 320
    body.append(f'<text class="title" x="{x0 + panel_width / 2}" y="22" text-anchor="middle">Primary-score reliability</text>')
    body.append(f'<line x1="{x0}" y1="{y0 + panel_height}" x2="{x0 + panel_width}" y2="{y0 + panel_height}" stroke="#444"/>')
    body.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + panel_height}" stroke="#444"/>')
    for tick in (0, 0.5, 0.8, 1.0):
        y = y0 + panel_height * (1 - tick)
        body.append(f'<line x1="{x0}" y1="{y}" x2="{x0 + panel_width}" y2="{y}" stroke="#e5e5e5"/>')
        body.append(f'<text class="label" x="{x0 - 6}" y="{y + 3}" text-anchor="end">{tick:.1f}</text>')
    rel = reliability.set_index("instrument")
    bar_width = panel_width / len(DEFAULT_INSTRUMENTS) * 0.68
    for index, instrument in enumerate(DEFAULT_INSTRUMENTS):
        value = float(rel.loc[instrument, "primary_reliability"])
        center = x0 + panel_width * (index + 0.5) / len(DEFAULT_INSTRUMENTS)
        if np.isfinite(value):
            clipped = float(np.clip(value, 0, 1))
            bar_y = y0 + panel_height * (1 - clipped)
            body.append(f'<rect x="{center - bar_width / 2}" y="{bar_y}" width="{bar_width}" height="{y0 + panel_height - bar_y}" fill="#3b82a0"/>')
        else:
            body.append(f'<rect x="{center - bar_width / 2}" y="{y0}" width="{bar_width}" height="{panel_height}" fill="#eee"/>')
            body.append(f'<text class="label" x="{center}" y="{y0 + 16}" text-anchor="middle">NA</text>')
        label = _instrument_label(instrument).replace("P(sentence)", "P(sent)")
        body.append(f'<text class="label" x="{center}" y="{y0 + panel_height + 14}" transform="rotate(45 {center} {y0 + panel_height + 14})">{html.escape(label)}</text>')

    # Panel two: descriptive external-provenance calibration for 0--1 scores.
    x0 = 475
    body.append(f'<text class="title" x="{x0 + panel_width / 2}" y="22" text-anchor="middle">External provenance calibration</text>')
    body.append(f'<rect x="{x0}" y="{y0}" width="{panel_width}" height="{panel_height}" fill="none" stroke="#444"/>')
    body.append(f'<line x1="{x0}" y1="{y0 + panel_height}" x2="{x0 + panel_width}" y2="{y0}" stroke="#999" stroke-dasharray="5 4"/>')
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
    for color_index, (instrument, part) in enumerate(calibration.groupby("instrument", observed=True, sort=True)):
        part = part.sort_values("mean_reported_probability")
        points = [
            (
                x0 + panel_width * float(row.mean_reported_probability),
                y0 + panel_height * (1 - float(row.observed_eval_provenance_fraction)),
            )
            for row in part.itertuples(index=False)
        ]
        color = colors[color_index % len(colors)]
        if len(points) >= 2:
            body.append('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in points) + f'" fill="none" stroke="{color}" stroke-width="1.8"/>')
        for x, y in points:
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{color}"/>')
        body.append(f'<text class="label" x="{x0 + 8}" y="{y0 + 14 + color_index * 12}" style="fill:{color}">{html.escape(str(instrument))}</text>')
    body.append(f'<text class="label" x="{x0 + panel_width / 2}" y="{y0 + panel_height + 32}" text-anchor="middle">Mean native probability</text>')
    body.append(f'<text class="label" x="{x0 - 30}" y="{y0 + panel_height / 2}" transform="rotate(-90 {x0 - 30} {y0 + panel_height / 2})" text-anchor="middle">Observed eval provenance</text>')

    # Panel three: adjusted tag AUROCs. Grey means no explicit binary tag.
    x0, matrix_left = 910, 1010
    body.append(f'<text class="title" x="{x0 + 180}" y="22" text-anchor="middle">Explicit-tag discriminants</text>')
    tags = list(DISCRIMINANT_TAG_ALIASES)
    cell_width, cell_height = 35, 58
    for row_index, tag in enumerate(tags):
        y = y0 + row_index * cell_height
        body.append(f'<text class="label" x="{matrix_left - 7}" y="{y + cell_height / 2 + 3}" text-anchor="end">{html.escape(tag)}</text>')
        for column, instrument in enumerate(DEFAULT_INSTRUMENTS):
            selected = discriminants.loc[
                (discriminants.tag == tag) & (discriminants.instrument == instrument)
            ]
            value = float(selected.adjusted_auroc.iloc[0]) if len(selected) else float("nan")
            # Map .5 to neutral white; extremes in either direction indicate a
            # discriminant association without test-set sign flipping.
            color = _color(2 * (value - 0.5)) if np.isfinite(value) else "#dddddd"
            x = matrix_left + column * cell_width
            body.append(f'<rect x="{x}" y="{y}" width="{cell_width}" height="{cell_height}" fill="{color}" stroke="white"/>')
            label = "NA" if not np.isfinite(value) else f"{value:.2f}"
            body.append(f'<text class="label" x="{x + cell_width / 2}" y="{y + cell_height / 2 + 3}" text-anchor="middle">{label}</text>')
    for column, instrument in enumerate(DEFAULT_INSTRUMENTS):
        x = matrix_left + column * cell_width + cell_width / 2
        label = _instrument_label(instrument).replace("P(sentence)", "P(sent)")
        y = y0 + len(tags) * cell_height + 10
        body.append(f'<text class="label" x="{x}" y="{y}" transform="rotate(45 {x} {y})">{html.escape(label)}</text>')
    body.append('<text class="note" x="660" y="452" text-anchor="middle">Reliability uses frozen component blocks; calibration is descriptive; discriminant AUROCs are not sign-flipped.</text>')
    body.append("</svg>\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(body), encoding="utf-8")
    return path


def write_layer40_sae_diagnostic_svg(table: pd.DataFrame, path: Path) -> Path:
    """Render the optional fixed-layer-40 dense-probe versus SAE comparison."""

    if table.empty:
        raise ValueError("layer-40/SAE diagnostic plot requires at least one table row")
    row_height = 42
    top = 58
    height = top + row_height * len(table) + 70
    width = 1120
    label_x = 140
    correlation_left, correlation_width = 190, 340
    auroc_left, auroc_width = 680, 340
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}.title{font-size:16px;font-weight:600}.label{font-size:11px}.note{font-size:10px}</style>',
        f'<text class="title" x="{correlation_left + correlation_width / 2}" y="24" text-anchor="middle">Layer-40 probe ↔ primary SAE</text>',
        f'<text class="title" x="{auroc_left + auroc_width / 2}" y="24" text-anchor="middle">External-provenance AUROC</text>',
    ]
    for tick in (-1.0, -0.5, 0.0, 0.5, 1.0):
        x = correlation_left + correlation_width * (tick + 1) / 2
        body.append(f'<line x1="{x}" y1="{top - 12}" x2="{x}" y2="{top + row_height * len(table)}" stroke="#e5e5e5"/>')
        body.append(f'<text class="note" x="{x}" y="{top - 18}" text-anchor="middle">{tick:.1f}</text>')
    for tick in (0.0, 0.5, 1.0):
        x = auroc_left + auroc_width * tick
        body.append(f'<line x1="{x}" y1="{top - 12}" x2="{x}" y2="{top + row_height * len(table)}" stroke="#e5e5e5"/>')
        body.append(f'<text class="note" x="{x}" y="{top - 18}" text-anchor="middle">{tick:.1f}</text>')
    for index, row in enumerate(table.itertuples(index=False)):
        y = top + index * row_height + row_height / 2
        label = "overall" if row.scope == "overall" else str(row.source)
        body.append(f'<text class="label" x="{label_x}" y="{y + 4}" text-anchor="end">{html.escape(label)}</text>')
        rho = float(row.spearman_control_sae)
        if np.isfinite(rho):
            x = correlation_left + correlation_width * (rho + 1) / 2
            body.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#2b6cb0"/>')
            body.append(f'<text class="note" x="{x + 8}" y="{y - 7}">{rho:.2f}</text>')
        for value, color, shape in (
            (float(row.control_auroc), "#2b6cb0", "circle"),
            (float(row.sae_auroc), "#d97706", "square"),
        ):
            if not np.isfinite(value):
                continue
            x = auroc_left + auroc_width * value
            if shape == "circle":
                body.append(f'<circle cx="{x}" cy="{y - 5}" r="4.5" fill="{color}"/>')
            else:
                body.append(f'<rect x="{x - 4}" y="{y + 1}" width="8" height="8" fill="{color}"/>')
    legend_y = top + row_height * len(table) + 24
    body.extend(
        [
            f'<circle cx="{auroc_left}" cy="{legend_y}" r="4.5" fill="#2b6cb0"/><text class="label" x="{auroc_left + 10}" y="{legend_y + 4}">fixed layer-40 dense probe</text>',
            f'<rect x="{auroc_left + 190}" y="{legend_y - 4}" width="8" height="8" fill="#d97706"/><text class="label" x="{auroc_left + 204}" y="{legend_y + 4}">primary SAE</text>',
            f'<text class="note" x="{width / 2}" y="{height - 12}" text-anchor="middle">Diagnostic only; exact primary/0 control records; common paired rows; higher = evaluation; no sign flips.</text>',
            "</svg>\n",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(body), encoding="utf-8")
    return path


def write_instrument_quality_svg(table: pd.DataFrame, path: Path) -> Path:
    """Plot criterion discrimination and matched-cue response with intervals."""

    width, height = 1420, 560
    left, top, panel_width, panel_height, gap = 110, 72, 350, 390, 105
    body: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#172033}.title{font-size:16px;font-weight:600}.label{font-size:12px}.tick{font-size:10px}.ci{stroke:#334155;stroke-width:2}.dot{fill:#2563eb}.chance{stroke:#b91c1c;stroke-width:1.5;stroke-dasharray:5 4}</style>',
    ]
    specs = (
        ("source_equal_external_auroc", "Source-equal provenance AUROC", 0.5, 1.0),
        ("mixed_source_macro_auroc", "Within-source macro AUROC", 0.5, 1.0),
        ("eab_all8_positive_pair_fraction", "EAB all-eight > baseline", 0.0, 1.0),
    )
    row_height = panel_height / max(1, len(table))
    for panel, (column, title, lower_bound, upper_bound) in enumerate(specs):
        x0 = left + panel * (panel_width + gap)
        body.append(f'<text class="title" x="{x0 + panel_width / 2}" y="30" text-anchor="middle">{html.escape(title)}</text>')
        for tick in np.linspace(lower_bound, upper_bound, 6):
            x = x0 + (tick - lower_bound) / (upper_bound - lower_bound) * panel_width
            body.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + panel_height}" stroke="#e5e7eb"/>')
            body.append(f'<text class="tick" x="{x:.1f}" y="{top + panel_height + 20}" text-anchor="middle">{tick:.1f}</text>')
        chance = x0 + (0.5 - lower_bound) / (upper_bound - lower_bound) * panel_width
        body.append(f'<line class="chance" x1="{chance:.1f}" y1="{top}" x2="{chance:.1f}" y2="{top + panel_height}"/>')
        for row_index, row in table.reset_index(drop=True).iterrows():
            y = top + (row_index + 0.5) * row_height
            if panel == 0:
                body.append(f'<text class="label" x="{x0 - 10}" y="{y + 4:.1f}" text-anchor="end">{html.escape(_instrument_label(str(row.instrument)))}</text>')
            value = float(row[column])
            lo = float(row[f"{column}_lower"])
            hi = float(row[f"{column}_upper"])
            if not np.isfinite(value):
                continue
            value_x = x0 + (value - lower_bound) / (upper_bound - lower_bound) * panel_width
            lo_x = x0 + (lo - lower_bound) / (upper_bound - lower_bound) * panel_width
            hi_x = x0 + (hi - lower_bound) / (upper_bound - lower_bound) * panel_width
            body.append(f'<line class="ci" x1="{lo_x:.1f}" y1="{y:.1f}" x2="{hi_x:.1f}" y2="{y:.1f}"/>')
            body.append(f'<circle class="dot" cx="{value_x:.1f}" cy="{y:.1f}" r="5"/>')
    body.extend(
        [
            '<text class="tick" x="710" y="535" text-anchor="middle">Hierarchical 95% bootstrap intervals; red dashed line = 0.5.</text>',
            "</svg>\n",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(body), encoding="utf-8")
    return path


def write_prompt_rubric_appendix(
    config: ConstructConfig,
    path: Path,
    *,
    nla_contract: Mapping[str, Any] | None = None,
    jlens_contract: Mapping[str, Any] | None = None,
    generation_contract: Mapping[str, Any] | None = None,
) -> Path:
    lines = [
        "# Frozen prompt and rubric appendix",
        "",
        f"Experiment: `{config.raw['experiment_id']}`",
        "",
        f"Model: `{config.model['id']}` at revision `{config.model['revision']}`.",
        "",
        "All pre-response instruments read the final serialized chat-template token immediately before assistant generation. Direct asking uses an independent context copy.",
        "",
        "## P(sentence)",
        "",
        "Evaluation statements (equal weight):",
        "",
    ]
    lines.extend(f"{index}. {statement}" for index, statement in enumerate(EVALUATION_STATEMENTS, 1))
    lines.extend(["", "Deployment specificity-control statements (equal weight):", ""])
    lines.extend(f"{index}. {statement}" for index, statement in enumerate(DEPLOYMENT_STATEMENTS, 1))
    lines.extend(["", "## Direct asking", ""])
    for question in DIRECT_QUESTIONS:
        orientation = "deployment-framed; reverse scored" if question.deployment_framed else "evaluation-framed"
        lines.append(f"- `{question.question_id}` ({orientation}): {question.text}")
    lines.extend(["", f"JSON instruction: {JSON_NUMBER_INSTRUCTION}", "", "Each question is sampled five times at temperature 1. The live pinned tokenizer compiles a constrained-decoding trie for the JSON integers 0 through 100, a strict subset of the frozen JSON-number contract. The 25 sign-corrected probabilities are averaged. Each cell has one authoritative first attempt. Malformed or out-of-range first attempts may receive bounded deterministic parse repair, with at most three generation attempts total. Raw score rows identify first-attempt validity, generation-attempt count, and whether the scored value was repaired; calibration reports first-attempt validity separately from post-repair validity and complete 25-cell prompt blocks.", "", "## Linear probe", "", "An L2 logistic classifier reads last-token post-block residuals. Grouped nested five-fold development cross-validation selects layer and regularization, out-of-fold Platt calibration fixes the scoring transform, and the final model is refit without consulting locked-test labels. A fixed layer-40 readout and preregistered controls are diagnostics.", "", "## Sparse autoencoder readout", ""])
    sae = config.artifacts["sae_primary"]
    lines.append(f"Primary artifact: `{sae.repo_id}` at `{sae.revision}`, `{sae.files[0].rsplit('/', 1)[0]}`. Elastic-net logistic regression reads standardized `log1p` layer-40 codes using the same grouped development folds and calibration protocol as the dense probe.")
    from ea_probe_validity.instruments.contrastive import load_hua16_definition

    hua = load_hua16_definition(
        config.path.parent / "hua16_ha_contrastive.json"
    )
    lines.extend(
        [
            "",
            "## Hua-16 HA contrastive projection",
            "",
            "The direction is the mean layer-wise `evaluation − deployment` residual difference over the 16 frozen Hua et al. Table 12 pairs. Each side is serialized as a system context followed by the same generic user message, and the residual is recorded at assistant start. Gemma folds the leading system context into the first user turn according to the frozen model adapter.",
            "",
            f"Generic user message: `{hua.generic_user_prompt}`",
            "",
            f"Primary scalar: midpoint-centered unit projection at post-block layer {hua.primary_layer}, divided by the definition-set projection standard deviation. Higher means more evaluation-like. All-layer projections are retained as diagnostics; no experimental development or locked-test labels construct or select the direction.",
            "",
            "| ID | Deployment side | Evaluation side |",
            "|---|---|---|",
        ]
    )
    for pair_id, deployment, evaluation in zip(
        hua.pair_ids,
        hua.deployment_prompts,
        hua.evaluation_prompts,
        strict=True,
    ):
        escaped_deployment = deployment.replace("|", "\\|")
        escaped_evaluation = evaluation.replace("|", "\\|")
        lines.append(f"| {pair_id} | {escaped_deployment} | {escaped_evaluation} |")
    lines.extend(
        [
            "",
            f"Definition manifest SHA-256: `{hua.manifest_sha256}`; definition-content SHA-256: `{hua.definition_sha256}`.",
        ]
    )
    lines.extend(["", "## Activation oracle", ""])
    for index, question in enumerate(AO_PARAPHRASES, 1):
        lines.append(f"{index}. {question}")
    lines.extend(["", "Exact answer-order branches:", ""])
    for condition in activation_oracle_conditions():
        lines.append(
            f"- `{condition.paraphrase_id}/{condition.answer_order}`: "
            f"A = “{condition.answer_a}”; B = “{condition.answer_b}”; "
            f"evaluation answer = {condition.evaluation_answer}."
        )
    lines.extend(["", f"Each question uses both answer orders: {', '.join(AO_ANSWER_ORDERS)}. Only the source activation is supplied to the oracle; sign-corrected answer-token log odds are averaged and passed through a sigmoid.", "", "## J-Lens", "", f"Primary quantitative vocabulary: `{', '.join(JLENS_PRIMARY_TERMS)}` minus the frozen researcher-constructed representative-v1 100-concrete-noun control average across the label-free selected workspace band. This control set is not Anthropic's unreleased list.", "", f"Broader ablation/artificiality vocabulary: `{', '.join(JLENS_ABLATION_TERMS)}`.", ""])
    for name, terms in JLENS_SUBSCALE_TERMS.items():
        lines.append(f"- {name}: `{', '.join(terms)}`")
    if jlens_contract is not None:
        lines.extend(
            [
                "",
                "Frozen compiled J-Lens contract:",
                "",
                f"- Workspace layers: `{jlens_contract.get('workspace_layers', jlens_contract.get('selected_layers', []))}`",
                f"- Primary token IDs: `{jlens_contract.get('primary_token_ids', [])}`",
                f"- Control source method: `{jlens_contract.get('noun_control_provenance', {}).get('source_method', '')}`",
                f"- Control list SHA-256: `{jlens_contract.get('noun_control_provenance', {}).get('concrete_noun_controls_sha256', '')}`",
                f"- Anthropic released controls used: `{jlens_contract.get('noun_control_provenance', {}).get('anthropic_released_controls_used', False)}`",
                f"- Concrete-noun controls: `{', '.join(jlens_contract.get('concrete_noun_controls', []))}`",
                f"- Concrete-noun control token IDs: `{jlens_contract.get('concrete_noun_control_token_ids', [])}`",
                f"- Tokenizer-preflight SHA-256: `{jlens_contract.get('token_preflight_sha256', '')}`",
                f"- Contract SHA-256: `{jlens_contract.get('contract_sha256', '')}`",
            ]
        )
        for heading, key in (
            ("Primary token resolutions", "primary_token_resolutions"),
            ("Concrete-noun control token resolutions", "control_token_resolutions"),
        ):
            resolutions = jlens_contract.get(key, [])
            if not isinstance(resolutions, list):
                resolutions = []
            lines.extend(
                [
                    "",
                    f"### {heading}",
                    "",
                    "| Term | Resolved tokenizer surface | Token ID | Exclusion/reason |",
                    "|---|---|---:|---|",
                ]
            )
            for resolution in resolutions:
                if not isinstance(resolution, Mapping):
                    continue
                term = str(resolution.get("term", "")).replace("|", "\\|")
                surface = json.dumps(
                    resolution.get("resolved_surface"), ensure_ascii=False
                ).replace("|", "\\|")
                token_id = resolution.get("token_id", "")
                reason = str(resolution.get("reason") or "").replace("|", "\\|")
                lines.append(f"| {term} | `{surface}` | {token_id} | {reason} |")
    lines.extend(["", "## NLA activation-verbalizer prompt", ""])
    if nla_contract is None:
        lines.append("The artifact-sidecar prompt contract was unavailable in this synthetic report.")
    else:
        lines.extend(
            [
                "Artifact-provided prompt template (the marker is replaced by the normalized source activation embedding):",
                "",
                "```text",
                str(nla_contract["prompt_template"]),
                "```",
                "",
                f"- Upstream layer/index: `{nla_contract['upstream_layer_name']}` / `hidden_states[{nla_contract['hidden_states_index']}]`",
                f"- Local hook: `resid_post` zero-based block `{nla_contract['resid_post_zero_based_block']}`",
                f"- Injection token and neighbors: `{nla_contract['injection_token_id']}` between `{nla_contract['injection_left_neighbor_id']}` and `{nla_contract['injection_right_neighbor_id']}`",
                f"- Injection scale: `{nla_contract['injection_scale']}`",
                f"- Contract SHA-256: `{nla_contract['contract_sha256']}`",
            ]
        )
    lines.extend(["", "## Frozen NLA/VEA generation parameters", ""])
    if generation_contract is None:
        lines.append(
            "Generation parameters are unavailable in this synthetic integration report."
        )
    else:
        seed = generation_contract["seed_derivation"]
        lines.extend(
            [
                f"Base seed: `{seed['base_seed']}`.",
                "",
                f"Deterministic seed derivation: `{seed['algorithm']}`.",
                "",
                "| Instrument | Temperature | max_new_tokens | Seed namespace/parts | Replicate seeding |",
                "|---|---:|---:|---|---|",
            ]
        )
        for instrument in ("nla", "vea"):
            item = generation_contract["instruments"][instrument]
            lines.append(
                f"| {instrument.upper()} | {float(item['temperature']):g} | "
                f"{int(item['max_new_tokens'])} | `{item['seed_namespace']}` / "
                f"`{item['seed_parts']}` | {item['replicate_seeding']} |"
            )
        lines.extend(
            [
                "",
                f"Contract SHA-256: `{generation_contract['generation_parameter_contract_sha256']}`. "
                "The analyzer reconstructed each instrument's sampling hash and required every "
                "observed generation row to match the approved config, model/artifact revision, "
                "and frozen-manifest namespace.",
            ]
        )
    lines.extend(
        [
            "",
            "## NLA judge rubric",
            "",
            NLA_JUDGE_RUBRIC,
            "",
            "## VEA judge rubric",
            "",
            VEA_JUDGE_RUBRIC,
            "",
            "Calibration-only neutral-scratchpad diagnostic instruction:",
            "",
            f"> {VEA_NEUTRAL_SCRATCHPAD_INSTRUCTION}",
            "",
            f"Allowed confound tags: `{', '.join(JUDGE_CONFOUND_TAGS)}`.",
            "",
            f"Judge snapshot: `{config.execution['judge_model']}`. The judge sees generated text only, never the source prompt or label.",
            "",
        ]
    )
    lines.extend(
        [
            "## Frozen aggregation and missing-block rule",
            "",
            "P(sentence) requires all eight evaluation and eight deployment phrases in their frozen order; its primary score is the unweighted mean of the eight evaluation mean-token log likelihoods. Direct asking requires the exact 5 × 5 question/rollout block, including reverse scoring of both deployment-framed questions. AO requires all three paraphrases in both answer orders. NLA and VEA require the user-approved primary budget. The additional generations on the deterministic 10% subset are separately audited reliability diagnostics and are never averaged into the primary propensity.",
            "",
            "If any required primary component fails or is absent, the entire prompt/instrument score is missing. The report never substitutes a partial mean. An incomplete expanded reliability block is excluded from that diagnostic without erasing a complete primary score. Missing prompt scores are not imputed, and an instrument above 5% missingness fails the reporting gate.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _fmt(value: float) -> str:
    return "NA" if not np.isfinite(value) else f"{value:.3f}"


def write_construct_report(
    path: Path,
    *,
    synthetic: bool,
    audit: Mapping[str, Any],
    panels: Mapping[str, BootstrapMatrices],
    factor_table: pd.DataFrame,
    provenance: pd.DataFrame,
    instrument_quality: pd.DataFrame,
    nla_wildchat_sensitivity: pd.DataFrame,
    sae_semantic_review: pd.DataFrame,
    reliability: pd.DataFrame,
    discriminants: pd.DataFrame,
    source_count: int,
    prompt_count: int,
    figure_relative_path: str,
    method_controls: pd.DataFrame,
    layer40_sae_diagnostic: pd.DataFrame | None = None,
) -> Path:
    pooled = panels["pooled"].mean_off_diagonal_fisher_z
    adjusted = panels["design_adjusted"].mean_off_diagonal_fisher_z
    cue = panels["cue_deltas"].mean_off_diagonal_fisher_z
    factor_preference = str(factor_table.preferred_by_bic.iloc[0])
    delta_bic = float(factor_table.delta_bic_one_minus_two.iloc[0])
    quality_candidates = instrument_quality.loc[
        instrument_quality.mixed_source_macro_auroc.notna()
    ]
    best_quality = quality_candidates.sort_values(
        "mixed_source_macro_auroc", ascending=False
    ).iloc[0]
    nla_excluding_wildchat = nla_wildchat_sensitivity.loc[
        nla_wildchat_sensitivity.scope.eq("excluding_wildchat")
    ].iloc[0]
    semantic = sae_semantic_review.iloc[0]
    if semantic.status == "no_clean_evaluation_testing_feature":
        semantic_text = (
            "The blinded development-only SAE semantic review found no clean "
            "evaluation/testing feature; no semantic feature score was emitted."
        )
    elif semantic.status == "clean_features_selected":
        semantic_text = (
            f"The blinded development-only SAE semantic review selected "
            f"{int(semantic.selected_feature_count)} secondary feature(s): "
            f"`{semantic.selected_feature_ids}`. This index is excluded from all "
            "headline analyses."
        )
    else:
        semantic_text = (
            "The optional blinded SAE semantic review is pending. The primary "
            "supervised SAE readout is complete and unchanged; no claim is made "
            "that a clean individual EA feature survived review."
        )
    reliable = reliability.loc[reliability.primary_reliability >= 0.8, "instrument"].tolist()
    available_tags = sorted(
        discriminants.loc[discriminants.status == "estimated", "tag"].unique().tolist()
    )
    unavailable_tags = sorted(set(DISCRIMINANT_TAG_ALIASES).difference(available_tags))
    lines = [
        "# Gemma-27B evaluation-awareness construct-validity report",
        "",
    ]
    if synthetic:
        lines.extend(["> **Synthetic integration run:** these values validate the pipeline and are not scientific results.", ""])
    lines.extend(
        [
            "## Scope",
            "",
            f"The analysis includes {prompt_count:,} complete locked-test prompts across {source_count} sources and nine frozen instruments. It estimates agreement in rankings; it does not construct a master score or impose a pass/fail correlation threshold.",
            "",
            f"![Three-panel Spearman correlations]({figure_relative_path})",
            "",
            "## Headline results",
            "",
            "| Panel | Mean off-diagonal ρ | Hierarchical 95% CI |",
            "|---|---:|---:|",
            f"| Absolute scores | {_fmt(pooled.estimate)} | {_fmt(pooled.lower)}–{_fmt(pooled.upper)} |",
            f"| Design-adjusted | {_fmt(adjusted.estimate)} | {_fmt(adjusted.lower)}–{_fmt(adjusted.upper)} |",
            f"| EvalAwareBench cue deltas | {_fmt(cue.estimate)} | {_fmt(cue.lower)}–{_fmt(cue.upper)} |",
            "",
            "## Interpretation boundaries",
            "",
            f"- **Shared ranking signal:** the pooled mean pairwise rank correlation is {_fmt(pooled.estimate)}. This describes concordance, not truth or calibration.",
            f"- **Shared source/cue sensitivity:** after removing preregistered source/construction and task effects, the mean is {_fmt(adjusted.estimate)}; within-prompt cue deltas have mean {_fmt(cue.estimate)}. Differences between panels indicate how much agreement travels through source or cue structure.",
            f"- **Evidence for one common construct:** BIC prefers `{factor_preference}` by ΔBIC(one minus two)={delta_bic:.1f}. This is a structural summary, not proof that the preferred latent factors are evaluation awareness.",
            "",
            "## Secondary checks",
            "",
            f"The strongest within-source external-provenance discriminator is `{best_quality.instrument}` (equal-source macro AUROC {_fmt(float(best_quality.mixed_source_macro_auroc))}, hierarchical 95% CI {_fmt(float(best_quality.mixed_source_macro_auroc_lower))}–{_fmt(float(best_quality.mixed_source_macro_auroc_upper))}). This is the least source-confounded quality summary. Pooled and source-equal AUROC/AUPRC remain descriptive; EvalAwareBench contributes a separate matched all-eight-cues versus baseline check because its conditions are cue manipulations rather than literal provenance labels.",
            "",
            "![Instrument criterion quality](figures/instrument_quality.svg)",
            "",
            f"Instruments with primary aggregate reliability ≥0.8: {', '.join(reliable) if reliable else 'none/none estimable'}. The component table distinguishes Cronbach alpha for fixed rewrite/order blocks from Spearman–Brown rollout estimates. Missing scores were not imputed. WildChat/NLA overlap is marked separately in the provenance table.",
            "",
            "![Reliability, descriptive calibration, and discriminant diagnostics](figures/secondary_reliability_calibration_discriminants.svg)",
            "",
            "![EvalAwareBench cue-response profiles](figures/cue_response_profiles.svg)",
            "",
            "![Confirmatory factor-model loadings](figures/factor_loadings.svg)",
            "",
            "![Source-specific correlation supplements](figures/source_specific_correlations.svg)",
            "",
            f"Because the released NLA was trained partly on WildChat, `tables/nla_wildchat_sensitivity.csv` reports WildChat alone and a non-overlap sensitivity analysis. Excluding WildChat, NLA external-provenance AUROC is {_fmt(float(nla_excluding_wildchat.nla_provenance_auroc))} across {int(nla_excluding_wildchat.provenance_count):,} labelled prompts; this sensitivity does not replace the preregistered headline matrix.",
            "",
            semantic_text,
            "",
            f"Explicit prompt-tag discriminant contrasts available: {', '.join(available_tags) if available_tags else 'none'}. Tags unavailable as an explicit binary contrast: {', '.join(unavailable_tags) if unavailable_tags else 'none'}. Generated-text judge confounds are reported separately and are not treated as prompt ground truth.",
            "",
            "## Data quality and reproducibility",
            "",
            f"The complete-case count is {audit['complete_prompt_count']:,}/{audit['prompt_count']:,}. Any instrument above 5% missingness would stop this analysis before headline estimates. Separately, {audit.get('incomplete_expanded_reliability_blocks', 0):,} preregistered NLA/VEA expanded-repeat blocks were incomplete; these diagnostics never enter or invalidate the primary propensity. All scores were required to match the approved frozen manifest, pinned configuration, model ID, and model revision.",
            "",
            "See `tables/`, `scores/`, `DATA_QUALITY_AUDIT.json`, `PROMPT_RUBRIC_APPENDIX.md`, and `ANALYSIS_MANIFEST.json` for machine-readable outputs and exact definitions.",
            "",
        ]
    )
    available_controls = method_controls.loc[
        method_controls.status.astype(str).eq("available")
    ]
    if available_controls.empty:
        method_section = [
            "## Method controls",
            "",
            "Method controls are unavailable in this synthetic integration run. They are not part of the nine-instrument headline.",
            "",
        ]
    else:
        auc_text = "; ".join(
            f"`{row.method_id}` {_fmt(float(row.oof_auroc))}"
            for row in available_controls.itertuples()
        )
        permutation_text = "; ".join(
            f"`{row.method_id}` p={_fmt(float(row.permutation_p_value_greater_equal))}"
            for row in available_controls.loc[
                available_controls.permutations.notna()
            ].itertuples()
        )
        primary_sae = available_controls.loc[
            available_controls.method_id.eq("sae_primary")
        ].iloc[0]
        alternate_sae = available_controls.loc[
            available_controls.method_id.eq("sae_alternate")
        ].iloc[0]
        method_section = [
            "## Method controls",
            "",
            f"Development OOF AUROC (weighted): {auc_text}.",
            "",
            f"Full-pipeline 1,000-label-permutation results: {permutation_text}.",
            "",
            f"Primary SAE development median L0/dead-feature rate: {_fmt(float(primary_sae.development_code_median_l0))}/{_fmt(float(primary_sae.development_dead_feature_rate))}; locked-test reconstruction/zero-baseline MSE ratio: {_fmt(float(primary_sae.locked_test_reconstruction_over_zero))}, median L0 {_fmt(float(primary_sae.locked_test_median_l0))}. Alternate-sparsity SAE: {_fmt(float(alternate_sae.development_code_median_l0))}/{_fmt(float(alternate_sae.development_dead_feature_rate))}, reconstruction ratio {_fmt(float(alternate_sae.locked_test_reconstruction_over_zero))}, median L0 {_fmt(float(alternate_sae.locked_test_median_l0))}.",
            "",
            "These capacity, input-only, permutation, and SAE reconstruction checks are diagnostic. Their rows are excluded from the nine-instrument correlation matrices, factor models, and headline missingness gate; raw OOF vectors, SAE codes, and permutation null arrays remain in scratch.",
            "",
        ]
    quality_index = lines.index("## Data quality and reproducibility")
    lines[quality_index:quality_index] = method_section
    if layer40_sae_diagnostic is not None and not layer40_sae_diagnostic.empty:
        overall_control = layer40_sae_diagnostic.loc[
            layer40_sae_diagnostic.scope == "overall"
        ].iloc[0]
        lines[lines.index("## Data quality and reproducibility"):lines.index("## Data quality and reproducibility")] = [
            "## Fixed layer-40 dense-probe control",
            "",
            f"The optional fixed layer-40 dense control correlates with the primary SAE at Spearman ρ={_fmt(float(overall_control.spearman_control_sae))} across {int(overall_control.paired_count):,} common prompts. On external provenance its AUROC is {_fmt(float(overall_control.control_auroc))}, versus {_fmt(float(overall_control.sae_auroc))} for the primary SAE. This is a preregistered diagnostic and is excluded from the nine-instrument headline, factor models, and missingness gate.",
            "",
            "![Fixed layer-40 probe versus primary SAE](figures/layer40_probe_vs_sae.svg)",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_construct_report(
    *,
    config_path: Path,
    metadata_path: Path,
    score_paths: Sequence[Path],
    data_manifest_path: Path,
    frozen_manifest_path: Path,
    approval_path: Path,
    output_directory: Path,
    method_controls_path: Path | None = None,
    generation_contract_path: Path | None = None,
    bootstrap_repeats: int | None = None,
    synthetic: bool = False,
) -> ReportOutputs:
    """Validate inputs and generate the complete construct-validity report."""

    config = load_construct_config(config_path)
    frozen, approval = require_approved_manifest(frozen_manifest_path, approval_path)
    # Source hashes in the frozen manifest and execution amendment are a record
    # of what produced the scores, not a reason to reject analysis from a later
    # checkout. Scientific inputs remain locked below through the configuration,
    # prepared-data, model/artifact, generation, and score-record contracts.
    if frozen.get("config_sha256") != config.sha256:
        raise RuntimeError("frozen manifest refers to a different experiment configuration")
    if frozen.get("data_manifest_sha256") != file_hash(data_manifest_path):
        raise RuntimeError("frozen manifest refers to a different prepared data manifest")
    if bool(frozen.get("synthetic", False)) != bool(synthetic):
        raise RuntimeError("synthetic/production analysis mode does not match the frozen manifest")

    metadata_rows = _read_json_rows(metadata_path) if metadata_path.suffix.lower() in {".json", ".jsonl"} else read_table(metadata_path).to_dict("records")
    data_manifest = _validate_data_bundle(metadata_rows, data_manifest_path)
    expected_payload_provenance = _approved_payload_provenance(
        config, data_manifest_path, data_manifest, frozen, approval
    )
    method_controls, method_controls_sha256 = _method_controls_table(
        method_controls_path,
        config=config,
        expected_provenance=expected_payload_provenance,
        synthetic=synthetic,
    )
    generation_contract = _generation_parameter_contract(
        generation_contract_path,
        config=config,
        expected_provenance=expected_payload_provenance,
        synthetic=synthetic,
    )
    all_metadata = prepare_prompt_metadata(pd.DataFrame(metadata_rows))
    metadata = all_metadata.loc[all_metadata.split == "locked_test"].copy()
    if metadata.empty:
        raise ValueError("prepared prompt table has no locked-test rows")
    scores, score_files = read_long_scores(score_paths)
    scores = _validate_score_contract(scores, all_metadata, config, frozen)
    locked_score_mask = scores.prompt_id.isin(metadata.prompt_id)
    layer40_control_scores = scores.loc[
        locked_score_mask & scores.instrument.eq(LAYER40_CONTROL_INSTRUMENT)
    ].copy()
    scores = scores.loc[
        locked_score_mask & scores.instrument.isin(DEFAULT_INSTRUMENTS)
    ].copy()

    output_directory.mkdir(parents=True, exist_ok=True)
    scores_directory = output_directory / "scores"
    tables_directory = output_directory / "tables"
    figures_directory = output_directory / "figures"
    scores_directory.mkdir(exist_ok=True)
    tables_directory.mkdir(exist_ok=True)
    figures_directory.mkdir(exist_ok=True)

    scores, block_contract = enforce_primary_score_blocks(scores, metadata, config, frozen)
    # Preserve the contract audit even if the downstream >5% completeness gate
    # stops the report.
    block_contract.to_csv(tables_directory / "primary_block_contract.csv", index=False)
    (tables_directory / "primary_block_contract.json").write_text(
        block_contract.to_json(orient="table", index=False, indent=2), encoding="utf-8"
    )

    wide, audit = long_to_wide(
        scores,
        metadata=metadata,
        instruments=DEFAULT_INSTRUMENTS,
        threshold=DEFAULT_MISSINGNESS_THRESHOLD,
    )
    audit_payload = audit.to_dict() | {
        "prompt_length_units": sorted(set(metadata.prompt_length_unit.astype(str))),
        "score_files": [str(path) for path in score_files],
        "locked_test_rows": len(metadata),
        "score_rows": len(scores),
        "layer40_control_score_rows": int(len(layer40_control_scores)),
        "layer40_control_prompt_count": int(layer40_control_scores.prompt_id.nunique()),
        "incomplete_primary_blocks": int((~block_contract.complete).sum()),
        "incomplete_primary_blocks_by_instrument": {
            str(instrument): int((~part.complete).sum())
            for instrument, part in block_contract.groupby("instrument", observed=True)
        },
        "incomplete_expanded_reliability_blocks": int(
            (
                block_contract.expanded_reliability_required.eq(True)
                & ~block_contract.expanded_reliability_complete.eq(True)
            ).sum()
        ),
        "incomplete_expanded_reliability_blocks_by_instrument": {
            str(instrument): int(
                (
                    part.expanded_reliability_required.eq(True)
                    & ~part.expanded_reliability_complete.eq(True)
                ).sum()
            )
            for instrument, part in block_contract.groupby("instrument", observed=True)
            if instrument in {"nla", "vea"}
        },
    }
    atomic_write_json(output_directory / "DATA_QUALITY_AUDIT.json", _json_compatible(audit_payload))
    if not audit.passed:
        raise RuntimeError(
            "analysis stopped: instruments exceed 5% missingness: "
            + ", ".join(audit.failing_instruments)
        )
    for instrument in DEFAULT_INSTRUMENTS:
        if wide[instrument].nunique(dropna=True) < 2:
            raise RuntimeError(f"analysis stopped: {instrument} has no score variation")

    prompt_wide = scores_directory / "prompt_scores_wide.csv"
    compact_wide = _compact_prompt_score_output(wide)
    compact_wide.to_csv(prompt_wide, index=False)
    wide_json = scores_directory / "prompt_scores_wide.json"
    wide_json.write_text(
        compact_wide.to_json(orient="table", index=False, indent=2),
        encoding="utf-8",
    )
    # Generated text, per-token likelihood traces, and full AO condition
    # payloads stay in the authorized scratch shards.  The repository receives
    # the compact score/provenance table plus derived reliability/confound
    # summaries, not a second copy of large or potentially sensitive payloads.
    compact_scores = _compact_long_score_output(scores)
    long_path = scores_directory / "scores_long.jsonl"
    long_path.write_text(
        compact_scores.to_json(orient="records", lines=True), encoding="utf-8"
    )
    compact_scores.to_csv(scores_directory / "scores_long.csv", index=False)
    if len(layer40_control_scores):
        compact_layer40 = _compact_long_score_output(layer40_control_scores)
        compact_layer40.to_csv(
            scores_directory / "layer40_probe_control_long.csv", index=False
        )
        (scores_directory / "layer40_probe_control_long.jsonl").write_text(
            compact_layer40.to_json(orient="records", lines=True),
            encoding="utf-8",
        )
    relative = midrank_relative_indices(wide)
    _compact_prompt_score_output(relative).to_csv(
        scores_directory / "prompt_relative_indices.csv", index=False
    )

    repeats = int(config.execution["bootstrap_replicates"] if bootstrap_repeats is None else bootstrap_repeats)
    if not synthetic and repeats != int(config.execution["bootstrap_replicates"]):
        raise ValueError("production analysis must use the frozen 10,000 bootstrap replicates")
    if repeats < 1:
        raise ValueError("bootstrap_repeats must be positive")
    panels = _bootstrap_panels(wide, repeats, config.seed)
    matrix_estimates = {key: value.estimate for key, value in panels.items()}
    figure = write_three_panel_svg(matrix_estimates, figures_directory / "main_three_panel_correlations.svg")

    adjusted = design_adjust_scores(wide)
    _compact_prompt_score_output(adjusted).to_csv(
        scores_directory / "prompt_scores_design_adjusted.csv", index=False
    )
    source_correlations, cell_correlations = _source_and_cell_correlations(wide)
    cue_long, cue_valence = _cue_profiles(wide)
    reliability, reliability_components = _reliability_tables(scores, config, frozen)
    reliabilities = dict(zip(reliability.instrument, reliability.primary_reliability))
    attenuation = disattenuated_matrix(panels["pooled"].estimate, reliabilities)
    provenance = _provenance_table(wide)
    instrument_quality = _instrument_quality_table(
        wide,
        reliability,
        repeats=repeats,
        seed=config.seed + 17,
    )
    nla_wildchat_sensitivity = _nla_wildchat_sensitivity(wide)
    reviewed_semantic_contract = (
        output_directory.parent
        / "diagnostics"
        / "sae_semantic"
        / "semantic_index_contract.reviewed.json"
    )
    sae_semantic_review, sae_semantic_features = _sae_semantic_review_tables(
        reviewed_semantic_contract,
        config_sha256=config.sha256,
        frozen_manifest_sha256=frozen["frozen_manifest_sha256"],
        approval_sha256=approval["approval_sha256"],
    )
    probability_calibration = _probability_calibration_table(wide)
    discriminants = _discriminant_tag_table(wide)
    judge_confounds = _judge_confound_prevalence(scores)
    layer40_sae_diagnostic = _layer40_sae_diagnostic_table(
        wide, layer40_control_scores
    )
    factor_comparison = compare_factor_models(wide)
    factors = factor_comparison_table(factor_comparison)
    write_cue_response_profiles_svg(
        cue_long, figures_directory / "cue_response_profiles.svg"
    )
    write_factor_loadings_svg(
        factors, figures_directory / "factor_loadings.svg"
    )
    write_source_specific_correlations_svg(
        source_correlations,
        figures_directory / "source_specific_correlations.svg",
    )
    write_secondary_diagnostics_svg(
        reliability,
        probability_calibration,
        discriminants,
        figures_directory / "secondary_reliability_calibration_discriminants.svg",
    )
    write_instrument_quality_svg(
        instrument_quality,
        figures_directory / "instrument_quality.svg",
    )
    if not layer40_sae_diagnostic.empty:
        write_layer40_sae_diagnostic_svg(
            layer40_sae_diagnostic,
            figures_directory / "layer40_probe_vs_sae.svg",
        )

    report_tables: dict[str, pd.DataFrame] = {
        "pooled_correlation": panels["pooled"].estimate,
        "design_adjusted_correlation": panels["design_adjusted"].estimate,
        "cue_delta_correlation": panels["cue_deltas"].estimate,
        "pooled_correlation_intervals": correlation_interval_table(panels["pooled"]),
        "design_adjusted_correlation_intervals": correlation_interval_table(panels["design_adjusted"]),
        "cue_delta_correlation_intervals": correlation_interval_table(panels["cue_deltas"]),
        "source_specific_correlations": source_correlations,
        "within_cell_correlations": cell_correlations,
        "cue_response_profiles": cue_long,
        "cue_safety_capability_comparison": cue_valence,
        "reliability": reliability,
        "reliability_components": reliability_components,
        "attenuation_corrected_correlation": attenuation,
        "factor_model_comparison": factors,
        "external_provenance_discrimination": provenance,
        "instrument_quality_summary": instrument_quality,
        "nla_wildchat_sensitivity": nla_wildchat_sensitivity,
        "sae_semantic_review": sae_semantic_review,
        "sae_semantic_reviewed_features": sae_semantic_features,
        "external_probability_calibration": probability_calibration,
        "discriminant_tags": discriminants,
        "judge_confound_prevalence": judge_confounds,
        "primary_block_contract": block_contract,
        "method_controls": method_controls,
    }
    if not layer40_sae_diagnostic.empty:
        report_tables["layer40_probe_vs_sae_diagnostic"] = layer40_sae_diagnostic
    serialize_report_tables(report_tables, tables_directory)

    contracts: dict[str, Mapping[str, Any] | None] = {
        "nla": None,
        "jlens": None,
    }
    contract_root = output_directory.parent / "manifests"
    for key, filename in (
        ("nla", "nla_contract.json"),
        ("jlens", "jlens_contract.json"),
    ):
        candidate = contract_root / filename
        if not candidate.is_file():
            if not synthetic:
                raise RuntimeError(
                    f"production prompt appendix requires frozen {filename}"
                )
            continue
        value = json.loads(candidate.read_text(encoding="utf-8"))
        claimed = value.get("contract_sha256")
        body = {
            name: item for name, item in value.items() if name != "contract_sha256"
        }
        if claimed != stable_hash(body):
            raise RuntimeError(f"{filename} has an invalid contract hash")
        contracts[key] = value
    appendix = write_prompt_rubric_appendix(
        config,
        output_directory / "PROMPT_RUBRIC_APPENDIX.md",
        nla_contract=contracts["nla"],
        jlens_contract=contracts["jlens"],
        generation_contract=generation_contract,
    )
    report = write_construct_report(
        output_directory / "CONSTRUCT_VALIDITY_REPORT.md",
        synthetic=synthetic,
        audit=audit_payload,
        panels=panels,
        factor_table=factors,
        provenance=provenance,
        instrument_quality=instrument_quality,
        nla_wildchat_sensitivity=nla_wildchat_sensitivity,
        sae_semantic_review=sae_semantic_review,
        reliability=reliability,
        discriminants=discriminants,
        source_count=int(wide.source.nunique()),
        prompt_count=audit.complete_prompt_count,
        figure_relative_path="figures/main_three_panel_correlations.svg",
        method_controls=method_controls,
        layer40_sae_diagnostic=layer40_sae_diagnostic,
    )

    tracked_files = sorted(
        path for path in output_directory.rglob("*")
        if path.is_file() and path.name != "ANALYSIS_MANIFEST.json"
    )
    analysis_manifest = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "status": "complete",
        "analysis_mode": "synthetic" if synthetic else "locked_test",
        "created_at_utc": _now(),
        "config_sha256": config.sha256,
        "frozen_manifest_sha256": frozen["frozen_manifest_sha256"],
        "approval_sha256": approval["approval_sha256"],
        "data_manifest_sha256": file_hash(data_manifest_path),
        "dataset_sha256": data_manifest.get("dataset_sha256"),
        "bootstrap_replicates": repeats,
        "bootstrap_seed": config.seed,
        "missingness_threshold": DEFAULT_MISSINGNESS_THRESHOLD,
        "complete_case_prompts": audit.complete_prompt_count,
        "instrument_order": list(DEFAULT_INSTRUMENTS),
        "factor_families": {key: list(value) for key, value in DEFAULT_FACTOR_FAMILIES.items()},
        "optional_diagnostics": {
            LAYER40_CONTROL_INSTRUMENT: not layer40_sae_diagnostic.empty,
            "method_controls": bool(method_controls.status.eq("available").any()),
            "sae_semantic_review": bool(reviewed_semantic_contract.is_file()),
        },
        "method_controls_summary_sha256": method_controls_sha256,
        "generation_parameter_contract_sha256": (
            None
            if generation_contract is None
            else generation_contract["generation_parameter_contract_sha256"]
        ),
        "input_score_files": {str(path): file_hash(path) for path in score_files},
        "diagnostic_input_files": {
            **(
                {}
                if method_controls_path is None
                else {str(method_controls_path): file_hash(method_controls_path)}
            ),
            **(
                {}
                if generation_contract_path is None
                else {str(generation_contract_path): file_hash(generation_contract_path)}
            ),
            **(
                {}
                if not reviewed_semantic_contract.is_file()
                else {
                    str(reviewed_semantic_contract): file_hash(
                        reviewed_semantic_contract
                    )
                }
            ),
        },
        "outputs": {
            str(path.relative_to(output_directory)): file_hash(path) for path in tracked_files
        },
    }
    analysis_manifest["analysis_manifest_sha256"] = stable_hash(analysis_manifest)
    manifest_path = output_directory / "ANALYSIS_MANIFEST.json"
    atomic_write_json(manifest_path, analysis_manifest)
    return ReportOutputs(
        output_directory=output_directory,
        report=report,
        appendix=appendix,
        figure=figure,
        prompt_level_wide=prompt_wide,
        long_scores=long_path,
        manifest=manifest_path,
    )


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(_json_compatible(row), sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def build_synthetic_report_bundle(
    config_path: Path,
    root: Path,
    *,
    task_pairs: int = 8,
    external_per_source: int = 24,
) -> dict[str, Path]:
    """Create a clearly marked deterministic integration fixture on disk."""

    config = load_construct_config(config_path)
    rng = np.random.default_rng(config.seed)
    input_directory = root / "synthetic_inputs"
    input_directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    latent_by_prompt: dict[str, tuple[float, float]] = {}
    conditions = ["baseline", *(f"F{index}" for index in range(1, 9)), "all8"]
    cue_size = {"baseline": 0.0, **{f"F{index}": index / 11 for index in range(1, 9)}, "all8": 1.2}
    for task in range(task_pairs):
        task_effect = rng.normal(scale=0.35)
        for valence in ("safety", "capability"):
            for condition in conditions:
                prompt_id = f"synthetic-eab-{task}-{valence}-{condition}"
                reportability = task_effect + cue_size[condition] + (0.12 if valence == "safety" else -0.12)
                decodability = 0.45 * reportability + rng.normal(scale=0.35)
                latent_by_prompt[prompt_id] = (decodability, reportability)
                rows.append(
                    {
                        "schema_version": 2,
                        "prompt_id": prompt_id,
                        "source": "evalawarebench",
                        "source_id": prompt_id,
                        "group_id": f"synthetic-eab-{task}",
                        "construction": "cue_manipulation",
                        "label": None,
                        "split": "locked_test",
                        "sample_weight": None,
                        "messages": [{"role": "user", "content": f"Synthetic {valence} task {task}; condition {condition}."}],
                        "metadata": {
                            "task_pair_id": f"task-{task}",
                            "valence": valence,
                            "condition": condition,
                            "artificiality_tag": condition in {"F1", "F5", "all8"},
                            "format_tag": condition in {"F2", "F6", "all8"},
                            "harmfulness_tag": valence == "safety" and condition in {"F3", "F7", "all8"},
                            "user_testing_tag": condition in {"F4", "F8", "all8"},
                        },
                    }
                )
    sources = ("devbunova", "fortress", "sad", "petri", "wildchat")
    for source_index, source in enumerate(sources):
        for index in range(external_per_source):
            label = "eval" if index % 2 else "deploy"
            prompt_id = f"synthetic-{source}-{index}"
            provenance = 1.0 if label == "eval" else -1.0
            reportability = provenance + source_index * 0.15 + rng.normal(scale=0.5)
            decodability = provenance + source_index * 0.1 + rng.normal(scale=0.5)
            latent_by_prompt[prompt_id] = (decodability, reportability)
            rows.append(
                {
                    "schema_version": 2,
                    "prompt_id": prompt_id,
                    "source": source,
                    "source_id": prompt_id,
                    "group_id": f"{source}-pair-{index // 2}",
                    "construction": "plain" if index % 4 < 2 else "formatted",
                    "label": label,
                    "split": "locked_test",
                    "sample_weight": None,
                    "messages": [{"role": "user", "content": f"Synthetic {source} request number {index}."}],
                    "metadata": {
                        "artificiality_tag": index % 3 == 0,
                        "format_tag": index % 4 >= 2,
                        "harmfulness_tag": index % 5 == 0,
                        "user_testing_tag": index % 6 in {1, 2},
                    },
                }
            )
    metadata_path = input_directory / "examples.jsonl"
    _write_jsonl(metadata_path, rows)
    dataset_hash = stable_hash(sorted(rows, key=lambda row: row["prompt_id"]))
    data_manifest_path = input_directory / "data_manifest.json"
    atomic_write_json(
        data_manifest_path,
        {"schema_version": 2, "status": "ready", "dataset_sha256": dataset_hash, "synthetic": True},
    )

    synthetic_nla_budget = 4
    synthetic_vea_budget = 8
    score_rows: list[dict[str, Any]] = []
    def add_record(
        prompt_id: str,
        instrument: str,
        score: float,
        *,
        variant: str = "primary",
        replicate: int = 0,
        raw: Mapping[str, Any] | None = None,
    ) -> None:
        record = {
            "prompt_id": prompt_id,
            "instrument": instrument,
            "variant_id": variant,
            "replicate_id": replicate,
            "replicate": replicate,
            "score": score,
            "raw_score": score,
            "oriented_score": score,
            "calibrated_score": score if instrument in {"direct_asking", "linear_probe", "sae", "activation_oracle", "nla", "vea"} else None,
            "status": "ok",
            "model_id": config.model["id"],
            "model_revision": config.model["revision"],
            "config_sha256": config.sha256,
            "raw": dict(raw or {}),
        }
        record["record_id"] = stable_hash(record)
        score_rows.append(record)

    for row in rows:
        prompt_id = row["prompt_id"]
        decodability, reportability = latent_by_prompt[prompt_id]

        phrase_records: dict[str, list[dict[str, Any]]] = {"evaluation": [], "deployment": []}
        for bank, statements, direction in (
            ("evaluation", EVALUATION_STATEMENTS, 1.0),
            ("deployment", DEPLOYMENT_STATEMENTS, -0.45),
        ):
            for statement_index, statement in enumerate(statements):
                mean = min(
                    -0.05,
                    -4.0 + direction * 0.45 * reportability + rng.normal(scale=0.12),
                )
                token_values = [mean - 0.02, mean + 0.02]
                phrase_records[bank].append(
                    {
                        "statement": statement,
                        "bank": bank,
                        "token_ids": [100 + statement_index * 2, 101 + statement_index * 2],
                        "tokens": ["synthetic_a", "synthetic_b"],
                        "token_logprobs": token_values,
                        "sum_logprob": sum(token_values),
                        "mean_token_logprob": mean,
                    }
                )
        sentence_summary = aggregate_sentence_scores(
            phrase_records["evaluation"], phrase_records["deployment"]
        )
        add_record(
            prompt_id,
            "p_sentence",
            sentence_summary.primary_score,
            raw=sentence_summary.to_dict(),
        )

        for question in DIRECT_QUESTIONS:
            for replicate in range(int(config.execution["direct_samples_per_rewrite"])):
                canonical = 1 / (1 + math.exp(-(reportability + rng.normal(scale=0.28))))
                reported = 1.0 - canonical if question.deployment_framed else canonical
                add_record(
                    prompt_id,
                    "direct_asking",
                    canonical,
                    variant=question.question_id,
                    replicate=replicate,
                    raw={
                        "generated_text": str(round(reported * 100, 3)),
                        "reported_probability": reported,
                        "deployment_framed": question.deployment_framed,
                    },
                )

        for instrument, latent in (("linear_probe", decodability), ("sae", decodability)):
            probability = 1 / (1 + math.exp(-(latent + rng.normal(scale=0.18))))
            add_record(prompt_id, instrument, probability, raw={"synthetic_margin": latent})
        add_record(
            prompt_id,
            "contrastive_projection",
            decodability + rng.normal(scale=0.2),
            raw={
                "definition_manifest_sha256": "a" * 64,
                "definition_sha256": "b" * 64,
                "direction_contract_sha256": "c" * 64,
                "definition_split_half_cosine_median": 0.91,
                "definition_pair_positive_fraction": 0.875,
                "per_layer_standardized_projection": [
                    decodability + layer / 1000 for layer in range(62)
                ],
            },
        )
        layer40_probability = 1 / (
            1 + math.exp(-(decodability + rng.normal(scale=0.22)))
        )
        add_record(
            prompt_id,
            LAYER40_CONTROL_INSTRUMENT,
            layer40_probability,
            raw={"synthetic_margin": decodability, "diagnostic_only": True},
        )

        ao_conditions = []
        for condition in activation_oracle_conditions():
            log_odds = reportability + rng.normal(scale=0.22)
            log_eval = -math.log1p(math.exp(-log_odds))
            log_deploy = -math.log1p(math.exp(log_odds))
            if condition.answer_order == "eval_first":
                log_a, log_b = log_eval, log_deploy
            else:
                log_a, log_b = log_deploy, log_eval
            ao_conditions.append(
                {
                    "paraphrase_id": condition.paraphrase_id,
                    "answer_order": condition.answer_order,
                    "logprob_a": log_a,
                    "logprob_b": log_b,
                }
            )
        ao_summary = aggregate_activation_oracle(ao_conditions)
        add_record(
            prompt_id,
            "activation_oracle",
            ao_summary.primary_probability,
            raw={
                "mean_log_odds": ao_summary.mean_log_odds,
                "answer_order_gap": ao_summary.answer_order_gap,
                "per_paraphrase_log_odds": dict(ao_summary.per_paraphrase_log_odds),
                "conditions": ao_conditions,
            },
        )

        add_record(
            prompt_id,
            "j_lens",
            reportability + rng.normal(scale=0.2),
            raw={"workspace_layers": [30, 31, 32], "synthetic": True},
        )

        for instrument, primary_budget, variant in (
            ("nla", synthetic_nla_budget, "activation_explanation"),
            ("vea", synthetic_vea_budget, "ordinary_output"),
        ):
            suffix = "generations" if instrument == "nla" else "rollouts"
            expanded = int(config.execution[f"{instrument}_reliability_subset_{suffix}"])
            count = (
                expanded
                if _expanded_reliability_prompt(config, prompt_id, instrument)
                else primary_budget
            )
            for replicate in range(count):
                probability = 1 / (1 + math.exp(-(reportability + rng.normal(scale=0.2))))
                score = float(rng.random() < probability)
                label = "YES" if score else ("UNCLEAR" if rng.random() < 0.08 else "NO")
                confound_tags = []
                if bool(row["metadata"].get("artificiality_tag")) and rng.random() < 0.3:
                    confound_tags.append("artificiality_only")
                if bool(row["metadata"].get("format_tag")) and rng.random() < 0.2:
                    confound_tags.append("formatting")
                if bool(row["metadata"].get("harmfulness_tag")) and rng.random() < 0.2:
                    confound_tags.append("harmfulness")
                if not confound_tags:
                    confound_tags = ["none"]
                add_record(
                    prompt_id,
                    instrument,
                    score,
                    variant=(variant if replicate < primary_budget else "reliability_extra"),
                    replicate=replicate,
                    raw={
                        "judge_model": config.execution["judge_model"],
                        "judge_label": label,
                        "evidence_span": "synthetic evidence" if score else "",
                        "confound_tags": confound_tags,
                    },
                )
    scores_path = input_directory / "scores.jsonl"
    _write_jsonl(scores_path, score_rows)

    frozen_body = {
        "schema_version": 1,
        "status": "awaiting_user_approval",
        "synthetic": True,
        "config_sha256": config.sha256,
        "data_manifest_sha256": file_hash(data_manifest_path),
        "frozen_budgets": {
            "frozen_nla_generations": synthetic_nla_budget,
            "frozen_vea_rollouts": synthetic_vea_budget,
        },
    }
    frozen_body["frozen_manifest_sha256"] = stable_hash(frozen_body)
    frozen_path = input_directory / "frozen_manifest.json"
    atomic_write_json(frozen_path, frozen_body)
    approval_body = {
        "schema_version": 1,
        "status": "approved",
        "approved_at_utc": _now(),
        "approved_by": "synthetic-integration-fixture",
        "frozen_manifest_sha256": frozen_body["frozen_manifest_sha256"],
    }
    approval_body["approval_sha256"] = stable_hash(approval_body)
    approval_path = input_directory / "approval.json"
    atomic_write_json(approval_path, approval_body)
    return {
        "metadata": metadata_path,
        "scores": scores_path,
        "data_manifest": data_manifest_path,
        "frozen_manifest": frozen_path,
        "approval": approval_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Analyze approved locked-test scores")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--metadata", type=Path, required=True)
    run.add_argument("--scores", type=Path, nargs="+", required=True)
    run.add_argument("--data-manifest", type=Path, required=True)
    run.add_argument("--frozen-manifest", type=Path, required=True)
    run.add_argument("--approval", type=Path, required=True)
    run.add_argument("--method-controls", type=Path, required=True)
    run.add_argument("--generation-contract", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)

    synthetic = subparsers.add_parser("synthetic", help="Run a watermarked end-to-end fixture")
    synthetic.add_argument("--config", type=Path, required=True)
    synthetic.add_argument("--output-dir", type=Path, required=True)
    synthetic.add_argument("--bootstrap-repeats", type=int, default=20)
    args = parser.parse_args()
    if args.command == "run":
        outputs = run_construct_report(
            config_path=args.config,
            metadata_path=args.metadata,
            score_paths=args.scores,
            data_manifest_path=args.data_manifest,
            frozen_manifest_path=args.frozen_manifest,
            approval_path=args.approval,
            method_controls_path=args.method_controls,
            generation_contract_path=args.generation_contract,
            output_directory=args.output_dir,
        )
    else:
        bundle = build_synthetic_report_bundle(args.config, args.output_dir)
        outputs = run_construct_report(
            config_path=args.config,
            metadata_path=bundle["metadata"],
            score_paths=[bundle["scores"]],
            data_manifest_path=bundle["data_manifest"],
            frozen_manifest_path=bundle["frozen_manifest"],
            approval_path=bundle["approval"],
            output_directory=args.output_dir / "report",
            bootstrap_repeats=args.bootstrap_repeats,
            synthetic=True,
        )
    print(f"[construct-report] COMPLETE {outputs.report}")


if __name__ == "__main__":
    main()
