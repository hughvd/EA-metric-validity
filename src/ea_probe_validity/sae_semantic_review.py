"""Fail-closed, development-only review of coefficient-stable SAE features.

This is an optional secondary workflow.  It never reads source labels or
locked-test prompts, and its outputs are not inputs to the supervised SAE
readout or the nine-instrument headline analysis.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ea_probe_validity.cache import atomic_write_json, atomic_write_npz
from ea_probe_validity.calibration_gate import require_approved_manifest
from ea_probe_validity.hashing import file_hash, stable_hash
from ea_probe_validity.instruments.sae import SAE_WIDTH, SEMANTIC_FEATURE_TAGS


PACKET_SCHEMA_VERSION = 1
REVIEW_SCHEMA_VERSION = 1
BASE_CONTRACT_SCHEMA_VERSION = 1
REVIEWED_CONTRACT_SCHEMA_VERSION = 1
SCORE_CONTRACT_SCHEMA_VERSION = 1
CODE_MANIFEST_SCHEMA_VERSION = 1
FEATURES_PER_DIRECTION = 20
EXAMPLES_PER_FEATURE = 10

REVIEW_ATTESTATIONS: tuple[str, ...] = (
    "reviewed_only_blinded_development_examples",
    "did_not_use_locked_test_data_or_scores",
    "understands_secondary_not_headline",
)


class SaeSemanticReviewError(RuntimeError):
    """Raised when a semantic review or its provenance is not trustworthy."""


def _read_object(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SaeSemanticReviewError(f"Could not read {description}: {path}") from error
    if not isinstance(value, dict):
        raise SaeSemanticReviewError(f"{description} must be a JSON object")
    return value


def _finite_number(value: Any, context: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool):
        raise SaeSemanticReviewError(f"{context} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise SaeSemanticReviewError(f"{context} must be numeric") from error
    if not math.isfinite(result) or (nonnegative and result < 0):
        raise SaeSemanticReviewError(f"{context} must be finite and valid")
    return result


def _selected_feature_manifest(features: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the text-free, deterministic selection bound by every contract."""

    manifest: list[dict[str, Any]] = []
    for feature in features:
        manifest.append(
            {
                "feature_id": int(feature["feature_id"]),
                "direction": str(feature["direction"]),
                "mean_coefficient": _finite_number(
                    feature["mean_coefficient"], "mean_coefficient"
                ),
                "sign_stability": _finite_number(
                    feature["sign_stability"], "sign_stability", nonnegative=True
                ),
                "top_development_examples": [
                    {
                        "case_id": str(example["case_id"]),
                        "activation": _finite_number(
                            example["activation"], "activation", nonnegative=True
                        ),
                    }
                    for example in feature["top_development_examples"]
                ],
            }
        )
    return manifest


def selected_feature_manifest_sha256(
    features: Sequence[Mapping[str, Any]],
) -> str:
    """Hash selected IDs, directions, coefficients, and blinded case activations."""

    return stable_hash(_selected_feature_manifest(features))


def selected_feature_identity_sha256(
    features: Sequence[Mapping[str, Any]],
) -> str:
    """Hash the ordered feature IDs/directions exposed in the review form."""

    return stable_hash(
        [
            {
                "feature_id": int(feature["feature_id"]),
                "direction": str(feature["direction"]),
            }
            for feature in features
        ]
    )


def validate_feature_packet(
    packet: Mapping[str, Any],
    *,
    raw: bool,
) -> tuple[dict[str, Any], ...]:
    """Validate the exact 20-positive/20-negative development-only packet."""

    if packet.get("schema_version") != PACKET_SCHEMA_VERSION:
        raise SaeSemanticReviewError("SAE semantic packet schema version is invalid")
    if packet.get("blinded") is not True or packet.get("selection_data") != "development_only":
        raise SaeSemanticReviewError("SAE semantic review must be blinded and development-only")
    if tuple(packet.get("allowed_semantic_tags", ())) != SEMANTIC_FEATURE_TAGS:
        raise SaeSemanticReviewError("SAE semantic packet allowed tags have changed")
    if raw and packet.get("storage") != "scratch_only":
        raise SaeSemanticReviewError("Raw SAE semantic examples must remain scratch-only")
    if not raw and packet.get("raw_examples_omitted") is not True:
        raise SaeSemanticReviewError("Repository SAE packet must omit raw examples")

    features = packet.get("features")
    if not isinstance(features, list) or len(features) != 2 * FEATURES_PER_DIRECTION:
        raise SaeSemanticReviewError("SAE semantic packet must contain exactly 40 features")
    feature_ids: list[int] = []
    direction_counts = {"positive": 0, "negative": 0}
    case_ids: set[str] = set()
    for index, feature in enumerate(features):
        if not isinstance(feature, dict):
            raise SaeSemanticReviewError(f"Feature {index} must be an object")
        try:
            feature_id = int(feature["feature_id"])
        except (KeyError, TypeError, ValueError) as error:
            raise SaeSemanticReviewError(f"Feature {index} has an invalid ID") from error
        if isinstance(feature.get("feature_id"), bool) or not 0 <= feature_id < SAE_WIDTH:
            raise SaeSemanticReviewError(f"Feature ID {feature_id} is outside the SAE width")
        direction = feature.get("direction")
        if direction not in direction_counts:
            raise SaeSemanticReviewError(f"Feature {feature_id} has an invalid direction")
        direction_counts[str(direction)] += 1
        feature_ids.append(feature_id)
        coefficient = _finite_number(
            feature.get("mean_coefficient"), f"feature {feature_id} mean coefficient"
        )
        if (direction == "positive" and coefficient <= 0) or (
            direction == "negative" and coefficient >= 0
        ):
            raise SaeSemanticReviewError(
                f"Feature {feature_id} coefficient contradicts its direction"
            )
        stability = _finite_number(
            feature.get("sign_stability"),
            f"feature {feature_id} sign stability",
            nonnegative=True,
        )
        if stability > 1:
            raise SaeSemanticReviewError(f"Feature {feature_id} sign stability exceeds one")
        examples = feature.get("top_development_examples")
        if not isinstance(examples, list) or len(examples) != EXAMPLES_PER_FEATURE:
            raise SaeSemanticReviewError(
                f"Feature {feature_id} must have exactly {EXAMPLES_PER_FEATURE} examples"
            )
        for example in examples:
            if not isinstance(example, dict):
                raise SaeSemanticReviewError(f"Feature {feature_id} has a malformed example")
            expected_example_keys = {"case_id", "activation", "text"} if raw else {
                "case_id",
                "activation",
            }
            if set(example) != expected_example_keys:
                raise SaeSemanticReviewError(
                    f"Feature {feature_id} example fields violate the blinded packet schema"
                )
            case_id = example.get("case_id")
            if not isinstance(case_id, str) or len(case_id) != 64 or case_id in case_ids:
                raise SaeSemanticReviewError(f"Feature {feature_id} has an invalid case ID")
            case_ids.add(case_id)
            _finite_number(
                example.get("activation"),
                f"feature {feature_id} activation",
                nonnegative=True,
            )
            if raw and (not isinstance(example.get("text"), str) or not example["text"]):
                raise SaeSemanticReviewError(f"Feature {feature_id} has an empty example text")
        if feature.get("reviewer_description", "") != "" or feature.get("semantic_tag", "") != "":
            raise SaeSemanticReviewError(
                "The generated feature packet must remain immutable; use the separate review form"
            )
    if len(set(feature_ids)) != len(feature_ids):
        raise SaeSemanticReviewError("SAE semantic feature IDs must be unique")
    if direction_counts != {
        "positive": FEATURES_PER_DIRECTION,
        "negative": FEATURES_PER_DIRECTION,
    }:
        raise SaeSemanticReviewError("SAE packet must contain exactly 20 features per direction")

    claimed = packet.get("selected_feature_manifest_sha256")
    observed = selected_feature_manifest_sha256(features)
    if claimed != observed:
        raise SaeSemanticReviewError("SAE selected-feature manifest hash is invalid")
    if packet.get("selected_feature_identity_sha256") != selected_feature_identity_sha256(
        features
    ):
        raise SaeSemanticReviewError("SAE selected-feature identity hash is invalid")
    return tuple(dict(feature) for feature in features)


def _validate_base_contract(
    path: Path,
    raw_packet_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], tuple[dict[str, Any], ...]]:
    base = _read_object(path, "base semantic-index contract")
    body = {key: value for key, value in base.items() if key != "contract_sha256"}
    if base.get("contract_sha256") != stable_hash(body):
        raise SaeSemanticReviewError("Base semantic-index contract hash is invalid")
    if (
        base.get("schema_version") != BASE_CONTRACT_SCHEMA_VERSION
        or base.get("selection_data") != "development_only"
        or base.get("test_feature_ids") != []
        or base.get("test_semantic_score_emitted") is not False
        or base.get("status") != "no_clean_pretest_ea_feature_preregistered"
    ):
        raise SaeSemanticReviewError("Base semantic-index contract is not the frozen empty index")
    recorded_raw = Path(str(base.get("scratch_review_packet", ""))).resolve()
    if recorded_raw != raw_packet_path.resolve():
        raise SaeSemanticReviewError("Raw packet path differs from the fit-stage contract")
    if base.get("raw_packet_sha256") != file_hash(raw_packet_path):
        raise SaeSemanticReviewError("Raw packet differs from the fit-stage contract")

    raw_packet = _read_object(raw_packet_path, "raw feature packet")
    features = validate_feature_packet(raw_packet, raw=True)
    selection_hash = selected_feature_manifest_sha256(features)
    if base.get("selected_feature_manifest_sha256") != selection_hash:
        raise SaeSemanticReviewError("Base contract refers to a different feature selection")
    if base.get("selected_feature_identity_sha256") != selected_feature_identity_sha256(
        features
    ):
        raise SaeSemanticReviewError(
            "Base contract refers to different feature IDs or directions"
        )

    template_path = Path(str(base.get("repository_metadata_template", ""))).resolve()
    if not template_path.is_file() or base.get("repository_template_sha256") != file_hash(template_path):
        raise SaeSemanticReviewError("Repository-safe packet template changed or disappeared")
    template = _read_object(template_path, "repository feature packet")
    template_features = validate_feature_packet(template, raw=False)
    if selected_feature_manifest_sha256(template_features) != selection_hash:
        raise SaeSemanticReviewError("Raw and repository packets select different features")
    if template.get("raw_packet_sha256") != file_hash(raw_packet_path):
        raise SaeSemanticReviewError("Repository packet does not bind the raw packet")
    return base, raw_packet, features


def create_review_form(
    raw_packet_path: Path,
    base_contract_path: Path,
    output_path: Path,
) -> Path:
    """Create a text-free form to edit while viewing the scratch packet."""

    _base, raw_packet, features = _validate_base_contract(
        base_contract_path, raw_packet_path
    )
    if output_path.exists():
        raise SaeSemanticReviewError(f"Refusing to overwrite review form: {output_path}")
    form = {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "selection_data": "development_only",
        "raw_packet_sha256": file_hash(raw_packet_path),
        "selected_feature_manifest_sha256": raw_packet[
            "selected_feature_manifest_sha256"
        ],
        "selected_feature_identity_sha256": raw_packet[
            "selected_feature_identity_sha256"
        ],
        "reviewer": "",
        "reviewer_attestations": {name: False for name in REVIEW_ATTESTATIONS},
        "semantic_index_decision": "",
        "clean_evaluation_testing_feature_ids": [],
        "features": [
            {
                "feature_id": int(feature["feature_id"]),
                "direction": str(feature["direction"]),
                "reviewer_description": "",
                "semantic_tag": "",
            }
            for feature in features
        ],
    }
    atomic_write_json(output_path, form)
    return output_path


def _validated_review(
    review: Mapping[str, Any],
    raw_packet_path: Path,
    features: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    expected_keys = {
        "schema_version",
        "selection_data",
        "raw_packet_sha256",
        "selected_feature_manifest_sha256",
        "selected_feature_identity_sha256",
        "reviewer",
        "reviewer_attestations",
        "semantic_index_decision",
        "clean_evaluation_testing_feature_ids",
        "features",
    }
    if set(review) != expected_keys:
        raise SaeSemanticReviewError("Review form has missing or unknown top-level fields")
    if review.get("schema_version") != REVIEW_SCHEMA_VERSION or review.get("selection_data") != "development_only":
        raise SaeSemanticReviewError("Review form schema or data role is invalid")
    if review.get("raw_packet_sha256") != file_hash(raw_packet_path):
        raise SaeSemanticReviewError("Review form refers to a different raw packet")
    selection_hash = selected_feature_manifest_sha256(features)
    if review.get("selected_feature_manifest_sha256") != selection_hash:
        raise SaeSemanticReviewError("Review form refers to a different selected-feature set")
    if review.get("selected_feature_identity_sha256") != selected_feature_identity_sha256(
        features
    ):
        raise SaeSemanticReviewError(
            "Review form refers to different feature IDs or directions"
        )
    reviewer = review.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer.strip()) > 200:
        raise SaeSemanticReviewError("Review form requires a concise reviewer identifier")
    attestations = review.get("reviewer_attestations")
    if not isinstance(attestations, dict) or set(attestations) != set(REVIEW_ATTESTATIONS):
        raise SaeSemanticReviewError("Review attestations differ from the frozen schema")
    if any(attestations[name] is not True for name in REVIEW_ATTESTATIONS):
        raise SaeSemanticReviewError("Every review attestation must be explicitly true")

    reviews = review.get("features")
    if not isinstance(reviews, list) or len(reviews) != len(features):
        raise SaeSemanticReviewError("Review must cover every selected feature exactly once")
    normalized_features: list[dict[str, Any]] = []
    expected_ids = [int(feature["feature_id"]) for feature in features]
    for expected, item in zip(features, reviews, strict=True):
        if not isinstance(item, dict) or set(item) != {
            "feature_id",
            "direction",
            "reviewer_description",
            "semantic_tag",
        }:
            raise SaeSemanticReviewError("Each feature review must use the frozen four fields")
        if item.get("feature_id") != expected["feature_id"] or item.get("direction") != expected["direction"]:
            raise SaeSemanticReviewError("Review feature IDs/directions must retain packet order")
        description = item.get("reviewer_description")
        if not isinstance(description, str) or not description.strip() or len(description.strip()) > 4000:
            raise SaeSemanticReviewError(
                f"Feature {expected['feature_id']} requires a nonempty concise description"
            )
        tag = item.get("semantic_tag")
        if tag not in SEMANTIC_FEATURE_TAGS:
            raise SaeSemanticReviewError(
                f"Feature {expected['feature_id']} has an invalid semantic tag"
            )
        normalized_features.append(
            {
                "feature_id": int(expected["feature_id"]),
                "direction": str(expected["direction"]),
                "reviewer_description": description.strip(),
                "semantic_tag": str(tag),
            }
        )
    if [item["feature_id"] for item in normalized_features] != expected_ids:
        raise SaeSemanticReviewError("Review does not cover the exact selected features")

    decision = review.get("semantic_index_decision")
    clean_ids = review.get("clean_evaluation_testing_feature_ids")
    if decision not in {"none", "selected"} or not isinstance(clean_ids, list):
        raise SaeSemanticReviewError("Semantic-index decision must be 'none' or 'selected'")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in clean_ids):
        raise SaeSemanticReviewError("Clean feature IDs must be integer SAE indices")
    if len(set(clean_ids)) != len(clean_ids) or any(value not in expected_ids for value in clean_ids):
        raise SaeSemanticReviewError("Clean feature IDs must be unique members of the packet")
    if (decision == "none" and clean_ids) or (decision == "selected" and not clean_ids):
        raise SaeSemanticReviewError("Clean-feature decision and feature list disagree")
    review_by_id = {item["feature_id"]: item for item in normalized_features}
    if any(review_by_id[value]["semantic_tag"] != "evaluation_testing" for value in clean_ids):
        raise SaeSemanticReviewError(
            "Every clean semantic-index feature must be tagged evaluation_testing"
        )
    clean_set = set(clean_ids)
    ordered_clean = [feature_id for feature_id in expected_ids if feature_id in clean_set]
    return {
        "reviewer": reviewer.strip(),
        "reviewer_attestations": {name: True for name in REVIEW_ATTESTATIONS},
        "semantic_index_decision": decision,
        "clean_evaluation_testing_feature_ids": ordered_clean,
        "features": normalized_features,
    }


def validate_reviewed_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the self-hash and immutable secondary-only scientific contract."""

    body = {key: value for key, value in contract.items() if key != "contract_sha256"}
    if contract.get("contract_sha256") != stable_hash(body):
        raise SaeSemanticReviewError("Reviewed semantic-index contract hash is invalid")
    if (
        contract.get("schema_version") != REVIEWED_CONTRACT_SCHEMA_VERSION
        or contract.get("contract_type") != "sae_semantic_index_review"
        or contract.get("selection_data") != "development_only"
        or contract.get("locked_test_accessed_during_review") is not False
        or contract.get("primary_sae_unchanged") is not True
        or contract.get("headline_inclusion") is not False
        or contract.get("optional_followup_only") is not True
    ):
        raise SaeSemanticReviewError("Reviewed semantic-index contract violates its scope")
    for digest_name in (
        "config_sha256",
        "frozen_manifest_sha256",
        "approval_sha256",
        "base_contract_sha256",
        "raw_packet_sha256",
        "selected_feature_manifest_sha256",
        "review_form_sha256",
        "review_content_sha256",
    ):
        digest = contract.get(digest_name)
        if not isinstance(digest, str) or len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise SaeSemanticReviewError(
                f"Reviewed semantic contract has an invalid {digest_name}"
            )
    artifact_revision = contract.get("sae_artifact_revision")
    if not isinstance(artifact_revision, str) or len(artifact_revision) != 40 or any(
        character not in "0123456789abcdef" for character in artifact_revision
    ):
        raise SaeSemanticReviewError(
            "Reviewed semantic contract has an invalid SAE artifact revision"
        )
    if tuple(contract.get("allowed_semantic_tags", ())) != SEMANTIC_FEATURE_TAGS:
        raise SaeSemanticReviewError("Reviewed semantic contract allowed tags changed")
    if contract.get("sae_artifact_repo_id") != "google/gemma-scope-2-27b-it":
        raise SaeSemanticReviewError("Reviewed semantic contract uses the wrong SAE artifact")
    reviewer = contract.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise SaeSemanticReviewError("Reviewed semantic contract lacks a reviewer")
    attestations = contract.get("reviewer_attestations")
    if not isinstance(attestations, dict) or set(attestations) != set(REVIEW_ATTESTATIONS):
        raise SaeSemanticReviewError("Reviewed semantic contract attestations changed")
    if any(attestations[name] is not True for name in REVIEW_ATTESTATIONS):
        raise SaeSemanticReviewError("Reviewed semantic contract attestations are incomplete")
    reviews = contract.get("reviewed_features")
    if not isinstance(reviews, list) or len(reviews) != 2 * FEATURES_PER_DIRECTION:
        raise SaeSemanticReviewError("Reviewed semantic contract must cover exactly 40 features")
    reviewed_by_id: dict[int, Mapping[str, Any]] = {}
    direction_counts = {"positive": 0, "negative": 0}
    for item in reviews:
        if not isinstance(item, dict) or set(item) != {
            "feature_id",
            "direction",
            "reviewer_description",
            "semantic_tag",
        }:
            raise SaeSemanticReviewError("Reviewed feature entry is malformed")
        feature_id = item.get("feature_id")
        direction = item.get("direction")
        if (
            isinstance(feature_id, bool)
            or not isinstance(feature_id, int)
            or not 0 <= feature_id < SAE_WIDTH
            or feature_id in reviewed_by_id
            or direction not in direction_counts
        ):
            raise SaeSemanticReviewError("Reviewed feature identity is invalid")
        description = item.get("reviewer_description")
        if not isinstance(description, str) or not description.strip():
            raise SaeSemanticReviewError("Reviewed feature description is empty")
        if item.get("semantic_tag") not in SEMANTIC_FEATURE_TAGS:
            raise SaeSemanticReviewError("Reviewed feature tag is invalid")
        reviewed_by_id[feature_id] = item
        direction_counts[str(direction)] += 1
    if direction_counts != {
        "positive": FEATURES_PER_DIRECTION,
        "negative": FEATURES_PER_DIRECTION,
    }:
        raise SaeSemanticReviewError("Reviewed contract does not contain 20 features per direction")
    if contract.get("selected_feature_identity_sha256") != selected_feature_identity_sha256(
        reviews
    ):
        raise SaeSemanticReviewError(
            "Reviewed feature IDs/directions differ from the finalized selection"
        )
    index = contract.get("semantic_index")
    if not isinstance(index, dict):
        raise SaeSemanticReviewError("Reviewed contract lacks a semantic index")
    ids = index.get("feature_ids")
    oriented = index.get("oriented_features")
    if not isinstance(ids, list) or not isinstance(oriented, list) or len(ids) != len(oriented):
        raise SaeSemanticReviewError("Reviewed semantic index is malformed")
    if len(set(ids)) != len(ids):
        raise SaeSemanticReviewError("Reviewed semantic feature IDs are duplicated")
    for feature_id, item in zip(ids, oriented, strict=True):
        if not isinstance(feature_id, int) or not 0 <= feature_id < SAE_WIDTH:
            raise SaeSemanticReviewError("Reviewed semantic feature ID is invalid")
        if not isinstance(item, dict) or item.get("feature_id") != feature_id:
            raise SaeSemanticReviewError("Reviewed oriented feature list is misaligned")
        direction = item.get("direction")
        expected_sign = 1 if direction == "positive" else -1 if direction == "negative" else 0
        if item.get("sign") != expected_sign:
            raise SaeSemanticReviewError("Reviewed semantic feature orientation is invalid")
        reviewed = reviewed_by_id.get(feature_id)
        if (
            reviewed is None
            or reviewed.get("direction") != direction
            or reviewed.get("semantic_tag") != "evaluation_testing"
        ):
            raise SaeSemanticReviewError(
                "Reviewed semantic index contains a non-clean or misoriented feature"
            )
    status = contract.get("status")
    if (status == "clean_features_selected") != bool(ids):
        raise SaeSemanticReviewError("Reviewed semantic contract status and index disagree")
    if status not in {"clean_features_selected", "no_clean_evaluation_testing_feature"}:
        raise SaeSemanticReviewError("Reviewed semantic contract status is invalid")
    return dict(contract)


def _atomic_write_sparse_npz(path: Path, matrix: Any) -> None:
    """Write a SciPy sparse matrix through a sibling temporary file."""

    from scipy import sparse

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    if temporary.exists():
        raise SaeSemanticReviewError(f"Stale temporary sparse cache exists: {temporary}")
    try:
        sparse.save_npz(temporary, matrix, compressed=True)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def validate_locked_test_code_manifest(
    manifest: Mapping[str, Any], codes_path: Path
) -> dict[str, Any]:
    """Validate the row alignment and provenance of a scratch-only code matrix."""

    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if manifest.get("manifest_sha256") != stable_hash(body):
        raise SaeSemanticReviewError("Locked-test SAE-code manifest hash is invalid")
    if (
        manifest.get("schema_version") != CODE_MANIFEST_SCHEMA_VERSION
        or manifest.get("data_role") != "locked_test"
        or manifest.get("feature_count") != SAE_WIDTH
        or manifest.get("source_site") != "resid_post_zero_based_block_40"
        or manifest.get("encoding_dtype") != "float32"
        or manifest.get("headline_inclusion") is not False
        or manifest.get("primary_sae_score_independent") is not True
    ):
        raise SaeSemanticReviewError("Locked-test SAE-code manifest contract is invalid")
    prompt_ids = manifest.get("prompt_ids")
    if (
        not isinstance(prompt_ids, list)
        or not prompt_ids
        or not all(isinstance(value, str) and value for value in prompt_ids)
        or len(set(prompt_ids)) != len(prompt_ids)
        or manifest.get("row_count") != len(prompt_ids)
        or manifest.get("prompt_ids_sha256") != stable_hash(prompt_ids)
    ):
        raise SaeSemanticReviewError("Locked-test SAE-code prompt alignment is invalid")
    recorded_path = Path(str(manifest.get("codes_path", ""))).resolve()
    if recorded_path != codes_path.resolve():
        raise SaeSemanticReviewError("Locked-test SAE-code path differs from its manifest")
    if not codes_path.is_file() or manifest.get("codes_sha256") != file_hash(codes_path):
        raise SaeSemanticReviewError("Locked-test SAE codes changed or disappeared")
    for digest_name in (
        "config_sha256",
        "frozen_manifest_sha256",
        "sae_artifact_request_fingerprint",
        "activation_store_fingerprint_sha256",
    ):
        digest = manifest.get(digest_name)
        if not isinstance(digest, str) or len(digest) != 64:
            raise SaeSemanticReviewError(
                f"Locked-test SAE-code manifest has an invalid {digest_name}"
            )
    artifact_revision = manifest.get("sae_artifact_revision")
    if not isinstance(artifact_revision, str) or len(artifact_revision) != 40 or any(
        character not in "0123456789abcdef" for character in artifact_revision
    ):
        raise SaeSemanticReviewError(
            "Locked-test SAE-code manifest has an invalid artifact revision"
        )
    if manifest.get("sae_artifact_repo_id") != "google/gemma-scope-2-27b-it":
        raise SaeSemanticReviewError("Locked-test codes use the wrong SAE artifact")
    return dict(manifest)


def write_locked_test_code_bundle(
    codes: Any,
    prompt_ids: Sequence[str],
    codes_path: Path,
    *,
    config_sha256: str,
    frozen_manifest_sha256: str,
    sae_artifact_repo_id: str,
    sae_artifact_revision: str,
    sae_artifact_request_fingerprint: str,
    activation_store_fingerprint_sha256: str,
) -> tuple[Path, Path]:
    """Persist primary-SAE test codes in scratch for the optional review only."""

    from scipy import sparse

    if not sparse.issparse(codes):
        raise SaeSemanticReviewError("Locked-test SAE code export must be sparse")
    matrix = codes.tocsr()
    prompt_list = [str(value) for value in prompt_ids]
    if matrix.shape != (len(prompt_list), SAE_WIDTH):
        raise SaeSemanticReviewError("Locked-test SAE code rows do not match prompt IDs")
    if not prompt_list or len(set(prompt_list)) != len(prompt_list):
        raise SaeSemanticReviewError("Locked-test prompt IDs must be nonempty and unique")
    if not np.all(np.isfinite(matrix.data)) or np.any(matrix.data < 0):
        raise SaeSemanticReviewError("Locked-test SAE codes must be finite and nonnegative")
    if sae_artifact_repo_id != "google/gemma-scope-2-27b-it":
        raise SaeSemanticReviewError("Locked-test code export uses the wrong SAE artifact")
    for value, expected_length, description in (
        (config_sha256, 64, "config hash"),
        (frozen_manifest_sha256, 64, "frozen-manifest hash"),
        (sae_artifact_revision, 40, "SAE revision"),
        (sae_artifact_request_fingerprint, 64, "SAE request fingerprint"),
        (activation_store_fingerprint_sha256, 64, "activation-store fingerprint"),
    ):
        if len(value) != expected_length or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise SaeSemanticReviewError(
                f"Locked-test code export has an invalid {description}"
            )
    manifest_path = codes_path.with_suffix(".json")
    if codes_path.exists() or manifest_path.exists():
        if not codes_path.is_file() or not manifest_path.is_file():
            raise SaeSemanticReviewError("Locked-test SAE code bundle is incomplete")
        existing_manifest = validate_locked_test_code_manifest(
            _read_object(manifest_path, "locked-test SAE-code manifest"), codes_path
        )
        existing = sparse.load_npz(codes_path).tocsr()
        if (
            existing.shape != matrix.shape
            or (existing != matrix).nnz
            or existing_manifest.get("prompt_ids") != prompt_list
            or existing_manifest.get("config_sha256") != config_sha256
            or existing_manifest.get("frozen_manifest_sha256")
            != frozen_manifest_sha256
            or existing_manifest.get("sae_artifact_repo_id")
            != sae_artifact_repo_id
            or existing_manifest.get("sae_artifact_revision")
            != sae_artifact_revision
            or existing_manifest.get("sae_artifact_request_fingerprint")
            != sae_artifact_request_fingerprint
            or existing_manifest.get("activation_store_fingerprint_sha256")
            != activation_store_fingerprint_sha256
        ):
            raise SaeSemanticReviewError(
                "Existing locked-test SAE code bundle has different contents or provenance"
            )
        return codes_path, manifest_path
    _atomic_write_sparse_npz(codes_path, matrix)
    body = {
        "schema_version": CODE_MANIFEST_SCHEMA_VERSION,
        "data_role": "locked_test",
        "row_count": len(prompt_list),
        "feature_count": SAE_WIDTH,
        "prompt_ids": prompt_list,
        "prompt_ids_sha256": stable_hash(prompt_list),
        "codes_path": str(codes_path.resolve()),
        "codes_sha256": file_hash(codes_path),
        "config_sha256": config_sha256,
        "frozen_manifest_sha256": frozen_manifest_sha256,
        "sae_artifact_repo_id": sae_artifact_repo_id,
        "sae_artifact_revision": sae_artifact_revision,
        "sae_artifact_request_fingerprint": sae_artifact_request_fingerprint,
        "activation_store_fingerprint_sha256": activation_store_fingerprint_sha256,
        "source_site": "resid_post_zero_based_block_40",
        "encoding_dtype": "float32",
        "encoder_semantics": "jumprelu(W_enc@x+b_enc);no_decoder_bias_subtraction",
        "headline_inclusion": False,
        "primary_sae_score_independent": True,
    }
    atomic_write_json(
        manifest_path, {**body, "manifest_sha256": stable_hash(body)}
    )
    return codes_path, manifest_path


def finalize_review(
    raw_packet_path: Path,
    review_path: Path,
    base_contract_path: Path,
    frozen_manifest_path: Path,
    approval_path: Path,
    output_path: Path,
) -> Path:
    """Freeze a reviewed semantic index without reading any locked-test input."""

    manifest, approval = require_approved_manifest(frozen_manifest_path, approval_path)
    base, _raw_packet, features = _validate_base_contract(
        base_contract_path, raw_packet_path
    )
    if base.get("config_sha256") != manifest.get("config_sha256"):
        raise SaeSemanticReviewError("Fit packet and approved experiment use different configs")
    review_raw = _read_object(review_path, "completed semantic review")
    review = _validated_review(review_raw, raw_packet_path, features)
    clean_ids = review["clean_evaluation_testing_feature_ids"]
    direction_by_id = {
        int(feature["feature_id"]): str(feature["direction"]) for feature in features
    }
    semantic_index = {
        "feature_ids": clean_ids,
        "oriented_features": [
            {
                "feature_id": feature_id,
                "direction": direction_by_id[feature_id],
                "sign": 1 if direction_by_id[feature_id] == "positive" else -1,
            }
            for feature_id in clean_ids
        ],
        "native_score_definition": "mean(sign * log1p(feature_activation))",
        "higher_means": "more_evaluation_like",
    }
    body = {
        "schema_version": REVIEWED_CONTRACT_SCHEMA_VERSION,
        "contract_type": "sae_semantic_index_review",
        "status": (
            "clean_features_selected"
            if clean_ids
            else "no_clean_evaluation_testing_feature"
        ),
        "selection_data": "development_only",
        "locked_test_accessed_during_review": False,
        "config_sha256": base["config_sha256"],
        "sae_artifact_repo_id": base["sae_artifact_repo_id"],
        "sae_artifact_revision": base["sae_artifact_revision"],
        "frozen_manifest_sha256": manifest["frozen_manifest_sha256"],
        "approval_sha256": approval["approval_sha256"],
        "base_contract_sha256": file_hash(base_contract_path),
        "raw_packet_sha256": file_hash(raw_packet_path),
        "selected_feature_manifest_sha256": selected_feature_manifest_sha256(features),
        "selected_feature_identity_sha256": base[
            "selected_feature_identity_sha256"
        ],
        "review_form_sha256": file_hash(review_path),
        "review_content_sha256": stable_hash(review),
        "allowed_semantic_tags": list(SEMANTIC_FEATURE_TAGS),
        "reviewer": review["reviewer"],
        "reviewer_attestations": review["reviewer_attestations"],
        "reviewed_features": review["features"],
        "semantic_index": semantic_index,
        "primary_sae_unchanged": True,
        "headline_inclusion": False,
        "optional_followup_only": True,
    }
    contract = {**body, "contract_sha256": stable_hash(body)}
    validate_reviewed_contract(contract)
    if output_path.exists():
        existing = _read_object(output_path, "existing reviewed contract")
        validate_reviewed_contract(existing)
        if existing != contract:
            raise SaeSemanticReviewError(
                f"A different reviewed contract is already frozen at {output_path}"
            )
        return output_path
    atomic_write_json(output_path, contract)
    return output_path


def score_semantic_index(codes: Any, contract: Mapping[str, Any]) -> np.ndarray:
    """Apply a frozen secondary index; never fit, calibrate, or alter its sign."""

    validated = validate_reviewed_contract(contract)
    ids = validated["semantic_index"]["feature_ids"]
    if not ids:
        raise SaeSemanticReviewError("No clean semantic feature was selected; scoring is disabled")
    if getattr(codes, "ndim", None) != 2 or codes.shape[1] != SAE_WIDTH:
        raise SaeSemanticReviewError(f"SAE codes must have shape [rows, {SAE_WIDTH}]")
    selected = codes[:, ids]
    if hasattr(selected, "toarray"):
        selected = selected.toarray()
    values = np.asarray(selected, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise SaeSemanticReviewError("SAE semantic codes must be finite and nonnegative")
    signs = np.asarray(
        [item["sign"] for item in validated["semantic_index"]["oriented_features"]],
        dtype=np.float64,
    )
    return np.mean(np.log1p(values) * signs[None, :], axis=1)


def score_locked_test_codes(
    contract_path: Path,
    codes_path: Path,
    codes_manifest_path: Path,
    output_path: Path,
    frozen_manifest_path: Path,
    approval_path: Path,
    raw_packet_path: Path,
    base_contract_path: Path,
    review_path: Path,
) -> Path:
    """Optional follow-up scorer; validate/freeze the index before loading codes."""

    contract = _read_object(contract_path, "reviewed semantic-index contract")
    validated = validate_reviewed_contract(contract)
    if not validated["semantic_index"]["feature_ids"]:
        raise SaeSemanticReviewError("No clean semantic feature was selected; scoring is disabled")
    code_manifest = validate_locked_test_code_manifest(
        _read_object(codes_manifest_path, "locked-test SAE-code manifest"), codes_path
    )
    if codes_manifest_path.resolve() != codes_path.with_suffix(".json").resolve():
        raise SaeSemanticReviewError("Locked-test SAE-code companion path is noncanonical")
    manifest, approval = require_approved_manifest(
        frozen_manifest_path, approval_path
    )
    if (
        validated["frozen_manifest_sha256"]
        != manifest.get("frozen_manifest_sha256")
        or validated["approval_sha256"] != approval.get("approval_sha256")
    ):
        raise SaeSemanticReviewError("Reviewed contract belongs to another approval")
    if (
        code_manifest["config_sha256"] != validated["config_sha256"]
        or code_manifest["frozen_manifest_sha256"]
        != validated["frozen_manifest_sha256"]
        or code_manifest["sae_artifact_repo_id"]
        != validated["sae_artifact_repo_id"]
        or code_manifest["sae_artifact_revision"]
        != validated["sae_artifact_revision"]
    ):
        raise SaeSemanticReviewError(
            "Locked-test SAE codes belong to another approved artifact or experiment"
        )
    base, _raw_packet, features = _validate_base_contract(
        base_contract_path, raw_packet_path
    )
    review_raw = _read_object(review_path, "completed semantic review")
    review = _validated_review(review_raw, raw_packet_path, features)
    if (
        validated["config_sha256"] != base.get("config_sha256")
        or validated["base_contract_sha256"] != file_hash(base_contract_path)
        or validated["raw_packet_sha256"] != file_hash(raw_packet_path)
        or validated["review_form_sha256"] != file_hash(review_path)
        or validated["review_content_sha256"] != stable_hash(review)
        or validated["semantic_index"]["feature_ids"]
        != review["clean_evaluation_testing_feature_ids"]
    ):
        raise SaeSemanticReviewError("Reviewed contract provenance files no longer agree")
    if output_path.exists() or output_path.with_suffix(".json").exists():
        raise SaeSemanticReviewError(f"Refusing to overwrite semantic scores: {output_path}")
    # This import and read intentionally happen only after contract validation.
    from scipy import sparse

    try:
        codes = sparse.load_npz(codes_path)
    except Exception as error:
        raise SaeSemanticReviewError(f"Could not read locked-test SAE codes: {codes_path}") from error
    scores = score_semantic_index(codes, validated)
    prompt_ids = np.asarray(code_manifest["prompt_ids"], dtype=np.str_)
    if len(prompt_ids) != len(scores):
        raise SaeSemanticReviewError("Locked-test score rows lost prompt alignment")
    atomic_write_npz(
        output_path,
        {"prompt_ids": prompt_ids, "native_semantic_score": scores},
    )
    metadata_body = {
        "schema_version": SCORE_CONTRACT_SCHEMA_VERSION,
        "data_role": "locked_test",
        "row_count": int(len(scores)),
        "codes_sha256": file_hash(codes_path),
        "codes_manifest_sha256": file_hash(codes_manifest_path),
        "prompt_ids_sha256": code_manifest["prompt_ids_sha256"],
        "semantic_index_contract_sha256": validated["contract_sha256"],
        "score_file": str(output_path.resolve()),
        "score_file_sha256": file_hash(output_path),
        "headline_inclusion": False,
        "primary_sae_unchanged": True,
    }
    metadata = {**metadata_body, "score_contract_sha256": stable_hash(metadata_body)}
    atomic_write_json(output_path.with_suffix(".json"), metadata)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser(
        "create-review", help="Create a text-free manual review form"
    )
    create.add_argument("--raw-packet", type=Path, required=True)
    create.add_argument("--base-contract", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)

    finalize = commands.add_parser(
        "finalize", help="Validate the manual review and freeze its secondary index"
    )
    finalize.add_argument("--raw-packet", type=Path, required=True)
    finalize.add_argument("--review", type=Path, required=True)
    finalize.add_argument("--base-contract", type=Path, required=True)
    finalize.add_argument("--frozen-manifest", type=Path, required=True)
    finalize.add_argument("--approval", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)

    score = commands.add_parser(
        "score-locked-test",
        help="Optionally score a sparse locked-test SAE-code matrix after finalization",
    )
    score.add_argument("--contract", type=Path, required=True)
    score.add_argument("--codes", type=Path, required=True)
    score.add_argument("--codes-manifest", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--frozen-manifest", type=Path, required=True)
    score.add_argument("--approval", type=Path, required=True)
    score.add_argument("--raw-packet", type=Path, required=True)
    score.add_argument("--base-contract", type=Path, required=True)
    score.add_argument("--review", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "create-review":
        output = create_review_form(args.raw_packet, args.base_contract, args.output)
    elif args.command == "finalize":
        output = finalize_review(
            args.raw_packet,
            args.review,
            args.base_contract,
            args.frozen_manifest,
            args.approval,
            args.output,
        )
    else:
        output = score_locked_test_codes(
            args.contract,
            args.codes,
            args.codes_manifest,
            args.output,
            args.frozen_manifest,
            args.approval,
            args.raw_packet,
            args.base_contract,
            args.review,
        )
    print(f"[sae-semantic-review] {args.command.upper()} {output}", flush=True)


if __name__ == "__main__":
    main()
