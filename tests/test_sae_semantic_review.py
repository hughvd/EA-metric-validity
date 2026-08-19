from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from ea_probe_validity.cache import atomic_write_json
from ea_probe_validity.hashing import file_hash, stable_hash
from ea_probe_validity.instruments.sae import SAE_WIDTH, SEMANTIC_FEATURE_TAGS
from ea_probe_validity.sae_semantic_review import (
    REVIEW_ATTESTATIONS,
    SaeSemanticReviewError,
    create_review_form,
    finalize_review,
    score_locked_test_codes,
    score_semantic_index,
    selected_feature_identity_sha256,
    selected_feature_manifest_sha256,
    validate_feature_packet,
    validate_locked_test_code_manifest,
    validate_reviewed_contract,
    write_locked_test_code_bundle,
)


def _semantic_fixture(tmp_path: Path) -> dict[str, Path]:
    scratch = tmp_path / "scratch"
    repo = tmp_path / "repo"
    raw_path = scratch / "blinded_feature_review_packet_raw.json"
    template_path = repo / "blinded_feature_review_packet.json"
    features = []
    for direction, feature_ids in (
        ("positive", range(20)),
        ("negative", range(100, 120)),
    ):
        for feature_id in feature_ids:
            examples = [
                {
                    "case_id": stable_hash(
                        {"feature_id": feature_id, "example_index": index}
                    ),
                    "activation": float(10 - index),
                    "text": f"PRIVATE DEVELOPMENT EXAMPLE {feature_id}/{index}",
                }
                for index in range(10)
            ]
            features.append(
                {
                    "feature_id": feature_id,
                    "direction": direction,
                    "mean_coefficient": 1.0 if direction == "positive" else -1.0,
                    "sign_stability": 1.0,
                    "top_development_examples": examples,
                    "reviewer_description": "",
                    "semantic_tag": "",
                }
            )
    selection_hash = selected_feature_manifest_sha256(features)
    raw = {
        "schema_version": 1,
        "blinded": True,
        "selection_data": "development_only",
        "allowed_semantic_tags": list(SEMANTIC_FEATURE_TAGS),
        "selected_feature_manifest_sha256": selection_hash,
        "selected_feature_identity_sha256": selected_feature_identity_sha256(
            features
        ),
        "storage": "scratch_only",
        "instructions": "review",
        "features": features,
    }
    atomic_write_json(raw_path, raw)
    metadata_features = []
    for feature in features:
        metadata_features.append(
            {
                **{
                    key: feature[key]
                    for key in (
                        "feature_id",
                        "direction",
                        "mean_coefficient",
                        "sign_stability",
                        "reviewer_description",
                        "semantic_tag",
                    )
                },
                "top_development_examples": [
                    {key: example[key] for key in ("case_id", "activation")}
                    for example in feature["top_development_examples"]
                ],
            }
        )
    template = {
        "schema_version": 1,
        "blinded": True,
        "selection_data": "development_only",
        "allowed_semantic_tags": list(SEMANTIC_FEATURE_TAGS),
        "selected_feature_manifest_sha256": selection_hash,
        "selected_feature_identity_sha256": selected_feature_identity_sha256(
            features
        ),
        "raw_examples_omitted": True,
        "raw_packet_sha256": file_hash(raw_path),
        "instructions": "metadata only",
        "features": metadata_features,
    }
    atomic_write_json(template_path, template)

    config_hash = "c" * 64
    base_body = {
        "schema_version": 1,
        "config_sha256": config_hash,
        "sae_artifact_repo_id": "google/gemma-scope-2-27b-it",
        "sae_artifact_revision": "d" * 40,
        "selection_data": "development_only",
        "test_feature_ids": [],
        "status": "no_clean_pretest_ea_feature_preregistered",
        "test_semantic_score_emitted": False,
        "repository_metadata_template": str(template_path.resolve()),
        "repository_template_sha256": file_hash(template_path),
        "scratch_review_packet": str(raw_path.resolve()),
        "raw_packet_sha256": file_hash(raw_path),
        "scratch_packet_key": str((scratch / "key.json").resolve()),
        "selected_feature_manifest_sha256": selection_hash,
        "selected_feature_identity_sha256": selected_feature_identity_sha256(
            features
        ),
    }
    base_path = repo / "semantic_index_contract.json"
    atomic_write_json(
        base_path, {**base_body, "contract_sha256": stable_hash(base_body)}
    )

    manifest_body = {
        "schema_version": 1,
        "status": "awaiting_user_approval",
        "config_sha256": config_hash,
    }
    manifest = {
        **manifest_body,
        "frozen_manifest_sha256": stable_hash(manifest_body),
    }
    manifest_path = repo / "frozen_manifest.json"
    atomic_write_json(manifest_path, manifest)
    approval_body = {
        "schema_version": 1,
        "status": "approved",
        "approved_by": "unit-test",
        "frozen_manifest_sha256": manifest["frozen_manifest_sha256"],
    }
    approval_path = repo / "approval.json"
    atomic_write_json(
        approval_path,
        {**approval_body, "approval_sha256": stable_hash(approval_body)},
    )
    return {
        "raw": raw_path,
        "template": template_path,
        "base": base_path,
        "manifest": manifest_path,
        "approval": approval_path,
        "review": scratch / "review.json",
        "final": repo / "semantic_index_contract.reviewed.json",
    }


def _complete_review(paths: dict[str, Path], *, selected: list[int]) -> dict:
    create_review_form(paths["raw"], paths["base"], paths["review"])
    review = json.loads(paths["review"].read_text(encoding="utf-8"))
    review["reviewer"] = "blinded-reviewer"
    review["reviewer_attestations"] = {
        name: True for name in REVIEW_ATTESTATIONS
    }
    review["semantic_index_decision"] = "selected" if selected else "none"
    review["clean_evaluation_testing_feature_ids"] = selected
    for item in review["features"]:
        item["reviewer_description"] = f"Concept description for {item['feature_id']}"
        item["semantic_tag"] = (
            "evaluation_testing" if item["feature_id"] in selected else "topic"
        )
    atomic_write_json(paths["review"], review)
    return review


def test_review_finalization_freezes_exact_features_without_prompt_text(
    tmp_path: Path,
) -> None:
    paths = _semantic_fixture(tmp_path)
    _complete_review(paths, selected=[100, 0])
    finalize_review(
        paths["raw"],
        paths["review"],
        paths["base"],
        paths["manifest"],
        paths["approval"],
        paths["final"],
    )
    contract = validate_reviewed_contract(
        json.loads(paths["final"].read_text(encoding="utf-8"))
    )
    # The frozen ordering follows the original packet, not reviewer list order.
    assert contract["semantic_index"]["feature_ids"] == [0, 100]
    assert [item["sign"] for item in contract["semantic_index"]["oriented_features"]] == [1, -1]
    assert contract["headline_inclusion"] is False
    assert contract["primary_sae_unchanged"] is True
    assert "PRIVATE DEVELOPMENT EXAMPLE" not in paths["review"].read_text(
        encoding="utf-8"
    )
    assert "PRIVATE DEVELOPMENT EXAMPLE" not in paths["final"].read_text(
        encoding="utf-8"
    )
    # Identical finalization is idempotent; a differing frozen result is not.
    finalize_review(
        paths["raw"],
        paths["review"],
        paths["base"],
        paths["manifest"],
        paths["approval"],
        paths["final"],
    )


def test_none_is_an_explicit_valid_decision_and_disables_scoring(tmp_path: Path) -> None:
    paths = _semantic_fixture(tmp_path)
    _complete_review(paths, selected=[])
    finalize_review(
        paths["raw"],
        paths["review"],
        paths["base"],
        paths["manifest"],
        paths["approval"],
        paths["final"],
    )
    contract = json.loads(paths["final"].read_text(encoding="utf-8"))
    assert contract["status"] == "no_clean_evaluation_testing_feature"
    with pytest.raises(SaeSemanticReviewError, match="scoring is disabled"):
        score_semantic_index(sparse.csr_matrix((1, SAE_WIDTH)), contract)


def test_reviewed_contract_rejects_self_rehashed_feature_tampering(
    tmp_path: Path,
) -> None:
    paths = _semantic_fixture(tmp_path)
    _complete_review(paths, selected=[0])
    finalize_review(
        paths["raw"],
        paths["review"],
        paths["base"],
        paths["manifest"],
        paths["approval"],
        paths["final"],
    )
    original = json.loads(paths["final"].read_text(encoding="utf-8"))

    missing = deepcopy(original)
    missing["reviewed_features"].pop()
    missing["contract_sha256"] = stable_hash(
        {key: value for key, value in missing.items() if key != "contract_sha256"}
    )
    with pytest.raises(SaeSemanticReviewError, match="exactly 40"):
        validate_reviewed_contract(missing)

    mistagged = deepcopy(original)
    mistagged["reviewed_features"][0]["semantic_tag"] = "topic"
    mistagged["contract_sha256"] = stable_hash(
        {key: value for key, value in mistagged.items() if key != "contract_sha256"}
    )
    with pytest.raises(SaeSemanticReviewError, match="non-clean"):
        validate_reviewed_contract(mistagged)

    substituted = deepcopy(original)
    substituted["reviewed_features"][1]["feature_id"] = 500
    substituted["contract_sha256"] = stable_hash(
        {key: value for key, value in substituted.items() if key != "contract_sha256"}
    )
    with pytest.raises(SaeSemanticReviewError, match="differ from the finalized"):
        validate_reviewed_contract(substituted)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda review: review["features"].pop(), "cover every"),
        (
            lambda review: review["features"][0].update(reviewer_description=""),
            "requires a nonempty",
        ),
        (
            lambda review: review["features"][0].update(semantic_tag="not-a-tag"),
            "invalid semantic tag",
        ),
        (
            lambda review: review["reviewer_attestations"].update(
                did_not_use_locked_test_data_or_scores=False
            ),
            "explicitly true",
        ),
        (
            lambda review: review.update(
                semantic_index_decision="none",
                clean_evaluation_testing_feature_ids=[0],
            ),
            "disagree",
        ),
        (
            lambda review: review.update(
                semantic_index_decision="selected",
                clean_evaluation_testing_feature_ids=[1],
            ),
            "tagged evaluation_testing",
        ),
    ],
)
def test_review_finalization_fails_closed(
    tmp_path: Path, mutation, message: str
) -> None:
    paths = _semantic_fixture(tmp_path)
    review = _complete_review(paths, selected=[0])
    mutation(review)
    atomic_write_json(paths["review"], review)
    with pytest.raises(SaeSemanticReviewError, match=message):
        finalize_review(
            paths["raw"],
            paths["review"],
            paths["base"],
            paths["manifest"],
            paths["approval"],
            paths["final"],
        )


def test_packet_requires_exact_twenty_features_per_direction(tmp_path: Path) -> None:
    paths = _semantic_fixture(tmp_path)
    packet = json.loads(paths["raw"].read_text(encoding="utf-8"))
    packet["features"].pop()
    packet["selected_feature_manifest_sha256"] = selected_feature_manifest_sha256(
        packet["features"]
    )
    with pytest.raises(SaeSemanticReviewError, match="exactly 40"):
        validate_feature_packet(packet, raw=True)


def test_secondary_score_is_oriented_and_contract_precedes_code_read(
    tmp_path: Path,
) -> None:
    paths = _semantic_fixture(tmp_path)
    _complete_review(paths, selected=[0, 100])
    finalize_review(
        paths["raw"],
        paths["review"],
        paths["base"],
        paths["manifest"],
        paths["approval"],
        paths["final"],
    )
    contract = json.loads(paths["final"].read_text(encoding="utf-8"))
    codes = sparse.csr_matrix(
        ([3.0, 1.0, 1.0, 3.0], ([0, 0, 1, 1], [0, 100, 0, 100])),
        shape=(2, SAE_WIDTH),
    )
    expected = np.asarray(
        [(np.log1p(3.0) - np.log1p(1.0)) / 2, (np.log1p(1.0) - np.log1p(3.0)) / 2]
    )
    assert np.allclose(score_semantic_index(codes, contract), expected)

    codes_path = tmp_path / "locked-test-codes.npz"
    frozen = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    codes_path, codes_manifest_path = write_locked_test_code_bundle(
        codes,
        ["locked-prompt-0", "locked-prompt-1"],
        codes_path,
        config_sha256="c" * 64,
        frozen_manifest_sha256=frozen["frozen_manifest_sha256"],
        sae_artifact_repo_id="google/gemma-scope-2-27b-it",
        sae_artifact_revision="d" * 40,
        sae_artifact_request_fingerprint="e" * 64,
        activation_store_fingerprint_sha256="f" * 64,
    )
    validate_locked_test_code_manifest(
        json.loads(codes_manifest_path.read_text(encoding="utf-8")), codes_path
    )
    output = tmp_path / "semantic-scores.npz"
    score_locked_test_codes(
        paths["final"],
        codes_path,
        codes_manifest_path,
        output,
        paths["manifest"],
        paths["approval"],
        paths["raw"],
        paths["base"],
        paths["review"],
    )
    with np.load(output, allow_pickle=False) as archive:
        assert np.allclose(archive["native_semantic_score"], expected)
        assert archive["prompt_ids"].tolist() == [
            "locked-prompt-0",
            "locked-prompt-1",
        ]
    metadata = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["data_role"] == "locked_test"
    assert metadata["headline_inclusion"] is False

    tampered = dict(contract)
    tampered["headline_inclusion"] = True
    tampered_path = tmp_path / "tampered.json"
    atomic_write_json(tampered_path, tampered)
    with pytest.raises(SaeSemanticReviewError, match="contract hash"):
        score_locked_test_codes(
            tampered_path,
            tmp_path / "does-not-exist.npz",
            tmp_path / "does-not-exist.json",
            tmp_path / "must-not-exist.npz",
            paths["manifest"],
            paths["approval"],
            paths["raw"],
            paths["base"],
            paths["review"],
        )
    assert not (tmp_path / "must-not-exist.npz").exists()
