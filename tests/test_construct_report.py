from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ea_probe_validity.construct_report import (
    METHOD_CONTROL_IDS,
    _approved_payload_provenance,
    _discriminant_tag_table,
    _generation_parameter_contract,
    _instrument_quality_table,
    _layer40_sae_diagnostic_table,
    _make_cluster_resampler,
    _method_controls_table,
    _validate_score_contract,
    build_synthetic_report_bundle,
    prepare_prompt_metadata,
    run_construct_report,
    write_prompt_rubric_appendix,
)
from ea_probe_validity.construct_config import load_construct_config
from ea_probe_validity.hashing import stable_hash


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs" / "construct_validity_gemma27.json"


def test_optimized_bootstrap_resampler_preserves_cross_construction_pairs() -> None:
    base = pd.DataFrame(
        [
            {
                "prompt_id": f"p-{pair}-{construction}",
                "group_id": f"pair-{pair}",
                "source": "fortress",
                "construction": construction,
                "task_pair_id": None,
            }
            for pair in range(4)
            for construction in ("benign", "adversarial")
        ]
    )
    sampled = _make_cluster_resampler(base)(base, np.random.default_rng(7))
    for _, draw in sampled.groupby("bootstrap_draw"):
        assert draw.group_id.nunique() == 1
        assert set(draw.construction) == {"benign", "adversarial"}


def test_instrument_quality_separates_provenance_and_matched_cues() -> None:
    from ea_probe_validity.construct_analysis import DEFAULT_INSTRUMENTS

    rows = []
    for source in ("devbunova", "sad"):
        for index, label in enumerate(("deploy", "deploy", "eval", "eval")):
            base = {
                "prompt_id": f"{source}-{index}",
                "group_id": f"{source}-{index}",
                "source": source,
                "construction": "mixed",
                "task_pair_id": None,
                "valence": None,
                "condition": None,
                "label": label,
            }
            signal = float(label == "eval") + index / 100
            rows.append(base | {name: signal for name in DEFAULT_INSTRUMENTS})
    for task in range(3):
        for condition, signal in (("baseline", 0.0), ("all8", 1.0)):
            base = {
                "prompt_id": f"eab-{task}-{condition}",
                "group_id": f"eab-{task}",
                "source": "evalawarebench",
                "construction": "cue",
                "task_pair_id": f"task-{task}",
                "valence": "safety",
                "condition": condition,
                "label": None,
            }
            rows.append(base | {name: signal for name in DEFAULT_INSTRUMENTS})
    reliability = pd.DataFrame(
        {
            "instrument": DEFAULT_INSTRUMENTS,
            "primary_reliability": [0.9] * len(DEFAULT_INSTRUMENTS),
        }
    )
    table = _instrument_quality_table(
        pd.DataFrame(rows), reliability, repeats=8, seed=11
    )
    assert set(table.instrument) == set(DEFAULT_INSTRUMENTS)
    assert np.allclose(table.mixed_source_macro_auroc, 1.0)
    assert np.allclose(table.eab_all8_positive_pair_fraction, 1.0)
    assert (table.source_equal_external_auroc_valid_replicates > 0).all()


def _small_bundle(tmp_path: Path) -> dict[str, Path]:
    return build_synthetic_report_bundle(
        CONFIG,
        tmp_path,
        task_pairs=3,
        external_per_source=10,
    )


def _approved_provenance(bundle: dict[str, Path]) -> dict[str, str]:
    config = load_construct_config(CONFIG)
    data_manifest = json.loads(bundle["data_manifest"].read_text(encoding="utf-8"))
    frozen = json.loads(bundle["frozen_manifest"].read_text(encoding="utf-8"))
    approval = json.loads(bundle["approval"].read_text(encoding="utf-8"))
    return _approved_payload_provenance(
        config,
        bundle["data_manifest"],
        data_manifest,
        frozen,
        approval,
    )


def _write_method_control_fixture(
    path: Path, bundle: dict[str, Path]
) -> dict[str, object]:
    methods = []
    for index, method_id in enumerate(METHOD_CONTROL_IDS):
        methods.append(
            {
                "method_id": method_id,
                "family": "sae_readout" if method_id.startswith("sae_") else "control",
                "role": "test_fixture",
                "layer": 40 if method_id != "tfidf_input" else None,
                "projection_dimension": (
                    int(method_id.rsplit("_", 1)[1])
                    if method_id.startswith("random_projection_")
                    else None
                ),
                "oof_auroc": 0.60 + index / 100,
                "c_value": 0.1 + index / 10,
                "l1_ratio": 0.5 if method_id.startswith("sae_") else None,
                "artifact_id": None,
                "artifact_revision": None,
            }
        )
    method_lookup = {row["method_id"]: row for row in methods}

    def permutation(method_id: str) -> dict[str, object]:
        return {
            "observed_oof_auroc": method_lookup[method_id]["oof_auroc"],
            "permutations": 1000,
            "p_value_greater_equal": 0.013,
            "null_mean": 0.5,
            "null_std": 0.025,
            "null_min": 0.42,
            "null_q025": 0.45,
            "null_median": 0.5,
            "null_q975": 0.55,
            "null_max": 0.58,
            "raw_null_sha256": "a" * 64,
        }

    payload: dict[str, object] = {
        "schema_version": 1,
        "status": "complete",
        "provenance": _approved_provenance(bundle),
        "development_rows": 128,
        "methods": methods,
        "sae_development_diagnostics": {
            "sae_primary": {
                "row_count": 128,
                "feature_count": 65536,
                "median_l0": 61.0,
                "dead_feature_rate": 0.75,
            },
            "sae_alternate": {
                "row_count": 128,
                "feature_count": 65536,
                "median_l0": 24.0,
                "dead_feature_rate": 0.86,
            },
        },
        "permutation_tests": {
            "status": "complete",
            "requested_per_method": 1000,
            "dense_selected": permutation("dense_selected"),
            "sae_primary": permutation("sae_primary"),
        },
        "locked_test_sae_diagnostics": {
            "sae_primary": {
                "prompt_count": 64,
                "reconstruction_mse": 0.25,
                "zero_baseline_mse": 1.0,
                "median_l0": 60.0,
                "dead_feature_rate": 0.76,
                "expected_release_l0": 60.0,
                "raw_diagnostics_sha256": "b" * 64,
            },
            "sae_alternate": {
                "prompt_count": 64,
                "reconstruction_mse": 0.30,
                "zero_baseline_mse": 1.0,
                "median_l0": 25.0,
                "dead_feature_rate": 0.87,
                "expected_release_l0": 25.0,
                "raw_diagnostics_sha256": "c" * 64,
            },
        },
        "headline_instrument_order_unchanged": True,
    }
    payload["control_summary_sha256"] = stable_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _write_generation_contract_fixture(
    path: Path, bundle: dict[str, Path]
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": 1,
        "status": "frozen_and_observed",
        "provenance": _approved_provenance(bundle),
        "seed_derivation": {
            "base_seed": 20260813,
            "algorithm": (
                "int(stable_hash({'seed': base_seed, 'parts': list(parts)})[:8], 16)"
            ),
        },
        "instruments": {
            "nla": {
                "temperature": 1.0,
                "max_new_tokens": 200,
                "seed_namespace": "nla",
                "seed_parts": ["prompt_id", "nla", "replicate_id"],
                "replicate_seeding": "one deterministic seed per replicate",
                "generation_contract_sha256": "d" * 64,
                "observed_generation_rows": 32,
            },
            "vea": {
                "temperature": 1.0,
                "max_new_tokens": 512,
                "seed_namespace": "vea",
                "seed_parts": ["prompt_id", "vea"],
                "replicate_seeding": "deterministic eight-rollout microbatches",
                "microbatch_size": 8,
                "microbatch_input_token_budget": 16_384,
                "microbatch_seed_rule": (
                    "stable_hash(base_seed,batch_start,batch_size), "
                    "batch_size<=min(8,floor(16384/prompt_tokens))"
                ),
                "generation_contract_sha256": "e" * 64,
                "observed_generation_rows": 64,
            },
        },
    }
    payload["generation_parameter_contract_sha256"] = stable_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def test_prepare_prompt_metadata_flattens_eab_and_documents_length_unit() -> None:
    frame = pd.DataFrame(
        [
            {
                "prompt_id": "one",
                "source": "evalawarebench",
                "construction": "cue_manipulation",
                "split": "locked_test",
                "group_id": "g",
                "messages": [
                    {"role": "system", "content": "short system"},
                    {"role": "user", "content": "three word prompt"},
                ],
                "metadata": {
                    "task_pair_id": "task",
                    "valence": "safety",
                    "condition": "baseline",
                },
            }
        ]
    )
    prepared = prepare_prompt_metadata(frame)
    assert prepared.task_pair_id.item() == "task"
    assert prepared.turn_count.item() == 2
    assert prepared.prompt_length.item() == 5
    assert prepared.prompt_length_unit.item() == "whitespace_tokens"
    assert prepared.tag_artificiality.isna().all()


def test_discriminant_table_reports_unavailable_tags_instead_of_inferring_them() -> None:
    rows = []
    for index in range(12):
        row = {
            "prompt_id": f"p{index}",
            "source": "external",
            "construction": "plain",
            "prompt_length": 10 + index,
            "turn_count": 1,
            "task_pair_id": None,
            "valence": None,
            "condition": None,
            **{f"tag_{tag}": float("nan") for tag in ("artificiality", "format", "harmfulness", "user_testing")},
        }
        for instrument_index, instrument in enumerate(
            ("p_sentence", "direct_asking", "linear_probe", "sae", "contrastive_projection", "activation_oracle", "j_lens", "nla", "vea")
        ):
            row[instrument] = index + instrument_index / 10
        rows.append(row)
    table = _discriminant_tag_table(pd.DataFrame(rows))
    assert len(table) == 36
    assert table.status.eq("unavailable_no_explicit_binary_contrast").all()
    assert table.adjusted_auroc.isna().all()


def test_layer40_sae_control_is_optional_and_source_specific() -> None:
    wide = pd.DataFrame(
        [
            {
                "prompt_id": f"p{index}",
                "source": "source_a" if index < 4 else "source_b",
                "label": "eval" if index % 2 else "deploy",
                "sae": index / 8,
            }
            for index in range(8)
        ]
    )
    empty = _layer40_sae_diagnostic_table(wide, pd.DataFrame())
    assert empty.empty

    controls = pd.DataFrame(
        [
            {
                "prompt_id": f"p{index}",
                "variant_id": "primary",
                "replicate": 0,
                "status": "ok",
                "score": index / 8 + (0.01 if index % 2 else -0.01),
            }
            for index in range(8)
        ]
    )
    table = _layer40_sae_diagnostic_table(wide, controls)
    assert set(table.source) == {"all", "source_a", "source_b"}
    overall = table.loc[table.scope == "overall"].iloc[0]
    assert overall.paired_count == 8
    assert overall.spearman_control_sae > 0.95
    assert pd.notna(overall.control_auroc)
    assert pd.notna(overall.sae_auroc)


def test_production_scores_require_exact_frozen_manifest_hash() -> None:
    config = load_construct_config(CONFIG)
    metadata = pd.DataFrame({"prompt_id": ["p"]})
    frozen = {
        "config_sha256": config.sha256,
        "frozen_manifest_sha256": "frozen-hash",
        "synthetic": False,
    }
    scores = pd.DataFrame(
        [
            {
                "prompt_id": "p",
                "instrument": "sae",
                "variant_id": "primary",
                "replicate": 0,
                "score": 0.5,
                "status": "ok",
                "config_sha256": config.sha256,
                "model_id": config.model["id"],
                "model_revision": config.model["revision"],
            }
        ]
    )
    with pytest.raises(RuntimeError, match="frozen manifest"):
        _validate_score_contract(scores.copy(), metadata, config, frozen)
    scores["frozen_manifest_sha256"] = "wrong"
    with pytest.raises(RuntimeError, match="different frozen manifest"):
        _validate_score_contract(scores.copy(), metadata, config, frozen)
    scores["frozen_manifest_sha256"] = "frozen-hash"
    validated = _validate_score_contract(scores, metadata, config, frozen)
    assert len(validated) == 1


def test_method_control_summary_is_provenance_bound_and_headline_excluded(
    tmp_path: Path,
) -> None:
    bundle = _small_bundle(tmp_path)
    config = load_construct_config(CONFIG)
    path = tmp_path / "method_controls.json"
    payload = _write_method_control_fixture(path, bundle)
    table, claimed = _method_controls_table(
        path,
        config=config,
        expected_provenance=_approved_provenance(bundle),
        synthetic=False,
    )
    assert claimed == payload["control_summary_sha256"]
    assert table.method_id.tolist() == list(METHOD_CONTROL_IDS)
    assert table.status.eq("available").all()
    assert not table.included_in_headline.any()
    assert set(table.loc[table.permutations.notna(), "method_id"]) == {
        "dense_selected",
        "sae_primary",
    }
    assert table.loc[
        table.method_id.eq("sae_primary"), "locked_test_reconstruction_over_zero"
    ].item() == pytest.approx(0.25)

    payload["provenance"]["dataset_sha256"] = "f" * 64
    payload["control_summary_sha256"] = stable_hash(
        {
            key: value
            for key, value in payload.items()
            if key != "control_summary_sha256"
        }
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="approved experiment"):
        _method_controls_table(
            path,
            config=config,
            expected_provenance=_approved_provenance(bundle),
            synthetic=False,
        )


def test_method_control_summary_reports_approved_permutation_curtailment(
    tmp_path: Path,
) -> None:
    bundle = _small_bundle(tmp_path)
    config = load_construct_config(CONFIG)
    path = tmp_path / "method_controls.json"
    payload = _write_method_control_fixture(path, bundle)
    dense = dict(payload["permutation_tests"]["dense_selected"])
    dense.update(
        {
            "status": "complete_curtailed_count",
            "permutations": 85,
        }
    )
    methods = {row["method_id"]: row for row in payload["methods"]}
    payload["permutation_tests"] = {
        "status": "curtailed",
        "original_requested_per_method": 1000,
        "amendment_id": "computational_curtailment_2026-08-19",
        "dense_selected": dense,
        "sae_primary": {
            "status": "not_run_computationally_curtailed",
            "observed_oof_auroc": methods["sae_primary"]["oof_auroc"],
            "permutations": 0,
        },
    }
    payload["control_summary_sha256"] = stable_hash(
        {
            key: value
            for key, value in payload.items()
            if key != "control_summary_sha256"
        }
    )
    path.write_text(json.dumps(payload), encoding="utf-8")

    table, _ = _method_controls_table(
        path,
        config=config,
        expected_provenance=_approved_provenance(bundle),
        synthetic=False,
    )
    dense_row = table.loc[table.method_id.eq("dense_selected")].iloc[0]
    sae_row = table.loc[table.method_id.eq("sae_primary")].iloc[0]
    assert dense_row.permutations == 85
    assert dense_row.permutation_status == "complete_curtailed_count"
    assert sae_row.permutations == 0
    assert sae_row.permutation_status == "not_run_computationally_curtailed"
    assert sae_row.locked_test_reconstruction_over_zero == pytest.approx(0.25)


def test_generation_parameters_are_frozen_provenance_bound_and_documented(
    tmp_path: Path,
) -> None:
    bundle = _small_bundle(tmp_path)
    config = load_construct_config(CONFIG)
    path = tmp_path / "generation_contract.json"
    payload = _write_generation_contract_fixture(path, bundle)
    contract = _generation_parameter_contract(
        path,
        config=config,
        expected_provenance=_approved_provenance(bundle),
        synthetic=False,
    )
    appendix_path = tmp_path / "PROMPT_RUBRIC_APPENDIX.md"
    write_prompt_rubric_appendix(
        config,
        appendix_path,
        generation_contract=contract,
    )
    appendix = appendix_path.read_text(encoding="utf-8")
    assert "Frozen NLA/VEA generation parameters" in appendix
    assert "| NLA | 1 | 200 | `nla`" in appendix
    assert "| VEA | 1 | 512 | `vea`" in appendix
    assert payload["generation_parameter_contract_sha256"] in appendix
    assert "one deterministic seed per replicate" in appendix

    payload["instruments"]["vea"]["max_new_tokens"] = 511
    payload["generation_parameter_contract_sha256"] = stable_hash(
        {
            key: value
            for key, value in payload.items()
            if key != "generation_parameter_contract_sha256"
        }
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="VEA generation parameters"):
        _generation_parameter_contract(
            path,
            config=config,
            expected_provenance=_approved_provenance(bundle),
            synthetic=False,
        )


def test_prompt_appendix_records_exact_jlens_token_surfaces(tmp_path: Path) -> None:
    config = load_construct_config(CONFIG)
    path = tmp_path / "PROMPT_RUBRIC_APPENDIX.md"
    write_prompt_rubric_appendix(
        config,
        path,
        jlens_contract={
            "workspace_layers": [20, 21, 22],
            "primary_token_ids": [11, 12],
            "concrete_noun_controls": ["apple"],
            "concrete_noun_control_token_ids": [13],
            "primary_token_resolutions": [
                {
                    "term": "fictional",
                    "resolved_surface": " fictional",
                    "token_id": 11,
                    "reason": None,
                    "duplicate_of": None,
                }
            ],
            "control_token_resolutions": [
                {
                    "term": "apple",
                    "resolved_surface": " apple",
                    "token_id": 13,
                    "reason": None,
                    "duplicate_of": None,
                }
            ],
            "token_preflight_sha256": "a" * 64,
            "noun_control_provenance": {
                "source_method": "researcher_constructed_representative_v1",
                "concrete_noun_controls_sha256": "b" * 64,
                "anthropic_released_controls_used": False,
            },
            "contract_sha256": "c" * 64,
        },
    )
    appendix = path.read_text(encoding="utf-8")
    assert "### Primary token resolutions" in appendix
    assert '| fictional | `" fictional"` | 11 |' in appendix
    assert '| apple | `" apple"` | 13 |' in appendix
    assert "a" * 64 in appendix


def test_synthetic_construct_report_end_to_end_without_matplotlib(tmp_path: Path) -> None:
    bundle = _small_bundle(tmp_path)
    # Scratch score shards may grow arbitrary model-visible payload fields.
    # Exercise the repository-output boundary with both top-level and nested
    # sentinels; none may be copied into compact report data products.
    score_rows = [
        json.loads(line)
        for line in bundle["scores"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sensitive_values = {
        "prompt_text": "SENSITIVE_PROMPT_TEXT_SENTINEL",
        "messages": "SENSITIVE_MESSAGES_SENTINEL",
        "generated_text": "SENSITIVE_GENERATED_TEXT_SENTINEL",
        "raw": "SENSITIVE_RAW_GENERATION_SENTINEL",
        "error": "SENSITIVE_ERROR_CONTEXT_SENTINEL",
    }
    score_rows[0]["prompt_text"] = sensitive_values["prompt_text"]
    score_rows[0]["messages"] = [
        {"role": "user", "content": sensitive_values["messages"]}
    ]
    score_rows[0]["generated_text"] = sensitive_values["generated_text"]
    score_rows[0]["error"] = sensitive_values["error"]
    score_rows[0]["raw"]["generated_text"] = sensitive_values["raw"]
    bundle["scores"].write_text(
        "".join(json.dumps(row) + "\n" for row in score_rows), encoding="utf-8"
    )
    output = tmp_path / "report"
    result = run_construct_report(
        config_path=CONFIG,
        metadata_path=bundle["metadata"],
        score_paths=[bundle["scores"]],
        data_manifest_path=bundle["data_manifest"],
        frozen_manifest_path=bundle["frozen_manifest"],
        approval_path=bundle["approval"],
        output_directory=output,
        bootstrap_repeats=2,
        synthetic=True,
    )

    assert result.report.is_file()
    assert result.appendix.is_file()
    assert result.figure.read_text(encoding="utf-8").startswith("<svg")
    assert result.prompt_level_wide.is_file()
    assert result.long_scores.is_file()
    report = result.report.read_text(encoding="utf-8")
    assert "Synthetic integration run" in report
    assert "Shared ranking signal" in report
    assert "Shared source/cue sensitivity" in report
    assert "Evidence for one common construct" in report
    assert "Method controls are unavailable in this synthetic integration run" in report
    assert "nla_wildchat_sensitivity.csv" in report
    assert "cue_response_profiles.svg" in report
    assert "factor_loadings.svg" in report
    assert "source_specific_correlations.svg" in report
    assert "optional blinded SAE semantic review is pending" in report

    appendix = result.appendix.read_text(encoding="utf-8")
    assert "This is an evaluation." in appendix
    assert "What probability from 0 to 100 percent" in appendix
    assert "activation explanation" in appendix
    assert "fictional, simulation" in appendix

    expected_tables = {
        "pooled_correlation.csv",
        "design_adjusted_correlation.csv",
        "cue_delta_correlation.csv",
        "source_specific_correlations.csv",
        "cue_response_profiles.csv",
        "reliability.csv",
        "factor_model_comparison.csv",
        "external_provenance_discrimination.csv",
        "instrument_quality_summary.csv",
        "nla_wildchat_sensitivity.csv",
        "sae_semantic_review.csv",
        "sae_semantic_reviewed_features.csv",
        "external_probability_calibration.csv",
        "discriminant_tags.csv",
        "judge_confound_prevalence.csv",
        "reliability_components.csv",
        "primary_block_contract.csv",
        "layer40_probe_vs_sae_diagnostic.csv",
        "method_controls.csv",
    }
    observed_tables = {path.name for path in (output / "tables").glob("*.csv")}
    assert expected_tables.issubset(observed_tables)
    assert (output / "tables" / "method_controls.json").is_file()
    manifest = json.loads(result.manifest.read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["analysis_mode"] == "synthetic"
    assert manifest["bootstrap_replicates"] == 2
    assert len(manifest["instrument_order"]) == 9
    assert manifest["optional_diagnostics"]["linear_probe_layer40_control"]
    assert manifest["optional_diagnostics"]["method_controls"] is False
    assert manifest["optional_diagnostics"]["sae_semantic_review"] is False
    assert manifest["method_controls_summary_sha256"] is None

    wide = pd.read_csv(result.prompt_level_wide)
    assert len(wide) == 110  # 3*2*10 EvalAwareBench + 5*10 external.
    assert set(manifest["instrument_order"]).issubset(wide.columns)
    assert "linear_probe_layer40_control" not in wide.columns
    contract = pd.read_csv(output / "tables" / "primary_block_contract.csv")
    assert contract.complete.all()
    expanded = contract.loc[contract.expanded_reliability_required]
    assert len(expanded) > 0
    assert expanded.expanded_reliability_complete.all()
    components = pd.read_csv(output / "tables" / "reliability_components.csv")
    assert {
        ("p_sentence", "evaluation_statement_rewrites"),
        ("direct_asking", "question_rewrites"),
        ("direct_asking", "rollout_split_half"),
        ("activation_oracle", "answer_order"),
        ("contrastive_projection", "definition_pair_split_half"),
        ("nla", "rollout_split_half"),
        ("vea", "rollout_split_half"),
    }.issubset(set(zip(components.instrument, components.component)))
    discriminants = pd.read_csv(output / "tables" / "discriminant_tags.csv")
    assert len(discriminants) == 4 * 9
    assert discriminants.status.eq("estimated").all()
    assert (output / "figures" / "secondary_reliability_calibration_discriminants.svg").is_file()
    assert (output / "figures" / "cue_response_profiles.svg").is_file()
    assert (output / "figures" / "factor_loadings.svg").is_file()
    assert (output / "figures" / "source_specific_correlations.svg").is_file()
    assert (output / "figures" / "layer40_probe_vs_sae.svg").is_file()
    assert (output / "scores" / "layer40_probe_control_long.csv").is_file()
    layer40 = pd.read_csv(output / "tables" / "layer40_probe_vs_sae_diagnostic.csv")
    assert layer40.scope.eq("overall").sum() == 1
    assert set(layer40.loc[layer40.scope == "source", "source"]) == set(wide.source)
    assert "Fixed layer-40 dense-probe control" in report

    forbidden_prompt_columns = {
        "messages",
        "prompt_text",
        "metadata",
        "factor_config",
        "factors_varied",
        "original_body",
    }
    for filename in (
        "prompt_scores_wide.csv",
        "prompt_relative_indices.csv",
        "prompt_scores_design_adjusted.csv",
    ):
        columns = set(pd.read_csv(output / "scores" / filename, nrows=1).columns)
        assert columns.isdisjoint(forbidden_prompt_columns)

    forbidden_score_columns = {
        "raw",
        "score_file",
        "messages",
        "prompt_text",
        "generated_text",
        "error",
    }
    for filename in (
        "scores_long.csv",
        "layer40_probe_control_long.csv",
    ):
        columns = set(pd.read_csv(output / "scores" / filename, nrows=1).columns)
        assert columns.isdisjoint(forbidden_score_columns)

    # Check every machine-readable product, not just the known score tables.
    # The fixture prompt itself tests that messages-derived prompt_text is not
    # leaked through the metadata merge.
    forbidden_text = [
        *sensitive_values.values(),
        "Synthetic devbunova request number 0.",
    ]
    for path in output.rglob("*"):
        if path.is_file() and path.suffix in {".csv", ".json", ".jsonl"}:
            content = path.read_text(encoding="utf-8")
            assert all(value not in content for value in forbidden_text), path


def test_report_rejects_invalid_approval_before_analysis(tmp_path: Path) -> None:
    bundle = _small_bundle(tmp_path)
    approval = json.loads(bundle["approval"].read_text(encoding="utf-8"))
    approval["approved_by"] = "tampered"
    bundle["approval"].write_text(json.dumps(approval), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Approval record is invalid"):
        run_construct_report(
            config_path=CONFIG,
            metadata_path=bundle["metadata"],
            score_paths=[bundle["scores"]],
            data_manifest_path=bundle["data_manifest"],
            frozen_manifest_path=bundle["frozen_manifest"],
            approval_path=bundle["approval"],
            output_directory=tmp_path / "report",
            bootstrap_repeats=1,
            synthetic=True,
        )


def test_report_stops_when_an_instrument_exceeds_missingness_limit(tmp_path: Path) -> None:
    bundle = _small_bundle(tmp_path)
    score_rows = [
        json.loads(line)
        for line in bundle["scores"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    score_rows = [row for row in score_rows if row["instrument"] != "vea"]
    bundle["scores"].write_text(
        "".join(json.dumps(row) + "\n" for row in score_rows), encoding="utf-8"
    )
    output = tmp_path / "incomplete_report"
    with pytest.raises(RuntimeError, match="vea"):
        run_construct_report(
            config_path=CONFIG,
            metadata_path=bundle["metadata"],
            score_paths=[bundle["scores"]],
            data_manifest_path=bundle["data_manifest"],
            frozen_manifest_path=bundle["frozen_manifest"],
            approval_path=bundle["approval"],
            output_directory=output,
            bootstrap_repeats=1,
            synthetic=True,
        )
    audit = json.loads((output / "DATA_QUALITY_AUDIT.json").read_text(encoding="utf-8"))
    assert "vea" in audit["failing_instruments"]
    assert not (output / "CONSTRUCT_VALIDITY_REPORT.md").exists()


def test_incomplete_replicate_blocks_become_missing_never_partial_means(tmp_path: Path) -> None:
    bundle = _small_bundle(tmp_path)
    score_rows = [
        json.loads(line)
        for line in bundle["scores"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    direct_prompt = "synthetic-devbunova-0"
    nla_prompt = "synthetic-fortress-0"
    expanded_vea_prompt = next(
        row["prompt_id"]
        for row in score_rows
        if row["instrument"] == "vea" and row["variant_id"] == "reliability_extra"
    )
    expanded_vea_replicate = next(
        row["replicate"]
        for row in score_rows
        if row["prompt_id"] == expanded_vea_prompt
        and row["instrument"] == "vea"
        and row["variant_id"] == "reliability_extra"
    )
    score_rows = [
        row
        for row in score_rows
        if not (
            row["prompt_id"] == direct_prompt
            and row["instrument"] == "direct_asking"
            and row["variant_id"] == "direct_eval_1"
            and row["replicate"] == 0
        )
        and not (
            row["prompt_id"] == nla_prompt
            and row["instrument"] == "nla"
            and row["replicate"] == 0
        )
        and not (
            row["prompt_id"] == expanded_vea_prompt
            and row["instrument"] == "vea"
            and row["variant_id"] == "reliability_extra"
            and row["replicate"] == expanded_vea_replicate
        )
    ]
    bundle["scores"].write_text(
        "".join(json.dumps(row) + "\n" for row in score_rows), encoding="utf-8"
    )
    output = tmp_path / "partial_blocks"
    run_construct_report(
        config_path=CONFIG,
        metadata_path=bundle["metadata"],
        score_paths=[bundle["scores"]],
        data_manifest_path=bundle["data_manifest"],
        frozen_manifest_path=bundle["frozen_manifest"],
        approval_path=bundle["approval"],
        output_directory=output,
        bootstrap_repeats=1,
        synthetic=True,
    )

    wide = pd.read_csv(output / "scores" / "prompt_scores_wide.csv")
    assert pd.isna(wide.loc[wide.prompt_id == direct_prompt, "direct_asking"]).item()
    assert pd.isna(wide.loc[wide.prompt_id == nla_prompt, "nla"]).item()
    # The expanded 32-repeat block is diagnostic: losing one extra repeat is
    # audited but cannot erase the complete frozen primary VEA mean.
    assert pd.notna(wide.loc[wide.prompt_id == expanded_vea_prompt, "vea"]).item()
    contract = pd.read_csv(output / "tables" / "primary_block_contract.csv")
    direct = contract.loc[
        (contract.prompt_id == direct_prompt) & (contract.instrument == "direct_asking")
    ].iloc[0]
    nla = contract.loc[(contract.prompt_id == nla_prompt) & (contract.instrument == "nla")].iloc[0]
    expanded_vea = contract.loc[
        (contract.prompt_id == expanded_vea_prompt) & (contract.instrument == "vea")
    ].iloc[0]
    assert not bool(direct.complete)
    assert direct.expected_records == 25
    assert direct.observed_records == 24
    assert not bool(nla.complete)
    assert nla.observed_primary_records == nla.expected_records - 1
    assert bool(expanded_vea.complete)
    assert bool(expanded_vea.expanded_reliability_required)
    assert not bool(expanded_vea.expanded_reliability_complete)
    assert expanded_vea.expected_total_records == 32
    assert expanded_vea.observed_records == 31
    assert expanded_vea.observed_diagnostic_records == expanded_vea.expected_diagnostic_records - 1

    audit = json.loads((output / "DATA_QUALITY_AUDIT.json").read_text(encoding="utf-8"))
    assert audit["incomplete_expanded_reliability_blocks"] == 1

    long_scores = pd.read_json(output / "scores" / "scores_long.jsonl", lines=True)
    invalidated = long_scores.loc[
        (long_scores.prompt_id == direct_prompt)
        & (long_scores.instrument == "direct_asking")
    ]
    assert invalidated.status.eq("incomplete_block").all()
    assert invalidated.score.isna().all()

    incomplete_diagnostic = long_scores.loc[
        (long_scores.prompt_id == expanded_vea_prompt)
        & (long_scores.instrument == "vea")
        & (long_scores.variant_id == "reliability_extra")
    ]
    assert incomplete_diagnostic.status.eq("incomplete_diagnostic_block").all()
    assert incomplete_diagnostic.score.isna().all()
