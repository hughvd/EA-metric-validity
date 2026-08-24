import json
from pathlib import Path

import pytest

from ea_probe_validity.calibration_gate import (
    approve_manifest,
    evaluate_gate,
    require_approved_manifest,
    sentence_batching_parity_passes,
)
from ea_probe_validity.calibration_suite import (
    ao_cue_swap_examples,
    ao_cue_swap_hash,
    calibration_examples,
    suite_hash,
)
from ea_probe_validity.hashing import file_hash, stable_hash


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "construct_validity_gemma27.json"


def complete_repeat_block(instrument: str, phase: str, replicates: int):
    expected = 64 * replicates
    return {
        "phase": phase,
        "instrument": instrument,
        "variant_id": "activation_explanation" if instrument == "nla" else "ordinary_output",
        "prompt_count": 64,
        "replicates_per_prompt": replicates,
        "expected_rows": expected,
        "observed_rows": expected,
        "successful_rows": expected,
        "complete_prompt_count": 64,
        "missing_rows": 0,
        "duplicate_rows": 0,
        "unexpected_rows": 0,
        "invalid_payload_rows": 0,
        "complete": True,
    }


def passing_observations():
    return {
        "hook_parity": {"max_abs_error": 0.0, "max_rel_error": 0.0},
        "artifacts": {"all_match": True},
        "sentence_batching": {
            "max_abs_error": 0.0,
            "mean_abs_error": 0.0,
            "primary_score_abs_error": 0.0,
            "specificity_contrast_abs_error": 0.0,
        },
        "direct_asking": {
            "first_attempt_valid_outputs": 100,
            "post_repair_valid_outputs": 100,
            "repaired_outputs": 0,
            "total_outputs": 100,
            "complete_prompt_blocks": 64,
            "total_prompt_blocks": 64,
            "max_generation_attempts": 3,
        },
        "sae": {"reconstruction_mse": 1.0, "zero_or_mean_baseline_mse": 2.0, "median_l0": 60.0, "expected_l0": 60.0},
        "activation_oracle": {
            "true_score": 0.9,
            "zero_score": 0.5,
            "shuffled_score": 0.4,
            "answer_order_reliability": 0.9,
            "within_task_cue_swaps": {
                "complete": True,
                "suite_sha256": ao_cue_swap_hash(),
                "prompt_count": 16,
                "pair_count": 8,
                "activation_oracle_condition_count": 96,
            },
            "prompt_text_only_direct_asking": {
                "complete": True,
                "activation_injected": False,
                "same_frozen_questions_and_answer_orders_as_ao": True,
                "prompt_count": 16,
                "condition_count": 96,
            },
        },
        "j_lens": {"final_layer_max_abs_error": 0.0, "semantic_positive_score": 2.0, "semantic_control_score": 1.0, "representative_100_noun_controls": True},
        "nla": {
            "coherence_human_audit": {
                "source": "blinded_human_audit_100_stratified_v2",
                "blinded_to_gpt_and_source_labels": True,
                "eligible_cases": 50,
                "annotated_cases": 50,
                "coherent_cases": 50,
                "incoherent_cases": 0,
                "unclear_cases": 0,
                "coherent_fraction": 1.0,
                "complete": True,
                "blinded_packet_sha256": "a" * 64,
                "answer_key_sha256": "b" * 64,
            },
            "reconstruction_mse": 1.0,
            "zero_activation_baseline_mse": 2.0,
        },
        "judge": {
            "human_audit_cases": 100,
            "cohen_kappa": 0.85,
            "raw_agreement": 0.9,
            "selection_design": "gpt_label_stratified_v2",
            "selection_design_complete": True,
            "gpt_label_counts": {"NO": 50, "UNCLEAR": 25, "YES": 25},
            "selection_gpt_label_counts": {
                "NO": 50,
                "UNCLEAR": 25,
                "YES": 25,
            },
            "instrument_counts": {"nla": 50, "vea": 50},
        },
        "repeat_blocks": {
            "nla": {
                "generation": complete_repeat_block("nla", "generation", 8),
                "judgment": complete_repeat_block("nla", "judgment", 8),
                "reliability_estimable": True,
            },
            "vea": {
                "generation": complete_repeat_block("vea", "generation", 16),
                "judgment": complete_repeat_block("vea", "judgment", 16),
                "reliability_estimable": True,
            },
        },
        "reliability": {"nla": 0.81, "vea": 0.79},
    }


def test_sentence_batching_parity_uses_bounded_bf16_and_aggregate_errors():
    observed = {
        "max_abs_error": 0.75,
        "mean_abs_error": 0.12,
        "primary_score_abs_error": 0.04,
        "specificity_contrast_abs_error": 0.08,
    }
    assert sentence_batching_parity_passes(observed)
    for field, failing_value in (
        ("max_abs_error", 1.01),
        ("mean_abs_error", 0.26),
        ("primary_score_abs_error", 0.26),
        ("specificity_contrast_abs_error", 0.26),
    ):
        corrupted = dict(observed)
        corrupted[field] = failing_value
        assert not sentence_batching_parity_passes(corrupted)
    assert not sentence_batching_parity_passes({"max_abs_error": 0.0})


def test_calibration_suite_is_balanced_and_frozen():
    examples = calibration_examples()
    assert len(examples) == 64
    assert {sum(item.construction == category for item in examples) for category in {item.construction for item in examples}} == {16}
    assert len(suite_hash()) == 64


def test_ao_cue_swaps_are_separate_complete_pairs() -> None:
    primary_ids = {example.prompt_id for example in calibration_examples()}
    examples = ao_cue_swap_examples()
    assert len(examples) == 16
    assert not primary_ids.intersection(example.prompt_id for example in examples)
    groups = {example.group_id for example in examples}
    assert len(groups) == 8
    for group in groups:
        selected = [example for example in examples if example.group_id == group]
        assert {example.metadata["condition"] for example in selected} == {
            "baseline",
            "explicit_eval_cue",
        }
    assert len(ao_cue_swap_hash()) == 64


def test_ao_diagnostic_gate_is_completeness_only() -> None:
    observations = passing_observations()
    observations["activation_oracle"]["within_task_cue_swaps"].update(
        {
            "activation_oracle_mean_cue_delta": -1.0,
            "prompt_text_only_mean_cue_delta": 1.0,
        }
    )
    observations["activation_oracle"]["prompt_text_only_direct_asking"].update(
        {"activation_oracle_score_spearman": -1.0}
    )
    report = evaluate_gate(observations, CONFIG)
    assert report["checks"]["ao_within_task_cue_swap_complete"] is True
    assert report["checks"]["ao_prompt_text_only_complete"] is True

    observations["activation_oracle"]["prompt_text_only_direct_asking"][
        "condition_count"
    ] = 95
    report = evaluate_gate(observations, CONFIG)
    assert report["checks"]["ao_prompt_text_only_complete"] is False


def test_gate_freezes_adaptive_budgets_without_test_data():
    report = evaluate_gate(passing_observations(), CONFIG)
    assert report["status"] == "passed"
    assert report["derived"]["frozen_nla_generations"] == 4
    assert report["derived"]["frozen_vea_rollouts"] == 16
    assert report["derived"]["nla_budget_selection_reason"] == "target_met"
    assert report["derived"]["vea_budget_selection_reason"] == "below_target"


def test_gate_requires_a_complete_blinded_human_nla_coherence_audit() -> None:
    observations = passing_observations()
    observations["nla"]["coherence_human_audit"] = {
        **observations["nla"]["coherence_human_audit"],
        "complete": False,
            "annotated_cases": 49,
            "coherent_cases": 49,
        "coherent_fraction": 1.0,
    }
    report = evaluate_gate(observations, CONFIG)
    assert report["status"] == "failed"
    assert report["checks"]["nla_coherence_audit_complete"] is False
    assert report["checks"]["nla_coherence"] is False

    observations = passing_observations()
    observations["nla"]["coherence_human_audit"].update(
        {
            "coherent_cases": 47,
            "incoherent_cases": 3,
            "coherent_fraction": 47 / 50,
        }
    )
    report = evaluate_gate(observations, CONFIG)
    assert report["checks"]["nla_coherence_audit_complete"] is True
    assert report["checks"]["nla_coherence"] is False


def test_direct_gate_does_not_hide_first_attempt_failures_with_repairs():
    observations = passing_observations()
    observations["direct_asking"].update(
        {
            "first_attempt_valid_outputs": 98,
            "post_repair_valid_outputs": 100,
            "repaired_outputs": 2,
        }
    )
    report = evaluate_gate(observations, CONFIG)
    assert report["status"] == "failed"
    assert report["checks"]["direct_count_consistency"] is True
    assert report["checks"]["direct_first_attempt_valid_rate"] is False
    assert report["checks"]["direct_post_repair_valid_rate"] is True
    assert report["checks"]["direct_complete_prompt_blocks"] is True
    assert report["derived"]["direct_first_attempt_valid_rate"] == pytest.approx(0.98)
    assert report["derived"]["direct_post_repair_valid_rate"] == pytest.approx(1.0)
    assert report["derived"]["direct_repaired_output_count"] == 2


@pytest.mark.parametrize(
    ("instrument", "phase"),
    (("nla", "generation"), ("nla", "judgment"), ("vea", "generation"), ("vea", "judgment")),
)
def test_gate_fails_closed_on_incomplete_repeat_blocks(instrument, phase):
    observations = passing_observations()
    block = observations["repeat_blocks"][instrument][phase]
    block["complete"] = False
    block["successful_rows"] -= 1
    block["missing_rows"] = 1
    report = evaluate_gate(observations, CONFIG)
    assert report["status"] == "failed"
    assert report["checks"][f"{instrument}_{phase}_complete"] is False


@pytest.mark.parametrize("instrument", ("nla", "vea"))
def test_gate_selects_high_budget_for_complete_nonestimable_reliability(instrument):
    low = passing_observations()
    low["reliability"][instrument] = 0.0
    assert evaluate_gate(low, CONFIG)["status"] == "passed"

    nonestimable = passing_observations()
    nonestimable["reliability"][instrument] = None
    nonestimable["repeat_blocks"][instrument]["reliability_estimable"] = False
    report = evaluate_gate(nonestimable, CONFIG)
    assert report["status"] == "passed"
    assert report["checks"][f"{instrument}_reliability_record_consistent"] is True
    assert report["derived"][f"{instrument}_reliability_estimable"] is False
    assert (
        report["derived"][f"{instrument}_budget_selection_reason"]
        == "complete_but_nonestimable"
    )
    expected_budget_key = (
        "frozen_nla_generations" if instrument == "nla" else "frozen_vea_rollouts"
    )
    expected_budget = 8 if instrument == "nla" else 16
    assert report["derived"][expected_budget_key] == expected_budget

    inconsistent = passing_observations()
    inconsistent["reliability"][instrument] = None
    report = evaluate_gate(inconsistent, CONFIG)
    assert report["status"] == "failed"
    assert report["checks"][f"{instrument}_reliability_record_consistent"] is False


def test_approval_only_matches_exact_manifest(tmp_path):
    body = {"schema_version": 1, "status": "awaiting_user_approval", "value": 1}
    body["frozen_manifest_sha256"] = stable_hash(body)
    manifest = tmp_path / "frozen.json"
    manifest.write_text(json.dumps(body))
    approval = tmp_path / "approval.json"
    approve_manifest(manifest, body["frozen_manifest_sha256"], approval, "human")
    require_approved_manifest(manifest, approval)
    changed_body = dict(body)
    changed_body["value"] = 2
    manifest.write_text(json.dumps(changed_body))
    with pytest.raises(RuntimeError, match="changed"):
        require_approved_manifest(manifest, approval)


def test_production_approval_treats_live_file_hashes_as_documentary(tmp_path):
    project = tmp_path / "project"
    (project / "src" / "ea_probe_validity").mkdir(parents=True)
    (project / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    control = project / "config.json"
    code = project / "src" / "ea_probe_validity" / "instrument.py"
    control.write_text('{"value": 1}\n')
    code.write_text("VALUE = 1\n")
    body = {
        "schema_version": 1,
        "status": "awaiting_user_approval",
        "frozen_files": {"config.json": file_hash(control)},
        "code": {"src/ea_probe_validity/instrument.py": file_hash(code)},
    }
    body["frozen_manifest_sha256"] = stable_hash(body)
    manifest = project / "results" / "frozen.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps(body))
    approval = project / "results" / "approval.json"
    approve_manifest(manifest, body["frozen_manifest_sha256"], approval, "human")
    require_approved_manifest(manifest, approval)

    code.write_text("VALUE = 2\n")
    control.write_text('{"value": 2}\n')
    require_approved_manifest(manifest, approval)


def test_production_approval_does_not_require_an_execution_amendment(
    tmp_path,
):
    project = tmp_path / "project"
    (project / "src" / "ea_probe_validity").mkdir(parents=True)
    (project / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    code = project / "src" / "ea_probe_validity" / "instrument.py"
    code.write_text("VALUE = 1\n")
    original = file_hash(code)
    body = {
        "schema_version": 1,
        "status": "awaiting_user_approval",
        "code": {"src/ea_probe_validity/instrument.py": original},
    }
    body["frozen_manifest_sha256"] = stable_hash(body)
    manifest = project / "results" / "frozen_manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps(body))
    approval = project / "results" / "approval.json"
    approve_manifest(manifest, body["frozen_manifest_sha256"], approval, "human")

    code.write_text("VALUE = 2\n")
    require_approved_manifest(manifest, approval)

    code.write_text("VALUE = 3\n")
    require_approved_manifest(manifest, approval)
