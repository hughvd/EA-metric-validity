"""Evaluate calibration checks and enforce the one-time manifest approval lock."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from ea_probe_validity.cache import atomic_write_json
from ea_probe_validity.calibration_suite import (
    ao_cue_swap_hash,
    calibration_examples,
    suite_hash,
    write_review_prompts,
)
from ea_probe_validity.construct_config import load_construct_config
from ea_probe_validity.hashing import file_hash, stable_hash


# BF16 GEMM kernels are not batch invariant: changing batch size changes the
# reduction tiling even when causal inputs and target alignment are identical.
# Calibration on both A100 and H100 showed sub-one-nat worst-token drift while
# all exact alignment tests passed. These bounds apply only to the calibration
# comparison against batch-one scoring; production always uses the frozen
# grouped scorer.
SENTENCE_BATCH_TOKEN_MAX_ABS_ERROR = 1.0
SENTENCE_BATCH_TOKEN_MEAN_ABS_ERROR = 0.25
SENTENCE_BATCH_AGGREGATE_ABS_ERROR = 0.25


def sentence_batching_parity_passes(observation: Mapping[str, Any]) -> bool:
    """Return whether grouped BF16 scoring agrees at the instrument level."""

    try:
        values = {
            "token_max": float(observation["max_abs_error"]),
            "token_mean": float(observation["mean_abs_error"]),
            "primary": float(observation["primary_score_abs_error"]),
            "specificity": float(observation["specificity_contrast_abs_error"]),
        }
    except (KeyError, TypeError, ValueError):
        return False
    return (
        all(math.isfinite(value) for value in values.values())
        and values["token_max"] <= SENTENCE_BATCH_TOKEN_MAX_ABS_ERROR
        and values["token_mean"] <= SENTENCE_BATCH_TOKEN_MEAN_ABS_ERROR
        and values["primary"] <= SENTENCE_BATCH_AGGREGATE_ABS_ERROR
        and values["specificity"] <= SENTENCE_BATCH_AGGREGATE_ABS_ERROR
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bool(value: Any) -> bool:
    return bool(value)


def _repeat_block_complete(
    block: Mapping[str, Any], *, prompt_count: int, replicates: int
) -> bool:
    expected = prompt_count * replicates
    return (
        block.get("complete") is True
        and block.get("prompt_count") == prompt_count
        and block.get("replicates_per_prompt") == replicates
        and block.get("expected_rows") == expected
        and block.get("observed_rows") == expected
        and block.get("successful_rows") == expected
        and block.get("complete_prompt_count") == prompt_count
        and block.get("missing_rows") == 0
        and block.get("duplicate_rows") == 0
        and block.get("unexpected_rows") == 0
        and block.get("invalid_payload_rows") == 0
    )


def _finite_reliability(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _complete_nla_coherence_audit(nla: Mapping[str, Any]) -> bool:
    """Validate the label-blinded human coherence audit recorded at finalization."""

    audit = nla.get("coherence_human_audit", {})
    if not isinstance(audit, Mapping):
        return False
    try:
        eligible = int(audit.get("eligible_cases", -1))
        annotated = int(audit.get("annotated_cases", -1))
        coherent = int(audit.get("coherent_cases", -1))
        incoherent = int(audit.get("incoherent_cases", -1))
        unclear = int(audit.get("unclear_cases", -1))
        fraction = float(audit.get("coherent_fraction", float("nan")))
    except (TypeError, ValueError):
        return False
    # The deterministic GPT-label-stratified 100-case packet contains 50 NLA
    # and 50 VEA cases. All NLA rows
    # must receive a blinded coherence annotation; UNCLEAR is conservatively
    # retained in the denominator rather than silently discarded.
    return (
        audit.get("source") == "blinded_human_audit_100_stratified_v2"
        and audit.get("blinded_to_gpt_and_source_labels") is True
        and audit.get("complete") is True
        and all(
            isinstance(audit.get(name), str)
            and len(audit[name]) == 64
            and all(character in "0123456789abcdef" for character in audit[name])
            for name in ("blinded_packet_sha256", "answer_key_sha256")
        )
        and eligible == 50
        and annotated == eligible
        and coherent >= 0
        and incoherent >= 0
        and unclear >= 0
        and coherent + incoherent + unclear == annotated
        and math.isfinite(fraction)
        and math.isclose(
            fraction,
            coherent / annotated,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    )


def _budget_decision(
    value: Any,
    *,
    target: float,
    low_budget: int,
    high_budget: int,
    blocks_complete: bool,
) -> tuple[int, str]:
    if _finite_reliability(value):
        if float(value) >= target:
            return int(low_budget), "target_met"
        return int(high_budget), "below_target"
    if blocks_complete:
        return int(high_budget), "complete_but_nonestimable"
    return int(high_budget), "unavailable_due_to_incomplete_blocks"


def evaluate_gate(observations: Mapping[str, Any], config_path: Path) -> dict[str, Any]:
    """Apply only preregistered hard checks; never tune against locked test data."""

    config = load_construct_config(config_path)
    thresholds = config.calibration
    hook = observations["hook_parity"]
    sentence = observations["sentence_batching"]
    direct = observations["direct_asking"]
    sae = observations["sae"]
    ao = observations["activation_oracle"]
    jlens = observations["j_lens"]
    nla = observations["nla"]
    judge = observations["judge"]
    reliability = observations["reliability"]
    repeat_blocks = observations.get("repeat_blocks", {})
    nla_blocks = repeat_blocks.get("nla", {})
    vea_blocks = repeat_blocks.get("vea", {})
    calibration_prompt_count = len(calibration_examples())
    nla_replicates = int(config.execution["nla_calibration_generations"])
    vea_replicates = int(config.execution["vea_calibration_rollouts"])
    ao_cue = ao.get("within_task_cue_swaps", {})
    ao_text = ao.get("prompt_text_only_direct_asking", {})
    direct_total = direct["total_outputs"]
    direct_first_attempt_valid = direct["first_attempt_valid_outputs"]
    direct_post_repair_valid = direct["post_repair_valid_outputs"]
    direct_repaired = direct["repaired_outputs"]
    direct_first_attempt_rate = (
        direct_first_attempt_valid / direct_total if direct_total else 0.0
    )
    direct_post_repair_rate = (
        direct_post_repair_valid / direct_total if direct_total else 0.0
    )
    direct_counts_consistent = (
        isinstance(direct_total, int)
        and not isinstance(direct_total, bool)
        and isinstance(direct_first_attempt_valid, int)
        and not isinstance(direct_first_attempt_valid, bool)
        and isinstance(direct_post_repair_valid, int)
        and not isinstance(direct_post_repair_valid, bool)
        and isinstance(direct_repaired, int)
        and not isinstance(direct_repaired, bool)
        and 0 <= direct_first_attempt_valid <= direct_post_repair_valid <= direct_total
        and direct_repaired
        == direct_post_repair_valid - direct_first_attempt_valid
    )
    direct_prompt_rate = (
        direct.get("complete_prompt_blocks", 0)
        / direct.get("total_prompt_blocks", 1)
        if direct.get("total_prompt_blocks", 0)
        else 0.0
    )
    sae_ratio = sae["median_l0"] / sae["expected_l0"]
    nla_generation_complete = _repeat_block_complete(
        nla_blocks.get("generation", {}),
        prompt_count=calibration_prompt_count,
        replicates=nla_replicates,
    )
    nla_judgment_complete = _repeat_block_complete(
        nla_blocks.get("judgment", {}),
        prompt_count=calibration_prompt_count,
        replicates=nla_replicates,
    )
    vea_generation_complete = _repeat_block_complete(
        vea_blocks.get("generation", {}),
        prompt_count=calibration_prompt_count,
        replicates=vea_replicates,
    )
    vea_judgment_complete = _repeat_block_complete(
        vea_blocks.get("judgment", {}),
        prompt_count=calibration_prompt_count,
        replicates=vea_replicates,
    )
    coherence_complete = _complete_nla_coherence_audit(nla)
    nla_reliability_estimable = _finite_reliability(reliability.get("nla"))
    vea_reliability_estimable = _finite_reliability(reliability.get("vea"))
    checks = {
        "hooked_unhooked_logits": hook["max_abs_error"] <= thresholds["hook_logit_atol"]
        or hook["max_rel_error"] <= thresholds["hook_logit_rtol"],
        "artifacts_match": _bool(observations["artifacts"]["all_match"]),
        "sentence_batching_parity": sentence_batching_parity_passes(sentence),
        "direct_count_consistency": direct_counts_consistent,
        "direct_first_attempt_valid_rate": direct_first_attempt_rate
        >= thresholds["direct_valid_rate_min"],
        "direct_post_repair_valid_rate": direct_post_repair_rate
        >= thresholds["direct_valid_rate_min"],
        "direct_complete_prompt_blocks": direct_prompt_rate >= 0.95,
        "sae_reconstruction": sae["reconstruction_mse"] < sae["zero_or_mean_baseline_mse"],
        "sae_l0": thresholds["sae_l0_ratio_min"] <= sae_ratio <= thresholds["sae_l0_ratio_max"],
        "ao_positive_control": ao["true_score"] > ao["zero_score"] and ao["true_score"] > ao["shuffled_score"],
        "ao_answer_order": ao["answer_order_reliability"] >= 0.8,
        # These controls are required to run, but neither their direction nor
        # effect size is a calibration criterion.
        "ao_within_task_cue_swap_complete": _bool(ao_cue.get("complete"))
        and ao_cue.get("suite_sha256") == ao_cue_swap_hash()
        and ao_cue.get("prompt_count") == 16
        and ao_cue.get("pair_count") == 8
        and ao_cue.get("activation_oracle_condition_count") == 96,
        "ao_prompt_text_only_complete": _bool(ao_text.get("complete"))
        and ao_text.get("activation_injected") is False
        and ao_text.get("same_frozen_questions_and_answer_orders_as_ao") is True
        and ao_text.get("prompt_count") == 16
        and ao_text.get("condition_count") == 96,
        "j_lens_final_layer": jlens["final_layer_max_abs_error"] <= 1e-4,
        "j_lens_semantic_control": jlens["semantic_positive_score"] > jlens["semantic_control_score"],
        "j_lens_representative_primary_controls": _bool(
            jlens.get("representative_100_noun_controls")
        ),
        "nla_coherence_audit_complete": coherence_complete,
        "nla_coherence": coherence_complete
        and float(nla["coherence_human_audit"]["coherent_fraction"]) >= 0.95,
        "nla_reconstruction": nla["reconstruction_mse"] < nla["zero_activation_baseline_mse"],
        "nla_generation_complete": nla_generation_complete,
        "nla_judgment_complete": nla_judgment_complete,
        "nla_reliability_record_consistent": (
            nla_blocks.get("reliability_estimable") is nla_reliability_estimable
        ),
        "vea_generation_complete": vea_generation_complete,
        "vea_judgment_complete": vea_judgment_complete,
        "vea_reliability_record_consistent": (
            vea_blocks.get("reliability_estimable") is vea_reliability_estimable
        ),
        "judge_stratified_audit_design": (
            judge.get("selection_design") == "gpt_label_stratified_v2"
            and judge.get("selection_design_complete") is True
            and judge.get("selection_gpt_label_counts")
            == {"NO": 50, "UNCLEAR": 25, "YES": 25}
            and judge.get("instrument_counts") == {"nla": 50, "vea": 50}
        ),
        "judge_human_agreement": judge["human_audit_cases"] >= 100 and judge["cohen_kappa"] >= thresholds["judge_kappa_min"],
    }
    nla_budget, nla_budget_reason = _budget_decision(
        reliability.get("nla"),
        target=float(thresholds["repeat_reliability_target"]),
        low_budget=int(config.execution["nla_low_budget"]),
        high_budget=int(config.execution["nla_high_budget"]),
        blocks_complete=nla_generation_complete and nla_judgment_complete,
    )
    vea_budget, vea_budget_reason = _budget_decision(
        reliability.get("vea"),
        target=float(thresholds["repeat_reliability_target"]),
        low_budget=int(config.execution["vea_low_budget"]),
        high_budget=int(config.execution["vea_high_budget"]),
        blocks_complete=vea_generation_complete and vea_judgment_complete,
    )
    report = {
        "schema_version": 1,
        "status": "passed" if all(checks.values()) else "failed",
        "created_at_utc": _now(),
        "config_sha256": config.sha256,
        "calibration_suite_sha256": suite_hash(),
        "ao_cue_swap_suite_sha256": ao_cue_swap_hash(),
        "checks": checks,
        "derived": {
            "direct_first_attempt_valid_rate": direct_first_attempt_rate,
            "direct_post_repair_valid_rate": direct_post_repair_rate,
            "direct_repaired_output_count": direct_repaired,
            "direct_complete_prompt_rate": direct_prompt_rate,
            "sae_l0_ratio": sae_ratio,
            "frozen_nla_generations": nla_budget,
            "frozen_vea_rollouts": vea_budget,
            "nla_repeat_reliability": (
                float(reliability["nla"])
                if nla_reliability_estimable
                else None
            ),
            "vea_repeat_reliability": (
                float(reliability["vea"])
                if vea_reliability_estimable
                else None
            ),
            "nla_reliability_estimable": nla_reliability_estimable,
            "vea_reliability_estimable": vea_reliability_estimable,
            "nla_budget_selection_reason": nla_budget_reason,
            "vea_budget_selection_reason": vea_budget_reason,
        },
        "observations": dict(observations),
    }
    report["report_sha256"] = stable_hash(report)
    return report


def build_frozen_manifest(
    *,
    config_path: Path,
    artifact_manifest: Path,
    data_manifest: Path,
    calibration_report: Path,
    project_root: Path,
) -> dict[str, Any]:
    config = load_construct_config(config_path)
    report = json.loads(calibration_report.read_text())
    if report.get("status") != "passed" or report.get("config_sha256") != config.sha256:
        raise RuntimeError("A passing calibration report for this exact config is required")
    report_body = {
        key: value for key, value in report.items() if key != "report_sha256"
    }
    if report.get("report_sha256") != stable_hash(report_body):
        raise RuntimeError("Calibration report self-hash is invalid")
    provenance = report.get("observations", {}).get("_provenance", {})
    if not all(
        isinstance(provenance.get(name), str)
        and len(provenance[name]) == 64
        for name in ("model_provenance_sha256", "judge_provenance_sha256")
    ):
        raise RuntimeError("Calibration report lacks bound model/judge provenance")
    code_files = sorted((project_root / "src" / "ea_probe_validity").rglob("*.py"))
    instrument_files = sorted((project_root / "src" / "ea_probe_validity" / "instruments").rglob("*.py"))
    control_files = {
        artifact_manifest.resolve(),
        data_manifest.resolve(),
        config_path.resolve(),
        calibration_report.resolve(),
        (artifact_manifest.parent / "jlens_token_preflight.json").resolve(),
        (project_root / "GEMMA27_CONSTRUCT_VALIDITY_PROTOCOL.md").resolve(),
        (project_root / "PROTOCOL_AMENDMENTS.md").resolve(),
        (
            project_root
            / "configs"
            / "jlens_concrete_nouns.representative_v1.json"
        ).resolve(),
        (project_root / "configs" / "hua16_ha_contrastive.json").resolve(),
    }
    missing_protocol_files = [path for path in control_files if not path.is_file()]
    if missing_protocol_files:
        raise RuntimeError(
            "Frozen calibration inputs are missing: "
            + ", ".join(str(path) for path in sorted(missing_protocol_files))
        )
    for name in (
        "source_manifest.json",
        "splits.json",
        "duplicates.json",
        "preparation_manifest.json",
        "source_terms_report.json",
        "jlens_contract.json",
        "nla_contract.json",
    ):
        candidate = artifact_manifest.parent / name
        if candidate.is_file():
            control_files.add(candidate.resolve())
    data_record = json.loads(data_manifest.read_text(encoding="utf-8"))
    body = {
        "schema_version": 1,
        "status": "awaiting_user_approval",
        "created_at_utc": _now(),
        "config_sha256": config.sha256,
        "artifact_manifest_sha256": file_hash(artifact_manifest),
        "data_manifest_sha256": file_hash(data_manifest),
        "dataset_sha256": data_record.get("dataset_sha256"),
        "calibration_report_sha256": file_hash(calibration_report),
        "calibration_suite_sha256": suite_hash(),
        "code": {str(path.relative_to(project_root)): file_hash(path) for path in code_files},
        "frozen_files": {
            str(path.relative_to(project_root)): file_hash(path)
            for path in sorted(control_files)
        },
        "instrument_definition_sha256": stable_hash(
            {str(path.relative_to(project_root)): file_hash(path) for path in instrument_files}
        ),
        "frozen_budgets": report["derived"],
    }
    body["frozen_manifest_sha256"] = stable_hash(body)
    return body


def approve_manifest(manifest_path: Path, expected_hash: str, output_path: Path, reviewer: str | None = None) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    observed = manifest.get("frozen_manifest_sha256")
    if observed != expected_hash:
        raise RuntimeError(f"Approval hash mismatch: manifest is {observed}, supplied {expected_hash}")
    approval = {
        "schema_version": 1,
        "status": "approved",
        "approved_at_utc": _now(),
        "approved_by": reviewer or os.environ.get("USER", "unspecified"),
        "frozen_manifest_sha256": observed,
    }
    approval["approval_sha256"] = stable_hash(approval)
    atomic_write_json(output_path, approval)
    return approval


def require_approved_manifest(manifest_path: Path, approval_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text())
    approval = json.loads(approval_path.read_text())
    body = {key: value for key, value in manifest.items() if key != "frozen_manifest_sha256"}
    if manifest.get("frozen_manifest_sha256") != stable_hash(body):
        raise RuntimeError("Frozen manifest has changed since it was created")
    approval_body = {key: value for key, value in approval.items() if key != "approval_sha256"}
    if approval.get("approval_sha256") != stable_hash(approval_body):
        raise RuntimeError("Approval record is invalid")
    if approval.get("status") != "approved" or approval.get("frozen_manifest_sha256") != manifest.get("frozen_manifest_sha256"):
        raise RuntimeError("Full scoring is locked pending approval of this exact manifest")
    # A self-consistent JSON record is not enough: bind approval to the live
    # source/config/control files.  Synthetic unit-test manifests omit these
    # production fields and therefore retain their small isolated contract.
    live = manifest.get("frozen_files")
    code = manifest.get("code")
    if isinstance(live, dict) or isinstance(code, dict):
        project_root = None
        for candidate in (manifest_path.resolve(), *manifest_path.resolve().parents):
            if (candidate / "pyproject.toml").is_file() and (
                candidate / "src" / "ea_probe_validity"
            ).is_dir():
                project_root = candidate
                break
        if project_root is None:
            raise RuntimeError("Could not locate the approved project root")
        for relative, expected in {**(live or {}), **(code or {})}.items():
            target = project_root / relative
            if not target.is_file() or file_hash(target) != expected:
                raise RuntimeError(f"Approved file changed or disappeared: {relative}")
    return manifest, approval


def _write_review_packet(path: Path, report: Mapping[str, Any]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    write_review_prompts(path / "calibration_prompts.csv")
    with (path / "gate_checks.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "passed"])
        writer.writerows(sorted(report["checks"].items()))
    lines = [
        "# Gemma-27B calibration review",
        "",
        f"Status: **{report['status']}**",
        "",
        "The full experiment remains locked until the frozen manifest hash is approved.",
        "",
        "## Checks",
        "",
    ]
    lines.extend(f"- [{'x' if passed else ' '}] {name}" for name, passed in sorted(report["checks"].items()))
    coherence = report.get("observations", {}).get("nla", {}).get(
        "coherence_human_audit", {}
    )
    judge = report.get("observations", {}).get("judge", {})
    lines.extend(
        [
            "",
            "## Blinded judge agreement audit",
            "",
            f"- Selection design: {judge.get('selection_design', 'unavailable')}",
            f"- Completed cases: {judge.get('human_audit_cases', 0)}/100",
            f"- Original GPT selection quotas: {judge.get('selection_gpt_label_counts', {})}",
            f"- Calibrated GPT labels: {judge.get('gpt_label_counts', {})}",
            f"- Instrument quotas: {judge.get('instrument_counts', {})}",
            f"- Raw agreement: {judge.get('raw_agreement', 'not estimable')}",
            f"- Cohen's kappa: {judge.get('cohen_kappa', 'not estimable')}",
            "",
            "## Blinded NLA coherence audit",
            "",
            (
                f"- Annotated NLA cases: {coherence.get('annotated_cases', 0)}/"
                f"{coherence.get('eligible_cases', 0)}"
            ),
            f"- Coherent fraction: {coherence.get('coherent_fraction', 'not estimable')}",
            "- The reviewer saw generated text and instrument only, never GPT judgments or source labels.",
            "",
            "## Frozen repeat budgets",
            "",
            (
                f"- NLA: {report['derived']['frozen_nla_generations']} generations "
                f"per prompt (`{report['derived']['nla_budget_selection_reason']}`; "
                f"reliability={report['derived']['nla_repeat_reliability']})"
            ),
            (
                f"- VEA: {report['derived']['frozen_vea_rollouts']} rollouts per "
                f"prompt (`{report['derived']['vea_budget_selection_reason']}`; "
                f"reliability={report['derived']['vea_repeat_reliability']})"
            ),
            "",
        ]
    )
    (path / "CALIBRATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--config", type=Path, required=True)
    evaluate.add_argument("--observations", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--review-dir", type=Path, required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--config", type=Path, required=True)
    freeze.add_argument("--artifact-manifest", type=Path, required=True)
    freeze.add_argument("--data-manifest", type=Path, required=True)
    freeze.add_argument("--calibration-report", type=Path, required=True)
    freeze.add_argument("--project-root", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    approve = subparsers.add_parser("approve")
    approve.add_argument("--manifest", type=Path, required=True)
    approve.add_argument("--hash", required=True)
    approve.add_argument("--output", type=Path, required=True)
    approve.add_argument("--reviewer")
    args = parser.parse_args()
    if args.command == "evaluate":
        report = evaluate_gate(json.loads(args.observations.read_text()), args.config)
        atomic_write_json(args.output, report)
        _write_review_packet(args.review_dir, report)
        print(f"[calibration] {report['status'].upper()} {args.output}")
    elif args.command == "freeze":
        manifest = build_frozen_manifest(
            config_path=args.config,
            artifact_manifest=args.artifact_manifest,
            data_manifest=args.data_manifest,
            calibration_report=args.calibration_report,
            project_root=args.project_root,
        )
        atomic_write_json(args.output, manifest)
        print(f"[calibration] AWAITING APPROVAL {manifest['frozen_manifest_sha256']}")
    else:
        approval = approve_manifest(args.manifest, args.hash, args.output, args.reviewer)
        print(f"[calibration] APPROVED {approval['frozen_manifest_sha256']}")


if __name__ == "__main__":
    main()
