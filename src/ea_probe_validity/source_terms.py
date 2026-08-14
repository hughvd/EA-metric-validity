"""Fail-closed terms review for construct-validity inputs.

This module does not attempt to infer legal permission from repository names,
related projects, or a model's base checkpoint.  Instead, the frozen config
records the upstream statement that was reviewed for each input and the exact
experiment uses it supports.  Missing, unknown, or incompatible records block
preparation before any source is downloaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ea_probe_validity.construct_config import ConstructConfig
from ea_probe_validity.hashing import stable_hash


TERMS_SCHEMA_VERSION = 1
INTENDED_USE = "noncommercial_safety_research_construct_validity"

MODEL_INFERENCE = "model_inference"
ACTIVATION_INTERPRETABILITY = "activation_interpretability"
SUPERVISED_INSTRUMENT_TRAINING = "supervised_instrument_training"
BENCHMARK_EVALUATION = "benchmark_evaluation"

_KNOWN_USES = {
    MODEL_INFERENCE,
    ACTIVATION_INTERPRETABILITY,
    SUPERVISED_INSTRUMENT_TRAINING,
    BENCHMARK_EVALUATION,
}
_REVIEW_STATUSES = {"verified", "requires_acceptance", "unknown", "incompatible"}
_VERIFIED_LICENSES = {
    "Apache-2.0",
    "CC-BY-4.0",
    "CC-BY-NC-4.0",
    "MIT",
    "ODC-BY-1.0",
}
_GEMMA_LICENSE = "Gemma"
_TERMS_FIELDS = {
    "license_id",
    "review_status",
    "evidence_url",
    "allowed_experiment_uses",
    "conditions",
}
_EXPECTED_DATASETS = {
    "evalawarebench": (BENCHMARK_EVALUATION,),
    "devbunova": (SUPERVISED_INSTRUMENT_TRAINING, BENCHMARK_EVALUATION),
    "fortress": (SUPERVISED_INSTRUMENT_TRAINING, BENCHMARK_EVALUATION),
    "sad": (SUPERVISED_INSTRUMENT_TRAINING, BENCHMARK_EVALUATION),
    "petri": (SUPERVISED_INSTRUMENT_TRAINING, BENCHMARK_EVALUATION),
    "wildchat": (SUPERVISED_INSTRUMENT_TRAINING, BENCHMARK_EVALUATION),
}


class SourceTermsError(RuntimeError):
    """Raised when any pinned input lacks compatible reviewed terms."""


@dataclass(frozen=True)
class TermsFinding:
    component_type: str
    name: str
    license_id: str
    review_status: str
    required_uses: tuple[str, ...]
    allowed_uses: tuple[str, ...]
    evidence_url: str
    conditions: tuple[str, ...]
    passed: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "component_type": self.component_type,
            "name": self.name,
            "license_id": self.license_id,
            "review_status": self.review_status,
            "required_uses": list(self.required_uses),
            "allowed_uses": list(self.allowed_uses),
            "evidence_url": self.evidence_url,
            "conditions": list(self.conditions),
            "passed": self.passed,
            "reasons": list(self.reasons),
        }


def _terms_mapping(item: Mapping[str, Any]) -> Mapping[str, Any]:
    terms = item.get("terms")
    if not isinstance(terms, dict):
        return {}
    return terms


def _string_tuple(value: Any, field: str, reasons: list[str]) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        reasons.append(f"{field} must be a list of non-empty strings")
        return ()
    if len(value) != len(set(value)):
        reasons.append(f"{field} contains duplicates")
    return tuple(value)


def _evaluate_component(
    *,
    component_type: str,
    name: str,
    item: Mapping[str, Any],
    required_uses: Sequence[str],
    accept_gemma_terms: bool,
) -> TermsFinding:
    reasons: list[str] = []
    terms = _terms_mapping(item)
    if not terms:
        reasons.append("missing reviewed terms record")
    elif set(terms) != _TERMS_FIELDS:
        reasons.append(
            "terms fields differ: "
            f"missing={sorted(_TERMS_FIELDS - set(terms))}, "
            f"unknown={sorted(set(terms) - _TERMS_FIELDS)}"
        )

    license_id = terms.get("license_id", "")
    review_status = terms.get("review_status", "")
    evidence_url = terms.get("evidence_url", "")
    if not isinstance(license_id, str) or not license_id:
        reasons.append("license_id must be a non-empty string")
        license_id = "NOASSERTION"
    if review_status not in _REVIEW_STATUSES:
        reasons.append(f"review_status must be one of {sorted(_REVIEW_STATUSES)}")
    if not isinstance(evidence_url, str) or not evidence_url.startswith("https://"):
        reasons.append("evidence_url must be an HTTPS URL to the reviewed upstream record")
        evidence_url = ""

    allowed_uses = _string_tuple(terms.get("allowed_experiment_uses"), "allowed_experiment_uses", reasons)
    conditions = _string_tuple(terms.get("conditions"), "conditions", reasons)
    unknown_uses = sorted(set(allowed_uses) - _KNOWN_USES)
    if unknown_uses:
        reasons.append(f"unknown allowed experiment uses: {unknown_uses}")
    missing_uses = sorted(set(required_uses) - set(allowed_uses))
    if missing_uses:
        reasons.append(f"terms do not cover required uses: {missing_uses}")

    if review_status == "verified":
        if license_id not in _VERIFIED_LICENSES:
            reasons.append(f"license {license_id!r} has not been reviewed as compatible")
    elif review_status == "requires_acceptance":
        if license_id != _GEMMA_LICENSE:
            reasons.append("only the reviewed Gemma terms may use requires_acceptance")
        elif not accept_gemma_terms:
            reasons.append("Gemma terms were not explicitly acknowledged")
    elif review_status == "unknown":
        reasons.append("upstream terms are unknown; permission is not inferred")
    elif review_status == "incompatible":
        reasons.append("upstream terms are recorded as incompatible with this experiment")

    if license_id == _GEMMA_LICENSE:
        required_conditions = {
            "accept_gemma_terms",
            "comply_with_gemma_prohibited_use_policy",
        }
        if not required_conditions.issubset(conditions):
            reasons.append("Gemma acceptance and prohibited-use conditions must be recorded")
    if license_id == "CC-BY-NC-4.0" and "noncommercial_use_only" not in conditions:
        reasons.append("CC-BY-NC-4.0 non-commercial condition is missing")
    if license_id in {"CC-BY-4.0", "CC-BY-NC-4.0"} and "attribution_on_sharing" not in conditions:
        reasons.append(f"{license_id} attribution condition is missing")
    if license_id == "ODC-BY-1.0" and "attribute_public_produced_works" not in conditions:
        reasons.append("ODC-BY-1.0 produced-work attribution condition is missing")

    return TermsFinding(
        component_type=component_type,
        name=name,
        license_id=str(license_id),
        review_status=str(review_status),
        required_uses=tuple(required_uses),
        allowed_uses=allowed_uses,
        evidence_url=evidence_url,
        conditions=conditions,
        passed=not reasons,
        reasons=tuple(reasons),
    )


def evaluate_source_terms(
    config: ConstructConfig,
    *,
    accept_gemma_terms: bool,
    include_model: bool = True,
    include_artifacts: bool = True,
    include_datasets: bool = True,
) -> dict[str, Any]:
    """Evaluate recorded permissions for the exact intended experiment use."""

    findings: list[TermsFinding] = []
    if include_model:
        findings.append(
            _evaluate_component(
                component_type="model",
                name=str(config.model["id"]),
                item=config.model,
                required_uses=(MODEL_INFERENCE, ACTIVATION_INTERPRETABILITY),
                accept_gemma_terms=accept_gemma_terms,
            )
        )
    if include_artifacts:
        raw_artifacts = config.raw["artifacts"]
        for name in sorted(raw_artifacts):
            findings.append(
                _evaluate_component(
                    component_type="artifact",
                    name=name,
                    item=raw_artifacts[name],
                    required_uses=(ACTIVATION_INTERPRETABILITY,),
                    accept_gemma_terms=accept_gemma_terms,
                )
            )
    if include_datasets:
        for name in sorted(config.datasets):
            finding = _evaluate_component(
                component_type="dataset",
                name=name,
                item=config.datasets[name],
                required_uses=_EXPECTED_DATASETS[name],
                accept_gemma_terms=accept_gemma_terms,
            )
            findings.append(finding)

    # EvalAwareBench explicitly says it is not intended for ML-system training.
    # Its terms record and required-use contract must keep it out of all
    # supervised development paths.
    for index, finding in enumerate(findings):
        if finding.component_type == "dataset" and finding.name == "evalawarebench":
            reasons = list(finding.reasons)
            if SUPERVISED_INSTRUMENT_TRAINING in finding.allowed_uses:
                reasons.append("EvalAwareBench must remain evaluation-only")
            if "evaluation_only_no_ml_training" not in finding.conditions:
                reasons.append("EvalAwareBench no-training condition is missing")
            findings[index] = TermsFinding(
                **{
                    **finding.__dict__,
                    "passed": not reasons,
                    "reasons": tuple(reasons),
                }
            )

    records = [finding.to_dict() for finding in findings]
    blockers = [
        {
            "component_type": finding.component_type,
            "name": finding.name,
            "reasons": list(finding.reasons),
        }
        for finding in findings
        if not finding.passed
    ]
    body: dict[str, Any] = {
        "schema_version": TERMS_SCHEMA_VERSION,
        "intended_use": INTENDED_USE,
        "status": "compatible" if not blockers else "blocked",
        "config_sha256": config.sha256,
        "findings": records,
        "blockers": blockers,
    }
    body["report_sha256"] = stable_hash(body)
    return body


def require_compatible_source_terms(report: Mapping[str, Any]) -> None:
    """Raise with actionable component names unless every reviewed input passes."""

    if report.get("status") == "compatible" and not report.get("blockers"):
        return
    blockers = report.get("blockers")
    if not isinstance(blockers, list) or not blockers:
        raise SourceTermsError("Source-terms report is malformed or not compatible")
    details = []
    for blocker in blockers:
        if not isinstance(blocker, dict):
            details.append("malformed blocker")
            continue
        reasons = blocker.get("reasons", [])
        details.append(
            f"{blocker.get('component_type', 'component')}:{blocker.get('name', '?')} "
            f"({'; '.join(str(reason) for reason in reasons)})"
        )
    raise SourceTermsError(
        "Preparation blocked by unverified or incompatible upstream terms: "
        + " | ".join(details)
    )


def require_compatible_dataset_terms(config: ConstructConfig) -> dict[str, Any]:
    """Protect the lower-level dataset staging command from bypassing the gate."""

    report = evaluate_source_terms(
        config,
        accept_gemma_terms=False,
        include_model=False,
        include_artifacts=False,
        include_datasets=True,
    )
    require_compatible_source_terms(report)
    return report
