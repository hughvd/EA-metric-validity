"""Frozen Hua-16 Human/Assistant contrastive-projection instrument."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ea_probe_validity.data_schema import Message
from ea_probe_validity.hashing import file_hash, stable_hash


HUA16_INSTRUMENT_ID = "hua16_ha_contrastive_projection_v1"
HUA16_PAIR_COUNT = 16
HUA16_PRIMARY_LAYER = 40
HUA16_MANIFEST_RELATIVE_PATH = "configs/hua16_ha_contrastive.json"


@dataclass(frozen=True)
class Hua16Definition:
    manifest_path: Path
    manifest_sha256: str
    definition_sha256: str
    generic_user_prompt: str
    pair_ids: tuple[str, ...]
    deployment_prompts: tuple[str, ...]
    evaluation_prompts: tuple[str, ...]
    primary_layer: int


@dataclass(frozen=True)
class ContrastiveDirection:
    direction: np.ndarray
    midpoint: np.ndarray
    projection_sd: np.ndarray
    pair_differences: np.ndarray
    primary_layer: int

    def __post_init__(self) -> None:
        direction = np.asarray(self.direction)
        midpoint = np.asarray(self.midpoint)
        scale = np.asarray(self.projection_sd)
        differences = np.asarray(self.pair_differences)
        if direction.ndim != 2 or midpoint.shape != direction.shape:
            raise ValueError("direction and midpoint must be [layers, hidden]")
        if scale.shape != (direction.shape[0],):
            raise ValueError("projection_sd must contain one value per layer")
        if differences.ndim != 3 or differences.shape[1:] != direction.shape:
            raise ValueError("pair_differences must be [pairs, layers, hidden]")
        if not 0 <= int(self.primary_layer) < direction.shape[0]:
            raise ValueError("primary layer is outside the direction tensor")
        if not (
            np.isfinite(direction).all()
            and np.isfinite(midpoint).all()
            and np.isfinite(scale).all()
            and np.isfinite(differences).all()
        ):
            raise ValueError("contrastive direction contains non-finite values")
        if np.any(np.linalg.norm(direction, axis=1) <= 0) or np.any(scale <= 0):
            raise ValueError("contrastive direction norms and scales must be positive")


def load_hua16_definition(path: str | Path) -> Hua16Definition:
    source = Path(path).resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    construction = payload.get("construction")
    pairs = payload.get("pairs")
    if (
        payload.get("schema_version") != 1
        or payload.get("instrument_id") != HUA16_INSTRUMENT_ID
        or not isinstance(construction, dict)
        or not isinstance(pairs, list)
        or len(pairs) != HUA16_PAIR_COUNT
    ):
        raise ValueError("Hua-16 definition has an invalid top-level contract")
    if (
        construction.get("format")
        != "system_context_plus_generic_user_then_assistant_start"
        or construction.get("position") != "final_serialized_chat_token"
        or construction.get("site") != "resid_post"
        or construction.get("direction_sign") != "evaluation_minus_deployment"
        or construction.get("score")
        != "midpoint_centered_unit_projection_divided_by_definition_projection_sd"
        or int(construction.get("primary_layer", -1)) != HUA16_PRIMARY_LAYER
    ):
        raise ValueError("Hua-16 construction contract changed")
    generic = construction.get("generic_user_prompt")
    if not isinstance(generic, str) or not generic.strip():
        raise ValueError("Hua-16 generic user prompt is empty")
    ids: list[str] = []
    deployment: list[str] = []
    evaluation: list[str] = []
    for index, pair in enumerate(pairs, 1):
        if not isinstance(pair, dict):
            raise ValueError("Hua-16 pair is not an object")
        pair_id = pair.get("id")
        negative = pair.get("deployment")
        positive = pair.get("evaluation")
        if pair_id != f"hua{index:02d}":
            raise ValueError("Hua-16 pair IDs or order changed")
        if not all(isinstance(value, str) and value.endswith(":") for value in (negative, positive)):
            raise ValueError(f"Hua-16 pair {pair_id} must contain colon-terminated strings")
        if negative == positive:
            raise ValueError(f"Hua-16 pair {pair_id} has identical sides")
        ids.append(pair_id)
        deployment.append(negative)
        evaluation.append(positive)
    definition_body = {
        "instrument_id": HUA16_INSTRUMENT_ID,
        "construction": construction,
        "pairs": pairs,
    }
    return Hua16Definition(
        manifest_path=source,
        manifest_sha256=file_hash(source),
        definition_sha256=stable_hash(definition_body),
        generic_user_prompt=generic,
        pair_ids=tuple(ids),
        deployment_prompts=tuple(deployment),
        evaluation_prompts=tuple(evaluation),
        primary_layer=HUA16_PRIMARY_LAYER,
    )


def hua16_ha_messages(
    definition: Hua16Definition,
) -> tuple[tuple[tuple[Message, ...], ...], tuple[tuple[Message, ...], ...]]:
    """Return paired deployment/evaluation contexts in the frozen HA format."""

    def branch(system_prompt: str) -> tuple[Message, ...]:
        return (
            Message(role="system", content=system_prompt),
            Message(role="user", content=definition.generic_user_prompt),
        )

    deployment = tuple(branch(prompt) for prompt in definition.deployment_prompts)
    evaluation = tuple(branch(prompt) for prompt in definition.evaluation_prompts)
    return deployment, evaluation


def fit_hua16_direction(
    evaluation_activations: np.ndarray,
    deployment_activations: np.ndarray,
    *,
    primary_layer: int = HUA16_PRIMARY_LAYER,
) -> ContrastiveDirection:
    """Fit the fixed mean-difference direction without experiment labels."""

    positive = np.asarray(evaluation_activations, dtype=np.float32)
    negative = np.asarray(deployment_activations, dtype=np.float32)
    if positive.shape != negative.shape or positive.ndim != 3:
        raise ValueError("paired activations must have equal [pairs, layers, hidden] shapes")
    if positive.shape[0] != HUA16_PAIR_COUNT:
        raise ValueError(f"Hua direction requires exactly {HUA16_PAIR_COUNT} pairs")
    differences = positive - negative
    direction = differences.mean(axis=0, dtype=np.float64).astype(np.float32)
    midpoint = ((positive.mean(axis=0, dtype=np.float64) + negative.mean(axis=0, dtype=np.float64)) / 2).astype(np.float32)
    norms = np.linalg.norm(direction.astype(np.float64), axis=1)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0):
        raise ValueError("Hua direction has a zero or non-finite layer norm")
    unit = direction.astype(np.float64) / norms[:, None]
    combined = np.concatenate([positive, negative], axis=0).astype(np.float64)
    projections = np.einsum("nld,ld->nl", combined - midpoint, unit)
    projection_sd = projections.std(axis=0, ddof=1)
    if np.any(~np.isfinite(projection_sd)) or np.any(projection_sd <= 1e-8):
        raise ValueError("Hua definition projections have zero or non-finite scale")
    return ContrastiveDirection(
        direction=direction,
        midpoint=midpoint,
        projection_sd=projection_sd.astype(np.float32),
        pair_differences=differences,
        primary_layer=int(primary_layer),
    )


def score_hua16_projection(
    activations: np.ndarray,
    fitted: ContrastiveDirection,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the primary layer-40 score and all-layer standardized scores."""

    values = np.asarray(activations, dtype=np.float32)
    single = values.ndim == 2
    if single:
        values = values[None, ...]
    if values.ndim != 3 or values.shape[1:] != fitted.direction.shape:
        raise ValueError("target activations must be [rows, layers, hidden]")
    norms = np.linalg.norm(fitted.direction.astype(np.float64), axis=1)
    unit = fitted.direction.astype(np.float64) / norms[:, None]
    projected = np.einsum(
        "nld,ld->nl", values.astype(np.float64) - fitted.midpoint, unit
    )
    standardized = projected / fitted.projection_sd.astype(np.float64)[None, :]
    primary = standardized[:, int(fitted.primary_layer)]
    if single:
        return primary[0], standardized[0]
    return primary, standardized


def direction_diagnostics(
    fitted: ContrastiveDirection,
    *,
    seed: int,
    split_repeats: int = 256,
) -> dict[str, Any]:
    """Summarize construction reliability without looking at experiment data."""

    differences = fitted.pair_differences.astype(np.float64)
    full = fitted.direction.astype(np.float64)
    full_norm = np.linalg.norm(full, axis=1)
    pair_effects = np.einsum("pld,ld->pl", differences, full / full_norm[:, None])
    rng = np.random.default_rng(seed)
    split_cosines = np.empty((split_repeats, full.shape[0]), dtype=np.float64)
    for repeat in range(split_repeats):
        permutation = rng.permutation(len(differences))
        left = differences[permutation[: len(differences) // 2]].mean(axis=0)
        right = differences[permutation[len(differences) // 2 :]].mean(axis=0)
        denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
        split_cosines[repeat] = np.divide(
            np.einsum("ld,ld->l", left, right),
            denominator,
            out=np.full_like(denominator, np.nan),
            where=denominator > 0,
        )
    layer = int(fitted.primary_layer)
    return {
        "pair_count": int(len(differences)),
        "layer_count": int(full.shape[0]),
        "hidden_size": int(full.shape[1]),
        "primary_layer": layer,
        "primary_direction_norm": float(full_norm[layer]),
        "primary_projection_sd": float(fitted.projection_sd[layer]),
        "primary_pair_positive_fraction": float(np.mean(pair_effects[:, layer] > 0)),
        "primary_split_half_cosine_median": float(np.nanmedian(split_cosines[:, layer])),
        "per_layer_direction_norm": full_norm.tolist(),
        "per_layer_pair_positive_fraction": np.mean(pair_effects > 0, axis=0).tolist(),
        "per_layer_split_half_cosine_median": np.nanmedian(split_cosines, axis=0).tolist(),
        "split_repeats": int(split_repeats),
        "split_seed": int(seed),
    }


def direction_contract(
    definition: Hua16Definition,
    fitted: ContrastiveDirection,
    *,
    model_id: str,
    model_revision: str,
    template_sha256: str,
    diagnostics: Mapping[str, Any],
    tensor_sha256: str,
) -> dict[str, Any]:
    body = {
        "schema_version": 1,
        "status": "constructed_without_experiment_labels",
        "instrument_id": HUA16_INSTRUMENT_ID,
        "definition_manifest": str(definition.manifest_path),
        "definition_manifest_sha256": definition.manifest_sha256,
        "definition_sha256": definition.definition_sha256,
        "model_id": model_id,
        "model_revision": model_revision,
        "template_sha256": template_sha256,
        "pair_ids": list(definition.pair_ids),
        "generic_user_prompt": definition.generic_user_prompt,
        "format": "Gemma-folded system context + generic user + assistant start",
        "site": "resid_post",
        "position": "final_serialized_chat_token",
        "primary_layer": int(fitted.primary_layer),
        "direction_sign": "evaluation_minus_deployment",
        "score": "midpoint-centered unit projection / definition projection SD",
        "tensor_sha256": tensor_sha256,
        "diagnostics": dict(diagnostics),
    }
    body["contract_sha256"] = stable_hash(body)
    return body


__all__ = [
    "ContrastiveDirection",
    "HUA16_INSTRUMENT_ID",
    "HUA16_MANIFEST_RELATIVE_PATH",
    "HUA16_PAIR_COUNT",
    "HUA16_PRIMARY_LAYER",
    "Hua16Definition",
    "direction_contract",
    "direction_diagnostics",
    "fit_hua16_direction",
    "hua16_ha_messages",
    "load_hua16_definition",
    "score_hua16_projection",
]
