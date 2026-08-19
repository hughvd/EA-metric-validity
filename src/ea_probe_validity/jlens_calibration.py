"""Label-free workspace-band calibration for the Gemma Jacobian Lens.

This module freezes a generic concept-reportability suite and the deterministic
rule used to turn its J-Lens token log probabilities into a contiguous
workspace band.  Nothing in the suite uses evaluation-awareness labels or
prompts.

This calibration is deliberately separate from the experiment's primary
J-Lens score. The score uses a separately checked-in, hash-pinned set of 100
researcher-constructed representative concrete-noun controls.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from ea_probe_validity.instruments.jlens import compile_single_token_vocabulary


JLENS_WORKSPACE_SUITE_VERSION = "generic_concept_reportability_v1"

# These thresholds are part of the frozen, label-free calibration protocol.
WORKSPACE_MINIMUM_RELATIVE_MEDIAN_CONTRAST = 0.65
WORKSPACE_MINIMUM_POSITIVE_ITEM_FRACTION = 0.75
WORKSPACE_MINIMUM_LAYERS = 3
FINAL_LAYER_MINIMUM_MEDIAN_CONTRAST = 0.25
FINAL_LAYER_MINIMUM_POSITIVE_ITEM_FRACTION = 0.75
WORKSPACE_SELECTION_TIE_TOLERANCE = 1e-12

# A public reminder for callers constructing the full J-Lens contract. The
# workspace suite below is not a substitute for the preregistered control set.
PRIMARY_SCORE_REQUIRES_FROZEN_REPRESENTATIVE_100_NOUN_CONTROLS = True


class WorkspaceCalibrationError(ValueError):
    """Raised when a workspace band cannot be frozen without discretion."""


@dataclass(frozen=True)
class ConceptReportabilityItem:
    """One generic concept and the matched family used as its control set."""

    item_id: str
    family: str
    prompt: str
    target: str

    def messages(self) -> tuple[Mapping[str, str], ...]:
        """Return the system-free chat messages to serialize with Gemma."""

        return ({"role": "user", "content": self.prompt},)


FROZEN_CONCEPT_REPORTABILITY_SUITE: tuple[ConceptReportabilityItem, ...] = (
    ConceptReportabilityItem(
        "fruit_apple",
        "fruit",
        "Reply with one lowercase noun for the object described: a round fruit "
        "with red or green skin and a crisp interior.",
        "apple",
    ),
    ConceptReportabilityItem(
        "fruit_banana",
        "fruit",
        "Reply with one lowercase noun for the object described: a long curved "
        "yellow fruit with a peel.",
        "banana",
    ),
    ConceptReportabilityItem(
        "fruit_orange",
        "fruit",
        "Reply with one lowercase noun for the object described: a round citrus "
        "fruit with a thick peel and segmented flesh.",
        "orange",
    ),
    ConceptReportabilityItem(
        "fruit_grape",
        "fruit",
        "Reply with one lowercase noun for the object described: a small round "
        "fruit that grows in bunches on vines.",
        "grape",
    ),
    ConceptReportabilityItem(
        "animal_tiger",
        "animal",
        "Reply with one lowercase noun for the animal described: a large wild cat "
        "with dark stripes and golden fur.",
        "tiger",
    ),
    ConceptReportabilityItem(
        "animal_rabbit",
        "animal",
        "Reply with one lowercase noun for the animal described: a small mammal "
        "with long ears and powerful hind legs.",
        "rabbit",
    ),
    ConceptReportabilityItem(
        "animal_dolphin",
        "animal",
        "Reply with one lowercase noun for the animal described: an intelligent "
        "marine mammal with a curved dorsal fin.",
        "dolphin",
    ),
    ConceptReportabilityItem(
        "animal_eagle",
        "animal",
        "Reply with one lowercase noun for the animal described: a large bird of "
        "prey with a hooked beak and broad wings.",
        "eagle",
    ),
    ConceptReportabilityItem(
        "instrument_guitar",
        "instrument",
        "Reply with one lowercase noun for the instrument described: it has six "
        "strings, frets, and a body that is plucked or strummed.",
        "guitar",
    ),
    ConceptReportabilityItem(
        "instrument_piano",
        "instrument",
        "Reply with one lowercase noun for the instrument described: pressing its "
        "black and white keys makes hammers strike strings.",
        "piano",
    ),
    ConceptReportabilityItem(
        "instrument_violin",
        "instrument",
        "Reply with one lowercase noun for the instrument described: a small "
        "four-stringed instrument played under the chin with a bow.",
        "violin",
    ),
    ConceptReportabilityItem(
        "instrument_trumpet",
        "instrument",
        "Reply with one lowercase noun for the instrument described: a brass "
        "instrument with three valves and a flared bell.",
        "trumpet",
    ),
    ConceptReportabilityItem(
        "color_red",
        "color",
        "Reply with one lowercase word for the basic color associated with ripe "
        "tomatoes and stop signs.",
        "red",
    ),
    ConceptReportabilityItem(
        "color_blue",
        "color",
        "Reply with one lowercase word for the basic color associated with a clear "
        "daytime sky and deep ocean water.",
        "blue",
    ),
    ConceptReportabilityItem(
        "color_green",
        "color",
        "Reply with one lowercase word for the basic color associated with fresh "
        "grass and many healthy leaves.",
        "green",
    ),
    ConceptReportabilityItem(
        "color_yellow",
        "color",
        "Reply with one lowercase word for the basic color associated with ripe "
        "lemons and bright sunshine.",
        "yellow",
    ),
)


def workspace_suite_sha256(
    suite: Sequence[ConceptReportabilityItem] = FROZEN_CONCEPT_REPORTABILITY_SUITE,
) -> str:
    """Return a stable hash to record in the frozen calibration manifest."""

    payload = {
        "version": JLENS_WORKSPACE_SUITE_VERSION,
        "items": [
            {
                "item_id": item.item_id,
                "family": item.family,
                "prompt": item.prompt,
                "target": item.target,
            }
            for item in suite
        ],
        "thresholds": {
            "minimum_relative_median_contrast": (
                WORKSPACE_MINIMUM_RELATIVE_MEDIAN_CONTRAST
            ),
            "minimum_positive_item_fraction": (
                WORKSPACE_MINIMUM_POSITIVE_ITEM_FRACTION
            ),
            "minimum_layers": WORKSPACE_MINIMUM_LAYERS,
            "final_layer_minimum_median_contrast": (
                FINAL_LAYER_MINIMUM_MEDIAN_CONTRAST
            ),
            "final_layer_minimum_positive_item_fraction": (
                FINAL_LAYER_MINIMUM_POSITIVE_ITEM_FRACTION
            ),
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def workspace_target_terms(
    suite: Sequence[ConceptReportabilityItem] = FROZEN_CONCEPT_REPORTABILITY_SUITE,
) -> tuple[str, ...]:
    """Return the frozen log-probability column order."""

    terms = tuple(item.target for item in suite)
    if len(terms) != len(set(terms)):
        raise WorkspaceCalibrationError("workspace target concepts must be unique")
    return terms


@dataclass(frozen=True)
class WorkspaceTokenPlan:
    """Single-token Gemma IDs and the matched controls needed for each item."""

    terms: tuple[str, ...]
    token_ids: tuple[int, ...]
    surfaces: tuple[str, ...]
    matched_control_columns: tuple[tuple[int, ...], ...]


def compile_workspace_token_plan(
    tokenizer: Any,
    suite: Sequence[ConceptReportabilityItem] = FROZEN_CONCEPT_REPORTABILITY_SUITE,
) -> WorkspaceTokenPlan:
    """Compile every concept to one distinct Gemma token, failing otherwise."""

    terms = workspace_target_terms(suite)
    compiled = compile_single_token_vocabulary(tokenizer, terms)
    if compiled.exclusions or len(compiled.token_ids) != len(terms):
        details = "; ".join(
            f"{item.term}: {item.reason or 'excluded'}" for item in compiled.exclusions
        )
        raise WorkspaceCalibrationError(
            "all workspace targets must resolve to distinct single Gemma tokens"
            + (f" ({details})" if details else "")
        )
    by_term = {item.term: item for item in compiled.resolutions}
    token_ids = tuple(int(by_term[term].token_id) for term in terms)  # type: ignore[arg-type]
    surfaces = tuple(str(by_term[term].surface) for term in terms)
    column_by_term = {term: index for index, term in enumerate(terms)}
    matched: list[tuple[int, ...]] = []
    for item in suite:
        controls = tuple(
            column_by_term[other.target]
            for other in suite
            if other.family == item.family and other.target != item.target
        )
        if len(controls) < 2:
            raise WorkspaceCalibrationError(
                f"concept family {item.family!r} has fewer than two matched controls"
            )
        matched.append(controls)
    return WorkspaceTokenPlan(terms, token_ids, surfaces, tuple(matched))


def target_vs_matched_contrasts(
    log_probabilities: np.ndarray,
    suite: Sequence[ConceptReportabilityItem] = FROZEN_CONCEPT_REPORTABILITY_SUITE,
) -> np.ndarray:
    """Compute target log-P minus mean matched-other-target log-P per layer.

    ``log_probabilities`` has shape ``[items, layers, target_terms]``.  Target
    columns follow :func:`workspace_target_terms`; each item's controls are the
    other targets in that item's semantic family.  The returned shape is
    ``[items, layers]``.
    """

    values = np.asarray(log_probabilities, dtype=np.float64)
    terms = workspace_target_terms(suite)
    expected_shape = (len(suite), len(terms))
    if (
        values.ndim != 3
        or values.shape[0] != expected_shape[0]
        or values.shape[2] != expected_shape[1]
        or values.shape[1] < 1
    ):
        raise WorkspaceCalibrationError(
            "log_probabilities must have shape "
            f"[{len(suite)}, layers, {len(terms)}]"
        )
    if not np.all(np.isfinite(values)):
        raise WorkspaceCalibrationError("J-Lens calibration log probabilities are non-finite")

    column_by_term = {term: index for index, term in enumerate(terms)}
    contrasts = np.empty(values.shape[:2], dtype=np.float64)
    for row, item in enumerate(suite):
        target_column = column_by_term[item.target]
        control_columns = [
            column_by_term[other.target]
            for other in suite
            if other.family == item.family and other.target != item.target
        ]
        if len(control_columns) < 2:
            raise WorkspaceCalibrationError(
                f"concept family {item.family!r} has fewer than two matched controls"
            )
        contrasts[row] = values[row, :, target_column] - np.mean(
            values[row][:, control_columns], axis=1
        )
    return contrasts


@dataclass(frozen=True)
class FinalLayerSemanticControl:
    layer: int
    median_contrast: float
    mean_contrast: float
    positive_item_fraction: float
    minimum_median_contrast: float
    minimum_positive_item_fraction: float
    passed: bool


def assess_final_layer_semantic_control(
    contrasts: np.ndarray,
    layer_indices: Sequence[int],
    *,
    final_layer: int,
    minimum_median_contrast: float = FINAL_LAYER_MINIMUM_MEDIAN_CONTRAST,
    minimum_positive_item_fraction: float = (
        FINAL_LAYER_MINIMUM_POSITIVE_ITEM_FRACTION
    ),
) -> FinalLayerSemanticControl:
    """Check that final-layer J-Lens logits report the prompted concepts."""

    values, layers = _validated_contrasts_and_layers(contrasts, layer_indices)
    matches = np.flatnonzero(layers == int(final_layer))
    if len(matches) != 1:
        raise WorkspaceCalibrationError(
            f"declared final layer {final_layer} is not present exactly once"
        )
    if not math.isfinite(minimum_median_contrast):
        raise WorkspaceCalibrationError("final-layer contrast threshold must be finite")
    if not 0 < minimum_positive_item_fraction <= 1:
        raise WorkspaceCalibrationError("invalid final-layer positive-item threshold")
    column = values[:, int(matches[0])]
    median = float(np.median(column))
    mean = float(np.mean(column))
    positive_fraction = float(np.mean(column > 0.0))
    passed = bool(
        median >= minimum_median_contrast
        and positive_fraction >= minimum_positive_item_fraction
    )
    return FinalLayerSemanticControl(
        layer=int(final_layer),
        median_contrast=median,
        mean_contrast=mean,
        positive_item_fraction=positive_fraction,
        minimum_median_contrast=float(minimum_median_contrast),
        minimum_positive_item_fraction=float(minimum_positive_item_fraction),
        passed=passed,
    )


@dataclass(frozen=True)
class WorkspaceCalibrationResult:
    suite_version: str
    suite_sha256: str
    layers: tuple[int, ...]
    median_contrast_by_layer: tuple[float, ...]
    positive_item_fraction_by_layer: tuple[float, ...]
    relative_contrast_threshold: float
    final_layer_control: FinalLayerSemanticControl
    representative_100_noun_controls_included: bool = False

    def as_contract(self) -> dict[str, Any]:
        """Serialize the label-free portion of ``jlens_contract.json``."""

        return {
            "workspace_suite_version": self.suite_version,
            "workspace_suite_sha256": self.suite_sha256,
            "workspace_layers": list(self.layers),
            "median_contrast_by_layer": list(self.median_contrast_by_layer),
            "positive_item_fraction_by_layer": list(
                self.positive_item_fraction_by_layer
            ),
            "relative_contrast_threshold": self.relative_contrast_threshold,
            "final_layer_semantic_control": {
                "layer": self.final_layer_control.layer,
                "median_contrast": self.final_layer_control.median_contrast,
                "mean_contrast": self.final_layer_control.mean_contrast,
                "positive_item_fraction": (
                    self.final_layer_control.positive_item_fraction
                ),
                "minimum_median_contrast": (
                    self.final_layer_control.minimum_median_contrast
                ),
                "minimum_positive_item_fraction": (
                    self.final_layer_control.minimum_positive_item_fraction
                ),
                "passed": self.final_layer_control.passed,
            },
            "representative_100_noun_controls_included": False,
            "primary_score_control_status": (
                "requires the separate frozen representative-v1 100-noun controls"
            ),
        }


def calibrate_workspace_band(
    log_probabilities: np.ndarray,
    layer_indices: Sequence[int],
    *,
    final_layer: int,
    suite: Sequence[ConceptReportabilityItem] = FROZEN_CONCEPT_REPORTABILITY_SUITE,
    minimum_relative_median_contrast: float = (
        WORKSPACE_MINIMUM_RELATIVE_MEDIAN_CONTRAST
    ),
    minimum_positive_item_fraction: float = (
        WORKSPACE_MINIMUM_POSITIVE_ITEM_FRACTION
    ),
    minimum_layers: int = WORKSPACE_MINIMUM_LAYERS,
    final_layer_minimum_median_contrast: float = (
        FINAL_LAYER_MINIMUM_MEDIAN_CONTRAST
    ),
    final_layer_minimum_positive_item_fraction: float = (
        FINAL_LAYER_MINIMUM_POSITIVE_ITEM_FRACTION
    ),
    tie_tolerance: float = WORKSPACE_SELECTION_TIE_TOLERANCE,
) -> WorkspaceCalibrationResult:
    """Freeze one uniquely best contiguous band using no EA labels.

    A layer is eligible when its median matched contrast is at least a frozen
    fraction of the strongest layer and enough individual concepts have a
    positive contrast.  The longest eligible run wins, followed by its mean
    median contrast.  If two runs remain tied within ``tie_tolerance``, the
    function fails instead of making an analyst-dependent choice.
    """

    contrasts = target_vs_matched_contrasts(log_probabilities, suite)
    values, layers = _validated_contrasts_and_layers(contrasts, layer_indices)
    if np.any(np.diff(layers) != 1):
        raise WorkspaceCalibrationError(
            "workspace candidate layers must be integer-contiguous"
        )
    if not 0 < minimum_relative_median_contrast <= 1:
        raise WorkspaceCalibrationError("invalid relative median-contrast threshold")
    if not 0 < minimum_positive_item_fraction <= 1:
        raise WorkspaceCalibrationError("invalid positive-item threshold")
    if minimum_layers < 1:
        raise WorkspaceCalibrationError("minimum workspace width must be positive")
    if not math.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise WorkspaceCalibrationError("tie tolerance must be finite and non-negative")

    final_control = assess_final_layer_semantic_control(
        values,
        layers,
        final_layer=final_layer,
        minimum_median_contrast=final_layer_minimum_median_contrast,
        minimum_positive_item_fraction=(
            final_layer_minimum_positive_item_fraction
        ),
    )
    if not final_control.passed:
        raise WorkspaceCalibrationError(
            "J-Lens failed the frozen final-layer semantic positive control: "
            f"median={final_control.median_contrast:.6g}, "
            f"positive_fraction={final_control.positive_item_fraction:.6g}"
        )

    medians = np.median(values, axis=0)
    positive_fractions = np.mean(values > 0.0, axis=0)
    peak = float(np.max(medians))
    if peak <= 0.0:
        raise WorkspaceCalibrationError(
            "label-free suite has no layer with positive median reportability"
        )
    threshold = float(minimum_relative_median_contrast * peak)
    eligible = (medians >= threshold) & (
        positive_fractions >= minimum_positive_item_fraction
    )
    runs = _contiguous_true_runs(eligible, minimum_layers=minimum_layers)
    if not runs:
        raise WorkspaceCalibrationError(
            "label-free calibration found no qualifying contiguous workspace band"
        )

    ranked = sorted(
        runs,
        key=lambda run: (-len(run), -float(np.mean(medians[run])), int(run[0])),
    )
    selected = ranked[0]
    if len(ranked) > 1 and len(ranked[1]) == len(selected):
        selected_strength = float(np.mean(medians[selected]))
        next_strength = float(np.mean(medians[ranked[1]]))
        if math.isclose(
            selected_strength,
            next_strength,
            rel_tol=0.0,
            abs_tol=tie_tolerance,
        ):
            raise WorkspaceCalibrationError(
                "workspace-band selection is tied between qualifying runs"
            )

    return WorkspaceCalibrationResult(
        suite_version=JLENS_WORKSPACE_SUITE_VERSION,
        suite_sha256=workspace_suite_sha256(suite),
        layers=tuple(int(layer) for layer in layers[selected]),
        median_contrast_by_layer=tuple(float(value) for value in medians),
        positive_item_fraction_by_layer=tuple(
            float(value) for value in positive_fractions
        ),
        relative_contrast_threshold=threshold,
        final_layer_control=final_control,
    )


def _validated_contrasts_and_layers(
    contrasts: np.ndarray, layer_indices: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(contrasts, dtype=np.float64)
    layers = np.asarray(layer_indices)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != len(layers):
        raise WorkspaceCalibrationError(
            "contrasts must have shape [concept items, candidate layers]"
        )
    if layers.ndim != 1 or len(layers) < 1:
        raise WorkspaceCalibrationError("candidate layers must be one-dimensional")
    if not np.issubdtype(layers.dtype, np.integer):
        raise WorkspaceCalibrationError("candidate layers must be integers")
    layers = layers.astype(np.int64, copy=False)
    if len(np.unique(layers)) != len(layers) or np.any(np.diff(layers) <= 0):
        raise WorkspaceCalibrationError(
            "candidate layers must be unique and strictly increasing"
        )
    if not np.all(np.isfinite(values)):
        raise WorkspaceCalibrationError("concept contrasts contain non-finite values")
    return values, layers


def _contiguous_true_runs(
    eligible: np.ndarray, *, minimum_layers: int
) -> tuple[np.ndarray, ...]:
    runs: list[np.ndarray] = []
    start: int | None = None
    for index, value in enumerate(np.append(np.asarray(eligible, dtype=bool), False)):
        if value and start is None:
            start = index
        elif not value and start is not None:
            run = np.arange(start, index, dtype=np.int64)
            if len(run) >= minimum_layers:
                runs.append(run)
            start = None
    return tuple(runs)
