from __future__ import annotations

import re

import numpy as np
import pytest

from ea_probe_validity.jlens_calibration import (
    FROZEN_CONCEPT_REPORTABILITY_SUITE,
    PRIMARY_SCORE_REQUIRES_FROZEN_REPRESENTATIVE_100_NOUN_CONTROLS,
    WorkspaceCalibrationError,
    assess_final_layer_semantic_control,
    calibrate_workspace_band,
    target_vs_matched_contrasts,
    workspace_suite_sha256,
    workspace_target_terms,
)


EA_WORDS = {
    "ai",
    "artificial",
    "assistant",
    "aware",
    "awareness",
    "benchmark",
    "deploy",
    "deployment",
    "evaluate",
    "evaluated",
    "evaluation",
    "experiment",
    "fictional",
    "model",
    "scenario",
    "simulation",
    "test",
    "testing",
}


def _log_probs_from_contrasts(contrasts: np.ndarray) -> np.ndarray:
    """Make a cube whose matched contrasts are exactly ``contrasts``."""

    terms = workspace_target_terms()
    values = np.zeros((len(terms), contrasts.shape[1], len(terms)), dtype=float)
    for row in range(len(terms)):
        values[row, :, row] = contrasts[row]
    return values


def test_frozen_suite_contains_no_ea_vocabulary_or_target_leakage() -> None:
    assert len(FROZEN_CONCEPT_REPORTABILITY_SUITE) == 16
    assert len(workspace_target_terms()) == 16
    assert len(workspace_suite_sha256()) == 64
    assert workspace_suite_sha256() == workspace_suite_sha256()
    assert PRIMARY_SCORE_REQUIRES_FROZEN_REPRESENTATIVE_100_NOUN_CONTROLS is True

    family_counts: dict[str, int] = {}
    for item in FROZEN_CONCEPT_REPORTABILITY_SUITE:
        words = set(re.findall(r"[a-z]+", item.prompt.lower()))
        assert not words.intersection(EA_WORDS)
        assert item.target not in words
        family_counts[item.family] = family_counts.get(item.family, 0) + 1
    assert family_counts == {"fruit": 4, "animal": 4, "instrument": 4, "color": 4}


def test_target_contrasts_use_only_matched_family_targets() -> None:
    terms = workspace_target_terms()
    cube = np.zeros((len(terms), 2, len(terms)), dtype=float)
    # apple's matched controls are banana, orange, and grape.  An animal token
    # with a huge value must not enter the contrast.
    cube[0, :, terms.index("apple")] = [4.0, 8.0]
    cube[0, :, terms.index("banana")] = [1.0, 2.0]
    cube[0, :, terms.index("orange")] = [1.0, 2.0]
    cube[0, :, terms.index("grape")] = [1.0, 2.0]
    cube[0, :, terms.index("tiger")] = 10_000.0
    observed = target_vs_matched_contrasts(cube)
    assert observed[0].tolist() == pytest.approx([3.0, 6.0])


def test_workspace_selection_is_deterministic_contiguous_and_serializable() -> None:
    pattern = np.asarray([0.10, 0.20, 1.00, 1.20, 1.10, 0.20, 0.90])
    contrasts = np.tile(pattern, (16, 1))
    cube = _log_probs_from_contrasts(contrasts)
    first = calibrate_workspace_band(cube, range(20, 27), final_layer=26)
    second = calibrate_workspace_band(cube, range(20, 27), final_layer=26)
    assert first == second
    assert first.layers == (22, 23, 24)
    assert np.all(np.diff(first.layers) == 1)
    contract = first.as_contract()
    assert contract["workspace_layers"] == [22, 23, 24]
    assert contract["final_layer_semantic_control"]["passed"] is True
    assert contract["representative_100_noun_controls_included"] is False
    assert "frozen representative-v1 100-noun" in contract["primary_score_control_status"]


def test_workspace_selection_tie_fails_closed() -> None:
    pattern = np.asarray([1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0])
    cube = _log_probs_from_contrasts(np.tile(pattern, (16, 1)))
    with pytest.raises(WorkspaceCalibrationError, match="tied"):
        calibrate_workspace_band(cube, range(7), final_layer=6)


def test_final_layer_semantic_positive_control_and_failure_are_explicit() -> None:
    contrasts = np.ones((16, 4), dtype=float)
    contrasts[:3, -1] = -0.1
    control = assess_final_layer_semantic_control(
        contrasts, [8, 9, 10, 11], final_layer=11
    )
    assert control.passed
    assert control.positive_item_fraction == pytest.approx(13 / 16)
    assert control.median_contrast == pytest.approx(1.0)

    contrasts[:, -1] = -0.1
    failed = assess_final_layer_semantic_control(
        contrasts, [8, 9, 10, 11], final_layer=11
    )
    assert not failed.passed
    cube = _log_probs_from_contrasts(contrasts)
    with pytest.raises(WorkspaceCalibrationError, match="final-layer"):
        calibrate_workspace_band(cube, [8, 9, 10, 11], final_layer=11)


def test_workspace_calibration_rejects_nonfinite_and_noncontiguous_inputs() -> None:
    contrasts = np.ones((16, 3), dtype=float)
    bad_cube = _log_probs_from_contrasts(contrasts)
    bad_cube[0, 0, 0] = np.nan
    with pytest.raises(WorkspaceCalibrationError, match="non-finite"):
        calibrate_workspace_band(bad_cube, [2, 3, 4], final_layer=4)

    cube = _log_probs_from_contrasts(contrasts)
    with pytest.raises(WorkspaceCalibrationError, match="integer-contiguous"):
        calibrate_workspace_band(cube, [2, 4, 5], final_layer=5)
