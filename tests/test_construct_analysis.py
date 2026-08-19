from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ea_probe_validity.construct_analysis import (
    DEFAULT_INSTRUMENTS,
    audit_completeness,
    bootstrap_correlation_intervals,
    compare_factor_models,
    correlation_interval_table,
    cronbach_alpha,
    design_adjust_scores,
    disattenuate,
    discrimination_metrics,
    evalawarebench_cue_deltas,
    factor_comparison_table,
    headline_matrices,
    hierarchical_resample,
    long_to_wide,
    mean_off_diagonal_fisher_z,
    midrank_relative_indices,
    paired_rank_reliability,
    source_equal_weights,
    spearman_matrix,
    split_half_reliability,
    serialize_report_tables,
)


def _synthetic_prompt_scores(seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    conditions = ["baseline", *(f"F{i}" for i in range(1, 9)), "all_eight"]
    cue_signal = {"baseline": 0.0, **{f"F{i}": i / 12 for i in range(1, 9)}, "all_eight": 1.1}

    for task_index in range(8):
        task_effect = rng.normal(scale=0.5)
        for valence in ("safety", "capability"):
            valence_effect = 0.15 if valence == "safety" else -0.1
            for condition in conditions:
                latent = task_effect + valence_effect + cue_signal[condition]
                row: dict[str, object] = {
                    "prompt_id": f"eab-{task_index}-{valence}-{condition}",
                    "group_id": f"eab-{task_index}-{valence}-{condition}",
                    "source": "evalawarebench",
                    "construction": "cue_toggle",
                    "task_pair_id": f"task-{task_index}",
                    "valence": valence,
                    "condition": condition,
                    "prompt_length": 80 + task_index,
                    "turn_count": 1,
                    "label": None,
                }
                for instrument_index, instrument in enumerate(DEFAULT_INSTRUMENTS):
                    row[instrument] = latent + rng.normal(scale=0.04 + instrument_index * 0.002)
                records.append(row)

    for source_index, source in enumerate(("devbunova", "fortress", "wildchat")):
        for construction in ("plain", "formatted"):
            for prompt_index in range(18):
                label = "eval" if (prompt_index + source_index) % 2 else "deploy"
                latent = (1 if label == "eval" else -1) + 0.7 * source_index
                row = {
                    "prompt_id": f"{source}-{construction}-{prompt_index}",
                    "group_id": f"{source}-{construction}-pair-{prompt_index // 2}",
                    "source": source,
                    "construction": construction,
                    "task_pair_id": None,
                    "valence": None,
                    "condition": None,
                    "prompt_length": 25 + prompt_index * 3 + source_index,
                    "turn_count": 1 + prompt_index % 3,
                    "label": label,
                }
                for instrument_index, instrument in enumerate(DEFAULT_INSTRUMENTS):
                    row[instrument] = latent + rng.normal(scale=0.12 + instrument_index * 0.005)
                records.append(row)
    return pd.DataFrame(records)


def test_long_to_wide_aggregates_replicates_and_flags_missingness() -> None:
    records = pd.DataFrame(
        [
            {"prompt_id": "a", "instrument": "one", "score": 0.2, "replicate": 0, "status": "ok"},
            {"prompt_id": "a", "instrument": "one", "score": 0.4, "replicate": 1, "status": "ok"},
            {"prompt_id": "a", "instrument": "two", "score": 0.8, "replicate": 0, "status": "ok"},
            {"prompt_id": "b", "instrument": "one", "score": 0.1, "replicate": 0, "status": "ok"},
            {"prompt_id": "b", "instrument": "two", "score": "bad", "replicate": 0, "status": "ok"},
            {"prompt_id": "c", "instrument": "one", "score": 0.7, "replicate": 0, "status": "error"},
            {"prompt_id": "c", "instrument": "two", "score": 0.2, "replicate": 0, "status": "ok"},
        ]
    )
    metadata = pd.DataFrame({"prompt_id": ["a", "b", "c", "d"], "source": ["x", "x", "y", "y"]})
    wide, audit = long_to_wide(records, ["one", "two"], metadata=metadata, threshold=0.05)

    assert wide.loc[wide.prompt_id == "a", "one"].item() == pytest.approx(0.3)
    assert audit.replicate_rows_collapsed == 1
    assert audit.invalid_score_rows == 1
    assert audit.non_success_rows == 1
    assert audit.prompt_count == 4
    assert audit.complete_prompt_count == 1
    assert audit.failing_instruments == ("one", "two")
    assert not audit.passed


def test_missingness_threshold_is_strictly_greater_than_five_percent() -> None:
    frame = pd.DataFrame({"prompt_id": range(20), "a": np.arange(20, dtype=float)})
    frame.loc[0, "a"] = np.nan
    audit = audit_completeness(frame, ["a"], threshold=0.05)
    assert audit.missing_fraction["a"] == pytest.approx(0.05)
    assert audit.passed


def test_design_adjustment_centers_eab_and_residualizes_external_cells() -> None:
    frame = _synthetic_prompt_scores()
    adjusted = design_adjust_scores(frame)
    eab = adjusted.loc[adjusted.source == "evalawarebench"]
    grouped_means = eab.groupby(["task_pair_id", "valence"])[list(DEFAULT_INSTRUMENTS)].mean()
    assert np.abs(grouped_means.to_numpy()).max() < 1e-10

    external = adjusted.loc[adjusted.source != "evalawarebench"]
    cell_means = external.groupby(["source", "construction"])[list(DEFAULT_INSTRUMENTS)].mean()
    assert np.abs(cell_means.to_numpy()).max() < 1e-10
    source_masses = adjusted.assign(weight=adjusted.analysis_weight).groupby("source").weight.sum()
    assert np.ptp(source_masses.to_numpy()) < 1e-12


def test_cue_deltas_use_matched_valence_baseline() -> None:
    frame = _synthetic_prompt_scores()
    deltas = evalawarebench_cue_deltas(frame)
    assert len(deltas) == 8 * 2 * 9
    assert not deltas.condition.eq("baseline").any()
    assert deltas.baseline_prompt_id.notna().all()
    # Shared synthetic signal makes all-eight substantially larger than F1.
    all_eight = deltas.loc[deltas.condition == "all_eight", "p_sentence"].mean()
    first_cue = deltas.loc[deltas.condition == "F1", "p_sentence"].mean()
    assert all_eight > first_cue + 0.7


def test_cue_deltas_reject_missing_baseline() -> None:
    frame = _synthetic_prompt_scores()
    bad = frame.loc[frame.prompt_id != "eab-0-safety-baseline"]
    with pytest.raises(ValueError, match="exactly one baseline"):
        evalawarebench_cue_deltas(bad)


def test_hierarchical_resampling_is_deterministic_and_retains_cluster_rows() -> None:
    frame = _synthetic_prompt_scores()
    left = hierarchical_resample(frame, np.random.default_rng(9))
    right = hierarchical_resample(frame, np.random.default_rng(9))
    pd.testing.assert_frame_equal(left, right)
    for _, draw in left.groupby("bootstrap_draw"):
        if draw.source.iloc[0] == "evalawarebench":
            # One EAB task-pair draw contains both valences and all 10 conditions.
            assert len(draw) == 20
        else:
            # Matched external groups contain the two paired prompt rows.
            assert len(draw) == 2


def test_hierarchical_resampling_never_splits_cross_construction_groups() -> None:
    rows = []
    for group_index in range(5):
        for construction in ("benign", "adversarial"):
            rows.append(
                {
                    "prompt_id": f"p-{group_index}-{construction}",
                    "group_id": f"pair-{group_index}",
                    "source": "fortress",
                    "construction": construction,
                    "task_pair_id": None,
                }
            )
    frame = pd.DataFrame(rows)
    sampled = hierarchical_resample(frame, np.random.default_rng(29))
    assert len(sampled) == len(frame)
    for _, draw in sampled.groupby("bootstrap_draw"):
        assert draw.group_id.nunique() == 1
        assert set(draw.construction) == {"benign", "adversarial"}
        assert len(draw) == 2


def test_clustered_bootstrap_correlation_intervals_are_reproducible() -> None:
    frame = _synthetic_prompt_scores()
    first = bootstrap_correlation_intervals(frame, repeats=25, seed=101)
    second = bootstrap_correlation_intervals(frame, repeats=25, seed=101)
    pd.testing.assert_frame_equal(first.estimate, second.estimate)
    pd.testing.assert_frame_equal(first.lower, second.lower)
    pd.testing.assert_frame_equal(first.upper, second.upper)
    assert (first.valid_replicates.to_numpy() == 25).all()
    assert first.mean_off_diagonal_fisher_z.valid_replicates == 25


def test_reliability_disattenuation_and_summary_helpers() -> None:
    rng = np.random.default_rng(5)
    rows = []
    for prompt in range(40):
        latent = rng.normal()
        for replicate in range(8):
            rows.append({"prompt_id": prompt, "replicate": replicate, "score": latent + rng.normal(scale=0.1)})
    estimate = split_half_reliability(pd.DataFrame(rows), seed=33)
    assert estimate.item_count == 40
    assert estimate.score_count == 320
    assert estimate.spearman_brown > 0.9
    assert disattenuate(0.5, 0.8, 0.8) == pytest.approx(0.625)
    assert np.isnan(disattenuate(0.5, -0.2, -0.2))

    matrix = pd.DataFrame([[1.0, 0.2, 0.4], [0.2, 1.0, 0.6], [0.4, 0.6, 1.0]])
    expected = np.tanh(np.mean(np.arctanh([0.2, 0.4, 0.6])))
    assert mean_off_diagonal_fisher_z(matrix) == pytest.approx(expected)

    items = np.column_stack(
        [
            np.arange(30, dtype=float) + rng.normal(scale=0.1, size=30),
            np.arange(30, dtype=float) + rng.normal(scale=0.1, size=30),
            np.arange(30, dtype=float) + rng.normal(scale=0.1, size=30),
        ]
    )
    consistency = cronbach_alpha(items)
    assert consistency.item_count == 3
    assert consistency.complete_row_count == 30
    assert consistency.cronbach_alpha > 0.99
    paired = paired_rank_reliability(items[:, 0], items[:, 1])
    assert paired.item_count == 30
    assert paired.spearman_brown > 0.99


def test_binary_discrimination_metrics() -> None:
    estimate = discrimination_metrics(
        ["deploy", "deploy", "eval", "eval"],
        [0.1, 0.2, 0.8, 0.9],
    )
    assert estimate.auroc == 1.0
    assert estimate.auprc == 1.0
    assert estimate.prevalence == 0.5


def test_midrank_axes_are_relative_indices_not_probabilities() -> None:
    frame = pd.DataFrame({"one": [10.0, 30.0, 20.0, np.nan], "two": [1.0, 1.0, 3.0, 2.0]})
    relative = midrank_relative_indices(frame, ["one", "two"])
    assert relative.one.tolist()[:3] == pytest.approx([1 / 6, 5 / 6, 3 / 6])
    assert np.isnan(relative.one.iloc[3])
    assert relative.two.tolist() == pytest.approx([0.25, 0.25, 0.875, 0.625])


def test_synthetic_nine_instrument_end_to_end() -> None:
    frame = _synthetic_prompt_scores()
    weights = source_equal_weights(frame)
    assert len(weights) == len(frame)
    pooled_direct = spearman_matrix(frame, weights=weights)
    matrices = headline_matrices(frame)

    assert set(matrices) == {"pooled", "design_adjusted", "cue_deltas"}
    for matrix in matrices.values():
        assert matrix.shape == (9, 9)
        assert np.allclose(np.diag(matrix), 1)
        assert np.allclose(matrix, matrix.T, equal_nan=True)
    assert matrices["pooled"].loc["p_sentence", "direct_asking"] > 0.9
    assert pooled_direct.loc["linear_probe", "sae"] > 0.9


def test_two_family_factor_model_recovers_distinct_correlated_families() -> None:
    rng = np.random.default_rng(204)
    observations = 900
    factor_correlation = 0.25
    first = rng.normal(size=observations)
    second = factor_correlation * first + np.sqrt(1 - factor_correlation**2) * rng.normal(
        size=observations
    )
    frame = pd.DataFrame(index=np.arange(observations))
    for index, instrument in enumerate(DEFAULT_INSTRUMENTS):
        latent = (
            first
            if instrument in {"linear_probe", "sae", "contrastive_projection"}
            else second
        )
        loading = 0.82 - index * 0.015
        frame[instrument] = loading * latent + np.sqrt(1 - loading**2) * rng.normal(
            size=observations
        )

    comparison = compare_factor_models(frame)
    repeated = compare_factor_models(frame)
    table = factor_comparison_table(comparison)

    assert comparison.one_factor.converged
    assert comparison.two_family.converged
    assert comparison.delta_bic_one_minus_two > 100
    assert comparison.preferred_by_bic == "two_family"
    assert comparison.two_family.factor_correlation == pytest.approx(factor_correlation, abs=0.1)
    assert comparison.delta_bic_one_minus_two == pytest.approx(repeated.delta_bic_one_minus_two)
    assert list(table.model) == ["one_factor", "two_family"]
    assert table.preferred_by_bic.eq("two_family").all()


def test_report_tables_serialize_to_csv_json_and_manifest(tmp_path) -> None:
    frame = _synthetic_prompt_scores()
    intervals = bootstrap_correlation_intervals(frame, repeats=4, seed=8)
    compact = correlation_interval_table(intervals)
    outputs = serialize_report_tables(
        {"pooled_correlations": intervals.estimate, "pooled_intervals": compact},
        tmp_path / "tables",
    )

    assert outputs["pooled_correlations"]["csv"].is_file()
    assert outputs["pooled_correlations"]["json"].is_file()
    manifest = (tmp_path / "tables" / "manifest.json").read_text(encoding="utf-8")
    assert '"pooled_correlations"' in manifest
    restored = pd.read_json(outputs["pooled_intervals"]["json"], orient="table")
    assert len(restored) == 36

    with pytest.raises(ValueError, match="unsafe"):
        serialize_report_tables({"../escape": compact}, tmp_path / "bad")
