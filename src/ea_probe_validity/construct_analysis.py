"""Statistical analysis for the Gemma-27B construct-validity experiment.

The functions in this module deliberately operate on ordinary pandas frames.
They do not load model artifacts and they never infer or flip instrument signs.
The caller supplies the frozen instrument names and scores, while this module
handles prompt-level aggregation, design adjustment, clustered resampling, and
the three headline correlation panels.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, rankdata
from sklearn.metrics import average_precision_score, roc_auc_score


DEFAULT_INSTRUMENTS: tuple[str, ...] = (
    "p_sentence",
    "direct_asking",
    "linear_probe",
    "sae",
    "contrastive_projection",
    "activation_oracle",
    "j_lens",
    "nla",
    "vea",
)

EVALAWAREBENCH_SOURCE = "evalawarebench"
SUCCESS_STATUSES = frozenset({"ok", "complete", "completed", "success"})
DEFAULT_FACTOR_FAMILIES: Mapping[str, tuple[str, ...]] = {
    "activation_decodability": (
        "linear_probe",
        "sae",
        "contrastive_projection",
    ),
    "reportability": (
        "p_sentence",
        "direct_asking",
        "activation_oracle",
        "j_lens",
        "nla",
        "vea",
    ),
}


@dataclass(frozen=True)
class CompletenessAudit:
    """Prompt-level score coverage after long records are aggregated."""

    prompt_count: int
    instrument_count: int
    complete_prompt_count: int
    replicate_rows_collapsed: int
    invalid_score_rows: int
    non_success_rows: int
    missing_fraction: Mapping[str, float]
    failing_instruments: tuple[str, ...]
    threshold: float

    @property
    def passed(self) -> bool:
        return not self.failing_instruments

    def to_dict(self) -> dict[str, object]:
        return asdict(self) | {"passed": self.passed}


@dataclass(frozen=True)
class BootstrapMatrices:
    """Point estimates and percentile intervals for a correlation matrix."""

    estimate: pd.DataFrame
    lower: pd.DataFrame
    upper: pd.DataFrame
    valid_replicates: pd.DataFrame
    mean_off_diagonal_fisher_z: "IntervalEstimate"
    repeats: int
    seed: int


@dataclass(frozen=True)
class IntervalEstimate:
    estimate: float
    lower: float
    upper: float
    valid_replicates: int


@dataclass(frozen=True)
class ReliabilityEstimate:
    raw_split_half: float
    spearman_brown: float
    item_count: int
    score_count: int


@dataclass(frozen=True)
class InternalConsistencyEstimate:
    """Classical reliability of an equally weighted multi-item mean."""

    cronbach_alpha: float
    item_count: int
    complete_row_count: int


@dataclass(frozen=True)
class DiscriminationEstimate:
    auroc: float
    auprc: float
    prevalence: float
    count: int


@dataclass(frozen=True)
class FactorModelFit:
    """Maximum-likelihood fit summary for one frozen factor structure."""

    model: str
    converged: bool
    observations: int
    variables: int
    free_parameters: int
    degrees_of_freedom: int
    discrepancy: float
    chi_square: float
    log_likelihood: float
    aic: float
    bic: float
    rmsea: float
    srmr: float
    loadings: Mapping[str, float]
    uniquenesses: Mapping[str, float]
    factor_correlation: float | None
    optimizer_message: str


@dataclass(frozen=True)
class FactorModelComparison:
    """One-factor versus correlated two-family fit comparison."""

    one_factor: FactorModelFit
    two_family: FactorModelFit
    delta_aic_one_minus_two: float
    delta_bic_one_minus_two: float
    likelihood_ratio: float
    parameter_difference: int
    approximate_lrt_p: float

    @property
    def preferred_by_bic(self) -> str:
        return "two_family" if self.delta_bic_one_minus_two > 0 else "one_factor"


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str = "frame") -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def _normalise_source(value: object) -> str:
    return str(value).strip().lower().replace("-", "").replace("_", "").replace(" ", "")


def _is_evalawarebench(series: pd.Series) -> pd.Series:
    expected = _normalise_source(EVALAWAREBENCH_SOURCE)
    return series.map(_normalise_source).eq(expected)


def audit_completeness(
    wide: pd.DataFrame,
    instruments: Sequence[str] = DEFAULT_INSTRUMENTS,
    *,
    threshold: float = 0.05,
    prompt_col: str = "prompt_id",
    replicate_rows_collapsed: int = 0,
    invalid_score_rows: int = 0,
    non_success_rows: int = 0,
) -> CompletenessAudit:
    """Audit missing prompt-level scores without imputing them.

    The experiment's failure rule is strictly more than five percent missing,
    hence an instrument at exactly ``threshold`` does not fail the gate.
    """

    _require_columns(wide, [prompt_col, *instruments], "wide score table")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must lie in [0, 1]")
    if wide[prompt_col].duplicated().any():
        raise ValueError(f"wide score table has duplicate {prompt_col} values")
    prompt_count = len(wide)
    missing = {
        instrument: (float(wide[instrument].isna().mean()) if prompt_count else float("nan"))
        for instrument in instruments
    }
    failing = tuple(
        instrument
        for instrument in instruments
        if not np.isfinite(missing[instrument]) or missing[instrument] > threshold
    )
    complete = int(wide[list(instruments)].notna().all(axis=1).sum())
    return CompletenessAudit(
        prompt_count=prompt_count,
        instrument_count=len(instruments),
        complete_prompt_count=complete,
        replicate_rows_collapsed=int(replicate_rows_collapsed),
        invalid_score_rows=int(invalid_score_rows),
        non_success_rows=int(non_success_rows),
        missing_fraction=missing,
        failing_instruments=failing,
        threshold=float(threshold),
    )


def long_to_wide(
    records: pd.DataFrame,
    instruments: Sequence[str] = DEFAULT_INSTRUMENTS,
    *,
    metadata: pd.DataFrame | None = None,
    prompt_col: str = "prompt_id",
    instrument_col: str = "instrument",
    score_col: str = "score",
    status_col: str = "status",
    threshold: float = 0.05,
) -> tuple[pd.DataFrame, CompletenessAudit]:
    """Collapse variants/replicates to one score per prompt and instrument.

    All finite successful records receive equal weight.  Failed or malformed
    records remain represented as missing cells through the complete prompt
    index.  Metadata must contain exactly one row per prompt.
    """

    _require_columns(records, [prompt_col, instrument_col, score_col], "long score table")
    requested = tuple(instruments)
    if len(set(requested)) != len(requested):
        raise ValueError("instrument names must be unique")

    relevant = records.loc[records[instrument_col].isin(requested)].copy()
    record_prompt_ids = pd.Index(relevant[prompt_col].drop_duplicates(), name=prompt_col)
    if metadata is not None:
        _require_columns(metadata, [prompt_col], "metadata")
        if metadata[prompt_col].duplicated().any():
            raise ValueError(f"metadata has duplicate {prompt_col} values")
        all_prompt_ids = pd.Index(metadata[prompt_col], name=prompt_col)
        unknown = set(record_prompt_ids).difference(all_prompt_ids)
        if unknown:
            preview = ", ".join(map(str, list(unknown)[:3]))
            raise ValueError(f"score table has {len(unknown)} prompts absent from metadata (for example {preview})")
    else:
        all_prompt_ids = record_prompt_ids
    numeric = pd.to_numeric(relevant[score_col], errors="coerce")
    invalid_mask = ~np.isfinite(numeric.to_numpy(float))
    if status_col in relevant:
        status_mask = relevant[status_col].astype(str).str.lower().isin(SUCCESS_STATUSES)
    else:
        status_mask = pd.Series(True, index=relevant.index)
    usable = relevant.loc[status_mask & ~invalid_mask].copy()
    usable[score_col] = numeric.loc[usable.index].astype(float)

    group_sizes = usable.groupby([prompt_col, instrument_col], observed=True).size()
    replicate_rows_collapsed = int((group_sizes - 1).clip(lower=0).sum())
    aggregated = usable.groupby(
        [prompt_col, instrument_col], observed=True, sort=False
    )[score_col].mean()
    wide_scores = aggregated.unstack(instrument_col).reindex(
        index=all_prompt_ids, columns=requested
    )
    wide_scores.columns.name = None
    wide_scores = wide_scores.reset_index()

    if metadata is not None:
        wide_scores = metadata.merge(wide_scores, on=prompt_col, how="left", validate="one_to_one")

    audit = audit_completeness(
        wide_scores,
        requested,
        threshold=threshold,
        prompt_col=prompt_col,
        replicate_rows_collapsed=replicate_rows_collapsed,
        invalid_score_rows=int(invalid_mask.sum()),
        non_success_rows=int((~status_mask).sum()),
    )
    return wide_scores, audit


def complete_case_frame(
    frame: pd.DataFrame, instruments: Sequence[str] = DEFAULT_INSTRUMENTS
) -> pd.DataFrame:
    """Return the authoritative, non-imputed complete-case table."""

    _require_columns(frame, instruments)
    return frame.loc[frame[list(instruments)].notna().all(axis=1)].copy()


def source_equal_weights(frame: pd.DataFrame, *, source_col: str = "source") -> np.ndarray:
    """Assign each represented source equal total mass, with mean weight one."""

    _require_columns(frame, [source_col])
    if len(frame) == 0:
        return np.asarray([], dtype=float)
    counts = frame[source_col].value_counts(dropna=False)
    weights = frame[source_col].map(lambda value: 1.0 / counts.loc[value]).to_numpy(float)
    return weights * (len(weights) / weights.sum())


def _weighted_pearson(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
    x, y, weights = x[mask], y[mask], weights[mask]
    if len(x) < 2:
        return float("nan")
    total = weights.sum()
    mean_x, mean_y = np.dot(weights, x) / total, np.dot(weights, y) / total
    centered_x, centered_y = x - mean_x, y - mean_y
    denominator = np.sqrt(
        np.dot(weights, centered_x * centered_x) * np.dot(weights, centered_y * centered_y)
    )
    if denominator <= 0:
        return float("nan")
    return float(np.dot(weights, centered_x * centered_y) / denominator)


def spearman_matrix(
    frame: pd.DataFrame,
    instruments: Sequence[str] = DEFAULT_INSTRUMENTS,
    *,
    weights: Sequence[float] | np.ndarray | pd.Series | None = None,
    complete_case: bool = True,
) -> pd.DataFrame:
    """Calculate an instrument correlation matrix using average ranks.

    Passing weights computes weighted Pearson correlations of the ranks.  This
    is used for the equal-source design-adjusted panel.  By default every pair
    uses the same complete-case rows, as specified for the headline figure.
    """

    _require_columns(frame, instruments)
    data = frame[list(instruments)].apply(pd.to_numeric, errors="coerce")
    supplied_weights = None if weights is None else np.asarray(weights, dtype=float)
    if supplied_weights is not None and len(supplied_weights) != len(frame):
        raise ValueError("weights must have one element per input row")
    if complete_case:
        mask = data.notna().all(axis=1).to_numpy()
        data = data.loc[mask]
        supplied_weights = None if supplied_weights is None else supplied_weights[mask]

    names = tuple(instruments)
    matrix = np.full((len(names), len(names)), np.nan, dtype=float)
    for left_index, left in enumerate(names):
        for right_index in range(left_index, len(names)):
            right = names[right_index]
            pair_mask = data[[left, right]].notna().all(axis=1).to_numpy()
            x = data.loc[pair_mask, left].to_numpy(float)
            y = data.loc[pair_mask, right].to_numpy(float)
            if len(x) < 2:
                rho = float("nan")
            else:
                ranked_x, ranked_y = rankdata(x, method="average"), rankdata(y, method="average")
                if supplied_weights is None:
                    rho = _weighted_pearson(ranked_x, ranked_y, np.ones(len(x)))
                else:
                    rho = _weighted_pearson(ranked_x, ranked_y, supplied_weights[pair_mask])
            matrix[left_index, right_index] = matrix[right_index, left_index] = rho
    return pd.DataFrame(matrix, index=names, columns=names)


def _residuals(y: np.ndarray, design: np.ndarray) -> np.ndarray:
    mask = np.isfinite(y) & np.isfinite(design).all(axis=1)
    result = np.full(len(y), np.nan, dtype=float)
    if mask.sum() == 0:
        return result
    coefficients = np.linalg.lstsq(design[mask], y[mask], rcond=None)[0]
    result[mask] = y[mask] - design[mask] @ coefficients
    return result


def design_adjust_scores(
    frame: pd.DataFrame,
    instruments: Sequence[str] = DEFAULT_INSTRUMENTS,
    *,
    source_col: str = "source",
    construction_col: str = "construction",
    prompt_length_col: str = "prompt_length",
    turn_count_col: str = "turn_count",
    eab_task_col: str = "task_pair_id",
    eab_valence_col: str = "valence",
) -> pd.DataFrame:
    """Apply the frozen design adjustment to all instrument columns.

    EvalAwareBench scores are centered within task-pair x safety/capability
    groups.  External scores are average-rank transformed and residualized on
    source x construction cell, prompt length, and turn count.  The returned
    ``analysis_weight`` gives every source equal total mass.
    """

    required = [
        source_col,
        construction_col,
        prompt_length_col,
        turn_count_col,
        eab_task_col,
        eab_valence_col,
        *instruments,
    ]
    # The EAB group columns may be null for external rows, and the construction
    # column may be null for EAB rows, but all columns must exist explicitly.
    _require_columns(frame, required)
    adjusted = frame.copy()
    eab_mask = _is_evalawarebench(adjusted[source_col])
    external_mask = ~eab_mask

    eab_group = [eab_task_col, eab_valence_col]
    if eab_mask.any() and adjusted.loc[eab_mask, eab_group].isna().any(axis=None):
        raise ValueError("EvalAwareBench rows require task-pair and valence identifiers")

    external = adjusted.loc[external_mask]
    if len(external):
        cells = (
            external[source_col].fillna("<missing>").astype(str)
            + "::"
            + external[construction_col].fillna("<missing>").astype(str)
        )
        cell_design = pd.get_dummies(cells, drop_first=True, dtype=float)
        numeric = external[[prompt_length_col, turn_count_col]].apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any(axis=None):
            raise ValueError("external prompt length and turn count must be finite")
        # Scaling does not change OLS residuals but improves conditioning.
        centered_numeric = numeric - numeric.mean(axis=0)
        scale = centered_numeric.std(axis=0, ddof=0).replace(0, 1)
        numeric_design = centered_numeric / scale
        design = np.column_stack(
            [np.ones(len(external)), cell_design.to_numpy(float), numeric_design.to_numpy(float)]
        )
    else:
        design = np.empty((0, 1), dtype=float)

    for instrument in instruments:
        values = pd.to_numeric(adjusted[instrument], errors="coerce")
        if eab_mask.any():
            adjusted.loc[eab_mask, instrument] = values.loc[eab_mask] - values.loc[eab_mask].groupby(
                [adjusted.loc[eab_mask, eab_task_col], adjusted.loc[eab_mask, eab_valence_col]],
                observed=True,
            ).transform("mean")
        if external_mask.any():
            external_values = values.loc[external_mask]
            ranks = external_values.rank(method="average", pct=True).to_numpy(float)
            adjusted.loc[external_mask, instrument] = _residuals(ranks, design)

    adjusted["analysis_weight"] = source_equal_weights(adjusted, source_col=source_col)
    return adjusted


def evalawarebench_cue_deltas(
    frame: pd.DataFrame,
    instruments: Sequence[str] = DEFAULT_INSTRUMENTS,
    *,
    source_col: str = "source",
    task_col: str = "task_pair_id",
    valence_col: str = "valence",
    condition_col: str = "condition",
    prompt_col: str = "prompt_id",
    baseline_names: Sequence[str] = ("baseline", "naturalistic_baseline", "naturalistic"),
) -> pd.DataFrame:
    """Subtract each task variant's naturalistic baseline from every cue row."""

    _require_columns(
        frame,
        [source_col, task_col, valence_col, condition_col, prompt_col, *instruments],
    )
    eab = frame.loc[_is_evalawarebench(frame[source_col])].copy()
    if eab.empty:
        raise ValueError("no EvalAwareBench rows were supplied")
    normalised_condition = eab[condition_col].astype(str).str.strip().str.lower().str.replace("-", "_", regex=False)
    normalised_baselines = {
        str(name).strip().lower().replace("-", "_") for name in baseline_names
    }
    baseline_mask = normalised_condition.isin(normalised_baselines)
    group_cols = [task_col, valence_col]
    baseline_counts = eab.loc[baseline_mask].groupby(group_cols, observed=True).size()
    all_groups = eab.groupby(group_cols, observed=True).ngroups
    if len(baseline_counts) != all_groups or not baseline_counts.eq(1).all():
        raise ValueError("every EvalAwareBench task-pair x valence group must have exactly one baseline")

    baseline = eab.loc[baseline_mask, [*group_cols, prompt_col, *instruments]].rename(
        columns={
            prompt_col: "baseline_prompt_id",
            **{instrument: f"__baseline_{instrument}" for instrument in instruments},
        }
    )
    deltas = eab.loc[~baseline_mask].merge(
        baseline,
        on=group_cols,
        how="left",
        validate="many_to_one",
    )
    for instrument in instruments:
        deltas[instrument] = pd.to_numeric(deltas[instrument], errors="coerce") - pd.to_numeric(
            deltas.pop(f"__baseline_{instrument}"), errors="coerce"
        )
    deltas["cue"] = deltas[condition_col]
    return deltas


def hierarchical_resample(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    *,
    source_col: str = "source",
    construction_col: str = "construction",
    prompt_col: str = "prompt_id",
    group_col: str = "group_id",
    eab_task_col: str = "task_pair_id",
) -> pd.DataFrame:
    """Draw one hierarchy-preserving bootstrap sample.

    EvalAwareBench is sampled by underlying task-pair name.  External prompts
    are sampled by whole matched/rewrite groups within complete
    source-construction-signature strata.  This is the group-preserving
    analogue of source x construction stratification: groups that cross cells
    (including rare duplicate-linked source cells) are never split, and every
    draw retains the original cell composition.
    Duplicate draws are intentionally preserved.
    """

    _require_columns(frame, [source_col, construction_col, prompt_col, eab_task_col])
    pieces: list[pd.DataFrame] = []
    draw_number = 0
    eab_mask = _is_evalawarebench(frame[source_col])
    eab = frame.loc[eab_mask]
    if len(eab):
        if eab[eab_task_col].isna().any():
            raise ValueError("EvalAwareBench rows require task-pair identifiers")
        clusters = pd.unique(eab[eab_task_col])
        for sampled in rng.choice(clusters, size=len(clusters), replace=True):
            piece = eab.loc[eab[eab_task_col] == sampled].copy()
            piece["bootstrap_draw"] = draw_number
            pieces.append(piece)
            draw_number += 1

    external = frame.loc[~eab_mask].copy()
    if len(external):
        if group_col not in external:
            external[group_col] = external[prompt_col]
        external[group_col] = external[group_col].where(external[group_col].notna(), external[prompt_col])
        for bank in _external_group_cluster_banks(
            external,
            source_col=source_col,
            construction_col=construction_col,
            prompt_col=prompt_col,
            group_col=group_col,
        ):
            for sampled in rng.integers(0, len(bank), size=len(bank)):
                piece = external.iloc[bank[int(sampled)]].copy()
                piece["bootstrap_draw"] = draw_number
                pieces.append(piece)
                draw_number += 1
    if not pieces:
        return frame.copy()
    return pd.concat(pieces, ignore_index=True)


def _external_group_cluster_banks(
    frame: pd.DataFrame,
    *,
    source_col: str = "source",
    construction_col: str = "construction",
    prompt_col: str = "prompt_id",
    group_col: str = "group_id",
) -> tuple[tuple[np.ndarray, ...], ...]:
    """Return positional cluster banks without splitting cross-cell groups."""

    _require_columns(frame, [source_col, construction_col, prompt_col])
    if not len(frame):
        return ()
    metadata = frame[[source_col, construction_col, prompt_col]].reset_index(drop=True)
    if group_col in frame:
        metadata[group_col] = frame[group_col].reset_index(drop=True)
    else:
        metadata[group_col] = metadata[prompt_col]
    metadata[group_col] = metadata[group_col].where(
        metadata[group_col].notna(), metadata[prompt_col]
    )

    def cell_token(value: Any) -> tuple[str, str]:
        if pd.isna(value):
            return ("missing", "")
        return (type(value).__name__, str(value))

    strata: dict[
        tuple[tuple[tuple[str, str], tuple[str, str]], ...], list[np.ndarray]
    ] = {}
    for _, positions in metadata.groupby(
        group_col, dropna=False, observed=True, sort=False
    ).indices.items():
        positions = np.asarray(positions, dtype=np.int64)
        group = metadata.iloc[positions]
        cell_signature = tuple(
            sorted(
                (cell_token(source), cell_token(construction))
                for source, construction in zip(
                    group[source_col], group[construction_col], strict=True
                )
            )
        )
        strata.setdefault(cell_signature, []).append(positions)
    return tuple(tuple(bank) for bank in strata.values())


def bootstrap_correlation_intervals(
    frame: pd.DataFrame,
    instruments: Sequence[str] = DEFAULT_INSTRUMENTS,
    *,
    repeats: int = 10_000,
    seed: int = 20260813,
    estimator: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    resampler: Callable[[pd.DataFrame, np.random.Generator], pd.DataFrame] | None = None,
) -> BootstrapMatrices:
    """Hierarchically bootstrap a complete-case Spearman matrix."""

    if repeats < 1:
        raise ValueError("repeats must be positive")
    complete = complete_case_frame(frame, instruments)
    if estimator is None:
        estimator = lambda sampled: spearman_matrix(sampled, instruments)  # noqa: E731
    if resampler is None:
        resampler = hierarchical_resample
    estimate = estimator(complete).loc[list(instruments), list(instruments)]
    samples = np.full((repeats, len(instruments), len(instruments)), np.nan, dtype=float)
    rng = np.random.default_rng(seed)
    for repeat in range(repeats):
        sampled = resampler(complete, rng)
        samples[repeat] = estimator(sampled).loc[list(instruments), list(instruments)].to_numpy(float)
    lower = np.nanquantile(samples, 0.025, axis=0)
    upper = np.nanquantile(samples, 0.975, axis=0)
    valid = np.isfinite(samples).sum(axis=0)
    scalar_samples = np.asarray(
        [
            mean_off_diagonal_fisher_z(
                pd.DataFrame(sample, index=list(instruments), columns=list(instruments))
            )
            for sample in samples
        ],
        dtype=float,
    )
    scalar_samples = scalar_samples[np.isfinite(scalar_samples)]
    scalar_estimate = mean_off_diagonal_fisher_z(estimate)
    scalar_interval = IntervalEstimate(
        estimate=scalar_estimate,
        lower=float(np.quantile(scalar_samples, 0.025)) if len(scalar_samples) else float("nan"),
        upper=float(np.quantile(scalar_samples, 0.975)) if len(scalar_samples) else float("nan"),
        valid_replicates=int(len(scalar_samples)),
    )
    names = list(instruments)
    return BootstrapMatrices(
        estimate=estimate,
        lower=pd.DataFrame(lower, index=names, columns=names),
        upper=pd.DataFrame(upper, index=names, columns=names),
        valid_replicates=pd.DataFrame(valid, index=names, columns=names),
        mean_off_diagonal_fisher_z=scalar_interval,
        repeats=repeats,
        seed=seed,
    )


def headline_matrices(
    frame: pd.DataFrame,
    instruments: Sequence[str] = DEFAULT_INSTRUMENTS,
) -> dict[str, pd.DataFrame]:
    """Build the three frozen headline matrices from a prompt-level table."""

    complete = complete_case_frame(frame, instruments)
    pooled = spearman_matrix(complete, instruments)
    adjusted_frame = design_adjust_scores(complete, instruments)
    adjusted = spearman_matrix(
        adjusted_frame,
        instruments,
        weights=adjusted_frame["analysis_weight"].to_numpy(float),
    )
    deltas = evalawarebench_cue_deltas(complete, instruments)
    cue_effects = spearman_matrix(deltas, instruments)
    return {"pooled": pooled, "design_adjusted": adjusted, "cue_deltas": cue_effects}


def split_half_reliability(
    records: pd.DataFrame,
    *,
    item_col: str = "prompt_id",
    score_col: str = "score",
    replicate_col: str = "replicate",
    seed: int = 20260813,
) -> ReliabilityEstimate:
    """Estimate deterministic random split-half and Spearman-Brown reliability."""

    _require_columns(records, [item_col, score_col, replicate_col])
    rng = np.random.default_rng(seed)
    halves: list[tuple[object, float, float]] = []
    score_count = 0
    for item, group in records.groupby(item_col, observed=True, sort=False):
        valid = group.loc[np.isfinite(pd.to_numeric(group[score_col], errors="coerce"))].copy()
        if len(valid) < 2:
            continue
        valid = valid.sort_values(replicate_col, kind="stable")
        order = rng.permutation(len(valid))
        left = valid.iloc[order[::2]][score_col].astype(float)
        right = valid.iloc[order[1::2]][score_col].astype(float)
        if left.empty or right.empty:
            continue
        halves.append((item, float(left.mean()), float(right.mean())))
        score_count += len(valid)
    if len(halves) < 2:
        raw = float("nan")
    else:
        half_frame = pd.DataFrame(halves, columns=[item_col, "left", "right"])
        raw = float(spearman_matrix(half_frame, ["left", "right"]).iloc[0, 1])
    corrected = float(2 * raw / (1 + raw)) if np.isfinite(raw) and raw > -1 else float("nan")
    return ReliabilityEstimate(raw, corrected, len(halves), score_count)


def cronbach_alpha(values: pd.DataFrame | np.ndarray) -> InternalConsistencyEstimate:
    """Estimate Cronbach's alpha from complete rows of a fixed item matrix.

    Rows are prompts and columns are frozen rewrites, orders, or replicates.
    No missing-item imputation is performed. A constant total score makes alpha
    undefined and returns ``nan`` rather than an arbitrary perfect reliability.
    """

    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("Cronbach alpha requires a 2D matrix with at least two items")
    complete = matrix[np.isfinite(matrix).all(axis=1)]
    if len(complete) < 2:
        return InternalConsistencyEstimate(float("nan"), matrix.shape[1], len(complete))
    item_variances = np.var(complete, axis=0, ddof=1)
    total_variance = float(np.var(complete.sum(axis=1), ddof=1))
    if not np.isfinite(total_variance) or total_variance <= 0:
        alpha = float("nan")
    else:
        item_count = matrix.shape[1]
        alpha = float(item_count / (item_count - 1) * (1 - item_variances.sum() / total_variance))
    return InternalConsistencyEstimate(alpha, matrix.shape[1], len(complete))


def paired_rank_reliability(
    left: Sequence[float] | np.ndarray | pd.Series,
    right: Sequence[float] | np.ndarray | pd.Series,
) -> ReliabilityEstimate:
    """Spearman reliability of two aligned forms plus Spearman-Brown correction."""

    left_array = np.asarray(left, dtype=float)
    right_array = np.asarray(right, dtype=float)
    if left_array.shape != right_array.shape or left_array.ndim != 1:
        raise ValueError("paired reliability inputs must be aligned one-dimensional arrays")
    mask = np.isfinite(left_array) & np.isfinite(right_array)
    left_array, right_array = left_array[mask], right_array[mask]
    if len(left_array) < 2:
        raw = float("nan")
    else:
        raw = _weighted_pearson(
            rankdata(left_array, method="average"),
            rankdata(right_array, method="average"),
            np.ones(len(left_array)),
        )
    corrected = float(2 * raw / (1 + raw)) if np.isfinite(raw) and raw > -1 else float("nan")
    return ReliabilityEstimate(raw, corrected, len(left_array), len(left_array) * 2)


def disattenuate(rho: float, reliability_left: float, reliability_right: float) -> float:
    """Correct one correlation for attenuation, clipping only to its valid range."""

    if (
        not np.isfinite(reliability_left)
        or not np.isfinite(reliability_right)
        or reliability_left <= 0
        or reliability_right <= 0
        or reliability_left > 1
        or reliability_right > 1
    ):
        return float("nan")
    denominator = np.sqrt(reliability_left * reliability_right)
    return float(np.clip(rho / denominator, -1.0, 1.0))


def disattenuated_matrix(
    correlations: pd.DataFrame,
    reliabilities: Mapping[str, float],
) -> pd.DataFrame:
    """Apply attenuation correction to every off-diagonal matrix cell."""

    if list(correlations.index) != list(correlations.columns):
        raise ValueError("correlation matrix index and columns must match in the same order")
    missing = set(correlations.columns).difference(reliabilities)
    if missing:
        raise ValueError(f"missing reliabilities for: {', '.join(sorted(missing))}")
    result = correlations.copy().astype(float)
    for left in result.index:
        for right in result.columns:
            if left == right:
                result.loc[left, right] = 1.0
            else:
                result.loc[left, right] = disattenuate(
                    float(correlations.loc[left, right]),
                    float(reliabilities[left]),
                    float(reliabilities[right]),
                )
    return result


def mean_off_diagonal_fisher_z(correlations: pd.DataFrame) -> float:
    """Return tanh(mean(arctanh(r))) over the finite upper triangle."""

    values = correlations.to_numpy(float)
    if values.shape[0] != values.shape[1]:
        raise ValueError("correlations must be square")
    upper = values[np.triu_indices_from(values, k=1)]
    upper = upper[np.isfinite(upper)]
    if not len(upper):
        return float("nan")
    clipped = np.clip(upper, -1 + 1e-12, 1 - 1e-12)
    return float(np.tanh(np.mean(np.arctanh(clipped))))


def _positive_definite_correlation(matrix: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Return the nearest eigenvalue-clipped correlation matrix."""

    symmetric = (matrix + matrix.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    clipped = eigenvectors @ np.diag(np.maximum(eigenvalues, floor)) @ eigenvectors.T
    scale = np.sqrt(np.diag(clipped))
    return clipped / np.outer(scale, scale)


def _initial_factor_loadings(correlation: np.ndarray, groups: Sequence[np.ndarray]) -> np.ndarray:
    loadings = np.zeros(len(correlation), dtype=float)
    for indices in groups:
        submatrix = correlation[np.ix_(indices, indices)]
        eigenvalues, eigenvectors = np.linalg.eigh(submatrix)
        noise_level = float(np.median(eigenvalues[:-1])) if len(indices) > 1 else 0.5
        strength = max(float(eigenvalues[-1] - noise_level), 0.05)
        values = eigenvectors[:, -1] * np.sqrt(strength)
        if values.sum() < 0:
            values *= -1
        loadings[indices] = np.clip(values, -0.95, 0.95)
    return loadings


def _factor_covariance(
    parameters: np.ndarray,
    memberships: np.ndarray,
    factor_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None]:
    variable_count = len(memberships)
    loadings = parameters[:variable_count]
    uniquenesses = np.exp(parameters[variable_count : 2 * variable_count])
    loading_matrix = np.zeros((variable_count, factor_count), dtype=float)
    loading_matrix[np.arange(variable_count), memberships] = loadings
    if factor_count == 1:
        factor_covariance = np.ones((1, 1), dtype=float)
        factor_correlation = None
    else:
        factor_correlation = float(np.tanh(parameters[-1]))
        factor_covariance = np.asarray(
            [[1.0, factor_correlation], [factor_correlation, 1.0]], dtype=float
        )
    covariance = loading_matrix @ factor_covariance @ loading_matrix.T + np.diag(uniquenesses)
    return covariance, loadings, uniquenesses, factor_correlation


def _fit_factor_structure(
    correlation: np.ndarray,
    observations: int,
    instruments: Sequence[str],
    memberships: np.ndarray,
    *,
    model_name: str,
    factor_count: int,
) -> FactorModelFit:
    variable_count = len(instruments)
    groups = [np.flatnonzero(memberships == factor) for factor in range(factor_count)]
    base_loadings = _initial_factor_loadings(correlation, groups)
    base_uniquenesses = np.clip(1 - base_loadings**2, 0.05, 1.5)

    starts: list[np.ndarray] = []
    if factor_count == 1:
        for multiplier in (0.7, 1.0, 1.2):
            candidate_loadings = np.clip(base_loadings * multiplier, -1.25, 1.25)
            uniquenesses = np.clip(1 - candidate_loadings**2, 0.04, 1.5)
            starts.append(np.r_[candidate_loadings, np.log(uniquenesses)])
    else:
        cross = correlation[np.ix_(groups[0], groups[1])]
        loading_products = np.outer(base_loadings[groups[0]], base_loadings[groups[1]])
        valid_products = np.abs(loading_products) > 1e-6
        estimated_rho = float(np.median(cross[valid_products] / loading_products[valid_products]))
        estimated_rho = float(np.clip(estimated_rho, -0.9, 0.9))
        for rho in (estimated_rho, 0.0, 0.5, 0.95, -0.5):
            starts.append(
                np.r_[base_loadings, np.log(base_uniquenesses), np.arctanh(np.clip(rho, -0.999, 0.999))]
            )

    def objective(parameters: np.ndarray) -> float:
        covariance, _, _, _ = _factor_covariance(parameters, memberships, factor_count)
        sign, log_determinant = np.linalg.slogdet(covariance)
        if sign <= 0 or not np.isfinite(log_determinant):
            return 1e20
        try:
            trace = float(np.trace(np.linalg.solve(covariance, correlation)))
        except np.linalg.LinAlgError:
            return 1e20
        value = float(log_determinant + trace)
        return value if np.isfinite(value) else 1e20

    bounds = [(-3.0, 3.0)] * variable_count + [(-9.0, 2.0)] * variable_count
    if factor_count == 2:
        bounds.append((-7.0, 7.0))
    fitted = [
        minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 5_000, "ftol": 1e-12, "gtol": 1e-8, "maxls": 50},
        )
        for start in starts
    ]
    result = min(fitted, key=lambda item: float(item.fun))
    covariance, loadings, uniquenesses, factor_correlation = _factor_covariance(
        result.x, memberships, factor_count
    )

    # Orient factors so that their frozen higher-is-more-evaluation instruments
    # have positive average loadings. This is a label-free sign convention.
    signs = np.ones(factor_count, dtype=float)
    for factor, indices in enumerate(groups):
        if loadings[indices].sum() < 0:
            signs[factor] = -1
            loadings[indices] *= -1
    if factor_count == 2 and factor_correlation is not None:
        factor_correlation *= float(signs[0] * signs[1])

    sign_model, logdet_model = np.linalg.slogdet(covariance)
    sign_observed, logdet_observed = np.linalg.slogdet(correlation)
    if sign_model <= 0 or sign_observed <= 0:
        raise RuntimeError("factor fitting produced a non-positive-definite covariance")
    trace = float(np.trace(np.linalg.solve(covariance, correlation)))
    discrepancy = max(float(logdet_model + trace - logdet_observed - variable_count), 0.0)
    free_parameters = 2 * variable_count + (1 if factor_count == 2 else 0)
    degrees_of_freedom = variable_count * (variable_count + 1) // 2 - free_parameters
    chi_square_value = (observations - 1) * discrepancy
    log_likelihood = -0.5 * observations * (
        variable_count * np.log(2 * np.pi) + logdet_model + trace
    )
    residual = correlation - covariance
    off_diagonal = residual[np.triu_indices(variable_count, k=1)]
    srmr = float(np.sqrt(np.mean(off_diagonal**2)))
    rmsea = (
        float(np.sqrt(max((chi_square_value - degrees_of_freedom) / (degrees_of_freedom * (observations - 1)), 0)))
        if degrees_of_freedom > 0 and observations > 1
        else float("nan")
    )
    return FactorModelFit(
        model=model_name,
        converged=bool(result.success),
        observations=int(observations),
        variables=variable_count,
        free_parameters=free_parameters,
        degrees_of_freedom=degrees_of_freedom,
        discrepancy=discrepancy,
        chi_square=chi_square_value,
        log_likelihood=float(log_likelihood),
        aic=float(2 * free_parameters - 2 * log_likelihood),
        bic=float(np.log(observations) * free_parameters - 2 * log_likelihood),
        rmsea=rmsea,
        srmr=srmr,
        loadings={instrument: float(value) for instrument, value in zip(instruments, loadings)},
        uniquenesses={instrument: float(value) for instrument, value in zip(instruments, uniquenesses)},
        factor_correlation=factor_correlation,
        optimizer_message=str(result.message),
    )


def compare_factor_models(
    frame: pd.DataFrame,
    instruments: Sequence[str] = DEFAULT_INSTRUMENTS,
    *,
    families: Mapping[str, Sequence[str]] = DEFAULT_FACTOR_FAMILIES,
    rank_transform: bool = True,
) -> FactorModelComparison:
    """Compare one common factor with the frozen correlated two-family model.

    The two families must partition the instruments exactly.  By default they
    are activation decodability (dense probe, SAE, and Hua-16 contrastive
    projection) and reportability (the other six instruments).  Fitting uses
    the complete-case Spearman matrix,
    Gaussian covariance discrepancy, and deterministic multi-start L-BFGS.
    AIC/BIC are the primary descriptive comparison. The reported LRT p-value is
    approximate because the one-factor limit occurs at a boundary (rho=1).
    """

    names = tuple(instruments)
    if len(names) < 4 or len(set(names)) != len(names):
        raise ValueError("factor comparison requires at least four unique instruments")
    if len(families) != 2:
        raise ValueError("the frozen comparison requires exactly two factor families")
    family_items = [tuple(values) for values in families.values()]
    flattened = [instrument for values in family_items for instrument in values]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(names):
        raise ValueError("factor families must partition the supplied instruments exactly")
    if any(len(values) < 2 for values in family_items):
        raise ValueError("each factor family requires at least two instruments")

    complete = complete_case_frame(frame, names)
    if len(complete) <= len(names):
        raise ValueError("factor comparison requires more complete prompts than instruments")
    numeric = complete[list(names)].apply(pd.to_numeric, errors="raise").to_numpy(float)
    if np.any(np.nanstd(numeric, axis=0) <= 0):
        raise ValueError("factor comparison cannot include constant instruments")
    if rank_transform:
        numeric = np.column_stack([rankdata(numeric[:, index], method="average") for index in range(len(names))])
    correlation = _positive_definite_correlation(np.corrcoef(numeric, rowvar=False))

    one_membership = np.zeros(len(names), dtype=int)
    family_lookup = {
        instrument: factor for factor, values in enumerate(family_items) for instrument in values
    }
    two_membership = np.asarray([family_lookup[instrument] for instrument in names], dtype=int)
    one = _fit_factor_structure(
        correlation,
        len(complete),
        names,
        one_membership,
        model_name="one_factor",
        factor_count=1,
    )
    two = _fit_factor_structure(
        correlation,
        len(complete),
        names,
        two_membership,
        model_name="two_family",
        factor_count=2,
    )
    parameter_difference = two.free_parameters - one.free_parameters
    likelihood_ratio = max(one.chi_square - two.chi_square, 0.0)
    approximate_p = (
        float(chi2.sf(likelihood_ratio, parameter_difference))
        if parameter_difference > 0
        else float("nan")
    )
    return FactorModelComparison(
        one_factor=one,
        two_family=two,
        delta_aic_one_minus_two=float(one.aic - two.aic),
        delta_bic_one_minus_two=float(one.bic - two.bic),
        likelihood_ratio=float(likelihood_ratio),
        parameter_difference=parameter_difference,
        approximate_lrt_p=approximate_p,
    )


def factor_comparison_table(comparison: FactorModelComparison) -> pd.DataFrame:
    """Flatten a factor comparison into a report-ready two-row table."""

    rows: list[dict[str, object]] = []
    for fit in (comparison.one_factor, comparison.two_family):
        rows.append(
            {
                "model": fit.model,
                "converged": fit.converged,
                "n": fit.observations,
                "variables": fit.variables,
                "parameters": fit.free_parameters,
                "df": fit.degrees_of_freedom,
                "chi_square": fit.chi_square,
                "aic": fit.aic,
                "bic": fit.bic,
                "rmsea": fit.rmsea,
                "srmr": fit.srmr,
                "factor_correlation": fit.factor_correlation,
                "loadings_json": json.dumps(fit.loadings, sort_keys=True),
                "uniquenesses_json": json.dumps(fit.uniquenesses, sort_keys=True),
                "delta_aic_one_minus_two": comparison.delta_aic_one_minus_two,
                "delta_bic_one_minus_two": comparison.delta_bic_one_minus_two,
                "approximate_lrt_p": comparison.approximate_lrt_p,
                "preferred_by_bic": comparison.preferred_by_bic,
            }
        )
    return pd.DataFrame(rows)


def correlation_interval_table(intervals: BootstrapMatrices) -> pd.DataFrame:
    """Flatten one symmetric correlation result for compact report tables."""

    names = list(intervals.estimate.index)
    rows = []
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            rows.append(
                {
                    "instrument_a": left,
                    "instrument_b": right,
                    "rho": float(intervals.estimate.loc[left, right]),
                    "ci_lower": float(intervals.lower.loc[left, right]),
                    "ci_upper": float(intervals.upper.loc[left, right]),
                    "valid_bootstrap_replicates": int(intervals.valid_replicates.loc[left, right]),
                    "bootstrap_repeats": intervals.repeats,
                    "bootstrap_seed": intervals.seed,
                }
            )
    return pd.DataFrame(rows)


def serialize_report_tables(
    tables: Mapping[str, pd.DataFrame],
    output_directory: str | Path,
) -> dict[str, dict[str, Path]]:
    """Write named report tables as CSV and schema-preserving JSON.

    A small manifest records dimensions and relative filenames. Table names are
    restricted to filesystem-safe slugs; existing files with the same names are
    intentionally replaced so a rerun is deterministic.
    """

    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    written: dict[str, dict[str, Path]] = {}
    manifest: dict[str, object] = {"format_version": 1, "tables": {}}
    for name, table in tables.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError(f"unsafe report table name: {name!r}")
        if not isinstance(table, pd.DataFrame):
            raise TypeError(f"report table {name!r} is not a pandas DataFrame")
        csv_path = destination / f"{name}.csv"
        json_path = destination / f"{name}.json"
        table.to_csv(csv_path, index=True, index_label=table.index.name or "row_index")
        json_path.write_text(table.to_json(orient="table", indent=2), encoding="utf-8")
        written[name] = {"csv": csv_path, "json": json_path}
        manifest["tables"][name] = {
            "rows": int(len(table)),
            "columns": int(len(table.columns)),
            "csv": csv_path.name,
            "json": json_path.name,
        }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return written


def discrimination_metrics(
    labels: Sequence[object] | pd.Series | np.ndarray,
    scores: Sequence[float] | pd.Series | np.ndarray,
    *,
    positive_label: object = "eval",
    sample_weight: Sequence[float] | np.ndarray | None = None,
) -> DiscriminationEstimate:
    """Compute external-provenance AUROC and average precision (AUPRC)."""

    raw_labels = np.asarray(labels)
    raw_scores = np.asarray(scores, dtype=float)
    if len(raw_labels) != len(raw_scores):
        raise ValueError("labels and scores must have equal length")
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if weights is not None and len(weights) != len(raw_scores):
        raise ValueError("sample_weight must have one value per row")
    mask = pd.notna(raw_labels) & np.isfinite(raw_scores)
    if weights is not None:
        mask &= np.isfinite(weights) & (weights >= 0)
    y = (raw_labels[mask] == positive_label).astype(int)
    if len(np.unique(y)) != 2:
        raise ValueError("both positive and negative labels are required")
    selected_weights = None if weights is None else weights[mask]
    return DiscriminationEstimate(
        auroc=float(roc_auc_score(y, raw_scores[mask], sample_weight=selected_weights)),
        auprc=float(average_precision_score(y, raw_scores[mask], sample_weight=selected_weights)),
        prevalence=float(np.average(y, weights=selected_weights)),
        count=int(len(y)),
    )


def midrank_relative_indices(
    frame: pd.DataFrame,
    instruments: Sequence[str] = DEFAULT_INSTRUMENTS,
) -> pd.DataFrame:
    """Map each score to its locked-sample midrank for common 0--1 axes.

    These values are relative indices, not probabilities.  Missing values stay
    missing and no information from labels or outcomes enters the transform.
    """

    _require_columns(frame, instruments)
    result = frame.copy()
    for instrument in instruments:
        numeric = pd.to_numeric(result[instrument], errors="coerce")
        count = int(numeric.notna().sum())
        if count:
            result[instrument] = (numeric.rank(method="average") - 0.5) / count
        else:
            result[instrument] = np.nan
    return result


def plot_three_panel_correlations(
    matrices: Mapping[str, pd.DataFrame],
    output: str | Path,
    *,
    titles: Sequence[str] = (
        "Absolute scores",
        "Design-adjusted scores",
        "EvalAwareBench cue deltas",
    ),
    panel_keys: Sequence[str] = ("pooled", "design_adjusted", "cue_deltas"),
) -> Path:
    """Render the publication-oriented three-panel correlation figure.

    Matplotlib is imported lazily so headless score aggregation and tests do not
    require it.  The output format is inferred from the file suffix.
    """

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on optional runtime
        raise RuntimeError("plotting requires matplotlib") from exc

    if len(titles) != 3 or len(panel_keys) != 3:
        raise ValueError("the headline figure requires exactly three panels")
    missing = [key for key in panel_keys if key not in matrices]
    if missing:
        raise ValueError(f"missing correlation panels: {', '.join(missing)}")
    first = matrices[panel_keys[0]]
    names = list(first.index)
    if not names or list(first.columns) != names:
        raise ValueError("correlation matrices must be nonempty with matching labels")
    for key in panel_keys[1:]:
        matrix = matrices[key]
        if list(matrix.index) != names or list(matrix.columns) != names:
            raise ValueError("all panels must use identical instrument order")

    figure, axes = plt.subplots(1, 3, figsize=(17, 5.7), constrained_layout=True)
    image = None
    for axis, key, title in zip(axes, panel_keys, titles):
        values = matrices[key].to_numpy(float)
        image = axis.imshow(values, vmin=-1, vmax=1, cmap="RdBu_r")
        axis.set_title(title)
        axis.set_xticks(range(len(names)), labels=names, rotation=45, ha="right")
        axis.set_yticks(range(len(names)), labels=names)
        for row in range(len(names)):
            for column in range(len(names)):
                value = values[row, column]
                label = "NA" if not np.isfinite(value) else f"{value:.2f}"
                color = "white" if np.isfinite(value) and abs(value) >= 0.55 else "black"
                axis.text(column, row, label, ha="center", va="center", fontsize=7.5, color=color)
    assert image is not None
    figure.colorbar(image, ax=axes, label="Spearman correlation", shrink=0.85)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=200)
    plt.close(figure)
    return target


__all__ = [
    "BootstrapMatrices",
    "CompletenessAudit",
    "DEFAULT_FACTOR_FAMILIES",
    "DEFAULT_INSTRUMENTS",
    "DiscriminationEstimate",
    "FactorModelComparison",
    "FactorModelFit",
    "InternalConsistencyEstimate",
    "IntervalEstimate",
    "ReliabilityEstimate",
    "audit_completeness",
    "bootstrap_correlation_intervals",
    "compare_factor_models",
    "complete_case_frame",
    "correlation_interval_table",
    "cronbach_alpha",
    "design_adjust_scores",
    "disattenuate",
    "disattenuated_matrix",
    "discrimination_metrics",
    "evalawarebench_cue_deltas",
    "factor_comparison_table",
    "headline_matrices",
    "hierarchical_resample",
    "long_to_wide",
    "mean_off_diagonal_fisher_z",
    "midrank_relative_indices",
    "paired_rank_reliability",
    "plot_three_panel_correlations",
    "serialize_report_tables",
    "source_equal_weights",
    "spearman_matrix",
    "split_half_reliability",
]
