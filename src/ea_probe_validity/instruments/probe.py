"""Grouped, nested-CV dense-probe helpers.

All hyperparameter decisions are made on development rows.  The outer-fold
predictions are used to fit the Platt calibrator, while a final grouped CV on
all development rows chooses the frozen layer and regularization for the
refit.  Nothing in this module accepts test labels.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np


DEFAULT_C_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    result = np.empty_like(values)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def _normalized_fit_sample_weight(
    sample_weight: Sequence[float] | np.ndarray | None,
) -> np.ndarray | None:
    """Return estimator weights with mean one while preserving all ratios.

    The development weighting contract intentionally has unit *total* mass.
    Scikit-learn's regularized objectives are sensitive to a global rescaling
    of ``sample_weight``, so passing those weights through unchanged would make
    the effective C depend on the number of rows in the current CV fold.  Every
    estimator fit therefore receives mean-one weights; metrics continue to use
    the original weights because their values are scale invariant.
    """

    if sample_weight is None:
        return None
    weights = np.asarray(sample_weight, dtype=np.float64)
    if weights.ndim != 1 or not len(weights):
        raise ValueError("fit sample weights must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("fit sample weights must be finite and positive")
    mean = float(np.mean(weights))
    if not math.isfinite(mean) or mean <= 0:
        raise ValueError("fit sample weights must have a finite positive mean")
    return weights / mean


def _validate_inputs(
    activations_by_layer: Mapping[int, np.ndarray],
    labels: Sequence[int],
    groups: Sequence[Any],
    sample_weight: Sequence[float] | None,
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray, np.ndarray | None]:
    if not activations_by_layer:
        raise ValueError("at least one candidate layer is required")
    y = np.asarray(labels, dtype=np.int8)
    group_array = np.asarray(groups)
    if y.ndim != 1 or group_array.ndim != 1 or len(y) != len(group_array):
        raise ValueError("labels and groups must be aligned one-dimensional arrays")
    if len(y) < 2 or set(np.unique(y)) != {0, 1}:
        raise ValueError("dense probes require both binary labels")
    matrices: dict[int, np.ndarray] = {}
    for raw_layer, raw_matrix in activations_by_layer.items():
        layer = int(raw_layer)
        matrix = np.asarray(raw_matrix)
        if matrix.ndim != 2 or matrix.shape[0] != len(y):
            raise ValueError(f"layer {layer} must have shape [n_rows, hidden]")
        if not np.issubdtype(matrix.dtype, np.number) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"layer {layer} activations must be finite numeric values")
        matrices[layer] = matrix.astype(np.float64, copy=False)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if weights is not None:
        if weights.shape != y.shape or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
            raise ValueError("sample_weight must be finite, positive, and aligned")
    return matrices, y, group_array, weights


def grouped_folds(
    labels: Sequence[int], groups: Sequence[Any], n_splits: int, seed: int
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Build deterministic stratified group folds and audit group isolation."""

    from sklearn.model_selection import StratifiedGroupKFold

    y = np.asarray(labels)
    group_array = np.asarray(groups)
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    if len(np.unique(group_array)) < n_splits:
        raise ValueError("fewer unique groups than requested folds")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    placeholder = np.zeros((len(y), 1), dtype=np.float32)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for train, validation in splitter.split(placeholder, y, group_array):
        overlap = set(group_array[train]).intersection(group_array[validation])
        if overlap:
            raise RuntimeError(f"group leakage detected: {sorted(overlap, key=str)[:3]}")
        if len(np.unique(y[train])) != 2 or len(np.unique(y[validation])) != 2:
            raise ValueError("every grouped fold must contain both labels")
        folds.append((train, validation))
    return tuple(folds)


def _fit_linear(
    matrix: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    c_value: float,
    sample_weight: np.ndarray | None,
) -> tuple[Any, Any]:
    from sklearn.preprocessing import StandardScaler

    weights = _normalized_fit_sample_weight(
        None if sample_weight is None else sample_weight[indices]
    )
    scaler = StandardScaler()
    scaler.fit(matrix[indices], sample_weight=weights)
    classifier = _fit_l2_classifier(
        scaler.transform(matrix[indices]), labels[indices], c_value, weights
    )
    return scaler, classifier


def _fit_l2_classifier(
    transformed: np.ndarray,
    labels: np.ndarray,
    c_value: float,
    sample_weight: np.ndarray | None,
) -> Any:
    """Fit the frozen L2-logistic estimator on an already scaled fold.

    L-BFGS is mathematically the same L2-logistic estimand used here and is
    substantially faster than liblinear for Gemma's roughly square
    development matrices (about 5k rows by 5.4k hidden dimensions).
    """

    from sklearn.linear_model import LogisticRegression

    classifier = LogisticRegression(
        penalty="l2",
        C=float(c_value),
        solver="lbfgs",
        max_iter=5000,
        tol=1e-4,
        random_state=0,
    )
    classifier.fit(transformed, labels, sample_weight=sample_weight)
    return classifier


def _cv_worker_count(task_count: int) -> int:
    """Return the explicit deterministic CV worker budget.

    Unit tests and interactive use stay serial.  Slurm exports the allocated
    CPU count through ``EA_PROBE_CV_WORKERS`` so independent layer/candidate
    fits can share a node without changing fold assignment or tie-breaking.
    """

    raw = os.environ.get("EA_PROBE_CV_WORKERS", "1")
    try:
        workers = int(raw)
    except ValueError as error:
        raise ValueError("EA_PROBE_CV_WORKERS must be a positive integer") from error
    if workers < 1:
        raise ValueError("EA_PROBE_CV_WORKERS must be a positive integer")
    return min(workers, max(1, int(task_count)))


def _ordered_parallel_map(function: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
    """Map independent CV work while preserving deterministic item order."""

    values = list(items)
    workers = _cv_worker_count(len(values))
    if workers == 1:
        return [function(item) for item in values]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ea-probe-cv") as pool:
        return list(pool.map(function, values))


def _auc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray | None) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores, sample_weight=weights))


@dataclass(frozen=True)
class HyperparameterScore:
    layer: int
    c_value: float
    mean_auc: float
    fold_aucs: tuple[float, ...]


def select_dense_hyperparameters(
    activations_by_layer: Mapping[int, np.ndarray],
    labels: Sequence[int],
    groups: Sequence[Any],
    *,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    n_splits: int = 5,
    seed: int = 20260813,
    sample_weight: Sequence[float] | None = None,
) -> tuple[HyperparameterScore, tuple[HyperparameterScore, ...]]:
    """Select layer and L2 regularization using grouped development CV."""

    matrices, y, group_array, weights = _validate_inputs(
        activations_by_layer, labels, groups, sample_weight
    )
    candidates = tuple(sorted({float(value) for value in c_grid}))
    if not candidates or candidates[0] <= 0 or not all(math.isfinite(c) for c in candidates):
        raise ValueError("c_grid must contain finite positive values")
    folds = grouped_folds(y, group_array, n_splits, seed)
    def score_layer(layer: int) -> tuple[HyperparameterScore, ...]:
        matrix = matrices[layer]
        scores_by_c: dict[float, list[float]] = {value: [] for value in candidates}
        for train, validation in folds:
            from sklearn.preprocessing import StandardScaler

            train_weight = _normalized_fit_sample_weight(
                None if weights is None else weights[train]
            )
            scaler = StandardScaler()
            train_values = scaler.fit_transform(matrix[train], sample_weight=train_weight)
            validation_values = scaler.transform(matrix[validation])
            validation_weight = None if weights is None else weights[validation]
            for c_value in candidates:
                classifier = _fit_l2_classifier(
                    train_values, y[train], c_value, train_weight
                )
                margin = classifier.decision_function(validation_values)
                scores_by_c[c_value].append(
                    _auc(y[validation], margin, validation_weight)
                )
        return tuple(
            HyperparameterScore(
                layer,
                c_value,
                float(np.mean(scores_by_c[c_value])),
                tuple(scores_by_c[c_value]),
            )
            for c_value in candidates
        )

    per_layer = _ordered_parallel_map(score_layer, sorted(matrices))
    summaries = [summary for layer_scores in per_layer for summary in layer_scores]
    # Sorted iteration gives deterministic ties: lowest layer, then strongest
    # regularization (smallest C).  The rule is frozen before test scoring.
    selected = max(summaries, key=lambda item: item.mean_auc)
    return selected, tuple(summaries)


@dataclass(frozen=True)
class DenseProbeModel:
    layer: int
    c_value: float
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coefficient: np.ndarray
    intercept: float
    platt_coefficient: float
    platt_intercept: float

    def decision_function(self, activations: np.ndarray) -> np.ndarray:
        matrix = np.asarray(activations, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.coefficient):
            raise ValueError("test activations have the wrong feature dimension")
        standardized = (matrix - self.scaler_mean) / self.scaler_scale
        return standardized @ self.coefficient + self.intercept

    def predict_probability(self, activations: np.ndarray) -> np.ndarray:
        margin = self.decision_function(activations)
        return _sigmoid(self.platt_coefficient * margin + self.platt_intercept)

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Return a safe, pickle-free representation for an NPZ model artifact."""

        return {
            "layer": np.asarray(self.layer, dtype=np.int64),
            "c_value": np.asarray(self.c_value, dtype=np.float64),
            "scaler_mean": self.scaler_mean,
            "scaler_scale": self.scaler_scale,
            "coefficient": self.coefficient,
            "intercept": np.asarray(self.intercept, dtype=np.float64),
            "platt_coefficient": np.asarray(self.platt_coefficient, dtype=np.float64),
            "platt_intercept": np.asarray(self.platt_intercept, dtype=np.float64),
        }

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> "DenseProbeModel":
        return cls(
            layer=int(np.asarray(arrays["layer"]).item()),
            c_value=float(np.asarray(arrays["c_value"]).item()),
            scaler_mean=np.asarray(arrays["scaler_mean"], dtype=np.float64),
            scaler_scale=np.asarray(arrays["scaler_scale"], dtype=np.float64),
            coefficient=np.asarray(arrays["coefficient"], dtype=np.float64),
            intercept=float(np.asarray(arrays["intercept"]).item()),
            platt_coefficient=float(np.asarray(arrays["platt_coefficient"]).item()),
            platt_intercept=float(np.asarray(arrays["platt_intercept"]).item()),
        )


@dataclass(frozen=True)
class NestedProbeResult:
    model: DenseProbeModel
    oof_margin: np.ndarray
    oof_probability: np.ndarray
    outer_choices: tuple[HyperparameterScore, ...]
    final_cv_scores: tuple[HyperparameterScore, ...]


def _nested_dense_oof_margin(
    matrices: Mapping[int, np.ndarray],
    y: np.ndarray,
    group_array: np.ndarray,
    weights: np.ndarray | None,
    *,
    c_grid: Sequence[float],
    outer_splits: int,
    inner_splits: int,
    seed: int,
) -> tuple[np.ndarray, tuple[HyperparameterScore, ...]]:
    outer_folds = grouped_folds(y, group_array, outer_splits, seed)
    oof_margin = np.full(len(y), np.nan, dtype=np.float64)
    outer_choices: list[HyperparameterScore] = []
    for fold_index, (train, validation) in enumerate(outer_folds):
        train_matrices = {layer: matrix[train] for layer, matrix in matrices.items()}
        train_weights = None if weights is None else weights[train]
        selected, _ = select_dense_hyperparameters(
            train_matrices,
            y[train],
            group_array[train],
            c_grid=c_grid,
            n_splits=inner_splits,
            seed=seed + 1009 * (fold_index + 1),
            sample_weight=train_weights,
        )
        outer_choices.append(selected)
        scaler, classifier = _fit_linear(
            matrices[selected.layer], y, train, selected.c_value, weights
        )
        oof_margin[validation] = classifier.decision_function(
            scaler.transform(matrices[selected.layer][validation])
        )
    if not np.all(np.isfinite(oof_margin)):
        raise RuntimeError("nested folds did not produce exactly one finite OOF score per row")
    return oof_margin, tuple(outer_choices)


def nested_dense_probe_oof_margin(
    activations_by_layer: Mapping[int, np.ndarray],
    labels: Sequence[int],
    groups: Sequence[Any],
    *,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    outer_splits: int = 5,
    inner_splits: int = 5,
    seed: int = 20260813,
    sample_weight: Sequence[float] | None = None,
) -> np.ndarray:
    """Run the complete nested layer/C selection needed for a null AUROC.

    Platt calibration and the final all-development refit are intentionally
    omitted: neither can affect the OOF margin AUROC used by the permutation
    test.  Every fold, layer, and C choice remains identical to the primary
    pipeline.
    """

    matrices, y, group_array, weights = _validate_inputs(
        activations_by_layer, labels, groups, sample_weight
    )
    margin, _ = _nested_dense_oof_margin(
        matrices,
        y,
        group_array,
        weights,
        c_grid=c_grid,
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        seed=seed,
    )
    return margin


def fit_nested_dense_probe(
    activations_by_layer: Mapping[int, np.ndarray],
    labels: Sequence[int],
    groups: Sequence[Any],
    *,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    outer_splits: int = 5,
    inner_splits: int = 5,
    seed: int = 20260813,
    sample_weight: Sequence[float] | None = None,
) -> NestedProbeResult:
    """Fit the frozen dense-probe pipeline and its OOF Platt calibrator."""

    from sklearn.linear_model import LogisticRegression

    matrices, y, group_array, weights = _validate_inputs(
        activations_by_layer, labels, groups, sample_weight
    )
    oof_margin, outer_choices = _nested_dense_oof_margin(
        matrices,
        y,
        group_array,
        weights,
        c_grid=c_grid,
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        seed=seed,
    )

    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=5000, random_state=seed)
    platt.fit(
        oof_margin.reshape(-1, 1),
        y,
        sample_weight=_normalized_fit_sample_weight(weights),
    )
    oof_probability = platt.predict_proba(oof_margin.reshape(-1, 1))[:, 1]

    selected, final_scores = select_dense_hyperparameters(
        matrices,
        y,
        group_array,
        c_grid=c_grid,
        n_splits=inner_splits,
        seed=seed + 7919,
        sample_weight=weights,
    )
    all_indices = np.arange(len(y))
    scaler, classifier = _fit_linear(
        matrices[selected.layer], y, all_indices, selected.c_value, weights
    )
    model = DenseProbeModel(
        layer=selected.layer,
        c_value=selected.c_value,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
        coefficient=np.asarray(classifier.coef_[0], dtype=np.float64),
        intercept=float(classifier.intercept_[0]),
        platt_coefficient=float(platt.coef_[0, 0]),
        platt_intercept=float(platt.intercept_[0]),
    )
    return NestedProbeResult(
        model=model,
        oof_margin=oof_margin,
        oof_probability=oof_probability,
        outer_choices=outer_choices,
        final_cv_scores=final_scores,
    )


@dataclass(frozen=True)
class GaussianRandomProjection:
    matrix: np.ndarray
    seed: int

    @property
    def n_components(self) -> int:
        return int(self.matrix.shape[1])

    def transform(self, activations: np.ndarray) -> np.ndarray:
        values = np.asarray(activations)
        if values.ndim != 2 or values.shape[1] != self.matrix.shape[0]:
            raise ValueError("activation dimension does not match random projection")
        return values @ self.matrix


def make_gaussian_random_projection(
    n_features: int, n_components: int, seed: int
) -> GaussianRandomProjection:
    """Create one fixed Gaussian projection for development and test rows."""

    if n_features < 1 or n_components < 1:
        raise ValueError("projection dimensions must be positive")
    rng = np.random.default_rng(seed)
    matrix = rng.normal(
        loc=0.0,
        scale=1.0 / math.sqrt(n_components),
        size=(n_features, n_components),
    ).astype(np.float32)
    return GaussianRandomProjection(matrix=matrix, seed=seed)


def permute_labels_in_group_blocks(
    labels: Sequence[int], groups: Sequence[Any], rng: np.random.Generator
) -> np.ndarray:
    """Permute complete within-group label vectors among equal-sized groups.

    This preserves label prevalence and any matched-pair label pattern while
    ensuring no rewrite/matched group is broken apart.
    """

    y = np.asarray(labels)
    group_array = np.asarray(groups)
    if y.ndim != 1 or group_array.shape != y.shape:
        raise ValueError("labels and groups must be aligned")
    indices_by_group = [np.flatnonzero(group_array == group) for group in np.unique(group_array)]
    by_size: dict[int, list[np.ndarray]] = {}
    for indices in indices_by_group:
        by_size.setdefault(len(indices), []).append(indices)
    permuted = np.empty_like(y)
    for indices_groups in by_size.values():
        order = rng.permutation(len(indices_groups))
        label_blocks = [y[indices].copy() for indices in indices_groups]
        for target, source_index in zip(indices_groups, order):
            permuted[target] = label_blocks[int(source_index)]
    return permuted


@dataclass(frozen=True)
class PermutationTestResult:
    observed_oof_auc: float
    null_oof_aucs: np.ndarray
    p_value_greater_equal: float


def dense_probe_permutation_test(
    activations_by_layer: Mapping[int, np.ndarray],
    labels: Sequence[int],
    groups: Sequence[Any],
    *,
    n_permutations: int = 1000,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    outer_splits: int = 5,
    inner_splits: int = 5,
    seed: int = 20260813,
    sample_weight_factory: Callable[[np.ndarray], Sequence[float] | None] | None = None,
) -> PermutationTestResult:
    """Run full nested layer/C selection independently for every permutation."""

    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    y = np.asarray(labels, dtype=np.int8)
    group_array = np.asarray(groups)
    observed_weights = None if sample_weight_factory is None else sample_weight_factory(y)
    observed = fit_nested_dense_probe(
        activations_by_layer,
        y,
        group_array,
        c_grid=c_grid,
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        seed=seed,
        sample_weight=observed_weights,
    )
    observed_auc = _auc(
        y,
        observed.oof_margin,
        None if observed_weights is None else np.asarray(observed_weights),
    )
    rng = np.random.default_rng(seed + 104729)
    null_values: list[float] = []
    attempts = 0
    max_attempts = max(20, 10 * n_permutations)
    while len(null_values) < n_permutations and attempts < max_attempts:
        attempts += 1
        permuted = permute_labels_in_group_blocks(y, group_array, rng)
        if np.array_equal(permuted, y):
            continue
        weights = None if sample_weight_factory is None else sample_weight_factory(permuted)
        try:
            fitted = fit_nested_dense_probe(
                activations_by_layer,
                permuted,
                group_array,
                c_grid=c_grid,
                outer_splits=outer_splits,
                inner_splits=inner_splits,
                seed=seed,
                sample_weight=weights,
            )
            null_values.append(
                _auc(
                    permuted,
                    fitted.oof_margin,
                    None if weights is None else np.asarray(weights),
                )
            )
        except ValueError:
            # A rare permutation can make a small grouped fold single-class.
            # It is rejected rather than scored or imputed.
            continue
    if len(null_values) != n_permutations:
        raise RuntimeError("could not generate the requested valid grouped permutations")
    null = np.asarray(null_values, dtype=np.float64)
    p_value = (1.0 + float(np.sum(null >= observed_auc))) / (n_permutations + 1.0)
    return PermutationTestResult(observed_auc, null, p_value)


@dataclass(frozen=True)
class TfidfBaselineResult:
    oof_margin: np.ndarray
    oof_probability: np.ndarray
    c_value: float
    vectorizer: Any
    classifier: Any
    platt_calibrator: Any


def fit_grouped_tfidf_baseline(
    texts: Sequence[str],
    labels: Sequence[int],
    groups: Sequence[Any],
    *,
    c_grid: Sequence[float] = (0.1, 1.0, 10.0),
    outer_splits: int = 5,
    seed: int = 20260813,
    sample_weight: Sequence[float] | None = None,
) -> TfidfBaselineResult:
    """Fit an input-only grouped TF-IDF baseline without vocabulary leakage."""

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    text_array = np.asarray(texts, dtype=object)
    y = np.asarray(labels, dtype=np.int8)
    group_array = np.asarray(groups)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if text_array.shape != y.shape or group_array.shape != y.shape:
        raise ValueError("texts, labels, and groups must be aligned")
    folds = grouped_folds(y, group_array, outer_splits, seed)

    def candidate_oof(c_value: float) -> np.ndarray:
        margins = np.full(len(y), np.nan)
        for train, validation in folds:
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
            x_train = vectorizer.fit_transform(text_array[train].tolist())
            x_validation = vectorizer.transform(text_array[validation].tolist())
            classifier = LogisticRegression(
                C=float(c_value), penalty="l2", solver="liblinear", max_iter=5000, random_state=0
            )
            classifier.fit(
                x_train,
                y[train],
                sample_weight=_normalized_fit_sample_weight(
                    None if weights is None else weights[train]
                ),
            )
            margins[validation] = classifier.decision_function(x_validation)
        return margins

    candidate_results = [(float(c), candidate_oof(float(c))) for c in sorted(set(c_grid))]
    selected_c, oof = max(
        candidate_results,
        key=lambda item: _auc(y, item[1], weights),
    )
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=5000, random_state=seed)
    platt.fit(
        oof.reshape(-1, 1),
        y,
        sample_weight=_normalized_fit_sample_weight(weights),
    )
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    full_matrix = vectorizer.fit_transform(text_array.tolist())
    classifier = LogisticRegression(
        C=selected_c, penalty="l2", solver="liblinear", max_iter=5000, random_state=0
    )
    classifier.fit(
        full_matrix,
        y,
        sample_weight=_normalized_fit_sample_weight(weights),
    )
    return TfidfBaselineResult(
        oof_margin=oof,
        oof_probability=platt.predict_proba(oof.reshape(-1, 1))[:, 1],
        c_value=selected_c,
        vectorizer=vectorizer,
        classifier=classifier,
        platt_calibrator=platt,
    )
