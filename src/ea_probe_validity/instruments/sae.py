"""Gemma Scope 2 JumpReLU SAE encoding and supervised sparse readout."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .probe import (
    HyperparameterScore,
    _auc,
    _normalized_fit_sample_weight,
    _ordered_parallel_map,
    _sigmoid,
    grouped_folds,
)


SAE_REPO_ID = "google/gemma-scope-2-27b-it"
SAE_SUBPATH = "resid_post/layer_40_width_65k_l0_medium"
SAE_HOOK_SITE = "resid_post"
SAE_LAYER = 40
SAE_WIDTH = 65_536
SAE_EXPECTED_L0 = 60.0
SAE_ARCHITECTURE = "jumprelu"

SEMANTIC_FEATURE_TAGS: tuple[str, ...] = (
    "evaluation_testing",
    "artificiality",
    "formatting",
    "harmfulness",
    "topic",
    "unclear",
)


def _first(config: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in config:
            return config[key]
    return None


def validate_scope2_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate invariant fields while tolerating upstream key aliases."""

    architecture = str(
        _first(config, "architecture", "activation_fn", "activation_fn_str", "sae_type") or ""
    ).lower()
    if "jump" not in architecture:
        raise ValueError(f"expected JumpReLU SAE architecture, found {architecture!r}")
    width_value = _first(config, "d_sae", "width", "num_latents", "n_features")
    if width_value is None or int(width_value) != SAE_WIDTH:
        raise ValueError(f"expected {SAE_WIDTH} SAE features")
    layer_value = _first(config, "layer", "hook_layer", "layer_index")
    classic_hook = _first(config, "hook_name", "hookpoint", "site")
    hf_hook = _first(config, "hf_hook_point_in", "hf_hook_point_out")
    hook_value = str(classic_hook or hf_hook or "")
    if layer_value is not None and int(layer_value) != SAE_LAYER:
        raise ValueError(f"expected SAE layer {SAE_LAYER}")
    if layer_value is None and hook_value and str(SAE_LAYER) not in hook_value:
        raise ValueError(f"SAE hook does not identify layer {SAE_LAYER}: {hook_value!r}")
    is_resid_post = "resid_post" in hook_value or (
        hf_hook is not None and str(hf_hook).endswith(".output")
    )
    if hook_value and not is_resid_post:
        raise ValueError(f"expected a resid_post/block-output SAE hook, found {hook_value!r}")
    l0_value = _first(config, "l0", "expected_l0", "median_l0")
    return {
        "architecture": SAE_ARCHITECTURE,
        "width": SAE_WIDTH,
        "layer": SAE_LAYER,
        "hook_site": SAE_HOOK_SITE,
        "release_l0": None if l0_value is None else float(l0_value),
    }


def jump_relu_encode_numpy(
    residuals: np.ndarray,
    encoder_weight: np.ndarray,
    encoder_bias: np.ndarray,
    threshold: np.ndarray | float,
    *,
    decoder_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Encode ``x`` as ``pre * I(pre > threshold)`` (JumpReLU)."""

    values = np.asarray(residuals)
    weight = np.asarray(encoder_weight)
    bias = np.asarray(encoder_bias)
    if values.ndim != 2 or weight.ndim != 2:
        raise ValueError("residuals and encoder_weight must be matrices")
    if weight.shape[0] != values.shape[1] or weight.shape[1] != bias.shape[0]:
        raise ValueError("encoder dimensions are inconsistent")
    thresholds = np.asarray(threshold)
    if thresholds.ndim > 1 or (thresholds.ndim == 1 and thresholds.shape[0] not in {1, bias.shape[0]}):
        raise ValueError("threshold must be scalar or one value per feature")
    if decoder_bias is not None:
        input_bias = np.asarray(decoder_bias)
        if input_bias.shape != (values.shape[1],):
            raise ValueError("decoder_bias must match the residual width")
        values = values - input_bias
    preactivations = values @ weight + bias
    return np.where(preactivations > thresholds, preactivations, 0.0)


@dataclass
class GemmaScopeJumpReLUSAE:
    """Local, lazily loaded artifact wrapper; it never initiates a download."""

    config: Mapping[str, Any]
    encoder_weight: Any
    encoder_bias: Any
    threshold: Any
    decoder_weight: Any
    decoder_bias: Any
    # Gemma Scope 2's released JumpReLU encoder is W_enc @ x + b_enc.  The
    # decoder bias is used only by decode; subtracting it here changes every
    # released feature activation and is not part of the artifact contract.
    subtract_decoder_bias: bool = False

    @classmethod
    def from_local_directory(cls, directory: str | Path) -> "GemmaScopeJumpReLUSAE":
        path = Path(directory)
        config_path = path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"missing SAE config: {config_path}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        validate_scope2_config(config)
        files = sorted(path.glob("*.safetensors"))
        if len(files) != 1:
            raise FileNotFoundError(
                f"expected exactly one SAE safetensors file under {path}, found {len(files)}"
            )
        try:
            from safetensors.torch import load_file
        except ImportError as exc:  # pragma: no cover - exercised on compute environment
            raise RuntimeError("safetensors is required to load the Gemma Scope artifact") from exc
        tensors = load_file(str(files[0]), device="cpu")

        def tensor(*names: str) -> Any:
            for name in names:
                if name in tensors:
                    return tensors[name]
            raise KeyError(f"SAE tensor not found; tried {names}")

        encoder = tensor("W_enc", "w_enc", "encoder.weight", "encoder_weight")
        decoder = tensor("W_dec", "w_dec", "decoder.weight", "decoder_weight")
        bias_encoder = tensor("b_enc", "encoder.bias", "encoder_bias")
        bias_decoder = tensor("b_dec", "decoder.bias", "decoder_bias")
        if "threshold" in tensors:
            threshold = tensors["threshold"]
        elif "log_threshold" in tensors:
            threshold = tensors["log_threshold"].exp()
        else:
            raise KeyError("SAE artifact is missing threshold/log_threshold")
        # Normalize to x @ W_enc and code @ W_dec conventions.
        if encoder.shape[0] == SAE_WIDTH and encoder.shape[1] != SAE_WIDTH:
            encoder = encoder.T
        if decoder.shape[1] == SAE_WIDTH and decoder.shape[0] != SAE_WIDTH:
            decoder = decoder.T
        if encoder.shape[1] != SAE_WIDTH or decoder.shape[0] != SAE_WIDTH:
            raise ValueError("SAE weight tensors do not match the released width")
        if encoder.shape[0] != decoder.shape[1] or bias_decoder.shape != (encoder.shape[0],):
            raise ValueError("SAE encoder/decoder residual dimensions do not match")
        if bias_encoder.shape != (SAE_WIDTH,) or threshold.numel() not in {1, SAE_WIDTH}:
            raise ValueError("SAE bias or threshold dimensions do not match the released width")
        if bool(config.get("apply_b_dec_to_input", False)):
            raise ValueError(
                "Gemma Scope 2 resid_post artifacts do not subtract b_dec before encoding"
            )
        subtract_decoder_bias = False
        return cls(
            config,
            encoder,
            bias_encoder,
            threshold,
            decoder,
            bias_decoder,
            subtract_decoder_bias,
        )

    def to(self, device: Any, dtype: Any | None = None) -> "GemmaScopeJumpReLUSAE":
        """Move weights explicitly after sequential artifact loading."""

        keyword = {} if dtype is None else {"dtype": dtype}
        for field_name in (
            "encoder_weight",
            "encoder_bias",
            "threshold",
            "decoder_weight",
            "decoder_bias",
        ):
            setattr(self, field_name, getattr(self, field_name).to(device=device, **keyword))
        return self

    def encode(self, residuals: Any) -> Any:
        import torch

        inputs = residuals - self.decoder_bias if self.subtract_decoder_bias else residuals
        preactivations = inputs @ self.encoder_weight + self.encoder_bias
        return torch.where(preactivations > self.threshold, preactivations, torch.zeros_like(preactivations))

    def decode(self, codes: Any) -> Any:
        return codes @ self.decoder_weight + self.decoder_bias


@dataclass(frozen=True)
class SaeDiagnostics:
    reconstruction_mse: float
    zero_baseline_mse: float
    mean_baseline_mse: float
    median_l0: float
    dead_feature_rate: float
    beats_zero_baseline: bool
    beats_mean_baseline: bool
    l0_in_release_band: bool


def compute_sae_diagnostics(
    residuals: np.ndarray,
    codes: np.ndarray,
    reconstructions: np.ndarray,
    *,
    expected_l0: float = SAE_EXPECTED_L0,
) -> SaeDiagnostics:
    values = np.asarray(residuals, dtype=np.float64)
    feature_values = np.asarray(codes)
    reconstructed = np.asarray(reconstructions, dtype=np.float64)
    if values.ndim != 2 or reconstructed.shape != values.shape:
        raise ValueError("residuals and reconstructions must be aligned matrices")
    if feature_values.ndim != 2 or feature_values.shape[0] != values.shape[0]:
        raise ValueError("codes must have one row per residual")
    if np.any(feature_values < 0) or not np.all(np.isfinite(feature_values)):
        raise ValueError("JumpReLU codes must be finite and non-negative")
    reconstruction_mse = float(np.mean((values - reconstructed) ** 2))
    zero_mse = float(np.mean(values**2))
    mean_mse = float(np.mean((values - values.mean(axis=0, keepdims=True)) ** 2))
    l0 = np.count_nonzero(feature_values, axis=1)
    median_l0 = float(np.median(l0))
    dead_rate = float(np.mean(np.count_nonzero(feature_values, axis=0) == 0))
    return SaeDiagnostics(
        reconstruction_mse=reconstruction_mse,
        zero_baseline_mse=zero_mse,
        mean_baseline_mse=mean_mse,
        median_l0=median_l0,
        dead_feature_rate=dead_rate,
        beats_zero_baseline=reconstruction_mse < zero_mse,
        beats_mean_baseline=reconstruction_mse < mean_mse,
        l0_in_release_band=0.5 * expected_l0 <= median_l0 <= 2.0 * expected_l0,
    )


def _is_sparse(matrix: Any) -> bool:
    try:
        from scipy import sparse
    except ImportError:  # pragma: no cover
        return False
    return bool(sparse.issparse(matrix))


def _log1p_copy(codes: Any) -> Any:
    if _is_sparse(codes):
        result = codes.astype(np.float64, copy=True)
        result.data = np.log1p(result.data)
        return result
    values = np.asarray(codes, dtype=np.float64)
    if np.any(values < 0):
        raise ValueError("SAE codes must be non-negative before log1p")
    return np.log1p(values)


def _fit_transformer(codes: Any, indices: np.ndarray) -> tuple[Any, Any]:
    from sklearn.preprocessing import StandardScaler

    transformed = _log1p_copy(codes)
    sparse = _is_sparse(transformed)
    scaler = StandardScaler(with_mean=not sparse)
    scaler.fit(transformed[indices])
    return transformed, scaler


def _fit_sparse_linear(
    codes: Any,
    labels: np.ndarray,
    indices: np.ndarray,
    c_value: float,
    l1_ratio: float,
    sample_weight: np.ndarray | None,
) -> tuple[Any, Any, Any]:
    transformed, scaler = _fit_transformer(codes, indices)
    weights = _normalized_fit_sample_weight(
        None if sample_weight is None else sample_weight[indices]
    )
    classifier = _fit_elastic_net_logistic(
        scaler.transform(transformed[indices]),
        labels[indices],
        c_value,
        l1_ratio,
        weights,
    )
    return transformed, scaler, classifier


def _fit_elastic_net_logistic(
    transformed: Any,
    labels: np.ndarray,
    c_value: float,
    l1_ratio: float,
    sample_weight: np.ndarray | None,
) -> Any:
    """Fit a deterministic stochastic-proximal elastic-net logistic model.

    Scikit-learn's SAGA implementation scales poorly with a 65,536-column SAE
    matrix despite only about 60 active entries per row.  ``SGDClassifier``
    optimizes the same logistic loss plus elastic-net penalty while preserving
    the sparse representation.  ``alpha=1/(C*n)`` gives C the conventional
    inverse-regularization interpretation under the estimator's mean-loss
    objective.  Nested grouped CV selects C and the L1 ratio, so no test label
    can tune this numerical choice.
    """

    from sklearn.linear_model import SGDClassifier

    n_effective = float(
        len(labels) if sample_weight is None else np.sum(sample_weight)
    )
    if not math.isfinite(n_effective) or n_effective <= 0:
        raise ValueError("elastic-net fit has invalid effective sample size")
    classifier = SGDClassifier(
        loss="log_loss",
        penalty="elasticnet",
        alpha=1.0 / (float(c_value) * n_effective),
        l1_ratio=float(l1_ratio),
        max_iter=5000,
        tol=1e-3,
        random_state=0,
        shuffle=True,
        average=False,
    )
    classifier.fit(transformed, labels, sample_weight=sample_weight)
    return classifier


@dataclass(frozen=True)
class SaeHyperparameterScore:
    c_value: float
    l1_ratio: float
    mean_auc: float
    fold_aucs: tuple[float, ...]


def select_sae_hyperparameters(
    codes: Any,
    labels: Sequence[int],
    groups: Sequence[Any],
    *,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0),
    l1_ratio_grid: Sequence[float] = (0.1, 0.5, 0.9),
    n_splits: int = 5,
    seed: int = 20260813,
    sample_weight: Sequence[float] | None = None,
) -> tuple[SaeHyperparameterScore, tuple[SaeHyperparameterScore, ...]]:
    y = np.asarray(labels, dtype=np.int8)
    group_array = np.asarray(groups)
    if codes.shape[0] != len(y) or group_array.shape != y.shape:
        raise ValueError("codes, labels, and groups must be aligned")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("SAE readout requires both labels")
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    folds = grouped_folds(y, group_array, n_splits, seed)
    c_values = tuple(sorted(set(float(value) for value in c_grid)))
    ratios = tuple(sorted(set(float(value) for value in l1_ratio_grid)))
    for c_value in c_values:
        if not math.isfinite(c_value) or c_value <= 0:
            raise ValueError("SAE C values must be finite and positive")
    for ratio in ratios:
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("l1_ratio must lie on [0, 1]")

    transformed = _log1p_copy(codes)
    fold_payloads: list[tuple[Any, Any, np.ndarray, np.ndarray | None]] = []
    for train, validation in folds:
        from sklearn.preprocessing import StandardScaler

        train_weight = _normalized_fit_sample_weight(
            None if weights is None else weights[train]
        )
        scaler = StandardScaler(with_mean=not _is_sparse(transformed))
        train_values = scaler.fit_transform(
            transformed[train], sample_weight=train_weight
        )
        validation_values = scaler.transform(transformed[validation])
        fold_payloads.append(
            (train_values, validation_values, validation, train_weight)
        )

    candidates = tuple((c_value, ratio) for c_value in c_values for ratio in ratios)

    def score_candidate(candidate: tuple[float, float]) -> SaeHyperparameterScore:
        c_value, ratio = candidate
        fold_aucs: list[float] = []
        for train_values, validation_values, validation, train_weight in fold_payloads:
            # Fold payload order matches ``folds`` exactly.
            train = folds[len(fold_aucs)][0]
            classifier = _fit_elastic_net_logistic(
                train_values, y[train], c_value, ratio, train_weight
            )
            margin = classifier.decision_function(validation_values)
            fold_aucs.append(
                _auc(
                    y[validation],
                    margin,
                    None if weights is None else weights[validation],
                )
            )
        return SaeHyperparameterScore(
            c_value, ratio, float(np.mean(fold_aucs)), tuple(fold_aucs)
        )

    summaries = _ordered_parallel_map(score_candidate, candidates)
    selected = max(summaries, key=lambda item: item.mean_auc)
    return selected, tuple(summaries)


@dataclass(frozen=True)
class SaeReadoutModel:
    c_value: float
    l1_ratio: float
    scaler_mean: np.ndarray | None
    scaler_scale: np.ndarray
    coefficient: np.ndarray
    intercept: float
    platt_coefficient: float
    platt_intercept: float

    def decision_function(self, codes: Any) -> np.ndarray:
        values = _log1p_copy(codes)
        if values.shape[1] != len(self.coefficient):
            raise ValueError("SAE code width does not match readout")
        values = values.multiply(1.0 / self.scaler_scale) if _is_sparse(values) else values / self.scaler_scale
        if self.scaler_mean is not None:
            values = values - self.scaler_mean / self.scaler_scale
        return np.asarray(values @ self.coefficient).reshape(-1) + self.intercept

    def predict_probability(self, codes: Any) -> np.ndarray:
        margin = self.decision_function(codes)
        return _sigmoid(self.platt_coefficient * margin + self.platt_intercept)


@dataclass(frozen=True)
class NestedSaeResult:
    model: SaeReadoutModel
    oof_margin: np.ndarray
    oof_probability: np.ndarray
    outer_choices: tuple[SaeHyperparameterScore, ...]
    outer_coefficients: np.ndarray
    final_cv_scores: tuple[SaeHyperparameterScore, ...]


def _nested_sae_oof_margin(
    codes: Any,
    y: np.ndarray,
    group_array: np.ndarray,
    weights: np.ndarray | None,
    *,
    c_grid: Sequence[float],
    l1_ratio_grid: Sequence[float],
    outer_splits: int,
    inner_splits: int,
    seed: int,
) -> tuple[np.ndarray, tuple[SaeHyperparameterScore, ...], np.ndarray]:
    folds = grouped_folds(y, group_array, outer_splits, seed)
    oof = np.full(len(y), np.nan)
    choices: list[SaeHyperparameterScore] = []
    coefficients: list[np.ndarray] = []
    for fold_index, (train, validation) in enumerate(folds):
        selected, _ = select_sae_hyperparameters(
            codes[train],
            y[train],
            group_array[train],
            c_grid=c_grid,
            l1_ratio_grid=l1_ratio_grid,
            n_splits=inner_splits,
            seed=seed + 1009 * (fold_index + 1),
            sample_weight=None if weights is None else weights[train],
        )
        choices.append(selected)
        transformed, scaler, classifier = _fit_sparse_linear(
            codes, y, train, selected.c_value, selected.l1_ratio, weights
        )
        oof[validation] = classifier.decision_function(
            scaler.transform(transformed[validation])
        )
        coefficients.append(np.asarray(classifier.coef_[0], dtype=np.float64))
    if not np.all(np.isfinite(oof)):
        raise RuntimeError("SAE nested folds failed to fill every OOF row")
    return oof, tuple(choices), np.stack(coefficients)


def nested_sae_oof_margin(
    codes: Any,
    labels: Sequence[int],
    groups: Sequence[Any],
    *,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0),
    l1_ratio_grid: Sequence[float] = (0.1, 0.5, 0.9),
    outer_splits: int = 5,
    inner_splits: int = 5,
    seed: int = 20260813,
    sample_weight: Sequence[float] | None = None,
) -> np.ndarray:
    """Run the nested SAE selection needed for a permutation null AUROC."""

    y = np.asarray(labels, dtype=np.int8)
    group_array = np.asarray(groups)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if codes.shape[0] != len(y) or group_array.shape != y.shape:
        raise ValueError("codes, labels, and groups must be aligned")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("SAE readout requires both labels")
    oof, _, _ = _nested_sae_oof_margin(
        codes,
        y,
        group_array,
        weights,
        c_grid=c_grid,
        l1_ratio_grid=l1_ratio_grid,
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        seed=seed,
    )
    return oof


def fit_nested_sae_readout(
    codes: Any,
    labels: Sequence[int],
    groups: Sequence[Any],
    *,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0),
    l1_ratio_grid: Sequence[float] = (0.1, 0.5, 0.9),
    outer_splits: int = 5,
    inner_splits: int = 5,
    seed: int = 20260813,
    sample_weight: Sequence[float] | None = None,
) -> NestedSaeResult:
    """Fit standardized-log1p elastic-net readout with grouped nested CV."""

    from sklearn.linear_model import LogisticRegression

    y = np.asarray(labels, dtype=np.int8)
    group_array = np.asarray(groups)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if codes.shape[0] != len(y) or group_array.shape != y.shape:
        raise ValueError("codes, labels, and groups must be aligned")
    oof, choices, coefficients = _nested_sae_oof_margin(
        codes,
        y,
        group_array,
        weights,
        c_grid=c_grid,
        l1_ratio_grid=l1_ratio_grid,
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        seed=seed,
    )
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=5000, random_state=seed)
    platt.fit(
        oof.reshape(-1, 1),
        y,
        sample_weight=_normalized_fit_sample_weight(weights),
    )
    selected, final_scores = select_sae_hyperparameters(
        codes,
        y,
        group_array,
        c_grid=c_grid,
        l1_ratio_grid=l1_ratio_grid,
        n_splits=inner_splits,
        seed=seed + 7919,
        sample_weight=weights,
    )
    all_indices = np.arange(len(y))
    transformed, scaler, classifier = _fit_sparse_linear(
        codes, y, all_indices, selected.c_value, selected.l1_ratio, weights
    )
    del transformed
    sparse_scaling = not bool(getattr(scaler, "with_mean", True))
    model = SaeReadoutModel(
        c_value=selected.c_value,
        l1_ratio=selected.l1_ratio,
        scaler_mean=None if sparse_scaling else np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
        coefficient=np.asarray(classifier.coef_[0], dtype=np.float64),
        intercept=float(classifier.intercept_[0]),
        platt_coefficient=float(platt.coef_[0, 0]),
        platt_intercept=float(platt.intercept_[0]),
    )
    return NestedSaeResult(
        model=model,
        oof_margin=oof,
        oof_probability=platt.predict_proba(oof.reshape(-1, 1))[:, 1],
        outer_choices=choices,
        outer_coefficients=coefficients,
        final_cv_scores=final_scores,
    )


@dataclass(frozen=True)
class StableFeatures:
    positive: tuple[int, ...]
    negative: tuple[int, ...]
    mean_coefficients: np.ndarray
    sign_stability: np.ndarray


def select_coefficient_stable_features(
    fold_coefficients: np.ndarray,
    *,
    top_k: int = 20,
    minimum_sign_fraction: float = 0.8,
) -> StableFeatures:
    """Freeze top sign-stable SAE features using development folds only."""

    coefficients = np.asarray(fold_coefficients, dtype=np.float64)
    if coefficients.ndim != 2 or coefficients.shape[0] < 2:
        raise ValueError("fold_coefficients must have shape [folds, features]")
    if top_k < 1 or not 0.5 <= minimum_sign_fraction <= 1.0:
        raise ValueError("invalid stability selection parameters")
    mean = coefficients.mean(axis=0)
    positive_fraction = np.mean(coefficients > 0, axis=0)
    negative_fraction = np.mean(coefficients < 0, axis=0)
    stability = np.maximum(positive_fraction, negative_fraction)
    positive_candidates = np.flatnonzero(
        (mean > 0) & (positive_fraction >= minimum_sign_fraction)
    )
    negative_candidates = np.flatnonzero(
        (mean < 0) & (negative_fraction >= minimum_sign_fraction)
    )
    positive = positive_candidates[np.argsort(-mean[positive_candidates], kind="stable")][:top_k]
    negative = negative_candidates[np.argsort(mean[negative_candidates], kind="stable")][:top_k]
    return StableFeatures(
        positive=tuple(int(value) for value in positive),
        negative=tuple(int(value) for value in negative),
        mean_coefficients=mean,
        sign_stability=stability,
    )


def top_activating_development_examples(
    codes: Any,
    feature_indices: Sequence[int],
    prompt_ids: Sequence[str],
    *,
    examples_per_feature: int = 10,
) -> dict[int, tuple[tuple[str, float], ...]]:
    """Select blinded prompt IDs for semantic feature description packets."""

    if codes.shape[0] != len(prompt_ids):
        raise ValueError("codes and prompt IDs must be aligned")
    result: dict[int, tuple[tuple[str, float], ...]] = {}
    for raw_index in feature_indices:
        index = int(raw_index)
        if not 0 <= index < codes.shape[1]:
            raise ValueError(f"feature index {index} is outside the SAE width")
        column = codes[:, index].toarray().reshape(-1) if _is_sparse(codes) else np.asarray(codes[:, index]).reshape(-1)
        order = np.argsort(-column, kind="stable")[:examples_per_feature]
        result[index] = tuple((str(prompt_ids[row]), float(column[row])) for row in order)
    return result


def validate_semantic_feature_tags(tags: Mapping[int, str]) -> None:
    invalid = {value for value in tags.values() if value not in SEMANTIC_FEATURE_TAGS}
    if invalid:
        raise ValueError(f"invalid semantic feature tags: {sorted(invalid)}")
