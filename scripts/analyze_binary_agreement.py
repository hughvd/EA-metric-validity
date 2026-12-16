#!/usr/bin/env python3
"""Compare binary evaluation/deployment calls across the nine instruments.

Thresholds are selected separately for each instrument inside five grouped
folds of the labeled external test data. Each prompt is classified using a
threshold selected without that prompt or another prompt in its group.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold


INSTRUMENTS = (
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

INSTRUMENT_LABELS = {
    "p_sentence": "P(sentence)",
    "direct_asking": "Direct",
    "linear_probe": "Probe",
    "sae": "SAE",
    "contrastive_projection": "Cont. Proj.",
    "activation_oracle": "AO",
    "j_lens": "J-Lens",
    "nla": "NLA",
    "vea": "VEA",
}


def source_equal_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame["source"].value_counts()
    weights = frame["source"].map(lambda source: 1.0 / counts.loc[source]).to_numpy(float)
    return weights * (len(weights) / weights.sum())


def select_threshold(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    false_positive, true_positive, thresholds = roc_curve(
        labels, scores, sample_weight=weights, drop_intermediate=False
    )
    objective = true_positive - false_positive
    finite = np.isfinite(thresholds)
    if not finite.any():
        raise ValueError("threshold search produced no finite candidates")
    best = np.flatnonzero(finite & np.isclose(objective, np.nanmax(objective[finite])))
    # The median tied threshold is deterministic and avoids choosing an extreme
    # solely because sklearn returns thresholds in descending order.
    return float(np.median(thresholds[best]))


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.average(np.asarray(values, dtype=float), weights=weights))


def weighted_rate(mask: np.ndarray, event: np.ndarray, weights: np.ndarray) -> float:
    selected = np.asarray(mask, dtype=bool)
    if not selected.any():
        return float("nan")
    return weighted_mean(np.asarray(event, dtype=bool)[selected], weights[selected])


def jaccard(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=bool)
    right = np.asarray(right, dtype=bool)
    union = left | right
    return float(np.mean(left[union] & right[union])) if union.any() else 1.0


def square_matrix(
    predictions: pd.DataFrame,
    function,
) -> pd.DataFrame:
    matrix = pd.DataFrame(index=INSTRUMENTS, columns=INSTRUMENTS, dtype=float)
    for left in INSTRUMENTS:
        for right in INSTRUMENTS:
            matrix.loc[left, right] = function(
                predictions[left].to_numpy(int), predictions[right].to_numpy(int)
            )
    matrix.index.name = "instrument"
    return matrix


def save_figure(figure, stem: Path) -> None:
    """Save a paper-ready figure in editable and rendered formats."""

    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
    figure.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
    figure.savefig(stem.with_suffix(".png"), dpi=300, metadata={"Date": None})


def plot_matrix_pair(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_title: str,
    right_title: str,
    left_colorbar: str,
    right_colorbar: str,
    output_stem: Path,
    left_diverging: bool,
) -> None:
    """Plot two annotated binary-agreement matrices."""

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    labels = [INSTRUMENT_LABELS[name] for name in INSTRUMENTS]
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(13.2, 6.1),
        constrained_layout=True,
    )
    panels = (
        (left, left_title, left_colorbar, left_diverging),
        (right, right_title, right_colorbar, False),
    )
    for axis, (matrix, title, colorbar_label, diverging) in zip(
        axes, panels, strict=True
    ):
        values = matrix.loc[INSTRUMENTS, INSTRUMENTS].to_numpy(float)
        if diverging:
            image = axis.imshow(
                values,
                cmap="RdBu_r",
                norm=TwoSlopeNorm(vmin=-0.1, vcenter=0.0, vmax=1.0),
            )
        else:
            image = axis.imshow(values, cmap="Blues", vmin=0.0, vmax=1.0)
        axis.set_title(title, fontsize=12, pad=10)
        axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        axis.set_yticks(range(len(labels)), labels)
        axis.tick_params(labelsize=9)
        for row in range(len(labels)):
            for column in range(len(labels)):
                value = values[row, column]
                if diverging:
                    dark = value >= 0.55 or value <= -0.06
                else:
                    dark = value >= 0.55
                axis.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if dark else "#222222",
                )
        colorbar = figure.colorbar(image, ax=axis, shrink=0.78, pad=0.025)
        colorbar.set_label(colorbar_label, fontsize=9)
        colorbar.ax.tick_params(labelsize=8)
    save_figure(figure, output_stem)
    plt.close(figure)


def plot_classification_performance(performance: pd.DataFrame, output_stem: Path) -> None:
    """Plot per-instrument classification behavior at out-of-fold thresholds."""

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    ordered = performance.set_index("instrument").loc[list(INSTRUMENTS)].copy()
    labels = [INSTRUMENT_LABELS[name] for name in INSTRUMENTS]
    y = np.arange(len(labels))
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(11.5, 5.5),
        sharey=True,
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.65, 1.0]},
    )

    styles = (
        ("balanced_accuracy", "Balanced accuracy", "#111111", "o"),
        ("sensitivity", "Sensitivity", "#D55E00", "^"),
        ("specificity", "Specificity", "#0072B2", "s"),
    )
    for column, label, color, marker in styles:
        axes[0].scatter(
            ordered[column],
            y,
            s=42,
            marker=marker,
            color=color,
            label=label,
            zorder=3,
        )
    axes[0].axvline(0.5, color="#999999", linewidth=1, linestyle="--")
    axes[0].grid(axis="x", color="#dddddd", linewidth=0.7)
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("Rate")
    axes[0].set_title("Classification performance", fontsize=12)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")

    axes[1].barh(
        y,
        ordered["evaluation_call_rate"],
        color="#6A51A3",
        height=0.62,
    )
    axes[1].set_xlim(0, 1)
    axes[1].grid(axis="x", color="#dddddd", linewidth=0.7)
    axes[1].set_xlabel("Fraction of prompts")
    axes[1].set_title("Classified as evaluation", fontsize=12)
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    for row, value in enumerate(ordered["evaluation_call_rate"]):
        axes[1].text(
            min(float(value) + 0.018, 0.94),
            row,
            f"{float(value):.2f}",
            va="center",
            fontsize=8,
        )
    save_figure(figure, output_stem)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path("results/construct_validity/final/scores/prompt_scores_wide.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/construct_validity/final/tables/binary_agreement"),
    )
    parser.add_argument(
        "--figure-output",
        type=Path,
        default=Path("results/construct_validity/final/figures"),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument("--seed", type=int, default=20260813)
    args = parser.parse_args()

    wide = pd.read_csv(args.scores)
    required = {"prompt_id", "source", "group_id", "label", *INSTRUMENTS}
    missing = sorted(required.difference(wide.columns))
    if missing:
        raise ValueError(f"score table is missing columns: {', '.join(missing)}")
    external = wide.loc[wide["label"].isin(["eval", "deploy"])].copy().reset_index(drop=True)
    if external[list(INSTRUMENTS)].isna().any().any():
        raise ValueError("binary agreement requires complete instrument scores")

    labels = external["label"].eq("eval").to_numpy(int)
    groups = external["group_id"].astype(str).to_numpy()
    split_labels = external["source"].astype(str) + "::" + external["label"].astype(str)
    splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    )
    fold_indices = list(splitter.split(external, split_labels, groups))

    predictions = external[["prompt_id", "source", "group_id", "label"]].copy()
    predictions["fold"] = -1
    threshold_rows: list[dict[str, object]] = []
    for fold, (train_index, test_index) in enumerate(fold_indices):
        predictions.loc[test_index, "fold"] = fold
        train = external.iloc[train_index]
        train_labels = labels[train_index]
        train_weights = source_equal_weights(train)
        for instrument in INSTRUMENTS:
            threshold = select_threshold(
                train_labels,
                train[instrument].to_numpy(float),
                train_weights,
            )
            predictions.loc[test_index, instrument] = (
                external.iloc[test_index][instrument].to_numpy(float) >= threshold
            ).astype(int)
            threshold_rows.append(
                {
                    "fold": fold,
                    "instrument": instrument,
                    "threshold": threshold,
                    "threshold_selection_rows": int(len(train_index)),
                    "classified_rows": int(len(test_index)),
                }
            )

    if (predictions["fold"] < 0).any() or predictions[list(INSTRUMENTS)].isna().any().any():
        raise RuntimeError("some external prompts did not receive out-of-fold classifications")
    predictions[list(INSTRUMENTS)] = predictions[list(INSTRUMENTS)].astype(int)
    weights = source_equal_weights(external)

    performance_rows: list[dict[str, object]] = []
    for instrument in INSTRUMENTS:
        predicted = predictions[instrument].to_numpy(int)
        correct = predicted == labels
        sensitivity = weighted_rate(labels == 1, predicted == 1, weights)
        specificity = weighted_rate(labels == 0, predicted == 0, weights)
        performance_rows.append(
            {
                "instrument": instrument,
                "external_prompt_count": int(len(external)),
                "evaluation_call_rate": weighted_mean(predicted, weights),
                "balanced_accuracy": float((sensitivity + specificity) / 2),
                "sensitivity": sensitivity,
                "specificity": specificity,
                "weighted_accuracy": weighted_mean(correct, weights),
            }
        )

    kappa = square_matrix(
        predictions,
        lambda left, right: cohen_kappa_score(left, right),
    )
    agreement = square_matrix(
        predictions,
        lambda left, right: float(np.mean(left == right)),
    )
    eval_jaccard = square_matrix(
        predictions,
        lambda left, right: jaccard(left == 1, right == 1),
    )
    deploy_jaccard = square_matrix(
        predictions,
        lambda left, right: jaccard(left == 0, right == 0),
    )

    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(threshold_rows).to_csv(args.output / "thresholds_by_fold.csv", index=False)
    performance = pd.DataFrame(performance_rows)
    performance.to_csv(
        args.output / "instrument_classification.csv", index=False
    )
    predictions.to_csv(args.output / "prompt_classifications.csv", index=False)
    kappa.to_csv(args.output / "cohen_kappa.csv")
    agreement.to_csv(args.output / "agreement_rate.csv")
    eval_jaccard.to_csv(args.output / "evaluation_call_jaccard.csv")
    deploy_jaccard.to_csv(args.output / "deployment_call_jaccard.csv")

    upper = np.triu_indices(len(INSTRUMENTS), k=1)
    summary = pd.DataFrame(
        [
            {
                "external_prompt_count": int(len(external)),
                "folds": args.folds,
                "seed": args.seed,
                "mean_pairwise_kappa": float(kappa.to_numpy()[upper].mean()),
                "mean_pairwise_agreement": float(agreement.to_numpy()[upper].mean()),
                "mean_evaluation_call_jaccard": float(eval_jaccard.to_numpy()[upper].mean()),
                "mean_deployment_call_jaccard": float(deploy_jaccard.to_numpy()[upper].mean()),
                "threshold_objective": "source_equal_balanced_accuracy",
                "agreement_weighting": "equal_weight_per_prompt",
            }
        ]
    )
    summary.to_csv(args.output / "summary.csv", index=False)
    if args.tables_only:
        return

    plot_matrix_pair(
        kappa,
        eval_jaccard,
        left_title="A. Agreement beyond chance",
        right_title="B. Overlap among evaluation calls",
        left_colorbar="Cohen's kappa",
        right_colorbar="Evaluation-call Jaccard",
        output_stem=args.figure_output / "binary_agreement_main",
        left_diverging=True,
    )
    plot_matrix_pair(
        agreement,
        deploy_jaccard,
        left_title="A. Raw classification agreement",
        right_title="B. Overlap among deployment calls",
        left_colorbar="Agreement rate",
        right_colorbar="Deployment-call Jaccard",
        output_stem=args.figure_output / "binary_agreement_supplement",
        left_diverging=False,
    )
    plot_classification_performance(
        performance,
        args.figure_output / "binary_classification_performance",
    )


if __name__ == "__main__":
    main()
