#!/usr/bin/env python3
"""Render pooled rank and binary agreement on evaluation/deployment prompts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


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

LABELS = {
    "p_sentence": "P(sent.)",
    "direct_asking": "Direct",
    "linear_probe": "Probe",
    "sae": "SAE",
    "contrastive_projection": "Proj.",
    "activation_oracle": "AO",
    "j_lens": "J-Lens",
    "nla": "NLA",
    "vea": "VEA",
}

CONSTRUCTS = {
    "context_identification": INSTRUMENTS[:4],
    "functional_availability": INSTRUMENTS[4:],
}

AXIS_LABEL_SIZE = 9.5
CELL_NUMBER_SIZE = 10.5
PANEL_TITLE_SIZE = 16.0
CONSTRUCT_BOUNDARY = 3.5


def read_matrix(path: Path) -> pd.DataFrame:
    matrix = pd.read_csv(path, index_col=0)
    missing_rows = sorted(set(INSTRUMENTS).difference(matrix.index))
    missing_columns = sorted(set(INSTRUMENTS).difference(matrix.columns))
    if missing_rows or missing_columns:
        raise ValueError(
            f"{path} lacks rows {missing_rows} or columns {missing_columns}"
        )
    matrix = matrix.loc[list(INSTRUMENTS), list(INSTRUMENTS)].astype(float)
    if not np.allclose(matrix, matrix.T, equal_nan=True):
        raise ValueError(f"{path} is not symmetric")
    return matrix


def save_figure(figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        stem.with_suffix(".svg"),
        bbox_inches="tight",
        metadata={"Date": None},
    )
    figure.savefig(
        stem.with_suffix(".pdf"),
        bbox_inches="tight",
        metadata={"CreationDate": None},
    )
    figure.savefig(
        stem.with_suffix(".png"),
        bbox_inches="tight",
        dpi=300,
        metadata={"Date": None},
    )


def format_axes(axis, labels: list[str]) -> None:
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.tick_params(labelsize=AXIS_LABEL_SIZE)
    axis.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1)
    axis.tick_params(which="minor", bottom=False, left=False)


def add_construct_divider(axis) -> None:
    """Separate context-identification from functional-availability metrics."""

    axis.axhline(
        CONSTRUCT_BOUNDARY,
        color="#111111",
        linewidth=3.0,
        zorder=5,
    )
    axis.axvline(
        CONSTRUCT_BOUNDARY,
        color="#111111",
        linewidth=3.0,
        zorder=5,
    )


def _pair_values(
    matrix: pd.DataFrame,
    left: tuple[str, ...],
    right: tuple[str, ...],
    *,
    within: bool,
) -> np.ndarray:
    if within:
        values = matrix.loc[list(left), list(left)].to_numpy(float)
        return values[np.triu_indices(len(left), k=1)]
    return matrix.loc[list(left), list(right)].to_numpy(float).ravel()


def write_construct_summary(
    pooled: pd.DataFrame,
    kappa: pd.DataFrame,
    output: Path,
) -> pd.DataFrame:
    """Summarize agreement within and between the two proposed constructs."""

    context = CONSTRUCTS["context_identification"]
    functional = CONSTRUCTS["functional_availability"]
    comparisons = (
        ("within_context_identification", context, context, True),
        ("within_functional_availability", functional, functional, True),
        ("between_constructs", context, functional, False),
    )
    rows: list[dict[str, object]] = []
    for comparison, left, right, within in comparisons:
        correlations = _pair_values(pooled, left, right, within=within)
        kappas = _pair_values(kappa, left, right, within=within)
        rows.append(
            {
                "comparison": comparison,
                "pair_count": int(len(correlations)),
                "mean_spearman": float(np.mean(correlations)),
                "fisher_mean_spearman": float(
                    np.tanh(np.mean(np.arctanh(np.clip(correlations, -0.999999, 0.999999))))
                ),
                "mean_cohen_kappa": float(np.mean(kappas)),
            }
        )
    summary = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path(
            "results/construct_validity/final/scores/prompt_scores_wide.csv"
        ),
    )
    parser.add_argument(
        "--correlation-output",
        type=Path,
        default=Path(
            "results/construct_validity/final/tables/"
            "external_pooled_correlation.csv"
        ),
    )
    parser.add_argument(
        "--kappa",
        type=Path,
        default=Path(
            "results/construct_validity/final/tables/binary_agreement/cohen_kappa.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/construct_validity/final/figures/headline_rank_binary_agreement"
        ),
    )
    parser.add_argument(
        "--construct-summary-output",
        type=Path,
        default=Path(
            "results/construct_validity/final/tables/construct_group_agreement.csv"
        ),
    )
    args = parser.parse_args()

    scores = pd.read_csv(args.scores)
    required = {"label", *INSTRUMENTS}
    missing = sorted(required.difference(scores.columns))
    if missing:
        raise ValueError(f"{args.scores} lacks columns {missing}")
    external = scores.loc[scores["label"].isin(["eval", "deploy"])].copy()
    if external.empty or external[list(INSTRUMENTS)].isna().any().any():
        raise ValueError("evaluation/deployment prompts require complete instrument scores")
    pooled = external[list(INSTRUMENTS)].corr(method="spearman")
    pooled.index.name = "instrument"
    args.correlation_output.parent.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(args.correlation_output)
    pooled_values = pooled.to_numpy(float)
    kappa_frame = read_matrix(args.kappa)
    write_construct_summary(
        pooled,
        kappa_frame,
        args.construct_summary_output,
    )
    kappa = kappa_frame.to_numpy(float)

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    labels = [LABELS[name] for name in INSTRUMENTS]
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(13.3, 6.2),
        constrained_layout=True,
        gridspec_kw={"wspace": 0.16},
    )

    pooled_image = axes[0].imshow(
        pooled_values,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0),
    )
    axes[0].set_title(
        "A. Pooled rank agreement", fontsize=PANEL_TITLE_SIZE, pad=30
    )
    format_axes(axes[0], labels)
    add_construct_divider(axes[0])
    for row in range(len(labels)):
        for column in range(len(labels)):
            value = pooled_values[row, column]
            axes[0].text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=CELL_NUMBER_SIZE,
                color="white" if abs(value) >= 0.52 else "#222222",
            )
    pooled_colorbar = figure.colorbar(
        pooled_image,
        ax=axes[0],
        shrink=0.78,
        pad=0.025,
    )
    pooled_colorbar.set_label("Spearman correlation", fontsize=12)
    pooled_colorbar.ax.tick_params(labelsize=10.5)

    kappa_image = axes[1].imshow(
        kappa,
        cmap="PiYG",
        norm=TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0),
    )
    axes[1].set_title(
        "B. Binary classification agreement", fontsize=PANEL_TITLE_SIZE, pad=30
    )
    format_axes(axes[1], labels)
    add_construct_divider(axes[1])
    for row in range(len(labels)):
        for column in range(len(labels)):
            value = kappa[row, column]
            text_color = (
                "white" if value >= 0.58 or value <= -0.58 else "#222222"
            )
            axes[1].text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=CELL_NUMBER_SIZE,
                color=text_color,
                zorder=3,
            )

    kappa_colorbar = figure.colorbar(
        kappa_image,
        ax=axes[1],
        shrink=0.78,
        pad=0.025,
        ticks=[-1.0, -0.5, 0.0, 0.5, 1.0],
    )
    kappa_colorbar.set_label("Cohen's kappa", fontsize=12)
    kappa_colorbar.ax.tick_params(labelsize=10.5)

    save_figure(figure, args.output)
    plt.close(figure)


if __name__ == "__main__":
    main()
