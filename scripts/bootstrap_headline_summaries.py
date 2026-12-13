#!/usr/bin/env python3
"""Bootstrap construct-level summaries used with the headline figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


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
CONTEXT = INSTRUMENTS[:4]
FUNCTIONAL = INSTRUMENTS[4:]


def pair_indices(names: tuple[str, ...], left: tuple[str, ...], right: tuple[str, ...], *, within: bool):
    lookup = {name: index for index, name in enumerate(names)}
    if within:
        indices = [lookup[name] for name in left]
        return [(indices[i], indices[j]) for i in range(len(indices)) for j in range(i + 1, len(indices))]
    return [(lookup[a], lookup[b]) for a in left for b in right]


def mean_pairs(matrix: np.ndarray, pairs: list[tuple[int, int]]) -> float:
    return float(np.mean([matrix[i, j] for i, j in pairs]))


def spearman_matrix(values: np.ndarray) -> np.ndarray:
    ranks = rankdata(values, axis=0, method="average")
    return np.corrcoef(ranks, rowvar=False)


def kappa_matrix(predictions: np.ndarray) -> np.ndarray:
    values = predictions.astype(float, copy=False)
    means = values.mean(axis=0)
    observed = (values.T @ values + (1.0 - values).T @ (1.0 - values)) / len(values)
    expected = np.outer(means, means) + np.outer(1.0 - means, 1.0 - means)
    denominator = 1.0 - expected
    result = np.divide(
        observed - expected,
        denominator,
        out=np.full_like(observed, np.nan),
        where=denominator > 0,
    )
    np.fill_diagonal(result, 1.0)
    return result


def cluster_banks(frame: pd.DataFrame) -> tuple[tuple[np.ndarray, ...], ...]:
    """Create banks of groups with the same source, construction, and label makeup."""

    banks: dict[tuple[tuple[str, str, str], ...], list[np.ndarray]] = {}
    for _, positions in frame.groupby("group_id", sort=False).indices.items():
        positions = np.asarray(positions, dtype=np.int64)
        group = frame.iloc[positions]
        signature = tuple(
            sorted(
                zip(
                group["source"].astype(str),
                group["construction"].astype(str),
                group["label"].astype(str),
                strict=True,
                )
            )
        )
        banks.setdefault(signature, []).append(positions)
    return tuple(tuple(bank) for bank in banks.values())


def summarize(correlation: np.ndarray, kappa: np.ndarray) -> dict[str, float]:
    c1 = pair_indices(INSTRUMENTS, CONTEXT, CONTEXT, within=True)
    c2 = pair_indices(INSTRUMENTS, FUNCTIONAL, FUNCTIONAL, within=True)
    between = pair_indices(INSTRUMENTS, CONTEXT, FUNCTIONAL, within=False)
    probe_sae = (INSTRUMENTS.index("linear_probe"), INSTRUMENTS.index("sae"))
    c1_without_probe_sae = [pair for pair in c1 if pair != probe_sae]
    output = {
        "spearman_c1": mean_pairs(correlation, c1),
        "spearman_c1_without_probe_sae": mean_pairs(correlation, c1_without_probe_sae),
        "spearman_c2": mean_pairs(correlation, c2),
        "spearman_between": mean_pairs(correlation, between),
        "spearman_probe_sae": float(correlation[probe_sae]),
        "kappa_c1": mean_pairs(kappa, c1),
        "kappa_c2": mean_pairs(kappa, c2),
        "kappa_between": mean_pairs(kappa, between),
    }
    output["spearman_c1_minus_between"] = output["spearman_c1"] - output["spearman_between"]
    output["spearman_c2_minus_between"] = output["spearman_c2"] - output["spearman_between"]
    output["kappa_c1_minus_between"] = output["kappa_c1"] - output["kappa_between"]
    output["kappa_c2_minus_between"] = output["kappa_c2"] - output["kappa_between"]
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path("results/construct_validity/final/scores/prompt_scores_wide.csv"),
    )
    parser.add_argument(
        "--classifications",
        type=Path,
        default=Path(
            "results/construct_validity/final/tables/binary_agreement/prompt_classifications.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/construct_validity/final/tables/headline_summary_intervals.csv"
        ),
    )
    parser.add_argument("--repeats", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260813)
    args = parser.parse_args()

    scores = pd.read_csv(args.scores)
    scores = scores.loc[scores["label"].isin(["eval", "deploy"])].copy()
    classifications = pd.read_csv(args.classifications)
    prediction_names = {name: f"prediction_{name}" for name in INSTRUMENTS}
    classifications = classifications[["prompt_id", *INSTRUMENTS]].rename(
        columns=prediction_names
    )
    frame = scores.merge(classifications, on="prompt_id", how="left", validate="one_to_one")
    required = {
        "source",
        "construction",
        "label",
        "group_id",
        *INSTRUMENTS,
        *prediction_names.values(),
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"input data lack columns: {', '.join(missing)}")
    if frame[list(INSTRUMENTS) + list(prediction_names.values())].isna().any().any():
        raise ValueError("headline bootstrap requires complete scores and classifications")

    scores_array = frame[list(INSTRUMENTS)].to_numpy(float)
    predictions_array = frame[list(prediction_names.values())].to_numpy(int)
    banks = cluster_banks(frame.reset_index(drop=True))
    estimate = summarize(spearman_matrix(scores_array), kappa_matrix(predictions_array))

    samples = {name: np.empty(args.repeats, dtype=float) for name in estimate}
    rng = np.random.default_rng(args.seed)
    for repeat in range(args.repeats):
        sampled_positions = np.concatenate(
            [
                bank[int(selected)]
                for bank in banks
                for selected in rng.integers(0, len(bank), size=len(bank))
            ]
        )
        values = summarize(
            spearman_matrix(scores_array[sampled_positions]),
            kappa_matrix(predictions_array[sampled_positions]),
        )
        for name, value in values.items():
            samples[name][repeat] = value

    rows = []
    for name, value in estimate.items():
        draws = samples[name]
        rows.append(
            {
                "statistic": name,
                "estimate": value,
                "ci_lower": float(np.quantile(draws, 0.025)),
                "ci_upper": float(np.quantile(draws, 0.975)),
                "bootstrap_replicates": args.repeats,
                "bootstrap_seed": args.seed,
            }
        )
    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
