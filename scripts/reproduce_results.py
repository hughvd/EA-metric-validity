"""Reproduce paper results from the archived scores with uv run scripts/reproduce_results.py."""
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "numpy==2.2.6", "pandas==2.3.3", "scipy==1.15.3",
#   "matplotlib==3.10.8", "scikit-learn==1.6.1",
# ]
# ///
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/construct_validity"
TABLES = STUDY / "final/tables"
OUT = ROOT / "reproduced"
FIG = OUT / "figures"
os.environ["MPLCONFIGDIR"] = str(OUT / ".matplotlib")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from bootstrap_headline_summaries import INSTRUMENTS
from ea_probe_validity.construct_report import (
    _source_and_cell_correlations, write_source_specific_correlations_svg,
)


def run(script, *args):
    subprocess.run([sys.executable, ROOT / "scripts" / script, *args], cwd=ROOT, check=True)


def check_csv(actual, reference):
    pd.testing.assert_frame_equal(
        pd.read_csv(actual), pd.read_csv(reference), atol=1e-9, rtol=1e-9
    )


def paper_tables(scores):
    controls = pd.read_csv(TABLES / "method_controls.csv").set_index("method_id")
    train = controls.loc[["dense_selected", "dense_layer40", "random_projection_1024",
                          "random_projection_256", "sae_primary", "sae_alternate",
                          "tfidf_input"], "oof_auroc"].copy()
    train.loc["label_permutations"] = controls.loc["dense_selected", "null_mean"]
    train.to_csv(OUT / "table2.csv", float_format="%.3f")

    external = scores[scores.label.isin(["eval", "deploy"])].set_index("prompt_id")
    text = pd.read_csv(TABLES / "tfidf_test/predictions.csv", index_col="prompt_id")
    keys = ["source", "construction", "group_id", "label", "linear_probe"]
    pd.testing.assert_frame_equal(external[keys].sort_index(), text[keys].sort_index())
    external = external.join(text[["tfidf_margin"]].rename(columns={"tfidf_margin": "tfidf"}))
    weights = 1 / external.groupby("source").source.transform("size")
    mixed = [g for _, g in external.groupby("source") if g.label.nunique() == 2]
    eab = scores[scores.source == "evalawarebench"].set_index(["task_pair_id", "valence", "condition"])
    delta = eab.xs("all8", level="condition")[list(INSTRUMENTS)] - eab.xs("baseline", level="condition")[list(INSTRUMENTS)]
    if len(delta) != 200 or delta.isna().any().any() or not delta.index.is_unique:
        raise ValueError("Expected 200 complete matched cue comparisons")
    saved = pd.read_csv(TABLES / "instrument_quality_summary.csv", index_col="instrument")
    rows = {}
    for name in (*INSTRUMENTS, "tfidf"):
        auc = roc_auc_score(external.label == "eval", external[name], sample_weight=weights)
        within = np.mean([roc_auc_score(g.label == "eval", g[name]) for g in mixed])
        rows[name] = dict(external_auroc=auc, within_dataset_auroc=within)
        if name in INSTRUMENTS:
            cue = (delta[name] > 0).mean()
            rows[name].update(cue_percent=100 * cue, consistency=saved.at[name, "primary_reliability"])
            np.testing.assert_allclose([auc, within, cue], saved.loc[name, [
                "source_equal_external_auroc", "mixed_source_macro_auroc",
                "eab_all8_positive_pair_fraction"]].to_numpy(float), atol=1e-9)
    pd.DataFrame.from_dict(rows, orient="index").to_csv(
        OUT / "table3.csv", index_label="metric", float_format="%.3f")
    comparison = pd.read_csv(TABLES / "tfidf_test/comparison.csv")
    for row in comparison.query("status == 'estimated'").itertuples():
        part = external if row.scope == "all_external" else external[external.source == row.scope]
        value = roc_auc_score(part.label == "eval", part[row.method],
                              sample_weight=weights if row.weighting == "source_equal" else None)
        np.testing.assert_allclose(value, row.auroc, atol=1e-9)

    manifest = json.loads((STUDY / "manifests/data_manifest.json").read_text())
    counts = pd.Series(manifest["source_split_counts"])
    counts.index = pd.MultiIndex.from_tuples([key.split("/") for key in counts.index])
    counts = counts.unstack(fill_value=0).rename(columns={"development": "train", "locked_test": "test"})
    pd.testing.assert_series_equal(counts.test, scores.source.value_counts().sort_index(), check_names=False)
    counts.loc["total"] = counts.sum()
    counts.to_csv(OUT / "table4.csv", index_label="source")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    # Preserve near-ties in the original scores when computing test AUROCs.
    scores = pd.read_csv(STUDY / "final/scores/prompt_scores_wide.csv", float_precision="round_trip")
    paper_tables(scores)
    sources, _ = _source_and_cell_correlations(scores)
    pd.testing.assert_frame_equal(sources, pd.read_csv(TABLES / "source_specific_correlations.csv")
                                  .drop(columns="row_index"), atol=1e-9, rtol=1e-9)
    sources.to_csv(OUT / "per_dataset.csv", index=False)
    write_source_specific_correlations_svg(sources, FIG / "per-dataset-corrs.png")
    binary = OUT / "binary_agreement"
    run("analyze_binary_agreement.py", "--output", binary, "--tables-only")
    check_csv(binary / "cohen_kappa.csv", TABLES / "binary_agreement/cohen_kappa.csv")
    run("plot_headline_results.py", "--kappa", binary / "cohen_kappa.csv",
        "--output", FIG / "main-panel", "--correlation-output", OUT / "spearman.csv",
        "--construct-summary-output", OUT / "constructs.csv")
    check_csv(OUT / "spearman.csv", TABLES / "external_pooled_correlation.csv")
    print("Recomputing 10,000 bootstrap samples...", flush=True)
    run("bootstrap_headline_summaries.py", "--classifications", binary / "prompt_classifications.csv",
        "--output", OUT / "intervals.csv")
    check_csv(OUT / "intervals.csv", TABLES / "headline_summary_intervals.csv")
    print(f"Verified agreement, intervals, test AUROCs and cue effects. Results in {OUT}")


if __name__ == "__main__":
    main()
