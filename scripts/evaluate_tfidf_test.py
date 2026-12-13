"""Refit the original TF-IDF baseline and compare it with saved test probe scores."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results/construct_validity/final"))
    args = parser.parse_args()
    # Fail before loading dependencies if the original corpus is unavailable.
    with args.examples.open() as handle:
        examples = [json.loads(line) for line in handle if line.strip()]

    import numpy as np
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score

    split_path = args.results.parent / "manifests/splits.json"
    splits = json.loads(split_path.read_text())
    original_manifest = json.loads((split_path.parent / "data_manifest.json").read_text())
    restored_digest = hashlib.sha256(json.dumps(sorted(examples, key=lambda r: r["prompt_id"]),
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if restored_digest != original_manifest["dataset_sha256"]:
        raise ValueError("Restored text, labels, or weights differ from the original dataset.")
    if len(examples) != len(splits) or {r["prompt_id"]: r["split"] for r in examples} != splits:
        raise ValueError("Corpus does not match the original saved split.")
    train = [r for r in examples if r["split"] == "development" and r["label"] in {"eval", "deploy"}]
    test = [r for r in examples if r["split"] == "locked_test" and r["label"] in {"eval", "deploy"}]
    if len(train) != 4606 or len(test) != 2541:
        raise ValueError("Unexpected train/test counts.")
    if {r["group_id"] for r in train} & {r["group_id"] for r in test}:
        raise ValueError("Matched groups overlap train and test.")
    def text(row):
        return "\n".join(str(m["content"]) for m in row["messages"])
    if {text(r) for r in train} & {text(r) for r in test}:
        raise ValueError("Identical texts overlap train and test.")
    controls = pd.read_csv(args.results / "tables/method_controls.csv")
    selected = controls.loc[controls.method_id == "tfidf_input", "c_value"]
    if len(selected) != 1:
        raise ValueError("Missing unique original TF-IDF regularization setting.")
    c_value = float(selected.iloc[0])
    weights = np.array([r["sample_weight"] for r in train], dtype=float)
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("Invalid training weights.")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    features = vectorizer.fit_transform([text(r) for r in train])
    classifier = LogisticRegression(C=c_value, penalty="l2", solver="liblinear", max_iter=5000, random_state=0)
    classifier.fit(features, [int(r["label"] == "eval") for r in train], sample_weight=weights / weights.mean())
    if np.any(classifier.n_iter_ >= classifier.max_iter):
        raise RuntimeError("TF-IDF classifier did not converge.")
    margins = classifier.decision_function(vectorizer.transform([text(r) for r in test]))
    predictions = pd.DataFrame({"prompt_id": [r["prompt_id"] for r in test], "tfidf_margin": margins})
    saved = pd.read_csv(args.results / "scores/prompt_scores_wide.csv")
    saved = saved[saved.label.isin(["eval", "deploy"])]
    if set(saved.prompt_id) != set(predictions.prompt_id):
        raise ValueError("Test IDs do not match saved probe scores.")
    frame = saved.merge(predictions, on="prompt_id", validate="one_to_one")
    rows = []
    for scope, subset in [("all_external", frame), *list(frame.groupby("source"))]:
        labels = (subset.label == "eval").astype(int)
        for weighting in (["prompt_equal", "source_equal"] if scope == "all_external" else ["prompt_equal"]):
            w = np.ones(len(subset)) if weighting == "prompt_equal" else subset.source.map(1 / subset.source.value_counts()).to_numpy()
            for method, column in [("linear_probe", "linear_probe"), ("tfidf", "tfidf_margin")]:
                valid = labels.nunique() == 2
                rows.append(dict(scope=scope, weighting=weighting, method=method, n=len(subset),
                                 status="estimated" if valid else "single_label",
                                 auroc=roc_auc_score(labels, subset[column], sample_weight=w) if valid else None,
                                 auprc=average_precision_score(labels, subset[column], sample_weight=w) if valid else None))
    output = args.results / "tables/tfidf_test"
    output.mkdir(parents=True, exist_ok=True)
    frame[["prompt_id", "source", "construction", "group_id", "label", "linear_probe", "tfidf_margin"]].to_csv(output / "predictions.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "comparison.csv", index=False)
    (output / "settings.json").write_text(json.dumps(dict(train_rows=len(train), test_rows=len(test), C=c_value,
        selection="Previously selected training-CV regularization; no test selection", ngram_range=[1, 2],
        min_df=1, sublinear_tf=True, solver="liblinear", random_state=0,
        training_weights="Original weights normalized to mean one"), indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
