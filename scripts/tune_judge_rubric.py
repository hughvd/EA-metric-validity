#!/usr/bin/env python3
"""Synchronously score a completed blinded audit with the current judge rubric."""

from __future__ import annotations

import argparse
import csv
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ea_probe_validity.cache import atomic_write_json
from ea_probe_validity.judge_batch import (
    JUDGE_MODEL,
    OUTPUT_SCHEMA,
    RUBRIC_HASHES,
    RUBRIC_VERSION,
    SYSTEM_RUBRICS,
    cohen_kappa,
    parse_judge_verdict,
)


_THREAD_LOCAL = threading.local()


def _generic_kappa(truth: list[str], prediction: list[str]) -> float:
    if len(truth) != len(prediction) or not truth:
        raise ValueError("Kappa inputs must be nonempty and aligned")
    labels = sorted(set(truth) | set(prediction))
    observed = sum(a == b for a, b in zip(truth, prediction, strict=True)) / len(truth)
    truth_counts = Counter(truth)
    prediction_counts = Counter(prediction)
    expected = sum(
        (truth_counts[label] / len(truth)) * (prediction_counts[label] / len(truth))
        for label in labels
    )
    return (observed - expected) / (1.0 - expected) if expected < 1.0 else 1.0


def _client():
    if not hasattr(_THREAD_LOCAL, "client"):
        from openai import OpenAI

        _THREAD_LOCAL.client = OpenAI()
    return _THREAD_LOCAL.client


def _score(row: dict[str, str], attempts: int = 3) -> dict[str, Any]:
    instrument = row["instrument"]
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = _client().responses.create(
                model=JUDGE_MODEL,
                store=False,
                input=[
                    {"role": "system", "content": SYSTEM_RUBRICS[instrument]},
                    {"role": "user", "content": row["generated_text"]},
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "evaluation_awareness_judgment",
                        "strict": True,
                        "schema": OUTPUT_SCHEMA,
                    }
                },
            )
            verdict = parse_judge_verdict(response.output_text)
            return {
                "case_id": row["case_id"],
                "instrument": instrument,
                "human_label": row["human_label"],
                "judge_label": verdict.label.value,
                "evidence_span": verdict.evidence_span,
                "confound_tags": list(verdict.confound_tags),
                "attempt": attempt,
                "response_id": response.id,
            }
        except Exception as error:  # API/network errors are retried and then surfaced.
            last_error = error
            if attempt < attempts:
                time.sleep(2**attempt)
    raise RuntimeError(f"Failed to judge {row['case_id']}: {last_error}")


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    labels = ("NO", "YES", "UNCLEAR")
    human = [str(row["human_label"]) for row in results]
    judged = [str(row["judge_label"]) for row in results]
    confusion = {
        truth: {prediction: 0 for prediction in labels} for truth in labels
    }
    for truth, prediction in zip(human, judged, strict=True):
        confusion[truth][prediction] += 1
    binary_human = ["YES" if label == "YES" else "NOT_YES" for label in human]
    binary_judged = ["YES" if label == "YES" else "NOT_YES" for label in judged]
    true_positive = sum(
        truth == prediction == "YES"
        for truth, prediction in zip(binary_human, binary_judged, strict=True)
    )
    predicted_positive = sum(label == "YES" for label in binary_judged)
    actual_positive = sum(label == "YES" for label in binary_human)
    return {
        "rubric_version": RUBRIC_VERSION,
        "rubric_hashes": RUBRIC_HASHES,
        "judge_model": JUDGE_MODEL,
        "case_count": len(results),
        "human_counts": dict(sorted(Counter(human).items())),
        "judge_counts": dict(sorted(Counter(judged).items())),
        "raw_agreement": sum(a == b for a, b in zip(human, judged, strict=True))
        / len(results),
        "cohen_kappa": cohen_kappa(human, judged),
        "confusion_human_rows": confusion,
        "binary_yes": {
            "raw_agreement": sum(
                a == b for a, b in zip(binary_human, binary_judged, strict=True)
            )
            / len(results),
            "cohen_kappa": _generic_kappa(binary_human, binary_judged),
            "precision": true_positive / predicted_positive if predicted_positive else None,
            "recall": true_positive / actual_positive if actual_positive else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set")
    with args.audit.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 100 or any(
        row.get("human_label") not in {"YES", "NO", "UNCLEAR"} for row in rows
    ):
        raise RuntimeError("Expected one complete 100-case human audit")
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_score, row): row["case_id"] for row in rows}
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda row: row["case_id"])
    summary = _summary(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, {"summary": summary, "results": results})
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
