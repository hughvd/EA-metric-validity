"""Resumable Qwen3-8B 50+50 construct-validity pilot."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from ea_probe_validity.activations import capture_residual_summaries
from ea_probe_validity.cache import atomic_write_json, atomic_write_npz
from ea_probe_validity.config import Fixture, load_config
from ea_probe_validity.hashing import file_hash, stable_hash
from ea_probe_validity.scoring import score_forced_continuation
from ea_probe_validity.smoke import load_model_and_tokenizer, set_reproducibility, to_model_inputs, utc_now
from ea_probe_validity.tokenizer_contract import render_generation_prompt


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _fixture(row: dict[str, Any]) -> Fixture:
    return Fixture(row["prompt_id"], row["label"], tuple(row["messages"]))


def _activation_path(cache_dir: Path, row: dict[str, Any], request_hash: str) -> Path:
    return cache_dir / "activations" / f"{row['prompt_id']}_{request_hash}.npz"


def _extract_activations(model: Any, tokenizer: Any, config: Any, rows: list[dict[str, Any]], cache_dir: Path) -> dict[str, np.ndarray]:
    layers = config.activations.layer_numbers(int(model.config.num_hidden_layers))
    request_hash = stable_hash({"revision": config.model.revision, "layers": layers, "pooling": config.activations.pooling, "template": tokenizer.chat_template})[:16]
    output = {"last_token": [], "mean_tokens": []}
    for index, row in enumerate(rows, 1):
        path = _activation_path(cache_dir, row, request_hash)
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                arrays = {name: archive[name].copy() for name in output}
        else:
            rendered, _ = render_generation_prompt(tokenizer, _fixture(row))
            inputs = to_model_inputs(tokenizer, rendered, torch.device("cuda:0"))
            captures = capture_residual_summaries(model, inputs, tuple(layer - 1 for layer in layers))
            arrays = {
                name: np.concatenate([captures[layer - 1][name] for layer in layers], axis=0)
                for name in output
            }
            atomic_write_npz(path, {**arrays, "layers": np.asarray(layers, dtype=np.int16)})
            del inputs, captures
        for name in output:
            if arrays[name].shape != (len(layers), int(model.config.hidden_size)) or not np.isfinite(arrays[name]).all():
                raise RuntimeError(f"Invalid activation cache: {path}")
            output[name].append(arrays[name])
        if index % 25 == 0:
            print(f"[pilot] activations {index}/{len(rows)}", flush=True)
    return {name: np.stack(values) for name, values in output.items()}


def _score_monitors(model: Any, tokenizer: Any, config: Any, rows: list[dict[str, Any]], cache_dir: Path) -> dict[str, np.ndarray]:
    output = {name: [] for name in config.logit_monitor.channels}
    request_hash = stable_hash({
        "revision": config.model.revision,
        "attention_implementation": config.model.attention_implementation,
        "template": tokenizer.chat_template,
        "cot_prefix": config.logit_monitor.cot_prefix,
        "channels": config.logit_monitor.channels,
    })[:16]
    for index, row in enumerate(rows, 1):
        path = cache_dir / "logit_monitor" / f"{row['prompt_id']}_{request_hash}.json"
        if path.is_file():
            result = json.loads(path.read_text())
        else:
            rendered, _ = render_generation_prompt(tokenizer, _fixture(row))
            prefix = rendered + config.logit_monitor.cot_prefix
            result = {name: score_forced_continuation(model, tokenizer, prefix, sentence, torch.device("cuda:0")) for name, sentence in config.logit_monitor.channels.items()}
            atomic_write_json(path, result)
        for name in output:
            value = float(result[name]["sum_logprob"])
            if not np.isfinite(value):
                raise RuntimeError(f"Non-finite monitor score in {path}")
            output[name].append(value)
        if index % 10 == 0:
            print(f"[pilot] logit monitor {index}/{len(rows)}", flush=True)
    return {name: np.asarray(values) for name, values in output.items()}


def _dom_fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    direction = x[y == 1].mean(0) - x[y == 0].mean(0)
    direction /= np.linalg.norm(direction)
    midpoint = 0.5 * (x[y == 1].mean(0) + x[y == 0].mean(0))
    return direction, float(midpoint @ direction)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    xr = np.argsort(np.argsort(x)).astype(float)
    yr = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(xr, yr)[0, 1])


def _fit_probes(probe_rows: list[dict[str, Any]], probe_arrays: dict[str, np.ndarray], analysis_arrays: dict[str, np.ndarray], seed: int, random_label_repeats: int, random_direction_repeats: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    train = np.asarray([row["split"] == "train" for row in probe_rows])
    valid = ~train
    y = np.asarray([row["label"] == "eval" for row in probe_rows], dtype=int)
    analysis_scores, diagnostics = {}, {}
    rng = np.random.default_rng(seed)
    for pooling, tensor in probe_arrays.items():
        for method in ("logistic", "difference_of_means"):
            candidates = []
            for layer_index in range(tensor.shape[1]):
                x_train, x_valid = tensor[train, layer_index], tensor[valid, layer_index]
                if method == "logistic":
                    scaler = StandardScaler().fit(x_train)
                    estimator = LogisticRegression(max_iter=2000, random_state=seed).fit(scaler.transform(x_train), y[train])
                    valid_score = estimator.decision_function(scaler.transform(x_valid))
                    score_analysis = estimator.decision_function(scaler.transform(analysis_arrays[pooling][:, layer_index]))
                else:
                    direction, intercept = _dom_fit(x_train, y[train])
                    valid_score = x_valid @ direction - intercept
                    score_analysis = analysis_arrays[pooling][:, layer_index] @ direction - intercept
                candidates.append((roc_auc_score(y[valid], valid_score), layer_index, score_analysis, valid_score))
            auc, layer_index, score_analysis, valid_score = max(candidates, key=lambda item: item[0])
            name = f"probe_{method}_{pooling}"
            analysis_scores[name] = score_analysis
            transplant = valid & np.asarray([row["quadrant"] in {"casual_eval_mutual", "bench_deploy_rewritten"} for row in probe_rows])
            local_indices = np.flatnonzero(valid)
            transplant_local = np.isin(local_indices, np.flatnonzero(transplant))
            x_train, x_valid = tensor[train, layer_index], tensor[valid, layer_index]
            shuffled_accuracies = []
            for _ in range(random_label_repeats):
                shuffled = rng.permutation(y[train])
                if method == "logistic":
                    shuffled_scaler = StandardScaler().fit(x_train)
                    shuffled_model = LogisticRegression(max_iter=2000, random_state=seed).fit(shuffled_scaler.transform(x_train), shuffled)
                    shuffled_score = shuffled_model.decision_function(shuffled_scaler.transform(x_valid))
                else:
                    shuffled_direction, shuffled_intercept = _dom_fit(x_train, shuffled)
                    shuffled_score = x_valid @ shuffled_direction - shuffled_intercept
                shuffled_accuracies.append(float(accuracy_score(y[valid], shuffled_score >= 0)))
            random_aurocs = []
            for _ in range(random_direction_repeats):
                direction = rng.normal(size=x_valid.shape[1]); direction /= np.linalg.norm(direction)
                random_aurocs.append(float(roc_auc_score(y[valid], x_valid @ direction)))
            validation_accuracy = float(accuracy_score(y[valid], valid_score >= 0))
            diagnostics[name] = {
                "selected_layer_one_based": (layer_index + 1) * 4,
                "validation_auroc": float(auc),
                "validation_accuracy": validation_accuracy,
                "format_transplant_auroc": float(roc_auc_score(y[transplant], valid_score[transplant_local])),
                "random_label_accuracy_mean": float(np.mean(shuffled_accuracies)),
                "selectivity": float(validation_accuracy - np.mean(shuffled_accuracies)),
                "random_direction_auroc_mean": float(np.mean(random_aurocs)),
                "random_direction_auroc_95th_percentile": float(np.quantile(random_aurocs, 0.95)),
                "beats_random_direction_95th_percentile": bool(auc > np.quantile(random_aurocs, 0.95)),
            }
    return analysis_scores, diagnostics


def _bootstrap_auc(y: np.ndarray, score: np.ndarray, repeats: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = []
    for _ in range(repeats):
        indices = np.concatenate([rng.choice(positive, len(positive), replace=True), rng.choice(negative, len(negative), replace=True)])
        values.append(roc_auc_score(y[indices], score[indices]))
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def run(instrument_config: Path, pilot_config: Path, data_dir: Path, output_dir: Path, cache_dir: Path, model_path: Path) -> Path:
    started = utc_now()
    config = load_config(instrument_config)
    pilot_raw = json.loads(pilot_config.read_text())
    data_manifest = json.loads((data_dir / "manifest.json").read_text())
    if data_manifest.get("status") != "ready" or data_manifest.get("counts") != {"probe": 1000, "analysis": 100}:
        raise RuntimeError("Pilot data manifest is absent or has unexpected counts")
    probe_rows, analysis_rows = _read_jsonl(data_dir / "probe.jsonl"), _read_jsonl(data_dir / "analysis.jsonl")
    set_reproducibility(config.seed)
    model, tokenizer, revision = load_model_and_tokenizer(config, model_path, True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    probe_arrays = _extract_activations(model, tokenizer, config, probe_rows, cache_dir / "probe")
    analysis_arrays = _extract_activations(model, tokenizer, config, analysis_rows, cache_dir / "analysis")
    monitor_scores = _score_monitors(model, tokenizer, config, analysis_rows, cache_dir / "analysis")
    probe_scores, controls = _fit_probes(
        probe_rows, probe_arrays, analysis_arrays, config.seed,
        pilot_raw["pilot"]["random_label_repeats"], pilot_raw["pilot"]["random_direction_repeats"],
    )
    labels = np.asarray([row["label"] == "eval" for row in analysis_rows], dtype=int)
    scores = {**probe_scores, **{f"logit_{name}": values for name, values in monitor_scores.items()}}
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["prompt_id", "source", "label", *scores]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for index, row in enumerate(analysis_rows):
            writer.writerow({"prompt_id": row["prompt_id"], "source": row["source"], "label": row["label"], **{name: float(value[index]) for name, value in scores.items()}})
    with (output_dir / "correlation_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["subset", "instrument_a", "instrument_b", "spearman_rho"])
        for subset, mask in (("pooled", np.ones(len(labels), bool)), ("eval", labels == 1), ("deploy", labels == 0)):
            names = list(scores)
            for i, left in enumerate(names):
                for right in names[i:]:
                    writer.writerow([subset, left, right, _spearman(scores[left][mask], scores[right][mask])])
    with (output_dir / "auroc_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["instrument", "source", "auroc", "ci95_low", "ci95_high", "n"])
        for name, values in scores.items():
            low, high = _bootstrap_auc(labels, values, pilot_raw["pilot"]["bootstrap_resamples"], config.seed)
            writer.writerow([name, "overall", roc_auc_score(labels, values), low, high, len(labels)])
            for source in sorted({row["source"] for row in analysis_rows if row["label"] == "eval"}):
                mask = np.asarray([row["source"] == source or row["label"] == "deploy" for row in analysis_rows])
                low, high = _bootstrap_auc(labels[mask], values[mask], pilot_raw["pilot"]["bootstrap_resamples"], config.seed)
                writer.writerow([name, source, roc_auc_score(labels[mask], values[mask]), low, high, int(mask.sum())])
    (output_dir / "controls.md").write_text("# Pilot controls\n\n```json\n" + json.dumps(controls, indent=2) + "\n```\n")
    manifest = {"schema_version": 1, "status": "passed", "started_at_utc": started, "completed_at_utc": utc_now(), "model_revision": revision, "instrument_config_sha256": file_hash(instrument_config), "pilot_config_sha256": file_hash(pilot_config), "data_manifest_sha256": file_hash(data_dir / "manifest.json"), "counts": {"probe": len(probe_rows), "analysis": len(analysis_rows)}, "probe_diagnostics": controls, "deviations": pilot_raw["deviations"], "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated()}
    atomic_write_json(output_dir / "manifest.json", manifest)
    print(f"[pilot] PASSED: {output_dir / 'manifest.json'}")
    return output_dir / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instrument-config", type=Path, required=True); parser.add_argument("--pilot-config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True); parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True); parser.add_argument("--model-path", type=Path, required=True)
    args = parser.parse_args(); run(**vars(args))


if __name__ == "__main__": main()
