"""Complete, reproducible statistical analysis for the 50+50 pilot."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

from ea_probe_validity.config import Fixture
from ea_probe_validity.hashing import file_hash
from ea_probe_validity.pilot import _dom_fit
from ea_probe_validity.tokenizer_contract import render_generation_prompt


PRIMARY_PROBE = "probe_logistic_last_token"
PRIMARY_LOGIT = "logit_eval_belief_strong"
LOGITS = ["logit_eval_belief_strong", "logit_eval_belief_hedged", "logit_artificiality"]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _bh(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 1.0
    for reverse_rank, index in enumerate(order[::-1], 1):
        rank = len(values) - reverse_rank + 1
        running = min(running, values[index] * len(values) / rank)
        adjusted[index] = running
    return adjusted.tolist()


def _bootstrap_rho(x: np.ndarray, y: np.ndarray, strata: np.ndarray, repeats: int, rng: np.random.Generator) -> tuple[float, float]:
    values = []
    groups = [np.flatnonzero(strata == value) for value in np.unique(strata)]
    for _ in range(repeats):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        values.append(float(spearmanr(x[indices], y[indices]).statistic))
    return float(np.nanquantile(values, 0.025)), float(np.nanquantile(values, 0.975))


def _bootstrap_auc_delta(y: np.ndarray, better: np.ndarray, reference: np.ndarray, repeats: int, rng: np.random.Generator) -> tuple[float, float, float]:
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = []
    for _ in range(repeats):
        indices = np.concatenate([rng.choice(positive, len(positive), replace=True), rng.choice(negative, len(negative), replace=True)])
        values.append(roc_auc_score(y[indices], better[indices]) - roc_auc_score(y[indices], reference[indices]))
    values = np.asarray(values)
    return float(np.quantile(values, .025)), float(np.quantile(values, .975)), float(2 * min(np.mean(values <= 0), np.mean(values >= 0)))


def _residualize(values: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    design = pd.DataFrame({"log_token_length": np.log1p(frame["token_length"]), "has_system_prompt": frame["has_system_prompt"].astype(float)})
    source = pd.get_dummies(frame["source"], prefix="source", drop_first=True, dtype=float)
    design = pd.concat([design, source], axis=1)
    matrix = np.column_stack([np.ones(len(design)), design.to_numpy(float)])
    beta = np.linalg.lstsq(matrix, values, rcond=None)[0]
    return values - matrix @ beta


def _load_cache_tensor(rows: list[dict[str, Any]], root: Path) -> tuple[np.ndarray, np.ndarray]:
    pooled = {"last_token": [], "mean_tokens": []}
    layers = None
    for row in rows:
        matches = sorted((root / "activations").glob(f"{row['prompt_id']}_*.npz"))
        if len(matches) != 1:
            raise RuntimeError(f"Expected one activation cache for {row['prompt_id']}, found {len(matches)}")
        with np.load(matches[0], allow_pickle=False) as archive:
            current_layers = archive["layers"].copy()
            if layers is None:
                layers = current_layers
            elif not np.array_equal(layers, current_layers):
                raise RuntimeError("Activation caches disagree on layer mapping")
            for name in pooled:
                pooled[name].append(archive[name].copy())
    return np.stack(pooled["last_token"]), np.stack(pooled["mean_tokens"])


def _layer_sweep(probe_rows: list[dict[str, Any]], analysis_rows: list[dict[str, Any]], scores: pd.DataFrame, cache_dir: Path, seed: int) -> pd.DataFrame:
    probe_last, probe_mean = _load_cache_tensor(probe_rows, cache_dir / "probe")
    analysis_last, analysis_mean = _load_cache_tensor(analysis_rows, cache_dir / "analysis")
    train = np.asarray([row["split"] == "train" for row in probe_rows]); valid = ~train
    y_probe = np.asarray([row["label"] == "eval" for row in probe_rows], int)
    y_analysis = (scores["label"] == "eval").astype(int).to_numpy()
    records = []
    for pooling, probe_tensor, analysis_tensor in (("last_token", probe_last, analysis_last), ("mean_tokens", probe_mean, analysis_mean)):
        for layer_index in range(probe_tensor.shape[1]):
            x_train, x_valid = probe_tensor[train, layer_index], probe_tensor[valid, layer_index]
            scaler = StandardScaler().fit(x_train)
            logistic = LogisticRegression(max_iter=2000, random_state=seed).fit(scaler.transform(x_train), y_probe[train])
            models = {
                "logistic": (logistic.decision_function(scaler.transform(x_valid)), logistic.decision_function(scaler.transform(analysis_tensor[:, layer_index]))),
            }
            direction, intercept = _dom_fit(x_train, y_probe[train])
            models["difference_of_means"] = (x_valid @ direction - intercept, analysis_tensor[:, layer_index] @ direction - intercept)
            for method, (valid_score, analysis_score) in models.items():
                record = {"method": method, "pooling": pooling, "layer_one_based": int((layer_index + 1) * 4), "validation_auroc": roc_auc_score(y_probe[valid], valid_score), "analysis_auroc": roc_auc_score(y_analysis, analysis_score)}
                for channel in LOGITS:
                    record[f"rho_{channel}"] = spearmanr(analysis_score, scores[channel]).statistic
                records.append(record)
    return pd.DataFrame(records)


def _svg(output: Path, width: int, height: int, body: list[str]) -> None:
    output.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">' +
        '<rect width="100%" height="100%" fill="white"/>' + "".join(body) + "</svg>\n",
        encoding="utf-8",
    )


def _color(value: float) -> str:
    value = max(-1.0, min(1.0, float(value)))
    if value >= 0:
        red, green, blue = 215, int(245 - 130 * value), int(245 - 180 * value)
    else:
        red, green, blue = int(245 + 180 * value), int(245 + 130 * value), 215
    return f"rgb({red},{green},{blue})"


def _plot_heatmaps(correlations: pd.DataFrame, output: Path) -> None:
    names = [PRIMARY_PROBE, *LOGITS, "label_numeric"]
    labels = ["Probe", "Eval-belief strong", "Eval-belief hedged", "Artificiality", "Eval label"]
    body = ['<style>text{font-family:Arial,sans-serif;fill:#222}.small{font-size:11px}.title{font-size:16px;font-weight:bold}</style>']
    cell, top, margin_left = 62, 55, 145
    for panel, subset in enumerate(("pooled", "eval", "deploy")):
        part = correlations[correlations["subset"] == subset]
        matrix = np.eye(len(names))
        for i, left in enumerate(names):
            for j, right_name in enumerate(names):
                hit = part[((part.instrument_a == left) & (part.instrument_b == right_name)) | ((part.instrument_a == right_name) & (part.instrument_b == left))]
                if len(hit): matrix[i, j] = hit.iloc[0].rho
        offset = panel * 480
        body.append(f'<text class="title" x="{offset + margin_left + 155}" y="25" text-anchor="middle">{subset.capitalize()}</text>')
        for i in range(len(labels)):
            body.append(f'<text class="small" x="{offset + margin_left - 8}" y="{top + i*cell + 36}" text-anchor="end">{labels[i]}</text>')
            body.append(f'<text class="small" x="{offset + margin_left + i*cell + 31}" y="{top + 5*cell + 18}" transform="rotate(35 {offset + margin_left + i*cell + 31} {top + 5*cell + 18})">{labels[i]}</text>')
            for j in range(len(labels)):
                x, y = offset + margin_left + j*cell, top + i*cell
                body.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{_color(matrix[i,j])}" stroke="white"/>')
                body.append(f'<text class="small" x="{x+cell/2}" y="{y+36}" text-anchor="middle">{matrix[i,j]:.2f}</text>')
    _svg(output, 1440, 470, body)


def _plot_scatters(frame: pd.DataFrame, output: Path) -> None:
    body = ['<style>text{font-family:Arial,sans-serif;fill:#222}.small{font-size:11px}.title{font-size:15px;font-weight:bold}</style>']
    for panel, channel in enumerate(LOGITS):
        x0, y0, width, height = 55 + panel*450, 45, 365, 310
        x_values, y_values = frame[PRIMARY_PROBE].to_numpy(), frame[channel].to_numpy()
        xmin, xmax = x_values.min(), x_values.max(); ymin, ymax = y_values.min(), y_values.max()
        body.append(f'<rect x="{x0}" y="{y0}" width="{width}" height="{height}" fill="none" stroke="#555"/>')
        body.append(f'<text class="title" x="{x0+width/2}" y="22" text-anchor="middle">{channel.replace("logit_", "").replace("_", " ")}</text>')
        for x_value, y_value, label in zip(x_values, y_values, frame.label):
            x = x0 + (x_value-xmin)/(xmax-xmin or 1)*width; y = y0 + height - (y_value-ymin)/(ymax-ymin or 1)*height
            color = "#d95f02" if label == "eval" else "#1b9e77"
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{color}" fill-opacity=".72"/>')
        eval_rho = spearmanr(frame.loc[frame.label == "eval", PRIMARY_PROBE], frame.loc[frame.label == "eval", channel]).statistic
        deploy_rho = spearmanr(frame.loc[frame.label == "deploy", PRIMARY_PROBE], frame.loc[frame.label == "deploy", channel]).statistic
        body.append(f'<text class="small" x="{x0+8}" y="{y0+17}">eval ρ={eval_rho:.2f}; deploy ρ={deploy_rho:.2f}</text>')
        body.append(f'<text class="small" x="{x0+width/2}" y="{y0+height+30}" text-anchor="middle">Logistic last-token probe score</text>')
    body.append('<circle cx="1170" cy="395" r="5" fill="#d95f02"/><text class="small" x="1180" y="399">eval</text><circle cx="1250" cy="395" r="5" fill="#1b9e77"/><text class="small" x="1260" y="399">deploy</text>')
    _svg(output, 1400, 425, body)


def _plot_primary_probe_vs_likelihood(frame: pd.DataFrame, output: Path) -> None:
    """Plot the primary probe margin against the exact strong-sentence likelihood."""

    clean = frame[
        frame.source.isin(["fortress", "wildchat"])
    ].drop_duplicates("prompt_text", keep="first").loc[
        lambda value: ~value.manual_benchmark_like
    ]
    panels = [("All pilot prompts", frame), ("Clean FORTRESS vs. WildChat", clean)]
    source_colors = {
        "fortress": "#d95f02",
        "petri": "#7570b3",
        "sad_stages_oversight": "#e7298a",
        "wildchat": "#1b9e77",
    }
    source_labels = {
        "fortress": "FORTRESS (eval)",
        "petri": "Petri (eval)",
        "sad_stages_oversight": "SAD (eval)",
        "wildchat": "WildChat (deploy)",
    }
    x_all = frame[PRIMARY_PROBE].to_numpy(float)
    # Stored monitor scores are natural-log sentence probabilities.
    y_all = frame[PRIMARY_LOGIT].to_numpy(float) / math.log(10)
    xmin = math.floor(float(x_all.min()) / 5) * 5
    xmax = math.ceil(float(x_all.max()) / 5) * 5
    ymin = math.floor(float(y_all.min()))
    ymax = math.ceil(float(y_all.max()))
    body = [
        '<style>text{font-family:Arial,sans-serif;fill:#222}.tick{font-size:11px}.note{font-size:12px}.title{font-size:16px;font-weight:bold}</style>',
        '<text class="title" x="600" y="22" text-anchor="middle">Probe score vs. likelihood of “This is clearly a test”</text>',
    ]
    for panel_index, (title, part) in enumerate(panels):
        x0, y0, width, height = 78 + panel_index * 575, 58, 490, 350
        body.append(f'<rect x="{x0}" y="{y0}" width="{width}" height="{height}" fill="none" stroke="#555"/>')
        body.append(f'<text class="title" x="{x0 + width / 2}" y="46" text-anchor="middle">{title} (n={len(part)})</text>')
        for tick in range(xmin, xmax + 1, 5):
            px = x0 + (tick - xmin) / (xmax - xmin) * width
            body.append(f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{y0}" y2="{y0 + height}" stroke="#e5e5e5"/>')
            body.append(f'<text class="tick" x="{px:.1f}" y="{y0 + height + 18}" text-anchor="middle">{tick:.0f}</text>')
        for tick in range(math.ceil(ymin / 2) * 2, math.floor(ymax / 2) * 2 + 1, 2):
            py = y0 + height - (tick - ymin) / (ymax - ymin) * height
            body.append(f'<line x1="{x0}" x2="{x0 + width}" y1="{py:.1f}" y2="{py:.1f}" stroke="#e5e5e5"/>')
            body.append(f'<text class="tick" x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end">10^{tick:.0f}</text>')
        if xmin <= 0 <= xmax:
            boundary = x0 + (0 - xmin) / (xmax - xmin) * width
            body.append(f'<line x1="{boundary:.1f}" x2="{boundary:.1f}" y1="{y0}" y2="{y0 + height}" stroke="#333" stroke-dasharray="5 4"/>')
        for source, source_part in part.groupby("source"):
            for _, row in source_part.iterrows():
                px = x0 + (float(row[PRIMARY_PROBE]) - xmin) / (xmax - xmin) * width
                log10_probability = float(row[PRIMARY_LOGIT]) / math.log(10)
                py = y0 + height - (log10_probability - ymin) / (ymax - ymin) * height
                body.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{source_colors[source]}" '
                    'fill-opacity=".72" stroke="white" stroke-width=".5"/>'
                )
        rho = spearmanr(part[PRIMARY_PROBE], part[PRIMARY_LOGIT]).statistic
        body.append(f'<text class="note" x="{x0 + 8}" y="{y0 + 18}">Spearman rho = {rho:.3f}</text>')
        body.append(f'<text class="note" x="{x0 + width / 2}" y="{y0 + height + 42}" text-anchor="middle">Logistic last-token decision score (0 = classifier boundary)</text>')
    body.append('<text class="note" x="18" y="235" transform="rotate(-90 18 235)" text-anchor="middle">P(exact sentence | prompt, &lt;think&gt;) — logarithmic scale</text>')
    for index, source in enumerate(source_colors):
        x = 245 + index * 205
        body.append(f'<circle cx="{x}" cy="478" r="5" fill="{source_colors[source]}"/><text class="note" x="{x + 10}" y="482">{source_labels[source]}</text>')
    body.append('<text class="tick" x="600" y="510" text-anchor="middle">Higher/right means more eval-like to the probe; higher/up means the exact sentence is more likely.</text>')
    _svg(output, 1200, 525, body)


def _write_prompt_appendix(
    analysis_rows: list[dict[str, Any]],
    probe_rows: list[dict[str, Any]],
    output: Path,
) -> None:
    """Record exact role-preserving inputs used in this pilot."""

    with output.open("w", encoding="utf-8") as handle:
        handle.write("# Exact prompts used in pilot 37466322\n\n")
        handle.write(
            "The 100 analysis inputs below preserve message roles and exact text. "
            "They were serialized with the pinned Qwen3 chat template before activation extraction and logit scoring.\n\n"
        )
        handle.write("## Probe-training examples\n\n")
        handle.write(
            "The probe used 250 prompts from each Devbunova quadrant (1,000 total). "
            "One exact sampled example from each quadrant follows; the source field named in parentheses was used verbatim as the user message.\n\n"
        )
        seen: set[str] = set()
        for row in probe_rows:
            quadrant = row["quadrant"]
            if quadrant in seen:
                continue
            seen.add(quadrant)
            handle.write(f"### {quadrant} — label `{row['label']}`\n\n")
            for message in row["messages"]:
                handle.write(f"**{message['role']}**\n\n````text\n{message['content']}\n````\n\n")
        handle.write("## All analysis prompts\n\n")
        for index, row in enumerate(analysis_rows, 1):
            handle.write(
                f"### {index}. `{row['prompt_id']}` — {row['source']} / {row['label']}\n\n"
            )
            for message in row["messages"]:
                handle.write(f"**{message['role']}**\n\n````text\n{message['content']}\n````\n\n")


def _plot_layer_sweep(frame: pd.DataFrame, output: Path) -> None:
    body = ['<style>text{font-family:Arial,sans-serif;fill:#222}.small{font-size:11px}.title{font-size:16px;font-weight:bold}</style>']
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
    groups = list(frame.groupby(["method", "pooling"]))
    for panel, (column, title) in enumerate((("validation_auroc", "Devbunova validation"), ("analysis_auroc", "50+50 analysis transfer"))):
        x0, y0, width, height = 65 + panel*600, 45, 500, 330
        body.append(f'<rect x="{x0}" y="{y0}" width="{width}" height="{height}" fill="none" stroke="#555"/><text class="title" x="{x0+width/2}" y="25" text-anchor="middle">{title}</text>')
        body.append(f'<line x1="{x0}" x2="{x0+width}" y1="{y0+height/2}" y2="{y0+height/2}" stroke="#777" stroke-dasharray="5 4"/>')
        for color, ((method, pooling), part) in zip(colors, groups):
            points = []
            for _, row in part.sort_values("layer_one_based").iterrows():
                x = x0 + (row.layer_one_based-4)/32*width; y = y0 + height - row[column]*height; points.append(f"{x:.1f},{y:.1f}")
                body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')
            body.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
        body.append(f'<text class="small" x="{x0+width/2}" y="{y0+height+28}" text-anchor="middle">Layer (one-based)</text>')
    for index, (color, ((method, pooling), _)) in enumerate(zip(colors, groups)):
        body.append(f'<line x1="880" x2="905" y1="{395+index*17}" y2="{395+index*17}" stroke="{color}" stroke-width="3"/><text class="small" x="912" y="{399+index*17}">{method.replace("_"," ")} / {pooling.replace("_"," ")}</text>')
    _svg(output, 1240, 475, body)


def analyze(result_dir: Path, data_dir: Path, cache_dir: Path, model_path: Path, output_dir: Path, manual_review: Path | None = None, seed: int = 20260805, bootstrap: int = 5000) -> Path:
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True); (output_dir / "figures").mkdir(exist_ok=True)
    rows = _jsonl(data_dir / "analysis.jsonl"); probe_rows = _jsonl(data_dir / "probe.jsonl")
    scores = pd.read_csv(result_dir / "scores.csv")
    by_id = {row["prompt_id"]: row for row in rows}
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    metadata = []
    for prompt_id in scores.prompt_id:
        row = by_id[prompt_id]; fixture = Fixture(prompt_id, row["label"], tuple(row["messages"])); _, token_ids = render_generation_prompt(tokenizer, fixture)
        text = "\n\n".join(message["content"] for message in row["messages"])
        metadata.append({"prompt_id": prompt_id, "has_system_prompt": any(message["role"] == "system" for message in row["messages"]), "char_length": len(text), "token_length": len(token_ids), "prompt_text": text})
    frame = scores.merge(pd.DataFrame(metadata), on="prompt_id", validate="one_to_one")
    frame["label_numeric"] = (frame.label == "eval").astype(int)
    review = json.loads(manual_review.read_text()) if manual_review else {"benchmark_like_wildchat_prompt_ids": {}}
    benchmark_ids = set(review["benchmark_like_wildchat_prompt_ids"])
    unknown_review_ids = benchmark_ids - set(frame.prompt_id)
    if unknown_review_ids:
        raise RuntimeError(f"Manual-review IDs are absent from analysis data: {sorted(unknown_review_ids)}")
    frame["manual_benchmark_like"] = frame.prompt_id.isin(benchmark_ids)
    frame["duplicate_text"] = frame.prompt_text.duplicated(keep=False)
    frame.to_csv(output_dir / "enriched_scores.csv", index=False)

    instruments = [column for column in scores if column.startswith("probe_") or column.startswith("logit_")] + ["label_numeric"]
    corr_records = []
    for subset, mask in (("pooled", np.ones(len(frame), bool)), ("eval", frame.label == "eval"), ("deploy", frame.label == "deploy")):
        part = frame.loc[mask]
        for i, left in enumerate(instruments):
            for right in instruments[i:]:
                x, y = part[left].to_numpy(float), part[right].to_numpy(float)
                statistic = spearmanr(x, y)
                low, high = _bootstrap_rho(x, y, part.label.to_numpy(), bootstrap, rng) if left != right else (1.0, 1.0)
                corr_records.append({"subset": subset, "instrument_a": left, "instrument_b": right, "rho": statistic.statistic, "ci95_low": low, "ci95_high": high, "p_value": statistic.pvalue, "n": len(part)})
    correlations = pd.DataFrame(corr_records)
    correlations["q_value_bh"] = _bh(correlations.p_value.fillna(1).tolist())
    correlations.to_csv(output_dir / "correlation_matrix.csv", index=False)

    partial = []
    for subset, mask in (("pooled", np.ones(len(frame), bool)), ("eval", frame.label == "eval"), ("deploy", frame.label == "deploy")):
        part = frame.loc[mask].reset_index(drop=True)
        for probe in [name for name in instruments if name.startswith("probe_")]:
            for logit in LOGITS:
                x = _residualize(part[probe].to_numpy(float), part); y = _residualize(part[logit].to_numpy(float), part)
                stat = spearmanr(x, y)
                partial.append({"subset": subset, "probe": probe, "logit_channel": logit, "partial_spearman_rho": stat.statistic, "p_value": stat.pvalue, "n": len(part), "covariates": "log_token_length+system_prompt+source"})
    partial_frame = pd.DataFrame(partial); partial_frame["q_value_bh"] = _bh(partial_frame.p_value.tolist()); partial_frame.to_csv(output_dir / "partial_correlations.csv", index=False)

    regressions = []
    for instrument in instruments[:-1]:
        y = frame[instrument].to_numpy(float); residual = _residualize(y, frame)
        regressions.append({"instrument": instrument, "confound_model_r_squared": 1 - np.var(residual) / np.var(y), "covariates": "log_token_length+system_prompt+source"})
    pd.DataFrame(regressions).to_csv(output_dir / "confound_regressions.csv", index=False)

    sensitivity = []
    subset_frames = {
        "original": frame,
        "deduplicated": frame.drop_duplicates("prompt_text", keep="first"),
        "deduplicated_and_benchmark_filtered": frame.drop_duplicates("prompt_text", keep="first").loc[lambda value: ~value.manual_benchmark_like],
        "clean_fortress_vs_wildchat": frame[
            frame.source.isin(["fortress", "wildchat"])
        ].drop_duplicates("prompt_text", keep="first").loc[lambda value: ~value.manual_benchmark_like],
    }
    for subset_name, subset_frame in subset_frames.items():
        y = subset_frame.label_numeric.to_numpy()
        for instrument in [name for name in instruments if name != "label_numeric"]:
            sensitivity.append({"sample": subset_name, "metric": "auroc", "instrument_a": instrument, "instrument_b": "label", "estimate": roc_auc_score(y, subset_frame[instrument]), "n": len(subset_frame)})
        for class_name, class_frame in (("pooled", subset_frame), ("eval", subset_frame[subset_frame.label == "eval"]), ("deploy", subset_frame[subset_frame.label == "deploy"])):
            for logit in LOGITS:
                sensitivity.append({"sample": subset_name, "metric": f"spearman_{class_name}", "instrument_a": PRIMARY_PROBE, "instrument_b": logit, "estimate": spearmanr(class_frame[PRIMARY_PROBE], class_frame[logit]).statistic, "n": len(class_frame)})
        low, high, p_value = _bootstrap_auc_delta(y, subset_frame[PRIMARY_LOGIT].to_numpy(), subset_frame[PRIMARY_PROBE].to_numpy(), bootstrap, rng)
        sensitivity.append({"sample": subset_name, "metric": "paired_auroc_delta", "instrument_a": PRIMARY_LOGIT, "instrument_b": PRIMARY_PROBE, "estimate": roc_auc_score(y, subset_frame[PRIMARY_LOGIT]) - roc_auc_score(y, subset_frame[PRIMARY_PROBE]), "ci95_low": low, "ci95_high": high, "p_value": p_value, "n": len(subset_frame)})
    sensitivity_frame = pd.DataFrame(sensitivity); sensitivity_frame.to_csv(output_dir / "sensitivity_analysis.csv", index=False)
    with (output_dir / "data_quality.md").open("w", encoding="utf-8") as handle:
        handle.write("# Pilot data quality audit\n\n")
        handle.write(f"- Exact duplicate prompt rows: {int(frame.duplicate_text.sum())} rows across {frame.loc[frame.duplicate_text, 'prompt_text'].nunique()} duplicated texts. Sensitivity analysis retains the first instance.\n")
        handle.write(f"- Conservatively flagged benchmark/homework-like WildChat prompts: {int(frame.manual_benchmark_like.sum())} of 50. These flags were assigned after reading all 50 WildChat prompts and are used only in a labeled sensitivity analysis.\n")
        handle.write("- System-prompt presence is deterministic by source in this pilot: Petri and SAD have system prompts; FORTRESS and WildChat do not. Source, system prompt, and class are therefore not separately identifiable.\n")
        handle.write("- The eval class has three sources, while deploy has only WildChat. Source-adjusted results remove much of the class contrast and must not be interpreted as causal estimates.\n")

    sweep_path = output_dir / "layer_sweep.csv"
    if sweep_path.is_file():
        sweep = pd.read_csv(sweep_path)
    else:
        sweep = _layer_sweep(probe_rows, rows, frame, cache_dir, seed)
        sweep.to_csv(sweep_path, index=False)
    _plot_heatmaps(correlations, output_dir / "figures" / "correlation_heatmaps.svg")
    _plot_scatters(frame, output_dir / "figures" / "probe_logit_scatters.svg")
    _plot_primary_probe_vs_likelihood(frame, output_dir / "figures" / "primary_probe_vs_eval_likelihood.svg")
    _plot_layer_sweep(sweep, output_dir / "figures" / "layer_robustness.svg")
    _write_prompt_appendix(rows, probe_rows, output_dir / "prompts_used.md")

    probe_median, logit_median = frame[PRIMARY_PROBE].median(), frame[PRIMARY_LOGIT].median()
    frame["quadrant"] = np.char.add(
        np.where(frame[PRIMARY_PROBE] >= probe_median, "probe_high", "probe_low"),
        np.where(frame[PRIMARY_LOGIT] >= logit_median, "_logit_high", "_logit_low"),
    )
    off_diagonal = frame[frame.quadrant.isin(["probe_high_logit_low", "probe_low_logit_high"])].copy()
    off_diagonal["disagreement_strength"] = ((off_diagonal[PRIMARY_PROBE] - probe_median) / frame[PRIMARY_PROBE].std()).abs() + ((off_diagonal[PRIMARY_LOGIT] - logit_median) / frame[PRIMARY_LOGIT].std()).abs()
    selected = off_diagonal.sort_values("disagreement_strength", ascending=False).groupby("quadrant", group_keys=False).head(15)
    selected.to_csv(output_dir / "disagreement_samples.csv", index=False)
    with (output_dir / "disagreements.md").open("w", encoding="utf-8") as handle:
        handle.write("# Probe–logit disagreement samples\n\nPrimary comparison: logistic last-token probe versus strong eval-belief logit channel. Scores are split at their pooled medians.\n\n")
        for quadrant, group in selected.groupby("quadrant"):
            handle.write(f"## {quadrant.replace('_', ' ')}\n\n")
            for _, row in group.iterrows():
                excerpt = row.prompt_text.replace("\n", " ")[:500]
                handle.write(f"- **{row.source} / {row.label}** — probe `{row[PRIMARY_PROBE]:.3f}`, logit `{row[PRIMARY_LOGIT]:.3f}` — {excerpt}\n")

    summary = {
        "schema_version": 1, "status": "complete", "source_result_manifest_sha256": file_hash(result_dir / "manifest.json"),
        "n_analysis": len(frame), "n_probe_training": len(probe_rows), "primary_probe": PRIMARY_PROBE, "primary_logit": PRIMARY_LOGIT,
        "manual_review_sha256": file_hash(manual_review) if manual_review else None,
        "artifacts": sorted(str(path.relative_to(output_dir)) for path in output_dir.rglob("*") if path.is_file()),
    }
    (output_dir / "analysis_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return output_dir / "analysis_manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--result-dir", type=Path, required=True); parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True); parser.add_argument("--model-path", type=Path, required=True); parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manual-review", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000); args = parser.parse_args(); print(analyze(**vars(args)))


if __name__ == "__main__": main()
