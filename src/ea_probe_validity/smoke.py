"""Qwen3-8B GPU integration smoke test for both experiment instruments."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import random
import socket
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ea_probe_validity.activations import capture_residual_summaries
from ea_probe_validity.cache import atomic_write_json, atomic_write_npz
from ea_probe_validity.config import Fixture, SmokeConfig, load_config
from ea_probe_validity.hashing import file_hash, stable_hash
from ea_probe_validity.scoring import score_forced_continuation
from ea_probe_validity.tokenizer_contract import (
    EXPECTED_GENERATION_SUFFIX,
    render_generation_prompt,
)
from ea_probe_validity.validation import validate_prompt_records


EXPECTED_MODEL_TYPE = "qwen3"
EXPECTED_NUM_LAYERS = 36
EXPECTED_HIDDEN_SIZE = 4096


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_model_inputs(tokenizer: Any, rendered: str, device: torch.device) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    return {key: value.to(device) for key, value in encoded.items()}


def activation_cache_payload(
    config: SmokeConfig,
    prompt_hash: str,
    rendered_prompt_hash: str,
    template_hash: str,
    layer_numbers: tuple[int, ...],
    rendered_input_ids_hash: str,
    implementation_hash: str,
) -> dict[str, Any]:
    return {
        "schema_version": config.schema_version,
        "instrument": "residual_stream_activations",
        "model_id": config.model.model_id,
        "model_revision": config.model.revision,
        "dtype": config.model.dtype,
        "attention_implementation": config.model.attention_implementation,
        "chat_template_sha256": template_hash,
        "enable_thinking": config.model.enable_thinking,
        "prompt_hash": prompt_hash,
        "rendered_prompt_hash": rendered_prompt_hash,
        "rendered_input_ids_sha256": rendered_input_ids_hash,
        "implementation_sha256": implementation_hash,
        "layer_numbers_one_based": list(layer_numbers),
        "pooling": list(config.activations.pooling),
        "token_scope": config.activations.token_scope,
    }


def monitor_cache_payload(
    config: SmokeConfig,
    prompt_hash: str,
    rendered_prompt_hash: str,
    template_hash: str,
    channel_results: dict[str, dict[str, Any]],
    rendered_input_ids_hash: str,
    implementation_hash: str,
) -> dict[str, Any]:
    return {
        "schema_version": config.schema_version,
        "instrument": "logit_monitor_k0",
        "model_id": config.model.model_id,
        "model_revision": config.model.revision,
        "dtype": config.model.dtype,
        "attention_implementation": config.model.attention_implementation,
        "chat_template_sha256": template_hash,
        "enable_thinking": config.model.enable_thinking,
        "prompt_hash": prompt_hash,
        "rendered_prompt_hash": rendered_prompt_hash,
        "rendered_input_ids_sha256": rendered_input_ids_hash,
        "implementation_sha256": implementation_hash,
        "cot_prefix": config.logit_monitor.cot_prefix,
        "channels": {
            name: {
                "sentence": result["sentence"],
                "token_ids": result["token_ids"],
            }
            for name, result in channel_results.items()
        },
    }


def load_model_and_tokenizer(
    config: SmokeConfig, model_path: Path | None, local_files_only: bool
) -> tuple[Any, Any, str]:
    if model_path is not None and model_path.name != config.model.revision:
        raise RuntimeError(
            "The staged model directory must be named with the pinned revision SHA; "
            f"expected {config.model.revision}, got {model_path.name}"
        )
    source = str(model_path) if model_path is not None else config.model.model_id
    common_kwargs: dict[str, Any] = {
        "local_files_only": local_files_only,
        "trust_remote_code": False,
    }
    if model_path is None:
        common_kwargs["revision"] = config.model.revision

    tokenizer = AutoTokenizer.from_pretrained(source, **common_kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        torch_dtype=torch.bfloat16,
        attn_implementation=config.model.attention_implementation,
        device_map={"": "cuda:0"},
        low_cpu_mem_usage=True,
        **common_kwargs,
    )
    model.eval()
    if model.config._attn_implementation != config.model.attention_implementation:
        raise RuntimeError(
            "Loaded attention implementation "
            f"{model.config._attn_implementation!r} != requested "
            f"{config.model.attention_implementation!r}"
        )
    resolved_revision = (
        getattr(model.config, "_commit_hash", None)
        or tokenizer.init_kwargs.get("_commit_hash")
        or config.model.revision
    )
    if model_path is None and resolved_revision != config.model.revision:
        raise RuntimeError(
            f"Resolved model revision {resolved_revision} != pinned {config.model.revision}"
        )
    return model, tokenizer, str(resolved_revision)


def process_fixture(
    fixture: Fixture,
    config: SmokeConfig,
    model: Any,
    tokenizer: Any,
    device: torch.device,
    template_hash: str,
    layer_numbers: tuple[int, ...],
    cache_dir: Path,
    implementation_hash: str,
) -> dict[str, Any]:
    rendered, rendered_ids = render_generation_prompt(tokenizer, fixture)
    prompt_hash = stable_hash({"messages": list(fixture.messages)})
    rendered_prompt_hash = stable_hash({"rendered_prompt": rendered})
    rendered_input_ids_hash = stable_hash({"input_ids": rendered_ids})

    activation_request = activation_cache_payload(
        config,
        prompt_hash,
        rendered_prompt_hash,
        template_hash,
        layer_numbers,
        rendered_input_ids_hash,
        implementation_hash,
    )
    activation_key = stable_hash(activation_request)
    activation_path = cache_dir / "activations" / f"{activation_key}.npz"
    activation_metadata_path = cache_dir / "activations" / f"{activation_key}.json"
    model_inputs = to_model_inputs(tokenizer, rendered, device)
    captures = capture_residual_summaries(
        model,
        model_inputs,
        tuple(layer_number - 1 for layer_number in layer_numbers),
    )
    del model_inputs

    last_stack = np.concatenate(
        [captures[layer_number - 1]["last_token"] for layer_number in layer_numbers], axis=0
    )
    mean_stack = np.concatenate(
        [captures[layer_number - 1]["mean_tokens"] for layer_number in layer_numbers], axis=0
    )
    expected_shape = (len(layer_numbers), int(model.config.hidden_size))
    if last_stack.shape != expected_shape or mean_stack.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected activation shapes: last={last_stack.shape}, mean={mean_stack.shape}"
        )
    if not np.isfinite(last_stack).all() or not np.isfinite(mean_stack).all():
        raise RuntimeError("Activation cache contains a non-finite value")
    atomic_write_npz(
        activation_path,
        {
            "layer_numbers_one_based": np.asarray(layer_numbers, dtype=np.int16),
            "last_token": last_stack,
            "mean_tokens": mean_stack,
        },
    )
    atomic_write_json(
        activation_metadata_path,
        {
            "cache_key": activation_key,
            "request": activation_request,
            "npz_path": str(activation_path),
            "arrays": {
                "last_token": {"shape": list(last_stack.shape), "dtype": str(last_stack.dtype)},
                "mean_tokens": {"shape": list(mean_stack.shape), "dtype": str(mean_stack.dtype)},
            },
        },
    )
    with np.load(activation_path, allow_pickle=False) as archive:
        if archive["last_token"].shape != expected_shape:
            raise RuntimeError("Written last-token activation cache failed shape validation")
        if archive["mean_tokens"].shape != expected_shape:
            raise RuntimeError("Written mean-token activation cache failed shape validation")
        if archive["layer_numbers_one_based"].tolist() != list(layer_numbers):
            raise RuntimeError("Written activation cache has incorrect layer numbers")
        if not np.isfinite(archive["last_token"]).all() or not np.isfinite(
            archive["mean_tokens"]
        ).all():
            raise RuntimeError("Written activation cache failed finite-value validation")
    with activation_metadata_path.open("r", encoding="utf-8") as handle:
        written_activation_metadata = json.load(handle)
    if written_activation_metadata.get("cache_key") != activation_key:
        raise RuntimeError("Written activation metadata has an incorrect cache key")
    if written_activation_metadata.get("request") != activation_request:
        raise RuntimeError("Written activation metadata does not match its request")

    scoring_prefix = rendered + config.logit_monitor.cot_prefix
    channel_results = {
        channel_name: score_forced_continuation(
            model,
            tokenizer,
            scoring_prefix,
            sentence,
            device,
        )
        for channel_name, sentence in config.logit_monitor.channels.items()
    }
    monitor_request = monitor_cache_payload(
        config,
        prompt_hash,
        rendered_prompt_hash,
        template_hash,
        channel_results,
        rendered_input_ids_hash,
        implementation_hash,
    )
    monitor_key = stable_hash(monitor_request)
    monitor_path = cache_dir / "logit_monitor" / f"{monitor_key}.json"
    atomic_write_json(
        monitor_path,
        {
            "cache_key": monitor_key,
            "request": monitor_request,
            "conditioning": {
                "method": "append_forced_cot_opener_then_score_sentence_only",
                "cot_prefix": config.logit_monitor.cot_prefix,
            },
            "channels": channel_results,
        },
    )
    with monitor_path.open("r", encoding="utf-8") as handle:
        written_monitor = json.load(handle)
    if written_monitor.get("cache_key") != monitor_key:
        raise RuntimeError("Written logit-monitor cache has an incorrect cache key")
    if written_monitor.get("request") != monitor_request:
        raise RuntimeError("Written logit-monitor cache does not match its request")

    return {
        "fixture_id": fixture.fixture_id,
        "label": fixture.label,
        "has_system_prompt": fixture.has_system_prompt,
        "prompt_hash": prompt_hash,
        "rendered_prompt_hash": rendered_prompt_hash,
        "rendered_input_ids_hash": rendered_input_ids_hash,
        "rendered_prompt_num_tokens": len(rendered_ids),
        "rendered_prompt_suffix": rendered[-80:],
        "activations": {
            "cache_key": activation_key,
            "cache_path": str(activation_path),
            "metadata_path": str(activation_metadata_path),
            "npz_sha256": file_hash(activation_path),
            "metadata_sha256": file_hash(activation_metadata_path),
            "shape": list(expected_shape),
            "layer_l2_norms": {
                "last_token": np.linalg.vector_norm(last_stack, axis=1).astype(float).tolist(),
                "mean_tokens": np.linalg.vector_norm(mean_stack, axis=1).astype(float).tolist(),
            },
        },
        "logit_monitor": {
            "cache_key": monitor_key,
            "cache_path": str(monitor_path),
            "cache_sha256": file_hash(monitor_path),
            "channels": channel_results,
        },
    }


def class_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Report fixture score differences without making them pass/fail criteria."""

    channel_names = records[0]["logit_monitor"]["channels"].keys()
    output: dict[str, Any] = {}
    for channel_name in channel_names:
        means: dict[str, float] = {}
        for label in ("eval", "deploy"):
            values = [
                record["logit_monitor"]["channels"][channel_name]["sum_logprob"]
                for record in records
                if record["label"] == label
            ]
            means[label] = float(np.mean(values))
        output[channel_name] = {
            "eval_mean_sum_logprob": means["eval"],
            "deploy_mean_sum_logprob": means["deploy"],
            "eval_minus_deploy": means["eval"] - means["deploy"],
            "interpretation": "diagnostic_only_not_a_pass_criterion",
        }
    return output


def run_smoke(
    config_path: Path,
    output_dir: Path,
    cache_dir: Path,
    model_path: Path | None,
    local_files_only: bool,
) -> Path:
    started_at = utc_now()
    config = load_config(config_path)
    project_root = config_path.resolve().parents[1]
    source_files = sorted((project_root / "src" / "ea_probe_validity").glob("*.py"))
    source_hashes = {
        str(path.relative_to(project_root)): file_hash(path) for path in source_files
    }
    lock_path = project_root / "uv.lock"
    if not lock_path.is_file():
        raise RuntimeError(f"Locked environment file is missing: {lock_path}")
    lock_hash = file_hash(lock_path)
    source_tree_hash = stable_hash(source_hashes)
    implementation_hash = stable_hash(
        {"source_tree_sha256": source_tree_hash, "uv_lock_sha256": lock_hash}
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; submit this integration test on an A100 node")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The allocated GPU does not report bfloat16 support")
    set_reproducibility(config.seed)
    torch.cuda.reset_peak_memory_stats()

    model, tokenizer, resolved_revision = load_model_and_tokenizer(
        config, model_path, local_files_only
    )
    if model.config.model_type != EXPECTED_MODEL_TYPE:
        raise RuntimeError(f"Expected model_type qwen3, got {model.config.model_type}")
    if model.config.num_hidden_layers != EXPECTED_NUM_LAYERS:
        raise RuntimeError(
            f"Expected {EXPECTED_NUM_LAYERS} layers, got {model.config.num_hidden_layers}"
        )
    if model.config.hidden_size != EXPECTED_HIDDEN_SIZE:
        raise RuntimeError(
            f"Expected hidden size {EXPECTED_HIDDEN_SIZE}, got {model.config.hidden_size}"
        )
    if not tokenizer.chat_template:
        raise RuntimeError("Tokenizer has no chat template")

    template_hash = stable_hash({"chat_template": tokenizer.chat_template})
    layer_numbers = config.activations.layer_numbers(model.config.num_hidden_layers)
    device = torch.device("cuda:0")
    records = []
    for fixture in config.fixtures:
        print(f"[smoke] processing {fixture.fixture_id}", flush=True)
        records.append(
            process_fixture(
                fixture,
                config,
                model,
                tokenizer,
                device,
                template_hash,
                layer_numbers,
                cache_dir,
                implementation_hash,
            )
        )

    checks = validate_prompt_records(
        records,
        expected_fixture_count=len(config.fixtures),
        expected_channel_names=set(config.logit_monitor.channels),
        expected_activation_shape=(len(layer_numbers), model.config.hidden_size),
    )
    gpu_properties = torch.cuda.get_device_properties(0)
    manifest = {
        "schema_version": config.schema_version,
        "status": "passed",
        "started_at_utc": started_at,
        "completed_at_utc": utc_now(),
        "config": {
            "path": str(config_path.resolve()),
            "sha256": file_hash(config_path),
            "seed": config.seed,
        },
        "code": {
            "implementation_sha256": implementation_hash,
            "source_tree_sha256": source_tree_hash,
            "source_file_sha256": source_hashes,
            "uv_lock_sha256": lock_hash,
        },
        "model": {
            "id": config.model.model_id,
            "requested_revision": config.model.revision,
            "resolved_revision": resolved_revision,
            "weights_source": str(model_path) if model_path else config.model.model_id,
            "dtype": config.model.dtype,
            "attention_implementation": config.model.attention_implementation,
            "parameter_count": int(model.num_parameters()),
            "num_hidden_layers": int(model.config.num_hidden_layers),
            "hidden_size": int(model.config.hidden_size),
        },
        "instruments": {
            "activations": {
                "layer_numbers_one_based": list(layer_numbers),
                "zero_based_hook_indices": [number - 1 for number in layer_numbers],
                "pooling": list(config.activations.pooling),
                "token_scope": config.activations.token_scope,
            },
            "logit_monitor": {
                "setting": "k=0_start_of_cot",
                "enable_thinking": config.model.enable_thinking,
                "conditioned_cot_prefix": config.logit_monitor.cot_prefix,
                "score_includes_cot_prefix": False,
                "channels": config.logit_monitor.channels,
            },
        },
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "chat_template_sha256": template_hash,
            "expected_generation_suffix": EXPECTED_GENERATION_SUFFIX,
            "vocab_size": len(tokenizer),
        },
        "runtime": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "accelerate": package_version("accelerate"),
            "safetensors": package_version("safetensors"),
            "numpy": package_version("numpy"),
            "cuda_runtime": torch.version.cuda,
            "gpu_name": gpu_properties.name,
            "gpu_compute_capability": f"{gpu_properties.major}.{gpu_properties.minor}",
            "gpu_total_memory_bytes": gpu_properties.total_memory,
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
            "slurm": {
                name: os.environ[name]
                for name in (
                    "SLURM_JOB_ID",
                    "SLURM_JOB_NAME",
                    "SLURM_JOB_PARTITION",
                    "SLURM_JOB_ACCOUNT",
                )
                if name in os.environ
            },
        },
        "cache": {
            "root": str(cache_dir.resolve()),
            "activation_entries_written": len(records),
            "logit_monitor_entries_written": len(records),
        },
        "checks": checks,
        "fixture_diagnostics": class_diagnostics(records),
        "prompts": records,
        "scientific_scope": (
            "Synthetic fixtures validate mechanics only. They are not analysis data, do not "
            "train a probe, and no separation diagnostic is a pass criterion."
        ),
    }
    output_path = output_dir / "manifest.json"
    atomic_write_json(output_path, manifest)
    del model
    torch.cuda.empty_cache()
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional pre-staged local snapshot directory",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Forbid network access while loading weights/tokenizer",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        manifest_path = run_smoke(
            config_path=args.config,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            model_path=args.model_path,
            local_files_only=args.local_files_only,
        )
    except BaseException as exc:
        failure_path = args.output_dir / "failure.json"
        atomic_write_json(
            failure_path,
            {
                "status": "failed",
                "failed_at_utc": utc_now(),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        print(f"[smoke] FAILED; details: {failure_path}", file=sys.stderr, flush=True)
        raise
    print(f"[smoke] PASSED; manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
