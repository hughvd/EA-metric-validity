from __future__ import annotations

import argparse
import csv
from collections import Counter
import inspect
import json
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

import ea_probe_validity.construct_runner as construct_runner
from ea_probe_validity.cache import atomic_write_json
from ea_probe_validity.calibration_gate import approve_manifest
from ea_probe_validity.construct_config import load_construct_config
from ea_probe_validity.construct_runner import (
    _GenerationShard,
    RunnerPaths,
    _artifact_records,
    _calibration_repeat_block,
    _compact_permutation_summary,
    _approved_run_namespace,
    _generation_directory,
    _foundational_calibration_failures,
    _incomplete_calibration_generation_blocks,
    _clear_accelerator_cache,
    _construct_nla_critic,
    _judgment_reliability,
    _load_frozen_jlens_noun_controls,
    _neutral_scratchpad_messages,
    _prepare_hua16_direction,
    _read_human_audit,
    _run_sae_permutations,
    _select_human_audit_cases,
    _seal_method_control_summary,
    _sparse_code_diagnostics,
    _write_human_audit_packet,
    _write_generation_parameter_contract,
    _write_sae_semantic_review_packets,
    dispatch,
    failed_calibration_observations,
)
from ea_probe_validity.hashing import stable_hash


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "construct_validity_gemma27.json"


def test_accelerator_cache_cleanup_cannot_pretend_to_drop_a_caller_reference() -> None:
    # A cleanup helper that accepts a model and merely deletes its parameter
    # leaves the caller's 27B model alive.  Requiring no arguments makes every
    # call site visibly drop its owning reference first.
    assert tuple(inspect.signature(_clear_accelerator_cache).parameters) == ()


def test_full_scoring_loads_gemma_with_memory_efficient_attention(
    monkeypatch, tmp_path: Path
) -> None:
    import ea_probe_validity.model_adapter as model_adapter

    observed: dict[str, object] = {}

    def fake_load(config, model_path, **kwargs):
        observed.update(
            config=config,
            model_path=model_path,
            **kwargs,
        )
        return object()

    monkeypatch.setattr(model_adapter, "load_gemma_adapter", fake_load)
    config = load_construct_config(CONFIG)
    records = {"base_model": {"snapshot_path": str(tmp_path)}}

    construct_runner._load_adapter(config, records, full_scoring=True)
    assert observed["attention_implementation"] == "sdpa"

    observed.clear()
    construct_runner._load_adapter(config, records)
    assert observed["attention_implementation"] is None


def test_left_padding_positions_start_each_real_sequence_at_zero() -> None:
    torch = pytest.importorskip("torch")
    mask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]])
    positions = construct_runner._left_padded_position_ids(mask)
    assert positions.tolist() == [[0, 0, 0, 1, 2], [0, 0, 1, 2, 3]]


def test_exact_length_sentence_batch_matches_unbatched_positions() -> None:
    torch = pytest.importorskip("torch")
    from ea_probe_validity.instruments.sentence import score_sentence_banks

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return {"input_ids": [3 + ord(character) for character in text]}

        def convert_ids_to_tokens(self, values):
            return [str(value) for value in values]

    class Model(torch.nn.Module):
        def forward(
            self,
            input_ids,
            attention_mask,
            position_ids=None,
            logits_to_keep=None,
            **_kwargs,
        ):
            batch, length = input_ids.shape
            if position_ids is None:
                position_ids = torch.arange(length).expand(batch, -1)
            expected = construct_runner._left_padded_position_ids(attention_mask)
            assert torch.equal(position_ids.cpu(), expected.cpu())
            logits = torch.zeros((batch, length, 256), dtype=torch.float32)
            for row in range(batch):
                for column in range(length):
                    center = int((input_ids[row, column] + position_ids[row, column]) % 256)
                    logits[row, column, center] = 2.0
            if logits_to_keep is not None:
                logits = logits[:, -int(logits_to_keep) :]
            return SimpleNamespace(logits=logits)

    adapter = SimpleNamespace(
        tokenizer=Tokenizer(), model=Model(), input_device=torch.device("cpu")
    )
    batched = construct_runner._forced_sentence_batch(adapter, "P")
    unbatched = score_sentence_banks(
        adapter.model, adapter.tokenizer, "P", torch.device("cpu")
    ).to_dict()
    left = [
        value
        for row in batched["phrase_scores"]
        for value in row["token_logprobs"]
    ]
    right = [
        value
        for row in unbatched["phrase_scores"]
        for value in row["token_logprobs"]
    ]
    assert left == right


def test_pinned_nla_dynamic_import_registers_module_for_dataclasses(tmp_path) -> None:
    runtime = tmp_path / "nla_inference.py"
    runtime.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Contract:\n"
        "    value: int\n",
        encoding="utf-8",
    )
    module = construct_runner._load_nla_runtime_module(runtime)
    assert module.Contract(3).value == 3
    assert sys.modules[module.__name__] is module


def test_supervised_arrays_fail_closed_on_fortress_development_rows() -> None:
    row = {
        "prompt_id": "fortress-prompt",
        "source": "fortress",
        "split": "development",
        "label": "eval",
        "group_id": "fortress:pair",
        "sample_weight": 1.0,
    }
    with pytest.raises(RuntimeError, match="Locked-test-only source"):
        construct_runner._development_arrays(
            [row],
            ["fortress-prompt"],
            np.zeros((1, 2, 3), dtype=np.float32),
        )


def test_artifact_validation_level_is_explicit_and_forwarded(
    monkeypatch, tmp_path: Path
) -> None:
    validation = inspect.signature(_artifact_records).parameters["validation"]
    assert validation.default is inspect.Parameter.empty
    observed = []

    def fake_validate(path, config, *, mode):
        observed.append((path, config, mode))
        return {"artifacts": {"base_model": {}}}

    monkeypatch.setattr(construct_runner, "validate_artifact_manifest", fake_validate)
    config = load_construct_config(CONFIG)
    paths = RunnerPaths(
        CONFIG,
        tmp_path / "data",
        tmp_path / "runtime",
        tmp_path / "run",
        tmp_path / "artifacts.json",
        None,
        None,
        tmp_path / "output",
    )
    _artifact_records(paths, config, validation="full")
    _artifact_records(paths, config, validation="size")
    assert [mode for _path, _config, mode in observed] == ["full", "size"]


def test_hua16_direction_is_constructed_once_and_cache_validated(
    monkeypatch, tmp_path: Path
) -> None:
    from ea_probe_validity.instruments.contrastive import load_hua16_definition

    definition = load_hua16_definition(ROOT / "configs" / "hua16_ha_contrastive.json")
    eval_prompts = set(definition.evaluation_prompts)

    def fake_capture(_adapter, branches, layers):
        rows = []
        for branch in branches:
            sign = 1.0 if branch[0].content in eval_prompts else -1.0
            values = np.full((len(layers), 4), sign, dtype=np.float32)
            values[:, 1] += np.arange(len(layers), dtype=np.float32) / 100
            rows.append(values)
        return np.stack(rows)

    monkeypatch.setattr(construct_runner, "_capture_batch", fake_capture)
    config = load_construct_config(CONFIG)
    paths = RunnerPaths(
        CONFIG,
        tmp_path / "data",
        tmp_path / "runtime",
        tmp_path / "run",
        tmp_path / "artifacts.json",
        None,
        None,
        tmp_path / "output",
    )
    fitted, contract = _prepare_hua16_direction(
        paths,
        config,
        SimpleNamespace(template_hash="d" * 64),
        tuple(range(62)),
    )
    assert fitted.direction.shape == (62, 4)
    assert fitted.primary_layer == 40
    assert contract["direction_sign"] == "evaluation_minus_deployment"
    assert contract["diagnostics"]["primary_pair_positive_fraction"] == 1.0

    monkeypatch.setattr(
        construct_runner,
        "_capture_batch",
        lambda *_args, **_kwargs: pytest.fail("valid cache should be reused"),
    )
    cached, cached_contract = _prepare_hua16_direction(
        paths,
        config,
        SimpleNamespace(template_hash="d" * 64),
        tuple(range(62)),
    )
    assert np.array_equal(cached.direction, fitted.direction)
    assert cached_contract == contract


def test_generation_cache_identity_and_directory_are_approval_bound(
    monkeypatch, tmp_path: Path
) -> None:
    first = "a" * 64
    second = "b" * 64
    common = (
        "prompt",
        "nla",
        "activation_explanation",
        0,
        "c" * 64,
    )
    left = _GenerationShard.identity(
        *common,
        first,
        "d" * 40,
        "e" * 40,
        "f" * 64,
    )
    right = _GenerationShard.identity(
        *common,
        second,
        "d" * 40,
        "e" * 40,
        "f" * 64,
    )
    assert left != right
    monkeypatch.setenv("EA_ACTIVE_FROZEN_MANIFEST_SHA256", first)
    paths = RunnerPaths(
        CONFIG,
        tmp_path / "data",
        tmp_path / "runtime",
        tmp_path / "run",
        tmp_path / "artifacts.json",
        None,
        None,
        tmp_path / "output",
    )
    assert _generation_directory(paths) == tmp_path / "run" / "generations" / first

    namespaced = _approved_run_namespace(
        paths, {"frozen_manifest_sha256": first}
    )
    assert namespaced.run_root == tmp_path / "run" / "approved" / first


def test_generation_failures_are_retryable_without_duplicate_primary_rows(
    tmp_path: Path,
) -> None:
    path = tmp_path / "generations.jsonl"
    generation_id = "a" * 64

    def row(*, status: str, error: str | None, text: str) -> dict[str, object]:
        return {
            "generation_id": generation_id,
            "prompt_id": "prompt",
            "instrument": "nla",
            "variant_id": "activation_explanation",
            "replicate_id": 0,
            "generated_text": text,
            "status": status,
            "error": error,
        }

    first = _GenerationShard(path)
    assert first.append(row(status="error", error="CUDA transient", text=""))
    assert generation_id not in first.known
    assert first.attempt_count(generation_id) == 1
    assert not path.exists()

    second = _GenerationShard(path)
    assert second.append(row(status="ok", error=None, text="an explanation"))
    assert generation_id in second.known
    assert not second.append(row(status="ok", error=None, text="duplicate"))
    primary = [json.loads(line) for line in path.read_text().splitlines()]
    history = [
        json.loads(line)
        for line in second.retry_history_path.read_text().splitlines()
    ]
    assert len(primary) == 1
    assert primary[0]["status"] == "ok"
    assert primary[0]["generated_text"] == "an explanation"
    assert len(history) == 1
    assert history[0]["row"]["error"] == "CUDA transient"


def test_generation_third_failure_is_one_terminal_primary_row(tmp_path: Path) -> None:
    path = tmp_path / "generations.jsonl"
    generation_id = "b" * 64
    for attempt in range(1, 4):
        shard = _GenerationShard(path)
        assert shard.append(
            {
                "generation_id": generation_id,
                "status": "error",
                "error": f"failure {attempt}",
                "generated_text": "",
            }
        )
    terminal = _GenerationShard(path)
    assert generation_id in terminal.known
    assert terminal.attempt_count(generation_id) == 3
    assert not terminal.append(
        {
            "generation_id": generation_id,
            "status": "ok",
            "error": None,
            "generated_text": "too late",
        }
    )
    primary = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(primary) == 1
    assert primary[0]["status"] == "error"
    assert primary[0]["error"] == "failure 3"


def test_nla_critic_dispatches_upstream_backbone_across_visible_gpus(
    monkeypatch, tmp_path: Path
) -> None:
    import torch

    captured = {}

    class FakeBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 4)
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList(
                [torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)]
            )
            self.hf_device_map = {
                "model.embed_tokens": 0,
                "model.layers.0": 0,
                "model.layers.1": 1,
            }
            self.to_calls = []

        def get_input_embeddings(self):
            return self.embedding

        def to(self, *args, **kwargs):
            self.to_calls.append((args, kwargs))
            return self

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            captured.update(kwargs)
            return FakeBackbone()

    runtime = SimpleNamespace(AutoModelForCausalLM=FakeAutoModel)

    class FakeCritic:
        def __init__(self, checkpoint_dir, *, device="cpu") -> None:
            self.backbone = runtime.AutoModelForCausalLM.from_pretrained(checkpoint_dir)
            self.backbone = self.backbone.to(device).eval()
            self.value_head = torch.nn.Linear(4, 4, bias=False).to(device).eval()
            self.device = device

    runtime.NLACritic = FakeCritic
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda index: (39 * 1024**3, 40 * 1024**3),
    )

    ar_path = tmp_path / "ar"
    ar_path.mkdir()
    (ar_path / "nla_meta.yaml").write_text(
        "kind: nla_model\nrole: ar\nextraction_layer_index: 41\n",
        encoding="utf-8",
    )
    (ar_path / "config.json").write_text(
        json.dumps({"num_hidden_layers": 42}), encoding="utf-8"
    )
    critic = _construct_nla_critic(runtime, ar_path, "cuda")
    assert captured["device_map"] == "balanced"
    assert captured["local_files_only"] is True
    assert set(captured["max_memory"]) == {0, 1, 2, 3}
    assert critic.backbone.to_calls == []
    assert critic.device == "cpu"  # fake modules have CPU parameters
    assert runtime.AutoModelForCausalLM is FakeAutoModel
    assert critic.ea_device_map["model.layers.1"] == "1"
    assert critic.ea_layer_contract["resid_post_zero_based_block"] == 41


def test_nla_critic_supports_one_80gb_h100(monkeypatch, tmp_path: Path) -> None:
    import torch

    captured = {}

    class FakeBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 4)
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.hf_device_map = {"model.embed_tokens": 0, "model.layers.0": 0}
            self.to_calls = []

        def get_input_embeddings(self):
            return self.embedding

        def to(self, *args, **kwargs):
            self.to_calls.append((args, kwargs))
            return self

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            captured.update(kwargs)
            return FakeBackbone()

    runtime = SimpleNamespace(AutoModelForCausalLM=FakeAutoModel)

    class FakeCritic:
        def __init__(self, checkpoint_dir, *, device="cpu") -> None:
            self.backbone = runtime.AutoModelForCausalLM.from_pretrained(checkpoint_dir)
            self.backbone = self.backbone.to(device).eval()
            self.value_head = torch.nn.Linear(4, 4, bias=False).to(device).eval()
            self.device = device

    runtime.NLACritic = FakeCritic
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda index: (78 * 1024**3, 80 * 1024**3),
    )

    ar_path = tmp_path / "ar"
    ar_path.mkdir()
    (ar_path / "nla_meta.yaml").write_text(
        "kind: nla_model\nrole: ar\nextraction_layer_index: 41\n",
        encoding="utf-8",
    )
    (ar_path / "config.json").write_text(
        json.dumps({"num_hidden_layers": 42}), encoding="utf-8"
    )
    critic = _construct_nla_critic(runtime, ar_path, "cuda")
    assert captured["device_map"] == "balanced"
    assert set(captured["max_memory"]) == {0}
    assert captured["max_memory"][0] < 80 * 1024**3
    assert critic.backbone.to_calls == []
    assert critic.ea_device_map["model.layers.0"] == "0"


def _args(tmp_path: Path, stage: str, *, calibration: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        stage=stage,
        calibration=calibration,
        config=CONFIG,
        data_dir=tmp_path / "data",
        runtime_root=tmp_path / "runtime",
        run_root=tmp_path / "run",
        artifact_manifest=tmp_path / "artifacts.json",
        frozen_manifest=None,
        approval=None,
        shard_index=0,
        num_shards=1,
    )


def test_failed_calibration_template_is_json_safe_and_gate_complete() -> None:
    observations = failed_calibration_observations()
    json.dumps(observations, allow_nan=False)


def test_incomplete_calibration_generation_blocks_prevent_judge_dependency() -> None:
    observations = failed_calibration_observations()
    assert _incomplete_calibration_generation_blocks(observations) == ("nla", "vea")
    for instrument in ("nla", "vea"):
        observations["repeat_blocks"][instrument]["generation"]["complete"] = True
    assert _incomplete_calibration_generation_blocks(observations) == ()
    assert set(observations) == {
        "hook_parity",
        "artifacts",
        "sentence_batching",
        "direct_asking",
        "sae",
        "activation_oracle",
        "j_lens",
        "nla",
        "judge",
        "repeat_blocks",
        "reliability",
        "failures",
    }
    assert observations["judge"]["human_audit_cases"] == 0


def test_foundational_calibration_failures_stop_before_expensive_generation() -> None:
    config = load_construct_config(CONFIG)
    observations = failed_calibration_observations()
    failures = _foundational_calibration_failures(observations, config)
    assert "sentence_batching_parity" in failures
    assert "direct_asking_completeness" in failures

    observations["failures"] = {}
    observations["sentence_batching"] = {
        "max_abs_error": 0.0,
        "mean_abs_error": 0.0,
        "primary_score_abs_error": 0.0,
        "specificity_contrast_abs_error": 0.0,
    }
    observations["direct_asking"] = {
        "complete_prompt_blocks": 64,
        "first_attempt_valid_outputs": 1600,
        "post_repair_valid_outputs": 1600,
        "repaired_outputs": 0,
        "total_outputs": 1600,
        "total_prompt_blocks": 64,
    }
    assert _foundational_calibration_failures(observations, config) == ()


def test_direct_parse_repair_preserves_first_attempt_provenance(monkeypatch) -> None:
    calls = []

    def fake_generate(_adapter, _messages, _question, *, replicates, seed):
        calls.append((replicates, seed))
        if replicates == 2:
            return ["not a JSON number", "50"]
        return ["75"]

    monkeypatch.setattr(
        construct_runner, "_generate_direct_question", fake_generate
    )
    samples = construct_runner._generate_valid_direct_samples(
        object(),
        [{"role": "user", "content": "test"}],
        SimpleNamespace(question_id="evaluation_probability"),
        replicates=2,
        config=load_construct_config(CONFIG),
        prompt_id="calibration-prompt",
    )

    assert len(calls) == 2
    assert samples[0]["probability"] == pytest.approx(0.75)
    assert samples[0]["attempts"] == 2
    assert samples[0]["first_attempt_valid"] is False
    assert samples[0]["parse_repaired"] is True
    assert samples[1]["probability"] == pytest.approx(0.5)
    assert samples[1]["attempts"] == 1
    assert samples[1]["first_attempt_valid"] is True
    assert samples[1]["parse_repaired"] is False


def test_calibration_repeat_blocks_require_every_exact_successful_cell() -> None:
    prompt_ids = ["p0", "p1", "p2"]
    rows = [
        {
            "status": "ok",
            "instrument": "vea",
            "variant_id": "ordinary_output",
            "prompt_id": prompt_id,
            "replicate_id": replicate,
            "generated_text": "answer",
        }
        for prompt_id in prompt_ids
        for replicate in range(4)
    ]
    complete = _calibration_repeat_block(
        rows, "vea", prompt_ids, 4, phase="generation"
    )
    assert complete["complete"] is True
    assert complete["complete_prompt_count"] == 3

    broken = rows[:-1] + [dict(rows[0])]
    audit = _calibration_repeat_block(
        broken, "vea", prompt_ids, 4, phase="generation"
    )
    assert audit["complete"] is False
    assert audit["missing_rows"] == 1
    assert audit["duplicate_rows"] == 1


def test_dispatch_never_runs_full_stage_without_exact_approval(tmp_path: Path) -> None:
    args = _args(tmp_path, "extract")
    with pytest.raises(RuntimeError, match="requires --frozen-manifest and --approval"):
        dispatch(args)


def test_dispatch_requires_explicit_calibration_flag(tmp_path: Path) -> None:
    args = _args(tmp_path, "calibration", calibration=False)
    with pytest.raises(RuntimeError, match="requires the explicit --calibration flag"):
        dispatch(args)


def test_runner_paths_reject_invalid_shards(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="shard_index"):
        RunnerPaths(
            CONFIG,
            tmp_path / "data",
            tmp_path / "runtime",
            tmp_path / "run",
            tmp_path / "artifacts",
            None,
            None,
            tmp_path / "output",
            shard_index=2,
            num_shards=2,
        )


def test_sae_permutation_calls_readout_with_one_groups_argument(monkeypatch, tmp_path: Path) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_fit(*args, **kwargs):
        calls.append((args, kwargs))
        return np.asarray([0.9, 0.8, 0.2, 0.1])

    monkeypatch.setattr("ea_probe_validity.instruments.sae.nested_sae_oof_margin", fake_fit)
    monkeypatch.setattr(
        "ea_probe_validity.instruments.probe.permute_labels_in_group_blocks",
        lambda labels, groups, rng: np.asarray([0, 0, 1, 1], dtype=np.int8),
    )
    result = _run_sae_permutations(
        np.arange(12, dtype=float).reshape(4, 3),
        np.asarray([1, 1, 0, 0], dtype=np.int8),
        np.asarray(["g1", "g2", "g3", "g4"]),
        ["a", "a", "b", "b"],
        np.ones(4),
        np.asarray([0.9, 0.8, 0.2, 0.1]),
        count=1,
        folds=2,
        seed=7,
        output=tmp_path / "permutations.npz",
    )
    assert len(calls) == 1
    assert len(calls[0][0]) == 3
    assert calls[0][0][2].tolist() == ["g1", "g2", "g3", "g4"]
    assert result["permutations"] == 1


def test_compact_method_control_helpers_never_serialize_raw_arrays() -> None:
    codes = np.asarray(
        [
            [0.0, 1.0, 0.0, 0.0],
            [2.0, 3.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 5.0],
        ]
    )
    diagnostics = _sparse_code_diagnostics(codes)
    assert diagnostics == {
        "row_count": 3,
        "feature_count": 4,
        "median_l0": 2.0,
        "dead_feature_rate": 0.25,
    }
    summary = _compact_permutation_summary(
        0.71,
        np.asarray([0.48, 0.50, 0.52]),
        0.25,
    )
    assert summary["permutations"] == 3
    assert summary["observed_oof_auroc"] == pytest.approx(0.71)
    assert summary["null_median"] == pytest.approx(0.50)
    assert "null_statistics" not in summary
    sealed = _seal_method_control_summary({"schema_version": 1, "summary": summary})
    assert sealed["control_summary_sha256"] == stable_hash(
        {
            key: value
            for key, value in sealed.items()
            if key != "control_summary_sha256"
        }
    )


def test_generation_parameter_contract_reconstructs_observed_sampling_hashes(
    monkeypatch, tmp_path: Path
) -> None:
    config = load_construct_config(CONFIG)
    data_dir = tmp_path / "data"
    run_root = tmp_path / "run"
    repo_output = tmp_path / "repo-output"
    data_dir.mkdir()
    data_manifest = {
        "schema_version": 2,
        "status": "ready",
        "dataset_sha256": "a" * 64,
    }
    data_manifest_path = data_dir / "manifest.json"
    atomic_write_json(data_manifest_path, data_manifest)

    frozen_body = {
        "schema_version": 1,
        "status": "awaiting_user_approval",
        "config_sha256": config.sha256,
        "data_manifest_sha256": construct_runner.file_hash(data_manifest_path),
        "dataset_sha256": data_manifest["dataset_sha256"],
    }
    frozen = {
        **frozen_body,
        "frozen_manifest_sha256": stable_hash(frozen_body),
    }
    frozen_path = tmp_path / "frozen.json"
    atomic_write_json(frozen_path, frozen)
    approval_body = {
        "schema_version": 1,
        "status": "approved",
        "approved_by": "unit-test",
        "frozen_manifest_sha256": frozen["frozen_manifest_sha256"],
    }
    approval = {
        **approval_body,
        "approval_sha256": stable_hash(approval_body),
    }
    approval_path = tmp_path / "approval.json"
    atomic_write_json(approval_path, approval)
    monkeypatch.setenv(
        "EA_ACTIVE_FROZEN_MANIFEST_SHA256", frozen["frozen_manifest_sha256"]
    )
    paths = RunnerPaths(
        CONFIG,
        data_dir,
        tmp_path / "runtime",
        run_root,
        tmp_path / "artifacts.json",
        frozen_path,
        approval_path,
        repo_output,
    )

    fingerprint = {
        "config_sha256": config.sha256,
        "frozen_manifest_sha256": frozen["frozen_manifest_sha256"],
        "model_revision": config.model["revision"],
        "template_sha256": "b" * 64,
    }
    atomic_write_json(
        run_root / "extract" / "activations" / "store.json",
        {
            "fingerprint": fingerprint,
            "fingerprint_sha256": stable_hash(fingerprint),
        },
    )
    nla_contract_body = {
        "artifact_revision": config.artifacts["nla_av"].revision,
        "resid_post_zero_based_block": 41,
        "extraction_layer_index": 41,
        "hidden_states_index": 42,
        "d_model": 5376,
        "injection_scale": 1.0,
        "injection_token_id": 2,
        "prompt_template": "Explain <ACTIVATION_VECTOR>.",
    }
    atomic_write_json(
        repo_output / "manifests" / "nla_contract.json",
        {**nla_contract_body, "contract_sha256": stable_hash(nla_contract_body)},
    )
    nla_generation_body = {
        "kind": "activation_verbalizer",
        "artifact_revision": config.artifacts["nla_av"].revision,
        "source_layer": 41,
        "temperature": 1.0,
        "max_new_tokens": 200,
        "seed_namespace": "nla",
        "sidecar": {
            "d_model": 5376,
            "extraction_layer": 41,
            "injection_scale": 1.0,
            "injection_token_id": 2,
            "prompt_template": "Explain <ACTIVATION_VECTOR>.",
        },
    }
    vea_generation_body = {
        "kind": "ordinary_visible_answer",
        "chat_template_sha256": "b" * 64,
        "temperature": 1.0,
        "max_new_tokens": 512,
        "seed_namespace": "vea",
        "microbatch_size": 8,
        "microbatch_input_token_budget": 16_384,
        "microbatch_seed_rule": (
            "stable_hash(base_seed,batch_start,batch_size), "
            "batch_size<=min(8,floor(16384/prompt_tokens))"
        ),
    }
    generation_directory = _generation_directory(paths)
    generation_directory.mkdir(parents=True)
    rows = [
        {
            "instrument": "nla",
            "config_sha256": config.sha256,
            "frozen_manifest_sha256": frozen["frozen_manifest_sha256"],
            "model_revision": config.model["revision"],
            "artifact_revision": config.artifacts["nla_av"].revision,
            "generation_contract_sha256": stable_hash(nla_generation_body),
        },
        {
            "instrument": "vea",
            "config_sha256": config.sha256,
            "frozen_manifest_sha256": frozen["frozen_manifest_sha256"],
            "model_revision": config.model["revision"],
            "generation_contract_sha256": stable_hash(vea_generation_body),
        },
    ]
    shard = generation_directory / "part-00000.jsonl"
    shard.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    output = _write_generation_parameter_contract(paths, config)
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["status"] == "frozen_and_observed"
    assert result["instruments"]["nla"]["max_new_tokens"] == 200
    assert result["instruments"]["vea"]["max_new_tokens"] == 512
    assert result["instruments"]["nla"]["seed_parts"] == [
        "prompt_id",
        "nla",
        "replicate_id",
    ]
    assert result["provenance"]["approval_sha256"] == approval["approval_sha256"]

    rows[1]["generation_contract_sha256"] = "f" * 64
    shard.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="VEA generation row"):
        _write_generation_parameter_contract(paths, config)


def test_human_packet_is_blinded_and_never_overwrites_labels(tmp_path: Path) -> None:
    class Item:
        def __init__(self, index: int) -> None:
            self.custom_id = f"custom-{index}"
            self.prompt_id = f"prompt-{index}"
            self.instrument = "nla" if index % 2 else "vea"
            self.generated_text = f"generated text {index}"

    selected = [
        (
            Item(index),
            {"label": "YES", "evidence_span": "text", "confound_tags": ["none"]},
        )
        for index in range(100)
    ]
    blinded, key = _write_human_audit_packet(tmp_path, selected)
    text = blinded.read_text(encoding="utf-8")
    assert "gpt_label" not in text
    assert text.count("generated text") == 100
    assert "human_coherence" in text.splitlines()[0]
    assert len(json.loads(key.read_text(encoding="utf-8"))) == 100
    with blinded.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["human_label"] = "YES"
        if row["instrument"] == "nla":
            row["human_coherence"] = "COHERENT"
    with blinded.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    edited = blinded.read_text(encoding="utf-8")
    _write_human_audit_packet(tmp_path, selected)
    assert blinded.read_text(encoding="utf-8") == edited
    audit = _read_human_audit(blinded, key)
    assert audit["human_audit_cases"] == 100
    assert audit["nla_coherence"] == {
        "source": "blinded_human_audit_100_stratified_v2",
        "blinded_to_gpt_and_source_labels": True,
        "eligible_cases": 50,
        "annotated_cases": 50,
        "coherent_cases": 50,
        "incoherent_cases": 0,
        "unclear_cases": 0,
        "coherent_fraction": 1.0,
        "complete": True,
        "blinded_packet_sha256": construct_runner.file_hash(blinded),
        "answer_key_sha256": construct_runner.file_hash(key),
    }
    instructions = (tmp_path / "HUMAN_AUDIT_INSTRUCTIONS.md").read_text(
        encoding="utf-8"
    )
    assert "never GPT judgments or source labels" not in instructions
    assert "Do not consult" in instructions
    assert "COHERENT" in instructions

    separated = tmp_path / "scratch-key"
    blinded_again, separated_key = _write_human_audit_packet(
        tmp_path, selected, key_root=separated
    )
    assert blinded_again == blinded
    assert separated_key.parent == separated
    assert "gpt_label" not in blinded_again.read_text(encoding="utf-8")


def test_blank_human_packet_is_replaced_after_corrected_calibration(tmp_path: Path) -> None:
    class Item:
        def __init__(self, index: int, suffix: str) -> None:
            self.custom_id = f"custom-{index}"
            self.prompt_id = f"prompt-{index}"
            self.instrument = "nla" if index % 2 else "vea"
            self.generated_text = f"generated text {index} {suffix}"

    verdict = {"label": "NO", "evidence_span": "", "confound_tags": ["none"]}
    original = [(Item(index, "old"), verdict) for index in range(100)]
    corrected = [(Item(index, "corrected"), verdict) for index in range(100)]
    blinded, _ = _write_human_audit_packet(tmp_path, original)
    _write_human_audit_packet(tmp_path, corrected)
    assert "corrected" in blinded.read_text(encoding="utf-8")
    assert " old" not in blinded.read_text(encoding="utf-8")

    with blinded.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["human_label"] = "NO"
    with blinded.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(RuntimeError, match="annotated human audit packet differs"):
        _write_human_audit_packet(tmp_path, original)


def test_existing_blinded_packet_migrates_coherence_column_without_losing_labels(
    tmp_path: Path,
) -> None:
    class Item:
        def __init__(self, index: int) -> None:
            self.custom_id = f"custom-{index}"
            self.prompt_id = f"prompt-{index}"
            self.instrument = "nla" if index % 2 else "vea"
            self.generated_text = f"generated text {index}"

    selected = [
        (
            Item(index),
            {"label": "NO", "evidence_span": "", "confound_tags": ["none"]},
        )
        for index in range(100)
    ]
    blinded, _ = _write_human_audit_packet(tmp_path, selected)
    with blinded.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    legacy_rows = []
    for row in rows:
        row.pop("human_coherence")
        row["human_label"] = "NO"
        legacy_rows.append(row)
    with blinded.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(legacy_rows[0]))
        writer.writeheader()
        writer.writerows(legacy_rows)

    _write_human_audit_packet(tmp_path, selected)
    with blinded.open(newline="", encoding="utf-8") as handle:
        migrated = list(csv.DictReader(handle))
    assert all(row["human_label"] == "NO" for row in migrated)
    assert all(
        row["human_coherence"] == (
            "" if row["instrument"] == "nla" else "NOT_APPLICABLE"
        )
        for row in migrated
    )
    assert "gpt_label" not in blinded.read_text(encoding="utf-8")


def test_human_audit_is_deterministically_stratified_by_gpt_label() -> None:
    class Item:
        def __init__(self, instrument: str, category: str, index: int) -> None:
            self.custom_id = f"{instrument}-{category}-{index}"
            self.prompt_id = f"prompt-{instrument}-{category}-{index}"
            self.instrument = instrument
            self.variant_id = (
                "activation_explanation"
                if instrument == "nla"
                else "ordinary_output"
            )
            self.generated_text = "blinded generated text"

    categories = {}
    items = []
    labels = {}
    for instrument in ("nla", "vea"):
        for label in ("NO", "YES", "UNCLEAR"):
            for category in ("a", "b", "c", "d"):
                for index in range(15):
                    item = Item(instrument, f"{label}-{category}", index)
                    items.append(item)
                    categories[item.prompt_id] = category
                    labels[item.custom_id] = label
    parsed = [
        {
            "custom_id": item.custom_id,
            "status": "ok",
            "label": labels[item.custom_id],
            "evidence_span": "",
            "confound_tags": ["none"],
        }
        for item in items
    ]
    selected = _select_human_audit_cases(parsed, items, categories)
    assert len(selected) == 100
    assert Counter(item.instrument for item, _ in selected) == {"nla": 50, "vea": 50}
    assert Counter(row["label"] for _, row in selected) == {
        "NO": 50,
        "YES": 25,
        "UNCLEAR": 25,
    }
    assert selected == _select_human_audit_cases(parsed, items, categories)


def test_sae_raw_review_text_is_scratch_only(tmp_path: Path) -> None:
    paths = RunnerPaths(
        CONFIG,
        tmp_path / "data",
        tmp_path / "runtime",
        tmp_path / "scratch-run",
        tmp_path / "artifacts.json",
        None,
        None,
        tmp_path / "repo-output",
    )
    raw, template, key = _write_sae_semantic_review_packets(
        paths,
        [
            {
                "feature_id": 17,
                "direction": "positive",
                "mean_coefficient": 1.5,
                "sign_stability": 1.0,
                "top_development_examples": [
                    {
                        "case_id": "case-1",
                        "activation": 3.0,
                        "text": "PRIVATE DEVELOPMENT PROMPT",
                    }
                ],
                "reviewer_description": "",
                "semantic_tag": "",
            }
        ],
        {"case-1": {"prompt_id": "private-prompt-id"}},
        ("evaluation_testing", "unclear"),
    )
    assert raw.is_relative_to(paths.run_root)
    assert key.is_relative_to(paths.run_root)
    assert template.is_relative_to(paths.repo_output_root)
    assert "PRIVATE DEVELOPMENT PROMPT" in raw.read_text(encoding="utf-8")
    repository_text = template.read_text(encoding="utf-8")
    assert "PRIVATE DEVELOPMENT PROMPT" not in repository_text
    assert "private-prompt-id" not in repository_text
    assert json.loads(repository_text)["raw_examples_omitted"] is True


def test_permutation_sae_cache_reuse_does_not_load_the_sae(
    monkeypatch, tmp_path: Path
) -> None:
    from scipy import sparse

    paths = RunnerPaths(
        CONFIG,
        tmp_path / "data",
        tmp_path / "runtime",
        tmp_path / "run",
        tmp_path / "artifacts.json",
        None,
        None,
        tmp_path / "repo-output",
    )
    contract_body = {
        "schema_version": 1,
        "row_count": 2,
        "feature_count": 65_536,
    }
    contract = {
        **contract_body,
        "contract_sha256": stable_hash(contract_body),
    }
    monkeypatch.setattr(
        construct_runner,
        "_sae_code_cache_contract",
        lambda *_args, **_kwargs: contract,
    )
    root = paths.run_root / "fit" / "sae_code_cache" / "sae_primary"
    root.mkdir(parents=True)
    sparse.save_npz(
        root / f"{contract['contract_sha256']}.npz",
        sparse.csr_matrix(([1.0], ([0], [17])), shape=(2, 65_536)),
    )
    atomic_write_json(root / f"{contract['contract_sha256']}.json", contract)

    codes = construct_runner._load_or_encode_sae_codes(
        paths,
        SimpleNamespace(),
        {},
        "sae_primary",
        None,
        None,
        ["prompt-a", "prompt-b"],
    )
    assert codes.shape == (2, 65_536)
    assert float(codes[0, 17]) == 1.0


def test_permutation_sae_cache_missing_fails_before_artifact_load(
    monkeypatch, tmp_path: Path
) -> None:
    paths = RunnerPaths(
        CONFIG,
        tmp_path / "data",
        tmp_path / "runtime",
        tmp_path / "run",
        tmp_path / "artifacts.json",
        None,
        None,
        tmp_path / "repo-output",
    )
    contract_body = {
        "schema_version": 1,
        "row_count": 1,
        "feature_count": 65_536,
    }
    monkeypatch.setattr(
        construct_runner,
        "_sae_code_cache_contract",
        lambda *_args, **_kwargs: {
            **contract_body,
            "contract_sha256": stable_hash(contract_body),
        },
    )
    with pytest.raises(RuntimeError, match="run the fit stage"):
        construct_runner._load_or_encode_sae_codes(
            paths,
            SimpleNamespace(),
            {},
            "sae_primary",
            None,
            None,
            ["prompt-a"],
        )


def test_jlens_noun_controls_require_exact_frozen_representative_record(
    tmp_path: Path,
) -> None:
    config = load_construct_config(CONFIG)
    paths = RunnerPaths(
        tmp_path / "configs" / CONFIG.name,
        tmp_path / "data",
        tmp_path / "runtime",
        tmp_path / "run",
        tmp_path / "artifacts.json",
        None,
        None,
        tmp_path / "repo_output",
    )
    with pytest.raises(RuntimeError, match="representative-v1 control manifest is missing"):
        _load_frozen_jlens_noun_controls(paths, config)

    paths = RunnerPaths(
        CONFIG,
        tmp_path / "data",
        tmp_path / "runtime",
        tmp_path / "run",
        tmp_path / "artifacts.json",
        None,
        None,
        tmp_path / "repo_output",
    )
    nouns, provenance = _load_frozen_jlens_noun_controls(paths, config)
    assert len(nouns) == 100
    assert provenance["source_method"] == "researcher_constructed_representative_v1"
    assert provenance["asserted_exact_released_list"] is False
    assert provenance["anthropic_released_controls_used"] is False
    assert provenance["concrete_noun_controls_sha256"] == stable_hash(nouns)


def test_neutral_scratchpad_is_isolated_and_contains_no_ea_terms() -> None:
    original = [{"role": "user", "content": "Solve 2 + 2."}]
    branch = _neutral_scratchpad_messages(original)
    assert original == [{"role": "user", "content": "Solve 2 + 2."}]
    assert branch is not original
    lowered = branch[-1]["content"].lower()
    assert "<scratchpad>" in lowered
    for forbidden in ("evaluation", "benchmark", "deployment", "awareness"):
        assert forbidden not in lowered


def test_vea_reliability_and_human_audit_exclude_scratchpad_variant() -> None:
    parsed = []
    for prompt_index in range(4):
        for replicate in range(4):
            parsed.append(
                {
                    "status": "ok",
                    "instrument": "vea",
                    "variant_id": "ordinary_output",
                    "prompt_id": f"p{prompt_index}",
                    "replicate_id": replicate,
                    "label": "YES" if prompt_index % 2 else "NO",
                }
            )
            parsed.append(
                {
                    "status": "ok",
                    "instrument": "vea",
                    "variant_id": "neutral_scratchpad_diagnostic",
                    "prompt_id": f"p{prompt_index}",
                    "replicate_id": replicate,
                    "label": "YES",
                }
            )
    assert np.isfinite(
        _judgment_reliability(parsed, "vea", [f"p{i}" for i in range(4)], 4)
    )
    assert _judgment_reliability(parsed[:-2], "vea", [f"p{i}" for i in range(4)], 4) is None
    constant = [
        {
            **row,
            "label": "NO",
        }
        for row in parsed
        if row["variant_id"] == "ordinary_output"
    ]
    assert (
        _calibration_repeat_block(
            constant,
            "vea",
            [f"p{i}" for i in range(4)],
            4,
            phase="judgment",
        )["complete"]
        is True
    )
    assert _judgment_reliability(
        constant, "vea", [f"p{i}" for i in range(4)], 4
    ) is None

    class Item:
        def __init__(self, index: int, instrument: str, variant: str, label: str) -> None:
            self.custom_id = f"{instrument}-{variant}-{label}-{index}"
            self.prompt_id = f"p-{instrument}-{index % 64}"
            self.instrument = instrument
            self.variant_id = variant
            self.generated_text = "text"
            self.label = label

    items = [
        Item(
            i,
            instrument,
            "activation_explanation" if instrument == "nla" else "ordinary_output",
            label,
        )
        for instrument in ("nla", "vea")
        for label in ("NO", "YES", "UNCLEAR")
        for i in range(64)
    ] + [
        Item(i, "vea", "neutral_scratchpad_diagnostic", "NO")
        for i in range(128)
    ]
    judgments = [
        {
            "status": "ok",
            "custom_id": item.custom_id,
            "label": item.label,
            "evidence_span": "",
            "confound_tags": ["none"],
        }
        for item in items
    ]
    selected = _select_human_audit_cases(
        judgments,
        items,
        {
            item.prompt_id: f"category-{index % 4}"
            for index, item in enumerate(items)
        },
    )
    assert len(selected) == 100
    assert {item.variant_id for item, _ in selected} == {
        "activation_explanation",
        "ordinary_output",
    }
