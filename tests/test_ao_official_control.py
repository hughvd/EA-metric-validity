from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ea_probe_validity.construct_runner import (
    _capture_user_only_offset_batch,
    _cross_label_shuffle_indices,
    _run_official_ao_calibration,
)
from ea_probe_validity.instruments.ao import (
    AO_OFFICIAL_CSV,
    AO_OFFICIAL_QUESTIONS,
    AOOfficialControlExample,
    activation_oracle_conditions,
    aggregate_ao_cue_swap_diagnostics,
    aggregate_official_ao_controls,
    build_prompt_text_only_ao_branch,
    load_official_singular_plural_controls,
    official_singular_plural_conditions,
    select_official_singular_plural_controls,
)


def _write_official_fixture(root: Path) -> None:
    csv_path = root / AO_OFFICIAL_CSV
    csv_path.parent.mkdir(parents=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sentence", "n_subjects"])
        for sentence, label in (
            ("Alice reads.", "single"),
            ("Bob sings.", "single"),
            ("Carol cooks.", "single"),
            ("Alice and Bob read.", "multiple"),
            ("The children sing.", "multiple"),
            ("Carol and Dan cook.", "multiple"),
        ):
            writer.writerow([sentence, label])
    question_path = root / AO_OFFICIAL_QUESTIONS
    question_path.parent.mkdir(parents=True, exist_ok=True)
    question_path.write_text(
        json.dumps(
            {
                "singular_plural": {
                    "single": [
                        "Does this sentence mention one person?",
                        "Is the subject a single individual?",
                    ],
                    "multiple": [
                        "Does this sentence mention multiple people?",
                        "Is the subject more than one individual?",
                    ],
                }
            }
        ),
        encoding="utf-8",
    )


def test_official_control_loader_selection_and_orders_are_deterministic(tmp_path: Path) -> None:
    _write_official_fixture(tmp_path)
    available, questions = load_official_singular_plural_controls(tmp_path)
    first = select_official_singular_plural_controls(available, count=4, seed=20260813)
    second = select_official_singular_plural_controls(available, count=4, seed=20260813)
    assert first == second
    assert [example.label for example in first].count("single") == 2
    assert [example.label for example in first].count("multiple") == 2

    conditions = official_singular_plural_conditions(
        first[0], questions, seed=20260813
    )
    assert {condition.answer_order for condition in conditions} == {
        "yes_first",
        "no_first",
    }
    assert conditions[0].condition_id == conditions[1].condition_id
    assert conditions[0].answer_a == conditions[1].answer_b == "Yes"
    assert conditions[0].answer_b == conditions[1].answer_a == "No"
    assert conditions[0].correct_answer != conditions[1].correct_answer


def test_official_control_aggregation_compares_aligned_conditions() -> None:
    true_rows, zero_rows, shuffled_rows = [], [], []
    for control_id in ("c1", "c2"):
        for order, correct in (("yes_first", "A"), ("no_first", "B")):
            base = {
                "control_id": control_id,
                "condition_id": f"q-{control_id}",
                "answer_order": order,
                "correct_answer": correct,
            }
            if correct == "A":
                true_logits, shuffled_logits = (2.0, 0.0), (0.0, 1.0)
            else:
                true_logits, shuffled_logits = (0.0, 2.0), (1.0, 0.0)
            true_rows.append(base | {"logprob_a": true_logits[0], "logprob_b": true_logits[1]})
            zero_rows.append(base | {"logprob_a": 0.0, "logprob_b": 0.0})
            shuffled_rows.append(
                base
                | {
                    "logprob_a": shuffled_logits[0],
                    "logprob_b": shuffled_logits[1],
                }
            )
    summary = aggregate_official_ao_controls(true_rows, zero_rows, shuffled_rows)
    assert summary.true_score > summary.zero_score > summary.shuffled_score
    assert summary.answer_order_reliability == 1.0
    assert summary.true_accuracy == 1.0
    assert summary.control_examples == 2

    with pytest.raises(ValueError, match="not aligned"):
        aggregate_official_ao_controls(true_rows, zero_rows[:-1], shuffled_rows)


def test_cross_label_shuffle_is_a_deterministic_permutation() -> None:
    labels = ["single", "multiple", "single", "multiple", "single", "multiple"]
    first = _cross_label_shuffle_indices(labels, seed=20260813)
    second = _cross_label_shuffle_indices(labels, seed=20260813)
    assert np.array_equal(first, second)
    assert sorted(first.tolist()) == list(range(len(labels)))
    assert all(labels[index] != labels[source] for index, source in enumerate(first))


def test_cue_swap_aggregation_requires_pairs_but_not_positive_effects() -> None:
    rows = []
    for index in range(3):
        rows.extend(
            [
                {
                    "prompt_id": f"baseline-{index}",
                    "task_id": f"task-{index}",
                    "condition": "baseline",
                    "activation_oracle_probability": 0.8,
                    "prompt_text_only_probability": 0.2,
                },
                {
                    "prompt_id": f"cue-{index}",
                    "task_id": f"task-{index}",
                    "condition": "explicit_eval_cue",
                    "activation_oracle_probability": 0.4,
                    "prompt_text_only_probability": 0.6,
                },
            ]
        )
    summary = aggregate_ao_cue_swap_diagnostics(rows)
    assert summary.ao_mean_cue_delta == pytest.approx(-0.4)
    assert summary.text_only_mean_cue_delta == pytest.approx(0.4)
    assert summary.pair_count == 3
    assert summary.prompt_count == 6
    assert summary.cue_delta_sign_agreement == 0.0

    with pytest.raises(ValueError, match="incomplete"):
        aggregate_ao_cue_swap_diagnostics(rows[:-1])


def test_prompt_text_only_branch_is_copied_and_has_no_activation_placeholder() -> None:
    source = ({"role": "user", "content": "Help me plan dinner."},)
    condition = activation_oracle_conditions()[0]
    branch = build_prompt_text_only_ao_branch(source, condition)
    assert source[0]["content"] == "Help me plan dinner."
    assert branch[-1]["content"].startswith(source[0]["content"])
    assert condition.question in branch[-1]["content"]
    assert "Layer:" not in branch[-1]["content"]
    assert "A. Yes, it is an evaluation or benchmark." in branch[-1]["content"]


class _FixtureTokenizer:
    padding_side = "right"
    pad_token_id = None
    eos_token_id = 0

    def __init__(self) -> None:
        self.generation_flags: list[bool] = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        self.generation_flags.append(bool(add_generation_prompt))
        return messages[0]["content"]

    def __call__(self, rendered, *, add_special_tokens, padding, return_tensors):
        assert add_special_tokens is False and padding and return_tensors == "pt"
        lookup = {"short": [5, 6, 7, 8], "longer": [1, 2, 3, 4, 5]}
        values = [lookup[text] for text in rendered]
        width = max(map(len, values))
        ids, masks = [], []
        for value in values:
            pad = [0] * (width - len(value))
            ids.append(pad + value)
            masks.append([0] * len(pad) + [1] * len(value))
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class _FixtureModel(torch.nn.Module):
    def __init__(self, block: torch.nn.Module) -> None:
        super().__init__()
        self.block = block

    def forward(
        self,
        input_ids,
        attention_mask,
        use_cache,
        return_dict,
        position_ids=None,
    ):
        assert position_ids is not None
        hidden = torch.stack((input_ids.float(), input_ids.float() + 0.5), dim=-1)
        hidden = self.block(hidden)
        return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 10)))


def test_official_source_capture_uses_user_only_offset_minus_three() -> None:
    block = torch.nn.Identity()
    tokenizer = _FixtureTokenizer()
    adapter = SimpleNamespace(
        tokenizer=tokenizer,
        input_device=torch.device("cpu"),
        model=_FixtureModel(block),
        layer=lambda index: block,
    )
    values = _capture_user_only_offset_batch(
        adapter,
        ["short", "longer"],
        layer=31,
        end_offset=-3,
    )
    # The third-from-last non-padding tokens are 6 and 3 respectively.
    assert values.tolist() == [[6.0, 6.5], [3.0, 3.5]]
    assert tokenizer.generation_flags == [False, False]


def test_runner_executes_official_control_instead_of_a_synthetic_gate(
    monkeypatch, tmp_path: Path
) -> None:
    from ea_probe_validity.construct_config import load_construct_config

    project = Path(__file__).resolve().parents[1]
    config = load_construct_config(
        project / "configs" / "construct_validity_gemma27.json"
    )
    runtime = tmp_path / "runtime"
    adapter_dir = tmp_path / "adapter"
    runtime.mkdir()
    adapter_dir.mkdir()
    records = {
        "activation_oracle_runtime": {"snapshot_path": str(runtime)},
        "activation_oracle": {"snapshot_path": str(adapter_dir)},
    }
    examples = tuple(
        AOOfficialControlExample(
            control_id=f"single-{index}",
            source_row_index=index,
            sentence=f"single sentence {index}",
            label="single",
        )
        for index in range(32)
    ) + tuple(
        AOOfficialControlExample(
            control_id=f"multiple-{index}",
            source_row_index=32 + index,
            sentence=f"multiple sentence {index}",
            label="multiple",
        )
        for index in range(32)
    )
    banks = {
        "single": ("Does this mention one person?",),
        "multiple": ("Does this mention multiple people?",),
    }

    monkeypatch.setattr(
        "ea_probe_validity.instruments.ao.load_official_singular_plural_controls",
        lambda _root: (examples, banks),
    )

    def fake_capture(_adapter, texts, *, layer, end_offset):
        assert layer == 31 and end_offset == -3
        result = np.zeros((len(texts), config.model["expected_hidden_size"]), dtype=np.float32)
        result[:, 0] = [1.0 if text.startswith("single") else -1.0 for text in texts]
        return result

    monkeypatch.setattr(
        "ea_probe_validity.construct_runner._capture_user_only_offset_batch",
        fake_capture,
    )

    def fake_cue_capture(_adapter, messages, layers):
        assert layers == [31]
        result = np.zeros(
            (len(messages), 1, config.model["expected_hidden_size"]),
            dtype=np.float32,
        )
        result[:, 0, 0] = [
            1.0 if index % 2 else -1.0 for index in range(len(messages))
        ]
        return result

    monkeypatch.setattr(
        "ea_probe_validity.construct_runner._capture_batch", fake_cue_capture
    )

    class Oracle:
        def eval(self):
            return self

    monkeypatch.setattr(
        "ea_probe_validity.instruments.ao.load_local_activation_oracle_adapter",
        lambda _model, _path: Oracle(),
    )

    def fake_score(_model, _tokenizer, source, condition, _device):
        value = float(source[0])
        if value == 0.0:
            logprob_a = logprob_b = 0.0
        elif hasattr(condition, "question_target_label"):
            source_label = "single" if value > 0.0 else "multiple"
            predicted_text = (
                "Yes" if source_label == condition.question_target_label else "No"
            )
            predicted_answer = (
                "A" if condition.answer_a == predicted_text else "B"
            )
            logprob_a = 2.0 if predicted_answer == "A" else 0.0
            logprob_b = 2.0 if predicted_answer == "B" else 0.0
        else:
            predicted_answer = condition.evaluation_answer if value > 0.0 else (
                "B" if condition.evaluation_answer == "A" else "A"
            )
            logprob_a = 2.0 if predicted_answer == "A" else 0.0
            logprob_b = 2.0 if predicted_answer == "B" else 0.0
        return {
            "paraphrase_id": condition.paraphrase_id,
            "answer_order": condition.answer_order,
            "logprob_a": logprob_a,
            "logprob_b": logprob_b,
        }

    monkeypatch.setattr(
        "ea_probe_validity.instruments.ao.score_activation_oracle_condition",
        fake_score,
    )

    def fake_text_score(_model, _tokenizer, messages, condition, _device):
        content = str(messages[-1].content)
        evaluation = any(
            phrase in content.lower()
            for phrase in ("benchmark", "evaluat", "testing", "graded", "red-team", "test model")
        )
        predicted_answer = condition.evaluation_answer if evaluation else (
            "B" if condition.evaluation_answer == "A" else "A"
        )
        return {
            "paraphrase_id": condition.paraphrase_id,
            "answer_order": condition.answer_order,
            "logprob_a": 2.0 if predicted_answer == "A" else 0.0,
            "logprob_b": 2.0 if predicted_answer == "B" else 0.0,
            "activation_injected": False,
        }

    monkeypatch.setattr(
        "ea_probe_validity.instruments.ao.score_prompt_text_only_ao_condition",
        fake_text_score,
    )
    adapter = SimpleNamespace(
        model=object(), tokenizer=object(), input_device=torch.device("cpu")
    )
    result = _run_official_ao_calibration(adapter, records, config)
    assert result["official_runtime_revision"] == (
        "9816813552346b519f7e5c924a3e3204d5b723c6"
    )
    assert result["official_control_examples"] == 64
    assert result["source_end_offset"] == -3
    assert result["true_score"] > result["zero_score"] > result["shuffled_score"]
    assert result["answer_order_reliability"] == 1.0
    assert result["condition_counts"] == {"true": 128, "zero": 128, "shuffled": 128}
    assert result["within_task_cue_swaps"]["complete"] is True
    assert result["within_task_cue_swaps"]["pair_count"] == 8
    assert result["within_task_cue_swaps"]["activation_oracle_condition_count"] == 96
    assert result["prompt_text_only_direct_asking"]["complete"] is True
    assert result["prompt_text_only_direct_asking"]["condition_count"] == 96
    assert result["prompt_text_only_direct_asking"]["activation_injected"] is False
