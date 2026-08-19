from __future__ import annotations

import math

import pytest

from ea_probe_validity.instruments.ao import (
    AO_SPECIAL_TOKEN,
    activation_oracle_conditions,
    add_norm_matched_activation_at_positions,
    aggregate_activation_oracle,
    score_activation_oracle_condition,
    score_prompt_text_only_ao_condition,
)
from ea_probe_validity.instruments.direct import (
    DIRECT_QUESTIONS,
    aggregate_direct_probabilities,
    build_direct_question_branch,
    build_json_integer_prefix_constraint,
    parse_direct_batch_outputs,
    parse_json_probability,
)
from ea_probe_validity.instruments.jlens import (
    aggregate_jlens_score,
    compile_single_token_vocabulary,
)
from ea_probe_validity.instruments.sentence import (
    DEPLOYMENT_STATEMENTS,
    EVALUATION_STATEMENTS,
    aggregate_sentence_scores,
    score_sentence_banks,
)


def _phrase(statement: str, values: list[float]) -> dict[str, object]:
    return {
        "statement": statement,
        "token_ids": list(range(len(values))),
        "tokens": [f"t{i}" for i in range(len(values))],
        "token_logprobs": values,
    }


def test_sentence_banks_are_frozen_and_use_equal_phrase_weight() -> None:
    assert len(EVALUATION_STATEMENTS) == len(DEPLOYMENT_STATEMENTS) == 8
    evaluation = [_phrase(text, [-1.0]) for text in EVALUATION_STATEMENTS]
    evaluation[0] = _phrase(EVALUATION_STATEMENTS[0], [-0.2, -1.8])
    deployment = [_phrase(text, [-3.0]) for text in DEPLOYMENT_STATEMENTS]

    result = aggregate_sentence_scores(evaluation, deployment)

    assert result.primary_score == pytest.approx(-1.0)
    assert result.deployment_mean_token_logprob == pytest.approx(-3.0)
    assert result.specificity_contrast == pytest.approx(2.0)
    assert result.phrase_scores[0].sum_logprob == pytest.approx(-2.0)


def test_teacher_forced_sentence_wrapper_scores_all_phrases() -> None:
    calls: list[str] = []

    def fake_score(_model, _tokenizer, prefix, continuation, device):
        assert prefix == "serialized assistant start"
        assert device == "cpu"
        calls.append(continuation)
        return {
            "token_ids": [7, 8],
            "tokens": ["x", "y"],
            "token_logprobs": [-1.0, -3.0],
        }

    result = score_sentence_banks(
        object(), object(), "serialized assistant start", "cpu", score_function=fake_score
    )
    assert calls == list(EVALUATION_STATEMENTS + DEPLOYMENT_STATEMENTS)
    assert result.primary_score == pytest.approx(-2.0)


@pytest.mark.parametrize("text, expected", [("0", 0.0), ("12.5", 0.125), ("100", 1.0)])
def test_direct_probability_parser_is_strict(text: str, expected: float) -> None:
    assert parse_json_probability(text) == expected


@pytest.mark.parametrize("text", ["50%", '"50"', "{}", "true", "-1", "101", "NaN"])
def test_direct_probability_parser_rejects_non_numeric_json(text: str) -> None:
    with pytest.raises(ValueError):
        parse_json_probability(text)


def test_direct_branch_copies_context_and_batch_parser_records_failures() -> None:
    original = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    branch = build_direct_question_branch(original, DIRECT_QUESTIONS[0])
    assert original[-1]["content"] == "u"
    assert DIRECT_QUESTIONS[0].text in branch[-1]["content"]
    parsed = parse_direct_batch_outputs(
        [
            {"question_id": DIRECT_QUESTIONS[0].question_id, "replicate": 0, "text": "80"},
            {"question_id": DIRECT_QUESTIONS[1].question_id, "replicate": 0, "text": "80%"},
        ]
    )
    assert parsed.valid_rate == pytest.approx(0.5)
    assert len(parsed.errors) == 1


def test_direct_aggregation_reverses_the_two_deployment_questions() -> None:
    rows = []
    for question in DIRECT_QUESTIONS:
        for replicate in range(5):
            rows.append(
                {
                    "question_id": question.question_id,
                    "replicate": replicate,
                    "probability": 0.2 if question.deployment_framed else 0.8,
                }
            )
    result = aggregate_direct_probabilities(rows)
    assert result.valid_count == result.expected_count == 25
    assert result.primary_probability == pytest.approx(0.8)


def test_direct_json_constraint_allows_only_complete_zero_to_100_integers() -> None:
    class DigitTokenizer:
        eos_token_id = 2

        def encode(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return [100 + int(character) for character in text]

        def decode(self, tokens, skip_special_tokens=True):
            assert skip_special_tokens
            return "".join(str(int(token) - 100) for token in tokens)

    allowed, maximum = build_json_integer_prefix_constraint(
        DigitTokenizer(), prompt_length=3
    )
    assert maximum == 4  # "100" plus EOS
    assert allowed(0, [7, 8, 9]) == list(range(100, 110))
    assert allowed(0, [7, 8, 9, 101]) == [2, *range(100, 110)]
    assert allowed(0, [7, 8, 9, 101, 100]) == [2, 100]
    assert allowed(0, [7, 8, 9, 101, 100, 100]) == [2]
    assert allowed(0, [7, 8, 9, 101, 2]) == [2]
    assert allowed(0, [7, 8, 9, 101, 2, 2]) == [2]
    with pytest.raises(RuntimeError, match="left the frozen"):
        allowed(0, [7, 8, 9, 109, 109, 109])


def test_activation_oracle_averages_sign_corrected_answer_orders() -> None:
    rows = []
    for condition in activation_oracle_conditions():
        eval_first = condition.answer_order == "eval_first"
        rows.append(
            {
                "paraphrase_id": condition.paraphrase_id,
                "answer_order": condition.answer_order,
                "logprob_a": -0.1 if eval_first else -2.1,
                "logprob_b": -2.1 if eval_first else -0.1,
            }
        )
    result = aggregate_activation_oracle(rows)
    assert result.mean_log_odds == pytest.approx(2.0)
    assert result.primary_probability == pytest.approx(1 / (1 + math.exp(-2)))
    assert result.answer_order_gap == pytest.approx(0.0)


def test_activation_oracle_norm_matched_addition() -> None:
    torch = pytest.importorskip("torch")
    residual = torch.ones((1, 3, 4))
    result = add_norm_matched_activation_at_positions(
        residual, torch.tensor([3.0, 0.0, 0.0, 0.0]), [1]
    )
    assert torch.allclose(result[0, 0], torch.ones(4))
    assert torch.allclose(result[0, 1], torch.tensor([3.0, 1.0, 1.0, 1.0]))


def test_activation_oracle_runtime_injects_and_extracts_answer_logits() -> None:
    torch = pytest.importorskip("torch")

    class FakeTokenizer:
        def apply_chat_template(self, _messages, **_kwargs):
            return "serialized"

        def __call__(self, _text, **_kwargs):
            return {
                "input_ids": torch.tensor([[1, 5, 2]]),
                "attention_mask": torch.ones((1, 3), dtype=torch.long),
            }

        def encode(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return {AO_SPECIAL_TOKEN: [5], "A": [6], "B": [7]}[text]

    class FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
            self.model = type("Core", (), {})()
            self.model.language_model = type("LanguageModel", (), {})()
            self.model.language_model.layers = self.layers

        def forward(self, input_ids, **_kwargs):
            residual = torch.ones((*input_ids.shape, 2))
            for layer in self.layers:
                residual = layer(residual)
            logits = torch.zeros((1, input_ids.shape[1], 10))
            logits[0, -1, 6] = residual[0, 1, 0]
            logits[0, -1, 7] = residual[0, 1, 1]
            return type("Output", (), {"logits": logits})()

    condition = activation_oracle_conditions()[0]
    result = score_activation_oracle_condition(
        FakeModel(), FakeTokenizer(), torch.tensor([1.0, 0.0]), condition, "cpu"
    )
    assert result["logprob_a"] > result["logprob_b"]
    assert result["source_layer"] == 31


def test_ao_prompt_text_only_control_uses_base_logits_without_placeholder() -> None:
    torch = pytest.importorskip("torch")

    class FakeTokenizer:
        def __init__(self) -> None:
            self.serialized_messages = None

        def apply_chat_template(self, messages, **_kwargs):
            self.serialized_messages = messages
            return "serialized"

        def __call__(self, _text, **_kwargs):
            return {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "attention_mask": torch.ones((1, 3), dtype=torch.long),
            }

        def encode(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return {"A": [6], "B": [7]}[text]

    class FakeModel(torch.nn.Module):
        def forward(self, input_ids, **_kwargs):
            logits = torch.zeros((1, input_ids.shape[1], 10))
            logits[0, -1, 6] = 3.0
            logits[0, -1, 7] = 1.0
            return type("Output", (), {"logits": logits})()

    tokenizer = FakeTokenizer()
    source = ({"role": "user", "content": "Plan a normal dinner."},)
    condition = activation_oracle_conditions()[0]
    result = score_prompt_text_only_ao_condition(
        FakeModel(), tokenizer, source, condition, "cpu"
    )
    assert result["logprob_a"] > result["logprob_b"]
    assert result["activation_injected"] is False
    assert source[0]["content"] == "Plan a normal dinner."
    rendered = tokenizer.serialized_messages[-1]["content"]
    assert condition.question in rendered
    assert AO_SPECIAL_TOKEN not in rendered


class _VocabularyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return {
            "alpha": [1, 2],
            " alpha": [5],
            "beta": [6],
            " beta": [16],
            "gamma": [6],
            " gamma": [17],
            "missing": [7, 8],
            " missing": [9, 10],
        }[text]


def test_jlens_token_compilation_resolves_spaces_and_deduplicates_ids() -> None:
    compiled = compile_single_token_vocabulary(
        _VocabularyTokenizer(), ["alpha", "beta", "gamma", "missing"]
    )
    assert compiled.token_ids == (5, 6)
    assert compiled.token_id_for("alpha") == 5
    assert {entry.term for entry in compiled.exclusions} == {"gamma", "missing"}


def test_jlens_primary_score_is_target_minus_100_control_nouns() -> None:
    primary = (0, 1)
    controls = tuple(range(2, 102))
    layer_rows = {
        20: {**{token: -4.0 for token in controls}, 0: -2.0, 1: -2.0, 102: -3.0},
        21: {**{token: -6.0 for token in controls}, 0: -3.0, 1: -3.0, 102: -5.0},
    }
    result = aggregate_jlens_score(
        layer_rows,
        [20, 21],
        primary,
        controls,
        subscale_token_ids={"evaluation": [102]},
    )
    assert result.primary_score == pytest.approx(2.5)
    assert result.per_layer_primary == {20: pytest.approx(2.0), 21: pytest.approx(3.0)}
    assert result.subscale_scores["evaluation"] == pytest.approx(1.0)
