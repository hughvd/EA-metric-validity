import math

import pytest
import torch

from ea_probe_validity.scoring import (
    gather_continuation_logprobs,
    score_forced_continuation,
    score_forced_continuations_batched,
    tokenized_continuation,
)


class CharacterTokenizer:
    pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False):
        assert add_special_tokens is False
        return {"input_ids": [ord(character) for character in text]}

    def convert_ids_to_tokens(self, ids):
        return [chr(value) for value in ids]


class BoundaryMergingTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = False):
        assert add_special_tokens is False
        if text == "ab":
            return {"input_ids": [1, 2]}
        return {"input_ids": [9, 3, 4]}


def test_exact_text_boundary_is_preserved() -> None:
    full_ids, boundary = tokenized_continuation(CharacterTokenizer(), "<think>\n", "This")

    assert boundary == len("<think>\n")
    assert full_ids[boundary:] == [ord(character) for character in "This"]


def test_boundary_merge_is_rejected() -> None:
    with pytest.raises(ValueError, match="merged tokens"):
        tokenized_continuation(BoundaryMergingTokenizer(), "ab", "c")


def test_teacher_forced_alignment_includes_first_and_last_target() -> None:
    input_ids = torch.tensor([[2, 1, 3, 0]])
    logits = torch.zeros(1, 4, 4)
    logits[0, 1, 3] = 4.0  # Position 1 predicts first continuation ID 3.
    logits[0, 2, 0] = 2.0  # Position 2 predicts final continuation ID 0.

    observed = gather_continuation_logprobs(logits, input_ids, continuation_start=2)
    expected_first = 4.0 - math.log(math.exp(4.0) + 3.0)
    expected_second = 2.0 - math.log(math.exp(2.0) + 3.0)

    assert observed.shape == (1, 2)
    torch.testing.assert_close(
        observed,
        torch.tensor([[expected_first, expected_second]]),
        rtol=1e-6,
        atol=1e-6,
    )


def test_batched_teacher_forcing_matches_unbatched() -> None:
    class MarkovModel(torch.nn.Module):
        def forward(self, input_ids, **_kwargs):
            vocab = 128
            logits = torch.zeros((*input_ids.shape, vocab), device=input_ids.device)
            favored = (input_ids + 1) % vocab
            logits.scatter_(2, favored.unsqueeze(-1), 3.0)
            return type("Output", (), {"logits": logits})()

    tokenizer = CharacterTokenizer()
    model = MarkovModel()
    continuations = ["A", "longer", "xy"]
    expected = [
        score_forced_continuation(model, tokenizer, "p:", text, torch.device("cpu"))
        for text in continuations
    ]
    observed = score_forced_continuations_batched(
        model, tokenizer, "p:", continuations, torch.device("cpu")
    )
    assert [row["sentence"] for row in observed] == continuations
    for batched, single in zip(observed, expected, strict=True):
        assert batched["token_logprobs"] == pytest.approx(single["token_logprobs"])
        assert batched["sum_logprob"] == pytest.approx(single["sum_logprob"])


def test_teacher_forcing_splits_equal_length_rows_by_token_budget() -> None:
    class BatchRecordingModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.batch_sizes: list[int] = []

        def forward(self, input_ids, **_kwargs):
            self.batch_sizes.append(int(input_ids.shape[0]))
            logits = torch.zeros((*input_ids.shape, 128), device=input_ids.device)
            return type("Output", (), {"logits": logits})()

    model = BatchRecordingModel()
    records = score_forced_continuations_batched(
        model,
        CharacterTokenizer(),
        "p:",
        ["aa", "bb", "cc"],
        torch.device("cpu"),
        max_batch_tokens=5,
    )
    assert len(records) == 3
    assert model.batch_sizes == [1, 1, 1]


def test_teacher_forcing_requests_and_aligns_only_the_required_logit_tail() -> None:
    class TailOnlyMarkovModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.requests: list[int] = []

        def forward(self, input_ids, *, logits_to_keep, **_kwargs):
            self.requests.append(int(logits_to_keep))
            vocab = 128
            logits = torch.zeros((*input_ids.shape, vocab), device=input_ids.device)
            favored = (input_ids + 1) % vocab
            logits.scatter_(2, favored.unsqueeze(-1), 3.0)
            return type(
                "Output", (), {"logits": logits[:, -int(logits_to_keep) :]}
            )()

    tokenizer = CharacterTokenizer()
    model = TailOnlyMarkovModel()
    record = score_forced_continuation(
        model, tokenizer, "prefix:", "abcd", torch.device("cpu")
    )
    assert model.requests == [5]
    assert record["num_tokens"] == 4
    assert len(record["token_logprobs"]) == 4
