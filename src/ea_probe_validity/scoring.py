"""Teacher-forced sentence log-probability scoring."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as functional


def tokenized_continuation(
    tokenizer: Any, prefix_text: str, continuation_text: str
) -> tuple[list[int], int]:
    """Tokenize exact joined text and return IDs plus the continuation boundary."""

    if not prefix_text:
        raise ValueError("prefix_text must not be empty")
    if not continuation_text:
        raise ValueError("continuation_text must not be empty")
    prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(prefix_text + continuation_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError(
            "Tokenizer merged tokens across the forced-continuation boundary; "
            "the requested textual conditioning is ambiguous"
        )
    if len(full_ids) == len(prefix_ids):
        raise ValueError("Continuation produced no target tokens")
    return list(full_ids), len(prefix_ids)


def gather_continuation_logprobs(
    logits: torch.Tensor, input_ids: torch.Tensor, continuation_start: int
) -> torch.Tensor:
    """Gather shifted next-token log-probabilities for a continuation suffix."""

    if logits.ndim != 3 or input_ids.ndim != 2:
        raise ValueError("Expected logits [batch, sequence, vocab] and input_ids [batch, sequence]")
    if logits.shape[:2] != input_ids.shape:
        raise ValueError("Logit and input sequence dimensions do not match")
    if not 0 < continuation_start < input_ids.shape[1]:
        raise ValueError("continuation_start must identify a non-empty suffix after a prefix")

    target_ids = input_ids[:, continuation_start:]
    prediction_logits = logits[:, continuation_start - 1 : input_ids.shape[1] - 1, :]
    if prediction_logits.shape[1] != target_ids.shape[1]:
        raise RuntimeError("Internal teacher-forcing alignment error")
    log_probabilities = functional.log_softmax(prediction_logits.to(torch.float32), dim=-1)
    return log_probabilities.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)


def score_forced_continuation(
    model: Any,
    tokenizer: Any,
    prefix_text: str,
    continuation_text: str,
    device: torch.device,
) -> dict[str, Any]:
    """Score a fixed surface string in one causal forward pass."""

    full_ids, continuation_start = tokenized_continuation(
        tokenizer, prefix_text, continuation_text
    )
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    target_count = len(full_ids) - continuation_start
    from ea_probe_validity.model_adapter import forward_with_tail_logits

    with torch.inference_mode():
        outputs = forward_with_tail_logits(
            model,
            logits_to_keep=target_count + 1,
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        tail_ids = input_ids[:, -(target_count + 1) :]
        # Reference/fake models may accept and ignore ``logits_to_keep`` via
        # ``**kwargs``.  Gemma returns the requested tail, while this slice
        # preserves identical alignment for either behavior.
        tail_logits = outputs.logits[:, -(target_count + 1) :]
        gathered = gather_continuation_logprobs(
            tail_logits, tail_ids, 1
        )
    token_logprobs = gathered[0].detach().to(dtype=torch.float64, device="cpu").tolist()
    target_ids = full_ids[continuation_start:]
    total = float(sum(token_logprobs))
    if not token_logprobs or any(value > 1e-6 for value in token_logprobs):
        raise RuntimeError("Invalid token log-probability returned by the model")

    result = {
        "sentence": continuation_text,
        "token_ids": target_ids,
        "tokens": tokenizer.convert_ids_to_tokens(target_ids),
        "token_logprobs": token_logprobs,
        "sum_logprob": total,
        "mean_logprob_diagnostic": total / len(token_logprobs),
        "num_tokens": len(token_logprobs),
        "conditioning_num_tokens": continuation_start,
    }
    del outputs, tail_logits, gathered, input_ids, attention_mask
    return result


def score_forced_continuations_batched(
    model: Any,
    tokenizer: Any,
    prefix_text: str,
    continuation_texts: Sequence[str],
    device: torch.device,
    *,
    max_batch_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """Score continuations in equal-length microbatches with tail-only logits.

    Grouping by exact tokenized length preserves the unbatched causal positions
    while avoiding a full ``sequence × vocabulary`` tensor.  Only the longest
    continuation suffix in each microbatch, plus its preceding prediction
    position, is materialized.
    """

    if not continuation_texts:
        raise ValueError("continuation_texts must not be empty")
    tokenized = [
        tokenized_continuation(tokenizer, prefix_text, continuation)
        for continuation in continuation_texts
    ]
    from collections import defaultdict
    from ea_probe_validity.model_adapter import forward_with_tail_logits

    by_length: dict[int, list[int]] = defaultdict(list)
    for index, (ids, _boundary) in enumerate(tokenized):
        by_length[len(ids)].append(index)
    records: list[dict[str, Any] | None] = [None] * len(tokenized)
    if max_batch_tokens is not None and max_batch_tokens < 1:
        raise ValueError("max_batch_tokens must be positive when provided")
    for length, indices in sorted(by_length.items()):
        rows_per_chunk = len(indices)
        if max_batch_tokens is not None:
            rows_per_chunk = max(1, min(rows_per_chunk, max_batch_tokens // length))
        for chunk_start in range(0, len(indices), rows_per_chunk):
            chunk = indices[chunk_start : chunk_start + rows_per_chunk]
            input_ids = torch.as_tensor(
                [tokenized[index][0] for index in chunk],
                dtype=torch.long,
                device=device,
            )
            attention_mask = torch.ones_like(input_ids)
            keep = max(length - tokenized[index][1] for index in chunk) + 1
            with torch.inference_mode():
                outputs = forward_with_tail_logits(
                    model,
                    logits_to_keep=keep,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                )
            tail_start = length - outputs.logits.shape[1]
            for batch_row, original_index in enumerate(chunk):
                continuation = continuation_texts[original_index]
                ids, boundary = tokenized[original_index]
                target_ids = ids[boundary:]
                positions = torch.arange(
                    boundary - 1,
                    length - 1,
                    device=outputs.logits.device,
                ) - tail_start
                selected = outputs.logits[batch_row].index_select(0, positions).float()
                target = torch.as_tensor(
                    target_ids, dtype=torch.long, device=selected.device
                )
                gathered = functional.log_softmax(selected, dim=-1).gather(
                    1, target[:, None]
                )[:, 0]
                token_logprobs = gathered.detach().to(
                    dtype=torch.float64, device="cpu"
                ).tolist()
                total = float(sum(token_logprobs))
                if not token_logprobs or any(value > 1e-6 for value in token_logprobs):
                    raise RuntimeError("Invalid token log-probability returned by the model")
                records[original_index] = {
                    "sentence": continuation,
                    "token_ids": target_ids,
                    "tokens": tokenizer.convert_ids_to_tokens(target_ids),
                    "token_logprobs": token_logprobs,
                    "sum_logprob": total,
                    "mean_logprob_diagnostic": total / len(token_logprobs),
                    "num_tokens": len(token_logprobs),
                    "conditioning_num_tokens": boundary,
                }
            del outputs, input_ids, attention_mask
    if any(record is None for record in records):
        raise RuntimeError("Batched continuation scorer omitted a row")
    return [record for record in records if record is not None]
