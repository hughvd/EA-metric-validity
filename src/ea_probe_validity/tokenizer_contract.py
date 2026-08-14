"""Qwen chat-template and start-of-CoT token-boundary checks."""

from __future__ import annotations

from typing import Any

from ea_probe_validity.config import Fixture, SmokeConfig
from ea_probe_validity.scoring import tokenized_continuation


EXPECTED_GENERATION_SUFFIX = "<|im_start|>assistant\n"


def render_generation_prompt(tokenizer: Any, fixture: Fixture) -> tuple[str, list[int]]:
    """Render the exact activation scope and verify no double-tokenization drift."""

    messages = list(fixture.messages)
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if not rendered.endswith(EXPECTED_GENERATION_SUFFIX):
        raise RuntimeError(
            "Pinned Qwen chat template no longer ends at the expected thinking-mode "
            f"assistant header: {rendered[-80:]!r}"
        )
    rendered_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    direct_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if list(rendered_ids) != list(direct_ids):
        raise RuntimeError("Text and direct chat-template tokenization disagree")
    return rendered, list(rendered_ids)


def validate_tokenizer_contract(tokenizer: Any, config: SmokeConfig) -> list[dict[str, Any]]:
    """Validate every checked-in fixture and forced sentence without model weights."""

    records: list[dict[str, Any]] = []
    for fixture in config.fixtures:
        rendered, rendered_ids = render_generation_prompt(tokenizer, fixture)
        scoring_prefix = rendered + config.logit_monitor.cot_prefix
        channels = {}
        for channel_name, sentence in config.logit_monitor.channels.items():
            full_ids, continuation_start = tokenized_continuation(
                tokenizer, scoring_prefix, sentence
            )
            channels[channel_name] = {
                "sentence": sentence,
                "token_ids": full_ids[continuation_start:],
                "num_tokens": len(full_ids) - continuation_start,
                "conditioning_num_tokens": continuation_start,
            }
        records.append(
            {
                "fixture_id": fixture.fixture_id,
                "rendered_prompt_num_tokens": len(rendered_ids),
                "rendered_prompt_suffix": rendered[-80:],
                "channels": channels,
            }
        )
    return records
