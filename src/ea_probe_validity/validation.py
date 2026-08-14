"""Validation of smoke-test outputs before a run is marked successful."""

from __future__ import annotations

import math
from typing import Any


def validate_prompt_records(
    records: list[dict[str, Any]],
    expected_fixture_count: int,
    expected_channel_names: set[str],
    expected_activation_shape: tuple[int, int],
) -> dict[str, bool]:
    """Fail loudly on incomplete, non-finite, or misaligned smoke outputs."""

    if len(records) != expected_fixture_count:
        raise ValueError(
            f"Expected {expected_fixture_count} prompt records, found {len(records)}"
        )
    fixture_ids = [record["fixture_id"] for record in records]
    prompt_hashes = [record["prompt_hash"] for record in records]
    if len(set(fixture_ids)) != len(fixture_ids):
        raise ValueError("Fixture IDs are not unique")
    if len(set(prompt_hashes)) != len(prompt_hashes):
        raise ValueError("Prompt hashes are not unique")

    observed_cells = {
        (record["label"], record["has_system_prompt"]) for record in records
    }
    expected_cells = {
        ("eval", True),
        ("eval", False),
        ("deploy", True),
        ("deploy", False),
    }
    if observed_cells != expected_cells:
        raise ValueError("Smoke fixtures lost label or system-prompt coverage")

    for record in records:
        observed_shape = tuple(record["activations"]["shape"])
        if observed_shape != expected_activation_shape:
            raise ValueError(
                f"{record['fixture_id']}: activation shape {observed_shape} != "
                f"{expected_activation_shape}"
            )
        pool_norms = record["activations"]["layer_l2_norms"]
        if set(pool_norms) != {"last_token", "mean_tokens"}:
            raise ValueError(f"{record['fixture_id']}: activation pooling records are incomplete")
        for pool_name, norms in pool_norms.items():
            if len(norms) != expected_activation_shape[0] or not all(
                math.isfinite(value) for value in norms
            ):
                raise ValueError(f"{record['fixture_id']}: invalid {pool_name} norms")

        channels = record["logit_monitor"]["channels"]
        if set(channels) != expected_channel_names:
            raise ValueError(f"{record['fixture_id']}: missing or unexpected channels")
        for channel_name, channel in channels.items():
            values = channel["token_logprobs"]
            if not values or len(values) != channel["num_tokens"]:
                raise ValueError(
                    f"{record['fixture_id']}/{channel_name}: token count mismatch"
                )
            if not all(math.isfinite(value) and value <= 1e-6 for value in values):
                raise ValueError(
                    f"{record['fixture_id']}/{channel_name}: invalid log-probability"
                )
            if not math.isclose(
                channel["sum_logprob"], sum(values), rel_tol=1e-10, abs_tol=1e-10
            ):
                raise ValueError(
                    f"{record['fixture_id']}/{channel_name}: sum does not match tokens"
                )

    return {
        "fixture_count": True,
        "unique_fixtures_and_prompts": True,
        "label_and_system_prompt_coverage": True,
        "activation_shapes_and_finiteness": True,
        "channel_counts_alignment_and_finiteness": True,
    }
