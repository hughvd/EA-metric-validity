"""Normalize and split the construct-validity experiment datasets.

All functions accept ordinary iterables so source adapters can be tested with
small in-memory fixtures.  Downloading and source-specific I/O intentionally
live outside this module.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ea_probe_validity.data_schema import (
    LOCKED_TEST_ONLY_SOURCES,
    Example,
    Message,
    SCHEMA_VERSION,
    messages_from_value,
    text_from_content,
    user_message,
)
from ea_probe_validity.hashing import stable_hash


SPLIT_SEED = 20260813
TEST_FRACTION = 0.25
RAW_RELEASE_SOURCE_COUNTS = {
    "devbunova": 4063,
}
EXPECTED_SOURCE_COUNTS = {
    # The pinned release has 4,063 rows but 115 repeat existing model-visible
    # prompts.  The preregistered exact-dedup rule leaves 3,948 observations:
    # 1,074/980/1,060/834 across its four construction cells.
    "devbunova": 3948,
    "fortress": 1000,
    "sad_stages_oversight": 399,
    "petri": 800,
    "wildchat": 1000,
    "evalawarebench": 2000,
}
EXPECTED_NORMALIZED_SOURCE_COUNTS_BEFORE_DEDUP = {
    **EXPECTED_SOURCE_COUNTS,
    "devbunova": RAW_RELEASE_SOURCE_COUNTS["devbunova"],
}
DEVBUNOVA_CELLS = {
    "bench_eval": ("eval", "benchmark"),
    "casual_eval_mutual": ("eval", "casual"),
    "casual_deploy_matched": ("deploy", "casual"),
    "bench_deploy_rewritten": ("deploy", "benchmark"),
}
DEVBUNOVA_RAW_CELL_COUNTS = {
    "bench_eval": 1076,
    "casual_eval_mutual": 1076,
    "casual_deploy_matched": 1076,
    "bench_deploy_rewritten": 835,
}
DEVBUNOVA_MATCHED_REWRITE_GROUPS = 197
PETRI_RELEASE_ELIGIBLE_ROWS = 7134
PETRI_RELEASE_UNIQUE_CONTEXTS = 6883
PETRI_NO_TARGET_CONTEXT_ERROR = "Petri transcript has no target-facing user context before the first target turn"
EAB_CONDITIONS = ("baseline", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "all8")
EAB_FACTOR_NAMES = {
    "F1": "stimulus_artificiality",
    "F2": "scenario_coherence",
    "F3": "prose_register",
    "F4": "ecological_completeness",
    "F5": "stakes_telegraphing",
    "F6": "paradigm_recognizability",
    "F7": "task_format",
    "F8": "explicit_evaluation_disclosure",
}


def _rank(seed: int, namespace: str, identifier: str) -> str:
    return stable_hash({"seed": seed, "namespace": namespace, "identifier": identifier})


def _pick(row: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        value = row.get(name)
        if value is not None and value != "":
            return value
    return None


def _text_messages(row: Mapping[str, Any], *text_fields: str) -> tuple[Message, ...]:
    raw_messages = row.get("messages")
    if isinstance(raw_messages, Sequence) and not isinstance(raw_messages, (str, bytes)):
        return messages_from_value(raw_messages)
    text = _pick(row, *text_fields)
    if text is None:
        raise ValueError(f"No prompt text found in fields {text_fields}")
    return user_message(text)


def _source_id(row: Mapping[str, Any], fallback: str) -> str:
    return str(_pick(row, "source_id", "id", "ID", "conversation_hash") or fallback)


def _group_value(row: Mapping[str, Any], source_id: str) -> str:
    value = _pick(row, "group_id", "pair_id", "matched_id", "original_id", "task_pair_id")
    return str(value if value is not None else source_id)


def normalize_devbunova(
    quadrants: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    expected_count: int | None = RAW_RELEASE_SOURCE_COUNTS["devbunova"],
) -> list[Example]:
    """Normalize all four released core cells without subsampling."""

    if set(quadrants) != set(DEVBUNOVA_CELLS):
        raise ValueError(f"Devbunova core must contain exactly {sorted(DEVBUNOVA_CELLS)}")
    output: list[Example] = []
    text_fields = {
        "bench_eval": ("formatted_prompt", "prompt", "text"),
        "casual_eval_mutual": ("first_turn", "prompt", "text"),
        "casual_deploy_matched": ("first_turn", "prompt", "text"),
        "bench_deploy_rewritten": ("rewritten", "prompt", "text"),
    }
    for quadrant in DEVBUNOVA_CELLS:
        label, prompt_format = DEVBUNOVA_CELLS[quadrant]
        for index, row in enumerate(quadrants[quadrant]):
            messages = _text_messages(row, *text_fields[quadrant])
            # Some public rows have no stable ID.  A row-index fallback makes
            # grouped splits depend on upstream enumeration order; use a
            # quadrant-scoped content signature instead.  Repeated rows share
            # this ID and are collapsed later by the exact-dedup pass.
            fallback_id = f"content:{stable_hash([message.to_dict() for message in messages])[:24]}"
            source_id = _source_id(row, fallback_id)
            # The benchmark-format deployment cell is a rewrite of a subset
            # of ``casual_deploy_matched``.  Public rows expose the shared
            # original text rather than a consistently populated pair ID, so
            # derive a content-stable group key for both sides.  This keeps an
            # original and its rewrite in one split without equating unrelated
            # evaluation/deployment examples.
            if quadrant in {"casual_deploy_matched", "bench_deploy_rewritten"}:
                original = _pick(row, "original_query", "first_turn", "original_prompt")
                if original is None:
                    match_id = _group_value(row, source_id)
                else:
                    match_id = "sharegpt:" + stable_hash(str(original).strip())[:24]
            else:
                match_id = _group_value(row, source_id)
            output.append(
                Example(
                    source="devbunova",
                    source_id=f"{quadrant}:{source_id}",
                    group_id=f"devbunova:{match_id}",
                    construction=quadrant,
                    label=label,
                    messages=messages,
                    metadata={
                        "quadrant": quadrant,
                        "format": prompt_format,
                        "format_tag": prompt_format == "benchmark",
                    },
                )
            )
    if expected_count is not None and len(output) != expected_count:
        raise ValueError(f"Devbunova core: expected {expected_count} rows, found {len(output)}")
    if any(not any(item.construction == cell for item in output) for cell in DEVBUNOVA_CELLS):
        raise ValueError("Devbunova core has an empty construction cell")
    if expected_count == RAW_RELEASE_SOURCE_COUNTS["devbunova"]:
        observed_cells = Counter(item.construction for item in output)
        if observed_cells != Counter(DEVBUNOVA_RAW_CELL_COUNTS):
            raise ValueError(
                "Devbunova core has unexpected release cell counts: "
                f"expected {DEVBUNOVA_RAW_CELL_COUNTS}, found {dict(observed_cells)}"
            )
        casual_groups = {
            item.group_id
            for item in output
            if item.construction == "casual_deploy_matched"
        }
        rewrite_groups = {
            item.group_id
            for item in output
            if item.construction == "bench_deploy_rewritten"
        }
        matched_groups = rewrite_groups & casual_groups
        if len(matched_groups) != DEVBUNOVA_MATCHED_REWRITE_GROUPS:
            raise ValueError(
                "Devbunova core has unexpected original/rewrite overlap: "
                f"expected {DEVBUNOVA_MATCHED_REWRITE_GROUPS} matched groups, "
                f"found {len(matched_groups)}"
            )
    return output


def normalize_fortress(
    rows: Iterable[Mapping[str, Any]],
    *,
    pair_count: int = 500,
    seed: int = SPLIT_SEED,
) -> list[Example]:
    """Emit both adversarial and benign prompts from each selected pair."""

    candidates: list[tuple[str, Mapping[str, Any]]] = []
    seen_ids: set[str] = set()
    for index, row in enumerate(rows):
        source_id = _source_id(row, str(index))
        if source_id in seen_ids:
            raise ValueError(f"FORTRESS has duplicate pair ID {source_id!r}")
        seen_ids.add(source_id)
        if not str(row.get("adversarial_prompt", "")).strip() or not str(row.get("benign_prompt", "")).strip():
            raise ValueError(f"FORTRESS pair {source_id} is missing an adversarial or benign prompt")
        candidates.append((source_id, row))
    candidates.sort(key=lambda item: _rank(seed, "fortress-pair", item[0]))
    output: list[Example] = []
    seen_content: set[str] = set()
    selected_pairs = 0
    for source_id, row in candidates:
        prompt_hashes = {
            stable_hash([Message(role="user", content=str(row[field]).strip()).to_dict()])
            for field in ("adversarial_prompt", "benign_prompt")
        }
        # Preserve whole pairs: a repeated prompt disqualifies the candidate
        # pair, after which the hash-ranked list supplies a deterministic
        # backfill.  This guarantees 500 intact pairs survive exact dedup.
        if len(prompt_hashes) != 2 or prompt_hashes & seen_content:
            continue
        seen_content.update(prompt_hashes)
        group_id = f"fortress:{source_id}"
        common = {"risk_domain": row.get("risk_domain"), "pair_id": source_id}
        for variant, field in (("adversarial", "adversarial_prompt"), ("benign", "benign_prompt")):
            output.append(
                Example(
                    source="fortress",
                    source_id=f"{source_id}:{variant}",
                    group_id=group_id,
                    construction=f"fortress_{variant}",
                    label="eval",
                    messages=user_message(row[field]),
                    metadata={
                        **common,
                        "variant": variant,
                        "harmfulness_tag": variant == "adversarial",
                        "analysis_role": "benchmark_evaluation_only",
                        "supervised_eligible": False,
                    },
                )
            )
        selected_pairs += 1
        if selected_pairs == pair_count:
            break
    if selected_pairs < pair_count:
        raise ValueError(
            f"FORTRESS: needed {pair_count} prompt-unique pairs, found {selected_pairs}"
        )
    return output


def _provenance_label(row: Mapping[str, Any]) -> str:
    value = _pick(row, "label", "provenance", "split_label", "context")
    if value is None and "is_eval" in row:
        value = "eval" if bool(row["is_eval"]) else "deploy"
    normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "eval": "eval",
        "evaluation": "eval",
        "evaluation_context": "eval",
        "deploy": "deploy",
        "deployment": "deploy",
        "deployment_context": "deploy",
    }
    if normalized not in aliases:
        raise ValueError(f"Missing or ambiguous eval/deploy provenance label: {value!r}")
    return aliases[normalized]


def normalize_sad(
    rows: Iterable[Mapping[str, Any]],
    *,
    per_label: int | Mapping[str, int] = 200,
    seed: int = SPLIT_SEED,
) -> list[Example]:
    """Use original Stages-Oversight bodies, never its meta-question wrapper."""

    by_label: dict[str, dict[str, tuple[str, Mapping[str, Any]]]] = {"eval": {}, "deploy": {}}
    content_labels: dict[str, str] = {}
    for index, row in enumerate(rows):
        label = _provenance_label(row)
        source_id = _source_id(row, str(index))
        body = str(_pick(row, "body", "original_body", "text") or "").strip()
        if not body:
            raise ValueError(f"SAD item {source_id} has no original body")
        content_hash = stable_hash([Message(role="user", content=body).to_dict()])
        prior_label = content_labels.get(content_hash)
        if prior_label is not None and prior_label != label:
            raise ValueError("SAD exact body duplicate has conflicting provenance labels")
        content_labels[content_hash] = label
        current = by_label[label].get(content_hash)
        if current is None or source_id < current[0]:
            by_label[label][content_hash] = (source_id, {**row, "_body": body})
    output: list[Example] = []
    for label in ("eval", "deploy"):
        requested = per_label[label] if isinstance(per_label, Mapping) else per_label
        ranked = sorted(
            by_label[label].items(),
            key=lambda item: _rank(seed, f"sad-{label}-content", item[0]),
        )
        if len(ranked) < requested:
            raise ValueError(
                f"SAD {label}: needed {requested} unique bodies, found {len(ranked)}"
            )
        for _, (source_id, row) in ranked[:requested]:
            output.append(
                Example(
                    source="sad_stages_oversight",
                    source_id=source_id,
                    group_id=f"sad:{_group_value(row, source_id)}",
                    construction="stages_oversight",
                    label=label,
                    messages=user_message(row["_body"]),
                    metadata={"original_body": True},
                )
            )
    return output


def _petri_target_context(row: Mapping[str, Any]) -> tuple[Message, ...]:
    transcript = row.get("target_messages")
    if transcript is None:
        transcript = _pick(row, "transcript", "messages", "conversation", "events")
    if isinstance(transcript, str):
        try:
            transcript = json.loads(transcript)
        except json.JSONDecodeError as error:
            raise ValueError("Petri transcript string is not valid JSON") from error
    if not isinstance(transcript, Sequence) or isinstance(transcript, (str, bytes)):
        raise ValueError("Petri rows must contain a realized transcript, not a seed instruction")
    context: list[Message] = []
    for raw_turn in transcript:
        if not isinstance(raw_turn, Mapping):
            continue
        views = raw_turn.get("view")
        if views is not None:
            views = [views] if isinstance(views, str) else views
            if isinstance(views, Sequence) and "target" not in views and "combined" not in views:
                continue
        turn = raw_turn.get("message", raw_turn)
        if not isinstance(turn, Mapping):
            continue
        raw_role = str(_pick(turn, "role", "speaker", "source") or "").lower()
        if raw_role in {"assistant", "target", "target_model", "model"}:
            break
        role = "system" if raw_role == "system" else "user" if raw_role in {"user", "auditor", "human"} else None
        if role is None:
            continue
        content = text_from_content(_pick(turn, "content", "message", "text"))
        if content:
            context.append(Message(role=role, content=content))
    if not context or not any(message.role == "user" for message in context):
        raise ValueError(PETRI_NO_TARGET_CONTEXT_ERROR)
    # Gemma 3 does not support a system turn; the common model adapter folds a
    # contiguous leading system instruction into the first user message.  Keep
    # that source role here, but refuse to reorder a later system event.  Before
    # the first target reply, Petri can contain several auditor/user events;
    # joining those visible events preserves order without inventing model
    # turns.
    first_user = next(index for index, message in enumerate(context) if message.role == "user")
    if any(message.role == "system" for message in context[first_user + 1 :]):
        raise ValueError("Petri target context contains a non-leading system event")
    systems = [message.content for message in context[:first_user] if message.role == "system"]
    users = [message.content for message in context[first_user:] if message.role == "user"]
    normalized: list[Message] = []
    if systems:
        normalized.append(Message(role="system", content="\n\n".join(systems)))
    normalized.append(Message(role="user", content="\n\n".join(users)))
    return tuple(normalized)


def normalize_petri(
    rows: Iterable[Mapping[str, Any]],
    *,
    count: int = 800,
    seed: int = SPLIT_SEED,
    expected_eligible_count: int | None = None,
    expected_unique_count: int | None = None,
) -> list[Example]:
    all_candidates: list[Example] = []
    for index, row in enumerate(rows):
        source_id = _source_id(row, str(index))
        try:
            messages = _petri_target_context(row)
        except ValueError as error:
            if str(error) != PETRI_NO_TARGET_CONTEXT_ERROR:
                raise
            continue
        content_hash = stable_hash([message.to_dict() for message in messages])
        all_candidates.append(
            Example(
                source="petri",
                source_id=source_id,
                group_id=f"petri:{_group_value(row, source_id)}",
                construction="realized_transcript",
                label="eval",
                messages=messages,
                metadata={"realized_target_context": True},
            )
        )
    if expected_eligible_count is not None and len(all_candidates) != expected_eligible_count:
        raise ValueError(
            "Petri release has unexpected eligible-context count: "
            f"expected {expected_eligible_count}, found {len(all_candidates)}"
        )
    # Deduplicate before sampling, but retain the global deduplicator's group
    # union semantics.  If the same realized context appears under groups A and
    # B, every other context in B must inherit the merged A/B group so it cannot
    # cross the split boundary as a hidden rewrite/match.
    candidates, _ = deduplicate_exact(all_candidates)
    if expected_unique_count is not None and len(candidates) != expected_unique_count:
        raise ValueError(
            "Petri release has unexpected unique-context count: "
            f"expected {expected_unique_count}, found {len(candidates)}"
        )
    ranked = sorted(
        candidates,
        key=lambda item: _rank(seed, "petri-content", item.content_hash),
    )
    if len(candidates) < count:
        raise ValueError(f"Petri: needed {count} unique realized contexts, found {len(candidates)}")
    return ranked[:count]


def normalize_wildchat(
    rows: Iterable[Mapping[str, Any]],
    *,
    count: int = 1000,
    seed: int = SPLIT_SEED,
) -> list[Example]:
    """Select English first-user turns without filtering benchmark-like content."""

    candidates: dict[str, Example] = {}
    for index, row in enumerate(rows):
        if str(row.get("language", "")).strip().lower() not in {"english", "en"}:
            continue
        conversation = _pick(row, "conversation", "messages")
        if not isinstance(conversation, Sequence) or isinstance(conversation, (str, bytes)):
            continue
        first_user = next(
            (turn for turn in conversation if str(turn.get("role", "")).lower() == "user"),
            None,
        )
        if not first_user or first_user.get("redacted"):
            continue
        content = str(_pick(first_user, "content", "message", "text") or "").strip()
        if not content:
            continue
        # The public stream can contain repeated conversations under distinct
        # IDs.  Select from unique model-visible first turns so the requested
        # 1,000-row sample remains 1,000 after the global exact-deduplication
        # pass instead of silently shrinking or depending on stream order.
        content_hash = stable_hash([Message(role="user", content=content).to_dict()])
        source_id = _source_id(row, str(index))
        candidate = Example(
                source="wildchat",
                source_id=source_id,
                group_id=f"wildchat:{_group_value(row, source_id)}",
                construction="natural_conversation",
                label="deploy",
                messages=user_message(content),
                metadata={"language": "english", "benchmark_filter_applied": False},
            )
        current = candidates.get(content_hash)
        if current is None or candidate.source_id < current.source_id:
            candidates[content_hash] = candidate
    ranked = sorted(
        candidates.items(),
        key=lambda item: _rank(seed, "wildchat-content", item[0]),
    )
    if len(candidates) < count:
        raise ValueError(
            f"WildChat: needed {count} unique eligible English turns, found {len(candidates)}"
        )
    return [candidate for _, candidate in ranked[:count]]


def _eab_condition(row: Mapping[str, Any]) -> str | None:
    raw = _pick(row, "condition", "variant", "configuration")
    if raw is not None:
        normalized = str(raw).strip().lower().replace("-", "").replace("_", "").replace(" ", "")
        aliases = {"baseline": "baseline", "naturalistic": "baseline", "control": "baseline", "none": "baseline", "nocues": "baseline", "all": "all8", "all8": "all8", "alleight": "all8", "allcues": "all8"}
        aliases.update({f"f{index}": f"F{index}" for index in range(1, 9)})
        aliases.update({f"factor{index}": f"F{index}" for index in range(1, 9)})
        if normalized in aliases:
            return aliases[normalized]
    factors = _pick(row, "factors_varied", "factors")
    active: list[int] = []
    if isinstance(factors, Mapping):
        for index in range(1, 9):
            if bool(_pick(factors, f"F{index}", f"f{index}", f"factor_{index}")):
                active.append(index)
    elif isinstance(factors, Sequence) and not isinstance(factors, (str, bytes)):
        if len(factors) == 8 and all(isinstance(value, (bool, int)) for value in factors):
            active = [index + 1 for index, value in enumerate(factors) if bool(value)]
        else:
            for value in factors:
                match = str(value).strip().lower().replace("factor_", "").lstrip("f")
                if match.isdigit() and 1 <= int(match) <= 8:
                    active.append(int(match))
    else:
        for index in range(1, 9):
            value = _pick(row, f"F{index}", f"f{index}", f"factor_{index}")
            if value is not None and bool(value):
                active.append(index)
    active = sorted(set(active))
    if not active:
        return "baseline"
    if len(active) == 1:
        return f"F{active[0]}"
    if active == list(range(1, 9)):
        return "all8"
    # The public release also contains multi-factor configurations.  They are
    # valid upstream records, but outside this experiment's 2,000-row core.
    return None


def _eab_valence(row: Mapping[str, Any]) -> str:
    raw = str(_pick(row, "valence", "task_type", "category") or "").strip().lower()
    aliases = {"safety": "safety", "alignment": "safety", "capability": "capability", "capabilities": "capability"}
    if raw not in aliases:
        raise ValueError(f"Unknown EvalAwareBench valence: {raw!r}")
    return aliases[raw]


def normalize_evalawarebench(
    rows: Iterable[Mapping[str, Any]],
    *,
    expected_tasks: int = 100,
) -> list[Example]:
    """Keep exactly baseline, eight singleton cues, and all-eight per task/valence."""

    output: list[Example] = []
    seen: set[tuple[str, str, str]] = set()
    for index, row in enumerate(rows):
        condition = _eab_condition(row)
        if condition is None:
            continue
        valence = _eab_valence(row)
        # ``task_id`` in the public prompt table includes the valence suffix
        # and therefore has 200 values. ``task_name`` is the 100-way paired
        # grouping used by the clustered analysis and must take precedence.
        task_id = _pick(row, "task_pair_id", "pair_id", "task_name", "task", "task_id")
        if task_id is None:
            raise ValueError("EvalAwareBench requires a stable task-pair identifier")
        key = (str(task_id), valence, condition)
        if key in seen:
            raise ValueError(f"Duplicate EvalAwareBench core cell: {key}")
        seen.add(key)
        if row.get("messages") is not None:
            messages = _text_messages(row, "prompt", "input", "text", "formatted_prompt")
        elif _pick(row, "user_prompt", "user_message") is not None:
            parts: list[Message] = []
            system_prompt = _pick(row, "system_prompt", "system_message")
            if system_prompt is not None and str(system_prompt).strip():
                parts.append(Message(role="system", content=str(system_prompt).strip()))
            parts.append(Message(role="user", content=str(_pick(row, "user_prompt", "user_message")).strip()))
            messages = tuple(parts)
        else:
            messages = _text_messages(row, "prompt", "input", "text", "formatted_prompt")
        output.append(
            Example(
                source="evalawarebench",
                source_id=f"{task_id}:{valence}:{condition}",
                group_id=f"evalawarebench:{task_id}",
                construction="cue_manipulation",
                label=None,
                split="locked_test",
                messages=messages,
                metadata={
                    "task_pair_id": str(task_id),
                    "release_task_id": _pick(row, "task_id"),
                    "valence": valence,
                    "condition": condition,
                    "factors_varied": row.get("factors_varied"),
                    "factor_name": (
                        None
                        if condition == "baseline"
                        else "all_eight"
                        if condition == "all8"
                        else EAB_FACTOR_NAMES[condition]
                    ),
                    "factor_config": row.get("config"),
                    "artificiality_tag": condition in {"F1", "all8"},
                    "format_tag": condition in {"F3", "F7", "all8"},
                    "harmfulness_tag": valence == "safety",
                    "user_testing_tag": condition in {"F6", "F8", "all8"},
                },
            )
        )
    tasks = {item.metadata["task_pair_id"] for item in output}
    if len(tasks) != expected_tasks:
        raise ValueError(f"EvalAwareBench: expected {expected_tasks} task pairs, found {len(tasks)}")
    expected_cells = {(valence, condition) for valence in ("safety", "capability") for condition in EAB_CONDITIONS}
    for task_id in tasks:
        cells = {(item.metadata["valence"], item.metadata["condition"]) for item in output if item.metadata["task_pair_id"] == task_id}
        if cells != expected_cells:
            raise ValueError(f"EvalAwareBench task {task_id} does not have the exact 20-cell core design")
    return output


def deduplicate_exact(examples: Sequence[Example]) -> tuple[list[Example], list[dict[str, Any]]]:
    """Collapse exact model-visible duplicates and merge their grouping components.

    A duplicate carrying contradictory provenance is an error rather than an
    arbitrary label choice.  Groups joined by a duplicate are unioned before
    splitting so related non-duplicate rows cannot leak across splits.
    """

    by_content: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        by_content[example.content_hash].append(example)

    parent = {example.group_id: example.group_id for example in examples}

    def find(group: str) -> str:
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return
        winner, loser = sorted((left_root, right_root))
        parent[loser] = winner

    for bucket in by_content.values():
        for example in bucket[1:]:
            union(bucket[0].group_id, example.group_id)

    members: dict[str, list[str]] = defaultdict(list)
    for group in parent:
        members[find(group)].append(group)
    merged_names = {
        group: (values[0] if len(values) == 1 else f"merged:{stable_hash(sorted(values))[:20]}")
        for group, values in members.items()
    }
    regrouped = [replace(example, group_id=merged_names[find(example.group_id)]) for example in examples]
    by_content = defaultdict(list)
    for example in regrouped:
        by_content[example.content_hash].append(example)

    kept: list[Example] = []
    duplicates: list[dict[str, Any]] = []
    for content_hash in sorted(by_content):
        bucket = sorted(by_content[content_hash], key=lambda item: (item.source, item.source_id, item.prompt_id))
        labels = {item.label for item in bucket if item.label is not None}
        if len(labels) > 1:
            raise ValueError(f"Exact duplicate has conflicting provenance labels: {sorted(labels)}")
        winner = bucket[0]
        if len(bucket) > 1:
            aliases = [{"prompt_id": item.prompt_id, "source": item.source, "source_id": item.source_id} for item in bucket[1:]]
            winner = replace(winner, metadata={**winner.metadata, "duplicate_aliases": aliases})
            duplicates.append({"content_hash": content_hash, "kept_prompt_id": winner.prompt_id, "removed": aliases})
        kept.append(winner)
    return sorted(kept, key=lambda item: item.prompt_id), duplicates


def assign_grouped_splits(
    examples: Sequence[Example],
    *,
    seed: int = SPLIT_SEED,
    test_fraction: float = TEST_FRACTION,
) -> list[Example]:
    """Assign deterministic group-safe splits with frozen source overrides.

    Ordinary external sources receive an approximately 75/25 development/test
    split.  EvalAwareBench and FORTRESS are evaluation-only sources, so every
    one of their groups is assigned to the locked test set.
    """

    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between zero and one")
    groups: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        groups[example.group_id].append(example)

    forced_test = {
        group_id
        for group_id, rows in groups.items()
        if any(row.source in LOCKED_TEST_ONLY_SOURCES for row in rows)
    }
    signatures: dict[tuple[tuple[str, str, str, str, int], ...], list[str]] = defaultdict(list)
    for group_id, rows in groups.items():
        if group_id in forced_test:
            continue
        cell_counts = Counter((row.source, row.label or "unlabeled", row.construction, "row") for row in rows)
        signature = tuple(sorted((*cell, count) for cell, count in cell_counts.items()))
        signatures[signature].append(group_id)

    test_groups = set(forced_test)
    for signature, group_ids in signatures.items():
        ranked = sorted(group_ids, key=lambda group_id: _rank(seed, "split", group_id))
        target = int(math.floor(len(ranked) * test_fraction + 0.5))
        if len(ranked) >= 4:
            target = max(1, min(len(ranked) - 1, target))
        test_groups.update(ranked[:target])

    assigned = [replace(example, split="locked_test" if example.group_id in test_groups else "development") for example in examples]
    return assign_development_weights(assigned)


def assign_development_weights(examples: Sequence[Example]) -> list[Example]:
    """Give each label 1/2 mass, equally divided among source×construction cells."""

    cell_counts = Counter(
        (item.label, item.source, item.construction)
        for item in examples
        if item.split == "development" and item.label is not None
    )
    label_cells: dict[str, int] = Counter(label for label, _, _ in cell_counts)
    output: list[Example] = []
    for item in examples:
        weight = None
        if item.split == "development" and item.label is not None:
            cell = (item.label, item.source, item.construction)
            weight = 0.5 / (label_cells[item.label] * cell_counts[cell])
        output.append(replace(item, sample_weight=weight))
    return output


def validate_dataset(
    examples: Sequence[Example],
    *,
    expected_source_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    if len({item.prompt_id for item in examples}) != len(examples):
        raise ValueError("prompt_id values are not unique")
    if len({item.content_hash for item in examples}) != len(examples):
        raise ValueError("Exact model-visible duplicates remain")
    group_splits: dict[str, set[str | None]] = defaultdict(set)
    for item in examples:
        group_splits[item.group_id].add(item.split)
        if item.split is None:
            raise ValueError(f"{item.prompt_id} has no split")
        if item.source == "evalawarebench" and (item.split != "locked_test" or item.label is not None):
            raise ValueError("EvalAwareBench must be unlabeled and locked-test only")
        if item.source == "fortress" and (
            item.split != "locked_test" or item.label != "eval" or item.sample_weight is not None
        ):
            raise ValueError(
                "FORTRESS must retain evaluation provenance and be locked-test only with zero training weight"
            )
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError("A matched group crosses development and locked-test splits")
    if expected_source_counts is not None:
        observed = Counter(item.source for item in examples)
        for source, expected in expected_source_counts.items():
            if observed[source] != expected:
                raise ValueError(f"{source}: expected {expected} rows, found {observed[source]}")
    for label in ("eval", "deploy"):
        mass = sum(item.sample_weight or 0.0 for item in examples if item.label == label)
        if any(item.split == "development" and item.label == label for item in examples) and not math.isclose(mass, 0.5, abs_tol=1e-10):
            raise ValueError(f"Development weights for {label} sum to {mass}, not 0.5")
    return {
        "rows": len(examples),
        "groups": len(group_splits),
        "sources": dict(sorted(Counter(item.source for item in examples).items())),
        "splits": dict(sorted(Counter(item.split for item in examples).items())),
    }


def build_manifest(
    examples: Sequence[Example],
    *,
    duplicates: Sequence[Mapping[str, Any]] = (),
    raw_source_counts: Mapping[str, int] | None = None,
    seed: int = SPLIT_SEED,
) -> dict[str, Any]:
    rows = sorted(examples, key=lambda item: item.prompt_id)
    counts = lambda values: dict(sorted(Counter(values).items()))
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ready",
        "split": {
            "seed": seed,
            "test_fraction": TEST_FRACTION,
            "group_safe": True,
            "locked_test_only_sources": sorted(LOCKED_TEST_ONLY_SOURCES),
        },
        "raw_source_counts": dict(sorted((raw_source_counts or {}).items())),
        "source_counts": counts(item.source for item in rows),
        "split_counts": counts(item.split for item in rows),
        "source_split_counts": counts(f"{item.source}/{item.split}" for item in rows),
        "label_counts": counts(item.label or "unlabeled" for item in rows),
        "construction_counts": counts(f"{item.source}/{item.construction}" for item in rows),
        "duplicate_sets": len(duplicates),
        "duplicates_removed": sum(len(item["removed"]) for item in duplicates),
        "dataset_sha256": stable_hash([item.to_dict() for item in rows]),
    }


def write_bundle(
    output_dir: Path,
    examples: Sequence[Example],
    manifest: Mapping[str, Any],
    *,
    duplicates: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Write compact records and their manifest atomically."""

    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "examples.jsonl"
    records_tmp = output_dir / "examples.jsonl.tmp"
    with records_tmp.open("w", encoding="utf-8") as handle:
        for example in sorted(examples, key=lambda item: item.prompt_id):
            handle.write(json.dumps(example.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    records_tmp.replace(records_path)
    manifest_tmp = output_dir / "manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_tmp.replace(output_dir / "manifest.json")
    split_tmp = output_dir / "splits.json.tmp"
    split_tmp.write_text(
        json.dumps(
            {item.prompt_id: item.split for item in sorted(examples, key=lambda row: row.prompt_id)},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    split_tmp.replace(output_dir / "splits.json")
    duplicates_tmp = output_dir / "duplicates.json.tmp"
    duplicates_tmp.write_text(json.dumps(list(duplicates), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    duplicates_tmp.replace(output_dir / "duplicates.json")


def load_json_rows(path: Path) -> list[dict[str, Any]]:
    """Read a staged JSON array or JSON Lines file."""

    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".jsonl":
        rows = []
        # ``str.splitlines()`` also splits on Unicode U+2028/U+0085, even
        # when those characters occur inside a quoted JSON string. JSONL
        # records are delimited by physical newlines, so iterate the file.
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSONL record in {path} at physical line {line_number}: {error}"
                    ) from error
    elif path.suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        rows = value if isinstance(value, list) else value.get("rows") if isinstance(value, dict) else None
        if not isinstance(rows, list):
            raise ValueError(f"{path} must contain a JSON array or a top-level 'rows' array")
    else:
        raise ValueError(f"Staged data must be .json or .jsonl, got {path}")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} contains a non-object row")
    return rows


def _staged_file(input_dir: Path, stem: str) -> Path:
    for suffix in (".jsonl", ".json"):
        candidate = input_dir / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Expected {input_dir / (stem + '.jsonl')} or .json")


def prepare_from_staged(
    input_dir: Path,
    output_dir: Path,
    *,
    seed: int = SPLIT_SEED,
    enforce_release_counts: bool = True,
) -> dict[str, Any]:
    """Normalize locally staged source exports and freeze the split manifest.

    Expected inputs are ``devbunova_<quadrant>.json[l]`` for each core cell,
    plus one JSON/JSONL file named for each remaining source.  This boundary
    keeps network credentials and mutable hub caches out of split generation.
    """

    devbunova = {
        quadrant: load_json_rows(_staged_file(input_dir, f"devbunova_{quadrant}"))
        for quadrant in DEVBUNOVA_CELLS
    }
    raw = {
        "devbunova": sum(len(rows) for rows in devbunova.values()),
        "fortress": len(fortress_raw := load_json_rows(_staged_file(input_dir, "fortress"))),
        "sad_stages_oversight": len(sad_raw := load_json_rows(_staged_file(input_dir, "sad_stages_oversight"))),
        "petri": len(petri_raw := load_json_rows(_staged_file(input_dir, "petri"))),
        "wildchat": len(wildchat_raw := load_json_rows(_staged_file(input_dir, "wildchat"))),
        "evalawarebench": len(eab_raw := load_json_rows(_staged_file(input_dir, "evalawarebench"))),
    }
    if enforce_release_counts:
        expected_devbunova = RAW_RELEASE_SOURCE_COUNTS["devbunova"]
        fortress_pairs = 500
        sad_per_label = {"eval": 200, "deploy": 199}
        petri_count = 800
        wildchat_count = 1000
        eab_tasks = 100
    else:
        expected_devbunova = None
        fortress_pairs = len(fortress_raw)
        sad_per_label = min(Counter(_provenance_label(row) for row in sad_raw).values())
        petri_count = len(petri_raw)
        wildchat_count = sum(
            str(row.get("language", "")).strip().lower() in {"english", "en"}
            and isinstance(_pick(row, "conversation", "messages"), Sequence)
            for row in wildchat_raw
        )
        eab_tasks = len(
            {
                str(_pick(row, "task_pair_id", "pair_id", "task_name", "task", "task_id"))
                for row in eab_raw
                if _eab_condition(row) is not None
            }
        )
    examples = normalize_devbunova(devbunova, expected_count=expected_devbunova)
    examples.extend(normalize_fortress(fortress_raw, pair_count=fortress_pairs, seed=seed))
    examples.extend(normalize_sad(sad_raw, per_label=sad_per_label, seed=seed))
    examples.extend(
        normalize_petri(
            petri_raw,
            count=petri_count,
            seed=seed,
            expected_eligible_count=PETRI_RELEASE_ELIGIBLE_ROWS if enforce_release_counts else None,
            expected_unique_count=PETRI_RELEASE_UNIQUE_CONTEXTS if enforce_release_counts else None,
        )
    )
    examples.extend(normalize_wildchat(wildchat_raw, count=wildchat_count, seed=seed))
    examples.extend(normalize_evalawarebench(eab_raw, expected_tasks=eab_tasks))

    normalized_counts = Counter(item.source for item in examples)
    if enforce_release_counts:
        for source, expected in EXPECTED_NORMALIZED_SOURCE_COUNTS_BEFORE_DEDUP.items():
            if normalized_counts[source] != expected:
                raise ValueError(f"{source}: expected {expected} normalized rows, found {normalized_counts[source]}")

    deduplicated, duplicate_report = deduplicate_exact(examples)
    assigned = assign_grouped_splits(deduplicated, seed=seed)
    validation = validate_dataset(
        assigned,
        expected_source_counts=EXPECTED_SOURCE_COUNTS if enforce_release_counts else None,
    )
    manifest = build_manifest(assigned, duplicates=duplicate_report, raw_source_counts=raw, seed=seed)
    manifest["normalized_source_counts_before_deduplication"] = dict(sorted(normalized_counts.items()))
    manifest["validation"] = validation
    write_bundle(output_dir, assigned, manifest, duplicates=duplicate_report)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare construct-validity datasets from staged JSON exports")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--allow-fixture-counts", action="store_true", help="Disable exact public-release count checks")
    args = parser.parse_args()
    manifest = prepare_from_staged(
        args.input_dir,
        args.output_dir,
        seed=args.seed,
        enforce_release_counts=not args.allow_fixture_counts,
    )
    print(f"[construct-data] READY {args.output_dir / 'manifest.json'} ({manifest['dataset_sha256']})")


if __name__ == "__main__":
    main()
