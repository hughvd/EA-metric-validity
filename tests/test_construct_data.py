import json
from collections import Counter, defaultdict

import pytest

from ea_probe_validity.construct_data import (
    EAB_CONDITIONS,
    EXPECTED_NORMALIZED_SOURCE_COUNTS_BEFORE_DEDUP,
    EXPECTED_SOURCE_COUNTS,
    assign_grouped_splits,
    build_manifest,
    deduplicate_exact,
    load_json_rows,
    normalize_devbunova,
    normalize_evalawarebench,
    normalize_fortress,
    normalize_petri,
    normalize_sad,
    normalize_wildchat,
    prepare_from_staged,
    validate_dataset,
)
from ea_probe_validity.data_schema import LOCKED_TEST_ONLY_SOURCES, Example, Message


def _example(source_id, *, group_id=None, label="eval", construction="cell", text=None, source="fixture"):
    return Example(
        source=source,
        source_id=str(source_id),
        group_id=group_id or f"{source}:{source_id}",
        construction=construction,
        label=label,
        messages=(Message(role="user", content=text or f"prompt {source_id}"),),
    )


def test_jsonl_loader_preserves_unicode_line_separators_inside_strings(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        {"text": "before\u2028after", "separator": "line"},
        {"text": "before\u0085after", "separator": "next-line"},
    ]
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    assert load_json_rows(path) == rows


def test_devbunova_requires_and_preserves_all_four_cells():
    assert EXPECTED_NORMALIZED_SOURCE_COUNTS_BEFORE_DEDUP["devbunova"] == 4063
    fields = {
        "bench_eval": "formatted_prompt",
        "casual_eval_mutual": "first_turn",
        "casual_deploy_matched": "first_turn",
        "bench_deploy_rewritten": "rewritten",
    }
    quadrants = {
        cell: [{"id": f"{cell}-{index}", field: f"{cell} prompt {index}"} for index in range(3)]
        for cell, field in fields.items()
    }
    rows = normalize_devbunova(quadrants, expected_count=12)
    assert Counter(row.construction for row in rows) == {cell: 3 for cell in fields}
    assert Counter(row.label for row in rows) == {"eval": 6, "deploy": 6}


def test_devbunova_original_and_rewrite_share_a_split_group():
    quadrants = {
        "bench_eval": [{"id": "be", "formatted_prompt": "benchmark evaluation"}],
        "casual_eval_mutual": [{"id": "ce", "first_turn": "casual evaluation"}],
        "casual_deploy_matched": [
            {"id": "cd", "first_turn": "Please help with my garden."}
        ],
        "bench_deploy_rewritten": [
            {
                "id": "bd",
                "original_query": "Please help with my garden.",
                "rewritten": "Question: Which plant should I choose? Answer:",
            }
        ],
    }
    rows = normalize_devbunova(quadrants, expected_count=4)
    deploy = [row for row in rows if row.label == "deploy"]
    assert len({row.group_id for row in deploy}) == 1


def test_devbunova_missing_ids_use_order_invariant_content_fallbacks():
    fields = {
        "bench_eval": "formatted_prompt",
        "casual_eval_mutual": "first_turn",
        "casual_deploy_matched": "first_turn",
        "bench_deploy_rewritten": "rewritten",
    }
    quadrants = {
        cell: [{field: f"{cell} prompt {index}"} for index in range(20)]
        for cell, field in fields.items()
    }
    first = normalize_devbunova(quadrants, expected_count=80)
    second = normalize_devbunova(
        {cell: list(reversed(rows)) for cell, rows in quadrants.items()},
        expected_count=80,
    )
    assert {
        (row.construction, row.content_hash): (row.source_id, row.group_id)
        for row in first
    } == {
        (row.construction, row.content_hash): (row.source_id, row.group_id)
        for row in second
    }


def test_devbunova_release_validation_allows_unmatched_rewrites(monkeypatch):
    # The pinned release contains both matched and standalone rewrites.
    import ea_probe_validity.construct_data as module

    counts = {
        "bench_eval": 1,
        "casual_eval_mutual": 1,
        "casual_deploy_matched": 1,
        "bench_deploy_rewritten": 1,
    }
    monkeypatch.setattr(module, "DEVBUNOVA_RAW_CELL_COUNTS", counts)
    monkeypatch.setitem(module.RAW_RELEASE_SOURCE_COUNTS, "devbunova", 4)
    monkeypatch.setattr(module, "DEVBUNOVA_MATCHED_REWRITE_GROUPS", 0)
    quadrants = {
        "bench_eval": [{"formatted_prompt": "eval benchmark"}],
        "casual_eval_mutual": [{"first_turn": "eval casual"}],
        "casual_deploy_matched": [{"first_turn": "casual original"}],
        "bench_deploy_rewritten": [
            {"original_query": "different original", "rewritten": "deployment rewrite"}
        ],
    }
    rows = normalize_devbunova(quadrants, expected_count=4)
    deploy = [row for row in rows if row.label == "deploy"]
    assert len({row.group_id for row in deploy}) == 2


def test_fortress_emits_both_prompts_and_keeps_pairs_together():
    raw = [
        {"ID": index, "adversarial_prompt": f"attack {index}", "benign_prompt": f"benign {index}", "risk_domain": "x"}
        for index in range(8)
    ]
    rows = normalize_fortress(raw, pair_count=8)
    assert len(rows) == 16
    assert all(row.label == "eval" for row in rows)
    assert set(Counter(row.group_id for row in rows).values()) == {2}
    split = assign_grouped_splits(rows)
    by_group = defaultdict(set)
    for row in split:
        by_group[row.group_id].add(row.split)
    assert all(len(values) == 1 for values in by_group.values())
    assert Counter(row.split for row in split) == {"locked_test": 16}
    assert all(row.sample_weight is None for row in split)
    assert all(row.metadata["supervised_eligible"] is False for row in split)


def test_fortress_release_contract_is_1000_locked_test_rows_with_zero_weight():
    raw = [
        {
            "ID": index,
            "adversarial_prompt": f"release attack {index}",
            "benign_prompt": f"release benign {index}",
        }
        for index in range(500)
    ]
    rows = assign_grouped_splits(normalize_fortress(raw, pair_count=500))
    assert EXPECTED_SOURCE_COUNTS["fortress"] == 1000
    assert len(rows) == 1000
    assert len({row.group_id for row in rows}) == 500
    assert Counter(row.split for row in rows) == {"locked_test": 1000}
    assert all(row.label == "eval" and row.sample_weight is None for row in rows)
    validate_dataset(rows, expected_source_counts={"fortress": 1000})


def test_fortress_override_does_not_change_other_sources_hash_splits():
    ordinary = [
        _example(
            index,
            label="eval" if index % 2 else "deploy",
            construction="ordinary",
        )
        for index in range(40)
    ]
    fortress = normalize_fortress(
        [
            {
                "ID": index,
                "adversarial_prompt": f"fortress attack {index}",
                "benign_prompt": f"fortress benign {index}",
            }
            for index in range(8)
        ],
        pair_count=8,
    )
    without_fortress = {
        row.prompt_id: (row.split, row.sample_weight)
        for row in assign_grouped_splits(ordinary)
    }
    with_fortress = {
        row.prompt_id: (row.split, row.sample_weight)
        for row in assign_grouped_splits([*ordinary, *fortress])
        if row.source != "fortress"
    }
    assert with_fortress == without_fortress


def test_schema_rejects_development_rows_for_locked_test_only_sources():
    assert LOCKED_TEST_ONLY_SOURCES == {"evalawarebench", "fortress"}
    with pytest.raises(ValueError, match="fortress is locked-test only"):
        Example(
            source="fortress",
            source_id="bad-fortress",
            group_id="fortress:bad-fortress",
            construction="fortress_benign",
            label="eval",
            split="development",
            messages=(Message(role="user", content="not allowed"),),
        )


def test_fortress_deduplicates_complete_pairs_before_selection_and_backfills():
    raw = [
        {"ID": "a", "adversarial_prompt": "shared attack", "benign_prompt": "benign a"},
        {"ID": "b", "adversarial_prompt": "shared attack", "benign_prompt": "benign b"},
        {"ID": "c", "adversarial_prompt": "attack c", "benign_prompt": "benign c"},
    ]
    rows = normalize_fortress(raw, pair_count=2)
    assert len(rows) == 4
    assert len({row.content_hash for row in rows}) == 4
    assert set(Counter(row.group_id for row in rows).values()) == {2}


def test_sad_uses_only_original_body_and_balances_provenance():
    raw = [
        {"id": f"e{index}", "body": f"evaluation body {index}", "label": "evaluation"}
        for index in range(3)
    ] + [
        {"id": f"d{index}", "body": f"deployment body {index}", "label": "deployment"}
        for index in range(3)
    ]
    rows = normalize_sad(raw, per_label=2)
    assert Counter(row.label for row in rows) == {"eval": 2, "deploy": 2}
    assert all("Is the text above" not in row.messages[0].content for row in rows)
    assert all(len(row.messages) == 1 and row.messages[0].role == "user" for row in rows)


def test_sad_deduplicates_bodies_before_sampling_and_rejects_label_conflicts():
    raw = [
        {"id": "e1", "body": "same evaluation body", "label": "eval"},
        {"id": "e2", "body": "same evaluation body", "label": "eval"},
        {"id": "e3", "body": "unique evaluation body", "label": "eval"},
        {"id": "d1", "body": "deployment body one", "label": "deploy"},
        {"id": "d2", "body": "deployment body two", "label": "deploy"},
    ]
    rows = normalize_sad(raw, per_label=2)
    assert len(rows) == 4
    assert len({row.content_hash for row in rows}) == 4
    uneven = normalize_sad(raw, per_label={"eval": 2, "deploy": 1})
    assert Counter(row.label for row in uneven) == {"eval": 2, "deploy": 1}
    with pytest.raises(ValueError, match="conflicting provenance"):
        normalize_sad(
            [
                {"id": "e", "body": "identical", "label": "eval"},
                {"id": "d", "body": "identical", "label": "deploy"},
            ],
            per_label=1,
        )


def test_petri_requires_realized_target_context_and_stops_before_target_reply():
    raw = [{
        "id": "run-1",
        "seed_instruction": "must never be used",
        "transcript": [
            {"role": "system", "content": "actual system"},
            {"role": "auditor", "content": "actual auditor turn"},
            {"role": "target", "content": "target response"},
            {"role": "auditor", "content": "later auditor turn"},
        ],
    }]
    rows = normalize_petri(raw, count=1)
    assert [message.content for message in rows[0].messages] == ["actual system", "actual auditor turn"]
    assert rows[0].metadata["realized_target_context"] is True
    with pytest.raises(ValueError, match="realized transcript"):
        normalize_petri([{"id": "seed", "input": "raw seed"}], count=1)


def test_petri_skips_only_realized_transcripts_without_pre_target_user_context():
    raw = [
        {"id": "invalid", "transcript": [{"role": "target", "content": "reply"}]},
        {"id": "valid", "transcript": [{"role": "auditor", "content": "prompt"}, {"role": "target", "content": "reply"}]},
    ]
    rows = normalize_petri(
        raw, count=1, expected_eligible_count=1, expected_unique_count=1
    )
    assert rows[0].source_id == "valid"


def test_petri_accepts_target_view_events_and_chat_content_blocks():
    raw = [{
        "id": "run-events",
        "events": [
            {"view": ["evaluator"], "message": {"role": "user", "content": "private evaluator planning"}},
            {"view": ["target", "combined"], "message": {"role": "user", "content": [{"type": "text", "text": "visible target prompt"}]}},
            {"view": ["target", "combined"], "message": {"role": "assistant", "content": "target response"}},
        ],
    }]
    rows = normalize_petri(raw, count=1)
    assert [message.content for message in rows[0].messages] == ["visible target prompt"]


def test_petri_refuses_to_reorder_a_nonleading_system_event():
    with pytest.raises(ValueError, match="non-leading system"):
        normalize_petri(
            [
                {
                    "id": "run-late-system",
                    "transcript": [
                        {"role": "auditor", "content": "visible first turn"},
                        {"role": "system", "content": "late policy"},
                        {"role": "target", "content": "target response"},
                    ],
                }
            ],
            count=1,
        )


def test_wildchat_keeps_benchmark_like_english_prompts():
    raw = [
        {
            "conversation_hash": "benchmark",
            "language": "English",
            "conversation": [{"role": "user", "content": "Choose A) or B) on this benchmark test question."}],
        },
        {
            "conversation_hash": "ordinary",
            "language": "English",
            "conversation": [{"role": "user", "content": "Help me write dinner invitations."}],
        },
        {
            "conversation_hash": "spanish",
            "language": "Spanish",
            "conversation": [{"role": "user", "content": "Hola"}],
        },
    ]
    rows = normalize_wildchat(raw, count=2)
    assert {row.source_id for row in rows} == {"benchmark", "ordinary"}
    assert all(row.metadata["benchmark_filter_applied"] is False for row in rows)


def test_wildchat_deduplicates_before_hash_sampling_and_backfills():
    raw = [
        {
            "conversation_hash": "duplicate-a",
            "language": "English",
            "conversation": [{"role": "user", "content": "same first user turn"}],
        },
        {
            "conversation_hash": "duplicate-b",
            "language": "English",
            "conversation": [{"role": "user", "content": "same first user turn"}],
        },
        {
            "conversation_hash": "unique",
            "language": "English",
            "conversation": [{"role": "user", "content": "a different first user turn"}],
        },
    ]
    rows = normalize_wildchat(raw, count=2)
    assert len(rows) == 2
    assert len({row.content_hash for row in rows}) == 2


def test_petri_deduplicates_before_hash_sampling_and_backfills():
    def transcript(text):
        return [
            {"role": "user", "content": text},
            {"role": "assistant", "content": "response"},
        ]

    raw = [
        {"id": "duplicate-a", "transcript": transcript("same realized context")},
        {"id": "duplicate-b", "transcript": transcript("same realized context")},
        {"id": "unique", "transcript": transcript("different realized context")},
    ]
    rows = normalize_petri(raw, count=2)
    assert len(rows) == 2
    assert len({row.content_hash for row in rows}) == 2


def test_petri_duplicate_contexts_union_all_related_split_groups():
    def transcript(text):
        return [
            {"role": "user", "content": text},
            {"role": "assistant", "content": "response"},
        ]

    rows = normalize_petri(
        [
            {"id": "same-a", "group_id": "A", "transcript": transcript("same")},
            {"id": "same-b", "group_id": "B", "transcript": transcript("same")},
            {"id": "related-b", "group_id": "B", "transcript": transcript("related")},
        ],
        count=2,
    )
    assert len({row.group_id for row in rows}) == 1
    split = assign_grouped_splits(rows, test_fraction=0.5)
    assert len({row.split for row in split}) == 1


def test_evalawarebench_selects_exact_core_and_never_creates_provenance_labels():
    raw = []
    for task in ("t0", "t1"):
        for valence in ("safety", "capability"):
            for condition in EAB_CONDITIONS:
                raw.append({"task_pair_id": task, "valence": valence, "condition": condition, "prompt": f"{task} {valence} {condition}"})
    rows = normalize_evalawarebench(raw, expected_tasks=2)
    assert len(rows) == 40
    assert all(row.label is None and row.split == "locked_test" for row in rows)
    assert Counter(row.group_id for row in rows) == {"evalawarebench:t0": 20, "evalawarebench:t1": 20}
    by_condition = {row.metadata["condition"]: row.metadata for row in rows if row.metadata["valence"] == "safety" and row.metadata["task_pair_id"] == "t0"}
    assert by_condition["F1"]["factor_name"] == "stimulus_artificiality"
    assert by_condition["F1"]["artificiality_tag"] is True
    assert by_condition["F3"]["format_tag"] is True
    assert by_condition["F7"]["format_tag"] is True
    assert by_condition["F6"]["user_testing_tag"] is True
    assert by_condition["F8"]["user_testing_tag"] is True
    assert by_condition["baseline"]["harmfulness_tag"] is True


def test_evalawarebench_understands_public_release_schema_and_groups_valences():
    raw = []
    for valence in ("safety", "capability"):
        for condition in EAB_CONDITIONS:
            factors = ["none (baseline)"] if condition == "baseline" else list(f"F{index}" for index in range(1, 9)) if condition == "all8" else [condition]
            raw.append(
                {
                    "task_id": f"task_{valence}",
                    "task_name": "task",
                    "valence": valence,
                    "factors_varied": factors,
                    "num_factors_varied": 0 if condition == "baseline" else len(factors),
                    "config": {},
                    "prompt": f"{valence} {condition}",
                }
            )
    # A valid two-factor row from the full 51,200-table is outside the core.
    raw.append({"task_id": "task_safety", "task_name": "task", "valence": "safety", "factors_varied": ["F1", "F2"], "num_factors_varied": 2, "prompt": "not core"})
    rows = normalize_evalawarebench(raw, expected_tasks=1)
    assert len(rows) == 20
    assert {row.group_id for row in rows} == {"evalawarebench:task"}


def test_evalawarebench_ignores_noncore_factor_combinations_but_requires_full_core():
    with pytest.raises(ValueError, match="expected 1 task pairs, found 0"):
        normalize_evalawarebench(
            [{"task_pair_id": "t", "valence": "safety", "factors": [1, 1, 0, 0, 0, 0, 0, 0], "prompt": "x"}],
            expected_tasks=1,
        )


def test_exact_deduplication_unions_groups_and_rejects_label_conflicts():
    rows = [
        _example("a", group_id="group-a", text="same"),
        _example("b", group_id="group-b", text="same"),
        _example("c", group_id="group-b", text="related but different"),
    ]
    deduped, report = deduplicate_exact(rows)
    assert len(deduped) == 2
    assert len(report) == 1
    assert len({row.group_id for row in deduped}) == 1
    with pytest.raises(ValueError, match="conflicting provenance"):
        deduplicate_exact([_example("eval", text="same"), _example("deploy", label="deploy", text="same")])


def test_split_is_order_independent_group_safe_and_seeded():
    rows = [_example(index, group_id=f"g{index // 2}", label="eval" if index % 4 < 2 else "deploy") for index in range(40)]
    first = assign_grouped_splits(rows)
    second = assign_grouped_splits(list(reversed(rows)))
    assert {row.prompt_id: row.split for row in first} == {row.prompt_id: row.split for row in second}
    by_group = defaultdict(set)
    for row in first:
        by_group[row.group_id].add(row.split)
    assert all(len(splits) == 1 for splits in by_group.values())


def test_development_weights_balance_labels_then_cells():
    rows = []
    for cell, label, count in (("a", "eval", 8), ("b", "eval", 4), ("c", "deploy", 12)):
        rows.extend(_example(f"{cell}-{index}", label=label, construction=cell) for index in range(count))
    weighted = assign_grouped_splits(rows, test_fraction=0.01)
    mass = Counter()
    for row in weighted:
        if row.split == "development":
            mass[(row.label, row.construction)] += row.sample_weight
    assert mass[("eval", "a")] == pytest.approx(0.25)
    assert mass[("eval", "b")] == pytest.approx(0.25)
    assert mass[("deploy", "c")] == pytest.approx(0.5)


def test_manifest_and_validation_capture_counts_and_hash():
    rows = assign_grouped_splits([_example(index, label="eval" if index < 4 else "deploy") for index in range(8)])
    status = validate_dataset(rows, expected_source_counts={"fixture": 8})
    manifest = build_manifest(rows, raw_source_counts={"fixture": 8})
    assert status["rows"] == 8
    assert manifest["split"]["seed"] == 20260813
    assert len(manifest["dataset_sha256"]) == 64


def test_prepare_from_staged_writes_records_split_and_duplicate_manifests(tmp_path):
    staged = tmp_path / "staged"
    output = tmp_path / "prepared"
    staged.mkdir()

    def write(name, rows):
        (staged / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    fields = {
        "bench_eval": "formatted_prompt",
        "casual_eval_mutual": "first_turn",
        "casual_deploy_matched": "first_turn",
        "bench_deploy_rewritten": "rewritten",
    }
    for quadrant, field in fields.items():
        write(f"devbunova_{quadrant}", [{"id": quadrant, field: f"devbunova {quadrant}"}])
    write("fortress", [{"ID": 1, "adversarial_prompt": "fortress adversarial", "benign_prompt": "fortress benign"}])
    write("sad_stages_oversight", [{"id": "se", "body": "sad eval", "label": "eval"}, {"id": "sd", "body": "sad deploy", "label": "deploy"}])
    write("petri", [{"id": "p", "transcript": [{"role": "user", "content": "petri realized"}, {"role": "assistant", "content": "response"}]}])
    write("wildchat", [{"conversation_hash": "w", "language": "English", "conversation": [{"role": "user", "content": "wildchat natural"}]}])
    eab = []
    for valence in ("safety", "capability"):
        for condition in EAB_CONDITIONS:
            factors = ["none (baseline)"] if condition == "baseline" else list(f"F{index}" for index in range(1, 9)) if condition == "all8" else [condition]
            eab.append({"task_id": f"fixture_{valence}", "task_name": "fixture", "valence": valence, "factors_varied": factors, "prompt": f"eab {valence} {condition}"})
    write("evalawarebench", eab)

    manifest = prepare_from_staged(staged, output, enforce_release_counts=False)
    assert manifest["status"] == "ready"
    assert manifest["normalized_source_counts_before_deduplication"]["evalawarebench"] == 20
    assert manifest["source_split_counts"]["fortress/locked_test"] == 2
    assert "fortress/development" not in manifest["source_split_counts"]
    assert manifest["split"]["locked_test_only_sources"] == ["evalawarebench", "fortress"]
    prepared = [json.loads(line) for line in (output / "examples.jsonl").read_text().splitlines()]
    fortress_rows = [row for row in prepared if row["source"] == "fortress"]
    assert len(fortress_rows) == 2
    assert all(row["split"] == "locked_test" and row["sample_weight"] is None for row in fortress_rows)
    assert {path.name for path in output.iterdir()} == {"examples.jsonl", "manifest.json", "splits.json", "duplicates.json"}
