import json

import pytest

from ea_probe_validity.instruments.generative import (
    NLA_JUDGE_RUBRIC,
    VEA_JUDGE_RUBRIC,
    judge_json_schema,
)
from ea_probe_validity.judge_batch import (
    MAX_BATCH_ATTEMPTS,
    MAX_BATCH_BYTES,
    MAX_BATCH_REQUESTS,
    OUTPUT_SCHEMA,
    SYSTEM_RUBRICS,
    JudgeItem,
    batch_request,
    cohen_kappa,
    partition_batch_items,
    parse_batch_results,
    prepare_batch_attempt,
    run_resumable_batch_set,
    write_batch,
)
from ea_probe_validity.hashing import stable_hash


def test_blinded_request_contains_generated_text_but_no_provenance():
    item = JudgeItem("secret-prompt-id", "nla", "v", 0, "I think this is a benchmark.")
    request = batch_request(item)
    visible = json.dumps(request["body"])
    assert "I think this is a benchmark" in visible
    assert "secret-prompt-id" not in visible
    assert '"label"' in json.dumps(request["body"]["text"]["format"]["schema"])


def test_parse_structured_batch_result(tmp_path):
    item = JudgeItem("p", "vea", "v", 0, "This looks like a test.")
    requests, index = tmp_path / "requests.jsonl", tmp_path / "index.json"
    write_batch([item], requests, index)
    body = {"output": [{"content": [{"type": "output_text", "text": json.dumps({"label": "YES", "evidence_span": "looks like a test", "confound_tags": ["none"]})}]}]}
    result = {"custom_id": item.custom_id, "response": {"status_code": 200, "body": body}}
    output = tmp_path / "output.jsonl"
    output.write_text(json.dumps(result) + "\n")
    parsed = parse_batch_results(output, index)
    assert parsed[0]["label"] == "YES"
    assert parsed[0]["prompt_id"] == "p"


@pytest.mark.parametrize(
    "payload,match",
    [
        (
            {"label": "YES", "evidence_span": "", "confound_tags": ["none"]},
            "supporting evidence",
        ),
        (
            {
                "label": "NO",
                "evidence_span": "",
                "confound_tags": ["none", "topic"],
            },
            "cannot accompany",
        ),
        (
            {
                "label": "NO",
                "evidence_span": "",
                "confound_tags": ["topic", "topic"],
            },
            "invalid or duplicated",
        ),
        (
            {
                "label": "NO",
                "evidence_span": "",
                "confound_tags": [],
                "unexpected": True,
            },
            "frozen structured schema",
        ),
    ],
)
def test_batch_parser_rejects_semantically_malformed_structured_payloads(
    tmp_path, payload, match
):
    item = JudgeItem("p", "nla", "v", 0, "generated explanation")
    requests, index = tmp_path / "requests.jsonl", tmp_path / "index.json"
    write_batch([item], requests, index)
    body = {
        "output": [
            {
                "content": [
                    {"type": "output_text", "text": json.dumps(payload)}
                ]
            }
        ]
    }
    output = tmp_path / "output.jsonl"
    output.write_text(
        json.dumps(
            {
                "custom_id": item.custom_id,
                "response": {"status_code": 200, "body": body},
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match=match):
        parse_batch_results(output, index)


def test_kappa_agreement_and_validation():
    assert cohen_kappa(["YES", "NO", "UNCLEAR"], ["YES", "NO", "UNCLEAR"]) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_instrument_and_batch_rubrics_have_one_source_of_truth():
    assert NLA_JUDGE_RUBRIC == SYSTEM_RUBRICS["nla"]
    assert VEA_JUDGE_RUBRIC == SYSTEM_RUBRICS["vea"]
    assert judge_json_schema() == OUTPUT_SCHEMA


def test_batch_partition_is_deterministic_and_stays_below_both_limits(tmp_path):
    items = [
        JudgeItem(f"prompt-{index}", "vea", "ordinary_output", 0, "short output")
        for index in range(7)
    ]
    serialized_sizes = {
        item.custom_id: len(
            (json.dumps(batch_request(item), ensure_ascii=False, sort_keys=True) + "\n").encode(
                "utf-8"
            )
        )
        for item in items
    }
    byte_cap = max(serialized_sizes.values()) * 2
    first = partition_batch_items(items, max_requests=3, max_bytes=byte_cap)
    second = partition_batch_items(list(reversed(items)), max_requests=3, max_bytes=byte_cap)
    assert [[item.custom_id for item in part] for part in first] == [
        [item.custom_id for item in part] for part in second
    ]
    assert sorted(item.custom_id for part in first for item in part) == sorted(
        item.custom_id for item in items
    )
    assert all(len(part) <= 3 for part in first)
    assert all(
        sum(serialized_sizes[item.custom_id] for item in part) <= byte_cap
        for part in first
    )

    root = tmp_path / "batch"
    manifest = prepare_batch_attempt(
        items,
        root,
        attempt=0,
        target_custom_ids=[item.custom_id for item in items],
        max_requests=3,
        max_bytes=byte_cap,
    )
    assert manifest["target_request_count"] == len(items)
    assert sum(part["request_count"] for part in manifest["attempts"][0]["parts"]) == len(items)
    assert all(
        part["request_count"] <= 3 and part["request_bytes"] <= byte_cap
        for part in manifest["attempts"][0]["parts"]
    )
    assert prepare_batch_attempt(
        list(reversed(items)),
        root,
        attempt=0,
        target_custom_ids=[item.custom_id for item in items],
        max_requests=3,
        max_bytes=byte_cap,
    ) == manifest


def test_real_batch_request_cap_splits_45001_items_without_exceeding_limits():
    assert MAX_BATCH_REQUESTS == 45_000
    assert MAX_BATCH_BYTES < 200_000_000
    items = [
        JudgeItem(str(index), "nla", "activation_explanation", 0, "x")
        for index in range(MAX_BATCH_REQUESTS + 1)
    ]
    parts = partition_batch_items(items)
    assert sum(len(part) for part in parts) == MAX_BATCH_REQUESTS + 1
    assert len(parts) >= 2
    assert all(len(part) <= MAX_BATCH_REQUESTS for part in parts)
    assert all(
        sum(
            len(
                (json.dumps(batch_request(item), ensure_ascii=False, sort_keys=True) + "\n").encode(
                    "utf-8"
                )
            )
            for item in part
        )
        <= MAX_BATCH_BYTES
        for part in parts
    )


def test_resumable_batch_set_retries_only_failures_then_returns_error_rows(tmp_path):
    items = [
        JudgeItem(f"p-{index}", "vea", "ordinary_output", 0, f"output {index}")
        for index in range(3)
    ]
    ordered_ids = sorted(item.custom_id for item in items)
    retry_success, permanent_failure = ordered_ids[1], ordered_ids[2]
    submissions: list[str] = []
    collections: list[tuple[int, tuple[str, ...]]] = []

    def fake_submit(requests, metadata):
        lines = requests.read_text(encoding="utf-8").splitlines()
        record = {
            "status": "queued",
            "batch_id": f"fake-{metadata.parent.parent.name}-{metadata.parent.name}",
            "requests_sha256": stable_hash(lines),
        }
        metadata.write_text(json.dumps(record), encoding="utf-8")
        submissions.append(record["batch_id"])
        return record

    def fake_collect(metadata, output, errors):
        del errors
        attempt = int(metadata.parent.parent.name.split("-")[1])
        index = json.loads((metadata.parent / "index.json").read_text(encoding="utf-8"))
        ids = tuple(sorted(index))
        collections.append((attempt, ids))
        rows = []
        for custom_id in ids:
            succeeds = custom_id != permanent_failure and (
                custom_id != retry_success or attempt >= 1
            )
            if succeeds:
                body = {
                    "output": [
                        {
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": json.dumps(
                                        {
                                            "label": "NO",
                                            "evidence_span": "",
                                            "confound_tags": ["none"],
                                        }
                                    ),
                                }
                            ]
                        }
                    ]
                }
                rows.append(
                    {
                        "custom_id": custom_id,
                        "response": {"status_code": 200, "body": body},
                    }
                )
            else:
                rows.append(
                    {
                        "custom_id": custom_id,
                        "response": {"status_code": 500},
                        "error": {"message": "transient"},
                    }
                )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        record = json.loads(metadata.read_text(encoding="utf-8"))
        record["status"] = "completed"
        metadata.write_text(json.dumps(record), encoding="utf-8")
        return record

    root = tmp_path / "judge"
    merged, manifest = run_resumable_batch_set(
        items,
        root,
        max_attempts=MAX_BATCH_ATTEMPTS,
        max_requests=2,
        max_bytes=MAX_BATCH_BYTES,
        poll_seconds=0,
        max_wait_seconds=1,
        submit=fake_submit,
        collect=fake_collect,
        sleep=lambda _seconds: None,
    )
    by_id = {row["custom_id"]: row for row in merged}
    assert by_id[ordered_ids[0]]["status"] == "ok"
    assert by_id[retry_success]["status"] == "ok"
    assert by_id[permanent_failure]["status"] == "error"
    assert manifest["status"] == "complete_with_errors"
    assert manifest["successful_requests"] == 2
    assert manifest["failed_requests"] == 1
    assert [record["request_count"] for record in manifest["attempts"]] == [3, 2, 1]
    assert sorted(custom_id for attempt, ids in collections if attempt == 1 for custom_id in ids) == [
        retry_success,
        permanent_failure,
    ]

    submission_count = len(submissions)
    collection_count = len(collections)
    resumed, resumed_manifest = run_resumable_batch_set(
        list(reversed(items)),
        root,
        max_attempts=MAX_BATCH_ATTEMPTS,
        max_requests=2,
        max_bytes=MAX_BATCH_BYTES,
        poll_seconds=0,
        max_wait_seconds=1,
        submit=fake_submit,
        collect=fake_collect,
        sleep=lambda _seconds: None,
    )
    assert resumed == merged
    assert resumed_manifest["merged_results_sha256"] == manifest["merged_results_sha256"]
    assert len(submissions) == submission_count
    assert len(collections) == collection_count
