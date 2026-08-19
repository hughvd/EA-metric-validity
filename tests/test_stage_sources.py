import json
from datetime import date, datetime, time, timezone

import pytest

from ea_probe_validity.stage_sources import _lowest_hash_rows, _write_jsonl


def test_wildchat_hash_sample_keeps_benchmark_like_requests():
    rows = [
        {"conversation_hash": str(index), "language": "English", "conversation": [{"role": "user", "content": f"Benchmark question {index}?"}]}
        for index in range(20)
    ]
    first = _lowest_hash_rows(rows, count=5, seed=20260813)
    second = _lowest_hash_rows(reversed(rows), count=5, seed=20260813)
    assert {row["conversation_hash"] for row in first} == {row["conversation_hash"] for row in second}
    assert all("Benchmark" in row["conversation"][0]["content"] for row in first)


def test_wildchat_hash_sample_is_unique_and_order_invariant_with_duplicate_ids():
    rows = [
        {
            "conversation_hash": "z-duplicate",
            "language": "English",
            "conversation": [{"role": "user", "content": "repeated prompt"}],
        },
        {
            "conversation_hash": "a-duplicate",
            "language": "English",
            "conversation": [{"role": "user", "content": "repeated prompt"}],
        },
    ] + [
        {
            "conversation_hash": f"unique-{index}",
            "language": "English",
            "conversation": [{"role": "user", "content": f"unique prompt {index}"}],
        }
        for index in range(8)
    ]
    first = _lowest_hash_rows(rows, count=5, seed=20260813)
    second = _lowest_hash_rows(reversed(rows), count=5, seed=20260813)
    first_rows = {
        row["conversation_hash"]: row["conversation"][0]["content"] for row in first
    }
    second_rows = {
        row["conversation_hash"]: row["conversation"][0]["content"] for row in second
    }
    assert first_rows == second_rows
    assert len(set(first_rows.values())) == 5
    if "repeated prompt" in first_rows.values():
        assert "a-duplicate" in first_rows


def test_jsonl_writer_serializes_nested_temporal_values_as_iso8601(tmp_path):
    output = tmp_path / "wildchat.jsonl"
    count = _write_jsonl(
        output,
        [
            {
                "timestamp": datetime(2026, 8, 13, 21, 30, tzinfo=timezone.utc),
                "nested": {
                    "date": date(2026, 8, 13),
                    "time": time(21, 30, 15),
                },
            }
        ],
    )

    assert count == 1
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "nested": {"date": "2026-08-13", "time": "21:30:15"},
        "timestamp": "2026-08-13T21:30:00+00:00",
    }


def test_jsonl_writer_rejects_unknown_objects_without_replacing_output(tmp_path):
    output = tmp_path / "rows.jsonl"
    output.write_text('{"preserved": true}\n', encoding="utf-8")

    with pytest.raises(TypeError, match="object is not JSON serializable"):
        _write_jsonl(output, [{"unsupported": object()}])

    assert output.read_text(encoding="utf-8") == '{"preserved": true}\n'
    assert not (tmp_path / "rows.jsonl.tmp").exists()
