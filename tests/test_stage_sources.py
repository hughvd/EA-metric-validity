from ea_probe_validity.stage_sources import _lowest_hash_rows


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
