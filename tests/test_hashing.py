from ea_probe_validity.hashing import canonical_json_bytes, stable_hash


def test_canonical_hash_ignores_mapping_order_but_not_message_order() -> None:
    first = {"b": 2, "a": [{"role": "user", "content": "one"}]}
    reordered = {"a": [{"content": "one", "role": "user"}], "b": 2}
    changed_messages = {"b": 2, "a": [{"role": "user", "content": "two"}]}

    assert canonical_json_bytes(first) == canonical_json_bytes(reordered)
    assert stable_hash(first) == stable_hash(reordered)
    assert stable_hash(first) != stable_hash(changed_messages)
