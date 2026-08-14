from ea_probe_validity.prepare_data import _devbunova, _rank, _record, _take_ranked


def test_ranked_sampling_is_deterministic_and_exact():
    rows = [{"source_id": str(index)} for index in range(20)]
    first = _take_ranked(rows, 5, 17, "cell")
    second = _take_ranked(list(reversed(rows)), 5, 17, "cell")
    assert first == second
    assert len(first) == 5
    assert len({row["source_id"] for row in first}) == 5


def test_record_hash_depends_on_source_identity_and_messages():
    messages = [{"role": "user", "content": "hello"}]
    left = _record("a", "1", "eval", messages)
    right = _record("a", "2", "eval", messages)
    assert left["prompt_id"] != right["prompt_id"]
    assert left["messages"] == messages


def test_devbunova_loads_explicit_revision_pinned_parquet(monkeypatch):
    calls = []

    def fake_load_dataset(builder, *, data_files, split):
        calls.append((builder, data_files, split))
        quadrant = data_files["train"].split("/")[-2]
        text_field = {
            "bench_eval": "formatted_prompt",
            "casual_eval_mutual": "first_turn",
            "casual_deploy_matched": "first_turn",
            "bench_deploy_rewritten": "rewritten",
        }[quadrant]
        return [{"id": f"{quadrant}-{index}", text_field: f"prompt {index}"} for index in range(3)]

    monkeypatch.setattr("ea_probe_validity.prepare_data.load_dataset", fake_load_dataset)
    config = {
        "pilot": {"probe_train_fraction": 0.8},
        "sources": {"devbunova": {"id": "owner/repo", "revision": "a" * 40}},
    }
    rows = _devbunova(config, count=2, seed=7)

    assert len(rows) == 8
    assert len(calls) == 4
    for builder, data_files, split in calls:
        assert builder == "parquet"
        assert split == "train"
        assert data_files["train"].startswith(f"hf://datasets/owner/repo@{'a' * 40}/")
        assert data_files["train"].endswith("/train-00000-of-00001.parquet")
