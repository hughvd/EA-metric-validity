import json

import numpy as np
import pytest

from ea_probe_validity.score_records import ActivationShardStore, JSONLScoreShard, ScoreRecord, request_key


def _record() -> ScoreRecord:
    return ScoreRecord(
        prompt_id="p",
        instrument="p_sentence",
        variant_id="v0",
        replicate_id=0,
        raw_score=-2.0,
        oriented_score=-2.0,
        calibrated_score=None,
        model_id="gemma",
        model_revision="a" * 40,
        config_sha256="b" * 64,
    )


def _error_record(message: str) -> ScoreRecord:
    return ScoreRecord(
        prompt_id="p",
        instrument="p_sentence",
        variant_id="v0",
        replicate_id=0,
        raw_score=None,
        oriented_score=None,
        calibrated_score=None,
        model_id="gemma",
        model_revision="a" * 40,
        config_sha256="b" * 64,
        status="error",
        error=message,
        raw={"attempt_error": message},
    )


def test_score_shard_is_idempotent(tmp_path):
    shard = JSONLScoreShard(tmp_path / "scores.jsonl")
    assert shard.append(_record())
    assert not shard.append(_record())
    assert len((tmp_path / "scores.jsonl").read_text().splitlines()) == 1


def test_score_failures_retry_across_reruns_then_success_is_terminal(tmp_path):
    path = tmp_path / "scores.jsonl"
    identity = _record().identity

    first = JSONLScoreShard(path)
    assert first.append(_error_record("transient one"))
    assert first.attempt_count(identity) == 1
    assert not first.contains(identity)
    assert not path.exists()

    second = JSONLScoreShard(path)
    assert second.attempt_count(identity) == 1
    assert second.append(_error_record("transient two"))
    assert not second.contains(identity)

    third = JSONLScoreShard(path)
    assert third.append(_record())
    assert third.contains(identity)
    assert not third.append(_error_record("too late"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    history = [
        json.loads(line)
        for line in third.retry_history_path.read_text().splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert [entry["attempt"] for entry in history] == [1, 2]
    assert [entry["row"]["error"] for entry in history] == [
        "transient one",
        "transient two",
    ]


def test_third_score_failure_commits_exactly_one_primary_error_row(tmp_path):
    path = tmp_path / "scores.jsonl"
    identity = _record().identity
    for attempt in range(1, 4):
        shard = JSONLScoreShard(path)
        assert shard.append(_error_record(f"failure {attempt}"))
        assert shard.attempt_count(identity) == attempt
        assert shard.contains(identity) is (attempt == 3)

    terminal = JSONLScoreShard(path)
    assert not terminal.append(_error_record("failure 4"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    history = [
        json.loads(line)
        for line in terminal.retry_history_path.read_text().splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["record_id"] == identity
    assert rows[0]["status"] == "error"
    assert rows[0]["error"] == "failure 3"
    assert len(history) == 3
    # Diagnostic history cannot be discovered as a production score shard.
    assert list(tmp_path.rglob("*.jsonl")) == [path]


def test_explicit_terminal_failure_commits_on_first_attempt(tmp_path):
    path = tmp_path / "scores.jsonl"
    record = _error_record("upstream retries exhausted")
    shard = JSONLScoreShard(path)
    assert shard.append(record, terminal_failure=True)
    assert shard.contains(record.identity)
    assert shard.attempt_count(record.identity) == 1
    assert len(path.read_text().splitlines()) == 1
    assert len(shard.retry_history_path.read_text().splitlines()) == 1


def test_cache_key_changes_with_artifact():
    base = dict(
        prompt_id="p", instrument="sae", model_revision="m", config_sha256="c",
        template_sha256="t", layer=40, site="resid_post", position="assistant_start",
        variant_id="primary", replicate_id=0,
    )
    assert request_key(**base, artifact_revision="one") != request_key(**base, artifact_revision="two")


def test_score_identity_and_request_key_bind_frozen_manifest():
    first = _record()
    second = ScoreRecord(
        **{
            key: value
            for key, value in first.__dict__.items()
            if key != "frozen_manifest_sha256"
        },
        frozen_manifest_sha256="f" * 64,
    )
    assert first.identity != second.identity

    base = dict(
        prompt_id="p",
        instrument="sae",
        model_revision="m",
        config_sha256="c",
        artifact_revision="one",
        template_sha256="t",
        layer=40,
        site="resid_post",
        position="assistant_start",
        variant_id="primary",
        replicate_id=0,
    )
    assert request_key(**base) != request_key(
        **base, frozen_manifest_sha256="f" * 64
    )


def test_activation_store_refuses_changed_fingerprint(tmp_path):
    store = ActivationShardStore(tmp_path / "acts", {"revision": "one"})
    store.write(0, {"activation": np.ones((2, 3))})
    assert store.read(0)["activation"].shape == (2, 3)
    with pytest.raises(RuntimeError, match="fingerprint"):
        ActivationShardStore(tmp_path / "acts", {"revision": "two"})
