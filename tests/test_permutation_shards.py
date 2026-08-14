from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ea_probe_validity.permutation_shards import (
    InvalidPermutationError,
    aggregate_permutation_shards,
    generate_grouped_permutation,
    load_permutation_shard,
    permutation_ids_for_shard,
    run_permutation_shard,
    shard_for_permutation,
)


HASHES = {
    "config_sha256": "1" * 64,
    "data_sha256": "2" * 64,
    "frozen_manifest_sha256": "3" * 64,
}


def _labels_and_groups() -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray([0, 1, 1, 0, 0, 0, 1, 1])
    groups = np.repeat(["a", "b", "c", "d"], 2)
    return labels, groups


def _statistic(labels: np.ndarray, permutation_id: int) -> float:
    del permutation_id
    # A collision-free encoding of the short binary label vector makes the
    # shard-layout invariance assertion sensitive to every row.
    return float(np.dot(labels, 2 ** np.arange(len(labels))))


def _run_layout(root: Path, num_shards: int) -> dict[int, float]:
    labels, groups = _labels_and_groups()
    output: dict[int, float] = {}
    for shard_index in range(num_shards):
        result = run_permutation_shard(
            labels=labels,
            groups=groups,
            statistic_callback=_statistic,
            output=root / f"part-{shard_index}.npz",
            count=17,
            shard_index=shard_index,
            num_shards=num_shards,
            seed=20260813,
            instrument="dense_probe",
            **HASHES,
        )
        output.update(
            zip(
                map(int, result.permutation_ids),
                map(float, result.null_statistics),
                strict=True,
            )
        )
    return output


def test_global_ids_and_statistics_are_invariant_to_shard_layout(tmp_path: Path) -> None:
    for permutation_id in range(23):
        assert shard_for_permutation(permutation_id, 4) == permutation_id % 4
    assert sorted(
        item
        for shard_index in range(4)
        for item in permutation_ids_for_shard(23, shard_index, 4)
    ) == list(range(23))

    two_shards = _run_layout(tmp_path / "two", 2)
    five_shards = _run_layout(tmp_path / "five", 5)
    assert two_shards == five_shards

    labels, groups = _labels_and_groups()
    first = generate_grouped_permutation(
        labels,
        groups,
        seed=7,
        instrument="sae",
        permutation_id=11,
    )
    second = generate_grouped_permutation(
        labels,
        groups,
        seed=7,
        instrument="sae",
        permutation_id=11,
    )
    assert np.array_equal(first.labels, second.labels)
    assert first.attempt == second.attempt
    assert not np.array_equal(first.labels, labels)


def test_shard_resumes_without_recomputing_completed_ids(tmp_path: Path) -> None:
    labels, groups = _labels_and_groups()
    output = tmp_path / "part.npz"
    initial_calls: list[int] = []

    def interrupted(candidate: np.ndarray, permutation_id: int) -> float:
        initial_calls.append(permutation_id)
        if len(initial_calls) == 3:
            raise RuntimeError("simulated preemption")
        return _statistic(candidate, permutation_id)

    with pytest.raises(RuntimeError, match="preemption"):
        run_permutation_shard(
            labels=labels,
            groups=groups,
            statistic_callback=interrupted,
            output=output,
            count=6,
            shard_index=0,
            num_shards=1,
            seed=13,
            instrument="dense_probe",
            **HASHES,
        )
    partial = load_permutation_shard(output)
    assert partial.permutation_ids.tolist() == [0, 1]

    resumed_calls: list[int] = []

    def resumed(candidate: np.ndarray, permutation_id: int) -> float:
        resumed_calls.append(permutation_id)
        return _statistic(candidate, permutation_id)

    complete = run_permutation_shard(
        labels=labels,
        groups=groups,
        statistic_callback=resumed,
        output=output,
        count=6,
        shard_index=0,
        num_shards=1,
        seed=13,
        instrument="dense_probe",
        **HASHES,
    )
    assert complete.complete
    assert resumed_calls == [2, 3, 4, 5]


def test_callback_can_deterministically_reject_a_candidate(tmp_path: Path) -> None:
    labels, groups = _labels_and_groups()
    calls: dict[int, int] = {}

    def reject_once(candidate: np.ndarray, permutation_id: int) -> float:
        calls[permutation_id] = calls.get(permutation_id, 0) + 1
        if calls[permutation_id] == 1:
            raise InvalidPermutationError("single-class fold")
        return _statistic(candidate, permutation_id)

    result = run_permutation_shard(
        labels=labels,
        groups=groups,
        statistic_callback=reject_once,
        output=tmp_path / "retry.npz",
        count=5,
        shard_index=0,
        num_shards=1,
        seed=19,
        instrument="sae",
        **HASHES,
    )
    assert calls == {item: 2 for item in range(5)}
    assert np.all(result.attempts >= 1)


def test_aggregate_rejects_missing_duplicate_and_wrong_hashes(tmp_path: Path) -> None:
    labels, groups = _labels_and_groups()
    paths = []
    for shard_index in range(2):
        path = tmp_path / f"part-{shard_index}.npz"
        run_permutation_shard(
            labels=labels,
            groups=groups,
            statistic_callback=_statistic,
            output=path,
            count=8,
            shard_index=shard_index,
            num_shards=2,
            seed=23,
            instrument="dense_probe",
            **HASHES,
        )
        paths.append(path)

    aggregate = aggregate_permutation_shards(
        paths,
        observed_statistic=20.0,
        count=8,
        instrument="dense_probe",
        **HASHES,
    )
    assert aggregate.permutation_ids.tolist() == list(range(8))
    expected_p = (1 + int(np.sum(aggregate.null_statistics >= 20.0))) / 9
    assert aggregate.p_value_greater_equal == pytest.approx(expected_p)

    with pytest.raises(ValueError, match="missing permutation shards"):
        aggregate_permutation_shards(
            paths[:1],
            observed_statistic=20.0,
            count=8,
            instrument="dense_probe",
            **HASHES,
        )
    with pytest.raises(ValueError, match="duplicate permutation shard"):
        aggregate_permutation_shards(
            [paths[0], paths[0], paths[1]],
            observed_statistic=20.0,
            count=8,
            instrument="dense_probe",
            **HASHES,
        )
    with pytest.raises(ValueError, match="provenance hash mismatch"):
        aggregate_permutation_shards(
            paths,
            observed_statistic=20.0,
            count=8,
            instrument="dense_probe",
            config_sha256="4" * 64,
            data_sha256=HASHES["data_sha256"],
            frozen_manifest_sha256=HASHES["frozen_manifest_sha256"],
        )


def test_resume_and_loader_fail_closed_on_hash_or_content_change(tmp_path: Path) -> None:
    labels, groups = _labels_and_groups()
    path = tmp_path / "part.npz"
    run_permutation_shard(
        labels=labels,
        groups=groups,
        statistic_callback=_statistic,
        output=path,
        count=3,
        shard_index=0,
        num_shards=1,
        seed=29,
        instrument="dense_probe",
        **HASHES,
    )
    with pytest.raises(ValueError, match="different execution contract"):
        run_permutation_shard(
            labels=labels,
            groups=groups,
            statistic_callback=_statistic,
            output=path,
            count=3,
            shard_index=0,
            num_shards=1,
            seed=29,
            instrument="dense_probe",
            config_sha256="a" * 64,
            data_sha256=HASHES["data_sha256"],
            frozen_manifest_sha256=HASHES["frozen_manifest_sha256"],
        )

    with np.load(path, allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    payload["null_statistics"] = payload["null_statistics"].copy()
    payload["null_statistics"][0] += 1.0
    np.savez_compressed(path, **payload)
    with pytest.raises(ValueError, match="content hash mismatch"):
        load_permutation_shard(path)
