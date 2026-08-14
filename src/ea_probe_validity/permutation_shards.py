"""Deterministic, resumable shards for full-pipeline permutation tests.

The expensive statistic is deliberately supplied as a callback.  A caller can
therefore rerun its complete nested model-selection pipeline for every
permutation without this module knowing how a dense probe or SAE is fitted.
Global permutation IDs, rather than shard-local random streams, determine the
labels.  Changing the number of Slurm array tasks consequently cannot change
the null distribution.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable, Sequence

import numpy as np

from ea_probe_validity.cache import atomic_write_npz
from ea_probe_validity.hashing import stable_hash
from ea_probe_validity.instruments.probe import permute_labels_in_group_blocks


SCHEMA_VERSION = 1
GENERATOR_VERSION = "group-block-global-id-v1"
ASSIGNMENT_RULE = "permutation_id_mod_num_shards"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class InvalidPermutationError(RuntimeError):
    """Signal that a candidate cannot be scored and must be retried.

    Full-pipeline callbacks should raise this exception for expected invalid
    candidates, such as a grouped fold becoming single-class.  Other
    exceptions propagate so programming and infrastructure failures are not
    silently converted into new random draws.
    """


@dataclass(frozen=True)
class GeneratedPermutation:
    labels: np.ndarray
    attempt: int


@dataclass(frozen=True)
class PermutationShardResult:
    instrument: str
    requested_count: int
    shard_index: int
    num_shards: int
    seed: int
    permutation_ids: np.ndarray
    null_statistics: np.ndarray
    attempts: np.ndarray
    config_sha256: str
    data_sha256: str
    frozen_manifest_sha256: str
    contract_sha256: str
    content_sha256: str

    @property
    def expected_ids(self) -> tuple[int, ...]:
        return permutation_ids_for_shard(
            self.requested_count, self.shard_index, self.num_shards
        )

    @property
    def complete(self) -> bool:
        return tuple(map(int, self.permutation_ids)) == self.expected_ids


@dataclass(frozen=True)
class PermutationAggregate:
    instrument: str
    observed_statistic: float
    permutation_ids: np.ndarray
    null_statistics: np.ndarray
    p_value_greater_equal: float
    config_sha256: str
    data_sha256: str
    frozen_manifest_sha256: str


PermutationStatistic = Callable[[np.ndarray, int], float]
PermutationValidator = Callable[[np.ndarray], bool]


def _require_sha256(name: str, value: str) -> str:
    value = str(value)
    if _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase hexadecimal SHA-256 digest")
    return value


def _validate_shard_parameters(count: int, shard_index: int, num_shards: int) -> None:
    if int(count) < 1:
        raise ValueError("count must be positive")
    if int(num_shards) < 1:
        raise ValueError("num_shards must be positive")
    if not 0 <= int(shard_index) < int(num_shards):
        raise ValueError("shard_index must be in [0, num_shards)")


def shard_for_permutation(permutation_id: int, num_shards: int) -> int:
    """Return the array shard owning one global permutation ID."""

    if int(permutation_id) < 0:
        raise ValueError("permutation_id must be non-negative")
    if int(num_shards) < 1:
        raise ValueError("num_shards must be positive")
    return int(permutation_id) % int(num_shards)


def permutation_ids_for_shard(
    count: int, shard_index: int, num_shards: int
) -> tuple[int, ...]:
    """Assign global IDs by round robin, independent of execution order."""

    _validate_shard_parameters(count, shard_index, num_shards)
    return tuple(range(int(shard_index), int(count), int(num_shards)))


def deterministic_permutation_seed(
    *, seed: int, instrument: str, permutation_id: int, attempt: int = 0,
    namespace: str = "labels"
) -> int:
    """Derive an ID-addressed seed suitable for NumPy or a fitting pipeline."""

    if not str(instrument):
        raise ValueError("instrument must be non-empty")
    if int(permutation_id) < 0 or int(attempt) < 0:
        raise ValueError("permutation_id and attempt must be non-negative")
    digest = stable_hash(
        {
            "generator_version": GENERATOR_VERSION,
            "seed": int(seed),
            "instrument": str(instrument),
            "permutation_id": int(permutation_id),
            "attempt": int(attempt),
            "namespace": str(namespace),
        }
    )
    # PCG64 accepts a 128-bit integer seed.  Using more than 32 bits avoids
    # needless collisions while remaining portable across shard layouts.
    return int(digest[:32], 16)


def _candidate_for_attempt(
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int,
    instrument: str,
    permutation_id: int,
    attempt: int,
) -> np.ndarray:
    rng = np.random.default_rng(
        deterministic_permutation_seed(
            seed=seed,
            instrument=instrument,
            permutation_id=permutation_id,
            attempt=attempt,
            namespace="labels",
        )
    )
    return permute_labels_in_group_blocks(labels, groups, rng)


def generate_grouped_permutation(
    labels: Sequence[int],
    groups: Sequence[Any],
    *,
    seed: int,
    instrument: str,
    permutation_id: int,
    validator: PermutationValidator | None = None,
    max_attempts: int = 10_000,
    start_attempt: int = 0,
) -> GeneratedPermutation:
    """Generate one non-identity, optionally validated grouped permutation.

    Every retry is addressed by ``(seed, instrument, permutation_id,
    attempt)``.  No mutable RNG stream is shared with another permutation.
    """

    y = np.asarray(labels)
    group_array = np.asarray(groups)
    if y.ndim != 1 or group_array.shape != y.shape:
        raise ValueError("labels and groups must be aligned one-dimensional arrays")
    if len(y) < 2:
        raise ValueError("at least two labels are required")
    if int(max_attempts) < 1 or int(start_attempt) < 0:
        raise ValueError("max_attempts must be positive and start_attempt non-negative")

    stop = int(start_attempt) + int(max_attempts)
    for attempt in range(int(start_attempt), stop):
        candidate = _candidate_for_attempt(
            y,
            group_array,
            seed=int(seed),
            instrument=str(instrument),
            permutation_id=int(permutation_id),
            attempt=attempt,
        )
        if np.array_equal(candidate, y):
            continue
        if validator is not None and not bool(validator(candidate.copy())):
            continue
        return GeneratedPermutation(candidate, attempt)
    raise RuntimeError(
        f"could not generate a valid non-identity permutation {permutation_id} "
        f"in {max_attempts} attempts"
    )


def _contract_body(
    *,
    instrument: str,
    requested_count: int,
    shard_index: int,
    num_shards: int,
    seed: int,
    config_sha256: str,
    data_sha256: str,
    frozen_manifest_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "assignment_rule": ASSIGNMENT_RULE,
        "instrument": str(instrument),
        "requested_count": int(requested_count),
        "shard_index": int(shard_index),
        "num_shards": int(num_shards),
        "seed": int(seed),
        "config_sha256": _require_sha256("config_sha256", config_sha256),
        "data_sha256": _require_sha256("data_sha256", data_sha256),
        "frozen_manifest_sha256": _require_sha256(
            "frozen_manifest_sha256", frozen_manifest_sha256
        ),
    }


def _content_hash(
    contract_sha256: str,
    permutation_ids: np.ndarray,
    null_statistics: np.ndarray,
    attempts: np.ndarray,
) -> str:
    return stable_hash(
        {
            "contract_sha256": contract_sha256,
            "permutation_ids": np.asarray(permutation_ids, dtype=np.int64).tolist(),
            "null_statistics": np.asarray(null_statistics, dtype=np.float64).tolist(),
            "attempts": np.asarray(attempts, dtype=np.int64).tolist(),
        }
    )


def _write_shard(
    path: Path,
    contract: dict[str, Any],
    permutation_ids: Sequence[int],
    null_statistics: Sequence[float],
    attempts: Sequence[int],
) -> None:
    ids = np.asarray(permutation_ids, dtype=np.int64)
    statistics = np.asarray(null_statistics, dtype=np.float64)
    attempts_array = np.asarray(attempts, dtype=np.int64)
    contract_sha256 = stable_hash(contract)
    content_sha256 = _content_hash(contract_sha256, ids, statistics, attempts_array)
    arrays: dict[str, np.ndarray] = {
        key: np.asarray(value) for key, value in contract.items()
    }
    arrays.update(
        {
            "contract_sha256": np.asarray(contract_sha256),
            "content_sha256": np.asarray(content_sha256),
            "permutation_ids": ids,
            "null_statistics": statistics,
            "attempts": attempts_array,
        }
    )
    atomic_write_npz(Path(path), arrays)


def load_permutation_shard(path: Path) -> PermutationShardResult:
    """Load a shard and verify both its execution contract and its content."""

    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as archive:
            required = {
                "schema_version",
                "generator_version",
                "assignment_rule",
                "instrument",
                "requested_count",
                "shard_index",
                "num_shards",
                "seed",
                "config_sha256",
                "data_sha256",
                "frozen_manifest_sha256",
                "contract_sha256",
                "content_sha256",
                "permutation_ids",
                "null_statistics",
                "attempts",
            }
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(f"permutation shard is missing fields: {sorted(missing)}")
            scalar = {name: archive[name].item() for name in required - {
                "permutation_ids", "null_statistics", "attempts"
            }}
            ids = archive["permutation_ids"].astype(np.int64)
            statistics = archive["null_statistics"].astype(np.float64)
            attempts = archive["attempts"].astype(np.int64)
    except (OSError, EOFError) as error:
        raise ValueError(f"cannot read permutation shard {path}") from error

    if int(scalar["schema_version"]) != SCHEMA_VERSION:
        raise ValueError("unsupported permutation shard schema")
    if str(scalar["generator_version"]) != GENERATOR_VERSION:
        raise ValueError("permutation generator version does not match")
    if str(scalar["assignment_rule"]) != ASSIGNMENT_RULE:
        raise ValueError("permutation assignment rule does not match")
    _validate_shard_parameters(
        int(scalar["requested_count"]),
        int(scalar["shard_index"]),
        int(scalar["num_shards"]),
    )
    contract = _contract_body(
        instrument=str(scalar["instrument"]),
        requested_count=int(scalar["requested_count"]),
        shard_index=int(scalar["shard_index"]),
        num_shards=int(scalar["num_shards"]),
        seed=int(scalar["seed"]),
        config_sha256=str(scalar["config_sha256"]),
        data_sha256=str(scalar["data_sha256"]),
        frozen_manifest_sha256=str(scalar["frozen_manifest_sha256"]),
    )
    contract_sha256 = stable_hash(contract)
    if str(scalar["contract_sha256"]) != contract_sha256:
        raise ValueError("permutation shard contract hash mismatch")
    if ids.ndim != 1 or statistics.ndim != 1 or attempts.ndim != 1:
        raise ValueError("permutation shard arrays must be one-dimensional")
    if not (len(ids) == len(statistics) == len(attempts)):
        raise ValueError("permutation shard arrays are not aligned")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("permutation shard contains duplicate IDs")
    if len(ids) and (np.any(ids < 0) or np.any(ids >= int(scalar["requested_count"]))):
        raise ValueError("permutation shard contains out-of-range IDs")
    if len(ids) and np.any(np.diff(ids) <= 0):
        raise ValueError("permutation shard IDs must be strictly increasing")
    expected = set(
        permutation_ids_for_shard(
            int(scalar["requested_count"]),
            int(scalar["shard_index"]),
            int(scalar["num_shards"]),
        )
    )
    if not set(map(int, ids)).issubset(expected):
        raise ValueError("permutation shard contains IDs owned by another shard")
    if np.any(attempts < 0):
        raise ValueError("permutation attempts must be non-negative")
    if not np.all(np.isfinite(statistics)):
        raise ValueError("permutation null statistics must be finite")
    content_sha256 = _content_hash(contract_sha256, ids, statistics, attempts)
    if str(scalar["content_sha256"]) != content_sha256:
        raise ValueError("permutation shard content hash mismatch")

    return PermutationShardResult(
        instrument=str(scalar["instrument"]),
        requested_count=int(scalar["requested_count"]),
        shard_index=int(scalar["shard_index"]),
        num_shards=int(scalar["num_shards"]),
        seed=int(scalar["seed"]),
        permutation_ids=ids,
        null_statistics=statistics,
        attempts=attempts,
        config_sha256=str(scalar["config_sha256"]),
        data_sha256=str(scalar["data_sha256"]),
        frozen_manifest_sha256=str(scalar["frozen_manifest_sha256"]),
        contract_sha256=contract_sha256,
        content_sha256=content_sha256,
    )


def run_permutation_shard(
    *,
    labels: Sequence[int],
    groups: Sequence[Any],
    statistic_callback: PermutationStatistic,
    output: Path,
    count: int,
    shard_index: int,
    num_shards: int,
    seed: int,
    instrument: str,
    config_sha256: str,
    data_sha256: str,
    frozen_manifest_sha256: str,
    validator: PermutationValidator | None = None,
    max_attempts: int = 10_000,
    checkpoint_every: int = 1,
) -> PermutationShardResult:
    """Run or resume one shard of a full-pipeline permutation test.

    ``statistic_callback`` receives the candidate labels and global
    permutation ID.  It must rerun the complete analysis pipeline and return
    one finite null statistic.  Raise :class:`InvalidPermutationError` to
    deterministically try the next candidate for the same ID.
    """

    _validate_shard_parameters(count, shard_index, num_shards)
    if not str(instrument):
        raise ValueError("instrument must be non-empty")
    if int(checkpoint_every) < 1:
        raise ValueError("checkpoint_every must be positive")
    y = np.asarray(labels)
    group_array = np.asarray(groups)
    if y.ndim != 1 or group_array.shape != y.shape:
        raise ValueError("labels and groups must be aligned one-dimensional arrays")

    contract = _contract_body(
        instrument=instrument,
        requested_count=count,
        shard_index=shard_index,
        num_shards=num_shards,
        seed=seed,
        config_sha256=config_sha256,
        data_sha256=data_sha256,
        frozen_manifest_sha256=frozen_manifest_sha256,
    )
    expected_contract_hash = stable_hash(contract)
    output = Path(output)
    completed: dict[int, tuple[float, int]] = {}
    if output.is_file():
        resumed = load_permutation_shard(output)
        if resumed.contract_sha256 != expected_contract_hash:
            raise ValueError("existing permutation shard has a different execution contract")
        completed = {
            int(permutation_id): (float(statistic), int(attempt))
            for permutation_id, statistic, attempt in zip(
                resumed.permutation_ids,
                resumed.null_statistics,
                resumed.attempts,
                strict=True,
            )
        }

    expected_ids = permutation_ids_for_shard(count, shard_index, num_shards)
    newly_completed = 0
    for permutation_id in expected_ids:
        if permutation_id in completed:
            continue
        accepted = False
        for attempt in range(int(max_attempts)):
            try:
                generated = generate_grouped_permutation(
                    y,
                    group_array,
                    seed=seed,
                    instrument=instrument,
                    permutation_id=permutation_id,
                    validator=validator,
                    max_attempts=1,
                    start_attempt=attempt,
                )
            except RuntimeError:
                # This addressed draw was an identity or failed the explicit
                # validator.  The next attempt has its own deterministic seed.
                continue
            try:
                statistic = float(
                    statistic_callback(generated.labels.copy(), permutation_id)
                )
            except InvalidPermutationError:
                continue
            if not np.isfinite(statistic):
                continue
            completed[permutation_id] = (statistic, generated.attempt)
            accepted = True
            newly_completed += 1
            if newly_completed % int(checkpoint_every) == 0:
                ordered = sorted(completed)
                _write_shard(
                    output,
                    contract,
                    ordered,
                    [completed[item][0] for item in ordered],
                    [completed[item][1] for item in ordered],
                )
            break
        if not accepted:
            raise RuntimeError(
                f"full pipeline rejected all {max_attempts} candidates for "
                f"permutation {permutation_id}"
            )

    ordered = sorted(completed)
    _write_shard(
        output,
        contract,
        ordered,
        [completed[item][0] for item in ordered],
        [completed[item][1] for item in ordered],
    )
    result = load_permutation_shard(output)
    if not result.complete:
        raise RuntimeError("permutation shard did not complete all assigned IDs")
    return result


def aggregate_permutation_shards(
    paths: Sequence[Path],
    *,
    observed_statistic: float,
    count: int,
    instrument: str,
    config_sha256: str,
    data_sha256: str,
    frozen_manifest_sha256: str,
) -> PermutationAggregate:
    """Validate a complete set of shards and compute a plus-one p-value."""

    if not np.isfinite(float(observed_statistic)):
        raise ValueError("observed_statistic must be finite")
    expected_hashes = (
        _require_sha256("config_sha256", config_sha256),
        _require_sha256("data_sha256", data_sha256),
        _require_sha256("frozen_manifest_sha256", frozen_manifest_sha256),
    )
    shards = [load_permutation_shard(Path(path)) for path in paths]
    if not shards:
        raise ValueError("at least one permutation shard is required")
    num_shards = shards[0].num_shards
    seeds = {item.seed for item in shards}
    if len(seeds) != 1:
        raise ValueError("permutation shards use different base seeds")
    indices = [item.shard_index for item in shards]
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate permutation shard indices")
    if set(indices) != set(range(num_shards)):
        missing = sorted(set(range(num_shards)).difference(indices))
        raise ValueError(f"missing permutation shards: {missing}")

    values: dict[int, float] = {}
    for shard in shards:
        if shard.requested_count != int(count):
            raise ValueError("permutation shard requested-count mismatch")
        if shard.num_shards != num_shards:
            raise ValueError("permutation shards disagree on num_shards")
        if shard.instrument != str(instrument):
            raise ValueError("permutation shard instrument mismatch")
        observed_hashes = (
            shard.config_sha256,
            shard.data_sha256,
            shard.frozen_manifest_sha256,
        )
        if observed_hashes != expected_hashes:
            raise ValueError("permutation shard provenance hash mismatch")
        if not shard.complete:
            raise ValueError(f"permutation shard {shard.shard_index} is incomplete")
        for permutation_id, statistic in zip(
            shard.permutation_ids, shard.null_statistics, strict=True
        ):
            key = int(permutation_id)
            if key in values:
                raise ValueError(f"duplicate global permutation ID: {key}")
            values[key] = float(statistic)

    expected_ids = set(range(int(count)))
    observed_ids = set(values)
    if observed_ids != expected_ids:
        missing = sorted(expected_ids.difference(observed_ids))
        extra = sorted(observed_ids.difference(expected_ids))
        raise ValueError(f"permutation IDs incomplete; missing={missing}, extra={extra}")
    ids = np.arange(int(count), dtype=np.int64)
    null = np.asarray([values[int(item)] for item in ids], dtype=np.float64)
    p_value = (1.0 + float(np.sum(null >= float(observed_statistic)))) / (
        int(count) + 1.0
    )
    return PermutationAggregate(
        instrument=str(instrument),
        observed_statistic=float(observed_statistic),
        permutation_ids=ids,
        null_statistics=null,
        p_value_greater_equal=p_value,
        config_sha256=expected_hashes[0],
        data_sha256=expected_hashes[1],
        frozen_manifest_sha256=expected_hashes[2],
    )
