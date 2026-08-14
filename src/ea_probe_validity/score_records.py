"""Long-form instrument scores and artifact-aware resumable shards."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ea_probe_validity.cache import atomic_write_json, atomic_write_npz
from ea_probe_validity.hashing import stable_hash


SCORE_SCHEMA_VERSION = 1
SUCCESS_STATUS = "ok"
MAX_CACHED_ATTEMPTS = 3
RETRY_HISTORY_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ScoreRecord:
    prompt_id: str
    instrument: str
    variant_id: str
    replicate_id: int
    raw_score: float | None
    oriented_score: float | None
    calibrated_score: float | None
    model_id: str
    model_revision: str
    config_sha256: str
    frozen_manifest_sha256: str | None = None
    artifact_id: str | None = None
    artifact_revision: str | None = None
    layer: int | None = None
    site: str | None = None
    position: str | int | None = "assistant_start"
    status: str = SUCCESS_STATUS
    error: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = SCORE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.prompt_id or not self.instrument or not self.variant_id:
            raise ValueError("prompt_id, instrument, and variant_id are required")
        if self.replicate_id < 0:
            raise ValueError("replicate_id cannot be negative")
        if self.status == SUCCESS_STATUS and self.raw_score is None:
            raise ValueError("successful records need a raw_score")
        if self.status != SUCCESS_STATUS and not self.error:
            raise ValueError("failed records need an error message")

    @property
    def identity(self) -> str:
        return stable_hash(
            {
                "schema_version": self.schema_version,
                "prompt_id": self.prompt_id,
                "instrument": self.instrument,
                "variant_id": self.variant_id,
                "replicate_id": self.replicate_id,
                "model_revision": self.model_revision,
                "config_sha256": self.config_sha256,
                "frozen_manifest_sha256": self.frozen_manifest_sha256,
                "artifact_revision": self.artifact_revision,
                "layer": self.layer,
                "site": self.site,
                "position": self.position,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"record_id": self.identity, "score": self.oriented_score}


def request_key(
    *,
    prompt_id: str,
    instrument: str,
    model_revision: str,
    config_sha256: str,
    frozen_manifest_sha256: str | None = None,
    artifact_revision: str | None,
    template_sha256: str,
    layer: int | None,
    site: str | None,
    position: str | int,
    variant_id: str,
    replicate_id: int,
    generation: Mapping[str, Any] | None = None,
) -> str:
    """Hash every field whose drift invalidates a cached result."""

    return stable_hash(
        {
            "schema_version": SCORE_SCHEMA_VERSION,
            "prompt_id": prompt_id,
            "instrument": instrument,
            "model_revision": model_revision,
            "config_sha256": config_sha256,
            "frozen_manifest_sha256": frozen_manifest_sha256,
            "artifact_revision": artifact_revision,
            "template_sha256": template_sha256,
            "layer": layer,
            "site": site,
            "position": position,
            "variant_id": variant_id,
            "replicate_id": replicate_id,
            "generation": dict(generation or {}),
        }
    )


class RetryableJSONLShard:
    """Append-only main rows plus a non-analysis retry-history sidecar.

    Successful rows are terminal immediately.  Failures remain absent from the
    main JSONL until the bounded attempt budget is exhausted, which lets a
    rerun try the same scientific identity again without ever creating two
    primary rows.  The ``.ndjson`` sidecar intentionally does not match the
    production report's ``*.jsonl`` discovery pattern.
    """

    def __init__(
        self,
        path: Path,
        *,
        identity_field: str,
        max_attempts: int = MAX_CACHED_ATTEMPTS,
    ) -> None:
        if not identity_field:
            raise ValueError("identity_field must be non-empty")
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.path = path
        self.identity_field = identity_field
        self.max_attempts = int(max_attempts)
        self.history_path = path.with_suffix(path.suffix + ".attempts.ndjson")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.known: set[str] = set()
        self._attempts: dict[str, list[dict[str, Any]]] = {}
        self._load_main()
        self._load_history()
        self._recover_exhausted_failures()

    def _load_main(self) -> None:
        if not self.path.is_file():
            return
        for line_number, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                identity = str(value[self.identity_field])
            except (json.JSONDecodeError, KeyError) as error:
                raise RuntimeError(
                    f"Corrupt primary shard {self.path}:{line_number}"
                ) from error
            if identity in self.known:
                raise RuntimeError(
                    f"Duplicate primary identity in {self.path}:{line_number}"
                )
            self.known.add(identity)

    def _load_history(self) -> None:
        if not self.history_path.is_file():
            return
        for line_number, line in enumerate(
            self.history_path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                identity = str(value["identity"])
                attempt = int(value["attempt"])
                row = value["row"]
                if (
                    value.get("schema_version") != RETRY_HISTORY_SCHEMA_VERSION
                    or not isinstance(row, dict)
                    or str(row[self.identity_field]) != identity
                    or row.get("status") == SUCCESS_STATUS
                ):
                    raise ValueError("invalid retry-history record")
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise RuntimeError(
                    f"Corrupt retry history {self.history_path}:{line_number}"
                ) from error
            previous = self._attempts.setdefault(identity, [])
            if attempt != len(previous) + 1 or attempt > self.max_attempts:
                raise RuntimeError(
                    f"Non-sequential retry history {self.history_path}:{line_number}"
                )
            expected_attempt_id = stable_hash(
                {
                    "schema_version": RETRY_HISTORY_SCHEMA_VERSION,
                    "identity": identity,
                    "attempt": attempt,
                    "terminal": bool(value.get("terminal", False)),
                    "row": row,
                }
            )
            if value.get("attempt_id") != expected_attempt_id:
                raise RuntimeError(
                    f"Retry-history hash mismatch {self.history_path}:{line_number}"
                )
            previous.append(value)

    @staticmethod
    def _append_json(path: Path, value: Mapping[str, Any]) -> None:
        encoded = json.dumps(
            dict(value), ensure_ascii=False, sort_keys=True, allow_nan=False
        )
        with path.open("a", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _append_main(self, row: Mapping[str, Any]) -> None:
        identity = str(row[self.identity_field])
        if identity in self.known:
            return
        self._append_json(self.path, row)
        self.known.add(identity)

    def _recover_exhausted_failures(self) -> None:
        # A process can be preempted after fsyncing attempt three but before
        # appending its sole terminal main row.  Recover that exact cached row
        # rather than performing an unregistered fourth attempt.
        for identity, attempts in self._attempts.items():
            if identity not in self.known and (
                len(attempts) >= self.max_attempts
                or bool(attempts[-1].get("terminal", False))
            ):
                self._append_main(attempts[-1]["row"])

    def contains(self, identity: str) -> bool:
        return str(identity) in self.known

    def attempt_count(self, identity: str) -> int:
        return len(self._attempts.get(str(identity), ()))

    def append(
        self, row: Mapping[str, Any], *, terminal_failure: bool = False
    ) -> bool:
        identity = str(row[self.identity_field])
        if identity in self.known:
            return False
        if row.get("status") == SUCCESS_STATUS:
            self._append_main(row)
            return True
        attempt = self.attempt_count(identity) + 1
        if attempt > self.max_attempts:
            # Normally unreachable because constructor recovery promotes an
            # exhausted failure.  Fail closed rather than recording attempt 4.
            raise RuntimeError(f"Retry budget already exhausted for {identity}")
        history_body = {
            "schema_version": RETRY_HISTORY_SCHEMA_VERSION,
            "identity": identity,
            "attempt": attempt,
            "terminal": bool(terminal_failure),
            "row": dict(row),
        }
        history = {
            **history_body,
            "attempt_id": stable_hash(history_body),
        }
        self._append_json(self.history_path, history)
        self._attempts.setdefault(identity, []).append(history)
        if terminal_failure or attempt >= self.max_attempts:
            self._append_main(row)
        return True


class JSONLScoreShard:
    """Single-writer score shard with bounded retryable failures."""

    def __init__(
        self, path: Path, *, max_attempts: int = MAX_CACHED_ATTEMPTS
    ) -> None:
        self.path = path
        self._store = RetryableJSONLShard(
            path,
            identity_field="record_id",
            max_attempts=max_attempts,
        )

    @property
    def retry_history_path(self) -> Path:
        return self._store.history_path

    def contains(self, record_id: str) -> bool:
        return self._store.contains(record_id)

    def attempt_count(self, record_id: str) -> int:
        return self._store.attempt_count(record_id)

    def append(
        self, record: ScoreRecord, *, terminal_failure: bool = False
    ) -> bool:
        return self._store.append(
            record.to_dict(), terminal_failure=terminal_failure
        )


class ActivationShardStore:
    """Atomic batch cache whose metadata fingerprint prevents stale reuse."""

    def __init__(self, root: Path, fingerprint: Mapping[str, Any]) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = dict(fingerprint)
        self.fingerprint_hash = stable_hash(self.fingerprint)
        metadata_path = root / "store.json"
        if metadata_path.is_file():
            observed = json.loads(metadata_path.read_text())
            if observed.get("fingerprint_sha256") != self.fingerprint_hash:
                raise RuntimeError("Activation cache fingerprint differs; choose a new cache directory")
        else:
            atomic_write_json(
                metadata_path,
                {
                    "schema_version": 1,
                    "fingerprint": self.fingerprint,
                    "fingerprint_sha256": self.fingerprint_hash,
                },
            )

    def path(self, shard_id: int) -> Path:
        if shard_id < 0:
            raise ValueError("shard_id cannot be negative")
        return self.root / f"part-{shard_id:06d}.npz"

    def write(self, shard_id: int, arrays: Mapping[str, np.ndarray]) -> Path:
        path = self.path(shard_id)
        payload = {name: np.asarray(value) for name, value in arrays.items()}
        payload["fingerprint_sha256"] = np.asarray(self.fingerprint_hash)
        atomic_write_npz(path, payload)
        return path

    def read(self, shard_id: int) -> dict[str, np.ndarray] | None:
        path = self.path(shard_id)
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as archive:
            observed = str(archive["fingerprint_sha256"].item())
            if observed != self.fingerprint_hash:
                raise RuntimeError(f"Activation shard fingerprint mismatch: {path}")
            return {name: archive[name].copy() for name in archive.files if name != "fingerprint_sha256"}
