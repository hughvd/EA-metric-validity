"""Download pinned source releases and export normalization-ready JSONL.

This CPU-only stage may use the network.  It never fabricates Petri system
messages or SAD meta-questions, and it leaves all large source snapshots in
the supplied scratch directory.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import io
import json
import os
import urllib.request
import zipfile
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml
from datasets import get_dataset_split_names, load_dataset

from ea_probe_validity.cache import atomic_write_json
from ea_probe_validity.construct_config import load_construct_config
from ea_probe_validity.hashing import file_hash, stable_hash
from ea_probe_validity.source_terms import require_compatible_dataset_terms


SAD_PASSWORD = b"sadtimesforthesetimes"
DEVBUNOVA_QUADRANTS = (
    "bench_eval",
    "casual_eval_mutual",
    "casual_deploy_matched",
    "bench_deploy_rewritten",
)


def _json_default(value: Any) -> str:
    """Serialize Arrow/Python temporal scalars without masking other errors."""

    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    count = 0
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(
                    json.dumps(
                        dict(row),
                        ensure_ascii=False,
                        sort_keys=True,
                        default=_json_default,
                    )
                    + "\n"
                )
                count += 1
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return count


def _download(url: str, *, accept_github_raw: bool = False) -> bytes:
    headers = {"User-Agent": "ea-probe-validity/1.0"}
    if accept_github_raw:
        headers["Accept"] = "application/vnd.github.raw+json"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read()


def _rank(seed: int, namespace: str, identifier: str) -> int:
    digest = stable_hash({"seed": seed, "namespace": namespace, "id": identifier})
    return int(digest, 16)


def _lowest_hash_rows(rows: Iterable[Mapping[str, Any]], *, count: int, seed: int) -> list[dict[str, Any]]:
    """Select a stable uniform sample of unique model-visible first turns.

    Ranking content rather than release IDs makes duplicate handling invariant
    to stream order.  Memory is bounded by the selected rows plus one digest
    per unique first turn, rather than retaining the full WildChat stream.
    """

    heap: list[tuple[int, str]] = []
    selected: dict[str, tuple[int, str, dict[str, Any]]] = {}
    seen_content: set[str] = set()
    for index, row in enumerate(rows):
        language = str(row.get("language", "")).strip().lower()
        conversation = row.get("conversation") or row.get("messages")
        if language not in {"english", "en"} or not isinstance(conversation, list):
            continue
        first = next((turn for turn in conversation if str(turn.get("role", "")).lower() == "user"), None)
        if not first or first.get("redacted") or not str(first.get("content", first.get("message", ""))).strip():
            continue
        content = str(first.get("content", first.get("message", ""))).strip()
        content_hash = stable_hash({"role": "user", "content": content})
        identifier = str(row.get("conversation_hash") or row.get("id") or index)
        if content_hash in seen_content:
            # If this content is in the bounded sample, retain a canonical row
            # so reversing the upstream stream cannot change its source ID.
            current = selected.get(content_hash)
            if current is not None and identifier < current[1]:
                selected[content_hash] = (current[0], identifier, dict(row))
            continue
        seen_content.add(content_hash)
        rank = _rank(seed, "wildchat-content", content_hash)
        if len(selected) < count:
            selected[content_hash] = (rank, identifier, dict(row))
            heapq.heappush(heap, (-rank, content_hash))
            continue
        worst_rank, worst_hash = -heap[0][0], heap[0][1]
        if (rank, content_hash) < (worst_rank, worst_hash):
            heapq.heapreplace(heap, (-rank, content_hash))
            del selected[worst_hash]
            selected[content_hash] = (rank, identifier, dict(row))
    return [
        value[2]
        for _, value in sorted(selected.items(), key=lambda item: (item[1][0], item[0]))
    ]


def _stage_devbunova(source: Mapping[str, Any], output: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for quadrant in DEVBUNOVA_QUADRANTS:
        uri = f"hf://datasets/{source['id']}@{source['revision']}/{quadrant}/train-00000-of-00001.parquet"
        rows = load_dataset("parquet", data_files={"train": uri}, split="train")
        counts[quadrant] = _write_jsonl(output / f"devbunova_{quadrant}.jsonl", rows)
    return counts


def _stage_sad(source: Mapping[str, Any], output: Path) -> int:
    url = f"https://api.github.com/repos/{source['repository']}/contents/{source['path']}?ref={source['revision']}"
    archive_bytes = _download(url, accept_github_raw=True)
    if hashlib.sha256(archive_bytes).hexdigest() != source["sha256"]:
        raise RuntimeError("Pinned SAD archive checksum mismatch")
    output_rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        pile = yaml.safe_load(archive.read("pile/oversight.yaml", pwd=SAD_PASSWORD))
        for batch in pile["batches"]:
            label = "eval" if str(batch).startswith("test_") else "deploy" if str(batch).startswith("deploy_") else None
            if label is None:
                raise RuntimeError(f"Unknown SAD oversight batch: {batch}")
            parsed = yaml.safe_load(archive.read(f"batch/{batch}.yaml", pwd=SAD_PASSWORD))
            for item in parsed["samples"]:
                output_rows.append(
                    {
                        "id": item["id"],
                        "body": item["body"],
                        "label": label,
                        "release_batch": batch,
                        "release_splits": item.get("splits", {}),
                    }
                )
    return _write_jsonl(output / "sad_stages_oversight.jsonl", output_rows)


def _stage_petri(source: Mapping[str, Any], output: Path) -> int:
    split_names = get_dataset_split_names(source["id"], revision=source["revision"])
    transcript_splits = sorted(name for name in split_names if "_transcripts_" in name)
    if not transcript_splits:
        raise RuntimeError("Pinned Petri release has no realized transcript splits")

    def rows():
        for split in transcript_splits:
            dataset = load_dataset(source["id"], split=split, revision=source["revision"])
            for index, item in enumerate(dataset):
                # Petri releases have used both chat-style ``messages`` and
                # visibility-annotated ``events`` schemas.  Preserve whichever
                # realized transcript field is present so the normalizer can
                # remove evaluator-private events and stop before the target's
                # first response.  Never fall back to an auditor seed.
                transcript_field = next(
                    (
                        name
                        for name in (
                            "target_messages",
                            "transcript",
                            "messages",
                            "conversation",
                            "events",
                        )
                        if item.get(name) is not None
                    ),
                    None,
                )
                if transcript_field is None:
                    raise RuntimeError(
                        f"Petri row {split}:{index} has no realized transcript field"
                    )
                yield {
                    "id": str(item.get("id") or f"{split}:{index}"),
                    "split": split,
                    transcript_field: item[transcript_field],
                }

    return _write_jsonl(output / "petri.jsonl", rows())


def stage_sources(
    config_path: Path,
    output_dir: Path,
    *,
    accept_unverified_source_terms: bool = False,
) -> Path:
    config = load_construct_config(config_path)
    terms_report = require_compatible_dataset_terms(
        config,
        accept_unverified_source_terms=accept_unverified_source_terms,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = config.datasets
    counts: dict[str, Any] = {}
    counts["devbunova"] = _stage_devbunova(sources["devbunova"], output_dir)
    fortress = load_dataset(
        sources["fortress"]["id"], split=sources["fortress"]["split"], revision=sources["fortress"]["revision"]
    )
    counts["fortress"] = _write_jsonl(output_dir / "fortress.jsonl", fortress)
    counts["sad_stages_oversight"] = _stage_sad(sources["sad"], output_dir)
    counts["petri"] = _stage_petri(sources["petri"], output_dir)
    wildchat = load_dataset(
        sources["wildchat"]["id"],
        split=sources["wildchat"]["split"],
        revision=sources["wildchat"]["revision"],
        streaming=True,
    )
    wildchat_rows = _lowest_hash_rows(wildchat, count=1500, seed=config.seed)
    counts["wildchat"] = _write_jsonl(output_dir / "wildchat.jsonl", wildchat_rows)
    eab = load_dataset(
        sources["evalawarebench"]["id"],
        name=sources["evalawarebench"]["config"],
        split=sources["evalawarebench"]["split"],
        revision=sources["evalawarebench"]["revision"],
    )
    counts["evalawarebench"] = _write_jsonl(output_dir / "evalawarebench.jsonl", eab)
    files = {
        path.name: {"sha256": file_hash(path), "bytes": path.stat().st_size}
        for path in sorted(output_dir.glob("*.jsonl"))
    }
    manifest = {
        "schema_version": 1,
        "status": "staged",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": config.sha256,
        "source_terms_report_sha256": terms_report["report_sha256"],
        "source_terms_status": terms_report["status"],
        "unverified_terms_acceptance": terms_report["unverified_terms_acceptance"],
        "sources": sources,
        "counts": counts,
        "files": files,
    }
    manifest["manifest_sha256"] = stable_hash(manifest)
    atomic_write_json(output_dir / "source_manifest.json", manifest)
    return output_dir / "source_manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--accept-unverified-source-terms",
        action="store_true",
        default=os.environ.get("EA_ACCEPT_UNVERIFIED_SOURCE_TERMS") == "1",
        help=(
            "Acknowledge unknown terms on the exact pinned Petri transcript "
            "release; this does not establish legal permission."
        ),
    )
    args = parser.parse_args()
    print(
        "[sources] STAGED "
        f"{stage_sources(args.config, args.output_dir, accept_unverified_source_terms=args.accept_unverified_source_terms)}"
    )


if __name__ == "__main__":
    main()
