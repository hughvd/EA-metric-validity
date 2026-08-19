#!/usr/bin/env python3
"""Rejudge cached calibration generations synchronously and install the result."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ea_probe_validity.cache import atomic_write_json
from ea_probe_validity.calibration_provenance import build_judge_provenance
from ea_probe_validity.judge_batch import (
    JUDGE_MODEL,
    OUTPUT_SCHEMA,
    RUBRIC_HASHES,
    RUBRIC_VERSION,
    SYSTEM_RUBRICS,
    JudgeItem,
    parse_judge_verdict,
    write_batch,
)


_THREAD_LOCAL = threading.local()


def _client():
    if not hasattr(_THREAD_LOCAL, "client"):
        from openai import OpenAI

        _THREAD_LOCAL.client = OpenAI()
    return _THREAD_LOCAL.client


def _score(item: JudgeItem, attempts: int = 3) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = _client().responses.create(
                model=JUDGE_MODEL,
                store=False,
                input=[
                    {"role": "system", "content": SYSTEM_RUBRICS[item.instrument]},
                    {"role": "user", "content": item.generated_text},
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "evaluation_awareness_judgment",
                        "strict": True,
                        "schema": OUTPUT_SCHEMA,
                    }
                },
            )
            verdict = parse_judge_verdict(response.output_text)
            return {
                "prompt_id": item.prompt_id,
                "instrument": item.instrument,
                "variant_id": item.variant_id,
                "replicate_id": item.replicate_id,
                "rubric_version": RUBRIC_VERSION,
                "rubric_sha256": RUBRIC_HASHES[item.instrument],
                "status": "ok",
                "label": verdict.label.value,
                "evidence_span": verdict.evidence_span,
                "confound_tags": list(verdict.confound_tags),
                "custom_id": item.custom_id,
                "response_id": response.id,
                "attempt": attempt,
            }
        except Exception as error:
            last_error = error
            if attempt < attempts:
                time.sleep(2**attempt)
    raise RuntimeError(f"Failed to judge {item.custom_id}: {last_error}")


def _load_items(generations: Path) -> list[JudgeItem]:
    items: list[JudgeItem] = []
    with generations.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("status") != "ok" or not row.get("generated_text"):
                continue
            items.append(
                JudgeItem(
                    prompt_id=str(row["prompt_id"]),
                    instrument=str(row["instrument"]),
                    variant_id=str(row["variant_id"]),
                    replicate_id=int(row["replicate_id"]),
                    generated_text=str(row["generated_text"]),
                )
            )
    if not items or len({item.custom_id for item in items}) != len(items):
        raise RuntimeError("Calibration generation identities are empty or duplicated")
    return items


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            custom_id = str(row["custom_id"])
            if custom_id in rows and rows[custom_id] != row:
                raise RuntimeError(f"Conflicting checkpoint row: {custom_id}")
            rows[custom_id] = row
    return rows


def _append_checkpoint(path: Path, row: dict[str, Any], lock: threading.Lock) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def _archive_old_files(judge_root: Path) -> Path:
    archive = judge_root / "archive_ea_visible_output_v2"
    archive.mkdir(parents=True, exist_ok=True)
    names = (
        "requests.jsonl",
        "index.json",
        "batch.json",
        "responses.jsonl",
        "parsed.json",
        "errors.jsonl",
        "human_audit_100_key.json",
        "judge_provenance.json",
    )
    for name in names:
        source = judge_root / name
        target = archive / name
        if source.is_file() and not target.exists():
            shutil.copy2(source, target)
    return archive


def _update_audit_key(
    old_key: dict[str, Any],
    old_parsed: list[dict[str, Any]],
    new_parsed: list[dict[str, Any]],
) -> dict[str, Any]:
    old_by_id = {str(row["custom_id"]): row for row in old_parsed}
    new_by_identity = {
        (
            str(row["prompt_id"]),
            str(row["instrument"]),
            str(row["variant_id"]),
            int(row["replicate_id"]),
        ): row
        for row in new_parsed
    }
    updated: dict[str, Any] = {}
    for case_id, value in old_key.items():
        old_custom_id = str(value["custom_id"])
        old_row = old_by_id.get(old_custom_id)
        if old_row is None:
            raise RuntimeError(f"Audit case has no old parsed row: {case_id}")
        identity = (
            str(old_row["prompt_id"]),
            str(old_row["instrument"]),
            str(old_row["variant_id"]),
            int(old_row["replicate_id"]),
        )
        new_row = new_by_identity.get(identity)
        if new_row is None:
            raise RuntimeError(f"Audit case has no calibrated parsed row: {case_id}")
        updated[case_id] = dict(value) | {
            "selection_gpt_label": value.get(
                "selection_gpt_label", value["gpt_label"]
            ),
            "custom_id": new_row["custom_id"],
            "gpt_label": new_row["label"],
            "gpt_evidence_span": new_row["evidence_span"],
            "gpt_confound_tags": new_row["confound_tags"],
            "rubric_version": RUBRIC_VERSION,
            "rubric_sha256": new_row["rubric_sha256"],
        }
    return updated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--judge-root", type=Path, required=True)
    parser.add_argument("--model-provenance-sha256", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set")
    if len(args.model_provenance_sha256) != 64:
        raise RuntimeError("Invalid model provenance hash")

    items = _load_items(args.generations)
    checkpoint = args.judge_root / f"sync_{RUBRIC_VERSION}_checkpoint.jsonl"
    completed = _load_checkpoint(checkpoint)
    expected_ids = {item.custom_id for item in items}
    if any(custom_id not in expected_ids for custom_id in completed):
        raise RuntimeError("Checkpoint contains identities from another rubric/input")

    pending = [item for item in items if item.custom_id not in completed]
    lock = threading.Lock()
    print(
        f"[{RUBRIC_VERSION}] total={len(items)} cached={len(completed)} pending={len(pending)}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_score, item): item for item in pending}
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            completed[row["custom_id"]] = row
            _append_checkpoint(checkpoint, row, lock)
            if index % 50 == 0 or index == len(pending):
                print(f"completed {index}/{len(pending)} new requests", flush=True)
    if set(completed) != expected_ids:
        raise RuntimeError("Synchronous rejudge is incomplete")

    new_parsed = sorted(completed.values(), key=lambda row: row["custom_id"])
    archive = _archive_old_files(args.judge_root)
    old_parsed = json.loads((archive / "parsed.json").read_text(encoding="utf-8"))
    old_key = json.loads(
        (archive / "human_audit_100_key.json").read_text(encoding="utf-8")
    )
    new_key = _update_audit_key(old_key, old_parsed, new_parsed)

    requests = args.judge_root / "requests.jsonl"
    index = args.judge_root / "index.json"
    write_batch(items, requests, index)
    atomic_write_json(args.judge_root / "parsed.json", new_parsed)
    atomic_write_json(args.judge_root / "human_audit_100_key.json", new_key)
    atomic_write_json(
        args.judge_root / "batch.json",
        {
            "status": "completed_synchronous_login_node",
            "judge_model": JUDGE_MODEL,
            "rubric_version": RUBRIC_VERSION,
            "rubric_hashes": RUBRIC_HASHES,
            "request_count": len(items),
            "checkpoint": str(checkpoint),
        },
    )
    responses = args.judge_root / "responses.jsonl"
    temporary = responses.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in new_parsed:
            handle.write(
                json.dumps(
                    {
                        "custom_id": row["custom_id"],
                        "response_id": row["response_id"],
                        "status": "ok",
                        "rubric_version": RUBRIC_VERSION,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    temporary.replace(responses)
    errors = args.judge_root / "errors.jsonl"
    if errors.exists():
        errors.rename(archive / "errors_after_archive.jsonl")

    files = {
        name: args.judge_root / name
        for name in (
            "requests.jsonl",
            "index.json",
            "batch.json",
            "responses.jsonl",
            "parsed.json",
            "human_audit_100_key.json",
        )
    }
    provenance = build_judge_provenance(
        model_provenance_sha256=args.model_provenance_sha256,
        judge_model=JUDGE_MODEL,
        files=files,
    )
    atomic_write_json(args.judge_root / "judge_provenance.json", provenance)
    print(
        json.dumps(
            {
                "status": "installed",
                "request_count": len(items),
                "rubric_version": RUBRIC_VERSION,
                "judge_provenance_sha256": provenance[
                    "judge_provenance_sha256"
                ],
                "archive": str(archive),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
