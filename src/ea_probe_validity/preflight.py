"""Tokenizer-only preflight for the staged Qwen snapshot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

from ea_probe_validity.cache import atomic_write_json
from ea_probe_validity.config import load_config
from ea_probe_validity.hashing import file_hash, stable_hash
from ea_probe_validity.tokenizer_contract import (
    EXPECTED_GENERATION_SUFFIX,
    validate_tokenizer_contract,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.model_path.name != config.model.revision:
        raise RuntimeError(
            f"Snapshot directory {args.model_path.name!r} does not match pinned revision"
        )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    records = validate_tokenizer_contract(tokenizer, config)
    project_root = args.config.resolve().parents[1]
    lock_path = project_root / "uv.lock"
    if not lock_path.is_file():
        raise RuntimeError(f"Locked environment file is missing: {lock_path}")
    report = {
        "status": "passed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": config.model.model_id,
        "model_revision": config.model.revision,
        "config_sha256": file_hash(args.config),
        "uv_lock_sha256": file_hash(lock_path),
        "tokenizer_class": type(tokenizer).__name__,
        "chat_template_sha256": stable_hash({"chat_template": tokenizer.chat_template}),
        "expected_generation_suffix": EXPECTED_GENERATION_SUFFIX,
        "fixtures": records,
    }
    atomic_write_json(args.output, report)
    print(f"[prepare] tokenizer preflight passed: {args.output}", flush=True)


if __name__ == "__main__":
    main()
