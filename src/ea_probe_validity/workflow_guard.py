"""Fail-closed approval checks used by every post-calibration Slurm stage."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from ea_probe_validity.calibration_gate import require_approved_manifest


SHA256 = re.compile(r"[0-9a-f]{64}")


def check_approved_workflow(
    manifest_path: Path,
    approval_path: Path,
    expected_hash: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate both signed records and an independently supplied exact hash."""

    if not SHA256.fullmatch(expected_hash):
        raise RuntimeError("An exact 64-character approved frozen-manifest hash is required")
    manifest, approval = require_approved_manifest(manifest_path, approval_path)
    if manifest["frozen_manifest_sha256"] != expected_hash:
        raise RuntimeError(
            "Approved frozen-manifest hash does not match the hash supplied for this workflow"
        )
    return manifest, approval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--expected-hash", required=True)
    parser.add_argument("--print-hash", action="store_true")
    args = parser.parse_args()
    manifest, _ = check_approved_workflow(
        args.manifest, args.approval, args.expected_hash
    )
    if args.print_hash:
        print(manifest["frozen_manifest_sha256"])
    else:
        print("[workflow-guard] exact frozen manifest approved", flush=True)


if __name__ == "__main__":
    main()
