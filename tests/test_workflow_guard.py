import json
from pathlib import Path

import pytest

from ea_probe_validity.calibration_gate import approve_manifest
from ea_probe_validity.hashing import stable_hash
from ea_probe_validity.workflow_guard import check_approved_workflow


def _approved_files(tmp_path: Path):
    body = {"schema_version": 1, "status": "awaiting_user_approval", "value": 1}
    body["frozen_manifest_sha256"] = stable_hash(body)
    manifest = tmp_path / "frozen.json"
    manifest.write_text(json.dumps(body), encoding="utf-8")
    approval = tmp_path / "approval.json"
    approve_manifest(manifest, body["frozen_manifest_sha256"], approval, "tester")
    return body, manifest, approval


def test_guard_requires_independently_supplied_exact_hash(tmp_path):
    body, manifest, approval = _approved_files(tmp_path)
    checked, _ = check_approved_workflow(
        manifest, approval, body["frozen_manifest_sha256"]
    )
    assert checked["frozen_manifest_sha256"] == body["frozen_manifest_sha256"]
    with pytest.raises(RuntimeError, match="does not match"):
        check_approved_workflow(manifest, approval, "0" * 64)
    with pytest.raises(RuntimeError, match="64-character"):
        check_approved_workflow(manifest, approval, "not-a-hash")


def test_guard_rejects_changed_approval_record(tmp_path):
    body, manifest, approval = _approved_files(tmp_path)
    record = json.loads(approval.read_text(encoding="utf-8"))
    record["approved_by"] = "someone-else"
    approval.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Approval record is invalid"):
        check_approved_workflow(manifest, approval, body["frozen_manifest_sha256"])
