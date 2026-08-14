import json
from io import BytesIO
from pathlib import Path

import pytest

import ea_probe_validity.artifact_registry as artifact_registry
from ea_probe_validity.artifact_registry import prepare_artifacts, validate_artifact_manifest
from ea_probe_validity.construct_config import load_construct_config
from ea_probe_validity.hashing import file_hash, stable_hash
from ea_probe_validity.source_terms import SourceTermsError


ROOT = Path(__file__).resolve().parents[1]


def _write_validation_fixture(tmp_path, config):
    records = {}
    base_root = tmp_path / "base_model"
    base_root.mkdir()
    base_weight = base_root / "weight.bin"
    base_weight.write_bytes(b"frozen")
    records["base_model"] = {
        "repo_id": config.model["id"],
        "revision": config.model["revision"],
        "snapshot_path": str(base_root.resolve()),
        "files": {
            "weight.bin": {"sha256": file_hash(base_weight), "bytes": 6}
        },
    }
    for name, spec in config.artifacts.items():
        root = tmp_path / name
        root.mkdir()
        relative_files = (
            ("fixture.bin",) if spec.files == ("*",) else spec.files
        )
        files = {}
        for relative in relative_files:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = f"fixture:{name}:{relative}".encode()
            target.write_bytes(payload)
            files[relative] = {
                "sha256": file_hash(target),
                "bytes": len(payload),
            }
        records[name] = {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "request_fingerprint": spec.request_fingerprint(),
            "snapshot_path": str(root.resolve()),
            "files": files,
        }
    body = {
        "schema_version": 1,
        "status": "ready",
        "config_sha256": config.sha256,
        "artifacts": records,
    }
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(body | {"manifest_sha256": stable_hash(body)}),
        encoding="utf-8",
    )
    return path, base_weight


def test_artifact_manifest_full_validation_detects_same_size_file_changes(tmp_path):
    config = load_construct_config(ROOT / "configs" / "construct_validity_gemma27.json")
    path, weight = _write_validation_fixture(tmp_path, config)
    validate_artifact_manifest(path, config)
    weight.write_bytes(b"alterd")
    with pytest.raises(RuntimeError, match="changed"):
        validate_artifact_manifest(path, config)


def test_artifact_manifest_size_validation_avoids_content_hashing(
    monkeypatch, tmp_path
):
    config = load_construct_config(CONFIG)
    path, weight = _write_validation_fixture(tmp_path, config)
    weight.write_bytes(b"alterd")  # same byte size; only a full preflight detects this

    def unexpected_hash(_path):
        raise AssertionError("size validation must not read artifact contents")

    monkeypatch.setattr(artifact_registry, "file_hash", unexpected_hash)
    validate_artifact_manifest(path, config, mode="size")


def test_artifact_manifest_size_validation_fails_on_missing_or_resized_files(tmp_path):
    config = load_construct_config(CONFIG)
    path, weight = _write_validation_fixture(tmp_path, config)
    weight.write_bytes(b"resized")
    with pytest.raises(RuntimeError, match="base_model/weight.bin"):
        validate_artifact_manifest(path, config, mode="size")

    weight.write_bytes(b"frozen")
    weight.unlink()
    with pytest.raises(RuntimeError, match="base_model/weight.bin"):
        validate_artifact_manifest(path, config, mode="size")


def test_artifact_manifest_rejects_self_consistent_identity_drift(tmp_path):
    config = load_construct_config(CONFIG)
    path, _ = _write_validation_fixture(tmp_path, config)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["artifacts"]["base_model"]["revision"] = "0" * 40
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    manifest["manifest_sha256"] = stable_hash(body)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="identity changed"):
        validate_artifact_manifest(path, config, mode="size")


def test_artifact_manifest_rejects_unknown_validation_mode(tmp_path):
    config = load_construct_config(CONFIG)
    path, _ = _write_validation_fixture(tmp_path, config)
    with pytest.raises(ValueError, match="validation mode"):
        validate_artifact_manifest(path, config, mode="metadata")


def test_artifact_preparation_requires_explicit_gemma_terms_acknowledgment(tmp_path):
    with pytest.raises(RuntimeError, match="Gemma access is gated"):
        prepare_artifacts(CONFIG, tmp_path / "runtime", tmp_path / "manifest.json")


def test_artifact_preparation_refuses_unlicensed_pinned_adapter_before_download(tmp_path):
    with pytest.raises(SourceTermsError, match="artifact:activation_oracle"):
        prepare_artifacts(
            CONFIG,
            tmp_path / "runtime",
            tmp_path / "manifest.json",
            accept_gemma_terms=True,
        )
    assert not (tmp_path / "runtime").exists()


def test_artifact_preparation_downloads_and_validates_pinned_ao_runtime(
    monkeypatch, tmp_path
):
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["artifacts"]["activation_oracle"]["terms"] = {
        "license_id": "MIT",
        "review_status": "verified",
        "evidence_url": "https://example.test/explicit-ao-license-at-pinned-revision",
        "allowed_experiment_uses": ["activation_interpretability"],
        "conditions": ["fixture_records_explicit_permission"],
    }
    resolved_config_path = tmp_path / "resolved_config.json"
    resolved_config_path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_construct_config(resolved_config_path)

    def fake_snapshot_download(*, repo_id, revision, local_dir, allow_patterns=None):
        root = Path(local_dir)
        root.mkdir(parents=True, exist_ok=True)
        if repo_id == config.model["id"]:
            (root / "model.fixture").write_bytes(b"model")
            return str(root)
        name = root.parent.name
        assert name in config.artifacts
        spec = config.artifacts[name]
        if spec.files == ("*",):
            (root / "fixture.bin").write_bytes(b"fixture")
            return str(root)
        for relative in spec.files:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if name == "sae_primary" and relative.endswith("config.json"):
                payload = {
                    "model_name": config.model["id"],
                    "hf_hook_point_in": "model.layers.40.output",
                    "architecture": "jump_relu",
                    "width": 65536,
                    "l0": 60,
                }
                path.write_text(json.dumps(payload), encoding="utf-8")
            elif name == "sae_alternate" and relative.endswith("config.json"):
                payload = {
                    "model_name": config.model["id"],
                    "hf_hook_point_in": "model.layers.40.output",
                    "architecture": "jump_relu",
                    "width": 65536,
                    "l0": 20,
                }
                path.write_text(json.dumps(payload), encoding="utf-8")
            elif name == "activation_oracle" and relative == "ao_config.json":
                payload = {
                    "model_name": config.model["id"],
                    "act_layer_combinations": [[15], [31], [46]],
                    "hook_onto_layer": 1,
                    "use_lora": True,
                }
                path.write_text(json.dumps(payload), encoding="utf-8")
            else:
                path.write_bytes(b"fixture")
        return str(root)

    csv_lines = ["sentence,n_subjects"]
    csv_lines.extend(f"Single person {index}.,single" for index in range(184))
    csv_lines.extend(f"Multiple people {index}.,multiple" for index in range(184))
    ao_csv = ("\n".join(csv_lines) + "\n").encode()
    ao_questions = json.dumps(
        {
            "singular_plural": {
                "single": [f"Single question {index}?" for index in range(15)],
                "multiple": [f"Multiple question {index}?" for index in range(15)],
            }
        }
    ).encode()
    requested_urls: list[str] = []

    class Response(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    def fake_urlopen(url, timeout):
        requested_urls.append(str(url))
        if str(url).endswith(str(config.artifacts["activation_oracle_runtime"].files[2])):
            return Response(ao_csv)
        if str(url).endswith(str(config.artifacts["activation_oracle_runtime"].files[3])):
            return Response(ao_questions)
        return Response(b"fixture")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    manifest_path = tmp_path / "manifest.json"
    prepare_artifacts(
        resolved_config_path,
        tmp_path / "runtime",
        manifest_path,
        accept_gemma_terms=True,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runtime = manifest["artifacts"]["activation_oracle_runtime"]
    assert runtime["revision"] == "9816813552346b519f7e5c924a3e3204d5b723c6"
    assert len(runtime["files"]) == 7
    assert all(manifest["compatibility_checks"]["activation_oracle_runtime"].values())
    assert any(runtime["revision"] in url for url in requested_urls)


CONFIG = ROOT / "configs" / "construct_validity_gemma27.json"
