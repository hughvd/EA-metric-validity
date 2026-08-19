import json
import re
import subprocess
from pathlib import Path

import pytest

from ea_probe_validity.construct_config import load_construct_config
from ea_probe_validity.hashing import stable_hash
from ea_probe_validity.instruments.jlens import JLENS_PRIMARY_TERMS
from ea_probe_validity.operational_prepare import (
    _write_jlens_token_preflight,
    prepare_operational_inputs,
)


ROOT = Path(__file__).resolve().parents[1]


def _text(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_shell_scripts_are_syntax_valid():
    paths = [
        ROOT / "scripts" / "submit_construct_calibration.sh",
        ROOT / "scripts" / "resubmit_construct_calibration.sh",
        ROOT / "scripts" / "finalize_construct_calibration.sh",
        ROOT / "scripts" / "approve_construct_calibration.sh",
        ROOT / "scripts" / "submit_construct_full.sh",
        ROOT / "slurm" / "construct_prepare.sbatch",
        ROOT / "slurm" / "construct_calibration.sbatch",
        ROOT / "slurm" / "construct_calibration_judge.sbatch",
        ROOT / "slurm" / "construct_calibration_finalize.sbatch",
        ROOT / "slurm" / "construct_gpu_stage.sbatch",
        ROOT / "slurm" / "construct_cpu_stage.sbatch",
        ROOT / "slurm" / "construct_judge.sbatch",
    ]
    for path in paths:
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_full_submit_dependency_chain_is_exact_and_fail_closed():
    script = _text("scripts/submit_construct_full.sh")
    dependencies = re.findall(r'--dependency="afterok:\$(\w+_JOB)"', script)
    assert dependencies == [
        "EXTRACT_JOB",
        "FIT_JOB",
        "PERMUTATION_JOB",
        "FIT_FINALIZE_JOB",
        "OFFLINE_JOB",
        "INTERACTIVE_JOB",
        "GENERATIVE_JOB",
        "JUDGE_JOB",
    ]
    assert "workflow_guard" in script
    assert "EA_APPROVED_FROZEN_HASH=$APPROVED_HASH" in script
    assert "OPENAI_API_KEY must be exported" in script
    assert "EA_PROBE_PERMUTATION_SHARDS" in script
    assert "construct_judge.sbatch" in script


def test_every_full_stage_rechecks_approval_and_passes_records_to_runner():
    for relative in (
        "slurm/construct_gpu_stage.sbatch",
        "slurm/construct_cpu_stage.sbatch",
        "slurm/construct_judge.sbatch",
    ):
        script = _text(relative)
        assert "ea_probe_validity.workflow_guard" in script
        assert '--expected-hash "$EA_APPROVED_FROZEN_HASH"' in script
        assert '--frozen-manifest "$CONTROL_DIR/frozen_manifest.json"' in script
        assert '--approval "$CONTROL_DIR/approval.json"' in script


def test_model_jobs_use_one_fixed_kempner_h100_request():
    for relative in (
        "slurm/construct_calibration.sbatch",
        "slurm/construct_gpu_stage.sbatch",
    ):
        batch = _text(relative)
        assert "#SBATCH --gpus=nvidia_h100_80gb_hbm3:1" in batch
        assert "#SBATCH --partition=kempner_h100" in batch
        assert "#SBATCH --account=kempner_dam_lab" in batch
        assert "#SBATCH --constraint=h100" in batch
    for relative in (
        "scripts/submit_construct_calibration.sh",
        "scripts/resubmit_construct_calibration.sh",
        "scripts/submit_construct_full.sh",
    ):
        script = _text(relative)
        assert "EA_PROBE_GPU_PROFILE" not in script
        assert "GPU_REQUEST" not in script


def test_cpu_jobs_avoid_the_slow_shared_partition():
    for relative in (
        "slurm/construct_cpu_stage.sbatch",
        "slurm/construct_calibration_judge.sbatch",
        "slurm/construct_judge.sbatch",
        "slurm/prepare_runtime.sbatch",
    ):
        batch = _text(relative)
        assert "#SBATCH --partition=sapphire" in batch
        assert "#SBATCH --partition=shared" not in batch


def test_preparation_precedes_calibration_and_requires_terms_acknowledgment():
    submit = _text("scripts/submit_construct_calibration.sh")
    assert '--dependency="afterok:$PREP_JOB"' in submit
    assert "HF_TOKEN must be exported" in submit
    assert "EA_ACCEPT_GEMMA_TERMS=1" in submit
    assert "EA_ACCEPT_UNVERIFIED_SOURCE_TERMS=1" in submit
    prepare = _text("slurm/construct_prepare.sbatch")
    assert "#SBATCH --partition=test" in prepare
    assert "#SBATCH --time=12:00:00" in prepare
    assert "#SBATCH --cpus-per-task=4" in prepare
    assert "#SBATCH --mem=16G" in prepare
    assert "${HF_TOKEN:?" in prepare
    assert "--accept-gemma-terms" in prepare
    assert "--accept-unverified-source-terms" in prepare
    calibration = _text("slurm/construct_calibration.sbatch")
    assert "--stage calibration --calibration" in calibration
    assert "--calibration-phase model" in calibration
    assert "OPENAI_API_KEY" not in calibration
    judge = _text("slurm/construct_calibration_judge.sbatch")
    assert "#SBATCH --partition=sapphire" in judge
    assert "--calibration-phase judge" in judge
    assert "calibration_gate evaluate" in judge
    assert "calibration_gate freeze" not in judge
    finalize = _text("slurm/construct_calibration_finalize.sbatch")
    assert "#SBATCH --partition=test" in finalize
    assert "--calibration-phase finalize" in finalize
    assert "calibration_gate freeze" in finalize


def test_gpu_calibration_releases_before_openai_batch_waiting():
    submit = _text("scripts/submit_construct_calibration.sh")
    assert '--dependency="afterok:$CALIBRATION_JOB"' in submit
    assert "construct_calibration_judge.sbatch" in submit
    gpu = _text("slurm/construct_calibration.sbatch")
    assert "calibration-phase judge" not in gpu
    assert "EA_PROBE_JUDGE" not in gpu


def test_calibration_gpu_preflight_and_preparation_reuse_submitter_are_fail_closed():
    gpu = _text("slurm/construct_calibration.sbatch")
    assert "ea_probe_validity.gpu_preflight" in gpu
    assert "--maximum-initial-used-gib 2" in gpu
    assert "--kill-on-bad-exit=1" in gpu
    assert "#SBATCH --cpus-per-task=4" in gpu
    assert "#SBATCH --mem=64G" in gpu
    retry = _text("scripts/resubmit_construct_calibration.sh")
    assert "preparation_manifest.json" in retry
    assert "artifact_manifest.json" in retry
    assert "data_manifest.json" in retry
    assert "OPENAI_API_KEY must be exported" in retry
    assert '--dependency="afterok:$CALIBRATION_JOB"' in retry
    assert "construct_prepare.sbatch" not in retry


def test_operational_prepare_refuses_network_work_without_terms_acknowledgment(tmp_path):
    with pytest.raises(RuntimeError, match="accept-gemma-terms"):
        prepare_operational_inputs(
            ROOT / "configs" / "construct_validity_gemma27.json",
            tmp_path / "runtime",
            tmp_path / "control",
        )


def test_jlens_tokenizer_preflight_records_surfaces_and_fails_before_gpu(
    tmp_path: Path,
) -> None:
    config = load_construct_config(
        ROOT / "configs" / "construct_validity_gemma27.json"
    )
    noun_manifest = json.loads(
        (
            ROOT / "configs" / "jlens_concrete_nouns.representative_v1.json"
        ).read_text(encoding="utf-8")
    )
    nouns = noun_manifest["concrete_noun_controls"]

    class FixtureTokenizer:
        vocab_size = 262_144

        def __init__(self, *, collision: bool = False) -> None:
            terms = [*JLENS_PRIMARY_TERMS, *nouns]
            self.ids = {term: index + 100 for index, term in enumerate(terms)}
            if collision:
                self.ids[nouns[-1]] = self.ids[nouns[-2]]

        def encode(self, text, add_special_tokens=False):
            del add_special_tokens
            if text == nouns[0]:
                return [1, 2]
            return [self.ids[text.strip()]]

    control_dir = tmp_path / "passed"
    path, record = _write_jlens_token_preflight(
        config,
        tmp_path / "model",
        control_dir,
        tokenizer=FixtureTokenizer(),
    )
    assert path.is_file()
    assert record["status"] == "passed"
    assert len(record["primary_resolutions"]) == 2
    assert len(record["control_resolutions"]) == 100
    assert record["control_resolutions"][0]["resolved_surface"] == f" {nouns[0]}"
    assert all(row["token_id"] is not None for row in record["control_resolutions"])
    body = {key: value for key, value in record.items() if key != "preflight_sha256"}
    assert record["preflight_sha256"] == stable_hash(body)

    failed_dir = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="failed before GPU calibration"):
        _write_jlens_token_preflight(
            config,
            tmp_path / "model",
            failed_dir,
            tokenizer=FixtureTokenizer(collision=True),
        )
    failure = json.loads(
        (failed_dir / "jlens_token_preflight.json").read_text(encoding="utf-8")
    )
    assert failure["status"] == "failed"
    assert len(failure["control_resolutions"]) == 100
    assert failure["control_resolutions"][-1]["duplicate_of"] == nouns[-2]
    assert failure["control_resolutions"][-1]["reason"] == "duplicate token id"
