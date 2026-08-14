import re
import subprocess
from pathlib import Path

import pytest

from ea_probe_validity.operational_prepare import prepare_operational_inputs


ROOT = Path(__file__).resolve().parents[1]


def _text(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_shell_scripts_are_syntax_valid():
    paths = [
        ROOT / "scripts" / "submit_construct_calibration.sh",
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


def test_gpu_profile_defaults_to_four_a100s_and_supports_two_80gb_cards():
    script = _text("scripts/submit_construct_full.sh")
    assert "--gpus=nvidia_a100-sxm4-40gb:4" in script
    assert "--gpus=nvidia_a100-sxm4-80gb:2" in script
    assert 'EA_PROBE_GPU_PARTITION:-kempner' in script
    assert 'EA_PROBE_GPU_PARTITION:-gpu' in script
    assert 'EA_PROBE_GPU_ACCOUNT:-kempner_dam_lab' in script
    assert 'EA_PROBE_GPU_ACCOUNT:-dam_lab' in script
    assert "a100_80g" not in script
    batch = _text("slurm/construct_gpu_stage.sbatch")
    assert "#SBATCH --gres" not in batch
    assert "#SBATCH --constraint=a100" in batch


def test_preparation_precedes_calibration_and_requires_terms_acknowledgment():
    submit = _text("scripts/submit_construct_calibration.sh")
    assert '--dependency="afterok:$PREP_JOB"' in submit
    assert "EA_ACCEPT_GEMMA_TERMS=1" in submit
    prepare = _text("slurm/construct_prepare.sbatch")
    assert "--accept-gemma-terms" in prepare
    calibration = _text("slurm/construct_calibration.sbatch")
    assert "--stage calibration --calibration" in calibration
    assert "--calibration-phase model" in calibration
    assert "OPENAI_API_KEY" not in calibration
    judge = _text("slurm/construct_calibration_judge.sbatch")
    assert "--calibration-phase judge" in judge
    assert "calibration_gate evaluate" in judge
    assert "calibration_gate freeze" not in judge
    finalize = _text("slurm/construct_calibration_finalize.sbatch")
    assert "--calibration-phase finalize" in finalize
    assert "calibration_gate freeze" in finalize


def test_gpu_calibration_releases_before_openai_batch_waiting():
    submit = _text("scripts/submit_construct_calibration.sh")
    assert '--dependency="afterok:$CALIBRATION_JOB"' in submit
    assert "construct_calibration_judge.sbatch" in submit
    gpu = _text("slurm/construct_calibration.sbatch")
    assert "calibration-phase judge" not in gpu
    assert "EA_PROBE_JUDGE" not in gpu


def test_operational_prepare_refuses_network_work_without_terms_acknowledgment(tmp_path):
    with pytest.raises(RuntimeError, match="accept-gemma-terms"):
        prepare_operational_inputs(
            ROOT / "configs" / "construct_validity_gemma27.json",
            tmp_path / "runtime",
            tmp_path / "control",
        )
