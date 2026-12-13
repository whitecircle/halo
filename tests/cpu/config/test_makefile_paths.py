"""Makefile Docker commands must quote checkout and scratch paths containing spaces."""

from __future__ import annotations

import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.cpu
@pytest.mark.parametrize("target", ["test-cpu", "test-gpu-core"])
def test_makefile_docker_run_preserves_spaces_in_paths(tmp_path: Path, target: str) -> None:
    """Paths with spaces in CURDIR and HALO_SCRATCH stay single arguments to docker run."""
    checkout = tmp_path / "halo checkout"
    scratch = tmp_path / "halo scratch"
    checkout.mkdir()
    scratch.mkdir()
    shutil.copy(REPO_ROOT / "Makefile", checkout / "Makefile")

    proc = subprocess.run(
        ["make", "-n", target, f"HALO_SCRATCH={scratch}", "ENV_FILE=", "AWS_DIR="],
        cwd=checkout,
        capture_output=True,
        text=True,
        check=True,
    )
    docker_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip().startswith("docker run ")]
    assert docker_lines, f"expected a docker run command in make -n {target} output:\n{proc.stdout}"

    argv = shlex.split(docker_lines[0])
    assert f"{checkout.resolve()}:/workspace" in argv or f"{checkout}:/workspace" in argv
    if target == "test-gpu-core":
        assert f"{scratch}:{scratch}" in argv
    else:
        assert f"{scratch}/hf:{scratch}/hf" in argv
