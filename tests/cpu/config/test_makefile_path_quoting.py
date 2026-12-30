#!/usr/bin/env python
"""A checkout, scratch volume, HF cache, env file, home directory, config or renames map whose path holds a space
reaches every command the ``Makefile`` runs whole: the space moves no boundary between the words bash splits a recipe
into."""

import os
import re

import pytest

from tests.common.makefile import makefile_dry_run, shell_commands
from tests.common.repo import REPO_ROOT

# Each host path a recipe expands, holding a space. HOME places the default AWS_DIR.
SPACED = {
    "CURDIR": "/srv/halo checkout",
    "GIT_COMMON_DIR": "/srv/halo checkout/.git",
    "HALO_SCRATCH": "/mnt/big disk",
    "HF_CACHE": "/mnt/hf cache",
    "ENV_FILE": "/etc/halo env/.env",
    "HOME": "/home/halo user",
    "CONFIG": "/mnt/big disk/configs/sft.yaml",
    "RENAMES": "/srv/halo checkout/renames.json",
}
PLAIN = {name: path.replace(" ", "-") for name, path in SPACED.items()}
DOCKER_RUN = {"CURDIR", "HALO_SCRATCH", "ENV_FILE", "HOME"}
DOCKER_RUN_CPU = {"CURDIR", "HF_CACHE"}
# The paths each target's commands must carry, so a target that stops expanding one does not pass unchecked.
TARGETS = {
    ("check-lock",): {"CURDIR"},
    ("test-cpu",): DOCKER_RUN_CPU,
    ("seed-hf-cache",): DOCKER_RUN_CPU,
    ("test-gpu-core",): DOCKER_RUN,
    ("test-gpu-full",): DOCKER_RUN,
    ("test-gpu-vllm",): DOCKER_RUN,
    ("test-gpu-sglang",): DOCKER_RUN,
    ("bench",): DOCKER_RUN,
    ("bench-band",): DOCKER_RUN_CPU | {"GIT_COMMON_DIR"},
    ("verify-move",): DOCKER_RUN_CPU | {"GIT_COMMON_DIR", "RENAMES"},
    ("verify-artifacts",): DOCKER_RUN_CPU | {"GIT_COMMON_DIR"},
    ("verify-ep",): DOCKER_RUN_CPU | {"GIT_COMMON_DIR"},
    ("verify-ep", "TIER=gpu"): DOCKER_RUN | {"GIT_COMMON_DIR"},
    ("verify-cp",): DOCKER_RUN_CPU | {"GIT_COMMON_DIR"},
    ("verify-efficiency",): DOCKER_RUN_CPU | {"GIT_COMMON_DIR"},
    ("train",): DOCKER_RUN | {"CONFIG"},
    ("up-vllm-inkling2",): DOCKER_RUN,
    ("train-inkling2",): DOCKER_RUN,
    ("up-vllm-inkling2-mini",): DOCKER_RUN,
    ("train-inkling2-mini",): DOCKER_RUN,
    ("clean",): {"HALO_SCRATCH"},
}


def _commands(target: tuple[str, ...], paths: dict[str, str]) -> list[list[str]]:
    overrides = [f"{name}={path}" for name, path in paths.items() if name != "HOME"]
    listing = makefile_dry_run(
        *target,
        *overrides,
        "BASE=base",
        "IMAGE_ID=sha256:0",
        env={"PATH": os.environ["PATH"], "HOME": paths["HOME"]},
    ).stdout
    return shell_commands(listing)


def _respaced(word: str) -> str:
    for name, path in PLAIN.items():
        word = word.replace(path, SPACED[name])
    return word


@pytest.mark.parametrize("target", TARGETS, ids=" ".join)
def test_a_space_in_a_host_path_moves_no_word_boundary(target):
    """Unquoted, ``-v /srv/halo checkout:/workspace`` reaches docker as the volume ``/srv/halo`` and the image
    ``checkout:/workspace``, and ``clean`` removes ``/mnt/big``."""
    spaced = _commands(target, SPACED)
    assert spaced == [[_respaced(word) for word in words] for words in _commands(target, PLAIN)]
    carried = {name for name, path in SPACED.items() if any(path in word for words in spaced for word in words)}
    assert TARGETS[target] <= carried


def test_every_target_that_runs_the_image_is_checked():
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    runners = {
        name
        for name, recipe in re.findall(r"^([\w-]+):.*\n((?:\t.*\n)+)", makefile, re.MULTILINE)
        if re.search(r"\$\((?:DOCKER_RUN|DOCKER_RUN_CPU|EQUIVALENCE_RUN)\)", recipe)
    }
    assert "test-cpu" in runners, "the recipe scan lost its anchor"
    assert runners <= {target[0] for target in TARGETS}


def test_a_tilde_left_in_a_path_and_an_unset_home_stop_the_run():
    """zsh passes ``AWS_DIR=~/creds`` through unexpanded, which the quoted mount would hand docker as a literal ``~``,
    and with HOME unset the default would mount ``/.aws``."""
    env = {"PATH": os.environ["PATH"], "HOME": SPACED["HOME"]}
    for override in ("AWS_DIR=~/creds", "ENV_FILE=~/halo.env", "AWS_DIR=~"):
        refused = makefile_dry_run("test-gpu-core", "HALO_SCRATCH=/scratch", override, env=env, check=False)
        assert refused.returncode != 0, override
        assert "starts with ~" in refused.stderr, override
    homeless = makefile_dry_run(
        "test-gpu-core", "HALO_SCRATCH=/scratch", env={"PATH": os.environ["PATH"]}, check=False
    )
    assert homeless.returncode != 0
    assert "HOME is unset" in homeless.stderr
    creds_free = makefile_dry_run(
        "test-gpu-core", "HALO_SCRATCH=/scratch", "AWS_DIR=", env={"PATH": os.environ["PATH"]}
    )
    assert "/root/.aws" not in creds_free.stdout


def test_a_credential_path_reaches_docker_as_the_text_it_was_given():
    """Split into words, ``/etc/halo  env/.env`` would lose a space, and a ``~/`` after a space is no leading tilde."""
    listing = makefile_dry_run(
        "test-gpu-core",
        "HALO_SCRATCH=/scratch",
        "ENV_FILE=/etc/halo  env/.env",
        "AWS_DIR=/srv/aws ~/creds",
        env={"PATH": os.environ["PATH"], "HOME": SPACED["HOME"]},
    ).stdout
    words = [word for command in shell_commands(listing) for word in command]
    assert "/etc/halo  env/.env" in words
    assert "/srv/aws ~/creds:/root/.aws" in words


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
