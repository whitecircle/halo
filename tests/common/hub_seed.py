"""The Hub files the CPU tier reads: configs, tokenizers, chat templates and remote code, never weights.

The repos are derived, not listed: every Hub id a shipped example trains (``model_name_or_path``
under ``examples/``), every one a cookbook's command names, every checkpoint constant in
:mod:`tests.common.models` (where a test names what it loads), the snapshots its ``PINNED_REVISIONS``
pins, and those the reference benchmark rows pin. A test that reads a repo outside that set
skips, and fails under ``HALO_TEST_REQUIRE_HUB_CACHE`` (:mod:`tests.common.tokenizers`).

    python -m tests.common.hub_seed          # download the seed into HF_HOME
    python -m tests.common.hub_seed --list   # one ``repo`` or ``repo@revision`` per line
"""

import argparse
import functools
import re
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

from scripts.benchmarks.reference.rows import load_rows
from tests.common import models
from tests.common.repo import REPO_ROOT

ALLOW_PATTERNS = ["*.json", "*.jinja", "*.txt", "*.model", "*.py", "*.tiktoken"]
# The Hub refuses these to an anonymous client, so the seed leaves them out and their tests skip.
GATED_REPOS = frozenset({models.GEMMA3_4B_IT})
# ``namespace/name``; an absolute path or a deeper tree never matches.
_HUB_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")


@functools.cache
def _example_configs() -> tuple[dict, ...]:
    return tuple(
        yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for path in sorted((REPO_ROOT / "examples").rglob("*.yaml"))
    )


@functools.cache
def local_output_roots() -> frozenset[str]:
    """The top-level dirs example runs write into; ``checkpoints/<run>`` is a local path shaped like a Hub id and must
    not be fetched."""
    return frozenset(
        Path(config["output_dir"]).parts[0]
        for config in _example_configs()
        if isinstance(config.get("output_dir"), str) and not Path(config["output_dir"]).is_absolute()
    )


def is_hub_repo(reference: str) -> bool:
    return (
        bool(_HUB_ID.fullmatch(reference))
        and reference.split("/", 1)[0] not in local_output_roots()
        and not Path(reference).exists()
    )


def example_repos() -> set[str]:
    references = (config.get("model_name_or_path") for config in _example_configs())
    return {ref for ref in references if isinstance(ref, str) and is_hub_repo(ref)}


def cookbook_repos() -> set[str]:
    pages = "\n".join(path.read_text(encoding="utf-8") for path in (REPO_ROOT / "human-docs/cookbooks").glob("*.md"))
    return {ref for ref in re.findall(r"--(?:model_name_or_path=|model_id )(\S+)", pages) if is_hub_repo(ref)}


def roster_repos() -> set[str]:
    return {
        value
        for name, value in vars(models).items()
        if name.isupper() and isinstance(value, str) and is_hub_repo(value)
    }


def reference_row_pins() -> set[tuple[str, str]]:
    models_of_rows = [row["model"] for row in load_rows().values()]
    return {(model["id"], model["revision"]) for model in models_of_rows if model["revision"] is not None}


def seed_repos() -> list[tuple[str, str | None]]:
    """Every ``(repo, revision)`` to fetch; None is the repo's main."""
    latest = sorted((example_repos() | cookbook_repos() | roster_repos()) - GATED_REPOS)
    return [(repo, None) for repo in latest] + sorted(set(models.PINNED_REVISIONS.items()) | reference_row_pins())


def download() -> None:
    """Fetch the whole seed, then exit naming every repo that could not be fetched."""
    failures = []
    for repo, revision in seed_repos():
        try:
            snapshot_download(repo, revision=revision, allow_patterns=ALLOW_PATTERNS)
        except Exception as e:
            failures.append(f"  {repo}@{revision or 'main'}: {type(e).__name__}: {e}")
    if failures:
        raise SystemExit("hub seed: cannot fetch\n" + "\n".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--list", action="store_true", help="print the seed instead of downloading it")
    if parser.parse_args().list:
        for repo, revision in seed_repos():
            print(repo if revision is None else f"{repo}@{revision}")
    else:
        download()


if __name__ == "__main__":
    main()
