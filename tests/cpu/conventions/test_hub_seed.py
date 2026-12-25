#!/usr/bin/env python
"""The Hub seed and its cache-miss policy: ``HALO_TEST_REQUIRE_HUB_CACHE`` turns a miss on any repo the seed could
hold into a failure, so a new repo cannot pass an offline run as a skip. Gated repos and local paths still skip. A
snapshot fetched without its tokenizer files is a miss, as is an uncached repo read through a tokenizer subfolder."""

import json

import huggingface_hub.constants
import pytest
import yaml

from halo.model_loading.tokenizer_setup import resolve_tokenizer_subfolder_kwargs
from tests.common.hub_seed import GATED_REPOS, cookbook_repos, example_repos, is_hub_repo, roster_repos, seed_repos
from tests.common.models import (
    GEMMA3_4B_IT,
    GEMMA4_26B_A4B,
    GPT_OSS_20B,
    GPT_OSS_20B_PATCHED,
    PINNED_REVISIONS,
    QWEN3_0_6B,
)
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import (
    REQUIRE_HUB_CACHE,
    fail_if_cache_required,
    load_cached_tokenizer,
    try_cached_config,
    try_cached_tokenizer,
)

_UNSEEDED = "halo-tests/no-such-repo"


@pytest.mark.parametrize(
    ("reference", "hub"),
    [
        (QWEN3_0_6B, True),
        (GPT_OSS_20B_PATCHED, False),
        ("checkpoints/run/checkpoint-200", False),
        ("checkpoints/stage1-run", False),
        ("gpt-oss-20b", False),
    ],
)
def test_hub_ids_are_told_from_local_checkpoints(reference, hub):
    assert is_hub_repo(reference) is hub


def _example_references() -> set[str]:
    """Every example's ``model_name_or_path``, read here rather than through the seed's own parser."""
    return {
        yaml.safe_load(path.read_text(encoding="utf-8"))["model_name_or_path"]
        for path in (REPO_ROOT / "examples").rglob("*.yaml")
    }


def test_the_seed_holds_every_example_hub_id_and_no_local_checkpoint():
    references = _example_references()
    fetched = {repo for repo, revision in seed_repos() if revision is None}
    local = {ref for ref in references if ref.startswith(("/", "checkpoints/"))}
    assert GEMMA4_26B_A4B in references and local, "precondition: the examples train a Hub id and a local path"
    assert GEMMA4_26B_A4B in fetched, f"the seed misses {GEMMA4_26B_A4B}, which an example trains"
    assert not local & fetched, f"the seed would fetch local checkpoints: {sorted(local & fetched)}"
    assert references - local <= fetched | GATED_REPOS, sorted(references - local - fetched - GATED_REPOS)


def test_the_seed_holds_the_roster_and_the_pins_but_no_gated_repo():
    assert example_repos() and roster_repos() and cookbook_repos(), "a seed source parsed to nothing"
    assert QWEN3_0_6B in roster_repos()
    fetched = {repo for repo, revision in seed_repos() if revision is None}
    assert (roster_repos() | cookbook_repos()) - GATED_REPOS <= fetched
    assert not fetched & GATED_REPOS, f"the seed fetches gated repos: {fetched & GATED_REPOS}"
    assert set(PINNED_REVISIONS.items()) <= set(seed_repos())


def test_the_seed_holds_the_revision_each_reference_row_pins():
    """Offline, a row's config is read at its pin: the repo's main alone misses it once the repo moves on."""
    rows = yaml.safe_load((REPO_ROOT / "scripts/benchmarks/reference/rows.yaml").read_text(encoding="utf-8"))["rows"]
    pins = {(row["model"]["id"], row["model"]["revision"]) for row in rows}
    assert (GPT_OSS_20B, "cc89b3e7fd423253264883a80a4fa5abc619649f") in pins, "precondition: a row pins gpt-oss-20b"
    assert pins <= set(seed_repos()), sorted(pins - set(seed_repos()))


def test_a_miss_skips_by_default(monkeypatch):
    monkeypatch.delenv(REQUIRE_HUB_CACHE, raising=False)
    assert try_cached_tokenizer(_UNSEEDED) is None


def test_a_miss_fails_where_the_cache_must_be_complete(monkeypatch):
    monkeypatch.setenv(REQUIRE_HUB_CACHE, "1")
    with pytest.raises(pytest.fail.Exception, match="not in the local HF cache"):
        try_cached_tokenizer(_UNSEEDED)


def _cache_holding(monkeypatch, cache, files: dict[str, dict]) -> None:
    """A Hub cache at ``cache`` whose one snapshot of ``_UNSEEDED`` holds ``files``, as a partial fetch leaves it."""
    root = cache / f"models--{_UNSEEDED.replace('/', '--')}"
    snapshot = root / "snapshots" / ("0" * 40)
    snapshot.mkdir(parents=True)
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text("0" * 40)
    for name, content in files.items():
        (snapshot / name).parent.mkdir(exist_ok=True)
        (snapshot / name).write_text(json.dumps(content))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.delenv(REQUIRE_HUB_CACHE, raising=False)


def test_a_snapshot_fetched_without_its_tokenizer_files_skips_naming_them(monkeypatch, tmp_path):
    """transformers builds the tokenizer from the model config there, and raises ValueError, not OSError."""
    _cache_holding(monkeypatch, tmp_path, {"config.json": {"model_type": "llama"}})
    with pytest.raises(pytest.skip.Exception, match="holds no tokenizer_config.json or tokenizer.json"):
        load_cached_tokenizer(_UNSEEDED)


def test_a_tokenizer_failing_to_build_from_its_own_files_raises(monkeypatch, tmp_path):
    _cache_holding(
        monkeypatch,
        tmp_path,
        {"config.json": {"model_type": "llama"}, "tokenizer_config.json": {"tokenizer_class": "NoSuchTokenizerFast"}},
    )
    with pytest.raises(ValueError, match="backend tokenizer"):
        try_cached_tokenizer(_UNSEEDED)


def test_a_subfolder_tokenizer_of_an_uncached_repo_skips_naming_its_files(monkeypatch, tmp_path):
    """The subfolder keywords carry an empty config, so transformers builds the tokenizer from no file and raises
    ValueError where an uncached repo otherwise raises OSError."""
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.delenv(REQUIRE_HUB_CACHE, raising=False)
    with pytest.raises(pytest.skip.Exception, match="holds no compat/tokenizer_config.json or compat/tokenizer.json"):
        load_cached_tokenizer(_UNSEEDED, **resolve_tokenizer_subfolder_kwargs("compat"))


def test_a_subfolder_tokenizer_failing_to_build_from_its_own_files_raises(monkeypatch, tmp_path):
    _cache_holding(monkeypatch, tmp_path, {"compat/tokenizer_config.json": {"tokenizer_class": "NoSuchTokenizerFast"}})
    with pytest.raises(ValueError, match="backend tokenizer"):
        try_cached_tokenizer(_UNSEEDED, **resolve_tokenizer_subfolder_kwargs("compat"))


@pytest.mark.parametrize(
    ("reference", "revision", "remedy"),
    [
        (QWEN3_0_6B, None, "run `make seed-hf-cache`"),
        (*next(iter(PINNED_REVISIONS.items())), "run `make seed-hf-cache`"),
        (QWEN3_0_6B, "0" * 40, "in PINNED_REVISIONS"),
        (_UNSEEDED, None, "in tests/common/models.py"),
    ],
    ids=["seeded", "pinned", "unpinned-revision", "unseeded"],
)
def test_the_failure_names_the_step_that_fills_the_cache(monkeypatch, reference, revision, remedy):
    """A repo the seed already holds needs a re-seed, not a roster edit, and the reverse."""
    monkeypatch.setenv(REQUIRE_HUB_CACHE, "1")
    with pytest.raises(pytest.fail.Exception) as failure:
        fail_if_cache_required(reference, "tokenizer", revision)
    assert remedy in str(failure.value), str(failure.value)


@pytest.mark.parametrize("reference", [GEMMA3_4B_IT, GPT_OSS_20B_PATCHED])
def test_gated_repos_and_local_paths_may_miss_where_the_cache_must_be_complete(monkeypatch, reference):
    monkeypatch.setenv(REQUIRE_HUB_CACHE, "1")
    assert fail_if_cache_required(reference, "tokenizer") is None


def test_a_broken_config_raises_instead_of_reading_as_not_cached(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "halo-no-such-model-type"}))
    with pytest.raises(ValueError, match="halo-no-such-model-type"):
        try_cached_config(str(tmp_path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
