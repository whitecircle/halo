"""Tokenizer, processor and config loading from the local HF cache, for CPU tests needing a real one. With
``local_files_only``, an ``OSError``, or a tokenizer's ``ValueError`` where the cache holds no tokenizer file for it,
means not cached and every other failure propagates. A miss skips, except under ``HALO_TEST_REQUIRE_HUB_CACHE``, where
a miss on a seedable repo fails. Gated repos and local paths still skip."""

from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

import pytest
from huggingface_hub import try_to_load_from_cache
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, GenerationConfig
from transformers.utils.chat_template_utils import _compile_jinja_template

import halo.models.upstream.qwen4_processor  # noqa: F401  registers Qwen4's processor before AutoProcessor resolves
from halo.data.turn_markers import resolve_eos_token_ids
from halo.env import env_flag
from tests.common.hub_seed import GATED_REPOS, is_hub_repo, seed_repos

REQUIRE_HUB_CACHE = "HALO_TEST_REQUIRE_HUB_CACHE"
# What a tokenizer builds from: a snapshot holding the model config and neither was fetched without its tokenizer.
_TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json")


def _remedy(reference: str, revision: str | None) -> str:
    """How to get ``reference`` into the cache: re-seed, pin the revision, or add the repo to the roster."""
    seeded = seed_repos()
    spelled = reference if revision is None else f"{reference}@{revision}"
    if (reference, revision) in seeded:
        return f"The seed holds {spelled}: run `make seed-hf-cache`."
    if revision is not None and any(repo == reference for repo, _ in seeded):
        return f"Pin {spelled} in PINNED_REVISIONS (tests/common/models.py) so `make seed-hf-cache` fetches it."
    return f"Name {reference} in tests/common/models.py so `make seed-hf-cache` fetches it."


def fail_if_cache_required(reference: str, what: str, revision: str | None = None) -> None:
    if env_flag(REQUIRE_HUB_CACHE) and is_hub_repo(reference) and reference not in GATED_REPOS:
        pytest.fail(
            f"{what} {reference} is not in the local HF cache, which {REQUIRE_HUB_CACHE} requires. "
            + _remedy(reference, revision)
        )


def skip_uncached(reference: str, what: str, revision: str | None = None, missing: Sequence[str] = ()) -> NoReturn:
    fail_if_cache_required(reference, what, revision)
    where = "in the local HF cache" if is_hub_repo(reference) else "on this host"
    lacking = f": its cached snapshot holds no {' or '.join(missing)}" if missing else ""
    pytest.skip(f"{what} {reference} is not {where}{lacking}")


def _missing_tokenizer_files(reference: str, revision: str | None, subfolder: str | None) -> tuple[str, ...]:
    """The tokenizer files the cache holds none of for ``reference``, or none where it holds one. At the root that is a
    snapshot fetched with the model config alone. Under ``subfolder`` it is also a repo not cached at all: the empty
    config a subfolder load passes has transformers build the tokenizer from no file, not look for the config."""
    if not is_hub_repo(reference):
        return ()

    def cached(name: str) -> bool:
        return isinstance(try_to_load_from_cache(reference, name, revision=revision), str)

    files = tuple(name if subfolder is None else f"{subfolder}/{name}" for name in _TOKENIZER_FILES)
    if any(cached(name) for name in files) or (subfolder is None and not cached("config.json")):
        return ()
    return files


def try_cached_tokenizer(name: str, **kwargs):
    """The tokenizer from the local cache or None, for roster probes that must keep scanning rather than skip."""
    try:
        return AutoTokenizer.from_pretrained(name, local_files_only=True, **kwargs)
    except (OSError, ValueError) as failure:
        missing = _missing_tokenizer_files(name, kwargs.get("revision"), kwargs.get("subfolder"))
        if isinstance(failure, ValueError) and not missing:
            raise
        fail_if_cache_required(name, "tokenizer", kwargs.get("revision"))
        return None


def load_cached_tokenizer(name: str, **kwargs):
    tokenizer = try_cached_tokenizer(name, **kwargs)
    if tokenizer is None:
        revision = kwargs.get("revision")
        skip_uncached(name, "tokenizer", revision, _missing_tokenizer_files(name, revision, kwargs.get("subfolder")))
    return tokenizer


def _try_cached_processor(name: str, **kwargs):
    """The processor from the local cache or None; a processor-only snapshot is enough to render and tokenize."""
    try:
        return AutoProcessor.from_pretrained(name, local_files_only=True, **kwargs)
    except OSError:
        return None


def load_cached_processor(name: str, **kwargs):
    processor = _try_cached_processor(name, **kwargs)
    if processor is None:
        skip_uncached(name, "processor", kwargs.get("revision"))
    return processor


def try_cached_config(reference: str, **kwargs):
    """The model config from the local cache or None; ``reference`` may be a local path, absent paths read None too."""
    if not is_hub_repo(reference) and not Path(reference).exists():
        return None
    try:
        return AutoConfig.from_pretrained(reference, local_files_only=True, **kwargs)
    except OSError:
        fail_if_cache_required(reference, "config", kwargs.get("revision"))
        return None


def load_cached_config(reference: str, **kwargs):
    config = try_cached_config(reference, **kwargs)
    if config is None:
        skip_uncached(reference, "config", kwargs.get("revision"))
    return config


def load_cached_generation_config(reference: str, **kwargs):
    """The checkpoint's ``generation_config.json`` from the local cache, the stops a served model halts at."""
    try:
        return GenerationConfig.from_pretrained(reference, local_files_only=True, **kwargs)
    except OSError:
        skip_uncached(reference, "generation config", kwargs.get("revision"))


def resolve_cached_eos_token_ids(reference: str, tokenizer, **kwargs) -> frozenset[int]:
    """The turn terminators a run of ``reference`` resolves off its cached model and generation configs."""
    return resolve_eos_token_ids(
        tokenizer, load_cached_config(reference, **kwargs), load_cached_generation_config(reference, **kwargs)
    )


class TemplateTokenizer:
    """A chat template's text as the one tokenizer method the startup template checks call."""

    def __init__(self, template: str):
        self._template = _compile_jinja_template(template)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        return self._template.render(
            messages=messages, add_generation_prompt=add_generation_prompt, bos_token="<s>", **kwargs
        )
