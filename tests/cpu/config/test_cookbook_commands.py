#!/usr/bin/env python
"""Every training command a cookbook shows parses with its overrides and passes the startup checks at its process
count, and so does each layout its "Other layouts" section adds to the full fine-tune. Every checkpoint a command reads
is one the page writes."""

import re
import shlex
from pathlib import Path
from typing import NamedTuple

import pytest

from halo.cli import _lookup, training_methods
from tests.common.hub_seed import is_hub_repo
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_config
from tests.cpu.config.test_examples_parse import (
    TRAINING_ROOT,
    _bf16_capable,  # noqa: F401 (autouse fixture)
    parser_for,
)
from tests.cpu.config.test_examples_roster import (
    _hub_offline,  # noqa: F401 (autouse fixture)
    build_parallelism_config_at,
    check_model_shape,
    check_training_options,
)

COOKBOOKS = sorted((REPO_ROOT / "human-docs/cookbooks").glob("halo-*-cookbook.md"))
_HEADING = re.compile(r"^#{1,6} (.+)$")
_FENCE = re.compile(r"^\s*(?:```|~~~)(\w*)")
_TRAINING = re.compile(r"\bhalo launch \S|\bscripts/training/\S+\.py\b")
_SAVED_AS = re.compile(r"`([\w.-]+\.yaml)`")
_LAYOUT_SPAN = re.compile(r"`((?:-n \d+|--\w)[^`]*)`")
_ASSIGNMENT = re.compile(r"^\w+=")
_STEP = "/checkpoint-<step>"  # a run saves its model in step directories under output_dir
_READS = ("--adapter_dir", "--input_dir", "--model_id", "VLLM_MODEL", "SGLANG_MODEL")
_CONVERTER = re.compile(r"convert-[\w-]+-bf16$")


class Launch(NamedTuple):
    section: str
    method: str
    config: str
    nodes: int
    nproc: int
    overrides: tuple[str, ...]
    environment: dict[str, str]


class Cookbook(NamedTuple):
    launches: list[Launch]
    layouts: list[str]  # the flags each "Other layouts" entry adds or replaces
    configs: dict[str, Path | str]  # a file the page has the reader create: the recipe it copies, or its text
    origins: dict[str, str]  # a checkpoint path the page writes: what it was made from
    converted: set[str]  # the checkpoints a BF16 converter writes, without the release's quantization_config
    reads: list[str]  # the /data checkpoints the tool and server commands load


def _option(tokens: list[str], *names: str) -> str | None:
    """The value of the first of ``names`` in ``tokens``, spelled ``name value`` or ``name=value``."""
    for index, token in enumerate(tokens):
        name, equals, value = token.partition("=")
        if name in names:
            return value if equals else tokens[index + 1]
    return None


def _process_count(tokens: list[str]) -> tuple[int | None, list[str]]:
    """The ``-n`` value of ``tokens``, and the config overrides beside it."""
    count, overrides = None, list(tokens)
    if "-n" in overrides:
        at = overrides.index("-n")
        count = int(overrides[at + 1])
        del overrides[at : at + 2]
    stray = [token for token in overrides if not token.startswith("--")]
    assert not stray, f"overrides are spelled --key=value, and the process count -n <N>: {stray}"
    return count, overrides


def _launch(section: str, tokens: list[str], environment: dict[str, str]) -> Launch:
    """``halo launch <method> <config>`` or ``torchrun … scripts/training/<script>.py <config>``."""
    if tokens[0] == "halo":
        method, config, *rest = tokens[2:]
        nproc, rest = _process_count(rest)
        nodes, nproc = 1, nproc or 1
    else:
        at = next(index for index, token in enumerate(tokens) if token.startswith("scripts/training/"))
        method, config, *rest = tokens[at].removeprefix("scripts/training/").removesuffix(".py"), *tokens[at + 1 :]
        nodes = int(_option(tokens[:at], "--nnodes") or 1)
        nproc = int(_option(tokens[:at], "--nproc_per_node", "--nproc-per-node") or 1)
        _, rest = _process_count(rest)
    return Launch(section, method, config, nodes, nproc, tuple(rest), environment)


def read_cookbook(path: Path) -> Cookbook:
    page = Cookbook([], [], {}, {}, set(), [])
    section, fence, block, prose, layouts = "", None, [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if match := _FENCE.match(line):
            if fence is None:
                fence, block = match.group(1), []
                continue
            if fence == "yaml" and (names := _SAVED_AS.findall(" ".join(prose))):
                page.configs[names[-1]] = "\n".join(block)
            elif fence == "bash":
                _read_commands(page, section, "\n".join(block))
            else:
                assert not _TRAINING.search("\n".join(block)), (
                    f"{path.name}: put a training command in a ```bash fence"
                )
            fence, prose = None, []
        elif fence is not None:
            block.append(line)
        elif match := _HEADING.match(line):
            section, prose = match.group(1), []
        else:
            prose.append(line)
            if section.lower() == "other layouts":
                layouts.append(line)
    for layout in re.split(r"^- ", "\n".join(layouts), flags=re.MULTILINE)[1:]:
        flags = _LAYOUT_SPAN.findall(layout.replace("\n", " "))
        assert flags, f"{path.name}: this layout shows no `--flag=value`: {layout}"
        page.layouts.extend(flags)
    return page


def _config_value(page: Cookbook, config: str, field: str) -> str | None:
    """The top-level ``field`` of a recipe, or of a file the page has the reader create."""
    source = page.configs.get(config, REPO_ROOT / config)
    text = source if isinstance(source, str) else source.read_text(encoding="utf-8")
    match = re.search(rf"^{field}: *(\S+)", text, re.MULTILINE)
    return match.group(1) if match else None


def _read_commands(page: Cookbook, section: str, block: str) -> None:
    for line in block.replace("\\\n", " ").splitlines():
        tokens = shlex.split(line, comments=True)
        trains = _TRAINING.search(" ".join(tokens))
        if tokens[:1] == ["export"]:
            del tokens[0]
        if tokens[-1:] == ["&"]:
            del tokens[-1]
        environment = {}
        while tokens and _ASSIGNMENT.match(tokens[0]):
            name, _, value = tokens.pop(0).partition("=")
            environment[name] = value
        assert not tokens or not tokens[0].startswith("-"), f"the line above needs a trailing backslash: {line}"
        if tokens[:2] == ["halo", "launch"] or (tokens[:1] == ["torchrun"] and trains):
            launch = _launch(section, tokens, environment)
            page.launches.append(launch)
            source = _option(list(launch.overrides), "--model_name_or_path") or launch.config
            output = _option(list(launch.overrides), "--output_dir") or _config_value(
                page, launch.config, "output_dir"
            )
            page.origins[f"{output}{_STEP}"] = source
            continue
        assert not trains, f"write this as `halo launch` or `torchrun`, the forms checked here: {line}"
        if tokens[:1] == ["cp"]:
            page.configs[tokens[-1]] = REPO_ROOT / tokens[-2]
            continue
        arguments = [*tokens, *(f"{name}={value}" for name, value in environment.items())]
        for name in _READS:
            if (read := _option(arguments, name)) and (path := read.replace("$HALO_SCRATCH/", "/data/")):
                page.reads.append(path)
        if tokens[:2] == ["hf", "download"]:
            source, written = tokens[2], _option(tokens, "--local-dir")
        else:
            source = _option(tokens, "--model_id", "--base_model", "--input_dir", "--adapter_dir")
            written = _option(tokens, "--output_dir")
        if source and written:
            page.origins[written] = source
            if tokens[:2] == ["halo", "run"] and _CONVERTER.match(tokens[2]):
                page.converted.add(written)


def _values(page: Cookbook, launch: Launch, overrides: tuple[str, ...], tmp_path: Path):
    """The entry script and the parsed dataclasses of ``launch`` under ``overrides``."""
    methods = training_methods()
    script = _lookup(methods, launch.method, "method", REPO_ROOT).relative_to(TRAINING_ROOT).as_posix()
    source = page.configs.get(launch.config, REPO_ROOT / launch.config)
    if isinstance(source, str):
        (tmp_path / launch.config).write_text(source)
        source = tmp_path / launch.config
    parser = parser_for(script)
    return script, parser.parse_dict(parser.load_values([str(source), *overrides]))


def _release(page: Cookbook, reference: str) -> tuple[str, bool]:
    """The Hub id behind ``reference``, through the checkpoints the page itself writes, and whether one of them is a
    BF16 conversion. A local checkpoint a recipe names, with no command on the page writing it, comes back as it is."""
    seen = set()
    while reference in page.origins or reference.endswith(".yaml"):
        assert reference not in seen, f"{reference} is made from itself"
        seen.add(reference)
        reference = (
            _config_value(page, reference, "model_name_or_path")
            if reference.endswith(".yaml")
            else page.origins[reference]
        )
    return reference, not seen.isdisjoint(page.converted)


def _check(page: Cookbook, launch: Launch, overrides: tuple[str, ...], tmp_path: Path) -> None:
    script, parsed = _values(page, launch, overrides, tmp_path)
    model_arguments = next(obj for obj in parsed if type(obj).__name__ == "ModelArguments")
    named = _option(list(overrides), "--model_name_or_path")
    assert named is None or named in page.origins or is_hub_repo(named), f"no command on the page writes {named}"
    model_arguments.model_name_or_path, converted = _release(page, model_arguments.model_name_or_path)
    model_arguments.model_revision = None  # the offline seed holds one snapshot per repo
    parallelism = build_parallelism_config_at(
        script, parsed, world_size=launch.nodes * launch.nproc, gpus_per_node=launch.nproc
    )
    check_training_options(script, parsed, parallelism)
    config = load_cached_config(model_arguments.model_name_or_path, trust_remote_code=True)
    if converted:
        del config.quantization_config
    check_model_shape(parsed, parallelism, config)


def test_every_cookbook_shows_a_command():
    assert len(COOKBOOKS) > 10
    assert all(read_cookbook(path).launches for path in COOKBOOKS)


def test_cookbook_commands_start(subtests, tmp_path):
    for path in COOKBOOKS:
        page = read_cookbook(path)
        for launch in page.launches:
            with subtests.test(f"{path.stem}: {launch.section}: {launch.method} {launch.config}"):
                devices = launch.environment.get("CUDA_VISIBLE_DEVICES")
                assert devices is None or len(devices.split(",")) == launch.nproc, "CUDA_VISIBLE_DEVICES against -n"
                _check(page, launch, launch.overrides, tmp_path)


def test_cookbook_tools_and_servers_read_what_the_page_writes(subtests):
    for path in COOKBOOKS:
        with subtests.test(path.stem):
            page = read_cookbook(path)
            local = [read for read in page.reads if read.startswith("/data/") and "<" not in read.replace(_STEP, "")]
            unwritten = [read for read in local if read not in page.origins]
            assert not unwritten, f"no command on the page writes these: {unwritten}"


def test_cookbook_layouts_start(subtests, tmp_path):
    """A layout's flags replace the same flags of the page's full fine-tune, or of its first command where the family
    has none."""
    for path in COOKBOOKS:
        page = read_cookbook(path)
        base = next((launch for launch in page.launches if launch.section == "Full fine-tune"), page.launches[0])
        for flags in page.layouts:
            with subtests.test(f"{path.stem}: {flags}"):
                nproc, added = _process_count(shlex.split(flags))
                launch = base._replace(nproc=nproc or base.nproc)
                overrides = {item.partition("=")[0]: item for item in (*base.overrides, *added)}
                _check(page, launch, tuple(overrides.values()), tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
