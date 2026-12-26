#!/usr/bin/env python
"""Every shipped ``examples/`` YAML must be runnable: its parallelism shape at the declared launch width, rollout
timeouts against the documented watchdog, the allocator setting, and against the model's cached config the
export, context-window and shape contracts. Checks run through the production seam."""

import ast
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from datasets import Dataset
from transformers import Trainer
from transformers.trainer_pt_utils import BatchRebalanceSampler

from halo.cli import training_methods
from halo.configs.parallelism_arguments import ParallelismArguments, parallelism_config_from_args
from halo.data.collators.collator_rules import evaluation_batch_size, reject_context_parallel_packing
from halo.distributed.expert_parallel.deepep.capacity import (
    ep_dispatch_capacity,
    reject_oversized_dispatch,
)
from halo.distributed.expert_parallel.families.roster import ep_layer_classes_for_config
from halo.environments.rollout_config import resolve_reasoning_end_ids
from halo.model_loading.parallel.load_rules import reject_unsupported_model
from halo.model_loading.parallel.peft_setup import split_expert_lora_targets
from halo.model_loading.tokenizer_setup import (
    load_processing_class,
    resolve_tokenizer,
    resolve_tokenizer_subfolder_kwargs,
)
from halo.models.attention.gpt_oss_sinks import SinksPolicy, uses_gpt_oss_sinks
from halo.models.attention.selection import (
    flash_kernel,
    is_flash_attn_implementation,
    select_supported_attn_implementation,
)
from halo.models.introspection.config_access import text_config
from halo.models.introspection.context_window import bounded_row_length, is_bounded_length
from halo.models.moe.balancing import BIAS_UPDATE_MODES
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.family_specs import wraps_experts
from halo.trainers.construction.training_args_overrides import uses_evaluation
from halo.trainers.loop.dataloaders import uses_dp_sharded_loader
from halo.trainers.parallelism.pipeline_rules import reject_unsupported_pp_training_args
from halo.trainers.sft_rules import reject_unsupported_mtp_options, reject_unsupported_sft_data_options
from tests.common.hub_seed import is_hub_repo
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint, word_level_tokenizer
from tests.common.tokenizers import load_cached_config, load_cached_tokenizer, try_cached_config
from tests.cpu.config.test_examples_parse import (
    _EXAMPLES,
    ENV_GRPO_EXAMPLES,
    ENV_GRPO_SCRIPT,
    EXAMPLES_ROOT,
    TRAINING_ROOT,
    _bf16_capable,  # noqa: F401 — autouse fixture, imported so both modules validate as a training host does
    _script_module,
    parsed_field,
    parser_for,
    script_for,
    uses_expert_parallelism,
)

# The repository's standard node, assumed for a config whose comments state no launch width. Every
# rank-math rule (NVLink domain, EP group count, DP width) is relative to it.
DEFAULT_GPUS_PER_NODE = 8

# torchrun --nproc_per_node, or halo launch --nproc.
_NPROC = re.compile(r"--nproc(?:[-_]per[-_]node)?[= ](\d+)")
_NNODES = re.compile(r"--nnodes[= ](\d+)")
_VISIBLE_DEVICES = re.compile(r"CUDA_VISIBLE_DEVICES=([\d,]+)")
_ACCELERATE_CONFIG = re.compile(r"--config_file\s+(\S+)")
_NCCL_MINUTES = re.compile(r"DIST_NCCL_TIMEOUT_MINUTES=(\d+)")
_EXPANDABLE_SEGMENTS = re.compile(r"PYTORCH_(?:CUDA_)?ALLOC_CONF=\S*expandable_segments:True")
# The setting as the launcher's env prefix (other assignments may sit between them); placed after the
# launcher it would be an argument, and the run would not see it.
_EXPANDABLE_SEGMENTS_PREFIX = re.compile(
    r"PYTORCH_(?:CUDA_)?ALLOC_CONF=\S*expandable_segments:True\s+(?:\w+=\S*\s+)*(?:python|torchrun|accelerate|halo)\s"
)
_HALO_LAUNCH = re.compile(r"\bhalo launch\s")
# A halo launch names its method, resolved through the CLI's own index, and its width as -n / --nproc.
_HALO_METHOD = re.compile(r"\bhalo launch\s+(\S+)")
_HALO_NPROC = re.compile(r"\s(?:-n|--nproc)[= ](\d+)")
_COMMENT_CONTINUATION = re.compile(r"\\\n\s*#\s*")
_EXPORT_LINE = re.compile(r"\s*#\s*export\s")
_ALLOCATOR_DOC = "agent-docs/optimization/throughput-benchmarks.md#allocator-expandable-segments"
# The methods whose dense runs the allocator setting was measured on (_ALLOCATOR_DOC).
_EXPANDABLE_SEGMENTS_SCRIPTS = frozenset({"sft.py", "preference/dpo.py", "preference/smpo.py"})


def example_id(config: Path) -> str:
    """The example's path under examples/, so a failure names the file to open."""
    return config.relative_to(EXAMPLES_ROOT).as_posix()


_ID = {"ids": example_id}
_MTP_EXAMPLES = [
    config for config in _EXAMPLES if "mtp_loss_weight" in (yaml.safe_load(config.read_text(encoding="utf-8")) or {})
]


@pytest.fixture(autouse=True)
def _hub_offline(monkeypatch):
    """No network from this tier: offline turns a cache miss into an immediate error the caller skips on."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def raw_config(config: Path) -> dict:
    return yaml.safe_load(config.read_text(encoding="utf-8")) or {}


def comment_block(config: Path) -> str:
    return "\n".join(line for line in config.read_text(encoding="utf-8").splitlines() if line.lstrip().startswith("#"))


def launch_commands(config: Path) -> list[str]:
    """Comment lines naming an entry script or ``halo launch``, line continuations folded in. Keyed on the script,
    so prose naming ``torchrun`` is no command."""
    folded = _COMMENT_CONTINUATION.sub(" ", comment_block(config))
    return [line for line in folded.splitlines() if "scripts/training/" in line or _HALO_LAUNCH.search(line)]


_ROLLOUT_EXAMPLES = [config for config in _EXAMPLES if "episode_timeout" in raw_config(config)]

# Their launch comments are the only place the server-side half of the contract is written down, so it is checked as
# part of the file.
_WEIGHT_SYNC_EXAMPLES = [config for config in _EXAMPLES if script_for(config) in ("grpo/online.py", ENV_GRPO_SCRIPT)]
_BATCH_REBALANCE_EXAMPLES = [
    config for config in _EXAMPLES if raw_config(config).get("train_sampling_strategy") == "batch_rebalance"
]

# The tiny family each host-local placeholder checkpoint holds. Where the placeholder is absent, a check reading only
# the processing class runs on that family's tiny checkpoint with an offline tokenizer; a release shipping a processor
# has no such stand-in.
_PLACEHOLDER_FAMILIES = {"/mnt/models/DeepSeek-V4-Flash-BF16": "deepseek_v4"}


def launch_topology(config: Path) -> tuple[int, int]:
    """``(world_size, gpus_per_node)`` the launch comment declares, falling back to a single standard node.
    ``ep_size=4`` is one legal group under ``--nproc_per_node=4`` and two racy ones on a full node, so the width
    decides."""
    comments = comment_block(config)
    gpus_per_node = int(match.group(1)) if (match := _NPROC.search(comments)) else DEFAULT_GPUS_PER_NODE
    nodes = int(match.group(1)) if (match := _NNODES.search(comments)) else 1
    return gpus_per_node * nodes, gpus_per_node


def declared_nccl_timeout_minutes(config: Path) -> str | None:
    """``DIST_NCCL_TIMEOUT_MINUTES`` as the example's own instructions set it, if they do."""
    match = _NCCL_MINUTES.search(config.read_text(encoding="utf-8"))
    return match.group(1) if match else None


def script_call_kwargs(script: str, func: str, names: tuple[str, ...]) -> dict:
    """Constant keyword arguments the entry script passes to ``func``, read from its call so a hand-kept table
    cannot go stale."""
    tree = ast.parse((TRAINING_ROOT / script).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == func:
            return {
                keyword.arg: keyword.value.value
                for keyword in node.keywords
                if keyword.arg in names and isinstance(keyword.value, ast.Constant)
            }
    return {}


def script_trainer_classes(script: str) -> tuple[type, ...]:
    """Every trainer class the entry script can hand ``init_training_script``: the classes named in ``trainer_cls=``
    or in the assignment it reads."""
    module = _script_module(script)
    tree = ast.parse((TRAINING_ROOT / script).read_text(encoding="utf-8"))
    call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "init_training_script"
    )
    value = next(keyword.value for keyword in call.keywords if keyword.arg == "trainer_cls")
    if isinstance(value, ast.Name) and not hasattr(module, value.id):
        value = next(
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == value.id for target in node.targets)
        )
    classes = tuple(
        getattr(module, node.id)
        for node in ast.walk(value)
        if isinstance(node, ast.Name) and isinstance(getattr(module, node.id, None), type)
    )
    assert classes, f"{script}: no trainer class resolved from its init_training_script(trainer_cls=...)"
    return classes


def training_arguments(parsed: tuple):
    return next(obj for obj in parsed if hasattr(obj, "per_device_train_batch_size"))


def build_parallelism_config_at(script: str, parsed: tuple, *, world_size: int, gpus_per_node: int):
    """The ``ParallelismConfig`` ``script`` builds from ``parsed`` on that topology, through
    ``parallelism_config_from_args``, its training arguments declaring the token budget. The world-size seams are the
    three ``halo.runtime.ranks`` readers, since a CPU tier has no launcher."""
    dist_args = next(obj for obj in parsed if type(obj).__name__ == "ParallelismArguments")
    model_config = next(obj for obj in parsed if type(obj).__name__ == "ModelArguments")
    flags = script_call_kwargs(script, "init_training_script", ("supports_init_from_scratch",))
    # Where the model's config is unreachable, the expert-LoRA rejections go unchecked, like the model-dependent cases
    # below.
    expert_lora = (
        split_expert_lora_targets(model_config)
        if try_cached_config(model_config.model_name_or_path, trust_remote_code=True) is not None
        else None
    )
    with pytest.MonkeyPatch.context() as patcher:
        for name, value in (
            ("get_global_world_size", world_size),
            ("get_local_world_size", gpus_per_node),
            ("get_global_rank", 0),
        ):
            patcher.setattr(f"halo.distributed.parallelism_config.{name}", lambda _value=value: _value)
        built = [
            parallelism_config_from_args(
                dist_args,
                trainer_cls=trainer_cls,
                training_config=training_arguments(parsed),
                expert_lora=expert_lora,
                **flags,
            )
            for trainer_cls in script_trainer_classes(script)
        ]
        return built[0]


def build_parallelism_config(config: Path, *, train_batch: int | None = None):
    """The example parsed, and the ``ParallelismConfig`` it builds on its declared topology. ``train_batch`` overrides
    the batch."""
    script = script_for(config)
    parsed = parser_for(script).parse_yaml_file(str(config))
    if train_batch is not None:
        training_arguments(parsed).per_device_train_batch_size = train_batch
    world_size, gpus_per_node = launch_topology(config)
    return parsed, build_parallelism_config_at(script, parsed, world_size=world_size, gpus_per_node=gpus_per_node)


def model_config_for(config: Path, parsed: tuple):
    """The example's model config from the local HF cache, or a skip when this host cannot resolve it."""
    return load_cached_config(parsed_field(parsed, "model_name_or_path"), trust_remote_code=True)


def processing_class_source(reference: str, stand_in_dir: Path) -> str:
    """Where the checkpoint ``reference`` loads its processing class from on this host: itself when it is a
    Hub id or a directory here, else the tiny stand-in :data:`_PLACEHOLDER_FAMILIES` names for it, written to
    ``stand_in_dir``."""
    if is_hub_repo(reference) or Path(reference).exists():
        return reference
    family = _PLACEHOLDER_FAMILIES.get(reference)
    assert family is not None, (
        f"{reference} is a local checkpoint this host does not have. Name its tiny family in "
        f"_PLACEHOLDER_FAMILIES only if it holds no processor, since the stand-in is tokenizer-only; one that "
        f"holds a processor is checked only on a host that has it"
    )
    build_tiny_family_checkpoint(TINY_MOE_FAMILIES[family], str(stand_in_dir), word_level_tokenizer())
    return str(stand_in_dir)


def test_examples_declare_their_launch_width():
    """A multi-node example must state its launch line, or the topology assumed here is fiction."""
    undeclared = [
        config.relative_to(REPO_ROOT).as_posix()
        for config in _EXAMPLES
        if raw_config(config).get("ep_scope") == "global" and not _NPROC.search(config.read_text(encoding="utf-8"))
    ]
    assert not undeclared, (
        "these configs declare cross-domain EP but no --nproc_per_node/--nnodes launch line, so "
        "their rank math cannot be checked:\n  " + "\n  ".join(undeclared)
    )


def test_an_expandable_segments_example_exists():
    """The EP refusal below reads launch commands through this pattern; one that matches none would refuse nothing."""
    assert any(_EXPANDABLE_SEGMENTS.search(line) for config in _EXAMPLES for line in launch_commands(config)), (
        "no example's launch command sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, so the pattern has "
        "drifted from the spelling the dense examples use"
    )


def test_example_allocator_setting_follows_expert_parallelism(subtests):
    """On dense runs the setting lowers peak reserved memory at unchanged throughput; under EP it costs throughput.
    Other methods and a MoE run without EP are unmeasured, so neither rule binds them. Measurements:
    ``_ALLOCATOR_DOC``."""
    for config in _EXAMPLES:
        with subtests.test(example_id(config)):
            commands = launch_commands(config)
            if uses_expert_parallelism(raw_config(config)):
                exports = [line for line in comment_block(config).splitlines() if _EXPORT_LINE.match(line)]
                assert not any(_EXPANDABLE_SEGMENTS.search(line) for line in commands + exports), (
                    "this EP example launches with expandable_segments, which costs throughput under EP "
                    f"({_ALLOCATOR_DOC}); drop it"
                )
                continue
            script = script_for(config)
            if script not in _EXPANDABLE_SEGMENTS_SCRIPTS:
                continue
            parsed = parser_for(script).parse_yaml_file(str(config))
            if has_routed_experts(model_config_for(config, parsed)):
                continue
            bare = [line for line in commands if not _EXPANDABLE_SEGMENTS_PREFIX.search(line)]
            assert commands and not bare, (
                "this dense example's launch commands must start with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                f"in front of the launcher ({_ALLOCATOR_DOC}); without it: {bare or 'no launch command found'}"
            )


def test_example_parallelism_shape_is_accepted(subtests):
    """A racy single-domain multi-group EP topology, an unlisted axis combination or an unsupported CP/PP request
    would otherwise burn a booked host at step 0."""
    for config in _EXAMPLES:
        with subtests.test(example_id(config)):
            build_parallelism_config(config)


def test_example_thinking_budget_has_a_server_side_parser(subtests):
    """A turn's reasoning cap (``rollout_max_thinking_tokens``, or on vLLM the turn less its
    ``rollout_max_answer_tokens``) rides on vLLM's ``thinking_token_budget``, which needs a reasoning parser loaded,
    so the launch instructions must name its flag. Without it every episode errors with a 400 and nothing raises at
    config time."""
    for config in _EXAMPLES:
        with subtests.test(example_id(config)):
            raw = raw_config(config)
            answer_room_cap = (
                raw.get("rollout_max_answer_tokens") is not None and raw.get("rollout_backend") != "sglang"
            )
            if raw.get("rollout_max_thinking_tokens") is None and not answer_room_cap:
                continue
            assert "--reasoning-parser" in comment_block(config), (
                "this config sends a thinking budget but its launch instructions name no --reasoning-parser; "
                "vLLM refuses thinking_token_budget with a 400 on every rollout without one"
            )


def test_vllm_example_names_a_reasoning_close_its_tokenizer_writes(subtests):
    """A marker the tokenizer does not write (``</think>`` on Gemma 4, gpt-oss or Inkling 2) refuses a capped run at
    trainer construction, after every rank has loaded the model. SGLang enforces no budget, so forces no close to
    find."""
    for config in ENV_GRPO_EXAMPLES:
        with subtests.test(example_id(config)):
            parsed = parser_for(script_for(config)).parse_yaml_file(str(config))
            if parsed_field(parsed, "rollout_backend") == "sglang":
                continue
            tokenizer = load_cached_tokenizer(
                parsed_field(parsed, "model_name_or_path"),
                trust_remote_code=True,
                **resolve_tokenizer_subfolder_kwargs(parsed_field(parsed, "tokenizer_subfolder")),
            )
            resolve_reasoning_end_ids(tokenizer, parsed_field(parsed, "rollout_reasoning_end_token"))


_REASONING_PARSER = re.compile(r"--reasoning-parser[= ]([\w-]+)")
# What each vLLM reasoning parser forces when a thinking budget runs out, read off the vLLM images: the parser's
# reasoning_end_str, or for the toolkit's openai_gptoss plugin its reasoning_forced_end_str. None where the parser
# names neither: vLLM then refuses a request that carries a thinking budget, so no close is ever forced.
_FORCED_REASONING_CLOSES = {
    "qwen3": "</think>",
    "gemma4": "<channel|>",
    "inkling": "<|end_message|>",
    "muse_glimmer": None,
    "openai_gptoss": "<|end|><|start|>assistant<|channel|>final<|message|>",
}


def test_vllm_example_names_the_close_its_reasoning_parser_forces(subtests):
    """Reads no tokenizer, so it holds where the check above skips on an uncached model. A close the tokenizer writes
    but the parser does not force leaves every forced close in the loss with no error."""
    for config in ENV_GRPO_EXAMPLES:
        with subtests.test(example_id(config)):
            parsed = parser_for(script_for(config)).parse_yaml_file(str(config))
            names = set(_REASONING_PARSER.findall(comment_block(config)))
            if parsed_field(parsed, "rollout_backend") == "sglang" or not names:
                continue  # no budget binds: SGLang enforces none, and vLLM refuses one without a parser
            assert len(names) == 1, f"the launch instructions name several reasoning parsers: {sorted(names)}"
            (name,) = names
            assert name in _FORCED_REASONING_CLOSES, (
                f"no forced close is known for --reasoning-parser {name}: read the parser's reasoning_end_str in the "
                "vLLM image and add it to _FORCED_REASONING_CLOSES"
            )
            forced = _FORCED_REASONING_CLOSES[name]
            if forced is None:
                caps = [
                    knob
                    for knob in ("rollout_max_thinking_tokens", "rollout_max_answer_tokens")
                    if parsed_field(parsed, knob) is not None
                ]
                assert not caps, (
                    f"--reasoning-parser {name} names no end string, so vLLM refuses the thinking budget {caps} "
                    "sends on every rollout: unset it"
                )
                continue
            assert parsed_field(parsed, "rollout_reasoning_end_token") == forced, (
                f"--reasoning-parser {name} forces {forced!r} at a thinking cap: set rollout_reasoning_end_token to it"
            )


# Run-wide spellings of what each level's effort profile carries (``reasoning_budget``, ``reasoning_price``).
_RETIRED_REASONING_KNOBS = {
    "reasoning_price": {"low": 0.008, "medium": 0.006, "high": 0.004},
    "reasoning_price_past_budget": True,
}


@pytest.mark.parametrize("knob", sorted(_RETIRED_REASONING_KNOBS))
def test_a_run_wide_reasoning_price_knob_is_refused_at_parse(knob, tmp_path):
    """The per-level price and budget live in ``environment_kwargs.reasoning_effort_profiles``; no run-wide
    spelling is migrated, so a recipe still carrying one fails at parse instead of training unpriced."""
    recipe = next(config for config in ENV_GRPO_EXAMPLES if "code-contests" in config.name)
    parser = parser_for(script_for(recipe))
    parser.parse_yaml_file(str(recipe))
    stale = tmp_path / recipe.name
    stale.write_text(f"{recipe.read_text(encoding='utf-8')}\n{knob}: {json.dumps(_RETIRED_REASONING_KNOBS[knob])}\n")
    with pytest.raises(ValueError, match=rf"\['{knob}'\]"):
        parser.parse_yaml_file(str(stale))


def test_a_weight_sync_example_exists():
    assert _WEIGHT_SYNC_EXAMPLES and ENV_GRPO_EXAMPLES, "no shipped example drives a rollout engine"


def test_sampled_token_example_names_the_server_flag(subtests):
    """A server that returns no ids is no error: every turn re-tokenizes a chat-template re-render, and the vLLM
    importance-sampling correction goes silently with it. Read through the parser, since the file usually leaves
    the knob at its default. Only vLLM takes a flag."""
    for config in ENV_GRPO_EXAMPLES:
        with subtests.test(example_id(config)):
            parsed = parser_for(script_for(config)).parse_yaml_file(str(config))
            if (
                not parsed_field(parsed, "train_on_sampled_tokens")
                or parsed_field(parsed, "rollout_backend") == "sglang"
            ):
                continue
            assert "--return-tokens-as-token-ids" in comment_block(config), (
                "this config trains on the engine's sampled tokens but its launch instructions name no "
                "--return-tokens-as-token-ids; without it every turn silently falls back to a re-tokenized "
                "re-render and the IS correction is disabled"
            )


def test_custom_chat_template_example_hands_it_to_the_server(subtests):
    """The rollout prompt renders server-side, so a template forced on the trainer alone diverges in the context the
    policy is sampled under: the gpt-oss built-in serves every tool-carrying turn quoted-and-escaped, and nothing
    raises."""
    for config in _WEIGHT_SYNC_EXAMPLES:
        with subtests.test(example_id(config)):
            if not raw_config(config).get("chat_template"):
                continue
            comments = comment_block(config)
            assert "--chat-template" in comments or "CHAT_TEMPLATE" in comments, (
                "this config forces its own chat template on the trainer but its launch instructions never "
                "pass the same file to the server, which then serves the checkpoint's built-in template"
            )
            # The container's working directory holds no templates, so a relative path raises at start and compose loops it.
            assert not re.search(r"(CHAT_TEMPLATE=|--chat-template[ =])jinja-templates/", comments), (
                "the launch header names a path relative to the repo, which the server's container cannot see: use "
                "/jinja-templates/..., which both compose files mount"
            )


def test_moe_weight_sync_example_names_the_triton_moe_backend(subtests):
    """An auto-selected backend holds the experts in a repacked layout while the push writes the bf16 unpacked one.
    The engine accepts the update and the served policy stops being the trained one."""
    for config in _WEIGHT_SYNC_EXAMPLES:
        with subtests.test(example_id(config)):
            parsed = parser_for(script_for(config)).parse_yaml_file(str(config))
            layer_classes = ep_layer_classes_for_config(model_config_for(config, parsed))
            if not layer_classes:
                continue
            # Only the environmental script declares the field.
            adapter_sync = any(getattr(config_object, "rollout_adapter_sync", False) for config_object in parsed)
            if adapter_sync and any(cls.FAMILY.weight_sync_refusal for cls in layer_classes):
                continue  # a base no push carries: the engine's experts are only read
            comments = comment_block(config)
            assert "--moe-backend triton" in comments or "--moe-runner-backend triton" in comments, (
                "this config syncs weights into an engine serving a MoE model but its launch instructions "
                "name no triton MoE backend; the auto-selected ones repack the expert weights and every "
                "update after the first lands corrupted"
            )


def test_moe_example_declares_the_reentrant_checkpointing_it_runs(subtests):
    """CP's and EP's collectives do not survive non-reentrant recompute and a MoE routes in its recompute, so the
    mixin forces ``use_reentrant: True``; a config saying ``false`` contradicts what runs. Pipeline parallelism
    is the opposite rule and is excluded."""
    for config in _EXAMPLES:
        with subtests.test(example_id(config)):
            raw = raw_config(config)
            if (raw.get("pipeline_parallel_size") or 1) > 1:
                continue
            parsed = parser_for(script_for(config)).parse_yaml_file(str(config))
            model_config = try_cached_config(parsed_field(parsed, "model_name_or_path"), trust_remote_code=True)
            if not uses_expert_parallelism(raw) and not has_routed_experts(model_config):
                continue
            declared = (raw.get("gradient_checkpointing_kwargs") or {}).get("use_reentrant")
            assert declared is not False, (
                "a MoE force-promotes use_reentrant to True (halo/trainers/distributed_trainer.py), so this config's "
                "use_reentrant: false is silently overridden — write true, or drop the kwarg"
            )


def test_example_launch_lines_fit_the_config(subtests):
    """The header is the run's only launch instruction, so each line names this config's script, under a launcher and
    at a width its axes take. Accelerate's FSDP2 wrap cannot flatten a 4-bit base."""
    for config in _EXAMPLES:
        with subtests.test(example_id(config)):
            raw = raw_config(config)
            commands = launch_commands(config)
            assert commands, "no comment line launches this config"
            for line in commands:
                if method := _HALO_METHOD.search(line):
                    script = training_methods().get(method[1])
                    assert script is not None, f"halo launch names no training method: {line}"
                    assert script == REPO_ROOT / "scripts/training" / script_for(config), (
                        f"launches another script: {line}"
                    )
                    nproc = _HALO_NPROC.search(line)
                else:
                    assert f"scripts/training/{script_for(config)}" in line, f"names another entry script: {line}"
                    nproc = _NPROC.search(line)
                if uses_expert_parallelism(raw):
                    assert nproc, f"expert parallelism needs a multi-process width: {line}"
                devices = _VISIBLE_DEVICES.search(line)
                if devices and nproc:
                    assert len(devices[1].split(",")) == int(nproc[1]), (
                        f"exposes another GPU count than it launches: {line}"
                    )
                if accelerate_config := _ACCELERATE_CONFIG.search(line):
                    distributed_type = yaml.safe_load((REPO_ROOT / accelerate_config[1]).read_text())[
                        "distributed_type"
                    ]
                    assert not (raw.get("load_in_4bit") and distributed_type == "FSDP"), line


def eval_forward_rows(parsed: tuple, parallelism, trainer_cls: type) -> int:
    """Rows one evaluation forward presents to a rank: the eval batch of ``trainer_cls``'s rows, one microbatch's under
    pipeline parallelism."""
    training = training_arguments(parsed)
    rows = trainer_cls.FORWARD_ROWS_PER_EXAMPLE * evaluation_batch_size(training)
    if parallelism.pp_size > 1:
        rows /= parallelism.pp_microbatch_count(training.gradient_accumulation_steps)
    return math.ceil(rows)


def test_example_eval_batch_fits_the_dispatch_budget(subtests):
    """The load gate sizes a forward off the training batch, and an evaluation forward dispatches under the same
    Gin ceiling across NVLink domains. An eval batch past it fails at the first eval."""
    for config in _EXAMPLES:
        with subtests.test(example_id(config)):
            parsed, parallelism = build_parallelism_config(config)
            row_length = bounded_row_length(*parsed)
            if parallelism.ep_size <= 1 or row_length is None:
                pytest.skip("no expert dispatch, or a run that declares no row length")
            for trainer_cls in script_trainer_classes(script_for(config)):
                tokens = eval_forward_rows(parsed, parallelism, trainer_cls) * row_length
                reject_oversized_dispatch(ep_dispatch_capacity(tokens), spans_domains=parallelism.requires_rdma)


def test_a_train_batch_past_the_dispatch_budget_is_refused():
    """Against the load gate the shape checks reach: without a declared budget it would pass any batch."""
    config = EXAMPLES_ROOT / "sft/inkling/inkling-small-multinode-ep16.yaml"
    parsed, parallelism = build_parallelism_config(config, train_batch=4)
    assert parallelism.requires_rdma, "precondition: the group spans NVLink domains"
    with pytest.raises(ValueError, match="proxy-GIN ceiling"):
        reject_unsupported_model(
            parallelism, model_config_for(config, parsed), sinks_policy=SinksPolicy.NEUTRALIZED, wraps_experts=True
        )


def test_a_node_local_train_batch_has_no_dispatch_ceiling():
    """The same oversized batch within one NVLink domain is dispatchable."""
    config = EXAMPLES_ROOT / "sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml"
    parsed, parallelism = build_parallelism_config(config, train_batch=64)
    assert not parallelism.requires_rdma
    reject_unsupported_model(
        parallelism, model_config_for(config, parsed), sinks_policy=SinksPolicy.NEUTRALIZED, wraps_experts=True
    )


def test_an_eval_batch_counts_one_microbatch_under_pipeline_parallelism():
    config = EXAMPLES_ROOT / "sft/gptoss/gptoss-20b-multinode-pp2-ep8.yaml"
    parsed, parallelism = build_parallelism_config(config)
    training = training_arguments(parsed)
    assert parallelism.pp_size == 2 and training.per_device_eval_batch_size == 8
    assert eval_forward_rows(parsed, parallelism, script_trainer_classes(script_for(config))[0]) == 1


def test_a_rollout_example_exists():
    assert _ROLLOUT_EXAMPLES, "no shipped example declares episode_timeout"


def test_rollout_timeouts_fit_the_documented_nccl_watchdog(subtests, monkeypatch):
    """``episode_timeout`` at or above the NCCL timeout is refused only at training start, after every rank loaded
    the model. An example raising it documents ``DIST_NCCL_TIMEOUT_MINUTES`` in its launch line."""
    for config in _ROLLOUT_EXAMPLES:
        with subtests.test(example_id(config)), monkeypatch.context() as patch:
            declared = declared_nccl_timeout_minutes(config)
            if declared is None:
                patch.delenv("DIST_NCCL_TIMEOUT_MINUTES", raising=False)
            else:
                patch.setenv("DIST_NCCL_TIMEOUT_MINUTES", declared)
            async_config = next(
                obj
                for obj in parser_for(script_for(config)).parse_yaml_file(str(config))
                if type(obj).__name__ == "AsyncRolloutConfig"
            )
            async_config.get_rollout_config()


def test_some_example_model_is_cached():
    """Guards the config-dependent cases below: all-skipped would look green while asserting nothing."""
    cached = [
        config
        for config in _EXAMPLES
        if try_cached_config(raw_config(config)["model_name_or_path"], trust_remote_code=True) is not None
    ]
    assert cached, (
        "no example's model is in the local HF cache, so every config-dependent check below skipped. "
        "Populate HF_HOME (configs only) before trusting this file's result."
    )


def test_example_balancing_mode_matches_the_family_export_contract(subtests):
    """Both directions raise at run start. The verdict is the family spec's ``balancing_slot``, off the checkpoint's
    own ``model_type``."""
    for config in _EXAMPLES:
        with subtests.test(example_id(config)):
            parsed = parser_for(script_for(config)).parse_yaml_file(str(config))
            mode = parsed_field(parsed, "moe_balancing")
            if mode not in BIAS_UPDATE_MODES:
                continue
            layer_classes = ep_layer_classes_for_config(model_config_for(config, parsed))
            transient = sorted(
                cls.__name__ for cls in layer_classes if cls.SUPPORTS_BIAS_BALANCING and not cls.FAMILY.balancing_slot
            )
            if mode == "bias_update":
                assert not transient, (
                    f"moe_balancing=bias_update trains a routing bias no export carries on {', '.join(transient)}: "
                    f"the served model would route on raw gate scores and flip near-tied top-k picks. Use "
                    f"moe_balancing=bias_update_transient to accept trainer-only balancing, or none."
                )
            else:
                assert transient, (
                    f"moe_balancing=bias_update_transient, but every EP layer here ({', '.join(c.__name__ for c in layer_classes)}) "
                    f"carries its bias in checkpoint-exported state — nothing is transient. Use moe_balancing=bias_update."
                )


def test_example_max_length_fits_the_model_context_window(subtests):
    """Above the model's position budget a sequence truncates or indexes past RoPE. The window is read off the text
    sub-config, where a composite config keeps it."""
    for config in _EXAMPLES:
        with subtests.test(example_id(config)):
            parsed = parser_for(script_for(config)).parse_yaml_file(str(config))
            declared = [
                (name, parsed_field(parsed, name))
                for name in ("max_length", "max_prompt_length", "max_completion_length")
                if any(hasattr(obj, name) for obj in parsed)
            ]
            if not any(is_bounded_length(value) for _, value in declared):
                continue
            decoder = text_config(model_config_for(config, parsed))
            window = next(
                (
                    int(getattr(decoder, attr))
                    for attr in ("max_position_embeddings", "max_seq_length", "n_positions")
                    if is_bounded_length(getattr(decoder, attr, None))
                ),
                None,
            )
            if window is None:
                pytest.skip("model config states no position budget; the tokenizer resolves it at load")
            for name, value in declared:
                if is_bounded_length(value):
                    assert value <= window, f"{name}={value} exceeds the model's context window ({window})"


def check_training_options(script: str, parsed: tuple, parallelism) -> None:
    """The refusals of a run's own options, raised before it reads the model."""
    arguments = training_arguments(parsed)
    if parallelism.is_pp_mode:
        reject_unsupported_pp_training_args(
            arguments,
            save_sharded_ep=parsed_field(parsed, "save_sharded_ep"),
            evaluates=uses_evaluation(arguments),
        )
    if script == "sft.py":
        reject_unsupported_sft_data_options(
            arguments, next(obj for obj in parsed if isinstance(obj, ParallelismArguments))
        )
        reject_context_parallel_packing(packing=arguments.packing, use_context_parallel=parallelism.is_cp_mode)


def test_example_training_options_are_accepted(subtests):
    for config in _EXAMPLES:
        with subtests.test(example_id(config)):
            parsed, parallelism = build_parallelism_config(config)
            check_training_options(script_for(config), parsed, parallelism)


def check_model_shape(parsed: tuple, parallelism, model_config) -> None:
    """The refusals a load raises for ``model_config`` under ``parallelism`` and the sink flags of ``parsed``."""
    reject_unsupported_model(
        parallelism,
        model_config,
        sinks_policy=SinksPolicy.from_flags(
            reset_sinks=parsed_field(parsed, "reset_sinks"), train_sinks=parsed_field(parsed, "train_sinks")
        ),
        wraps_experts=wraps_experts(model_config, ep_layers_requested=parallelism.needs_ep_layers),
    )


def test_example_parallelism_fits_the_model_shape(subtests):
    """Model-dependent, so the production path defers it to the load, after a multi-GPU job is booked and every rank
    has begun materializing weights."""
    for config in _EXAMPLES:
        with subtests.test(example_id(config)):
            parsed, parallelism = build_parallelism_config(config)
            check_model_shape(parsed, parallelism, model_config_for(config, parsed))


# Knobs the VLM data path refuses outright (sft_rules.reject_unsupported_vlm_sft_options, prepare_vlm_dataset).
_VLM_REFUSED_KNOBS = ("packing", "padding_free", "train_on_last_assistant_only", "interleaved_thinking")


def test_image_declaring_example_asks_for_nothing_the_vlm_path_refuses(subtests):
    """Modality follows the run (``is_vlm_run_across_ranks``), so a multimodal checkpoint on text-only rows may pack;
    an images column plus a knob the VLM path refuses cannot run."""
    image_examples = [config for config in _EXAMPLES if raw_config(config).get("images_field")]
    assert image_examples, "no example declares an image column"
    for config in image_examples:
        with subtests.test(example_id(config)):
            raw = raw_config(config)
            refused = [knob for knob in _VLM_REFUSED_KNOBS if raw.get(knob)]
            assert not refused, f"{refused} are refused on the VLM data path, which images_field selects"


def test_example_attention_carries_the_sinks_it_keeps_live(subtests):
    """``reset_sinks: false`` keeps the sinks in the softmax, and kernels exposing no sink argument silently drop
    them, shifting every log-prob against the served policy. The validator reads the kernel's signature, so a
    flash upgrade moves this test with it."""
    for config in _EXAMPLES:
        with subtests.test(example_id(config)):
            parsed = parser_for(script_for(config)).parse_yaml_file(str(config))
            attn_implementation = parsed_field(parsed, "attn_implementation")
            if attn_implementation is None:
                continue  # unset: the resolver picks a sink-carrying candidate itself
            model_config = model_config_for(config, parsed)
            if not uses_gpt_oss_sinks(model_config):
                continue
            if is_flash_attn_implementation(attn_implementation):
                try:
                    flash_kernel(attn_implementation)
                except ImportError:
                    pytest.skip(f"{attn_implementation} is not built into this image (the recipe targets another GPU)")
            select_supported_attn_implementation(
                model_config,
                attn_implementation,
                SinksPolicy.from_flags(reset_sinks=parsed_field(parsed, "reset_sinks")),
            )


def test_weight_sync_example_keeps_a_pushable_sink_parameter(subtests):
    """The flash_attention_2 reset assigns ``sinks = None`` and the sync ships ``named_parameters`` only, so the
    engine keeps the pretrained sinks against a sink-free trainer, permanently off-policy.
    ``reject_unsyncable_model`` refuses that at construction."""
    for config in _WEIGHT_SYNC_EXAMPLES:
        with subtests.test(example_id(config)):
            parsed = parser_for(script_for(config)).parse_yaml_file(str(config))
            if parsed_field(parsed, "attn_implementation") != "flash_attention_2" or not parsed_field(
                parsed, "reset_sinks"
            ):
                continue
            assert not uses_gpt_oss_sinks(model_config_for(config, parsed)), (
                "weight-sync RL with the flash_attention_2 reset_sinks reset removes the sinks parameter, so "
                "the sync never pushes it and the generator stays on the pretrained sinks. Set reset_sinks: "
                "false with a sink-carrying implementation (flash_attention_4 on Blackwell; eager or "
                "flex_attention on Hopper)."
            )


def test_each_mtp_scope_a_recipe_ships_is_on_a_family_with_a_head():
    scopes = {raw_config(config).get("mtp_train_scope", "joint") for config in _MTP_EXAMPLES}
    assert scopes == {"joint", "head_only"}


def test_mtp_example_meets_what_a_head_requires(subtests):
    """Through the entry script's own gate, on the checkpoint's config."""
    for config in _MTP_EXAMPLES:
        with subtests.test(example_id(config)):
            args, sft_config, model_config, dist_args = parser_for(script_for(config)).parse_yaml_file(str(config))
            checkpoint = load_cached_config(model_config.model_name_or_path)
            reject_unsupported_mtp_options(args, sft_config, model_config, dist_args, checkpoint)
            assert args.gates_mtp_acceptance == (args.mtp_train_scope == "head_only")


def test_the_gate_on_mtp_examples_is_live():
    config = next(config for config in _MTP_EXAMPLES if raw_config(config).get("mtp_train_scope") == "head_only")
    args, sft_config, model_config, dist_args = parser_for(script_for(config)).parse_yaml_file(str(config))
    sft_config.gradient_checkpointing = True
    with pytest.raises(ValueError, match="gradient_checkpointing off"):
        reject_unsupported_mtp_options(args, sft_config, model_config, dist_args, None)


def test_a_batch_rebalance_example_exists():
    assert _BATCH_REBALANCE_EXAMPLES, "no shipped example sets train_sampling_strategy: batch_rebalance"


def test_batch_rebalance_example_keeps_the_base_loader(subtests):
    """HF's rebalance sampler shards over every process, so the toolkit refuses it on its DP-sharded loader
    (TP/CP/ETP/PP), after every rank has loaded the model."""
    for config in _BATCH_REBALANCE_EXAMPLES:
        with subtests.test(example_id(config)):
            _, parallelism = build_parallelism_config(config)
            assert not uses_dp_sharded_loader(parallelism, dataset_presharded=False), (
                "this config asks for batch_rebalance on a shape that shards batches over data-parallel replicas, "
                "where the trainer refuses it; drop the line or run pure EP / DDP"
            )


@pytest.mark.parametrize("config", _BATCH_REBALANCE_EXAMPLES, **_ID)
def test_batch_rebalance_example_reads_lengths_its_rows_carry(config, tmp_path):
    """HF builds the sampler from ``processing_class.model_input_names[0]``; a multimodal processor lists an image
    or audio input first, which a text row lacks, so the sampler raises at loader build."""
    parsed = parser_for(script_for(config)).parse_yaml_file(str(config))
    checkpoint = processing_class_source(parsed_field(parsed, "model_name_or_path"), tmp_path)
    load_cached_config(checkpoint, trust_remote_code=True)  # skips a Hub checkpoint not cached here
    processing_class = load_processing_class(
        checkpoint, trust_remote_code=bool(parsed_field(parsed, "trust_remote_code"))
    )
    tokenizer = resolve_tokenizer(processing_class)
    rows = Dataset.from_list([dict(tokenizer(text)) for text in ("a short row", "a row that runs a little longer")])
    args = SimpleNamespace(
        train_sampling_strategy="batch_rebalance",
        length_column_name="length",
        world_size=1,
        process_index=0,
        gradient_accumulation_steps=1,
        train_batch_size=1,
        dataloader_drop_last=False,
    )
    host = SimpleNamespace(args=args, processing_class=processing_class, train_dataset=rows)
    assert isinstance(Trainer._get_train_sampler(host), BatchRebalanceSampler)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
