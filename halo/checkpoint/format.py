"""Every on-disk checkpoint name two modules share. One spelling per artifact, since a typo degrades silently (a
weightless checkpoint, an LR schedule re-warming from step 0, an orphaned shard)."""

from __future__ import annotations

import re
from fnmatch import fnmatch

from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from transformers.utils import IMAGE_PROCESSOR_NAME, PROCESSOR_NAME, VIDEO_PROCESSOR_NAME

from halo.checkpoint.atomic import WITHHELD_FILE_SUFFIX

# Shared by every save path and the arg default.
DEFAULT_MAX_SHARD_SIZE = "5GB"

SAFETENSORS_INDEX_FILE = "model.safetensors.index.json"
# Without this stamp readers do not resolve torch tensors.
SAFETENSORS_METADATA = {"format": "pt"}
# The index ``metadata.format`` stamp of a per-rank EP save, and the key infix of one rank's expert slice.
EP_SHARDED_FORMAT = "ep_sharded"
EP_SHARD_KEY_INFIX = ".shard_"
EP_SHARD_KEY_RE = re.compile(rf"(.+)\{EP_SHARD_KEY_INFIX}(\d+)$")
# HF's shard filename pattern; the rest derive from it so a writer and a sweep cannot disagree.
SAFETENSORS_SHARD_PATTERN = "model{suffix}.safetensors"
SAFETENSORS_WEIGHTS_FILE = SAFETENSORS_SHARD_PATTERN.format(suffix="")
SAFETENSORS_FAMILY_GLOB = SAFETENSORS_SHARD_PATTERN.format(suffix="*")
_NUMBERED_SHARD_FILE_RE = re.compile(
    "^" + re.escape(SAFETENSORS_SHARD_PATTERN).replace(re.escape("{suffix}"), r"-\d+-of-\d+") + "$"
)
# A renaming writer's in-flight parts: outside HF's final pattern, inside the sweep's glob.
STREAM_PART_PREFIX = "model-streaming"
# A striped gathered save gives each writer its own prefix, so the writers share one directory without coordinating.
_STRIPE_WRITER_PART = "model-writer{}"
# Each stage picks its own part prefix without coordinating, since a global k-of-n is not derivable locally once a
# stage emits a variable number of parts.
PP_WRAPPER_PART_PREFIX = "model-wrapper"
# Matcher groups: stage, stage count.
_PP_STAGE_PART = "model-pp{}-of-{}"
PP_STAGE_PART_RE = re.compile(_PP_STAGE_PART.format(r"(\d+)", r"(\d+)"))
LEGACY_WEIGHTS_FILE = "pytorch_model.bin"
# In the layout cascade's order.
WHOLE_MODEL_WEIGHT_FILES = (SAFETENSORS_INDEX_FILE, SAFETENSORS_WEIGHTS_FILE, LEGACY_WEIGHTS_FILE)

# HF Trainer's own filenames, spelled here because ``transformers.trainer`` is a ~1 s import.
TRAINER_STATE_FILE = "trainer_state.json"
# Where the base save's trainer_state.json waits until every other file of the checkpoint is on disk.
UNCOMMITTED_TRAINER_STATE_FILE = f".{TRAINER_STATE_FILE}{WITHHELD_FILE_SUFFIX}"
SCHEDULER_STATE_FILE = "scheduler.pt"
# The run's arguments, pickled beside the weights by the base Trainer save alone.
TRAINING_ARGS_FILE = "training_args.bin"
# HF Trainer's replicated optimizer state, which the sharded modes deliberately replace.
OPTIMIZER_STATE_FILES = ("optimizer.pt", "optimizer.bin")
# Written after every rank's optimizer shard, so its presence vouches for a complete shard set.
OPTIMIZER_META_FILE = "optimizer_meta.pt"
# The warm-restart remedies name the shards by this glob, so every filename derives from it.
OPTIMIZER_SHARD_GLOB = "optimizer_shard_*.pt"
ROUTER_BALANCING_BIASES_FILE = "router_balancing_biases.pt"
# Per-layer, per-expert routed token slots over the run, beside each checkpoint (MoELoadMetricsBase).
MOE_EXPERT_TOKEN_COUNTS_FILE = "moe_expert_token_counts.json"
# The low-precision numerics a run trained under, beside every save of one (lowp_record.py).
LOWP_TRAINING_FILE = "lowp_training.json"
REFERENCE_LOGPS_FILE = "reference_logps.pt"
# NVIDIA ModelOpt's manifest, where an older export keeps the scheme its config.json does not declare.
HF_QUANT_CONFIG_FILE = "hf_quant_config.json"
# An output_dir entry the run keeps beside its checkpoints and never exports, like the Trainer's Hub push.
RUN_INTERNAL_PREFIX = "_"
# The gradient-checkpointing plan record a run keeps in its output_dir root, beside the final model.
RUN_PLAN_FILE = f"{RUN_INTERNAL_PREFIX}halo_run_plan.json"
REFERENCE_CACHE_DIR_NAME = f"{RUN_INTERNAL_PREFIX}reference_cache"
INCOMPLETE_CHECKPOINTS_DIR_NAME = f"{RUN_INTERNAL_PREFIX}incomplete_checkpoints"
# The step directories HF's own ``get_last_checkpoint`` recognizes, and no others.
CHECKPOINT_STEP_DIR_RE = re.compile(rf"^{PREFIX_CHECKPOINT_DIR}-(\d+)$")
PREFETCH_PENDING_PREFIX = "prefetch_pending"

# PEFT's adapter filenames, spelled here because ``peft`` is a multi-second import; weights in load-preference order.
ADAPTER_SAFETENSORS_FILE = "adapter_model.safetensors"
ADAPTER_BIN_FILE = "adapter_model.bin"
ADAPTER_CONFIG_FILE = "adapter_config.json"
ADAPTER_WEIGHT_NAMES = (ADAPTER_SAFETENSORS_FILE, ADAPTER_BIN_FILE)
# Where a merge keeps the adapter's config: in the root it would make a merged model read as an adapter.
MERGED_ADAPTER_CONFIG_DIR = "original_adapter_config"
# A sidecar, never adapter_config.json, so stock PEFT loads the adapter unchanged.
TRAINING_PROVENANCE_FILE = "training_provenance.json"
EXPORT_SIDECAR_FILES = (ROUTER_BALANCING_BIASES_FILE, TRAINING_PROVENANCE_FILE)
PROCESSOR_FILES = (PROCESSOR_NAME, IMAGE_PROCESSOR_NAME, VIDEO_PROCESSOR_NAME)
# A merged checkpoint's unmerged resume adapter lives in a subdirectory, since a root one would load on
# top of weights already holding its delta; the marker's presence alone is the resume verdict.
RESUME_ADAPTER_DIR = "resume_adapter"
RESUME_ADAPTER_MARKER_FILE = "resume_adapter.json"
# Each written last in its own half: the trainer state (either spelling), the optimizer meta, the resume marker.
CHECKPOINT_COMPLETION_MARKERS = (
    TRAINER_STATE_FILE,
    UNCOMMITTED_TRAINER_STATE_FILE,
    OPTIMIZER_META_FILE,
    RESUME_ADAPTER_MARKER_FILE,
)
# Resume state the aux copy drops by name when it drops the resume sidecars, for an artifact that is a new base (a
# merge, an adapter merge, a vocabulary patch). The low-precision record goes with it: it describes the run that trained
# the source's weights, which a merge's output is not, and its scope would stop that output's export.
UNSUFFIXED_RESUME_ENTRIES = (
    TRAINER_STATE_FILE,
    RESUME_ADAPTER_DIR,
    RESUME_ADAPTER_MARKER_FILE,
    MOE_EXPERT_TOKEN_COUNTS_FILE,
    LOWP_TRAINING_FILE,
)

# Never carried over by the aux copy: a stray weight file would shadow the fresh safetensors.
WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin", ".pt")
# Skipped by the aux copy.
FOREIGN_EXPORT_SUFFIXES = (".pth", ".gguf", ".h5", ".msgpack", ".onnx", ".onnx_data", ".tflite", ".ot", ".mlmodel")
# Resume state exempt from the weight skip, by name and by prefix: losing one restarts the LR schedule,
# zeroes the router biases, re-draws every shuffle or skips a pending prefetch batch.
RESUME_SIDECAR_FILES = (SCHEDULER_STATE_FILE, ROUTER_BALANCING_BIASES_FILE, REFERENCE_LOGPS_FILE)
RESUME_SIDECAR_PREFIXES = ("rng_state", PREFETCH_PENDING_PREFIX)
# Vendor dumps of the same weights (gpt-oss ``original/``, ``metal/``); exact names, since
# ``original_adapter_config/`` must be kept.
WEIGHT_DUMP_DIRS = ("original", "consolidated", "metal")
# The dumps as Hub-download patterns: a checkpoint tool's fetch skips them as the aux copy does.
WEIGHT_DUMP_IGNORE_PATTERNS = tuple(f"{name}/*" for name in WEIGHT_DUMP_DIRS)

# sentence-transformers checkpoint files.
ST_MODULES_FILE = "modules.json"
ST_MODEL_SETTINGS_FILE = "config_sentence_transformers.json"
# The model-level settings the embedding trainer writes back and the parallel embedding loader carries over.
ST_CARRIED_MODEL_SETTINGS = ("prompts", "default_prompt_name", "similarity_fn_name")


def ep_shard_filename(rank: int, world_size: int) -> str:
    """One rank's slice of a per-rank EP save, suffixed, as a bare ``model.safetensors`` reads as a whole model."""
    return SAFETENSORS_SHARD_PATTERN.format(suffix=f"-{rank:05d}-of-{world_size:05d}")


def optimizer_shard_filename(rank: int) -> str:
    return OPTIMIZER_SHARD_GLOB.replace("*", f"{rank:05d}")


def prefetch_pending_filename(rank: int, world_size: int) -> str:
    """The world size in the name keeps a resume at another width from reading another layout's prompts."""
    return f"{PREFETCH_PENDING_PREFIX}-{rank:05d}-of-{world_size:05d}.pt"


def is_per_rank_resume_file(name: str) -> bool:
    """Whether ``name`` is one rank's own resume file: optimizer shard, RNG state or pending prefetch rounds."""
    return fnmatch(name, OPTIMIZER_SHARD_GLOB) or name.startswith(RESUME_SIDECAR_PREFIXES)


def is_numbered_shard_file(name: str) -> bool:
    """Whether ``name`` is a per-rank EP save slice (never a sibling adapter or a stale single file)."""
    return _NUMBERED_SHARD_FILE_RE.match(name) is not None


def hf_shard_filename(part: int, total_parts: int, *, indexed: bool = False) -> str:
    """HF's name for a part; the bare file only when alone and unindexed, as ``from_pretrained`` prefers it."""
    suffix = "" if total_parts == 1 and not indexed else f"-{part:05d}-of-{total_parts:05d}"
    return SAFETENSORS_SHARD_PATTERN.format(suffix=suffix)


def stream_part_filename(prefix: str, part_index: int) -> str:
    return f"{prefix}-{part_index:05d}.safetensors"


def stripe_writer_part_prefix(writer_index: int) -> str:
    return _STRIPE_WRITER_PART.format(f"{writer_index:05d}")


def pp_stage_part_prefix(pp_rank: int, pp_size: int) -> str:
    return _PP_STAGE_PART.format(f"{pp_rank:05d}", f"{pp_size:05d}")


def index_declares_ep_shards(index: dict) -> bool:
    """Whether a parsed index marks a per-rank EP save (a gathered or PP index carries no marker)."""
    meta = index.get("metadata", {}) or {}
    return meta.get("format") == EP_SHARDED_FORMAT


def ep_sharded_index_metadata(total_size: int, ep_size: int) -> dict:
    return {"total_size": total_size, "ep_size": ep_size, "format": EP_SHARDED_FORMAT}
