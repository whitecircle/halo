"""Tokenizer and processing-class setup: what a run pins on its tokenizer and reads back at save time."""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

from jinja2 import TemplateError
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
    PreTrainedTokenizerBase,
)
from transformers.utils import cached_file

from halo.model_loading.tokenizer_backend import resolve_tokenizer_backend
from halo.models.introspection.config_access import configs_declaring
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.family_specs import find_moe_family_spec_for_config
from halo.models.mtp.head import find_mtp_head
from halo.runtime.ranks import is_global_main_process

if TYPE_CHECKING:
    # Annotation only: the entry scripts' argument layer sits above this package.
    from halo.configs.script_arguments import CommonScriptArguments

logger = logging.getLogger(__name__)

# The tokenizer's own ``model_max_length``, served back at save time. A plain int, so the tokenizer stays picklable for
# the dataset-map fingerprint and the workers.
_PRISTINE_MODEL_MAX_LENGTH_ATTR = "_halo_pristine_model_max_length"

# Marks a chat template the run chose, which its processor then adopts; a checkpoint's template stays each one's.
_RUN_CHAT_TEMPLATE_ATTR = "_halo_run_chat_template"

# Marks the tokenizer of a run whose rows render through the processor holding it, with that processor's template.
_PROCESSOR_RENDERS_ROWS_ATTR = "_halo_processor_renders_rows"

# Marks a model grown past its checkpoint's rows; those rows exist in no base, so every adapter save carries them.
_GROWN_VOCABULARY_ATTR = "_halo_grown_vocabulary"

_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "tokenizer.model")


def _holds_no_tokenizer(processing_class, path: str, revision: str | None) -> bool:
    """transformers 5 builds a ``model_type``'s tokenizer class with no file behind it, a vocabulary of its special
    tokens alone."""
    tokenizer = resolve_tokenizer(processing_class)
    if not isinstance(tokenizer, PreTrainedTokenizerBase) or len(tokenizer) > len(set(tokenizer.all_special_tokens)):
        return False
    lookup = {"_raise_exceptions_for_missing_entries": False, "_raise_exceptions_for_connection_errors": False}
    return not any(cached_file(path, name, revision=revision, **lookup) for name in _TOKENIZER_FILES)


def resolve_tokenizer_subfolder_kwargs(subfolder: str | None) -> dict[str, object]:
    """The ``from_pretrained`` keywords that read the tokenizer from ``subfolder`` of a checkpoint; none when unset. A
    tokenizer subfolder holds no ``config.json``, which ``AutoTokenizer`` reads to pick a class: a local directory falls
    back to an empty config, but an offline Hub cache raises on the missing file first, so the empty config is passed."""
    if subfolder is None:
        return {}
    return {"subfolder": subfolder, "config": PretrainedConfig()}


def load_processing_class(path: str, *, trust_remote_code: bool = False, revision: str | None = None):
    """``AutoProcessor`` for multimodal, else ``AutoTokenizer``, else ``None`` when the directory holds no tokenizer;
    ``revision`` pins a Hub ``path``.
    Re-save utilities must persist this, as a tokenizer-only VLM save is unloadable; any other failure must propagate
    rather than ship a resized model beside the checkpoint's stale tokenizer."""
    try:
        try:
            processing_class = AutoProcessor.from_pretrained(
                path, trust_remote_code=trust_remote_code, revision=revision
            )
        except (OSError, ValueError) as e:
            # The two ways a repo reports no processor, the ordinary text-only path, hence info.
            if is_global_main_process():
                logger.info(f"No processor at {path} ({type(e).__name__}: {e}); falling back to the tokenizer.")
            processing_class = AutoTokenizer.from_pretrained(
                path, trust_remote_code=trust_remote_code, revision=revision
            )
    except (OSError, ValueError) as e:
        reason = f"{type(e).__name__}: {e}"
    else:
        if not _holds_no_tokenizer(processing_class, path, revision):
            return processing_class
        reason = "it holds no tokenizer file"
    if is_global_main_process():
        logger.warning(
            f"No processing class could be loaded from {path} ({reason}). Any checkpoint written from it carries no "
            f"tokenizer of its own."
        )
    return None


def resolve_tokenizer(processing_class):
    """Unwrap a VLM processor to its tokenizer; a plain tokenizer passes through."""
    return getattr(processing_class, "tokenizer", processing_class)


def resolve_peft_processing_class(adapter_processor, base_processor, *, text_only: bool):
    """The processing class a merged or converted PEFT checkpoint ships. ``text_only`` ships the run's tokenizer, else
    the base's; otherwise the base's full processor wins over an adapter with only a tokenizer, as a tokenizer-only
    save of a multimodal checkpoint is unloadable, and an adapter's own full processor is kept."""
    if text_only:
        chosen = adapter_processor or base_processor
        return None if chosen is None else resolve_tokenizer(chosen)
    base_is_full = base_processor is not None and not isinstance(base_processor, PreTrainedTokenizerBase)
    adapter_is_full = adapter_processor is not None and not isinstance(adapter_processor, PreTrainedTokenizerBase)
    if base_is_full and not adapter_is_full:
        return base_processor
    return adapter_processor or base_processor


def load_chat_template(chat_template: str | None) -> str | None:
    """A ``.jinja``/``.jinja2``/``.j2`` file's contents, or the string itself if it is no such path."""
    if chat_template is None:
        return None
    if chat_template.endswith((".jinja", ".jinja2", ".j2")):
        if not os.path.isfile(chat_template):
            raise FileNotFoundError(
                f"Chat template file not found: {chat_template}. "
                f"Make sure the file exists or provide the template string directly."
            )
        if is_global_main_process():
            logger.info(f"Loading chat template from file: {chat_template}")
        with open(chat_template, encoding="utf-8") as f:
            return f.read()
    if os.path.isfile(chat_template):
        raise ValueError(
            f"chat_template points at an existing file ({chat_template}) whose extension is not "
            f".jinja/.jinja2/.j2 — rename it or pass the template string directly."
        )

    return chat_template


def reject_dropped_chat_template(args: CommonScriptArguments, tokenizer: PreTrainedTokenizerBase) -> None:
    """Refuse a stated ``chat_template`` the run would not apply, keeping a different shipped one to train on and
    export. By value, as a frozen reference's second pass and a resume meet the template the first one set or saved."""
    chat_template = load_chat_template(args.chat_template)
    if chat_template is None or args.force_chat_template or tokenizer.chat_template in (None, chat_template):
        return
    raise ValueError(
        f"chat_template differs from the template {tokenizer.name_or_path or 'the checkpoint'} ships, which the run "
        f"would keep, train on and export. Set force_chat_template: true to use chat_template, or remove chat_template "
        f"to keep the shipped one."
    )


def _render_reasoning_effort_probe(processing_class, level: str | None, *, open_turn: bool) -> str | None:
    """The probe conversation closed by an assistant turn, or open on the generation prompt; ``None`` where the
    template raises."""
    conversation = [{"role": "user", "content": "q"}]
    if not open_turn:
        conversation.append({"role": "assistant", "content": "a"})
    try:
        return processing_class.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=open_turn,
            **({} if level is None else {"reasoning_effort": level}),
        )
    except (TemplateError, ValueError):  # a template refusing the level, or no template at all
        return None


def reject_unrendered_reasoning_effort(processing_class, reasoning_effort_field: str | None) -> None:
    """Refuse ``reasoning_effort_field`` under a chat template rendering a conversation alike at no level, ``none``,
    ``low``, ``medium`` and ``high``, both closed by an assistant turn and open on the generation prompt, which would
    drop every row's level from its render. A form raising at some level reads it; one raising at every level leaves
    the template to the row render."""
    if not reasoning_effort_field:
        return
    # A template may read the level in one form alone (Cohere Command A, only 'none' and only in its generation
    # prompt), and may refuse a level it does not take (Mistral 4 'low', Qwen3.8 'high').
    for open_turn in (False, True):
        renders = {
            _render_reasoning_effort_probe(processing_class, level, open_turn=open_turn)
            for level in (None, "none", "low", "medium", "high")
        }
        if len(renders) > 1 or None in renders:
            return
    tokenizer = resolve_tokenizer(processing_class)
    template = (
        "the run's chat_template"
        if getattr(tokenizer, _RUN_CHAT_TEMPLATE_ATTR, False)
        else f"the chat template {tokenizer.name_or_path or 'the checkpoint'} ships"
    )
    raise ValueError(
        f"reasoning_effort_field='{reasoning_effort_field}' hands each row's level to the chat template as "
        f"reasoning_effort, but {template} renders a conversation alike at no level, 'none', 'low', 'medium' and "
        f"'high', whether closed by an assistant turn or open on its generation prompt, so no row's level would reach "
        f"its render. Set chat_template to a template that states the level, the family's "
        f"jinja-templates/<family>/*-reasoning-effort.jinja file (with force_chat_template: true over a shipped "
        f"template), or drop reasoning_effort_field."
    )


def _record_token_id(level, field: str, token_id) -> None:
    """A level that lists several ids, ``token_id`` among them, keeps its list: GLM names the role markers that end a
    turn beside its eos, and a scalar there would end no span at them and export a model that stops at none."""
    listed = getattr(level, field, None)
    if not (isinstance(listed, (list, tuple)) and token_id in listed):
        setattr(level, field, token_id)


def record_special_token_id(config, field: str, token_id) -> list:
    """Record ``token_id`` on every level of ``config`` declaring ``field``, a level whose list holds it keeping the
    list; returns those levels."""
    levels = configs_declaring(config, field)
    for level in levels:
        _record_token_id(level, field, token_id)
    return levels


def sync_special_token_id(model: PreTrainedModel | None, field: str, token_id) -> None:
    """Record a special-token id on every config level declaring ``field`` and the generation config. Composite
    families need the per-level write: pooling keys on ``get_text_config().pad_token_id``, so a top-level-only write
    leaves the decoder's id unset (batch > 1 raises) or stale (pooling picks the wrong last token)."""
    if model is None:
        return
    recorded = record_special_token_id(model.config, field, token_id)
    if not recorded and is_global_main_process():
        logger.warning(
            f"{type(model.config).__name__} declares no '{field}' at either the top level or on its "
            f"text sub-config, so the tokenizer's id could not be recorded on the model config. Any "
            f"consumer reading it (sequence-classification pooling, packing terminators) sees None."
        )
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        _record_token_id(generation_config, field, token_id)


def reject_stale_eos_copies(model: PreTrainedModel | None, eos_token_id) -> None:
    """Refuse ``eos_token_id`` on a model holding a module that copied its config's eos id at build; the copy keeps the
    checkpoint's id while exports record the new one (Qwen3.8-Flash-Next's n-gram history restarts after its copy)."""
    if model is None:
        return
    stale = sorted(
        {
            type(module).__name__
            for module in model.modules()
            if getattr(module, "eos_token_id", eos_token_id) != eos_token_id
        }
    )
    if stale:
        raise ValueError(
            f"eos_token sets eos_token_id={eos_token_id}, but {stale} copied the checkpoint's eos id from the config "
            f"when the model was built and computes with that copy, which the run cannot change, while every export "
            f"records the new id: the served model would differ from the trained one. Leave eos_token unset (or "
            f"set it to the checkpoint's own eos token) and end turns through the chat template."
        )


def configure_run_tokenizer(
    args: CommonScriptArguments,
    model: PreTrainedModel | None,
    tokenizer: PreTrainedTokenizer,
    max_seq_len: int | None = None,
    *,
    embeddings_sharded: Callable[[PreTrainedModel], bool],
) -> PreTrainedTokenizer:
    """Apply args-driven token setup and return the tokenizer to use, resolved last through ``args.tokenizer_backend``,
    which callers must use in place of the one passed. ``embeddings_sharded`` says whether a vocabulary grow is
    impossible; a parameter, since this package stays sharding-agnostic."""
    if max_seq_len is not None:
        # Recorded once, as a run with a frozen reference calls this twice on one tokenizer.
        if not hasattr(tokenizer, _PRISTINE_MODEL_MAX_LENGTH_ATTR):
            setattr(tokenizer, _PRISTINE_MODEL_MAX_LENGTH_ATTR, tokenizer.model_max_length)
        tokenizer.model_max_length = max_seq_len
    # Before the special-token roles, which read an id back: ``--pad_token <new>`` with the same token in
    # ``--added_special_tokens`` would otherwise pad with an id the model config never recorded.
    if args.added_special_tokens is not None:
        # A union: the transformers default replaces the extra-special list, dropping the checkpoint's control tokens.
        tokenizer.add_special_tokens(
            {"additional_special_tokens": args.added_special_tokens}, replace_extra_special_tokens=False
        )
        # Grow only: shrinking drops special tokens above len(tokenizer) and the model can no longer stop.
        if model is not None and len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
            if embeddings_sharded(model):
                raise ValueError(
                    f"--added_special_tokens grows the vocabulary to {len(tokenizer)} rows, but under HF-native "
                    f"tensor parallelism the embedding is a sharded DTensor that resize_token_embeddings cannot "
                    f"re-shard. Grow the vocabulary before the run with scripts/before_training/patch_vocab.py."
                )
            rows = model.get_input_embeddings().weight.shape[0]
            grow_vocabulary(model, len(tokenizer))
            if is_global_main_process():
                logger.info(
                    f"added_special_tokens grew {type(model).__name__}'s vocabulary from {rows} to {len(tokenizer)} "
                    "rows; a PEFT adapter save of this run carries the input embedding and output head whole, since "
                    "no base checkpoint holds the added rows."
                )
    # The tokenizer write is conditional, the MODEL write is not: a frozen reference runs this once per model on the
    # SAME tokenizer, and a shared guard would leave that model's config on the checkpoint's eos.
    if args.eos_token is not None:
        if tokenizer.eos_token != args.eos_token:
            tokenizer.eos_token = args.eos_token
        reject_stale_eos_copies(model, tokenizer.eos_token_id)
        sync_special_token_id(model, "eos_token_id", tokenizer.eos_token_id)
    if args.bos_token is not None:
        if tokenizer.bos_token != args.bos_token:
            tokenizer.bos_token = args.bos_token
        sync_special_token_id(model, "bos_token_id", tokenizer.bos_token_id)
    if args.pad_token is not None and tokenizer.pad_token != args.pad_token:
        tokenizer.pad_token = args.pad_token
    elif args.pad_token is None and tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    # Recorded whatever settled it: pooling reads the pad id to locate each row's last content token, so it must equal
    # the collator's; none raises at batch > 1, a stale one pools on padding in silence.
    if tokenizer.pad_token_id is not None:
        sync_special_token_id(model, "pad_token_id", tokenizer.pad_token_id)
        if tokenizer.pad_token_id == tokenizer.eos_token_id and model is not None and is_global_main_process():
            logger.info(
                "Tokenizer pad token IS eos (id %s), so the recorded pad id binds "
                "nn.Embedding(padding_idx=%s) on the next load and that row's input-embedding gradient "
                "is masked from then on (the output side still trains, and under tied embeddings so "
                "does the row). Give the tokenizer a pad token distinct from eos — --pad_token for one "
                "already in the vocabulary, --added_special_tokens to add one — to avoid it.",
                tokenizer.pad_token_id,
                tokenizer.pad_token_id,
            )
    elif model is not None and is_global_main_process():
        logger.warning(
            f"The tokenizer settled on pad_token={tokenizer.pad_token!r} with no id, so the model "
            f"config keeps whatever the checkpoint shipped. An out-of-vocab pad_token is the usual "
            f"cause; both the padding collators and sequence-classification pooling read this id."
        )
    reject_dropped_chat_template(args, tokenizer)
    if tokenizer.chat_template is None or (args.chat_template is not None and args.force_chat_template):
        set_run_chat_template(tokenizer, load_chat_template(args.chat_template))
    # A VLM run's rows render through its processor, whose own template the row pipeline probes.
    if not getattr(tokenizer, _PROCESSOR_RENDERS_ROWS_ATTR, False):
        reject_unrendered_reasoning_effort(tokenizer, args.reasoning_effort_field)

    return resolve_tokenizer_backend(tokenizer, args.tokenizer_backend)


def _reject_token_indexed_table_grow(base: PreTrainedModel, num_tokens: int) -> None:
    """A forward on an added id would raise ``IndexError`` once it appears, and the export's table would no longer match
    its config's ``vocab_size``, so it would not load. A checkpoint with no hash layer holds no such table."""
    spec = find_moe_family_spec_for_config(base.config)
    table = spec.token_indexed_table if spec is not None else None
    if table is None or not any(name.endswith(f".{table}") for name, _ in base.named_buffers()):
        return
    raise ValueError(
        f"Growing {spec.model_types[0]}'s vocabulary to {num_tokens} rows leaves {table} without a row for the added "
        f"tokens: its routers index that table by token id, and a new token has no expert assignment. Keep added "
        f"tokens within the checkpoint's {base.get_input_embeddings().weight.shape[0]} embedding rows."
    )


def _reject_grow_under_mtp_head(model: PreTrainedModel, num_tokens: int) -> None:
    """The resize replaces the output embedding, while an attached head's term keeps projecting through the old one."""
    if find_mtp_head(model) is not None:
        raise ValueError(
            f"Growing {type(model).__name__}'s vocabulary to {num_tokens} rows would leave its attached MTP head "
            f"scoring the old output embedding. Grow the vocabulary before the run with "
            f"scripts/before_training/patch_vocab.py, which carries the head."
        )


def grow_vocabulary(model: PreTrainedModel, num_tokens: int, *, mean_resizing: bool = True) -> None:
    """Resize the embeddings (and an untied head) up to ``num_tokens`` rows and mark the plain transformers model
    grown, which an adapter save reads back. ``mean_resizing=False`` is for a caller overwriting the rows."""
    base = base_transformers_model(model)
    _reject_token_indexed_table_grow(base, num_tokens)
    _reject_grow_under_mtp_head(base, num_tokens)
    model.resize_token_embeddings(num_tokens, mean_resizing=mean_resizing)
    setattr(base, _GROWN_VOCABULARY_ATTR, True)


def vocabulary_grown(model) -> bool:
    """Whether the run grew the vocabulary past its checkpoint's, read through every wrapper."""
    return getattr(base_transformers_model(model), _GROWN_VOCABULARY_ATTR, False)


def set_run_chat_template(tokenizer: PreTrainedTokenizerBase, template: str | None) -> None:
    """Set the chat template the run chose on ``tokenizer``, marked for its processor to adopt."""
    tokenizer.chat_template = template
    setattr(tokenizer, _RUN_CHAT_TEMPLATE_ATTR, True)


def mark_processor_rendered_rows(tokenizer: PreTrainedTokenizerBase) -> None:
    """Mark ``tokenizer`` as held by the processor a VLM run renders its rows through, so its own template, which
    renders none of them, is not probed for the level in that processor's stead."""
    setattr(tokenizer, _PROCESSOR_RENDERS_ROWS_ATTR, True)


def adopt_tokenizer_chat_template(processing_class) -> None:
    """Give a processor the chat template the run chose. A processor's ``chat_template`` is its own attribute, rendered
    and saved over the tokenizer's ``chat_template.jinja``, so a tokenizer-only set would train and export the
    original."""
    if isinstance(processing_class, PreTrainedTokenizerBase):
        return
    tokenizer = resolve_tokenizer(processing_class)
    if getattr(tokenizer, _RUN_CHAT_TEMPLATE_ATTR, False) and tokenizer.chat_template is not None:
        processing_class.chat_template = tokenizer.chat_template


@contextlib.contextmanager
def pristine_model_max_length(processing_class):
    """Serve the tokenizer's OWN ``model_max_length`` during a save, as ``save_pretrained`` writes the live pin: an SFT
    run at ``max_length: 40000`` would export a 262k-context model served at 40k. A VLM run's pin sits on the nested
    tokenizer."""
    tokenizer = next(
        (
            candidate
            for candidate in (processing_class, getattr(processing_class, "tokenizer", None))
            if candidate is not None and hasattr(candidate, _PRISTINE_MODEL_MAX_LENGTH_ATTR)
        ),
        None,
    )
    if tokenizer is None:
        yield
        return
    pinned = tokenizer.model_max_length
    tokenizer.model_max_length = getattr(tokenizer, _PRISTINE_MODEL_MAX_LENGTH_ATTR)
    try:
        yield
    finally:
        tokenizer.model_max_length = pinned
