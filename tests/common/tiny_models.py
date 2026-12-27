"""Builders a tiny random-init model needs: a synthetic checkpoint, a filled routing table and one model per EP MoE
family. Kept apart from :mod:`tests.common.models`, the torch-free catalogue the CPU tier and image build scripts
import."""

import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    Cohere2Config,
    Cohere2ForCausalLM,
    Cohere2MoeConfig,
    Cohere2MoeForCausalLM,
    Cohere2VisionConfig,
    Cohere2VisionForConditionalGeneration,
    DeepseekV4Config,
    DeepseekV4ForCausalLM,
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    Gemma4Config,
    Gemma4ForCausalLM,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    Gemma4UnifiedConfig,
    Gemma4UnifiedForConditionalGeneration,
    GemmaConfig,
    GemmaForCausalLM,
    Glm4MoeLiteConfig,
    Glm4MoeLiteForCausalLM,
    Glm5NextConfig,
    Glm5NextForConditionalGeneration,
    GptOssConfig,
    GptOssForCausalLM,
    Inkling2Config,
    Inkling2ForCausalLM,
    Inkling2ForConditionalGeneration,
    Inkling2LoopConfig,
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopTextConfig,
    Inkling2TextConfig,
    InklingConfig,
    InklingForCausalLM,
    InklingForConditionalGeneration,
    InklingTextConfig,
    LagunaConfig,
    LagunaForCausalLM,
    Lfm2MoeConfig,
    Lfm2MoeForCausalLM,
    Lfm2VlConfig,
    Lfm2VlForConditionalGeneration,
    Llama4Config,
    Llama4ForConditionalGeneration,
    LlamaConfig,
    LlamaForCausalLM,
    MiniMaxM3SparseForConditionalGeneration,
    MiniMaxM3VLConfig,
    Mistral3Config,
    Mistral3ForConditionalGeneration,
    MistralConfig,
    MistralForCausalLM,
    MixtralConfig,
    MixtralForCausalLM,
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseSparkConfig,
    MuseSparkForConditionalGeneration,
    NemotronH_Omni_Reasoning_V3,
    NemotronH_Omni_Reasoning_V3_Config,
    NemotronHConfig,
    NemotronHForCausalLM,
    Olmo3Config,
    Olmo3ForCausalLM,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3_5Config,
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeConfig,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
    Qwen3NextConfig,
    Qwen3NextForCausalLM,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
    Qwen4ExpConfig,
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpTextConfig,
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
    Qwen4MoeForConditionalGeneration,
    Qwen4MoeTextConfig,
    Step3p7Config,
    Step3p7ForConditionalGeneration,
    ZayaConfig,
    ZayaForCausalLM,
)
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import PrefixChange
from transformers.models.mistral4 import Mistral4Config, Mistral4ForCausalLM
from transformers.models.muse_spark.modeling_muse_spark import MuseSparkResidualGate
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedDeltaNet
from transformers.models.zaya.modeling_zaya import ZayaQKNorm

from halo.checkpoint.config_export import restore_model_type
from halo.model_loading.remote_code import apply_remote_code_compat_shims
from halo.models.attention.sdpa_flex_sliding import FLEX_MIN_HEAD_DIM
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.families.qwen4_exp.releases import FLASH_NEXT_CLASS_SETS
from halo.models.introspection.param_roles import fp32_pinned_names
from halo.models.moe.family_specs import find_moe_family_spec
from halo.models.upstream.seq_cls_heads import Gemma4TextForSequenceClassification
from tests.common.distributed import shared_scratch_dir
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT, TINY_INKLING2_VISION
from tests.common.models import (
    BAILING_LING_3_TINY,
    BAILING_MOE_LING_MINI,
    BAILING_MOE_RING_MINI,
    LAGUNA_XS_2_1,
    MISTRAL3_119B_MOE,
    TINY_ALTERNATING_SLIDING_CONFIG,
    TINY_BAILING_LING3_MLA_CONFIG,
    TINY_BAILING_MOE_CONFIG,
    TINY_BAILING_RING_CONFIG,
    TINY_COHERE2_MOE_CONFIG,
    TINY_DSV4_CONFIG,
    TINY_GEMMA4_MOE_CONFIG,
    TINY_GEMMA4_VISION_CONFIG,
    TINY_GEMMA4_WIDE_HEAD_CONFIG,
    TINY_GLM4_MOE_LITE_CONFIG,
    TINY_GLM5_CONFIG,
    TINY_GLM5_VISION_CONFIG,
    TINY_GPTOSS_CONFIG,
    TINY_INKLING_CONFIG,
    TINY_INKLING_PP_OVERRIDES,
    TINY_INKLING_VISION_CONFIG,
    TINY_LAGUNA_CONFIG,
    TINY_LAGUNA_PP_OVERRIDES,
    TINY_LFM2_MOE_CONFIG,
    TINY_LLAMA4_TEXT_CONFIG,
    TINY_LLAMA4_VISION_CONFIG,
    TINY_MINIMAX_M3_CONFIG,
    TINY_MINIMAX_M3_VISION_CONFIG,
    TINY_MISTRAL4_CONFIG,
    TINY_MISTRAL_SLIDING_CONFIG,
    TINY_MIXTRAL_CONFIG,
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    TINY_MUSE_SPARK_AUDIO_CONFIG,
    TINY_MUSE_SPARK_PROJECTOR,
    TINY_MUSE_SPARK_TEXT_CONFIG,
    TINY_MUSE_SPARK_VISION_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
    TINY_PIXTRAL_VISION_CONFIG,
    TINY_QWEN3_CONFIG,
    TINY_QWEN3_MOE_CONFIG,
    TINY_QWEN3_NEXT_CONFIG,
    TINY_QWEN3_VL_TEXT_CONFIG,
    TINY_QWEN3_VL_VISION_CONFIG,
    TINY_QWEN4_EXP_CONFIG,
    TINY_QWEN4_EXP_VISION_CONFIG,
    TINY_QWEN35_CONFIG,
    TINY_QWEN35_MOE_CONFIG,
    TINY_QWEN35_VISION_CONFIG,
    TINY_RADIO_VISION_CONFIG,
    TINY_SIGLIP2_VISION_CONFIG,
    TINY_SIGLIP_VISION_CONFIG,
    TINY_STEP3P7_CONFIG,
    TINY_STEP3P7_VISION_CONFIG,
    TINY_TIED_QWEN3_CONFIG,
    TINY_TIED_QWEN3_MOE_FIELDS,
    TINY_ZAYA_CONFIG,
)
from tests.common.qwen4_moe_release import load_record as load_qwen4_moe_release_record

# Multiple a tiny family checkpoint pads the tokenizer's vocab to, and the shard size it is saved at.
VOCAB_PAD_MULTIPLE = 128
TINY_SHARD_SIZE = "4MB"
DSV4_TID2EID_SEED = 1234
# Families whose transformers class pins parameters (not only buffers) in fp32 via ``_keep_in_fp32_modules_strict``.
PINNED_FP32_FAMILIES = (
    "deepseek_v4",
    "glm4_moe_lite",
    "glm5_next",
    "inkling_text",
    "inkling2_text",
    "inkling2_loop_text",
    "muse_spark",
    "nemotron_h",
)
# A release's router bias: far from zero with a small spread, where bf16's spacing erases its differences. A bias near
# zero survives the cast, so a lost fp32 pin would pass.
RELEASE_BIAS_CENTER = 42.0
RELEASE_BIAS_SPREAD = 0.1
# Muse Spark's residual-gate logit (gate / temperature) and its spread. Random init (logit 0) lets every normalized
# sublayer output write half the stream, and a random tiny Spark then doubles a bf16 rounding at each layer, so its bf16
# gradients point elsewhere than its fp32 ones; at -3 a sublayer writes about 5%, and they agree.
MUSE_SPARK_GATE_LOGIT = -3.0
MUSE_SPARK_GATE_LOGIT_SPREAD = 0.3
# Copied from a release so ``AutoTokenizer`` loads a synthetic checkpoint offline.
TOKENIZER_FILE_PREFIXES = ("tokenizer", "special_tokens", "chat_template")
CONTENT_ONLY_CHAT_TEMPLATE = "{% for message in messages %}{{ message['content'] }} {% endfor %}"
# Shorter than the documents a packed test row carries, so it masks keys inside one.
TINY_SLIDING_WINDOW = 3


def padded_vocab_size(tokenizer) -> int:
    """``tokenizer``'s vocab rounded up to :data:`VOCAB_PAD_MULTIPLE`, as a release pads it so TP-sharded embedding and
    head divide it."""
    return -(-len(tokenizer) // VOCAB_PAD_MULTIPLE) * VOCAB_PAD_MULTIPLE


class _WeightLeaf(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))


def module_with_weight_keys(paths: list[str]) -> torch.nn.Module:
    """A module tree whose state dict is exactly ``paths``, each ending in ``.weight``, with no model behind it."""
    root = torch.nn.Module()
    for path in paths:
        parent = root
        parts = path.split(".")
        for name in parts[:-2]:
            child = parent._modules.get(name)
            if child is None:
                child = torch.nn.Module()
                parent.add_module(name, child)
            parent = child
        parent.add_module(parts[-2], _WeightLeaf())
    return root


def config_only_module(config) -> torch.nn.Module:
    """A bare module carrying ``config`` and nothing else: what a gate reading ``model.config`` and walking the tree
    sees."""
    module = torch.nn.Module()
    module.config = config
    return module


def randomize_tid2eid(model, seed: int = DSV4_TID2EID_SEED) -> None:
    """Fill every DeepSeek-V4 hash layer's ``tid2eid`` with distinct experts per token id; DeepEP dispatch and the EP
    init guard require it."""
    gen = torch.Generator().manual_seed(seed)
    num_experts = model.config.n_routed_experts
    for layer in model.model.layers:
        if layer.mlp.is_hash:
            table = layer.mlp.gate.tid2eid
            perm = torch.rand(table.shape[0], num_experts, generator=gen).argsort(dim=-1)
            table.copy_(perm[:, : table.shape[1]])


def fill_release_scale_bias(model, slot: str = "e_score_correction_bias", seed: int = 0) -> dict[str, torch.Tensor]:
    """Fill every ``slot`` tensor at a release's scale in fp32 and return the values by name. Raises where the model
    holds none, or where the cast the fixture exists to catch would merge no two of them."""
    gen = torch.Generator().manual_seed(seed)
    filled: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict(keep_vars=True).items():
        if not name.endswith(slot):
            continue
        values = RELEASE_BIAS_CENTER + RELEASE_BIAS_SPREAD * torch.rand(
            tensor.shape, generator=gen, dtype=torch.float32, device="cpu"
        )
        if values.to(torch.bfloat16).unique().numel() == values.unique().numel():
            raise ValueError(
                f"{name} keeps its values apart through a bf16 cast at this scale: it would test nothing."
            )
        owner, _, attr = name.rpartition(".")
        module = model.get_submodule(owner)
        if isinstance(tensor, torch.nn.Parameter):
            tensor.data = values.clone()
        else:
            module.register_buffer(attr, values.clone(), persistent=attr not in module._non_persistent_buffers_set)
        filled[name] = values
    if not filled:
        raise ValueError(f"{type(model).__name__} holds no {slot}.")
    return filled


def copy_release_tokenizer(repo_id: str, out_dir: Path) -> None:
    tokenizer_dir = Path(snapshot_download(repo_id, allow_patterns=[f"{p}*" for p in TOKENIZER_FILE_PREFIXES]))
    out_dir.mkdir(parents=True, exist_ok=True)
    for src in tokenizer_dir.iterdir():
        if src.is_file() and src.name.startswith(TOKENIZER_FILE_PREFIXES):
            shutil.copy2(src, out_dir / src.name)


def word_level_tokenizer(words: Sequence[str] = ()) -> PreTrainedTokenizerFast:
    """An offline whitespace tokenizer over ``<unk>``, ``<eos>`` (also its pad) and ``words``, for a checkpoint with no
    release tokenizer."""
    vocab = {"<unk>": 0, "<eos>": 1, **{word: index for index, word in enumerate(words, start=2)}}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>", pad_token="<eos>")


def byte_fallback_tokenizer(*decoder_steps) -> PreTrainedTokenizerFast:
    """An offline byte-fallback BPE named ``org/byte-fallback`` whose decoder runs ``decoder_steps`` after the byte
    fallback, as Gemma's runs none and Llama 2's a ``Strip``."""
    backend = Tokenizer(BPE(vocab={"a": 0, "b": 1, "<unk>": 2}, merges=[], byte_fallback=True, unk_token="<unk>"))
    backend.decoder = decoders.Sequence([decoders.ByteFallback(), *decoder_steps])
    return PreTrainedTokenizerFast(tokenizer_object=backend, name_or_path="org/byte-fallback")


def build_wide_head_gemma4_reward_checkpoint(path: str, words: Sequence[str], *, seed: int = 0) -> None:
    """Save a random-init single-score Gemma 4 text classifier with wide global heads, as reward scorers load one. The
    shape whose ``sdpa`` takes the wide-head SDPA pin and, on CUDA, the flex-sliding variant."""
    tokenizer = word_level_tokenizer(words)
    tokenizer.chat_template = CONTENT_ONLY_CHAT_TEMPLATE
    torch.manual_seed(seed)
    config = Gemma4TextConfig(
        **TINY_GEMMA4_WIDE_HEAD_CONFIG,
        layer_types=["sliding_attention", "full_attention"],
        num_labels=1,
        pad_token_id=tokenizer.pad_token_id,
    )
    Gemma4TextForSequenceClassification(config).save_pretrained(path)
    tokenizer.save_pretrained(path)


class UnknownHybridConfig(PretrainedConfig):
    """A family transformers does not know and no toolkit list names, so a gate must read linear-attention layers off
    its fields."""

    model_type = "halo_unknown_hybrid"


def unknown_hybrid_config() -> PretrainedConfig:
    return UnknownHybridConfig(layer_types=["linear_attention", "full_attention"])


def remote_config(repo: str, **overrides) -> PretrainedConfig:
    """Release ``repo``'s config, built by its remote code once the shims restore names transformers 5 dropped."""
    apply_remote_code_compat_shims()
    return AutoConfig.from_pretrained(repo, trust_remote_code=True, **overrides)


def build_tied_qwen3_checkpoint(
    target_dir: str, tokenizer, *, moe: bool, seed: int, expert_width: int | None = None
) -> None:
    """Save a random-init :data:`TINY_TIED_QWEN3_CONFIG` model at ``tokenizer``'s padded vocab, with that tokenizer;
    ``expert_width`` replaces the MoE's expert intermediate size. Rank 0 only."""
    torch.manual_seed(seed)
    fields = {**TINY_TIED_QWEN3_CONFIG, "vocab_size": padded_vocab_size(tokenizer)}
    if moe:
        width = {} if expert_width is None else {"moe_intermediate_size": expert_width}
        model = Qwen3MoeForCausalLM(Qwen3MoeConfig(**{**fields, **TINY_TIED_QWEN3_MOE_FIELDS, **width}))
    else:
        model = Qwen3ForCausalLM(Qwen3Config(**fields))
    model.to(torch.bfloat16).save_pretrained(target_dir)
    tokenizer.save_pretrained(target_dir)


def build_tiny_mistral4_checkpoint(out_dir: Path, seed: int = 0) -> Path:
    """Write a random-init :data:`TINY_MISTRAL4_CONFIG` model with the release's tokenizer, so loaders run end to end
    with no 119B download."""
    copy_release_tokenizer(MISTRAL3_119B_MOE, out_dir)
    torch.manual_seed(seed)
    model = Mistral4ForCausalLM(Mistral4Config(**TINY_MISTRAL4_CONFIG)).to(torch.bfloat16)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


@dataclass(frozen=True)
class TinyFamily:
    """How to build one family's tiny model at a tokenizer's vocab, and how a server reloads it. ``ulysses_cp`` is
    True where Ulysses CP admits the family at load. ``attention_targets`` names LoRA's projections where the
    checkpoint index cannot."""

    build: Callable[[dict], PreTrainedModel]
    load_class: type = AutoModelForCausalLM
    trust_remote_code: bool = False
    text_overrides: dict = field(default_factory=dict)
    ulysses_cp: bool = False
    attention_targets: tuple[str, ...] = ()


RANDOMIZED_INIT_STD = 0.1


def _causal(config_cls: type, model_cls: type, tiny: dict) -> Callable[[dict], PreTrainedModel]:
    return lambda overrides: model_cls(config_cls(**{**tiny, **overrides}))


def _composite(
    config_cls: type, model_cls: type, text: dict, vision: dict, **wrapper
) -> Callable[[dict], PreTrainedModel]:
    return lambda overrides: model_cls(
        config_cls(text_config={**text, **overrides}, vision_config=dict(vision), **wrapper)
    )


def _inkling2_text(overrides: dict, tiny: dict = TINY_INKLING2_TEXT) -> dict:
    """The roster draws labels from the whole vocabulary, so no padded rows are cut from the head."""
    config = {**tiny, **overrides}
    return {**config, "unpadded_vocab_size": config["vocab_size"]}


def _tiny_inkling2(overrides: dict) -> PreTrainedModel:
    return Inkling2ForCausalLM(Inkling2TextConfig(**_inkling2_text(overrides)))


def _tiny_inkling2_composite(overrides: dict) -> PreTrainedModel:
    return Inkling2ForConditionalGeneration(
        Inkling2Config(text_config=_inkling2_text(overrides), vision_config=dict(TINY_INKLING2_VISION))
    )


def _tiny_inkling2_loop(overrides: dict) -> PreTrainedModel:
    # Upstream's message gates multiply fp32 inputs by the weights it pins to fp32, which a run-dtype cast breaks; every
    # Halo load patches them (apply_family_patches), so a tiny model the tests build without the loader does too.
    apply_inkling2_patches()
    return Inkling2LoopForCausalLM(Inkling2LoopTextConfig(**_inkling2_text(overrides, TINY_INKLING2_LOOP_TEXT)))


def _tiny_inkling2_loop_composite(overrides: dict) -> PreTrainedModel:
    apply_inkling2_patches()
    return Inkling2LoopForConditionalGeneration(
        Inkling2LoopConfig(
            text_config=_inkling2_text(overrides, TINY_INKLING2_LOOP_TEXT), vision_config=dict(TINY_INKLING2_VISION)
        )
    )


def _tiny_deepseek_v4(overrides: dict) -> PreTrainedModel:
    model = DeepseekV4ForCausalLM(DeepseekV4Config(**{**TINY_DSV4_CONFIG, **overrides}))
    randomize_tid2eid(model)
    return model


def _tiny_gemma4(overrides: dict) -> PreTrainedModel:
    """Gemma 4's per-layer input table embeds the same ids as the main one, pad included."""
    config = {**TINY_GEMMA4_MOE_CONFIG, **overrides}
    config["vocab_size_per_layer_input"] = config["vocab_size"]
    return Gemma4ForCausalLM(Gemma4TextConfig(**config))


def _tiny_gemma4_unified(overrides: dict) -> PreTrainedModel:
    wrapper = {
        name: overrides.pop(name, default)
        for name, default in {
            "boi_token_id": 120,
            "eoi_token_id": 121,
            "image_token_id": 122,
            "video_token_id": 123,
            "boa_token_id": 124,
            "eoa_token_index": 125,
            "audio_token_id": 126,
        }.items()
    }
    text = {
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "global_head_dim": 16,
        "num_global_key_value_heads": 2,
        "attention_k_eq_v": True,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 64,
        "max_position_embeddings": 512,
        **overrides,
    }
    return Gemma4UnifiedForConditionalGeneration(
        Gemma4UnifiedConfig(text_config=text, vision_config=None, audio_config={}, **wrapper)
    )


def _tiny_zaya(overrides: dict) -> PreTrainedModel:
    """Random init zeroes ``ZayaQKNorm.temp``, which zeroes every key and every gradient into q and k; a release
    carries it learned."""
    model = ZayaForCausalLM(ZayaConfig(**{**TINY_ZAYA_CONFIG, **overrides}))
    for module in model.modules():
        if isinstance(module, ZayaQKNorm):
            torch.nn.init.ones_(module.temp)
    return model


def _tiny_muse_spark(overrides: dict) -> PreTrainedModel:
    """The audio tower writes onto the text embeddings, so its output width follows the text tower's. The residual
    gates are drawn at :data:`MUSE_SPARK_GATE_LOGIT`, from their own generator."""
    text = {**TINY_MUSE_SPARK_TEXT_CONFIG, **overrides}
    model = MuseSparkForConditionalGeneration(
        MuseSparkConfig(
            text_config=text,
            vision_config=dict(TINY_MUSE_SPARK_VISION_CONFIG),
            audio_config={**TINY_MUSE_SPARK_AUDIO_CONFIG, "out_hidden_size": text["hidden_size"]},
            **TINY_MUSE_SPARK_PROJECTOR,
        )
    )
    gen = torch.Generator().manual_seed(0)
    for module in model.modules():
        if isinstance(module, MuseSparkResidualGate):
            logits = MUSE_SPARK_GATE_LOGIT + MUSE_SPARK_GATE_LOGIT_SPREAD * torch.randn(
                module.gate.shape, generator=gen
            )
            module.gate.data = (logits * module.temperature).to(module.gate.dtype)
    return model


def _with_live_ple_convs(model: PreTrainedModel) -> PreTrainedModel:
    """Random init zeroes every PLE depthwise conv, and every gradient into it; a release carries it learned."""
    ple_classes = tuple(classes.ple for classes in FLASH_NEXT_CLASS_SETS)
    for module in model.modules():
        if isinstance(module, ple_classes):
            torch.nn.init.normal_(module.conv1d.weight, std=model.config.get_text_config().initializer_range)
    return model


def _flash_next_text(config_cls: type, model_cls: type, tiny: dict) -> Callable[[dict], PreTrainedModel]:
    return lambda overrides: _with_live_ple_convs(_causal(config_cls, model_cls, tiny)(overrides))


def _flash_next_composite(
    config_cls: type, model_cls: type, text: dict, vision: dict
) -> Callable[[dict], PreTrainedModel]:
    """The vision tower writes onto the text embeddings, so its output width follows the text tower's."""
    return lambda overrides: _with_live_ple_convs(
        _composite(
            config_cls,
            model_cls,
            text,
            {**vision, "out_hidden_size": overrides.get("hidden_size", text["hidden_size"])},
        )(overrides)
    )


def _qwen4_moe_release_fields(part: str) -> dict:
    """The recorded tiny Qwen4 release's ``part`` config (``text_config`` or ``vision_config``), less the fields only a
    save writes."""
    return {
        key: value
        for key, value in load_qwen4_moe_release_record()["config"][part].items()
        if key not in ("model_type", "dtype", "architectures", "transformers_version")
    }


# The recorded tiny release at twice its width, with 8 key and 16 value heads, which keeps every width the release sets
# against its hidden size.
TINY_QWEN4_MOE_TEXT_CONFIG = {
    **_qwen4_moe_release_fields("text_config"),
    "hidden_size": 128,
    "ple_embed_dim": 128,
    "linear_num_key_heads": 8,
    "linear_num_value_heads": 16,
}
TINY_QWEN4_MOE_VISION_CONFIG = {
    **_qwen4_moe_release_fields("vision_config"),
    "out_hidden_size": TINY_QWEN4_MOE_TEXT_CONFIG["hidden_size"],
}


def _with_release_decays(build: Callable[[dict], PreTrainedModel]) -> Callable[[dict], PreTrainedModel]:
    """Random init draws each GatedDeltaNet value head's decay rate from U(0.01, 16) at ``dt_bias`` 1, so about 78% of
    the heads forget their state within a token, where 2.6% of the Qwen4 release's do. Then fla's TF32 dots round the
    decay gates' (``A_log``, ``dt_bias``) gradients past the rows' bars, and a reordered bf16 sum moves the routers
    behind them past the near-tie bar. Draws ``A_log`` from U(-2, 3) and ``dt_bias`` from U(-7, 0) instead, the
    release's 5th to 95th percentiles."""

    def build_decayed(overrides: dict) -> PreTrainedModel:
        model = build(overrides)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, Qwen4MoeTextGatedDeltaNet):
                    module.A_log.uniform_(-2.0, 3.0)
                    module.dt_bias.uniform_(-7.0, 0.0)
        return model

    return build_decayed


def _with_release_scale_bias(build: Callable[[dict], PreTrainedModel]) -> Callable[[dict], PreTrainedModel]:
    """Random init zeroes a router's bias, where a release's reaches 42: a row at zero never sees it lose precision."""

    def build_filled(overrides: dict) -> PreTrainedModel:
        model = build(overrides)
        fill_release_scale_bias(model)
        return model

    return build_filled


def _family_patched(apply_patches: Callable[[], None], build: Callable[[dict], PreTrainedModel]):
    """``build`` after the family's patches, which the loader applies before it builds the model."""

    def build_patched(overrides: dict) -> PreTrainedModel:
        apply_patches()
        return build(overrides)

    return build_patched


def _tiny_remote(repo: str, tiny: dict) -> Callable[[dict], PreTrainedModel]:
    """Remote code: the classes come from release ``repo``'s module, which needs the toolkit's shims to import."""

    def build(overrides: dict) -> PreTrainedModel:
        config = remote_config(repo)
        for key, value in {**tiny, **overrides}.items():
            setattr(config, key, value)
        return AutoModelForCausalLM.from_config(config, trust_remote_code=True)

    return build


# One entry per EP MoE family, keyed by ``model_type``. ``test_tiny_family_roster.py`` holds the keys to the EP
# registry.
TINY_MOE_FAMILIES: dict[str, TinyFamily] = {
    "bailing_moe": TinyFamily(
        _tiny_remote(BAILING_MOE_LING_MINI, TINY_BAILING_MOE_CONFIG),
        trust_remote_code=True,
        ulysses_cp=True,
        attention_targets=("query_key_value", "dense"),
    ),
    "cohere2_moe": TinyFamily(
        _causal(Cohere2MoeConfig, Cohere2MoeForCausalLM, TINY_COHERE2_MOE_CONFIG), ulysses_cp=True
    ),
    # The CSA/HCA compressor and indexer pool token windows along the sequence.
    "deepseek_v4": TinyFamily(_tiny_deepseek_v4, attention_targets=("q_a_proj", "o_b_proj")),
    # Not an attention the Ulysses wrapper implements.
    "gemma4_text": TinyFamily(_tiny_gemma4, text_overrides={"max_position_embeddings": 512}),
    "glm4_moe_lite": TinyFamily(
        _causal(Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM, TINY_GLM4_MOE_LITE_CONFIG), ulysses_cp=True
    ),
    # KDA linear attention: a causal conv and a recurrent scan along the sequence.
    "glm5_next": TinyFamily(
        _composite(Glm5NextConfig, Glm5NextForConditionalGeneration, TINY_GLM5_CONFIG, TINY_GLM5_VISION_CONFIG),
        load_class=AutoModelForImageTextToText,
    ),
    "gpt_oss": TinyFamily(_causal(GptOssConfig, GptOssForCausalLM, TINY_GPTOSS_CONFIG), ulysses_cp=True),
    # A depthwise causal conv inside attention and around each sublayer.
    "inkling_text": TinyFamily(
        _causal(InklingTextConfig, InklingForCausalLM, TINY_INKLING_CONFIG),
        text_overrides={"max_position_embeddings": 512},
    ),
    # Short convolutions on K/V and around each sublayer.
    "inkling2_text": TinyFamily(
        _tiny_inkling2,
        text_overrides={"max_position_embeddings": 512},
        # Its index spells the hub's ``attn_sink_proj``, not the module tree's ``sink_proj``, and each projection's
        # linear sits inside a projection module.
        attention_targets=("q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"),
    ),
    # Inkling 2's layers with the middle block looped three times per forward.
    "inkling2_loop_text": TinyFamily(
        _tiny_inkling2_loop,
        text_overrides={"max_position_embeddings": 512},
        attention_targets=("q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"),
    ),
    # Neither attention is one the Ulysses wrapper implements.
    "laguna": TinyFamily(_causal(LagunaConfig, LagunaForCausalLM, TINY_LAGUNA_CONFIG)),
    "lfm2_moe": TinyFamily(_causal(Lfm2MoeConfig, Lfm2MoeForCausalLM, TINY_LFM2_MOE_CONFIG)),
    # No AutoModelForCausalLM entry for mistral4 in transformers 5.26.
    "mistral4": TinyFamily(
        _causal(Mistral4Config, Mistral4ForCausalLM, TINY_MISTRAL4_CONFIG),
        load_class=Mistral4ForCausalLM,
        ulysses_cp=True,
    ),
    # Composite only: vision and audio towers beside the text tower, whose attention no Ulysses wrapper implements. Its
    # vision tower also names q/k/v_proj (under ``attn``), so LoRA names the text attention by its container.
    "muse_spark": TinyFamily(
        _with_release_scale_bias(_tiny_muse_spark),
        load_class=AutoModelForImageTextToText,
        attention_targets=(
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "self_attn.gate_proj",
        ),
    ),
    # Mamba: a conv and a recurrent scan along the sequence. Its layers are ``mixer``, which no attention spelling names,
    # and most hold Mamba's two projections. PEFT takes an adapter on ``out_proj`` only past the family patches.
    "nemotron_h": TinyFamily(
        _family_patched(
            apply_nemotron_h_patches,
            _with_release_scale_bias(_causal(NemotronHConfig, NemotronHForCausalLM, TINY_NEMOTRON_H_CONFIG)),
        ),
        attention_targets=("q_proj", "v_proj", "in_proj", "out_proj"),
    ),
    # Gated DeltaNet layers: a conv and a recurrent scan along the sequence.
    "qwen3_5_moe_text": TinyFamily(_causal(Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM, TINY_QWEN35_MOE_CONFIG)),
    "qwen3_moe": TinyFamily(_causal(Qwen3MoeConfig, Qwen3MoeForCausalLM, TINY_QWEN3_MOE_CONFIG), ulysses_cp=True),
    "qwen3_next": TinyFamily(_causal(Qwen3NextConfig, Qwen3NextForCausalLM, TINY_QWEN3_NEXT_CONFIG)),
    # Gated DeltaNet layers and the PLE conv along the sequence.
    "qwen4_exp_text": TinyFamily(_flash_next_text(Qwen4ExpTextConfig, Qwen4ExpForCausalLM, TINY_QWEN4_EXP_CONFIG)),
    # Qwen4's classes, transformers' renamed copy of Flash-Next's, at the release's shape.
    "qwen4_moe_text": TinyFamily(
        _with_release_decays(_flash_next_text(Qwen4MoeTextConfig, Qwen4MoeForCausalLM, TINY_QWEN4_MOE_TEXT_CONFIG))
    ),
    # Not an attention the Ulysses wrapper implements.
    "step3p7": TinyFamily(
        _composite(Step3p7Config, Step3p7ForConditionalGeneration, TINY_STEP3P7_CONFIG, TINY_STEP3P7_VISION_CONFIG),
        load_class=AutoModelForImageTextToText,
    ),
    # The CCA projection convolves and shifts along the sequence and yields q, k and v, so ``o_proj`` is the one plain
    # linear.
    "zaya": TinyFamily(
        _tiny_zaya,
        text_overrides={"max_position_embeddings": 512},
        attention_targets=("o_proj",),
    ),
}
CHECKPOINTED_MOE_FAMILIES = tuple(
    name for name in TINY_MOE_FAMILIES if find_moe_family_spec(name).supports_gradient_checkpointing
)
TINY_GEMMA4_UNIFIED_FAMILY = TinyFamily(
    _tiny_gemma4_unified,
    load_class=AutoModelForImageTextToText,
)

# The multimodal wrappers a text tower ships under, keyed by the wrapper's ``model_type``; GLM-5 Next and Step-3.7
# above are already wrappers. ``test_ep_hub_namespace_export.py`` holds both rosters to the EP registry.
TINY_MOE_VLM_FAMILIES: dict[str, TinyFamily] = {
    "cohere2_vision": TinyFamily(
        _composite(
            Cohere2VisionConfig,
            Cohere2VisionForConditionalGeneration,
            {**TINY_COHERE2_MOE_CONFIG, "model_type": "cohere2_moe"},
            TINY_SIGLIP_VISION_CONFIG,
            downsample_factor=2,
            alignment_intermediate_size=64,
        ),
        load_class=AutoModelForImageTextToText,
        ulysses_cp=True,
    ),
    "gemma4": TinyFamily(
        lambda overrides: _composite(
            Gemma4Config,
            Gemma4ForConditionalGeneration,
            TINY_GEMMA4_MOE_CONFIG,
            TINY_GEMMA4_VISION_CONFIG,
            audio_config=None,
        )(
            # Its per-layer input table embeds the same ids as the main one, as in _tiny_gemma4.
            {
                **overrides,
                "vocab_size_per_layer_input": overrides.get("vocab_size", TINY_GEMMA4_MOE_CONFIG["vocab_size"]),
            }
        ),
        load_class=AutoModelForImageTextToText,
    ),
    "inkling_mm_model": TinyFamily(
        _composite(InklingConfig, InklingForConditionalGeneration, TINY_INKLING_CONFIG, TINY_INKLING_VISION_CONFIG),
        load_class=AutoModelForImageTextToText,
    ),
    "inkling2": TinyFamily(_tiny_inkling2_composite, load_class=AutoModelForImageTextToText),
    "inkling2_loop": TinyFamily(_tiny_inkling2_loop_composite, load_class=AutoModelForImageTextToText),
    "lfm2_vl": TinyFamily(
        _composite(
            Lfm2VlConfig,
            Lfm2VlForConditionalGeneration,
            {**TINY_LFM2_MOE_CONFIG, "model_type": "lfm2_moe"},
            TINY_SIGLIP2_VISION_CONFIG,
            projector_hidden_size=64,
        ),
        load_class=AutoModelForImageTextToText,
    ),
    "mistral3": TinyFamily(
        _composite(
            Mistral3Config,
            Mistral3ForConditionalGeneration,
            {**TINY_MISTRAL4_CONFIG, "model_type": "mistral4"},
            TINY_PIXTRAL_VISION_CONFIG,
            spatial_merge_size=2,
            tie_word_embeddings=TINY_MISTRAL4_CONFIG["tie_word_embeddings"],
        ),
        load_class=AutoModelForImageTextToText,
        ulysses_cp=True,
    ),
    "nemotron_h_omni": TinyFamily(
        _with_release_scale_bias(
            _composite(
                NemotronH_Omni_Reasoning_V3_Config,
                NemotronH_Omni_Reasoning_V3,
                TINY_NEMOTRON_H_CONFIG,
                TINY_RADIO_VISION_CONFIG,
                vision_hidden_size=TINY_RADIO_VISION_CONFIG["hidden_size"],
                projector_hidden_size=TINY_NEMOTRON_H_CONFIG["hidden_size"],
                image_token_id=18,
            )
        ),
        load_class=AutoModelForImageTextToText,
    ),
    "qwen3_5_moe": TinyFamily(
        _composite(
            Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration, TINY_QWEN35_MOE_CONFIG, TINY_QWEN35_VISION_CONFIG
        ),
        load_class=AutoModelForImageTextToText,
    ),
    "qwen4_exp": TinyFamily(
        _flash_next_composite(
            Qwen4ExpConfig, Qwen4ExpForConditionalGeneration, TINY_QWEN4_EXP_CONFIG, TINY_QWEN4_EXP_VISION_CONFIG
        ),
        load_class=AutoModelForImageTextToText,
    ),
    "qwen4_moe": TinyFamily(
        _with_release_decays(
            _flash_next_composite(
                Qwen4MoeConfig,
                Qwen4MoeForConditionalGeneration,
                TINY_QWEN4_MOE_TEXT_CONFIG,
                TINY_QWEN4_MOE_VISION_CONFIG,
            )
        ),
        load_class=AutoModelForImageTextToText,
    ),
}
# Overrides under which a tiny model splits into two pipeline stages on a layer_types period with a MoE layer on each,
# over the vocabulary the shared packed rows draw from.
TINY_PP_SPLIT_OVERRIDES = {
    "glm4_moe_lite": {"num_hidden_layers": 4},
    "inkling_mm_model": TINY_INKLING_PP_OVERRIDES,
    "inkling_text": TINY_INKLING_PP_OVERRIDES,
    "laguna": TINY_LAGUNA_PP_OVERRIDES,
    "nemotron_h": {"vocab_size": 1024},
    "qwen3_5_moe_text": {"num_hidden_layers": 8},
}


def _flex_wide_heads(family: TinyFamily) -> TinyFamily:
    return replace(family, text_overrides={**family.text_overrides, "head_dim": FLEX_MIN_HEAD_DIM})


# Sliding heads as wide as FlexAttention runs (the roster's 8 keeps SDPA): a CUDA load builds Gemma 4 on ``sdpa`` as
# flex-sliding.
TINY_GEMMA4_TEXT_FLEX_FAMILY = _flex_wide_heads(TINY_MOE_FAMILIES["gemma4_text"])
TINY_GEMMA4_FLEX_FAMILY = _flex_wide_heads(TINY_MOE_VLM_FAMILIES["gemma4"])
# A window on the config alone (Mistral), NoPE full layers (Cohere2), q/k norm over the whole projection (OLMo 3).
TINY_SLIDING_DENSE_FAMILIES: dict[str, TinyFamily] = {
    "cohere2": TinyFamily(_causal(Cohere2Config, Cohere2ForCausalLM, TINY_ALTERNATING_SLIDING_CONFIG)),
    "mistral": TinyFamily(_causal(MistralConfig, MistralForCausalLM, TINY_MISTRAL_SLIDING_CONFIG)),
    "olmo3": TinyFamily(_causal(Olmo3Config, Olmo3ForCausalLM, TINY_ALTERNATING_SLIDING_CONFIG)),
}
TINY_DENSE_FAMILY = TinyFamily(_causal(Qwen3Config, Qwen3ForCausalLM, TINY_QWEN3_CONFIG), ulysses_cp=True)
# Gated DeltaNet and attention layers, which the MoE roster does not carry.
TINY_QWEN35_DENSE_FAMILY = TinyFamily(
    _causal(Qwen3_5TextConfig, Qwen3_5ForCausalLM, TINY_QWEN35_CONFIG), ulysses_cp=True
)
# Muse Glimmer: a dense text tower under its composite, which is the only class transformers maps it to.
TINY_MUSE_GLIMMER_FAMILY = TinyFamily(
    _composite(
        MuseGlimmerConfig,
        MuseGlimmerForConditionalGeneration,
        TINY_MUSE_GLIMMER_TEXT_CONFIG,
        TINY_MUSE_GLIMMER_VISION_CONFIG,
        **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    ),
    load_class=AutoModelForImageTextToText,
    ulysses_cp=True,
)
TINY_DENSE_FAMILIES: dict[str, TinyFamily] = {
    "qwen3": TINY_DENSE_FAMILY,
    "qwen3_5": TINY_QWEN35_DENSE_FAMILY,
    "muse_glimmer": TINY_MUSE_GLIMMER_FAMILY,
}
# Ring-mini-linear-2.0: the Bailing family's other attention layout (Lightning Attention-2 beside softmax).
TINY_BAILING_RING_FAMILY = TinyFamily(
    _tiny_remote(BAILING_MOE_RING_MINI, TINY_BAILING_RING_CONFIG),
    trust_remote_code=True,
    attention_targets=("query_key_value", "dense"),
)
# Laguna's pinned hub file, which the Laguna recipes load, where the roster's entry builds the in-library classes.
TINY_LAGUNA_REMOTE_FAMILY = TinyFamily(_tiny_remote(LAGUNA_XS_2_1, TINY_LAGUNA_CONFIG), trust_remote_code=True)
# Nemotron 3.5 Lightning's shape: no latent, so the wire and the experts run at the hidden state's width.
TINY_NEMOTRON_H_NO_LATENT_FAMILY = TinyFamily(
    _with_release_scale_bias(
        _causal(NemotronHConfig, NemotronHForCausalLM, {**TINY_NEMOTRON_H_CONFIG, "moe_latent_size": None})
    ),
    attention_targets=("q_proj", "v_proj", "in_proj", "out_proj"),
)
# Ling-3.0's MLA attention without its KDA layers, at the same shape.
TINY_BAILING_LING3_MLA_FAMILY = TinyFamily(
    _tiny_remote(BAILING_LING_3_TINY, TINY_BAILING_LING3_MLA_CONFIG), trust_remote_code=True
)
TINY_UNWRAPPED_MOE_FAMILY = TinyFamily(_causal(MixtralConfig, MixtralForCausalLM, TINY_MIXTRAL_CONFIG))
# A composite no family spec claims, so no EP layer wraps it, built on the classes the pinned transformers ships.
TINY_UNWRAPPED_COMPOSITE_FAMILIES: dict[str, TinyFamily] = {
    "minimax_m3_vl": TinyFamily(
        _composite(
            MiniMaxM3VLConfig,
            MiniMaxM3SparseForConditionalGeneration,
            TINY_MINIMAX_M3_CONFIG,
            TINY_MINIMAX_M3_VISION_CONFIG,
            projector_hidden_size=TINY_MINIMAX_M3_CONFIG["hidden_size"],
        ),
        load_class=AutoModelForImageTextToText,
    ),
    "muse_glimmer": TINY_MUSE_GLIMMER_FAMILY,
}
# A dense composite holding ``language_model`` at its root and embedding in its own forward.
TINY_LLAMA4_FAMILY = TinyFamily(
    _composite(Llama4Config, Llama4ForConditionalGeneration, TINY_LLAMA4_TEXT_CONFIG, TINY_LLAMA4_VISION_CONFIG),
    load_class=AutoModelForImageTextToText,
)
# Its own text attention class behind a multimodal backbone.
TINY_QWEN3_VL_FAMILY = TinyFamily(
    _composite(Qwen3VLConfig, Qwen3VLForConditionalGeneration, TINY_QWEN3_VL_TEXT_CONFIG, TINY_QWEN3_VL_VISION_CONFIG),
    load_class=AutoModelForImageTextToText,
    ulysses_cp=True,
)

# A vision block tapped for the text layers, as Qwen3-VL's releases are: the tap reads a checkpointed block's output.
TINY_QWEN3_VL_DEEPSTACK_FAMILY = TinyFamily(
    _composite(
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
        TINY_QWEN3_VL_TEXT_CONFIG,
        {**TINY_QWEN3_VL_VISION_CONFIG, "deepstack_visual_indexes": [0]},
    ),
    load_class=AutoModelForImageTextToText,
)
# The dense Qwen3.5 text tower behind the same vision tower as its MoE sibling.
TINY_QWEN3_5_COMPOSITE_FAMILY = TinyFamily(
    _composite(
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        TINY_QWEN35_CONFIG,
        {**TINY_QWEN35_VISION_CONFIG, "out_hidden_size": TINY_QWEN35_CONFIG["hidden_size"]},
    ),
    load_class=AutoModelForImageTextToText,
)

# Past the dense roster, at its geometry: plain GQA (Llama, Qwen2), a config-level window (Mistral), Gemma 2's softcaps
# over alternating sliding layers, and Gemma 3's layer types at the 256-wide head FA4 runs on its dedicated kernel.
TINY_DENSE_ATTENTION_FAMILIES: dict[str, TinyFamily] = {
    "llama": TinyFamily(_causal(LlamaConfig, LlamaForCausalLM, TINY_QWEN3_CONFIG)),
    "mistral": TinyFamily(
        _causal(MistralConfig, MistralForCausalLM, {**TINY_QWEN3_CONFIG, "sliding_window": TINY_SLIDING_WINDOW})
    ),
    "qwen2": TinyFamily(_causal(Qwen2Config, Qwen2ForCausalLM, TINY_QWEN3_CONFIG)),
    "gemma2": TinyFamily(
        _causal(
            Gemma2Config,
            Gemma2ForCausalLM,
            {
                **TINY_QWEN3_CONFIG,
                "attn_logit_softcapping": 50.0,
                "final_logit_softcapping": 30.0,
                "sliding_window": TINY_SLIDING_WINDOW,
            },
        )
    ),
    "gemma3_text": TinyFamily(
        _causal(
            Gemma3TextConfig,
            Gemma3ForCausalLM,
            {
                **TINY_QWEN3_CONFIG,
                "head_dim": 256,
                "layer_types": ["sliding_attention", "full_attention"] * (TINY_QWEN3_CONFIG["num_hidden_layers"] // 2),
                "sliding_window": TINY_SLIDING_WINDOW,
            },
        )
    ),
}
# Past that roster: no window, no softcap, and a head width of its own that the FA4 parity row sets.
TINY_GEMMA_FAMILY = TinyFamily(_causal(GemmaConfig, GemmaForCausalLM, TINY_QWEN3_CONFIG))
# Ministral 3 and Devstral Small 2: a dense ``ministral3`` tower under the ``mistral3`` composite, its yarn rope and
# llama-4 query scale as released but from a 16-position window, which a tiny packed row crosses.
TINY_MINISTRAL3_VLM_FAMILY = TinyFamily(
    _composite(
        Mistral3Config,
        Mistral3ForConditionalGeneration,
        {
            **TINY_QWEN3_CONFIG,
            "model_type": "ministral3",
            "rope_parameters": {
                "rope_type": "yarn",
                "rope_theta": 1000000.0,
                "factor": 16.0,
                "original_max_position_embeddings": 16,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "llama_4_scaling_beta": 0.1,
            },
        },
        TINY_PIXTRAL_VISION_CONFIG,
        spatial_merge_size=2,
    ),
    load_class=AutoModelForImageTextToText,
)


def randomized_weights(after: Callable[[PreTrainedModel], None] | None = None) -> Callable[[PreTrainedModel], None]:
    """A checkpoint ``edit`` that widens every matrix's init, so a document leaking into the next reads well above bf16
    noise; ``after`` runs on the widened model."""

    def edit(model: PreTrainedModel) -> None:
        for param in model.parameters():
            if param.dim() >= 2:
                torch.nn.init.normal_(param, std=RANDOMIZED_INIT_STD)
        if after is not None:
            after(model)

    return edit


def tiny_family_model(family: TinyFamily, tokenizer=None, *, overrides: dict | None = None) -> PreTrainedModel:
    """``family``'s random-init tiny model (fp32, seeded by the caller), at ``tokenizer``'s vocab when given."""
    overrides = {**family.text_overrides, **(overrides or {})}
    if tokenizer is not None:
        overrides |= {
            "vocab_size": padded_vocab_size(tokenizer),
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
    return family.build(overrides)


def tiny_gemma4_unified_model(processor) -> PreTrainedModel:
    """The unified tiny model whose marker ids match ``processor``'s local tokenizer."""
    tokenizer = processor.tokenizer
    return tiny_family_model(
        TINY_GEMMA4_UNIFIED_FAMILY,
        tokenizer,
        overrides={
            "boi_token_id": tokenizer.convert_tokens_to_ids(processor.boi_token),
            "eoi_token_id": tokenizer.convert_tokens_to_ids(processor.eoi_token),
            "image_token_id": processor.image_token_id,
            "video_token_id": processor.video_token_id,
            "boa_token_id": tokenizer.convert_tokens_to_ids(processor.boa_token),
            "eoa_token_index": tokenizer.convert_tokens_to_ids(processor.eoa_token),
            "audio_token_id": processor.audio_token_id,
        },
    )


def build_tiny_family_checkpoint(
    family: TinyFamily,
    target_dir: str,
    tokenizer=None,
    seed: int = 0,
    *,
    fp32_pins: bool = False,
    edit: Callable[[PreTrainedModel], None] | None = None,
    overrides: dict | None = None,
) -> None:
    """Save ``family``'s seeded tiny model at ``tokenizer``'s vocab as a checkpoint the production loaders read. Rank 0
    only. Sharded, so it carries the index attention names are read from. ``fp32_pins`` stores pinned tensors at full
    fp32, as a release does."""
    torch.manual_seed(seed)
    model = tiny_family_model(family, tokenizer, overrides=overrides)
    if edit is not None:
        edit(model)
    pinned = fp32_pinned_names(model, include_buffers=True) if fp32_pins else frozenset()
    stored = {
        name: tensor.detach().clone() for name, tensor in model.state_dict(keep_vars=True).items() if name in pinned
    }
    model.to(torch.bfloat16)
    for name, tensor in model.state_dict(keep_vars=True).items():
        if name in stored:
            tensor.data = stored[name]
    # Past transformers' gate to global rank 0: a multi-node launch's save rank on each machine builds its own copy.
    model.should_save_on_this_rank = lambda is_main_process: is_main_process
    model.save_pretrained(target_dir, max_shard_size=TINY_SHARD_SIZE)
    # As a real export does, or a vendor config leaving the class attribute unset reloads family-less.
    restore_model_type(model.config, target_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(target_dir)


def save_tiny_hub_checkpoint(family: TinyFamily, directory: str) -> None:
    """``family``'s seeded bf16 tiny model saved in its hub checkpoint's namespace, the one an EP-gathered save writes.
    transformers drops every ``PrefixChange`` when it saves a config-built model, so a sub-model's own is kept;
    DeepSeek-V4's root keys keep the ``model.`` prefix."""
    torch.manual_seed(0)
    model = tiny_family_model(family).to(torch.bfloat16)
    model._weight_conversions = [
        conversion
        for conversion in get_model_conversion_mapping(model, add_legacy=False)
        if not (isinstance(conversion, PrefixChange) and not conversion.scope_prefix)
    ]
    model.save_pretrained(directory)


def shared_tiny_family_checkpoint(
    ctx,
    family: TinyFamily,
    name: str,
    tokenizer,
    seed: int,
    *,
    fp32_pins: bool = False,
    edit: Callable[[PreTrainedModel], None] | None = None,
    overrides: dict | None = None,
) -> str:
    """:func:`build_tiny_family_checkpoint` into the rank-shared scratch dir ``name``; rank 0 builds it and every rank
    waits. Collective."""
    path = shared_scratch_dir(name)
    if ctx.rank == 0:
        shutil.rmtree(path, ignore_errors=True)
        ctx.on_teardown(lambda: shutil.rmtree(path, ignore_errors=True))
        build_tiny_family_checkpoint(
            family, path, tokenizer, seed, fp32_pins=fp32_pins, edit=edit, overrides=overrides
        )
    ctx.barrier()
    return path
