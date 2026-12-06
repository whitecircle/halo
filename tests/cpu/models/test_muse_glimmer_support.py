#!/usr/bin/env python
"""Muse Glimmer on the dense composite path: the tiny family keeps the release's layout, Ulysses CP reproduces the
unsplit model on both layer kinds, a pipeline split is held to the period of every list the forward reads by position,
TP and CP stop at the two KV heads, packed rows stay apart on SDPA, the LoRA recipe adapts the language model alone
with and without CP, a turn trains whole from its marker, and the rows a run cannot serve are refused by name."""

import copy
import inspect
import json
import re
from datetime import timedelta
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import transformers
import yaml
from datasets import Dataset
from peft import LoraConfig
from PIL import Image
from torch.distributed.tensor import DTensor
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoModelForSequenceClassification,
    DistributedConfig,
    MuseGlimmerConfig,
    Qwen3Config,
)
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import tokenize_training_conversation
from halo.data.completion_spans import PADDED_SPAN_POLICY, build_training_labels, resolve_span_bounds
from halo.data.conversation import reject_unsupported_media_parts
from halo.data.vlm_render import (
    extract_conversation_images,
    render_vlm_training_text,
    resolve_image_token_ids,
    run_vlm_processor,
)
from halo.distributed.context_parallel import ulysses_attention
from halo.distributed.context_parallel.config import CPConfig, CPConfigError
from halo.distributed.context_parallel.families import ULYSSES_ATTENTION_MAP, MuseGlimmerUlyssesAttention
from halo.distributed.context_parallel.model_rules import reject_unsupported_ulysses_model
from halo.distributed.context_parallel.ulysses_model import UlyssesModel, apply_ulysses_attention
from halo.distributed.mesh import build_dp_tp_mesh, tp_submesh
from halo.distributed.pipeline_parallel import stage as stage_module
from halo.distributed.pipeline_parallel.families import PP_SPEC_MAP, STOCK_FORWARD_PP
from halo.distributed.pipeline_parallel.partition import (
    POSITION_INDEXED_LAYER_FIELDS,
    layer_types_period,
    validate_partition,
)
from halo.distributed.pipeline_parallel.stage import build_pipeline_stage
from halo.distributed.tensor_parallel.hf_plan import finish_hf_tp_load, toolkit_tp_plan
from halo.distributed.tensor_parallel.parallelize_attention import validate_tp_head_divisibility
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.liger.applier import LigerApplier
from halo.model_loading.model_preparation import resolve_auto_model_class
from halo.model_loading.parallel import tp as tp_loading
from halo.model_loading.parallel.peft_setup import build_peft_config
from halo.models.head_transform import HeadTransform, resolve_head_transform
from halo.models.introspection.modality import is_vlm_model
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.unwrapping import strip_cp_attention_level
from halo.models.peft_targets import lora_target_paths
from halo.models.segment_markers import packing_isolation_is_measured
from halo.models.upstream.seq_cls_heads import MuseGlimmerForSequenceClassification
from halo.trainers.parallelism.pipeline_rules import reject_pp_vlm
from tests.common.equivalence.cp_equivalence import reference_flash_attn
from tests.common.gloo import run_gloo_ranks
from tests.common.liger_appliers import liger_applier
from tests.common.models import MUSE_GLIMMER_30B, PINNED_REVISIONS, TINY_MUSE_GLIMMER_TEXT_CONFIG, TINY_QWEN3_CONFIG
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_DENSE_FAMILIES, build_tiny_family_checkpoint, tiny_family_model
from tests.common.tiny_processors import tiny_processor
from tests.common.tokenizers import TemplateTokenizer, load_cached_tokenizer, resolve_cached_eos_token_ids

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]
RELEASE_CONFIG = MuseGlimmerConfig(
    **json.loads((REPO_ROOT / "tests" / "common" / "muse_glimmer_release_config.json").read_text())
)
LORA_RECIPE = REPO_ROOT / "examples" / "sft" / "muse_glimmer" / "muse-glimmer-30b-ultrachat-lora.yaml"
TEMPLATE = (REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja").read_text()
MARKER = "<|start|>assistant"
# Every Muse Glimmer recipe that trains on completions, which all take their labels from the marker.
MARKED_RECIPES = sorted(
    path
    for path in (REPO_ROOT / "examples").glob("**/muse_glimmer/**/*.yaml")
    if "assistant_message_template" in yaml.safe_load(path.read_text())
)
# The template's own markers, which a word-level tokenizer would split.
TEMPLATE_TOKENS = ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>"]
SEQ = 16
THETA = TINY_MUSE_GLIMMER_TEXT_CONFIG["rope_parameters"]["rope_theta"]
LAYERS = TINY_MUSE_GLIMMER_TEXT_CONFIG["num_hidden_layers"]
# hf-tiny-v2's inversion of the release: RoPE on the full layers, NoPE on the sliding ones.
INVERTED = {
    "layer_types": ["full_attention", "sliding_attention"] * (LAYERS // 2),
    "layer_rope_theta": [THETA, 0] * (LAYERS // 2),
}
# A NoPE period (4) longer than the mask period (2): a cut at 2 keeps every mask and moves the NoPE layers.
OFF_PERIOD_NOPE = {
    "layer_types": ["sliding_attention", "full_attention"] * (LAYERS // 2),
    "layer_rope_theta": [THETA, THETA, THETA, 0] * (LAYERS // 4),
}
LM_PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
MLP_PROJECTIONS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def _model(**text_overrides) -> torch.nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(FAMILY, overrides=text_overrides).float().eval()


def _ids(model, batch: int = 2, seq: int = SEQ) -> torch.Tensor:
    vocab = model.config.get_text_config().vocab_size
    return torch.randint(0, vocab, (batch, seq), generator=torch.Generator().manual_seed(3))


def test_the_tiny_family_keeps_the_release_layout():
    """The hub's tiny checkpoints do not: one ties its head, the other inverts RoPE and NoPE."""
    tiny, release = _model().config, RELEASE_CONFIG
    for config in (tiny, release):
        text = config.text_config
        layers = text.num_hidden_layers
        # Full and NoPE on every fourth layer counted back from the last, the rule both engines derive the layout by.
        stride = [(layers - 1 - i) % 4 == 0 for i in range(layers)]
        assert [kind == "full_attention" for kind in text.layer_types] == stride
        assert [theta == 0 for theta in text.layer_rope_theta] == stride
        assert not text.tie_word_embeddings
        assert text.num_attention_heads % text.num_key_value_heads == 0 and text.num_key_value_heads == 2
    assert (tiny.image_token_id, tiny.video_token_id) == (release.image_token_id, release.video_token_id)
    assert tiny.text_config.sliding_window < SEQ
    model = _model()
    assert model.lm_head.weight is not model.get_input_embeddings().weight


def test_the_composite_is_the_only_class_and_text_only_is_refused_by_name():
    assert resolve_auto_model_class(RELEASE_CONFIG, text_only=False).__name__ == "AutoModelForImageTextToText"
    with pytest.raises(ValueError, match="text_only_model=True cannot load model_type='muse_glimmer'"):
        resolve_auto_model_class(RELEASE_CONFIG, text_only=True)


def test_the_head_transform_is_the_multiplier_then_the_cap():
    model = _model()
    text = model.config.text_config
    assert resolve_head_transform(model) == HeadTransform(
        logit_scale=text.output_multiplier, softcap=text.final_logit_softcapping
    )


def test_liger_keeps_the_forward_eager_and_fuses_the_loss_alone():
    """Upstream's applier would swap the centered norms, the rotary, the SwiGLU and the tower's LayerNorm, which no GPU
    row has compared with the eager forward: the family's own spec claims both spellings and declares none of them."""
    applier = liger_applier("muse_glimmer")
    assert isinstance(applier, LigerApplier) and applier.upstream is None
    assert liger_applier("muse_glimmer_text") is applier
    assert applier.defaults == {"rope": False, "cross_entropy": True, "model": None}


# --- Context parallelism ---------------------------------------------------------------------------------------------


def test_the_wrapper_claims_the_text_attention_and_cp_stops_at_the_two_kv_heads():
    assert ULYSSES_ATTENTION_MAP["MuseGlimmerTextAttention"] is MuseGlimmerUlyssesAttention
    model = _model()
    model.config._attn_implementation = "flash_attention_2"
    reject_unsupported_ulysses_model(model, 2)
    with pytest.raises(CPConfigError, match=r"KV heads \(2\) must be divisible by context_parallel_size \(4\)"):
        reject_unsupported_ulysses_model(model, 4)
    attention = modeling_muse_glimmer.MuseGlimmerTextAttention(RELEASE_CONFIG.text_config, layer_idx=0)
    assert MuseGlimmerUlyssesAttention._resolve_num_kv_heads(attention) == 2


def _cp_model_worker(rank, text_overrides):
    """COLLECTIVE. The CP=2 model on the CPU reference kernel against the unsplit stock model: this rank's logits, the
    mean loss and the rank-averaged gradients."""
    baseline = _model(**text_overrides).train()
    baseline.config._attn_implementation = baseline.config.text_config._attn_implementation = "sdpa"
    candidate = copy.deepcopy(baseline)
    candidate.config._attn_implementation = candidate.config.text_config._attn_implementation = "flash_attention_2"
    cp_config = CPConfig(2, stage_world_size=2, stage_base_rank=0, nvlink_domain_size=2)
    wrapped = UlyssesModel(candidate, cp_config)
    wrappers = [module for module in wrapped.modules() if isinstance(module, MuseGlimmerUlyssesAttention)]
    assert len(wrappers) == LAYERS
    ids = _ids(baseline)
    expected = baseline(input_ids=ids, labels=ids, use_cache=False)
    expected.loss.backward()
    with patch.object(ulysses_attention, "_flash_attn_func", return_value=reference_flash_attn):
        actual = wrapped(input_ids=ids, labels=ids, use_cache=False)
        actual.loss.backward()
    half = slice(rank * SEQ // 2, (rank + 1) * SEQ // 2)
    torch.testing.assert_close(actual.logits, expected.logits[:, half], atol=2e-6, rtol=2e-5)
    loss = actual.loss.detach().clone()
    dist.all_reduce(loss)
    torch.testing.assert_close(loss / 2, expected.loss, atol=2e-6, rtol=2e-5)
    reference = dict(baseline.named_parameters())
    for name, parameter in wrapped.named_parameters():
        if reference[name].grad is None:
            assert parameter.grad is None, name
            continue
        dist.all_reduce(parameter.grad)
        torch.testing.assert_close(parameter.grad / 2, reference[name].grad, atol=3e-6, rtol=3e-5, msg=name)


@pytest.mark.parametrize("text_overrides", [{}, INVERTED], ids=["release", "inverted"])
def test_cp2_reproduces_the_unsplit_model_on_rope_and_nope_layers(text_overrides):
    """RoPE follows the decoder's per-layer choice, not the window: the inverted layout puts it on the full layers."""
    run_gloo_ranks(_cp_model_worker, 2, text_overrides, pg_timeout=timedelta(seconds=60))


def test_a_wrapper_declaring_no_nope_layers_refuses_a_layer_without_positions():
    """Glimmer's wrapper takes the decoder's ``None`` as a NoPE layer; another family's raises instead of skipping RoPE."""
    assert MuseGlimmerUlyssesAttention.ROTATES_ONLY_GIVEN_POSITIONS
    config = Qwen3Config(**TINY_QWEN3_CONFIG)
    wrapper = ULYSSES_ATTENTION_MAP["Qwen3Attention"](Qwen3Attention(config, layer_idx=0), None, 1)
    assert not wrapper.ROTATES_ONLY_GIVEN_POSITIONS
    with pytest.raises(ValueError, match=rf"{type(wrapper).__name__} \(layer 0\) was handed no position_embeddings"):
        wrapper(torch.zeros(1, 4, config.hidden_size), None)


# --- Pipeline parallelism --------------------------------------------------------------------------------------------


def _chain_vs_unsplit(pp_split: list[int] | None, **text_overrides) -> tuple[torch.Tensor, torch.Tensor]:
    model = _model(**text_overrides)
    ids = _ids(model)
    stages = [
        build_pipeline_stage(_model(**text_overrides), rank, 2, moe_balancing="none", pp_split=pp_split)
        for rank in range(2)
    ]
    with torch.no_grad():
        hidden = backbone_with_layers(model)(input_ids=ids, use_cache=False).last_hidden_state
        reference = stages[-1].head_transform.project(model.get_output_embeddings(), hidden)
        torch.testing.assert_close(reference, model(input_ids=ids, use_cache=False).logits, atol=1e-6, rtol=1e-6)
        activation = ids
        for stage in stages:
            activation = stage(activation)
    return activation, reference


def test_the_text_model_splits_on_the_stock_forward_spec():
    """Registered with the families whose upstream forward splits as-is, validated on the pipeline GPU tier."""
    assert PP_SPEC_MAP["MuseGlimmerTextModel"] is STOCK_FORWARD_PP and STOCK_FORWARD_PP.validated


def test_an_image_row_is_refused_under_pp():
    """Stage 0 embeds the raw ids, where the composite's forward embeds its placeholder ids as id 0 and scatters the
    tower's features in; the multimodal gate refuses image data before the split, so only a text row reaches it."""
    assert is_vlm_model("meta-models/Muse-Glimmer-30B", RELEASE_CONFIG)
    with pytest.raises(ValueError, match="Vision-language training is not supported under pipeline parallelism"):
        reject_pp_vlm(Dataset.from_dict({"images": [[]], "messages": [[]]}), None, None)


@pytest.mark.parametrize("pp_split", [None, [4, 4]])
def test_a_split_on_the_period_reproduces_the_unsplit_model_bitwise(pp_split):
    logits, reference = _chain_vs_unsplit(pp_split)
    assert torch.equal(logits, reference), (logits - reference).abs().max().item()


def test_the_partition_period_covers_the_nope_list():
    assert layer_types_period(RELEASE_CONFIG) == 4
    assert layer_types_period(_model(**OFF_PERIOD_NOPE).config) == 4
    assert "layer_rope_theta" in POSITION_INDEXED_LAYER_FIELDS


def test_a_cut_that_keeps_the_masks_but_moves_the_nope_layers_is_refused():
    model = _model(**OFF_PERIOD_NOPE)
    with pytest.raises(ValueError, match=r"config\.layer_rope_theta at each layer's position"):
        validate_partition(model, [(0, 2), (2, LAYERS)])
    validate_partition(model, [(0, 4), (4, LAYERS)])


def test_past_the_gate_that_cut_would_train_other_logits(monkeypatch):
    """Anti-vacuity: the masks alone allow the cut, and it hands a NoPE layer's position to a RoPE layer."""
    monkeypatch.setattr(stage_module, "validate_partition", lambda *_args: None)
    logits, reference = _chain_vs_unsplit([2, LAYERS - 2], **OFF_PERIOD_NOPE)
    assert (logits - reference).abs().max() > 1e-3


def test_every_list_a_pipeline_backbone_reads_by_position_is_gated():
    """A backbone forward subscripting another per-layer config list would split wrong with every check passing."""
    read = re.compile(r"config\.(\w+)\[")
    gated = {name for name, spec in PP_SPEC_MAP.items() if not spec.layer_types_rebase_safe and spec.refusal is None}
    reads = {name: set(read.findall(inspect.getsource(getattr(transformers, name).forward))) for name in gated}
    assert reads["MuseGlimmerTextModel"] == {"layer_types", "layer_rope_theta"}, "premise: the scan reads the loop"
    ungated = {name: sorted(fields - set(POSITION_INDEXED_LAYER_FIELDS)) for name, fields in reads.items()}
    assert not any(ungated.values()), ungated


# --- Tensor parallelism ----------------------------------------------------------------------------------------------


def _tp_worker(rank, checkpoint):
    """COLLECTIVE. The composite loaded under the toolkit's TP plan at tp_size 2 against itself unsharded: logits and
    every decoder gradient. The plan shards the attention gate beside Q/K/V and keeps the normed embedding whole."""
    mesh = build_dp_tp_mesh(2, 1, device_type="cpu")
    config = AutoConfig.from_pretrained(checkpoint)
    with toolkit_tp_plan(AutoModelForImageTextToText, config), tp_loading._toolkit_tp_mesh(mesh, tp_submesh(mesh)):
        model = AutoModelForImageTextToText.from_pretrained(
            checkpoint,
            config=config,
            distributed_config=DistributedConfig(tp_plan="auto", tp_size=2),
            dtype=torch.float32,
        )
    finalize_loaded_model(model, weights_dir=checkpoint)
    finish_hf_tp_load(model, mesh, 2)
    reference = AutoModelForImageTextToText.from_pretrained(checkpoint, dtype=torch.float32)
    finalize_loaded_model(reference, weights_dir=checkpoint)
    attention = model.model.language_model.layers[0].self_attn
    assert all(isinstance(getattr(attention, name).weight, DTensor) for name in ("q_proj", "gate_proj", "o_proj"))
    embedding = model.get_input_embeddings().weight
    assert not isinstance(embedding, DTensor) or all(placement.is_replicate() for placement in embedding.placements)
    ids = _ids(reference)
    for runner in (model, reference):
        runner.train()
        runner(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits
        expected = reference(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(logits, expected, atol=2e-6, rtol=2e-5)
    grads = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        if ".language_model." not in name:
            continue
        grad = parameter.grad.full_tensor() if isinstance(parameter.grad, DTensor) else parameter.grad
        torch.testing.assert_close(grad, grads[name].grad, atol=3e-6, rtol=3e-5, msg=name)


def test_tp2_on_the_toolkit_plan_reproduces_the_unsharded_composite(tmp_path):
    build_tiny_family_checkpoint(FAMILY, str(tmp_path))
    run_gloo_ranks(_tp_worker, 2, str(tmp_path), pg_timeout=timedelta(seconds=60))


def test_tp_stops_at_the_two_kv_heads_and_the_plan_shards_the_decoder():
    validate_tp_head_divisibility(RELEASE_CONFIG.text_config, 2)
    with pytest.raises(ValueError, match=r"num_key_value_heads \(2\) divisible by tensor_parallel_size \(4\)"):
        validate_tp_head_divisibility(RELEASE_CONFIG.text_config, 4)
    plan = RELEASE_CONFIG.text_config.base_model_tp_plan
    assert {key.rsplit(".", 1)[-1] for key in plan} >= {"q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"}
    assert plan["layers.*.self_attn.gate_proj"] == "colwise" and plan["layers.*.self_attn.o_proj"] == "rowwise"


# --- Packing, LoRA, classification, media ----------------------------------------------------------------------------


def test_packed_documents_stay_apart_on_sdpa():
    """The decoder builds both masks from the packed position ids, on the training path (a live cache suppresses them);
    document B moves with nothing in document A."""
    model = _model()
    model.config._attn_implementation = model.config.text_config._attn_implementation = "sdpa"
    first_a, first_b = _ids(model, 1, 7), _ids(model, 1, 9)
    second_a = (first_a + 1) % model.config.text_config.vocab_size
    positions = torch.cat([torch.arange(7), torch.arange(9)]).unsqueeze(0)
    with torch.no_grad():
        alone = model(input_ids=first_b, use_cache=False).logits[0]
        packed = [
            model(input_ids=torch.cat([a, first_b], 1), position_ids=positions, use_cache=False).logits[0, 7:]
            for a in (first_a, second_a)
        ]
    assert torch.equal(packed[0], packed[1])
    torch.testing.assert_close(packed[0], alone, atol=2e-6, rtol=2e-5)
    assert packing_isolation_is_measured(model.config)


def test_the_lora_recipe_adapts_the_language_model_alone():
    """The seven projections of every decoder layer, and the same ones where CP's wrapper holds q/k/v/o a level down."""
    config = LoraConfig(target_modules=yaml.safe_load(LORA_RECIPE.read_text())["lora_target_modules"])
    expected = {
        f"model.language_model.layers.{i}.{projection}"
        for i in range(LAYERS)
        for projection in (*LM_PROJECTIONS, *MLP_PROJECTIONS)
    }
    model = _model()
    assert lora_target_paths(model, config) == expected
    apply_ulysses_attention(model, None, 2)
    under_cp = lora_target_paths(model, config)
    assert sum(".original_attention." in path for path in under_cp) == len(LM_PROJECTIONS) * LAYERS
    assert {strip_cp_attention_level(path) for path in under_cp} == expected
    # Why the recipe needs the regex: a bare name list reaches the tower and the attention's output gate.
    names = [projection.rsplit(".", 1)[-1] for projection in (*LM_PROJECTIONS, *MLP_PROJECTIONS)]
    bare = lora_target_paths(_model(), LoraConfig(target_modules=names))
    assert any(path.startswith("model.vision_tower.") for path in bare)
    assert any(path.endswith("self_attn.gate_proj") for path in bare)


def test_the_hub_path_pattern_is_refused_under_cp():
    """Ministral 3's form of the regex, which names no wrapper level: under CP PEFT would adapt the MLP alone."""
    model = _model()
    model.config._attn_implementation = model.config.text_config._attn_implementation = "flash_attention_2"
    wrapper = UlyssesModel(model, CPConfig(1, stage_world_size=1, stage_base_rank=0, nvlink_domain_size=1))
    hub_form = (
        r".*language_model\.layers\.\d+\."
        r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    )
    run = ModelArguments(model_name_or_path="muse-glimmer-tiny", use_peft=True, lora_target_modules=hub_form)
    with pytest.raises(ValueError, match=r"32 module\(s\).*one 'original_attention' level down"):
        build_peft_config(wrapper, run)
    run.lora_target_modules = yaml.safe_load(LORA_RECIPE.read_text())["lora_target_modules"]
    assert build_peft_config(wrapper, run).target_modules == run.lora_target_modules


def test_the_classification_head_pools_the_last_real_token():
    config = copy.deepcopy(_model().config)
    config.text_config.pad_token_id = 0
    config.num_labels = 1
    torch.manual_seed(0)
    model = AutoModelForSequenceClassification.from_config(config).eval()
    assert type(model) is MuseGlimmerForSequenceClassification
    ids = _ids(model, 1, 7).clamp(min=1)
    with torch.no_grad():
        alone = model(input_ids=ids).logits
        padded = model(input_ids=torch.cat([ids, torch.zeros(1, 3, dtype=torch.long)], 1)).logits
    torch.testing.assert_close(alone, padded, atol=1e-6, rtol=1e-6)


def test_an_image_row_renders_expands_and_masks_its_placeholders():
    """Halo's template writes ``<|patch|>`` per image, which the processor expands to the tower's merged patches between
    its boundary tokens; the model takes the row and the tower trains on it."""
    processor = tiny_processor("muse_glimmer")
    processor.chat_template = TEMPLATE
    tokenizer = processor.tokenizer
    tokenizer.add_tokens(TEMPLATE_TOKENS, special_tokens=True)
    tokenizer.bos_token, tokenizer.eos_token = "<|begin_of_text|>", "<|eot|>"
    image = {"type": "image", "image": _noise_image()}
    row = [
        {"role": "user", "content": [image, {"type": "text", "text": "Describe it ."}]},
        {"role": "assistant", "content": "A square of noise ."},
    ]
    history, images = extract_conversation_images(row)
    text = render_vlm_training_text(processor, tokenizer, history, frozenset({tokenizer.eos_token_id}))
    assert text.count("<|patch|>") == 1
    batch = run_vlm_processor(processor, [text], [[image.pixels for image in images]])
    ids = batch["input_ids"][0].tolist()
    merged = int(batch["image_grid_thw"].prod()) // 4
    start, end = ids.index(processor.image_start_token_id), ids.index(processor.image_end_token_id)
    assert ids[start + 1 : end] == [processor.image_token_id] * merged
    assert ids.count(processor.image_token_id) == merged
    assert {processor.image_token_id, processor.video_token_id} <= resolve_image_token_ids(tokenizer, processor)

    torch.manual_seed(0)
    model = tiny_family_model(FAMILY, tokenizer).train()
    model.config.image_token_id = processor.image_token_id
    model.config.video_token_id = processor.video_token_id
    loss = model(**batch, labels=batch["input_ids"], use_cache=False).loss
    loss.backward()
    assert model.model.vision_tower.patch_embedder.patch_embedding.weight.grad.abs().sum() > 0


def _noise_image():
    return Image.fromarray((np.random.RandomState(0).rand(56, 56, 3) * 255).astype("uint8"))


@pytest.fixture(scope="module")
def release_tokenizer():
    """The release's tokenizer under Halo's template; skips where the cache lacks it."""
    revision = PINNED_REVISIONS[MUSE_GLIMMER_30B]
    tokenizer = load_cached_tokenizer(MUSE_GLIMMER_30B, revision=revision)
    tokenizer.chat_template = TEMPLATE
    return tokenizer, resolve_cached_eos_token_ids(MUSE_GLIMMER_30B, tokenizer, revision=revision)


def _trained_text(tokenizer, eos, conversation, marker: str = MARKER, tools=None) -> str:
    """The tokens the padded collator's labels train, its span bounds read off the template as the collator reads them."""
    encoded, _ = tokenize_training_conversation(
        tokenizer, conversation, {"tools": tools} if tools else {}, eos, conversation_field="messages"
    )
    ids = torch.tensor([encoded["input_ids"]])
    labels = build_training_labels(
        ids,
        tokenizer,
        marker,
        True,
        eos_token_ids=eos,
        span_policy=PADDED_SPAN_POLICY,
        span_bounds=resolve_span_bounds(tokenizer, marker, eos),
    )
    return tokenizer.decode(ids[labels != -100])


@pytest.mark.parametrize("recipe", MARKED_RECIPES, ids=lambda path: path.name)
def test_every_recipe_marker_is_the_generation_prompt(recipe):
    """What follows a conversation once the template adds the generation prompt: no recipient, which the model writes."""
    config = yaml.safe_load(recipe.read_text())
    assert (REPO_ROOT / config["chat_template"]).read_text() == TEMPLATE
    renderer = TemplateTokenizer(TEMPLATE)
    conversation = [{"role": "user", "content": "Hi"}]
    prompt = renderer.apply_chat_template(conversation, add_generation_prompt=True)
    assert prompt.removeprefix(renderer.apply_chat_template(conversation)) == config["assistant_message_template"]


@pytest.mark.parametrize("recipe", MARKED_RECIPES, ids=lambda path: path.name)
def test_labels_run_from_the_marker_through_the_turns_own_terminator(release_tokenizer, recipe):
    """A turn trains the marker and what the model writes after it: its recipient, the message and ``<|eot|>``."""
    tokenizer, eos = release_tokenizer
    marker = yaml.safe_load(recipe.read_text())["assistant_message_template"]
    assert tokenizer.convert_tokens_to_ids("<|eot|>") in eos and tokenizer.convert_tokens_to_ids("<|eom|>") not in eos
    conversation = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    prompt = tokenizer.apply_chat_template(conversation[:1], tokenize=False, add_generation_prompt=True)
    assert tokenizer.apply_chat_template(conversation, tokenize=False).startswith(prompt)
    assert _trained_text(tokenizer, eos, conversation, marker) == "<|start|>assistant to=user<|message|>Hello!<|eot|>"


def test_the_reasoning_and_every_call_train(release_tokenizer):
    """``<|eom|>`` closes the reasoning and each call but a turn's last, the next segment opening at the marker, so a
    turn trains whole, as the model writes it."""
    tokenizer, eos = release_tokenizer
    assert resolve_span_bounds(tokenizer, MARKER, eos).segment_closer == tokenizer.convert_tokens_to_ids("<|eom|>")
    reasoning = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!", "reasoning_content": "Greet back."},
    ]
    assert _trained_text(tokenizer, eos, reasoning) == (
        "<|start|>assistant to=self<|message|>Greet back.<|eom|><|start|>assistant to=user<|message|>Hello!<|eot|>"
    )
    call = {"type": "function", "function": {"name": "add", "arguments": {"a": 1, "b": 2}}}
    parameters = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}
    tools = [{"type": "function", "function": {"name": "add", "description": "Add.", "parameters": parameters}}]
    two_calls = [
        {"role": "user", "content": "Add twice."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", **call}, {"id": "c1", **call}]},
        {"role": "tool", "tool_call_id": "c0", "content": "3"},
        {"role": "tool", "tool_call_id": "c1", "content": "3"},
        {"role": "assistant", "content": "3 and 3."},
    ]
    trained = _trained_text(tokenizer, eos, two_calls, tools=tools)
    assert trained.count('<atem:invoke name="add">') == 2 and trained.count("<|eom|>") == 1, trained
    assert trained.endswith("<|start|>assistant to=user<|message|>3 and 3.<|eot|>")


def test_video_parts_are_refused_by_name():
    clip = {"type": "video", "video": "clip.mp4"}
    conversation = [{"role": "user", "content": [clip, {"type": "text", "text": "Describe it."}]}]
    with pytest.raises(ValueError, match=r"\['video'\] content parts, which no Halo collator feeds a processor"):
        reject_unsupported_media_parts(conversation, "This row")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
