"""A quantized checkpoint is decoded or refused before any weight is read, on every load that goes through
``from_pretrained_verified``: the whole-model body, the trainer and frozen-model loads and the reward scorer. Without
the refusal transformers casts ModelOpt's codes, and fp8 codes no config declares, by value into bf16 parameters,
misplaces fine-grained FP8 scales on CPU, and keeps ``FP8Linear`` modules a later cast reads by value."""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import struct

import huggingface_hub.constants
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    FineGrainedFP8Config,
    Qwen3Config,
    Qwen3ForSequenceClassification,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

import tests.common.inkling2 as inkling2_release
from halo.checkpoint.format import HF_QUANT_CONFIG_FILE
from halo.checkpoint.tools.fp8_dequant import dequantize_block_fp8
from halo.checkpoint.tools.lowp_export import quantize_checkpoint
from halo.entrypoints.reward_scoring import load_reward_model
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.model_preparation import auto_load_model
from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model
from halo.model_loading.quantization_routes import find_quantization_claim, reject_undecodable_quantization
from halo.models.families.qwen4_exp.releases import FLASH_NEXT_QUANTIZED_REFUSAL, reject_quantized_flash_next
from tests.common.models import TINY_QWEN3_CONFIG, TINY_QWEN3_MOE_CONFIG
from tests.common.quantized_checkpoints import (
    FINEGRAINED_FP8_CONFIG,
    MODELOPT_FP8_CONFIG,
    MODELOPT_MANIFEST,
    MODELOPT_NVFP4_CONFIG,
    finegrained_fp8,
    is_linear_weight,
    modelopt_fp8,
    modelopt_nvfp4,
    requantize_checkpoint,
    write_tiny_qwen3,
)
from tests.common.tiny_models import (
    TINY_DENSE_FAMILIES,
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    tiny_family_model,
    word_level_tokenizer,
)

# The roster entries a declared route admits, written out rather than read off the family specs the guard reads.
_MXFP4_FAMILIES = frozenset({"gpt_oss"})
_MODELOPT_DEQUANTIZED_FAMILIES = frozenset({"inkling2_loop_text", "inkling2_loop"})
_FROZEN_BANK_FAMILIES = frozenset({"inkling2_text", "inkling2", "muse_spark"})
_FLASH_NEXT_FAMILIES = frozenset({"qwen4_exp_text", "qwen4_exp", "qwen4_moe_text", "qwen4_moe"})
_ROSTER = {**TINY_MOE_FAMILIES, **TINY_MOE_VLM_FAMILIES, **TINY_DENSE_FAMILIES}
_HEADER_DTYPE_BITS = {"F4": 4, "F6_E2M3": 6, "F6_E3M2": 6, "F8_E4M3": 8, "BF16": 16}


def _load_whole(path: str, **kwargs):
    """The body of the whole-model loaders (single GPU, FSDP2, CP, eager EP, TP-MoE) on CPU."""
    return from_pretrained_verified(
        AutoModelForCausalLM,
        path,
        config=AutoConfig.from_pretrained(path),
        dtype=torch.bfloat16,
        device_map="cpu",
        **kwargs,
    )


def _raw_safetensors(path: str, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """A safetensors file written byte by byte, every element zero, so it can hold a dtype torch builds no tensor of."""
    header, offset = {}, 0
    for key, (dtype, shape) in tensors.items():
        size = math.prod(shape) * _HEADER_DTYPE_BITS[dtype] // 8
        header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)) + encoded + bytes(offset))


def _raw_checkpoint(directory, tensors: dict[str, tuple[str, list[int]]], quantization_config=None) -> str:
    os.makedirs(directory)
    _raw_safetensors(os.path.join(directory, "model.safetensors"), tensors)
    config = {"model_type": "qwen3"} | ({"quantization_config": quantization_config} if quantization_config else {})
    with open(os.path.join(directory, "config.json"), "w") as handle:
        json.dump(config, handle)
    return str(directory)


@pytest.fixture
def bf16_checkpoint(tmp_path) -> tuple[str, dict[str, torch.Tensor]]:
    path = str(tmp_path / "bf16")
    return path, write_tiny_qwen3(path)


def test_a_modelopt_fp8_checkpoint_is_refused_on_the_whole_model_load(bf16_checkpoint, tmp_path):
    source, _ = bf16_checkpoint
    path = requantize_checkpoint(source, str(tmp_path / "modelopt_fp8"), MODELOPT_FP8_CONFIG, modelopt_fp8)
    with pytest.raises(ValueError, match=r"modelopt.*no ModelOpt quantizer.*casts every stored code by value"):
        _load_whole(path)


def test_a_modelopt_nvfp4_checkpoint_names_the_scheme_not_a_shape_mismatch(bf16_checkpoint, tmp_path):
    source, _ = bf16_checkpoint
    path = requantize_checkpoint(source, str(tmp_path / "modelopt_nvfp4"), MODELOPT_NVFP4_CONFIG, modelopt_nvfp4)
    with pytest.raises(ValueError, match=r"NVFP4.*no ModelOpt quantizer"):
        _load_whole(path)


def test_a_modelopt_fp8_moe_is_refused_on_the_trainer_and_frozen_model_load(tmp_path):
    """The lazy EP loader hands a quantized checkpoint to this load, which the trainer path and the frozen reference
    and teacher run too."""
    source = str(tmp_path / "moe_bf16")
    torch.manual_seed(0)
    Qwen3MoeForCausalLM(Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG)).to(torch.bfloat16).save_pretrained(source)
    path = requantize_checkpoint(
        source,
        str(tmp_path / "moe_modelopt_fp8"),
        MODELOPT_FP8_CONFIG,
        modelopt_fp8,
        predicate=lambda key: is_linear_weight(key) or ".experts." in key,
    )
    with pytest.raises(ValueError, match="no ModelOpt quantizer"):
        auto_load_model(path, dtype=torch.bfloat16, device_map="cpu")


@pytest.mark.parametrize("code_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"])
def test_fp8_codes_no_config_declares_are_refused(bf16_checkpoint, tmp_path, code_dtype):
    source, _ = bf16_checkpoint
    path = requantize_checkpoint(
        source, str(tmp_path / "fp8_no_config"), None, lambda key, weight: {key: weight.to(code_dtype)}
    )
    stored = {torch.float8_e4m3fn: "F8_E4M3", torch.float8_e5m2: "F8_E5M2"}[code_dtype]
    with pytest.raises(
        ValueError,
        match=rf"stored as {stored} and config\.json declares no quantization_config\. It stores quantized tensors "
        rf"under no scheme",
    ):
        _load_whole(path)


@pytest.mark.parametrize("code", ["F4", "F6_E2M3", "F6_E3M2"])
def test_float_codes_narrower_than_fp8_no_config_declares_are_refused(tmp_path, code):
    """A 4- or 6-bit float is a code its separately stored scale decodes, as an fp8 one is; bf16 is a value."""
    weight = "model.layers.0.mlp.gate_proj.weight"
    path = _raw_checkpoint(tmp_path / code, {weight: (code, [8, 8])})
    with pytest.raises(ValueError, match=rf"stored as {code} and config\.json declares no quantization_config"):
        reject_undecodable_quantization(path)
    assert find_quantization_claim(_raw_checkpoint(tmp_path / "bf16", {weight: ("BF16", [8, 8])})) is None


def test_int8_tensors_beside_a_modelopt_manifest_are_a_claim(bf16_checkpoint, tmp_path):
    """The manifest's payload is U8 for packed 4-bit codes and I8 for int8 ones."""
    source, _ = bf16_checkpoint
    path = requantize_checkpoint(
        source, str(tmp_path / "int8_manifest"), None, lambda key, weight: {key: weight.to(torch.int8)}
    )
    with open(os.path.join(path, HF_QUANT_CONFIG_FILE), "w") as handle:
        json.dump(MODELOPT_MANIFEST, handle)
    with pytest.raises(ValueError, match=rf"stored as I8 .*{HF_QUANT_CONFIG_FILE} names 'FP8'"):
        reject_undecodable_quantization(path)


def test_an_index_naming_a_shard_this_host_lacks_is_judged_on_the_shards_it_holds(tmp_path):
    """A partial download: the load raises its own error for the missing file, so the guard reads what is there."""
    path = tmp_path / "partial"
    os.makedirs(path)
    present, missing = "model-00002-of-00002.safetensors", "model-00001-of-00002.safetensors"
    _raw_safetensors(str(path / present), {"model.layers.0.mlp.gate_proj.weight": ("BF16", [8, 8])})
    weight_map = {"model.embed_tokens.weight": missing, "model.layers.0.mlp.gate_proj.weight": present}
    with open(path / "model.safetensors.index.json", "w") as handle:
        json.dump({"metadata": {}, "weight_map": weight_map}, handle)
    with open(path / "config.json", "w") as handle:
        json.dump({"model_type": "qwen3"}, handle)
    assert find_quantization_claim(str(path)) is None


def test_a_path_neither_a_directory_nor_a_repo_id_holds_no_claim(tmp_path):
    """from_pretrained raises its own error for it."""
    assert find_quantization_claim(str(tmp_path / "no" / "such" / "checkpoint")) is None


def test_a_remote_code_checkpoint_is_judged_under_the_callers_trust(tmp_path):
    """A ModelOpt claim is judged on the family's config, which a remote-code checkpoint builds only when trusted."""
    path = str(tmp_path / "bailing")
    torch.manual_seed(0)
    tiny_family_model(TINY_MOE_FAMILIES["bailing_moe"]).save_pretrained(path)
    with open(os.path.join(path, "config.json")) as handle:
        payload = json.load(handle)
    with open(os.path.join(path, "config.json"), "w") as handle:
        json.dump({**payload, "quantization_config": MODELOPT_FP8_CONFIG}, handle)
    with pytest.raises(ValueError, match="no ModelOpt quantizer"):
        reject_undecodable_quantization(path, trust_remote_code=True)


def test_a_whole_model_load_judges_a_remote_code_checkpoint_under_the_callers_trust(tmp_path):
    """from_pretrained_verified hands the guard the trust its own load runs under, so a trusted remote-code checkpoint
    gets the scheme's refusal rather than a refusal to run its code."""
    path = str(tmp_path / "bailing")
    torch.manual_seed(0)
    tiny_family_model(TINY_MOE_FAMILIES["bailing_moe"]).save_pretrained(path)
    with open(os.path.join(path, "config.json")) as handle:
        payload = json.load(handle)
    with open(os.path.join(path, "config.json"), "w") as handle:
        json.dump({**payload, "quantization_config": MODELOPT_FP8_CONFIG}, handle)
    with pytest.raises(ValueError, match="no ModelOpt quantizer"):
        from_pretrained_verified(AutoModelForCausalLM, path, trust_remote_code=True, dtype=torch.bfloat16)


class _UntypedConfig(Qwen3MoeConfig):
    """A config class that declares no model_type, as the Bailing-line remote classes do."""

    model_type = ""


def test_a_config_naming_no_model_type_is_named_by_its_class():
    """Judged on the config alone (the policy load), a family-less config is named, never quoted as ''."""
    config = _UntypedConfig(**TINY_QWEN3_MOE_CONFIG)
    config.quantization_config = dict(MODELOPT_FP8_CONFIG)
    with pytest.raises(ValueError, match=r"^_UntypedConfig \(its config\.json names no model_type\): ") as refused:
        reject_undecodable_quantization(None, config=config)
    assert "''" not in str(refused.value)


def test_an_integer_tensor_without_a_modelopt_manifest_is_no_claim(bf16_checkpoint):
    """Packed codes read as a payload only beside the manifest: a bf16 checkpoint may store an integer buffer."""
    path, _ = bf16_checkpoint
    weights = os.path.join(path, "model.safetensors")
    save_file({**load_file(weights), "model.token_type_mask": torch.ones(8, dtype=torch.uint8)}, weights)
    assert find_quantization_claim(path) is None


def _cached_hub_snapshots(cache: str, repo_id: str, snapshots: dict[str, str]) -> None:
    """``snapshots`` (revision -> checkpoint directory) laid out as huggingface_hub's cache, ``main`` the first."""
    repo = os.path.join(cache, f"models--{repo_id.replace('/', '--')}")
    for revision, checkpoint in snapshots.items():
        shutil.copytree(checkpoint, os.path.join(repo, "snapshots", revision))
    os.makedirs(os.path.join(repo, "refs"))
    with open(os.path.join(repo, "refs", "main"), "w") as handle:
        handle.write(next(iter(snapshots)))


def test_a_cached_hub_snapshot_is_judged_at_the_revision_the_load_asks_for(bf16_checkpoint, tmp_path, monkeypatch):
    """A whole-model load names its source by Hub id, so the guard reads this host's cached snapshot of it."""
    source, _ = bf16_checkpoint
    quantized = requantize_checkpoint(source, str(tmp_path / "fp8_no_config"), None, modelopt_fp8)
    main, pinned = "a" * 40, "b" * 40
    cache = str(tmp_path / "hub")
    _cached_hub_snapshots(cache, "org/model", {main: source, pinned: quantized})
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", cache)
    assert find_quantization_claim("org/model") is None
    assert find_quantization_claim("org/model", revision=pinned) is not None
    with pytest.raises(ValueError, match="stored as F8_E4M3"):
        from_pretrained_verified(
            AutoModelForCausalLM,
            "org/model",
            config=AutoConfig.from_pretrained(source),
            revision=pinned,
            dtype=torch.bfloat16,
            device_map="cpu",
        )


def test_a_cached_hub_snapshot_is_read_for_the_fp8_scales(bf16_checkpoint, tmp_path, monkeypatch):
    """A load by Hub id reads the scales of this host's cached snapshot, as it reads the block grid there."""
    source, _ = bf16_checkpoint
    path = requantize_checkpoint(
        source, str(tmp_path / "fp8"), {**FINEGRAINED_FP8_CONFIG, "dequantize": True}, finegrained_fp8
    )
    unpaired = "model.layers.0.mlp.down_proj.weight"
    weights = os.path.join(path, "model.safetensors")
    tensors = load_file(weights)
    del tensors[f"{unpaired}_scale_inv"]
    save_file(tensors, weights, metadata={"format": "pt"})
    cache = str(tmp_path / "hub")
    _cached_hub_snapshots(cache, "org/fp8", {"c" * 40: path})
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", cache)
    with pytest.raises(ValueError, match=rf"{unpaired}: an fp8 tensor with no scale"):
        reject_undecodable_quantization("org/fp8")


def test_the_config_a_load_passes_decides_the_claim(bf16_checkpoint, tmp_path):
    """The caller's config is what transformers loads under, so its dequantize=True opens the fp8 route even where
    config.json does not ask for it."""
    source, reference = bf16_checkpoint
    path = requantize_checkpoint(source, str(tmp_path / "fp8"), FINEGRAINED_FP8_CONFIG, finegrained_fp8)
    config = AutoConfig.from_pretrained(path)
    config.quantization_config = {**FINEGRAINED_FP8_CONFIG, "dequantize": True}
    loaded = from_pretrained_verified(
        AutoModelForCausalLM, path, config=config, dtype=torch.bfloat16, device_map="cpu"
    ).state_dict()
    key = "model.layers.0.mlp.gate_proj.weight"
    stored = finegrained_fp8(key, reference[key])
    expected = dequantize_block_fp8(stored[key], stored[f"{key}_scale_inv"], (128, 128), key).float()
    assert ((loaded[key].float() - expected).norm() / expected.norm()).item() < 1e-2


def test_packed_tensors_beside_a_modelopt_manifest_are_refused_with_their_cause(bf16_checkpoint, tmp_path):
    source, _ = bf16_checkpoint
    path = requantize_checkpoint(source, str(tmp_path / "nvfp4_manifest"), None, modelopt_nvfp4)
    with open(os.path.join(path, HF_QUANT_CONFIG_FILE), "w") as handle:
        json.dump(MODELOPT_MANIFEST, handle)
    with pytest.raises(ValueError, match=rf"stored as U8 .*{HF_QUANT_CONFIG_FILE} names 'FP8'"):
        _load_whole(path)


def test_a_modelopt_manifest_beside_float_weights_loads_them(bf16_checkpoint):
    """A save of a dequantized release copies the manifest across, over weights that are floats again."""
    path, reference = bf16_checkpoint
    with open(os.path.join(path, HF_QUANT_CONFIG_FILE), "w") as handle:
        json.dump(MODELOPT_MANIFEST, handle)
    assert find_quantization_claim(path) is None
    loaded = _load_whole(path).state_dict()
    assert all(torch.equal(loaded[key], reference[key]) for key in reference if is_linear_weight(key))


@pytest.mark.parametrize("export_format", ["block_scaled", "compressed-tensors"])
def test_a_low_precision_export_is_refused_as_a_serving_artifact(bf16_checkpoint, tmp_path, export_format):
    source, _ = bf16_checkpoint
    export = str(tmp_path / "export")
    quantize_checkpoint(source, export, "mxfp8", export_format=export_format)
    with pytest.raises(
        ValueError, match=rf"quant_method '{export_format}'.*a quantize_to_lowp export was written from"
    ):
        _load_whole(export)


def _write_uneven_finegrained_fp8(tmp_path) -> str:
    """Hidden 192, a dimension of 1.5 blocks, with q_proj's second block row 64x its first, so a scale applied to the
    wrong rows shows."""
    source = str(tmp_path / "uneven_bf16")
    write_tiny_qwen3(
        source,
        hidden_size=192,
        intermediate_size=384,
        num_attention_heads=6,
        num_key_value_heads=2,
        num_hidden_layers=2,
    )
    weights = os.path.join(source, "model.safetensors")
    tensors = load_file(weights)
    tensors["model.layers.0.self_attn.q_proj.weight"][128:] *= 64
    save_file(tensors, weights, metadata={"format": "pt"})
    return requantize_checkpoint(source, str(tmp_path / "uneven_fp8"), FINEGRAINED_FP8_CONFIG, finegrained_fp8)


def test_fine_grained_fp8_is_refused_without_a_dequantize_request(tmp_path):
    """On this CPU host transformers would dequantize it, q_proj's scales on the wrong rows."""
    path = _write_uneven_finegrained_fp8(tmp_path)
    with pytest.raises(
        ValueError,
        match=r'fine-grained FP8 unless its quantization_config sets "dequantize": true.*convert_glm5_bf16\.py',
    ):
        _load_whole(path)


def test_dequantize_true_in_config_json_is_the_remedy_the_fp8_refusal_names(bf16_checkpoint, tmp_path):
    """No Halo config passes a quantization_config to the load, so the refusal's own remedy is the checkpoint's
    config.json: with "dequantize": true written there, an even block grid loads as the block-wise dequantization."""
    source, reference = bf16_checkpoint
    path = requantize_checkpoint(source, str(tmp_path / "fp8"), FINEGRAINED_FP8_CONFIG, finegrained_fp8)
    with pytest.raises(
        ValueError,
        match=r'Or add "dequantize": true to the quantization_config in its config\.json.*casts any other by value',
    ):
        _load_whole(path)
    config_file = os.path.join(path, "config.json")
    with open(config_file) as handle:
        payload = json.load(handle)
    payload["quantization_config"]["dequantize"] = True
    with open(config_file, "w") as handle:
        json.dump(payload, handle)
    loaded = _load_whole(path).state_dict()
    key = "model.layers.0.mlp.gate_proj.weight"
    stored = finegrained_fp8(key, reference[key])
    expected = dequantize_block_fp8(stored[key], stored[f"{key}_scale_inv"], (128, 128), key).float()
    assert ((loaded[key].float() - expected).norm() / expected.norm()).item() < 1e-2


@pytest.mark.parametrize(("declared", "requested"), [(False, True), (True, False)])
def test_the_callers_dequantize_decides_over_config_json(bf16_checkpoint, tmp_path, declared, requested):
    """transformers loads under the caller's loading attributes, so its dequantize overrides config.json's either way."""
    source, _ = bf16_checkpoint
    path = requantize_checkpoint(
        source, str(tmp_path / "fp8"), {**FINEGRAINED_FP8_CONFIG, "dequantize": declared}, finegrained_fp8
    )
    if requested:
        _load_whole(path, quantization_config=FineGrainedFP8Config(dequantize=True))
        return
    with pytest.raises(ValueError, match="no load decodes fine-grained FP8 unless"):
        _load_whole(path, quantization_config=FineGrainedFP8Config(dequantize=False))


def test_the_declared_block_size_sets_the_grid_the_check_reads(tmp_path):
    """96 is one block of the 128 default and one and a half of the 64 the checkpoint declares."""
    path = _raw_checkpoint(
        tmp_path / "fp8",
        {
            "model.layers.0.mlp.down_proj.weight": ("F8_E4M3", [64, 96]),
            "model.layers.0.mlp.down_proj.weight_scale_inv": ("BF16", [1, 2]),
        },
        {**FINEGRAINED_FP8_CONFIG, "weight_block_size": [64, 64], "dequantize": True},
    )
    with pytest.raises(ValueError, match="dimension 96 is neither one block nor a multiple of the 64-wide fp8 block"):
        reject_undecodable_quantization(path)


def test_a_dequantize_request_refuses_a_block_grid_transformers_misapplies(tmp_path):
    path = _write_uneven_finegrained_fp8(tmp_path)
    with pytest.raises(
        ValueError, match="dimension 192 is neither one block nor a multiple of the 128-wide fp8 block"
    ):
        _load_whole(path, quantization_config=FineGrainedFP8Config(dequantize=True))


def test_a_dequantize_request_on_an_even_grid_decodes_every_block(bf16_checkpoint, tmp_path):
    """The route the DeepSeek-V4 converter takes, scored against the block-wise dequantization."""
    source, reference = bf16_checkpoint
    path = requantize_checkpoint(source, str(tmp_path / "fp8"), FINEGRAINED_FP8_CONFIG, finegrained_fp8)
    loaded = _load_whole(path, quantization_config=FineGrainedFP8Config(dequantize=True)).state_dict()
    for key in filter(is_linear_weight, reference):
        stored = finegrained_fp8(key, reference[key])
        expected = dequantize_block_fp8(stored[key], stored[f"{key}_scale_inv"], (128, 128), key).float()
        relerr = ((loaded[key].float() - expected).norm() / expected.norm()).item()
        assert relerr < 1e-2, f"{key}: relerr {relerr} against the block-wise dequantization"


def test_the_reward_scorer_refuses_fine_grained_fp8_on_a_gpu_host(tmp_path, monkeypatch):
    """On an SM 8.9+ host transformers keeps FP8Linear, whose float8 weight the scorer's dtype cast read by value."""
    source = str(tmp_path / "rm_bf16")
    torch.manual_seed(0)
    config = Qwen3Config(**TINY_QWEN3_CONFIG, num_labels=1, pad_token_id=0)
    Qwen3ForSequenceClassification(config).to(torch.bfloat16).save_pretrained(source)
    word_level_tokenizer(("hello", "world")).save_pretrained(source)
    path = requantize_checkpoint(source, str(tmp_path / "rm_fp8"), FINEGRAINED_FP8_CONFIG, finegrained_fp8)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args, **_kwargs: (9, 0))
    with pytest.raises(ValueError, match="FP8Linear"):
        load_reward_model(path, "sdpa", 64, "cpu", "bfloat16", trust_remote_code=False)


@pytest.mark.parametrize("mxfp8_layers", [frozenset(range(6)), inkling2_release.TINY_INKLING2_MXFP8_LAYERS])
def test_a_frozen_reference_refuses_a_packed_inkling2_release(tmp_path, monkeypatch, mxfp8_layers):
    """The policy refuses the release without frozen_quantized_experts; a reference or teacher load read an all-MXFP8
    one (the -MXFP8 sibling's layout) as raw codes, and failed a mixed one on its NVFP4 shapes."""
    monkeypatch.setattr(inkling2_release, "TINY_INKLING2_MXFP8_LAYERS", mxfp8_layers)
    release = str(tmp_path / "release")
    inkling2_release.write_tiny_inkling2_release(release, str(tmp_path / "reference"))
    with pytest.raises(ValueError, match=r"no ModelOpt quantizer.*frozen_quantized_experts: true keeps"):
        load_frozen_auxiliary_model(release, dtype=torch.bfloat16, trust_remote_code=False, download_tag=None)


def test_a_text_config_without_the_claim_still_reads_the_checkpoints(tmp_path):
    """A text-only load passes the text sub-config, which carries no quantization_config."""
    release = str(tmp_path / "release")
    inkling2_release.write_tiny_inkling2_release(release, str(tmp_path / "reference"))
    claim = find_quantization_claim(release, config=AutoConfig.from_pretrained(release).text_config)
    assert claim is not None and claim.method == "modelopt"


_SCHEMES = {
    "bitsandbytes": {"quant_method": "bitsandbytes", "load_in_4bit": True},
    "mxfp4": {"quant_method": "mxfp4"},
    "modelopt_fp8": MODELOPT_FP8_CONFIG,
    "modelopt_nvfp4": MODELOPT_NVFP4_CONFIG,
    "fp8": FINEGRAINED_FP8_CONFIG,
    "fp8_dequantize": {**FINEGRAINED_FP8_CONFIG, "dequantize": True},
    "compressed_tensors": {"quant_method": "compressed-tensors"},
    "block_scaled": {"quant_method": "block_scaled"},
    "gptq": {"quant_method": "gptq", "bits": 4},
}


def _admits(scheme: str, family: str) -> bool:
    if family in _FLASH_NEXT_FAMILIES:
        return False
    if scheme in ("bitsandbytes", "fp8_dequantize"):
        return True
    if scheme == "mxfp4":
        return family in _MXFP4_FAMILIES
    return scheme.startswith("modelopt") and family in _MODELOPT_DEQUANTIZED_FAMILIES


def test_every_family_takes_exactly_its_declared_routes(subtests):
    """Judged off each family's own config, the composites' text towers included."""
    for family_name, family in _ROSTER.items():
        config = family.build({}).config
        for scheme, settings in _SCHEMES.items():
            with subtests.test(family=family_name, scheme=scheme):
                claimed = copy.deepcopy(config)
                claimed.quantization_config = dict(settings)
                if _admits(scheme, family_name):
                    reject_undecodable_quantization(None, config=claimed)
                    continue
                with pytest.raises(ValueError) as refused:
                    reject_undecodable_quantization(None, config=claimed)
                names_frozen_banks = "frozen_quantized_experts" in str(refused.value)
                assert names_frozen_banks == (scheme.startswith("modelopt") and family_name in _FROZEN_BANK_FAMILIES)
                assert (FLASH_NEXT_QUANTIZED_REFUSAL in str(refused.value)) == (family_name in _FLASH_NEXT_FAMILIES)


@pytest.mark.parametrize("family", sorted(_FLASH_NEXT_FAMILIES))
def test_the_guard_refuses_a_quantized_flash_next_config_as_its_family_patches_do(family):
    """The policy load's guard runs before the family patches, so it gives their refusal: the fp8 route's own remedy,
    "dequantize": true, decodes the experts and leaves the host n-gram table's stored parts unscaled."""
    for settings in (FINEGRAINED_FP8_CONFIG, {**FINEGRAINED_FP8_CONFIG, "dequantize": True}):
        config = copy.deepcopy(_ROSTER[family].build({}).config)
        config.quantization_config = dict(settings)
        with pytest.raises(ValueError) as guard:
            reject_undecodable_quantization(None, config=config)
        with pytest.raises(ValueError) as patches:
            reject_quantized_flash_next(config)
        for refusal in (guard, patches):
            assert FLASH_NEXT_QUANTIZED_REFUSAL in str(refusal.value)
        assert '"dequantize": true does not help' in FLASH_NEXT_QUANTIZED_REFUSAL


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
