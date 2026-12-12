#!/usr/bin/env python
"""Offline GRPO's forwards on image rows: the chunked log-probs and their gradients, vision tower included, match the
full-logits forward on a collated image batch; a two-rank FSDP2 step with one image rank and one text rank reduces the
tower to the image rank's gradient over the world; a batch the per-row path would cut, or one holding no image where
the reduces cannot pair, is refused."""

import copy
import json
import math
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from accelerate import PartialState
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy

from halo.data.collators.offline_grpo import OfflineGRPOVLMDataCollatorWithPadding
from halo.distributed import fsdp
from halo.distributed.fsdp import IdentityParamSet
from halo.entrypoints import data_setup
from halo.entrypoints.data_setup import apply_vision_options
from halo.models.introspection.module_tree import embedding_module, media_module_names
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.composite_rows import composite_model_and_rows
from tests.common.gloo import run_gloo_ranks
from tests.common.offline_grpo_vlm import VLM_PROCESSOR, image_group, noise_image, qwen3_vl_policy, vlm_rows
from tests.common.tiny_processors import tiny_processor

PartialState(cpu=True)

# fp32 on CPU: the two paths differ only in summation order.
_TOL = 1e-4
_TAIL = 3


class _Scorer(LogprobScoringMixin):
    """What the chunked path reads off a trainer."""

    temperature = 1.0
    accelerator = SimpleNamespace(unwrap_model=lambda module: module)


def _batches(processor, *groups: list[bool]) -> list[dict]:
    """One collated batch per entry of ``groups``, each holding the first row of every group it lists."""
    collator = OfflineGRPOVLMDataCollatorWithPadding(
        pad_token_id=processor.tokenizer.pad_token_id, processor=processor
    )
    batches = []
    for images in groups:
        rows = vlm_rows(processor, [image_group(noise_image(0) if image else None) for image in images])
        batches.append(collator([rows[2 * index] for index in range(len(images))]))
    return batches


@pytest.fixture(autouse=True)
def _datasets_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _with_right_tail(ids, mask, keep, vision_inputs):
    """The row as a wider batch leaves it: ``_TAIL`` pad columns after its completion."""
    pad = (0, _TAIL)
    vision_inputs = {
        key: F.pad(value, pad) if value.shape[:2] == ids.shape else value for key, value in vision_inputs.items()
    }
    return F.pad(ids, pad), F.pad(mask, pad), keep + _TAIL, vision_inputs


def _full_logps(model, ids, mask, keep, vision_inputs):
    host = SimpleNamespace(_scores_full_logits=True)
    return OfflineGRPOTrainer._get_per_token_logps(host, model, ids, mask, keep, vision_inputs)


def _logps_and_grads(score, model, ids, mask, keep, vision_inputs):
    model.zero_grad(set_to_none=True)
    logps = score(model, ids, mask, keep, vision_inputs)
    completion = mask[:, -keep:].bool()
    (logps * completion).sum().backward()
    grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    return logps.detach().masked_fill(~completion, 0.0), grads


def _chunked_logps(model, ids, mask, keep, vision_inputs):
    return _Scorer()._chunked_completion_logps(model, ids, mask, keep, vision_inputs=vision_inputs)[0]


def _assert_paths_agree(model, ids, mask, keep, vision_inputs):
    towers = tuple(f"{tower}." for tower in media_module_names(model))
    full, full_grads = _logps_and_grads(_full_logps, model, ids, mask, keep, vision_inputs)
    chunked, chunked_grads = _logps_and_grads(_chunked_logps, model, ids, mask, keep, vision_inputs)
    torch.testing.assert_close(chunked, full, atol=_TOL, rtol=0.0)
    assert chunked_grads.keys() == full_grads.keys()
    assert any(name.startswith(towers) for name in full_grads), "the tower took no gradient"
    for name, grad in full_grads.items():
        torch.testing.assert_close(chunked_grads[name], grad, atol=_TOL, rtol=_TOL, msg=name)


def _scoring_inputs(batch: dict):
    return OfflineGRPOTrainer._joined_rows(batch)


def test_a_dense_image_row_scores_as_its_full_forward():
    """One row takes the per-row path, which trims its pad tail and the per-token types with it."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    (batch,) = _batches(processor, [True])
    _assert_paths_agree(model, *_with_right_tail(*_scoring_inputs(batch)))


def test_a_gemma4_dense_image_row_keeps_its_bidirectional_vision_block():
    """Its vision block reads the per-token types; without them the image would attend causally, and the paths would
    still agree. So the full forward without them must differ."""
    torch.manual_seed(0)
    model, image_row, _ = composite_model_and_rows("gemma4")
    model.config.get_text_config().use_bidirectional_attention = "vision"
    ids, mask = image_row["input_ids"], image_row["attention_mask"]
    vision_inputs = {key: image_row[key] for key in ("pixel_values", "image_position_ids")}
    vision_inputs["mm_token_type_ids"] = (ids == model.config.image_token_id).long()
    scoring = _with_right_tail(ids, mask, ids.size(1) - 1, vision_inputs)
    _assert_paths_agree(model, *scoring)
    with torch.no_grad():
        causal = {key: value for key, value in scoring[3].items() if key != "mm_token_type_ids"}
        assert not torch.allclose(_full_logps(model, *scoring), _full_logps(model, *scoring[:3], causal), atol=_TOL)


def test_a_batch_of_an_image_row_and_a_text_row_scores_as_its_full_forward():
    """Two rows under sdpa take the batched path, one forward for the whole batch."""
    processor = tiny_processor(VLM_PROCESSOR)
    (batch,) = _batches(processor, [True, False])
    _assert_paths_agree(qwen3_vl_policy(processor), *_scoring_inputs(batch))


def _completion_logps_per_row(model, batch: dict) -> list[torch.Tensor]:
    with torch.no_grad():
        logps = _full_logps(model, *_scoring_inputs(batch))
    completion = batch["completion_attention_mask"].bool()
    return [logps[row][completion[row]] for row in range(completion.size(0))]


@pytest.mark.parametrize(
    "groups",
    [
        pytest.param([image_group(noise_image(0)), image_group(text="Describe the image . " * 8)], id="beside_text"),
        pytest.param([image_group(noise_image(0)), image_group(noise_image(1))], id="two_images"),
    ],
)
def test_each_row_of_an_image_batch_scores_as_it_does_alone(groups):
    """The collator pads every row's per-token types on the side its ids pad, and hands each row its own images: either
    slip moves a row's log-probs in a batch while the stored ids still match."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor).eval()
    collator = OfflineGRPOVLMDataCollatorWithPadding(
        pad_token_id=processor.tokenizer.pad_token_id, processor=processor
    )
    rows = vlm_rows(processor, groups)
    first_rows = [rows[2 * index] for index in range(len(groups))]
    batched = _completion_logps_per_row(model, collator(first_rows))
    for row, logps in zip(first_rows, batched, strict=True):
        (alone,) = _completion_logps_per_row(model, collator([row]))
        torch.testing.assert_close(logps, alone, atol=_TOL, rtol=0.0)


def test_an_image_batch_cut_per_row_is_refused():
    """The construction refusal's backstop: the per-row path never gets a single row's pixels wrong."""
    processor = tiny_processor(VLM_PROCESSOR)
    (batch,) = _batches(processor, [True, True])
    ids, mask, keep, vision_inputs = _scoring_inputs(batch)
    with pytest.raises(RuntimeError, match="cannot be cut per row"):
        _Scorer()._chunked_completion_logps(
            qwen3_vl_policy(processor), ids, mask, keep, 1, vision_inputs=vision_inputs
        )


def test_a_batch_holding_no_image_is_refused_through_the_chunked_path(monkeypatch):
    """The chunked path calls the model with keywords, so the pre-hook sees that the batch holds no pixels. One process
    stands in for the data-parallel axis, whose mesh is all the refusal reads of it."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    image_batch, text_batch = _batches(processor, [True], [False])
    embedding_module(model, "input").requires_grad_(False)
    apply_vision_options(
        SimpleNamespace(freeze_vision_tower=False, min_pixels=None, max_pixels=None, images_field="images"),
        model,
        SimpleNamespace(use_peft=False, lora_target_modules=None),
        None,
        is_vlm=True,
        dataset=None,
    )
    wide_mesh = SimpleNamespace(mesh_info=SimpleNamespace(mesh=SimpleNamespace(size=lambda: 2)))
    monkeypatch.setattr(data_setup, "fsdp2_param_groups", lambda model: [wide_mesh])
    with pytest.raises(ValueError, match="This rank's batch holds no image"):
        _chunked_logps(model, *_scoring_inputs(text_batch))
    assert _chunked_logps(model, *_scoring_inputs(image_batch)).isfinite().all()


def _image_text_worker(rank: int, out: str, batches: list[dict]) -> None:
    """Rank 0 scores the image batch, rank 1 the text one, both on the chunked path."""
    processor = tiny_processor(VLM_PROCESSOR)
    model = qwen3_vl_policy(processor)
    reference = copy.deepcopy(model)
    _, single = _logps_and_grads(_chunked_logps, reference, *_scoring_inputs(batches[0]))
    del reference
    towers = tuple(f"{tower}." for tower in media_module_names(model))
    fsdp.apply_fsdp2_per_layer(
        model,
        init_device_mesh("cpu", (2,), mesh_dim_names=("dp_shard",)),
        MixedPrecisionPolicy(),
        False,
        IdentityParamSet(),
    )
    ids, mask, keep, vision_inputs = _scoring_inputs(batches[rank])
    logps = _chunked_logps(model, ids, mask, keep, vision_inputs)
    (logps * mask[:, -keep:]).sum().backward()
    fsdp.complete_fsdp2_post_backward(fsdp.fsdp2_param_groups(model))
    worst, compared, expected_scale = 0.0, 0, 0.0
    for name, param in model.named_parameters():
        if not name.startswith(towers):
            continue
        expected = single[name] / dist.get_world_size()
        error = float((param.grad.full_tensor() - expected).abs().max() / (expected.abs().max() + 1e-9))
        worst = max(worst, error if math.isfinite(error) else math.inf)
        expected_scale = max(expected_scale, float(expected.abs().max()))
        compared += 1
    with open(f"{out}.{rank}", "w") as handle:
        json.dump({"compared": compared, "worst": worst, "expected_scale": expected_scale}, handle)


def test_an_image_rank_and_a_text_rank_reduce_the_tower_to_the_image_gradient_over_the_world(tmp_path):
    processor = tiny_processor(VLM_PROCESSOR)
    batches = _batches(processor, [True], [False])
    out = str(tmp_path / "rank")
    run_gloo_ranks(_image_text_worker, 2, out, batches)
    for rank in range(2):
        result = json.loads((tmp_path / f"rank.{rank}").read_text())
        assert result["compared"], "no tower parameter was compared"
        assert result["expected_scale"] > 0, "the image rank's tower took no gradient to compare against"
        assert result["worst"] < 1e-5, result


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
