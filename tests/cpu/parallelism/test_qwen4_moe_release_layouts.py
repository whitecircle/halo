#!/usr/bin/env python
"""Qwen4's tiny release (``tests/common/qwen4_moe_release.json``) under EP, expert TP and FSDP2 on gloo ranks: each rank
holds its slice of the released expert banks, the gathered save writes the release's text tower back byte for byte in
the released schema, and an FSDP2 step averages the two ranks' gradients as stock computes them."""

import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from halo.checkpoint.parallel.ep import save_ep_gathered_checkpoint
from halo.checkpoint.parallel.save import save_fsdp2_checkpoint
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.distributed.mesh import build_dp_mesh
from halo.models.moe.expert_layout import to_hub_expert_tensors
from halo.models.moe.family_specs import QWEN4_EXP
from tests.common.checkpoint_io import safetensors_state_dict, save_context
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import make_parallelism_config
from tests.common.qwen4_moe import (
    TEXT_TOWER_PREFIX,
    build_tiny_qwen4_release,
    load_tiny_release_text,
    release_row,
    text_export_problems,
)
from tests.common.qwen4_moe_release import TEXT_SIZES, grad_summary, load_record, release_tensors

# (ep_size, expert_tp_size): each fills one 2- or 4-rank domain, as single-domain EP requires.
LAYOUTS = {"ep2": (2, 1), "etp2": (1, 2), "ep2_etp2": (2, 2)}
LEARNING_RATE = 0.1
# The rows each FSDP2 rank trains on, recorded with stock's gradients.
FSDP2_ROWS = ("single", "document_0")
GRAD_BAND = 2e-3


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> Path:
    return build_tiny_qwen4_release(tmp_path_factory.mktemp("qwen4_release"))


def _rank_slice(banks: dict[str, torch.Tensor], path: str, layer) -> dict[str, torch.Tensor]:
    """The released banks of the EP layer at ``path`` as this rank holds them: its experts, its share of each
    expert's intermediate units."""
    prefix = f"{TEXT_TOWER_PREFIX}{path.removeprefix('model.')}.experts."
    gate_up, down = banks[f"{prefix}gate_up_proj"], banks[f"{prefix}down_proj"]
    gate, up = gate_up.chunk(2, dim=1)
    width = gate.shape[1] // layer.expert_tp_size
    units = slice(layer.expert_tp_rank * width, (layer.expert_tp_rank + 1) * width)
    experts = slice(layer.expert_start, layer.expert_end)
    return {
        "experts.gate_up_proj": torch.cat([gate[experts, units], up[experts, units]], dim=1),
        "experts.down_proj": down[experts, :, units],
    }


def _layout_worker(rank: int, release: str, out: str, ep_size: int, expert_tp_size: int, verdicts: str) -> None:
    world = ep_size * expert_tp_size
    model = load_tiny_release_text(Path(release), torch.bfloat16)
    ep_config = EPConfig(
        ep_size=ep_size,
        expert_tp_size=expert_tp_size,
        stage_world_size=world,
        nvlink_domain_size=world,
        use_grouped_gemm=False,
        experts_fsdp_managed=False,
    )
    apply_ep_layers(model, ep_config)
    banks = release_tensors()
    layers = named_ep_layers(model)
    off = []
    for path, layer in layers:
        held = to_hub_expert_tensors(QWEN4_EXP.expert_layout, dict(layer.expert_named_params()), device="cpu")
        off += [
            f"{path}.{name}"
            for name, tensor in _rank_slice(banks, path, layer).items()
            if not torch.equal(held[name], tensor)
        ]
    pc = make_parallelism_config(
        world_size=world, gpus_per_node=world, rank=rank, ep_size=ep_size, expert_tp_size=expert_tp_size
    )
    save_ep_gathered_checkpoint(save_context(model, pc, has_ep_layers=True, is_save_rank=rank == 0), out)
    Path(verdicts, f"{rank}.json").write_text(json.dumps({"layers": len(layers), "off": off}))


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_each_rank_holds_its_slice_and_the_gathered_save_writes_the_release(release, tmp_path, layout):
    ep_size, expert_tp_size = LAYOUTS[layout]
    out, verdicts = tmp_path / "out", tmp_path / "verdicts"
    verdicts.mkdir()
    run_gloo_ranks(
        _layout_worker, ep_size * expert_tp_size, str(release), str(out), ep_size, expert_tp_size, str(verdicts)
    )

    for verdict in sorted(verdicts.iterdir()):
        held = json.loads(verdict.read_text())
        assert held["layers"] == TEXT_SIZES["num_hidden_layers"], f"rank {verdict.stem}: not every block took EP"
        assert not held["off"], f"rank {verdict.stem} holds another slice: {held['off'][:4]}"
    assert text_export_problems(out) == []


def _fsdp2_worker(rank: int, release: str, out: str, expected_path: str) -> None:
    model = load_tiny_release_text(Path(release), torch.float32)
    apply_fsdp2_per_layer(
        model,
        build_dp_mesh(dist.get_world_size(), device_type="cpu"),
        mixed_precision_policy(torch.float32, fp32_reduce=False, cast_forward_inputs=True),
        False,
        IdentityParamSet(),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    row = release_row(FSDP2_ROWS[rank])
    model(**row, labels=row["input_ids"], use_cache=False).loss.backward()
    optimizer.step()
    # Saved before any forward, which would leave each layer's gathered weights registered in place of its shards.
    save_fsdp2_checkpoint(
        save_context(model, toolkit_fsdp2=True, is_save_rank=rank == 0, training_checkpoint=True), out
    )
    with torch.no_grad():
        expected = model.eval()(**release_row("single"), use_cache=False).logits
    if rank == 0:
        torch.save(expected, expected_path)


def test_an_fsdp2_step_on_two_ranks_averages_their_gradients_as_stock_computes_them(release, tmp_path):
    """The step's move of each weight is the learning rate times the mean of stock's two gradients, and the save
    reloads into the trained model."""
    out, expected_path = tmp_path / "out", tmp_path / "expected.pt"
    run_gloo_ranks(_fsdp2_worker, len(FSDP2_ROWS), str(release), str(out), str(expected_path))

    saved = safetensors_state_dict(out)
    released = {
        ("model." + key.removeprefix(TEXT_TOWER_PREFIX)) if key.startswith(TEXT_TOWER_PREFIX) else key: tensor
        for key, tensor in release_tensors().items()
    }
    summaries = [load_record()["outputs"][row]["grads"] for row in FSDP2_ROWS]
    off = {}
    for name in summaries[0]:
        assert saved[name].dtype == torch.float32, "premise: the step's move survives the save"
        assert saved[name].shape == released[name].shape, f"{name} was saved as one rank's shard"
        moved = (saved[name] - released[name].float()) / -LEARNING_RATE
        band = GRAD_BAND * sum(summary[name][0] for summary in summaries) / 2 + 1e-6
        expected = [sum(summary[name][1 + i] for summary in summaries) / 2 for i in range(2)]
        if any(abs(a - b) > band for a, b in zip(grad_summary(name, moved)[1:], expected, strict=True)):
            off[name] = (grad_summary(name, moved)[1:], expected)
    assert not off, f"{len(off)} weights moved off the mean gradient: {dict(list(off.items())[:3])}"

    reloaded = load_tiny_release_text(out, torch.float32)
    with torch.no_grad():
        logits = reloaded.eval()(**release_row("single"), use_cache=False).logits
    assert torch.equal(logits, torch.load(expected_path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
