#!/usr/bin/env python
"""``mistralai/Mistral-Small-4-119B-2603``, the static-FP8 release, lazily loaded at EP=8 with no bf16 copy:

- every tensor the model holds, the EP layers gathered, equals what ``convert_mistral4_bf16.py`` writes for it from the
  release, bit for bit (its decode run on the release's own tensors, one at a time, on rank 0),
- the loaded config no longer claims FP8,
- a repeated forward on a fixed batch gives the same loss, and each rank's host RAM high-water mark is reported.

The loss against a load of the converted bf16 copy is not run here: that copy is 238 GB.

    torchrun --nproc_per_node=8 tests/gpu/parallelism/ep/test_mistral4_static_fp8_ep8.py
"""

import resource

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer

from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.checkpoint.tools.fp8_dequant import static_fp8_rules
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.lazy_plan import is_lazy_loadable
from halo.model_loading.parallel.loader import load_distributed_model
from halo.runtime.dtensor import full_cpu_tensor
from tests.common.distributed import world_all
from tests.common.ep_reference import fixed_chat_batch
from tests.common.harness import gpu_test_main
from tests.common.memory import cleanup_memory
from tests.common.models import MISTRAL3_119B_MOE
from tests.common.rank_log import log, log_all
from tests.common.static_fp8 import release_key

EP_SIZE = 8
SEQ_LEN = 128
# The release's consolidated (Mistral-format) shards repeat every weight, and its README images feed no loader.
_RELEASE_FILES = {"ignore_patterns": ["*/*", "consolidated*"]}


def _peak_host_rss_gb() -> float:
    """This process's host RAM high-water mark (Linux reports ``ru_maxrss`` in KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _world_max(value: float, device) -> float:
    t = torch.tensor([value], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _loss(model, batch) -> float:
    input_ids, attention_mask, labels = batch
    model.eval()
    with torch.no_grad():
        return model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False).loss.item()


class _Converted:
    """Rank 0's view of the converter's output, computed from the release one tensor at a time."""

    def __init__(self, local_dir: str):
        self._dir = local_dir
        self._weight_map = resolve_checkpoint_weights(local_dir).require_safetensors("checkpoint").weight_map
        self._rules = static_fp8_rules(local_dir)
        self._handles: dict = {}

    def _read(self, key: str) -> torch.Tensor:
        shard = self._weight_map[key]
        if shard not in self._handles:
            self._handles[shard] = safe_open(f"{self._dir}/{shard}", framework="pt", device="cpu")
        return self._handles[shard].get_tensor(key)

    def expected(self, model_key: str) -> torch.Tensor | None:
        key = release_key(model_key)
        if key not in self._weight_map:
            return None
        scale = f"{key}{self._rules.scale_suffix}"
        return self._rules.convert(key, self._read(key), self._read(scale) if scale in self._weight_map else None)


def _mismatches(converted: _Converted | None, tensors: dict) -> list[str]:
    bad = []
    for key, tensor in tensors.items():
        expected = converted.expected(key)
        if expected is None:
            bad.append(f"{key}: not in the release")
        elif expected.shape != tensor.shape or not torch.equal(expected, tensor.to(expected.dtype)):
            bad.append(f"{key}: differs from the converter's output")
    return bad


@gpu_test_main(exact_world_size=EP_SIZE, prefix="mistral4_static_fp8_ep8")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    if ctx.rank == 0:
        snapshot_download(MISTRAL3_119B_MOE, **_RELEASE_FILES)
    ctx.barrier()
    local_dir = snapshot_download(MISTRAL3_119B_MOE, **_RELEASE_FILES)
    checks["lazy_gate_admits_the_release"] = is_lazy_loadable(local_dir)

    baseline_gb = _peak_host_rss_gb()
    # The snapshot's directory: resolving the hub id would also want the consolidated shards this test skips.
    model, _ = load_distributed_model(
        model_name_or_path=local_dir,
        parallelism_config=ParallelismConfig(ep_size=EP_SIZE),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_liger_kernel=False,
        trust_remote_code=False,
    )
    peak_gb = _peak_host_rss_gb()
    log_all(f"host RAM high-water mark: {baseline_gb:.2f} GB before the load, {peak_gb:.2f} GB after")
    metrics["peak_host_rss_gb_max_rank"] = _world_max(peak_gb, ctx.device)
    metrics["load_host_rss_growth_gb_max_rank"] = _world_max(peak_gb - baseline_gb, ctx.device)
    checks["config_no_longer_claims_fp8"] = getattr(model.config, "quantization_config", None) is None

    tokenizer = AutoTokenizer.from_pretrained(local_dir)
    batch = fixed_chat_batch(tokenizer, SEQ_LEN, ctx.device, broadcast=True)
    ep_loss = _loss(model, batch)
    metrics["ep8_loss"] = ep_loss
    checks["repeated_forward_is_deterministic"] = _loss(model, batch) == ep_loss

    converted = _Converted(local_dir) if ctx.rank == 0 else None
    mismatches: list[str] = []
    compared = 0
    layers = named_ep_layers(model)
    inside = tuple(f"{name}." for name, _ in layers)
    for name, layer in layers:
        gathered = layer.gather_layer_state_dict(name, retain=ctx.rank == 0)
        if ctx.rank == 0:
            mismatches += _mismatches(converted, gathered)
            compared += len(gathered)
        del gathered
    for key, param in model.named_parameters():
        if key.startswith(inside):
            continue
        tensor = full_cpu_tensor(param.data)
        if ctx.rank == 0:
            mismatches += _mismatches(converted, {key: tensor})
            compared += 1
        del tensor
    verdict = [(mismatches, compared)]
    dist.broadcast_object_list(verdict, src=0)
    mismatches, compared = verdict[0]
    metrics["tensors_compared"] = compared
    if mismatches:
        log(f"{len(mismatches)} of {compared} tensor(s) differ, e.g. {mismatches[:4]}")
    checks["every_tensor_equals_the_converters_output"] = bool(layers) and compared > 0 and not mismatches
    del model, layers
    cleanup_memory()
    checks = {name: world_all(ok, ctx.device) for name, ok in checks.items()}
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
