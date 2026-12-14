"""The logits a model returns through Halo's scoped Liger cross-entropy, whose kernel writes into the plane it scores.
Run under ``TRITON_INTERPRET=1`` in a fresh process, each plane handed to the patch as a CUDA tensor so it takes
Liger's branch; every check compares against a forward that ran no cross-entropy, or against torch's."""

from __future__ import annotations

import importlib
import math

import torch
from datasets import Dataset
from transformers import PreTrainedModel
from transformers.loss import loss_utils
from trl import SFTConfig
from trl.trainer.utils import entropy_from_logits

from halo.model_loading.liger import cross_entropy as scoped
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.fake_cuda import CudaLike
from tests.common.offline_grpo import make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MOE_FAMILIES, TinyFamily, tiny_family_model

VOCAB = 512
_ROWS, _LENGTH, _PROMPT = 2, 16, 4
# Inkling-2-Mini's head casts to fp32 and softcaps; Ling 2.0's casts and hands its loss the logits positionally; Qwen3
# returns bf16 logits, which the loss's upcast copies, and fp32 ones in an fp32 run.
CASES: dict[str, tuple[TinyFamily, torch.dtype]] = {
    "inkling2_loop_text/bf16": (TINY_MOE_FAMILIES["inkling2_loop_text"], torch.bfloat16),
    "bailing_moe/bf16": (TINY_MOE_FAMILIES["bailing_moe"], torch.bfloat16),
    "qwen3/bf16": (TINY_DENSE_FAMILY, torch.bfloat16),
    "qwen3/fp32": (TINY_DENSE_FAMILY, torch.float32),
}
FP32_LOGIT_CASES = ("inkling2_loop_text/bf16", "bailing_moe/bf16", "qwen3/fp32")
# bf16 parameters round the two kernels' fp32 gradients apart.
_GRAD_RTOL = {torch.bfloat16: 1e-2, torch.float32: 1e-5}
_LIGER_OPS = importlib.import_module("liger_kernel.ops.cross_entropy")
_KERNEL_FORWARD = _LIGER_OPS.cross_entropy_forward

# The storages of the planes the patch was handed and of those Liger's kernel scored, in call order.
_handed: list[int] = []
_scored: list[int] = []


def _cuda_branch(input, target, *args, **kwargs):
    _handed.append(input.untyped_storage().data_ptr())
    return scoped.liger_cross_entropy(input.as_subclass(CudaLike), target, *args, **kwargs).as_subclass(torch.Tensor)


def _recording_kernel_forward(_input, *args, **kwargs):
    _scored.append(_input.untyped_storage().data_ptr())
    return _KERNEL_FORWARD(_input, *args, **kwargs)


def patch_on_cpu(*, tracked: bool = True) -> None:
    """The shipped patch, its cross-entropy handed each CPU plane as a CUDA one, Liger's kernel forward recorded.
    ``tracked=False`` puts back the loss property transformers ships: the negative control."""
    scoped.patch_loss_utils_cross_entropy()
    loss_utils.nn.functional.__dict__["_overrides"]["cross_entropy"] = _cuda_branch
    _LIGER_OPS.cross_entropy_forward = _recording_kernel_forward
    if not tracked:
        PreTrainedModel.loss_function = scoped._UPSTREAM_LOSS_FUNCTION


def _model(family: TinyFamily, dtype: torch.dtype) -> PreTrainedModel:
    torch.manual_seed(0)
    model = tiny_family_model(family, overrides={"vocab_size": VOCAB})
    with torch.no_grad():
        # Peaked rows, so the model's distribution and the near-uniform one of a gradient plane lie far apart.
        model.get_output_embeddings().weight.mul_(40.0)
    return model.to(dtype).train()


@torch.no_grad()
def _greedy_rows(model: PreTrainedModel) -> torch.Tensor:
    """Rows the model continues greedily, so its own token accuracy on them is near 1."""
    rows = torch.randint(3, VOCAB, (_ROWS, 1))
    while rows.size(1) < _LENGTH:
        rows = torch.cat([rows, model(input_ids=rows, use_cache=False).logits[:, -1:].argmax(-1)], dim=1)
    return rows


def _loss_and_grads(model, rows, labels, *, liger: bool) -> tuple[torch.Tensor, dict, torch.Tensor]:
    loss_utils.nn = scoped._LOSS_UTILS_NN if liger else torch.nn
    model.zero_grad(set_to_none=True)
    items = (labels[:, 1:] != -100).sum()
    out = model(input_ids=rows, labels=labels, use_cache=False, num_items_in_batch=items)
    out.loss.backward()
    grads = {name: p.grad.float().clone() for name, p in model.named_parameters() if p.grad is not None}
    return out.loss.detach().float(), grads, out.logits.detach()


def _scored_plane_findings(what: str, logits: torch.Tensor) -> list[str]:
    """Liger ran once, on a copy of fp32 logits the forward returns, and on the upcast's own plane of 16-bit ones."""
    if len(_scored) != 1:
        return [f"{what} ran Liger's kernel {len(_scored)} times"]
    if logits.dtype == torch.float32 and _scored[0] == logits.untyped_storage().data_ptr():
        return [f"{what}: Liger scored the model's own fp32 logits"]
    if logits.dtype != torch.float32 and _scored != _handed:
        return [f"{what}: Liger scored a copy of the plane the upcast built"]
    return []


def _case_findings(name: str, family: TinyFamily, dtype: torch.dtype) -> list[str]:
    findings = []
    model = _model(family, dtype)
    rows = _greedy_rows(model)
    labels = rows.masked_fill(torch.arange(_LENGTH) < _PROMPT, -100)
    with torch.no_grad():
        clean = model(input_ids=rows, use_cache=False).logits
    torch_loss, torch_grads, _ = _loss_and_grads(model, rows, labels, liger=False)
    _handed.clear()
    _scored.clear()
    loss, grads, logits = _loss_and_grads(model, rows, labels, liger=True)
    if not torch.equal(logits, clean):
        findings.append(f"{name}: the training forward's logits are not a forward's without labels")
    if not torch.allclose(loss, torch_loss, rtol=1e-6, atol=0):
        findings.append(f"{name}: loss {loss.item()} against torch's {torch_loss.item()}")
    err = math.sqrt(sum(((grads[k] - torch_grads[k]) ** 2).sum() for k in torch_grads))
    norm = math.sqrt(sum((g**2).sum() for g in torch_grads.values()))
    if set(grads) != set(torch_grads) or err > _GRAD_RTOL[dtype] * norm:
        findings.append(f"{name}: gradients {err / norm:.3g} apart from torch's")
    findings += _scored_plane_findings(f"{name}: the training forward", logits)
    model.eval()
    with torch.no_grad():
        clean = model(input_ids=rows, use_cache=False).logits
        _handed.clear()
        _scored.clear()
        evaluated = model(input_ids=rows, labels=labels, use_cache=False).logits
    # Under no gradient the kernel still zeroes the rows whose shifted label is ignored, in the plane it scores.
    if not torch.equal(evaluated, clean):
        findings.append(f"{name}: the eval forward's logits are not a forward's without labels")
    return findings + _scored_plane_findings(f"{name}: the eval forward", evaluated)


def forward_findings() -> list[str]:
    """A forward with labels, training or eval, returns the logits a forward without labels does; loss and gradients
    match torch's cross-entropy; Liger scores the upcast's own plane where the logits are not fp32."""
    return [finding for name, (family, dtype) in CASES.items() for finding in _case_findings(name, family, dtype)]


def _metrics(logits: torch.Tensor, labels: torch.Tensor) -> tuple[float, float]:
    """``(mean_token_accuracy, entropy)`` as ``_record_loss_metrics`` records and the flush divides them."""
    shift_logits, shift_labels = logits[:, :-1], labels[:, 1:]
    mask = shift_labels != -100
    tokens = mask.sum().double()
    correct = ((shift_logits.argmax(-1) == shift_labels) & mask).sum().double()
    return (correct / tokens).item(), ((entropy_from_logits(shift_logits) * mask).sum().double() / tokens).item()


def _trained_metrics(family: TinyFamily, dtype: torch.dtype, output_dir: str) -> tuple[list, list]:
    """``(logged, the model's)`` (accuracy, entropy) per step of a two-step ``DistributedSFTTrainer`` run."""
    model = _model(family, dtype)
    args = SFTConfig(
        output_dir=output_dir,
        use_cpu=True,
        bf16=False,
        max_length=_LENGTH,
        per_device_train_batch_size=_ROWS,
        max_steps=2,
        logging_steps=1,
        gradient_checkpointing=False,
        # A run under the scoped cross-entropy clears TRL's flag after the load.
        use_liger_kernel=False,
        dataloader_num_workers=0,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )
    trainer = DistributedSFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": _greedy_rows(model).tolist()}),
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
    )
    expected = []
    compute_loss = trainer.compute_loss

    def measured(model, inputs, return_outputs=False, num_items_in_batch=None):
        with torch.no_grad():
            expected.append(_metrics(model(input_ids=inputs["input_ids"], use_cache=False).logits, inputs["labels"]))
        return compute_loss(model, inputs, return_outputs, num_items_in_batch)

    trainer.compute_loss = measured
    trainer.train()
    logged = [(e["mean_token_accuracy"], e["entropy"]) for e in trainer.state.log_history if "entropy" in e]
    return logged, expected


def trainer_findings(output_dir: str) -> list[str]:
    """``DistributedSFTTrainer`` logs the token accuracy and entropy of the logits its model computed, every step."""
    findings = []
    for name, (family, dtype) in CASES.items():
        logged, expected = _trained_metrics(family, dtype, f"{output_dir}/{name.replace('/', '-')}")
        if not expected or len(logged) != len(expected):
            findings.append(f"{name}: {len(logged)} logged steps for {len(expected)} forwards")
        for step, (got, want) in enumerate(zip(logged, expected, strict=False), start=1):
            if not all(math.isclose(g, w, rel_tol=1e-4, abs_tol=1e-6) for g, w in zip(got, want, strict=True)):
                findings.append(f"{name} step {step}: logged (accuracy, entropy) {got}, the model's {want}")
        # A gradient plane reads accuracy 0 and entropy near ln(vocab): rows far from both, or the check sees nothing.
        if any(accuracy < 0.5 or entropy > 0.5 * math.log(VOCAB) for accuracy, entropy in expected):
            findings.append(f"{name}: the model's own metrics {expected} would not tell a gradient plane apart")
    return findings
