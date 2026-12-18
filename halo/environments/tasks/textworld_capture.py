"""Residual stream at the command decision token, via TransformerLens.

One vector per block, at the last prompt position. Attention patterns are not stored.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

_RESID_POST = re.compile(r"^blocks\.(\d+)\.hook_resid_post$")
_TAKE_APPLE = "take apple"


def command_prompt(tokenizer, observation: str) -> str:
    """The same prompt string the command sampler sends. The last token chooses the command."""
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": observation}]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    return observation


def is_decision_resid_hook(name: str) -> bool:
    """True only for the residual stream leaving a block. Attention maps are refused."""
    return _RESID_POST.fullmatch(name) is not None


def took_apple(commands: list[str]) -> bool:
    """True once a previous command was ``take apple``. The take itself is not included."""
    return any(command == _TAKE_APPLE for command in commands)


def vector_at_decision(value) -> np.ndarray:
    """The hidden vector at the last prompt position of one residual tensor.

    Accepts ``(d,)``, ``(position, d)``, or ``(batch, position, d)``. Batch 0, last position.
    """
    array = np.asarray(value)
    if array.ndim == 1:
        return array
    if array.ndim == 2:
        return np.asarray(array[-1])
    if array.ndim == 3:
        return np.asarray(array[0, -1])
    raise ValueError(f"A residual at the decision token has 1, 2, or 3 dimensions, got shape {array.shape}.")


def stack_decision_resid(cache) -> tuple[np.ndarray, list[int]]:
    """Stack ``blocks.N.hook_resid_post`` in layer order as float16. Other cache keys are ignored."""
    chosen: list[tuple[int, np.ndarray]] = []
    for name, value in cache.items():
        match = _RESID_POST.fullmatch(name)
        if match is None:
            continue
        chosen.append((int(match.group(1)), vector_at_decision(value)))
    if not chosen:
        raise RuntimeError(
            "Decision capture found no blocks.N.hook_resid_post tensors. "
            "Pass names_filter=is_decision_resid_hook and pos_slice=-1. Attention maps are not stored."
        )
    chosen.sort()
    stacked = np.stack([vector.astype(np.float16, copy=False) for _layer, vector in chosen])
    return stacked, [layer for layer, _vector in chosen]


def capture_decision_resid(bridge, tokenizer, observation: str, device):
    """One forward. Returns float16 ``(n_layers, d_model)`` at the last prompt token, and the layer ids.

    ``pos_slice=-1`` keeps that token. The filter drops attention patterns and every other hook.
    """
    inputs = tokenizer(command_prompt(tokenizer, observation), return_tensors="pt").to(device)
    _logits, cache = bridge.run_with_cache(
        inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        names_filter=is_decision_resid_hook,
        pos_slice=-1,
        prepend_bos=False,
        device="cpu",
    )
    return stack_decision_resid(cache)


def boot_qwen_bridge(model, tokenizer, model_name: str, revision: str):
    """Wrap the live Hugging Face module so a weight edit is the model the bridge reads.

    TransformerLens 4.5 forces eager attention on that module. The package is imported here
    because the Halo lock cannot carry it: the release requires transformers<5.24.
    """
    try:
        from transformer_lens.model_bridge import TransformerBridge  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "Decision capture needs transformer-lens 4.5. Install the halo-pers lens extra in this job. "
            "The Halo lock does not include it: transformer-lens 4.5 requires transformers<5.24, "
            "and Halo pins transformers>=5.24.1."
        ) from exc
    return TransformerBridge.boot_transformers(
        model_name,
        hf_model=model,
        tokenizer=tokenizer,
        revision=revision,
    )


class DecisionCapture:
    """Writes one float16 residual stack per command, plus a jsonl row."""

    def __init__(self, bridge, directory: Path, device):
        self.bridge = bridge
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.split = "eval"
        self.step = 0
        self.member = -1
        self.index_path = self.directory / "activations.jsonl"

    def bind(self, *, split: str, step: int, member: int) -> None:
        self.split = split
        self.step = step
        self.member = member

    def record(
        self, tokenizer, observation: str, commands_so_far: list[str], command_index: int, command: str
    ) -> None:
        """Read the decision token, then append a row. ``commands_so_far`` is what was already played."""
        resid, layers = capture_decision_resid(self.bridge, tokenizer, observation, self.device)
        stem = f"{self.split}_s{self.step:02d}_m{self.member:04d}_c{command_index:02d}"
        path = self.directory / f"{stem}.npz"
        np.savez_compressed(path, resid=resid, layers=np.asarray(layers, dtype=np.int32))
        row = {
            "split": self.split,
            "step": self.step,
            "member": self.member,
            "command_index": command_index,
            "command": command,
            "after_take_apple": took_apple(commands_so_far),
            "layers": layers,
            "file": path.name,
        }
        with self.index_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
