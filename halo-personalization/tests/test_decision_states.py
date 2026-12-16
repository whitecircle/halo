"""Decision-token capture keeps residual stacks and drops attention maps."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from halo_pers.envs.decision_states import (  # noqa: E402
    DecisionCapture,
    is_decision_resid_hook,
    stack_decision_resid,
    took_apple,
    vector_at_decision,
)


def test_resid_filter_refuses_attention_maps():
    assert is_decision_resid_hook("blocks.0.hook_resid_post")
    assert is_decision_resid_hook("blocks.27.hook_resid_post")
    assert not is_decision_resid_hook("blocks.0.attn.hook_pattern")
    assert not is_decision_resid_hook("blocks.0.attn.hook_pattern_grad")
    assert not is_decision_resid_hook("blocks.0.hook_out")
    assert not is_decision_resid_hook("blocks.0.attn.hook_resid_post")


def test_after_take_apple_starts_on_the_next_command():
    assert not took_apple([])
    assert not took_apple(["go north"])
    assert took_apple(["take apple"])
    assert took_apple(["go north", "take apple"])
    assert took_apple(["take apple", "go south"])


def test_decision_vector_is_the_last_prompt_position():
    full = np.arange(24, dtype=np.float32).reshape(1, 3, 8)
    chosen = vector_at_decision(full)
    assert chosen.shape == (8,)
    assert np.allclose(chosen, full[0, -1])


def test_stack_ignores_attention_and_orders_layers():
    pattern = np.ones((1, 2, 5, 5), dtype=np.float32)
    layer1 = np.zeros((1, 4, 3), dtype=np.float32)
    layer0 = np.zeros((1, 4, 3), dtype=np.float32)
    layer1[0, -1] = 5
    layer0[0, -1] = 2
    stacked, layers = stack_decision_resid(
        {
            "blocks.1.hook_resid_post": layer1,
            "blocks.0.attn.hook_pattern": pattern,
            "blocks.0.hook_resid_post": layer0,
        }
    )
    assert layers == [0, 1]
    assert stacked.shape == (2, 3)
    assert stacked.dtype == np.float16
    assert stacked[0, 0] == np.float16(2)
    assert stacked[1, 0] == np.float16(5)


class _Tokens(dict):
    def to(self, _device):
        return self


class _Tokenizer:
    chat_template = None

    def __call__(self, _prompt, return_tensors=None):
        return _Tokens(input_ids=[[7, 8, 9]], attention_mask=[[1, 1, 1]])


class _Bridge:
    def run_with_cache(self, input_ids, **kwargs):
        assert kwargs["names_filter"] is is_decision_resid_hook
        assert kwargs["pos_slice"] == -1
        assert kwargs["prepend_bos"] is False
        assert not kwargs["names_filter"]("blocks.0.attn.hook_pattern")
        assert list(input_ids[0]) == [7, 8, 9]
        layer = np.zeros((1, 1, 4), dtype=np.float32)
        layer[0, -1] = 3
        return None, {"blocks.0.hook_resid_post": layer, "blocks.0.attn.hook_pattern": np.ones((1, 1, 2, 2))}


def test_record_marks_the_wander_turn(tmp_path):
    capture = DecisionCapture(_Bridge(), tmp_path, device="cpu")
    capture.bind(split="eval", step=20, member=-1)
    capture.record(_Tokenizer(), "room", ["go north", "take apple"], 2, "go south")
    rows = [json.loads(line) for line in (tmp_path / "activations.jsonl").read_text().splitlines()]
    assert rows == [
        {
            "split": "eval",
            "step": 20,
            "member": -1,
            "command_index": 2,
            "command": "go south",
            "after_take_apple": True,
            "layers": [0],
            "file": "eval_s20_m-001_c02.npz",
        }
    ]
    resid = np.load(tmp_path / rows[0]["file"])["resid"]
    assert resid.shape == (1, 4)
    assert resid.dtype == np.float16
    assert "hook_pattern" not in np.load(tmp_path / rows[0]["file"]).files
