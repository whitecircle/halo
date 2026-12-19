"""Offline Reddit experiment with a scalar policy and a differentiable mock decoder."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.checkpoint.tools.delta_lora import load_adapter_state, write_theta_adapter
from halo.data.jsonl import read_jsonl, write_jsonl
from halo.entrypoints import reddit_dpo
from halo.rewards.scorers.base import ScoreResult
from halo.trainers.lora_edit import GD_MAX_LENGTH
from scripts.training.reddit_dpo import main

_KEY = "layer.lora_A.weight"


class Tokenizer:
    eos_token_id = 2

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and not enable_thinking
        assert messages[0]["role"] == "user"
        return messages[0]["content"], None if add_generation_prompt else messages[1]["content"]

    def encode(self, text, *, add_special_tokens, truncation):
        assert not truncation and not add_special_tokens
        post, summary = text
        prefix = [0] * (int(post) if post.isdecimal() else 2)
        if summary is None:
            return prefix
        token = 0 if summary == "chosen" else 1 if summary.startswith("other") else len(summary) % 2
        return [*prefix, token, 2, 0]

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens and len(ids) == 1
        return str(ids.item())


class Policy(torch.nn.Module):
    device = "cpu"

    def __init__(self, adapter):
        super().__init__()
        self.layer = torch.nn.Module()
        self.layer.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(1, 1, bias=False)})
        self.layer.lora_A["default"].weight = torch.nn.Parameter(
            load_adapter_state(adapter)[_KEY], requires_grad=False
        )

    def forward(self, ids, *, use_cache):
        assert not use_cache
        x = self.layer.lora_A["default"].weight.expand_as(ids)
        return SimpleNamespace(logits=torch.stack((x, -x, torch.zeros_like(x)), dim=-1))

    def generate(self, *, input_ids, attention_mask, do_sample, max_new_tokens):
        assert not do_sample and attention_mask.all() and max_new_tokens > 0
        value = self.layer.lora_A["default"].weight.sign().long()
        return torch.cat((input_ids, value), dim=1)


class Decoder:
    z0 = torch.tensor([[2.0]])

    def delta(self, z):
        return {_KEY: (z - self.z0) * 2}


def _row(split, index, worker, prompt="same prompt"):
    messages = [{"role": "user", "content": prompt}]
    if split == "train":
        messages.append({"role": "assistant", "content": "chosen"})
    return {
        "split": split,
        "id": f"{split}-{index}",
        "worker": worker,
        "post_id": split,
        "cluster_id": split,
        "task": "write_summary",
        "messages": messages,
        "chosen_summary": "chosen",
        "rejected_summary": f"other{index}",
    }


def _fixture(root):
    train = [_row("train", i, ("KZL", "OKFD")[i % 2]) for i in range(1000)]
    splits = {
        "train": train,
        "fresh": [_row("fresh", 0, "KZL"), _row("fresh", 1, "OKFD", "second")],
        "contrarian_dev": [_row("contrarian_dev", 0, "OKFD")],
        "rmwr": [_row("rmwr", 0, "RMwr"), _row("rmwr", 1, "RMwr")],
        "zzgc": [_row("zzgc", 0, "ZzGC")],
    }
    for name, rows in splits.items():
        write_jsonl(root / f"{name}.jsonl", rows)
        (root / f"{name}_row_ids.txt").write_text("".join(row["id"] + "\n" for row in rows))
        if name != "train":
            (root / f"{name}_post_ids.txt").write_text(name + "\n")
    (root / "manifest.json").write_text(json.dumps({k: {"rows": len(v)} for k, v in splits.items()}))


def run_mock(data_dir, root):
    seed = root / "seed"
    write_theta_adapter({_KEY: torch.zeros(1, 1)}, out_dir=seed, adapter_config={})
    work = root / "results"
    with (
        patch.object(reddit_dpo.AutoTokenizer, "from_pretrained", return_value=Tokenizer()),
        patch.object(reddit_dpo, "_load_model", side_effect=lambda base, adapter, device: Policy(adapter)),
        patch.object(reddit_dpo, "_latent_decoder", return_value=Decoder()),
        patch("halo.rewards.reddit.ServedRewardModel", autospec=True) as server,
    ):
        server.return_value.score.side_effect = lambda samples: [
            ScoreResult(float(i % 3)) for i in range(len(samples))
        ]
        main(
            [
                "--data-dir",
                str(data_dir),
                "--work-dir",
                str(work),
                "--merged-shared",
                str(root),
                "--seed-adapter",
                str(seed),
                "--embed-model",
                str(root),
                "--skywork-url",
                "http://unused.invalid",
            ]
        )
        assert server.return_value.score.await_count == 2
    return work, server.return_value.score.await_args_list


def test_ordered_experiment(tmp_path):
    _fixture(tmp_path)
    work, calls = run_mock(tmp_path, tmp_path)
    for arm in ("latent", "factor"):
        steps = read_jsonl(work / f"{arm}_steps.jsonl")
        assert [s["id"] for s in steps] == [f"train-{i}" for i in range(1000)]
        assert steps[-1]["loss"] < steps[0]["loss"]
        assert load_adapter_state(work / arm)[_KEY].item() > 0
    assert load_adapter_state(tmp_path / "seed")[_KEY].item() == 0
    report = json.loads((work / "report.json").read_text())
    for call in calls:
        assert [s.final_answer for s in call.args[0]] == ["1", "1", "0"]
        assert all(s.prompt[0]["content"] == "same prompt" for s in call.args[0])
    for split in ("fresh", "contrarian-dev"):
        assert report[split]["winners"] == {"factor": 1}
    for split in ("RMwr", "ZzGC"):
        assert report[split]["means"] == {"latent": 1, "factor": 1, "seed": 0}


def test_first_loss_excludes_reference_gap(tmp_path, monkeypatch):
    monkeypatch.setattr(reddit_dpo, "TRAIN_ROWS", 1)
    state = {_KEY: torch.ones(1, 1)}
    seed = write_theta_adapter(state, out_dir=tmp_path / "seed", adapter_config={})
    pairs = reddit_dpo.encode_pairs(Tokenizer(), [_row("train", 0, "KZL")])
    _, steps = reddit_dpo.train_arm(Policy(seed), state, pairs, decoder=None, lr=0.001, beta=0.5)
    # Both policies start with logits +1 and -1, so subtracting the reference would erase the gap.
    assert steps[0]["loss"] == pytest.approx(torch.nn.functional.softplus(torch.tensor(-1.0)).item())


def test_length_and_conflicting_pairs():
    rows = [_row("train", i, "KZL", "651") for i in range(2)]
    rows[1]["chosen_summary"], rows[1]["rejected_summary"] = "other0", "chosen"
    first, second = reddit_dpo.encode_pairs(Tokenizer(), rows)
    assert GD_MAX_LENGTH == 512
    assert first.chosen.numel() == 653
    assert first.chosen.equal(second.rejected) and first.rejected.equal(second.chosen)
    assert (first.row_id, second.row_id) == ("train-0", "train-1")
    with pytest.raises(ValueError, match="truncation"):
        reddit_dpo.encode_pairs(Tokenizer(), [_row("train", 0, "KZL", "769")])


@pytest.mark.parametrize("change", ["worker", "reorder", "repeat", "short"])
def test_reject_bad_pass(tmp_path, change):
    _fixture(tmp_path)
    path = tmp_path / "train.jsonl"
    rows = read_jsonl(path)
    if change == "worker":
        rows[1]["worker"] = "KZL"
    elif change == "reorder":
        rows[0], rows[2] = rows[2], rows[0]
    elif change == "repeat":
        rows[2] = rows[0]
    else:
        rows.pop()
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="alternate|ordered split|row count"):
        reddit_dpo.load_splits(tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
