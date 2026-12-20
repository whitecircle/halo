"""Offline Reddit experiment with a scalar policy and a differentiable mock decoder."""

import json
import math
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

from halo.checkpoint.tools.delta_lora import load_adapter_state, write_theta_adapter
from halo.data.jsonl import read_jsonl, write_jsonl
from halo.entrypoints import reddit_dpo
from halo.rewards.reddit import own_pick_score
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


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "mps"])
def test_reject_non_cpu_device(device, capsys):
    options = ("data-dir", "work-dir", "merged-shared", "seed-adapter", "skywork-url")
    args = [f"--{name}=unused" for name in options]
    with patch("scripts.training.reddit_dpo.run_experiment") as run, pytest.raises(SystemExit) as error:
        main([*args, "--device", device])
    assert error.value.code == 2
    assert "--device" in capsys.readouterr().err
    run.assert_not_called()


def test_cli_runs_without_embed_model():
    options = ("data-dir", "work-dir", "merged-shared", "seed-adapter", "skywork-url")
    args = [f"--{name}=unused" for name in options]
    with patch("scripts.training.reddit_dpo.run_experiment", return_value={}) as run:
        main(args)
    run.assert_called_once()
    assert "embed_model" not in run.call_args.kwargs
    assert "theta_repo" not in run.call_args.kwargs


def test_latent_embedding_uses_cpu(tmp_path):
    theta = Mock()
    lape = SimpleNamespace(LAYER_PROMPT="", layer_string=lambda key, shape: key)
    with (
        patch.dict("sys.modules", {"theta": theta, "theta.lape": lape}),
        patch("halo.models.latent_adapter.SentenceTransformer") as encoder,
        patch.object(reddit_dpo, "ThetaLatentDecoder"),
    ):
        encoder.return_value.encode.return_value = [[1.0]]
        reddit_dpo._latent_decoder({_KEY: torch.ones(1, 1)}, "theta", tmp_path, "cpu")
        encoder.assert_called_once_with(str(tmp_path.resolve()), device="cpu")


def test_finalize_base_before_adapter(tmp_path):
    loads = Mock()
    with (
        patch.object(reddit_dpo.AutoModelForCausalLM, "from_pretrained", loads.base),
        patch.object(reddit_dpo, "finalize_loaded_model", loads.finalize),
        patch.object(reddit_dpo.PeftModel, "from_pretrained", loads.adapter),
    ):
        reddit_dpo._load_model(tmp_path, tmp_path / "seed", "cpu")
    assert loads.method_calls == [
        call.base(tmp_path, dtype=torch.bfloat16, device_map={"": "cpu"}),
        call.finalize(loads.base.return_value, weights_dir=str(tmp_path)),
        call.adapter(loads.base.return_value, str(tmp_path / "seed"), torch_device="cpu"),
    ]


def run_mock(data_dir, root):
    seed = root / "seed"
    write_theta_adapter({_KEY: torch.zeros(1, 1)}, out_dir=seed, adapter_config={})
    work = root / "results"
    with (
        patch.object(reddit_dpo.AutoTokenizer, "from_pretrained", return_value=Tokenizer()),
        patch.object(reddit_dpo, "_load_model", side_effect=lambda base, adapter, device: Policy(adapter)),
        patch("halo.rewards.reddit.ServedRewardModel", autospec=True) as server,
    ):
        server.return_value.score.side_effect = lambda samples: [
            ScoreResult(1.0 if sample.final_answer == "1" else 0.0) for sample in samples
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
                "--skywork-url",
                "http://unused.invalid",
            ]
        )
        assert server.return_value.score.await_count == 2
    return work, server.return_value.score.await_args_list


def test_ordered_experiment(tmp_path):
    _fixture(tmp_path)
    work, calls = run_mock(tmp_path, tmp_path)
    steps = read_jsonl(work / "factor_steps.jsonl")
    assert [s["id"] for s in steps] == [f"train-{i}" for i in range(1000)]
    assert steps[-1]["loss"] < steps[0]["loss"]
    assert load_adapter_state(work / "factor")[_KEY].item() > 0
    assert load_adapter_state(tmp_path / "seed")[_KEY].item() == 0
    assert not (work / "latent").exists()
    assert not (work / "latent_steps.jsonl").exists()
    report = json.loads((work / "report.json").read_text())
    for request in calls:
        assert [s.final_answer for s in request.args[0]] == ["1", "0"]
        assert all(s.prompt[0]["content"] == "same prompt" for s in request.args[0])
    for split in ("fresh", "contrarian-dev"):
        assert report[split]["winners"] == {"factor": 1}
        assert report[split]["means"] == {"seed": 0, "factor": 1}
    for split in ("RMwr", "ZzGC"):
        assert report[split]["means"] == {"factor": 1, "seed": 0}
        assert "latent" not in report[split]["means"]


def test_lora_only_path_skips_latent_and_embed_model(tmp_path):
    _fixture(tmp_path)
    trained = []
    real_train = reddit_dpo.train_arm

    def record_train(*args, **kwargs):
        trained.append(kwargs["decoder"])
        return real_train(*args, **kwargs)

    with (
        patch.object(reddit_dpo, "train_arm", side_effect=record_train),
        patch.dict("sys.modules", {"theta": None}),
    ):
        work, _ = run_mock(tmp_path, tmp_path)
    assert trained == [None]
    assert (work / "factor").is_dir()
    assert not (work / "latent").exists()
    assert not (work / "latent_steps.jsonl").exists()


@pytest.mark.parametrize("decoder", [Decoder(), None], ids=["latent", "factor"])
def test_first_step_uses_seed_and_excludes_reference_gap(tmp_path, monkeypatch, decoder):
    monkeypatch.setattr(reddit_dpo, "TRAIN_ROWS", 1)
    state = {_KEY: torch.ones(1, 1)}
    seed = write_theta_adapter(state, out_dir=tmp_path / "seed", adapter_config={})
    pairs = reddit_dpo.encode_pairs(Tokenizer(), [_row("train", 0, "KZL")])
    model = Policy(seed)
    initial_weights = []

    def record_edit(policy, args):
        if torch.is_grad_enabled():
            initial_weights.append(policy.layer.lora_A["default"].weight.item())

    model.register_forward_pre_hook(record_edit)
    _, steps = reddit_dpo.train_arm(model, state, pairs, decoder=decoder, lr=0.001, beta=0.5)
    assert initial_weights == [1.0, 1.0]
    # Both policies start with logits +1 and -1, so subtracting the reference would erase the gap.
    assert steps[0]["loss"] == pytest.approx(torch.nn.functional.softplus(torch.tensor(-1.0)).item())


def test_own_pick_sums_only_completion_logps_through_eos():
    class PositionPolicy(torch.nn.Module):
        device = "cpu"

        def forward(self, ids, *, use_cache):
            probabilities = torch.tensor(
                [
                    [0.01, 0.98, 0.01],
                    [0.5, 0.3, 0.2],
                    [0.5, 0.1, 0.4],
                    [0.2, 0.4, 0.4],
                    [0.1, 0.1, 0.8],
                ]
            )
            return SimpleNamespace(logits=probabilities[None, : ids.shape[1]].log())

    pair = reddit_dpo.Pair("long", 2, torch.tensor([0, 0, 0, 0, 2]), torch.tensor([0, 0, 1, 2]))
    reverse = reddit_dpo.Pair("short", 2, pair.rejected, pair.chosen)
    _, logps = reddit_dpo._evaluate_arm(PositionPolicy(), Tokenizer(), {}, [pair, reverse])
    # The longer completion wins by mean log probability but loses by total probability.
    long_logp = math.log(0.5 * 0.5 * 0.4)
    short_logp = math.log(0.3 * 0.4)
    assert logps["long"] == pytest.approx((long_logp, short_logp))
    assert logps["short"] == pytest.approx((short_logp, long_logp))
    assert own_pick_score(*logps["long"]) == 0
    assert own_pick_score(*logps["short"]) == 1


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
