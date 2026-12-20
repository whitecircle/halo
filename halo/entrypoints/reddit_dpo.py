"""One ordered pass of Reddit human comparisons, then post-level evaluation against the seed."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

import torch
from peft import PeftModel
from torch.func import functional_call
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from halo.checkpoint.tools.delta_lora import load_adapter_config, load_adapter_state, write_theta_adapter
from halo.data.dpo import require_full_pass, validate_dpo_beta
from halo.data.jsonl import read_jsonl, write_jsonl
from halo.data.scoring import score_posts as score_responses
from halo.kernels.logprobs import cross_entropy_sum
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.latent_adapter import ThetaLatentDecoder, build_lape, pack_state_for_theta
from halo.rewards.reddit import WrittenPost, score_posts, target_rows
from halo.trainers.latent_edit import DEFAULT_PRESCALE
from halo.trainers.lora_edit import GD_WARMUP_STEPS, dpo_pair_loss, peft_param_name

MAX_LENGTH = 768
MAX_NEW_TOKENS = 128
TRAIN_ROWS = 1000
WRITTEN = ("fresh", "contrarian-dev")
OWN_PICK = ("RMwr", "ZzGC")
ARMS = ("seed", "latent", "factor")


@dataclass(frozen=True)
class Pair:
    row_id: str
    prompt_length: int
    chosen: torch.Tensor
    rejected: torch.Tensor


def load_splits(root: Path) -> dict[str, list[dict[str, Any]]]:
    manifest = json.loads((root / "manifest.json").read_text())
    splits = {}
    seen_posts, seen_ids, seen_clusters = set(), set(), set()
    for split in ("train", *WRITTEN, *OWN_PICK):
        stem = split.lower().replace("-", "_")
        rows = read_jsonl(root / f"{stem}.jsonl")
        ids = [row["id"] for row in rows]
        posts = {row["post_id"] for row in rows}
        clusters = {row["cluster_id"] for row in rows}
        if len(rows) != manifest[stem]["rows"] or len(set(ids)) != len(ids):
            raise ValueError(f"{split}: wrong row count or duplicate ID")
        if ids != (root / f"{stem}_row_ids.txt").read_text().splitlines():
            raise ValueError(f"{split}: row IDs differ from the ordered split")
        if seen_posts & posts or seen_ids.intersection(ids) or seen_clusters & clusters:
            raise ValueError(f"{split}: overlapping splits")
        seen_posts.update(posts)
        seen_ids.update(ids)
        seen_clusters.update(clusters)
        for i, row in enumerate(rows):
            if row["split"] != stem or row["task"] != "write_summary" or row["messages"][0]["role"] != "user":
                raise ValueError(f"{split}: invalid summary row {i}")
            if split == "train":
                if not row["worker"].startswith(("KZL", "OKFD")[i % 2]):
                    raise ValueError("Training must alternate KZL then OKFD")
                if row["messages"][1:] != [{"role": "assistant", "content": row["chosen_summary"]}]:
                    raise ValueError(f"Training row {i} disagrees with the human pick")
        if split == "train":
            require_full_pass(TRAIN_ROWS, len(rows))
        else:
            if posts != set((root / f"{stem}_post_ids.txt").read_text().splitlines()):
                raise ValueError(f"{split}: unexpected post IDs")
            rows = list(target_rows(split, rows))
        splits[split] = rows
    return splits


def _tokens(tokenizer, messages, *, generate=False):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generate, enable_thinking=False
    )
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    if len(ids) > MAX_LENGTH:
        raise ValueError(f"Reddit sequence exceeds {MAX_LENGTH} tokens; refusing truncation")
    return ids


def encode_pairs(tokenizer, rows) -> list[Pair]:
    # The scorer's observation key is the comparison ID, never the repeated user text.
    sides = [
        score_responses({"post": row["id"], "written_text": row[field], "score_source": reward} for row in rows)
        for field, reward in (("chosen_summary", 1), ("rejected_summary", 0))
    ]
    pairs = []
    for row in rows:
        user = row["messages"][:1]
        prefix = _tokens(tokenizer, user, generate=True)
        chosen, rejected = (side[row["id"]] for side in sides)
        if chosen.score <= rejected.score or chosen.written_text.strip() == rejected.written_text.strip():
            raise ValueError("Expected a distinct human preference")
        sequences = []
        for response in (chosen, rejected):
            ids = _tokens(tokenizer, [*user, {"role": "assistant", "content": response.written_text}])
            if not response.written_text.strip() or ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
                raise ValueError("Expected a nonempty completion after the generation prompt")
            # Qwen appends a separator newline after the assistant terminator.
            if tokenizer.eos_token_id in ids[len(prefix) :]:
                ids = ids[: ids.index(tokenizer.eos_token_id, len(prefix)) + 1]
            sequences.append(torch.tensor(ids))
        pairs.append(Pair(row["id"], len(prefix), *sequences))
    return pairs


def pair_logps(model, weights, pair: Pair):
    values = []
    for sequence in (pair.chosen, pair.rejected):
        ids = sequence.to(model.device)
        logits = functional_call(model, weights, (ids[None],), {"use_cache": False}).logits[0]
        values.append(-cross_entropy_sum(logits[pair.prompt_length - 1 : -1], ids[pair.prompt_length :]))
    return tuple(values)


def _latent_decoder(state, theta_repo, embed_model, device):
    from theta import WeightSpacePipeline  # noqa: PLC0415

    packed, _ = pack_state_for_theta(state)
    lape = build_lape(packed, embed_model=str(embed_model.resolve()), device=device)
    pipeline = WeightSpacePipeline.from_pretrained(theta_repo).to(device)
    pipeline.model.eval()
    return ThetaLatentDecoder(pipeline, state, lape=lape, prescale=DEFAULT_PRESCALE, batch_size=16)


def train_arm(model, state, pairs, *, decoder, lr, beta):
    seed = {key: value.float().to(model.device) for key, value in state.items()}
    if decoder is None:
        offsets = {key: torch.nn.Parameter(torch.zeros_like(value)) for key, value in seed.items()}
        params = list(offsets.values())
    else:
        z = torch.nn.Parameter(decoder.z0.detach().clone().to(model.device))
        params = [z]

    def edited():
        delta = offsets if decoder is None else decoder.delta(z)
        return {key: seed[key] + delta[key].to(model.device) for key in seed}

    with torch.no_grad():
        if any(not torch.equal(value, seed[key]) for key, value in edited().items()):
            raise ValueError("DPO must start from the exact seed")
    optimizer = torch.optim.Adam(params, lr=lr)
    schedule = get_cosine_schedule_with_warmup(optimizer, GD_WARMUP_STEPS, len(pairs))
    history = []
    for pair in pairs:
        optimizer.zero_grad()
        weights = {peft_param_name(k): v for k, v in edited().items()}
        with torch.no_grad():
            reference = pair_logps(model, {}, pair)
        loss = dpo_pair_loss(*pair_logps(model, weights, pair), *reference, beta=beta, kl_beta=0.0)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite Reddit DPO loss")
        loss.backward()
        optimizer.step()
        schedule.step()
        history.append({"id": pair.row_id, "loss": loss.item()})
    require_full_pass(TRAIN_ROWS, len(history))
    with torch.no_grad():
        return {k: v.cpu().to(state[k].dtype) for k, v in edited().items()}, history


def _load_model(merged_shared, adapter, device):
    base = AutoModelForCausalLM.from_pretrained(merged_shared, dtype=torch.bfloat16, device_map={"": device})
    finalize_loaded_model(base, weights_dir=str(merged_shared))
    return PeftModel.from_pretrained(base, str(adapter), torch_device=device).requires_grad_(False).eval()


@torch.no_grad()
def _evaluate_arm(model, tokenizer, prompts, comparisons):
    summaries = {}
    for post, (_, ids) in prompts.items():
        inputs = torch.tensor([ids], device=model.device)
        output = model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False, max_new_tokens=MAX_NEW_TOKENS
        )
        summaries[post] = tokenizer.decode(output[0, len(ids) :], skip_special_tokens=True)
    logps = {pair.row_id: tuple(map(float, pair_logps(model, {}, pair))) for pair in comparisons}
    return summaries, logps


def run_experiment(
    *,
    data_dir: Path,
    work_dir: Path,
    merged_shared: Path,
    seed_adapter: Path,
    theta_repo: str,
    embed_model: Path,
    skywork_url: str,
    device: str,
    latent_lr: float,
    factor_lr: float,
    beta: float,
):
    if device != "cpu":
        raise ValueError("Reddit DPO runs only on CPU; use --device cpu")
    validate_dpo_beta(beta)
    splits = load_splits(data_dir)
    tokenizer = AutoTokenizer.from_pretrained(merged_shared)
    train = encode_pairs(tokenizer, splits["train"])
    comparisons = [pair for split in OWN_PICK for pair in encode_pairs(tokenizer, splits[split])]
    prompts = {}
    for split in WRITTEN:
        for row in splits[split]:
            # A post can carry two worker headers. All arms use its first target prompt.
            if row["post_id"] not in prompts:
                user = row["messages"][:1]
                ids = _tokens(tokenizer, user, generate=True)
                if len(ids) + MAX_NEW_TOKENS > MAX_LENGTH:
                    raise ValueError("Reddit prompt leaves insufficient room for generation")
                prompts[row["post_id"]] = (user[0]["content"], ids)

    work_dir.mkdir(parents=True, exist_ok=False)
    state = load_adapter_state(seed_adapter)
    config = {**load_adapter_config(seed_adapter), "base_model_name_or_path": str(merged_shared), "lora_dropout": 0.0}
    model = _load_model(merged_shared, seed_adapter, device)
    live = dict(model.named_parameters())
    for key, value in state.items():
        if not torch.equal(live[peft_param_name(key)].detach().cpu(), value):
            raise ValueError("Live reference adapter differs from the seed")
    del live
    adapters = {"seed": seed_adapter}
    for arm, lr in (("latent", latent_lr), ("factor", factor_lr)):
        decoder = _latent_decoder(state, theta_repo, embed_model, device) if arm == "latent" else None
        edited, history = train_arm(model, state, train, decoder=decoder, lr=lr, beta=beta)
        del decoder
        if [step["id"] for step in history] != [row["id"] for row in splits["train"]]:
            raise ValueError(f"{arm}: optimizer steps differ from training order")
        adapters[arm] = write_theta_adapter(edited, out_dir=work_dir / arm, adapter_config=config)
        write_jsonl(work_dir / f"{arm}_steps.jsonl", history)
    del model

    written, logps = {}, {}
    for arm, adapter in adapters.items():
        model = _load_model(merged_shared, adapter, device)
        written[arm], logps[arm] = _evaluate_arm(model, tokenizer, prompts, comparisons)
        del model

    report = {}
    for split in (*WRITTEN, *OWN_PICK):
        rows = splits[split]
        if split in WRITTEN:
            posts = dict.fromkeys(row["post_id"] for row in rows)
            summaries = {
                post: WrittenPost(prompts[post][0], **{arm: written[arm][post] for arm in ARMS}) for post in posts
            }
            scores = score_posts(split, rows, summaries=summaries, skywork_url=skywork_url)
        else:
            for row in rows:
                row.update({arm: logps[arm][row["id"]] for arm in ARMS})
            scores = score_posts(split, rows)
        if not scores:
            raise ValueError(f"{split}: no scored target posts")
        write_jsonl(work_dir / f"{split}.jsonl", ({"post_id": k, **asdict(v)} for k, v in scores.items()))
        report[split] = {
            "posts": len(scores),
            "winners": dict(Counter(score.winner for score in scores.values())),
            "means": {arm: fmean(getattr(score, arm) for score in scores.values()) for arm in ARMS},
        }
    (work_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
