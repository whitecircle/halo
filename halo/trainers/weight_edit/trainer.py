"""Weight-edit trainer. ``train`` nudges every LoRA B matrix with seeded noise and keeps a nudge the score favors.

The shared loop is refused: it would run a backward pass and an optimizer step. With no tokenizer and no
conversations, tokenization is skipped and the score comes from an override of ``resolve_reward``. A ``rewards``
list is parsed and called the way online GRPO calls it, and that number decides the keep.
"""

import asyncio
import hashlib
import inspect
import json
import math
import time
from pathlib import Path

import torch
from transformers import Trainer

from halo.env import env_str
from halo.log import info_logger
from halo.rewards.graders.verifiable import RLVR_GRADERS, RLVR_REWARD_SOURCES
from halo.rewards.terms import parse_reward_terms, read_context_files, reject_veto_judges
from halo.rewards.trl_reward_functions import build_trl_reward_functions
from halo.runtime.ranks import is_multi_rank_run, launcher_global_world_size
from halo.trainers.distributed_trainer import DistributedTrainerMixin

logger = info_logger(__name__)

# Written after the adapter file, so a directory that has the JSON is a finished save.
STATE_FILENAME = "weight_edit_state.json"
ADAPTER_FILENAME = "adapter_model.safetensors"


def reject_multi_rank_weight_edit() -> None:
    """Refuse a launch wider than one process. ``WORLD_SIZE`` is enough: no process group is started."""
    if is_multi_rank_run() or launcher_global_world_size() > 1:
        raise RuntimeError("WeightEditTrainer runs on one process; launch it with python, not torchrun.")


def _reward_functions(rewards):
    """The TRL reward functions and weights for a GRPO ``rewards`` list, or empty when the list is omitted.

    A veto judge is refused: this keep has no environment objective for it to gate. The functions are the ones
    ``build_trl_reward_functions`` builds for online GRPO, including ``source: judge``.
    """
    if rewards is None:
        return [], []
    terms = parse_reward_terms(read_context_files(rewards), RLVR_REWARD_SOURCES)
    reject_veto_judges(terms, where="weight edit")
    return build_trl_reward_functions(terms, RLVR_GRADERS, prompt_column="conversation", reference_column="answer")


def _require_text_rows(rows, what: str) -> None:
    for row in rows:
        prompt, completion = row.get("prompt"), row.get("completion")
        prompt_ok = (isinstance(prompt, str) and prompt) or (isinstance(prompt, list) and prompt)
        if not prompt_ok or not isinstance(completion, str) or not completion:
            raise ValueError(
                f"Every {what} row needs a prompt and a non-empty completion string for the reward, got {row!r}."
            )


def hash_rows(training, held_out) -> str:
    """SHA-256 of the training and held-out rows, stable under key order."""
    payload = json.dumps(
        {"train": list(training), "held_out": list(held_out)},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _invoke_reward(function, prompts, completions, columns):
    """Call one reward function the way TRL does, running a judge's coroutine to completion."""
    outcome = function(prompts=prompts, completions=completions, **columns)
    if inspect.iscoroutine(outcome):
        outcome = asyncio.run(outcome)
    return outcome


class WeightEditTrainer(DistributedTrainerMixin, Trainer):
    """A trainer whose update is a weight edit scored by a reward."""

    SKIPS_GRADIENT_UPDATE = True
    # No sequence forward. The edit is applied to the whole model.
    FORWARD_ROWS_PER_EXAMPLE = 1
    PP_REFUSAL = (
        "a weight edit is applied to the whole model, so it cannot be expressed as a "
        "last-stage function of one pipeline stage's logits and labels"
    )

    def __init__(self, *args, **kwargs):
        model = kwargs.pop("model", None)
        processing_class = kwargs.pop("processing_class", None)
        conversations = kwargs.pop("conversations", None)
        held_out = kwargs.pop("held_out", None)
        dataset = kwargs.pop("dataset", None)
        rewards = kwargs.pop("rewards", None)
        model_revision = kwargs.pop("model_revision", None)
        steps = kwargs.pop("steps", 20)
        sigma = kwargs.pop("sigma", 1e-3)
        seed = kwargs.pop("seed", 0)
        output_dir = kwargs.pop("output_dir", None)
        rollout_score_fn = kwargs.pop("rollout_score_fn", None)
        if args or kwargs:
            raise NotImplementedError(
                "WeightEditTrainer takes only model=, processing_class=, conversations=, held_out=, dataset=, "
                "rewards=, model_revision=, steps=, sigma=, seed=, output_dir= and rollout_score_fn= as keywords; "
                "training arguments are not wired "
                f"(got {len(args)} positional and {sorted(kwargs)} keyword arguments)."
            )
        reward_funcs, reward_weights = _reward_functions(rewards)
        if rollout_score_fn is not None and not callable(rollout_score_fn):
            raise ValueError(f"rollout_score_fn must be callable or omitted, got {rollout_score_fn!r}.")
        if rollout_score_fn is not None and reward_funcs:
            raise ValueError(
                "WeightEditTrainer refuses rollout_score_fn= with rewards=; the live rollout replaces the RLVR "
                "reward mean, not the completion log-probability."
            )
        # Neither tokenizer nor conversations: a subclass or rollout_score_fn scores. One of the two still refuses.
        stand_in = (
            not reward_funcs
            and processing_class is None
            and conversations is None
            and not held_out
            and rollout_score_fn is None
        )
        has_rollout = rollout_score_fn is not None
        if model is None or (
            not reward_funcs and not stand_in and not has_rollout and (processing_class is None or not conversations)
        ):
            raise ValueError(
                "WeightEditTrainer needs model= (a module with a parameter named like 'lora_B'). To score tokens, "
                "also pass processing_class= (its tokenizer) and conversations= (a non-empty list of "
                "{'prompt', 'completion'} dicts); pass neither to skip tokenization. A rewards= list scores those "
                "rows in place of the completion log-probability. rollout_score_fn= scores a live rollout instead."
            )
        if reward_funcs and not conversations:
            raise ValueError(
                "WeightEditTrainer scores rewards= on conversations=, and none were passed. Each row needs a prompt "
                "and a completion string."
            )
        if steps < 1 or not sigma > 0:
            raise ValueError(f"WeightEditTrainer needs steps >= 1 and sigma > 0, got steps={steps}, sigma={sigma}.")
        # `_step_seed` puts the run seed in the high 32 bits of torch's unsigned 64-bit seed.
        if not 0 <= seed < 2**32:
            raise ValueError(f"WeightEditTrainer needs 0 <= seed < 2**32, got seed={seed}.")
        if output_dir is not None and (not isinstance(output_dir, str) or not output_dir.strip()):
            raise ValueError(f"WeightEditTrainer output_dir must be a directory path or omitted, got {output_dir!r}.")
        if model_revision is not None and (not isinstance(model_revision, str) or not model_revision.strip()):
            raise ValueError(
                f"WeightEditTrainer model_revision must be a non-blank string or omitted, got {model_revision!r}."
            )
        self.model = model
        self.processing_class = processing_class
        self.conversations = [] if (stand_in or has_rollout) else list(conversations)
        self.held_out = [] if not held_out else list(held_out)
        self.dataset = dataset
        self.reward_funcs = reward_funcs
        self.reward_weights = reward_weights
        self.model_revision = model_revision
        self.steps = steps
        self.sigma = sigma
        self.seed = seed
        self.output_dir = output_dir
        self.rollout_score_fn = rollout_score_fn
        self.lora_b = {name: param for name, param in model.named_parameters() if "lora_B" in name}
        if not self.lora_b:
            raise ValueError(
                f"{type(model).__name__} has no parameter named like 'lora_B'; wrap the model with "
                "peft.get_peft_model and a LoraConfig first."
            )
        if reward_funcs:
            _require_text_rows(self.conversations, "conversations")
            _require_text_rows(self.held_out, "held_out")
            # The reward reads the row text. Tokenizing would demand a tokenizer the list does not use.
            self.scored_rows = []
            self.held_out_rows = []
        elif has_rollout or stand_in:
            self.scored_rows = []
            self.held_out_rows = []
        else:
            device = next(model.parameters()).device
            self.scored_rows = [self._tokenize(conversation, device) for conversation in self.conversations]
            self.held_out_rows = [self._tokenize(conversation, device) for conversation in self.held_out]

    def train(self, resume_from_checkpoint=None, *args, **kwargs):
        """Run ``steps`` nudge-score-keep rounds on one process and return the scores and per-step history.

        ``resume_from_checkpoint`` is a saved directory, or omitted. ``True`` stays refused: there is no search
        for the newest checkpoint. Raises on a multi-rank process group or a non-finite score. Does not call the
        stock training loop.
        """
        if resume_from_checkpoint is True or args or kwargs:
            raise NotImplementedError(
                "WeightEditTrainer.train takes no arguments besides resume_from_checkpoint= set to a saved directory "
                f"(got resume_from_checkpoint={resume_from_checkpoint!r}, {len(args)} positional and "
                f"{sorted(kwargs)} keyword arguments)."
            )
        if resume_from_checkpoint is not None and not isinstance(resume_from_checkpoint, str):
            raise NotImplementedError(
                "WeightEditTrainer.train takes no arguments besides resume_from_checkpoint= set to a saved directory "
                f"(got resume_from_checkpoint={resume_from_checkpoint!r})."
            )
        # torchrun sets WORLD_SIZE before any process group exists, and this trainer never starts one.
        reject_multi_rank_weight_edit()
        # Dropout would score the same weights differently from one step to the next.
        self.model.eval()
        run_start = time.perf_counter()
        if resume_from_checkpoint is None:
            start_step = 1
            start_score = self._checked_reward()
            prior_history = []
        else:
            start_step, start_score, prior_history = self._read_resume(resume_from_checkpoint)
        held_out_score = self._held_out_score()
        logger.info(
            "weight edit: model %s, LoRA %s, %d conversations, %d held-out, %d steps, sigma %g, seed %d, "
            "start score %.6g%s",
            self._model_name(),
            self._lora_summary(),
            len(self.conversations),
            len(self.held_out),
            self.steps,
            self.sigma,
            self.seed,
            start_score,
            "" if held_out_score is None else f", held-out {held_out_score:.6g}",
        )
        score = start_score
        history = []
        for step in range(start_step, self.steps + 1):
            step_start = time.perf_counter()
            perturbation = self.build_perturbation(step)
            saved = {name: param.detach().clone() for name, param in self.lora_b.items()}
            self.apply_edit(perturbation)
            before, after = score, self._checked_reward()
            # Keep-if-not-worse, `after >= before`, would also keep a nudge the score cannot see.
            kept = after > before
            if kept:
                score = after
            else:
                with torch.no_grad():
                    for name, param in self.lora_b.items():
                        param.copy_(saved[name])
            seconds = time.perf_counter() - step_start
            step_seed = self._step_seed(step)
            held_out_score = self._held_out_score()
            entry = {
                "step": step,
                "seed": step_seed,
                "before": before,
                "after": after,
                "kept": kept,
                "seconds": seconds,
            }
            if held_out_score is not None:
                entry["held_out"] = held_out_score
            history.append(entry)
            if kept:
                self._save_adapter(score, step + 1, prior_history + history, held_out_score)
            logger.info(
                "step %d/%d seed %d: score %.6g -> %.6g, %s, %.3fs",
                step,
                self.steps,
                step_seed,
                before,
                after,
                "kept" if kept else "undone",
                seconds,
            )
        self._save_adapter(score, self.steps + 1, prior_history + history, held_out_score)
        kept_count = sum(entry["kept"] for entry in history)
        logger.info(
            "weight edit done: score %.6g -> %.6g, kept %d/%d, %.2fs%s",
            start_score,
            score,
            kept_count,
            len(history),
            time.perf_counter() - run_start,
            "" if held_out_score is None else f", held-out {held_out_score:.6g}",
        )
        return {
            "start_score": start_score,
            "final_score": score,
            "kept": kept_count,
            "steps": len(history),
            "history": history,
            "held_out": held_out_score,
        }

    def build_perturbation(self, step):
        """One Gaussian nudge of std ``sigma`` per LoRA B matrix, keyed by name; the same ``(seed, step)`` replays it."""
        generator = torch.Generator().manual_seed(self._step_seed(step))
        return {
            name: (torch.randn(param.shape, generator=generator) * self.sigma).to(param.device, param.dtype)
            for name, param in self.lora_b.items()
        }

    def resolve_reward(self):
        """The score the keep compares.

        With ``rewards``, the mean over training rows of the weighted reward-function scores, the same functions
        and weights online GRPO hands TRL. With ``rollout_score_fn``, that callable's return value. Otherwise the
        mean log-probability of every training completion token, over one forward. Rows are padded to the longest.
        Pad positions are 0 in the attention mask and are left out of the mean. The mean is the token-weighted mean
        across conversations. Held-out rows are not included. Raises when no conversation was tokenized and no
        reward list or rollout hook was given.
        """
        if self.rollout_score_fn is not None:
            return float(self.rollout_score_fn())
        if self.reward_funcs:
            return self._mean_reward(self.conversations)
        if not self.scored_rows:
            raise RuntimeError(
                "resolve_reward scores tokenized conversations, and this trainer has none; pass processing_class= and "
                "conversations=, rewards=, or override resolve_reward."
            )
        return self._mean_completion_logprob(self.scored_rows)

    def _held_out_score(self):
        """The same score on the held-out rows, or ``None`` when the run has none. Not used for the keep."""
        if self.reward_funcs:
            if not self.held_out:
                return None
            score = float(self._mean_reward(self.held_out))
        elif not self.held_out_rows:
            return None
        else:
            score = float(self._mean_completion_logprob(self.held_out_rows))
        if not math.isfinite(score):
            raise RuntimeError(f"the held-out score is non-finite ({score}); a run cannot record it.")
        return score

    def _mean_reward(self, rows):
        """Mean over ``rows`` of the weighted sum of reward-function scores.

        A ``None`` from a function contributes nothing for that row, as TRL's ``nansum`` does with a missing verdict.
        """
        prompts = [row["prompt"] for row in rows]
        completions = [row["completion"] for row in rows]
        columns = {
            "conversation": prompts,
            "answer": ["" if row.get("answer") is None else str(row["answer"]) for row in rows],
        }
        per_row = [0.0] * len(rows)
        for function, weight in zip(self.reward_funcs, self.reward_weights, strict=True):
            scores = _invoke_reward(function, prompts, completions, columns)
            if len(scores) != len(rows):
                raise RuntimeError(
                    f"reward function {getattr(function, '__name__', type(function).__name__)!r} returned "
                    f"{len(scores)} scores for {len(rows)} rows."
                )
            for index, score in enumerate(scores):
                if score is not None:
                    per_row[index] += weight * float(score)
        return sum(per_row) / len(per_row)

    def _mean_completion_logprob(self, rows):
        pad_id = self.processing_class.pad_token_id
        if pad_id is None:
            pad_id = self.processing_class.eos_token_id
        if pad_id is None:
            raise ValueError(
                "resolve_reward pads a batch to the longest conversation, and the tokenizer has neither "
                "pad_token_id nor eos_token_id."
            )
        device = rows[0][0].device
        lengths = [row.numel() for row, _prompt_length in rows]
        width = max(lengths)
        input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros_like(input_ids)
        for index, (row, _prompt_length) in enumerate(rows):
            input_ids[index, : row.numel()] = row
            attention_mask[index, : row.numel()] = 1
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
        total, count = 0.0, 0
        for index, (_row, prompt_length) in enumerate(rows):
            length = lengths[index]
            # The last real logit predicts the last completion token. Positions past `length` are padding.
            row_logits = logits[index, prompt_length - 1 : length - 1]
            targets = input_ids[index, prompt_length:length]
            total += row_logits.log_softmax(-1).gather(-1, targets[:, None]).sum().item()
            count += targets.numel()
        return total / count

    def apply_edit(self, perturbation):
        """Add each nudge to its LoRA B matrix in place."""
        with torch.no_grad():
            for name, param in self.lora_b.items():
                param.add_(perturbation[name])

    def _tokenize(self, conversation, device):
        prompt = self.processing_class(conversation["prompt"])["input_ids"]
        completion = self.processing_class(conversation["completion"], add_special_tokens=False)["input_ids"]
        if not prompt or not completion:
            raise ValueError(
                f"Every conversation needs a prompt and a completion that tokenize to at least one token each, got "
                f"{len(prompt)} prompt and {len(completion)} completion tokens for {conversation!r}."
            )
        return torch.tensor(prompt + completion, device=device), len(prompt)

    def _checked_reward(self):
        score = float(self.resolve_reward())
        if not math.isfinite(score):
            raise RuntimeError(f"resolve_reward returned a non-finite score {score}; a step cannot be compared to it.")
        return score

    def _save_adapter(self, score, next_step, history, held_out):
        if self.output_dir is None or not hasattr(self.model, "save_pretrained"):
            return
        directory = Path(self.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory)
        payload = {
            "next_step": next_step,
            "seed": self.seed,
            "sigma": self.sigma,
            "score": score,
            "history": history,
            "held_out": held_out,
            "device": str(next(self.model.parameters()).device),
            "gpu_name": self._gpu_name(),
            "image": env_str("HALO_IMAGE") or None,
            "dataset": self.dataset,
            "model_revision": self.model_revision,
            "rows_hash": hash_rows(self.conversations, self.held_out),
        }
        (directory / STATE_FILENAME).write_text(json.dumps(payload) + "\n")

    def _read_resume(self, directory):
        path = Path(directory)
        state_path = path / STATE_FILENAME
        adapter_path = path / ADAPTER_FILENAME
        if not state_path.is_file():
            raise FileNotFoundError(
                f"WeightEditTrainer resume needs {STATE_FILENAME} in {path}, written after the adapter. "
                "A directory without it is not a finished save."
            )
        if not adapter_path.is_file():
            raise FileNotFoundError(
                f"WeightEditTrainer resume found {STATE_FILENAME} in {path} but no {ADAPTER_FILENAME}. "
                "The adapter is written first; this directory is incomplete."
            )
        state = json.loads(state_path.read_text())
        if state.get("seed") != self.seed or state.get("sigma") != self.sigma:
            raise ValueError(
                f"{state_path} was saved with seed={state.get('seed')!r} and sigma={state.get('sigma')!r}, "
                f"and this trainer has seed={self.seed} and sigma={self.sigma}."
            )
        next_step = state.get("next_step")
        if isinstance(next_step, bool) or not isinstance(next_step, int) or not 1 <= next_step <= self.steps + 1:
            raise ValueError(
                f"{state_path} next_step={next_step!r} is outside 1..{self.steps + 1}, the steps this trainer runs."
            )
        score = state.get("score")
        if isinstance(score, bool) or not isinstance(score, int | float) or not math.isfinite(score):
            raise ValueError(f"{state_path} score={score!r} is not a finite number.")
        history = state.get("history", [])
        if not isinstance(history, list):
            raise ValueError(f"{state_path} history={history!r} is not a list of steps.")
        saved_hash = state.get("rows_hash")
        if saved_hash is not None and saved_hash != hash_rows(self.conversations, self.held_out):
            raise ValueError(
                f"{state_path} rows_hash does not match the rows this trainer is scoring. Resume on the same rows."
            )
        saved_revision = state.get("model_revision")
        if saved_revision is not None and self.model_revision is not None and saved_revision != self.model_revision:
            raise ValueError(
                f"{state_path} was saved with model_revision={saved_revision!r}, and this trainer has "
                f"model_revision={self.model_revision!r}."
            )
        return next_step, float(score), history

    def _gpu_name(self) -> str:
        """The card the parameters sit on. ``cpu`` when the forward does not run on a GPU."""
        device = next(self.model.parameters()).device
        if device.type != "cuda":
            return "cpu"
        return torch.cuda.get_device_name(device)

    def _model_name(self):
        config = getattr(self.model, "config", None)
        return getattr(config, "_name_or_path", "") or type(self.model).__name__

    def _lora_summary(self):
        configs = getattr(self.model, "peft_config", {})
        adapters = [
            f"{name}: r={config.r}, targets={sorted(config.target_modules)}" for name, config in configs.items()
        ]
        return "; ".join(adapters) or f"{len(self.lora_b)} B matrices"

    def _step_seed(self, step):
        # The run seed in the high bits, so two steps of one run never share a stream.
        return (self.seed << 32) + step
