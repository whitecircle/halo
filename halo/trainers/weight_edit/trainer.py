"""Weight-edit trainer. ``train`` nudges every LoRA B matrix with seeded noise and keeps a nudge the score favors.

The shared loop is refused: it would run a backward pass and an optimizer step.
"""

import math
import time

import torch
from transformers import Trainer

from halo.log import info_logger
from halo.runtime.ranks import is_multi_rank_run, launcher_global_world_size
from halo.trainers.distributed_trainer import DistributedTrainerMixin

logger = info_logger(__name__)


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
        steps = kwargs.pop("steps", 20)
        sigma = kwargs.pop("sigma", 1e-3)
        seed = kwargs.pop("seed", 0)
        if args or kwargs:
            raise NotImplementedError(
                "WeightEditTrainer takes only model=, processing_class=, conversations=, steps=, sigma= and seed= "
                f"as keywords; training arguments and datasets are not wired yet (got {len(args)} positional and "
                f"{sorted(kwargs)} keyword arguments)."
            )
        if model is None or processing_class is None or not conversations:
            raise ValueError(
                "WeightEditTrainer needs model= (a PEFT LoRA model), processing_class= (its tokenizer) and "
                "conversations= (a non-empty list of {'prompt', 'completion'} dicts)."
            )
        if steps < 1 or not sigma > 0:
            raise ValueError(f"WeightEditTrainer needs steps >= 1 and sigma > 0, got steps={steps}, sigma={sigma}.")
        # `_step_seed` puts the run seed in the high 32 bits of torch's unsigned 64-bit seed.
        if not 0 <= seed < 2**32:
            raise ValueError(f"WeightEditTrainer needs 0 <= seed < 2**32, got seed={seed}.")
        self.model = model
        self.processing_class = processing_class
        self.conversations = list(conversations)
        self.steps = steps
        self.sigma = sigma
        self.seed = seed
        self.lora_b = {name: param for name, param in model.named_parameters() if "lora_B" in name}
        if not self.lora_b:
            raise ValueError(
                f"{type(model).__name__} has no parameter named like 'lora_B'; wrap the model with "
                "peft.get_peft_model and a LoraConfig first."
            )
        device = next(model.parameters()).device
        self.scored_rows = [self._tokenize(conversation, device) for conversation in self.conversations]

    def train(self, resume_from_checkpoint=None, *args, **kwargs):
        """Run ``steps`` nudge-score-keep rounds on one process and return the scores and per-step history.

        Raises on a resume path, any extra argument, a multi-rank process group or a non-finite score.
        Does not call the stock training loop.
        """
        if resume_from_checkpoint is not None or args or kwargs:
            raise NotImplementedError(
                "WeightEditTrainer.train takes no arguments yet: resume and trainer arguments are not wired "
                f"(got resume_from_checkpoint={resume_from_checkpoint!r}, {len(args)} positional and "
                f"{sorted(kwargs)} keyword arguments)."
            )
        # torchrun sets WORLD_SIZE before any process group exists, and this trainer never starts one.
        if is_multi_rank_run() or launcher_global_world_size() > 1:
            raise RuntimeError("WeightEditTrainer runs on one process; launch it with python, not torchrun.")
        # Dropout would score the same weights differently from one step to the next.
        self.model.eval()
        run_start = time.perf_counter()
        start_score = self._checked_reward()
        logger.info(
            "weight edit: model %s, LoRA %s, %d conversations, %d steps, sigma %g, seed %d, start score %.6g",
            self._model_name(),
            self._lora_summary(),
            len(self.conversations),
            self.steps,
            self.sigma,
            self.seed,
            start_score,
        )
        score = start_score
        history = []
        for step in range(1, self.steps + 1):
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
            history.append(
                {"step": step, "seed": step_seed, "before": before, "after": after, "kept": kept, "seconds": seconds}
            )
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
        kept_count = sum(entry["kept"] for entry in history)
        logger.info(
            "weight edit done: score %.6g -> %.6g, kept %d/%d, %.2fs",
            start_score,
            score,
            kept_count,
            self.steps,
            time.perf_counter() - run_start,
        )
        return {
            "start_score": start_score,
            "final_score": score,
            "kept": kept_count,
            "steps": self.steps,
            "history": history,
        }

    def build_perturbation(self, step):
        """One Gaussian nudge of std ``sigma`` per LoRA B matrix, keyed by name; the same ``(seed, step)`` replays it."""
        generator = torch.Generator().manual_seed(self._step_seed(step))
        return {
            name: (torch.randn(param.shape, generator=generator) * self.sigma).to(param.device, param.dtype)
            for name, param in self.lora_b.items()
        }

    def resolve_reward(self):
        """The mean log-probability of every completion token given the tokens before it, over all conversations."""
        total, count = 0.0, 0
        with torch.no_grad():
            for input_ids, prompt_length in self.scored_rows:
                logits = self.model(input_ids=input_ids[None]).logits[0, prompt_length - 1 : -1].float()
                targets = input_ids[prompt_length:]
                total += logits.log_softmax(-1).gather(-1, targets[:, None]).sum().item()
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
