"""Body of the push-exactness suite: a push of the unchanged checkpoint leaves a live server's log-probs where they
were. Scored on the prompt log-probs of fixed token rows through the clients' own re-score, against the bar the row
measures: twice the server's run-to-run noise, with a floor for a server that repeats itself exactly. A second push
with one tensor scaled must clear that bar, or the bar proves nothing; text rows never reach a vision tensor, so the
scaled one sits in a text tower. After one real optimizer step, a push must leave the server computing what the trainer
computes, within the gap the two already had before the step. On a family whose bf16 routing noise makes that gap large
(Laguna, Gemma 4) the bar is gross, so ``--reach`` scales each forwarded name in turn: an engine that drops a name
answers 200 and an unchanged push reads exact, and only a change that fails to reach the served model shows it."""

import argparse
import math
import re
import sys
from pathlib import Path

import requests
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from halo.checkpoint.tools.vision_reattach import reattach_vision_tower
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_flag, env_str
from halo.models.introspection.config_access import config_model_types
from halo.models.moe.balancing import is_balancing_state_key
from halo.models.upstream.qwen4_processor import RELEASE_TOKENIZER_SUBFOLDER
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.runtime.collectives import broadcast_from_rank0
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.rollout.weight_push import (
    reject_unsyncable_model,
    resolve_served_spelling,
    sync_weights_to_client,
)
from halo.weight_sync.registry import resolve_weight_sync_client, rollout_backends
from tests.common.harness import Ctx
from tests.common.models import (
    BAILING_MOE_LING_MINI,
    GEMMA4_26B_A4B,
    GLM4_FLASH,
    GLM5_3_FLASH,
    GPT_OSS_20B,
    LAGUNA_XS_2_1,
    LFM2_24B_A2B,
    MINISTRAL_3_3B,
    MUSE_GLIMMER_30B,
    QWEN3_0_6B,
    QWEN3_5_MOE_35B,
    QWEN3_6_MOE_35B,
    QWEN3_8_FLASH_NEXT,
    QWEN3_30B_A3B,
)
from tests.common.on_policy_e2e import PolicyLayout, load_policy
from tests.common.qwen4_moe_release import RELEASE_REPO as QWEN4_RELEASE
from tests.common.rank_log import log
from tests.common.resume_export import save_gathered_ep
from tests.common.tiny_models import (
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    build_tiny_family_checkpoint,
    randomized_weights,
    shared_tiny_family_checkpoint,
)
from tests.common.weight_sync import SGLANG_SERVER_URL, weight_transfer_port

WORLD_SIZE = 2
# The families served from a tiny checkpoint the row writes (``--write-checkpoint``) or the Step-3.7 suite does
# (tests/gpu/trainers/grpo/test_step3p7_vllm_weight_sync_e2e.py), each named by the env var holding its directory.
TINY_CHECKPOINT_KNOBS = {
    "glm5_next": "HALO_TEST_GLM5_NEXT_MODEL",
    "qwen4_exp_text": "HALO_TEST_QWEN4_EXP_MODEL",
    "qwen4_moe_text": "HALO_TEST_QWEN4_MOE_MODEL",
    "step3p7": "HALO_TEST_STEP3P7_MODEL",
}
# Where a written tiny checkpoint takes its tokenizer, chat template and image-processor files: the served architecture
# builds its multimodal processor from the checkpoint.
_TINY_CHECKPOINT_HUB = {"glm5_next": GLM5_3_FLASH, "qwen4_exp_text": QWEN3_8_FLASH_NEXT}
_TINY_CHECKPOINT_HUB_FILES = ("tokenizer*", "special_tokens_map.json", "chat_template*", "*processor*.json")
# The families whose served layout is the trainer's own gathered save, not transformers': Flash-Next's composite, with
# the release's output gate, an indexer budget its server's top-k kernel takes (k = budget / compress ratio is 512,
# 1024 or 2048) and a width at which the server's hyper-connection mix runs its padded kernel (hc_count * hidden a
# multiple of 2048), whose tiny roster config has none of the three.
_GATHERED_TINY_CHECKPOINTS = {
    "qwen4_exp_text": (
        TINY_MOE_VLM_FAMILIES["qwen4_exp"],
        {"output_gate_type": "sigmoid", "indexer_budget": 2048, "hidden_size": 512},
    ),
    "qwen4_moe_text": (TINY_MOE_VLM_FAMILIES["qwen4_moe"], {"indexer_budget": 2048, "hidden_size": 512}),
}
# The families that train through the text tower alone (``text_only_model``): their served checkpoint is the composite
# that reattach_vision_tower.py rebuilds around the gathered text export, read under the release's own tokenizer.
_TEXT_ONLY_TINY_CHECKPOINTS = {"qwen4_moe_text": (QWEN4_RELEASE, RELEASE_TOKENIZER_SUBFOLDER)}
# Every serving family plus Qwen3.6, a second release of Qwen3.5's block, the dense towers a MoE family's composite
# spelling wraps that a sync is validated for (Ministral 3 under ``mistral3``), and Muse Glimmer's release, whose layer
# layout the engines derive by a stride rule no hub tiny checkpoint meets.
CHECKPOINTS: dict[str, str | None] = {
    "bailing_moe": BAILING_MOE_LING_MINI,
    "gemma4_text": GEMMA4_26B_A4B,
    "glm4_moe_lite": GLM4_FLASH,
    "gpt_oss": GPT_OSS_20B,
    "laguna": LAGUNA_XS_2_1,
    "lfm2_moe": LFM2_24B_A2B,
    "mistral3": MINISTRAL_3_3B,
    "muse_glimmer": MUSE_GLIMMER_30B,
    "qwen3": QWEN3_0_6B,
    "qwen3_5_moe_text": QWEN3_5_MOE_35B,
    "qwen3_6_moe_text": QWEN3_6_MOE_35B,
    "qwen3_moe": QWEN3_30B_A3B,
    **{family: env_str(knob) for family, knob in TINY_CHECKPOINT_KNOBS.items()},
}
# That checkpoint's auto_map exists for the server's config parse; the trainer takes the native class, as its suite does.
_TRAINER_LOAD_OVERRIDES = {
    "qwen4_exp_text": {"trust_remote_code": False, "attn_implementation": "sdpa"},
    "qwen4_moe_text": {"trust_remote_code": False, "attn_implementation": "sdpa", "text_only_model": True},
    "step3p7": {"trust_remote_code": False, "attn_implementation": "sdpa"},
}
# Prose, code and a second language, so the rows reach many experts.
_TEXT = (
    "The river bends twice before it reaches the old mill, where the water slows and turns green. Farmers along its "
    "banks measure the season by the height of the reeds, and the miller keeps a ledger of every flood since his "
    "grandfather built the wheel. In 1887 the stone bridge was finished, and the first train crossed the valley three "
    "years later, carrying coal, letters and a brass band. def merge(a, b):\n    out = []\n    while a and b:\n"
    "        out.append(a.pop(0) if a[0] < b[0] else b.pop(0))\n    return out + a + b\nThe sum of the first ten "
    "primes is 129, and their product has ten digits. What would change if the river ran north instead? Une rivière "
    "coule sous le pont, et les enfants comptent les bateaux. "
)
_TEXT_REPEATS = 40
# The first row is short enough for a server's small-batch paths (SGLang's hyper-connection mix reads its own copy of
# a weight at 24 tokens or fewer).
_SHORT_ROW_LENGTH = 16
_ROW_LENGTHS = (_SHORT_ROW_LENGTH, 32, 64, 128, 256, 512, 1024)
_ROW_STRIDE = 7
_BASELINE_RUNS = 3
_NOISE_MARGIN = 2
_BAR_FLOOR = 1e-5
_CONTROL_SCALE = 1.01
# A text attention weight past the first layer, whichever layer type the family starts with.
_CONTROL_TENSOR = re.compile(r"layers\.\d*[1-9]\.(self_attn|attention)\.")
# A DSA or QSA indexer weight only ranks keys, and scaling it leaves the ranking where it was. A projector maps image
# features into the text tower, which a text row never carries.
_NO_TEXT_ROW_REACHES = re.compile(r"vision|visual|audio|mtp|indexer|multi_modal_projector")
_LAYER_INDEX = re.compile(r"\.\d+(?=\.)")
# What a push without a family's declared buffers does: vLLM's reload rebuilds the module they sit on from
# uninitialized storage, while SGLang's loader copies name by name.
_LEAVING_THEM_OUT_MOVES_THE_SERVER = {"vllm": True, "sglang": False}
_REAL_STEP_LEARNING_RATE = 2e-4
# Flash-Next's router flips make its trainer-to-server floor large, so its step has to move the trainer past twice that.
_REAL_STEP_LEARNING_RATES = {"qwen4_exp_text": 1e-3, "qwen4_moe_text": 1e-3}
_REAL_STEP_ROW = 4  # 256 tokens, inside every server window
# The clone and Adam's two moments of every parameter do not fit beside ep1's copies on a 60 GB checkpoint.
_REAL_STEP_STRIDE = 4
_TRAINER_GAP_MARGIN = 2
_TRAINER_GAP_FLOOR = 0.01
# Where a sampled token sits: the positions an IS ratio mostly reads, reported beside the mean over rare ones.
_CONFIDENT_LOGPROB = math.log(0.1)


def parse_row(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=sorted(CHECKPOINTS), required=True)
    parser.add_argument("--backend", choices=rollout_backends())
    parser.add_argument("--ep-size", type=int, default=1)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--reach", action="store_true", help="scale each forwarded name in turn, one push each")
    parser.add_argument(
        "--reach-leave-out", default=None, help="negative control: this name pattern's reach round must fail"
    )
    parser.add_argument(
        "--write-checkpoint", type=Path, help="write this family's tiny checkpoint to DIR and exit (needs the Hub)"
    )
    args = parser.parse_args(argv)
    if args.backend is None and args.write_checkpoint is None:
        parser.error("--backend is required unless --write-checkpoint is given")
    return args


def write_tiny_checkpoint_if_asked(row: argparse.Namespace) -> None:
    """Rank 0 writes the row's seeded tiny checkpoint under the release's tokenizer and processor files, then exits."""
    if row.write_checkpoint is None:
        return
    if row.family in _GATHERED_TINY_CHECKPOINTS:
        return
    if row.family not in _TINY_CHECKPOINT_HUB:
        sys.exit(f"--write-checkpoint covers {sorted(_TINY_CHECKPOINT_HUB)}, not {row.family}")
    snapshot_download(
        _TINY_CHECKPOINT_HUB[row.family],
        allow_patterns=list(_TINY_CHECKPOINT_HUB_FILES),
        local_dir=row.write_checkpoint,
    )
    tokenizer = AutoTokenizer.from_pretrained(row.write_checkpoint)
    build_tiny_family_checkpoint(TINY_MOE_FAMILIES[row.family], str(row.write_checkpoint), tokenizer)
    log(f"wrote {row.family}'s tiny checkpoint to {row.write_checkpoint}")
    sys.exit(0)


def write_gathered_tiny_checkpoint(ctx: Ctx, row: argparse.Namespace) -> dict:
    """COLLECTIVE. The row's seeded tiny model, written by the trainer's own gathered save under the release's tokenizer
    and processor files: the layout the release's server reads (fused experts, the n-gram table in table-only files).
    A text-only family's export goes through reattach_vision_tower.py onto the tiny composite it was loaded from."""
    family, overrides = _GATHERED_TINY_CHECKPOINTS[row.family]
    target = str(row.write_checkpoint)
    text_only = row.family in _TEXT_ONLY_TINY_CHECKPOINTS
    export = f"{target}.text" if text_only else target
    if text_only:
        # The release's own compat tokenizer, from the Hub cache; the gathered save writes it at the export's root.
        repo, subfolder = _TEXT_ONLY_TINY_CHECKPOINTS[row.family]
        hub = snapshot_download(repo, allow_patterns=[f"{subfolder}/*"])
        tokenizer = AutoTokenizer.from_pretrained(hub, subfolder=subfolder)
    else:
        if ctx.rank == 0:
            snapshot_download(
                _TINY_CHECKPOINT_HUB[row.family], allow_patterns=list(_TINY_CHECKPOINT_HUB_FILES), local_dir=target
            )
        ctx.barrier()
        tokenizer = AutoTokenizer.from_pretrained(target)
    source = shared_tiny_family_checkpoint(
        ctx, family, f"{row.family}_push_exact", tokenizer, 0, edit=randomized_weights(), overrides=overrides
    )
    parallelism = ParallelismConfig(ep_size=ctx.world_size)
    model, _ = load_policy(source, parallelism, None, **_TRAINER_LOAD_OVERRIDES[row.family])
    save_gathered_ep(ctx, model, parallelism, tokenizer, export)
    if text_only and ctx.rank == 0:
        reattach_vision_tower(export, source, target, trust_remote_code=False)
    ctx.barrier()
    return {"checks": {"checkpoint_written": True}, "metrics": {}}


def _server_url(backend: str) -> str:
    return SGLANG_SERVER_URL if backend == "sglang" else env_str("VLLM_SERVER_URL") or "http://localhost:8000"


def _server_answers(backend: str) -> bool:
    return requests.get(f"{_server_url(backend)}/health", timeout=60).ok


def _row_checkpoint(family: str) -> str | None:
    return env_str("HALO_TEST_PUSH_EXACT_MODEL") or CHECKPOINTS[family]


def skip_unless_a_fresh_server_holds_the_row(row: argparse.Namespace) -> None:
    """Decline to run on a server that took another suite's push, which no later push can tell from a moved one, or
    serves another checkpoint; the launcher reads exit 0 with a ``SKIP:`` line and no result as a skip."""
    if not env_flag("HALO_TEST_PUSH_EXACT_FRESH"):
        log("SKIP: set HALO_TEST_PUSH_EXACT_FRESH=1 on a server that has taken no other suite's push")
        sys.exit(0)
    checkpoint = _row_checkpoint(row.family)
    if checkpoint is None:
        log(f"SKIP: --family {row.family} has no default checkpoint (set {TINY_CHECKPOINT_KNOBS[row.family]})")
        sys.exit(0)
    url = _server_url(row.backend)
    served = requests.get(f"{url}/v1/models", timeout=60).json()["data"][0]["id"]
    if served != checkpoint:
        log(f"SKIP: {url} serves {served}, not this row's {checkpoint} (--served-model-name spells it)")
        sys.exit(0)


def _name_pattern(name: str) -> str:
    """A forwarded name with its layer indices collapsed, so one round covers a tensor of every layer."""
    return _LAYER_INDEX.sub(".N", name)


def token_rows(checkpoint: str, limit: int | None) -> list[list[int]]:
    """Rows of the suite's prose and code, whichever fit the server's window, leaving room for the one generated token
    vLLM insists on."""
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    ids = tokenizer(_TEXT * _TEXT_REPEATS, add_special_tokens=False)["input_ids"]
    return [
        ids[index * _ROW_STRIDE : index * _ROW_STRIDE + length]
        for index, length in enumerate(_ROW_LENGTHS)
        if limit is None or length < limit
    ]


def served_logprobs(client, rows: list[list[int]]) -> list[float]:
    """The served log-prob of every token of ``rows`` after each row's first, through the client's re-score."""
    return [value for row in rows for value in client.score_completion_logprobs(row[:1], row[1:])]


def logprob_difference(reference: list[float], scores: list[float]) -> dict[str, float]:
    gaps = [abs(a - b) for a, b in zip(reference, scores, strict=True)]
    finite = all(math.isfinite(value) for value in (*reference, *scores))
    return {
        "max": max(gaps) if finite else math.inf,
        "mean": sum(gaps) / len(gaps) if finite else math.inf,
        "differ": sum(gap != 0 for gap in gaps),
    }


@torch.no_grad()
def trainer_logprobs(model, rows: list[list[int]], device) -> list[float]:
    """COLLECTIVE: every rank forwards the same rows in the same order. The same positions ``served_logprobs`` reads."""
    scores: list[float] = []
    for row in rows:
        ids = torch.tensor([row], device=device)
        logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
        scores += logits.log_softmax(-1).gather(1, ids[0, 1:].unsqueeze(1)).squeeze(1).tolist()
    reshard_fsdp2_modules(model)
    return scores


def _take_one_real_step(
    model, stepped: list[tuple[str, torch.nn.Parameter]], row: list[int], device, learning_rate: float
) -> None:
    """COLLECTIVE. Cross-entropy off the logits, as a family's ``labels`` path may want training-only inputs."""
    optimizer = AdamWBF16(stepped, lr=learning_rate, weight_decay=0.0)
    ids = torch.tensor([row], device=device)
    F.cross_entropy(model(input_ids=ids, use_cache=False).logits[0, :-1].float(), ids[0, 1:]).backward()
    reshard_fsdp2_modules(model)
    optimizer.step()
    model.zero_grad(set_to_none=True)


class _RoundSender:
    """What one round's gather sends through: the real client, less the names ``leave_out`` ends, with the first control
    tensor scaled when ``scale`` is set, or every tensor of ``scale_pattern``. ``patterns`` records what was forwarded,
    and whether any of each pattern holds a nonzero value, as scaling zeros moves nothing."""

    def __init__(
        self,
        client,
        *,
        scale: bool = False,
        leave_out: tuple[str, ...] = (),
        scale_pattern: str | None = None,
        leave_out_patterns: tuple[str, ...] = (),
    ):
        self._client = client
        self._leave_out = leave_out
        self._leave_out_patterns = leave_out_patterns
        self._scale = scale
        self._scale_pattern = scale_pattern
        self.scaled: str | None = None
        self.forwarded = 0
        self.patterns: dict[str, bool] = {}

    def scope_co_load_groups(self, module_names) -> None:
        self._client.scope_co_load_groups(module_names)

    def update_named_param(self, name: str, weights: torch.Tensor) -> None:
        if self._leave_out and name.endswith(self._leave_out):
            return
        if _name_pattern(name) in self._leave_out_patterns:
            return
        self.forwarded += 1
        if (
            self._scale
            and self.scaled is None
            and weights.ndim >= 2
            and _CONTROL_TENSOR.search(name)
            and not _NO_TEXT_ROW_REACHES.search(name)
        ):
            self.scaled = name
            weights = weights * _CONTROL_SCALE
        pattern = _name_pattern(name)
        self.patterns[pattern] = self.patterns.get(pattern, False) or bool(weights.any())
        if pattern == self._scale_pattern:
            weights = weights * _CONTROL_SCALE
        self._client.update_named_param(name, weights)

    def finish_weight_update(self) -> None:
        self._client.finish_weight_update()

    def abort_weight_update(self) -> None:
        self._client.abort_weight_update()


def _reach_patterns(forwarded: dict[str, bool], client, model_types: set[str]) -> list[str]:
    """The names a change must move the served log-probs through: those holding a value, off a tower no text row reaches,
    less a balancing bias this engine's loader declares it drops."""
    dropped = bool(client.DROPPED_BALANCING_BIAS_MODEL_TYPES & model_types)
    return sorted(
        pattern
        for pattern, nonzero in forwarded.items()
        if nonzero and not _NO_TEXT_ROW_REACHES.search(pattern) and not (dropped and is_balancing_state_key(pattern))
    )


def run_push_exactness(ctx: Ctx, row: argparse.Namespace) -> dict:
    """COLLECTIVE: every rank gathers each round; rank 0 forwards and scores."""
    checkpoint = _row_checkpoint(row.family)
    model, _ = load_policy(
        checkpoint,
        PolicyLayout(ep_size=row.ep_size, tp_size=row.tp_size).parallelism_config(),
        None,
        **_TRAINER_LOAD_OVERRIDES.get(row.family, {}),
    )
    reject_unsyncable_model(
        model, row.backend, validated_composite_push=DistributedAsyncEnvironmentalGRPOTrainer.VALIDATED_COMPOSITE_PUSH
    )
    spelling = resolve_served_spelling(model.config, row.backend)
    group_port = weight_transfer_port(f"HALO_TEST_{row.backend.upper()}_GROUP_PORT")
    declared = tuple(
        sorted(
            {
                attr
                for _, layer in named_ep_layers(model)
                if layer.FAMILY.engine_loaded_buffers is not None
                for attr in layer.FAMILY.engine_loaded_buffers.attrs
            }
        )
    )

    client = rows = baseline = None
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    bar = _BAR_FLOOR
    if ctx.rank == 0:
        client = resolve_weight_sync_client(row.backend)(
            base_url=_server_url(row.backend), group_port=group_port, connection_timeout=600
        )
        client.init_communicator(device=ctx.device)
    window = broadcast_from_rank0(client.served_max_model_len() if ctx.rank == 0 else None)
    rows = token_rows(checkpoint, window)
    if ctx.rank == 0:
        baseline, *repeats = [served_logprobs(client, rows) for _ in range(_BASELINE_RUNS)]
        noise = max(logprob_difference(baseline, repeat)["max"] for repeat in repeats)
        bar = max(_NOISE_MARGIN * noise, _BAR_FLOOR)
        checks["baseline_is_finite"] = math.isfinite(noise)
        metrics |= {"noise": noise, "bar": bar, "positions": len(baseline)}
        log(f"  {checkpoint} on {row.backend}: {len(baseline)} positions, noise {noise:.3e}, bar {bar:.3e}")

    def pushed(label: str, **sender_args) -> tuple[dict[str, float], _RoundSender | None]:
        """One full push and, on rank 0, how far it left the served log-probs from the baseline."""
        sender = _RoundSender(client, **sender_args) if ctx.rank == 0 else None
        sync_weights_to_client(model, sender, ctx.rank == 0, True, spelling=spelling)
        ctx.barrier()
        if ctx.rank != 0:
            return {}, None
        scored = served_logprobs(client, rows)
        moved = logprob_difference(baseline, scored)
        short = slice(0, len(rows[0]) - 1)
        moved["short_max"] = logprob_difference(baseline[short], scored[short])["max"]
        metrics.update({f"{label}/{key}": value for key, value in moved.items()})
        metrics[f"{label}/forwarded"] = sender.forwarded
        log(f"  {label}: {moved} over {sender.forwarded} forwarded tensors, scaled {sender.scaled}")
        return moved, sender

    def stays(moved: dict[str, float]) -> bool:
        return moved["max"] <= bar

    try:
        moved, sender = pushed("unchanged")
        if ctx.rank == 0:
            checks["unchanged_push_leaves_the_served_log_probs"] = stays(moved)
            forwarded_patterns = sender.patterns

        moved, sender = pushed("scaled", scale=True)
        if ctx.rank == 0:
            checks["control_scaled_a_text_tensor"] = sender.scaled is not None
            checks["control_moved_past_the_bar"] = not stays(moved)

        moved, _ = pushed("restored_after_scaling")
        if ctx.rank == 0:
            checks["unchanged_push_restores_the_control"] = stays(moved)

        if declared:
            moved, _ = pushed("buffers_left_out", leave_out=declared)
            if ctx.rank == 0:
                checks["leaving_the_declared_buffers_out_acts_as_the_engine_loader_says"] = (
                    stays(moved) != _LEAVING_THEM_OUT_MOVES_THE_SERVER[row.backend]
                )

            moved, _ = pushed("restored_after_leaving_out")
            if ctx.rank == 0:
                checks["unchanged_push_restores_the_buffers"] = stays(moved)

        if row.reach:
            model_types = set(config_model_types(getattr(model, "config", None)))
            patterns = broadcast_from_rank0(
                _reach_patterns(forwarded_patterns, client, model_types) if ctx.rank == 0 else None
            )
            unreached, unreached_short = [], []
            for pattern in patterns:
                leave_out = (pattern,) if pattern == row.reach_leave_out else ()
                moved, _ = pushed(f"reach/{pattern}", scale_pattern=pattern, leave_out_patterns=leave_out)
                if ctx.rank == 0 and stays(moved):
                    unreached.append(pattern)
                elif ctx.rank == 0 and moved["short_max"] <= bar:
                    unreached_short.append(pattern)
            moved, _ = pushed("restored_after_reach")
            if ctx.rank == 0:
                log(
                    f"  reach: {len(patterns) - len(unreached)} of {len(patterns)} names moved the server: {unreached}"
                    f"; not the {_SHORT_ROW_LENGTH}-token row: {unreached_short}"
                )
                metrics["reach/patterns"] = len(patterns)
                checks["every_forwarded_name_reaches_the_served_model"] = not unreached
                # A server's small-batch path can read a copy a push never refreshes; only a row that short shows it.
                checks["every_forwarded_name_reaches_the_short_row"] = not unreached_short
                checks["unchanged_push_restores_the_reach_rounds"] = stays(moved)

        # TP's replicated parameters take the trainer's gradient sweep, which this one step does not run.
        if row.tp_size == 1:
            model.eval()
            before_step = trainer_logprobs(model, rows, ctx.device)
            trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
            stepped = trainable[::_REAL_STEP_STRIDE]
            saved = [(param, param.detach().clone()) for _, param in stepped]
            _take_one_real_step(
                model,
                stepped,
                rows[_REAL_STEP_ROW],
                ctx.device,
                _REAL_STEP_LEARNING_RATES.get(row.family, _REAL_STEP_LEARNING_RATE),
            )
            after_step = trainer_logprobs(model, rows, ctx.device)
            moved, _ = pushed("after_a_real_step")
            if ctx.rank == 0:
                floor = logprob_difference(before_step, baseline)
                stale = logprob_difference(after_step, baseline)
                served_scores = served_logprobs(client, rows)
                served = logprob_difference(after_step, served_scores)
                confident = [index for index, score in enumerate(served_scores) if score > _CONFIDENT_LOGPROB]
                metrics |= {"trainer_gap/floor": floor["mean"], "trainer_gap/stale": stale["mean"]}
                metrics["trainer_gap/after_push"] = served["mean"]
                metrics["trainer_gap/after_push_confident"] = (
                    logprob_difference(
                        [after_step[index] for index in confident], [served_scores[index] for index in confident]
                    )["mean"]
                    if confident
                    else 0.0
                )
                log(f"  trainer against served: floor {floor}, stale {stale}, after the push {served}")
                checks["a_real_step_moved_the_trainer_past_the_floor"] = (
                    stale["mean"] > _TRAINER_GAP_MARGIN * floor["mean"]
                )
                checks["a_push_after_a_real_step_moved_the_server"] = not stays(moved)
                checks["a_push_after_a_real_step_serves_the_trainer"] = served["mean"] <= max(
                    _TRAINER_GAP_MARGIN * floor["mean"], _TRAINER_GAP_FLOOR
                )
            with torch.no_grad():
                for param, weights in saved:
                    param.copy_(weights)
            moved, _ = pushed("restored_after_the_real_step")
            if ctx.rank == 0:
                checks["unchanged_push_restores_the_real_step"] = stays(moved)
    finally:
        if client is not None:
            client.close_communicator()
    if ctx.rank == 0:
        # A close that leaves the engine wedged passes every round above and fails the next trainer at launch.
        checks["server_answers_after_the_close"] = _server_answers(row.backend)
    return {"checks": ctx.broadcast_checks(checks), "metrics": metrics}
