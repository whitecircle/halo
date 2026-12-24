# Online SDPG

Self-Distilled Policy Gradient ([arXiv:2606.04036](https://arxiv.org/abs/2606.04036)) is [Online GRPO (RLVR)](../grpo/online.md) plus a privileged-teacher distillation term. Each step, the same policy is re-run under `no_grad` in eval mode with a hint revealing the gold answer, and the student is distilled toward that teacher's next-token distribution: `L = L_GRPO + beta(k)·L_OPD`. `DistributedSDPGTrainer` (`halo/trainers/distillation/sdpg.py`) subclasses the online trainer, so vLLM server rollouts, NCCL weight sync, EP/TP/ETP, the LoRA rules and `balance_rank_tokens` ([Rank balance](../async-grpo/performance.md#rank-balance)) carry over.

Use it when a verifiable answer exists and the policy solves too few prompts for GRPO's group signal alone. At `sdpg_beta_base: 0` the trainer is plain online GRPO. For a fixed dataset instead of live rollouts use [self-distillation](self-distillation.md). The engine, the families and the axes online GRPO takes carry over (vLLM only, CP and PP refused, [Online GRPO](../grpo/online.md)); `packed_microbatch_tokens` does not ([Refusals](#refusals)).

## Configuration

Every knob lives on the RLVR script arguments and is read only with `use_sdpg: true`; setting one away from its default with the gate off is refused before the model loads. An out-of-range value is refused at parse time, gate on or off. No shipped YAML enables it, so start from `examples/grpo/online/rlvr-online-grpo-template.yaml`, which carries the block commented out.

The hint (`sdpg_hint_template`) is appended to the rendered generation prompt for the teacher forward only; `{answer}` is the one placeholder it fills. `opd_positive_advantage_only` restricts OPD to rows with a positive advantage; `false` distills every completion row. Types, defaults and bounds: [SDPGArguments](../../reference/configuration-reference.md#sdpgarguments) and [OnlineGRPOScriptArguments](../../reference/configuration-reference.md#onlinegrposcriptarguments).

OPD runs on the tokens the GRPO loss trains, so tool-output tokens are excluded. The hint is tokenized and appended to each rollout's prompt ids, so the term is text-only. It reads the pinned `answer` column that `process_for_rlvr` normalizes `answer_field` into. A train dataset without that column raises at construction whenever `sdpg_beta_base` is non-zero and the template names `{answer}`. A loss batch without the teacher prompts raises instead of training plain GRPO.

## Chunked OPD term

`use_chunked_grpo_logprobs: true` builds no `[B, C, V]` plane for either side of the OPD term. The no-grad teacher forward runs first and keeps its hidden states only. Wherever the student scores rows one at a time with their padding trimmed, the teacher forwards its rows the same way.

The GRPO loss forward then hands the term the student's hidden states. The term projects both sides through the head the GRPO sweep gathered, a chunk of positions at a time under a checkpoint. The student's side takes a gradient to the head and starts from the head inputs its log-probs read; the teacher's takes none and skips the head adapters' dropout. Only the positions the gate keeps are projected, so a micro-batch with no positive advantage projects none, while the head is gathered on every rank as GRPO needs it. The term's values are outputs of that forward, so under ZeRO-3 FSDP2 gathers the head again before the backward recomputes them.

On one RTX 5070 Ti, the chunked term adds 2.85 GiB at the peak of a loss step at a 4,096-token completion window, against 9.26 GiB on full logits, which run out of memory from 8,192 tokens. That step is a Qwen3-0.6B full fine-tune in bf16 over two rollouts at a positive advantage.

## Refusals

- **`packed_microbatch_tokens`**: a packed slot cannot pair the student's per-row logits with the teacher pass ([Packed micro-batches](../async-grpo/performance.md#packed-micro-batches)).
- **`moe_backend: mok`** at a non-zero `sdpg_beta_base` with a `sdpg_hint_template` that names `{answer}`, as the default does: MoK sizes its buffers once from the declared row length, and no field bounds the answer the template inserts into every teacher row ([Mixture-of-Kittens backend](../../parallelism/expert-parallelism.md#mixture-of-kittens-backend)).

## Launch

```bash
# vLLM on GPU 7 and the trainer on 0-6, the compose defaults (server setup: Online GRPO)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 torchrun --nproc_per_node=7 \
    scripts/training/grpo/online.py \
    examples/grpo/online/rlvr-online-grpo-template.yaml \
    --use_sdpg=true --sdpg_beta_base=1.0
```

From Python, construct the trainer exactly as the online one plus the SDPG kwargs:

```python
trainer = DistributedSDPGTrainer(
    model=model,
    reward_funcs=[accuracy_reward],
    args=grpo_config,                      # use_vllm=True, vllm_mode="server"
    train_dataset=train_dataset,           # needs an "answer" column
    processing_class=tokenizer,
    parallelism_config=parallelism_config,
    sdpg_answer_field="answer",            # required, like opd_positive_advantage_only
    opd_positive_advantage_only=True,
    sdpg_loss="reverse_kl",
    sdpg_beta_base=1.0,
)
```

## Testing a setup

Run a three-step smoke against a live server before the real run: take one of the smoke configs under `examples/grpo/online/` and add `--use_sdpg=true`. The CPU tests are `pytest tests/cpu/trainers/test_sdpg_trainer.py tests/cpu/trainers/test_distillation_divergences.py -m cpu`. End to end, the dense and MoE `--trainer sdpg` rows of `tests/gpu/trainers/grpo/test_online_grpo_vllm_e2e.py` cover the term. Their `--chunked` rows also check the `opd_loss` of the first step with a non-zero OPD term against the same forward projected unchunked and against the full-logits path.

## What to watch

Two keys on top of the online-GRPO metrics: `opd_beta` (the live coefficient, prefixed `eval_` under evaluation) and `opd_loss`. Treat a finite `opd_loss` with a non-zero `opd_beta` as healthy.

Under evaluation `opd_loss` reads the split's own rows alone. The rest is TRL's online eval, which generates the final round's padding prompts and counts them like real prompts in the GRPO term and its reward, length, KL and clamp metrics ([Online GRPO → What to watch](../grpo/online.md#what-to-watch)).

- `opd_loss` is exactly 0 under `opd_positive_advantage_only: true` when no rollout in the batch earned a positive advantage, so the gate masked every token. Expect it on easy or fully failed batches; persistent zeros mean the verifier never separates a group.
- An OOM the online trainer did not hit comes from the second logits plane. With `use_chunked_grpo_logprobs: false`, OPD reads the student's `[B, C, V]` completion logits off the GRPO loss forward, and the no-grad teacher forward on the prompt+hint+completion sequence builds a second `[B, C, V]` plane, so the step holds both (the divergence itself chunks, [memory](README.md)). Construction weighs the teacher's plane beside GRPO's while `sdpg_beta_base` is non-zero ([the logits plane](../async-grpo/performance.md#the-logits-plane)). Set `use_chunked_grpo_logprobs: true` ([Chunked OPD term](#chunked-opd-term)).
- A missing-answer warning means a row's answer is blank, so the row gets no hint and distills toward an unprivileged teacher. Fix the `answer_field` mapping.

TRL's `use_liger_kernel` is off, as on every online GRPO run ([Forced and refused settings](../grpo/online.md#forced-and-refused-settings)).

## Related pages

- [Online GRPO (RLVR)](../grpo/online.md) · [Self-Distillation](self-distillation.md) · [Distillation Overview](README.md)
- [Configuration Reference](../../reference/configuration-reference.md#onlinegrposcriptarguments): the RLVR script arguments the `sdpg_*` fields extend
