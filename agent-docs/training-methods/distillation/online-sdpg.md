# Online SDPG

Self-Distilled Policy Gradient ([arXiv:2606.04036](https://arxiv.org/abs/2606.04036)) is [Online GRPO (RLVR)](../grpo/online.md) with a privileged-teacher distillation term added. At each step, the same policy is run again under `no_grad` in eval mode, with a hint that reveals the gold answer. The student is then distilled toward the next-token distribution of this teacher, so the loss is `L = L_GRPO + beta(k)·L_OPD`. `DistributedSDPGTrainer` (`halo/trainers/distillation/sdpg.py`) subclasses the online trainer, so vLLM server rollouts, NCCL weight sync, EP/TP/ETP, the LoRA rules and `balance_rank_tokens` ([Rank balance](../async-grpo/performance.md#rank-balance)) all carry over.

Use it when you have a verifiable answer and the policy solves too few prompts for GRPO's group signal alone. At `sdpg_beta_base: 0` you get plain online GRPO. If you have a fixed dataset instead of live rollouts, use [self-distillation](self-distillation.md). The engine, model families and parallelism axes are the same as [Online GRPO](../grpo/online.md): vLLM only, with CP and PP refused. `packed_microbatch_tokens` does not carry over ([Refusals](#refusals)).

## Configuration

Every knob is on the RLVR script arguments and is only read when `use_sdpg: true`. Without it, a knob set away from its default is refused before the model is loaded. An out-of-range value is refused at parse time either way. No shipped YAML enables SDPG, so start from `examples/grpo/online/rlvr-online-grpo-template.yaml`, which has the block commented out.

The hint, given by `sdpg_hint_template`, is appended to the rendered generation prompt for the teacher forward only, and `{answer}` is the only placeholder it fills. `opd_positive_advantage_only` limits OPD to rows with positive advantage; `false` applies it to every completion row. See [SDPGArguments](../../reference/configuration-reference.md#sdpgarguments) and [OnlineGRPOScriptArguments](../../reference/configuration-reference.md#onlinegrposcriptarguments) for the types, defaults and bounds.

OPD applies to the same tokens as the GRPO loss, so it excludes tool-output tokens. The hint is tokenized and appended to each rollout's prompt ids, so the term is text-only. The hint uses the pinned `answer` column, which `process_for_rlvr` normalizes from `answer_field`. A train dataset without that column raises at construction when `sdpg_beta_base` is non-zero and the template names `{answer}`. A loss batch without the teacher prompts raises instead of falling back to plain GRPO.

## Chunked OPD term

`use_chunked_grpo_logprobs: true` avoids materializing a `[B, C, V]` plane for either side of the OPD term. It first runs the no-grad teacher forward and stores only its hidden states. Wherever the student scores rows one at a time with their padding trimmed, the teacher forwards its rows the same way.

The GRPO loss forward then passes the student's hidden states to the term, which projects both sides through the head the GRPO sweep gathered, in chunks of positions under a checkpoint. The student side starts from the head inputs its log-probs read and sends a gradient to the head, while the teacher side sends none and skips the head adapters' dropout. Only the positions the positive-advantage gate keeps are projected, so a micro-batch with no positive advantage projects none. The head is still gathered on every rank, as GRPO needs it. The term's values are outputs of that forward, so under ZeRO-3 FSDP2 gathers the head again before the backward recomputes them.

On one RTX 5070 Ti, the chunked term adds 2.85 GiB at the peak of a loss step at a 4,096-token completion window, and the full-logits term adds 9.26 GiB. Full logits run out of memory starting at an 8,192-token window. These numbers come from a Qwen3-0.6B full fine-tune in bf16 over two rollouts at a positive advantage.

## Refusals

- **`packed_microbatch_tokens`**: the student's per-row logits can't be paired with the teacher pass on a packed slot ([Packed micro-batches](../async-grpo/performance.md#packed-micro-batches)).
- **`moe_backend: mok`** with a non-zero `sdpg_beta_base` and a `sdpg_hint_template` that contains `{answer}`, like the default one. MoK sizes its buffers once, based on the declared row length, and there is no field that bounds the answer that the template inserts into every teacher row ([Mixture-of-Kittens backend](../../parallelism/expert-parallelism.md#mixture-of-kittens-backend)).

## Launch

```bash
# vLLM on GPU 7 and the trainer on 0-6, the compose defaults (server setup: Online GRPO)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 torchrun --nproc_per_node=7 \
    scripts/training/grpo/online.py \
    examples/grpo/online/rlvr-online-grpo-template.yaml \
    --use_sdpg=true --sdpg_beta_base=1.0
```

From Python, construct the trainer as you would the online one and add the SDPG kwargs:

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

Before the real run, run a three-step smoke against a live server: take one of the smoke configs under `examples/grpo/online/` and add `--use_sdpg=true`. The CPU tests are `pytest tests/cpu/trainers/test_sdpg_trainer.py tests/cpu/trainers/test_distillation_divergences.py -m cpu`. The end-to-end coverage is the dense and MoE `--trainer sdpg` rows in `tests/gpu/trainers/grpo/test_online_grpo_vllm_e2e.py`. Their `--chunked` rows also check the `opd_loss` of the first step with a non-zero OPD term against the same forward projected unchunked and against the full-logits path.

## What to watch

On top of the online-GRPO keys, SDPG logs two extra ones: `opd_beta`, which is the live coefficient (and is prefixed `eval_` under evaluation), and `opd_loss`. The run looks healthy if `opd_loss` is finite and `opd_beta` is non-zero.

Under evaluation, `opd_loss` is computed on the split's own rows only. The rest is TRL's online eval, which runs generation on the last round's padding prompts. It counts those as regular prompts for the GRPO term and its reward, length, KL and clamp metrics ([Online GRPO → What to watch](../grpo/online.md#what-to-watch)).

- `opd_loss` is exactly 0 when `opd_positive_advantage_only: true` and no rollout in the batch got a positive advantage, because the gate then masks out every token. This is normal for easy or fully failed batches. If it is persistent, the verifier never separates a group.
- If you get an OOM that you do not get with the online trainer, the extra memory is the second logits plane. With `use_chunked_grpo_logprobs: false`, OPD reads the student's `[B, C, V]` completion logits off the GRPO loss forward, and the no-grad teacher forward on the prompt+hint+completion sequence creates a second `[B, C, V]` plane, so both are live during the step. The divergence computation itself is chunked ([memory](README.md)). Construction accounts for the teacher's plane in addition to the GRPO one while `sdpg_beta_base` is non-zero ([the logits plane](../async-grpo/performance.md#the-logits-plane)). Set `use_chunked_grpo_logprobs: true` to avoid both planes ([Chunked OPD term](#chunked-opd-term)).
- If you see a missing-answer warning, there is a row with a blank answer. This row gets no hint, so it distills toward an unprivileged teacher. Fix the `answer_field` mapping.

TRL's `use_liger_kernel` is off, as on every online GRPO run ([Forced and refused settings](../grpo/online.md#forced-and-refused-settings)).

## Related pages

- [Online GRPO (RLVR)](../grpo/online.md) · [Self-Distillation](self-distillation.md) · [Distillation Overview](README.md)
- [Configuration Reference](../../reference/configuration-reference.md#onlinegrposcriptarguments): the RLVR script arguments the `sdpg_*` fields extend
