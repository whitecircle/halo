# Teacher Distillation

You can use teacher distillation to fit a student to the token-level distribution of a separate, frozen teacher over a fixed dataset. Use it when you have access to a stronger model, whether or not it uses the same tokenizer as the student ([Cross-tokenizer](#cross-tokenizer)). If you don't have one, you can distill the model against its own hinted forward using [self-distillation](self-distillation.md).

The script is `scripts/training/distillation/teacher_distill.py`, and it works for both text and VLM runs. The trainer is `DistributedTeacherDistillationTrainer`. Every loss requires a second whole-model forward through the teacher, which no stage or sequence shard holds, so CP and PP are rejected ([matrix](../../reference/trainer-architecture.md#trainer-compatibility)). EP, TP and ETP apply to the student.

The teacher and the student both live on every rank. The student is held with its optimizer states, and the teacher with its weights only, run under `torch.no_grad()` in `eval()` mode. If you are using [cached teacher targets](#cached-teacher-targets), then only the student is held.

Before any teacher weight is loaded, the script reads the tokenizer and the config of the teacher repo at `teacher_model_revision`. The tokenizer is read from `teacher_tokenizer_subfolder` if that is set, which is required for a Qwen4 teacher.

All losses except `uld` and `uld_hybrid` compare logits token id by token id, so the script raises unless the two tokenizers map every token to the same id. Tokens that were added only to the student (`added_special_tokens`) count as a mismatch, and the error message names `uld` and `uld_hybrid`. The two `vocab_size`s may differ only by embedding padding past the tokenizer, and in that case the two logit rows are compared over the tokenizer's ids. The trainer repeats this check when it is constructed.

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3.5-9B          # student
teacher_model: Qwen/Qwen3.6-35B-A3B          # teacher, same tokenizer/vocab
attn_implementation: sdpa                    # the shipped recipe's pin; unset takes FA4 on Blackwell

distill_loss: kl_divergence
distill_alpha: 0.5                           # 0.5 = even split with CLM
dataset: allenai/tulu-3-sft-mixture
conversation_field: messages
test_size: 0.02

per_device_train_batch_size: 1
gradient_accumulation_steps: 16
learning_rate: 5.0e-05
max_length: 16384
gradient_checkpointing: true
assistant_message_template: "<|im_start|>assistant\n"   # the model's rendered assistant prefix

use_peft: true                               # cuts student optimizer memory; rejected under TP
lora_r: 16
lora_alpha: 16
output_dir: checkpoints/distill-qwen3.5-9b-from-qwen3.6-35b-a3b
```

`distill_alpha` is the weight of the distillation term, and the CLM term gets `1 − distill_alpha`. At `1.0` the CLM term is dropped. Below that, the two terms are combined into one chunked pass over the student logits, so the backward builds a single gradient plane for both.

`distill_temperature` is only used by losses that declare it ([Loss types](#loss-types)). `distill_jsd_beta` is the β of `jensen_shannon` ([Generalized JSD](#generalized-jsd)) and also of the matched term of `uld_hybrid` ([Cross-tokenizer](#cross-tokenizer)). `distill_topk` scores the loss on the teacher's top-k tokens plus a tail bin ([Top-k](#top-k)). Each of these is refused if you set it to something other than its default and the loss doesn't use it.

`apply_hard_labels` scales the distillation term on each token by `(1 − student_prob[label]) · teacher_prob[label]`, a detached weight that does not carry any gradient. `slim` refuses this option because it already scales by its own gold-token weight. `teacher_model_revision` pins the teacher repo. It is not inherited from `model_revision`, because that names a commit in the student's repo.

Over-length conversations are dropped, not truncated. See [TeacherDistillationConfig](../../reference/configuration-reference.md#teacherdistillationconfig) and [TeacherDistillScriptArguments](../../reference/configuration-reference.md#teacherdistillscriptarguments) for the types and default values.

The teacher is loaded in the run's own dtype. An fp32 run would otherwise be distilled against a bf16 teacher, and would fit rounded targets. The teacher also takes the run's `trust_remote_code`.

The student and teacher are loaded under one padded-workload attention request, which is decided on both checkpoints. The aim is that the two forwards that are being compared run on the same backend, wherever both models accept it. On Blackwell, this request is FA2 for a softcapped student. It is SDPA when either model is remote code, or when only the teacher has a softcap, and a softcapped teacher then lands on FA2. Each model resolves the request against its own config, so the teacher's per-family kernel limits apply to the teacher (DeepSeek-V4 eager-only, Gemma 4 head_dim 512).

If you pin `flash_attention_4` and either load keeps it for a softcapped model (Gemma 2 27B as student or teacher), the script raises before any weight loads if a training or evaluation batch has more than one row, because the padded batches get passed to the varlen kernels in FA4 and softcapped attention is kept off those ([Flash Attention](../../optimization/flash-attention.md#model-specific-handling)).

`reset_sinks` applies to both models. A GptOss teacher is refused under `reset_sinks: true` before any weight loads, because a frozen teacher never trains back from neutralized sinks, and gpt-oss-20b without them predicts about 6 nats/token (KL) away from its pretrained self. Set `reset_sinks: false` to keep the sinks live and frozen for both models ([GPT-OSS → Attention sinks](../../models/gpt-oss.md#attention-sinks)). The trainer also refuses a teacher whose load stamped neutralized sinks, which covers one built outside the script.

In the token-level losses, each term is one mean over the tokens that are supervised in the micro-batch. So the tokens in a short row count the same as the tokens in a long row. The cross-tokenizer losses `uld` and `uld_hybrid` are different. Their distillation term is taken over compared groups, not tokens ([Cross-tokenizer](#cross-tokenizer)).

### Loss types

| `distill_loss` | What it computes |
|---|---|
| `kl_divergence` | Forward `KL(teacher ‖ student)` at `distill_temperature`; mode-covering |
| `reverse_kl` | Reverse `KL(student ‖ teacher)` at `distill_temperature`; mode-seeking |
| `mse` | `MSE(teacher_logits, student_logits)` on raw logits |
| `soft_cross_entropy` | `-sum(teacher_probs · log student_probs)` at `distill_temperature` |
| `cosine_similarity` | `1 - cos(teacher_logits, student_logits)`; tolerant of logit-scale differences |
| `jensen_shannon` | Generalized JSD at `distill_jsd_beta` ([below](#generalized-jsd)); symmetric at the default `0.5` |
| `slim` | `KL(teacher ‖ student)` weighted per token by `1 - exp(-teacher_prob[label] / student_prob[label])`, a detached weight |
| `uld` | Teacher of another tokenizer: L1 between the two sides' sorted probabilities per aligned token group ([below](#cross-tokenizer)) |
| `uld_hybrid` | Teacher of another tokenizer: generalized JSD on the vocabulary entries both spell alike, sorted L1 on the rest |

`slim` does not use the loss from the SLIM paper. It uses the weighting described in the [SLIM](https://openreview.net/forum?id=2fc5GOPYip) text, which is larger where the teacher is more confident in the gold token than the student.

The paper's Eq. 4 prints the inverse ratio, `1 − exp(−s/t)`. It also adds the weighted soft cross-entropy over a top-5% teacher to a unit-weight CE term. Here, the full teacher distribution is used and CLM keeps its `1 − distill_alpha` weight.

`distill_temperature` is used by `kl_divergence`, `reverse_kl`, `soft_cross_entropy`, `jensen_shannon`, `slim`, `uld` and `uld_hybrid`. If you set it for `mse` or `cosine_similarity`, which do not take a temperature, the config raises.

All softened divergences except `uld` and `uld_hybrid` are scaled by `distill_temperature²` (Hinton's convention), to keep the scale of the gradient of the distillation term, and therefore its weight against CLM, independent of the temperature.

Both KL directions are per-token divergences at the dataset's prefixes. Sequence-level reverse KL is an expectation over prefixes the student samples itself, which is the on-policy objective that [online SDPG](online-sdpg.md) trains. Off-policy `reverse_kl` is mode-seeking per token only. Similarly, `kl_divergence` equals the sequence-level forward KL only if the dataset completions were sampled from the teacher.

### Generalized JSD

The loss is `JSD_β = β·KL(q ‖ M) + (1 − β)·KL(p ‖ M)`, where `M = β·q + (1 − β)·p`. The teacher is `q` and the student is `p`, the same convention as [GKD](https://arxiv.org/abs/2306.13649) (Eq. 1) and TRL's `beta`.

At `β = 0` it is exactly `kl_divergence`, and at `β = 1` exactly `reverse_kl`. `distill_jsd_beta` must be in `[0, 1]`. The SDPG arms use the same loss with `sdpg_jsd_beta`.

The loss shrinks as you approach either endpoint. Near 0 it is approximately `β·KL(q ‖ p)` and near 1 it is approximately `(1 − β)·KL(p ‖ q)`. At exactly 0 and 1 it jumps to the full KL. If you set β close to an endpoint, you train with a proportionally weak pull. If you want forward or reverse KL, use `kl_divergence` or `reverse_kl`, or set β exactly to `0` or `1` under `jensen_shannon`, but never a β near it. `uld_hybrid` requires β to be strictly between 0 and 1 ([Cross-tokenizer](#cross-tokenizer)).

### Top-k

You can set `distill_topk: k` to score the loss on the teacher's top k tokens, plus one bin for the "tail", meaning the rest of the mass in each distribution. You can only use this with `kl_divergence` and `soft_cross_entropy`, the two losses that are weighted only by the teacher's probabilities. The config refuses it with any other loss.

`k` must be less than the width of the vocabulary that is being compared, because `null` is the full-vocabulary loss. The script refuses to start if `k` covers the width, before any teacher weights are loaded, and the trainer refuses it again when it is constructed.

This is an approximation of the full-vocabulary loss. Merging tokens together into one bin can only decrease or preserve a divergence, so the top-k loss is a lower bound on the full-vocabulary loss.

The teacher's top k are chosen from its full-vocabulary logits, so you do not save any memory with `distill_topk`. The tail bin is the sum of the off-support probabilities, rather than 1 minus the support mass, so that its gradient is not lost when a student's support mass rounds to 1 in fp32. The sum requires an extra copy of each side's log-probs in fp32, but it is done one token chunk at a time.

### Cross-tokenizer

`uld` and `uld_hybrid` are for distilling from a teacher that uses a different tokenizer than the student, and are based on [ULD](https://arxiv.org/abs/2402.12030). They use the same terms as TRL GOLD's `ULDLoss` with `uld_token_merge_strategy: bayesian`, and a test verifies that they match the values given by TRL 1.19.0 for a single row. The teacher is refused if it has the same tokenizer as the student, because the token-level losses compare it exactly.

`examples/distillation/lfm2/distill-lfm2.5-1.2b-from-qwen3-4b-uld.yaml` shows how to distill LFM2.5-1.2B from Qwen3-4B using `uld`. `distill-lfm2.5-1.2b-from-qwen3-4b-tools-uld-hybrid.yaml` in the same folder does the same over multi-turn tool calls using `uld_hybrid`.

The data map renders each conversation with the student's chat template, and the text that the student's tokens spell is passed to the teacher, including the token that closes an open last turn (GLM's `<|user|>`). The teacher sees the student's chat markup as plain text, except that if the teacher also has a marker as a special token, it is tokenized into that single token, as `<|im_end|>` is with two ChatML models.

Each side's tokens are assigned byte spans from the fast tokenizer's offsets, by the same span rules as TRL's `trl.experimental.utils`. A group is closed wherever both sides end a token on the same byte.

If either normalizer applies NFC or NFD, the rendered text is normalized to that form before either side tokenizes it, because a tokenizer that normalizes Unicode can read bytes that the raw text does not have. For example, Qwen's NFC normalizer composes `u` and a combining accent into `ú`. The student trains on this normalized text, which is canonically the same as the raw text.

Before the teacher's weights are loaded, the script raises an error if the two tokenizers use different forms, or if either one uses a compatibility form (NFKC or NFKD). A compatibility form folds characters into other characters (`x²` into `x2`), so the student would be trained on the folded text. If a special token contains one of these characters, it would no longer match.

If a normalizer changes the bytes in any way other than a Unicode form (lowercasing), the script raises an error at the first row, because each token must spell the bytes of its span. The offsets cannot be used to detect this case, because they map the changed text back to the raw text.

A byte-fallback token (Gemma 4) is allowed to spell its span with each space written as `▁`, which is how its normalizer writes spaces, so a `▁` that is in the text itself still maps. A row that is over `max_length` on either side is dropped.

Within a group, each side's distribution is merged with the chain rule: the softened log-probs at the group's last token plus the log-probs of its earlier tokens. A group with a single token therefore keeps its plain distribution. A group is compared when every student token in it is supervised, and neither side has the row's first token, because there is no logit that predicts it. `distillation_loss` is then a single mean over the groups that were compared in the micro-batch. `sft_loss` is still the mean over its supervised tokens.

For `uld`, the probabilities of the two sides are sorted in descending order, the narrower vocabulary is padded with zeros, and the loss is the sum of `|p_s − p_t|`. `uld_hybrid` pairs the vocabulary entries that the two tokenizers spell with the same bytes. It adds the generalized JSD at `distill_jsd_beta` over those entries to the sorted L1 over the rest. The pairing excludes special tokens, `<0xXX>` byte pieces, added tokens the decoder rewrites and bytes that are spelled by two entries. The JSD term floors each merged probability at 1e-8, as in GOLD.

`distill_uld_matched_weight` is the weight on the JSD term, and the L1 term takes the rest. If it is `null`, the matched entries' share of the teacher's vocabulary is used. As in GOLD, neither loss is scaled by `distill_temperature²`.

The config refuses β 0 and 1 under `uld_hybrid`. The matched entries' probabilities are not renormalized, so at either endpoint the term would become a KL over only part of the vocabulary. At the teacher that KL is zero, but this is not its minimum. It becomes negative as the student moves mass onto the matched entries (β 0), or away from them (β 1).

In the interval (0, 1), each entry's term is at least zero, and it is zero only when the two floored probabilities are equal. For example, a student entry at 1e-10 and a teacher entry at 1e-12 both floor to 1e-8, and so they score 0.

Before it loads the teacher's weights, the script refuses to start on any of the following:

- An image run, because the processor renders its rows.
- `tokenizer_backend: gigatoken`, which does not return offsets.
- A `uld_hybrid` pair where no vocabulary entry is spelled the same way in both.
- A tokenizer that is neither a fast ByteLevel BPE nor a byte-fallback BPE whose decoder keeps the leading space. The decoders of Llama 2 and Mistral v0.1 strip it.

`apply_hard_labels` is refused by the config, since it gates on a per-student-token basis. `use_chunked_distillation_loss` is supported for both losses. The teacher's backbone then runs with its own ids, each side is projected at its own group rows, and every chunk of the merge and the sort is run under a checkpoint.

### Chunked loss

With `use_chunked_distillation_loss: true`, none of the loss terms materialize either model's `[tokens, vocab]` logits. Both models are run through their backbone, up to the last hidden state, and only the supervised positions are kept. The supervised positions are then split into token chunks, of the same size as the chunks used in the divergence itself. Each chunk is projected through the two output embeddings, scored and discarded, all under a checkpoint, so the backward re-projects it.

The student's backbone and the chunk loop are run inside the student's own forward call, as is the case for the chunked GRPO scorer. With FSDP2, the output embedding is therefore gathered twice, once for the forward and once for the backward, and a rank with no supervised position still runs its backward. With TP, the output embedding of a dense student is sharded on the vocabulary, whether it is tied or not. The projection reads it in its entirety, and the gradient that is returned to each rank is that rank's slice.

You can train a LoRA adapter on `lm_head`. Each chunk then adds `lora_B(lora_A(dropout(x))) · scaling` to the logits from the base weight, where the dropout is drawn over the whole hidden state in the same way as PEFT's own forward draws it. The family's head transform is applied as on the [chunked GRPO path](../../models/adding-a-model.md#declare-the-head-transform).

Construction refuses:

- a DoRA or other variant adapter on `lm_head`
- a replaced output-head forward. Use an unmodified plain Linear head, or the full-logits path.
- a family whose head transform does not verify
- a composite whose own forward builds its image features into the text model's inputs, like Nemotron 3.5 Super VL. Every other composite's backbone takes `pixel_values`.
- `compute_metrics` or `preprocess_logits_for_metrics`, which read evaluation logits this path never builds.

If your `lm_head` adapter is still merged into its weight when adapters are disabled, the step raises. PEFT's own forward would unmerge the adapter first.

The default path holds about three bf16 `[tokens, vocab]` planes on top of the models themselves: the logits of both models and the gradient of the student logits. At the shipped recipe's 16,384 tokens and 248,320 vocabulary, that is about 23 GiB.

With the flag off, Halo estimates at construction how much memory is needed, as `rows × max_length × vocab × 3 planes`, in the precision of the run (6 B a logit in bf16, 12 B in fp32). It uses the larger of the vocab sizes of the two models. For `uld` and `uld_hybrid` this becomes 5 planes (10 B in bf16, 20 B in fp32), since they also keep the gathered group rows for each side and their gradient.

If the estimate is more than half of the free memory on the device after the teacher is placed, Halo warns you and names the flag. It doesn't raise, because rows are only padded to the length of the longest row in the batch, so `max_length`, which is the context window when unset, is an upper bound that the data might never reach.

On a single RTX 5070 Ti, training Qwen3.5-0.8B from Qwen3.5-2B with LoRA on `lm_head`, the chunked path could handle 16,384-token rows where the default path stopped at 4,096.

The chunked path was 5–7% slower in tokens/s when every position was supervised. But since it doesn't project prompt positions, it was about 35% faster in tokens/s when half of each row was supervised, as when `train_on_completions_only` masks a prompt of that length.

## Cached teacher targets

You can use `scripts/before_training/score_teacher_targets.py` to score the text or image rows of a teacher-distillation YAML with its teacher once and save the results as a cache. The cache follows Random Sampling KD ([Sparse Logit Sampling, arXiv:2503.16870](https://arxiv.org/abs/2503.16870)).

For each supervised position, the producer samples N tokens (with replacement) from the teacher's softmax at `distill_temperature`, and saves the distinct ids with their counts. `t = count / N` is an unbiased estimate of the teacher's probabilities. Therefore, a loss that is linear in them (`kl_divergence` or `soft_cross_entropy`) has the same expected gradient as in full KD, while a top-k target is biased.

If you use `teacher_targets: <dir>` instead of `teacher_model`, the run trains from the cache and never loads the teacher. `kl_divergence` is then `T² · Σ t (log t − log p)` over the drawn ids, and `soft_cross_entropy` is `−T² · Σ t log p`, both over the student's full-vocabulary log-softmax, each with gradient `T (p − t)`.

The `soft_cross_entropy` that is logged is unbiased for the live value. For `kl_divergence`, the log shows `KL(t ‖ p)`, which is greater in expectation than the live `KL(q ‖ p)` by `T² · (H(q) − E[H(t)])`, the entropy that the N draws lose, but its gradient is unaffected. The `distillation_loss` and `eval_loss` of a run on a cache are therefore only comparable to those of runs on the same cache, not to those of a live run or a run on a different cache.

Score the training YAML's own rows first, and then train on them:

```bash
torchrun --nproc_per_node=8 scripts/before_training/score_teacher_targets.py <distill.yaml> \
    --output_dir=<cache dir> --teacher_target_samples=50
python scripts/training/distillation/teacher_distill.py <distill.yaml> \
    --teacher_targets=<cache dir> --teacher_model=null
```

The producer (`halo run score-teacher-targets` on one GPU) reads the same YAML and builds the rows exactly like the training script. Each rank loads a whole copy of the teacher, scores a contiguous slice of the rows from each split, one row per forward, and writes the results to its own Arrow shard in `output_dir/generation-<id>/<split>/`. Because of this, `output_dir` must be on a filesystem that is shared between all of the ranks.

The draws of a row come from a generator seeded by `teacher_target_seed` and the token ids of the row, plus its images on an image run. They are thus independent of the number of ranks and the order of the rows.

`teacher_target_samples` (N) and `teacher_target_seed` are options of the producer ([TeacherTargetScoringArguments](../../reference/configuration-reference.md#teachertargetscoringarguments)), so set them on the producer's command line and not in the YAML, because the training script also reads the YAML and raises on an undeclared key.

For each split, the producer logs the mean, p50, p90 and p99 of the number of distinct tokens that a position keeps, as well as the fraction of positions that keep only a single token. It also logs the mean entropy and mean top-1 probability of the teacher.

The flatter the teacher is, the more distinct tokens it keeps for a position. So if you want the same level of noise in the targets, you need to use a bigger N.

The producer also logs `teacher_draw_variance_mean`, the mean of `1 − Σ p²`. Divide it by N to get the expected squared error of the targets at one position. The noise of an optimizer step also averages out over its supervised positions, and their number is `supervised_positions_per_row` times the rows per step. So if you want to compare two runs, compare `teacher_draw_variance_mean / (N × positions per step)`.

Every rank computes the digest of its own copy of each split. Rank 0 only publishes the cache once all the ranks agree on the number of rows and the digests for each split. This way, no shard contains targets for rows that are not in the manifest.

Halo writes `teacher_targets.json` last. If this file is missing, the cache is not finished.

To score again into a finished cache, you need to set `--overwrite_output_dir=true`. You also need it to rerun after a run fails, because the partial generation leaves `output_dir` non-empty, and without the flag the run stops at the `output_dir` guard. The usual remedy for the guard, `resume_from_checkpoint`, does not apply to the producer.

Every scoring run writes its own shards under a new `generation-<id>/` directory. Until rank 0 replaces the manifest once scoring is done, the previous manifest can still be read. Any run that has already opened it keeps using its shards. The producer does not delete any generation.

You can delete a `generation-<id>/` directory yourself when it is not referenced by the manifest's `splits.<name>.shards` and no longer read by any run.

Before any model is loaded, the producer checks the YAML and refuses to start if the cache could not
serve it. That is the case for:

- A `distill_loss` other than `kl_divergence` and `soft_cross_entropy`.
- `distill_topk`, `apply_hard_labels` or `use_chunked_distillation_loss`.
- A dataset with an `audios` column.
- A dataset that is saved in shards across ranks.
- Node-local output when the run spans more than one node (`DIST_OUTPUT_SHARED_FILESYSTEM=0`).

Each split of the cache is identified the same way as a frozen-reference cache ([offline GRPO](../grpo/offline.md#reference-model)): by the row count, a `token_digest` of `input_ids`, and the settings that a run recomputes (`distill_temperature`, `max_length`, the training dtype). For the identity of an image split, see [Image rows](#image-rows). When a split is attached, every rank checks this before the shards are joined to the rows by row order. All ranks raise on a mismatch, so a cache is never used to train on other rows. At construction, the trainer attaches its train and evaluation rows to the `train` and `test` splits in this way.

Rank 0 reads the manifest once and shares it with every training rank, so all ranks use the same generation. Every rank then memory-maps the shards itself, so if your nodes do not share a filesystem, the cache needs to be at the same path on every node. A single cache can be used for any rank count and is reused across epochs.

The labels are built at collation from settings that the token digest does not see: `train_on_completions_only`, `assistant_message_template` and the EOS set. For that reason the cache also stores the supervised positions of each row, and the collator raises if it finds a row whose labels supervise other positions than the stored ones, even if they supervise the same number.

The cache also records the teacher's identity (its name, revision and vocabulary size) and a digest of its tokenizer's token-to-id map. A student can only use a cache when its tokenizer has the same digest, and when every drawn id is within the range of the logits it compares. If the student compares a different number of logits than the producer sampled from, you must rescore the cache for that student.

Training from a cache has the same restrictions on loss and dataset as scoring. Before loading a model, the training script also refuses:

- a `distill_temperature` different from the producer's, because you can't re-temper counts
- `teacher_model_revision` and `teacher_tokenizer_subfolder`, because there is no teacher repo to read
- a `train_on_completions_only` or `assistant_message_template` different from the producer's. The manifest records these with the EOS set, which is compared once the student's tokenizer is loaded, before any batch. The position check in the collator is kept as the backstop
- a resume from a checkpoint that was trained on a different cache, or on none. The trainer adds `TeacherTargetsCheckpointCallback`, and raises if you pass one in `callbacks`. The callback records a digest of the manifest in each checkpoint's `trainer_state.json`, and the trainer checks that digest on every resume, before any weights are loaded, even when you build the trainer without the script. Re-scoring a cache into the same directory stops the resume, even if the N and teacher are the same

Transformers carries over the entries of a resumed `trainer_state.json` that no live callback rewrites. The recorded digest of a cache would then pass into checkpoints that trained on the live teacher, so a live-teacher run also refuses to resume a checkpoint that recorded a cache.

On a cached run, the default path holds two `[tokens, vocab]` planes instead of three, the student's logits and their gradient. As for a live teacher, CP and PP are rejected, while EP, TP and ETP apply to the student.

At N = 50, the cached run trails the live `kl_divergence` run by 0.1% on held-out forward KL, over three paired runs. Each run is a Qwen3-0.6B-Base student distilled from Qwen3-1.7B on 6,487 UltraChat rows for one epoch, on a single RTX 5070 Ti, with `distill_alpha: 1`, T = 1, bf16 and SDPA.

The cached run took 1,277 s for the epoch, including the 464 s that the producer spent scoring, versus 1,480 s for the live run. The live runs peaked at 15.3 GiB, while the three cached runs peaked at 10.9 to 13.5 GiB. Reusing the cache for a second epoch cost 0.25%.

On image chat, with a flatter teacher (Qwen3.5-0.8B distilled from Qwen3.5-2B, a single seed), N = 50 trails the live run by 1.0% and N = 200 by 0.3%. The image run had about 3,200 supervised positions per optimizer step, while the text runs had about 13,000, so part of that gap may come from the smaller steps and not from the teacher. All of these runs are from the #97 prototype, which drew its targets the same way but trained through its own script.

### Image rows

An image run uses the same two commands to score and to train. Any `per_device_train_batch_size` works, on either padding side.

The rows of an image run are rendered and tokenized at collation, so they have no token ids that could be digested ahead of time. Instead, the producer and every training rank render each row through the processor's chat template. They hash its token ids, before image tokens are expanded, together with the bytes of its image files. No image is decoded. An image that is stored as a path is identified by the content of the file, and the same pixels in another encoding count as another image.

The identity also contains a hash of `processor.to_dict()`, taken after `min_pixels` and `max_pixels` are applied, and of the tokens that the processor writes around an image. The processor settings are part of it because the image size can change while the number of image tokens stays the same. A text run refuses an image cache, and an image run refuses a text cache.

Some chat templates write today's date into a row that has no system message, for example the Hub templates of Ministral 3 and Muse Glimmer. If you score a cache with such a template, it is refused on the next day, even when you resume a run that already trained on it. The date is only checked once, at startup. A training run that passes midnight continues with the new date in its prompts and the old date's targets. To avoid both problems, set `system_prompt` for both the scoring and the training run.

Each rank checks the whole split before the first step, and has to read and hash every image file to do so. The rows are also copied once into a new Arrow file under `HF_DATASETS_CACHE`. If your dataset stores the image bytes itself, you need disk space for a second copy of them.

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/distillation/teacher_distill.py \
    examples/distillation/qwen3_5/distill-qwen3.5-9b-from-qwen3.6-35b-a3b.yaml
```

`halo launch teacher-distill <config> --nproc 8` builds the same line. The student is dense here, so it is data parallel with plain FSDP2. If you have a MoE student, add `--expert_parallel_size=8`. The teacher is never parallelized.

## Vision-language

One script serves both modalities. The student class is decided by its checkpoint, and the data path is decided by the run. A multimodal student distilled on text-only rows therefore uses the text path, and its teacher may then be a text model. An image run refuses a text teacher, since it cannot score the rows. Qwen4 teachers do not support image runs either ([Qwen4](../../models/qwen4_exp.md#frozen-references-and-teachers)).

Images can either be part of the messages or come from an `images_field` column, as in [VLM SFT](../sft.md#vision-language-models). An image run goes through the shared `prepare_vlm_dataset`, and it forces `remove_unused_columns=False` so that the `history`/`images` columns reach `VLMDataCollator`. The `pixel_values` are passed to both forwards, so the two models must agree on processor geometry as well as vocabulary.

Both loss terms are masked by `labels`, so `train_on_completions_only` works for both paths through `assistant_message_template`. Without it, the text path's padded collator keeps the EOS label which terminates the turn, when pad and EOS have the same id.

## Quantization-aware distillation

`lowp_precision` and the rest of the `lowp_*` knobs work on the student the same way they do under [SFT](../sft.md). The student is loaded through the same loader, which fake-quantizes its dense MLP and MoE expert GEMMs over bf16/fp32 masters ([Low-Precision Kernels](../../optimization/low-precision-moe-kernels.md#usage)). `lowp_backend: native` is refused, because there is no test that trains this trainer on DeepGEMM's kernels or MoK's MXFP8 ones.

The teacher is loaded through `load_frozen_auxiliary_model`, which does not accept a parallelism config and never applies the `lowp_*` knobs, so it scores in the run's dtype. The trainer refuses a teacher that holds a converted module (`reject_lowp_teacher`). It also refuses a student that is passed as a path, because it would be loaded without the `lowp_*` knobs. Every trainer's setup then verifies the student it holds against the config (`verify_lowp_conversion`, [Low-Precision Kernels](../../optimization/low-precision-moe-kernels.md#usage)). Passing in a student that was loaded elsewhere and not converted therefore raises too.

You can fit the quantized student to the token distribution of the full-precision model instead of the dataset's labels by pointing `teacher_model` at the student's own checkpoint:

```yaml
model_name_or_path: <moe-checkpoint>
teacher_model: <moe-checkpoint>              # the student's own weights, unquantized
lowp_precision: fp4                          # nvfp4; mxfp4 and fp8 apply too
distill_loss: kl_divergence
distill_alpha: 1.0                           # distillation only; the CE stays logged as sft_loss
moe_balancing: none                          # a bias update would move only the student's router
```

If both models are on the same checkpoint and attention backend, `distillation_loss` at step 0 is the divergence caused by quantization, plus the effect of any dropout in the student. This trainer keeps the student's dropout on, while the teacher is run in eval mode. A bf16 student starts near zero, but not at zero, because `fp32_router` and the grouped GEMM only apply to the EP student, and the teacher runs the stock forward.

`use_chunked_distillation_loss` uses the same converted layers. The output embedding is never converted by lowp, so it keeps the run's dtype on both paths. Native expert-LoRA adapters on the student are computed in bf16, as they are under SFT.

This trainer does not parallelize the teacher, so every rank holds a full teacher, next to its share of the EP student.

`moe_balancing: aux_loss` is refused, because this trainer does not add a router aux loss.

If you use a bias update (`bias_update`, `bias_update_transient`, or `auto` where it resolves to one, as on Zaya), the update only applies to the student's router biases. It happens after every optimizer step, even when the learning rate is 0, so the student's routing drifts away from the frozen teacher's regardless of the loss.

The example sets `moe_balancing: none`. The script warns if the resolved mode is a bias update and `teacher_model` names the student's own checkpoint.

You can export the student that you trained by running [`quantize_to_lowp.py`](../../optimization/low-precision-moe-kernels.md#qat--low-precision-inference) with the same scope and precision flags that were used in the run. The export refuses scope flags that disagree with the `lowp_training.json` the run saved, a file that `merge_peft_adapters.py` drops. Only a base Trainer save records the precision flags. The four scope flags are `--lowp_apply_dense_mlp`, `--lowp_apply_moe_experts`, `--lowp_keep_first_blocks` and `--lowp_keep_last_blocks`. The precision flag is `--bf16` or `--no-bf16`.

If the run was an adapter run, either a PEFT run (`use_peft`) or a native expert LoRA run, then the student that was trained is the base model exported with the scope that you used in the run, with the adapter kept beside it in bf16, because the adapter was trained as a bf16 delta beside the quantized base model.

If you have a merged checkpoint from `scripts/after_training/merge_peft_adapters.py` or from [merge on save](../../reference/checkpoints.md#merge-on-save-checkpoints), then the base model and the delta are exported quantized together, so the rounding can drop part of a small delta. The export only warns you when the adapter is kept beside the merged weights ([merged adapters](../../optimization/low-precision-moe-kernels.md#qat--low-precision-inference)), so you should compare the outputs of the exported model to those of the student that you trained before serving it.

## Testing a setup

```bash
torchrun --nproc_per_node=2 scripts/training/distillation/teacher_distill.py <config> \
    --max_steps=5 --save_strategy=no --report_to=none
```

The CPU tests are `tests/cpu/data/test_token_alignment.py` and `pytest tests/cpu/trainers -m cpu`, where `test_teacher_distillation_chunked_loss.py` checks the chunked loss against the default path and `test_uld_distillation.py` checks the GOLD values.

On GPU, the tests are `tests/gpu/trainers/other/test_distillation.py`, `test_distillation_oss20b.py`, `test_lowp_teacher_distill.py` for quantization-aware distillation, and `tests/gpu/trainers/lora/test_lora_teacher_distill.py`. `test_uld_distillation_parallel.py` checks `uld` and `uld_hybrid` under EP2 and TP2 against one GPU.

## What to watch

| Signal | Reading |
|---|---|
| `distillation_loss` | The divergence term, which should fall as the student matches the teacher. From a cache, `kl_divergence` is higher than the live value by the entropy the draws lose, so only compare it with runs on the same cache ([Cached teacher targets](#cached-teacher-targets)) |
| `sft_loss` | Hard-label CE, logged at every alpha; at `distill_alpha: 1.0` it is only a metric |
| `distillation_coef` | The mean gold-token gate; logged with `apply_hard_labels` |
| `aligned_token_frac` | `uld` and `uld_hybrid`: the share of supervised student tokens in a compared group; a low value means most groups straddle the prompt's end |
| `uld_matched_loss`, `uld_unmatched_loss` | `uld_hybrid`: the JSD term over the matched entries and the sorted L1 over the rest, before weighting |

Failure signatures:

- If you get a tokenizer-mismatch error before the teacher loads (repeated at construction), the teacher is from another tokenizer family, or `added_special_tokens` grew the student's tokenizer. Set `distill_loss: uld` or `uld_hybrid` for a teacher of another tokenizer.
- If an error reports fewer logit rows than the tokenizer has tokens, one model's embedding is smaller than
  the tokenizer.
- An OOM on the first step comes from both models being resident beside the student's and the teacher's `[tokens, vocab]` logits ([memory](README.md)). Set `use_chunked_distillation_loss: true` ([Chunked loss](#chunked-loss)), use PEFT on the student and gradient checkpointing, or lower `max_length`. A run from a cache holds only the student's logits and their gradient and refuses the chunked loss, so enable gradient checkpointing, train PEFT adapters, or lower `max_length` or the per-device batch size.
- If most rows are dropped at prep, many conversations are longer than `max_length`.
