# Teacher Distillation

Teacher distillation fits a student to the token-level distribution of a separate, frozen teacher over a fixed dataset. Use it when a stronger model is available, whether or not it shares the student's tokenizer ([Cross-tokenizer](#cross-tokenizer)). Without one, distill the model against its own hinted forward with [self-distillation](self-distillation.md).

The trainer is `DistributedTeacherDistillationTrainer`, and the script is `scripts/training/distillation/teacher_distill.py`, for text and VLM runs. EP, TP and ETP apply to the student. CP and PP are rejected, since every loss needs a second whole-model forward through the teacher, which no stage or sequence shard holds ([matrix](../../reference/trainer-architecture.md#trainer-compatibility)).

Every rank holds both models: the student with its optimizer states, and the teacher with its weights only, under `torch.no_grad()` in `eval()` mode. A run from [cached teacher targets](#cached-teacher-targets) holds the student only.

Before any teacher weight loads, the script reads the teacher repo's tokenizer and config at `teacher_model_revision`. The tokenizer comes from `teacher_tokenizer_subfolder` when set, which a Qwen4 teacher requires. Every loss except `uld` and `uld_hybrid` compares logits token id by token id, so the script raises unless the two tokenizers map every token to the same id. Tokens added to the student only (`added_special_tokens`) count as a mismatch, and the error names `uld` and `uld_hybrid`. The two `vocab_size`s may differ only by embedding padding past the tokenizer, and both logit rows are then compared over the tokenizer's ids. The trainer repeats the check at construction.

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

`distill_alpha` weights the distillation term and `1 − distill_alpha` the CLM term. At `1.0` the CLM term is dropped. Below that, the two terms share one chunked pass over the student logits, so the backward builds a single gradient plane for both. `distill_temperature` reaches only the losses that declare it ([Loss types](#loss-types)). `distill_jsd_beta` sets the β of `jensen_shannon` ([Generalized JSD](#generalized-jsd)) and of `uld_hybrid`'s matched term ([Cross-tokenizer](#cross-tokenizer)), and `distill_topk` scores the loss on the teacher's top-k tokens plus a tail bin ([Top-k](#top-k)). Each is refused when it is set away from its default and the loss does not read it.

`apply_hard_labels` scales the distillation term per token by `(1 − student_prob[label]) · teacher_prob[label]`, a detached weight that carries no gradient itself. `slim` refuses this option because it already weights by its own gold-token rule. `teacher_model_revision` pins the teacher repo, since the student's `model_revision` names a commit in another repo. Over-length conversations are dropped, not truncated. See [TeacherDistillationConfig](../../reference/configuration-reference.md#teacherdistillationconfig) and [TeacherDistillScriptArguments](../../reference/configuration-reference.md#teacherdistillscriptarguments) for the types and defaults.

The teacher is loaded in the run's own dtype, because an fp32 run scored against a bf16 teacher would fit rounded targets. It also takes the run's `trust_remote_code`. The student and teacher are loaded under one padded-workload attention request, decided on both checkpoints, so that the two forwards being compared run on the same backend wherever both models accept it. On Blackwell, this request is FA2 for a softcapped student. It is SDPA when either model is remote code or only the teacher has a softcap, and a softcapped teacher then lands on FA2. Each model resolves the request against its own config, so the teacher's per-family kernel limits apply to the teacher (DeepSeek-V4 eager-only, Gemma 4 head_dim 512).

A pinned `flash_attention_4` that either load keeps for a softcapped model (Gemma 2 27B as student or teacher) raises before any weight loads if a training or evaluation batch holds more than one row. Those padded batches reach FA4's varlen kernels, and softcapped attention is kept off those ([Flash Attention](../../optimization/flash-attention.md#model-specific-handling)).

`reset_sinks` applies to both models. A GptOss teacher is refused under `reset_sinks: true` before any weight loads, because a frozen teacher never trains back from neutralized sinks, and gpt-oss-20b without them predicts about 6 nats/token (KL) away from its pretrained self. Set `reset_sinks: false` so both models keep their sinks live and frozen ([GPT-OSS → Attention sinks](../../models/gpt-oss.md#attention-sinks)). The trainer also refuses a teacher whose load stamped neutralized sinks, which covers one built outside the script.

Each term of a token-level loss is one mean over the micro-batch's supervised tokens, so a token of a short row weighs as much as a token of a long one. `uld` and `uld_hybrid` take their distillation term over compared groups instead ([Cross-tokenizer](#cross-tokenizer)).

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

`slim` uses the weighting that [SLIM](https://openreview.net/forum?id=2fc5GOPYip)'s text describes, larger where the teacher is more confident in the gold token than the student, but it does not use the paper's loss. The paper's Eq. 4 prints the inverse ratio, `1 − exp(−s/t)`, and adds the weighted soft cross-entropy over a top-5% teacher to a unit-weight CE term. Here, the full teacher distribution is used and CLM keeps its `1 − distill_alpha` weight.

`distill_temperature` is used by `kl_divergence`, `reverse_kl`, `soft_cross_entropy`, `jensen_shannon`, `slim`, `uld` and `uld_hybrid`. Setting it for `mse` or `cosine_similarity`, which do not take a temperature, raises. Every softened divergence except `uld` and `uld_hybrid` is scaled by `distill_temperature²` (Hinton's convention), so that the scale of the distillation term's gradient, and therefore its weight against CLM, stays fixed as the temperature changes.

Both KL directions are per-token divergences at the dataset's prefixes. Sequence-level reverse KL is an expectation over prefixes the student samples itself, which is the on-policy objective that [online SDPG](online-sdpg.md) trains. Off-policy `reverse_kl` is mode-seeking per token only. Similarly, `kl_divergence` equals the sequence-level forward KL only if the dataset completions were sampled from the teacher.

### Generalized JSD

The loss is `JSD_β = β·KL(q ‖ M) + (1 − β)·KL(p ‖ M)` with `M = β·q + (1 − β)·p`, where `q` is the teacher and `p` the student ([GKD](https://arxiv.org/abs/2306.13649), Eq. 1; TRL's `beta` convention). `β = 0` is exactly `kl_divergence` and `β = 1` exactly `reverse_kl`. `distill_jsd_beta` must be in `[0, 1]`. The SDPG arms use the same loss at `sdpg_jsd_beta`.

The loss shrinks toward the endpoints, to about `β·KL(q ‖ p)` near 0 and `(1 − β)·KL(p ‖ q)` near 1, then jumps to the full KL at exactly 0 and 1. A β close to an endpoint trains with a proportionally weak pull. For forward or reverse KL, set `kl_divergence` or `reverse_kl` (or β exactly `0` or `1` under `jensen_shannon`), never a β near it. `uld_hybrid` takes β strictly between 0 and 1 ([Cross-tokenizer](#cross-tokenizer)).

### Top-k

`distill_topk: k` scores the loss on the teacher's top-k tokens plus one tail bin holding the rest of each distribution's mass. The config refuses it with any loss but `kl_divergence` and `soft_cross_entropy`, the two weighted by the teacher's probabilities alone. `k` must be below the compared vocabulary width, since `null` is the full-vocabulary loss. The script refuses a `k` that covers the width before any teacher weight loads, and the trainer refuses it again at construction.

This is an approximation of the full-vocabulary objective. Merging tokens into one bin never increases a divergence, so the top-k loss is a lower bound on the full-vocabulary loss. The teacher's top k are chosen from its full-vocabulary logits, so `distill_topk` does not save memory. The tail bin sums the off-support probabilities rather than taking one minus the support mass, which keeps its gradient where a student's support mass rounds to 1 in fp32. The sum requires an extra fp32 copy of each side's log-probs, one token chunk at a time.

### Cross-tokenizer

`uld` and `uld_hybrid` distill from a teacher with a different tokenizer from the student ([ULD](https://arxiv.org/abs/2402.12030)). Their terms are those of TRL GOLD's `ULDLoss` with `uld_token_merge_strategy: bayesian`, and a test pins them to the values of TRL 1.19.0 on one row. A teacher with the same tokenizer as the student is refused, because the token-level losses compare it exactly. `examples/distillation/lfm2/distill-lfm2.5-1.2b-from-qwen3-4b-uld.yaml` distills LFM2.5-1.2B from Qwen3-4B under `uld`, and `distill-lfm2.5-1.2b-from-qwen3-4b-tools-uld-hybrid.yaml` beside it under `uld_hybrid` on multi-turn tool calls.

The data map renders each conversation with the student's chat template and gives the teacher the text the student's ids spell, including the token that closes an open last turn (GLM's `<|user|>`). The teacher reads the student's chat markup as plain text, except that a marker it also has as a special token gets tokenized into that one token, as `<|im_end|>` does with two ChatML models. Each side's tokens get byte spans from the fast tokenizer's offsets (the span rules of TRL's `trl.experimental.utils`), and a group closes wherever both sides end a token on the same byte.

A tokenizer that normalizes Unicode can read bytes the raw text does not have: Qwen's NFC composes `u` and a combining accent into `ú`. So if either side's normalizer applies NFC or NFD, the rendered text is normalized to that form before either side tokenizes it. The student trains on that text, which is canonically the same as the raw text.

Before the teacher's weights load, the script raises if the two tokenizers use different forms, or if either applies a compatibility form (NFKC, NFKD). A compatibility form folds characters into others (`x²` into `x2`), so the student would train on the folded text, and a special token holding such a character would no longer match. A normalizer that changes bytes beyond a Unicode form (lowercase) raises at the first row, because each token must spell the bytes of its span. The offsets cannot show such a change, because they map the changed text back to the raw one. A byte-fallback token (Gemma 4) may spell its span with each space written as `▁`, as its normalizer writes it, so a `▁` that the text itself holds still maps. A row over `max_length` on either side is dropped.

Within a group, each side's distribution is merged by the chain rule: the softened log-probs at the group's last token plus the log-probs of its earlier tokens. A one-token group therefore keeps its plain distribution. A group is compared when every student token in it is supervised and neither side holds the row's first token, which no logit predicts. `distillation_loss` is then a single mean over the compared groups in the micro-batch, while `sft_loss` remains the mean over its supervised tokens.

`uld` is the sum of `|p_s − p_t|` over the two sides' probabilities sorted in descending order, with the narrower vocabulary padded with zeros. `uld_hybrid` pairs the vocabulary entries that the two tokenizers spell with the same bytes, and adds the generalized JSD at `distill_jsd_beta` over those entries to the sorted L1 over the rest. The pairing leaves out special tokens, `<0xXX>` byte pieces, added tokens the decoder rewrites and bytes that two entries spell. The JSD term floors each merged probability at 1e-8, as GOLD does. `distill_uld_matched_weight` is the weight on the JSD term, and the L1 term takes the rest. `null` uses the matched entries' share of the teacher's vocabulary. As in GOLD, neither loss is scaled by `distill_temperature²`.

The config refuses β 0 and 1 under `uld_hybrid`. The matched entries' probabilities are not renormalized, so at an endpoint the term would be a KL over part of the vocabulary, which is zero at the teacher but not lowest there. It goes below zero as the student moves mass onto the matched entries (β 0) or off them (β 1). Inside (0, 1) each entry's term is at least zero, and zero only where the two floored probabilities are equal. A student entry at 1e-10 and a teacher entry at 1e-12, for example, both floor to 1e-8 and score 0.

Before the teacher's weights load, the script refuses:

- an image run, whose rows the processor renders
- `tokenizer_backend: gigatoken`, which returns no offsets
- a `uld_hybrid` pair whose vocabularies spell no entry alike
- a tokenizer that is neither a fast ByteLevel BPE nor a byte-fallback BPE whose decoder keeps the leading space, which the decoders of Llama 2 and Mistral v0.1 strip

The config refuses `apply_hard_labels`, since its gate is per student token. `use_chunked_distillation_loss` works with both losses. The teacher's backbone runs on its own ids, each side is projected at its own group rows, and every chunk of the merge and the sort runs under a checkpoint.

### Chunked loss

With `use_chunked_distillation_loss: true`, every term is computed without materializing either model's `[tokens, vocab]` logits. Both models run to their last hidden state and keep only the supervised positions. Each token chunk of those positions (sized as the divergence's own chunks) is projected through both output embeddings, scored and dropped under a checkpoint, so the backward projects the chunk again.

The student's backbone and the chunk loop run inside the student's own forward call, as in the chunked GRPO scorer. FSDP2 therefore gathers the output embedding once for the forward and once for the backward, and a rank with no supervised position still runs its backward. Under TP, a dense student's output embedding (tied or not) is sharded on the vocabulary: the projection reads it whole, and its gradient returns to each rank as that rank's slice.

You can train a LoRA adapter on `lm_head`: each chunk adds `lora_B(lora_A(dropout(x))) · scaling` to the base weight's logits, with the dropout drawn over the whole hidden state as PEFT's own forward draws it. The family's head transform applies as on the [chunked GRPO path](../../models/adding-a-model.md#declare-the-head-transform). Construction refuses:

- a DoRA or other variant adapter on `lm_head`
- a replaced output-head forward; use an unmodified plain Linear head or the full-logits path
- a family whose head transform does not verify
- a composite whose own forward builds its image features into the text model's inputs (Nemotron 3.5 Super VL; every other composite's backbone takes `pixel_values`)
- `compute_metrics` or `preprocess_logits_for_metrics`, which read evaluation logits this path never builds

A step raises if an `lm_head` adapter is still merged into its weight while adapters are disabled. PEFT's own forward would unmerge it first.

The default path holds about three bf16 `[tokens, vocab]` planes beyond the models: both models' logits and the student logits' gradient. That is about 23 GiB at the shipped recipe's 16,384 tokens and 248,320 vocabulary.

With the flag off, construction estimates the memory as `rows × max_length × vocab × 3 planes` in the run's precision (6 B a logit in bf16, 12 B in fp32), using the larger of the two models' vocabularies. `uld` and `uld_hybrid` count 5 planes instead (10 B in bf16, 20 B in fp32), because they also hold each side's gathered group rows and their gradient. If this is more than half of the memory free on the device once the teacher is placed, construction warns and names the flag. It does not raise, because rows are padded only to the longest row in the batch, so `max_length` (the context window when unset) is an upper limit the data may never reach.

On one RTX 5070 Ti (Qwen3.5-0.8B from Qwen3.5-2B, LoRA on `lm_head`), the chunked path fit 16,384-token rows where the default path stopped at 4,096. It ran 5–7% fewer tokens/s when every position was supervised, but about 35% more when half of each row was supervised, as when `train_on_completions_only` masks a prompt of that length, since prompt positions are never projected.

## Cached teacher targets

`scripts/before_training/score_teacher_targets.py` scores a teacher-distillation YAML's text or image rows with its teacher once and writes the result as a cache. The cache follows Random Sampling KD ([Sparse Logit Sampling, arXiv:2503.16870](https://arxiv.org/abs/2503.16870)): at each supervised position the producer draws N tokens with replacement from the teacher's softmax at `distill_temperature` and keeps the distinct ids with their counts. `t = count / N` is an unbiased estimate of the teacher's probabilities, so a loss linear in them (`kl_divergence`, `soft_cross_entropy`) keeps full KD's expected gradient, where a top-k target is biased.

If you set `teacher_targets: <dir>` instead of `teacher_model`, the run trains from the cache and never loads the teacher. `kl_divergence` is `T² · Σ t (log t − log p)` over the drawn ids and `soft_cross_entropy` is `−T² · Σ t log p`, both over the student's full-vocabulary log-softmax, with gradient `T (p − t)`. The logged `soft_cross_entropy` is unbiased for the live one. The logged `kl_divergence` is `KL(t ‖ p)`, whose expectation sits above the live `KL(q ‖ p)` by `T² · (H(q) − E[H(t)])`, the entropy the N draws lose, but its gradient is unaffected. A cached run's `distillation_loss` and `eval_loss` are therefore only comparable with runs on the same cache, not with a live run's or another cache's. Score the training YAML's own rows first, then train on them:

```bash
torchrun --nproc_per_node=8 scripts/before_training/score_teacher_targets.py <distill.yaml> \
    --output_dir=<cache dir> --teacher_target_samples=50
python scripts/training/distillation/teacher_distill.py <distill.yaml> \
    --teacher_targets=<cache dir> --teacher_model=null
```

The producer (`halo run score-teacher-targets` on one GPU) reads the same YAML and builds the rows exactly as the training script does. Each rank holds a whole copy of the teacher, scores a contiguous slice of each split, one row per forward, and writes the results to its own Arrow shard under `output_dir/generation-<id>/<split>/`, so `output_dir` must be on a filesystem all ranks share.

The draws of a row come from a generator seeded by `teacher_target_seed` and the row's token ids, plus its images on an image run, so they do not depend on the rank count or the row order. `teacher_target_samples` (N) and `teacher_target_seed` are producer settings ([TeacherTargetScoringArguments](../../reference/configuration-reference.md#teachertargetscoringarguments)), so pass them on the producer's command line, not in the YAML, since the training script reads the same YAML and raises on a key it does not declare.

For each split, the producer logs how many distinct tokens a position keeps (mean, p50/p90/p99, the single-token fraction), along with the teacher's mean entropy and mean top-1 probability. A flatter teacher keeps more distinct tokens and so needs a larger N for the same target noise. `teacher_draw_variance_mean` is the mean of `1 − Σ p²`, and dividing it by N gives the expected squared error of one position's targets. The noise of an optimizer step also averages out over its supervised positions, which are `supervised_positions_per_row` times the rows per step. To compare two runs, compare `teacher_draw_variance_mean / (N × positions per step)`.

Every rank digests its own copy of each split. Rank 0 publishes only when all ranks hold the same row count and digests, so no shard holds targets for rows the manifest does not name. `teacher_targets.json` is written last, so a directory without it is an unfinished cache. To score again into a finished cache you need `--overwrite_output_dir=true`. You also need it to rerun after a failed run, because the partial generation leaves `output_dir` non-empty. Without the flag the run stops at the `output_dir` guard, whose `resume_from_checkpoint` remedy does not apply to the producer.

Each run writes its shards to a new `generation-<id>/` directory. The old manifest remains readable until rank 0 replaces it after scoring, and readers that already opened it keep using its shards. The producer does not delete any generation. You can remove a `generation-<id>/` directory that the manifest's `splits.<name>.shards` does not name once no run reads it.

Before any model loads, the producer refuses a YAML the cache could not serve:

- a `distill_loss` other than `kl_divergence` and `soft_cross_entropy`
- `distill_topk`, `apply_hard_labels` or `use_chunked_distillation_loss`
- a dataset with an `audios` column
- a dataset saved in shards across ranks
- node-local output on more than one node (`DIST_OUTPUT_SHARED_FILESYSTEM=0`)

Each split of the cache carries the same identity a frozen-reference cache carries ([offline GRPO](../grpo/offline.md#reference-model)): the row count, `token_digest` of `input_ids`, and the settings a run recomputes (`distill_temperature`, `max_length`, the training dtype). An image split's identity is described under [Image rows](#image-rows). When a split is attached, every rank checks it before joining the shards to the rows by row order, and all ranks raise on a mismatch, so a cache never trains other rows.

Rank 0 reads the manifest once and shares it with every training rank, so all ranks use the same generation. Every rank then memory-maps the shards itself, so if your nodes share no filesystem, the cache needs to be at the same path on every node. The trainer attaches its train and evaluation rows to the `train` and `test` splits in this way at construction. One cache can be used for any rank count and is reused across epochs.

The labels are built at collation from `train_on_completions_only`, `assistant_message_template` and the EOS set, none of which the token digest sees, so the cache also stores each row's supervised positions. The collator raises if a row's labels supervise other positions, even if they supervise the same number. The cache also records the teacher's name, revision and vocabulary size, and a digest of its tokenizer's token-to-id map. The student's tokenizer must have the same digest, and every drawn id must fit within the compared logits. If the student compares a different number of logits than the producer sampled from, rescore the cache for that student.

Training from a cache checks the same loss and dataset restrictions as scoring. Before loading a model, the training script also refuses:

- a `distill_temperature` other than the producer's, since counts cannot be re-tempered
- `teacher_model_revision` and `teacher_tokenizer_subfolder`, since there is no teacher repo to read
- a `train_on_completions_only` or `assistant_message_template` other than the producer's. The manifest records them with the EOS set, which is compared once the student's tokenizer loads, before any batch. The collator's position check stays as the backstop
- a resume from a checkpoint that trained on another cache, or on none. The trainer adds `TeacherTargetsCheckpointCallback` and raises if you pass one in `callbacks`. The callback records a digest of the manifest in each checkpoint's `trainer_state.json`, and the trainer checks that digest on every resume before any weight loads, also when you build it without the script. A cache re-scored into the same directory stops the resume, even at the same N and teacher

A live-teacher run also refuses to resume a checkpoint that records a cache, because Transformers keeps the entries of a resumed `trainer_state.json` that no live callback rewrites, and the recorded digest would otherwise pass into checkpoints that trained on the live teacher.

As with a live teacher, CP and PP are rejected, and EP, TP and ETP apply to the student. The default path holds two `[tokens, vocab]` planes instead of three: the student's logits and their gradient.

With N = 50, a cached run finished 0.1% behind live `kl_divergence` on held-out forward KL, over three paired runs. Each run trained a Qwen3-0.6B-Base student for one epoch from Qwen3-1.7B on 6,487 UltraChat rows on one RTX 5070 Ti (`distill_alpha: 1`, T = 1, bf16, SDPA). Including the producer's 464 s scoring pass, the cached epoch took 1,277 s against 1,480 s live, and the three cached runs peaked at 10.9 to 13.5 GiB against 15.3 GiB live. Reusing the cache for a second epoch cost 0.25%. With a flatter teacher (Qwen3.5-0.8B from Qwen3.5-2B on image chat, one seed), N = 50 finished 1.0% behind live and N = 200 finished 0.3% behind. The image run had about 3,200 supervised positions per optimizer step and the text runs about 13,000, so part of that gap may come from the smaller steps and not from the teacher. All of these runs come from the #97 prototype, which drew its targets the same way but trained through its own script.

### Image rows

An image run scores and trains with the same two commands, and any `per_device_train_batch_size` works on either padding side. Its rows are rendered and tokenized at collation, so they hold no token ids to digest ahead of time. The producer and every training rank instead render each row through the processor's chat template and hash its token ids, before image tokens are expanded, with the bytes of its image files. No image is decoded. An image stored as a path counts by the file's content, and the same pixels encoded again count as another image.

The identity also holds a hash of `processor.to_dict()` after `min_pixels` and `max_pixels` are applied, because a changed image size can keep the number of image tokens, and of the tokens the processor writes around an image. Text and image caches refuse each other's runs.

Some chat templates write today's date into a row without a system message, such as the Hub templates of Ministral 3 and Muse Glimmer. A cache scored with one on one day is refused on the next, also when that run resumes. The date is checked once, at startup: a training run that passes midnight goes on with the new date in its prompts and the old date's targets. Set `system_prompt` for both runs to avoid both.

Each rank checks the whole split before the first step, which reads and hashes every image file. The rows are also copied once into a new Arrow file under `HF_DATASETS_CACHE`, so a dataset that stores its image bytes needs disk space for a second copy of them.

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/distillation/teacher_distill.py \
    examples/distillation/qwen3_5/distill-qwen3.5-9b-from-qwen3.6-35b-a3b.yaml
```

`halo launch teacher-distill <config> --nproc 8` builds the same line. The student is dense here, so it runs plain FSDP2 data parallel. For a MoE student, add `--expert_parallel_size=8`. The teacher is never parallelized.

## Vision-language

One script serves both modalities. The student class is chosen by its checkpoint and the data path by the run, so a multimodal student distilled on text-only rows takes the text path, and its teacher may then be a text model. An image run refuses a text teacher, which cannot score its rows. Images come either embedded in messages or in an `images_field` column, as in [VLM SFT](../sft.md#vision-language-models).

An image run goes through the shared `prepare_vlm_dataset` and forces `remove_unused_columns=False` so the `history`/`images` columns reach `VLMDataCollator`. `pixel_values` reach both forwards, so the two models must share processor geometry as well as vocabulary. Qwen4 teachers do not support image runs ([Qwen4](../../models/qwen4_exp.md#frozen-references-and-teachers)).

`train_on_completions_only` works on both paths through `assistant_message_template`, since both loss terms mask on `labels`. Without it, the text path's padded collator keeps the turn-ending EOS label where pad and EOS share an id.

## Quantization-aware distillation

`lowp_precision` and the other `lowp_*` knobs apply to the student as under [SFT](../sft.md): it loads through the same loader, which fake-quantizes its dense MLP and MoE expert GEMMs over bf16/fp32 masters ([Low-Precision Kernels](../../optimization/low-precision-moe-kernels.md#usage)). `lowp_backend: native` is refused because no test trains this trainer on DeepGEMM's kernels or MoK's MXFP8 ones.

The teacher is loaded through `load_frozen_auxiliary_model`, which takes no parallelism config and never applies the `lowp_*` knobs, so it scores in the run's dtype. The trainer refuses a teacher that holds a converted module (`reject_lowp_teacher`), and a student passed as a path, which it would load without the `lowp_*` knobs. Every trainer's setup then checks the student it holds against the config (`verify_lowp_conversion`, [Low-Precision Kernels](../../optimization/low-precision-moe-kernels.md#usage)), so a module loaded elsewhere and passed in unconverted raises too.

Pointing `teacher_model` at the student's own checkpoint fits the quantized student to the full-precision model's token distribution instead of the dataset's labels:

```yaml
model_name_or_path: <moe-checkpoint>
teacher_model: <moe-checkpoint>              # the student's own weights, unquantized
lowp_precision: fp4                          # nvfp4; mxfp4 and fp8 apply too
distill_loss: kl_divergence
distill_alpha: 1.0                           # distillation only; the CE stays logged as sft_loss
moe_balancing: none                          # a bias update would move only the student's router
```

With both models on the same checkpoint and attention backend, `distillation_loss` at step 0 is the divergence caused by quantization, plus the effect of any dropout in the student. This trainer keeps the student's dropout on and runs the teacher in eval mode. `fp32_router` and the grouped GEMM only apply to the EP student, and the teacher runs the stock forward, so a bf16 student starts near zero, not at it. `use_chunked_distillation_loss` runs the same converted layers, and lowp never converts the output embedding, so it keeps the run's dtype on both paths. Native expert-LoRA adapters on the student compute in bf16, as under SFT.

The teacher is not parallelized, so every rank holds a full copy next to its share of the EP student. `moe_balancing: aux_loss` is refused, because this trainer does not add a router aux loss. A bias update (`bias_update`, `bias_update_transient`, or `auto` where it resolves to one, as on Zaya) moves only the student's router biases after every optimizer step, even at learning rate 0, so the student's routing drifts from the frozen teacher's regardless of the loss. The example sets `moe_balancing: none`, and the script warns when the resolved mode is a bias update and `teacher_model` names the student's checkpoint.

To export the trained student, pass the run's scope and precision flags to [`quantize_to_lowp.py`](../../optimization/low-precision-moe-kernels.md#qat--low-precision-inference). The export refuses scope flags that disagree with the `lowp_training.json` the run saved, which `merge_peft_adapters.py` drops, and only a base Trainer save records the precision flags. The four scope flags are `--lowp_apply_dense_mlp`, `--lowp_apply_moe_experts`, `--lowp_keep_first_blocks` and `--lowp_keep_last_blocks`, and the precision flag is `--bf16` or `--no-bf16`.

An adapter run (`use_peft` or native expert LoRA) trains the adapter as a bf16 delta beside the quantized base. The student that trained is therefore the base exported under the run's scope, with the adapter kept beside it in bf16. A merged checkpoint (from `scripts/after_training/merge_peft_adapters.py` or a [merge on save](../../reference/checkpoints.md#merge-on-save-checkpoints)) exports base and delta quantized together, so the rounding can drop part of a small delta. The export warns only where the adapter sits beside the merged weights ([merged adapters](../../optimization/low-precision-moe-kernels.md#qat--low-precision-inference)), so compare the exported model's outputs with the trained student's before serving it.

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
