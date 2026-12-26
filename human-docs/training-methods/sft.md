# Supervised Fine-Tuning

SFT trains with cross-entropy on example conversations. You teach the model a format, a behavior or
a domain by showing it the assistant turns you want it to imitate. The same method works on
vision-language data, on raw text for continued pre-training, and with LoRA or QLoRA as a config
switch ([Choosing a Method](../choosing-a-method.md) if you are unsure this is the right one).

## Data

One record is one conversation, under the column named by `conversation_field` (default `prompt`):

```jsonl
{"prompt": [{"role": "user", "content": "Explain gravity."}, {"role": "assistant", "content": "Gravity is ..."}]}
```

Rows longer than `max_length` are **dropped, not truncated**. Unless the dataset was pre-processed, an
image row that passes the limit only once its images expand into tokens stops the run instead. Images can
be passed in message content or in an `images_field` column. If you pass image data to a multimodal
checkpoint, the run is vision-language. See [Datasets](../data.md) for the sources and how to mix them.

## Run

```bash
halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat.yaml -n 8
```

You can also run this on a single GPU with its `-lora` or `-qlora` variant. There are also recipes
for MoE and vision models in `examples/sft/<family>/`.

Before launching a long run, test the config on two GPUs with
`--max_steps=5 --save_strategy=no --report_to=none`.

Check these three settings first:

- **`assistant_message_template`** must match the beginning of an assistant turn as the chat template renders
  it, byte for byte, because completion-only masking, which is on by default, uses it to find the turns. If it
  doesn't match, quality drops, and that never shows up in the loss. Train with the same template you will use
  for serving.
- **`packing: true`** packs short rows into blocks of `max_length`, so you need to set `max_length` yourself.
  If your rows share a long prefix, you can pack them as trees instead
  ([Tree Packing](../../agent-docs/optimization/tree-packing.md) ↗).
- **The learning rate.** For a full fine-tune of a large model, use `2.5e-6` to `5e-6`. The shipped LoRA
  recipes use `1e-4`. If you use a learning rate that is too high, you will wipe out pretrained capability,
  and this will not show up in the loss.

If your model family ships with a multi-token-prediction head, you can train it for use in speculative
decoding. You can train it as part of a fine-tune by setting `mtp_loss_weight`. To train just the head
over a frozen trunk, set `mtp_train_scope: head_only` as well. You choose between a hard and a soft
target with `mtp_loss_type` ([MTP heads](../../agent-docs/optimization/mtp-heads.md) ↗).

For continued pre-training, tokenize the corpus once with `halo run prepare-dataset --mode text ...`,
then train with `train_on_completions_only: false`. You can also set `init_from_scratch: true` to start
from random weights. This works under every parallelism layout
([Pre-training](../../agent-docs/training-methods/pretraining.md) ↗).

## What to watch

The loss should drop smoothly in the first hundred steps. If it is flat, it is almost always because the
assistant marker does not match most of the rows, so their tokens are masked. You will see a "Could not
find response key" warning in the log for each of those rows. Set `log_decoded_samples: true` once to
see exactly what the model is shown, and look at how many rows the length filter dropped. The log will
warn you if the filter dropped half of the dataset or more.

The [SFT reference](../../agent-docs/training-methods/sft.md) ↗ covers every option, the vision-language
rules and the parallelism limits.
