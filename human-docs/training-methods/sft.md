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

Its `-lora` and `-qlora` variants run on a single GPU, and `examples/sft/<family>/` contains the MoE
and vision recipes. Before launching a long run, test the config on two GPUs with
`--max_steps=5 --save_strategy=no --report_to=none`.

Check these three settings first:

- **`assistant_message_template`** must match what the chat template renders at the start of an assistant
  turn, byte for byte, because completion-only masking (on by default) locates the turns with it. A
  mismatch hurts quality and never shows up in the loss. Train under the template you will serve with.
- **`packing: true`** packs short rows into `max_length` blocks, so you need to set `max_length`
  yourself. If your rows share a long prefix, you can pack them as trees instead
  ([Tree Packing](../../agent-docs/optimization/tree-packing.md) ↗).
- **The learning rate.** For a full fine-tune of a large model, use `2.5e-6` to `5e-6`. The shipped LoRA recipes
  use `1e-4`. A learning rate that is too high will wipe out pretrained capability without showing up in the
  loss.

If your model family ships with a multi-token-prediction head, you can train it for speculative decoding.
Add it to a fine-tune with `mtp_loss_weight`, train just the head over a frozen trunk with
`mtp_train_scope: head_only`, and choose a hard or soft target with `mtp_loss_type`
([MTP heads](../../agent-docs/optimization/mtp-heads.md) ↗).

For continued pre-training, tokenize the corpus once with `halo run prepare-dataset --mode text ...`
and train with `train_on_completions_only: false`. Set `init_from_scratch: true` to start from
random weights, which works under every parallelism layout
([Pre-training](../../agent-docs/training-methods/pretraining.md) ↗).

## What to watch

The loss should drop smoothly in the first hundred steps. If it is flat, it is almost always because
the assistant marker misses most rows, so their tokens are masked. You will see a "Could not find
response key" warning in the log for each such row. Set `log_decoded_samples: true` once to see exactly
what the model is shown, and check how many rows the length filter dropped. The log will warn you if it
dropped half the dataset or more.

The [SFT reference](../../agent-docs/training-methods/sft.md) ↗ covers every option, the vision-language
rules and the parallelism limits.
