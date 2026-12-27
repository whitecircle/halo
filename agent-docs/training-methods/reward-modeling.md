# Reward Modeling

A reward model scores a (prompt, completion) pair with a single scalar. It is trained to fit pairwise preferences under the Bradley-Terry loss. Use it for rejection sampling or as a reward signal for RL. If you want to train a policy on the same pairs, use [DPO](preference/dpo.md) or [SMPO](preference/smpo.md) instead.

The trainer is `DistributedRewardTrainer`, the script is `scripts/training/reward/reward_model.py`, and the model class is `AutoModelForSequenceClassification` with `num_labels=1`. EP, TP, ETP, EP+TP and PP apply; CP does not, because the score head pools the whole sequence ([matrix](../reference/trainer-architecture.md#trainer-compatibility)).

## Dataset

Reward modeling uses the same pairwise data format as DPO and SMPO, with `prompt` / `chosen` / `rejected` columns. It also supports implicit-prompt datasets, which don't have a `prompt` column and instead repeat the common turns in both sides, like `Skywork/Skywork-Reward-Preference-80K-v0.2`. See [Dataset Formats](../data/dataset-formats.md#reward-modeling).

TRL's `RewardTrainer` does its own chat-templating and tokenization on the raw columns, with no hub-shape normalization. It concatenates `prompt + chosen` / `prompt + rejected`. If the completions repeat the turns of your `prompt` column, it silently renders the prompt twice. DPO and SMPO strip that prefix, and so does the reward VLM path.

The messages in the prompts can have keys that the messages in the replies do not, such as `thinking` or `tool_calls`. Before TRL writes the prompt into the reply column, the trainer therefore retypes the reply column to hold these keys ([Dataset maps](../data/dataset-formats.md#dataset-maps)).

You can also provide an optional `margin` column, which widens the target gap for each row.

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3.5-9B
dataset: Skywork/Skywork-Reward-Preference-80K-v0.2
test_size: 0.05
attn_implementation: sdpa          # the shipped recipe's pin; unset takes FA4 on Blackwell

max_length: 4096
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 1.0e-05             # the shipped recipes' value
num_train_epochs: 1
gradient_checkpointing: true
output_dir: checkpoints/rm-qwen3.5-9b-skywork-pref80k
```

TRL drops pairs where the chosen or rejected side is longer than `max_length`. `center_rewards_coefficient` penalizes `(chosen + rejected)²` to pull the scores toward zero mean. `tools_field` names a column holding per-row tool schemas. It is aliased onto `tools`, and is only rendered on conversational rows. `reasoning_effort_field` is refused: TRL only reads a level from its own `chat_template_kwargs` column. `images_field` is covered in [Vision-language](#vision-language). See [RewardConfig](../reference/configuration-reference.md#trl-trainer-configs) and [RewardScriptArguments](../reference/configuration-reference.md#other-script-arguments) for the types and defaults.

`max_length: null` uses the model's context window. The default `learning_rate` is TRL's `1e-4`, which is high for a full fine-tune. You can also provide a `chat_template_kwargs` column, which is splatted into the template.

If you don't set `attn_implementation`, you get the default of the padded scripts ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). With `reset_sinks: false`, that default requests nothing, and only a sink-carrying backend is accepted. `text_only_model` and `log_decoded_samples` both raise at startup, because neither can take effect.

If your tokenizer pads with eos, as DeepSeek-V4's does, then the `config.pad_token_id` that gets recorded binds `nn.Embedding(padding_idx=<eos id>)` on the next load. This masks the gradient on that row of the input embedding, and an INFO line says so. If you want the EOS embedding to train on the input side, give that base a `pad_token:` of its own.

## Launch

```bash
# Dense, plain FSDP2 data parallel
torchrun --nproc_per_node=8 scripts/training/reward/reward_model.py \
    examples/reward/qwen3_5/rm-qwen3.5-9b-skywork-pref80k.yaml

# MoE, expert parallel
torchrun --nproc_per_node=8 scripts/training/reward/reward_model.py \
    examples/reward/gptoss/rm-gptoss-20b-skywork-pref80k-ep.yaml --expert_parallel_size=8
```

`halo launch reward/reward-model <config> --nproc 8` builds the same line.

## PEFT / LoRA

```yaml
use_peft: true
lora_r: 16
lora_alpha: 32
lora_target_modules: [q_proj, k_proj, v_proj, o_proj]
lora_task_type: SEQ_CLS         # required for a pooled score head
lora_modules_to_save: [score]
```

LoRA is rejected under TP, EP+TP and PP ([PEFT](../optimization/peft.md#parallelism-compatibility)).

## Vision-language

For image-carrying pairs, you need a model family that has both a vision tower and a sequence-classification head. transformers 5.26 has one for `gemma3`, `qwen3_5` (dense), `qwen4` (dense), `t5gemma2`, `modernvbert` and `ultravbert`. Halo registers Gemma 4, MoE Qwen3.5/3.6 and Muse Glimmer in `halo/models/upstream/seq_cls_heads.py`. A checkpoint from a family that is not in that live registry is refused before the model is loaded, and the error names the families that are supported.

The data path is decided by the run, not the checkpoint. A run is a vision run if its dataset has an `images` or `image` column, or if `images_field` names one. A text recipe on a multimodal checkpoint stays on TRL's tokenize map.

```yaml
model_name_or_path: google/gemma-4-26B-A4B-it
dataset: path/to/vision_preference_dataset
images_field: images
max_length: 4096
```

Images are merged into the prompt conversation, which is shared by both sides of a pair. They fill unset `{"type": "image"}` placeholders in order, and otherwise are placed at the start of the first user turn. Images in a `chosen` or `rejected` completion are refused, as is `tools_field`. An `AutoProcessor` is the `processing_class` here, so every checkpoint exports `processor_config.json`.

`max_length` filters on the rendered text only. Vision tokens are counted at collation, which raises if a batch is over budget. Lower the image resolution or raise `max_length`.

## Testing a setup

```bash
torchrun --nproc_per_node=2 scripts/training/reward/reward_model.py <config> \
    --max_steps=5 --save_strategy=no --report_to=none
```

The covering tests are `pytest tests/cpu/trainers -m cpu`, `tests/gpu/trainers/other/test_reward.py` and `test_reward_vlm_e2e.py`. Under EP, TP and ETP, `tests/gpu/parallelism/ep/test_ep_pooled_head_trainers.py --trainer reward` covers save, exact resume and export. `tests/gpu/parallelism/pp/test_pp_reward_bt.py` and `test_pp_trainer_checkpoints.py --trainer reward` cover PP.

Once the model is trained, use `scripts/inference/reward_model/score.py` and `rejection_sample.py` ([Scripts](../reference/scripts-reference.md)) to score fresh generations or build preference pairs. Both generate from a `--dataset` prompt file against a served endpoint before scoring, and neither scores an existing (prompt, completion) corpus. Keep `--rm_dtype` at `bfloat16`: reward logits are unbounded, and fp16 saturates on the completions the score must separate.

## What to watch

| Signal | Reading |
|---|---|
| `accuracy` | Share of pairs scoring chosen above rejected (chance is 0.5) |
| `margin` | Mean chosen − rejected score |
| `min_reward` / `mean_reward` / `max_reward` | Score range; `center_rewards_coefficient` pulls `mean_reward` toward zero |

How you would know that something is wrong:

- If rows disappear during prep, `max_length` is filtering out the longer pairs, since it does not truncate them. The text path drops them silently. Only the VLM path reports a count. Compare the sizes of the splits, and then either increase `max_length` or shorten the pairs.
- If accuracy is stuck near 0.5 with LoRA, the score head is not being trained and is still freshly initialized. Use `lora_task_type: SEQ_CLS` to train and save the head with PEFT, or put it in `lora_modules_to_save`. You need an attention target in `lora_target_modules` in either case, because if you only train experts, the run is not PEFT-wrapped, and as a result `lora_task_type` leaves the head frozen and `lora_modules_to_save` raises.
