# Preference Optimization

Three methods learn from comparisons and KTO from per-row binary labels. Pick by the shape of the rows you have.

| Row shape | Method | Why |
|---|---|---|
| `prompt` / `chosen` / `rejected` | [SMPO](smpo.md) | No reference model; the margin loss stops once a pair separates |
| `prompt` / `chosen` / `rejected` | [DPO](dpo.md) | Reference-based; 15 TRL loss types, combinable |
| `prompt` / `completion` / `label` | [KTO](kto.md) | Unpaired thumbs-up/down feedback |
| `prompt` / `chosen` / `rejected` → scorer | [Reward modeling](../reward-modeling.md) | A Bradley-Terry score head for rejection sampling or RL |

For several scored completions per prompt use [Offline GRPO](../grpo/offline.md). To generate during training
use [Online GRPO](../grpo/online.md) or [Async GRPO with Environments](../async-grpo/README.md). For one good
completion per prompt use [SFT](../sft.md).

## Dataset format

The three pairwise methods share one format, all fields `list[dict]` messages:

```jsonl
{"prompt": [{"role": "user", "content": "What is the capital of France?"}], "chosen": [{"role": "assistant", "content": "Paris is the capital of France."}], "rejected": [{"role": "assistant", "content": "France is in Europe."}]}
```

`prompt` is the conversation up to the point of divergence, and `chosen` and `rejected` are the two
competing completions. Reward modeling also uses implicit-prompt datasets. KTO uses an unpaired shape,
covered on its own page. [Dataset Formats](../../data/dataset-formats.md#preference-dposmpo) has the full
contract.

## Parallelism

All four run EP, TP, ETP, EP+TP and PP, but DPO and KTO are precompute-only under PP. Only SMPO declares CP
support: it CP-aggregates its per-sequence log-prob sums, while DPO and KTO run TRL's CP-unaware loss path and
the reward head needs the whole sequence to pool.
[Trainer Compatibility](../../reference/trainer-architecture.md#trainer-compatibility) has the full matrix.

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/preference/smpo.py \
    examples/preference/gptoss/smpo-gptoss-20b-tulu3-prefmix-ep.yaml \
    --expert_parallel_size=8
```

`halo launch smpo <config> --nproc 8 --expert_parallel_size=8` builds the same line; the other methods are `dpo`, `kto` and `reward/reward-model`.
