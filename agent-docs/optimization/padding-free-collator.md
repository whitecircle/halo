# Padding-Free Flash Attention Collator

The padding-free collators concatenate variable-length sequences into one flattened row and emit `cu_seq_lens`, so a varlen Flash Attention kernel can skip padding compute. They are SFT-only, selected by `select_data_collator` (`halo/data/collators/factory.py`) when `padding_free: true`. `padding_free` is mutually exclusive with `packing` and does not run under Context or Pipeline Parallelism.

SMPO also accepts `padding_free` (not under CP or PP, nor in VLM runs) and flattens the batch itself in `_forward_padding_free` (`halo/trainers/preference/smpo.py`). Without it, pad tokens go through every GEMM like real ones. See [GPU Training Theory → Padding and packing](../reference/gpu-training-theory.md#padding-and-packing) for the M-dimension argument.

SMPO also isolates its documents in the flattened row, through `position_ids` for attention and through `seq_idx` / `cu_seq_lens` segment markers for LFM-2, GatedDeltaNet and Nemotron-H's Mamba. The markers are built by the same gate these collators use (`halo/models/segment_markers.py`).

Implementations live in `halo/data/collators/packing.py`:

- `DataCollatorWithFlattening`: padding-free, no completion masking.
- `DataCollatorWithFlatteningAndCompletionMask`: padding-free with completion-only masking (train only on assistant responses).

## Configuration

`padding_free`, `packing`, `packing_strategy` and `eval_packing` come from TRL's [`SFTConfig`](../reference/configuration-reference.md#trl-trainer-configs). The completion-masking fields (`train_on_completions_only`, `assistant_message_template`) come from [`SFTScriptArguments`](../reference/configuration-reference.md#sftscriptarguments):

```yaml
padding_free: true
attn_implementation: "flash_attention_2"   # a varlen FA backend (FA2, FA3 or FA4)
packing: false                              # mutually exclusive with padding_free
train_on_completions_only: true
assistant_message_template: "<|im_start|>assistant\n"
```

`select_data_collator` checks the model's resolved `_attn_implementation` and refuses `padding_free` unless it is `flash_attention_2` / `_3` / `_4`, since no other backend reads the `cu_seq_lens` it emits. The SFT script runs the same check (`reject_multi_document_rows`) before loading the model, against the backend the loader will resolve for the checkpoint. [Flash Attention → Choosing a backend](flash-attention.md#choosing-a-backend) lists the models the loader moves off Flash Attention and why. FA4's varlen kernels are not validated with a softcap, so on Blackwell padding-free Gemma 2 uses FA2 when `attn_implementation` is unset ([Collators → Constraints](../data/collators.md#constraints)). [Flash Attention → Model-specific handling](flash-attention.md#model-specific-handling) covers a pinned backend.

Off a varlen backend, use packing or padded batches. Packing only warns there, except on the families whose forward attends across packed documents. [Document isolation under packing](../data/collators.md#document-isolation-under-packing) lists those and the families refused on every backend. Both collators flatten the mini-batch into a single row, so a dense backend's `[L, L]` mask spans the tokens of the whole batch. Keep packing at `per_device_train_batch_size: 1` on those backends and scale with `gradient_accumulation_steps`.

The collator returns `input_ids`, `labels` and `position_ids`, each shaped `[1, total_tokens]`, with `position_ids` restarting at each sequence. It also returns the varlen kwargs: `cu_seq_lens_q` and `cu_seq_lens_k` are 1-D int32 tensors of length `num_seqs + 1`, and `max_length_q` and `max_length_k` are Python ints. The varlen FA kernel reads `cu_seq_lens` to attend only within each sequence. `seq_idx` is also returned under `return_seq_idx`, which `select_data_collator` sets for the families whose conv, Mamba or linear-attention mixers read it (LFM-2, GatedDeltaNet, Nemotron-H).

## Benchmark results

Throughput is real tokens per second per GPU. The benchmark sets `include_num_input_tokens_seen="non_padding"`, so no mode gets credit for its padding.

The run used Qwen3-30B-A3B (128 experts, top-8) at `ep2` on 2× B300 (compute capability 10.3), Blackwell image, Halo 1.1.0 or earlier, with `--attn_implementation flash_attention_2`. Rows had `max_length` 4096 and documents uniform over about 512 to 1,536 tokens (mean about 1,024), at batch 2 per GPU with gradient checkpointing on, 8 steps and 3 warm-up. The benchmark script passes the trainer no collator, so all three modes ran TRL's `DataCollatorForLanguageModeling`, and Standard padded each batch to its longer row, not to `max_length`.

| Mode | tokens/s/GPU (real) | Step time | vs Standard |
|------|:-------------------:|:---------:|:-----------:|
| Standard | 922 | 2.08s | 1.0× |
| Packing | 13,341 | 0.59s | **14.5×** |
| Padding-Free | 4,178 | 0.46s | 4.5× |

Peak memory is 117 to 120 GiB in all three modes, mostly weights and optimizer states, with packing about 3 GiB higher. Packing fills each `max_length` row with about 4 real sequences, so a packed step holds 4.1× the real tokens of a Standard step (computed from the table). The packed step is also 3.5× shorter, and nothing recorded explains that. Padding-free trains the rows Standard does with the padding stripped, so its whole gain is step time.

FA4 runs these rows as well, compiling its kernels at load ([Flash Attention → Known issues](flash-attention.md#known-issues)). If `--attn_implementation` is not passed, the benchmark uses the loader's choice, FA4 on Blackwell (`tests/common/benchmark_args.py`).

## Parallelism compatibility

| Collator | EP | TP | CP | PP |
|----------|-----|-----|-----|-----|
| `DataCollatorWithFlattening` (+ `…AndCompletionMask`) | Yes | Yes | **No** | **No** |
| `DataCollatorWithPacking` (+ `DataCollatorForCompletionOnlyLMWithPacking`) | Yes | Yes | **No** | Yes |
| Padded ([class per config](../data/collators.md#factory-select_data_collator)) | Yes | Yes | Yes | Yes |

`select_data_collator` refuses both multi-document collators under CP, because padding-free rows vary in length, and the Ulysses attention path has no per-document boundaries, so packed documents would attend across each other. Use the padded collator with `pad_to_multiple_of=cp_size` ([Context Parallelism](../parallelism/context-parallelism.md)).

Padding-free does not run under PP, because the flattened width changes every step while the pipeline's point-to-point buffers keep the shape of the first step. Packing does run under PP, at one packed row per microbatch, outside the families whose layers do not read document boundaries ([PP packing](../parallelism/pipeline-parallelism.md#packing)).

## When to use each

- Use padded batches when the mean row fills more than about 80% of `max_length`, and under CP.
- Use packing when rows are much shorter than `max_length` (14.5× in the run above).
- Use padding-free to skip the padding FLOPs while each sample stays its own sequence.

## Running benchmarks

```bash
# All 3 collator modes (variable-length, avg 25% of max_length) — table above
torchrun --nproc_per_node=2 \
    tests/gpu/profiling/benchmark_collators.py --model qwen3-30b-a3b --ep 2 --seq 4096 \
    --batch_size 2 --attn_implementation flash_attention_2

# Shorter documents (avg 10% of max_length)
torchrun --nproc_per_node=2 \
    tests/gpu/profiling/benchmark_collators.py --model qwen3-30b-a3b --ep 2 --seq 4096 --avg_ratio 0.1

# Single mode
torchrun --nproc_per_node=2 \
    tests/gpu/profiling/benchmark_collators.py --model qwen3-30b-a3b --ep 2 --mode packing

# Fixed-length rows; add --packing or --padding_free for the other collators
torchrun --nproc_per_node=2 \
    tests/gpu/profiling/benchmark_sft_ep.py --model qwen3-30b-a3b --ep 2 --seq 16384
```
