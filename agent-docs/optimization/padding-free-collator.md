# Padding-Free Flash Attention Collator

The padding-free collators turn a batch of sequences of different lengths into a single flat row. They also emit `cu_seq_lens`, which a varlen Flash Attention kernel reads to skip the padding compute.

They are used for SFT only. `select_data_collator` (`halo/data/collators/factory.py`) picks them when `padding_free: true`. `padding_free` is mutually exclusive with `packing` and does not run under Context or Pipeline Parallelism.

SMPO also accepts `padding_free`, again not under CP or PP and not in VLM runs. It flattens the batch itself in `_forward_padding_free` (`halo/trainers/preference/smpo.py`). Without `padding_free`, the pad tokens go through every GEMM as if they were real tokens. See [GPU Training Theory → Padding and packing](../reference/gpu-training-theory.md#padding-and-packing) for the M-dimension argument.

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

`select_data_collator` refuses `padding_free` unless the model's resolved `_attn_implementation` is `flash_attention_2`, `_3` or `_4`, because no other backend reads the `cu_seq_lens` that the collator emits.

The SFT script does the same check earlier, in `reject_multi_document_rows`, before the model is loaded. There it uses the backend that the loader will resolve for the checkpoint. See [Flash Attention → Choosing a backend](flash-attention.md#choosing-a-backend) for the models that the loader moves off Flash Attention, and why.

On Blackwell, padding-free Gemma 2 uses FA2 when `attn_implementation` is not set, because the FA4 varlen kernels are not validated with a softcap ([Collators → Constraints](../data/collators.md#constraints)). If you pin a backend yourself, see [Flash Attention → Model-specific handling](flash-attention.md#model-specific-handling).

If you're not using a varlen backend, you can use packing or padded batches. Packing only warns there, except on the families whose forward attends across packed documents. [Document isolation under packing](../data/collators.md#document-isolation-under-packing) lists those, as well as the families that are refused on every backend.

Both collators flatten the mini-batch into a single row, so on a dense backend, the `[L, L]` mask covers the tokens of the entire batch. If you use packing on those backends, keep `per_device_train_batch_size: 1`. You can scale up with `gradient_accumulation_steps`.

The collator returns `input_ids`, `labels` and `position_ids`, each with shape `[1, total_tokens]`, where `position_ids` is reset at the start of each sequence. It also returns the varlen kwargs: `cu_seq_lens_q` and `cu_seq_lens_k`, which are 1-D int32 tensors of length `num_seqs + 1`, and `max_length_q` and `max_length_k`, which are Python ints. The varlen FA kernel reads `cu_seq_lens` to only attend within each sequence.

`seq_idx` is also returned if you set `return_seq_idx`, which `select_data_collator` does for the families whose conv, Mamba or linear-attention mixers read it (LFM-2, GatedDeltaNet and Nemotron-H).

## Benchmark results

Throughput here is counted in real tokens per second per GPU. The benchmark sets `include_num_input_tokens_seen="non_padding"`, so no mode gets credit for its padding.

The results are from Qwen3-30B-A3B, a 128-expert model with top-8 routing, on 2× B300 (compute capability 10.3). The run uses `ep2`, the Blackwell image, Halo 1.1.0 or earlier and `--attn_implementation flash_attention_2`. Rows have `max_length` 4096 and document lengths drawn uniformly from about 512 to 1,536 tokens (mean about 1,024). Batch size is 2 per GPU, gradient checkpointing is on, and there are 8 steps and 3 warm-up.

The benchmark script doesn't pass a collator to the trainer, so all three modes use TRL's `DataCollatorForLanguageModeling`. In Standard mode, the collator pads each batch to the longer of its two rows, not to `max_length`.

| Mode | tokens/s/GPU (real) | Step time | vs Standard |
|------|:-------------------:|:---------:|:-----------:|
| Standard | 922 | 2.08s | 1.0× |
| Packing | 13,341 | 0.59s | **14.5×** |
| Padding-Free | 4,178 | 0.46s | 4.5× |

Peak memory is 117 to 120 GiB in all three modes, and it's mostly weights and optimizer states. Packing is the highest, by about 3 GiB.

In Packing mode, each row of `max_length` is filled with about 4 real sequences. So the step contains 4.1× the real tokens of a Standard step (calculated from the table). The packed step is also 3.5× shorter. Nothing that was recorded explains why.

In Padding-free mode, the same rows are run as in Standard mode, but with the padding removed, so its whole gain is in step time.

FA4 runs these rows too, and it compiles its kernels when you load the model ([Flash Attention → Known issues](flash-attention.md#known-issues)). If you don't pass `--attn_implementation`, the benchmark uses the loader's choice, which is FA4 on Blackwell (`tests/common/benchmark_args.py`).

## Parallelism compatibility

| Collator | EP | TP | CP | PP |
|----------|-----|-----|-----|-----|
| `DataCollatorWithFlattening` (+ `…AndCompletionMask`) | Yes | Yes | **No** | **No** |
| `DataCollatorWithPacking` (+ `DataCollatorForCompletionOnlyLMWithPacking`) | Yes | Yes | **No** | Yes |
| Padded ([class per config](../data/collators.md#factory-select_data_collator)) | Yes | Yes | Yes | Yes |

If you use CP, `select_data_collator` refuses both multi-document collators. Padding-free is out because it uses rows of different lengths, and packing is out because the Ulysses attention path does not have per-document boundaries, so the packed documents would attend to each other. Use the padded collator with `pad_to_multiple_of=cp_size` ([Context Parallelism](../parallelism/context-parallelism.md)).

Padding-free also does not run under PP, because the width of the flattened row changes at every step, and the point-to-point buffers used for the pipeline keep the shape from the first step. Packing does run under PP, with a single packed row per microbatch. The families whose layers do not read document boundaries are the exception ([PP packing](../parallelism/pipeline-parallelism.md#packing)).

## When to use each

- Use padded batches if the mean row fills more than about 80% of `max_length`, and under CP.
- Use packing if the rows are much shorter than `max_length` (14.5× in the run above).
- Use padding-free to avoid the extra FLOPs of padding, while still keeping each sample as its own
  sequence.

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
