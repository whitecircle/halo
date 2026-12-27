# Throughput Benchmarks

This page reports throughput in tokens/s/GPU and achieved TFLOPS on NVIDIA B300, with the GPU count given in each section. Tokens/s/GPU is the headline metric since it divides by no hardware peak and needs no sparsity correction. Achieved TFLOPS is a diagnostic. See [GPU Training Theory → MFU](../reference/gpu-training-theory.md#mfu) for what MFU measures and why MoE complicates it.

![Twelve bench shapes on 8× B300: 1.2.0 runs each faster than 1.1.0, from 1.11× on Qwen3-8B FSDP2 to 2.07× on gpt-oss-20b ep4 × etp2, and peak memory moves at most 1.65 GiB](../assets/benchmarks/release_comparison.png)

## Setup

- **GPU**: The B300 SXM6 has 288 GB of HBM3e by NVIDIA's specification. The driver reports 148 SMs, though NVIDIA's article on the chip gives 160. Halo's registry (`halo/hardware.py`) puts the peak at 2,250 TFLOP/s for bf16, 4,500 for fp8 and 9,000 for fp4. A large square bf16 GEMM measured on one B300 runs at about 1,800 TFLOP/s for its first 40 ms or so and about 1,400 sustained at the board's 1,100 W limit, which is 80% and 62% of the registry's bf16 value ([GPU Training Theory → The arithmetic rate](../reference/gpu-training-theory.md#the-arithmetic-rate)).

    The peak scales the MFU and S-MFU percentages only. The tok/s/GPU and achieved-TFLOPS columns below do not use it.

- **Framework**: PyTorch 2.11+cu130 with DeepEP, Flash Attention and Liger. The Blackwell image ships FA2 and FA4 together. `--attn_implementation` defaults to `None` in `tests/common/benchmark_args.py`, which auto-selects `flash_attention_4`, so a table runs FA4 unless its section or row names another backend.

    FA4's end-to-end gain is small on MoE and EP and grows with sequence length on dense ([Flash Attention](flash-attention.md)).

    [Liger → Benchmarks](liger-kernels.md#benchmarks) measures Liger's host time per kernel launch. Its fused linear cross-entropy also reads the number of non-ignored targets in the batch to the host in every forward, a host sync in each fused-loss micro-batch (upstream). On Halo's paths, this count only feeds token accuracy.

- **Release**: each section names the release it was measured on. [1.2.0 against 1.1.0](#120-against-110), the [EP phase split](#where-the-ep-steps-time-goes), [recipes and real text](#recipes-and-real-text), the NUMA A/B and the [framework comparison on Halo 1.2.0 against TRL, NeMo AutoModel and Megatron Bridge](#long-context-against-trl-nemo-automodel-and-megatron-bridge) were measured on 1.2.0 code, and [GRPO against Miles](#grpo-against-miles) on 1.3.0rc1's. Every other table was measured on Halo 1.1.0 code or earlier. Those older rows predate 1.2.0's MoE route sort, local-shard TP linears, two-layer FSDP2 units and single Ulysses exchange, which make most EP, TP, ep1 and CP rows faster. They also predate its step clock, which counts the host time between steps and reads 1.4–2.1% lower tok/s than the clock these rows used. Their per-GPU rates count a shared batch once ([Metrics](#metrics)).
- **cuBLAS pin**: the image's pinned cuBLAS ([Docker](../infrastructure/docker.md)) does not change SFT throughput on 1.3.0rc1, at 38,939 against 39,183 tok/s/GPU on one GPU over steps 3–20 and 17,279 against 17,286 at EP8 over steps 3–10, so the pin did not move the 1.2.0 SFT rates below.
- **Optimizer**: AdamWBF16 with stochastic rounding, 6 bytes per parameter. Gradient checkpointing is on unless a row says "GC off".
- **Config**: the benchmark runs 3 warmup and 7 measured steps (defaults `--warmup 3 --steps 10`). Throughput is the average over the warm steps from `EfficiencyCallback`, and peak memory is its `torch.cuda.max_memory_allocated`, in GiB (2³⁰ bytes), both from rank 0.
- **Cold compiles**: on a fresh `TRITON_CACHE_DIR`, a recipe's first 20 or so steps run at about 40% of its steady rate while one-off kernels compile, once per kernel shape. For example, Qwen3.5-35B-A3B's recipe runs at about 7,100 tok/s/GPU cold against 17,225 warm, so use a warm cache to read a rate.

## 1.2.0 against 1.1.0

Both releases ran on one 8× B300 host at batch 1 with gradient checkpointing on, each on its own image, over the seeded
uniform-token corpus of `make bench`
([Golden performance baselines](../contributing/README.md#golden-performance-baselines)). Each row is the median of
three recorded runs per release, after a warm-up and interleaved (six on the Qwen3.5 s4096 row). The rate is wall clock:
tokens per step × steps ÷ the wall time of steps 5–20 ÷ 8 GPUs. Logged tok/s/GPU is not comparable across the two
releases, because 1.1.0 counts a shared TP or ETP batch on every rank in its group and its clock excludes the host time
between steps. Peak is the highest rank's allocated peak.

| Shape | 1.1.0 tok/s/GPU | 1.2.0 tok/s/GPU | 1.2.0 / 1.1.0 | Peak GiB, 1.1.0 → 1.2.0 |
|---|---:|---:|---:|---|
| Qwen3-8B FSDP2, s4096 | 13,935 | 15,490 | 1.11× | 26.02 → 26.38 |
| Qwen3-8B CP2, s4096 | 7,635 | 8,748 | 1.15× | 25.07 → 24.00 |
| Qwen3-8B TP2, s4096 | 3,861 | 7,013 | **1.82×** | 22.53 → 22.53 |
| gpt-oss-20b ep1, s4096 | 11,114 | 14,304 | 1.29× | 60.29 → 61.83 |
| gpt-oss-20b ep2, s4096 | 12,121 | 14,107 | 1.16× | 78.97 → 77.32 |
| gpt-oss-20b ep8 with a gathered save, s4096 | 10,349 | 11,896 | 1.15× | 26.87 → 26.47 |
| gpt-oss-20b ep8, `ep_buffer_backend: legacy`, s4096 | 8,801 | 9,826 | 1.12× | 26.67 → 26.24 |
| gpt-oss-20b ep8 × tp2, s4096 | 4,749 | 6,013 | 1.27× | 31.11 → 31.16 |
| gpt-oss-20b ep8 × cp2, s4096 | 7,501 | 9,085 | 1.21× | 25.18 → 23.58 |
| gpt-oss-20b ep4 × etp2, s4096 | 4,589 | 9,521 | **2.07×** | 26.14 → 25.75 |
| Qwen3.5-35B-A3B ep8, s4096 | 7,893 | 8,974 | 1.14× | 43.03 → 41.63 |
| Qwen3.5-35B-A3B ep8, s16384 | 11,618 | 14,275 | 1.23× | 74.89 → 74.96 |

- No row runs slower on 1.2.0, though the comparison covers only these twelve shapes. The attention backend also
  differs on the two Qwen3.5 rows, SDPA on 1.1.0 and FA4's head_dim-256 path on 1.2.0.
- Peak memory falls or stays within 0.07 GiB, except Qwen3-8B FSDP2 (+0.36 GiB) and gpt-oss-20b ep1 (+1.54 GiB), the
  cost of [two decoder layers per shard group](../parallelism/data-parallelism.md#shard-groups).
- The gathered save takes 29.13 s on 1.1.0 and 29.08 s on 1.2.0, at 4.94 and 4.87 GiB peak host RSS.
- The 1.2.0 arm ran a release candidate. On the release's code, medians of three on another machine put the eight shapes
  the band covers within 2% of these rates and their allocated peaks within 0.01 GiB, so ep4 × etp2 measures 2.04×
  against the same 1.1.0 rate. A single repeat can fall outside that range: Qwen3-8B CP2 read 8,377 once, and FSDP2
  12,758 on a cold first row. On a logged rate the other four rows read 9,107 for ep8 × cp2 (8,749 on its first run),
  9,699 for ep8 `legacy`, and 8,960 at s4096 and 13,951 at s16384 for Qwen3.5-35B-A3B, the last 2.3% under its row.

`make bench BAND=1` checks eight of these shapes and the gathered save against the five-repeat baselines in
`tests/baselines/bench/`, measured on the same code. The same-code A/Bs of the largest changes are on their own pages:
[local-shard TP linears](../parallelism/tensor-parallelism.md#local-shard-linears),
[ETP grouped GEMM](../parallelism/expert-tensor-parallelism.md#forward-path),
[two-layer shard groups](../parallelism/data-parallelism.md#shard-groups), the
[routing sort](grouped-gemm.md#performance), the
[single Ulysses exchange](../parallelism/context-parallelism.md#how-ulysses-works) and the
[fused AdamWBF16 step](bf16-optimizer.md#benchmarks). Pipeline parallelism did not run on 1.1.0. Its 1.2.0 rates are on
[its own page](../parallelism/pipeline-parallelism.md#measured-throughput), which also explains what a logged PP rate
counts. GLM-5.3-Flash's rates, with and without its kernels, are on [GLM-5 Next](../models/glm5-next.md#throughput),
and Nemotron-H's on [its page](../models/nemotron-h.md#memory).

## Full-parameter SFT framework comparison

### Long context against TRL, NeMo AutoModel and Megatron Bridge

These are full-parameter SFT runs on 8× B300 in bf16, with gradient checkpointing except where a layout note says otherwise. The data is UltraChat 200k rendered with each model's chat template and packed from whole documents into rows of exactly 64k or 128k tokens. A row holds about 55 or 109 documents, and the longest document is 4,579 tokens, so "long" means long packed rows. Every framework reads the same rows with documents isolated, and rates count attended tokens. Cells are tok/s/GPU (peak GiB); † marks an nvidia-smi peak.

| Model, tokens per row | Halo 1.2.0 | Megatron Bridge | TRL 1.17.1 | NeMo AutoModel 0.7.0 |
|---|---:|---:|---:|---:|
| Qwen3.5-9B, 64k | 17,206 (54.3) | **19,431** (245.5†) | 14,735 (56.0) | 10,360 (99.3) |
| Qwen3.5-9B, 128k | 17,093 (82.1) | **17,348** (241.1†) | 14,601 (86.8) | 9,451 (166.4) |
| Qwen3.6-35B-A3B, 64k | **23,637** (139.1) | 21,559 (224.6†) | 16,126 (138.8) | 12,340 (99.1) |
| Qwen3.6-35B-A3B, 128k | **23,647** (139.1) | 21,109 (244.2†) | 16,112 (138.8) | 12,026 (139.3) |
| Qwen3.5-122B-A10B, 64k | **8,933** (188.7) | 4,781 (254.0†) | 5,936 (194.5) | 5,397 (219.3) |
| Qwen3.5-122B-A10B, 128k | **8,943** (188.7) | does not fit | 5,951 (194.5) | 4,683 (227.1) |

Halo 1.2.0 ran on its released `blackwell` image.
TRL 1.17.1 was benchmarked on the same image with Transformers 5.20.2, Liger 0.8.2 and FA4 4.0.0b37.
NeMo AutoModel is 0.7.0 (container 26.10.00, Transformers 5.18.0). Megatron Bridge comes from the NeMo 26.10
container, a 0.7.0 release-candidate commit with Megatron Core 0.20.0.

Each framework ran the best layout found for it:

- **Halo.** The dense 9B runs on DP8 ZeRO-2, while the MoE models use EP1 with FSDP-sharded experts, with ZeRO-2 for
  the 35B and ZeRO-3 with expandable segments for the 122B. All use FA4, fused linear cross-entropy and full
  checkpointing, at batch 2 at 64k for the MoE models and batch 1 otherwise.
- **Megatron.** The 9B runs on TP2 at 64k and TP4 at 128k, with sequence parallelism and no recompute. The 35B runs on
  EP2 at 64k, with two micro-batches per step, the tokens per step of Halo's batch 2 (20,273 at one), and on EP4 at
  128k. The 122B runs on TP8, with an fp16 master copy and bf16 moments. At 128k, it runs only with the optimizer
  offloaded to the CPU, at 1,935 tok/s/GPU, which is a different regime, so the table omits it.
- **TRL.** The 9B and 35B run on ZeRO-2 and the 122B on ZeRO-3, with bf16 weights and optimizer state, Liger and FA4. The 35B and 122B run
  at batch 2 at 64k.
- **NeMo.** The 9B runs on DP8 with TE attention and, at 64k, per-layer compile. The 35B runs on EP2, and the 122B on
  EP4 at 64k and EP8 at 128k. All use activation checkpointing.

Halo leads on both MoE models, running at 1.10–1.12× Megatron, 1.47× TRL and 1.9–2.0× NeMo on the 35B, and at 1.50× TRL and 1.7–1.9× NeMo on the 122B. On the dense 9B it leads TRL by 1.17× and NeMo by 1.7–1.8×, but trails Megatron by 11.5% at 64k and is level at 128k (−1.5%). Halo's tensor parallel path forces the fused loss head off, so the full `[tokens, vocab]` logits are materialized. No Halo layout without checkpointing fits, with peaks of 258–265 GiB, and Halo's TP rows run far below DP8 ([by layout](#results-by-parallelism-layout)). Megatron's vocabulary-parallel loss lets its TP2 row skip recompute. No Halo layout that beats DP8 with full checkpointing was found. Partial checkpointing at a fixed interval, chunked loss under TP and activation offload were not tried.

Keep these conditions in mind when reading the table:

- **Optimizer regimes differ.** Halo trains bf16 parameters with stochastic rounding (6 bytes per parameter). TRL's rows
  keep bf16 parameters and Adam moments, with no stochastic rounding. Its fp32-master runs are within 3% on the 9B and
  35B, but do not fit on the 122B. NeMo logs bf16 parameters with bf16 Adam updates and state. Megatron keeps fp32 main
  parameters in a distributed optimizer, except for the 122B rows, which use an fp16 master and bf16 moments.
- **Two machines.** Halo and TRL were run on one 8× B300 node, and NeMo and Megatron on another of the same type. The
  difference between the two nodes was not measured, so do not read too much into small gaps between the two groups.
- **Measured steps differ.** After warm-up, Halo averages 9 steps, TRL 7, and NeMo and Megatron 6. The TRL rows were
  run with Halo 1.2.0's FLA launch options, the Blackwell `num_warps=2` restriction on the delta rule's state kernel
  that fla itself applies from 0.5.2. Without it, fla 0.4.2, the pin in the 1.2.0 image, is not deterministic on packed
  rows.
- **Peak memory has different sources.** Halo, TRL and NeMo report torch's allocated peak, while Megatron's numbers come
  from nvidia-smi, which includes allocator cache and reads 10–20% higher, so do not compare them directly. NeMo's 122B
  64k row uses 266.1 of 267.7 GiB by nvidia-smi.
- **Selection is asymmetric.** Each Halo row is the median of 3 runs of a chosen setup, with a spread of 0.01–0.27%. The
  other frameworks' rows are single runs of their best layouts, up to five tried for NeMo. Halo's trainer shuffles rows.
  In file order, as the other frameworks read them, throughput moves at most 0.2% and the first-step loss agrees with
  the other frameworks within 0.3%.
- **NeMo's search was limited and is not its ceiling.** Its EP1 layout is refused by an FSDP uniform-dtype assertion, and
  the 9B tried no TP and no layout without activation checkpointing. The 122B EP4 gain over EP8 (3.9%) is confounded with
  expandable segments and is a single run. NeMo's 35B EP2 uses 99.1 GiB against Halo's 139.1.
- **Halo EP above 1 was not run at 128k.** The dispatch has no token ceiling within a domain
  ([ceiling](../infrastructure/deepep.md#dispatch-token-ceiling)). EP2 trains 140k-token rows on Qwen3.5-35B-A3B in a
  separate SFT step (one row per rank, two GPUs), and the loss matches EP1 on both transports, with legacy 1.6x slower.
  Elastic EP8 deadlocks from about 64k tokens per rank
  ([Transport backend](../infrastructure/deepep.md#transport-backend)).
- **Isolation was checked on slices, not on full rows in the training step.** Halo 35B and 122B have passed an
  edit-one-document test with a negative control (the same forward without document boundaries moves the other
  documents), forward only, on EP1 with FA4, on slices of about 5k tokens. The same kind of test covers Halo 9B,
  TRL 9B, 35B and 122B, NeMo 9B and 35B (its 64k best rows compare edited and unedited runs without a control run of
  their own) and Megatron 9B and 35B. NeMo's 122B and 128k 35B rows and Megatron's 122B rows have no such check.

### Levers on packed 64k and 128k rows

These runs are on Halo 1.2.0, with the same rows and optimizer as the table.

- **[Fused linear cross-entropy](liger-kernels.md#crossentropy-vs-fusedlinearcrossentropy).** On Qwen3.5-9B at 64k the
  first-step loss is identical with and without it. Without checkpointing the 64k row still runs out of memory with it (DP8, 264–265 GiB at the failure), and under TP, where it is forced off, the checkpointed row
  peaks at 215–217 GiB. Qwen3.5/3.6 default to plain cross-entropy, whose fp32 `[tokens, vocab]` plane over their 248k
  vocabulary is 129.5 GiB at a 140k-token row, so rows that long need `fused_linear_cross_entropy: true`.
- **EP1 over EP8 with checkpointing.** Qwen3.6-35B-A3B at 64k and batch 1 reads 22,301 on EP1 (115.8 GiB), 21,869 on
  EP2 (154.5) and 19,326 on EP8 (122.1), all on FA2. EP2 with FA4 reads 22,522 against EP1's 22,937, and varying `HALO_DEEPEP_NUM_SMS`
  changes nothing. The order can reverse without checkpointing at 16k ([by layout](#results-by-parallelism-layout)).
- **Batch 2 at 64k** is the same as batch 1 at 128k, with the same tokens per GPU per step and the same rate and peak:
  23,637 and 23,647 tok/s/GPU on the 35B (139.1 GiB both), 8,933 and 8,943 on the 122B (188.7 GiB both), 16,782 and
  16,793 on the 9B (FA2, 82.1 GiB both). On the 9B, the rate falls with batch at 64k, from 17,017 to 16,782 and 16,457
  at batches 1, 2 and 4.
- **Gradient accumulation** does not help on the 35B at 64k: 2 micro-batches with `fsdp_defer_grad_sync` read 23,083
  against 22,937 for batch 1 (+0.6%), at 177.9 GiB.
- **EP4 with ETP2** is accepted and runs at half the EP1 rate on the 35B (11,228), because only 4 of 8 ranks hold data.

### Short context at 16k and 4k

These are full-parameter SFT runs on 8× B300 in bf16, with 131,072 tokens per step in every row (batch 1 at 16k, batch 4 at 4k). The rows are UltraChat text concatenated to exactly 16,384 or 4,096 tokens and attended as one causal sequence, the same rows for every framework. Cells are tok/s/GPU (peak GiB); `—` marks a row left out, per the NeMo layout note.

| Model, tokens per row | Halo 1.2.0 | TRL 1.17.1 | NeMo AutoModel 0.7.0 | Megatron Bridge |
|---|---:|---:|---:|---:|
| Qwen3-8B, 16k, no checkpointing | **18,097** (98.9) | 16,394 (117.9) | 13,474 (153.8) | 16,043 (179.3) |
| Qwen3-8B, 4k | **22,415** (98.9) | 19,810 (117.9) | 15,284 (153.8) | 19,163 (178.8) |
| gpt-oss-20b, 16k, no checkpointing | **26,612** (116.3) | 9,595 (163.5) | 21,816 (121.5) | 16,445 (177.0) |
| gpt-oss-20b, 16k, checkpointing | **21,559** (62.1) | 8,741 (76.6) | 16,549 (44.4) | 13,140 (108.0) |
| gpt-oss-20b, 4k | **30,348** (116.3) | 9,908 (163.5) | 24,094 (121.5) | 19,183 (176.1) |
| Qwen3.5-35B-A3B, 16k | **20,251** (168.5) | 14,357 (208.4)¹ | — | 15,561 (210.9) |
| Qwen3-30B-A3B, 16k | 17,482 (202.3) | 13,726 (166.9) | 14,976 (121.4) | **18,354** (165.8) |
| Qwen3.6-35B-A3B, 16k | **20,067** (169.3) | 12,591 (209.7)² | — | 16,015 (212.1) |

¹ FA4, steady state from a 5-step check; a 10-step run with two slow steps reads 13,137. ² SDPA attention; the FA4 run was not made.

Bold marks the best cell of a row. The layouts are:

- **Halo.** Each cell is the median of 3 runs of the 1.2.0 release with opt-in settings on. Qwen3-8B runs on DP8
  ZeRO-2, and gpt-oss-20b and Qwen3-30B-A3B run on EP1. All three use
  [fused linear cross-entropy](liger-kernels.md#crossentropy-vs-fusedlinearcrossentropy), and gpt-oss keeps its
  attention sinks live. Qwen3.5-35B-A3B and Qwen3.6-35B-A3B run on EP8 with `HALO_EP_SHARED_OVERLAP=1` and
  `--numa-binding node`.
- **TRL.** All rows use ZeRO-2 with Liger. The router auxiliary loss is off for gpt-oss, whose default adds 0.9× it to
  the loss. The Qwen3.5-35B-A3B row uses FA4 and the Qwen3.6-35B-A3B row uses SDPA.
- **NeMo.** Qwen3-8B runs on the Hugging Face path with FA4 (the recipe's own attention reaches 9,503 tok/s/GPU
  at 153.8 GiB at 16k). gpt-oss runs on EP1, and Qwen3-30B-A3B on EP1 with FA4. The NeMo rows for
  Qwen3.5-35B-A3B and Qwen3.6-35B-A3B are omitted because those runs built the checkpoint's MTP head.
- **Megatron.** Qwen3-8B runs on TP1 and gpt-oss on EP4. The Qwen3.5/3.6 rows use EP8 with HybridEP and CUDA graphs
  off, after the recipe default ran out of memory, and Qwen3-30B-A3B uses EP8 with the B300 performance recipe and CUDA
  graphs. The Qwen3-8B and gpt-oss rows use generic H100 recipes and the three Qwen MoE rows keep the router auxiliary
  loss on (0.001). Peaks are Megatron's own allocated maximum on rank 0.

The optimizer regimes and the two machines are the same as in the long-context table. NeMo reports rank 0's peak, which
can understate a MoE rank by up to 9 GiB. Halo and TRL measure 7 steps after warm-up, NeMo and Megatron 20. Halo is 4.8%
behind Megatron on Qwen3-30B-A3B. TRL has no expert-parallel option of its own
([Halo vs stock TRL](halo-vs-stock-trl.md#trl-expert-parallelism)).

### Results by parallelism layout

These tables show every layout each framework ran on these rows, in tok/s/GPU. Bold is the framework's best on the line. `OOM` means it ran out of memory, `refused` means it was rejected at startup, and `—` means it was not run. TRL's plain FSDP2 sits in the EP1 column because EP1 also keeps experts FSDP-sharded. Pipeline and context parallelism are not compared here, but Halo's PP rates are on [its page](../parallelism/pipeline-parallelism.md#measured-throughput).

**Qwen3.6-35B-A3B, packed rows, checkpointing:**

| Framework, tokens per row | EP1 / plain FSDP2 | EP2 | EP4 | EP8 |
|---|---:|---:|---:|---:|
| Halo 1.2.0, 64k | **23,637** | 22,522 | refused | 19,326 |
| Halo 1.2.0, 128k | **23,647** | — | refused | — |
| Megatron Bridge, 64k | OOM | **21,559** | 19,965 | 18,638 |
| Megatron Bridge, 128k | — | 10,567 | **21,109** | 18,873 |
| NeMo AutoModel 0.7.0, 64k | refused | **12,340** | 11,977 | 11,360 |
| NeMo AutoModel 0.7.0, 128k | refused | **12,026** | 11,589 | 10,949 |
| TRL 1.17.1, 64k | 16,126 | — | — | — |
| TRL 1.17.1, 128k | 16,112 | — | — | — |

Each cell is the best row for that layout. At 64k, Halo's EP1 and TRL use batch 2 (Halo's EP1 at batch 1: 22,937), and
Megatron's EP2 and EP8 use two micro-batches per step, the same tokens per step (one micro-batch: 20,273 and 18,143).
Halo's EP8 uses FA2, its other cells FA4. Halo refuses EP4 alone on one NVLink domain
([mechanism](../parallelism/expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs)). Halo's EP2 and EP8 at
128k were not run on the 35B, nor its EP8 on the 122B. Megatron's EP2 at 128k ran at the memory limit (267.7 GiB by
nvidia-smi), so its rate reflects memory pressure, not the layout.

**Qwen3.5-122B-A10B, packed rows, checkpointing:**

| Framework | 64k | 128k |
|---|---|---|
| Halo 1.2.0 | **EP1 ZeRO-3 8,933** (batch 2; batch 1: 8,395); EP8 OOM; EP8 with activation offload 7,061 | **EP1 ZeRO-3 8,943**; EP8 not run |
| Megatron Bridge, fp16 master | EP8 OOM; EP8+TP2 OOM; EP8+TP4 4,454; **EP8+TP8 4,781** | EP8+TP8 OOM, and 1,935 with the optimizer on the CPU |
| NeMo AutoModel 0.7.0 | EP2 OOM; **EP4 5,397** (expandable segments, 266.1 of 267.7 GiB by nvidia-smi); EP8 5,193 | EP8 4,683 |
| TRL 1.17.1 | ZeRO-3 5,936 (batch 2; batch 1: 5,690) | ZeRO-3 5,951 |

**Qwen3.5-9B, packed rows:**

| Framework, tokens per row, recompute | DP8 | TP2 | TP4 | TP8 |
|---|---:|---:|---:|---:|
| Halo 1.2.0, 64k, full | **17,206** | 11,086 | 7,106 | — |
| Halo 1.2.0, 128k, full | **17,093** | OOM | OOM | — |
| Megatron Bridge, 64k, full | 16,614 | — | — | — |
| Megatron Bridge, 128k, full | 16,389 | — | — | — |
| Megatron Bridge, 64k, off | OOM | **19,431** | 17,145 | — |
| Megatron Bridge, 128k, off | — | — | **17,348** | 12,346 |

Halo's TP2 row only fits with expandable segments. TRL (14,735 and 14,601) and NeMo (10,360 and 9,451) ran DP8 only.
Megatron's lead comes from dropping recompute, which TP2 makes possible. With selective recompute its TP2 reads
16,563 at 64k. Halo's TP2 is 36% below its own DP8, with the fused loss head forced off.

**16k, no checkpointing:**

| Model, framework | EP1 / plain FSDP2 | EP2 | EP4 | EP8 |
|---|---:|---:|---:|---:|
| gpt-oss-20b, Halo 1.2.0 | **25,872** | 24,582 | refused | 19,817 |
| gpt-oss-20b, Megatron Bridge | 14,523 | 16,044 | **16,445** | 14,631 |
| gpt-oss-20b, NeMo AutoModel 0.7.0 | **21,816** | 9,314 | — | 6,948 |
| gpt-oss-20b, TRL 1.17.1 | 9,595 | — | — | — |
| Qwen3-30B-A3B, Halo 1.2.0 | **17,497** | 17,478 | refused | 16,813 |
| Qwen3-30B-A3B, Megatron Bridge | — | 16,451 | 18,058 | **18,354** |
| Qwen3-30B-A3B, NeMo AutoModel 0.7.0 | **14,976** | 14,359 | — | 10,543 |
| Qwen3-30B-A3B, TRL 1.17.1 | 13,726 | — | — | — |
| Qwen3.5-35B-A3B, Halo 1.2.0 | 19,118 | 19,679 | refused | **19,788** |
| Qwen3.5-35B-A3B, Megatron Bridge | — | — | 15,168 | **15,561** |
| Qwen3.5-35B-A3B, TRL 1.17.1 | 14,357 | — | — | — |
| Qwen3.6-35B-A3B, Halo 1.2.0 | 18,910 | **19,634** | refused | 19,395 |
| Qwen3.6-35B-A3B, Megatron Bridge | — | — | — | 16,015 |
| Qwen3.6-35B-A3B, TRL 1.17.1 | 12,591 | — | — | — |

The Halo cells here are single runs on default settings, which differ from re-runs by up to 0.3%. The 16k table above
adds fused linear cross-entropy or shared overlap to the best of them. For dense Qwen3-8B, Megatron reads 16,043,
14,896 and 12,328 at TP1, TP2 and TP4. TRL's Qwen3.5-35B-A3B cell is its FA4 steady state and its Qwen3.6-35B-A3B cell
SDPA, as above.

More expert parallelism is not automatically faster. With checkpointing at long context, Halo is fastest on EP1, a
layout that does not fit under Megatron on the 35B at 64k and that NeMo refuses. Without checkpointing at 16k, Halo's
layouts on the Qwen3.5/3.6 models are within 4% of each other, while NeMo falls 57% from EP1 to EP2 on gpt-oss-20b.

### Gemma 4 26B-A4B and Mistral Small 4 119B (older framework releases)

These tables ran on older releases than the ones above, and each names its own.

**Gemma 4 26B-A4B** ran on 2× B300 in BF16 at micro-batch 1 per GPU, with Halo at its main branch of 2026-09-24. Every framework trains on the same tokens, labels and row order, with the same optimizer hyperparameters. Each uses its newest release of 2026-09-24 (NeMo AutoModel container 26.08.00, Megatron Bridge 0.6.1), in the fastest configuration tried. Tokens/s are measured over steps 6–25 of 25 at 2,048 tokens per row, and over steps 6–50 of 50 at 16,384 tokens per row, with 8 rows packed into one causal sequence. Peak memory is `max_memory_allocated`, the max over ranks.

Each rate is the mean of its configuration's valid runs, where a run is excluded if its token-weighted step-1 loss is
more than 2% from the common value. In a separate run set, Halo measures 15,090 cluster tok/s at 2,048 tokens and 16,219
at 16,384, within 1% of its rows below at the same peak memory.

| framework | version | layout | cluster tok/s | peak GiB/GPU |
|---|---|---|---:|---:|
| Halo | main branch of 2026-09-24, with the MoE kernels and sliding-window attention | EP2 + FSDP2, bf16 experts, `sdpa_flex_sliding`, no checkpointing | **14,980** | **101.8** |
| Axolotl | 0.19.0 | FSDP2 no-reshard, FA2 sliding | 9,064 | 137.6 |
| NeMo AutoModel | container 26.08.00 | EP2 + FSDP2, eager attention | 7,424 | 119.1 |
| Unsloth | 2026.9.11 | DDP, bf16 AdamW | 6,100 | 238.6 |
| Megatron Bridge | 0.6.1 (NeMo 26.08.01) | EP2, distributed optimizer, fp32 master | 5,462 | 255.6 |
| MS-SWIFT | 4.5.3 | FSDP2, fp32 master | 5,342 | 195.1 |

At 16,384 tokens per row each framework starts from its 2,048-token configuration and turns on its own activation
checkpointing when that runs out of memory:

| framework | what it needs at 16,384 tokens | cluster tok/s | peak GiB/GPU | at 2,048 tokens |
|---|---|---:|---:|---:|
| Halo | nothing (no checkpointing) | **16,204** | 225.0 | 14,980 |
| Axolotl | nothing (no checkpointing) | 12,274 | 249.1 | 9,064 |
| Unsloth | Unsloth gradient checkpointing | 6,190 | 240.9 | 6,100 |
| NeMo AutoModel | activation checkpointing | 5,682 | 183.6 | 7,424 |
| Megatron Bridge | full recompute + bf16 Adam moments | 4,514 | 245.8 | 5,462 |
| MS-SWIFT | FSDP activation checkpointing | 2,820 | 204.9 | 5,342 |

- Halo uses the least memory at 2,048 tokens. At 16,384 tokens Halo and Axolotl are the only two frameworks that
  fit without checkpointing, Halo at 225.0 GiB and Axolotl at 249.1. NeMo AutoModel and MS-SWIFT use less memory at
  this length with activation checkpointing, at 35% of Halo's rate or less. Megatron Bridge fits only with bf16
  Adam moments on top of full recompute.
- Axolotl's first runs in each environment measured 9,604–9,630 tok/s at 2,048 tokens, and its second runs
  8,313–8,709. Its row averages all four.
- Unsloth's step-1 loss varies between runs on identical, verified rows, so its rows are the means of its valid runs (two
  of four at 2,048 tokens, five of six at 16,384, each 16,384-token pair from a fresh environment run alone).
- Halo's loss falls faster over the first steps (2.05 at step 2 against 4.54–4.67) because AdamWBF16 rounds the bf16
  weights stochastically. From step 5 on it tracks the fp32-master frameworks.

Per-run tokens/s, memory and step-1 loss are in `agent-docs/assets/benchmarks/gemma4-sft-2026-09/summary_2048.tsv` and `agent-docs/assets/benchmarks/gemma4-sft-2026-09/summary_16384.tsv`. The protocol and harness are in `scripts/benchmarks/gemma4_sft/`. Run `BENCH_ROOT=<dir> [BENCH_SEQ=16384 BENCH_STEPS=50] bash scripts/benchmarks/gemma4_sft/reproduce.sh` to build the data, run every framework and make the summary.

Halo 1.2.0 runs 15,641 cluster tok/s on this protocol at 2,048 tokens, against 8,670 on Halo 1.0.0, and 16,129
against 3,980 at 16,384. Each rate is the mean of four runs per version on one host
(`scripts/benchmarks/gemma4_sft/results/halo_1.0.0_vs_1.2.0.tsv`). The peaks are the largest of the four runs, 101.9
against 101.8 GiB at 2,048 tokens and 225.1 against 244.6 GiB at 16,384.

[Gemma 4](../models/gemma4.md) describes the kernels Halo runs for it.

![Cluster tokens/s against peak GiB per GPU for six frameworks on Gemma 4 26B-A4B. At 2,048 tokens per row Halo leads at 1.65× Axolotl with the least memory. At 16,384 Halo leads at 1.32× Axolotl; Unsloth, NeMo AutoModel, Megatron Bridge and MS-SWIFT needed checkpointing to fit](../assets/benchmarks/gemma4_sft_pareto.png)

**Mistral Small 4 119B** ran on 4× B300 in BF16 at sequence length 2,048 and batch size 1 per GPU, on Halo 1.1.0 or
earlier. Each rate is the mean of all 20 post-warmup steps of 25 total steps:

| model | framework | topology | cluster tok/s | peak GiB/GPU |
|---|---|---|---:|---:|
| Mistral Small 4 119B | Halo | DP2, EP2, ETP2 | **7,587** | **207.1** |
| Mistral Small 4 119B | Axolotl 0.18.0 | FSDP2, eager experts | 380 | 251.0 |

In this run set NeMo AutoModel and TRL (version not recorded) ran out of memory near 268 GiB, and Megatron Bridge, MS-SWIFT and Unsloth did not
support the architecture.

Halo's trace runs synthetic tokens (its run JSON records `"dataset_group": "halo_synthetic"`), so its loss and gradient-norm curves
show numerical health, not a convergence comparison. The raw 20-step traces are in
`agent-docs/assets/benchmarks/runs/`.

### Published numbers in similar setups

These numbers come from outside the comparison above, each with its setup stated. Halo's are from 1.1.0 or earlier. The
transformers number ran on H100, the rest on the same B300s as Halo. Halo's B300 MFU reference peak of 2,250 TFLOP/s is
2.3× H100's dense bf16 spec of 989.5, so read a cross-GPU row as an upper bound on the gap.

- **Qwen3-30B-A3B, bf16.** transformers' own expert-parallel path runs 3,485 tok/s/GPU at 38.6 GB on 8× H100 with
  2,048-token rows and `tp_size=8`. Halo EP2 on 8× B300 with 4,096-token rows runs 6,898, 11,343 and 14,536 at
  batch 1, 2 and 4.
- **Same hardware.** The comparisons of Gemma 4 26B-A4B with NeMo AutoModel, Axolotl, Megatron Bridge, MS-SWIFT and
  Unsloth on 2× B300, and of Mistral Small 4 119B with Axolotl on 4× B300, are [above](#full-parameter-sft-framework-comparison).
  On Laguna-S 2.1 on 4× B300 Halo runs 11,298 tok/s/GPU against Axolotl's 5,617, at 15% less memory. On LFM2.5-8B-A1B
  Halo runs 31,262 against Axolotl's 28,330 at 8,192-token rows and 35,517 against 29,520 at 16,384.

The Laguna and LFM2.5 rows are from the Halo research page (whitecircle.com/research/halo).

## GRPO against Miles

Both frameworks run GRPO on Qwen3.5-35B-A3B with GSM8K prompts, Halo at 1.3.0rc1. Each step uses 32 prompts × 8 samples, generating responses up to 1,024 tokens at temperature 1.0. One node of 8 B300s trains and a second node of 8 B300s serves SGLang rollouts. Both frameworks read the same prompts in the same order, verified token for token at every step. The metric is whole-step seconds per 1k response tokens, including rollout, training, and weight sync. It is the mean of 3 runs per framework, alternated on the same nodes, over steps 3–12 on-policy and 4–14 with rollouts overlapped, since the pipeline fills in three steps. Per-token rates account for drift in response length between runs. Lower is better.

| Per step, mean of 3 runs | Halo, on-policy | Miles v0.1.3, on-policy | Halo, overlapped | Miles v0.1.3, overlapped |
|---|---:|---:|---:|---:|
| Seconds per 1k response tokens | **0.137** (sd 0.009) | 0.176 (sd 0.005) | **0.102** (sd 0.006) | 0.111 (sd 0.001) |
| Step time, s | **14.0** | 18.6 | **10.5** | 11.8 |
| Training, s per 1k response tokens | **0.014** | 0.047 | **0.023** | 0.046 |
| Waiting on rollouts, s | 6.5 | 6.7 | 5.0 | **3.6** |
| Weight sync, s | 6.1 | 6.0 | 3.1 | 3.3 |
| Trainer node peak, GiB (nvidia-smi) | **63** | 109 | **63** | 117 |

On-policy, Halo takes 22% less time per response token. Its training phase is 3.4× shorter per token, while rollout and
weight sync are within 4%. With rollouts overlapped, Halo takes 8% less time. Its training phase is half the time per
token of Miles', but it waits longer on rollouts. Overlapped, both push weights every second step, so the sync row is
averaged over steps.

Each framework ran the best layout found for it on these nodes:

- **Halo.** The trainer uses FSDP2 with EP8 and full checkpointing. It packs rows into micro-batches of up to 12,288
  tokens (`packed_microbatch_tokens`) and takes the importance weights from the loss forward
  (`loss_forward_importance_weights`). Rollouts are generated by eight one-GPU SGLang engines with the Triton MoE
  backend, with per-server weight sync over EFA. The overlapped runs set `prefetch_depth: 1` and
  `sync_weights_every_n_steps: 2`.
- **Miles.** The trainer uses Megatron TP1 EP8 with full recompute and its fused log-prob backend. The engines use
  FlashInfer CUTLASS MoE and TRT-LLM attention. Because its image has no EFA, weight sync is a packed broadcast over
  sockets. On-policy, it uses a single SGLang engine on the 8 GPUs (TP8, EP8). Overlapped, it uses `train_async.py`
  with weight updates every second step and TIS (clip 3), running eight one-GPU engines.

How to read the table:

- This is a speed comparison only. The mean rewards over the window match (0.947 and 0.946 on-policy), and these
  runs are too short to say anything about learning quality.
- Both trainers run FA2. Miles' default attention, FA4 through Transformer Engine, fails in the first backward on
  Qwen3.5's head_dim 256 on B300.
- Phase times come from each framework's own timers. In Halo, training time is the step minus rollout and sync, so
  it includes small overheads. In Miles, it is the sum of the log-prob, data and actor-training timers.
- Prefetch shifts Halo's rounds by one step. Halo then trains each round one step after it samples that round, so its
  overlapped runs match the prompt sequence one step late.
- Miles' spread is a lower bound, as its repeats are seeded and so vary less than independent runs
  would.

## Metrics

`EfficiencyCallback` (`halo/callbacks/efficiency.py`) computes every metric below.

**Achieved TFLOPS** = `(rank_tokens × (6·N_trainable + 4·N_frozen) + attention_score_flops / tp_size) / step_time`
(PaLM/Megatron FLOP count).

The linear-projection term is `6·N` for trainable parameters, 2N forward and 4N backward, and `4·N` for frozen ones
such as a LoRA base, whose backward computes the input gradient and no weight gradient. Full fine-tuning has
`N_frozen = 0`, which leaves the usual `6·N_local`. `N` counts the parameters physically on this GPU, DTensor-aware
under TP.

`rank_tokens`, the tokens this rank computes over, is `num_input_tokens_seen / world_size`, divided by `cp_size` again
because each CP rank receives the full `input_ids` and the wrapper splits them inside the forward. It equals tok/s/GPU ×
step time only when no batch is shared, because a TP, expert-TP or pipeline group runs one batch on every member. Under
PP it counts attended tokens, padding excluded ([PP](../parallelism/pipeline-parallelism.md#measured-throughput)).

The attention-score term costs each decoder layer at `6 × keys × heads·(d_qk + d_v)` per token (QKᵀ and Attn·V,
forward + backward; `12·S·H` for standard heads). Full attention is costed at every key (the PaLM convention,
not the causal half), and bounded layers at the keys their kernel visits. `keys` is set by the layer's
`config.layer_types` entry (`halo/models/attention/layout.py`):

| `layer_types` entry | `keys` |
|---|---|
| full attention | the document length `L` |
| sliding | `min(L, sliding_window)` |
| chunked | `min(L, attention_chunk_size)` |
| GLM-5 sparse attention | the top-k plus a pooled indexer |
| DeepSeek-V4 compressed layers | `L / compress_rate` plus the local band |
| linear-attention / conv | nothing |

`L` is the length of each document. The trainer costs each batch's documents (`cu_seq_lens_q`, `position_ids` resets, or the padded row) and the callback uses that rank-local measurement in place of the config term at each step, so a packed 64k row of 1–40k-token documents is not costed as one 64k sequence. A trainer whose collator emits no `input_ids` keeps the config term (every token in a `max_seq_len` document): online and async GRPO, offline GRPO outside CP, KTO, SMPO and embedding.

As with the tokens, the measured term is divided by `tp_size` (heads are sharded) and by `cp_size` under
Ulysses CP (the wrapper splits the sequence's heads inside the forward). See
[Callbacks](../training-methods/callbacks.md#efficiencycallback) for the per-step wiring and the logged fields.

**S-MFU** (sparsity-aware utilization) is the share of the GPU's MFU reference peak a MoE step achieves. It scales the expert
FLOP term by `(top_k / num_experts) × ep_size` before dividing by `step_time × peak_gpu_flops`, so it does
not credit experts that never fired. Shared experts, router and attention parameters count at full weight.
`expert_tp_size` does not appear, since it already divides the local expert parameters.

The `ep_size` factor is not a sharding correction. A rank holds `num_experts / ep_size` experts but serves
the whole EP group's tokens, so per-rank active FLOPs/token is ep-invariant and S-MFU is comparable across EP
degrees. When `num_full_model_params` is set, the full expert bank is reconstructed as
`local_expert_params × ep_size × expert_tp_size`, so pure ETP is also counted.

If top-k is not detected, the sparsity factor stays 1.0 and the log has no S-MFU fields and no
`S-MFU: N experts, top_k=K` startup line, so check for the startup line.

Compare layouts of the same model on the same rows using tok/s/GPU. Compare achieved TFLOPS across configurations only
when they have the same parameters per rank. Going from ep2 to ep8 at b4, gpt-oss-20b loses 36% of its tok/s/GPU and 75%
of its achieved TFLOPS. Only use S-MFU when you need a share of the reference peak
([Why MoE utilization reads low](#why-moe-utilization-reads-low)).

**Cluster throughput** counts each of the `ParallelismConfig.data_parallel_size` replicas' batches once ([Stacking the dimensions](../parallelism/README.md#stacking-the-dimensions)), and **tok/s/GPU** is that over `world_size`. A TP, expert-TP or CP group and a pipeline chain share one batch, so they count it once. `ep_size` does not reduce the replica count, because EP is orthogonal to DP and each EP rank processes a different batch. MFU is different: it charges each rank every token that passes through its own parameter slice (the whole batch under TP, expert-TP and PP, `1/cp_size` of it under CP).

## GPT-OSS-20B (8× B300)

**Model**: `unsloth/gpt-oss-20b-BF16` (20.91B total, 32 experts, top_k=4, 3.61B active). Rows run FA4, Liger, grouped GEMM (the default), AdamWBF16 in bf16 and GC, at 4,096 tokens and batch 1 unless noted. Every table in this section is from Halo 1.1.0 or earlier, on 8× B300 with the Blackwell image. The gpt-oss-20b ep8 rows (EP+CP and EP+TP included) are the median of two runs from a separate run set.

### EP-only (batch scaling)

These rows are from Halo 1.1.0, with EP distributing experts and DP equal to the world size of 8. Raising the batch size fills the expert GEMMs, and the dispatch grows more slowly than the number of tokens ([where the time goes](#where-the-ep-steps-time-goes)):

| EP | batch | tok/s/GPU | TFLOPS | peak mem | step |
|----|-------|:---------:|--------|----------|------|
| 2 | 4 | 20,554 | 1,452 | 85.2 GiB | 0.80s |
| 8 | 4 | 13,239 | 366 | 48.2 GiB | 1.24s |

Rows are the grouped-GEMM path, the default. Batch 1 on Halo 1.2.0 is in [1.2.0 against 1.1.0](#120-against-110).

`fsdp_shard_ep1_experts`, the ep1 default, shards the replicated experts across the DP group. On Halo 1.1.0 it was faster and used less memory than the replicated row (`fsdp_shard_ep1_experts: false`) at both measured batches. At b1 it ran 11,236 tok/s/GPU at 60.3 GiB against 11,041 at 148.3 GiB (+1.8%, −59% memory), and at b4 23,590 at 75.8 GiB against 22,386 at 149.4 GiB (+5.4%, −49%). This is the dense-EP1 config in the [achieved-TFLOPS table](#maximizing-achieved-tflops).

The grouped path beats the per-expert loop (`use_grouped_gemm: false`) in every measured gpt-oss-20b cell, although the margin shrinks as local experts per rank fall and batch grows ([Grouped GEMM](grouped-gemm.md#grouped-vs-the-loop-path)).

> [!CAUTION]
> **No ep4 row: single-node `ep_size=4` on 8 GPUs is rejected at config time**
>
> Two 4-rank dispatch groups on one node race FSDP2's DP-wide NCCL and hang. Benchmark 8 GPUs at **ep2 or ep8**, or ep4 on exactly 4 GPUs. For a 4-way expert split across all 8, use `ep4 + etp2`. [Expert Parallelism](../parallelism/expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs) explains the mechanism and gives the full rule.

### EP+CP (long context)

CP splits sequences via Ulysses attention. The rows are ep8 + CP=8 (DP=1) with GC on:

| SeqLen | tok/s/GPU | TFLOPS | peak mem | step |
|--------|-----------|--------|----------|------|
| 16,384 | 7,149 | 249 | 24.6 GiB | 0.29s |
| 32,768 | 9,031 | 402 | 29.9 GiB | 0.45s |
| 65,536 | 8,862 | 566 | 41.9 GiB | 0.92s |

Achieved TFLOPS rises with sequence length. Going from 16k to 32k, tok/s/GPU increases 26%, and the attention-score term that the count charges per token grows with row length. Going from 32k to 64k, tok/s/GPU decreases 2%, and that term accounts for the entire rise (calculated from the table). Memory increases slowly from 16k to 64k (25–42 GiB). CP makes long context cheap in memory, at the cost of lower per-GPU throughput.

### EP+TP

TP shards attention (Q/K/V/O), so each linear computes on its local shard, between explicit collectives ([Local-shard linears](../parallelism/tensor-parallelism.md#local-shard-linears)), and EP distributes experts. EP+TP requires `ep_size` to be a multiple of `tp_size`, so that each EP group spans whole TP groups.

On one 8-GPU node, `ep8` can be combined with `tp2`, `tp4` or `tp8`, but `ep2tp8` and `ep4tp8` are rejected because `ep_size` is lower than `tp_size`. The table below is `ep8tp8`, one TP group of 8 at DP=1, so all 8 GPUs share each batch and the cluster runs 8× the tok/s/GPU.

| SeqLen | tok/s/GPU | TFLOPS | peak mem | step |
|--------|-----------|--------|----------|------|
| 4,096 | 1,277 | 226 | 32.5 GiB | 0.40s |
| 16,384 | 1,638 | 301 | 68.5 GiB | 1.25s |
| 32,768 | 1,780 | 345 | 118.7 GiB | 2.30s |

Achieved TFLOPS rises with sequence length. Step time varies only a few percent across TP widths, so tok/s/GPU falls nearly in proportion to the width, which divides the replicas. On 1.1.0 or earlier, at 4,096 tokens `ep8tp2`, `ep8tp4` and `ep8tp8` run 4,749, 2,450 and 1,277 tok/s/GPU, and at 16,384 they run 6,306, 3,246 and 1,638. `ep8tp2` at 4,096 runs 6,013 on Halo 1.2.0. Use TP for a model whose layers do not fit, not for throughput.

### Why MoE utilization reads low

The first cause is sparsity. gpt-oss-20b activates top-4 of 32 experts (3.61B active of 20.91B), so a sparse MoE cannot approach a dense model's plain MFU. Increasing EP also shrinks `N_local` faster than throughput. From ep2 to ep8, `N_local` decreases from 11.36B to 4.19B (63%), while tok/s/GPU at b1 decreases by 15%, so ep8 trades per-GPU utilization for memory. Part of the gap is also idle hardware: at ep8, ranks wait for the busiest one ([where the time goes](#where-the-ep-steps-time-goes)).

You can raise utilization by lowering EP, which keeps more parameters local, by increasing sequence
length, which increases the EP-independent attention-score term, or by increasing batch size, which fills
the expert GEMMs.

### Maximizing achieved TFLOPS

Start with a low EP to keep more parameters local, then drop GC if activations fit, then add batch and sequence. The table below shows the best config for each topology on 8× B300 with FA4 and Liger:

| model | topology | config | tok/s/GPU | TFLOPS | peak mem |
|-------|----------|--------|-----------|--------|----------|
| gpt-oss-20b | ep1 (dense FSDP, sharded experts) | b4, s4096, GC-off | **28,700** | **3,673** | 131.3 GiB |
| gpt-oss-20b | ep1 (dense FSDP, sharded experts) | b4, s4096, GC-on | 23,590 | 3,019 | 75.8 GiB |
| gpt-oss-20b | ep2 | b6, s8192 | 21,707 | 1,586 | 138.9 GiB |
| gpt-oss-20b | ep8 | b2, s16384 | 12,936 | 451 | 80.3 GiB |
| qwen3.5-35b-a3b | ep2 | b4, s4096 | 16,447 | 1,908 | 137.8 GiB |
| qwen3.5-35b-a3b | ep8 | b8, s4096 | 15,126 | 659 | 111.0 GiB |

- **Local parameters set the TFLOPS figure.** ep1 keeps all 20.91B parameters local and tops the table, against about
  11.4B at ep2, 4.2B at ep8 and 17.5B for qwen3.5-35b at ep2. It also has no dispatch group whose busiest rank it must
  wait for. Use the lowest EP that fits. The ep1 rows count every local expert as active, so their TFLOPS are nominal
  and over-read as a utilization fraction for sparse MoE. Both ep1 rows exceed the 2,464 TFLOP/s ceiling at the maximum
  clock, computed in
  [GPU Training Theory → Two more numbers called the peak](../reference/gpu-training-theory.md#two-more-numbers-called-the-peak).
- **Longer rows raise ep8's achieved TFLOPS** but not enough to close the gap to ep1 and ep2. Use ep8 if you
  need the memory savings.
- **Drop GC where activations fit.** At the same batch it is 22–32% faster on this page's gpt-oss-20b rows.
  Compare the biggest batch that fits without GC to the biggest that fits with it, because the bigger one can
  win
  ([GPU Training Theory → Gradient checkpointing](../reference/gpu-training-theory.md#gradient-checkpointing)).

Use ep1 (sharded experts) if it fits, otherwise ep2 b4 for the highest throughput. ep8 b4 balances throughput and
memory, ep8 b1 uses the least memory, and ep8+cp8 is for 32–64k context.

## Maximizing throughput with sequence length and batch

The tokens one rank processes per step, `T`, set throughput. `T` is `per_device_train_batch_size × max_length` when every row fills `max_length`, or the sum of the samples' lengths with the padding-free collator, which concatenates the batch into one row. More tokens per step spread the fixed per-step costs (kernel launches, dispatch latency, optimizer step) until memory runs out. The figures in this section are from Halo 1.1.0 or earlier, except the EP phase split. Reach a `T` of 8k or more on B300 MoE before judging throughput, since below that it still climbs fast. On gpt-oss-20b, ep8 b1 gains 12% from 4,096 to 8,192 tokens and 1% from there to 16,384, and Qwen3.5-35B-A3B is flat from 8,192 to 16,384 (11,726 to 11,618, Halo 1.1.0, SDPA). The Gin dispatch ceiling caps cross-node EP at `T ≤ 8192` ([DeepEP → EFA](../infrastructure/deepep.md#expert-parallelism-over-aws-efa)), the bottom of that range.

1. **Push `max_length` as high as data and memory allow, and pack** with `packing: true` or the padding-free
   collator. Both raise the tokens per expert, `T × top_k × ep_size / num_experts`. Use
   [Context Parallelism](../parallelism/context-parallelism.md) when a sequence won't fit one GPU.
2. **Raise `per_device_train_batch_size` until just below OOM**, with gradient checkpointing off while the batch
   fits, which is 22–32% faster at the same batch on this page's gpt-oss-20b rows. Then run the largest batch
   that fits with checkpointing on, and keep the faster of the two.
3. **Grow the global batch with `gradient_accumulation_steps`**, not with more parallelism, at almost no memory cost.
4. **Keep DP large.** EP is orthogonal to DP, so reach for TP or CP only when a model or sequence won't fit.
5. **Measure.** Set `enable_efficiency_metrics: true` to log tokens/s/GPU per step, and
   `report_mfu_diagnostics: true` to also log achieved TFLOPS and S-MFU. Sweep sequence length and batch size until
   throughput plateaus.

### Where the EP step's time goes

`benchmark_sft_ep.py --comm_profile` times the dispatch, expert compute and combine of each EP layer on CUDA events on
every rank, past the warm-up steps, over the forward and the checkpoint recompute. The percentages are shares of those
three phases, not of the step, because the backward's GEMMs and wire sit outside them. Each is the mean over ranks on 8×
B300 with GC on and uniform token ids, on a 1.2.0 development build:

| Shape | Dispatch | Expert compute | Combine, wait included |
|---|---:|---:|---:|
| gpt-oss-20b ep8 b1 s4096 | 13.3% | 47.2% | 39.4% |
| gpt-oss-20b ep8 b4 s4096 | 9.0% | 45.6% | 45.4% |
| gpt-oss-20b ep8 b1 s16384 | 9.0% | 45.6% | 45.4% |
| gpt-oss-20b ep2 b1 s4096 | 12.2% | 71.8% | 15.9% |
| Qwen3.5-35B-A3B ep2 b4 s4096 | 12.2% | 74.3% | 13.4% |

![Shares of dispatch, expert compute and combine in the EP spans: at ep8 combine with its wait takes 39–45% and expert compute 46–47%, and at ep2 combine takes 13–16% and expert compute 72–74%](../assets/benchmarks/ep_phase_split.png)

Dispatch is the smallest phase. At ep8 it averages 0.35 ms per layer call at 4,096 tokens per rank and 0.80 ms at
16,384, and both ep2 rows are at about 0.2 ms. A dispatch on the wire costs about twice that (calculated), since the
recompute's call replays the cached result.

At ep8, a rank's combine is mostly waiting for the rank with the most rows. On uniform ids that rank has about 2.4×
the mean, and the mean rank waits 27–39% of the ep8 b4 step, depending on what scales with rows (both calculated from
span timings). The factor is lower on real text, where CPU routing gives 1.99 on gpt-oss-20b and 1.40–1.72 on
Qwen3-30B-A3B. A timing-only row that forces even routing at ep8 b4 ran at 1.83× the rate (24,515 against 13,399
tok/s/GPU), but it changes the model, so it only shows how large the wait is. Halo ships `moe_balancing` to reduce
that skew. How much it lowers the factor on real text is not measured here.

Raising batch or sequence length fills the expert GEMMs, and at ep8 dispatch grows 2.3× for 4× the tokens. Throughput
plateaus around b4, and b8 only adds memory. At b1 on Halo 1.2.0, ep8 runs 17% slower than ep1, at 11,896 vs 14,304
tok/s/GPU, and uses 2.3× less memory (26.5 vs 61.8 GiB).

**Feature A/B at the optimal point (ep8 b4 s4096):**

| feature | tok/s/GPU | vs bf16 | note |
|---|---|---|---|
| bf16 + FA4 + grouped + GC | 13,239 | 1.00× | production recipe |
| **GC off** | **17,018** | **1.29×** | when the batch fits (88.9 GiB here) |
| grouped GEMM off (loop) | 9,869 | 0.75× | grouped wins at ep8-b4 |
| flex attention | 1,784 | 0.13× | FA4 ~7.4× faster; flex runs the unfused math path |

SDPA can only run GptOss with the sinks reset (the neutralized column contributes 0) and raises with
live sinks, so use FA4 ([Flash Attention](flash-attention.md#model-specific-handling)).

The roofline ridge, about 210 FLOP/byte on one B300, puts the crossover at about 244 rows per expert for K=N=2880 ([GPU Training Theory → The arithmetic intensity of a GEMM](../reference/gpu-training-theory.md#the-arithmetic-intensity-of-a-gemm)). This point runs 16384 rows per expert, so its expert GEMM is compute-bound. Expert GEMMs at the busiest rank account for 46–48% of this step (calculated from 1.2.0 span timings).

`CUDA_DEVICE_MAX_CONNECTIONS=1` is baked into the image and is the setting EP is validated with. It costs no
throughput: ep8 b1 runs +1.5% against `8` ([DeepEP](../infrastructure/deepep.md#environment-variables)).

**EP throughput vs sequence length (ep8, b1, liger + FA4):**

| seq | GC-on tok/s/GPU | GC-on mem | GC-off tok/s/GPU | GC-off mem |
|---|---|---|---|---|
| 4,096 | 10,905 | 25 GiB | 13,885 | 35 GiB |
| 8,192 | 12,239 | 33 GiB | 15,787 | 53 GiB |
| 16,384 | 12,382 | 49 GiB | 16,335 | 96 GiB |
| 32,768 | 11,414 | 81 GiB | 14,248 | 159 GiB |
| 49,152 | 10,905 | 108 GiB | — | — |
| 65,536 | 8,359 † | 138 GiB | — | — |

† The 65,536-token GC-on row uses `ep_buffer_backend=legacy`, because elastic ep8 multi-step training deadlocks from about 64k tokens per rank ([DeepEP → Transport backend](../infrastructure/deepep.md#transport-backend)). 49,152 tokens can be trained with either transport. GC-off is not run past 32k.

GC-off is 25–32% faster at 1.4–2.0× the memory. On the default elastic transport it fits up to 32k (159 GiB), and with
`ep_buffer_backend: legacy` it runs 32k at 11,438 tok/s/GPU. Use GC-off for the highest throughput up to 32k and GC-on
for long context. ep8 GC-on reaches 64k (138 GiB) without context parallelism, though its rate falls past 16k as the
per-rank sequence grows. [Halo vs stock TRL](halo-vs-stock-trl.md#gradient-checkpointing-on-vs-off) has the stock TRL
figures.

## Qwen3.5-35B-A3B MoE (8× B300)

**Model**: `Qwen/Qwen3.5-35B-A3B` (35B total, 256 experts, top_k=8, about 3B active). Rows use Liger, grouped GEMM, AdamWBF16 in bf16 and GC. Both tables ran on Halo 1.1.0 on 8× B300 and the Blackwell image, with SDPA, the default for this family in that release. Halo 1.2.0 trains it on FA4 ([1.2.0 against 1.1.0](#120-against-110), [Flash Attention](flash-attention.md#model-specific-handling)).

### EP scaling (seq 4096)

| EP | batch | tok/s/GPU | TFLOPS | peak mem | step |
|----|-------|-----------|--------|----------|------|
| 2 | 1 | 6,692 | 776 | 130.0 GiB | 0.61s |
| 2 | 4 | **16,447** | 1,908 | 137.8 GiB | 1.00s |
| 8 | 4 | 14,275 | 622 | 72.1 GiB | 1.15s |

ep2 keeps about 17.5B parameters local and gets 1,908 TFLOPS at batch 4. That counts every local expert as active, so it is only comparable to other configurations with the same parameters per rank ([Metrics](#metrics)). ep8 trades achieved TFLOPS for memory, 72.1 GiB at batch 4 against 137.8 GiB for ep2. On 1.2.0 with FA4 at batch 1, ep8 gets 8,974 tok/s/GPU at 41.6 GiB.

Batch size is the main lever: ep2 runs 2.5× faster at b4 than at b1. ep2 b1 has 256 rows per expert, below its experts' computed crossovers of 301 rows for the fused gate-up GEMM and 427 for the down GEMM ([GPU Training Theory → When low precision speeds training up](../reference/gpu-training-theory.md#when-low-precision-speeds-training-up)), and b4 has 1,024.

At ep2 batch 4 on 1.2.0, expert compute accounts for 74.3% of the EP phases ([split](#where-the-ep-steps-time-goes)). With 8,192-token rows, b4 runs 17,446 tok/s/GPU.

These runs rely on two kernels: [grouped GEMM](grouped-gemm.md#grouped-vs-the-loop-path), with 128 local experts per rank, and [Liger](liger-kernels.md), whose RMSNorm and cross-entropy add 6.6% throughput and save 15 GiB.

### Recipes and real text

These runs used Halo 1.2.0 at ep8 over real conversations, with FA2 as the recipes set it, GC on and a warm Triton cache, one run per row.

- **The packed recipe** (`qwen3.5-35b-a3b-ultrachat-ep.yaml`, 33,000 tokens per row, gradient accumulation 8, 20 steps) runs Qwen3.5-35B-A3B at 17,225 tok/s/GPU, 15.14 s/step and 155.5 GiB peak. Qwen3.6-35B on the same shape, under its own render, runs at 17,096, 15.21 s/step and 155.5 GiB.
- **With one conversation per row**, Qwen3.6-35B runs at 11,977 tok/s/GPU at 16,384 tokens (96.2 GiB), 10,643 at 32,768 (136.3 GiB) and 8,113 at 65,536 (217.2 GiB, 259.5 GiB reserved, about 63,200 tokens per row).
- **Packed to 32,768 tokens**, it reads 16,344, 1.54× the unpacked rate at that length.

### EP throughput vs sequence length (ep8, b1, GC on)

| seq | tok/s/GPU | peak mem | Halo |
|-----|-----------|----------|------|
| 4,096 | 8,974 | 41.6 GiB | 1.2.0, FA4 |
| 8,192 | 11,726 | 51.8 GiB | 1.1.0, SDPA |
| 16,384 | 14,275 | 75.0 GiB | 1.2.0, FA4 |

Longer sequences raise throughput at modest memory growth. Use ep8 for long context and low memory, and ep2 at batch 4 for throughput.

## Single-GPU dense (1× B300)

The models are `Qwen/Qwen3-4B-Instruct-2507` (4.02B, hidden 2560) and `Qwen/Qwen3-8B` (8.2B, hidden 4096), both dense with 36 layers. Every cell uses Liger, AdamWBF16 in bf16 and FA4 (`--attn_implementation flash_attention_4`). The FA4, FA2, SDPA and flex comparison is in [Flash Attention](flash-attention.md#fa4-vs-fa2-vs-sdpa-on-blackwell). Each cell is tok/s/GPU on the same B300, the mean of two runs that agree within 0.9%, on the Blackwell image and Halo 1.1.0 or earlier.

| Model | best no-GC (b16×s2048) | s4096 b1 GC | s32768 b1 GC | b4 no-GC memory |
|---|---:|---:|---:|---|
| Qwen3-4B | **41,022** · 181 GiB | 23,614 | 17,504 | 102 GiB @ s4096 · 181 GiB @ s8192 |
| Qwen3-8B | **25,569** · 235 GiB | 16,637 | 13,399 | 140 GiB @ s4096 · 235 GiB @ s8192 |

Batch size is the main lever, so raise it with GC off as long as it fits. At a fixed 32k tokens per step, shorter rows run faster because attention cost grows with row length. Qwen3-4B runs 41,022 at b16×s2048, 38,936 at b8×s4096 and 34,775 at b4×s8192. At batch 1 a short sequence is overhead-bound. b8 no-GC OOMs at s8192 on both models, so 16k and longer are batch-1 GC-on. The 8B runs at roughly ⅔ the 4B's tok/s since it does more FLOPs per token, but it keeps the tensor cores busier on short rows, at 60% against 51% MFU at b16×s2048 and equal at s32768.

## GPT-OSS-120B notes

**Model**: `unsloth/gpt-oss-120b-BF16` (117B total, 128 experts, top_k=4) fits on B300 (288 GB) with EP=8 and GC, and was last run on code before 1.2.0. By calculation, its 16.47B local parameters take about 99 GB for the model and AdamWBF16 state, plus about 33 GB of bf16 gradients and the activations, so it fits at 8K sequence length. It does not fit a 141 GB H200 at this config. EP+TP reduces the local parameters further by sharding attention across the TP group, and multi-node raises aggregate memory.

## Allocator: expandable segments

This table compares `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` with PyTorch's default caching allocator on B300, on Halo 1.1.0 or earlier. The memory numbers are peak **reserved** memory (what the allocator holds, fragmentation included), not the allocated peak reported in the tables above.

| Run | Peak reserved, default → expandable | Throughput |
|---|---|---|
| Dense packed SFT (Qwen3-8B) | 41.3 → 35.4 GB | unchanged |
| DPO | 61.6 → 52.7 GB | unchanged |
| SMPO | 41.1 → 35.8 GB | unchanged |
| EP8 | 1–6 GB lower | ~1.5% lower |

The dense runs use 13–14% less memory with this set, so the dense SFT, DPO and SMPO examples launch with it. Under EP the saving is small and costs throughput, so the EP examples do not set it, and an EP run sets it only to fit. See [Configuration Reference → Environment variables](../reference/configuration-reference.md#environment-variables) for how to set it.

## NUMA binding

On a multi-socket host, launch with `torchrun --numa-binding node` (or `halo launch <method> <config> -n 8 --numa-binding node`). torchrun then runs each local rank on the CPUs of the NUMA node that holds `cuda:<local_rank>`, which it reads from the host topology (the GPU's PCI `numa_node` in sysfs), so the flag needs no per-host mapping. torchrun intersects that set with the CPUs the process may use (a container `--cpuset-cpus`) and fails the launch when nothing is left.

With binding, TP2 Qwen3-8B at s4096 gains 3.4% tok/s/GPU over an unbound launch, with disjoint run ranges and a narrower spread. Qwen3.5-35B-A3B EP8 at s4096 gains 1.4% (disjoint) and CP2 0.8%, inside the spread. This is from two runs per arm on 8× B300 with two NUMA nodes, on a 1.2.0 development build. Step-1 loss is bitwise equal and peak memory is unchanged. The gain shows up on overhead-bound rows such as TP and small-batch EP, while GPU-bound rows such as Qwen3.5-35B-A3B and Qwen3.6-35B-A3B EP8 at 16k stay within ±0.1%.

Only `torchrun` takes the flag. `halo launch --numa-binding <mode>` takes torchrun's modes and puts the flag on its `torchrun` line, before the script. It refuses the flag with `--accelerate` or a single process, because `accelerate launch` and `python` have no NUMA binding. `HALO_DATASET_NUM_PROC`'s default counts each rank's bound CPUs.

## Using EfficiencyCallback

Set `enable_efficiency_metrics: true` in any YAML. Every standard training script builds the callback through `build_run_callbacks`, which derives EP, TP and CP sizes from `ParallelismConfig` and sets `include_num_input_tokens_seen="all"`. It is off by default because it reports misleading utilization for multi-sequence trainers (DPO, SMPO, reward, distillation) ([Performance & Balancing Flags](../reference/configuration-reference.md#performance--balancing-flags)).

If you are writing a benchmark script outside `build_run_callbacks`, construct `EfficiencyCallback` (`halo/callbacks/efficiency.py`) directly with the run's `ParallelismConfig` and `num_full_model_params` (the expert count and top-k come from the model config). Then read `callback.tps.avg_tokens_per_second`, `callback.mfu.avg_tflops_per_sec` and `callback.memory.peak_allocated_gb`.

## Running benchmarks

```bash
# EP-only (ep2 or ep8 on 8 GPUs — ep4 multi-group races)
torchrun --nproc_per_node=8 \
    tests/gpu/profiling/benchmark_sft_ep.py \
    --model gpt-oss-20b --ep 2 --seq 4096 --steps 10 --warmup 3
# add --no_grouped_gemm to A/B the loop; --no_gc to drop gradient checkpointing

# EP+CP (long context)
torchrun --nproc_per_node=8 \
    tests/gpu/profiling/benchmark_sft_ep.py \
    --model gpt-oss-20b --ep 8 --cp 8 --seq 32768 --steps 10 --warmup 3

# EP+TP (ep8 with tp2/tp4/tp8 on 8 GPUs; ep must be a multiple of tp, and ep4 on 8 GPUs is rejected)
torchrun --nproc_per_node=8 \
    tests/gpu/profiling/benchmark_sft_ep.py \
    --model gpt-oss-20b --ep 8 --tp 8 --seq 16384 --steps 10 --warmup 3

# Single-GPU dense (defaults: seq 8192, FA4, bs=1, GC on; --model defaults to gpt-oss-20b)
torchrun --nproc_per_node=1 \
    tests/gpu/profiling/benchmark_sft_dense.py \
    --model qwen3-4b --attn_implementation flash_attention_4 \
    --no_grad_checkpoint --batch_size 2
```

`tests/gpu/profiling/run_baseline_benchmarks.sh` runs the rows `make bench` holds to `tests/baselines/bench/` ([Golden performance baselines](../contributing/README.md#golden-performance-baselines)). Any other layout or length is a flag of the same scripts, and a sweep is a loop over them:

```bash
for seq in 4096 8192 16384; do torchrun --nproc_per_node=8 tests/gpu/profiling/benchmark_smpo_ep.py --ep 8 --cp 2 --seq $seq; done
```

To compare a change with a base commit on a real model, with checks that the same rows train to the same losses, use the [reference benchmarks](reference-benchmarks.md).
