# Tree Packing

Tree packing stores a prefix that several rows share once. Rows that start identically, for example with
the same instructions and document followed by different questions and answers, become branches of one tree
inside a packed row. A branch attends to the shared prefix and to itself, never to a sibling, so each
example gets the same logits, language-model loss and gradients it would get packed flat, but with fewer
tokens.

![Three rows that share a prefix, packed flat with the prefix repeated per row and packed as a tree with the prefix once and one branch per row, each branch continuing the prefix's positions; in the tree row a token attends the prefix and its own branch, never a sibling](../assets/diagrams/tree_packing_layout.png)

Tree packing runs in SFT only (`scripts/training/sft.py`), on raw (not pre-processed) text datasets. It
supports GPT-OSS, Qwen3 and Qwen3.5/3.6 (dense and MoE) on `flash_attention_4` or `flash_attention_2`, and
GLM-5 Next on its SDPA backend.

```yaml
packing: true
tree_packing: true
tree_share_markers:
- "\nQuestions:\n"
tree_share_requires: "\nDocument:\n"
```

`tree_share_markers` is required. Rows whose message before the final turn is identical up to and including one of
its strings are examined together. With `tree_share_requires`, a row is shared only if the option's text occurs
before the marker, so a row that puts the long part after the marker is left alone instead of sharing a short
header. See [SFTScriptArguments](../reference/configuration-reference.md#sftscriptarguments) for the type and
default of every `tree_*` option.

## What is shared

The markers only decide which rows are examined together. Each split is ordered by a digest of the text up to
the marker, so rows over one document end up adjacent. Every row is then rendered and tokenized whole, exactly
as the flat path does, and a run of adjacent rows shares what their token sequences have in common. Nothing is
assumed from the text, so if a row tokenizes differently one token into the "shared" text, it shares one token
fewer.

- Sharing stops one token before the first trained token of a row, so the token the completion is
  predicted from is in the branch with it. Two rows with the same prompt and different answers share
  everything but the last token of the prompt.
- Rows may share at several depths, for example the document and then the start of what follows it.
- If a group is longer than `max_length`, it is split into multiple trees, each repeating the
  prefix. A row that is itself longer than `max_length` is dropped, as on the flat path.
- A row with no marker, or with the marker more than once, shares only with an exact duplicate.
- A shared span under 16 tokens is repeated per row, not split off.

The digest order replaces the dataset's row order, in both splits. The trainer still shuffles packed
rows every epoch.

These figures are from Halo 1.2.0. The gain is the share of tokens that sit in shared prefixes. A synthetic corpus where half the rows share a document of about 6k tokens packed into about 1.7× fewer rows at 64k tokens per row (116 to 69 on gpt-oss-20b, 130 to 77 on Qwen3.5-35B-A3B). A tree step costs the same as a flat step where sliding-window layers dominate (gpt-oss-20b at EP8 on FA4, 4.45 s against 4.48 s). Qwen3.5-35B-A3B on FA2 (`gather`) costs 1.41× per step (4.85 s against 3.45 s), which still gives about 1.2× more examples per second. Peak memory is unchanged (1.00×) on both. Building the trees adds dataset maps on top of tokenization.

## Attention

The collator (`halo/data/collators/tree_packing.py`) concatenates the packed rows in the batch, recovers
every tree from two per-token columns (position along the token's own path, depth of its node) and writes the
index tensors each layer needs under the `tree_attention` batch key (`halo/models/attention/tree_plan.py`).
`halo/models/attention/tree.py` installs the readers on the family's own modeling module, and nothing else in
the model changes. A flash softmax layer runs the stock packed path when the batch has no branch.

- **Sliding-window layers** gather, per tree node, the last `sliding_window - 1` prefix tokens ahead
  of the node's own. FlashAttention aligns the causal mask bottom-right when a sequence has more
  keys than queries, so each token attends to the gathered prefix and then to its own node causally.
- **Full layers, `split`** (default): the stock packed call runs over every node, and one
  rectangular pass per parent lets its children attend to the prefix. The two partial softmaxes are
  merged through their log-sum-exps. No key is copied per branch, and tokens outside any branch are
  bit-identical to flat packing. This form requires `flash_attention_4`, the only backend that
  returns the log-sum-exp with a gradient.
- **Full layers, `gather`**: each node gets one key sequence with the whole prefix ahead of it. This form also
  runs on FA2. The gathered keys grow with fan-out × prefix length, so a layer whose row gathers more than 2^19
  keys (`GATHER_KEYS_PER_CALL` in `halo/models/attention/tree_plan.py`) attends in several calls of whole nodes.
  This bounds the GQA backward, which expands key and value gradients to every query head.
- **GatedDeltaNet and KDA layers** (Qwen3.5/3.6, GLM-5 Next): the causal convolution runs each node
  behind the last `linear_conv_kernel_dim - 1` tokens of its path, and the delta-rule recurrence runs
  one tree depth at a time, with each node starting from its parent's final state. The scan inputs are
  permuted into depth order once, and every depth reads a view of them, so the backward is one inverse
  permutation per input instead of a gather's zero-filled, scattered gradient per depth. The plan also
  carries each depth's varlen bounds as host integers, which reach fla as `cu_seqlens_cpu`, so
  building its chunk indices costs no host sync per depth and layer.
- **DeepSeek sparse attention layers** (GLM-5 Next) read the plan in their own forward
  (`halo/models/attention/tree_sparse.py`), never at the attention interface:
  - **Pools.** The indexer's pools of `index_kpool` tokens run along each token's own path, so a pool is
    a token and its predecessors on that path. A pool that straddles a branch point becomes one pool per
    branch.
  - **Selection.** A query's candidates are the pools whose last token comes before it on its path, plus the
    incomplete pool it is in. The indexer takes no gradient, so it is scored a chunk of queries at a time,
    where the stock form holds `[T, heads, T / index_kpool]` fp32 scores. A tie at the cut goes to the
    earlier pool on the path.
  - **Attention.** It runs on the MLA latent, with the key projection folded into the query and the value
    projection applied after, so a query reads only the latent rows it selects. Under autocast, it reads
    the folded query and the latent in the autocast dtype and keeps its fp32 scores outside autocast. The
    fold reads `kv_b_proj`'s weight and applies no dropout, so an adapter on `kv_b_proj`, a quantized
    load and a training-time `attention_dropout` are refused before the model loads. The check reads the
    config (including its `quantization_config`), the run's `load_in_4bit`/`load_in_8bit`, and whether
    `lora_target_modules` names `kv_b_proj` (or `self_attn.kv_b_proj`) or is `all-linear`. The first tree
    batch then checks the loaded layers again, which catches a regex target.
  - **Plain documents.** The plan's `sparse` part (per token: path predecessor, subtree end, path
    position, tree start) comes with every batch, so plain documents in one packed row stay apart in
    these layers too.

`tree_full_attention` defaults to `split` where the model's backend runs it and to `gather` elsewhere, which means on
`flash_attention_2` and on FA4's head_dim-256 kernel, which takes no log-sum-exp gradient. Qwen3.5/3.6 takes
`gather`, because on Blackwell an unset `attn_implementation` resolves to `flash_attention_2`, its packed-row default
([Qwen3.5](../models/qwen3_5.md#configs)). Its GatedDeltaNet layers need the `fla` and `causal_conv1d` kernels the
images ship. On Hopper, pin `flash_attention_2`, because auto-selection picks FA3, which tree packing refuses.

The backend is checked before any weight loads, against the one the loader resolves for the config, dtype and GPU, and
again on the loaded model. GLM-5 Next does not have to run on any of these backends, and it refuses
`tree_full_attention`, because under a plan neither of its layer types reaches the attention interface. Its KDA layers
need the same `fla` and `causal_conv1d` kernels.

The `split` form and the state-passing recurrence add kernel variants to the
[warm-up](flash-attention.md), compiled on every rank at startup of a multi-rank run.

## Equivalence

Each example of a tree row is compared against the same example run alone. In fp32 with eager
attention, the per-example loss agrees to about 1e-5 and the argmax at every trained position matches.
In bf16, the difference is at the level of the backend's own noise. The yardstick column runs the
unpacked examples through eager attention instead of the flash kernel.

| Model | Backend, form | Same argmax at trained positions | Yardstick |
|---|---|---|---|
| Qwen3-30B-A3B | FA4, `gather` | 100% (bit-identical) | 99.4% |
| Qwen3-30B-A3B | FA4, `split` | 99.5% | 99.4% |
| Qwen3.5-35B-A3B | FA2, `gather` | 98.1% | 98.5% |

Gradients are compared in fp32, because in bf16 two attention backends already disagree on input-embedding
gradients by more than a defect would move them. With the whole model in fp32, Triton dots in IEEE
precision (`TRITON_F32_DEFAULT=ieee`, `FLA_TRIL_PRECISION=ieee`) and an exact torch varlen kernel
standing in for flash attention, the examples of real trees agree with their runs alone in loss and in
every argmax, and their input-embedding gradients agree to rounding. Detaching the delta-rule state passed
between depths moves the shared tokens' gradients by orders of magnitude more.

The remaining difference is fp32 rounding between equivalent kernels, not the tree. Running each example alone
through the tree path, with no cut and no sharing, moves its gradients just as much, and cutting a path into nodes
and sharing a prefix each add a few percent of that. Against a float64 recurrence, fla's delta rule cut in two
with the state handed over, and the causal convolution split at a `seq_idx` boundary, are as exact as one call.

A gather split into several calls gives the one-call forward bit for bit in fp32. Two bf16 forwards of
the same row already differ, so chunked and one-call bf16 runs agree only to that level.

A tree row read as one causal sequence agrees at 69% on Qwen3.5-35B-A3B, but no run reads one that way.
That's because a truncated, split or reordered tree row raises at collation, and a model whose layers
would not read the `tree_attention` key is refused at startup.

`tests/cpu/data/test_tree_rows.py` checks the data path (tree and flat packing of one dataset yield the same
examples and labels). `tests/cpu/models/test_tree_attention_oracle.py` and
`tests/gpu/kernels/test_fa4_tree_attention.py` check the forward and gradients of every admitted flash family.
`tests/cpu/models/test_tree_sparse_attention.py` checks GLM-5 Next's: every example of a tree row against its run
alone, the selection against the stock indexer on every path, and the latent attention against the dense masked
softmax. `tests/gpu/kernels/test_tree_sparse_attention.py` checks its CUDA kernels. Both CPU suites also train a
tree row of every admitted family under gradient checkpointing, reentrant and not, and check it against the logits
and gradients of the run without it.

`tests/gpu/data/test_tree_packing_e2e.py` trains Qwen3-0.6B both ways through `scripts/training/sft.py` under FSDP2
on two ranks, one whole epoch per step, and checks that the tree run's per-step loss and gradient norm match the
flat run's.

## What differs from flat packing

- **Steps per epoch.** A packed row holds more examples, so an epoch has fewer optimizer steps, each
  step has more trained tokens, and the learning-rate schedule spans fewer steps.
- **Counters.** `num_input_tokens_seen` and tokens/s count each stored token once. Throughput in
  stored tokens/s is the same as for flat packing, and examples/s is higher by the sharing factor. The
  MFU attention term charges each node its own tokens at its path's length, so a shared prefix is
  charged once.
- **`eval_loss`.** Each eval step's loss is token-weighted over that step's rows and the steps are
  averaged, so the value depends on which rows share a step. A tree run and a flat run of one model
  will report different numbers on a small eval split, even though the loss on every example is the
  same.
- **Router balancing.** `bias_update` counts a token once per example it belongs to, which is the load
  flat packing sees. The `aux_loss` term is computed over stored tokens, so a shared token counts once
  in that regularizer rather than once per example. The language-model loss is unaffected. The MoE
  load metrics (`enable_moe_metrics`) also count stored tokens.
- **Disk.** The token caches hold four columns, about 10 bytes per token against flat packing's 5.

## Limits

`tree_packing` raises unless you set `packing: true` with `packing_strategy: bfd` (the other strategies cut a
row below a tree), leave `eval_packing` on and turn on `train_on_completions_only`. It is refused under context,
tensor and pipeline parallelism, with `torch_compile`, with `train_sinks`, on a pre-processed dataset and on the
VLM path. The other `tree_*` options raise when set without it. Expert parallelism and FSDP2 data parallelism
never slice a row, so they admit tree rows, as do pure ETP and EP+ETP. Qwen3.5-35B-A3B ran 5 steps of tree rows
at `ep8` on FA2 (`gather`).

Families are admitted one by one (`TREE_FAMILIES` in `halo/models/attention/tree.py`), each by passing
the per-example oracle test, and every other family is refused before the model loads. Backends are admitted
the same way, by the GPU kernel test, and `flash_attention_3` is refused. GLM-5 Next also refuses an
adapter on `kv_b_proj`, a quantized load and a training-time `attention_dropout`, before the model loads (see
[Attention](#attention)).
