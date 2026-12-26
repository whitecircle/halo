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

The digest order replaces the dataset's row order, in both splits. The trainer still shuffles packed rows every epoch.

These numbers are from Halo 1.2.0. The gain is the fraction of tokens that are in shared prefixes. A synthetic dataset where half the rows share a document of about 6k tokens packed into about 1.7× fewer rows at 64k tokens per row (116 to 69 on gpt-oss-20b, 130 to 77 on Qwen3.5-35B-A3B). A tree step costs the same as a flat step where sliding-window layers dominate (gpt-oss-20b at EP8 on FA4, 4.45 s against 4.48 s). Qwen3.5-35B-A3B on FA2 (`gather`) costs 1.41× per step (4.85 s against 3.45 s), which still gives about 1.2× more examples per second. Peak memory is unchanged (1.00×) in both cases. Building the trees adds dataset maps on top of tokenization.

## Attention

The collator (`halo/data/collators/tree_packing.py`) concatenates the packed rows in the batch. It then
recovers every tree from two per-token columns, which hold the position of the token along its own path and
the depth of its node. Finally, it writes the index tensors that each layer needs under the `tree_attention`
batch key (`halo/models/attention/tree_plan.py`).

`halo/models/attention/tree.py` installs the readers on the family's own modeling module, and nothing else in
the model changes. If there is no branch in the batch, a flash softmax layer runs the stock packed path.

- **Sliding-window layers** gather the last `sliding_window - 1` prefix tokens for each tree node and put them
  ahead of the node's own. FlashAttention aligns the causal mask to the bottom right when a sequence has more
  keys than queries, so each token attends to the gathered prefix and then to its own node causally.
- **Full layers, `split`** (default): the stock packed call is run over all the nodes, and then one
  rectangular call is run for each parent. That way, its children can attend to the prefix. The two partial
  softmaxes are merged using their log-sum-exps. No keys are copied per branch, and tokens that are not in any
  branch are bit-identical to flat packing. This form requires `flash_attention_4`, the only backend that
  returns the log-sum-exp with a gradient.
- **Full layers, `gather`**: each node gets its own key sequence, with the whole prefix ahead of it. This form
  also runs on FA2. The number of gathered keys grows with fan-out × prefix length. To bound the GQA backward,
  which expands key and value gradients to every query head, a layer whose row gathers more than 2^19 keys
  (`GATHER_KEYS_PER_CALL` in `halo/models/attention/tree_plan.py`) attends in several calls of whole nodes.
- **GatedDeltaNet and KDA layers** (Qwen3.5/3.6, GLM-5 Next): in the causal convolution, each node runs
  behind the last `linear_conv_kernel_dim - 1` tokens of its path. The delta-rule recurrence is computed
  one tree depth at a time, and a node starts from the final state of its parent. The scan inputs are
  permuted into depth order once, and each depth works on a view of them, so the backward is one inverse
  permutation per input. A gather would instead produce a zero-filled, scattered gradient for each
  depth. The varlen bounds of each depth are available as host integers in the plan. They are passed to
  fla as `cu_seqlens_cpu`, so that it can build its chunk indices without a host sync per depth and
  layer.
- **DeepSeek sparse attention layers** (GLM-5 Next) are never handled at the attention interface. Their
  own forward (`halo/models/attention/tree_sparse.py`) reads the plan:
  - **Pools.** The indexer pools `index_kpool` tokens along the path of each token, so a pool is a token
    and its predecessors on that path. If a pool straddles a branch point, there is one pool for each
    branch.
  - **Selection.** A query can select the pools that have their last token before it on its path, and the
    incomplete pool that it is in. Because the indexer takes no gradient, the scores are computed for a
    chunk of queries at a time, whereas the stock form holds `[T, heads, T / index_kpool]` fp32 scores. If
    there is a tie at the cutoff between two pools, the one that is earlier on the path is selected.
  - **Attention.** The attention works on the MLA latent. The key projection is folded into the query and
    the value projection is applied afterwards, so the only latent rows a query reads are the ones it
    selects. Under autocast, the folded query and the latent are read in the autocast dtype, but the scores
    are kept in fp32, outside autocast. The fold uses the weight of `kv_b_proj`, and no dropout is applied.
    For this reason, an adapter on `kv_b_proj`, a quantized load and a training-time `attention_dropout` are
    refused before the model is loaded. The check looks at the config (including its `quantization_config`),
    at the `load_in_4bit`/`load_in_8bit` of the run, and at whether `lora_target_modules` is `all-linear` or
    names `kv_b_proj` (or `self_attn.kv_b_proj`). A regex target is caught later, when the first tree batch
    re-checks the loaded layers.
  - **Plain documents.** Every batch also carries the plan's `sparse` part (per token: path
    predecessor, subtree end, path position, tree start), so these layers keep plain documents in
    one packed row apart as well.

The default for `tree_full_attention` is `split` if the model's backend can run it. Everywhere else it is
`gather`, which means on `flash_attention_2` and on FA4's head_dim-256 kernel, which takes no log-sum-exp
gradient.

Qwen3.5/3.6 uses `gather`, because on Blackwell its packed-row default is `flash_attention_2`, and an unset
`attn_implementation` resolves to it ([Qwen3.5](../models/qwen3_5.md#configs)). The images ship the `fla` and
`causal_conv1d` kernels that its GatedDeltaNet layers need. On Hopper, set `flash_attention_2` explicitly,
because auto-selection picks FA3 and tree packing refuses that.

The backend that the loader resolves for the config, dtype and GPU is checked before any weights are loaded,
and the loaded model is checked again. GLM-5 Next does not need any of these backends. It refuses
`tree_full_attention`, since neither of its layer types reaches the attention interface under a plan. Like
Qwen3.5/3.6, it needs the `fla` and `causal_conv1d` kernels, in its case for the KDA layers.

The `split` form and the state-passing recurrence add kernel variants to the
[warm-up](flash-attention.md), and every rank of a multi-rank run compiles them at startup.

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

`tests/gpu/data/test_tree_packing_e2e.py` trains Qwen3-0.6B both ways, flat and tree, with
`scripts/training/sft.py` under FSDP2 on two ranks, one whole epoch per step. It checks that the per-step loss
and gradient norm of the tree run match those of the flat run.

## What differs from flat packing

- **Steps per epoch.** There are more examples in a packed row, so an epoch has fewer optimizer steps,
  with more trained tokens in each. The learning-rate schedule spans fewer steps as well.
- **Counters.** A stored token counts once in `num_input_tokens_seen` and in tokens/s. Measured in
  stored tokens/s, throughput is the same as for flat packing, and examples/s is higher by the sharing
  factor. The MFU attention term charges a node for its own tokens at its path's length, so it charges
  a shared prefix once.
- **`eval_loss`.** The loss of an eval step is token-weighted over the rows in that step, and then the
  steps are averaged. The result depends on which rows share a step, so on a small eval split a tree
  run and a flat run of one model report different numbers, even though every example has the same
  loss.
- **Router balancing.** In `bias_update`, a token counts once for each example it belongs to, and that
  is the load flat packing sees. The `aux_loss` term works on stored tokens, so in that regularizer a
  shared token counts once and not once per example. This does not affect the language-model loss.
  Stored tokens are also what the MoE load metrics (`enable_moe_metrics`) count.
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
