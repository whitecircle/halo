# Inkling 2

Thinking Machines' `Inkling2ForConditionalGeneration` is a multimodal MoE, released as `thinkingmachines/Inkling-2-Small` with NVFP4 experts and as `-MXFP8` with MXFP8 experts. Its text tower routes each of its 48 layers to 384 experts with top-8 selection and no shared expert, at hidden 4608.

The hub ships no bf16 release. Its `config.json` declares `quant_method: modelopt`, which transformers 5.26 cannot load, so the release trains only through [frozen quantized experts](#frozen-quantized-experts), as LoRA over the shipped NVFP4 and MXFP8 experts under EP ≥ 2. Without the option, `reject_unsupported_model` refuses it off `config.json`, before the process groups. A reference, teacher, reward-model or tool load of the release, the all-MXFP8 sibling included, is refused before it reads a weight ([Checkpoints → Quantized checkpoints](../reference/checkpoints.md#quantized-checkpoints)).

`transformers.models.inkling2` exists since transformers 5.23.0, and the image's pin is in [Docker → Image matrix](../infrastructure/docker.md#image-matrix). The composite config's `model_type` is `inkling2` and the text config's is `inkling2_text`. Inkling-2-Mini, the family's looped model, has [its own section](#inkling-2-mini).

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. EP runs, and so does ETP on bf16 experts. CP, TP, PP and ETP over frozen experts do not ([why](#what-is-refused)).

## Architecture

- **Experts.** The experts use fused `gate_up_proj` and `down_proj` (width 2304) and a softcapped SwiGLU activation (`Inkling2SoftcappedSwiGLU`). The linear factor of the gate is capped at `mlp_gate_softcap` (4) and the up half at `mlp_up_softcap` (25). The product is computed in fp32.
- **Router.** `Inkling2TopKRouter` picks the top 8 experts by `sigmoid(logits) + e_score_correction_bias`, and the bias is only used in this selection. The router then gathers the unbiased scores of those experts, renormalizes them and multiplies by `route_scale` (8). In transformers, the router weight and the bias are pinned to fp32.
- **Attention.** There are five sliding-window layers (window 1024) for every full layer. Position is handled with a learned relative-logits bias, not RoPE, and every attention layer adds a query-conditioned sink logit. No stock kernel supports either. On CUDA, every load that is not pinned to `eager` therefore runs Halo's `inkling2_relative_flex`, the family spec's `toolkit_attention` (`halo/models/attention/inkling2_relative_flex.py`). The kernel is a compiled FlexAttention. Its `score_mod` reads the relative logits at their `[batch, heads, q_len, rel_extent]` size, and the sinks are applied from the softmax normalizer.
- **Attention kernel.** Every row in a batch is run separately, padded past one 128-token tile, using a block mask that is compiled from the document starts, window and padding in that row. No `[q_len, kv_len]` mask is built. Every call records a graph with all the inputs requiring grad (if an input is frozen, it is added as a detached leaf) or runs under `no_grad`. The kernel therefore compiles a training graph and a forward-only graph for each attention signature, both in `warm_attention_kernels` when the model is loaded. The tile sizes are determined by the amount of shared memory per block on the GPU and the input dtype ([Flash Attention → FlexAttention tiles by GPU](../optimization/flash-attention.md#flexattention-tiles-by-gpu)). The forward uses the default tile from FlexAttention wherever that fits, a 64x32 tile in fp32 on SM80, and tiles sized to 99 KiB on compute capability 8.6, 8.9 and 12.x. If a GPU has less than 99 KiB, the first call raises and names `attn_implementation: eager`. That setting keeps the eager path, which is what CPU runs use. Any other requested `attn_implementation` is overridden with a warning. Under a KV cache (`model.generate`), the prefill uses the kernel and each decode step uses the eager attention.
- **Short convolutions.** Depthwise causal convolutions are applied to the projected K/V (with dynamic per-token taps on the full layers) and after each attention and MLP sublayer.
- **Attention residuals.** The decoder layers are summed into blocks of `n_layers_per_attn_res_block` (6) layers. An attention over the finished blocks plus the partial one, with a learned query, is the input to each sublayer and to the final norm. The family's patch (`halo/models/families/inkling2.py`) computes the attention as two matmuls and a softmax over the blocks. Upstream routes it through the attention interface, which for this family uses the eager attention, the same two matmuls. The backward of every decoder layer runs two of these calls, one at a time.
- **Attention residual cost.** Measured on transformers 5.24.1, both reach a peak of 8.02 GiB. The patch takes 14.6 ms per call, and upstream takes 17.4 ms. This is for a call with three queries (the attention input of a full-attention layer) over eight blocks, at width 4608 and 8,192 tokens, with forward and backward on one B300, in two runs. `tests/gpu/models/test_inkling2_block_residual.py` holds the patch's outputs and input gradients to upstream's, and its peak to no higher.
- **Head.** The logits are softcapped at `final_logit_softcapping` (30) and cut from the padded 201024 columns to `unpadded_vocab_size` (200058).

## EP layer

`EPInkling2MoELayer` (`halo/distributed/expert_parallel/families/inkling2.py`) claims `Inkling2SparseMoeBlock` (`model_type: inkling2` and `inkling2_text`). It is the group-limited template with one group and no shared expert. The router logits are computed in fp32, even when a loader cast the router weight to the run dtype. The expert combine uses the module's own `Inkling2SoftcappedSwiGLU`, so the two softcaps are kept in the EP path.

bf16 experts use the base fused-GLU storage, gather and sharded merge, including ETP (`tests/gpu/parallelism/ep/test_ep_family_vs_reference.py --family inkling2_text --expert-tp-size 2`, registered as EP+ETP on 4 GPUs).

## Frozen quantized experts

`frozen_quantized_experts: true` keeps each rank's slice of the release's packed experts in their shipped precision as a frozen base, with or without expert LoRA over it. The contract it shares with every family (requirements, loading, the refused gathers, export) is under [Frozen expert banks](../optimization/low-precision-moe-kernels.md#frozen-expert-banks).

A run saves its adapters, which can resume a Halo run and serve on vLLM over the release ([Serving a saved adapter](#serving-a-saved-adapter)). Expert adapters have no merged export. `merge_peft_adapters.py` refuses an adapter that rewrites a tensor the base stores packed (the release's `w13_weight` / `w2_weight`), because folding a delta into packed values gives no weight. With `--streaming` it folds an adapter that rewrites no packed tensor, such as an attention-only one, into the release.

The release stores this layout per layer and projection, where `w13_weight` is the interleaved gate/up and `w2_weight` the down projection:

| Layers | Format | Stored tensors |
|---|---|---|
| 0–39 (`-Small`) | NVFP4 | `uint8` nibbles `[E, N, K/2]`, one scale per 16 elements along `K`, per-expert `_amax`, scalar `_outer_scale_denominator` |
| 40–47 (`-Small`) | MXFP8 | `float8_e4m3fn` `[E, N, K]`, one scale per 32 elements along `K` |

The family spec (`INKLING2.frozen_expert_slots` with `AMAX_DENOMINATOR_SIDECARS`, `halo/models/moe/family_specs.py`) declares the layout once, and both the loader and the EP layer read it. The packed weight uses the weight's own name. Its scale uses transformers' `<weight>_scale_inv` target, de-interleaved by row with the weight. NVFP4 sidecars use `w13_weight_amax` / `w13_weight_outer_scale_denominator` (and `w2_…`). The per-expert global scale of an NVFP4 bank is `amax / outer_scale_denominator`.

The banks take no gradient, and the expert adapters take each bank's logical `[E, K, N]` shape in bf16. Every non-expert tensor is loaded the way `from_pretrained` loads it. `tests/gpu/parallelism/ep/test_lazy_load_inkling2_frozen.py` compares a tiny release-layout checkpoint against its bf16 dequantization: the banks, the loss, and an adapter step that leaves the banks unchanged.

## What is refused

- **CP.** The short convolutions run over the sequence axis, so a CP shard severs their receptive field, and the relative-logits bias and sink cannot pass through `flash_attn_func`. Validation rejects the convolution classes by name.
- **ETP over frozen experts.** `frozen_quantized_experts` refuses `expert_tensor_parallel_size` > 1 at config time ([why](../optimization/low-precision-moe-kernels.md#frozen-expert-banks)). ETP runs on bf16 experts.
- **TP.** The selective-TP planner cannot shard the per-layer head geometry (`swa_*`), the K/V convolutions or the relative-logits projection.
- **PP.** It is refused by name, since the block states of the attention residuals are a stack, which one activation at a stage boundary does not carry ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).
- **Packing.** On a packed row (`position_ids` restarting at 0) the family's patches stop every short-convolution tap at its document's start, and `inkling2_relative_flex` reads the documents off `position_ids`. The on-policy GRPO trainers' `packed_microbatch_tokens` and SFT's `packing` therefore train it ([Document isolation](../data/collators.md#document-isolation-under-packing)). The convolutions isolate one `[1, N]` row, and a `[B > 1, N]` `position_ids` that restarts inside a row raises. `padding_free` is refused, because it needs a varlen flash kernel.
- **MTP.** The release ships a five-layer draft head under its own `mtp_config`, which transformers' class does not build, and `mtp_loss_weight` refuses the family ([MTP heads](../optimization/mtp-heads.md)).
- **Full fine-tuning of the release.** No save exports the frozen banks, so `frozen_quantized_experts` requires `use_peft: true`.
- **Expert LoRA alone on the release.** Expert adapters with no PEFT adapter beside them are not served by any engine and cannot be merged into the packed experts, so `frozen_quantized_experts` refuses a `lora_target_modules` that names only expert projections. Add `o_proj.linear`.
- **Online GRPO, and environmental GRPO with a weight push.** The spec's `weight_sync_refusal` refuses both, since a full-weight push into either pinned engine has not been validated. Environmental GRPO runs on vLLM with [adapter sync](#rollouts), which does not push weights, and is refused on SGLang. Offline GRPO does not need a server.

## LoRA

Attention adapters (the `linear` inside `q_proj`, `k_proj`, `v_proj`, `relative_position_bias` and `o_proj`) are trained under PEFT. The adapters on the experts are trained as native grouped adapters ([PEFT](../optimization/peft.md#expert-targets-and-fully-trained-modules-on-moe-models)). For the release, both are frozen-bank LoRA. On tiny models, `tests/gpu/trainers/lora/test_lora_merged_save_resume.py --family inkling2_text` trains bf16 expert and mixed adapters at ep1 and ep2, then takes them through a merged save and an exact resume. It also checks that ep2 × cp2 is refused.

Liger is used for the weighted RMSNorm (Gemma casting mode) and the cross-entropy. The MLP and the head stay eager. There is no fused kernel for the softcapped SwiGLU. The head's softcap and vocab cut are the family's declared head transform (`Inkling2HeadTransform`, `halo/models/head_transform.py`), which is also applied by the chunked log-prob sweep in offline GRPO.

### Adapters saved on 1.3.0rc2

Halo 1.3.0rc2 shipped transformers 5.23, where the attention linears were directly under `self_attn`. In 5.24, each linear was moved inside a projection module: `q_proj`, `k_proj` and `v_proj` to `*.linear`, `r_proj` to `relative_position_bias.linear`, `o_proj` to `o_proj.linear` and `gate_proj` to `o_proj.gate_proj`. An adapter saved for the old layout names no linear on this release, so the merge tools, `export_engine_adapter.py` and `convert_to_bf16.py --check_inference` refuse it by name (`inkling2_pre_524_adapter_reason`).

To use the adapter, either merge, export or resume it on the 1.3.0rc2 image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2` or `public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc2`), or train it again with the targets above. If you resume on this release with those targets, the adapter is refused by name. With the 1.3.0rc2 run's own YAML, the resume stops earlier, at the PEFT target check, because the targets in that YAML only match the projection modules, which have their weight in a child module. The refusal names the child to target (`o_proj.linear`).

## Rollouts

Environmental GRPO trains LoRA on the release and serves it to vLLM as an adapter (`rollout_adapter_sync`). The server loads the release, NVFP4/MXFP8 experts included, and takes each adapter version by path. The trainer never pushes the base and does not form an NCCL group with the server ([Adapter sync](../infrastructure/rollout-servers.md#adapter-sync)). Two GPUs serve and two train:

```bash
make build-vllm-inkling2  # halo:vllm-0.34.0rc1.dev1133, the vLLM tag that serves Inkling 2
make up-vllm-inkling2      # download the release once, serve it on GPUs 2,3
make train-inkling2        # the trainer on GPUs 0,1, through halo launch
```

`INKLING2_LORA=expert` on `up-vllm-inkling2` and `train-inkling2` trains and serves LoRA on the routed experts too. The release and the adapters live under `HALO_SCRATCH` (`INKLING2_DIR`, `INKLING2_ADAPTER_DIR`). `INKLING2_SERVER_DEVICES` and `INKLING2_TRAINER_DEVICES` pick the GPUs, and their lengths set the server's tensor-parallel size and the trainer's process count. `VLLM_PORT` (default 8000) moves the server's port and the URL the trainer dials together.

The adapter directory defaults to `$HALO_SCRATCH/adapters-vllm-<VLLM_PORT>`, one per server port, because a run's first sync deletes every `halo-adapter-*` directory in its `rollout_adapter_dir` ([Adapter sync](../infrastructure/rollout-servers.md#adapter-sync)). `INKLING2_ADAPTER_DIR` on both targets names another directory, which has to sit under `HALO_SCRATCH`, the one volume the server and the trainer mount at the same path. `train-inkling2` stops when `VLLM_SERVER_URL` is anything but `http://localhost:<VLLM_PORT>` and `INKLING2_ADAPTER_DIR` is left at its default. Two hosts that share one `HALO_SCRATCH` volume share the default at the same port, so give one its own `INKLING2_ADAPTER_DIR`.

A second stack on the same host needs its own `VLLM_PORT` on both targets, and its own `INKLING2_SERVER_DEVICES` and `INKLING2_TRAINER_DEVICES`. Both trainers run on the host network, and the first one holds torchrun's default rendezvous port, 29500, so the second `train-inkling2` also needs `EXTRA="--port <free port>"`. The example's `output_dir` is relative to the checkout, so if you start the second stack from the same checkout with the same `INKLING2_LORA`, add `--output_dir=<its own>` to `EXTRA`. Compose names the project after the directory, so if you start the second stack from a checkout directory named like the first one's (the same checkout, or another clone named `halo`), run `up-vllm-inkling2` under its own `COMPOSE_PROJECT_NAME`. Without it, the second `up` recreates the first stack's server.

The Small targets use these examples under `examples/grpo/environmental/inkling2/vllm/`:

| Example | LoRA | Server LoRA modules |
|---|---|---|
| `inkling2-small-exam-qa-attention-lora-ep2.yaml` | r16 on the text tower's q/k/v/r/o | `qkvr`, `wo_ud` |
| `inkling2-small-exam-qa-expert-lora-ep2.yaml` | r8 on `o_proj.linear` and the routed experts | all |

The server loads each version from the path the trainer published it at, and the trainer matches the server's base by path. Both read the release and adapter directories at the same paths. If you launch outside `make`, pass both:

```bash
CUDA_VISIBLE_DEVICES=0,1 halo launch grpo/environmental examples/grpo/environmental/inkling2/vllm/inkling2-small-exam-qa-attention-lora-ep2.yaml \
  --nproc 2 --model_name_or_path=<release dir> --rollout_adapter_dir=<adapter dir>
```

Inkling-2-Small and Inkling-2-Mini share one server image, `halo:vllm-0.34.0rc1.dev1133`, run by `docker-compose.vllm.yml`. `Dockerfile.vllm` builds this tag on top of vLLM's Inkling 2 build ([Rollout Servers](../infrastructure/rollout-servers.md#vllm)). Run `make up-vllm-inkling2` for Small or `make up-vllm-inkling2-mini` for Mini. Both targets set `VLLM_IMAGE` to that tag and pass the model's flags. The tag every other family is served from, `halo:vllm-0.32.0`, serves neither model.

The configs set four things for this model:

- `rollout_reasoning_end_token: "<|end_message|>"` is the token the server's `inkling` reasoning parser forces as the close when a thinking cap binds ([Forced reasoning closes](../training-methods/async-grpo/objective.md#forced-reasoning-closes)). Neither example sets a cap. Any run that adds one with the default `</think>` raises when the trainer is constructed, because `</think>` is plain text to this tokenizer.
- The training shape ([Memory on two B300s](#memory-on-two-b300s)) has each rank train on four trajectories per step, forming one group of `num_generations: 4`. This comes from `per_device_train_batch_size: 1` and `gradient_accumulation_steps: 4`. The step's turn rows are packed into at most four micro-batches by `packed_microbatch_tokens: 8192`, which requires `use_chunked_grpo_logprobs: true`. `max_train_row_tokens: 4096` is half of that budget, so any two rows fit in the same micro-batch, and the eight rows of a rank fit in the four. Any row that is over the cap is removed from the batch. Without a cap, if a round needs more than four micro-batches, it is rebalanced into four that exceed the budget.
- Attention LoRA targets only the text tower (`'.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear'`), because `q_proj`, `k_proj` and `v_proj` are also names in the vision tower's attention. vLLM keeps `wo_ud` separate and packs `wq_du`, `wk_dv`, `wv_dv` and `wr_du` into its `qkvr` layer.
- Expert LoRA lists its targets explicitly (`[o_proj.linear, gate_up_proj, down_proj]`) rather than as a regex string, which would drop the expert targets. These names also stay off the vision tower. The expert adapters share one rank and scaling with the attention adapters.

### Serving a saved adapter

An adapter saved from a run (an SFT checkpoint, or an environmental GRPO save) is not in the form the server loads. It keys each module by the live tree (`model.language_model.layers.N.self_attn.q_proj.linear`), where vLLM expects the release's names (`model.llm.layers.N.attn.wq_du`). It also stores each expert projection's adapters as Halo's grouped `lora_A` `[E, in, r]` and `lora_B` `[E, r, out]` under `gate_up_proj` and `down_proj`, where vLLM expects `w13_weight` and `w2_weight` with `lora_A` `[E, r, in]` and `lora_B` `[E, out, r]`. `export_engine_adapter.py` writes the directory adapter sync would publish for the same adapters, using the same code ([Scripts](../reference/scripts-reference.md#post-training-scripts)):

```bash
halo run export-engine-adapter --adapter_dir <run>/checkpoint-500 --output_dir <adapter dir>/sft-500
curl -X POST http://localhost:8000/v1/load_lora_adapter -H 'Content-Type: application/json' \
  -d '{"lora_name": "sft-500", "lora_path": "<adapter dir>/sft-500"}'
```

The server is the one [above](#rollouts), launched on the release the adapter was trained on with `--enable-lora` and a `--max-lora-rank` at least the adapter's. Attention adapters need `--lora-target-modules qkvr wo_ud`, and expert ones need no target list. The output directory has to be readable at the path the request names (`make up-vllm-inkling2` mounts `HALO_SCRATCH` at its own path). A request then names `sft-500` as its model.

On Inkling-2-Small, an adapter saved by a 30-step SFT run (r8 on `o_proj` and the experts) is refused when loaded directly, with HTTP 500 (`...experts.down_proj.lora_A is unsupported LoRA weight`), and loads only once converted. The converted adapter moves the log-probs of a 137-token text by 0.16 nats per token on average against the base, and by 0.045 against the same adapter with its expert B zeroed.

After a refused load, restart a server at tensor-parallel size above 1 before loading again ([Troubleshooting](../infrastructure/rollout-servers.md#troubleshooting)). Before writing anything, the export tool refuses an adapter that has expert targets alone, which adapter sync serves only beside an attention adapter, so train `o_proj.linear` with the experts. It also refuses expert adapters at a different rank or scaling than the attention ones. Its check of each adapted module's hub name against the base checkpoint's keys is under [Scripts → Post-training scripts](../reference/scripts-reference.md#post-training-scripts).

### Memory on two B300s

At EP2, each trainer rank holds its 192 experts of every layer in the release's format, plus the non-expert weights, which are replicated. These take 181.8 GiB allocated before the first step. A B300 offers 267.7 GiB, and the rest is for the micro-batch.

The training rows of a step are its turn rows, one per assistant turn (`train_on_sampled_tokens`). So four trajectories with `max_turns: 2` give up to eight rows, each a prompt and one turn of at most `rollout_max_tokens` (2,048). The memory per micro-batch was measured on the release, using a memory snapshot taken at an out-of-memory error and the allocator's peaks per micro-batch. A micro-batch adds:

- About 1.8 GiB per 1,000 tokens that it forwards. This is held from its forward to its backward, under reentrant checkpointing. Of this, each decoder layer's input takes 0.41 GiB, the block states of the attention residuals take 0.31 GiB and the DeepEP recompute cache takes 1.06 GiB. The cache holds the tokens each MoE layer received and its combined output, and the checkpoint recompute replays them instead of dispatching again.
- Inside each layer's backward, the bank dequantized for its GEMM (7.6 GiB for gate/up) and the two attention residuals, at 0.9 GiB per 1,000 tokens each with the family's patch ([Attention residuals](#architecture)).
- 8.9 GiB of FSDP2 all-gather outputs, the non-expert weights kept gathered from the forward to the backward.
- Under the full-logits scorer, 8 bytes per logit held to the backward and up to 16 at the forward's peak, because the head upcasts to fp32 before its softcap, whose `tanh` output and result stay. Four rows of 2,049 completion positions hold 12.3 GiB.

A padded micro-batch runs every row at the width of the widest prompt plus the widest completion in it, including the masked tokens. The attention example runs out of memory by its fourth step under the full-logits scorer with all of a step's rows in a single padded micro-batch (`per_device_train_batch_size: 4`, `gradient_accumulation_steps: 1`).

With packing, a micro-batch runs only the attended tokens of its rows, at most the budget under the row cap. A row whose completion is masked (a group that settled on one reward) runs only its prompt. The peaks of the micro-batches that come close to the budget are under [Measured](#measured).

### Expert LoRA on the quantized experts

On SM100-family Blackwell GPUs, vLLM's quantized experts store their rows tile-padded and grouped by expert. The gate/up delta is added to the w13 output by the image's bf16 grouped GEMM, before the quantizing SwiGLU reads it. For the down branch, that SwiGLU is recomputed in bf16, and the branch's own delta is added to the w2 output before the combine. Other quantized expert backends, including Hopper's Humming path, refuse expert LoRA.

The Blackwell path does this with three Triton kernels. One maps the layout rows to their tokens and experts, and one recomputes the activations of the routed rows using the same arithmetic as the quantizing kernel. The third is the grouped GEMM, which masks each row to its adapter slot. This way, the adapters of all slots, which are stored side by side, take one shrink and one expand per projection.

The trainer sends the experts of each layer as `mlp.experts.w13_weight` (`lora_A` `[E, r, H]`, `lora_B` `[E, 2I, r]`, where the rows alternate gate and up as in the checkpoint) and `mlp.experts.w2_weight` (`[E, r, I]`, `[E, H, r]`).

Run the image's GPU check with `docker run --gpus 1 --entrypoint python3 halo:vllm-0.34.0rc1.dev1133 /opt/halo/verify_inkling2_expert_lora.py --bench`.

It passed on one B300 with driver 580.159.03. The check used MXFP8 experts at Inkling-2-Small's shapes, adapter slots r8 and r16, and tokens on each slot and on none. The base alone was 1.34% to 1.37% off the reference, and with LoRA the output was at most 1.54% off. The deltas were 8.1% to 36.9% of the output. Two negative controls both failed the check. Zeroing the down B on the kernel side only raised the error to 8.4% to 9.1%, and zeroing the gate/up B raised it to 32% to 34%.

These are the forward times of the expert layer with slots r8 and r16, from two runs on that B300:

| Tokens | Base | With LoRA |
|---|---|---|
| 8 | 0.40 ms | 0.61 to 0.62 ms (+51%, +54%) |
| 256 | 2.00 to 2.02 ms | 2.45 to 2.47 ms (+22%, +23%) |
| 2048 | 2.24 to 2.25 ms | 3.26 to 3.27 ms (+45%, +46%) |
| 8192 | 3.02 to 3.20 ms | 5.08 to 5.22 ms (+73%, +59%) |

In one profiler run, the four LoRA grouped GEMMs took 0.21 ms at 8 tokens and 1.81 ms at 8192, and the activation recompute took 0.29 ms at 8192.

## Inkling-2-Mini

`thinkingmachines/Inkling-2-Mini` is Inkling 2 with hidden 2304, 24 layers and 128 routed experts (top-8). It uses `Inkling2LoopForConditionalGeneration`, added in transformers 5.24.0, with composite `model_type: inkling2_loop` and text `inkling2_loop_text`. Layers 6–17 are looped. One forward runs them three times (`loop_config`: `core_start` 6, `core_end` 18, `num_passes` 3), so it makes 48 layer calls on 24 layers. Each pass after the first restarts from the hidden and block states before the loop. In each looped layer, four messages from the previous pass are mixed into the attention and MLP inputs (`q/k/v/mlp_message_gate`, rank 64, fp32 gate projections). `message_input` reads them from that pass's block states using learned queries.

The release has the same expert layout as Small, NVFP4 on layers 0–19 and MXFP8 on layers 20–23, but unlike Small it loads through `from_pretrained`, which dequantizes the experts to bf16. You can therefore train it at EP1 on a single card as a 52.8 GB bf16 model, or, like Small, over [frozen quantized experts](#frozen-quantized-experts) at EP ≥ 2.

The draft head has three layers (`mtp_config`) and ships in `mtp.safetensors`, outside the weight index. It is refused in the same way as Small's.

transformers writes all the Mini classes as copies of Inkling 2's, so patches to Inkling 2 classes do not reach the Mini classes. The family is a child spec (`INKLING2_LOOP`, `dataclasses.replace` of `INKLING2`), the EP layer is a subclass (`EPInkling2LoopMoELayer` claims `Inkling2LoopSparseMoeBlock`), and `apply_inkling2_patches` patches both modeling modules.

The message read runs as matmuls, like the block residual, because upstream passes it to the attention interface, which under `inkling2_relative_flex` would reach Halo's kernel with no heads.

- **Loading.** `from_pretrained` dequantizes the experts to bf16 (`Inkling2LoopDequantizeExperts`, four sources into one weight). The lazy loaders instead read them under Inkling 2's own entries, keeping the packed weight and its scales separate for the frozen banks (`_keep_packed_loop_experts`, `halo/model_loading/lazy_safetensors/conversion_selection.py`) and merging the release's two `[24, 2304]` message-query tensors into the live `[12, 4, 2304]` (`MergeMessageQueries`). `tests/cpu/parallelism/test_lazy_load_inkling2_frozen.py` runs both releases' tiny layouts.
- **fp32 masters and saves.** The fp32-master reread (`fp32_router`, `fp32_non_ep_params`, the EP fp32 options) replays the eager load's conversions, so it reads the release's packed experts through `DequantizeLoopExperts`, transformers' decode kept at fp32 where `from_pretrained` rounds it to bf16. The load also drops the release's `quantization_config` (`modelopt`) once the experts are bf16, as the native MXFP4 path does, so a save, a merge or `convert_to_bf16.py` writes a bf16 checkpoint the lazy loaders read sharded (`tests/cpu/model_loading/test_inkling2_loop_release_load.py`).
- **One card.** At EP1 the release loads whole (13 s from local disk on one H200) and LoRA trains over its bf16 experts, 49 GiB of weights ([`examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`](../../examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml)). The recipe trains r16 on the text tower's attention (`q/k/v_proj`, `relative_position_bias`, `o_proj`, each `.linear`) with reentrant gradient checkpointing and packed rows of up to 8,192 tokens, sized for a 96 GB card. The recipe's header holds the peaks measured over packed rows on one B300 capped at that card's budget.
- **Every call counted.** A looped layer's EP block dispatches and combines once per pass. Under gradient checkpointing, each call is a separate frame that is replayed once by the backward (`tests/cpu/parallelism/test_ep_gc_replay.py`). The expert-load counts add up over all the passes, so the row of `moe_expert_token_counts.json` for a looped layer sums to tokens × `top_k` × 3, and the record names the passes of each layer (`passes_per_layer`, [Callbacks](../training-methods/callbacks.md#expert-token-counts-over-the-run)). MFU charges the 48 layer calls, because the FLOPs model counts a parameter once per call and the attention layout counts a looped layer once per pass (`halo/models/introspection/loops.py`).
- **Message read.** A looped layer reads the messages of a later pass inside its checkpoint, so that read is recomputed by the backward along with the layer. In a forward with gradient, `message_input` returns the read unrun (`_PendingMessages`), with the slice of `query` for the layer taken in its own call, where a PEFT adapter on that parameter applies. The layer takes the three inputs of the read (the previous pass's block states and output, and that slice) as positional arguments, the only tensors a reentrant checkpoint returns gradients to. If the read runs in the backbone, as it does upstream, it keeps its fp32 block stack, the stack's norm and four fp32 messages for the backward. Over the release's 24 later-pass calls, this is 1.64 GiB per 1,000 tokens more than the read inside the layer, counted on CPU for a bf16 LoRA forward at the release's width and loop layout. At the release's width, the loss matches the backbone read bit for bit, and with reentrant checkpoints the gradients of one measured fp32 LoRA step on CPU differ from it by 2.4e-6 of a parameter's largest entry. A forward without gradient reads in the backbone.
- **FSDP2.** In a forward without gradient, each looped layer of a later pass gets its messages as an fp32 positional input. The looped layer classes declare this (`_fp32_interlayer_residual`, as Zaya's layer does), so the wrap leaves their forward-input cast off and the messages stay fp32, as they do on one process. The hooks of a ZeRO-2 unit gather at the first layer and reduce after the last, so a unit never pairs a looped layer with an unlooped one. `tests/cpu/parallelism/test_fsdp2_inkling2_loop.py` checks both. It also trains the read inside reentrant checkpoints on two gloo ranks under ZeRO-2 and ZeRO-3, text class and composite, against one process.
- **Packing.** On Mini as on Small, the relative-flex kernel and the convolution patches keep each packed document apart, and `inkling2_relative_flex` warms Mini's attention classes at load. `tests/cpu/models/test_inkling2_relative_flex.py` and its GPU row run both families.
- **Refused by name:** PP, CP, TP and MTP are all refused before the weights load, as on Small. Under PP (`Inkling2LoopTextModel`) each pass would restart from states a stage split does not carry, and the short convolutions rule out CP. Routing replay is refused too, because the engine would need to record a separate expert selection for each pass. An uncheckpointed looped layer keeps one activation set per pass, so `gradient_checkpointing_plan: auto` is also refused.

Mini's attention LoRA uses environmental GRPO's `rollout_adapter_sync` on the same `halo:vllm-0.34.0rc1.dev1133` image as Small. The server keeps the release as its base and loads each adapter from the shared `rollout_adapter_dir`. Halo refuses full-weight sync, online GRPO and SGLang for Mini. Adapter sync and engine-adapter export both refuse expert LoRA and loop message-gate LoRA (`q/k/v/mlp_message_gate.down_proj`). vLLM stores the gate controllers as plain parameters without LoRA wrappers. The attention targets and saved-adapter export follow [LoRA](#lora) and [Serving a saved adapter](#serving-a-saved-adapter).

The [environmental GRPO recipe](../../examples/grpo/environmental/inkling2/vllm/inkling2-mini-exam-qa-attention-lora.yaml) uses EP1 over bf16 experts and the release's fixed three passes.

```bash
make build-vllm-inkling2        # the shared Small and Mini image
make up-vllm-inkling2-mini     # download Mini once, serve on GPU 1
make train-inkling2-mini       # attention LoRA at EP1 on GPU 0
```

`INKLING2_SERVER_DEVICES` and `INKLING2_TRAINER_DEVICES` override those separate devices on the corresponding target. The release and adapter directories, server port and shared mount follow [Rollouts](#rollouts). The B300 results in [Measured](#measured) cover Small only.

Mini EP2 adapter sync over frozen quantized experts has not run.

`tests/cpu/models/test_inkling2_loop.py` checks that the patches reach Mini's classes, and compares the message read against upstream's eager attention. For the read inside each looped layer's checkpoint, it checks the bytes the forward keeps, that every gradient is bit for bit that of the read in the backbone, and that a PEFT adapter on `message_input.query` trains under either checkpoint kind. It also checks one expert call per pass and one recompute per call, the counts from both callbacks, FLOPs with and without LoRA and layout per call, and the refusals. `tests/cpu/models/test_inkling2_loop_stock_parity.py` checks the patched model's logits and gradients against stock transformers in fp32.

## Measured

The DAPO-Math run below did not use gradient checkpointing on the decoder layers, so its forward and backward time is not representative of a checkpointed run. The runs of the examples did use it, which is the default for GRPO in TRL.

Each frozen bank is dequantized with a single [fused Triton kernel](../optimization/low-precision-moe-kernels.md#frozen-expert-banks), which is bit-identical to the eager block-scale path. On one B300, a 16-expert `[4608, 4608]` NVFP4 bank takes 0.69 ms, compared to 11.2 ms in eager.

For 8,192 tokens in bf16, forward and backward on one B300, `inkling2_relative_flex` takes 41 ms with a peak of 2.6 GiB, and eager takes 166 ms at 61 GiB (`tests/gpu/models/test_inkling2_relative_flex.py`). Both ran on one full-attention layer at Inkling-2-Small's shape (48 query and 8 KV heads of 128 at relative extent 1024). A padded batch calls the kernel once per row. A batch of 4 rows of 2,048 tokens takes 18 ms, and a batch of 8 rows of 1,024 tokens takes 18 ms with a peak of 2.0 GiB.

On-policy, an environmental GRPO step on DAPO-Math-17k takes 322 s (rollout 125 s, adapter sync 15 s, forward and backward about 200 s). The step takes 194 s with `enable_prefetch: true`, where the rollout overlaps the training of the previous step and so samples from the policy one step back. Both were measured on steps 2–4, with expert LoRA r8 on 8× B300 (two vLLM TP2 engines, EP4 trainer), at 32 prompts × 8 samples of up to 4,096 tokens and `packed_microbatch_tokens: 8192`.

With `frozen_quantized_experts`, Inkling-2-Small on 4× B300 at EP4 takes about 17 s per rank to load from local disk. Over 150 steps of LoRA r16 on the experts and attention (q/k/v/o), the held-out loss on GSM8K goes from 0.549 to 0.136, ARC-Challenge `acc_norm` from 0.777 to 0.779 and HellaSwag (1k) `acc_norm` from 0.752 to 0.756.

These next two example runs used the Halo 1.3.0rc2 training image and were measured on the server image `halo:vllm-0.1.dev25249`.

The attention example ran for 16 steps of 8 rollouts on WebInstruct-verified, at EP2 on two B300s and alongside a two-B300 server. Every turn row was trained on, because this run set `drop_degenerate_groups: false` and did not set `max_train_row_tokens`. The peak was 226.9 GiB allocated of 267.7 (239.4 GiB in `nvidia-smi`), on the largest packed micro-batch of 8,172 tokens. Over steps 2–16, the time per step was 12.2–52.5 s, which is the sum of its [`phase_time`](../training-methods/async-grpo/monitoring.md#phase-times) keys. The rollout took 4.3–35.9 s, the adapter sync took 2.4–2.8 s and training took 3.5–14.6 s (`loss_forward_s` plus `micro_step_s`).

The expert example was run the same way. Its largest micro-batch was 7,703 tokens and peaked at 232.4 GiB allocated (245.5 GiB in `nvidia-smi`). A step took 24.4–88.1 s. The rollout took 8.0–60.4 s, training 3.7–15.3 s and the adapter sync, which publishes the 4.8 GB adapter and loads it on the server, 8.3–19.3 s.

Each of the Small examples was also run for 16 rounds against `halo:vllm-0.34.0rc1.dev1133` on four B300s with driver 580.159.03. Two of the GPUs were used for serving at TP=2 and two for training at EP2 on the 1.3.0 Blackwell image with a checkout that expects this server tag. The containers were run offline, using a local copy of WebInstruct-verified's parquet.

Both examples were run as shipped, with `--max_steps=16`. Each round used eight rollouts (two groups of four) of up to 2,048 generated tokens, and packed micro-batches of up to 8,192 tokens. The attention LoRA was r16 and the expert LoRA r8. Preflight accepted the engine build, the Triton MoE backend, the `inkling2` quantization and the runtime adapter routes. Both runs exited 0, all losses were finite, and a new adapter was loaded in all 16 rounds of each run, with 480 tensors for attention and 288 for expert LoRA. In 11 of those rounds per run, all groups had a single reward, so only five steps in each run carried a gradient.

The table gives one run per mode, timed over steps 2–16:

| Measurement | Attention LoRA | Expert LoRA |
|---|---|---|
| Step, sum of `phase_time` keys | 11.3 to 56.8 s | 21.0 to 87.9 s |
| Rollout | 4.5 to 36.0 s | 7.5 to 61.8 s |
| Training, `loss_forward_s` + `micro_step_s` | 2.5 to 22.0 s | 2.5 to 20.5 s |
| Adapter sync | 2.5 to 3.0 s | 7.2 to 11.5 s |
| Trainer peak, higher of its two GPUs | 234.4 GiB | 250.4 GiB |
| Server peak per GPU | 225.8 GiB | 225.1 GiB |

The peaks are `nvidia-smi` samples taken every five seconds. The expert run's first sync took 18.5 s, and the two server start-to-healthy measurements were 454 s and 504 s. The earlier shipped-example trainer peaks were 227.7 GiB and 244.5 GiB on the 1.3.0rc2 image, and the difference was not investigated.

The CPU tests are `tests/cpu/models/test_inkling2_frozen_experts.py`, `tests/cpu/kernels/test_frozen_bank.py` and `tests/cpu/models/test_inkling2_block_residual_patch.py`. The GPU gates are `test_ep_family_vs_reference.py --family inkling2_text` (with and without `--expert-tp-size 2`), `test_lazy_load_inkling2_frozen.py`, `test_lora_merged_save_resume.py --family inkling2_text`, `test_lora_frozen_banks_resume.py`, `test_frozen_bank_fused_dequant.py`, `test_inkling2_relative_flex.py` and `test_inkling2_block_residual.py`.
