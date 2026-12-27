# Muse Spark

Meta's `MuseSparkForConditionalGeneration` (Muse Spark Open) has 822B parameters, 799B of them routed experts. It is a composite with a vision tower and an audio tower alongside a MoE text tower. The text tower has 62 layers at hidden 8192, and each layer routes to 256 experts with top-8 selection and no shared expert. The bf16 release is `meta-models/Muse-Spark-Open-816B-A42B`, which is gated. The recipes load its public mirror `unsloth/Muse-Spark-Open-816B-A42B` (revision `49cade7b0c6ed297f0434229ac67eea5f9ae1220`). It is released under the Muse Model License.

The composite config has `model_type` `muse_spark` and the text config has `muse_spark_text`. transformers has no text-only class for this model, so the composite is loaded whole with its vision and audio towers frozen alongside the text tower.

**Status: ran on one 8× B300 node.** Halo trains it with LoRA on the text tower's attention under EP8, for SFT and offline GRPO. Both recipes were trained on the release, and the loaded model's forward agrees with stock transformers' as closely as stock's own attention backends agree with each other ([Measured on the release](#measured-on-the-release)). The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support.

## Architecture

- **Router.** `MuseSparkTopkRouter` computes `F.linear(x.float(), W.float())` and multiplies the result by `output_multiplier` (0.1768 on the release). It picks the top-8 experts using `sigmoid(logits) + e_score_correction_bias`. Their weights come from the unbiased scores, which are divided by their sum plus 1e-15 and scaled by `routed_scaling_factor` (1.0). The checkpoint stores the router weight and the bias in fp32, and transformers keeps both in fp32.
- **Latent.** The router operates on the 8192-wide hidden state. The experts run at `moe_hidden_size`, the width that `pre_expert_proj` (8192 to 4096) and `pre_expert_norm` reduce it to, and `post_expert_proj` expands the combined output back. Each of these is a single module per layer, shared by all experts.
- **Experts.** They use SiLU and no bias, with a `down_proj [E, H_moe, M]` and a fused `gate_up_proj [E, 2M, H_moe]` whose gate and up halves are contiguous. In the release, `moe_hidden_size` and `moe_intermediate_size` are both 4096, so you can't tell from the shapes if `down_proj` is transposed. The tiny test model uses different values for the two.
- **Post-expert norm.** Each (token, expert) output is normalized after `down_proj` and before its routing weight. `experts.post_expert_norm` does this with one `[4096]` weight per layer, which is stored inside the experts container. It multiplies its input by `1 + w`, rounds to the input dtype and then RMS-normalizes.
- **Attention.** Every fourth layer, counting from the last (1, 5, ..., 61), is full attention without RoPE. The other 46 layers slide over 2048 tokens with RoPE. There are 128 query heads and 16 KV heads, with a head dim of 64 and no bias. Q and K each get a weightless RMS norm, and Q is then scaled by `qk_scale_factor`. Before `o_proj`, the output gets a per-head weightless norm and a sigmoid gate from `self_attn.gate_proj`.
- **Residuals.** Each sublayer joins the stream through a learned gate (`post_attention_residual_gate`, `post_feedforward_residual_gate`), with `alpha^2 + beta^2 = 1`. The checkpoint stores the gate in bf16, but transformers keeps it in fp32 and does the stream mixing in fp32. Halo's loaders cast the gate to the run dtype, which holds the stored values exactly. `apply_muse_spark_patches` (`halo/models/families/muse_spark.py`) then upcasts it at use, so alpha, beta and the mix are all fp32, as in transformers. With a bf16 mix on the release, the loss of a 294-token input moved by +0.010 to +0.052 relative to stock, depending on the attention backend. The fp32 mix keeps it within the spread between stock's own backends (one run each). A full save writes the gates in bf16, the dtype of the release.
- **Head.** `MuseHeadTransform` declares that the logits are multiplied by `output_multiplier` and then capped at `final_logit_softcapping` (20), so the chunked log-probs of offline GRPO score what is computed in the forward.
- **Aux loss.** No aux loss is computed in the forward, and the config does not have `router_aux_loss_coef`.

## EP layer

`EPMuseSparkMoELayer` (`halo/distributed/expert_parallel/families/muse_spark.py`) claims `MuseSparkMoE` (`model_type: muse_spark` and `muse_spark_text`). It is the group-limited template with one group, no shared expert and the router's own 1e-15 floor. As long as the router weight is kept in fp32, the template selects and weighs exactly as the stock router does, because it computes the router logits in fp32 and multiplies them by the router's `output_multiplier`. On the release, the two agree bit for bit ([Measured on the release](#measured-on-the-release)).

`pre_expert_proj` and `pre_expert_norm` run before the dispatch, and `post_expert_proj` runs after the combine. The wire, the DeepEP buffer and the expert warm-ups are all at the latent's width, which is 4096 and needs no wire padding. The post-expert norm runs inside the per-expert FFN, on both the grouped and the loop path. Its key is spelled `mlp.experts.post_expert_norm.weight` in every save, matching the hub, and needs no rename, because the layer holds the norm under an `experts` container of its own.

Hooks DP-average the latent projections, both norms and the router by all-reducing from inside the backward. All ranks must therefore run these all-reduces in the same order against DeepEP's combine and dispatch backward. The projections and the two norms are replicated and FSDP-ignored.

The post-expert norm runs where the experts are, so a rank whose experts received no tokens would otherwise not get any gradient for it. When the norm is trained, the layer adds a zero term that reads it to the expert output, before the combine. This way all ranks, with or without tokens, reduce the norm between the backward of the combine and the backward of the dispatch. Under LoRA the norm is frozen, and the term is skipped.

The gathered save, `merge_ep_shards.py` and the lazy loader all read the release's experts with no per-family code, because they are stored in the default fused layout.

Keep `fp32_router: true`, as the recipes do. Otherwise every loader casts the router weight to the run dtype, and the layer routes from rounded values. `e_score_correction_bias` is a buffer, so it stays fp32 either way. On the EP layers, `moe_balancing: auto` resolves to `bias_update`. The recipes set it to `none`, because attention adapters carry no trained bias.

## Memory and loading

The sizes below are read from the release's safetensors headers. For what the runs measured, see [Measured on the release](#measured-on-the-release).

| Part | Size |
|---|---|
| Whole checkpoint | 1531.4 GiB in 65 shards |
| Routed experts | 1488.0 GiB, 24 GiB per layer |
| Everything else | 43.4 GiB (embedding and head 3.1 GiB each, attention 25.2 GiB, latent projections 7.8 GiB, towers 3.8 GiB) |
| Experts per GPU at EP8 | 186.0 GiB |

The bf16 experts only fit on a single node at EP8. With EP4, you would need 372 GiB of experts per GPU. Even at EP8, a full fine-tune of the experts needs at least 372 GiB per GPU for the expert weights and their bf16 gradients alone.

At EP8, the lazy loader plans 124 expert slices and 1,876 whole tensors per rank, with no rename and no tensor left unplanned. Each rank opens all 65 shards and loads one tensor at a time to its GPU, in index order, moving between shards 991 times. It reads its 32 experts' rows of each layer's `gate_up_proj` and `down_proj` (186.0 GiB) and every other tensor whole (43.4 GiB). This is 229.4 GiB per rank before the FSDP2 wrap shards the tensors outside the EP layers, and 1835 GiB read across the eight ranks. In the run, the loader logged the same plan on every rank. The `[EP] model load timing` line reports the load.

## Measured on the release

These runs used one 8× B300 node (275,040 MiB per GPU, as `nvidia-smi` reports it), with the recipes as shipped unless a row says otherwise, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and the 65 shards in the host page cache. Each figure comes from one run unless a row gives two. Rows marked "gates in bf16" ran with the residual gates mixed in bf16. The fp32 mix the code runs moves peak allocated memory by under 0.1 GiB and the rate by about 1%.

| Run | Result |
|---|---|
| Load at EP8 (`[EP] model load timing`) | 60.8 s (the node's other loads 55.5 to 66.9 s); stock `from_pretrained` with `device_map="auto"` took 235 s. 198.7 GiB allocated per rank after the load |
| LoRA SFT, `max_length` 4096, unpacked UltraChat, 10 steps (two runs) | about 1,020 to 1,030 attended tokens/s per GPU from step 2; peak 265,363 to 270,173 MiB per GPU. Halo warns after step 1 that peak allocated is 93% of the device; all 10 steps ran |
| LoRA SFT, `packing: true`, `max_length` 4096, 5 steps (two runs) | fits, with 950 to 2,330 MiB free per GPU at the peak; about 473 attended tokens/s per GPU |
| LoRA SFT, `packing: true`, `max_length` 8192 (gates in bf16) | out of memory in step 1's forward, at the post-expert norm's fp32 upcast |
| Offline GRPO on GSM8K completions, 10 steps and 5 (two runs) | trains; peak near 255,000 MiB per GPU |
| Full fine-tune, `use_peft: false`, `max_length` 1024 (gates in bf16) | loads in 63 s, builds AdamWBF16 over 122.9B bf16 parameters per rank, and runs out of memory in the first backward at 264.4 GiB allocated |

The unpacked batch runs at `max_length` 8192 as it does at 4096. UltraChat has an average length of about 1,360 tokens per row, so changing `max_length` alone does not change that batch. A full fine-tune needs the experts spread across more GPUs than a single node has, so train with LoRA.

These compare the model Halo's loader built at EP8, with LoRA B at zero, against stock transformers:

- **Router.** For each EP layer, the experts picked and their weights match the stock router module's on the same input, bit for bit, at layers 0, 31 and 61, across all 294 tokens of a reference input and on FA4, SDPA and FA2.
- **Forward.** On this input the loss is +0.0005 (FA4), -0.0022 (SDPA) and +0.0148 (FA2) from stock on the same backend, while stock's own backends spread over 0.024.
- **Training batch.** Across the 64 micro-batches of the first step of the SFT recipe, the per-micro-batch loss differs from stock by 0.0033 RMS (worst 0.0112).

## NVFP4 release

`unsloth/Muse-Spark-Open-816B-A42B-NVFP4` (revision `fc6908f53c6882d4ec48fca5ba144e41d21e1f92`, public, 127 shards, 496.4 GiB) is a ModelOpt NVFP4 export of the same weights. Its `config.json` declares `quant_method: modelopt`, which transformers 5.26.0 skips with a warning, and no transformers conversion dequantizes the family's experts. Halo therefore loads it only through [frozen expert banks](../optimization/low-precision-moe-kernels.md#frozen-expert-banks), with adapters on the text tower's attention over the packed experts.

**Layout.** The table is read from the safetensors headers. Only the routed experts of layers 1 to 60 are packed, while layers 0 and 61 keep bf16 banks and every other tensor keeps the bf16 release's name, dtype and shape.

| Tensor, layers 1–60 | Stored as | Shape |
|---|---|---|
| `gate_up_proj` | U8, two E2M1 codes per byte along K, low nibble first | `[256, 8192, 2048]` |
| `gate_up_proj_weight_scale` | F8_E4M3, one per 16 elements along K | `[256, 8192, 256]` |
| `gate_up_proj_weight_scale_2` | F32: column 0 for the gate rows, column 1 for the up rows | `[256, 2]` |
| `gate_up_proj_input_scale` | F32, a static activation scale | `[256, 2]` |
| `down_proj` | U8 | `[256, 4096, 2048]` |
| `down_proj_weight_scale` | F8_E4M3 | `[256, 4096, 256]` |
| `down_proj_weight_scale_2` | F32 | `[256]` |
| `down_proj_input_scale` | F32 | `[256]` |

You get an element by multiplying the E2M1 code by the block scale and by the `weight_scale_2` of its expert and half. In layer 1, the gate and up globals differ on 221 of the 256 experts.

`MUSE_SPARK.frozen_expert_slots` declares this layout with `MODELOPT_SIDECARS`, which does not read `input_scale`. Layers 0 and 61 are loaded as bf16 parameters next to the banks, and the EP layer runs them with its bf16 path. The packed bank keeps `down_proj` at 4096 rows, and the wire and DeepEP's buffer take the latent's width from there.

**The trainer's function.** Only the weights are 4-bit, because each expert GEMM dequantizes its bank to bf16 and multiplies bf16 activations. The `input_scale` tensors are for an engine that also quantizes the activations to NVFP4. That engine computes a different function. Neither pinned engine serves this family ([Serving](#serving)).

**Decode on real rows.** Halo's bank was checked on 32 rows of layer 1. They decode to within a relative L2 of 0.092 to 0.098 of the bf16 release's rows, at a cosine of 0.995. The 32 rows are the first four gate and four up rows of expert 0, and the first 16 and 8 down rows of experts 0 and 137. `tests/cpu/models/test_muse_spark_nvfp4_release_decode.py` fetches four of these rows from both releases by HTTP range, which is opt-in (`HALO_TEST_MUSE_SPARK_NVFP4_READS=1`). It checks that their relative L2 is under 0.1 and that swapping the scales between the two halves puts it above 0.14.

**Memory per rank.** The numbers below are computed from the headers:

| | EP8 | EP4 | EP2 |
|---|---|---|---|
| Experts | 56.6 GiB | 113.3 GiB | 226.5 GiB |
| Read before the FSDP2 wrap | 100.0 GiB | 156.7 GiB | 269.9 GiB |

At EP2 a rank needs 269.9 GiB, more than the 267.7 GiB torch reports as one B300's total memory (`nvidia-smi` shows 275,040 MiB). The lazy loader's size check reads torch's figure, so it refuses that share before streaming ([Model loading](../parallelism/expert-parallelism.md#model-loading)). EP4 on one 8-GPU node falls under the [single-domain EP rejection](../parallelism/expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs), so EP4 runs as a 4-GPU job.

**Measured at EP4.** These numbers come from one run of 10 steps on four B300s in one node, using `examples/sft/muse_spark/muse-spark-open-nvfp4-ep4-lora.yaml` with a save at step 7, `save_only_model: false` and the allocator at its default. The 10 steps are within the recipe's 32 warmup steps.

| | Result |
|---|---|
| Load | 39.8 s by `[EP] model load timing`. The size check counted 156.65 GiB against the card's 267.69 GiB. No unexpected or missing key was logged. Every rank planned 364 expert slices and 1,876 whole tensors and kept 60 expert containers packed and 2 in bf16 |
| Memory | 130.46 GiB allocated per rank after the load and the FSDP2 wrap, 162.66 GiB at most during the load. Peak allocated 176.2 to 181.0 GiB; by `nvidia-smi` 198,105 to 201,319 MiB (193.5 to 196.6 GiB) |
| Steps | Loss 0.91 at step 1 and 0.87 at step 10. 563 attended tokens/s per GPU over steps 2 to 10 without step 8, which held the save. 134,086,656 trainable parameters |
| Banks | Each rank's 360 bank buffers (101.25 GiB) had the same checksums after training as before |

This rate can't be compared with the bf16 recipe's 1,020 to 1,030 tokens/s per GPU, because that recipe ran at EP8 on eight GPUs and other rows. Dequantizing takes about 9 s of the 19 s step. That number is arithmetic, not a profile. The fused kernel takes 6.50 ms to dequantize one layer's 64 local experts on a B300, and a step does this across the 60 packed layers, the 8 micro-batches and the three passes (forward, recompute, backward).

**Resume.** The step-7 checkpoint contains the adapter, four optimizer shards, the scheduler and the RNG of each rank (797 MB, no bank). A run resumed from this checkpoint reproduced the 32 micro-batch losses of step 8 bit for bit, but not the gradient norm (0.8133 against 0.8181). The backward on the release is not bit-for-bit reproducible from run to run. A second run from scratch matched the losses of the first one through step 2, but its gradient norm already differed at step 1 (0.6889 against 0.6885). With `full_determinism: true`, two runs from scratch matched each other's losses and gradient norms over all 10 steps, with the same step time.

**Refused on the release** before any weight was read, 18 to 23 s after launch:

- A run without `frozen_quantized_experts` at EP2 was refused off `config.json`, naming the packed experts.
- With the option on at EP2, the size check refused 269.90 GiB against 267.69 GiB before the stream, on both ranks.
- Expert LoRA (`down_proj` among the targets) at EP2 was refused off `config.json`.
- `expert_tensor_parallel_size: 2` at EP2 on four GPUs was refused when the parallelism config was built.

**Limits.**

- Only attention LoRA trains. Expert targets are refused at config time (`frozen_expert_lora_refusal`), because no merge folds a delta into the packed experts and no pinned engine serves the family's adapters.
- You need `use_peft: true` and `expert_parallel_size` ≥ 2, as with every frozen release. By the table above, this release needs 4 or more on B300-class memory. Anything the bf16 release refuses is still refused ([What is refused](#what-is-refused)).
- An attention adapter resumes a Halo run and merges into the NVFP4 release with `merge_peft_adapters.py --streaming`. The attention deltas are folded in, while the packed experts, their scales, `config.json` with its `quantization_config` and `hf_quant_config.json` pass through unchanged. The merged directory loads again under `frozen_quantized_experts`. The merge reads the base the adapter names, so it folds into the NVFP4 release, not the bf16 one.

On the EP4 run's adapter, the streaming merge's plan over the release folds 310 attention tensors, all stored bf16, and touches no packed tensor. Recomputing three of the folded tensors from the adapter file as W + (alpha/r)·B·A reproduces them bit for bit.

`tests/common/muse_spark_release.py` writes a tiny checkpoint in this layout with ModelOpt's max-calibration arithmetic. It has bf16 first and last layers and globals that are not powers of two, in shards or in one unindexed file. The CPU tier runs the frozen path on it, covering the EP layer against stock `MuseSparkMoE` on the decoded weights (grouped and loop paths, output and input gradient), each rank's slice, the refusals and the merge. These GPU tests ran on two B300s, one run each:

- `tests/gpu/parallelism/ep/test_lazy_load_inkling2_frozen.py --family muse_spark` loads the tiny release at EP2. Its loss sits 3.9e-4 from the bf16 reference's, and a training step leaves the banks bit-identical.
- `tests/gpu/trainers/lora/test_lora_frozen_banks_resume.py --family muse_spark` saves an attention adapter and resumes it with losses identical to the uninterrupted run's.
- `tests/gpu/kernels/test_frozen_bank_fused_dequant.py` decodes Spark's two-group gate/up and one-group down banks bit-identical to the eager path.

## LoRA

The recipes target the attention of the text tower with a pattern, `MUSE_SPARK_ATTENTION_TARGETS` (`halo/models/moe/family_specs.py`): `.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)`. A list of bare names would also adapt the vision tower's `q_proj`, `k_proj` and `v_proj`. `"gate_proj"` on its own would name the expert gate, which `split_expert_lora_targets` moves to the native expert adapters.

A PEFT adapter on `pre_expert_proj` or `post_expert_proj` is refused by name, because both are inside the EP layer. Expert names in `lora_target_modules` train native expert adapters, which pass through the post-expert norm like the base weights. No recipe ships them.

## Chat template

The recipes use `jinja-templates/muse-spark/muse-spark-fixed-date.jinja` with `force_chat_template: true`. This is the template from the hub with a single change. The hub's system block writes the day it renders, while this one states a date only from a `current_date` variable, so a row renders the same on any day. `tests/cpu/config/test_muse_spark_fixed_date_template.py` checks that the rest of the template matches the hub's text.

The template reads `reasoning_effort`, so the level column of a row reaches the render. The default is `xhigh` (written `Reasoning strength: 512.`), and a level that is not one of `low`, `medium`, `high` or `xhigh` raises. The hub template is under the Muse Model License, and the text of the license is next to the vendored copy in `tests/common/hub_templates/`.

Every assistant segment starts with `<|start|>assistant to=<recipient><|message|>`. The generation prompt is `<|start|>assistant`, which is what the SFT recipe passes as `assistant_message_template`. The stops when the model is served are `<|end_of_text|>` and `<|eot|>`.

Halo trains a turn as a whole, from its first marker through `<|eot|>`, because it reads `<|eom|>` off the template as a segment closer ([Collators → EOS, pad, and the response template](../data/collators.md#eos-pad-and-the-response-template)). The template emits `<|eom|>` to close the reasoning (`to=self`), a commentary and every tool call except the last one in a turn, and the next segment starts at the marker.

The template raises on tool arguments stored as JSON text, so Halo passes it the parsed mapping. The tokenizer's own pad token is `<|finetune_right_pad|>`.

## What is refused

- **ETP.** Expert TP sums the partial outputs of an expert's intermediate-axis shards after the combine, but the post-expert norm over a partial output is not the norm of the sum. The spec's `expert_tp_refusal` makes `reject_unsupported_model` refuse `expert_tensor_parallel_size` > 1 off `config.json`.
- **CP, TP, PP.** `MuseSparkTextAttention` has no Ulysses wrapper and no TP plan, and `MuseSparkTextModel` has no `PPFamilySpec`, so the load stops at each, naming the module.
- **`text_only_model`.** transformers maps no text-only class for `muse_spark`.
- **The NVFP4 release without `frozen_quantized_experts`, and expert LoRA over it.** `reject_unsupported_model` refuses both off `config.json`, before the process groups ([NVFP4 release](#nvfp4-release)).
- **Online and environmental GRPO.** See [Serving](#serving). Offline GRPO needs no server.
- **Audio rows.** An `audios` column is refused before the load. Muse Spark's `audio_config` is an audio encoder, and
  Halo trains audio only on a checkpoint whose `audio_config` projects raw frames straight into the language model
  ([Dataset Formats → SFT-VLM](../data/dataset-formats.md#sft-vlm)). A row with an `audio` content part and no
  `audios` column raises, naming the part.
- **Image rows.** No row has carried `MuseSparkProcessor`'s pixel inputs through Halo's VLM collator to the vision tower and projector. `resolve_vlm_run` refuses an image run (`images_field`, an image column or image content parts) before the load, for every method with a vision path, because of the spec's `image_rows_refusal`. A text run trains the composite with its towers frozen.

On the release, `expert_tensor_parallel_size: 2`, online GRPO on vLLM, `expert_parallel_size: 4` on one node (the generic single-domain EP rejection) and `context_parallel_size: 2` were each refused 2 to 4 s after the process group formed, before any weight was read.

Halo does not refuse full fine-tuning, but it does not fit on one node. At EP8 it loads, builds the optimizer and then runs out of memory in the first backward ([Measured on the release](#measured-on-the-release)). Halo has no check that sizes a policy against its GPUs before the load.

## Serving

Neither pinned engine registers a Muse Spark class. Both weight-sync clients list `muse_spark` and `muse_spark_text` in `UNSERVABLE_MODEL_TYPES`, so online and environmental GRPO refuse the model from its `config.json`, before the load ([engine table](../infrastructure/rollout-servers.md#which-families-each-engine-serves)). vLLM's Inkling 2 build (`halo:vllm-0.34.0rc1.dev1133`) does register the class, but no client routes the family there.

## Tests

`tests/cpu/models/test_muse_spark_support.py` compares the EP layer to the stock `MuseSparkMoE` at ep1, over the forward, every parameter gradient and the grouped path. In a bf16 block with an fp32 router, it also compares the router's selection, weights and renormalization floor. In bf16, it measures the layer's error against the block at fp64, on the output and every gradient, and that error has to stay within 1.5 times the stock bf16 block's.

The file also uses a stub transport, under DeepEP's own dispatch and combine autograd functions, to show that a rank that received no token reduces the post-expert norm at the same point in the backward as a rank that did.

It also checks the hub keys of the export, every gate above, the LoRA targets and template in the recipes, and that the 64-token batch of a GPU row reaches every rank at EP2 and EP4 in every layer of the tiny model.

On the release tokenizer, which `make seed-hf-cache` downloads, it checks that a reasoning segment, a commentary and both calls of a two-call turn train.

`tests/cpu/parallelism/test_ep_vs_reference_equivalence_cpu.py` runs the roster's comparison on this model.

The tiny family in `TINY_MOE_FAMILIES` (`muse_spark`) puts it on the GPU rows that every EP family runs. Its own rows have the `muse` marker, as do the rows for Muse Glimmer.

`tests/gpu/parallelism/ep/test_ep_family_vs_reference.py --family muse_spark --empty-rank` sends every pick to the experts on rank 0, so rank 1 reduces the norm from an empty receive.

The GPU rows compare the EP model's bf16 gradients against the stock bf16 model's, so a correct layer can't do better than the stock model's own bf16 error allows. At random init, a residual gate lets each normalized sublayer write half the stream. The six-layer tiny model then amplifies the bf16 rounding of each layer until its bf16 gradients point in a different direction than its fp32 gradients. The tiny builder therefore draws the gates at logit -3 (`MUSE_SPARK_GATE_LOGIT`), which is about 5% per sublayer.

A CPU test checks the stock model's bf16 gradients against its fp32 ones, on the batch of the family-vs-reference row. Two other tests check the residual gate. One compares the gate alone with the fp32 gate, bit for bit. The other checks it in the model that the trainer's loader builds, and the logits of that model must equal those of stock `from_pretrained`.

The Spark GPU rows ran on a single 8× B300 node, one run each, on the Spark tree before it merged with Muse Glimmer's. Family-vs-reference at EP2, with and without `--empty-rank`, reached gradient cosines of 0.985 to 0.99995, and the reentrant-recompute rows at `ep1`, `ep_single` and `ep_multi` reached 0.990 or more. The chunked head path, the kernel stack, deterministic expert gradients, the SFT round trip and the mixed-adapter LoRA save and resume also passed. The family-vs-reference, `ep_single` and `ep_multi` rows pass with the fp32 gate patch turned off too, so they test the EP layer. The comparison with stock in [Measured on the release](#measured-on-the-release) tests the gates. The expert-adapter, ep1 and cp2 variants of the LoRA save-and-resume row and the DPO and KTO precompute-resume rows passed in the 1.3.2 [release validation](../infrastructure/ci.md#release-validation) with the tiny builder's gates at logit -3.

`tests/gpu/data/test_family_packing_isolation.py --family muse_spark` packs a row of two documents (48 and 40 tokens) and runs it through the tiny model on the kernel a packed run resolves (FA4 on Blackwell), then again with `--liger` and at `--ep 2`. On B300 in bf16, using the training path (`use_cache=False`), changing document A moved document B by 0.0 in all three cases, and document B's logits equaled those from running it alone. The control without isolation moved document B by 0.17 to 0.18 of its logit scale. Each ran once, and the default row gave the same values on a second run. See the [packing table](../data/collators.md#document-isolation-under-packing) for the mechanism.
