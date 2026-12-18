# Muse Spark

Meta's `MuseSparkForConditionalGeneration` (Muse Spark Open, 822B parameters, 799B of them routed experts) is a composite: a vision tower and an audio tower beside a MoE text tower of 62 layers, each routing to 256 experts with top-8 selection and no shared expert, at hidden 8192. The bf16 release is `meta-models/Muse-Spark-Open-816B-A42B`, gated; its public mirror `unsloth/Muse-Spark-Open-816B-A42B` (revision `49cade7b0c6ed297f0434229ac67eea5f9ae1220`) is what the recipes load. It ships under the Muse Model License.

The composite config's `model_type` is `muse_spark`, the text config's `muse_spark_text`. transformers ships no text-only class for it, so the composite loads whole and its towers stay frozen beside the text tower.

**Status: ran on one 8× B300 node.** Halo trains it with LoRA on the text tower's attention under EP8, for SFT and offline GRPO. Both recipes trained on the release, and the loaded model's forward sat as close to stock transformers' as stock's own attention backends sit to each other ([Measured on the release](#measured-on-the-release)). Per-axis support: [Compatibility matrix](README.md#compatibility-matrix).

## Architecture

- **Router.** `MuseSparkTopkRouter` computes `F.linear(x.float(), W.float())` and multiplies it by `output_multiplier` (0.1768 on the release). It selects top-8 on `sigmoid(logits) + e_score_correction_bias`, gathers the unbiased scores, divides them by their sum plus 1e-15 and scales them by `routed_scaling_factor` (1.0). transformers keeps the router weight and the bias in fp32, and the checkpoint stores both in fp32.
- **Latent.** The router reads the 8192-wide hidden state. `pre_expert_proj` (8192 to 4096) and `pre_expert_norm` take it to `moe_hidden_size`, the width the experts run at, and `post_expert_proj` takes the combined output back. All three are one module per layer, shared by every expert.
- **Experts.** Fused `gate_up_proj [E, 2M, H_moe]` with contiguous gate and up halves, `down_proj [E, H_moe, M]`, SiLU, no bias. The release has `moe_hidden_size` and `moe_intermediate_size` both at 4096, so its shapes cannot tell a transposed `down_proj`; the tiny test model sets them apart.
- **Post-expert norm.** `experts.post_expert_norm`, one `[4096]` weight per layer stored inside the experts container, normalizes each (token, expert) output after `down_proj` and before its routing weight. It scales its input by `1 + w`, rounds to the input dtype and then RMS-normalizes.
- **Attention.** 128 query heads over 16 KV heads, head dim 64, no bias. Q and K pass a weightless RMS norm, Q is scaled by `qk_scale_factor`, and the output passes a per-head weightless norm and a sigmoid gate (`self_attn.gate_proj`) before `o_proj`. Every fourth layer counted from the last (1, 5, …, 61) is full attention without RoPE; the other 46 slide over 2048 tokens with RoPE.
- **Residuals.** Each sublayer joins the stream through a learned gate (`post_attention_residual_gate`, `post_feedforward_residual_gate`) with `alpha^2 + beta^2 = 1`. transformers keeps the gate in fp32 and mixes the stream in fp32; the checkpoint stores it in bf16. Halo's loaders cast it to the run dtype, which holds the stored values exactly, and `apply_muse_spark_patches` (`halo/models/families/muse_spark.py`) upcasts it at use, so alpha, beta and the mix run in fp32 as transformers runs them. On the release, a bf16 mix moved the loss of a 294-token input by +0.010 to +0.052 against stock, depending on the attention backend, and the fp32 mix keeps it within the spread between stock's own backends (one run each). A full save writes the gates in bf16, the release's own dtype.
- **Head.** The logits are multiplied by `output_multiplier` and capped at `final_logit_softcapping` (20). `MuseHeadTransform` declares both, so the chunked log-probs of offline GRPO score what the forward computes.
- **Aux loss.** The forward computes none, and the config has no `router_aux_loss_coef`.

## EP layer

`EPMuseSparkMoELayer` (`halo/distributed/expert_parallel/families/muse_spark.py`) claims `MuseSparkMoE` / `model_type: muse_spark`, `muse_spark_text`. It is the group-limited template at one group with no shared expert and the router's own 1e-15 floor. It computes the router logits in fp32 and multiplies them by the router's `output_multiplier`, so with the router weight kept fp32 it selects and weighs exactly as the stock router does. On the release it routes as the stock router does, bit for bit ([Measured on the release](#measured-on-the-release)).

The wire, the DeepEP buffer and the expert warm-ups run at the latent's width (4096, which needs no wire padding). `pre_expert_proj` and `pre_expert_norm` run before the dispatch, `post_expert_proj` after the combine, and the post-expert norm inside the per-expert FFN on both the grouped and the loop path. The layer holds that norm under an `experts` container of its own, so its key keeps the hub spelling `mlp.experts.post_expert_norm.weight` in every save and needs no rename.

The latent projections and both norms are replicated and FSDP-ignored. Hooks DP-average them with the router by all-reducing from inside the backward, so every rank must run those all-reduces in one order against DeepEP's combine and dispatch backward. The post-expert norm runs where the experts are, so a rank whose experts received no token would take no gradient for it. When it trains, the layer adds a zero term reading it to the expert output, before the combine. Every rank, with tokens or without, then reduces the norm between the combine's backward and the dispatch's. Under LoRA it is frozen and the term is skipped.

The release stores the experts as the default fused layout writes them, so the gathered save, `merge_ep_shards.py` and the lazy loader read them with no per-family code.

Keep `fp32_router: true`, as the recipes do. Without it every loader casts the router weight to the run dtype and the layer routes from rounded values. `e_score_correction_bias` is a buffer and stays fp32 either way. `moe_balancing: auto` resolves to `bias_update` on the EP layers; the recipes set `none`, since attention adapters carry no trained bias.

## Memory and loading

The sizes below are read from the release's safetensors headers; what the runs measured is in [Measured on the release](#measured-on-the-release).

| Part | Size |
|---|---|
| Whole checkpoint | 1531.4 GiB in 65 shards |
| Routed experts | 1488.0 GiB, 24 GiB per layer |
| Everything else | 43.4 GiB (embedding and head 3.1 GiB each, attention 25.2 GiB, latent projections 7.8 GiB, towers 3.8 GiB) |
| Experts per GPU at EP8 | 186.0 GiB |

EP8 is the only size whose bf16 experts fit one node: EP4 would hold 372 GiB of experts per GPU. A full fine-tune of the experts needs at least 372 GiB per GPU at EP8 for the expert weights and their bf16 gradients alone.

At EP8 the lazy loader plans 124 expert slices and 1,876 whole tensors on each rank, with no rename and no tensor left unplanned. Every rank opens all 65 shards, reads its 32 experts' rows of each layer's `gate_up_proj` and `down_proj` (186.0 GiB) and every other tensor whole (43.4 GiB) to its GPU, one tensor at a time in index order, which moves between shards 991 times. That is 229.4 GiB per rank before the FSDP2 wrap shards what sits outside the EP layers, and 1835 GiB read across the eight ranks. The run's loader logged the same plan on every rank, and the `[EP] model load timing` line reports the load.

## Measured on the release

On one 8× B300 node (275,040 MiB per GPU, as `nvidia-smi` reports it), with the recipes as shipped unless a row says otherwise, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and the 65 shards in the host page cache. Each figure comes from one run unless a row gives two. Rows marked "gates in bf16" ran with the residual gates mixed in bf16; the fp32 mix the code runs moves peak allocated memory by under 0.1 GiB and the rate by about 1%.

| Run | Result |
|---|---|
| Load at EP8 (`[EP] model load timing`) | 60.8 s (the node's other loads 55.5 to 66.9 s); stock `from_pretrained` with `device_map="auto"` took 235 s. 198.7 GiB allocated per rank after the load |
| LoRA SFT, `max_length` 4096, unpacked UltraChat, 10 steps (two runs) | about 1,020 to 1,030 attended tokens/s per GPU from step 2; peak 265,363 to 270,173 MiB per GPU. Halo warns after step 1 that peak allocated is 93% of the device; all 10 steps ran |
| LoRA SFT, `packing: true`, `max_length` 4096, 5 steps (two runs) | fits, with 950 to 2,330 MiB free per GPU at the peak; about 473 attended tokens/s per GPU |
| LoRA SFT, `packing: true`, `max_length` 8192 (gates in bf16) | out of memory in step 1's forward, at the post-expert norm's fp32 upcast |
| Offline GRPO on GSM8K completions, 10 steps and 5 (two runs) | trains; peak near 255,000 MiB per GPU |
| Full fine-tune, `use_peft: false`, `max_length` 1024 (gates in bf16) | loads in 63 s, builds AdamWBF16 over 122.9B bf16 parameters per rank, and runs out of memory in the first backward at 264.4 GiB allocated |

UltraChat rows average about 1,360 tokens, so `max_length` alone does not change the unpacked batch: at 8192 it runs as at 4096. Train with LoRA; a full fine-tune needs the experts spread over more GPUs than one node holds.

Against stock transformers, on the model Halo's loader built at EP8 with LoRA B at zero:

- **Router.** Each EP layer's picks and weights equal the stock router module's on the same input, bit for bit, at layers 0, 31 and 61, on all 294 tokens of a reference input and on FA4, SDPA and FA2.
- **Forward.** On that input the loss sits +0.0005 (FA4), -0.0022 (SDPA) and +0.0148 (FA2) from stock's on the same backend; stock's own backends spread over 0.024.
- **Training batch.** On the 64 micro-batches of the SFT recipe's first step, the per-micro-batch loss sits 0.0033 RMS from stock's (worst 0.0112).

## NVFP4 release

`unsloth/Muse-Spark-Open-816B-A42B-NVFP4` (revision `fc6908f53c6882d4ec48fca5ba144e41d21e1f92`, public, 127 shards, 496.4 GiB) is a ModelOpt NVFP4 export of the same weights. Its `config.json` declares `quant_method: modelopt`, which transformers 5.26.0 skips with a warning, and no transformers conversion dequantizes the family's experts. So Halo loads it only through [frozen expert banks](../optimization/low-precision-moe-kernels.md#frozen-expert-banks): adapters on the text tower's attention over the packed experts.

**Layout**, read from the safetensors headers. Only the routed experts of layers 1 to 60 are packed. Layers 0 and 61 keep bf16 banks, and every other tensor keeps the bf16 release's name, dtype and shape.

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

An element is its E2M1 code times its block scale times the `weight_scale_2` of its expert and half. In layer 1 the gate and up globals differ on 221 of 256 experts.

`MUSE_SPARK.frozen_expert_slots` declares this layout with `MODELOPT_SIDECARS`, which leaves `input_scale` unread. Layers 0 and 61 load as bf16 parameters beside the banks, and the EP layer runs them on its bf16 path. The wire and DeepEP's buffer take the latent's width from `down_proj`, whose rows a packed bank keeps (4096).

**The trainer's function.** Each expert GEMM dequantizes its bank to bf16 and multiplies bf16 activations: the weights are 4-bit, the activations are not. The `input_scale` tensors serve an engine that also quantizes the activations to NVFP4, which computes another function. Neither pinned engine serves the family ([Serving](#serving)).

**Decode on real rows.** On layer 1, Halo's bank decodes 32 rows to within relative L2 0.092 to 0.098 of the bf16 release's rows, cosine 0.995: the first four gate and four up rows of expert 0, and the first 16 and 8 down rows of experts 0 and 137. `tests/cpu/models/test_muse_spark_nvfp4_release_decode.py` reads four of those rows from both releases by HTTP range (opt-in: `HALO_TEST_MUSE_SPARK_NVFP4_READS=1`). It holds them under 0.1, and holds the two halves' scales swapped above 0.14.

**Memory per rank**, computed from the headers:

| | EP8 | EP4 | EP2 |
|---|---|---|---|
| Experts | 56.6 GiB | 113.3 GiB | 226.5 GiB |
| Read before the FSDP2 wrap | 100.0 GiB | 156.7 GiB | 269.9 GiB |

At EP2 a rank's 269.9 GiB is more than one B300's total memory as torch reports it, 267.7 GiB (`nvidia-smi` shows 275,040 MiB), which is what the lazy loader's size check reads, so it refuses that share before it streams ([Model loading](../parallelism/expert-parallelism.md#model-loading)). EP4 on one 8-GPU node is the [single-domain EP rejection](../parallelism/expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs), so EP4 runs as a 4-GPU job.

**Measured at EP4**, on four B300s of one node, one run of 10 steps: `examples/sft/muse_spark/muse-spark-open-nvfp4-ep4-lora.yaml` with a save at step 7 and `save_only_model: false`, the allocator at its default. The 10 steps sit inside the recipe's 32 warmup steps.

| | Result |
|---|---|
| Load | Every rank planned 364 expert slices and 1,876 whole tensors, kept 60 expert containers packed and 2 in bf16, and logged no unexpected or missing key. The size check counted 156.65 GiB against the card's 267.69 GiB. `[EP] model load timing`: 39.8 s |
| Memory | 130.46 GiB allocated per rank after the load and the FSDP2 wrap, 162.66 GiB at most during the load. Peak allocated 176.2 to 181.0 GiB; by `nvidia-smi` 198,105 to 201,319 MiB (193.5 to 196.6 GiB) |
| Steps | Loss 0.91 at step 1 and 0.87 at step 10. 563 attended tokens/s per GPU over steps 2 to 10 without step 8, which held the save. 134,086,656 trainable parameters |
| Banks | Each rank's 360 bank buffers (101.25 GiB) had the same checksums after training as before |

The bf16 recipe's 1,020 to 1,030 tokens/s per GPU ran at EP8 on eight GPUs and other rows, so it is no baseline for this rate. The fused kernel takes 6.50 ms to dequantize one layer's 64 local experts on a B300. Over 60 packed layers, 8 micro-batches and three passes (forward, recompute, backward) that comes to about 9 s of a 19 s step, by arithmetic, not a profile.

**Resume.** The step-7 checkpoint holds the adapter, four optimizer shards, the scheduler and each rank's RNG (797 MB, no bank). A run resumed from it repeated step 8's 32 micro-batch losses bit for bit, but not its gradient norm (0.8133 against 0.8181). The backward on the release does not repeat bit for bit from run to run: a second run from scratch matched the first one's losses through step 2 and already differed at step 1's gradient norm (0.6889 against 0.6885). With `full_determinism: true`, two runs from scratch matched each other's losses and gradient norms over all 10 steps, at the same step time.

**Refused on the release**, each before any weight was read, 18 to 23 s after launch:

- Without `frozen_quantized_experts`, at EP2: refused off `config.json`, naming the packed experts.
- At EP2 with the option on: the size check refused 269.90 GiB against 267.69 GiB before the stream, on both ranks.
- Expert LoRA (`down_proj` among the targets), at EP2: refused off `config.json`.
- `expert_tensor_parallel_size: 2` at EP2 on four GPUs: refused when the parallelism config was built.

**Limits.**

- Attention LoRA only. Expert targets are refused at config time (`frozen_expert_lora_refusal`): no merge folds a delta into the packed experts and no pinned engine serves the family's adapters.
- `use_peft: true` and `expert_parallel_size` ≥ 2, as for every frozen release; by the table above the release needs 4 or more on B300-class memory. What the bf16 release refuses stays refused ([What is refused](#what-is-refused)).
- An attention adapter resumes a Halo run and merges into the NVFP4 release with `merge_peft_adapters.py --streaming`. The attention deltas fold. The packed experts, their scales, `config.json` with its `quantization_config` and `hf_quant_config.json` pass through unchanged, and the merged directory loads again under `frozen_quantized_experts`. The merge reads the base the adapter names, so it folds into the NVFP4 release, not the bf16 one.

On the EP4 run's adapter, the streaming merge's plan over the release folds 310 attention tensors, all stored bf16, and touches no packed tensor. Three of the folded tensors, recomputed from the adapter file as W + (alpha/r)·B·A, match bit for bit.

`tests/common/muse_spark_release.py` writes a tiny checkpoint in this layout with ModelOpt's max-calibration arithmetic: bf16 first and last layers, globals that are no power of two, in shards or in one unindexed file. The CPU tier runs the frozen path on it: the EP layer against stock `MuseSparkMoE` on the decoded weights (grouped and loop paths, output and input gradient), each rank's slice, the refusals and the merge. On two B300s, one run each:

- `tests/gpu/parallelism/ep/test_lazy_load_inkling2_frozen.py --family muse_spark` loads the tiny release at EP2. Its loss sits 3.9e-4 from the bf16 reference's, and a training step leaves the banks bit-identical.
- `tests/gpu/trainers/lora/test_lora_frozen_banks_resume.py --family muse_spark` saves an attention adapter and resumes it with losses identical to the uninterrupted run's.
- `tests/gpu/kernels/test_frozen_bank_fused_dequant.py` decodes Spark's two-group gate/up and one-group down banks bit-identical to the eager path.

## LoRA

The recipes target the text tower's attention by pattern, `MUSE_SPARK_ATTENTION_TARGETS` (`halo/models/moe/family_specs.py`): `.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)`. A list of bare names would also adapt the vision tower's `q_proj`, `k_proj` and `v_proj`, and `"gate_proj"` alone names the expert gate, which `split_expert_lora_targets` moves to the native expert adapters. `pre_expert_proj` and `post_expert_proj` sit inside the EP layer, where a PEFT adapter is refused by name. Expert names in `lora_target_modules` train native expert adapters, which pass through the post-expert norm like the base weights; no recipe ships them.

## Chat template

The recipes pin `jinja-templates/muse-spark/muse-spark-fixed-date.jinja` with `force_chat_template: true`. It is the hub template with one change: its system block states a date only from a `current_date` variable, where the hub's writes the day it renders, so a row renders alike on any day. `tests/cpu/config/test_muse_spark_fixed_date_template.py` holds it to the hub's text everywhere else. The template reads `reasoning_effort` (default `xhigh`, written `Reasoning strength: 512.`), so a row's level column reaches the render; a level other than `low`, `medium`, `high` or `xhigh` raises. The hub template ships under the Muse Model License, whose text sits beside the vendored copy in `tests/common/hub_templates/`.

Every assistant segment opens `<|start|>assistant to=<recipient><|message|>`, and the generation prompt is `<|start|>assistant`, which the SFT recipe passes as `assistant_message_template`. The served stops are `<|end_of_text|>` and `<|eot|>`. The template closes the reasoning (`to=self`), a commentary and every tool call but a turn's last with `<|eom|>`, the next segment opening at the marker. Halo reads `<|eom|>` off the template as a segment closer, so a turn trains whole, from its first marker through `<|eot|>` ([Collators → EOS, pad, and the response template](../data/collators.md#eos-pad-and-the-response-template)). The template raises on tool arguments stored as JSON text, so Halo passes it the parsed mapping. The tokenizer's own pad is `<|finetune_right_pad|>`.

## What is refused

- **ETP.** Expert TP sums the partial outputs of an expert's intermediate-axis shards after the combine, and the post-expert norm over a partial output is not the norm of the sum. The spec's `expert_tp_refusal` makes `reject_unsupported_model` refuse `expert_tensor_parallel_size` > 1 off `config.json`.
- **CP, TP, PP.** No Ulysses wrapper and no TP plan covers `MuseSparkTextAttention`, and no `PPFamilySpec` covers `MuseSparkTextModel`; the load stops on each, naming the module.
- **`text_only_model`.** transformers maps no text-only class for `muse_spark`.
- **The NVFP4 release without `frozen_quantized_experts`, and expert LoRA over it.** `reject_unsupported_model` refuses both off `config.json`, before the process groups ([NVFP4 release](#nvfp4-release)).
- **Online and environmental GRPO.** See [Serving](#serving). Offline GRPO needs no server.
- **Audio rows.** Halo's collators feed no audio to a processor, so a row with an `audio` content part raises, naming the part.
- **Image rows.** No row has carried `MuseSparkProcessor`'s pixel inputs through Halo's VLM collator to the vision tower and projector. The spec's `image_rows_refusal` makes `resolve_vlm_run` refuse an image run (`images_field`, an image column or image content parts) before the load, for every method with a vision path; a text run trains the composite with its towers frozen.

On the release, `expert_tensor_parallel_size: 2`, online GRPO on vLLM, `expert_parallel_size: 4` on one node (the generic single-domain EP rejection) and `context_parallel_size: 2` were each refused 2 to 4 s after the process group formed, before any weight was read.

Full fine-tuning is not refused, and it does not fit one node: at EP8 it loads, builds the optimizer and runs out of memory in the first backward ([Measured on the release](#measured-on-the-release)). Halo has no check that sizes a policy against its GPUs before the load.

## Serving

Neither pinned engine registers a Muse Spark class: `UNSERVABLE_MODEL_TYPES` on both weight-sync clients lists `muse_spark` and `muse_spark_text`, so online and environmental GRPO refuse off `config.json` before the load ([engine table](../infrastructure/rollout-servers.md#which-families-each-engine-serves)). vLLM's Inkling 2 build (`halo:vllm-0.34.0rc1.dev1133`) registers the class, but no client routes the family there.

## Tests

`tests/cpu/models/test_muse_spark_support.py` holds the EP layer to the stock `MuseSparkMoE` at ep1: forward, every parameter gradient and the grouped path. In a bf16 block with an fp32 router, it checks the router's selection, weights and renormalization floor. In bf16, the layer's error against the block at fp64 stays within 1.5 times the stock bf16 block's, on the output and every gradient. A stub transport under DeepEP's own dispatch and combine autograd functions shows a rank that received no token reducing the post-expert norm at the same point of the backward as one that did. The file also checks the export's hub keys, every gate above, the recipes' LoRA targets and template, and that a GPU row's 64-token batch reaches every rank at EP2 and EP4 in every layer of the tiny model. On the release tokenizer, which `make seed-hf-cache` fetches, it checks that a reasoning segment, a commentary and both calls of a two-call turn train. `tests/cpu/parallelism/test_ep_vs_reference_equivalence_cpu.py` runs the roster's comparison on it. The tiny family in `TINY_MOE_FAMILIES` (`muse_spark`) puts it on the GPU rows every EP family runs; its own rows carry the `muse` marker, as Muse Glimmer's do. `tests/gpu/parallelism/ep/test_ep_family_vs_reference.py --family muse_spark --empty-rank` sends every pick to rank 0's experts, so rank 1 reduces the norm from an empty receive.

The GPU rows compare the EP model's bf16 gradients with the stock bf16 model's, so the stock model's own bf16 error bounds what a correct layer reaches. At random init a residual gate lets each normalized sublayer write half the stream, and the six-layer tiny model then amplifies each layer's bf16 rounding until its bf16 gradients point elsewhere than its fp32 ones. The tiny builder draws the gates at logit -3 (`MUSE_SPARK_GATE_LOGIT`, about 5% per sublayer), and a CPU test holds the stock model's bf16 gradients to its fp32 ones on the family-vs-reference row's batch. Two more check the residual gate: alone, against the fp32 gate bit for bit, and in the model the trainer's loader builds, whose logits must equal stock `from_pretrained`'s.

Spark's GPU rows ran on one 8× B300 node, one run each, on the Spark tree before it merged with Muse Glimmer's. Family-vs-reference at EP2, with and without `--empty-rank`, reached gradient cosines of 0.985 to 0.99995, and the reentrant-recompute rows at `ep1`, `ep_single` and `ep_multi` 0.990 or more. The chunked head path, the kernel stack, deterministic expert gradients, the SFT round trip and the mixed-adapter LoRA save and resume passed too. The family-vs-reference, `ep_single` and `ep_multi` rows failed on gradient direction before the tiny builder drew the gates at logit -3. They pass with the fp32 gate patch turned off as well, so they test the EP layer; the comparison with stock in [Measured on the release](#measured-on-the-release) tests the gates. The expert-adapter, ep1 and cp2 variants of the LoRA save-and-resume row and the DPO and KTO precompute-resume rows passed before the tiny builder changed and have not run since.

`tests/gpu/data/test_family_packing_isolation.py --family muse_spark` runs a row of two packed documents (48 and 40 tokens) through the tiny model on the kernel a packed run resolves (FA4 on Blackwell), and again with `--liger` and at `--ep 2`. On B300 in bf16, on the training path (`use_cache=False`), changing document A moved document B by 0.0 in all three, and document B's logits equaled its logits alone. The control without isolation moved document B by 0.17 to 0.18 of its logit scale. Each ran once, and the default row gave the same values on a second run. The mechanism is in the [packing table](../data/collators.md#document-isolation-under-packing).
