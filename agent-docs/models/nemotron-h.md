# Nemotron-H

The composite's `model_type` is `nemotron_h_omni` (`NemotronH_Omni_Reasoning_V3`, the release `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`). It wraps the text tower `nemotron_h` (`NemotronHForCausalLM`), and both are native in transformers ([the image's pin](../infrastructure/docker.md#image-matrix)). The text tower has 120.7B parameters, 112.7B of them routed experts. There is also a 0.84B vision tower and connector and a 2.9B multi-token head (`mtp.*`), which [`mtp_loss_weight`](#mtp-head) builds and a stock class does not. The text tower has 88 layers: 40 Mamba-2, 40 MoE and 8 attention. A MoE layer routes 512 gateless experts at top-22 beside one shared expert, through a 1024-wide latent that it projects into from hidden 4096 and back out of. The vision tower is C-RADIO, with 32 layers and 16 heads at head_dim 80.

Nemotron 3.5 Lightning (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`) is the text class on its own, with no composite around it and no latent ([Lightning](#lightning)). Elsewhere on this page "the release" means Super VL.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support.

## Status

The release was trained in Halo at `ep8` on 8× B300, with real weights and text, reentrant checkpointing and FA4. The results below come from `models/test_nemotron_h_real_checkpoint.py`, the shipped recipes and the variants listed in [Memory](#memory):

- **Recipes:** the full fine-tune ran at 8,192 tokens (20 steps) and 32,000 (5), frozen experts at 50,000 (5) and LoRA at 16,384 (10). SMPO (5), offline GRPO (5) and images on the composite (5) also ran, and images ran again with half the rows text-only (5). [Memory](#memory) has their figures.
- **Load:** the lazy route loads the release cut to 9 layers at a peak host RSS of about 10 GiB per rank. The EP loss at that cut lands within 4e-4 of one rank's.
- **Packed rows:** at the cut, a document's mean logit gap against itself alone is at most 5.49e-5 with the markers and 1.13 without them. The figure with the markers covers the three texts the row has read, with no position past its bar.
- **Resume:** it is exact at the 9-layer cut, with loss delta 0, equal final weights, bit-exact optimizer state and no warm restart.
- **Exports:** both routes match the release byte for byte, at the 9-layer cut (with an NLL gap of at most 6e-5 on reload) and at full depth. At full depth, the text-only route holds 41,643 tensors and the composite route holds 42,101 (the release's 42,037 plus 64 `lambda1`), each with an NLL gap of 0.0013. `reattach_vision_tower.py` turns the text-only export back into the release's 43,079 tensors with no `config.json` difference.
- **Adapters:** the folded export of the LoRA recipe differs from the release on its targets and the moved bias only (41,112 tensors, 531 identical). It loads and generates in stock transformers and scores an NLL of 2.03296 against 2.03301. `merge_peft_adapters.py` merges attention and Mamba adapters byte for byte the same with `--trust_remote_code` on or off, changing 152 tensors of the release (80 Mamba, 32 attention and 40 bias). It refuses an adapter that holds expert LoRA ([LoRA](#lora)).

These rows leave four points open:

- **Length of run:** each run did 5 to 20 steps, and no run has trained the release to a quality metric, so a step's loss is all they say about training.
- **Serving:** both engines have served an untrained reattached export on one image prompt and one text prompt ([Checkpoints and serving](#checkpoints-and-serving)). Engine sync is still refused ([RL weight sync](#rl-weight-sync)).
- **Mixed rows:** image and text rows ran at `ep8` on the release without a hang, though only tiny rows show that the
  tower trains on them.
- **Other axes:** pure ETP and EP+ETP have run on tiny models only. Pipeline parallelism ran Super VL's text tower for 13 steps with GC on.

## Lightning

The release is `NemotronHForCausalLM` itself (`model_type` `nemotron_h`), a plain bf16 checkpoint with no vision tower, no `auto_map` and its router bias in fp32. The tower has 31.6B parameters, 29.4B of them routed experts, plus a 1.3B multi-token head (`mtp.*`), which [`mtp_loss_weight`](#mtp-head) builds and a stock class does not. It has 52 layers: 23 Mamba-2, 23 MoE and 6 attention. A MoE layer routes 128 gateless experts at top-6 plus one shared expert with no latent, so the experts and the wire run at hidden 2688, which DeepEP pads to 2816. `ep8` holds 16 experts per rank.

The family's layers, balancing and refused modes below apply, but these are different:

- **Load:** it loads natively, with its keys at the root and no `text_only_model` to set. Upstream's ignore list drops the 270 `mtp.*` keys. On a tiny copy of the layout, each rank's lazy load holds what `from_pretrained` does.
- **Rows:** they are text only, as the release has no vision tower.
- **Size:** the model is 63 GB gathered by arithmetic, and a full fine-tune at `ep8` holds about 40 GB static per GPU. Super VL is too large for FSDP2 alone and this model is not, although FSDP2 alone has not run on these weights. The figures under [EP layer](#ep-layer), [Memory](#memory) and HSDP below are Super VL's.
- **Time-step limit:** the config declares none ([Mamba layers](#mamba-layers)).
- **Recipes:** SFT has the full fine-tune `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-full.yaml`, with the LoRA `nemotron-3.5-lightning-ep8-lora.yaml` and the [MTP head](#mtp-head) fit `nemotron-3.5-lightning-mtp-head-only.yaml` beside it. SMPO and DPO are in `examples/preference/nemotron_h/`, and offline GRPO in `examples/grpo/offline/nemotron_h/`. DPO is a full fine-tune with `precompute_ref_log_probs`, and the LoRA recipe folds its expert adapters at every save (`merge_expert_lora_on_save`).
- **Export:** it writes the release's own `config.json` with this run's changes. That file has no `auto_map`, so there are no modules to copy ([Exported `config.json`](../reference/checkpoints.md#exported-configjson)). `layers_block_type` keeps `mamba` and `attention`, the spellings SGLang's config class requires, and no `time_step_limit` is written, so the file holds no JSON float tag. vLLM's and SGLang's config readers parse the file, but SGLang's rejects transformers' `linear_attention` and `full_attention` spellings. Stock `from_pretrained` reloads a tiny copy's export to the release's tensors and logits. A depth cut writes its layer list in transformers' spelling, which SGLang rejects, so serve a full-depth export.
- **Head:** a run with no `mtp_loss_weight` exports no `mtp.*`, and `reattach_vision_tower.py` cannot restore it, as the script needs a composite base to start from. A run that trains the [head](#mtp-head) writes the release's 270 keys.

Runs on the real weights gave these results:

- **Load and rows at a cut:** at `ep8`, the lazy load peaks at 4.1 GiB of host RSS, with every MoE layer EP-wrapped and FA4 selected. At 9 layers, `ep8` differs from one rank by 2.9e-3 in loss, less than bf16 differs from fp32 on one rank (5.2e-3). A packed document is within 3.9e-6 of itself when run alone (1.01 without `seq_idx`).
- **Exports:** the full 52-layer export holds 6,243 keys, the release's 6,513 minus `mtp.*`, each byte-identical to the release, with an identical `config.json`. The NLL gap is 0.0042, and the export takes 59 GiB on disk.
- **Resume:** it is exact at a 9-layer cut, with a loss difference of 0.0 and final weights at rel L2 0.0.
- **Throughput per block kind:** forward and backward at 8,192 tokens run 10,694 tok/s per rank at `ep8`. Mamba takes 58.0%, MoE 36.2%, attention 3.2% and the head 2.6%.
- **Recipe, memory and tok/s:** a 20-step run at `ep8` and `max_length` 8,192 reaches 9,986 tok/s per rank with the optimizer and reduce, at 6.53 s a step, 47.4–47.9 GiB peak allocated and 55–60 GB reserved.
- **Serving:** vLLM and SGLang each started an untrained export with the cookbook's flags and answered one text prompt.

On 8× H200 (the 1.3.0rc2 Hopper image), the LoRA, SMPO, DPO and offline GRPO recipes each ran 20 steps at `ep8`. SFT uses FA3, and the preference and offline GRPO scripts use SDPA, which the load runs without its cuDNN backend. The image's cuDNN 9.19 predates the fix for Hopper's NaN query gradient, so the start log says `cuDNN SDPA is off` ([cuDNN SDPA guard](../optimization/flash-attention.md#known-issues)). The LoRA run used the first 24,000 UltraChat rows, SMPO the first 4,096 Tulu-3 rows and DPO the first 2,048. Offline GRPO used 1,400 GSM8K prompts with four completions each, sampled from the release on vLLM and scored with the `accuracy` term. Peak allocated and reserved are rank 0's (`enable_efficiency_metrics`), and the last column is what `nvidia-smi` showed in use across the eight GPUs:

| Recipe | Attention | Loss, first → last | tok/s per rank | Peak allocated | Reserved | In use |
|---|---|---|---|---|---|---|
| LoRA SFT, 16,384 tokens packed | FA3 | 1.323 → 0.956 | 6,870 | 35.3 GiB | 55.6 GiB | 56–66 GiB |
| SMPO | SDPA | 3.784 → 1.722 | 1,667 | 47.4 GiB | 58.6 GiB | 53–63 GiB |
| DPO, precomputed reference | SDPA | 0.693 → 0.590 | 2,104 | 49.8 GiB | 64.4 GiB | 59–88 GiB |
| Offline GRPO | SDPA | 0.035 → −0.029 | 1,004 | 42.0 GiB | 44.5 GiB | 44–48 GiB |

Every grad norm was finite. As a reload check, the LoRA run's folded save (6,243 tensors, 58.8 GiB) loads in stock transformers as `NemotronHForCausalLM` with no missing or unexpected keys and generates. On 32 UltraChat test rows its NLL is 1.205, against 1.521 for the release, so the training reached the export. The fold itself has not been compared against the live adapter model on Lightning. The release answers most GSM8K prompts the same way four times, so 1,201 of the 1,400 groups tie and give no advantage.

On 8× B300, measured with transformers 5.24.1 on the 1.3.0rc2 Blackwell image, the LoRA, SMPO and DPO recipes each ran 20 steps at `ep8` on the same rows, and all three resolve to FA4.

| Recipe | Attention | Loss, first → last | tok/s per rank | Peak allocated | Reserved | In use |
|---|---|---|---|---|---|---|
| LoRA SFT, 16,384 tokens packed | FA4 | 1.323 → 0.956 | 10,100 | 35.3 GiB | 55.2 GiB | 52–62 GiB |
| SMPO | FA4 | 3.788 → 1.737 | 2,234 | 47.3 GiB | 58.3 GiB | 54–63 GiB |
| DPO, precomputed reference | FA4 | 0.693 → 0.585 | 3,004 | 49.8 GiB | 64.3 GiB | 60–89 GiB |

Every grad norm was finite. The folded save of a 20-step LoRA run is bit-identical to folding the run's saved adapter onto the release for the 5,888 expert tensors, the 23 router biases and the 262 untouched tensors, and within 4.9e-4 for the 70 PEFT-folded projections.

## Methods

- **SFT:** full fine-tuning or LoRA. Text takes `text_only_model: true` on Super VL, as the recipes do, and images take the composite.
- **SMPO:** text or images.
- **Offline GRPO:** text, on either class. It needs no server ([Offline GRPO](../training-methods/grpo/offline.md)).
- **DPO, KTO:** text, as a full fine-tune with `precompute_ref_log_probs`. A frozen reference holds the whole model unsharded on every GPU, 241 GB on Super VL and 63 GB on Lightning. Image rows are refused before the load (`refuses_trl_image_rows`).
- **Self-distillation:** text or images. **Teacher distillation:** a frozen teacher this size leaves no room for a student on a B300.
- **Online and async GRPO, online SDPG:** refused ([RL weight sync](#rl-weight-sync)).
- **Reward, classification, embedding:** transformers has no sequence-classification class for this family, so
  there is no row.

## Mamba layers

`apply_nemotron_h_patches` (`halo/models/families/nemotron_h.py`) replaces upstream's module-level scan and leaves the mixer's forward in place:

- **Per-group scan.** The scan shares B and C across a group's heads, which upstream copies per head. Its output matches upstream's to 1e-7. On one layer and one GPU at 8,192 tokens it takes 31.8 ms against 34.7 ms and uses 5.23 GiB of scan memory against 8.29 GiB, which is about 1.05× faster per step by arithmetic. Autocast is disabled inside it, since it would run this fp32 body in bf16.
- **Documents.** A row holding several documents scans each from a zero state, with its chunks counted from its first token. Documents share a padded batch while it costs at most 1.25× their tokens.
- **No fused kernel.** The patch pins `mamba2_split_conv1d_scan_combined` off, so a later `mamba-ssm` install cannot read `in_proj` and `out_proj` past their adapters or refuse `seq_idx`.
- **Radio's `lambda1`.** It stays a buffer at 1.0, since the release stores none and neither engine reads one, so a trained value would be served as 1.0.

The mixer takes the config's `time_step_limit` unchanged. Super VL declares (0, inf) and Lightning declares nothing, so the class default (0, inf) applies. Both engines run their prefill at (0, inf) without reading the field. Clamping at `time_step_min` 0.001 would not match them. In four of Super VL's Mamba layers on 8,192 tokens, 11–20% of the time steps fall below that floor, and the outputs of a layer under the two clamps differ by 0.6–5.7% rel L2. On real text, with the same weights and one run per length, the loss with the floor is 0.05–0.09 nats higher on Super VL from 8k to 50k tokens and 0.11 higher on Lightning at 8k.

The conv calls `causal_conv1d`, which accepts `seq_idx` on CUDA. Under reentrant checkpointing at `conv_dim` 10240 it ran without a fault, at +37% on a Mamba layer.

**Throughput.** The scan is the bottleneck. At `ep8` on 8× B300, the tower's forward and backward alone, with no optimizer or FSDP2 reduce, stay flat with length:

| Tokens per rank | Experts | tok/s per rank | Step |
|---:|---|---:|---:|
| 8,192 | trained | 3,226 | 2.54 s |
| 16,384 | frozen | 3,336 | 4.91 s |
| 32,768 | frozen | 3,223 | 10.17 s |
| 50,000 | frozen | 3,272 | 15.28 s |

![A forward and backward at EP8 and 8,192 tokens per rank, split by block kind: Super VL takes 2.54 s at 3,226 tok/s per rank, 64.8% Mamba and 32.6% MoE; Lightning takes 0.766 s at 10,694 tok/s per rank, 58.0% Mamba and 36.2% MoE; attention and the head take the rest](../assets/benchmarks/nemotron_block_time.png)

At 8,192 the Mamba layers take 64.8% of that step, MoE 32.6%, attention 1.6% and the head 1.0%. The scan runs in fp32, and a full-precision fp32 GEMM runs at about 69 TFLOP/s against about 1,400 TFLOP/s sustained in bf16 (measured on one B300, [GPU Training Theory, The arithmetic rate](../reference/gpu-training-theory.md#the-arithmetic-rate)). No native scan kernel is shipped. TF32 would take the step to 1.13× of upstream's body at 3e-4 output error per layer, and it is not enabled. MFU costs a Mamba layer by its parameters (`6N`), with no term for the scan, so a low MFU here reflects the scan. A whole training step adds the optimizer and the reduce, and [Memory](#memory) gives those rates.

## EP layer

`EPNemotronHMoELayer` (`halo/distributed/expert_parallel/families/nemotron_h.py`) subclasses `EPGroupLimitedMoELayerBase`:

- **Wire.** The latent moves between ranks, so `fc1_latent_proj` and `fc2_latent_proj` stay replicated around the dispatch. Routing is computed from the hidden state, in fp32 from the router's bf16 weight.
- **Experts.** `up_proj` and `down_proj` with no gate use the grouped kernel, two calls per layer. Autocast is disabled around it, because it would return `relu2` in fp32 and `grouped_mm` does not cast back. Keep `use_grouped_gemm` on: the stock per-expert loop's backward takes 2.0–2.2 s per layer at every length, against 14 ms grouped at 8,192.
- **Layouts.** `ep8` is the production shape on 8 GPUs, with 64 experts per rank. `ep4` on 8 GPUs is rejected by the [single-domain rule](../parallelism/README.md#supported-combinations). By arithmetic, `ep2` fits LoRA only. A dispatch that crosses NVLink domains is bounded by the [DeepEP token ceiling](../infrastructure/deepep.md#dispatch-token-ceiling). Pure ETP and EP+ETP (`up_proj` split on its intermediate axis) run on tiny models. On one node, EP+ETP's expert share is the same as `ep8`'s.

FSDP2 alone, at its default ZeRO-2 analog, cannot hold the model, which takes about 241 GB gathered plus 93 GB of sharded gradients and moments per GPU.

## Memory

The recipes were measured at `ep8` on 8× B300 under reentrant checkpointing, at the lengths below. Size a run by reserved memory against the 287.4 GB (267.7 GiB) that a B300's driver reports (NVIDIA lists 288 GB). Reserved memory varies by rank, so each cell shows the range across ranks. The tok/s is per rank and includes the optimizer and the FSDP2 reduce.

| Recipe | Tokens per rank | tok/s per rank | Peak allocated | Reserved |
|---|---:|---:|---:|---:|
| LoRA | 16,384 | 3,000 | 92–94 GB | 118–165 GB |
| Full fine-tune | 8,192 | 3,054 | 168–169 GB | 185–202 GB |
| Full fine-tune, `--max_length=32000` | about 31,700 | 3,221 | 227–235 GB | 268–283 GB |
| Frozen experts, `--max_length=50000` | about 48,800 | 3,246 | 188–194 GB | 241–283 GB |
| Full fine-tune on images (the cookbook's recipe) | about 6,790 | 3,198 | 168 GB | 184–188 GB |
| The same recipe, half the rows text-only | | 3,166 | 168 GB | 183–186 GB |
| SMPO, full pairs | 2 × 4,096 | | 170 GB | 178–184 GB |
| SMPO, its Tulu rows | up to 2 × 4,096 | | 157–161 GB | 165–170 GB |
| Offline GRPO | the recipe's rows | | 164–165 GB | 169–179 GB |

![Peak allocated and reserved memory per GPU for each recipe against a line at 288 GB, NVIDIA's figure for the device: LoRA reserves 118–165 GB, the full fine-tune at 8,192 tokens 185–202 GB, the 32,000-token and frozen 50,000-token rows reach 283 GB, and Lightning's full fine-tune reserves 55–60 GB](../assets/benchmarks/nemotron_memory.png)

The full fine-tune at 8,192 takes 21.28 s a step over 20 steps. The 32,000 and frozen 50,000 rows are at the limit, with 283 GB reserved on their top ranks against the 287.4 GB the driver reports, and no run at a greater length has been measured. The frozen run uses `freeze_layers_patterns` with `*.mixer.up_proj` and `*.mixer.down_proj`, leaving 7.93B trainable parameters.

The tower's forward and backward alone, with frozen experts and no optimizer state, take this much at exact lengths:

| Tokens per rank | Peak allocated | Reserved |
|---:|---:|---:|
| 16,384 | 96 GB | 108–127 GB |
| 32,768 | 148 GB | 173–214 GB |
| 50,000 | 202 GB | 239–281 GB |

The figures in this paragraph are computed, with no measured row behind them. At `ep8`, a full fine-tune uses 150 GB static per GPU, 65 GB with frozen experts, and LoRA at r=32 uses 51 GB. At `ep4` on 4 GPUs, LoRA uses 84 GB static and a full fine-tune uses 269 GB, which does not fit. Without checkpointing, a token uses about 66 MB, so a rank can fit about 1,650 tokens. A full fine-tune at `ep8` needs more memory than an H100 or H200 has.

On disk, the text-only export is 241 GB, the composite export 244 GB and the reattached export 249 GB. The LoRA recipe's folded save is 251 GB with its adapter state, and a plain adapter save is 115 MB. A full resume checkpoint comes to about 725 GB by arithmetic. An eager load holds about 249 GB of host RAM per rank, so stay on the lazy path (`ep_lazy_loading`).

## Rows

- **Packing and padding-free:** the collators emit `seq_idx` and `cu_seq_lens`, so each document is processed as if it were alone. Measured on one Mamba layer at 8,192 tokens, 16 × 512 documents cost 1.2× the scan of a single document and 64 × 128 cost 1.9×.
- **Padded rows:** the text path pads right, but an image batch keeps the processor's left padding. The scan reads the attention mask, so each row scores as it does alone.
- **Tree packing:** it is refused, as tree packing admits only the families verified on it.

The hub chat template renders every assistant turn with no reasoning as `<think></think>` followed by its text, and the generation prompt opens `<think>`, so `assistant_message_template: "<|im_start|>assistant\n"` trains the empty block as part of the completion. The tokenizer pads with its eos, but the config records `pad_token_id` 0, so the recipes set `pad_token: <unk>`, which leaves an export's config unchanged.

## Images

The composite takes images through the VLM path, with `image_grid_hw` in the bake, the collators and the forward. FA4 runs both towers ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). The fused loss stays off, since the composite scores its own loss. Under `torchrun` you can mix image and text rows, because the embedding and the tower share the root group, whose reduce agrees across ranks ([Shard groups](../parallelism/data-parallelism.md#shard-groups)). The composite's head returns fp32 logits, so in a forward with labels Liger's cross-entropy scores a copy of them ([fp32 logits under the CE kernel](../optimization/liger-kernels.md#fp32-logits-under-the-ce-kernel)). Video and audio parts raise, since the release has no sound tower and transformers' video forward does not run on it.

## MTP head

`mtp_loss_weight` [trains the release's head](../optimization/mtp-heads.md#families) at its own keys. `mtp.layers.0` is an attention block and `mtp.layers.1` is a MoE block, both under `language_model.mtp` on the composite route. Super VL applies its latent to its head, and Lightning has no latent. The head's expert bank is stored per expert, and its router bias stays fp32.

- **Axes:** the head trains under EP, pure ETP, EP+ETP and FSDP2, as the trunk does. Its MoE block uses `EPNemotronHMoELayer`, and its attention uses the backend the run selects.
- **Refused:** the [list every family shares](../optimization/mtp-heads.md#refusals) applies, and it covers the family's refused axes. `save_sharded_ep` is refused, as for any run here, and so are images, since the head trains on text rows.
- **Recipe:** `examples/sft/nemotron_h/nemotron-3.5-lightning-mtp-head-only.yaml`.
- **Memory:** these are arithmetic figures, since no row isolates the head. At `ep8`, a rank holds 218M of the head's parameters on Lightning and 476M on Super VL, which is 0.41 and 0.89 GiB as bf16 weights, and 1.2 and 2.7 GiB with `AdamWBF16`'s state. The head's weights are 2.5 and 5.5 GiB in total. Its dispatch shares the trunk's DeepEP arena, and its blocks' activations are not measured here.
- **Real rows:** an untrained export holds the release's head byte for byte on both releases (270 and 1,040 tensors). A fit moves only `mtp.*`, and its acceptance is in [Hard and soft](../optimization/mtp-heads.md#hard-and-soft). Both engines draft with the head at about 0.83 to 0.84 acceptance on Lightning and on a reattached Super VL ([Serving](../optimization/mtp-heads.md#serving)), which shows that the layout matches but not that there is a served gain. The Lightning recipe ran 6 steps, too few to show a fit, at 9,075 tok/s per rank and 14.1–14.5 GiB peak allocated.

The weight sync does not carry the head and refuses this family, so a server drafts with the head of the
checkpoint it was launched from.

## LoRA

The recipes set `lora_target_modules` to `q_proj`, `k_proj`, `v_proj` and `o_proj` on the attention layers, `in_proj` and `out_proj` on the Mamba layers, and `up_proj` and `down_proj`, which peel to the native expert adapters.

- The expert adapters take the [rank rule of expert LoRA](../optimization/peft.md#expert-targets-and-fully-trained-modules-on-moe-models) and are refused at `expert_tp_size > 1`.
- `conv1d` does not accept an adapter, since the mixer reads its weight directly. PEFT refuses one at the wrap, and on the composite, whose model type PEFT's check does not read, the mixer raises at the first forward.
- PEFT refuses to adapt `out_proj` on every Mamba model type, because a fused scan reads its weight past the adapter. `apply_nemotron_h_patches` pins that scan off and allows `out_proj` for `nemotron_h`, and raises on a PEFT release that dropped the check or changed its signature. `merge_peft_adapters.py` applies the family patches before PEFT loads an adapter. Outside Halo, PEFT refuses the adapter ([peft#4254](https://github.com/huggingface/peft/issues/4254) asks for an opt-out).
- There is no adapter route for the latent projections or the shared experts.
- A list target also matches Radio's `q_proj` on the composite. Train adapters with `text_only_model: true`, or pass a regex string, which leaves the experts out.
- `merge_peft_adapters.py` merges attention and Mamba adapters and refuses expert ones, as the hub stores the expert layers under `backbone.*` ([Streaming merge](../optimization/peft.md#streaming-merge)). The recipe folds both with `merge_expert_lora_on_save: true`, a 251 GB write per save.

## Balancing

`auto` resolves to `bias_update` on the router's `gate.e_score_correction_bias` ([Callbacks](../training-methods/callbacks.md#balancingbiascallback)). The forward does not compute an aux loss. The release stores the bias in fp32 at 4–42, where a bf16 cast would erase its spread, so it stays in fp32 through the load and every save. It also routes with balancing off.

## Checkpoints and serving

The release is plain bf16, so there is no conversion step. Load it natively, with `trust_remote_code: false`. Training the composite through the hub's modeling file is refused at the load (`remote_composite_refusal`), because its forward passes no `seq_idx` to the text tower, reads no `image_grid_hw` and trains Radio's layer scale, which no engine reads. That file also replaces the conversion mapping for the whole process, so a native load after a remote one is refused. Load the family one way per process, including a teacher beside a policy.

- **Text-only export:** it writes `backbone.*` and `lm_head.weight` under transformers' `nemotron_h` schema. It reloads in stock transformers through `AutoModelForCausalLM`, whose mixer takes the config's time-step limit as the run did ([above](#mamba-layers)).
- **Composite export:** it writes the hub's spellings, per expert, under the release's own `config.json` and modules (`exports_source_config_schema`). It carries `language_model.mtp.*` if the run trained a [head](#mtp-head). Otherwise it has none, and no tool restores it onto the export. Stock transformers reads the export whole, through its native class or with `trust_remote_code=True`.
- `reattach_vision_tower.py` turns a text-only export into the composite, streaming the vision tower and connector back from the base byte for byte. If the export trained a [head](#mtp-head), the script writes it at `language_model.mtp.*`, over the base's. Otherwise it streams the base's 5.48 GiB head back at the release's weights, with a warning that gives the tensor count and offers a `head_only` fit.
- `save_sharded_ep` and `merge_ep_shards.py` are refused, since the merge cannot respell `backbone.*` and the vision norm. `unfuse_moe_experts.py` copies a checkpoint through, as the layout is already per expert. Gathered saves stream one 5.25 GiB layer at a time.

Serve a composite with the release's flags. Both engines boot an untrained reattached export and answer an image prompt and a text prompt. `reattach_vision_tower.py` carries the modules that the processor and tokenizer configs' `auto_map` names, which SGLang reads at boot and `AutoProcessor` reads with `trust_remote_code=True`.

- **vLLM 0.32.0:** `--trust-remote-code` (without it the boot fails on `vit_hidden_size`), `--mamba-ssm-cache-dtype float32`, `--tensor-parallel-size 2`, `--tool-call-parser qwen3_coder`, `--reasoning-parser nemotron_v3`. The row that served an export started the image directly with these. `docker-compose.vllm.yml` takes the same flags: `VLLM_TRUST_REMOTE_CODE=1`, `VLLM_TP=2`, `VLLM_TOOL_PARSER=qwen3_coder`, `VLLM_REASONING_PARSER=nemotron_v3`, `VLLM_EXTRA_ARGS="--mamba-ssm-cache-dtype float32"`.
- **SGLang 0.5.22:** `SGLANG_TRUST_REMOTE_CODE=1`, `SGLANG_TP=2`, `SGLANG_TOOL_PARSER=qwen3_coder`, `SGLANG_REASONING_PARSER=nemotron_3` on the compose file. The model card's `--mamba-ssm-dtype` flags are for its dedicated image and raise on this one.

## RL weight sync

The spec's `weight_sync_refusal` refuses online and async GRPO on both engines. The refusal fires off the checkpoint's config before the scripts read a dataset or load the model, and again at trainer construction. Both engines serve the release, but no online update into either is validated end to end.

**What runs instead.** Train offline: serve an export ([above](#checkpoints-and-serving)), collect and score completions from it (`scripts/inference/reward_model/rejection_sample.py --output_format offline_grpo`), and train them with `examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-super-vl-gsm8k-ep8.yaml`, which needs no server ([Offline GRPO](../training-methods/grpo/offline.md)).

**What lifts the refusal.** Both engines must pass `trainers/grpo/test_weight_push_exact.py` on the release at the serving `--tp-size 2`, including its `--reach` rows. That work starts with a `CHECKPOINTS` entry for the family. vLLM's admission also requires a config-parity fixture under `docker/vllm/parity/fixtures/` ([Config-schema parity](../infrastructure/rollout-servers.md#config-schema-parity)), and either engine's admission requires a place in `_SYNC_EXACTNESS_SWEEP_FAMILIES` (`tests/gpu/manifest.py`). The run must push the composite's names, because vLLM's loader drops a name without `language_model.`. These trainers refuse `text_only_model` for the same reason. The router's `gate.e_score_correction_bias` is a buffer on the trainer and a parameter of vLLM's `GateLinear`, so the push must carry it (`engine_loaded_buffers`), or the partly loaded gate rebuilds from uninitialized storage ([Partly loaded layers](../infrastructure/rollout-servers.md#partly-loaded-layers)).

The transport preflight's default parameter does not exist on this family, so pass `--param language_model.backbone.embeddings.weight` to `weight_sync_transport.py`.

## Pipeline parallelism

`NemotronHModel` is registered on any split offset ([Model support](../parallelism/pipeline-parallelism.md#model-support)), with `text_only_model: true`. The GPU rows run pp2 × ep2 and pp2 × etp2 on tiny models. On Super VL, `pp2 × ep8` across two 8-GPU machines ran 13 steps with GC on at 13.69 s a step, 2,394 tok/s/GPU as logged (padding counted), at 100.9 / 96.8 GiB. With GC off the first step runs out of memory at about 260 GiB.

## Refused modes

- **CP:** the scan is a recurrence along the sequence axis.
- **TP:** `NemotronHAttention` is not in `TP_SHARDABLE_ATTENTION_CLASSES`. Attention is 0.24% of the parameters, and two KV heads would cap it at 2.
- **HSDP:** it is refused with EP, and pure DP at the default ZeRO-2 analog cannot hold the model ([EP layer](#ep-layer)).
