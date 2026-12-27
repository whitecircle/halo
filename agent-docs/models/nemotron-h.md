# Nemotron-H

The composite's `model_type` is `nemotron_h_omni` (`NemotronH_Omni_Reasoning_V3`, the release `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`). It wraps the text tower `nemotron_h` (`NemotronHForCausalLM`), and both are native in transformers ([the image's pin](../infrastructure/docker.md#image-matrix)). The text tower has 120.7B parameters, 112.7B of them routed experts. There is also a 0.84B vision tower and connector and a 2.9B multi-token head (`mtp.*`), which [`mtp_loss_weight`](#mtp-head) builds and a stock class does not. The text tower has 88 layers: 40 Mamba-2, 40 MoE and 8 attention. A MoE layer routes 512 gateless experts at top-22 beside one shared expert, through a 1024-wide latent that it projects into from hidden 4096 and back out of. The vision tower is C-RADIO, with 32 layers and 16 heads at head_dim 80.

Nemotron 3.5 Lightning (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`) is the text class on its own. It is not wrapped in a composite, and it has no latent ([Lightning](#lightning)). Elsewhere on this page, "the release" refers to Super VL.

The [compatibility matrix](README.md#compatibility-matrix) lists the support for each axis.

## Status

The release was trained in Halo at `ep8` on 8× B300, using real weights and text, with reentrant checkpointing and FA4. The numbers below come from `tests/gpu/models/test_nemotron_h_real_checkpoint.py`, the shipped recipes and the variants listed in [Memory](#memory):

- **Recipes:** the full fine-tune was run at 8,192 tokens for 20 steps and at 32,000 for 5. Frozen experts ran at 50,000 tokens for 5 steps, and LoRA at 16,384 for 10. SMPO, offline GRPO and images on the composite each ran for 5 steps, and images ran for another 5 with half the rows text-only. [Memory](#memory) has the numbers for these.
- **Load:** the lazy route loads the release cut to 9 layers, and the peak host RSS is about 10 GiB per rank. The EP loss at that cut is within 4e-4 of the loss on one rank.
- **Packed rows:** at the cut, the mean logit gap between a packed document and the same document alone is at most 5.49e-5 with the markers, and 1.13 without them. The number with the markers covers the three texts the row has read, with no position past its bar.
- **Resume:** it is exact at the 9-layer cut. The loss delta is 0, the final weights are equal, the optimizer state is bit-exact, and there is no warm restart.
- **Exports:** both routes match the release byte for byte, at the 9-layer cut (with an NLL gap of at most 6e-5 on reload) and at full depth. At full depth, the text-only route has 41,643 tensors and the composite route has 42,101 (the release's 42,037 plus 64 `lambda1`), and both have an NLL gap of 0.0013. `reattach_vision_tower.py` turns the text-only export back into the release's 43,079 tensors without any difference in `config.json`.
- **Adapters:** the folded export of the LoRA recipe differs from the release only in its targets and the moved bias. It has 41,112 tensors, of which 531 are identical. It loads and generates in stock transformers, and its NLL is 2.03296 compared to 2.03301. `merge_peft_adapters.py` produces the same merge byte for byte for attention and Mamba adapters, whether `--trust_remote_code` is on or off. It changes 152 tensors of the release (80 Mamba, 32 attention and 40 bias). It refuses an adapter that holds expert LoRA ([LoRA](#lora)).

There are four things these runs leave open:

- **Length of run:** each run only did 5 to 20 steps, and no run has trained the release to a quality metric. So all they say about training is a step's loss.
- **Serving:** both engines have served an export on one image prompt and one text prompt, but it was an untrained reattached one ([Checkpoints and serving](#checkpoints-and-serving)). Engine sync is still refused ([RL weight sync](#rl-weight-sync)).
- **Mixed rows:** image and text rows have run at `ep8` on the release without a hang, but only tiny rows show that the tower trains on them.
- **Other axes:** only tiny models have run pure ETP and EP+ETP. Pipeline parallelism has run Super VL's text tower for 13 steps with GC on.

## Lightning

The release is `NemotronHForCausalLM` itself (`model_type`: `nemotron_h`). It is a plain bf16 checkpoint, except that the router bias is fp32, and it has no vision tower and no `auto_map`.

The tower has 31.6B parameters, 29.4B of which are in the routed experts. The release also includes a 1.3B multi-token head (`mtp.*`) that [`mtp_loss_weight`](#mtp-head) builds and a stock class does not. The model has 52 layers, with 23 Mamba-2 layers, 23 MoE layers and 6 attention layers.

Each MoE layer has 128 gateless experts that are routed at top-6, in addition to one shared expert. There is no latent, so the experts and the wire both run at hidden 2688, which DeepEP pads to 2816. With `ep8`, each rank holds 16 experts.

The family's layers, balancing and refused modes below also apply to this model, except for these differences:

- **Load:** it loads natively. There is no `text_only_model` to set, and the keys are at the root. Upstream's ignore list drops the 270 `mtp.*` keys. On a tiny copy of the layout, each rank's lazy load holds what `from_pretrained` does.
- **Rows:** the release has no vision tower, so its rows are text only.
- **Size:** the model is 63 GB by arithmetic when gathered. A full fine-tune at `ep8` uses about 40 GB of static memory per GPU. Super VL is too large for FSDP2 alone. This model is not, although FSDP2 alone has not run on these weights. The figures in [EP layer](#ep-layer), [Memory](#memory) and HSDP below come from Super VL.
- **Time-step limit:** the config does not declare one ([Mamba layers](#mamba-layers)).
- **Recipes:** for SFT, the full fine-tune is `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-full.yaml`. The LoRA `nemotron-3.5-lightning-ep8-lora.yaml` and the [MTP head](#mtp-head) fit `nemotron-3.5-lightning-mtp-head-only.yaml` are in the same directory. The LoRA recipe folds its expert adapters at every save (`merge_expert_lora_on_save`). The SMPO and DPO recipes are in `examples/preference/nemotron_h/`. DPO is a full fine-tune that uses `precompute_ref_log_probs`. For offline GRPO, see `examples/grpo/offline/nemotron_h/`.
- **Export:** it writes the release's own `config.json`, with the edits for this run. The file has no `auto_map`, so there are no modules to copy ([Exported `config.json`](../reference/checkpoints.md#exported-configjson)). It keeps `mamba` and `attention` in `layers_block_type`, which are the spellings SGLang's config class requires. There is no `time_step_limit`, so there is no JSON float tag. It is a file that the config readers in vLLM and SGLang can both parse, but SGLang's rejects the `linear_attention` and `full_attention` spellings of transformers. You can do a stock `from_pretrained` on a tiny copy's export and it loads the release's tensors and produces the release's logits. Serve a full-depth export, though. A depth cut writes its layer list in transformers' spelling, which SGLang rejects.
- **Head:** if the run does not set `mtp_loss_weight`, it does not export any `mtp.*`, and you cannot put it back with `reattach_vision_tower.py`. That script needs a composite base to start from. If the run trains the [head](#mtp-head), it writes the release's 270 keys.

Runs on the real weights gave these results:

- **Load and rows at a cut:** at `ep8`, the lazy load peaks at 4.1 GiB of RSS on the host, with FA4 selected and every MoE layer EP-wrapped. At 9 layers, the loss at `ep8` is 2.9e-3 away from one rank's, which is less than bf16 differs from fp32 on one rank (5.2e-3). When a document is packed, it is within 3.9e-6 of itself when run alone (1.01 without `seq_idx`).
- **Exports:** the full 52-layer export has 6,243 keys, which is the release's 6,513 minus `mtp.*`. Every key is byte-identical to the release, and the `config.json` is the same too. The NLL gap is 0.0042. On disk, the export takes 59 GiB.
- **Resume:** at a 9-layer cut it is exact, with a loss difference of 0.0 and final weights at rel L2 0.0.
- **Throughput per block kind:** at `ep8` and 8,192 tokens, forward and backward run at 10,694 tok/s per rank. Mamba takes 58.0%, MoE 36.2%, attention 3.2% and the head 2.6%.
- **Recipe, memory and tok/s:** a 20-step run at `ep8` and `max_length` 8,192 reached 9,986 tok/s per rank including the optimizer and reduce, at 6.53 s per step. Peak memory allocated was 47.4–47.9 GiB, and 55–60 GB was reserved.
- **Serving:** vLLM and SGLang each started an untrained export using the flags in the cookbook, and answered one text prompt.

The LoRA, SMPO, DPO and offline GRPO recipes were each run for 20 steps at `ep8` on 8× H200, with the 1.3.0rc2 Hopper image. SFT uses FA3, and the preference and offline GRPO scripts use SDPA, which the load runs without its cuDNN backend. The cuDNN version in the image is 9.19, which is before the fix for the NaN query gradient on Hopper, so the start log says `cuDNN SDPA is off` ([cuDNN SDPA guard](../optimization/flash-attention.md#known-issues)).

The LoRA run used the first 24,000 rows of UltraChat, the SMPO run the first 4,096 rows of Tulu-3 and the DPO run the first 2,048. The offline GRPO run used 1,400 GSM8K prompts with four completions each, sampled from the release on vLLM and scored with the `accuracy` term. The allocated and reserved peaks are for rank 0 (`enable_efficiency_metrics`), and the last column is what `nvidia-smi` showed in use across the eight GPUs:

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

`apply_nemotron_h_patches` (`halo/models/families/nemotron_h.py`) replaces the module-level scan in upstream, and leaves the mixer's forward alone:

- **Per-group scan.** The heads in a group share B and C, which upstream copies for every head. The output is the same as upstream's, to 1e-7. On one layer and one GPU at 8,192 tokens, the scan runs in 31.8 ms versus 34.7 ms and uses 5.23 GiB of scan memory versus 8.29 GiB. That is about 1.05× faster per step by arithmetic. Autocast is disabled inside it, because it would otherwise run this fp32 body in bf16.
- **Documents.** A row that holds several documents scans each one from a zero state, with chunks counted from the first token of the document. Documents share a padded batch while it costs at most 1.25× their tokens.
- **No fused kernel.** The patch pins `mamba2_split_conv1d_scan_combined` off, so that a later install of `mamba-ssm` does not read `in_proj` and `out_proj` past their adapters or refuse `seq_idx`.
- **Radio's `lambda1`.** It stays a buffer at 1.0, since the release does not store one and neither engine reads one, so a trained value would be served as 1.0.

The mixer takes the `time_step_limit` from the config as is. Super VL sets it to (0, inf), and Lightning doesn't set it at all, so it gets the class default of (0, inf). Both engines run their prefill at (0, inf) without reading this field, so clamping at the `time_step_min` of 0.001 would not match them.

In four of the Mamba layers of Super VL, on 8,192 tokens, 11–20% of the time steps are below that floor. The outputs of a layer with and without the floor differ by 0.6–5.7% rel L2. On real text, with the same weights and one run per length, the loss with the floor is 0.05–0.09 nats higher for Super VL, from 8k to 50k tokens, and 0.11 higher for Lightning at 8k.

The conv uses `causal_conv1d`, which takes `seq_idx` on CUDA. Under reentrant checkpointing at `conv_dim` 10240 it ran without a fault, at +37% for a Mamba layer.

**Throughput.** The scan is the bottleneck. The tower's forward and backward alone, without the optimizer or FSDP2 reduce, are flat with length at `ep8` on 8× B300:

| Tokens per rank | Experts | tok/s per rank | Step |
|---:|---|---:|---:|
| 8,192 | trained | 3,226 | 2.54 s |
| 16,384 | frozen | 3,336 | 4.91 s |
| 32,768 | frozen | 3,223 | 10.17 s |
| 50,000 | frozen | 3,272 | 15.28 s |

![A forward and backward at EP8 and 8,192 tokens per rank, split by block kind: Super VL takes 2.54 s at 3,226 tok/s per rank, 64.8% Mamba and 32.6% MoE; Lightning takes 0.766 s at 10,694 tok/s per rank, 58.0% Mamba and 36.2% MoE; attention and the head take the rest](../assets/benchmarks/nemotron_block_time.png)

At 8,192 tokens per rank, the Mamba layers take 64.8% of that step, MoE takes 32.6%, attention 1.6% and the head 1.0%.

The scan runs in fp32, and a full-precision fp32 GEMM runs at about 69 TFLOP/s, against about 1,400 TFLOP/s sustained in bf16 (measured on one B300, [GPU Training Theory, The arithmetic rate](../reference/gpu-training-theory.md#the-arithmetic-rate)). No native scan kernel is shipped. TF32 would take the step to 1.13× of upstream's body, at 3e-4 output error per layer, and is not enabled.

MFU charges a Mamba layer for its parameters (`6N`) and does not count the scan, so a low MFU here reflects the scan. A whole training step also includes the optimizer and the reduce, and [Memory](#memory) gives those rates.

## EP layer

`EPNemotronHMoELayer` (`halo/distributed/expert_parallel/families/nemotron_h.py`) is a subclass of `EPGroupLimitedMoELayerBase`:

- **Wire.** What gets moved between ranks is the latent, so `fc1_latent_proj` and `fc2_latent_proj` stay replicated, on either side of the dispatch. Routing happens on the hidden state, in fp32 from the router's bf16 weight.
- **Experts.** `up_proj` and `down_proj` (there is no gate) use the grouped kernel, and there are two calls per layer. Autocast is turned off around the activation between them, because it would return `relu2` in fp32 and `grouped_mm` does not cast back. Do not turn `use_grouped_gemm` off. The stock loop over experts has a backward that takes 2.0–2.2 s per layer, regardless of length, while the backward of the grouped kernel takes 14 ms at 8,192.
- **Layouts.** The production layout on 8 GPUs is `ep8`, with 64 experts per rank. `ep4` on 8 GPUs is rejected because of the [single-domain rule](../parallelism/README.md#supported-combinations). By arithmetic, `ep2` fits, but only for LoRA. A dispatch that crosses NVLink domains can only move as many tokens as the [DeepEP token ceiling](../infrastructure/deepep.md#dispatch-token-ceiling) allows. Pure ETP and EP+ETP (where `up_proj` is split along the intermediate axis) run on tiny models. On a single node, the expert share of EP+ETP is the same as that of `ep8`.

With FSDP2 alone, at its default ZeRO-2 analog, you cannot fit the model. It takes about 241 GB gathered plus 93 GB of sharded gradients and moments per GPU.

## Memory

The recipes were measured at `ep8` on 8× B300 with reentrant checkpointing, at the lengths below. Size a run by reserved memory, against the 287.4 GB (267.7 GiB) that the driver reports for a B300 (NVIDIA lists 288 GB). Reserved memory varies by rank, so each cell shows the range across ranks. The tok/s is per rank, and includes the optimizer and the FSDP2 reduce.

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

The numbers in this paragraph are all computed, with no measured row behind them. At `ep8`, a full fine-tune uses 150 GB of static memory per GPU. You can reduce that to 65 GB by freezing the experts, or to 51 GB by using LoRA at r=32. At `ep4`, on 4 GPUs, LoRA uses 84 GB of static memory, but a full fine-tune uses 269 GB, which does not fit. Without checkpointing, you can fit about 1,650 tokens per rank, as each token costs about 66 MB. A full fine-tune at `ep8` doesn't fit in the memory of an H100 or H200.

The text-only export is 241 GB on disk, the composite export is 244 GB and the reattached export is 249 GB. The LoRA recipe saves a folded model of 251 GB including the adapter state, while a plain adapter save is 115 MB. A full resume checkpoint is about 725 GB by arithmetic.

Stay on the lazy path (`ep_lazy_loading`), since an eager load takes about 249 GB of host RAM per rank.

## Rows

- **Packing and padding-free:** the collators emit `seq_idx` and `cu_seq_lens`. With these, the model treats each document as if it were on its own. On a single Mamba layer at 8,192 tokens, the measured cost of the scan with 16 documents of 512 tokens is 1.2× that of a single document, and with 64 documents of 128 tokens, it is 1.9×.
- **Padded rows:** the text path pads on the right, but an image batch keeps the left padding that the processor produced. The scan reads the attention mask, so each row is scored as if it were on its own.
- **Tree packing:** this is refused. Tree packing only admits the families that have been verified on it.

The hub chat template puts `<think></think>` in front of the text of every assistant turn that has no reasoning, and the generation prompt opens `<think>`, so with `assistant_message_template: "<|im_start|>assistant\n"` the model is trained to generate the empty block as part of the completion.

The tokenizer pads with its eos, but the config has `pad_token_id` set to 0, so the recipes set `pad_token: <unk>`, which leaves the config of an export unchanged.

## Images

The composite takes images through the VLM path, with `image_grid_hw` in the bake, the collators and the forward. Both towers use FA4 ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). The composite does not use the fused loss, because it computes its own loss.

If you use `torchrun`, you can train on a mix of image and text rows. That works because the embedding and the tower share the root group, and the reduce over it agrees across ranks ([Shard groups](../parallelism/data-parallelism.md#shard-groups)). The head of the composite returns fp32 logits, so if you run a forward with labels, Liger's cross-entropy scores a copy of them ([fp32 logits under the CE kernel](../optimization/liger-kernels.md#fp32-logits-under-the-ce-kernel)).

Video and audio parts raise, because the release does not have a sound tower, and the video forward in transformers does not run on it.

## MTP head

`mtp_loss_weight` is the setting that [trains the release's head](../optimization/mtp-heads.md#families), at the head's own keys. There are two layers in the head, an attention block (`mtp.layers.0`) and a MoE block (`mtp.layers.1`). On the composite route, both are under `language_model.mtp`. The expert bank of the head is stored per expert, and its router bias stays in fp32. The head of Super VL has the model's latent applied to it, while Lightning has no latent.

- **Axes:** the head can be trained under EP, pure ETP, EP+ETP and FSDP2, the same as the trunk. Its MoE block is an `EPNemotronHMoELayer`, and its attention uses the backend that the run selects.
- **Refused:** the head is subject to the [list every family shares](../optimization/mtp-heads.md#refusals), and that list includes the axes this family refuses. `save_sharded_ep` is also refused, as it is for any run here. Images are refused too, since the head is trained on text rows.
- **Recipe:** `examples/sft/nemotron_h/nemotron-3.5-lightning-mtp-head-only.yaml`.
- **Memory:** no row isolates the head, so these are arithmetic figures. At `ep8`, a rank holds 218M of the head's parameters on Lightning and 476M on Super VL. That is 0.41 and 0.89 GiB of bf16 weights, and 1.2 and 2.7 GiB with the state of `AdamWBF16`. The whole head has 2.5 and 5.5 GiB of weights. Its dispatch uses the same DeepEP arena as the trunk, and the activations of its blocks are not measured here.
- **Real rows:** on both releases, an untrained export reproduces the release's head byte for byte (270 and 1,040 tensors). A fit only updates `mtp.*`, and its acceptance is in [Hard and soft](../optimization/mtp-heads.md#hard-and-soft). Both engines draft with the head, at about 0.83 to 0.84 acceptance on Lightning and on a reattached Super VL ([Serving](../optimization/mtp-heads.md#serving)). This shows that the layout matches, but it does not show that there is a gain when serving. The Lightning recipe was run for 6 steps, which is too few to show a fit, at 9,075 tok/s per rank and 14.1–14.5 GiB peak allocated.

The weight sync does not carry the head and refuses this family. A server therefore drafts with the head
of the checkpoint it was launched from.

## LoRA

In the recipes, `lora_target_modules` is set to `q_proj`, `k_proj`, `v_proj` and `o_proj` (attention), `in_proj` and `out_proj` (Mamba) and `up_proj` and `down_proj` (which peel to the native expert adapters).

- Adapters can be put on the experts, using the [rank rule of expert LoRA](../optimization/peft.md#expert-targets-and-fully-trained-modules-on-moe-models). They are refused with `expert_tp_size > 1`.
- You cannot put an adapter on `conv1d`, because the mixer reads its weight directly, bypassing the adapter. PEFT refuses to wrap the module, but its check doesn't look at the model type of the composite. So on the composite, it's the mixer that raises, on the first forward.
- On every Mamba model type, PEFT refuses to adapt `out_proj`, because a fused scan reads its weight directly, bypassing the adapter. For `nemotron_h`, `apply_nemotron_h_patches` pins that fused scan off and allows `out_proj`. If it finds a PEFT release that dropped the check or changed its signature, it raises. `merge_peft_adapters.py` applies the family patches before PEFT loads an adapter. Outside of Halo, PEFT refuses the adapter ([peft#4254](https://github.com/huggingface/peft/issues/4254) asks for an opt-out).
- There is no adapter route for the latent projections or the shared experts.
- On the composite, a target list also matches Radio's `q_proj`. To train adapters, set `text_only_model: true` or use a regex string as the target, which leaves the experts out.
- `merge_peft_adapters.py` merges attention and Mamba adapters. It refuses expert adapters, because on the hub, expert layers are stored under `backbone.*` ([Streaming merge](../optimization/peft.md#streaming-merge)). The recipe sets `merge_expert_lora_on_save: true` to fold both kinds at save time, at a cost of 251 GB written per save.

## Balancing

With `auto` you get `bias_update`, applied to the `gate.e_score_correction_bias` of the router ([Callbacks](../training-methods/callbacks.md#balancingbiascallback)). The forward does not compute an aux loss.

The bias is stored in the release in fp32, with values ranging from 4 to 42. Casting it to bf16 would lose the spread of its values. Because of that, Halo keeps the bias in fp32 when it loads the model and every time it saves it.

The bias is used for routing even when balancing is disabled.

## Checkpoints and serving

The release is a plain bf16 model, so you can use it as-is with no conversion step.

Load it natively, with `trust_remote_code: false`. Training the composite through the hub's modeling file is refused at the load (`remote_composite_refusal`), because the forward in that file doesn't pass `seq_idx` to the text tower, doesn't read `image_grid_hw`, and trains Radio's layer scale, which no engine reads.

The file also replaces the conversion mapping process-wide, so a native load after a remote load is refused. Use one way of loading the family per process, for a teacher beside a policy as well.

- **Text-only export:** this one writes `backbone.*` and `lm_head.weight`, in transformers' `nemotron_h` schema. You can load it again in stock transformers with `AutoModelForCausalLM`. The mixer there takes the time-step limit from the config, the same as it did in the run ([above](#mamba-layers)).
- **Composite export:** this one writes the hub's spellings, per expert, under the release's own `config.json` and modules (`exports_source_config_schema`). If the run trained a [head](#mtp-head), the export includes `language_model.mtp.*`. If not, the export has no head, and there is no tool to restore it onto the export. Stock transformers can read the whole export, either through its native class or with `trust_remote_code=True`.
- `reattach_vision_tower.py` takes a text-only export and turns it into the composite. It streams the vision tower and connector back from the base, byte for byte. If the export has a trained [head](#mtp-head), the script writes it at `language_model.mtp.*`, over the base's. If not, it streams back the base's 5.48 GiB head, at the release's weights, with a warning that gives the tensor count and offers a `head_only` fit.
- `save_sharded_ep` and `merge_ep_shards.py` are refused, because the merge cannot respell `backbone.*` and the vision norm. The layout is already per expert, so `unfuse_moe_experts.py` copies a checkpoint through. Gathered saves stream one 5.25 GiB layer at a time.

To serve a composite, use the release's flags. Both engines boot an untrained reattached export and answer an image prompt and a text prompt.

`reattach_vision_tower.py` carries over the modules that the `auto_map` in the processor and tokenizer configs names. SGLang reads them at boot, and `AutoProcessor` reads them with `trust_remote_code=True`.

- **vLLM 0.32.0:** `--trust-remote-code` (without it the boot fails on `vit_hidden_size`), `--mamba-ssm-cache-dtype float32`, `--tensor-parallel-size 2`, `--tool-call-parser qwen3_coder`, `--reasoning-parser nemotron_v3`. The image was launched directly with these flags for the row that served an export. With `docker-compose.vllm.yml` you set the same flags via `VLLM_TRUST_REMOTE_CODE=1`, `VLLM_TP=2`, `VLLM_TOOL_PARSER=qwen3_coder`, `VLLM_REASONING_PARSER=nemotron_v3`, `VLLM_EXTRA_ARGS="--mamba-ssm-cache-dtype float32"`.
- **SGLang 0.5.22:** in the compose file, set `SGLANG_TRUST_REMOTE_CODE=1`, `SGLANG_TP=2`, `SGLANG_TOOL_PARSER=qwen3_coder`, `SGLANG_REASONING_PARSER=nemotron_3`. The model card also mentions `--mamba-ssm-dtype` flags, but those are for its dedicated image, and they raise on this one.

## RL weight sync

Online and async GRPO are refused on both engines by the spec's `weight_sync_refusal`. The refusal fires from the checkpoint's config, before the scripts read a dataset or load the model, and again at trainer construction. Both engines can serve the release, but no online update into either has been validated end to end.

**What runs instead.** Offline training: serve an export ([above](#checkpoints-and-serving)), use it to collect and score completions (`scripts/inference/reward_model/rejection_sample.py --output_format offline_grpo`), and train on them with `examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-super-vl-gsm8k-ep8.yaml`, which does not need a server ([Offline GRPO](../training-methods/grpo/offline.md)).

**What lifts the refusal.** On the release, both engines must pass `tests/gpu/trainers/grpo/test_weight_push_exact.py` at the serving `--tp-size 2`, including its `--reach` rows. The first step of that work is a `CHECKPOINTS` entry for the family. To admit either engine, the family also needs a place in `_SYNC_EXACTNESS_SWEEP_FAMILIES` (`tests/gpu/manifest.py`), and for vLLM a config-parity fixture under `docker/vllm/parity/fixtures/` ([Config-schema parity](../infrastructure/rollout-servers.md#config-schema-parity)). The run must push the composite's names, because vLLM's loader drops a name without `language_model.`. That is also why these trainers refuse `text_only_model`. The router's `gate.e_score_correction_bias` is a buffer on the trainer but a parameter of vLLM's `GateLinear`, so the push must carry it (`engine_loaded_buffers`), or the partly loaded gate rebuilds from uninitialized storage ([Partly loaded layers](../infrastructure/rollout-servers.md#partly-loaded-layers)).

On this family, the default parameter of the transport preflight does not exist. Pass `--param language_model.backbone.embeddings.weight` to `weight_sync_transport.py` instead.

## Pipeline parallelism

`NemotronHModel` can be split at any offset ([Model support](../parallelism/pipeline-parallelism.md#model-support)), with `text_only_model: true`. The GPU rows run pp2 × ep2 and pp2 × etp2 on tiny models.

On Super VL, `pp2 × ep8` across two 8-GPU machines ran 13 steps with GC on at 13.69 s a step, 2,394 tok/s/GPU as logged (padding counted), and used 100.9 / 96.8 GiB. With GC off, the first step runs out of memory at about 260 GiB.

## Refused modes

- **CP:** the scan is a recurrence along the sequence axis.
- **TP:** `NemotronHAttention` is not in `TP_SHARDABLE_ATTENTION_CLASSES`. Attention is 0.24% of the parameters, and two KV heads would cap it at 2.
- **HSDP:** it is refused with EP, and pure DP at the default ZeRO-2 analog cannot hold the model ([EP layer](#ep-layer)).
