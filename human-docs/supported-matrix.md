# Supported matrix

The code is the source of truth. Where this page and a recipe disagree, this page is correct.

## Runtime

| Package | Version in the image |
| --- | --- |
| Python | 3.12, installed with uv into the system interpreter |
| PyTorch | 2.11.0, `cu130` wheel (CUDA 13.2 toolkit) |
| Transformers | 5.26.0 |
| TRL | 1.14.2 |
| Accelerate | 1.11.0 |
| PEFT | 0.22.0 |
| sentence-transformers | 6.3.0 |
| huggingface-hub | 2.5.0 |
| datasets | 5.2.0 |
| kernels | 0.19.1; the image sets `USE_HUB_KERNELS=NO`, so a stock `from_pretrained` does not kernelize the model ([Docker](../agent-docs/infrastructure/docker.md#baked-in-environment-variables) ↗) |
| Liger Kernel | 0.8.4 |
| Flash Attention 4 | 4.0.0b37 (beta), Blackwell image only |
| flash-linear-attention | 0.6.0 |
| vLLM | 0.32.0 on Model Runner V2, its own container: rollouts for both online RL methods. Inkling 2 is served from a second tag, on vLLM's Inkling 2 build (0.34.0rc1.dev1133) |
| SGLang | 0.5.22, its own container: rollouts for async GRPO with environments |

| Hardware | Image | Status |
| --- | --- | --- |
| NVIDIA B200 / B300 | `halo:blackwell` | supported, primary target |
| NVIDIA H100 / H200 | `halo:hopper` | supported |
| NVIDIA GB200 / GB300 NVL72 | none | Grace hosts are aarch64; both images are x86_64-only |
| NVIDIA A100, RTX 3060 / 3090 / 4090 | `halo:blackwell` | single-GPU LoRA/QLoRA only (torch, FA2 and bitsandbytes carry sm_80–sm_89 kernels; DeepEP, FA3 and FA4 do not run); not validated |
| RTX 50-series, RTX PRO 6000 Blackwell (compute capability 12.x) | `halo:blackwell` | set `attn_implementation: flash_attention_2` or `sdpa`, since the auto-selected FA4 does not run on compute capability 12.x; no expert parallelism, since DeepEP needs NVLink between the GPUs; not validated |

[Installation](installation.md) shows how to pull the prebuilt images or build them
from source.

## Attention backends

Leave `attn_implementation` unset unless a recipe pins it. Halo picks FA4 on
Blackwell, FA3 on Hopper and FA2 as the fallback (SDPA on a GPU older than Ampere,
which no FlashAttention build runs on), except:

| Family | Backend |
| --- | --- |
| Qwen3.5/3.6, Qwen3-Next | FA4 on Blackwell, FA3 on Hopper; on Blackwell, packed SFT rows take FA2 unless you pin FA4, and `full_determinism` takes SDPA (FA2 on packed rows) |
| GLM-4 MoE Lite | FA2 on Blackwell, FA3 on Hopper |
| Gemma 2 / Gemma 3 1B | FA2 on Blackwell at head_dim 256; Gemma 2 27B takes FA4 at one unpadded row per batch and FA2 otherwise; a softcapped model never runs SDPA |
| Gemma 3 4B / 12B / 27B (multimodal) | SDPA, with FlexAttention on sliding-window layers; a pinned flash label falls back with a warning, and `padding_free` is refused |
| Gemma 4 | SDPA, with FlexAttention on sliding-window layers; no flash path |
| PaliGemma / PaliGemma 2 | SDPA / `flex_attention`; a pinned flash label falls back with a warning |
| GLM-5 Next, Step-3.7 Flash, Inkling | SDPA, chosen automatically |
| Qwen3.8-Flash-Next, Qwen4-35B-A3B | SDPA, with Halo's block-sparse kernel on the sparse layers where it can run; `full_determinism` or `HALO_QSA_KERNEL=off` takes the tiled path |
| DeepSeek-V4 | eager only |
| Inkling 2 | `inkling2_relative_flex` on CUDA, chosen automatically; eager on CPU or when you pin `attn_implementation: eager` |
| Laguna with `trust_remote_code: true` | SDPA, and a flash pin is refused |
| Ling 3.0 | set `attn_implementation: sdpa`; the flash label fails the build |
| LFM2-VL | SDPA, chosen automatically |

The default for padded-batch scripts is different on GPUs other than Blackwell
([Writing a config](configuration.md#the-keys-that-matter)). CP selects its own kernel and ignores the
label you configure. It uses FA3 on Hopper, FA4 on Blackwell (FA2 for the families that fall back from
FA4), and FA2 otherwise. It also rejects an explicit SDPA label, except for Bailing/Ling.

`packing` is refused for models that would mix documents within a packed row. Those are GPT-OSS, Ling
2.0 and Ring without a flash backend, and Ling 3.0, DeepSeek-V4 and flat rows of GLM-5 Next on every
backend (tree packing keeps the documents of GLM-5 Next apart). Ring and Inkling mix documents on every
kernel, so to pack them you must set `allow_cross_document_linear_attention: true`. Inkling 2 keeps its
documents apart, so it packs without a flag.

`padding_free` needs a flash kernel. On Blackwell, Qwen3.5/3.6 use FA2 for it unless you pin FA4
([Document isolation](../agent-docs/data/collators.md#document-isolation-under-packing) ↗). See
[Flash Attention](../agent-docs/optimization/flash-attention.md#model-specific-handling) ↗ for the
details per family.

## Training methods

No trainer refuses EP, TP or ETP. KTO and embedding are verified under EP and TP only, and every
other trainer is verified under all three
([Trainer Compatibility](../agent-docs/reference/trainer-architecture.md#trainer-compatibility) ↗).
CP and PP are enabled per trainer; CP on any other loss would silently mis-pool across sequence
shards. Under PP, every trainer's checkpoint save, resume and export are verified.

| Method | Script | CP | PP | Notes |
| --- | --- | :---: | :---: | --- |
| SFT | `scripts/training/sft.py` | Yes | Yes | also VLM and continued pretraining |
| SMPO | `scripts/training/preference/smpo.py` | Yes | Yes | reference-free preference |
| DPO / KTO | `scripts/training/preference/{dpo,kto}.py` | No | Yes | reference log-prob sums block CP; PP needs precomputed reference log-probs, and KTO `loss_type: apo_zero_unpaired` |
| Reward modeling | `scripts/training/reward/reward_model.py` | No | Yes | full-sequence pooling blocks CP |
| Classification | `scripts/training/classification.py` | No | Yes | full-sequence pooling blocks CP |
| Offline GRPO | `scripts/training/grpo/offline.py` | Yes | Yes | CP is full fine-tuning only: PEFT, native expert LoRA and an explicit `ref_model` are rejected |
| Online GRPO (RLVR) | `scripts/training/grpo/online.py` | No | No | needs vLLM; `--use_sdpg=true` runs online SDPG |
| Async GRPO with environments | `scripts/training/grpo/environmental.py` | No | No | needs Ray and a vLLM or SGLang server |
| Distillation | `scripts/training/distillation/` | No | No | teacher and self distillation |
| Embedding | `scripts/training/embedding.py` | No | No | SentenceTransformer trainer |

### Rollout engines

Online GRPO and online SDPG only generate on vLLM. Async GRPO with environments also uses vLLM by default, but
you can change the engine by setting `rollout_backend: sglang`. The engines differ in which model families
they can take an online weight update for. The scripts refuse an unsupported pair at startup, and they tell
you the family and the reason.

The last column tells you what passed on Halo 1.2.0, or on the later version or image that a row names. Unless
the row says otherwise, that is async GRPO with a full fine-tune on a real checkpoint, on a single 8× B300
node with a TP=1 server. `ep1` means `expert_parallel_size: 1` on the EP layers, `tp2` is
`tensor_parallel_size: 2`, ETP2 is `expert_tensor_parallel_size: 2`, DP2 is two data-parallel replicas, and
replay is `routing_replay: rollout`.

| Family | vLLM 0.32.0 | SGLang 0.5.22 | Replay | What ran |
| --- | :---: | :---: | :---: | --- |
| Dense families | Yes | Yes | No, MoE only | vLLM: online GRPO, SDPG and async GRPO on Qwen3-0.6B. SGLang: a weight push on Qwen3-0.6B, no training loop |
| GPT-OSS | Yes | Yes | Yes | `unsloth/gpt-oss-20b-BF16`. SGLang: every SGLang mode marked Ran below. vLLM: `ep4`, `ep2` with `tp2` or ETP2, `tp2` and `ep2` at DP2, HSDP, online GRPO at `ep2` |
| Qwen3 MoE | Yes | Yes | Yes | Qwen3-30B-A3B. vLLM: online GRPO, SDPG and async GRPO. SGLang: `ep1`, `ep2`, each also with replay |
| Qwen3.5 / Qwen3.6 MoE | Yes | Yes | Yes | Qwen3.6-35B-A3B. vLLM: `ep2`, `tp2`, online GRPO at `ep2`. SGLang: `ep1`, `ep2`. Both: LoRA at `ep1`, replay at `ep2`, also on Qwen3.5-35B-A3B |
| GLM-4 MoE Lite | Yes | Yes | Yes | GLM-4.7-Flash, with and without replay. vLLM: `ep1`, `ep2`, `tp2`. SGLang: `ep1`, `ep2` |
| LFM-2 MoE | Yes | Yes | Yes | LFM2-24B-A2B, with and without replay. vLLM: `ep1`, `ep2`, `tp2`. SGLang: `ep1`, `ep2` |
| Gemma 4 MoE | Yes | Yes | No, on either engine | Gemma 4 26B-A4B on both engines: `ep1`, `ep2`, LoRA at `ep1`. vLLM: online GRPO at `ep2` |
| Ling 2.0 | Yes | Yes | Yes | Ling-mini-2.0. vLLM: `ep1`, `ep2`. Both: replay at `ep2` |
| Laguna | Yes | No (SGLang's loader asserts full coverage per call) | vLLM | Laguna-XS-2.1 on vLLM: `ep1`, `ep2`, replay at `ep2` |
| Step-3.7 Flash | Yes | No (SGLang's loader asserts full coverage per call) | vLLM | vLLM: Step-3.7-Flash on a TP=2 server, a weight push at `ep2` and an expert-LoRA row at `ep4`; a full fine-tune at `ep4` does not fit four GPUs |
| Mistral4, Zaya, DeepSeek-V4, Ling 3.0 and Ring's linear checkpoints | No | No | No | |
| GLM-5 Next | Yes | Yes | Not run | Not run: the weight-push test has rows for a tiny GLM-5 Next checkpoint on both engines, and none has run against a live server |
| Qwen3.8-Flash-Next | Yes | Yes, from this repo's image only | Not run | On 1.3.0rc2, tiny composite checkpoints on both engines at two ranks: an exact weight push. No GRPO run on the release checkpoint |
| Qwen4-35B-A3B | Online and environment GRPO on the text tower only, from this repo's image, experimental | Environment GRPO on the text tower only, from this repo's image, experimental | vLLM | On the 1.3.1 candidate, LoRA on the release with one server at TP=1. vLLM: environment GRPO at `ep1` and under both replay modes at `ep1` and `ep2`, the shipped recipe for 24 steps (15 with a gradient) and under a thinking budget for 8 steps; online GRPO at `ep2` and its recipe with a resume. SGLang: environment GRPO at `ep1` and its recipe with a resume. Both: an exact weight push of a tiny composite at two ranks. SGLang refuses replay and an answer cap; adapter sync and a server on more than one GPU are refused on both engines ([vLLM](../agent-docs/models/qwen4_exp.md#environment-grpo-on-vllm) ↗, [SGLang](../agent-docs/models/qwen4_exp.md#environment-grpo-on-sglang) ↗) |
| Inkling 2 | Adapter sync only, from `halo:vllm-0.34.0rc1.dev1133` | No | No | Inkling-2-Small on this image, 4× B300, two GPUs training at `ep2` and two serving at TP=2: async GRPO through `rollout_adapter_sync`, attention LoRA and LoRA on `o_proj` with the routed experts, 16 rounds each; 5 steps per run carried gradients ([Inkling 2](../agent-docs/models/inkling2.md#measured) ↗). No weight push and no online GRPO |
| Inkling-2-Mini | No: its spec lists no adapter-sync backend, as no engine run has served it | No | No | |
| Inkling, Qwen3-Next, Cohere2 MoE, Nemotron-H | No | No (no online RL at all) | No | |
| Muse Spark | No: neither pinned engine registers it | No | No | |

Any MoE with no family in this table is also refused, because it has no validated expert layout on
either engine. That includes full GLM-4.5 and GLM-4.7 (`glm4_moe`). None of these refusals apply to
offline GRPO, which does not need a server.

`rollout_max_thinking_tokens` and `carry_reasoning` are vLLM-only. SGLang must be served from this
repo's image. For setup, ports, weight sync and adapter sync, see
[Rollout Servers](rollout-servers.md).
[Routing replay](../agent-docs/training-methods/async-grpo/objective.md#routing-replay) ↗ explains
`routing_replay`.

If you push unchanged weights, the served log-probs stay bit-identical. This holds on every family
that syncs weights except GLM-5 Next, and on each engine that takes the family (MoE at `ep1` and
`ep2`, Qwen3.8-Flash-Next at `ep2`). On SGLang, Qwen4-35B-A3B's release is the exception past its
2,048-key sparse-attention budget. There the server does not repeat its own log-probs, so an
unchanged push moves them about as much as a plain repeat does. This repo's vLLM image sorts that
selection, so on vLLM the push is exact.

Even with the same weights, the trainer and the engine still disagree. Some of that gap comes down
to bf16 routing flips, and how much varies from family to family. With `routing_replay: rollout`,
the mean gap is reduced by about 1.9× on gpt-oss-20b, 2.5× on Qwen3.6-35B-A3B and 1.2× on
GLM-4.7-Flash, while `recompute` stays level with no replay. These are one run per arm on vLLM at
`ep1`, before any update. Other families are not measured. Replay is experimental and does not make
training exactly on-policy
([numbers](../agent-docs/training-methods/async-grpo/objective.md#trainer-and-engine-noise) ↗).

The following dense checkpoints are refused on both engines, because a MoE family claims their model
type: LFM2-VL over a dense LFM-2 tower, Mistral 3 over a dense `mistral` tower, Gemma 4 with
`enable_moe_block: false`, and Command A Vision over dense Cohere2. Ministral 3 is the exception. It
is a `mistral3` composite over a dense `ministral3` tower, and both engines take its full-weight
sync, SGLang from the 1.3.0 image or later. Train it with `rollout_adapter_sync: false`
([Dense mistral3 towers](../agent-docs/infrastructure/rollout-servers.md#dense-mistral3-towers) ↗).

Muse Glimmer is also a dense family. On 8× B300, its full-weight push passed on both engines, one
run each. On exam QA, every reward of its environmental GRPO recipes was 0, so they are not
validated ([Muse Glimmer](../agent-docs/models/muse-glimmer.md#rollout-engines) ↗).

**Ran** means that the code admits the mode, and that a row was run and passed against a live server
on Halo 1.2.0, on at least one family. **Yes** means that the code admits it. The Offline GRPO
column shows what the code admits. The limits of a family, as listed in
[Model families](#model-families), still apply.

| Mode | Online GRPO, SDPG (vLLM) | Async GRPO, vLLM | Async GRPO, SGLang | Offline GRPO |
| --- | :---: | :---: | :---: | :---: |
| Plain FSDP2 or one GPU, dense | Ran | Ran | Yes | Yes |
| MoE `ep1`, experts sharded (default) | Ran | Ran | Ran | Yes |
| MoE `ep1`, `fsdp_shard_ep1_experts: false` | Ran | Ran | Yes | Yes |
| ZeRO-3 with no expert group | Ran (dense) | Ran (`ep1`) | Ran (`ep1`) | Yes |
| MoE with `use_grouped_gemm: false` | No | No | No | Yes |
| EP, one group (`expert_parallel_size` = trainer GPUs) | Ran (`ep2`) | Ran (`ep2`, `ep4`) | Ran (`ep2`, `ep4`) | Yes |
| `expert_parallel_size: 2`, several groups in one domain | Ran | Ran | Yes | Yes |
| `expert_parallel_size` above 2, group narrower than the one domain | No | No | No | No |
| Node-local EP groups across domains | Ran (two simulated domains) | Ran (two simulated domains) | Yes | Yes |
| One EP group across domains (`ep_scope: global`) | Yes | Yes | Yes | Yes |
| TP | Ran | Ran | Ran | Yes |
| Pure ETP | Ran (attention LoRA) | Ran (attention LoRA) | Yes | Yes |
| EP+TP | Ran | Ran | Ran | Yes |
| EP+ETP | Ran | Ran | Ran | Yes |
| HSDP | Ran (two simulated domains) | Ran (two simulated domains) | Yes | Yes |
| CP, EP+CP | No | No | No | Full fine-tuning |
| PP, PP+EP, PP+ETP | No | No | No | Full fine-tuning |
| TP+CP, TP+ETP, ETP+CP, EP+TP+ETP | No | No | No | No |
| `accelerate launch`, plain data parallelism | Dense only | Dense only | Dense only | Yes |
| PEFT attention LoRA, off TP and EP+TP | Ran | Ran | Ran | Yes, off CP and PP too |
| Native expert LoRA, off ETP, TP and EP+TP | Ran | Ran | Ran | Yes, off CP and PP too |
| QLoRA | No | No | No | Plain data parallelism only |

| Feature | Online GRPO, SDPG (vLLM) | Async GRPO, vLLM | Async GRPO, SGLang |
| --- | :---: | :---: | :---: |
| Resume | Ran | Ran | Ran |
| Several servers | No, one server | Ran | Ran |
| Prefetch | No | Ran (depth 1, 2) | Ran (depth 1) |
| `routing_replay: rollout` | No | Ran | Ran |
| `routing_replay: recompute` | No | Ran | Ran |
| `rollout_max_thinking_tokens` | No | Ran (GPT-OSS, Qwen3.6) | No |
| `carry_reasoning` | No | Yes | No |
| `isr_engine_reference` | No | Yes | Yes |
| Server at TP above 1 | Yes | Ran (`tp2`) | Ran (`tp2`) |
| Server on another machine | Yes | Ran | Ran |

## Parallelism modes

| Mode | Status | Best for |
| --- | --- | --- |
| FSDP2 / DP | supported | dense and small MoE runs (default) |
| HSDP (`use_hsdp: true`) | supported | multi-node DP; pure DP or CP only, no-op on one domain |
| EP | supported | MoE expert sharding |
| CP | supported | long-context SFT, SMPO, offline GRPO |
| TP | supported | attention and weight sharding; family support varies |
| ETP | experimental | expert FFN memory, experts replicated |
| EP+CP, EP+TP | supported for selected families | MoE plus long context or attention sharding |
| EP+ETP | experimental | expert memory pressure; each ETP group stays inside one NVLink domain, and cross-node EP+ETP forms one ETP group per domain |
| TP+CP, TP+ETP, ETP+CP, PP+TP, PP+CP, any three axes | unsupported | rejected at config validation |
| PP, PP+EP | supported for registered families | depth across NVLink domains; each stage is a whole number of domains, so two nodes at least |
| PP+ETP | experimental (tiny models only) | expert FFN memory inside each stage, experts replicated |

[Parallelism](parallelism.md) covers the layout rules and the shapes rejected before
a run starts.

## Model families

Any HuggingFace `AutoModelForCausalLM` runs under FSDP2; this table covers
advanced parallelism. [Supported models](models.md) says what each family is for.

| Model family | EP | ETP | CP | TP | PP | Notes |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| Qwen3 (dense) | — | — | Yes | Yes | Yes | reference dense family; PP refuses the tied 0.6B, 1.7B and 4B checkpoints |
| Qwen3 MoE | Yes | Yes | Yes | Yes | Yes | broadest coverage; PP on tiny models and one 20-step Qwen3-30B-A3B run at `pp2` × `ep4`, with `moe_balancing: none`; pure EP can run on Mixture-of-Kittens' kernels on B300 ([`moe_backend: mok`](../agent-docs/parallelism/expert-parallelism.md#mixture-of-kittens-backend) ↗) |
| Qwen3-VL (text) | — | — | Yes | No | No | CP on text rows only; SFT and SMPO refuse an image run under CP |
| Qwen3.5 / Qwen3.6 / Qwen3.8-27B (dense) | — | — | Yes (CP2 SFT) | Yes | Yes | [Hybrid CP restrictions](../agent-docs/parallelism/context-parallelism.md#dense-hybrid-sft) ↗; the 9B image recipes train on plain FSDP with `flash_attention_2`; PP takes the text tower |
| Qwen3.5 / Qwen3.6 MoE | Yes | Yes | No | Yes | Yes | TP up to 2; the MoE-VL checkpoints train with EP; PP takes the text tower, with `moe_balancing: none`; pure EP can run on Mixture-of-Kittens' kernels on B300 ([`moe_backend: mok`](../agent-docs/parallelism/expert-parallelism.md#mixture-of-kittens-backend) ↗) |
| Qwen3-Next | Yes | Yes | No | No | No | tiny models only |
| Qwen3.8-Flash-Next | Yes | Yes | No | No | Yes | Experimental. Text rows: EP8 ran the LoRA and full fine-tuning recipes on the whole text tower (14 steps each), and PP ran the whole text tower for 13 steps with checkpointing on. The rest runs on tiny models. Full fine-tuning or LoRA. PP takes the text tower, full fine-tuning with `moe_balancing: none`. The 95 GiB n-gram table stays in host memory. `expert_parallel_size: 1` loads about 235 GiB on every GPU ([details](../agent-docs/models/qwen4_exp.md) ↗) |
| Qwen4-35B-A3B | Yes | Yes | No | No | Yes | Experimental. Text rows set `text_only_model: true` and `tokenizer_subfolder: tokenizer-compat`. Image rows train the whole model, with no PP ([image rows](../agent-docs/models/qwen4_exp.md#image-rows) ↗). EP8 ran the LoRA and full fine-tuning recipes on one node (30 steps each, with a resume), and the one-GPU LoRA recipe ran 10 steps. The rest runs on tiny models. ETP has run on tiny models only. PP takes the text tower, full fine-tuning with `moe_balancing: none`, and has also run on tiny models only. The 38 GiB n-gram table stays in host memory. A DPO or KTO reference, a distillation teacher and a KL reference each load the whole model beside the policy. They ran on tiny models and, for DPO, at EP8 on the release. Environment and online GRPO run against this repo's vLLM image, and environment GRPO against its SGLang image ([details](../agent-docs/models/qwen4_exp.md#qwen4-35b-a3b) ↗) |
| GPT-OSS | Yes | Yes | Yes | Yes | Yes | trainable attention sinks |
| GLM-4 MoE Lite | Yes | Yes | Yes | Yes | Yes | PP on tiny models only |
| Laguna S / XS 2.1 | Yes | Yes | No | No | Yes | ETP and PP on tiny models only; on SDPA, so use `packing`, not `padding_free` |
| Inkling-Small | Yes | Yes | No | No | Yes | multimodal MoE; LoRA and PP on tiny models only; PP takes the text tower, no packing |
| Inkling-2-Mini | Yes | Yes | No | No | No | Inkling-2-Small's layers with layers 6–17 looped three times per forward. The release trains as LoRA on one card at EP1 over bf16 experts, or over frozen NVFP4/MXFP8 experts at EP ≥ 2, and no rollout engine serves it ([details](../agent-docs/models/inkling2.md#inkling-2-mini) ↗) |
| Inkling-2-Small | Yes | Yes | No | No | No | runs its own FlexAttention kernel on CUDA; the quantized-only release trains as LoRA over frozen NVFP4/MXFP8 experts at EP ≥ 2, run at EP4 on B300; ETP is refused over the frozen experts, so the release takes none; full fine-tuning and ETP run on tiny bf16 models only ([details](../agent-docs/models/inkling2.md) ↗) |
| Gemma 4 MoE | Yes | Yes | No | No | No | no router balancing; LoRA adapts the language model only |
| Bailing MoE / Ling | Yes | Yes | Yes | No | No | EP covers Ling 2.0, Ling 3.0 and Ring; CP on Ling 2.0 only, and EP+CP on a tiny-model LoRA test only |
| LFM-2 MoE | Yes | Yes | No | Yes | No | |
| Mistral4 MoE | Yes | Yes | Yes | Yes | No | EP+CP on tiny models only |
| Ministral 3 (dense) | — | — | No | Yes | No | composite VLM loaded whole under FSDP2; the SFT and preference recipes ran 20 steps each on 8× H200, the SFT ones also on 8× B300; TP not run on a release ([details](../agent-docs/models/ministral3.md) ↗) |
| Muse Glimmer (dense) | — | — | Yes | Yes | Yes | composite VLM loaded whole under FSDP2; TP and CP stop at 2, the release's KV heads; each SFT recipe, tp2 and cp2 included, ran once for 20 steps on B300; PP takes the text tower and ran once for 10 steps as a two-node simulation on one host; in bf16 a single row's gradient is unstable on every attention backend ([details](../agent-docs/models/muse-glimmer.md) ↗) |
| DeepSeek-V4 | Yes | Yes | No | No | Yes | eager only; `packing` and `padding_free` refused; ETP on tiny models only; LoRA skips the grouped `o_a_proj` |
| Nemotron-H (Nemotron 3.5 Super VL, Lightning) | Yes | Yes | No | No | Yes | EP8 on B300. Super VL's recipes, image SFT included, ran 5–20 steps on that release. PP ran Super VL's text tower for 13 steps with checkpointing on. The other modes and image SMPO ran on tiny models only. Lightning ran 20 steps at EP8 and served an untrained export on both engines. No video, no online RL. PP takes the text tower |
| Zaya (ZAYA1) | Yes | Yes | No | No | No | always without gradient checkpointing |
| Command A+ (Cohere2 MoE) | Yes | Yes | Yes | Yes | No | only EP8 ran on the 200B+ checkpoint, on Halo 1.0.0 or earlier; the other modes and LoRA on tiny models |
| GLM-5 Next (GLM-5.3-Flash) | Yes | Yes | No | No | Yes | composite VLM, SDPA only; PP takes the text tower; the fp8 release needs `halo run convert-glm5-bf16` first |
| Step-3.7 Flash | Yes | Yes | No | No | Yes | composite VLM, SDPA only; PP takes the text tower; sharded EP saves refused |
| Muse Spark Open | Yes | No | No | No | No | The recipes train LoRA on the text tower's attention at EP8, for SFT and offline GRPO. Both recipes ran twice on one 8× B300 node. Text rows only. The NVFP4 release loads only under `frozen_quantized_experts`, and only with attention adapters. Its EP4 recipe ran once, for 10 steps, on four B300s. ETP is refused because each expert's output is normalized before its routing weight. No online RL ([details](../agent-docs/models/muse-spark.md) ↗) |
| Any other HF causal LM | — | — | No | if the model has a `tp_plan` | No | a dense model without a TP plan raises under TP |

See [Rollout engines](#rollout-engines) for online RL per family, and the
[model pages](../agent-docs/models/README.md) ↗ for why a family drops a mode. EP+CP works wherever
both EP and CP work, and EP+TP works wherever both EP and TP work.

## PEFT, quantization and data

| Feature | Status |
| --- | --- |
| LoRA | supported under FSDP/DP, EP, CP and pure ETP; pure TP with DP=1 supports native PEFT LoRA for dense SFT only. EP+TP, PP and hybrid CP reject adapters; expert-projection adapters are also refused when `expert_tensor_parallel_size > 1`. LoRA ran on release checkpoints for GPT-OSS 20B, Qwen3-30B, Qwen3-0.6B, Qwen3.6-35B-A3B, Ring-mini-linear-2.0, Gemma 4 26B, Nemotron 3.5 Super VL, GLM-5.3-Flash, Muse Glimmer 30B, Muse Spark Open (at EP8), Qwen4-35B-A3B, Inkling-2-Mini (on one GPU) and Inkling-2-Small (over its frozen quantized experts) and, for a few steps or one, Qwen3.8-Flash-Next and Step-3.7 Flash's experts. The other families' LoRA ran on tiny models. |
| QLoRA | DDP, FSDP and non-hybrid CP only, with the 4-bit base replicated; ran on dense Qwen3 and on gpt-oss-20b with stock experts; rejected by both online RL methods and by offline GRPO under CP |
| Adapter merge | `halo run merge-peft-adapters` writes a standalone checkpoint, native EP expert LoRA included (on GPT-OSS: a BF16 base); `merge_expert_lora_on_save: true` merges at save time instead. An adapter on Inkling 2's packed experts has no merged export; `halo run export-engine-adapter` writes a saved adapter as the directory a rollout server loads ([Checkpoints](checkpoints.md#serving-the-result)) |
| FP8 / FP4 MoE QAT and export | Experimental. The simulated backend is for QAT, and `quantize-to-lowp` is for export. `--export_format compressed-tensors` writes the layout that vLLM 0.32.0's compressed-tensors loader reads. It works for dense models and MoE checkpoints that store one tensor per gated expert (fused-expert families and Nemotron-H's gateless experts are refused). `lowp_backend: native` runs the MoE experts on DeepGEMM for `fp8` and `mxfp4`, for SFT only and without expert TP, on a Blackwell image with DeepGEMM 2.8.2 ([Serving the export with vLLM](../agent-docs/optimization/low-precision-moe-kernels.md#serving-the-export-with-vllm) ↗). Under `moe_backend: mok` it runs Mixture-of-Kittens' MXFP8 kernels instead, for the `fp8` forward and backward only ([Mixture-of-Kittens backend](../agent-docs/parallelism/expert-parallelism.md#mixture-of-kittens-backend) ↗) |
| FP8 rollouts (`rollout_weight_precision: fp8_block`) | online GRPO on vLLM and async GRPO on either engine, on Qwen3.5/3.6 MoE only; ran on Qwen3.5-35B-A3B; refused beside adapter sync and QLoRA ([FP8 rollouts](../agent-docs/infrastructure/rollout-servers.md#fp8-rollouts) ↗) |
| Muon, FlashAdamW | supported optimizer options, except under PP |
| HuggingFace, local and `s3://` datasets | supported; offline tokenize, pack and shard with `halo run prepare-dataset` |
| Tree packing (`tree_packing`) | SFT on raw text datasets: GPT-OSS, Qwen3 and Qwen3.5/3.6 (dense and MoE) on FA4 or FA2, GLM-5 Next on SDPA; refused under CP, TP and PP; ETP and EP+ETP are admitted ([Tree Packing](../agent-docs/optimization/tree-packing.md) ↗) |
| MTP head training (`mtp_loss_weight`) | SFT on text rows: Qwen3.5/3.6 (dense and MoE), Qwen3.8-27B, Qwen3-Next, GLM-4 MoE Lite and Nemotron-H, each as its release ships it, under FSDP2, EP and ETP; refused under CP, TP, PP, HSDP, tree packing, adapters, quantized loads and `lowp_precision`, and on every other tail by name ([MTP heads](../agent-docs/optimization/mtp-heads.md) ↗) |
| VLM packing / padding-free | unsupported: images cannot be packed, so VLM inputs use standard padding |
| Streaming an infinite corpus | unsupported: the loaders build a map-style `Dataset`; pre-tokenize and shard offline |

[Checkpoints](checkpoints.md) lists what each mode writes and which resumes are
exact.

## Validation

The GPU tests run on 8× B300 machines. The runs that the current release was validated with are in
[Release validation](../agent-docs/infrastructure/ci.md#release-validation) ↗, and those on more
than one machine are in
[Verified topologies](../agent-docs/parallelism/multi-node.md#verified-topologies) ↗.

## Limits

- There is no hosted UI for training and no hyperparameter search.
- There is no tested end-to-end upload to the Hub. Upload the final checkpoint yourself
  ([Checkpoints](checkpoints.md#uploading-to-the-huggingface-hub)).
- Support for advanced parallelism is per family, not automatic.
- vLLM and SGLang run in their own containers, not in the training environment.
