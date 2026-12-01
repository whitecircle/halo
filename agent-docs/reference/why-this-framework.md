# Why this framework

Halo is built on HuggingFace Transformers, Accelerate and TRL. Every distributed trainer subclasses a TRL, Transformers or SentenceTransformers trainer. Halo adds:

- **EP/CP/TP/ETP/PP on native HF models, no Megatron conversion** (DeepEP for MoE expert parallelism).
- **EP+TP and pure ETP** shapes that other HF-native tools don't compose (Axolotl composes EP with CP, not TP).
- **Full BF16 masters and optimizer state**: `AdamWBF16` with stochastic rounding, about 6 bytes per parameter, where the other tools keep fp32 masters.
- **SMPO** and **Offline GRPO** (pre-scored completions), which the other tools lack.
- **Asynchronous multi-turn RL**: Ray rollout actors overlap training through a prefetch queue, the vLLM or SGLang server runs apart from the trainer with NCCL weight sync, and environments ship built in. It needs no Megatron backend and no veRL.
- Native `s3://` datasets and FA4-on-Blackwell.

## Framework comparison

Versions compared: TRL 1.14.2 and Accelerate 1.11.0, the releases Halo pins, then Unsloth, Axolotl 0.19.0, MS-SWIFT 4.0, veRL with its Megatron backend and Megatron-LM/Core. Every TRL cell describes 1.14.2; the throughput comparisons ran TRL 1.17.1. "Via Megatron" means the tool needs a Megatron backend and an HF↔MCore checkpoint conversion, and "—" marks a layer the others build on.

| Feature | Halo | HF TRL | Accelerate | Unsloth | Axolotl | MS-SWIFT | veRL | Megatron-LM |
|---------|:------------:|:------:|:----------:|:-------:|:-------:|:--------:|:----:|:-----------:|
| SMPO (reference-free PO) | **Yes** | No | — | No | No | No | No | No |
| Offline GRPO (pre-scored) | **Yes** | No | — | No | No | No | No | No |
| EP for MoE (no conversion) | **DeepEP** | No | No | No | **DeepEP** (v0.17) | Via Megatron | Via Megatron | MCore format |
| Context Parallelism | **Ulysses (SFT, SMPO, offline GRPO full-FT)** | SFT-only; needs a newer Accelerate | Yes (FSDP2) | No | Yes (ring/seq) | Via Megatron | Via Megatron | MCore |
| Tensor Parallelism | Yes (DTensor) | Via Accelerate; needs a newer Accelerate | Yes (ND-parallel) | No | Yes (experimental) | Via Megatron | Via Megatron | MCore |
| Pipeline Parallelism | **Yes (registered families; EP inside each stage)** | No | Inference only (PiPPy) | No | No | Via Megatron | Via Megatron | MCore |
| Combined EP+CP / EP+TP / pure ETP | **Yes** | No | No (no EP) | No | Partial (EP×CP and EP×CP×FSDP; EP×TP raises) | Via Megatron | Via Megatron | Yes |
| Full BF16 (~6 bytes/param) | **AdamWBF16 + SR** | No (FP32 masters) | Plumbing only | No | bf16 MP only | No | No | No |
| Multi-turn RL | **Async Ray + built-in envs** | Async GRPO + env adapters (OpenEnv, Harbor, OpenReward) | — | Via ART | Async GRPO + NeMo Gym | GYM env | AgentLoop + SGLang | No |
| Native HF models (no conversion) | **Yes (all modes)** | Yes (no EP) | Yes (plumbing) | Yes (no EP/CP/TP) | Yes | MCore for EP/CP/TP | MCore for EP/CP/TP | No |
| Flash Attention (FA4 Blackwell / FA3 Hopper / FA2 fallback) | **Yes** | Inherited (FA2/3) | Inherited | No (FA2) | Yes (FA2/3/4) | Yes | Inherited (FA2) | Via TE |
| Native `s3://` datasets | **Yes** | No | No | No | Yes | No | No | Via MSC |
| Multi-node | **Yes** ([verified topologies](../parallelism/multi-node.md#verified-topologies)) | Via Accelerate | Yes | Paid tiers | Yes | Yes | Yes | Yes |

Megatron-Core stores `torch_dist` sharded checkpoints split by TP/PP/EP/ETP, a format apart from HuggingFace's, so MS-SWIFT, veRL and Megatron-LM all require an HF↔MCore conversion before EP/CP/TP/PP. Halo, Accelerate, TRL, Unsloth and Axolotl work directly on HuggingFace weights; of those, Halo and Axolotl run DeepEP expert parallelism on the upstream HF MoE modules.

Two neighbors sit close. NeMo AutoModel keeps HF checkpoints without a conversion step but ships its own implementation of each supported architecture behind the `transformers` API. transformers itself shards a model at load (`from_pretrained(distributed_config=DistributedConfig(...))`) with FSDP2, TP and EP. Its `ep_size` runs the `ep_dispatch_experts` rule of the family's plan through `DistributedConfig.ep_implementation`: either a torch all-to-all of the routed tokens, or `all_reduce`, which runs every rank's experts on the batch the group shares and sums the outputs (`ep_size == tp_size`).

Measured on transformers 5.20.2 and Accelerate 1.11.0, the transformers `Trainer` trains such a model only at `tp_size=1` (FSDP2 plus token dispatch) and without resume. It, and TRL's trainers that subclass it, run neither TP, CP nor the all-reduce EP path. A load-time TP model needs a newer Accelerate, and CP needs Accelerate's `ParallelismConfig` (`TrainingArguments.parallelism_config`), on which that `Trainer` fails at construction under this Accelerate release.

### When to use which

| Use case | Recommended | Why |
|----------|:-----------:|-----|
| EP+TP or pure ETP on MoE | **Halo** | Expert shapes other HF-native tools don't compose |
| Memory-constrained full fine-tuning | **Halo** | AdamWBF16, about 6 bytes per parameter |
| Long-context training (a sequence split across up to one NVLink domain) | **Halo** | CP splits sequences; combines with EP |
| MoE wider than one NVLink domain, on HF weights | **Halo** | PP across domains, EP inside each stage |
| SMPO or Offline GRPO | **Halo** | Unique methods |
| Multi-turn RL with tool environments | **Halo** | Ray actors, NCCL sync, built-in envs |
| Config-driven SFT/DPO/GRPO over many models (incl. FSDP+EP) | Axolotl | YAML, DeepEP EP (v0.17), s3/GCS data, FA2/3/4 |
| A hand-written loop needing only FSDP2 + TP + CP | Accelerate | The plumbing layer, no trainer overhead |
| Single-GPU LoRA/QLoRA on consumer hardware | Unsloth | Extreme VRAM efficiency, free tier |
| SFT/DPO on single node, standard models | HF TRL | Simplest setup, largest community |
| Online PPO/GRPO with many algorithm variants | veRL or MS-SWIFT | Purpose-built for online RL |
| Broad model coverage + no-code UI | MS-SWIFT | 600+ models, Gradio Web UI |
| Dense pre-training at 1000+ GPU scale | Megatron-LM | TE/FP8 kernels, peak utilization |

Measured throughput against TRL, NeMo AutoModel, Megatron Bridge, Axolotl, MS-SWIFT and Unsloth:
[Throughput Benchmarks](../optimization/throughput-benchmarks.md#full-parameter-sft-framework-comparison); the TRL side in
[Halo vs stock TRL](../optimization/halo-vs-stock-trl.md).

Notes on individual frameworks:

- **Accelerate** is the foundation layer Halo builds on (the launcher and the FSDP2/DTensor TP/CP plumbing over native HF). It ships no trainers, RL, MoE/EP, attention kernels or `s3://` loading.
- **Megatron-LM** adds deeper TE/FP8 optimization for 1000+ GPU dense pre-training; its alignment is split across four repos and needs MCore conversion. On large NVLink domains FSDP2 with EP/TP avoids the pipeline bubble, and Halo keeps [pipeline parallelism](../parallelism/pipeline-parallelism.md) for crossing domains ([When PP is worth it](../parallelism/README.md#when-pipeline-parallelism-is-worth-it)).
- **Axolotl** 0.19.0 closes most of the EP gap, with DeepEP on native HF, no conversion, and EP composed with CP and FSDP. It offers config-driven YAML, s3/GCS data, FA2/3/4, and async-GRPO with NeMo Gym. Halo still adds SMPO, Offline GRPO, EP+TP, pure ETP and full BF16; Axolotl's EP×TP raises.
- **NVIDIA NeMo RL** runs alignment on DTensor (FSDP2+TP+CP) or Megatron-Core, with MCore conversion on the Megatron path; its capabilities span four repos.
- **SkyRL** has RL and a native SFT trainer (v0.3.0), with no DPO, reward or distillation. Its async dispatcher runs about 1.55× over naive batching, and EP/CP/TP need its Megatron backend.

## Model compatibility

Any HuggingFace `AutoModelForCausalLM` works with standard FSDP, and any model carrying a `tp_plan`
gets TP. Advanced parallelism (EP, CP, ETP, PP) needs per-family registration, not a model
reimplementation or a checkpoint conversion.

For EP, that is a frozen `MoEFamilySpec` holding the family's facts plus an EP layer under
`halo/distributed/expert_parallel/families/` subclassing `EPMoELayerBase`, declaring
its `HF_MODULE_NAMES` and pointing `FAMILY` at the spec, with `MOE_LAYER_MAP` built from the roster's
imports; for PP, a validated `PPFamilySpec` in `PP_FAMILY_SPECS`. Nineteen MoE families ship an EP layer;
the per-family × per-mode matrix is
[Supported Models](../models/README.md), and [Adding a New Model](../models/adding-a-model.md) is the
procedure. Trainer × parallelism support is separate:
[Trainer Compatibility](trainer-architecture.md#trainer-compatibility).

## Key dependencies

Pinned versions: [Docker](../infrastructure/docker.md) (images) and `pyproject.toml` / `uv.lock` (Python).

> [!WARNING]
> **Rollout servers run as separate Docker containers**
>
> vLLM and SGLang each pin their own torch/transformers stack, and neither is in the training environment. Each runs as an isolated container (`Dockerfile.vllm` + `docker-compose.vllm.yml`, `Dockerfile.sglang` + `docker-compose.sglang.yml`). The training container talks to the server over HTTP (generation) and an NCCL weight-sync client (`halo/weight_sync/`).
