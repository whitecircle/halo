# Why this framework

Halo is built on HuggingFace Transformers, Accelerate and TRL, and every distributed trainer is a subclass of a TRL, Transformers or SentenceTransformers trainer. Halo adds:

- **EP/CP/TP/ETP/PP on native HF models, no Megatron conversion** (DeepEP for MoE expert parallelism).
- **EP+TP and pure ETP** shapes that other HF-native tools don't compose (Axolotl composes EP with CP, not TP).
- **Full BF16 masters and optimizer state**: `AdamWBF16` uses stochastic rounding and needs about 6 bytes per parameter, where the other tools keep fp32 masters.
- **SMPO** and **Offline GRPO** (pre-scored completions), which the other tools lack.
- **Asynchronous multi-turn RL**: Ray rollout actors overlap with training via a prefetch queue. The vLLM or SGLang server runs separately from the trainer and receives its weights over NCCL, and environments are built in. No Megatron backend or veRL is required.
- Native `s3://` datasets and FA4-on-Blackwell.

## Framework comparison

The table compares Halo to TRL 1.14.2 and Accelerate 1.11.0, the releases Halo pins, then Unsloth, Axolotl 0.19.0, MS-SWIFT 4.0, veRL with its Megatron backend and Megatron-LM/Core.

"Via Megatron" means that the tool requires a Megatron backend and checkpoint conversion between HF and MCore. "—" marks a layer that the other tools build on. Every TRL cell refers to 1.14.2, although the throughput comparisons were run on TRL 1.17.1.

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

Megatron-Core stores `torch_dist` sharded checkpoints split by TP/PP/EP/ETP, which is a different format from HuggingFace's, so you have to convert between HF and MCore before you can do EP/CP/TP/PP with MS-SWIFT, veRL or Megatron-LM. Halo, Accelerate, TRL, Unsloth and Axolotl all work directly with HuggingFace weights, and of those, Halo and Axolotl can run DeepEP expert parallelism on the upstream HF MoE modules.

The closest options are NeMo AutoModel and transformers itself. NeMo AutoModel uses HF checkpoints without converting them, but it ships its own implementation of each supported architecture behind the `transformers` API. transformers can shard a model at load time with FSDP2, TP and EP (`from_pretrained(distributed_config=DistributedConfig(...))`). Its `ep_size` runs the `ep_dispatch_experts` rule of the family's plan through `DistributedConfig.ep_implementation`. That is either a torch all-to-all of the routed tokens or `all_reduce`, which runs every rank's experts on the batch the group shares and sums the outputs (`ep_size == tp_size`).

Measured on transformers 5.20.2 and Accelerate 1.11.0, the transformers `Trainer` can train such a model only at `tp_size=1` (FSDP2 with token dispatch) and without resume. It doesn't support TP, CP, or the all-reduce EP path, and neither do TRL trainers that subclass it. A model loaded with TP needs a newer Accelerate, and CP needs Accelerate's `ParallelismConfig` (`TrainingArguments.parallelism_config`), which makes this `Trainer` fail at construction under this Accelerate release.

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

[Throughput Benchmarks](../optimization/throughput-benchmarks.md#full-parameter-sft-framework-comparison)
has the measured throughput against TRL, NeMo AutoModel, Megatron Bridge, Axolotl, MS-SWIFT and Unsloth.
[Halo vs stock TRL](../optimization/halo-vs-stock-trl.md) has the TRL side.

Notes on individual frameworks:

- **Accelerate** is the foundation layer Halo builds on. It provides the launcher and the FSDP2/DTensor TP/CP plumbing over native HF. It does not provide trainers, RL, MoE/EP, attention kernels or `s3://` loading.
- **Megatron-LM** has deeper TE/FP8 optimization for 1000+ GPU dense pre-training, but its alignment is spread across four repos and requires MCore conversion. On large NVLink domains, FSDP2 with EP/TP avoids the pipeline bubble, and Halo keeps [pipeline parallelism](../parallelism/pipeline-parallelism.md) for crossing domains ([When PP is worth it](../parallelism/README.md#when-pipeline-parallelism-is-worth-it)).
- **Axolotl** 0.19.0 closes most of the EP gap. It runs DeepEP on native HF models without conversion, composes EP with CP and FSDP, and has config-driven YAML, s3/GCS data, FA2/3/4 and async-GRPO with NeMo Gym. Halo still adds SMPO, Offline GRPO, EP+TP, pure ETP and full BF16. On EP×TP, Axolotl raises.
- **NVIDIA NeMo RL** runs alignment on DTensor (FSDP2+TP+CP) or on Megatron-Core, and the Megatron path requires MCore conversion. Its capabilities are spread across four repos.
- **SkyRL** has RL and a native SFT trainer (v0.3.0), with no DPO, reward or distillation. Its async dispatcher runs about 1.55× over naive batching, and EP/CP/TP need its Megatron backend.

## Model compatibility

Any HuggingFace `AutoModelForCausalLM` works with standard FSDP, and any model with a `tp_plan` gets
TP. Advanced parallelism (EP, CP, ETP, PP) requires registering the model family, but you don't need
to reimplement the model or convert the checkpoint.

For EP, a family is registered as a frozen `MoEFamilySpec`, which holds the family's facts, plus an EP layer
under `halo/distributed/expert_parallel/families/`. The layer subclasses `EPMoELayerBase`, declares its
`HF_MODULE_NAMES`, and sets `FAMILY` to the spec. `MOE_LAYER_MAP` is built from the roster's imports. For PP,
a family is a validated `PPFamilySpec` in `PP_FAMILY_SPECS`. Twenty MoE families have an EP layer; the
per-family × per-mode matrix is in [Supported Models](../models/README.md), and
[Adding a New Model](../models/adding-a-model.md) describes the process. Trainer × parallelism support is
separate and is listed in [Trainer Compatibility](trainer-architecture.md#trainer-compatibility).

## Key dependencies

Pinned versions are in [Docker](../infrastructure/docker.md) for the images and in `pyproject.toml` / `uv.lock` for Python.

> [!WARNING]
> **Rollout servers run as separate Docker containers**
>
> vLLM and SGLang each pin their own torch/transformers stack, so neither is in the training environment. Instead, each runs in its own container (`Dockerfile.vllm` + `docker-compose.vllm.yml`, `Dockerfile.sglang` + `docker-compose.sglang.yml`), and the training container talks to the server over HTTP (for generation) and an NCCL weight-sync client (`halo/weight_sync/`).
