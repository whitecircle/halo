# GRPO

Group Relative Policy Optimization scores a prompt's completions against each other and needs no learned value
model. In its simplest form, for prompt `x` with completions `{y1..yk}` and rewards `{r1..rk}`, the advantage
is `A(yi) = normalize(ri - mean(r))` and the loss is `L = -E[A(yi) * log pi(yi|x)]`. Each method's page gives
the advantage rule and the loss it runs.

| | Offline GRPO | Online GRPO (RLVR) | Async GRPO with Environments |
|---|---|---|---|
| Trainer | `OfflineGRPOTrainer` | `DistributedOnlineGRPOTrainer` | `DistributedAsyncEnvironmentalGRPOTrainer` |
| Script | `grpo/offline.py` | `grpo/online.py` | `grpo/environmental.py` |
| Generation | None, pre-collected | Online, vLLM only | Online, vLLM or SGLang (`rollout_backend`), driven by Ray actors |
| Rewards | Pre-scored in the dataset | [`rewards:` terms](rewards/README.md): `accuracy`, `format` and the [external terms](rewards/README.md#common-options) | [`rewards:` terms](rewards/README.md): the `environment` grade plus the [external terms](rewards/README.md#common-options) |
| Turns | Single | Single | Multi-turn (single-turn environments exist) |
| Config | `OfflineGRPOConfig` | TRL `GRPOConfig` | TRL `GRPOConfig` + `EnvironmentConfig` + `AsyncRolloutConfig` |
| Infrastructure | Training only | Training + one vLLM server | Training + rollout servers + Ray |
| CP | Full fine-tuning (CP, EP+CP) | No | No |
| PP | Full fine-tuning (PP, PP+EP, PP+ETP) | No | No |
| Best for | Large pre-scored datasets, no generation cost | Single-turn verifiable answers: math, structured output | Tool use, code generation, environment feedback |

All three trainers extend `DistributedTrainerMixin` and run under EP, TP, pure ETP, EP+TP and EP+ETP. Online GRPO only runs against a vLLM server ([Server mode only](online.md#server-mode-only)).

## Launch

Offline GRPO does not need a server ([Launch](offline.md#launch)). Online GRPO and Async GRPO generate
against servers on GPUs that the trainer does not use. In compose, vLLM uses GPU 7 and the trainer uses the
other seven by default ([Online launch](online.md#launch),
[Async quickstart](../async-grpo/README.md#quickstart)).

## Pages

- [Offline GRPO](offline.md)
- [Online GRPO (RLVR)](online.md)
- [Reward Terms](rewards/README.md): the `rewards:` list the online and environment arms read.
- [Async GRPO with Environments](../async-grpo/README.md) and its [environments](../async-grpo/environments/README.md)

For pairwise preferences use [SMPO](../preference/smpo.md) or [DPO](../preference/dpo.md). The
[Training Methods Overview](../README.md) lists every method.
