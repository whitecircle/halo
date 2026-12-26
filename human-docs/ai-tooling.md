# AI tooling

The training images come with skills that teach coding agents how this codebase works, including its
configs, limits and common mistakes. [Claude Code](https://github.com/anthropics/claude-code) is not
installed by default, but you can install it either when building the image with
`--build-arg INSTALL_CLAUDE_CODE=1`, or in a running container with
`curl -fsSL https://claude.ai/install.sh | bash`.

## Using it

Start it from a shell inside the container, with your own subscription or API key:

```bash
cd /workspace && claude
```

Describe what you want to do. Some skills kick in on their own when they're relevant: `parallelism`,
`optimize`, `debug`, `docs`, `voice` and `visuals`. The rest only run when you name them: `/launch`,
`/checkpoints`, `/data`, `/add-model`, `/rl-setup` and `/write-tests`.

| Skill | What it does |
| --- | --- |
| `launch` | assembles and runs a training/test job: image, mounts, GPU count, detach |
| `parallelism` | produces a valid EP/CP/TP/ETP/PP layout for your model and hardware, and rejects invalid ones before they cost a run |
| `optimize` | recommends throughput/memory levers for a config, and names the ones that don't help at Halo's MoE shapes |
| `debug` | routes a hang, OOM, NaN, or NCCL/DeepEP fault to the right helper and fix |
| `checkpoints` | merging shards and adapters, converting, resuming, loading into vLLM |
| `data` | dataset format per method, and offline tokenize/pack/shard when worth it |
| `rl-setup` | wires up the online RL methods: rollout container, NCCL weight sync, environments |
| `add-model` | integrates a new model family (EP layer, registries, tests) |
| `write-tests` | writes CPU/GPU tests that actually fail when behavior breaks |
| `docs` | maintains `agent-docs/`, this guide and `skills/` under the style charter |
| `voice` | keeps machine-writing patterns out of text people read (PRs, issues, commits, release notes, this guide), with a pattern catalog and a scanner that counts them |
| `visuals` | writes a doc figure or a White Circle social graphic as an HTML page in the shared figure style and renders it to a PNG |

## What the agent reads

Every skill works from the same reference this guide points to,
[`agent-docs/`](../agent-docs/README.md) ↗. The skills themselves are plain Markdown in
[`skills/`](../skills/) ↗ at the root of the repo, in the [Agent Skills](https://agentskills.io)
format, so any tool can read them. They're tracked in the repo and copied into the images, so you
don't need any extra setup for a local checkout or the in-image agent to find them.

The rules the agent reads are in `CLAUDE.md`, which is also symlinked as `AGENTS.md` for other
scaffolds.
