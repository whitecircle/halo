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

Describe the task. The `parallelism`, `optimize`, `debug`, `docs`, `docs-benchmark`, `voice` and
`visuals` skills will trigger on their own when relevant. The rest only run when you name them:
`/launch`, `/checkpoints`, `/data`, `/add-model`, `/rl-setup`, `/write-tests`.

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
| `docs-benchmark` | writes and owns JSON doc-retrieval test suites in your agent harness, checked live in CI inside a sandboxed `pi` harness |
| `voice` | keeps machine-writing patterns out of text people read (PRs, issues, commits, release notes, this guide), with a pattern catalog and a scanner that counts them |
| `visuals` | writes a doc figure or a White Circle social graphic as an HTML page in the shared figure style and renders it to a PNG |

## What the agent reads

Every skill works from [`agent-docs/`](../agent-docs/README.md) ↗, the same reference this guide
points to. The skills live in [`skills/`](../skills/) ↗ at the repo root as plain Markdown in the
[Agent Skills](https://agentskills.io) format, so any tool can read them. They're tracked in the
repo and copied into the images, so a local checkout and the in-image agent both find them with no
extra setup.

The agent reads its rules from `CLAUDE.md`, which is also symlinked as `AGENTS.md` for other
scaffolds.
