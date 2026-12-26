# MCP Environment

`NativeMCPClientEnvironment` (`halo/environments/protocols/mcp.py`, registry name `mcp`) connects to a [Model Context Protocol](https://modelcontextprotocol.io/) server and exposes its tools as native function calls.

It extends `AsyncNativeToolUseEnvironment`, so you get the same turn budget and reward as the [native protocol](native-tool-use.md), but with `tool_success_reward` raised to `0.1`. The MCP SDK is already in the image. If you use stdio, the server launcher must be on the `PATH` of the rollout actors and of the GRPO trainer ranks that lead rollouts. For SSE, those same processes must be able to reach `server_url`.

## Configuration

```yaml
environment_type: mcp

environment_kwargs:
  mcp_server: filesystem
```

| Knob | Default | Effect |
|---|---|---|
| `mcp_server` | `filesystem` | Stdio preset to spawn; read by the factory, not the class |
| `transport` | `stdio` | `sse` connects to a running server instead; any other value raises |
| `server_url` | `None` | Required under `sse`, refused under `stdio` |
| `env_vars` | `{}` | Satisfies or overrides a preset's credentials, or its scratch file (`MEMORY_FILE_PATH`) |
| `episode_scratch` | `true` for `filesystem` and `memory` | Whether the scratch directory a `filesystem` server is jailed to, or a `memory` server keeps its graph file in, is per episode or per environment. `true` gives each episode its own server and directory, removed with the episode. `false` gives the environment one server and directory, removed when it closes. Refused for a preset that takes no directory |
| `tool_budgets` | `{}` | Per-tool episode caps on the server's tools ([Tool budgets](native-tool-use.md#tool-budgets)). The names are checked when the tools are discovered, so one the server does not list fails startup discovery |

- A preset's credentials are resolved when the environment is constructed, so a missing key raises at
  launch.
- An `sse` config spawns nothing. It raises if you pass `mcp_server`, `env_vars` or any other spawn option.

## Tools

When the rollout environment is first reset, it discovers the tools and gives them to the model as the server
wrote the schema, including array `items`, nested objects and `anyOf`, but without the `$schema` draft URL.
Admission still checks the declared properties, so a call with extra keys that `additionalProperties` or
`patternProperties` would allow is refused before it reaches the server. A call that hangs returns a tool
error after 120 s.

Tool results are passed to the model as newline-joined text. `TextContent` blocks and embedded text resources
are passed through as-is. Resource links are formatted with their name, URI and description. Images, audio and
embedded blobs are rendered as `[Binary data: N bytes]`, with N the decoded byte size, or
`[Binary data: N base64 chars]` if decoding fails. If the result has no nonempty `TextContent` block and it
has `structuredContent`, Halo appends the JSON of `structuredContent` (or returns it alone if `content` is
empty). If `isError` is set, the formatted text is raised as a tool error.

At startup, Environmental GRPO runs a tool discovery to check the context window and render prompts on the
trainer side. The training leader shares its tool schema with its TP or ETP group. Each probe closes its
discovery connection before proceeding, and no episode servers are started. If the discovery fails, or it
returns no tools, the startup fails. The server must advertise the same ordered tool schema to the trainer and
the rollout actors.

The `filesystem` server's allowlist is a fresh directory under `TMPDIR`. With `episode_scratch`, the first
tool call of an episode starts a new server over a directory of its own, so episodes running concurrently,
such as the siblings in a GRPO group, never read each other's files. If the server dies in the middle of an
episode, it is restarted over the same directory. When the episode is released, the server is stopped and the
directory is removed.

The `memory` server keeps its knowledge graph in `memory.jsonl` (`MEMORY_FILE_PATH`), in the same kind of
scratch directory as `filesystem`. So with `episode_scratch` on, each episode starts with an empty graph,
and no episode or run ever reads another's entities. Like `filesystem`, it then starts one `npx` server
per episode in flight.

If you set `MEMORY_FILE_PATH` in `env_vars`, the server uses that file instead of the scratch one. A
single server then reads and writes that graph for every episode, `episode_scratch` defaults to `false`,
and `true` is refused.

| `mcp_server` | Credential | Tools |
|---|---|---|
| `filesystem` | — | File operations, jailed to a scratch directory (`episode_scratch`) |
| `fetch` | — | HTTP fetch for web content (`uvx`) |
| `memory` | — | Knowledge-graph memory, kept in a scratch directory (`episode_scratch`) |
| `brave_search` | `BRAVE_API_KEY` | Brave web search |
| `github` | `GITHUB_PERSONAL_ACCESS_TOKEN` | GitHub API |
| `slack` | `SLACK_BOT_TOKEN`, `SLACK_TEAM_ID` | Slack messaging |

## Evaluation

```bash
python scripts/environments/inference/eval_env.py \
    --env_type mcp --env_kwargs '{"mcp_server": "fetch"}' \
    --dataset <hf-id-or-dir> --split test --prompt_field prompt --answer_field answer \
    --base_url http://localhost:8000/v1 --model <served-model> --num_examples 10
```

[Evaluation](../../evaluation.md) covers the flags and the `--training_config` contract.

## From Python

A stdio server outside the presets is launched from the constructor:

```python
from halo.environments.protocols.mcp import NativeMCPClientEnvironment

env = NativeMCPClientEnvironment(
    server_command="npx",
    server_args=["-y", "<npm-package>"],
    server_env={"API_KEY": "..."},
)
```

## Related pages

- [Native Tool-Use](native-tool-use.md) covers the protocol, its knobs and its reward.
- [Environments](../README.md) holds the registry and the common knobs.
