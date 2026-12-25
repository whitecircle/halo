---
name: docs-benchmark
description: >-
  Use in your coding-agent harness (Claude Code, Codex, pi, Antigravity) to write, own, update, and
  validate JSON retrieval test-case suites from a repository's codebase and Markdown documentation.
  Once committed after first setup, the suite runs live on every CI check inside a bubblewrap-
  sandboxed pi agent harness across multiple OpenRouter models.
allowed-tools: [Read, Edit, Write, Grep, Glob, Bash]
paths:
  - README.md
  - agent-docs/**
  - human-docs/**
  - skills/docs-benchmark/**
  - .github/actions/docs-retrieval-benchmark/**
  - .github/workflows/docs-retrieval-benchmark.yml
---

# Docs Benchmark

Your interactive coding-agent harness writes and owns the documentation retrieval test suite in the
repository. After initial setup, the committed JSON suite is live in GitHub Actions and checked on
every matching pull request and dispatch. Test cases are never synthesized inside the CI loop, and CI
never falls back to bare HTTP chat-completion calls: every episode runs through the real `pi` coding
agent (`@mariozechner/pi-coding-agent`) confined inside a `bubblewrap` (`bwrap`) read-only Linux
namespace jail over only the target Markdown snapshot.

[`skills/docs-benchmark/scripts/benchmark_retrieval.py`](scripts/benchmark_retrieval.py) validates the
suite offline with `--validate-only` and drives the sandboxed `pi` runs in
`.github/actions/docs-retrieval-benchmark/action.yml`.

## Setup and ownership in your agent harness

1. Survey the codebase and documentation. When setting up the benchmark on a repository for the first
   time, inspect `README.md`, the documentation folders, and the backing implementation modules. When
   updating tests alongside a feature or doc pull request, read `git diff` over both code and Markdown
   pages so the suite stays synchronized with current behavior.
2. Write or update the tracked JSON query file, such as `skills/docs-benchmark/halo_queries.json` in
   Halo or `<repo>/docs-benchmark-queries.json` in another repository. Each object in the JSON array
   requires five fields:
   - `query_id`: unique snake_case identifier such as `halo_01_<topic>`.
   - `gold_pages`: non-empty list of repo-relative `.md` paths that state the answer.
   - `question`: a realistic technical question an engineer or coding agent would ask.
   - `choices`: 2 to 4 mutually exclusive short identifiers or literal values.
   - `gold_choice`: the exact element of `choices` that holds in the source code and target docs.
3. Apply five authoring rules to every test case:
   - Force real search and reading. Never name the target `.md` file or section heading in `question`,
     and paraphrase the prose instead of copying a long literal string that a single `grep` match
     answers without reading surrounding lines.
   - Target load-bearing conditions and sharp boundaries: polarity words (`only`, `unless`, `except`,
     `never`), clause attachment when a sentence has two subjects, numeric thresholds, failure modes,
     and execution order across ranks or passes.
   - Ground `gold_choice` in source code whenever code exists. If a prose edit invert-splits a rule
     away from the code, anchoring `gold_choice` to the code makes the live CI check fail on that PR.
   - Make distractors in `choices` plausible misreadings such as an inverted divisibility check, `all`
     versus `only`, or an adjacent limit that a clear passage rules out unambiguously.
   - Delete or revise entries when a documented feature is intentionally removed or redesigned.
4. Validate the suite offline before committing, which requires no `OPENROUTER_API_KEY`:

   ```bash
   python3 skills/docs-benchmark/scripts/benchmark_retrieval.py \
     --repo-root . \
     --doc-paths auto \
     --queries-file skills/docs-benchmark/halo_queries.json \
     --validate-only
   ```

5. Commit the JSON file. From that commit onward, `.github/workflows/docs-retrieval-benchmark.yml`
   runs the suite live on documentation changes.

## How the live CI sandbox runs each test

For each `(model, revision, query, repetition)` trial, `benchmark_retrieval.py` materializes only the
Markdown files for that git revision into an ephemeral directory and launches `pi` inside `bwrap`:

- `bwrap --clearenv` mounts system binaries and libraries read-only, replaces `/home`, `/root` and
  `/tmp` with fresh tmpfs mounts, binds only the isolated Markdown snapshot at `/workspace`, and
  unshares PID, IPC and UTS namespaces. Source code, `.git` history, host credentials, and the
  `halo_queries.json` ground-truth answers do not exist inside the jail.
- `pi` runs in `--mode json` with `--tools read,grep,find,ls` (`bash`, `edit` and `write` disabled) and
  all host extensions, skills, sessions and context files turned off, using an isolated
  `PI_CODING_AGENT_DIR/models.json` generated for the requested OpenRouter model slugs.
- The runner parses `pi`'s JSONL event stream to record assistant turns, `grep`, `read`, `find` and
  `ls` tool calls, `thinking_chars` from `thinking` blocks, `output_tokens` and `input_tokens`,
  wall-clock latency, page hit rate, and answer accuracy.
- Live CI gating checks `--min-accuracy` on the `head` revision (default `70%` in the action) and
  `--max-accuracy-drop` relative to `base` (default `10` percentage points), failing the job if a doc
  change breaks documented answers while still publishing the full Markdown report and artifact.

## Running the sandboxed benchmark locally

With `bwrap`, `pi` (`npm install -g @mariozechner/pi-coding-agent`) and `OPENROUTER_API_KEY` available
on a Linux host, run the same sandboxed multi-model check locally:

```bash
python3 skills/docs-benchmark/scripts/benchmark_retrieval.py \
  --repo-root . \
  --doc-paths auto \
  --queries-file skills/docs-benchmark/halo_queries.json \
  --models "google/gemini-helium,openai/gpt-6.3-astra,openai/gpt-6-luna,anthropic/claude-haiku-5.5" \
  --revisions base=HEAD~1 head=HEAD \
  --repetitions 2 \
  --sandbox bwrap \
  --min-accuracy 70 \
  --max-accuracy-drop 10 \
  --output-json /tmp/docs-bench.json \
  --output-markdown /tmp/docs-bench.md
```

## Interpreting the CI report

- **Reasoning length** tracks `thinking_chars` (characters across `pi` thinking blocks) and
  `output_tokens` (total completion plus reasoning tokens billed by OpenRouter) with 95% bootstrap
  confidence intervals. Internal contradictions or ambiguous scope lengthen thinking traces before `pi`
  commits to an answer.
- **Tool calls** counts `pi`'s read-only filesystem actions (`grep`, `read`, and `find` plus `ls`).
  Clear headings and direct terminology cut redundant `grep` and `read` hops.
- **Paired bootstrap comparisons** resample matched `(query_id, rep)` pairs (`--bootstrap-samples`,
  default `10000`) to report differences, 95% confidence intervals, and two-sided p-values across
  models and across `head - base` revisions.
