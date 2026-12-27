# Contributing

Every command has a corresponding `make` target, with the Docker invocation in one place in the
`Makefile` (`make help` lists the targets). The CI test tiers use the same targets.

## Ground rules

- **The host has no usable Python.** PyTorch, DeepEP and Flash Attention are only in the images, so
  you run code inside one. In there `python`, `torchrun`, `pytest` and `ruff` are on `PATH`, because
  uv installs into the system interpreter and there is no venv.
- The gates `make lint`, `make format`, `make precommit` and `make docs` run on the host. ruff runs through
  `uvx ruff@$(RUFF_VERSION)` (the version pinned in `uv.lock`), or from the `ruff` on `PATH` if uvx is
  missing. The docs target needs only Python 3.12 and its standard library. Tests and benchmarks run in the
  image.
- Credentials live in the repo-root `.env` (`cp .env.example .env`): the GPU `make` targets pass it
  with `--env-file` and fail without the file
  ([Development Environment → Environment variables](development-environment.md#environment-variables)).
- Write markdown as plain GitHub markdown and put it in `agent-docs/`, `human-docs/` or `skills/`, except
  for the root files (`README`, `CONTRIBUTING`, `SECURITY`, `CODE_OF_CONDUCT`, `AGENTS.md`, `CLAUDE.md`,
  `.github/*`). Scratch markdown goes to `/tmp`.
- Large outputs go to a verified large volume. The `make` targets put the caches and `TMPDIR` under
  `HALO_SCRATCH`. If it is not set, it resolves to the local mount other than `/` with the most free space,
  so check that mount with `findmnt` or `df -h`, or export the variable
  ([Docker → Standard training launch](../infrastructure/docker.md#standard-training-launch)).

## The gate (read first)

Every change starts as an accepted issue, and a maintainer comments `/approve @you` on it before you open a
PR. An unapproved PR is closed automatically. The rules are in [`CONTRIBUTING.md`](../../CONTRIBUTING.md)
and the workflow mechanics in [Continuous Integration](../infrastructure/ci.md#contribution-gate).

## Dev setup

```bash
# Outside contributors: fork on GitHub first — there is no push access to whitecircle/halo.
git clone https://github.com/<your-handle>/halo.git   # maintainers: whitecircle/halo
cd halo

cp .env.example .env
# Build the image under the name the make targets use: B200 (SM100) / B300 (SM103); build-hopper for H100/H200 (SM90).
# A checkout of main needs an image built from it. A published image runs the checkout of its own release tag, so
# after git checkout v<version> you can pull it instead:
#   docker pull public.ecr.aws/whitecircle/halo:blackwell-<version>
#   docker tag public.ecr.aws/whitecircle/halo:blackwell-<version> halo:blackwell
make build-blackwell
make check-lock               # check uv.lock installs into the image
make seed-hf-cache            # configs + tokenizers the CPU tests read into HF_CACHE (no weights)
make test-cpu                 # sanity check; needs Docker, not a GPU
```

The CPU tier needs the image's Triton build. A bare `uv.lock` install gets PyPI's `triton==3.6.0`, on which
the interpreted tests of kernels with a runtime loop bound fail;
`tests/cpu/kernels/test_triton_interpreter.py` names the cause in one failure.

Any run target takes `IMAGE=` to run on a different image, e.g. `make test-cpu IMAGE=halo:hopper`. The
`build-*` and `push-*` targets use their own tags. See [Docker](../infrastructure/docker.md) for what each
image contains and how it is built.

## Dev loop

| Step | Command | Where it runs |
|------|---------|---------------|
| Format | `make format` | host (`ruff format`) |
| Lint | `make lint` | host (`ruff check`) |
| Lint + format-check | `make precommit` | host |
| Same gates on every commit (optional) | `pipx install pre-commit && pre-commit install` | host (`.pre-commit-config.yaml`) |
| CPU tests | `make test-cpu` | image (no GPUs) |
| Core GPU tests (pre-merge, GPU changes) | `make test-gpu-core` | image (`-m "gpu and core"`) |
| Full GPU tests (heavy tier) | `make test-gpu-full` | image (`-m gpu`) |
| vLLM-server GPU tests | `make test-gpu-vllm` | image (`-m "gpu and vllm_server and ($SERVER_TIER)"`) |
| SGLang-server GPU tests | `make test-gpu-sglang` | image (`-m "gpu and sglang_server and ($SERVER_TIER)"`) |
| Throughput and peak memory hold to the committed baselines | `make bench BAND=1` | image (8 GPUs) |
| A structural change only moves code | `make verify-move BASE=<sha>` | image (no GPUs) |
| Every CPU saver writes what it wrote at `BASE` | `make verify-artifacts BASE=<sha>` | image (no GPUs) |
| EP forward, backward and gradients match `BASE` bit for bit | `make verify-ep BASE=<sha> [TIER=gpu]` | image (`TIER=gpu`: 4 GPUs) |
| Ulysses CP attention and model match `BASE` | `make verify-cp BASE=<sha> [TIER=gpu]` | image (`TIER=gpu`: 2 GPUs) |
| The efficiency callback reports what it reported at `BASE` | `make verify-efficiency BASE=<sha>` | image (no GPUs) |
| Docs links, anchors and code references | `make docs` | host (`scripts/docs/check_links.sh`) |

The server tiers need their compose server already serving on a GPU outside `TRAINER_CUDA_DEVICES`
(default `0,1,2,3,4,5,6`), which the target pins as the trainer's `CUDA_VISIBLE_DEVICES`. Weight sync is
an NCCL broadcast, and a rank cannot broadcast to itself.

Without `EFA=1`, the targets force the no-fabric recipe that both compose bases use by default. With `EFA=1`, they pass `/dev/infiniband` and the fabric variables instead, matching a server started with its EFA overlay ([Rollout Servers → Servers on other nodes](../infrastructure/rollout-servers.md#servers-on-other-nodes-efa)). On top of that, the SGLang server needs only the trainer's cuMem setting, which its image and compose file default to ([NCCL transport](../infrastructure/rollout-servers.md#nccl-transport-sglang)).

Each server tier runs one pass per served model, and the tests broadcast the trainer's own weights into the
served model and assert the served policy moved, so the server and the trainer hold the same checkpoint.
`SERVER_TIER` defaults to `not moe and not untied_dense`, for a server on `Qwen/Qwen3-0.6B`. The MoE passes
restart the vLLM server on `Qwen/Qwen3-30B-A3B-Instruct-2507` for `SERVER_TIER='moe and not gptoss'` and on
`unsloth/gpt-oss-20b-BF16` for `SERVER_TIER='moe and gptoss'`, while SGLang's MoE pass serves gpt-oss alone
(`SERVER_TIER=moe`). The vLLM `SERVER_TIER=untied_dense` pass serves `Qwen/Qwen3-8B` for the two dense
`lora_head_fsdp_zero3` rows, whose LoRA adapter on `lm_head` needs a head not tied to the input embedding.
On either engine the `moe` marker also selects the per-family rows of
`trainers/grpo/test_weight_push_exact.py`, which skip unless `HALO_TEST_PUSH_EXACT_FRESH` is set and the
server serves the row's checkpoint.

The vLLM server needs `VLLM_REASONING_PARSER=qwen3`, because the benchmarks send a per-effort CoT budget
and vLLM returns a 400 for it without a reasoning parser. The target's health guard prints the compose
line. The env-GRPO rows on `Qwen/Qwen3-30B-A3B-Instruct-2507` need a server launched without it, because
that checkpoint does not think and on vLLM 0.32.0 the `qwen3` parser returns its plain answer after a tool
result as reasoning, so the turn comes back empty and `test_env_grpo_e2e.py` fails on tied rewards.

The env-GRPO rows train on a native tool call, so the vLLM server also needs the served family's tool parser
([Tool parsers are per family](../infrastructure/rollout-servers.md#running-it)). The compose default,
`hermes`, parses JSON `<tool_call>` calls only. The gpt-oss pass serves the image's parser plugins instead,
which replace the `qwen3` reasoning parser. They are the Makefile's `VLLM_GPTOSS_PARSERS`, which the health
guard prints into its gpt-oss compose line. A per-family pass (`HALO_TEST_ENV_GRPO_MODEL`) takes its
family's row of that table. Under a wrong parser every call stays text, so each env-GRPO row on the draw
task (all but the one-process `react_math` rows, which send no tool schema) raises by its second round.

SGLang's default, `auto`, reads the tool parser off the chat template where it can and disables it elsewhere, so a
per-family Qwen3-30B pass (`HALO_TEST_ENV_GRPO_SGLANG_MODEL`) needs `SGLANG_TOOL_PARSER=qwen25`
([Tool parsers on SGLang](../infrastructure/rollout-servers.md#tool-parsers-on-sglang)).

```bash
make train CONFIG=examples/sft/qwen3/qwen3-4b-ultrachat.yaml NPROC=8
make train CONFIG=examples/sft/gptoss/gptoss-20b-multinode-ep.yaml \
  NPROC=8 EXTRA="--expert_parallel_size=8 --use_grouped_gemm=true"
make train METHOD=preference/smpo CONFIG=<config>    # METHOD: any `halo launch --list` entry; default sft
```

`make clean` prunes `wandb/`, the ruff and pytest caches and the `$HALO_SCRATCH` test scratch, and
leaves `checkpoints/`, where every example writes its run.

## Code style

- **ruff, line length 119.** The selected rules are
  `E, F, I, W, UP, B, C4, SIM, T20, PLC0415, D200, D202, D210, D300, D419, ERA001`. `make lint` and the
  blocking CI job enforce the full set, and CI also runs `ruff format --check`
  ([Continuous Integration](../infrastructure/ci.md)).
- **No inline imports** (`PLC0415`), in `tests/` as in `halo/`. A function-level import is only for a
  genuinely optional or architecture-specific dependency (`flash_attn`, `deep_ep`, `deep_gemm`), never a
  circular import.
- **One docstring format** (`D200`, `D202`, `D210`, `D300`, `D419`). Use triple double quotes with no
  padding inside them, and never leave a docstring empty. If the docstring is one line, keep it on one
  line, and don't put a blank line after a function's docstring.
- **No commented-out code** (`ERA001`), and a note that happens to parse as Python (`# Default: n * 4`) is
  reworded as prose. `halo/` has no stray `print()` (`T20`). `tests/**` relaxes `E402`, `T20`, `E741`,
  `B007`, `B023` and `SIM117`, and `scripts/**` relaxes `T20`.
- **Reuse over re-implementation.** New trainers extend `DistributedTrainerMixin`, and new parallelism
  layers reuse the EP-layer base hooks ([Trainer Architecture](../reference/trainer-architecture.md)).
- **Naming, named constants, module order, comments and docstrings** follow the Code style section of
  `CLAUDE.md`.
- **A field help is short.** A config or script-argument `help` says what it does and what the default
  means, in one or two sentences, and may end with a `See agent-docs/<page>#<heading>.` pointer that
  the reference check resolves. Rationale and measurements belong in the
  [Configuration Reference](../reference/configuration-reference.md) or the method's page.

## AI-assisted contributions

AI-assisted contributions are welcome on the terms in [`CONTRIBUTING.md`](../../CONTRIBUTING.md#the-one-rule);
`CLAUDE.md` and `AGENTS.md` bind agents and humans alike. PR and issue text, commit messages and
release notes follow the `voice` skill, `skills/voice/SKILL.md`.

## Tests

CPU tests run under pytest. GPU tests are scripts launched through a manifest (`tests/gpu/manifest.py`),
and each row runs under `torchrun`, except a `launcher="python"` row, which runs as one process that starts
its own ranks (e.g. a `halo launch` driver like `trainers/other/test_entry_scripts.py`). Most of the
conventions below are enforced by `tests/cpu/conventions/`.

- Test behavior, never private internals: loss is finite, loss decreases, output shapes are right,
  and unsupported configs are rejected.
- A CPU test file is a plain pytest module that ends with
  `if __name__ == "__main__": raise SystemExit(pytest.main([__file__, "-v"]))`, so running it directly
  executes exactly what `pytest` collects. `tests/cpu/conventions/test_test_conventions.py` refuses any
  other entry point, as well as a hand-listed runner or a printed pass/fail summary.
- The `cpu` marker comes from the path: `tests/conftest.py` applies it to every item under
  `tests/cpu/`, so no file needs to re-declare it in `pytestmark`.
- A sweep over files, recipes or registry rows is one test that loops over the rows. Wrap each row in
  `subtests.test(<row id>)`, pytest's built-in fixture, to get pytest to report the failing row by its id,
  with its assertion, and still run the other rows. Also assert that the row list is not empty, in the sweep
  or in one guard test of the module that reads the same row source, because otherwise an empty loop passes.
  Use one parametrized case per row for rows that build a model, run a step or start a process.
- Imports resolve from the image, not from `sys.path` surgery. `PYTHONPATH=/workspace` is baked in, and
  `tests/conftest.py` puts the repo root on the path, so `from halo...` and `from tests.common...` work
  under `pytest` and a standalone `torchrun`. A tool's driver lives in `halo/`, so a test imports it from
  there (e.g. `from halo.checkpoint.tools.model_merge import merge_models`). `scripts/` is a namespace
  package, so a test that drives a CLI's own parser imports it by dotted path (e.g.
  `from scripts.environments.inference.eval_code_contests import parse_args`).
  `tests.common.repo.load_script_module` loads a file by path when a test needs its own module object, or
  when the file lives outside the packages (e.g. under `docker/`).
- `tests/cpu/conventions/test_references_resolve.py` checks that every first-party reference resolves
  without running anything. It statically resolves each first-party import, `patch` / `monkeypatch` target,
  attribute chain on an imported module or class, dotted name and repo-root path, across the Python and text
  files under `halo/`, `scripts/`, `tests/`, `docker/` and `.github/`, the image builds, `Makefile`,
  `pyproject.toml`, `.env.example`, `.pre-commit-config.yaml` and the recipes. A moved module or a dead
  patch target therefore fails the CPU tier even where only a GPU script names it. An attribute a
  third-party base supplies (`Function.apply`) is listed per base in `_EXTERNAL_BASE_ATTRIBUTES`
  (`scripts/docs/references.py`); text that only reads as a reference is exempted per file in the test's
  `_NOT_REFERENCES`.

  The sweep also checks the binding behind each reference. An import must name the module that defines what it
  takes, because a re-binding module is a second path that keeps a moved symbol reachable. A patch of a module's
  own top-level name must target a name some function reads when it runs, or it intercepts nothing.
- Messages name symbols, not source paths. `tests/cpu/conventions/test_messages_name_symbols.py` fails a
  string in `halo/` or `scripts/` that names a package file by path. An error, warning or field help
  names the function, class or constant its reader acts on. Docstrings are exempt, and a `scripts/` tool
  a user runs keeps its path.
- A move rewrites every reference in the same change: imports (a `from` line is split per destination),
  `patch` / `monkeypatch` / `caplog` / `sys.modules` / `import_module` strings, and repo-root paths. It
  does not leave a re-export. Splice the source text at the AST nodes' offsets, or use libcst in a
  throwaway environment (`uv run --no-project --with libcst <script>`, which leaves `uv.lock` alone);
  never regenerate a file with `ast.unparse`, which drops comments. `make verify-move BASE=<sha>` proves
  the move changed no code ([Move kit](#move-kit)).
- The import layering is enforced by `tests/cpu/conventions/test_import_layering.py`, which reads the
  import graph and checks it against its layer table, `_LAYERS`. A unit may only import units from lower
  rows, `cli` may not import from the package, the tool-safe units may not reach a process group,
  parallelism or rollout sync, one module alone may import `deep_ep` (lazily), and there may not be
  cycles. The test also refuses a raw toolkit env read and asserts that `_LAYERS` equals the table
  [Architecture](../reference/architecture.md#layer-table) renders. `TYPE_CHECKING` imports are exempt.
- Convention tests also run on the hosted runner. The `conventions` job in `.github/workflows/lint.yml` runs the
  files it lists on the standard library and pytest alone, so a listed test reads the source with `ast` and
  takes repo helpers from `tests.common.repo`. A listed test that runs a probe script also names the files the
  probe collects in `_PROBE_COLLECTS` (`tests/cpu/conventions/test_hosted_conventions_are_stdlib.py`).
- Remote code is loaded into the test process's own module cache, because `tests/cpu/conftest.py`
  points `HF_MODULES_CACHE` at a scratch directory per process before transformers is imported. Do not
  redirect the cache inside a test around a `trust_remote_code` load: transformers puts each cache it
  copies into on `sys.path` and never removes it, so the `transformers_modules` package can remain
  bound to the test's temporary directory and break every later local remote-code load in that worker.
- A gloo group a test destroys is freed in the test's own process. A forked `datasets` map worker that freed such
  a group would hang in its destructor, so `tests/cpu/conftest.py` collects garbage after any test that leaves
  more gloo work-loop threads than it started with.
- A `run_gloo_ranks` rank runs each gloo group's works on one thread instead of torch's default of two. In
  torch 2.11, both workers write the group's last-op name without a lock
  ([pytorch/pytorch#179848](https://github.com/pytorch/pytorch/issues/179848)), so two functional all-gathers
  (`DTensor.full_tensor`) that end together free its buffer twice, and the rank aborts on a malloc check or
  faults later in an unrelated free. A gloo group the test process creates itself keeps torch's two.
- A test must not leave its worker as a child subreaper. A CPU launch of the reference driver makes its
  process a child subreaper permanently, which is why `tests/cpu/benchmarks/conftest.py` resets the flag after
  each test there. Otherwise a later sandbox test in the same worker would find it set, because a bubblewrap
  run keeps a flag its process already holds.
- Tests must not leave Ray running in their worker, so `tests/cpu/conftest.py` fails a test at teardown if Ray is up
  at its end and was down at its start, and shuts that Ray down. Otherwise every later test in the worker would find
  `ray.is_initialized()` true, and code that starts Ray only when it is down would join that instance. To prevent
  the code under test from starting Ray, replace `ensure_ray_initialized` on the module that calls it. That function
  reads the `ray` of `halo/environments/rollouts/ray_actors.py`, so stubbing the `ray` of another module leaves the
  real start in place.
- An oracle that a test loads itself is finalized like production loads. Call `finalize_loaded_model` once its
  weights are on their device. Otherwise, transformers 5 leaves the rotary table of a remote-code family as
  uninitialized memory, and that noise in the oracle looks like the parallel run's error.
  `tests/cpu/model_loading/test_load_finalization.py` fails any function that loads by a family's own
  `trust_remote_code` without calling `finalize_loaded_model` in a test file that runs a forward.
- A bf16 MoE oracle only compares rows where the router's top-k margin is larger than bf16 noise. If the
  margin is within bf16 noise, the trainer and oracle can pick different experts, and later layers then
  differ by far more than any tolerance.

  `routing_clear_rows` (`tests/common/offline_grpo.py`) clears a row where a bf16 oracle makes the same
  choices as fp32 and every router's fp32 margin beats twice the largest bf16-vs-fp32 logit difference
  at each position a scored log-prob reads. That bar covers only the oracle's own kernels, and the
  trainer's are unmeasured, so a comparison uses only rows whose margin is also `ROUTING_HEADROOM` times
  that difference. The KL batch takes two of them: rows with twice that headroom first, then the most
  completion tokens. Scan the policy the check compares, because doubling a tied head moves the routers.
  The offline-GRPO KL suites train beside a random-word pool so that enough rows qualify. If too few do,
  the KL batch fails `kl_rows_clear_routing_noise`, and the CP suite's unsharded reference rows fail
  `reference_rows_clear_routing_noise`.
- Use deterministic, seeded data. GPU tests generate synthetic problems from a fixed seed, and only
  rank 0 prints. A seed alone is not enough for a chat-templated batch, because `strftime_now` in the
  template stamps the current date (e.g. the harmony system message in gpt-oss). Use
  `tests.common.ep_reference.fixed_chat_batch`, which pins `CHAT_TEMPLATE_NOW`, to build a fixed batch.
- GPU tests are registered in the manifest. To add one, drop a script in `tests/gpu/` and add a
  `TestSpec` (see
  [fields](../../skills/write-tests/harness.md#register-in-the-manifest-testsgpumanifestpy)). A script
  missing from the manifest fails collection, as does a `bench*.py` that is in neither the manifest nor
  `_UNMANIFESTED_BENCHMARKS`.
- Run GPU tests through pytest, with `make test-gpu-core` or a marker expression over the directory
  (`pytest -m "gpu and ep" tests/gpu`). Only the launcher entry points in `LAUNCHER_ENTRYPOINTS` are
  collected under `tests/gpu/`, so no collection imports a GPU script, and no CPU test or `tests/common`
  helper reaches one either (a fixture both tiers need lives in `tests/common/`). The launcher gets its
  `--master_port` from `free_port()` in `tests/common/ports.py`: the kernel picks a port and the worker
  holds the socket until it exits. On Linux, the worker sets `SO_REUSEADDR` after binding so that the
  listener can bind the same port, but on stacks that require it at bind time, such as gVisor, the worker
  sets it first. The launcher also sets `TMPDIR` to a per-run directory under pytest's basetemp. Never
  hardcode either.
- Scratch goes through the launcher's `TMPDIR`. Use `setup_cache_dirs` for per-rank dirs and
  `shared_scratch_dir` (`tests/common/distributed.py`) for a checkpoint rank 0 writes and the peers read.
  Tagged dirs (`SCRATCH_DIR_TAG`) older than 6 h are removed at session start. Checkpoint locations
  belong in `tests/common/models.py`, never a literal `/mnt/...`.
- Use the `gpu_test_main` harness (`tests/common/harness.py`) and build checks from the shared helpers,
  returning `ctx.metrics(trainer)` so the result line carries tokens/s/GPU and peak memory
  ([`skills/write-tests/harness.md`](../../skills/write-tests/harness.md)). If the harness can't express
  the script's lifecycle, list it in `_OWN_LIFECYCLE`
  (`tests/cpu/conventions/test_gpu_harness_conventions.py`) with its reason. Shared helpers live in
  `tests/common/`, one concern per module, and no module name may use a grab-bag word
  (`tests/cpu/conventions/test_module_names.py`).
- Cover the matrix and the rejections. Markers select the tier (`core` or `full`), the world size
  (`1gpu 2gpu 4gpu 8gpu`, matching the row's `nproc`) and the capabilities
  (`ep cp tp etp pp hsdp vlm lora moe` and the model family). `vllm_server` / `sglang_server` rows need
  a live container and are always `full`. For a server row, the markers also select its `SERVER_TIER`
  pass: neither `moe` nor `untied_dense` for the dense pass, `moe` for a MoE pass (with `gptoss` on a
  gpt-oss row) and `untied_dense` for the untied-dense one. A new parallelism mode needs a correctness
  test for each supported combination, and a test that the unsupported ones are rejected.

### Test knobs

The GPU launcher (`tests/gpu/conftest.py`) reads its knobs with raw `os.environ`, since importing
`halo/env.py` would pull torch into the launcher. It matches each as a literal string:

| Var | Meaning |
|---|---|
| `VLLM_SERVER_URL` / `SGLANG_SERVER_URL` | The live server the `vllm_server` / `sglang_server` tiers drive (default `http://localhost:8000` / `:30000`); set by the shipped infrastructure (`Makefile`, `docker-compose.vllm.yml`), hence no `HALO_TEST_` prefix |
| `HALO_TEST_LAUNCH_ID` | Set by the launcher on every launch so the orphan sweep finds surviving workers in `/proc`; do not export it |
| `HALO_TEST_NPROC` | Set by the launcher for a `launcher="python"` row: the rank count its script starts (`halo launch -n`) |
| `HALO_TEST_REQUIRE_SERVER` | The engine name (`vllm` / `sglang`, set by the `make` server tiers) whose tests must not skip: an unreachable endpoint raises a `UsageError` instead |

Test scripts read their own knobs through `halo/env.py`, prefixed `HALO_TEST_` so a stray export
cannot collide with them (the one exception is the server-side `VLLM_MODEL` below). The cross-suite knobs
are:

| Var | Meaning |
|---|---|
| `HALO_TEST_MODEL` | Checkpoint of the suites that sweep architectures: the expert-LoRA, router `modules_to_save`, mixed merged-save and expert-LoRA reference suites (default gpt-oss-20b) and the dense self-distillation text suite (default Qwen3-0.6B) |
| `HALO_TEST_EP` / `HALO_TEST_CP` / `HALO_TEST_TP` / `HALO_TEST_ETP` | Parallel size a sweep-capable suite builds its `ParallelismConfig` with (unset: the suite's default); the suffix spells the axis as the config does (`ep_size` / `cp_size` / `tp_size` / `expert_tp_size`) |
| `HALO_TEST_ATTN` / `HALO_TEST_GC` / `HALO_TEST_REVISION` | Attention implementation, gradient checkpointing (default on) and hub revision for the suites that sweep them |
| `HALO_TEST_REQUIRE_HUB_CACHE` | A CPU test whose Hub repo is missing from the local cache fails instead of skipping ([Hub seed](../infrastructure/ci.md#hub-seed)); gated repos and local paths still skip. Load through the `tests/common/tokenizers.py` helpers and name the repo in `tests/common/models.py` |
| `HALO_TEST_OFFGRPO_PARALLEL` | `tp` (default, dense Qwen3) or `ep` (gpt-oss MoE) leg of `trainers/grpo/test_offline_grpo_tp_resume.py` |
| `HALO_TEST_MAX_STEPS`, `HALO_TEST_BATCH_SIZE`, `HALO_TEST_GRAD_ACCUM`, `HALO_TEST_NUM_GENERATIONS`, `HALO_TEST_NUM_WORKERS`, `HALO_TEST_MAX_CONCURRENT`, `HALO_TEST_ROLLOUT_MAX_TOKENS`, `HALO_TEST_MAX_COMPLETION` | Step count and rollout sizing of `trainers/grpo/test_environmental_grpo_benchmarks.py`, sized for one vLLM server |
| `HALO_TEST_BENCHMARK_DATASETS_CACHE` | A writable datasets cache holding `openai/gsm8k` (`main`), `basicv8vc/SimpleQA`, `TIGER-Lab/MMLU-Pro` and `deepmind/code_contests`, which the same suite reads instead of the empty per-run cache, so it runs offline. The `make` tiers do not forward it: pass `EXTRA_DOCKER_ENV="-e HALO_TEST_BENCHMARK_DATASETS_CACHE=..."` with a path under the mounted `$(HALO_SCRATCH)` |
| `HALO_TEST_VLLM_GROUP_PORT` / `HALO_TEST_SGLANG_GROUP_PORT` | Pin the trainer-side group port the rollout e2e suites bind; unset, each run draws one with `free_port()`. The online-GRPO rows offset a pinned port by the row's index, a resume row rebinds for phase 2, and the re-init suite every cycle |
| `HALO_TEST_SGLANG_SERVER_URLS` / `HALO_TEST_SYNC_SERVER_CONTROL` | The SGLang servers of the `single_group` weight-sync rows (`trainers/grpo/test_single_group_sync.py`, `--backend sglang --servers N`; the vLLM rows read `HALO_TEST_VLLM_SERVER_URLS`), each serving Qwen3-0.6B; a row skips with fewer URLs than `--servers`. `trainers/grpo/test_single_group_failure.py` also needs an executable in `HALO_TEST_SYNC_SERVER_CONTROL`, called `<it> kill <index>`, `<it> restart <index>` or `<it> restart-all` and returning once the servers it touched serve again; it skips without one |
| `HALO_TEST_VLLM_SERVER_URLS` | Comma-separated vLLM endpoints of the one-process (`*_world1`) rows of `trainers/grpo/test_online_grpo_vllm_e2e.py`, each serving the same checkpoint on its own GPU (default: `HALO_TEST_VLLM_DENSE_SERVER_URL`). An `--trainer environmental` row pushes through a `WeightSyncPool` over the first `--servers` of them and asserts the policy moved on every one; `--servers 2` skips with fewer URLs. The two-rank `--servers` row of `trainers/grpo/test_env_grpo_e2e.py` reads the same list (default: `VLLM_SERVER_URL`), each URL serving that row's checkpoint |
| `VLLM_MODEL` | Checkpoint the running vLLM server serves, read by the rollout benchmark and not forwarded by the `make` tiers (put it in `.env` or `EXTRA_DOCKER_ENV`). It must be the model the test trains: unset, the benchmark falls back to Qwen3-0.6B |

Suites that pin one family or one phase add `HALO_TEST_<SUITE>_*` knobs, named by the manifest entry and
the script:

| Var | Meaning |
|---|---|
| `HALO_TEST_<SUITE>_MODEL` | Swap the checkpoint a family or phase suite loads; the per-suite spelling keeps a global export from pointing a family test at another family. Per family (`HALO_TEST_ZAYA_MODEL`, `HALO_TEST_GLM4_MODEL`, `HALO_TEST_GEMMA4_MODEL`, `HALO_TEST_QWEN3_5_MODEL`, …) and per phase: `HALO_TEST_EP_RT_MODEL` (EP round-trip, default a local Gemma4-26B-A4B checkpoint), `HALO_TEST_EP_CP_RT_MODEL` (EP+CP round-trip, local gpt-oss-20b), `HALO_TEST_EP1_KNOB_MODEL` (ep1 weight sync, default gpt-oss), `HALO_TEST_RESUME_MODEL` / `HALO_TEST_RESUME_EP_MODEL` (SFT resume: dense Qwen3-0.6B, and the MoE the `ep` mode needs), `HALO_TEST_STEP3P7_MODEL` (the Step-3.7 vLLM sync suite serves its own `--write-checkpoint` tree, so it has no default and skips without one) and `HALO_TEST_GLM5_NEXT_MODEL` (the same for GLM-5 Next's `test_weight_push_exact.py` rows), `HALO_TEST_QWEN4_EXP_MODEL` (the Qwen3.8-Flash-Next real-checkpoint suite, `tests/gpu/models/test_qwen4_exp_real_checkpoint.py`: a repo id it reads from the local Hub cache only, or a directory), `HALO_TEST_NEMOTRON_MODEL` and `HALO_TEST_NEMOTRON_LIGHTNING_MODEL` (the Nemotron-H release suite, `tests/gpu/models/test_nemotron_h_real_checkpoint.py`, and the MTP real and serving rows, one per `--release`, default that Hub release). A suite whose local default is absent skips |
| `HALO_TEST_MTP_REAL_MODEL` / `HALO_TEST_MTP_REAL_STALE_HEAD` | The trunk (default `Qwen/Qwen3.6-35B-A3B`) and the checkpoint holding the stale head (default `Qwen/Qwen3.5-35B-A3B`) of `tests/gpu/trainers/sft/test_sft_mtp_head_real.py` and the trunk of `test_sft_mtp_head_cost.py`. Set to anything else, a row records its numbers and holds no bar read off the defaults |
| `HALO_TEST_MUSE_SPARK_NVFP4_READS` | Run `tests/cpu/models/test_muse_spark_nvfp4_release_decode.py`, which reads about 70 KiB of Muse Spark Open's NVFP4 and bf16 releases by HTTP range at their pinned revisions (default off; skipped under `HF_HUB_OFFLINE`) |
| `HALO_TEST_ZAYA_EP_STEPS` / `HALO_TEST_ZAYA_EP_SEQ` | Steps (default `4`, asserted) and `max_length` (default `512`) of the ZAYA1-8B EP suite (`tests/gpu/parallelism/ep/test_zaya_ep.py`) |
| `HALO_TEST_ZAYA_FSDP_STEPS` | Steps (default `4`) of the ZAYA1-8B FSDP2 suite (`tests/gpu/trainers/sft/test_zaya_fsdp.py`) |
| `HALO_TEST_EP_RT_ATTN` / `HALO_TEST_EP_RT_SCOPE` / `HALO_TEST_EP_RT_EXPERT_TP` / `HALO_TEST_EP_RT_KEEP` | EP save/reload round-trip (`tests/gpu/parallelism/ep/test_ep_save_reload_roundtrip.py`): attention (default `sdpa`), `ep_scope` (default `auto`; `node` / `global` pick the node-local or cross-node gathered save), `expert_tp_size` (default `1`; at `HALO_TEST_EP=1` this is pure ETP), and `_KEEP` to leave the checkpoint on disk |
| `HALO_TEST_EP_CP_RT_ATTN` / `HALO_TEST_EP_CP_RT_KEEP` | The same two for the EP+CP round-trip (`tests/gpu/parallelism/combined/test_ep_cp_save_reload_roundtrip.py`; attention defaults to `flash_attention_2`) |
| `HALO_TEST_EP1_KNOB_ATTN` / `HALO_TEST_EP1_KNOB_LAZY` | ep1 `fsdp_shard_ep1_experts` weight-sync suite (`tests/gpu/parallelism/ep/test_ep1_knob_weight_sync.py`): attention (default `flash_attention_2`) and `ep_lazy_loading` (default on; `=0` loads through `from_pretrained` + EP patching) |
| `HALO_TEST_EP_FORWARD_DELAY_MS` | Milliseconds every EP layer of `tests/gpu/profiling/benchmark_sft_ep.py` idles the GPU before each forward (default `0`): the bench band's negative control |
| `HALO_TEST_RESUME_FSDP_RESHARD` | `fsdp_reshard_after_forward` (default off) for the `fsdp`, `fsdp_base` and `cp` modes of `tests/gpu/trainers/sft/test_sft_checkpoint_resume.py` (TP+DP+FULL_SHARD is config-rejected) |
| `HALO_TEST_VLLM_DENSE_SERVER_URL` | Endpoint of the dense and one-process rows of `trainers/grpo/test_online_grpo_vllm_e2e.py` and of the vLLM re-init and pool-reconnect suites; the MoE rows train another checkpoint, so one `VLLM_SERVER_URL` cannot carry both (unset: `VLLM_SERVER_URL`, then `http://localhost:8010`) |
| `HALO_TEST_ONLINE_GRPO_MOE_MODEL` / `HALO_TEST_ONLINE_GRPO_DENSE_MODEL` | Checkpoints of that e2e: MoE rows `Qwen/Qwen3-30B-A3B-Instruct-2507` (EP/ETP), dense rows `Qwen/Qwen3-0.6B` (TP, FSDP2-DP, one-process); the server must serve the same one |
| `HALO_TEST_ONLINE_GRPO_TEXT_ONLY` / `HALO_TEST_ONLINE_GRPO_TOKENIZER_SUBFOLDER` | That e2e's policy loads the checkpoint with `text_only_model: true` (default off) and reads its tokenizer from the subfolder (unset: the root): a Qwen4 composite, whose tower the server holds inside it. `HALO_TEST_ENV_GRPO_TEXT_ONLY` / `HALO_TEST_ENV_GRPO_TOKENIZER_SUBFOLDER` do the same for the Environmental-GRPO e2e |
| `HALO_TEST_VLLM_UNTIED_DENSE_SERVER_URL` / `HALO_TEST_ONLINE_GRPO_UNTIED_DENSE_MODEL` | Endpoint (unset: `VLLM_SERVER_URL`, then `http://localhost:8020`) and checkpoint (default `Qwen/Qwen3-8B`) of that e2e's `lora_head_fsdp_zero3` rows, which train a LoRA adapter on `lm_head` and need a checkpoint whose head is not tied to its input embedding; the server must serve the same one |
| `HALO_TEST_ENV_GRPO_MODEL` / `HALO_TEST_ENV_GRPO_MAX_STEPS` | Checkpoint (default `Qwen/Qwen3-30B-A3B-Instruct-2507`) and steps (default `2`; a `--prefetch-depth N` row runs `N + 2`: its `N` cold rounds, then two that pop a prefetched one) of the two-rank vLLM rows of the Environmental-GRPO e2e (`tests/common/env_grpo_e2e.py`) |
| `HALO_TEST_ENV_GRPO_SGLANG_MODEL` / `HALO_TEST_ENV_GRPO_4GPU_MODEL` | Checkpoints of the SGLang rows and of the four-rank vLLM rows (EP+ETP, EP+TP, ep4) of `trainers/grpo/test_env_grpo_e2e.py`, both default `unsloth/gpt-oss-20b-BF16` |
| `HALO_TEST_ENV_GRPO_ATTN_IMPL` / `HALO_TEST_ENV_GRPO_LORA_TARGETS` / `HALO_TEST_ENV_GRPO_TRUST_REMOTE_CODE` | Per-family overrides for that e2e: the policy's `attn_implementation` (unset: auto-selection; `sdpa` for a remote-code family without FA4) and a comma-separated `lora_target_modules` for the `--peft lora` rows (unset: the attention projections read off the index; needed where they do not end in `_proj`, such as Ling's `query_key_value,dense`). `HALO_TEST_ENV_GRPO_TRUST_REMOTE_CODE` defaults on; set it to `0` for Step-3.7, whose `auto_map` is for the server: its trainer takes the native class. |
| `HALO_TEST_PUSH_EXACT_FRESH` / `HALO_TEST_PUSH_EXACT_MODEL` | `trainers/grpo/test_weight_push_exact.py`: the first states the server has taken no other suite's push, without which the suite skips, since a server another push moved cannot be told from one this push moved; the second is a local path standing in for the row's checkpoint on both sides (the script header has the server launch) |
| `HALO_TEST_VLLM_REINIT_MODEL` / `HALO_TEST_VLLM_REINIT_CYCLES` / `HALO_TEST_VLLM_SERVER_GPU` | Checkpoint (default `Qwen/Qwen3-0.6B`), connect/sync/disconnect cycles (default `12`, enough for a stranded communicator to overshoot the 1 GiB growth budget) and the server's `nvidia-smi` index (unset: every GPU the trainer does not own) for `trainers/grpo/test_weight_transfer_reinit.py --backend vllm`; the pool-reconnect suite reads the same checkpoint knob |
| `HALO_TEST_SGLANG_REINIT_MODEL` / `HALO_TEST_SGLANG_REINIT_CYCLES` / `HALO_TEST_SGLANG_SERVER_GPU` | The same three for `--backend sglang`, against `SGLANG_SERVER_URL` |

Three per-suite overrides default to a local checkpoint: `HALO_TEST_GEMMA4_MODEL` and
`HALO_TEST_EP_RT_MODEL` to Gemma4-26B-A4B, and `HALO_TEST_EP_CP_RT_MODEL` to gpt-oss-20b. The checkpoints
are the output of `patch_vocab.py`, located at `$HALO_DATA_ROOT/models/<repo name>-patched`
(`patched_checkpoint_dir` in `tests/common/models.py`), which in the `make` tiers is under
`$(HALO_SCRATCH)/models/`. The suites need a local directory, not added tokens, so the tool runs without
`--patterns`:

```bash
python scripts/before_training/patch_vocab.py --model_id google/gemma-4-26B-A4B-it \
    --output_dir "${HALO_DATA_ROOT:?}/models/gemma-4-26B-A4B-it-patched"
python scripts/before_training/patch_vocab.py --model_id unsloth/gpt-oss-20b-BF16 \
    --output_dir "${HALO_DATA_ROOT:?}/models/gpt-oss-20b-BF16-patched"
```

### Manifest rows and tiers

A spec runs its `args_matrix` entries under its own `nproc`, `markers`, `timeout` and `flaky`. A `Row`
entry sets its own launch values, so one script can run at different widths, tiers or engines. Each
row carries `gpu`, one tier and the `Ngpu` tag of its own `nproc`
(`tests/cpu/conventions/test_gpu_harness_conventions.py`).

A leg the script can name becomes a CLI flag with one row per leg, so each gets its own pytest node and
verdict:

- `--trainer` / `--mode` on `trainers/grpo/test_online_grpo_vllm_e2e.py`
- `--backend vllm` / `sglang` on `trainers/grpo/test_env_grpo_e2e.py`
- one `--mode` per parallel shape on `trainers/sft/test_sft_families.py` and
  `trainers/sft/test_sft_gptoss_modes.py`
- `--ep-loading lazy` / `eager` on `trainers/grpo/test_offline_grpo_reference.py` and
  `test_offline_grpo_ep_cp.py`, pinned by `tests/cpu/conventions/test_offline_grpo_ep_loading_rows.py`

Rows that keep the spec's markers get the union of those markers, so `-m "gpu and cp"` also selects the
non-CP rows of such an entry. If a leg only changes the checkpoint, keep it as an env override
(`HALO_TEST_<SUITE>_MODEL`) and run that row with the override set to get a per-family pass.

Even though `core` is the pre-merge gate and so should be kept small and fast (≤2 GPUs, tiny model), size
the host from the manifest, not from that intent. Most manifest entries have a `core` row, some of those
rows need 4 GPUs, and many have 1500–2400 s timeouts. A large minority load a real multi-billion-parameter
checkpoint (gpt-oss-20b, ZAYA1-8B, Qwen3-30B-A3B, Qwen3.5-2B, Qwen3-VL-2B and three Ling/Ring checkpoints),
so the summed worst-case timeouts pass 100 hours. The manifest is the only place with exact counts.

A big-checkpoint entry stays `core` only as a correctness gate, a comparison against an independent
reference. For example, `parallelism/ep/test_ep_modes_vs_reference.py` compares gpt-oss and Qwen3-MoE
parallel modes to the dense reference. Smokes on the same checkpoint
(`trainers/sft/test_sft_gptoss_modes.py`, `trainers/lora/test_lora_mixed_merged_save.py`) are `full`.

Run `make test-gpu-core` deliberately, not as a quick check, and mark a new heavy or many-GPU test
`full`. `gpu-tests.yml` budgets the core tier at 6 h, so a new core entry that pushes past that belongs
in `full`.

### A test must not be AI-slop

Keep a test only if it fails when the behavior it covers is broken. To check, mutate the function
under test (flip a sign, drop a clause, return the input) and run the test. Here are some tests that
pass even when the behavior is broken:

| Anti-pattern | What to do instead |
|---|---|
| **Tautology** — `assert True`, `assert x == x`, or asserting a value the test just set | Assert the computed output against an independently known expected value |
| **Smoke-only** — call it, assert it "did not raise" | Assert the return value / shape / loss |
| **Mock the thing under test**, then assert the mock returned what you told it to | Mock only the boundary (network, GPU, clock); call the real function |
| **Vacuous assertion** — `assert out is not None`, `assert len(out) >= 0` | Assert the exact value, correct length, or a tight bound with a reason |
| **Test the framework** — `assert isinstance(cfg, ParallelismConfig)` | Assert the property your code computes (`cfg.data_parallel_size == 4`) |
| **Swallow-and-pass** — `try: real_call() except Exception: pass` | Let it raise, or `pytest.raises(ValueError, match=...)` |
| **Golden with no meaning** — a literal pasted from one run | Derive the expected value from the math; if it is a true golden, say why |

Follow the style of `tests/cpu/parallelism/test_parallelism_config.py`, and cover the edge cases as well
(empty input, the unsupported combination and the degenerate near-zero case), since that is where
regressions tend to show up.

### Golden performance baselines

`make bench` runs the rows of `tests/gpu/profiling/run_baseline_benchmarks.sh` on one 8-GPU node, each a
`torchrun` launch at sequence length 4096 and batch 1, with gradient checkpointing and the production
attention and grouped-GEMM defaults:

| Rows | Script | Keys |
|---|---|---|
| Qwen3-8B under FSDP2, CP2, TP2 | `benchmark_sft_dense.py` | `sft_dense_qwen3-8b_{fsdp,cp2,tp2}_s4096` |
| gpt-oss-20b under EP1, EP2, EP8, EP8 × TP2, EP4 × ETP2 | `benchmark_sft_ep.py` | `sft_ep_gpt-oss-20b_{ep1,ep2,ep8,ep8_tp2,ep4_etp2}_s4096` |
| the EP8 row's gathered save (`--measure_save`) | `benchmark_sft_ep.py` | `sft_ep_gpt-oss-20b_ep8_gathered_save` |

Every rank prints one `__HALO_BENCH__` line per key (`tests/common/reporting.py`). The key names the golden
`tests/baselines/bench/<key>.json`, which records the commit, image, date, world size and command it was
measured with, plus the metrics from at least five repeats. `make bench BAND=1` checks the run against them
(`tests/common/equivalence/bench_band.py`, evidence in `evidence/bench_band-<revision>.json`), and
`make bench-band` re-checks the logs `make bench` left at HEAD without GPUs.

- **The band.** Each gated metric's band is the mean of its baseline repeats, plus or minus the larger of a
  margin and twice their spread. `tokens_per_second` (mean over ranks, 2% margin) and `save_seconds` (6%)
  must stay inside the band on either side. A faster run fails too, so a speed-up re-records its baseline.
  `peak_allocated_gb` (0.5%) and `save_peak_rss_gib` (1%, the save's peak resident host memory) are the
  highest over ranks and must not exceed the upper edge, which is never below the highest repeat. MFU, S-MFU
  and TFLOPS stay under `metrics.diagnostics` and are never gated.
- **The corpus.** Every row is trained on `create_benchmark_dataset` (`tests/common/datasets.py`), which
  makes seeded, uniform token ids that no model can fit, so an MoE row's routing stays constant and so do
  its step time and peak on the hottest EP rank. The five baseline repeats of EP8, EP8 × TP2 and EP4 × ETP2
  differ by at most 2% in throughput and 0.04 GiB in peak.
- **A quiet host.** A row that shares its host with another job's CPU or network load runs 4–17%
  slower. Recording refuses that repeat, and a band run that hits one fails.
- **Flags.** Each training line reports its rank's mean and median step time (`mean_step_time_ms`,
  `median_step_time_ms`), and the band uses rank 0's. A repeat whose mean is more than 2% off its median
  is flagged but never failed, so re-run it before reading its throughput as a regression.
- **Same command.** A key only compares with a baseline from the same command on the same GPU model,
  with as many ranks as it used. A key that was measured but has no baseline fails, and so does a
  baseline that the run did not measure.
- **Another machine.** A run can miss its baseline on another machine of the same type with no change to the
  code. For example, gpt-oss-20b EP1 read 2.4% under its baseline on a second B300 machine, even at the
  baseline's commit. To find out if the code caused a miss, run an A/B of the baseline commit and HEAD on the
  machine that missed.

`make bench RECORD=1` runs the rows five times on a clean tree and writes the baselines only if no repeat
is outlying. A repeat is outlying if a rate or duration falls outside the other repeats' band, widened to
four times their spread, or if a peak exceeds its upper edge. The run deletes any baseline it did not
measure. Commit the files it writes. The negative control,
`make bench BAND=1 EXTRA_DOCKER_ENV="-e HALO_TEST_EP_FORWARD_DELAY_MS=2"`, must fail every EP row's
`tokens_per_second` and pass the dense rows and the save. EP4 uses ETP2, because pure `ep_size > 2` with
`ep_group_size < nvlink_domain_size` is rejected at config time
([Expert Parallelism](../parallelism/expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs)).

### Goldens

Each golden is a JSON file in `tests/common/goldens/`, generated by the module next to it and checked
against current code by a CPU test. A refactor leaves it alone. Regenerate one only for a deliberate
change, in a commit that says so:

```bash
python -m tests.common.goldens.<name>          # exits non-zero when the committed file is stale
python -m tests.common.goldens.<name> --regen  # rewrites it from today's code
```

| Golden (`<name>`) | Pins | Checked by |
|---|---|---|
| `rank_layout` | For every parallel shape of the grid: the EP, dispatch, expert-TP, expert-replica, DP-scope and CP groups and the pipeline chains, each rank's coordinates, and the `EPConfig` flags that decide where expert gradients sync (not the TP / FSDP `DeviceMesh` dimensions) | `tests/cpu/parallelism/test_grid_goldens.py` |
| `ep_group_order` | The `new_group` calls `EPConfig` makes, in order with their keyword arguments, which call built each group a rank keeps, and each rank's `ep_group_idx` and `expert_replica_ranks` | `tests/cpu/parallelism/test_grid_goldens.py` |
| `load_collective_trace` | What `load_distributed_model` issues on ranks of a 4-rank job on two 2-GPU nodes, for every branch of its loader ladder from a local directory and the Hub, and what the frozen reference load issues (`LOAD_CASES`) | `tests/cpu/parallelism/test_load_collective_trace.py` |
| `balancing_collectives` | What configuring MoE balancing and building the run's callbacks issue on rank 0 of a two-rank job, for every `moe_balancing` mode, loss kind and weight-sync flag over tiny dense and MoE stand-ins: the collectives in order, the log records between them, the raise, the callback roster and the router config fields left | `tests/cpu/callbacks/test_balancing_collectives.py` |
| `weight_sync_wire` | The vLLM weight-transfer bootstrap: the rendezvous `TCPStore` arguments, its one write (the pickled `ncclUniqueId` under `broadcast_from/0/0`), the id the communicator initializes with, and the class's module, qualname and fields | `tests/cpu/weight_sync/test_wire_pins.py` |
| `weight_sync_transcript` | What each engine's client sends through its public lifecycle in twelve scenarios per engine (dense and MoE syncs, formation and finish failures, aborts before and mid-stream, an unusable client at exit): every request with its route, body, timeout and retry policy, what went on the NCCL wire, and the at-exit hooks left | `tests/cpu/weight_sync/test_request_transcript.py` |
| `registry_order` | What each toolkit registry holds, in its own order: the EP layer classes and their claims, the CP, PP and head claims, the weight-sync clients, the Liger and MoE family specs, the sequence-classification heads, the named optimizers and the environment types | `tests/cpu/conventions/test_registry_order.py` |
| `token_mix_stream` | The source and window each of the first 12,288 samples of a fixed weighted mix over two task files of the recorded 4-byte datatrove folder reads, and a digest of their rows | `tests/cpu/data/test_token_mix.py` |
| `trl_parity` | What Halo's trainers do where TRL does the work: the config defaults and annotations, prepared rows, batches, losses with gradient probes, logged metrics, row order and scored GRPO rounds | `tests/cpu/trl_parity/test_trl_parity.py` |

The grid (`tests/common/goldens/shape_grid.py`) is every shape `ParallelismConfig` accepts with a pipeline
stage of at most 32 ranks, at every NVLink domain that divides the stage. It also includes the same sweep at
64, 72, 128, 144 and 256 ranks on 8-GPU nodes and 72-GPU NVL72 racks. Each grid golden (a `GridGolden`)
stores a digest per shape, and the full record for a readable subset, so a failure reads as a diff. Seven
of the goldens need a note:

- **`ep_group_order`.** It is recorded on a gloo default group, where every group is a `new_group` call. An
  NCCL group bound to its device splits each call's groups at once
  (`tests/cpu/parallelism/test_group_split.py`). `new_group` is a collective over the default group, so a
  rank making other calls than rank 0 would hang a real job, and the generator raises in that case. Two
  calls over the same members build two communicators, so a reordered call fails here even where
  `rank_layout`, which compares memberships, passes.
  `tests/cpu/parallelism/test_parallelism_config_gate_order.py` separately pins the order of
  `ParallelismConfig`'s gates.
- **`load_collective_trace`.** `tests/common/collective_recorder.py` runs a load as one simulated rank
  over torch's fake process group and an in-memory store, replacing each `torch.distributed` function
  under every name a module holds it by. It also records a collective DTensor issues, and raises on one it
  has no model of.
- **`weight_sync_wire`.** The vLLM image unpickles the id as its own class, via the shim at the same
  module path, so the test also asserts that `Dockerfile.vllm` writes the shim for the module the
  golden names. Moving `ncclUniqueId` changes the pickle bytes, so regenerate the golden in the commit
  that moves the class and move the shim with it.
- **`weight_sync_transcript`.** The clients run against `FakeVLLMServer` and `FakeSGLangServer`
  (`tests/common/fake_engines.py`) with NCCL and CUDA faked on the CPU.
- **`token_mix_stream`.** A checkpoint resumes by sample index, so a change to the order would resume runs onto
  other rows, which is why it comes with a raised `ORDER_VERSION` (`halo/data/sources/token_mix.py`). The mix's two
  sources are the two task files of the 4-byte source in `tests/common/datatrove_shards.json`, since a mix holds one
  token width. That record is the files datatrove 0.10.1 wrote for two sources (2- and 4-byte ids) beside each
  document tokenized apart from datatrove. No image ships datatrove, so the record is re-written by hand in an
  environment that can import it: `python -m tests.common.datatrove_shards --write`.
- **`registry_order`.** The check renders in a fresh interpreter, so it sees the order that the code
  and the generator's imports produce. It records classes by name, so a move that keeps each name and
  its order leaves the file unchanged.
- **`trl_parity`.** Each row is recorded from a real trainer on a tiny CPU model, and its floats compare to a
  tolerance: 1e-8 relative where the row computes in float64, 1e-5 where TRL or transformers drops to float32, and
  1e-3 on the MoE rows. A trainer that replaces TRL's enters through `ARMS` (`tests/common/trl_trainers.py`), and the
  file then has to pass as it is. The shipped recipes are not recorded: the test resolves each one and compares every
  recorded field to the recipe's own value, or to the golden's default where the recipe sets none.

### Move kit

For a structural change (a module moved or renamed, code carved between modules, a package renamed), use
`make verify-move BASE=<sha>` (`tests/common/equivalence/move_kit.py`) to prove it changed no code. The
kit reads both commits from git, `HEAD_REF` (default `HEAD`) and `BASE`, and parses the wheel's packages
and `scripts/` without importing them. It writes one verdict per check to
`evidence/move_kit-<head sha>.json`, which is git-ignored:

| Check | Fails when |
|---|---|
| `renames` | a file rename the change declares is missing from `git diff -M50%`, or below `--min-similarity` (90 by default) |
| `definitions` | a module docstring, function, class header, method or module-level assignment hashes differently once each first-party name it reads is spelled in head terms, or head adds one the change does not declare |
| `public_names` | a public top-level name appears or disappears |
| `string_literals`, `raise_templates` | the multiset of string literals (docstrings aside) or of raised expressions changes |
| `side_effects` | a module's ordered import-time statements change: bare calls, assignments that call first-party code or set an attribute or item, first-party decorators, control flow, and imports marked `noqa: F401` or `E402` |
| `goldens` | a golden file the change does not declare changes, a declared one does not, or a golden's generator fails its check against head's code |

To spell a name in head terms, the kit follows every rename git finds, each declared symbol rename, and each
definition that moved to another module under its own name. A name a function binds hides the module-level
one. A path in a string follows its file's rename, or its directory's when every Python file of that
directory moved to one new directory. A library decorator (`@dataclass`, `@lru_cache`) counts as part of its
definition, so a carve may move it. The kit lists under `patch_targets`, for review, each patch in head on a
name a touched module only imports. A renamed method's callers through an instance read as changed.

Put a JSON file in the repo that declares what the definitions do not show, and pass its repo-relative
path as `RENAMES=`:

```json
{
  "files": {"halo/<old path>.py": "halo/<new path>.py"},
  "symbols": {"halo.<module>:<old qualname>": "halo.<module>:<new qualname>"},
  "added": ["halo.<new module>:__doc__", "halo.<new module>:logger"],
  "goldens": ["weight_sync_wire.json"]
}
```

`added` names the definitions a carve adds, and `goldens` names the golden files the change regenerates on
purpose. A declaration that the trees contradict fails. `MOVE_ARGS` passes further flags. `--require`
names the checks a carve's proof rests on, since a carve that extracts new functions fails `definitions`
by design. `--min-similarity` lowers the bar for a rename that carries edits, and `--ignore-docstrings`
compares a prose-only change:

```bash
make verify-move BASE=<sha> RENAMES=<map.json> \
  MOVE_ARGS="--require renames string_literals raise_templates side_effects goldens --min-similarity 70"
```

`make verify-move` exits non-zero if a required check fails. It runs under your user id, so you own the evidence
file. `tests/cpu/conventions/test_move_kit.py` seeds each kind of change on a scratch repository.

### Comparison harnesses

The checkpoint, EP, CP and efficiency harnesses all work the same way. Each runs its own module in
`BASE` and in `HEAD_REF`, using the code from that tree (so `BASE` must already have it), and writes
`evidence/<harness>-<head sha>.json` (git-ignored) with every delta keyed by its path in the output.
`ACCEPT="<case> ..."` names the cases whose deltas a flagged change declares, each a case path or a
prefix of one (`ACCEPT=cpu/qwen3_moe` covers every EP record of that family). Their deltas stay in the
evidence under `accepted` without failing the verdict. `FAMILIES=` limits a run to some tiny families.
The harnesses compare results on tiny models and measure no speed. To measure a change against a base
commit on a real model, use the [reference benchmarks](../optimization/reference-benchmarks.md).

The checkpoint and EP harnesses run only the families that both trees' `FAMILIES` rosters contain, so a
change that adds, drops or renames a family still compares the rest against its base. Each family that is
omitted is logged by the tree whose roster is missing it and listed under `skipped`
(`tests/cpu/conventions/test_harness_family_rosters.py`). Every verdict also fails on an unexpected raise.
The EP, CP and efficiency harnesses run a negative control: the head tree reruns one case with a planted
perturbation, and the verdict fails if that record matches its base or raised.

- **Checkpoint artifacts** (`make verify-artifacts`, `tests/common/equivalence/checkpoint_artifacts.py`) saves a
  tiny model of every family (the dense roster, every EP family and its multimodal wrappers) at fp32 and at bf16,
  as an export and as a training checkpoint, through every saver mode one CPU process can run: the FSDP2 gathered
  stream, CP over plain parameters and over FSDP2, the TP saver, EP with FSDP2-managed experts (`ep_size == 1`)
  and with FSDP-ignored EP layers, native expert LoRA as an adapter and merged, and attention LoRA through the
  PEFT saver. A full-weight training checkpoint also saves the optimizer shard and its meta after one AdamW step.

  It compares file by file: the file set and permission bits, each safetensors header and tensor digest,
  each JSON by value, each torch file by key and tensor. Both producers are run under the same string hash
  seed, since a set's order reaches `adapter_config.json`. The per-rank EP save, the PP stage save and every
  multi-rank gather need more ranks, so the GPU checkpoint suites cover them.
  `tests/cpu/checkpoint/test_checkpoint_artifacts.py` has the seeded changes this harness catches.
- **EP bitwise** (`make verify-ep`, `tests/common/equivalence/ep_bitwise.py`) compares every EP family's records
  bit for bit. The forward cases record the loss, logits, every parameter gradient, the routing each EP layer
  dispatched and the expert-load counts. Every case also records the ordered parameters, state-dict keys,
  weight-decay groups and the gradient hooks on each parameter. The hooks are recorded by what they do to a
  gradient of ones: each all-reduce with its op, dtype and group ranks, and the scale left.

  `TIER=cpu`, the default, runs the per-expert loop on one process and builds every rank of a few layouts on
  stubbed groups. The loop's cases are the defaults, an fp32 router on FSDP-ignored experts, native expert
  LoRA with dropout, an armed routing-replay mask and bias-update balancing. `TIER=gpu` runs the
  grouped-GEMM path in bf16 under `full_determinism`, DeepEP's deterministic dispatch included. It covers
  one rank, `ep2` on 2 GPUs and `ep2+etp2` on 4, each with `HALO_EP_SHARED_OVERLAP` off and on. Records
  outside `KNOWN_RAISING` must not raise, and the negative control rotates every expert bank by one expert
  (`tests/cpu/parallelism/test_ep_bitwise_harness.py`). Both trees read the same Triton cache, so the
  harness does not compare autotune picks across caches. Another run filling that cache at the same time can
  show up as deltas on the families that call fla's kernels
  ([Docker](../infrastructure/docker.md#baked-in-environment-variables)).
- **CP equivalence** (`make verify-cp`, `tests/common/equivalence/cp_equivalence.py`) runs a two-rank CP
  group in each tree on the CP roster, using tiny models that cover every Ulysses wrapper class (the Qwen3
  wrapper on its dense, MoE and VL classes). It checks two levels: the first attention layer on fixed hidden
  states, and the model under `UlyssesModel` through its loss. If a family is missing from the base tree's
  roster, there is nothing to compare it with, so it is skipped and listed under `skipped`.

  The base tree runs twice. If a record is identical across the two runs, it is compared bit for bit with head.
  If it is not, it is listed under `enveloped`: the forward is still compared bit for bit, and each gradient
  must stay inside the difference between the two base runs. `TIER=gpu` runs bf16 under `full_determinism` with
  the flash kernel CP selects for each family (FA4 on Blackwell where the family allows it, FA2 otherwise, FA3
  on Hopper). The CPU tier runs fp32 on gloo with plain torch attention under the flash contract. The negative
  control moves one attention weight by a few ulps (`tests/cpu/parallelism/test_cp_equivalence_harness.py`).
- **Efficiency** (`make verify-efficiency`, `tests/common/equivalence/efficiency_callback.py`) drives each
  tree's `EfficiencyCallback` through the same scripted steps and compares every logs dict it fills, every
  record logged under the package, and the `snapshot_efficiency` row. CUDA is scripted as a B300, and the
  clock, token counter and document source follow a fixed schedule, so every figure is a function of the
  code.

  The cases cover every family on one rank and under EP with FSDP2, and three families also run on every
  parallel shape, pipeline stages included, built with the real wraps on torch's fake process group. The
  edge cases are an unknown GPU, fp8 / fp32 / tf32, a frozen LoRA base, an estimate that raises, no
  layer list and no parameters. Cases that exist in only one tree are listed under `new` or `dropped`.
  The negative control moves one step's clock by a tick
  (`tests/cpu/callbacks/test_efficiency_harness.py`).

## Docs

When you change `halo/`, update the owning doc page in the same PR (`skills/docs/docs-ownership.md` maps
the code to the pages), following the style charter in the `docs` skill (`skills/docs/style.md`).
`make docs` runs the link, anchor and code reference check that blocks a merge
([Continuous Integration → Hosted tier](../infrastructure/ci.md#hosted-tier)).

Each figure under `agent-docs/assets/` is rendered from the HTML page beside it. The page holds the data and
draws it in the `visuals` skill's style (`skills/visuals/SKILL.md`), and it links the skill's shared kit,
`skills/visuals/kit/`, which holds the color tokens, type scale and page skeleton, and the element, arrow
and axis helpers. A change to the kit reaches every figure on the next render. To change a figure, edit the
page or the kit, then run `make diagrams` on a host with Chrome, the skill's fonts and OptiPNG. Commit the
page, the PNG, `agent-docs/assets/figures.sha256` and any alt-text change together. CI does not re-render
the figures, since the fonts are licensed and stay off the runners, but it fails a figure left stale against
what it is rendered from ([Continuous Integration → Hosted tier](../infrastructure/ci.md#hosted-tier)).

## Proof of Value

| Change type | What to show |
|-------------|--------------|
| No-op / refactor | Loss is bitwise-identical to `main` at a fixed seed, and the original checkpoint still loads |
| Behavior change | An end-to-end test demonstrating the new behavior or convergence |
| Performance | Before/after tokens/s/GPU and peak memory (utilization is a diagnostic, not the headline) |

State the GPU, the model, the sequence length and the batch size with any number. Report a measured
net-slower result too, with the reason.

## Submitting a PR

1. **Get approved first and work from a signed fork branch**: the gate, the fork workflow, the
   signed-commit setup and the secrets rule are in [`CONTRIBUTING.md`](../../CONTRIBUTING.md).
2. **Pass the gates.** Run `make lint`, `make format`, `make seed-hf-cache`, `make test-cpu` and
   `make docs`, and `make test-gpu-core` for GPU-affecting changes. Re-run `make seed-hf-cache` if
   you add a repo or revision to `tests/common/models.py`, `examples/` or
   `scripts/benchmarks/reference/rows.yaml`. The test tiers run locally, so report their result in
   the PR.
3. **Fill the PR template**: what and why, type of change, Proof-of-Value evidence, checklist.

## Where to look next

- [Development Environment](development-environment.md): host `.venv`, dev container, env vars
- [Trainer Architecture](../reference/trainer-architecture.md): how trainers compose with the mixin
- [Troubleshooting](../reference/troubleshooting.md) · [Debugging](../reference/debugging.md)
- [Adding a New Model](../models/adding-a-model.md)
