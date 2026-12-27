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

Every change starts as an accepted issue. A maintainer comments `/approve @you` on the issue before you
open a PR. If you open a PR before getting approval, it is closed automatically.

The rules are described in [`CONTRIBUTING.md`](../../CONTRIBUTING.md), and the workflow mechanics in
[Continuous Integration](../infrastructure/ci.md#contribution-gate).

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

The CPU tier needs the image's Triton build. A bare `uv.lock` install gets `triton==3.6.0` from PyPI, and
the interpreted tests of kernels with a runtime loop bound fail on it.
`tests/cpu/kernels/test_triton_interpreter.py` names the cause in one failure.

Any run target takes `IMAGE=` to run on a different image, for example `make test-cpu IMAGE=halo:hopper`.
The `build-*` and `push-*` targets use their own tags. See [Docker](../infrastructure/docker.md) for what
each image contains and how it is built.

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

The server tiers need a compose server that is already serving, on a GPU outside `TRAINER_CUDA_DEVICES`, which defaults to `0,1,2,3,4,5,6`. The target pins that list as the trainer's `CUDA_VISIBLE_DEVICES`. The server needs a GPU of its own because weight sync is an NCCL broadcast, and a rank cannot broadcast to itself.

If you don't have `EFA=1` set, the targets force the no-fabric recipe that both compose bases use by default.

If you do have `EFA=1` set, the targets instead pass `/dev/infiniband` and the fabric variables. This matches a server that is started with its EFA overlay ([Rollout Servers → Servers on other nodes](../infrastructure/rollout-servers.md#servers-on-other-nodes-efa)). Beyond that, the SGLang server only needs the trainer's cuMem setting, which is already the default in its image and compose file ([NCCL transport](../infrastructure/rollout-servers.md#nccl-transport-sglang)).

The tests broadcast the trainer's own weights into the served model and assert that the served policy
moved, so the server and the trainer have to hold the same checkpoint. Each server tier runs one pass per
served model.

The default `SERVER_TIER` is `not moe and not untied_dense`, which is for a server on `Qwen/Qwen3-0.6B`.

There are two MoE passes on vLLM. Restart the server on `Qwen/Qwen3-30B-A3B-Instruct-2507` for
`SERVER_TIER='moe and not gptoss'` and on `unsloth/gpt-oss-20b-BF16` for `SERVER_TIER='moe and gptoss'`.
The MoE pass on SGLang serves gpt-oss alone (`SERVER_TIER=moe`).

The vLLM `SERVER_TIER=untied_dense` pass serves `Qwen/Qwen3-8B` for the two dense `lora_head_fsdp_zero3`
rows, whose LoRA adapter on `lm_head` needs a head that is not tied to the input embedding.

On either engine the `moe` marker also selects the per-family rows of
`trainers/grpo/test_weight_push_exact.py`. Those rows skip unless `HALO_TEST_PUSH_EXACT_FRESH` is set and
the server serves the row's checkpoint.

The vLLM server has to be started with `VLLM_REASONING_PARSER=qwen3`, because the benchmarks send a
per-effort CoT budget and vLLM returns a 400 for it without a reasoning parser. The target's health guard
prints the compose line.

The exception is the env-GRPO rows on `Qwen/Qwen3-30B-A3B-Instruct-2507`. The server for these has to be
started without that parser, because this checkpoint does not think, and with vLLM 0.32.0 the `qwen3` parser
returns its plain answer after a tool result as reasoning. The turn then comes back empty, and
`test_env_grpo_e2e.py` fails on tied rewards.

The env-GRPO rows train on a native tool call, so the vLLM server must also be started with the tool parser
of the family being served. See
[Tool parsers are per family](../infrastructure/rollout-servers.md#running-it). The compose default,
`hermes`, only parses JSON `<tool_call>` calls. The gpt-oss pass instead uses the parser plugins that ship
with the image, which replace the `qwen3` reasoning parser. These are the parsers listed as
`VLLM_GPTOSS_PARSERS` in the Makefile and printed by the health guard into its gpt-oss compose line. A pass
that sets `HALO_TEST_ENV_GRPO_MODEL` to run a single family uses that family's row of the table linked
above.

If the vLLM server is started with the wrong parser, every tool call stays plain text. The env-GRPO rows on
the draw task then raise by their second round, which means all env-GRPO rows except the one-process
`react_math` ones, which do not send a tool schema.

By default, SGLang uses `auto`, which reads the tool parser from the chat template if it can, and disables it
if it can't. Because of this, if you are running a per-family Qwen3-30B pass with
`HALO_TEST_ENV_GRPO_SGLANG_MODEL`, you need to set `SGLANG_TOOL_PARSER=qwen25`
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

AI-assisted contributions are welcome under the terms in
[`CONTRIBUTING.md`](../../CONTRIBUTING.md#the-one-rule). `CLAUDE.md` and `AGENTS.md` are binding on humans as
well as on agents. For PR and issue text, commit messages and release notes, follow the `voice` skill,
`skills/voice/SKILL.md`.

## Tests

The CPU tests run under pytest. The GPU tests are scripts that are launched through a manifest
(`tests/gpu/manifest.py`), and each row is launched with `torchrun`, unless it declares
`launcher="python"`. In that case it runs as a single process that starts its own ranks, such as a
`halo launch` driver like `trainers/other/test_entry_scripts.py`.

Most of the conventions below are enforced by the tests in `tests/cpu/conventions/`.

- Test behavior, never private internals. Assert that the loss is finite, that it decreases, that the output
  shapes are correct and that unsupported configs are rejected.
- A CPU test file is an ordinary pytest module, and ends with
  `if __name__ == "__main__": raise SystemExit(pytest.main([__file__, "-v"]))`. This way, running the file
  directly runs exactly what `pytest` collects. `tests/cpu/conventions/test_test_conventions.py` enforces
  this entry point, and refuses any other. It also refuses a hand-listed runner and a printed pass/fail
  summary.
- No file needs to declare the `cpu` marker in `pytestmark`, because `tests/conftest.py` applies it by path,
  to every item under `tests/cpu/`.
- To sweep over files, recipes or registry rows, write one test that loops over the rows, and wrap each row
  in `subtests.test(<row id>)`, a fixture that is built into pytest. pytest then reports the failing row by
  its id, with its assertion, and continues with the rest of the rows. An empty loop would pass, so also
  assert that the row list is not empty, either in the sweep or in one guard test of the module that reads
  the same row source. Rows that build a model, run a step or start a process get one parametrized case each
  instead.
- Imports resolve from the image, not from `sys.path` manipulation. The image sets `PYTHONPATH=/workspace`
  and `tests/conftest.py` inserts the repo root into `sys.path`, which makes `from halo...` and
  `from tests.common...` work under `pytest` and in a standalone `torchrun`. Tests import a tool's driver
  from its location in `halo/` (e.g. `from halo.checkpoint.tools.model_merge import merge_models`). Tests
  that drive a CLI's own parser import from `scripts/` (a namespace package) by dotted path (e.g.
  `from scripts.environments.inference.eval_code_contests import parse_args`). If a test needs its own
  module object, or a file outside the packages (e.g. under `docker/`), use
  `tests.common.repo.load_script_module` to load the file by path.
- Every first-party reference must resolve. The test `tests/cpu/conventions/test_references_resolve.py`
  checks this statically, without running anything. It resolves each first-party import, `patch` /
  `monkeypatch` target, attribute chain on an imported module or class, dotted name and repo-root path. It
  reads the Python and text files under `halo/`, `scripts/`, `tests/`, `docker/` and `.github/`, plus the
  image builds, `Makefile`, `pyproject.toml`, `.env.example`, `.pre-commit-config.yaml` and the recipes. So
  if you move a module or leave behind a dead patch target, the CPU tier fails, even if only a GPU script
  uses the reference. If an attribute is provided by a third-party base class (`Function.apply`), it goes in
  the per-base `_EXTERNAL_BASE_ATTRIBUTES` list in `scripts/docs/references.py`. Similarly, text that looks
  like a reference but isn't one is exempted in the per-file `_NOT_REFERENCES` list in the test.

  The sweep also checks the binding behind each reference. An import must name the module that defines the
  thing it imports, since a re-binding module is a second way to reach the thing, even after it has moved. A
  patch of a module's own top-level name must patch a name that some function reads when it runs, otherwise
  the patch does not intercept anything.
- An error, warning or field help names the function, class or constant its reader acts on, not a source
  path. `tests/cpu/conventions/test_messages_name_symbols.py` fails a string in `halo/` or `scripts/`
  that names a package file by path. Docstrings are exempt, and so is the path of a `scripts/` tool that
  a user runs.
- When you move code, update every reference to it in the same change. That includes imports (a `from`
  line with several destinations is split per destination), `patch`, `monkeypatch`, `caplog`,
  `sys.modules` and `import_module` strings, and repo-root paths. Do not leave a re-export. Splice the
  source text at the AST nodes' offsets, or use libcst in a throwaway environment,
  `uv run --no-project --with libcst <script>`, which leaves `uv.lock` alone. Never regenerate a file
  with `ast.unparse`, which drops comments. `make verify-move BASE=<sha>` proves that the move did not
  change any code ([Move kit](#move-kit)).
- `tests/cpu/conventions/test_import_layering.py` enforces the import layering. The test reads the
  import graph and checks it against its layer table, `_LAYERS`. A unit may only import units from lower
  rows. `cli` may not import from the package. The tool-safe units may not reach a process group,
  parallelism or rollout sync. Only one module may import `deep_ep`, and only lazily. Cycles are not
  allowed. The test also refuses a raw toolkit env read and asserts that `_LAYERS` equals the table
  [Architecture](../reference/architecture.md#layer-table) renders. `TYPE_CHECKING` imports are exempt.
- Convention tests are also run on the hosted runner. The `conventions` job in `.github/workflows/lint.yml`
  runs the files it lists on the standard library and pytest alone, so a listed test reads the source with
  `ast` and takes repo helpers from `tests.common.repo`. If a listed test runs a probe script, it must also
  name the files the probe collects in `_PROBE_COLLECTS`
  (`tests/cpu/conventions/test_hosted_conventions_are_stdlib.py`).
- Remote code is loaded into the module cache of the test process itself, because `tests/cpu/conftest.py`
  points `HF_MODULES_CACHE` at a scratch directory per process before transformers is imported. Do not
  redirect the cache inside a test around a `trust_remote_code` load. transformers puts each cache it copies
  into on `sys.path`, and never removes it. The `transformers_modules` package can then stay bound to the
  test's temporary directory, which breaks every later local remote-code load in that worker.
- A gloo group that a test destroys is freed in the test's own process. If a `datasets` map worker, which is
  forked, freed such a group, it would hang in its destructor, so `tests/cpu/conftest.py` collects garbage
  after any test that leaves more gloo work-loop threads than it started with.
- A `run_gloo_ranks` rank runs each gloo group's works on one thread, not the two torch uses by default. In
  torch 2.11, both threads write the group's last-op name without a lock
  ([pytorch/pytorch#179848](https://github.com/pytorch/pytorch/issues/179848)). Two functional all-gathers
  (`DTensor.full_tensor`) that finish at the same time then free the name's buffer twice. The rank aborts on a
  malloc check, or faults at some later, unrelated free. If the test process creates a gloo group itself, that
  group keeps torch's default two threads.
- A test must not leave its worker as a child subreaper. When the reference driver is launched on CPU, its
  process becomes a child subreaper and stays one, so `tests/cpu/benchmarks/conftest.py` resets the flag after
  each test there. Otherwise a later sandbox test in that worker would find the flag set, because a bubblewrap
  run keeps a flag that its process already has.
- A test must not leave Ray running in its worker. `tests/cpu/conftest.py` fails a test at teardown if Ray is
  running at the end of the test, but was not running at the start, and shuts that Ray down. Otherwise every
  later test in the worker would find `ray.is_initialized()` true, and code that starts Ray only when it is
  down would join that Ray. To prevent the code under test from starting Ray, replace `ensure_ray_initialized`
  in the module that calls it. That function reads the `ray` of `halo/environments/rollouts/ray_actors.py`, so
  stubbing the `ray` of some other module leaves the real start in place.
- If a test loads an oracle itself, it has to call `finalize_loaded_model` once the weights are on their
  device, which is how production loads are finalized too. Without this call, transformers 5 leaves the rotary
  table of a remote-code family as uninitialized memory. That noise in the oracle then looks like an error in
  the parallel run. In any test file that runs a forward, `tests/cpu/model_loading/test_load_finalization.py`
  fails a function that loads by a family's own `trust_remote_code` and does not call `finalize_loaded_model`.
- A bf16 MoE oracle only compares the rows where the router's top-k margin is larger than bf16 noise. Inside
  that noise, the trainer and the oracle can pick different experts, and later layers then differ by far more
  than any tolerance.

  `routing_clear_rows` (`tests/common/offline_grpo.py`) clears the rows where a bf16 oracle makes the
  same choices as fp32, and where the fp32 margin of every router, at each position that a scored
  log-prob reads, is more than twice the largest bf16-vs-fp32 logit difference.

  That is the bar for the oracle's own kernels only. The trainer's kernels are not measured, so a
  comparison uses only rows that also have a margin at least `ROUTING_HEADROOM` times that difference.

  The KL batch takes two of those rows, preferring rows with twice that headroom first and then the most
  completion tokens.

  Scan the policy that the check compares, because doubling a tied head moves the routers.

  The offline-GRPO KL test suites train beside a pool of random words, so that enough rows qualify. If
  there are not enough, the KL batch fails `kl_rows_clear_routing_noise`, and the unsharded reference
  rows in the CP suite fail `reference_rows_clear_routing_noise`.
- Test data is deterministic and seeded. The GPU tests use synthetic problems created with a fixed seed,
  and only rank 0 prints. A fixed seed is not enough for a batch that goes through a chat template,
  because `strftime_now` in the template stamps the current date. gpt-oss does this in its harmony system
  message. For a fixed batch, use `tests.common.ep_reference.fixed_chat_batch`, which pins
  `CHAT_TEMPLATE_NOW`.
- GPU tests are registered in the manifest. To add a test, put a script in `tests/gpu/` and add a
  `TestSpec` for it (see the
  [fields](../../skills/write-tests/harness.md#register-in-the-manifest-testsgpumanifestpy)). Any script
  that is missing from the manifest fails collection. The same is true of any `bench*.py` file that is
  neither in the manifest nor in `_UNMANIFESTED_BENCHMARKS`.
- GPU tests are run through pytest. You can use `make test-gpu-core`, or a marker expression over the
  directory, such as `pytest -m "gpu and ep" tests/gpu`. Only the launcher entry points listed in
  `LAUNCHER_ENTRYPOINTS` are collected under `tests/gpu/`, so no GPU script is imported at collection
  time, and no CPU test or helper in `tests/common` reaches one either. Any fixture that you need in both
  tiers belongs in `tests/common/`. The launcher gets its `--master_port` from `free_port()` in
  `tests/common/ports.py`. The kernel picks a port and the worker holds the socket open until it exits.
  On Linux, the worker sets `SO_REUSEADDR` after it binds, so that the listener can bind the same port.
  On stacks that require it at bind time, such as gVisor, the worker sets it first. `TMPDIR` is also set
  by the launcher, to a per-run directory under pytest's basetemp. Never hardcode either of these.
- Scratch goes in the directory that the launcher gives you as `TMPDIR`. Use `setup_cache_dirs` for
  per-rank directories. For a checkpoint that rank 0 writes and the other ranks read, use
  `shared_scratch_dir` (`tests/common/distributed.py`). Scratch directories that are tagged with
  `SCRATCH_DIR_TAG` and older than 6 h are deleted at the start of the session. Put checkpoint locations
  in `tests/common/models.py`, and never hardcode a path like `/mnt/...`.
- Use the `gpu_test_main` harness (`tests/common/harness.py`). Build your checks from the shared helpers,
  then return `ctx.metrics(trainer)`, so that the result line includes tokens/s/GPU and peak memory
  ([`skills/write-tests/harness.md`](../../skills/write-tests/harness.md)). If the harness can't express
  the script's lifecycle, add the script to `_OWN_LIFECYCLE`
  (`tests/cpu/conventions/test_gpu_harness_conventions.py`) with its reason. Shared helpers go in
  `tests/common/`, one concern per module. No module name may use a grab-bag word
  (`tests/cpu/conventions/test_module_names.py`).
- Cover the matrix and the rejections. If you add a new parallelism mode, you need to test its
  correctness for each supported combination, and also test that the unsupported ones are rejected. The
  markers select the tier (`core` or `full`), the world size (`1gpu 2gpu 4gpu 8gpu`, matching the row's
  `nproc`) and the capabilities (`ep cp tp etp pp hsdp vlm lora moe` and the model family). Rows using
  `vllm_server` or `sglang_server` need a live container and are always `full`. For a server row, the
  markers also select its `SERVER_TIER` pass. A row with neither `moe` nor `untied_dense` is in the dense
  pass. A row with `moe` (and `gptoss` for a gpt-oss row) is in a MoE pass. A row with `untied_dense` is
  in the untied-dense pass.

### Test knobs

The GPU launcher in `tests/gpu/conftest.py` does not import `halo/env.py`, because that would pull
torch into the launcher. Instead it reads its knobs with raw `os.environ`, and matches each one as a
literal string:

| Var | Meaning |
|---|---|
| `VLLM_SERVER_URL` / `SGLANG_SERVER_URL` | The live server the `vllm_server` / `sglang_server` tiers drive (default `http://localhost:8000` / `:30000`); set by the shipped infrastructure (`Makefile`, `docker-compose.vllm.yml`), hence no `HALO_TEST_` prefix |
| `HALO_TEST_LAUNCH_ID` | Set by the launcher on every launch so the orphan sweep finds surviving workers in `/proc`; do not export it |
| `HALO_TEST_NPROC` | Set by the launcher for a `launcher="python"` row: the rank count its script starts (`halo launch -n`) |
| `HALO_TEST_REQUIRE_SERVER` | The engine name (`vllm` / `sglang`, set by the `make` server tiers) whose tests must not skip: an unreachable endpoint raises a `UsageError` instead |

The test scripts read their own knobs through `halo/env.py`, all prefixed with `HALO_TEST_` so they
cannot collide with a stray export, with the one exception of `VLLM_MODEL` below, which is a server-side
variable. The knobs that are shared across suites are:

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
| `HALO_TEST_SGLANG_SERVER_URLS` / `HALO_TEST_SYNC_SERVER_CONTROL` | The SGLang servers of the `single_group` weight-sync rows (`trainers/grpo/test_single_group_sync.py`, `--backend sglang --servers N`; the vLLM rows read `HALO_TEST_VLLM_SERVER_URLS`), each serving Qwen3-0.6B. A row skips if there are fewer URLs than `--servers`. `trainers/grpo/test_single_group_failure.py` also needs an executable in `HALO_TEST_SYNC_SERVER_CONTROL`, called `<it> kill <index>`, `<it> restart <index>` or `<it> restart-all`, and returning once the servers it touched serve again. It skips without one. |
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
(`HALO_TEST_<SUITE>_MODEL`) and run that row with the override set. That gives you a per-family pass.

`core` is the pre-merge gate and so should be kept small and fast (≤2 GPUs, tiny model), but size the host
from the manifest, not from that intent. Most manifest entries have a `core` row, some of those rows need 4
GPUs, and many have 1500–2400 s timeouts. A large minority load a real multi-billion-parameter checkpoint
(gpt-oss-20b, ZAYA1-8B, Qwen3-30B-A3B, Qwen3.5-2B, Qwen3-VL-2B and three Ling/Ring checkpoints), so the
summed worst-case timeouts pass 100 hours. The manifest is the only place with exact counts.

A big-checkpoint entry stays `core` only as a correctness gate, a comparison against an independent
reference. `parallelism/ep/test_ep_modes_vs_reference.py` is an example. It checks gpt-oss and
Qwen3-MoE parallel modes against the dense reference.

Smoke tests on the same checkpoint (`trainers/sft/test_sft_gptoss_modes.py`,
`trainers/lora/test_lora_mixed_merged_save.py`) are `full`.

Run `make test-gpu-core` on purpose, not as a quick check. If you add a new heavy or many-GPU test,
mark it `full`. `gpu-tests.yml` has a budget of 6 h for the core tier, so a new core entry that pushes
past that belongs in `full`.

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

`make bench` takes one 8-GPU node and runs the rows of `tests/gpu/profiling/run_baseline_benchmarks.sh`
on it. Each row is a `torchrun` launch at sequence length 4096 and batch 1, with gradient checkpointing
on and the production attention and grouped-GEMM defaults:

| Rows | Script | Keys |
|---|---|---|
| Qwen3-8B under FSDP2, CP2, TP2 | `benchmark_sft_dense.py` | `sft_dense_qwen3-8b_{fsdp,cp2,tp2}_s4096` |
| gpt-oss-20b under EP1, EP2, EP8, EP8 × TP2, EP4 × ETP2 | `benchmark_sft_ep.py` | `sft_ep_gpt-oss-20b_{ep1,ep2,ep8,ep8_tp2,ep4_etp2}_s4096` |
| the EP8 row's gathered save (`--measure_save`) | `benchmark_sft_ep.py` | `sft_ep_gpt-oss-20b_ep8_gathered_save` |

Every rank prints one `__HALO_BENCH__` line per key, via `tests/common/reporting.py`. The key names the
golden it is checked against, `tests/baselines/bench/<key>.json`, which records the commit, image, date,
world size and command it was measured with, and the metrics from at least five repeats.

`make bench BAND=1` runs the rows and checks them against the goldens, via
`tests/common/equivalence/bench_band.py`. It writes the evidence to `evidence/bench_band-<revision>.json`.
`make bench-band` re-checks the logs `make bench` left at HEAD, without GPUs.

- **The band.** For each gated metric, the band is the mean of its baseline repeats, plus or minus a margin
  or twice the spread of the repeats, whichever is larger. `tokens_per_second` (mean over ranks, 2% margin)
  and `save_seconds` (6%) must stay inside the band on either side. That means a faster run fails too, so a
  speed-up has to re-record its baseline. `peak_allocated_gb` (0.5%) and `save_peak_rss_gib` (1%, the save's
  peak resident host memory) take the highest value over ranks. They only have to stay at or under the upper
  edge, which is never below the highest repeat. MFU, S-MFU and TFLOPS are never gated and stay under
  `metrics.diagnostics`.
- **The corpus.** Every row trains on `create_benchmark_dataset` (`tests/common/datasets.py`). It creates
  seeded, uniform token ids that no model can fit, which keeps the routing of an MoE row constant, and with
  it the step time and the peak on the hottest EP rank. Between the five baseline repeats of EP8, EP8 × TP2
  and EP4 × ETP2, throughput differs by at most 2% and peak by at most 0.04 GiB.
- **A quiet host.** A row runs 4–17% slower when another job puts CPU or network load on its host. Recording
  refuses such a repeat, and a band run that hits one fails.
- **Flags.** Each training line reports the mean and median step time of its rank (`mean_step_time_ms`,
  `median_step_time_ms`), and the band uses the values from rank 0. If a repeat has a mean more than 2% off
  its median, it is flagged but never failed. Re-run it before you read its throughput as a regression.
- **Same command.** You can only compare a key with a baseline that comes from the same command on the same
  GPU model, with the same number of ranks. A measured key that has no baseline fails, and so does a baseline
  that the run did not measure.
- **Another machine.** Even with no change to the code, a run can miss its baseline on another machine of the
  same type. On a second B300 machine, for example, gpt-oss-20b EP1 read 2.4% under its baseline, even at the
  baseline's commit. If you need to know whether the code caused a miss, run an A/B of the baseline commit
  and HEAD on the machine that missed.

`make bench RECORD=1` runs the rows five times from a clean tree and writes the baselines only if no
repeat is an outlier. A repeat is an outlier if a rate or duration is outside the band of the other
repeats, widened to four times their spread, or if a peak is above its upper edge. The run also deletes
any baseline that it did not measure. Commit the files that it writes.

The negative control is `make bench BAND=1 EXTRA_DOCKER_ENV="-e HALO_TEST_EP_FORWARD_DELAY_MS=2"`. It must
fail the `tokens_per_second` check for every EP row and pass the dense rows and the save. EP4 uses ETP2,
because pure `ep_size > 2` with `ep_group_size < nvlink_domain_size` is rejected at config time
([Expert Parallelism](../parallelism/expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs)).

### Goldens

The goldens are JSON files in `tests/common/goldens/`. Each one is generated by the module next to it
and checked against the current code by a CPU test. A refactor leaves them alone. Regenerate a golden
only for a deliberate change, in a commit that says so:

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

The grid (`tests/common/goldens/shape_grid.py`) covers every shape `ParallelismConfig` accepts with a
pipeline stage of at most 32 ranks, at every NVLink domain that divides the stage. It also covers the same
sweep at 64, 72, 128, 144 and 256 ranks, on 8-GPU nodes and 72-GPU NVL72 racks. Each grid golden (a
`GridGolden`) stores a digest per shape, and the full record for a readable subset, so a failure reads as a
diff. Six of the goldens need a note:

- **`ep_group_order`.** The record is taken on a gloo default group, where every group is a `new_group`
  call. On an NCCL group bound to its device, each call splits its groups all at once
  (`tests/cpu/parallelism/test_group_split.py`). `new_group` is a collective over the default group, so if a
  rank were to make other calls than rank 0, it would hang a real job. The generator raises in that case.
  Two calls over the same members build two communicators, so a reordered call fails here even where
  `rank_layout`, which compares memberships, would pass.
  `tests/cpu/parallelism/test_parallelism_config_gate_order.py` separately pins the order of
  `ParallelismConfig`'s gates.
- **`load_collective_trace`.** `tests/common/collective_recorder.py` runs a load as a single, simulated rank,
  over torch's fake process group and an in-memory store. To do that it replaces every `torch.distributed`
  function under each name that a module holds it by. It also records any collective that DTensor issues, and
  raises on one it has no model of.
- **`weight_sync_wire`.** The vLLM image unpickles the id as its own class, via the shim at the same module
  path. The test therefore also checks that `Dockerfile.vllm` writes the shim for the module the golden names.
  If you move `ncclUniqueId`, you change the pickle bytes, so move the shim with it and regenerate the golden
  in the same commit.
- **`weight_sync_transcript`.** NCCL and CUDA are faked on the CPU, and the clients run against
  `FakeVLLMServer` and `FakeSGLangServer` (`tests/common/fake_engines.py`).
- **`token_mix_stream`.** A checkpoint resumes by sample index, so changing the order would resume runs onto
  different rows. A change to the order therefore comes with a raised `ORDER_VERSION`
  (`halo/data/sources/token_mix.py`). A mix holds one token width, so its two sources here are the two task
  files of the 4-byte source in `tests/common/datatrove_shards.json`. That record holds the files datatrove
  0.10.1 wrote for two sources (2- and 4-byte ids), next to each document tokenized separately from datatrove.
  No image ships datatrove, so you re-write the record by hand in an environment that can import it:
  `python -m tests.common.datatrove_shards --write`.
- **`registry_order`.** The check runs in a fresh interpreter, so what it sees is the order that the
  code and the generator's imports produce. It records the classes by name, so moving a class does
  not change the file as long as each name and its order stay the same.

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

The kit spells a name in head terms by following every rename git finds, each declared symbol rename, and
each definition that moved to another module under its own name. A name that a function binds hides the
module-level one. A path in a string follows the rename of the file it names, or of that file's directory
when every Python file in the directory moved to one new directory. A library decorator (`@dataclass`,
`@lru_cache`) is considered part of the definition, so a carve may move it.

The kit also lists under `patch_targets`, for review, each patch in head on a name that a touched module
only imports. A renamed method's callers through an instance read as changed.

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

`added` is the list of definitions that the carve introduces, and `goldens` is the list of golden files
that the change regenerates on purpose. A declaration that the trees contradict fails.

`MOVE_ARGS` can be used to pass in additional flags. `--require` is the list of checks that the carve's
proof relies on, because a carve that extracts new functions fails `definitions` by design.
`--min-similarity` lowers the similarity threshold for a rename that includes some changes.
`--ignore-docstrings` can be used to compare a change that only modifies prose:

```bash
make verify-move BASE=<sha> RENAMES=<map.json> \
  MOVE_ARGS="--require renames string_literals raise_templates side_effects goldens --min-similarity 70"
```

If a required check fails, `make verify-move` exits with a non-zero status. The command runs under your user
id, so the evidence file is owned by you.

The tests in `tests/cpu/conventions/test_move_kit.py` seed each kind of change on a scratch repository.

### Comparison harnesses

The checkpoint, EP, CP and efficiency harnesses all work in the same way. They run their own module in
`BASE` and in `HEAD_REF`, using the code in each tree, so `BASE` must already contain that module.
They then write `evidence/<harness>-<head sha>.json`, which is git-ignored, with every delta keyed by
its path in the output.

If a flagged change declares deltas, name their cases in `ACCEPT="<case> ..."`. Each is either a case
path or a prefix of one, so `ACCEPT=cpu/qwen3_moe` accepts the deltas for every EP record of that
family. Accepted deltas are still recorded in the evidence, under `accepted`, but they do not fail the
verdict.

You can use `FAMILIES=` to limit a run to some of the tiny families.

The harnesses compare results on tiny models and measure no speed. To measure a change against a base
commit on a real model, use the [reference benchmarks](../optimization/reference-benchmarks.md).

The checkpoint and EP harnesses only run families that appear in both trees' `FAMILIES` rosters. So if you
add, drop or rename a family, the rest are still compared against the base. The tree whose roster is
missing a family logs it, and that family is also listed in `skipped`
(`tests/cpu/conventions/test_harness_family_rosters.py`). Every verdict also fails on an unexpected raise.

The EP, CP and efficiency harnesses all run a negative control. The head tree reruns one case with a
perturbation planted in it, and the verdict fails if that record matches its base or raised.

- **Checkpoint artifacts** (`make verify-artifacts`, `tests/common/equivalence/checkpoint_artifacts.py`) saves
  a tiny model of each family (the dense roster, every EP family and its multimodal wrappers) in fp32 and
  bf16, as an export and as a training checkpoint, through every saver mode that can run in a single CPU
  process: the FSDP2 gathered stream, CP over plain parameters, CP over FSDP2, the TP saver, EP with
  FSDP2-managed experts (`ep_size == 1`), EP with FSDP-ignored EP layers, native LoRA for experts as an
  adapter and merged, and attention LoRA through the PEFT saver. For a full-weight training checkpoint it also
  saves the optimizer shard and its meta after one AdamW step.

  The comparison is file by file. It checks the set of files and their permission bits, then compares each
  safetensors header and tensor digest, each JSON file by value, and each torch file by key and tensor. Both
  producers run with the same string hash seed, because the order of a set can end up in
  `adapter_config.json`.

  The per-rank EP save, the PP stage save, and every multi-rank gather need more ranks, so the GPU
  checkpoint suites cover those. `tests/cpu/checkpoint/test_checkpoint_artifacts.py` has the seeded changes
  that this harness catches.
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
- **CP equivalence** (`make verify-cp`, `tests/common/equivalence/cp_equivalence.py`) brings up a two-rank
  CP group in each tree on the CP roster. It uses tiny models that cover every Ulysses wrapper class, with
  the Qwen3 wrapper on its dense, MoE and VL classes. It checks two levels: the first attention layer given
  fixed hidden states, and the model under `UlyssesModel` through its loss. If the base tree doesn't have a
  family in its roster, there is nothing to compare it with, so it is skipped and listed under `skipped`.

  The base tree is run twice. If a record is identical in the two runs, it is compared bit for bit with head.
  If it is not, it is listed under `enveloped`. In that case the forward is still compared bit for bit, and
  each gradient must stay inside the difference between the two base runs.

  The `TIER=gpu` tier runs bf16 with `full_determinism`, using the flash kernel that CP selects for each
  family (FA4 on Blackwell when the family allows it and FA2 otherwise, FA3 on Hopper). The CPU tier runs fp32
  on gloo, using plain torch attention under the flash contract. The negative control moves a single attention
  weight by a few ulps (`tests/cpu/parallelism/test_cp_equivalence_harness.py`).
- **Efficiency** (`make verify-efficiency`, `tests/common/equivalence/efficiency_callback.py`) drives each
  tree's `EfficiencyCallback` through the same scripted steps. It compares every logs dict the callback
  fills, every record logged under the package and the `snapshot_efficiency` row. CUDA is scripted as a
  B300. The clock, the token counter and the document source all follow a fixed schedule, so every figure
  is a function of the code.

  The cases cover every family on one rank and under EP with FSDP2, and three families also run on every
  parallel shape, pipeline stages included, built with the real wraps on torch's fake process group. The
  edge cases are an unknown GPU, fp8 / fp32 / tf32, a frozen LoRA base, an estimate that raises, no
  layer list and no parameters. Cases that exist in only one tree are listed under `new` or `dropped`.
  The negative control moves one step's clock by a tick
  (`tests/cpu/callbacks/test_efficiency_harness.py`).

## Docs

When you change code under `halo/`, update the doc page that owns it in the same PR.
`skills/docs/docs-ownership.md` maps the code to the pages. Follow the style charter in the `docs` skill
(`skills/docs/style.md`).

`make docs` runs the link, anchor and code reference check that blocks a merge
([Continuous Integration → Hosted tier](../infrastructure/ci.md#hosted-tier)).

Each figure in `agent-docs/assets/` is rendered from the HTML page next to it. The page holds the data and
draws it in the style of the `visuals` skill (`skills/visuals/SKILL.md`). It links the skill's shared kit,
`skills/visuals/kit/`, which holds the color tokens, type scale and page skeleton, and the element, arrow
and axis helpers. A change to the kit reaches every figure on the next render.

To change a figure, edit the page or the kit, then run `make diagrams` on a host with Chrome, the skill's
fonts and OptiPNG. Commit the page, the PNG, `agent-docs/assets/figures.sha256` and any alt text change
together.

CI does not re-render the figures, since the fonts are licensed and stay off the runners. It does fail a
figure that is stale against what it is rendered from
([Continuous Integration → Hosted tier](../infrastructure/ci.md#hosted-tier)).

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
