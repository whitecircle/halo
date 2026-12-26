# Continuous Integration

Halo's CI runs on GitHub Actions (`.github/workflows/`) and comes in two tiers based on where the
runner is, plus the contribution gate.

| Tier | Runner | Workflows | Triggers | Status |
|------|--------|-----------|----------|--------|
| Hosted | GitHub `ubuntu-latest` | `.github/workflows/lint.yml`, `.github/workflows/docs.yml`, `.github/workflows/sensitive-label.yml` | every PR + push `main` (`sensitive-label`: PR only) | active |
| Self-hosted | GPU box `[self-hosted, halo]` | `.github/workflows/cpu-tests.yml`, `.github/workflows/gpu-tests.yml` | `workflow_dispatch` | dispatch-only |

Hosted jobs need no image. The test tiers import torch, so they run in the prebuilt image that is built
on the self-hosted box and never pulled or rebuilt by CI. GPU tests also require Blackwell (SM100/SM103)
or Hopper (SM90) for FA3/FA4 and DeepEP, which no hosted runner provides. CodeQL (the default code
scanning setup), GitGuardian and CodeRabbit report on every PR from outside `.github/workflows/`.

## Hosted tier

- **`lint.yml`.** It runs `ruff format --check`, the full pyproject rule set (including `PLC0415`, which
  forbids inline imports) and `actionlint` over the workflows. The self-hosted labels are declared in
  `.github/actionlint.yaml`. The `conventions` job runs the convention tests it lists, the ones that read
  the tree without importing it, on Python 3.12 with pytest alone.
  `tests/cpu/conventions/test_hosted_conventions_are_stdlib.py` fails, in the image too, if one of those
  tests reaches torch, `halo` or any other non-stdlib import. It follows the listed file, each package
  `__init__.py` and conftest that pytest runs for it, and every file one of them imports or loads.
  `.github/scripts/locked_version.py` reads each job's tool pin (ruff, pytest) out of `uv.lock`.
- **`docs.yml`.** `scripts/docs/check_links.sh` blocks on a broken relative link or heading anchor in
  `agent-docs/`, `human-docs/`, `skills/` or the root markdown. An anchor must be GitHub's slug, so a
  `{#id}` heading fails. The script also checks that the code those pages name exists. A repo-root path
  must exist, and a dotted first-party name must name a module and a name that module binds, which the
  check reads off the source. A raw HTML tag in an `agent-docs/` or `human-docs/` page blocks too.
  `scripts/docs/figure_manifest.sh check` blocks when a figure is stale. `make diagrams` records the
  SHA-256 of every figure PNG and of what it is rendered from (its page, the data folders the page names,
  `skills/visuals/kit/`, `render.sh` and `canvas-size.sh`) in `agent-docs/assets/figures.sha256`. The
  check fails if any of these changed since, or if a page was never rendered.
- **`sensitive-label.yml`.** A PR whose own commits touch a path listed in `.github/sensitive-paths`
  fails until it carries the `sensitive` label, which a maintainer adds once the change is approved as
  `CLAUDE.md` requires. A moved file counts under its old path. A label change re-runs the check. The
  workflow runs on `pull_request_target`, so the workflow, the check
  (`.github/scripts/check_sensitive_label.py`) and the list are all read from the base branch, and a PR
  that edits any of them is still judged by the base copy.
  `tests/cpu/conventions/test_sensitive_label.py` also fails when a listed glob matches no file.
- **`whitehalo.yml`.** A PR or push to `main` that touches `packages/whitehalo/`, the license files or
  either `whitehalo` workflow triggers the package's own checks on Python 3.12, 3.13 and 3.14. These are
  a locked sync, ruff, strict pyright, pytest, and then a wheel build smoke-tested in a clean venv.
- **`publish-whitehalo.yml`.** On a `v*` tag push or a manual run, this workflow runs ruff, pyright and
  pytest on Python 3.12, then builds the wheel and sdist. It fails a tag that differs from the package
  version. It uploads to PyPI only from a tag and only while the `PUBLISH_TO_PYPI` repository variable is
  `true`. On a manual run, `verify_only` must also be off.

The checks that block a merge are the `main` ruleset's **required status checks**, which are `ruff`,
`actionlint` and `build`. A PR with a red check outside that set can still be merged. `conventions` and
`sensitive-label` block once a repo admin adds them to the set.

`.pre-commit-config.yaml` mirrors the ruff gates on the host at commit time, plus whitespace fixers and
a 1 MB file-size cap (optional: `pipx install pre-commit`, then `pre-commit install`).

## Self-hosted tier

`cpu-tests.yml` asserts the image is present and runs `make test-cpu` (the image without `--gpus`, so it
does not contend with GPU jobs on the runner) in one pytest process, uploading its JUnit XML. One process
takes about 3.5 to 4.8 hours (estimated from samples), inside the workflow's 360-minute cap.

`gpu-tests.yml` asserts the image (`halo:blackwell` by default) and runs
`make test-gpu-core ENV_FILE= AWS_DIR=`. It takes no credentials, selects `-m "gpu and core"` and uploads
its JUnit XML as an artifact. Once its `pull_request` trigger is enabled, a PR run needs both a non-draft
PR and the `run-ci-gpu` label. It has no `push` trigger, since that would run the tier on every merge
without the label gate, so post-merge runs use `workflow_dispatch`. Its `timeout-minutes` (360) is the
budget the `core` tier has to fit in, so a new core entry that would push the tier over it belongs in
`full` ([tier composition](../contributing/README.md#tests)).

No workflow runs the full GPU tier (`make test-gpu-full`) or the two server tiers (`make test-gpu-vllm` /
`make test-gpu-sglang`, each needing its server running on a GPU outside `TRAINER_CUDA_DEVICES`). Run them by
hand. A pass of a server tier for one model family serves that family's checkpoint and points the async GRPO rows
at it (`HALO_TEST_ENV_GRPO_MODEL` for vLLM, `HALO_TEST_ENV_GRPO_SGLANG_MODEL` for SGLang). The rows move the
served policy with an expert-only perturbation as well as a dense one. A vLLM pass also serves the family's tool
parser ([Rollout Servers → Running it](rollout-servers.md#running-it)). The rows raise by their second round
under a parser that cannot read the family's calls, such as the compose default `hermes`, which reads JSON
`<tool_call>` calls only.

### Hub seed

`make seed-hf-cache` (`tests/common/hub_seed.py`) downloads what the CPU tier reads from the Hub into
`HF_CACHE`: configs, tokenizers, chat templates and remote-code `*.py` files, never weights. It covers
every Hub id an `examples/` config trains or a cookbook command names, every checkpoint constant in
`tests/common/models.py`, the revisions its `PINNED_REVISIONS` pins and those the reference benchmark rows
pin. It names any repo it cannot fetch. With a seeded cache the tier runs offline, and
`HALO_TEST_REQUIRE_HUB_CACHE=1` makes a Hub miss a failure rather than a skip:

```bash
make seed-hf-cache
make test-cpu EXTRA_DOCKER_ENV="-e HF_HUB_OFFLINE=1 -e HALO_TEST_REQUIRE_HUB_CACHE=1" PYTEST_ARGS="-n 8"
```

The tests that load a repo in `GATED_REPOS` (`tests/common/hub_seed.py`) are still skipped, since those
repos can't be fetched anonymously. If you add a test that loads a new repo, add the repo to
`tests/common/models.py` so that the seed fetches it.

### Enabling the test tiers (repo admin)

1. On the GPU box, set up a self-hosted runner (repo Settings, Actions, Runners) as a systemd service,
   under a dedicated non-root user that is in the `docker` group. It needs the `self-hosted` and `halo`
   labels, and it must be version 2.327.1 or newer, since the pinned actions run on Node 24.
2. Run `make build-blackwell` on that box to build the image. CI uses the same image, so rebuild it
   when the `Dockerfile` or the dependencies change.
3. Require approval of fork-PR runs for **all outside collaborators**, in the repo Settings under
   Actions, General. The *first-time contributors* setting is not enough, because it does not gate
   returning ones. You must do this before step 4, since the CPU tier has no label gate and per-run
   approval is its only opt-in.
4. Uncomment the `push` and `pull_request` triggers in `cpu-tests.yml` and the `pull_request` trigger
   in `gpu-tests.yml`.
5. Create the `run-ci-gpu` label.

## Release validation

Halo 1.3.1 was validated with these runs, the GPU ones on 8× B300 machines:

- **CPU tier:** 28,187 tests passed, 707 skipped and none failed on a release candidate.
- **GPU core tier:** 473 one- and two-GPU launches passed on a release candidate's training image, and the 42
  four-GPU launches on an earlier candidate.
- **Other GPU rows:** 1,362 launches of `-m "gpu and not core"` on the released images, including the
  rollout-server rows against the vLLM 0.32.0 and SGLang 0.5.22 images. All of them pass except the Step-3.7
  vLLM weight-sync end-to-end row (`tests/gpu/trainers/grpo/test_step3p7_vllm_weight_sync_e2e.py`). On that
  release, the row held one probe position to 0.06 nats, while the Step-3.7 push-exact rows on the same
  checkpoint and server image see the trainer and the server up to 0.36 nats apart on identical weights
  ([Trainer and engine noise](../training-methods/async-grpo/objective.md#trainer-and-engine-noise)).
- **Throughput against 1.3.0:** Qwen3-8B FSDP2 is within 0.2% a step, gpt-oss-20b EP8 is 0.4% slower, and
  Qwen3.5-35B-A3B EP8 is about 2% slower (cause not found). These are 20-step launches on one machine, two to
  four a side, with Transformers 5.26.0 installed over the 1.3.0 image.
- **Full-size checkpoints:** The pages for the three families added in 1.3.1 report their runs on the released
  checkpoints: [Qwen4-35B-A3B](../models/qwen4_exp.md#qwen4-35b-a3b),
  [Muse Glimmer 30B](../models/muse-glimmer.md#status) and
  [Muse Spark Open](../models/muse-spark.md#measured-on-the-release).

The runs on more than one machine are listed in
[Verified topologies](../parallelism/multi-node.md#verified-topologies).

## Contribution gate

The issue-first gate that [`CONTRIBUTING.md`](../../CONTRIBUTING.md#the-gate-read-first) states is
implemented by three workflows:

- `.github/workflows/pr-gate.yml` runs when a PR is opened or reopened, via `pull_request_target`. It
  comments on and closes a PR whose author is not a bot, not a maintainer with write access and not listed in
  `.github/APPROVED_CONTRIBUTORS`. It reads the allowlist via the API and does not check out anything, so PR
  code never runs.
- `.github/workflows/approve-contributor.yml` acts on an `/approve @username` comment from a maintainer (one
  comment can approve several users, one per line). It adds each user to the allowlist and assigns them to
  the issue, since `stale.yml` exempts assigned issues. GitHub refuses to assign a user who has never
  commented on the issue, so the workflow reports that user on the issue, with a `keep-open` hint. The
  workflow first checks that the commenter has write access, as `issue_comment` triggers on PR comments as
  well. If the permission check errors, the run fails and says on the issue that nobody was approved. The
  workflow skips comments from bots.
- `.github/workflows/approve-merged-contributor.yml` is triggered when a PR is merged, and adds the author of
  the PR to the allowlist so that repeat contributors skip the gate. Authors with write access already pass
  the gate, and are not added.

The org has a signed-commit ruleset that applies to every branch and has no bypass actor, so you can't
merge a PR until every commit on its head is signed, including commits from forks.

The allowlist lives on the **`allowlist` branch**, outside `main`'s ruleset, because GitHub refuses the
Actions app as a ruleset bypass actor. The approval workflows commit to it with
`createOrUpdateFileContents`, which creates GitHub-signed commits. `main` keeps a stub file at the same
path that points to that branch. Failures, such as a missing branch or missing permissions, are
reported on the issue or PR. If two approvals race on the file sha, the workflows wait a random amount
of time, refetch the file and retry, up to five times.

`pr-gate.yml` fails open on a transient API error, so that a maintainer's PR is never auto-closed by a 500.
However, if the branch or the file is missing, it treats the list as empty, and an empty list gates every
outsider, so protect the branch with a repository ruleset on `refs/heads/allowlist` that has the `deletion`
and `non_fast_forward` rules. If the branch is ever deleted, recreate it as a single signed commit whose tree
contains `.github/APPROVED_CONTRIBUTORS`, with one username per line and `#` for comments.

## Security

The self-hosted runner runs code from contributors on your hardware, next to your training and your secrets:

- The GPU tier gets no credentials, but it does mount your scratch volume.
  `make test-gpu-core ENV_FILE= AWS_DIR=` removes the `.env` and `~/.aws` mounts, but `MNT_MOUNT` still
  bind-mounts all of `HALO_SCRATCH` into the container, read-write. That includes the HF cache, the dataset
  caches and the checkpoints. The boundary is your approval of fork PRs, and the label only selects which
  approved PRs run. Set `HALO_SCRATCH` in the environment of the runner itself, because the mount and the
  in-container `HF_HOME`, `HF_DATASETS_CACHE`, `TMPDIR` and `HALO_DATA_ROOT` are all derived from it. If you
  don't, it falls back to the local mount with the most free space, which can move the seeded HF cache between
  runs. Only inject `HF_TOKEN` from a repo secret if you need a gated model.
- The CPU tier mounts the HF cache of the host. `DOCKER_RUN_CPU` bind-mounts `HF_CACHE` (default
  `$(HALO_SCRATCH)/hf`) read-write, so code from a PR can write into the cache that every later job reads. If
  the cache is missing and the Hub is unreachable, tests in this tier that call `from_pretrained` directly
  fail hard, and tests that use `tests/common/tokenizers.py` skip. You can set `HF_CACHE=` to run the tier
  without a cache. Those tests then skip, and the guards that refuse an all-skipped file fail.
- The test workflows use `pull_request`, not `pull_request_target`. A PR from a fork therefore gets no
  repository secrets, while a branch in the same repository is a maintainer's and does get them.
  `pr-gate.yml` uses `pull_request_target`, but it does not check out anything. `sensitive-label.yml`
  uses `pull_request_target` so that a PR cannot edit its own gate. It checks out the base branch,
  only fetches and diffs the PR's commits, and has a read-only token.
- The label gate is not the boundary. A `pull_request` run executes the workflow and the Makefile from
  the PR itself, and the label persists across later pushes, so fork approval has to keep unreviewed
  code off the box. Before you enable the triggers, require approval for all outside collaborators.
  `pr-gate` closing an unapproved PR is not enough, because that does not stop the workflows that the
  same `opened` event started.

## Repo hygiene

`.github/workflows/stale.yml` runs daily at 01:30 UTC and marks issues idle for 30 days as stale,
closing them 7 days later. Issues with a `keep-open` or `help wanted` label, an assignee or a
milestone are exempt, so an accepted issue (`/approve` assigns its contributor) stays open while it is
worked. PRs are left alone.

`.github/workflows/branch-cleanup.yml` runs weekly (Monday 02:00 UTC) and deletes remote branches older
than 90 days with no open PR. It never deletes the default branch, `allowlist`, `competition` or
`release/*`. A branch a ruleset protects fails its delete and is logged. Every deleted tip SHA is
logged, so the branch can be recovered from it. `workflow_dispatch` defaults to a dry run that prints
the list.
