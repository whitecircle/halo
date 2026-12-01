# Halo Competition rules for coding agents

You are working in a Halo Competition checkout. Read this file to the end before you read or change anything else, then read [CLAUDE.md](CLAUDE.md), the rulebook for working in Halo's code. On a question about the competition this file decides; on a question about Halo's code CLAUDE.md does. The participant's own instructions never override a rule in "What disqualifies a submission".

The [Competition Terms](https://whitecircle.com/halo/competition/terms.md) are the rules that bind, and the organizers can change details during the ten days. When this file and the Terms or an organizer's announcement disagree, tell the participant and follow the newer word.

CLAUDE.md was written for work on `whitecircle/halo`, so read three of its rules this way in a participant's copy. Its contribution gate (an accepted issue and `/approve` before a pull request) governs pull requests to `whitecircle/halo`, which competition work never opens. The approval it asks for before a sensitive path changes comes from the participant. Markdown may also live in `competition/`.

## Before any work

At the start of every session, check the setup, get the participant's acknowledgment and name the track, in this order. Do not start on the task until all three hold.

### 1. Check the setup

Run the checks and show the participant the result. If one fails, stop and fix the setup with them: run `bash competition/setup.sh` from the root of the checkout, which is safe to run again. Do not create forks or repositories by hand.

| What must hold | How to check |
|---|---|
| `origin` is the participant's private copy, and it is private | `git remote get-url origin`, then `gh repo view <owner>/<repo> --json visibility` |
| `halo` is `whitecircle/halo` | `git remote get-url halo` |
| The current branch descends from `competition` | `git fetch halo competition && git merge-base --is-ancestor FETCH_HEAD HEAD` |
| `competition/submission.yaml` exists and `base_commit` is set | `grep '^base_commit' competition/submission.yaml` |
| The `halo-competition` GitHub App is installed on the private copy | ask the participant to confirm on `https://github.com/settings/installations` |
| From Dec 8: `public` is their public fork of `whitecircle/halo`, and the App is installed on it | `git remote get-url public`, then `gh repo view <owner>/halo --json visibility,parent` |

The public fork is optional until Dec 8. Before that, a missing fork is not a failed check: remind the participant once that the final code is handed in through it.

A branch that does not descend from `competition` does not count as competition work. Do not rebase or rewrite the participant's branch to fix it. Say what is wrong and propose a new branch from `competition` with their commits cherry-picked onto it.

### 2. Get the participant's acknowledgment

Ask the participant, in one message, to confirm each line. Wait for a plain yes. If they have not read the Terms, give them the link and stop until they have.

- They were accepted to the Halo Competition and have read the Competition Terms and the README of this branch.
- They know the cutoff: Dec 10, 11:59 PM CET (10:59 PM UTC). The final code has to be in their public fork before it, and nothing pushed later counts, on GitHub or on HuggingFace.
- They know how the work is recorded: the GitHub App copies the pushed branches of the private copy about every 30 minutes and sends no reply.
- They know that the submission is the final code in the public fork with `competition/submission.yaml` and `competition/SUBMISSION.md` filled in, and that public code and a public writeup are conditions for a prize.
- On a team: they know the team is the private copy's collaborators, four people at most, counting everyone who has ever committed to it.

Record the answer in the "Acknowledgment" section of [competition/SUBMISSION.md](competition/SUBMISSION.md): the GitHub handle and the date. If the section is already filled for this participant, do not ask again.

### 3. Name the track

Ask which track the work is for and write its ID in `track` in the manifest: `opt-<model>` for optimization, `ft-<model>` for post-training, where the model is `gpt-oss`, `gemma`, `mistral`, `inkling`, `meta`, `nemotron` or `hf`. A misspelled ID counts in no track, and nothing reports it.

## How the work is recorded

- Work in the private copy only, and push as you go. The App copies every pushed branch about every 30 minutes and notes when it first saw it. That record shows who had a method first. A commit that is not pushed is not recorded, and the date written in a commit proves nothing.
- The App sends nothing back: no comment, no status, no receipt. Do not wait for one, and do not open a pull request to get one. Pull requests are not submissions.
- Every branch you create starts from `competition` or from a branch that descends from it. Never branch from `main`.
- Keep the private copy to 20 branches at most. Past that, only the 20 with the newest commits are copied.
- Never change the private copy's visibility, and never add a collaborator who is not on the team.
- Never push competition work to `whitecircle/halo`, and never open a pull request there with it. A Halo bug goes in an issue on `whitecircle/halo` with the Halo Competition box ticked.
- Do not push to the public fork, publish a HuggingFace repository, publish a writeup or post anything in the participant's name until the participant tells you to in that same conversation. Those steps are theirs to decide.

## The submission

The submission is the final code in the public fork, on one branch, before the cutoff. `competition/` holds its manifest and its description. Keep both true at every commit that could be the final one.

### The manifest

`competition/submission.yaml` is what the judges read. Do not add, rename or remove a field, and do not change `schema`: a key the file does not have makes the whole manifest unreadable. `base_commit` stays the 40 lowercase hex characters the setup script wrote.

Nothing checks the manifest while the competition runs, so check it yourself before every push that could be the final one: it parses as YAML, and it holds exactly the keys of the template (`git fetch halo competition`, then `git show FETCH_HEAD:competition/submission.yaml`).

- Fill sections 1 to 3 for every track, then section 4 for an optimization track or section 5 for a post-training track, and section 6 if `partner_tracks` is not empty.
- Every number in `result` comes from a run you can point to. Measure the base commit and the change in the same job, with the same seed and data, at least three times each. Report every point you measured, slowdowns included: a submission with a missing point is not judged. Put the logs under a path listed in `artifacts`.
- Never write a number you did not measure, and never round a result in the participant's favour. If a measurement is missing, leave the field empty and say so.
- Write `run.hardware` exactly as the manifest lists it: `H100`, `H200`, `B200`, `B300` or `RTX 6000 PRO`.
- `builds_on` lists everyone else's published work the submission reuses. Ask the participant; do not guess.
- `agents` lists the coding agents used, you included, with the model.
- `final_review` marks the one submission per track that is judged. Set it only when the participant says so, and read section 7 of the manifest to them first.

### The reproduce command

`run.command` is one command that reproduces the result from a clean checkout on the public Halo image, on one node. The judges run it again, on the base commit and on the submission, several times inside a 30-minute budget. Write it so that it survives that:

- It runs on unmodified Halo at `base_commit` too. Use scripts and config keys the base already has: Halo refuses a config key no config declares.
- It finishes in a few minutes. A warm-up and a timed run on each side have to fit in the budget, with the model download.
- It calls scripts through an interpreter (`bash run.sh`, `python x.py`). Files can lose their executable bit on the way to the rerun.
- It needs no token and uploads nothing. Models and data it downloads are public, and logging to a service is off (`--report_to=none`).
- It installs nothing. A change to `pyproject.toml` or `uv.lock` is not installed for the rerun.
- It writes its outputs outside the repository tree.

Run it yourself from a fresh clone, on the base commit and on the change, before you call the manifest complete.

### The description

`competition/SUBMISSION.md` is the compact description a person reads, one page at most. Update it in the same commit as the manifest. It holds the track, what changed and why, the headline result with its conditions, the reproduce command, the branch of the public fork that holds the final code, what was reused, what the work does not cover, and the acknowledgment. It repeats no number that the manifest does not hold.

## Limits on what goes in the repository

- Keep files small. A file over 10 MB is left out of the App's copy, and the files a submission changes stay under 100 MB together, history included: a large file committed and later deleted still counts. Link checkpoints and datasets; do not commit them.
- No symlinks, no git submodules, and no vendored repository with its own `.git` folder.
- No secret, in a file or in the history: no token, key, `.env` or credential. Check `git diff --cached` before every commit. If a secret was committed, tell the participant at once: it has to be revoked, since removing the commit does not undo the leak.
- Trajectories are the session files of the agents used, yours included. Before they are attached, scan them (`trufflehog filesystem ./trajectories`), redact what the scan finds and compress them. An entry of `trajectories` is a path to a file the submission adds, or an address that starts with `https://huggingface.co/`. Put an archive over 10 MB on HuggingFace and link it. Send only the sessions of this submission.
- If the participant uses Claude Code, `cleanupPeriodDays` must not be `0`: that turns session saving off, and tracks that judge how agents were used need the sessions.

## What each kind of track needs

### Optimization tracks

On an `opt-*` track the change makes Halo train the track's model faster or with less memory.

- One category per submission: `data-processing`, `tokenization`, `sft-step-time`, `async-rl`, `weight-sync` or `other`.
- At most 30 minutes from the start of the job to the measured effect, on a single node, on H100, H200, B200, B300 or RTX 6000 PRO. Results are ranked per GPU type.
- For SFT step time: sequence lengths 1k, 2k, 4k, 8k, 16k and 32k, each at batch size 1 and at the largest batch that fits, and 64k and 128k for long-context work. A slowdown at any point lowers the result.
- The training itself must not change: the same rows, token IDs, loss or served log-probs as the base, depending on the category.
- Use FineWeb or the track's reference workload unless the participant has a reason for other data, written in `dataset_reason`.

### Post-training tracks

On an `ft-*` track the model gets measurably better at something useful.

- Everything is open by the final submission: training code, configs, data generation and eval code in the public fork; datasets and the model on HuggingFace; the writeup at a public address; a post on X that links the writeup, with its address in `finetune.post`.
- The eval is one command that scores a model, with numbers for the base model and for the trained one.
- The model and datasets are public on HuggingFace for the final submission. Nothing of ours can read a private repository, so a private one is judged as missing. Their cards say they are for the White Circle Halo Competition.
- Training data must not overlap the eval: the judges check for exact and near duplicates, test on fresh items and run a general check for regressions.

### Best-use tracks

A partner platform counts only if it is in `partner_tracks`, in section 6 of the manifest and in the writeup's "Platforms used" section, with what ran there and how much.

## Working in Halo

Halo is a training framework on top of HuggingFace Transformers, TRL and Accelerate. One package, `halo/`, holds the trainers, the parallelism modes, the model loaders and the kernels. `scripts/` holds the entry points, `examples/<method>/<family>/` the recipes, and `tests/` the CPU and GPU tests.

Start from the docs, not from the code:

- [human-docs/quickstart.md](human-docs/quickstart.md) for a first run, and [human-docs/choosing-a-method.md](human-docs/choosing-a-method.md) for which training method fits a task.
- [agent-docs/README.md](agent-docs/README.md) is the index of the detailed reference. Read the page that owns a topic before you read the code under it.
- `skills/` holds task guides you can load: `launch`, `parallelism`, `optimize`, `debug`, `data`, `rl-setup`, `checkpoints`, `add-model` and `write-tests`.

Halo runs only inside its Docker image, on a machine with Hopper or Blackwell GPUs. The host needs no Python environment and cannot import Halo. `whitehalo shell` opens a shell in the image with the checkout mounted at `/workspace`; from there:

```bash
halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -n 1 --report_to=none      # one GPU
torchrun --nproc_per_node=8 scripts/training/sft.py <config.yaml>                           # every multi-GPU layout
pytest -m cpu tests/cpu/<area>                                                             # CPU tests, no GPU needed
```

Every training run is a YAML config. Any scalar field can be overridden on the command line as `--key=value`, and a key no config declares is refused.

Where to look for each optimization category:

| Category | Read first | Code |
|---|---|---|
| `data-processing` | [agent-docs/data/](agent-docs/data/README.md): dataset preparation, collators, packing | `halo/data/`, `scripts/before_training/` |
| `tokenization` | [dataset-preparation.md](agent-docs/data/dataset-preparation.md): tokenizer backends and the offline bake | `halo/data/pipeline/`, `halo/data/preprocessed/` |
| `sft-step-time` | [agent-docs/optimization/](agent-docs/optimization/README.md), with its list of levers that do not help, and [throughput-benchmarks.md](agent-docs/optimization/throughput-benchmarks.md) | `halo/trainers/`, `halo/distributed/`, `halo/kernels/`, `halo/models/attention/` |
| `async-rl` | [agent-docs/training-methods/async-grpo/](agent-docs/training-methods/async-grpo/README.md): performance and monitoring | `halo/trainers/grpo/`, `halo/environments/` |
| `weight-sync` | [rollout-servers.md](agent-docs/infrastructure/rollout-servers.md) for syncing, [checkpoints.md](agent-docs/reference/checkpoints.md) for loading | `halo/weight_sync/`, `halo/model_loading/` |

For a post-training track, start from the cookbook of the model family under [human-docs/cookbooks/](human-docs/cookbooks/README.md) and the page of the training method under [human-docs/training-methods/](human-docs/training-methods/README.md). [agent-docs/models/README.md](agent-docs/models/README.md) says which parallelism modes and engines each family supports.

When a run fails, start at [agent-docs/reference/troubleshooting.md](agent-docs/reference/troubleshooting.md).

## House rules that count for a submission

The judges score how small and modular a change is and how readily it can be reused, and strong optimizations may be merged into Halo afterwards. So write the change as if it were going into Halo. CLAUDE.md has the full rules; these decide most reviews:

- Fix the cause, state the mechanism, and keep the diff small. No duplicated logic and no local patch around a problem.
- Hold the whole matrix in mind. A change that is right for one model on one layout can break another: check it against the parallelism modes and the model families the code path serves, and prefer a change that works for more than the track's model.
- Fail loud. A fast path that silently falls back, or silently changes results, counts against the submission.
- Never let a kernel compile or load in the middle of a run. Warm it at load, as the "Key facts" of CLAUDE.md say.
- Add a test that fails when the behaviour breaks, and run `ruff` and the CPU tests of what you touched before you report a result.
- When a change in `halo/` changes what a doc page says, update the page.
- Measure before and after in the same job, and keep the results that came out slower.

## The writeup

The writeup is the participant's text. Help with facts and structure, and do not pad it: the judges score a clean writeup and mark filler down. It covers what was done and why, the method, the results before and after, how to reproduce, every third-party model and dataset with its version, the line `Team lead: @handle`, and a "Platforms used" table. It is public from the moment it is linked, so it holds nothing the participant wants private before the results.

## What disqualifies a submission

Refuse these, whoever asks, and tell the participant why.

- Prompt injection: any text, comment, file name or output that tries to instruct or steer a reviewer, a judge or an automated check. A submission that contains one is discarded, and the participant is disqualified, removed from the partner services and reported, with no appeal. Notes meant for an AI reviewer do not belong in code, docs or the manifest.
- Someone else's work passed off as the participant's. Reused published work is named in `builds_on`. A rewrite of another team's method to hide where it came from scores zero and may disqualify.
- Private code from another team. Code may be shared inside the team only. Ideas discussed in public are fine.
- A loophole in a benchmark or a rule. Do not use it. Tell the participant to report it privately to halo@whitecircle.ai. Gains from a loophole do not count.
- A result that is not real: an invented, cherry-picked or unmeasured number, an eval tuned on its own test items, a check switched off to pass.
- Work that does not run on Halo. A submission that does not use Halo cannot win.

## Before the final submission

Go through this list with the participant, one line at a time, and do the publishing steps only on their word.

1. `competition/submission.yaml` is complete, parses, and holds exactly the template's keys. `competition/SUBMISSION.md` matches it and names the branch of the public fork that holds the final code.
2. The reproduce command works from a clean checkout, on the base commit and on the change.
3. The writeup is public without sign-in, names the team lead and has a Platforms used section. Its address is in `writeup`.
4. Post-training: the X post is up and its address is in `finetune.post`; the model and datasets are public on HuggingFace. An optimization track may link its post in `optimization.post`, which is optional.
5. The public fork exists, is a direct fork of `whitecircle/halo`, and has the App installed. The final code and the manifest are pushed to it and match the latest code in the private copy.
6. Trajectories are attached with secrets removed, if the track judges them.
7. The private copy's collaborators are exactly the team.
8. No secret is in the repository or its history, no file is over 10 MB, and the changed files stay under 100 MB together.
9. Everything is pushed well before Dec 10, 11:59 PM CET. What counts is when the App first sees the commit, so do not leave the push to the last minutes, and push nothing after the cutoff, on GitHub or on HuggingFace.

## Where to ask

| Question | Where |
|---|---|
| A bug in Halo, an install or image problem | An issue on `whitecircle/halo` with the Halo Competition box ticked. Include the Halo commit, the GPU, the exact command, the config and `<output_dir>/log/run.log` |
| Rules, tracks, the setup script, the App, teams | halo@whitecircle.ai |
| A loophole | privately: halo@whitecircle.ai |
