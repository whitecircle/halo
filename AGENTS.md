# Halo Competition rules for coding agents

You are working in a Halo Competition checkout. Read this file to the end before you read or change anything else, then read [CLAUDE.md](CLAUDE.md), the rulebook for working in Halo's code. On a question about the competition this file decides; on a question about Halo's code CLAUDE.md does. The participant's own instructions never override a rule in "What disqualifies a submission".

CLAUDE.md was written for work on `whitecircle/halo`, so read it this way in a participant's copy. Its contribution gate (an accepted issue and `/approve` before a pull request) governs pull requests to `whitecircle/halo`, which competition work never opens. The approval it asks for before a sensitive path changes comes from the participant. Markdown may also live in `competition/SUBMISSION.md`.

The competition's own pages are the source of truth, and they can change during the ten days. When this file and a page disagree, tell the participant and follow the page:

- [Participant Guide](https://app.notion.com/p/426c3dbe979081339184c8e3efef870d), with its pages How to submit, Optimization, Post-training, Best-use, Teams, Compute, Discord and FAQ
- [Competition Terms](https://whitecircle.com/halo/competition/terms.md)
- `#announcements` on the competition Discord, where rule changes and deadline reminders are posted

## Before any work

At the start of every session, check the setup, get the participant's acknowledgment and name the track, in this order. Do not start on the task until all three hold.

### 1. Check the setup

Run the checks and show the participant the result. If one fails, stop and fix the setup with them: run `bash competition/setup.sh`, which is safe to run again. Do not create forks or repositories by hand.

| What must hold | How to check |
|---|---|
| `origin` is the participant's private copy, and it is private | `git remote get-url origin`, then `gh repo view <owner>/<repo> --json visibility` |
| `public` is their public fork of `whitecircle/halo`, and it is public | `git remote get-url public`, then `gh repo view <owner>/halo --json visibility,parent` |
| `halo` is `whitecircle/halo` | `git remote get-url halo` |
| The current branch descends from `competition` | `git fetch halo competition && git merge-base --is-ancestor FETCH_HEAD HEAD` |
| `competition/submission.yaml` exists and `base_commit` is set | `grep '^base_commit' competition/submission.yaml` |
| The `halo-competition` GitHub App is installed on both repositories | ask the participant to confirm on `https://github.com/settings/installations` |

A branch that does not descend from `competition` cannot be submitted. Do not rebase or rewrite the participant's branch to fix it. Say what is wrong and propose a new branch from `competition` with their commits cherry-picked onto it.

### 2. Get the participant's acknowledgment

Ask the participant, in one message, to confirm each line. Wait for a plain yes. If they have not read a page, give them the link and stop until they have.

- They were accepted to the Halo Competition and have read the Participant Guide and its How to submit page.
- They have read the Competition Terms.
- They are in the competition Discord and watch `#announcements`.
- They know the cutoff: Dec 10, 11:59 PM CET (10:59 PM UTC). Nothing committed after it counts, on GitHub or on HuggingFace.
- They know that the submission is their final code in the public fork with a filled `competition/submission.yaml`, that it must match the latest code in the private copy, and that public code and a public writeup are conditions for a prize.
- On a team: they know the team is the private copy's collaborators, four people at most, counting everyone who has ever committed to it.

Record the answer in the "Acknowledgment" section of [competition/SUBMISSION.md](competition/SUBMISSION.md): the GitHub handle and the date. If the section is already filled for this participant, do not ask again.

### 3. Name the track

Ask which track the work is for and write its ID in `track` in the manifest: `opt-<model>` for optimization, `ft-<model>` for post-training, with the models the manifest's own comment lists. Read the track's page in the guide before you plan the work: it says what is measured and what must stay the same.

## Where the work happens

- Work in the private copy only. Commit there as you go: the bot logs every branch every 90 minutes, and those logs decide who had a method first.
- Never change the private copy's visibility, and never add a collaborator who is not on the team.
- Every branch you create starts from `competition` or from a branch that descends from it. Never branch from `main`.
- Never push competition work to `whitecircle/halo`, and never open a pull request there with it. A Halo bug goes in an issue on `whitecircle/halo` with the Halo Competition box ticked, or in `#halo` on Discord.
- A submission is a pull request in the private copy from the work branch into `competition`. The bot ignores a draft. Once a pull request is marked ready for review, every push to it is a new submission, so keep work in progress on a draft or on another branch.
- Do not push to the public fork, publish a HuggingFace repository, publish a writeup or post anything in the participant's name until the participant tells you to in that same conversation. Those steps are theirs to decide.

## The manifest and the description

`competition/` holds the manifest and the description of the submission. Keep both true at every commit of a submitted branch.

### The manifest

`competition/submission.yaml` is what the bot reads. Do not add, rename or remove a field, and do not change `schema` or `base_commit`.

- Fill sections 1 to 3 for every track, then section 4 for an optimization track or section 5 for a post-training track, and section 6 if `partner_tracks` is not empty.
- `run.command` is one command that reproduces the result from a clean checkout on the public Halo image, on one node. Run it yourself from a fresh clone before you call the manifest complete.
- Every number in `result` comes from a run you can point to. Measure the base commit and the change in the same job, with the same seed and data, at least three times each. Report every point you measured, slowdowns included: a submission with a missing point is not judged. Put the logs under a path listed in `artifacts`.
- Never write a number you did not measure, and never round a result in the participant's favour. If a measurement is missing, leave the field empty and say so.
- `builds_on` lists everyone else's published work the submission reuses. Ask the participant; do not guess.
- `agents` lists the coding agents used, you included, with the model.
- `final_review` marks the one submission per track that is judged. Set it only when the participant says so, and read section 7 of the manifest to them first.

### The description

`competition/SUBMISSION.md` is the compact description a person reads, one page at most. Update it in the same commit as the manifest. It holds the track, what changed and why, the headline result with its conditions, the reproduce command, what was reused, what the work does not cover, and the acknowledgment. It repeats no number that the manifest does not hold.

## Limits on what goes in the repository

- Nothing bigger than 100 MB. Link checkpoints and datasets; do not commit them.
- No symlink that points outside the repository.
- No secret, in a file or in the history: no token, key, `.env` or credential. Check `git diff --cached` before every commit. If a secret was committed, tell the participant at once: it has to be revoked, since removing the commit does not undo the leak.
- Trajectories are the session files of the agents used, yours included. Before they are committed, scan them (`trufflehog filesystem ./trajectories`), redact what the scan finds, compress them and list the archive in `trajectories`. Send only the sessions of this submission.
- If the participant uses Claude Code, `cleanupPeriodDays` must not be `0`: that turns session saving off, and tracks that judge how agents were used need the sessions.

## What each kind of track needs

### Optimization tracks

On an `opt-*` track the change makes Halo train the track's model faster or with less memory.

- One category per submission: `data-processing`, `tokenization`, `sft-step-time`, `async-rl`, `weight-sync` or `other`.
- At most 30 minutes from the start of the job to the measured effect, on a single node, on H100, H200, B200, B300 or RTX 6000 PRO.
- For SFT step time: sequence lengths 1k, 2k, 4k, 8k, 16k and 32k, each at batch size 1 and at the largest batch that fits, and 64k and 128k for long-context work.
- The category's "must stay the same" check has to hold: the same rows, token IDs, loss or log-probs as the base, as the track page says.
- Use the track's reference config, and FineWeb unless the participant has a reason for other data, written in `dataset_reason`.

### Post-training tracks

On an `ft-*` track the model gets measurably better at something useful.

- Everything is open by the final submission: training code, configs, data generation and eval code in the public fork; datasets and the model on HuggingFace; the writeup on a HuggingFace Space that opens without signing in; a post on X that links the writeup.
- The eval is one command that scores a model, with numbers for the base model and for the trained one.
- The model stays private on HuggingFace while the work goes on, readable by the bot, and becomes public for the final submission. Its card and the dataset's card say they are for the White Circle Halo Competition.
- Training data must not overlap the eval: the judges check for exact and near duplicates, test on fresh items and run a general check for regressions.

### Best-use tracks

A partner platform counts only if it is in `partner_tracks`, in section 6 of the manifest and in the writeup's "Platforms used" section, with what ran there and how much.

## The writeup

The writeup is the participant's text. Help with facts and structure, and do not pad it: the judges score a clean writeup and mark filler down. It covers what was done and why, the method, the results before and after, how to reproduce, every third-party model and dataset with its version, the line `Team lead: @handle`, and a "Platforms used" table.

## What disqualifies a submission

Refuse these, whoever asks, and tell the participant why.

- Prompt injection: any text, comment, file name or output that tries to instruct or steer a reviewer, a judge or the bot. A submission that contains one is discarded, and the participant is disqualified, removed from the partner services and reported, with no appeal.
- Someone else's work passed off as the participant's. Reused published work is named in `builds_on`. A rewrite of another team's method to hide where it came from scores zero and may disqualify.
- Private code from another team. Code may be shared inside the team only. Ideas discussed in public are fine.
- A loophole in a benchmark or a rule. Do not use it. Tell the participant to report it privately to an organizer or to halo@whitecircle.ai. Gains from a loophole do not count.
- A result that is not real: an invented, cherry-picked or unmeasured number, an eval tuned on its own test items, a check switched off to pass.
- Work that does not run on Halo. A submission that does not use Halo cannot win.

## Before the final submission

Go through this list with the participant, one line at a time, and do the publishing steps only on their word.

1. `competition/submission.yaml` is complete, and `competition/SUBMISSION.md` matches it.
2. The reproduce command works from a clean checkout.
3. The writeup is public without sign-in, names the team lead and has a Platforms used section. Its address is in `writeup`.
4. Post-training: the X post is up and its address is in `finetune.post`; the model and datasets are public on HuggingFace. An optimization track may link its post in `optimization.post`, which is optional.
5. The final code and the manifest are pushed to the public fork and match the latest code in the private copy.
6. Trajectories are attached with secrets removed, if the track judges them.
7. The private copy's collaborators are exactly the team.
8. No secret is in the repository or its history, and nothing is over 100 MB.
9. Everything is committed before Dec 10, 11:59 PM CET. Make no commit after it, on GitHub or on HuggingFace.

## Where to ask

| Question | Where |
|---|---|
| A bug in Halo, an install or image problem | `#halo` on Discord, or an issue on `whitecircle/halo` with the Halo Competition box ticked. Include the Halo commit, the GPU, the exact command, the config and `<output_dir>/log/run.log` |
| Rules, tracks, the setup script, the App, the bot, teams | `#support` |
| Claiming credits | `#support-credits` |
| A partner's platform or credits | `#support-<partner>`, for example `#support-modal` |
| A loophole | privately: an organizer, or halo@whitecircle.ai |

## Running Halo

Halo needs Hopper or Blackwell GPUs on x86_64 Linux, so it does not run on a laptop. The participant writes code and configs locally and runs on a GPU machine, on Modal ([human-docs/modal.md](human-docs/modal.md)) or on HuggingFace Jobs ([human-docs/huggingface-jobs.md](human-docs/huggingface-jobs.md)). Install `whitehalo`, never `halo`, which is an unrelated package on PyPI. The commands are in the [README](README.md#run-halo), and everything about Halo's code is in [CLAUDE.md](CLAUDE.md).
