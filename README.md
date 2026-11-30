<p align="center">
    <img src="/logo.png" height="100" alt="Halo logo: a white ring on black">
    <h3 align="center">Halo Competition</h3>
</p>

<p align="center">
  Dec 1–10 · $200k in cash prizes · $1.5M in compute and API credits
</p>

<p align="center">
  <a href="https://app.notion.com/p/426c3dbe979081339184c8e3efef870d"><strong>Participant Guide</strong></a> ·
  <a href="https://whitecircle.com/halo/competition/terms.md"><strong>Terms</strong></a> ·
  <a href="https://whitecircle.com/halo/docs"><strong>Halo docs</strong></a> ·
  <a href="https://pypi.org/project/whitehalo/"><strong>PyPI (<code>whitehalo</code>)</strong></a> ·
  <a href="examples/"><strong>Examples</strong></a>
</p>

<br/>

The `competition` branch of [Halo](https://github.com/whitecircle/halo) is the starting point for every Halo Competition participant. It is Halo's `main` plus the `competition/` folder: the setup script, the submission manifest and the description that goes with it. Every branch you work on or submit from has to descend from this branch.

The [Participant Guide](https://app.notion.com/p/426c3dbe979081339184c8e3efef870d) and the [Competition Terms](https://whitecircle.com/halo/competition/terms.md) are the rules. This page is the short version for working in the repository.

## First steps

1. Star [whitecircle/halo](https://github.com/whitecircle/halo).
2. Join the competition Discord with the invite from your acceptance email, and turn on notifications for `#announcements`.
3. Run the setup script below and install the GitHub App on both repositories it creates.
4. Claim your credits and pick your tracks. The guide has a page for each.
5. Sort out your GPUs: Halo runs on Hopper and Blackwell cards, on [Modal](human-docs/modal.md) and [HuggingFace Jobs](human-docs/huggingface-jobs.md) with your credits.
6. Read [How to submit](https://app.notion.com/p/426c3dbe979081f7af37c3387c946dd8) and the Terms before you write code.

## Set up

You need `git`. The script installs the GitHub CLI and signs you in if needed, and it asks before it changes anything:

```bash
curl -fsSL https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh -o setup.sh
bash setup.sh
```

It creates:

- a **public fork** of Halo, `<you>/halo`, which you submit through
- a **private copy**, `<you>/halo-private`, where you work
- a local clone of the private copy on a branch `work` that starts from `competition`, with `base_commit` filled in `competition/submission.yaml`

Then it opens the install page of the `halo-competition` GitHub App with both repositories selected. Install it on both. The script is safe to run again. On a team, the team lead runs it and adds the teammates as collaborators on the private copy.

## Run Halo

Halo needs NVIDIA Hopper (H100, H200) or Blackwell (B200, B300, RTX 6000 PRO) GPUs on an x86_64 Linux machine, so it does not run on a laptop. You write code and configs in your private copy and launch on a GPU machine, your own or one from Modal or HuggingFace Jobs.

Install `whitehalo`, not `halo`: `pip install halo` is an unrelated package. `whitehalo` pulls the Halo image for your GPUs and runs Halo inside it, so nothing is compiled on your machine.

```bash
pip install whitehalo        # Python 3.12 or newer
whitehalo doctor             # checks Docker, the NVIDIA driver (R580 or newer), the GPU type and disk
whitehalo setup              # pulls the image for your GPUs; add --with-vllm for online or environmental GRPO
cp .env.example .env         # in your private copy: add HF_TOKEN, WHITECIRCLE_API_KEY and your other keys
whitehalo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -n 1 -- --report_to=none
```

`whitehalo setup` pulls the release's image, `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` or `:hopper-1.3.0`, and tags it for local use. `whitehalo launch --help` lists the options, `--dry-run` prints the container command, and `whitehalo shell` opens a shell in the container. [whitehalo](human-docs/whitehalo.md) and [Installation](human-docs/installation.md) have the details, and [Quickstart](human-docs/quickstart.md) walks through a first run.

## Tracks

A track ID names the kind of project and the model. The [Prizes](https://app.notion.com/p/426c3dbe979081ed92a7f92aee02db6a) page of the guide lists every track with its partner.

| Kind | Track IDs | What you do |
|---|---|---|
| Optimization | `opt-gpt-oss`, `opt-gemma`, `opt-mistral`, `opt-inkling`, `opt-nemotron`, `opt-hf` | Make Halo train the track's model faster or with less memory. We rerun your measurement from a clean checkout. |
| Post-training | `ft-gpt-oss`, `ft-gemma`, `ft-mistral`, `ft-inkling`, `ft-nemotron`, `ft-hf` | Post-train a model with Halo so it gets measurably better at something useful. Code, data and model are open by your final submission. |

Best-use prizes come on top of either kind: use Modal, Baseten, Nebius Token Factory, OpenRouter, Firecrawl, Lovable or White Circle inside your project and list them in the manifest and in your writeup. A submission that does not use Halo cannot win.

## Work and submit

1. Work in your private copy, on `work` or any branch that descends from `competition`. Commit as you go: the bot logs every branch every 90 minutes, and those logs decide who had a method first.
2. Fill `competition/submission.yaml` and describe the submission in one page in `competition/SUBMISSION.md`. Keep the two in step.
3. Open a pull request in your private copy from your branch into `competition`. The bot answers there. It ignores a draft, and every push to a pull request that is ready for review is a new submission.
4. Before the cutoff, push your final code with the filled manifest to your public fork, publish your writeup, and for a post-training track make your HuggingFace model and datasets public and post on X. The public fork has to match the latest code in your private copy.

The cutoff is **Dec 10, 11:59 PM CET** (10:59 PM UTC). Nothing committed after it counts, on GitHub or on HuggingFace. We rerun and judge Dec 11–17 and announce the winners on Dec 18.

## Rules in short

- Keep your private copy private until results are out, and add only your team as collaborators. A team is one to four accepted participants.
- Nothing bigger than 100 MB in the repository, and no symlink that points outside it. Link checkpoints and datasets.
- No secrets in the repository or its history.
- Credit other people's published work in `builds_on`. You are scored on what you add.
- Share code inside your team only. Discussing ideas in public is fine.
- Found a loophole in a benchmark or a rule? Do not use it. Report it privately to an organizer or to halo@whitecircle.ai.
- Any attempt to prompt-inject or manipulate the reviewer agents disqualifies the participant, with no appeal.
- Public code and a public writeup are conditions for a prize.

## Coding agents

Agents and your own harnesses are welcome. Make your agent read [AGENTS.md](AGENTS.md) first: it checks your setup, asks you to confirm the rules, keeps the manifest and `competition/SUBMISSION.md` true and refuses what would disqualify you. [CLAUDE.md](CLAUDE.md) is the rulebook for working in Halo's code.

Some tracks judge how you worked with agents. Keep your session files: they are your trajectories, and the manifest's `trajectories` field says how to attach them with secrets removed.

## Help

| Question | Where on Discord |
|---|---|
| A bug in Halo, an install or image problem | `#halo` |
| Rules, tracks, the setup script, the GitHub App, the bot, teams | `#support` |
| Claiming credits | `#support-credits` |
| A partner's platform or credits | `#support-<partner>`, for example `#support-modal` |
| Finding teammates | `#team-matchmaking` |

A Halo bug can also go in an [issue](https://github.com/whitecircle/halo/issues/new/choose) on `whitecircle/halo`: tick the Halo Competition box at the top.

## Halo

Halo is an open-source framework built by [White Circle](https://whitecircle.com) for training large language and multimodal models: pre-training, SFT, preference optimization and asynchronous multi-turn RL, on one GPU or across nodes. The full README, with the benchmarks and the design, is on [`main`](https://github.com/whitecircle/halo#readme).

- **2026-12-01 — Halo 1.3.0.** The release this branch starts from, on Transformers 5.24.1 ([release notes](https://github.com/whitecircle/halo/releases/tag/v1.3.0)).

Documentation: [human-docs/](human-docs/README.md) is the guide for people, and [agent-docs/](agent-docs/README.md) is the detailed reference. Recipes are under [examples/](examples/).

## License

Changes to Halo are under the [Halo License](LICENSE). Code that is separate from Halo, such as your training scripts, data pipelines and evals, is under Apache-2.0. A trained model follows the license of its base model. The [Competition Terms](https://whitecircle.com/halo/competition/terms.md) have the details.
