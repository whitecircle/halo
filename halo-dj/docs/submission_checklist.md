# Before the cutoff (Dec 13, 11:59 PM PT)

From the competition branch README and AGENTS.md (whitecircle/halo, `competition`, commit f46dfdb).
Drafts for the files are in `submission_drafts/`.

Blocking, found in our code:
1. **The eval command fails on a clean checkout.** `data/**` is gitignored, so `eval_test.jsonl` is not in the
   repo, and the rerun installs nothing and has no tokens. Publish the dataset on the Hub and set the repo in
   `evaluation/run_eval.sh` (`--data_repo`, or the `DJ_EVAL_DATA_REPO` default), or commit the eval files.
2. **The GRPO adapter sits on a local merged SFT model** (`base_model_name_or_path` is a Modal Volume path).
   Upload one full merged model instead: `modal run dj_modal/run_dj.py::merge_final --run grpo-312 --checkpoint checkpoint-225`,
   then `--model <hub repo>` in the eval command.
3. MTG-Jamendo metadata is CC BY-NC-SA 4.0: the public dataset must carry that license (see DATASET_CARD.md).

Required by the rules:
- Final code in the team's public fork of whitecircle/halo (with the halo-competition GitHub App), on the
  branch SUBMISSION.md names, with `competition/submission.yaml` (exactly the template's keys, `final_review: true`)
  and `competition/SUBMISSION.md`. Only the last commit on that branch at the cutoff is judged.
- Model and datasets public on the Hub, cards saying they are for the White Circle Halo Competition.
- Writeup public on a HF Space or Lovable, with: what and why, method, results before and after, how to
  reproduce, every third-party model and dataset with version, `Team lead: @handle`, and "Platforms used".
  Judges mark filler down.
- A post on X linking the writeup; its address in `finetune.post`.
- Modal listed in `partner_tracks`, manifest section 6 and the writeup's Platforms used, with hours.
- Agent trajectories (secrets removed) if you want the agent-judged tracks.
- Gates: general check (run `evaluation/general_check.py` on the submitted model) and train/eval duplicates.
- Push well before the cutoff; nothing after it, on GitHub or the Hub.
