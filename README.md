<p align="center">
    <img src="/logo.png" height="100" alt="Halo logo: a white ring on black">
    <h3 align="center">Halo Competition</h3>
</p>

<p align="center">
  Dec 1–13, 2026 · Closed, results announced
</p>

<p align="center">
  <a href="https://whitecircle.com/halo/competition/terms.md"><strong>Terms</strong></a> ·
  <a href="https://whitecircle.com/halo/docs"><strong>Halo docs</strong></a> ·
  <a href="https://pypi.org/project/whitehalo/"><strong>PyPI (<code>whitehalo</code>)</strong></a> ·
  <a href="examples/"><strong>Examples</strong></a>
</p>

<br/>

The Halo Competition is over. We received more than 1,500 high-quality submissions, and [the results are on X](https://x.com/whitecircle/status/2135803666317603012). Thank you to everyone who took part, and to the partners who ran tracks with us and gave the compute and credits.

No new submission is accepted. New work on Halo starts from [`main`](https://github.com/whitecircle/halo), not from this branch.

## If you took part

- The results are out, so the rules no longer ask you to keep your private copy private or the `halo-competition` GitHub App installed.
- If you want your change in Halo itself, open a [Feature request issue](https://github.com/whitecircle/halo/issues/new/choose) that links your public fork and your measurements. A maintainer has to approve it there before you open a pull request ([CONTRIBUTING.md](https://github.com/whitecircle/halo/blob/main/CONTRIBUTING.md)).
- A bug you found in Halo goes in an [issue](https://github.com/whitecircle/halo/issues/new/choose) as well. Questions about results or prizes go to halo@whitecircle.ai, and section 8 of the [Competition Terms](https://whitecircle.com/halo/competition/terms.md) covers prizes.

## About this branch

This branch stays up as the record of what participants built on, so that a submission can still be read and reproduced. The rest of this page is the participants' guide as it stood at the cutoff, and its instructions for setting up and submitting no longer apply.

The `competition` branch of [Halo](https://github.com/whitecircle/halo) is where every Halo Competition participant started. It is Halo 1.3.1 plus the `competition/` folder: the setup script, the submission manifest, a one-page description of your submission and `relaxed_repeats.py`, which measures a few rows with long launches at 2 repeats per side and previews any row at 1 or 2.

The [Competition Terms](https://whitecircle.com/halo/competition/terms.md) are the rules that bind.

## Dates

| When | What |
|---|---|
| Dec 1 | The competition opened |
| Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC) | Cutoff for the final code in the public fork |
| Dec 14–20 | Submissions rerun and judged |
| Dec 21 | Date set for announcing the winners |

## Changes since Dec 1

The branch gained commits while the competition ran. Each line names a change to what participants did, with the time of its commit in UTC:

- Dec 1, 10:02: the reference benchmarks landed, with [Measuring an optimization](#measuring-an-optimization).
- Dec 1, 12:29: the reference benchmarks are optional. The judges use them, and a change no row shows is measured with a benchmark of your own, described in sections 2 and 3 of the manifest.
- Dec 1, 14:06: the App copies up to 50 branches of a repository, not 20, and the public fork no longer has a Dec 8 date. It has to exist, with the App on it, before the cutoff.
- Dec 1, 14:27: four fixes to the reference benchmarks landed. To measure with them, merge the branch's tip and move `base_commit` to it, as [Measuring an optimization](#measuring-an-optimization) says.
- Dec 1, 14:38: the writeup goes on your HuggingFace Space or on Lovable.
- Dec 1, 18:35: the setup script checks the GitHub CLI's sign-in for the `workflow` scope and asks to add it before it creates anything, since GitHub refuses to push Halo's workflow files without it. If your setup stopped at step 3 with a push refused for that scope, download the script again and run it in the same folder with the same options, and it reuses what the first run made.
- Dec 2, 06:27: Halo trains Meta's models. Muse Glimmer 30B trains under FSDP2, TP2, CP2 and PP, with recipes for SFT, DPO, KTO, SMPO, reward, classification and GRPO, and takes image rows. Muse Spark Open trains LoRA on its text attention at EP8 on one 8× B300 node, for SFT and offline GRPO. Their pages: [Muse Glimmer](agent-docs/models/muse-glimmer.md), [Muse Spark](agent-docs/models/muse-spark.md). On Inkling and Inkling 2, a model message's thinking and tool calls now train with its answer ([Collators](agent-docs/data/collators.md#eos-pad-and-the-response-template)). To build on these, merge the branch's tip and move `base_commit` to it.
- Dec 2, 07:57: a fix for `Triton >= 3.4.0 and < 3.7.1 on Hopper GPUs produces incorrect results for gated chunk_bwd_dqkwg`, which stopped Qwen3.5, Qwen3.6, Qwen3-Next, Qwen3.8-Flash-Next and Ring-mini-linear-2.0 at the first backward on H100 and H200. Halo now runs that one kernel in PyTorch there ([Qwen3.5](agent-docs/models/qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)). Merge the branch's tip to get it; the image stays as it is.
- Dec 2, 08:37: the reference benchmarks check more. The clocks of the CPU rows now include loading the tokenizer and the sample, each launch gets its own data root and its own copy of the sample, and a head fails when its measured launches run over four times faster than its warm-up or use more CPU time than the row's pinned CPUs allow. Any file under the kit's directory counts as the kit. The loss checks no longer fail identical code at 1,024 tokens: on the rows where it was measured, identical code now fails them in under 1 run in 100. Muse Glimmer 30B and Muse Spark Open have rows, listed under [Measuring an optimization](#measuring-an-optimization). To measure with them, merge the branch's tip and move `base_commit` to it.
- Dec 2, 09:19: the setup script works on a clone that has no local `main`, such as one made with `git clone -b competition`, and it stops before changing anything on a partial or shallow clone, printing the commands that make it a full one. If your setup stopped at step 3 with `src refspec main does not match any` or `could not fetch` an object `from promisor remote`, download the script again and run it in the same folder with the same options.
- Dec 2, 13:55: the reference benchmarks check more. Each side runs its own copy of the kit, and a head gets no credit for work moved out of the measured clock into its imports or its config parse, or for files written into the interpreter's directories. On the CPU rows a launch may leave no process running, and a process it double-forks away still counts toward its CPU seconds. A training row's result block also prints what each optimizer step ran over and the step-1 gradient norm, which no check judges. To measure with them, merge the branch's tip and move `base_commit` to it.
- Dec 2, 14:02: Muse Spark Open also trains from its 4-bit NVFP4 release, which fits four B300s at EP4. With `frozen_quantized_experts: true` the run keeps the packed experts frozen and trains LoRA on the text attention; the recipe is `examples/sft/muse_spark/muse-spark-open-nvfp4-ep4-lora.yaml`, and [Muse Spark](agent-docs/models/muse-spark.md#nvfp4-release) has the measured numbers. A lazy load whose plan is larger than a GPU's memory now stops before it loads any weight. To build on these, merge the branch's tip and move `base_commit` to it.
- Dec 3, 05:02: a few rows with long launches, named under [Measuring an optimization](#measuring-an-optimization), may be measured at 2 repeats per side instead of 3, with `competition/relaxed_repeats.py`. It runs your checkout's own kit with its minimum set to 2, and no kit file changed, so you need neither a merge nor a new `base_commit` for it, and a result you measured at 3 stays valid. That section shows how to save the script outside your checkout. If you merge the branch's tip anyway, move `base_commit` to it and measure again, as after any merge.
- Dec 3, 19:56: the branch holds what `main` gained since Dec 2. None of it changes a file the reference benchmarks hash, so a result you measured stays valid and you do not have to merge. In offline GRPO and preference training, a dataset whose messages do not all carry the same keys, such as `thinking` on some turns only, is now rendered to strings. Before, an offline GRPO run stopped at tokenization with `TypeError: TextEncodeInput`, or, where no rendered prompt held a digit, tokenized each character on its own with no error ([Dataset maps](agent-docs/data/dataset-formats.md#dataset-maps)). `numeric_match` reads `1e+3` as one number. Where the answer is an integer of magnitude 50 or more (50% for a percent), a value exactly halfway between two integers matches the upper one only; below that it matches neither, as before. Smaller fixes cover ReAct, `RolloutManager.start`, the Inkling 2 environmental recipes and the eval scripts, and `use_peft` beside `init_from_scratch` is refused before the model loads. To get them, merge the branch's tip, move `base_commit` to it and measure again. The merge changes three workflow files, so pushing it to your copy needs the GitHub CLI's `workflow` scope. `uv.lock` now names `whitecircle` 0.2.0, and `scripts/before_training/create_whitecircle_policies.py` does not run on it yet, so keep the 0.1.0 the image holds.
- Dec 3, 22:53: the White Circle scorer and policy tool changes from `main` are in ([White Circle](agent-docs/training-methods/grpo/rewards/whitecircle.md)). The scorer paces Events per process against your project's per-second limit and sends a rate-limited completion again, up to `max_retries` times. Environment actors still pace each on their own, so on a promo project set `rollout_actor_budget` low and `max_retries: 8` ([#359](https://github.com/whitecircle/halo/issues/359)). A term now needs a policy verdict on every assistant message and tool call of the completion. Under `view: full`, a run whose policies leave tool arguments unchecked stops at the launch probe: run `halo run create-whitecircle-policies` again, which updates your policies in place and keeps their ids, or set `allow_unjudged: ["tool"]`. The tool no longer leaves `halo-grpo` on deleted policies when a write fails, and it runs on `whitecircle` 0.2.0, so the note above about keeping 0.1.0 no longer applies. None of this changes a file the reference benchmarks hash.
- Dec 4, 03:18: five fixes are in ahead of their pull requests on `main`, with the one change `main` gained since Dec 3. None of it changes a file the reference benchmarks hash, so a result you measured stays valid and you do not have to merge. A VLM row's string content now reaches the chat template as a string. Before, a template that writes content as a string, as Ministral 3's does for a tool reply, trained on the text of a parts list such as `[{'type': 'text', 'text': '42'}]` ([#355](https://github.com/whitecircle/halo/issues/355)). The ReAct parser reads no label inside a string argument of a call, so a code line such as `answer: int = 4` is not taken as the Final Answer ([#337](https://github.com/whitecircle/halo/issues/337)). An environment whose constructor raises a timeout of its own now fails the pool start with that error, where the start said `Ray could not place them all` ([#365](https://github.com/whitecircle/halo/issues/365)). A dataset load that fails on one rank prints the error that names the problem, such as the `TypeError` naming an extra key, with the joined failure ([#349](https://github.com/whitecircle/halo/issues/349)). Adapters over weights drawn with `init_from_scratch` are refused at trainer construction and at save, on a direct call to the loader too, since their config would name a base no file holds ([#288](https://github.com/whitecircle/halo/issues/288)). The eval scripts take `--seed`, which gives every request a seed derived from its row, sample and position ([Evaluation](agent-docs/training-methods/async-grpo/evaluation.md)). The docs now cover serving a LoRA adapter on vLLM ([Checkpoints](human-docs/checkpoints.md#a-lora-adapter-on-vllm)), [training rows on a chat server](agent-docs/data/dataset-formats.md#training-rows-on-a-chat-server) and [serving with vLLM on Modal](human-docs/modal.md#serving-with-vllm). To get any of it, merge the branch's tip, move `base_commit` to it and measure again.
- Dec 4, 06:17: four more fixes are in ahead of their pull requests on `main`. None of it changes a file the reference benchmarks hash, so a result you measured stays valid and you do not have to merge. Online GRPO takes a dataset whose prompt messages do not all carry the same keys, such as `thinking` on some turns only. Before, its dataset map stopped with `The features can't be aligned` at two workers, or with `Couldn't cast array` where a key first showed past a worker's first 1,000 rows, and at one worker a message without the key read back with `thinking: None` ([#347](https://github.com/whitecircle/halo/issues/347)). A `dataset:` list keeps `prompt` when the messages of one file all carry the same keys and those of another do not. Before, preference training dropped the column with a warning and then stopped with `Preference row has no 'prompt'`, and offline GRPO refused the list as a type mismatch ([#348](https://github.com/whitecircle/halo/issues/348)). Environment GRPO with `prompt_field` set to another column than `prompt`, and the preference generation map over rows with no `prompt` column, failed the same way at two workers and now keep each message's own keys ([#369](https://github.com/whitecircle/halo/issues/369)). Online and environment GRPO drop a row over `max_prompt_length` whose prompt holds a `thinking` part, where the run stopped with `Only text content can be blanked` ([#386](https://github.com/whitecircle/halo/issues/386)). The typing rules are under [Dataset maps](agent-docs/data/dataset-formats.md#dataset-maps).
- Dec 4, 14:41: one fix from `main` is in. It changes no file the reference benchmarks hash, so a result you measured stays valid and you do not have to merge. On a model that ties `lm_head` to `embed_tokens`, a LoRA run with native expert LoRA that trains its own copy of either one through `lora_modules_to_save` now stops when the trainer is built, unless `merge_expert_lora_on_save: true` is set. Before, the run trained and saved an adapter that no tool could export, since the streaming merge keeps the base model's tie ([PEFT](agent-docs/optimization/peft.md)). The Meta row of the track table now says that Muse support is on this branch and not in the 1.3.0 image's own Halo.
- Dec 4, 15:00: one more fix is in ahead of its pull request on `main`. It changes no file the reference benchmarks hash, so a result you measured stays valid and you do not have to merge. An image dataset whose conversation column loads as JSON text, as a JSONL file does when its image and text parts differ in keys, now trains as an image run whichever row comes first. Before, a text row first sent the run down the text path, and it stopped at its first image row with an error asking for a multimodal checkpoint ([Dataset Formats](agent-docs/data/dataset-formats.md)).
- Dec 4, 19:21: four more fixes are in ahead of their pull requests on `main`. None changes a file the reference benchmarks hash, so a result you measured stays valid and you do not have to merge. Self-distillation on LFM2-VL now reuses the student's image features under LoRA where the replay is exact; before, the teacher pass encoded the images again every step ([Self-Distillation](agent-docs/training-methods/distillation/self-distillation.md)). An adapter save no longer raises `KeyError` when PEFT's `ensure_weight_tying` gives a tied embedding pair one copy ([PEFT](agent-docs/optimization/peft.md)). With `lowp_precision` set and a fused torch optimizer, which `bf16_optimizer: false` selects under the default `optim`, the expert forward no longer keeps the step-1 quantized weights ([Low-Precision MoE Kernels](agent-docs/optimization/low-precision-moe-kernels.md)). The `--timed` row of `tests/gpu/trainers/grpo/test_env_length_ordered_rows.py` no longer fails on a host with busy CPUs.
- Dec 4, 22:22: the fixes for two more bugs are in ahead of their pull request on `main`. Neither changes a file the reference benchmarks hash, so a result you measured stays valid and you do not have to merge. Reward modeling, KTO and DPO on chosen/rejected message pairs whose messages differ in keys no longer fail at two dataset workers, and DPO on image pairs with no prompt column no longer fails at the first batch ([Dataset Formats](agent-docs/data/dataset-formats.md)). A KTO text run now refuses a content part that is not text before the model loads, where it used to pass the part to the chat template.
- Dec 4, 23:22: `competition/relaxed_repeats.py preview` runs any row at 1 or 2 repeats per side, to try a change quickly. A preview is never a result for the manifest: its result lists the preview as a failed check, so `compare.py report` prints no result block for it. No kit file changed, so a result you measured stays valid and you do not have to merge. A copy of the script saved before this line has no preview: [Measuring an optimization](#measuring-an-optimization) shows how to fetch the branch's copy and run it from outside your checkout, and what a preview at 1 repeat leaves out.
- Dec 5, 00:23: one more fix is in ahead of its pull request on `main`. It changes no file the reference benchmarks hash, so a result you measured stays valid and you do not have to merge. The image maps of SFT, distillation, SMPO and reward training store each image as its source file ([#395](https://github.com/whitecircle/halo/issues/395)). Before, a JPEG or WebP was compressed a second time before the collator read it. An image with an orientation tag now reads upright in every input form, where only an `Image` column turned it before. A PIL image you build in memory is taken as it is ([Dataset Formats](agent-docs/data/dataset-formats.md#sft-vlm)). After the merge, every image dataset maps once more into a new cache file.
- Dec 5, 05:03: two more fixes are in ahead of their pull requests on `main`. Neither changes a file the reference benchmarks hash, so a result you measured stays valid and you do not have to merge. A Gemma 4 with an audio tower (E2B, E4B) loads: the tower takes eager attention alone, so it now builds on eager while the rest of the model keeps the run's attention ([#411](https://github.com/whitecircle/halo/issues/411)). We checked this on a tiny model; the real E2B and E4B weights have not run here. On a GPU with 99 KiB of shared memory per block (compute capability 12.x, such as an RTX PRO 6000), Gemma 4's sliding layers take FlexAttention tiles sized for it, where the first step failed in the kernel launch ([#412](https://github.com/whitecircle/halo/issues/412)). B200 and B300 keep the tiles they had.
- Dec 5, 23:06: a preview at 1 repeat per side now ends with a `[preview] raw gain` line, the geometric mean of the per-point ratios, where it printed no overall number. It is still never a result: one launch a side has no noise margin, `compare.py report` prints no result block, and the judged minimum stays 3 repeats (2 for the four rows listed below). No kit file changed, so a result you measured stays valid and you do not have to merge. Also: the reporter of [#411](https://github.com/whitecircle/halo/issues/411) and [#412](https://github.com/whitecircle/halo/issues/412) ran both fixes from the Dec 5 line above on real hardware. Gemma 4 E2B with its audio tower loads and trains on an H200, and on an RTX PRO 6000 a 20-step run on the new tiles took 179 s against 633 s with `HALO_FLEX_SLIDING=0`, at the same loss.
- Dec 6, 02:58: seven more fixes are in ahead of their pull request on `main` ([#434](https://github.com/whitecircle/halo/pull/434)). None changes a file the reference benchmarks hash, so a result you measured stays valid and you do not have to merge. `score.py` and `rejection_sample.py` stop at a failed output write, where `score.py` went on and exited 0, and both resume over an output file with a torn last line or no content ([#424](https://github.com/whitecircle/halo/issues/424), [#425](https://github.com/whitecircle/halo/issues/425)). A veto judge's quote of a whole `key: value` argument line counts as evidence, and a completion with no visible answer reaches the judge as the no-answer note ([#422](https://github.com/whitecircle/halo/issues/422), [#427](https://github.com/whitecircle/halo/issues/427)). `merge_models.py` refuses a `--tokenizer_source` with no `config.json` before it writes anything ([#426](https://github.com/whitecircle/halo/issues/426)). The disk check before a checkpoint bills an expert-LoRA save under expert parallelism at the size of the gathered file ([#423](https://github.com/whitecircle/halo/issues/423)). `convert_to_bf16.py` on a full checkpoint warns when a `bias_update_transient` bias is left out of the export ([#428](https://github.com/whitecircle/halo/issues/428)).
- Dec 6, 04:02: the branch holds what `main` gained since Dec 4. It changes no file the reference benchmarks hash, so a result you measured stays valid and you do not have to merge. Offline GRPO trains on image groups on a multimodal checkpoint, and its map stores each image as its source file ([Offline GRPO](agent-docs/training-methods/grpo/offline.md#images)). DPO takes `use_chunked_dpo_logprobs`, which scores a pair from hidden states without the full-vocabulary logits ([DPO](agent-docs/training-methods/preference/dpo.md#bounded-head-scoring)), and teacher distillation takes `distill_loss: uld` for a teacher with another tokenizer ([Teacher Distillation](agent-docs/training-methods/distillation/teacher-distillation.md#cross-tokenizer)). The default pipeline split now gives stage 0 no more layers than a middle stage, so Qwen3-8B at `pp4` splits `[9, 10, 10, 7]` where it split `[10, 10, 9, 7]`. A PP checkpoint saved at `pipeline_parallel_size` 3 or more may hold the old split; resuming it stops with the `pipeline_split` to pass ([Pipeline Parallelism](agent-docs/parallelism/pipeline-parallelism.md#checkpoints-and-resume)). With the White Circle reward, the ranks and environment actors of one Ray run share one Event pacer per region and API key, where the Dec 3, 22:53 line had each actor pace on its own ([White Circle](agent-docs/training-methods/grpo/rewards/whitecircle.md#failures)), and `create_whitecircle_policies.py` refuses an unknown key in a policy spec before it writes anything. Inkling 2's vLLM server moves to the build `halo:vllm-0.34.0rc1.dev1133`. An Inkling 2 online or environment GRPO run stops at its startup check against the Inkling 2 server image of release 1.3.0, which is the one `whitehalo setup --with-vllm-inkling2` pulls, so pull and tag the new image with the two commands under [Run Halo](#run-halo). To get any of this, merge the branch's tip, move `base_commit` to it and measure again.
- Dec 6, 05:19: a note on the Dec 2, 07:57 fix for Hopper GPUs. At 11:22 that day the PyTorch kernel began to run with autocast off, since under bf16 autocast it returned `dq` and `dk` in the wrong precision. If you merged the branch's tip between 07:57 and 11:22 on Dec 2 and train Qwen3.5, Qwen3.6, Qwen3-Next, Qwen3.8-Flash-Next or Ring-mini-linear-2.0 on H100 or H200, merge the tip again and move `base_commit` to it. This commit also corrects four earlier lines: two carried a time a few minutes off their commit, the Dec 5, 05:03 line said no 99 KiB card had run the new tiles when the reporter's run was already posted, and the Dec 5, 23:06 line gave a whole-run time as the sliding layers' speedup.
- Dec 6, 05:36: two follow-ups to the Dec 6, 02:58 fixes, from the same pull request. `rejection_sample.py` now stops at a failed output write also when the reward model is slower than generation; before, it scored every queued hypothesis first. The error for a `router_balancing_biases.pt` that does not load gives the cause in one line. No kit file changed, so a result you measured stays valid and you do not have to merge.
- Dec 6, 19:28: three changes. One kit file changed: the kit's CPU pin no longer stops a run when a thread exits before it is pinned (`scripts/benchmarks/reference/preparation.py`). The kit now differs from the branch's earlier tips, so if you merge the tip, move `base_commit` to it and measure again, as after every merge. You do not have to merge, and a result you measured stays valid if you do not. Gemma 4: the shipped 26B-A4B SFT, DPO, SMPO, self-distillation and offline GRPO recipes now pin `jinja-templates/gemma4/gemma4-chat.jinja`, the template for 26B-A4B and 31B, which opens every non-thinking model turn with the closed thought channel the served model answers after ([#433](https://github.com/whitecircle/halo/issues/433), [Gemma 4](agent-docs/models/gemma4.md#training-chat-template)). With those recipes your training text changes by four tokens per non-thinking model turn, a dataset you preprocessed under the stock template has to be preprocessed again, and a run resumed from an older checkpoint trains on the new text from that step. To keep the stock template, remove the `chat_template` and `force_chat_template` lines from your copy of the recipe. The reference benchmarks' Gemma 4 rows stay on the stock template, so their losses do not move; the rows that render their data at launch, and the SFT rows' data build, log one warning that names the template. Environment GRPO: a program that nests directories past the path-length limit no longer breaks the session's later turns, a reset writes back an input passed as `./data.txt` or one under a directory the program made unreadable, the Qwen3.8 effort template renders `reasoning_effort: high` as the hub template's `xhigh`, where it raised, and a Qwen3.8-27B code-contests recipe is new ([Sandbox](agent-docs/training-methods/async-grpo/environments/sandbox.md)).
- Dec 6, 20:14: the cutoff is Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC). We rerun and judge every submission Dec 14–20 and announce the winners on Dec 21. This file, AGENTS.md, the setup script's closing message and the manifest's comment say the same.
- Dec 7, 15:47: the lines dated Dec 6, 04:02 to 19:28 above arrived with this push, after the 20:14 line. Read them if you last looked at this list before now.
- Dec 7, 20:49: fixes for the eight bugs reported in #436 to #443 are in, ahead of `main`. None changes a file the reference benchmarks hash, so a result you measured stays valid and you do not have to merge. `s3.py download` stops on a key with no file under it, and with `--overwrite` it removes your local folder only after it has listed the source and checked that it fits. Before, it removed the folder first, so a download that then failed its checks left you without it ([#436](https://github.com/whitecircle/halo/issues/436)). `whitehalo` passes over a Docker socket file that refuses the connection, so it finds a live rootless Docker, Docker Desktop or Podman socket ([#437](https://github.com/whitecircle/halo/issues/437)). A relative path in a request to `HaloClient(cwd=...)` starts from that directory, and a relative `--mount` host path is bound as a directory, where `--mount ./data:/data` became a Docker named volume `data` ([#443](https://github.com/whitecircle/halo/issues/443)). The `whitehalo` 1.3.0 on PyPI has neither fix: run `pip install ./packages/whitehalo` from the root of your checkout, which installs the same version and pulls the same images. `reattach_vision_tower.py` refuses an export that lacks a text-tower or head weight it replaces. Before, the artifact loaded that weight random-initialized ([#438](https://github.com/whitecircle/halo/issues/438)). With a pinned `flash_attention_4`, teacher distillation now checks the teacher, and self-distillation a separate reference model, before any weights load. Before, a softcapped model such as Gemma 2 27B loaded and then stopped in its first padded forward ([#439](https://github.com/whitecircle/halo/issues/439)). The `exam_qa` letter grading reads `Answer: B` where the letter ends its line, `**Answer:** B` too, and a boxed letter such as `\boxed{B}`, and only `the answer is C` outranks them. Before, a correct reply that named its letter only that way scored 0, and a reply with `(C)` earlier and `Answer: B` at its end was graded as C. So `exam_qa` rewards in training and `eval_env.py` scores change for such replies: score a base model and your trained model on the same commit ([#440](https://github.com/whitecircle/halo/issues/440)). A timed-out program in the in-process `python` tool or `calculate` now stops at its next loop iteration or function call. Before, it kept running in the background. A builtin call already running finishes first, and the checks make loops and calls in the tool run slower, up to about three times as long ([#441](https://github.com/whitecircle/halo/issues/441), [Sandbox](agent-docs/training-methods/async-grpo/environments/sandbox.md)). A resumed `openai_batched_generation.py` run replays a stored reply with no content, such as a reasoning reply cut at `max_tokens`, instead of sending it again ([#442](https://github.com/whitecircle/halo/issues/442)). The Docker and installation pages name Inkling 2's published server tag, where they told you to build the image. If you merge and a benchmark of your own runs `exam_qa` or the in-process tool, move `base_commit` to the tip and measure again.
- Dec 9, 00:22: the branch is on Halo 1.3.1 and transformers 5.26.0, and its code does not import in the 1.3.0 images. To build on it, run `pip install whitehalo==1.3.1` and `whitehalo setup`, which pulls `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` or `:hopper-1.3.1` (add `--with-vllm` or `--with-vllm-inkling2` for a rollout server), then merge the tip, move `base_commit` to it and measure your base and head again with a new `--out`, because a `base_commit` from before the merge does not run in the 1.3.1 image and a result directory from the 1.3.0 image refuses the rerun. If you do not merge, keep `whitehalo==1.3.0` and the `-1.3.0` images. We rerun each submission in the image of the release its `base_commit` is on, so a result you measured stays valid; no file the reference benchmarks hash changed.

## Set up

You need `git`. The script installs the GitHub CLI if it is missing, signs you in, and asks before it creates anything:

```bash
curl -fsSL https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh -o setup.sh
bash setup.sh
```

It gives you:

- a **private copy**, `<you>/halo-private`, where you work. Only you, your teammates and the competition's GitHub App can see it;
- a local clone of it on a branch `work` that starts from `competition`. The script writes `base_commit` into `competition/submission.yaml` and does not commit it: commit it with your first change;
- a **public fork**, `<you>/halo`, which is how you hand in your final code. You can skip it at first and run the script again later. You need it, with the GitHub App on it, for the final submission.

Then the script opens the install page of the `halo-competition` GitHub App. Keep "Only select repositories" and tick only your private copy and, if you created it, your public fork. The App is how your work is recorded, so leave it installed until the results are out.

The script is safe to run again. On a team, only the team lead runs it. The lead commits the filled `base_commit`, pushes `work` and adds the teammates as collaborators on the private copy. Once `work` is pushed, each teammate clones that branch with `git clone -b work https://github.com/<lead>/halo-private` and adds Halo as a remote with `git remote add halo https://github.com/whitecircle/halo.git`, without running the script. A plain clone lands on `main`, which has no `competition/` folder. Everyone who commits to the private copy after `base_commit` counts as a member of the team.

## Run Halo

Halo needs NVIDIA Hopper (H100, H200) or Blackwell (B200, B300, RTX PRO 6000) GPUs on an x86_64 Linux machine, so it does not run on a laptop. On an RTX PRO 6000 (`RTX 6000 PRO` in the manifest), add `--attn_implementation=sdpa` after the `--` of a launch: the auto-selected FlashAttention-4 does not run on it. Expert parallelism does not run there either, because DeepEP needs NVLink between the GPUs. Only layouts without it, such as one GPU or plain FSDP2, can run on the card, and none has been validated there ([Supported matrix](human-docs/supported-matrix.md)).

You write code and configs in your private copy and launch on a GPU machine: your own, or one from [Modal](human-docs/modal.md) or [HuggingFace Jobs](human-docs/huggingface-jobs.md). The jobs on those two pages run Halo 1.3.1 from the image, not your checkout, so changes you make to Halo's code do not reach them.

Install `whitehalo`, not `halo`: `pip install halo` is an unrelated package. `whitehalo` pulls the Halo image for your GPUs and runs Halo inside it, so nothing is compiled on your machine.

```bash
pip install whitehalo==1.3.1 # Python 3.12 or newer
whitehalo doctor             # checks Docker, the NVIDIA driver (R580 or newer), the GPU type and disk
whitehalo setup              # pulls the image for your GPUs; add --with-vllm for online or environmental GRPO
cp .env.example .env         # in your private copy: add HF_TOKEN, WHITECIRCLE_API_KEY and your other keys
whitehalo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -n 1 -- --report_to=none
```

`whitehalo setup` pulls the image of its own version and tags it for local use. Pin `whitehalo` to 1.3.1, the release this branch is on, which pulls `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` or `:hopper-1.3.1`; another `whitehalo` would pull another image, and this branch's Halo does not import in the 1.3.0 images. A checkout from before the 1.3.1 merge keeps `whitehalo==1.3.0`, which pulls the `-1.3.0` images. Run `whitehalo launch` from the root of your private copy: there it mounts your checkout at `/workspace`, and anywhere else it runs the image's own Halo without your changes. `whitehalo launch --help` lists the options, `--dry-run` prints the container command, and `whitehalo shell` opens a shell in the container. [whitehalo](human-docs/whitehalo.md) and [Installation](human-docs/installation.md) have the details, and [Quickstart](human-docs/quickstart.md) walks through a first run.

Inkling 2's rollout server is its own vLLM build. `whitehalo setup --with-vllm-inkling2` pulls it, or pull and tag it yourself:

```bash
docker pull public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133-1.3.1
docker tag public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133-1.3.1 halo:vllm-0.34.0rc1.dev1133
```

## Tracks

A project is one of two kinds, and its track ID names the kind and the model.

| Track IDs | Partner | Model |
|---|---|---|
| `opt-gpt-oss`, `ft-gpt-oss` | OpenAI | gpt-oss |
| `opt-gemma`, `ft-gemma` | Google DeepMind | Gemma |
| `opt-mistral`, `ft-mistral` | Mistral | Mistral |
| `opt-inkling`, `ft-inkling` | Thinking Machines | Inkling |
| `opt-meta`, `ft-meta` | Meta | Muse Glimmer or Muse Spark; Spark trains LoRA at EP8 on one 8× B300 node, for SFT and offline GRPO ([Muse Glimmer](agent-docs/models/muse-glimmer.md), [Muse Spark](agent-docs/models/muse-spark.md)). Launch from your checkout (`whitehalo launch` from its root, or mount it at `/workspace`) |
| `opt-nemotron`, `ft-nemotron` | NVIDIA | Nemotron |
| `opt-hf`, `ft-hf` | HuggingFace | `opt-hf`: the parts of Halo built on Hugging Face libraries; `ft-hf`: any other model on the Hub |

- **Optimization (`opt-*`):** make Halo train the track's model faster or with less memory, without changing what it trains. You measure your change against the Halo commit you started from (`base_commit` in the manifest), and we rerun your measurement from a clean checkout. The reference benchmarks in `scripts/benchmarks/reference/` are the tool the judges use for that ([Measuring an optimization](#measuring-an-optimization)); you can use them or bring a benchmark of your own. Submissions are ranked within one category and one GPU type, and the judges also score how small and modular the change is.
- **Post-training (`ft-*`):** post-train a model with Halo so it gets measurably better at something useful. Your code, data and model have to be public by the final submission. Your training data must not overlap your eval: the judges check for duplicates and test on fresh items.

A model that Halo supports and no partner track names still takes part, in the HuggingFace track. It is compared with other submissions on the same model and the same GPU type when there are other results on that model. Halo's [compatibility matrix](agent-docs/models/README.md#compatibility-matrix) lists the supported families.

A project of either kind can also win a best-use prize from a partner. If your project uses Modal, Baseten, Nebius Token Factory, OpenRouter, Firecrawl, Lovable or White Circle, list them in `partner_tracks` in the manifest (`modal`, `baseten`, `nebius`, `openrouter`, `firecrawl`, `lovable`, `white-circle`) and in the "Platforms used" section of your writeup, with what ran there and how much. A submission that does not use Halo cannot win.

## Measuring an optimization

The reference benchmarks in `scripts/benchmarks/reference/` measure an optimization on fixed workloads called rows. `compare.py run` launches your `base_commit` and your checkout in turn on one node. It judges the speedup at each point against that point's noise and checks that both sides train the same rows to the same losses. [Reference benchmarks](agent-docs/optimization/reference-benchmarks.md) explains how a row is measured and judged, and what a run costs. The kit is optional. The judges use it to rerun and compare submissions, so a row of your track is the shortest way to a result they can check. A change the rows cannot show is measured with a benchmark of your own: commit its code and configs, and describe it in sections 2 and 3 of the manifest.

Pick a row of your track. `compare.py list` prints every row, and each row ID starts with its model:

| Track | Rows |
|---|---|
| `opt-gpt-oss` | `gpt-oss-20b-*` |
| `opt-gemma` | `gemma4-26b-a4b-*` |
| `opt-mistral` | `mistral-small-4-*` |
| `opt-nemotron` | `nemotron-3.5-lightning-*` |
| `opt-inkling` | `inkling2-*` |
| `opt-meta` | `muse-glimmer-30b-*` and `muse-spark-open-*` |
| `opt-hf` | `qwen3-*` and `qwen3.5-*` |

A change on a model with no row is measured with a command of your own, as sections 2 and 3 of the manifest describe. So is a change in one of these, which no row measures:

- weight loading, on any model, Muse Spark Open's included;
- async RL or weight sync on Gemma 4, Inkling 2 or the HuggingFace track's models;
- the `other` category on Mistral Small 4, Inkling 2, Muse Glimmer 30B or Muse Spark Open;
- a full fine-tune of Inkling-2-Mini, whose only row is LoRA.

The kit has no row for teacher distillation. A classification or reward row checks the data it trained and that its loss stays finite, so it cannot show that the update is unchanged. The samples-per-second rate of an `rl` row cannot show a small gain yet, while the seconds per sync of a `weight-sync` row compare fairly. The guide's [Limits](agent-docs/optimization/reference-benchmarks.md#limits) give the reasons.

The row's category and method, both in `compare.py list`, set `optimization.category`:

| Row | `optimization.category` |
|---|---|
| `step-time`, method `sft` | `sft-step-time` |
| `step-time`, method `grpo-offline`, on Mistral Small 4, Nemotron 3.5 Lightning, Muse Glimmer 30B or Muse Spark Open | `async-rl` |
| Any other `step-time` row | `other` |
| `rl` | `async-rl` |
| `data-processing`, `tokenization` or `weight-sync` | The same name |

On the Meta track the organizers set async RL to offline GRPO on both models, so the Muse Glimmer 30B row maps to `async-rl` too, although Halo also trains Glimmer online. An online GRPO change on Glimmer is measured with a command of your own.

`compare.py run` refuses a base commit without the kit. If your `base_commit` predates the kit on this branch (`git cat-file -e <base_commit>:scripts/benchmarks/reference/compare.py` fails), merge the branch's tip into your work, write the tip into `base_commit` and commit:

```bash
git fetch halo competition
git merge FETCH_HEAD
git rev-parse FETCH_HEAD   # the new base_commit
```

If the merge stops on a conflict in `competition/submission.yaml` or `competition/SUBMISSION.md`, keep your filled-in values and the new comments.

Every time you merge the branch's tip into your work, write that tip into `base_commit` too, and measure again. With the old `base_commit`, the branch's own commits count as your change, and `report` prints no result block while the kit differs from the base's copy.

The two Mistral Small 4 training rows, `mistral-small-4-sft-ep8` and `mistral-small-4-offline-grpo-ep8`, train a bf16 copy of the FP8 release, which you convert once as the guide's [Setup](agent-docs/optimization/reference-benchmarks.md#setup) shows. On one run the download was 242 GB, and the conversion then wrote 222 GiB in 19 minutes on 32 CPU cores with no GPU, so it needs about 450 GiB of free disk. Leave `REF_MISTRAL4_BF16` out of `run.command`, since the directory exists only on your machine.

The two Muse Spark Open rows, `muse-spark-open-sft-lora-ep8` and `muse-spark-open-offline-grpo-ep8`, need 8x B300 and train the public mirror `unsloth/Muse-Spark-Open-816B-A42B`, since the `meta-models` release is gated. Download it once at the pinned revision with `hf download unsloth/Muse-Spark-Open-816B-A42B --revision 49cade7b0c6ed297f0434229ac67eea5f9ae1220`: 1,644 GB, so a rerun of your `run.command` assumes it is already on disk. In our runs one launch of either row took 262 to 280 s, about 58 s of it loading the model on a host that had read the shards before, so four launches, the fewest a rerun makes, take about 19 of its 30 minutes. A load from a cold disk was not timed. The SFT row stops at 4k tokens, because rows of 8,192 tokens ran out of memory on 8x B300.

Two Muse Glimmer 30B rows run long. One launch of `muse-glimmer-30b-offline-grpo-fsdp2` took 7 minutes, so four take 28 of the rerun's 30. One launch of `muse-glimmer-30b-weight-sync-fsdp2` starts a fresh vLLM server, which took 2.5 minutes to report healthy, and trains 20 steps, which took 22 to 41 s each in a shorter run of its recipe, so four launches take more than 30 minutes.

Run the kit inside the Halo image from the root of your checkout, on an idle node, as the guide's [Setup](agent-docs/optimization/reference-benchmarks.md#setup) describes. Use `whitehalo shell --scratch <directory on a large disk> -- <command>`, or set `HALO_SCRATCH` to that directory. Otherwise `whitehalo` mounts scratch only from a local disk other than the one at `/` with more than 20 GB free. Without one, the kit writes inside the container, and its data, downloads and `result.json` are gone when the container exits. The full run of your row is your measurement:

```bash
python scripts/benchmarks/reference/compare.py run <row> --base <base_commit>
python scripts/benchmarks/reference/compare.py report <root>/results/<row>
```

`run` names the scratch root in its first line and writes `result.json` under `<root>/results/<row>`. Run one `run` or `rl` at a time per scratch root, because two that share a root and a base commit race on the export of the base commit's tree. `report` prints the result table, then the `result:` block for the manifest, which exists only for a run of every point of the row that passed every check.

Rows whose launches run long may be measured at 2 repeats per side instead of 3: `muse-spark-open-sft-lora-ep8`, `muse-spark-open-offline-grpo-ep8`, `muse-glimmer-30b-offline-grpo-fsdp2` and `muse-glimmer-30b-weight-sync-fsdp2`. Every other row keeps the minimum of 3. `competition/relaxed_repeats.py` runs your checkout's own kit with its minimum set to 2, in its own process, and refuses any other row or command outside `preview`. Run it in the image from the root of the checkout. If your checkout does not hold it, do not merge the branch's tip to get it. Save the branch's copy outside the checkout, in a directory `<scratch>` that the container mounts at the same path, such as the absolute path you give `whitehalo shell --scratch`. A copy you add inside the checkout, staged or not, changes the head state the kit records, so launches that an earlier run finished would run again.

```bash
# With the script in your checkout, in the image:
python competition/relaxed_repeats.py run <row> --base <base_commit>
# Without it: fetch the branch's current copy on the host before a run, then run it in the image
git fetch halo competition
git show FETCH_HEAD:competition/relaxed_repeats.py > <scratch>/relaxed_repeats.py
python <scratch>/relaxed_repeats.py run <row> --base <base_commit>
```

`rl` takes 2 repeats per side the same way, one result per launch, and `--repeats` defaults to 2 and still accepts 3 or more. Every check of the kit runs, and plain `compare.py report` prints the result block with `repeats: 2`, which goes into the manifest as printed although the template's comment on `repeats` asks for at least 3. A later plain `compare.py run` at 3 with the same `--out` reads back the launches this run finished and adds one launch per side at each point, after the warm-ups, while nothing that [Commands](agent-docs/optimization/reference-benchmarks.md#commands) lists for a read-back has changed.

At 2 repeats a side's median is the mean of its two launches, so one slow launch moves it and widens the point's noise margin. A real 10% gain with one head launch 17% slow read as no change in every draw at 2 repeats and as a gain in every draw at 3, in draws from `gpt-oss-20b-sft-ep8` launches on 8x B300 at 4,096 tokens and batch 1. A small drift in the loss is caught less often: a learning rate scaled by 1.1 on `gpt-oss-20b-sft-ep2` at 1,024 tokens failed a loss check in 14% of draws at 2 and 76% at 3. Identical code can also fail more often at 2: on `gemma4-26b-a4b-sft-ep8` at 4,096 tokens, a point with no `loss_band_floor` like every point of `muse-spark-open-sft-lora-ep8`, `loss_band` failed identical launches in 3 of 90 draws at 2 and in none of 20 at 3.

To try a change quickly on any row, run a preview through the same script, from your checkout or from `<scratch>` as above, at 1 repeat per side or at 2 with `--repeats 2`:

```bash
python competition/relaxed_repeats.py preview run <row> --base <base_commit>
python competition/relaxed_repeats.py preview run <row> --base <base_commit> --repeats 2
```

A copy of the script from before the preview, in your checkout or in `<scratch>`, has no preview and stops with `no 2-repeat exception`. Fetch the branch's current copy into `<scratch>` as above and run that one.

A preview is never a result for the manifest. Its `result.json` lists `PREVIEW at 1 repeat per side, never a judged result` (or `at 2 repeats`) as its first failed check. So `compare.py report` prints no result block for it, and the run exits 1 even when every check passed. A preview at 1 repeat ends with a `[preview] raw gain` line: the geometric mean of the per-point ratios of one launch per side. No noise margin stands behind that number, so read it as a hint and measure at 3 repeats before you report anything. A preview counts as a run for the rule of one `run` or `rl` at a time per scratch root.

At 2 repeats every check of the kit runs. At 1 a side has no spread, so a point's speedup is the plain ratio of its two launches, with no noise margin and no gain, and `loss_mean` is not computed. Every other check runs on the one launch per side. A loss or signal check then has no spread to widen its band, so a FAIL there may be noise: run the preview at 2 to confirm it. `preview rl` takes 1 or 2 results per side. Without `--out`, a preview writes under `<root>/previews/<row>`. Measure your result with its own `--out`, such as the default `<root>/results/<row>` of `compare.py run`, because a run into a preview's `--out` reads the preview's launches back.

`run.command` is one `measure` command at one point of your row: `python scripts/benchmarks/reference/compare.py measure <row> --point <seq>x<batch>`, with no `--point` for a data-processing or tokenization row. For a largest-batch point, give the batch that `run` found, which the point's label in the block names. Run the command in a checkout of `base_commit` and in yours, each with its own `--root`: the last line of both starts with `REFERENCE_RESULT` and holds the same `batch_digests_sha256`. An `rl` or `weight-sync` row has no `measure`. `compare.py run <row>` prints the commands that start its rollout server and its launches, `compare.py rl` judges their results, and `run.command` is the trainer's launch line among those commands.

A row runs its own config on both commits, and `compare.py` takes no override. So a change that needs a new config key shows in no row, because the base refuses the key and an edited row config gives no result block. Make such a change the default, or switch it on with a `HALO_` environment variable read through `halo/env.py`. Set the variable for the whole `run`, for example with `whitehalo shell --env HALO_<NAME>=1 -- <command>`, and put it in front of `run.command`. Both sides inherit it, and the base ignores a variable it does not read.

The rest of the manifest comes from the kit's output:

| Field | What goes there |
|---|---|
| `result` | The `result:` block that `report` or `rl` prints, unchanged. A point that does not fit on both sides is named in its `conditions` and left out of its `points`. A data-processing or tokenization row's block has no `seed`, so keep the template's `seed: null` |
| `artifacts` | `result.json`, copied into your checkout and committed |
| `run.config` | The row's `config`, as `compare.py show <row>` prints it |
| `run.gpus` | The row's trainer GPUs from `compare.py list`, plus the rollout server's for an `rl` or `weight-sync` row, which the row's notes name; 1 for a data-processing or tokenization row |
| `run.hardware` | The GPU type that `gpu_name` in `result.json` names; a data-processing or tokenization row records none, so give the machine's |
| `run.minutes` | How long `run.command` takes from an empty scratch root and HF cache, the model download and the data build included |
| `optimization.dataset`, `subset` | The row's `dataset` from `compare.py show <row>`: its `id`, and its `config`, or its `split` where `config` is null |
| `optimization.dataset_reason` | For a training row: it trains on the data of the recipe it derives from, which FineWeb's raw text cannot replace |
| `extra.model` | The row's `model` ID from `compare.py show <row>` |
| `extra.reference_row` | The row ID |

## How your work is recorded

The GitHub App copies every branch you have pushed to your private copy about every 30 minutes, and notes when it first saw each commit. That record shows who had a method first, so push as you go. A commit that sits only on your machine is not recorded.

The App sends you nothing: no comment, no status, no receipt. Silence after a push is normal.

Three things keep the record complete:

- Work on `work`, or on any branch that starts from `competition`.
- Keep the repository small. A file over 10 MB is left out of the copy, and the files you change should stay under 100 MB together. Link checkpoints and datasets; do not commit them.
- Keep it to 50 branches at most. Past that, only the 50 with the newest commits are copied.

## Submit

Your submission is your final code in your public fork, with two files filled in:

1. `competition/submission.yaml`, the manifest. The comments in the file say what goes in each field. Add no fields of your own: a key the file does not have makes the whole manifest unreadable. In your final commit, set `final_review: true`; section 7 of the file says which version is judged.
2. `competition/SUBMISSION.md`, one page that says in words what you did, what you measured and how to reproduce it. It also names the branch of your public fork that holds the final code. To enter several tracks, hand in one branch per track, each with its own manifest and `competition/SUBMISSION.md`.

Before the cutoff:

1. Publish your writeup, your public article about the project, on your HuggingFace Space or on Lovable, open without signing in, and put its address in `writeup`. The comment on `writeup` in the manifest lists what it covers.
2. For a post-training track, make your HuggingFace model and datasets public, with cards that say they are for the White Circle Halo Competition. Post about the project on X with a link to your writeup, and put the post's address in `finetune.post`.
3. If you skipped the fork at setup, run the setup script again. Then push the branch with your final code and the filled manifest to your public fork (`git push public <branch>`).

Push well before 11:59 PM PT on Dec 13 (7:59 AM UTC on Dec 14), and push nothing after it, to GitHub or to HuggingFace. The date written in a commit does not count.

Nothing checks the manifest for you while the competition runs. Read it once more before the cutoff: a misspelled track ID or a field of the wrong type is found only when we judge.

## Rules in short

- Keep your private copy private until the results are out, and add only your team as collaborators. A team is one to four accepted participants.
- No secrets in the repository or its history.
- Credit other people's published work in `builds_on`. You are scored on what you add.
- Share code inside your team only. Discussing ideas in public is fine.
- Found a loophole in a benchmark or a rule? Do not use it. Report it privately to halo@whitecircle.ai.
- Any attempt to prompt-inject or manipulate the reviewers, human or automated, disqualifies the participant, with no appeal.
- Public code and a public writeup are conditions for a prize.

## Coding agents

Agents and your own harnesses are welcome. Make your agent read [AGENTS.md](AGENTS.md) first: it checks your setup, asks you to confirm the rules, shows the agent around Halo, keeps the manifest and `competition/SUBMISSION.md` true, and refuses what would disqualify you. [CLAUDE.md](CLAUDE.md) is the rulebook for working in Halo's code.

Some tracks judge how you worked with agents. Keep your session files: they are your trajectories, and the manifest's `trajectories` field says how to attach them with secrets removed.

## Help

A bug in Halo, or a question about how Halo works, goes in an [issue](https://github.com/whitecircle/halo/issues/new/choose) on `whitecircle/halo`: include the Halo commit, the GPU, the exact command, the config and `<output_dir>/log/run.log`. Questions about the competition go to halo@whitecircle.ai.

## Halo

Halo is an open-source framework built by [White Circle](https://whitecircle.com) for training large language and multimodal models: pre-training, SFT, preference optimization and asynchronous multi-turn RL, on one GPU or across nodes. The full README, with the benchmarks and the design, is on [`main`](https://github.com/whitecircle/halo#readme).

- **2026-12-09 — Halo 1.3.1.** The release this branch builds on now, with Transformers 5.26.0 ([release notes](https://github.com/whitecircle/halo/releases/tag/v1.3.1)).
- **2026-12-01 — Halo 1.3.0.** The release this branch started from, which shipped on Transformers 5.24.1 ([release notes](https://github.com/whitecircle/halo/releases/tag/v1.3.0)).

Documentation: [human-docs/](human-docs/README.md) is the guide for people, and [agent-docs/](agent-docs/README.md) is the detailed reference. Recipes are under [examples/](examples/).

## License

Changes to Halo are under the [Halo License](LICENSE). Code that is separate from Halo, such as your training scripts, data pipelines and evals, is under Apache-2.0. A trained model follows the license of its base model. The [Competition Terms](https://whitecircle.com/halo/competition/terms.md) have the details.
