# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini (the same value as extra.model in submission.yaml)
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a
- Best-use tracks: openrouter
- Team lead: @JamesTRichmond
- Branch of the public fork that holds the final code: phishinthenet

## What changed and why

Phish In The .Net (a Boom model; repo `jamestrichmond/phishinthenet`) fine-tunes Inkling-2-Mini with Halo SFT LoRA (the verified one-GPU recipe, `competition/infra/sft_messagecheck.yaml`) to triage suspicious texts and emails: explain what the message is, name the concrete impersonation signs if any are present, and propose one safe verification; when the text alone cannot settle the verdict, ask exactly one follow-up question instead of guessing. The failure mode the entry exists to avoid is urgency-only false alarms, so the frozen evaluation holds a 12-case group of legitimate-but-urgent messages the tuned model must not flag, and the scorer reports the false-alarm rate and the confusion counts beside the per-group pass rates.

## Result

Three arms on the frozen 36-case held-out set, three seeds (17/43/101) each, same prompt, schema, and decoding (do_sample, temperature 0.2, top_p 1.0, top_k 0, max_new_tokens 1024):

| Arm | Overall pass | Impersonation | Legitimate-urgent | Unclear | Parse failures (of 108) | False-alarm rate | Confusion (both ways) |
|---|---|---|---|---|---|---|---|
| Base + neutral prompt | 0/108 (0.0) | 0/36 | 0/36 | 0/36 | 106 | 1.000 | 0/0 |
| Base + task prompt | 6/108 (0.0556) | 1/36 | 5/36 | 0/36 | 87 | 0.861 | 0/0 |
| Tuned + task prompt (ours) | 46/108 (0.4259) | 6/36 | 23/36 | 17/36 | 0 | 0.361 | 0/0 |

Tuning did not make the model trigger-happy: the false-alarm rate on legitimate-but-urgent messages fell from 0.861 (base + task) to 0.361, no generation in any arm confused the two directions, and every tuned completion parsed as schema-valid JSON (the base model's completions truncate inside its thinking channel at the shared 1024-token cap). On the 16-case development set the selected arm scores 33/48 (0.6875) overall with a 0.278 false-alarm rate against the base model's 6/48 (0.125) with 0.67-0.83. Full logs, per-generation scored output, and reports for every arm are in the jamestrichmond/phishinthenet-eval-runs dataset.

## How to reproduce

```bash
python3 competition/evaluation/run_eval.py --model thinkingmachines/Inkling-2-Mini --cases dev --system task --seeds 17 43 101 --output-dir /tmp/messagecheck-eval-out
```

The dev rerun points at the 16-case development set to stay inside the reproduce budget; the full held-out results (36 cases x 3 seeds) are in submission.yaml section 3. One GPU (H200 for the measured numbers), same command for the base model and ours.

## What it builds on

The Halo Inkling-2-Mini one-GPU LoRA recipe (`examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`) unmodified apart from dataset, seed, epochs, and output path. No other reused work.

## Limits

English-language SMS and email texts only; no images, attachments, or QR codes. The explanation rubric is deterministic: meaning-matched keyword groups per case, so a correct verdict with an unexpected phrasing can still fail a case (the main residual failure mode on the impersonation group, 6/36). The tuned model was selected on the 16-case dev set only; the held-out set was authored and frozen before tuning. Not tested: multilingual messages, adversarial paraphrase, real-world in-the-wild traffic, interactive multi-turn clarification.

## Acknowledgment

- Rules read and accepted by: @JamesTRichmond, 2026-12-10
