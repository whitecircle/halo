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
- Branch of the public fork that holds the final code: messagecheck

## What changed and why

Message Check fine-tunes Inkling-2-Mini with Halo SFT LoRA (the verified one-GPU recipe, `competition/infra/sft_messagecheck.yaml`) to triage suspicious texts and emails: explain what the message is, name the concrete impersonation signs if any are present, and propose one safe verification; when the text alone cannot settle the verdict, ask exactly one follow-up question instead of guessing. The failure mode the entry exists to avoid is urgency-only false alarms, so the frozen evaluation holds a 12-case group of legitimate-but-urgent messages the tuned model must not flag, and the scorer reports the false-alarm rate and the confusion counts beside the per-group pass rates.

## Result

<!-- To be filled with the measured numbers, in the same commit as the manifest. Three arms on the frozen 36-case set, three seeds each, same prompt, schema, and decoding: unmodified base with a neutral prompt, unmodified base with the task prompt, tuned model with the task prompt. -->

## How to reproduce

```bash
python3 competition/evaluation/run_eval.py --model thinkingmachines/Inkling-2-Mini --cases dev --system task --seeds 17 43 101 --output-dir /tmp/messagecheck-eval-out
```

The dev rerun points at the 16-case development set to stay inside the reproduce budget; the full held-out results (36 cases x 3 seeds) are in submission.yaml section 3. One GPU (H200 for the measured numbers), same command for the base model and ours.

## What it builds on

The Halo Inkling-2-Mini one-GPU LoRA recipe (`examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`) unmodified apart from dataset, seed, epochs, and output path. No other reused work.

## Limits

To be filled with the manifest: scope (texts and emails, English), the deterministic meaning-matched fact rubric, and what was not tested.

## Acknowledgment

- Rules read and accepted by: @JamesTRichmond, 2026-12-10
