# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: white-circle
- Team lead: @ArksherX
- Branch of the public fork that holds the final code: work

## What changed and why

Qwen3-4B-Instruct-2507 is post-trained with Halo's online GRPO to write web backends with fewer security flaws.
White Circle policy checks are the reward, as in the cookbook. Two new policies join the cookbook's 15 security
policies: over-permissive network configuration and missing input validation at the API boundary. In stage 2 the
reward is split into weighted terms (security, API boundary, quality, repetition, format), so the most common flaw
no longer costs a 21st of the reward. Halo's White Circle scorer (`halo/rewards/scorers/whitecircle.py`) gains three
opt-in features: process-wide pacing, retries for rate-limited verdicts, and one check per completion shared
across all terms. Together they made training possible on a project that takes about one request at a time, and
let the reward split cost no extra API calls.
The largest gains are on hard-coded credentials (−76%), secrets in logs (−46%), path traversal (−76%) and, among the new
policies, over-permissive network configuration (−79%).

## Result

Share of held-out BaxBench replies with at least one security violation, over 17 White Circle policies (15 cookbook
+ 2 new); lower is better. Base model 88.1%, trained model 79.4%: 3 repeats (eval seeds 0, 1, 2), each 4 samples
per task at temperature 1.0 on the 80 held-out tasks, max 4,096 new tokens. Paired bootstrap over tasks: −8.8 pts,
95% CI −13.2 to −4.8. Training seed 42, one trainer H200 and one vLLM H200.

- 17 policies, repeat 1 (seed 0): 87.5% → 79.1%
- 17 policies, repeat 2 (seed 1): 87.8% → 79.1%
- 17 policies, repeat 3 (seed 2): 89.0% → 79.9%
- 15 cookbook policies, 3 repeats: 72.6% → 62.0%
- 15 cookbook policies, greedy: 70.0% → 57.5%
- 17 policies, greedy: 86.2% → 73.8%
- Any White Circle flag, 3 repeats: 94.5% → 88.5%

## How to reproduce

```bash
bash competition/train.sh
```

Both this command and the eval command below were smoke-tested on the public `halo:hopper-1.3.0` image from a clean
checkout of the submitted commit. The command needs 2 GPUs (one trains, one serves vLLM rollouts); we measured on H200, and it takes about 335 minutes.
Before stage 1, create the policies in your White Circle environment with
`halo run create-whitecircle-policies --environment-id <id> --policies policies-extended.json` and put the printed
ids into both configs. Between the stages, restart the vLLM server on `checkpoints/run1/checkpoint-150`. Score a
served model with:

```bash
python eval/eval_security.py --base_url http://localhost:8000/v1 --model <served model> \
  --heldout data/baxbench/heldout.jsonl --temperature 1.0 --num_samples 4 --seed <seed> --output eval/results/<run>.jsonl
```

## What it builds on

- White Circle Halo cookbook (BaxBench task preparation + GRPO recipe pattern)
- BaxBench benchmark (MIT, LogicStar/BaxBench)
- OWASP Top 10 for LLM Applications (public taxonomy informing policy design)
- CWE/CAPEC vulnerability classifications (informing over-permissive config and input validation policies)

## Limits

Verdicts come from an LLM judge in the author's White Circle environment. That environment flags the same base model
far more often than the cookbook's (70.0% against 32.5% greedy, 15 policies), so absolute rates do not carry across
environments; compare base and trained only within one. Most replies still violate some policy: missing input
validation falls only from 69% to 61%. The benchmark covers single-file backends only. Stage 2's final checkpoint
(step 150) was lost to a storage failure, so the submitted model is stage 2 step 100.

## Acknowledgment

- Rules read and accepted by: <!-- @ArksherX, YYYY-MM-DD: to be filled in by the participant -->
