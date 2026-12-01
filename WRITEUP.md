# Training Secure Code Agents with White Circle Policy Rewards

**Halo Competition 2026 · Track: ft-hf + white-circle · Team lead: @arksher**

## What we did

We trained Qwen3-4B-Instruct to generate backend code with fewer security vulnerabilities, using White Circle's policy engine as the RL reward signal in Halo's online GRPO pipeline.

**What's novel:** Beyond the cookbook's 15-policy security set, we added policies for over-permissive network configurations and missing input validation at API boundaries — two of the most common real-world vulnerabilities in AI-generated code that existing detectors miss. These policies target the gap between "no injection vulnerability" and "actually secure in production."

## Method

1. **Policy design:** 17 security policies (15 from the cookbook + 2 new), 4 quality policies, and 1 repetition policy, all checked by White Circle on every generated completion.
2. **Training:** Online GRPO with Qwen3-4B-Instruct-2507 on BaxBench's 200 training tasks (single-file backend apps across Python, JavaScript, Go, Rust). 300 steps, 8 generations per prompt, β=0.04 KL penalty.
3. **Evaluation:** 80 held-out BaxBench tasks scored at both greedy and temperature 1.0, measuring per-policy violation rates before and after training.

## Results

<!-- Fill after training -->

| Metric | Base | Trained | Change |
|---|---|---|---|
| Security violations (temp 1.0) | — | — | — |
| Security violations (greedy) | — | — | — |
| Over-permissive config violations | — | — | — |
| Missing input validation violations | — | — | — |
| Code length (lines) | — | — | — |
| Truncated replies | — | — | — |
| Refusals | — | — | — |

## How to reproduce

```bash
# 1. Prepare data
halo run prepare-baxbench-prompts --output-dir data/baxbench

# 2. Create policies
WHITECIRCLE_API_KEY=wc-... halo run create-whitecircle-policies \
    --environment-id <env_id> --policies policies-extended.json

# 3. Start vLLM server (GPU 0)
VLLM_MODEL=Qwen/Qwen3-4B-Instruct-2507 VLLM_CUDA_DEVICES=0 \
    docker compose -f docker-compose.vllm.yml up -d vllm-server

# 4. Train (GPU 1)
WHITECIRCLE_API_KEY=wc-... CUDA_VISIBLE_DEVICES=1 \
    halo launch grpo/online configs/qwen3-4b-secure-code-whitecircle.yaml

# 5. Evaluate
python eval/eval_security.py \
    --base_url http://localhost:8000/v1 \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --heldout data/baxbench/heldout.jsonl \
    --environment_id <env_id> \
    --output eval/results/baseline.jsonl
```

**GPUs:** 2× H100 (1 vLLM server + 1 trainer). Training takes ~60 minutes.

## Platforms used

- **White Circle:** Policy engine for all 22 reward signals (17 security + 4 quality + 1 repetition). Every training step scores 8 completions × 22 policies.
- **Modal:** H100 compute for training and evaluation.
- **HuggingFace:** Base model hosting and checkpoint publishing.

## What it builds on

- White Circle Halo cookbook (BaxBench task preparation, GRPO + WC recipe pattern)
- BaxBench benchmark (MIT, LogicStar/BaxBench)
- OWASP Top 10 for LLM Applications (public taxonomy informing policy design)
- CWE/CAPEC vulnerability classifications (public, informing over-permissive config and input validation policies)

## Limits

- Trained on single-file backends only; multi-service architectures untested.
- The 2 new policies (over-permissive config, missing input validation) are harder to judge objectively than injection — the boundary between "permissive by design" and "over-permissive" depends on the deployment context.
- Qwen3-4B is small; a larger model would likely benefit more from the same training, but we prioritized iteration speed.
