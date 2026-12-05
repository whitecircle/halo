#!/usr/bin/env bash
# Reproduces Arksher/Qwen3-4B-SecureCode-Halo-GRPO in two online-GRPO stages on one node: one GPU trains,
# one GPU runs the vLLM rollout server (H200s used for the submitted model; about 5.5 hours in all).
#
# Needs: WHITECIRCLE_API_KEY, and the policy ids in both configs replaced by your environment's
# (halo run create-whitecircle-policies --environment-id <id> --policies policies-extended.json prints them).
# Before each stage, serve the stage's starting weights on the vLLM server, as the cookbook describes:
#   stage 1: Qwen/Qwen3-4B-Instruct-2507        stage 2: checkpoints/run1/checkpoint-150
# Set VLLM_HOST if the server is not on 127.0.0.1.
set -euo pipefail

export HALO_WHITECIRCLE_MIN_INTERVAL_S="${HALO_WHITECIRCLE_MIN_INTERVAL_S:-0.6}"   # promo projects take ~1 request at a time
export HALO_WHITECIRCLE_RATE_LIMIT_RETRIES="${HALO_WHITECIRCLE_RATE_LIMIT_RETRIES:-6}"
export HALO_WHITECIRCLE_SHARE_CHECKS=1                                              # one check per completion across terms
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
STAGE="${1:-all}"
STAGE1_STEPS="${STAGE1_STEPS:-150}"   # the submitted run: stage 1 to step 150, stage 2 to step 100
STAGE2_STEPS="${STAGE2_STEPS:-100}"

halo run prepare-baxbench-prompts --output-dir data/baxbench

if [[ "$STAGE" == all || "$STAGE" == 1 ]]; then
  # Stage 1: one White Circle term over 21 policies. Constant learning rate, so stopping at step 150 is the
  # submitted run's checkpoint-150.
  halo launch grpo/online configs/qwen3-4b-secure-code-whitecircle.yaml -- \
    --vllm_server_host="$VLLM_HOST" --vllm_server_port=8000 --max_steps="$STAGE1_STEPS" \
    --save_strategy=steps --save_steps="$STAGE1_STEPS" --save_only_model=true --report_to=none \
    --output_dir=checkpoints/run1
fi

if [[ "$STAGE" == all || "$STAGE" == 2 ]]; then
  # Stage 2: the reward split into weighted terms, from stage 1's checkpoint. The submitted model is step 100.
  halo launch grpo/online configs/qwen3-4b-secure-code-whitecircle-v2.yaml -- \
    --vllm_server_host="$VLLM_HOST" --vllm_server_port=8000 --max_steps="$STAGE2_STEPS" \
    --save_strategy=steps --save_steps="$STAGE2_STEPS" --save_only_model=true --report_to=none \
    --output_dir=checkpoints/run2
fi
