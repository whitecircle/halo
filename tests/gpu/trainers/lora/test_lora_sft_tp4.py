#!/usr/bin/env python
"""Dense native PEFT LoRA at TP=4: train, save, stock reload and adapter restore."""

from tests.common.harness import gpu_test_main
from tests.common.lora_sft_modes import run_lora_sft


@gpu_test_main(exact_world_size=4, prefix="lora_sft_qwen3_tp4")
def run(ctx):
    return run_lora_sft(ctx, model="qwen3_0_6b", mode="tp", tp_size=4, save_reload=True, resume=True)


if __name__ == "__main__":
    run()
