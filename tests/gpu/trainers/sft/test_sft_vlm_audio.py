#!/usr/bin/env python
"""One tiny Gemma 4 unified SFT step: raw audio reaches the forward and its projector trains."""

import torch
from datasets import Dataset
from trl import SFTConfig

from halo.data.collators.vlm import VLMDataCollator
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.harness import gpu_test_main
from tests.common.tiny_models import tiny_gemma4_unified_model
from tests.common.tiny_processors import tiny_audio_row, tiny_processor
from tests.common.training_checks import training_run_checks


@gpu_test_main(exact_world_size=1, prefix="sft_vlm_audio")
def run(ctx):
    torch.manual_seed(0)
    torch.cuda.set_device(ctx.device)
    processor = tiny_processor("gemma4_unified")
    model = tiny_gemma4_unified_model(processor).to(ctx.device)
    audio_start = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if name.startswith("model.embed_audio.")
    }
    config = SFTConfig(
        output_dir=ctx.output_dir,
        max_steps=1,
        per_device_train_batch_size=1,
        learning_rate=1e-3,
        bf16=True,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        logging_nan_inf_filter=False,
        max_length=4096,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        seed=0,
    )
    trainer = DistributedSFTTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list([tiny_audio_row()]),
        data_collator=VLMDataCollator(
            processor, processor.tokenizer, config.max_length, train_on_completions_only=False
        ),
        processing_class=processor,
        parallelism_config=ParallelismConfig(),
    )
    ctx.on_teardown(trainer.cleanup_ep)
    audio_reached = []
    model.register_forward_pre_hook(
        lambda _module, _args, kwargs: audio_reached.append(kwargs.get("input_features") is not None),
        with_kwargs=True,
    )

    result = trainer.train()

    checks = training_run_checks(result, trainer, 1)
    checks["audio_reaches_the_forward"] = bool(audio_reached) and all(audio_reached)
    checks["audio_projector_trains"] = bool(audio_start) and any(
        not torch.equal(param, audio_start[name])
        for name, param in model.named_parameters()
        if name.startswith("model.embed_audio.")
    )
    return {"checks": checks, "metrics": {"final_loss": result.training_loss}}


if __name__ == "__main__":
    run()
