#!/usr/bin/env python
"""PEFT's ``ensure_weight_tying`` gives a tied pair one ``modules_to_save`` copy. Beside native expert LoRA no tool
exports that adapter, so construction requires ``merge_expert_lora_on_save``; with it the run writes a resume adapter
holding the copy under both halves' names at each checkpoint, resumes from it and saves a tied merged export."""

import json
import os

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig
from safetensors.torch import load_file
from transformers import TrainerCallback
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
from trl import SFTConfig

from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE, RESUME_ADAPTER_DIR
from halo.distributed.expert_parallel.moe_layer.expert_lora import EXPERT_LORA_RANK_MULTIPLE
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.checkpoint_io import safetensors_state_dict
from tests.common.models import TINY_GEMMA4_MOE_CONFIG
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import word_level_tokenizer

SPEC = ExpertLoraSpec(r=EXPERT_LORA_RANK_MULTIPLE, alpha=2 * EXPERT_LORA_RANK_MULTIPLE)
IDS = [[3, 4, 5, 6], [7, 8, 9, 10]]
EMBED_KEY = "base_model.model.model.embed_tokens.weight"
HEAD_KEY = "base_model.model.lm_head.weight"
# High enough that one step moves the copy off its init.
LEARNING_RATE = 1e-2


def _policy() -> Gemma4ForCausalLM:
    torch.manual_seed(0)
    model = Gemma4ForCausalLM(Gemma4TextConfig(**TINY_GEMMA4_MOE_CONFIG))
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight, "premise: the pair is tied"
    apply_ep_layers(model, single_process_ep_config(TINY_GEMMA4_MOE_CONFIG["num_experts"], expert_lora=SPEC))
    return model


def _trainer(output_dir, *, merge: bool, max_steps: int = 1, save_steps: int | None = None, half="embed_tokens"):
    saves = {"save_strategy": "steps", "save_steps": save_steps} if save_steps else {"save_strategy": "no"}
    return DistributedSFTTrainer(
        model=_policy(),
        args=SFTConfig(
            output_dir=str(output_dir),
            use_cpu=True,
            bf16=False,
            max_length=len(IDS[0]),
            max_steps=max_steps,
            per_device_train_batch_size=1,
            learning_rate=LEARNING_RATE,
            gradient_checkpointing=False,
            use_liger_kernel=False,
            remove_unused_columns=False,
            dataloader_num_workers=0,
            eval_strategy="no",
            report_to="none",
            **saves,
        ),
        train_dataset=Dataset.from_dict({"input_ids": IDS, "labels": IDS}),
        processing_class=word_level_tokenizer(),
        parallelism_config=make_parallelism_config(
            world_size=1, gpus_per_node=1, expert_lora=SPEC, merge_expert_lora_on_save=merge
        ),
        peft_config=LoraConfig(
            r=SPEC.r,
            lora_alpha=int(SPEC.alpha),
            target_modules=["q_proj"],
            modules_to_save=[half],
            ensure_weight_tying=True,
            task_type="CAUSAL_LM",
        ),
        moe_balancing="none",
    )


class _CopyAtTrainBegin(TrainerCallback):
    """The copy the run starts from, read after any resume restored it."""

    copy: torch.Tensor | None = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.copy = model.get_input_embeddings().modules_to_save["default"].weight.detach().clone()


@pytest.mark.parametrize("half", ["embed_tokens", "lm_head"])
def test_construction_requires_a_merged_save(tmp_path, half):
    with pytest.raises(ValueError, match="ensure_weight_tying") as refusal:
        _trainer(tmp_path, merge=False, half=half)
    assert "Set merge_expert_lora_on_save: true" in str(refusal.value), refusal.value


def test_a_merged_save_run_checkpoints_resumes_and_exports_the_copy_tied(tmp_path):
    run_dir, export_dir = tmp_path / "run", tmp_path / "export"
    checkpoint = run_dir / "checkpoint-1"
    _trainer(run_dir, merge=True, save_steps=1).train()
    saved = load_file(checkpoint / RESUME_ADAPTER_DIR / ADAPTER_SAFETENSORS_FILE)
    assert torch.equal(saved[EMBED_KEY], saved[HEAD_KEY])
    assert not torch.equal(saved[EMBED_KEY], _policy().get_input_embeddings().weight), "premise: the step moved it"

    resumed = _trainer(run_dir, merge=True, max_steps=2)
    at_resume = _CopyAtTrainBegin()
    resumed.add_callback(at_resume)
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.state.global_step == 2
    assert at_resume.copy is not None and torch.equal(at_resume.copy, saved[EMBED_KEY]), "the resume missed the copy"
    resumed.save_model(str(export_dir))

    with open(export_dir / "config.json") as handle:
        assert json.load(handle)["tie_word_embeddings"], "the export untied a pair training computed as one weight"
    written = safetensors_state_dict(export_dir)
    assert "model.embed_tokens.weight" in written and "lm_head.weight" not in written, sorted(written)
    assert not os.path.exists(export_dir / RESUME_ADAPTER_DIR), "the final export carries no resume adapter"
    export = Gemma4ForCausalLM.from_pretrained(str(export_dir), dtype=torch.float32)
    assert export.get_input_embeddings().weight is export.get_output_embeddings().weight
    policy = resumed.model.eval()
    ids = torch.tensor(IDS)
    with torch.no_grad():
        torch.testing.assert_close(export(input_ids=ids).logits, policy(input_ids=ids).logits, rtol=0, atol=1e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
