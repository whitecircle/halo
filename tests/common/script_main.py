"""A training script's ``main()`` run to the trainer it builds on CPU, with the distributed init, the checkpoint probe,
the training loop and the script's model load stubbed."""

import copy
import sys
from types import SimpleNamespace
from unittest import mock

from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import load_script_datasets
from tests.common.repo import load_script_module


def run_script_to_trainer(
    tmp_path,
    script: str,
    model: str,
    dataset: str,
    num_proc: int | None,
    patches: list,
    yaml: str,
    *,
    checkpoint_config=None,
) -> SimpleNamespace:
    """``script``'s ``main()`` on ``dataset`` at ``dataset_num_proc=num_proc``, each of ``patches`` a ``(name, stub)``
    on the script's own module: the trainer it builds, the splits it loaded, and its training config as parsed, before
    the trainer's construction sets fields on it. ``checkpoint_config`` is the multimodal config the checkpoint probe
    reads; None reads a text checkpoint."""
    module = load_script_module(script, "halo_test_script_main_" + script.rpartition("/")[2].removesuffix(".py"))
    runtime = SimpleNamespace(
        parallelism_config=ParallelismConfig(), resume_checkpoint=None, policy_from_checkpoint=None
    )
    run = SimpleNamespace(trainer=None, loaded=None, parsed_config=None)

    def init_and_record(args, training_config, *rest, **kwargs):
        run.parsed_config = copy.deepcopy(training_config)
        return runtime

    def load_and_record(*args, **kwargs):
        ds, presharded = load_script_datasets(*args, **kwargs)
        run.loaded = ds
        return ds, presharded

    def record_trainer(trainer, *args, **kwargs):
        run.trainer = trainer

    config = tmp_path / "config.yaml"
    config.write_text(
        f"model_name_or_path: {model}\ndataset: {dataset}\noutput_dir: {tmp_path / 'out'}\n"
        f"bf16: false\nuse_cpu: true\nreport_to: none\n{yaml}"
        + ("" if num_proc is None else f"dataset_num_proc: {num_proc}\n")
    )
    probe = (checkpoint_config, checkpoint_config is not None)
    stubs = [
        mock.patch.object(module, "init_training_script", side_effect=init_and_record),
        mock.patch.object(module, "load_script_datasets", side_effect=load_and_record),
        mock.patch("halo.entrypoints.data_setup.probe_checkpoint", return_value=probe),
        mock.patch.object(module, "configure_balancing_and_build_callbacks", return_value=[]),
        mock.patch.object(module, "barrier"),
        mock.patch.object(module, "run_trainer", side_effect=record_trainer),
        mock.patch("halo.entrypoints.script.install_log_tee"),
        mock.patch.object(sys, "argv", ["prog", str(config)]),
        *(mock.patch.object(module, name, **stub) for name, stub in patches),
    ]
    for stub in stubs:
        stub.start()
    try:
        module.main()
    finally:
        for stub in reversed(stubs):
            stub.stop()
    return run
