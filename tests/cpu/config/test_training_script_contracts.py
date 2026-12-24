#!/usr/bin/env python
"""Contracts every training entry script upholds: loader kwargs, preprocessed masking, collator and PEFT seams, and
TRL's dataset preparation."""

import ast
import importlib
import pkgutil
import sys
from pathlib import Path
from unittest import mock

import pytest
from trl import SFTTrainer

import halo.configs
from halo.cli import training_methods
from halo.configs.script_arguments import VisionTrainingArguments
from halo.data.collators import padded
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, verify_preprocessed_dataset
from halo.model_loading.tokenizer_setup import mark_processor_rendered_rows
from tests.common.repo import REPO_ROOT, load_script_module

_TRAINING_DIR = REPO_ROOT / "scripts" / "training"

_TRAINING_SCRIPTS = sorted(set(training_methods(REPO_ROOT).values()))


def _load_script_module(rel_path: str):
    name = "halo_test_script_" + rel_path.replace("/", "_").removesuffix(".py")
    return load_script_module(f"scripts/training/{rel_path}", name)


def _named_calls(tree: ast.AST, func_name: str) -> list[ast.Call]:
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name == func_name:
                calls.append(node)
    return calls


def _seam_trees(script: Path) -> list[ast.AST]:
    """The script's tree, plus the shared preference load when the script delegates its tokenizer seams to
    it, so a seam the shared load drops is charged to every script that calls it."""
    tree = ast.parse(script.read_text(encoding="utf-8"))
    if not _named_calls(tree, "load_preference_models"):
        return [tree]
    shared = ast.parse((REPO_ROOT / "halo/entrypoints/model_setup.py").read_text(encoding="utf-8"))
    (load,) = (node for node in shared.body if getattr(node, "name", None) == "load_preference_models")
    return [tree, load]


# Every script loads through ``model_setup`` and may still call the loader directly, so all are held to the contract;
# ``test_loader_contract_is_not_vacuous`` pins that the sweep finds one.
_LOADER_CALL_SITES = [*_TRAINING_SCRIPTS, REPO_ROOT / "halo" / "entrypoints" / "model_setup.py"]


def _threads_loader_kwargs(script: Path) -> bool:
    """Whether ``script`` calls ``load_distributed_model`` (asserting the contract on each call)."""
    source = script.read_text(encoding="utf-8")
    calls = _named_calls(ast.parse(source), "load_distributed_model")
    for call in calls:
        kwargs = {kw.arg for kw in call.keywords}
        assert "revision" in kwargs, (
            f"{script}: load_distributed_model call does not thread revision= — a pinned "
            f"model_revision would silently load hub main."
        )
        assert "quantization_config" in kwargs or "get_quantization_config" in source, (
            f"{script}: load_distributed_model call neither threads quantization_config= nor "
            f"rejects quantization via a get_quantization_config guard — a QLoRA YAML would "
            f"silently train full-precision."
        )
    return bool(calls)


def test_loader_contract_is_not_vacuous():
    threading = [p for p in _LOADER_CALL_SITES if _threads_loader_kwargs(p)]
    assert threading, (
        "No load_distributed_model call site found across the training scripts or "
        "halo/entrypoints/model_setup.py — the loader-kwarg contract is no longer tested. "
        "Add the module that now owns the load."
    )


def test_training_script_index_is_nonempty():
    assert len(_TRAINING_SCRIPTS) >= 10


# data_setup.py holds the scripts' ``resolve_vlm_run``, whose ``probe_checkpoint`` call is where their
# pin is threaded.
_VLM_PROBE_CALL_SITES = [
    *_TRAINING_SCRIPTS,
    REPO_ROOT / "halo" / "entrypoints" / "model_setup.py",
    REPO_ROOT / "halo" / "entrypoints" / "data_setup.py",
]


def _vlm_probe_calls(path: Path) -> list[ast.Call]:
    """Every entry point into the modality verdict: ``probe_checkpoint`` reads the config, and
    ``is_vlm_model`` / ``is_vlm_run_across_ranks`` take one already loaded or the probe's verdict, so an unpinned
    probe loads hub main's config."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return sum(
        (_named_calls(tree, name) for name in ("is_vlm_model", "is_vlm_run_across_ranks", "probe_checkpoint")), []
    )


@pytest.mark.parametrize("script", ["online", "environmental", "offline"])
def test_a_grpo_script_hands_its_exports_the_processor(script):
    """Its ``processing_class`` stays the tokenizer, so nothing else would save what an engine reads to serve a
    composite's export."""
    path = REPO_ROOT / "scripts" / "training" / "grpo" / f"{script}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert _named_calls(tree, "load_export_processor"), f"{path}: exports carry no processor"
    assigned = [
        target.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Attribute)
    ]
    assert "export_processing_class" in assigned, f"{path}: the loaded processor never reaches the trainer"


def test_vlm_probe_contract_is_not_vacuous():
    assert [p for p in _VLM_PROBE_CALL_SITES if _vlm_probe_calls(p)], (
        "No probe_checkpoint call site found — the revision-pinning contract is no longer tested."
    )


def test_is_vlm_model_probe_is_revision_pinned(subtests):
    """``probe_checkpoint`` fetches ``AutoConfig``, and hub ``main`` can name a different modality than the pinned
    commit (Zaya). The answer picks the ``Auto*`` class, processing class, collator and run prefix, so an
    unpinned probe misroutes a pinned run with no error."""
    for path in _VLM_PROBE_CALL_SITES:
        calls = _vlm_probe_calls(path)
        if not calls:
            continue
        with subtests.test(str(path.relative_to(REPO_ROOT))):
            for call in calls:
                kwargs = {kw.arg for kw in call.keywords}
                assert kwargs & {"revision", "config", "vlm_checkpoint"}, (
                    f"{path}: modality probe pins neither revision= nor an already-loaded config= or vlm_checkpoint= "
                    f"— a model_revision-pinned run would be routed by hub main's config."
                )


def test_text_only_column_guards_cover_audio():
    """Every method that refuses pruned image inputs also refuses the audio column its text pipeline would drop."""
    guarded = []
    for path in _TRAINING_SCRIPTS:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if not _named_calls(tree, "reject_image_columns"):
            continue
        guarded.append(path)
        assert _named_calls(tree, "reject_audio_columns"), f"{path}: image inputs are refused but audios is pruned"
    assert guarded, "No text-only image-column guard found; the audio-column contract is no longer tested."


def test_is_vlm_model_probe_threads_trust_remote_code(subtests):
    """Left at its default the probe refuses a remote-code config the run trusted; forced on it executes code the
    run never trusted, on its first hub contact."""
    for path in _VLM_PROBE_CALL_SITES:
        calls = _vlm_probe_calls(path)
        if not calls:
            continue
        with subtests.test(str(path.relative_to(REPO_ROOT))):
            for call in calls:
                kwargs = {kw.arg for kw in call.keywords}
                assert kwargs & {"config", "vlm_checkpoint", "trust_remote_code"}, (
                    f"{path}: modality probe fetches a config without the run's trust_remote_code="
                )


def _forced_remote_code_lines(path: Path) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and any(
            kw.arg == "trust_remote_code" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in node.keywords
        )
    ]


def test_no_src_load_forces_trust_remote_code():
    """Forced on, it runs remote modules the run never trusted, and on a repo shipping a native class beside an
    ``auto_map`` it swaps the native config or processor for the remote one."""
    src_files = sorted((REPO_ROOT / "halo").rglob("*.py"))
    assert len(src_files) > 100, f"the halo/ sweep collapsed to {len(src_files)} files"
    forced = [
        f"{path.relative_to(REPO_ROOT)}:{line}" for path in src_files for line in _forced_remote_code_lines(path)
    ]
    assert not forced, f"trust_remote_code=True hardcoded at {forced}; pass the run's model_config.trust_remote_code"


@pytest.fixture(scope="module")
def metadata_cls():
    return PreprocessedDatasetMetadata


def _validate_masking(metadata_cls, baked: bool | None, runtime: bool):
    config = {} if baked is None else {"train_on_completions_only": baked}
    metadata = metadata_cls(max_length=4096, train_on_completions_only=bool(baked), config=config)
    verify_preprocessed_dataset(metadata, required_max_length=4096, required_train_on_completions_only=runtime)


def test_preprocessed_completion_masking_mismatch_raises(metadata_cls):
    with pytest.raises(ValueError, match="train_on_completions_only"):
        _validate_masking(metadata_cls, baked=False, runtime=True)


def test_preprocessed_completion_masking_reverse_mismatch_raises(metadata_cls):
    with pytest.raises(ValueError, match="train_on_completions_only"):
        _validate_masking(metadata_cls, baked=True, runtime=False)


def test_preprocessed_completion_masking_match_passes(metadata_cls):
    _validate_masking(metadata_cls, baked=True, runtime=True)


def test_preprocessed_completion_masking_old_metadata_warns_not_crashes(metadata_cls, caplog):
    # Metadata written before the field existed carries no signal, so it must not raise.
    with caplog.at_level("WARNING", logger=PreprocessedDatasetMetadata.__module__):
        _validate_masking(metadata_cls, baked=None, runtime=True)
    assert "predates the train_on_completions_only field" in caplog.text


def test_sft_forwards_the_runtime_masking_flag_to_the_preprocessed_check():
    """``required_train_on_completions_only=None`` skips the check, so dropping the kwarg turns a baked/runtime
    mismatch into a silent wrong-masking run."""
    tree = ast.parse((_TRAINING_DIR / "sft.py").read_text(encoding="utf-8"))
    calls = _named_calls(tree, "verify_preprocessed_dataset")
    assert len(calls) == 1, f"sft.py makes {len(calls)} preprocessed-metadata checks; expected one for both paths"
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    checker = next(name for name, node in functions.items() if _named_calls(node, "verify_preprocessed_dataset"))
    for path in ("_prepare_text_data", "_prepare_vlm_data"):
        assert _named_calls(functions[path], checker), f"sft.py {path} skips the preprocessed-metadata check"
    for call in calls:
        value = {kw.arg: kw.value for kw in call.keywords}.get("required_train_on_completions_only")
        assert isinstance(value, ast.Attribute), (
            "sft.py must pass the live args.train_on_completions_only; a literal (or an omitted "
            "kwarg) degrades the baked/runtime mismatch check to a no-op."
        )


def test_sft_forwards_render_args_and_packing_to_the_preprocessed_check():
    """``render_args=None`` / ``required_packing=None`` skip those checks, so dropping either silently reverts
    render-knob verification and the packing warning."""
    tree = ast.parse((_TRAINING_DIR / "sft.py").read_text(encoding="utf-8"))
    calls = _named_calls(tree, "verify_preprocessed_dataset")
    assert len(calls) == 1, f"sft.py makes {len(calls)} preprocessed-metadata checks; expected one for both paths"
    for call in calls:
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        assert isinstance(kwargs.get("render_args"), ast.Name), (
            "sft.py must pass the live script args as render_args; omitting it skips the baked-render verification."
        )
        assert isinstance(kwargs.get("required_packing"), ast.Attribute), (
            "sft.py must pass the live sft_config.packing; omitting it skips the unpacked-artifact warning."
        )


def _passed_value(call: ast.Call, func: ast.FunctionDef, param: str) -> ast.expr | None:
    """The expression ``call`` passes for ``func``'s parameter ``param``, positionally or by keyword."""
    value = {kw.arg: kw.value for kw in call.keywords}.get(param)
    if value is None:
        index = [a.arg for a in func.args.args].index(param)
        value = call.args[index] if index < len(call.args) else None
    return value


def _passed_name(call: ast.Call, func: ast.FunctionDef, param: str) -> str | None:
    """The variable ``call`` passes for ``func``'s parameter ``param``, positionally or by keyword."""
    value = _passed_value(call, func, param)
    return value.id if isinstance(value, ast.Name) else None


def test_sft_holds_the_preprocessed_rows_to_the_template_the_trainer_exports():
    """``run_processing_class=None`` skips the exported-template check, and checking another object than the trainer
    saves checks a template the checkpoint never carries."""
    tree = ast.parse((_TRAINING_DIR / "sft.py").read_text(encoding="utf-8"))
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    (check,) = _named_calls(tree, "verify_preprocessed_dataset")
    checked = {kw.arg: kw.value for kw in check.keywords}.get("run_processing_class")
    assert isinstance(checked, ast.Name), "sft.py must pass the run's processing class as run_processing_class"
    checker = next(name for name, node in functions.items() if _named_calls(node, "verify_preprocessed_dataset"))
    (trainer,) = _named_calls(functions["build_trainer"], "DistributedSFTTrainer")
    exported = {kw.arg: kw.value for kw in trainer.keywords}["processing_class"].id
    for path in ("_prepare_text_data", "_prepare_vlm_data"):
        (inner,) = _named_calls(functions[path], checker)
        path_param = _passed_name(inner, functions[checker], checked.id)
        (outer,) = _named_calls(functions["build_trainer"], path)
        assert path_param is not None and _passed_name(outer, functions[path], path_param) == exported, (
            f"sft.py {path} checks another object than the processing_class the trainer exports"
        )


def test_sft_holds_the_preprocessed_rows_to_the_terminators_the_run_resolves():
    """``required_eos_token_ids=None`` skips the terminator check, so rows a bake closed against another set would
    train in silence."""
    tree = ast.parse((_TRAINING_DIR / "sft.py").read_text(encoding="utf-8"))
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    (check,) = _named_calls(tree, "verify_preprocessed_dataset")
    checked = {kw.arg: kw.value for kw in check.keywords}.get("required_eos_token_ids")
    assert isinstance(checked, ast.Name), "sft.py must pass the run's terminators as required_eos_token_ids"
    checker = next(name for name, node in functions.items() if _named_calls(node, "verify_preprocessed_dataset"))
    index = [arg.arg for arg in functions[checker].args.args].index(checked.id)
    for path in ("_prepare_text_data", "_prepare_vlm_data"):
        (inner,) = _named_calls(functions[path], checker)
        passed = inner.args[index] if index < len(inner.args) else None
        assert isinstance(passed, ast.Call) and getattr(passed.func, "id", None) == "resolve_eos_token_ids", (
            f"sft.py {path} does not hold the rows to the terminators resolve_eos_token_ids gives the run"
        )


def test_sft_resolves_every_terminator_set_with_the_models_generation_config():
    """Without the generation config a row misses a stop the engine serves (gpt-oss ``<|call|>``) and trains a
    terminator past it."""
    tree = ast.parse((_TRAINING_DIR / "sft.py").read_text(encoding="utf-8"))
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    calls = _named_calls(tree, "resolve_eos_token_ids")
    assert calls and all(
        len(call.args) == 3 and getattr(call.args[2], "id", None) == "generation_config" for call in calls
    ), "every resolve_eos_token_ids call in sft.py must pass the run's generation_config"
    for path in ("_prepare_text_data", "_prepare_vlm_data"):
        (outer,) = _named_calls(functions["build_trainer"], path)
        passed = _passed_value(outer, functions[path], "generation_config")
        assert passed is not None and ast.unparse(passed) == "model.generation_config", (
            f"sft.py main passes {path} another generation config than the model's"
        )


_JOINED_CHECKS = ("reject_image_columns", "reject_preprocessed_pixel_columns")


def test_post_load_column_checks_join_across_ranks_on_the_loaders_shard_verdict():
    """On a sharded load each rank checks its own shards: a check outside the join raises on one rank while its peers
    wait in the next collective."""
    for script in sorted(_TRAINING_DIR.rglob("*.py")):
        tree = ast.parse(script.read_text(encoding="utf-8"))
        for func in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
            flags = {a.arg for a in func.args.args + func.args.kwonlyargs} | {
                target.elts[1].id
                for node in ast.walk(func)
                if isinstance(node, ast.Assign) and _named_calls(node.value, "load_script_datasets")
                for target in node.targets
                if isinstance(target, ast.Tuple) and isinstance(target.elts[1], ast.Name)
            }
            joined = set()
            for node in ast.walk(func):
                if isinstance(node, ast.With) and any(
                    _named_calls(item.context_expr, "render_column_checks_across_ranks") for item in node.items
                ):
                    (join,) = _named_calls(node.items[0].context_expr, "render_column_checks_across_ranks")
                    sharded = {kw.arg: kw.value for kw in join.keywords}["sharded"]
                    assert isinstance(sharded, ast.Name) and sharded.id in flags, (
                        f"{script.name}:{join.lineno} joins its checks on another verdict than the loader's"
                    )
                    joined |= {
                        id(call)
                        for stmt in node.body
                        for check in _JOINED_CHECKS
                        for call in _named_calls(stmt, check)
                    }
            for check in _JOINED_CHECKS:
                for call in _named_calls(func, check):
                    assert id(call) in joined, f"{script.name}:{call.lineno} runs {check} outside the join"


def _run_main_with_yaml(module, yaml_body: str, tmp_path: Path):
    config = tmp_path / "config.yaml"
    config.write_text(
        # bf16/use_cpu keep TrainingArguments constructible on a GPU-less test runner.
        f"model_name_or_path: dummy/model\noutput_dir: {tmp_path / 'out'}\nbf16: false\nuse_cpu: true\n{yaml_body}"
    )
    # The log tee redirects the process's stdout/stderr fds, so keep it out of the test process.
    with (
        mock.patch("halo.entrypoints.script.install_log_tee"),
        mock.patch.object(sys, "argv", ["prog", str(config)]),
    ):
        module.main()


def test_self_distill_requires_a_conversation_column(tmp_path):
    """The loader only checks a declared column; an unset one would reach the collators."""
    module = _load_script_module("distillation/self_distill.py")
    with pytest.raises(ValueError, match="conversation_field must be a non-blank string"):
        _run_main_with_yaml(module, "conversation_field: null\n", tmp_path)


@pytest.mark.parametrize("max_length", ["null", "0"])
def test_sft_refuses_packing_without_a_length_before_touching_the_checkpoint(tmp_path, max_length):
    """The pack size bounds memory, so it cannot default to the context window; the refusal lands before the
    checkpoint probe."""
    module = _load_script_module("sft.py")
    with pytest.raises(ValueError, match="packing=True requires an explicit max_length"):
        _run_main_with_yaml(module, f"packing: true\nmax_length: {max_length}\n", tmp_path)


@pytest.mark.parametrize(
    ("axis_flag", "axis_name"),
    [("context_parallel_size", "Context Parallelism"), ("pipeline_parallel_size", "Pipeline Parallelism")],
)
def test_smpo_refuses_a_vlm_run_under_cp_or_pp_before_the_model_load(tmp_path, axis_flag, axis_name):
    """The trainer refuses both axes too, but only after the weights load. A text run of the same shape reaches the
    load, so the refusal is the VLM verdict's."""
    module = _load_script_module("preference/smpo.py")
    yaml_body = f"{axis_flag}: 2\n"
    with (
        mock.patch.object(module, "init_training_script"),
        mock.patch.object(module, "load_script_datasets", return_value=({}, False)),
        mock.patch.object(module, "load_policy_model", side_effect=AssertionError("the model load ran")),
    ):
        with (
            mock.patch.object(module, "resolve_preference_vlm_run", return_value=True),
            pytest.raises(ValueError, match=f"SMPO VLM mode does not support {axis_name}"),
        ):
            _run_main_with_yaml(module, yaml_body, tmp_path)
        with (
            mock.patch.object(module, "resolve_preference_vlm_run", return_value=False),
            pytest.raises(AssertionError, match="the model load ran"),
        ):
            _run_main_with_yaml(module, yaml_body, tmp_path)


def test_no_script_calls_bare_get_peft_model(subtests):
    """A bare ``get_peft_model`` skips ``build_peft_model``'s k-bit prep, so QLoRA would silently mis-train."""
    for script in _TRAINING_SCRIPTS:
        with subtests.test(str(script.relative_to(_TRAINING_DIR))):
            source = script.read_text(encoding="utf-8")
            assert not _named_calls(ast.parse(source), "get_peft_model"), (
                f"{script}: calls bare get_peft_model — route through build_peft_model "
                f"(halo/model_loading/parallel/peft_setup.py) like SMPO/classification/offline-GRPO."
            )


def test_no_script_calls_bare_get_peft_config(subtests):
    """A bare ``get_peft_config`` never sees the model, so target names spelling a module PEFT cannot adapt reach
    injection and kill the run."""
    for script in _TRAINING_SCRIPTS:
        with subtests.test(str(script.relative_to(_TRAINING_DIR))):
            source = script.read_text(encoding="utf-8")
            assert not _named_calls(ast.parse(source), "get_peft_config"), (
                f"{script}: calls bare get_peft_config — route through build_peft_config "
                f"(halo/model_loading/parallel/peft_setup.py), directly or via configure_adapter_training."
            )


_TOKENIZER_SEAMS = (
    "apply_max_length",
    "apply_prompt_completion_window",
    "apply_tokenizer_window",
    "configure_run_tokenizer",
)

# SentenceTransformers owns its tokenizer pipeline, so embedding.py resolves the length against the ST module. Listed
# and not skipped, so a script that stops calling a seam cannot hide here.
_NO_TOKENIZER_SEAM = frozenset({"embedding.py"})


def _assigned_targets(tree: ast.AST, call: ast.Call) -> list[ast.expr] | None:
    """Targets of the Assign whose value is ``call``, or None when the result is discarded."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node.value is call:
            return node.targets
        if isinstance(node, ast.AnnAssign) and node.value is call:
            return [node.target]
    return None


def test_scripts_bind_the_tokenizer_their_length_seam_returns(subtests):
    """The length seams resolve the tokenizer (``tokenizer_backend`` swaps in a proxy) and return it; dropping the
    return leaves the knob doing nothing. ``apply_prompt_completion_window`` returns ``(tokenizer, window)``, so
    a tuple target counts."""
    for script in _TRAINING_SCRIPTS:
        with subtests.test(str(script.relative_to(_TRAINING_DIR))):
            seen = 0
            for tree in _seam_trees(script):
                for seam in _TOKENIZER_SEAMS:
                    for call in _named_calls(tree, seam):
                        seen += 1
                        targets = _assigned_targets(tree, call)
                        assert targets is not None, (
                            f"{script}: {seam}() result is discarded — tokenizer_backend is a silent no-op there."
                        )
                        names = {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
                        assert "tokenizer" in names, (
                            f"{script}: {seam}() result is bound to {sorted(names)}, not `tokenizer` — the "
                            f"backend-resolved tokenizer never reaches the trainer."
                        )
            if script.name in _NO_TOKENIZER_SEAM:
                assert not seen, f"{script}: now calls a length seam — drop it from _NO_TOKENIZER_SEAM."
            else:
                assert seen, f"{script}: calls no tokenizer length seam ({', '.join(_TOKENIZER_SEAMS)})."


def test_a_script_rendering_rows_through_its_processor_marks_its_tokenizer_before_the_length_seam():
    """The length seam probes the tokenizer's template for a row's level, a template that renders no row of an image
    run: unmarked, one blind to the level would refuse a run whose processor states it, before the row pipeline probes
    the processor's own."""
    rendering, unmarked = [], []
    for script in _TRAINING_SCRIPTS:
        tree = ast.parse(script.read_text(encoding="utf-8"))
        if not any(_named_calls(tree, pipeline) for pipeline in ("prepare_vlm_dataset", "prepare_raw_vlm_split")):
            continue
        rendering.append(script)
        marks = [call.lineno for call in _named_calls(tree, mark_processor_rendered_rows.__name__)]
        seams = [call.lineno for seam in _TOKENIZER_SEAMS for call in _named_calls(tree, seam)]
        if not marks or min(marks) > min(seams):
            unmarked.append(str(script.relative_to(_TRAINING_DIR)))
    assert rendering, "the sweep found no script rendering rows through a processor"
    assert not unmarked, f"these scripts probe the tokenizer's template for an image run's rows: {unmarked}"


def test_a_script_preparing_raw_vlm_rows_says_whether_its_load_is_presharded():
    """Left out, a presharded load keys every rank's rows by the load rank's audio clips, and a clip replaced in another
    rank's shard goes on serving the cached rows."""
    calls = [
        (script.name, call)
        for script in _TRAINING_SCRIPTS
        for pipeline in ("prepare_vlm_dataset", "prepare_raw_vlm_split")
        for call in _named_calls(ast.parse(script.read_text(encoding="utf-8")), pipeline)
    ]
    assert calls, "the sweep found no script preparing raw VLM rows"
    silent = [
        name
        for name, call in calls
        if {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}.get("dataset_presharded")
        != "dataset_presharded"
    ]
    assert not silent, f"these scripts pass no dataset_presharded: {silent}"


def test_init_training_script_takes_the_parsed_parallelism_arguments(subtests):
    """It builds the ``ParallelismConfig`` from its fourth argument, so any other dataclass fails the run after the
    process group is up."""
    for script in _TRAINING_SCRIPTS:
        with subtests.test(str(script.relative_to(_TRAINING_DIR))):
            tree = ast.parse(script.read_text(encoding="utf-8"))
            (parse_call,) = _named_calls(tree, "parse_script_args")
            slot = [argument.id for argument in parse_call.args].index("ParallelismArguments")
            (target,) = _assigned_targets(tree, parse_call)
            parsed_name = target.elts[slot].id
            (init_call,) = _named_calls(tree, "init_training_script")
            assert ast.unparse(init_call.args[3]) == parsed_name, (
                f"{script}: init_training_script gets {ast.unparse(init_call.args[3])!r}, not the parsed "
                f"ParallelismArguments {parsed_name!r}"
            )


@pytest.mark.parametrize("rel_path", ["grpo/online.py", "grpo/environmental.py"])
def test_prompt_dataset_scripts_declare_the_prompt_column_to_the_loader(rel_path: str):
    """Declared, the loader refuses a dataset without the column and drops rows with an empty prompt, which
    otherwise train on an empty question. The refusal names ``conversation_knob``, so it must be the field these
    scripts read."""
    tree = ast.parse((_TRAINING_DIR / rel_path).read_text(encoding="utf-8"))
    declared = [
        {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
        for call in _named_calls(tree, "load_script_datasets")
    ]
    assert [(call.get("conversation_field"), call.get("conversation_knob")) for call in declared] == [
        ("args.prompt_field", "'prompt_field'")
    ], f"{rel_path}: load_script_datasets declares {declared}"


def _vision_argument_classes() -> set[str]:
    return {
        name
        for module_info in pkgutil.iter_modules(halo.configs.__path__)
        for name, obj in vars(importlib.import_module(f"halo.configs.{module_info.name}")).items()
        if isinstance(obj, type) and issubclass(obj, VisionTrainingArguments) and obj is not VisionTrainingArguments
    }


def _parses_vision_arguments(tree: ast.AST) -> bool:
    return any(
        isinstance(arg, ast.Name) and arg.id in _vision_argument_classes()
        for call in _named_calls(tree, "parse_script_args")
        for arg in call.args
    )


def test_a_script_taking_the_vision_arguments_applies_them(subtests):
    """They would otherwise parse and do nothing: a tower the run asked to freeze keeps training."""
    for script in _TRAINING_SCRIPTS:
        with subtests.test(script.name):
            tree = ast.parse(script.read_text(encoding="utf-8"))
            if _parses_vision_arguments(tree):
                assert _named_calls(tree, "apply_vision_options"), f"{script}: its vision arguments reach nothing"


def test_the_vision_arguments_contract_is_not_vacuous():
    parsing = [script.name for script in _TRAINING_SCRIPTS if _parses_vision_arguments(ast.parse(script.read_text()))]
    assert {
        "sft.py",
        "dpo.py",
        "kto.py",
        "offline.py",
        "smpo.py",
        "reward_model.py",
        "self_distill.py",
        "teacher_distill.py",
    } == set(parsing)


def test_the_teacher_load_takes_the_verdict_on_its_own_checkpoint():
    """The student's modality pins the image class, which refuses a text teacher's config."""
    tree = ast.parse((_TRAINING_DIR / "distillation/teacher_distill.py").read_text(encoding="utf-8"))
    (load,) = _named_calls(tree, "load_distill_teacher")
    (is_vlm,) = (keyword.value for keyword in load.keywords if keyword.arg == "is_vlm")
    assert isinstance(is_vlm, ast.Call) and is_vlm.func.id == "resolve_teacher_image_class"


_INSTALLS_PROCESSING_CLASS = (
    "sft.py",
    "preference/dpo.py",
    "preference/kto.py",
    "preference/smpo.py",
    "distillation/self_distill.py",
    "distillation/teacher_distill.py",
)


def test_vlm_capable_scripts_install_the_resolved_tokenizer(subtests):
    """A VLM processor holds its own inner tokenizer, so the resolved object must be installed into
    ``processing_class`` on both branches, by ``install_resolved_tokenizer``."""
    for rel_path in _INSTALLS_PROCESSING_CLASS:
        with subtests.test(rel_path):
            calls = [
                (tree, call)
                for tree in _seam_trees(_TRAINING_DIR / rel_path)
                for call in _named_calls(tree, "install_resolved_tokenizer")
            ]
            assert calls, f"{rel_path}: never calls install_resolved_tokenizer — processing_class is unresolved."
            for tree, call in calls:
                targets = _assigned_targets(tree, call)
                names = {n.id for t in (targets or []) for n in ast.walk(t) if isinstance(n, ast.Name)}
                assert "processing_class" in names, (
                    f"{rel_path}: install_resolved_tokenizer() result is bound to {sorted(names)}, "
                    f"not `processing_class` — the resolved tokenizer never reaches the trainer."
                )


_COMPLETION_COLLATORS = sorted(
    name
    for name, obj in vars(padded).items()
    if isinstance(obj, type) and obj.__module__ == padded.__name__ and "CompletionOnly" in name
)


def test_the_completion_collator_roster_is_derived_and_nonempty():
    assert "DataCollatorForCompletionOnlyLM" in _COMPLETION_COLLATORS


def test_no_script_builds_a_completion_only_collator_directly(subtests):
    """``select_data_collator`` owns the guards; built directly, a marker no template emits masks every token and
    the run trains on nothing under the same log line."""
    for script in _TRAINING_SCRIPTS:
        with subtests.test(str(script.relative_to(_TRAINING_DIR))):
            tree = ast.parse(script.read_text(encoding="utf-8"))
            direct = sorted(
                {
                    node.func.id
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in _COMPLETION_COLLATORS
                }
            )
            assert not direct, (
                f"{script.relative_to(_TRAINING_DIR)}: constructs {direct} directly, bypassing "
                f"select_data_collator's assistant-marker guards."
            )


def _sft_trainer_builds(script: Path) -> list[tuple[ast.FunctionDef, ast.Call]]:
    """Each construction in ``script`` of a class it imports from ``halo.trainers`` that derives from TRL's
    ``SFTTrainer``, with the innermost function holding it."""
    tree = ast.parse(script.read_text(encoding="utf-8"))
    trainers = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("halo.trainers"):
            module = importlib.import_module(node.module)
            for alias in node.names:
                obj = getattr(module, alias.name, None)
                if isinstance(obj, type) and issubclass(obj, SFTTrainer):
                    trainers.add(alias.asname or alias.name)
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    builds = []
    for name in sorted(trainers):
        for call in _named_calls(tree, name):
            holder = max((f for f in functions if f.lineno <= call.lineno <= f.end_lineno), key=lambda f: f.lineno)
            builds.append((holder, call))
    return builds


_SFT_TRAINER_SCRIPTS = [script for script in _TRAINING_SCRIPTS if _sft_trainer_builds(script)]


def test_the_sft_trainer_script_roster_is_derived_and_nonempty():
    assert {script.name for script in _SFT_TRAINER_SCRIPTS} >= {"sft.py", "self_distill.py"}


@pytest.mark.parametrize(
    "script",
    _SFT_TRAINER_SCRIPTS,
    ids=[str(p.relative_to(_TRAINING_DIR)) for p in _SFT_TRAINER_SCRIPTS],
)
def test_scripts_turn_trl_dataset_prep_off_before_building_an_sft_trainer(script: Path):
    """TRL's ``SFTTrainer.__init__`` reads ``packing`` and ``padding_free`` again, and its default bfd packing
    refuses the script's collator, failing every packed or padding-free run at the build."""
    for function, call in _sft_trainer_builds(script):
        config = next((kw.value for kw in call.keywords if kw.arg == "args"), None)
        assert isinstance(config, ast.Name), f"{script.name}:{call.lineno}: pass the trainer's config as args=<name>"
        seams = [
            seam
            for seam in _named_calls(function, "disable_trl_dataset_prep")
            if seam.lineno < call.lineno and [getattr(arg, "id", None) for arg in seam.args] == [config.id]
        ]
        assert seams, (
            f"{script.name}:{call.lineno}: {function.name}() builds the trainer without "
            f"disable_trl_dataset_prep({config.id}) before it."
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
