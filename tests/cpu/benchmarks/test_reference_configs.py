"""Every reference config the kit ships parses, rendered, through its launch's parser; a training or rl layout passes
the parallelism rules, gives the row's ``dp`` and sets no ``use_reentrant`` the trainer overrides. Each kind's configs
end in one shared protocol block; a preparation config reads what the driver gives, and each tokenizer has one row of
each mode. Every recipe exists, and each row's longest length fits the model's positions."""

import ast
import json
from pathlib import Path

import pytest
import yaml
from huggingface_hub import try_to_load_from_cache
from transformers import CONFIG_MAPPING, AutoConfig, TrainingArguments

import halo.distributed.parallelism_config as parallelism_config_module
import halo.model_loading.parallel.peft_setup as peft_setup_module
from halo.configs.parallelism_arguments import (
    ParallelismArguments,
    parallelism_config_from_args,
    reject_frozen_experts_without_peft_adapters,
    reject_peft_adapters_under_init_from_scratch,
)
from halo.model_loading.parallel.model_source import fetch_checkpoint_config
from halo.model_loading.parallel.peft_setup import split_expert_lora_targets
from halo.trainers.parallelism.ep_layers import uses_reentrant_checkpointing
from scripts.benchmarks.reference import launching, preparation
from scripts.benchmarks.reference.rows import (
    KIT_DIR,
    LOCAL_PATH_PLACEHOLDERS,
    REPO_ROOT,
    WHOLE_SAMPLE,
    WORKERS_ENV,
    Point,
    load_rows,
)
from tests.cpu.config.test_examples_parse import (
    TRAINING_ROOT,
    # An autouse fixture, imported so the configs validate as on a training host.
    _bf16_capable,  # noqa: F401
    _script_module,
    parser_for,
)

ROWS = list(load_rows().values())
# Hub configs the offline image cache lacks: tests/common's verbatim copy of each, at the revision the rows pin. Muse
# Spark's is a configuration file of the Muse Model License's Software, whose notice, text and Usage Policy are in
# tests/common/hub_templates/muse-spark-open-LICENSE.txt.
VERBATIM_HUB_CONFIGS = {
    ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"): (
        "nemotron_h_lightning_config.json"
    ),
    ("meta-models/Muse-Glimmer-30B", "1297fd7dfeac4598948a5d15886968435c81c2b7"): "muse_glimmer_release_config.json",
    ("unsloth/Muse-Spark-Open-816B-A42B", "49cade7b0c6ed297f0434229ac67eea5f9ae1220"): (
        "muse_spark_release_config.json"
    ),
}
KIT_CONFIG_DIR = KIT_DIR / "configs"
# The driver renders and launches these; their configs carry the protocol block.
LAUNCHED_ROWS = [row for row in ROWS if row["launcher"] in ("torchrun", "python")]
# A person launches these against a rollout server; their configs are read as written and carry the RL protocol block.
RL_ROWS = [row for row in ROWS if row["launcher"] == "compose"]
PREPARATION_ROWS = [row for row in ROWS if row["launcher"] == "preparation"]
CONFIGS_BY_KIND = {
    "# --- Protocol:": {Path(row["config"]).name for row in LAUNCHED_ROWS},
    "# --- RL protocol:": {Path(row["config"]).name for row in RL_ROWS},
}
# One row per training script, to show that each script's parser refuses an undeclared key.
ONE_ROW_PER_SCRIPT = list({row["script"]: row for row in LAUNCHED_ROWS + RL_ROWS}.values())
STAND_IN_POINT = Point(4096, 1)
STAND_IN_MODEL_DIR = "/ref/models/converted"


def _training_script(row: dict) -> str:
    """The row's script relative to ``scripts/training``, as :func:`parser_for` takes it."""
    return row["script"].removeprefix(f"{TRAINING_ROOT.relative_to(REPO_ROOT).as_posix()}/")


def _trainer_classes(script: str) -> tuple[type, ...]:
    """Every class the script may hand ``init_training_script`` as ``trainer_cls``: its CP, PP and low-precision
    gates. A name bound to ``A if ... else B`` gives both."""
    module = _script_module(script)
    tree = ast.parse((TRAINING_ROOT / script).read_text(encoding="utf-8"))
    bound = {
        target.id: node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "init_training_script":
            for keyword in node.keywords:
                if keyword.arg != "trainer_cls" or not isinstance(keyword.value, ast.Name):
                    continue
                value = keyword.value
                if not hasattr(module, value.id):
                    value = bound[value.id]
                names = [value.body, value.orelse] if isinstance(value, ast.IfExp) else [value]
                return tuple(getattr(module, name.id) for name in names)
    raise AssertionError(f"{script} passes no named trainer_cls to init_training_script")


def _rendered(row: dict, tmp_path, extra: str = "") -> str:
    """The row's config as a launch renders it; an rl config, which a person launches, as written."""
    template = (REPO_ROOT / row["config"]).read_text()
    if row["launcher"] == "compose":
        text = template
    else:
        values = launching.launch_env(tmp_path / "ref", row, STAND_IN_POINT, row["steps"], tmp_path / "run")
        values |= dict.fromkeys(LOCAL_PATH_PLACEHOLDERS, STAND_IN_MODEL_DIR)
        text = launching.render_config(template, values)
    config = tmp_path / "config.yaml"
    config.write_text(text + extra)
    return str(config)


def _preparation_parsed(row: dict, tmp_path, extra: str = ""):
    """The row's preparation config rendered as a launch renders it, then parsed by preparation.py's own parser with
    the row's worker count; the launch's stand-in sample and tokenizer directory exist, since that parser refuses a
    missing input or tokenizer directory."""
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    values = launching.launch_env(tmp_path / "ref", row, WHOLE_SAMPLE, row["steps"], tmp_path / "run", str(tokenizer))
    sample = Path(values["REF_DATA"])
    sample.parent.mkdir(parents=True)
    sample.touch()
    config = tmp_path / "config.yaml"
    config.write_text(launching.render_config((REPO_ROOT / row["config"]).read_text(), values) + extra)
    args, preprocessing = preparation.parse_preparation_config(str(config), [], int(row["env"][WORKERS_ENV]))
    return values, args, preprocessing


def _longest_length(row: dict) -> int | None:
    """The longest sequence a row trains or packs: its longest point, or a preparation config's max_length."""
    if row["launcher"] == "preparation":
        return yaml.safe_load((REPO_ROOT / row["config"]).read_text()).get("max_length")
    return max((point["seq"] for point in row["points"]), default=None)


def _find_verbatim_config(model_id: str, revision: str | None):
    """The model's Hub config at ``revision`` from :data:`VERBATIM_HUB_CONFIGS`, else ``None``."""
    name = VERBATIM_HUB_CONFIGS.get((model_id, revision))
    if name is None:
        return None
    verbatim = json.loads((REPO_ROOT / "tests" / "common" / name).read_text())
    readable = {key: value for key, value in verbatim.items() if key != "time_step_limit"}
    return CONFIG_MAPPING[readable["model_type"]](**readable)


def _find_hub_config(model: dict):
    """The model's Hub config at the row's revision from the local cache, else from :data:`VERBATIM_HUB_CONFIGS`,
    else ``None``."""
    if model["revision"] is not None and isinstance(
        try_to_load_from_cache(model["id"], "config.json", revision=model["revision"]), str
    ):
        return AutoConfig.from_pretrained(model["id"], revision=model["revision"], local_files_only=True)
    return _find_verbatim_config(model["id"], model["revision"])


def _fetch_checkpoint_config(model_config, *, tag: str):
    """The checkpoint config the launch reads, from :data:`VERBATIM_HUB_CONFIGS` when the row pins one of them."""
    verbatim = _find_verbatim_config(model_config.model_name_or_path, model_config.model_revision)
    return fetch_checkpoint_config(model_config, tag=tag) if verbatim is None else verbatim


def _launch_checks(row: dict, config: str, monkeypatch):
    """Parse ``config`` with the row's script parser, then build its ``ParallelismConfig`` on ``nproc`` ranks of one
    node for every trainer class the script may run, as ``init_training_script`` does before the load. Returns the
    training arguments and the first class's config."""
    script = _training_script(row)
    parsed = parser_for(script).parse_yaml_file(config)
    dist_args = next(part for part in parsed if isinstance(part, ParallelismArguments))
    training_config = next(part for part in parsed if isinstance(part, TrainingArguments))
    model_config = next(part for part in parsed if hasattr(part, "lora_target_modules"))
    monkeypatch.setattr(parallelism_config_module, "get_global_world_size", lambda: row["nproc"])
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(row["nproc"]))
    monkeypatch.delenv("NVLINK_DOMAIN_SIZE", raising=False)
    monkeypatch.setattr(peft_setup_module, "fetch_checkpoint_config", _fetch_checkpoint_config)
    reject_frozen_experts_without_peft_adapters(dist_args, model_config)
    reject_peft_adapters_under_init_from_scratch(dist_args, model_config)
    layouts = [
        parallelism_config_from_args(
            dist_args,
            training_config=training_config,
            trainer_cls=trainer_cls,
            expert_lora=split_expert_lora_targets(model_config),
            supports_init_from_scratch=True,
        )
        for trainer_cls in _trainer_classes(script)
    ]
    return training_config, layouts[0]


def _check_row(row: dict, config: str, monkeypatch) -> None:
    training_config, parallelism = _launch_checks(row, config, monkeypatch)
    assert parallelism.data_parallel_size == row["dp"], (
        f"{row['id']}: dp {row['dp']} in rows.yaml, but the layout gives data_parallel_size "
        f"{parallelism.data_parallel_size}"
    )
    configured = (training_config.gradient_checkpointing_kwargs or {}).get("use_reentrant")
    if training_config.gradient_checkpointing and configured is False:
        hub_config = _find_hub_config(row["model"])
        assert not uses_reentrant_checkpointing(parallelism, hub_config), (
            f"{row['id']}: the trainer overrides use_reentrant: false to true for this layout or model; write true"
        )


def test_the_table_has_rows_of_every_kind():
    assert LAUNCHED_ROWS and RL_ROWS and PREPARATION_ROWS, "rows.yaml lacks a kind of row, so the checks are empty"


@pytest.mark.parametrize("row", LAUNCHED_ROWS + RL_ROWS, ids=[row["id"] for row in LAUNCHED_ROWS + RL_ROWS])
def test_row_config_parses_and_matches_its_row(row, tmp_path, monkeypatch):
    _check_row(row, _rendered(row, tmp_path), monkeypatch)


@pytest.mark.parametrize("row", ROWS, ids=[row["id"] for row in ROWS])
def test_row_names_an_existing_recipe_and_fits_its_positions(row):
    """A row of a model tests/common vendors pins the vendored revision, so its positions are checked, not skipped."""
    assert (REPO_ROOT / row["recipe"]).is_file(), f"{row['id']}: recipe {row['recipe']} does not exist"
    model = row["model"]
    vendored = sorted(revision for model_id, revision in VERBATIM_HUB_CONFIGS if model_id == model["id"])
    assert not vendored or model["revision"] in vendored, (
        f"{row['id']}: pins {model['id']} at {model['revision']}, but tests/common holds its config at {vendored}; "
        "vendor the config at the row's revision"
    )
    longest = _longest_length(row)
    if longest is None:
        return
    hub_config = _find_hub_config(model)
    if hub_config is None:
        pytest.skip(
            f"neither the Hub cache nor tests/common holds a config of {model['id']} at {model['revision']}: "
            "positions not checked"
        )
    limit = hub_config.get_text_config().max_position_embeddings
    assert longest <= limit, f"{row['id']}: a {longest}-token row is past the model's {limit} positions"


@pytest.mark.parametrize("row", PREPARATION_ROWS, ids=[row["id"] for row in PREPARATION_ROWS])
def test_preparation_row_config_parses_and_reads_what_the_driver_gives(row, tmp_path):
    """The tokenizer comes from REF_MODEL_DIR (the row's revision; a Hub id would load an unpinned one), the sample
    from REF_DATA and the output goes under REF_OUTPUT_DIR, which the driver clears before each launch."""
    values, args, preprocessing = _preparation_parsed(row, tmp_path)
    assert preprocessing.model_name_or_path == values["REF_MODEL_DIR"], f"{row['id']}: the tokenizer is not the row's"
    assert args.input == values["REF_DATA"], f"{row['id']}: the config reads {args.input}, not the row's sample"
    assert Path(args.output).is_relative_to(values["REF_OUTPUT_DIR"]), f"{row['id']}: {args.output} is never cleared"


@pytest.mark.parametrize("row", PREPARATION_ROWS, ids=[row["id"] for row in PREPARATION_ROWS])
def test_preparation_row_pins_the_sample_preparation_fetches(row):
    """`compare.py data` writes preparation.py's pinned file; a row naming another would refuse the sample it was
    given."""
    pinned = {"id": preparation.SAMPLE_REPO, "revision": preparation.SAMPLE_REVISION, "file": preparation.SAMPLE_FILE}
    assert {key: row["dataset"][key] for key in pinned} == pinned


@pytest.mark.parametrize("model", sorted({row["model"]["id"] for row in PREPARATION_ROWS}))
def test_every_tokenizer_has_one_data_processing_and_one_tokenization_row(model):
    rows = [row for row in PREPARATION_ROWS if row["model"]["id"] == model]
    assert sorted(row["method"] for row in rows) == ["data-processing", "tokenization"], (
        f"{model}: preparation rows {[row['id'] for row in rows]}, not one of each mode"
    )
    assert len({row["model"]["revision"] for row in rows}) == 1, f"{model}: two tokenizer revisions"
    assert len({(row["config"], row["env"][WORKERS_ENV]) for row in rows}) == 1, (
        f"{model}: its two preparation rows differ in config or workers, so the modes measure different bakes"
    )


@pytest.mark.parametrize("marker", sorted(CONFIGS_BY_KIND))
def test_every_config_of_a_kind_carries_the_same_protocol_block(marker):
    blocks = {}
    for name in sorted(CONFIGS_BY_KIND[marker]):
        text = (KIT_CONFIG_DIR / name).read_text()
        assert text.count(marker) == 1, f"{name} does not end with exactly one {marker!r} block"
        blocks.setdefault(text[text.index(marker) :], []).append(name)
    assert len(blocks) == 1, f"the {marker!r} blocks differ between {[names[0] for names in blocks.values()]}"


def test_every_kit_config_belongs_to_a_row():
    kit_dir = KIT_CONFIG_DIR.relative_to(REPO_ROOT)
    named = {Path(row["config"]).name for row in ROWS if Path(row["config"]).parent == kit_dir}
    assert named == {config.name for config in KIT_CONFIG_DIR.glob("*.yaml")}


@pytest.mark.parametrize("row", ONE_ROW_PER_SCRIPT, ids=[row["script"] for row in ONE_ROW_PER_SCRIPT])
def test_a_key_no_config_declares_fails_the_check(row, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="bogus_reference_key"):
        _launch_checks(row, _rendered(row, tmp_path, "bogus_reference_key: 1\n"), monkeypatch)


def test_a_key_no_config_declares_fails_the_preparation_check(tmp_path):
    with pytest.raises(ValueError, match="bogus_reference_key"):
        _preparation_parsed(PREPARATION_ROWS[0], tmp_path, "bogus_reference_key: 1\n")


def test_a_refused_layout_fails_the_check(tmp_path, monkeypatch):
    """ep4 alone on one 8-GPU domain races FSDP2's collectives, so the rules refuse it."""
    row = next(row for row in LAUNCHED_ROWS if row["id"] == "gpt-oss-20b-sft-par-ep4-etp2")
    config = Path(_rendered(row, tmp_path))
    config.write_text(yaml.safe_dump(yaml.safe_load(config.read_text()) | {"expert_tensor_parallel_size": 1}))
    with pytest.raises(ValueError, match="single 8-GPU NVLink domain"):
        _launch_checks(row, str(config), monkeypatch)


def test_a_wrong_dp_fails_the_check(tmp_path, monkeypatch):
    row = next(row for row in LAUNCHED_ROWS if row["id"] == "qwen3-8b-sft-tp2")
    with pytest.raises(AssertionError, match="data_parallel_size 4"):
        _check_row(row | {"dp": row["nproc"]}, _rendered(row, tmp_path), monkeypatch)


def test_an_overridden_use_reentrant_fails_the_check(tmp_path, monkeypatch):
    row = next(row for row in LAUNCHED_ROWS if row["id"] == "qwen3-8b-sft-cp2")
    config = Path(_rendered(row, tmp_path))
    overridden = yaml.safe_load(config.read_text()) | {"gradient_checkpointing_kwargs": {"use_reentrant": False}}
    config.write_text(yaml.safe_dump(overridden))
    with pytest.raises(AssertionError, match="overrides use_reentrant"):
        _check_row(row, str(config), monkeypatch)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
