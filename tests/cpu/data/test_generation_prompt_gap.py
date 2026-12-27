#!/usr/bin/env python
"""A chat template whose rendered reply does not start with the generation prompt it writes before one trains every
reply after a prefix the served model never answers after: ``find_generation_prompt_gap`` names the two texts from where
they part, and every path rendering training rows warns once per template on global rank 0, probing the class that
renders its rows. The Gemma 4 26B-A4B hub template is such a template with thinking off, its default; the two Gemma 4
templates Halo ships are not."""

import ast
import logging
from types import SimpleNamespace

import pytest
import yaml
from datasets import Dataset, DatasetDict

import halo.data.chat_render as chat_render
import halo.data.pipeline.tree_rows as tree_rows
import halo.data.pipeline.vlm_rows as vlm_rows
import halo.data.preprocessed.tokenization as bake
import scripts.training.distillation.self_distill as self_distill_script
from halo.data.chat_render import find_generation_prompt_gap, warn_if_reply_misses_generation_prompt
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.entrypoints import data_setup
from tests.common.models import GEMMA4_26B_A4B
from tests.common.repo import REPO_ROOT
from tests.common.source_sweep import call_name
from tests.common.tokenizers import TemplateTokenizer, load_cached_tokenizer

HUB_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
TURNS = "{% for m in messages %}<{{ m.role }}>{{ m.content }}</turn>{% endfor %}"
# The generation prompt opens the reply with a block the rendered reply never writes, as Gemma 4's hub does.
PARTED = TURNS + "{% if add_generation_prompt %}<assistant><open></open>{% endif %}"
PARTED_ELSEWHERE = TURNS + "{% if add_generation_prompt %}<assistant><think></think>{% endif %}"
MATCHED = TURNS + "{% if add_generation_prompt %}<assistant>{% endif %}"
RAISING = "{{ raise_exception('no') }}"
# The recipe folders of the methods whose rows a chat template renders for training.
TRAINING_ROW_RECIPES = ("sft", "preference", "distillation", "grpo/offline")


class _Owner(TemplateTokenizer):
    """A template owner carrying its text, as tokenizers and processors do."""

    def __init__(self, template: str):
        super().__init__(template)
        self.chat_template = template


@pytest.fixture(autouse=True)
def _fresh_warnings(monkeypatch):
    monkeypatch.setattr(chat_render, "_warned_generation_prompt_gaps", set())


def test_the_gap_is_the_two_texts_from_where_they_part():
    assert find_generation_prompt_gap(_Owner(PARTED)) == ("<open></open>", "a</turn>")


@pytest.mark.parametrize("template", [MATCHED, RAISING], ids=["matched", "raising"])
def test_no_gap_where_the_reply_starts_with_the_prompt_or_a_render_raises(template):
    assert find_generation_prompt_gap(_Owner(template)) is None


def test_gemma4s_hub_template_parts_at_the_closed_channel_and_the_shipped_templates_do_not():
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B, revision=HUB_REVISION)
    assert find_generation_prompt_gap(tokenizer) == ("<|channel>thought\n<channel|>", "a<turn|>\n")
    for path in sorted((REPO_ROOT / "jinja-templates" / "gemma4").glob("*.jinja")):
        tokenizer.chat_template = path.read_text()
        assert find_generation_prompt_gap(tokenizer) is None, path.name


def test_the_26b_recipes_rendering_training_rows_pin_a_template_without_the_gap():
    """Each shipped recipe on the 26B-A4B whose rows a chat template renders for training trains every reply after
    the generation prompt the model is served with, as the checkpoint's own template does not."""
    recipes = [
        path
        for folder in TRAINING_ROW_RECIPES
        for path in sorted((REPO_ROOT / "examples" / folder).rglob("*.yaml"))
        if (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("model_name_or_path") == GEMMA4_26B_A4B
    ]
    assert recipes, "the sweep found no recipe on the 26B-A4B: this test checks nothing"
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B, revision=HUB_REVISION)
    for path in recipes:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert config.get("chat_template") and config.get("force_chat_template"), f"{path.name} pins no template"
        tokenizer.chat_template = (REPO_ROOT / config["chat_template"]).read_text()
        assert find_generation_prompt_gap(tokenizer) is None, path.name


def test_it_warns_once_per_template_naming_both_texts(caplog):
    with caplog.at_level(logging.WARNING, logger="halo.data.chat_render"):
        for template in (PARTED, PARTED, MATCHED, PARTED_ELSEWHERE, PARTED, PARTED_ELSEWHERE):
            warn_if_reply_misses_generation_prompt(_Owner(template))
    assert [record.args for record in caplog.records] == [
        ("<open></open>", "a</turn>"),
        ("<think></think>", "a</turn>"),
    ], caplog.text
    assert "'<open></open>'" in caplog.text and "'a</turn>'" in caplog.text


def test_only_global_rank_0_warns(caplog, monkeypatch):
    monkeypatch.setattr(chat_render, "is_global_main_process", lambda: False)
    with caplog.at_level(logging.WARNING, logger="halo.data.chat_render"):
        warn_if_reply_misses_generation_prompt(_Owner(PARTED))
    assert not caplog.records


@pytest.mark.parametrize("add_generation_prompt", [False, True], ids=["training", "generation"])
def test_the_text_row_builder_warns_for_training_rows_only(caplog, add_generation_prompt):
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B, revision=HUB_REVISION)
    with caplog.at_level(logging.WARNING, logger="halo.data.chat_render"):
        build_chat_row_processor(
            tokenizer,
            max_length=64,
            conversation_field="messages",
            add_generation_prompt=add_generation_prompt,
            eos_token_ids=frozenset(),
        )
    warnings = [record for record in caplog.records if record.name == chat_render.logger.name]
    assert len(warnings) == (0 if add_generation_prompt else 1), caplog.text


@pytest.mark.parametrize("is_vlm_data", [False, True], ids=["text", "vlm"])
def test_the_preference_setup_probes_the_class_rendering_the_pairs(monkeypatch, tmp_path, is_vlm_data):
    """Text pairs render through the tokenizer, image pairs through the processor the trainer holds."""
    probed = []
    monkeypatch.setattr(data_setup, "warn_if_reply_misses_generation_prompt", probed.append)
    monkeypatch.setattr(data_setup, "log_script_dataset_examples", lambda *_: None)
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B, revision=HUB_REVISION)
    processor = object()
    args = SimpleNamespace(
        tools_field=None, reasoning_effort_field=None, generate_eval_examples=False, num_eval_examples=1
    )
    training_config = SimpleNamespace(dataset_num_proc=None, output_dir=str(tmp_path), report_to=["none"])
    row = {
        "prompt": [{"role": "user", "content": "q"}],
        "chosen": [{"role": "assistant", "content": "a"}],
        "rejected": [{"role": "assistant", "content": "b"}],
    }
    splits = DatasetDict(train=Dataset.from_list([row]), test=Dataset.from_list([row]))
    data_setup.prepare_script_preference_data(
        args,
        training_config,
        splits,
        tokenizer,
        processing_class=processor,
        is_vlm_data=is_vlm_data,
        generation_max_prompt_length=None,
    )
    assert probed == [processor if is_vlm_data else tokenizer]


class _Probed(Exception):
    """Stops a row pipeline at its probe, before any row work."""


def _stop_at_the_probe(monkeypatch, module) -> list:
    """The template owners ``module``'s probe is called with; the first call raises :class:`_Probed`."""
    probed = []

    def probe(template_owner):
        probed.append(template_owner)
        raise _Probed

    monkeypatch.setattr(module, warn_if_reply_misses_generation_prompt.__name__, probe)
    return probed


def test_tree_rows_probe_the_tokenizer_rendering_them(monkeypatch):
    probed = _stop_at_the_probe(monkeypatch, tree_rows)
    tokenizer = object()
    rows = DatasetDict(train=Dataset.from_list([{"messages": [{"role": "user", "content": "q"}]}]))
    with pytest.raises(_Probed):
        tree_rows.prepare_tree_dataset(
            rows, tokenizer, 64, conversation_field="messages", share_markers=("q",), share_requires=None, num_proc=1
        )
    assert probed == [tokenizer]


def test_vlm_rows_probe_the_processor_rendering_them_not_its_tokenizer(monkeypatch):
    probed = _stop_at_the_probe(monkeypatch, vlm_rows)
    processor, tokenizer = object(), object()
    args = SimpleNamespace(
        assistant_message_template=None,
        train_on_completions_only=False,
        interleaved_thinking=False,
        reasoning_effort_field=None,
    )
    with pytest.raises(_Probed):
        vlm_rows.prepare_vlm_dataset(None, args, processor, tokenizer, 64, 1, eos_token_ids=frozenset())
    assert probed == [processor]


def test_the_vlm_bake_probes_the_processor_rendering_its_rows_not_its_tokenizer(monkeypatch):
    probed = _stop_at_the_probe(monkeypatch, bake)
    processor = SimpleNamespace(tokenizer=object())
    config = PreprocessingConfig(
        model_name_or_path="fake/vlm", max_length=64, conversation_field="messages", is_vlm=True, num_proc=1
    )
    with pytest.raises(_Probed):
        bake.tokenize_vlm_dataset(
            Dataset.from_list([{"messages": "[]"}]), processor, config, eos_token_ids=frozenset()
        )
    assert probed == [processor]


def test_the_self_distillation_text_path_probes_its_tokenizer(monkeypatch):
    probed = _stop_at_the_probe(monkeypatch, self_distill_script)
    tokenizer = object()
    with pytest.raises(_Probed):
        self_distill_script._build_text_dataset_and_collator(None, None, tokenizer, 64, None, None, 1, None)
    assert probed == [tokenizer]


# Scripts whose trainer takes the class rendering their rows (KTO's through TRL, an image run's through its processor;
# a text run's is the tokenizer), each with the call that probes it or hands it to the preference setup.
SCRIPT_PROBES = {
    "grpo/offline.py": warn_if_reply_misses_generation_prompt.__name__,
    "preference/kto.py": warn_if_reply_misses_generation_prompt.__name__,
    "preference/dpo.py": data_setup.prepare_script_preference_data.__name__,
    "preference/smpo.py": data_setup.prepare_script_preference_data.__name__,
}


def _probed_class(call: ast.Call) -> str:
    """The probe's argument, or the ``processing_class`` a call hands the preference setup."""
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    return ast.unparse(keywords["processing_class"] if "processing_class" in keywords else call.args[0])


@pytest.mark.parametrize("script", sorted(SCRIPT_PROBES))
def test_a_script_probes_the_class_it_hands_its_trainer(script):
    tree = ast.parse((REPO_ROOT / "scripts" / "training" / script).read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    probed = [_probed_class(call) for call in calls if call_name(call) == SCRIPT_PROBES[script]]
    handed = [
        ast.unparse(keyword.value)
        for call in calls
        if (call_name(call) or "").endswith("Trainer")
        for keyword in call.keywords
        if keyword.arg == "processing_class"
    ]
    assert len(handed) == 1, f"{script}: the sweep found {handed} handed to a trainer"
    assert probed == handed, f"{script}: probes {probed}, hands its trainer {handed}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
