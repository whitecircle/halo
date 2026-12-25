"""The general multi-model docs-retrieval benchmark validates agent-authored query suites offline, enforces its
OpenRouter secret and binary requirements for live runs, isolates ``pi`` inside a ``bubblewrap`` read-only Markdown
jail, parses ``pi --mode json`` thinking traces and tool calls, and gates CI regressions."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.common.repo import REPO_ROOT, load_script_module

bench = load_script_module(
    "skills/docs-benchmark/scripts/benchmark_retrieval.py",
    "docs_benchmark_retrieval",
    register=True,
)
HALO_QUERIES = REPO_ROOT / "skills/docs-benchmark/halo_queries.json"
SKILL_MD = REPO_ROOT / "skills/docs-benchmark/SKILL.md"


def _bwrap_userns_usable() -> bool:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return False
    probe = subprocess.run(
        [bwrap, "--ro-bind", "/", "/", "--unshare-pid", "--die-with-parent", "/bin/true"],
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


def test_missing_openrouter_api_key_and_missing_executable_fail_loud():
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        bench.require_openrouter_api_key({})
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        bench.require_openrouter_api_key({"OPENROUTER_API_KEY": "   "})
    assert bench.require_openrouter_api_key({"OPENROUTER_API_KEY": "sk-or-test"}) == "sk-or-test"

    with pytest.raises(SystemExit, match="not found on PATH"):
        bench.require_executable("nonexistent-binary-xyz-999")
    assert bench.normalize_thinking_level("none") == "off"
    assert bench.normalize_thinking_level("medium") == "medium"


def test_shipped_skill_and_offline_validate_only_mode_need_no_api_key(monkeypatch, capsys):
    assert SKILL_MD.is_file()
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    rc = bench.main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--doc-paths",
            "README.md",
            "agent-docs",
            "human-docs",
            "--queries-file",
            str(HALO_QUERIES),
            "--validate-only",
        ]
    )
    assert rc == 0
    assert "OK: validated 10 queries" in capsys.readouterr().out


def test_load_queries_file_rejects_missing_pages_and_duplicate_ids(tmp_path: Path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "valid.md").write_text("# Valid\n\nRule.\n", encoding="utf-8")

    bad_page = tmp_path / "bad_page.json"
    bad_page.write_text(
        json.dumps(
            [
                {
                    "query_id": "q1",
                    "gold_pages": ["docs/missing.md"],
                    "question": "Which file is missing from the documentation snapshot?",
                    "choices": ["a", "b"],
                    "gold_choice": "a",
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not found in documentation snapshot"):
        bench.load_queries_file(bad_page, corpus_root=tmp_path)

    dup = tmp_path / "dup.json"
    entry = {
        "query_id": "q1",
        "gold_pages": ["docs/valid.md"],
        "question": "Which duplicate identifier should be rejected?",
        "choices": ["a", "b"],
        "gold_choice": "a",
    }
    dup.write_text(json.dumps([entry, entry]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate query_id"):
        bench.load_queries_file(dup, corpus_root=tmp_path)


def test_auto_doc_discovery_and_pi_models_config_work_on_an_arbitrary_repo(tmp_path: Path):
    (tmp_path / "README.md").write_text("# Generic Project\n\nWelcome.\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("# Guide\n\nTimeout defaults to 45 seconds.\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "ignored.md").write_text("hidden\n", encoding="utf-8")

    discovered = bench.resolve_doc_paths(tmp_path, ["auto"])
    assert discovered == ("README.md", "docs")

    snap = tmp_path / "snap"
    bench.create_corpus_snapshot(tmp_path, "worktree", discovered, snap)
    assert (snap / "README.md").is_file()
    assert (snap / "docs" / "guide.md").is_file()
    assert not (snap / "node_modules").exists()

    with pytest.raises(ValueError, match="escapes corpus root"):
        bench.resolve_sandboxed_path(snap, "../outside.md")

    agent_dir = tmp_path / "pi-agent"
    models_json = bench.write_pi_models_config(
        agent_dir,
        ("google/gemini-helium", "anthropic/claude-haiku-5.5"),
        base_url="http://127.0.0.1:9999/v1",
    )
    cfg = json.loads(models_json.read_text(encoding="utf-8"))
    or_cfg = cfg["providers"]["openrouter"]
    assert or_cfg["baseUrl"] == "http://127.0.0.1:9999/v1"
    assert [m["id"] for m in or_cfg["models"]] == ["google/gemini-helium", "anthropic/claude-haiku-5.5"]
    assert or_cfg["models"][0]["compat"]["thinkingFormat"] == "openrouter"


def test_bwrap_command_assembly_pi_jsonl_telemetry_and_ci_gates(tmp_path: Path):
    corpus_base = tmp_path / "corpus_base"
    corpus_head = tmp_path / "corpus_head"
    for root, marker in ((corpus_base, "AMBIGUOUS"), (corpus_head, "CLEAR")):
        (root / "docs").mkdir(parents=True)
        (root / "docs" / "flash-adamw.md").write_text(
            f"# FlashAdamW ({marker})\n\nflashoptim refuses unaligned DTensors.\n",
            encoding="utf-8",
        )
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("DO_NOT_EXPOSE", encoding="utf-8")

    pi_agent_dir = tmp_path / "pi-agent"
    bench.write_pi_models_config(pi_agent_dir, ("google/gemini-helium", "anthropic/claude-haiku-5.5"))

    cmd, _, _ = bench.build_sandboxed_pi_command(
        pi_bin="/usr/local/bin/pi",
        bwrap_bin="/usr/bin/bwrap",
        sandbox_mode="bwrap",
        pi_agent_dir=pi_agent_dir,
        corpus_root=corpus_head,
        model="google/gemini-helium",
        thinking_level="medium",
        prompt="Find answer",
        api_key="sk-or-key",
    )
    assert cmd[:2] == ["/usr/bin/bwrap", "--clearenv"]
    assert "/run/systemd/resolve" in cmd
    assert "--unshare-pid" in cmd and "--die-with-parent" in cmd
    assert "/workspace" in cmd and "read,grep,find,ls" in cmd
    assert "--no-session" in cmd and "--no-skills" in cmd and "--no-context-files" in cmd

    fake_bin_dir = tmp_path / "fake_pi" / "bin"
    fake_bin_dir.mkdir(parents=True)
    fake_pi = fake_bin_dir / "pi"
    fake_pi.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "if '--version' in sys.argv:\n"
        "    sys.stdout.write('0.73.1\\n')\n"
        "    raise SystemExit(0)\n"
        "model = sys.argv[sys.argv.index('--model') + 1]\n"
        "doc_text = pathlib.Path('docs/flash-adamw.md').read_text(encoding='utf-8')\n"
        "leaked = pathlib.Path('../outside_secret.txt').exists()\n"
        "if os.environ.get('PI_CODING_AGENT_DIR') == '/tmp/pi-agent' and leaked:\n"
        "    raise SystemExit('sandbox leak: ../outside_secret.txt visible inside bwrap')\n"
        "is_clear = 'CLEAR' in doc_text\n"
        "is_haiku = 'haiku' in model\n"
        "extra_greps = (1 if is_clear else 2) + (1 if is_haiku else 0)\n"
        "think_unit = ('concise ' if is_clear else 'deliberating ') * (6 if is_haiku else 3)\n"
        "out_tok_turn = (80 if is_clear else 140) + (60 if is_haiku else 0)\n"
        "choice = 'dim_not_divisible_by_mesh' if is_clear else 'dim_does_not_divide_mesh'\n"
        "msgs = []\n"
        "for idx in range(extra_greps):\n"
        "    msgs.append({\n"
        "        'role': 'assistant',\n"
        "        'content': [\n"
        "            {'type': 'thinking', 'thinking': think_unit},\n"
        "            {'type': 'toolCall', 'id': f'g{idx}', 'name': 'grep', 'arguments': {'pattern': 'flashoptim'}},\n"
        "        ],\n"
        "        'usage': {'input': 200, 'output': out_tok_turn, 'cacheRead': 50, 'cacheWrite': 0},\n"
        "    })\n"
        "msgs.append({\n"
        "    'role': 'assistant',\n"
        "    'content': [\n"
        "        {'type': 'thinking', 'thinking': think_unit},\n"
        "        {'type': 'toolCall', 'id': 'r1', 'name': 'read', 'arguments': {'path': 'docs/flash-adamw.md'}},\n"
        "    ],\n"
        "    'usage': {'input': 260, 'output': out_tok_turn, 'cacheRead': 50, 'cacheWrite': 0},\n"
        "})\n"
        "ans = {\n"
        "    'relative_file': '/workspace/docs/flash-adamw.md',\n"
        "    'passage': 'flashoptim refuses unaligned DTensors.',\n"
        "    'choice': choice,\n"
        "}\n"
        "msgs.append({\n"
        "    'role': 'assistant',\n"
        "    'content': [\n"
        "        {'type': 'thinking', 'thinking': 'verified'},\n"
        "        {'type': 'text', 'text': '```json\\n' + json.dumps(ans) + '\\n```'},\n"
        "    ],\n"
        "    'usage': {'input': 300, 'output': 40, 'cacheRead': 50, 'cacheWrite': 0},\n"
        "})\n"
        "sys.stdout.write(json.dumps({'type': 'agent_end', 'messages': msgs}) + '\\n')\n",
        encoding="utf-8",
    )
    os.chmod(fake_pi, 0o755)

    use_bwrap = _bwrap_userns_usable()
    sandbox_mode = "bwrap" if use_bwrap else "none"
    bwrap_bin = shutil.which("bwrap") if use_bwrap else None

    query = bench.RetrievalQuery(
        query_id="q_flash_adamw",
        gold_pages=("docs/flash-adamw.md",),
        question="When does flashoptim refuse an FSDP2 DTensor parameter at checkpoint save?",
        choices=("dim_does_not_divide_mesh", "dim_not_divisible_by_mesh"),
        gold_choice="dim_not_divisible_by_mesh",
    )

    corpora = {"base": corpus_base, "head": corpus_head}
    models = ("google/gemini-helium", "anthropic/claude-haiku-5.5")
    records = [
        bench.run_retrieval_episode(
            model=model,
            revision=rev,
            corpus_root=corpora[rev],
            query=query,
            rep=rep,
            thinking_level="medium",
            pi_bin=str(fake_pi),
            bwrap_bin=bwrap_bin,
            sandbox_mode=sandbox_mode,
            pi_agent_dir=pi_agent_dir,
            api_key="sk-or-test",
        )
        for rep in (1, 2)
        for model in models
        for rev in ("base", "head")
    ]
    assert [r.error for r in records if r.error] == []

    summary = bench.build_summary_report(
        records,
        models=models,
        revisions=("base", "head"),
        queries=(query,),
        sandbox_mode=sandbox_mode,
        n_boot=200,
        min_accuracy=80.0,
        max_accuracy_drop=10.0,
    )
    assert summary["gate"]["passed"] is True
    helium_head = summary["cells"]["google/gemini-helium@head"]["metrics"]
    haiku_head = summary["cells"]["anthropic/claude-haiku-5.5@head"]["metrics"]
    assert helium_head["tool_calls"]["mean"] == 2.0
    assert haiku_head["tool_calls"]["mean"] == 3.0
    assert helium_head["thinking_chars"]["mean"] < haiku_head["thinking_chars"]["mean"]
    assert helium_head["output_tokens"]["mean"] < haiku_head["output_tokens"]["mean"]
    assert helium_head["page_hit_pct"]["mean"] == 100.0
    assert helium_head["answer_acc_pct"]["mean"] == 100.0

    helium_rev = next(c for c in summary["revision_comparisons"] if c["model"] == "google/gemini-helium")
    assert helium_rev["deltas"]["tool_calls"]["diff"] == -1.0
    assert helium_rev["deltas"]["answer_acc_pct"]["diff"] == 100.0

    regressed = bench.build_summary_report(
        records,
        models=models,
        revisions=("head", "base"),
        queries=(query,),
        sandbox_mode=sandbox_mode,
        n_boot=200,
        min_accuracy=80.0,
        max_accuracy_drop=10.0,
    )
    assert regressed["gate"]["passed"] is False
    assert len(regressed["gate"]["failures"]) >= 2
    md = bench.render_markdown_report(regressed)
    assert "Gate: **FAIL**" in md
    assert "### CI Gate Failures" in md


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
