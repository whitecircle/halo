"""What the reference kit records of the code and data a launch ran: the head's state, the kit fingerprint and the
files it covers, the base tree's export and its changes, each length's data sha256, and git told to trust the
checkout."""

import hashlib
import os
from pathlib import Path

import pytest

from scripts.benchmarks.reference import provenance
from scripts.benchmarks.reference.rows import REPO_ROOT, data_dir
from tests.cpu.benchmarks.reference_stand_ins import _git, _row


def test_an_interrupted_base_export_is_never_taken_for_the_tree(tmp_path, monkeypatch):
    destination = tmp_path / "trees" / "abc"

    def interrupted(repo, commit, target):
        target.mkdir(parents=True)
        (target / "half.py").write_text("")
        raise KeyboardInterrupt

    monkeypatch.setattr(provenance, "export_tree", interrupted)
    with pytest.raises(KeyboardInterrupt):
        provenance.create_base_tree(tmp_path, "abc", destination)
    assert not destination.exists()

    def complete(repo, commit, target):
        assert not (target / "half.py").exists()
        target.mkdir(parents=True)
        (target / "whole.py").write_text("")
        return target

    monkeypatch.setattr(provenance, "export_tree", complete)
    assert (provenance.create_base_tree(tmp_path, "abc", destination) / "whole.py").is_file()
    assert not destination.with_name("abc.partial").exists()


def test_require_data_recomputes_each_lengths_sha256(tmp_path):
    canonical = data_dir(tmp_path, "r", 1024) / "canonical.jsonl"
    with pytest.raises(FileNotFoundError, match="is not built"):
        provenance.require_data(tmp_path, _row(), [1024])
    canonical.parent.mkdir(parents=True)
    canonical.write_text('{"row": 0}\n')
    sha = hashlib.sha256(canonical.read_bytes()).hexdigest()
    canonical.with_suffix(".jsonl.sha256").write_text(f"{sha}  canonical.jsonl\n")
    assert provenance.require_data(tmp_path, _row(), [1024]) == {"1024": sha}
    canonical.write_text('{"row": 1}\n')
    with pytest.raises(ValueError, match="rebuild"):
        provenance.require_data(tmp_path, _row(), [1024])


def test_head_state_sees_edits_and_new_files_but_not_the_drivers_own_directories(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "kit.py").write_text("A = 1\n")
    _git(repo, "add", "kit.py")
    _git(repo, "commit", "-qm", "base")
    clean = provenance.head_state(repo, exclude=[repo / "scratch"])
    assert not clean["modified"]
    (repo / "scratch").mkdir()
    (repo / "scratch" / "result.json").write_text("{}")
    assert provenance.head_state(repo, exclude=[repo / "scratch"]) == clean
    (repo / "new_module.py").write_text("")
    added = provenance.head_state(repo, exclude=[repo / "scratch"])
    assert added["modified"] and added != clean
    (repo / "new_module.py").write_text("B = 2\n")
    assert provenance.head_state(repo, exclude=[repo / "scratch"]) != added
    (repo / "new_module.py").unlink()
    (repo / "kit.py").write_text("A = 2\n")
    assert provenance.head_state(repo, exclude=[repo / "scratch"])["changes_sha256"] != clean["changes_sha256"]


def test_kit_fingerprint_marks_a_file_that_differs_from_the_base(tmp_path):
    head, base = tmp_path / "head", tmp_path / "base"
    for tree, text in ((head, "B = 2\n"), (base, "B = 1\n")):
        tree.mkdir()
        (tree / "same.py").write_text("A = 1\n")
        (tree / "edited.py").write_text(text)
    kit = provenance.kit_fingerprint(head, base, ["same.py", "edited.py", "absent.py"])
    assert kit["same.py"]["head"] == kit["same.py"]["base"] is not None
    assert kit["edited.py"]["head"] != kit["edited.py"]["base"]
    assert kit["absent.py"] == {"head": None, "base": None}


def test_tree_changes_name_every_changed_or_missing_file_and_every_added_importable_one(tmp_path):
    (tmp_path / "pkg").mkdir()
    for name in ("a.py", "b.py", "c.yaml"):
        (tmp_path / "pkg" / name).write_text(name)
    exported = provenance.tree_file_digests(tmp_path)
    (tmp_path / "pkg" / "__pycache__").mkdir()
    (tmp_path / "pkg" / "__pycache__" / "a.cpython-312.pyc").write_text("")
    (tmp_path / "run.log").write_text("")
    assert provenance.tree_changes(tmp_path, exported) == []
    (tmp_path / "pkg" / "a.py").write_text("changed")
    (tmp_path / "pkg" / "c.yaml").unlink()
    (tmp_path / "sitecustomize.py").write_text("")
    (tmp_path / "hook.pth").write_text("")
    assert provenance.tree_changes(tmp_path, exported) == [
        "hook.pth: added",
        "pkg/a.py: changed",
        "pkg/c.yaml: missing",
        "sitecustomize.py: added",
    ]


def test_the_kit_fingerprint_covers_every_kit_module_and_the_tree_helpers():
    assert [Path(path).name for path in provenance.KIT_FILES] == [
        *("compare.py", "rows.py", "provenance.py", "launching.py", "judging.py", "recording.py", "data.py"),
        *("canonical.py", "preference_data.py", "labelled_data.py", "rollouts.py", "preparation.py", "rl_metrics.py"),
        *("rows.yaml", "revisions.py", "ports.py"),
    ]
    assert [path for path in provenance.KIT_FILES if not (REPO_ROOT / path).is_file()] == []


def test_git_is_told_once_to_trust_the_checkout(monkeypatch, tmp_path):
    for name in [name for name in os.environ if name.startswith("GIT_CONFIG_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.pager")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "cat")
    provenance.ensure_git_trusts_checkout(tmp_path)
    provenance.ensure_git_trusts_checkout(tmp_path)
    assert os.environ["GIT_CONFIG_COUNT"] == "2" and os.environ["GIT_CONFIG_KEY_0"] == "core.pager"
    assert (os.environ["GIT_CONFIG_KEY_1"], os.environ["GIT_CONFIG_VALUE_1"]) == ("safe.directory", str(tmp_path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
