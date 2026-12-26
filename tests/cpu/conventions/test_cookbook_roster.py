#!/usr/bin/env python
"""Every family page and every shipped recipe has a cookbook, and the model cookbooks share one outline."""

import re
from collections import Counter

import pytest

from tests.common.repo import REPO_ROOT

COOKBOOK_ROOT = REPO_ROOT / "human-docs/cookbooks"
INDEX = COOKBOOK_ROOT / "README.md"
COOKBOOKS = {path.name: path.read_text(encoding="utf-8") for path in sorted(COOKBOOK_ROOT.glob("halo-*-cookbook.md"))}
FAMILY_PAGES = sorted(
    path.name
    for path in (REPO_ROOT / "agent-docs/models").glob("*.md")
    if path.name not in ("README.md", "adding-a-model.md")
)
RECIPES = sorted(path.relative_to(REPO_ROOT) for path in (REPO_ROOT / "examples").rglob("*.yaml"))
OUTLINE = ["Support", "Recipes", "Settings that matter", "Limits", "Export and serve", "Reference"]
# A task cookbook, on policy rewards: its sections are the steps of that task, not one model family's outline.
TASK_COOKBOOKS = {"halo-whitecircle-cookbook.md"}
_SECTION = re.compile(r"^## (.+)$", re.MULTILINE)
_FAMILY_LINK = re.compile(r"agent-docs/models/([\w-]+\.md)")


def _family_pages_of(text: str) -> set[str]:
    """The family pages a cookbook links under Reference: the families it is the cookbook of."""
    return set(_FAMILY_LINK.findall(text.partition("\n## Reference\n")[2]))


def test_every_family_has_a_cookbook():
    covered = set().union(*(_family_pages_of(text) for text in COOKBOOKS.values()))
    assert FAMILY_PAGES and not set(FAMILY_PAGES) - covered, (
        f"no cookbook links these family pages under Reference: {sorted(set(FAMILY_PAGES) - covered)}"
    )


def test_every_recipe_is_in_a_cookbook():
    """By its path, by the directory it is in, or by its file name where no other recipe shares it."""
    text = "\n".join([*COOKBOOKS.values(), INDEX.read_text(encoding="utf-8")])
    named = set(re.findall(r"[\w.+/-]+\.yaml", text)) | set(re.findall(r"`(examples/[\w./-]+)/`", text))
    copies = Counter(path.name for path in RECIPES)
    missing = [
        str(path)
        for path in RECIPES
        if named.isdisjoint({str(path), str(path.parent)}) and not (path.name in named and copies[path.name] == 1)
    ]
    assert RECIPES and not missing, "no cookbook names these recipes:\n  " + "\n  ".join(missing)


def test_the_model_cookbooks_keep_one_outline(subtests):
    assert set(COOKBOOKS) > TASK_COOKBOOKS
    for name in sorted(set(COOKBOOKS) - TASK_COOKBOOKS):
        with subtests.test(name):
            assert _SECTION.findall(COOKBOOKS[name]) == OUTLINE


def test_the_index_lists_every_cookbook():
    linked = set(re.findall(r"\]\((halo-[\w.-]+-cookbook\.md)\)", INDEX.read_text(encoding="utf-8")))
    assert linked == set(COOKBOOKS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
