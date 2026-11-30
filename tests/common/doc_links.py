"""The agent-docs pages and sections a message links, resolved against the repository as GitHub renders them."""

import re

from scripts.docs.markdown import load_document
from tests.common.repo import REPO_ROOT

_DOC_LINK = re.compile(r"(agent-docs/[\w./-]+\.md)(?:#([\w-]+))?")


def require_doc_links(message: str) -> list[tuple[str, str]]:
    """``(page, anchor)`` for each agent-docs link in ``message``, the anchor empty for a bare page. Raises
    AssertionError for a message that links no page, and for a link to a page or a section the repository lacks."""
    links = _DOC_LINK.findall(message)
    assert links, f"the message links no agent-docs page: {message}"
    for page, anchor in links:
        path = REPO_ROOT / page
        assert path.is_file(), f"{page} does not exist"
        assert not anchor or anchor in load_document(path).anchors, f"{page} has no section #{anchor}"
    return links
