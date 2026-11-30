"""Notes a model keeps across an episode's turns, in named sections: the ``notes`` tool and the notes its saved calls
leave. The calls stay in the conversation as written, which is the one copy of the notes the model reads."""

import re
from collections.abc import Callable
from typing import Literal, get_args

from halo.environments.tools.definitions import NativeTool, ToolCallRefused, ToolParameter

NOTES_TOOL = "notes"
# Where a call's text before its first section header goes.
DEFAULT_SECTION = "main"

NotesMode = Literal["replace", "append"]
Notes = dict[str, str]

# A section header is a line ``## <name>``; ``## <name> (<mode>)`` gives that section its own mode.
_SECTION_HEADER = re.compile(rf"^## (\S.*?)(?:[ \t]+\(({'|'.join(get_args(NotesMode))})\))?[ \t\r]*$", re.M)
# A name ending in a mode the header did not read, written without its space or in capitals.
_MISREAD_MODE = re.compile(rf"\(\s*(?:{'|'.join(get_args(NotesMode))})\s*\)$", re.I)


def build_notes_tool(update: Callable[..., str]) -> NativeTool:
    return NativeTool(
        name=NOTES_TOOL,
        description=(
            "Your notes for this task, in named sections. Your notes calls stay in the conversation, and the notes are "
            "what they leave: keep in them what you will need later. One call writes any number of sections: start "
            "each with a line '## <name>' followed by its text. mode 'replace' (the default) sets each section you "
            "give and deletes one you give empty; 'append' adds each section's text to its end. A header '## <name> "
            "(append)' or '## <name> (replace)' gives that section its own mode, whatever the call's. Sections you "
            "leave out stay as they are. It does not run or submit code."
        ),
        parameters=[
            ToolParameter(
                "text", "string", "One or more sections, each a line '## <name>' or '## <name> (append)' and its text"
            ),
            ToolParameter(
                "mode",
                "string",
                "replace or append, for each section whose header names no mode (default replace)",
                enum=list(get_args(NotesMode)),
                required=False,
            ),
        ],
        handler=update,
    )


def notes_size(notes: Notes) -> int:
    return sum(len(name) + len(text) for name, text in notes.items())


def _sections(text: str) -> list[tuple[str, str | None, str]]:
    """``text`` split at its ``## <name>`` headers into (name, the mode its header names or ``None``, body); what
    precedes the first one is :data:`DEFAULT_SECTION`'s."""
    headers = list(_SECTION_HEADER.finditer(text))
    bounds = [h.start() for h in headers] + [len(text)]
    sections = [(DEFAULT_SECTION, None, text[: bounds[0]])] if text[: bounds[0]].strip() else []
    sections += [(h.group(1).strip(), h.group(2), text[h.end() : bounds[i + 1]]) for i, h in enumerate(headers)]
    return [(name, mode, body.strip("\n")) for name, mode, body in sections]


def notes_after_call(notes: Notes, text: str, mode: str | None) -> Notes:
    """The notes one call leaves, ``notes`` unchanged; ``mode`` is one the tool's binding admitted, and applies to each
    section whose header names none. An append of whitespace alone, or of the lines its section already ends with
    (compared whole, trailing whitespace aside), changes nothing. A call with no section (empty text), or with a header
    whose name ends in a mode it did not read (``## tests(append)``), is refused."""
    mode = mode or "replace"
    sections = _sections(text)
    if not sections:
        raise ToolCallRefused(
            "notes: the text is empty; write each section as a line '## <name>' and its text below it."
        )
    misread = next((name for name, _, _ in sections if _MISREAD_MODE.search(name)), None)
    if misread is not None:
        raise ToolCallRefused(
            f"notes: the header '## {misread}' names no mode the notes read, so nothing was saved; write "
            "'## <name> (append)' or '## <name> (replace)', with a space before the lower-case mode."
        )
    updated = dict(notes)
    for name, section_mode, body in sections:
        if (section_mode or mode) == "append":
            current = [line.rstrip() for line in updated.get(name, "").rstrip().splitlines()]
            new = [line.rstrip() for line in body.rstrip().splitlines()]
            # Lines the section already ends with, resent with the rest of a call, would only add a copy.
            if new and current[-len(new) :] != new:
                updated[name] = "\n".join(part for part in (updated.get(name, ""), body) if part)
        elif body.strip():
            updated[name] = body
        else:
            updated.pop(name, None)
    return {name: body for name, body in updated.items() if body.strip()}


def notes_saved_reply(notes: Notes) -> str:
    return f"Notes saved; sections: {', '.join(notes) or 'none'}."
