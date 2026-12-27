"""Golden generators: today's behavior rendered to the committed files the CPU tier compares against, and the shared
regen-or-check CLI."""

from __future__ import annotations

import argparse
import logging
import operator
from collections.abc import Callable
from pathlib import Path


def regen_main(golden: Path, render: Callable[[], str], matches: Callable[[str, str], bool] = operator.eq) -> None:
    """``--regen`` rewrites ``golden``; without it, exit non-zero when the committed file differs from what today's
    code renders, as ``matches(committed, rendered)`` reads the two."""
    parser = argparse.ArgumentParser(description=f"Regenerate or check {golden.name} against today's code.")
    parser.add_argument("--regen", action="store_true", help="rewrite the golden instead of checking it")
    regen = parser.parse_args().regen
    # Host advisories fire once per config built and say nothing about the golden.
    logging.disable(logging.WARNING)
    try:
        text = render()
    finally:
        logging.disable(logging.NOTSET)
    if regen:
        golden.write_text(text, encoding="utf-8")
    elif not matches(golden.read_text(encoding="utf-8"), text):
        raise SystemExit(f"{golden} is stale against today's code; rerun with --regen for a deliberate change.")
