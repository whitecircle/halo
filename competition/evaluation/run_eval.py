"""Clean-checkout wrapper for messagecheck_evaluate.py: one command the judges rerun on the base model and ours.

Accepts an HF Hub ID or local path for the base model and an optional adapter,
defaults to the 16-case development set so the rerun stays inside the
reproduce budget (the full held-out results live in submission.yaml section 3).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parent
REPO_ROOT = ARTIFACTS.parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF Hub repo ID or local base-model path")
    parser.add_argument("--adapter", default=None, help="Optional PEFT adapter path or Hub repo")
    parser.add_argument("--cases", choices=["heldout", "dev"], default="dev")
    parser.add_argument("--system", choices=["task", "neutral"], default="task")
    parser.add_argument("--seeds", nargs=3, type=int, default=[17, 43, 101])
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    command = [
        sys.executable,
        "-m",
        "competition.evaluation.messagecheck_evaluate",
        "--model",
        args.model,
        "--adapter",
        args.adapter or "",
        "--cases",
        args.cases,
        "--system",
        args.system,
        "--seeds",
        *(str(seed) for seed in args.seeds),
        "--output-dir",
        str(args.output_dir.expanduser().resolve()),
    ]
    return subprocess.run(command, cwd=REPO_ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
