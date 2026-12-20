"""Compare Reddit latent and factor DPO edits against an unedited seed."""

import argparse
import json
from pathlib import Path

from halo.entrypoints.reddit_dpo import run_experiment
from halo.models.latent_adapter import DEFAULT_THETA_REPO
from halo.trainers.latent_edit import DEFAULT_EDIT_LR
from halo.trainers.lora_edit import GD_LR


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True, help="New directory for adapters and results")
    parser.add_argument("--merged-shared", type=Path, required=True)
    parser.add_argument("--seed-adapter", type=Path, required=True)
    parser.add_argument("--theta-repo", default=DEFAULT_THETA_REPO)
    parser.add_argument("--embed-model", type=Path, required=True, help="Local LAPE embedding model directory")
    parser.add_argument("--skywork-url", required=True)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--latent-lr", type=float, default=DEFAULT_EDIT_LR)
    parser.add_argument("--factor-lr", type=float, default=GD_LR)
    parser.add_argument("--beta", type=float, default=1.0)
    print(json.dumps(run_experiment(**vars(parser.parse_args(argv)))))


if __name__ == "__main__":
    main()
