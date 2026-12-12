#!/usr/bin/env python
"""``scripts/after_training/calibrate_lowp.py`` with ``calibration_gptq_format`` end to end on a tiny checkpoint, each
pass launched as a user launches it: the codes GPTQ writes do not depend on the layout, and the export reads them.

One GPTQ pass per layout of the family (``--family qwen3``: one rank and DP2; ``--family qwen3_moe``: EP1 on one rank
and EP2 on two), all under ``lowp_precision: bf16`` over the same rows. Every layout must write the same sites, each
with the same rows, partitions and expert count, and the export must read each layout's directory. The codes are held
to agree almost everywhere rather than bit for bit: a Hessian is a sum over tokens, which a DP2 reduce or an EP2
receive adds in another order, and a grouped GEMM rounds a token's activations by the tokens it groups it with, and
GPTQ carries a changed rounding along its row. Their agreement is reported, and every layout must round the same
experts. A MoE
pass at expert_parallel_size 1 on two ranks is refused, since each expert would see half its tokens on each rank.
The row runs this file as one process (``launcher="python"``), which starts the ranks.

    HALO_TEST_NPROC=2 python tests/gpu/kernels/test_lowp_gptq_layouts.py --family qwen3_moe
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from halo.checkpoint.tools.compressed_tensors_layout import COMPRESSED_TENSORS
from halo.checkpoint.tools.lowp_calibration import CALIBRATION_MANIFEST_FILE
from halo.checkpoint.tools.lowp_export import quantize_checkpoint
from halo.cli import build_launch_command
from halo.env import env_int
from tests.common.entry_scripts import CASES, run_launch
from tests.common.harness import gpu_test_main
from tests.common.models import QWEN3_0_6B
from tests.common.ports import free_port
from tests.common.rank_log import log
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MOE_FAMILIES, build_tiny_family_checkpoint
from tests.common.tokenizers import load_cached_tokenizer

SCRIPT = REPO_ROOT / "scripts" / "after_training" / "calibrate_lowp.py"
FAMILIES = {"qwen3": TINY_DENSE_FAMILY, "qwen3_moe": TINY_MOE_FAMILIES["qwen3_moe"]}
# (ranks, expert_parallel_size) per layout; the first is the reference the others are held to.
LAYOUTS = {
    "qwen3": {"one_rank": (1, 1), "dp2": (2, 1)},
    "qwen3_moe": {"ep1": (1, 1), "ep2": (2, 2)},
}
TINY_LAYERS = 2
ROWS = 16
FORMAT = "nvfp4"
# The share of codes two layouts must round alike. DP2 matched one rank exactly on Qwen3 (Dec 12). EP2 matched EP1 on
# 97.8% of a tiny Qwen3-MoE's codes, the same experts rounded: a grouped GEMM groups a token with other tokens per
# layout, so its bf16 activations round differently, and an expert that sees a few dozen tokens has a Hessian of low
# rank, along which GPTQ carries a changed rounding the length of its row.
MIN_CODE_AGREEMENT = 0.95

PARSER = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
PARSER.add_argument("--family", choices=sorted(FAMILIES), required=True)
ARGS = PARSER.parse_args()
NPROC = env_int("HALO_TEST_NPROC", 2)
if NPROC != 2:
    PARSER.error("the DP2 and EP2 layouts take exactly two ranks")


def _launch(scratch: Path, name: str, *, model: Path, dataset: Path, layout: tuple[int, int]):
    """One GPTQ pass of the tool into ``scratch/name``; returns ``(launch, output directory)``."""
    nproc, ep_size = layout
    output = scratch / name
    values = {
        "model_name_or_path": str(model),
        "dataset": str(dataset),
        "output_dir": str(output),
        "attn_implementation": "sdpa",
        "assistant_message_template": "<|im_start|>assistant\n",
        "max_length": 128,
        "per_device_eval_batch_size": 1,
        "seed": 42,
        "lowp_precision": "bf16",
        "expert_parallel_size": ep_size,
        "calibration_rows": ROWS,
        "calibration_seed": 0,
        "calibration_gptq_format": FORMAT,
        # The tiny rows reach each expert a few times; every expert reached is rounded.
        "calibration_gptq_min_tokens": 1,
    }
    config = scratch / f"{name}.yaml"
    config.write_text(json.dumps(values, indent=2) + "\n")
    argv = build_launch_command(SCRIPT, config, nproc=nproc, args=[], port=free_port() if nproc > 1 else None)
    log(f"{name}: GPTQ ({FORMAT}) on {nproc} rank(s), expert_parallel_size={ep_size}")
    return run_launch(argv), output


def _codes(output: Path, manifest: dict) -> dict[tuple[str, int], torch.Tensor]:
    """``{(site, expert): packed codes}`` over every rank file the pass wrote."""
    codes = {}
    for relative in manifest["gptq"]["files"]:
        tensors = load_file(output / relative)
        for key, experts in tensors.items():
            if not key.endswith(".experts"):
                continue
            site = key.removesuffix(".experts")
            for position, expert in enumerate(experts.tolist()):
                codes[(site, expert)] = tensors[f"{site}.weight_packed"][position]
    return codes


def _site_shapes(manifest: dict) -> dict:
    return {
        name: (site["kind"], site["groups"], site["rows"], site["columns"], tuple(site["partitions"]))
        for name, site in manifest["gptq"]["sites"].items()
    }


def _agreement(reference: dict, other: dict) -> float:
    """The share of nibbles two layouts wrote alike, over the experts both rounded."""
    same = total = 0
    for key in reference.keys() & other.keys():
        a, b = reference[key], other[key]
        nibbles = torch.stack([a & 0x0F, a >> 4]) == torch.stack([b & 0x0F, b >> 4])
        same += int(nibbles.sum())
        total += nibbles.numel()
    return same / total if total else 0.0


@gpu_test_main(prefix="lowp_gptq_layouts", partial_state=False, process_group=False)
def run(ctx):
    scratch = Path(ctx.output_dir)
    model, dataset = scratch / "model", scratch / "data"
    build_tiny_family_checkpoint(
        FAMILIES[ARGS.family],
        str(model),
        load_cached_tokenizer(QWEN3_0_6B),
        overrides={"num_hidden_layers": TINY_LAYERS},
    )
    CASES["sft"].rows().save_to_disk(str(dataset))
    layouts = LAYOUTS[ARGS.family]

    checks: dict[str, bool] = {}
    manifests: dict[str, dict] = {}
    codes: dict[str, dict] = {}
    for name, layout in layouts.items():
        launch, output = _launch(scratch, name, model=model, dataset=dataset, layout=layout)
        checks[f"{name}_pass_exits_cleanly"] = launch.returncode == 0
        checks[f"{name}_writes_its_manifest"] = (output / CALIBRATION_MANIFEST_FILE).is_file()
        if not checks[f"{name}_writes_its_manifest"]:
            return {"checks": checks}
        manifests[name] = json.loads((output / CALIBRATION_MANIFEST_FILE).read_text())
        codes[name] = _codes(output, manifests[name])
        checks[f"{name}_writes_a_file_per_rank"] = len(manifests[name]["gptq"]["files"]) == layout[0]

    reference_name, *others = layouts
    reference = manifests[reference_name]
    metrics = {
        "sites": len(reference["gptq"]["sites"]),
        "rounded_entries": len(codes[reference_name]),
        "clip_share": reference["gptq"]["clips"] / max(reference["gptq"]["elements"], 1),
    }
    checks |= {
        "every_layout_rounded_the_same_rows": len({m["rows"]["fingerprint"] for m in manifests.values()}) == 1,
        "every_layout_names_the_same_sites": all(
            _site_shapes(manifests[name]) == _site_shapes(reference) for name in others
        ),
        "the_reference_rounds_something": bool(codes[reference_name]),
    }
    for name in others:
        agreement = _agreement(codes[reference_name], codes[name])
        metrics[f"{name}_code_agreement"] = agreement
        metrics[f"{name}_entries_rounded_apart"] = len(codes[reference_name].keys() ^ codes[name].keys())
        checks[f"{name}_codes_agree_with_the_reference"] = agreement >= MIN_CODE_AGREEMENT
        checks[f"{name}_rounds_the_same_experts"] = codes[reference_name].keys() == codes[name].keys()

    # The export reads every layout's codes back.
    for name in layouts:
        out = scratch / f"export_{name}"
        quantize_checkpoint(
            str(model),
            str(out),
            FORMAT,
            export_format=COMPRESSED_TENSORS,
            rounding="gptq",
            gptq_dir=str(scratch / name),
        )
        record = json.loads((out / "quantization_config.json").read_text())["rounding"]
        checks[f"export_reads_{name}"] = record["method"] == "gptq" and record["rounded_modules"] > 0
        metrics[f"export_{name}_round_to_nearest_modules"] = record["round_to_nearest_modules"]

    if ARGS.family == "qwen3_moe":
        launch, refused = _launch(scratch, "dp2", model=model, dataset=dataset, layout=(2, 1))
        checks |= {
            "experts_on_several_ranks_are_refused": launch.returncode != 0
            and "expert_parallel_size 1 on 2 ranks" in launch.stdout,
            "refused_pass_writes_no_manifest": not (refused / CALIBRATION_MANIFEST_FILE).exists(),
        }
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
