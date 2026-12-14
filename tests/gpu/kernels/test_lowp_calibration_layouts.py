#!/usr/bin/env python
"""``scripts/after_training/calibrate_lowp.py`` end to end on a tiny checkpoint, each pass launched as a user launches
it: the written input scales do not depend on the layout, and the loss report compares what it says it compares.

One calibration pass per layout of the family (``--family qwen3_moe``: EP1 on one rank, EP2 and DP2 on two, and EP2
with ``padding_free`` at eval batch 2; ``--family qwen3``: one rank and DP2), all under ``lowp_precision: fp4`` over the
same rows. Every layout must write the same sites, and every layout on the reference's attention kernel the same
``input_global_scale`` for each, bit for bit; the ``padding_free`` layout needs a varlen kernel, so its scale spread is
reported. The raw maxima and per-expert counts are not held equal: a token's bf16 activations may round differently
when a grouped GEMM groups it with other tokens, and a routing tie may then break the other way, so their spread
across the layouts is reported as metrics. What is held is each layout's bookkeeping: with no padded position and no
repeated row, a dense input sees every token of the rows once and an EP layer's projection sees each
``num_experts_per_tok`` times.

Then the export reads the reference pass back (``quantize_to_lowp --calibration``): every module it quantizes takes
the input scale of its own input, a dense projection its site's and an expert's projection its EP layer's at its
expert index, and the config declares the activations quantized (W4A4).

Then the loss report on two ranks: the source scored in bf16, the export's weights written by ``quantize_to_lowp``'s
``dequantized`` mode and scored in bf16 against that pass, and a baseline over other rows refused before the forward.
The row runs this file as one process (``launcher="python"``), which starts the ranks.

    HALO_TEST_NPROC=2 python tests/gpu/kernels/test_lowp_calibration_layouts.py --family qwen3_moe
"""

import argparse
import json
import math
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

from halo.checkpoint.tools.compressed_tensors_layout import COMPRESSED_TENSORS
from halo.checkpoint.tools.lowp_calibration import (
    CALIBRATION_MANIFEST_FILE,
    CALIBRATION_STATISTICS_FILE,
    DENSE_SITE,
    EXPERTS_SITE,
    INPUT_AMAX_SUFFIX,
    INPUT_GLOBAL_SCALE_KEY,
    INPUT_GLOBAL_SCALE_SUFFIX,
    INPUT_TOKENS_SUFFIX,
)
from halo.checkpoint.tools.lowp_export import quantize_checkpoint
from halo.cli import build_launch_command
from halo.env import env_int
from tests.common.entry_scripts import CASES, run_launch
from tests.common.harness import gpu_test_main
from tests.common.models import QWEN3_0_6B, TINY_QWEN3_MOE_CONFIG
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
    "qwen3_moe": {"ep1": (1, 1), "ep2": (2, 2), "ep2_padding_free": (2, 2), "dp2": (2, 1)},
}
# What a layout sets beside the shared config: two rows an eval batch, flattened into one, which only a varlen kernel
# reads.
LAYOUT_CONFIG = {
    "ep2_padding_free": {
        "padding_free": True,
        "per_device_eval_batch_size": 2,
        "attn_implementation": "flash_attention_2",
    },
}
TINY_LAYERS = 2
ROWS = 16
SEED = 0
TOP_K = TINY_QWEN3_MOE_CONFIG["num_experts_per_tok"]

PARSER = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
PARSER.add_argument("--family", choices=sorted(FAMILIES), required=True)
ARGS = PARSER.parse_args()
NPROC = env_int("HALO_TEST_NPROC", 2)
if NPROC != 2:
    PARSER.error("the EP2 and DP2 layouts take exactly two ranks")


def _site_shapes(sites: dict) -> dict:
    return {name: (site["kind"], site["groups"]) for name, site in sites.items()}


def _launch(scratch: Path, name: str, *, model: Path, dataset: Path, precision: str, layout: tuple[int, int], **extra):
    """One pass of the tool into ``scratch/name``; returns ``(launch, output directory)``."""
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
        "lowp_precision": precision,
        "expert_parallel_size": ep_size,
        "calibration_rows": ROWS,
        "calibration_seed": SEED,
        **extra,
    }
    config = scratch / f"{name}.yaml"
    # JSON is YAML 1.2, and its escapes keep the template's newline exact.
    config.write_text(json.dumps(values, indent=2) + "\n")
    argv = build_launch_command(SCRIPT, config, nproc=nproc, args=[], port=free_port() if nproc > 1 else None)
    log(f"{name}: lowp_precision={precision} on {nproc} rank(s), expert_parallel_size={ep_size}")
    return run_launch(argv), output


def _manifest(output: Path) -> dict:
    return json.loads((output / CALIBRATION_MANIFEST_FILE).read_text())


def _exported_tensors(directory: Path) -> dict[str, torch.Tensor]:
    return {
        key: tensor for shard in sorted(directory.glob("*.safetensors")) for key, tensor in load_file(shard).items()
    }


def _site_value(statistics: dict[str, torch.Tensor], module: str) -> torch.Tensor | None:
    """The scale the pass derived for ``module``'s input, read here by the sites' own naming: a dense projection's
    site is its name, an expert projection's is its EP layer's grouped projection (``gate_up_proj`` when the layer
    stores its GLU fused), indexed by expert."""
    expert = re.fullmatch(r"(?P<layer>.+)\.experts\.(?P<index>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)", module)
    if expert is None:
        return statistics.get(f"{module}{INPUT_GLOBAL_SCALE_SUFFIX}")
    fused = f"{expert['layer']}.gate_up_proj{INPUT_GLOBAL_SCALE_SUFFIX}"
    attr = "gate_up_proj" if expert["proj"] != "down_proj" and fused in statistics else expert["proj"]
    values = statistics.get(f"{expert['layer']}.{attr}{INPUT_GLOBAL_SCALE_SUFFIX}")
    return None if values is None else values[int(expert["index"])].reshape(1)


def _relative_spread(reference: torch.Tensor, other: torch.Tensor) -> float:
    return ((other - reference).abs() / reference.abs().clamp_min(torch.finfo(torch.float32).tiny)).max().item()


@gpu_test_main(prefix="lowp_calibration_layouts", partial_state=False, process_group=False)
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
    widest = list(layouts.values())[-1]

    checks: dict[str, bool] = {}
    manifests: dict[str, dict] = {}
    tensors: dict[str, dict[str, torch.Tensor]] = {}
    for name, layout in layouts.items():
        launch, output = _launch(
            scratch, name, model=model, dataset=dataset, precision="fp4", layout=layout, **LAYOUT_CONFIG.get(name, {})
        )
        checks[f"{name}_pass_exits_cleanly"] = launch.returncode == 0
        checks[f"{name}_writes_both_files"] = (output / CALIBRATION_MANIFEST_FILE).is_file() and (
            output / CALIBRATION_STATISTICS_FILE
        ).is_file()
        if not checks[f"{name}_writes_both_files"]:
            return {"checks": checks}
        manifests[name], tensors[name] = _manifest(output), load_file(output / CALIBRATION_STATISTICS_FILE)

    reference_name, *others = layouts
    reference, reference_manifest = tensors[reference_name], manifests[reference_name]
    sites = reference_manifest["sites"]
    row_tokens = reference_manifest["rows"]["tokens"]
    kinds = {site["kind"] for site in sites.values()}
    checks |= {
        "sites_are_the_family_kind": kinds == ({EXPERTS_SITE} if ARGS.family == "qwen3_moe" else {DENSE_SITE}),
        "every_layout_scored_the_same_rows": len({m["rows"]["fingerprint"] for m in manifests.values()}) == 1
        and row_tokens > 0,
        # Names, kinds and group counts: ``unreached`` is a raw statistic one routing flip can change.
        "every_layout_names_the_same_sites": all(
            _site_shapes(manifests[name]["sites"]) == _site_shapes(sites) for name in others
        ),
        "every_layout_writes_the_same_keys": all(set(tensors[name]) == set(reference) for name in others),
        "every_layout_ran_at_its_eval_batch": all(
            manifests[name]["layout"]["per_device_eval_batch_size"]
            == LAYOUT_CONFIG.get(name, {}).get("per_device_eval_batch_size", 1)
            for name in layouts
        ),
        "every_scale_is_a_finite_power_of_two": all(
            bool((torch.isfinite(scale) & (scale > 0) & (torch.log2(scale) == torch.log2(scale).round())).all())
            for key, scale in reference.items()
            if key.endswith(INPUT_GLOBAL_SCALE_SUFFIX)
        ),
    }
    if not checks["every_layout_writes_the_same_keys"]:
        return {"checks": checks}
    scale_keys = [key for key in reference if key.endswith(INPUT_GLOBAL_SCALE_SUFFIX)]
    amax_keys = [key for key in reference if key.endswith(INPUT_AMAX_SUFFIX)]
    token_keys = [key for key in reference if key.endswith(INPUT_TOKENS_SUFFIX)]
    seen_per_token = {DENSE_SITE: 1, EXPERTS_SITE: TOP_K}
    same_kernel = [name for name in others if "attn_implementation" not in LAYOUT_CONFIG.get(name, {})]
    checks |= {
        "written_scales_match_across_layouts": all(
            torch.equal(tensors[name][key], reference[key]) for name in same_kernel for key in scale_keys
        ),
        "every_input_saw_every_token_of_the_rows": all(
            int(layout_tensors[f"{site}{INPUT_TOKENS_SUFFIX}"].sum()) == row_tokens * seen_per_token[entry["kind"]]
            for layout_tensors in tensors.values()
            for site, entry in sites.items()
        ),
    }
    metrics = {
        "sites": len(sites),
        "row_tokens": row_tokens,
        "unreached_expert_inputs": sum(entry["unreached"] for entry in sites.values()),
    }
    for name in others:
        metrics[f"{name}_max_relative_amax_spread"] = max(
            _relative_spread(reference[key], tensors[name][key]) for key in amax_keys
        )
        metrics[f"{name}_max_token_count_spread"] = max(
            int((tensors[name][key] - reference[key]).abs().max()) for key in token_keys
        )
        metrics[f"{name}_eval_loss_spread"] = abs(manifests[name]["eval_loss"] - reference_manifest["eval_loss"])
        if name not in same_kernel:
            metrics[f"{name}_scales_differing"] = sum(
                not torch.equal(tensors[name][key], reference[key]) for key in scale_keys
            )

    # The export reads the reference pass back.
    w4a4 = scratch / "w4a4"
    quantize_checkpoint(
        str(model), str(w4a4), "nvfp4", export_format=COMPRESSED_TENSORS, calibration_dir=str(scratch / reference_name)
    )
    exported = _exported_tensors(w4a4)
    quantized = sorted(key.removesuffix(".weight_packed") for key in exported if key.endswith(".weight_packed"))
    written = {module: exported.get(f"{module}.{INPUT_GLOBAL_SCALE_KEY}") for module in quantized}
    config = json.loads((w4a4 / "config.json").read_text())["quantization_config"]
    checks |= {
        "export_quantizes_modules": bool(quantized),
        "export_writes_every_quantized_modules_input_scale": all(value is not None for value in written.values())
        and sum(key.endswith(f".{INPUT_GLOBAL_SCALE_KEY}") for key in exported) == len(quantized),
        "export_input_scales_are_their_inputs": all(
            value is not None and torch.equal(value, _site_value(reference, module))
            for module, value in written.items()
            if _site_value(reference, module) is not None
        )
        and all(_site_value(reference, module) is not None for module in quantized),
        "export_declares_quantized_activations": config["config_groups"]["group_0"]["input_activations"]["dynamic"]
        == "local",
    }
    metrics["exported_input_scales"] = len(quantized)

    # The loss report, on the widest layout.
    launch, bf16_dir = _launch(scratch, "bf16", model=model, dataset=dataset, precision="bf16", layout=widest)
    checks["bf16_pass_exits_cleanly"] = launch.returncode == 0
    checks["bf16_pass_scores_without_statistics"] = (bf16_dir / CALIBRATION_MANIFEST_FILE).is_file() and not (
        bf16_dir / CALIBRATION_STATISTICS_FILE
    ).exists()
    if not checks["bf16_pass_scores_without_statistics"]:
        return {"checks": checks, "metrics": metrics}
    bf16 = _manifest(bf16_dir)
    served = scratch / "served"
    quantize_checkpoint(str(model), str(served), "nvfp4", export_format=COMPRESSED_TENSORS, dequantized=True)
    launch, a16_dir = _launch(
        scratch,
        "a16",
        model=served,
        dataset=dataset,
        precision="bf16",
        layout=widest,
        calibration_baseline=str(bf16_dir),
    )
    checks["a16_pass_exits_cleanly"] = launch.returncode == 0
    if launch.returncode == 0:
        report = _manifest(a16_dir)
        baseline = report.get("baseline", {})
        w4a4_loss = manifests[list(layouts)[-1]]["eval_loss"]
        checks |= {
            "bf16_pass_scored_the_calibration_rows": bf16["rows"]["fingerprint"]
            == reference_manifest["rows"]["fingerprint"]
            and "sites" not in bf16,
            "report_names_its_baseline": baseline.get("dir") == str(bf16_dir)
            and baseline.get("eval_loss") == bf16["eval_loss"],
            "report_loss_increase_is_the_difference": math.isclose(
                baseline.get("loss_increase", math.nan), report["eval_loss"] - bf16["eval_loss"], abs_tol=1e-12
            ),
            # The dequantized weights are not the source's, and the simulated W4A4 forward also quantizes inputs.
            "quantized_weights_move_the_loss": report["eval_loss"] != bf16["eval_loss"],
            "quantized_inputs_move_the_loss": w4a4_loss != report["eval_loss"],
        }
        metrics |= {
            "bf16_eval_loss": bf16["eval_loss"],
            "a16_eval_loss": report["eval_loss"],
            "w4a4_simulated_eval_loss": w4a4_loss,
            "a16_loss_increase": baseline.get("loss_increase"),
        }
    launch, refused_dir = _launch(
        scratch,
        "other_rows",
        model=model,
        dataset=dataset,
        precision="bf16",
        layout=widest,
        calibration_seed=SEED + 1,
        calibration_baseline=str(bf16_dir),
    )
    checks |= {
        "baseline_over_other_rows_is_refused": launch.returncode != 0 and "scored other rows" in launch.stdout,
        "refused_pass_writes_nothing": not (refused_dir / CALIBRATION_MANIFEST_FILE).exists(),
    }
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
