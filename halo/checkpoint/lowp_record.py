"""The low-precision numerics a run trained under, written beside every save of a run that trains in low precision.
A resume under other numerics would go on training another function under the restored optimizer state, and an export
reads which activation operand its weights were trained against."""

from __future__ import annotations

import json
import os
from dataclasses import fields
from typing import TYPE_CHECKING

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import LOWP_TRAINING_FILE
from halo.kernels.lowp.spec import LowpSpec

if TYPE_CHECKING:
    from halo.distributed.parallelism_config import ParallelismConfig

# Every LowpSpec field changes what a run trains: the formats and the backend the numerics (under ``match`` the
# simulated experts quantize their activations to the weight's format, the native ones cast them to fp8), the apply and
# keep fields which layers they reach, and the backward precision the gradients.
LOWP_RECORD_FIELDS = tuple(field.name for field in fields(LowpSpec))
# The expert backend picks which native kernels run: DeepGEMM's (activations per 1x128, fp8 weights per 128x128) under
# deepep, MoK's MXFP8 ones (1x32 blocks on both operands) under mok. A simulated run computes the same function on either.
MOE_BACKEND_KEY = "moe_backend"
LowpRecordValue = str | bool | int


def lowp_record(lowp: LowpSpec, moe_backend: str) -> dict[str, LowpRecordValue]:
    """``{"lowp_<field>": value}`` for every :data:`LOWP_RECORD_FIELDS` as ``lowp`` sets it, and the run's
    ``moe_backend``."""
    return {**{f"lowp_{name}": getattr(lowp, name) for name in LOWP_RECORD_FIELDS}, MOE_BACKEND_KEY: moe_backend}


def write_lowp_record(parallelism_config: ParallelismConfig, output_dir: str) -> None:
    """Write :data:`LOWP_TRAINING_FILE` into ``output_dir`` for a run that trains in low precision. A bf16 save writes
    none and removes one an earlier save left there, which would describe weights this save replaced. The caller writes
    on the save rank."""
    lowp = parallelism_config.lowp
    if not lowp.enabled:
        stale = os.path.join(output_dir, LOWP_TRAINING_FILE)
        if os.path.exists(stale):
            os.remove(stale)
        return
    with staged_file(output_dir, LOWP_TRAINING_FILE) as staged:
        staged.write_text(json.dumps(lowp_record(lowp, parallelism_config.moe_backend), indent=2))


def read_lowp_record(path: str) -> dict[str, LowpRecordValue]:
    """Parse a saved :data:`LOWP_TRAINING_FILE`, refusing one that does not hold every recorded field at the type
    :class:`LowpSpec` gives it, and ``moe_backend`` as a string (a bool is no int here)."""
    with open(path) as handle:
        record = json.load(handle)
    wanted = lowp_record(LowpSpec(), "deepep")
    if not isinstance(record, dict) or not all(type(record.get(key)) is type(value) for key, value in wanted.items()):
        raise ValueError(f"{path} does not record {', '.join(wanted)} at their types: {record!r}")
    return record


def recorded_lowp(checkpoint_dir: str) -> dict[str, LowpRecordValue] | None:
    """The record beside ``checkpoint_dir``'s weights, or None where there is none (a bf16 run, or a save from before
    the record existed)."""
    path = os.path.join(checkpoint_dir, LOWP_TRAINING_FILE)
    return read_lowp_record(path) if os.path.isfile(path) else None


def reject_lowp_resume_mismatch(
    record: dict[str, LowpRecordValue] | None, parallelism_config: ParallelismConfig, checkpoint: str
) -> None:
    """Raise when ``checkpoint`` trained under other low-precision numerics than ``parallelism_config`` sets: another
    ``lowp_*`` value, or, where both sides run the native kernels, another ``moe_backend``. A checkpoint without a
    record trained in bf16 or predates it, and either is resumed as it is: under ``lowp_precision: bf16`` no record is
    written, so only a low-precision checkpoint can be told from it."""
    if record is None:
        return
    current = lowp_record(parallelism_config.lowp, parallelism_config.moe_backend)
    both_native = record.get("lowp_backend") == current["lowp_backend"] == "native"
    changed = [key for key in current if record.get(key) != current[key] and (key != MOE_BACKEND_KEY or both_native)]
    if not changed:
        return
    saved = ", ".join(f"{key}: {record.get(key)!r}" for key in changed)
    now = ", ".join(f"{key}: {current[key]!r}" for key in changed)
    raise ValueError(
        f"{checkpoint} trained with {saved}, and this run sets {now}: a resume would go on training a different "
        f"function under the restored optimizer state. Resume with the checkpoint's values, or start a new run from "
        f"its weights (model_name_or_path pointing at it, resume_from_checkpoint unset)."
    )
