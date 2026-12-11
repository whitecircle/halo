"""The low-precision numerics a run trained under, written beside every save of a run that trains in low precision.
A resume under other numerics would go on training another function under the restored optimizer state, and an export
reads which activation operand its weights were trained against."""

from __future__ import annotations

import json
import os

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import LOWP_TRAINING_FILE
from halo.kernels.lowp.spec import LowpSpec

# The LowpSpec fields that change the function a forward computes, not only where it runs. The backend is one: under
# ``match`` the simulated experts quantize their activations to the weight's format, the native ones cast them to fp8.
LOWP_RECORD_FIELDS = ("precision", "activation_precision", "backend")


def lowp_record(lowp: LowpSpec) -> dict[str, str]:
    """``{"lowp_precision": ..., "lowp_activation_precision": ..., "lowp_backend": ...}`` as ``lowp`` sets them."""
    return {f"lowp_{name}": getattr(lowp, name) for name in LOWP_RECORD_FIELDS}


def write_lowp_record(lowp: LowpSpec, output_dir: str) -> None:
    """Write :data:`LOWP_TRAINING_FILE` into ``output_dir`` for a run that trains in low precision. A bf16 save writes
    none and removes one an earlier save left there, which would describe weights this save replaced. The caller writes
    on the save rank."""
    if not lowp.enabled:
        stale = os.path.join(output_dir, LOWP_TRAINING_FILE)
        if os.path.exists(stale):
            os.remove(stale)
        return
    with staged_file(output_dir, LOWP_TRAINING_FILE) as staged:
        staged.write_text(json.dumps(lowp_record(lowp), indent=2))


def read_lowp_record(path: str) -> dict[str, str]:
    """Parse a saved :data:`LOWP_TRAINING_FILE`, refusing one that does not hold every recorded field as a string."""
    with open(path) as handle:
        record = json.load(handle)
    wanted = [f"lowp_{name}" for name in LOWP_RECORD_FIELDS]
    if not isinstance(record, dict) or not all(isinstance(record.get(key), str) for key in wanted):
        raise ValueError(f"{path} does not record {', '.join(wanted)} as strings: {record!r}")
    return record


def recorded_lowp(checkpoint_dir: str) -> dict[str, str] | None:
    """The record beside ``checkpoint_dir``'s weights, or None where there is none (a bf16 run, or a save from before
    the record existed)."""
    path = os.path.join(checkpoint_dir, LOWP_TRAINING_FILE)
    return read_lowp_record(path) if os.path.isfile(path) else None


def reject_lowp_resume_mismatch(record: dict[str, str] | None, lowp: LowpSpec, checkpoint: str) -> None:
    """Raise when ``checkpoint`` trained under other low-precision numerics than ``lowp``. A checkpoint without a record
    trained in bf16 or predates it, and either is resumed as it is: under ``lowp_precision: bf16`` no record is
    written, so only a low-precision checkpoint can be told from it."""
    if record is None:
        return
    current = lowp_record(lowp)
    changed = [key for key in current if record.get(key) != current[key]]
    if not changed:
        return
    saved = ", ".join(f"{key}: {record.get(key)!r}" for key in changed)
    now = ", ".join(f"{key}: {current[key]!r}" for key in changed)
    raise ValueError(
        f"{checkpoint} trained with {saved}, and this run sets {now}: a resume would go on training a different "
        f"function under the restored optimizer state. Resume with the checkpoint's values, or start a new run from "
        f"its weights (model_name_or_path pointing at it, resume_from_checkpoint unset)."
    )
