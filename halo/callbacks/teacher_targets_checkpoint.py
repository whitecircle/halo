"""The cached teacher targets' pin in every checkpoint of a run trained from them, carried in the
``trainer_state.json`` a save publishes last, and read back for a resume to hold the live cache to."""

from transformers import TrainerCallback
from transformers.trainer_callback import ExportableState

from halo.checkpoint.reading import find_saved_callback_args


class TeacherTargetsCheckpointCallback(TrainerCallback, ExportableState):
    """Exports ``pin`` (``TeacherTargets.pin``) as its state, which the base save writes into each checkpoint's
    ``trainer_state.json`` under ``stateful_callbacks``: a checkpoint complete by that file holds it."""

    def __init__(self, pin: dict):
        self.pin = pin

    def state(self) -> dict:
        return {"args": {"pin": self.pin}, "attributes": {}}


def find_saved_teacher_targets(checkpoint: str) -> dict | None:
    """The pin ``checkpoint``'s ``trainer_state.json`` carries; ``None`` when it carries none or is absent."""
    saved = find_saved_callback_args(checkpoint, TeacherTargetsCheckpointCallback.__name__)
    return None if saved is None else saved["pin"]
