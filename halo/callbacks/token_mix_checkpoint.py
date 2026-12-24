"""The token mix's fingerprint in every checkpoint of a ``token_sources`` run, carried in the ``trainer_state.json`` a
save publishes last, and read back for a resume to hold the live mix to."""

from transformers import TrainerCallback
from transformers.trainer_callback import ExportableState

from halo.checkpoint.reading import find_saved_callback_args


class TokenMixCheckpointCallback(TrainerCallback, ExportableState):
    """Exports ``fingerprint`` (``TokenMix.fingerprint``) as its state, which the base save writes into each
    checkpoint's ``trainer_state.json`` under ``stateful_callbacks``: a checkpoint complete by that file holds it."""

    def __init__(self, fingerprint: dict):
        self.fingerprint = fingerprint

    def state(self) -> dict:
        return {"args": {"fingerprint": self.fingerprint}, "attributes": {}}


def find_saved_token_mix(checkpoint: str) -> dict | None:
    """The fingerprint ``checkpoint``'s ``trainer_state.json`` carries; ``None`` when it carries none or is absent."""
    saved = find_saved_callback_args(checkpoint, TokenMixCheckpointCallback.__name__)
    return None if saved is None else saved["fingerprint"]
