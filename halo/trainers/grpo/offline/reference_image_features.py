"""The image features a reference scored with the adapters off takes from the policy pass over the same batch, so its
forward skips the image encoder. They match only where every adapter and saved module sits in the language model or the
head and no dropout runs in the image path, the multimodal model outside its language model, in the policy pass."""

import inspect
import logging
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils.other import AuxiliaryTrainingWrapper
from torch import nn
from transformers.utils import ModelOutput

from halo.models.introspection.module_tree import hidden_state_backbone
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


_DROPOUT_LAYERS = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)
# Float rates transformers' attention, MLP and stochastic-depth modules hold instead of a dropout layer.
_DROPOUT_RATE_ATTRS = (
    "attention_dropout",
    "attn_pdrop",
    "hidden_dropout",
    "resid_pdrop",
    "dropout",
    "drop_prob",
    "layerdrop",
)


def _uses_dropout(module: nn.Module) -> bool:
    if isinstance(module, _DROPOUT_LAYERS):
        return module.p > 0
    return any(isinstance(rate := getattr(module, name, None), float) and rate > 0 for name in _DROPOUT_RATE_ATTRS)


def _within(name: str, prefix: str) -> bool:
    return not prefix or name == prefix or name.startswith(f"{prefix}.")


def _named_image_path(model: nn.Module, multimodal_model: nn.Module) -> list[tuple[str, nn.Module]] | None:
    """The modules of ``multimodal_model`` outside its language model, by their full names in ``model``: every module
    ``get_image_features`` can run, whatever the family names its towers, projectors and connectors. ``None`` where the
    multimodal model names no language model apart from itself."""
    names = {id(module): name for name, module in model.named_modules()}
    language_model = names.get(id(multimodal_model.get_decoder()))
    root = names[id(multimodal_model)]
    if language_model is None or language_model == root:
        return None
    return [
        (name, module)
        for name, module in model.named_modules()
        if _within(name, root) and not _within(name, language_model)
    ]


def _log_second_encode(reason: str) -> None:
    if is_global_main_process():
        logger.info(f"The reference encodes the images again: {reason}.")


class ReferenceImageFeatures:
    """Hooks on the multimodal model below the root: :meth:`recording` keeps each policy forward's image features
    beside the shape of its ``pixel_values``, and :meth:`replaying` hands them, in order, to the reference forwards as
    ``mm_encoder_outputs``. Order and shape match the forwards, not tensor identity: FSDP2 casts ``pixel_values`` to a
    new tensor on every forward. A family whose forward returns no ``image_outputs`` keeps the second encode from its
    first image forward on."""

    def __init__(self, multimodal_model: nn.Module, image_path: list[nn.Module]):
        self._image_path = image_path
        self._pixel_position = list(inspect.signature(multimodal_model.forward).parameters).index("pixel_values")
        self._kept: list[tuple[torch.Size, ModelOutput]] = []
        self._handed: ModelOutput | None = None
        self._returns_features = True
        self._recording = False
        self._replaying = False
        multimodal_model.register_forward_pre_hook(self._swap_pixels_for_features, with_kwargs=True)
        multimodal_model.register_forward_hook(self._keep_features, with_kwargs=True)

    @contextmanager
    def recording(self) -> Iterator[None]:
        """Keeps nothing while dropout runs in the image path, as the reference's encode would then differ."""
        self._kept = []
        self._recording = self._returns_features and not any(
            module.training and _uses_dropout(module) for module in self._image_path
        )
        try:
            yield
        finally:
            self._recording = False

    @contextmanager
    def replaying(self) -> Iterator[None]:
        self._replaying = True
        try:
            yield
        finally:
            self._replaying = False
            self._handed = None
            unused = len(self._kept)
            self._kept = []
        if unused:
            raise RuntimeError(
                f"The policy pass kept the image features of {unused} forward(s) that no reference forward read: the "
                "reference pass forwarded fewer image batches than the policy pass over the same rows. Score both "
                "passes through the same scorer with the same batch."
            )

    def _swap_pixels_for_features(self, module, args, kwargs):
        if not self._replaying or not self._kept:
            return None
        if len(args) > self._pixel_position:
            raise RuntimeError(
                f"{type(module).__name__} took its pixel_values by position while the reference reads the policy's "
                "image features, which replace pixel_values only as a keyword. Pass pixel_values by keyword."
            )
        pixel_values = kwargs.get("pixel_values")
        if pixel_values is None:
            return None
        shape, features = self._kept.pop(0)
        if pixel_values.shape != shape:
            raise RuntimeError(
                f"A reference forward over pixel_values of shape {tuple(pixel_values.shape)} reached the image "
                f"features of a policy forward over {tuple(shape)}: the two passes split the batch differently. Score "
                "both passes through the same scorer with the same batch."
            )
        self._handed = features
        kwargs = {key: value for key, value in kwargs.items() if key != "pixel_values"}
        return args, {**kwargs, "mm_encoder_outputs": {"image": features}}

    def _keep_features(self, module, args, kwargs, output):
        if self._handed is not None:
            handed, self._handed = self._handed, None
            if getattr(output, "image_outputs", None) is not handed:
                raise RuntimeError(
                    f"{type(module).__name__} took the policy's image features as mm_encoder_outputs and did not return "
                    "them as image_outputs, so its forward may have read the image placeholders as text. Its forward "
                    "does not read mm_encoder_outputs as transformers' families do; build_reference_image_features "
                    "has to keep this family on the second encode."
                )
            return
        if not self._recording or kwargs.get("pixel_values") is None:
            return
        features = getattr(output, "image_outputs", None)
        if features is None:
            self._returns_features = self._recording = False
            _log_second_encode(f"{type(module).__name__} returns no image_outputs")
            return
        self._kept.append((kwargs["pixel_values"].shape, features))


def build_reference_image_features(model: nn.Module) -> ReferenceImageFeatures | None:
    """Installs the hooks where the reference's encode would repeat the policy's, else logs on global rank 0 why the
    reference encodes the images again and returns ``None``. ``model`` is the unwrapped policy, adapters included. Reads
    the module tree and signatures only, so every rank reaches the same verdict."""
    multimodal_model = hidden_state_backbone(model)
    if multimodal_model is None or "mm_encoder_outputs" not in inspect.signature(multimodal_model.forward).parameters:
        _log_second_encode(f"{type(multimodal_model).__name__} takes no mm_encoder_outputs")
        return None
    image_path = _named_image_path(model, multimodal_model)
    adapted = next(
        (name for name, module in image_path or [] if isinstance(module, (BaseTunerLayer, AuxiliaryTrainingWrapper))),
        None,
    )
    if image_path is None:
        reason = f"{type(multimodal_model).__name__} names no language model apart from itself"
    elif adapted is not None:
        reason = f"an adapter sits on {adapted}, outside the language model, and the reference turns it off"
    else:
        if is_global_main_process():
            logger.info("The reference takes the policy's image features and skips the image encoder.")
        return ReferenceImageFeatures(multimodal_model, [module for _, module in image_path])
    _log_second_encode(reason)
    return None
