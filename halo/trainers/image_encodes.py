"""Each image of a multimodal model's batch encoded once. Hooks on the multimodal model below the root swap its
``pixel_values`` for ``mm_encoder_outputs``: the batch's distinct images encoded once each and indexed into slot order,
or the features a policy pass over the same batch produced, for the reference scored with the adapters off where every
adapter sits in the language model or the head. A family that cannot take or return the features, or holds them in
another layout, encodes every row's images as before."""

import inspect
import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils.other import AuxiliaryTrainingWrapper
from torch import nn
from transformers.utils import ModelOutput

from halo.data.vlm_render import IMAGE_LIST_SIZES_KEY, IMAGE_SLOTS_KEY
from halo.models.introspection.module_tree import find_module_path, hidden_state_backbone
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


_ADAPTER_LAYERS = (BaseTunerLayer, AuxiliaryTrainingWrapper)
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


def _log(message: str) -> None:
    if is_global_main_process():
        logger.info(message)


def _image_count(features: ModelOutput) -> int | None:
    """The images ``features`` holds where each is an entry :func:`_in_slot_order` can index: ``pooler_output`` a
    sequence of per-image tensors or one tensor stacked over images, each ``deepstack_features`` layer a sequence as
    long. ``None`` for any other layout."""
    pooler = getattr(features, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        count = pooler.size(0)
    elif isinstance(pooler, (tuple, list)) and all(isinstance(entry, torch.Tensor) for entry in pooler):
        count = len(pooler)
    else:
        return None
    for layer in getattr(features, "deepstack_features", None) or []:
        if not (isinstance(layer, (tuple, list)) and len(layer) == count):
            return None
    return count


def _holds_token_sequences(features: ModelOutput) -> bool:
    """Whether an entry of ``features`` holds more than one feature vector. Where each holds one, an entry per image
    and an entry per image token count alike."""
    pooler = features.pooler_output
    if isinstance(pooler, torch.Tensor):
        return math.prod(pooler.shape[1:-1]) > 1
    return any(math.prod(entry.shape[:-1]) > 1 for entry in pooler)


def _holds_single_images(unique: dict[str, torch.Tensor]) -> bool:
    """Whether each distinct list holds one image, where an entry per row and an entry per image are the same."""
    return bool((unique[IMAGE_LIST_SIZES_KEY] == 1).all())


def _in_slot_order(features: ModelOutput, slots: list[int]) -> ModelOutput:
    """``features`` of the distinct images, one entry per slot. The other fields are dropped, so a forward reading one
    fails instead of taking the distinct images' order."""
    pooler = features.pooler_output
    fields = {
        "pooler_output": pooler[slots] if isinstance(pooler, torch.Tensor) else type(pooler)(pooler[i] for i in slots)
    }
    if getattr(features, "deepstack_features", None) is not None:
        fields["deepstack_features"] = [type(layer)(layer[i] for i in slots) for layer in features.deepstack_features]
    return type(features)(**fields)


class ImageEncodes:
    """Hooks on the multimodal model below the root. Inside :meth:`encoding`, the next forward over ``pixel_values``
    encodes the batch's distinct images once and takes them in slot order. :meth:`recording` keeps each forward's image
    features beside the shape of its ``pixel_values``, and :meth:`replaying` hands them, in order, to the next pass's
    forwards. Order and shape match the forwards, not tensor identity: FSDP2 casts ``pixel_values`` to a new tensor on
    every forward. The first image forward shows whether the family returns its features. A forward given distinct
    images probes whether they can be indexed: lists of one image each show only that the family returns an entry per
    row or per image, which index alike there, so a batch holding a longer list probes again, as does one with as many
    rows as images or one whose every entry holds a single vector, which an entry per image token gives too. Until a probe settles it, and while dropout runs in the image path, the forwards encode every row's
    images."""

    def __init__(self, multimodal_model: nn.Module, image_path: list[nn.Module], *, reuses: bool):
        self._image_path = image_path
        self._reuses = reuses
        self._pixel_position = list(inspect.signature(multimodal_model.forward).parameters).index("pixel_values")
        self._encoder_inputs = set(inspect.signature(multimodal_model.get_image_features).parameters)
        self._unique: dict[str, torch.Tensor] | None = None
        self._kept: list[tuple[torch.Size, ModelOutput]] = []
        self._handed: ModelOutput | None = None
        self._pixel_shape: torch.Size | None = None
        self._probe: dict[str, torch.Tensor] | None = None
        self._returns_features: bool | None = None
        self._indexes_features: bool | None = None
        self._indexes_single_images = False
        self._recording = False
        self._replaying = False
        multimodal_model.register_forward_pre_hook(self._swap_pixels_for_features, with_kwargs=True)
        multimodal_model.register_forward_hook(self._keep_features, with_kwargs=True)

    @property
    def uses_unique_images(self) -> bool:
        """``False`` once a forward showed the family's features cannot take the distinct images."""
        return self._indexes_features is not False

    @contextmanager
    def encoding(self, unique_images: dict[str, torch.Tensor]) -> Iterator[None]:
        """``unique_images`` are the collator's distinct images of the batch the block forwards once."""
        self._unique = unique_images
        try:
            yield
        finally:
            unused, self._unique = self._unique, None
        if unused is not None:
            raise RuntimeError(
                "A batch's distinct images reached no forward over its pixel_values: the block forwarded no image "
                "batch through the hooked multimodal model. Score the batch through the policy, with its pixel_values."
            )

    @contextmanager
    def recording(self) -> Iterator[None]:
        """Keeps nothing while dropout runs in the image path, as the next pass's encode would then differ."""
        self._kept = []
        self._recording = self._reuses and self._returns_features is not False and not self._drops_in_image_path()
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
        pixel_values = kwargs.get("pixel_values")
        # A forward that raised skipped its post-hook, so its state is cleared here, not there.
        self._pixel_shape = None if pixel_values is None else pixel_values.shape
        self._handed = None
        self._probe = None
        replays = self._replaying and bool(self._kept)
        if not replays and self._unique is None:
            return None
        if len(args) > self._pixel_position:
            raise RuntimeError(
                f"{type(module).__name__} took its pixel_values by position while its image features come from "
                "elsewhere, and they replace pixel_values only as a keyword. Pass pixel_values by keyword."
            )
        if pixel_values is None:
            return None
        unique, self._unique = self._unique, None
        if replays:
            shape, features = self._kept.pop(0)
            if pixel_values.shape != shape:
                raise RuntimeError(
                    f"A reference forward over pixel_values of shape {tuple(pixel_values.shape)} reached the image "
                    f"features of a policy forward over {tuple(shape)}: the two passes split the batch differently. "
                    "Score both passes through the same scorer with the same batch."
                )
        elif self._indexes(unique) and not self._drops_in_image_path():
            features = self._encode_unique(module, unique, pixel_values.dtype)
        else:
            if self._indexes_features is None and self._returns_features is not False:
                self._probe = unique
            return None
        self._handed = features
        kwargs = {key: value for key, value in kwargs.items() if key != "pixel_values"}
        return args, {**kwargs, "mm_encoder_outputs": {"image": features}}

    def _drops_in_image_path(self) -> bool:
        return any(module.training and _uses_dropout(module) for module in self._image_path)

    def _indexes(self, unique: dict[str, torch.Tensor]) -> bool:
        if self._indexes_features is not None:
            return self._indexes_features
        return self._indexes_single_images and _holds_single_images(unique)

    def _encode_unique(self, module, unique: dict[str, torch.Tensor], dtype: torch.dtype) -> ModelOutput:
        """``unique``'s floating tensors take the dtype the forward's own ``pixel_values`` were cast to."""
        slots = unique[IMAGE_SLOTS_KEY].tolist()
        inputs = {
            key: value.to(dtype) if value.is_floating_point() else value
            for key, value in unique.items()
            if key in self._encoder_inputs
        }
        features = module.get_image_features(**inputs, return_dict=True)
        if _image_count(features) != len(set(slots)):
            raise RuntimeError(
                f"{type(module).__name__}.get_image_features returned {_image_count(features)} images' features for "
                f"{len(set(slots))} distinct images, though the batch's own forward held one entry per image: the "
                "distinct images reached the encoder in another layout than the batch's."
            )
        return _in_slot_order(features, slots)

    def _keep_features(self, module, args, kwargs, output):
        shape, self._pixel_shape = self._pixel_shape, None
        handed, self._handed = self._handed, None
        probe, self._probe = self._probe, None
        if shape is None:
            return
        features = getattr(output, "image_outputs", None)
        if handed is not None and features is not handed:
            raise RuntimeError(
                f"{type(module).__name__} took image features as mm_encoder_outputs and did not return them as "
                "image_outputs, so its forward may have read the image placeholders as text. Its forward does not "
                "read mm_encoder_outputs as transformers' families do; build_image_encodes has to keep this family on "
                "the pixel_values path."
            )
        if self._returns_features is None:
            self._returns_features = features is not None
            if features is None:
                self._indexes_features = False
                _log(
                    f"Every row's images are encoded, the reference's too: {type(module).__name__} returns no "
                    "image_outputs."
                )
        if features is None:
            return
        if probe is not None:
            images = probe[IMAGE_SLOTS_KEY].numel()
            input_ids = kwargs.get("input_ids")
            if _image_count(features) != images:
                self._indexes_features = False
                _log(
                    f"Every row's images are encoded: {type(module).__name__}'s image_outputs hold no entry per image."
                )
            # One vector per entry, as from images of one token each, counts an entry per token alike: a later batch
            # decides.
            elif _holds_token_sequences(features):
                if _holds_single_images(probe):
                    self._indexes_single_images = True
                # As many rows as images, text-only rows among them, count an entry per row alike: a later batch
                # decides.
                elif input_ids is not None and input_ids.size(0) != images:
                    self._indexes_features = True
        if self._recording:
            self._kept.append((shape, features))


def build_image_encodes(model: nn.Module, *, reference_reads_policy: bool) -> ImageEncodes | None:
    """Installs the hooks where the multimodal model takes ``mm_encoder_outputs``, else logs on global rank 0 that every
    row's images are encoded and returns ``None``. With ``reference_reads_policy``, a reference scored with the
    adapters off takes the policy's features where every adapter sits in the language model or the head, none on the
    input embeddings. ``model`` is the unwrapped policy, adapters included. Reads the module tree and signatures only,
    so every rank reaches the same verdict."""
    multimodal_model = hidden_state_backbone(model)
    takes_features = (
        multimodal_model is not None
        and "mm_encoder_outputs" in inspect.signature(multimodal_model.forward).parameters
        and hasattr(multimodal_model, "get_image_features")
    )
    if not takes_features:
        _log(
            "Every row's images are encoded, the reference's too: "
            f"{type(multimodal_model).__name__} takes no mm_encoder_outputs."
        )
        return None
    _log("A micro-batch encodes each of its distinct images once.")
    image_path = _named_image_path(model, multimodal_model)
    adapted = next((name for name, module in image_path or [] if isinstance(module, _ADAPTER_LAYERS)), None)
    embeddings = multimodal_model.get_input_embeddings()
    # Apertus 1.5 embeds its image tokens with the language model's input embeddings.
    if adapted is None and any(isinstance(module, _ADAPTER_LAYERS) for module in embeddings.modules()):
        adapted = find_module_path(model, embeddings)
    reuses = reference_reads_policy and image_path is not None and adapted is None
    if reuses:
        _log("The reference takes the policy's image features and skips the image encoder.")
    elif reference_reads_policy and image_path is None:
        _log(
            "The reference encodes the images again: "
            f"{type(multimodal_model).__name__} names no language model apart from itself."
        )
    elif reference_reads_policy:
        _log(
            f"The reference encodes the images again: an adapter sits on {adapted}, which the image features can "
            "pass through, and the reference turns it off."
        )
    return ImageEncodes(multimodal_model, [module for _, module in image_path or []], reuses=reuses)
