"""Expose dataset Audio columns as their underlying bytes or paths."""

from copy import copy
from dataclasses import replace

from datasets import Audio, DatasetDict, LargeList, List
from datasets.fingerprint import Hasher

from halo.data.pipeline.map_cache_key import carry_cache_key
from halo.data.vlm_detection import VLM_AUDIO_COLUMN


def cast_audio_to_storage(dataset: DatasetDict) -> DatasetDict:
    """Disable decoding for single Audio features and lists of Audio without changing their Arrow storage."""
    cast = {}
    for name, split in dataset.items():
        feature = split.features.get(VLM_AUDIO_COLUMN)
        element = feature.feature if isinstance(feature, (List, LargeList)) else feature
        if not isinstance(element, Audio) or not element.decode:
            cast[name] = split
            continue
        storage = replace(element, decode=False)
        features = split.features.copy()
        features[VLM_AUDIO_COLUMN] = storage if feature is element else replace(feature, feature=storage)
        # A nested cast_column rewrites the split next to the source, although only schema metadata changed.
        derived = copy(split)
        derived._info = replace(split.info, features=features)
        metadata = (split.data.schema.metadata or {}) | features.arrow_schema.metadata
        derived._data = split.data.replace_schema_metadata(metadata)
        derived._fingerprint = Hasher.hash((split._fingerprint, features))
        cast[name] = carry_cache_key(split, derived, "audio-storage")
    return DatasetDict(cast)
