"""Media placeholder ids: the ones a model config names, and whether the composite it configures embeds a placeholder
as another id on a batch holding no media, where a decoder handed the raw ids embeds the placeholder's own row."""

# Composites whose forward embeds every media placeholder id as another id when the batch holds no media (id 0 on the
# Muse models, the text pad id on Gemma 4); every other composite embeds it with its own row. No config states which
# one a forward does.
_PLACEHOLDER_REPLACING_MODEL_TYPES = frozenset({"gemma4", "muse_glimmer", "muse_spark"})


def media_placeholder_ids(model_config) -> dict[int, str]:
    """``{token_id: config field}`` for each media placeholder id ``model_config``'s own level names."""
    return {
        token_id: field
        for field in ("image_token_id", "video_token_id", "audio_token_id", "image_token_index", "video_token_index")
        if isinstance(token_id := getattr(model_config, field, None), int)
    }


def replaces_media_placeholder_ids(model_config) -> bool:
    """Whether the forward of the model ``model_config`` configures embeds a media placeholder id as another id on a
    batch holding no media. Read off the config's own level alone: a composite's text config configures a decoder that
    embeds the ids it is handed."""
    return getattr(model_config, "model_type", None) in _PLACEHOLDER_REPLACING_MODEL_TYPES
