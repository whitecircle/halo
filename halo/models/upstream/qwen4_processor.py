"""Qwen4's processor, registered at import under the release's ``processor_class``: its root names remote code needing
tiktoken and xgrammar, so ``AutoProcessor`` builds transformers' ``Qwen3VLProcessor``, the class transformers maps
``qwen4_moe`` to, over the release's image and video processor configs and the tokenizer in its compat subfolder."""

from transformers import (
    AutoImageProcessor,
    AutoProcessor,
    AutoTokenizer,
    AutoVideoProcessor,
    PretrainedConfig,
    Qwen3VLProcessor,
    Qwen4MoeConfig,
)

# Where the release ships the tokenizer and Jinja template transformers loads; its root holds the remote ones.
RELEASE_TOKENIZER_SUBFOLDER = "tokenizer-compat"


class Qwen4VLProcessor:
    """What ``AutoProcessor`` builds for the release's ``processor_class``. What it builds saves as a
    ``Qwen3VLProcessor`` with the compat tokenizer at the root, which stock transformers loads."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs) -> Qwen3VLProcessor:
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            subfolder=RELEASE_TOKENIZER_SUBFOLDER,
            # The subfolder holds no config.json, which an offline Hub cache cannot confirm absent.
            config=PretrainedConfig(),
            **kwargs,
        )
        return Qwen3VLProcessor(
            image_processor=AutoImageProcessor.from_pretrained(pretrained_model_name_or_path, **kwargs),
            tokenizer=tokenizer,
            video_processor=AutoVideoProcessor.from_pretrained(pretrained_model_name_or_path, **kwargs),
            chat_template=tokenizer.chat_template,
        )


# AutoProcessor resolves the release's processor_class by name among the registered classes before its remote code;
# transformers' own entry for the type is the Qwen3VLProcessor this builds.
AutoProcessor.register(Qwen4MoeConfig, Qwen4VLProcessor, exist_ok=True)
