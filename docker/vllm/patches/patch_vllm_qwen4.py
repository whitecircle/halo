"""Source edits that serve Qwen4 (``qwen4_moe``) on the release tag's Qwen3.8-Flash-Next implementation, applied at its
build through ``engine_source_patch``. transformers generates Qwen4's classes as renamed copies of Flash-Next's, and the
base's transformers maps no ``qwen4_moe``, so the config parser reads the release as the Flash-Next config it is, under
Flash-Next's model types and architecture: every choice the engine keys on either is then the one Flash-Next takes. The
registry also takes the released name, as upstream vLLM registers it.

python3 patch_vllm_qwen4.py            # patch the installed vllm in place
python3 patch_vllm_qwen4.py --verify   # assert the post-images only
"""

import pathlib

from engine_source_patch import Edit, main

_NEXT_BRANCH = "        elif model_type in _ARCHITECTURE_TO_MODEL_TYPE.values():\n"
_QWEN4_BRANCH = """        elif model_type == "qwen4_moe":
            # patched (halo): Qwen4's release read as the Flash-Next composite it renames.
            from transformers import Qwen4ExpConfig

            for section, sub_config in Qwen4ExpConfig.sub_configs.items():
                if section in config_dict:
                    config_dict[section]["model_type"] = sub_config.model_type
            config_dict["model_type"] = Qwen4ExpConfig.model_type
            config_dict["architectures"] = [
                name.replace("Qwen4Moe", "Qwen4Exp", 1)
                for name in config_dict.get("architectures") or ()
            ]
            kwargs.setdefault("name_or_path", str(model))
            config = Qwen4ExpConfig.from_dict(config_dict, **kwargs)
"""
_FLASH_NEXT_ENTRY = """    "Qwen4ExpForConditionalGeneration": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    ),
"""
_QWEN4_ENTRY = """    "Qwen4MoeForConditionalGeneration": (  # patched (halo)
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    ),
"""

EDITS = (
    Edit(
        "transformers_utils/config.py",
        _NEXT_BRANCH,
        _QWEN4_BRANCH + _NEXT_BRANCH,
        "qwen4_moe config read as Flash-Next's",
    ),
    Edit(
        "model_executor/models/registry.py",
        _FLASH_NEXT_ENTRY,
        _FLASH_NEXT_ENTRY + _QWEN4_ENTRY,
        "Qwen4MoeForConditionalGeneration registered on the Flash-Next model",
    ),
)


def reject_unpatched_twin(root: pathlib.Path) -> None:
    """No upstream entry of its own for the released name: once vLLM ships one, this edit is redundant."""
    registry = (root / "model_executor/models/registry.py").read_text(encoding="utf-8")
    if registry.count('"Qwen4MoeForConditionalGeneration"') != 1:
        raise SystemExit("vLLM registers Qwen4MoeForConditionalGeneration itself — upstream changed, drop this edit")


if __name__ == "__main__":
    main("vllm", EDITS, reject_unpatched_twin)
