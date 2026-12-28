"""The LoRA sync's retention check only means something when the merged tensors together outweigh the largest one twice
(``retention_check_discriminates``). A family whose release dims put nearly every LoRA'd byte in one layer needs a deeper
tiny model for that, which ``PREMISE_OVERRIDES`` supplies."""

import pytest
import torch

from tests.common.adapters import mixer_linear_leaves
from tests.common.lora_sync_exactness import PREMISE_OVERRIDES
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def _whole_and_largest_bytes(family: str, overrides: dict | None) -> tuple[int, int]:
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES[family], overrides=overrides)
    leaves = set(mixer_linear_leaves(model))
    sizes = [
        module.weight.numel() * 2
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in leaves and "visual" not in name
    ]
    return sum(sizes), max(sizes)


@pytest.mark.parametrize("family", ["glm5_next"])
def test_override_restores_the_premise_the_family_lacks_without_it(family: str) -> None:
    whole, largest = _whole_and_largest_bytes(family, PREMISE_OVERRIDES[family])
    assert whole > 2 * largest
    whole, largest = _whole_and_largest_bytes(family, None)
    assert whole <= 2 * largest


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
