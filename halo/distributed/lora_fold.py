"""The out-of-place LoRA fold of a possibly sharded base weight."""

import torch

from halo.models import peft_adapters
from halo.models.peft_adapters import LoraFolds
from halo.optimizers.stochastic_rounding import round_by_position
from halo.runtime.dtensor import materialize_dtensor


def lora_folded_data(param: torch.nn.Parameter, folds: LoraFolds | None) -> torch.Tensor:
    """``param``'s live data where no adapter folds into it, else the merged weight in its dtype; COLLECTIVE for a
    DTensor. The merge is a whole plain tensor: base and adapters are gathered before the fold, since a delta summed
    across shards rounds with the layout, and two layouts would then round some weights apart."""
    fold = folds.get(id(param)) if folds else None
    if fold is None:
        return param.data
    folded = peft_adapters.lora_folded(param, fold.layers, whole=materialize_dtensor)
    return round_by_position(folded, param.dtype, fold.name)
