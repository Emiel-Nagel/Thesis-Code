import torch
import torch.nn as nn

from ....hydra_utils import register_config

from .linears import MaskedKaimingLinear, DaleslawLinear

@register_config("connection", "standard", exclude=["forward_matrix"])
class Connection(nn.Module):
    def __init__(self, forward_matrix: torch.Tensor, use_daleslaw: bool = True) -> None:
        super().__init__()
        self.weights = DaleslawLinear(forward_matrix) if use_daleslaw else MaskedKaimingLinear(forward_matrix)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weights(x)

    def apply_daleslaw(self) -> None:
        if callable(getattr(self.weights, "apply_daleslaw", None)):
            self.weights.apply_daleslaw