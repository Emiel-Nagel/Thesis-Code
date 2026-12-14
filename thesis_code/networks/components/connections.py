import torch
import torch.nn as nn
from typing import Annotated, Callable

from ...config_registry import register_config, Group

from .linears import MaskedKaimingLinear, DaleslawLinear

@register_config("connections", "standard", exclude=["forward_matrix"])
class Connection(nn.Module):
    def __init__(self, forward_matrix: torch.Tensor, use_daleslaw: bool = True) -> None:
        super().__init__()
        self.weights = DaleslawLinear(forward_matrix) if use_daleslaw else MaskedKaimingLinear(forward_matrix)

    def reset_state(self) -> None:
        self.weights.reset()

    def get_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.weights.get_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weights(x)

    def apply_daleslaw(self) -> None:
        if callable(getattr(self.weights, "apply_daleslaw", None)):
            self.weights.apply_daleslaw()

ConnectionFactory = Annotated[Callable[[torch.Tensor], Connection], Group("connections")]