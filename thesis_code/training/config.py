from dataclasses import dataclass, field
from typing import Any

from .regularizer import RegularizerConfig

@dataclass
class TrainConfig:
    lr: float = 1e-3
    n_epochs: int = 50
    separate_timesteps: bool = False
    regularizer: Any = field(default_factory=RegularizerConfig)