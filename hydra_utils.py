from dataclasses import dataclass, field
from typing import Any

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf
from hydra.core.hydra_config import HydraConfig
from pathlib import Path

def out_dir() -> Path:
    return Path(HydraConfig.get().runtime.output_dir)

def 