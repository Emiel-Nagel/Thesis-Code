from dataclasses import dataclass, field
from typing import Any, Callable

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import II, OmegaConf
from hydra.core.hydra_config import HydraConfig
from pathlib import Path

def out_dir() -> Path:
    return Path(HydraConfig.get().runtime.output_dir)

def comp_param(fn: Callable, params: list[str], name=None) -> Any:
    name = name or f"{fn.__module__}.{fn.__qualname__}".replace(".", "_")
    OmegaConf.register_new_resolver(name, fn, replace=True)
    args = ",".join(f"${{{p}}}" for p in params)
    return II(f"{name}:{args}")