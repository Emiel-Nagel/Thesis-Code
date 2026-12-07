from mlflow.tracking import MlflowClient

from dataclasses import dataclass, field
from typing import Any, Callable
import inspect

from hydra.core.hydra_config import HydraConfig
from hydra.core.config_store import ConfigStore
from hydra.experimental.callback import Callback
from hydra_plugins.hydra_submitit_launcher.config import SlurmQueueConf
from hydra_zen import builds

from omegaconf import II, OmegaConf, MISSING
from pathlib import Path
import os

from thesis_code.training import TrainConfig


config_store = ConfigStore.instance()

def out_dir() -> Path:
    return Path(HydraConfig.get().runtime.output_dir)

def compute_parameter(fn: Callable, params: list[str], name=None) -> Any:
    name = name or f"{fn.__module__}.{fn.__qualname__}".replace(".", "_")
    OmegaConf.register_new_resolver(name, fn, replace=True)
    args = ",".join(f"${{{p}}}" for p in params)
    return II(f"{name}:{args}")

class MlflowSweepCallback(Callback):
    def on_multirun_start(self, config, **kwargs):
        client = MlflowClient()                       # uses MLFLOW_TRACKING_URI
        exp = client.get_experiment_by_name(config.mlflow.experiment)
        exp_id = exp.experiment_id if exp else client.create_experiment(config.mlflow.experiment)
        run = client.create_run(exp_id, run_name=config.mlflow.sweep_name)
        self.parent_id = run.info.run_id
        os.environ["MLFLOW_PARENT_RUN_ID"] = self.parent_id   # inherited by the SLURM tasks

    def on_multirun_end(self, config, **kwargs):
        MlflowClient().set_terminated(self.parent_id, status="FINISHED")         # FINISHED

config_store.store(
    group="hydra/launcher",
    name="slurm_thesis",
    node=SlurmQueueConf(
        partition="neurophys,battaglialab,neuroinf",
        exclude="cn40",
        gres="gpu:1",
        cpus_per_task=4,
        mem_per_cpu=6000,
        timeout_min=360,
        array_parallelism=2,
        setup=["export MKL_THREADING_LAYER=GNU"],
    ),
    provider="thesis",
)

@dataclass
class BaseConfig:
    defaults: list[Any] = field(default_factory=lambda: [
        "_self_",
        {"override /hydra/launcher": "submitit_slurm"},
        {"slurm_config@hydra.launcher": None},
    ])
    hydra: Any = field(default_factory=lambda: {
        "mode": "MULTIRUN",
        "sweeper": {"params": {"experiment": "glob(*)", "seed": "range(1,6)",}},
        "sweep": {
            "dir": "results/${now:%Y-%m-%d_%H-%M-%S}",
            "subdir": "${hydra.job.override_dirname}/seed=${seed}",
        },
        "job": {"config": {"override_dirname": {"exclude_keys": ["seed"]}}},
        "callbacks": {"mlflow_sweep": {"_target_": "mypkg.callbacks.MlflowSweepCallback"}},
    })
    seed: int = 0
    experiment: Any = MISSING

@dataclass
class Config(BaseConfig):
    net: SRNNConfig = field(default_factory=SRNNConfig)
    task: Any = MISSING
    train_cfg: TrainConfig = field(default_factory=TrainConfig)

config_store.store(name="config", node=Config)

def flatten_config(d: dict, prefix: str = "", sep: str = ".") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{sep}{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_config(v, key, sep))
        else:
            out[key] = v
    return out

_VAR = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)

def make_config(target, *, exclude=(), partial=True, bases=(), **fixed):
    exclude = tuple(exclude)
    required = {p: MISSING for p, v in inspect.signature(target).parameters.items()
                if v.default is inspect.Parameter.empty and v.kind not in _VAR
                and p not in exclude and p not in fixed}
    return builds(target, populate_full_signature=True, zen_partial=partial,
                  zen_exclude=list(exclude), builds_bases=bases, **required, **fixed)

def register_config(group, name=None, **kwargs):
    def deco(target):
        node = make_config(target, **kwargs)
        config_store.store(group=group, name=name or target.__name__, node=node)
        target.__hydra_config__ = node
        return target
    return deco