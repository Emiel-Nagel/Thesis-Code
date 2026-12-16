"""Minimal registry: group = element, name = variant, Annotated hints link parameters to groups. No Hydra ConfigStore, no hydra_zen."""
from __future__ import annotations
from mlflow import MlflowClient
import inspect
from dataclasses import dataclass, field
from typing import Any, Annotated, Callable, Iterable, get_type_hints, get_origin, get_args
from omegaconf import DictConfig, OmegaConf, MISSING
from hydra.core.hydra_config import HydraConfig
from hydra.core.global_hydra import GlobalHydra
from hydra.core.config_store import ConfigStore
from hydra.experimental.callback import Callback
from hydra_plugins.hydra_submitit_launcher.config import SlurmQueueConf
import optuna
from optuna.visualization import plot_optimization_history, plot_param_importances
from pathlib import Path
import json
import os
import logging, traceback, signal
from contextlib import contextmanager
from dotenv import load_dotenv

load_dotenv()

def tracking_uri() -> str:
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is not set (check your .env)")
    return uri

@dataclass(frozen=True)
class Group:
    name: str
    default: str | None = None

_PROTOCOLS: dict[type, Group] = {}

def link(group: str, default: str | None = None):
    """Class decorator: parameters hinted with this class are filled by a variant of `group`. Returns the class unchanged."""
    def deco(cls):
        _PROTOCOLS[cls] = Group(group, default)
        return cls
    return deco

@dataclass(frozen=True)
class ConfigBase:
    target: Callable
    partial: bool
    runtime: tuple[str, ...]          # parameters supplied in code, not in YAML

_REG: dict[tuple[str, str], ConfigBase] = {}
_VAR = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)

def _fn(target): return target.__init__ if inspect.isclass(target) else target

def _group_of(h) -> Group | None:
    for m in getattr(h, "__metadata__", ()):
        if isinstance(m, Group): return m
    return _PROTOCOLS.get(h) if isinstance(h, type) else None

def links_of(target: Callable) -> dict[str, tuple[Group, str]]:
    """parameter -> (group, kind) with kind in {"one", "list", "dict"}; handles X, list[X] and dict[str, X] for linked X."""
    out = {}
    for p, h in get_type_hints(_fn(target), include_extras=True).items():
        origin, args = get_origin(h), get_args(h)
        if origin is list and args and (g := _group_of(args[0])): out[p] = (g, "list")
        elif origin is dict and len(args) == 2 and (g := _group_of(args[1])): out[p] = (g, "dict")
        elif origin is Annotated and (g := _group_of(h)): out[p] = (g, "one")
        elif (g := _group_of(h)): out[p] = (g, "one")
    return out

def register_config(group: str, name: str | None = None, *, partial: bool = True, exclude: Iterable[str] = ()):
    def deco(target):
        name_ = name or target.__name__
        if (group, name_) in _REG: raise ValueError(f"config '{group}/{name_}' is already registered")
        _REG[(group, name_)] = ConfigBase(target, partial, tuple(exclude))
        return target
    return deco

def expand(spec, group: str, path: str = "") -> dict:
    """{type: x, ...params} -> Hydra {_target_, _partial_, ...}. Unknown / missing keys fail here, not at call time."""
    spec = OmegaConf.to_container(spec, resolve=True) if isinstance(spec, DictConfig) else dict(spec)
    path = f"{path}/{group}"
    if "type" not in spec: raise KeyError(f"{path}: no 'type' given (options: {sorted(n for g, n in _REG if g == group)})")
    name = spec.pop("type")
    if (group, name) not in _REG: raise KeyError(f"{path}: unknown type '{name}' (options: {sorted(n for g, n in _REG if g == group)})")
    e = _REG[(group, name)]; links = links_of(e.target)
    for p, (g, kind) in links.items():
        if kind == "one" and p not in spec and g.default: spec[p] = {"type": g.default}
    params = {p: v for p, v in inspect.signature(e.target).parameters.items() if v.kind not in _VAR and p not in e.runtime}
    unknown = set(spec) - set(params)
    if unknown: raise TypeError(f"{path}={name}: unexpected {sorted(unknown)}; allowed {sorted(params)}")
    missing = [p for p, v in params.items() if v.default is inspect.Parameter.empty and p not in spec]
    if missing: raise TypeError(f"{path}={name}: missing {missing}")
    out = {"_target_": f"{e.target.__module__}.{e.target.__qualname__}", "_partial_": e.partial}
    sub = f"{path}={name}"
    for k, v in spec.items():
        if k not in links: out[k] = v; continue
        g, kind = links[k]
        out[k] = (expand(v, g.name, sub) if kind == "one" else
                  [expand(x, g.name, f"{sub}.{k}[{i}]") for i, x in enumerate(v)] if kind == "list" else
                  {n: expand(x, g.name, f"{sub}.{k}[{n}]") for n, x in v.items()})
    return out

def flatten_config(d: dict, prefix: str = "", sep: str = ".") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{sep}{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_config(v, key, sep))
        else:
            out[key] = v
    return out

def out_dir() -> Path:
    return Path(HydraConfig.get().runtime.output_dir)

def _selected(config) -> list[str]:
    options = sorted(GlobalHydra.instance().config_loader().get_group_options("scheduled"))
    given = next((o.split("=", 1)[1] for o in config.hydra.overrides.task if o.startswith("scheduled=")), "glob(*)")
    return options if given.startswith("glob") else given.split(",")       # only glob(*) and explicit names

@contextmanager
def log_handler(path: Path, level: int = logging.INFO):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"))
    root = logging.getLogger()
    old_level = root.level

    root.addHandler(fh)
    root.setLevel(min(level, old_level) if old_level else level)   # never make the root less verbose than it was
    
    try:
        yield fh

    finally:
        root.removeHandler(fh)
        fh.close()
        root.setLevel(old_level)

def log_optuna(client: MlflowClient, parent_id: str, sweep_dir: Path, study_name: str, storage: str) -> None:
    results = sweep_dir / "optimization_results.yaml"
    if not results.exists():
        log.warning("No optimization_results.yaml in %s: the study did not finish", sweep_dir)
        return
    
    client.log_artifact(parent_id, str(results), artifact_path="optuna")
    study = optuna.load_study(study_name=study_name, storage=storage)
    client.log_metric(parent_id, "best_value", study.best_value)
    client.log_metric(parent_id, study.best_params, "optuna/best_params.json")
    for name, fn in {"history": plot_optimization_history, "importance": plot_param_importances}.items():
        client.log_figure(parent_id, fn(study), f"optuna_{name}.html")

class MlflowSweepCallback(Callback):
    def on_multirun_start(self, config, **kwargs):
        client = MlflowClient(tracking_uri=tracking_uri())                       # uses MLFLOW_TRACKING_URI
        exp = client.get_experiment_by_name(config.mlflow.experiment)
        exp_id = exp.experiment_id if exp else client.create_experiment(config.mlflow.experiment)
        self.parents = {name: client.create_run(exp_id, run_name=name).info.run_id for name in _selected(config)}
        os.environ["MLFLOW_PARENT_RUN_IDS"] = json.dumps(self.parents)   # inherited by the SLURM tasks

    def on_multirun_end(self, config, **kwargs):
        sweep_dir = Path(config.hydra.sweep.dir)
        client = MlflowClient(tracking_uri=tracking_uri())
        sweeper = config.hydra.sweeper
        with log_handler(path=sweep_dir / "sweep.log"):
            try:
                if "study_name" in sweeper:
                    parent_id = next(iter(self.parents.values()))
                    log_optuna(client, parent_id, sweep_dir, sweeper.study_name, sweeper.storage)

                else:
                    from .analysis_pipelines import perform_run_analyses
                    for run_dir in sorted({p.parent for p in sweep_dir.glob("*/seed=*")}):
                        name = next(part.split("=", 1)[1] for part in run_dir.name.split(",") if part.startswith("scheduled="))
                        log.info("Analysing %s", run_dir)
                        plots_dir = run_dir / "plots"
                        perform_run_analyses(run_dir, plots_dir, log)
                        client.log_artifacts(self.parents[name], str(plots_dir), artifact_path="plots")
                        
            except Exception:
                log.exception("Sweep analysis failed")
            finally:
                for run_id in self.parents.values():
                    client.set_terminated(run_id, "FINISHED")
                client.log_artifact(self.parents[name], sweep_dir / "sweep.log")

ConfigStore.instance().store(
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
class MlflowConfig:
    experiment: str = "thesis"
    sweep_name: str = "${now:%Y-%m-%d_%H-%M-%S}"

@dataclass
class BaseConig:
    defaults: list[Any] = field(default_factory=lambda: [
        "_self_",
        {"scheduled": MISSING},
        {"override /hydra/launcher": "slurm_thesis"},
        {"override /hydra/sweeper": "seeds"},
    ])
    hydra: Any = field(default_factory=lambda: {
        "mode": "MULTIRUN",
        "sweep": {
            "dir": "results/${now:%Y-%m-%d_%H-%M-%S}",
            "subdir": "${hydra.job.override_dirname}/seed=${seed}",
        },
        "job": {"config": {"override_dirname": {"exclude_keys": ["seed"]}}},
        "callbacks": {"mlflow_sweep": {"_target_": "thesis_code.config_registry.MlflowSweepCallback"}},
    })
    seed: int = 0
    mlflow: MlflowConfig = field(default_factory=MlflowConfig)

@dataclass
class Config(BaseConig):
    net: Any = MISSING
    task: Any = MISSING
    training: Any = MISSING

ConfigStore.instance().store(name="config", node=Config)

log = logging.getLogger(__name__)
logging.captureWarnings(True)

def _on_term(signum, frame):
    log.error("Received %s (SLURM timeout or cancel?)", signal.Signals(signum).name)
    raise SystemExit(1)                    # goes through the except block above
signal.signal(signal.SIGTERM, _on_term)