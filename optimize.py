# optimize.py   usage: python optimize.py 20
import optuna
from optuna.storages.journal import JournalFileBackend
import optuna.visualization as vis
from omegaconf import OmegaConf, DictConfig
import tempfile
import json, subprocess, sys
from pathlib import Path
from typing import Any, Callable
import argparse

from thesis_code.config_registry import MlflowClient, tracking_uri

def make_storage(spec: str) -> str | optuna.storages.JournalStorage:
    if spec.startswith(("sqlite:", "postgresql:", "mysql:")):
        return spec                      # Optuna accepts a URL string directly
    Path(spec).parent.mkdir(parents=True, exist_ok=True)
    return optuna.storages.JournalStorage(JournalFileBackend(spec))

def get_parent_id(study: optuna.study.Study, cfg: DictConfig) -> str:
    def create_parent_run() -> str:
        client = MlflowClient(tracking_uri())
        exp = client.get_experiment_by_name(cfg.mlflow_experiment)
        exp_id = exp.experiment_id if exp else client.create_experiment(cfg.mlflow_experiment)
        parent_id = client.create_run(exp_id, run_name=cfg.study_name).info.run_id
        study.set_user_attr("mlflow_parent_run_id", parent_id)   # stored in the study itself
        return parent_id

    return study.user_attrs.get("mlflow_parent_run_id") or create_parent_run()

def log_study(cfg: DictConfig) -> None:
    study = optuna.load_study(study_name=cfg.study_name, storage=make_storage(cfg.storage))
    pid = study.user_attrs["mlflow_parent_run_id"]
    client = MlflowClient(tracking_uri())

    client.log_metric(pid, "best_value", study.best_value)
    for k, v in study.best_params.items():
        client.log_param(pid, f"best.{k}", v)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        study.trials_dataframe().to_csv(tmp / "trials.csv", index=False)
        figs = {"history": vis.plot_optimization_history, "importance": vis.plot_param_importances, "parallel": vis.plot_parallel_coordinate}
        for name, plot in figs.items():
            try:
                plot(study).write_html(tmp / f"{name}.html")
            except Exception as e:           # importances need >= 2 finished trials
                print(f"skipping {name}: {e}")
                
        client.log_artifacts(pid, str(tmp), artifact_path="optuna")

def suggest_parameter(trial: optuna.trial.Trial, path: Path, spec: DictConfig) -> Any:
    match spec.type:
        case "float":
            return trial.suggest_float(path, spec.low, spec.high, log=spec.get("log", False))
        case "int":
            return trial.suggest_int(path, spec.low, spec.high, log=spec.get("log", False))
        case "choice":
            return trial.suggest_categorical(path, list(spec.choices))
    raise ValueError(f"unknown type {spec.type}")

def make_objective(cfg: DictConfig) -> Callable:
    def objective(trial: optuna.trial.Trial) -> Any:
        out = Path("results/optuna") / cfg.study_name / f"trial_{trial.number}"
        overrides = [f"{k}={suggest_parameter(trial, k, v)}" for k, v in cfg.space.items()]

        cmd = [sys.executable, "run_experiments.py", "hydra.mode=RUN", f"hydra.run.dir={out}", *cfg.base_overrides, *overrides]
        rc = subprocess.run(cmd).returncode
        result = out / "result.json"

        if rc != 0 or not result.exists():
            raise RuntimeError(f"trial {trial.number} failed")
        return json.loads(result.read_text())["objective"]
    
    return objective

def parse_args():
    p = argparse.ArgumentParser(description="Run Optuna trials for the thesis experiments.")
    p.add_argument("config", help="path to the optuna YAML, e.g. experiments/optuna/shd_alif.yaml")
    p.add_argument("--n_trials", type=int, default=20, help="number of trials this worker runs")
    p.add_argument("--timeout", type=float, default=None, help="stop after this many seconds")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    cfg: DictConfig = OmegaConf.load(args.config)
    storage = make_storage(cfg.storage)

    study = optuna.create_study(study_name=cfg.study_name, storage=storage, direction="maximize", load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=cfg.sampler_seed))
    
    
    study.optimize(make_objective(cfg), n_trials=cfg.n_trials, timeout=args.timeout, catch=(RuntimeError,))

    # run with:
    # python optimize.py experiments/optuna/shd_alif.yaml --timeout 7200
    # sbatch --array=1-4 --gres=gpu:1 --wrap "python optimize.py experiments/optuna/shd_alif.yaml"
    # optuna-dashboard results/optuna/journal.log