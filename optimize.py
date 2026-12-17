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
import os
from datetime import datetime
import logging

from thesis_code.config_registry import MlflowClient, tracking_uri, log, log_handler

def on_slurm() -> bool:
    return "SLURM_JOB_ID" in os.environ

def make_storage(spec: str) -> str | optuna.storages.JournalStorage:
    if spec.startswith(("sqlite:", "postgresql:", "mysql:")):
        return spec                      # Optuna accepts a URL string directly
    Path(spec).parent.mkdir(parents=True, exist_ok=True)
    return optuna.storages.JournalStorage(JournalFileBackend(spec))

def get_parent_run_id(client: MlflowClient, study: optuna.study.Study, cfg: DictConfig) -> str:
    def create_parent_run() -> str:
        exp = client.get_experiment_by_name(cfg.mlflow_experiment)
        exp_id = exp.experiment_id if exp else client.create_experiment(cfg.mlflow_experiment)
        parent_id = client.create_run(exp_id, run_name=cfg.study_name).info.run_id
        study.set_user_attr("mlflow_parent_run_id", parent_id)   # stored in the study itself
        return parent_id

    return study.user_attrs.get("mlflow_parent_run_id") or create_parent_run()

def log_study(client: MlflowClient, cfg: DictConfig) -> None:
    study = optuna.load_study(study_name=cfg.study_name, storage=make_storage(cfg.storage))
    parent_id = study.user_attrs["mlflow_parent_run_id"]
    status = "FAILED"

    try:
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not done:
            log.warning("no completed trials, nothing to log")
            client.set_terminated(parent_id, status)
            return

        client.log_metric(parent_id, "best_value", study.best_value)
        for k, v in study.best_params.items():
            client.log_param(parent_id, f"best.{k}", v)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            study.trials_dataframe().to_csv(tmp / "trials.csv", index=False)
            figs = {"history": vis.plot_optimization_history, "importance": vis.plot_param_importances, "parallel": vis.plot_parallel_coordinate}
            for name, plot in figs.items():
                try:
                    plot(study).write_html(tmp / f"{name}.html")
                except Exception as e:           # importances need >= 2 finished trials
                    log.warning(f"skipping {name}: {e}")

            client.log_artifacts(parent_id, str(tmp), artifact_path="optuna")

        status = "FINISHED"
    finally:
        client.set_terminated(parent_id, status)

def suggest_parameter(trial: optuna.trial.Trial, path: Path, spec: DictConfig) -> Any:
    match spec.type:
        case "float":
            return trial.suggest_float(path, spec.low, spec.high, log=spec.get("log", False))
        case "int":
            return trial.suggest_int(path, spec.low, spec.high, log=spec.get("log", False))
        case "choice":
            return trial.suggest_categorical(path, list(spec.choices))
    raise ValueError(f"unknown type {spec.type}")

def make_objective(cfg: DictConfig, parent_id: str) -> Callable:
    env = {**os.environ, "MLFLOW_PARENT_RUN_IDS": json.dumps({cfg.scheduled: parent_id})}

    def objective(trial: optuna.trial.Trial) -> Any:
        out = Path("results/optuna") / str(cfg.study_name) / f"trial_{trial.number}"
        result = out / "result.json"
        result.unlink(missing_ok=True)      # never read a stale result from an old folder
        overrides = [f"{k}={suggest_parameter(trial, k, v)}" for k, v in cfg.space.items()]

        cmd = [sys.executable, "run_experiments.py", "hydra.mode=RUN", f"hydra.run.dir={out}", *cfg.base_overrides, *overrides]
        rc = subprocess.run(cmd, env=env).returncode

        if rc != 0 or not result.exists():
            raise RuntimeError(f"trial {trial.number} failed")
        return json.loads(result.read_text())["objective"]
    
    return objective

def parse_args():
    p = argparse.ArgumentParser(description="Run Optuna trials for the thesis experiments.")
    p.add_argument("config", help="path to the optuna YAML, e.g. experiments/optuna/shd_alif.yaml")
    p.add_argument("--timeout", type=float, default=None, help="stop after this many seconds")
    p.add_argument("--log_study", action="store_true", help="only log the finished study to MLflow")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    cfg: DictConfig = OmegaConf.load(args.config)
    storage = make_storage(cfg.storage)
    client = MlflowClient(tracking_uri())

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    job = os.environ.get("SLURM_JOB_ID", "local")
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
    with log_handler(path=Path("results") / "optuna" / f"{stamp}_{job}.log"):
        if not args.log_study:
            seed = cfg.sampler_seed + int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
            study = optuna.create_study(study_name=cfg.study_name, storage=storage, direction=cfg.direction, load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=seed))
            parent_id = get_parent_run_id(client, study, cfg)
            study.optimize(make_objective(cfg, parent_id), n_trials=cfg.n_trials, timeout=args.timeout, catch=(RuntimeError,))

        if args.log_study or not on_slurm():
            log_study(client, cfg)

    # run with:
    # python optimize.py experiments/optuna/shd_alif.yaml --timeout 7200
    # JOB=$(sbatch --parsable --array=1-4 --gres=gpu:1 --wrap "python optimize.py experiments/optuna/shd_alif.yaml")
    # sbatch --dependency=afterany:$JOB --wrap "python optimize.py experiments/optuna/shd_alif.yaml --log_study"
    # optuna-dashboard results/optuna/journal.log