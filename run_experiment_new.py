import torch
import mlflow
import hydra
from hydra_zen import instantiate
from omegaconf import OmegaConf
from dataclasses import dataclass
import logging

import os
from dotenv import load_dotenv

from .config_registry import expand, flatten_config

# from .hydra_utils import Config, flatten_config, out_dir

from .thesis_code.tasks import Task

load_dotenv()
log = logging.getLogger(__name__)

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
mlflow.config.enable_system_metrics_logging()
mlflow.config.set_system_metrics_sampling_interval(1)

flushing = torch.set_flush_denormal(True)
log.info(f"Floating point flushing is set to {flushing}")

torch.set_num_threads(4)
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
log.info(f"Using device: {device}")

@hydra.main(config_name="config")
def run(cfg: Config) -> None:
    experiment = mlflow.set_experiment(cfg.experiment_name)
    log.info(f"Experiment set to {cfg.experiment_name}")
    torch.manual_seed(cfg.seed)

    parent_run_id = os.environ.get("MLFLOW_PARENT_RUN_ID")
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=f"seed {cfg.seed}", nested=True, parent_run_id=parent_run_id) as run:
        mlflow.log_params(flatten_config(OmegaConf.to_container(cfg, resolve=True)))
        run_id = run.info.run_id
        task: Task = instantiate(cfg.task, device=device)
        regularizer = instantiate(cfg.regularizer)
        net = instantiate(expand(cfg.net, "net"))


        net, net_control = build_srnns(
            dt=task.dt,
            input_dim=task.input_dim,
            output_dim=task.output_dim,
            recurrent_layer_cfgs=srnn_cfg.recurrent_layers,
            tau_out=srnn_cfg.tau_out,

            device=device,
            output_dir=seed_dir,
            add_control_net=srnn_cfg.add_control_net,
        )




        mlflow.log_artifacts(".hydra", run_id=run_id)
        mlflow.log_artifacts("thesis_code", run_id=run_id)
        mlflow.log_artifacts(out_dir(), run_id=run_id)

    