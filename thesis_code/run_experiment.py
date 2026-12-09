import torch
import mlflow
import hydra
from hydra_zen import instantiate
from omegaconf import OmegaConf
import logging

import os
from dotenv import load_dotenv

from .config_registry import expand, flatten_config, Config, out_dir
from .tasks import Task
from .networks import SRNN
from . import networks, tasks, training     # used for expand()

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

@hydra.main(config_name="config", config_path="conf", version_base=None)
def run(cfg: Config) -> None:
    experiment = mlflow.set_experiment(cfg.mlflow.experiment)
    log.info(f"Experiment set to {cfg.mlflow.experiment}")
    torch.manual_seed(cfg.seed)

    parent_run_id = os.environ.get("MLFLOW_PARENT_RUN_ID")
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=f"seed {cfg.seed}", nested=True, parent_run_id=parent_run_id) as run:
        mlflow.log_params(flatten_config(OmegaConf.to_container(cfg, resolve=True)))
        run_id = run.info.run_id

        task: Task = instantiate(expand(cfg.task, "tasks"))(device=device)

        net_factory = instantiate(expand(cfg.net, "net"))
        net: SRNN = net_factory(dt=task.dt, input_dim=task.input_dim, output_dim=task.output_dim).to(device)

        train_fn = instantiate(expand(cfg.training, "training"))
        net, epoch_recorder, iteration_recorder = train_fn(net=net, task=task, run_id=run_id, device=device)

        output_dir = out_dir() / "raw_outputs"
        epoch_recorder.save(output_dir)
        iteration_recorder.save(output_dir)

        mlflow.log_artifacts(out_dir() / ".hydra")
        mlflow.log_artifacts("thesis_code")
        mlflow.log_artifacts(output_dir)

if __name__ == "__main__":
    run()