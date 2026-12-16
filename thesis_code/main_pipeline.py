import torch
import mlflow
from hydra.core.hydra_config import HydraConfig
from hydra_zen import instantiate
from omegaconf import OmegaConf
import json
import os
import faulthandler

from thesis_code.config_registry import tracking_uri, expand, flatten_config, Config, out_dir, log
from thesis_code.tasks import Task
from thesis_code.networks.srnn import SRNN
from thesis_code.analysis_pipelines import perform_seed_analyses
from . import registrations     # used for expand()

fault_file = open(out_dir() / "fault.log", "w")      # keep the reference alive for the whole job
faulthandler.enable(fault_file)

mlflow.set_tracking_uri(tracking_uri())
mlflow.config.enable_system_metrics_logging()
mlflow.config.set_system_metrics_sampling_interval(1)

flushing = torch.set_flush_denormal(True)
log.info(f"Floating point flushing is set to {flushing}")

torch.set_num_threads(4)
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
log.info(f"Using device: {device}")

def run(cfg: Config) -> None:
    try:
        experiment = mlflow.set_experiment(cfg.mlflow.experiment)
        log.info(f"Experiment set to {cfg.mlflow.experiment}")
        torch.manual_seed(cfg.seed)

        choice = HydraConfig.get().runtime.choices["scheduled"]
        parents = json.loads(os.environ.get("MLFLOW_PARENT_RUN_IDS", "{}"))
        with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=f"seed_{cfg.seed}", nested=True, parent_run_id=parents.get(choice)) as run:
            mlflow.log_params(flatten_config(OmegaConf.to_container(cfg, resolve=True)))
            run_id = run.info.run_id
            output_dir = out_dir() / "raw_outputs"
            plots_dir = out_dir() / "plots"

            task: Task = instantiate(expand(cfg.task, "tasks"))(device=device)

            net_factory = instantiate(expand(cfg.net, "net"))
            net: SRNN = net_factory(dt=task.dt, output_dir=output_dir, input_dim=task.input_dim, output_dim=task.output_dim).to(device)             

            train_fn = instantiate(expand(cfg.training, "training"))
            net, epoch_recorder = train_fn(net=net, task=task, run_id=run_id, device=device)

            epoch_recorder.save(output_dir, dims={"max_grad": ("iteration",), "avg_grad": ("iteration",)})
            # iteration_recorder.save(output_dir, dims={"max_grad": ("iteration",), "avg_grad": ("iteration",)})
            perform_seed_analyses(output_dir, plots_dir, task.dt)

            mlflow.log_artifacts(out_dir() / ".hydra")
            mlflow.log_artifacts("thesis_code", "thesis_code")
            mlflow.log_artifacts("experiments", "experiments")
            mlflow.log_artifacts(output_dir, "raw_outputs")
            mlflow.log_artifacts(plots_dir, "plots")
            mlflow.log_artifacts("run_experiment.log")
    except BaseException:
        log.exception("Job crashed")
        raise