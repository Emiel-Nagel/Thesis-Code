# thesis_code/callbacks.py
import json
import os

from hydra.core.global_hydra import GlobalHydra
from hydra.experimental.callback import Callback
from mlflow import MlflowClient

def _selected(config) -> list[str]:
    """Names of the scheduled files this sweep will run (only glob(*) and explicit names are handled)."""
    options = sorted(GlobalHydra.instance().config_loader().get_group_options("scheduled"))
    given = next((o.split("=", 1)[1] for o in config.hydra.overrides.task if o.startswith("scheduled=")), "glob(*)")
    return options if given.startswith("glob") else given.split(",")

class MlflowSweepCallback(Callback):
    def on_multirun_start(self, config, **kwargs) -> None:
        self.client = MlflowClient(tracking_uri=os.getenv("MLFLOW_TRACKING_URI"))
        exp = self.client.get_experiment_by_name(config.mlflow.experiment)
        exp_id = exp.experiment_id if exp else self.client.create_experiment(config.mlflow.experiment)
        self.parents = {name: self.client.create_run(exp_id, run_name=name).info.run_id for name in _selected(config)}
        os.environ["MLFLOW_PARENT_RUN_IDS"] = json.dumps(self.parents)      # inherited by the SLURM tasks

    def on_multirun_end(self, config, **kwargs) -> None:
        for run_id in self.parents.values():
            self.client.set_terminated(run_id, "FINISHED")