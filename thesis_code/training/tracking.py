import torch
import mlflow
from tqdm.std import EMA
from datetime import datetime
from zoneinfo import ZoneInfo
import time
from pydantic import BaseModel
import tempfile
from pathlib import Path

from ..networks.build_net import build_net
from ..networks.srnn import SRNN

def get_timestamp() -> int:
    return int(datetime.now(tz=ZoneInfo("Europe/Amsterdam")).timestamp() * 1000)

class RateTracker:
    def __init__(self, smoothing=0.3):
        self.ema_dn = EMA(smoothing)
        self.ema_dt = EMA(smoothing)
        self.last_n = 0
        self.last_t = time.perf_counter()

    def update(self, n):
        now = time.perf_counter()
        self.ema_dn(n - self.last_n)
        self.ema_dt(now - self.last_t)
        self.last_n, self.last_t = n, now
        return self.ema_dn() / self.ema_dt()

    def track_step_speed(self, iteration: int, run_id: str):
        mlflow.log_metric("its_per_second", self.update(iteration), step=iteration, run_id=run_id)

class Metrics(BaseModel):
    train_loss: float
    train_accuracy: float
    test_loss: float
    test_accuracy: float
    max_grad: float
    avg_grad: float

def log_metrics(metrics: Metrics, epoch: int, run_id: str, device: torch.device) -> None:
    metrics_dict = metrics.model_dump()
    if device.type == "cuda":
        metrics_dict["cuda_memory_peak_(GiB)"] = (torch.cuda.max_memory_allocated(device) / 2**30)
        torch.cuda.reset_peak_memory_stats(device)
    mlflow.log_metrics(metrics_dict, step=epoch, synchronous=False, timestamp=get_timestamp(), run_id=run_id)

def save_checkpoint(net, optimizer, epoch: int, run_id: str, name: str = "last") -> None:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / f"{name}.pt"
        torch.save({"epoch": epoch, "net": net.state_dict(), "optimizer": optimizer.state_dict()}, path)
        mlflow.MlflowClient().log_artifact(run_id, str(path), artifact_path="checkpoints")

def load_checkpoint(run_id: str, lr: float, device: torch.device) -> tuple[SRNN, torch.optim.Adam]:
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="checkpoints/last.pt")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)

    net = build_net(...).to(device)                    # same config, same runtime arguments
    net.load_state_dict(ckpt["net"])
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    optimizer.load_state_dict(ckpt["optimizer"])       # create it after net.to(device)
    start_epoch = ckpt["epoch"] + 1
    return net, optimizer, start_epoch