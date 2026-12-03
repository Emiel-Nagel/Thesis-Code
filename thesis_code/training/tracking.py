import torch
import mlflow
from tqdm.std import EMA
from datetime import datetime
from zoneinfo import ZoneInfo
import time
from pydantic import BaseModel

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
        mlflow.log_metric("it/s", self.update(iteration), step=iteration, run_id=run_id)

class Metrics(BaseModel):
    train_loss: float
    train_accuracy: float
    test_loss: float
    test_accuracy: float
    max_grad: float
    avg_grad: float

def log_metrics(metrics: Metrics, epoch: int, run_id: str, device: torch.device) -> None:
    metrics_dict = metrics.model_dump()
    metrics_dict["cuda_memory_peak_(GiB)"] = (torch.cuda.max_memory_allocated(device) / 2**30)
    torch.cuda.reset_peak_memory_stats(device)
    mlflow.log_metrics(metrics_dict, step=epoch, synchronous=False, timestamp=get_timestamp(), run_id=run_id)

def log_model_checkpoint(net: SRNN, run_id: str) -> None:
    # TODO: finish
    mlflow.pytorch.log_model()