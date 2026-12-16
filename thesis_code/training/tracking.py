import torch
import mlflow
# from tqdm.std import EMA
from datetime import datetime
from zoneinfo import ZoneInfo
import time
from pydantic import BaseModel
import tempfile
from pathlib import Path
from contextlib import contextmanager
from collections import defaultdict

from ..config_registry import log

from ..networks.build_net import build_net
from ..networks.srnn import SRNN

def get_timestamp() -> int:
    return int(datetime.now(tz=ZoneInfo("Europe/Amsterdam")).timestamp() * 1000)

class RateTracker:
    def __init__(self) -> None:
        self.t_start = time.perf_counter()

    def compute_its_per_second(self, n_iters: int) -> float:
        return n_iters / (time.perf_counter() - self.t_start)

# class RateTracker:
#     def __init__(self, smoothing=0.3):
#         self.ema_dn = EMA(smoothing)
#         self.ema_dt = EMA(smoothing)
#         self.last_n = 0
#         self.last_t = time.perf_counter()
#         self.times_rec = []

#     def track_step_speed(self, n: int) -> None:
#         now = time.perf_counter()
#         self.ema_dn(n - self.last_n)
#         self.ema_dt(now - self.last_t)
#         self.last_n, self.last_t = n, now
#         self.times_rec += [self.ema_dn() / self.ema_dt()]

#     def get_mean_its_per_second(self) -> float:
#         mean_times = sum(self.times_rec) / len(self.times_rec)
#         self.times_rec = []
#         return mean_times

class Metrics(BaseModel):
    train_loss: float
    train_accuracy: float
    test_loss: float
    test_accuracy: float
    max_grad: float
    avg_grad: float
    its_per_second: float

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

class Timers:
    def __init__(self, device, enabled=True):
        self.t, self.n = defaultdict(float), defaultdict(int)
        self.cuda, self.enabled = device.type == "cuda", enabled

    @contextmanager
    def __call__(self, name):
        if not self.enabled:
            yield
            return
        if self.cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        yield
        if self.cuda:
            torch.cuda.synchronize()
        self.t[name] += time.perf_counter() - t0
        self.n[name] += 1

    def report(self):
        total = sum(self.t.values())
        for k, v in sorted(self.t.items(), key=lambda kv: -kv[1]):
            log.info(f"{k:14s} {v:8.2f}s  {100*v/total:5.1f}%  ({v/self.n[k]*1000:.1f} ms/call)")