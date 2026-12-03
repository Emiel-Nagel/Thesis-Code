import torch
import torch.nn as nn
import torch.nn.functional as F

import mlflow
import numpy as np
from tqdm.std import EMA
from datetime import datetime
from zoneinfo import ZoneInfo
import time

from .srnn import SRNN
from .recording import Recorder
from .tasks import Task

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

def get_gradients(net: SRNN) -> tuple[float, float]:
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    if grads:
        n = sum(g.numel() for g in grads)
        max_grad = torch.stack(torch._foreach_norm(grads, float("inf"))).max()
        avg_grad = torch.stack(torch._foreach_norm(grads, 1)).sum() / n
    else:
        max_grad = avg_grad = torch.zeros(())
    return max_grad.item(), avg_grad.item()

def test_net(net: SRNN, task: Task, max_iters: int = None) -> tuple[float, float]:
    with torch.no_grad():
        acc = 0
        loss = 0
        net.eval()

        for i, (data, targets) in enumerate(task.testloader):
            net.reset()
            _, mem_rec, _, _ = net(data)
            acc += task.measure_accuracy(mem_rec, targets)
            loss += task.compute_loss(mem_rec, targets)
            if max_iters is not None and i == max_iters:
                break

    return acc / len(task.testloader), loss / len(task.testloader)

def train_net(net: SRNN, task: Task, seed_id: str, device: torch.device, lr: float = 1e-3, n_epochs: int = 1, 
        separate_timesteps: bool = False, regularizer: Regularizer = None, recorder: Recorder = None,
    ) -> tuple[SRNN, torch.optim.Optimizer, Recorder]:
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    forward_fn = net.forward_sequence if not separate_timesteps else net
    forward_fn = torch.compile(forward_fn, disable=device.type == "cpu")  # torch.compile is not supported on CPU

    for epoch in range(n_epochs):
        net.train()

        losses, accs = [], []
        tracker = RateTracker()
        for iteration, (data, targets) in enumerate(task.trainloader):
            mlflow.log_metric("it/s", tracker.update(iteration), step=iteration, run_id=seed_id)

            net.reset()
            spk_outs, mem_outs, hidden_spks, hidden_mems = forward_fn(data)

            loss_val = task.compute_loss(mem_outs, targets)
            if regularizer is not None:
                loss_val = loss_val +  regularizer(hidden_spks)

            optimizer.zero_grad()
            loss_val.backward()

            if recorder is not None:
                recorder.record_iteration(net=net)

            optimizer.step()
            net.apply_daleslaw()

            losses.append(loss_val.item())
            acc = task.measure_accuracy(mem_outs.detach(), targets)
            accs.append(acc)

        acc_test, loss_test = test_net(net, task)
        max_grad, avg_grad = get_gradients(net)
        mlflow.log_metrics(
            {"train_loss": loss_val.item(), "train_accuracy": acc, "test_loss": loss_test, "test_accuracy": acc_test, 
            "cuda_memory_peak GiB": (torch.cuda.max_memory_allocated(device) / 2**30),
            "max_grad": max_grad, "avg_grad": avg_grad},
            step=epoch, synchronous=False, timestamp=get_timestamp(), run_id=seed_id
        )

        if recorder is not None:
            recorder.record_epoch(
                loss_train=float(np.mean(losses)),
                acc_train=float(np.mean(accs)),
                loss_test=loss_test,
                acc_test=acc_test,
                weights=net.get_weights(),
                spk_ins=data,
                hidden_spks=hidden_spks,
                mem_outs=mem_outs,
                targets=targets,
            )

    return net, optimizer, recorder