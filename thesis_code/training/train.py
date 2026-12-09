import torch
import numpy as np

from ..config_registry import register_config

from ..networks.srnn import SRNN
from ..tasks import Task

from .tracking import RateTracker, Metrics, log_metrics
from .test import test_net
from .recording import Recorder
from .regularizer import RegularizerLink

@register_config("training", "standard", exclude=["net", "task", "run_id", "device"])
def train_net(net: SRNN, task: Task, run_id: str, device: torch.device, lr: float = 1e-3, n_epochs: int = 1, 
              regularizer: RegularizerLink | None = None, separate_timesteps: bool = False) -> tuple[SRNN, torch.optim.Optimizer, Recorder]:
    
    regularizer = regularizer()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    recorder = Recorder()

    forward_fn = net.forward_sequence if not separate_timesteps else net
    forward_fn = torch.compile(forward_fn, disable=device.type == "cpu")  # torch.compile is not supported on CPU

    for epoch in range(n_epochs):
        net.train()

        losses, accs = [], []
        tracker = RateTracker()
        for iteration, (data, targets) in enumerate(task.trainloader):
            tracker.track_step_speed(iteration, run_id)

            net.reset()
            spk_outs, mem_outs, hidden_spks, hidden_mems = forward_fn(data)

            loss_val = task.compute_loss(mem_outs, targets)
            if regularizer is not None:
                loss_val = loss_val +  regularizer(hidden_spks)

            optimizer.zero_grad()
            loss_val.backward()

            max_grad, avg_grad = net.get_gradients()
            recorder.record(max_grad=max_grad, avg_grad=avg_grad)

            if recorder is not None:
                recorder.record_iteration(net=net)

            optimizer.step()
            net.apply_daleslaw()

            losses.append(loss_val.item())
            acc = task.measure_accuracy(mem_outs.detach(), targets)
            accs.append(acc)

        acc_test, loss_test = test_net(net, task)
        log_metrics(
            Metrics(
                train_loss=float(np.mean(losses)),
                train_accuracy=float(np.mean(accs)),
                test_loss=loss_test,
                test_accuracy=acc_test,
                max_grad=max_grad,
                avg_grad=avg_grad,
            ),
            epoch, run_id, device
        )

        recorder.record(
            loss_train=float(np.mean(losses)),
            acc_train=float(np.mean(accs)),
            loss_test=loss_test,
            acc_test=acc_test,
            weights=net.get_weights(),
            spk_ins=data,
            hidden_spks=hidden_spks,
            mem_outs=mem_outs,
            targets=targets
        )

    return net, optimizer, recorder