import torch

from ..config_registry import register_config

from ..networks.srnn import SRNN
from ..tasks import Task

from .tracking import RateTracker, Metrics, log_metrics, save_checkpoint, Timers
from .test import test_net
from .recording import Recorder
from .regularizer import RegularizerLink

@register_config("training", "standard", exclude=["net", "task", "run_id", "device"])
def train_net(net: SRNN, task: Task, run_id: str, device: torch.device, lr: float = 1e-3, n_epochs: int = 1, 
              regularizer: RegularizerLink = None, separate_timesteps: bool = False) -> tuple[SRNN, Recorder]:
    
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    epoch_recorder = Recorder("epoch")          # loss, accuracy, weights, hidden spikes per epoch
    # iteration_recorder = Recorder("iteration")  # gradients

    forward_fn = net.forward_sequence if not separate_timesteps else net
    forward_fn = torch.compile(forward_fn, disable=device.type == "cpu")  # torch.compile is not supported on CPU

    for epoch in range(n_epochs):
        net.train()

        n_iters = len(task.trainloader)
        loss_sum, acc_sum = torch.zeros((), device=device), torch.zeros((), device=device)
        grads = torch.zeros(n_iters, 2, device=device)      # contains both max_grads and avg_grads
        tracker = RateTracker()

        for iteration, (data, targets) in enumerate(task.trainloader):
            net.reset()
            spk_outs, mem_outs, hidden_spks, hidden_mems = forward_fn(data)

            loss_val = task.compute_loss(mem_outs, targets)
            if regularizer is not None:
                loss_val = loss_val +  regularizer(hidden_spks)

            optimizer.zero_grad()
            loss_val.backward()

            grads[iteration] = net.get_gradients()     # max_grad, avg_grad

            optimizer.step()
            net.apply_daleslaw()

            loss_sum += loss_val.detach()
            acc_sum += task.measure_accuracy(mem_outs.detach(), targets)

        if device.type == "cuda":
            torch.cuda.synchronize()

        acc_test, loss_test = test_net(net, task)
        log_metrics(
            Metrics(
                train_loss=(loss_sum / n_iters).item(),
                train_accuracy=(acc_sum / n_iters).item(),
                test_loss=loss_test,
                test_accuracy=acc_test,
                max_grad=grads[:, 0].mean().item(),
                avg_grad=grads[:, 1].mean().item(),
                its_per_second=tracker.compute_its_per_second(n_iters),
            ),
            epoch, run_id, device
        )

        ws_forw, ws_rec = net.get_weights()
        epoch_recorder.record(
            loss_train=loss_sum / n_iters,
            acc_train=acc_sum / n_iters,
            loss_test=loss_test,
            acc_test=acc_test,
            weights_forward=[w[0]*w[1] for w in ws_forw],
            weights_forward_raw=[w[0] for w in ws_forw],
            weights_rec=[w[0]*w[1] for w in ws_rec],
            weights_rec_raw=[w[0] for w in ws_rec],
            max_grad=grads[:, 0],
            avg_grad=grads[:, 1],
            decays=net.get_decays(),
            spk_ins=data,
            hidden_spks=[s.bool() for s in hidden_spks],
            mem_outs=mem_outs,
            targets=targets
        )
        # iteration_recorder.record()
        save_checkpoint(net, optimizer, epoch, run_id, name=f"epoch {epoch}")

    return net, epoch_recorder  #, iteration_recorder