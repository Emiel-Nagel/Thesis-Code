import torch

from ..networks.srnn import SRNN
from ..tasks import Task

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