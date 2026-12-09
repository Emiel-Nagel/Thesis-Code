import torch
from functools import partial
from typing import Annotated, Callable

from ..config_registry import register_config, Group
from ..loss_functions import CrossEntropy
from ..task_datasets import SHD, SHD_Summed

from .core import Task

register_task_config = partial(register_config, "tasks", partial=True, exclude=["batch_size", "n_timepoints", "device"])

@register_task_config("classify_SHD")
class ClassifySHD(Task):
    def __init__(self, device: torch.device, *, batch_size: int, n_timepoints: int) -> None:
        trainloader, testloader, input_dim, classes = SHD.get_SHD_dataset(
            batch_size=batch_size, device=device, n_timepoints=n_timepoints,
        )
        super().__init__(
            dt=1.0 / n_timepoints,   # 1 second over 200 timepoints gives dt = 0.005 seconds        TODO: make sure all input samples are cut to 1 second
            batch_size=batch_size,
            n_timepoints=n_timepoints,
            device=device,
            trainloader=trainloader,
            testloader=testloader,
            input_dim=input_dim,
            output_dim=len(classes),
            download_dataset=partial(SHD.download_SHD_dataset, n_timepoints, re_download=False),
            compute_loss=CrossEntropy.compute_loss,
            measure_accuracy=CrossEntropy.measure_accuracy,
        )

@register_task_config("classify_SHD_summed")
class ClassifySummedSHD(Task):
    def __init__(self, device: torch.device, *, batch_size: int, n_timepoints: int) -> None:
        trainloader, testloader, input_dim, classes = SHD_Summed.get_SHD_Summed_dataset(
            batch_size=batch_size, device=device, n_timepoints=n_timepoints,
        )
        super().__init__(
            dt=1.0 / n_timepoints,   # 1 second over 200 timepoints gives dt = 0.005 seconds        TODO: make sure all input samples are cut to 1 second
            batch_size=batch_size,
            n_timepoints=n_timepoints,
            device=device,
            trainloader=trainloader,
            testloader=testloader,
            input_dim=input_dim,
            output_dim=len(classes),
            download_dataset=partial(SHD_Summed.download_SHD_dataset, n_timepoints, re_download=False),
            compute_loss=CrossEntropy.compute_loss_multi_target,
            measure_accuracy=CrossEntropy.measure_accuracy_multi_target,
        )

TaskFactory = Annotated[Callable[[torch.device], Task], Group("tasks")]