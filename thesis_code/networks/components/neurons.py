import torch
import snntorch as snn
from snntorch.surrogate import fast_sigmoid
from typing import Literal, Any
from hydra_zen import builds, instantiate, MISSING
from dataclasses import dataclass
from functools import partial

from ....hydra_utils import config_store, register_config

from .linears import DaleslawLinear, MaskedKaimingLinear
from .alif_implementation import ALIFRLeaky

class MaskedRecurrentMixin:
    def __init__(self, *args, rec_matrix: torch.Tensor, use_daleslaw: bool = True, **kwargs) -> None:
        assert rec_matrix.shape[0] == rec_matrix.shape[1], \
            f"expected a square matrix, got shape {tuple(rec_matrix.shape)}"

        rec_matrix = rec_matrix.clone()
        rec_matrix.fill_diagonal_(0.0)

        super().__init__(*args, **kwargs)
        self.recurrent = DaleslawLinear(rec_matrix) if use_daleslaw else MaskedKaimingLinear(rec_matrix)
        self.recurrent.zero_diagonal()
        if not self.learn_recurrent:
            for param in self.recurrent.parameters():
                param.requires_grad = False

        self._state: tuple[torch.Tensor, ...] = self.reset_mem()

    def reset(self) -> None:
        self.recurrent.reset()
        self._state = self.reset_mem()

    def get_recurrent_weights(self) -> torch.Tensor:
        return self.recurrent.get_weights()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._state = super().forward(x, *self._state)
        return self._state[0], self._state[-1]  # state has shape (spk, **extra_hidden, mem)

    def apply_daleslaw(self) -> None:
        if callable(getattr(self.recurrent, "apply_daleslaw", None)):
            self.recurrent.apply_daleslaw()

@dataclass
class NeuronConfig:
    use_daleslaw: bool = True
    threshold: float = 1.0
    learn_beta: bool = True
    learn_threshold: bool = False
    learn_recurrent: bool = True
    reset_mechanism: str = "zero"

create_neuron_config = partial(register_config, "neuron", exclude=["beta", "rec_matrix"], bases=(NeuronConfig,), spike_grad=builds(fast_sigmoid, slope=25))

@create_neuron_config("rleaky")
class MaskedRLeaky(MaskedRecurrentMixin, snn.RLeaky):
    def __init__(
        self,
        beta: float | torch.Tensor,
        rec_matrix: torch.Tensor,
        *,
        use_daleslaw: bool = True,
        threshold: float = 1.0,
        spike_grad: torch.autograd.Function = fast_sigmoid(slope=25),
        learn_beta: bool = True,
        learn_threshold: bool = False,
        learn_recurrent: bool = True,
        reset_mechanism: Literal["subtract", "zero"] = "zero",
    ) -> None:
            super().__init__(
                beta=beta,
                rec_matrix=rec_matrix,
                use_daleslaw=use_daleslaw,
                threshold=threshold,
                spike_grad=spike_grad,
                learn_beta=learn_beta,
                learn_threshold=learn_threshold,
                learn_recurrent=learn_recurrent,
                reset_mechanism=reset_mechanism,
                init_hidden=False,
                linear_features=rec_matrix.shape[0],
            )

@create_neuron_config("rsynaptic")
class MaskedRSynaptic(MaskedRecurrentMixin, snn.RSynaptic):
    def __init__(
        self,
        alpha: float | torch.Tensor,
        beta: float | torch.Tensor,
        rec_matrix: torch.Tensor,
        *,
        use_daleslaw: bool = True,
        threshold: float = 1.0,
        spike_grad: torch.autograd.Function = fast_sigmoid(slope=25),
        learn_beta: bool = True,
        learn_threshold: bool = False,
        learn_recurrent: bool = True,
        reset_mechanism: Literal["subtract", "zero"] = "zero",
    ) -> None:
            super().__init__(
                alpha=alpha,
                beta=beta,
                rec_matrix=rec_matrix,
                use_daleslaw=use_daleslaw,
                threshold=threshold,
                spike_grad=spike_grad,
                learn_beta=learn_beta,
                learn_threshold=learn_threshold,
                learn_recurrent=learn_recurrent,
                reset_mechanism=reset_mechanism,
                init_hidden=False,
                linear_features=rec_matrix.shape[0],
            )

@create_neuron_config("alifrleaky")
class MaskedALIFRLeaky(MaskedRecurrentMixin, ALIFRLeaky):
    def __init__(
        self,
        beta: float | torch.Tensor,
        beta_w: float | torch.Tensor,
        a: float | torch.Tensor,
        b: float | torch.Tensor,
        rec_matrix: torch.Tensor,
        *,
        use_daleslaw: bool = True,
        threshold: float = 1.0,
        spike_grad: torch.autograd.Function = fast_sigmoid(slope=25),
        learn_beta: bool = True,
        learn_beta_w: bool = True,
        learn_a: bool = True,
        learn_b: bool = True,
        learn_threshold: bool = False,
        learn_recurrent: bool = True,
        reset_mechanism: Literal["subtract", "zero"] = "zero",
    ) -> None:
            super().__init__(
                beta=beta,
                beta_w=beta_w,
                a=a,
                b=b,
                learn_beta_w=learn_beta_w,
                learn_a=learn_a,
                learn_b=learn_b,
                rec_matrix=rec_matrix,
                use_daleslaw=use_daleslaw,
                threshold=threshold,
                spike_grad=spike_grad,
                learn_beta=learn_beta,
                learn_threshold=learn_threshold,
                learn_recurrent=learn_recurrent,
                reset_mechanism=reset_mechanism,
                init_hidden=False,
                linear_features=rec_matrix.shape[0],
            )

NeuronType = MaskedRLeaky | MaskedRSynaptic | MaskedALIFRLeaky

def instantiate_neurons(neuron_config: Any, beta: float | torch.Tensor, rec_matrix: torch.Tensor) -> NeuronType:
    return instantiate(neuron_config)(beta=beta, rec_matrix=rec_matrix)