import torch
import snntorch as snn
from snntorch.surrogate import fast_sigmoid
from typing import Literal, Protocol
from hydra_zen import builds
from dataclasses import dataclass
from functools import partial

from ....config_registry import register_config, link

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
class NeuronModelConfigBase:
    use_daleslaw: bool = True
    threshold: float = 1.0
    learn_beta: bool = True
    learn_threshold: bool = False
    learn_recurrent: bool = True
    reset_mechanism: str = "zero"

register_neuron_config = partial(register_config, "neuron_models", partial=True, exclude=["beta", "rec_matrix"], bases=(NeuronModelConfigBase,), spike_grad=builds(fast_sigmoid, slope=25))

@register_neuron_config("rleaky")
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

@register_neuron_config("rsynaptic")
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

@register_neuron_config("alifrleaky")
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

NeuronModelType = MaskedRLeaky | MaskedRSynaptic | MaskedALIFRLeaky

@link("neuron_models", default="rleaky")
class NeuronModelFactory(Protocol):     # use this type when a function needs a neuron model when building the net
    """A neuron class with its config values already bound. Only the runtime data is still missing (beta, rec_matrix)."""
    def __call__(self, *, beta: float | torch.Tensor, rec_matrix: torch.Tensor) -> NeuronModelType: ...

# Link, not a new type: 
# It tells the config registry that this parameter is filled by a variant from
# the "neuron_models" config group (rleaky, rsynaptic, ...). It is a factory, not a NeuronModelType, because
# `beta` and `rec_matrix` depend on the sampled neurons, so they only exist at runtime.
# The registry binds the YAML values (threshold, alpha, ...) and the caller supplies those two.