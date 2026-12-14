import torch
import snntorch as snn
from snntorch.surrogate import fast_sigmoid
from typing import Literal, Annotated, Callable
from functools import partial

from ...config_registry import register_config, Group

from ...parameter_sampling import sample_heterogeneous_uniform, tau_to_beta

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

    def reset_state(self) -> None:
        self.recurrent.reset()
        self._state = self.reset_mem()

    def get_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.recurrent.get_weights()

    def get_decays(self) -> torch.Tensor:
        return self.beta.clone().detach()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._state = super().forward(x, *self._state)
        return self._state[0], self._state[-1]  # state has shape (spk, **extra_hidden, mem)

    def apply_daleslaw(self) -> None:
        if callable(getattr(self.recurrent, "apply_daleslaw", None)):
            self.recurrent.apply_daleslaw()

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        self._state = tuple(fn(s) for s in self._state)
        return self

register_neuron_config = partial(register_config, "neuron_models", partial=True, exclude=["beta", "rec_matrix"])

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
        beta: float | torch.Tensor,
        rec_matrix: torch.Tensor,
        *,
        alpha: float | torch.Tensor,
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

@register_config("alif_coupling", "uniform", partial=True, exclude=["n_neurons"])
def sample_uniform(n_neurons: int, *, lower: float, upper: float) -> torch.Tensor:
    return sample_heterogeneous_uniform(n_neurons, lower=lower, upper=upper)

@register_config("alif_decay", "sample_beta_w", partial=True, exclude=["dt", "n_neurons"])
def sample_beta_w(dt: float, n_neurons: int, *, tau_lower: float, tau_upper: float) -> torch.Tensor:
    if not 0 < tau_lower <= tau_upper:
        raise ValueError(f"need 0 < tau_lower <= tau_upper, got {tau_lower}, {tau_upper}")
    taus = sample_heterogeneous_uniform(n_neurons, lower=tau_lower, upper=tau_upper)
    return tau_to_beta(dt, taus).clamp_(0.0, 1.0)

BetaWSampler = Annotated[Callable[[float, int], torch.Tensor], Group("alif_decay")]
CouplingSampler = Annotated[Callable[[int], torch.Tensor], Group("alif_coupling")]

@register_neuron_config("alifrleaky")
class MaskedALIFRLeaky(MaskedRecurrentMixin, ALIFRLeaky):
    def __init__(
        self,
        beta: float | torch.Tensor,
        rec_matrix: torch.Tensor,
        *,
        beta_w: BetaWSampler,
        a: CouplingSampler,
        b: CouplingSampler,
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
            n_neurons = rec_matrix.shape[0]
            super().__init__(
                beta=beta,
                beta_w=beta_w(5, n_neurons),
                a=a(n_neurons),
                b=b(n_neurons),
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
NeuronModelFactory = Annotated[Callable[[float | torch.Tensor, torch.Tensor], NeuronModelType], Group("neuron_models", default="rleaky")]

# NeuronModelFactory is a link. It specifies an initialized neuronmodel is required at the location of usage.
# It tells the config registry that this parameter is filled by a variant from the "neuron_models" config group (rleaky, rsynaptic, ...). 
# It is a factory, not a NeuronModelType, because `beta` and `rec_matrix` depend on the sampled neurons, so they only exist at runtime.
# The registry binds the YAML values (threshold, alpha, ...) and the caller supplies those two.