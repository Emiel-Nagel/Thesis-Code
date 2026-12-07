import torch
import torch.nn as nn
from typing import Any, Optional, Literal
from dataclasses import dataclass, field, asdict

from ....parameter_sampling import SamplingConfig
from ...neuron_emulation.decays import FloatingBeta
from ..neuron_models import MaskedRLeaky, MaskedRSynaptic
from ..alif_implementation import MaskedALIFRLeaky
from ..linears import DaleslawLinear, MaskedKaimingLinear

class RecurrentLayer(nn.Module):
    def __init__(self,
        forward_matrix: torch.Tensor,
        recurrent_matrix: torch.Tensor,
        beta_min: torch.Tensor,
        beta_max: torch.Tensor,
        refractory_period: int = 0,
        use_daleslaw: bool = True,

    ) -> None:
        super().__init__()

        self.register_buffer("beta_min", beta_min, persistent=False)
        self.register_buffer("beta_max", beta_max, persistent=False)

        self.n_neurons = recurrent_matrix.shape[0]

        assert forward_matrix.shape[1] == self.n_neurons, \
            f"forward_matrix outputs {forward_matrix.shape[1]} neurons, recurrent_matrix has {self.n_neurons}"

        self.weights = MaskedKaimingLinear(forward_matrix)
        # self.weights = DaleslawLinear(forward_matrix) if use_daleslaw else MaskedKaimingLinear(forward_matrix)

        assert isinstance(refractory_period, int) and refractory_period >= 0, \
            "refractory_period is set incorrectly"

        self.refractory_period = refractory_period
        self.refractory_buffer: torch.Tensor | None = None

    @torch.no_grad()
    def clamp_beta(self) -> None:
        self.neurons.beta.clamp_(self.beta_min, self.beta_max)

    def reset(self) -> None:
        self._reset_neuron_state()
        self.weights.reset()
        self.refractory_buffer = None

    def _reset_neuron_state(self) -> None:
        raise NotImplementedError

    def get_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.weights.get_weights(), self.neurons.get_recurrent_weights()

    def _compute_refractory_period(self, spk: torch.Tensor, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sets a mask to mute all spiking activity for a neuron activity for n timesteps after this neuron has spiked has occurred.
        Also keeps membrane potential at 0 (in snntorch language. This corresponds with -70mV in real-life).
        It leaves the synapses of SynapticRecurrentLayer alone.
        It also will not be considered in the backprop computation.

        Inspired by:
        Li, Yang, Xinyi Zeng, Zhe Xue, Pinxian Zeng, Zikai Zhang, and Yan Wang. 2025. 
        “Incorporating the Refractory Period into Spiking Neural Networks through Spike-Triggered Threshold Dynamics.” 
        In arXiv [Cs.CV]. September 22. arXiv. https://doi.org/10.48550/arXiv.2509.17769.
        """
        if self.refractory_period <= 0:
            return spk, mem

        if self.refractory_buffer is None or self.refractory_buffer.shape != spk.shape:
            self.refractory_buffer = torch.zeros_like(spk, dtype=torch.int16)

        refractory = self.refractory_buffer > 0
        spk = spk.masked_fill(refractory, 0.0)                      # disable spiking for neurons in refractory periods
        # mem = torch.where(refractory, torch.zeros_like(mem), mem)   # clamp mems to 0 for neurons in refractory periods, disabled for now

        self.refractory_buffer = torch.where(
            spk > 0,
            torch.full_like(self.refractory_buffer, self.refractory_period),    # set the buffer to the integer number of timesteps the buffer should apply if spiking
            (self.refractory_buffer - 1).clamp_min(0),                          # decrease the buffer by 1 for each timestep and clamp to 0
        )
        return spk, mem

    def _step(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._step(self.weights(x))

    def forward_sequence(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_seq = self.weights(x_seq)
        spks, mems = zip(*[self._step(x) for x in x_seq.unbind(0)])
        return torch.stack(spks, dim=0), torch.stack(mems, dim=0)

class StandardRecurrentLayer(RecurrentLayer):
    def __init__(self,
        forward_matrix: torch.Tensor,
        recurrent_matrix: torch.Tensor,
        beta: torch.Tensor | float,
        learn_beta: bool,
        beta_min: torch.Tensor | float,
        beta_max: torch.Tensor | float,
        spike_grad: Any,
        threshold: torch.Tensor | float = 1.0,
        fully_learnable: bool = True,
        refractory_period: int = 0,
        use_daleslaw: bool = True,
        *args, **kwargs
    ) -> None:
        super().__init__(forward_matrix, recurrent_matrix, beta_min, beta_max, refractory_period, use_daleslaw)
        self.neurons = MaskedRLeaky(
            beta=beta,
            linear_features=self.n_neurons,
            init_hidden=False,
            spike_grad=spike_grad,
            learn_beta=learn_beta,
            rec_matrix=recurrent_matrix,
            threshold=threshold,
            reset_delay=False,
            use_daleslaw=use_daleslaw,
        )
        self.spk, self.mem = self.neurons.reset_mem()

    def _reset_neuron_state(self) -> None:
        self.spk, self.mem = self.neurons.reset_mem()
        self.neurons.reset_recurrent_weights()

    def _step(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spk, mem = self.neurons(x, self.spk, self.mem)
        self.spk, self.mem = self._compute_refractory_period(spk, mem)
        return self.spk, self.mem

class SynapticRecurrentLayer(RecurrentLayer):
    def __init__(self,
        forward_matrix: torch.Tensor,
        recurrent_matrix: torch.Tensor,
        alpha: torch.Tensor | float,
        beta: torch.Tensor | float,
        learn_beta: bool,
        beta_min: torch.Tensor | float,
        beta_max: torch.Tensor | float,
        spike_grad: Any,
        threshold: torch.Tensor | float = 1.0,
        fully_learnable: bool = True,
        refractory_period: int = 0,
        use_daleslaw: bool = True,
        *args, **kwargs
    ) -> None:
        super().__init__(forward_matrix, recurrent_matrix, beta_min, beta_max, refractory_period, use_daleslaw)
        self.neurons = MaskedRSynaptic(
            alpha=alpha,
            beta=beta,
            linear_features=self.n_neurons,
            init_hidden=False,
            spike_grad=spike_grad,
            learn_alpha=fully_learnable,
            learn_beta=learn_beta,
            rec_matrix=recurrent_matrix,
            threshold=threshold,
            reset_delay=False,
            use_daleslaw=use_daleslaw,
        )
        self.spk, self.syn, self.mem = self.neurons.reset_mem()

    def _reset_neuron_state(self) -> None:
        self.spk, self.syn, self.mem = self.neurons.reset_mem()
        self.neurons.reset_recurrent_weights()

    def _step(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spk, self.syn, mem = self.neurons(x, self.spk, self.syn, self.mem)
        self.spk, self.mem = self._compute_refractory_period(spk, mem)
        return self.spk, self.mem

class ALIFRecurrentLayer(RecurrentLayer):
    def __init__(self,
        forward_matrix: torch.Tensor,
        recurrent_matrix: torch.Tensor,
        beta: torch.Tensor | float,
        learn_beta: bool,
        beta_min: torch.Tensor | float,
        beta_max: torch.Tensor | float,
        beta_w: torch.Tensor | float,
        a: torch.Tensor | float,
        b: torch.Tensor | float,
        spike_grad: Any,
        threshold: torch.Tensor | float = 1.0,
        fully_learnable: bool = True,
        refractory_period: int = 0,
        use_daleslaw: bool = True,
        *args, **kwargs
    ) -> None:
        super().__init__(forward_matrix, recurrent_matrix, beta_min, beta_max, refractory_period, use_daleslaw)
        self.neurons = MaskedALIFRLeaky(
            beta=beta,
            beta_w=beta_w,
            a=a,
            b=b,
            linear_features=self.n_neurons,
            init_hidden=False,
            spike_grad=spike_grad,
            learn_beta=learn_beta,
            learn_beta_w=fully_learnable,
            learn_a=fully_learnable,
            learn_b=fully_learnable,
            rec_matrix=recurrent_matrix,
            threshold=threshold,
            reset_delay=False,
            use_daleslaw=use_daleslaw,
        )
        self.spk, self.mem, self.adpt = self.neurons.reset_mem()

    def _reset_neuron_state(self) -> None:
        self.spk, self.mem, self.adpt = self.neurons.reset_mem()
        self.neurons.reset_recurrent_weights()

    def _step(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.spk, self.mem, self.adpt = self.neurons(x, self.spk, self.mem, self.adpt)
        return self.spk, self.mem

class ALIFFloatingBetaRecurrentLayer(RecurrentLayer):
    def __init__(self,
        forward_matrix: torch.Tensor,
        recurrent_matrix: torch.Tensor,
        floating_beta: FloatingBeta,
        # beta: torch.Tensor | float,
        beta_min: torch.Tensor | float,
        beta_max: torch.Tensor | float,
        beta_w: torch.Tensor | float,
        a: torch.Tensor | float,
        b: torch.Tensor | float,
        spike_grad: Any,
        threshold: torch.Tensor | float = 1.0,
        fully_learnable: bool = True,
        refractory_period: int = 0,
        use_daleslaw: bool = True,
        *args, **kwargs
    ) -> None:
        super().__init__(forward_matrix, recurrent_matrix, beta_min, beta_max, refractory_period, use_daleslaw)
        self.floating_beta = floating_beta
        self.neurons = MaskedALIFRLeaky(
            beta=self.floating_beta(),      # Gives current beta values, before training
            beta_w=beta_w,
            a=a,
            b=b,
            linear_features=self.n_neurons,
            init_hidden=False,
            spike_grad=spike_grad,
            learn_beta=False,
            learn_beta_w=fully_learnable,
            learn_a=fully_learnable,
            learn_b=fully_learnable,
            rec_matrix=recurrent_matrix,
            threshold=threshold,
            reset_delay=False,
            use_daleslaw=use_daleslaw,
        )

    def _reset_neuron_state(self) -> None:
        self.spk, self.mem, self.adpt = self.neurons.reset_mem()
        self.neurons.reset_recurrent_weights()
        self.neurons.beta = self.floating_beta()

    def _step(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.spk, self.mem, self.adpt = self.neurons(x, self.spk, self.mem, self.adpt)
        return self.spk, self.mem

LAYER_CLASSES = {
    "lif": StandardRecurrentLayer,
    "synaptic": SynapticRecurrentLayer,
    "alif": ALIFRecurrentLayer,
    "aliffloatingbeta": ALIFFloatingBetaRecurrentLayer,
}

# @dataclass
# class RecurrentLayerConfig:
#     n_neurons: int
#     percent_pv: float
#     percent_som: float
#     rec_layer_type: Literal["standard", "synaptic", "alif"]
#     beta: SamplingConfig = field(default_factory=SamplingConfig)
#     beta_w: Optional[SamplingConfig] = None
#     a: Optional[SamplingConfig] = None
#     b: Optional[SamplingConfig] = None

#     def __post_init__(self) -> None:
#         required = {"beta_w", "a", "b"} if self.rec_layer_type == "alif" else set()
#         set_params = {p for p in ("beta_w", "a", "b") if getattr(self, p) is not None}
#         if set_params != required:
#             raise ValueError(f"{self.rec_layer_type} requires exactly {sorted(required)} "
#                              f"to be set, but got {sorted(set_params)}")