import torch
import torch.nn as nn
from scipy import stats
from functools import partial
from typing import Protocol

from ...parameter_sampling import tau_to_beta, sample_heterogeneous_uniform, sample_heterogeneous_normal
from ....config_registry import register_config, link

from .neurons import Neuron

"""
Decay ranges based on:
https://neuroelectro.org/datatable/neuron/46626.html

Excitatory:     10.5 + 5.1 SD
PV:             4.0  + 1.8 SD
SOM:            11.8 + 4.6 SD
"""

def _get_uniform_bounds(mean: float, std: float, confidence: float = 0.80) -> tuple[float, float]:
    low, high = stats.norm.interval(confidence, loc=mean, scale=std)
    low = max(low, 1e-8)
    return (low, high)

decay_ranges: dict[str, tuple[float, float]] = {
    "EXCITATORY":   _get_uniform_bounds(mean=10.5, std=5.1),
    "PV":           _get_uniform_bounds(mean= 4.0, std=1.8),
    "SOM":          _get_uniform_bounds(mean=11.8, std=4.6)
}

register_decay_sampler_config = partial(register_config, "decay_sampler", exclude=["dt", "neurons"])

@register_decay_sampler_config("single_value")
def sample_decays_single_value(dt: float, neurons: list[Neuron], tau_single_value: float) -> torch.Tensor:
    sampled_taus = torch.ones(len(neurons)) * tau_single_value
    return tau_to_beta(dt, sampled_taus)

@register_decay_sampler_config("uniform")
def sample_decays_uniform(dt: float, neurons: list[Neuron], tau_upper: float, tau_lower: float) -> torch.Tensor:
    sampled_taus = sample_heterogeneous_uniform(n=len(neurons), upper=tau_upper, lower=tau_lower)
    return tau_to_beta(dt, sampled_taus)

@register_decay_sampler_config("normal")
def sample_decays_normal(dt: float, neurons: list[Neuron], tau_mean: float, tau_std: float) -> torch.Tensor:
    sampled_taus = sample_heterogeneous_normal(n=len(neurons), mean=tau_mean, std=tau_std).clamp(min=dt)    # ensure no negative time constants get sampled
    return tau_to_beta(dt, sampled_taus)

@register_decay_sampler_config("biological")
def sample_decays_biological(dt: float, neurons: list[Neuron]) -> torch.Tensor:
    tau_lower_bounds = torch.tensor([decay_ranges[neuron.name][0] for neuron in neurons])
    tau_upper_bounds = torch.tensor([decay_ranges[neuron.name][1] for neuron in neurons])
    sampled_taus = sample_heterogeneous_uniform(len(neurons), tau_upper_bounds, tau_lower_bounds)
    return tau_to_beta(dt, sampled_taus)

@link("decay_sampler")
class DecaySampler(Protocol):
    """A decay sampling recipe with its config values already bound (tau_mean, tau_std, ...). Only 'dt' and 'neurons' are missing."""
    def __call__(self, *, dt: float, neurons: list[Neuron]) -> torch.Tensor: ...





class FloatingBeta(nn.Module):
    def __init__(self, taus: torch.Tensor, dt: float = 0.001) -> None:
        super().__init__()
        self.register_buffer("taus", taus)
        self.dt = dt
        self.register_parameter("log_tau_scale", nn.Parameter(torch.zeros(()), requires_grad=True))     # having log scale means it can't go negative, which is necessary for the decay to be valid. Inits at 1.0

    def forward(self) -> torch.Tensor:
        return tau_to_beta(self.dt, self.taus * self.log_tau_scale.exp())

def get_floating_beta_ee_pv_som(neurons: list[Neuron], dt: float, device: torch.device) -> FloatingBeta:
    tau_lower_bounds = torch.tensor([decay_ranges[neuron.name][0] for neuron in neurons], device=device)
    tau_upper_bounds = torch.tensor([decay_ranges[neuron.name][1] for neuron in neurons], device=device)
    taus = sample_heterogeneous_uniform(len(neurons), tau_upper_bounds, tau_lower_bounds, device)
    return FloatingBeta(taus, dt=dt).to(device)