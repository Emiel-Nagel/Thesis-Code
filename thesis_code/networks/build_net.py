from dataclasses import dataclass
from typing import Protocol

from ...config_registry import register_config, link

from ..parameter_sampling import tau_to_beta

from .neuron_emulation.neurons import Neuron, NeuronSampler, sample_exc_neurons
from .neuron_emulation.decays import DecaySampler
from .neuron_emulation.connectivity import build_recurrent_matrix, build_forward_matrix, create_forward_matrix_output
from .components.neuron_models import NeuronModelType, NeuronModelFactory
from .components.connections import ConnectionFactory
from .components.output_layer import OutputLayer
from .srnn import SRNN

@dataclass(frozen=True)
class Layer:
    neurons: list[Neuron]
    neuron_instance: NeuronModelType
    
@register_config("layers", "standard", exclude=["dt"])
def build_layer(dt: float, n_neurons: int, neuron_sampler: NeuronSampler, beta_sampler: DecaySampler, neuron_model: NeuronModelFactory) -> Layer:
    neurons = neuron_sampler(n_neurons)
    beta = beta_sampler(dt, neurons)
    rec_matrix = build_recurrent_matrix(neurons)
    return Layer(neurons, neuron_instance=neuron_model(beta, rec_matrix))

@link("layers")
class LayerFactory(Protocol):
    """A layer recipe with n_neurons, samplers and neuron model already bound. Only 'dt' is missing."""
    def __call__(self, *, dt: float) -> Layer: ...

@register_config("net", "standard", exclude=["dt", "input_dim", "output_dim", "seed"])
def build_net(dt: float, seed:int, input_dim: int, output_dim: int, layers: list[LayerFactory], connections: list[ConnectionFactory], tau_out: float) -> SRNN:
    neurons_pre = sample_exc_neurons(input_dim)
    modules = []
    for make_layer, make_connection in zip(layers, connections):
        layer = make_layer(dt=dt)
        forward_matrix = build_forward_matrix(neurons_pre, layer.neurons)
        modules += [make_connection(forward_matrix), layer.neuron_instance]
        neurons_pre = layer.neurons

    modules += [create_forward_matrix_output(seed, layer.neurons, output_dim),
                OutputLayer(tau_to_beta(dt, tau_out))]

    return SRNN(modules=modules)