from typing import Callable

from ...hydra_utils import register_config

from .neuron_emulation.neurons import Neuron
from .neuron_emulation.connectivity import build_recurrent_matrix
from .components.neurons import NeuronType, instantiate_neurons, NeuronConfig

@register_config("layer", "layer_config", exclude=["neuron_sampler", "neuron_config"], partial=False)
def build_layer(n_neurons: int, neuron_sampler: Callable, neuron_config: NeuronConfig) -> NeuronType:
    neurons: list[Neuron] = neuron_sampler(n_neurons)
    beta = 
    rec_matrix = build_recurrent_matrix(neurons)
    return instantiate_neurons(neuron_config, beta, rec_matrix)

