from typing import Annotated, Callable
from pathlib import Path

from ..config_registry import register_config, Group
from ..parameter_sampling import tau_to_beta
# from ..training.recording import save_neurons

from .neuron_emulation.neurons import Neuron, NeuronSampler, sample_exc_neurons, neurons_to_array_mapping, save_neurons
from .neuron_emulation.decays import DecaySampler
from .neuron_emulation.connectivity import build_recurrent_matrix, build_forward_matrix, build_forward_matrix_output
from .components.neuron_models import NeuronModelType, NeuronModelFactory
from .components.connections import ConnectionFactory
from .components.output_layer import OutputLayer
from .srnn import SRNN
    
@register_config("layers", "standard", exclude=["dt"])
def build_layer(dt: float, n_neurons: int, neuron_sampler: NeuronSampler, beta_sampler: DecaySampler, neuron_model: NeuronModelFactory) -> tuple[list[Neuron], NeuronModelType]:
    neurons = neuron_sampler(n_neurons)
    beta = beta_sampler(dt, neurons)
    rec_matrix = build_recurrent_matrix(neurons)
    return neurons, neuron_model(beta, rec_matrix)

LayerFactory = Annotated[Callable[[float], tuple[list[Neuron], NeuronModelType]], Group("layers")]

@register_config("net", "standard", exclude=["dt", "output_dir", "input_dim", "output_dim"])
def build_net(dt: float, output_dir: Path, input_dim: int, output_dim: int, *, layers: list[LayerFactory], connections: list[ConnectionFactory], tau_out: float) -> SRNN:
    assert len(connections) == len(layers) + 1, \
        f"need {len(layers) + 1} connections for {len(layers)} layers, got {len(connections)}"

    neurons_pre = sample_exc_neurons(input_dim)
    forward_connections, rec_layers = [], []

    neurons_dir = output_dir / "neurons"
    for i, (make_layer, make_connection) in enumerate(zip(layers, connections[:-1])):       # don't include the final connection, that's for the output
        neurons, neuron_instance = make_layer(dt=dt)
        save_neurons(neurons_dir, neurons, i)
        forward_matrix = build_forward_matrix(neurons_pre, neurons)

        forward_connections += [make_connection(forward_matrix)]
        rec_layers += [neuron_instance]
        neurons_pre = neurons

    forward_connections += [connections[-1](build_forward_matrix_output(neurons_pre, output_dim))]
    return SRNN(
        connections=forward_connections,
        rec_layers=rec_layers,
        out_layer=OutputLayer(tau_to_beta(dt, tau_out))
    )