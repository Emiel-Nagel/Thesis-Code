import numpy as np
from pathlib import Path
import json
from enum import Enum
from typing import Literal, Annotated, Callable
from functools import partial

from ...config_registry import register_config, Group

class Neuron(Enum):
    EXCITATORY = 1
    PV = 2
    SOM = 3
    INHIBITORY = 4

register_sampler_config = partial(register_config, "neuron_sampler", exclude=["n_neurons"])
NeuronSampler = Annotated[Callable[[int], list[Neuron]], Group("neuron_sampler")]

@register_sampler_config("exc_pv_som")
def sample_exc_pv_som_neurons(n_neurons: int, p_pv: float, p_som: float) -> list[Neuron]:
    n_pv = round(p_pv * n_neurons)
    n_som = round(p_som * n_neurons)
    n_exc = n_neurons - n_pv - n_som
    assert n_exc > 0, f"p_pv + p_som = {p_pv + p_som}, which is >= 1.0, so there would be no excitatory neurons left"
    return [Neuron.EXCITATORY]*n_exc + [Neuron.PV]*n_pv + [Neuron.SOM]*n_som

@register_sampler_config("exc_inh")
def sample_exc_inh_neurons(n_neurons: int, p_inh: float) -> list[Neuron]:
    n_inh = round(p_inh * n_neurons)
    n_exc = n_neurons - n_inh
    assert n_exc > 0, f"p_inh = {p_inh}, which is >= 1.0, so there would be no excitatory neurons left"
    return [Neuron.EXCITATORY]*n_exc + [Neuron.INHIBITORY]*n_inh

@register_sampler_config("exc")
def sample_exc_neurons(n_neurons: int) -> list[Neuron]:
    return [Neuron.EXCITATORY]*n_neurons

def sort_neuron_layer(layer: list[Neuron]) -> list[Neuron]:
    return sorted(layer, key=lambda n: n.value)

def get_neuron_range(neurons: list[Neuron] | np.ndarray, neuron_value: Literal[1, 2, 3, 4]) -> tuple[int, int]:
    if not isinstance(neurons, np.ndarray):
        neurons = np.array([n.value for n in neurons], dtype=np.int8)
    
    return (
        np.min(np.where(neurons == neuron_value)),
        np.max(np.where(neurons == neuron_value))
    )

def get_neuron_ranges(neurons: list[Neuron] | np.ndarray, neuron_map: dict[str, int]) -> dict[str, tuple[int, int]]:
    if not isinstance(neurons, np.ndarray):
        neurons = np.array([n.value for n in neurons], dtype=np.int8)
    
    build_range = lambda value: (
        np.min(np.where(neurons == value)),
        np.max(np.where(neurons == value))
    )
    return {k: build_range(v) for k, v in neuron_map.items()}

def neurons_to_array_mapping(neurons: list[Neuron], layer_i: int) -> dict[str, np.ndarray]:
    neurons_array = np.array([n.value for n in neurons], dtype=np.int8),
    neuron_map = json.dumps({member.name: member.value for member in set(neurons)})
    # neuron_map = np.array(neuron_map, dtype='<U36')
    return {f"neurons_{layer_i}": neurons_array, f"neuron_map_{layer_i}": neuron_map}

def save_neurons(neurons_dir: Path, neurons: list[Neuron], layer_i: int) -> None:
    file_path = neurons_dir / f"neurons_layer_{layer_i}.npz"
    file_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        file_path,
        neurons=np.array([n.value for n in neurons], dtype=np.int8),
        neuron_map=json.dumps({member.name: member.value for member in set(neurons)})
    )

def load_neurons(neurons_dir: Path, layer_i: int) -> tuple[np.ndarray, dict[str, int], dict[str, tuple[int, int]]]:
    data = np.load(neurons_dir / f"neurons_layer_{layer_i}.npz")
    neurons = data["neurons"]
    neuron_map = json.loads(str(data["neuron_map"]))
    neuron_ranges = get_neuron_ranges(neurons, neuron_map)
    return neurons, neuron_map, neuron_ranges