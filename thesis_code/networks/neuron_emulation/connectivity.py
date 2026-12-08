import torch
import numpy as np
from pathlib import Path

from .neurons import Neuron

connectivity_rules = {
    "EXCITATORY": {
        "EXCITATORY": 1,
        "PV": 1,
        "SOM": 1,
        "INHIBITORY": 1,
    },
    "PV": {
        "EXCITATORY": -1,
        "PV": -1,
        "SOM": 0,
        "INHIBITORY": 0,
    },
    "SOM": {
        "EXCITATORY": -1,
        "PV": -1,
        "SOM": 0,      # should be 0
        "INHIBITORY": 0,
    },
    "INHIBITORY": {
        "EXCITATORY": -1,
        "PV": -1,
        "SOM": -1,
        "INHIBITORY": -1,
    },
}

type_order = list(Neuron)  # [EXCITATORY, PV, SOM]
type_matrix = torch.tensor(
    [[connectivity_rules[a.name][b.name] for b in type_order] for a in type_order],
    dtype=torch.int8,
)

def remove_self_connections(rec_matrix: torch.Tensor) -> torch.Tensor:
    return rec_matrix.fill_diagonal_(0.0)

def build_recurrent_matrix(neurons: list[Neuron]) -> torch.Tensor:
    type_idx = torch.tensor([type_order.index(n) for n in neurons], dtype=torch.long)
    rec_matrix = type_matrix[type_idx][:, type_idx]
    return remove_self_connections(rec_matrix)

def prune_recurrent_matrix(rec_matrix: torch.Tensor) -> torch.Tensor:
    """
    Scrambles all inhibitory and nonexistent connections, but keeps excitatory connections the same.
    """
    pruned_matrix = rec_matrix.clone()
    mask = (rec_matrix == 0) | (rec_matrix == -1)
    vals = rec_matrix[mask]
    perm = torch.randperm(vals.numel(), device=rec_matrix.device)
    pruned_matrix[mask] = vals[perm]
    return pruned_matrix

def build_forward_matrix(neurons_pre: list[Neuron], neurons_post: list[Neuron]) -> torch.Tensor:
    type_idx_pre = torch.tensor([type_order.index(n) for n in neurons_pre], dtype=torch.long)
    type_idx_post = torch.tensor([type_order.index(n) for n in neurons_post], dtype=torch.long)
    return type_matrix[type_idx_pre][:, type_idx_post]

def build_forward_matrix_output(neurons: list[Neuron], output_dim: int) -> torch.Tensor:
    """
    Ensures only excitatory neurons in the hidden layer connect to the output layer.
    Weights are a balance of positive and negative, ensured by creating a checkerboard pattern pattern.
    Make sure both dims are even numbers, else the individual rows and columns will sum to +1 or -1, which creates a slight bias.
    """
    mask = torch.tensor([n is Neuron.EXCITATORY for n in neurons])
    rank = mask.cumsum(0) - 1
    signs = 1 - 2 * ((rank[:, None] + torch.arange(output_dim)) % 2)
    return (signs * mask[:, None]).to(torch.int8)

# def build_pruned_matrix(rec_matrix: torch.Tensor) -> torch.Tensor:
#     """
#     Constructs a new pruned matrix where all connections are scrambled.
#     """
#     n_neurons = rec_matrix.numel()
#     n_zero = int((rec_matrix == 0).sum())
#     n_inh = int((rec_matrix == -1).sum())

#     perm = torch.randperm(n_neurons)
#     pruned_matrix = torch.ones(n_neurons, dtype=rec_matrix.dtype)

#     pruned_matrix[perm[:n_zero]] = 0
#     pruned_matrix[perm[n_zero:n_zero + n_inh]] = -1

#     return pruned_matrix.view_as(rec_matrix)

# def build_recurrent_and_pruned_matrices(neurons: list[Neuron]) -> tuple[torch.Tensor, torch.Tensor]:
#     rec_matrix = build_recurrent_matrix(neurons)
#     pruned_matrix = prune_recurrent_matrix(rec_matrix)

#     print(f"shapes are equal = {rec_matrix.shape == pruned_matrix.shape}")
#     print(f"number of connections = {np.prod(rec_matrix.shape)} and {np.prod(pruned_matrix.shape)}")
#     print(f"number of alive connections = {rec_matrix.count_nonzero()} and {pruned_matrix.count_nonzero()}")

#     for v in (-1, 0, 1):
#         assert (rec_matrix == v).sum() == (pruned_matrix == v).sum(), f"mismatch for value {v}"
        
#     return rec_matrix, pruned_matrix

def _filename(is_control: bool) -> str:
    return "control_net_weight_masks.npz" if is_control else "net_weights_masks.npz"

def save_matrices(output_dir: Path, matrices: list[torch.Tensor], names: list[str], is_control: bool = False) -> None:
    if len(set(names)) != len(names):
        raise ValueError("names must be unique")
    
    out_dict = {n: m.detach().cpu().numpy() for n, m in zip(names, matrices, strict=True)}
    np.savez_compressed(output_dir / _filename(is_control), **out_dict)

def load_matrices(work_dir: Path, is_control: bool = False) -> dict[str, np.ndarray]:
    with np.load(work_dir / _filename(is_control)) as data:
        return dict(data.items())

def sample_exc_inh_recurrent_matrices(n_neurons: int, p_inh: float) -> torch.Tensor:
    n_inh = round(p_inh * n_neurons)
    n_exc = n_neurons - n_inh
    one_dim_tensor = torch.cat([torch.ones(n_exc), -torch.ones(n_inh)])
    return one_dim_tensor.unsqueeze(1).expand(-1, n_neurons).clone()