import torch

def tau_to_beta(dt: float, tau: float | torch.Tensor) -> torch.Tensor:
    """
    Computes 'beta = exp(-dt / tau)', implemented from:
    Friedemann Zenke, Tim P. Vogels; The Remarkable Robustness of Surrogate Gradient Learning for Instilling Complex Function in Spiking Neural Networks. Neural Comput 2021; 33 (4): 899-925. doi: https://doi.org/10.1162/neco_a_01367
    """
    return torch.exp(-dt / torch.as_tensor(tau))

def sample_heterogeneous_uniform(n: int, upper: float | torch.Tensor, lower: float | torch.Tensor) -> torch.Tensor:
    return torch.rand(n) * (upper - lower) + lower

def sample_heterogeneous_normal(n: int, mean: float, std: float) -> torch.Tensor:
    return (torch.randn(n) * std + mean)