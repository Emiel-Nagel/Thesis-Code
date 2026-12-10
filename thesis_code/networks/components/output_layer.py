import torch
import torch.nn as nn
import snntorch as snn

class OutputLayer(nn.Module):
    def __init__(self, beta: float) -> None:
        super().__init__()
        self.neurons = snn.Leaky(beta=beta, init_hidden=False, reset_mechanism='none')
        self.mem = self.neurons.init_leaky()

    def reset_state(self) -> None:
        self.mem = self.neurons.init_leaky()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spk, self.mem = self.neurons(x, self.mem)
        return spk, self.mem