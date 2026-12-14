import torch
import torch.nn as nn
from itertools import chain

from .components.linears import DaleslawLinear
from .components.connections import Connection
from .components.neuron_models import NeuronModelType
from .components.output_layer import OutputLayer

class SRNN(nn.Module):
    def __init__(self, connections: list[Connection], rec_layers: list[NeuronModelType], out_layer: OutputLayer) -> None:
        super().__init__()

        self.connections = nn.ModuleList(connections)
        self.rec_layers = nn.ModuleList(rec_layers)
        self.out_layer = out_layer

    def reset(self) -> None:
        for module in chain(self.connections + self.rec_layers + [self.out_layer]):
            module.reset_state()

    def get_weights(self) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
        ws_forw = [connection.get_weights() for connection in self.connections]
        ws_rec = [layer.get_weights() for layer in self.rec_layers]
        return ws_forw, ws_rec

    def get_decays(self) -> list[torch.Tensor]:
        return [layer.get_decays() for layer in self.rec_layers]

    def forward(self, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        spk_outs, mem_outs = [], []
        hidden_spks = [[] for _ in range(len(self.rec_layers))]
        hidden_mems = [[] for _ in range(len(self.rec_layers))]

        for step in range(data.size(0)):
            x = data[step]
            for i, (connection, layer) in enumerate(zip(self.connections[:-1], self.rec_layers)):
                x, m = layer(connection(x))
                hidden_spks[i].append(x)
                hidden_mems[i].append(m)

            x = self.connections[-1](x)
            spk_out, mem_out = self.out_layer(x)
            spk_outs.append(spk_out)
            mem_outs.append(mem_out)

        return torch.stack(spk_outs, dim=0), torch.stack(mem_outs, dim=0), [torch.stack(spks_h, dim=0) for spks_h in hidden_spks], [torch.stack(mem_h, dim=0) for mem_h in hidden_mems]

    def forward_sequence(self, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:        
        hidden_spks, hidden_mems = [], []

        x_seq = data
        for connection, layer in zip(self.connections[:-1], self.rec_layers):
            x_seq = connection(x_seq)
            spks, mems = zip(*[layer(x_seq[step]) for step in range(x_seq.size(0))])
            x_seq = torch.stack(spks, dim=0)
            hidden_spks.append(x_seq)
            hidden_mems.append(torch.stack(mems, dim=0))
            
        x_seq = self.connections[-1](x_seq)
        spk_outs, mem_outs = zip(*[self.out_layer(x_seq[step]) for step in range(x_seq.size(0))])
        return torch.stack(spk_outs, dim=0), torch.stack(mem_outs, dim=0), hidden_spks, hidden_mems

    def apply_daleslaw(self) -> None:
        for m in self.modules():
            if isinstance(m, DaleslawLinear):
                m.apply_daleslaw()

    def constrain_betas(self) -> None:
        for layer in self.rec_layers:
            layer.clamp_beta()

    def get_gradients(self) -> torch.Tensor:
        grads = [p.grad for p in self.parameters() if p.grad is not None]
        if grads:
            n = sum(g.numel() for g in grads)
            max_grad = torch.stack(torch._foreach_norm(grads, float("inf"))).max()
            avg_grad = torch.stack(torch._foreach_norm(grads, 1)).sum() / n
        else:
            max_grad = avg_grad = torch.zeros(())
        return torch.stack([max_grad, avg_grad])