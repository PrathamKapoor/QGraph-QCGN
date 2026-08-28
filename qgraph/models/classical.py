"""Classical Graph Convolutional Networks (the baseline models).

Mathematical formulation used (Kipf & Welling-style layer as implemented by
``torch_geometric.nn.GCNConv``):

    H^(l+1) = activation( D~^(-1/2) A~ D~^(-1/2) H^(l) W^(l) )

where ``A~ = A + I`` is the adjacency with self-loops and ``D~`` its degree matrix.
Self-loops, symmetric normalization and the linear map are handled inside GCNConv;
dropout is applied between layers. See docs/architecture.md for the derivation notes.

Two task-specific classes exist deliberately (not one universal class):
GCNNodeClassifier  -> per-node logits from a single graph
GCNGraphClassifier -> per-graph logits after an explicit classical readout/pooling
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_add_pool, global_max_pool, global_mean_pool

from qgraph.errors import UnknownComponentError
from qgraph.utils.seeding import count_trainable_parameters

ACTIVATIONS = {"relu": F.relu, "tanh": torch.tanh, "gelu": F.gelu}

POOLINGS = {
    "mean": global_mean_pool,
    "sum": global_add_pool,
    "add": global_add_pool,
    "max": global_max_pool,
}


def resolve_activation(name: str):
    if name not in ACTIVATIONS:
        raise UnknownComponentError(
            f"Unknown activation '{name}'. Available: {sorted(ACTIVATIONS)}"
        )
    return ACTIVATIONS[name]


def resolve_pooling(name: str):
    if name not in POOLINGS:
        raise UnknownComponentError(f"Unknown pooling '{name}'. Available: {sorted(POOLINGS)}")
    return POOLINGS[name]


def _conv_stack(
    input_dim: int,
    hidden_dim: int,
    num_layers: int,
    activation_name: str,
    dropout: float,
) -> nn.ModuleList:
    """Stack of GCNConv layers; hidden width is constant after the first projection."""
    activation = resolve_activation(activation_name)
    layers = nn.ModuleList()
    dims = [input_dim] + [hidden_dim] * max(num_layers - 1, 0)
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        layers.append(GCNConv(d_in, d_out))
    layers.append(GCNConv(dims[-1], hidden_dim))
    return layers


class _ConvTrunk(nn.Module):
    """Shared message-passing trunk: convs + activations + dropout."""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float,
                 activation_name: str) -> None:
        super().__init__()
        self.convs = _conv_stack(input_dim, hidden_dim, num_layers, activation_name, dropout)
        self.activation = resolve_activation(activation_name)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = x
        for conv in self.convs[:-1]:
            h = F.dropout(self.activation(conv(h, edge_index)), p=self.dropout,
                          training=self.training)
        h = self.convs[-1](h, edge_index)
        # NOTE: activation intentionally NOT applied after the last conv here;
        # downstream heads apply their own nonlinearity policy. For the plain GCN
        # classifiers below the head is a bare Linear, matching the reference
        # two-layer semantics H2 = softmax(A X W1 W2) where the readout layer is linear.
        return h


class GCNNodeClassifier(nn.Module):
    """Classical GCN for node classification on one graph.

    forward(data, mask=None) -> logits [n_nodes, num_classes]; when ``mask`` is given,
    logits restricted to the selected nodes (used so training losses only touch splits).
    """

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.trunk = _ConvTrunk(input_dim, hidden_dim, num_layers, dropout, activation)
        self.head = nn.Linear(hidden_dim, num_classes)
        self.config = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes,
            "num_layers": num_layers,
            "dropout": dropout,
            "activation": activation,
        }

    def forward(self, data: Data, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.trunk(data.x, data.edge_index)
        logits = self.head(h)
        return logits[mask] if mask is not None else logits

    def resource_report(self) -> dict:
        return {
            "model_type": "GCNNodeClassifier",
            "n_trainable_params": count_trainable_parameters(self),
            "quantum_resource": None,
            "config": self.config,
        }


class GCNGraphClassifier(nn.Module):
    """Classical GCN for graph classification: conv trunk then explicit pooling readout.

    The pooling operator is chosen explicitly ('mean'|'sum'|'max') and recorded in
    config/resource reports — no implicit default hidden away.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        activation: str = "relu",
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        self.pooling_name = pooling
        self.pooling = resolve_pooling(pooling)
        self.trunk = _ConvTrunk(input_dim, hidden_dim, num_layers, dropout, activation)
        self.head = nn.Linear(hidden_dim, num_classes)
        self.config = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes,
            "num_layers": num_layers,
            "dropout": dropout,
            "activation": activation,
            "pooling": pooling,
        }

    def forward(self, data: Data) -> torch.Tensor:
        h = self.trunk(data.x, data.edge_index)
        pooled = self.pooling(h, data.batch)
        return self.head(pooled)

    def resource_report(self) -> dict:
        return {
            "model_type": "GCNGraphClassifier",
            "n_trainable_params": count_trainable_parameters(self),
            "quantum_resource": None,
            "config": self.config,
        }
