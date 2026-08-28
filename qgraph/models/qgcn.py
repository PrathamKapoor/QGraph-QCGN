"""BasicQGCN: the first hybrid quantum-classical graph models.

Architecture (explicit about what is CLASSICAL and what is QUANTUM):

    CLASSICAL   Graph input
    CLASSICAL   GCN message passing -> node embedding h in R^hidden_dim
    CLASSICAL   Trainable projection hidden_dim -> quantum_input_dim (<= n_qubits)
    QUANTUM     Angle mapping  angles = pi * tanh(proj(h))   (torch-side)
    QUANTUM     Qiskit circuit: data encoding -> parameterized ansatz x depth
    QUANTUM     Pauli-Z expectation on every wire -> quantum feature vector in [-1,1]^N
    CLASSICAL   Prediction head Linear(n_qubits -> num_classes)

The graph aggregation is classical; only the per-node/per-graph FEATURE
TRANSFORMATION runs on a parameterized quantum circuit. This is a hybrid model,
NOT a fully-quantum GCN — do not describe it otherwise.

Two task classes share the same trunk+quantum feature layer:
  BasicQGCNNodeClassifier : forward(data, mask=None) -> [n_nodes, C] logits.
      Quantum transform is applied ONLY to nodes selected by ``mask`` when given
      (performance, see PROJECT_DECISIONS.md D6); full-graph mode used for inference
      without masks.
  BasicQGCNGraphClassifier: forward(batched_data) -> [n_graphs, C] logits after
      mean pooling over quantum-transformed node embeddings. Classical pooling
      only; quantum pooling is reserved for later research stages.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data

from qgraph.quantum import QuantumLayer
from qgraph.utils.seeding import count_trainable_parameters


class _BasicQGCNTrunk(nn.Module):
    """Classical GCN message-passing trunk shared by both task heads."""

    def __init__(self, *, input_dim: int, hidden_dim: int, num_gcn_layers: int,
                 dropout: float) -> None:
        super().__init__()
        from torch_geometric.nn import GCNConv

        if num_gcn_layers < 1:
            raise ValueError("num_gcn_layers must be >= 1")
        dims = [input_dim] + [hidden_dim] * (num_gcn_layers - 1) + [hidden_dim]
        self.convs = nn.ModuleList(
            GCNConv(d_in, d_out) for d_in, d_out in zip(dims[:-1], dims[1:])
        )
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = x
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index)
            if i < len(self.convs) - 1:
                # ReLU after every intermediate layer; final conv output goes straight
                # into the quantum mapping (pi*tanh adds its own nonlinearity).
                h = torch.relu(h)
                h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        return h


def _build_quantum_layer_from_cfg(*, hidden_dim: int, qcfg: dict, seed: int) -> QuantumLayer:
    return QuantumLayer(
        input_dim=hidden_dim,
        n_qubits=int(qcfg.get("n_qubits", 4)),
        quantum_input_dim=int(qcfg.get("quantum_input_dim", qcfg.get("n_qubits", 4))),
        depth=int(qcfg.get("depth", 2)),
        encoding=str(qcfg.get("encoding", "angle")),
        ansatz=str(qcfg.get("ansatz", "ryrz")),
        entanglement=str(qcfg.get("entanglement", "ring")),
        measurement=str(qcfg.get("measurement", "z_all")),
        backend=str(qcfg.get("backend", "statevector")),
        shots=qcfg.get("shots"),
        theta_init_std=float(qcfg.get("theta_init_std", 0.1)),
        seed=seed,
    )


class _Head(nn.Module):
    """Linear readout n_qubits -> num_classes."""

    def __init__(self, n_features: int, num_classes: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_features, num_classes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.linear(z)


class BasicQGCNNodeClassifier(nn.Module):
    """Hybrid model for node classification (see module docstring for the layout)."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_gcn_layers: int = 2,
        dropout: float = 0.5,
        quantum: dict | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        qcfg = dict(quantum or {})
        self.trunk = _BasicQGCNTrunk(input_dim=input_dim, hidden_dim=hidden_dim,
                                     num_gcn_layers=num_gcn_layers, dropout=dropout)
        self.qlayer = _build_quantum_layer_from_cfg(hidden_dim=hidden_dim,
                                                    qcfg=qcfg, seed=seed)
        self.head = _Head(self.qlayer.output_dim, num_classes)
        self.config = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes,
            "num_gcn_layers": num_gcn_layers,
            "dropout": dropout,
            "quantum": {
                **qcfg,
                "effective_encoding": self.qlayer.encoding_name,
                "backend_used": self.qlayer.backend_name,
            },
        }

    def forward(self, data: Data, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            h = self.trunk(data.x, data.edge_index)
            z = self.qlayer(h)
        else:
            # Mask-sliced quantum evaluation: message passing sees the whole graph,
            # but circuits run only for loss-participating nodes (D6).
            h = self.trunk(data.x, data.edge_index)[mask]
            z = self.qlayer(h)
        return self.head(z)

    def resource_report(self) -> dict:
        qrep = self.qlayer.resource_report()
        total = count_trainable_parameters(self)
        return {
            "model_type": type(self).__name__,
            "n_trainable_params": total,
            "quantum_resource": qrep,
            "n_classical_params": total - qrep["n_trainable_quantum_params"],
            "config": self.config,
        }


class BasicQGCNGraphClassifier(nn.Module):
    """Hybrid model for graph classification with explicit MEAN pooling.

    Pooling is plain classical global-mean over node embeddings AFTER the quantum
    feature transform; documented here and reported in config. 'sum'/'max' are not
    provided yet to keep the baseline single-choice explicit.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_gcn_layers: int = 2,
        dropout: float = 0.5,
        pooling: str = "mean",
        quantum: dict | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if pooling != "mean":
            raise ValueError(
                f"BasicQGCNGraphClassifier currently implements pooling='mean' only "
                f"(got {pooling!r}); other pooling operators belong to later stages."
            )
        qcfg = dict(quantum or {})
        self.trunk = _BasicQGCNTrunk(input_dim=input_dim, hidden_dim=hidden_dim,
                                     num_gcn_layers=num_gcn_layers, dropout=dropout)
        self.qlayer = _build_quantum_layer_from_cfg(hidden_dim=hidden_dim,
                                                    qcfg=qcfg, seed=seed)
        self.head = _Head(self.qlayer.output_dim, num_classes)
        self.pooling_name = pooling
        self.config = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes,
            "num_gcn_layers": num_gcn_layers,
            "dropout": dropout,
            "pooling": pooling,
            "quantum": {
                **qcfg,
                "effective_encoding": self.qlayer.encoding_name,
                "backend_used": self.qlayer.backend_name,
            },
        }

    def forward(self, data: Data) -> torch.Tensor:
        h = self.trunk(data.x, data.edge_index)
        z = self.qlayer(h)                      # per-node quantum features
        from torch_geometric.nn import global_mean_pool

        pooled = global_mean_pool(z, data.batch)  # classical pooling
        return self.head(pooled)

    def resource_report(self) -> dict:
        qrep = self.qlayer.resource_report()
        total = count_trainable_parameters(self)
        return {
            "model_type": type(self).__name__,
            "n_trainable_params": total,
            "quantum_resource": qrep,
            "n_classical_params": total - qrep["n_trainable_quantum_params"],
            "config": self.config,
        }
