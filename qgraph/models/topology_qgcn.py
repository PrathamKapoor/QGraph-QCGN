"""Topology-aware and adaptive-topology QGCN models (Stage 2).

Implements exactly the spec in docs/topology_aware_qgcn.md:

  TopologyAwareQGCN    H=GCN(X,E); F=W_f[H‖T]+b_f; z=QuantumLayer(π·tanh F); ŷ=head(z)
                       — explicit topology INPUT, fixed quantum transform.

  AdaptiveTopologyQGCN adds: c=tanh(W2 tanh(W1 u)); Θ'=θ+s·tanh(c) per node; bridge
                       evaluates row-wise effective parameters. Structure conditions the
                       quantum TRANSFORMATION itself, not just its input.

BasicQGCN stays untouched upstream (different file entirely).
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data

from qgraph.data.topology import extract_topology_features, resolve_topology_features
from qgraph.models.classical import resolve_pooling
from qgraph.models.qgcn import _BasicQGCNTrunk, _Head, _build_quantum_layer_from_cfg
from qgraph.quantum.adaptive import AdaptiveQuantumLayer
from qgraph.utils.seeding import count_trainable_parameters


def _permute_topology(t: torch.Tensor, shuffle_seed: int) -> torch.Tensor:
    """Seeded permutation of topology rows (ablation 3). Deterministic per seed."""
    generator = torch.Generator()
    generator.manual_seed(int(shuffle_seed))
    perm = torch.randperm(t.shape[0], generator=generator)
    return t[perm]


class _TopologyFusion(nn.Module):
    """F = Linear([H ‖ T]) (+ optional ReLU). The ONLY place topology enters Model 2/3."""

    def __init__(self, hidden_dim: int, n_topology_features: int,
                 activation: str = "none") -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_dim + n_topology_features, hidden_dim)
        self.activation = nn.ReLU() if activation == "relu" else nn.Identity()

    def forward(self, h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.activation(self.linear(torch.cat([h, t], dim=-1)))


class _Base(nn.Module):
    """Shared skeleton: trunk → topology extraction → fusion → (adaptive) quantum → head."""

    def __init__(
        self,
        *,
        task: str,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_gcn_layers: int,
        dropout: float,
        pooling: str,
        quantum: dict | None,
        topology: dict | None,
        seed: int,
    ) -> None:
        super().__init__()
        topo_cfg = dict(topology or {})
        qcfg = dict(quantum or {})
        self.task = task
        self.topo_cfg = topo_cfg
        self.quantum_cfg = qcfg
        self.feature_names = resolve_topology_features(topo_cfg.get("features"))
        self.pooling_name = pooling
        self.pooling = resolve_pooling(pooling)
        self.trunk = _BasicQGCNTrunk(input_dim=input_dim, hidden_dim=hidden_dim,
                                     num_gcn_layers=max(int(num_gcn_layers), 1),
                                     dropout=dropout)
        self.fusion = _TopologyFusion(hidden_dim, len(self.feature_names),
                                      activation=str(topo_cfg.get("activation", "none")))

        acfg = dict(qcfg.get("adaptive") or {})
        self.adaptive_cfg = acfg
        cond_input = str(acfg.get("conditioning_input",
                                  topo_cfg.get("conditioning_input", "topology")))
        known_inputs = ("topology", "fused", "noise")
        if cond_input not in known_inputs:
            raise ValueError(f"conditioning_input must be one of {known_inputs}, "
                             f"got {cond_input!r}")
        self.conditioning_input = cond_input
        ctrl_in = len(self.feature_names)
        if cond_input == "fused":
            ctrl_in += self.fusion.linear.out_features

        fused_dim = self.fusion.linear.out_features
        base_kwargs = {k: v for k, v in qcfg.items() if k != "adaptive"}
        base = _build_quantum_layer_from_cfg(hidden_dim=fused_dim, qcfg=base_kwargs,
                                             seed=seed)
        if acfg.get("enabled", False):
            self.quantum_module = AdaptiveQuantumLayer(
                base=base,
                conditioning_input_dim=ctrl_in,
                conditioning_scale=float(acfg.get("scale", 0.1)),
                controller_hidden=int(acfg.get("hidden", 8)),
                freeze_controller=bool(acfg.get("freeze_controller", False)),
                noise_conditioning=(cond_input == "noise"),
                seed=seed + 1,
            )
        else:
            # Model 2 path: quantum section WITHOUT an 'adaptive.enabled' flag is a
            # plain fixed QuantumLayer even inside this class family.
            if acfg and not acfg.get("enabled", False):
                pass  # explicit adaptive.enabled:false → Model-2 behavior (used by ablation 2)
            self.quantum_module = base

        fused_module_dim = base.output_dim
        self.head = _Head(fused_module_dim, num_classes)

        model_type = ("AdaptiveTopologyQGCN" if acfg.get("enabled", False)
                      else "TopologyAwareQGCN")
        suffix = "NodeClassifier" if task == "node_classification" else "GraphClassifier"
        self.model_type_name = model_type + suffix
        self.config = {
            "model_type": self.model_type_name,
            "task": task,
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes,
            "dropout": float(dropout),
            "num_gcn_layers": max(int(num_gcn_layers), 1),
            "pooling": pooling,
            "quantum": qcfg,
            "topology": {**topo_cfg, "features": list(self.feature_names),
                         "conditioning_input": cond_input},
        }

    # ------------------------------------------------------------------
    def controller_param_count(self) -> int:
        ctrl = getattr(self.quantum_module, "controller", None)
        return count_trainable_parameters(ctrl) if isinstance(ctrl, nn.Module) else 0

    def _controller_input(self, f: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.conditioning_input == "topology":
            return t
        if self.conditioning_input == "noise":
            return t  # layer substitutes seeded noise; shape must match anyway
        return torch.cat([f, t], dim=-1)

    def _extract_topology(self, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        t = extract_topology_features(edge_index, num_nodes, features=self.feature_names)
        shuffle_seed = self.topo_cfg.get("shuffle_seed")
        if shuffle_seed is not None and self.training:
            t = _permute_topology(t, shuffle_seed)
        return t.to(dtype=torch.float32)

    def resource_report(self) -> dict:
        total = count_trainable_parameters(self)
        theta = sum(p.numel() for p in self.quantum_module.parameters()
                    if p.requires_grad and p.ndim == 1
                    and p is getattr(self.quantum_module, "theta", None))
        rep = {
            "model_type": self.model_type_name,
            "adaptive": bool(self.adaptive_cfg.get("enabled", False)),
            "n_topology_features": len(self.feature_names),
            "topology_features": list(self.feature_names),
            "conditioning_input": self.conditioning_input,
            "conditioning_scale": self.adaptive_cfg.get("scale", 0.1)
            if self.adaptive_cfg.get("enabled", False) else None,
            "n_controller_params": self.controller_param_count(),
            "n_trainable_quantum_params": theta,
            "n_classical_params": total - theta - self.controller_param_count(),
            "n_trainable_params_total": total,
            "quantum_resource": self.quantum_module.resource_report(),
        }
        return rep


class TopologyQGCNNodeClassifier(_Base):
    """Node-classification member of Models 2/3 (adaptive flag decides which)."""

    def __init__(self, *, input_dim: int, hidden_dim: int, num_classes: int,
                 num_gcn_layers: int = 2, dropout: float = 0.5,
                 quantum: dict | None = None, topology: dict | None = None,
                 seed: int = 42) -> None:
        super().__init__(task="node_classification", input_dim=input_dim,
                         hidden_dim=hidden_dim, num_classes=num_classes,
                         num_gcn_layers=num_gcn_layers, dropout=dropout,
                         pooling="mean", quantum=quantum, topology=topology, seed=seed)

    def forward(self, data: Data, mask: torch.Tensor | None = None) -> torch.Tensor:
        t = self._extract_topology(data.edge_index, int(data.x.shape[0]))
        h = self.trunk(data.x, data.edge_index)
        f = self.fusion(h, t)
        u = self._controller_input(f, t)
        if mask is not None:
            f, u = f[mask], u[mask]
        if isinstance(self.quantum_module, AdaptiveQuantumLayer):
            z = self.quantum_module(f, conditioning=u)
        else:
            z = self.quantum_module(f)
        return self.head(z)


class TopologyQGCNGraphClassifier(_Base):
    """Graph-classification member of Models 2/3 (per-node conditioning, mean pool)."""

    def __init__(self, *, input_dim: int, hidden_dim: int, num_classes: int,
                 num_gcn_layers: int = 2, dropout: float = 0.5, pooling: str = "mean",
                 quantum: dict | None = None, topology: dict | None = None,
                 seed: int = 42) -> None:
        super().__init__(task="graph_classification", input_dim=input_dim,
                         hidden_dim=hidden_dim, num_classes=num_classes,
                         num_gcn_layers=num_gcn_layers, dropout=dropout,
                         pooling=pooling, quantum=quantum, topology=topology, seed=seed)

    def forward(self, data: Data) -> torch.Tensor:
        t = self._extract_topology(data.edge_index, int(data.x.shape[0]))
        h = self.trunk(data.x, data.edge_index)
        f = self.fusion(h, t)
        u = self._controller_input(f, t)
        if isinstance(self.quantum_module, AdaptiveQuantumLayer):
            z = self.quantum_module(f, conditioning=u)
        else:
            z = self.quantum_module(f)
        pooled = self.pooling(z, data.batch)
        return self.head(pooled)


# Aliases for the two spec names, resolved by configuration:
#   TopologyAwareQGCNNodeClassifier   == TopologyQGCNNodeClassifier   (adaptive off)
#   AdaptiveTopologyQGCNNodeClassifier== TopologyQGCNNodeClassifier   (adaptive on)
# The class name recorded in configs/checkpoints comes from model_type_name.
