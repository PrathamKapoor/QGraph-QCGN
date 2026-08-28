"""MultiScaleQGCN — Stage 4 multi-scale graph-to-quantum representation.

Implements EXACTLY docs/multiscale_qgcn.md:

    H0 = X                                    (node features)
    H1 = ReLU(GCNConv1(X, A))
    H2 = ReLU(GCNConv2(H1, A))
    Hg = meanpool(H2)                        (label-free)
    Zs = Ps(Hs) per scale                    (trainable Linear projections)
    Z  = fuse(Z0, Z1, Z2, Zg)                (concat OR mean, configured)
    Q  = Pq(Z)                                (quantum_input_dim = 4, frozen)
    Qout = U(Q, theta)                        (QBACKEND_V1: angle/ryrz/linear/d2/q4/zx)
    M  = [<X_1..X_4>, <Z_1..Z_4>]             (8 features)
    y  = head(M)                             (per-node OR pooled-per-graph)

Construction contract (verified at runtime by `assert qbackend_v1`):
  n_qubits=4, encoding='angle', ansatz='ryrz', entanglement='linear',
  depth=2, measurement='zx', quantum_input_dim=4. No experiment may change any
  of these without a new named backend.

Graph context is computed from features and adjacency only (no labels, no
predictions, no test-set statistics). For the node task Hg is broadcast to every
node; for the graph task it stays per-batch-graph (PyG global_mean_pool).
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool

from qgraph.quantum.layer import QuantumLayer
from qgraph.utils.seeding import count_trainable_parameters


class MultiScaleQGCNNodeClassifier(nn.Module):
    """Node-classification member of the Stage 4 multi-scale family."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        scales: Iterable[str] = ("h0", "h1", "h2", "hg"),
        scale_dim: int = 8,
        fusion: str = "concat",
        quantum: dict | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        # strict scale whitelist (rejects typos and unknown future names)
        known = {"h0", "h1", "h2", "hg"}
        scales = tuple(scales)
        bad = set(scales) - known
        if bad:
            raise ValueError(f"Unknown scale names {sorted(bad)}; allowed: {sorted(known)}")
        if not scales or "h0" not in scales:
            raise ValueError("scales must be non-empty and contain 'h0'")
        if fusion not in ("concat", "mean"):
            raise ValueError(f"fusion must be 'concat' or 'mean', got {fusion}")
        self.scales = scales
        self.fusion = fusion
        self.scale_dim = int(scale_dim)
        self.task = "node_classification"

        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        scale_in = {"h0": input_dim, "h1": hidden_dim, "h2": hidden_dim, "hg": hidden_dim}
        # ModuleDict preserves configuration order and is the single owner of
        # per-scale projection weights/gradients (gradient-reach test verifies
        # each receives non-zero gradient in tests/test_multiscale.py).
        self.scale_projs = nn.ModuleDict({
            s: nn.Linear(scale_in[s], scale_dim) for s in scales if s != "h0"
        })
        # h0 projection kept with the same API for symmetry
        self.scale_projs["h0"] = nn.Linear(input_dim, scale_dim)

        fused_dim = scale_dim * len(scales) if fusion == "concat" else scale_dim

        # frozen Stage-3 quantum backend
        from qgraph.quantum.backends import QBACKEND_V1

        qcfg = dict(QBACKEND_V1)
        if quantum:
            # allow only the SAME backend to be re-declared explicitly (regression guard)
            for k, v in quantum.items():
                if k in qcfg and qcfg[k] != v:
                    raise ValueError(
                        f"quantum.{k}={v!r} conflicts with frozen QBACKEND_V1 "
                        f"({qcfg[k]!r}); Stage 4 mandates the Stage-3 backend."
                    )
        self.quantum = qcfg
        self.q_projection = nn.Linear(fused_dim, qcfg["quantum_input_dim"])
        self.qlayer = QuantumLayer(
            input_dim=qcfg["quantum_input_dim"],
            n_qubits=qcfg["n_qubits"],
            quantum_input_dim=qcfg["quantum_input_dim"],
            depth=qcfg["depth"],
            encoding=qcfg["encoding"],
            ansatz=qcfg["ansatz"],
            entanglement=qcfg["entanglement"],
            measurement=qcfg["measurement"],
            theta_init_std=qcfg["theta_init_std"],
            seed=seed,
        )
        self.head = nn.Linear(self.qlayer.output_dim, num_classes)

        # config dict kept for checkpoint roundtrip
        self.config = {
            "model_type": type(self).__name__,
            "task": self.task,
            "input_dim": int(input_dim),
            "hidden_dim": int(hidden_dim),
            "num_classes": int(num_classes),
            "scales": list(self.scales),
            "scale_dim": int(scale_dim),
            "fusion": fusion,
            "quantum": qcfg,
        }

    # ------------------------------------------------------------------
    def _scale_representations(self, x: torch.Tensor, edge_index: torch.Tensor,
                               batch: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute every scale once; broadcast Hg per-node for the node task."""
        h1 = torch.relu(self.conv1(x, edge_index))
        h2 = torch.relu(self.conv2(h1, edge_index))
        # meanpool over nodes per graph (batch vector required for graph task)
        hg = global_mean_pool(h2, batch)         # [n_graphs, hidden]
        # Broadcast to per-node for the node task (per-graph map by batch).
        hg_per_node = hg[batch]                  # [n_nodes, hidden]
        return {"h0": x, "h1": h1, "h2": h2, "hg": hg, "_hg_per_node": hg_per_node}

    def _project_scales(self, reps: dict[str, torch.Tensor]) -> torch.Tensor:
        zs = []
        for s in self.scales:
            h = reps["_hg_per_node"] if s == "hg" else reps[s]
            zs.append(self.scale_projs[s](h))
        if self.fusion == "concat":
            return torch.cat(zs, dim=-1)
        return torch.stack(zs, dim=0).mean(dim=0)

    def forward(self, data: Data, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch = (data.batch if hasattr(data, "batch") and data.batch is not None
                 else torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device))
        reps = self._scale_representations(data.x, data.edge_index, batch=batch)
        z = self._project_scales(reps)
        if mask is not None:
            # Mask-sliced quantum evaluation (PROJECT_DECISIONS D6): classical convs
            # see the whole graph; circuits run only for loss-participating nodes.
            z = z[mask]
        q = self.q_projection(z)
        out = self.qlayer(q)
        return self.head(out)

    # ------------------------------------------------------------------
    def per_node_trace(self, data: Data) -> dict:
        """Per-node scale-trace artifact (spec §P)."""
        batch = (data.batch if hasattr(data, "batch") and data.batch is not None
                 else torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device))
        with torch.no_grad():
            reps = self._scale_representations(data.x, data.edge_index, batch=batch)
            projected = {s: self.scale_projs[s](reps["_hg_per_node"] if s == "hg" else reps[s])
                         for s in self.scales}
            zs = [projected[s] for s in self.scales]
            z = torch.cat(zs, dim=-1) if self.fusion == "concat" else torch.stack(zs, 0).mean(0)
            q = self.q_projection(z)
            m = self.qlayer(q)
            logits = self.head(m)
        return {
            "node_ids": list(range(data.x.size(0))),
            "scales": {s: r.detach().cpu().tolist() for s, r in reps.items()
                       if s != "_hg_per_node" and r.size(0) == data.x.size(0)},
            "hg_per_node": reps["_hg_per_node"].detach().cpu().tolist(),
            "projected": {s: p.detach().cpu().tolist() for s, p in projected.items()},
            "fused": z.detach().cpu().tolist(),
            "quantum_input": q.detach().cpu().tolist(),
            "quantum_output": m.detach().cpu().tolist(),
            "logits": logits.detach().cpu().tolist(),
            "labels": data.y.detach().cpu().tolist(),
        }

    def resource_report(self) -> dict:
        quantum = self.qlayer.resource_report()
        n_total = count_trainable_parameters(self)
        proj_params = sum(p.numel() for p in self.q_projection.parameters())
        scale_params = sum(p.numel() for p in self.scale_projs.parameters())
        conv_params = sum(p.numel() for p in self.conv1.parameters()
                          for p in self.conv2.parameters())
        head_params = sum(p.numel() for p in self.head.parameters())
        return {
            "model_type": type(self).__name__,
            "task": self.task,
            "scales": list(self.scales),
            "scale_dim": int(self.scale_dim),
            "fusion": self.fusion,
            "fused_dim": int(self.scale_dim * len(self.scales)
                              if self.fusion == "concat" else self.scale_dim),
            "n_classical_total": int(n_total),
            "n_quantum_trainable": quantum["n_trainable_quantum_params"],
            "n_scale_projection_params": int(scale_params),
            "n_quantum_projection_params": int(proj_params),
            "n_classifier_params": int(head_params),
            "n_trainable_params_total": int(n_total),
            "quantum_resource": quantum,
        }


class MultiScaleQGCNGraphClassifier(nn.Module):
    """Graph-classification member; same per-node trunk, then per-graph mean pool
    of the quantum embedding (existing PyG batching handles graph boundaries)."""

    def __init__(self, *, input_dim: int, hidden_dim: int, num_classes: int,
                 scales: Iterable[str] = ("h0", "h1", "h2", "hg"),
                 scale_dim: int = 8, fusion: str = "concat",
                 quantum: dict | None = None, seed: int = 42) -> None:
        super().__init__()
        # Reuse the node-classifier trunk and override the head/pooling.
        self._node = MultiScaleQGCNNodeClassifier(
            input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes,
            scales=scales, scale_dim=scale_dim, fusion=fusion,
            quantum=quantum, seed=seed)
        # Switch its task label so Hg broadcast does not activate in forward.
        self._node.task = "graph_classification"
        self.task = "graph_classification"

    def forward(self, data: Data) -> torch.Tensor:
        # per-node logits; pool per graph via the existing PyG global_mean_pool
        per_node = self._node(data)  # [n_nodes_in_batch, C]
        return global_mean_pool(per_node, data.batch)

    def resource_report(self):
        rep = self._node.resource_report()
        rep["model_type"] = type(self).__name__
        rep["task"] = "graph_classification"
        return rep
