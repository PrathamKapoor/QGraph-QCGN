"""Adaptive quantum layer: per-row conditioning of trainable rotation parameters.

Mechanism (docs/topology_aware_qgcn.md §"Adaptive conditioning"):

    c_v = tanh(W2 · tanh(W1 · u_v))            ConditioningController
    Θ'_{v,i} = θ_i + s · tanh(c_{v,i})          bounded modulation, |δ| < s

* θ are the SAME trainable rotation parameters as the fixed layer (same reproducible
  init) — Θ' replaces θ only as BOUND VALUES; the Qiskit template is identical.
* The existing parameter-shift bridge is extended (not replaced): `theta` may be a
  (B, T) matrix of row-wise effective parameters. Gradients w.r.t. θ aggregate over
  rows; gradients w.r.t. conditioning values propagate into the controller — the second
  gradient path documented in the spec.
* Data-encoding gates are never modulated. Circuit shape never changes with input.

Ablation switches (explicit config only, never silent):
  freeze_controller=True   controller params frozen at deterministic init → conditioning
                           is a FIXED random projection (spec ablation 4).
  noise_conditioning=True  conditioning replaced by SEEDED noise of identical shape,
                           structural input discarded (spec ablation 5).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from qgraph.quantum.bridge import param_shift_quantum


class ConditioningController(nn.Module):
    """Small classical controller: Linear → tanh → Linear → conditioning vector.

    Input u ∈ R^{B×d_in}; output c ∈ R^{B×m}, m = number of conditioned occurrences.
    Intentionally tiny; parameter count reported in resource reports. Deterministic
    small init keeps initial modulation near zero.
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 8,
                 *, seed: int | None = None) -> None:
        super().__init__()
        generator = torch.Generator()
        generator.manual_seed(int(seed) if seed is not None else torch.random.seed())

        def _init_linear(d_in: int, d_out: int) -> nn.Linear:
            layer = nn.Linear(d_in, d_out)
            with torch.no_grad():
                layer.weight.normal_(0.0, 0.05, generator=generator)
                layer.bias.zero_()
            return layer

        self.fc1 = _init_linear(input_dim, hidden_dim)
        self.fc2 = _init_linear(hidden_dim, output_dim)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc2(torch.tanh(self.fc1(u))))


class AdaptiveQuantumLayer(nn.Module):
    def __init__(
        self,
        *,
        base,                       # fixed QuantumLayer instance from Stage 1
        conditioning_input_dim: int,
        conditioning_scale: float = 0.1,
        controller_hidden: int = 8,
        freeze_controller: bool = False,
        noise_conditioning: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if not hasattr(base, "theta") or not hasattr(base, "template"):
            raise TypeError("base must be a qgraph QuantumLayer")
        if conditioning_input_dim < 1:
            raise ValueError("conditioning_input_dim must be >= 1")
        self.base = base
        self.scale = float(conditioning_scale)
        self.noise_conditioning = bool(noise_conditioning)

        self.controller = ConditioningController(
            conditioning_input_dim, int(base.schedule.n_theta),
            hidden_dim=int(controller_hidden), seed=(None if seed is None else int(seed)))
        if freeze_controller:
            for p in self.controller.parameters():
                p.requires_grad_(False)
        # dedicated deterministic generator for the noise-control ablation
        self.register_buffer("_noise_seed",
                             torch.tensor([int(seed if seed is not None else 0) * 2654435761 % (2**31) + 17]))

    # -- passthroughs: downstream code can treat this like a QuantumLayer -------------
    @property
    def template(self):
        return self.base.template

    @property
    def schedule(self):
        return self.base.schedule

    @property
    def theta(self):
        return self.base.theta

    @property
    def projection(self):
        return self.base.projection

    @property
    def n_qubits(self) -> int:
        return self.base.n_qubits

    @property
    def quantum_input_dim(self) -> int:
        return self.base.quantum_input_dim

    @property
    def input_dim(self) -> int:
        return self.base.input_dim

    @property
    def backend_name(self) -> str:
        return self.base.backend_name

    @property
    def encoding_name(self) -> str:
        return self.base.encoding_name

    @property
    def depth(self) -> int:
        return self.base.depth

    @property
    def spec(self):
        return self.base.spec

    # ------------------------------------------------------------------
    def effective_parameters(self, conditioning: torch.Tensor) -> torch.Tensor:
        """Θ' = θ + s·tanh(controller(u)); returns (B, T)."""
        delta = self.scale * torch.tanh(self.controller(conditioning))
        return self.base.theta.unsqueeze(0) + delta.to(self.base.theta.dtype)

    def inspect_effective(self, conditioning: torch.Tensor) -> dict:
        """Circuit-inspection artifact for selected nodes (spec §34)."""
        with torch.no_grad():
            theta_eff = self.effective_parameters(conditioning)
        delta = theta_eff - self.base.theta.unsqueeze(0)
        return {
            "base_parameters": [round(v, 6) for v in
                                self.base.theta.detach().cpu().tolist()],
            "conditioning_delta": [[round(v, 6) for v in row] for row in
                                   delta.detach().cpu().tolist()],
            "effective_parameters": [[round(v, 6) for v in row] for row in
                                     theta_eff.detach().cpu().tolist()],
        }

    def _resolve_conditioning(self, u: torch.Tensor) -> torch.Tensor:
        if self.noise_conditioning:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(self._noise_seed.item()))
            return torch.randn(u.shape, generator=generator,
                               dtype=u.dtype if u.dtype.is_floating_point
                               else torch.float32)
        return u

    def forward(self, x: torch.Tensor, conditioning: torch.Tensor | None = None):
        if conditioning is None:
            raise ValueError(
                "AdaptiveQuantumLayer.forward requires a conditioning tensor; "
                "use the fixed QuantumLayer when no conditioning is intended."
            )
        u = self._resolve_conditioning(conditioning)
        angles = math.pi * torch.tanh(self.base.projection(x))
        theta_eff = self.effective_parameters(u)
        return param_shift_quantum(angles, theta_eff, self.base.template,
                                   self.base._template_save, self.base.schedule,
                                   self.base.backend_name)

    def resource_report(self) -> dict:
        rep = dict(self.base.resource_report())
        rep["component"] = "AdaptiveQuantumLayer"
        rep["adaptive"] = True
        rep["conditioning_scale"] = self.scale
        rep["n_conditioned_occurrences"] = int(self.base.schedule.n_theta)
        rep["noise_conditioning"] = self.noise_conditioning
        rep["freeze_controller"] = bool(
            not any(p.requires_grad for p in self.controller.parameters()))
        rep["controller_total_trainable_params"] = int(
            sum(p.numel() for p in self.controller.parameters() if p.requires_grad))
        return rep
