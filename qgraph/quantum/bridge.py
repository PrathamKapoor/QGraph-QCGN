"""The torch<->Qiskit bridge: a differentiable quantum layer built on the
exact parameter-shift rule.

Gradient mechanism (documented because it is THE learning-critical piece):

Every scheduled gate g has a scalar value theta_g (a data angle or a trainable
angle) realized as exp(-i theta_g P / 2) with P in {X, Y, Z}, P^2 = I, and every
gate occurrence owns its own Qiskit Parameter. For any Pauli-Z expectation E,

    dE/dtheta_g = 0.5 * [ E(theta_g + pi/2) - E(theta_g - pi/2) ]     (exact)

Gradients w.r.t. DATA angles propagate upstream automatically. IMPORTANT subtlety:
with re-uploading (or any multi-gate input wiring), several DISTINCT gate
Parameters derive from one input column j. Each occurrence must be shifted
INDEPENDENTLY and the per-occurrence derivatives summed:

    dE/dx_j = sum_{occurrences o of j} 0.5[E(theta_o + pi/2) - E(theta_o - pi/2)]

A simultaneous shift of shared-occurrence parameters is NOT exact for those terms
(cross terms appear); the test suite compares against finite differences and has
caught exactly that bug during development.

Cost model (reported honestly in experiments):
    forward:  1 circuit per sample
    backward: trainable part -> 2 circuits per theta per BATCH-evaluation
              data part     -> 2 circuits per (sample x occurrence)
              All shifted evaluations are submitted as one job on the aer backend.

Limitations: first-order gradients only; analytic execution required (no shots).
"""

from __future__ import annotations

import numpy as np
import torch
from qiskit import QuantumCircuit

from qgraph.quantum.circuit import GateSchedule
from qgraph.quantum.ops import evaluate_batch, shifted_expectation_batch

_HALF_PI = np.pi / 2.0


class ParamShiftQuantumFn(torch.autograd.Function):
    """(x_angles (B,d), theta (T,) or (B,T)) -> Pauli-Z expectations (B, N).

    Stage 2: when theta is (B,T) (adaptive row-wise effective parameters), the
    trainable-shift part runs per (row, occurrence) exactly like data parameters,
    and dL/dtheta aggregates over rows. Both modes use exact parameter shift.
    """

    @staticmethod
    def forward(ctx, x_angles: torch.Tensor, theta: torch.Tensor,
                template_plain: QuantumCircuit, template_save: QuantumCircuit | None,
                schedule: GateSchedule, backend: str) -> torch.Tensor:
        ctx.template_plain = template_plain
        ctx.template_save = template_save
        ctx.schedule = schedule
        ctx.backend = backend
        ctx.rowwise_theta = bool(theta.dim() == 2)
        ctx.save_for_backward(x_angles, theta)
        base, _ = evaluate_batch(
            template_plain, template_save,
            schedule.input_params, schedule.theta_params,
            X=x_angles.detach().cpu().numpy().astype(float),
            theta=theta.detach().cpu().numpy().astype(float),
            param_slots=schedule.param_slots,
            backend=backend,
        )
        return x_angles.new_tensor(base)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        sched = ctx.schedule
        x_angles, theta = ctx.saved_tensors
        X_np = x_angles.detach().cpu().numpy().astype(float)
        th_np = theta.detach().cpu().numpy().astype(float)
        G = grad_out.detach().cpu().numpy()
        rowwise = bool(ctx.rowwise_theta)

        grad_th_np = np.zeros_like(th_np)
        if ctx.needs_input_grad[1]:
            # Shared (T,) theta: a shift changes EVERY row's circuit, so tasks must
            # cover all rows x occurrences. Row-wise (B,T): task (b,k) shifts only
            # row b — that IS the exact derivative dE_b/dtheta'_{b,k}.
            plus_tasks, minus_tasks = [], []
            meta_plus = []
            if rowwise:
                for b in range(th_np.shape[0]):
                    for k in range(sched.n_theta):
                        plus_tasks.append((b, sched.theta_params[k], _HALF_PI))
                        minus_tasks.append((b, sched.theta_params[k], -_HALF_PI))
                        meta_plus.append((b, k))
            else:
                for k in range(sched.n_theta):
                    for b in range(X_np.shape[0]):
                        plus_tasks.append((b, sched.theta_params[k], _HALF_PI))
                        minus_tasks.append((b, sched.theta_params[k], -_HALF_PI))
                        meta_plus.append((k, b))   # (occurrence, row)
            ep_all = self_shift_eval(ctx, X_np, th_np, plus_tasks, rowwise)
            em_all = self_shift_eval(ctx, X_np, th_np, minus_tasks, rowwise)
            for (first, second), ep, em in zip(meta_plus, ep_all, em_all):
                if rowwise:
                    grad_th_np[first, second] += float(
                        (G[first] * (0.5 * (ep - em))).sum())
                else:
                    grad_th_np[first] += float(
                        (G[second] * (0.5 * (ep - em))).sum())

        grad_x_np = np.zeros_like(X_np)
        if ctx.needs_input_grad[0]:
            slot_to_occs: dict[int, list] = {}
            for p_idx, s in enumerate(sched.param_slots):
                slot_to_occs.setdefault(s, []).append(sched.input_params[p_idx])

            tasks: list[tuple[int, object, float]] = []
            task_meta: list[tuple[int, int]] = []
            for b in range(X_np.shape[0]):
                for j in range(sched.n_inputs):
                    for occ_param in slot_to_occs.get(j, []):
                        tasks.append((b, occ_param, _HALF_PI))
                        task_meta.append((b, j))
                        tasks.append((b, occ_param, -_HALF_PI))
                        task_meta.append((b, j))
            if tasks:
                vals = shifted_expectation_batch(
                    ctx.template_plain, ctx.template_save,
                    sched.input_params, sched.theta_params, sched.param_slots,
                    X=X_np, theta=th_np, tasks=tasks, backend=ctx.backend,
                )
                acc = np.zeros_like(X_np)
                for i, (b, j) in enumerate(task_meta):
                    sign = 0.5 if tasks[i][2] > 0 else -0.5
                    acc[b, j] += sign * float((G[b] * vals[i]).sum())
                grad_x_np = acc

        grad_x = torch.tensor(grad_x_np, dtype=grad_out.dtype, device=grad_out.device)
        grad_th = torch.tensor(grad_th_np, dtype=grad_out.dtype, device=grad_out.device)
        return grad_x, grad_th, None, None, None, None


def self_shift_eval(ctx, X_np, th_np, tasks, rowwise):
    """Batched evaluation of ±pi/2-shifted THETA tasks (row-wise or shared)."""
    from qiskit.quantum_info import Statevector

    from qgraph.quantum.ops import _aer_simulator, z_from_probs

    backend = ctx.backend
    exec_template = (ctx.template_save if backend == "aer_statevector"
                     else ctx.template_plain)
    n_qubits = ctx.template_plain.num_qubits
    circuits = []
    for b, param, delta in tasks:
        binding = {p: float(X_np[b, s]) for s, p in
                   zip(ctx.schedule.param_slots, ctx.schedule.input_params)}
        if rowwise:
            binding.update({p: float(th_np[b, k]) for k, p in
                            enumerate(ctx.schedule.theta_params)})
        else:
            binding.update({p: float(th_np[k]) for k, p in
                            enumerate(ctx.schedule.theta_params)})
        binding[param] += float(delta)
        circuits.append(exec_template.assign_parameters(binding))

    out = np.empty((len(circuits), n_qubits))
    if backend == "aer_statevector":
        result = _aer_simulator().run(circuits, shots=None).result()
        for i in range(len(circuits)):
            probs = np.asarray(result.data(i)["probabilities"], dtype=float)
            out[i] = z_from_probs(probs, n_qubits)
    else:
        for i, c in enumerate(circuits):
            sv = Statevector.from_instruction(c)
            out[i] = z_from_probs(np.abs(sv.data) ** 2, n_qubits)
    return out


def param_shift_quantum(x_angles: torch.Tensor, theta: torch.Tensor,
                        template_plain: QuantumCircuit,
                        template_save: QuantumCircuit | None,
                        schedule: GateSchedule, backend: str) -> torch.Tensor:
    """Differentiable expectation layer: angles -> Pauli-Z expectation features."""
    return ParamShiftQuantumFn.apply(x_angles, theta, template_plain, template_save,
                                     schedule, backend)
