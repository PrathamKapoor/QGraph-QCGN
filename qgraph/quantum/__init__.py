"""Qiskit-based quantum components of QGraph.

Modules:
    device.py      backend resolution/validation (analytic statevector only for training)
    encodings.py   angle & data-re-uploading encodings
    ansatz.py      trainable rotation blocks + entanglement patterns
    measurement.py Pauli-Z expectation extraction
    circuit.py     template assembly + exact gate-value schedule
    ops.py         NumPy-side batched/atomic evaluation
    bridge.py      torch autograd Function implementing parameter-shift gradients
    layer.py       standalone differentiable QuantumLayer (nn.Module)
"""

from qgraph.quantum.layer import QuantumLayer

__all__ = ["QuantumLayer"]
