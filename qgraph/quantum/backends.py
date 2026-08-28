"""Frozen Stage-3 quantum backend configuration.

This constant defines the selected backend from Stage 3's empirical study.
Experiments MUST explicitly state these values in their YAML; no hidden defaults.
Changing any field requires a new named backend (e.g., qbackend_v2).
"""

from __future__ import annotations

QBACKEND_V1 = {
    "encoding": "angle",
    "ansatz": "ryrz",
    "entanglement": "linear",
    "depth": 2,
    "n_qubits": 4,
    "measurement": "zx",
    "quantum_input_dim": 4,
    "theta_init_std": 0.1,
}
