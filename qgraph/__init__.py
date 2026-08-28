"""QGraph — modular framework for Quantum Graph Convolutional Networks.

Hybrid quantum-classical graph learning:
classical graph message passing (PyTorch Geometric) combined with parameterized
quantum circuits constructed and simulated with Qiskit, trained end-to-end with
exact parameter-shift gradients.
"""

__version__ = "0.1.0"

from qgraph.errors import (
    ConfigError,
    DataValidationError,
    QGraphError,
    UnknownComponentError,
)

__all__ = [
    "__version__",
    "QGraphError",
    "ConfigError",
    "DataValidationError",
    "UnknownComponentError",
]
