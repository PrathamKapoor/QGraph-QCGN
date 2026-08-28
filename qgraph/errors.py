"""Central error types for QGraph.

The project deliberately raises typed, descriptive configuration/data errors early,
instead of letting malformed settings surface later as cryptic tensor-shape failures.
"""


class QGraphError(Exception):
    """Base class for all QGraph-specific errors."""


class ConfigError(QGraphError):
    """Raised when a configuration value is missing, malformed, or contradictory."""


class DataValidationError(QGraphError):
    """Raised when a loaded dataset fails structural validation."""


class UnknownComponentError(QGraphError):
    """Raised when a named component (dataset, encoding, ansatz, pooling, ...) is not registered."""
