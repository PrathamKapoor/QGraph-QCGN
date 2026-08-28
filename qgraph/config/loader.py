"""Configuration loading and validation.

Design (see PROJECT_DECISIONS.md D9): plain nested YAML, deep-merged over
``configs/default.yaml`` unless an explicit standalone config is provided.
Scientifically relevant values must be stated explicitly in experiment configs;
this loader only guarantees *structural* validity and cross-field consistency
(e.g., ``quantum_input_dim <= n_qubits``), never silently substitutes values.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from qgraph.errors import ConfigError

# Directory containing configs/default.yaml (repo_root/configs).
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "default.yaml"

_REQUIRED_TOP_LEVEL_KEYS = ("dataset", "model", "training", "experiment")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict where ``override`` replaces or merges into ``base`` recursively."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"YAML file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML file {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Top level of {path} must be a mapping, got {type(data).__name__}")
    return data


def load_experiment_config(path: str | Path, *, apply_defaults: bool = True) -> dict[str, Any]:
    """Load an experiment config file.

    Args:
        path: Path to the experiment YAML.
        apply_defaults: If True, deep-merge over ``configs/default.yaml`` first.
            Experiment configs intended for publication should still specify every
            scientifically relevant value explicitly even when defaults exist.
    """
    own = load_yaml(path)
    if apply_defaults:
        merged = deep_merge(load_yaml(DEFAULT_CONFIG_PATH), own)
    else:
        merged = copy.deepcopy(own)
    validate_config(merged)
    return merged


def validate_config(config: dict[str, Any]) -> None:
    """Structural + semantic validation. Raises :class:`ConfigError` with actionable messages."""
    for key in _REQUIRED_TOP_LEVEL_KEYS:
        if key not in config:
            raise ConfigError(f"Missing required top-level config section: '{key}'")

    dataset = config["dataset"]
    if not isinstance(dataset.get("name"), str) or not dataset["name"]:
        raise ConfigError("dataset.name must be a non-empty string")
    task = dataset.get("task")
    if task not in ("node_classification", "graph_classification"):
        raise ConfigError(
            f"dataset.task must be 'node_classification' or 'graph_classification', got {task!r}"
        )

    model = config["model"]
    if int(model.get("hidden_dim", 0)) < 1:
        raise ConfigError("model.hidden_dim must be >= 1")
    if int(model.get("num_layers", 0)) < 1:
        raise ConfigError("model.num_layers must be >= 1")
    dropout = float(model.get("dropout", 0.0))
    if not 0.0 <= dropout < 1.0:
        raise ConfigError(f"model.dropout must be in [0, 1), got {dropout}")

    training = config["training"]
    if int(training.get("epochs", 0)) < 1:
        raise ConfigError("training.epochs must be >= 1")
    if float(training.get("learning_rate", 0)) <= 0:
        raise ConfigError("training.learning_rate must be > 0")

    quantum = config.get("quantum", {})
    if quantum:  # quantum section present -> classical baseline may omit it
        validate_quantum_section(int(model["hidden_dim"]), quantum)

    experiment = config["experiment"]
    if not isinstance(experiment.get("name"), str) or not experiment["name"]:
        raise ConfigError("experiment.name must be a non-empty string")


def validate_quantum_section(hidden_dim: int, quantum: dict[str, Any]) -> None:
    n_qubits = int(quantum.get("n_qubits", 0))
    if n_qubits < 1:
        raise ConfigError(f"quantum.n_qubits must be >= 1, got {n_qubits}")
    if int(quantum.get("depth", 0)) < 1:
        raise ConfigError(f"quantum.depth must be >= 1, got {quantum.get('depth')}")
    q_in = int(quantum.get("quantum_input_dim", n_qubits))
    if q_in < 1:
        raise ConfigError(f"quantum.quantum_input_dim must be >= 1, got {q_in}")
    enc = str(quantum.get("encoding", "angle")).lower()
    if enc == "angle":
        # strict one-feature-per-wire contract (enforced again here AND in the layer)
        if q_in != n_qubits:
            raise ConfigError(
                f"quantum.quantum_input_dim ({q_in}) must equal quantum.n_qubits "
                f"({n_qubits}) for angle encoding; use encoding='reuploading' for a "
                f"wider trainable projection."
            )
    elif q_in > 4 * n_qubits:
        raise ConfigError(
            f"reuploading can consume at most 4*n_qubits input values "
            f"({4*n_qubits}); got {q_in}."
        )
    # Cross-check that a trainable projection is actually required/sensible.
    if q_in > hidden_dim:
        raise ConfigError(
            f"quantum.quantum_input_dim ({q_in}) is larger than model.hidden_dim "
            f"({hidden_dim}); the trainable projection would expand rather than reduce."
        )
