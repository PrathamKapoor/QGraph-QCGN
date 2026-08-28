# Reproducibility Guide

Everything needed to reproduce the baseline from zero, in order, without guessing.

## Environment used for the shipped results

- Windows 11 x64, Python 3.13.14 (Windows Store), CPU-only (no CUDA present)
- torch 2.13.0+cpu · torch_geometric 2.8.0.post1 · qiskit 2.5.1 · qiskit-aer (recent) ·
  numpy 2.5.1 · scikit-learn 1.9.0 · pyyaml 6.0.2 · pytest 9.1.1
- Exact live versions can be checked with `pip freeze`; the runner also records the torch
  version inside every `summary.json`.

The code targets Python ≥3.10 and does not require GPU, Docker, secrets, or internet
after datasets are cached (only the prepare-data step needs network).

## Reproduction sequence

```bash
# 1. install (fresh venv recommended)
python -m venv .venv && .venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev,aer]"

# 2. data (explicit download + validation printout)
python -m qgraph.training.cli prepare-data

# 3. test suite
python -m pytest tests/ -q                            # expect: 40 passed

# 4. classical baseline
python -m qgraph.training.cli experiment configs/experiments/gcn_cora.yaml

# 5. hybrid quantum-classical
python -m qgraph.training.cli experiment configs/experiments/qgcn_cora.yaml

# 6. inspect metrics
cat experiments/<timestamp>_qgcn_cora/summary.json
```

Graph-task equivalents: `configs/experiments/{gcn,qgcn}_mutag.yaml`.

## What determinism covers

`set_seed(seed)` seeds python `random`, NumPy, and torch (CPU); CUDA generators are
touched only when CUDA exists. Torch deterministic-algorithm mode is requested
(warn-only). Circuit execution is analytic statevector — inherently deterministic; no
shots/sampling anywhere in training. Ansatz initialization draws from a dedicated seeded
generator tied to the project seed. MUTAG's holdout and the synthetic generators are
seeded by config. Within a fixed environment, re-running a config reproduces its run
(design goal; platform-level float variation beyond our control could alter low digits).

Anything stochastic that we do not currently control is listed as such rather than hidden:
none is known at stage 1, but classifier DataLoader shuffling uses an epoch-derived seed
(derived from the same project seed).

## Checklist before trusting a comparison

- identical `seed`, epochs, optimizer/LR/weight-decay, and patience in both configs
- same split (`split_method` string in summaries should match)
- for quantum runs: same backend family ('statevector' vs 'aer_statevector' are
  numerically equivalent, but record which was used)
- read metrics from `summary.json`, never from memory/console notes
