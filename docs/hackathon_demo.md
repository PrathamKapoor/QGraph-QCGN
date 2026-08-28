# Hackathon Demo Guide

Everything here is backed by real artifacts in this repository. Nothing is mocked.

## What to show (2-minute path)

1. **Landing page** — open `demo/index.html` in any browser (double-click; fully
   offline). It shows the project identity, the honest results chart, the real
   architecture flow, a real per-node quantum trace, and the limitations.
2. **Live quantum inference** — in a terminal:
   ```
   python scripts/demo_inference.py
   ```
   This loads the frozen trained checkpoint, re-evaluates the full Cora test split
   (0.735 accuracy), and prints a per-node quantum embedding + prediction by
   executing the actual Qiskit circuits. ~10 seconds.
3. **Reproducibility proof** —
   ```
   python -m pytest tests/ -q        # 81 tests
   ```
4. If time remains: `demo/index.html#study` — the four-stage research narrative
   with the negative results.

## 90-second demo script

| Time | Screen | Action | Say |
|---|---|---|---|
| 0–10 s | demo/index.html top | scroll slowly | "QGraph is a research framework for hybrid quantum-classical graph neural networks — quantum circuits as feature transformers inside graph learning, trained end-to-end." |
| 10–25 s | Results chart | point at bars | "The classical GCN baseline is at 0.76–0.78. Our best quantum variant reaches 0.735 — close, but not ahead. We publish that honestly; no quantum advantage is claimed." |
| 25–45 s | Architecture flow | trace the boxes | "The pipeline: graph convolutions produce node embeddings, a trainable projection squeezes them to 4 numbers, those become rotation angles of a Qiskit circuit — RY/RZ layers with a CNOT ladder, depth 2 — and we measure X and Z expectations on every qubit as the features a linear head classifies." |
| 45–70 s | terminal: `python scripts/demo_inference.py` | run it | "This is the frozen trained model executing real circuits right now — full test split gives 0.735, and here are per-node quantum embeddings with predictions. Gradients through the circuit are exact parameter-shift derivatives, verified against finite differences to about 1e-9." |
| 70–82 s | #study section | point at table | "Four research stages: we tested topology-aware adaptation and multi-scale fusion — both negative, with a parameter-matched control proving it's the architecture, not capacity. Those negative results are the most credible part." |
| 82–90 s | top of page | close | "The contribution is a complete, reproducible experimental system — 81 tests, artifact provenance for every number — that can actually answer whether quantum components help." |

## Three-minute presentation structure

1. Problem (0:00–0:30): quantum machine learning claims are rarely tested against
   proper classical baselines under matched budgets.
2. Why it matters (0:30–1:00): the field needs reproducible systems that can say "no"
   credibly; that is how the field calibrates.
3. Solution (1:00–1:30): QGraph — PyG message passing + Qiskit PQC feature transform,
   one configuration system, one artifact schema.
4. Technical innovation (1:30–2:00): exact parameter-shift autograd bridge built
   directly on Qiskit 2.x (after qiskit-machine-learning proved incompatible),
   per-occurrence parameter mapping that keeps re-uploading gradients exact,
   two interchangeable analytic backends.
5. Live demo (2:00–2:30): inference script + test suite.
6. Results & evidence (2:30–2:50): Stage-3 selection table; Stage-4 negative result
   with parameter-matched control.
7. Limitations & closing (2:50–3:00): simulator-only, small budgets, honest.

## Setup for the demo machine

```
python -m pip install -e ".[dev,aer]"
python -m pytest tests/ -q          # expect: 81 passed
python scripts/build_demo.py        # regenerate demo data from artifacts (optional)
python scripts/demo_inference.py    # the live part
```
No network, no credentials, no GPU required. Dataset caches live in `data/raw/`
(regenerate with `python -m qgraph.training.cli prepare-data` if absent).
