# Presentation Outline (12 slides, ~3 minutes)

Evidence-backed content for each slide. Every claim maps to a repository artifact
(see docs/hackathon_judging_matrix.md for the evidence locations).

## Slide 1 — Title
**QGraph** — "Can quantum circuits help graph neural networks? We built the system to
find out honestly."
- Subtitle: hybrid quantum-classical graph learning · Qiskit + PyTorch Geometric · CPU-only

## Slide 2 — Why this problem
- Quantum-ML claims are everywhere; rigorous tests against matched classical baselines are rare.
- Graph learning is the ideal testbed: strong classical baseline (GCN), structured data.

## Slide 3 — Architecture (all real code)
- Flow: Graph → GCN message passing → trainable projection (→4 features) → angle
  encoding → PQC (RY/RZ × depth-2, CNOT ladder) → ⟨X⟩/⟨Z⟩ measurement → linear head.
- Label CLASSICAL vs QUANTUM boxes explicitly (message passing is classical; the
  feature transform is quantum).

## Slide 4 — The quantum component
- 4 qubits · angle encoding · RY/RZ · linear entanglement · depth 2 · ZX measurement.
- Exact parameter-shift gradients through a custom Qiskit↔torch bridge; verified
  against finite differences (~1e-9).

## Slide 5 — Research progression
- Stage 1: reproducible foundation → Stage 2: topology-aware/adaptive → Stage 3:
  representation study → Stage 4: multi-scale.

## Slide 6 — Controlled representation study (Stage 3)
- 16 runs × 2 seeds: angle ≫ re-uploading; linear ≥ ring; ZX measurement best.
- Selection on validation only → frozen backend QBACKEND_V1 (0.735 Cora).

## Slide 7 — Multi-scale experiment (Stage 4)
- Question: do multiple graph scales before the circuit help?
- Full ablation ladder + parameter-matched control.

## Slide 8 — Results (show the chart from demo/assets)
- Cora: GCN 0.757/0.782 · QGCN-ZX 0.735 · ms_full 0.3805±0.0163 · QGCN-h24 control 0.729.
- MUTAG: GCN 0.8108 · QGCN-ZX 0.7568 · ms_full 0.7027.

## Slide 9 — What we learned
- ZX > Z-only (consistent across datasets).
- Multi-scale as formulated HURTS — cross-dataset, not a capacity artifact.
- Root cause: raw-feature shortcut path over-fitting (diagnosed, not guessed).

## Slide 10 — Limitations & future work (FUTURE WORK clearly labeled)
- Simulator-only; small budgets; 1–2 seeds.
- Future: regularized/gated scale fusion, multi-seed sweeps, larger qubit studies.

## Slide 11 — Demo
- Live inference (frozen checkpoint, real circuits, seconds) + offline artifact-driven page.

## Slide 12 — Closing
- "We didn't manufacture a quantum advantage. We built the infrastructure that can
  tell the difference — and reported what we found, including when the answer was no."
