# Quantum Representation Study (Stage 3)

Written BEFORE Stage-3 experiments ran (Phase C). Frozen prior conclusions remain intact:
Stage 2 did NOT establish that topology-aware adaptation improves QGCN performance, and
the classical GCN remains substantially stronger than every hybrid variant tested
(Cora 0.7570 vs ≤0.5410; MUTAG 0.8108 vs 0.7027).

## Research question

> Which quantum encoding and circuit-design choices most strongly affect the quality of
> learned graph representations in the current hybrid QGCN architecture?

## Secondary questions (all answered empirically; none assumed)

S1 Does encoding strategy (angle vs re-uploading) affect performance?
S2 Does re-uploading help?
S3 Does circuit depth help?
S4 Does entanglement topology (ring vs linear) help?
S5 Does qubit count help?
S6 Does the quantum representation collapse (near-constant / low-effective-rank outputs)?
S7 Are gradients sufficiently informative (neutral term: "low-gradient regime" unless
   evidence justifies stronger wording)?
S8 Is the bottleneck quantum capacity, optimization, or the classical-to-quantum
   projection?

## Diagnosis toolkit defined by this stage

| Tool | Artifact | Answers |
|---|---|---|
| Embedding extraction (pre-head) | `data/processed/analysis/embeddings_<run>.json` | S6 |
| Collapse diagnostics: per-dim var, pairwise/class distances, effective rank (participation ratio + singular spectrum) | same file | S6 |
| Gradient statistics per parameter group (quantum θ / projection / trunk / head / controller) from one real training step | `data/processed/analysis/gradients_<run>.json` | S7 |
| Parameter sensitivity: ‖f(θ±ε)−f(θ)‖ response per occurrence | `data/processed/analysis/sensitivity_<run>.json` | S7/S8 |
| Information funnel: variance(H) → variance(proj) → variance(z) | inside gradients file | S8 |
| Controlled matrix runs (encoding × ansatz/entanglement, then depth, qubits, measurement, projection) with multi-seed | experiment dirs | S1–S5, S8 |

## Staged experimental design (no Cartesian explosion; budgeted in scripts/run_matrix.py)

Tier 1 — encoding × ansatz/entanglement on BasicQGCN/Cora: {angle, reuploading} ×
{ry+linear, ry+ring, ryrz+linear, ryrz+ring}, seeds {42, 43}. Selection rule for the
representative configuration carried into later tiers: highest MEAN VALIDATION accuracy;
ties broken by (lower train time, fewer trainable parameters). Test labels never select.

Tier 2 — depth {1,3} and qubits {2,6} around the Tier-1 representative (plus its own
seed pair), then measurement {z_all→zx} and projection {q → 2q under re-uploading}
single-object changes. If runtime budget is exceeded, tiers are cut in published order.

Validation — top configurations repeated on MUTAG (graph task) with the selection rule
stated in the final report (validation-based, never test-based).

## What this study does NOT claim

Diagnostics describe representations; they are not quality verdicts. No barren-plateau
claim will be made unless evidence forces stronger language; the neutral term is
"low-gradient regime". No claim that more qubits/axes/parameters are inherently better.
