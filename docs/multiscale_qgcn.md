# MultiScaleQGCN — Formal Specification (Stage 4, Phase C)

Written BEFORE implementation. The code must implement exactly these equations;
`reports/multiscale_qgcn_study.md` cross-checks consistency afterward.

## Research question

> Can a quantum graph model preserve and exploit information from multiple structural
> scales of a graph before the information is compressed into a small quantum
> representation?

Outcome is unknown by design (improvement / single-scale-wins / no help /
diagnostics-improve-but-accuracy-does-not are all admissible). Terminology: Scale 0 =
node features; Scale 1 = one-hop neighborhood; Scale 2 = expanded (two-hop)
neighborhood; Graph scale = whole-graph context. These are REPRESENTATION scales, not
different quantum algorithms.

## Frozen quantum backend: `qbackend_v1` (Stage-3 recommendation)

| field | value |
|---|---|
| encoding | angle |
| ansatz | ryrz |
| entanglement | linear |
| depth | 2 |
| n_qubits | 4 |
| measurement | zx (output = [<X1..X4>, <Z1..Z4>], 8 features) |
| quantum_input_dim | 4 |

Defined once as `QBACKEND_V1` in `qgraph/quantum/backends.py`; every experiment YAML
restates the values explicitly (no hidden defaults). Changing any of these requires a
new named backend. The research question is whether a BETTER CLASSICAL REPRESENTATION
improves the SAME constrained quantum backend — the circuit must not grow.

## Mathematical formulation (implementation contract)

Graph G=(V,E), features X ∈ R^{n×d_in}, convolution = PyG GCNConv (symmetrically
normalized adjacency with self-loops).

    H1 = ReLU(GCNConv1(X, A))          ∈ R^{n×h}        (Scale 1)
    H2 = ReLU(GCNConv2(H1, A))         ∈ R^{n×h}        (Scale 2)
    H0 = X                                              (Scale 0)
    Hg = meanpool(H2)                  ∈ R^{1×h}        (graph scale; label-free)
    Hg_i = broadcast(Hg)               ∈ R^{n×h}        (node task only)

Per-scale projections (trainable, no truncation):

    Z0 = P0(H0)   P0: d_in → s
    Z1 = P1(H1)   P1: h → s
    Z2 = P2(H2)   P2: h → s
    Zg = Pg(Hg)   Pg: h → s, broadcast to nodes for the node task

Fusion (two variants, both implemented):

    concat:  Z = [Z0 ‖ Z1 ‖ Z2 ‖ Zg]   ∈ R^{n×4s}      (default; preserves scales)
    mean:    Z = mean(Z0, Z1, Z2, Zg)  ∈ R^{n×s}       (scale-averaging control)

Quantum projection and transformation:

    Q  = Pq(Z)                         Pq: fused_dim → 4 (Stage-3 contract)
    Qout = U(Q, θ)                     angle encoding, RYRZ, linear, depth 2
    M  = [<X_1..X_4>, <Z_1..Z_4>]      exact parameter-shift gradients throughout
    ŷ  = classifier(M)                 Linear(8 → C)

Scale subsets are configured via `model.scales` (any subset containing "h0"; ablations
A–D drop scales, ablation E = full). Graph task: identical pipeline per node, then
global mean pooling of M before the classifier (existing PyG batching; per-graph
context computed within each graph via batch-vector mean, never across the batch).

## Leakage rules (Phase E)

Hg uses only X and A. No labels, no predictions, no test-set statistics anywhere in
scale construction. Pooling is per graph (batch vector), never global-across-graphs on
the graph task.

## Parameter-matched control (Phase N)

Widen BasicQGCN's hidden_dim (16 → 32) so total trainable parameters approximately
match MultiScaleQGCN without adding scales; both parameter counts reported side by
side. Any multiscale-vs-baseline claim must survive this comparison.

## Ablations (Phases L/M)

| ID | scales | fusion |
|---|---|---|
| A | h0 | concat |
| B | h0,h1 | concat |
| C | h0,h1,h2 | concat |
| D | h0,hg | concat |
| E (full) | h0,h1,h2,hg | concat |
| F | h0,h1,h2,hg | mean |

## What this stage does NOT claim

No quantum advantage; no multi-scale superiority without the parameter-matched control;
no claim that scales correspond to different quantum algorithms. Permitted: measured
deltas under stated budgets/seeds, and representation-diagnostic observations.
