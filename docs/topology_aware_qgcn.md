# Topology-Aware Adaptive QGCN — Formal Specification

Written BEFORE implementation (Stage 2 Phase B). The code must implement exactly what is
written here; `docs/research_methodology.md` cross-checks consistency afterward.

## Research question

> Can explicitly topology-aware and structurally conditioned quantum transformations
> improve graph representation learning compared with a fixed, topology-agnostic QGCN
> under constrained quantum resources?

The answer is unknown by design. Improvement, parity, degradation, or conditional
improvement are all admissible outcomes; the deliverable is the controlled capability to
detect which one occurs, not a favored conclusion.

## The three-model distinction (the contribution boundary)

```
MODEL 1  BasicQGCN            Graph → GCN → FIXED quantum transform → prediction
MODEL 2  TopologyAwareQGCN    Graph → GCN ⊕ explicit topology features → FIXED quantum
                              transform → prediction
MODEL 3  AdaptiveTopologyQGCN Model 2 + classical controller → per-node modulation of
                              selected quantum rotation parameters → prediction
```

Model 1 keeps topology implicit (only what message passing absorbs). Model 2 makes
structure an explicit input to the learned transformation but applies one fixed circuit to
every node. Model 3 lets structure influence **the quantum transformation itself**. The
defining novelty examined in this stage is Models 2→3; Model 1 is the frozen baseline.

## Notation and data flow

Graph G=(V,E), adjacency implied by `edge_index`; node features X ∈ R^{n×d_in}.

Topology features T ∈ R^{n×t}: produced by `qgraph.data.topology.extract_topology_features`
(Phase C contract below). Defaults t=2: `[degree, normalized_degree]`.

Classical trunk (identical module reused from Stage 1):

    H = GCNTrunk(X, E)              H ∈ R^{n×h}

Fusion (both new models):

    F = W_f [H ‖ T] + b_f           F ∈ R^{n×q_in},   q_in ≤ N (qubits)
                                    optional ReLU after fusion (config `fusion_activation`)

Quantum input scaling (unchanged from Stage 1): angles = π·tanh(F).

Fixed-transform path (Model 2): z = QuantumLayer(F) exactly as Stage 1.

## Adaptive conditioning (Model 3)

Per node v, a small classical controller g produces conditioning values:

    c_v = g(u_v)                    u_v = T_v   (version A: topology-only, DEFAULT)
                                        or [H_v ‖ T_v]   (version B: config)
    g = Linear(t_c→c_h) → tanh → Linear(c_h→m)     m = number of modulated occurrences

Effective parameter for occurrence i of node v:

    θ'_{v,i} = θ_i + s · tanh(c_{v,i})

* θ ∈ R^m — trainable base rotation parameters (nn.Parameter, exact same reproducible
  init as Stage 1).
* s — `adaptive.scale`, default 0.1: bounds |δ| < s; prevents unbounded rotations.
* Modulated set m: ALL trainable ansatz occurrences (RY/RZ). Data-encoding gates are never
  adaptive. Entanglement ladder is parameterless/fixed. Circuit shape (qubits, depth,
  gates) is input-independent.
* The circuit executed is byte-identical to Stage 1's template; only bound VALUES differ
  per row. No per-node circuit reconstruction.

Circuit evaluation (bridge extension): binding accepts row-wise effective parameters
Θ' ∈ R^{B×m}. Because every gate occurrence already owns a distinct Qiskit Parameter
(Stage 1 D5), per-(row,occurrence) shifts remain EXACT parameter-shift derivatives.

Prediction:

    ŷ = softmax(W_o z_v)            z_v = ⟨Z_w⟩ vector ∈ R^N

### Exact implemented equations (implementation-code contract)

| Documented equation | Code location |
| --- | --- |
| T = extractor(E, n) | `qgraph/data/topology.py::extract_topology_features` |
| H = GCNTrunk(X,E) | `qgraph/models/qgcn.py::_BasicQGCNTrunk` (reused verbatim) |
| F = W_f[H‖T]+b_f | `qgraph/models/topology_qgcn.py` `_fusion_forward` |
| c = tanh(W2 tanh(W1 u)) | `qgraph/quantum/adaptive.py::ConditioningController.forward` |
| Θ' = θ + s·tanh(c), broadcast over rows | `AdaptiveQuantumLayer.forward` (torch ops) |
| z = QC(π·tanh(F); Θ') bridge w/ per-row shift | `qgraph/quantum/bridge.py::ParamShiftQuantumFn` |
| ŷ = head(z) | `_Head` reused |

## Gradient paths (two paths — documented because it is THE learning-critical piece)

```
Loss → head → z measurement
        ↘ PQC parameters Θ'
             ↘ (path 1) base trainable θ      dL/dθ_i = Σ_v dL/dθ'_{v,i}
             ↘ (path 2) δ = s·tanh(c_v) → controller g → u_v → topology/representation
```

Both paths are carried by the same shifted evaluations: per-(v,i) derivatives are computed
once by the bridge; autograd performs both chain-rule aggregations outside the quantum op.
Verification gate: finite-difference agreement for θ, controller weights, and inputs at
float64 (~1e-6 tolerance ceiling, typically ~1e-9 — the Stage 1 standard, not loosened).

## Topology feature contract (Phase C/D)

* `degree`: incident-edge count read from PyG's both-directions storage
  (`bincount(edge_index[0])`); integer-valued tensor.
* `normalized_degree = degree / max(degree_max, 1)` ∈ [0,1]; normalization is structural,
  deterministic, per-graph — uses no labels and no cross-split statistics (no leakage;
  spec §10 satisfied: deterministic, documented here, tested).
* Optional extras behind explicit config (`features:` list): `clustering`. Expensive ones
  deliberately excluded from defaults.
* Output: float32 Tensor `[n_nodes, t]`, aligned with node ordering; isolated nodes ⇒
  degree 0, normalized degree 0, clustering 0 (0/0 defined as 0).

## Controlled variants (ablation switches — all config-driven)

| Variant | Switch | Purpose |
|---|---|---|
| C: TopologyAwareQGCN | `model.type: topology_qgcn` | fusion without adaptation |
| D: AdaptiveTopologyQGCN | `model.type: adaptive_topology_qgcn` | full proposal |
| Ablation 1 | `topology.enabled: false` on adaptive model | adaptation w/o explicit topo features (controller eats H-style rep passed as-is) |
| Ablation 2 | type `topology_qgcn` (= adaptive with adaptation off) | isolate adaptation given fusion |
| Ablation 3 | `topology.shuffle_seed: k` | permute T across nodes (seeded permutation) destroying structure↔feature correspondence while preserving marginal distribution |
| Ablation 4 | `adaptive.freeze_controller: true` | controller frozen at init; conditioning static-ish random projection — tests whether LEARNED conditioning matters |
| Ablation 5 | `adaptive.conditioning_input: noise` | seeded random control input replacing structural information |

Shuffling note (spec §41): permutation generated from a dedicated generator seeded by
`shuffle_seed`, re-derived deterministically per call so runs are reproducible; labels and
graph untouched; only T rows are permuted.

## What this stage does NOT claim

No quantum advantage, no hardware speedup, no general superiority over classical GNNs,
no proven mechanism claims. Statements permitted: measured performance differences under
the stated configurations, resource accounting, ablation evidence, simulator-based
observations with single/multi-seed caveats as recorded.
