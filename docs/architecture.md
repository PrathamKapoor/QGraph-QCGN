# QGraph Architecture

Stage 1 foundation. Conventions: **CLASSICAL** = differentiable torch operations,
**QUANTUM** = constructed/simulated Qiskit circuits. Everything runs locally on CPU.

## 1. End-to-end data flow (BasicQGCN, node classification)

```
Graph (x, edge_index)                    CLASSICAL  PyG Data
        ↓
GCNConv stack (2 layers default)         CLASSICAL  message passing; ReLU+dropout between
        ↓
h ∈ R^(n_nodes × hidden_dim)             CLASSICAL
        ↓ [select mask rows when training/evaluating a split]
projection Linear(hidden→q_in), q_in≤N   CLASSICAL  trainable dimension reduction
        ↓
angles = π·tanh(·)                       boundary   soft map into (-π, π]; keeps gradients alive
        ↓
Qiskit circuit template                  QUANTUM    per node: encoding + ansatz×depth + CNOTs
Statevector/AerSimulator execution       QUANTUM    exact probabilities
E[Z_w] for w=1..N                        QUANTUM → classical vector in [-1,1]^N
        ↓
Linear(N → num_classes)                  CLASSICAL  prediction head
```

Why each stage exists:

- **Message passing first**: neighborhoods must inform the representation; the quantum
  circuit is a *feature transformer*, not a graph processor.
- **Projection before encoding**: simulators scale exponentially in qubits; the hybrid
  design intentionally compresses to `quantum_input_dim ≤ n_qubits` through a *trainable*
  linear map so compression itself is learned.
- **π·tanh mapping**: rotation gates are 2π-periodic; tanh soft-squashes outliers without
  hard clipping (gradients never die at a boundary).
- **Mask slicing** (training): classical convolutions run on all nodes, quantum circuits
  only on loss-participating nodes — measured ~1.4–5 ms per circuit evaluation makes this
  the difference between seconds and minutes per epoch. Mathematically neutral: nodes
  outside the loss contribute nothing to it (PROJECT_DECISIONS D6).

## 2. Mathematical formulation

Classical layer (PyG GCNConv, Kipf–Welling form):

    H^(l+1) = σ( D̃^(-1/2) Ã D̃^(-1/2) H^(l) W^(l) ),   Ã = A + I

Quantum layer, one sample x ∈ R^d:

    |ψ(x,θ)⟩ = U_ansatz^(L)(θ_L) · U_enc … U_ansatz^(1)(θ_1) · U_enc |0…0⟩
    z_w(x,θ) = ⟨ψ| Z_w |ψ⟩ ∈ [-1, 1]        (one feature per wire)

Angle encoding: `U_enc` applies RY(x_j) once on wire j.
Re-uploading: `U_enc` injects data with rotations *before every depth block*
(even blocks: RX,RZ pattern; odd blocks: RY) so inputs condition multiple gates —
structurally different from repeating angle-encoding layers after the data gate.
Ansatz block: RY(θ)RZ(θ) per wire (or RY-only) then CNOT ring/linear ladder.

Training uses cross-entropy on head logits; gradients reach θ and x through the exact
parameter-shift rule (see docs/quantum_layer.md).

## 3. Module map

```
qgraph/
├── config/loader.py       YAML loading, deep merge, early structural validation
├── data/
│   ├── loaders.py         registry: cora/mutag/synthetic_* → DatasetBundle
│   ├── validation.py      fail-fast checks (dims, labels, masks, NaN, ranges)
│   ├── stats.py           statistics read from actual tensors (never hardcoded)
│   └── synthetic.py       offline-only generators (clearly labeled synthetic)
├── models/
│   ├── classical.py       GCNNodeClassifier / GCNGraphClassifier (baselines)
│   └── qgcn.py            BasicQGCNNodeClassifier / BasicQGCNGraphClassifier
├── quantum/
│   ├── device.py          backend resolution ('statevector'|'aer_statevector', analytic)
│   ├── encodings.py       angle & re-uploading strategies + input-dim contracts
│   ├── ansatz.py          rotation blocks, entanglement patterns, reproducible init
│   ├── measurement.py     Pauli-Z expectations (fast prob path + reference path)
│   ├── circuit.py         template assembly + exact GateSchedule (single source of truth)
│   ├── ops.py             batched/shifted circuit execution (both backends)
│   ├── bridge.py          torch.autograd.Function: parameter-shift gradients
│   └── layer.py           QuantumLayer nn.Module (projection, angles, circuits)
├── training/
│   ├── loops.py           task-specific training loops shared by all models
│   ├── engine_utils.py    HistoryRecorder, EarlyStopping, checkpoint IO
│   └── runner.py          experiment runner (config → artifacts)
├── evaluation/metrics.py  accuracy/P/R/F1 (macro default; micro/weighted too)
└── utils/seeding.py       set_seed (python/numpy/torch/CUDA-if-present), device policy
```

Extension points for later stages (deliberate, not speculative): new encoders register in
`encodings.ENCODING_REGISTRY`; new ansatz axes in `ansatz.ANSATZ_REGISTRY`; pooling
choices behind `resolve_pooling`; models are thin compositions of trunk + QuantumLayer +
head, so TopologyAware/Adaptive variants can swap any stage without touching training code.

## 4. Design decisions with reasons

See PROJECT_DECISIONS.md for the full ledger (D1–D11). Headline:
Qiskit over PennyLane (owner directive D1); analytic execution for reproducibility (D2);
CPU-first everywhere (D3); per-occurrence circuit parameters so parameter-shift stays
exact under re-uploading (D5); mask-sliced quantum evaluation (D6).
