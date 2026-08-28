# Ablation Study Design (Stage 2)

Every ablation isolates ONE component of AdaptiveTopologyQGCN relative to a controlled
reference. All runs: seed 42, Cora node task, 4 qubits / depth-2 angle-encoded RYRZ
circuit, identical training budgets; artifacts under `experiments/<ts>_<name>/`.

| ID | Configuration | Isolates |
|---|---|---|
| D | `adaptive_topology_qgcn_cora` | full proposal (fusion + learned conditioning) |
| Ablation 1 | controller input = feature representation only (`topology.enabled: false`) | value of EXPLICIT topology as conditioning input |
| Ablation 2 | `quantum.adaptive.enabled: false` | value of ADAPTATION given fused topology (≡ Model 2 built through the adaptive class) |
| Ablation 3 | `topology.shuffle_seed: 123` | structural CORRESPONDENCE vs marginal distribution of topology features (seeded permutation, training only) |
| Ablation 4 | `freeze_controller: true` | LEARNED conditioning vs fixed random projection |
| Ablation 5 | `noise_conditioning: true` | structure-driven modulation vs seeded-noise modulation |

Interpretation grid (recorded results in docs/research_report.md):

* D > Ablation 2 would suggest adaptation contributes beyond fusion.
* Ablation 2 > B (BasicQGCN) with Ablation 3 ≈ chance-ish drop would suggest explicit
  *matched* topology matters more than adaptation.
* D ≈ Ablations 1/4/5 would suggest the controller's input/learning did not matter —
  i.e., no evidence that structural conditioning drives the measured behavior.
* Any ranking must be read jointly with parameter counts (controller adds trainable
  classical capacity) and single-seed variance caveats.

Shuffling semantics (spec §41): permutation applied to topology ROWS ONLY during
training mode; evaluation always uses true topology; labels/graph untouched; marginal
distribution of T preserved. Generator seeded by `shuffle_seed` for reproducibility.
