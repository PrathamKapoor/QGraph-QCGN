# Research Methodology & Claim Boundary (Stage 2)

## What was done, in order

1. Phase B specification written BEFORE implementation (`docs/topology_aware_qgcn.md`);
   implementation cross-checked against it afterward (equation→code table).
2. Topology extractor validated on hand-constructed graphs (10 tests) before any model
   consumed it; per-dataset statistics generated live into
   `data/processed/topology_statistics_*.json`.
3. Gradient gates at Stage-1 strictness: parameter-shift vs finite differences for base
   theta AND controller weights AND inputs (<1e-6 tolerance, typically ~1e-9), both
   encodings, both backends — see `tests/test_adaptive_gradients.py`.
4. Controlled synthetic datasets where features are CONSTANT so only structure can be
   exploited; used to verify topology actually flows through the pipeline
   (structure-only graph task reaches 1.000 test accuracy through the same code path).
5. Real-data progression + ablations executed via the standard runner with recorded
   artifacts; report auto-generated from those artifacts by `scripts/analyze.py`.

## Implementation↔documentation consistency

The spec's equations map 1:1 onto code locations (table in topology spec §"Exact
implemented equations"). Any future change must update either the doc or the code, not
create divergence silently.

## Statistical discipline and its limits

Single seed (42) per configuration this stage; smoke-scale budgets; deterministic
analytic simulation. Results therefore carry seed-level uncertainty that is NOT quantified
here — multi-seed repetition is future work, not an implicit claim.

## Permitted claims

Empirical comparison under stated configurations; architecture descriptions; resource
accounting; evidence statements from ablations ("under these settings, X changed Y").

## Prohibited claims

Quantum advantage, hardware speedup, exponential/computational superiority, general
superiority over classical GNNs, novelty-by-name-only assertions. The QGCN family remains
hybrid: message passing is classical throughout; circuits run in exact simulation.
