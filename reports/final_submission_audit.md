# Final Submission Audit — QGraph (RESEARCH FROZEN)

Audit date: 2026-08-29 · Auditor: automated checks + manual review · No new research performed.

## PROJECT
QGraph — hybrid quantum-classical graph neural networks (Qiskit + PyTorch Geometric),
four research stages, full artifact provenance, honest negative results.

## FINAL RESEARCH QUESTION
Does preserving multiple structural scales of graph information before quantum
encoding improve the quantum graph representation vs a single-representation QGCN?

## FINAL ANSWER
**NO.** Confirmed on both Cora and MUTAG. Root cause: over-fitting through the
raw-feature (h0) scale path; not a parameter-count artifact (parameter-matched control
scores 0.729 vs multi-scale 0.3805 at ~35k params each).

## FINAL SCIENTIFIC CONCLUSION
"The study does not demonstrate a quantum advantage over the classical GCN baseline.
Under the evaluated datasets, budgets, and simulator configuration, the selected QGCN
improves substantially over its weakest early configurations but remains below the
classical baseline, while the tested multi-scale fusion formulation further degrades
performance on both Cora and MUTAG."

## BEST VERIFIED RESULTS
| model | dataset | acc | macro-F1 | source artifact |
|---|---|---|---|---|
| Classical GCN | Cora | 0.757 / 0.782 (seeds 42/43) | 0.757/0.777 | experiments/*_gcn_cora_* |
| QGCN-ZX (QBACKEND_V1) | Cora | 0.735 | 0.7293 | *qgcn_h16_budgetmatch* (reproduces Stage-3 exactly) |
| MultiScaleQGCN full | Cora | 0.3805 ± 0.0163 | 0.3821 | *ms_full_s4[23]* |
| QGCN h24 param-matched control | Cora | 0.729 | 0.7076 | *pmatched_true* |
| Classical GCN | MUTAG | 0.8108 | 0.7327 | Stage-2 record |
| QGCN-ZX | MUTAG | 0.7568 | 0.6563 | *mutag_qgcn_zx_base* |
| MultiScaleQGCN full | MUTAG | 0.7027 | 0.4127 | *mutag_ms_full* |

## NEGATIVE RESULTS (published, root-caused)
1. Stage-2: topology-adaptive conditioning — no gain; shuffled-topology ablation shows
   structural correspondence mattered more than adaptation.
2. Stage-3: re-uploading encoding — slower and weaker than angle encoding everywhere tested.
3. Stage-4: multi-scale fusion — degrades performance on both datasets; capacity ruled
   out by the parameter-matched control; diagnosed raw-h0-path over-fitting.

## DATASETS
Cora (Planetoid public split, node classification) · MUTAG (TUDataset, seeded holdout
documented per run) · synthetic topology-controlled generators for offline tests
(clearly labeled synthetic).

## QUANTUM CONFIGURATION (FROZEN — QBACKEND_V1)
angle encoding · RY/RZ ansatz · linear entanglement · depth 2 · 4 qubits · ZX
measurement · Qiskit statevector simulation (analytic, no shots) · exact
parameter-shift gradients.

## TEST STATUS
81 passed / 0 failed (`python -m pytest tests/ -q`, run during this audit).

## DEMO STATUS
PASS — live inference verified this audit (frozen checkpoint → 0.7350, matches summary
exactly); static page regenerated from artifacts; no stale values, no broken asset
references, no placeholders.

## INSTALLATION STATUS
Documented commands (`pip install -e ".[dev,aer]"`, `prepare-data`) exercised in the
existing environment during prior stages; clean-room venv install NOT re-verified
(stated, not claimed).

## REPRODUCIBILITY STATUS
Single project seed; deterministic analytic simulation; per-run config+history+
checkpoint+summary artifacts; budget-matched Stage-4 control re-produced the Stage-3
record (0.735) exactly; executed reproducibility notebook included
(notebooks/reproducible_results.ipynb, outputs stored).

## SECURITY STATUS
PASS — no secrets in tracked files (scan re-run this audit); `.env.example` placeholders
only; demo is offline and read-only w.r.t. research artifacts.

## DOCUMENTATION STATUS
COMPLETE — README (judge-first), architecture, quantum layer, data pipeline,
experiments, reproducibility, multiscale spec, ablation study, research methodology,
presentation outline, demo guide + 90s script + 3-min structure, FAQ (all spec §30
questions), judging matrix, recording script, HACKATHON_READY checklist.

## ARTIFACT INTEGRITY STATUS
PASS — frozen checkpoints, experiment outputs, configs, and reports untouched by this
audit except a documented reporting correction: a directory-glob bug that let a MUTAG
ms_full_s42 artifact contaminate a Cora result selection was found and fixed; the
correction propagated to the report, demo data, and demo page (git history preserves
the fix). Automated re-check confirms zero label/dataset mismatches across all
experiment directories and zero demo values without a matching summary.

## KNOWN LIMITATIONS
Simulator-only (no hardware/noise); most comparisons 1–2 seeds at smoke-scale budgets;
MUTAG holdout split is seeded-random (no canonical split exists); clean-room venv
install not re-verified; multi-scale tested at one fusion width (scale_dim=8).

## BLOCKING ISSUES
None.

## FINAL SUBMISSION STATUS
**FROZEN FOR SUBMISSION — READY.**
