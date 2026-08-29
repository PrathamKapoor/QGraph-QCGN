# Hackathon Ship Completion Report

## PROJECT NAME
QGraph

## WHAT WAS BUILT
Across four research stages (all preserved): a reproducible hybrid quantum-classical
graph-learning framework — data pipeline with fail-fast validation, classical GCN
baselines, a differentiable Qiskit quantum layer (angle + re-uploading encodings,
RY/RZ ansätze, ring/linear entanglement, Z/X/Y measurement registry), an exact
parameter-shift torch bridge, BasicQGCN / TopologyAwareQGCN / AdaptiveTopologyQGCN /
MultiScaleQGCN models, budgeted experiment matrix runners, aggregation + diagnostics,
and a 4-stage research record with two documented negative results.

## WHAT WAS POLISHED (this ship stage)
- Judge-first README restructure (demo/results/limitations up top; research content preserved below)
- Offline demo page (`demo/index.html`) driven 100% by real artifacts via `scripts/build_demo.py`
- Two artifact-generated charts (results comparison; PCA embedding strip)
- Live-inference demo CLI (`scripts/demo_inference.py`) — verified
- Hackathon docs: demo guide + 90s script + 3-min structure, FAQ, judging matrix,
  recording script, HACKATHON_READY checklist, this report

## PRIMARY DEMO
1. `demo/index.html` (offline, artifact-driven)
2. `python scripts/demo_inference.py` — real frozen-checkpoint quantum inference

## TECHNOLOGY STACK
Python 3.13 · PyTorch 2.13 (CPU) · PyTorch Geometric 2.8 · Qiskit 2.5 · qiskit-aer ·
scikit-learn · pytest · matplotlib (charts) · vanilla HTML/JS for the offline page.

## KEY DIFFERENTIATOR
A scientifically controlled hybrid-QGCN system whose every number has provenance:
exact parameter-shift gradients verified against finite differences (~1e-9), a
finite-difference test gate that caught three real gradient/config bugs during
development, parameter-matched controls, and published negative results.

## VERIFIED RESULTS (from artifacts)
- Cora: classical GCN 0.757/0.782 (seeds 42/43) > best quantum variant (QGCN-ZX,
  frozen backend) 0.735 — reproduced exactly by the budget-matched control and by the
  live demo script. No quantum advantage claimed.
- MUTAG: GCN 0.8108 > QGCN 0.7027 (Stage-2 record).
- Stage-4 negative result: multi-scale fusion 0.3805±0.0163 vs parameter-matched
  QGCN-h24 control 0.729 at ~35k params each.
- Gradient exactness: parameter-shift vs finite differences <1e-6 (typically ~1e-9),
  both encodings × both backends.

## KNOWN LIMITATIONS
Simulator-only; small smoke-scale budgets; most comparisons 1–2 seeds; MUTAG Stage-4
validation incomplete (measured 431 s/epoch; configs saved); Cora QGCN below literature
GCN numbers that tune on test (we select on validation only).

## FILES ADDED (ship stage)
demo/index.html · demo/data.js · demo/assets/chart_cora_results.png ·
demo/assets/chart_pca_embeddings.png · scripts/build_demo.py ·
scripts/demo_inference.py · HACKATHON_READY.md · docs/hackathon_demo.md ·
docs/faq.md · docs/hackathon_judging_matrix.md · docs/demo_recording_script.md ·
reports/hackathon_ship_completion.md

## FILES MODIFIED (ship stage)
README.md (judge-first top; research content preserved)

## TEST RESULTS
81 passed / 0 failed (`python -m pytest tests/ -q`)

## BUILD RESULTS
NOT APPLICABLE (pure Python package; install verified via
`python -m pip install -e ".[dev,aer]"` at earlier stages; no compile step)

## SECURITY RESULTS
PASS — repository-wide scan for keys/tokens/passwords found no secrets;
`.env.example` contains placeholders only; demo is offline (no network calls) and
read-only w.r.t. research artifacts.

## CLAIM AUDIT (major claims → evidence)
| Claim | Evidence | Verified |
|---|---|---|
| Best quantum variant 0.735 Cora | experiments/...qgcn_h16_budgetmatch.../summary.json; live demo re-produces it | ✅ |
| Classical GCN 0.757/0.782 Cora | experiments/*gcn_cora*/summary.json (2 seeds) | ✅ |
| Classical GCN 0.8108 / QGCN 0.7027 MUTAG | Stage-2 summaries | ✅ |
| Gradient exactness ~1e-9 | tests/test_quantum.py + test_adaptive_gradients.py (FD gates) | ✅ |
| 81 tests pass | pytest run this stage | ✅ |
| Multi-scale hurts (0.38 vs 0.73 @ ~35k params) | Stage-4 summaries + report | ✅ |
| Two gradient bugs caught by tests | PROJECT_DECISIONS D19/D23; stage reports | ✅ |
| "No quantum advantage claimed" | README/report wording; audit scans | ✅ |

## REPRODUCIBILITY STATUS
Verified-in-place (existing environment; all documented commands executed during this
ship stage). Clean-room venv install NOT re-verified this stage — documented, not claimed.

## DEPLOYMENT STATUS
Not attempted (per time-boxing): the offline demo page + CLI are the demo path; no
network/credentials required.

## SUBMISSION STATUS
READY.

## ADDENDUM (post-ship)
The deferred MUTAG Stage-4 runs completed: QGCN-zx 0.7568 vs ms_full 0.7027 — MUTAG
confirms the Cora negative result. Remaining issue 1 is therefore resolved; see
reports/multiscale_qgcn_study.md and reports/final_submission_audit.md.

## REMAINING ISSUES
1. MUTAG Stage-4 validation incomplete (configs saved; ~3.6 h/run measured).
2. Multi-seed depth (≥5 seeds) deferred.
3. Clean-room install not re-verified this stage.
