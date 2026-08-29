# HACKATHON READY — QGraph

Status: **READY** (local demo; no deployment required or attempted)

## The one-liner
Hybrid quantum-classical graph neural networks on Qiskit + PyTorch Geometric, trained
with exact parameter-shift gradients — shipped with four stages of controlled
experiments, matched baselines, and honestly reported (mostly negative) results.

## The one core idea
**A system that can credibly answer "does the quantum part help?"** — including "no".

## Submission checklist

- [x] Project identity clear (README top, demo landing)
- [x] One-line explanation (README)
- [x] Problem explained (README + demo)
- [x] Solution explained (real architecture flow; every box is code)
- [x] Architecture explained (docs/architecture.md + demo diagram)
- [x] Core demo works — live: `python scripts/demo_inference.py` (verified);
      static: `demo/index.html` (offline, artifact-driven)
- [x] Results visible + honest (incl. negative results & limitations)
- [x] Differentiator explained (exact-gradient bridge, provenance, methodology)
- [x] README complete, judge-first structure
- [x] Quick start tested (pip install line + CLI commands exercised in this build)
- [x] Installation documented (pyproject; extras dev/aer)
- [x] Demo instructions documented (docs/hackathon_demo.md)
- [x] 90-second script (docs/hackathon_demo.md)
- [x] 3-minute script (docs/hackathon_demo.md)
- [x] FAQ complete (docs/faq.md)
- [x] Judging matrix complete (docs/hackathon_judging_matrix.md)
- [x] Screenshots/charts complete (demo/assets/*.png — generated from artifacts)
- [x] Security scan complete (no secrets; .env.example placeholders only)
- [x] No placeholder content (scanned demo/, docs/, README)
- [x] No broken links in demo page (relative assets only)
- [x] Tests pass (81/81)
- [x] Reproducibility notebook executed and stored (notebooks/reproducible_results.ipynb)
- [x] Application starts (CLI + live demo verified this build)
- [x] Main demo works (live inference reproduced 0.735 exactly)
- [x] Research artifacts preserved (experiments/ untouched; demo is read-only)
- [x] Claims audited (reports/hackathon_ship_completion.md §Claim audit)
- [x] Repository submittable (gitignored generated payloads; artifacts + code present)

## Verified commands (executed during this ship stage)

```
python -m pytest tests/ -q                                   # 81 passed
python scripts/build_demo.py                                 # rebuild demo data from artifacts
python scripts/demo_inference.py                             # live inference: acc 0.7350 (matches summary.json)
python -m qgraph.training.cli experiment configs/experiments/gcn_cora.yaml
```

## Known limitations
- MUTAG Stage-4 validation COMPLETED after the initial ship: QGCN-zx 0.7568 vs
  ms_full 0.7027 — confirms the Cora negative result cross-dataset.
- Most comparisons are 1–2 seeds at smoke-scale budgets.
- Simulator-only quantum execution (analytic statevector; no hardware/noise).
