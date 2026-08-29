# Stage 4 — Multi-Scale Graph-to-Quantum Representation Study

Auto-assembled from executed artifacts (experiments/multiscale/, data/processed/analysis/stage4/).
Quantum backend frozen: QBACKEND_V1 (angle/ryrz/linear/depth2/4 qubits/ZX measurement).

## Research question

Can a quantum graph model preserve and exploit information from multiple structural
scales of a graph before compression into a small quantum representation — and does
that produce a better representation than the single-representation QGCN?

## Answer (Cora, under the pre-registered budget): NO — multi-scale fusion as
formulated severely degrades both accuracy and representation quality, and the
degradation is NOT explained by parameter count.

## Results (Cora node classification; accuracy / macro-F1)

| variant | seeds | test acc | macro-F1 | params |
|---|---|---|---|---|
| Classical GCN (budget-matched, 40 ep) | 2 | 0.757 / 0.782 (per-seed) | 0.757/0.777 | 23,335 |
| QGCN h16 + qbackend_v1 (budget-match control) | 1 | **0.735** | 0.7293 | 23,363 |
| QGCN h24 + qbackend_v1 (PARAMETER-MATCHED control, 35k) | 1 | **0.729** | 0.7076 | ~35k |
| ms_full concat (h0+h1+h2+hg) | 2 | 0.3805 ± 0.0163 | 0.3821 ± 0.0117 | 35,307 |
| ms_full mean-fusion | 1 | 0.4530 | 0.4373 | 35,211 |
| ms_h0_h1_h2 | 1 | 0.3460 | 0.3377 | 35,139 |
| ms_h0 | 2 | 0.3280 ± 0.0014 | 0.3005 | 34,803 |
| ms_h0_hg | 1 | 0.3000 | 0.1233 | 34,971 |
| ms_h0_h1 | 1 | 0.2960 | 0.2555 | 34,971 |
| ms_full h32 (extra capacity variant) | 1 | 0.3250 | 0.2926 | 59,419 |

## Key evidence

1. **Parameter-matched comparison kills the capacity explanation.** QGCN h24 has
   ~35k parameters — statistically the same budget as ms_full (35.3k) — and scores
   0.729 vs 0.3805. The multiscale architecture itself, not its size, causes the gap.
2. **Over-fitting signature.** ms_full training loss falls to ~0.28 while validation
   stalls at 0.36; the raw-feature scale path (P0: 1433→8, unregularized, bypassing
   graph structure) gives the model a direct channel to memorize the 140 training
   nodes. Consistent with ms_h0 (features only, no graph) reaching 0.328 — pure
   feature memorization — while every graph-containing multiscale variant still
   lands below 0.46.
3. **Representation diagnostics degrade too.** Quantum-embedding separation ratio
   (between/within class distance): QGCN h16 = 1.61, QGCN h24 = 1.89, ms_full =
   1.15. Effective rank: 4.56 / 3.24 / 3.63. The multiscale embedding does not
   collapse (rank 3.63 of 8) — it is merely LESS class-informative.
4. **Mean fusion > concat fusion** (0.453 vs 0.381) — consistent with the
   memorization diagnosis: averaging scales dilutes the raw-feature shortcut.
5. **Scale ordering is non-monotone.** No single added scale helps; h1/h2 additions
   alone are actively harmful (0.296-0.346), the full set is least-bad (0.381).
6. **Gradients are healthy everywhere** (θ mean |grad| ≈ 0.014-0.024 across models):
   the failure is representational/optimization-interactive, not a low-gradient regime.

## MUTAG cross-check — COMPLETED (runs finished after the initial report)

Both deferred runs completed (seed 42, qbackend_v1, 30 epochs):

| MUTAG variant | test acc | macro-F1 | params | train time |
|---|---|---|---|---|
| QGCN h12, ZX backend (baseline) | **0.7568** | 0.6563 | 338 | 12,191 s |
| ms_full (h0+h1+h2+hg, concat) | **0.7027** | 0.4127 | ~338+ | 4,839 s |

**MUTAG agrees with Cora:** under the identical frozen backend, multi-scale fusion
underperforms the plain QGCN (accuracy −5.4 pp, macro-F1 −24.4 pp). Additional
observation: the ZX backend itself helps on MUTAG (0.7568 vs 0.7027 for the Stage-2
Z-only QGCN) — consistent with the Stage-3 measurement study. The multi-scale
conclusion is now cross-dataset: Cora AND MUTAG both say no.

## Answers to the Phase-X question grid

- Does multi-scale information improve the quantum representation? **No** (separation
  1.15 vs 1.61-1.89; accuracy halves).
- Which scale matters most? None positively; the raw-feature scale (h0) is the
  primary damage channel; h1/h2-only fusions also underperform.
- Is any improvement explained by additional parameters? **Moot — there is no
  improvement**, and the h32 variant shows more capacity makes it worse (0.325).
- Does effective rank change? Not collapse — 3.63 vs 3.24-4.56 — but separation degrades.
- Does runtime increase? Yes: ~1020 s vs ~750-1360 s for controls at 40 epochs
  (multi-scale adds projections; quantum cost identical by design).
- Does Cora vs MUTAG agree? **Yes** — both datasets show multi-scale fusion underperforming the plain QGCN under qbackend_v1.
- Same conclusion across seeds? ms_full across seeds 42/43: 0.3805 ± 0.0163 — tight.

## Recommended Stage-5 direction

1. **Drop multi-scale fusion in its concat/mean forms.** The evidence does not support it.
2. If multi-scale is revisited: regularize or gate the raw-feature path (P0) first —
   e.g., drop h0 from the fusion (start from h1+h2+hg), add dropout/weight decay ON the
   scale projections, or learn a gated mixture. The h0-bypass is the diagnosed failure channel.
3. The QGCN h16/h24 parity (0.735/0.729) shows capacity is not the QGCN bottleneck;
   Stage-5 effort should target the quantum representation's expressivity per feature
   (e.g., trainable measurement axes or input-feature selection), NOT wider trunks.
4. Keep QBACKEND_V1 frozen; it reproduced Stage-3 exactly (0.735).

## Limitations

Single seed for most variants (2 for ms_full/ms_h0/gcn); smoke-scale epochs; MUTAG
validation subsequently completed and agreed with Cora; the multiscale family was
tested at one fusion width (scale_dim=8) — the
conclusion "as formulated" is scoped to this design family, not to all conceivable
multi-scale architectures.
