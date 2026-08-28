# Demo Recording Script (for manual screen recording)

Target length: ~100 seconds. Record at 1920×1080, font scaled up (browser zoom 110–125%).

| # | Duration | Screen / shot | Action | Spoken words |
|---|---|---|---|---|
| 1 | 0:00–0:08 | demo/index.html (top) | Slow scroll from title to stat cards | "QGraph: hybrid quantum-classical graph neural networks, built on Qiskit and PyTorch, trained end-to-end on a laptop CPU." |
| 2 | 0:08–0:20 | Results chart | Hover the bars top-to-bottom | "The honest picture: the classical GCN leads at 0.76. Our best quantum variant reaches 0.735. Everything you see was read from executed experiment artifacts." |
| 3 | 0:20–0:38 | Architecture section | Point through the flow boxes | "Node embeddings from graph convolutions are projected to four numbers — those become rotation angles of a real Qiskit circuit. X and Z measurements on four qubits become the features a linear head classifies." |
| 4 | 0:38–0:50 | Quantum trace section | Highlight the conditioning deltas | "This is a real recorded node: its topology features modulate the circuit's rotation angles — bounded, so structure nudges the circuit without destabilizing it." |
| 5 | 0:50–1:10 | Terminal | `python scripts/demo_inference.py` | "Now live: the frozen trained model executes its actual quantum circuits. Full test split: 0.735 — matching the recorded result. Here are per-node quantum embeddings and predictions." |
| 6 | 1:10–1:22 | Terminal | `python -m pytest tests/ -q` | "81 tests pass in seconds — including gradient gates that verify our quantum gradients against finite differences to about one part in a billion." |
| 7 | 1:22–1:35 | #study section | Point at the four-stage table | "Four stages of controlled studies, including two negative results with root-cause analysis. That's the contribution: a system that can credibly say whether quantum components help. QGraph — honest quantum graph learning." |

## Recording checklist
- [ ] Close all other apps; kill background python (task manager) for a clean CPU run.
- [ ] `python scripts/demo_inference.py` rehearsed once (≈10 s runtime).
- [ ] `python -m pytest tests/ -q` rehearsed once (≈15 s).
- [ ] Browser preloaded at demo/index.html (no network needed).
- [ ] Terminal font ≥ 16pt; light theme for contrast.
- [ ] One take per segment; stitch cuts at section boundaries.
