# Judge FAQ

**What did you build?**
A reproducible research framework (QGraph) for hybrid quantum-classical graph neural
networks: PyTorch Geometric message passing combined with parameterized quantum
circuits built in Qiskit, trained end-to-end on CPU with exact parameter-shift
gradients, plus four stages of controlled experiments and honest analysis.

**Why does this problem matter?**
Quantum-ML claims are usually tested loosely — different budgets, no parameter-matched
controls, tuned-on-test numbers. A framework that can credibly answer "does the quantum
part help?" (including answering "no") is useful to the field.

**How does it work?**
GCN convolutions produce node embeddings → a trainable projection maps them to 4
values → those become rotation angles of a depth-2 RY/RZ circuit with CNOT entanglement
→ Pauli-X/Z expectation values on 4 qubits become the features a linear head classifies.
Gradients reach the circuit parameters through the exact parameter-shift rule,
implemented as a custom torch autograd bridge over Qiskit.

**What is technically novel?**
Not the QGCN idea itself — the engineering and methodology: a per-occurrence
parameter-mapping that keeps re-uploading gradients exact (a subtle correctness bug the
finite-difference tests caught during development), two numerically-equivalent analytic
backends (pure-Qiskit statevector and batched Aer), a measurement registry (Z/X/Y basis
rotations verified against SparsePauliOp to ~1e-16), mask-sliced quantum evaluation for
tractable CPU training, and full artifact provenance for every reported number.

**What part was hardest?**
Making the quantum gradients exactly correct and verifiably so — including catching
two real gradient bugs (a multi-occurrence shift error and a shared-theta shift error)
by the finite-difference gate, and diagnosing a silent config-merge bug that had been
turning classical baselines into hybrid runs.

**What data did you use?**
Cora (Planetoid public split) for node classification; MUTAG (TUDataset, seeded holdout
— no canonical split exists) for graph classification; synthetic topology-controlled
datasets for offline tests (clearly labeled synthetic, never presented as real data).

**What baselines did you compare against?**
A budget-matched classical GCN (same epochs/optimizer), parameter-matched QGCN controls
(widened hidden dims to ~35k params), and the frozen Stage-1/2 hybrid baselines.

**Did it work?**
The system works end-to-end (81 tests, live inference 0.735 on Cora reproducing the
recorded result exactly). Scientifically: the best quantum variant (0.735) does not
beat the classical GCN (0.757–0.782), and the Stage-4 multi-scale architecture clearly
hurts (0.38 vs 0.73 at matched parameters). Those negative results are documented with
root-cause analysis.

**What failed?**
Stage-2 topology-adaptive conditioning (no gain; shuffled-topology ablation showed the
structural correspondence mattered more than the adaptation). Stage-4 multi-scale
fusion (severe over-fitting through the raw-feature path; killed by the
parameter-matched control). Stage-3 re-uploading encoding (slower and weaker than angle
encoding everywhere tested). All recorded in the stage reports.

**How reproducible is it?**
One project seed controls python/numpy/torch; simulation is deterministic analytic
statevector; every experiment writes its config, per-epoch history, checkpoint, and
summary; the demo inference script re-produces the recorded accuracy from the frozen
checkpoint. `python -m pytest tests/ -q` verifies the whole stack in ~15 s.

**Can it scale?**
Circuit simulation scales exponentially in qubits (documented cost model: forward =
1 circuit/sample; backward = 2 per shifted occurrence). The mask-sliced design and Aer
batching keep 4-qubit Cora epochs in seconds. Larger qubit counts are a compute
question, not a code question.

**What are the limitations?**
Simulator-only (no hardware, no noise), small budgets, 1–2 seeds for most comparisons,
no quantum advantage demonstrated (explicitly), MUTAG Stage-4 validation incomplete
within the compute budget.

**What would you build next?**
Per the Stage-4 recommendation: drop the failing multi-scale fusion; investigate
trainable measurement axes / input-feature selection for the quantum layer; run
multi-seed (≥5) sweeps of the Stage-3 matrix.
