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

**Why quantum at all?**
Because quantum-ML claims are common and rarely tested rigorously. The project's value
proposition is making the question answerable, not assuming an answer.

**Why graphs?**
Graph-structured data (molecules, citation networks) is a natural fit for testing
whether a quantum feature transform adds anything beyond what message passing already
captures — a strong, well-understood classical baseline exists.

**Why Qiskit?**
Owner directive, and it is the maintained open-source stack with native Python 3.13
support. The project deliberately owns its torch<->Qiskit gradient bridge rather than
depending on the (2.x-incompatible) qiskit-machine-learning integration.

**How many qubits? What simulator? Was real quantum hardware used?**
4 qubits (2 and 6 also studied in Stage 3). Exact analytic statevector simulation via
`qiskit.quantum_info.Statevector` and batched `qiskit-aer` — no shots, no hardware, no
noise model. Real hardware was never used.

**How was the gradient calculated and verified?**
Exact parameter-shift rule: dE/dθ = ½[E(θ+π/2) − E(θ−π/2)] per gate occurrence,
implemented as a custom torch autograd bridge. Verified against central finite
differences to <1e-6 (typically ~1e-9) for all parameter groups, both encodings, both
backends (`tests/test_quantum.py`, `tests/test_adaptive_gradients.py`).

**What was the best QGCN configuration?**
angle encoding / RY-RZ ansatz / linear entanglement / depth 2 / 4 qubits / ZX
measurement (frozen as QBACKEND_V1): Cora 0.735, MUTAG 0.7568.

**Why does multi-scale hurt?**
Diagnostics show classical over-fitting through the raw-feature scale path (an
unregularized projection of the 1433-dim input bypassing graph structure): training
loss → ~0.28 while validation stalls; a wider variant is worse (0.325); mean-fusion
diluting that path is the least-bad variant (0.453). See
reports/multiscale_qgcn_study.md.

**How many seeds?**
Most Cora comparisons: 1–2 seeds (42, 43); Stage-3 matrix rows have 2. MUTAG
validations: 1 seed. Multi-seed (≥5) expansion is future work.
