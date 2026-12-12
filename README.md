# Hybrid Quantum–Classical Fourier Neural Operator for Two-Dimensional Shallow-Water Dynamics

A controlled, reproducible simulation study. **Research question:** if a small parameterised Qiskit circuit is added to a
Fourier Neural Operator (FNO) that predicts 2D shallow-water flow, does accuracy improve compared with the FNO alone,
with a classical branch of equal size, and with the same circuit without entangling gates?

> **Headline result (6 seeds, pre-specified rules): no measurable difference.** One-step test error 0.810% for the Qiskit
> model against 0.807% for the plain FNO (relative difference +0.4%, 95% CI −1.1% to +1.9%). The quantum model is about 2.6× slower
> per training step on the simulator. **No quantum hardware was used, and no quantum advantage is claimed.** All data are
> simulated, not weather observations.

## Two separate projects in this repository
| Folder | What it is |
|---|---|
| `swe/`, `scripts/`, `configs/`, `tests/`, `results_swe/`, `docs/`, `paper/` | **New work:** shallow-water solver, dataset, FNO, Qiskit hybrid, experiments, paper |
| `legacy/` | **Earlier work (version 1):** advection–diffusion and 1D Burgers experiments, kept unchanged. Not shallow-water, and its results must not be mixed with the new ones. See `legacy/NOTE.md` |

Earlier versions are also preserved in Git history.

## Problem
Periodic unit square, flat bottom, no source terms, g = 1:
```
h_t    + (hu)_x              + (hv)_y              = 0
(hu)_t + (hu² + g h²/2)_x    + (huv)_y             = 0
(hv)_t + (huv)_x             + (hv² + g h²/2)_y    = 0
```
Learned map: q(t) → q(t+0.1), q = (h, u, v). Metric: relative L2 error normalised by the deviation from rest.

## Method
```
state (h,u,v) → lift → 4 Fourier layers → [branch] → head → change in state, added to the input
[branch]: 1×1 conv → |4 low Fourier modes| → angles π·tanh(a·f+b) → CORE → gains → v + gain·lowpass(v)
```
![architecture](paper/figures/architecture.png)

**Compared cores** (everything else identical, same starting weights per seed): none (FNO) · 4→8→4 MLP (76 weights) ·
**Qiskit circuit** (16 weights) · same circuit without CNOTs (16) · parameter-matched classical tanh layer (16).

### The quantum circuit (real Qiskit, simulated)
4 qubits, 2 layers; per layer: `RY(x_q)` encodes an input angle, then trainable `RZ`, `RY`, then a ring of CNOTs. Readout: ⟨Z_q⟩ for each qubit,
so 4 numbers in [−1,1]. Depth 14 (6 without CNOTs). Run on `AerSimulator` (statevector, double precision, exact expectation values, no noise).
Gradients by the parameter-shift rule, checked against finite differences (<1e-10) and Qiskit Machine Learning `EstimatorQNN`+`TorchConnector` (<1e-6).
![circuit](paper/figures/circuit_with_cnot.png)

## Install
Python 3.11+ (tested: 3.13, Linux). `pip install -r requirements.txt` (exact tested versions: `requirements-tested.txt`; Qiskit 2.6.3, Aer 0.18.4, PyTorch 2.15.0).
Windows and macOS are untested. Full instructions: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Run
```bash
python -m pytest -q                              # 59 tests; saved output results_swe/test_output.txt
python scripts/02_make_dataset.py                # regenerate data (deterministic; data are not stored in Git)
python scripts/06_make_shift_sets.py             # generalisation sets
python scripts/03_train_fno.py && python scripts/04_evaluate_fno.py     # classical baseline (60 epochs)
python scripts/05_qiskit_report.py               # circuit report and diagrams
python scripts/07_run_experiment.py              # 5 models x 6 seeds x 30 epochs (about 2.4 h on 2 cores; resumable)
python scripts/08_benchmark.py                   # timing (run alone)
python scripts/09_analyze_experiment.py          # tables, figures -> results_swe/phase7/summary.md
```

## Results (6 seeds; full tables in `results_swe/phase7/summary.md` and `paper/paper.pdf`)
| Model | Params | One-step rel. L2 (%) | 95% CI | Train step (ms) |
|---|---|---|---|---|
| FNO | 464,099 | 0.807 | 0.772–0.841 | 135 |
| FNO+MLP | 464,304 | 0.812 | 0.778–0.845 | 159 |
| FNO+Qiskit | 464,244 | 0.810 | 0.776–0.843 | 347 |
| FNO+Qiskit, no CNOT | 464,244 | 0.814 | 0.782–0.845 | 336 |
| FNO+matched classical | 464,244 | 0.812 | 0.775–0.848 | 161 |

Reference points: no-change prediction 82.3%; linear-wave formula 2.91%; FNO with 60 epochs 0.55%.
Paired comparisons (Qiskit minus other, relative): vs FNO +0.4% [−1.1, +1.9]; vs matched −0.3% [−2.8, +2.3]; vs no-CNOT −0.5% [−2.1, +1.1]
(Holm p = 1.0 for all). Rollout to t = 0.5 and shifted-condition tests also show no meaningful differences (details in the paper).
![errors](paper/figures/rollout_error.png)

## Limitations
- Simulator only; 4 qubits are trivially simulable. Nothing here concerns hardware, noise or quantum advantage.
- One circuit/fusion design; the branch sees only 4 numbers per sample. At initialisation the circuit-weight gradients were ~100× smaller than other branch weights.
- 30-epoch budget (half the baseline's), all best checkpoints at the last epoch, so not converged; 6 seeds (intervals about ±2%).
- Easy, smooth, periodic flows; labels have 0.1–0.5% error, comparable to model error; no real data, PDEBench not used.
- Timings from two runs sharing 2 CPU cores. Windows untested. Fresh-clone check covered the test suite, not a full re-run of the experiment.

## Future work
Longer training; harder (shock-dominated or non-periodic) flows or a public benchmark such as PDEBench; richer circuit inputs and more qubits; more seeds; noise models.

## Documentation
`docs/phase*_pass_limits.md` were written before each phase's tests. `docs/phase7_protocol.md` fixed the analysis rules before training.
`docs/phase8_audit.md` is the audit (completed, failed, pending). `paper/paper.pdf` is the paper; `docs/internship_summary.md` is a short summary.

## AI assistance
This work was developed with an AI assistant (Claude). The repository owner should be able to explain and re-run every step before presenting it.

## References
See the paper. The Qiskit-FNO literature (Jain et al., arXiv:2306.15415; Marcandelli et al., arXiv:2507.08746; Papierz et al., arXiv:2604.04828) differs from this design.
This project is **not** the PHQFNO of Marcandelli et al.
