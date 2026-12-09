# Hybrid Quantum-Classical Fourier Neural Operator for Two-Dimensional Shallow-Water Dynamics

**Research question:** can a parameterised quantum circuit inside a Fourier Neural Operator improve
prediction of 2D shallow-water flow compared with classical neural operators?

> **Status:** solver, dataset and classical FNO are done. **The quantum part is not implemented yet**,
> so there is no answer to the question and no quantum result. When added, the circuit will run on a
> simulator (Qiskit Aer), not on quantum hardware. All data is simulated, not weather observations.

| Phase | State | Write-up |
|---|---|---|
| 1. Audit and design | done | [audit](docs/phase1_audit.md) |
| 2. Solver | validated | [solver](docs/phase2_solver.md) |
| 3. Dataset | validated | [dataset](docs/phase3_dataset.md) |
| 4. Classical FNO | baseline passed | [FNO](docs/phase4_fno.md) |
| 5-9. Qiskit circuit, hybrid, experiments, analysis, paper | not started | |

## Problem
```
h_t    + (hu)_x              + (hv)_y              = 0
(hu)_t + (hu^2 + g h^2/2)_x  + (huv)_y             = 0
(hv)_t + (huv)_x             + (hv^2 + g h^2/2)_y  = 0
```
Periodic square, flat bottom, no source terms, `g = 1`.

## Current results (test set, one step, 3 seeds)
| Method | Relative L2, all channels |
|---|---|
| No change | 82.26% |
| Linear-wave solution (no learning) | 2.91% |
| Classical FNO | 0.55 ± 0.02% |

## Install and reproduce
Python 3.11 or newer. Run from the repository root.
```bash
python -m venv .venv
.venv\Scripts\activate              # Windows
# source .venv/bin/activate         # Linux / Mac
pip install -r requirements.txt

python -m pytest tests/test_solver.py tests/test_fno.py
python scripts/01_validate_solver.py
python scripts/02_make_dataset.py     # about 5 minutes
python -m pytest                      # all tests, including dataset checks
python scripts/03_train_fno.py        # about 25 minutes on 2 CPU cores
python scripts/04_evaluate_fno.py
```
`03_train_fno.py` overwrites the committed checkpoints in `results_swe/phase4/`.
`04_evaluate_fno.py` also works with the committed checkpoints after step 02.
Tested on Linux, Python 3.13, torch 2.15, numpy 2.5; not yet tested on Windows.

## Layout
`swe/` library, `scripts/` numbered steps, `tests/`, `configs/`, `docs/`, `results_swe/`, `legacy/`.

## History
`legacy/` holds version 1 (advection-diffusion and 1D Burgers with a hand-written quantum-state
simulation). Those are not shallow-water experiments and their results are kept separate.

## Limitations and next steps
Idealised physics, one narrow family of gentle flows, small dataset, CPU only. Next: the Qiskit
circuit (Phase 5), then the hybrid model and controlled comparisons.
