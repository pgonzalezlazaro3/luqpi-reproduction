# Learning Under Quantum Privileged Information: notes from a reproduction attempt

My attempt to reproduce the Rydberg-chain experiment of

> D. Bokov, C. Kohl, S. Schmitt, V. Dunjko, *Machine learning with minimal use of quantum computers: Provable advantages in Learning Under Quantum Privileged Information (LUQPI)*, [arXiv:2601.22006](https://arxiv.org/abs/2601.22006) (2026).

I am a master's student in Quantum Information at Sorbonne Université. I wrote this to understand the paper and to see how its numerical result behaves under small changes. It is not affiliated with the authors, and I may well have misread parts of their setup: corrections and comments are very welcome.

![Reproduction, 31 atoms](figures/reproduction_31atoms.png)

*31-atom chain. (a) Phases from DMRG ground states, labelled with the paper's rule. (b) Accuracy gain of SVM+ over SVM with hyperparameters tuned inside each training set, for three sampling regimes; the dashed line is hard-boundary sampling with hyperparameters tuned once, as I read the paper's protocol. Bands: 95% intervals over 30 paired splits. (c) Hard-boundary gain when the privileged features are estimated from 1000, 100 or 10 measured bitstrings per point instead of exact values.*

## In short

- **The gain is concentrated at few training points near the phase boundaries.** With hyperparameters tuned inside each training set, 31 atoms, hard-boundary sampling: +4.8 points [0.9, 8.7] at 20 points (SVM+ better in 17 of 30 splits, worse in 6) and +0.9 points [0.2, 1.7] at 40; it fades to about zero by 100. The 19-atom set shows the same pattern, +2.1 to +5.0 points at 15 to 40 points. The paper reports 2 to 4 points at 15 to 40 hard-boundary points.
- **It survives shot noise.** Order parameters estimated from only 10 measured bitstrings per point give the same gain as exact values (31 atoms, 20 points: +4.6 against +4.8). So the quantum cost per training point can be small.
- **Uniform sampling helps little at small sizes**, as in the paper (31 atoms, 15 to 30 points: -0.3 to +0.5); in my runs small gains of about one point appear at 40 to 100 points, which the paper does not report.
- **The result depends on how hyperparameters are chosen.** With the paper's protocol as I read it (tuned once on 40-point sets), the 19-atom set gives +2.9 and +2.7 points at 15 and 20 hard-boundary points, close to the paper; the 31-atom set gives +2.1 points [-1.9, 6.1] at 20 points, an interval that includes zero, and for light-boundary sampling the search picks γ* = 1e-5, so SVM+ reduces to SVM (gains between -0.05 and +0.10).
- **Open question:** my 31-atom data differs from the paper's (see below), so I cannot tell how much of the remaining difference comes from the data and how much from the protocol.

## The idea in two sentences

A quantum device computes extra features x\* for each training point (here the Z2 and Z3 order parameters of the ground state); a classical learner uses them only during training, and the deployed model sees only the ordinary inputs x (here the detuning Δ/Ω and the blockade radius R0/a). SVM+ does this by modelling each training point's slack from x\*, so that x\* tells the classifier which points are hard.

## What I did

**Data.** The paper uses 1,152 points from the PennyLane [generative-quantum-states](https://github.com/PennyLaneAI/generative-quantum-states) dataset. The Google Drive folder that holds it returned "not found" when I tried in December 2026, so I rebuilt the data:

| | 31 atoms (main) | 19 atoms (second check) |
|---|---|---|
| Ground states | DMRG (quimb, bond dimension up to 96), all configurations, interactions up to 8 sites apart | Exact diagonalisation in the blockade subspace (no two adjacent excitations, 10,946 states) |
| Grid | 36 values of R0/a, 1.05 to 2.80, by 32 values of Δ/Ω, about -0.97 to 3 | 32 values of R0/a, 1.1 to 2.8, by 36 values of Δ/Ω, -1 to 6 |
| Phase mix (disordered / Z2 / Z3) | 72 / 18 / 10 % | 40 / 39 / 22 % |
| Checks | DMRG equals exact diagonalisation at 11 atoms; rerunning one 31-atom point reproduces the stored energy | Rerunning the script reproduces the stored file |

Hamiltonian: H = Ω/2 Σ X_i − Δ Σ n_i + Σ_{i<j} V0/|i−j|^6 n_i n_j with V0 = (R0/a)^6 Ω. Order parameters and labels follow the paper (Eqs. 24 and 25; a phase is Z2 or Z3 when its order parameter is the larger one and above 0.8). Each point also stores 1,000 measured bitstrings, sampled from its ground state.

**Learning.** Inputs x = (Δ/Ω, R0/a), standardised; privileged features x\* = (O_Z2, O_Z3); three classes, one-vs-rest, RBF kernels. SVM+ is solved in its dual form (as in Eq. 34 of the paper) with Clarabel; a test checks it against the primal (Eqs. 29 to 31). The SVM baseline is scikit-learn's SVC. Training sets keep the paper's 56:27:17 class ratio; sizes 15 to 100; 30 paired splits per setting (SVM and SVM+ see the same training set); the test set is every other grid point.

**Sampling regimes.** The paper describes uniform, light-boundary and hard-boundary sampling in words only. I weight each point by exp(−d/τ), where d is its distance in grid steps to the nearest point of another phase: τ = 3 (light), τ = 1 (hard). This is my choice.

**Two ways of choosing hyperparameters.**
- *Per set:* 5-fold cross-validation inside each training set (C, γ in {0.1, 1, 10, 100}; C\*, γ\* in {0.1, 1, 10, 100} × {0.1, 1, 10}). SVM+ keeps the C, γ chosen for SVM.
- *Tuned once:* my reading of the paper: its grids, 5-fold cross-validation on training sets of 40 points (five draws per regime), then fixed for every size. The paper prints "55-fold", which I read as 5-fold.

## Results, 31 atoms

Mean gain of SVM+ over SVM in accuracy points, [95% interval], and the number of splits (of 30) where SVM+ was better / worse. Accuracies of both models are in `results/summary_31atoms.csv`.

Hyperparameters tuned in each training set:

| Training points | uniform | light boundary | hard boundary |
|---|---|---|---|
| 15 | -0.3 [-0.8, 0.3] 13/14 | -0.3 [-1.6, 1.1] 16/11 | +1.1 [-2.1, 4.3] 16/7 |
| 20 | -0.2 [-0.8, 0.4] 11/14 | +1.2 [0.1, 2.4] 16/6 | +4.8 [0.9, 8.7] 17/6 |
| 30 | +0.5 [-0.1, 1.1] 17/9 | +0.7 [-0.1, 1.5] 14/9 | +1.6 [-0.2, 3.3] 17/8 |
| 40 | +0.8 [0.1, 1.4] 16/7 | +1.1 [0.4, 1.7] 18/9 | +0.9 [0.2, 1.7] 16/12 |
| 50 | +0.4 [-0.4, 1.1] 20/8 | +1.0 [0.4, 1.6] 19/7 | +0.3 [-0.1, 0.7] 18/9 |
| 100 | +1.2 [0.4, 2.0] 18/7 | +0.3 [0.1, 0.5] 23/6 | +0.1 [0.0, 0.3] 16/12 |

Hard boundary, privileged features from measured bitstrings (per-set tuning):

| Training points | exact | 1000 shots | 100 shots | 10 shots |
|---|---|---|---|---|
| 15 | +1.1 [-2.1, 4.3] 16/7 | +0.7 [-2.5, 4.0] 12/10 | +1.8 [-1.4, 5.0] 16/8 | +1.5 [-0.8, 3.9] 15/9 |
| 20 | +4.8 [0.9, 8.7] 17/6 | +4.9 [0.9, 8.9] 17/6 | +4.7 [1.6, 7.8] 19/4 | +4.6 [1.8, 7.4] 20/3 |
| 30 | +1.6 [-0.2, 3.3] 17/8 | +1.5 [-0.3, 3.2] 17/7 | +1.5 [-0.2, 3.3] 19/7 | +1.4 [-0.4, 3.2] 17/9 |
| 40 | +0.9 [0.2, 1.7] 16/12 | +1.0 [0.2, 1.7] 18/11 | +1.1 [0.3, 1.8] 17/10 | +1.0 [0.3, 1.7] 19/10 |

Hyperparameters tuned once (paper's grids):

| Training points | uniform | light boundary | hard boundary |
|---|---|---|---|
| 15 | -0.7 [-1.4, 0.0] 5/16 | +0.1 [-0.1, 0.2] 8/2 | -1.2 [-5.5, 3.1] 13/17 |
| 20 | -0.3 [-1.5, 0.8] 14/14 | -0.1 [-0.3, 0.2] 12/10 | +2.1 [-1.9, 6.1] 23/7 |
| 30 | -0.1 [-0.8, 0.6] 10/19 | 0.0 [-0.3, 0.2] 11/8 | +0.6 [-2.3, 3.6] 22/7 |
| 40 | +1.2 [0.2, 2.1] 16/14 | +0.0 [-0.3, 0.3] 13/13 | +0.7 [-0.3, 1.7] 22/8 |
| 50 | +1.2 [0.5, 1.8] 23/7 | +0.1 [-0.1, 0.3] 13/15 | +0.5 [0.1, 0.9] 23/7 |
| 100 | +2.1 [1.3, 3.0] 25/5 | 0.0 [-0.2, 0.2] 13/10 | +0.2 [0.0, 0.3] 19/9 |

Chosen once: uniform: SVM (C, γ) = (50, 0.1), SVM+ (C, γ, C*, γ*) = (100, 0.1, 1, 1); light boundary: SVM (C, γ) = (100, 1), SVM+ (C, γ, C*, γ*) = (10, 1, 1, 1e-05); hard boundary: SVM (C, γ) = (1000, 1), SVM+ (C, γ, C*, γ*) = (1, 0.01, 100, 0.0001)

## Results, 19 atoms

Hyperparameters tuned in each training set:

| Training points | uniform | light boundary | hard boundary |
|---|---|---|---|
| 15 | +0.3 [-2.1, 2.6] 12/12 | +3.4 [-0.4, 7.2] 20/7 | +5.0 [0.0, 10.0] 18/7 |
| 20 | +0.4 [-1.1, 1.9] 17/9 | -0.1 [-1.2, 0.9] 15/12 | +4.5 [-1.0, 10.0] 14/8 |
| 30 | -0.1 [-1.3, 1.2] 17/9 | +0.1 [-1.3, 1.6] 16/13 | +2.1 [0.1, 4.1] 18/8 |
| 40 | +1.0 [0.2, 1.9] 20/8 | 0.0 [-1.3, 1.2] 16/14 | +2.4 [0.7, 4.2] 24/5 |
| 50 | +1.5 [0.5, 2.5] 16/8 | +1.1 [0.1, 2.1] 21/9 | +1.0 [0.1, 1.8] 21/9 |
| 100 | +0.6 [0.0, 1.2] 15/13 | +0.9 [0.4, 1.4] 22/6 | +0.4 [0.0, 0.8] 19/9 |

Hard boundary, privileged features from measured bitstrings:

| Training points | exact | 1000 shots | 100 shots | 10 shots |
|---|---|---|---|---|
| 15 | +5.0 [0.0, 10.0] 18/7 | +5.1 [0.0, 10.1] 18/7 | +4.9 [-0.1, 9.9] 16/9 | +5.6 [0.2, 11.0] 16/9 |
| 20 | +4.5 [-1.0, 10.0] 14/8 | +5.7 [-0.1, 11.5] 13/10 | +5.3 [-0.4, 10.9] 13/9 | +5.8 [-0.6, 12.1] 15/8 |
| 30 | +2.1 [0.1, 4.1] 18/8 | +2.0 [0.0, 4.0] 17/9 | +1.9 [0.1, 3.7] 18/8 | +1.8 [-0.1, 3.7] 18/8 |
| 40 | +2.4 [0.7, 4.2] 24/5 | +2.5 [0.8, 4.2] 24/5 | +2.0 [0.3, 3.8] 22/6 | +1.9 [0.1, 3.7] 22/5 |

Hyperparameters tuned once:

| Training points | uniform | light boundary | hard boundary |
|---|---|---|---|
| 15 | +0.9 [-0.7, 2.5] 17/12 | -1.0 [-2.5, 0.4] 14/15 | +2.9 [0.2, 5.7] 20/10 |
| 20 | +0.5 [-1.1, 2.1] 14/16 | +0.1 [-1.6, 1.8] 16/14 | +2.7 [0.2, 5.1] 20/9 |
| 30 | +3.2 [1.8, 4.6] 26/4 | +1.2 [0.6, 1.7] 23/7 | +0.9 [0.2, 1.6] 24/6 |
| 40 | +0.9 [-0.2, 2.0] 18/12 | +0.7 [-0.1, 1.5] 24/6 | +0.2 [-0.4, 0.8] 18/12 |
| 50 | +2.3 [1.1, 3.5] 24/6 | +0.6 [-0.1, 1.4] 20/7 | +0.4 [-0.2, 0.9] 18/10 |
| 100 | +3.1 [2.4, 3.9] 27/2 | +0.9 [0.6, 1.1] 26/3 | -0.2 [-0.4, 0.0] 9/18 |

Chosen once: uniform: SVM (C, γ) = (10, 0.1), SVM+ (C, γ, C*, γ*) = (1, 0.1, 1, 1e-05); light boundary: SVM (C, γ) = (1000, 0.1), SVM+ (C, γ, C*, γ*) = (1, 0.01, 100, 1e-05); hard boundary: SVM (C, γ) = (2500, 0.1), SVM+ (C, γ, C*, γ*) = (1, 0.01, 100000, 1)

![Reproduction, 19 atoms](figures/reproduction_19atoms.png)

## Differences from the paper, so please compare with care

1. **Data.** My 31-atom phase mix is 72 / 18 / 10 %, against 56:27:17 in the paper's training sets (I keep that ratio when drawing training sets, but the pool differs). The repository that hosts the original data describes finite-time adiabatic sweeps, while the paper mentions DMRG; I have not been able to check which explains the difference.
2. **Sampling regimes** are my own definition (above).
3. **Tuning protocol.** Details such as which training sets are used for tuning can matter, since the gain depends on how hyperparameters are chosen.
4. **19 atoms** uses the blockade approximation, which is rough at small R0/a, and a wider detuning range than the paper.
5. **Scaling.** Inputs are standardised over the whole grid (this uses no labels).
6. **Solver.** The SVM+ quadratic program failed to solve in 0 of 1,440 splits for 31 atoms and 1 of 1,440 for 19 atoms; those splits are left out and counted in the `failed_fits` column.

## Running it

```bash
pip install -r requirements.txt
python tests/test_checks.py                       # about a minute
python scripts/run_experiments.py --system 31     # about 4 minutes on 4 cores
python scripts/run_experiments.py --system 19
python scripts/make_figures.py
```

The datasets are in `data/`. `scripts/make_dataset_19.py` rebuilds the 19-atom set in about a minute. `scripts/make_dataset_31.py` rebuilds the 31-atom set (several hours of DMRG); the shipped 31-atom file came from an earlier run of the same procedure, and the script reproduces its energies and order parameters to DMRG precision on the points I checked, while the random bitstrings will differ.

## Layout

```
luqpi/       svmplus.py (SVM and SVM+), rydberg.py (Hamiltonian, exact and DMRG ground states, order parameters), sampling.py
scripts/     make_dataset_19.py, make_dataset_31.py, run_experiments.py, make_figures.py
data/        datasets and packed bitstrings
results/     summary_*.csv (one row per setting), splits_*.csv (one row per split), tuned_once_*.json, run logs
figures/     reproduction_31atoms.png, reproduction_19atoms.png
tests/       test_checks.py
```

## Thanks

All credit for the idea and the theory goes to the authors of arXiv:2601.22006, and for the dataset design to the PennyLane generative-quantum-states project. Any mistake here is mine.

MIT licence.
