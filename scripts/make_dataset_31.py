"""31-atom dataset: DMRG ground states (quimb), all 2^31 configurations allowed.

Grid: 36 values of R0/a from 1.05 to 2.80 (step 0.05) by 32 values of Delta/Omega
from about -0.97 to 3 (np.linspace(-2, 3, 40)[8:]; my reading of the sweep range in
the PennyLane generative-quantum-states repository, which the paper's data comes from).
Each R0/a is saved to .cache/r31/ as it finishes, so an interrupted run resumes.
Writes data/rydberg31_dataset.csv and data/rydberg31_shots.npz. This takes hours on a
laptop (DMRG at 1,152 points, bond dimension up to 96).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luqpi.rydberg import dmrg_ground_state, mps_densities, mps_shots, order_parameters, pack_shots, phase_labels  # noqa: E402

N, N_SHOTS, SEED = 31, 1000, 2026
R_GRID = np.round(np.arange(1.05, 2.8001, 0.05), 2)
D_GRID = np.linspace(-2.0, 3.0, 40)[8:]
CACHE = ROOT / ".cache" / "r31"


def one_r(i, R):
    path = CACHE / f"R{i:02d}.npz"
    if path.exists():
        return path
    E, dens, shots = [], [], []
    for j, D in enumerate(D_GRID):
        e, psi = dmrg_ground_state(N, R, D)
        E.append(e)
        dens.append(mps_densities(psi))
        shots.append(mps_shots(psi, N_SHOTS, seed=SEED + 1000 * i + j))
    np.savez(path, E=np.array(E), dens=np.array(dens), shots=np.array(shots, dtype=np.int8))
    return path


def main(jobs=4):
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = Parallel(n_jobs=jobs)(delayed(one_r)(i, R) for i, R in enumerate(R_GRID))
    rows, dens, shots = [], [], []
    for R, p in zip(R_GRID, paths):
        z = np.load(p)
        for D, e in zip(D_GRID, z["E"]):
            rows.append(dict(R0_a=R, Delta_Omega=D, E0=e))
        dens.append(z["dens"])
        shots.append(z["shots"])
    dens, shots = np.concatenate(dens), np.concatenate(shots)
    d = pd.DataFrame(rows)
    d["O_Z2"], d["O_Z3"] = order_parameters(dens)
    d["O_Z2_1000shots"], d["O_Z3_1000shots"] = order_parameters(shots.mean(1))
    d["phase"] = phase_labels(d.O_Z2.values, d.O_Z3.values)
    (ROOT / "data").mkdir(exist_ok=True)
    d.to_csv(ROOT / "data" / "rydberg31_dataset.csv", index=False)
    pack_shots(ROOT / "data" / "rydberg31_shots.npz", shots)
    print(d.phase.value_counts().to_dict())


if __name__ == "__main__":
    main()
