"""19-atom dataset: exact ground states in the blockade subspace (10,946 states).

Grid: 32 values of R0/a from 1.1 to 2.8 by 36 values of Delta/Omega from -1 to 6.
Writes data/rydberg19_dataset.csv and data/rydberg19_shots.npz (1000 bitstrings per
point, sampled from the exact ground state). About 2 to 5 minutes on a laptop.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luqpi.rydberg import BlockadeChain, order_parameters, pack_shots, phase_labels  # noqa: E402

N, N_SHOTS, SEED = 19, 1000, 2026
R_GRID = np.linspace(1.1, 2.8, 32)
D_GRID = np.linspace(-1.0, 6.0, 36)


def main():
    chain = BlockadeChain(N)
    rows, shots = [], []
    for i, (R, D) in enumerate((R, D) for R in R_GRID for D in D_GRID):
        gs = chain.ground_state(R, D)
        z2, z3 = order_parameters(gs["densities"])
        rows.append(dict(R0_a=R, Delta_Omega=D, E0=gs["E0"], gap=gs["gap"], O_Z2=z2[0], O_Z3=z3[0]))
        rng = np.random.default_rng([SEED, N, i])
        shots.append(chain.bits[rng.choice(len(gs["probs"]), size=N_SHOTS, p=gs["probs"])])
    d = pd.DataFrame(rows)
    d["phase"] = phase_labels(d.O_Z2.values, d.O_Z3.values)
    (ROOT / "data").mkdir(exist_ok=True)
    d.to_csv(ROOT / "data" / "rydberg19_dataset.csv", index=False)
    pack_shots(ROOT / "data" / "rydberg19_shots.npz", np.array(shots))
    print(d.phase.value_counts().to_dict())


if __name__ == "__main__":
    main()
