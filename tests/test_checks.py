"""Sanity checks. Run with:  python -m pytest -q tests   (about a minute)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luqpi import rydberg as ry  # noqa: E402
from luqpi.sampling import class_counts  # noqa: E402
from luqpi.svmplus import rbf, svmplus_fit, svmplus_fit_primal  # noqa: E402


def test_svmplus_dual_equals_primal():
    """Same optimum and same decision values from the dual (used) and the primal."""
    rng = np.random.default_rng(0)
    for C, Cs in [(1, 1), (10, 1), (0.5, 10), (3, 1000)]:
        X, Xs, Xt = rng.normal(size=(30, 2)), rng.normal(size=(30, 2)), rng.normal(size=(50, 2))
        y = np.where(rng.random(30) < 0.4, 1, -1)
        K, Ks = rbf(X, X, 1.0), rbf(Xs, Xs, 0.5)
        d, p = svmplus_fit(K, Ks, y, C, Cs), svmplus_fit_primal(K, Ks, y, C, Cs)
        assert abs(p["objective"] - d["objective"]) <= 1e-4 * abs(d["objective"])
        Kt = rbf(Xt, X, 1.0)
        assert np.abs((Kt @ d["a"] + d["b"]) - (Kt @ p["a"] + p["b"])).max() < 1e-3


def test_labels_match_stored_order_parameters():
    for n in (19, 31):
        d = pd.read_csv(ROOT / "data" / f"rydberg{n}_dataset.csv")
        assert (ry.phase_labels(d.O_Z2.values, d.O_Z3.values) == d.phase.values).all()


def test_exact_19_atoms_matches_dataset():
    d = pd.read_csv(ROOT / "data" / "rydberg19_dataset.csv").sample(3, random_state=0)
    chain = ry.BlockadeChain(19)
    for _, r in d.iterrows():
        gs = chain.ground_state(r.R0_a, r.Delta_Omega)
        z2, z3 = ry.order_parameters(gs["densities"])
        assert abs(gs["E0"] - r.E0) < 1e-6 and abs(z2[0] - r.O_Z2) < 1e-5 and abs(z3[0] - r.O_Z3) < 1e-5


def test_dmrg_matches_exact_diagonalisation_11_atoms():
    for R, D in [(1.5, 1.0), (2.4, 2.5)]:
        E, psi = ry.dmrg_ground_state(11, R, D)
        H, bits = ry.full_space_hamiltonian(11, R, D, rcut=ry.RCUT)
        w, v = np.linalg.eigh(H)
        assert abs(E - w[0]) < 1e-6
        assert np.abs(ry.mps_densities(psi) - (v[:, 0] ** 2) @ bits).max() < 1e-5


def test_class_counts_follow_paper_ratio():
    assert list(class_counts(15)) == [8, 4, 3] and list(class_counts(100)) == [56, 27, 17]


if __name__ == "__main__":  # also runs without pytest:  python tests/test_checks.py
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
