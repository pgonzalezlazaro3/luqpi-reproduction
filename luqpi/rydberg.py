"""1D Rydberg chain (units of Omega = 1):

    H = Omega/2 sum_i X_i - Delta sum_i n_i + sum_{i<j} V0 / |i-j|^6 n_i n_j,  V0 = (R0/a)^6 Omega.

Ground states by exact diagonalisation in the blockade subspace (no two adjacent
excitations; used for the 19-atom set) or by DMRG with quimb (31 atoms, all
configurations, interactions truncated beyond RCUT sites). Order parameters and
phase labels follow arXiv 2601.22006 (Eqs. 24 and 25, threshold 0.8).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

PHASES = ("disordered", "Z2", "Z3")
RCUT = 8  # DMRG keeps interactions up to 8 sites apart; (2.8/9)^6 < 1e-3


def order_parameters(n):
    """|O_Z2| and |O_Z3| from site densities n_j (rows = points, columns = sites j = 1..N)."""
    n = np.atleast_2d(np.asarray(n, float))
    N = n.shape[1]
    j = np.arange(1, N + 1)
    z2 = np.abs(n @ ((2.0 / N) * (-1.0) ** j))
    z3 = np.abs(n @ ((3.0 / N) * np.exp(2j * np.pi * j / 3)))
    return z2, z3


def phase_labels(z2, z3, threshold=0.8):
    """Z2 if O_Z2 > O_Z3 and O_Z2 > threshold, Z3 likewise, else disordered."""
    lab = np.full(len(z2), "disordered", dtype=object)
    lab[(z2 > z3) & (z2 > threshold)] = "Z2"
    lab[(z3 > z2) & (z3 > threshold)] = "Z3"
    return lab


# ---------- exact diagonalisation in the blockade subspace ----------
class BlockadeChain:
    """Exact ground states of an N-site chain restricted to states with no adjacent excitations."""

    def __init__(self, N):
        self.N = N
        states = np.array([s for s in range(1 << N) if s & (s >> 1) == 0], dtype=np.int64)
        self.bits = ((states[:, None] >> np.arange(N)[None, :]) & 1).astype(np.int8)
        index = {int(s): i for i, s in enumerate(states)}
        rows, cols = [], []
        for i, s in enumerate(states):
            for j in range(N):
                k = index.get(int(s) ^ (1 << j))
                if k is not None:
                    rows.append(i)
                    cols.append(k)
        self.flip = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(states),) * 2)
        self.n_exc = self.bits.sum(1).astype(float)
        b = self.bits.astype(float)
        self.long_range = sum((b[:, :-r] * b[:, r:]).sum(1) / r ** 6 for r in range(2, N))

    def hamiltonian(self, R, delta, omega=1.0):
        diag = -delta * self.n_exc + (R ** 6) * omega * self.long_range
        # CSC, not CSR: quimb, once imported, patches CSR products in a way that fails on some machines
        return (0.5 * omega * self.flip + sp.diags(diag)).tocsc()

    def ground_state(self, R, delta, omega=1.0):
        vals, vecs = eigsh(self.hamiltonian(R, delta, omega), k=2, which="SA", tol=1e-10)
        order = np.argsort(vals)
        psi = vecs[:, order[0]]
        probs = psi ** 2
        return dict(E0=float(vals[order[0]]), gap=float(vals[order[1]] - vals[order[0]]),
                    probs=probs / probs.sum(), densities=probs @ self.bits / probs.sum())


def full_space_hamiltonian(N, R, delta, omega=1.0, rcut=None):
    """Dense Hamiltonian on all 2^N configurations (small N only; used to test DMRG)."""
    states = np.arange(1 << N)
    bits = ((states[:, None] >> np.arange(N)[None, :]) & 1).astype(float)
    rmax = N - 1 if rcut is None else min(rcut, N - 1)
    diag = -delta * bits.sum(1)
    for r in range(1, rmax + 1):
        diag = diag + (R ** 6) * omega / r ** 6 * (bits[:, :-r] * bits[:, r:]).sum(1)
    H = np.diag(diag)
    for j in range(N):
        H[states, states ^ (1 << j)] += 0.5 * omega
    return H, bits


# ---------- DMRG with quimb ----------
def rydberg_mpo(N, R, delta, omega=1.0, rcut=RCUT):
    """MPO of H with interactions up to rcut sites, bond dimension rcut + 2."""
    import quimb.tensor as qtn
    D = rcut + 2
    I, X, Nop = np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]]), np.diag([0.0, 1.0])
    W = np.zeros((D, D, 2, 2))
    W[0, 0] = I
    W[D - 1, D - 1] = I
    W[0, 1] = Nop
    for k in range(1, rcut):
        W[k, k + 1] = I
    for k in range(1, rcut + 1):
        W[k, D - 1] = (R ** 6) * omega / k ** 6 * Nop
    W[0, D - 1] = 0.5 * omega * X - delta * Nop
    arrays = [W[0]] + [W] * (N - 2) + [W[:, D - 1]]
    return qtn.MatrixProductOperator(arrays, shape="lrud")


def dmrg_ground_state(N, R, delta, bond_dims=(16, 32, 64, 96), cutoff=1e-10, tol=1e-9, max_sweeps=20):
    """Ground energy and MPS. Falls back to other local eigensolver settings if ARPACK fails to converge."""
    import quimb.tensor as qtn
    H = rydberg_mpo(N, R, delta)
    fallbacks = [{}, {"local_eig_ncv": 30, "local_eig_maxiter": 5000},
                 {"local_eig_backend": "lobpcg", "local_eig_maxiter": 2000}]
    last = None
    for opts in fallbacks:
        try:
            dmrg = qtn.DMRG2(H, bond_dims=list(bond_dims), cutoffs=cutoff)
            dmrg.opts.update(opts)
            dmrg.solve(tol=tol, max_sweeps=max_sweeps, verbosity=0)
            return float(np.real(dmrg.energy)), dmrg.state
        except Exception as err:  # ARPACK non-convergence at a few large-R points
            last = err
    raise RuntimeError(f"DMRG failed at R={R}, delta={delta}: {last}")


def mps_densities(psi):
    """<n_j> for every site of a normalised MPS."""
    Nop = np.diag([0.0, 1.0])
    return np.array([float(np.real(psi.H @ psi.gate(Nop, k, contract=True))) for k in range(psi.L)])


def mps_shots(psi, n_shots, seed):
    """n_shots computational-basis samples, shape (n_shots, N), int8."""
    return np.array([cfg for cfg, _ in psi.sample(n_shots, seed=seed)], dtype=np.int8)


def pack_shots(path, shots):
    np.savez_compressed(path, packed=np.packbits(shots.astype(np.uint8), axis=-1), shape=np.array(shots.shape))


def unpack_shots(path):
    z = np.load(path)
    shape = tuple(z["shape"])
    return np.unpackbits(z["packed"], axis=-1, count=shape[-1]).astype(np.int8).reshape(shape)
