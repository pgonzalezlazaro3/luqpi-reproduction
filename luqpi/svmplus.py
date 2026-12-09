"""SVM and SVM+ with Gaussian (RBF) kernels, one-vs-rest.

SVM+ (Vapnik and Vashist, 2009) as used in arXiv 2601.22006: the slack of each
training point is modelled from its privileged features x*,

    xi_i = <w*, psi(x*_i)> + b*,

so x* is needed while training and never at test time.

svmplus_fit solves the SVM+ dual (the form of Eq. 34 of the paper)

    max  sum_i alpha_i - 1/2 sum_ij alpha_i alpha_j y_i y_j K_ij
         - 1/(2 C*) sum_ij (alpha_i + beta_i - C)(alpha_j + beta_j - C) K*_ij
    s.t. sum_i alpha_i y_i = 0,  sum_i (alpha_i + beta_i - C) = 0,  alpha, beta >= 0

with Clarabel. The decision function is f(x) = sum_i alpha_i y_i K(x_i, x) + b, where b
is the multiplier of the first equality constraint. svmplus_fit_primal solves the primal
(Eqs. 29 to 31) in kernel form; tests/test_checks.py checks that both give the same
optimum and the same decision values. I use the dual because the primal QP runs into
numerical trouble for large C and small C*, where K* is close to singular.
The plain SVM baseline is scikit-learn's SVC.
"""
import numpy as np
import scipy.sparse as sp
import clarabel
from sklearn.svm import SVC

EPS = 1e-6  # small ridge on both kernels, for numerical stability
OK = ("Solved", "AlmostSolved")


def rbf(A, B, gamma):
    """Gaussian kernel matrix exp(-gamma |a - b|^2)."""
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2.0 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0.0))


def _solver(P, q, A, b, cones):
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    return clarabel.DefaultSolver(sp.triu(sp.csc_matrix(P)).tocsc(), np.asarray(q, float),
                                  sp.csc_matrix(A), np.asarray(b, float), cones, settings).solve()


def svmplus_fit(K, Ks, y, C, C_star):
    """Binary SVM+ (labels +1/-1) via the dual. Returns a (= alpha * y), b, b*, objective."""
    n = len(y)
    I = np.eye(n)
    Y = np.diag(y.astype(float))
    Kq = (Ks + EPS * I) / C_star
    P = np.block([[Y @ (K + EPS * I) @ Y + Kq, Kq], [Kq, Kq]])
    s = (C / C_star) * Ks.sum(1)
    q = np.concatenate([-1.0 - s, -s])
    A = np.vstack([np.concatenate([y.astype(float), np.zeros(n)]), np.ones(2 * n), -np.eye(2 * n)])
    b = np.concatenate([[0.0, C * n], np.zeros(2 * n)])
    sol = _solver(P, q, A, b, [clarabel.ZeroConeT(2), clarabel.NonnegativeConeT(2 * n)])
    if str(sol.status) not in OK:
        raise RuntimeError(f"SVM+ dual status {sol.status}")
    z, mult = np.array(sol.x), np.array(sol.z)
    return dict(a=z[:n] * y, b=float(mult[0]), b_star=float(mult[1]),
                objective=-(sol.obj_val + C ** 2 / (2 * C_star) * Ks.sum()))


def svmplus_fit_primal(K, Ks, y, C, C_star):
    """Binary SVM+ via the primal in kernel form (used to test svmplus_fit):
    min 1/2 a'Ka + C*/2 c'K*c + C sum_i (K*c + b*)_i
    s.t. y_i (Ka + b)_i >= 1 - (K*c + b*)_i, (K*c + b*)_i >= 0."""
    n = len(y)
    I = np.eye(n)
    P = sp.block_diag([sp.csc_matrix(K + EPS * I), sp.csc_matrix(C_star * (Ks + EPS * I)),
                       sp.csc_matrix((2, 2))]).tocsc()
    q = np.concatenate([np.zeros(n), C * Ks.sum(0), [0.0, C * n]])
    Y = np.diag(y.astype(float))
    A = np.vstack([np.hstack([-Y @ K, -Ks, -y[:, None].astype(float), -np.ones((n, 1))]),
                   np.hstack([np.zeros((n, n)), -Ks, np.zeros((n, 1)), -np.ones((n, 1))])])
    b = np.concatenate([-np.ones(n), np.zeros(n)])
    sol = _solver(P, q, A, b, [clarabel.NonnegativeConeT(2 * n)])
    if str(sol.status) not in OK:
        raise RuntimeError(f"SVM+ primal status {sol.status}")
    z = np.array(sol.x)
    return dict(a=z[:n], b=float(z[2 * n]), b_star=float(z[2 * n + 1]), objective=float(sol.obj_val))


def svm_ovr_scores(Xtr, ytr, Xte, C, gamma, n_classes=3):
    """One-vs-rest RBF SVM decision values, shape (len(Xte), n_classes)."""
    S = np.zeros((len(Xte), n_classes))
    for k in range(n_classes):
        yk = np.where(ytr == k, 1, -1)
        S[:, k] = SVC(C=C, kernel="rbf", gamma=gamma).fit(Xtr, yk).decision_function(Xte)
    return S


def svmplus_ovr_scores(Xtr, Xstr, ytr, Xte, C, gamma, C_star, gamma_star, n_classes=3):
    """One-vs-rest SVM+ decision values. Xstr (privileged) is used for training only."""
    K = rbf(Xtr, Xtr, gamma)
    Ks = rbf(Xstr, Xstr, gamma_star)
    Kte = rbf(Xte, Xtr, gamma)
    S = np.zeros((len(Xte), n_classes))
    for k in range(n_classes):
        yk = np.where(ytr == k, 1, -1)
        m = svmplus_fit(K, Ks, yk, C, C_star)
        S[:, k] = Kte @ m["a"] + m["b"]
    return S
