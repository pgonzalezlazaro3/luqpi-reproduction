"""Training-set sampling: the paper's class ratio and three regimes of boundary weighting.

The paper describes uniform, light-boundary and hard-boundary sampling only in words.
Here a point at distance d (in grid steps) from the nearest point of another phase is
drawn with weight exp(-d / tau): tau = 3 (light) or 1 (hard), uniform weights otherwise.
This definition is my own choice.
"""
import numpy as np

PAPER_RATIO = (0.56, 0.27, 0.17)  # disordered : Z2 : Z3 in the paper's training sets
REGIMES = {"uniform": None, "light boundary": 3.0, "hard boundary": 1.0}


def boundary_distance(R, delta, y):
    """Euclidean distance, in grid steps, from each point to the nearest point with another label."""
    ri = np.searchsorted(np.unique(R), R)
    di = np.searchsorted(np.unique(delta), delta)
    G = np.column_stack([ri, di]).astype(float)
    D = np.sqrt(((G[:, None, :] - G[None, :, :]) ** 2).sum(-1))
    D[y[:, None] == y[None, :]] = np.inf
    return D.min(1)


def class_counts(n, ratio=PAPER_RATIO):
    raw = np.asarray(ratio) * n
    counts = np.floor(raw).astype(int)
    for k in np.argsort(-(raw - counts))[: n - counts.sum()]:
        counts[k] += 1
    return counts


def draw_training_set(y, dist, n, regime, rng, ratio=PAPER_RATIO):
    """Indices of a training set of size n with the paper's class ratio, weighted by regime."""
    tau = REGIMES[regime]
    w = np.ones(len(y)) if tau is None else np.exp(-dist / tau)
    idx = []
    for c, k in enumerate(class_counts(n, ratio)):
        pool = np.flatnonzero(y == c)
        idx.extend(rng.choice(pool, size=k, replace=False, p=w[pool] / w[pool].sum()))
    return np.sort(np.array(idx))
