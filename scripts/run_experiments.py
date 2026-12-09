"""SVM vs SVM+ on the Rydberg-chain datasets, as in Sec. VII of arXiv 2601.22006.

    python scripts/run_experiments.py --system 31          # 31-atom DMRG data
    python scripts/run_experiments.py --system 19          # 19-atom exact data
    python scripts/run_experiments.py --system 31 --quick  # 5 splits, for a smoke test

Three experiments per system, 30 paired splits each (SVM and SVM+ see the same
training set; the test set is every grid point not used for training):

  per-set     hyperparameters chosen by 5-fold CV inside each training set
              (C, gamma in {0.1, 1, 10, 100}; C*, gamma* in {0.1, 1, 10, 100} x {0.1, 1, 10});
              SVM+ keeps the C, gamma chosen for SVM and tunes only C*, gamma*.
  per-set     the same, hard-boundary sampling, with privileged features estimated
  + shots     from 1000, 100 or 10 measured bitstrings per point instead of exact values.
  tuned-once  the paper's protocol as I read it: the paper's grids, 5-fold CV on five
              training sets of 40 points per regime, then fixed for every size.

Writes results/splits_<N>atoms.csv, results/summary_<N>atoms.csv and
results/tuned_once_<N>atoms.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luqpi.rydberg import order_parameters, unpack_shots  # noqa: E402
from luqpi.sampling import REGIMES, boundary_distance, draw_training_set  # noqa: E402
from luqpi.svmplus import svm_ovr_scores, svmplus_ovr_scores  # noqa: E402

SEED = 2026
CLASSES = {"disordered": 0, "Z2": 1, "Z3": 2}
REGIME_ID = {name: i for i, name in enumerate(REGIMES)}
SIZES = (15, 20, 30, 40, 50, 100)
SHOT_SIZES = (15, 20, 30, 40)
SHOTS = (1000, 100, 10)
# the paper's grids (Sec. VII)
PAPER_C = (1, 10, 50, 100, 250, 500, 1000, 2500)
PAPER_GAMMA = (0.01, 0.1, 1, 10, 100)
PAPER_C_STAR = (1, 10, 100, 1e3, 1e4, 1e5)
PAPER_GAMMA_STAR = (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1)
# smaller grids for tuning inside each training set (my choice)
SET_SVM = [(C, g) for C in (0.1, 1, 10, 100) for g in (0.1, 1, 10, 100)]
SET_STAR = [(Cs, gs) for Cs in (0.1, 1, 10, 100) for gs in (0.1, 1, 10)]


def load(system):
    d = pd.read_csv(ROOT / "data" / f"rydberg{system}_dataset.csv")
    X = StandardScaler().fit_transform(d[["Delta_Omega", "R0_a"]].values)  # deployed inputs
    Xs = d[["O_Z2", "O_Z3"]].values                                        # privileged, exact
    y = d.phase.map(CLASSES).values
    dist = boundary_distance(d.R0_a.values, d.Delta_Omega.values, y)
    shots = unpack_shots(ROOT / "data" / f"rydberg{system}_shots.npz")
    return X, Xs, y, dist, shots


def privileged_from_shots(shots, n_shots, seed):
    """Order parameters estimated from n_shots of the stored bitstrings of each point."""
    if n_shots >= shots.shape[1]:
        dens = shots.mean(1)
    else:
        rng = np.random.default_rng(seed)
        pick = np.argsort(rng.random(shots.shape[:2]), axis=1)[:, :n_shots]
        dens = np.take_along_axis(shots, pick[:, :, None], axis=1).mean(1)
    z2, z3 = order_parameters(dens)
    return np.column_stack([z2, z3])


def folds(y):
    k = int(min(5, np.bincount(y, minlength=3).min()))
    return list(StratifiedKFold(k, shuffle=True, random_state=0).split(np.zeros(len(y)), y))


def cv_accuracy(score, y, splits):
    accs = []
    for a, b in splits:
        try:
            accs.append(float((score(a, b).argmax(1) == y[b]).mean()))
        except Exception:  # a QP that does not solve counts as a miss
            accs.append(0.0)
    return float(np.mean(accs))


def best(grid, score_of):
    vals = [score_of(p) for p in grid]
    return grid[int(np.argmax(vals))], float(np.max(vals))


def training_set(y, dist, system, regime, n, split):
    rng = np.random.default_rng([SEED, system, REGIME_ID[regime], n, split])
    return draw_training_set(y, dist, n, regime, rng)


def one_split(X, Xpriv, y, dist, system, regime, n, split, fixed=None):
    tr = training_set(y, dist, system, regime, n, split)
    te = np.setdiff1d(np.arange(len(y)), tr)
    Xtr, Xstr, ytr = X[tr], Xpriv[tr], y[tr]
    if fixed is None:  # tune inside the training set
        sp_ = folds(ytr)
        (C, g), _ = best(SET_SVM, lambda p: cv_accuracy(lambda a, b: svm_ovr_scores(Xtr[a], ytr[a], Xtr[b], *p), ytr, sp_))
        (Cs, gs), _ = best(SET_STAR, lambda p: cv_accuracy(
            lambda a, b: svmplus_ovr_scores(Xtr[a], Xstr[a], ytr[a], Xtr[b], C, g, *p), ytr, sp_))
        svm_p, svmp_p = (C, g), (C, g, Cs, gs)
    else:
        svm_p, svmp_p = fixed["svm"], fixed["svmplus"]
    acc_svm = float((svm_ovr_scores(Xtr, ytr, X[te], *svm_p).argmax(1) == y[te]).mean())
    try:
        acc_svmp = float((svmplus_ovr_scores(Xtr, Xstr, ytr, X[te], *svmp_p).argmax(1) == y[te]).mean())
    except Exception:
        acc_svmp = np.nan
    return dict(regime=regime, n_train=n, split=split, acc_svm=acc_svm, acc_svmplus=acc_svmp,
                svm_params=str(svm_p), svmplus_params=str(svmp_p))


def tune_once(X, Xs, y, dist, system, regime, jobs, n_tune=40, n_sets=5):
    sets = [training_set(y, dist, system, regime, n_tune, 1000 + k) for k in range(n_sets)]
    data = [(X[t], Xs[t], y[t], folds(y[t])) for t in sets]

    def svm_score(p):
        return np.mean([cv_accuracy(lambda a, b: svm_ovr_scores(Xt[a], yt[a], Xt[b], *p), yt, f) for Xt, _, yt, f in data])

    def svmp_score(p):
        return np.mean([cv_accuracy(lambda a, b: svmplus_ovr_scores(Xt[a], Xst[a], yt[a], Xt[b], *p), yt, f)
                        for Xt, Xst, yt, f in data])

    g1 = [(C, g) for C in PAPER_C for g in PAPER_GAMMA]
    g2 = [(C, g, Cs, gs) for C in PAPER_C for g in PAPER_GAMMA for Cs in PAPER_C_STAR for gs in PAPER_GAMMA_STAR]
    s1 = Parallel(n_jobs=jobs)(delayed(svm_score)(p) for p in g1)
    s2 = Parallel(n_jobs=jobs, batch_size=8)(delayed(svmp_score)(p) for p in g2)
    i1, i2 = int(np.argmax(s1)), int(np.argmax(s2))
    return dict(svm=g1[i1], svm_cv=float(s1[i1]), svmplus=g2[i2], svmplus_cv=float(s2[i2]))


def summarise(df):
    rows = []
    for key, g in df.groupby(["protocol", "privileged", "regime", "n_train"], sort=False):
        n_failed = int(g.acc_svmplus.isna().sum())
        g = g.dropna(subset=["acc_svmplus"])
        d = 100 * (g.acc_svmplus - g.acc_svm).values
        m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        h = stats.t.ppf(0.975, len(d) - 1) * se
        p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        rows.append(dict(zip(["protocol", "privileged", "regime", "n_train"], key), n_splits=len(d),
                         acc_svm=100 * g.acc_svm.mean(), acc_svmplus=100 * g.acc_svmplus.mean(),
                         gain=m, ci_low=m - h, ci_high=m + h, wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                         wilcoxon_p=p, failed_fits=n_failed))
    return pd.DataFrame(rows).round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", type=int, choices=(19, 31), required=True)
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="5 splits, for a smoke test")
    args = ap.parse_args()
    n_splits = 5 if args.quick else args.splits
    X, Xs, y, dist, shots = load(args.system)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    frames, t0 = [], time.time()

    # 1. per-set tuning, exact privileged features
    res = Parallel(n_jobs=args.jobs, batch_size=4)(
        delayed(one_split)(X, Xs, y, dist, args.system, r, n, s) for r in REGIMES for n in SIZES for s in range(n_splits))
    frames.append(pd.DataFrame(res).assign(protocol="per-set", privileged="exact"))
    print(f"per-set done, {time.time() - t0:.0f} s", flush=True)

    # 2. per-set tuning, privileged features from shots, hard boundary
    for m in SHOTS:
        Xm = privileged_from_shots(shots, m, [SEED, args.system, m])
        res = Parallel(n_jobs=args.jobs, batch_size=4)(
            delayed(one_split)(X, Xm, y, dist, args.system, "hard boundary", n, s) for n in SHOT_SIZES for s in range(n_splits))
        frames.append(pd.DataFrame(res).assign(protocol="per-set", privileged=f"{m} shots"))
    print(f"shots done, {time.time() - t0:.0f} s", flush=True)

    # 3. the paper's protocol: tune once per regime, then fixed
    tuned = {}
    for r in REGIMES:
        tuned[r] = tune_once(X, Xs, y, dist, args.system, r, args.jobs)
        print(f"tuned once ({r}): {tuned[r]}, {time.time() - t0:.0f} s", flush=True)
        res = Parallel(n_jobs=args.jobs, batch_size=4)(
            delayed(one_split)(X, Xs, y, dist, args.system, r, n, s, tuned[r]) for n in SIZES for s in range(n_splits))
        frames.append(pd.DataFrame(res).assign(protocol="tuned-once", privileged="exact"))
    (out / f"tuned_once_{args.system}atoms.json").write_text(json.dumps(tuned, indent=2))

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out / f"splits_{args.system}atoms.csv", index=False)
    summ = summarise(df)
    summ.to_csv(out / f"summary_{args.system}atoms.csv", index=False)
    print(summ.to_string(index=False))
    print(f"total {time.time() - t0:.0f} s; SVM+ fits that failed: {int(df.acc_svmplus.isna().sum())}")


if __name__ == "__main__":
    main()
