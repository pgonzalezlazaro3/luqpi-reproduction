"""Figures from the result tables:  python scripts/make_figures.py

Writes figures/reproduction_31atoms.png and figures/reproduction_19atoms.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PHASE_COLORS = {"disordered": "#BBBBBB", "Z2": "#0072B2", "Z3": "#E69F00"}
PHASE_TEXT = {"disordered": "#333333", "Z2": "#0072B2", "Z3": "#9A5B00"}
PHASE_NAMES = {"disordered": "disordered", "Z2": r"$\mathbb{Z}_2$", "Z3": r"$\mathbb{Z}_3$"}
REGIME_COLORS = {"hard boundary": "#08306B", "light boundary": "#4292C6", "uniform": "#969696"}
SHOT_COLORS = {"exact": "#08306B", "1000 shots": "#2171B5", "100 shots": "#6BAED6", "10 shots": "#BDD7EE"}
OFFSET = {"exact": -0.045, "1000 shots": -0.015, "100 shots": 0.015, "10 shots": 0.045}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def log_x(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()


def figure(system):
    d = pd.read_csv(ROOT / "data" / f"rydberg{system}_dataset.csv")
    s = pd.read_csv(ROOT / "results" / f"summary_{system}atoms.csv")
    fig = plt.figure(figsize=(7.2, 2.6))
    axs = fig.subplots(1, 3, gridspec_kw=dict(width_ratios=[1, 1.15, 0.85], wspace=0.5))

    # (a) phase map, labelled in place
    ax = axs[0]
    for ph, c in PHASE_COLORS.items():
        m = d.phase == ph
        ax.scatter(d.R0_a[m], d.Delta_Omega[m], s=4, c=c, marker="s", lw=0)
        ax.text(np.median(d.R0_a[m]), np.median(d.Delta_Omega[m]), PHASE_NAMES[ph], ha="center", va="center",
                fontsize=8, color=PHASE_TEXT[ph], bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set(xlabel=r"Blockade radius $R_0/a$", ylabel=r"Detuning $\Delta/\Omega$", title=f"Phases, {system} atoms")
    ax.margins(0.03)

    # (b) gain by sampling regime, hyperparameters tuned on each training set
    ax = axs[1]
    per = s[(s.protocol == "per-set") & (s.privileged == "exact")]
    for reg, c in REGIME_COLORS.items():
        g = per[per.regime == reg]
        ax.fill_between(g.n_train, g.ci_low, g.ci_high, color=c, alpha=0.15, lw=0)
        ax.plot(g.n_train, g.gain, "-o", color=c, ms=3, lw=1.5 if reg == "hard boundary" else 1.0, label=reg)
    once = s[(s.protocol == "tuned-once") & (s.regime == "hard boundary")]
    ax.plot(once.n_train, once.gain, color="#08306B", lw=1.0, dashes=(3, 2), label="hard, tuned once")
    ax.axhline(0, color="black", lw=0.6)
    log_x(ax, [15, 20, 30, 50, 100])
    ax.set(xlabel="Training points", ylabel="Gain of SVM+ (accuracy points)", title="Gain by sampling regime")
    ax.legend(loc="upper right", handlelength=1.6)

    # (c) hard boundary, privileged features estimated from measured bitstrings
    ax = axs[2]
    hb = s[(s.protocol == "per-set") & (s.regime == "hard boundary") & (s.n_train <= 40)]
    for src, c in SHOT_COLORS.items():
        g = hb[hb.privileged == src]
        ax.errorbar(g.n_train * np.exp(OFFSET[src]), g.gain, yerr=[g.gain - g.ci_low, g.ci_high - g.gain], fmt="o",
                    color=c, ms=3.5, lw=0.9, capsize=0, label=src, mec="#08306B" if src == "10 shots" else c, mew=0.5)
    ax.axhline(0, color="black", lw=0.6)
    log_x(ax, [15, 20, 30, 40])
    ax.set_xlim(13, 46)
    ax.set(xlabel="Training points", title="Hard boundary, noisy x*")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="privileged\nfeatures from", title_fontsize=8,
              alignment="left", handletextpad=0.2)
    lo = min(axs[1].get_ylim()[0], ax.get_ylim()[0])
    top = max(s.ci_high[(s.protocol == "per-set")].max(), once.gain.max())
    hi = top + 0.55 * (top - lo)  # head room for the legend
    axs[1].set_ylim(lo, hi)
    ax.set_ylim(lo, hi)
    for a, letter in zip(axs, "abc"):
        a.text(-0.32 if letter == "b" else -0.2, 1.06, letter, transform=a.transAxes, fontweight="bold", fontsize=10)
    return fig


def main():
    (ROOT / "figures").mkdir(exist_ok=True)
    for system in (31, 19):
        fig = figure(system)
        fig.savefig(ROOT / "figures" / f"reproduction_{system}atoms.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
