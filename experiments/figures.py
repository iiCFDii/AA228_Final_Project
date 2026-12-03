"""Paper figures, regenerated from saved runs. Each figure reads only files in runs/.

usage: python experiments/figures.py
Writes PDF and PNG files into figures/.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.calibration import analyze, load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")

# fixed categorical palette, light surface
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.bbox": "tight",
})


def summary(run):
    return list(csv.DictReader(open(os.path.join(ROOT, "runs", run, "summary.csv"))))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200)
    plt.close(fig)
    print("wrote", name)


def win_rates(run, labels, name="win_rates"):
    """One series: crew win rate per detective with its 95% Wilson interval."""
    rows = {r["policy"]: r for r in summary(run)}
    keys = [k for k in labels if k in rows]
    y = np.arange(len(keys))[::-1]
    p = np.array([float(rows[k]["crew_win"]) for k in keys])
    lo = np.array([float(rows[k]["ci_lo"]) for k in keys])
    hi = np.array([float(rows[k]["ci_hi"]) for k in keys])
    fig, ax = plt.subplots(figsize=(3.4, 0.36 * len(keys) + 0.6))   # one paper column
    ax.barh(y, p, height=0.55, color=SERIES[0])
    ax.errorbar(p, y, xerr=[p - lo, hi - p], fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
    for yi, pi, hii in zip(y, p, hi):
        ax.text(hii + 0.015, yi, f"{100 * pi:.1f}%", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [labels[k] for k in keys])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Crew win rate (95% interval)")
    ax.grid(axis="y", visible=False)
    save(fig, name)


def reliability(run, policy, name="reliability"):
    """Predicted probability vs how often that player really was the impostor."""
    a = analyze(load(os.path.join(ROOT, "runs", run)))[policy]
    pm = np.array([t[3] for t in a["table"] if t[2]])
    ym = np.array([t[4] for t in a["table"] if t[2]])
    n = np.array([t[2] for t in a["table"] if t[2]])
    fig, ax = plt.subplots(figsize=(2.8, 2.6))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="perfect calibration")
    ax.plot(pm, ym, color=SERIES[0], lw=2, marker="o", ms=5, label="detective's belief")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted P(player is the impostor)")
    ax.set_ylabel("Observed frequency")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.text(0.98, 0.04, f"Brier {a['brier']:.3f}\nECE {a['ece']:.3f}\n{a['meetings']} meetings",
            ha="right", va="bottom", fontsize=8, color=INK2, transform=ax.transAxes)
    save(fig, name)
    return n


POLICY_ORDER = [("task_runner", "Tasks, always skip"), ("threshold_theta0.6", "Threshold 0.6"),
                ("rollout_vote", "Rollout vote planner"),
                ("pomcp_sims300_pref30_rolloutsurrogate", "POMCP")]


def robustness(runs, name="robustness"):
    """Grouped bars: crew win rate per impostor style, one color per detective (fixed order)."""
    styles = [(label, {r["policy"]: r for r in summary(run)}) for label, run in runs]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    w = 0.8 / len(POLICY_ORDER)
    for i, (key, label) in enumerate(POLICY_ORDER):
        x = np.arange(len(styles)) + (i - (len(POLICY_ORDER) - 1) / 2) * w
        p = np.array([float(s[key]["crew_win"]) for _, s in styles])
        lo = np.array([float(s[key]["ci_lo"]) for _, s in styles])
        hi = np.array([float(s[key]["ci_hi"]) for _, s in styles])
        ax.bar(x, p, width=w * 0.92, color=SERIES[i], label=label)
        ax.errorbar(x, p, yerr=[p - lo, hi - p], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5)
    ax.set_xticks(np.arange(len(styles)), [s for s, _ in styles])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Crew win rate")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    save(fig, name)


def budget(run, name="budget"):
    """POMCP crew win rate against simulations per tick, with the rollout vote planner
    (task runner movement) as a reference band."""
    rows = {r["policy"]: r for r in summary(run)}
    pts = sorted((int(k.split("sims")[1].split("_")[0]), r) for k, r in rows.items() if k.startswith("pomcp"))
    sims = np.array([s for s, _ in pts])
    p = np.array([float(r["crew_win"]) for _, r in pts])
    lo = np.array([float(r["ci_lo"]) for _, r in pts])
    hi = np.array([float(r["ci_hi"]) for _, r in pts])
    ref = rows["rollout_vote"]
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    ax.axhspan(float(ref["ci_lo"]), float(ref["ci_hi"]), color=GRID, lw=0)
    ax.axhline(float(ref["crew_win"]), color=INK2, lw=1, ls="--")
    ax.text(sims[0], float(ref["ci_hi"]) + 0.004, "task runner moves + rollout vote", fontsize=7, color=INK2)
    ax.fill_between(sims, lo, hi, color=SERIES[3], alpha=0.25, lw=0)
    ax.plot(sims, p, color=SERIES[3], lw=2, marker="o", ms=5)
    for s, pi in zip(sims, p):
        ax.text(s * 1.12, pi, f"{100 * pi:.1f}%", ha="left", va="center", fontsize=7, color=INK)
    ax.set_xlim(sims[0] / 1.4, sims[-1] * 2.2)
    ax.set_xscale("log")
    ax.set_xticks(sims, [str(s) for s in sims])
    ax.minorticks_off()
    ax.set_xlabel("POMCP simulations per tick")
    ax.set_ylabel("Crew win rate")
    save(fig, name)


def main():
    labels = {"task_runner": "Tasks, always skip", "counter": "Contradiction counter",
              "belief_skip": "Belief, always skip", "threshold_theta0.6": "Threshold 0.6",
              "rollout_vote": "Rollout vote planner"}
    win_rates("2026-10-22_baselines_and_vote_planner", labels)
    reliability("2026-10-22_baselines_and_vote_planner", "belief_skip")
    robustness([("Base", "2026-10-22_main_comparison"), ("Short\ncooldown", "2026-10-22_style_short_cooldown"),
                ("Framer", "2026-10-22_style_framer"),
                ("Self\nreporter", "2026-10-22_style_self_report")])
    budget("2026-10-22_pomcp_budget")


if __name__ == "__main__":
    main()
