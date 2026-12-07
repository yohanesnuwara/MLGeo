"""Summary figure: edited vs unedited on every held-out test, as % change in RMSE and MAE.

    python make_summary_figure.py   ->  figures/fig5_summary.png

Reads the logs only (no model runs):
  log/test_mlp7.jsonl      MLP caliper cut, blind well F-5, mean of 5 seeds (pre-chosen edit B1b)
  log/test_tabpfn7.jsonl   TabPFN, single edit chosen on design folds, blind well F-5, mean of 2 seeds
  log/nested.jsonl         TabPFN editing procedure, nested leave-one-family-out (seed 0)
  log/final19_test.jsonl   TabPFN editing procedure, fresh wells 15/9-19 (mean of 2 seeds)
Negative = the edited model has lower error.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
LOG = ROOT / "log"


def jl(name):
    return [json.loads(l) for l in (LOG / name).read_text().splitlines() if l.strip()]


rows = []  # (group, label, primary, rmse_u, rmse_e, mae_u, mae_e)

m = jl("test_mlp7.jsonl")
rows.append(("MLP, caliper-cut edit", "F-5 blind well (5 seeds)", False,
             np.mean([r["unedited"]["rmse"] for r in m]), np.mean([r["B1b"]["rmse"] for r in m]),
             np.mean([r["unedited"]["mae"] for r in m]), np.mean([r["B1b"]["mae"] for r in m])))

t = pd.DataFrame(jl("test_tabpfn7.jsonl")).groupby("model")[["rmse", "mae"]].mean()
rows.append(("TabPFN, one fixed edit", "F-5 blind well", False,
             t.rmse["unedited"], t.rmse["edited"], t.mae["unedited"], t.mae["edited"]))

summ = [r for r in jl("nested.jsonl") if r["key"] == "summary"][-1]["m"]
for s in summ:
    rows.append(("TabPFN, editing procedure\n(nested CV)", f"{s['test']} held out", False,
                 s["unedited"]["rmse"], s["edited"]["rmse"], s["unedited"]["mae"], s["edited"]["mae"]))

f = pd.DataFrame(jl("final19_test.jsonl")).groupby(["well", "bad_sonic_removed", "model"])[["rmse", "mae"]].mean()
for well, flag, label, primary in [("15_9-19SR", True, "19SR, bad sonic removed", True),
                                   ("15_9-19SR", False, "19SR, all rows", False),
                                   ("15_9-19A", False, "19A", False), ("15_9-19BT2", False, "19BT2", False)]:
    u, e = f.loc[(well, flag, "unedited")], f.loc[(well, flag, "edited")]
    rows.append(("TabPFN, editing procedure\n(fresh wells, never seen)", label, primary, u.rmse, e.rmse, u.mae, e.mae))

BETTER, WORSE = "#257de0", "#ec4647"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": AXIS})

# y positions with a gap between groups
y, ypos, groups, g_prev = 0.0, [], [], None
for r in rows:
    if g_prev is not None and r[0] != g_prev:
        y += 0.9
    if r[0] != g_prev:
        groups.append((r[0], y))
    ypos.append(y)
    g_prev = r[0]
    y += 1
ypos = np.array(ypos)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.4), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, (metric, iu, ie) in zip(axes, [("RMSE", 3, 4), ("MAE", 5, 6)]):
    pct = np.array([100 * (r[ie] - r[iu]) / r[iu] for r in rows])
    ax.barh(ypos, pct, height=0.62, color=[BETTER if p < 0 else WORSE for p in pct], zorder=2)
    lim = max(22, np.abs(pct).max() * 1.35)
    ax.set_xlim(-lim, lim * 0.55)
    for yy, p, r in zip(ypos, pct, rows):
        txt = f"{p:+.1f}%   ({r[iu]:.2f} → {r[ie]:.2f})"
        if p < -12:  # long bar: label inside, white on the fill
            ax.text(p + 0.8, yy, txt, va="center", ha="left", fontsize=7.5, color="#ffffff")
        else:
            ax.text(p + (-0.6 if p < 0 else 0.6), yy, txt, va="center", ha="right" if p < 0 else "left",
                    fontsize=7.5, color=INK)
    ax.axvline(0, color=AXIS, lw=1, zorder=3)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"{metric} change, edited vs unedited", loc="left", fontsize=10.5, weight="bold", color=INK)
    ax.set_xlabel(f"← edited has lower {metric}      % change      edited has higher {metric} →")

axes[0].set_yticks(ypos)
axes[0].set_yticklabels([r[1] for r in rows])
for lab, r in zip(axes[0].get_yticklabels(), rows):
    if r[2]:
        lab.set_fontweight("bold")
axes[0].invert_yaxis()
for name, yy in groups:
    axes[0].annotate(name, xy=(0, yy - 0.75), xycoords=("axes fraction", "data"), xytext=(-150, 0),
                     textcoords="offset points", ha="left", va="center", fontsize=8.5, weight="bold", color=MUTED)
fig.text(0.01, 0.015, "Bold row: the test fixed in advance as pass/fail for the fresh wells (it fails: RMSE +2.3%).  "
         "Blue = edited model better, red = worse.  Values in brackets: unedited → edited, µs/ft.",
         fontsize=7.5, color=MUTED)
fig.subplots_adjust(left=0.2, right=0.985, top=0.93, bottom=0.13)
out = ROOT / "figures" / "fig5_summary.png"
fig.savefig(out, dpi=200)
print(out)
