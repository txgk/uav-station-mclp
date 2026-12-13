"""Draw the figure of the paper (fig1_coverage_and_maps.png) and two larger
separate versions (extra_*.png) from results/runs.json.

Usage: python src/figures.py --incidents data/processed/incidents.csv
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D

import config as C
import core

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"

# Colours: categorical slots 1-3 of a palette validated for colour-vision
# deficiency (all pairs); one-hue sequential ramp for density.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
SEQ = LinearSegmentedColormap.from_list("seq", ["#e6f1fe", "#9dc8f7", "#338ced", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 8.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})


def fig_map(d_tr, sites, runs, n=30):
    r = C.radius_km(C.T_MAIN_MIN)
    base = runs[f"mclp_T{C.T_MAIN_MIN}_p{n}"]["cpsat"]["sites"]
    mex = {int(k): v for k, v in runs[f"mexclp_T{C.T_MAIN_MIN}_n{n}"]["alloc"].items()}
    panels = [
        (f"(a) maximal covering, {n} stations", {j: 1 for j in base}),
        (f"(b) maximum expected covering, {len(mex)} stations", mex),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.55), sharex=True, sharey=True)
    x, y = d_tr.x_km.to_numpy(), d_tr.y_km.to_numpy()
    ext = (-36, 29, -24, 37)
    th = np.linspace(0, 2 * np.pi, 120)
    for ax, (title, alloc) in zip(axes, panels):
        hb = ax.hexbin(x, y, gridsize=(52, 29), extent=ext, cmap=SEQ, norm=LogNorm(vmin=1, vmax=600),
                       mincnt=1, linewidths=0)
        for j, k in alloc.items():
            cx, cy = sites[j]
            ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), color=INK2, lw=0.45, alpha=0.9)
            ax.scatter([cx], [cy], s=9 + 16 * (k - 1), color=ORANGE, edgecolor="white", linewidth=0.6, zorder=5)
        ax.set_aspect("equal")
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_title(title, fontsize=8.5, loc="left", pad=3)
        ax.set_xlabel("East, km")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("North, km")
    handles = [Line2D([], [], marker="o", ls="", color=ORANGE, markeredgecolor="white",
                      markersize=np.sqrt(9 + 16 * (k - 1)),
                      label="station, 1 drone" if k == 1 else f"station, {k} drones")
               for k in sorted(set(mex.values()) | {1})]
    handles.append(Line2D([], [], color=INK2, lw=0.6, label=f"radius {r:.1f} km"))
    axes[1].legend(handles=handles, loc="upper right", frameon=False, fontsize=8, handletextpad=0.4,
                   borderaxespad=0.1, handlelength=1.4)
    fig.subplots_adjust(wspace=0.06)
    fig.savefig(FIG / "extra_map.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_coverage(runs):
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    series = [(8, ORANGE, "^"), (5, BLUE, "o"), (3, AQUA, "s")]
    handles = {}
    for t, col, mk in series:
        ps = sorted(v["p"] for k, v in runs.items() if k.startswith(f"mclp_T{t}_p"))
        ys = [100 * runs[f"mclp_T{t}_p{p}"]["cpsat"]["test_cov"] for p in ps]
        handles[t], = ax.plot(ps, ys, color=col, lw=1.8, marker=mk, ms=5.5, markeredgecolor="white",
                              markeredgewidth=1.0, solid_capstyle="round", zorder=3,
                              label=f"T = {t} min, R = {C.radius_km(t):.1f} km")
    rep = runs.get("replay", {})
    ns = sorted({v["n_drones"] for v in rep.values()})
    turn = int(C.T_TURN_S)
    order = [handles[8], handles[5]]
    if ns:
        ye = [100 * rep[f"mclp_n{n}_turn{turn}"]["effective"] for n in ns]
        hb, = ax.plot(ns, ye, color=BLUE, lw=1.5, ls=(0, (4, 3)), marker="o", ms=5.5, markerfacecolor="white",
                      markeredgecolor=BLUE, markeredgewidth=1.3, zorder=3,
                      label="T = 5 min, replay with busy drones")
        order.append(hb)
    order.append(handles[3])
    ax.set_xlim(3, 42); ax.set_ylim(0, 105)
    ax.set_xticks(range(10, 45, 10)); ax.set_yticks(range(0, 101, 25))
    ax.set_xlabel("Number of stations, one drone per station")
    ax.set_ylabel("Test reports reached within T, %")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(handles=order, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9,
              handlelength=2.2, labelspacing=0.8)
    fig.savefig(FIG / "extra_coverage.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_combined(d_tr, sites, runs, n=30):
    """One compact figure for the paper: (a) coverage curves, (b) and (c) station maps."""
    r = C.radius_km(C.T_MAIN_MIN)
    fig = plt.figure(figsize=(6.7, 2.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.30)
    ax = fig.add_subplot(gs[0])
    series = [(8, ORANGE, "^"), (5, BLUE, "o"), (3, AQUA, "s")]
    handles = {}
    for t, col, mk in series:
        ps = sorted(v["p"] for k, v in runs.items() if k.startswith(f"mclp_T{t}_p"))
        ys = [100 * runs[f"mclp_T{t}_p{p}"]["cpsat"]["test_cov"] for p in ps]
        handles[t], = ax.plot(ps, ys, color=col, lw=1.7, marker=mk, ms=4.8, markeredgecolor="white",
                              markeredgewidth=0.9, solid_capstyle="round", zorder=3, label=f"{t} min")
    rep = runs["replay"]
    ns = sorted({v["n_drones"] for v in rep.values()})
    ye = [100 * rep[f"mclp_n{k}_turn{int(C.T_TURN_S)}"]["effective"] for k in ns]
    hb, = ax.plot(ns, ye, color=BLUE, lw=1.4, ls=(0, (4, 3)), marker="o", ms=4.8, markerfacecolor="white",
                  markeredgecolor=BLUE, markeredgewidth=1.2, zorder=3, label="5 min, replay")
    ax.set_xlim(3, 42); ax.set_ylim(0, 105)
    ax.set_xticks(range(10, 45, 10)); ax.set_yticks(range(0, 101, 25))
    ax.set_xlabel("Number of stations"); ax.set_ylabel("Test reports reached, %")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title("(a) arrival limit T", fontsize=8.5, loc="left", pad=3)
    ax.set_box_aspect((37 + 24) / (29 + 36))
    ax.legend(handles=[handles[8], handles[5], hb, handles[3]], loc="lower right", frameon=False, fontsize=7.5,
              handlelength=2.0, labelspacing=0.3, borderaxespad=0.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    base = runs[f"mclp_T{C.T_MAIN_MIN}_p{n}"]["cpsat"]["sites"]
    mex = {int(k): v for k, v in runs[f"mexclp_T{C.T_MAIN_MIN}_n{n}"]["alloc"].items()}
    x, y = d_tr.x_km.to_numpy(), d_tr.y_km.to_numpy()
    ext = (-36, 29, -24, 37)
    th = np.linspace(0, 2 * np.pi, 100)
    first = None
    for col, (title, alloc) in enumerate([("(b) MCLP, 30 stations", {j: 1 for j in base}),
                                          ("(c) MEXCLP, 30 stations", mex)]):
        am = fig.add_subplot(gs[col + 1], sharey=first) if first is not None else fig.add_subplot(gs[col + 1])
        first = first or am
        am.hexbin(x, y, gridsize=(44, 25), extent=ext, cmap=SEQ, norm=LogNorm(vmin=1, vmax=900), mincnt=1, linewidths=0)
        for j, k in alloc.items():
            cx, cy = sites[j]
            am.plot(cx + r * np.cos(th), cy + r * np.sin(th), color=INK2, lw=0.4)
            am.scatter([cx], [cy], s=7 + 12 * (k - 1), color=ORANGE, edgecolor="white", linewidth=0.5, zorder=5)
        am.set_aspect("equal"); am.set_xlim(ext[0], ext[1]); am.set_ylim(ext[2], ext[3])
        am.set_xticks([-20, 0, 20]); am.set_yticks([-20, 0, 20])
        am.set_title(title, fontsize=8.5, loc="left", pad=3)
        am.set_xlabel("East, km")
        if col == 0:
            am.set_ylabel("North, km", labelpad=1)
        else:
            plt.setp(am.get_yticklabels(), visible=False)
        for sp in ("top", "right"):
            am.spines[sp].set_visible(False)
    fig.savefig(FIG / "fig1_coverage_and_maps.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--incidents", required=True)
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    runs = json.loads((ROOT / "results" / "runs.json").read_text())
    df = core.load_incidents(a.incidents)
    tr = df[df.split == "train"]
    sites = core.candidate_sites(tr)
    fig_coverage(runs)
    fig_map(tr[tr.demand == 1], sites, runs)
    fig_combined(tr[tr.demand == 1], sites, runs)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
