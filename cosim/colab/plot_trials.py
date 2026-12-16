"""Plot the 3-trial OOD comm matrix written by aggregate_trials.py.

Usage:
    python cosim/colab/plot_trials.py results/trials.csv --out docs/figures/ood_trials

Writes three PNGs (and PDFs):
    outcomes.png  - success rate and collision rates per condition and robot count
    network.png   - ns-3 n78 link statistics (latency, delivery, throughput, grid use)
    forecast.png  - forecast SSIM for the ego and all-robot (union) lidar maps
Bars are means over trials, whiskers are +-1 sd, dots are the individual trials.
"""
import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CONDS = [("perfect", "Perfect"), ("fixed150", "Fixed 150 ms"), ("ns3_n78", "ns-3 n78")]
# Okabe-Ito: colorblind-safe; perfect is the neutral reference
COLORS = {"perfect": "#5f5f5f", "fixed150": "#E69F00", "ns3_n78": "#0072B2"}
ROBOTS = [3, 5, 10]
INK, INK2, GRID = "#1f1f1f", "#5a5a5a", "#e4e4e4"
DEADLINE_MS = 100


def load(path):
    rows = defaultdict(dict)  # (cond, robots) -> {trial: row}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[(r["condition"], int(r["robots"]))][r["trial"]] = r
    return rows


def val(row, key):
    v = row.get(key, "")
    return float(v) if v not in ("", None) else np.nan


def trials(rows, cond, n, key):
    d = rows.get((cond, n), {})
    return np.array([val(d[t], key) for t in sorted(d) if t.isdigit()])


def style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b0b0b0")
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def grouped(ax, rows, key, conds=CONDS, scale=1.0, fmt="{:.2f}", label_vals=True):
    x = np.arange(len(ROBOTS))
    w = 0.8 / len(conds)
    rng = np.random.default_rng(0)
    for i, (c, name) in enumerate(conds):
        means, sds = [], []
        for j, n in enumerate(ROBOTS):
            t = trials(rows, c, n, key) * scale
            t = t[~np.isnan(t)]
            m = t.mean() if len(t) else np.nan
            s = t.std(ddof=1) if len(t) > 1 else 0.0
            means.append(m)
            sds.append(s)
            xi = x[j] + (i - (len(conds) - 1) / 2) * w
            if len(t):
                ax.scatter(xi + rng.uniform(-w * 0.15, w * 0.15, len(t)), t, s=9,
                           color="white", edgecolor=INK, lw=0.6, zorder=4)
            if label_vals and not np.isnan(m):
                top = max(m + s, np.nanmax(t))
                ax.annotate(fmt.format(m), (xi, top), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=7, color=INK2)
        xs = x + (i - (len(conds) - 1) / 2) * w
        ax.bar(xs, means, w * 0.92, color=COLORS[c], label=name, zorder=2)
        ax.errorbar(xs, means, yerr=sds, fmt="none", ecolor=INK, elinewidth=1,
                    capsize=2.5, zorder=3)
    ax.set_xticks(x, [f"{n} robots" for n in ROBOTS])


def fig_outcomes(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    grouped(axes[0], rows, "sr")
    style(axes[0], "Success rate", "fraction of episodes")
    axes[0].set_ylim(0, 1)
    grouped(axes[1], rows, "cr_human", fmt="{:.3f}")
    style(axes[1], "Human collision rate", "fraction of episodes")
    grouped(axes[2], rows, "cr_robot", fmt="{:.3f}")
    style(axes[2], "Robot-robot collision rate", "fraction of episodes")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.02, "OOD pooled, 8 episodes per environment, feature deadline "
             f"{DEADLINE_MS} ms. Bars: mean of 3 trials; whiskers: ±1 sd; dots: trials.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, "outcomes")


def line(ax, rows, key, color, label, scale=1.0, marker="o", ls="-"):
    m, s = [], []
    for n in ROBOTS:
        t = trials(rows, "ns3_n78", n, key) * scale
        t = t[~np.isnan(t)]
        m.append(t.mean() if len(t) else np.nan)
        s.append(t.std(ddof=1) if len(t) > 1 else 0.0)
    ax.errorbar(ROBOTS, m, yerr=s, color=color, marker=marker, ms=6, lw=2, ls=ls,
                capsize=2.5, label=label, mec="white", mew=1, zorder=3)
    return m


def fig_network(rows, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    ax = axes[0, 0]
    p50 = line(ax, rows, "lat_p50_ms", "#0072B2", "p50")
    p99 = line(ax, rows, "lat_p99_ms", "#56B4E9", "p99", ls="--", marker="s")
    ax.axhline(DEADLINE_MS, color="#D55E00", lw=1.2, ls=":")
    ax.text(10, DEADLINE_MS * 1.08, f"{DEADLINE_MS} ms deadline", fontsize=8,
            color="#D55E00", va="bottom", ha="right")
    ax.set_yscale("log")
    style(ax, "End-to-end feature latency", "ms (log)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[0, 1]
    line(ax, rows, "delivery_ratio", "#0072B2", "delivered by step end", scale=100)
    line(ax, rows, "within_100ms", "#56B4E9", f"within {DEADLINE_MS} ms",
         scale=100, ls="--", marker="s")
    style(ax, "Features delivered", "% of features sent")
    ax.set_ylim(-3, 105)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 2]
    line(ax, rows, "offered_rx_mbps", "#5f5f5f", "offered", ls="--", marker="s")
    line(ax, rows, "goodput_rx_mbps", "#0072B2", "delivered")
    ax.set_yscale("log")
    style(ax, "Feature traffic received by robots", "Mbit/s (log)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    line(ax, rows, "tput_ul_cell_mbps", "#009E73", "uplink")
    line(ax, rows, "tput_dl_cell_mbps", "#CC79A7", "downlink", ls="--", marker="s")
    style(ax, "Cell throughput", "Mbit/s")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    line(ax, rows, "prb_ul", "#009E73", "uplink", scale=100)
    line(ax, rows, "prb_dl", "#CC79A7", "downlink", scale=100, ls="--", marker="s")
    style(ax, "Resource grid in use", "% of PRBs")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 2]
    line(ax, rows, "ul_lost", "#009E73", "uplink bytes lost", scale=100)
    style(ax, "Uplink bytes lost (RLC buffer cap)", "% of bytes sent")
    ax.set_ylim(0, None)

    for a in axes.flat:
        a.set_xticks(ROBOTS, [str(n) for n in ROBOTS])
        a.set_xlabel("robots", color=INK2, fontsize=9)
    fig.text(0.01, -0.01, "ns-3 5G-LENA n78 with Sionna RT. Mean ± sd over trials; "
             "radio and throughput statistics come from trials 2 and 3 only. "
             "BLER 0 and MCS 28 at every robot count.", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, out, "network")


def fig_forecast(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    grouped(axes[0], rows, "ssim_1_lidar_ego")
    style(axes[0], "Forecast SSIM, own lidar map (1 step)", "SSIM")
    grouped(axes[1], rows, "ssim_1_lidar_union")
    style(axes[1], "Forecast SSIM, all-robot lidar map (1 step)")
    axes[0].set_ylim(0, 0.85)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out, "forecast")


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=180, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = load(a.csv)
    fig_outcomes(rows, a.out)
    fig_network(rows, a.out)
    fig_forecast(rows, a.out)


if __name__ == "__main__":
    main()
