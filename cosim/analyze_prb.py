#!/usr/bin/env python
"""PRB occupancy per robot over time, from the logs of `--comm_model ns3 --comm_prb_log`.

    python cosim/analyze_prb.py <comm_log_dir>/eval [--out results/prb_iid] [--zoom_step 10]

Input (per ns-3 process = evaluation thread r, written by cosim/ns3/coopuq-nr-cosim.cc --prbLog):
    prb_rank<r>_tb.csv     (or .csv.gz) one row per received transport block that carried data: robot, DL/UL, BWP,
                           RBs and OFDM symbols, TB size, MCS, HARQ redundancy version
    prb_rank<r>_slot.csv   one row per gNB slot with data allocations: used RB x symbols, grid size
    prb_rank<r>_meta.json  grid of every BWP (RBs, symbols per slot, TDD pattern), numerology, t0

Occupancy is in RB x symbol units (one RB for one OFDM symbol). For a Unity step k (0.2 s) and a
direction, it is the robot's RB x symbols divided by the grid of the BWP that carries that direction
over the step: n_rb x 14 symbols x the slots of the step whose TDD pattern allows the direction (DL or F
for DL, UL or F for UL; FDD: every slot of the DL resp. UL BWP). Control symbols are part of the grid, so
100% is not reachable.

Two measures, kept apart:
    data       transport blocks that carried data, attributed to robots (from _tb.csv)
    scheduled  everything the gNB allocated (from _slot.csv), not attributed to robots. With RLC AM it
               is higher than `data`: NrRlcAm reports PDUs sent but not yet acknowledged as retransmission
               backlog, so the scheduler grants DL TBs that end up empty.

Output: <out>_per_step.csv (rank, step, robot, direction: RB x symbols, occupancy, bytes, TBs, HARQ
retransmissions), <out>_scheduled_per_step.csv, <out>_per_step.png (occupancy over the whole run),
<out>_zoom_step<k>.png (one step at slot resolution), and a text summary on stdout.
"""
import argparse
import csv
import glob
import gzip
import os
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

STEP_NS = 200_000_000
SYM = 14
ROBOT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # categorical slots, fixed order
INK, INK2, GRID, SCHED = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
OTHER = "#c9c9c9"   # robots beyond the categorical slots, folded into one band


def robot_groups(n_ue):
    """(label, colour, robots) per plotted band: one per robot up to len(ROBOT_COLORS), otherwise
    the first len(ROBOT_COLORS) - 1 robots and one band for the rest."""
    if n_ue <= len(ROBOT_COLORS):
        return [(f"Robot {u}", ROBOT_COLORS[u], [u]) for u in range(n_ue)]
    k = len(ROBOT_COLORS) - 1
    return [(f"Robot {u}", ROBOT_COLORS[u], [u]) for u in range(k)] + \
        [(f"Robots {k}-{n_ue - 1}", OTHER, list(range(k, n_ue)))]


def read_csv(path):
    """path or path.gz (run_eval.sh compresses the raw logs)"""
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        return list(csv.DictReader(f))


def capable(pattern, direction):
    """Fraction of the slots of a TDD pattern that can carry `direction`."""
    slots = [s for s in pattern.split("|") if s]
    ok = {"DL": ("DL", "F", "S"), "UL": ("UL", "F", "S")}[direction]
    return sum(s in ok for s in slots) / len(slots)


def bwp_of(meta, direction):
    """BWP that carries a direction: FDD: 0 = DL, 1 = UL; TDD: the only one."""
    if meta["duplex"] == "FDD":
        return meta["bwps"][0 if direction == "DL" else 1]
    return meta["bwps"][0]


def load_rank(base):
    meta = json.load(open(f"{base}_meta.json"))
    tb = read_csv(f"{base}_tb.csv")
    slot = read_csv(f"{base}_slot.csv")
    return meta, tb, slot


def per_step(meta, tb, slot):
    t0, slot_ns = meta["t0_ns"], meta["slot_ns"]
    slots_per_step = STEP_NS // slot_ns
    grid = {}
    for d in ("DL", "UL"):
        b = bwp_of(meta, d)
        grid[d] = b["n_rb"] * b["sym_per_slot"] * slots_per_step * capable(b["pattern"], d)
    data = defaultdict(lambda: np.zeros(5))       # (k, ue, dir) -> rb_sym, bytes, tbs, retx, corrupt
    for r in tb:
        t = int(r["t_ns"])
        if t < t0:
            continue                               # attach phase before Unity step 0
        k = (t - t0) // STEP_NS
        data[(k, int(r["ue"]), r["dir"])] += [int(r["n_rb"]) * int(r["num_sym"]), int(r["tb_bytes"]), 1,
                                              int(r["rv"]) > 0, int(r["corrupt"])]
    sched = defaultdict(float)                     # (k, bwp) -> rb_sym
    for r in slot:
        t = int(r["t_ns"])
        if t >= t0:
            sched[((t - t0) // STEP_NS, int(r["bwp"]))] += int(r["used_rb_sym"])
    return grid, data, sched


def zoom_rows(meta, tb, k):
    """Per slot of step k: RB x symbols per (robot, direction)."""
    t0, slot_ns = meta["t0_ns"], meta["slot_ns"]
    lo, hi = t0 + k * STEP_NS, t0 + (k + 1) * STEP_NS
    rows = defaultdict(float)
    for r in tb:
        t = int(r["t_ns"])
        if lo <= t < hi:
            rows[((t - lo) // slot_ns, int(r["ue"]), r["dir"])] += int(r["n_rb"]) * int(r["num_sym"])
    return rows


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_per_step(out, ranks, n_ue, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(ranks), figsize=(max(4.2 * len(ranks) + 0.8, 8.5), 5.6), sharex=True, sharey=True,
                             squeeze=False)
    for c, (rank, (meta, grid, data, sched, n_steps)) in enumerate(ranks.items()):
        ks = np.arange(n_steps)
        for row, d in enumerate(("UL", "DL")):
            ax = axes[row, c]
            style(ax)
            groups = robot_groups(n_ue)
            occ = np.array([[sum(data.get((k, u, d), np.zeros(5))[0] for u in us) / grid[d] for k in ks]
                            for _, _, us in groups])
            ax.stackplot(ks, occ * 100, colors=[g[1] for g in groups], edgecolor="white", linewidth=0.4,
                         labels=[g[0] for g in groups])
            b = bwp_of(meta, d)["bwp"]
            s = np.array([sched.get((k, b), 0.0) for k in ks]) / grid[d] * 100
            if meta["duplex"] == "TDD":
                s = None                            # one BWP for both directions: not separable per direction
            if s is not None:
                ax.plot(ks, s, color=SCHED, lw=1.2, label="Scheduled, incl. empty TBs")
            ax.set_ylim(0, 100)
            if c == 0:
                ax.set_ylabel(f"{d} grid used (%)", color=INK2, fontsize=9)
            if row == 0:
                ax.set_title(f"Thread {rank}", color=INK, fontsize=10, loc="left")
            if row == 1:
                ax.set_xlabel("Unity step (0.2 s)", color=INK2, fontsize=9)
    h, lab = axes[0, 0].get_legend_handles_labels()
    for ax in axes.ravel():
        hh, ll = ax.get_legend_handles_labels()
        for x, y in zip(hh, ll):
            if y not in lab:
                h.append(x); lab.append(y)
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.subplots_adjust(left=0.8 / fig.get_figwidth(), right=0.99, top=0.88, bottom=0.17, wspace=0.06, hspace=0.12)
    fig.savefig(f"{out}_per_step.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_zoom(out, meta, rows, k, n_ue, rank, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    slot_ns = meta["slot_ns"]
    n_slots = STEP_NS // slot_ns
    x = np.arange(n_slots) * slot_ns / 1e6
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True)
    for ax, d in zip(axes, ("UL", "DL")):
        style(ax)
        b = bwp_of(meta, d)
        cap = b["n_rb"] * b["sym_per_slot"]
        bottom = np.zeros(n_slots)
        for label, color, us in robot_groups(n_ue):
            v = np.array([sum(rows.get((s, u, d), 0.0) for u in us) for s in range(n_slots)]) / cap * 100
            ax.bar(x, v, width=slot_ns / 1e6 * 0.85, bottom=bottom, color=color, label=label,
                   align="edge", linewidth=0)
            bottom += v
        ax.set_ylim(0, 100)
        ax.set_ylabel(f"{d} slot used (%)", color=INK2, fontsize=9)
    axes[1].set_xlabel(f"Time within step {k} (ms after the messages are sent)", color=INK2, fontsize=9)
    axes[0].legend(loc="upper right", frameon=False, fontsize=9, ncol=len(robot_groups(n_ue)))
    fig.suptitle(f"{title}; thread {rank}, step {k}, per slot ({slot_ns / 1e3:g} us)", x=0.01, ha="left",
                 color=INK, fontsize=11)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.12, hspace=0.1)
    fig.savefig(f"{out}_zoom_step{k}.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log_dir", help="directory with prb_rank<r>_{tb,slot}.csv and _meta.json")
    ap.add_argument("--out", default=None, help="output prefix (default <log_dir>/prb)")
    ap.add_argument("--zoom_step", type=int, default=10, help="step drawn at slot resolution")
    ap.add_argument("--title", default=None)
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args()
    out = args.out or str(Path(args.log_dir) / "prb")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    bases = sorted(glob.glob(str(Path(args.log_dir) / "prb_rank*_meta.json")))
    if not bases:
        raise SystemExit(f"no prb_rank*_meta.json in {args.log_dir}")

    ranks = {}
    with open(f"{out}_per_step.csv", "w", newline="") as f1, open(f"{out}_scheduled_per_step.csv", "w", newline="") as f2:
        w1, w2 = csv.writer(f1), csv.writer(f2)
        w1.writerow(["rank", "step", "robot", "dir", "rb_sym", "occupancy", "tb_bytes", "n_tb", "n_retx", "n_corrupt"])
        w2.writerow(["rank", "step", "bwp", "rb_sym", "occupancy_of_bwp_grid"])
        for mb in bases:
            base = mb[: -len("_meta.json")]
            rank = int(re.search(r"prb_rank(\d+)$", base).group(1))
            meta, tb, slot = load_rank(base)
            grid, data, sched = per_step(meta, tb, slot)
            n_ue = meta["num_ues"]
            n_steps = 1 + max([k for k, _, _ in data] + [k for k, _ in sched] + [0])
            for k in range(n_steps):
                for u in range(n_ue):
                    for d in ("UL", "DL"):
                        v = data.get((k, u, d), np.zeros(5))
                        w1.writerow([rank, k, u, d, int(v[0]), f"{v[0] / grid[d]:.5f}", int(v[1]), int(v[2]),
                                     int(v[3]), int(v[4])])
                for b in meta["bwps"]:
                    full = b["n_rb"] * b["sym_per_slot"] * (STEP_NS // meta["slot_ns"])
                    v = sched.get((k, b["bwp"]), 0.0)
                    w2.writerow([rank, k, b["bwp"], int(v), f"{v / full:.5f}"])
            ranks[rank] = (meta, grid, data, sched, n_steps)
            ranks[rank] += (tb,)

    meta0 = ranks[min(ranks)][0]
    n_ue = meta0["num_ues"]
    pat = meta0["bwps"][0]["pattern"] if meta0["duplex"] == "TDD" else "DL + UL BWP"
    desc = (f"{meta0['frequency'] / 1e9:g} GHz {meta0['duplex']}, mu={meta0['numerology']}, "
            f"{meta0['bwps'][0]['n_rb']} RB per BWP, {pat}")
    title = args.title or f"PRB occupancy per robot: {desc}"
    print(f"PRB occupancy, {desc}; " + ", ".join(f"BWP{b['bwp']} {b['n_rb']} RB {b['pattern']}" for b in meta0["bwps"]))
    print(f"{'thread':>6s} {'robot':>5s} {'UL occ':>7s} {'DL occ':>7s} {'UL share':>8s} {'DL share':>8s} "
          f"{'UL MB':>7s} {'DL MB':>7s} {'UL retx':>7s} {'DL retx':>7s}")
    for rank, (meta, grid, data, sched, n_steps, tb) in ranks.items():
        tot = {d: sum(v[0] for (k, u, dd), v in data.items() if dd == d) for d in ("UL", "DL")}
        for u in range(n_ue):
            s = {d: np.sum([v for (k, uu, dd), v in data.items() if uu == u and dd == d], axis=0)
                 if any(uu == u and dd == d for (k, uu, dd) in data) else np.zeros(5) for d in ("UL", "DL")}
            print(f"{rank:6d} {u:5d} {s['UL'][0] / grid['UL'] / n_steps:7.1%} {s['DL'][0] / grid['DL'] / n_steps:7.1%} "
                  f"{s['UL'][0] / max(tot['UL'], 1):8.1%} {s['DL'][0] / max(tot['DL'], 1):8.1%} "
                  f"{s['UL'][1] / 1e6:7.1f} {s['DL'][1] / 1e6:7.1f} {int(s['UL'][3]):7d} {int(s['DL'][3]):7d}")
        for b in meta["bwps"]:
            full = b["n_rb"] * b["sym_per_slot"] * (STEP_NS // meta["slot_ns"]) * n_steps
            used_data = sum(v[0] for (k, u, d), v in data.items() if bwp_of(meta, d)["bwp"] == b["bwp"])
            print(f"{rank:6d}   BWP{b['bwp']}: data {used_data / full:6.1%} of the grid, scheduled "
                  f"{sum(v for (k, bb), v in sched.items() if bb == b['bwp']) / full:6.1%} (over {n_steps} steps)")
    print(f"tables: {out}_per_step.csv, {out}_scheduled_per_step.csv")
    if args.no_plots:
        return
    plot_per_step(out, {r: v[:5] for r, v in ranks.items()}, n_ue, title)
    r0 = min(ranks)
    k = min(args.zoom_step, ranks[r0][4] - 1)
    plot_zoom(out, ranks[r0][0], zoom_rows(ranks[r0][0], ranks[r0][5], k), k, n_ue, r0, desc)
    print(f"figures: {out}_per_step.png, {out}_zoom_step{k}.png")


if __name__ == "__main__":
    main()
