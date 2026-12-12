#!/usr/bin/env python
"""Pool the chunked evaluations of cosim/colab/run_queue.sh into one table per condition.

    python cosim/colab/aggregate.py <results_root> [--out <results_root>/summary]

<results_root>/<condition>/ holds, per chunk <exp> = <condition>_iid_L<k>c<c>:
    evaluating_<exp>_seed_<s>.txt                       navigation episodes (eval_unity.py)
    comm_L<k>c<c>/comm_summary_eval.json, comm_trace_eval.npz   fusion ages, message latencies
    prb_<exp>_per_step.csv, prb_<exp>_scheduled_per_step.csv   PRB occupancy (ns3 conditions)

Navigation rates are pooled over all robot episodes of all chunks (as summarize_eval.py pools
threads); NT and PL are averaged weighted by episodes. Latency percentiles are over all messages of all
chunks (lost messages count as infinite). PRB occupancy is the mean over all steps of all chunks.
Writes <out>.md, <out>_navigation.csv, <out>_prb.csv and <out>_prb.png.
"""
import argparse
import csv
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from onpolicy.scripts.eval.summarize_eval import read_counts, read_metric  # noqa: E402

ORDER = ["perfect", "fixed100", "ns3_n78", "ns3_mmw_tdd", "ns3_mmw_fdd"]
LABEL = {"perfect": "Perfect", "fixed100": "Fixed 100 ms", "ns3_n78": "ns-3 n78 (3.5 GHz TDD)",
         "ns3_mmw_tdd": "ns-3 mmWave TDD (35 GHz DDSUU)", "ns3_mmw_fdd": "ns-3 mmWave FDD (35 GHz)"}
EVENTS = ["success", "obstacle_collision", "npc_collision", "robot_collision", "timeout"]
ROBOT_COLORS = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def navigation(cdir):
    tot, nt, pl, chunks = defaultdict(float), [], [], 0
    for f in sorted(glob.glob(str(cdir / "evaluating_*_seed_*.txt"))):
        text = Path(f).read_text()
        if "ANT" not in text:
            continue
        text = text[text.rindex("total_num_steps"):]
        n = read_counts(text, "end counts").sum()
        tot["n"] += n
        for e in EVENTS:
            tot[e] += read_counts(text, e + "_count").sum()
        nt.append((read_metric(text, "ANT"), n))
        pl.append((read_metric(text, "PL"), n))
        chunks += 1
    if not chunks:
        return None
    n = tot["n"]
    sr = tot["success"] / n
    w = lambda xs: sum(v * k for v, k in xs if np.isfinite(v)) / max(sum(k for v, k in xs if np.isfinite(v)), 1)
    return dict(chunks=chunks, episodes=int(n), sr=sr, sr_se=np.sqrt(sr * (1 - sr) / n),
                cr_obstacle=tot["obstacle_collision"] / n, cr_human=tot["npc_collision"] / n,
                cr_robot=tot["robot_collision"] / n, timeout=tot["timeout"] / n, nt_s=w(nt), pl_m=w(pl))


def comm(cdir):
    lat, steps, fresh, stale, dropped, links = [], 0, 0.0, 0.0, 0.0, 0.0
    for f in sorted(glob.glob(str(cdir / "comm_*" / "comm_summary_eval.json"))):
        s = json.load(open(f))
        k = s["steps"]
        steps += k
        fresh += s["fresh_frac"] * k
        stale += s["stale_frac"] * k
        dropped += s["dropped_frac"] * k
        tr = Path(f).with_name("comm_trace_eval.npz")
        if tr.exists():
            lat.append(np.load(tr)["latency_s"])
    if not steps:
        return None
    out = dict(steps=steps, fresh=fresh / steps, stale=stale / steps, dropped=dropped / steps)
    if lat:
        x = np.concatenate(lat) * 1e3
        fin = x[np.isfinite(x)]
        out.update(msgs=int(x.size), lost=float(np.mean(~np.isfinite(x))),
                   **{f"lat_p{p}_ms": float(np.percentile(fin, p)) for p in (50, 90, 99)}, lat_max_ms=float(fin.max()))
    return out


def prb(cdir):
    """mean occupancy per (layout, robot, dir) over all steps, and scheduled per (layout, bwp)"""
    occ = defaultdict(list)
    sched = defaultdict(list)
    for f in sorted(glob.glob(str(cdir / "prb_*_per_step.csv"))):
        if f.endswith("_scheduled_per_step.csv"):
            continue
        layout = int(re.search(r"_L(\d)c\d_per_step", f).group(1))
        for r in csv.DictReader(open(f)):
            occ[(layout, int(r["robot"]), r["dir"])].append(float(r["occupancy"]))
        for r in csv.DictReader(open(f.replace("_per_step.csv", "_scheduled_per_step.csv"))):
            sched[(layout, int(r["bwp"]))].append(float(r["occupancy_of_bwp_grid"]))
    return occ, sched


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    out = args.out or str(root / "summary")
    conds = [c for c in ORDER if (root / c).is_dir()] + sorted(
        p.name for p in root.iterdir() if p.is_dir() and p.name not in ORDER and glob.glob(str(p / "evaluating_*")))

    md = ["# CoopUQ evaluation under communication conditions (iid, chunked)", ""]
    md += ["| condition | chunks | robot episodes | SR | CR obstacle | CR human | CR robot | timeout | NT (s) | PL (m) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    nav_rows = []
    for c in conds:
        r = navigation(root / c)
        if r is None:
            md.append(f"| {LABEL.get(c, c)} | 0 | – | | | | | | | |")
            continue
        nav_rows.append({"condition": c, **r})
        md.append(f"| {LABEL.get(c, c)} | {r['chunks']} | {r['episodes']} | {r['sr']:.3f} ± {r['sr_se']:.3f} | "
                  f"{r['cr_obstacle']:.3f} | {r['cr_human']:.3f} | {r['cr_robot']:.3f} | {r['timeout']:.3f} | "
                  f"{r['nt_s']:.2f} | {r['pl_m']:.2f} |")
    if nav_rows:
        with open(f"{out}_navigation.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(nav_rows[0]))
            w.writeheader()
            w.writerows(nav_rows)

    md += ["", "## Feature exchange (fusion deadline 100 ms, max age 2 steps)", "",
           "| condition | steps | fresh | stale | dropped | messages | lost | latency p50 / p90 / p99 / max (ms) |",
           "|---|---|---|---|---|---|---|---|"]
    for c in conds:
        r = comm(root / c)
        if r is None:
            continue
        lat = (f"{r['lat_p50_ms']:.1f} / {r['lat_p90_ms']:.1f} / {r['lat_p99_ms']:.1f} / {r['lat_max_ms']:.1f}"
               if "lat_p50_ms" in r else "–")
        md.append(f"| {LABEL.get(c, c)} | {r['steps']} | {r['fresh']:.3f} | {r['stale']:.3f} | {r['dropped']:.3f} | "
                  f"{r.get('msgs', '–')} | {r.get('lost', 0):.4f} | {lat} |")

    md += ["", "## PRB occupancy per robot (data-carrying TBs, share of the direction's grid, mean over steps)", "",
           "| condition | layout | robot | UL | DL |", "|---|---|---|---|---|"]
    prb_rows, fig_data = [], {}
    for c in conds:
        occ, sched = prb(root / c)
        if not occ:
            continue
        fig_data[c] = occ
        for layout in sorted({k[0] for k in occ}):
            for u in sorted({k[1] for k in occ if k[0] == layout}):
                ul, dl = np.mean(occ[(layout, u, "UL")]), np.mean(occ[(layout, u, "DL")])
                prb_rows.append(dict(condition=c, layout=layout, robot=u, ul_occupancy=ul, dl_occupancy=dl,
                                     steps=len(occ[(layout, u, "UL")])))
                md.append(f"| {LABEL.get(c, c)} | iid_{layout} | {u} | {ul:.1%} | {dl:.1%} |")
            s = ", ".join(f"BWP{b} {np.mean(v):.1%}" for (l, b), v in sorted(sched.items()) if l == layout)
            md.append(f"| | iid_{layout} | all scheduled (incl. empty TBs) | {s} | |")
    if prb_rows:
        with open(f"{out}_prb.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(prb_rows[0]))
            w.writeheader()
            w.writerows(prb_rows)
        plot(out, fig_data)
        md += ["", f"![PRB occupancy per robot]({Path(out).name}_prb.png)"]
    Path(f"{out}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def plot(out, fig_data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = list(fig_data)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, d in zip(axes, ("UL", "DL")):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        y = np.arange(len(conds))
        left = np.zeros(len(conds))
        n_ue = 1 + max(k[1] for occ in fig_data.values() for k in occ)
        for u in range(n_ue):
            v = np.array([np.mean([x for (l, uu, dd), xs in fig_data[c].items() if uu == u and dd == d for x in xs])
                          for c in conds]) * 100
            ax.barh(y, v, left=left, height=0.6, color=ROBOT_COLORS[u % 3], edgecolor="white", linewidth=1.5,
                    label=f"Robot {u}")
            left += v
        for yi, tot in zip(y, left):
            ax.text(tot + 0.8, yi, f"{tot:.1f}%", va="center", fontsize=8, color=INK2)
        ax.set_yticks(y, [LABEL.get(c, c) for c in conds], fontsize=9, color=INK)
        ax.invert_yaxis()
        ax.set_xlabel(f"{d} grid used by data TBs (%), all layouts", color=INK2, fontsize=9)
        ax.set_xlim(0, max(left.max() * 1.2, 10))
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.0, -0.42), ncol=n_ue, frameon=False, fontsize=9)
    fig.suptitle("PRB occupancy per robot, mean over all evaluation steps", x=0.01, ha="left", color=INK, fontsize=11)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.88, bottom=0.27, wspace=0.08)
    fig.savefig(f"{out}_prb.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
