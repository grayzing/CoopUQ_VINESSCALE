#!/usr/bin/env python
"""Mean and spread over trials of the OOD x team-size x communication matrix.

    python cosim/colab/aggregate_trials.py <results> [--conds perfect,none,fixed150,ns3_n78] [--out <results>/trials]

A trial is one run of the whole protocol with its own seed (cosim/colab/run_queue.sh <...>:<seed>):
seed 1 in <results>/ood, seed s in <results>/ood_seed<s>. Each trial is scored as in
aggregate_matrix.py (per OOD family, then families averaged with equal weight); the tables give the
mean over trials ± the sample standard deviation over trials (n = number of trials, shown per test).
Writes <out>.md and <out>.csv (one row per test and trial plus the mean and sd rows).
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cosim.colab.aggregate_matrix import CONDS, LABEL, collect  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--conds", default="perfect,none,fixed150,ns3_n78")
    ap.add_argument("--chunks", type=int, default=36, help="chunks of a complete trial of one test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = Path(args.results)
    out = args.out or str(res / "trials")
    conds = args.conds.split(",")

    roots = {1: res / "ood"}
    for p in res.glob("ood_seed*"):
        m = re.fullmatch(r"ood_seed(\d+)", p.name)
        if m and p.is_dir():
            roots[int(m[1])] = p
    per = defaultdict(dict)                     # (cond, n) -> seed -> row
    for seed, root in sorted(roots.items()):
        for r in collect(root)[0]:
            if r["condition"] in conds and r.get("chunks", 0) >= args.chunks:
                per[(r["condition"], r["robots"])][seed] = r

    order = lambda key: (key[1], conds.index(key[0]))
    stats = {}
    csv_rows = []
    for key in sorted(per, key=order):
        trials = per[key]
        keys = sorted({k for r in trials.values() for k in r} - {"condition", "robots", "families"})
        mean, sd, n = {}, {}, {}
        for k in keys:
            v = np.array([r[k] for r in trials.values() if k in r], float)
            mean[k], n[k] = v.mean(), v.size
            sd[k] = v.std(ddof=1) if v.size > 1 else np.nan
        stats[key] = (mean, sd, n, sorted(trials))
        for seed, r in sorted(trials.items()):
            csv_rows.append(dict(condition=key[0], robots=key[1], trial=seed, **{k: r.get(k) for k in keys}))
        csv_rows.append(dict(condition=key[0], robots=key[1], trial="mean", **mean))
        csv_rows.append(dict(condition=key[0], robots=key[1], trial="sd", **sd))
    if csv_rows:
        fields = list(dict.fromkeys(k for r in csv_rows for k in r))
        with open(f"{out}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(csv_rows)

    def cell(key, k, f="{:.3f}", scale=1.0):
        mean, sd, n, _ = stats[key]
        if k not in mean:
            return "–"
        s = f.format(mean[k] * scale)
        if n[k] > 1 and np.isfinite(sd[k]):
            s += " ± " + f.format(sd[k] * scale)
        return s

    lab = lambda key: LABEL.get(key[0], key[0])
    keys = sorted(stats, key=order)
    md = ["# CoopUQ under communication conditions: OOD, 3 trials", "",
          "Mean over trials ± standard deviation over trials. Each trial: 8 episodes x 300 steps in each of the "
          "9 OOD environments (unseen layouts, denser crowds, faster pedestrians; families weighted equally). "
          "Forecast metrics against the simulator's occupancy.", "",
          "| robots | condition | trials | robot episodes / trial | SR ↑ | CR obstacle ↓ | CR human ↓ | CR robot ↓ | TR ↓ "
          "| WMSE@1 ↓ | SSIM@1 ↑ | IoU@1 ↑ | WMSE@5 ↓ | SSIM@5 ↑ | IoU@5 ↑ |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in keys:
        md.append(f"| {key[1]} | {lab(key)} | {','.join(map(str, stats[key][3]))} | {cell(key, 'episodes', '{:.0f}')} | "
                  + " | ".join(cell(key, k) for k in ("sr", "cr_obstacle", "cr_human", "cr_robot", "tr",
                                                       "wmse_1", "ssim_1", "iou_1", "wmse_5", "ssim_5", "iou_5")) + " |")
    md += ["", "## Navigation quality", "",
           "NT, PL: navigation time and path length of successful episodes. ITR: share of steps with a pedestrian "
           "within 0.5 m (%). SD: mean closest pedestrian distance during those steps. STR: share of steps with a "
           "sharp turn (|angular action| ≥ 0.8). AA: summed absolute speed change per episode (m/s).", "",
           "| robots | condition | NT (s) | PL (m) | ITR (%) ↓ | SD (m) ↑ | STR ↓ | AA (m/s) ↓ |", "|---|---|---|---|---|---|---|---|"]
    for key in keys:
        md.append(f"| {key[1]} | {lab(key)} | " + " | ".join(
            [cell(key, k, "{:.2f}") for k in ("nt", "pl", "itr", "sd")] + [cell(key, "str")] + [cell(key, "aa", "{:.2f}")]) + " |")
    md += ["", "## Forecasts against LiDAR occupancy", "",
           "| robots | condition | ego WMSE@1 | ego SSIM@1 | ego IoU@1 | all-robot WMSE@1 | all-robot SSIM@1 | all-robot IoU@1 |",
           "|---|---|---|---|---|---|---|---|"]
    for key in keys:
        md.append(f"| {key[1]} | {lab(key)} | " + " | ".join(
            cell(key, k) for k in ("wmse_1_lidar_ego", "ssim_1_lidar_ego", "iou_1_lidar_ego",
                                   "wmse_1_lidar_union", "ssim_1_lidar_union", "iou_1_lidar_union")) + " |")
    comm_keys = [k for k in keys if "fresh" in stats[k][0]]
    md += ["", "## Feature exchange: freshness and end-to-end latency", "",
           "End-to-end latency: from the sending robot's socket through the gNB relay to the receiving robot, "
           "delivered messages only (chunk percentiles, step-weighted). Delivery ratio: delivered / (messages x receivers).", "",
           "| robots | condition | fresh | stale | dropped | delivery ratio | ≤100 ms | ≤200 ms | latency mean (ms) | p50 | p90 | p99 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in comm_keys:
        md.append(f"| {key[1]} | {lab(key)} | " + " | ".join(
            [cell(key, k) for k in ("fresh", "stale", "dropped", "delivery_ratio", "within_100ms", "within_200ms")]
            + [cell(key, k, "{:.0f}") for k in ("lat_mean_ms", "lat_p50_ms", "lat_p90_ms", "lat_p99_ms")]) + " |")
    ns3 = [k for k in comm_keys if k[0].startswith("ns3")]
    if ns3:
        md += ["", "## ns-3: throughput and radio", "",
               "Offered / delivered: feature messages (application layer, all receivers). UL / DL: UDP bytes received "
               "at the gNB relay / at the robots per second (per cell); UL bytes lost: share of the sent bytes (incl. 24-byte fragment headers) that never reached the gNB (dropped at the capped RLC buffer). Grid: PRB x symbol share in use.", "",
               "| robots | condition | offered (Mbit/s) | delivered (Mbit/s) | UL cell (Mbit/s) | DL cell (Mbit/s) "
               "| UL / robot | DL / robot | UL BLER | DL BLER | UL MCS | DL MCS | UL bytes lost | UL grid | DL grid |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in ns3:
            md.append(f"| {key[1]} | {lab(key)} | " + " | ".join(
                [cell(key, k, "{:.0f}") for k in ("offered_rx_mbps", "goodput_rx_mbps", "tput_ul_cell_mbps",
                                                  "tput_dl_cell_mbps")]
                + [cell(key, k, "{:.1f}") for k in ("tput_ul_per_robot_mbps", "tput_dl_per_robot_mbps")]
                + [cell(key, k) for k in ("ul_bler", "dl_bler")]
                + [cell(key, k, "{:.1f}") for k in ("ul_mcs_mean", "dl_mcs_mean")] + [cell(key, "ul_lost")]
                + [cell(key, k, "{:.1f}%", 100) for k in ("prb_ul", "prb_dl")]) + " |")
    Path(f"{out}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
