#!/usr/bin/env python
"""Tables of the OOD x team-size x communication matrix (cosim/colab/run_eval.sh runs).

    python cosim/colab/aggregate_matrix.py <results_root> [--out <results_root>/matrix]

<results_root>/<condition>/ holds the chunks <condition>_<family>[_n<N>]_L<k>c<c> of every OOD family
(ood = unseen layouts, ood_denser, ood_faster) and team size N:
    evaluating_<exp>_seed_<s>.txt                 navigation (eval_unity.py)
    <exp>_forecast.npz                            forecast vs simulator occupancy (forecast_metrics.py)
    comm_<family>[_n<N>]_L<k>c<c>/comm_summary_eval.json     fusion ages, latency (comm conditions)
    prb_<exp>_per_step.csv                        PRB occupancy per robot and step (ns3 conditions)

Every metric is computed per OOD family and then averaged over the families with equal weight (as
the paper's Table 4 averages its three OOD scenarios). Within a family:
  SR, CR, TR   pooled over all robot episodes of all layouts and chunks
  WMSE         per map, with median-frequency-balanced class weights from all maps of the (test,
               family, horizon), then averaged; SSIM and IoU averaged over maps (Eq. 4, 5)
  comm         fresh / stale / dropped shares weighted by steps; latency percentiles: step-weighted
               mean of the chunks' percentiles
  PRB          per step: UL and DL grid share of all robots together and per robot, mean over steps
Writes <out>.md, <out>.csv (one row per test) and <out>_family.csv (one row per test and family).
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
from onpolicy.scripts.eval.summarize_eval import read_counts  # noqa: E402

CONDS = ["perfect", "none", "fixed100", "fixed150", "ns3_n78"]
LABEL = {"perfect": "Perfect", "none": "No comm", "fixed100": "Fixed 100 ms", "fixed150": "Fixed 150 ms", "ns3_n78": "ns-3 n78"}
FAMILIES = ["ood", "ood_denser", "ood_faster"]
FAM_LABEL = {"ood": "unseen layouts", "ood_denser": "denser crowds", "ood_faster": "faster pedestrians"}
EVENTS = ["success", "obstacle_collision", "npc_collision", "robot_collision", "timeout"]
NAME = re.compile(r"^(?P<cond>.+?)_(?P<fam>ood(?:_denser|_faster)?)(?:_n(?P<n>\d+))?_L(?P<k>\d)c(?P<c>\d+)$")


def parse(exp):
    m = NAME.match(exp)
    if not m:
        return None
    return m["cond"], m["fam"], int(m["n"] or 3), int(m["k"]), int(m["c"])


# per-robot quality metrics printed by UnityCRunner.eval (onpolicy/runner/shared/unity_runner_cost.py), and the
# count each is averaged over there: navigation time and path length over successful episodes, the rest per
# ended episode, except the sharp-turn rate (per step; every chunk has the same number of steps)
QUALITY = {"ANT": ("nt", "success"), "PL": ("pl", "success"), "ITR": ("itr", "end"), "SD": ("sd", "end"),
           "STR": ("str", None), "AA": ("aa", "end")}
AGENT_LINE = re.compile(r"Agent (\d+) - (.*)")


def quality(text):
    """{metric: per-robot array} from the last evaluation block."""
    out = defaultdict(dict)
    for m in AGENT_LINE.finditer(text):
        for kv in m[2].split(","):
            k, _, v = kv.strip().partition(": ")
            if k in QUALITY:
                try:
                    out[k][int(m[1])] = float(v)
                except ValueError:
                    pass
    return {k: np.array([d[i] for i in sorted(d)]) for k, d in out.items()}


def navigation(files):
    tot = defaultdict(float)
    for f in files:
        text = Path(f).read_text()
        if "ANT" not in text:
            continue
        text = text[text.rindex("total_num_steps"):]
        end = read_counts(text, "end counts").sum(axis=0)
        succ = read_counts(text, "success_count").sum(axis=0)
        tot["n"] += end.sum()
        for e in EVENTS:
            tot[e] += read_counts(text, e + "_count").sum()
        for k, v in quality(text).items():
            name, wkey = QUALITY[k]
            w = {"success": succ, "end": end, None: np.ones_like(end)}[wkey]
            ok = np.isfinite(v) & (w > 0)
            if k == "SD":
                ok &= v > 0                     # robots that never had a pedestrian inside 0.5 m report 0
            tot[name] += float((v[ok] * w[ok]).sum())
            tot[name + "_w"] += float(w[ok].sum())
    if not tot["n"]:
        return None
    n = tot["n"]
    out = dict(episodes=n, sr=tot["success"] / n, cr_obstacle=tot["obstacle_collision"] / n,
               cr_human=tot["npc_collision"] / n, cr_robot=tot["robot_collision"] / n, tr=tot["timeout"] / n)
    for name, _ in QUALITY.values():
        if tot[name + "_w"]:
            out[name] = tot[name] / tot[name + "_w"]
    return out


GT = {0: "sim", 1: "lidar_ego", 2: "lidar_union"}   # onpolicy/utils/forecast_metrics.py


def forecast(files, horizons=(1, 5)):
    data = [np.load(f) for f in files]
    if not data:
        return None
    out = {}
    for (gt, name), h in ((g, h) for g in GT.items() for h in horizons):
        sel = lambda d: (d["horizon"] == h) & (d["gt"] == gt)
        cols = {k: np.concatenate([d[k][sel(d)] for d in data]) for k in
                ("ssim", "se_occ", "se_free", "n_occ", "n_free", "inter", "union")}
        if not cols["ssim"].size:
            continue
        f_occ = cols["n_occ"].sum() / (cols["n_occ"].sum() + cols["n_free"].sum())
        f_free = 1 - f_occ
        med = np.median([f_occ, f_free])
        w_occ, w_free = med / f_occ, med / f_free
        wmse = (w_occ * cols["se_occ"] + w_free * cols["se_free"]) / (w_occ * cols["n_occ"] + w_free * cols["n_free"])
        ok = cols["union"] > 0
        sfx = "" if name == "sim" else "_" + name
        out.update({f"wmse_{h}{sfx}": wmse.mean(), f"ssim_{h}{sfx}": cols["ssim"].mean(),
                    f"iou_{h}{sfx}": (cols["inter"][ok] / cols["union"][ok]).mean(), f"maps_{h}{sfx}": cols["ssim"].size})
    return out


LAT_Q = ("mean", "p50", "p90", "p95", "p99")


def comm(files):
    """Step-weighted means over the chunks. End-to-end latency (send at the robot -> gNB relay -> receiving
    robot) of the delivered messages, as the chunks' percentiles; delivery ratio and application goodput
    from the message counts; throughput / BLER / MCS / UL backlog from ns-3's per-UE reports (summaries
    written since these fields exist)."""
    acc, w, steps = defaultdict(float), defaultdict(float), 0
    add = lambda key, v, k: (acc.__setitem__(key, acc[key] + v * k), w.__setitem__(key, w[key] + k)) \
        if v is not None and np.isfinite(v) else None
    for f in files:
        s = json.load(open(f))
        k = s["steps"]
        steps += k
        for key in ("fresh_frac", "stale_frac", "dropped_frac"):
            acc[key] += s[key] * k
        for p in LAT_Q:
            add(f"lat_{p}_ms", s.get("latency_ms", {}).get(p), k)
        n = s.get("num_agents") or _robots(f)
        pairs = s.get("pairs_sent", s["sent_msgs"] * (n - 1))
        if pairs:
            add("delivery_ratio", s["delivered_msgs"] / pairs, k)
        if s.get("payload_bytes"):
            dur = k * 0.2
            add("goodput_rx_mbps", s["delivered_msgs"] * s["payload_bytes"] * 8 / dur / 1e6, k)
            add("offered_rx_mbps", pairs * s["payload_bytes"] * 8 / dur / 1e6, k)
            ul = s.get("throughput_mbps", {}).get("ul_cell")
            if ul is not None:   # share of the offered UL message bytes that never reached the gNB (RLC drops)
                add("ul_lost", max(0.0, 1 - ul / (s["sent_msgs"] * s["payload_bytes"] * 8 / dur / 1e6 * 1.0177)), k)
        for b, v in s.get("delivered_within_ms", {}).items():
            add(f"within_{b}ms", v, k)
        for key, v in s.get("throughput_mbps", {}).items():
            add(f"tput_{key}_mbps", v, k)
        for key, v in s.get("phy", {}).items():
            add(key, v, k)
    if not steps:
        return None
    out = {k.replace("_frac", ""): acc[k] / steps for k in ("fresh_frac", "stale_frac", "dropped_frac")}
    out.update({key: acc[key] / w[key] for key in w if w[key]})
    return out


def _robots(path):
    m = re.search(r"_n(\d+)_L", str(path))
    return int(m[1]) if m else 3


def prb(files):
    tot = defaultdict(lambda: defaultdict(float))    # (file, step, dir) -> sum over robots
    per_robot = defaultdict(list)
    for f in files:
        for r in csv.DictReader(open(f)):
            tot[(f, r["rank"], r["step"])][r["dir"]] += float(r["occupancy"])
            per_robot[r["dir"]].append(float(r["occupancy"]))
    if not tot:
        return None
    return dict(prb_ul=np.mean([v["UL"] for v in tot.values()]), prb_dl=np.mean([v["DL"] for v in tot.values()]),
                prb_ul_robot=np.mean(per_robot["UL"]), prb_dl_robot=np.mean(per_robot["DL"]))


def collect(root):
    """(per-test rows, per-test-and-family rows) of one results root."""
    root = Path(root)
    chunks = defaultdict(lambda: defaultdict(list))   # (cond, n, fam) -> kind -> files
    for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in glob.glob(str(cdir / "evaluating_*_seed_*.txt")):
            exp = re.sub(r"_seed_\d+\.txt$", "", Path(f).name[len("evaluating_"):])
            key = parse(exp)
            if key is None:
                continue
            cond, fam, n, k, c = key
            tag = exp[len(cond) + 1:]
            g = chunks[(cond, n, fam)]
            g["nav"].append(f)
            g["chunks"].append(exp)
            for kind, path in (("fc", cdir / f"{exp}_forecast.npz"), ("comm", cdir / f"comm_{tag}" / "comm_summary_eval.json"),
                               ("prb", cdir / f"prb_{exp}_per_step.csv")):
                if path.exists():
                    g[kind].append(str(path))

    fam_rows, rows = [], []
    for (cond, n, fam), g in sorted(chunks.items(), key=lambda x: (x[0][1], CONDS.index(x[0][0]) if x[0][0] in CONDS else 9, x[0][2])):
        r = dict(condition=cond, robots=n, family=fam, chunks=len(g["chunks"]))
        for part in (navigation(g["nav"]), forecast(g["fc"]), comm(g["comm"]), prb(g["prb"])):
            if part:
                r.update(part)
        fam_rows.append(r)

    tests = defaultdict(list)
    for r in fam_rows:
        tests[(r["condition"], r["robots"])].append(r)
    keys = sorted({k for r in fam_rows for k in r} - {"condition", "robots", "family"})
    for (cond, n), rs in sorted(tests.items(), key=lambda x: (x[0][1], CONDS.index(x[0][0]) if x[0][0] in CONDS else 9)):
        row = dict(condition=cond, robots=n, families="+".join(sorted(r["family"] for r in rs)))
        for k in keys:
            v = [r[k] for r in rs if k in r]
            if v:
                row[k] = float(np.sum(v)) if k in ("chunks", "episodes") or k.startswith("maps") else float(np.mean(v))
        rows.append(row)
    return rows, fam_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    out = args.out or str(root / "matrix")
    rows, fam_rows = collect(root)

    for path, data in ((f"{out}.csv", rows), (f"{out}_family.csv", fam_rows)):
        if data:
            fields = list(dict.fromkeys(k for r in data for k in r))
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(data)

    fmt = lambda r, k, s="{:.3f}": s.format(r[k]) if k in r else "–"
    md = ["# CoopUQ under communication conditions: OOD (unseen layouts, denser, faster; equal weights)", "",
          "| robots | condition | families | robot episodes | SR ↑ | CR obstacle ↓ | CR human ↓ | CR robot ↓ | TR ↓ "
          "| WMSE@1 ↓ | SSIM@1 ↑ | IoU@1 ↑ | WMSE@5 ↓ | SSIM@5 ↑ | IoU@5 ↑ |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['robots']} | {LABEL.get(r['condition'], r['condition'])} | {r['families'].count('+') + 1} | "
                  f"{fmt(r, 'episodes', '{:.0f}')} | " + " | ".join(fmt(r, k) for k in
                  ("sr", "cr_obstacle", "cr_human", "cr_robot", "tr", "wmse_1", "ssim_1", "iou_1", "wmse_5", "ssim_5", "iou_5")) + " |")
    md += ["", "Forecast metrics above: against the simulator's occupancy (outside of the arena left out).", "",
           "## Navigation quality", "",
           "| robots | condition | NT (s) | PL (m) | ITR (%) ↓ | SD (m) ↑ | STR ↓ | AA (m/s) ↓ |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['robots']} | {LABEL.get(r['condition'], r['condition'])} | " + " | ".join(
            [fmt(r, k, "{:.2f}") for k in ("nt", "pl", "itr", "sd")] + [fmt(r, "str"), fmt(r, "aa", "{:.2f}")]) + " |")
    md += ["",
           "## Forecasts against LiDAR occupancy (what the forecaster is trained on)", "",
           "| robots | condition | ego LiDAR WMSE@1 | SSIM@1 | IoU@1 | WMSE@5 | SSIM@5 | IoU@5 "
           "| all-robot LiDAR WMSE@1 | SSIM@1 | IoU@1 | WMSE@5 | SSIM@5 | IoU@5 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['robots']} | {LABEL.get(r['condition'], r['condition'])} | " + " | ".join(
            fmt(r, f"{m}_{h}_{g}") for g in ("lidar_ego", "lidar_union") for h in (1, 5) for m in ("wmse", "ssim", "iou")) + " |")
    md += ["", "## Feature exchange and radio load", "",
           "| robots | condition | fresh | stale | dropped | latency p50 (ms) | latency p99 (ms) | UL grid, all robots | DL grid, all robots | UL per robot | DL per robot |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "fresh" not in r:
            continue
        pct = lambda k: f"{r[k]:.1%}" if k in r else "–"
        md.append(f"| {r['robots']} | {LABEL.get(r['condition'], r['condition'])} | {r['fresh']:.3f} | {r['stale']:.3f} | "
                  f"{r['dropped']:.3f} | {fmt(r, 'lat_p50_ms', '{:.1f}')} | {fmt(r, 'lat_p99_ms', '{:.1f}')} | "
                  f"{pct('prb_ul')} | {pct('prb_dl')} | {pct('prb_ul_robot')} | {pct('prb_dl_robot')} |")
    md += ["", "Per-family values: " + Path(f"{out}_family.csv").name + "."]
    Path(f"{out}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
