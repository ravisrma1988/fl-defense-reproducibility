#!/usr/bin/env python3
"""
reproduce_paper.py -- reproduce the main-study numbers of the article from the
per-run results published in this repository (analysis/*.csv).

    Cross-Round State and Reproducibility in Byzantine-Robust Federated Learning
    under Edge Constraints (IEEE Access, submitted).

Usage (from the repository root):

    python3 src/reproduce_paper.py            # print every table
    python3 src/reproduce_paper.py --check    # also compare with the published values

Requirements: Python 3.8+ and numpy. No GPU, no training runs, no other files.

Definitions (Section III of the article)
  dispersion D   across-seed standard deviation (ddof = 1) of final accuracy within
                 a cell (dataset, rule, attack, schedule, edge condition), averaged
                 over the cells of a rule
  ratio R        mean D of the cross-round rules / mean D of the per-round rules
  p              exact one-sided rule-level permutation test of the difference in
                 class means: every split of the rules into two groups of the same
                 sizes is enumerated (twelve rules, four cross-round: C(12,4) = 495)

Mechanism classes (Section III-A). Cross-round = rules that carry auxiliary state
between rounds beyond the current global model:
  FoolsGold, FLDetector, FLDetector-L (fldetector_full), Reputation.
All other rules are per-round, including FLTrust (fixed external root set),
robust learning rate (sign count formed and discarded each round) and centered
clipping as implemented here (reference point = current global model).

Inputs
  analysis/main12.csv         main sweep, 13,824 runs (Tables 3, 6, Fig. 3, Table S3)
  analysis/nondet12.csv       hardware control, 120 runs (Table 4)
  analysis/statopt12.csv      model poisoning, 192 runs (Table 5)
  analysis/participation.csv  participation study, 960 runs (Fig. 6, Table S4)

The 1,080 runs added during peer review (attack-free control, FEMNIST attack
strength sweep, randomness sources) are provided as CSV files with the article's
supplementary material (Tables S2, S6, S7), not in this repository.
"""
import argparse
import csv
import itertools
import json
import math
import os
from collections import defaultdict

import numpy as np

CROSS = {"foolsgold", "fldetector", "fldetector_full", "reputation"}
FLOOR = {"femnist": 0.15, "har": 0.30}      # final accuracy below this = collapsed / failed run
NAME = {"femnist": "FEMNIST", "har": "UCI HAR"}
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "analysis")


def read(name):
    with open(os.path.join(DATA, name), newline="") as f:
        return list(csv.DictReader(f))


def sd(x):
    return float(np.std(np.asarray(x, float), ddof=1)) if len(x) > 1 else float("nan")


def perm_p(vals, cross, two_sided=False):
    """Exact rule-level permutation p for mean(cross) - mean(rest); one-sided unless two_sided."""
    names = sorted(vals)
    v = np.array([vals[n] for n in names])
    is_c = np.array([n in cross for n in names])
    k = int(is_c.sum())
    obs = v[is_c].mean() - v[~is_c].mean()
    hit = tot = 0
    for comb in itertools.combinations(range(len(names)), k):
        m = np.zeros(len(names), bool)
        m[list(comb)] = True
        tot += 1
        s = v[m].mean() - v[~m].mean()
        hit += (abs(s) >= abs(obs) - 1e-12) if two_sided else (s >= obs - 1e-12)
    return float(hit / tot)


def ratio(vals, cross):
    c = [vals[n] for n in vals if n in cross]
    p = [vals[n] for n in vals if n not in cross]
    return float(np.mean(c) / np.mean(p)), float(np.mean(c)), float(np.mean(p))


def cell_sd(rows, key, val="acc"):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(float(r[val]))
    return {k: sd(v) for k, v in g.items()}


def rule_mean(cells, rule_of):
    g = defaultdict(list)
    for k, v in cells.items():
        g[rule_of(k)].append(v)
    return {k: float(np.mean(v)) for k, v in g.items()}


RESULTS = {}


def out(key, value, fmt):
    RESULTS[key] = value
    return fmt.format(value)


def table3(main):
    print("\nTable 3 -- dispersion D and mean accuracy per rule (pooled over 72 cells)")
    for ds in ("femnist", "har"):
        rows = [r for r in main if r["dataset"] == ds]
        key = lambda r: (r["defense"], r["attack"], r["schedule"], r["constraints"])
        D = rule_mean(cell_sd(rows, key), lambda k: k[0])
        acc = defaultdict(list)
        for r in rows:
            acc[r["defense"]].append(float(r["acc"]))
        print(f"\n  {NAME[ds]}")
        for n in sorted(D, key=lambda n: -D[n]):
            print(f"    {n:18s} {'cross' if n in CROSS else 'per  '}  D = {D[n]:.4f}   mean acc = {np.mean(acc[n]):.3f}")
        R, c, p = ratio(D, CROSS)
        pv = perm_p(D, CROSS)
        print(f"    cross-round mean {c:.4f}, per-round mean {p:.4f}, "
              f"R = {out(f'R_{ds}', R, '{:.2f}')}, exact p = {out(f'p_{ds}', pv, '{:.4f}')}")


def conditions(main):
    print("\nCondition-level ratios (Fig. 3, Table S3) -- each dataset x edge condition, pooled over attacks and schedules")
    n_above = n_sig = n_all = 0
    for ds in ("femnist", "har"):
        rows = [r for r in main if r["dataset"] == ds]
        conds = sorted({r["constraints"] for r in rows}, key=lambda c: (len(json.loads(c)), c))
        for c in conds:
            sub = [r for r in rows if r["constraints"] == c]
            D = rule_mean(cell_sd(sub, lambda r: (r["defense"], r["attack"], r["schedule"])), lambda k: k[0])
            R, _, _ = ratio(D, CROSS)
            pv = perm_p(D, CROSS)
            n_all += 1; n_above += R > 1; n_sig += pv < 0.05
            print(f"    {NAME[ds]:8s} {c if c != '{}' else 'clean':62s} R = {R:5.2f}  p = {pv:.3f}")
    print(f"    ratio above one in {out('n_above', n_above, '{}')} of {n_all}; "
          f"p < 0.05 in {out('n_sig', n_sig, '{}')} of {n_all}")


def table4(main, nondet):
    print("\nTable 4 -- hardware non-determinism floor (5 repetitions at seed 0, clean condition)")
    for ds in ("femnist", "har"):
        reps = defaultdict(list)
        for r in nondet:
            if {"fem": "femnist"}.get(r["domain"], r["domain"]) == ds:   # nondet12.csv abbreviates FEMNIST as 'fem'
                reps[r["defense"]].append(float(r["acc"]))
        hw = {n: sd(v) for n, v in reps.items()}
        rows = [r for r in main if r["dataset"] == ds and r["constraints"] == "{}"]
        cells = cell_sd(rows, lambda r: (r["defense"], r["attack"], r["schedule"]))
        raw = rule_mean(cells, lambda k: k[0])
        adj = rule_mean({k: math.sqrt(max(0.0, v ** 2 - hw[k[0]] ** 2)) for k, v in cells.items()}, lambda k: k[0])
        Rr, _, _ = ratio(raw, CROSS)
        Ra, _, _ = ratio(adj, CROSS)
        _, hc, hp = ratio({n: hw[n] + 1e-300 for n in hw}, CROSS)
        print(f"    {NAME[ds]:8s} D_hw cross-round {hc:.4f}  per-round {hp:.4f}   "
              f"R raw {out(f'Rraw_{ds}', Rr, '{:.3f}')} -> adjusted {out(f'Radj_{ds}', Ra, '{:.3f}')}")


def table5(main, statopt):
    print("\nTable 5 -- clean condition, constant schedule, three attacks (collapsed rules excluded)")
    print("    (the p values printed in the article's Table 5 are the two-sided ones)")
    for ds in ("femnist", "har"):
        sets = []
        for atk in ("label_flip", "backdoor"):
            rows = [r for r in main if r["dataset"] == ds and r["constraints"] == "{}"
                    and r["schedule"] == "constant" and r["attack"] == atk]
            sets.append((atk, rows))
        sets.append(("model_poisoning", [r for r in statopt if r["dataset"] == ds]))
        for atk, rows in sets:
            by = defaultdict(list)
            for r in rows:
                by[r["defense"]].append(float(r["acc"]))
            collapsed = [n for n, v in by.items() if np.mean(v) < FLOOR[ds]]
            D = {n: sd(v) for n, v in by.items() if n not in collapsed}
            cross_left = [n for n in D if n in CROSS]
            label = f"{NAME[ds]:8s} {atk:16s} collapsed {len(collapsed):2d} of {len(by)}"
            if len(cross_left) < 2:
                print(f"    {label}   R undefined ({len(cross_left)} cross-round rule(s) left)")
                RESULTS[f"T5_{ds}_{atk}"] = None
                continue
            R, _, _ = ratio(D, CROSS)
            p1, p2 = perm_p(D, CROSS), perm_p(D, CROSS, two_sided=True)
            # The p values printed in the article's Table 5 are the two-sided exact permutation p
            # (its caption describes them as one-sided); both are shown here.
            RESULTS[f"T5_{ds}_{atk}"] = (round(R, 2), round(p2, 3))
            print(f"    {label}   R = {R:.2f}  p one-sided = {p1:.3f}  two-sided = {p2:.3f}")


def table6(main):
    print("\nTable 6 -- attack-success-rate dispersion, per attack (pooled over 18 conditions and 2 schedules)")
    for ds in ("femnist", "har"):
        for atk in ("label_flip", "backdoor"):
            rows = [r for r in main if r["dataset"] == ds and r["attack"] == atk]
            D = rule_mean(cell_sd(rows, lambda r: (r["defense"], r["schedule"], r["constraints"]), "asr"), lambda k: k[0])
            R, c, p = ratio(D, CROSS)
            pv = perm_p(D, CROSS)
            RESULTS[f"T6_{ds}_{atk}"] = (round(c, 4), round(p, 4), round(R, 2), round(pv, 4))
            print(f"    {NAME[ds]:8s} {atk:10s} cross {c:.4f}  per {p:.4f}  ratio {R:.2f}  p = {pv:.4f}")


def fig6(part):
    print("\nFig. 6 / Table S4 -- participation study (ten rules; cross-round = FoolsGold and FLDetector)")
    cross10 = {"foolsgold", "fldetector"}
    for ds, atk in (("femnist", "label_flip"), ("har", "label_flip"), ("har", "backdoor")):
        line = []
        for cpr in sorted({int(r["cpr"]) for r in part if r["dataset"] == ds}):
            rows = [r for r in part if r["dataset"] == ds and r["attack"] == atk and int(r["cpr"]) == cpr]
            if not rows:
                continue
            by = defaultdict(list)
            for r in rows:
                by[r["defense"]].append(float(r["acc"]))
            D = {n: sd(v) for n, v in by.items()}
            R, _, _ = ratio(D, cross10)
            RESULTS[f"F6_{ds}_{atk}_{cpr}"] = round(R, 2)
            line.append(f"{cpr} clients: {R:.2f}")
        print(f"    {NAME[ds]:8s} {atk:10s} " + " | ".join(line))
    print("    (FEMNIST ten-client setting is excluded from interpretation in the article: a third of its runs collapsed)")


# values published in the article (Tables 3-6, Section VI-B, Section VI-G)
EXPECTED = {
    "R_femnist": 1.82, "p_femnist": 0.0343, "R_har": 2.50, "p_har": 0.0182,
    "n_above": 35, "n_sig": 24,
    "Rraw_femnist": 2.368, "Radj_femnist": 2.374, "Rraw_har": 2.461, "Radj_har": 2.461,
    "T5_femnist_label_flip": (2.35, 0.105), "T5_femnist_backdoor": (2.28, 0.127), "T5_femnist_model_poisoning": None,
    "T5_har_label_flip": (3.16, 0.024), "T5_har_backdoor": (1.82, 0.127), "T5_har_model_poisoning": (3.83, 0.087),
    "T6_femnist_label_flip": (0.2513, 0.1300, 1.93, 0.0343), "T6_femnist_backdoor": (0.2471, 0.1286, 1.92, 0.0364),
    "T6_har_label_flip": (0.1996, 0.0692, 2.88, 0.0040), "T6_har_backdoor": (0.2402, 0.1116, 2.15, 0.0384),
    "F6_femnist_label_flip_30": 1.72, "F6_femnist_label_flip_50": 2.03, "F6_femnist_label_flip_100": 1.64,
    "F6_har_label_flip_5": 0.74, "F6_har_label_flip_10": 3.03, "F6_har_label_flip_20": 2.64,
    "F6_har_backdoor_5": 0.87, "F6_har_backdoor_15": 1.97, "F6_har_backdoor_20": 1.60,
}


def check():
    print("\nComparison with the published values")
    bad = 0
    for k, exp in EXPECTED.items():
        got = RESULTS.get(k, "missing")
        if isinstance(exp, float):
            nd = len(str(exp).split(".")[1])
            ok = isinstance(got, float) and round(got, nd) == exp
            shown = f"{got:.{nd}f}" if isinstance(got, float) else got
        else:
            ok = got == exp
            shown = got
        bad += not ok
        print(f"    {'OK ' if ok else 'XX '} {k:28s} published {exp}   reproduced {shown}")
    print(f"\n  {len(EXPECTED) - bad} of {len(EXPECTED)} published values reproduced exactly.")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the values published in the article")
    a = ap.parse_args()
    main = read("main12.csv")
    table3(main)
    conditions(main)
    table4(main, read("nondet12.csv"))
    table5(main, read("statopt12.csv"))
    table6(main)
    fig6(read("participation.csv"))
    if a.check:
        raise SystemExit(1 if check() else 0)
