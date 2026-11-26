#!/usr/bin/env python3
# LEGACY SCRIPT, kept for provenance: it uses the earlier ten-rule classification (robust LR and FLTrust as cross-round) and the original result tree.
# To reproduce the numbers of the article from the published CSVs, run: python3 src/reproduce_paper.py --check
"""
participation_report.py -- does the variance ratio track participation?

Tests the causal claim: cross-round defenses lose reproducibility because
partial participation makes their accumulated state stale.

Prediction if TRUE:  variance ratio rises monotonically as clients_per_round
                     falls, and tracks measured staleness.
Prediction if FALSE: ratio is flat across participation rates, and the
                     HAR/FEMNIST difference needs another explanation.

Reports the ratio at each rate, the correlation between staleness and the
ratio, and states plainly which way the evidence points.

    python3 participation_report.py
"""
import csv
import glob
import itertools
import json
import math
import os
import statistics as st

OUT = "../results/partsweep"
CROSS = {"foolsgold", "fltrust", "fldetector", "robust_lr"}
DEFS = ["median", "trimmed_mean", "krum", "bulyan", "geometric_median",
        "centered_clipping", "foolsgold", "fltrust", "fldetector", "robust_lr"]
RATES = [10, 30, 50, 100]


def acc(d):
    f = os.path.join(d, "metrics.json")
    if not os.path.exists(f):
        return None
    try:
        return json.load(open(f)).get("final_accuracy")
    except Exception:
        return None


def staleness(d):
    f = os.path.join(d, "history.csv")
    if not os.path.exists(f):
        return None
    try:
        rows = list(csv.DictReader(open(f)))
        v = [float(r["staleness_mean"]) for r in rows
             if r.get("staleness_mean") not in (None, "")]
        return st.mean(v) if v else None
    except Exception:
        return None


def perm_p(vals, labels):
    a = [v for v, l in zip(vals, labels) if l == "cross"]
    b = [v for v, l in zip(vals, labels) if l == "per"]
    if not a or not b:
        return None
    obs = st.mean(a) - st.mean(b)
    idx = list(range(len(vals)))
    hits = tot = 0
    for c in itertools.combinations(idx, len(a)):
        s = set(c)
        ga = [vals[i] for i in idx if i in s]
        gb = [vals[i] for i in idx if i not in s]
        tot += 1
        if st.mean(ga) - st.mean(gb) >= obs - 1e-12:
            hits += 1
    return hits / tot


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den if den else 0.0


rows_out = []
print(f"{'cpr':>5s} {'stale':>7s} {'cross SD':>9s} {'per SD':>9s} "
      f"{'ratio':>7s} {'perm p':>8s}  n")
for cpr in RATES:
    sd, stale_all = {}, []
    for d in DEFS:
        v = []
        for s in range(8):
            p = os.path.join(OUT, f"cpr{cpr}_{d}_s{s}")
            a = acc(p)
            if a is not None:
                v.append(a)
            sm = staleness(p)
            if sm is not None:
                stale_all.append(sm)
        if len(v) > 1:
            sd[d] = st.stdev(v)
    if len(sd) < 6:
        print(f"{cpr:5d}  incomplete ({len(sd)}/10 defenses)")
        continue
    cs = [sd[d] for d in sd if d in CROSS]
    ps = [sd[d] for d in sd if d not in CROSS]
    ratio = st.mean(cs) / st.mean(ps) if st.mean(ps) > 0 else float("nan")
    order = list(sd)
    p = perm_p([sd[d] for d in order],
               ["cross" if d in CROSS else "per" for d in order])
    ms = st.mean(stale_all) if stale_all else float("nan")
    print(f"{cpr:5d} {ms:7.2f} {st.mean(cs):9.5f} {st.mean(ps):9.5f} "
          f"{ratio:7.2f} {p if p is None else f'{p:8.4f}'}  {len(sd)}")
    rows_out.append((cpr, ms, ratio))

print("\n" + "=" * 66)
if len(rows_out) >= 3:
    cprs = [r[0] for r in rows_out]
    ratios = [r[2] for r in rows_out]
    stales = [r[1] for r in rows_out if not math.isnan(r[1])]

    mono = all(ratios[i] >= ratios[i + 1] - 1e-9 for i in range(len(ratios) - 1))
    r_cpr = pearson(cprs, ratios)
    print(f"r(clients_per_round, variance ratio) = {r_cpr:+.3f}")
    if len(stales) == len(ratios):
        print(f"r(mean staleness,     variance ratio) = "
              f"{pearson(stales, ratios):+.3f}")
    print(f"ratio falls monotonically as participation rises: {mono}")
    print()
    if r_cpr < -0.5 and mono:
        print("MECHANISM SUPPORTED: the variance gap widens as participation")
        print("falls. Cross-round state staleness is a plausible cause, and")
        print("the HAR/FEMNIST difference follows from their participation")
        print("rates rather than from anything else about the domains.")
    elif abs(r_cpr) < 0.3:
        print("MECHANISM NOT SUPPORTED: the ratio is flat across participation")
        print("rates. The staleness explanation should be dropped, and the")
        print("HAR/FEMNIST difference attributed to something else (client")
        print("count, feature dimensionality, task difficulty).")
    else:
        print("MIXED: the relationship is present but weak or non-monotone.")
        print("Report the numbers and avoid a strong causal claim.")
else:
    print("not enough completed rates to judge")
