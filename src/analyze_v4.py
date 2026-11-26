#!/usr/bin/env python3
# LEGACY SCRIPT, kept for provenance: it reads per-run metrics.json files under ../results (not published here) and groups FLTrust as cross-round, an earlier classification.
# To reproduce the numbers of the article from the published CSVs, run: python3 src/reproduce_paper.py --check
"""
analyze_v4.py -- every corrected number the manuscript needs, in one pass.

Two things changed since the submitted version and both are handled here.

  1. robust_lr is reclassified as PER-ROUND. Its implementation takes only the
     current round's update matrix and carries no state between calls, so by
     the definition in Section 3.1 it is per-round. It was wrongly grouped with
     the cross-round rules in the submitted manuscript.

  2. Two further cross-round rules are added, fldetector_full and reputation.
     With three cross-round rules the exact permutation test admitted only
     C(10,3) = 120 arrangements and could not return a p value below 0.0083.
     Five against seven gives C(12,5) = 792 and a floor of 0.0013.

Reads the v3 and v4 manifests together and reports pooled ratios, per-condition
counts, bootstrap intervals, leave-one-out sensitivity, the accuracy-dispersion
correlation, and the model poisoning comparison.

    python3 analyze_v4.py
    python3 analyze_v4.py --out ../analysis/v4
"""
import argparse
import collections
import glob
import itertools
import json
import math
import os
import random
import statistics as st

CROSS = {"foolsgold", "fltrust", "fldetector", "fldetector_full", "reputation"}
PER = {"median", "trimmed_mean", "krum", "bulyan", "geometric_median",
       "centered_clipping", "robust_lr"}
ALL = sorted(CROSS | PER)
FLOOR = {"har": 0.30, "femnist": 0.15}


def acc(results, rid):
    f = os.path.join(results, rid, "metrics.json")
    if not os.path.exists(f):
        return None
    try:
        return json.load(open(f)).get("final_accuracy")
    except Exception:
        return None


def load(manifests, results):
    rows = []
    for m in manifests:
        if not os.path.exists(m):
            print(f"  WARNING: {m} not found, skipping")
            continue
        for line in open(m):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "done":
                continue
            a = acc(results, r["run_id"])
            if a is None:
                continue
            rows.append({"dataset": r["dataset"], "defense": r["defense"],
                         "attack": r["attack"], "schedule": r["schedule"],
                         "constraints": json.dumps(r["constraints"], sort_keys=True),
                         "seed": r["seed"], "acc": a})
    return rows


def cell_disp(rows, ds):
    """Across-seed dispersion per (rule, condition, attack, schedule)."""
    sub = [r for r in rows if r["dataset"] == ds]
    key = lambda r: (r["defense"], r["constraints"], r["attack"], r["schedule"])
    out = {}
    for k, g in itertools.groupby(sorted(sub, key=key), key=key):
        g = list(g)
        if len(g) > 1:
            out[k] = st.stdev(x["acc"] for x in g)
    return out


def perm_p(vals, labels):
    a = [v for v, l in zip(vals, labels) if l]
    b = [v for v, l in zip(vals, labels) if not l]
    if len(a) < 1 or len(b) < 1:
        return None
    obs = st.mean(a) - st.mean(b)
    idx = list(range(len(vals)))
    hits = tot = 0
    for c in itertools.combinations(idx, len(a)):
        s = set(c)
        tot += 1
        if (st.mean([vals[i] for i in idx if i in s])
                - st.mean([vals[i] for i in idx if i not in s])) >= obs - 1e-12:
            hits += 1
    return hits / tot


def ratio(D):
    c = [D[k] for k in D if k in CROSS]
    p = [D[k] for k in D if k in PER]
    if len(c) < 2 or len(p) < 2 or st.mean(p) == 0:
        return float("nan"), len(c), len(p)
    return st.mean(c) / st.mean(p), len(c), len(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", default="../manifests/manifest_v3.jsonl")
    ap.add_argument("--v4", default="../manifests/manifest_v4.jsonl")
    ap.add_argument("--results", default="../results")
    ap.add_argument("--statopt", default="../results/statopt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args()

    print("loading...")
    rows = load([args.v3, args.v4], args.results)
    print(f"  {len(rows)} completed runs")
    present = sorted({r["defense"] for r in rows})
    print(f"  rules present: {len(present)}")
    missing = [d for d in ALL if d not in present]
    if missing:
        print(f"  MISSING: {missing}")
    n_c = len([d for d in present if d in CROSS])
    n_p = len([d for d in present if d in PER])
    print(f"  split: {n_c} cross-round vs {n_p} per-round")
    print(f"  permutation floor: {1/math.comb(n_c+n_p, n_c):.4f}")

    summary = {}
    random.seed(0)

    for ds in ("femnist", "har"):
        print(f"\n{'='*70}\n{ds.upper()}\n{'='*70}")
        d = cell_disp(rows, ds)
        if not d:
            print("  no data")
            continue
        agg = collections.defaultdict(list)
        for k, v in d.items():
            agg[k[0]].append(v)
        D = {r: st.mean(v) for r, v in agg.items()}
        A = {r: st.mean(x["acc"] for x in rows
                        if x["dataset"] == ds and x["defense"] == r) for r in D}

        print(f"\n  {'rule':19s} {'mean acc':>9s} {'dispersion':>11s}  class")
        for r in sorted(D, key=lambda x: -D[x]):
            print(f"  {r:19s} {A[r]:9.4f} {D[r]:11.5f}  "
                  f"{'CROSS' if r in CROSS else 'per'}")

        R, nc, npr = ratio(D)
        o = list(D)
        p = perm_p([math.log(max(D[r], 1e-9)) for r in o], [r in CROSS for r in o])
        cm = st.mean([D[r] for r in D if r in CROSS])
        pm = st.mean([D[r] for r in D if r in PER])
        print(f"\n  cross-round mean {cm:.5f}   per-round mean {pm:.5f}")
        print(f"  R = {R:.2f}   permutation p = {p:.4f}   ({nc} vs {npr})")

        # bootstrap
        b = []
        for _ in range(args.boot):
            Db = {r: st.mean(random.choices(v, k=len(v))) for r, v in agg.items()}
            rb, _, _ = ratio(Db)
            if rb == rb:
                b.append(rb)
        b.sort()
        lo, hi = b[int(.025 * len(b))], b[int(.975 * len(b))]
        print(f"  bootstrap 95% CI: [{lo:.2f}, {hi:.2f}]")

        # leave one out
        pmv = st.mean([D[r] for r in D if r in PER])
        loo = [st.mean([D[r] for r in D if r in CROSS and r != dr]) / pmv
               for dr in D if dr in CROSS]
        print(f"  leave-one-out: {min(loo):.2f} to {max(loo):.2f}")

        # accuracy vs dispersion
        xs = [A[r] for r in o]
        ys = [D[r] for r in o]
        mx, my = st.mean(xs), st.mean(ys)
        num = sum((a - mx) * (c - my) for a, c in zip(xs, ys))
        den = math.sqrt(sum((a - mx) ** 2 for a in xs)
                        * sum((c - my) ** 2 for c in ys))
        print(f"  r(accuracy, dispersion) = {num/den:+.3f}")

        # per condition
        conds = sorted({k[1] for k in d})
        nsig = clean = 0
        Rs = []
        for cd in conds:
            m = collections.defaultdict(list)
            for k, v in d.items():
                if k[1] == cd:
                    m[k[0]].append(v)
            mm = {r: st.mean(v) for r, v in m.items()}
            if len(mm) < len(present):
                continue
            oo = list(mm)
            rr, _, _ = ratio(mm)
            Rs.append(rr)
            pp = perm_p([math.log(max(mm[r], 1e-9)) for r in oo],
                        [r in CROSS for r in oo])
            if pp is not None and pp < 0.05:
                nsig += 1
            cc = [mm[r] for r in oo if r in CROSS]
            pr = [mm[r] for r in oo if r in PER]
            if cc and pr and min(cc) > max(pr):
                clean += 1
        if Rs:
            print(f"\n  per-condition over {len(Rs)} conditions:")
            print(f"    significant at p<0.05 : {nsig}/{len(Rs)}")
            print(f"    clean class separation: {clean}/{len(Rs)}")
            print(f"    median R {st.median(Rs):.2f}, range {min(Rs):.2f} to {max(Rs):.2f}")
            print(f"    all above 1: {all(x > 1 for x in Rs)}")
        summary[ds] = {"R": R, "p": p, "ci": [lo, hi], "n_cross": nc,
                       "n_per": npr, "sig": nsig, "clean": clean,
                       "n_cond": len(Rs)}

    # ---- model poisoning -------------------------------------------------
    print(f"\n{'='*70}\nMODEL POISONING (Stat-Opt)\n{'='*70}")
    for ds, pre in (("har", "har"), ("femnist", "fem")):
        D, A = {}, {}
        for dfn in ALL:
            v = [json.load(open(f))["final_accuracy"]
                 for f in glob.glob(f"{args.statopt}/{pre}_{dfn}_s*/metrics.json")]
            if len(v) > 1:
                D[dfn] = st.stdev(v)
                A[dfn] = st.mean(v)
        if not D:
            print(f"  {ds}: no Stat-Opt runs")
            continue
        fl = FLOOR[ds]
        coll = sorted(x for x in A if A[x] < fl)
        keep = {k: v for k, v in D.items() if k not in coll}
        print(f"\n  {ds}: {len(D)} rules with results, {len(coll)} collapsed")
        if coll:
            print(f"    collapsed: {', '.join(coll)}")
        print(f"    cross-round failed {len([x for x in coll if x in CROSS])}"
              f"/{len([x for x in D if x in CROSS])}, "
              f"per-round failed {len([x for x in coll if x in PER])}"
              f"/{len([x for x in D if x in PER])}")
        rr, nc2, np2 = ratio(keep)
        if rr == rr:
            print(f"    R = {rr:.2f}  ({nc2} vs {np2} surviving)")
        else:
            print(f"    R undefined ({nc2} cross, {np2} per survive)")
        if [x for x in A if x in CROSS] and [x for x in A if x in PER]:
            print(f"    mean acc: cross {st.mean([A[k] for k in A if k in CROSS]):.4f}"
                  f"  per {st.mean([A[k] for k in A if k in PER]):.4f}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(summary, open(args.out + "_summary.json", "w"), indent=2)
        print(f"\nwrote {args.out}_summary.json")


if __name__ == "__main__":
    main()
