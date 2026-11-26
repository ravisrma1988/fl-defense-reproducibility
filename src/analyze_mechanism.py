#!/usr/bin/env python3
# LEGACY SCRIPT, kept for provenance: it uses the earlier ten-rule classification (robust LR and FLTrust as cross-round) and the original result tree.
# To reproduce the numbers of the article from the published CSVs, run: python3 src/reproduce_paper.py --check
"""
analyze_mechanism.py -- tests the paper's central claim on completed data.

CLAIM: aggregation rules that depend on cross-round evidence (update
histories, a trust root, accumulated sign agreement) are markedly less
reproducible across seeds than rules that are pure per-round statistics.

Origin: a 3-seed probe on HAR clean-condition data found the four cross-round
rules had ~9.9x the across-seed SD of the six per-round rules, with no overlap
between groups, and r(mean accuracy, seed SD) = -0.943 (exact permutation
p = 0.0002). That was one dataset, one condition, three seeds.

This tests it properly: 8 seeds, 18 conditions, both attacks, both schedules,
on whichever datasets have completed.

Reported per (dataset, condition):
  - per-defense across-seed SD of final accuracy
  - group means for cross-round vs per-round
  - exact permutation test on the difference in group mean log-SD
  - r(mean accuracy, seed SD) with its own exact permutation p

Nothing here assumes the claim is true. If it fails, it says so.

    python3 analyze_mechanism.py
    python3 analyze_mechanism.py --dataset femnist --out ../analysis/mech
"""
import argparse
import collections
import itertools
import json
import math
import os
import statistics as st

CROSS_ROUND = {"foolsgold", "fltrust", "fldetector", "robust_lr"}
PER_ROUND = {"median", "trimmed_mean", "krum", "bulyan",
             "geometric_median", "centered_clipping"}


def load(manifest, results):
    rows = [json.loads(l) for l in open(manifest) if l.strip()]
    out = []
    for r in rows:
        if r["status"] != "done":
            continue
        f = os.path.join(results, r["run_id"], "metrics.json")
        if not os.path.exists(f):
            continue
        try:
            m = json.load(open(f))
        except Exception:
            continue
        out.append({
            "dataset": r["dataset"], "defense": r["defense"], "seed": r["seed"],
            "attack": r["attack"], "schedule": r["schedule"],
            "cond": json.dumps(r["constraints"], sort_keys=True),
            "phase": r["phase"],
            "acc": m.get("final_accuracy"),
            "asr": m.get("final_attack_success_rate"),
        })
    return out


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den if den else 0.0


def perm_p_corr(x, y):
    """Exact two-sided permutation p for a correlation over <=10 points."""
    obs = pearson(x, y)
    if len(x) > 9:
        return obs, None
    hits = tot = 0
    for p in itertools.permutations(x):
        tot += 1
        if abs(pearson(list(p), y)) >= abs(obs) - 1e-12:
            hits += 1
    return obs, hits / tot


def perm_p_groups(vals, labels, n_iter=200000):
    """Permutation p for the difference in group means (one-sided:
    cross_round > per_round). Exact when the split is small enough."""
    a = [v for v, l in zip(vals, labels) if l == "cross"]
    b = [v for v, l in zip(vals, labels) if l == "per"]
    if not a or not b:
        return None, None
    obs = st.mean(a) - st.mean(b)
    n, k = len(vals), len(a)
    idxs = list(range(n))
    combos = list(itertools.combinations(idxs, k))
    hits = 0
    for c in combos:
        s = set(c)
        ga = [vals[i] for i in idxs if i in s]
        gb = [vals[i] for i in idxs if i not in s]
        if st.mean(ga) - st.mean(gb) >= obs - 1e-12:
            hits += 1
    return obs, hits / len(combos)


def analyse_cell(recs, label, verbose=True):
    """recs: all runs for one (dataset, condition). Returns a summary dict."""
    by_def = collections.defaultdict(list)
    for r in recs:
        if r["acc"] is not None:
            by_def[r["defense"]].append(r["acc"])
    defs = sorted(by_def)
    if len(defs) < 6:
        return None

    sd = {}
    mean = {}
    for d in defs:
        v = by_def[d]
        if len(v) < 2:
            continue
        sd[d] = st.stdev(v)
        mean[d] = st.mean(v)
    if len(sd) < 6:
        return None

    order = sorted(sd, key=lambda d: -sd[d])
    labels = ["cross" if d in CROSS_ROUND else "per" for d in order]
    logsd = [math.log(max(sd[d], 1e-9)) for d in order]

    diff, p_group = perm_p_groups(logsd, labels)
    ms = [mean[d] for d in order]
    sds = [sd[d] for d in order]
    r_acc_sd, p_corr = perm_p_corr(ms, sds)

    cross = [sd[d] for d in order if d in CROSS_ROUND]
    per = [sd[d] for d in order if d in PER_ROUND]
    ratio = (st.mean(cross) / st.mean(per)) if per and st.mean(per) > 0 else float("nan")

    # separation: does every cross-round rule exceed every per-round rule?
    clean_split = bool(cross and per and min(cross) > max(per))

    if verbose:
        print(f"\n--- {label}  (n runs per defense: "
              f"{sorted({len(v) for v in by_def.values()})}) ---")
        print(f"  {'defense':19s} {'mean acc':>9s} {'seed SD':>9s}  class")
        for d in order:
            cls = "CROSS" if d in CROSS_ROUND else "per"
            print(f"  {d:19s} {mean[d]:9.4f} {sd[d]:9.4f}  {cls}")
        print(f"  cross-round mean SD = {st.mean(cross):.4f}   "
              f"per-round mean SD = {st.mean(per):.4f}   ratio = {ratio:.1f}x")
        print(f"  clean separation (all cross > all per): {clean_split}")
        print(f"  permutation p (cross > per): "
              f"{p_group:.4f}" if p_group is not None else "  n/a")
        print(f"  r(mean acc, seed SD) = {r_acc_sd:+.3f}"
              + (f"  exact p = {p_corr:.4f}" if p_corr is not None else ""))

    return {"label": label, "ratio": ratio, "p_group": p_group,
            "clean_split": clean_split, "r_acc_sd": r_acc_sd, "p_corr": p_corr,
            "cross_sd": st.mean(cross), "per_sd": st.mean(per)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="../manifests/manifest_v3.jsonl")
    ap.add_argument("--results", default="../results")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    recs = load(args.manifest, args.results)
    if args.dataset:
        recs = [r for r in recs if r["dataset"] == args.dataset]
    print(f"loaded {len(recs)} completed runs")
    dsets = sorted({r["dataset"] for r in recs})
    print(f"datasets: {dsets}")

    summaries = []
    for ds in dsets:
        sub = [r for r in recs if r["dataset"] == ds]

        # 1. pooled across all conditions
        s = analyse_cell(sub, f"{ds}  ALL CONDITIONS POOLED",
                         verbose=not args.quiet)
        if s:
            summaries.append(s)

        # 2. per condition
        conds = sorted({r["cond"] for r in sub})
        per_cond = []
        for c in conds:
            cc = [r for r in sub if r["cond"] == c]
            lbl = f"{ds}  {c if c != '{}' else 'clean'}"
            s = analyse_cell(cc, lbl, verbose=not args.quiet)
            if s:
                per_cond.append(s)
                summaries.append(s)

        # 3. how often does it hold?
        if per_cond:
            print(f"\n===== {ds}: replication across {len(per_cond)} conditions =====")
            n_split = sum(1 for s in per_cond if s["clean_split"])
            n_sig = sum(1 for s in per_cond
                        if s["p_group"] is not None and s["p_group"] < 0.05)
            n_neg = sum(1 for s in per_cond if s["r_acc_sd"] < 0)
            ratios = [s["ratio"] for s in per_cond if not math.isnan(s["ratio"])]
            print(f"  clean group separation:      {n_split}/{len(per_cond)}")
            print(f"  permutation p < 0.05:        {n_sig}/{len(per_cond)}")
            print(f"  r(acc, SD) negative:         {n_neg}/{len(per_cond)}")
            if ratios:
                print(f"  variance ratio: median {st.median(ratios):.1f}x, "
                      f"range {min(ratios):.1f}-{max(ratios):.1f}x")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out + "_summary.json", "w") as f:
            json.dump(summaries, f, indent=2)
        print(f"\nwrote {args.out}_summary.json")


if __name__ == "__main__":
    main()
