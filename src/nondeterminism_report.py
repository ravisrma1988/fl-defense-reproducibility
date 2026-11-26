#!/usr/bin/env python3
# LEGACY SCRIPT, kept for provenance: it uses the earlier ten-rule classification (robust LR and FLTrust as cross-round) and the original result tree.
# To reproduce the numbers of the article from the published CSVs, run: python3 src/reproduce_paper.py --check
"""
nondeterminism_report.py -- compares the hardware floor against seed variance.

Reads ../results/nondet (identical-seed repeats) and the main manifest
(genuine across-seed variance), and answers three questions:

  1. What is the reproducibility floor, per defense and per dataset?
  2. Does the floor itself differ by mechanism class? (If cross-round rules
     are also more non-deterministic at a FIXED seed, that is a separate and
     arguably more interesting finding than seed sensitivity.)
  3. How much of the observed across-seed SD survives once the floor is
     subtracted? Reported as sqrt(max(0, seed_var - floor_var)).

    python3 nondeterminism_report.py
"""
import collections
import json
import math
import os
import statistics as st

NONDET = "../results/nondet"
MANIFEST = "../manifests/manifest_v3.jsonl"
RESULTS = "../results"

CROSS = {"foolsgold", "fltrust", "fldetector", "robust_lr"}
DEFS = ["median", "trimmed_mean", "krum", "bulyan", "geometric_median",
        "centered_clipping", "foolsgold", "fltrust", "fldetector", "robust_lr"]


def acc(path):
    f = os.path.join(path, "metrics.json")
    if not os.path.exists(f):
        return None
    try:
        return json.load(open(f)).get("final_accuracy")
    except Exception:
        return None


def floor_by_defense(prefix):
    out = {}
    for d in DEFS:
        v = []
        for rep in range(1, 6):
            a = acc(os.path.join(NONDET, f"{prefix}_{d}_r{rep}"))
            if a is not None:
                v.append(a)
        if len(v) >= 2:
            out[d] = (st.stdev(v), st.mean(v), len(v))
    return out


def seed_sd_clean(dataset):
    """Across-seed SD in the clean condition, from the main sweep."""
    rows = [json.loads(l) for l in open(MANIFEST) if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        if (r["status"] == "done" and r["dataset"] == dataset
                and not r["constraints"] and r["attack"] == "label_flip"
                and r["schedule"] == "constant"):
            a = acc(os.path.join(RESULTS, r["run_id"]))
            if a is not None:
                by[r["defense"]].append(a)
    return {d: st.stdev(v) for d, v in by.items() if len(v) > 1}


for ds, prefix in (("har", "har"), ("femnist", "fem")):
    fl = floor_by_defense(prefix)
    if not fl:
        print(f"\n=== {ds}: no control runs found ===")
        continue
    seed = seed_sd_clean(ds)

    print(f"\n{'='*74}")
    print(f"{ds.upper()}  reproducibility floor vs across-seed variance")
    print(f"{'='*74}")
    print(f"{'defense':19s} {'floor SD':>9s} {'seed SD':>9s} {'ratio':>7s} "
          f"{'adjusted':>9s}  class")
    rows_out = []
    for d in sorted(fl, key=lambda x: -fl[x][0]):
        f_sd, f_mean, n = fl[d]
        s_sd = seed.get(d)
        if s_sd is None:
            print(f"{d:19s} {f_sd:9.5f} {'--':>9s} {'--':>7s} {'--':>9s}  "
                  f"{'CROSS' if d in CROSS else 'per'}")
            continue
        ratio = s_sd / f_sd if f_sd > 0 else float("inf")
        adj = math.sqrt(max(0.0, s_sd**2 - f_sd**2))
        print(f"{d:19s} {f_sd:9.5f} {s_sd:9.5f} {ratio:7.1f} {adj:9.5f}  "
              f"{'CROSS' if d in CROSS else 'per'}")
        rows_out.append((d, f_sd, s_sd, adj))

    # does the FLOOR itself split by mechanism class?
    cf = [fl[d][0] for d in fl if d in CROSS]
    pf = [fl[d][0] for d in fl if d not in CROSS]
    if cf and pf:
        print(f"\n  floor, cross-round mean = {st.mean(cf):.5f}")
        print(f"  floor, per-round   mean = {st.mean(pf):.5f}")
        if st.mean(pf) > 0:
            print(f"  floor ratio = {st.mean(cf)/st.mean(pf):.2f}x")
        else:
            print("  floor is ZERO for all defenses: runs are bit-deterministic")
            print("  given a seed, so ALL observed variance is seed sensitivity.")
        if st.mean(pf) > 0 and st.mean(cf) / st.mean(pf) > 1.5:
            print("  NOTE: the hardware floor ITSELF differs by mechanism class.")
            print("  That is a separate finding and must be reported: part of")
            print("  the seed-variance gap is non-determinism, not seed choice.")

    # does the effect survive floor subtraction?
    ca = [a for d, _, _, a in rows_out if d in CROSS]
    pa = [a for d, _, _, a in rows_out if d not in CROSS]
    if ca and pa and st.mean(pa) > 0:
        print(f"\n  AFTER floor subtraction:")
        print(f"    cross-round mean adjusted SD = {st.mean(ca):.5f}")
        print(f"    per-round   mean adjusted SD = {st.mean(pa):.5f}")
        print(f"    ratio = {st.mean(ca)/st.mean(pa):.2f}x")
        print("    -> the claim survives" if st.mean(ca) > st.mean(pa)
              else "    -> WARNING: claim does NOT survive floor subtraction")
