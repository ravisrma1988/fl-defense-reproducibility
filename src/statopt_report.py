#!/usr/bin/env python3
# LEGACY SCRIPT, kept for provenance: it uses the earlier ten-rule classification (robust LR and FLTrust as cross-round) and the original result tree.
# To reproduce the numbers of the article from the published CSVs, run: python3 src/reproduce_paper.py --check
"""
statopt_report.py -- does the mechanism-class dispersion gap survive a model
poisoning attack?

Compares the clean-condition dispersion ratio under Stat-Opt against the
label-flip and backdoor results from the main sweep. Three outcomes matter:

  ratio holds or grows -> the finding is not an artefact of weak attacks, and
                          the Khan et al. naivety objection is answered
  ratio shrinks but >1 -> the finding is attack-sensitive; report the range
  ratio drops below 1  -> the finding does not generalise beyond data
                          poisoning, and that must be stated plainly

Prints the verdict rather than leaving it to interpretation.

    python3 statopt_report.py
"""
import collections
import itertools
import json
import math
import os
import statistics as st

OUT = "../results/statopt"
MANIFEST = "../manifests/manifest_v3.jsonl"
RESULTS = "../results"

CROSS = {"foolsgold", "fltrust", "fldetector", "robust_lr"}

# A rule pinned at chance accuracy produces the same result on every seed, so
# its dispersion is zero by construction and is not evidence of reproducibility.
# Such rules must be excluded before any group comparison. Floors are set at
# roughly three times the chance rate for each domain.
FLOOR = {"har": 0.30, "femnist": 0.15}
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


def perm_p(vals, labels):
    a = [v for v, l in zip(vals, labels) if l]
    b = [v for v, l in zip(vals, labels) if not l]
    if not a or not b:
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


def statopt_disp(prefix):
    D, A = {}, {}
    for d in DEFS:
        v = [acc(os.path.join(OUT, f"{prefix}_{d}_s{s}")) for s in range(8)]
        v = [x for x in v if x is not None]
        if len(v) > 1:
            D[d] = st.stdev(v)
            A[d] = st.mean(v)
    return D, A


def baseline_disp(dataset, attack):
    """Clean-condition dispersion from the main sweep, for comparison."""
    if not os.path.exists(MANIFEST):
        return {}
    rows = [json.loads(l) for l in open(MANIFEST) if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        if (r["status"] == "done" and r["dataset"] == dataset
                and not r["constraints"] and r["attack"] == attack
                and r["schedule"] == "constant"):
            a = acc(os.path.join(RESULTS, r["run_id"]))
            if a is not None:
                by[r["defense"]].append(a)
    return {d: st.stdev(v) for d, v in by.items() if len(v) > 1}


def ratio(D, A=None, floor=None):
    """Group dispersion ratio, excluding rules that have collapsed.

    Returns (ratio, n_cross, n_per, collapsed). The ratio is NaN when fewer
    than two rules survive in either group, because a single rule is not a
    group and reporting a ratio over it would be misleading.
    """
    collapsed = []
    if A is not None and floor is not None:
        collapsed = sorted(d for d in A if A[d] < floor)
    keep = {d: v for d, v in D.items() if d not in collapsed}
    c = [keep[d] for d in keep if d in CROSS]
    p = [keep[d] for d in keep if d not in CROSS]
    if len(c) < 2 or len(p) < 2 or st.mean(p) == 0:
        return float("nan"), len(c), len(p), collapsed
    return st.mean(c) / st.mean(p), len(c), len(p), collapsed


results = {}
for ds, prefix in (("har", "har"), ("femnist", "fem")):
    floor = FLOOR[ds]
    print(f"\n{'='*72}\n{ds.upper()} under Stat-Opt  (collapse floor {floor})\n{'='*72}")
    D, A = statopt_disp(prefix)
    if len(D) < 6:
        print(f"  incomplete: {len(D)}/10 defenses have results")
        continue
    print(f"  {'defense':19s} {'mean acc':>9s} {'seed SD':>9s}  class   status")
    for d in sorted(D, key=lambda x: -D[x]):
        bad = "COLLAPSED" if A[d] < floor else ""
        print(f"  {d:19s} {A[d]:9.4f} {D[d]:9.5f}  "
              f"{'CROSS' if d in CROSS else 'per':5s}   {bad}")

    r, nc, npr, collapsed = ratio(D, A, floor)
    if collapsed:
        print(f"\n  {len(collapsed)} rule(s) collapsed and are excluded: "
              f"{', '.join(collapsed)}")
        print(f"  A rule at chance accuracy returns the same value on every")
        print(f"  seed, so its zero dispersion reflects total failure rather")
        print(f"  than reproducibility.")
    print(f"  surviving: {nc} cross-round, {npr} per-round")

    if r == r:
        order = [d for d in D if d not in collapsed]
        p_val = perm_p([math.log(max(D[d], 1e-9)) for d in order],
                       [d in CROSS for d in order])
        print(f"  dispersion ratio R = {r:.2f}   permutation p = {p_val:.4f}")
        results[ds] = ("ratio", r)
    else:
        print(f"  dispersion ratio UNDEFINED: a group of fewer than two rules")
        print(f"  cannot be compared. Report the robustness outcome instead.")
        results[ds] = ("undefined", None)

    # robustness outcome, which is reportable regardless
    cf = [d for d in collapsed if d in CROSS]
    pf = [d for d in collapsed if d not in CROSS]
    print(f"\n  robustness: {len(cf)}/4 cross-round and {len(pf)}/6 per-round "
          f"rules failed under model poisoning")

    print(f"\n  comparison with the main sweep, same condition:")
    for atk in ("label_flip", "backdoor"):
        b = baseline_disp(ds, atk)
        if len(b) >= 6:
            rb, _, _, _ = ratio(b)
            print(f"    {atk:12s} R = {rb:.2f}")
    if r == r:
        print(f"    stat_opt     R = {r:.2f}")
    else:
        print(f"    stat_opt     R = undefined (too few surviving rules)")

print(f"\n{'='*72}\nVERDICT\n{'='*72}")
rat = [v for k, (t, v) in results.items() if t == "ratio"]
und = [k for k, (t, v) in results.items() if t == "undefined"]
if rat and min(rat) > 1.0:
    print("  Where dispersion is measurable, the gap SURVIVES model poisoning.")
    print(f"  Ratio {min(rat):.2f} or better on every domain where enough rules")
    print("  remain to compare. The finding is not an artefact of evaluating")
    print("  only against simplistic data poisoning.")
if und:
    print(f"  On {', '.join(und)} the comparison is UNAVAILABLE rather than")
    print("  reversed, because too few rules survive the attack to form a")
    print("  group. Report the robustness outcome for that domain and state")
    print("  plainly that dispersion could not be assessed there.")
if rat and min(rat) <= 1.0:
    print("  The gap does not survive on at least one domain where it could")
    print("  be measured. That is a genuine limitation.")
