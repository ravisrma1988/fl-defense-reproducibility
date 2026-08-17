#!/usr/bin/env python3
"""
generate_manifest_v4.py -- extends the design to two further cross-round rules.

WHY
The mechanism comparison currently rests on three cross-round rules against
seven per-round ones. That split gives the exact permutation test only
C(10,3) = 120 arrangements, so it cannot return a p value below 0.0083 whatever
the effect size, and the observed HAR result of 0.0333 is the fourth best of
those 120. Moving to five against seven gives C(12,5) = 792 arrangements and a
floor of 0.0013.

The two rules added are fldetector_full, which is FLDetector with the published
L-BFGS curvature estimate rather than the linear extrapolation already present,
and reputation, which carries a single accumulated scalar per client. They were
chosen to differ in how much state they carry, so that the group is not three
variants of one idea. Including both FLDetector variants also allows the
simplified and faithful implementations to be compared on identical runs, which
addresses a limitation disclosed in Section 4.3.

DESIGN
Identical to v3 in every other respect: 18 conditions, 2 attacks, 2 schedules,
8 seeds, 2 domains. 2 x 18 x 2 x 2 x 8 x 2 = 2,304 runs.

Run identity hashes the configuration and the code version, so these rows
cannot collide with v3 rows and the two campaigns cannot be silently mixed.

    python3 generate_manifest_v4.py --check
    python3 generate_manifest_v4.py --out ../manifests/manifest_v4.jsonl
"""
import argparse
import hashlib
import itertools
import json
import os

NEW_RULES = ["fldetector_full", "reputation"]
ATTACKS = ["label_flip", "backdoor"]
SCHEDULES = ["constant", "gradual"]
SEEDS = list(range(8))
SEVERITIES = ["low", "medium", "high"]
TYPES = ["dropout", "bandwidth", "heterogeneity"]

COMBINED = [
    {"dropout": "low", "bandwidth": "low", "heterogeneity": "low"},
    {"dropout": "low", "bandwidth": "low", "heterogeneity": "high"},
    {"dropout": "low", "bandwidth": "high", "heterogeneity": "low"},
    {"dropout": "high", "bandwidth": "low", "heterogeneity": "low"},
    {"dropout": "high", "bandwidth": "high", "heterogeneity": "low"},
    {"dropout": "high", "bandwidth": "high", "heterogeneity": "high"},
    {"dropout": "medium", "bandwidth": "medium", "heterogeneity": "medium"},
    {"dropout": "medium", "bandwidth": "medium", "heterogeneity": "high"},
]

PARAMS = {
    "femnist": {"rounds": 400, "clients_per_round": 30, "local_epochs": 2,
                "lr": 0.03, "eval_every": 20, "server_clients": 5},
    "har": {"rounds": 150, "clients_per_round": 20, "local_epochs": 2,
            "lr": 0.01, "eval_every": 10, "server_clients": 1,
            "backdoor_trigger_value": 0.5},
}


def conditions():
    out = [{}]
    for t in TYPES:
        for s in SEVERITIES:
            out.append({t: s})
    out.extend(COMBINED)
    return out


def phase_of(c):
    if not c:
        return "v4_clean"
    return "v4_single" if len(c) == 1 else "v4_combined"


def run_id(row, code_version):
    key = json.dumps({k: row[k] for k in
                      ("dataset", "defense", "constraints", "attack",
                       "schedule", "seed", "params")},
                     sort_keys=True) + "|" + code_version
    return hashlib.sha256(key.encode()).hexdigest()[:10]


def build(code_version):
    rows = []
    for ds, defense, cond, atk, sch, seed in itertools.product(
            ["femnist", "har"], NEW_RULES, conditions(), ATTACKS, SCHEDULES, SEEDS):
        row = {
            "dataset": ds,
            "defense": defense,
            "mechanism": "cross_round",
            "constraints": cond,
            "attack": atk,
            "schedule": sch,
            "seed": seed,
            "phase": phase_of(cond),
            "params": PARAMS[ds],
            "status": "pending",
            "attempts": 0,
        }
        row["run_id"] = run_id(row, code_version)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../manifests/manifest_v4.jsonl")
    ap.add_argument("--code-version", default=None,
                    help="defaults to a hash of train_fl.py")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--v3", default="../manifests/manifest_v3.jsonl")
    args = ap.parse_args()

    cv = args.code_version
    if cv is None:
        src = open("train_fl.py", "rb").read()
        cv = hashlib.sha256(src).hexdigest()[:12]
    print(f"code_version: {cv}")

    rows = build(cv)
    print(f"rows: {len(rows)}")

    # every cell must hold exactly eight seeds
    cells = {}
    for r in rows:
        k = (r["dataset"], r["defense"], json.dumps(r["constraints"], sort_keys=True),
             r["attack"], r["schedule"])
        cells[k] = cells.get(k, 0) + 1
    sizes = sorted(set(cells.values()))
    print(f"cells: {len(cells)}  seeds per cell: {sizes}")
    assert sizes == [8], f"unbalanced design: {sizes}"

    ids = [r["run_id"] for r in rows]
    assert len(set(ids)) == len(ids), "run_id collision within v4"
    print("no internal collisions")

    if os.path.exists(args.v3):
        v3 = {json.loads(l)["run_id"] for l in open(args.v3) if l.strip()}
        overlap = v3 & set(ids)
        print(f"collisions with v3: {len(overlap)}")
        assert not overlap, "v4 run_ids collide with v3"

    for ds in ("femnist", "har"):
        n = sum(1 for r in rows if r["dataset"] == ds)
        print(f"  {ds}: {n} runs")
    for ph in ("v4_clean", "v4_single", "v4_combined"):
        n = sum(1 for r in rows if r["phase"] == ph)
        print(f"  {ph}: {n} runs")

    if args.check:
        print("\n--check: design valid, nothing written")
        return 0

    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
