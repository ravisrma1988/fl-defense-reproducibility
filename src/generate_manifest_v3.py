"""
generate_manifest_v3.py -- the variance-focused sweep.

WHAT CHANGED FROM v1 AND WHY
----------------------------
The v1 analysis had two defects and one dead end.

Defect 1: quantize_update() used a single global max-abs scale. Per-layer
gradient magnitudes in the FEMNIST CNN differ by ~3 orders of magnitude, so
that zeroed ~96% of coordinates at 6 bits, collapsed 8/17 FEMNIST conditions
to chance, and corrupted the cosine signal that Krum, FoolsGold and FLTrust
depend on. Fixed by bucketed scaling.

Defect 2: tied accuracies in collapsed conditions were sorted by dict
insertion order, manufacturing rank orderings out of nothing. The per-seed
"agreement" check then agreed on those artifacts. Fixed by tie tolerance.

Dead end: the original headline (clean rank predicts rank volatility) is
computed over one point per defense. At n=6 the exact permutation test gave
p=0.058 on HAR and p=0.867 on FEMNIST. No amount of compute fixes that, and a
separability probe showed only 24-51% of defense pairs are orderable above
seed noise at all.

WHAT REPLACED IT
----------------
A probe over 10 defenses x 3 seeds found that rules depending on cross-round
evidence (FLDetector, FoolsGold, FLTrust, robust LR) have ~9.9x the
across-seed variance of pure per-round statistics (median, trimmed mean, Krum,
Bulyan, geometric median, centered clipping), with no overlap between the two
groups, and r(mean accuracy, seed SD) = -0.943 at exact permutation p = 0.0002.

Seed variance is therefore the OUTCOME, not a nuisance. That drives the design:
  - 8 seeds, because an SD estimated from 3 seeds has a 95% CI spanning
    0.52x to 6.28x the truth, while 8 seeds narrows it to 0.66x-2.04x.
  - Both schedules retained. The gradual schedule is where history-based rules
    should look BEST, since they get a clean early trajectory. Keeping it is
    the strongest available test of our own claim.
  - 30 clients per round on FEMNIST. Full participation is unrealistic for
    edge federation and 2.8x more expensive. Partial participation is also the
    mechanism that exposes the effect, since a client now appears in ~1/3 of
    rounds and histories go stale.
  - 400 rounds on FEMNIST. Tuning showed no setting plateaus by 300; lr=0.03,
    E=2 reaches 98.3% of peak by 400.
  - HAR backdoor trigger 0.5 instead of 3.0. At 3.0 the trigger sits far
    outside the ~[-1,1] feature range and ASR pinned at 1.000 for 7 of 10
    defenses, making the metric useless. At 0.5, 0/6 saturate and the spread
    is 0.909.

Usage:
    python3 generate_manifest_v3.py --check
    python3 generate_manifest_v3.py --out ../manifests/manifest_v3.jsonl
"""

import argparse
import csv
import hashlib
import json
import os

DEFENSES = [
    # per-round robust statistics
    "median", "trimmed_mean", "krum", "bulyan", "geometric_median",
    "centered_clipping",
    # rules using cross-round evidence
    "foolsgold", "fltrust", "fldetector", "robust_lr",
]
MECHANISM = {
    "median": "per_round", "trimmed_mean": "per_round", "krum": "per_round",
    "bulyan": "per_round", "geometric_median": "per_round",
    "centered_clipping": "per_round",
    "foolsgold": "cross_round", "fltrust": "cross_round",
    "fldetector": "cross_round", "robust_lr": "cross_round",
}

SCHEDULES = ["gradual", "constant"]
ATTACKS = ["label_flip", "backdoor"]
SEEDS = list(range(8))
DATASETS = ["femnist", "har"]
SEVERITIES = ["low", "medium", "high"]
CONSTRAINTS = ["dropout", "bandwidth", "heterogeneity"]

COMBINED = [
    {"dropout": "low", "bandwidth": "low", "heterogeneity": "low"},
    {"dropout": "high", "bandwidth": "high", "heterogeneity": "high"},
    {"dropout": "medium", "bandwidth": "medium", "heterogeneity": "medium"},
    {"dropout": "high", "bandwidth": "low", "heterogeneity": "low"},
    {"dropout": "low", "bandwidth": "high", "heterogeneity": "low"},
    {"dropout": "low", "bandwidth": "low", "heterogeneity": "high"},
    {"dropout": "high", "bandwidth": "high", "heterogeneity": "low"},
    {"dropout": "medium", "bandwidth": "medium", "heterogeneity": "high"},
]

PARAMS = {
    "femnist": {"rounds": 400, "clients_per_round": 30, "local_epochs": 2,
                "lr": 0.03, "eval_every": 20, "server_clients": 5},
    "har": {"rounds": 150, "clients_per_round": 20, "local_epochs": 2,
            "lr": 0.01, "eval_every": 10, "server_clients": 1,
            "backdoor_trigger_value": 0.5},
}

CODE_VERSION = "v3"


def make_run_id(config):
    return hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]


def conditions():
    """One clean cell, nine single-constraint cells, eight combined = 18."""
    out = [("clean", {})]
    for c in CONSTRAINTS:
        for s in SEVERITIES:
            out.append(("single", {c: s}))
    for combo in COMBINED:
        out.append(("combined", dict(combo)))
    return out


def build():
    rows = []
    for ds in DATASETS:
        for ctype, constraints in conditions():
            for d in DEFENSES:
                for sch in SCHEDULES:
                    for atk in ATTACKS:
                        for seed in SEEDS:
                            r = {
                                "phase": f"v3_{ctype}",
                                "defense": d,
                                "mechanism": MECHANISM[d],
                                "schedule": sch,
                                "attack": atk,
                                "dataset": ds,
                                "seed": seed,
                                "constraints": constraints,
                                "params": dict(PARAMS[ds]),
                                "code_version": CODE_VERSION,
                            }
                            r["run_id"] = make_run_id(r)
                            r["status"] = "pending"
                            r["attempts"] = 0
                            r["duration_sec"] = None
                            rows.append(r)
    return rows


def report(rows, old, results):
    ids = [r["run_id"] for r in rows]
    print(f"generated {len(rows)} rows, {len(set(ids))} unique run_ids")
    if len(ids) != len(set(ids)):
        print("  FATAL: run_id collision within the manifest")
        return False

    n_cond = len(conditions())
    expect = len(DATASETS) * n_cond * len(DEFENSES) * len(SCHEDULES) * len(ATTACKS) * len(SEEDS)
    print(f"  design: {len(DATASETS)} datasets x {n_cond} conditions x "
          f"{len(DEFENSES)} defenses x {len(SCHEDULES)} schedules x "
          f"{len(ATTACKS)} attacks x {len(SEEDS)} seeds = {expect}")
    if expect != len(rows):
        print("  FATAL: row count does not match the design")
        return False

    for ds in DATASETS:
        sub = [r for r in rows if r["dataset"] == ds]
        print(f"  {ds:8s} {len(sub):6d} runs")
    for m in ("per_round", "cross_round"):
        n = len([r for r in rows if r["mechanism"] == m])
        k = len([d for d in DEFENSES if MECHANISM[d] == m])
        print(f"  {m:12s} {k} defenses, {n} runs")

    # every cell must have exactly len(SEEDS) runs, or variance is unestimable
    cells = {}
    for r in rows:
        key = (r["dataset"], r["defense"], json.dumps(r["constraints"], sort_keys=True),
               r["attack"], r["schedule"])
        cells[key] = cells.get(key, 0) + 1
    sizes = set(cells.values())
    print(f"  runs per cell: {sorted(sizes)} "
          f"({'OK' if sizes == {len(SEEDS)} else 'FATAL: unbalanced'})")
    if sizes != {len(SEEDS)}:
        return False
    print(f"  cells: {len(cells)} (each gives one SD estimate from {len(SEEDS)} seeds)")

    if old and os.path.exists(old):
        prev = {json.loads(l)["run_id"] for l in open(old) if l.strip()}
        print(f"  collisions with old manifest: {len(set(ids) & prev)}")
    if results and os.path.isdir(results):
        print(f"  run_ids with existing result dirs: "
              f"{len(set(ids) & set(os.listdir(results)))}")

    fem = len([r for r in rows if r["dataset"] == "femnist"])
    har = len(rows) - fem
    # calibrated on v1: 638s/run at 300 rounds, 100 cpr; 126s/run HAR
    fs = 638 * (400 / 300) * (30 / 100)
    hs = 126 * (150 / 300) * (20 / 21)
    hours = (fem * fs + har * hs) / 3600
    print(f"  estimated cost: {hours:.0f} GPU-hours serial")
    for w in (12, 18, 24):
        print(f"    at {w:2d} workers: {hours/w/24:.2f} days")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../manifests/manifest_v3.jsonl")
    ap.add_argument("--old", default="../manifests/manifest.jsonl")
    ap.add_argument("--results", default="../results")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    rows = build()
    if not report(rows, args.old, args.results):
        return 1
    if args.check:
        print("\ncheck only, nothing written")
        return 0

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(args.out.replace(".jsonl", ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "phase", "dataset", "defense", "mechanism",
                    "schedule", "attack", "seed", "constraints"])
        for r in rows:
            w.writerow([r["run_id"], r["phase"], r["dataset"], r["defense"],
                        r["mechanism"], r["schedule"], r["attack"], r["seed"],
                        ";".join(f"{k}={v}" for k, v in sorted(r["constraints"].items()))])
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
