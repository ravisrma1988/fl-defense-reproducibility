# Reproducibility as a Reliability Criterion for Byzantine-Robust Federated Learning

Code and data for the paper of the same name, under review at *Computers &
Security*.

## What this measures

Byzantine-robust aggregation rules are usually compared on the accuracy they
attain under attack. A federated system is deployed once, not averaged over
repeated runs, so the spread of outcomes across otherwise identical runs
matters as much as the mean. This study measures that spread, and finds it is
predicted by the structure of the aggregation rule.

Rules that compute a statistic over the current round alone (median, trimmed
mean, Krum, Bulyan, geometric median, centered clipping) show across-seed
dispersion near zero. Rules that carry evidence between rounds (FoolsGold,
FLTrust, FLDetector, a sign-agreement learning rate) show 2.8 to 4.9 times as
much. The gap is significant in 34 of 36 dataset-condition pairs and points
the same way in all 36.

A hundred fixed-seed runs place the hardware non-determinism floor at zero on
one domain, so the effect is seed sensitivity rather than floating-point
variation. A model poisoning campaign shows the gap persisting where it can be
measured, and reveals that three of the four cross-round rules fail outright
against fabricated updates. A participation study refutes the obvious
explanation, since the gap widens rather than narrows as participation rises.

## Experimental campaigns

| Campaign | Runs | GPU-hours | Purpose |
|---|---|---|---|
| Main sweep | 11,520 | 1,643 | dispersion across 10 rules, 2 domains, 18 conditions, 8 seeds |
| Hardware control | 100 | 12 | non-determinism floor at fixed seed |
| FEMNIST participation | 320 | 110 | tests the staleness explanation |
| HAR participation (label-flip) | 320 | 7 | replicates the participation test |
| HAR participation (backdoor) | 320 | 7 | replicates under a second attack |
| Model poisoning | 160 | 16 | tests whether the gap needs weak attacks |
| **Total** | **12,740** | **1,795** | |

A further 145 GPU-hours went on pilot, tuning and calibration runs, including
a sixty-run sweep to set the model poisoning strength. Those informed the
design and are not analysed as findings.

Executed on a single NVIDIA B200 MIG slice (45 GB, 30 SMs).

## Repository layout

```
src/          simulator, aggregation rules, orchestration, analysis
manifests/    the full 11,520-row experiment manifest
analysis/     per-run results as CSV
figures/      figure generation
```

## Data

`analysis/main.csv` holds one row per run of the main sweep, with dataset,
rule, mechanism class, attack, schedule, seed, constraint configuration, final
accuracy and attack success rate. `analysis/nondet.csv` holds the hardware
control, `analysis/participation.csv` the participation studies, and
`analysis/statopt.csv` the model poisoning campaign. Every number in the paper
derives from these four files.

Per-round training histories for all 12,740 runs are too large for this
repository and are archived separately.

## Reproducing the analysis

```bash
pip install torch numpy matplotlib
python3 src/analyze_mechanism.py --out analysis/mechanism
python3 src/nondeterminism_report.py
python3 src/participation_report.py
python3 src/statopt_report.py
```

The report scripts expect the original result tree rather than this
repository's CSV layout, so paths need adjusting to run them here.

## Reproducing the sweep

```bash
python3 src/generate_manifest_v3.py --check
python3 src/generate_manifest_v3.py --out manifests/manifest_v3.jsonl
bash src/run_parallel.sh 12 manifests/manifest_v3.jsonl "v3_clean,v3_single,v3_combined"
```

Run identity is a hash of the full configuration including the code version,
so interrupted sweeps resume without recomputation and runs made under
different code cannot be silently mixed.

## Attacks

Three are implemented. Label flipping and backdooring corrupt a malicious
client's local data. Stat-Opt is model poisoning: the client fabricates the
update it submits, returning the negated sign of the benign mean scaled to
match its norm. That scaling is relative rather than absolute, because a sign
vector gives every coordinate the same magnitude while benign coordinates
differ by three orders of magnitude across layers.

## Datasets

Neither dataset is redistributed here.

- **FEMNIST** via the [LEAF](https://leaf.cmu.edu/) benchmark, derived from EMNIST.
- **UCI HAR**: Human Activity Recognition Using Smartphones, UCI Machine
  Learning Repository.

## Notes on the implementations

FoolsGold, FLTrust and FLDetector are simplified relative to their published
forms. FoolsGold omits pardoning and logit reweighting. FLDetector replaces
Hessian-based trajectory prediction with linear extrapolation. FLTrust draws
its root set from clients withheld from the federation. All three preserve the
property under study, namely that the rule carries state between rounds.
Section 4.3 of the paper documents each deviation.

## Citation

```bibtex
@article{sharma2026reproducibility,
  author  = {Sharma, Ravi and Rathi, Garima and Gupta, Vaishali},
  title   = {Reproducibility as a Reliability Criterion for Byzantine-Robust
             Federated Learning},
  journal = {Computers \& Security},
  year    = {2026},
  note    = {Under review}
}
```

## License

Code released under the MIT License. See `LICENSE`.
