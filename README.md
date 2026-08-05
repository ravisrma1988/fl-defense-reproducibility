# Reproducibility as a Reliability Criterion for Byzantine-Robust Federated Learning

Code and data for the paper of the same name, submitted to the *Journal of
Network and Computer Applications*.

## What this measures

Byzantine-robust aggregation rules are usually compared on mean accuracy. A
federated system is deployed once, not averaged over repeated runs, so the
spread of outcomes across otherwise identical runs matters as much as the mean.
This study measures that spread, and finds it is predicted by the structure of
the aggregation rule.

Rules that compute a statistic over the current round alone (median, trimmed
mean, Krum, Bulyan, geometric median, centered clipping) show across-seed
dispersion near zero. Rules that carry evidence between rounds (FoolsGold,
FLTrust, FLDetector, a sign-agreement learning rate) show 2.8 to 4.9 times as
much. The gap is significant in 34 of 36 dataset-condition pairs and points
the same way in all 36.

## Experimental campaigns

| Campaign | Runs | GPU-hours | Purpose |
|---|---|---|---|
| Main sweep | 11,520 | 1,643 | dispersion across 10 rules, 2 domains, 18 conditions, 8 seeds |
| Hardware control | 100 | 12 | non-determinism floor at fixed seed |
| FEMNIST participation | 320 | 110 | tests the staleness explanation |
| HAR participation (label-flip) | 320 | 7 | replicates the participation test |
| HAR participation (backdoor) | 320 | 7 | replicates under a second attack |
| **Total** | **12,580** | **1,779** | |

Executed on a single NVIDIA B200 MIG slice (45 GB, 30 SMs).

## Repository layout
## Data

`analysis/main.csv` holds one row per run of the main sweep, with dataset,
rule, mechanism class, attack, schedule, seed, constraint configuration, final
accuracy and attack success rate. Every number in the paper derives from these
three CSVs, and `src/analyze_mechanism.py` reproduces the analysis from them.

Per-round training histories for all 12,580 runs are too large for this
repository and are archived separately (see below).

## Reproducing the analysis

```bash
pip install torch numpy matplotlib
python3 src/analyze_mechanism.py --out analysis/mechanism
python3 src/nondeterminism_report.py
python3 src/participation_report.py
```

## Reproducing the sweep

```bash
python3 src/generate_manifest_v3.py --check          # verify the design
python3 src/generate_manifest_v3.py --out manifests/manifest_v3.jsonl
bash src/run_parallel.sh 12 manifests/manifest_v3.jsonl "v3_clean,v3_single,v3_combined"
```

Run identity is a hash of the full configuration including the code version,
so interrupted sweeps resume without recomputation and runs made under
different code cannot be silently mixed.

## Datasets

Neither dataset is redistributed here.

- **FEMNIST** via the [LEAF](https://leaf.cmu.edu/) benchmark, derived from EMNIST.
- **UCI HAR**: Human Activity Recognition Using Smartphones, UCI Machine
  Learning Repository.

## Notes on the implementations

FoolsGold, FLTrust and FLDetector are simplified relative to their published
forms. FoolsGold omits pardoning and logit reweighting; FLDetector replaces
Hessian-based trajectory prediction with linear extrapolation; FLTrust draws
its root set from clients withheld from the federation. All three preserve the
property under study, namely that the rule carries state between rounds.
Section 4.3 of the paper documents each deviation.

## Citation

```bibtex
@article{sharma2026reproducibility,
  author  = {Sharma, Ravi},
  title   = {Reproducibility as a Reliability Criterion for Byzantine-Robust
             Federated Learning},
  journal = {Journal of Network and Computer Applications},
  year    = {2026},
  note    = {Under review}
}
```

## License

Code released under the MIT License. See `LICENSE`.
