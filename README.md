# Minimal-state reputation aggregation and the reproducibility of Byzantine-robust federated learning under edge constraints

Code and data for the paper of the same name, under review at *Cluster Computing*.

## What this measures

Byzantine-robust aggregation rules are usually compared on the accuracy they
attain under attack. A federated system is deployed once, not averaged over
repeated runs, so the spread of outcomes across otherwise identical runs
matters as much as the mean. This study measures that spread and finds it
differs by the structure of the aggregation rule.

Rules that compute a statistic over the current round alone show a mean
across-seed standard deviation of 0.081 on FEMNIST and 0.039 on UCI HAR. Rules
that carry evidence between rounds show 0.181 and 0.120, giving ratios of 2.23
and 3.06. The difference is significant in 35 of 36 dataset-condition pairs and
all 36 ratios exceed unity, though the two classes overlap at the boundary
rather than partitioning cleanly.

A minimal member of the cross-round class is included deliberately. A
reputation rule holding one accumulated scalar per client matches a rule
holding a full-dimensional running sum for every client to within 0.0022
accuracy on both domains, using 428,350 times less state per client, yet
inherits the full dispersion penalty. Reputation weighting is not itself new;
its reduction to a single scalar is what the comparison requires. Neither the
benefit nor the cost of cross-round aggregation depends on how much state is
carried.

A control of 120 fixed-seed runs places the hardware non-determinism floor at
exactly zero on UCI HAR, so the effect is seed sensitivity rather than
floating-point variation. A model poisoning campaign shows the difference
persisting where it can be measured, and reveals that four of the five
cross-round rules fail outright against fabricated updates on FEMNIST. A
participation study refutes the obvious explanation, since the gap is smallest
where participation is thinnest.

## Aggregation rules

Seven per-round, which recompute from the current round alone:

| Rule | Mechanism |
|---|---|
| Median | coordinate-wise median |
| Trimmed-Mean | discards a fixed fraction per coordinate |
| Krum | selects the single most central update |
| Bulyan | Krum selection followed by a trim |
| Geometric Median | smoothed Weiszfeld iteration |
| Centered Clipping | clips to a radius around the previous aggregate |
| Robust LR | reverses the step where sign agreement is below a threshold |

Five cross-round, which carry state between rounds:

| Rule | State carried |
|---|---|
| FoolsGold | per-client cumulative update sum |
| FLTrust | server-held root reference corpus |
| FLDetector | per-client recent update trajectory |
| FLDetector-L | per-client window of L-BFGS curvature pairs |
| Reputation | one accumulated trust scalar per client |

Note that Robust LR is per-round. It is sometimes described as accumulating a
judgement over training, but the sign count is formed over the current round's
submissions and discarded, both in this implementation and in the published
method.

## Experimental campaigns

| Campaign | Runs | GPU-hours | Purpose |
|---|---|---|---|
| Main sweep, ten rules | 11,520 | 1,643 | dispersion across 18 conditions, 8 seeds |
| Main sweep, two added rules | 2,304 | 294 | raises the permutation floor from 0.008 to 0.001 |
| Hardware control | 120 | 14 | non-determinism floor at fixed seed |
| FEMNIST participation | 320 | 110 | tests the staleness explanation |
| HAR participation (label-flip) | 320 | 7 | replicates the participation test |
| HAR participation (backdoor) | 320 | 7 | replicates under a second attack |
| Model poisoning | 192 | 20 | tests whether the effect needs weak attacks |
| **Total** | **15,096** | **2,095** | |

A further 145 GPU-hours went on pilot, tuning and calibration runs, including a
sixty-run sweep to set the model poisoning strength. Those informed the design
and are not analysed as findings.

Executed on a single NVIDIA B200 MIG slice (45 GB, 30 SMs).

## Repository layout

```
src/          simulator, aggregation rules, orchestration, analysis
manifests/    the v3 and v4 experiment manifests
analysis/     per-run results as CSV
```

## Data

| File | Contents |
|---|---|
| `analysis/main12.csv` | one row per main-sweep run, all twelve rules (13,824 rows) |
| `analysis/statopt12.csv` | model poisoning campaign |
| `analysis/nondet12.csv` | hardware control |
| `analysis/participation.csv` | participation studies |

Every number in the paper derives from these four files. Per-round training
histories are too large for this repository and are archived separately.

## Reproducing the analysis

```bash
pip install torch numpy matplotlib
python3 src/analyze_v4.py
```

`analyze_v4.py` reads both manifests and reports pooled ratios, per-condition
counts, bootstrap intervals, leave-one-out sensitivity and the model poisoning
comparison in one pass. The older per-campaign report scripts expect the
original result tree rather than this repository's CSV layout, so their paths
need adjusting to run here.

## Reproducing the sweep

```bash
python3 src/generate_manifest_v3.py --check
python3 src/generate_manifest_v3.py --out manifests/manifest_v3.jsonl
python3 src/generate_manifest_v4.py --out manifests/manifest_v4.jsonl
```

Run identity is a hash of the full configuration including the code version,
so interrupted sweeps resume without recomputation and runs made under
different code cannot be silently mixed. That property is why the v3 and v4
manifests can be analysed together without collision.

## Attacks

Three are implemented. Label flipping and backdooring corrupt a malicious
client's local data. Stat-Opt is model poisoning: the client fabricates the
update it submits, returning the negated sign of the benign mean scaled to
match its norm. That scaling is relative rather than absolute, because a sign
vector gives every coordinate the same magnitude while benign coordinates
differ by three orders of magnitude across layers, so an absolute strength is
not interpretable.

## Datasets

Neither dataset is redistributed here.

- **FEMNIST** via the [LEAF](https://leaf.cmu.edu/) benchmark, derived from EMNIST.
- **UCI HAR**: Human Activity Recognition Using Smartphones, UCI Machine
  Learning Repository.

## Notes on the implementations

FoolsGold, FLTrust and the first FLDetector variant are simplified relative to
their published forms. FoolsGold omits pardoning and logit reweighting.
FLDetector replaces the Hessian-based trajectory prediction with linear
extrapolation, and the published version is included separately as
FLDetector-L so the effect of that simplification can be measured rather than
argued. FLTrust draws its root set from clients withheld from the federation.
All three preserve the property under study, namely that the rule carries state
between rounds. Section 4.3 of the paper documents each deviation.

## Citation

```bibtex
@article{sharma2026minimalstate,
  author  = {Sharma, Ravi and Rathi, Garima and Gupta, Vaishali},
  title   = {Minimal-state reputation aggregation and the reproducibility of
             Byzantine-robust federated learning under edge constraints},
  journal = {Cluster Computing},
  year    = {2026},
  note    = {Under review}
}
```

## License

Code released under the MIT License. See `LICENSE`.
