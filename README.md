# Cross-Round State and Reproducibility in Byzantine-Robust Federated Learning under Edge Constraints

Code and data for the article of the same name, submitted to *IEEE Access*.

## What this measures

Byzantine-robust aggregation rules are usually compared on the accuracy they
attain under attack. A federated system is deployed once, not averaged over
repeated runs, so the spread of outcomes across otherwise identical runs
matters as much as the mean. This study measures that spread across 13,824
training runs and finds that, under poisoning attack, it differs by the
structure of the aggregation rule.

Rules are classified by whether they retain auxiliary information from earlier
federation rounds beyond the current global model. The eight per-round rules
show a mean across-seed standard deviation of 0.0964 on FEMNIST and 0.0485 on
UCI HAR; the four cross-round rules show 0.1759 and 0.1210, giving ratios of
1.82 and 2.50 (exact one-sided rule-level permutation p = 0.0343 and 0.0182).
The ratio exceeds one in 35 of 36 dataset-condition pairs, and 24 of 36 pairs
reach p < 0.05. Because the class test rests on twelve mechanisms and is
sensitive to how individual rules are classified, the result is reported as an
exploratory association; the two classes overlap at the boundary rather than
partitioning cleanly.

An attack-free control with the same seeds (192 runs) shows no such
difference: without an attacker the ratio is 0.94 on FEMNIST and 0.43 on UCI
HAR, against 2.37 and 2.46 in the same condition under attack. The additional
dispersion is therefore a property of how the evaluated rules withstand
poisoning across seeds, not of retained state on its own.

A minimal member of the cross-round class is included deliberately. A
reputation rule holding one accumulated scalar per client disperses at 0.1913
on FEMNIST and 0.1234 on UCI HAR, among rules that retain a full update history
per client, so state dimensionality alone does not account for the dispersion.

A control of 120 fixed-seed runs places the hardware non-determinism floor at
exactly zero on UCI HAR, where every repeat is bit-identical; on FEMNIST the
floor is small and removing it changes the clean-condition ratio only from
2.368 to 2.374. A model poisoning campaign shows the difference persisting on
UCI HAR (ratio 3.83), while on FEMNIST all four cross-round rules and two
per-round rules fall to chance accuracy. A participation study does not
support staleness as the explanation: on UCI HAR the gap is smallest where
participation is thinnest, and FEMNIST shows no monotone trend.

## Aggregation rules

Eight per-round, which recompute from the current round alone:

| Rule | Mechanism |
|---|---|
| Median | coordinate-wise median |
| Trimmed Mean | discards a fixed fraction per coordinate |
| Krum | selects the single most central update |
| Bulyan | Krum selection followed by a trim |
| Geometric Median | smoothed Weiszfeld iteration |
| Centered Clipping | clips each update around the current global model, without momentum |
| Robust LR | reverses the step where sign agreement is below a threshold |
| FLTrust | weights updates by alignment with a fixed server-side root set |

Four cross-round, which carry state between rounds:

| Rule | State carried |
|---|---|
| FoolsGold | per-client cumulative update sum |
| FLDetector | per-client recent update trajectory (linear extrapolation) |
| FLDetector-L | per-client window of L-BFGS curvature pairs (published form) |
| Reputation | one accumulated trust scalar per client |

Robust LR is per-round because its sign count is formed over the current
round's submissions and discarded, both in this implementation and in the
published method. FLTrust is per-round because its root set is fixed external
data. Centered clipping is per-round as implemented here, since its reference
point is the current global model; the published method starts from the
previous round's aggregate and applies to worker momentum, so it would be
cross-round under the same definition. Section VIII-A of the article reports
how the result changes under the alternative classifications.

## Experimental campaigns

| Campaign | Runs | GPU-hours | Purpose |
|---|---|---|---|
| Main sweep, ten rules | 11,520 | 1,643 | dispersion across 18 conditions, 8 seeds |
| Main sweep, two added rules | 2,304 | 294 | twelve rules: 495 rule-level arrangements instead of 45 |
| Hardware control | 120 | 14 | non-determinism floor at fixed seed |
| FEMNIST participation | 320 | 110 | tests the staleness explanation |
| HAR participation (label-flip) | 320 | 7 | replicates the participation test |
| HAR participation (backdoor) | 320 | 7 | replicates under a second attack |
| Model poisoning | 192 | 20 | tests whether the effect needs weak attacks |
| **Total** | **15,096** | **2,095** | |

A further 145 GPU-hours went on pilot, tuning and calibration runs, including a
sixty-run sweep to set the model poisoning strength. Those informed the design
and are not analysed as findings.

During peer review three further campaigns totalling 1,080 runs were added: the
attack-free control (192 runs), a FEMNIST model-poisoning strength sweep (192
runs) and a randomness-source analysis (696 runs). Their per-run results are
provided as CSV files with the article's supplementary material (Tables S2, S6
and S7). The seed-separated variant of the simulator used for the
randomness-source analysis differs from `src/train_fl.py` only by four optional
seed arguments and is available from the authors on request.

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
| `analysis/nondet12.csv` | hardware control (120 rows) |
| `analysis/statopt12.csv` | model poisoning campaign (192 rows) |
| `analysis/participation.csv` | participation studies (960 rows) |

Every number of the main study (the 15,096 runs above) derives from these four
files. Per-round training histories are too large for this repository and are
archived separately. `analysis/main.csv`, `nondet.csv` and `statopt.csv` are the
earlier ten-rule versions, kept for provenance.

## Reproducing the analysis

```bash
pip install numpy
python3 src/reproduce_paper.py --check
```

`reproduce_paper.py` reads the four CSV files above with the article's
classification and prints Table 3, the 36 condition-level ratios, Tables 4 to 6
and the participation ratios; `--check` compares every value with the one
published in the article. No GPU or training run is needed.

The other analysis scripts in `src/` are kept for provenance. They use earlier
classifications and expect the original per-run result tree rather than these
CSV files.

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

FoolsGold and FLDetector are simplified relative to their published forms.
FoolsGold omits pardoning and logit reweighting. FLDetector replaces the
L-BFGS trajectory prediction with linear extrapolation, and the published form
is included separately as FLDetector-L so the effect of that simplification can
be measured rather than argued. FLTrust draws its root set from clients
withheld from the federation; on UCI HAR one subject is reserved for this, so
FLTrust's federation has 20 clients while the other rules use all 21 training
subjects. Section IV-C of the article documents each deviation.

## Citation

```bibtex
@article{sharma2026crossround,
  author  = {Sharma, Ravi and Gupta, Vaishali and Rathi, Garima and Upadhyay, Rashmi Rathi},
  title   = {Cross-Round State and Reproducibility in Byzantine-Robust
             Federated Learning under Edge Constraints},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Submitted}
}
```

## License

Code released under the MIT License. See `LICENSE`.
