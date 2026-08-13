#!/usr/bin/env bash
# statopt_calibrate.sh -- find a Stat-Opt strength that stresses defenses
# without destroying them.
#
# WHY
# gamma is now a MULTIPLE OF THE BENIGN UPDATE NORM, not an absolute value.
# The earlier absolute grid (0.5 to 10) put every coordinate of the malicious
# update at 1,700 to 35,000 times the typical benign coordinate, so every
# setting was an extreme attack and all of them collapsed the same four rules
# to chance with zero across-seed variance. With relative scaling, gamma = 1
# means the adversary submits a vector as large as the honest mean but opposed
# in direction, which is a meaningful unit to sweep around.
#
# WHAT WE WANT
# A gamma at which every rule stays clear of chance, the spread between rules
# is visible, and dispersion is therefore estimable for all ten. Six rules are
# probed: the four that collapsed at gamma = 10, plus median and geometric
# median as surviving references.
#
# Design: 5 gamma values x 6 defenses x 2 seeds = 60 runs on HAR (~18 min).
# Two seeds is enough to see the mean and confirm the run is not degenerate.

set -u
cd "$(dirname "$0")"
OUT=../results/gammacal
mkdir -p "$OUT"
LOG="$OUT/gammacal.log"
W=12

: > "$LOG"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
say "gamma calibration started"

# The four that collapsed, plus two that survived, so the contrast is visible.
DEFS="foolsgold fldetector robust_lr trimmed_mean median geometric_median"

launch() {
  while [ "$(pgrep -f train_fl.py | wc -l)" -ge "$W" ]; do sleep 2; done
  "$@" > /dev/null 2>&1 &
}

for G in 0.25 0.5 1.0 2.0 4.0; do
  say "=== gamma = $G ==="
  for D in $DEFS; do
    for S in 0 1; do
      [ -f "$OUT/g${G}_${D}_s${S}/metrics.json" ] && continue
      launch python3 train_fl.py --defense "$D" --schedule constant \
        --attack stat_opt --statopt_gamma "$G" \
        --dataset har --seed "$S" \
        --rounds 150 --eval_every 50 --num_clients 21 --clients_per_round 20 \
        --local_epochs 2 --lr 0.01 --server_clients 1 \
        --output_dir "$OUT/g${G}_${D}_s${S}"
    done
  done
  wait
  say "  gamma=$G complete"
done

say "=== done. Now run: python3 gamma_report.py ==="
