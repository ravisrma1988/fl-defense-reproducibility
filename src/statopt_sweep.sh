#!/usr/bin/env bash
# statopt_sweep.sh -- does the mechanism-class gap survive a model poisoning
# attack?
#
# Khan et al. (TOPS 2026) warn that evaluating only against simplistic attacks
# such as label flipping can make defenses appear more robust than they are.
# Our main sweep uses label-flipping and backdooring, both of which fall in
# that category. This sweep repeats the clean-condition measurement under
# Stat-Opt (Fang et al., USENIX Security 2020), an untargeted model poisoning
# attack, on both domains.
#
# Design: 10 defenses x 8 seeds x 2 domains = 160 runs.
# Cost: ~3.5 h at 12 workers (FEMNIST dominates).
#
# Prerequisite: patch_statopt.py applied, and test run verified.

set -u
cd "$(dirname "$0")"
OUT=../results/statopt
mkdir -p "$OUT"
LOG="$OUT/statopt.log"
LOCK="$OUT/.statopt.lock"
W=12

if [ -e "$LOCK" ]; then
  p=$(cat "$LOCK" 2>/dev/null || echo "")
  if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then
    echo "ERROR: already running as PID $p"; exit 1
  fi
  rm -f "$LOCK"
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT INT TERM

: > "$LOG"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
say "Stat-Opt sweep started, PID $$"

DEFS="median trimmed_mean krum bulyan geometric_median centered_clipping \
foolsgold fltrust fldetector robust_lr"

launch() {
  while [ "$(pgrep -f train_fl.py | wc -l)" -ge "$W" ]; do sleep 3; done
  "$@" > /dev/null 2>&1 &
}

say "=== HAR, clean condition, Stat-Opt (80 runs) ==="
for D in $DEFS; do
  for S in 0 1 2 3 4 5 6 7; do
    [ -f "$OUT/har_${D}_s${S}/metrics.json" ] && continue
    launch python3 train_fl.py --defense "$D" --schedule constant \
      --attack stat_opt --dataset har --seed "$S" \
      --rounds 150 --eval_every 10 --num_clients 21 --clients_per_round 20 \
      --local_epochs 2 --lr 0.01 --server_clients 1 \
      --output_dir "$OUT/har_${D}_s${S}"
  done
done
wait
say "  HAR complete"

say "=== FEMNIST, clean condition, Stat-Opt (80 runs) ==="
for D in $DEFS; do
  for S in 0 1 2 3 4 5 6 7; do
    [ -f "$OUT/fem_${D}_s${S}/metrics.json" ] && continue
    launch python3 train_fl.py --defense "$D" --schedule constant \
      --attack stat_opt --dataset femnist --seed "$S" \
      --rounds 400 --eval_every 20 --num_clients 100 --clients_per_round 30 \
      --local_epochs 2 --lr 0.03 --server_clients 5 \
      --output_dir "$OUT/fem_${D}_s${S}"
  done
done
wait
say "  FEMNIST complete"
say "=== done. Now run: python3 statopt_report.py ==="
