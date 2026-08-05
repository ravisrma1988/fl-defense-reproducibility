#!/bin/bash
# Launches N concurrent workers against the SAME manifest, each safely
# claiming different rows (row-level locking inside run_queue.py prevents
# any two workers from ever running the same config). This speeds up
# wall-clock time by using GPU headroom your single-run jobs weren't
# fully using -- it does NOT change --rounds, --local_epochs, or any
# other parameter that would make new runs incomparable to ones already
# completed.
#
# START CONSERVATIVELY. Your single-run GPU memory footprint has been
# ~2GB out of a 45GB MIG slice, so there's clearly room for several
# concurrent processes memory-wise -- but SM (compute) contention is
# harder to predict from memory headroom alone. Start with 2-3 workers,
# watch nvidia-smi and per-run completion times, and only add more if
# per-run time doesn't degrade much (some slowdown per-run is expected
# and fine as long as TOTAL throughput -- runs/hour across all workers
# combined -- goes up, not down).
#
# Usage:
#   bash run_parallel.sh <num_workers> <manifest> <only_phases>
#   bash run_parallel.sh 3 ../manifests/manifest.jsonl "2,3,4a,4b"
#
# Logs go to run_log_w1.txt, run_log_w2.txt, etc. -- separate per worker
# so concurrent writes don't interleave illegibly.
#
# To check overall progress (combines all workers automatically, since
# they all share the same manifest.jsonl):
#   python3 run_queue.py --manifest ../manifests/manifest.jsonl --status_only
#
# To stop ALL workers:
#   pkill -9 -f "run_forever.sh"
#   pkill -9 -f "run_queue.py"
#   pkill -9 -f "train_fl.py"

NUM_WORKERS=${1:-2}
MANIFEST=${2:-manifest.jsonl}
ONLY_PHASES=${3:-}

echo "Launching $NUM_WORKERS concurrent workers against $MANIFEST"
if [ -n "$ONLY_PHASES" ]; then
    echo "Scope: phases=[$ONLY_PHASES]"
fi
echo ""
echo "IMPORTANT: verify no existing single-worker run_forever.sh is still"
echo "active before launching parallel workers, or you'll have the same"
echo "duplicate-process problem from earlier. Check first:"
echo "  ps aux | grep -E 'run_forever|run_queue|train_fl' | grep -v grep"
echo ""
read -p "Press Enter to continue, or Ctrl+C to abort and check first..."

for i in $(seq 1 "$NUM_WORKERS"); do
    WORKER_ID="w${i}"
    LOG="run_log_${WORKER_ID}.txt"
    echo "Launching worker $WORKER_ID -> $LOG"
    if [ -n "$ONLY_PHASES" ]; then
        nohup bash run_forever.sh "$MANIFEST" "$LOG" "$ONLY_PHASES" "$WORKER_ID" > /dev/null 2>&1 &
    else
        nohup bash run_forever.sh "$MANIFEST" "$LOG" "" "$WORKER_ID" > /dev/null 2>&1 &
    fi
    disown
    sleep 2  # stagger launches slightly to avoid a startup thundering-herd on the lock file
done

echo ""
echo "All $NUM_WORKERS workers launched. Verify with:"
echo "  ps aux | grep -E 'run_forever|run_queue|train_fl' | grep -v grep"
echo "You should see $NUM_WORKERS x (run_forever.sh + run_queue.py + train_fl.py) = $((NUM_WORKERS * 3)) processes."
