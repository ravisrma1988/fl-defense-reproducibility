#!/bin/bash
# Keeps invoking run_queue.py in a loop until every IN-SCOPE run in the
# manifest is either "done" or has exhausted its retries ("failed").
#
# SAFETY: uses a lock file to refuse starting a second instance WITH THE
# SAME WORKER_ID while one is already running. To run multiple CONCURRENT
# workers safely (see run_parallel.sh), each gets a distinct worker_id
# and thus a distinct lock file -- they coordinate through row-level
# locking inside run_queue.py itself (manifest.jsonl.lock), so they can
# never claim the same run twice.
#
# Usage (single worker, unchanged from before):
#   nohup bash run_forever.sh manifest.jsonl run_log.txt "2,3,4a,4b" > /dev/null 2>&1 &
#
# Usage (as part of multi-worker parallelism -- normally launched by
# run_parallel.sh, not called directly):
#   nohup bash run_forever.sh manifest.jsonl run_log_w1.txt "2,3,4a,4b" w1 > /dev/null 2>&1 &
#
# To check progress at any time without interrupting the run:
#   python run_queue.py --manifest manifest.jsonl --status_only
#
# To force-clear a stale lock (e.g. after a crash that skipped cleanup):
#   rm run_forever_<worker_id_or_default>.lock

MANIFEST=${1:-manifest.jsonl}
LOG=${2:-run_log.txt}
ONLY_PHASES=${3:-}
WORKER_ID=${4:-}
SLEEP_BETWEEN_PASSES=10

if [ -n "$WORKER_ID" ]; then
    LOCKFILE="run_forever_${WORKER_ID}.lock"
else
    LOCKFILE="run_forever.lock"
fi

# --- Lock check -------------------------------------------------------------
if [ -f "$LOCKFILE" ]; then
    OLD_PID=$(cat "$LOCKFILE")
    if kill -0 "$OLD_PID" 2>/dev/null; then
        echo "ERROR: run_forever.sh (worker=${WORKER_ID:-default}) is already running (PID $OLD_PID, lock file: $LOCKFILE)."
        echo "Refusing to start a second instance with the same worker id."
        echo ""
        echo "If you're SURE no other instance is actually running (e.g. the"
        echo "lock is stale from a crash), remove it manually and retry:"
        echo "  rm $LOCKFILE"
        exit 1
    else
        echo "Found stale lock file (PID $OLD_PID is not running) -- removing and continuing."
        rm -f "$LOCKFILE"
    fi
fi

echo $$ > "$LOCKFILE"
trap 'rm -f "$LOCKFILE"; exit' EXIT INT TERM

WORKER_ARGS=""
if [ -n "$WORKER_ID" ]; then
    WORKER_ARGS="--worker_id $WORKER_ID"
fi

if [ -n "$ONLY_PHASES" ]; then
    echo "Starting continuous queue runner on $MANIFEST, phases=[$ONLY_PHASES], worker=${WORKER_ID:-default}, logging to $LOG (PID $$)"
else
    echo "Starting continuous queue runner on $MANIFEST, all phases, worker=${WORKER_ID:-default}, logging to $LOG (PID $$)"
fi

while true; do
    if [ -n "$ONLY_PHASES" ]; then
        python3 run_queue.py --manifest "$MANIFEST" --log "$LOG" --only_phases "$ONLY_PHASES" $WORKER_ARGS
    else
        python3 run_queue.py --manifest "$MANIFEST" --log "$LOG" $WORKER_ARGS
    fi

    PENDING=$(python3 -c "
import json
only_phases = '$ONLY_PHASES'.split(',') if '$ONLY_PHASES' else None
pending = 0
with open('$MANIFEST') as f:
    for line in f:
        r = json.loads(line)
        if only_phases is not None and str(r['phase']) not in only_phases:
            continue
        if r['status'] in ('pending', 'running'):
            pending += 1
print(pending)
")

    if [ "$PENDING" -eq 0 ]; then
        echo "All in-scope runs done or permanently failed. Exiting."
        break
    fi

    echo "$PENDING in-scope runs still pending -- sleeping ${SLEEP_BETWEEN_PASSES}s before next pass..."
    sleep $SLEEP_BETWEEN_PASSES
done
