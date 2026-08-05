"""
Job queue runner for the 394-run experiment sweep.

Reads manifest.jsonl (from generate_manifest.py), runs each config
sequentially against YOUR training script (edit build_command() below
to match your actual CLI), and tracks progress so the queue is fully
resumable if it crashes, the slice gets preempted, or you need to stop
and restart it manually.

KEY FEATURES:
  - Resumable: re-running the script skips any run already marked "done"
  - Auto-restart on failure: retries a failed run up to MAX_RETRIES times
    before marking it "failed" and moving on (doesn't block the whole
    queue on one bad config)
  - Progress logging: writes status back to manifest.jsonl after every
    run, plus a running log file with timestamps and durations
  - Time budget tracking: prints elapsed vs. estimated remaining time
    so you can see at a glance how much of your 296hr budget is used

Usage:
    python run_queue.py --manifest manifest.jsonl --log run_log.txt

    # to just see status without running anything:
    python run_queue.py --manifest manifest.jsonl --status_only
"""

import argparse
import json
import os
import subprocess
import time
import sys
from datetime import datetime, timedelta


MAX_RETRIES = 3
RETRY_BACKOFF_SEC = 30  # wait before retrying a failed run


DATASET_PARAMS = {
    # TUNE: fixed per-dataset params, not part of the manifest sweep itself.
    # HAR only has ~30 total subjects (21 train), so 100 clients/round
    # would silently just use all available -- explicit is safer than
    # relying on that fallback.
    "femnist": {"num_clients": 100, "clients_per_round": 100},
    "har":     {"num_clients": 21,  "clients_per_round": 21},
}


def build_command(config):
    """
    Calls train_fl.py with the parameters locked in for this study:
    300 rounds, 2 local epochs fixed across datasets; client counts are
    dataset-specific (see DATASET_PARAMS above).

    Paths assume this script is run from inside dgx_project/scripts/,
    with data at ../data/<dataset>/... and results at ../results/<run_id>.
    """
    dataset = config["dataset"]
    dparams = DATASET_PARAMS[dataset]
    data_dir = f"../data/femnist/data" if dataset == "femnist" else f"../data/{dataset}"

    cmd = [
        "python3", "train_fl.py",
        "--defense", config["defense"],
        "--schedule", config["schedule"],
        "--attack", config["attack"],
        "--dataset", dataset,
        "--seed", str(config["seed"]),
        "--output_dir", f"../results/{config['run_id']}",
        "--data_dir", data_dir,
        "--num_clients", str(dparams["num_clients"]),
        "--clients_per_round", str(dparams["clients_per_round"]),
    ]

    # Per-row hyperparameters from the manifest. The manifest is the single
    # source of truth: anything in row["params"] is forwarded as a CLI flag,
    # and these override the dataset defaults above when keys collide.
    # Defaults below reproduce the v1 behaviour for older manifests that carry
    # no "params" block.
    params = dict(config.get("params") or {})
    params.setdefault("rounds", 300)
    params.setdefault("local_epochs", 2)
    params.setdefault("eval_every", 10)

    for key, value in params.items():
        flag = f"--{key}"
        if flag in cmd:                       # override rather than duplicate
            cmd[cmd.index(flag) + 1] = str(value)
        else:
            cmd += [flag, str(value)]

    for constraint_name, severity in config["constraints"].items():
        cmd += [f"--constraint_{constraint_name}", str(severity)]
    return cmd


def load_manifest(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_manifest(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _locked(manifest_path, timeout_sec=60, poll_interval=0.05):
    """Context manager: exclusive lock using an atomic mkdir spinlock
    (portable across filesystems where fcntl.flock can be unreliable,
    e.g. some network/overlay mounts -- os.mkdir is atomic almost
    everywhere, so exactly one racing process ever succeeds).

    Multiple concurrent run_queue.py processes (workers) use this to
    safely claim/update rows without racing each other. The lock is
    held only briefly (read+modify+write of a small JSONL file), not
    during the actual ~8min training run."""
    lock_dir = manifest_path + ".lockdir"
    start = time.time()
    while True:
        try:
            os.mkdir(lock_dir)
            break  # got the lock
        except FileExistsError:
            if time.time() - start > timeout_sec:
                # stale lock safeguard: if a process died while holding
                # the lock, don't deadlock everyone else forever
                lock_age = time.time() - os.path.getmtime(lock_dir)
                if lock_age > timeout_sec:
                    try:
                        os.rmdir(lock_dir)
                    except OSError:
                        pass
                    continue
                raise TimeoutError(f"Could not acquire lock on {manifest_path} "
                                    f"after {timeout_sec}s -- another process may be stuck.")
            time.sleep(poll_interval)
    try:
        yield
    finally:
        try:
            os.rmdir(lock_dir)
        except OSError:
            pass  # already removed somehow -- don't crash on cleanup


import contextlib
_locked = contextlib.contextmanager(_locked)


STALE_CLAIM_SEC = 3600  # a row 'running' longer than this is treated as
                         # abandoned (dead process), not actively-claimed
                         # by a live sibling worker -- generous margin
                         # above the ~8-9min typical run time


def claim_next_row(manifest_path, in_scope_fn, worker_id=None):
    """Atomically: reload the manifest fresh, find the first eligible
    row (pending, OR a genuinely-stale 'running' row whose claim is
    older than STALE_CLAIM_SEC, OR a failed row with retries left),
    mark it 'running' with a fresh timestamp, save, and return it.
    Returns None if nothing is eligible right now. Safe to call from
    multiple concurrent processes -- does NOT blindly reset every
    'running' row (that would clobber active sibling workers' claims)."""
    with _locked(manifest_path):
        rows = load_manifest(manifest_path)
        now = time.time()
        for r in rows:
            if not in_scope_fn(r):
                continue
            if r["status"] == "done":
                continue
            if r["status"] == "failed" and r["attempts"] >= MAX_RETRIES:
                continue
            if r["status"] == "running":
                claimed_at = r.get("claimed_at", 0)
                if now - claimed_at < STALE_CLAIM_SEC:
                    continue  # actively claimed by a live worker -- skip
                # else: stale claim from a dead process, eligible to reclaim
            elif r["status"] != "pending":
                continue
            r["status"] = "running"
            r["claimed_at"] = now
            r["claimed_by"] = worker_id
            save_manifest(manifest_path, rows)
            return r
    return None


def update_row(manifest_path, run_id, **updates):
    """Atomically reload, find run_id, apply updates, save."""
    with _locked(manifest_path):
        rows = load_manifest(manifest_path)
        for r in rows:
            if r["run_id"] == run_id:
                r.update(updates)
                break
        save_manifest(manifest_path, rows)


def log(logfile, msg):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line)
    with open(logfile, "a") as f:
        f.write(line + "\n")


def print_status(rows):
    total = len(rows)
    done = sum(1 for r in rows if r["status"] == "done")
    failed = sum(1 for r in rows if r["status"] == "failed")
    pending = sum(1 for r in rows if r["status"] == "pending")
    running = sum(1 for r in rows if r["status"] == "running")
    print(f"\n--- Queue status: {done}/{total} done, {failed} failed, "
          f"{pending} pending, {running} stale-running ---\n")
    by_phase = {}
    for r in rows:
        p = r["phase"]
        by_phase.setdefault(p, {"done": 0, "total": 0})
        by_phase[p]["total"] += 1
        if r["status"] == "done":
            by_phase[p]["done"] += 1
    for p in sorted(by_phase, key=str):
        d = by_phase[p]
        print(f"  Phase {p}: {d['done']}/{d['total']}")


def run_one(config, logfile, tag=""):
    cmd = build_command(config)
    log(logfile, f"{tag}START run_id={config['run_id']} phase={config['phase']} "
                  f"defense={config['defense']} schedule={config['schedule']} "
                  f"attack={config['attack']} constraints={config['constraints']}")
    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=6 * 3600)
        elapsed = time.time() - t0
        if result.returncode == 0:
            log(logfile, f"{tag}  DONE in {elapsed/60:.1f} min")
            return True, elapsed
        else:
            log(logfile, f"{tag}  FAILED (exit {result.returncode}) after {elapsed/60:.1f} min")
            log(logfile, f"{tag}  stderr tail: {result.stderr[-500:]}")
            return False, elapsed
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        log(logfile, f"{tag}  TIMEOUT after {elapsed/60:.1f} min (>6hr limit)")
        return False, elapsed
    except Exception as e:
        elapsed = time.time() - t0
        log(logfile, f"{tag}  ERROR: {e}")
        return False, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest.jsonl")
    ap.add_argument("--log", default="run_log.txt")
    ap.add_argument("--status_only", action="store_true")
    ap.add_argument("--est_min_per_run", type=float, default=45.0,
                     help="used only for remaining-time estimate display")
    ap.add_argument("--only_phases", type=str, default=None,
                     help="comma-separated phase list to run this pass, e.g. "
                          "'1' or '1,2,3' or '4a,4b'. Rows outside this list "
                          "are left untouched (still 'pending' for a later pass). "
                          "Omit to run every phase in the manifest.")
    ap.add_argument("--worker_id", type=str, default=None,
                     help="label for log lines when running multiple concurrent "
                          "workers against the same manifest (e.g. 'w1', 'w2')")
    args = ap.parse_args()

    rows = load_manifest(args.manifest)
    print_status(rows)

    if args.status_only:
        return

    allowed_phases = None
    if args.only_phases:
        allowed_phases = set(p.strip() for p in args.only_phases.split(","))
        log(args.log, f"Restricting this pass to phases: {sorted(allowed_phases)}")

    def in_scope(r):
        return allowed_phases is None or str(r["phase"]) in allowed_phases

    # NOTE: no blanket "reset all running rows" step here anymore --
    # that was unsafe with concurrent workers (would clobber a row a
    # live sibling worker just claimed). Staleness is now judged
    # per-row by claim age inside claim_next_row().

    tag = f"[{args.worker_id}] " if args.worker_id else ""
    pending_count = sum(1 for r in rows if r["status"] == "pending" and in_scope(r))
    est_remaining = timedelta(minutes=pending_count * args.est_min_per_run)
    log(args.log, f"{tag}Starting queue: {pending_count} runs pending in scope, "
                   f"est. remaining ~{est_remaining}")

    session_start = time.time()
    done_this_session = 0

    while True:
        r = claim_next_row(args.manifest, in_scope, worker_id=args.worker_id)
        if r is None:
            break  # nothing left to claim right now

        success, elapsed = run_one(r, args.log, tag=tag)
        r["attempts"] += 1

        if success:
            update_row(args.manifest, r["run_id"], status="done",
                       attempts=r["attempts"], duration_sec=elapsed)
            done_this_session += 1
        else:
            if r["attempts"] >= MAX_RETRIES:
                update_row(args.manifest, r["run_id"], status="failed", attempts=r["attempts"])
                log(args.log, f"{tag}  giving up on run_id={r['run_id']} "
                               f"after {r['attempts']} attempts")
            else:
                update_row(args.manifest, r["run_id"], status="pending", attempts=r["attempts"])
                log(args.log, f"{tag}  will retry run_id={r['run_id']} "
                               f"(attempt {r['attempts']}/{MAX_RETRIES}) "
                               f"on next pass, after {RETRY_BACKOFF_SEC}s backoff")
                time.sleep(RETRY_BACKOFF_SEC)

        rows = load_manifest(args.manifest)
        done_so_far = sum(1 for x in rows if x["status"] == "done")
        elapsed_session = time.time() - session_start
        log(args.log, f"{tag}  progress: {done_so_far}/{len(rows)} done overall "
                       f"({done_this_session} this worker) | session elapsed: {elapsed_session/3600:.2f} hr")

    rows = load_manifest(args.manifest)
    print_status(rows)
    log(args.log, f"{tag}Queue finished for this worker (nothing left to claim in scope).")

    failed_ids = [r["run_id"] for r in rows if r["status"] == "failed"]
    if failed_ids:
        print(f"\n{len(failed_ids)} runs permanently failed after {MAX_RETRIES} attempts:")
        for fid in failed_ids:
            print(f"  {fid}")
        print("Inspect run_log.txt for error details on these.")


if __name__ == "__main__":
    main()
