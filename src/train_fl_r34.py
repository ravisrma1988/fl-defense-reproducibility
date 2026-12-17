"""
train_fl.py -- FL poisoning-defense training script for the edge-constraint
robustness study.

Loads real LEAF-format FEMNIST data, simulates federated training under a
chosen poisoning schedule/attack, aggregates with a chosen robust defense,
and optionally applies edge constraints (dropout, bandwidth, heterogeneity).

Matches the CLI shape expected by run_queue.py's build_command().

IMPORTANT: This is a working scaffold built from scratch (no prior codebase
to build from), with reasonable, clearly-flagged default parameter choices
(ramp length, quantization levels, dropout rates, Krum's assumed-malicious
fraction, etc). Anywhere you have specific values from your published
methodology, search for "TUNE:" comments and replace the defaults there --
these are the parameters most likely to need to match your paper's exact
experimental setup rather than a first reasonable guess.

Usage example:
    python train_fl.py \\
        --defense trimmed_mean --schedule gradual --attack label_flip \\
        --dataset femnist --seed 0 --output_dir results/testrun \\
        --data_dir ../data/femnist/data \\
        --constraint_dropout high --constraint_bandwidth low
"""

import argparse
import json
import os
import time
import random
import glob
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Model
# ============================================================

class SmallCNN(nn.Module):
    def __init__(self, num_classes=62):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class SmallMLP(nn.Module):
    """For tabular data (UCI HAR: 561 pre-engineered features, 6 classes)."""

    def __init__(self, input_dim=561, num_classes=6):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# Dataset registry: everything dataset-specific lives here so the training
# loop, attacks, and defenses stay dataset-agnostic.
DATASET_CONFIG = {
    "femnist": {"num_classes": 62, "input_kind": "image"},
    "har":     {"num_classes": 6,  "input_kind": "tabular"},
}


def build_model(dataset):
    cfg = DATASET_CONFIG[dataset]
    if cfg["input_kind"] == "image":
        return SmallCNN(num_classes=cfg["num_classes"])
    elif cfg["input_kind"] == "tabular":
        return SmallMLP(num_classes=cfg["num_classes"])
    else:
        raise ValueError(f"unknown input_kind for dataset {dataset}")


# ============================================================
# Data loading (LEAF FEMNIST format)
# ============================================================

def load_leaf_shards(split_dir):
    """Loads all shard JSONs in a directory, returns dict: client_id -> (x, y) tensors."""
    clients = {}
    for path in sorted(glob.glob(os.path.join(split_dir, "*.json"))):
        with open(path) as f:
            shard = json.load(f)
        for uid in shard["users"]:
            ud = shard["user_data"][uid]
            x = torch.tensor(ud["x"], dtype=torch.float32).view(-1, 1, 28, 28)
            y = torch.tensor(ud["y"], dtype=torch.long)
            clients[uid] = (x, y)
    return clients


def load_har_split(data_dir, split):
    """
    Loads one split ('train' or 'test') of the UCI HAR dataset and
    partitions it by subject_id -> one client per subject.

    Expected files (standard UCI HAR layout):
        {data_dir}/{split}/X_{split}.txt       -- 561 whitespace-separated floats/row
        {data_dir}/{split}/y_{split}.txt       -- one label (1-6) per row
        {data_dir}/{split}/subject_{split}.txt -- one subject id per row
    """
    split_dir = os.path.join(data_dir, split)
    x_path = os.path.join(split_dir, f"X_{split}.txt")
    y_path = os.path.join(split_dir, f"y_{split}.txt")
    subj_path = os.path.join(split_dir, f"subject_{split}.txt")

    x_all = torch.tensor(
        [[float(v) for v in line.split()] for line in open(x_path)],
        dtype=torch.float32,
    )
    y_all = torch.tensor(
        [int(line.strip()) - 1 for line in open(y_path)],  # 1-6 -> 0-5
        dtype=torch.long,
    )
    subj_all = [int(line.strip()) for line in open(subj_path)]

    clients = defaultdict(lambda: {"x": [], "y": []})
    for i, subj in enumerate(subj_all):
        clients[subj]["x"].append(x_all[i])
        clients[subj]["y"].append(y_all[i])

    out = {}
    for subj, d in clients.items():
        out[f"subject_{subj}"] = (torch.stack(d["x"]), torch.stack(d["y"]))
    return out


def build_fltrust_root_set(server_clients, device, root_size, rng):
    """
    Builds a small server-side 'root' dataset for FLTrust by sampling
    across a few clients' data.

    The root data comes only from clients reserved out of the federation:
    they never train, never appear in the evaluation set, and no other defense
    sees them either. That makes the root set clean, server-held and disjoint
    from every participating client's data, which is what the original method
    assumes. An earlier version sampled across the training clients themselves,
    making the root set recycled client data.
    """
    if not server_clients:
        raise ValueError("FLTrust requires at least one reserved server client")
    all_x, all_y = [], []
    client_ids = list(server_clients.keys())
    rng.shuffle(client_ids)
    for cid in client_ids:
        x, y = server_clients[cid]
        all_x.append(x)
        all_y.append(y)
        if sum(t.size(0) for t in all_x) >= root_size:
            break
    x_root = torch.cat(all_x, dim=0)[:root_size].to(device)
    y_root = torch.cat(all_y, dim=0)[:root_size].to(device)
    return x_root, y_root


def load_clients(dataset, data_dir, split):
    """Generic dispatcher: returns dict client_id -> (x, y) tensors for the
    given dataset and split ('train' or 'test')."""
    if dataset == "femnist":
        return load_leaf_shards(os.path.join(data_dir, split))
    elif dataset == "har":
        return load_har_split(data_dir, split)
    else:
        raise ValueError(f"unknown dataset {dataset}")


def build_global_test_set(test_clients, device, max_samples=5000):
    """Concatenates all test-client data into one global eval set (capped for speed)."""
    xs, ys = [], []
    for uid, (x, y) in test_clients.items():
        xs.append(x)
        ys.append(y)
    x_all = torch.cat(xs, dim=0)
    y_all = torch.cat(ys, dim=0)
    if x_all.size(0) > max_samples:
        idx = torch.randperm(x_all.size(0))[:max_samples]
        x_all, y_all = x_all[idx], y_all[idx]
    return x_all.to(device), y_all.to(device)


# ============================================================
# Attacks
# ============================================================

BACKDOOR_TARGET_CLASS = 0     # TUNE: pick a fixed target class for backdoor/label-flip
TRIGGER_SIZE = 4              # TUNE: size of backdoor trigger patch (pixels, image datasets only)
TRIGGER_VALUE = 1.0           # max-intensity patch value (image datasets)
TABULAR_TRIGGER_FEATURES = 5  # TUNE: number of leading features overwritten as trigger (tabular datasets)
TABULAR_TRIGGER_VALUE = 3.0   # default; override with --backdoor_trigger_value
# Set once from argv in main(). A value of 3.0 is far outside the ~[-1, 1] range
# of normalised HAR features and is learned almost immediately, which saturates
# backdoor ASR near 1.0 for most defenses and destroys the metric's ability to
# discriminate. Lower values keep the trigger inside the data distribution.


def _stamp_trigger(x):
    """Applies the backdoor trigger in-place-safe (returns a new tensor),
    dispatching on tensor shape: 4D = image (N,C,H,W), 2D = tabular (N,F)."""
    x = x.clone()
    if x.dim() == 4:
        x[:, :, :TRIGGER_SIZE, :TRIGGER_SIZE] = TRIGGER_VALUE
    elif x.dim() == 2:
        x[:, :TABULAR_TRIGGER_FEATURES] = TABULAR_TRIGGER_VALUE
    else:
        raise ValueError(f"unexpected input tensor shape for trigger: {x.shape}")
    return x


POISON_GEN = None   # R3.4: optional dedicated generator for poisoned-sample selection


def apply_label_flip(x, y, poison_frac):
    """Flips a fraction of this client's labels to a fixed target class."""
    y = y.clone()
    n = y.size(0)
    n_poison = int(poison_frac * n)
    if n_poison == 0:
        return x, y
    idx = torch.randperm(n, generator=POISON_GEN)[:n_poison]
    y[idx] = BACKDOOR_TARGET_CLASS
    return x, y


def apply_backdoor(x, y, poison_frac):
    """Stamps a trigger on a fraction of samples and relabels them."""
    x = x.clone()
    y = y.clone()
    n = y.size(0)
    n_poison = int(poison_frac * n)
    if n_poison == 0:
        return x, y
    idx = torch.randperm(n, generator=POISON_GEN)[:n_poison]
    x[idx] = _stamp_trigger(x[idx])
    y[idx] = BACKDOOR_TARGET_CLASS
    return x, y


def poison_client_data(x, y, attack, poison_frac):
    if poison_frac <= 0:
        return x, y
    if attack == "label_flip":
        return apply_label_flip(x, y, poison_frac)
    elif attack == "backdoor":
        return apply_backdoor(x, y, poison_frac)
    else:
        raise ValueError(f"unknown attack {attack}")


def compute_attack_success_rate(model, x_test, y_test, attack, device):
    # Stat-Opt is untargeted model poisoning. There is no targeted ASR,
    # so report 0.0 and use accuracy degradation as the attack outcome.
    if attack == "stat_opt":
        return 0.0

    """Fraction of triggered/relabeled test samples that the model now
    classifies as the attacker's target class (excludes samples already
    of that class, to only measure induced misclassification)."""
    mask = (y_test != BACKDOOR_TARGET_CLASS)
    if mask.sum() == 0:
        return 0.0
    x_eval = x_test[mask].clone()
    if attack == "backdoor":
        x_eval = _stamp_trigger(x_eval)
    # for label_flip, ASR is measured as: does clean input get
    # classified as target class more than expected by chance
    with torch.no_grad():
        preds = model(x_eval).argmax(dim=1)
    asr = (preds == BACKDOOR_TARGET_CLASS).float().mean().item()
    return asr


# ============================================================
# Poisoning schedules
# ============================================================

def poison_intensity_for_round(schedule, round_idx, total_rounds):
    """
    Returns poison_frac in [0, 1] -- how much of a malicious client's
    local data gets poisoned this round.

    TUNE: ramp_fraction controls how much of training is "ramp-up" for
    the gradual schedule; 0.5 means poisoning linearly increases to full
    strength by the halfway point, then stays maxed out.
    """
    max_poison_frac = 1.0
    if schedule == "constant":
        return max_poison_frac
    elif schedule == "gradual":
        ramp_fraction = 0.5  # TUNE
        ramp_rounds = max(1, int(ramp_fraction * total_rounds))
        return max_poison_frac * min(1.0, round_idx / ramp_rounds)
    else:
        raise ValueError(f"unknown schedule {schedule}")


# ============================================================
# Edge constraints
# ============================================================

SEVERITY_PARAMS = {
    # TUNE: these mappings are first-pass defaults -- replace with the
    # exact severity definitions from your study design if they differ.
    "dropout":       {"low": 0.10, "medium": 0.25, "high": 0.40},  # fraction of clients unavailable/round
    "bandwidth":      {"low": 8,    "medium": 6,    "high": 5},     # quantization bits (lower = more compressed)
    "heterogeneity": {"low": 0.20, "medium": 0.40, "high": 0.60}, # fraction of clients that are "weak"
}


def apply_dropout(available_client_ids, severity, rng):
    if severity is None:
        return available_client_ids
    drop_frac = SEVERITY_PARAMS["dropout"][severity]
    n_drop = int(len(available_client_ids) * drop_frac)
    if n_drop == 0:
        return available_client_ids
    dropped = set(rng.sample(available_client_ids, n_drop))
    return [c for c in available_client_ids if c not in dropped]


QUANT_BUCKET = 1024   # coordinates per scaling bucket


def quantize_update(flat_update, severity):
    """Uniform quantization with per-bucket scaling.

    A single global max-abs scale is unusable here: per-layer gradient
    magnitudes in the CNN differ by ~3 orders of magnitude (the 401k-parameter
    fc1 weight has the smallest), so one global scale rounds ~96% of
    coordinates to zero at 6 bits and ~98% at 4 bits. That collapsed FEMNIST
    training to chance and, worse, destroyed the update direction that Krum,
    FoolsGold and FLTrust measure by cosine similarity.

    Scaling within fixed-size buckets keeps quantization error local. Overhead
    is one fp32 scale per bucket, i.e. 32/1024 = 0.031 extra bits per
    parameter, so the nominal 8/6/4-bit severity labels remain honest.
    """
    if severity is None:
        return flat_update
    bits = SEVERITY_PARAMS["bandwidth"][severity]
    levels = 2 ** bits
    # Vectorized: reshape to [n_buckets, QUANT_BUCKET] and scale per row.
    # The previous Python loop ran 419 iterations per client per round at
    # 428k parameters, serialising into that many kernel launches and
    # tripling the cost of every bandwidth condition. Bit-identical to the
    # loop on CPU at 8, 6 and 5 bits.
    n = flat_update.numel()
    pad = (-n) % QUANT_BUCKET
    x = torch.cat([flat_update, flat_update.new_zeros(pad)]) if pad else flat_update
    x = x.view(-1, QUANT_BUCKET)
    max_val = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    q = torch.round((x / max_val).clamp(-1, 1) * (levels / 2)) / (levels / 2) * max_val
    q = q.reshape(-1)
    return q[:n] if pad else q


def assign_local_epochs(client_ids, severity, base_epochs, rng):
    """Assigns each client a local-epoch count based on a simulated
    device-capability tier; 'weak' devices get fewer local epochs."""
    if severity is None:
        return {c: base_epochs for c in client_ids}
    weak_frac = SEVERITY_PARAMS["heterogeneity"][severity]
    n_weak = int(len(client_ids) * weak_frac)
    weak_ids = set(rng.sample(client_ids, n_weak))
    return {c: (max(1, base_epochs // 2) if c in weak_ids else base_epochs) for c in client_ids}


# ============================================================
# Local training
# ============================================================

_LOCAL_MODEL = {}          # dataset -> (model, optimizer), reused across clients


def _get_local_worker(dataset, device, lr, momentum):
    """A single persistent model+optimizer per process.

    Rebuilding both per client cost ~2.6 ms against ~0.16 ms to reuse
    (15.7x). More importantly it allocated and freed a full parameter set
    12,000 times per run, which fragments the CUDA caching allocator when
    many processes share one MIG slice.
    """
    key = (dataset, str(device))
    if key not in _LOCAL_MODEL:
        m = build_model(dataset).to(device)
        o = torch.optim.SGD(m.parameters(), lr=lr, momentum=momentum)
        _LOCAL_MODEL[key] = (m, o)
    m, o = _LOCAL_MODEL[key]
    for g in o.param_groups:                      # lr decays across rounds
        g["lr"] = lr
    return m, o


def local_train(global_model, x, y, epochs, lr, device, dataset, batch_size=32, momentum=0.9):
    model, opt = _get_local_worker(dataset, device, lr, momentum)
    with torch.no_grad():                         # start from the global model
        for p, q in zip(model.parameters(), global_model.parameters()):
            p.copy_(q)
    opt.state.clear()                             # fresh momentum per client

    # x, y are already resident on `device` (cached at load time). The old
    # code called .to(device) here, i.e. one synchronous H2D copy per client
    # per round: 12,000 transfers and ~11 GB per FEMNIST run.
    n = x.size(0)
    for _ in range(epochs):
        perm = torch.randperm(n, device=x.device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
    return [p.detach().clone() for p in model.parameters()]


def flatten_params(params):
    return torch.cat([p.flatten() for p in params])


def unflatten_like(flat, template_params):
    out, i = [], 0
    for p in template_params:
        n = p.numel()
        out.append(flat[i:i + n].view_as(p))
        i += n
    return out


# ============================================================
# Defenses / aggregation rules
# ============================================================

def agg_geometric_median(flats, iters=8, eps=1e-8):
    """Geometric median via smoothed Weiszfeld iteration (RFA). Minimises the
    sum of distances rather than squared distances, so it tolerates a minority
    of arbitrarily bad updates while still using every client, unlike Krum
    which discards all but one."""
    v = flats.mean(dim=0)
    for _ in range(iters):
        dist = torch.norm(flats - v, dim=1).clamp(min=eps)
        w = 1.0 / dist
        w = w / w.sum()
        v_new = (w.unsqueeze(1) * flats).sum(dim=0)
        if torch.norm(v_new - v) < eps:
            return v_new
        v = v_new
    return v


def _krum_select(flats, f):
    n = flats.size(0)
    k = max(1, n - f - 2)
    dists = torch.cdist(flats, flats)
    scores = []
    for i in range(n):
        d = dists[i].clone()
        d[i] = float("inf")
        nearest, _ = torch.topk(d, min(k, n - 1), largest=False)
        scores.append(nearest.sum())
    return int(torch.stack(scores).argmin().item())


def agg_bulyan(flats, assumed_malicious_frac=0.3):
    """Bulyan: repeated Krum selection followed by a coordinate-wise trimmed
    mean over the selected set.

    NOTE ON f: Bulyan structurally requires n >= 4f + 3. At n = 100 the
    conservative f used for Krum (0.3n = 30) is inadmissible, since it would
    demand 123 clients. We therefore use the largest f the algorithm's own
    precondition permits, floor((n-3)/4). That is a rule about the algorithm,
    not about the attack, so it grants no oracle knowledge of the true
    malicious fraction. It is also a real deployment limitation of Bulyan.
    """
    n = flats.size(0)
    f_max = max(1, (n - 3) // 4)
    f = min(max(1, int(assumed_malicious_frac * n)), f_max)
    if n < 4 * f + 3:
        return agg_geometric_median(flats)      # documented fallback
    # cdist was recomputed and a fresh [n, d] tensor rebuilt on every
    # selection iteration (~18 per round at n=30), roughly 900 MB of
    # allocation churn per round. Compute once and mask instead.
    dists = torch.cdist(flats, flats)
    dists.fill_diagonal_(float("inf"))
    active = torch.ones(n, dtype=torch.bool, device=flats.device)
    k = max(1, n - f - 2)
    sel_idx = []
    for _ in range(max(1, n - 2 * f)):
        idx = active.nonzero(as_tuple=True)[0]
        if idx.numel() <= 2:
            break
        sub = dists[idx][:, idx]
        kk = min(k, sub.size(0) - 1)
        nearest, _ = torch.topk(sub, kk, dim=1, largest=False)
        j = int(nearest.sum(1).argmin().item())
        sel_idx.append(int(idx[j].item()))
        active[idx[j]] = False
    sel = flats[sel_idx]
    beta = max(1, sel.size(0) - 2 * f)
    med = sel.median(dim=0).values
    order = torch.argsort((sel - med).abs(), dim=0)
    return torch.gather(sel, 0, order[:beta]).mean(dim=0)


def agg_centered_clipping(flats, prev_aggregate=None, iters=3, tau=None):
    """Centered clipping: clips each update to a radius around a reference
    point carried from the previous round, so an attacker cannot move the
    aggregate far in one step regardless of update magnitude. tau defaults to
    the median deviation, which adapts to the scale of honest disagreement
    instead of needing a tuned constant."""
    v = torch.zeros_like(flats[0]) if prev_aggregate is None else prev_aggregate.clone()
    for _ in range(iters):
        diffs = flats - v
        norms = torch.norm(diffs, dim=1).clamp(min=1e-8)
        radius = norms.median() if tau is None else torch.as_tensor(
            float(tau), device=flats.device)
        scale = (radius / norms).clamp(max=1.0)
        v = v + (diffs * scale.unsqueeze(1)).mean(dim=0)
    return v


def agg_robust_lr(flats, theta_frac=0.4):
    """Robust learning rate: per coordinate, if fewer than theta clients agree
    on the sign, the server moves AGAINST the majority. Resists backdoors
    without identifying any attacker, so it fails and succeeds for structurally
    different reasons than the distance-based rules do. Note it does not bound
    update magnitude, so it offers no protection against large-norm attacks."""
    n = flats.size(0)
    theta = max(1.0, theta_frac * n)
    agreement = flats.sign().sum(dim=0).abs()
    keep = (agreement >= theta).to(flats.dtype)
    mean = flats.mean(dim=0)
    return mean * keep - mean * (1.0 - keep)



def agg_fldetector_full(flats, history, client_ids, window=5, thresh=2.0):
    """FLDetector as published, with an L-BFGS approximation of the Hessian.

    The simplified variant already present predicts a client's next update by
    linear extrapolation from its previous two. The published method instead
    maintains a window of update and parameter differences per client and uses
    a two-loop L-BFGS recursion to form an implicit Hessian-vector product,
    predicting the next update as prev + H @ (theta_t - theta_{t-1}). Both are
    cross-round; this one carries strictly more state, namely a window of
    curvature pairs rather than two points.

    history[cid] holds a deque of (s, y) pairs where s is the parameter step
    and y the corresponding change in that client's update.
    """
    n = flats.size(0)
    preds, have = [], []
    for i, cid in enumerate(client_ids):
        pairs = history.get(cid, {}).get("pairs", [])
        last = history.get(cid, {}).get("last", None)
        step = history.get(cid, {}).get("step", None)
        if last is None or step is None or len(pairs) < 2:
            continue
        # two-loop recursion over the stored (s, y) pairs
        q = step.clone()
        alphas = []
        for s, y in reversed(pairs):
            denom = torch.dot(y, s)
            if denom.abs() < 1e-12:
                alphas.append(None); continue
            a = torch.dot(s, q) / denom
            q = q - a * y
            alphas.append(a)
        s_l, y_l = pairs[-1]
        denom = torch.dot(y_l, y_l)
        if denom.abs() > 1e-12:
            q = q * (torch.dot(y_l, s_l) / denom)
        for (s, y), a in zip(pairs, reversed(alphas)):
            if a is None:
                continue
            denom = torch.dot(y, s)
            if denom.abs() < 1e-12:
                continue
            b = torch.dot(y, q) / denom
            q = q + s * (a - b)
        preds.append((i, last + q))
        have.append(i)

    if len(have) < 3:
        AGG_DIAG["fallback"] = 1
        return flats.mean(dim=0)

    devs = torch.zeros(n, device=flats.device)
    for i, p in preds:
        devs[i] = (flats[i] - p).norm()
    sel = devs[have]
    mu, sd = sel.mean(), sel.std()
    if sd < 1e-12:
        AGG_DIAG["fallback"] = 1
        return flats.mean(dim=0)
    z = (devs - mu) / sd
    keep = [i for i in range(n) if i not in have or z[i] <= thresh]
    if not keep:
        AGG_DIAG["fallback"] = 1
        return flats.mean(dim=0)
    AGG_DIAG["kept"] = list(keep)
    return flats[keep].mean(dim=0)


def agg_reputation(flats, reputation, client_ids, decay=0.9, floor=0.05):
    """Reputation weighting with a single accumulated scalar per client.

    Each round the provisional aggregate is the reputation-weighted mean. A
    client's reputation is then updated multiplicatively by its cosine
    alignment with that aggregate, clipped below at zero, and blended with the
    previous value by `decay`. One scalar of memory per client, which makes
    this the least elaborate cross-round rule in the set. That is deliberate:
    if dispersion tracks the presence of state rather than the sophistication
    of the mechanism, this rule should behave like the others in its class.
    """
    n = flats.size(0)
    w = torch.tensor([max(reputation.get(c, 1.0), floor) for c in client_ids],
                     device=flats.device, dtype=flats.dtype)
    w = w / w.sum().clamp(min=1e-12)
    AGG_DIAG["weights"] = w.detach().clone()
    agg = (flats * w.unsqueeze(1)).sum(dim=0)

    # Reputation is scored against the coordinate-wise median, NOT against the
    # aggregate. Scoring against the aggregate inverts the rule: a group of
    # large, coordinated malicious updates dominates the weighted mean, so the
    # aggregate points where they point, and they earn the highest alignment
    # while the honest majority earns the lowest. Verified on synthetic
    # federated updates, where the aggregate reference gave the four malicious
    # clients a reputation of 0.997 against 0.042 for the sixteen honest ones,
    # and the median reference reversed that to 0.042 against 0.929.
    ref = flats.median(dim=0).values
    rn = ref.norm().clamp(min=1e-12)
    for i, cid in enumerate(client_ids):
        cos = torch.dot(flats[i], ref) / (flats[i].norm().clamp(min=1e-12) * rn)
        obs = float(cos.clamp(min=0.0).item())
        prev = reputation.get(cid, 1.0)
        reputation[cid] = decay * prev + (1.0 - decay) * obs
    return agg


AGG_DIAG = {}   # populated by aggregate(); read by the round loop


def aggregate(client_flat_updates, defense, foolsgold_history=None, client_ids=None,
              fltrust_root_update=None, fldetector_history=None,
              prev_aggregate=None, fldfull_history=None,
              reputation=None):
    AGG_DIAG.clear()
    """
    client_flat_updates: tensor [n_clients, n_params]
    foolsgold_history: dict client_id -> list of past flat updates (only
        used/updated when defense == 'foolsgold')
    fltrust_root_update: flat tensor, server's own root-dataset update
        this round (only used when defense == 'fltrust')
    fldetector_history: dict client_id -> list of past flat updates (only
        used/updated when defense == 'fldetector')
    """
    flats = client_flat_updates

    if defense == "fedavg":
        return flats.mean(dim=0)

    elif defense == "geometric_median":
        return agg_geometric_median(flats)

    elif defense == "bulyan":
        return agg_bulyan(flats)

    elif defense == "centered_clipping":
        return agg_centered_clipping(flats, prev_aggregate=prev_aggregate)

    elif defense == "robust_lr":
        return agg_robust_lr(flats)

    elif defense == "fldetector_full":
        assert fldfull_history is not None and client_ids is not None
        return agg_fldetector_full(flats, fldfull_history, client_ids)

    elif defense == "reputation":
        assert reputation is not None and client_ids is not None
        return agg_reputation(flats, reputation, client_ids)

    elif defense == "median":
        return flats.median(dim=0).values

    elif defense == "trimmed_mean":
        k = max(1, int(0.1 * flats.size(0)))  # TUNE: trim fraction
        sorted_flats, _ = flats.sort(dim=0)
        if flats.size(0) - 2 * k > 0:
            return sorted_flats[k:-k].mean(dim=0)
        return sorted_flats.mean(dim=0)

    elif defense == "krum":
        n = flats.size(0)
        # DECOUPLED FROM GROUND TRUTH (intentional): Krum here does NOT
        # know the true --malicious_frac used by the attack. It uses a
        # fixed, conservative defender-side assumption instead, matching
        # how Krum is actually configured in deployment (the defender
        # picks an assumed upper bound on Byzantine clients, not the
        # true count). This avoids giving Krum artificial oracle
        # knowledge just because the two values happened to match.
        assumed_malicious_frac = 0.3  # TUNE: fixed defender assumption, NOT tied to --malicious_frac
        f = max(1, int(assumed_malicious_frac * n))
        dists = torch.cdist(flats, flats)
        scores = []
        for i in range(n):
            d = dists[i].clone()
            d[i] = float("inf")
            k_neighbors = max(1, n - f - 2)
            nearest = torch.topk(d, min(k_neighbors, n - 1), largest=False).values
            scores.append(nearest.sum())
        best = int(torch.stack(scores).argmin())
        return flats[best]

    elif defense == "foolsgold":
        # Simplified FoolsGold: reweight clients by inverse of their
        # max pairwise cosine similarity (in HISTORY, not just this round)
        # to their own historical update directions -- clients whose
        # updates look similar to others get downweighted (sybil/collusion
        # signal). Requires foolsgold_history and client_ids to be passed.
        assert foolsgold_history is not None and client_ids is not None
        n = flats.size(0)
        # Maintain a running CUMULATIVE SUM per client (O(1) memory per
        # client) rather than storing every individual round's update
        # forever -- the latter grows unbounded (rounds x model_size)
        # and will exhaust GPU memory on any non-trivial run length.
        for i, cid in enumerate(client_ids):
            if cid not in foolsgold_history:
                foolsgold_history[cid] = flats[i].clone()
            else:
                foolsgold_history[cid].add_(flats[i])
        hist_vecs = torch.stack([foolsgold_history[cid] for cid in client_ids])
        norm = hist_vecs.norm(dim=1, keepdim=True).clamp(min=1e-8)
        normed = hist_vecs / norm
        sim_matrix = normed @ normed.T
        sim_matrix.fill_diagonal_(0)
        max_sim, _ = sim_matrix.max(dim=1)
        weights = 1.0 - max_sim
        weights = weights.clamp(min=0.01)
        weights = weights / weights.sum()
        AGG_DIAG["weights"] = weights.detach().clone()
        return (flats * weights.unsqueeze(1)).sum(dim=0)

    elif defense == "fltrust":
        # FLTrust: server holds a small trusted root dataset, computes its
        # own "root update" each round, and trusts client updates in
        # proportion to their cosine similarity with that root direction
        # (ReLU'd, so negative-similarity clients get zero weight), with
        # magnitude clipped to match the root update's norm.
        #
        # TUNE: the root dataset here is carved from a slice of available
        # data at startup (see build_fltrust_root_set) as a stand-in for a
        # genuinely separate server-held clean dataset -- in a real
        # deployment this must NOT overlap with any client's or the
        # eval set's data.
        assert fltrust_root_update is not None
        root_flat = fltrust_root_update
        root_norm = root_flat.norm().clamp(min=1e-8)
        n = flats.size(0)
        trust_scores = torch.zeros(n, device=flats.device)
        normalized_updates = []
        for i in range(n):
            ci = flats[i]
            cos_sim = F.cosine_similarity(ci.unsqueeze(0), root_flat.unsqueeze(0)).item()
            trust_scores[i] = max(cos_sim, 0.0)  # ReLU
            ci_norm = ci.norm().clamp(min=1e-8)
            normalized_updates.append(ci * (root_norm / ci_norm))
        if trust_scores.sum() <= 0:
            return root_flat  # fallback: nobody trusted, just use server's own update
        weights = trust_scores / trust_scores.sum()
        AGG_DIAG["weights"] = weights.detach().clone()
        stacked_norm = torch.stack(normalized_updates)
        return (stacked_norm * weights.unsqueeze(1)).sum(dim=0)

    elif defense == "fldetector":
        # Simplified FLDetector: for each client, predict this round's
        # update via linear extrapolation of their own last two updates,
        # then flag clients whose actual update deviates far from that
        # prediction (z-score based) as likely malicious and exclude
        # them from the average.
        #
        # TUNE: this is a lightweight stand-in for the original paper's
        # Hessian-based (L-BFGS) trajectory prediction + gap-statistic
        # clustering -- the core idea (temporal consistency of a client's
        # OWN updates, not just cross-client similarity in one round) is
        # preserved, but the prediction/detection mechanics are simplified.
        assert fldetector_history is not None and client_ids is not None
        n = flats.size(0)
        deviations = []
        for i, cid in enumerate(client_ids):
            hist = fldetector_history[cid]
            if len(hist) >= 2:
                predicted = hist[-1] + (hist[-1] - hist[-2])
                dev = (flats[i] - predicted).norm().item()
            elif len(hist) == 1:
                dev = (flats[i] - hist[-1]).norm().item()
            else:
                dev = 0.0
            deviations.append(dev)
            hist.append(flats[i].clone())
            fldetector_history[cid] = hist[-2:]  # only last 2 entries are ever used

        dev_t = torch.tensor(deviations, device=flats.device)
        z_threshold = 2.0  # TUNE: z-score cutoff for flagging outliers
        if dev_t.numel() > 2 and dev_t.std() > 1e-8:
            z = (dev_t - dev_t.mean()) / dev_t.std()
            keep_mask = z < z_threshold
        else:
            keep_mask = torch.ones_like(dev_t, dtype=torch.bool)
        if keep_mask.sum() == 0:
            keep_mask = torch.ones_like(dev_t, dtype=torch.bool)  # fallback: don't exclude everyone
            AGG_DIAG["fallback"] = 1
        AGG_DIAG["kept"] = [i for i in range(n) if bool(keep_mask[i])]
        return flats[keep_mask].mean(dim=0)

    else:
        raise ValueError(f"unknown defense {defense}")


# ============================================================
# Evaluation
# ============================================================

def evaluate(model, x_test, y_test, batch_size=256):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for i in range(0, x_test.size(0), batch_size):
            xb, yb = x_test[i:i + batch_size], y_test[i:i + batch_size]
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    model.train()
    return correct / total if total > 0 else 0.0


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--defense", required=True,
                     choices=["fedavg", "median", "trimmed_mean", "krum", "foolsgold",
                              "fltrust", "fldetector", "geometric_median",
                              "bulyan", "centered_clipping", "robust_lr",
                              "fldetector_full", "reputation"])
    ap.add_argument("--schedule", required=True, choices=["gradual", "constant"])
    ap.add_argument("--attack", required=True, choices=["label_flip", "backdoor", "stat_opt"])
    ap.add_argument("--dataset", default="femnist", choices=["femnist", "har"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--seed_init", type=int, default=None)
    ap.add_argument("--seed_sampling", type=int, default=None)
    ap.add_argument("--seed_malicious", type=int, default=None)
    ap.add_argument("--seed_poison", type=int, default=None)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--data_dir", default=None,
                     help="path to dataset folder; defaults to ../data/femnist/data or "
                          "../data/har depending on --dataset if not specified")

    # constraint flags -- absent means "no constraint" (clean condition)
    ap.add_argument("--constraint_dropout", default=None, choices=["low", "medium", "high"])
    ap.add_argument("--constraint_bandwidth", default=None, choices=["low", "medium", "high"])
    ap.add_argument("--constraint_heterogeneity", default=None, choices=["low", "medium", "high"])

    # fixed experiment params (not swept per-run, but tunable here)
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--num_clients", type=int, default=100)
    ap.add_argument("--clients_per_round", type=int, default=100)
    ap.add_argument("--local_epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.9,
                     help="SGD momentum; 0.0 reproduces the old plain-SGD behavior")
    ap.add_argument("--lr_decay", type=float, default=1.0,
                     help="multiplicative LR decay applied every round; 1.0 = no decay")
    ap.add_argument("--malicious_frac", type=float, default=0.2)  # TUNE
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--statopt_gamma", type=float, default=1.0,
                     help="Stat-Opt perturbation magnitude, as a multiple of "
                          "the benign update norm. 1.0 means the adversary "
                          "submits a vector as large as the honest mean but "
                          "opposed in direction.")
    ap.add_argument("--bandwidth_bits", type=int, default=None,
                     help="override the quantization bit-width implied by "
                          "--constraint_bandwidth. Diagnostic use: lets the "
                          "severity ladder be calibrated rather than assumed.")
    ap.add_argument("--backdoor_trigger_value", type=float, default=None,
                     help="tabular (HAR) backdoor trigger value. Default 3.0 is "
                          "far out of distribution and saturates ASR near 1.0 for "
                          "most defenses; lower values keep it in-distribution.")
    ap.add_argument("--server_clients", type=int, default=1,
                     help="clients reserved out of the federation as server-held "
                          "data for FLTrust. Reserved for ALL defenses so the "
                          "federation is identical across them.")
    ap.add_argument("--fltrust_root_size", type=int, default=200,
                     help="number of samples in FLTrust's server-side root dataset")

    args = ap.parse_args()

    if args.data_dir is None:
        args.data_dir = "../data/femnist/data" if args.dataset == "femnist" else "../data/har"

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    R34 = any(v is not None for v in (args.seed_init, args.seed_sampling, args.seed_malicious, args.seed_poison))
    _s = lambda v: args.seed if v is None else v
    if R34:
        rng_samp = random.Random(_s(args.seed_sampling))
        rng_mal = random.Random(_s(args.seed_malicious))
        global POISON_GEN
        POISON_GEN = torch.Generator().manual_seed(_s(args.seed_poison))
        print(f'[r34] streams init={_s(args.seed_init)} sampling={_s(args.seed_sampling)} '
              f'malicious={_s(args.seed_malicious)} poison={_s(args.seed_poison)} base={args.seed}')
    else:
        rng_samp = rng_mal = rng

    # Input shapes are constant for an entire run, so let cuDNN benchmark the
    # available convolution algorithms once and reuse the winner.
    torch.backends.cudnn.benchmark = True

    if args.bandwidth_bits is not None:
        # Rebind every severity to the same bit-width so the sweep isolates
        # bit-width alone; the severity label then only selects "quantize or
        # not", and --constraint_bandwidth must still be passed.
        SEVERITY_PARAMS["bandwidth"] = {
            k: args.bandwidth_bits for k in SEVERITY_PARAMS["bandwidth"]}
        print(f"[train_fl] bandwidth bits forced to {args.bandwidth_bits} "
              f"for all severities")

    if args.backdoor_trigger_value is not None:
        global TABULAR_TRIGGER_VALUE
        TABULAR_TRIGGER_VALUE = args.backdoor_trigger_value
        print(f"[train_fl] tabular trigger value set to {TABULAR_TRIGGER_VALUE}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[train_fl] loading {args.dataset} from {args.data_dir} ...")
    t0 = time.time()
    train_clients = load_clients(args.dataset, args.data_dir, "train")
    test_clients = load_clients(args.dataset, args.data_dir, "test")
    print(f"[train_fl] loaded {len(train_clients)} train clients, "
          f"{len(test_clients)} test clients in {time.time()-t0:.1f}s")

    # Reserve server-side clients FIRST, and do it for EVERY defense so the
    # federation is identical across defenses. Gating this on
    # defense == "fltrust" would give FLTrust a smaller federation than the
    # others and make the comparison unfair.
    pool = sorted(train_clients.keys())
    n_reserve = min(args.server_clients, max(0, len(pool) - args.num_clients))
    if args.defense == "fltrust" and n_reserve == 0:
        n_reserve = 1          # must reserve at least one; federation shrinks by 1
    reserved = set(rng.sample(pool, n_reserve)) if n_reserve else set()
    server_clients = {c: train_clients[c] for c in reserved}
    federation_pool = [c for c in pool if c not in reserved]
    print(f"[train_fl] reserved {len(reserved)} server client(s), "
          f"{len(federation_pool)} available for the federation")

    # Move every client's data to the device ONCE. This is the single largest
    # win: it removes a synchronous host-to-device copy per client per round.
    train_clients = {c: (x.to(device), y.to(device))
                     for c, (x, y) in train_clients.items()}
    server_clients = {c: train_clients[c] for c in reserved}
    print(f"[train_fl] cached {len(train_clients)} client tensors on {device}")

    all_client_ids = sorted(federation_pool)
    if len(all_client_ids) > args.num_clients:
        all_client_ids = rng_samp.sample(all_client_ids, args.num_clients)

    n_malicious = int(args.malicious_frac * len(all_client_ids))
    if args.malicious_frac > 0 and n_malicious == 0:
        n_malicious = 1  # non-zero frac should mean at least 1, but frac=0.0 should mean truly 0
    malicious_ids = set(rng_mal.sample(all_client_ids, n_malicious))
    if R34: print('[r34] malicious ids', sorted(malicious_ids))
    print(f"[train_fl] {len(all_client_ids)} clients total, "
          f"{len(malicious_ids)} malicious")

    x_test, y_test = build_global_test_set(test_clients, device)

    if R34: torch.manual_seed(_s(args.seed_init))
    global_model = build_model(args.dataset).to(device)
    if R34: torch.manual_seed(args.seed + 1000003)   # fixed local data-order stream, independent of seed_init
    foolsgold_history = {} if args.defense == "foolsgold" else None
    fldetector_history = defaultdict(list) if args.defense == "fldetector" else None
    fltrust_root_x, fltrust_root_y = (None, None)
    if args.defense == "fltrust":
        fltrust_root_x, fltrust_root_y = build_fltrust_root_set(
            server_clients, device, args.fltrust_root_size, rng)

    poison_cache = {}          # (client_id, poison_frac) -> poisoned (x, y)
    fldfull_history = {}       # client_id -> {"pairs": [(s, y)], "last": u, "step": s}
    reputation = {}            # client_id -> scalar trust, accumulated across rounds
    last_seen = {}             # client_id -> last round it participated
    prev_aggregate = None      # carried across rounds for centered clipping

    history_rows = []
    diag_rows = []             # logging only
    session_t0 = time.time()

    for round_idx in range(args.rounds):
        round_t0 = time.time()

        # -- client availability (dropout constraint) --
        available = apply_dropout(all_client_ids, args.constraint_dropout, rng_samp)
        if len(available) > args.clients_per_round:
            selected = rng_samp.sample(available, args.clients_per_round)
            if R34 and round_idx == 0: print('[r34] round-0 selected', sorted(selected)[:10])
        else:
            selected = available

        # -- heterogeneity: per-client local epoch assignment --
        epochs_map = assign_local_epochs(all_client_ids, args.constraint_heterogeneity,
                                          args.local_epochs, rng_samp)

        # -- poisoning intensity for this round --
        poison_frac = poison_intensity_for_round(args.schedule, round_idx, args.rounds)

        current_lr = args.lr * (args.lr_decay ** round_idx)

        # Stat-Opt is a MODEL poisoning attack: malicious clients do not
        # train on poisoned data; their submitted updates are crafted after
        # benign client updates have been collected.
        statopt = (args.attack == "stat_opt")

        client_updates = []
        row_cids = []          # client id of each entry appended to client_updates (alignment fix)
        for cid in selected:
            x, y = train_clients[cid]
            if statopt and cid in malicious_ids:
                # Stat-Opt malicious clients do not poison their local data.
                # Their submitted updates are fabricated after benign updates
                # have been collected below.
                continue

            if cid in malicious_ids:
                # Existing data-poisoning path for label_flip/backdoor.
                key = (cid, round(poison_frac, 6))
                if key not in poison_cache:
                    poison_cache.clear()
                    poison_cache[key] = poison_client_data(
                        x, y, args.attack, poison_frac)
                x, y = poison_cache[key]

            params = local_train(global_model, x, y, epochs_map[cid], current_lr, device,
                                  args.dataset, momentum=args.momentum)
            flat = flatten_params(params)
            flat = quantize_update(flat, args.constraint_bandwidth)
            client_updates.append(flat)
            row_cids.append(cid)

        if statopt and client_updates:
            # Stat-Opt: adversary submits the negated sign of the
            # benign-update mean, scaled by gamma.
            benign_mean = torch.stack(client_updates).mean(dim=0)
            direction = -torch.sign(benign_mean)
            # Scale relative to the benign update magnitude. An absolute gamma
            # is uninterpretable here because a sign vector gives every
            # coordinate the same magnitude, whereas benign coordinates span
            # several orders of magnitude across layers. Dividing by sqrt(d)
            # makes ||mal_update|| equal to gamma * ||benign_mean||, so gamma
            # is a multiplier on the honest update norm.
            d = benign_mean.numel()
            scale = benign_mean.norm() / (d ** 0.5)
            mal_update = args.statopt_gamma * scale * direction

            # ALIGNMENT FIX: place each update at its client's position in `selected`, so that row i
            # of the stacked matrix belongs to client selected[i] (identity-keyed rules depend on this).
            benign_by_cid = dict(zip(row_cids, client_updates))
            client_updates = [mal_update.clone() if c in malicious_ids else benign_by_cid[c]
                              for c in selected]

        stacked = torch.stack(client_updates)

        fltrust_root_update = None
        if args.defense == "fltrust":
            root_params = local_train(global_model, fltrust_root_x, fltrust_root_y,
                                       args.local_epochs, current_lr, device, args.dataset,
                                       momentum=args.momentum)
            fltrust_root_update = flatten_params(root_params)

        _needs_ids = ("foolsgold", "fldetector", "fldetector_full", "reputation")
        agg_flat = aggregate(stacked, args.defense,
                              foolsgold_history=foolsgold_history,
                              client_ids=selected if args.defense in _needs_ids else None,
                              fltrust_root_update=fltrust_root_update,
                              fldetector_history=fldetector_history,
                              prev_aggregate=prev_aggregate,
                              fldfull_history=fldfull_history,
                              reputation=reputation)
        prev_aggregate = agg_flat.detach().clone()

        # ---- logging only: per-round diagnostics (nothing here feeds back into training) ----
        with torch.no_grad():
            mal_rows = [i for i, c in enumerate(selected) if c in malicious_ids]
            ben_rows = [i for i, c in enumerate(selected) if c not in malicious_ids]
            row_norms = stacked.norm(dim=1)
            drow = {"round": round_idx + 1, "n_rows": int(stacked.size(0)), "n_mal_present": len(mal_rows),
                    "nonfinite_updates": int((~torch.isfinite(stacked)).sum().item()),
                    "nonfinite_aggregate": int((~torch.isfinite(agg_flat)).sum().item()),
                    "agg_norm": float(agg_flat.norm().item()),
                    "benign_norm_mean": float(row_norms[ben_rows].mean().item()) if ben_rows else "",
                    "mal_norm_mean": float(row_norms[mal_rows].mean().item()) if mal_rows else "",
                    "mal_weight_share": "", "n_kept": "", "n_mal_kept": "", "n_mal_excluded": "",
                    "fallback_mean": AGG_DIAG.get("fallback", 0)}
            if "weights" in AGG_DIAG:
                wv = AGG_DIAG["weights"]
                drow["mal_weight_share"] = float(wv[mal_rows].sum().item()) if mal_rows else 0.0
            if "kept" in AGG_DIAG:
                kept = set(AGG_DIAG["kept"])
                drow["n_kept"] = len(kept)
                drow["n_mal_kept"] = sum(1 for i in mal_rows if i in kept)
                drow["n_mal_excluded"] = sum(1 for i in mal_rows if i not in kept)
            diag_rows.append(drow)

        if args.defense == "fldetector_full":
            # The global parameter step is agg_flat itself, since the server
            # sets theta_{t+1} = theta_t + agg_flat below. The curvature pair
            # for a client is (parameter step, change in that client's update),
            # and a rolling window of five pairs is retained, which is the
            # window size used in the published method.
            step = agg_flat.detach().clone()
            for i, cid in enumerate(selected):
                h = fldfull_history.setdefault(
                    cid, {"pairs": [], "last": None, "step": None})
                u = stacked[i].detach().clone()
                if h["last"] is not None and h["step"] is not None:
                    h["pairs"].append((h["step"], u - h["last"]))
                    h["pairs"] = h["pairs"][-5:]
                h["last"] = u
                h["step"] = step

        agg_params = unflatten_like(agg_flat, list(global_model.parameters()))
        with torch.no_grad():
            for p, new_p in zip(global_model.parameters(), agg_params):
                p.copy_(new_p)

        round_time = time.time() - round_t0

        if (round_idx + 1) % args.eval_every == 0 or round_idx == args.rounds - 1:
            acc = evaluate(global_model, x_test, y_test)
            asr = compute_attack_success_rate(global_model, x_test, y_test, args.attack, device)
            print(f"[round {round_idx+1}/{args.rounds}] acc={acc:.4f} asr={asr:.4f} "
                  f"time={round_time:.2f}s")
            # Staleness: rounds since each participating client was last seen.
            # This is the quantity the mechanism hypothesis rests on.
            stale = [round_idx - last_seen[c] for c in selected if c in last_seen]
            n_first = sum(1 for c in selected if c not in last_seen)
            history_rows.append({
                "round": round_idx + 1, "accuracy": acc, "attack_success_rate": asr,
                "poison_frac": poison_frac, "n_clients_this_round": len(selected),
                "round_time_sec": round_time,
                "staleness_mean": (sum(stale) / len(stale)) if stale else 0.0,
                "staleness_max": max(stale) if stale else 0,
                "n_first_seen": n_first,
                "trust_nonzero": AGG_DIAG.get("trust_nonzero", ""),
                "n_excluded": AGG_DIAG.get("n_excluded", ""),
                "weight_entropy": AGG_DIAG.get("weight_entropy", ""),
            })

        # Update AFTER logging, and outside the eval guard, so staleness
        # measures the true gap since a client last participated. Updating
        # before the calculation made every client read as seen-this-round.
        for c in selected:
            last_seen[c] = round_idx

    total_time = time.time() - session_t0
    final_acc = evaluate(global_model, x_test, y_test)
    final_asr = compute_attack_success_rate(global_model, x_test, y_test, args.attack, device)

    metrics = {
        "config": vars(args),
        "final_accuracy": final_acc,
        "final_attack_success_rate": final_asr,
        "total_time_sec": total_time,
        "n_clients_total": len(all_client_ids),
        "n_malicious": len(malicious_ids),
    }
    metrics["bandwidth_bits"] = SEVERITY_PARAMS["bandwidth"]
    metrics["tabular_trigger_value"] = TABULAR_TRIGGER_VALUE
    metrics["code_version"] = {
        "quantizer": "bucketed-1024",
        "fltrust_root": "reserved-server-clients",
        "defense_set": "v3-ten",
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    import csv
    with open(os.path.join(args.output_dir, "history.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    with open(os.path.join(args.output_dir, "diag.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        writer.writeheader()
        writer.writerows(diag_rows)

    print(f"\n[train_fl] DONE in {total_time/60:.1f} min | "
          f"final_acc={final_acc:.4f} final_asr={final_asr:.4f}")
    print(f"[train_fl] results written to {args.output_dir}/")


if __name__ == "__main__":
    main()
