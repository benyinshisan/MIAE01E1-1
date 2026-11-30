"""Check alignment, action ambiguity and phase observability on a held-out set."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from miae01_dqn.pong_arena import EXPECTED_ACTION_MAPPING, PONG_ROM_SHA256
from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file


def load(path):
    with np.load(path, allow_pickle=False) as source:
        obs = source["observations"]
        actions = source["actions"]
        phases = source["phases"]
        families = source["opening_seeds"]
    if obs.dtype != np.uint8 or obs.shape[1:] != (4, 84, 84) or not len(obs):
        raise ValueError(f"unexpected observation array in {path}")
    for data, exclusive_max in ((actions, 6), (phases, 3)):
        if (data.shape != (len(obs),) or not np.issubdtype(data.dtype, np.integer)
                or data.min() < 0 or data.max() >= exclusive_max):
            raise ValueError(f"unexpected action or phase labels in {path}")
    if families.shape != (len(obs),) or not np.issubdtype(families.dtype, np.integer):
        raise ValueError(f"unexpected family array in {path}")
    return obs, actions, phases, families


def feature_batches(obs):
    # Pool the same pixels available to the eventual student. Keep all four
    # times so the lightweight probe can use motion as well as position.
    batches = []
    for offset in range(0, len(obs), 256):
        values = torch.from_numpy(obs[offset:offset + 256]).float().div_(255)
        batches.append(F.avg_pool2d(values, 4).flatten(1))
    return torch.cat(batches)


def digest_counts(obs, actions, phases):
    action_cells = {}
    phase_cells = {}
    for frame, action, phase in zip(obs, actions, phases, strict=True):
        key = hashlib.sha256(frame).digest()
        action_cells.setdefault(key, Counter())[int(action)] += 1
        phase_cells.setdefault(key, Counter())[int(phase)] += 1
    return action_cells, phase_cells


def conflict_summary(cells):
    total = sum(sum(counts.values()) for counts in cells.values())
    return {"unique_stacks": len(cells), "conflicting_stacks": sum(len(v) > 1 for v in cells.values()),
            "in_sample_majority_label_ceiling": sum(max(v.values()) for v in cells.values()) / total}


def counts_by_phase(actions, phases):
    return np.bincount(phases.astype(np.int64) * 6 + actions, minlength=18).reshape(3, 6).tolist()


def probe(train_x, train_y, val_x, val_y, seed):
    torch.manual_seed(seed)
    train_y = torch.from_numpy(train_y.astype(np.int64))
    val_y = torch.from_numpy(val_y.astype(np.int64))
    groups = [torch.where(train_y == phase)[0] for phase in range(3)]
    if min(map(len, groups)) == 0 or len(torch.unique(val_y)) != 3:
        raise RuntimeError("phase coverage missing from training or validation")
    model = nn.Sequential(nn.Linear(train_x.shape[1], 64), nn.ReLU(), nn.Linear(64, 3))
    optim = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(360):
        chosen = torch.cat([rows[torch.randint(len(rows), (64,))] for rows in groups])
        optim.zero_grad(set_to_none=True)
        F.cross_entropy(model(train_x[chosen]), train_y[chosen]).backward()
        optim.step()
    with torch.no_grad():
        predicted = model(val_x).argmax(1)
    confusion = torch.bincount(val_y * 3 + predicted, minlength=9).reshape(3, 3)
    return {"validation_confusion": confusion.tolist(),
            "validation_phase_recall": (confusion.diag() / confusion.sum(dim=1)).tolist(),
            "validation_waiting_recall": float(confusion[1:, 1:].sum() / confusion[1:].sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=29102)
    args = parser.parse_args()
    torch.set_num_threads(1)
    obs, actions, phases, families = load(args.train)
    vobs, vactions, vphases, vfamilies = load(args.validation)
    if set(families) & set(vfamilies):
        raise RuntimeError("opening families overlap across the probe split")
    train_actions, train_phases = digest_counts(obs, actions, phases)
    val_actions, val_phases = digest_counts(vobs, vactions, vphases)
    held = []
    seen = set(train_actions)
    for index, stack in enumerate(vobs):
        digest = hashlib.sha256(stack).digest()
        if digest not in seen:
            seen.add(digest)
            held.append(index)
    phase_result = probe(feature_batches(obs), phases, feature_batches(vobs[held]), vphases[held], args.seed)
    report = {
        "scope": "development-only, pooled-pixel shallow probe",
        "phase_order": ["rally", "left_waiting", "right_waiting"],
        "action_mapping": list(EXPECTED_ACTION_MAPPING), "rom_sha256": PONG_ROM_SHA256,
        "train_sha256": sha256_file(args.train), "validation_sha256": sha256_file(args.validation),
        "training_families": len(set(families)), "validation_families": len(set(vfamilies)),
        "shared_observation_stacks": len(set(train_actions) & set(val_actions)),
        "probe_validation_unique_unseen_stacks": len(held),
        "training_action_by_phase": counts_by_phase(actions, phases),
        "validation_action_by_phase": counts_by_phase(vactions, vphases),
        "training_action_conflicts": conflict_summary(train_actions),
        "validation_action_conflicts": conflict_summary(val_actions),
        "training_phase_conflicts": conflict_summary(train_phases),
        "validation_phase_conflicts": conflict_summary(val_phases),
        "phase_probe": phase_result,
    }
    atomic_write_json(args.out, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
