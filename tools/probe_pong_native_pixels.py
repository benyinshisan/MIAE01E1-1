"""Check whether native gray pixels preserve the rally/serve signal lost to pooling."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.directory
    gate = json.loads((root / "data-gate.json").read_text())
    train_path = root / "train.npz"
    validation_path = root / "validation.npz"
    for name, path in (("train", train_path), ("validation", validation_path)):
        if sha256_file(path) != gate["checked"][name]["sha256"]:
            raise ValueError(f"unexpected {name} dataset digest")
    with np.load(train_path, allow_pickle=False) as data:
        seen = {hashlib.sha256(stack).digest() for stack in data["observations"]}
    with np.load(validation_path, allow_pickle=False) as data:
        observations = data["observations"]
        phases = data["phases"]
        actions = data["actions"]
    # 84 x 84 arena geometry. Omit scoreboard, border and paddle columns.
    # The stationary center field measures 87 in the training trajectories.
    confusion = np.zeros((3, 2), dtype=np.int64)
    action_confusion = np.zeros((2, 2), dtype=np.int64)
    for stack, phase, action in zip(observations, phases, actions, strict=True):
        digest = hashlib.sha256(stack).digest()
        if digest in seen:
            continue
        seen.add(digest)
        waiting = int(stack[-1, 14:77, 11:73].max() < 90)
        confusion[phase, waiting] += 1
        action_confusion[int(action in (1, 4, 5)), waiting] += 1
    rally_recall = float(confusion[0, 0] / confusion[0].sum())
    waiting_recall = float(confusion[1:, 1].sum() / confusion[1:].sum())
    observed = {**gate["observed"], "rally_recall": rally_recall, "waiting_recall": waiting_recall}
    report = {
        "scope": "development-only native-pixel follow-up to the failed pooled phase probe",
        "method": {"stack_frame": -1, "row_slice": [14, 77], "column_slice": [11, 73],
                   "waiting_if_max_below": 90},
        "checked": gate["checked"], "original_gate_sha256": sha256_file(root / "data-gate.json"),
        "phase_rows": ["rally", "left_waiting", "right_waiting"],
        "prediction_columns": ["rally", "waiting"],
        "phase_confusion": confusion.tolist(),
        "teacher_action_rows": ["no_fire", "fire"],
        "teacher_fire_confusion": action_confusion.tolist(),
        "observed": observed, "minima": gate["minima"],
        "passed": all(observed[key] >= value for key, value in gate["minima"].items()),
    }
    atomic_write_json(args.out, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
