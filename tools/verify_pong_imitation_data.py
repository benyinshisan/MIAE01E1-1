"""Replay persisted Pong demonstrations and check the pilot training gate."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from miae01_dqn.pong_arena import EXPECTED_ACTION_MAPPING, PongArena, ball_tracker, load_pong_policy
from miae01_dqn.pong_challenger import load_holdout_cases, stack_sha256
from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file


def read(path):
    return json.loads(path.read_text())


def replay(out, split, config):
    openings = out / "openings" / f"{split}-openings.json"
    path = out / f"{split}.npz"
    meta = read(path.with_suffix(".json"))
    if meta["npz_sha256"] != sha256_file(path):
        raise ValueError(f"dataset checksum differs for {split}")
    if meta["openings"]["sha256"] != sha256_file(openings):
        raise ValueError(f"opening manifest checksum differs for {split}")
    if meta["target"]["sha256"] != config["target_sha256"]:
        raise ValueError(f"target checkpoint checksum differs for {split}")
    target = load_pong_policy(meta["target"]["path"], config["target_sha256"],
                              epsilon=config["target_epsilon"])
    cases = load_holdout_cases(openings)
    fields = ("observations", "case_indices", "actions", "right_actions", "opening_seeds",
              "decision_indices", "frames", "phases", "behavior_actions", "target_seeds")
    with np.load(path, allow_pickle=False) as data:
        arrays = {field: data[field] for field in fields}
    observations = arrays["observations"]
    identifiers = arrays["case_indices"]
    budget_key = "training_decisions" if split == "train" else "validation_decisions"
    if any(len(array) != config[budget_key] for array in arrays.values()):
        raise ValueError(f"collection budget differs for {split}")
    if set(identifiers) != set(range(len(cases))):
        raise ValueError(f"some opening families are missing for {split}")
    for index, case in enumerate(cases):
        rows = np.flatnonzero(identifiers == index)
        seed = meta["per_case"][index]["target_policy_seed"]
        if not np.all(arrays["target_seeds"][rows] == seed):
            raise ValueError(f"target policy seed differs for {case.id}")
        target.rng = np.random.default_rng(seed)
        with PongArena(max_frames=config["max_match_frames"]) as arena:
            if arena.action_mapping != EXPECTED_ACTION_MAPPING:
                raise ValueError("Pong action mapping differs")
            other = arena.reset(case.seed, case.prefix_list())
            if stack_sha256(other) != case.obs_sha256:
                raise ValueError(f"starting observation differs for {case.id}")
            for step, row in enumerate(rows):
                ram = arena.ram
                phase = 0 if ram[0x0C] & 0xF0 else 1 if ram[0x12] == 0 else 2
                action = int(arrays["actions"][row])
                right = int(arrays["right_actions"][row])
                if (not np.array_equal(other, observations[row])
                        or arrays["opening_seeds"][row] != case.seed
                        or arrays["decision_indices"][row] != step
                        or arrays["frames"][row] != arena.frames
                        or arrays["phases"][row] != phase
                        or right != target(other)
                        or action != ball_tracker(arena)
                        or action != arrays["behavior_actions"][row]):
                    raise ValueError(f"{split} replay mismatch at {case.id} decision {step}")
                other, _, _, terminated, truncated, _ = arena.step(right, action)
                if (terminated or truncated) and step != len(rows) - 1:
                    raise ValueError(f"{split} replay has actions after game completion")
    return {"decisions": len(observations), "families": len(cases), "sha256": meta["npz_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.directory
    config = read(out / "protocol.json")
    probe = read(out / "phase-probe.json")
    data_gate = config["data_gate"]
    checked = {split: replay(out, split, config) for split in ("train", "validation")}
    if any(probe[f"{split}_sha256"] != evidence["sha256"] for split, evidence in checked.items()):
        raise ValueError("the phase probe ran on different datasets")
    results = {
        "rally_recall": probe["phase_probe"]["validation_phase_recall"][0],
        "waiting_recall": probe["phase_probe"]["validation_waiting_recall"],
        "training_exact_action_majority_ceiling": probe["training_action_conflicts"]["in_sample_majority_label_ceiling"],
        "validation_left_waiting_fire_labels": probe["validation_action_by_phase"][1][1],
    }
    minima = {
        "rally_recall": data_gate["minimum_validation_rally_recall"],
        "waiting_recall": data_gate["minimum_validation_waiting_recall"],
        "training_exact_action_majority_ceiling": data_gate["minimum_training_exact_action_majority_ceiling"],
        "validation_left_waiting_fire_labels": data_gate["minimum_validation_left_waiting_fire_labels"],
    }
    report = {"checked": checked, "observed": results, "minima": minima,
              "passed": all(results[key] >= limit for key, limit in minima.items())}
    atomic_write_json(out / "data-gate.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
