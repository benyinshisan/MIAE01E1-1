"""Independently replay a fixed subset of the formal matrix with shared arena code."""

import argparse
import json
from pathlib import Path

import torch

from miae01_dqn.pong_arena import load_pong_policy
from miae01_dqn.pong_challenger import evaluate_cases, load_holdout_cases
from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file
from tools.pong_imitation_native import load_imitation_policy


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--student-dir", type=Path, required=True,
                        help="directory containing agent-29102.pt, agent-29103.pt and agent-29104.pt")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.root
    plan = read(root / "formal-protocol.json")
    freeze = read(root / "formal-freeze.json")
    path = root / "openings/formal-openings.json"
    if sha256_file(path) != freeze["opening_sha256"]:
        raise ValueError("formal starting manifest digest changed")
    if sha256_file(root / "formal-protocol.json") != freeze["protocol_sha256"]:
        raise ValueError("formal protocol digest changed")
    openings = load_holdout_cases(path)
    positions = [0, 49, 99]
    cases = [openings[position] for position in positions]
    target = load_pong_policy(args.target, plan["target_sha256"], epsilon=plan["target_epsilon"])
    checked = []
    for raw_seed, model in freeze["students"].items():
        weights = args.student_dir / f"agent-{raw_seed}.pt"
        policy = load_imitation_policy(weights, model["sha256"], architecture=plan["architecture"])
        original = read(root / f"formal-seed-{raw_seed}.json")["games"]
        observed = evaluate_cases(cases, target_policy=target, challenger_policy=policy).as_dict()["records"]
        keys = ("case_id", "start_obs_sha256", "challenger_score", "target_score", "terminated", "truncated",
                "frames", "decisions", "ordinary_points", "serve_penalties")
        for index, replay in zip(positions, observed, strict=True):
            expected = original[index]
            if [replay[key] for key in keys] != [expected[key] for key in keys]:
                raise ValueError(f"seed {raw_seed}, row {index} differs from replay")
            checked.append({"seed": raw_seed, "position": index, "case_id": replay["case_id"]})
    atomic_write_json(args.out, {"verified_games": len(checked), "records": checked})
    print(f"verified {len(checked)} independent full-game replays", flush=True)


if __name__ == "__main__":
    main()
