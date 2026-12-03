"""Verify the frozen evaluation matrix and report its crossed bootstrap interval."""

import argparse
import json
from pathlib import Path

import numpy as np

from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file


def read(path):
    return json.loads(path.read_text())


def summarize(root):
    freeze = read(root / "formal-freeze.json")
    config_path = root / "formal-protocol.json"
    config = read(config_path)
    if sha256_file(config_path) != freeze["protocol_sha256"]:
        raise ValueError("formal protocol checksum differs")
    opening_path = root / "openings/formal-openings.json"
    if sha256_file(opening_path) != freeze["opening_sha256"]:
        raise ValueError("formal opening checksum differs")
    cases = read(opening_path)["cases"]
    identities = [(case["id"], case["seed"], case["prefix"], case["obs_sha256"]) for case in cases]
    first, last = config["opening_seeds_inclusive"]
    if len(cases) != last - first + 1 or {case["seed"] for case in cases} != set(range(first, last + 1)):
        raise ValueError("incorrect formal opening families")
    if len({case["obs_sha256"] for case in cases}) != len(cases):
        raise ValueError("formal opening observation hashes repeat")
    matrix = []
    summaries = {}
    for seed in config["training_seeds"]:
        path = root / f"formal-seed-{seed}.json"
        evidence = read(path)
        expected = (freeze["students"][str(seed)]["sha256"], freeze["opening_sha256"],
                    config["target_sha256"], config["target_epsilon"], config["architecture"])
        keys = ("agent_sha256", "openings_sha256", "target_sha256", "target_epsilon", "agent_architecture")
        if tuple(evidence[key] for key in keys) != expected:
            raise ValueError(f"evaluation identity differs for seed {seed}")
        games = evidence["games"]
        if [(g["case_id"], g["seed"], g["prefix"], g["start_obs_sha256"]) for g in games] != identities:
            raise ValueError(f"games do not match manifest for seed {seed}")
        wins = [bool(game["terminated"] and game["challenger_score"] > game["target_score"]) for game in games]
        matrix.append(wins)
        summaries[str(seed)] = {
            "wins": sum(wins), "games": len(games), "timeouts": sum(game["timeout"] for game in games),
            "left_serve_penalties": sum(game["serve_penalties_left"] for game in games),
            "mean_margin": sum(game["challenger_score"] - game["target_score"] for game in games) / len(games),
            "evaluation_sha256": sha256_file(path),
        }
    values = np.asarray(matrix)
    rng = np.random.default_rng(config["bootstrap_seed"])
    size = config["bootstrap_replicates"]
    seed_draw = rng.integers(values.shape[0], size=(size, values.shape[0], 1))
    family_draw = rng.integers(values.shape[1], size=(size, 1, values.shape[1]))
    estimates = values[seed_draw, family_draw].mean(axis=(1, 2))
    lower, upper = map(float, np.quantile(estimates, (0.025, 0.975)))
    average = float(values.mean())
    return {
        "training_seeds": summaries,
        "mean_win_rate": average,
        "crossed_bootstrap_95_percent": [lower, upper],
        "passed": average >= config["minimum_mean_win_rate"] and lower > config["required_lower_bound_95_percent"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = summarize(args.directory)
    atomic_write_json(args.directory / "formal-gate.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
