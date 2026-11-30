"""Report paired differences between the three frozen Pong training arms."""

import argparse
import json
from pathlib import Path

import numpy as np

from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file


def read(path):
    return json.loads(path.read_text())


def review(root):
    freeze = read(root / "freeze.json")
    protocol = root / "protocol.json"
    if sha256_file(protocol) != freeze["protocol_sha256"]:
        raise ValueError("pool study protocol changed after freezing")
    cfg = read(protocol)
    path = root / "formal-openings.json"
    if sha256_file(path) != freeze["openings_sha256"]:
        raise ValueError("pool study holdout checksum differs")
    cases = read(path)["cases"]
    first, last = cfg["test_opening_seeds_inclusive"]
    if len(cases) != last - first + 1 or {case["seed"] for case in cases} != set(range(first, last + 1)):
        raise ValueError("the pooled study has incomplete opening families")
    if len({case["obs_sha256"] for case in cases}) != len(cases):
        raise ValueError("the pooled study has duplicate opening stacks")
    expected = [(case["id"], case["seed"], case["prefix"], case["obs_sha256"]) for case in cases]
    outcome = {}
    statistics = {}
    for arm in cfg["training_pool_arms"]:
        matrices = []
        per_seed = {}
        for seed in cfg["training_seeds"]:
            path = root / f"test-{arm}-{seed}.json"
            metric = read(path)
            if (metric["agent_sha256"] != freeze["students"][arm][str(seed)]["sha256"]
                    or metric["openings_sha256"] != freeze["openings_sha256"]
                    or metric["target_sha256"] != cfg["target_sha256"]
                    or metric["target_epsilon"] != cfg["target_epsilon"]
                    or metric["agent_architecture"] != cfg["architecture"]):
                raise ValueError(f"incorrect frozen policy or condition for {path}")
            games = metric["games"]
            actual = [(game["case_id"], game["seed"], game["prefix"], game["start_obs_sha256"]) for game in games]
            if expected != actual:
                raise ValueError(f"the evaluated games differ from the holdout in {path}")
            scores = [game["challenger_score"] - game["target_score"] for game in games]
            wins = [game["terminated"] and score > 0 for game, score in zip(games, scores, strict=True)]
            matrices.append(wins)
            per_seed[str(seed)] = {"wins": sum(wins), "games": len(games),
                                   "mean_score_margin": float(np.mean(scores)),
                                   "timeouts": sum(game["timeout"] for game in games),
                                   "sha256": sha256_file(path)}
        outcome[arm] = np.asarray(matrices, dtype=np.int8)
        statistics[arm] = {"win_rate": float(outcome[arm].mean()), "seeds": per_seed}
    nseeds, nfamilies = outcome["uniform"].shape
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    n = cfg["bootstrap_replicates"]
    rolling_seeds = rng.integers(nseeds, size=(n, nseeds, 1))
    rolling_families = rng.integers(nfamilies, size=(n, 1, nfamilies))
    contrasts = {}
    for treatment, control in (("ranked-failure", "random-failure"), ("ranked-failure", "uniform"), ("random-failure", "uniform")):
        delta = outcome[treatment] - outcome[control]
        estimates = delta[rolling_seeds, rolling_families].mean(axis=(1, 2))
        lower, upper = map(float, np.quantile(estimates, (0.025, 0.975)))
        contrasts[f"{treatment}_minus_{control}"] = {"win_rate_difference": float(delta.mean()),
                                                     "crossed_bootstrap_95_percent": [lower, upper]}
    primary = contrasts["ranked-failure_minus_random-failure"]
    return {"arms": statistics, "contrasts": contrasts,
            "positive_primary_evidence": primary["crossed_bootstrap_95_percent"][0] > 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = review(args.directory)
    atomic_write_json(args.directory / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
