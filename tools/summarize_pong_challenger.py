"""Recompute paired challenger results from saved training and match records."""

import argparse
import json
from pathlib import Path

import numpy as np

from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def outcome(rows, keep=None):
    rows = [row for row, include in zip(rows, keep, strict=True) if include] if keep is not None else rows
    return {
        "games": len(rows),
        "wins": sum(normal_win(row) for row in rows),
        "timeouts": sum(row["status"] == "timeout" for row in rows),
        "ties": sum(row["status"] == "tie" for row in rows),
        "mean_margin": float(np.mean([row["challenger_score"] - row["target_score"] for row in rows])) if rows else None,
        "ordinary_points": sum(row["ordinary_points"] for row in rows),
        "serve_penalties": sum(row["serve_penalties"] for row in rows),
        "ambiguous_events": sum(row["ambiguous"] for row in rows),
    }


def normal_win(row):
    return bool(row["terminated"] and row["challenger_score"] > row["target_score"])


def opening_keys(rows):
    return [(row["case_id"], row["seed"], row["prefix"], row["start_obs_sha256"]) for row in rows]


def summarize(root, manifest, seeds, decisions, games, diagnostic_games):
    manifest_digest = sha256_file(manifest)
    scenarios = read(manifest)
    source_hashes = {case["obs_sha256"] for case in scenarios["cases"] if case["split"] != "holdout"}
    per_seed = []
    normal_keys = hard_keys = None
    paired_wins = {"uniform": [], "guided": []}
    for seed in seeds:
        directory = root / f"seed-{seed}"
        training = read(directory / "paired_results.json")
        budget = {arm: {key: data[key] for key in ("decisions", "updates", "target_syncs")}
                  for arm, data in training["arms"].items()}
        if (training["manifest_sha256"] != manifest_digest
                or training["training_seed"] != seed
                or budget["uniform"] != budget["guided"]
                or budget["uniform"]["decisions"] != decisions):
            raise ValueError(f"seed {seed}: training artifact does not match paired protocol")
        metrics = {}
        normal_rows = {}
        for arm in ("uniform", "guided"):
            report = read(directory / f"{arm}_evaluation.json")
            condition = report["condition"]
            if (condition["manifest_sha256"] != manifest_digest
                    or condition["target_sha256"] != scenarios["target_sha256"]
                    or condition["challenger_sha256"] != sha256_file(directory / f"{arm}_agent.pt")
                    or condition["training_seed"] != seed or condition["arm"] != arm):
                raise ValueError(f"seed {seed} {arm}: evaluation artifact identity mismatch")
            rows = report["normal"]["records"]
            hard = report["holdout"]["records"]
            keys = opening_keys(rows)
            diagnostic_keys = opening_keys(hard)
            if normal_keys is None:
                normal_keys, hard_keys = keys, diagnostic_keys
                normal_hashes = {entry[3] for entry in keys}
                hard_hashes = {entry[3] for entry in diagnostic_keys}
                if (len(normal_hashes) != games or len(hard_hashes) != diagnostic_games
                        or source_hashes & (normal_hashes | hard_hashes) or normal_hashes & hard_hashes):
                    raise ValueError("evaluation openings are duplicated or overlap study data")
            if len(rows) != games or len(hard) != diagnostic_games or keys != normal_keys or diagnostic_keys != hard_keys:
                raise ValueError(f"seed {seed} {arm}: holdout openings differ")
            metrics[arm] = {"normal": outcome(rows), "hard": outcome(hard)}
            paired_wins[arm].append([normal_win(row) for row in rows])
            normal_rows[arm] = rows
        serve_clean = [not left["serve_penalties"] and not right["serve_penalties"]
                       for left, right in zip(normal_rows["uniform"], normal_rows["guided"], strict=True)]
        for arm in metrics:
            metrics[arm]["normal_without_serve_penalties_in_either_arm"] = outcome(normal_rows[arm], serve_clean)
        per_seed.append({"seed": seed, "training": budget["uniform"], "arms": metrics})

    uniform = np.asarray(paired_wins["uniform"], dtype=np.float64)
    guided = np.asarray(paired_wins["guided"], dtype=np.float64)
    rng = np.random.default_rng(27001)
    seed_samples = rng.integers(len(seeds), size=(20_000, len(seeds), 1))
    opening_samples = rng.integers(games, size=(20_000, 1, games))
    intervals = {}
    for name, values in (("uniform", uniform), ("guided", guided), ("guided_minus_uniform", guided - uniform)):
        draws = values[seed_samples, opening_samples].mean(axis=(1, 2))
        intervals[name] = {
            "estimate": float(values.mean()),
            "per_training_seed": values.mean(axis=1).tolist(),
            "crossed_bootstrap_95_percent_interval": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    return {
        "manifest_sha256": manifest_digest,
        "target_sha256": scenarios["target_sha256"],
        "normal_openings": games, "hard_openings": diagnostic_games,
        "per_seed": per_seed, "normal_win_rate": intervals,
        "interpretation": "Bootstrap resamples whole training seeds and shared openings. With few seeds or no wins, estimates at the boundary can produce degenerate intervals.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--decisions", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--diagnostic-games", type=int, default=0)
    args = parser.parse_args()
    result = summarize(args.out, args.manifest, args.seeds, args.decisions, args.games, args.diagnostic_games)
    atomic_write_json(args.out / "summary.json", result)
    print(json.dumps(result["normal_win_rate"], indent=2))


if __name__ == "__main__":
    main()
