"""Freeze normal and difficult openings for a paired Pong challenger study."""

import argparse
import json
from pathlib import Path

import torch

from miae01_dqn.pong_arena import PongArena, ball_tracker, load_pong_policy
from miae01_dqn.pong_challenger import generate_normal_holdout
from miae01_dqn.pong_failure_search import atomic_write_json, make_manifest, read_manifest, run_trial, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--search-results", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    study = read_manifest(args.scenarios)
    manifest_hash = sha256_file(args.scenarios)
    search_summary = json.loads((args.search_results / "summary.json").read_text())
    if search_summary["manifest_sha256"] != manifest_hash:
        raise ValueError("search results refer to different scenarios")
    search_hashes = set()
    for index in range(1, search_summary["protocol"]["blocks"] + 1):
        block = json.loads((args.search_results / f"block-{index:02}.json").read_text())
        if block["protocol"]["manifest_sha256"] != manifest_hash:
            raise ValueError(f"search block {index} refers to different scenarios")
        search_hashes.update(row["actual_obs_sha256"] for arm in block["arms"].values()
                             for row in arm["trial_rows"] if row["actual_obs_sha256"])
    protocol = {
        "source_scenarios_sha256": manifest_hash,
        "search_summary_sha256": sha256_file(args.search_results / "summary.json"),
        "target_sha256": study["target_sha256"],
        "normal_seed_range": [64000, 64099],
        "hard_candidate_seed_range": [67000, 67095],
        "hard_cases": 24,
        "target_epsilon": 0.05,
        "hard_case_selection": "first 24 legal unique cases with a left normal point against the frozen target and ball tracker",
        "hard_continuation_seed": 27001,
        "exclude_observations_from_all_prior_splits": True,
    }
    protocol_path = args.out / "holdout-protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError(f"holdout protocol differs in {args.out}")
    atomic_write_json(protocol_path, protocol)
    cases = study["cases"]
    if any(case["split"] == "holdout" for case in cases):
        raise ValueError("source must contain only development and search cases")
    seen = search_hashes | {case["obs_sha256"] for case in cases}
    normal = generate_normal_holdout(range(64000, 64100), excluded_observations=seen).as_dict()
    for case in normal["cases"]:
        if case["obs_sha256"] in seen:
            raise ValueError(f"normal opening overlaps an existing scenario: {case['id']}")
        seen.add(case["obs_sha256"])
        case["failure"] = False
    policy = load_pong_policy(args.target, study["target_sha256"], epsilon=0.05, seed=27001)
    candidates = generate_normal_holdout(
        range(67000, 67096), id_prefix="hard", excluded_observations=seen
    ).as_dict()
    hard = []
    trials = []
    for case in candidates["cases"]:
        if case["obs_sha256"] in seen:
            continue
        case["failure"] = False
        trial = run_trial(PongArena, case, policy, ball_tracker, protocol_seed=27001, ordinal=len(trials))
        trials.append(trial.as_dict())
        if trial.outcome not in {"target_scored", "target_conceded", "serve_penalty", "truncated", "terminated", "step_cap"}:
            atomic_write_json(args.out / "hard-selection.json", {"trials": trials})
            raise RuntimeError(f"hard-opening trial {case['id']} failed integrity: {trial.outcome}")
        if trial.label is True:
            hard.append(dict(case, failure=True))
            seen.add(case["obs_sha256"])
            if len(hard) == 24:
                break
    atomic_write_json(args.out / "hard-selection.json", {"trials": trials, "selected": [case["id"] for case in hard]})
    if len(hard) != 24:
        raise RuntimeError(f"only {len(hard)}/24 confirmed hard openings")
    atomic_write_json(args.out / "normal-holdout.json", normal)
    atomic_write_json(args.out / "training-manifest.json", make_manifest(study["target_sha256"], cases + hard))
    print(f"Prepared 100 normal openings and {len(hard)} difficult openings from {len(trials)} trials", flush=True)


if __name__ == "__main__":
    main()
