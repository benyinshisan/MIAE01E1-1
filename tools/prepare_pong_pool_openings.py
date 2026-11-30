"""Freeze matched Pong training starts and a separate outcome-blind test manifest."""

import argparse
import json
from pathlib import Path

import numpy as np

from miae01_dqn.pong_challenger import generate_normal_holdout
from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file
from tools.pong_imitation_eval import collect_excluded_observations


def read(path):
    return json.loads(path.read_text())


def save_cases(path, cases):
    atomic_write_json(path, {"cases": cases})
    return {"path": str(path), "sha256": sha256_file(path), "cases": len(cases)}


def ordinary_openings(seeds, name, excluded):
    cases = generate_normal_holdout(seeds, id_prefix=name, excluded_observations=excluded).as_dict()["cases"]
    for case in cases:
        case["failure"] = False
        excluded.add(case["obs_sha256"])
    return cases


def single_variant_per_family(entries):
    families = set()
    cases = []
    for entry in entries:
        seed = entry["seed"]
        if seed in families:
            continue
        families.add(seed)
        cases.append({"id": entry["case_id"], "seed": seed, "split": "holdout",
                      "prefix": entry["prefix"], "failure": True, "obs_sha256": entry["start_sha256"]})
    return cases


def existing_hashes(readiness, previous, current, search):
    hashes, _ = collect_excluded_observations({
        "formal": readiness / "challenger-formal",
        "followup": readiness / "challenger-followup",
        "previous_imitation": previous / "openings",
        "current_imitation": current / "openings",
        "current_search": search,
    })
    hashes.update(read(search / "history.json")["start_sha256"])
    for name in ("train", "long-demo-1", "long-demo-2", "long-demo-3", "native-validation-raw"):
        with np.load(previous / f"{name}.npz", allow_pickle=False) as data:
            hashes.update(row.tobytes().hex() for row in data["observation_hashes"])
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", required=True, type=Path)
    parser.add_argument("--search", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    protocol = Path("configs/pong-imitation-pool-study.json")
    config = read(protocol)
    previous = args.readiness / "challenger-pilot/imitation-v1"
    current = args.readiness / "challenger-pilot/imitation-v2"
    gate = read(current / "formal-gate.json")
    if not gate["passed"]:
        raise ValueError("the formal student acceptance gate has not passed")
    search_result = read(args.search / "search.json")
    accepted = read(current / "formal-freeze.json")["students"]["29102"]["sha256"]
    if search_result["protocol"]["student_sha256"] != accepted:
        raise ValueError("the pool was generated against a different student")
    existing = read(args.search / "failure-pools.json")["per_arm"]
    arms = {"random-failure": single_variant_per_family(existing["uniform"]),
            "ranked-failure": single_variant_per_family(existing["top_k"])}
    count = min(config["maximum_openings_per_arm"], *(len(pool) for pool in arms.values()))
    if count < config["minimum_openings_per_arm"]:
        raise ValueError(f"only {count} distinct failure families were found in the smaller arm")
    arms = {name: cases[:count] for name, cases in arms.items()}
    excluded = existing_hashes(args.readiness, previous, current, args.search)
    for cases in arms.values():
        excluded.update(case["obs_sha256"] for case in cases)
    start = config["neutral_families_start"]
    arms["uniform"] = ordinary_openings(range(start, start + count), "neutral-pool", excluded)
    first, last = config["test_opening_seeds_inclusive"]
    test = ordinary_openings(range(first, last + 1), "pool-study-test", excluded)
    records = {name: save_cases(root / f"{name}-openings.json", cases) for name, cases in arms.items()}
    records["test"] = save_cases(root / "formal-openings.json", test)
    random, ranked = (set(case["obs_sha256"] for case in arms[arm]) for arm in ("random-failure", "ranked-failure"))
    result = {"protocol_sha256": sha256_file(protocol), "search_sha256": sha256_file(args.search / "search.json"),
              "seed_student_sha256": accepted, "openings_per_arm": count, "decisions_per_arm": count * config["decision_cap_per_opening"],
              "shared_failure_starts": len(random & ranked), "manifests": records}
    (root / "protocol.json").write_bytes(protocol.read_bytes())
    atomic_write_json(root / "opening-manifest.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
