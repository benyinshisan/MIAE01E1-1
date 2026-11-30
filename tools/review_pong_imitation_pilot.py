"""Apply prespecified evaluation gates to the saved imitation pilot evidence."""

import argparse
import json
import math
from pathlib import Path

from miae01_dqn.pong_failure_search import atomic_write_json


def read(path):
    return json.loads(path.read_text())


def matches(path):
    payload = read(path)
    rows = payload["games"]
    keys = [(row["case_id"], row["seed"], tuple(map(tuple, row["prefix"])), row["start_obs_sha256"])
            for row in rows]
    if len(keys) != 20 or len({item[3] for item in keys}) != 20:
        raise ValueError(f"expected 20 unique games in {path}")
    metrics = {
        "games": len(rows),
        "wins": sum(row["terminated"] and row["challenger_score"] > row["target_score"] for row in rows),
        "timeouts": sum(row["timeout"] for row in rows),
        "mean_margin": sum(row["challenger_score"] - row["target_score"] for row in rows) / len(rows),
        "serve_penalties": sum(row["serve_penalties"] for row in rows),
    }
    identity = (payload["openings_sha256"], payload["target_sha256"],
                payload["target_epsilon"], payload["max_frames"])
    return (identity, keys), metrics


def review(paths, gate):
    reference = None
    metrics = {}
    for label, path in paths.items():
        keys, metrics[label] = matches(path)
        if reference is None:
            reference = keys
        elif reference != keys:
            raise ValueError(f"opening identities or order differ in {path}")
    needed = max(gate["minimum_wins_out_of_20"],
                 math.ceil(gate["minimum_fraction_of_teacher_wins"] * metrics["teacher"]["wins"]))
    student = metrics["student"]
    return {"models": metrics, "gate": {"wins_required": needed,
                                        "maximum_timeouts": gate["maximum_timeouts"],
                                        "passed": student["wins"] >= needed and student["timeouts"] <= gate["maximum_timeouts"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = review({label: getattr(args, label) for label in ("teacher", "baseline", "student")},
                    read(args.protocol)["pilot_gate"])
    atomic_write_json(args.out, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
