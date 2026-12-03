"""Recompute archived Pong imitation and search results without model weights."""

import argparse
import gzip
import json
from pathlib import Path

from miae01_dqn.pong_failure_search import sha256_file
from tools.review_pong_imitation_formal import summarize
from tools.review_pong_imitation_pilot import review
from tools.run_pong_policy_conditioned_search import build_failure_pool, matched_spend_window


def read(path):
    return json.loads(path.read_text())


def verify_checksums(root):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", maxsplit=1)
        if sha256_file(root / name) != digest:
            raise ValueError(f"archive checksum differs for {name}")


def verify_search(root, formal):
    record = read(root / "search.json")
    freeze = read(formal / "formal-freeze.json")
    protocol = record["protocol"]
    if (protocol["student_sha256"] != freeze["students"]["29102"]["sha256"]
            or protocol["target_sha256"] != freeze["target_sha256"]
            or protocol["formal_gate"]["sha256"] != sha256_file(formal / "formal-gate.json")):
        raise ValueError("search policy or formal approval does not match the freeze")
    if sha256_file(root / "scenarios.json") != record["scenarios_sha256"]:
        raise ValueError("search scenario checksum differs")
    with gzip.open(root / "history.json.gz", "rt") as archive:
        history = set(json.load(archive)["start_sha256"])
    development = read(root / "development-collection.json")["manifest"]["cases"]
    history.update(case["obs_sha256"] for case in development)
    failures = read(root / "failure-pools.json")
    if failures != record["failure_pools"]:
        raise ValueError("separate failure-pool file differs from search evidence")
    arms = record["arms"]
    whole_frames = min(arm["cost"]["rollout_frames"] for arm in arms.values())
    shared = record["matched_spend"]
    stats = {}
    for name, arm in arms.items():
        rows = arm["trial_rows"]
        frames = sum(trial["frames"] for trial in rows)
        if len(rows) != protocol["plan"]["validations_per_arm"] or frames != arm["cost"]["rollout_frames"]:
            raise ValueError(f"search trial or frame count differs for {name}")
        pool, summary = build_failure_pool(rows, history_hashes=history)
        if pool != failures["per_arm"][name] or summary != failures["deduplication"][name]:
            raise ValueError(f"incorrect failure pool for {name}")
        windows = (
            (protocol["plan"]["common_spend_window"], shared["prespecified_common_window"][name]),
            (whole_frames, shared["minimum_cumulative_actual_window"]["arms"][name]),
        )
        for limit, expected in windows:
            if matched_spend_window(rows, frame_window=limit, history_hashes=history) != expected:
                raise ValueError(f"incorrect frame window {limit} for {name}")
        stats[name] = {"trials": len(rows), "frames": frames, "unique_failures": len(pool)}
    return stats


def plot_matched_search(record, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    window = record["matched_spend"]["minimum_cumulative_actual_window"]
    budget = window["arms"]["uniform"]["frame_window"]
    counts = [window["arms"][name]["unique_first_failures"] for name in ("uniform", "top_k")]
    fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
    bars = ax.bar(["Uniform", "Proxy-ranked"], counts, color=["#51647a", "#167667"], width=0.55)
    ax.bar_label(bars, padding=4)
    ax.set(ylim=(0, max(counts) + 6), ylabel="Unique confirmed first-point failures",
           title=f"Search at a shared {budget:,}-frame budget")
    ax.yaxis.grid(True, alpha=0.2)
    ax.set_axisbelow(True)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/evidence/pong-imitation"))
    parser.add_argument("--search-plot", type=Path, help="write a matched-budget search chart")
    args = parser.parse_args()
    verify_checksums(args.root)
    development = args.root / "development"
    formal = args.root / "formal"
    for stage in (development, formal):
        paths = {arm: stage / f"pilot-{arm}.json" for arm in ("teacher", "baseline", "student")}
        if review(paths, read(stage / "protocol.json")["pilot_gate"]) != read(stage / "pilot-gate.json"):
            raise ValueError(f"pilot result differs for {stage.name}")
    result = summarize(formal)
    if result != read(formal / "formal-gate.json"):
        raise ValueError("formal result differs from the game matrix")
    demo_dir = args.root / "demo"
    demo = read(demo_dir / "replay.json")
    match = next(game for game in read(demo_dir / demo["record"])["games"] if game["case_id"] == demo["case_id"])
    if (demo["score"] != match["score"] or demo["match_frames_including_prefix"] != match["frames"]
            or sha256_file(demo_dir / demo["path"]) != demo["sha256"]):
        raise ValueError("video metadata differs from the formal game record")
    search = verify_search(args.root / "search", formal)
    if args.search_plot is not None:
        plot_matched_search(read(args.root / "search" / "search.json"), args.search_plot)
    print(json.dumps({"formal_win_rate": result["mean_win_rate"], "formal_gate": result["passed"],
                      "search": search, "demo_case": demo["case_id"]}, indent=2))


if __name__ == "__main__":
    main()
