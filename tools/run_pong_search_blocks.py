"""Run the Pong next-point search benchmark with frozen opening families."""

import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from miae01_dqn.pong_arena import PongArena, ball_tracker, load_pong_policy
from miae01_dqn.pong_failure_search import (
    OpeningFamily,
    assign_split,
    atomic_write_json,
    collect_manifest,
    make_manifest,
    read_manifest,
    run_search_comparison,
    sha256_file,
)

TARGET_SHA = "924f554ab4a130a80496926ac95e5e8750649df1be01ab3e2c701cb962d76bf2"
ROM_SHA = "41623e3c26148f96cbe77d56512845d224a63c8fe5bf90e38527155e39ec96d3"
SEED = 27001
EPSILON = 0.05
DEVELOPMENT_START = 62000
CONFIRMATION_START = 66000
RESERVE_START = 66600
FAMILIES_PER_BLOCK = 32
VARIANTS_PER_FAMILY = 4
BLOCKS = 8
TRIALS = 24
FRAME_BUDGET = 4096
PROPOSALS = FAMILIES_PER_BLOCK * VARIANTS_PER_FAMILY
INTEGRITY_FAILURES = {
    "arena_integrity", "arena_error", "replay_mismatch", "scoreboard_integrity",
    "ambiguous_normal_point", "invalid_action", "unknown_event",
}


def family(seed: int, split: str) -> OpeningFamily:
    suffix = 0
    while assign_split(f"{split}-{seed}-{suffix}") != split:
        suffix += 1
    rng = np.random.default_rng(seed)
    prefix = [(1, 1)] + [(int(right), int(left)) for right, left in rng.integers(6, size=(11, 2))]
    return OpeningFamily(f"{split}-{seed}-{suffix}", seed, tuple(prefix))


def collect(output, policy, families, variants, name):
    target_sha = getattr(policy, "sha256", None) or TARGET_SHA
    report_file = output / f"{name}-collection.json"
    if report_file.exists():
        result = json.loads(report_file.read_text())
        manifest, report = result["manifest"], result["report"]
    else:
        manifest, report = collect_manifest(
            PongArena, target_sha, policy, ball_tracker, families=families,
            variants_per_family=variants, prefix_max_steps=4, max_attempts_per_variant=8,
            seed=SEED, label_splits=("development",), protocol_seed=SEED,
            protocol={"stage": name, "base_prefix_decisions": 12, "variants": variants},
        )
        atomic_write_json(report_file, {"manifest": manifest, "report": report})
    if (manifest["target_sha256"] != target_sha or report["families"] != len(families)
            or report["variants_per_family"] != variants
            or {case["id"].split(":", 1)[0] for case in manifest["cases"]}
            - {entry.family_id for entry in families}):
        raise ValueError(f"saved collection does not match its families: {report_file}")
    if INTEGRITY_FAILURES.intersection(report["outcomes"]):
        raise RuntimeError(f"{name}: simulator integrity failure, see {report_file}")
    return manifest


def benchmark(output: Path, policy, block_count: int, smoke: bool, collections: Path) -> None:
    started = time.monotonic()
    families_per_block = 4 if smoke else FAMILIES_PER_BLOCK
    development_count = 16 if smoke else 256
    trials = 3 if smoke else TRIALS
    proposals = families_per_block * VARIANTS_PER_FAMILY
    dev_start = 68000 if smoke else DEVELOPMENT_START
    search_start = 68100 if smoke else CONFIRMATION_START
    development_range = range(dev_start, dev_start + development_count)
    search_range = range(search_start, search_start + block_count * families_per_block)
    target_sha = getattr(policy, "sha256", None) or TARGET_SHA
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = "unknown"
    protocol = {
        "git_commit": git_commit,
        "target_sha256": target_sha, "rom_sha256": ROM_SHA, "epsilon": EPSILON,
        "protocol_seed": SEED, "smoke": smoke, "blocks": block_count,
        "development_family_range": [development_range.start, development_range.stop - 1],
        "search_family_range": [search_range.start, search_range.stop - 1],
        "reserve_family_policy": "ascending four families per block, only for observation collisions",
        "reserve_family_start": RESERVE_START if not smoke else 68200,
        "trials_per_arm_block": trials, "pool_per_block": proposals,
        "matched_frame_budget_per_block": None if smoke else FRAME_BUDGET,
        "holdout_reserved": [64000, 64099],
        "primary_metric": "distinct target next-point losses per scheduled continuation trial",
        "budget_basis": "matched trial count; secondary distinct hits within a matched frame cap and the same trial limit",
    }
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError(f"frozen protocol differs in {output}")
    atomic_write_json(protocol_file, protocol)

    dev_families = [family(seed, "development") for seed in development_range]
    search_families = [family(seed, "search") for seed in search_range]
    development = collect(collections, policy, dev_families, 1, "development")["cases"]
    positives = sum(case["failure"] for case in development)
    if len(development) != development_count or not 0 < positives < len(development):
        raise RuntimeError(f"unexpected development labels: {positives}/{len(development)}")
    print(f"Development cases {len(development)}, failures {positives}", flush=True)

    base_blocks = []
    for index in range(block_count):
        start = index * families_per_block
        families = search_families[start:start + families_per_block]
        block_cases = collect(collections, policy, families, VARIANTS_PER_FAMILY,
                              f"confirmation-{index + 1:02}")["cases"]
        if len(block_cases) != proposals:
            raise RuntimeError(f"block {index + 1}: {len(block_cases)}/{proposals} initial cases")
        base_blocks.append(block_cases)

    seen = {case["obs_sha256"]: case["id"] for case in development}
    blocks = []
    duplicates = []
    for index, candidates in enumerate(base_blocks):
        pool = []
        for case in candidates:
            digest = case["obs_sha256"]
            if digest in seen:
                duplicates.append({"block": index + 1, "rejected": case["id"], "first": seen[digest]})
                continue
            seen[digest] = case["id"]
            pool.append(case)
        blocks.append(pool)

    replacements = []
    for index, pool in enumerate(blocks):
        if len(pool) == proposals:
            continue
        start = protocol["reserve_family_start"] + index * 4
        families = [family(seed, "search") for seed in range(start, start + 4)]
        candidates = collect(output, policy, families, VARIANTS_PER_FAMILY,
                             f"reserve-{index + 1:02}")["cases"]
        for case in candidates:
            digest = case["obs_sha256"]
            if digest in seen:
                continue
            seen[digest] = case["id"]
            replacements.append({"block": index + 1, "accepted": case["id"]})
            pool.append(case)
            if len(pool) == proposals:
                break
        if len(pool) != proposals:
            raise RuntimeError(f"block {index + 1}: insufficient unique reserve openings")
    atomic_write_json(output / "deduplication.json", {"duplicates": duplicates, "replacements": replacements})
    confirmation = [case for pool in blocks for case in pool]
    manifest_file = output / "scenarios.json"
    manifest = make_manifest(target_sha, development + confirmation)
    if manifest_file.exists() and read_manifest(manifest_file) != manifest:
        raise ValueError(f"scenarios changed in {output}")
    atomic_write_json(manifest_file, manifest)
    manifest_digest = sha256_file(manifest_file)
    reports = []
    for index, pool in enumerate(blocks):
        path = output / f"block-{index + 1:02}.json"
        block_protocol = {"block": index + 1, "seed": SEED + index,
                          "manifest_sha256": manifest_digest}
        if path.exists():
            report = json.loads(path.read_text())
            if report["protocol"] != block_protocol:
                raise ValueError(f"block protocol or manifest differs in {path}")
        else:
            report = run_search_comparison(
                development + pool, arena_factory=PongArena, policy=policy,
                opponent=ball_tracker, k=trials, seed=SEED + index, protocol_seed=SEED,
                proposal_cap=proposals, classifier_epochs=200,
                protocol=block_protocol,
            )
            atomic_write_json(path, report)
        for arm, result in report["arms"].items():
            if result["trials"] != trials or INTEGRITY_FAILURES.intersection(result["outcomes"]):
                raise RuntimeError(f"block {index + 1} {arm}: trial integrity failure, see {path}")
        reports.append(report)
        print(f"Block {index + 1}", {arm: result["distinct_failure_observations"]
                                    for arm, result in report["arms"].items()}, flush=True)

    scores = {arm: [report["arms"][arm]["distinct_failure_observations"] for report in reports]
              for arm in reports[0]["arms"]}
    frame_scores = {
        arm: [hits_at_frame_budget(row["arms"][arm]["trial_rows"]) for row in reports]
        for arm in scores
    } if not smoke else None
    rng = np.random.default_rng(SEED)
    bootstrap = rng.integers(block_count, size=(20_000, block_count))
    effects = {}
    for arm in ("top_k", "failure_mutation"):
        differences = (np.asarray(scores[arm]) - scores["uniform"]) / trials
        effects[arm] = {
            "mean_paired_hit_rate_difference": float(differences.mean()),
            "block_bootstrap_95_percent_interval": (
                np.quantile(differences[bootstrap].mean(axis=1), [0.025, 0.975]).tolist()
                if block_count > 1 else None
            ),
        }
        if frame_scores is not None:
            frame_differences = np.asarray([
                found["distinct_failures"] - baseline["distinct_failures"]
                for found, baseline in zip(frame_scores[arm], frame_scores["uniform"], strict=True)
            ])
            effects[arm]["mean_paired_distinct_hits_at_matched_frame_budget"] = float(frame_differences.mean())
            effects[arm]["frame_budget_block_bootstrap_95_percent_interval"] = np.quantile(
                frame_differences[bootstrap].mean(axis=1), [0.025, 0.975]
            ).tolist()
    atomic_write_json(output / "summary.json", {
        "protocol": protocol,
        "development": {"cases": len(development), "failures": positives},
        "block_distinct_hits": scores, "effects": effects,
        "trial_frames_including_prefix": {
            arm: sum(row["arms"][arm]["cost"]["rollout_frames"] for row in reports)
            for arm in scores
        },
        "frame_budget_distinct_hits": frame_scores,
        "manifest_sha256": manifest_digest,
        "wall_seconds_this_invocation": time.monotonic() - started,
    })


def hits_at_frame_budget(trials):
    frames = 0
    hits = set()
    for trial in trials:
        frames += trial["frames"]
        if frames > FRAME_BUDGET:
            break
        if trial["label"] is True:
            hits.add(trial["actual_obs_sha256"])
    return {"distinct_failures": len(hits), "frame_cap_reached": frames >= FRAME_BUDGET}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--target-sha", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--collections", type=Path, help="reuse pre-outcome collections from a previous run")
    parser.add_argument("--smoke", action="store_true", help="use one small block and separate seeds")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    policy = load_pong_policy(args.target, args.target_sha, epsilon=EPSILON, seed=SEED)
    benchmark(args.out, policy, 1 if args.smoke else BLOCKS, args.smoke, args.collections or args.out)


if __name__ == "__main__":
    main()
