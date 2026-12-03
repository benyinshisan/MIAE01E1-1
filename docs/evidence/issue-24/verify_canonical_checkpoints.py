#!/usr/bin/env python3
"""Verify the three canonical 2.5M-step Pong checkpoints against Git.

The tracked ``runs/seed*_cap200k_complete/verification.json`` files are the
source of truth for each canonical checkpoint SHA-256. This command hashes a
caller-supplied artifact and compares it with that record; it never copies,
loads, or commits the weights.

Examples
--------
    # Show the three expected hashes without touching any artifact.
    python docs/evidence/issue-24/verify_canonical_checkpoints.py --expected

    # Verify one or more local copies. Repeat --artifact once per seed.
    python docs/evidence/issue-24/verify_canonical_checkpoints.py \
        --artifact seed1=/path/to/seed1/agent.pt \
        --artifact seed2=/path/to/seed2/agent.pt \
        --artifact seed3=/path/to/seed3/agent.pt

Exit status is 0 only when every supplied artifact matches its tracked SHA-256
(and size where the record includes one), 1 on any mismatch or missing file,
and 2 on invalid command-line usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]

CANONICAL_RUNS = {
    1: "seed1_cap200k_complete",
    2: "seed2_cap200k_complete",
    3: "seed3_cap200k_complete",
}

CHUNK_SIZE = 1024 * 1024


def load_expected(seed: int) -> dict[str, Any]:
    """Read the tracked SHA-256 (and optional size) for one canonical run."""
    run_name = CANONICAL_RUNS[seed]
    record_path = REPO_ROOT / "runs" / run_name / "verification.json"
    with record_path.open("r", encoding="utf-8") as handle:
        record = json.load(handle)

    expected_sha256 = record.get("checkpoint_sha256")
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError(f"{record_path}: missing or invalid checkpoint_sha256")

    expected_bytes = record.get("checkpoint_size_bytes")
    if expected_bytes is not None and not isinstance(expected_bytes, int):
        raise ValueError(f"{record_path}: checkpoint_size_bytes must be an integer")

    return {
        "seed": seed,
        "run": run_name,
        "record": record_path,
        "expected_sha256": expected_sha256.lower(),
        "expected_bytes": expected_bytes,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact(seed: int, path: Path) -> dict[str, Any]:
    expected = load_expected(seed)
    result: dict[str, Any] = {
        **expected,
        "path": str(path),
        "actual_sha256": None,
        "actual_bytes": None,
        "status": "ok",
        "problems": [],
    }

    if not path.is_file():
        result["status"] = "missing"
        result["problems"].append("file does not exist or is not a regular file")
        return result

    try:
        result["actual_bytes"] = path.stat().st_size
        result["actual_sha256"] = sha256_file(path)
    except OSError as exc:
        result["status"] = "error"
        result["problems"].append(f"cannot read file: {exc}")
        return result

    if expected["expected_bytes"] is not None:
        if result["actual_bytes"] != expected["expected_bytes"]:
            result["problems"].append(
                "size mismatch: "
                f"expected {expected['expected_bytes']}, got {result['actual_bytes']}"
            )
    if result["actual_sha256"] != expected["expected_sha256"]:
        result["problems"].append("SHA-256 mismatch")

    if result["problems"]:
        result["status"] = "mismatch"
    return result


def parse_artifacts(values: list[str]) -> dict[int, Path]:
    artifacts: dict[int, Path] = {}
    for value in values:
        seed_text, separator, path_text = value.partition("=")
        if not separator or not seed_text or not path_text:
            raise argparse.ArgumentTypeError(
                f"invalid --artifact {value!r}; expected SEED=PATH"
            )
        normalized = seed_text.strip().lower()
        if normalized.startswith("seed"):
            normalized = normalized[4:]
        try:
            seed = int(normalized)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid seed {seed_text!r}; expected 1, 2, 3, or seed1/seed2/seed3"
            ) from exc
        if seed not in CANONICAL_RUNS:
            raise argparse.ArgumentTypeError(
                f"unsupported seed {seed}; expected one of {sorted(CANONICAL_RUNS)}"
            )
        if seed in artifacts:
            raise argparse.ArgumentTypeError(f"seed {seed} was supplied more than once")
        artifacts[seed] = Path(path_text)
    return artifacts


def print_expected() -> None:
    print(f"{'seed':>4}  {'run':<26}  {'bytes':>10}  sha256")
    for seed in sorted(CANONICAL_RUNS):
        expected = load_expected(seed)
        size = expected["expected_bytes"]
        size_text = str(size) if size is not None else "unrecorded"
        print(
            f"{seed:>4}  {expected['run']:<26}  {size_text:>10}  "
            f"{expected['expected_sha256']}"
        )


def print_result(result: dict[str, Any]) -> None:
    if result["status"] == "ok":
        print(
            f"seed {result['seed']}: OK  {result['run']}  "
            f"{result['actual_bytes']} bytes  {result['actual_sha256']}"
        )
        return

    print(f"seed {result['seed']}: FAIL  {result['run']}  {result['status']}")
    print(f"  path:     {result['path']}")
    print(f"  expected: {result['expected_sha256']}")
    if result["actual_sha256"] is not None:
        print(f"  actual:   {result['actual_sha256']}")
    for problem in result["problems"]:
        print(f"  reason:   {problem}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare local checkpoint copies with the SHA-256 records tracked in "
            "runs/seed*_cap200k_complete/verification.json."
        )
    )
    parser.add_argument(
        "--artifact",
        action="append",
        default=[],
        metavar="SEED=PATH",
        help="local checkpoint to verify; repeat for multiple seeds",
    )
    parser.add_argument(
        "--expected",
        action="store_true",
        help="print the three tracked canonical hashes and exit",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON instead of the human-readable summary",
    )
    args = parser.parse_args(argv)

    if not args.artifact and not args.expected:
        parser.error("supply --artifact SEED=PATH and/or --expected")

    try:
        artifacts = parse_artifacts(args.artifact)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    if args.expected and not args.json:
        print_expected()

    if not artifacts:
        return 0

    results = [
        verify_artifact(seed, artifacts[seed]) for seed in sorted(artifacts)
    ]
    ok = all(result["status"] == "ok" for result in results)

    if args.json:
        payload = {
            "ok": ok,
            "results": [
                {
                    key: value
                    for key, value in result.items()
                    if key != "record"
                }
                for result in results
            ],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        if args.expected:
            print()
        for result in results:
            print_result(result)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
